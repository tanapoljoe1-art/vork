//! Reuse the bounded command-validation workers across exposures.
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, atomic::{AtomicBool, Ordering}, mpsc};
use std::time::Instant;

struct MetalInFlight {
    submission: wgpu::SubmissionIndex,
    est_ms: f64,
    submitted_at: Instant,
    done: Arc<AtomicBool>,
}

/// Maximum in-flight GPU work submissions while a cancellable still is active.
/// Keeping 2 submissions in flight saturates the GPU queue without bubbles
/// while bounding mid-sample `supersedes` cancellation latency to ~1-2 chunks.
const CANCEL_IN_FLIGHT_LIMIT: usize = 2;

/// Ordered recording segments. Streaming plans publish each completed segment
/// immediately; deferred plans retain it, unfinished, until their packed upload
/// is published. Encoders made here bound their passes per segment where the
/// backend admits a bounded number of unsubmitted native command buffers.
/// Recording hands segments over automatically at that bound, so no recording's
/// native buffer count grows with resolution, bands, samples or work blocks.
#[derive(Default)]
pub(crate) struct Segments {
    owner: StreamingOwner,
    estimated_ms: f64,
    /// A step's whole-span charge, replaced by its own pieces if it charges them.
    provisional_ms: f64,
    pub(crate) raster_feedback: Option<crate::raster_budget::Feedback>,
}

#[derive(Clone)]
struct StreamContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    errors: crate::gpu_memory::Errors,
    backend: wgpu::Backend,
}

impl StreamContext {
    fn from_renderer(r: &crate::Renderer) -> Self {
        Self {
            device: r.device.clone(),
            queue: r.queue.clone(),
            errors: r.errors.clone(),
            backend: r.adapter_info.backend,
        }
    }
}

#[derive(Default)]
struct State {
    encoders: Vec<(wgpu::CommandEncoder, bool)>,
    stream: bool,
    segmented: bool,
    finish_ms: f64,
    metal_in_flight: VecDeque<MetalInFlight>,
    metal_in_flight_est_ms: f64,
    stop: Option<Arc<dyn crate::shot::StopSignal>>,
    stop_aborted: bool,
    stop_in_flight: VecDeque<wgpu::SubmissionIndex>,
    #[cfg(test)]
    max_stop_in_flight: usize,
    last_submission: Option<wgpu::SubmissionIndex>,
    on_submit: Option<Box<dyn FnOnce() + Send>>,
}

impl State {
    fn clear_metal_in_flight(&mut self) {
        self.metal_in_flight.clear();
        self.metal_in_flight_est_ms = 0.;
    }

    fn retire_metal_done(&mut self) {
        while self.metal_in_flight.front().is_some_and(|item| item.done.load(Ordering::Acquire)) {
            let item = self.metal_in_flight.pop_front().unwrap();
            self.metal_in_flight_est_ms = (self.metal_in_flight_est_ms - item.est_ms).max(0.);
        }
    }

    fn track_metal_submission(&mut self, ctx: &StreamContext, submission: wgpu::SubmissionIndex, est_ms: f64) {
        if ctx.backend != wgpu::Backend::Metal || !self.stream {
            return;
        }
        let done = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&done);
        ctx.queue.on_submitted_work_done(move || {
            signal.store(true, Ordering::Release);
        });
        self.metal_in_flight_est_ms += est_ms.max(0.);
        self.metal_in_flight.push_back(MetalInFlight {
            submission,
            est_ms: est_ms.max(0.),
            submitted_at: Instant::now(),
            done,
        });
    }
}

/// Single submission owner shared across explicit cuts, automatic `bound_passes`
/// cuts, and final-sample submission. Every streaming submission flows through
/// this owner so cancellation pacing, `CANCEL_IN_FLIGHT_LIMIT`, Metal pacing,
/// and `last_submission` stay consistent across every cut path.
#[derive(Clone, Default)]
struct StreamingOwner(Arc<Mutex<State>>);

impl StreamingOwner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.0.lock().expect("recording segments poisoned")
    }

    fn has_stop(&self) -> bool {
        self.lock().stop.is_some()
    }

    fn stop_aborted(&self) -> bool {
        self.lock().stop_aborted
    }

    /// Check cancellation without waiting on `stop_in_flight` (used for deferred
    /// admission boundaries where no queue submission occurs yet).
    fn check_stop_requested(&self) -> bool {
        let stop = {
            let state = self.lock();
            if state.stop_aborted {
                return false;
            }
            match state.stop.clone() {
                Some(stop) => stop,
                None => return true,
            }
        };
        if stop.requested() {
            self.lock().stop_aborted = true;
            return false;
        }
        true
    }

    /// Pace GPU submissions under a cancellable stop signal so at most
    /// `CANCEL_IN_FLIGHT_LIMIT` bounded chunks sit on the GPU queue at once.
    /// Returns `false` if `stop` was requested before queueing the next chunk.
    fn pace_stop_flight(&self, ctx: &StreamContext) -> bool {
        loop {
            let stop = {
                let state = self.lock();
                if state.stop_aborted {
                    return false;
                }
                match state.stop.clone() {
                    Some(stop) => stop,
                    None => return true,
                }
            };
            if stop.requested() {
                self.lock().stop_aborted = true;
                return false;
            }
            let oldest = {
                let mut state = self.lock();
                if state.stop_aborted {
                    return false;
                }
                if state.stop_in_flight.len() < CANCEL_IN_FLIGHT_LIMIT {
                    return true;
                }
                if ctx.errors.health().session.is_lost() {
                    state.stop_in_flight.clear();
                    return true;
                }
                match state.stop_in_flight.pop_front() {
                    Some(oldest) => oldest,
                    None => return true,
                }
            };
            match crate::gpu_memory::wait_or_stop(&ctx.device, &ctx.queue, &ctx.errors, &oldest, &*stop) {
                Ok(true) => {}
                Ok(false) => {
                    let mut state = self.lock();
                    state.stop_in_flight.push_front(oldest);
                    state.stop_aborted = true;
                    return false;
                }
                Err(_) => {
                    self.lock().stop_in_flight.clear();
                    break;
                }
            }
        }
        self.check_stop_requested()
    }

    /// Prevent Metal streaming submissions across passes, tiles, or samples from
    /// piling up in the AGX queue and stretching later command buffers past the
    /// interactivity watchdog. Zero-cost on fast scenes where submissions finish
    /// well below the budget window.
    fn pace_metal_flight(&self, ctx: &StreamContext, next_est_ms: f64) {
        if ctx.backend != wgpu::Backend::Metal {
            return;
        }
        let over_limit = |q: &VecDeque<MetalInFlight>, est: f64| {
            q.front().is_some_and(|oldest| {
                est + next_est_ms > crate::raster_budget::TARGET_MS * 1.5
                    || oldest.submitted_at.elapsed().as_secs_f64() * 1000. >= crate::raster_budget::TARGET_MS
            })
        };
        let needs_poll = {
            let mut state = self.lock();
            if !state.stream || state.metal_in_flight.is_empty() {
                return;
            }
            state.retire_metal_done();
            over_limit(&state.metal_in_flight, state.metal_in_flight_est_ms)
        };
        if !needs_poll {
            return;
        }
        let _ = ctx.device.poll(wgpu::PollType::Poll);
        loop {
            let (oldest, stop) = {
                let mut state = self.lock();
                state.retire_metal_done();
                if !over_limit(&state.metal_in_flight, state.metal_in_flight_est_ms) {
                    break;
                }
                if ctx.errors.health().session.is_lost() {
                    state.clear_metal_in_flight();
                    break;
                }
                let Some(oldest) = state.metal_in_flight.pop_front() else {
                    break;
                };
                state.metal_in_flight_est_ms = (state.metal_in_flight_est_ms - oldest.est_ms).max(0.);
                (oldest, state.stop.clone())
            };
            if let Some(stop) = stop {
                match crate::gpu_memory::wait_or_stop(&ctx.device, &ctx.queue, &ctx.errors, &oldest.submission, &*stop) {
                    Ok(true) => {}
                    Ok(false) => {
                        self.lock().stop_aborted = true;
                        break;
                    }
                    Err(_) => {
                        self.lock().clear_metal_in_flight();
                        break;
                    }
                }
            } else {
                let _ = crate::gpu_memory::wait(&ctx.device, &ctx.queue, &ctx.errors, Some(oldest.submission));
            }
        }
    }

    fn submit_now(
        &self,
        ctx: &StreamContext,
        encoder: wgpu::CommandEncoder,
        est_ms: f64,
        next_est_ms: f64,
        track_metal: bool,
        pace_metal: bool,
    ) -> Option<wgpu::SubmissionIndex> {
        if ctx.errors.health().session.is_lost() {
            return None;
        }
        if !self.pace_stop_flight(ctx) {
            return None;
        }
        let (submission, on_submit) = {
            let mut state = self.lock();
            if state.stop_aborted || ctx.errors.health().session.is_lost() {
                return None;
            }
            let (submission, finish_ms) = Segments::finish_encoder(&ctx.queue, encoder);
            state.finish_ms += finish_ms;
            state.last_submission = Some(submission.clone());
            if state.stop.is_some() {
                state.stop_in_flight.push_back(submission.clone());
                #[cfg(test)]
                {
                    state.max_stop_in_flight = state.max_stop_in_flight.max(state.stop_in_flight.len());
                }
            }
            if track_metal {
                state.track_metal_submission(ctx, submission.clone(), est_ms);
            }
            (submission, state.on_submit.take())
        };
        if let Some(on_submit) = on_submit {
            on_submit();
        }
        if pace_metal {
            self.pace_metal_flight(ctx, next_est_ms);
        }
        Some(submission)
    }

    fn complete(
        &self,
        ctx: &StreamContext,
        encoder: wgpu::CommandEncoder,
        submit_after: bool,
        est_ms: f64,
        next_est_ms: f64,
        track_metal: bool,
        pace_metal: bool,
    ) -> Option<wgpu::SubmissionIndex> {
        if ctx.errors.health().session.is_lost() {
            return None;
        }
        {
            let mut state = self.lock();
            state.segmented = true;
            if !state.stream {
                state.encoders.push((encoder, submit_after));
                return None;
            }
        }
        self.submit_now(ctx, encoder, est_ms, next_est_ms, track_metal, pace_metal)
    }
}

impl Segments {
    fn state(&self) -> MutexGuard<'_, State> { self.owner.lock() }
    pub(crate) fn streaming(&self) -> bool { self.state().stream }
    /// Begin a sample's recording. Its work joins the estimate of the queue
    /// submission still open from earlier samples of the same frame.
    pub(crate) fn begin(&mut self, stream: bool) {
        let mut state = self.state();
        state.encoders.clear();
        state.stream = stream;
        state.segmented = false;
        state.finish_ms = 0.;
    }
    /// A frame opens a new queue submission: earlier frames are published.
    /// Its spans are measured afresh.
    pub(crate) fn begin_frame(&mut self) {
        self.submitted();
        let mut state = self.state();
        state.clear_metal_in_flight();
        state.stop_aborted = false;
        state.stop_in_flight.clear();
        #[cfg(test)]
        {
            state.max_stop_in_flight = 0;
        }
        state.last_submission = None;
        state.on_submit = None;
    }

    pub(crate) fn set_on_submit(&mut self, hook: Option<Box<dyn FnOnce() + Send>>) {
        self.state().on_submit = hook;
    }

    pub(crate) fn set_stop(&mut self, stop: Option<Arc<dyn crate::shot::StopSignal>>) {
        self.state().stop = stop;
    }

    pub(crate) fn stop_aborted(&self) -> bool {
        self.owner.stop_aborted()
    }

    pub(crate) fn effective_budget_rate(&self, budget: &crate::raster_budget::Budget) -> Option<f64> {
        match &self.raster_feedback {
            Some(feedback) => feedback.effective_rate(budget),
            None => budget.measured().then(|| budget.unit_ms(0.)),
        }
    }

    pub(crate) fn is_budget_observed_empty(&self, budget: &crate::raster_budget::Budget) -> bool {
        match &self.raster_feedback {
            Some(feedback) => feedback.is_observed_empty(budget),
            None => !budget.measured() && budget.observed_empty(),
        }
    }

    pub(crate) fn clear_metal_in_flight(&mut self) {
        self.state().clear_metal_in_flight();
    }
    /// An actual queue submission closed the estimate.
    fn submitted(&mut self) { self.estimated_ms = 0.; self.provisional_ms = 0.; }
    /// Keep the previous step's whole-span charge: the next work is another step's.
    pub(crate) fn settle(&mut self) { self.provisional_ms = 0.; }
    /// Charge a whole step from its measured span. A step that charges its
    /// own dispatches replaces this charge with theirs.
    pub(crate) fn admit_step(&mut self, r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, ms: f64) {
        self.provisional_ms = 0.;
        self.admit(r, encoder, ms);
        self.provisional_ms = ms.min(self.estimated_ms);
    }
    /// Charge the next piece of work to the open queue submission. Cut an
    /// actual submission first only when the piece would exceed the budget,
    /// so work far below budget coalesces across passes, tiles and samples.
    pub(crate) fn admit(&mut self, r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, ms: f64) {
        self.admit_labeled(r, encoder, ms, None);
    }
    pub(crate) fn admit_labeled(&mut self, r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, ms: f64, label: Option<&str>) {
        self.estimated_ms -= std::mem::take(&mut self.provisional_ms);
        let limit_ms = if self.owner.has_stop() {
            crate::raster_budget::DISPATCH_TARGET_MS
        } else {
            crate::raster_budget::TARGET_MS
        };
        if self.estimated_ms > 0. && self.estimated_ms + ms > limit_ms {
            if !self.streaming() {
                if !self.owner.check_stop_requested() {
                    return;
                }
            } else if self.owner.stop_aborted() {
                return;
            }
            let finished_ms = ms;
            self.work_boundary_labeled(r, encoder, label, finished_ms);
        }
        self.estimated_ms += ms;
    }

    /// An empty recording owned by these segments.
    pub(crate) fn encoder(&self, r: &crate::Renderer, label: Option<&str>) -> wgpu::CommandEncoder {
        let mut encoder = r.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label });
        if let Some(passes) = segment_passes(r) {
            let owner = self.owner.clone();
            let ctx = StreamContext::from_renderer(r);
            encoder.bound_passes(passes, Arc::new(move |encoder: &mut wgpu::CommandEncoder| {
                // The replacement inherits the bound from the recording encoder.
                let finished = std::mem::replace(encoder, ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bound_passes segment") }));
                owner.complete(&ctx, finished, false, 0., 0., true, true);
            }));
        }
        encoder
    }
    fn complete(&mut self, r: &crate::Renderer, encoder: wgpu::CommandEncoder) -> Option<wgpu::SubmissionIndex> {
        let ctx = StreamContext::from_renderer(r);
        self.owner.complete(&ctx, encoder, false, 0., 0., true, true)
    }
    /// Retire a complete recording chunk through the existing submission owner.
    /// Unlike a Vulkan native boundary, this also releases encoder host state.
    pub(crate) fn cut(&mut self, r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder) {
        self.cut_labeled(r, encoder, None);
    }
    pub(crate) fn cut_labeled(&mut self, r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, label: Option<&str>) -> Option<wgpu::SubmissionIndex> {
        let finished = std::mem::replace(encoder, self.encoder(r, label));
        self.complete(r, finished)
    }
    /// Keep a measured work budget at an actual queue-submit boundary, even
    /// when the packed frame upload defers and batches command validation.
    fn work_boundary_labeled(&mut self, r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, label: Option<&str>, next_est_ms: f64) -> Option<wgpu::SubmissionIndex> {
        let submitted_ms = self.estimated_ms;
        let finished = std::mem::replace(encoder, self.encoder(r, label));
        let ctx = StreamContext::from_renderer(r);
        let submission = self.owner.complete(&ctx, finished, true, submitted_ms, next_est_ms, true, true);
        self.submitted();
        submission
    }
    /// Variant used by `LivePacer`, which manages its own tighter in-flight window.
    pub(crate) fn work_boundary_labeled_paced(&mut self, r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, label: Option<&str>) -> Option<wgpu::SubmissionIndex> {
        let finished = std::mem::replace(encoder, self.encoder(r, label));
        let ctx = StreamContext::from_renderer(r);
        let submission = self.owner.complete(&ctx, finished, true, 0., 0., false, false);
        self.submitted();
        submission
    }
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool { self.state().encoders.is_empty() }
    #[cfg(test)]
    pub(crate) fn segmented(&self) -> bool { self.state().segmented }
    #[cfg(test)]
    fn stop_in_flight_len(&self) -> usize { self.state().stop_in_flight.len() }
    #[cfg(test)]
    fn max_stop_in_flight(&self) -> usize { self.state().max_stop_in_flight }
    #[cfg(test)]
    fn last_submission(&self) -> Option<wgpu::SubmissionIndex> { self.state().last_submission.clone() }
    pub(crate) fn push(&mut self, encoder: wgpu::CommandEncoder) { self.state().encoders.push((encoder, false)); }
    /// Close a sample with the caller's existing measured/validation boundaries.
    pub(crate) fn finish_sample(
        &mut self, r: &crate::Renderer, encoder: wgpu::CommandEncoder,
        batch: Option<&mut Batch<'_>>, submission_end: bool, retain: bool,
    ) -> (Option<wgpu::CommandEncoder>, Option<wgpu::SubmissionIndex>, f64) {
        let mut encoder = encoder;
        if let Some(batch) = batch {
            // A sample group end only marks the native recording: admission
            // already cuts actual submissions where the estimate needs one.
            if submission_end { encoder.submission_boundary(); }
            let mut state = self.state();
            state.encoders.push((encoder, false));
            if !state.segmented && retain { return (state.encoders.pop().map(|(encoder, _)| encoder), None, 0.); }
            for (encoder, submit_after) in state.encoders.drain(..) { batch.push_segment(encoder, submit_after); }
            (None, None, 0.)
        } else {
            if self.owner.stop_aborted() {
                let (last, finish_ms) = {
                    let mut state = self.state();
                    state.encoders.clear();
                    (state.last_submission.clone(), state.finish_ms)
                };
                self.submitted();
                return (None, last, finish_ms);
            }
            let submitted_ms = self.estimated_ms;
            let ctx = StreamContext::from_renderer(r);
            let mut queued: Vec<wgpu::CommandEncoder> = self.state().encoders.drain(..).map(|(encoder, _)| encoder).collect();
            queued.push(encoder);
            let total = queued.len();
            let mut last_submitted = None;
            for (idx, enc) in queued.into_iter().enumerate() {
                let is_last = idx + 1 == total;
                let est_ms = if is_last { submitted_ms } else { 0. };
                if let Some(sub) = self.owner.submit_now(&ctx, enc, est_ms, 0., true, is_last) {
                    last_submitted = Some(sub);
                } else if self.owner.stop_aborted() || ctx.errors.health().session.is_lost() {
                    break;
                }
            }
            self.submitted();
            let state = self.state();
            let finish_ms = state.finish_ms;
            let fence = if state.stop_aborted {
                state.last_submission.clone()
            } else {
                last_submitted
            };
            (None, fence, finish_ms)
        }
    }

    /// Synchronous interop consumes every preceding cut and the current
    /// recording. The replacement encoder establishes the frame's final fence.
    pub(crate) fn interop(&mut self, r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, label: &str)
        -> (Option<wgpu::SubmissionIndex>, f64)
    {
        let pending = std::mem::replace(encoder, self.encoder(r, Some(label)));
        self.submitted();
        let queued: Vec<wgpu::CommandEncoder> = {
            let mut state = self.state();
            state.stop_in_flight.clear();
            state.encoders.drain(..).map(|(encoder, _)| encoder).collect()
        };
        let (submission, elapsed) = Self::submit_encoders(r, queued.into_iter().chain(std::iter::once(pending)));
        let on_submit = {
            let mut state = self.state();
            if let Some(sub) = &submission {
                state.last_submission = Some(sub.clone());
            }
            state.on_submit.take()
        };
        if let Some(on_submit) = on_submit {
            on_submit();
        }
        (submission, elapsed)
    }

    #[cfg(test)]
    pub(crate) fn publish(
        r: &crate::Renderer, batch: Batch<'_>, upload: &wgpu::Buffer,
        bytes: &[u8], stream_ready: bool,
    ) -> anyhow::Result<(wgpu::SubmissionIndex, f64)> {
        let (submission, ms, _) = Self::publish_cancellable(r, batch, upload, bytes, stream_ready, None)?;
        Ok((submission.expect("nonempty sample batch"), ms))
    }

    pub(crate) fn publish_cancellable(
        r: &crate::Renderer, mut batch: Batch<'_>, upload: &wgpu::Buffer,
        bytes: &[u8], stream_ready: bool, stop: Option<&dyn crate::shot::StopSignal>,
    ) -> anyhow::Result<(Option<wgpu::SubmissionIndex>, f64, bool)> {
        profile_span!(_profile, "validate_publish_inclusive");
        r.errors.check()?;
        if !bytes.is_empty() { r.uploads.write_buffer(upload, 0, bytes); }
        let start = std::time::Instant::now();
        batch.uploads_published();
        let (submission, aborted) = batch.submit_cancellable(r, stream_ready, stop)?;
        Ok((submission, start.elapsed().as_secs_f64() * 1000., aborted))
    }

    /// Finish and submit synchronous cuts in recording order.
    pub(crate) fn submit_encoders(r: &crate::Renderer, encoders: impl IntoIterator<Item = wgpu::CommandEncoder>) -> (Option<wgpu::SubmissionIndex>, f64) {
        let mut last = None;
        let mut finish_ms = 0.;
        for encoder in encoders {
            if r.errors.health().session.is_lost() { break; }
            let (submission, elapsed) = Self::finish_encoder(&r.queue, encoder);
            last = Some(submission);
            finish_ms += elapsed;
        }
        (last, finish_ms)
    }

    /// Standalone preparation/install work keeps its existing single submission.
    pub(crate) fn submit(queue: &wgpu::Queue, encoder: wgpu::CommandEncoder) -> wgpu::SubmissionIndex {
        Self::finish_encoder(queue, encoder).0
    }

    /// Publish queue writes or surface loss while polling, without recording work.
    pub(crate) fn flush(queue: &wgpu::Queue) -> wgpu::SubmissionIndex {
        let mut ownership = Ownership::default();
        ownership.publish();
        Self::submit_commands(queue, &mut ownership, std::iter::empty())
    }

    fn finish_encoder(queue: &wgpu::Queue, encoder: wgpu::CommandEncoder) -> (wgpu::SubmissionIndex, f64) {
        let mut ownership = Ownership::default();
        ownership.record();
        // Streaming/interop uploads are queue writes made during preparation.
        ownership.publish();
        let start = std::time::Instant::now();
        let command = encoder.finish();
        let finish_ms = start.elapsed().as_secs_f64() * 1000.;
        ownership.finish();
        (Self::submit_commands(queue, &mut ownership, std::iter::once(command)), finish_ms)
    }

    fn submit_commands(
        queue: &wgpu::Queue, ownership: &mut Ownership,
        commands: impl ExactSizeIterator<Item = wgpu::CommandBuffer>,
    ) -> wgpu::SubmissionIndex {
        ownership.submit(commands.len());
        profile_span!(_profile, "queue_submit");
        #[cfg(feature = "frame-profile")]
        crate::frame_profile::count("queue_submissions", 1);
        #[cfg(test)]
        SUBMISSIONS.with(|count| count.set(count.get() + 1));
        queue.submit(commands)
    }
}

/// End an ordered GPU group without waiting for GPU completion. Metal owns
/// native pass/barrier buffers already during recording, so streaming groups
/// must be submitted here, rather than retained until the entire sample ends.
pub(crate) fn submission_boundary(r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, segments: &mut Segments) {
    submission_boundary_labeled(r, encoder, segments, None);
}
pub(crate) fn submission_boundary_labeled(r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, segments: &mut Segments, label: Option<&str>) {
    segments.state().segmented = true;
    if r.adapter_info.backend == wgpu::Backend::Vulkan { encoder.submission_boundary(); }
    else {
        segments.cut_labeled(r, encoder, label);
    }
}

/// Passes per recording segment, where the backend bounds unsubmitted native
/// command storage. Vulkan also bounds recordings before native encoding: a
/// single media recording can contain millions of indirect work blocks and fill
/// driver memory before anything is submitted. The existing ordered owner and
/// deferred validation window publish and retire those portions.
/// wgpu-hal Metal admits `METAL_UNSUBMITTED_BUFFERS`; wgpu-core
/// makes at most `NATIVE_BUFFERS_PER_PASS` per pass (barriers, the pass, then
/// following transfers). A deferred batch may hold `BATCH_WINDOW` finished
/// segments, and the recording itself one more.
fn segment_passes(r: &crate::Renderer) -> Option<u32> {
    match r.adapter_info.backend {
        wgpu::Backend::Metal => Some(METAL_SEGMENT_PASSES),
        wgpu::Backend::Vulkan => Some(crate::constants::VULKAN_RECORDING_PASSES),
        _ => None,
    }
}
const METAL_UNSUBMITTED_BUFFERS: u32 = 4096;
const NATIVE_BUFFERS_PER_PASS: u32 = 3;
pub(crate) const METAL_SEGMENT_PASSES: u32 = METAL_UNSUBMITTED_BUFFERS / NATIVE_BUFFERS_PER_PASS / (METAL_BATCH_WINDOW as u32 + 1) - 1;
/// Finished, unsubmitted segments a Metal batch holds while validating.
const METAL_BATCH_WINDOW: usize = crate::constants::COMMAND_FINISH_THREADS;
const _: () = assert!(METAL_SEGMENT_PASSES >= 64);

/// Portable validation ownership ledger. Finished commands remain owned by
/// wgpu after submission until the frame slot establishes its final fence.
#[derive(Default, Debug)]
struct Ownership {
    recorded: usize,
    finished: usize,
    submitted: usize,
    uploads: bool,
}
impl Ownership {
    fn record(&mut self) {
        assert!(!self.uploads, "recording after packed upload publication");
        self.recorded += 1;
    }
    fn publish(&mut self) {
        assert!(!self.uploads, "uploads published twice");
        self.uploads = true;
    }
    fn finish(&mut self) {
        assert!(self.finished < self.recorded, "finishing an unowned command");
        self.finished += 1;
    }
    fn submit(&mut self, count: usize) {
        assert!(self.uploads, "submission before packed uploads");
        assert!(self.submitted + count <= self.finished, "submission before finish");
        self.submitted += count;
    }
}

/// Final-fence ownership of a frame slot. Failed waits leave it pending;
/// rejected output may retire only after successful completion and mapping.
#[derive(Default, Debug)]
pub(crate) struct FlightOwnership { pending: bool, complete: bool }
impl FlightOwnership {
    pub(crate) fn submit(&mut self) {
        assert!(!self.pending, "reusing a slot before retirement");
        self.pending = true;
        self.complete = false;
    }
    pub(crate) fn complete(&mut self) {
        assert!(self.pending && !self.complete, "completion without pending flight");
        self.complete = true;
    }
    pub(crate) fn retire(&mut self) {
        assert!(self.pending && self.complete, "retirement before final fence");
        self.pending = false;
    }
}

struct Workers {
    senders: Vec<mpsc::Sender<wgpu::CommandEncoder>>,
    completed: Vec<mpsc::Receiver<wgpu::CommandBuffer>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.senders.clear();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

pub(crate) struct CommandFinish {
    workers: Mutex<Workers>,
}

impl CommandFinish {
    pub(crate) fn new() -> Self {
        // Metal encodes GPU-local timestamp event serials in finish order, so
        // keep validation ordered on one worker thread on macOS.
        let count = if cfg!(target_os = "macos") {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(crate::constants::COMMAND_FINISH_THREADS)
        };
        let mut completed = Vec::with_capacity(count);
        let mut senders = Vec::with_capacity(count);
        let mut threads = Vec::with_capacity(count);
        for index in 0..count {
            // Recording cannot block on completion: all packed uploads publish
            // after recording, before these exposure-sized queues are drained.
            let (tx, rx) = mpsc::channel::<wgpu::CommandEncoder>();
            let (completed_tx, completed_rx) = mpsc::channel();
            completed.push(completed_rx);
            threads.push(
                std::thread::Builder::new()
                    .name(format!("vork-command-{index}"))
                    .spawn(move || {
                        while let Ok(encoder) = rx.recv() {
                            if completed_tx.send(encoder.finish()).is_err() {
                                break;
                            }
                        }
                    })
                    .expect("spawn command validation worker"),
            );
            senders.push(tx);
        }
        Self {
            workers: Mutex::new(Workers {
                senders,
                completed,
                threads,
            }),
        }
    }

    /// `window` bounds finished, unsubmitted segments ([`batch_window`]).
    pub(crate) fn batch(&self, window: Option<usize>) -> Batch<'_> {
        Batch {
            workers: self.workers.lock().expect("command validation poisoned"),
            sent: 0,
            received: 0,
            submitted: 0,
            window,
            queued: std::collections::VecDeque::new(),
            submission_boundaries: std::collections::VecDeque::new(),
            ownership: Ownership::default(),
        }
    }
}

/// Finished segments a deferred batch may hold before submission, where the
/// backend bounds unsubmitted native command buffers.
pub(crate) fn batch_window(r: &crate::Renderer) -> Option<usize> {
    segment_passes(r).map(|_| crate::constants::COMMAND_FINISH_THREADS)
}

/// Own the worker lease through recording and drain submitted work on every exit.
pub(crate) struct Batch<'a> {
    workers: std::sync::MutexGuard<'a, Workers>,
    sent: usize,
    received: usize,
    submitted: usize,
    /// Segments beyond the window wait, unfinished, until earlier ones submit.
    window: Option<usize>,
    queued: std::collections::VecDeque<wgpu::CommandEncoder>,
    submission_boundaries: std::collections::VecDeque<usize>,
    ownership: Ownership,
}

impl Batch<'_> {
    /// Called only after the exposure's packed queue write (including an empty upload).
    fn uploads_published(&mut self) { self.ownership.publish(); }

    /// Submit ready validation prefixes in order.
    /// Validation may overlap later recording; submission never waits for the GPU
    /// unless a cancellable `stop` signal paces in-flight submissions.
    #[cfg(test)]
    fn submit(self, r: &crate::Renderer, stream_ready: bool) -> anyhow::Result<wgpu::SubmissionIndex> {
        let (submission, _) = self.submit_cancellable(r, stream_ready, None)?;
        Ok(submission.expect("nonempty sample batch"))
    }

    fn submit_cancellable(
        mut self,
        r: &crate::Renderer,
        stream_ready: bool,
        stop: Option<&dyn crate::shot::StopSignal>,
    ) -> anyhow::Result<(Option<wgpu::SubmissionIndex>, bool)> {
        let mut last = None;
        let mut commands = Vec::new();
        let mut in_flight: VecDeque<wgpu::SubmissionIndex> = VecDeque::new();
        let pace = |in_flight: &mut VecDeque<wgpu::SubmissionIndex>| -> anyhow::Result<bool> {
            let Some(stop) = stop else { return Ok(true); };
            if stop.requested() {
                return Ok(false);
            }
            while in_flight.len() >= CANCEL_IN_FLIGHT_LIMIT {
                let Some(oldest) = in_flight.pop_front() else { break };
                if !r.wait_or_stop(&oldest, stop)? {
                    return Ok(false);
                }
            }
            Ok(!stop.requested())
        };
        loop {
            while let Some(command) = self.next() {
                commands.push(command.expect("command validation worker stopped"));
                if self.at_submission_boundary() {
                    if !pace(&mut in_flight)? {
                        commands.clear();
                        return Ok((last, true));
                    }
                    let sub = self.submit_commands(r, &mut commands)?;
                    if stop.is_some() { in_flight.push_back(sub.clone()); }
                    last = Some(sub);
                    continue;
                }
                // Cold/ GPU-bound flights validate before submission. Interleaving
                // small queue submissions with driver replay can stall both paths.
                if !stream_ready { continue; }
                // Native recording markers stay inside the submitted batch.
                // Submit ready CPU prefixes while later validation finishes.
                while self.received < self.sent {
                    let index = self.received % self.workers.completed.len();
                    match self.workers.completed[index].try_recv() {
                        Ok(command) => {
                            self.received += 1;
                            self.ownership.finish();
                            commands.push(command);
                            if self.at_submission_boundary() { break; }
                        }
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => panic!("command validation worker stopped"),
                    }
                }
                if !pace(&mut in_flight)? {
                    commands.clear();
                    return Ok((last, true));
                }
                let sub = self.submit_commands(r, &mut commands)?;
                if stop.is_some() { in_flight.push_back(sub.clone()); }
                last = Some(sub);
            }
            // A bounded window submits what it holds before validating more.
            if !commands.is_empty() {
                if !pace(&mut in_flight)? {
                    commands.clear();
                    return Ok((last, true));
                }
                let sub = self.submit_commands(r, &mut commands)?;
                if stop.is_some() { in_flight.push_back(sub.clone()); }
                last = Some(sub);
            }
            // Submission refilled the window; finish once nothing remains.
            if self.received == self.sent { break; }
        }
        Ok((last, false))
    }
    fn submit_commands(&mut self, r: &crate::Renderer, commands: &mut Vec<wgpu::CommandBuffer>) -> anyhow::Result<wgpu::SubmissionIndex> {
        r.errors.check()?;
        self.submitted += commands.len();
        let submission = Segments::submit_commands(&r.queue, &mut self.ownership, commands.drain(..));
        r.errors.check()?;
        self.refill();
        Ok(submission)
    }
    fn at_submission_boundary(&mut self) -> bool {
        if self.submission_boundaries.front() != Some(&self.received) { return false; }
        self.submission_boundaries.pop_front();
        true
    }
    #[cfg(test)]
    fn push(&mut self, encoder: wgpu::CommandEncoder) {
        self.push_segment(encoder, false);
    }
    fn push_segment(&mut self, encoder: wgpu::CommandEncoder, submit_after: bool) {
        if submit_after { self.submission_boundaries.push_back(self.sent + self.queued.len() + 1); }
        self.queued.push_back(encoder);
        self.ownership.record();
        self.refill();
    }
    /// Validate queued segments while the window has room.
    fn refill(&mut self) {
        while self.window.is_none_or(|window| self.sent - self.submitted < window) {
            let Some(encoder) = self.queued.pop_front() else { break };
            self.workers.senders[self.sent % self.workers.senders.len()]
                .send(encoder)
                .expect("command validation worker stopped");
            self.sent += 1;
        }
    }
    fn next(&mut self) -> Option<Result<wgpu::CommandBuffer, mpsc::RecvError>> {
        if self.received == self.sent { return None; }
        let index = self.received % self.workers.completed.len();
        self.received += 1;
        let result = self.workers.completed[index].recv();
        self.ownership.finish();
        Some(result)
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        // Drop any unfinished encoders that were never dispatched to workers
        // (e.g. when a cancellable submission stopped early).
        self.queued.clear();
        // A preparation error can leave earlier groups validating. Collect their
        // results before another exposure leases the same completion channels.
        while self.next().is_some() {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::util::DeviceExt;

    #[test]
    #[ignore = "requires real Metal GPU; scripts/check-metal-contracts"]
    fn metal_contract_completion_and_error() -> anyhow::Result<()> {
        let r = crate::metal_contract_renderer()?;
        let output = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("completion contract"), size: 4, mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        r.queue.write_buffer(&output, 0, &37u32.to_le_bytes());
        let target = r.queue.submit([]);
        let (tx, rx) = mpsc::channel();
        output.map_async(wgpu::MapMode::Read, .., move |result| { tx.send(result).unwrap(); });
        r.wait(Some(target))?;
        // Mapping completion may require polling after the fixed submission fence.
        r.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        assert_eq!(&*output.get_mapped_range(..), &37u32.to_le_bytes());
        output.unmap();
        r.wait(Some(r.queue.submit([])))?;
        // Deliberate device destruction is isolated to this test's device. No
        // watchdog hang or shared-desktop GPU reset is needed to test delivery.
        r.device.destroy();
        let _ = r.device.poll(wgpu::PollType::Poll);
        let error = r.wait(None).expect_err("lost device must reject completion");
        assert_eq!(crate::failure::exit_code(&error), 4);
        assert!(format!("{error:#}").contains("GPU device lost"));
        Ok(())
    }

    #[test]
    #[ignore = "requires real Metal GPU; scripts/check-metal-contracts"]
    fn metal_contract_timestamp_reuse_and_signal_retention() -> anyhow::Result<()> {
        let r = crate::metal_contract_renderer()?;
        let shader = r.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("timestamp ordering contract"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage, read_write> out: array<f32>;\n\
                 @group(0) @binding(1) var<uniform> iters: u32;\n\
                 @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {\n\
                     var x = f32(id.x) * 0.001 + 0.1;\n\
                     for (var i = 0u; i < iters; i = i + 1u) {\n\
                         x = sin(x * 1.0001 + f32(i & 1023u) * 0.00013) + cos(x * 0.9999);\n\
                     }\n\
                     out[id.x] = x;\n\
                 }"
                .into(),
            ),
        });
        let pipeline = r.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("timestamp ordering contract"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        // Separate outputs so Metal has no automatic buffer hazard between the two passes.
        let out_short = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 4096 * 4, mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_long = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 4096 * 4, mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let iters_short = r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: &1_000u32.to_le_bytes(), usage: wgpu::BufferUsages::UNIFORM,
        });
        let iters_long = r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: &200_000u32.to_le_bytes(), usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg_short = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: out_short.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: iters_short.as_entire_binding() },
            ],
        });
        let bg_long = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: out_long.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: iters_long.as_entire_binding() },
            ],
        });
        let queries = r.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("timestamp reuse contract"), ty: wgpu::QueryType::Timestamp, count: 2,
        });
        let resolve = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 512, mapped_at_creation: false,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        });
        let read = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 32, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        for iter in 0..8 {
            let mut enc = r.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("timestamp reuse contract"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("short pass"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg_short, &[]);
                pass.dispatch_workgroups(64, 1, 1);
            }
            enc.resolve_query_set(&queries, 0..2, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &read, 0, 16);
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("long pass"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg_long, &[]);
                pass.dispatch_workgroups(64, 1, 1);
            }
            enc.resolve_query_set(&queries, 0..2, &resolve, 256);
            enc.copy_buffer_to_buffer(&resolve, 256, &read, 16, 16);
            let submission = r.queue.submit([enc.finish()]);
            let (tx, rx) = mpsc::channel();
            read.map_async(wgpu::MapMode::Read, .., move |result| { tx.send(result).unwrap(); });
            r.wait(Some(submission))?;
            r.device.poll(wgpu::PollType::wait_indefinitely())?;
            rx.recv()??;
            let ticks: [u64; 4] = bytemuck::pod_read_unaligned(&read.get_mapped_range(..));
            read.unmap();
            assert!(ticks.iter().all(|&t| t != 0 && t != u64::MAX), "iter {iter}: unwritten ticks {ticks:?}");
            assert!(ticks[1] >= ticks[0] && ticks[3] >= ticks[2] && ticks[2] >= ticks[1],
                "iter {iter}: out-of-order reused timestamps {ticks:?}");
            let d_short = ticks[1] - ticks[0];
            let d_long = ticks[3] - ticks[2];
            assert!(d_long > d_short.saturating_mul(2),
                "iter {iter}: long pass ({d_long}) was not ordered distinctly from short pass ({d_short}): {ticks:?}");
        }
        // Submit GPU work followed by an empty Signal submission, then drop the
        // device immediately while the signal is still in flight. Retained
        // references must keep the signal event valid, and a successor renderer
        // must immediately acquire and use the GPU.
        let mut enc = r.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg_long, &[]);
            pass.dispatch_workgroups(64, 1, 1);
        }
        r.queue.submit([enc.finish()]);
        let _ = r.queue.submit([]);
        drop(r);

        let next = crate::metal_contract_renderer()?;
        let check = next.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("next worker probe"), size: 4, mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        next.queue.write_buffer(&check, 0, &99u32.to_le_bytes());
        let target = next.queue.submit([]);
        let (tx, rx) = mpsc::channel();
        check.map_async(wgpu::MapMode::Read, .., move |result| { tx.send(result).unwrap(); });
        next.wait(Some(target))?;
        next.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        assert_eq!(&*check.get_mapped_range(..), &99u32.to_le_bytes());
        check.unmap();
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn sample_owner_preserves_packed_uploads_interop_and_final_fence() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        let finish = CommandFinish::new();
        let expected: Vec<u32> = (0..32).map(|sample| sample * 1664525 + 1013904223).collect();
        let source = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 128, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });
        let output = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 128, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        // The same raw sample identities cross streaming, deferred validation,
        // and an interop drain. Packed bytes publish only after recording.
        for deferred in [false, true] {
            let mut segments = Segments::default();
            segments.begin(!deferred);
            let mut batch = deferred.then(|| finish.batch(None));
            if deferred { r.queue.write_buffer(&source, 0, &[0; 128]); }
            else { r.queue.write_buffer(&source, 0, bytemuck::cast_slice(&expected)); }
            let mut recording = None;
            let mut final_submission = None;
            for sample in 0..32 {
                let mut encoder = recording.take().unwrap_or_else(|| r.device.create_command_encoder(&Default::default()));
                encoder.copy_buffer_to_buffer(&source, sample * 4, &output, sample * 4, 4);
                let (next, submission, _) = segments.finish_sample(&r, encoder, batch.as_mut(), sample % 8 == 7, sample % 4 != 3);
                recording = next;
                if submission.is_some() { final_submission = submission; }
            }
            assert!(recording.is_none());
            if let Some(batch) = batch {
                // A GPU-bound flight defers validation. Group ends of uncharged
                // work stay native markers: the whole flight is one submission.
                let before = submission_count();
                final_submission = Some(Segments::publish(&r, batch, &source, bytemuck::cast_slice(&expected), false)?.0);
                assert_eq!(submission_count() - before, 1);
            }
            r.wait(final_submission)?;
            let (tx, rx) = mpsc::channel();
            output.map_async(wgpu::MapMode::Read, .., move |result| { tx.send(result).unwrap(); });
            r.wait(None)?;
            rx.recv()??;
            assert_eq!(&*output.get_mapped_range(..), bytemuck::cast_slice::<u32, u8>(&expected));
            output.unmap();
        }
        // Charge eight cheap copies as individually slow passes in a single
        // sample. Admission must cut the native queue without sample group ends.
        let mut segments = Segments::default();
        segments.begin(false);
        let mut batch = finish.batch(None);
        let mut encoder = segments.encoder(&r, None);
        for word in 0..8 {
            segments.admit(&r, &mut encoder, crate::raster_budget::TARGET_MS / 2.);
            encoder.copy_buffer_to_buffer(&source, word * 4, &output, word * 4, 4);
        }
        segments.finish_sample(&r, encoder, Some(&mut batch), true, false);
        let before = submission_count();
        let (fence, _) = Segments::publish(&r, batch, &source, &[], false)?;
        assert_eq!(submission_count() - before, 4);
        r.wait(Some(fence))?;
        // The estimate spans samples: 32 samples charged a quarter of the
        // budget each coalesce into eight submissions, whatever their group ends.
        let mut segments = Segments::default();
        segments.begin_frame();
        let mut batch = finish.batch(None);
        let mut recording = None;
        for sample in 0..32u64 {
            segments.begin(false);
            let mut encoder = recording.take().unwrap_or_else(|| segments.encoder(&r, None));
            segments.admit(&r, &mut encoder, crate::raster_budget::TARGET_MS / 4.);
            encoder.copy_buffer_to_buffer(&source, sample * 4, &output, sample * 4, 4);
            recording = segments.finish_sample(&r, encoder, Some(&mut batch), true, sample % 4 != 3).0;
        }
        assert!(recording.is_none());
        let before = submission_count();
        let (fence, _) = Segments::publish(&r, batch, &source, &[], false)?;
        assert_eq!(submission_count() - before, 8);
        r.wait(Some(fence))?;
        // Interop drains retained work, then the post-interop encoder owns the
        // final fence even when it contains no additional colour work.
        let mut segments = Segments::default();
        segments.begin(false);
        let mut retained = r.device.create_command_encoder(&Default::default());
        retained.clear_buffer(&output, 0, None);
        retained.copy_buffer_to_buffer(&source, 0, &output, 0, 128);
        segments.push(retained);
        let (interop, _) = segments.interop(&r, &mut r.device.create_command_encoder(&Default::default()), "after interop");
        r.wait(interop)?;
        segments.begin(true);
        let (_, final_fence, _) = segments.finish_sample(&r, r.device.create_command_encoder(&Default::default()), None, true, false);
        assert!(final_fence.is_some());
        r.wait(final_fence)?;
        let (tx, rx) = mpsc::channel();
        output.map_async(wgpu::MapMode::Read, .., move |result| { tx.send(result).unwrap(); });
        r.wait(None)?;
        rx.recv()??;
        assert_eq!(&*output.get_mapped_range(..), bytemuck::cast_slice::<u32, u8>(&expected));
        output.unmap();
        let standalone = Segments::submit(&r.queue, r.device.create_command_encoder(&Default::default()));
        r.wait(Some(standalone))?;
        r.wait(Some(Segments::flush(&r.queue)))?;
        r.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn recordings_with_more_passes_than_native_admission_complete_in_order() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        let finish = CommandFinish::new();
        let source = r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&(0..64u32).collect::<Vec<_>>()),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });
        let output = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 4, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        // Every pass costs native command buffers on Metal; this recording
        // needs several times the queue's unsubmitted admission.
        let passes = METAL_UNSUBMITTED_BUFFERS as usize * 2;
        for (stream, batched, stream_ready) in [(true, false, false), (false, false, false), (false, true, false), (false, true, true)] {
            let mut segments = Segments::default();
            segments.begin(stream);
            let mut batch = batched.then(|| finish.batch(batch_window(&r)));
            let mut encoder = segments.encoder(&r, None);
            for pass in 0..passes {
                drop(encoder.begin_compute_pass(&Default::default()));
                // Later copies overwrite earlier ones only in recording order.
                if pass % 61 == 0 { encoder.copy_buffer_to_buffer(&source, (pass / 61 % 64) as u64 * 4, &output, 0, 4); }
                if let Some(passes) = segment_passes(&r) { assert!(encoder.segment_passes().unwrap() <= passes); }
            }
            let expected = ((passes - 1) / 61 % 64) as u32;
            let (recording, submission, _) = segments.finish_sample(&r, encoder, batch.as_mut(), true, false);
            assert!(recording.is_none());
            let submission = match batch {
                Some(batch) => Some(Segments::publish(&r, batch, &source, &[], stream_ready)?.0),
                None => submission,
            };
            r.wait(submission)?;
            let (tx, rx) = mpsc::channel();
            output.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
            r.wait(None)?;
            rx.recv()??;
            assert_eq!(&*output.get_mapped_range(..), &expected.to_le_bytes(), "stream {stream} batch {batched}");
            output.unmap();
        }
        r.errors.check()?;
        Ok(())
    }

    #[test]
    fn final_fence_owns_resources_even_after_error() {
        let mut flight = FlightOwnership::default();
        for _ in 0..3 {
            flight.submit();
            // A failed poll/partial submission cannot establish completion.
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| flight.retire())).is_err());
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| flight.submit())).is_err());
            flight.complete();
            flight.retire();
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Event { Record, Upload, Finish, Submit(usize), Fence, Retire }

    fn replay(events: &[Event]) -> Ownership {
        let mut owner = Ownership::default();
        let mut flight = FlightOwnership::default();
        for event in events {
            match *event {
                Event::Record => owner.record(),
                Event::Upload => owner.publish(),
                Event::Finish => owner.finish(),
                Event::Submit(n) => {
                    owner.submit(n);
                    if !flight.pending { flight.submit(); }
                }
                Event::Fence => flight.complete(),
                Event::Retire => flight.retire(),
            }
        }
        owner
    }

    #[test]
    fn ownership_event_log() {
        use Event::*;
        // Validation may finish before publication. Ready prefixes submit in
        // order; resources retire only after the final completion fence.
        let owner = replay(&[Record, Record, Finish, Upload, Submit(1), Finish, Submit(1), Fence, Retire]);
        assert_eq!((owner.recorded, owner.finished, owner.submitted), (2, 2, 2));
        // Preparation/finish failure drains results without publishing commands.
        let abandoned = replay(&[Record, Record, Finish, Finish]);
        assert_eq!((abandoned.finished, abandoned.submitted), (2, 0));
        for invalid in [vec![Record, Finish, Submit(1)],
            vec![Record, Upload, Submit(1)], vec![Finish],
            vec![Upload, Upload], vec![Upload, Record],
            vec![Record, Finish, Upload, Submit(1), Submit(1)],
            vec![Record, Finish, Upload, Submit(1), Retire],
            vec![Fence], vec![Record, Finish, Upload, Submit(1), Fence, Retire, Retire]] {
            assert!(std::panic::catch_unwind(|| replay(&invalid)).is_err(), "accepted {invalid:?}");
        }
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn streaming_groups_publish_before_the_sample_finishes() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        let source = r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&[11u32, 29]),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let output = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 8, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        let mut segments = Segments::default();
        segments.begin(true);
        // The second group has not even been recorded when the first is
        // published. No GPU wait, poll, or collection occurs between groups.
        for index in 0..2 {
            let mut encoder = r.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&source, index * 4, &output, index * 4, 4);
            segments.complete(&r, encoder);
            assert!(segments.is_empty(), "completed streaming groups must not accumulate native buffers");
        }
        assert!(segments.segmented());
        let (tx, rx) = mpsc::channel();
        output.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
        r.wait(Some(r.queue.submit([])))?;
        rx.recv()??;
        assert_eq!(&*output.get_mapped_range(..), bytemuck::cast_slice::<u32, u8>(&[11u32, 29]));
        output.unmap();
        // Deferred uploads must retain the opposite policy until publication.
        segments.begin(false);
        segments.complete(&r, r.device.create_command_encoder(&Default::default()));
        assert_eq!(segments.state().encoders.len(), 1);
        r.wait(Segments::submit_encoders(&r, segments.state().encoders.drain(..).map(|(encoder, _)| encoder)).0)?;
        r.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn read_only_depth_across_native_cuts_preserves_contents() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        let depth = r.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("read-only depth across native cuts"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = depth.create_view(&Default::default());
        let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = r.device.create_command_encoder(&Default::default());
        for ops in [Some(wgpu::Operations {
            load: wgpu::LoadOp::Clear(0.375), store: wgpu::StoreOp::Store,
        }), None, None] {
            {
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear then read-only depth"),
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &view, depth_ops: ops, stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            encoder.submission_boundary();
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &depth, mip_level: 0,
                origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::DepthOnly },
            wgpu::TexelCopyBufferInfo { buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(1) } },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let submission = r.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
        r.wait(Some(submission))?;
        rx.recv()??;
        assert_eq!(f32::from_le_bytes(readback.get_mapped_range(..)[..4].try_into()?), 0.375);
        readback.unmap();
        r.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn many_native_recording_cuts_preserve_barriers_and_fence() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        let values: Vec<u32> = (0..1024).collect();
        let source = r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("native cut values"),
            contents: bytemuck::cast_slice(&values),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let scratch = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reused across native cuts"), size: 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("all native cut results"), size: values.len() as u64 * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        // One core encoder, thousands of native cuts, and RAW/WAR dependencies
        // through one scratch buffer. Check every result, not just the last copy.
        for small_submissions in [false,true] {for repetition in 0..3 {
            let started=std::time::Instant::now();
            let mut encoder = r.device.create_command_encoder(&Default::default());
            for index in 0..values.len() as u64 {
                encoder.copy_buffer_to_buffer(&source, index * 4, &scratch, 0, 4);
                encoder.submission_boundary();
                encoder.copy_buffer_to_buffer(&scratch, 0, &readback, index * 4, 4);
                encoder.submission_boundary();
                // Every call is below the native-buffer budget; collectively
                // these must obey the same pending bound as one large call.
                if small_submissions {
                    r.queue.submit([encoder.finish()]);
                    encoder=r.device.create_command_encoder(&Default::default());
                }
            }
            let submission = r.queue.submit([encoder.finish()]);
            let (tx, rx) = mpsc::channel();
            readback.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
            r.wait(Some(submission))?;
            rx.recv()??;
            assert_eq!(&*readback.get_mapped_range(..), bytemuck::cast_slice::<u32, u8>(&values));
            readback.unmap();
            eprintln!("native backlog small_submissions={small_submissions} repetition={repetition} completion_ms={:.3}",started.elapsed().as_secs_f64()*1000.);
        }}
        r.wait(Some(r.queue.submit([])))?;
        r.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn abandoned_batches_and_native_boundaries_preserve_order() -> anyhow::Result<()> {
        let renderer = crate::test_renderer()?;
        let finish = CommandFinish::new();
        let source = renderer
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ordered worker values"),
                contents: bytemuck::cast_slice(&(0..(crate::constants::COMMAND_FINISH_THREADS * 3) as u32).collect::<Vec<_>>()),
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        let output = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stage = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ordered native submission stage"), size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for (count, stream) in [(crate::constants::COMMAND_FINISH_THREADS * 3, false),
            (crate::constants::COMMAND_FINISH_THREADS * 3, true), (1, false), (1, true)] {
            // Model a preparation error after some groups have been handed off.
            let mut abandoned = finish.batch(None);
            abandoned.push(renderer.device.create_command_encoder(&Default::default()));
            drop(abandoned);
            let mut batch = finish.batch(None);
            for index in 0..count {
                let mut encoder = renderer.device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(&source, index as u64 * 4, &stage, 0, 4);
                encoder.submission_boundary();
                encoder.copy_buffer_to_buffer(&stage, 0, &output, 0, 4);
                encoder.submission_boundary();
                encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 4);
                batch.push(encoder);
            }
            batch.uploads_published();
            let submission = batch.submit(&renderer, stream)?;
            let (tx, rx) = mpsc::channel();
            readback.map_async(wgpu::MapMode::Read, .., move |result| {
                let _ = tx.send(result);
            });
            renderer.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })?;
            rx.recv()??;
            let mapped = readback.get_mapped_range(..);
            assert_eq!(
                u32::from_le_bytes(mapped[..4].try_into().unwrap()),
                count as u32 - 1
            );
            drop(mapped);
            readback.unmap();
        }
        // Even an empty native submission must signal its lifetime fence.
        renderer.wait(Some(renderer.queue.submit([])))?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn cancellable_batch_stops_submitting_remaining_segments_when_signaled() -> anyhow::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct StopAfterChecks {
            checks: AtomicUsize,
            stop_at: usize,
        }
        impl crate::shot::StopSignal for StopAfterChecks {
            fn requested(&self) -> bool {
                self.checks.fetch_add(1, Ordering::AcqRel) + 1 >= self.stop_at
            }
            fn superseding(&self) -> bool { true }
        }
        let r = crate::test_renderer()?;
        let source = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cancel source"), size: 16,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let finish = CommandFinish::new();
        let mut batch = finish.batch(batch_window(&r));
        for _ in 0..8 {
            batch.push_segment(r.device.create_command_encoder(&Default::default()), true);
        }
        let stop = StopAfterChecks { checks: AtomicUsize::new(0), stop_at: 3 };
        let before = submission_count();
        let (last, _, aborted) = Segments::publish_cancellable(&r, batch, &source, &[], false, Some(&stop))?;
        let submitted = submission_count() - before;
        assert!(aborted, "batch must report aborted when stop fires mid-submission");
        assert!(submitted < 8, "cancelled batch must stop queueing remaining segments (submitted {submitted}/8)");
        if let Some(sub) = last {
            r.wait(Some(sub))?;
        }
        r.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn cancellable_stream_pass_count_cuts_pace_in_flight_and_return_latest_fence() -> anyhow::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct StopAtSubmissions {
            baseline: usize,
            stop_at_delta: usize,
            checks: AtomicUsize,
        }
        impl crate::shot::StopSignal for StopAtSubmissions {
            fn requested(&self) -> bool {
                self.checks.fetch_add(1, Ordering::AcqRel);
                submission_count() - self.baseline >= self.stop_at_delta
            }
            fn superseding(&self) -> bool { true }
        }

        let r = crate::test_renderer()?;
        let Some(passes_per_segment) = segment_passes(&r) else {
            return Ok(());
        };
        let expected: Vec<u32> = (1..=16u32).map(|v| v * 0x10203 + 7).collect();
        let source = r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stream cancel source"),
            contents: bytemuck::cast_slice(&expected),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let output = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stream cancel output"),
            size: (expected.len() * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let read_output = |r: &crate::Renderer| -> anyhow::Result<Vec<u32>> {
            let (tx, rx) = mpsc::channel();
            output.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
            r.wait(None)?;
            rx.recv()??;
            let words: Vec<u32> = bytemuck::pod_collect_to_vec(&output.get_mapped_range(..));
            output.unmap();
            Ok(words)
        };
        let clear_output = |r: &crate::Renderer| -> anyhow::Result<()> {
            let mut enc = r.device.create_command_encoder(&Default::default());
            enc.clear_buffer(&output, 0, None);
            r.wait(Some(Segments::submit(&r.queue, enc)))?;
            Ok(())
        };

        let fill_and_cut = |encoder: &mut wgpu::CommandEncoder| {
            while encoder.segment_passes().unwrap() < passes_per_segment {
                drop(encoder.begin_compute_pass(&Default::default()));
            }
            // One more pass exceeds the per-segment limit and trips bound_passes.
            drop(encoder.begin_compute_pass(&Default::default()));
        };

        // 1) Repeated automatic bound_passes cuts before any measured boundary,
        //    plus final sample submission: GPU in-flight queue depth must stay
        //    <= CANCEL_IN_FLIGHT_LIMIT at every submission.
        clear_output(&r)?;
        let baseline = submission_count();
        let stop = Arc::new(StopAtSubmissions {
            baseline,
            stop_at_delta: usize::MAX,
            checks: AtomicUsize::new(0),
        });
        let retired = Arc::new(AtomicUsize::new(0));
        let mut segments = Segments::default();
        segments.begin_frame();
        segments.set_stop(Some(stop.clone()));
        segments.begin(true);
        let mut encoder = segments.encoder(&r, Some("pass-count stream"));
        let cut_count = 5usize;
        for seg in 0..=cut_count {
            let prev_subs = submission_count();
            if seg > 0 {
                let in_flight_now = (prev_subs - baseline).saturating_sub(retired.load(Ordering::Acquire));
                assert!(
                    in_flight_now <= CANCEL_IN_FLIGHT_LIMIT,
                    "live GPU in-flight count {in_flight_now} exceeded CANCEL_IN_FLIGHT_LIMIT ({CANCEL_IN_FLIGHT_LIMIT}) after cut {seg}"
                );
            }
            encoder.copy_buffer_to_buffer(&source, (seg * 4) as u64, &output, (seg * 4) as u64, 4);
            let done = Arc::clone(&retired);
            encoder.on_submitted_work_done(move || { done.fetch_add(1, Ordering::Release); });
            if seg < cut_count {
                fill_and_cut(&mut encoder);
            }
        }
        assert!(
            stop.checks.load(Ordering::Acquire) >= cut_count,
            "automatic bound_passes cuts must check cancellation pacing (got {} checks for {cut_count} cuts)",
            stop.checks.load(Ordering::Acquire)
        );
        let checks_before_finish = stop.checks.load(Ordering::Acquire);
        let (_, final_fence, _) = segments.finish_sample(&r, encoder, None, true, false);
        assert!(
            stop.checks.load(Ordering::Acquire) > checks_before_finish,
            "finish_sample must also enforce cancellation pacing"
        );
        assert!(
            segments.max_stop_in_flight() <= CANCEL_IN_FLIGHT_LIMIT,
            "tracked stop_in_flight peaked at {}, exceeding CANCEL_IN_FLIGHT_LIMIT ({CANCEL_IN_FLIGHT_LIMIT})",
            segments.max_stop_in_flight()
        );
        assert!(segments.stop_in_flight_len() <= CANCEL_IN_FLIGHT_LIMIT);
        assert_eq!(submission_count() - baseline, cut_count + 1);
        let final_fence = final_fence.expect("completed streaming sample must return final fence");
        assert_eq!(
            format!("{final_fence:?}"),
            format!("{:?}", segments.last_submission().expect("last submission recorded"))
        );
        r.wait(Some(final_fence))?;
        let words = read_output(&r)?;
        assert_eq!(&words[..=cut_count], &expected[..=cut_count]);

        // 2) Cancellation after automatic bound_passes cuts following an earlier
        //    admit boundary must stop queueing further cuts and return the latest
        //    bound_passes submission fence (not the older admit fence).
        clear_output(&r)?;
        let baseline = submission_count();
        let stop = Arc::new(StopAtSubmissions {
            baseline,
            stop_at_delta: 3, // allow admit (#1) + cut 1 (#2) + cut 2 (#3), then abort cut 3
            checks: AtomicUsize::new(0),
        });
        let mut segments = Segments::default();
        segments.begin_frame();
        segments.set_stop(Some(stop.clone()));
        segments.begin(true);
        let mut encoder = segments.encoder(&r, Some("admit then pass-count cancel"));
        // Trigger one measured admit submission (#1).
        encoder.copy_buffer_to_buffer(&source, 0, &output, 0, 4);
        segments.admit(&r, &mut encoder, crate::raster_budget::DISPATCH_TARGET_MS);
        segments.admit(&r, &mut encoder, crate::raster_budget::DISPATCH_TARGET_MS);
        assert_eq!(submission_count() - baseline, 1);
        let earlier_fence = format!("{:?}", segments.last_submission().expect("admit fence"));

        // Now trigger 5 automatic pass-count cuts with NO admit calls.
        for seg in 1..=5usize {
            encoder.copy_buffer_to_buffer(&source, (seg * 4) as u64, &output, (seg * 4) as u64, 4);
            fill_and_cut(&mut encoder);
        }
        encoder.copy_buffer_to_buffer(&source, 24, &output, 24, 4);
        let subs_before_finish = submission_count() - baseline;
        assert_eq!(subs_before_finish, 3, "cancellation during bound_passes must stop queueing further cuts");
        assert!(segments.stop_aborted(), "cancelled bound_passes cut must mark stream aborted");
        assert!(segments.max_stop_in_flight() <= CANCEL_IN_FLIGHT_LIMIT);
        let latest_cut_fence = format!("{:?}", segments.last_submission().expect("latest cut fence"));
        assert_ne!(latest_cut_fence, earlier_fence);
        let (_, cancel_fence, _) = segments.finish_sample(&r, encoder, None, true, false);
        assert_eq!(submission_count() - baseline, 3, "aborted finish_sample must not submit");
        let cancel_fence = cancel_fence.expect("cancelled stream must return latest submitted fence");
        assert_eq!(
            format!("{cancel_fence:?}"),
            latest_cut_fence,
            "cancelled stream must return the latest bound_passes fence, not the stale earlier admit fence"
        );
        r.wait(Some(cancel_fence))?;
        let words = read_output(&r)?;
        assert_eq!(&words[..3], &expected[..3], "submitted cuts before abort must complete before returned fence");
        assert_eq!(&words[3..7], &[0, 0, 0, 0], "aborted cuts and final encoder must never execute");

        // 3) Cancellation firing right before finish_sample after bound_passes cuts
        //    must not submit the final encoder and must return the last cut's fence.
        clear_output(&r)?;
        let baseline = submission_count();
        let stop = Arc::new(StopAtSubmissions {
            baseline,
            stop_at_delta: 2, // allow cut 1 (#1) + cut 2 (#2), then abort at finish_sample
            checks: AtomicUsize::new(0),
        });
        let mut segments = Segments::default();
        segments.begin_frame();
        segments.set_stop(Some(stop.clone()));
        segments.begin(true);
        let mut encoder = segments.encoder(&r, Some("cancel at final sample"));
        for seg in 0..2usize {
            encoder.copy_buffer_to_buffer(&source, (seg * 4) as u64, &output, (seg * 4) as u64, 4);
            fill_and_cut(&mut encoder);
        }
        assert_eq!(submission_count() - baseline, 2);
        let latest_cut_fence = format!("{:?}", segments.last_submission().expect("cut 2 fence"));
        encoder.copy_buffer_to_buffer(&source, 8, &output, 8, 4);
        let (_, cancel_fence, _) = segments.finish_sample(&r, encoder, None, true, false);
        assert_eq!(submission_count() - baseline, 2, "final sample must abort instead of submitting after stop");
        assert!(segments.stop_aborted());
        assert!(segments.max_stop_in_flight() <= CANCEL_IN_FLIGHT_LIMIT);
        let cancel_fence = cancel_fence.expect("final-sample abort must return last bound_passes cut fence");
        assert_eq!(format!("{cancel_fence:?}"), latest_cut_fence);
        r.wait(Some(cancel_fence))?;
        let words = read_output(&r)?;
        assert_eq!(&words[..2], &expected[..2]);
        assert_eq!(words[2], 0, "aborted final encoder must not execute");

        r.errors.check()?;
        Ok(())
    }

    #[test]
    fn segments_on_submit_fires_once_on_first_submission_and_clears_on_begin_frame() {
        let (device, queue) = wgpu::Device::noop(&Default::default());
        let ctx = StreamContext {
            device: device.clone(),
            queue,
            errors: crate::gpu_memory::Errors::install(&device, Default::default()),
            backend: wgpu::Backend::Noop,
        };
        let mut segments = Segments::default();
        segments.begin_frame();
        segments.begin(true);

        let fired = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let f1 = Arc::clone(&fired);
        segments.set_on_submit(Some(Box::new(move || {
            f1.fetch_add(1, Ordering::AcqRel);
        })));

        let enc1 = device.create_command_encoder(&Default::default());
        assert!(segments.owner.submit_now(&ctx, enc1, 0., 0., false, false).is_some());
        assert_eq!(fired.load(Ordering::Acquire), 1, "first submission must fire on_submit hook");

        let enc2 = device.create_command_encoder(&Default::default());
        assert!(segments.owner.submit_now(&ctx, enc2, 0., 0., false, false).is_some());
        assert_eq!(fired.load(Ordering::Acquire), 1, "on_submit hook must be one-shot");

        let f2 = Arc::clone(&fired);
        segments.set_on_submit(Some(Box::new(move || {
            f2.fetch_add(1, Ordering::AcqRel);
        })));
        segments.begin_frame();
        let enc3 = device.create_command_encoder(&Default::default());
        assert!(segments.owner.submit_now(&ctx, enc3, 0., 0., false, false).is_some());
        assert_eq!(fired.load(Ordering::Acquire), 1, "begin_frame must discard any unfired prior hook");
    }
}

// Per-test-thread counts exclude unrelated renderers running in parallel.
#[cfg(test)]
thread_local! {
    static SUBMISSIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
pub(crate) fn submission_count() -> usize { SUBMISSIONS.with(|count| count.get()) }
