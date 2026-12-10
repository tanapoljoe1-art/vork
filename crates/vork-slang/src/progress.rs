//! Optional process progress, enabled by the CLI. No output or observer thread in library users.
use std::io::Write;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, atomic::{AtomicBool, AtomicUsize, Ordering}};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Idle,
    Setup(&'static str),
    Render(&'static str),
}

impl std::fmt::Display for Phase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Idle => Ok(()),
            Self::Setup(label) => write!(f, "Setup: {label}"),
            Self::Render(label) => f.write_str(label),
        }
    }
}

#[derive(Clone, Default)]
pub struct State {
    pub phase: Phase,
    pub total: usize,
    pub samples_done: Arc<AtomicUsize>,
    pub simulation: Option<(f64, f64)>,
    pub samples_recorded: usize,
    pub samples_total: usize,
    pub shaders_started: usize,
    pub shaders_done: usize,
    pub pipelines_started: usize,
    pub pipelines_done: usize,
    /// The extinction majorant path tracing uses in each medium material, per world metre.
    pub medium_majorants: std::collections::BTreeMap<String, f32>,
}
#[derive(Default)]
struct Storage {
    generation: u64,
    completed: usize,
    snapshot: State,
    simulations: Vec<(std::thread::ThreadId, f64, f64)>,
    install_stages: Vec<(std::thread::ThreadId, &'static str)>,
}

static STATE: OnceLock<Mutex<Storage>> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Skip locking on unobserved renders. Recheck under the lock before publishing work.
fn active() -> Option<MutexGuard<'static, Storage>> {
    if !ACTIVE.load(Ordering::Acquire) { return None; }
    let storage = STATE.get()?.lock().unwrap();
    ACTIVE.load(Ordering::Relaxed).then_some(storage)
}

/// Owns collection until the observer exits, including error returns.
#[must_use]
pub struct Collection(u64);
impl Drop for Collection {
    fn drop(&mut self) {
        let mut storage = STATE.get().unwrap().lock().unwrap();
        if storage.generation == self.0 {
            ACTIVE.store(false, Ordering::Release);
            storage.snapshot.medium_majorants.clear();
        }
    }
}

pub fn enable(phase: Phase) -> Collection {
    let mut storage = STATE.get_or_init(Default::default).lock().unwrap();
    *storage = Storage {
        generation: storage.generation + 1,
        snapshot: State { phase, ..Default::default() },
        ..Default::default()
    };
    ACTIVE.store(true, Ordering::Release);
    Collection(storage.generation)
}
pub fn phase(phase: Phase, total: usize) {
    update_phase(phase, Some(total));
}
/// Change the phase label while keeping the frame tally visible through output.
pub fn output_phase(phase: Phase) {
    update_phase(phase, None);
}
fn update_phase(phase: Phase, total: Option<usize>) {
    if let Some(mut storage) = active() {
        if let Some(total) = total {
            storage.completed = 0;
            storage.snapshot.total = total;
        }
        let state = &mut storage.snapshot;
        state.phase = phase;
        state.samples_recorded = 0;
        state.samples_total = 0;
    }
}
/// A nested scene install describes its work without resetting the outer
/// setup configuration or frame counters. Return the enclosing stage on entry.
pub fn install_stage(stage: Option<&'static str>) -> Option<&'static str> {
    let mut state = active()?;
    // Setup runs several installs concurrently. A worker restores only its
    // own enclosing stage, even when another worker finishes out of order.
    let thread = std::thread::current().id();
    let previous = state.install_stages.iter().position(|&(id, _)| id == thread)
        .map(|i| state.install_stages.remove(i).1);
    if let Some(name) = stage {
        state.install_stages.push((thread, name));
    }
    previous
}
/// Publish the scene clock while replay is running. Dropping the guard clears
/// the label on success, refusal, or a retry.
pub struct SimulationProgress(std::thread::ThreadId, u64);
pub fn simulation(current: f64, target: f64) -> Option<SimulationProgress> {
    let mut storage = active()?;
    let id = std::thread::current().id();
    storage.simulations.push((id, current, target));
    Some(SimulationProgress(id, storage.generation))
}
impl SimulationProgress {
    pub fn at(&self, seconds: f64) {
        let Some(mut storage) = active() else { return };
        if storage.generation != self.1 { return; }
        if let Some(entry) = storage.simulations.iter_mut().rev().find(|entry| entry.0 == self.0) {
            entry.1 = seconds;
        }
    }
}
impl Drop for SimulationProgress {
    fn drop(&mut self) {
        let Some(mut storage) = active() else { return };
        if storage.generation != self.1 { return; }
        if let Some(index) = storage.simulations.iter().rposition(|entry| entry.0 == self.0) {
            storage.simulations.remove(index);
        }
    }
}
/// An install names every medium majorant it tracks with, replacing the previous scene's.
pub fn medium_majorants(majorants: impl IntoIterator<Item = (String, f32)>) {
    if let Some(mut storage) = active() {
        storage.snapshot.medium_majorants = majorants.into_iter().collect();
    }
}
/// Three significant figures, in exponent form outside 0.001..1e6.
pub fn significant(value: f32) -> String {
    if value == 0. || !value.is_finite() { return format!("{value}"); }
    let exponent = value.abs().log10().floor() as i32;
    if !(-3..6).contains(&exponent) { return format!("{value:.2e}"); }
    let unit = 10f64.powi(exponent - 2);
    let rounded = (f64::from(value) / unit).round() * unit;
    format!("{rounded:.*}", (2 - exponent).max(0) as usize)
}
/// A per-frame recertification updates one material's majorant.
pub fn medium_majorant(material: &str, majorant: f32) {
    if let Some(mut storage) = active() {
        storage.snapshot.medium_majorants.insert(material.to_owned(), majorant);
    }
}
/// Recording progress is distinct from completed GPU work; never call it samples rendered.
pub fn sample_pass(recorded: usize, total: usize) {
    if let Some(mut storage) = active() {
        let state = &mut storage.snapshot;
        if recorded == 0 { state.samples_done = Arc::default(); }
        state.samples_recorded = recorded;
        state.samples_total = total;
    }
}
/// A frame-local counter: callbacks from older frames cannot update a newer frame.
pub fn sample_counter() -> Option<Arc<AtomicUsize>> {
    active().map(|storage| storage.snapshot.samples_done.clone())
}
/// One update per delivered frame/setup configuration; never called in a sample or GPU loop.
pub fn completed(count: usize) {
    if let Some(mut storage) = active() { storage.completed = storage.completed.max(count); }
}
pub fn snapshot() -> (State, usize) {
    let (state, done, _) = snapshot_with_install_stage();
    (state, done)
}
/// Read the public progress counters and current install label under the same lock.
pub fn snapshot_with_install_stage() -> (State, usize, Option<&'static str>) {
    let storage = STATE.get().expect("progress enabled").lock().unwrap();
    let stage = storage.install_stages.last().map(|&(_, name)| name);
    let mut snapshot = storage.snapshot.clone();
    snapshot.simulation = storage.simulations.last().map(|&(_, current, target)| (current, target));
    (snapshot, storage.completed, stage)
}
/// Creation events belong to the CLI's process. Producers enqueue a complete
/// begin/end line at the job boundary; one writer publishes them immediately,
/// coalescing already queued lines without waiting for another event. Slow
/// redirected pipes must not serialize the compiler and pipeline threads.
static EVENTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static JOURNAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SERIAL_DRIVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static DRIVER_CALL: Mutex<()> = Mutex::new(());
static KILL_PIPELINE: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
static EVENT_ID: AtomicUsize = AtomicUsize::new(0);
static EVENT_WRITER: OnceLock<Mutex<Option<EventWriter>>> = OnceLock::new();
enum EventWriter {
    Async {
        send: std::sync::mpsc::Sender<String>,
        worker: std::thread::JoinHandle<std::io::Result<()>>,
    },
    Journal { dir: std::path::PathBuf, stderr: Option<Box<EventWriter>> },
}
/// Drain diagnostic events on ordinary returns, including errors. The one-shot
/// process-exit boundary calls `finish_events` explicitly because it skips drops.
#[must_use]
pub struct Events(bool);
impl Drop for Events {
    fn drop(&mut self) { if self.0 { finish_events(); } }
}
pub fn events(on: bool) -> Events {
    if !on { return Events(false); }
    start_events(stderr_events())
}
fn stderr_events() -> EventWriter {
    let (send, receive) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || write_events(receive, std::io::stderr()));
    EventWriter::Async { send, worker }
}
/// Record driver entry before the native call so it survives worker failure.
pub fn journal(dir: std::path::PathBuf, diagnostics: bool) -> Events {
    JOURNAL.store(true, Ordering::Release);
    start_events(EventWriter::Journal { dir, stderr: diagnostics.then(|| Box::new(stderr_events())) })
}

pub fn journaling() -> bool { JOURNAL.load(Ordering::Acquire) }

pub fn adapter(description: &str, serialize_driver: bool) {
    SERIAL_DRIVER.store(serialize_driver || kill_pipeline().is_some(), Ordering::Release);
    if !journaling() { return; }
    if let Some(EventWriter::Journal { dir, .. }) = &mut *EVENT_WRITER.get().unwrap().lock().unwrap() {
        let _ = std::fs::write(dir.join("adapter"), description);
    }
}

fn start_events(output: EventWriter) -> Events {
    let mut writer = EVENT_WRITER.get_or_init(Default::default).lock().unwrap();
    assert!(writer.is_none(), "creation event writer already enabled");
    *writer = Some(output);
    EVENTS.store(true, Ordering::Release);
    Events(true)
}
/// Drain what was announced, without waiting for unfinished optional compiles.
pub fn finish_events() {
    EVENTS.store(false, Ordering::Release);
    JOURNAL.store(false, Ordering::Release);
    SERIAL_DRIVER.store(false, Ordering::Release);
    let writer = EVENT_WRITER.get().and_then(|writer| writer.lock().unwrap().take());
    let writer = match writer {
        Some(EventWriter::Journal { stderr, .. }) => stderr.map(|writer| *writer),
        other => other,
    };
    if let Some(EventWriter::Async { send, worker }) = writer {
        drop(send);
        // Events are diagnostics: a reader that closed stderr loses them, and the work goes on.
        let _ = worker.join().expect("creation event writer panicked");
    }
}
fn write_events(receive: std::sync::mpsc::Receiver<String>, mut output: impl std::io::Write) -> std::io::Result<()> {
    while let Ok(mut lines) = receive.recv() {
        // No timer or delayed flush: publish the first event even if no second
        // event arrives (for example, a driver compile that hangs).
        while lines.len() < 64 * 1024 {
            let Ok(line) = receive.try_recv() else { break; };
            lines.push_str(&line);
        }
        output.write_all(lines.as_bytes())?;
    }
    output.flush()
}

/// Every completed creation enqueues its end after its begin. A process stopped
/// during compilation retains the already published events and in-flight begins.
pub struct Announced { id: usize, kind: &'static str, label: String, start: Instant }
pub fn announce(kind: &'static str, label: &str) -> Option<Announced> {
    if !EVENTS.load(Ordering::Acquire) { return None; }
    let id = EVENT_ID.fetch_add(1, Ordering::Relaxed);
    event_line(id, true, format!("creation: {{\"event\":\"begin\",\"kind\":{},\"label\":{},\"id\":{id}}}\n",
        json_string(kind), json_string(label)));
    Some(Announced { id, kind, label: label.to_owned(), start: Instant::now() })
}
impl Drop for Announced {
    fn drop(&mut self) {
        event_line(self.id, false, format!("creation: {{\"event\":\"end\",\"kind\":{},\"label\":{},\"ms\":{:.3},\"id\":{}}}\n",
            json_string(self.kind), json_string(&self.label), self.start.elapsed().as_secs_f64() * 1000., self.id));
    }
}
/// Write a complete summary line without fragmented writes to redirected pipes.
/// A reader that closed stderr loses the line; the work it describes goes on.
pub fn line(mut text: String) {
    text.push('\n');
    let _ = std::io::stderr().lock().write_all(text.as_bytes());
}

fn event_line(id: usize, begin: bool, line: String) {
    if let Some(writer) = EVENT_WRITER.get() {
        match &mut *writer.lock().unwrap() {
            // The writer stops when stderr's reader is gone; the events are then dropped.
            Some(EventWriter::Async { send, .. }) => { let _ = send.send(line); }
            Some(EventWriter::Journal { dir, stderr }) => {
                let path = dir.join(format!("active-{id}"));
                if begin {
                    let _ = std::fs::write(path, &line["creation: ".len()..]);
                } else {
                    let _ = std::fs::remove_file(path);
                }
                if let Some(EventWriter::Async { send, .. }) = stderr.as_deref() {
                    let _ = send.send(line);
                }
            }
            None => {}
        }
    }
}
fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Count Slang invocations and driver pipeline creations, including driver-only work.
/// Slang jobs also enter the pass timeline, whether or not progress is enabled.
pub struct Job { driver: bool, generation: Option<u64>, pass: Option<(Pass, Instant)>, announced: Option<Announced> }

fn kill_pipeline() -> Option<&'static std::ffi::OsStr> {
    KILL_PIPELINE.get_or_init(|| std::env::var_os("VORK_TEST_KILL_PIPELINE")).as_deref()
}

/// Keep a single native call identifiable on drivers known to crash during
/// compilation. Other drivers retain their existing compile parallelism.
pub fn driver_guard() -> Option<std::sync::MutexGuard<'static, ()>> {
    SERIAL_DRIVER.load(Ordering::Acquire).then(|| DRIVER_CALL.lock().unwrap_or_else(|error| error.into_inner()))
}
impl Job {
    /// A code-generating Slang invocation (`driver == false`) or a driver pipeline creation.
    pub fn start(driver: bool) -> Self {
        Self::begin(driver, (!driver).then_some(Pass::CodeGeneration))
    }
    pub fn pipeline(label: &str) -> Self {
        let mut job = Self::start(true);
        job.announced = announce("pipeline", label);
        #[cfg(unix)]
        if journaling() && kill_pipeline().is_some_and(|value| value == label) {
            // Exercise the real worker boundary after publishing the active pipeline.
            unsafe { libc::raise(libc::SIGKILL); }
        }
        job
    }
    /// A Slang invocation that resolves, preprocesses and checks without emitting code.
    pub fn front_end() -> Self {
        Self::begin(false, Some(Pass::FrontEnd))
    }
    fn begin(driver: bool, pass: Option<Pass>) -> Self {
        let generation = active().map(|mut storage| {
            let state = &mut storage.snapshot;
            if driver { state.pipelines_started += 1; } else { state.shaders_started += 1; }
            storage.generation
        });
        Self { driver, generation, pass: pass.map(|pass| (pass, Instant::now())), announced: None }
    }
    /// Name the job, which announces it (see `events`): a Slang front end, a
    /// Slang code generation or a driver pipeline, by what it is.
    pub fn named(mut self, label: &str) -> Self {
        let kind = match (self.driver, self.pass) {
            (true, _) => "pipeline",
            (false, Some((Pass::FrontEnd, _))) => "Slang front end",
            (false, _) => "Slang",
        };
        self.announced = announce(kind, label);
        self
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        if let Some((pass, start)) = self.pass {
            record(pass, start, Instant::now());
        }
        if let Some(generation) = self.generation
            && let Some(mut storage) = active()
            && storage.generation == generation {
            let state = &mut storage.snapshot;
            if self.driver { state.pipelines_done += 1; } else { state.shaders_done += 1; }
        }
    }
}

thread_local! {
    static BACKGROUND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Mark a dedicated optional variant worker. Its work may outlive the request
/// that scheduled it, so it does not belong to the foreground request receipt.
pub fn background_worker() { BACKGROUND.set(true); }

/// Slang compiler work by kind. A code-generation invocation repeats the
/// front end in its own process; the two kinds are separate invocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass { FrontEnd, CodeGeneration, ArtifactCacheHit }

/// Bounded process timeline of completed Slang invocations. Renders read the
/// passes overlapping their own wall interval; older entries are dropped first.
struct Timeline { passes: Vec<(Pass, Instant, Instant, bool)>, dropped_before: Option<Instant> }
static TIMELINE: Mutex<Timeline> = Mutex::new(Timeline { passes: Vec::new(), dropped_before: None });
const TIMELINE_CAPACITY: usize = 1 << 16;

fn record(pass: Pass, start: Instant, end: Instant) {
    let mut timeline = TIMELINE.lock().unwrap_or_else(|poison| poison.into_inner());
    if timeline.passes.len() >= TIMELINE_CAPACITY {
        let drop = TIMELINE_CAPACITY / 2;
        let last = timeline.passes.drain(..drop).map(|(_, _, end, _)| end).max();
        timeline.dropped_before = timeline.dropped_before.max(last);
    }
    timeline.passes.push((pass, start, end, BACKGROUND.get()));
}

/// Passes that overlap `[start, end]`, and whether entries that could overlap
/// it were already dropped from the bounded timeline.
pub fn passes(start: Instant, end: Instant) -> (Vec<(Pass, Instant, Instant)>, bool) {
    let timeline = TIMELINE.lock().unwrap_or_else(|poison| poison.into_inner());
    let overlapping = timeline.passes.iter()
        .filter(|&&(kind, s, e, _)| kind != Pass::ArtifactCacheHit && s < end && e > start)
        .map(|&(kind, s, e, _)| (kind, s, e)).collect();
    (overlapping, timeline.dropped_before.is_some_and(|dropped| dropped > start))
}

pub fn artifact_cache_hit() {
    let now = Instant::now();
    record(Pass::ArtifactCacheHit, now, now);
}

/// Session requests execute serially in one worker process. Count completed
/// foreground invocations and artifact lookups within that request's bounds.
pub fn request_passes(start: Instant, end: Instant) -> (Vec<(Pass, Instant, Instant)>, bool) {
    let timeline = TIMELINE.lock().unwrap_or_else(|poison| poison.into_inner());
    let passes = timeline.passes.iter()
        .filter(|&&(_, s, e, background)| !background && s >= start && e <= end)
        .map(|&(kind, s, e, _)| (kind, s, e)).collect();
    (passes, timeline.dropped_before.is_some_and(|dropped| dropped > start))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn event_writer_publishes_live_and_drains_every_queued_line() {
        struct Sink(std::sync::mpsc::Sender<Vec<u8>>);
        impl std::io::Write for Sink {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.send(bytes.to_vec()).unwrap();
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let (send, receive) = std::sync::mpsc::channel();
        let (published, output) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || write_events(receive, Sink(published)));
        let first = "creation: {\"event\":\"begin\",\"kind\":\"Slang\",\"label\":\"slow\"}\n";
        send.send(first.to_owned()).unwrap();
        // A compile may stall indefinitely after begin: delivery cannot depend
        // on another event, closing the channel or normal process termination.
        assert_eq!(output.recv_timeout(std::time::Duration::from_secs(5)).unwrap(), first.as_bytes());
        let mut expected = String::new();
        for i in 0..1000 {
            let line = format!("creation: {{\"event\":\"end\",\"label\":\"{i}\"}}\n");
            expected.push_str(&line);
            send.send(line).unwrap();
        }
        drop(send);
        worker.join().unwrap().unwrap();
        let actual: Vec<u8> = output.into_iter().flatten().collect();
        assert_eq!(actual, expected.as_bytes());
    }

    #[test]
    fn slang_jobs_enter_the_pass_timeline_by_kind_and_driver_jobs_do_not() {
        let start = Instant::now();
        drop(Job::front_end());
        drop(Job::start(false));
        drop(Job::start(true));
        let (passes, truncated) = passes(start, Instant::now());
        assert!(!truncated);
        let kinds: Vec<_> = passes.iter().map(|&(kind, _, _)| kind).collect();
        // Other tests in this process can add passes; ours are present and ordered.
        let front = kinds.iter().position(|&k| k == Pass::FrontEnd).expect("front end recorded");
        assert!(kinds[front..].contains(&Pass::CodeGeneration));
        assert!(passes.iter().all(|&(_, s, e)| s <= e));
        assert!(super::passes(Instant::now(), Instant::now()).0.is_empty());
    }

    #[test]
    fn recording_does_not_count_as_a_delivered_frame_and_resets_at_phase_changes() {
        let _collection = enable(Phase::Render("test"));
        phase(Phase::Render("Rendering frames"), 2);
        sample_pass(32, 64);
        let (state, done) = snapshot();
        assert_eq!(done, 0);
        assert_eq!((state.samples_recorded, state.samples_total), (32, 64));
        let old_frame = sample_counter().unwrap();
        sample_pass(0, 32);
        old_frame.store(64, Ordering::Relaxed);
        assert_eq!(sample_counter().unwrap().load(Ordering::Relaxed), 0);
        completed(1);
        phase(Phase::Render("Finishing output"), 0);
        let (state, done) = snapshot();
        assert_eq!(done, 0);
        assert_eq!((state.samples_recorded, state.samples_total), (0, 0));
    }
}
