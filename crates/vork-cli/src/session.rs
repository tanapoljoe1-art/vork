//! `vork session`: a kept-alive worker driven by JSON lines on stdin and stdout.
//!
//! One request per line, one reply per line, in order; renderer progress and
//! warnings keep going to stderr. The device, pipeline caches and the installed
//! scene live for the whole session; editing is `open` again with the whole
//! document. The framing is a public, versioned contract (`docs/help/session.md`,
//! `vork help session`): `hello` reports [`PROTOCOL`] and [`FEATURES`].
use anyhow::{Context, Result};
use serde::Deserialize;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use vork_render::shot::Shot;
use vork_render::shot::worker::{REUSE_KEY, Reuse, Source, Worker};

/// The session protocol version. It changes only when an existing request or reply
/// changes meaning or loses a field; additions are announced in [`FEATURES`].
pub const PROTOCOL: u32 = 1;
/// What this build supports, by name, for a client to check instead of the version.
/// A listed name keeps its meaning while `PROTOCOL` stays the same.
pub const FEATURES: &[&str] = &["rgba8", "supersedes", "progressive", "view", "ray", "extras", "object_index", "clip", "progress", "camera_view", "camera_view_target", "error_codes", "request_warnings", "frame_budget", "jpeg"];

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    /// A scene file, or the whole document as JSON with the directory its relative files resolve against.
    Open {
        #[serde(default)]
        progress: bool,
        #[serde(default)]
        scene: Option<PathBuf>,
        #[serde(default)]
        document: Option<serde_json::Value>,
        #[serde(default)]
        base: Option<PathBuf>,
    },
    Render(RenderRequest),
    Ask { questions: serde_json::Value },
    Close {},
    /// The protocol version, this build's version and its features.
    Hello {},
}
/// Today's `render` options, as JSON.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderRequest {
    #[serde(default)]
    progress: bool,
    #[serde(default)]
    supersedes: Option<serde_json::Value>,
    #[serde(default)]
    sample_budget: Option<u32>,
    #[serde(default)]
    continue_from: Option<serde_json::Value>,
    #[serde(deserialize_with = "one_or_many")]
    out: Vec<serde_json::Value>,
    #[serde(default)]
    at: Option<vork_time::Clock>,
    #[serde(default)]
    frame_start: Option<usize>,
    #[serde(default)]
    frame_end: Option<usize>,
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    set: serde_json::Map<String, serde_json::Value>,
    /// Default colour; ["all"] selects controls and every declared AOV.
    #[serde(default)]
    channels: Vec<String>,
    #[serde(default)]
    exr_codec: Option<String>,
    #[serde(default)]
    png_depth: Option<String>,
    #[serde(default)]
    no_write: bool,
    #[serde(default)]
    gpu_only: bool,
    #[serde(default)]
    diagnostics: bool,
    /// The first picture available instead of the final one: one sample, no
    /// denoise, labelled `provisional: true`; render again for the final.
    #[serde(default)]
    provisional: bool,
    /// Optional realtime frame budget for interactive raster renders.
    #[serde(default)]
    frame_budget: Option<vork_render::realtime::FrameBudget>,
    /// A camera given here instead of a scene node: placement and std/camera inputs.
    #[serde(default)]
    view: Option<vork_render::shot::View>,
}
fn one_or_many<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Vec<serde_json::Value>, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(match value { serde_json::Value::Array(values) => values, value => vec![value] })
}
fn usage(error: anyhow::Error) -> anyhow::Error { error.context(vork_render::failure::FailureKind::Usage) }
fn jpeg_quality(out: &serde_json::Value) -> Result<Option<u8>> {
    if out.get("reply").and_then(|v| v.as_str()) != Some("jpeg") { return Ok(None); }
    let fields = out.as_object().unwrap();
    anyhow::ensure!(fields.keys().all(|k| matches!(k.as_str(), "reply" | "quality")), "JPEG reply accepts only quality");
    let quality = match fields.get("quality").filter(|v| !v.is_null()) {
        Some(value) => value.as_u64().filter(|n| (1..=100).contains(n)).context("JPEG quality must be an integer from 1 to 100")? as u8,
        None => vork_render::jpeg::DEFAULT_QUALITY,
    };
    Ok(Some(quality))
}
impl RenderRequest {
    fn shot(self) -> Result<Shot> { self.delivery().map(|(shot, _)| shot) }

    fn delivery(self) -> Result<(Shot, Option<u8>)> {
        if self.sample_budget == Some(0) || (self.sample_budget.is_some() && self.continue_from.is_some()) {
            return Err(usage(anyhow::anyhow!("declare a positive sample_budget on the first render only")));
        }
        if let Some(budget) = self.frame_budget {
            budget.validate().map_err(usage)?;
            if self.provisional {
                return Err(usage(anyhow::anyhow!("frame_budget cannot be combined with provisional")));
            }
            if self.sample_budget.is_some() || self.continue_from.is_some() {
                return Err(usage(anyhow::anyhow!("frame_budget cannot be combined with sample_budget or continue_from")));
            }
            if self.frame_start.is_some() || self.frame_end.is_some() || self.gpu_only || self.png_depth.is_some() || !self.channels.is_empty() {
                return Err(usage(anyhow::anyhow!("frame_budget requires a single still")));
            }
        }
        // Exactly what `--set KEY=VALUE` accepts: a string value is read as the
        // CLI reads it (resolution also as WxH or W,H), so the messages hold.
        let mut settings = serde_json::Map::new();
        let provisional = self.provisional;
        if let Some(view) = &self.view {
            view.validate()?;
            let invalid_view = |error: anyhow::Error| error.context(vork_render::failure::FailureKind::InvalidView);
            // Names can be checked here, before a replacement stops another render.
            if let Some(name) = view.inputs.keys().find(|name| !crate::help::program_input_names("std/camera").any(|known| known == *name)) {
                vork_scene::v2::experimental::admit_member(&format!("std/camera.{name}"), &format!("view.inputs.{name}")).map_err(invalid_view)?;
                return Err(invalid_view(anyhow::anyhow!("view: {}", vork_scene::diagnostics::unknown("std/camera input", name,
                    crate::help::program_input_names("std/camera")))));
            }
            if self.set.contains_key("camera") {
                return Err(invalid_view(anyhow::anyhow!("view and set.camera both select the camera; send one")));
            }
        }
        for (key, value) in self.set {
            if matches!(key.as_str(), "set.camera" | "render.camera") {
                return Err(usage(anyhow::anyhow!("unknown render-call field {key}; use \"set\":{{\"camera\":\"NAME\"}} in a session render")));
            }
            if !vork_scene::CallOverrides::KEYS.contains(&key.as_str()) {
                return Err(usage(anyhow::anyhow!("unknown render-call field {key}; fields: {}", vork_scene::CallOverrides::KEYS.join(", "))));
            }
            let value = match value {
                serde_json::Value::String(text) if key != "camera" => vork_scene::CallOverrides::parse_value(&key, &text).map_err(usage)?,
                value => value,
            };
            settings.insert(key, value);
        }
        if provisional {
            settings.insert("samples".into(), 1.into());
            settings.insert("denoise".into(), false.into());
        }
        let mut pixels = false;
        let mut ids = false;
        let mut quality = None;
        let mut files = Vec::new();
        for destination in self.out {
            let Some(kind) = destination.get("reply") else {
                files.push(destination);
                continue;
            };
            let fields = destination.as_object().unwrap();
            match kind.as_str() {
                Some("jpeg") if !pixels => {
                    quality = jpeg_quality(&destination).map_err(usage)?;
                    pixels = true;
                }
                Some("rgba8") if !pixels && fields.len() == 1 => pixels = true,
                Some("object_index") if !ids && fields.len() == 1 => ids = true,
                _ => return Err(usage(anyhow::anyhow!("reply destinations accept one colour (rgba8 or jpeg) and one object_index"))),
            }
        }
        if (pixels || ids) && !files.is_empty() {
            return Err(usage(anyhow::anyhow!("reply destinations cannot be mixed with files")));
        }
        if (pixels || ids) && (self.frame_start.is_some() || self.frame_end.is_some() || self.gpu_only || self.png_depth.is_some() || !self.channels.is_empty()) {
            return Err(usage(anyhow::anyhow!("colour and object_index replies require a single still")));
        }
        if ids && provisional {
            return Err(usage(anyhow::anyhow!("an object_index reply cannot be provisional")));
        }
        if ids && self.frame_budget.is_some() {
            return Err(usage(anyhow::anyhow!("an object_index reply cannot use frame_budget")));
        }
        let out = files.into_iter().map(|value| match value.as_str() {
            Some(path) => path.parse().map_err(anyhow::Error::msg),
            None => serde_json::from_value(value).map_err(|e| anyhow::anyhow!("output descriptor: {e}")),
        }).collect::<Result<Vec<_>>>().map_err(usage)?;
        Ok((Shot {
            outputs: if pixels || ids {
                [(pixels, vork_render::shot::Output::Color), (ids, vork_render::shot::Output::ObjectIndex)]
                    .into_iter().filter_map(|(wanted, output)| wanted.then_some(output)).collect()
            } else { super::render_channels(self.channels, &out)? },
            reply_pixels: pixels.then(Default::default),
            reply_ids: ids.then(Default::default),
            out,
            profile: Some(vork_scene::Profile::load(self.profile.as_deref().unwrap_or(vork_scene::DEFAULT_PROFILE)).map_err(usage)?),
            settings,
            at: self.at,
            frame_start: self.frame_start,
            frame_end: self.frame_end,
            build_version: Some(env!("VORK_VERSION")),
            exr_codec: match self.exr_codec { Some(codec) => codec.parse().map_err(|e: String| usage(anyhow::anyhow!(e)))?, None => Default::default() },
            png_depth: match self.png_depth { Some(depth) => depth.parse().map_err(|e: String| usage(anyhow::anyhow!(e)))?, None => Default::default() },
            no_write: self.no_write || pixels || ids,
            gpu_only: self.gpu_only,
            diagnostics: self.diagnostics,
            provisional,
            frame_budget: self.frame_budget,
            view: self.view,
            ..Default::default()
        }, quality))
    }
}

struct Exposure {
    id: serde_json::Value,
    options: serde_json::Value,
    window: vork_render::shot::SampleWindow,
}

impl Exposure {
    /// Optional top-level `RenderRequest` fields where JSON `null` is equivalent
    /// to absent under serde (beyond the envelope/progressive keys stripped below).
    const OPTIONAL_OPTIONS: &[&str] = &[
        "at", "frame_start", "frame_end", "profile", "exr_codec", "png_depth", "frame_budget", "view",
    ];

    fn prepare(previous: Option<&Self>, id: &serde_json::Value, value: &mut serde_json::Value) -> Result<Option<Self>> {
        let sample_budget = value.get("sample_budget").filter(|v| !v.is_null());
        let continuation = value.get("continue_from").filter(|v| !v.is_null());
        let Some(budget) = sample_budget.or(continuation) else { return Ok(None) };
        anyhow::ensure!(!id.is_null(), "progressive render requires a request id");
        let prior = continuation.map(|source| {
            previous.filter(|p| &p.id == source && source != id).context("continue_from requires the last delivered exposure id")
        }).transpose()?;
        let budget = if let Some(prior) = prior {
            anyhow::ensure!(sample_budget.is_none(), "the initial render declares sample_budget");
            prior.window.budget
        } else {
            let n = budget.as_u64().context("sample_budget must be a positive integer")?;
            usize::try_from(n)?
        };
        let count = value["set"]["samples"].as_u64().context("progressive render requires integer set.samples")?;
        let first = prior.map_or(0, |p| p.window.end);
        let end = first.checked_add(usize::try_from(count)?).context("sample range overflow")?;
        anyhow::ensure!(count > 0 && end <= budget, "requested samples exceed the declared budget or are zero");

        let mut options = value.clone();
        let obj = options.as_object_mut().context("expected render options")?;
        for key in ["out","op","progress","supersedes","continue_from","sample_budget"] { obj.remove(key); }
        for key in Self::OPTIONAL_OPTIONS {
            if obj.get(*key).is_some_and(serde_json::Value::is_null) {
                obj.remove(*key);
            }
        }
        if let Some(set) = obj.get_mut("set").and_then(|v| v.as_object_mut()) {
            set.remove("samples");
            if set.is_empty() { obj.remove("set"); }
        }
        if let Some(prior) = prior {
            // A continuation can repeat its initial options or inherit them.
            for (key, field) in obj.iter() {
                if key == "set" {
                    for (k, v) in field.as_object().context("expected settings object")? {
                        anyhow::ensure!(prior.options["set"].get(k) == Some(v), "continuation setting {k} changed");
                    }
                } else {
                    anyhow::ensure!(prior.options.get(key) == Some(field), "continuation option {key} changed");
                }
            }
            options = prior.options.clone();
            for (key, field) in options.as_object().unwrap() { value[key] = field.clone(); }
        }
        let destination = match &mut value["out"] {
            serde_json::Value::Array(items) if items.len() == 1 => &mut items[0],
            destination => destination,
        };
        let denoise = destination.as_object_mut().and_then(|fields| fields.remove("denoise"))
            .filter(|flag| !flag.is_null())
            .map(|flag| flag.as_bool().context("out.denoise must be a boolean")).transpose()?;
        let reply_pixels = *destination == serde_json::json!({"reply":"rgba8"}) || jpeg_quality(destination)?.is_some();
        anyhow::ensure!(reply_pixels && value["provisional"] != true,
            "a progressive exposure requires a single colour reply still and an explicit sample count");
        value["set"]["samples"] = u32::try_from(budget)?.into();
        Ok(Some(Self { id:id.clone(), options, window:vork_render::shot::SampleWindow {first,end,budget,denoise} }))
    }
}

struct RequestProgress {
    stop: std::sync::mpsc::Sender<()>,
    observer: std::thread::JoinHandle<Result<()>>,
}

impl RequestProgress {
    fn start(id: &serde_json::Value, phase: vork_slang::progress::Phase) -> Result<Self> {
        use std::time::{Duration, Instant};
        let collection = vork_slang::progress::enable(phase);
        let start = Instant::now();
        let id = id.clone();
        let emit = move || {
            let (s, _, stage) = vork_slang::progress::snapshot_with_install_stage();
            let event = serde_json::json!({
                "id": id, "event": "progress", "elapsed_ms": start.elapsed().as_millis() as u64,
                "phase": s.phase.to_string(), "stage": stage,
                "jobs_done": s.shaders_done, "jobs_total": s.shaders_started,
                "pipelines_done": s.pipelines_done, "pipelines_total": s.pipelines_started,
            });
            write_reply(&mut std::io::stdout().lock(), &event)
        };
        emit()?;
        let (stop, receiver) = std::sync::mpsc::channel();
        let observer = std::thread::spawn(move || {
            let _collection = collection;
            loop {
                let finished = !matches!(receiver.recv_timeout(Duration::from_secs(1)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout));
                emit()?;
                if finished { return Ok(()); }
            }
        });
        Ok(Self { stop, observer })
    }

    fn finish(self) -> Result<()> {
        let _ = self.stop.send(());
        self.observer.join().map_err(|_| anyhow::anyhow!("session progress observer stopped"))?
    }
}

fn hello(id: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({"id": id, "ok": true, "protocol": PROTOCOL, "vork": env!("CARGO_PKG_VERSION"), "features": FEATURES})
}

#[derive(serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum RefusalCode {
    InvalidRequest,
    InvalidView,
    NoOpenScene,
    #[serde(rename = "requires_3d_scene")]
    Requires3dScene,
    InvalidScene,
    InvalidBuffer,
    OutputConflict,
    IoFailure,
    SetupFailure,
    DeviceFailure,
    DeviceLost,
    WorkerLost,
    Superseded,
}

fn failure(id: &serde_json::Value, error: &anyhow::Error) -> serde_json::Value {
    let kind = match vork_render::failure::exit_code(error) { 2 => "usage", 3 => "scene", 5 => "io", _ => "device" };
    use vork_render::failure::{FailureKind, GpuLost};
    let code = if error.is::<GpuLost>() { RefusalCode::DeviceLost }
    else { match vork_render::failure::kind(error) {
        Some(FailureKind::InvalidView) => RefusalCode::InvalidView,
        Some(FailureKind::NoOpenScene) => RefusalCode::NoOpenScene,
        Some(FailureKind::Requires3dScene) => RefusalCode::Requires3dScene,
        Some(FailureKind::Usage) => RefusalCode::InvalidRequest,
        Some(FailureKind::Scene) => RefusalCode::InvalidScene,
        Some(FailureKind::BufferValue) => RefusalCode::InvalidBuffer,
        Some(FailureKind::Output) => RefusalCode::OutputConflict,
        Some(FailureKind::Setup) => RefusalCode::SetupFailure,
        None if kind == "io" => RefusalCode::IoFailure,
        _ => RefusalCode::DeviceFailure,
    }};
    let mut reply = serde_json::json!({"id": id, "ok": false, "kind": kind, "code": code, "error": crate::output::diagnostic(error)});
    if let Some(loss) = error.downcast_ref::<vork_render::failure::GpuLost>() {
        reply["terminal_error"] = loss.to_string().into();
    }
    reply
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod scratch {
    use std::os::fd::RawFd;
    use std::sync::{Mutex, MutexGuard, OnceLock, mpsc::{sync_channel, SyncSender}};
    use std::time::{Duration, Instant};

    const IDLE_GRACE: Duration = Duration::from_millis(25);

    struct Activity {
        last_reply: Option<Instant>,
        buffered_input: bool,
    }

    static SESSION: Mutex<Activity> = Mutex::new(Activity { last_reply: None, buffered_input: false });

    pub(super) struct RequestGuard(MutexGuard<'static, Activity>);

    impl Drop for RequestGuard {
        fn drop(&mut self) {
            self.0.last_reply = Some(Instant::now());
        }
    }

    impl RequestGuard {
        pub(super) fn buffered_input(&mut self, buffered: bool) {
            self.0.buffered_input = buffered;
        }
    }

    pub(super) fn request() -> RequestGuard {
        RequestGuard(SESSION.lock().unwrap())
    }

    pub(super) fn can_wait_for_input(fd: RawFd) -> bool {
        // SAFETY: F_GETFL takes no argument beyond the descriptor.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 || flags & libc::O_ACCMODE == libc::O_WRONLY || flags & libc::O_NONBLOCK != 0 {
            return false;
        }

        // A noncanonical terminal with VMIN=0 can return zero on an idle
        // read. Its VTIME timer starts at read, which poll would postpone.
        let mut termios = std::mem::MaybeUninit::<libc::termios>::uninit();
        // SAFETY: tcgetattr initializes termios on success. Nonterminals fail.
        if unsafe { libc::tcgetattr(fd, termios.as_mut_ptr()) } != 0 {
            return true;
        }
        let termios = unsafe { termios.assume_init() };
        termios.c_lflag & libc::ICANON != 0 || termios.c_cc[libc::VMIN] != 0
    }

    fn input_idle(fd: RawFd) -> bool {
        let mut input = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
        // SAFETY: poll receives one valid entry and returns immediately.
        // EOF and poll errors also take precedence over maintenance.
        (unsafe { libc::poll(&mut input, 1, 0) }) == 0
    }

    fn wait_until_idle(session: &Mutex<Activity>, fd: RawFd) -> MutexGuard<'_, Activity> {
        loop {
            let activity = session.lock().unwrap();
            let since_reply = activity.last_reply.map_or(Duration::ZERO, |at| at.elapsed());
            let remaining = IDLE_GRACE.saturating_sub(since_reply);
            if remaining.is_zero() && !activity.buffered_input && input_idle(fd) {
                return activity;
            }
            drop(activity);
            std::thread::sleep(if remaining.is_zero() { IDLE_GRACE } else { remaining });
        }
    }

    fn worth_trimming(free: usize) -> bool {
        // Cold Classroom retained 1.6 GiB of scratch, Water over 20 GiB.
        free >= 1 << 30
    }

    pub(super) fn schedule() {
        static QUEUE: OnceLock<Option<SyncSender<()>>> = OnceLock::new();
        let queue = QUEUE.get_or_init(|| {
            let (tx, rx) = sync_channel(1);
            let started = std::thread::Builder::new().spawn(move || {
                while rx.recv().is_ok() {
                    loop {
                        let _idle = wait_until_idle(&SESSION, libc::STDIN_FILENO);
                        let _ = rx.try_recv();
                        // SAFETY: glibc synchronizes both the arena summary and trim.
                        if !worth_trimming(unsafe { libc::mallinfo2().fordblks }) {
                            break;
                        }
                        // Input can arrive while glibc is summing the arenas.
                        // In that case keep the same check pending.
                        if input_idle(libc::STDIN_FILENO) {
                            unsafe { libc::malloc_trim(0); }
                            break;
                        }
                    }
                }
            });
            // The session can keep serving requests if the OS refused the thread.
            started.ok().map(|_| tx)
        });
        // One pending check covers all retirements before it starts.
        if let Some(queue) = queue {
            let _ = queue.try_send(());
        }
    }

    #[test]
    fn threshold_is_one_gibibyte() {
        assert!(!worth_trimming((1 << 30) - 1));
        assert!(worth_trimming(1 << 30));
    }

    #[test]
    fn readable_input_and_eof_defer_maintenance() {
        use std::io::Write;
        use std::os::{fd::AsRawFd, unix::net::UnixStream};
        let (reader, mut writer) = UnixStream::pair().unwrap();
        assert!(input_idle(reader.as_raw_fd()));
        writer.write_all(b"\n").unwrap();
        assert!(!input_idle(reader.as_raw_fd()));

        let (reader, writer) = UnixStream::pair().unwrap();
        drop(writer);
        assert!(!input_idle(reader.as_raw_fd()));
    }

    #[test]
    fn pending_check_waits_for_the_reply_and_prefetched_input() {
        use std::os::{fd::AsRawFd, unix::net::UnixStream};
        let (reader, _writer) = UnixStream::pair().unwrap();
        let session = Mutex::new(Activity { last_reply: None, buffered_input: false });
        let mut request = session.lock().unwrap();
        std::thread::scope(|scope| {
            let (started, waiting) = sync_channel(0);
            let (checked, completed) = sync_channel(1);
            let session = &session;
            scope.spawn(move || {
                started.send(()).unwrap();
                let _idle = wait_until_idle(session, reader.as_raw_fd());
                checked.send(Instant::now()).unwrap();
            });
            waiting.recv().unwrap();
            assert!(completed.try_recv().is_err());
            request.last_reply = Some(Instant::now());
            request.buffered_input = true;
            drop(request);
            assert!(completed.recv_timeout(2 * IDLE_GRACE).is_err());

            let replied = Instant::now();
            let mut follow_up = session.lock().unwrap();
            follow_up.buffered_input = false;
            follow_up.last_reply = Some(replied);
            drop(follow_up);
            assert!(completed.recv_timeout(Duration::from_secs(2)).unwrap() >= replied + IDLE_GRACE);
        });
    }
}

fn open(worker: &mut Worker, scene: Option<PathBuf>, document: Option<serde_json::Value>, base: Option<PathBuf>) -> Result<serde_json::Value> {
    let opened = match (scene, document) {
        (Some(path), None) if base.is_none() => worker.open(Source::File(&path))?,
        (None, Some(document)) => worker.open(Source::Document { document, base: base.as_deref().unwrap_or(Path::new(".")) })?,
        _ => return Err(usage(anyhow::anyhow!(
            "open takes scene (a file path) or document (the whole scene as JSON, with base naming the directory for its relative files), not both"))),
    };
    Ok(serde_json::json!({"revision": opened.revision, REUSE_KEY: opened.reuse.name(), "changed": opened.changed, "_internal": opened.preparation}))
}

struct PendingLine {
    line: String,
    is_open: bool,
    is_close: bool,
    render_id: Option<serde_json::Value>,
    supersedes: Option<serde_json::Value>,
    superseded_by: Option<serde_json::Value>,
    /// A line that is not UTF-8 text is answered here, and the session goes on.
    /// It keeps the bytes as read and where decoding failed; `line` stays
    /// empty, so the bytes are held once, not beside a lossy copy.
    not_text: Option<(Vec<u8>, std::str::Utf8Error)>,
    /// Heap bytes a copy of `render_id` holds, at most: what marking another
    /// request superseded by this one allocates.
    id_bound: usize,
    /// Host bytes this request holds while queued, beyond its queue slot: its
    /// line's buffer and its parsed ids (bounded before they were parsed).
    charge: usize,
}

/// A request's header fields as byte ranges of its line. Reading them allocates
/// only the reader's scratch; ids are parsed once their parsed size is known.
struct Header {
    op: Op,
    id: Option<std::ops::Range<usize>>,
    supersedes: Option<std::ops::Range<usize>>,
}

#[derive(PartialEq)]
enum Op { Open, Close, Render, Other }

impl Header {
    fn read(line: &str) -> Option<Self> {
        use serde_json::value::RawValue;
        #[derive(Deserialize)]
        struct Envelope<'a> {
            #[serde(borrow)]
            op: std::borrow::Cow<'a, str>,
            #[serde(borrow)]
            id: Option<&'a RawValue>,
            #[serde(borrow)]
            supersedes: Option<&'a RawValue>,
        }
        let envelope = parse_request_header::<Envelope>(line).ok()?;
        let span = |raw: &RawValue| {
            let start = raw.get().as_ptr() as usize - line.as_ptr() as usize;
            start..start + raw.get().len()
        };
        let op = match &*envelope.op { "open" => Op::Open, "close" => Op::Close, "render" => Op::Render, _ => Op::Other };
        Some(Self { op, id: envelope.id.map(span), supersedes: envelope.supersedes.map(span) })
    }
}

/// An upper bound on the heap the JSON value `text` parses to, or `None` when
/// the parse would fail. Reads without building (see `serde_json::heap_bytes_bound`).
fn parsed_bound(text: &[u8], depth_limited: bool) -> Option<usize> {
    let mut reader = serde_json::Deserializer::from_slice(text);
    if !depth_limited { reader.disable_recursion_limit(); }
    let bound = serde_json::heap_bytes_bound(&mut reader).ok()?;
    reader.end().ok()?;
    Some(bound)
}

/// What admitting one line of text holds and passes through, measured from
/// the text before anything is parsed from it.
struct Admission {
    /// `None` when the header cannot be read (as the parse of its fields would fail).
    header: Option<Header>,
    id_bound: usize,
    supersedes_bound: usize,
    /// Whether this render may stop another before the worker validates it.
    eager: bool,
    /// Bytes allocated while admitting and freed again: one reader's scratch
    /// (twice the line), a copy of the id for the request it supersedes, and
    /// for an eager replacement the parsed request with a copy of it.
    passing: usize,
}

impl Admission {
    fn measure(line: &str, scene: bool) -> Self {
        let mut admission = Self { header: Header::read(line), id_bound: 0, supersedes_bound: 0, eager: false, passing: 2 * line.len() };
        let Some(header) = &admission.header else { return admission };
        let bound = |range: &Option<std::ops::Range<usize>>| range.as_ref().map_or(Some(0), |range| parsed_bound(&line.as_bytes()[range.clone()], true));
        let (Some(id_bound), Some(supersedes_bound)) = (bound(&header.id), bound(&header.supersedes)) else {
            admission.header = None;
            return admission;
        };
        if header.op != Op::Render { return admission; }
        admission.id_bound = id_bound;
        admission.supersedes_bound = supersedes_bound;
        if header.id.is_some() && header.supersedes.is_some() {
            admission.passing += id_bound;
            // The whole request is parsed, copied and converted to decide.
            if scene && vork_scene::diagnostics::too_deep(line.as_bytes(), vork_scene::MAX_JSON_DEPTH + 1, "request").is_none()
                && let Some(request) = parsed_bound(line.as_bytes(), false) {
                admission.eager = true;
                admission.passing += 2 * request;
            }
        }
        admission
    }

    /// Bytes admission needs free, beyond the line's own buffer.
    fn needs(&self) -> usize { self.id_bound + self.supersedes_bound + self.passing }
}

impl PendingLine {
    fn read(bytes: Vec<u8>, scene: Option<&vork_render::shot::DeliveryScene>) -> Self {
        let capacity = bytes.capacity();
        match String::from_utf8(bytes) {
            Ok(line) => Self::new(line, scene),
            Err(error) => {
                let at = error.utf8_error();
                Self { line: String::new(), is_open: false, is_close: false, render_id: None, supersedes: None,
                    superseded_by: None, id_bound: 0, charge: capacity, not_text: Some((error.into_bytes(), at)) }
            }
        }
    }

    fn bytes(&self) -> &[u8] {
        self.not_text.as_ref().map_or(self.line.as_bytes(), |(bytes, _)| bytes.as_slice())
    }

    fn not_text_reply(&self) -> Option<serde_json::Value> {
        let (bytes, error) = self.not_text.as_ref()?;
        let id = request_error_id(bytes).unwrap_or_default();
        Some(failure(&id, &usage(anyhow::anyhow!("request is not UTF-8 text ({error}); send JSON encoded as UTF-8"))))
    }

    fn new(line: String, scene: Option<&vork_render::shot::DeliveryScene>) -> Self {
        let admission = Admission::measure(&line, scene.is_some());
        Self::admitted(line, admission, scene)
    }

    /// Parse what `admission` measured: the ids of a render, and whether it
    /// may replace another eagerly. Skip the scene body of an open.
    fn admitted(line: String, admission: Admission, scene: Option<&vork_render::shot::DeliveryScene>) -> Self {
        let mut pending = Self { line, is_open: false, is_close: false, render_id: None, supersedes: None, superseded_by: None,
            not_text: None, id_bound: admission.id_bound, charge: 0 };
        pending.is_open = pending.line.trim_start().starts_with('{') && match &admission.header {
            Some(header) => header.op == Op::Open,
            // The operation may still be readable if a render-specific field
            // could not be decoded (e.g. a repeated id).
            None => has_open_operation(&pending.line),
        };
        pending.is_close = admission.header.as_ref().is_some_and(|header| header.op == Op::Close);
        // A null id or supersedes reads as absent, as before.
        let field = |range: &Option<std::ops::Range<usize>>| range.as_ref()
            .and_then(|range| serde_json::from_str::<serde_json::Value>(&pending.line[range.clone()]).ok());
        if let Some(header) = &admission.header && header.op == Op::Render && let Some(id) = field(&header.id) {
            // Parse the full render only when it asks to interrupt another
            // request before the worker can validate it.
            if admission.eager && let Some(target) = field(&header.supersedes) && target != id
                && let Ok(mut value) = vork_scene::diagnostics::read_value(pending.line.as_bytes())
                && let Some(fields) = value.as_object_mut()
            {
                fields.remove("id");
                // A refused render must preserve the active render, retained exposure ID
                // and sample prefix, installation count and revision.
                // Admission can request a stop only after the execution checks
                // pass. A continuation needs the worker's delivered prefix, so
                // leave it queued until that state is known.
                if let Ok(exposure) = Exposure::prepare(None, &id, &mut value)
                    && let Ok(Request::Render(render)) = serde_json::from_value(value)
                    && let Ok(mut shot) = render.shot()
                {
                    shot.sample_window = exposure.map(|exposure| exposure.window);
                    if scene.is_some_and(|scene| shot.admits_eager_replacement(scene)) {
                        pending.supersedes = Some(target);
                    }
                }
            }
            pending.render_id = Some(id);
        }
        pending.charge = pending.line.capacity() + if pending.render_id.is_some() { admission.id_bound } else { 0 }
            + if pending.supersedes.is_some() { admission.supersedes_bound } else { 0 };
        pending
    }

    // Only the worker can acknowledge the stop at publication. An admission
    // racing a completed exchange leaves the entire packet (including pixels)
    // intact. Only requests removed from the queue can skip that handshake.
    fn complete(&self, reply: &mut serde_json::Value) -> Result<()> {
        if reply["kind"] == "superseded" {
            let mut superseded = self.superseded_reply().context("worker stopped without a superseder")?;
            if let Some(warnings) = reply.get_mut("warnings") { superseded["warnings"] = warnings.take(); }
            *reply = superseded;
        }
        Ok(())
    }

    fn superseded_reply(&self) -> Option<serde_json::Value> {
        self.superseded_by.as_ref().map(|by| serde_json::json!({
            "id":self.render_id, "ok":false, "kind":"superseded", "superseded_by":by, "code":RefusalCode::Superseded,
            "error":"render superseded by a later request"
        }))
    }
}

/// Requests read ahead of the one in progress, within one budget of host bytes
/// (`vork_limits::session::READ_AHEAD_BYTES`). Every buffer it owns is charged
/// at its capacity: the fixed read buffer, the queue's slots, each queued
/// request's charge, a partial line, and the copy of an id the request in
/// progress holds after a replacement stopped it. Before any allocation it
/// checks the bytes it would hold and pass through; when they do not fit it
/// stops reading stdin, so a client that keeps writing waits on the pipe.
/// Supersedes apply to what is already queued. A line that does not fit is
/// read whole once it is next, as on an idle session. Nothing is dropped.
#[derive(Default)]
struct ReadAhead {
    pending: std::collections::VecDeque<PendingLine>,
    pending_opens: usize,
    /// Charges of every entry in `pending`.
    queued: usize,
    /// The copy of a replacement's id the request in progress holds.
    superseder: usize,
    /// A line still being read. It ends in '\n' once complete and not yet admitted.
    partial: Vec<u8>,
    /// The fixed read buffer, and its bytes not yet taken into a line.
    chunk: Vec<u8>,
    unread: std::ops::Range<usize>,
    scene: Option<vork_render::shot::DeliveryScene>,
    /// A line did not fit. Room only grows when a request is dequeued (and
    /// what admission measures changes only then), so the line is not
    /// measured again until `next`.
    stalled: bool,
    /// Stdin has ended. A terminal's end (Ctrl-D) answers one read only, so
    /// stdin is not read again: what was read is served, then the session ends.
    ended: bool,
}

enum Plan { Blank, NotText, Text(Admission) }

impl ReadAhead {
    fn held(&self) -> usize {
        self.chunk.capacity() + self.partial.capacity() + self.pending.capacity() * std::mem::size_of::<PendingLine>()
            + self.queued + self.superseder
    }

    fn room(&self) -> usize { vork_limits::session::READ_AHEAD_BYTES.saturating_sub(self.held()) }

    /// Whether a whole request is waiting here rather than in the pipe. Part of
    /// a line is not one: the rest may never come while the client holds stdin.
    fn waiting(&self) -> bool {
        !self.pending.is_empty() || self.partial.ends_with(b"\n") || self.chunk[self.unread.clone()].contains(&b'\n')
    }

    /// Wait until a whole request is here, or `loss` reports first. Part of a
    /// line is gathered as its bytes arrive (read whole, as on an idle
    /// session), so a client pausing mid-line cannot hide a loss.
    fn wait<T>(&mut self, stdin: &mut BufReader<std::fs::File>, mut loss: impl FnMut() -> Option<T>) -> std::io::Result<Option<T>> {
        if self.ended || self.waiting() { return Ok(loss()); }
        let rest = std::mem::take(&mut self.unread);
        self.partial.extend_from_slice(&self.chunk[rest]);
        loop {
            if let Some(reason) = idle_loss(stdin, &mut loss)? { return Ok(Some(reason)); }
            // Input is ready, or cannot be waited for: one read, up to the line's end.
            let read = match stdin.fill_buf() {
                Ok(read) => read,
                // A signal stopped the read: check for loss again and keep the line.
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) if closed(&error) => &[],
                Err(error) => return Err(error),
            };
            let end = read.iter().position(|c| *c == b'\n').map(|i| i + 1);
            let taken = end.unwrap_or(read.len());
            self.partial.extend_from_slice(&read[..taken]);
            stdin.consume(taken);
            self.ended = taken == 0;
            if end.is_some() || self.ended { return Ok(None); }
        }
    }

    fn admit(&mut self, line: PendingLine, active: &mut PendingLine, stop: &crate::supervise::SessionStop) {
        if let Some(target) = &line.supersedes {
            if active.render_id.as_ref() == Some(target) && active.superseded_by.is_none() {
                active.superseded_by = line.render_id.clone();
                self.superseder = line.id_bound;
                stop.set(true);
            } else if let Some(queued) = self.pending.iter_mut().find(|r| r.render_id.as_ref() == Some(target) && r.superseded_by.is_none()) {
                queued.superseded_by = line.render_id.clone();
                queued.charge += line.id_bound;
                self.queued += line.id_bound;
            }
        }
        self.pending_opens += usize::from(line.is_open);
        self.queued += line.charge;
        self.pending.push_back(line);
    }

    /// Measure the complete line `bytes` against the room left, allocating only
    /// the reader's scratch. `copied` when admitting it allocates its buffer.
    fn plan(&self, bytes: &[u8], copied: bool) -> Option<Plan> {
        if bytes.trim_ascii().is_empty() { return Some(Plan::Blank); }
        let copy = if copied { bytes.len() } else { 0 };
        // A full queue doubles: old and new slots are live while it moves.
        let slots = if self.pending.len() == self.pending.capacity() {
            (2 * self.pending.capacity()).max(4) * std::mem::size_of::<PendingLine>()
        } else { 0 };
        let room = self.room();
        let Ok(text) = std::str::from_utf8(bytes) else { return (copy + slots <= room).then_some(Plan::NotText) };
        // Measuring reads the line once.
        if copy + slots + 2 * bytes.len() > room { return None; }
        let admission = Admission::measure(text, self.scene.is_some() && self.pending_opens == 0);
        (copy + slots + admission.needs() <= room).then_some(Plan::Text(admission))
    }

    fn commit(&mut self, bytes: Vec<u8>, plan: Plan, active: &mut PendingLine, stop: &crate::supervise::SessionStop) {
        let line = match plan {
            Plan::Blank => return,
            Plan::NotText => PendingLine::read(bytes, None),
            Plan::Text(admission) => {
                let scene = self.scene.as_ref().filter(|_| admission.eager);
                PendingLine::admitted(String::from_utf8(bytes).expect("planned as text"), admission, scene)
            }
        };
        if self.pending.len() == self.pending.capacity() {
            self.pending.reserve_exact(self.pending.capacity().max(4));
        }
        self.admit(line, active, stop);
    }

    /// Take complete lines from the partial line and the read buffer into the
    /// queue while each fits. Returns false, leaving the rest where it is,
    /// when one does not.
    fn take_lines(&mut self, active: &mut PendingLine, stop: &crate::supervise::SessionStop) -> bool {
        if self.stalled { return false; }
        self.stalled = !self.take_fitting_lines(active, stop);
        !self.stalled
    }

    fn take_fitting_lines(&mut self, active: &mut PendingLine, stop: &crate::supervise::SessionStop) -> bool {
        loop {
            if self.partial.ends_with(b"\n") {
                let Some(plan) = self.plan(&self.partial, false) else { return false };
                let line = std::mem::take(&mut self.partial);
                self.commit(line, plan, active, stop);
            }
            if self.unread.is_empty() { return true; }
            let unread = &self.chunk[self.unread.clone()];
            let end = unread.iter().position(|c| *c == b'\n').map(|i| i + 1);
            let part = self.unread.start..self.unread.start + end.unwrap_or(unread.len());
            if self.partial.is_empty() && end.is_some() {
                // A whole line in the buffer is copied out once it is admitted.
                let Some(plan) = self.plan(&self.chunk[part.clone()], true) else { return false };
                self.unread.start = part.end;
                // A blank line is skipped where it lies, never copied.
                if !matches!(plan, Plan::Blank) { self.commit(self.chunk[part].to_vec(), plan, active, stop); }
                continue;
            }
            // Grow the partial line as a vector would, within the room left
            // (its old and new buffers are both live while it moves).
            let need = self.partial.len() + part.len();
            if need > self.partial.capacity() {
                let capacity = (2 * self.partial.capacity()).min(self.room()).max(need);
                if capacity > self.room() { return false; }
                self.partial.reserve_exact(capacity - self.partial.len());
            }
            self.partial.extend_from_slice(&self.chunk[part.clone()]);
            self.unread.start = part.end;
        }
    }

    fn poll(&mut self, input: &mut BufReader<std::fs::File>, active: &mut PendingLine,
        stop: &crate::supervise::SessionStop) -> Result<()> {
        // Stdin has ended: what was read is all the session serves.
        if self.ended { return Ok(()); }
        if !self.take_lines(active, stop) { return Ok(()); }
        let chunk = vork_limits::session::READ_CHUNK_BYTES;
        if self.chunk.is_empty() {
            if self.room() < chunk { return Ok(()); }
            self.chunk = vec![0; chunk];
        }
        let available = queued_bytes(input.get_mut()).saturating_add(input.buffer().len() as u64).min(chunk as u64) as usize;
        if available == 0 { return Ok(()); }
        input.read_exact(&mut self.chunk[..available])?;
        self.unread = 0..available;
        self.take_lines(active, stop);
        Ok(())
    }

    /// Bytes read but not queued: a partial line and the read buffer's rest.
    fn take_unqueued(&mut self) -> Vec<u8> {
        let mut bytes = std::mem::take(&mut self.partial);
        bytes.extend_from_slice(&self.chunk[std::mem::take(&mut self.unread)]);
        bytes
    }

    fn next(&mut self, input: &mut BufReader<std::fs::File>) -> Result<Option<PendingLine>> {
        // The request in progress has been answered, and with it the copy of
        // its superseder's id.
        self.superseder = 0;
        self.stalled = false;
        if let Some(line) = self.pending.pop_front() {
            self.pending_opens -= usize::from(line.is_open);
            self.queued -= line.charge;
            // Return slots as the queue drains: the budget charges what it holds.
            if self.pending.len() <= self.pending.capacity() / 4 { self.pending.shrink_to(2 * self.pending.len()); }
            return Ok(Some(line));
        }
        // Nothing is queued: the next line is read whole, as on an idle session.
        let mut bytes = std::mem::take(&mut self.partial);
        if !bytes.ends_with(b"\n") && !self.unread.is_empty() {
            let unread = &self.chunk[self.unread.clone()];
            let end = unread.iter().position(|c| *c == b'\n').map_or(unread.len(), |i| i + 1);
            bytes.extend_from_slice(&unread[..end]);
            self.unread.start += end;
        }
        if !bytes.ends_with(b"\n") && !self.ended {
            match input.read_until(b'\n', &mut bytes) {
                Err(error) if closed(&error) => {},
                other => { other.context("read session request")?; }
            }
            self.ended = !bytes.ends_with(b"\n");
        }
        if bytes.is_empty() { return Ok(None); }
        if !bytes.ends_with(b"\n") { bytes.push(b'\n'); }
        Ok(Some(PendingLine::read(bytes, self.scene.as_ref())))
    }
}

/// Stdin was closed: read as its end.
fn closed(error: &std::io::Error) -> bool {
    #[cfg(unix)]
    { error.raw_os_error() == Some(libc::EBADF) }
    #[cfg(not(unix))]
    { let _ = error; false }
}

/// The parent speaks the public protocol. One worker owns the hot device and
/// installation across requests. Only an explicit open can publish a revision after worker loss.
fn supervised() -> Result<()> {
    let stdin = session_input()?;
    #[cfg(target_os = "linux")]
    crate::supervise::enlarge_pipe(libc::STDOUT_FILENO);
    let stdout = std::io::BufWriter::with_capacity(256 * 1024, std::io::stdout());
    supervised_with(stdin, stdout, crate::supervise::SessionWorker::spawn)
}

fn supervised_with(
    mut stdin: BufReader<std::fs::File>,
    mut stdout: impl Write,
    mut spawn_worker: impl FnMut() -> Result<crate::supervise::SessionWorker>,
) -> Result<()> {
    let mut worker: Option<crate::supervise::SessionWorker> = None;
    let mut revision = 0;
    let mut installs = 0;
    let mut revision_offset = 0;
    let mut installs_offset = 0;
    let mut incoming = ReadAhead::default();
    let mut latest_edit_refused = false;
    loop {
        if let Some(active) = &worker {
            if let Some(reason) = incoming.wait(&mut stdin, || active.terminal_reason())? {
                finish_terminal(&mut stdin, &mut stdout, worker.take(), None, &reason, &mut incoming);
            }
        }
        let Some(mut request) = incoming.next(&mut stdin)? else { break };
        if let Some(reply) = request.not_text_reply() { write_reply(&mut stdout, &reply)?; continue; }
        if request.line.trim().is_empty() { continue; }
        if let Some(reply) = request.superseded_reply() { write_reply(&mut stdout, &reply)?; continue; }
        if worker.is_none() {
            let next = spawn_worker()?;
            revision_offset = revision;
            installs_offset = installs;
            worker = Some(next);
        }
        let active = worker.as_mut().unwrap();
        let stop = active.stop.clone();
        stop.set(false);
        let response = if request.render_id.is_some() {
            // The exchange stages the entire reply (header and any binary payload)
            // before publishing so worker loss never truncates a frame on stdout.
            // Input monitoring never blocks on an unfinished line.
            let line = request.line.clone();
            std::thread::scope(|scope| -> Result<_> {
                use std::sync::mpsc::{sync_channel, RecvTimeoutError};
                let (send, receive) = sync_channel(1);
                scope.spawn(move || { let _ = send.send(active.exchange(&line)); });
                loop {
                    incoming.poll(&mut stdin, &mut request, &stop)?;
                    match receive.recv_timeout(std::time::Duration::from_millis(2)) {
                        Ok(reply) => return Ok(reply),
                        Err(RecvTimeoutError::Timeout) => {},
                        Err(RecvTimeoutError::Disconnected) => anyhow::bail!("session worker exchange stopped"),
                    }
                }
            })?
        } else { active.exchange(&request.line) };
        let line = &request.line;
        let (mut reply, staged) = match response {
            Ok(packet) => packet,
            Err(error) => {
                let id = request_error_id(line.as_bytes()).unwrap_or_default();
                if let Some(active) = &worker && let Some(reason) = active.terminal_reason() {
                    let reply = terminal_refusal(&id, &reason);
                    finish_terminal(&mut stdin, &mut stdout, worker.take(), Some(reply), &reason, &mut incoming);
                }
                worker = None;
                let mut reply = failure(&id, &error);
                reply["code"] = serde_json::json!(RefusalCode::WorkerLost);
                reply["error"] = format!("{}. Open the scene again to start a new revision.", reply["error"].as_str().unwrap()).into();
                (reply, crate::supervise::StagedBinary::Empty)
            }
        };
        if let Some(reason) = reply["terminal_error"].as_str().map(str::to_owned) {
            finish_terminal(&mut stdin, &mut stdout, worker.take(), Some(reply), &reason, &mut incoming);
        }
        if let Some(facts) = reply.as_object_mut().and_then(|fields| fields.remove("_delivery_scene")) {
            incoming.scene = serde_json::from_value(facts)?;
        }
        if worker.is_none() { incoming.scene = None; }
        request.complete(&mut reply)?;
        if reply["ok"] == true {
            if let Some(local) = reply["revision"].as_u64() {
                revision = local + revision_offset;
                reply["revision"] = revision.into();
                if let Some(receipt) = reply.get_mut("_internal") {
                    receipt["revision"] = revision.into();
                }
            }
            if let Some(local) = reply["installs"].as_u64() {
                installs = local + installs_offset;
                reply["installs"] = installs.into();
            }
            if reply.get("changed").is_some() {
                // A successful open publishes a revision, even for an identical document.
                latest_edit_refused = false;
            } else if latest_edit_refused && let Some(rendered) = reply.get_mut("result") {
                let message = format!("Rendered revision {revision}. The latest session edit was refused.");
                rendered["warnings"].as_array_mut().expect("render reply warnings").push(serde_json::json!(
                    vork_render::RenderWarning {
                        code: "session_edit_refused",
                        requested: serde_json::json!({"operation": "open"}),
                        dropped: message.clone(),
                    }
                ));
                let warnings = reply.as_object_mut().unwrap().entry("warnings").or_insert_with(|| serde_json::json!([]));
                warnings.as_array_mut().unwrap().push(serde_json::json!({
                    "code":"session_edit_refused", "subject":{"operation":"open"}, "message":message
                }));
                let _ = writeln!(std::io::stderr(), "WARNING: {message}");
            }
        } else if request.is_open {
            latest_edit_refused = true;
        }
        if staged.is_empty() {
            write_reply(&mut stdout, &reply)?;
        } else {
            write_reply_line(&mut stdout, &reply)?;
            worker.as_mut().unwrap().write_staged(staged, &mut stdout)?;
            stdout.flush().map_err(crate::output::error)?;
        }
        if let Some(active) = &worker {
            active.start_catalogue();
        }
        if request.is_close && reply["ok"] == true { break; }
    }
    if let Some(worker) = worker { worker.finish()?; }
    Ok(())
}

#[cfg(test)]
thread_local! {
    static REQUEST_HEADER_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn parse_request_header<'a, T: Deserialize<'a>>(line: &'a str) -> serde_json::Result<T> {
    #[cfg(test)]
    REQUEST_HEADER_PARSES.with(|count| count.set(count.get() + 1));
    serde_json::from_str(line)
}

fn has_open_operation(line: &str) -> bool {
    #[derive(Deserialize)]
    struct Operation { op: String }
    // Skip the document so even a request refused at the scene depth limit can be identified.
    parse_request_header::<Operation>(line).is_ok_and(|request| request.op == "open")
}

/// An unreadable envelope is distinct from a complete request with no usable id:
/// terminal delivery may end partway through a writer's last request.
fn request_error_id(bytes: &[u8]) -> Option<serde_json::Value> {
    #[derive(Deserialize)]
    struct Envelope<'a> {
        #[serde(borrow)]
        id: Option<&'a serde_json::value::RawValue>,
    }
    if bytes.trim_ascii_start().first() != Some(&b'{') { return None; }
    let envelope = serde_json::from_slice::<Envelope>(bytes).ok()?;
    let id = envelope.id.and_then(|raw| {
        let bytes = raw.get().as_bytes();
        if vork_scene::diagnostics::too_deep(bytes, vork_scene::MAX_JSON_DEPTH, "id").is_some() { return None; }
        vork_scene::diagnostics::read_value(bytes).ok()
    });
    Some(id.unwrap_or_default())
}

fn finish_terminal(stdin: &mut BufReader<std::fs::File>, stdout: &mut impl Write,
    worker: Option<crate::supervise::SessionWorker>, failed: Option<serde_json::Value>, reason: &str, incoming: &mut ReadAhead) -> ! {
    let result = (|| -> Result<()> {
        if let Some(failed) = failed { write_reply(stdout, &failed)?; }
        for line in incoming.pending.drain(..) {
            let id = request_error_id(line.bytes()).unwrap_or_default();
            write_reply(stdout, &terminal_refusal(&id, reason))?;
        }
        deliver_loss_prefixed(stdin, |value| write_reply(stdout, &value), None, reason, incoming.take_unqueued())
    })();
    if let Err(error) = result {
        let _ = writeln!(std::io::stderr(), "could not deliver GPU loss to session client: {error:#}");
    }
    if let Some(worker) = worker && let Err(error) = worker.reap_terminal() {
        let _ = writeln!(std::io::stderr(), "{error:#}");
    }
    std::process::exit(4);
}

/// Bytes already waiting beyond the reader's own buffer. The terminal path must
/// not wait for another request or for a writer to finish a partial line.
fn queued_bytes(file: &mut std::fs::File) -> u64 {
    use std::io::Seek;
    if let Ok(meta) = file.metadata() && meta.is_file() {
        return meta.len().saturating_sub(file.stream_position().unwrap_or(meta.len()));
    }
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let mut available: libc::c_int = 0;
        // SAFETY: FIONREAD writes a single int and does not consume input.
        if unsafe { libc::ioctl(file.as_raw_fd(), libc::FIONREAD, &mut available) } == 0 {
            return available.max(0) as u64;
        }
    }
    #[cfg(windows)]
    if let Some(available) = pipe_bytes(file) { return available; }
    0
}

#[cfg(windows)]
fn pipe_bytes(file: &std::fs::File) -> Option<u64> {
    use std::{ffi::c_void, os::windows::io::AsRawHandle, ptr};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn PeekNamedPipe(pipe: *mut c_void, buf: *mut c_void, size: u32, read: *mut u32,
            available: *mut u32, left: *mut u32) -> i32;
    }
    let mut available = 0;
    // SAFETY: query only the byte count of the SDK's stdin pipe.
    let ok = unsafe { PeekNamedPipe(file.as_raw_handle(), ptr::null_mut(), 0, ptr::null_mut(),
        &mut available, ptr::null_mut()) };
    (ok != 0).then_some(u64::from(available))
}

/// Pipes can stay open indefinitely. Recheck terminal state while waiting for input.
fn idle_loss<T>(stdin: &BufReader<std::fs::File>, mut loss: impl FnMut() -> Option<T>) -> std::io::Result<Option<T>> {
    loop {
        if let Some(reason) = loss() { return Ok(Some(reason)); }
        if !stdin.buffer().is_empty() { return Ok(None); }
        #[cfg(unix)]
        {
            use std::io::IsTerminal;
            use std::os::fd::AsRawFd;
            let fd = stdin.get_ref().as_raw_fd();
            // Preserve read-driven terminal timeouts and nonblocking input.
            if stdin.get_ref().is_terminal() { return Ok(None); }
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            if !scratch::can_wait_for_input(fd) { return Ok(None); }
            let mut input = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
            // SAFETY: poll receives one valid entry.
            match unsafe { libc::poll(&mut input, 1, 100) } {
                n if n > 0 => return Ok(None),
                0 => {},
                _ => {
                    let error = std::io::Error::last_os_error();
                    if error.kind() != std::io::ErrorKind::Interrupted { return Err(error); }
                }
            }
        }
        #[cfg(windows)]
        match pipe_bytes(stdin.get_ref()) {
            Some(0) => std::thread::sleep(std::time::Duration::from_millis(50)),
            _ => return Ok(None),
        }
    }
}

fn write_reply_line(out: &mut impl Write, value: &serde_json::Value) -> Result<()> {
    serde_json::to_writer(&mut *out, value).map_err(|e| crate::output::error(e.into()))?;
    out.write_all(b"\n").map_err(crate::output::error)
}

pub(super) fn write_reply(out: &mut impl Write, value: &serde_json::Value) -> Result<()> {
    write_reply_line(out, value)?;
    out.flush().map_err(crate::output::error)
}

fn terminal_refusal(id: &serde_json::Value, reason: &str) -> serde_json::Value {
    serde_json::json!({"id": id, "ok": false, "kind": "device",
        "code": RefusalCode::DeviceLost, "error": reason, "terminal_error": reason})
}

fn deliver_loss(stdin: &mut BufReader<std::fs::File>, reply: impl FnMut(serde_json::Value) -> Result<()>,
    failed: Option<serde_json::Value>, reason: &str) -> Result<()> {
    deliver_loss_prefixed(stdin, reply, failed, reason, Vec::new())
}

/// `read` holds bytes read from stdin but not queued, which may hold whole lines.
fn deliver_loss_prefixed(stdin: &mut BufReader<std::fs::File>, mut reply: impl FnMut(serde_json::Value) -> Result<()>,
    failed: Option<serde_json::Value>, reason: &str, read: Vec<u8>) -> Result<()> {
    if let Some(failed) = failed { reply(failed)?; }
    let available = queued_bytes(stdin.get_mut()) + stdin.buffer().len() as u64;
    let mut queued = read.as_slice().chain(stdin.take(available));
    let mut line = Vec::new();
    loop {
        queued.read_until(b'\n', &mut line)?;
        if line.is_empty() { break; }
        if !line.iter().all(u8::is_ascii_whitespace) {
            match request_error_id(&line) {
                Some(id) => reply(terminal_refusal(&id, reason))?,
                None if line.ends_with(b"\n") => reply(terminal_refusal(&serde_json::Value::Null, reason))?,
                None => break, // Incomplete line from a writer that still holds stdin.
            }
        }
        line.clear();
    }
    Ok(())
}

fn exit_lost(stdin: &mut BufReader<std::fs::File>, mut reply: impl FnMut(serde_json::Value) -> Result<()>,
    failed: Option<serde_json::Value>) -> ! {
    let reason = vork_render::failure::GpuLost.to_string();
    crate::supervise::record_terminal(&reason);
    if let Err(error) = deliver_loss(stdin, &mut reply, failed, &reason) {
        let _ = writeln!(std::io::stderr(), "could not deliver GPU loss to session client: {error:#}");
    }
    vork_render::shot::exit_gpu_lost()
}

/// Serve requests until close, EOF or a reported device loss.
pub fn run(gpu: Option<vork_render::GpuSelection>) -> Result<()> {
    if !crate::supervise::worker() { return supervised(); }
    let _journal = crate::supervise::events(false)?;
    if let Some(index) = gpu { vork_render::select_gpu(index); }
    let mut requested = None;
    serve(|worker, shot| {
        let result = worker.render_cli(shot)?;
        if result.0["interrupted"] != true && let Some(cache) = worker.native_catalogue_cache()
            && requested.as_deref() != Some(cache)
        {
            match crate::setup::request_catalogue(cache) {
                Ok(()) => requested = Some(cache.to_owned()),
                Err(error) => eprintln!("Could not schedule background shader setup: {error:#}"),
            }
        }
        Ok(result)
    })
}

fn session_input() -> Result<BufReader<std::fs::File>> {
    #[cfg(unix)]
    let input = std::os::fd::AsFd::as_fd(&std::io::stdin()).try_clone_to_owned();
    #[cfg(windows)]
    let input = std::os::windows::io::AsHandle::as_handle(&std::io::stdin()).try_clone_to_owned();
    // Own the only read buffer so both shutdown and idle maintenance see prefetched input.
    Ok(BufReader::new(std::fs::File::from(input.context("duplicate session input")?)))
}

fn serve(mut render: impl FnMut(&mut Worker, Shot) -> Result<(serde_json::Value, Reuse)>) -> Result<()> {
    let mut stdin = session_input()?;
    #[cfg(target_os = "linux")]
    crate::supervise::enlarge_pipe(libc::STDOUT_FILENO);
    let mut stdout = std::io::BufWriter::with_capacity(256 * 1024, std::io::stdout());
    let mut worker = Worker::new();
    let loss = worker.gpu_loss().clone();
    let stop = crate::supervise::SessionStop::for_worker()?;
    let mut exposure: Option<Exposure> = None;
    loop {
        let mut reply = |value| write_reply(&mut stdout, &value);
        // Leave ready input visible to maintenance until we hold the guard.
        if idle_loss(&stdin, || loss.is_lost().then_some(()))?.is_some() {
            exit_lost(&mut stdin, &mut reply, None);
        }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        let mut request_guard = scratch::request();
        let mut line = String::new();
        let read = stdin.read_line(&mut line);
        // Rust's Stdin treats EBADF (including write-only stdin) as EOF.
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        let read = match read {
            Err(error) if error.raw_os_error() == Some(libc::EBADF) => Ok(0),
            other => other,
        };
        if read.context("read session request")? == 0 { break; }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        request_guard.buffered_input(!stdin.buffer().is_empty());
        if line.trim().is_empty() { continue; }
        // Match BufRead::lines, including for the request depth diagnostic.
        if line.ends_with('\n') {
            line.pop();
            if line.ends_with('\r') { line.pop(); }
        }
        // An inline document is one level inside the request.
        // A request nested past the limit carries a document nested past it: that is the scene's refusal, not a
        // malformed request, and the session goes on to the next request.
        let read = match vork_scene::diagnostics::too_deep(line.as_bytes(), vork_scene::MAX_JSON_DEPTH + 1, "request") {
            Some(refusal) => Err(refusal.context(vork_render::failure::FailureKind::Scene)),
            None => vork_scene::diagnostics::read_value(line.as_bytes()).map_err(|error| usage(anyhow::anyhow!("request is not a JSON object: {error}"))),
        };
        let mut value: serde_json::Value = match read {
            Ok(value) => value,
            Err(error) => {
                reply(failure(&request_error_id(line.as_bytes()).unwrap_or_default(), &error))?;
                continue;
            }
        };
        let id = value.as_object_mut().and_then(|object| object.remove("id")).unwrap_or(serde_json::Value::Null);
        if loss.is_lost() {
            exit_lost(&mut stdin, &mut reply, Some(failure(&id, &vork_render::failure::GpuLost.into())));
        }
        let pending_exposure = if value["op"] == "render" {
            match Exposure::prepare(exposure.as_ref(), &id, &mut value) {
                Ok(pending) => pending,
                Err(error) => { reply(failure(&id, &usage(error)))?; continue; }
            }
        } else { None };
        let request: Request = match serde_json::from_value(value) {
            Ok(request) => request,
            Err(error) => { reply(failure(&id, &usage(anyhow::anyhow!("{error}; requests are hello, open {{scene | document, base}}, render {{out, at, profile, set, view, channels, provisional}}, ask {{questions}} and close (vork help session)"))))?; continue; }
        };
        if let Request::Render(render) = &request && let Some(target) = &render.supersedes
            && (id.is_null() || target == &id) {
            reply(failure(&id, &usage(anyhow::anyhow!("supersedes requires a distinct render id"))))?;
            continue;
        }
        let previous_generation = worker.exposure_generation();
        let closing = matches!(&request, Request::Close {});
        let mut jpeg_bytes = None;
        let mut pixel_sink = None;
        let mut id_sink = None;
        let phase = match &request {
            Request::Open { progress: true, .. } => Some(vork_slang::progress::Phase::Setup("opening scene")),
            Request::Render(r) if r.progress => Some(vork_slang::progress::Phase::Render("preparing render")),
            _ => None,
        };
        let monitor = phase.map(|phase| RequestProgress::start(&id, phase)).transpose()?;
        let (result, warnings) = vork_render::session_warnings(|| match request {
            Request::Ask { questions } => worker.ask(&questions).map_err(crate::ask::single_line).map(|answers|serde_json::json!({
                "id":id,"ok":true,"revision":worker.revision(),"answers":answers,
            })),
            Request::Open { scene, document, base, .. } => open(&mut worker, scene, document, base).and_then(|mut opened| {
                opened["_delivery_scene"] = serde_json::to_value(worker.delivery_scene())?;
                opened["id"] = id.clone();
                opened["ok"] = true.into();
                Ok(opened)
            }),
            Request::Render(request) => { let provisional = request.provisional; request.delivery().and_then(|(mut shot, quality)| {
                if let Some(exposure) = &pending_exposure {
                    let mut window = exposure.window;
                    let overrides = vork_scene::CallOverrides::resolve(shot.settings.clone()).map_err(usage)?;
                    let settings = shot.profile.as_ref().expect("session profile").resolve(&overrides.settings).map_err(usage)?;
                    if settings.integrator.is_path() && settings.integrator.denoiser().is_none() {
                        // Retain the guides from sample zero, even if the first delivery is raw.
                        window.denoise.get_or_insert(false);
                        shot.settings.insert("denoise".into(), true.into());
                    }
                    shot.sample_window = Some(window);
                }
                if let Some(stop) = &stop { shot.stop = Some(stop.clone()); }
                pixel_sink = shot.reply_pixels.clone();
                id_sink = shot.reply_ids.clone();
                render(&mut worker, shot).map(|(report, reuse)| (report, reuse, quality))
            }).and_then(|(report, reuse, jpeg)| {
                if report["interrupted"] == true {
                    pixel_sink = None;
                    id_sink = None;
                    return Ok(serde_json::json!({"id":id,"ok":false,"kind":"superseded"}));
                }
                let mut rendered = serde_json::json!({
                    "id": id, "ok": true, "revision": worker.revision(), REUSE_KEY: reuse.name(), "installs": worker.installs(),
                    "provisional": provisional, "_internal": report["_internal"],
                    "device_reused": report["device_reused"], "install_reused": report["install_reused"],
                    "result": {"warnings": report["warnings"], "exposure": report["exposure"], "sidecars": report["sidecars"], "frames": report["frames"]},
                    "timing": {"wall_ms": report["wall_ms"], "device_ms": report["device_ms"], "install_ms": report["install_ms"],
                        "ready_ms": report["ready_ms"], "first_frame_ms": report["first_frame_ms"], "loop_wall_ms": report["loop_wall_ms"]},
                    "report": if report["render_settings"].is_null() { serde_json::Value::Null } else { serde_json::json!({"render_settings": report["render_settings"]}) },
                });
                if let Some(p) = &pending_exposure { rendered["result"]["samples"] = p.window.end.into(); }
                if !report["frame_budget"].is_null() {
                    rendered["result"]["frame_budget"] = report["frame_budget"].clone();
                }
                if let Some(sink) = &pixel_sink {
                    let bytes = sink.get().context("still completed without pixels")?;
                    let [width, height]: [u32; 2] = serde_json::from_value(report["resolution"].clone())?;
                    anyhow::ensure!(u64::from(width) * u64::from(height) == (bytes.len() / 4) as u64 && bytes.len() % 4 == 0,
                        "RGBA8 readback size disagrees with render resolution");
                    let (format, len) = if let Some(quality) = jpeg {
                        let encoded = vork_render::jpeg::encode(width, height, bytes, quality)?;
                        let len = encoded.len();
                        jpeg_bytes = Some(encoded);
                        ("jpeg", len)
                    } else { ("rgba8", bytes.len()) };
                    rendered["result"]["pixels"] = serde_json::json!({"format":format,"width":width,"height":height,"bytes":len});
                }
                if let Some(sink) = &id_sink {
                    let ids = sink.get().context("still completed without object IDs")?;
                    let [width, height]: [u32; 2] = serde_json::from_value(report["resolution"].clone())?;
                    anyhow::ensure!(u64::from(width) * u64::from(height) == ids.ids.len() as u64,
                        "object_index readback size disagrees with render resolution");
                    rendered["result"]["object_index"] = serde_json::json!({"format":"u16","width":width,"height":height,
                        "bytes":ids.ids.len() * 2,"object_ids":&*ids.object_ids});
                }
                Ok(rendered)
            }) }
            Request::Close {} => {
                worker.close();
                Ok(serde_json::json!({"id": id, "ok": true}))
            }
            Request::Hello {} => Ok(hello(&id)),
        });
        let with_warnings = |mut value: serde_json::Value| {
            if !warnings.is_empty() { value["warnings"] = serde_json::json!(warnings); }
            value
        };
        if let Some(monitor) = monitor { monitor.finish()?; }
        // Follow the worker's publication of a new output or opened revision,
        // and its ownership of a prefix taken for in-place continuation.
        if worker.exposure_generation() != previous_generation {
            exposure = pending_exposure.filter(|_| result.as_ref().is_ok_and(|reply| reply["ok"] == true));
        }
        match vork_render::failure::after_gpu(&loss, result) {
            Ok(value) => {
                let ok = value["ok"] == true;
                reply(with_warnings(value))?;
                // Binary replies follow the line in a fixed order: colour, then object IDs.
                if ok && let Some(bytes) = jpeg_bytes.as_ref().or_else(|| pixel_sink.as_ref().and_then(|sink| sink.get())) {
                    stdout.write_all(bytes).map_err(crate::output::error)?;
                }
                if ok && let Some(ids) = id_sink.as_ref().and_then(|sink| sink.get()) {
                    let bytes = ids.ids.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>();
                    stdout.write_all(&bytes).map_err(crate::output::error)?;
                }
                stdout.flush().map_err(crate::output::error)?;
            }
            Err(error) if error.is::<vork_render::failure::GpuLost>() => {
                exit_lost(&mut stdin, &mut reply, Some(with_warnings(failure(&id, &error))))
            }
            Err(error) => reply(with_warnings(failure(&id, &error)))?,
        }
        if closing { break; }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            drop(request_guard);
            vork_render::after_compile_reply(scratch::schedule);
        }
    }
    // Every output is delivered and every reply flushed; skip driver teardown like one-shot renders.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let _shutdown_guard = scratch::request();
    let mut reply = |value| write_reply(&mut stdout, &value);
    if loss.is_lost() { exit_lost(&mut stdin, &mut reply, None); }
    let _ = std::io::stderr().flush();
    worker.finish_pipeline_save();
    worker.close();
    if loss.is_lost() { exit_lost(&mut stdin, &mut reply, None); }
    drop(stdout);
    vork_render::shot::exit_process(0)
}

#[cfg(test)]
#[path = "../tests/support/render_refusals.rs"]
mod render_refusals;

#[cfg(test)]
mod loss_tests {
    use super::*;
    use std::{process::{Command, Stdio}, time::{Duration, Instant}};

    #[test]
    fn reply_destination_selects_color_readback_without_a_file() -> Result<()> {
        let request: RenderRequest = serde_json::from_value(serde_json::json!({
            "out":{"reply":"rgba8"}, "at":0, "provisional":true
        }))?;
        let shot = request.shot()?;
        assert!(shot.reply_pixels.is_some() && shot.no_write && shot.out.is_empty());
        assert_eq!(shot.outputs, [vork_render::shot::Output::Color]);
        assert_eq!(shot.settings["samples"], 1);
        assert_eq!(shot.settings["denoise"], false);
        Ok(())
    }

    #[test]
    fn object_index_replies_alone_or_with_pixels_and_refuse_files() -> Result<()> {
        use serde_json::json;
        use vork_render::shot::Output;
        for (out, pixels) in [(json!({"reply":"object_index"}), false), (json!([{"reply":"rgba8"},{"reply":"object_index"}]), true),
            (json!([{"reply":"object_index"},{"reply":"rgba8"}]), true)] {
            let shot = serde_json::from_value::<RenderRequest>(json!({"out":out}))?.shot()?;
            assert_eq!(shot.reply_pixels.is_some(), pixels);
            assert!(shot.reply_ids.is_some() && shot.out.is_empty() && shot.no_write);
            assert_eq!(shot.outputs.contains(&Output::Color), pixels);
            assert!(shot.outputs.contains(&Output::ObjectIndex));
        }
        let plain = serde_json::from_value::<RenderRequest>(json!({"out":{"reply":"rgba8"}}))?.shot()?;
        assert!(plain.reply_ids.is_none() && plain.outputs == [Output::Color]);
        for (request, message) in [
            (json!({"out":[{"reply":"object_index"},"still.png"]}), "reply destinations"),
            (json!({"out":[{"reply":"object_index"},{"reply":"object_index"}]}), "reply destinations"),
            (json!({"out":{"reply":"depth"}}), "reply destinations"),
            (json!({"out":{"reply":"object_index"},"channels":["depth"]}), "single still"),
            (json!({"out":{"reply":"object_index"},"provisional":true}), "cannot be provisional"),
        ] {
            let error = serde_json::from_value::<RenderRequest>(request)?.shot().err().expect("refused reply");
            assert_eq!(vork_render::failure::exit_code(&error), 2, "{error:#}");
            assert_eq!(failure(&json!(1), &error)["code"], "invalid_request");
            assert!(format!("{error:#}").contains(message), "{error:#}");
        }
        Ok(())
    }

    #[test]
    fn frame_budget_parses_and_refuses_invalid_combinations() -> Result<()> {
        use serde_json::json;
        let ok = serde_json::from_value::<RenderRequest>(json!({
            "out": {"reply": "rgba8"},
            "profile": "std/final",
            "frame_budget": {"target_ms": 33.3, "min_scale": 0.25}
        }))?.shot()?;
        assert_eq!(ok.frame_budget, Some(vork_render::realtime::FrameBudget { target_ms: 33.3, min_scale: Some(0.25) }));
        assert!(FEATURES.contains(&"frame_budget"));

        for (request, message) in [
            (json!({"out":{"reply":"rgba8"},"frame_budget":{"target_ms":0}}), "target_ms"),
            (json!({"out":{"reply":"rgba8"},"frame_budget":{"target_ms":33.3,"min_scale":1.5}}), "min_scale"),
            (json!({"out":{"reply":"rgba8"},"frame_budget":{"target_ms":33.3},"provisional":true}), "provisional"),
            (json!({"out":{"reply":"rgba8"},"frame_budget":{"target_ms":33.3},"sample_budget":4}), "sample_budget"),
            (json!({"out":{"reply":"rgba8"},"frame_budget":{"target_ms":33.3},"frame_start":0}), "single still"),
            (json!({"out":{"reply":"object_index"},"frame_budget":{"target_ms":33.3}}), "object_index"),
        ] {
            let error = serde_json::from_value::<RenderRequest>(request)?.shot().err().expect("refused frame_budget");
            assert_eq!(vork_render::failure::exit_code(&error), 2, "{error:#}");
            assert!(format!("{error:#}").contains(message), "{error:#}");
        }
        Ok(())
    }

    #[test]
    fn view_request_carries_the_camera_and_refuses_what_it_cannot_draw() -> Result<()> {
        use serde_json::json;
        let view = json!({"translation":[0,1,4],"rotation":{"euler":[-0.2,0,0]},"lens":35,"fit":"vertical"});
        let request: RenderRequest = serde_json::from_value(json!({"out":{"reply":"rgba8"},"view":view}))?;
        let shot = request.shot()?;
        let view = shot.view.expect("view shot");
        assert_eq!(view.translation, [0., 1., 4.]);
        assert_eq!(view.inputs.keys().collect::<Vec<_>>(), ["fit", "lens"]);
        for (view, set, message) in [
            (json!({"lens":35}), json!({"camera":"cam"}), "view and set.camera both select the camera"),
            (json!({"lense":35}), json!({}), "unknown std/camera input \"lense\""),
            (json!({"rotation":[0,0,0,0]}), json!({}), "view.rotation must be a finite, nonzero"),
            (json!({"lens":{"image":"plate"}}), json!({}), "view.lens: std/camera inputs are numbers"),
        ] {
            let request: RenderRequest = serde_json::from_value(json!({"out":{"reply":"rgba8"},"view":view,"set":set}))?;
            let error = request.shot().err().expect("refused view");
            assert_eq!(vork_render::failure::exit_code(&error), 2, "{error:#}");
            assert_eq!(failure(&json!(1), &error)["code"], "invalid_view");
            assert!(format!("{error:#}").contains(message), "{error:#}");
        }
        Ok(())
    }

    #[test]
    fn view_replacement_stops_a_render_that_needs_a_camera_but_not_on_a_canvas() -> Result<()> {
        use serde_json::json;
        let canvas: vork_render::shot::DeliveryScene = serde_json::from_value(json!({"duration":1,"fps":2,"resolution":[64,48],"aovs":[],
            "light_groups":[],"is_path":false,"profile_name":"","has_catchers":false,"has_holdouts":false,
            "omitted_delivery":{"fps":false,"resolution":false},"canvas":true,"needs_camera_selection":false,"relative_stage":null}))?;
        for (scene, stops) in [(test_delivery_scene(true), true), (canvas, false)] {
            let dir = tempfile::tempdir()?;
            let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
            let mut active = PendingLine::new(json!({"id":1,"op":"render","out":"still.png","set":{"camera":"cam"}}).to_string(), Some(&scene));
            let replacement = PendingLine::new(json!({"id":2,"op":"render","out":{"reply":"rgba8"},"supersedes":1,
                "view":{"translation":[0,1,3],"lens":24}}).to_string(), Some(&scene));
            let mut incoming = ReadAhead::default();
            incoming.admit(replacement, &mut active, &stop);
            assert_eq!(vork_render::shot::StopSignal::requested(&stop), stops);
            assert_eq!(active.superseded_reply().is_some(), stops);
        }
        Ok(())
    }

    #[test]
    fn hello_names_the_protocol_and_close_alone_ends_the_supervisor() {
        let reply = hello(&serde_json::json!(7));
        assert_eq!(reply["id"], 7);
        assert_eq!(reply["ok"], true);
        assert_eq!(reply["protocol"], PROTOCOL);
        assert_eq!(reply["features"], serde_json::json!(FEATURES));
        assert!(FEATURES.contains(&"camera_view_target"));
        assert!(FEATURES.contains(&"jpeg"));
        assert_eq!(reply["vork"], env!("CARGO_PKG_VERSION"));
        assert!(PendingLine::new(r#"{"id":1,"op":"close"}"#.into(), None).is_close);
        assert!(!PendingLine::new(r#"{"id":1,"op":"hello"}"#.into(), None).is_close);
    }

    #[test]
    fn every_request_op_refuses_unknown_fields() {
        use serde_json::json;
        assert!(matches!(serde_json::from_value::<Request>(json!({"op":"close"})), Ok(Request::Close {})));
        for request in [
            json!({"op":"hello","extra":123}),
            json!({"op":"open","scene":"scene.json","extra":123}),
            json!({"op":"render","out":"still.png","extra":123}),
            json!({"op":"ask","questions":[],"extra":123}),
            json!({"op":"close","extra":123}),
        ] {
            let error = serde_json::from_value::<Request>(request.clone()).err().expect("unknown field refused");
            assert!(error.to_string().contains("unknown field `extra`"), "{request}: {error}");
        }
    }

    fn test_delivery_scene(needs_camera_selection: bool) -> vork_render::shot::DeliveryScene {
        serde_json::from_value(serde_json::json!({"duration":1,"fps":2,"resolution":[64,48],"aovs":[],"light_groups":[],"is_path":false,"profile_name":"","has_catchers":false,"has_holdouts":false,"omitted_delivery":{"fps":false,"resolution":false},"canvas":false,"needs_camera_selection":needs_camera_selection,"relative_stage":2})).unwrap()
    }

    #[test]
    fn pipelined_requests_parse_each_header_once() -> Result<()> {
        use std::io::{Seek, Write};

        const N: usize = 512;
        let scene = test_delivery_scene(false);
        let mut active = PendingLine::new(r#"{"id":0,"op":"render","out":"active.png"}"#.into(), Some(&scene));
        let dir = tempfile::tempdir()?;
        let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
        let mut file = tempfile::tempfile()?;
        for id in 1..=N {
            writeln!(file, "{}", serde_json::json!({"id":id,"op":"render","out":"queued.png"}))?;
        }
        file.rewind()?;
        let mut input = BufReader::new(file);
        let mut incoming = ReadAhead { scene: Some(scene), ..Default::default() };

        REQUEST_HEADER_PARSES.with(|count| count.set(0));
        incoming.poll(&mut input, &mut active, &stop)?;
        assert_eq!(incoming.pending.len(), N);
        for id in 1..=N {
            assert_eq!(incoming.next(&mut input)?.unwrap().render_id, Some(id.into()));
        }
        assert_eq!(REQUEST_HEADER_PARSES.with(|count| count.get()), N);
        Ok(())
    }

    use vork_limits::test_heap as held;
    #[global_allocator]
    static ALLOCATOR: vork_limits::test_heap::Counting = vork_limits::test_heap::Counting;

    /// A client writes `lines` while one render runs. However the bytes are
    /// split into requests, the supervisor never holds more than its read-ahead
    /// budget, not even for a moment while it reads or admits a line, and
    /// then it serves every request whole and in order, polling between them
    /// as it does while each one renders.
    fn requests_written_during_a_render_are_held_within_the_budget(lines: &[impl AsRef<[u8]>]) -> Result<()> {
        use std::io::{Seek, Write};
        use vork_limits::session::READ_AHEAD_BYTES;

        let scene = test_delivery_scene(false);
        let mut active = PendingLine::new(r#"{"id":0,"op":"render","out":"active.png"}"#.into(), Some(&scene));
        let dir = tempfile::tempdir()?;
        let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
        let mut file = tempfile::tempfile()?;
        for line in lines { file.write_all(line.as_ref())?; file.write_all(b"\n")?; }
        file.rewind()?;
        let mut input = BufReader::new(file);
        let mut incoming = ReadAhead { scene: Some(scene), ..Default::default() };

        let before = held::live();
        let mut poll = |incoming: &mut ReadAhead, input: &mut BufReader<std::fs::File>| -> Result<()> {
            held::take_peak();
            incoming.poll(input, &mut active, &stop)?;
            let peak = held::take_peak() - before;
            assert!(peak <= READ_AHEAD_BYTES as isize, "{peak} bytes held reading ahead of {} queued requests", incoming.pending.len());
            Ok(())
        };
        // The render polls for as long as it runs; nothing grows with what is still unread.
        loop {
            let progress = (incoming.pending.len(), incoming.partial.len(), incoming.unread.clone());
            poll(&mut incoming, &mut input)?;
            if (incoming.pending.len(), incoming.partial.len(), incoming.unread.clone()) == progress { break; }
        }
        assert!(incoming.pending.len() < lines.len(), "the client must have written past the budget");
        // Nothing is dropped: every request is served, in order. The
        // supervisor skips a blank line read whole once it is next.
        let next = |incoming: &mut ReadAhead, input: &mut BufReader<std::fs::File>| -> Result<Option<PendingLine>> {
            loop {
                match incoming.next(input)? {
                    Some(request) if request.not_text.is_none() && request.line.trim().is_empty() => {},
                    request => return Ok(request),
                }
            }
        };
        for line in lines.iter().filter(|line| !line.as_ref().trim_ascii().is_empty()) {
            let request = next(&mut incoming, &mut input)?.unwrap();
            let read = request.not_text.as_ref().map_or(request.line.as_bytes(), |(bytes, _)| bytes);
            assert!(read.strip_suffix(b"\n") == Some(line.as_ref()), "requests out of order");
            drop(request);
            poll(&mut incoming, &mut input)?;
        }
        assert!(next(&mut incoming, &mut input)?.is_none());
        Ok(())
    }

    fn render(id: usize, field: &str) -> Vec<u8> {
        format!(r#"{{"id":{id},"op":"render","out":"queued.png"{field}}}"#).into_bytes()
    }

    #[test]
    fn large_requests_that_are_not_utf8_during_a_render_are_held_within_the_budget() -> Result<()> {
        // One stray byte in a MiB of text, and a MiB of nothing but stray bytes
        // (whose lossy text is three bytes per stray byte), between valid requests.
        let mut one_stray = vec![b'x'; 1 << 20];
        one_stray[1 << 19] = 0xff;
        for pad in [one_stray, vec![0xff; 1 << 20]] {
            let lines: Vec<_> = (1..=130).map(|id| {
                let mut line = format!(r#"{{"id":{id},"op":"render","out":"queued.png","note":""#).into_bytes();
                if id % 2 == 1 { line.extend_from_slice(&pad); } else { line.extend(std::iter::repeat_n(b'x', pad.len())); }
                line.extend_from_slice(b"\"}");
                line
            }).collect();
            requests_written_during_a_render_are_held_within_the_budget(&lines)?;
        }
        Ok(())
    }

    #[test]
    fn a_flood_of_short_requests_during_a_render_waits_on_the_pipe() -> Result<()> {
        // Each short request costs a queue slot many times its wire length.
        let lines: Vec<_> = (1..=1_000_000).map(|id| serde_json::json!({"id":id,"op":"hello"}).to_string().into_bytes()).collect();
        requests_written_during_a_render_are_held_within_the_budget(&lines)
    }

    #[test]
    fn a_long_line_streamed_during_a_render_is_charged_as_parsed_before_it_is_parsed() -> Result<()> {
        // Render ids that parse to many times their wire bytes: number arrays
        // (one of 8 MiB, read across many polls) and arrays of one-entry
        // objects. Then ordinary requests, one longer than the budget itself.
        let pad = "x".repeat(1 << 20);
        let mut lines = vec![
            format!(r#"{{"id":[{}0],"op":"render","out":"queued.png"}}"#, "0,".repeat(4 << 20)).into_bytes(),
            format!(r#"{{"id":[{}0],"op":"render","out":"queued.png"}}"#, "0,".repeat(200_000)).into_bytes(),
            format!(r#"{{"id":[{}{{}}],"op":"render","out":"queued.png"}}"#, r#"{"a":0},"#.repeat(100_000)).into_bytes(),
        ];
        lines.extend((1..=48).map(|id| render(id, &format!(r#","note":"{pad}""#))));
        lines.push(render(49, &format!(r#","note":"{}""#, "y".repeat(vork_limits::session::READ_AHEAD_BYTES + (1 << 20)))));
        lines.extend((50..=64).map(|id| render(id, &format!(r#","note":"{pad}""#))));
        requests_written_during_a_render_are_held_within_the_budget(&lines)
    }

    #[test]
    fn a_burst_of_short_requests_drains_into_larger_ones_within_the_budget() -> Result<()> {
        // The queue grows its slots for the burst and stays non-empty while
        // larger requests refill it as the burst drains.
        let pad = "x".repeat(256 << 10);
        let mut lines: Vec<_> = (1..=300_000).map(|id| render(id, "")).collect();
        lines.extend((300_001..=300_600).map(|id| render(id, &format!(r#","note":"{pad}""#))));
        requests_written_during_a_render_are_held_within_the_budget(&lines)
    }

    #[test]
    fn replacements_are_charged_for_the_request_they_parse_and_copy() -> Result<()> {
        // A replacement is parsed whole, copied and converted before it may
        // stop the render. Here each carries an array that parses large.
        let zeros = format!("[{}0]", "0,".repeat(100_000));
        let lines: Vec<_> = (1..=300).map(|id| format!(r#"{{"id":{id},"op":"render","out":{{"reply":"rgba8"}},"supersedes":0,"sample_budget":4,"set":{{"samples":1,"note":{zeros}}}}}"#)).collect();
        requests_written_during_a_render_are_held_within_the_budget(&lines)
    }

    #[test]
    fn replacements_with_string_settings_are_checked_before_they_are_built() -> Result<()> {
        // A string setting is read as `--set` reads it. Strings that would
        // parse to large values must be refused as they are read: the request
        // was charged only for the string.
        let ones = format!("[{}1]", "1,".repeat(100_000));
        let settings = [
            format!(r#""resolution":"{ones}""#),
            format!(r#""resolution":"{}1""#, "1x".repeat(100_000)),
            format!(r#""fps":"{ones}""#),
            format!(r#""seed":"{ones}""#),
        ];
        for setting in settings {
            let lines: Vec<_> = (1..=400).map(|id| format!(r#"{{"id":{id},"op":"render","out":{{"reply":"rgba8"}},"supersedes":0,"sample_budget":4,"set":{{"samples":1,{setting}}}}}"#)).collect();
            requests_written_during_a_render_are_held_within_the_budget(&lines)?;
        }
        Ok(())
    }

    #[test]
    fn blank_lines_during_a_render_are_held_within_the_budget() -> Result<()> {
        // Whitespace lines between requests, each within one read, while the
        // queue fills to its budget. String ids are charged as exactly what
        // they hold, so the queue fills to the byte.
        let blank = " ".repeat(40 << 10);
        let lines: Vec<_> = (1..=12_000).flat_map(|id| {
            let note = "x".repeat(8_000 + id % 7 * 1_000);
            [format!(r#"{{"id":"r{id}","op":"render","out":"queued.png","note":"{note}"}}"#).into_bytes(), blank.clone().into_bytes()]
        }).collect();
        requests_written_during_a_render_are_held_within_the_budget(&lines)
    }

    #[test]
    fn a_request_that_does_not_fit_is_measured_once_while_the_render_polls() -> Result<()> {
        use std::io::{Seek, Write};
        // Its wire bytes fit; the id it parses to does not.
        let scene = test_delivery_scene(false);
        let mut active = PendingLine::new(r#"{"id":0,"op":"render","out":"active.png"}"#.into(), Some(&scene));
        let dir = tempfile::tempdir()?;
        let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
        let mut file = tempfile::tempfile()?;
        file.write_all(&render(1, ""))?;
        writeln!(file)?;
        writeln!(file, r#"{{"id":[{}0],"op":"render","out":"queued.png"}}"#, "0,".repeat(2 << 20))?;
        file.rewind()?;
        let mut input = BufReader::new(file);
        let mut incoming = ReadAhead { scene: Some(scene), ..Default::default() };
        let parses = || REQUEST_HEADER_PARSES.with(|count| count.get());
        // Read the whole line, then find it does not fit.
        let mut polls = 0;
        while !incoming.partial.ends_with(b"\n") && polls < 1_000 {
            incoming.poll(&mut input, &mut active, &stop)?;
            polls += 1;
        }
        incoming.poll(&mut input, &mut active, &stop)?;
        assert_eq!(incoming.pending.len(), 1);
        let measured = parses();
        for _ in 0..100 { incoming.poll(&mut input, &mut active, &stop)?; }
        assert_eq!(parses(), measured, "a stalled render poll measured the waiting line again");
        // Served whole and in order once it is next.
        assert_eq!(incoming.next(&mut input)?.unwrap().render_id, Some(1.into()));
        assert!(incoming.next(&mut input)?.unwrap().render_id.is_some_and(|id| id.as_array().is_some_and(|zeros| zeros.len() == (2 << 20) + 1)));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn part_of_a_request_does_not_hide_a_loss_while_the_client_holds_stdin() -> Result<()> {
        use std::os::{fd::OwnedFd, unix::net::UnixStream};
        use std::sync::atomic::{AtomicBool, Ordering};
        let scene = test_delivery_scene(false);
        let dir = tempfile::tempdir()?;
        let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
        // The rest of a request after a whole one: short, read during a render
        // or at idle, and longer than the read-ahead budget during a render.
        let mut hidden = Vec::new();
        for (rest, during_render) in [(16, true), (16, false), (vork_limits::session::READ_AHEAD_BYTES + (4 << 20), true)] {
            let (reader, mut writer) = UnixStream::pair()?;
            let written = std::sync::Arc::new(AtomicBool::new(false));
            let (hold, release) = std::sync::mpsc::channel::<()>();
            let client = std::thread::spawn({
                let written = written.clone();
                move || -> std::io::Result<()> {
                    writer.write_all(b"{\"id\":1,\"op\":\"render\",\"out\":\"1.png\"}\n{\"id\":2,\"op\":\"render\",\"note\":\"")?;
                    writer.write_all(&vec![b'x'; rest])?;
                    written.store(true, Ordering::SeqCst);
                    // The client pauses mid-line and keeps stdin open.
                    let _ = release.recv();
                    Ok(())
                }
            });
            let mut input = BufReader::new(std::fs::File::from(OwnedFd::from(reader)));
            let mut incoming = ReadAhead { scene: Some(scene.clone()), ..Default::default() };
            let mut active = PendingLine::new(r#"{"id":0,"op":"render","out":"active.png"}"#.into(), Some(&scene));
            if during_render {
                // Poll as a render does until nothing more is taken.
                let mut quiet = 0;
                while quiet < 50 {
                    let progress = (incoming.pending.len(), incoming.partial.len(), incoming.unread.clone());
                    incoming.poll(&mut input, &mut active, &stop)?;
                    quiet = if (incoming.pending.len(), incoming.partial.len(), incoming.unread.clone()) == progress { quiet + 1 } else { 0 };
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            assert_eq!(incoming.next(&mut input)?.unwrap().render_id, Some(1.into()));
            // The worker is lost after the client has paused.
            let mut checks = 0;
            let lost = incoming.wait(&mut input, || { checks += 1; (written.load(Ordering::SeqCst) && checks > 2).then_some("lost") })?;
            if lost != Some("lost") { hidden.push((rest, during_render)); }
            // Unblock a client still writing into a full pipe.
            drop(input);
            drop(hold);
            let _ = client.join().unwrap();
        }
        assert!(hidden.is_empty(), "part of a request was taken for a whole one: (bytes, during a render) {hidden:?}");
        Ok(())
    }

    /// A pseudo-terminal in line mode without echo, as a person typing: its
    /// writing end and the session's stdin.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn terminal() -> Result<(std::fs::File, BufReader<std::fs::File>, u8)> {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        let (mut writer, mut reader) = (-1, -1);
        // SAFETY: openpty writes both descriptors on success; optional arguments are null.
        anyhow::ensure!(unsafe { libc::openpty(&mut writer, &mut reader, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()) } == 0,
            "openpty: {}", std::io::Error::last_os_error());
        // SAFETY: both descriptors are newly opened and each is owned once.
        let (writer, reader) = unsafe { (OwnedFd::from_raw_fd(writer), OwnedFd::from_raw_fd(reader)) };
        let mut termios = std::mem::MaybeUninit::<libc::termios>::uninit();
        // SAFETY: tcgetattr initializes termios on success; tcsetattr reads it.
        let eof = unsafe {
            anyhow::ensure!(libc::tcgetattr(reader.as_raw_fd(), termios.as_mut_ptr()) == 0);
            let mut termios = termios.assume_init();
            termios.c_lflag |= libc::ICANON;
            termios.c_lflag &= !libc::ECHO;
            anyhow::ensure!(libc::tcsetattr(reader.as_raw_fd(), libc::TCSANOW, &termios) == 0);
            termios.c_cc[libc::VEOF]
        };
        Ok((std::fs::File::from(writer), BufReader::new(std::fs::File::from(reader)), eof))
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn end_of_input_typed_at_a_terminal_during_a_request_ends_the_session() -> Result<()> {
        let first = b"{\"id\":1,\"op\":\"render\",\"out\":\"1.png\"}\n";
        let unterminated = b"{\"id\":2,\"op\":\"render\",\"out\":\"2.png\"}";
        let mut read_again = Vec::new();
        for (case, last) in [("Ctrl-D on an empty line", None), ("Ctrl-D twice after an unterminated request", Some(unterminated))] {
            let (mut typing, mut input, eof) = terminal()?;
            typing.write_all(first)?;
            // The request starts the worker; the person ends input while it runs.
            if let Some(last) = last { typing.write_all(last)?; typing.write_all(&[eof])?; }
            typing.write_all(&[eof])?;
            let (done, finished) = std::sync::mpsc::channel();
            let session = std::thread::spawn(move || -> Result<Vec<Option<serde_json::Value>>> {
                let mut incoming = ReadAhead::default();
                let mut ids = vec![incoming.next(&mut input)?.unwrap().render_id];
                incoming.wait(&mut input, || None::<()>)?;
                while let Some(line) = incoming.next(&mut input)? { ids.push(line.render_id); }
                let _ = done.send(());
                Ok(ids)
            });
            if finished.recv_timeout(Duration::from_secs(5)).is_err() {
                read_again.push(case);
                // Answer the reads after the end so the session thread ends.
                typing.write_all(&[eof; 4])?;
            }
            let expected: Vec<_> = std::iter::once(1).chain(last.map(|_| 2)).map(|id| Some(id.into())).collect();
            assert_eq!(session.join().unwrap()?, expected, "{case}");
        }
        assert!(read_again.is_empty(), "the session waited for a second end of input: {read_again:?}");
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn a_line_typed_after_end_of_input_is_not_run_during_the_last_request() -> Result<()> {
        let (mut typing, mut input, eof) = terminal()?;
        // Ctrl-D twice ends the last request, which has no newline.
        typing.write_all(b"{\"id\":1,\"op\":\"render\",\"out\":\"1.png\"}")?;
        typing.write_all(&[eof, eof])?;
        let (started, last_started) = std::sync::mpsc::channel();
        let (typed, line_typed) = std::sync::mpsc::channel();
        let session = std::thread::spawn(move || -> Result<Vec<Option<serde_json::Value>>> {
            let dir = tempfile::tempdir()?;
            let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
            let mut incoming = ReadAhead::default();
            let mut active = incoming.next(&mut input)?.unwrap();
            let mut ids = vec![active.render_id.clone()];
            started.send(()).unwrap();
            // The last request renders; the session polls stdin meanwhile.
            line_typed.recv().unwrap();
            for _ in 0..200 {
                incoming.poll(&mut input, &mut active, &stop)?;
                if !incoming.pending.is_empty() { break; }
                std::thread::sleep(Duration::from_millis(1));
            }
            while let Some(line) = incoming.next(&mut input)? { ids.push(line.render_id); }
            Ok(ids)
        });
        last_started.recv_timeout(Duration::from_secs(5))?;
        typing.write_all(b"{\"id\":2,\"op\":\"render\",\"out\":\"2.png\"}\n")?;
        typed.send(()).unwrap();
        assert_eq!(session.join().unwrap()?, [Some(1.into())], "a line typed after the end of input was run");
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn a_signal_while_waiting_during_a_request_keeps_the_session_and_the_next_request() -> Result<()> {
        use std::os::unix::thread::JoinHandleExt;
        extern "C" fn ignore(_: libc::c_int) {}
        // A handler without SA_RESTART: a blocked read returns EINTR.
        // SAFETY: sigaction reads a zeroed action with a valid handler and writes the previous one.
        let previous = unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = ignore as extern "C" fn(libc::c_int) as libc::sighandler_t;
            libc::sigemptyset(&mut action.sa_mask);
            let mut previous: libc::sigaction = std::mem::zeroed();
            anyhow::ensure!(libc::sigaction(libc::SIGUSR2, &action, &mut previous) == 0);
            previous
        };
        let (mut typing, mut input, _) = terminal()?;
        typing.write_all(b"{\"id\":1,\"op\":\"render\",\"out\":\"1.png\"}\n")?;
        let session = std::thread::spawn(move || -> Result<Vec<Option<serde_json::Value>>> {
            let mut incoming = ReadAhead::default();
            let mut ids = vec![incoming.next(&mut input)?.unwrap().render_id];
            // The worker is busy; the client is typing the next request.
            incoming.wait(&mut input, || None::<()>)?;
            ids.push(incoming.next(&mut input)?.unwrap().render_id);
            Ok(ids)
        });
        for _ in 0..20 {
            std::thread::sleep(Duration::from_millis(10));
            // SAFETY: the thread is alive until it is joined below.
            unsafe { libc::pthread_kill(session.as_pthread_t(), libc::SIGUSR2) };
        }
        typing.write_all(b"{\"id\":2,\"op\":\"render\",\"out\":\"2.png\"}\n")?;
        let ids = session.join().unwrap();
        // SAFETY: restores the action read above.
        unsafe { libc::sigaction(libc::SIGUSR2, &previous, std::ptr::null_mut()) };
        assert_eq!(ids?, [Some(1.into()), Some(2.into())]);
        Ok(())
    }

    #[test]
    fn queued_opens_block_eager_replacement_until_both_are_dequeued() -> Result<()> {
        use std::io::Seek;

        fn input(lines: &[&str]) -> Result<BufReader<std::fs::File>> {
            let mut file = tempfile::tempfile()?;
            for line in lines { writeln!(file, "{line}")?; }
            file.rewind()?;
            Ok(BufReader::new(file))
        }

        let scene = test_delivery_scene(false);
        let mut active = PendingLine::new(r#"{"id":1,"op":"render","out":"still.png"}"#.into(), Some(&scene));
        let mut incoming = ReadAhead { scene: Some(scene), ..Default::default() };
        let dir = tempfile::tempdir()?;
        let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
        // The second open is an operation barrier even if the render header
        // cannot be read or the scene is too deep for the worker.
        let depth = vork_scene::MAX_JSON_DEPTH + 1;
        let deep_open = format!(r#"{{"id":3,"id":3,"op":"open","document":{}0{}}}"#, "[".repeat(depth), "]".repeat(depth));
        let mut opens = input(&[r#"{"id":2,"op":"open","scene":"next.json"}"#, &deep_open])?;
        incoming.poll(&mut opens, &mut active, &stop)?;
        assert!(incoming.next(&mut opens)?.unwrap().is_open);
        assert_eq!(incoming.pending_opens, 1);

        let replacement = r#"{"id":4,"op":"render","out":{"reply":"rgba8"},"supersedes":1}"#;
        incoming.poll(&mut input(&[replacement])?, &mut active, &stop)?;
        assert!(!vork_render::shot::StopSignal::requested(&stop));
        assert!(incoming.next(&mut opens)?.unwrap().is_open);
        assert_eq!(incoming.pending_opens, 0);

        incoming.poll(&mut input(&[replacement])?, &mut active, &stop)?;
        assert!(vork_render::shot::StopSignal::requested(&stop));
        Ok(())
    }

    #[test]
    fn non_utf8_reply_recovers_id_even_with_an_overdepth_document() {
        // Production session requests run on `vork_scene::scene_thread()` (main.rs).
        vork_scene::scene_thread().spawn(|| {
            let depth = vork_scene::MAX_JSON_DEPTH;
            for arrays in [depth, depth + 1] {
                let mut bytes = format!(r#"{{"id":42,"document":{}""#, "[".repeat(arrays)).into_bytes();
                bytes.push(0xff);
                bytes.extend_from_slice(format!("\"{}}}", "]".repeat(arrays)).as_bytes());

                let reply = PendingLine::read(bytes, None).not_text_reply().unwrap();
                assert_eq!(reply["id"], 42);
                assert!(reply["error"].as_str().unwrap().contains("not UTF-8 text"));
            }
        }).unwrap().join().unwrap();
    }

    #[test]
    fn diagnostic_id_depth_is_limited_independently_of_the_envelope() {
        vork_scene::scene_thread().spawn(|| {
            for depth in [vork_scene::MAX_JSON_DEPTH, vork_scene::MAX_JSON_DEPTH + 1] {
                let id = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
                let request = format!(r#"{{"id":{id}}}"#);
                let value = request_error_id(request.as_bytes()).unwrap();
                if depth == vork_scene::MAX_JSON_DEPTH {
                    assert_eq!(value.to_string(), id);
                } else {
                    assert!(value.is_null());
                }
            }
        }).unwrap().join().unwrap();
    }

    #[test]
    fn refused_replacement_leaves_stop_and_queue_unchanged() -> Result<()> {
        use serde_json::json;
        let scene = test_delivery_scene(false);
        let dir = tempfile::tempdir()?;
        let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
        for options in super::render_refusals::cases(&dir.path().join("look.png")) {
            let mut request = json!({"op":"render","id":2,"supersedes":1});
            request.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
            let mut active = PendingLine::new(json!({"id":1,"op":"render","out":{"reply":"rgba8"}}).to_string(), Some(&scene));
            let mut incoming = ReadAhead::default();
            incoming.admit(PendingLine::new(request.to_string(), Some(&scene)), &mut active, &stop);
            assert!(!vork_render::shot::StopSignal::requested(&stop), "{request}");
            assert!(active.superseded_reply().is_none(), "{request}");
            assert_eq!(incoming.pending.len(), 1, "{request}");
        }
        Ok(())
    }

    #[test]
    fn replacement_without_a_required_camera_cannot_stop_a_render() -> Result<()> {
        use serde_json::json;
        let scene = test_delivery_scene(true);
        let mut active = PendingLine::new(json!({"id":1,"op":"render","out":"still.png","set":{"camera":"view"}}).to_string(), Some(&scene));
        let replacement = PendingLine::new(json!({"id":2,"op":"render","out":"next.png","supersedes":1}).to_string(), Some(&scene));
        let mut incoming = ReadAhead::default();
        let dir = tempfile::tempdir()?;
        let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
        incoming.admit(replacement, &mut active, &stop);
        assert!(!vork_render::shot::StopSignal::requested(&stop));
        assert_eq!(incoming.pending.len(), 1);
        Ok(())
    }

    #[test]
    fn late_admission_preserves_the_workers_published_reply() -> Result<()> {
        use serde_json::json;
        let scene = test_delivery_scene(false);
        let mut active = PendingLine::new(json!({"id":1,"op":"render","out":"still.png"}).to_string(), Some(&scene));
        let mut incoming = ReadAhead::default();
        let dir = tempfile::tempdir()?;
        let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
        // The worker has sent its publication acknowledgement; the supervisor
        // drains a replacement from stdin before consuming that packet.
        let published = json!({"id":1,"ok":true,"revision":1,"result":{"frames":1}});
        let mut packet = published.clone();
        let replacement = json!({"id":2,"op":"render","out":{"reply":"rgba8"},"supersedes":1});
        incoming.admit(PendingLine::new(replacement.to_string(), Some(&scene)), &mut active, &stop);
        assert!(vork_render::shot::StopSignal::requested(&stop));
        active.complete(&mut packet)?;
        assert_eq!(packet, published);
        Ok(())
    }

    #[test]
    fn continuation_inherits_options_and_rejects_an_incompatible_range() -> Result<()> {
        use serde_json::json;
        let mut initial = json!({"op":"render","out":[{"reply":"rgba8","denoise":true}], "profile":"std/path",
            "at":0.5, "sample_budget":8, "set":{"samples":1,"seed":17,"resolution":[32,24]}});
        let first = Exposure::prepare(None, &json!(10), &mut initial)?.unwrap();
        assert_eq!(initial["set"]["samples"], 8);
        assert_eq!(first.window.denoise, Some(true));
        for change in [json!({"at":0.75}), json!({"set":{"samples":8}}), json!({"continue_from":3}),
            json!({"out":{"reply":"rgba8","denoise":1}}), json!({"set":{"samples":1,"seed":2}}), json!({"set":{"samples":1,"resolution":[48,24]}})] {
            let mut request = json!({"op":"render","out":{"reply":"rgba8"},"continue_from":10,"set":{"samples":7}});
            request.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
            assert!(Exposure::prepare(Some(&first), &json!(11), &mut request).is_err());
        }
        let mut next = json!({"op":"render","out":{"reply":"rgba8","denoise":false},"continue_from":10,"set":{"samples":7}});
        let last = Exposure::prepare(Some(&first), &json!(11), &mut next)?.unwrap();
        assert_eq!(last.window, vork_render::shot::SampleWindow { first:1, end:8, budget:8, denoise:Some(false) });
        assert_eq!(next["at"], 0.5);
        assert_eq!(next["set"], initial["set"]);
        Ok(())
    }

    #[test]
    fn progressive_replacement_only_supersedes_for_per_sample_exposures() -> Result<()> {
        use serde_json::json;
        let plain = test_delivery_scene(false);
        let motion_blur: vork_render::shot::DeliveryScene = serde_json::from_value(json!({
            "duration":1,"fps":2,"resolution":[64,48],"aovs":[],"light_groups":[],"is_path":false,
            "profile_name":"","has_catchers":false,"has_holdouts":false,
            "omitted_delivery":{"fps":false,"resolution":false},"canvas":false,
            "needs_camera_selection":false,"relative_stage":null,"motion_blur_shutter":0.5,
            "has_shutter_animation":false
        }))?;
        for (label, scene, profile, expected) in [
            ("std/path plain", &plain, Some("std/path"), true),
            ("std/previs plain", &plain, Some("std/previs"), false),
            ("std/final plain", &plain, Some("std/final"), false),
            ("default profile plain", &plain, None, false),
            ("std/previs with motion blur", &motion_blur, Some("std/previs"), false),
            ("std/final with motion blur", &motion_blur, Some("std/final"), true),
        ] {
            let mut request = json!({"id":2,"op":"render","out":{"reply":"rgba8"},"supersedes":1,"sample_budget":4,"set":{"samples":2}});
            if let Some(profile) = profile {
                request["profile"] = profile.into();
            }
            let dir = tempfile::tempdir()?;
            let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
            let mut active = PendingLine::new(json!({"id":1,"op":"render","out":{"reply":"rgba8"}}).to_string(), Some(scene));
            let mut incoming = ReadAhead::default();
            incoming.admit(PendingLine::new(request.to_string(), Some(scene)), &mut active, &stop);
            assert_eq!(vork_render::shot::StopSignal::requested(&stop), expected, "{label}: {request}");
        }
        Ok(())
    }

    #[test]
    fn explicit_null_optional_render_fields_match_omitted() -> Result<()> {
        use serde_json::json;

        // Non-progressive renders with explicit null for progressive and other optional fields.
        for request in [
            json!({"op":"render","profile":"std/previs","sample_budget":null,"out":{"reply":"rgba8"}}),
            json!({"op":"render","profile":"std/previs","continue_from":null,"out":{"reply":"rgba8"}}),
            json!({"op":"render","profile":"std/previs","sample_budget":null,"continue_from":null,
                "supersedes":null,"at":null,"frame_start":null,"frame_end":null,"exr_codec":null,
                "png_depth":null,"frame_budget":null,"view":null,"out":{"reply":"jpeg","quality":null}}),
        ] {
            for id in [json!("r1"), json!(null)] {
                let mut value = request.clone();
                assert!(Exposure::prepare(None, &id, &mut value)?.is_none(), "{request}");
                let Request::Render(parsed) = serde_json::from_value(value)? else { panic!("expected render") };
                let (shot, quality) = parsed.delivery()?;
                assert!(shot.reply_pixels.is_some());
                if request["out"]["reply"] == "jpeg" {
                    assert_eq!(quality, Some(vork_render::jpeg::DEFAULT_QUALITY));
                }
            }
        }

        // Initial progressive render with explicit continue_from: null and null optional fields.
        let mut initial = json!({
            "op":"render","profile":"std/path","at":0.5,"sample_budget":4,"continue_from":null,
            "supersedes":null,"frame_start":null,"frame_end":null,"exr_codec":null,"png_depth":null,
            "frame_budget":null,"view":null,"set":{"samples":2},"out":{"reply":"rgba8","denoise":null}
        });
        let first = Exposure::prepare(None, &json!("r_prog_cf_null"), &mut initial)?.expect("initial exposure");
        assert_eq!(first.window, vork_render::shot::SampleWindow { first:0, end:2, budget:4, denoise:None });
        let Request::Render(parsed) = serde_json::from_value(initial)? else { panic!("expected render") };
        parsed.delivery()?;

        // Continuation with explicit sample_budget: null and null optional fields inherits initial options.
        let mut cont = json!({
            "op":"render","profile":null,"at":null,"sample_budget":null,"continue_from":"r_prog_cf_null",
            "supersedes":null,"frame_start":null,"frame_end":null,"exr_codec":null,"png_depth":null,
            "frame_budget":null,"view":null,"set":{"samples":2},"out":{"reply":"jpeg","quality":null,"denoise":null}
        });
        let second = Exposure::prepare(Some(&first), &json!("r_prog_cont"), &mut cont)?.expect("continuation");
        assert_eq!(second.window, vork_render::shot::SampleWindow { first:2, end:4, budget:4, denoise:None });
        assert_eq!(cont["profile"], "std/path");
        assert_eq!(cont["at"], 0.5);
        let Request::Render(parsed) = serde_json::from_value(cont)? else { panic!("expected render") };
        let (_, quality) = parsed.delivery()?;
        assert_eq!(quality, Some(vork_render::jpeg::DEFAULT_QUALITY));

        // Non-null conflicting fields and null on non-optional fields stay refused.
        let mut both = json!({"op":"render","sample_budget":4,"continue_from":"r_prog_cf_null","set":{"samples":2},"out":{"reply":"rgba8"}});
        assert!(Exposure::prepare(Some(&first), &json!("r_bad"), &mut both).is_err());

        let mut null_bool = json!({"op":"render","sample_budget":null,"provisional":null,"out":{"reply":"rgba8"}});
        assert!(Exposure::prepare(None, &json!("r_bad_bool"), &mut null_bool)?.is_none());
        assert!(serde_json::from_value::<Request>(null_bool).is_err());

        let mut cont_null_bool = json!({"op":"render","continue_from":"r_prog_cf_null","provisional":null,"set":{"samples":2},"out":{"reply":"rgba8"}});
        assert!(Exposure::prepare(Some(&first), &json!("r_bad_cont_bool"), &mut cont_null_bool).is_err());

        // Eager replacement accepts explicit nulls on optional progressive fields.
        let scene = test_delivery_scene(false);
        assert_eq!(
            PendingLine::new(r#"{"id":2,"op":"render","supersedes":1,"profile":"std/previs","sample_budget":null,"continue_from":null,"out":{"reply":"rgba8"}}"#.into(), Some(&scene)).supersedes,
            Some(json!(1))
        );
        assert_eq!(
            PendingLine::new(r#"{"id":2,"op":"render","supersedes":1,"profile":"std/path","sample_budget":4,"continue_from":null,"set":{"samples":2},"out":{"reply":"rgba8"}}"#.into(), Some(&scene)).supersedes,
            Some(json!(1))
        );
        assert_eq!(
            PendingLine::new(r#"{"id":2,"op":"render","supersedes":1,"profile":"std/previs","sample_budget":4,"continue_from":null,"set":{"samples":2},"out":{"reply":"rgba8"}}"#.into(), Some(&scene)).supersedes,
            None
        );
        Ok(())
    }

    #[test]
    fn ordinary_request_has_no_sample_counter_after_observed_open() -> Result<()> {
        if std::env::var_os("VORK_TEST_SESSION_PROGRESS").is_some() {
            return serve(|_, _| {
                // Inspect the same counter the renderer checks at GPU submission.
                assert!(vork_slang::progress::sample_counter().is_none());
                Ok((serde_json::Value::Null, Reuse::Reused))
            });
        }
        let mut child = Command::new(std::env::current_exe()?)
            .args(["--exact", "session::loss_tests::ordinary_request_has_no_sample_counter_after_observed_open",
                "--nocapture", "--format=terse"])
            .env("VORK_TEST_SESSION_PROGRESS", "1")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        child.stdin.take().unwrap().write_all(br#"{"id":1,"op":"open","document":{"version":2,"nodes":[]},"progress":true}
{"id":2,"op":"render","out":"frame.png"}
"#)?;
        let output = child.wait_with_output()?;
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
        let replies: Vec<serde_json::Value> = output.stdout.split(|&b| b == b'\n')
            .filter_map(|line| serde_json::from_slice(line).ok()).collect();
        assert!(replies.iter().any(|r| r["id"] == 1 && r["event"] == "progress"), "{replies:?}");
        for id in [1, 2] {
            assert!(replies.iter().any(|r| r["id"] == id && r["ok"] == true), "{replies:?}");
        }
        Ok(())
    }

    #[test]
    fn loss_child() {
        let Ok(mode) = std::env::var("VORK_TEST_SESSION_LOSS") else { return };
        let mut calls = 0;
        serve(|worker, _| {
            calls += 1;
            assert_eq!(calls, 1, "render dispatched again after loss");
            // Simulate a callback outliving the request-local renderer. The early
            // return itself has no typed marker: dispatch must consult its owner.
            if mode == "idle" {
                let loss = worker.gpu_loss().clone();
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(500));
                    loss.record("injected idle timeout".into());
                });
                return Ok((serde_json::Value::Null, Reuse::Reused));
            }
            worker.gpu_loss().record("injected command buffer timeout".into());
            Err(anyhow::anyhow!("encoder returned before the frame check"))
        }).unwrap();
        panic!("session returned from terminal exit");
    }

    // Terse output keeps the libtest name prefix off the reply stream when CI uses one test thread.
    #[test]
    fn loss_replies_to_queued_requests_and_exits_with_stdin_open() -> Result<()> {
        let mut child = Command::new(std::env::current_exe()?)
            .args(["--exact", "session::loss_tests::loss_child", "--nocapture", "--format=terse"])
            .env("VORK_TEST_SESSION_LOSS", "1")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let mut writer = child.stdin.take().unwrap();
        writer.write_all(b"{\"id\":1,\"op\":\"render\",\"out\":\"1.png\"}\n{\"id\":2,\"op\":\"render\",\"out\":\"2.png\"}\n{\"id\":3,\"op\":\"close\"}\n{\"id\":")?;
        let output = wait_for_exit(child)?;
        let replies: Vec<serde_json::Value> = output.stdout.split(|&b| b == b'\n')
            .filter_map(|line| serde_json::from_slice(line).ok()).collect();
        assert_eq!(replies.len(), 3, "{replies:?}");
        for (index, reply) in replies.iter().enumerate() {
            assert_eq!(reply["id"], index + 1);
            assert_eq!(reply["ok"], false);
            assert_eq!(reply["kind"], "device");
            let message = reply["error"].as_str().unwrap();
            assert!(message.contains("the GPU stopped responding; this vork process cannot use it again"));
            assert!(message.contains("Mac GPU unresponsive"));
            assert_eq!(message.contains("injected command buffer timeout"), index == 0);
        }
        Ok(())
    }

    fn wait_for_exit(mut child: std::process::Child) -> Result<std::process::Output> {
        let deadline = Instant::now() + Duration::from_secs(15);
        while child.try_wait()?.is_none() {
            if Instant::now() >= deadline {
                child.kill()?;
                child.wait()?;
                anyhow::bail!("session waited for more input after loss");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let output = child.wait_with_output()?;
        assert_eq!(output.status.code(), Some(4));
        Ok(output)
    }

    #[test]
    fn a_late_report_ends_an_idle_worker_with_stdin_open() -> Result<()> {
        let journal = crate::supervise::Journal::new()?;
        let mut child = journal.command()?
            .args(["--exact", "session::loss_tests::loss_child", "--nocapture", "--format=terse"])
            .env("VORK_TEST_SESSION_LOSS", "idle")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let mut writer = child.stdin.take().unwrap();
        writer.write_all(b"{\"id\":1,\"op\":\"render\",\"out\":\"1.png\"}\n")?;
        let output = wait_for_exit(child)?;
        assert!(output.stdout.split(|&b| b == b'\n').any(|line|
            serde_json::from_slice::<serde_json::Value>(line).is_ok_and(|reply| reply["id"] == 1 && reply["ok"] == true)));
        assert!(journal.path().join("session-gpu-lost").is_file());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn worker_loss_during_binary_delivery_recovers_for_reopen() -> Result<()> {
        use std::io::Seek;

        let expected_pixels: [u8; 16] = [
            0x01, 0x02, 0x03, 0x04, 0x10, 0x20, 0x30, 0x40,
            0x7f, 0x80, 0xfe, 0xff, 0x00, 0x55, 0xaa, 0xc3,
        ];
        let octal_pixels: String = expected_pixels.iter().map(|b| format!("\\{b:03o}")).collect();

        for (case, header_result, failure_body, expected_detail) in [
            (
                "partial payload exit",
                r#"{"pixels":{"format":"rgba8","width":16,"height":16,"bytes":1024}}"#,
                r#"dd if=/dev/zero bs=1 count=200 2>/dev/null; exit 1"#,
                "exited before finishing binary reply",
            ),
            (
                "header only exit",
                r#"{"pixels":{"format":"rgba8","width":16,"height":16,"bytes":1024}}"#,
                r#"exit 1"#,
                "exited before finishing binary reply",
            ),
            (
                "partial object_index after full pixels",
                r#"{"pixels":{"format":"rgba8","width":8,"height":8,"bytes":256},"object_index":{"format":"u16","width":8,"height":8,"bytes":128}}"#,
                r#"dd if=/dev/zero bs=1 count=300 2>/dev/null; exit 1"#,
                "exited before finishing binary reply",
            ),
            (
                "partial payload signal",
                r#"{"pixels":{"format":"rgba8","width":16,"height":16,"bytes":1024}}"#,
                r#"ulimit -c 0; dd if=/dev/zero bs=1 count=200 2>/dev/null; kill -SEGV $$"#,
                "SIGSEGV",
            ),
        ] {
            let mut input_file = tempfile::tempfile()?;
            writeln!(input_file, r#"{{"id":1,"op":"open","document":{{"version":2,"nodes":[]}}}}"#)?;
            writeln!(input_file, r#"{{"id":2,"op":"render","out":{{"reply":"rgba8"}}}}"#)?;
            writeln!(input_file, r#"{{"id":3,"op":"open","document":{{"version":2,"nodes":[]}}}}"#)?;
            writeln!(input_file, r#"{{"id":4,"op":"render","out":{{"reply":"rgba8"}}}}"#)?;
            writeln!(input_file, r#"{{"id":5,"op":"close"}}"#)?;
            input_file.rewind()?;
            let stdin = BufReader::new(input_file);

            let worker1_script = format!(
                r#"read line; printf '{{"id":1,"ok":true,"revision":1,"changed":true,"installs":0}}\n'; read line; printf '{{"id":2,"ok":true,"revision":1,"result":{header_result}}}\n'; {failure_body}"#
            );
            let worker2_script = format!(
                r#"read line; printf '{{"id":3,"ok":true,"revision":1,"changed":true,"installs":0}}\n'; read line; printf '{{"id":4,"ok":true,"revision":1,"result":{{"pixels":{{"format":"rgba8","width":2,"height":2,"bytes":16}}}}}}\n'; printf '{octal_pixels}'; read line; printf '{{"id":5,"ok":true}}\n'"#
            );

            let mut spawns = 0usize;
            let mut out = Vec::new();
            let result = {
                let mut buffered = std::io::BufWriter::with_capacity(256 * 1024, &mut out);
                let res = supervised_with(stdin, &mut buffered, || {
                    spawns += 1;
                    let journal = crate::supervise::Journal::new()?;
                    let mut cmd = Command::new("sh");
                    cmd.args(["-c", if spawns == 1 { &worker1_script } else { &worker2_script }]);
                    crate::supervise::SessionWorker::spawn_command(journal, cmd)
                });
                let _ = buffered.flush();
                res
            };
            assert!(
                result.is_ok(),
                "{case}: supervisor exited instead of recovering: {:?}; stdout={:?}",
                result,
                String::from_utf8_lossy(&out)
            );
            assert_eq!(spawns, 2, "{case}: expected replacement worker after loss");

            let mut cursor = std::io::Cursor::new(out);
            let read_json = |cursor: &mut std::io::Cursor<Vec<u8>>| -> Result<serde_json::Value> {
                let mut line = String::new();
                let n = cursor.read_line(&mut line)?;
                anyhow::ensure!(n > 0, "unexpected EOF reading JSON reply");
                Ok(serde_json::from_str(&line)?)
            };

            let r1 = read_json(&mut cursor)?;
            assert_eq!((&r1["id"], &r1["ok"], &r1["revision"]), (&serde_json::json!(1), &serde_json::json!(true), &serde_json::json!(1)), "{case}: {r1}");

            let r2 = read_json(&mut cursor)?;
            assert_eq!(
                (&r2["id"], &r2["ok"], &r2["kind"], &r2["code"]),
                (&serde_json::json!(2), &serde_json::json!(false), &serde_json::json!("device"), &serde_json::json!("worker_lost")),
                "{case}: {r2}"
            );
            let err_msg = r2["error"].as_str().unwrap_or("");
            assert!(err_msg.contains("Open the scene again to start a new revision."), "{case}: {r2}");
            assert!(err_msg.contains(expected_detail), "{case}: {r2}");

            let r3 = read_json(&mut cursor)?;
            assert_eq!((&r3["id"], &r3["ok"], &r3["revision"]), (&serde_json::json!(3), &serde_json::json!(true), &serde_json::json!(2)), "{case}: {r3}");

            let r4 = read_json(&mut cursor)?;
            assert_eq!((&r4["id"], &r4["ok"], &r4["result"]["pixels"]["bytes"]), (&serde_json::json!(4), &serde_json::json!(true), &serde_json::json!(16)), "{case}: {r4}");
            let mut pixels = [0u8; 16];
            cursor.read_exact(&mut pixels)?;
            assert_eq!(pixels, expected_pixels, "{case}: binary payload mismatch after recovery");

            let r5 = read_json(&mut cursor)?;
            assert_eq!((&r5["id"], &r5["ok"]), (&serde_json::json!(5), &serde_json::json!(true)), "{case}: {r5}");
            assert_eq!(cursor.position() as usize, cursor.get_ref().len(), "{case}: unexpected trailing bytes");
        }
        Ok(())
    }

    #[test]
    fn jpeg_delivery_progressive_denoise_and_supersedes_validation() -> Result<()> {
        use serde_json::json;
        let parse = |out: serde_json::Value| -> Result<(Shot, Option<u8>)> {
            serde_json::from_value::<RenderRequest>(json!({"out": out}))?.delivery()
        };
        let (shot, q) = parse(json!({"reply":"jpeg"}))?;
        assert!(shot.reply_pixels.is_some() && q == Some(vork_render::jpeg::DEFAULT_QUALITY));
        let (shot, q) = parse(json!([{"reply":"jpeg","quality":92},{"reply":"object_index"}]))?;
        assert!(shot.reply_pixels.is_some() && shot.reply_ids.is_some() && q == Some(92));
        for bad in [
            json!({"reply":"jpeg","quality":0}),
            json!({"reply":"jpeg","quality":101}),
            json!({"reply":"jpeg","quality":"85"}),
            json!({"reply":"jpeg","extra":true}),
            json!([{"reply":"rgba8"},{"reply":"jpeg"}]),
            json!([{"reply":"jpeg"},"still.jpg"]),
        ] {
            assert!(parse(bad).is_err());
        }
        let mut first = json!({"op":"render","profile":"std/path","sample_budget":16,"set":{"samples":4},
            "out":{"reply":"jpeg","quality":70,"denoise":false}});
        let exposure = Exposure::prepare(None, &json!(1), &mut first)?.expect("initial exposure");
        assert_eq!(exposure.window.denoise, Some(false));
        let mut cont = json!({"op":"render","continue_from":1,"set":{"samples":4},
            "out":{"reply":"jpeg","quality":95,"denoise":true}});
        let next = Exposure::prepare(Some(&exposure), &json!(2), &mut cont)?.expect("continuation");
        assert_eq!((next.window.first, next.window.end, next.window.denoise), (4, 8, Some(true)));
        let scene = test_delivery_scene(false);
        assert!(PendingLine::new(r#"{"id":2,"op":"render","supersedes":1,"out":{"reply":"jpeg","quality":85}}"#.into(), Some(&scene)).supersedes.is_some());
        assert!(PendingLine::new(r#"{"id":2,"op":"render","supersedes":1,"out":"still.jpg"}"#.into(), Some(&scene)).supersedes.is_some());
        assert!(PendingLine::new(r#"{"id":2,"op":"render","supersedes":1,"out":{"reply":"jpeg","quality":0}}"#.into(), Some(&scene)).supersedes.is_none());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn refusal_reads_both_prefetched_and_kernel_queued_bytes() -> Result<()> {
        use std::os::{fd::OwnedFd, unix::net::UnixStream};
        let (reader, mut writer) = UnixStream::pair()?;
        writer.write_all(b"{\"id\":4}\n{\"id\":5}\n")?;
        let mut input = BufReader::with_capacity(3, std::fs::File::from(OwnedFd::from(reader)));
        assert_eq!(input.fill_buf()?.len(), 3);
        let mut ids = Vec::new();
        deliver_loss(&mut input, |reply| { ids.push(reply["id"].clone()); Ok(()) }, None, "injected loss")?;
        assert_eq!(ids, [4, 5]);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn worker_loss_reports_worker_lost_code_for_exit_and_io_failures() -> Result<()> {
        use std::io::Seek;
        use std::process::Command;
        for (case, worker1_script, expected_kind) in [
            (
                "worker exited before replying",
                r#"read line; exit 1"#,
                "device",
            ),
            (
                "worker emitted invalid UTF-8 on reply pipe",
                r#"read line; printf '\377\n'"#,
                "io",
            ),
        ] {
            let mut input_file = tempfile::tempfile()?;
            writeln!(input_file, r#"{{"id":1,"op":"open","document":{{"version":2,"nodes":[]}}}}"#)?;
            writeln!(input_file, r#"{{"id":2,"op":"close"}}"#)?;
            input_file.rewind()?;
            let stdin = BufReader::new(input_file);
            let mut spawns = 0usize;
            let mut out = Vec::new();
            {
                let mut buffered = std::io::BufWriter::with_capacity(64 * 1024, &mut out);
                supervised_with(stdin, &mut buffered, || {
                    spawns += 1;
                    let journal = crate::supervise::Journal::new()?;
                    let mut cmd = Command::new("sh");
                    cmd.args(["-c", if spawns == 1 {
                        worker1_script
                    } else {
                        r#"read line; printf '{"id":2,"ok":true}\n'"#
                    }]);
                    crate::supervise::SessionWorker::spawn_command(journal, cmd)
                })?;
                buffered.flush()?;
            }
            assert_eq!(spawns, 2, "{case}");
            let replies: Vec<serde_json::Value> = String::from_utf8(out)?
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert_eq!(replies.len(), 2, "{case}: {replies:?}");
            assert_eq!(replies[0]["ok"], false, "{case}: {replies:?}");
            assert_eq!(replies[0]["kind"], expected_kind, "{case}: {replies:?}");
            assert_eq!(replies[0]["code"], "worker_lost", "{case}: {replies:?}");
            assert!(
                replies[0]["error"].as_str().unwrap_or("").ends_with("Open the scene again to start a new revision."),
                "{case}: {:?}",
                replies[0]
            );
            assert_eq!(replies[1]["ok"], true, "{case}: {replies:?}");
        }
        Ok(())
    }
}
