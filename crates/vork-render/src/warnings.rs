//! Visible losses are render results, not debug logging. A shot owns its collector;
//! installation workers explicitly inherit it, so concurrent shots stay isolated.
use std::io::Write as _;
use std::{cell::RefCell, collections::HashSet, hash::{Hash, Hasher}, path::{Path, PathBuf}, sync::{Arc, Mutex, Weak, atomic::{AtomicU64, Ordering}}};
use serde::Serialize;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct RenderWarning {
    pub code: &'static str,
    /// Authored object, program, binding or value; runtime losses name the output frame and counters.
    pub requested: serde_json::Value,
    /// Omitted/substituted behaviour.
    pub dropped: String,
}

/// Capture the render warnings belonging to one developer-worker request.
#[cfg(feature = "test-support")]
pub fn capture_render_warnings<T>(render: impl FnOnce() -> T) -> (T, Vec<RenderWarning>) {
    let collector = Collector::default();
    let _scope = collector.enter();
    (render(), collector.snapshot())
}
#[derive(Clone, Debug, PartialEq)]
enum Notice {
    Warning(Arc<RenderWarning>),
    FirstWarning(Arc<RenderWarning>),
    WarningOnce(Arc<RenderWarning>),
    Diagnostic(String),
    Refreshable(WarningSource, Vec<Arc<RenderWarning>>),
}

/// A producer whose payload can be recomputed when a kept world changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WarningSource {
    LightVisibility,
    SealedLights,
    EmissiveBounce,
    OpenPbr(String),
}

impl Notice {
    fn warnings(&self) -> &[Arc<RenderWarning>] {
        match self {
            Self::Warning(warning) | Self::FirstWarning(warning) | Self::WarningOnce(warning) => std::slice::from_ref(warning),
            Self::Diagnostic(_) => &[],
            Self::Refreshable(_, warnings) => warnings,
        }
    }
}

/// Ordered notices from one piece of work, kept with the value it produced.
#[derive(Clone, Default)]
pub(crate) struct Notices(Vec<Notice>);

#[derive(Clone, Debug, Serialize)]
pub(crate) struct SimulationGrowth {
    count: String,
    tick: u32,
    required: u32,
    previous: u32,
    capacity: u32,
}

impl std::fmt::Display for SimulationGrowth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f, "{} grew from {} to {} rows ({} required at tick {})",
            self.count, self.previous, self.capacity, self.required, self.tick,
        )
    }
}

#[derive(Default)]
struct Recorded {
    notices: Mutex<RecordedNotices>,
    emissions: AtomicU64,
    simulation_growth: Mutex<Option<SimulationGrowth>>,
}

/// Index only retained warnings. Refreshable producers keep their ordered
/// positions and may carry warnings already present in these sets.
#[derive(Default)]
struct RecordedNotices {
    ordered: Vec<Notice>,
    full: HashSet<Arc<RenderWarning>>,
    requests: HashSet<WarningRequest>,
    codes: HashSet<&'static str>,
}

#[derive(Eq)]
struct WarningRequest(Arc<RenderWarning>);

impl PartialEq for WarningRequest {
    fn eq(&self, other: &Self) -> bool {
        self.0.code == other.0.code && self.0.requested == other.0.requested
    }
}

impl Hash for WarningRequest {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.code.hash(state);
        self.0.requested.hash(state);
    }
}

#[derive(Clone, Default)]
pub(crate) struct Collector {
    recorded: Arc<Recorded>,
    quiet: bool,
    defer_receipt_lines: bool,
    parent: Option<Arc<Collector>>,
    sources: Option<crate::asset_revision::SourceFiles>,
}

thread_local! { static CURRENT: RefCell<Option<Collector>> = const { RefCell::new(None) }; }
pub(crate) struct Guard(Option<Collector>);
impl Drop for Guard {
    fn drop(&mut self) { CURRENT.with(|c| *c.borrow_mut() = self.0.take()); }
}
impl Collector {
    /// CPU read-back and candidate checks collect notices without printing them.
    pub(crate) fn quiet() -> Self { Self { quiet: true, ..Default::default() } }
    /// The caller presents receipt-line warnings from the returned report.
    pub(crate) fn for_receipt() -> Self { Self { defer_receipt_lines: true, ..Default::default() } }
    pub(crate) fn with_sources(&self, sources: &crate::asset_revision::SourceFiles) -> Self {
        Self { sources: Some(sources.clone()), ..self.clone() }
    }
    pub(crate) fn enter(&self) -> Guard {
        Guard(CURRENT.with(|c| c.replace(Some(self.clone()))))
    }
    pub(crate) fn current() -> Option<Self> { CURRENT.with(|c| c.borrow().clone()) }
    pub(crate) fn snapshot(&self) -> Vec<RenderWarning> {
        let recorded = self.recorded.notices.lock().unwrap();
        let mut seen = HashSet::new();
        recorded.ordered.iter().flat_map(Notice::warnings)
            .map(Arc::as_ref)
            .filter(|&warning| seen.insert(warning))
            .cloned()
            .collect()
    }

    pub(crate) fn record_simulation_growth(
        &self, count: &str, tick: u32, required: u32, previous: u32, capacity: u32,
    ) {
        if let Some(parent) = &self.parent {
            parent.record_simulation_growth(count, tick, required, previous, capacity);
        }
        let mut largest = self.recorded.simulation_growth.lock().unwrap();
        if largest.as_ref().is_none_or(|entry| capacity - previous > entry.capacity - entry.previous) {
            *largest = Some(SimulationGrowth { count: count.into(), tick, required, previous, capacity });
        }
    }

    pub(crate) fn simulation_growth(&self) -> Option<SimulationGrowth> {
        self.recorded.simulation_growth.lock().unwrap().clone()
    }

    fn record(&self, notice: Notice) {
        if matches!(notice, Notice::Diagnostic(_)) || !notice.warnings().is_empty() {
            self.recorded.emissions.fetch_add(1, Ordering::Relaxed);
        }
        // Keep duplicate emissions flowing to the request for warning tracking.
        // Structured warnings are reported once, at their first occurrence.
        let mut notices = self.recorded.notices.lock().unwrap();
        let duplicate = match &notice {
            Notice::WarningOnce(warning) if notices.codes.contains(warning.code) => return,
            Notice::Warning(warning) => notices.full.contains(warning),
            Notice::FirstWarning(warning) => notices.requests.contains(&WarningRequest(warning.clone())),
            _ => false,
        };
        if let Some(parent) = &self.parent {
            parent.record(notice.clone());
        }
        if duplicate {
            return;
        }

        let print = self.parent.is_none() && !self.quiet;
        if print && let Notice::Diagnostic(message) = &notice {
            let _ = writeln!(std::io::stderr(), "{message}");
        }
        for warning in notice.warnings() {
            let first_full = notices.full.insert(warning.clone());
            if first_full {
                notices.codes.insert(warning.code);
                notices.requests.insert(WarningRequest(warning.clone()));
                if print && !(self.defer_receipt_lines && warning_receipt_line(warning.code)) {
                    print_warning(warning);
                }
            }
        }
        // Retain producer positions even when they currently emit nothing.
        notices.ordered.push(notice);
    }
}

impl Notices {
    /// Observe exactly the producer being memoized. Also deliver its notices to
    /// the enclosing request, including those emitted before a refusal.
    pub(crate) fn capture<T>(work: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<(T, Self)> {
        let parent = Collector::current();
        let collector = Collector {
            sources: parent.as_ref().and_then(|collector| collector.sources.clone()),
            parent: parent.map(Arc::new),
            ..Default::default()
        };
        let (result, notices) = Self::record_with(collector, work);
        result.map(|value| (value, notices))
    }

    /// A parallel producer hands notices back with its result. The caller
    /// replays them in input order when it joins the work.
    pub(crate) fn defer<T>(work: impl FnOnce() -> T) -> (T, Self) {
        let collector = Collector {
            quiet: true,
            sources: Collector::current().and_then(|collector| collector.sources),
            ..Default::default()
        };
        Self::record_with(collector, work)
    }

    fn record_with<T>(collector: Collector, work: impl FnOnce() -> T) -> (T, Self) {
        let _scope = collector.enter();
        let value = work();
        let notices = std::mem::take(&mut *collector.recorded.notices.lock().unwrap());
        (value, Self(notices.ordered))
    }

    pub(crate) fn replay(&self) {
        for notice in &self.0 { emit(notice.clone()); }
    }

    pub(crate) fn replace_warnings(&mut self, source: &WarningSource, warnings: impl FnOnce() -> Vec<RenderWarning>) {
        let mut matches = self.0.iter_mut().filter_map(|notice| match notice {
            Notice::Refreshable(key, current) if key == source => Some(current),
            _ => None,
        }).peekable();
        if matches.peek().is_some() {
            let warnings: Vec<_> = warnings().into_iter().map(Arc::new).collect();
            for current in matches { current.clone_from(&warnings); }
        }
    }

    pub(crate) fn rebind_warnings(&mut self, previous: &WarningSource, replacement: WarningSource,
        warnings: impl FnOnce() -> Vec<RenderWarning>) {
        for notice in &mut self.0 {
            if let Notice::Refreshable(key, _) = notice && key == previous {
                *key = replacement.clone();
            }
        }
        self.replace_warnings(&replacement, warnings);
    }

    pub(crate) fn contains_code(&self, code: &str) -> bool {
        self.0.iter().flat_map(Notice::warnings).any(|warning| warning.code == code)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.iter().all(|notice| !matches!(notice, Notice::Diagnostic(_)) && notice.warnings().is_empty())
    }
}

/// Detect a notice from a cached frame evaluation, even if the request has
/// already reported the same warning. The token does not retain the request.
pub(crate) struct Checkpoint(Weak<Recorded>, u64);

impl Checkpoint {
    pub(crate) fn current() -> Option<Self> {
        let collector = Collector::current()?;
        Some(Self(Arc::downgrade(&collector.recorded), collector.recorded.emissions.load(Ordering::Relaxed)))
    }

    pub(crate) fn emitted(&self) -> bool {
        self.0.upgrade().is_some_and(|recorded| recorded.emissions.load(Ordering::Relaxed) != self.1)
    }

    pub(crate) fn same_request(&self, other: &Self) -> bool { self.0.ptr_eq(&other.0) }
}

/// Keep a private asset snapshot's filename out of authored diagnostics.
pub(crate) fn source_name(path: &Path) -> PathBuf {
    CURRENT.with(|current| {
        current.borrow().as_ref().and_then(|collector| collector.sources.as_ref())
            .map_or_else(|| path.to_owned(), |sources| sources.authored_name(path))
    })
}

/// Plain diagnostics go to stderr verbatim and retain their position among
/// other notices. They are not structured render warnings.
pub(crate) fn diagnostic(message: &str) {
    emit(Notice::Diagnostic(message.to_owned()));
}

pub(crate) fn dropped(code: &'static str, requested: serde_json::Value, dropped: String) {
    emit(Notice::Warning(Arc::new(RenderWarning { code, requested, dropped })));
}
pub(crate) fn dropped_once(code: &'static str, requested: serde_json::Value, dropped: String) {
    emit(Notice::WarningOnce(Arc::new(RenderWarning { code, requested, dropped })));
}
pub(crate) fn approximated(code: &'static str, requested: serde_json::Value, approximation: String) {
    dropped(code, requested, approximation);
}

/// Keep the first observation of a warning identity, including its sample time.
pub(crate) fn first_approximation(code: &'static str, requested: serde_json::Value, dropped: String) {
    emit(Notice::FirstWarning(Arc::new(RenderWarning { code, requested, dropped })));
}

pub(crate) fn refreshable(source: WarningSource, warnings: Vec<RenderWarning>) {
    emit(Notice::Refreshable(source, warnings.into_iter().map(Arc::new).collect()));
}

fn emit(notice: Notice) {
    if let Some(collector) = Collector::current() { collector.record(notice); }
    else {
        match &notice {
            Notice::Diagnostic(message) => { let _ = writeln!(std::io::stderr(), "{message}"); },
            _ => notice.warnings().iter().for_each(|warning| print_warning(warning)),
        }
    }
}

enum Presentation {
    ReceiptLine,
    DetailAndSummary,
    LineAndSummary,
    LineOnly,
}

fn presentation(code: &str) -> Presentation {
    match code {
        "photon_caustics_unavailable" => Presentation::ReceiptLine,
        "nonfinite_samples"
        | "authored_normal_nonfinite"
        | "camera_inside_mesh"
        | "light_encloses_scene"
        | "light_sealed_in_mesh"
        | "raster_emissive_bounces"
        | "raster_light_through_shade"
        // Remove when caustics go default-on. Known limits:
        // - A 3D sequence may miss a receiver first seen after its initial camera pose.
        // - Off-screen placements can exhaust the enclosure budget before a visible receiver.
        // - Very closely spaced parallel panes can be classified as coplanar.
        | "object_sealed_in_glass"
        | "near_black_frame"
        | "font_collection_face_unavailable"
        | "rig_weight_in_gated_layer"
        | "motion_blur_unavailable"
        | "smoke_fire_at_open_floor"
        | "motion_blur_copies"
        | "previs_motion_blur"
        | "clay_custom_materials"
        | "open_solid_transmission"
        | "output_leftovers" => Presentation::LineOnly,
        "raster_approximation"
        | "openpbr_approximation"
        | "medium_majorant_loose"
        | "incomplete_picture_coverage"
        | "sparse_volume_binding" => Presentation::LineAndSummary,
        _ => Presentation::DetailAndSummary,
    }
}

pub fn warning_in_summary(code: &str) -> bool {
    !matches!(presentation(code), Presentation::LineOnly | Presentation::ReceiptLine)
}

pub fn warning_receipt_line(code: &str) -> bool {
    matches!(presentation(code), Presentation::ReceiptLine)
}

fn print_warning(warning: &RenderWarning) {
    if !matches!(presentation(warning.code), Presentation::DetailAndSummary) {
        let _ = writeln!(std::io::stderr(), "WARNING: {}", warning.dropped);
    } else {
        // No ANSI or TTY detection: the same conspicuous record survives logs.
        let _ = writeln!(std::io::stderr(), "\nWARNING: REQUESTED EFFECT DROPPED [{}]\n  requested: {}\n  dropped: {}\n",
            warning.code, warning.requested, warning.dropped
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_collector_prints_photon_unavailable_once() -> anyhow::Result<()> {
        const CHILD: &str = "VORK_TEST_PHOTON_WARNING_CHILD";
        const MESSAGE: &str = "Photon caustics are unavailable in this test.";
        if let Ok(mode) = std::env::var(CHILD) {
            let collector = if mode == "receipt" { Collector::for_receipt() } else { Collector::default() };
            let _scope = collector.enter();
            for _ in 0..2 {
                dropped_once("photon_caustics_unavailable", serde_json::Value::Null, MESSAGE.into());
            }
            assert_eq!(collector.snapshot().len(), 1);
        } else {
            for (mode, count) in [("direct", 1), ("receipt", 0)] {
                let output = std::process::Command::new(std::env::current_exe()?)
                    .args(["--exact", "warnings::tests::direct_collector_prints_photon_unavailable_once", "--nocapture"])
                    .env(CHILD, mode).output()?;
                assert!(output.status.success(), "{output:?}");
                let stderr = String::from_utf8(output.stderr)?;
                assert_eq!(stderr.matches(&format!("WARNING: {MESSAGE}")).count(), count, "{mode}: {stderr}");
            }
        }
        Ok(())
    }

    #[test]
    fn warning_indexes_preserve_identity_order_and_refresh_replay() {
        let requested = serde_json::json!({"node": "first"});
        let refresh_warning = RenderWarning {
            code: "refresh", requested: requested.clone(), dropped: "old detail".into(),
        };
        let ((), mut notices) = Notices::defer(|| {
            dropped("ordinary", requested.clone(), "ordinary".into());
            first_approximation("ordinary", requested.clone(), "same request".into());
            dropped("ordinary", requested.clone(), "different detail".into());
            dropped("ordinary", requested.clone(), "ordinary".into());
            refreshable(WarningSource::SealedLights, vec![refresh_warning.clone(); 2]);
            dropped_once("refresh", serde_json::Value::Null, "same code".into());
            first_approximation("refresh", requested.clone(), "same refresh request".into());
            first_approximation("refresh", serde_json::json!({"node": "second"}), "different request".into());
        });
        assert_eq!(notices.0.len(), 4);
        notices.replace_warnings(&WarningSource::SealedLights, || {
            vec![RenderWarning { dropped: "new detail".into(), ..refresh_warning }; 2]
        });
        let collector = Collector::quiet();
        let _scope = collector.enter();
        notices.replay();
        notices.replay();
        let warnings = collector.snapshot();
        assert_eq!(warnings.iter().map(|warning| warning.dropped.as_str()).collect::<Vec<_>>(),
            ["ordinary", "different detail", "new detail", "different request"]);
    }

    #[test]
    fn simulation_growth_keeps_largest_increase_out_of_warnings() {
        let collector = Collector::quiet();
        let _scope = collector.enter();
        let checkpoint = Checkpoint::current().unwrap();
        assert!(collector.simulation_growth().is_none());
        collector.record_simulation_growth("pairs", 1, 230, 1, 230);
        collector.record_simulation_growth("pairs", 2, 234, 230, 460);
        collector.record_simulation_growth("clip", 3, 260, 256, 260);
        let receipt = serde_json::to_value(collector.simulation_growth().unwrap()).unwrap();
        assert_eq!(receipt, serde_json::json!({
            "count":"pairs","tick":2,"required":234,"previous":230,"capacity":460
        }));
        assert!(collector.snapshot().is_empty());
        assert!(!checkpoint.emitted());
        assert!(Collector::quiet().simulation_growth().is_none());
    }

    #[test]
    fn provisional_environment_selection_does_not_decide_admission() {
        let scene = vork_scene::v2::Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera"},{"type":"light","shape":"environment"},{"type":"light","shape":"environment"},{"type":"light","shape":"environment"}]}"#).unwrap();
        let collector = Collector::default();
        let _scope = collector.enter();
        let settings = crate::environment_node::Settings::from_scene(&scene).unwrap();
        assert_eq!(settings.source, Some(1));
        let warnings = collector.snapshot();
        assert!(warnings.is_empty());
    }

    #[test]
    fn capture_replays_order_and_detects_duplicate_frame_emissions() -> anyhow::Result<()> {
        let warn = |code| dropped(code, serde_json::Value::Null, code.into());
        let first = Collector::quiet();
        let _request = first.enter();
        warn("admission");
        let ((), installed) = Notices::capture(|| {
            warn("admission");
            let worker = Collector::current().unwrap();
            std::thread::spawn(move || {
                let _scope = worker.enter();
                dropped("install", serde_json::Value::Null, "install".into());
            }).join().unwrap();
            diagnostic("compiler");
            Ok(())
        })?;
        let frame = Checkpoint::current().unwrap();
        warn("install");
        assert!(frame.emitted());
        warn("frame");

        let second = Collector::quiet();
        let _request = second.enter();
        assert!(!frame.same_request(&Checkpoint::current().unwrap()));
        warn("admission");
        installed.replay();
        assert_eq!(second.recorded.notices.lock().unwrap().ordered, &first.recorded.notices.lock().unwrap().ordered[..3]);
        warn("frame");
        assert_eq!(first.snapshot(), second.snapshot());
        Ok(())
    }

    #[test]
    fn collectors_isolate_shots_and_inherit_workers_without_duplicate_records() {
        let first = Collector::default();
        let _scope = first.enter();
        dropped("test", serde_json::json!({"node":"a","stage":"lit"}), "lit stage; retaining surface".into());
        let worker = Collector::current().unwrap();
        std::thread::spawn(move || {
            let _scope = worker.enter();
            dropped("test", serde_json::json!({"node":"a","stage":"lit"}), "lit stage; retaining surface".into());
        }).join().unwrap();
        let second = Collector::default();
        { let _scope = second.enter(); dropped("other", serde_json::json!({"node":"b"}), "displacement".into()); }
        assert_eq!(first.snapshot().len(), 1);
        assert_eq!(second.snapshot().len(), 1);
        assert_eq!(first.snapshot()[0].requested["stage"], "lit");
        assert_eq!(serde_json::to_value(first.snapshot()).unwrap()[0]["code"], "test");
    }
}
