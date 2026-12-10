//! One process-wide admission budget for Slang children and native driver calls.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{Condvar, Mutex, OnceLock},
};

use crate::{
    filesystem::Observations,
    host_memory::{Monitor, child_peak_rss, child_rss},
};

use vork_limits::compiler::{
    DRIVER_CAMERA_WORKING_SET, DRIVER_CONTROL_WORKING_SET, DRIVER_DEFAULT_WORKING_SET,
    DRIVER_PATH_BYTES_PER_CODE_BYTE, DRIVER_PATH_MAX_WORKING_SET, DRIVER_RASTER_BYTES_PER_CODE_BYTE,
    DRIVER_SECONDARY_WORKING_SET, IDLE_COMPILER_RSS_LIMIT, MAX_BACKGROUND_PATH_WORKERS,
    MEMORY_POLL_INTERVAL, MIB, OPTIMIZER_WORKING_SET, SLANG_DEFAULT_WORKING_SET,
    SLANG_REFRACTIVE_WORKING_SET, SLANG_SECONDARY_WORKING_SET, host_memory_reserve,
};
#[cfg(all(target_os = "linux", target_env = "gnu"))]
use vork_limits::compiler::{
    DRIVER_TRIM_AVAILABLE_THRESHOLD, DRIVER_TRIM_FREE_THRESHOLD, DRIVER_TRIM_MIN_DURATION,
};

struct Admission {
    monitor: Option<Monitor>,
    #[cfg(test)]
    test_available: Option<std::sync::Arc<dyn Fn() -> Option<u64> + Send + Sync>>,
    state: Mutex<State>,
    changed: Condvar,
    watchdog: OnceLock<()>,
}

impl Admission {
    fn sample_available(&self) -> Option<u64> {
        #[cfg(test)]
        if let Some(provider) = &self.test_available {
            return provider();
        }
        self.monitor
            .as_ref()
            .and_then(Monitor::sample)
            .map(|s| s.available)
    }

    #[cfg(test)]
    fn for_test(available: impl Fn() -> Option<u64> + Send + Sync + 'static) -> &'static Self {
        Box::leak(Box::new(Self {
            monitor: None,
            test_available: Some(std::sync::Arc::new(available)),
            state: Mutex::default(),
            changed: Condvar::new(),
            watchdog: OnceLock::new(),
        }))
    }
}

/// Compiler target for native shader module and pipeline compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DriverTarget {
    Spirv,
    Metal,
}

impl DriverTarget {
    pub const fn from_metal(metal: bool) -> Self {
        if metal { Self::Metal } else { Self::Spirv }
    }
}

/// Stage family of a native driver compile (library or pipeline).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DriverStage {
    /// Ordinary compute/render passes, depth/visibility/coverage/fibre geometry, utilities.
    Standard,
    /// Material-evaluating control fragment passes.
    Control,
    /// Camera decoupled evaluation, composition, occupancy, indirect, and per-material raster eval passes.
    Camera,
    /// Secondary ray hit compute passes (GI, reflections, probes).
    SecondaryHit,
    /// Native path-tracing raygen libraries, callable material libraries, compute Surface, and links.
    Path,
}

/// Typed native driver compile job descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DriverWork {
    pub target: DriverTarget,
    pub stage: DriverStage,
    pub code_bytes: usize,
}

impl DriverWork {
    pub const fn new(target: DriverTarget, stage: DriverStage, code_bytes: usize) -> Self {
        Self { target, stage, code_bytes }
    }
}

/// Stage family of a Slang code-generation job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SlangStage {
    /// Ordinary authored proofs, controls, coverage, probes, per-material eval units, utilities.
    Default,
    /// Camera decoupled compute stages (`refractive` enables ray-refraction transport).
    Camera { refractive: bool },
    /// Secondary ray hit compute stages (GI and reflections, monolithic or wavefront).
    SecondaryHit,
    /// Native path-tracing raygen and callable units.
    Path,
}

/// Typed Slang compiler invocation descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlangWork {
    /// Front-end identity, preprocessing (`-E`), or AST-dump (`-no-codegen`) pass.
    Frontend,
    /// Code generation for a typed stage family.
    Codegen(SlangStage),
}

#[derive(Default)]
struct State {
    next: u64,
    running: BTreeMap<u64, Request>,
    idle: BTreeSet<u32>,
    waiting_alone: usize,
    path_workers: usize,
    /// Observed peak working sets (with headroom) per Slang codegen stage family.
    observed_slang: BTreeMap<SlangStage, u64>,
    next_path_waiter: u64,
    path_waiters: VecDeque<QueuedPathWaiter>,
}

struct QueuedPathWaiter {
    id: u64,
    working_set: u64,
    wake: Box<dyn FnOnce(PathDecision) + Send>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PathCheck {
    Start,
    KeepGeneric,
    Retry,
}

struct Request {
    bytes: u64,
    alone: bool,
    floor: u64,
    pid: Option<u32>,
    slang_stage: Option<SlangStage>,
    stopped: Option<Pressure>,
}

impl State {
    fn slang_reservation(&self, work: SlangWork) -> u64 {
        let baseline = slang_working_set(work);
        match work {
            SlangWork::Frontend => baseline,
            SlangWork::Codegen(stage) => self
                .observed_slang
                .get(&stage)
                .copied()
                .map_or(baseline, |observed| baseline.max(observed)),
        }
    }

    fn record_slang_peak(&mut self, stage: SlangStage, peak_rss: u64) {
        // Pooled Slang workers are only retained below IDLE_COMPILER_RSS_LIMIT
        // (512 MiB), so any peak above SLANG_DEFAULT_WORKING_SET belongs to the
        // current heavy compile. Add 25% headroom for unseen workload variance.
        if peak_rss <= SLANG_DEFAULT_WORKING_SET {
            return;
        }
        let calibrated = peak_rss.saturating_add(peak_rss / 4);
        let entry = self.observed_slang.entry(stage).or_insert(0);
        if calibrated > *entry {
            *entry = calibrated;
        }
    }
    fn fits(&self, bytes: u64, alone: bool, available: Option<u64>) -> bool {
        if alone {
            return self.running.is_empty();
        }
        if self.waiting_alone != 0
            || self
                .running
                .values()
                .any(|r| r.alone || r.stopped.is_some())
        {
            return false;
        }
        let reserved = self.running.values().map(|r| r.bytes).sum::<u64>();
        // Forecasts cannot veto a solitary request, including on small machines.
        // The watchdog observes what a Slang request actually needs to finish.
        self.running.is_empty()
            || available.is_none_or(|room| {
                reserved.saturating_add(bytes) <= room.saturating_sub(host_memory_reserve(room))
            })
    }

    fn fits_optional_path(&self, bytes: u64, available: u64) -> bool {
        self.path_workers < MAX_BACKGROUND_PATH_WORKERS
            && bytes <= available.saturating_sub(host_memory_reserve(available))
            && self.fits(bytes, false, Some(available))
    }

    fn check_optional_path(&self, working_set: u64, available: Option<u64>) -> PathCheck {
        let Some(available) = available else {
            return PathCheck::KeepGeneric;
        };
        if self.fits_optional_path(working_set, available) {
            PathCheck::Start
        } else if self.path_workers == 0 && self.running.is_empty() && self.waiting_alone == 0 {
            // Competing compiler work can retire before the next exposure. When
            // the scene alone leaves too little room, finish on the generic stage.
            PathCheck::KeepGeneric
        } else {
            PathCheck::Retry
        }
    }

    fn retire_idle(&mut self) -> bool {
        let mut retired = false;
        for pid in std::mem::take(&mut self.idle) {
            retired |= stop(pid);
        }
        retired
    }

    /// Whether host headroom has fallen below the floor of any running request.
    fn starved(&self, available: u64) -> bool {
        self.running.values().any(|r| available < r.floor)
    }

    fn can_stop_active(&self) -> bool {
        // On macOS the free-page estimate can stay low while the OS reclaims
        // memory. Keep one request running so the queue can make progress.
        (!cfg!(target_os = "macos") || self.running.len() > 1)
            && !self.running.values().any(|r| r.stopped.is_some())
    }
}

fn admission() -> &'static Admission {
    static ADMISSION: OnceLock<Admission> = OnceLock::new();
    ADMISSION.get_or_init(|| Admission {
        monitor: Monitor::new(),
        #[cfg(test)]
        test_available: None,
        state: Mutex::default(),
        changed: Condvar::new(),
        watchdog: OnceLock::new(),
    })
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn should_check_driver_trim(elapsed: std::time::Duration, available: Option<u64>) -> bool {
    elapsed >= DRIVER_TRIM_MIN_DURATION
        || available.is_some_and(|room| room < DRIVER_TRIM_AVAILABLE_THRESHOLD)
}

/// Reclaim freed glibc allocator pages across all arenas before they pile up
/// across concurrent Vulkan driver compiles. Returns true if `malloc_trim(0)` ran.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim_glibc_arenas() -> bool {
    static TRIM_LOCK: Mutex<()> = Mutex::new(());
    let _guard = TRIM_LOCK.lock().unwrap();
    // SAFETY: glibc synchronizes both the arena summary and trim.
    unsafe {
        if libc::mallinfo2().fordblks >= DRIVER_TRIM_FREE_THRESHOLD {
            libc::malloc_trim(0);
            return true;
        }
    }
    false
}

pub struct Permit {
    id: Option<u64>,
    admission: &'static Admission,
    driver: bool,
    started: std::time::Instant,
}

impl Permit {
    fn maybe_trim_driver(&self) {
        if !self.driver {
            return;
        }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            let elapsed = self.started.elapsed();
            // Real cold driver compiles can leave gigabytes of freed scratch
            // across per-thread glibc arenas even while host headroom is still
            // well above the low-memory threshold; reclaim them promptly so
            // subsequent compiles do not stack on top of dead arenas and OOM.
            // Skip the arena walk for sub-50ms warm cache hits unless headroom
            // is already low.
            let should_check = if elapsed >= DRIVER_TRIM_MIN_DURATION {
                true
            } else {
                let available = self.admission.sample_available();
                should_check_driver_trim(elapsed, available)
            };
            if should_check {
                trim_glibc_arenas();
            }
        }
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let Some(id) = self.id.take() else {
            return;
        };
        self.maybe_trim_driver();
        let ready = {
            let mut state = self.admission.state.lock().unwrap();
            state.running.remove(&id);
            self.admission.changed.notify_all();
            take_ready_path_waiters(self.admission, &mut state)
        };
        wake_path_waiters(ready);
    }
}

fn admit(bytes: u64, alone: bool, slang_stage: Option<SlangStage>) -> Permit {
    admit_on(admission(), bytes, alone, slang_stage)
}

fn admit_on(
    admission: &'static Admission,
    bytes: u64,
    alone: bool,
    slang_stage: Option<SlangStage>,
) -> Permit {
    let mut state = admission.state.lock().unwrap();
    if alone {
        state.waiting_alone += 1;
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let mut trimmed = false;
    let available = loop {
        let available = admission.sample_available();
        if state.fits(bytes, alone, available) {
            break available;
        }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        if !trimmed && !alone && available.is_some() {
            trimmed = true;
            drop(state);
            let reclaimed = trim_glibc_arenas();
            state = admission.state.lock().unwrap();
            if reclaimed {
                continue;
            }
        }
        state = admission.changed.wait_timeout(state, MEMORY_POLL_INTERVAL).unwrap().0;
    };
    if alone {
        state.waiting_alone -= 1;
    }
    register(admission, &mut state, bytes, alone, available, slang_stage)
}

fn register(
    admission: &'static Admission,
    state: &mut State,
    bytes: u64,
    alone: bool,
    available: Option<u64>,
    slang_stage: Option<SlangStage>,
) -> Permit {
    let id = state.next;
    state.next += 1;
    state.running.insert(
        id,
        Request {
            bytes,
            alone,
            floor: host_memory_reserve(available.unwrap_or(0)),
            pid: None,
            slang_stage,
            stopped: None,
        },
    );
    admission.changed.notify_all();
    Permit {
        id: Some(id),
        admission,
        driver: false,
        started: std::time::Instant::now(),
    }
}

pub fn slang_working_set(work: SlangWork) -> u64 {
    match work {
        SlangWork::Frontend => SLANG_DEFAULT_WORKING_SET,
        SlangWork::Codegen(SlangStage::Camera { refractive: true }) => SLANG_REFRACTIVE_WORKING_SET,
        SlangWork::Codegen(SlangStage::SecondaryHit) => SLANG_SECONDARY_WORKING_SET,
        SlangWork::Codegen(
            SlangStage::Default | SlangStage::Camera { refractive: false } | SlangStage::Path,
        ) => SLANG_DEFAULT_WORKING_SET,
    }
}

pub(crate) fn slang(
    work: SlangWork,
    _observations: Option<&Observations>,
    alone: bool,
) -> Permit {
    let admission = admission();
    let bytes = admission.state.lock().unwrap().slang_reservation(work);
    let stage = match work {
        SlangWork::Frontend => None,
        SlangWork::Codegen(stage) => Some(stage),
    };
    admit(bytes, alone, stage)
}

/// Both optimizer uses share the admission gate with Slang and the driver.
pub(crate) fn spirv_optimizer() -> Permit {
    admit(OPTIMIZER_WORKING_SET, false, None)
}

pub fn driver_working_set(work: DriverWork) -> u64 {
    let raster = (work.code_bytes as u64).saturating_mul(DRIVER_RASTER_BYTES_PER_CODE_BYTE);
    match work.stage {
        // Composition, small evaluators, and per-material eval units scale with
        // bytecode size while preserving the 16 GiB ceiling for large refractive
        // evaluators.
        DriverStage::Camera => raster.clamp(DRIVER_DEFAULT_WORKING_SET, DRIVER_CAMERA_WORKING_SET),
        // Small Metal secondary-hit modules reserve by source size up to 6 GiB
        // (the Metal HAL independently limits its compiler service). SPIR-V
        // secondary-hit modules retain the full 6 GiB envelope.
        DriverStage::SecondaryHit => match work.target {
            DriverTarget::Metal => {
                raster.clamp(DRIVER_DEFAULT_WORKING_SET, DRIVER_SECONDARY_WORKING_SET)
            }
            DriverTarget::Spirv => DRIVER_SECONDARY_WORKING_SET,
        },
        // Native path libraries, compute Surface, and links scale at 3 GiB per
        // MiB of bytecode up to 9 GiB so concurrent setup builds stay within
        // 32 GiB host commit headroom on NVIDIA drivers.
        DriverStage::Path => (work.code_bytes as u64)
            .saturating_mul(DRIVER_PATH_BYTES_PER_CODE_BYTE)
            .clamp(DRIVER_DEFAULT_WORKING_SET, DRIVER_PATH_MAX_WORKING_SET),
        // Material-evaluating control passes reserve the measured 4 GiB envelope.
        DriverStage::Control => DRIVER_CONTROL_WORKING_SET,
        DriverStage::Standard => DRIVER_DEFAULT_WORKING_SET,
    }
}

/// Decision delivered to an optional background path driver job.
pub enum PathDecision {
    Start(PathWorker),
    KeepGeneric,
}

/// Immediate result of scheduling optional background path driver work.
///
/// When competing compiler work prevents immediate admission, `Queued`
/// registers a waiter atomically under the shared process-wide admission lock
/// so no retiring permit or worker can slip between the check and registration.
pub enum PathSchedule {
    Start(PathWorker),
    KeepGeneric,
    Queued(PathWaiter),
}

/// Cancellation handle for a queued optional path driver waiter.
/// Dropping it removes the waiter from the shared queue if it has not already
/// been woken.
pub struct PathWaiter {
    id: Option<u64>,
    admission: &'static Admission,
}

impl PathWaiter {
    fn remove(&mut self) -> bool {
        let Some(id) = self.id.take() else {
            return false;
        };
        let removed = {
            let mut state = self.admission.state.lock().unwrap();
            state
                .path_waiters
                .iter()
                .position(|waiter| waiter.id == id)
                .and_then(|pos| state.path_waiters.remove(pos))
        };
        removed.is_some()
    }
}

impl Drop for PathWaiter {
    fn drop(&mut self) {
        self.remove();
    }
}

type ReadyPathWake = (Box<dyn FnOnce(PathDecision) + Send>, PathDecision);

fn register_path_worker(
    admission: &'static Admission,
    state: &mut State,
    working_set: u64,
    available: Option<u64>,
) -> PathWorker {
    let mut permit = register(admission, state, working_set, false, available, None);
    permit.driver = true;
    state.path_workers += 1;
    PathWorker {
        reservation: Some(permit),
        admission,
    }
}

fn take_ready_path_waiters(
    admission: &'static Admission,
    state: &mut State,
) -> Vec<ReadyPathWake> {
    if state.path_waiters.is_empty() {
        return Vec::new();
    }
    let available = admission.sample_available();
    let mut ready = Vec::new();
    let mut remaining = VecDeque::with_capacity(state.path_waiters.len());
    while let Some(waiter) = state.path_waiters.pop_front() {
        match state.check_optional_path(waiter.working_set, available) {
            PathCheck::Start => {
                let worker =
                    register_path_worker(admission, state, waiter.working_set, available);
                ready.push((waiter.wake, PathDecision::Start(worker)));
            }
            PathCheck::KeepGeneric => {
                ready.push((waiter.wake, PathDecision::KeepGeneric));
            }
            PathCheck::Retry => {
                remaining.push_back(waiter);
            }
        }
    }
    state.path_waiters = remaining;
    ready
}

fn wake_path_waiters(ready: Vec<ReadyPathWake>) {
    for (wake, decision) in ready {
        wake(decision);
    }
}

/// Optional path driver work can wait for competing compiler work to retire.
/// Reserve immediately or register a wake callback atomically under the shared
/// admission state, including the native shader module build in the budget.
pub fn schedule_path_driver(
    working_set: u64,
    wake: impl FnOnce(PathDecision) + Send + 'static,
) -> PathSchedule {
    schedule_path_driver_on(admission(), working_set, wake)
}

fn schedule_path_driver_on(
    admission: &'static Admission,
    working_set: u64,
    wake: impl FnOnce(PathDecision) + Send + 'static,
) -> PathSchedule {
    let mut wake = Some(wake);
    let schedule = {
        let mut state = admission.state.lock().unwrap();
        let available = admission.sample_available();
        match state.check_optional_path(working_set, available) {
            PathCheck::Start => PathSchedule::Start(register_path_worker(
                admission,
                &mut state,
                working_set,
                available,
            )),
            PathCheck::KeepGeneric => PathSchedule::KeepGeneric,
            PathCheck::Retry => {
                let id = state.next_path_waiter;
                state.next_path_waiter += 1;
                state.path_waiters.push_back(QueuedPathWaiter {
                    id,
                    working_set,
                    wake: Box::new(wake.take().unwrap()),
                });
                PathSchedule::Queued(PathWaiter {
                    id: Some(id),
                    admission,
                })
            }
        }
    };
    // Drop unused `wake` outside `admission.state` lock.
    drop(wake);
    schedule
}

/// A background stage keeps its worker slot while compiling its input units.
/// Slang and Vulkan already reserve individual compiler calls.
pub struct PathWorker {
    reservation: Option<Permit>,
    admission: &'static Admission,
}

impl PathWorker {
    pub fn use_per_call_admission(&mut self) {
        self.reservation.take();
    }
}

impl Drop for PathWorker {
    fn drop(&mut self) {
        let reservation_id = self.reservation.take().and_then(|mut permit| {
            let id = permit.id.take();
            if id.is_some() {
                permit.maybe_trim_driver();
            }
            id
        });
        let ready = {
            let mut state = self.admission.state.lock().unwrap();
            if let Some(id) = reservation_id {
                state.running.remove(&id);
            }
            state.path_workers -= 1;
            self.admission.changed.notify_all();
            take_ready_path_waiters(self.admission, &mut state)
        };
        wake_path_waiters(ready);
    }
}

/// Reserve for the compiler stage before calling the driver.
pub fn driver(work: DriverWork) -> Permit {
    let mut permit = admit(driver_working_set(work), false, None);
    permit.driver = true;
    permit
}

/// Keeps a parked compiler eligible for reclamation until its owner resumes
/// it or reaps it. Only the owner waits on the process handle.
pub(crate) struct Idle {
    pid: Option<u32>,
    admission: &'static Admission,
}

impl Idle {
    pub(crate) fn resume(mut self) -> bool {
        self.unregister()
    }

    fn unregister(&mut self) -> bool {
        self.pid
            .take()
            .is_some_and(|pid| self.admission.state.lock().unwrap().idle.remove(&pid))
    }
}

impl Drop for Idle {
    fn drop(&mut self) {
        self.unregister();
    }
}

pub(crate) fn retain(pid: u32) -> Option<Idle> {
    if child_rss(pid)? >= IDLE_COMPILER_RSS_LIMIT {
        return None;
    }
    let admission = admission();
    admission.state.lock().unwrap().idle.insert(pid);
    admission.changed.notify_all();
    Some(Idle {
        pid: Some(pid),
        admission,
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Pressure {
    pub concurrent: bool,
    pub limit: u64,
    pub source: &'static str,
}

impl std::fmt::Display for Pressure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Slang compilation exceeded the available host memory limit ({} MiB for this compiler, measured using {})",
            self.limit / MIB,
            self.source
        )
    }
}

impl std::error::Error for Pressure {}

pub(crate) struct ChildWatch<'a>(&'a Permit);

impl ChildWatch<'_> {
    pub(crate) fn pressure(&self) -> Option<Pressure> {
        self.0.unwatch_child()
    }
}

impl Drop for ChildWatch<'_> {
    fn drop(&mut self) {
        self.0.unwatch_child();
    }
}

impl Permit {
    pub(crate) fn watch_child(&self, pid: u32) -> ChildWatch<'_> {
        let admission = self.admission;
        if admission.monitor.is_some() {
            admission.watchdog.get_or_init(|| {
                std::thread::spawn(|| watch(admission));
            });
            admission
                .state
                .lock()
                .unwrap()
                .running
                .get_mut(&self.id.expect("active permit"))
                .unwrap()
                .pid = Some(pid);
            admission.changed.notify_all();
        }
        ChildWatch(self)
    }

    // Always unregister before reaping the child, so its PID cannot be reused
    // while the watchdog can still address it.
    pub(crate) fn unwatch_child(&self) -> Option<Pressure> {
        let (pid, stage, stopped) = {
            let mut state = self.admission.state.lock().unwrap();
            let request = state.running.get_mut(&self.id.expect("active permit")).unwrap();
            let pid = request.pid.take();
            (pid, request.slang_stage, request.stopped)
        };
        if let (Some(pid), Some(stage)) = (pid, stage)
            && let Some(peak) = child_peak_rss(pid)
            && peak > SLANG_DEFAULT_WORKING_SET
        {
            self.admission
                .state
                .lock()
                .unwrap()
                .record_slang_peak(stage, peak);
        }
        stopped
    }
}

fn watch(admission: &'static Admission) {
    let monitor = admission.monitor.as_ref().unwrap();
    let mut state = admission.state.lock().unwrap();
    loop {
        state = admission
            .changed
            .wait_while(state, |state| {
                (state.idle.is_empty() || state.running.is_empty())
                    && state
                        .running
                        .values()
                        .all(|r| r.pid.is_none() || r.stopped.is_some())
            })
            .unwrap();
        if let Some(mut sample) = monitor.sample()
            && state.starved(sample.available)
        {
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            {
                drop(state);
                let reclaimed = trim_glibc_arenas();
                state = admission.state.lock().unwrap();
                if reclaimed && let Some(fresh) = monitor.sample() {
                    sample = fresh;
                }
            }
            if state.starved(sample.available) {
                // Several small parked workers together can consume the margin a
                // driver needs. Free them first so no active compiler loses work.
                if !state.retire_idle() && state.can_stop_active() {
                    let largest = state
                        .running
                        .iter()
                        .filter_map(|(&id, r)| {
                            let pid = r.pid.filter(|_| sample.available < r.floor)?;
                            Some((child_rss(pid)?, id, pid, r.floor))
                        })
                        .max();
                    if let Some((rss, id, pid, floor)) = largest
                        && stop(pid)
                    {
                        let concurrent = state.running.len() > 1;
                        state.running.get_mut(&id).unwrap().stopped = Some(Pressure {
                            concurrent,
                            limit: rss.saturating_add(sample.available).saturating_sub(floor),
                            source: sample.source,
                        });
                    }
                }
            }
        }
        state = admission.changed.wait_timeout(state, MEMORY_POLL_INTERVAL).unwrap().0;
    }
}

#[cfg(unix)]
fn stop(pid: u32) -> bool {
    // SAFETY: the owner cannot reap this registered child under the state lock.
    unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) == 0 }
}

#[cfg(windows)]
fn stop(pid: u32) -> bool {
    use windows_sys::Win32::{
        Foundation::CloseHandle,
        System::Threading::{OpenProcess, PROCESS_TERMINATE, TerminateProcess},
    };
    // SAFETY: the owner still holds the child, and this temporary handle is closed here.
    unsafe {
        let handle = OpenProcess(PROCESS_TERMINATE, 0, pid);
        if handle.is_null() {
            return false;
        }
        let stopped = TerminateProcess(handle, 1) != 0;
        CloseHandle(handle);
        stopped
    }
}

#[cfg(not(any(unix, windows)))]
fn stop(_pid: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use vork_limits::compiler::PATH_DRIVER_WORKING_SET;

    const GIB: u64 = 1024 * MIB;

    fn request(bytes: u64, floor: u64) -> Request {
        Request {
            bytes,
            alone: false,
            floor,
            pid: None,
            slang_stage: None,
            stopped: None,
        }
    }

    #[test]
    fn path_driver_work_reserves_by_code_size() {
        let path = |bytes| DriverWork::new(DriverTarget::Spirv, DriverStage::Path, bytes);
        assert_eq!(driver_working_set(path(4 * 1024)), 512 * MIB);
        assert_eq!(driver_working_set(path(MIB as usize)), 3072 * MIB);
        assert_eq!(driver_working_set(path(4_233_576)), DRIVER_PATH_MAX_WORKING_SET);
        // A 2.8 MiB film-enabled path_raygen library reserves ~8.5 GiB: two fit
        // together on a 32 GiB host (~24 GiB available), while a third waits
        // and a 16 GiB host (~12 GiB available) runs them one at a time.
        let film = driver_working_set(path(2_956_048));
        assert!(film > 8 * GIB && film <= DRIVER_PATH_MAX_WORKING_SET);
        let mut state = State::default();
        state.running.insert(0, request(film, GIB));
        assert!(!state.fits(film, false, Some(12 * GIB)));
        assert!(state.fits(film, false, Some(24 * GIB)));
        state.running.insert(1, request(film, GIB));
        assert!(!state.fits(film, false, Some(24 * GIB)));
    }

    #[test]
    fn small_camera_modules_can_compile_together() {
        let camera = |bytes| DriverWork::new(DriverTarget::Spirv, DriverStage::Camera, bytes);
        let compose = driver_working_set(camera(512 * 1024));
        let evaluator = driver_working_set(camera(2 * MIB as usize));
        let water = driver_working_set(camera(5 * MIB as usize));
        let mut state = State::default();
        state.running.insert(0, request(evaluator, 2 * GIB));
        assert!(state.fits(compose + evaluator, false, Some(30 * GIB)));
        assert_eq!(water, 16 * GIB);
        state.running.get_mut(&0).unwrap().bytes = water;
        assert!(!state.fits(water, false, Some(30 * GIB)));
    }

    #[test]
    fn secondary_hit_reservations_follow_target_and_module_size() {
        let metal = |bytes| DriverWork::new(DriverTarget::Metal, DriverStage::SecondaryHit, bytes);
        let spirv = |bytes| DriverWork::new(DriverTarget::Spirv, DriverStage::SecondaryHit, bytes);
        let gi = driver_working_set(metal(587_059));
        let reflections = driver_working_set(metal(580_550));
        let mut state = State::default();
        state.running.insert(0, request(gi, 0));
        assert!(state.fits(reflections, false, Some(6 * GIB)));
        assert_eq!(driver_working_set(metal(2 * MIB as usize)), 6 * GIB);
        assert_eq!(driver_working_set(spirv(587_059)), 6 * GIB);
        assert_eq!(driver_working_set(spirv(580_550)), 6 * GIB);
    }

    #[test]
    fn control_and_standard_stages_use_typed_envelopes() {
        for target in [DriverTarget::Spirv, DriverTarget::Metal] {
            assert_eq!(
                driver_working_set(DriverWork::new(target, DriverStage::Control, 256 * 1024)),
                DRIVER_CONTROL_WORKING_SET
            );
            assert_eq!(
                driver_working_set(DriverWork::new(target, DriverStage::Standard, 4 * MIB as usize)),
                DRIVER_DEFAULT_WORKING_SET
            );
        }
    }

    #[test]
    fn slang_work_classifies_by_phase_stage_and_observed_peak_rss() {
        assert_eq!(slang_working_set(SlangWork::Frontend), SLANG_DEFAULT_WORKING_SET);
        assert_eq!(
            slang_working_set(SlangWork::Codegen(SlangStage::Default)),
            SLANG_DEFAULT_WORKING_SET
        );
        assert_eq!(
            slang_working_set(SlangWork::Codegen(SlangStage::Camera { refractive: false })),
            SLANG_DEFAULT_WORKING_SET
        );
        assert_eq!(
            slang_working_set(SlangWork::Codegen(SlangStage::Camera { refractive: true })),
            SLANG_REFRACTIVE_WORKING_SET
        );
        assert_eq!(
            slang_working_set(SlangWork::Codegen(SlangStage::SecondaryHit)),
            SLANG_SECONDARY_WORKING_SET
        );
        assert_eq!(
            slang_working_set(SlangWork::Codegen(SlangStage::Path)),
            SLANG_DEFAULT_WORKING_SET
        );

        let mut state = State::default();
        // Peaks below the default floor do not raise reservations.
        state.record_slang_peak(SlangStage::Path, 400 * MIB);
        assert_eq!(
            state.slang_reservation(SlangWork::Codegen(SlangStage::Path)),
            SLANG_DEFAULT_WORKING_SET
        );
        // An unseen heavy Slang compile raises subsequent codegen reservations
        // for that stage with 25% headroom, without affecting frontend passes.
        state.record_slang_peak(SlangStage::Path, 4 * GIB);
        assert_eq!(
            state.slang_reservation(SlangWork::Codegen(SlangStage::Path)),
            5 * GIB
        );
        assert_eq!(state.slang_reservation(SlangWork::Frontend), SLANG_DEFAULT_WORKING_SET);
        // A solitary compile is still admitted even if observed peak exceeds headroom.
        state.record_slang_peak(SlangStage::Path, 40 * GIB);
        let heavy = state.slang_reservation(SlangWork::Codegen(SlangStage::Path));
        assert!(state.fits(heavy, false, Some(24 * GIB)));
        state.running.insert(0, request(heavy, 2 * GIB));
        assert!(!state.fits(heavy, false, Some(24 * GIB)));
    }

    #[test]
    fn shares_headroom_and_preserves_small_job_concurrency() {
        let mut state = State::default();
        for i in 0..8 {
            assert!(state.fits(512 * MIB, false, Some(25 * GIB)));
            state.running.insert(i, request(512 * MIB, 2 * GIB));
        }
        assert!(!state.fits(24 * GIB, false, Some(25 * GIB)));
        assert!(state.fits(24 * GIB, false, Some(64 * GIB)));
        assert!(!state.fits(0, true, Some(64 * GIB)));
    }

    #[test]
    fn optional_path_workers_require_headroom_even_when_alone() {
        let mut state = State::default();
        assert!(!state.fits_optional_path(PATH_DRIVER_WORKING_SET, 6 * GIB));
        assert!(state.fits_optional_path(PATH_DRIVER_WORKING_SET, 12 * GIB));
        assert!(!state.fits_optional_path(12 * GIB, 12 * GIB));
        for id in 0..4 {
            assert!(state.fits_optional_path(PATH_DRIVER_WORKING_SET, 64 * GIB));
            state.path_workers += 1;
            state.running.insert(id, request(PATH_DRIVER_WORKING_SET, GIB));
            assert!(!state.fits_optional_path(PATH_DRIVER_WORKING_SET, 12 * GIB));
        }
        assert!(!state.fits_optional_path(PATH_DRIVER_WORKING_SET, 64 * GIB));
    }

    #[test]
    fn drains_before_retrying_a_request_alone() {
        let mut state = State {
            waiting_alone: 1,
            ..State::default()
        };
        assert!(!state.fits(512 * MIB, false, Some(64 * GIB)));
        assert!(state.fits(24 * GIB, true, Some(8 * GIB)));
        state.waiting_alone = 0;
        assert!(state.fits(24 * GIB, false, Some(8 * GIB)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn low_macos_headroom_allows_one_request_to_finish() {
        let mut state = State::default();
        let make = || request(512 * MIB, host_memory_reserve(0));
        assert!(state.fits(512 * MIB, false, Some(0)));
        state.running.insert(0, make());
        assert!(!state.fits(512 * MIB, false, Some(0)));
        assert!(!state.can_stop_active());
        state.running.insert(1, make());
        assert!(state.can_stop_active());
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn driver_trim_runs_after_slow_compiles_even_with_abundant_headroom() {
        use std::time::Duration;
        assert!(!should_check_driver_trim(Duration::from_millis(5), Some(24 * GIB)));
        assert!(should_check_driver_trim(Duration::from_millis(5), Some(2 * GIB)));
        assert!(should_check_driver_trim(DRIVER_TRIM_MIN_DURATION, Some(24 * GIB)));
        assert!(should_check_driver_trim(Duration::from_secs(10), None));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn clean_cgroup_cache_keeps_a_solitary_compiler_running() {
        use crate::host_memory::Version;
        use std::fs;
        // A 4 GiB limit with 3968 MiB charged, 1 GiB of it clean file cache
        // charged in a child group. Only the subtree counters at the limited
        // group see that cache.
        let root = std::env::temp_dir().join(format!("vork-solitary-{}", std::process::id()));
        for version in [Version::V1, Version::V2] {
            let limited = root.join("limited");
            let leaf = limited.join("job");
            fs::create_dir_all(&leaf).unwrap();
            let (limit, usage, unlimited, stat) = match version {
                Version::V1 => (
                    "memory.limit_in_bytes",
                    "memory.usage_in_bytes",
                    "9223372036854771712".to_owned(),
                    format!(
                        "cache 0\ninactive_file 0\nactive_file 0\ndirty 0\nwriteback 0\n\
                         total_cache {gib}\ntotal_inactive_file {gib}\ntotal_active_file 0\n\
                         total_dirty 0\ntotal_writeback 0\n",
                        gib = GIB
                    ),
                ),
                Version::V2 => (
                    "memory.max",
                    "memory.current",
                    "max".to_owned(),
                    format!(
                        "file {GIB}\nactive_file 0\ninactive_file {GIB}\nfile_dirty 0\nfile_writeback 0\n"
                    ),
                ),
            };
            fs::write(leaf.join(limit), unlimited).unwrap();
            fs::write(leaf.join(usage), (3968 * MIB).to_string()).unwrap();
            fs::write(limited.join(limit), (4 * GIB).to_string()).unwrap();
            fs::write(limited.join(usage), (3968 * MIB).to_string()).unwrap();
            fs::write(limited.join("memory.stat"), stat).unwrap();
            let monitor = Monitor::fixture([(leaf, version), (limited, version)]);
            let available = monitor.cgroup_available();
            fs::remove_dir_all(&root).unwrap();

            assert_eq!(available, Some(1152 * MIB));
            let mut state = State::default();
            state.running.insert(
                0,
                Request {
                    bytes: 512 * MIB,
                    alone: false,
                    floor: host_memory_reserve(available.unwrap()),
                    pid: Some(1),
                    slang_stage: None,
                    stopped: None,
                },
            );
            // Linux may stop a solitary compiler, so only real pressure may do so.
            assert!(state.can_stop_active());
            assert!(!state.starved(available.unwrap()));
            assert!(state.starved(4 * GIB - 3968 * MIB));
        }
    }

    #[test]
    fn path_waiters_preserve_memory_limits_cancellation_and_keep_generic() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        };
        use std::time::Duration;

        // 12 GiB available -> 10.5 GiB budget after the 1.5 GiB reserve.
        let admission = Admission::for_test(|| Some(12 * GIB));
        let alone = admit_on(admission, 2 * GIB, true, None);

        let cancelled_woke = Arc::new(AtomicBool::new(false));
        let cancelled_woke_cb = cancelled_woke.clone();
        let cancelled_waiter = match schedule_path_driver_on(admission, GIB, move |_| {
            cancelled_woke_cb.store(true, Ordering::Release);
        }) {
            PathSchedule::Queued(waiter) => waiter,
            _ => panic!("expected waiter to queue behind alone permit"),
        };

        let (first_tx, first_rx) = mpsc::channel();
        let _first_waiter = match schedule_path_driver_on(admission, 6 * GIB, move |decision| {
            let _ = first_tx.send(decision);
        }) {
            PathSchedule::Queued(waiter) => waiter,
            _ => panic!("expected first waiter to queue behind alone permit"),
        };

        let (second_tx, second_rx) = mpsc::channel();
        let _second_waiter = match schedule_path_driver_on(admission, 6 * GIB, move |decision| {
            let _ = second_tx.send(decision);
        }) {
            PathSchedule::Queued(waiter) => waiter,
            _ => panic!("expected second waiter to queue behind alone permit"),
        };

        // 11 GiB exceeds the 10.5 GiB limit, but must queue while competing work
        // runs and transition to KeepGeneric once competing work retires.
        let (huge_tx, huge_rx) = mpsc::channel();
        let _huge_waiter = match schedule_path_driver_on(admission, 11 * GIB, move |decision| {
            let _ = huge_tx.send(decision);
        }) {
            PathSchedule::Queued(waiter) => waiter,
            _ => panic!("expected oversized waiter to queue while competing work runs"),
        };

        drop(cancelled_waiter);
        drop(alone);

        let mut first_worker = match first_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(PathDecision::Start(worker)) => worker,
            _ => panic!("first waiter should start when alone permit retires"),
        };
        assert!(!cancelled_woke.load(Ordering::Acquire));
        assert!(
            second_rx.try_recv().is_err(),
            "second 6 GiB waiter must wait while first 6 GiB reservation is held"
        );
        assert!(
            huge_rx.try_recv().is_err(),
            "oversized waiter must stay queued while another path worker runs"
        );

        // Switching the first worker to per-call admission releases its 6 GiB
        // initial reservation so the second waiter now fits alongside it.
        first_worker.use_per_call_admission();
        let second_worker = match second_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(PathDecision::Start(worker)) => worker,
            _ => panic!("second waiter should wake once initial reservation is released"),
        };
        assert!(huge_rx.try_recv().is_err());

        drop(first_worker);
        assert!(huge_rx.try_recv().is_err());
        drop(second_worker);

        match huge_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(PathDecision::KeepGeneric) => {}
            _ => panic!("oversized waiter must resolve to KeepGeneric once idle"),
        }
    }

    #[test]
    fn path_waiters_never_lose_wakeup_under_concurrent_retirement() {
        use std::sync::{
            Arc, Barrier,
            atomic::{AtomicUsize, Ordering},
            mpsc,
        };
        use std::time::Duration;

        let admission = Admission::for_test(|| Some(64 * GIB));
        let waiters_per_round = 6usize;

        for _ in 0..48 {
            let mut active = Vec::with_capacity(MAX_BACKGROUND_PATH_WORKERS);
            for _ in 0..MAX_BACKGROUND_PATH_WORKERS {
                match schedule_path_driver_on(admission, GIB, |_| panic!("unexpected queue")) {
                    PathSchedule::Start(worker) => active.push(worker),
                    _ => panic!("expected immediate path worker slot"),
                }
            }

            let race = Arc::new(Barrier::new(MAX_BACKGROUND_PATH_WORKERS + waiters_per_round));
            let (done_tx, done_rx) = mpsc::channel();
            let started_count = Arc::new(AtomicUsize::new(0));
            let mut handles = Vec::with_capacity(MAX_BACKGROUND_PATH_WORKERS + waiters_per_round);

            for worker in active {
                let race = race.clone();
                handles.push(std::thread::spawn(move || {
                    race.wait();
                    drop(worker);
                }));
            }

            let tickets = Arc::new(Mutex::new(Vec::new()));
            for _ in 0..waiters_per_round {
                let race = race.clone();
                let done_tx = done_tx.clone();
                let started_count = started_count.clone();
                let tickets = tickets.clone();
                handles.push(std::thread::spawn(move || {
                    race.wait();
                    let tx_wake = done_tx.clone();
                    let count_wake = started_count.clone();
                    match schedule_path_driver_on(admission, GIB, move |decision| {
                        match decision {
                            PathDecision::Start(worker) => {
                                count_wake.fetch_add(1, Ordering::AcqRel);
                                // Retire on a background thread just like real specialization workers.
                                std::thread::spawn(move || {
                                    drop(worker);
                                    let _ = tx_wake.send(());
                                });
                            }
                            PathDecision::KeepGeneric => panic!("unexpected KeepGeneric"),
                        }
                    }) {
                        PathSchedule::Start(worker) => {
                            started_count.fetch_add(1, Ordering::AcqRel);
                            drop(worker);
                            let _ = done_tx.send(());
                        }
                        PathSchedule::Queued(waiter) => {
                            tickets.lock().unwrap().push(waiter);
                        }
                        PathSchedule::KeepGeneric => panic!("unexpected KeepGeneric"),
                    }
                }));
            }

            for handle in handles {
                handle.join().unwrap();
            }
            for _ in 0..waiters_per_round {
                done_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("lost wakeup during concurrent retirement and scheduling");
            }
            drop(tickets);
            assert_eq!(started_count.load(Ordering::Acquire), waiters_per_round);
            assert!(admission.state.lock().unwrap().path_waiters.is_empty());
        }
    }

    #[test]
    fn path_waiter_stays_visible_to_retiring_worker_during_concurrent_wake() {
        use std::sync::{Arc, Barrier, mpsc};
        use std::time::Duration;

        let admission = Admission::for_test(|| Some(64 * GIB));
        let mut active = Vec::with_capacity(MAX_BACKGROUND_PATH_WORKERS);
        for _ in 0..MAX_BACKGROUND_PATH_WORKERS {
            match schedule_path_driver_on(admission, GIB, |_| panic!("unexpected queue")) {
                PathSchedule::Start(worker) => active.push(worker),
                _ => panic!("expected immediate path worker slot"),
            }
        }

        let in_wake = Arc::new(Barrier::new(2));
        let release_wake = Arc::new(Barrier::new(2));
        let in_wake_cb = in_wake.clone();
        let release_wake_cb = release_wake.clone();
        let (first_tx, first_rx) = mpsc::channel();
        let _first_ticket = match schedule_path_driver_on(admission, GIB, move |decision| {
            in_wake_cb.wait();
            release_wake_cb.wait();
            let _ = first_tx.send(decision);
        }) {
            PathSchedule::Queued(ticket) => ticket,
            _ => panic!("expected first waiter to queue"),
        };

        let (second_tx, second_rx) = mpsc::channel();
        let _second_ticket = match schedule_path_driver_on(admission, GIB, move |decision| {
            let _ = second_tx.send(decision);
        }) {
            PathSchedule::Queued(ticket) => ticket,
            _ => panic!("expected second waiter to queue"),
        };

        // Retiring worker 0 wakes waiter 1 and pauses inside waiter 1's wake callback.
        // Waiter 2 must remain registered under the shared admission state so
        // retiring worker 1 immediately wakes waiter 2 without losing the wakeup.
        let w0 = active.pop().unwrap();
        let w1 = active.pop().unwrap();
        let retire_first = std::thread::spawn(move || drop(w0));
        in_wake.wait();

        drop(w1);
        let second_worker = match second_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(PathDecision::Start(worker)) => worker,
            _ => panic!("second waiter lost wakeup while first waiter was mid-wake"),
        };

        release_wake.wait();
        retire_first.join().unwrap();
        let first_worker = match first_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(PathDecision::Start(worker)) => worker,
            _ => panic!("first waiter should deliver its PathWorker"),
        };

        drop(first_worker);
        drop(second_worker);
        drop(active);
        assert!(admission.state.lock().unwrap().path_waiters.is_empty());
    }
}
