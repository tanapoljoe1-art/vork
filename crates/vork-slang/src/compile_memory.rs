//! One process-wide admission budget for Slang children and native driver calls.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Condvar, Mutex, OnceLock},
};

use crate::{
    filesystem::Observations,
    host_memory::{Monitor, child_rss},
};

use vork_limits::compiler::{
    DRIVER_CAMERA_WORKING_SET, DRIVER_CONTROL_WORKING_SET, DRIVER_DEFAULT_WORKING_SET,
    DRIVER_PATH_BYTES_PER_CODE_BYTE, DRIVER_RASTER_BYTES_PER_CODE_BYTE, DRIVER_SECONDARY_WORKING_SET,
    IDLE_COMPILER_RSS_LIMIT, MAX_BACKGROUND_PATH_WORKERS, MEMORY_POLL_INTERVAL, MIB,
    OPTIMIZER_WORKING_SET, PATH_DRIVER_WORKING_SET, SLANG_DEFAULT_WORKING_SET,
    SLANG_REFRACTIVE_WORKING_SET, SLANG_SECONDARY_WORKING_SET, host_memory_reserve,
};
#[cfg(all(target_os = "linux", target_env = "gnu"))]
use vork_limits::compiler::{DRIVER_TRIM_AVAILABLE_THRESHOLD, DRIVER_TRIM_FREE_THRESHOLD};

struct Admission {
    monitor: Option<Monitor>,
    state: Mutex<State>,
    changed: Condvar,
    watchdog: OnceLock<()>,
}

#[derive(Default)]
struct State {
    next: u64,
    running: BTreeMap<u64, Request>,
    idle: BTreeSet<u32>,
    waiting_alone: usize,
    path_workers: usize,
}

struct Request {
    bytes: u64,
    alone: bool,
    floor: u64,
    pid: Option<u32>,
    stopped: Option<Pressure>,
}

impl State {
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
        state: Mutex::default(),
        changed: Condvar::new(),
        watchdog: OnceLock::new(),
    })
}

pub struct Permit {
    id: u64,
    admission: &'static Admission,
    driver: bool,
}

impl Drop for Permit {
    fn drop(&mut self) {
        if self.driver {
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            if self
                .admission
                .monitor
                .as_ref()
                .and_then(Monitor::sample)
                .is_some_and(|sample| sample.available < DRIVER_TRIM_AVAILABLE_THRESHOLD)
            {
                // A driver can return gigabytes to its allocator while leaving
                // those pages resident. Reclaim free arenas before waking Slang.
                // SAFETY: glibc synchronizes the arena summary and trim.
                unsafe {
                    if libc::mallinfo2().fordblks >= DRIVER_TRIM_FREE_THRESHOLD {
                        libc::malloc_trim(0);
                    }
                }
            }
        }
        self.admission
            .state
            .lock()
            .unwrap()
            .running
            .remove(&self.id);
        self.admission.changed.notify_all();
    }
}

fn admit(bytes: u64, alone: bool) -> Permit {
    let admission = admission();
    let mut state = admission.state.lock().unwrap();
    if alone {
        state.waiting_alone += 1;
    }
    let available = loop {
        let available = admission
            .monitor
            .as_ref()
            .and_then(Monitor::sample)
            .map(|s| s.available);
        if state.fits(bytes, alone, available) {
            break available;
        }
        state = admission.changed.wait_timeout(state, MEMORY_POLL_INTERVAL).unwrap().0;
    };
    if alone {
        state.waiting_alone -= 1;
    }
    register(admission, &mut state, bytes, alone, available)
}

fn register(
    admission: &'static Admission,
    state: &mut State,
    bytes: u64,
    alone: bool,
    available: Option<u64>,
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
            stopped: None,
        },
    );
    admission.changed.notify_all();
    Permit {
        id,
        admission,
        driver: false,
    }
}

fn slang_working_set(command: &std::process::Command) -> u64 {
    let mut args = command.get_args();
    let mut entry = None;
    let mut frontend = false;
    let mut refraction = false;
    while let Some(arg) = args.next() {
        if arg == "-entry" {
            entry = args.next().and_then(|arg| arg.to_str());
        }
        frontend |= arg == "-no-codegen";
        refraction |= arg == "-DVORK_RAY_REFRACTION";
    }
    if frontend {
        return SLANG_DEFAULT_WORKING_SET;
    }
    match entry {
        // Racing Car's refractive evaluator reached 15 GiB of anonymous RSS
        // in Slang codegen. Preserve margin even when the source is compact.
        Some("decoupled_programs") if refraction => SLANG_REFRACTIVE_WORKING_SET,
        Some("gi_programs" | "reflections_programs") => SLANG_SECONDARY_WORKING_SET,
        _ => SLANG_DEFAULT_WORKING_SET,
    }
}

pub(crate) fn slang(
    command: &std::process::Command,
    _observations: Option<&Observations>,
    alone: bool,
) -> Permit {
    admit(slang_working_set(command), alone)
}

/// The pinned optimizer peaked at about 1 GiB on a Barbershop callable.
/// Both optimizer uses share the admission gate with Slang and the driver.
pub(crate) fn spirv_optimizer() -> Permit {
    admit(OPTIMIZER_WORKING_SET, false)
}

fn driver_working_set(code_bytes: usize, entry: Option<&str>) -> u64 {
    let raster = (code_bytes as u64).saturating_mul(DRIVER_RASTER_BYTES_PER_CODE_BYTE);
    match entry {
        // Composition and small camera evaluators share this entry name with
        // large refractive evaluators. Scale the reservation for the small
        // modules; retain the Water Draft allowance at 4 MiB and above.
        Some("decoupled_programs") => raster.clamp(DRIVER_DEFAULT_WORKING_SET, DRIVER_CAMERA_WORKING_SET),
        // Metal setup's fixed GI and reflection modules are under 600 KiB.
        // Reserve by source size, keeping the full allowance for large modules.
        // The Metal HAL independently limits the compiler service's memory.
        Some("gi_programs" | "reflections_programs") if cfg!(target_os = "macos") => {
            raster.clamp(DRIVER_DEFAULT_WORKING_SET, DRIVER_SECONDARY_WORKING_SET)
        }
        Some("gi_programs" | "reflections_programs") => DRIVER_SECONDARY_WORKING_SET,
        // Native path builds and depth-only pipelines scale at about
        // 1.5 GiB per MiB of SPIR-V on a 595 L4.
        Some("path_raygen" | "path_material") | None => (code_bytes as u64)
            .saturating_mul(DRIVER_PATH_BYTES_PER_CODE_BYTE)
            .clamp(DRIVER_DEFAULT_WORKING_SET, PATH_DRIVER_WORKING_SET),
        // Classroom's control shaders were part of a 4.4 GiB process-tree
        // peak. Use that envelope for the material-evaluating control passes.
        Some("controls_fs" | "transparent_controls_fs") => DRIVER_CONTROL_WORKING_SET,
        _ => DRIVER_DEFAULT_WORKING_SET,
    }
}

/// Optional path driver work can wait for another exposure. Reserve before
/// spawning its worker, including the native shader module build in the budget.
pub enum PathAdmission {
    Start(PathWorker),
    Retry,
    KeepGeneric,
}

pub fn try_path_driver(working_set: u64) -> PathAdmission {
    let admission = admission();
    let Ok(mut state) = admission.state.try_lock() else { return PathAdmission::Retry };
    let Some(sample) = admission.monitor.as_ref().and_then(Monitor::sample) else {
        return PathAdmission::KeepGeneric;
    };
    let available = sample.available;
    if !state.fits_optional_path(working_set, available) {
        // Competing compiler work can retire before the next exposure. When
        // the scene alone leaves too little room, finish on the generic stage.
        return if state.path_workers == 0 && state.running.is_empty() && state.waiting_alone == 0 {
            PathAdmission::KeepGeneric
        } else {
            PathAdmission::Retry
        };
    }
    let mut permit = register(
        admission,
        &mut state,
        working_set,
        false,
        Some(available),
    );
    permit.driver = true;
    state.path_workers += 1;
    PathAdmission::Start(PathWorker {
        reservation: Some(permit),
    })
}

/// A background stage keeps its worker slot while compiling its input units.
/// Slang and Vulkan already reserve individual compiler calls.
pub struct PathWorker {
    reservation: Option<Permit>,
}

impl PathWorker {
    pub fn use_per_call_admission(&mut self) {
        self.reservation.take();
    }
}

impl Drop for PathWorker {
    fn drop(&mut self) {
        drop(self.reservation.take());
        admission().state.lock().unwrap().path_workers -= 1;
    }
}

/// Reserve for the compiler stage before calling the driver.
pub fn driver(code_bytes: usize, entry: Option<&str>) -> Permit {
    let mut permit = admit(driver_working_set(code_bytes, entry), false);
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
                .get_mut(&self.id)
                .unwrap()
                .pid = Some(pid);
            admission.changed.notify_all();
        }
        ChildWatch(self)
    }

    // Always unregister before reaping the child, so its PID cannot be reused
    // while the watchdog can still address it.
    pub(crate) fn unwatch_child(&self) -> Option<Pressure> {
        let mut state = self.admission.state.lock().unwrap();
        let request = state.running.get_mut(&self.id).unwrap();
        request.pid = None;
        request.stopped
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
        if let Some(sample) = monitor.sample()
            && state.starved(sample.available)
        {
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

    const GIB: u64 = 1024 * MIB;

    #[test]
    fn unnamed_driver_work_reserves_by_code_size() {
        assert_eq!(driver_working_set(4 * 1024, None), 512 * MIB);
        assert_eq!(driver_working_set(MIB as usize, None), 1536 * MIB);
        assert_eq!(driver_working_set(4_233_576, None), PATH_DRIVER_WORKING_SET);
        // Two large pipelines and two smaller ones fit together
        // where the fixed reservation admitted only the first two.
        let mut state = State::default();
        for (id, bytes) in [3_879_116usize, 4_233_576].into_iter().enumerate() {
            state.running.insert(id as u64, Request { bytes: driver_working_set(bytes, None), alone: false,
                floor: GIB, pid: None, stopped: None });
        }
        let ordinary = driver_working_set(650_000, None);
        assert!(state.fits(2 * ordinary, false, Some(20 * GIB)));
    }

    #[test]
    fn small_camera_modules_can_compile_together() {
        let entry = Some("decoupled_programs");
        let compose = driver_working_set(512 * 1024, entry);
        let evaluator = driver_working_set(2 * MIB as usize, entry);
        let water = driver_working_set(5 * MIB as usize, entry);
        let mut state = State::default();
        state.running.insert(
            0,
            Request {
                bytes: evaluator,
                alone: false,
                floor: 2 * GIB,
                pid: None,
                stopped: None,
            },
        );
        assert!(state.fits(compose + evaluator, false, Some(30 * GIB)));
        assert_eq!(water, 16 * GIB);
        state.running.get_mut(&0).unwrap().bytes = water;
        assert!(!state.fits(water, false, Some(30 * GIB)));
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn small_metal_hit_modules_can_compile_together() {
        let gi = driver_working_set(587_059, Some("gi_programs"));
        let reflections = driver_working_set(580_550, Some("reflections_programs"));
        let mut state = State::default();
        state.running.insert(0, Request {
            bytes: gi,
            alone: false,
            floor: 0,
            pid: None,
            stopped: None,
        });
        assert!(state.fits(reflections, false, Some(6 * GIB)));
        assert_eq!(driver_working_set(2 * MIB as usize, Some("gi_programs")), 6 * GIB);
        assert_eq!(driver_working_set(2 * MIB as usize, Some("reflections_programs")), 6 * GIB);
    }

    #[test]
    fn shares_headroom_and_preserves_small_job_concurrency() {
        let mut state = State::default();
        for i in 0..8 {
            assert!(state.fits(512 * MIB, false, Some(25 * GIB)));
            state.running.insert(
                i,
                Request {
                    bytes: 512 * MIB,
                    alone: false,
                    floor: 2 * GIB,
                    pid: None,
                    stopped: None,
                },
            );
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
            state.running.insert(
                id,
                Request {
                    bytes: PATH_DRIVER_WORKING_SET,
                    alone: false,
                    floor: GIB,
                    pid: None,
                    stopped: None,
                },
            );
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
        let request = || Request {
            bytes: 512 * MIB,
            alone: false,
            floor: host_memory_reserve(0),
            pid: None,
            stopped: None,
        };
        assert!(state.fits(512 * MIB, false, Some(0)));
        state.running.insert(0, request());
        assert!(!state.fits(512 * MIB, false, Some(0)));
        assert!(!state.can_stop_active());
        state.running.insert(1, request());
        assert!(state.can_stop_active());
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
                    stopped: None,
                },
            );
            // Linux may stop a solitary compiler, so only real pressure may do so.
            assert!(state.can_stop_active());
            assert!(!state.starved(available.unwrap()));
            assert!(state.starved(4 * GIB - 3968 * MIB));
        }
    }
}
