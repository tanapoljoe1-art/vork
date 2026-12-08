//! Native driver calls cannot be cancelled in-process. Supervise required checks
//! separately from the shader warmup time limit; cache entries publish atomically.
use anyhow::{Context, Result};
use std::{fs::File, io::{BufRead, BufReader}, path::Path, process::{Child, ExitStatus}, thread, time::{Duration, Instant}};
use crate::supervise::{self, JOURNAL, Operation};
use vork_limits::{SETUP_STAGE_TIMEOUT, SETUP_SUPERVISOR_POLL};

const WARMING: &str = "warming shaders";

static CACHE_WARNING: std::sync::Once = std::sync::Once::new();

pub fn report_cache_failure(entry: &Path, reason: &str) {
    CACHE_WARNING.call_once(|| {
        eprintln!("Warning: setup could not persist cache entry {} ({reason}). Check free space, write permissions and VORK_CACHE_BYTES, or point VORK_CACHE_DIR to a writable filesystem. Missing shaders will compile on demand.", entry.display());
    });
}

pub fn warmup_cache_incomplete() -> bool {
    CACHE_WARNING.is_completed()
}

pub fn stage(name: &str) -> Result<()> {
    if let Some(path) = std::env::var_os(JOURNAL) {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(std::path::PathBuf::from(path).join("setup"))?;
        writeln!(file, "setup: {name}").context("report setup stage")?;
    }
    Ok(())
}

pub fn bounded(all: bool, skip_warmup: bool, verbose: bool, gpu: Option<vork_render::GpuSelection>, stages: &[u32]) -> Result<()> {
    let unbounded = all || vork_render::selected_gpu().context(vork_render::failure::FailureKind::Device)? == Some(vork_render::GpuSelection::Cpu);
    // Metal verifies its published archive after both pipeline families finish.
    // Hold the cache's setup lock from before seed admission through verification.
    // Queue outside the worker so contention does not consume its stage budget.
    #[cfg(target_os = "macos")]
    let _archive_setup = if vork_render::disk_cache::disk_cache_enabled() {
        Some(crate::setup_component::lock_install(&vork_render::disk_cache::cache_root().join("pipelines"))?)
    } else {
        None
    };
    let journal = supervise::Journal::new()?;
    let mut command = journal.command()?;
    command.args(["setup", "--warmup-worker"]);
    if let Some(index) = gpu { command.args(["--gpu", &index.to_string()]); }
    if all { command.arg("--all"); }
    if verbose { command.arg("--verbose"); }
    if skip_warmup { command.arg("--skip-warmup"); }
    for mode in stages { command.args(["--path-stage", &mode.to_string()]); }
    let mut child = command.spawn().context("start setup checks")?;
    let defer_checks = !all && !skip_warmup && stages.is_empty();
    let outcome = wait_bounded(&mut child, &journal.path().join("setup"), SETUP_STAGE_TIMEOUT, unbounded)?;
    let (status, deadline) = match outcome {
        SetupOutcome::Exited(status) => (Some(status), None),
        SetupOutcome::Deadline(stage) => (None, Some(stage)),
    };
    let result = status.map(|status| supervise::check(status, journal.path(), Operation::Setup)).transpose()?;
    let capped = deadline.as_ref().is_some_and(|stage| stage == WARMING || defer_checks);
    if let Some(path) = std::env::var_os("VORK_SETUP_RECEIPT") {
        let denoiser = match std::fs::read_to_string(journal.path().join("gpu-denoiser")) {
            Ok(value) => Some(value.parse::<bool>()?),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        let receipt = serde_json::json!({
            "completed": result.is_some_and(|status| status.success()) && !journal.path().join("warmup-cache-incomplete").try_exists()?,
            "timed_out": deadline.is_some(), "warmup_capped": capped, "gpu_denoiser": denoiser,
        });
        std::fs::write(path, receipt.to_string())?;
    }
    if let Some(stage) = deadline.filter(|_| !capped) {
        anyhow::bail!("setup timed out while {stage} ({} s limit)", SETUP_STAGE_TIMEOUT.as_secs_f64());
    }
    if result.is_none() {
        output!("Setup stopped at its time limit. The rest will be prepared the first time it's needed.");
    }
    if let Some(status) = result.filter(|status| !status.success()) {
        // Preserve the worker’s diagnostic and typed CLI failure code.
        drop(journal);
        std::process::exit(supervise::exit_code(status));
    }
    Ok(())
}

#[derive(Debug)]
enum SetupOutcome { Exited(ExitStatus), Deadline(String) }

fn wait_bounded(child: &mut Child, path: &Path, budget: Duration, all: bool) -> Result<SetupOutcome> {
    let mut start = Instant::now();
    let mut stage = "starting setup checks".to_owned();
    loop {
        if let Some(status) = child.try_wait()? { return Ok(SetupOutcome::Exited(status)); }
        // The journal is small until warmup starts. Stop reading after that phase begins.
        if stage != WARMING && let Ok(file) = File::open(path) {
            let mut next = None;
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                if let Some(phase) = line.strip_prefix("setup: ") {
                    next = Some(phase.to_owned());
                    if phase == WARMING { break; }
                }
            }
            if let Some(next) = next.filter(|next| *next != stage) {
                stage = next;
                start = Instant::now();
            }
        }
        if !(all && stage == WARMING) && start.elapsed() >= budget {
            if let Some(status) = stop_at_deadline(child).context("stop setup at its time limit")? {
                return Ok(SetupOutcome::Exited(status));
            }
            return Ok(SetupOutcome::Deadline(stage));
        }
        thread::sleep(SETUP_SUPERVISOR_POLL);
    }
}

#[cfg(unix)]
fn stop_at_deadline(child: &mut Child) -> std::io::Result<Option<ExitStatus>> {
    use std::os::unix::process::ExitStatusExt;

    child.kill()?;
    let status = child.wait()?;
    // The worker may have exited between try_wait and kill.
    Ok((status.signal() != Some(9)).then_some(status))
}

// CLI exits are u8. Reserve an out-of-band code for supervisor termination.
#[cfg(any(windows, test))]
const WINDOWS_TIMEOUT_EXIT: u32 = 0x2000_0001;

#[cfg(any(windows, test))]
fn windows_deadline_status(code: u32) -> bool {
    code == WINDOWS_TIMEOUT_EXIT
}

#[cfg(any(windows, test))]
pub(crate) fn windows_abnormal_status(code: u32) -> bool {
    !windows_deadline_status(code) && code > u32::from(u8::MAX)
}

#[cfg(windows)]
fn stop_at_deadline(child: &mut Child) -> std::io::Result<Option<ExitStatus>> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::Threading::TerminateProcess;

    // SAFETY: Child owns the process handle throughout the call.
    if unsafe { TerminateProcess(child.as_raw_handle(), WINDOWS_TIMEOUT_EXIT) } == 0 {
        let error = std::io::Error::last_os_error();
        return child.try_wait()?.map(Some).ok_or(error);
    }
    let status = child.wait()?;
    Ok((!status.code().is_some_and(|code| windows_deadline_status(code as u32))).then_some(status))
}

#[cfg(test)]
#[test]
fn only_supervisor_termination_is_a_windows_deferral() {
    assert!(windows_deadline_status(WINDOWS_TIMEOUT_EXIT));
    for code in [0, 4, 5, 7, 255, WINDOWS_TIMEOUT_EXIT] {
        assert!(!windows_abnormal_status(code));
    }
    for code in [256, 0x8000_0003, 0xc000_0005] {
        assert!(windows_abnormal_status(code));
    }
    for code in [0, 4, 5, 7, 0x8000_0003, 0xc000_0005] {
        assert!(!windows_deadline_status(code));
    }
}

#[cfg(all(test,unix))]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn another_background_worker_defers_to_the_active_catalogue() -> Result<()> {
        let root = tempfile::tempdir()?;
        let cache = root.path().join("driver.entry");
        let owner = File::create(cache.with_extension("setup-lock"))?;
        owner.lock()?;
        continue_catalogue(&cache)
    }

    #[test]
    fn plain_setup_defers_at_any_stage() -> Result<()> {
        let path = std::env::temp_dir().join(format!("vork-setup-test-{}",std::process::id()));
        for stage in ["checking FFmpeg", "opening GPU", "checking tools", WARMING] {
            std::fs::write(&path,format!("setup: {stage}\n"))?;
            let mut slow = Command::new("sh").args(["-c","exec sleep 30"]).spawn()?;
            let result = wait_bounded(&mut slow,&path,Duration::from_millis(5),false);
            assert!(matches!(result?, SetupOutcome::Deadline(actual) if actual == stage));
            assert!(slow.try_wait()?.is_some());
        }
        let mut failed = Command::new("sh").args(["-c","exit 7"]).spawn()?;
        assert!(matches!(wait_bounded(&mut failed,&path,Duration::from_secs(5),false)?, SetupOutcome::Exited(status) if status.code() == Some(7)));
        std::fs::remove_file(path)?;
        Ok(())
    }
}

pub(crate) fn request_catalogue(cache: &Path) -> Result<()> {
    let Some(journal) = std::env::var_os(JOURNAL) else { return Ok(()); };
    let request = (cache, vork_render::selected_gpu()?.map(|gpu| gpu.to_string()));
    std::fs::write(std::path::Path::new(&journal).join("catalogue"), serde_json::to_vec(&request)?)?;
    Ok(())
}

pub(crate) fn start_catalogue(journal: &Path) -> Result<()> {
    use std::process::{Command, Stdio};
    let path = journal.join("catalogue");
    let request = match std::fs::read(&path) {
        Ok(data) => data,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    std::fs::remove_file(path)?;
    let (cache, gpu): (std::path::PathBuf, Option<String>) = serde_json::from_slice(&request)?;
    let log_path = cache.with_extension("setup-log");
    let log = std::fs::OpenOptions::new().create(true).append(true).open(&log_path)?;
    let mut command = Command::new(std::env::current_exe()?);
    command.arg("continue-shader-setup").arg(cache);
    if let Some(gpu) = gpu { command.arg("--gpu").arg(gpu); }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log).spawn()?;
    eprintln!("Shader setup continues in the background. Progress: {}", log_path.display());
    // A session can outlive the compiler. Reap it and surface failures there.
    thread::spawn(move || match child.wait() {
        Ok(status) if status.success() => {}
        Ok(status) => eprintln!("Background shader setup exited with {status}. See {}", log_path.display()),
        Err(error) => eprintln!("Could not collect background shader setup: {error}"),
    });
    Ok(())
}

fn catalogue_lock(cache: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new().create(true).truncate(false).write(true)
        .open(cache.with_extension("setup-lock"))
}

pub(crate) fn install_catalogue(mut renderer: vork_render::Renderer, tier: vork_render::SetupTier) -> Result<()> {
    let Some(cache) = renderer.native_catalogue_cache() else { return renderer.install_setup(tier); };
    let lock = catalogue_lock(cache)?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => {
            // The ordinary setup supervisor still owns the deadline. Reopen
            // after the active compiler publishes its last cache generation.
            drop(renderer);
            eprintln!("Shader setup is already running on this GPU; waiting for its cache");
            lock.lock()?;
            renderer = vork_render::Renderer::new_for_setup(None)?;
            if matches!(tier, vork_render::SetupTier::Common) && renderer.native_catalogue_cache().is_none() {
                return Ok(());
            }
        }
        Err(std::fs::TryLockError::Error(error)) => return Err(error.into()),
    }
    renderer.install_setup(tier)
}

pub(crate) fn continue_catalogue(cache: &Path) -> Result<()> {
    let lock = catalogue_lock(cache)?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => return Ok(()),
        Err(std::fs::TryLockError::Error(error)) => return Err(error.into()),
    }
    #[cfg(target_os = "linux")]
    {
        // Vulkan and Slang create their own compiler threads. Give their
        // common ancestor one idle-priority CPU before either pool exists.
        unsafe {
            let cpu = libc::sched_getcpu();
            if (0..libc::CPU_SETSIZE).contains(&cpu) {
                let mut affinity: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_SET(cpu as usize, &mut affinity);
                if libc::sched_setaffinity(0, std::mem::size_of_val(&affinity), &affinity) != 0 {
                    eprintln!("Could not limit background shader setup to one CPU: {}", std::io::Error::last_os_error());
                }
            }
            if libc::sched_setscheduler(0, libc::SCHED_IDLE, &libc::sched_param { sched_priority: 0 }) != 0 {
                eprintln!("Idle scheduling unavailable for background shader setup: {}", std::io::Error::last_os_error());
                libc::nice(10);
            }
        }
    }
    let progress = crate::progress::Monitor::start(vork_slang::progress::Phase::Setup("background shader setup"));
    let renderer = vork_render::Renderer::new_for_setup(None)?;
    let Some(pending) = renderer.native_catalogue_cache() else { progress.finish(); return Ok(()); };
    anyhow::ensure!(pending == cache, "background device cache differs from the rendered device");
    eprintln!("Warming common shader catalogue");
    renderer.continue_native_catalogue()?;
    progress.finish();
    eprintln!("Common shader catalogue ready");
    Ok(())
}
