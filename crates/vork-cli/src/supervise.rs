//! The CLI parent owns the journal and classifies native worker exits.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod lifetime;
use anyhow::{Context, Result};
use std::{
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio},
};
use vork_render::failure::PipelineFailure;

pub const JOURNAL: &str = "VORK_COMPILE_JOURNAL";

pub struct Journal {
    dir: tempfile::TempDir,
    #[cfg(windows)]
    _job: std::os::windows::io::OwnedHandle,
}

impl Journal {
    pub fn new() -> Result<Self> {
        #[cfg(target_os = "macos")]
        let dir = lifetime::journal()?;
        #[cfg(not(target_os = "macos"))]
        let dir = tempfile::Builder::new().prefix("vork-compile-").tempdir()?;
        Ok(Self {
            #[cfg(windows)]
            _job: lifetime::create(dir.path())?,
            dir,
        })
    }

    pub fn path(&self) -> &Path {
        self.dir.path()
    }

    pub fn command(&self) -> Result<Command> {
        let mut command = Command::new(std::env::current_exe()?);
        command.env(JOURNAL, self.path());
        #[cfg(target_os = "macos")]
        {
            command.env("VORK_SUPERVISOR_PID", std::process::id().to_string());
            // The journal outlives a crashed worker and is removed by its supervisor.
            command.env("VORK_METAL_ARCHIVE_DIR", self.path());
        }
        #[cfg(target_os = "linux")]
        tie_to_parent(&mut command);
        Ok(command)
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn tie_to_parent(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    let parent = std::process::id() as libc::pid_t;
    // Release the device if the client kills the parent, including between
    // fork and prctl.
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() != parent {
                libc::_exit(1);
            }
            Ok(())
        });
    }
}

pub fn events(diagnostics: bool) -> Result<vork_slang::progress::Events> {
    let Some(path) = std::env::var_os(JOURNAL) else {
        return Ok(vork_slang::progress::events(diagnostics));
    };
    Ok(vork_slang::progress::journal(path.into(), diagnostics))
}

fn abnormal_exit(status: ExitStatus) -> bool {
    #[cfg(windows)]
    {
        // Native exceptions return an NTSTATUS rather than a CLI exit code.
        status
            .code()
            .is_some_and(|code| crate::setup::windows_abnormal_status(code as u32))
    }
    #[cfg(not(windows))]
    {
        status.code().is_none()
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Operation {
    Setup,
    Render,
    Session,
}

impl Operation {
    fn description(self) -> &'static str {
        match self {
            Self::Setup => "Shader warmup",
            Self::Render => "Render worker",
            Self::Session => "Session worker",
        }
    }
}

/// Return the native compile error while leaving ordinary CLI status codes alone.
pub fn check(status: ExitStatus, path: &Path, operation: Operation) -> Result<ExitStatus> {
    if !abnormal_exit(status) {
        return Ok(status);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if matches!(
            status.signal(),
            Some(libc::SIGINT | libc::SIGTERM | libc::SIGHUP)
        ) {
            return Ok(status);
        }
    }
    let mut active = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with("active-")
            && let Ok(bytes) = std::fs::read(entry.path())
            && let Ok(event) = serde_json::from_slice::<CreationEvent>(&bytes)
        {
            active.push(event);
        }
    }
    if active.iter().any(|event| event.kind == "pipeline") {
        active.retain(|event| event.kind == "pipeline");
    }
    let mut in_flight: Vec<_> = active
        .iter()
        .map(|event| format!("{} {:?}", event.kind, event.label))
        .collect();
    in_flight.sort();
    let adapter = std::fs::read_to_string(path.join("adapter"))
        .unwrap_or_else(|_| "unknown adapter (driver unavailable)".into());
    // A worker that dies outside a journaled creation (a driver thread, the video
    // encoder, a background cache save) is reported the same way, never as a bare
    // signal status: the user sees which worker stopped, on which adapter, and how.
    let stage = if in_flight.is_empty() {
        String::new()
    } else {
        format!(
            " In flight when the worker stopped: {}.",
            in_flight.join(", ")
        )
    };
    // macOS writes the crashing thread's backtrace there; it is what a bug report needs.
    let report = if cfg!(target_os = "macos") {
        " The crash report is in ~/Library/Logs/DiagnosticReports."
    } else {
        ""
    };
    let operation = operation.description();
    let message = format!(
        "{operation} failed on {adapter} ({status}).{stage}{report} Completed cache entries are retained."
    );
    // Exit status identifies no deterministic recipe failure. A later render may retry.
    Err(PipelineFailure::error(message))
}

#[derive(serde::Deserialize)]
struct CreationEvent {
    kind: String,
    label: String,
}

/// Exit 4 is shared by several errors. Only the explicit terminal marker
/// can prevent the session supervisor from replacing a disappeared worker.
const TERMINAL: &str = "session-gpu-lost";

pub fn record_terminal(reason: &str) {
    if let Some(journal) = std::env::var_os(JOURNAL) {
        let path = std::path::PathBuf::from(journal);
        let pending = path.join("session-gpu-lost.pending");
        if let Err(error) = std::fs::write(&pending, reason)
            .and_then(|_| std::fs::rename(pending, path.join(TERMINAL)))
        {
            let _ = writeln!(std::io::stderr(), "could not record terminal GPU loss: {error}");
        }
    }
}

pub fn worker() -> bool {
    std::env::var_os(JOURNAL).is_some()
}

pub fn render() -> Result<()> {
    let journal = Journal::new()?;
    let mut command = journal.command()?;
    command.args(std::env::args_os().skip(1));
    #[cfg(windows)]
    crate::interrupt::install()?;
    let status = command.status().context("run render worker")?;
    let status = check(status, journal.path(), Operation::Render)?;
    if !status.success() {
        drop(journal);
        std::process::exit(exit_code(status));
    }
    if let Err(error) = crate::setup::start_catalogue(journal.path()) {
        eprintln!("Could not start background shader setup: {error:#}");
    }
    Ok(())
}

pub fn exit_code(status: ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        status
            .code()
            .unwrap_or_else(|| 128 + status.signal().unwrap_or(0))
    }
    #[cfg(not(unix))]
    status.code().unwrap_or(4)
}

// One byte in the private worker journal carries the active render's stop
// signal across the process boundary. Only the supervisor writes it, and
// resets it only after retiring the preceding exchange.
pub struct SessionStop(memmap2::MmapMut);

impl SessionStop {
    pub(crate) fn map(path: &Path, create: bool) -> Result<Self> {
        let file = std::fs::OpenOptions::new().read(true).write(true).create_new(create)
            .open(path.join("render-stop"))?;
        if create { file.set_len(1)?; }
        anyhow::ensure!(file.metadata()?.len() == 1, "invalid render stop mapping");
        // SAFETY: the private journal owns this fixed-size file for the
        // worker's lifetime. Both processes access its byte only atomically.
        Ok(Self(unsafe { memmap2::MmapMut::map_mut(&file)? }))
    }
    fn flag(&self) -> &std::sync::atomic::AtomicU8 {
        // SAFETY: the writable mapping covers a byte aligned for AtomicU8.
        unsafe { std::sync::atomic::AtomicU8::from_ptr(self.0.as_ptr().cast_mut()) }
    }
    pub fn set(&self, stop: bool) {
        self.flag().store(u8::from(stop), std::sync::atomic::Ordering::Relaxed);
    }
    pub fn for_worker() -> Result<Option<std::sync::Arc<Self>>> {
        std::env::var_os("VORK_SESSION_STOP_DIR").map(|dir| Self::map(Path::new(&dir), false)
            .map(std::sync::Arc::new)).transpose()
    }
}
impl vork_render::shot::StopSignal for SessionStop {
    fn superseding(&self) -> bool { true }
    fn requested(&self) -> bool {
        self.flag().load(std::sync::atomic::Ordering::Relaxed) != 0
    }
}

pub struct SessionWorker {
    pub stop: std::sync::Arc<SessionStop>,
    journal: Journal,
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
    reply: String,
}

impl SessionWorker {
    pub fn spawn() -> Result<Self> {
        let journal = Journal::new()?;
        let mut command = journal.command()?;
        let stop = std::sync::Arc::new(SessionStop::map(journal.path(), true)?);
        command.env("VORK_SESSION_STOP_DIR", journal.path());
        command.args(std::env::args_os().skip(1));
        command.stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut child = command.spawn().context("start session worker")?;
        let input = child.stdin.take();
        let output = BufReader::new(child.stdout.take().unwrap());
        Ok(Self {
            stop,
            journal,
            child,
            input,
            output,
            reply: String::new(),
        })
    }

    pub fn exchange(&mut self, request: &str) -> Result<(serde_json::Value, Vec<u8>)> {
        let sent = self.input.as_mut().unwrap().write_all(request.as_bytes());
        if let Err(error) = sent
            && error.kind() != std::io::ErrorKind::BrokenPipe
        {
            return Err(error).context("send session request to worker");
        }
        self.reply.clear();
        if self
            .output
            .read_line(&mut self.reply)
            .context("read worker reply")?
            != 0
        {
            let reply = vork_scene::diagnostics::read_value(self.reply.as_bytes()).context("decode worker reply")?;
            // Binary replies (RGBA8, then object IDs) follow the line.
            let len = usize::try_from(reply["result"]["pixels"]["bytes"].as_u64().unwrap_or(0)
                + reply["result"]["object_index"]["bytes"].as_u64().unwrap_or(0))?;
            let mut pixels = vec![0; len];
            self.output.read_exact(&mut pixels).context("read worker pixels")?;
            if let Err(error) = crate::setup::start_catalogue(self.journal.path()) {
                eprintln!("Could not start background shader setup: {error:#}");
            }
            return Ok((reply, pixels));
        }
        let status = self.child.wait().context("reap session worker")?;
        check(status, self.journal.path(), Operation::Session)?;
        Err(anyhow::anyhow!(
            "Session worker exited before replying ({status})"
        ))
    }

    pub fn terminal_reason(&self) -> Option<String> {
        std::fs::read_to_string(self.journal.path().join(TERMINAL)).ok()
    }

    pub fn reap_terminal(mut self) -> Result<()> {
        drop(self.input.take());
        self.child.wait().context("reap session worker after GPU loss")?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        drop(self.input.take());
        let status = self.child.wait().context("reap session worker")?;
        let status = check(status, self.journal.path(), Operation::Session)?;
        if self.terminal_reason().is_some() {
            return Err(vork_render::failure::GpuLost.into());
        }
        anyhow::ensure!(status.success(), "Session worker exited with {status}");
        Ok(())
    }
}

impl Drop for SessionWorker {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn failed_warmup_is_a_device_error_with_driver_and_active_pipeline() -> Result<()> {
        let journal = Journal::new()?;
        let path = journal.path();
        std::fs::write(
            path.join("adapter"),
            "Test adapter (Vulkan, vendor 0x1002, driver Test driver, version 25.2.8)",
        )?;
        std::fs::write(
            path.join("active-1"),
            r#"{"kind":"pipeline","label":"path raygen"}"#,
        )?;
        for (stop, expected_code) in [
            ("kill -SEGV $$", None),
            ("exit 5", Some(5)),
            ("exit 7", Some(7)),
        ] {
            let mut worker = Command::new("sh");
            worker.args(["-c", &format!("ulimit -c 0; {stop}")]);
            let result = check(worker.status()?, path, Operation::Setup);
            if let Some(code) = expected_code {
                assert_eq!(result?.code(), Some(code));
                continue;
            }
            let error = result.unwrap_err();
            assert_eq!(vork_render::failure::exit_code(&error), 4);
            let message = format!("{error:#}");
            for detail in [
                "Test adapter",
                "0x1002",
                "Test driver",
                "25.2.8",
                "path raygen",
            ] {
                assert!(message.contains(detail), "{message}");
            }
            assert!(!message.contains("finished stage"), "{message}");
        }
        Ok(())
    }

    /// Public issue 29: a render worker that crashed with no creation in flight
    /// exited 139 with nothing printed.
    #[test]
    fn render_worker_signal_without_active_creation_is_reported() -> Result<()> {
        use std::os::unix::process::{CommandExt, ExitStatusExt};

        let journal = Journal::new()?;
        let path = journal.path();
        std::fs::write(path.join("adapter"), "\"Apple M5\" (Metal, vendor 0x0000)")?;
        let mut worker = Command::new("sh");
        worker.args(["-c", "ulimit -c 0; kill -SEGV $$"]);
        let error = check(worker.status()?, path, Operation::Render).unwrap_err();
        assert_eq!(vork_render::failure::exit_code(&error), 4);
        let message = format!("{error:#}");
        for detail in ["Render worker failed", "Apple M5", "SIGSEGV"] {
            assert!(message.contains(detail), "{message}");
        }
        assert!(!message.contains("In flight"), "{message}");
        // An interrupted render keeps its signal status.
        let mut worker = Command::new("sh");
        worker.args(["-c", "kill -INT $$"]);
        // Detached shell jobs can inherit SIG_IGN for these signals. Restore
        // the defaults in the child before exec, where sh would inherit them.
        unsafe {
            worker.pre_exec(|| {
                for signal in [libc::SIGINT, libc::SIGQUIT] {
                    if libc::signal(signal, libc::SIG_DFL) == libc::SIG_ERR {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }
        let status = check(worker.status()?, path, Operation::Render)?;
        assert_eq!(status.signal(), Some(libc::SIGINT));
        Ok(())
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn killing_supervisor_releases_worker() -> Result<()> {
        const NAME: &str = "supervise::lifecycle_tests::killing_supervisor_releases_worker";
        const ROLE: &str = "VORK_TEST_SUPERVISOR_ROLE";
        match std::env::var(ROLE).as_deref() {
            Ok("parent") => {
                let journal = Journal::new()?;
                journal
                    .command()?
                    .args(["--exact", NAME, "--nocapture"])
                    .env(ROLE, "worker")
                    .status()?;
                return Ok(());
            }
            Ok("worker") => {
                #[cfg(any(windows, target_os = "macos"))]
                lifetime::bind()?;
                println!("worker ready");
                // The supervisor and worker both hold stdout. Only worker death can
                // deliver EOF to the test once the supervisor has been reaped.
                std::thread::sleep(Duration::from_secs(20));
                return Ok(());
            }
            _ => {}
        }
        let temp = tempfile::tempdir()?;
        let mut parent = Command::new(std::env::current_exe()?)
            .args(["--exact", NAME, "--nocapture"])
            .env(ROLE, "parent")
            .env("TMPDIR", temp.path())
            .env("TMP", temp.path())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut output = BufReader::new(parent.stdout.take().unwrap());
        let mut line = String::new();
        while !line.contains("worker ready") {
            line.clear();
            anyhow::ensure!(
                output.read_line(&mut line)? > 0,
                "worker exited before startup"
            );
        }
        parent.kill()?;
        parent.wait()?;
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = std::io::copy(&mut output, &mut std::io::sink());
            let _ = send.send(result);
        });
        receive.recv_timeout(Duration::from_secs(5))??;
        Ok(())
    }

}
