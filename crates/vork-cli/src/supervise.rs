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
    let path = std::path::PathBuf::from(path);
    #[cfg(target_os = "linux")]
    linux_crash::install(&path);
    Ok(vork_slang::progress::journal(path, diagnostics))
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
        " The crash report is in ~/Library/Logs/DiagnosticReports.".to_string()
    } else if let Some(detail) = format_crash_report(path) {
        format!(" Crash detail: {detail}.")
    } else {
        String::new()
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

const CRASH_TRACE: &str = "crash-trace";
const CRASH_MAPS: &str = "crash-maps";

struct MapEntry<'a> {
    start: u64,
    end: u64,
    offset: u64,
    name: &'a str,
}

fn parse_proc_maps(text: &str) -> Vec<MapEntry<'_>> {
    let mut entries = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(range) = fields.next() else { continue };
        let Some(_perms) = fields.next() else { continue };
        let Some(offset) = fields.next() else { continue };
        let Some(_dev) = fields.next() else { continue };
        let Some(_inode) = fields.next() else { continue };
        let Some((start, end)) = range.split_once('-') else { continue };
        let (Ok(start), Ok(end), Ok(offset)) = (
            u64::from_str_radix(start, 16),
            u64::from_str_radix(end, 16),
            u64::from_str_radix(offset, 16),
        ) else {
            continue;
        };
        let Some(path) = fields.next() else { continue };
        let name = path.rsplit('/').next().unwrap_or(path);
        entries.push(MapEntry { start, end, offset, name });
    }
    entries
}

fn format_crash_address(addr: u64, maps: &[MapEntry<'_>]) -> String {
    if let Some(entry) = maps.iter().find(|entry| addr >= entry.start && addr < entry.end) {
        let file_offset = (addr - entry.start).saturating_add(entry.offset);
        format!("{}+0x{file_offset:x}", entry.name)
    } else {
        format!("0x{addr:x}")
    }
}

fn format_crash_report_text(trace: &str, maps_text: Option<&str>) -> Option<String> {
    let mut si_code: Option<i64> = None;
    let mut si_addr: Option<u64> = None;
    let mut pc: Option<u64> = None;
    let mut lr: Option<u64> = None;
    for line in trace.lines() {
        if let Some(val) = line.strip_prefix("si_code=") {
            si_code = val.trim().parse().ok();
        } else if let Some(val) = line.strip_prefix("si_addr=0x") {
            si_addr = u64::from_str_radix(val.trim(), 16).ok();
        } else if let Some(val) = line.strip_prefix("pc=0x") {
            pc = u64::from_str_radix(val.trim(), 16).ok().filter(|&v| v != 0);
        } else if let Some(val) = line.strip_prefix("lr=0x") {
            lr = u64::from_str_radix(val.trim(), 16).ok().filter(|&v| v != 0);
        }
    }
    if si_code.is_none() && si_addr.is_none() && pc.is_none() && lr.is_none() {
        return None;
    }
    let maps = maps_text.map(parse_proc_maps).unwrap_or_default();
    let mut parts = Vec::new();
    if let Some(code) = si_code {
        parts.push(format!("si_code={code}"));
    }
    if let Some(addr) = si_addr {
        parts.push(format!("si_addr=0x{addr:x}"));
    }
    if let Some(pc) = pc {
        parts.push(format!("fault={}", format_crash_address(pc, &maps)));
    }
    if let Some(lr) = lr {
        parts.push(format!("lr={}", format_crash_address(lr, &maps)));
    }
    (!parts.is_empty()).then(|| parts.join(" "))
}

fn format_crash_report(journal: &Path) -> Option<String> {
    let trace = std::fs::read_to_string(journal.join(CRASH_TRACE)).ok()?;
    let maps = std::fs::read_to_string(journal.join(CRASH_MAPS)).ok();
    format_crash_report_text(&trace, maps.as_deref())
}

#[cfg(target_os = "linux")]
mod linux_crash {
    use super::{CRASH_MAPS, CRASH_TRACE};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};

    const PATH_CAP: usize = 4096;
    const MAX_MAPS_BYTES: usize = 2 * 1024 * 1024;
    const ALTSTACK_BYTES: usize = 64 * 1024;

    struct CrashPaths {
        trace: [u8; PATH_CAP],
        maps: [u8; PATH_CAP],
    }

    static PATHS: OnceLock<CrashPaths> = OnceLock::new();
    static ACTIVE: AtomicBool = AtomicBool::new(false);

    fn encode_c_path(path: &Path) -> Option<[u8; PATH_CAP]> {
        let bytes = path.as_os_str().as_bytes();
        if bytes.is_empty() || bytes.len() >= PATH_CAP || bytes.contains(&0) {
            return None;
        }
        let mut buf = [0u8; PATH_CAP];
        buf[..bytes.len()].copy_from_slice(bytes);
        Some(buf)
    }

    struct StackBuf<const N: usize> {
        buf: [u8; N],
        len: usize,
    }

    impl<const N: usize> StackBuf<N> {
        const fn new() -> Self {
            Self { buf: [0; N], len: 0 }
        }

        fn push_bytes(&mut self, bytes: &[u8]) {
            let avail = N.saturating_sub(self.len);
            let count = bytes.len().min(avail);
            self.buf[self.len..self.len + count].copy_from_slice(&bytes[..count]);
            self.len += count;
        }

        fn push_i64(&mut self, mut value: i64) {
            if value < 0 {
                self.push_bytes(b"-");
                // Handle i64::MIN without overflowing negation.
                self.push_u64(value.unsigned_abs());
                return;
            }
            if value == 0 {
                self.push_bytes(b"0");
                return;
            }
            let mut tmp = [0u8; 20];
            let mut i = tmp.len();
            while value > 0 {
                i -= 1;
                tmp[i] = b'0' + (value % 10) as u8;
                value /= 10;
            }
            self.push_bytes(&tmp[i..]);
        }

        fn push_u64(&mut self, mut value: u64) {
            if value == 0 {
                self.push_bytes(b"0");
                return;
            }
            let mut tmp = [0u8; 20];
            let mut i = tmp.len();
            while value > 0 {
                i -= 1;
                tmp[i] = b'0' + (value % 10) as u8;
                value /= 10;
            }
            self.push_bytes(&tmp[i..]);
        }

        fn push_hex(&mut self, mut value: u64) {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            self.push_bytes(b"0x");
            if value == 0 {
                self.push_bytes(b"0");
                return;
            }
            let mut tmp = [0u8; 16];
            let mut i = tmp.len();
            while value > 0 {
                i -= 1;
                tmp[i] = HEX[(value & 0xf) as usize];
                value >>= 4;
            }
            self.push_bytes(&tmp[i..]);
        }

        fn as_slice(&self) -> &[u8] {
            &self.buf[..self.len]
        }
    }

    unsafe fn write_all_fd(fd: libc::c_int, mut data: &[u8]) {
        while !data.is_empty() {
            let written = unsafe { libc::write(fd, data.as_ptr().cast(), data.len()) };
            if written <= 0 {
                break;
            }
            data = &data[written as usize..];
        }
    }

    struct Registers {
        pc: u64,
        sp: u64,
        fp: u64,
        lr: u64,
    }

    unsafe fn extract_registers(uctx: *mut libc::c_void) -> Registers {
        if uctx.is_null() {
            return Registers { pc: 0, sp: 0, fp: 0, lr: 0 };
        }
        #[cfg(target_arch = "x86_64")]
        {
            let uc = unsafe { &*(uctx as *const libc::ucontext_t) };
            let gregs = &uc.uc_mcontext.gregs;
            Registers {
                pc: gregs[libc::REG_RIP as usize] as u64,
                sp: gregs[libc::REG_RSP as usize] as u64,
                fp: gregs[libc::REG_RBP as usize] as u64,
                lr: 0,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let uc = unsafe { &*(uctx as *const libc::ucontext_t) };
            Registers {
                pc: uc.uc_mcontext.pc,
                sp: uc.uc_mcontext.sp,
                fp: uc.uc_mcontext.regs[29],
                lr: uc.uc_mcontext.regs[30],
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Registers { pc: 0, sp: 0, fp: 0, lr: 0 }
        }
    }

    #[inline(never)]
    unsafe fn write_crash_trace(
        dst_path: *const libc::c_char,
        sig: libc::c_int,
        info: *mut libc::siginfo_t,
        uctx: *mut libc::c_void,
    ) {
        // Strictly async-signal-safe: only kernel-provided siginfo/ucontext fields
        // and raw file syscalls. Never invoke glibc backtrace() or unwind the stack
        // in signal context (loader/unwind locks and corrupt stacks can hang or re-fault).
        let mut out = StackBuf::<512>::new();
        out.push_bytes(b"sig=");
        out.push_i64(i64::from(sig));
        out.push_bytes(b"\ntid=");
        let tid = unsafe { libc::syscall(libc::SYS_gettid) } as i64;
        out.push_i64(tid);
        if !info.is_null() {
            let code = unsafe { (*info).si_code };
            let addr = unsafe { (*info).si_addr() } as usize as u64;
            out.push_bytes(b"\nsi_code=");
            out.push_i64(i64::from(code));
            out.push_bytes(b"\nsi_addr=");
            out.push_hex(addr);
        }
        let regs = unsafe { extract_registers(uctx) };
        out.push_bytes(b"\npc=");
        out.push_hex(regs.pc);
        out.push_bytes(b"\nsp=");
        out.push_hex(regs.sp);
        out.push_bytes(b"\nfp=");
        out.push_hex(regs.fp);
        if regs.lr != 0 {
            out.push_bytes(b"\nlr=");
            out.push_hex(regs.lr);
        }
        out.push_bytes(b"\n");

        let fd = unsafe {
            libc::open(
                dst_path,
                libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC | libc::O_CLOEXEC,
                0o600,
            )
        };
        if fd >= 0 {
            unsafe {
                write_all_fd(fd, out.as_slice());
                libc::close(fd);
            }
        }
    }

    #[inline(never)]
    unsafe fn copy_proc_maps(dst_path: *const libc::c_char) {
        let src = unsafe { libc::open(c"/proc/self/maps".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if src < 0 {
            return;
        }
        let dst = unsafe {
            libc::open(
                dst_path,
                libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC | libc::O_CLOEXEC,
                0o600,
            )
        };
        if dst >= 0 {
            let mut buf = [0u8; 512];
            let mut total = 0usize;
            while total < MAX_MAPS_BYTES {
                let read = unsafe { libc::read(src, buf.as_mut_ptr().cast(), buf.len()) };
                if read <= 0 {
                    break;
                }
                let n = read as usize;
                unsafe { write_all_fd(dst, &buf[..n]) };
                total += n;
            }
            unsafe { libc::close(dst) };
        }
        unsafe { libc::close(src) };
    }

    unsafe fn reraise_default(sig: libc::c_int) -> ! {
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = libc::SIG_DFL;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaction(sig, &action, std::ptr::null_mut());
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, sig);
            libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, std::ptr::null_mut());
            libc::raise(sig);
            libc::_exit(128 + sig);
        }
    }

    extern "C" fn handler(
        sig: libc::c_int,
        info: *mut libc::siginfo_t,
        uctx: *mut libc::c_void,
    ) {
        if ACTIVE.swap(true, Ordering::AcqRel) {
            unsafe { reraise_default(sig) };
        }
        if let Some(paths) = PATHS.get() {
            unsafe {
                write_crash_trace(paths.trace.as_ptr().cast(), sig, info, uctx);
                copy_proc_maps(paths.maps.as_ptr().cast());
            }
        }
        unsafe { reraise_default(sig) };
    }

    pub(super) fn install(journal: &Path) {
        let Some(trace) = encode_c_path(&journal.join(CRASH_TRACE)) else { return };
        let Some(maps) = encode_c_path(&journal.join(CRASH_MAPS)) else { return };
        if PATHS.set(CrashPaths { trace, maps }).is_err() {
            return;
        }
        // Best-effort alternate signal stack for the calling thread.
        unsafe {
            let mut current: libc::stack_t = std::mem::zeroed();
            if libc::sigaltstack(std::ptr::null(), &mut current) == 0
                && ((current.ss_flags & libc::SS_DISABLE) != 0 || current.ss_size < ALTSTACK_BYTES)
            {
                let mem = libc::malloc(ALTSTACK_BYTES);
                if !mem.is_null() {
                    let alt = libc::stack_t {
                        ss_sp: mem,
                        ss_flags: 0,
                        ss_size: ALTSTACK_BYTES,
                    };
                    if libc::sigaltstack(&alt, std::ptr::null_mut()) != 0 {
                        libc::free(mem);
                    }
                }
            }
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handler as *const () as usize;
            action.sa_flags = libc::SA_SIGINFO | libc::SA_RESETHAND | libc::SA_ONSTACK;
            libc::sigemptyset(&mut action.sa_mask);
            for sig in [
                libc::SIGSEGV,
                libc::SIGBUS,
                libc::SIGILL,
                libc::SIGABRT,
                libc::SIGFPE,
            ] {
                let _ = libc::sigaction(sig, &action, std::ptr::null_mut());
            }
        }
    }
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

const STREAM_BUFFER_BYTES: usize = 256 * 1024;
/// Frames up to this size stage in a persistent buffer on `SessionWorker`
/// (zero per-frame allocation in steady state, covering 4K RGBA8 + object_index).
/// Larger frames spill into an unlinked file in the worker's private journal so
/// supervisor RSS stays bounded.
const INLINE_STAGE_LIMIT_BYTES: usize = 64 * 1024 * 1024;

#[cfg(target_os = "linux")]
pub(crate) fn enlarge_pipe(fd: std::os::fd::RawFd) {
    // Best-effort: fails harmlessly on non-pipes or low /proc/sys/fs/pipe-max-size.
    unsafe {
        libc::fcntl(fd, libc::F_SETPIPE_SZ, (1024 * 1024) as libc::c_int);
    }
}

pub enum StagedBinary {
    Empty,
    /// Complete payload staged in `SessionWorker::stage_buf[..len]`.
    Inline(usize),
    /// Complete payload staged in a temp file rewound to offset 0.
    File { file: std::fs::File, len: usize },
}

impl StagedBinary {
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }
}

fn read_binary_chunk(
    output: &mut BufReader<ChildStdout>,
    child: &mut Child,
    journal: &Path,
    dst: &mut [u8],
) -> Result<usize> {
    loop {
        match output.read(dst) {
            Ok(0) => {
                let status = child.wait().context("reap session worker")?;
                check(status, journal, Operation::Session)?;
                anyhow::bail!(
                    "Session worker exited before finishing binary reply ({status})"
                );
            }
            Ok(read) => return Ok(read),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error).context("read worker pixels"),
        }
    }
}

pub struct SessionWorker {
    pub stop: std::sync::Arc<SessionStop>,
    journal: Journal,
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
    reply: String,
    stage_buf: Vec<u8>,
}

impl SessionWorker {
    pub fn spawn() -> Result<Self> {
        let journal = Journal::new()?;
        let mut command = journal.command()?;
        command.args(std::env::args_os().skip(1));
        Self::spawn_command(journal, command)
    }

    pub(crate) fn spawn_command(journal: Journal, mut command: Command) -> Result<Self> {
        let stop = std::sync::Arc::new(SessionStop::map(journal.path(), true)?);
        command.env("VORK_SESSION_STOP_DIR", journal.path());
        command.stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut child = command.spawn().context("start session worker")?;
        let input = child.stdin.take();
        let stdout = child.stdout.take().unwrap();
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            enlarge_pipe(stdout.as_raw_fd());
        }
        let output = BufReader::with_capacity(STREAM_BUFFER_BYTES, stdout);
        Ok(Self {
            stop,
            journal,
            child,
            input,
            output,
            reply: String::new(),
            stage_buf: Vec::new(),
        })
    }

    pub fn exchange(&mut self, request: &str) -> Result<(serde_json::Value, StagedBinary)> {
        self.exchange_with_stage_limit(request, INLINE_STAGE_LIMIT_BYTES)
    }

    fn exchange_with_stage_limit(
        &mut self,
        request: &str,
        inline_limit: usize,
    ) -> Result<(serde_json::Value, StagedBinary)> {
        let sent = self.input.as_mut().unwrap().write_all(request.as_bytes());
        if let Err(error) = sent
            && error.kind() != std::io::ErrorKind::BrokenPipe
        {
            return Err(error).context("send session request to worker");
        }
        loop {
            self.reply.clear();
            if self.output.read_line(&mut self.reply).context("read worker reply")? == 0 {
                break;
            }
            let reply = vork_scene::diagnostics::read_value(self.reply.as_bytes()).context("decode worker reply")?;
            if reply["event"] == "progress" {
                crate::session::write_reply(&mut std::io::stdout().lock(), &reply)?;
                continue;
            }
            // Binary replies (RGBA8, then object IDs) follow an ok reply line.
            // Stage the complete payload before returning so the supervisor never
            // publishes a JSON header for a truncated frame if the worker dies.
            let len = if reply["ok"] == true {
                let pixels = reply["result"]["pixels"]["bytes"].as_u64().unwrap_or(0);
                let ids = reply["result"]["object_index"]["bytes"].as_u64().unwrap_or(0);
                let total = pixels.checked_add(ids).context("binary reply size overflow")?;
                usize::try_from(total).context("binary reply size overflow")?
            } else {
                0
            };
            let staged = self.stage_binary(len, inline_limit)?;
            return Ok((reply, staged));
        }
        let status = self.child.wait().context("reap session worker")?;
        check(status, self.journal.path(), Operation::Session)?;
        Err(anyhow::anyhow!(
            "Session worker exited before replying ({status})"
        ))
    }

    fn stage_binary(&mut self, len: usize, inline_limit: usize) -> Result<StagedBinary> {
        if len == 0 {
            return Ok(StagedBinary::Empty);
        }
        if len <= inline_limit {
            if self.stage_buf.len() < len {
                self.stage_buf.resize(len, 0);
            }
            let mut filled = 0;
            while filled < len {
                let read = read_binary_chunk(
                    &mut self.output,
                    &mut self.child,
                    self.journal.path(),
                    &mut self.stage_buf[filled..len],
                )?;
                filled += read;
            }
            return Ok(StagedBinary::Inline(len));
        }
        if self.stage_buf.len() < STREAM_BUFFER_BYTES {
            self.stage_buf.resize(STREAM_BUFFER_BYTES, 0);
        }
        let mut file = tempfile::tempfile_in(self.journal.path())
            .context("create session binary staging file")?;
        let mut remaining = len;
        while remaining > 0 {
            let want = remaining.min(STREAM_BUFFER_BYTES);
            let read = read_binary_chunk(
                &mut self.output,
                &mut self.child,
                self.journal.path(),
                &mut self.stage_buf[..want],
            )?;
            file.write_all(&self.stage_buf[..read])
                .context("stage worker pixels")?;
            remaining -= read;
        }
        use std::io::Seek;
        file.rewind().context("rewind session binary staging file")?;
        Ok(StagedBinary::File { file, len })
    }

    pub fn write_staged(&mut self, staged: StagedBinary, out: &mut impl Write) -> Result<()> {
        match staged {
            StagedBinary::Empty => Ok(()),
            StagedBinary::Inline(len) => out
                .write_all(&self.stage_buf[..len])
                .map_err(crate::output::error),
            StagedBinary::File { mut file, mut len } => {
                if self.stage_buf.len() < STREAM_BUFFER_BYTES {
                    self.stage_buf.resize(STREAM_BUFFER_BYTES, 0);
                }
                while len > 0 {
                    let want = len.min(STREAM_BUFFER_BYTES);
                    let read = match file.read(&mut self.stage_buf[..want]) {
                        Ok(0) => anyhow::bail!("staged session binary reply ended early"),
                        Ok(read) => read,
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(error) => return Err(error).context("read staged worker pixels"),
                    };
                    out.write_all(&self.stage_buf[..read])
                        .map_err(crate::output::error)?;
                    len -= read;
                }
                Ok(())
            }
        }
    }

    pub fn start_catalogue(&self) {
        if let Err(error) = crate::setup::start_catalogue(self.journal.path()) {
            eprintln!("Could not start background shader setup: {error:#}");
        }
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

    #[test]
    fn inline_binary_staging_reuses_buffer_and_combines_pixels_and_object_index() -> Result<()> {
        let script = r#"
read line
printf '{"id":1,"ok":true,"result":{"pixels":{"bytes":4096}}}\n'
dd if=/dev/zero bs=4096 count=1 2>/dev/null | tr '\000' 'A'
read line
printf '{"id":2,"ok":true,"result":{"pixels":{"bytes":3072},"object_index":{"bytes":1024}}}\n'
dd if=/dev/zero bs=3072 count=1 2>/dev/null | tr '\000' 'B'
dd if=/dev/zero bs=1024 count=1 2>/dev/null | tr '\000' 'C'
read line
printf '{"id":3,"ok":true,"result":{"pixels":{"bytes":512}}}\n'
dd if=/dev/zero bs=512 count=1 2>/dev/null | tr '\000' 'D'
read line
printf '{"id":4,"ok":true}\n'
"#;
        let journal = Journal::new()?;
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script]);
        let mut worker = SessionWorker::spawn_command(journal, cmd)?;

        let (r1, s1) = worker.exchange_with_stage_limit("{\"id\":1}\n", 8192)?;
        assert_eq!(r1["id"], 1);
        assert!(matches!(s1, StagedBinary::Inline(4096)));
        let buf_ptr = worker.stage_buf.as_ptr();
        let buf_cap = worker.stage_buf.capacity();
        let mut out1 = Vec::new();
        worker.write_staged(s1, &mut out1)?;
        assert_eq!(out1, vec![b'A'; 4096]);

        let (r2, s2) = worker.exchange_with_stage_limit("{\"id\":2}\n", 8192)?;
        assert_eq!(r2["id"], 2);
        assert!(matches!(s2, StagedBinary::Inline(4096)));
        assert_eq!(worker.stage_buf.as_ptr(), buf_ptr);
        assert_eq!(worker.stage_buf.capacity(), buf_cap);
        let mut out2 = Vec::new();
        worker.write_staged(s2, &mut out2)?;
        assert_eq!(&out2[..3072], &vec![b'B'; 3072][..]);
        assert_eq!(&out2[3072..], &vec![b'C'; 1024][..]);

        let (r3, s3) = worker.exchange_with_stage_limit("{\"id\":3}\n", 8192)?;
        assert_eq!(r3["id"], 3);
        assert!(matches!(s3, StagedBinary::Inline(512)));
        assert_eq!(worker.stage_buf.as_ptr(), buf_ptr);
        assert_eq!(worker.stage_buf.capacity(), buf_cap);
        let mut out3 = Vec::new();
        worker.write_staged(s3, &mut out3)?;
        assert_eq!(out3, vec![b'D'; 512]);

        let (r4, s4) = worker.exchange_with_stage_limit("{\"id\":4}\n", 8192)?;
        assert_eq!(r4["id"], 4);
        assert!(s4.is_empty());
        worker.finish()?;
        Ok(())
    }

    #[test]
    fn large_binary_frame_stages_to_file_and_handles_truncation() -> Result<()> {
        // Larger than both the test inline limit (64 KiB) and STREAM_BUFFER_BYTES (256 KiB).
        let payload_len = STREAM_BUFFER_BYTES + 77 * 1024;
        let inline_limit = 64 * 1024;
        let complete_script = format!(
            r#"
read line
printf '{{"id":1,"ok":true,"result":{{"pixels":{{"bytes":{payload_len}}}}}}}\n'
dd if=/dev/zero bs=1024 count={} 2>/dev/null | tr '\000' 'Z'
read line
printf '{{"id":2,"ok":true}}\n'
"#,
            payload_len / 1024
        );
        let journal = Journal::new()?;
        let mut cmd = Command::new("sh");
        cmd.args(["-c", &complete_script]);
        let mut worker = SessionWorker::spawn_command(journal, cmd)?;

        let (reply, staged) = worker.exchange_with_stage_limit("{\"id\":1}\n", inline_limit)?;
        assert_eq!(reply["id"], 1);
        assert!(matches!(staged, StagedBinary::File { len, .. } if len == payload_len));
        assert!(
            worker.stage_buf.len() <= STREAM_BUFFER_BYTES,
            "file-backed staging should not grow stage_buf to payload size ({})",
            worker.stage_buf.len()
        );
        let mut out = Vec::new();
        worker.write_staged(staged, &mut out)?;
        assert_eq!(out.len(), payload_len);
        assert!(out.iter().all(|&b| b == b'Z'));
        let (done, empty) = worker.exchange_with_stage_limit("{\"id\":2}\n", inline_limit)?;
        assert_eq!(done["id"], 2);
        assert!(empty.is_empty());
        worker.finish()?;

        // Truncation partway through a file-backed payload returns an error.
        let truncated_script = format!(
            r#"
read line
printf '{{"id":1,"ok":true,"result":{{"pixels":{{"bytes":{payload_len}}}}}}}\n'
dd if=/dev/zero bs=1024 count=300 2>/dev/null | tr '\000' 'Q'
exit 1
"#
        );
        let journal = Journal::new()?;
        let mut cmd = Command::new("sh");
        cmd.args(["-c", &truncated_script]);
        let mut worker = SessionWorker::spawn_command(journal, cmd)?;
        let error = worker
            .exchange_with_stage_limit("{\"id\":1}\n", inline_limit)
            .err()
            .expect("truncated file-staged payload must fail");
        assert!(
            format!("{error:#}").contains("exited before finishing binary reply"),
            "{error:#}"
        );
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

    #[test]
    fn crash_report_resolves_fault_and_registers_from_proc_maps() {
        let trace = "\
sig=11
tid=42
si_code=1
si_addr=0x8
pc=0x7f00014da0aa
sp=0x7fff00001000
fp=0x7fff00001040
";
        let maps = "\
555500000000-555500100000 r-xp 00000000 08:01 1 /usr/local/bin/vork
7f0000000000-7f0000100000 r-xp 00000000 08:01 2 /lib/x86_64-linux-gnu/libc.so.6
7f0001000000-7f0002000000 r-xp 00001000 08:01 3 /usr/lib/x86_64-linux-gnu/libnvidia-gpucomp.so.595.91.07
7f0002000000-7f0002100000 r-xp 00000000 08:01 4 /usr/lib/x86_64-linux-gnu/libnvidia-glvkspirv.so.595.91.07
";
        let detail = format_crash_report_text(trace, Some(maps)).expect("formatted crash detail");
        assert_eq!(
            detail,
            "si_code=1 si_addr=0x8 fault=libnvidia-gpucomp.so.595.91.07+0x4db0aa"
        );

        let with_lr = format!("{trace}lr=0x7f000207cbb6\n");
        let detail_lr = format_crash_report_text(&with_lr, Some(maps)).expect("formatted crash detail with lr");
        assert_eq!(
            detail_lr,
            "si_code=1 si_addr=0x8 fault=libnvidia-gpucomp.so.595.91.07+0x4db0aa lr=libnvidia-glvkspirv.so.595.91.07+0x7cbb6"
        );

        let without_maps = format_crash_report_text(trace, None).expect("formatted crash detail without maps");
        assert_eq!(without_maps, "si_code=1 si_addr=0x8 fault=0x7f00014da0aa");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_worker_sigsegv_terminates_and_records_fault_pc_and_maps() -> Result<()> {
        use std::os::unix::process::ExitStatusExt;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Instant;

        const NAME: &str = "supervise::lifecycle_tests::linux_worker_sigsegv_terminates_and_records_fault_pc_and_maps";
        const ROLE: &str = "VORK_TEST_CRASH_WORKER";

        unsafe extern "C" fn hold_loader_lock(
            _info: *mut libc::dl_phdr_info,
            _size: libc::size_t,
            data: *mut libc::c_void,
        ) -> libc::c_int {
            let ready = unsafe { &*(data as *const AtomicBool) };
            ready.store(true, Ordering::Release);
            // Hold glibc's dynamic-loader lock across the fault to verify the signal
            // handler never calls AS-Unsafe unwinding (`backtrace` / `dl_iterate_phdr`).
            std::thread::sleep(Duration::from_secs(30));
            1
        }

        if let Ok(mode) = std::env::var(ROLE) {
            let _events = events(false)?;
            unsafe {
                let lim = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
                let _ = libc::setrlimit(libc::RLIMIT_CORE, &lim);
            }
            let ready = std::sync::Arc::new(AtomicBool::new(false));
            let holder_ready = std::sync::Arc::clone(&ready);
            std::thread::spawn(move || unsafe {
                let ptr = std::sync::Arc::as_ptr(&holder_ready) as *mut libc::c_void;
                libc::dl_iterate_phdr(Some(hold_loader_lock), ptr);
            });
            while !ready.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let fault = |addr: usize| unsafe {
                let ptr = addr as *const u8;
                std::hint::black_box(std::ptr::read_volatile(ptr));
            };
            match mode.as_str() {
                "main" => fault(0x20),
                "worker" => {
                    let _ = std::thread::spawn(move || fault(0x10)).join();
                }
                "stack-overflow" => {
                    #[inline(never)]
                    fn overflow(n: usize) -> usize {
                        let mut buf = [0u8; 4096];
                        std::hint::black_box(&mut buf);
                        if n == usize::MAX {
                            buf[0] as usize
                        } else {
                            std::hint::black_box(
                                overflow(n.wrapping_add(1)).wrapping_add(buf[0] as usize),
                            )
                        }
                    }
                    let _ = std::thread::Builder::new()
                        .stack_size(64 * 1024)
                        .spawn(|| {
                            std::hint::black_box(overflow(0));
                        })
                        .unwrap()
                        .join();
                }
                #[cfg(target_arch = "x86_64")]
                "corrupt-sp" => {
                    let _ = std::thread::spawn(|| unsafe {
                        std::arch::asm!(
                            "mov rsp, 0x10",
                            "mov rax, [0x30]",
                            options(noreturn)
                        );
                    })
                    .join();
                }
                other => panic!("unexpected test mode: {other}"),
            }
            return Ok(());
        }

        let cases: &[(&str, &str, Operation)] = &[
            ("worker", "si_addr=0x10", Operation::Setup),
            ("main", "si_addr=0x20", Operation::Render),
            ("stack-overflow", "fault=", Operation::Session),
            #[cfg(target_arch = "x86_64")]
            ("corrupt-sp", "si_addr=0x30", Operation::Setup),
        ];
        for &(mode, expected_addr, op) in cases {
            let journal = Journal::new()?;
            std::fs::write(
                journal.path().join("adapter"),
                "\"Test L4\" (Vulkan, vendor 0x10de, driver \"NVIDIA\", version \"595.91.07\")",
            )?;
            let mut child = journal
                .command()?
                .args(["--exact", NAME, "--nocapture"])
                .env(ROLE, mode)
                .spawn()?;
            let deadline = Instant::now() + Duration::from_secs(5);
            let status = loop {
                if let Some(status) = child.try_wait()? {
                    break status;
                }
                if Instant::now() >= deadline {
                    let trace_exists = journal.path().join(CRASH_TRACE).exists();
                    let maps_exists = journal.path().join(CRASH_MAPS).exists();
                    let _ = child.kill();
                    let _ = child.wait();
                    anyhow::bail!(
                        "supervised {mode} fault hung for >5s under loader lock (crash-trace={trace_exists}, crash-maps={maps_exists})"
                    );
                }
                std::thread::sleep(Duration::from_millis(20));
            };
            assert_eq!(
                status.signal(),
                Some(libc::SIGSEGV),
                "mode={mode}: expected SIGSEGV termination, got {status}"
            );
            let trace = std::fs::read_to_string(journal.path().join(CRASH_TRACE))
                .with_context(|| format!("mode={mode}: missing {CRASH_TRACE}"))?;
            for field in ["sig=11\n", "tid=", "si_code=", "si_addr=0x", "pc=0x", "sp=0x", "fp=0x"] {
                assert!(trace.contains(field), "mode={mode}: missing {field:?} in trace:\n{trace}");
            }
            assert!(
                !trace.contains("frame="),
                "mode={mode}: signal handler must not emit in-process backtrace frames:\n{trace}"
            );
            let maps = std::fs::read_to_string(journal.path().join(CRASH_MAPS))
                .with_context(|| format!("mode={mode}: missing {CRASH_MAPS}"))?;
            assert!(!maps.is_empty(), "mode={mode}: empty {CRASH_MAPS}");

            let error = check(status, journal.path(), op).unwrap_err();
            assert_eq!(vork_render::failure::exit_code(&error), 4);
            let message = format!("{error:#}");
            for expected in ["SIGSEGV", "Crash detail:", expected_addr, "fault=", "+0x"] {
                assert!(
                    message.contains(expected),
                    "mode={mode}: missing {expected:?} in: {message}"
                );
            }
        }
        Ok(())
    }

}
