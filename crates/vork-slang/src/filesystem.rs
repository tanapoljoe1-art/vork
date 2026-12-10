//! Slang owns resolution. This filesystem records exactly what it asks and can
//! replay those observations without consulting mutable external inputs.
use super::*;
use std::io::{Read, Write};
use std::process::Stdio;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Query {
    pub op: u8,
    pub path: PathBuf,
}
pub(super) type Observations = BTreeMap<Query, Option<Vec<u8>>>;

pub(super) mod observations_serde {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        value: &Observations,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.iter().collect::<Vec<_>>().serialize(serializer)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Observations, D::Error> {
        Ok(Vec::<(Query, Option<Vec<u8>>)>::deserialize(deserializer)?
            .into_iter()
            .collect())
    }
}

fn path(text: &str) -> PathBuf {
    // Slang's OS filesystem accepts both separators on every host.
    PathBuf::from(text.replace('\\', "/"))
}
pub(super) fn compiler_path(p: &Path) -> String {
    let text = p.to_string_lossy().replace('\\', "/");
    if let Some(rest) = text.strip_prefix("//?/UNC/") {
        format!("//{rest}")
    } else {
        text.strip_prefix("//?/").unwrap_or(&text).to_owned()
    }
}

pub(super) fn fingerprint(query: &Query, value: &Option<Vec<u8>>) -> Option<Vec<u8>> {
    value.as_ref().map(|bytes| {
        if query.op == 0 {
            blake3::hash(bytes).as_bytes().to_vec()
        } else {
            bytes.clone()
        }
    })
}

thread_local! {
    static REVISION: std::cell::RefCell<Option<std::sync::Arc<Observations>>> = const { std::cell::RefCell::new(None) };
}
/// A render of a rejected edit's predecessor reads the published compiler inputs.
#[derive(Clone, Default)]
pub struct RevisionFiles(Option<std::sync::Arc<Observations>>);
impl RevisionFiles {
    pub(super) fn new(files: Observations) -> Self { Self(Some(std::sync::Arc::new(files))) }
    pub(super) fn is_live(&self) -> bool { self.0.is_none() }
    pub fn current() -> Self { Self(REVISION.with(|r| r.borrow().clone())) }
    pub fn enter(&self) -> RevisionScope { RevisionScope(REVISION.with(|r| r.replace(self.0.clone()))) }
    pub fn contains_source(path: &Path) -> bool {
        std::path::absolute(path).is_ok_and(|path| REVISION.with(|r|
            r.borrow().as_ref().is_some_and(|files| files.get(&Query { op: 0, path }).is_some_and(Option::is_some))))
    }
    pub fn read(path: &Path) -> std::io::Result<Vec<u8>> {
        let query = Query { op: 0, path: std::path::absolute(path)? };
        scoped_observation(&query).unwrap_or_else(|| fs::read(&query.path))
    }
}
pub struct RevisionScope(Option<std::sync::Arc<Observations>>);
impl Drop for RevisionScope {
    fn drop(&mut self) { REVISION.with(|r| r.replace(self.0.take())); }
}

// A recorded revision answer (including absence) belongs to the published
// compiler inputs. Only unrecorded queries reach the current export.
fn scoped_observation(query: &Query) -> Option<std::io::Result<Vec<u8>>> {
    let missing = || std::io::Error::from(std::io::ErrorKind::NotFound);
    if let Some(value) = REVISION.with(|r| r.borrow().as_ref().and_then(|files| files.get(query).cloned())) {
        return Some(value.ok_or_else(missing));
    }
    let files = vork_inputs::ExportBytes::current()?;
    Some(match query.op {
        0 => files.read(&query.path).map(|bytes| bytes.to_vec()),
        1 => files.canonical(&query.path).map(|p| compiler_path(&p).into_bytes()).ok_or_else(missing),
        2 => files.is_file(&query.path).map(|is_file| vec![u8::from(is_file)]).ok_or_else(missing),
        _ => Err(missing()),
    })
}

pub(super) fn observe(query: &Query) -> Option<Vec<u8>> {
    let query = Query { op: query.op, path: std::path::absolute(&query.path).ok()? };
    match scoped_observation(&query) {
        Some(result) => result.ok(),
        None => observe_local(&query),
    }
}

fn observe_local(query: &Query) -> Option<Vec<u8>> {
    match query.op {
        0 => fs::read(&query.path).ok(),
        1 => query
            .path
            .canonicalize()
            .ok()
            .map(|p| compiler_path(&p).into_bytes()),
        2 => fs::metadata(&query.path).ok().and_then(|m| {
            if m.is_file() {
                Some(vec![1])
            } else if m.is_dir() {
                Some(vec![0])
            } else {
                None
            }
        }),
        _ => None,
    }
}
pub(super) struct VirtualFiles {
    files: BTreeMap<String, Vec<u8>>,
    dirs: BTreeSet<String>,
    stdlib: Option<std::sync::Arc<crate::stdlib_cache::PrecompiledStdlib>>,
}

impl VirtualFiles {
    pub(super) fn new(
        files: BTreeMap<String, Vec<u8>>,
        stdlib: Option<std::sync::Arc<crate::stdlib_cache::PrecompiledStdlib>>,
    ) -> Self {
        let mut dirs = BTreeSet::new();
        for rel in files.keys() {
            let mut pos = 0;
            while let Some(slash) = rel[pos..].find('/') {
                dirs.insert(rel[..pos + slash].to_owned());
                pos += slash + 1;
            }
        }
        Self { files, dirs, stdlib }
    }

    fn lookup_bytes(&self, rel: &str) -> Option<&[u8]> {
        if let Some(bytes) = self.files.get(rel) {
            return Some(bytes.as_slice());
        }
        self.stdlib
            .as_ref()
            .and_then(|s| s.blobs.get(rel).map(Vec::as_slice))
    }

    fn observe(&self, op: u8, rel: &str, full_path: &Path) -> Option<Vec<u8>> {
        match op {
            0 => self.lookup_bytes(rel).map(|b| b.to_vec()),
            1 => self
                .lookup_bytes(rel)
                .map(|_| compiler_path(full_path).into_bytes()),
            2 => {
                if self.lookup_bytes(rel).is_some() {
                    Some(vec![1])
                } else if rel.is_empty() || self.dirs.contains(rel) {
                    Some(vec![0])
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn virtual_relative(root: &Path, path: &Path) -> Option<String> {
    let relative = path.strip_prefix(root).ok()?;
    let mut parts: Vec<&str> = Vec::new();
    for part in relative.components() {
        match part {
            std::path::Component::Normal(s) => parts.push(s.to_str()?),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                parts.pop()?;
            }
            _ => return None,
        }
    }
    Some(parts.join("/"))
}

pub(super) struct State {
    root: PathBuf,
    pub(super) observations: Observations,
    replay: bool,
    pub(super) unobserved: Vec<Query>,
    pub(super) stdout: Vec<u8>,
    pub(super) stderr: Vec<u8>,
    pub(super) dependencies: BTreeMap<PathBuf, Vec<PathBuf>>,
    virtual_files: Option<VirtualFiles>,
}
impl State {
    pub(super) fn new(
        root: PathBuf,
        observations: Option<&Observations>,
        virtual_files: Option<VirtualFiles>,
    ) -> Self {
        let mut state = Self {
            root,
            observations: observations.cloned().unwrap_or_default(),
            replay: observations.is_some(),
            unobserved: Vec::new(),
            stdout: Vec::new(),
            stderr: Vec::new(),
            dependencies: BTreeMap::new(),
            virtual_files,
        };
        if let Some(obs) = observations {
            for (query, bytes) in obs {
                if query.op != 0 {
                    continue;
                }
                let Some(bytes) = bytes else {
                    continue;
                };
                let identity = Query {
                    op: 1,
                    path: query.path.clone(),
                };
                let Some(Some(canonical)) = obs.get(&identity) else {
                    continue;
                };
                if let Ok(text) = std::str::from_utf8(canonical) {
                    let canonical_path = path(text);
                    for (op, value) in [(0, bytes.clone()), (1, canonical.clone()), (2, vec![1])] {
                        state
                            .observations
                            .entry(Query {
                                op,
                                path: canonical_path.clone(),
                            })
                            .or_insert(Some(value));
                    }
                }
            }
        }
        state
    }

    pub(super) fn record_dependency(&mut self, name: &str, dep: &str) {
        let name = self.absolute(path(name));
        self.dependencies
            .entry(name)
            .or_default()
            .push(path(dep));
    }

    fn absolute(&self, p: PathBuf) -> PathBuf {
        if p.is_absolute() {
            p
        } else {
            self.root.join(p)
        }
    }
    pub(super) fn read(&mut self, op: i32, name: &str, extra: Option<&str>) -> Option<Vec<u8>> {
        let peek = (op & 0x100) != 0;
        let op = op & !0x100;
        let p = path(name);
        if op == 4 || op == 5 {
            let from = if op == 4 {
                p.parent().unwrap_or(Path::new(".")).to_path_buf()
            } else {
                p
            };
            let combined = from.join(path(extra?));
            let resolved = if let Some(rel) = virtual_relative(&self.root, &combined) {
                if rel.is_empty() {
                    self.root.clone()
                } else {
                    self.root.join(rel)
                }
            } else {
                combined
            };
            return Some(resolved.to_string_lossy().as_bytes().to_vec());
        }
        let p = self.absolute(p);
        let p = if let Some(rel) = virtual_relative(&self.root, &p) {
            if rel.is_empty() {
                self.root.clone()
            } else {
                self.root.join(rel)
            }
        } else {
            p
        };
        if op == 3 {
            return Some(p.to_string_lossy().as_bytes().to_vec());
        }
        let query = Query {
            op: op as u8,
            path: p,
        };
        if let Some(value) = self.observations.get(&query) {
            return value.clone();
        }
        if self.replay {
            if !peek {
                self.unobserved.push(query);
            }
            return None;
        }
        // The request writes its generated modules here. They have no authored
        // pathname and a later compile gets a different private directory.
        let value = if let Some(rel) = virtual_relative(&self.root, &query.path) {
            if let Some(vfs) = &self.virtual_files {
                let canonical = if rel.is_empty() {
                    self.root.clone()
                } else {
                    self.root.join(&rel)
                };
                vfs.observe(query.op, &rel, &canonical)
            } else {
                observe_local(&query)
            }
        } else {
            observe(&query)
        };
        if !peek {
            self.observations.insert(query, value.clone());
        }
        value
    }
}
pub(super) fn library_path(executable: &Path) -> Result<PathBuf> {
    library(executable)
}
fn library(executable: &Path) -> Result<PathBuf> {
    let executable = executable.canonicalize()?;
    let root = executable
        .parent()
        .context("Slang executable directory")?
        .parent()
        .context("Slang toolchain root")?;
    let names = if cfg!(target_os = "windows") {
        vec!["slang.dll".into(), "slang-compiler.dll".into()]
    } else if cfg!(target_os = "macos") {
        vec![
            "libslang.dylib".into(),
            format!("libslang-compiler.0.{VERSION}.dylib"),
        ]
    } else {
        vec![
            "libslang.so".into(),
            format!("libslang-compiler.so.0.{VERSION}"),
        ]
    };
    for dir in [root.join("lib"), root.join("bin")] {
        for name in &names {
            let p = dir.join(name);
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    bail!(
        "pinned Slang shared library missing beside {}",
        executable.display()
    )
}
const FILESYSTEM_PROTOCOL: u64 = 3;

struct Adapter;
impl vork_inputs::Query for Adapter {
    type Value = Result<vork_inputs::Executable, String>;
    fn key(&self) -> &Path { Path::new("") }
    fn read(&self) -> std::io::Result<Self::Value> {
        match adapter_path() {
            Ok(path) => {
                let executable = vork_inputs::Executable::open(&path)?;
                // The child sends its protocol before reading a request. EOF
                // after the greeting exercises the real OS launch, including
                // permissions and the loader, without running a compilation.
                let hello = Command::new(executable.path()).args(["", ""]).output()?;
                if hello.status.success() && hello.stdout == FILESYSTEM_PROTOCOL.to_le_bytes() {
                    Ok(Ok(executable))
                } else {
                    Ok(Err(format!("unsupported Slang filesystem protocol from {}", path.display())))
                }
            },
            Err(error) => Ok(Err(format!("{error:#}"))),
        }
    }
}
pub(super) fn observe_adapter() {
    let _ = vork_inputs::installed(Adapter);
}

fn adapter_identity() -> Result<vork_inputs::Executable> {
    vork_inputs::installed(Adapter)?.map_err(anyhow::Error::msg)
}
fn adapter() -> Result<PathBuf> {
    Ok(adapter_identity()?.path().to_owned())
}

fn cargo_build_profile_dir(executable: &Path) -> Option<&Path> {
    let directory = executable.parent()?;
    let stem = executable.file_stem()?.to_str()?;
    // Legacy Cargo build scripts live in <profile>/build/<crate>-<hash>/build-script-<name>.
    if stem.starts_with("build-script-")
        && let Some(build) = directory
            .parent()
            .filter(|p| p.file_name().and_then(|n| n.to_str()) == Some("build"))
    {
        return build.parent();
    }
    // Nightly Cargo places build scripts (build_script_*) and test binaries
    // in <profile>/build/<crate>/<hash>/out/<exe>.
    if directory.file_name().and_then(|n| n.to_str()) == Some("out")
        && let Some(hash) = directory.parent()
        && let Some(hash_name) = hash.file_name().and_then(|n| n.to_str())
        && (stem.starts_with("build_script_")
            || (hash_name.len() >= 8
                && hash_name
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))))
        && let Some(build) = hash
            .parent()
            .and_then(Path::parent)
            .filter(|p| p.file_name().and_then(|n| n.to_str()) == Some("build"))
    {
        return build.parent();
    }
    None
}

fn adapter_path_for(executable: &Path, name: &str) -> Option<PathBuf> {
    let directory = executable.parent()?;
    let direct = directory.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    // Cargo test executables and packaged profile workers live one directory
    // below the CLI. They share that package's compiler companion.
    if matches!(
        directory.file_name().and_then(|n| n.to_str()),
        Some("examples" | "deps")
    ) {
        let parent = directory.parent()?.join(name);
        if parent.is_file() {
            return Some(parent);
        }
    }
    // Cargo build scripts and nightly build-dir test binaries share the
    // profile's published companion.
    if let Some(profile) = cargo_build_profile_dir(executable) {
        let companion = profile.join(name);
        if companion.is_file() {
            return Some(companion);
        }
    }
    None
}

fn adapter_path() -> Result<PathBuf> {
    let executable = std::env::current_exe()?;
    // Resolve launch symlinks when possible. Replacing a running executable
    // (including Cargo rebuilding a test binary) can remove its old directory
    // entry; its original parent still locates the packaged companion.
    let executable = executable.canonicalize().unwrap_or(executable);
    let name = if cfg!(windows) {
        "vork-slang-filesystem.exe"
    } else {
        "vork-slang-filesystem"
    };
    if let Some(packaged) = adapter_path_for(&executable, name) {
        return Ok(packaged);
    }
    // Installed release packages never execute a build-machine OUT_DIR path.
    #[cfg(any(debug_assertions, test))]
    {
        let adapter = PathBuf::from(env!("VORK_SLANG_FILESYSTEM_ADAPTER"));
        if adapter.is_file() {
            return Ok(adapter);
        }
    }
    bail!("Slang filesystem adapter missing; reinstall the complete vork package")
}

/// A companion is private to one compiler worker thread. Slang's global
/// session is not thread-safe; neither it nor request-local module state is
/// shared between concurrent workers. Dropping the thread kills the companion.
struct Worker {
    child: std::process::Child,
    idle: Option<crate::compile_memory::Idle>,
    input: std::io::BufWriter<std::process::ChildStdin>,
    output: std::io::BufReader<std::process::ChildStdout>,
    stderr: std::sync::Arc<Mutex<Vec<u8>>>,
    diagnostics: Option<std::thread::JoinHandle<()>>,
}
impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.idle.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        // This also runs from WORKER's TLS destructor. On Windows that holds
        // the loader lock, which the diagnostics thread needs to exit. Detach
        // it: killing the companion closes stderr, and the reader owns its
        // pipe and sink until it finishes. Joining here deadlocks thread exit.
        #[cfg(not(windows))]
        if let Some(thread) = self.diagnostics.take() { let _ = thread.join(); }
    }
}
fn integer(reader: &mut impl Read) -> Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}
fn bytes(reader: &mut impl Read) -> Result<Vec<u8>> {
    let n = integer(reader)?;
    ensure!(n <= 512 * 1024 * 1024, "oversized Slang filesystem message");
    let mut bytes = vec![0; n as usize];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}
fn put(writer: &mut impl Write, bytes: &[u8]) -> Result<()> {
    writer.write_all(&(bytes.len() as u64).to_le_bytes())?;
    writer.write_all(bytes)?;
    Ok(())
}
impl Worker {
    fn start(command: &Command, adapter: &Path) -> Result<Self> {
        let mut child_command = Command::new(adapter);
        child_command
            .current_dir(command.get_current_dir().context("Slang request working directory")?)
            .arg(compiler_path(&library(Path::new(command.get_program()))?))
            .arg(compiler_path(Path::new(command.get_program()).canonicalize()?.parent().context("Slang compiler directory")?))
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = spawn_compiler(&mut child_command)?;
        let input = std::io::BufWriter::new(child.stdin.take().unwrap());
        let output = std::io::BufReader::new(child.stdout.take().unwrap());
        let mut pipe = child.stderr.take().unwrap();
        let stderr = std::sync::Arc::new(Mutex::new(Vec::new()));
        let sink = stderr.clone();
        let diagnostics = std::thread::spawn(move || {
            let mut buffer = [0; 8192];
            while let Ok(n) = pipe.read(&mut buffer) {
                if n == 0 { break; }
                sink.lock().unwrap().extend_from_slice(&buffer[..n]);
            }
        });
        let mut worker = Self { child, idle: None, input, output, stderr, diagnostics: Some(diagnostics) };
        ensure!(integer(&mut worker.output)? == FILESYSTEM_PROTOCOL, "unsupported Slang filesystem protocol");
        Ok(worker)
    }
}
struct ThreadWorker(Option<(blake3::Hash, Worker)>);

impl Drop for ThreadWorker {
    fn drop(&mut self) {
        if let Some((key, worker)) = self.0.take() {
            return_pooled_worker(key, worker);
        }
    }
}

thread_local! {
    static WORKER: std::cell::RefCell<ThreadWorker> = const { std::cell::RefCell::new(ThreadWorker(None)) };
    #[cfg(test)]
    static SKIP_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

static WORKER_POOL: std::sync::OnceLock<Mutex<Vec<(blake3::Hash, Worker)>>> =
    std::sync::OnceLock::new();

fn worker_pool() -> &'static Mutex<Vec<(blake3::Hash, Worker)>> {
    WORKER_POOL.get_or_init(|| Mutex::new(Vec::new()))
}

fn take_pooled_worker(key: Option<blake3::Hash>) -> Option<Worker> {
    #[cfg(test)]
    if SKIP_POOL.get() {
        return None;
    }
    let key = key?;
    let mut pool = worker_pool().lock().unwrap_or_else(|e| e.into_inner());
    let index = pool.iter().rposition(|(previous, _)| *previous == key)?;
    Some(pool.remove(index).1)
}

fn take_live_pooled_worker(key: Option<blake3::Hash>, command: &Command, adapter: &Path) -> Result<Worker> {
    loop {
        match take_pooled_worker(key) {
            Some(mut worker) => {
                // Unregister before try_wait can reap a reclaimed child.
                let reusable = worker.idle.take().is_none_or(crate::compile_memory::Idle::resume);
                if reusable && worker.child.try_wait()?.is_none() {
                    return Ok(worker);
                }
                drop(worker);
            }
            None => return Worker::start(command, adapter),
        }
    }
}

fn return_pooled_worker(key: blake3::Hash, worker: Worker) {
    #[cfg(test)]
    if SKIP_POOL.get() {
        return;
    }
    let limit = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(16);
    let mut pool = worker_pool().lock().unwrap_or_else(|e| e.into_inner());
    pool.retain(|(previous, _)| *previous == key);
    if pool.len() < limit {
        pool.push((key, worker));
    }
}

#[cfg(test)]
pub(super) fn isolate_worker<T>(run: impl FnOnce() -> T) -> T {
    let _inproc = crate::inproc::isolate_guard();
    let previous_skip = SKIP_POOL.replace(true);
    let previous_worker = WORKER.with(|slot| slot.borrow_mut().0.take());
    struct Guard(bool, Option<(blake3::Hash, Worker)>);
    impl Drop for Guard {
        fn drop(&mut self) {
            WORKER.with(|slot| slot.borrow_mut().0 = self.1.take());
            SKIP_POOL.set(self.0);
        }
    }
    let _guard = Guard(previous_skip, previous_worker);
    run()
}

pub(super) fn compile(
    command: &Command,
    observations: Option<&Observations>,
    work: crate::compile_memory::SlangWork,
) -> Result<(std::process::Output, Observations)> {
    compile_unit(command, observations, None, work)
}

/// Rust-side opt-in to the checked sessions described in checked_imports.md.
#[derive(Clone, Copy)]
pub(super) enum CheckedImport<'a> {
    Identity,
    IdProbe,
    Probe,
    Effects,
    Wrapper,
    Dual,
    Native(&'a str),
    Engine,
}

pub(super) const PROGRAM_FILENAME: &str = "program.slang";
pub(super) const EFFECTS_DECLARATION: &str = "RWStructuredBuffer<float> vork_effects;";

impl<'a> CheckedImport<'a> {
    pub(super) fn for_identity_request(
        capture_code: bool,
        identities: &'a BTreeMap<String, Vec<u8>>,
        normalize_root: Option<bool>,
        modules: &[(&str, &str)],
    ) -> Option<Self> {
        if capture_code && identities.len() == 1 {
            return identities.keys().next().map(|name| Self::Native(name));
        }
        Self::identity(normalize_root, modules)
    }

    fn identity(normalize_root: Option<bool>, modules: &[(&str, &str)]) -> Option<Self> {
        (normalize_root == Some(true)
            && !modules.iter().any(|(_, source)| {
                source.contains("__FILE") || source.contains("__BASE_FILE")
            }))
        .then_some(Self::Identity)
    }

    pub(super) fn codegen(probe: bool, precise: bool, _optimize: bool, expected: Option<&InputIdentity>, source: &str) -> Option<Self> {
        if precise || !expected.is_some_and(InputIdentity::supplied_only) {
            return None;
        }
        if probe {
            return Some(Self::Probe);
        }
        Some(if source.contains(EFFECTS_DECLARATION) { Self::Effects } else { Self::Wrapper })
    }

    pub(super) fn wire_name(self) -> &'a str {
        match self {
            Self::Identity => "@identity",
            Self::IdProbe => "@idprobe",
            Self::Probe => "@probe",
            Self::Effects => "@effects",
            Self::Wrapper => "@wrapper",
            Self::Dual => "@dual",
            Self::Native(module) => module,
            Self::Engine => "@engine",
        }
    }
}

pub(super) fn exit_status_ok() -> std::process::ExitStatus {
    exit_status_from_ok(true)
}

pub(super) fn mark_checked_route_ordinary() {
    CHECKED_ROUTE.with(|route| {
        if route.borrow().is_some() {
            route.replace(Some(b"ordinary".to_vec()));
        }
    });
}

fn exit_status_from_ok(ok: bool) -> std::process::ExitStatus {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        std::process::ExitStatus::from_raw(if ok { 0 } else { 1 << 8 })
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::ExitStatusExt;
        std::process::ExitStatus::from_raw(if ok { 0 } else { 1 })
    }
}

fn write_depfiles(dependencies: &BTreeMap<PathBuf, Vec<PathBuf>>) -> Result<()> {
    for (path, deps) in dependencies {
        let mut text = String::from("output:");
        for dep in deps {
            text.push(' ');
            text.push_str(
                &dep.to_string_lossy()
                    .replace('\\', "\\\\")
                    .replace(' ', "\\ ")
                    .replace('#', "\\#"),
            );
        }
        text.push('\n');
        fs::write(path, text)?;
    }
    Ok(())
}

pub(super) fn compile_unit_virtual(
    executable: &Path,
    root: &Path,
    args: &[String],
    checked_import: CheckedImport<'_>,
    virtual_files: VirtualFiles,
) -> Result<Option<crate::inproc::InMemoryResult>> {
    #[cfg(test)]
    if ORDINARY_ONLY.get() {
        return Ok(None);
    }
    if let Ok(Some(res)) = crate::inproc::try_compile_checked(
        executable,
        root,
        args,
        checked_import,
        Some(virtual_files),
        true,
    ) {
        CHECKED_ROUTE.with(|route| {
            if route.borrow().is_some() {
                route.replace(Some(res.route.to_vec()));
            }
        });
        return Ok(Some(res));
    }
    Ok(None)
}

thread_local! {
    #[cfg(test)]
    static ORDINARY_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CHECKED_ROUTE: std::cell::RefCell<Option<Vec<u8>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn ordinary_only<T>(run: impl FnOnce() -> T) -> T {
    ORDINARY_ONLY.set(true);
    let result = run();
    ORDINARY_ONLY.set(false);
    result
}

#[doc(hidden)]
pub fn checked_route<T>(run: impl FnOnce() -> Result<T>) -> Result<(T, Vec<u8>)> {
    CHECKED_ROUTE.with(|route| {
        assert!(route.replace(Some(Vec::new())).is_none());
        let result = run();
        let completed = route.take().unwrap();
        let value = result?;
        ensure!(!completed.is_empty(), "missing checked-import route event");
        Ok((value, completed))
    })
}

pub(super) fn compile_unit(
    command: &Command,
    observations: Option<&Observations>,
    checked_import: Option<CheckedImport<'_>>,
    work: crate::compile_memory::SlangWork,
) -> Result<(std::process::Output, Observations)> {
    #[cfg(test)]
    let checked_import = checked_import.filter(|_| !ORDINARY_ONLY.get());
    let root = command
        .get_current_dir()
        .context("Slang request must have an owned working directory")?
        .to_path_buf();
    // Native material codegen runs concurrently across the callable bank. Give each
    // worker a separate Slang process and retain its checked imports across jobs.
    let in_process = checked_import.filter(|mode| !matches!(mode, CheckedImport::Native(_)));
    let utf8_args: Option<Vec<String>> = command
        .get_args()
        .map(|a| a.to_str().map(str::to_owned))
        .collect();
    if let Some(args) = &utf8_args {
        if let Some(obs) = observations
            && args.iter().any(|a| a == "-E")
            && !args.iter().any(|a| a == "-o" || a == "-depfile")
            && let Ok((ok, stdout, stderr)) =
                crate::inproc::preprocess(Path::new(command.get_program()), &root, args, obs)
        {
            return Ok((
                std::process::Output {
                    status: exit_status_from_ok(ok),
                    stdout,
                    stderr,
                },
                obs.clone(),
            ));
        }
        if let Some(mode) = in_process
            && observations.is_none()
            && let Ok(Some(res)) = crate::inproc::try_compile_checked(
                Path::new(command.get_program()),
                &root,
                args,
                mode,
                None,
                false,
            )
        {
            CHECKED_ROUTE.with(|route| {
                if route.borrow().is_some() {
                    route.replace(Some(res.route.to_vec()));
                }
            });
            write_depfiles(&res.dependencies)?;
            return Ok((
                std::process::Output {
                    status: exit_status_from_ok(true),
                    stdout: res.stdout,
                    stderr: res.stderr,
                },
                res.observations,
            ));
        }
    }
    let fallback_checked = if in_process.is_some() && observations.is_none() {
        mark_checked_route_ordinary();
        None
    } else {
        checked_import
    };
    match compile_admitted(command, observations, fallback_checked, work, false) {
        Err(error) if error.downcast_ref::<crate::compile_memory::Pressure>()
            .is_some_and(|pressure| pressure.concurrent) =>
        {
            compile_admitted(command, observations, fallback_checked, work, true)
        }
        first => first,
    }
}

fn compile_admitted(
    command: &Command,
    observations: Option<&Observations>,
    checked_import: Option<CheckedImport<'_>>,
    work: crate::compile_memory::SlangWork,
    alone: bool,
) -> Result<(std::process::Output, Observations)> {
    #[cfg(test)]
    let checked_import = checked_import.filter(|_| !ORDINARY_ONLY.get());
    let permit = crate::compile_memory::slang(work, observations, alone);
    let root = command
        .get_current_dir()
        .context("Slang request must have an owned working directory")?
        .to_path_buf();
    let mut state = State::new(root, observations, None);
    let adapter = adapter()?;
    // Replacing a toolchain/adapter or changing loader search state cannot keep
    // using the previously loaded compiler. Unidentifiable loaders get one-shot workers.
    let key = Compiler::new(command.get_program()).checked(None)?.and_then(|toolchain| {
        let mut hash = blake3::Hasher::new();
        hash.update(toolchain.as_bytes());
        hash.update(adapter.as_os_str().as_encoded_bytes());
        hash.update(adapter_identity().ok()?.digest().as_bytes());
        Some(hash.finalize())
    });
    let retained = WORKER.with(|slot| slot.borrow_mut().0.take());
    let mut worker = match retained {
        Some((previous, mut worker)) if Some(previous) == key => {
            let reusable = worker.idle.take().is_none_or(crate::compile_memory::Idle::resume);
            if reusable && worker.child.try_wait()?.is_none() {
                worker
            } else {
                drop(worker);
                take_live_pooled_worker(key, command, &adapter)?
            }
        }
        other => {
            if let Some((previous, worker)) = other {
                return_pooled_worker(previous, worker);
            }
            take_live_pooled_worker(key, command, &adapter)?
        }
    };
    let watch = permit.watch_child(worker.child.id());
    let input = &mut worker.input;
    let output = &mut worker.output;
    let exchange = (|| -> Result<i32> {
        if let Some(mode) = checked_import {
            let tag = if CHECKED_ROUTE.with(|route| route.borrow().is_some()) { b"T" } else { b"M" };
            input.write_all(tag)?;
            put(input, mode.wire_name().as_bytes())?;
        } else {
            input.write_all(b"C")?;
        }
        put(input, compiler_path(&state.root).as_bytes())?;
        input.write_all(&(command.get_args().count() as u64).to_le_bytes())?;
        for arg in command.get_args() {
            put(input, arg.to_str().context("Slang argument is not UTF-8")?.as_bytes())?;
        }
        input.flush()?;
        loop {
            let mut tag = [0];
            output.read_exact(&mut tag)?;
            match tag[0] {
                b'R' => {
                    let op = integer(&mut *output)? as i32;
                    let name = String::from_utf8(bytes(&mut *output)?)?;
                    let extra = String::from_utf8(bytes(&mut *output)?)?;
                    let result = state.read(op, &name, Some(&extra));
                    input.write_all(
                        &result
                            .as_ref()
                            .map_or(u64::MAX, |b| b.len() as u64)
                            .to_le_bytes(),
                    )?;
                    if let Some(bytes) = result {
                        input.write_all(&bytes)?;
                    }
                    input.flush()?;
                }
                b'E' => {
                    let channel = integer(&mut *output)?;
                    let name = String::from_utf8(bytes(&mut *output)?)?;
                    let bytes = bytes(&mut *output)?;
                    match channel {
                        1 => state.stdout.extend(bytes),
                        2 => state.stderr.extend(bytes),
                        3 => {
                            let name = state.absolute(path(&name));
                            state
                                .dependencies
                                .entry(name)
                                .or_default()
                                .push(path(&String::from_utf8(bytes)?));
                        }
                        4 => { CHECKED_ROUTE.with(|route| route.replace(Some(bytes))); }
                        _ => bail!("unknown Slang output channel"),
                    }
                }
                b'D' => return Ok(integer(&mut *output)? as u32 as i32),
                _ => bail!("invalid Slang filesystem protocol"),
            }
        }
    })();
    if let Some(pressure) = watch.pressure() {
        return Err(pressure.into());
    }
    if exchange.is_err() {
        let _ = worker.child.kill();
        let _ = worker.child.wait();
        if let Some(thread) = worker.diagnostics.take() { let _ = thread.join(); }
    }
    state.stderr.extend(std::mem::take(&mut *worker.stderr.lock().unwrap()));
    let status = exchange.with_context(|| format!(
        "Slang filesystem adapter: {}", String::from_utf8_lossy(&state.stderr)))?;
    // Large workers retain Slang allocator pages after the request. Reap
    // before releasing the permit or handing the code to an in-process driver.
    if status >= 0 && let Some(key) = key && let Some(idle) = crate::compile_memory::retain(worker.child.id()) {
        worker.idle = Some(idle);
        WORKER.with(|slot| slot.borrow_mut().0 = Some((key, worker)));
    } else {
        drop(worker);
    }
    if status < 0 && state.stderr.is_empty() {
        state
            .stderr
            .extend_from_slice(format!("Slang API returned {status:#x}").as_bytes());
    }
    ensure!(
        state.unobserved.is_empty(),
        "Slang replay requested uncaptured filesystem inputs: {:?}",
        state.unobserved
    );
    if status >= 0 {
        for (path, deps) in &state.dependencies {
            let mut text = String::from("output:");
            for dep in deps {
                text.push(' ');
                text.push_str(
                    &dep.to_string_lossy()
                        .replace('\\', "\\\\")
                        .replace(' ', "\\ ")
                        .replace('#', "\\#"),
                );
            }
            text.push('\n');
            fs::write(path, text)?;
        }
    }
    #[cfg(unix)]
    let status = {
        use std::os::unix::process::ExitStatusExt;
        std::process::ExitStatus::from_raw(if status >= 0 { 0 } else { 1 << 8 })
    };
    #[cfg(windows)]
    let status = {
        use std::os::windows::process::ExitStatusExt;
        std::process::ExitStatus::from_raw(if status >= 0 { 0 } else { 1 })
    };
    Ok((
        std::process::Output {
            status,
            stdout: state.stdout,
            stderr: state.stderr,
        },
        state.observations,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retained_worker_thread_teardown() -> Result<()> {
        const CHILD: &str = "VORK_TEST_WORKER_THREAD_TEARDOWN";
        const TEST: &str = "filesystem::tests::retained_worker_thread_teardown";
        if std::env::var_os(CHILD).is_some() {
            let thread = std::thread::spawn(|| -> Result<()> {
                let compiler = Compiler::discover();
                let output = compiler.prepare_modules(
                    &[("main", "[numthreads(1,1,1)] void main() {}")],
                    "main", &[("main", "compute")], &["-target", "spirv"],
                )?.compile()?;
                ensure!(!output.is_empty(), "empty compiler output");
                WORKER.with(|slot| assert!(slot.borrow().0.is_some()));
                eprintln!("compiled; exiting thread with retained companion");
                Ok(())
            });
            thread.join().expect("compiler thread panicked")?;
            assert!(!worker_pool().lock().unwrap().is_empty());
            worker_pool().lock().unwrap().clear();
            return Ok(());
        }
        // Keep a Windows loader-lock regression from hanging the test runner.
        let mut child = Command::new(std::env::current_exe()?)
            .args(["--exact", TEST, "--nocapture"])
            .env(CHILD, "1")
            .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut timed_out = false;
        while child.try_wait()?.is_none() {
            if std::time::Instant::now() >= deadline {
                timed_out = true;
                child.kill()?;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let result = child.wait_with_output()?;
        ensure!(!timed_out && result.status.success(),
            "retained worker teardown (timed out: {timed_out}): {}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr));
        Ok(())
    }

    #[test]
    fn retained_global_session_keeps_requests_isolated() -> Result<()> {
        isolate_worker(|| {
            let compiler = Compiler::discover();
            let build = |value: &str| -> Result<Vec<u8>> {
                compiler.prepare_modules(&[
                    ("main", "import helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}"),
                    ("helper", &format!("public float value() {{ return {value}; }}")),
                ], "main", &[("main", "compute")], &["-target", "spirv"])?.compile()
            };
            let first = build("0.25")?;
            let pid = WORKER.with(|slot| slot.borrow().0.as_ref().unwrap().1.child.id());
            let second = build("0.75")?;
            assert_ne!(first, second, "a retained module hid changed source");
            assert_eq!(first, build("0.25")?);
            assert_eq!(pid, WORKER.with(|slot| slot.borrow().0.as_ref().unwrap().1.child.id()));
            // A killed compiler must be replaced without retaining any request state.
            WORKER.with(|slot| -> Result<()> {
                let mut slot = slot.borrow_mut();
                let worker = &mut slot.0.as_mut().unwrap().1;
                drop(worker.idle.take());
                worker.child.kill()?;
                worker.child.wait()?;
                Ok(())
            })?;
            assert_eq!(first, build("0.25")?);
            assert_ne!(pid, WORKER.with(|slot| slot.borrow().0.as_ref().unwrap().1.child.id()));
            Ok(())
        })
    }

    #[test]
    fn replay_rejects_unrecorded_queries() -> Result<()> {
        let compiler = Compiler::discover();
        let work = Workspace::new()?;
        let source = work.0.join("main.slang");
        fs::write(&source, "[numthreads(1,1,1)] void main(){}")?;
        let mut command = Command::new(&compiler.executable);
        command.current_dir(&work.0).arg(&source).args([
            "-target",
            "spirv",
            "-entry",
            "main",
            "-no-codegen",
        ]);
        let (_, mut observations) = compile(&command, None, crate::compile_memory::SlangWork::Frontend)?;
        observations.remove(&Query {
            op: 0,
            path: source,
        });
        let error = compile(&command, Some(&observations), crate::compile_memory::SlangWork::Frontend).unwrap_err();
        assert!(
            error.to_string().contains("uncaptured filesystem inputs"),
            "{error:#}"
        );
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn replaced_process_executable_keeps_companion_discovery() -> Result<()> {
        const CHILD: &str = "VORK_TEST_REPLACED_EXECUTABLE";
        if std::env::var_os(CHILD).is_some() {
            fs::remove_file(std::env::current_exe()?)?;
            let compiler = Compiler::discover();
            let modules = [("main","RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=0.25;}")];
            let prepared = compiler.prepare_modules(
                &modules,
                "main",
                &[("main", "compute")],
                &["-target", "spirv"],
            )?;
            assert!(!prepared.compile()?.is_empty());
            return Ok(());
        }
        let work = Workspace::new()?;
        let executable = work.0.join("test-runner");
        // Keep writable executable descriptors out of this multithreaded
        // process: another test's fork can inherit one until exec and make
        // our immediate launch fail with ETXTBSY, even with close-on-exec.
        // Waiting for a separate copier closes its descriptors before launch.
        for (source, destination) in [
            (std::env::current_exe()?, executable.clone()),
            (adapter()?, work.0.join("vork-slang-filesystem")),
        ] {
            let copied = Command::new("cp").arg(source).arg(destination).status()?;
            ensure!(copied.success(), "copy test executable: {copied}");
        }
        let result = Command::new(executable)
            .args([
                "--exact",
                "filesystem::tests::replaced_process_executable_keeps_companion_discovery",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        ensure!(
            result.status.success(),
            "unlinked executable: {}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(())
    }

    #[test]
    fn windows_canonical_path_representation() {
        assert_eq!(
            compiler_path(Path::new(r"\\?\C:\shot café\palette.slang")),
            "C:/shot café/palette.slang"
        );
        assert_eq!(
            compiler_path(Path::new(r"\\?\UNC\server\shot\palette.slang")),
            "//server/shot/palette.slang"
        );
    }

    #[test]
    fn revision_and_export_resolve_the_same_compiler_input() {
        let relative = Path::new("Cargo.toml");
        let absolute = std::path::absolute(relative).unwrap();
        let export = vork_inputs::ExportBytes::default();
        let exported = export.read(relative).unwrap();
        export.seal();
        let _export = vork_inputs::Receipt::for_export(export).enter();
        for observation in [Some(Some(b"published".to_vec())), Some(None), None] {
            let mut files = Observations::new();
            if let Some(value) = &observation {
                files.insert(Query { op: 0, path: absolute.clone() }, value.clone());
            }
            let _revision = RevisionFiles::new(files).enter();
            let expected = observation.unwrap_or_else(|| Some(exported.to_vec()));
            for path in [relative, &absolute] {
                let direct = RevisionFiles::read(path);
                if expected.is_none() {
                    assert_eq!(direct.as_ref().unwrap_err().kind(), std::io::ErrorKind::NotFound);
                }
                assert_eq!(direct.ok(), expected);
                assert_eq!(observe(&Query { op: 0, path: path.into() }), expected);
            }
        }

        // A sealed export rejects an unadmitted file even when it exists locally.
        let unadmitted = Path::new("src/lib.rs");
        assert!(unadmitted.is_file());
        assert_eq!(RevisionFiles::read(unadmitted).unwrap_err().kind(), std::io::ErrorKind::Other);
        assert_eq!(observe(&Query { op: 0, path: unadmitted.into() }), None);
    }

    #[test]
    fn adapter_path_resolves_legacy_and_nightly_cargo_layouts() -> Result<()> {
        let work = Workspace::new()?;
        let profile = work.0.join("release");
        fs::create_dir_all(&profile)?;
        let companion = profile.join("vork-slang-filesystem");
        fs::write(&companion, b"adapter")?;

        let matching_exes = [
            profile.join("vork"),
            profile.join("examples/profile_conformance"),
            profile.join("deps/vork_render-048dae7edb6e1474"),
            profile.join("build/vork-render-3efe3ae0ad1c718d/build-script-build"),
            profile.join("build/vork-render-3efe3ae0ad1c718d/build-script-custom.exe"),
            profile.join("build/vork-render/88fb7e1c98434119/out/build_script_build"),
            profile.join("build/vork-render/88fb7e1c98434119/out/build_script_custom.exe"),
            profile.join("build/vork-render/048dae7edb6e1474/out/shader_contracts-048dae7edb6e1474"),
        ];
        for exe in &matching_exes {
            assert_eq!(
                adapter_path_for(exe, "vork-slang-filesystem").as_deref(),
                Some(companion.as_path()),
                "failed to resolve companion for {}",
                exe.display(),
            );
        }

        // Relocated or non-Cargo layouts must not fall back to an unrelated ancestor.
        let non_matching_exes = [
            profile.join("nested/vork"),
            profile.join("build/vork-render/not-a-hash/out/vork"),
            work.0.join("relocated/vork"),
        ];
        for exe in &non_matching_exes {
            assert_eq!(
                adapter_path_for(exe, "vork-slang-filesystem"),
                None,
                "unexpectedly resolved companion for {}",
                exe.display(),
            );
        }
        Ok(())
    }
}
