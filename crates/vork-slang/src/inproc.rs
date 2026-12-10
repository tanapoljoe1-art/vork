//! In-process per-thread libslang session pool for checked material compilation,
//! token preprocessing (-E), and stdlib .slang-module precompilation.
use super::filesystem::{self, CheckedImport, Observations, VirtualFiles};
use super::*;
use std::ffi::{CStr, CString, c_char, c_int, c_void};

#[repr(C)]
struct VorkInprocWorker {
    _private: [u8; 0],
}

type ReadFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const c_char,
    *const c_char,
    *mut *const u8,
    *mut usize,
) -> c_int;

type EmitFn = unsafe extern "C" fn(*mut c_void, c_int, *const c_char, *const c_void, usize);

unsafe extern "C" {
    fn vork_slang_inproc_create(
        library: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut VorkInprocWorker;
    fn vork_slang_inproc_destroy(worker: *mut VorkInprocWorker);
    fn vork_slang_inproc_compile(
        worker: *mut VorkInprocWorker,
        compiler_dir: *const c_char,
        material_module: *const c_char,
        argc: c_int,
        argv: *const *const c_char,
        context: *mut c_void,
        read: ReadFn,
        emit: EmitFn,
        in_memory_output: c_int,
    ) -> c_int;
    fn vork_slang_inproc_preprocess(
        worker: *mut VorkInprocWorker,
        compiler_dir: *const c_char,
        argc: c_int,
        argv: *const *const c_char,
        context: *mut c_void,
        read: ReadFn,
        emit: EmitFn,
    ) -> c_int;
    fn vork_slang_inproc_precompile(
        worker: *mut VorkInprocWorker,
        compiler_dir: *const c_char,
        argc: c_int,
        argv: *const *const c_char,
        mod_count: c_int,
        mod_names: *const *const c_char,
        context: *mut c_void,
        read: ReadFn,
        emit: EmitFn,
    ) -> c_int;
}

struct InprocWorker(*mut VorkInprocWorker);
// Each VorkInprocWorker owns a private IGlobalSession and CheckedSlots and is
// never accessed concurrently; moving it between threads via the idle pool is safe.
unsafe impl Send for InprocWorker {}

impl Drop for InprocWorker {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { vork_slang_inproc_destroy(self.0) };
        }
    }
}

impl InprocWorker {
    fn create(library: &Path) -> Result<Self> {
        let lib_c = CString::new(filesystem::compiler_path(library))?;
        let mut err_buf = [0u8; 512];
        let ptr = unsafe {
            vork_slang_inproc_create(
                lib_c.as_ptr(),
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if ptr.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            bail!("in-process Slang init failed: {msg}");
        }
        Ok(Self(ptr))
    }
}

struct ThreadInproc(Option<(blake3::Hash, InprocWorker)>);

impl Drop for ThreadInproc {
    fn drop(&mut self) {
        if let Some((key, worker)) = self.0.take() {
            return_pooled(key, worker);
        }
    }
}

thread_local! {
    static WORKER: std::cell::RefCell<ThreadInproc> = const { std::cell::RefCell::new(ThreadInproc(None)) };
    #[cfg(test)]
    static SKIP_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

static POOL: std::sync::OnceLock<Mutex<Vec<(blake3::Hash, InprocWorker)>>> =
    std::sync::OnceLock::new();

fn pool() -> &'static Mutex<Vec<(blake3::Hash, InprocWorker)>> {
    POOL.get_or_init(|| Mutex::new(Vec::new()))
}

fn take_pooled(key: blake3::Hash) -> Option<InprocWorker> {
    #[cfg(test)]
    if SKIP_POOL.get() {
        return None;
    }
    let mut guard = pool().lock().unwrap_or_else(|e| e.into_inner());
    let idx = guard.iter().rposition(|(k, _)| *k == key)?;
    Some(guard.remove(idx).1)
}

fn return_pooled(key: blake3::Hash, worker: InprocWorker) {
    #[cfg(test)]
    if SKIP_POOL.get() {
        return;
    }
    let limit = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(16);
    let mut guard = pool().lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|(k, _)| *k == key);
    if guard.len() < limit {
        guard.push((key, worker));
    }
}

#[cfg(test)]
pub(super) fn isolate_guard() -> impl Drop {
    let prev_skip = SKIP_POOL.replace(true);
    let prev_worker = WORKER.with(|slot| slot.borrow_mut().0.take());
    struct Guard(bool, Option<(blake3::Hash, InprocWorker)>);
    impl Drop for Guard {
        fn drop(&mut self) {
            WORKER.with(|slot| slot.borrow_mut().0 = self.1.take());
            SKIP_POOL.set(self.0);
        }
    }
    Guard(prev_skip, prev_worker)
}

fn with_worker<T>(
    executable: &Path,
    run: impl FnOnce(&mut InprocWorker, &Path) -> Result<T>,
) -> Result<T> {
    let lib = filesystem::library_path(executable)?;
    let compiler_dir = executable
        .canonicalize()?
        .parent()
        .context("Slang compiler directory")?
        .to_path_buf();
    let key = blake3::hash(lib.as_os_str().as_encoded_bytes());
    let retained = WORKER.with(|slot| slot.borrow_mut().0.take());
    let mut worker = match retained {
        Some((prev, w)) if prev == key => w,
        other => {
            if let Some((prev, w)) = other {
                return_pooled(prev, w);
            }
            match take_pooled(key) {
                Some(w) => w,
                None => InprocWorker::create(&lib)?,
            }
        }
    };
    let result = run(&mut worker, &compiler_dir);
    WORKER.with(|slot| slot.borrow_mut().0 = Some((key, worker)));
    result
}

pub(super) struct InMemoryResult {
    pub output_code: Vec<u8>,
    pub effects_code: Vec<u8>,
    pub reflection_json: Vec<u8>,
    pub reflection_decls: Vec<u8>,
    pub surface_return: Vec<u8>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub dependencies: BTreeMap<PathBuf, Vec<PathBuf>>,
    pub observations: Observations,
    pub route: &'static [u8],
}

struct CallbackContext<'a> {
    state: &'a mut filesystem::State,
    answer: Vec<u8>,
    output_code: Vec<u8>,
    effects_code: Vec<u8>,
    reflection_json: Vec<u8>,
    reflection_decls: Vec<u8>,
    surface_return: Vec<u8>,
    precompiled: BTreeMap<String, Vec<u8>>,
}

unsafe extern "C" fn read_cb(
    ctx: *mut c_void,
    op: c_int,
    name: *const c_char,
    extra: *const c_char,
    out_data: *mut *const u8,
    out_size: *mut usize,
) -> c_int {
    let ctx = unsafe { &mut *(ctx as *mut CallbackContext<'_>) };
    let name_str = if name.is_null() {
        ""
    } else {
        match unsafe { CStr::from_ptr(name) }.to_str() {
            Ok(s) => s,
            Err(_) => return -1,
        }
    };
    let extra_str = if extra.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(extra) }.to_str().ok()
    };
    match ctx.state.read(op, name_str, extra_str) {
        Some(bytes) => {
            ctx.answer = bytes;
            unsafe {
                *out_data = ctx.answer.as_ptr();
                *out_size = ctx.answer.len();
            }
            0
        }
        None => -1,
    }
}

unsafe extern "C" fn emit_cb(
    ctx: *mut c_void,
    channel: c_int,
    name: *const c_char,
    data: *const c_void,
    size: usize,
) {
    let ctx = unsafe { &mut *(ctx as *mut CallbackContext<'_>) };
    let slice = if size == 0 || data.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data as *const u8, size) }
    };
    match channel {
        1 => ctx.state.stdout.extend_from_slice(slice),
        2 => ctx.state.stderr.extend_from_slice(slice),
        3 => {
            if !name.is_null()
                && let (Ok(depfile), Ok(dep)) = (
                    unsafe { CStr::from_ptr(name) }.to_str(),
                    std::str::from_utf8(slice),
                )
            {
                ctx.state.record_dependency(depfile, dep);
            }
        }
        5 => ctx.output_code.extend_from_slice(slice),
        6 => ctx.reflection_json.extend_from_slice(slice),
        7 => ctx.reflection_decls.extend_from_slice(slice),
        8 => {
            if !name.is_null()
                && let Ok(mod_name) = unsafe { CStr::from_ptr(name) }.to_str()
            {
                ctx.precompiled.insert(mod_name.to_owned(), slice.to_vec());
            }
        }
        9 => ctx.effects_code.extend_from_slice(slice),
        10 => ctx.surface_return.extend_from_slice(slice),
        _ => {}
    }
}

/// Attempt a checked compilation in-process.
/// Returns `Ok(Some(result))` when handled in-process, `Ok(None)` when declined
/// (caller must fall back to ordinary request).
pub(super) fn try_compile_checked(
    executable: &Path,
    root: &Path,
    args: &[String],
    mode: CheckedImport<'_>,
    virtual_files: Option<VirtualFiles>,
    in_memory_output: bool,
) -> Result<Option<InMemoryResult>> {
    let mode_c = CString::new(mode.wire_name())?;
    let c_args: Vec<CString> = args
        .iter()
        .map(|a| CString::new(a.as_str()))
        .collect::<std::result::Result<_, _>>()?;
    let ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();

    with_worker(executable, |worker, compiler_dir| {
        let dir_c = CString::new(filesystem::compiler_path(compiler_dir))?;
        let mut state = filesystem::State::new(root.to_path_buf(), None, virtual_files);
        let mut ctx = CallbackContext {
            state: &mut state,
            answer: Vec::new(),
            output_code: Vec::new(),
            effects_code: Vec::new(),
            reflection_json: Vec::new(),
            reflection_decls: Vec::new(),
            surface_return: Vec::new(),
            precompiled: BTreeMap::new(),
        };
        let status = unsafe {
            vork_slang_inproc_compile(
                worker.0,
                dir_c.as_ptr(),
                mode_c.as_ptr(),
                ptrs.len() as c_int,
                ptrs.as_ptr(),
                (&mut ctx as *mut CallbackContext<'_>) as *mut c_void,
                read_cb,
                emit_cb,
                i32::from(in_memory_output),
            )
        };
        if status <= 0 {
            return Ok(None);
        }
        let route = if status == 1 {
            b"fresh".as_slice()
        } else {
            b"reused".as_slice()
        };
        let output_code = ctx.output_code;
        let effects_code = ctx.effects_code;
        let reflection_json = ctx.reflection_json;
        let reflection_decls = ctx.reflection_decls;
        let surface_return = ctx.surface_return;
        Ok(Some(InMemoryResult {
            output_code,
            effects_code,
            reflection_json,
            reflection_decls,
            surface_return,
            stdout: state.stdout,
            stderr: state.stderr,
            dependencies: state.dependencies,
            observations: state.observations,
            route,
        }))
    })
}

/// Run Slang `-E` token preprocessing in-process against a recorded observation
/// snapshot (zero child process spawn, zero IPC).
pub(super) fn preprocess(
    executable: &Path,
    root: &Path,
    args: &[String],
    observations: &Observations,
) -> Result<(bool, Vec<u8>, Vec<u8>)> {
    let c_args: Vec<CString> = args
        .iter()
        .map(|a| CString::new(a.as_str()))
        .collect::<std::result::Result<_, _>>()?;
    let ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();

    with_worker(executable, |worker, compiler_dir| {
        let dir_c = CString::new(filesystem::compiler_path(compiler_dir))?;
        let mut state = filesystem::State::new(root.to_path_buf(), Some(observations), None);
        let mut ctx = CallbackContext {
            state: &mut state,
            answer: Vec::new(),
            output_code: Vec::new(),
            effects_code: Vec::new(),
            reflection_json: Vec::new(),
            reflection_decls: Vec::new(),
            surface_return: Vec::new(),
            precompiled: BTreeMap::new(),
        };
        let status = unsafe {
            vork_slang_inproc_preprocess(
                worker.0,
                dir_c.as_ptr(),
                ptrs.len() as c_int,
                ptrs.as_ptr(),
                (&mut ctx as *mut CallbackContext<'_>) as *mut c_void,
                read_cb,
                emit_cb,
            )
        };
        ensure!(
            state.unobserved.is_empty(),
            "Slang preprocess requested uncaptured inputs: {:?}",
            state.unobserved
        );
        Ok((status == 0, state.stdout, state.stderr))
    })
}

/// Precompile built-in library modules into serialized `.slang-module` IR blobs.
pub(super) fn precompile_modules(
    executable: &Path,
    root: &Path,
    args: &[String],
    mod_names: &[&str],
    virtual_files: VirtualFiles,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let c_args: Vec<CString> = args
        .iter()
        .map(|a| CString::new(a.as_str()))
        .collect::<std::result::Result<_, _>>()?;
    let arg_ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
    let c_mods: Vec<CString> = mod_names
        .iter()
        .map(|m| CString::new(*m))
        .collect::<std::result::Result<_, _>>()?;
    let mod_ptrs: Vec<*const c_char> = c_mods.iter().map(|s| s.as_ptr()).collect();

    with_worker(executable, |worker, compiler_dir| {
        let dir_c = CString::new(filesystem::compiler_path(compiler_dir))?;
        let mut state = filesystem::State::new(root.to_path_buf(), None, Some(virtual_files));
        let mut ctx = CallbackContext {
            state: &mut state,
            answer: Vec::new(),
            output_code: Vec::new(),
            effects_code: Vec::new(),
            reflection_json: Vec::new(),
            reflection_decls: Vec::new(),
            surface_return: Vec::new(),
            precompiled: BTreeMap::new(),
        };
        let status = unsafe {
            vork_slang_inproc_precompile(
                worker.0,
                dir_c.as_ptr(),
                arg_ptrs.len() as c_int,
                arg_ptrs.as_ptr(),
                mod_ptrs.len() as c_int,
                mod_ptrs.as_ptr(),
                (&mut ctx as *mut CallbackContext<'_>) as *mut c_void,
                read_cb,
                emit_cb,
            )
        };
        ensure!(
            status == 0,
            "Slang stdlib precompile failed: {}",
            String::from_utf8_lossy(&state.stderr)
        );
        Ok(ctx.precompiled)
    })
}
