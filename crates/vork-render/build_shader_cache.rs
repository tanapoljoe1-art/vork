//! Cargo owns OUT_DIR and serializes writers. Publish a receipt only after
//! Slang and native postprocessing have both finished.
use std::{collections::BTreeMap, ffi::OsStr, fs, path::{Path, PathBuf}, process::Command, sync::Mutex};

fn part(hash: &mut blake3::Hasher, bytes: &[u8]) {
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

pub fn compiler() -> PathBuf {
    println!("cargo:rerun-if-env-changed=VORK_SLANGC");
    let exe = std::env::var_os("VORK_SLANGC").map(PathBuf::from)
        .unwrap_or_else(|| format!("slangc{}", std::env::consts::EXE_SUFFIX).into());
    if exe.components().count() > 1 { return exe.canonicalize().expect("resolve VORK_SLANGC"); }
    std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .map(|dir| dir.join(&exe)).find(|path| path.is_file()).expect("install pinned slangc or set VORK_SLANGC")
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    files
}

fn compiler_file(hash: &mut blake3::Hasher, path: &Path) {
    println!("cargo:rerun-if-changed={}", path.display());
    part(hash, path.file_name().unwrap().as_encoded_bytes());
    if path.is_dir() {
        for child in files(path) { compiler_file(hash, &child); }
    } else {
        part(hash, &fs::read(path).unwrap());
    }
}

pub fn toolchain(exe: &Path) -> blake3::Hasher {
    let mut hash = blake3::Hasher::new();
    compiler_file(&mut hash, exe);
    // The release proxy delegates to this executable outside its copied layout.
    println!("cargo:rerun-if-env-changed=VORK_BUILD_REAL_SLANGC");
    if let Some(real) = std::env::var_os("VORK_BUILD_REAL_SLANGC") {
        compiler_file(&mut hash, Path::new(&real));
    }
    let bin = exe.parent().unwrap();
    let lib = bin.join("../lib");
    for dir in [bin, &lib] {
        if dir.is_dir() {
            println!("cargo:rerun-if-changed={}", dir.display());
            for path in files(dir) {
                let name = path.file_name().unwrap().to_string_lossy().to_ascii_lowercase();
                if name.starts_with("slang") || name.starts_with("libslang") {
                    compiler_file(&mut hash, &path);
                }
            }
        }
    }
    hash
}

pub struct Cache {
    common: blake3::Hasher,
    digests: Mutex<BTreeMap<PathBuf, blake3::Hash>>,
    shared: Option<SharedCache>,
}

struct SharedCache {
    root: PathBuf,
    identity: PathBuf,
    // Apple can strip DYLD_* when launching the system Python. Slang must
    // still receive the original Cargo loader path.
    dyld_fallback: Option<std::ffi::OsString>,
}

const SHARED_SCRIPT: &str = "../../scripts/slang-cache.py";

impl SharedCache {
    fn new(out: &Path, compiler: &Path) -> Option<Self> {
        println!("cargo:rerun-if-env-changed=VORK_SLANG_SHARED_CACHE");
        let root = PathBuf::from(std::env::var_os("VORK_SLANG_SHARED_CACHE")?);
        if !root.is_absolute() || std::env::var_os("VORK_BUILD_CACHE_SCRIPT").is_some()
            || std::env::vars_os().any(|(name, _)| {
                name.as_encoded_bytes().starts_with(b"DYLD_") && name != "DYLD_FALLBACK_LIBRARY_PATH"
            }) {
            return None;
        }
        println!("cargo:rerun-if-changed={SHARED_SCRIPT}");
        println!("cargo:rerun-if-changed=../../scripts/shader_compiler.py");
        let identity = out.join("shared-slang-compiler.json");
        let result = Command::new("python3").args([SHARED_SCRIPT, "--identity"])
            .arg(compiler).env("PYTHONDONTWRITEBYTECODE", "1")
            .output().ok().filter(|output| output.status.success());
        if let Some(result) = result && fs::write(&identity, result.stdout).is_ok() {
            return Some(Self {
                root,
                identity,
                dyld_fallback: std::env::var_os("DYLD_FALLBACK_LIBRARY_PATH"),
            });
        }
        println!("cargo:warning=Shared Slang cache unavailable; compiling directly");
        None
    }
}

impl Cache {
    pub fn new(mut common: blake3::Hasher, includes: &[&Path], out: &Path, compiler: &Path) -> Self {
        // Commands use relative source and include paths, while Slang records
        // resolved paths in its depfile. A shared OUT_DIR may have receipts
        // from a different, still-present checkout.
        part(&mut common, std::env::current_dir().unwrap().as_os_str().as_encoded_bytes());
        // A newly added file can shadow a previously resolved import. Hash
        // search names as well as the bytes of Slang's actual dependencies.
        fn names(hash: &mut blake3::Hasher, dir: &Path) {
            for path in files(dir) {
                if path.is_dir() { names(hash, &path); }
                else if matches!(path.extension().and_then(OsStr::to_str), Some("slang" | "slangh" | "h" | "hlsl")) {
                    part(hash, path.as_os_str().as_encoded_bytes());
                }
            }
        }
        for dir in includes { names(&mut common, dir); }
        Self { common, digests: Default::default(), shared: SharedCache::new(out, compiler) }
    }

    pub fn prune_shared(&self) {
        if let Some(shared) = &self.shared {
            let _ = Command::new("python3").args([SHARED_SCRIPT, "--prune"]).arg(&shared.root)
                .env("PYTHONDONTWRITEBYTECODE", "1").status();
        }
    }

    fn key(&self, command: &Command, depfile: &Path) -> Option<String> {
        let mut hash = self.common.clone();
        for arg in command.get_args() { part(&mut hash, arg.as_encoded_bytes()); }
        let deps = fs::read_to_string(depfile).ok()?;
        let paths = depfile::depfile_paths(&deps);
        if paths.is_empty() { return None; }
        let mut memo = self.digests.lock().unwrap();
        for path in paths {
            let digest = match memo.entry(path) {
                std::collections::btree_map::Entry::Occupied(e) => *e.get(),
                std::collections::btree_map::Entry::Vacant(e) => {
                    let bytes = fs::read(e.key()).ok()?;
                    *e.insert(blake3::hash(&bytes))
                }
            };
            hash.update(digest.as_bytes());
        }
        Some(hash.finalize().to_string())
    }

    pub fn compile(&self, mut command: Command, output: &Path, log: &Path,
        reflection: Option<&Path>, finish: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        let suffix = |extension: &str| {
            let mut path = output.as_os_str().to_owned();
            path.push(extension);
            PathBuf::from(path)
        };
        let deps = suffix(".d");
        let receipt = suffix(".key");
        command.arg("-depfile").arg(&deps);
        if output.is_file() && reflection.is_none_or(Path::is_file)
            && let Ok(old) = fs::read_to_string(&receipt)
            && self.key(&command, &deps).as_ref() == Some(&old) { return Ok(()); }
        if receipt.exists() { fs::remove_file(&receipt).map_err(|e| e.to_string())?; }
        let mut work = if let Some(shared) = &self.shared && reflection.is_some() {
            let mut work = Command::new("python3");
            work.args([SHARED_SCRIPT, "--shared"]).arg(&shared.root).arg(command.get_program())
                .env("PYTHONDONTWRITEBYTECODE", "1")
                .env("VORK_VM_SHADER_CACHE", "0")
                .env("VORK_BUILD_COMPILER_IDENTITY_FILE", &shared.identity);
            if let Some(path) = &shared.dyld_fallback {
                work.env("VORK_BUILD_DYLD_FALLBACK_LIBRARY_PATH", path);
            }
            work
        } else {
            Command::new(command.get_program())
        };
        work.args(command.get_args());
        super::slang::run(work, log)?;
        finish()?;
        if let Some(key) = self.key(&command, &deps) {
            fs::write(receipt, key).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[path = "../vork-slang/src/depfile.rs"]
mod depfile;
