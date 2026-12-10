//! The ambient faces used by a kept Vork text host. Resolve the same directories
//! as fontdb and freeze the bytes before they reach a shaper or a raster cache.
use super::*;
use std::path::Path;
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

type Blobs = Vec<Arc<Vec<u8>>>;

#[derive(Eq, Hash, PartialEq)]
struct Catalog {
    fonts: Blobs,
    baked: Option<BakedCatalog>,
}

#[derive(Clone)]
struct ParsedFace {
    digest: blake3::Hash,
    blob: Option<Arc<Vec<u8>>>,
}

fn read_faces(
    files: &[(PathBuf, Option<Version>)],
    colour_only: bool,
    prior: Option<&Observed>,
) -> (Blobs, HashMap<PathBuf, ParsedFace>, bool) {
    let mut db = fontdb::Database::new();
    let mut seen = HashSet::new();
    let mut blobs = Vec::new();
    let mut parsed = HashMap::new();
    let mut complete = true;
    for (path, version) in files {
        if !seen.insert(path) {
            continue;
        }
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(_) => {
                complete = false;
                continue;
            }
        };
        let digest = version.is_none().then(|| blake3::hash(&bytes));
        if let Some(face) = prior.and_then(|o| o.parsed.get(path))
            .filter(|face| Some(face.digest) == digest)
        {
            blobs.extend(face.blob.iter().cloned());
            parsed.insert(path.clone(), face.clone());
            continue;
        }

        let bytes = Arc::new(bytes);
        // Parse the same bytes that will reach the renderer. An unsupported font
        // has no faces, but its successful read still counts toward completeness.
        let ids = db.load_font_source(fontdb::Source::Binary(bytes.clone()));
        let supported = !ids.is_empty();
        for id in ids {
            db.remove_face(id);
        }
        // A collection can contain both ordinary and colour faces. Keep the
        // blob if any face qualifies, then let the colour reader select faces.
        let count = rustybuzz::ttf_parser::fonts_in_collection(&bytes).unwrap_or(1);
        let blob = (supported
            && (!colour_only || (0..count).any(|index| colour_glyphs::colour_data(&bytes, index))))
            .then_some(bytes);
        blobs.extend(blob.iter().cloned());
        if let Some(digest) = digest {
            parsed.insert(path.clone(), ParsedFace { digest, blob });
        }
    }
    (blobs, parsed, complete)
}

#[path = "discovery.rs"]
mod discovery;

#[derive(Clone, Copy)]
enum Faces {
    Fallback,
    SystemColours,
}

#[derive(PartialEq, Eq)]
struct Version {
    len: u64,
    modified: SystemTime,
    changed: SystemTime,
    identity: (u64, u128),
}

#[cfg(unix)]
fn version(_: &Path, meta: &std::fs::Metadata) -> Option<Version> {
    use std::os::unix::fs::MetadataExt;
    let changed = if meta.ctime() >= 0 {
        UNIX_EPOCH.checked_add(Duration::from_secs(meta.ctime() as u64))?
    } else {
        UNIX_EPOCH.checked_sub(Duration::from_secs(meta.ctime().unsigned_abs()))?
    }.checked_add(Duration::from_nanos(meta.ctime_nsec() as u64))?;
    Some(Version {
        len: meta.len(),
        modified: meta.modified().ok()?,
        changed,
        identity: (meta.dev(), meta.ino().into()),
    })
}

#[cfg(windows)]
fn version(path: &Path, _: &std::fs::Metadata) -> Option<Version> {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        FileBasicInfo, GetFileInformationByHandleEx, GetVolumeInformationByHandleW,
        FILE_BASIC_INFO, FILE_SHARE_DELETE, FILE_SHARE_READ,
    };

    // Query the kernel change time, which advances even when the write time is
    // restored. Exclude open writers so deferred timestamp updates cannot hide edits.
    let file = std::fs::File::options()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
        .open(path)
        .ok()?;
    let handle = file.as_raw_handle();
    let mut filesystem = [0u16; 8];
    let mut basic = FILE_BASIC_INFO::default();
    // SAFETY: the handle is live and each output points to its correctly sized buffer.
    let reliable = unsafe {
        GetVolumeInformationByHandleW(handle, std::ptr::null_mut(), 0,
            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            filesystem.as_mut_ptr(), filesystem.len() as u32) != 0
            && (filesystem[..5].iter().copied().eq("NTFS\0".encode_utf16())
                || filesystem[..5].iter().copied().eq("ReFS\0".encode_utf16()))
            && GetFileInformationByHandleEx(handle, FileBasicInfo,
                (&mut basic as *mut FILE_BASIC_INFO).cast(),
                std::mem::size_of::<FILE_BASIC_INFO>() as u32) != 0
    };
    if !reliable || basic.ChangeTime <= 0 {
        return None;
    }
    let change = u64::try_from(basic.ChangeTime).ok()?;
    let changed = UNIX_EPOCH
        .checked_sub(Duration::from_secs(11_644_473_600))?
        .checked_add(Duration::new(change / 10_000_000, (change % 10_000_000) as u32 * 100))?;
    let metadata = file.metadata().ok()?;
    let identity = vork_inputs::file_identity(&file, &metadata)?;
    Some(Version {
        len: metadata.len(),
        modified: metadata.modified().ok()?,
        changed,
        identity,
    })
}

#[cfg(not(any(unix, windows)))]
fn version(_: &Path, _: &std::fs::Metadata) -> Option<Version> {
    None
}

#[derive(PartialEq, Eq)]
struct Discovery {
    roots: Vec<PathBuf>,
    baked: Option<PathBuf>,
    files: Vec<(PathBuf, Option<Version>)>,
}

impl Discovery {
    fn new(kind: Faces) -> Self {
        let (roots, baked) = match kind {
            Faces::Fallback => (
                resolve_degraded_fallback_dir().into_iter().collect(),
                resolve_catalog_dir(),
            ),
            Faces::SystemColours => (discovery::system_roots(), None),
        };
        Self::scan(roots, baked)
    }

    fn scan(roots: Vec<PathBuf>, baked: Option<PathBuf>) -> Self {
        fn visit(
            dir: &Path,
            seen: &mut HashSet<PathBuf>,
            files: &mut Vec<(PathBuf, Option<Version>)>,
        ) {
            let Ok(target) = dir.canonicalize() else {
                return;
            };
            if !seen.insert(target) {
                return;
            }
            let Ok(entries) = dir.read_dir() else { return };
            for entry in entries.flatten() {
                let path = entry.path();
                let Ok(meta) = path.metadata() else { continue };
                if meta.is_dir() {
                    visit(&path, seen, files);
                } else if meta.is_file() {
                    // fontdb classifies symlinks by the extension of their target.
                    let path = if entry.file_type().is_ok_and(|t| t.is_symlink()) {
                        let Ok(target) = path.canonicalize() else {
                            continue;
                        };
                        target
                    } else {
                        path
                    };
                    if matches!(
                        path.extension().and_then(|e| e.to_str()),
                        Some("ttf" | "TTF" | "ttc" | "TTC" | "otf" | "OTF" | "otc" | "OTC")
                    ) {
                        let version = version(&path, &meta);
                        files.push((path, version));
                    }
                }
            }
        }
        let mut files = Vec::new();
        let mut seen = HashSet::new();
        for dir in &roots {
            visit(dir, &mut seen, &mut files);
        }
        Self {
            roots,
            baked,
            files,
        }
    }
}

struct Binding {
    path: PathBuf,
    overlay: Option<Arc<Vec<u8>>>,
    disk: Option<Version>,
}

impl Binding {
    fn observe(path: &Path) -> Self {
        Self {
            path: path.into(),
            overlay: crate::host::overlay_file(path),
            disk: path.metadata().ok().and_then(|m| version(path, &m)),
        }
    }
    fn current(&self) -> bool {
        let next = Self::observe(&self.path);
        match (&self.overlay, next.overlay) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, &b),
            (None, None) => {
                self.path.extension().is_none_or(|e| e != "font-face")
                    && self.disk.is_some()
                    && self.disk == next.disk
            }
            _ => false,
        }
    }
}

struct CatalogQuery {
    kind: Faces,
    observed: Mutex<Option<Observed>>,
}

struct Observed {
    discovery: Discovery,
    bindings: Vec<Binding>,
    catalog: std::sync::Weak<Catalog>,
    parsed: HashMap<PathBuf, ParsedFace>,
    stable: bool,
}

impl CatalogQuery {
    fn live(&self, discovery: Discovery) -> Arc<Catalog> {
        let mut observed = self.observed.lock().unwrap();
        if let Some(prior) = observed.as_ref() {
            if prior.stable
                && prior.discovery == discovery
                && prior.bindings.iter().all(Binding::current)
            {
                if let Some(catalog) = prior.catalog.upgrade() {
                    return catalog;
                }
            }
        }
        let observed_at = SystemTime::now();
        let (fonts, parsed, mut complete) = read_faces(
            &discovery.files, matches!(self.kind, Faces::SystemColours), observed.as_ref(),
        );
        let mut bindings = Vec::new();
        let baked = discovery.baked.clone().and_then(|dir| {
            read_baked_from(dir, |path| {
                bindings.push(Binding::observe(path));
                match crate::host::read_file_shared(path) {
                    Ok(bytes) => Some(bytes),
                    Err(_) => {
                        complete = false;
                        None
                    }
                }
            })
        });
        let next = Arc::new(Catalog { fonts, baked });
        // Keep the published allocation on a metadata-only change. The receipt
        // owns the strong reference and still compares exact content on a miss.
        let prior = observed.as_ref().and_then(|o| o.catalog.upgrade());
        let catalog = prior.filter(|prior| *prior == next).unwrap_or(next);
        // Do not promote a read from the same coarse timestamp tick as an
        // edit. Re-read once the tick has passed before trusting the witness.
        let old = |v: &Version| {
            observed_at
                .duration_since(v.modified.max(v.changed))
                .is_ok_and(|age| age.as_secs() >= 2)
        };
        let stable = complete
            && discovery
                .files
                .iter()
                .all(|(_, v)| v.as_ref().is_some_and(old))
            && bindings
                .iter()
                .all(|b| b.overlay.is_some() || b.disk.as_ref().is_some_and(old));
        *observed = Some(Observed {
            stable,
            discovery,
            bindings,
            catalog: Arc::downgrade(&catalog),
            parsed,
        });
        catalog
    }
}

impl vork_inputs::Query for CatalogQuery {
    type Value = Arc<Catalog>;
    fn key(&self) -> &Path {
        Path::new(match self.kind {
            Faces::Fallback => "fallback",
            Faces::SystemColours => "system-colours",
        })
    }
    fn read(&self) -> std::io::Result<Self::Value> {
        Ok(self.live(Discovery::new(self.kind)))
    }
}

/// Vector-only hosts never open the ambient catalog. A host that does uses
/// this publication even when it first shapes a later frame on another thread.
#[derive(Clone, Default)]
pub struct FontInputs(Arc<Catalogs>);

#[derive(Default)]
struct Catalogs {
    reads: vork_inputs::Receipt,
    fallback: OnceLock<Arc<Catalog>>,
    system_colours: OnceLock<Arc<Catalog>>,
}

thread_local! {
    static CURRENT: RefCell<Option<FontInputs>> = const { RefCell::new(None) };
}

pub struct FontScope(Option<FontInputs>);
impl Drop for FontScope {
    fn drop(&mut self) {
        CURRENT.with(|slot| slot.replace(self.0.take()));
    }
}

impl FontInputs {
    pub fn current() -> Option<Self> {
        CURRENT.with_borrow(Clone::clone)
    }
    pub fn enter(&self) -> FontScope {
        FontScope(CURRENT.with(|slot| slot.replace(Some(self.clone()))))
    }
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn live_stamp(&self) -> blake3::Hash {
        self.0.reads.live_stamp()
    }

    pub fn refreshed(&self) -> Self {
        if self.0.reads.valid() {
            self.clone()
        } else {
            Self::default()
        }
    }

    fn catalog(&self, kind: Faces) -> &Catalog {
        let slot = match kind {
            Faces::Fallback => &self.0.fallback,
            Faces::SystemColours => &self.0.system_colours,
        };
        slot.get_or_init(|| {
            let _scope = self.0.reads.enter();
            vork_inputs::read(CatalogQuery {
                kind,
                observed: Mutex::default(),
            })
            .expect("font discovery supplies the faces available to the text host")
        })
    }

    pub(super) fn system_colours(&self) -> &Blobs {
        &self.catalog(Faces::SystemColours).fonts
    }

    pub(crate) fn engine(
        &self,
        root: &std::path::Path,
        manifest: &serde_json::Value,
        canvas: bool,
    ) -> DegradedEngine {
        // Vork scene hosts declare only their own text faces. The OS adds colour glyphs only.
        debug_assert!(!manifest_allows_system_fonts(manifest));
        let snapshot = self.catalog(Faces::Fallback);
        let mut db = fontdb::Database::new();
        for blob in &snapshot.fonts {
            db.load_font_source(fontdb::Source::Binary(blob.clone()));
        }
        let mut engine = compose_loaded(
            db,
            snapshot.baked.as_ref().filter(|b| b.dir != root),
            root,
            Some(manifest),
            canvas,
            false,
        );
        if let Some(emoji) = engine.emoji_fonts.as_mut() {
            emoji.ambient = Some(self.clone());
        }
        engine
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_root(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("font-{name}-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        root
    }

    #[test]
    fn warm_catalog_detects_equal_size_overwrite_with_restored_mtime() {
        use std::io::{Seek, SeekFrom, Write};

        let root = test_root("same-mtime");
        let path = root.join("font.ttf");
        let mut first = include_bytes!("../../tests/fonts/colour/Narrow.ttf").to_vec();
        let second = include_bytes!("../../tests/fonts/colour/Wide.ttf");
        first.resize(second.len(), 0);
        std::fs::write(&path, &first).unwrap();
        let mtime = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_600_000_000);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2100));
        let query = CatalogQuery {
            kind: Faces::Fallback,
            observed: Mutex::default(),
        };
        let scan = || Discovery::scan(vec![root.clone()], None);
        let before = query.live(scan());
        assert_eq!(before.fonts[0].as_slice(), first);
        assert!(Arc::ptr_eq(&before, &query.live(scan())));
        let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(second).unwrap();
        file.set_modified(mtime).unwrap();
        drop(file);
        let after = query.live(scan());
        assert_eq!(after.fonts[0].as_slice(), second);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn catalog_without_versions_reuses_unchanged_faces_after_replacement() {
        let root = test_root("missing-version");
        let unchanged = root.join("unchanged.ttf");
        let replaced = root.join("replaced.ttf");
        let narrow = include_bytes!("../../tests/fonts/colour/Narrow.ttf");
        let wide = include_bytes!("../../tests/fonts/colour/Wide.ttf");
        let mut first = narrow.to_vec();
        first.resize(wide.len(), 0);
        std::fs::write(&unchanged, narrow).unwrap();
        std::fs::write(&replaced, &first).unwrap();
        let mtime = replaced.metadata().unwrap().modified().unwrap();
        let query = CatalogQuery { kind: Faces::Fallback, observed: Mutex::default() };
        let scan = || Discovery {
            roots: vec![root.clone()],
            baked: None,
            files: vec![(unchanged.clone(), None), (replaced.clone(), None)],
        };
        let before = query.live(scan());
        assert!(Arc::ptr_eq(&before, &query.live(scan())));
        std::fs::write(&replaced, wide).unwrap();
        std::fs::OpenOptions::new().write(true).open(&replaced).unwrap()
            .set_modified(mtime).unwrap();
        let after = query.live(scan());
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(after.fonts[1].as_slice(), wide);
        assert!(Arc::ptr_eq(&before.fonts[0], &after.fonts[0]));
    }

    #[cfg(unix)]
    #[test]
    fn incomplete_fallback_and_baked_reads_are_retried() {
        use std::os::unix::fs::PermissionsExt;

        let root = test_root("read-retry");
        let baked = root.join("baked");
        std::fs::create_dir(&baked).unwrap();
        std::fs::write(
            baked.join("MANIFEST.json"),
            r#"{"keys":{"Test":{"ttfPath":"baked.ttf"}}}"#,
        )
        .unwrap();
        let fallback_path = root.join("fallback.ttf");
        let baked_path = baked.join("baked.ttf");
        let font = include_bytes!("../../tests/fonts/colour/Narrow.ttf");
        for path in [&fallback_path, &baked_path] {
            std::fs::write(path, font).unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o000)).unwrap();
        }
        if std::fs::read(&fallback_path).is_ok() {
            // A privileged test process can read chmod(000) files.
            std::fs::remove_dir_all(root).unwrap();
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2100));
        let mut certified_incomplete = Vec::new();
        for (roots, baked, unreadable) in [
            (vec![root.clone()], None, &fallback_path),
            (vec![], Some(baked), &baked_path),
        ] {
            let scan = || Discovery::scan(roots.clone(), baked.clone());
            let query = CatalogQuery {
                kind: Faces::Fallback,
                observed: Mutex::default(),
            };
            let degraded = query.live(scan());
            assert!(degraded.fonts.is_empty());
            assert!(degraded.baked.as_ref().is_none_or(|b| b.sources.is_empty()));
            let stable = query.observed.lock().unwrap().as_ref().unwrap().stable;
            std::fs::set_permissions(unreadable, std::fs::Permissions::from_mode(0o600)).unwrap();
            let recovered = query.live(scan());
            if stable {
                certified_incomplete.push(unreadable.file_name().unwrap());
            }
            assert!(recovered.as_ref() != degraded.as_ref());
        }
        std::fs::remove_dir_all(root).unwrap();
        assert!(
            certified_incomplete.is_empty(),
            "unreadable fonts marked stable: {certified_incomplete:?}"
        );
    }

    #[test]
    fn kept_catalog_notices_install_replacement_and_removal() {
        // Isolate the process-wide fallback override from concurrent text tests.
        const CHILD: &str = "VORK_FONT_INSTALL_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "degraded::ambient::tests::kept_catalog_notices_install_replacement_and_removal"])
                .env(CHILD, "1").status().unwrap();
            assert!(status.success());
            return;
        }
        let root = std::env::temp_dir().join(format!("font-install-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        std::env::set_var("MODA_DEGRADED_FONTS_DIR", &root);
        let font = root.join("installed.ttf");
        let first = include_bytes!("../../tests/fonts/colour/Narrow.ttf");
        let second = include_bytes!("../../tests/fonts/colour/Wide.ttf");
        let empty = FontInputs::default();
        assert!(empty.catalog(Faces::Fallback).fonts.is_empty());
        std::fs::write(&font, first).unwrap();
        let installed = empty.refreshed();
        assert!(!installed.same(&empty));
        assert_eq!(
            installed.catalog(Faces::Fallback).fonts[0].as_slice(),
            first
        );
        std::thread::sleep(std::time::Duration::from_millis(2100));
        assert!(installed.same(&installed.refreshed()));
        assert!(installed.same(&installed.refreshed()));
        std::fs::write(&font, second).unwrap();
        let replaced = installed.refreshed();
        assert!(!replaced.same(&installed));
        assert_eq!(
            replaced.catalog(Faces::Fallback).fonts[0].as_slice(),
            second
        );
        std::fs::remove_file(font).unwrap();
        assert!(!replaced.same(&replaced.refreshed()));
        std::fs::remove_dir(root).unwrap();
    }
}
