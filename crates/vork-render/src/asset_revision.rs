//! The file identity shared by session installation, export proofs and host asset caches.
use std::{collections::BTreeMap, io, sync::{Arc, Mutex}};
use tempfile::{Builder, TempPath};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FileVersion {
    pub target: PathBuf,
    pub content: blake3::Hash,
    /// Immutable copies need only their bytes. Movie and audio readers keep a live file.
    pub binding: Option<vork_media::MediaBinding>,
}

impl FileVersion {
    pub(crate) fn read_bound(path: &Path, signal: Option<&vork_inputs::FileSignal>) -> io::Result<Self> {
        if vork_inputs::ExportBytes::current().is_some() { return Self::read(path); }
        let Some(signal) = signal else { return Self::read(path); };
        let content = blake3::Hasher::new().update_reader(signal.file())?.finalize();
        Ok(Self { target: signal.target().to_owned(), content, binding: None })
    }
    pub fn read(path: &Path) -> io::Result<Self> {
        if let Some(files) = vork_inputs::ExportBytes::current() {
            return Ok(Self { target: std::path::absolute(path)?, content: files.digest(path)?, binding: None });
        }
        let target = path.canonicalize()?;
        let content = observed_content(&target)?;
        Ok(Self { target, content, binding: None })
    }
}

pub(crate) fn regular_size(path: &Path) -> io::Result<u64> {
    if let Some(files) = vork_inputs::ExportBytes::current() { return Ok(files.read_regular(path)?.len() as u64); }
    Ok(crate::source_file(path)?.metadata()?.len())
}

pub(crate) fn content(path: &Path) -> io::Result<blake3::Hash> {
    let mut hash = blake3::Hasher::new();
    hash.update_reader(crate::source_file(path)?)?;
    Ok(hash.finalize())
}

/// Snapshot the source closure enumerated by admission.
#[cfg(test)]
pub(crate) fn file_versions(paths: std::collections::BTreeSet<PathBuf>, opened: &crate::footage::Opened) -> Option<Vec<(PathBuf, FileVersion)>> {
    paths.into_iter().map(|path| opened.file_version(&path).ok().map(|version| (path, version))).collect()
}

/// A source keeps its authored name alongside its private backing or its exact
/// open failure. Readers use the name for their output and the backing for I/O.
#[derive(Clone)]
pub struct SourceFiles {
    pub(crate) export: Option<vork_inputs::ExportBytes>,
    bindings: Arc<BTreeMap<PathBuf, SourceFile>>,
    discovered: Option<Arc<Discovered>>,
}

impl Default for SourceFiles {
    fn default() -> Self {
        Self { export: vork_inputs::ExportBytes::current(), bindings: Default::default(), discovered: None }
    }
}

#[derive(Default)]
struct Discovered {
    origin: Option<PathBuf>,
    files: Mutex<BTreeMap<PathBuf, SourceFile>>,
    aliases: Mutex<BTreeMap<PathBuf, PathBuf>>,
    reads: vork_inputs::Receipt,
}

#[derive(Clone)]
enum Backing {
    Authored,
    Export(vork_inputs::ExportBytes),
    Copy(Arc<TempPath>),
    Failed(vork_inputs::ReadError),
}

#[derive(Clone)]
pub(crate) struct SourceFile {
    pub name: PathBuf,
    backing: Backing,
}

struct Asset(PathBuf);
impl vork_inputs::Query for Asset {
    fn read_bound(&self, signal: Option<&vork_inputs::FileSignal>) -> io::Result<FileVersion> {
        FileVersion::read_bound(&self.0, signal)
    }
    fn signal(&self) -> Option<vork_inputs::FileSignal> { vork_inputs::FileSignal::open(&self.0) }
    type Value = FileVersion;
    fn key(&self) -> &Path { &self.0 }
    fn read(&self) -> io::Result<FileVersion> { FileVersion::read(&self.0) }
}

/// Publication and lazy discovery use the same immutable copy. The source
/// owns its backing, including when retained by an independent query reader.
pub(crate) fn save(name: &Path, version: &FileVersion) -> io::Result<Arc<TempPath>> {
    let copy = temporary_copy(name)?.into_temp_path();
    std::fs::copy(&version.target, &copy)?;
    if content(&copy)? != version.content || name.canonicalize()? != version.target {
        return Err(io::Error::other(format!("asset {} changed during installation; retry the command", name.display())));
    }
    Ok(Arc::new(copy))
}

pub(crate) fn temporary_copy(name: &Path) -> io::Result<tempfile::NamedTempFile> {
    let suffix = name.extension().map_or(String::new(), |s| format!(".{}", s.to_string_lossy()));
    Builder::new().prefix("vork-revision-").suffix(&suffix).tempfile()
}

impl SourceFiles {
    pub(crate) fn for_scene(scene: &vork_scene::Scene) -> Self {
        let mut files = Self::default();
        if let Some(snapshot) = &scene.export_snapshot { files.export = Some(snapshot.inputs.clone()); }
        files
    }

    pub(crate) fn is_published(&self) -> bool {
        self.discovered.is_some()
    }

    pub fn publish(&mut self) {
        self.discovered = Some(Arc::new(Discovered {
            origin: vork_inputs::current_dir().ok(),
            ..Default::default()
        }));
    }

    /// Published readers use the spelling as it was bound when their revision
    /// opened, even when its working directory has since been renamed.
    pub fn key(&self, path: &Path) -> io::Result<PathBuf> {
        if path.is_relative() && let Some(origin) = self.discovered.as_ref().and_then(|d| d.origin.as_ref()) {
            return std::path::absolute(origin.join(path));
        }
        std::path::absolute(path)
    }

    pub fn current(&self) -> bool {
        self.discovered.as_ref().is_none_or(|d| d.reads.valid())
    }

    pub fn stamp(&self, hash: &mut blake3::Hasher) {
        if let Some(discovered) = &self.discovered { hash.update(discovered.reads.live_stamp().as_bytes()); }
    }

    pub fn bind(&mut self, name: &Path, backing: Result<Arc<TempPath>, vork_inputs::ReadError>) -> io::Result<()> {
        let backing = match backing { Ok(copy) => Backing::Copy(copy), Err(error) => Backing::Failed(error) };
        let source = SourceFile { name: name.into(), backing };
        let key = self.key(name)?;
        let entries = Arc::make_mut(&mut self.bindings);
        if let Backing::Copy(copy) = &source.backing { entries.insert(copy.to_path_buf(), source.clone()); }
        entries.insert(key, source);
        Ok(())
    }

    pub(crate) fn alias(&self, backing: &Path, name: &Path) {
        if let Some(discovered) = &self.discovered {
            discovered.aliases.lock().unwrap().entry(backing.to_owned()).or_insert_with(|| name.to_owned());
        }
    }

    pub(crate) fn authored_name(&self, path: &Path) -> PathBuf {
        if let Some(source) = self.bindings.get(path) { return source.name.clone(); }
        self.discovered.as_ref().and_then(|d| d.aliases.lock().unwrap().get(path).cloned())
            .unwrap_or_else(|| path.to_owned())
    }

    pub(crate) fn source(&self, path: &Path) -> SourceFile {
        if let Some(export) = &self.export {
            return SourceFile { name: path.to_owned(), backing: Backing::Export(export.clone()) };
        }
        let Some(discovered) = &self.discovered else {
            return SourceFile { name: path.into(), backing: Backing::Authored };
        };
        let name = path.to_owned();
        let key = match self.key(path) {
            Ok(key) => key,
            Err(error) => return SourceFile { name, backing: Backing::Failed(error.into()) },
        };
        if let Some(source) = self.bindings.get(&key) { return source.clone(); }
        // Readers can discover files after publication. Never fall through
        // to a mutable author path in an installation or query reader.
        let mut files = discovered.files.lock().unwrap();
        files.entry(key).or_insert_with_key(|key| {
            let _scope = discovered.reads.enter();
            let copy = vork_inputs::read(Asset(key.clone())).and_then(|version| save(key, &version));
            let backing = match copy { Ok(copy) => Backing::Copy(copy), Err(error) => Backing::Failed(error.into()) };
            SourceFile { name, backing }
        }).clone()
    }
}
impl SourceFile {
    fn backing(&self) -> io::Result<&Path> {
        match &self.backing {
            Backing::Authored if vork_inputs::ExportBytes::current().is_some() =>
                Err(io::Error::other(format!("live reader requested during export for {}", self.name.display()))),
            Backing::Authored => Ok(&self.name),
            Backing::Export(_) => Err(io::Error::other("export readers require captured bytes")),
            Backing::Copy(copy) => Ok(copy),
            Backing::Failed(error) => Err(error.error()),
        }
    }
    pub fn digest(&self) -> io::Result<blake3::Hash> {
        if let Backing::Export(files) = &self.backing { return files.digest(&self.name); }
        content(self.backing()?)
    }

    pub fn media_name(&self, key: PathBuf) -> io::Result<PathBuf> {
        match &self.backing {
            Backing::Authored => self.name.canonicalize(),
            Backing::Export(files) => Ok(files.canonical(&key).unwrap_or(key)),
            Backing::Copy(_) => Ok(key),
            Backing::Failed(error) => Err(error.error()),
        }
    }

    pub fn open_media(&self, name: &Path) -> anyhow::Result<Arc<vork_media::MediaRevision>> {
        if let Backing::Export(files) = &self.backing {
            return vork_media::MediaRevision::from_snapshot(name, files.private_file(&self.name)?);
        }
        vork_media::MediaRevision::open_named(self.backing()?, name)
    }

    /// The raster store needs a different key for different publications of
    /// the same name. Only the authored path is given to its file reader.
    pub fn paint_key(&self) -> io::Result<String> {
        match &self.backing {
            Backing::Export(_) => Ok(format!("vork-paint:{}:{}", self.digest()?, self.name.display())),
            Backing::Authored => Ok(self.name.canonicalize().unwrap_or_else(|_| self.name.clone()).display().to_string()),
            Backing::Copy(copy) => {
                let generation = blake3::hash(copy.as_os_str().as_encoded_bytes());
                Ok(format!("vork-paint:{generation}:{}", self.name.display()))
            }
            Backing::Failed(error) => Err(error.error()),
        }
    }

    pub fn paint_name(key: &str) -> &str {
        key.strip_prefix("vork-paint:").and_then(|binding| binding.split_once(':')).map_or(key, |(_, name)| name)
    }

    pub fn read(&self) -> io::Result<Vec<u8>> {
        if let Backing::Export(files) = &self.backing { return Ok(files.read_regular(&self.name)?.to_vec()); }
        std::fs::read(self.backing()?)
    }
    pub fn with_bytes<T>(&self, decode: impl FnOnce(&[u8]) -> anyhow::Result<T>) -> anyhow::Result<T> {
        if let Backing::Export(files) = &self.backing {
            return decode(&files.read_regular(&self.name)?);
        }
        decode(&self.read()?)
    }
    pub fn open_regular(&self) -> io::Result<Box<dyn io::Read>> {
        if let Backing::Export(files) = &self.backing { return Ok(Box::new(io::Cursor::new(files.read_regular(&self.name)?))); }
        Ok(Box::new(crate::source_file(self.backing()?)?))
    }
    pub fn dimensions(&self, upright: bool) -> image::ImageResult<(u32, u32)> {
        if let Backing::Export(files) = &self.backing {
            let bytes = files.read_regular(&self.name)?;
            let format = image::ImageFormat::from_path(&self.name)
                .ok()
                .or_else(|| vork_std::hdr::guess_format(&bytes).ok());
            if format == Some(image::ImageFormat::Hdr) {
                return vork_std::hdr::dimensions_from_bytes(&bytes);
            }
            let mut reader = image::ImageReader::new(io::Cursor::new(bytes));
            if let Some(format) = format { reader.set_format(format); }
            return if upright { moda_assets::decode::raster_dimensions(reader) } else { reader.into_dimensions() };
        }
        let path = self.backing()?;
        if image::ImageFormat::from_path(&self.name).ok() == Some(image::ImageFormat::Hdr)
            || image::ImageFormat::from_path(path).ok() == Some(image::ImageFormat::Hdr)
        {
            return vork_std::hdr::dimensions_from_read(io::BufReader::new(crate::source_file(path)?));
        }
        if upright { moda_assets::decode::upright_dimensions(path) } else { image::image_dimensions(path) }
    }
}

/// Hashing a readable regular file and detecting the native read failure for a
/// directory both use the ordinary file read. Never enter a FIFO or device.
pub(crate) fn observed_content(path: &Path) -> io::Result<blake3::Hash> {
    let kind = std::fs::metadata(path)?.file_type();
    let file = if kind.is_file() || kind.is_dir() { std::fs::File::open(path)? } else { crate::source_file(path)? };
    Ok(blake3::Hasher::new().update_reader(file)?.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reader_discovering_an_unlisted_file_pins_and_verifies_it() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("late.png");
        let mut absent = SourceFiles::default();
        absent.publish();
        let missing = absent.source(&file);
        assert_eq!(missing.read().unwrap_err().kind(), io::ErrorKind::NotFound);
        std::fs::write(&file, b"first")?;
        assert!(!absent.current());
        assert_eq!(missing.read().unwrap_err().kind(), io::ErrorKind::NotFound);

        let mut published = SourceFiles::default();
        published.publish();
        let source = published.source(&file);
        assert_eq!(source.name, file);
        assert!(published.current());
        std::fs::write(&file, b"other")?;
        assert!(!published.current());
        assert_eq!(published.source(&file).read()?, b"first");
        drop(published);
        assert_eq!(source.read()?, b"first");
        Ok(())
    }

    #[test]
    fn dimensions_reads_rgbe_radiance_hdr() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("sky.hdr");
        std::fs::write(
            &file,
            b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 3\n\
              \x80\x80\x80\x80\x80\x80\x80\x80\x80\x80\x80\x80\
              \x80\x80\x80\x80\x80\x80\x80\x80\x80\x80\x80\x80",
        )?;
        let files = SourceFiles::default();
        let source = files.source(&file);
        assert_eq!(source.dimensions(false).unwrap(), (3, 2));
        assert_eq!(source.dimensions(true).unwrap(), (3, 2));
        Ok(())
    }
}
