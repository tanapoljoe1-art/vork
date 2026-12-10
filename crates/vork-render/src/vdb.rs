//! NanoVDB bytes are opaque grid resources, never numeric vertex attributes.
#[path = "vdb_tiles.rs"]
pub(crate) mod tiles;
use super::*;
use std::io::{self, BufReader, Read};
use vork_scene::v2::{Buffer, CapturedGrid};

/// Asset platform supported by managed OpenVDB setup.
pub fn vdb_setup_platform() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Some("linux-x64"),
        ("macos", "aarch64") => Some("darwin-arm64"),
        ("windows", "x86_64") => Some("windows-x64"),
        _ => None,
    }
}

// macOS can report the installer symlink from current_exe. The converter and
// its setup receipt belong to the versioned runtime, regardless of launcher.
fn vdb_directory(executable: &Path) -> PathBuf {
    executable.canonicalize().as_deref().unwrap_or(executable).with_file_name("vdb")
}

/// Location shared by setup and the renderer, relative to the running vork executable.
pub fn vdb_helper_path(executable: &Path, source_key: &str) -> PathBuf {
    vdb_directory(executable)
        .join(env!("CARGO_PKG_VERSION"))
        .join(source_key)
        .join(format!("vork-vdb{}", std::env::consts::EXE_SUFFIX))
}

/// Last setup selection for the running vork version.
pub fn vdb_setup_state_path(executable: &Path) -> PathBuf {
    vdb_directory(executable).join(concat!(env!("CARGO_PKG_VERSION"), ".setup-state"))
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VdbSetupState {
    Ready(String),
    Failed(String),
}

/// Resolve the last setup selection. A failed selection also blocks PATH lookup.
pub fn vdb_managed_helper(executable: &Path) -> Result<Option<PathBuf>> {
    let receipt = vdb_setup_state_path(executable);
    let bytes = match std::fs::read(&receipt) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).context("read OpenVDB setup receipt"),
    };
    match serde_json::from_slice(&bytes).context("invalid OpenVDB setup receipt")? {
        VdbSetupState::Ready(key) => {
            ensure!(key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "invalid OpenVDB source key");
            let helper = vdb_helper_path(executable, &key);
            ensure!(helper.is_file(), "managed converter missing at {}", helper.display());
            Ok(Some(helper))
        }
        VdbSetupState::Failed(cause) => anyhow::bail!("{cause}"),
    }
}

#[cfg(all(test, unix))]
#[test]
fn installer_symlink_and_runtime_share_converter_and_error_receipt() {
    let root = tempfile::tempdir().unwrap();
    let runtime = root.path().join("runtime");
    let bin = root.path().join("bin");
    std::fs::create_dir(&runtime).unwrap();
    std::fs::create_dir(&bin).unwrap();
    let binary = runtime.join("vork");
    let launcher = bin.join("vork");
    std::fs::write(&binary, []).unwrap();
    std::os::unix::fs::symlink(&binary, &launcher).unwrap();
    let key = "a".repeat(64);
    assert_eq!(vdb_helper_path(&launcher, &key), vdb_helper_path(&binary, &key));
    assert_eq!(vdb_setup_state_path(&launcher), vdb_setup_state_path(&binary));
}

fn helper_unavailable(path: &Path, error: &anyhow::Error) -> anyhow::Error {
    let remedy = if vdb_setup_platform().is_some() {
        "Run `vork setup` to install or repair the converter."
    } else {
        "Set VORK_VDB to a local vork-vdb."
    };
    anyhow::anyhow!(
        "OpenVDB converter unavailable for {}: {error:#}. {remedy}",
        path.display()
    )
}

#[cfg(test)]
#[test]
fn missing_managed_converter_names_the_supported_repair() {
    let error = helper_unavailable(Path::new("volume.vdb"), &anyhow::anyhow!("missing"));
    let text = error.to_string();
    if vdb_setup_platform().is_some() {
        assert!(text.contains("Run `vork setup`"), "{text}");
    } else {
        assert!(text.contains("Set VORK_VDB"), "{text}");
    }
}

#[derive(Debug)]
pub(crate) struct OverrideLaunch;

impl std::fmt::Display for OverrideLaunch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OpenVDB converter from VORK_VDB could not start. Correct or unset VORK_VDB")
    }
}

#[derive(Clone)]
pub(crate) struct Grid {
    pub(crate) words: Arc<Vec<u32>>,
    pub(crate) bounds: (Vec3, Vec3),
    /// The least and greatest stored value, found once while validating the payload.
    pub(crate) range: (f32, f32),
}

pub(crate) enum Snapshot {
    Ranges(vork_scene::v2::FileSpans),
    Raw(Vec<u8>),
    File { copy: tempfile::NamedTempFile, _directory: tempfile::TempDir },
}

impl Snapshot {
    /// The views or grid payload of one stream of a file. The stream's owner
    /// hashes the whole file and checks its size.
    pub(crate) fn read<'a>(path: &Path, mut source: impl Read, size: u64, has_grid: bool, buffers: impl Iterator<Item = &'a Buffer>) -> Result<Self> {
        if has_grid {
            let mut prefix = Vec::new();
            (&mut source).take(736).read_to_end(&mut prefix)?;
            if is_raw(&prefix) {
                source.read_to_end(&mut prefix)?;
                return Ok(Self::Raw(prefix));
            }
            return Self::copy(path, io::Cursor::new(prefix).chain(source));
        }
        // One stream serves every numeric view of the file.
        let mut source = BufReader::with_capacity(64 * 1024, source);
        Ok(Self::Ranges(vork_scene::v2::FileSpans::read(&mut source, size, path, buffers)?))
    }

    fn copy(path: &Path, source: impl Read) -> Result<Self> {
        // Keep the extension for the converter's format selection.
        let mut builder = tempfile::Builder::new();
        builder.prefix("vork-grid-");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o700));
        }
        let directory = builder.tempdir()?;
        let suffix = path.extension().map_or(String::new(), |s| format!(".{}", s.to_string_lossy()));
        let mut copy = tempfile::Builder::new().suffix(&suffix).tempfile_in(directory.path())?;
        io::copy(&mut BufReader::with_capacity(64 * 1024, source), &mut copy)?;
        Ok(Self::File { copy, _directory: directory })
    }

    pub(crate) fn numeric_words(&self, buffer: &Buffer, path: &Path) -> Result<Vec<u32>> {
        match self {
            Self::Ranges(spans) => spans.words(buffer),
            Self::Raw(bytes) => buffer.read_file_view(io::Cursor::new(bytes.as_slice()), bytes.len() as u64, path),
            Self::File { copy, .. } => {
                let file = copy.reopen()?;
                let size = file.metadata()?.len();
                buffer.read_file_view(file, size, path)
            }
        }
    }
}

fn is_raw(bytes: &[u8]) -> bool {
    bytes.len() >= 736 && (&bytes[..8] == b"NanoVDB0" || &bytes[..8] == b"NanoVDB1")
}

#[cfg(test)]
#[test]
fn numeric_capture_reads_disjoint_and_overlapping_views_across_chunks() -> Result<()> {
    let path = Path::new("views.bin");
    let words: Vec<u32> = (0..70_000).collect();
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    // Unsorted, adjacent, duplicate, contained and cross-chunk views.
    let views = [(60_000, 2), (16_383, 4), (16_385, 1), (8, 1),
        (16_380, 3), (16_383, 4), (69_999, 1)];
    let buffers = views.iter().map(|&(first, count)| serde_json::from_value::<Buffer>(
        serde_json::json!({"type":"u32", "file":"views.bin", "offset":first * 4, "count":count})
    )).collect::<serde_json::Result<Vec<_>>>()?;
    let capture = Snapshot::read(path, bytes.as_slice(), bytes.len() as u64, false, buffers.iter())?;
    for (buffer, (first, count)) in buffers.iter().zip(views) {
        assert_eq!(capture.numeric_words(buffer, path)?, words[first..first + count]);
    }
    Ok(())
}

impl Grid {
    pub(crate) fn capture(
        buffer: &Buffer, path: &Path, snapshot: &Snapshot,
        grids: &mut std::collections::BTreeMap<(String, u32), CapturedGrid>,
    ) -> Result<()> {
        let (name, kind, width) = Self::descriptor(buffer)?;
        if let std::collections::btree_map::Entry::Vacant(entry) = grids.entry((name.to_owned(), width)) {
            let grid = match snapshot {
                Snapshot::Ranges { .. } => anyhow::bail!("grid missing from capture"),
                Snapshot::Raw(bytes) => Self::raw(bytes, name, width)?,
                Snapshot::File { copy, .. } => Self::convert(path, copy.path(), name, kind, width)?,
            };
            let mut hash = blake3::Hasher::new();
            hash.update(bytemuck::cast_slice(&grid.bounds.0.to_array()));
            hash.update(bytemuck::cast_slice(&grid.bounds.1.to_array()));
            hash.update(bytemuck::cast_slice(grid.words.as_slice()));
            entry.insert(CapturedGrid {
                digest: *hash.finalize().as_bytes(),
                words: grid.words,
                bounds: grid.bounds,
                range: grid.range,
            });
        }
        Ok(())
    }

    pub(crate) fn captured<'a>(
        scene: &'a Scene, buffer_name: &str, base: &Path,
    ) -> Result<&'a CapturedGrid> {
        let buffer = &scene.buffers[buffer_name];
        let (name, _, width) = Self::descriptor(buffer)?;
        let path = std::path::absolute(base.join(buffer.file.as_deref().context("grid file required")?))?;
        scene.export_snapshot.as_ref()
            .and_then(|capture| capture.files.get(&path))
            .and_then(|file| file.grids.get(&(name.to_owned(), width)))
            .with_context(|| format!("sparse grid buffer {buffer_name:?} was not captured at export admission"))
    }

    pub(crate) fn load_for_scene(scene: &Scene, buffer_name: &str, base: &Path) -> Result<Self> {
        if scene.export_snapshot.is_some() {
            let grid = Self::captured(scene, buffer_name, base)?;
            return Ok(Self { words: grid.words.clone(), bounds: grid.bounds, range: grid.range });
        }
        Self::load(&scene.buffers[buffer_name], base)
    }

    pub(crate) fn load(buffer: &vork_scene::v2::Buffer, base: &Path) -> Result<Self> {
        let (name, kind, width) = Self::descriptor(buffer)?;
        let path = base.join(buffer.file.as_deref().context("grid file required")?);
        ensure!(vork_inputs::ExportBytes::current().is_none(),
            "grid {} requested without its admitted export view", path.display());
        let bytes = std::fs::read(&path).with_context(|| format!("read grid {}",path.display()))?;
        if is_raw(&bytes) {
            Self::raw(&bytes, name, width)
        } else {
            Self::convert(&path, &path, name, kind, width)
        }
    }

    fn descriptor(buffer: &vork_scene::v2::Buffer) -> Result<(&str, &str, u32)> {
        use vork_scene::v2::BufferType;
        let name = buffer.grid.as_deref().context("grid name required")?;
        let (kind, width): (&str, u32) = match buffer.element_type {
            BufferType::F32 => ("f32", 1),
            BufferType::Vec3 => ("vec3", 3),
            _ => bail!("grid values require f32 or vec3"),
        };
        ensure!(
            buffer.data.is_none() && buffer.offset == 0 && buffer.count.is_none(),
            "grid buffers require file and cannot have data/offset/count"
        );
        Ok((name, kind, width))
    }

    pub(crate) fn raw(bytes: &[u8], name: &str, width: u32) -> Result<Self> {
        let u32_at = |at| u32::from_le_bytes(bytes[at..at+4].try_into().unwrap());
        let u64_at = |at| u64::from_le_bytes(bytes[at..at+8].try_into().unwrap());
        ensure!(is_raw(bytes),"invalid raw NanoVDB header");
        u32::try_from(bytes.len()).context("grid exceeds loader buffer limit")?;
        ensure!(u64_at(32) == bytes.len() as u64 && bytes.len() % 32 == 0, "invalid raw NanoVDB size");
        ensure!(u32_at(28) == 1 && u32_at(636) == if width == 1 {1} else {6}, "grid count or voxel type mismatch");
        let stored_name = &bytes[40..296];
        let end = stored_name.iter().position(|&c| c == 0).unwrap_or(stored_name.len());
        ensure!(&stored_name[..end] == name.as_bytes(), "raw NanoVDB grid name mismatch");
        let coordinate = |at| f64::from_le_bytes(bytes[at..at+8].try_into().unwrap()) as f32;
        let point = |at| Vec3::new(coordinate(at), coordinate(at + 8), coordinate(at + 16));
        Self::decode_payload(bytes, width, (point(560), point(584)))
    }

    fn convert(path: &Path, input: &Path, name: &str, kind: &str, width: u32) -> Result<Self> {
        let override_path = std::env::var_os("VORK_VDB");
        let overridden = override_path.is_some();
        let helper = match override_path {
            Some(helper) => helper,
            None => std::env::current_exe()
                .context("locate running vork executable")
                .and_then(|executable| vdb_managed_helper(&executable))
                .map_err(|error| helper_unavailable(path, &error))?
                .map_or_else(|| "vork-vdb".into(), PathBuf::into_os_string),
        };
        let output = std::process::Command::new(&helper)
            .arg(input)
            .arg(name)
            .arg(kind)
            .output()
            .with_context(|| format!("run converter {}", Path::new(&helper).display()))
            .map_err(|error| {
                if overridden {
                    error.context(OverrideLaunch)
                } else if error.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) {
                    helper_unavailable(path, &error)
                } else {
                    error.context(format!("load grid {name:?} from {}", path.display()))
                }
            })?;
        ensure!(
            output.status.success(),
            "load grid {name:?} from {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        Self::decode(&output.stdout, width)
    }
    pub(crate) fn decode(bytes: &[u8], width: u32) -> Result<Self> {
        ensure!(
            bytes.len() >= 40 && &bytes[..8] == b"VORKVDB1",
            "invalid grid loader header"
        );
        let word =
            |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        ensure!(word(8) == width, "grid voxel type differs from buffer.type");
        let length = usize::try_from(word(12))?;
        ensure!(
            length > 0 && length % 4 == 0 && bytes.len() - 40 == length,
            "invalid grid byte count"
        );
        let point = |offset| {
            Vec3::new(
                f32::from_bits(word(offset)),
                f32::from_bits(word(offset + 4)),
                f32::from_bits(word(offset + 8)),
            )
        };
        let bounds = (point(16), point(28));
        Self::decode_payload(&bytes[40..], width, bounds)
    }

    fn decode_payload(bytes: &[u8], width: u32, bounds: (Vec3, Vec3)) -> Result<Self> {
        ensure!(
            bounds.0.is_finite() && bounds.1.is_finite() && bounds.0.cmplt(bounds.1).all(),
            "grid requires finite nonempty bounds"
        );
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let range=grid_range(&words,width)?;
        Ok(Self { words: words.into(), bounds, range })
    }
}

#[derive(Debug)]
pub(crate) struct NonFinite(usize);

impl std::fmt::Display for NonFinite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "non-finite grid value at byte {}", self.0)
    }
}
impl std::error::Error for NonFinite {}

/// NanoVDB tree nodes occupy disjoint byte ranges, in any address order.
#[derive(Default)]
struct GridNodeRanges(std::collections::BTreeMap<usize, usize>);

impl GridNodeRanges {
    fn claim(&mut self, start: usize, size: usize, limit: usize) -> Result<()> {
        let end = start.checked_add(size).filter(|end| *end <= limit)
            .context("grid node out of bounds")?;
        // Disjoint ranges are also ordered by end, so one predecessor suffices.
        ensure!(self.0.range(..end).next_back().is_none_or(|(_, &prior_end)| prior_end <= start),
            "overlapping NanoVDB tree nodes");
        self.0.insert(start, end);
        Ok(())
    }
}

/// The least and greatest stored value, inactive voxels and the sparse
/// background included. Optional NanoVDB min/max statistics are not trusted
/// (raw grids may omit them).
pub(crate) fn grid_range(words:&[u32], width:u32)->Result<(f32,f32)> {
    fn word(w:&[u32],at:usize)->Result<u32> {ensure!(at%4==0,"unaligned grid address");w.get(at/4).copied().context("grid value address out of bounds")}
    fn offset(w:&[u32],base:usize,at:usize)->Result<usize> {
        let bits=u64::from(word(w,at)?) | (u64::from(word(w,at+4)?)<<32);
        let address=base.checked_add_signed(isize::try_from(bits as i64)?).context("grid child address overflow")?;
        ensure!(address< w.len()*4,"grid child address out of bounds");
        Ok(address)
    }
    fn value(w:&[u32],at:usize,width:u32,range:&mut (f32,f32))->Result<()> {
        for c in 0..width as usize {
            let address = at + c * 4;
            let v = f32::from_bits(word(w, address)?);
            if !v.is_finite() { return Err(NonFinite(address).into()); }
            *range = (range.0.min(v), range.1.max(v));
        }
        Ok(())
    }
    fn node(w:&[u32],at:usize,level:u32,width:u32,range:&mut (f32,f32),nodes:&mut GridNodeRanges)->Result<()> {
        let vector=width==3;
        if level==0 {
            let table=at+if vector {128}else{96};
            nodes.claim(at, table-at+512*width as usize*4, w.len()*4)?;
            for i in 0..512 {value(w,table+i*width as usize*4,width,range)?;}
        } else {
            let (count,mask,table)=if level==2 {(32768,4128,8256)}else{(4096,544,1088)};
            let stride=if vector {16}else{8};
            nodes.claim(at, table+count*stride, w.len()*4)?;
            for i in 0..count {
                let slot=at+table+i*stride;
                if word(w,at+mask+(i/32)*4)? & (1<<(i%32)) !=0 {node(w,offset(w,at,slot)?,level-1,width,range,nodes)?;}
                else {value(w,slot,width,range)?;}
            }
        }
        Ok(())
    }
    let root=offset(words,672,696)?;
    let mut range=(f32::INFINITY,f32::NEG_INFINITY);
    value(words,root+28,width,&mut range)?;
    let size=if width==3 {96}else{64};
    let count=word(words,root+24)? as usize;
    ensure!(count<=words.len()/8,"invalid grid tile count");
    let mut nodes = GridNodeRanges::default();
    nodes.claim(root, size+count*32, words.len()*4)?;
    for i in 0..count {
        let tile=root+size+i*32;
        let child=offset(words,root,tile+8)?;
        if child==root {value(words,tile+20,width,&mut range)?;}
        else {node(words,child,2,width,&mut range,&mut nodes)?;}
    }
    Ok(range)
}


#[cfg(all(test, vork_private_tests))]
include!("vdb_tests_private.rs");

/// Closed bounds enter the normal geometry upload, motion and RT path.
pub(crate) fn bounds_geometry(bounds: (Vec3, Vec3)) -> crate::geometry::Geometry {
    let (lo, hi) = bounds;
    let positions: Vec<_> = (0..8)
        .map(|i| {
            [
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            ]
        })
        .collect();
    let indices = vec![
        0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2,
        1, 3, 7, 1, 7, 5,
    ];
    crate::geometry::Geometry::channels(
        positions,
        vec![[0.; 3]; 8],
        vec![[[0.; 2]; 2]; 8],
        indices,
        0,
    )
}
