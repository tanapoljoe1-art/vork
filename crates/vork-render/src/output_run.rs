//! Destination ownership and the incomplete -> complete output transition.
use crate::png_output::Output;
use anyhow::{Context, Result};
use std::{
    collections::{BTreeMap, HashSet},
    ffi::{OsStr, OsString},
    fs,
    io::Write,
    ops::RangeInclusive,
    path::{Path, PathBuf},
};
use vork_limits::{EXR_FRAME_FIELD, OUTPUT_FRAME_DIGITS};
use vork_scene::v2::ResourceRead;

/// Completion, camera and timing sidecars, and the completion record's staging name.
const SIDECARS: [&str; 4] = ["meta.json", "meta.json.pending", "camera.json", "timings.json"];

/// A trailing separator (`frames.v2/`) marks a directory destination.
pub(crate) fn directory_marked(path: &Path) -> bool {
    path.as_os_str().to_string_lossy().ends_with(std::path::is_separator)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Destination { Directory, Png, Jpeg, Exr, Video, Audio, Unknown }
impl Destination {
    pub(crate) fn of(path: &Path) -> Self {
        if directory_marked(path) { return Self::Directory; }
        match path.extension() {
            None => Self::Directory,
            Some(e) if e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg") => Self::Jpeg,
            Some(e) if e.eq_ignore_ascii_case("png") => Self::Png,
            Some(e) if e.eq_ignore_ascii_case("exr") => Self::Exr,
            Some(e) if e.eq_ignore_ascii_case("mp4") || e.eq_ignore_ascii_case("mov") => Self::Video,
            Some(e) if e.eq_ignore_ascii_case("wav") => Self::Audio,
            _ => Self::Unknown,
        }
    }
}
/// File sidecars retain the destination name, including its format, without an
/// EXR frame placeholder: `x.%06d.exr` → `x.exr.meta.json`, `exr/%06d.exr` →
/// `exr/meta.json` (as a directory destination).
fn single_file_sidecar(path: &Path, suffix: &str) -> PathBuf {
    let original = path.file_name().unwrap_or_default();
    let mut name = if let Some((before, after)) = split_field(original) {
        let bytes = before.as_encoded_bytes();
        let end = bytes.iter().rposition(|b| !matches!(b, b'.' | b'_' | b'-')).map_or(0, |i| i + 1);
        // SAFETY: trimming only trailing ASCII bytes preserves an OsStr boundary.
        let mut name = OsString::from(unsafe { OsStr::from_encoded_bytes_unchecked(&bytes[..end]) });
        name.push(after);
        name
    } else {
        original.to_owned()
    };
    let bytes = name.as_encoded_bytes();
    if bytes.starts_with(b".") && !bytes[1..].contains(&b'.') {
        name.clear();
    } else {
        name.push(".");
    }
    name.push(suffix);
    path.with_file_name(name)
}

fn frame_directory(path: &Path) -> bool {
    Destination::of(path) == Destination::Directory
}

/// A destination of numbered frames: a frame directory or an EXR sequence.
fn sequence(path: &Path) -> bool {
    matches!(Destination::of(path), Destination::Directory | Destination::Exr)
}

pub(crate) fn numbered_sequence(path: &Path) -> bool {
    frame_directory(path) || Destination::of(path) == Destination::Exr && path.file_name().and_then(split_field).is_some()
}

fn selection_name(frames: &RangeInclusive<u32>) -> String {
    format!("{:0OUTPUT_FRAME_DIGITS$}-{:0OUTPUT_FRAME_DIGITS$}", frames.start(), frames.end())
}

/// A destination's sidecar. `chunk` is the run's frame range, None for a whole clip or a still.
/// A range of a sequence (a chunk) owns only its frames, so its sidecars name them in the
/// place of the frame number: `000100-000149.meta.json` in a directory,
/// `shot_000100-000149.exr.meta.json` for `shot_%06d.exr`. Single-file destinations keep one
/// name whatever the range.
pub(crate) fn sidecar(path: &Path, suffix: &str, chunk: Option<&RangeInclusive<u32>>) -> PathBuf {
    match chunk.filter(|_| sequence(path)) {
        None if frame_directory(path) => path.join(suffix),
        None => single_file_sidecar(path, suffix),
        Some(frames) if frame_directory(path) => path.join(format!("{}.{suffix}", selection_name(frames))),
        Some(frames) => {
            let mut name = exr_name(path.file_name().unwrap(), &selection_name(frames));
            name.push(".");
            name.push(suffix);
            path.with_file_name(name)
        }
    }
}

/// The chunk whose sidecar `name` is, when it is one of this sequence's chunk sidecars.
fn selection_of(path: &Path, name: &OsStr) -> Option<RangeInclusive<u32>> {
    let bytes = name.as_encoded_bytes();
    let prefix = if frame_directory(path) {
        &[][..]
    } else {
        let pattern = path.file_name()?.as_encoded_bytes();
        &pattern[..field_index(pattern)?]
    };
    let digits = |bytes: &[u8]| bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    let rest = bytes.strip_prefix(prefix)?;
    let first_digits = digits(rest);
    let first = std::str::from_utf8(&rest[..first_digits]).ok()?.parse::<u32>().ok().filter(|_| first_digits >= OUTPUT_FRAME_DIGITS)?;
    let rest = rest[first_digits..].strip_prefix(b"-")?;
    // A literal after the field may begin with digits, so try each length of the last number.
    // Only a name this destination would generate, byte for byte, is its record.
    (OUTPUT_FRAME_DIGITS..=digits(rest)).find_map(|n| {
        let frames = first..=std::str::from_utf8(&rest[..n]).ok()?.parse::<u32>().ok()?;
        SIDECARS
            .iter()
            .any(|suffix| sidecar(path, suffix, Some(&frames)).file_name() == Some(name))
            .then_some(frames)
    })
}

fn field_index(bytes: &[u8]) -> Option<usize> {
    bytes.windows(EXR_FRAME_FIELD.len()).position(|part| part == EXR_FRAME_FIELD.as_bytes())
}

pub(super) fn split_field(name: &OsStr) -> Option<(&OsStr, &OsStr)> {
    let bytes = name.as_encoded_bytes();
    let i = field_index(bytes)?;
    // SAFETY: both cuts are at the edges of an ASCII substring of this OsStr.
    Some(unsafe {
        (OsStr::from_encoded_bytes_unchecked(&bytes[..i]),
         OsStr::from_encoded_bytes_unchecked(&bytes[i + EXR_FRAME_FIELD.len()..]))
    })
}

fn exr_name(mut pattern: &OsStr, digits: &str) -> OsString {
    let mut result = OsString::new();
    while let Some((head, tail)) = split_field(pattern) {
        result.push(head);
        result.push(digits);
        pattern = tail;
    }
    result.push(pattern);
    result
}

pub(crate) fn png_frame_path(path: &Path, frame: usize, suffix: &str) -> PathBuf {
    if Destination::of(path) == Destination::Png {
        if suffix == ".png" { return path.to_owned(); }
        let mut name = path.file_stem().unwrap().to_owned();
        name.push(suffix);
        path.with_file_name(name)
    } else {
        path.join(format!("{frame:0OUTPUT_FRAME_DIGITS$}{suffix}"))
    }
}

pub(crate) fn exr_frame_path(path: &Path, frame: usize) -> PathBuf {
    path.with_file_name(exr_name(path.file_name().unwrap(), &format!("{frame:0OUTPUT_FRAME_DIGITS$}")))
}

// A namespace is a small regular filename language. EXR placeholders may repeat;
// treating their digits independently is conservative for overlap admission.
#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum Token {
    Byte(u8),
    Digit,
    DigitTail,
    Aov,
    AovTail,
}
fn accepts(token: Token, byte: u8) -> bool {
    match token {
        // Reserve ASCII case variants too, so admission is safe on case-insensitive volumes.
        Token::Byte(value) => byte.eq_ignore_ascii_case(&value),
        Token::Digit | Token::DigitTail => byte.is_ascii_digit(),
        Token::Aov | Token::AovTail => byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'),
    }
}
fn literal(bytes: &[u8]) -> Vec<Token> {
    bytes.iter().copied().map(Token::Byte).collect()
}
fn pattern(bytes: &[u8]) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut rest = bytes;
    let field = EXR_FRAME_FIELD.as_bytes();
    while let Some(index) = rest.windows(field.len()).position(|part| part == field) {
        tokens.extend(literal(&rest[..index]));
        tokens.extend(std::iter::repeat_n(Token::Digit, OUTPUT_FRAME_DIGITS));
        tokens.push(Token::DigitTail);
        rest = &rest[index + field.len()..];
    }
    tokens.extend(literal(rest));
    tokens
}
fn repeating(token: Token) -> bool {
    matches!(token, Token::DigitTail | Token::AovTail)
}
fn intersects(a: &[Token], b: &[Token]) -> bool {
    let mut pending = vec![(0, 0)];
    let mut seen = std::collections::BTreeSet::new();
    while let Some((i, j)) = pending.pop() {
        if !seen.insert((i, j)) {
            continue;
        }
        if i == a.len() && j == b.len() {
            return true;
        }
        let a_token = a.get(i).copied();
        let b_token = b.get(j).copied();
        if a_token.is_some_and(repeating) {
            pending.push((i + 1, j));
        }
        if b_token.is_some_and(repeating) {
            pending.push((i, j + 1));
        }
        if let (Some(a), Some(b)) = (a_token, b_token) {
            // Both variable character classes contain ASCII digits.
            let shared = match (a, b) {
                (Token::Byte(byte), token) | (token, Token::Byte(byte)) => accepts(token, byte),
                _ => true,
            };
            if shared {
                pending.push((
                    i + usize::from(!repeating(a)),
                    j + usize::from(!repeating(b)),
                ));
            }
        }
    }
    false
}
/// A reserved filename language, as a run's claim records it.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Name {
    tokens: Vec<Token>,
    /// The frame numbers a numbered pattern is limited to (inclusive); None is every frame.
    frames: Option<(u32, u32)>,
    /// A name the run clears and never writes. Clearing is idempotent, so shared names
    /// conflict only with a run that writes them.
    shared: bool,
}
impl Name {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, frames: None, shared: false }
    }
}
fn overlaps(a: &Name, b: &Name) -> bool {
    if a.shared && b.shared {
        return false;
    }
    match (a.frames, b.frames) {
        // Under one pattern a filename has one frame number: the literals are fixed, every
        // field holds the same number, so equal names have equal lengths, field positions
        // and digits. Directory channel and AOV names follow the number after a dot.
        (Some(x), Some(y)) if a.tokens == b.tokens => x.0 <= y.1 && y.0 <= x.1,
        _ => intersects(&a.tokens, &b.tokens),
    }
}
fn conflicts(a_dir: &Path, a: &[Name], b_dir: &Path, b: &[Name]) -> bool {
    if a_dir == b_dir {
        return a.iter().any(|a| b.iter().any(|b| overlaps(a, b)));
    }
    // A generated file cannot also be a containing directory of another output.
    let contains = |parent: &Path, names: &[Name], child: &Path| {
        child
            .strip_prefix(parent)
            .ok()
            .and_then(|rest| rest.components().next())
            .is_some_and(|part| {
                names.iter().any(|name| {
                    intersects(&name.tokens, &literal(part.as_os_str().as_encoded_bytes()))
                })
            })
    };
    contains(a_dir, a, b_dir) || contains(b_dir, b, a_dir)
}
fn directory(path: &Path) -> &Path {
    if frame_directory(path) {
        path
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    }
}
/// Every filename a run of `path` writing `outputs` may write or clear. `frames` is the frames
/// it writes (None: the whole clip); `chunk` is set when they are a range whose sidecars carry it.
fn namespace(path: &Path, outputs: &[Output], frames: Option<&RangeInclusive<u32>>, chunk: Option<&RangeInclusive<u32>>) -> Vec<Name> {
    let is_directory = frame_directory(path);
    let selection = frames.filter(|_| sequence(path));
    let chunk = chunk.filter(|_| sequence(path));
    let sidecars = |chunk| {
        SIDECARS.iter().map(move |suffix| {
            Name::new(literal(sidecar(path, suffix, chunk).file_name().unwrap().as_encoded_bytes()))
        })
    };
    let mut names: Vec<Name> = sidecars(chunk).collect();
    if chunk.is_some() {
        // A chunk clears the whole clip's records: they describe frames it replaces.
        names.extend(sidecars(None).map(|name| Name { shared: true, ..name }));
    } else if selection.is_none() && sequence(path) {
        // A whole clip clears every chunk's records. A still's frame meets only chunks
        // that also claim that frame, so it needs no further name.
        let field = format!("{EXR_FRAME_FIELD}-{EXR_FRAME_FIELD}");
        let stem = if is_directory {
            OsString::from(field)
        } else {
            exr_name(path.file_name().unwrap(), &field)
        };
        names.extend(SIDECARS.iter().map(|suffix| { let mut name = stem.clone(); name.push("."); name.push(suffix); Name::new(pattern(name.as_encoded_bytes())) }));
    }
    let mut files = Vec::new();
    if is_directory || Destination::of(path) == Destination::Png {
        let stem = if is_directory {
            pattern(EXR_FRAME_FIELD.as_bytes())
        } else {
            literal(path.file_stem().unwrap().as_encoded_bytes())
        };
        // Receipt coverage is per frame even when two renders select different planes.
        if is_directory && !outputs.contains(&Output::Color) {
            let mut color = stem.clone();
            color.extend(literal(b".png"));
            files.push(color);
        }
        for output in outputs {
            let Some(suffix) = output.png_suffix() else { continue };
            if !is_directory && *output == Output::Color {
                files.push(literal(path.file_name().unwrap().as_encoded_bytes()));
            } else {
                let mut name = stem.clone();
                name.extend(literal(suffix.as_bytes()));
                files.push(name);
            }
        }
    } else if Destination::of(path) == Destination::Exr {
        files.push(pattern(path.file_name().unwrap().as_encoded_bytes()));
    } else {
        files.push(literal(path.file_name().unwrap().as_encoded_bytes()));
    }
    let range = selection.map(|frames| (*frames.start(), *frames.end()));
    names.extend(files.into_iter().map(|tokens| Name { frames: range, ..Name::new(tokens) }));
    names
}

/// Every completion record vork writes carries this beside its integer `version`.
pub(crate) const RECEIPT_SCHEMA: &str = "vork/receipt";

// Ownership. A run writes an exact plan of names for each destination. An
// occupied name in the plan is replaced only when what is there now is vork's:
// the named destination always; the completion record when it is vork's record
// for this destination; anything else (frames, channel siblings, camera, timing)
// when one of the destination's records lists its current SHA-256 under that
// exact name. Records are the completion records (`files`, written by their run,
// and `kept`, carried from the record they replaced) and the journals of runs
// that never finished. A run journals each digest before publishing the file,
// moves an occupant aside into its own `.vork-run-*` directory and checks the
// object it moved before publishing in its place, so nothing is replaced on a
// decision made earlier. It removes only what it created, and the earlier vork
// files it displaced and verified (the second half of a replacement).

/// How a planned name may be replaced.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    /// The file the user named: replaced unconditionally.
    Named,
    /// The completion record (`meta.json`, a chunk's `FIRST-LAST.meta.json`).
    Receipt,
    /// Anything else the run writes: frames, channel siblings, camera, timing.
    Payload,
}

/// Which frames a run writes: the whole clip, one still, or a chunk of a sequence
/// (which names its own sidecars, `sidecar`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Selection { Clip, Still, Chunk }

impl Selection {
    pub(crate) fn of(still: bool, chunk: bool) -> Self {
        if still { Self::Still } else if chunk { Self::Chunk } else { Self::Clip }
    }
}

fn present(path: &Path) -> std::io::Result<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(meta) => Ok(Some(meta)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn occupied(path: &Path) -> anyhow::Error {
    anyhow::anyhow!("{} is in the way: it is not vork's record of this output; move it aside or choose a different output", path.display())
        .context(crate::failure::FailureKind::Output)
}

fn foreign_frame(path: &Path) -> anyhow::Error {
    anyhow::anyhow!("{} is in the way: vork did not write it for this output, or it changed since; move it aside or choose a different output", path.display())
        .context(crate::failure::FailureKind::Output)
}

/// The identity of the file `path` resolves to (links followed): its volume and file
/// index. None when nothing is there or it cannot be identified.
fn file_id(path: &Path) -> Option<(u64, u128)> {
    vork_inputs::path_file_identity(path).ok().flatten()
}

/// The files a scene reads, by identity. No file a run writes or replaces may be one
/// of them, however it is spelt: a link, `..`, another case, a hard link.
#[derive(Clone, Default)]
pub(crate) struct Inputs {
    paths: std::collections::HashMap<(u64, u128), PathBuf>,
    pub(crate) request: Option<std::sync::Arc<resume::Request>>,
    pub(crate) lease: Option<resume::Lease>,
    protected: Vec<PathBuf>,
}

impl Inputs {
    /// The files `paths` name, each read as its loader reads it. Every literal path that
    /// holds a file is an input, whatever its name: `model%d.glb` is a model. A footage
    /// slot whose name has a frame field adds every frame the pattern names on disk;
    /// an error when those cannot be listed, since ownership then cannot be decided.
    pub(crate) fn of(paths: impl IntoIterator<Item = (PathBuf, ResourceRead)>) -> Result<Self> {
        let mut inputs = Self::default();
        for (path, read) in paths {
            if read == ResourceRead::Take && path.is_dir() {
                for input in vork_take::interchange::input_paths(&path).with_context(|| format!("list take inputs in {}", path.display()))? {
                    if let Some(id) = file_id(&input) { inputs.paths.entry(id).or_insert(input); }
                }
            }
            if read == ResourceRead::Footage && crate::footage::is_sequence(&path) {
                for frame in crate::footage::sequence_matches(&path)? {
                    if let Some(id) = file_id(&frame) { inputs.paths.entry(id).or_insert(frame); }
                }
            }
            if let Some(id) = file_id(&path) { inputs.paths.entry(id).or_insert(path); }
        }
        Ok(inputs)
    }

    /// The files of the scene at `scene_path`: the document, every file it names, what
    /// its expansion read, and `admitted`, the files its admission resolved (an asset's
    /// own buffers and images, a canvas's fonts), when that is known. All but the
    /// scene's image slots are literal files.
    pub(crate) fn of_scene<'a>(scene: &vork_scene::Scene, scene_path: &Path, admitted: impl IntoIterator<Item = &'a Path>,
        sources: &crate::asset_revision::SourceFiles) -> Result<Self> {
        let base = scene_path.parent().unwrap_or(Path::new(""));
        let file = |path: PathBuf| (path, ResourceRead::File);
        Self::of(std::iter::once(file(scene_path.to_owned()))
            .chain(scene.resource_paths().into_iter().map(|(path, read)| (base.join(path), read)))
            .chain(scene.expansion_files.keys().cloned().map(file))
            .chain(admitted.into_iter().map(|path| file(path.to_owned())))
            .flat_map(|(path, read)| {
                let authored = sources.authored_name(&path);
                let alias = (authored != path).then_some((authored, read));
                std::iter::once((path, read)).chain(alias)
            }))
    }

    /// The scene input `path` is, if any.
    pub(crate) fn holds(&self, path: &Path) -> Option<&Path> {
        self.paths.get(&file_id(path)?).map(PathBuf::as_path)
    }

    /// Refuse, naming each, any of `paths` that is a scene input.
    pub(crate) fn refuse(&self, paths: impl IntoIterator<Item = impl AsRef<Path>>) -> Result<()> {
        let clashes: Vec<String> = paths.into_iter().filter_map(|path| {
            let path = path.as_ref();
            let input = self.holds(path)?;
            Some(if input == path { format!("{}", path.display()) } else { format!("{} (the scene reads it as {})", path.display(), input.display()) })
        }).collect();
        if clashes.is_empty() { return Ok(()); }
        Err(anyhow::anyhow!("the output would replace {} that the scene reads: {}; choose a different output",
            if clashes.len() == 1 { "a file" } else { "files" }, clashes.join(", "))
            .context(crate::failure::FailureKind::Output))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    (text.len() % 2 == 0).then_some(())?;
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(text.get(i..i + 2)?, 16).ok()).collect()
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", crate::sha256::Sha256::digest(bytes))
}

/// Open `path` for reading only if it is a regular file, without following a link.
fn open_regular(path: &Path) -> Option<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options.open(path).ok()?;
    file.metadata().ok()?.is_file().then_some(file)
}

/// The SHA-256 and, when asked, the BLAKE3 of an open file, read from its start.
fn file_digests(file: &mut fs::File, blake: bool) -> std::io::Result<(String, Option<String>)> {
    use std::io::{Read, Seek};
    file.seek(std::io::SeekFrom::Start(0))?;
    let (mut sha, mut b3) = (crate::sha256::Sha256::new(), blake3::Hasher::new());
    let mut buffer = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 { break; }
        sha.update(&buffer[..n]);
        if blake { b3.update(&buffer[..n]); }
    }
    Ok((format!("{:x}", sha.finalize()), blake.then(|| b3.finalize().to_hex().to_string())))
}

/// The SHA-256 of the regular file at `path`, as receipts record it.
fn payload_digest(path: &Path) -> Option<String> {
    Some(file_digests(&mut open_regular(path)?, false).ok()?.0)
}

/// The parent directory of `path`, `.` for a bare name.
fn parent(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// A destination as its own records name it, relative to the record's directory:
/// `.` for a frame directory (its records live inside), else its file name.
fn destination_name(destination: &Path) -> &OsStr {
    if frame_directory(destination) { OsStr::new(".") } else { destination.file_name().unwrap_or_default() }
}

/// A native filename as records store it: a JSON string when it is UTF-8, else
/// `{"hex": …}` of its bytes, so every name survives the round trip exactly.
fn stored_name(name: &OsStr) -> serde_json::Value {
    stored(name.as_encoded_bytes())
}

fn stored(bytes: &[u8]) -> serde_json::Value {
    match std::str::from_utf8(bytes) {
        Ok(text) => text.into(),
        Err(_) => serde_json::json!({"hex": hex(bytes)}),
    }
}

/// The native bytes of a stored name.
fn stored_bytes(value: &serde_json::Value) -> Option<Vec<u8>> {
    match value {
        serde_json::Value::String(text) => Some(text.as_bytes().to_vec()),
        serde_json::Value::Object(map) if map.len() == 1 => unhex(map.get("hex")?.as_str()?),
        _ => None,
    }
}

#[derive(serde::Deserialize)]
struct StoredFile { name: serde_json::Value, sha256: String }

/// The fields of a completion record that ownership reads. Every other field is
/// skipped while parsing without being kept, so a record of any size is read in
/// memory proportional to the files it lists.
#[derive(serde::Deserialize)]
struct Head {
    schema: Option<String>,
    #[serde(default)]
    output: serde_json::Value,
    payload_sha256: Option<String>,
    #[serde(default)]
    files: Vec<StoredFile>,
    #[serde(default)]
    kept: Vec<StoredFile>,
}

fn read_record<T: serde::de::DeserializeOwned>(reader: impl std::io::Read) -> serde_json::Result<T> {
    serde_json::from_reader(std::io::BufReader::new(reader))
}

fn read_head(file: &fs::File) -> Option<Head> {
    read_record(file).ok()
}

impl Head {
    /// Whether this is vork's completion record for `destination`: the receipt schema
    /// with an `output` entry naming it (native bytes, relative to the record; absolute
    /// entries are data, never ownership), or a record
    /// whose `payload_sha256` is the digest of the file now at the destination.
    fn for_destination(&self, destination: &Path) -> bool {
        let own = destination_name(destination).as_encoded_bytes();
        let names = match &self.output {
            serde_json::Value::Array(names) => names.iter().collect(),
            name => vec![name],
        };
        (self.schema.as_deref() == Some(RECEIPT_SCHEMA)
            && names.into_iter().any(|name| stored_bytes(name).as_deref() == Some(own)))
            || self.payload_sha256.as_ref().is_some_and(|digest| payload_digest(destination).as_ref() == Some(digest))
    }

    fn entries(&self) -> impl Iterator<Item = (Vec<u8>, String)> + '_ {
        self.files.iter().chain(&self.kept).filter_map(|file| Some((stored_bytes(&file.name)?, file.sha256.clone())))
    }
}

/// What a destination's records vouch for: each native name in its directory with
/// the digests vork wrote under it, `sha256:…` (or `blake3:…` from a 0.9.0 ledger).
#[derive(Default)]
struct Records(std::collections::HashMap<Vec<u8>, HashSet<String>>);

impl Records {
    fn add(&mut self, name: Vec<u8>, digest: String) {
        self.0.entry(name).or_default().insert(digest);
    }
}

const RUN_PREFIX: &str = ".vork-run-";
const JOURNAL: &str = "journal";
const JOURNAL_HEADER: &str = "vork journal 1";
/// The 0.9.0 sibling ledger header; its lines are `BLAKE3 HEXNAME`.
const LEDGER_HEADER: &str = "vork frames 1";

/// The completion records of `destination` in `entries` of its directory: the whole
/// clip's and, for a sequence, each chunk's.
fn receipt_names(destination: &Path, names: &[OsString]) -> Vec<PathBuf> {
    let whole = sidecar(destination, "meta.json", None);
    let mut receipts = vec![whole.clone()];
    if sequence(destination) {
        receipts.extend(names.iter().filter_map(|name| {
            let frames = selection_of(destination, name)?;
            let receipt = sidecar(destination, "meta.json", Some(&frames));
            (receipt.file_name() == Some(name.as_os_str()) && receipt != whole).then_some(receipt)
        }));
    }
    receipts
}

/// What admission reads from a destination's directory.
#[derive(Default)]
struct Loaded {
    /// Everything the destination's records vouch for.
    records: Records,
    /// The entries of the record at the run's own receipt name, which a successful run
    /// carries into its own.
    carried: Vec<(Vec<u8>, String)>,
    /// Frame indices covered by current sequence receipts.
    frames: std::collections::BTreeSet<u32>,
    /// Every name now in the directory.
    present: HashSet<Vec<u8>>,
}

/// Read every record of `destination`: its completion records, the journals of its
/// runs that never finished, and a 0.9.0 sibling ledger.
fn load_records(destination: &Path, receipt: &Path) -> Result<Loaded> {
    use std::io::BufRead;
    let dir = directory(destination);
    let mut loaded = Loaded::default();
    let Loaded { records, carried, frames, present } = &mut loaded;
    let mut names = Vec::new();
    let mut journals = Vec::new();
    match fs::read_dir(dir) {
        Ok(entries) => for entry in entries {
            let entry = entry?;
            let name = entry.file_name();
            if name.as_encoded_bytes().starts_with(RUN_PREFIX.as_bytes()) && entry.file_type()?.is_dir() {
                journals.push(entry.path().join(JOURNAL));
            }
            present.insert(name.as_encoded_bytes().to_vec());
            names.push(name);
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(loaded),
        Err(error) => return Err(error.into()),
    }
    for path in receipt_names(destination, &names) {
        let Some(head) = open_regular(&path).as_ref().and_then(read_head) else { continue };
        if !head.for_destination(destination) { continue; }
        if sequence(destination) {
            let mut indices = head.files.iter().filter_map(|file| ranges::frame_of(destination, &file.name)).peekable();
            if indices.peek().is_some() {
                frames.extend(indices);
            } else if let Some(record) = open_regular(&path).and_then(|file| read_record::<serde_json::Value>(file).ok())
                && let Some(rows) = record["frames"].as_array() {
                frames.extend(rows.iter().filter_map(ranges::row_index));
            }
        }
        for (name, digest) in head.entries() {
            if path == receipt { carried.push((name.clone(), digest.clone())); }
            records.add(name, format!("sha256:{digest}"));
        }
    }
    let own = hex(destination_name(destination).as_encoded_bytes());
    for journal in journals {
        let Some(file) = open_regular(&journal) else { continue };
        let mut lines = std::io::BufReader::new(file).lines();
        if !matches!(lines.next(), Some(Ok(header)) if header == format!("{JOURNAL_HEADER} {own}")) { continue; }
        for line in lines.map_while(Result::ok) {
            let Some((name, digest)) = line.split_once(' ') else { continue };
            if let Some(name) = unhex(name).filter(|_| digest.len() == 64) {
                records.add(name, format!("sha256:{digest}"));
            }
        }
    }
    // 0.9.0 recorded a PNG still's depth and AOV siblings in one ledger.
    if let Some(file) = open_regular(&legacy_ledger(destination)) {
        let mut lines = std::io::BufReader::new(file).lines();
        if matches!(lines.next(), Some(Ok(header)) if header == LEDGER_HEADER) {
            for line in lines.map_while(Result::ok) {
                let Some((digest, name)) = line.split_once(' ') else { continue };
                if let Some(name) = unhex(name) { records.add(name, format!("blake3:{digest}")); }
            }
        }
    }
    Ok(loaded)
}

/// The one sibling ledger a 0.9.0 render of `destination` wrote, read only.
pub(crate) fn legacy_ledger(destination: &Path) -> PathBuf {
    use crate::sha256::Sha256;
    let key = format!("{:x}", Sha256::digest(if frame_directory(destination) { &[][..] } else { destination.file_name().unwrap().as_encoded_bytes() }));
    directory(destination).join(format!(".vork-frames-{}", &key[..32]))
}

/// `names` for a message: all of them when few, else the first and last and a count.
fn listed(names: &[&Vec<u8>]) -> String {
    let show = |name: &Vec<u8>| String::from_utf8_lossy(name).into_owned();
    match names {
        [] => String::new(),
        [first, .., last] if names.len() > 3 => format!("{} files, {} to {}", names.len(), show(first), show(last)),
        _ => names.iter().map(|name| show(name)).collect::<Vec<_>>().join(", "),
    }
}

/// Every name a run of `path` writes, with how each may be replaced. `frames` are
/// the frames it writes; `chunk` is set when they are a chunk of a sequence.
fn plan(path: &Path, outputs: &[Output], frames: &RangeInclusive<u32>, chunk: Option<&RangeInclusive<u32>>) -> Vec<(PathBuf, Role)> {
    let destination = Destination::of(path);
    let mut names = vec![(sidecar(path, "meta.json", chunk), Role::Receipt), (sidecar(path, "timings.json", chunk), Role::Payload)];
    if destination == Destination::Video || (destination != Destination::Audio && outputs.contains(&Output::Camera)) {
        names.push((sidecar(path, "camera.json", chunk), Role::Payload));
    }
    let role = |file: &Path| if file == path { Role::Named } else { Role::Payload };
    match destination {
        Destination::Png => names.extend(outputs.iter().filter_map(Output::png_suffix).map(|suffix| {
            let file = png_frame_path(path, 0, &suffix);
            let role = role(&file);
            (file, role)
        })),
        Destination::Directory => for frame in frames.clone() {
            names.extend(outputs.iter().filter_map(Output::png_suffix)
                .map(|suffix| (png_frame_path(path, frame as usize, &suffix), Role::Payload)));
        },
        Destination::Exr => names.extend(frames.clone().map(|frame| {
            let file = exr_frame_path(path, frame as usize);
            let role = role(&file);
            (file, role)
        })),
        _ => names.push((path.to_owned(), Role::Named)),
    }
    names
}

/// The exit status of a test process stopped at a publication step.
#[cfg(test)]
const STOPPED: i32 = 86;

/// Tests stop the process at a publication step, as a killed render stops:
/// `VORK_OUTPUT_EXIT_AT=publish:2` exits right after the second file is published,
/// `journal:1` after the first journal write, `displace:1` after the first occupant
/// is moved aside. `VORK_OUTPUT_SWAP_AT=displace:1=BYTES` instead writes BYTES at
/// the name just vacated, as another program would.
#[cfg(test)]
fn crash_point(step: &str, target: &Path) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let count = {
        let mut seen = SEEN.lock().unwrap_or_else(|error| error.into_inner());
        seen.push(step.to_owned());
        seen.iter().filter(|seen| *seen == step).count()
    };
    let at = |variable: &str| std::env::var(variable).ok().and_then(|at| {
        let (name, rest) = at.split_once(':')?;
        let (n, value) = rest.split_once('=').unwrap_or((rest, ""));
        (name == step && n.parse::<usize>().ok()? == count).then(|| value.to_owned())
    });
    if at("VORK_OUTPUT_EXIT_AT").is_some() { std::process::exit(STOPPED); }
    if let Some(bytes) = at("VORK_OUTPUT_SWAP_AT") { fs::write(target, bytes).expect("swap in a foreign file"); }
}
#[cfg(not(test))]
fn crash_point(_: &str, _: &Path) {}

#[cfg(test)]
thread_local! {
    /// Set by a test: the next check of a file moved aside fails as a read error would,
    /// after writing the given bytes at its name, if any, as another program would.
    static VERIFY_FAULT: std::cell::RefCell<Option<Option<Vec<u8>>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn verify_fault(target: &Path) -> std::io::Result<()> {
    let Some(taken) = VERIFY_FAULT.with(|fault| fault.borrow_mut().take()) else { return Ok(()) };
    if let Some(bytes) = taken { fs::write(target, bytes).expect("take the name"); }
    Err(std::io::Error::other("injected read error"))
}
#[cfg(not(test))]
fn verify_fault(_: &Path) -> std::io::Result<()> { Ok(()) }

/// Rename `from` to `to` unless `to` exists. Nothing is removed on failure.
fn move_noclobber(from: &Path, to: &Path) -> std::io::Result<()> {
    tempfile::TempPath::try_from_path(from)?.persist_noclobber(to).map_err(|error| {
        let _ = error.path.keep();
        error.error
    })
}

/// What a run has done for one destination.
#[derive(Default)]
struct Progress {
    /// This run's own directory beside the destination's files, made at its first write.
    work: Option<PathBuf>,
    /// This run's journal, `.vork-run-*/journal`.
    journal: Option<fs::File>,
    /// Whether the journal is the only record of something on disk: a payload this run
    /// published, or entries carried from the completion record it is replacing.
    needed: bool,
    /// SHA-256 of each file this run published, by native name.
    published: BTreeMap<Vec<u8>, String>,
    /// Earlier vork files this run moved aside and verified; removed when it ends.
    displaced: Vec<PathBuf>,
    retired: Vec<(Vec<u8>, String)>,
    pending: Vec<(PathBuf, tempfile::TempPath, String, Role)>,
    prepared: Option<PathBuf>,
    superseded: Vec<(PathBuf, serde_json::Value)>,
    moves: usize,
    complete: bool,
}

/// One destination of a run, admitted.
struct Run {
    inputs: Inputs,
    defer: bool,
    prepared_key: Option<String>,
    path: PathBuf,
    dir: PathBuf,
    receipt: PathBuf,
    plan: std::collections::HashMap<Vec<u8>, Role>,
    records: Records,
    /// The entries of the completion record this run replaces.
    carried: Vec<(Vec<u8>, String)>,
    progress: std::sync::Mutex<Progress>,
}

impl Run {
    /// Plan `path`, read its records and check every occupied planned name. Refuses,
    /// naming every file, when any is not vork's; changes nothing on disk.
    fn admit(path: &Path, outputs: &[Output], frames: &RangeInclusive<u32>, chunk: Option<&RangeInclusive<u32>>, inputs: &Inputs) -> Result<Self> {
        let planned = plan(path, outputs, frames, chunk);
        inputs.refuse(planned.iter().map(|(file, _)| file))?;
        let receipt = sidecar(path, "meta.json", chunk);
        let Loaded { records, carried, frames: covered, present: names } = {
            let _gate = claim::Gate::open(directory(path))?;
            load_records(path, &receipt)?
        };
        let dir = directory(path).to_owned();
        let defer = sequence(path) && (!carried.is_empty() || covered.range(frames.clone()).next().is_some());
        let superseded = if sequence(path) && names.iter().any(|name| name.starts_with(RUN_PREFIX.as_bytes())) {
            resume::superseded(path, frames, inputs)?
        } else { Vec::new() };
        let prepared_key = if defer { resume::key(inputs, &receipt)? } else { None };
        let run = Self {
            inputs: inputs.clone(), defer, prepared_key, path: path.to_owned(), dir, receipt, records, carried,
            plan: planned.iter().map(|(file, role)| (file.file_name().unwrap().as_encoded_bytes().to_vec(), *role)).collect(),
            progress: std::sync::Mutex::new(Progress { superseded, ..Default::default() }),
        };
        // What admission finds only refuses early. Nothing is remembered from it: a file
        // is replaced only after `place` has read the object it moved aside.
        let mut refused = Vec::new();
        for (file, role) in &planned {
            if *role == Role::Named || present(file)?.is_none() { continue; }
            let name = file.file_name().unwrap().as_encoded_bytes();
            let ours = match open_regular(file) {
                Some(mut opened) => run.vouches(*role, name, &mut opened, &Progress::default())?,
                None => false,
            };
            if !ours { refused.push((file, *role)); }
        }
        if let Some(((first, role), rest)) = refused.split_first() {
            let error = if *role == Role::Receipt { occupied(first) } else { foreign_frame(first) };
            return Err(if rest.is_empty() { error } else {
                let others: Vec<_> = rest.iter().map(|(file, _)| file.display().to_string()).collect();
                error.context(format!("also in the way: {}", others.join(", ")))
            });
        }
        run.warn_about_other_files(&names);
        Ok(run)
    }

    /// Warn, before rendering, about vork files this run leaves in place that a reader
    /// of the folder could take for part of its output. Nothing is changed. This is the
    /// one place that knows which earlier files a record proves are vork's.
    fn warn_about_other_files(&self, present: &HashSet<Vec<u8>>) {
        // Files the record this run replaces lists that this run does not write: frames
        // past a shorter clip's end, channels it no longer writes. Its own record lists
        // them only under `kept`, so a later run may still replace them.
        let mut left: Vec<_> = self.carried.iter().map(|(name, _)| name)
            .filter(|name| !self.plan.contains_key(*name) && present.contains(*name)).collect();
        left.sort();
        left.dedup();
        if !left.is_empty() {
            crate::warnings::dropped("output_leftovers", serde_json::json!(self.path),
                format!("{} from an earlier render of {} stay in {} and are not part of this render: {}; \
                    this render's meta.json lists only what it writes. Delete them if you no longer need them",
                    if left.len() == 1 { "1 file" } else { "files" }, self.path.display(), self.dir.display(), listed(&left)));
        }

    }

    /// Whether the open file at planned `name` is vork's to replace in role `role`.
    fn vouches(&self, role: Role, name: &[u8], file: &mut fs::File, progress: &Progress) -> Result<bool> {
        Ok(match role {
            Role::Named => true,
            Role::Receipt => read_head(file).is_some_and(|head| head.for_destination(&self.path)),
            Role::Payload => {
                let recorded = self.records.0.get(name);
                let published = progress.published.get(name);
                if recorded.is_none() && published.is_none() { return Ok(false); }
                let blake = recorded.is_some_and(|r| r.iter().any(|d| d.starts_with("blake3:")));
                let (sha, b3) = file_digests(file, blake)?;
                published == Some(&sha) || recorded.is_some_and(|r| {
                    r.contains(&format!("sha256:{sha}")) || b3.is_some_and(|b3| r.contains(&format!("blake3:{b3}")))
                })
            }
        })
    }

    /// The role of `path` in this run's plan.
    fn role(&self, path: &Path) -> Option<Role> {
        (parent(path) == self.dir.as_path()).then(|| self.plan.get(path.file_name()?.as_encoded_bytes()).copied()).flatten()
    }

    /// This run's own directory, `.vork-run-*` beside the destination's files, with
    /// its journal, made at the first write.
    fn work(&self, progress: &mut Progress) -> Result<PathBuf> {
        if let Some(work) = &progress.work { return Ok(work.clone()); }
        let work = tempfile::Builder::new().prefix(RUN_PREFIX).tempdir_in(&self.dir)
            .with_context(|| format!("create vork's working directory in {}", self.dir.display()))?.keep();
        progress.work = Some(work.clone());
        let mut journal = fs::OpenOptions::new().write(true).create_new(true).open(work.join(JOURNAL))?;
        writeln!(journal, "{JOURNAL_HEADER} {}", hex(destination_name(&self.path).as_encoded_bytes()))?;
        progress.journal = Some(journal);
        Ok(work)
    }

    fn stage(&self, path: &Path, write: impl FnOnce(&mut tempfile::NamedTempFile) -> Result<()>) -> Result<tempfile::NamedTempFile> {
        let work = self.work(&mut self.progress.lock().unwrap_or_else(|error| error.into_inner()))?;
        let mut staging = tempfile::Builder::new();
        staging.prefix("stage-");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            staging.permissions(fs::Permissions::from_mode(0o666));
        }
        let mut file = staging.tempfile_in(&work).with_context(|| format!("stage {}", path.display()))?;
        write(&mut file)?;
        Ok(file)
    }

    /// Publish files of this destination as a set: every one is staged, its digest
    /// journaled, then each is put in place (`place`), the named file last, so a
    /// refused sibling leaves the file the user named as it was.
    fn publish(&self, mut files: Vec<(PathBuf, tempfile::NamedTempFile, String)>) -> Result<()> {
        let mut roles = Vec::with_capacity(files.len());
        for (path, _, _) in &files {
            let role = self.role(path).with_context(|| format!("{} is not among this run's outputs", path.display()))?;
            anyhow::ensure!(role != Role::Receipt, "{} is published by completing the run", path.display());
            roles.push(role);
        }
        let mut order: Vec<_> = (0..files.len()).collect();
        order.sort_by_key(|&i| roles[i] == Role::Named);
        let mut taken: Vec<_> = files.drain(..).map(Some).collect();
        let files: Vec<_> = order.iter().map(|&i| taken[i].take().unwrap()).collect();
        let roles: Vec<_> = order.iter().map(|&i| roles[i]).collect();
        let mut progress = self.progress.lock().unwrap_or_else(|error| error.into_inner());
        if self.defer {
            for ((path, _, _), role) in files.iter().zip(&roles) {
                if present(path)?.is_some() {
                    let ours = match open_regular(path) {
                        Some(mut file) => self.vouches(*role, path.file_name().unwrap().as_encoded_bytes(), &mut file, &progress)?,
                        None => false,
                    };
                    if !ours { return Err(foreign_frame(path)); }
                }
            }
            progress.pending.extend(files.into_iter().zip(roles).map(|((path, staged, digest), role)| {
                (path, staged.into_temp_path(), digest, role)
            }));
            return Ok(());
        }
        self.publish_ready(&mut progress, files, roles)
    }

    fn publish_ready(&self, progress: &mut Progress, files: Vec<(PathBuf, tempfile::NamedTempFile, String)>, roles: Vec<Role>) -> Result<()> {
        resume::supersede(self, progress)?;
        let lines: String = files.iter().zip(&roles).filter(|(_, role)| **role == Role::Payload)
            .map(|((path, _, digest), _)| format!("{} {digest}\n", hex(path.file_name().unwrap().as_encoded_bytes()))).collect();
        if !lines.is_empty() {
            // Record before publishing: a published file is never missing from a record.
            progress.journal.as_mut().expect("an admitted run's journal").write_all(lines.as_bytes())?;
            crash_point("journal", &self.dir);
        }
        for ((path, staged, digest), role) in files.into_iter().zip(roles) {
            self.place(progress, staged, &path, role)?;
            progress.needed |= role == Role::Payload;
            progress.published.insert(path.file_name().unwrap().as_encoded_bytes().to_vec(), digest);
            crash_point("publish", &path);
        }
        Ok(())
    }

    fn publish_bytes(&self, files: Vec<(PathBuf, Vec<u8>)>) -> Result<()> {
        let staged = files.into_iter().map(|(path, bytes)| {
            // Overlap disk staging with SHA-256 on large payloads (EXR/PNG frames).
            if bytes.len() >= 256 * 1024 {
                let (staged, digest) = std::thread::scope(|scope| {
                    let hash = scope.spawn(|| sha256(&bytes));
                    let staged = self.stage(&path, |file| Ok(file.write_all(&bytes)?));
                    let digest = hash.join().expect("sha256 worker panicked");
                    (staged, digest)
                });
                Ok((path, staged?, digest))
            } else {
                let staged = self.stage(&path, |file| Ok(file.write_all(&bytes)?))?;
                Ok((path, staged, sha256(&bytes)))
            }
        }).collect::<Result<Vec<_>>>()?;
        self.publish(staged)
    }

    /// Put `staged` at `target`. The named destination is replaced. Any other name is
    /// created only if free; an occupant is first moved into this run's directory and
    /// checked there, so the decision is about the object actually replaced. An
    /// occupant that is not vork's is moved back, or left in the run's directory and
    /// named if its name was taken meanwhile; it is never removed.
    fn place(&self, progress: &mut Progress, staged: tempfile::NamedTempFile, target: &Path, role: Role) -> Result<()> {
        if role == Role::Named {
            staged.persist(target).map_err(|error| error.error).with_context(|| format!("publish {}", target.display()))?;
            return Ok(());
        }
        let name = target.file_name().unwrap().as_encoded_bytes();
        let mut staged = staged;
        for _ in 0..3 {
            match staged.persist_noclobber(target) {
                Ok(_) => return Ok(()),
                Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => staged = error.file,
                Err(error) => return Err(error.error).with_context(|| format!("publish {}", target.display())),
            }
            progress.moves += 1;
            let aside = self.work(progress)?.join(format!("displaced-{}", progress.moves));
            match move_noclobber(target, &aside) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error).with_context(|| format!("move {} aside to replace it", target.display())),
            }
            crash_point("displace", target);
            // Decided by the content of the object moved aside, never by its metadata:
            // an edit can keep a file's size, inode and modification time.
            let ours = match open_regular(&aside) {
                Some(mut file) => verify_fault(target).map_err(Into::into).and_then(|()| self.vouches(role, name, &mut file, progress)),
                None => Ok(false),
            };
            if let Ok(true) = ours {
                // The earlier file is removed only once the new one is in its place.
                return match staged.persist_noclobber(target) {
                    Ok(_) => Ok(progress.displaced.push(aside)),
                    Err(error) => Err(error.error).with_context(|| format!(
                        "publish {}: another file took the name while vork replaced its own; vork's earlier file is kept at {}",
                        target.display(), aside.display())),
                };
            }
            // Not shown to be vork's, or unreadable: it goes back to its name.
            return Err(match (ours, move_noclobber(&aside, target)) {
                (Ok(_), Ok(())) => foreign_frame(target).context("it appeared during the render and is kept"),
                (Ok(_), Err(_)) => anyhow::anyhow!("a file that appeared at {} during the render is kept at {}", target.display(), aside.display())
                    .context(crate::failure::FailureKind::Usage),
                (Err(error), Ok(())) => error.context(format!(
                    "vork could not read {} to check that it wrote it; the file is kept as it was", target.display())),
                (Err(error), Err(_)) => error.context(format!(
                    "vork could not read {} to check that it wrote it, and another file took the name; it is kept at {}",
                    target.display(), aside.display())),
            });
        }
        anyhow::bail!("{} kept changing while vork published it", target.display())
    }

    /// Publish this destination's completion record last. It lists under `files` the
    /// SHA-256 of every file this run published and under `kept` what the record it
    /// replaces vouched for that this run left in place.
    fn complete(&self, bytes: &[u8]) -> Result<()> {
        let serde_json::Value::Object(mut record) = serde_json::from_slice(bytes).context("completion record")? else {
            anyhow::bail!("a completion record is a JSON object");
        };
        if self.defer {
            let mut progress = self.progress.lock().unwrap_or_else(|e| e.into_inner());
            self.work(&mut progress)?;
            let mut replaced: std::collections::BTreeSet<u32> = progress.pending.iter().filter_map(|(path, _, _, _)| {
                ranges::frame_of(&self.path, &stored_name(path.file_name()?))
            }).collect();
            if let Some(rows) = record.get("frames").and_then(|rows| rows.as_array()) {
                replaced.extend(rows.iter().filter_map(ranges::row_index));
            }
            resume::supersede(self, &mut progress)?;
            ranges::retire(self, &mut progress, &replaced)?;
            resume::retired(&mut progress)?;
            for (path, temp, digest, role) in std::mem::take(&mut progress.pending) {
                let file = fs::OpenOptions::new().read(true).write(true).open(&temp)?;
                let staged = tempfile::NamedTempFile::from_parts(file, temp);
                self.publish_ready(&mut progress, vec![(path, staged, digest)], vec![role])?;
            }
        }
        let mut files = self.progress.lock().unwrap_or_else(|error| error.into_inner()).published.clone();
        if Destination::of(&self.path) == Destination::Video {
            // The encoder publishes a movie itself.
            let digest = record.get("payload_sha256").and_then(|d| d.as_str()).map(str::to_owned).or_else(|| payload_digest(&self.path));
            if let Some(digest) = digest { files.insert(self.path.file_name().unwrap().as_encoded_bytes().to_vec(), digest); }
        }
        let mut kept = BTreeMap::new();
        {
            let progress = self.progress.lock().unwrap_or_else(|error| error.into_inner());
            let previous = if self.defer { &progress.retired } else { &self.carried };
            for (name, digest) in previous {
                if !files.contains_key(name) { kept.insert(name.clone(), digest.clone()); }
            }
        }
        let list = |entries: &BTreeMap<Vec<u8>, String>| -> serde_json::Value {
            entries.iter().map(|(name, digest)| serde_json::json!({"name": stored(name), "sha256": digest})).collect()
        };
        record.insert("schema".into(), RECEIPT_SCHEMA.into());
        if !record.get("version").is_some_and(|v| v.is_i64() || v.is_u64()) { record.insert("version".into(), 1.into()); }
        record.insert("output".into(), serde_json::json!([stored_name(destination_name(&self.path))]));
        record.insert("files".into(), list(&files));
        record.insert("kept".into(), list(&kept));
        let bytes = serde_json::value_to_vec_pretty(&serde_json::Value::Object(record))?;
        let staged = self.stage(&self.receipt, |file| Ok(file.write_all(&bytes)?))?;
        let mut progress = self.progress.lock().unwrap_or_else(|error| error.into_inner());
        if !kept.is_empty() {
            // The record about to be replaced is the only other record of these.
            let lines: String = kept.iter().map(|(name, digest)| format!("{} {digest}\n", hex(name))).collect();
            progress.journal.as_mut().expect("an admitted run's journal").write_all(lines.as_bytes())?;
            progress.needed = true;
            crash_point("journal", &self.dir);
        }
        self.place(&mut progress, staged, &self.receipt, Role::Receipt).context("publish output metadata")?;
        progress.complete = true;
        crash_point("publish", &self.receipt);
        Ok(())
    }
}

impl Drop for Run {
    /// Remove what this run made: the earlier files it replaced, its journal once its
    /// completion record lists everything (or when it vouches for nothing on disk), and its
    /// directory if that leaves it empty. A foreign file left there stays.
    fn drop(&mut self) {
        let progress = self.progress.get_mut().unwrap_or_else(|error| error.into_inner());
        let Some(work) = &progress.work else { return };
        progress.pending.clear();
        if let Some(path) = &progress.prepared {
            let _ = fs::remove_file(path);
            let _ = fs::remove_dir(parent(path));
        }
        progress.journal = None;
        for aside in &progress.displaced { let _ = fs::remove_file(aside); }
        if progress.complete || !progress.needed { let _ = fs::remove_file(work.join(JOURNAL)); }
        let _ = fs::remove_dir(work);
    }
}

mod claim;
mod ranges;
pub(crate) mod resume;

/// Return the selected indices without a receipt matching all of that frame's files.
pub fn incomplete_frames(path: &Path, frames: RangeInclusive<u32>) -> Result<impl Iterator<Item = u32> + use<>> {
    anyhow::ensure!(numbered_sequence(path) && !frames.is_empty(), "expected a frame sequence and an inclusive frame range");
    let dir = directory(path);
    let names = match fs::read_dir(dir) {
        Ok(entries) => entries.map(|entry| entry.map(|e| e.file_name())).collect::<std::io::Result<Vec<_>>>()?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(error).with_context(|| format!("read frame directory {}", dir.display())),
    };
    let entries: BTreeMap<_, _> = names.iter().map(|name| (name.as_encoded_bytes(), name)).collect();
    let mut complete = HashSet::new();
    for receipt in receipt_names(path, &names) {
        let Some(head) = open_regular(&receipt).and_then(|file| read_head(&file)) else { continue };
        if !head.for_destination(path) { continue; }
        let mut matches = BTreeMap::new();
        for file in &head.files {
            let Some(index) = ranges::frame_of(path, &file.name) else { continue };
            if !frames.contains(&index) || complete.contains(&index) { continue; }
            let digest = stored_bytes(&file.name).and_then(|name| entries.get(name.as_slice()).copied())
                .and_then(|name| payload_digest(&dir.join(name)));
            *matches.entry(index).or_insert(true) &= digest.as_ref() == Some(&file.sha256);
        }
        complete.extend(matches.into_iter().filter_map(|(i, yes)| yes.then_some(i)));
    }
    Ok(frames.filter(move |i| !complete.contains(i)))
}
use claim::Claim;

pub(crate) struct OutputRun {
    // A frame writer's `Sink` keeps its run until the writer is done.
    runs: std::sync::Arc<[Run]>,
    _claims: std::sync::Arc<[Claim]>,
}

/// Where a frame writer publishes one destination's files.
#[derive(Clone)]
pub(crate) struct Sink { runs: std::sync::Arc<[Run]>, index: usize }

impl Sink {
    /// Publish one frame of the destination as a set: a still with its depth, AOV and
    /// other channel siblings, or one sequence frame's planes.
    pub(crate) fn write_frames(&self, files: Vec<(PathBuf, Vec<u8>)>) -> Result<()> {
        self.runs[self.index].publish_bytes(files)
    }
}

fn stage(
    directory: &Path,
    path: &Path,
    write: impl FnOnce(&mut tempfile::NamedTempFile) -> Result<()>,
) -> Result<tempfile::NamedTempFile> {
    let mut staging = tempfile::Builder::new();
    staging.prefix(".vork-stage-").suffix(".tmp");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        staging.permissions(fs::Permissions::from_mode(0o666));
    }
    let mut file = staging
        .tempfile_in(directory)
        .with_context(|| format!("stage {}", path.display()))?;
    write(&mut file)?;
    Ok(file)
}

/// Write a file outside any output run (no ownership), replacing it atomically.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    stage(parent(path), path, |file| Ok(file.write_all(bytes)?))?
        .persist(path)
        .map_err(|error| error.error)
        .with_context(|| format!("publish {}", path.display()))?;
    Ok(())
}

/// Publish a content-addressed file atomically when absent, without truncating
/// or rewriting an already published destination.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn write_atomic_once(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.try_exists()? {
        return Ok(());
    }
    match stage(parent(path), path, |file| Ok(file.write_all(bytes)?))?.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.error).with_context(|| format!("publish {}", path.display())),
    }
}

/// Publish a content-addressed resource once. An existing regular file can be
/// reused when it contains the expected bytes, but can never be replaced.
pub fn publish_immutable(path: &Path, bytes: &[u8]) -> Result<()> {
    publish_immutable_with(path, bytes.len() as u64, blake3::hash(bytes), |file| {
        Ok(file.write_all(bytes)?)
    })
}

pub(crate) fn publish_immutable_with(
    path: &Path,
    len: u64,
    expected: blake3::Hash,
    write: impl FnOnce(&mut std::fs::File) -> Result<()>,
) -> Result<()> {
    let check = || -> Result<()> {
        let file = open_regular(path).with_context(|| format!("expected regular sidecar at {}", path.display()))?;
        let mut digest = blake3::Hasher::new();
        anyhow::ensure!(file.metadata()?.len() == len
            && digest.update_reader(file)?.finalize() == expected,
            "existing sidecar differs at {}", path.display());
        Ok(())
    };
    if present(path)?.is_some() {
        return check();
    }
    fs::create_dir_all(parent(path))?;
    let mut workspace = tempfile::Builder::new();
    workspace.prefix(".vork-sidecar-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        workspace.permissions(fs::Permissions::from_mode(0o700));
    }
    let work = workspace.tempdir_in(parent(path))?;
    let file = stage(work.path(), path, |file| {
        write(file.as_file_mut())?;
        Ok(file.as_file().sync_all()?)
    })?;
    match file.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => check(),
        Err(error) => Err(error.error).with_context(|| format!("publish sidecar {}", path.display())),
    }
}

impl OutputRun {
    /// Called before any encoder attaches or frame writer opens a final path. Claims
    /// every name the run writes for each destination against other vork processes,
    /// then refuses, naming each, any occupied name that is not vork's to replace.
    /// Removes nothing. `outputs` are the channels written, `frames` the frames.
    pub(crate) fn begin(paths: &[PathBuf], outputs: &[Output], frames: RangeInclusive<u32>, selection: Selection, inputs: &Inputs) -> Result<Self> {
        let chunk = (selection == Selection::Chunk).then_some(&frames);
        let selected = (selection != Selection::Clip).then_some(&frames);
        let directories: Vec<_> = paths
            .iter()
            .map(|path| fs::canonicalize(directory(path)))
            .collect::<std::io::Result<_>>()?;
        let namespaces: Vec<_> = paths.iter().map(|path| namespace(path, outputs, selected, chunk)).collect();
        for i in 0..paths.len() {
            for j in 0..i {
                if conflicts(&directories[i], &namespaces[i], &directories[j], &namespaces[j]) {
                    return Err(anyhow::anyhow!(
                        "overlapping output namespaces: {} and {}",
                        paths[j].display(),
                        paths[i].display()
                    )
                    .context(crate::failure::FailureKind::Usage));
                }
            }
        }
        let mut by_directory = std::collections::BTreeMap::<_, Vec<_>>::new();
        for ((directory, path), names) in directories.iter().zip(paths).zip(namespaces) {
            by_directory.entry(directory).or_default().push((path, names));
        }
        // Claim every destination before checking what its names hold.
        let claims = if let Some(lease) = &inputs.lease {
            lease.for_selection(paths, &frames, outputs)?
        } else {
            by_directory.into_iter()
                .map(|(directory, names)| Claim::acquire(directory, &names))
                .collect::<Result<Vec<_>>>()?.into()
        };
        let runs = paths.iter().map(|path| Run::admit(path, outputs, &frames, chunk, inputs)).collect::<Result<Vec<_>>>()?;
        Ok(Self { runs: runs.into(), _claims: claims })
    }

    fn run(&self, path: &Path) -> Result<&Run> {
        self.runs.iter().find(|run| run.role(path).is_some())
            .with_context(|| format!("{} is not among this run's outputs", path.display()))
    }

    /// Where the frame writer of `destination` publishes.
    pub(crate) fn sink(&self, destination: &Path) -> Sink {
        let index = self.runs.iter().position(|run| run.path == destination).expect("an admitted destination");
        Sink { runs: self.runs.clone(), index }
    }

    /// Publish a camera or timing sidecar.
    pub(crate) fn write_sidecar(&self, path: &Path, bytes: &[u8]) -> Result<()> {
        self.run(path)?.publish_bytes(vec![(path.to_owned(), bytes.to_vec())])
    }

    pub(crate) fn write_wav(&self, path: &Path, frames: &[vork_audio::Frame]) -> Result<()> {
        let run = self.run(path)?;
        let staged = run.stage(path, |file| vork_audio::write_wav(file.path(), frames))?;
        let digest = payload_digest(staged.path()).with_context(|| format!("read the staged {}", path.display()))?;
        run.publish(vec![(path.to_owned(), staged, digest)])
    }

    /// All data, camera and diagnostic writes must succeed before this call. Other
    /// sidecars in `metadata` publish first, then each completion record (`Run::complete`).
    /// Files appear one rename at a time and the completion record is the last; while
    /// a later run of the destination stops partway, this record's digests no longer
    /// match the files it lists, so it cannot pass for that run's success.
    pub(crate) fn complete(&self, metadata: &[(PathBuf, Vec<u8>)]) -> Result<()> {
        for (path, bytes) in metadata {
            let run = self.run(path)?;
            if *path != run.receipt { run.publish_bytes(vec![(path.clone(), bytes.clone())])?; }
        }
        // Finish private staging for every destination before any old receipt
        // is retired. A stopped multi-output command can reuse each generation.
        for (path, bytes) in metadata {
            let run = self.run(path)?;
            if *path == run.receipt && run.prepared_key.is_some() {
                let record = serde_json::from_slice(bytes).context("completion record")?;
                let mut progress = run.progress.lock().unwrap_or_else(|e| e.into_inner());
                resume::prepare(run, &mut progress, record)?;
            }
        }
        for (path, bytes) in metadata {
            let run = self.run(path)?;
            if *path == run.receipt { run.complete(bytes)?; }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receipt_reader_reads_large_records_in_blocks() {
        struct Blocks<'a>(&'a [u8]);
        impl std::io::Read for Blocks<'_> {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                assert!(buffer.len() > 1, "receipt parser issued a single-byte read");
                self.0.read(buffer)
            }
        }
        let value = "r".repeat(64 * 1024);
        let bytes = serde_json::to_vec(&value).unwrap();
        assert_eq!(read_record::<String>(Blocks(&bytes)).unwrap(), value);
    }

    #[test]
    fn immutable_sidecar_concurrent_exports_leave_only_the_shared_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("shared.bin");
        let bytes = b"shared geometry";
        let both_staged = std::sync::Barrier::new(2);
        let publish = || publish_immutable_with(&path, bytes.len() as u64, blake3::hash(bytes), |file| {
            file.write_all(bytes)?;
            both_staged.wait();
            Ok(())
        });
        std::thread::scope(|scope| -> Result<()> {
            let first = scope.spawn(&publish);
            let second = scope.spawn(&publish);
            first.join().unwrap()?;
            second.join().unwrap()
        })?;
        assert_eq!(fs::read(&path)?, bytes);
        for entry in fs::read_dir(dir.path())? {
            assert_eq!(entry?.path(), path);
        }
        Ok(())
    }

    #[test]
    fn immutable_sidecar_failed_write_leaves_no_partial_texture() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("texture.png");
        let bytes = b"texture data";
        let result = publish_immutable_with(&path, bytes.len() as u64, blake3::hash(bytes), |file| {
            file.write_all(&bytes[..3])?;
            anyhow::bail!("source read failed")
        });
        assert_eq!(result.unwrap_err().to_string(), "source read failed");
        assert!(fs::read_dir(dir.path())?.next().is_none());
        Ok(())
    }

    #[test]
    fn write_atomic_once_never_exposes_truncated_bytes_or_leftovers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let payload = vec![b'M'; 128 * 1024];
        for round in 0..8 {
            let path = dir.path().join(format!("entry-{round}.metal"));
            let done = std::sync::atomic::AtomicBool::new(false);
            let barrier = std::sync::Barrier::new(9);
            std::thread::scope(|scope| {
                let reader = scope.spawn(|| {
                    barrier.wait();
                    while !done.load(std::sync::atomic::Ordering::Acquire) {
                        match fs::read(&path) {
                            Ok(bytes) => assert_eq!(bytes, payload),
                            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                            Err(error) => panic!("unexpected read error: {error}"),
                        }
                    }
                });
                std::thread::scope(|writers| {
                    for _ in 0..8 {
                        writers.spawn(|| {
                            barrier.wait();
                            for _ in 0..16 {
                                write_atomic_once(&path, &payload).unwrap();
                            }
                        });
                    }
                });
                done.store(true, std::sync::atomic::Ordering::Release);
                reader.join().unwrap();
            });
            assert_eq!(fs::read(&path)?, payload);
        }
        let mut names: Vec<_> = fs::read_dir(dir.path())?
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, (0..8).map(|r| format!("entry-{r}.metal")).collect::<Vec<_>>());
        Ok(())
    }

    /// The channels these tests render unless they say otherwise.
    fn test_outputs() -> Vec<Output> {
        Output::builtins().chain(["old", "mask", "custom-name"].map(|name| Output::Aov(name.into()))).collect()
    }

    /// A run of `paths` as the tests describe it: `frames` None is the whole clip
    /// (frames 0 to 3), else a chunk or a still of those frames.
    fn begin(paths: &[PathBuf], frames: Option<RangeInclusive<u32>>, chunk: bool) -> Result<OutputRun> {
        let selection = Selection::of(frames.is_some() && !chunk, chunk);
        OutputRun::begin(paths, &test_outputs(), frames.unwrap_or(0..=3), selection, &Default::default())
    }

    fn write_frame(run: &OutputRun, destination: &Path, path: &Path, bytes: &[u8]) -> Result<()> {
        run.sink(destination).write_frames(vec![(path.to_owned(), bytes.to_vec())])
    }

    /// Every directory a run left beside its files.
    fn run_directories(dir: &Path) -> Vec<PathBuf> {
        fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().path())
            .filter(|path| path.file_name().unwrap().as_encoded_bytes().starts_with(RUN_PREFIX.as_bytes())).collect()
    }

    #[test]
    fn overwriting_a_sequence_with_a_large_receipt() -> Result<()> {
        use std::time::{Duration, Instant};
        let root = tempfile::tempdir()?;
        let destination = root.path().join("preview-%06d.exr");
        let frame = exr_frame_path(&destination, 0);
        let receipt = sidecar(&destination, "meta.json", None);
        let metadata = serde_json::to_vec(&serde_json::json!({"detail": "x".repeat(3 * 1024 * 1024)}))?;
        let publish = |payload: &[u8]| -> Result<Duration> {
            let start = Instant::now();
            let run = begin(std::slice::from_ref(&destination), None, false)?;
            write_frame(&run, &destination, &frame, payload)?;
            run.complete(&[(receipt.clone(), metadata.clone())])?;
            drop(run);
            Ok(start.elapsed())
        };
        let fresh = publish(b"first")?;
        let overwrite = publish(b"second")?;
        assert_eq!(fs::read(frame)?, b"second");
        // Allow extra receipt parses and scheduler noise. Byte-at-a-time file
        // reads add millions of syscalls for this size of production receipt.
        assert!(overwrite < fresh * 20 + Duration::from_secs(1), "fresh {fresh:?}, overwrite {overwrite:?}");
        Ok(())
    }

    #[test]
    fn writer_names_belong_to_the_destination() {
        for path in [Path::new("frames/"), Path::new("still.PNG")] {
            let names = namespace(path, &test_outputs(), None, None);
            for output in Output::builtins().chain([Output::Aov("custom-name".into())]) {
                let file = if let Some(suffix) = output.png_suffix() {
                    png_frame_path(path, 12, &suffix)
                } else {
                    assert_eq!(output, Output::Camera);
                    sidecar(path, "camera.json", None)
                };
                let literal = literal(file.file_name().unwrap().as_encoded_bytes());
                assert!(names.iter().any(|name| intersects(&name.tokens, &literal)), "{file:?}");
            }
        }
    }

    #[test]
    fn disjoint_patterns_keep_their_own_records() -> Result<()> {
        for live in [false, true] {
            let root = tempfile::tempdir()?;
            let whole = root.path().join("shot_000000-000009_%06d.exr");
            let run = begin(&[whole], None, false)?;
            let meta = root.path().join("shot_000000-000009.exr.meta.json");
            let timing = root.path().join("shot_000000-000009.exr.timings.json");
            fs::write(&timing, b"whole timing")?;
            run.complete(&[(meta.clone(), br#"{"whole":"success"}"#.to_vec())])?;
            let whole = fs::read(&meta)?;
            let _writer = live.then_some(run);
            let chunk = root.path().join("shot_%06d.exr");
            let _chunk = begin(&[chunk], Some(2..=3), true)?;
            assert_eq!(fs::read(meta)?, whole);
            assert_eq!(fs::read(timing)?, b"whole timing");
        }
        Ok(())
    }

    #[test]
    fn published_claims_reserve_names_for_previous_readers() -> Result<()> {
        use std::io::{BufRead, BufReader};
        let root = tempfile::tempdir()?;
        let whole = root.path().join("shot_000000-000009_%06d.exr");
        let _run = begin(&[whole], None, false)?;
        let chunk_manifest = literal(b"shot_000002-000003.exr.meta.json");
        let whole_frame = literal(b"shot_000000-000009_000001.exr");
        let mut versions = HashSet::new();
        for entry in fs::read_dir(root.path())? {
            let entry = entry?;
            if entry.path().extension() != Some(OsStr::new("claim")) { continue; }
            let mut reader = BufReader::new(fs::File::open(entry.path())?);
            let mut header = String::new();
            reader.read_line(&mut header)?;
            // Decode the original wire formats without the current claim reader.
            if header.starts_with("vork output claim v1 ") {
                let names: Vec<Vec<Token>> = serde_json::from_reader(reader)?;
                assert!(names.iter().any(|tokens| intersects(tokens, &whole_frame)));
                versions.insert(1);
            } else if header.starts_with("vork output claim v2 ") {
                let names: Vec<Name> = serde_json::from_reader(reader)?;
                assert!(names.iter().any(|name| !name.shared && intersects(&name.tokens, &chunk_manifest)));
                versions.insert(2);
            }
        }
        assert_eq!(versions, HashSet::from([1, 2]));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn overlapping_native_exr_range_keeps_the_completed_record() -> Result<()> {
        use std::os::unix::ffi::OsStringExt;
        let root = tempfile::tempdir()?;
        let mut stem = OsString::from_vec(b"shot-\xff-".to_vec());
        let probe = root.path().join(&stem);
        // Probe this volume so filesystems that allow raw bytes still test them.
        match fs::File::create_new(&probe) {
            Ok(file) => {
                drop(file);
                fs::remove_file(&probe)?;
            }
            Err(error) if error.raw_os_error() == Some(libc::EILSEQ) => stem = "shot-λ-".into(),
            Err(error) => return Err(error.into()),
        }
        let mut name = stem.clone();
        name.push("%06d.exr");
        let path = root.path().join(name);
        let paths = std::slice::from_ref(&path);
        let run = begin(paths, Some(0..=9), true)?;
        let manifest = sidecar(&path, "meta.json", Some(&(0..=9)));
        stem.push("000000-000009.exr.meta.json");
        assert_eq!(manifest, root.path().join(stem));
        run.complete(&[(manifest.clone(), br#"{"old":"success"}"#.to_vec())])?;
        drop(run);
        let old = fs::read(&manifest)?;
        let _rewrite = begin(paths, Some(2..=3), true)?;
        assert_eq!(fs::read(&manifest)?, old);
        Ok(())
    }

    #[test]
    fn admission_honors_a_locked_v1_record() -> Result<()> {
        let root = tempfile::tempdir()?;
        let name = ".vork-output-legacy.claim";
        let file = fs::File::create(root.path().join(name))?;
        writeln!(&file, "vork output claim v1 {name}")?;
        let tokens: Vec<_> = b"clip.wav".iter().map(|byte| serde_json::json!({"Byte":byte})).collect();
        serde_json::to_writer(&file, &[tokens])?;
        file.lock_shared()?;
        let path = root.path().join("clip.wav");
        assert!(begin(std::slice::from_ref(&path), None, false).is_err());
        file.unlock()?;
        drop(file);
        let _run = begin(&[path], None, false)?;
        Ok(())
    }

    #[test]
    fn exr_frame_expansion_preserves_case_and_replaces_each_field() {
        let path = Path::new("sub-%06d/Take-%06d-copy-%06d.EXR");
        let frame = exr_frame_path(path, 1_000_000);
        assert_eq!(frame, Path::new("sub-%06d/Take-1000000-copy-1000000.EXR"));
        let planned = plan(path, &[Output::Color], &(1_000_000..=1_000_000), None);
        assert!(planned.iter().any(|(file, role)| *file == frame && *role == Role::Payload));
    }

    #[test]
    fn selected_frames_preserve_other_invocations_even_on_failure() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-output-range-{}", std::process::id()));
        for destination in ["frames", "frames.v2/", "clip-%06d.exr", "repeat-%06d2-%06d.exr", "Take-%06d.EXR"] {
            let path = root.join(destination);
            let dir = directory(&path);
            fs::create_dir_all(dir)?;
            let names = |frame: u32| -> Vec<String> {
                if destination.contains(EXR_FRAME_FIELD) {
                    vec![destination.replace("%06d", &format!("{frame:06}"))]
                } else {
                    [".png", ".depth.png", ".aov.old.png"].iter()
                        .map(|suffix| format!("{frame:06}{suffix}")).collect()
                }
            };
            let begin = |frames: &RangeInclusive<u32>| begin(std::slice::from_ref(&path), Some(frames.clone()), true);
            let render = |frames: &RangeInclusive<u32>, bytes: &[u8]| -> Result<()> {
                let run = begin(frames)?;
                for frame in frames.clone() {
                    for name in names(frame) { write_frame(&run, &path, &dir.join(name), bytes)?; }
                }
                run.complete(&[(sidecar(&path, "meta.json", Some(frames)), br#"{"version":3}"#.to_vec())])
            };
            let first = 216..=216;
            let second = 217..=218;
            render(&first, b"first success")?;
            let first_meta = fs::read(sidecar(&path, "meta.json", Some(&first)))?;
            // Files vork did not write, at names the second invocation would write.
            for frame in [217, 218, 219, 1_000_000] {
                for name in names(frame) { fs::write(dir.join(name), "old")?; }
            }
            fs::write(dir.join("notes.png"), "unrelated")?;
            let error = format!("{:#}", begin(&second).err().expect("foreign frames are refused"));
            assert!(error.contains("000217") || error.contains("000218"), "{error}");
            for frame in [217, 218, 219, 1_000_000] {
                for name in names(frame) { assert_eq!(fs::read(dir.join(name))?, b"old", "preserve {frame}"); }
            }
            for name in names(216) { assert_eq!(fs::read(dir.join(name))?, b"first success"); }
            assert_eq!(fs::read(dir.join("notes.png"))?, b"unrelated");
            // Moved aside by hand, the selection renders, and renders again over its own files.
            for frame in [217, 218] {
                for name in names(frame) { fs::rename(dir.join(&name), root.join(format!("kept-{name}")))?; }
            }
            render(&second, b"second success")?;
            render(&second, b"retry success")?;
            for name in names(217) { assert_eq!(fs::read(dir.join(name))?, b"retry success"); }
            for name in names(216) { assert_eq!(fs::read(dir.join(name))?, b"first success"); }
            assert_eq!(fs::read(sidecar(&path, "meta.json", Some(&first)))?, first_meta);
            let meta: serde_json::Value = serde_json::from_slice(&fs::read(sidecar(&path, "meta.json", Some(&second)))?)?;
            assert_eq!(meta["schema"], RECEIPT_SCHEMA);
            // A frame the user replaced since is refused and kept.
            let replaced = dir.join(&names(218)[0]);
            fs::write(&replaced, "user edit")?;
            assert!(begin(&second).is_err());
            assert_eq!(fs::read(&replaced)?, b"user edit");
            fs::remove_file(&replaced)?;
            // A foreign file at the selection's timing name is refused and kept.
            let timing = sidecar(&path, "timings.json", Some(&second));
            fs::write(&timing, r#"{"version":4,"stages":{}}"#)?;
            assert!(format!("{:#}", begin(&second).err().expect("foreign timing")).contains("timings.json"));
            assert_eq!(fs::read(&timing)?, br#"{"version":4,"stages":{}}"#);
            fs::remove_file(&timing)?;
            // A whole clip of frames 216 to 219 reaches frame 219, which vork did not write.
            let error = OutputRun::begin(std::slice::from_ref(&path), &test_outputs(), 216..=219, Selection::Clip, &Default::default()).err().expect("foreign frame 219");
            assert!(format!("{error:#}").contains("000219"), "{error:#}");
            for name in names(1_000_000) { assert_eq!(fs::read(dir.join(name))?, b"old"); }
            assert!(dir.join("notes.png").exists());
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn frames_replace_only_recorded_content_under_the_exact_name() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("frames/");
        let dir = directory(&path).to_owned();
        fs::create_dir_all(&dir)?;
        let user = root.path().join("notes.txt");
        fs::write(&user, b"user notes")?;
        // A link at a run directory's journal name points at a user file: it records nothing.
        fs::create_dir(dir.join(format!("{RUN_PREFIX}planted")))?;
        std::os::unix::fs::symlink(&user, dir.join(format!("{RUN_PREFIX}planted")).join(JOURNAL))?;
        let render = |bytes: &[u8]| -> Result<()> {
            let run = begin(std::slice::from_ref(&path), Some(0..=1), true)?;
            for frame in 0..=1 { write_frame(&run, &path, &png_frame_path(&path, frame as usize, ".png"), bytes)?; }
            run.complete(&[(sidecar(&path, "meta.json", Some(&(0..=1))), b"{}".to_vec())])
        };
        render(b"first")?;
        render(b"second")?;
        assert_eq!(fs::read(dir.join("000001.png"))?, b"second");
        assert_eq!(fs::read(&user)?, b"user notes");
        // A frame another name's record lists is not this name's.
        fs::write(dir.join("000002.png"), b"second")?;
        let error = begin(std::slice::from_ref(&path), Some(2..=2), true).err().expect("unrecorded frame refused");
        assert!(format!("{error:#}").contains("000002.png"), "{error:#}");
        assert_eq!(fs::read(dir.join("000002.png"))?, b"second");
        // A differently cased file is another name on this volume: never examined or touched.
        fs::write(dir.join("000003.PNG"), b"user frame")?;
        let run = begin(std::slice::from_ref(&path), Some(3..=3), true)?;
        write_frame(&run, &path, &dir.join("000003.png"), b"frame")?;
        drop(run);
        assert_eq!(fs::read(dir.join("000003.PNG"))?, b"user frame");
        Ok(())
    }

    #[test]
    fn receipt_output_must_be_this_destination() -> Result<()> {
        let root = tempfile::tempdir()?;
        let work = root.path().join("work");
        fs::create_dir_all(&work)?;
        let still = work.join("cut.png");
        let receipt = sidecar(&still, "meta.json", None);
        let admit = || begin(std::slice::from_ref(&still), None, false);
        // An absolute path or another name is not this destination: refused and kept.
        for output in [format!("{:?}", still.display().to_string()), r#""other.png""#.into(), format!("[{:?}]", still.display().to_string())] {
            let copied = format!(r#"{{"schema":"vork/receipt","version":3,"output":{output}}}"#);
            fs::write(&receipt, &copied)?;
            assert!(format!("{:#}", admit().err().expect("foreign receipt refused")).contains("cut.png.meta.json"), "{output}");
            assert_eq!(fs::read_to_string(&receipt)?, copied);
        }
        // Its own name, relative to the receipt, is ours, alone or among other entries.
        for output in [r#""cut.png""#, r#"["cut.png"]"#, r#"["/elsewhere/cut.png","cut.png"]"#] {
            fs::write(&receipt, format!(r#"{{"schema":"vork/receipt","version":3,"output":{output}}}"#))?;
            drop(admit()?);
        }
        // A directory destination's receipt lives inside it and refers to it as ".".
        let frames = work.join("frames/");
        fs::create_dir_all(&frames)?;
        let run = begin(std::slice::from_ref(&frames), None, false)?;
        run.complete(&[(sidecar(&frames, "meta.json", None), br#"{"version":3}"#.to_vec())])?;
        drop(run);
        let meta: serde_json::Value = serde_json::from_slice(&fs::read(sidecar(&frames, "meta.json", None))?)?;
        assert_eq!(meta["output"], serde_json::json!(["."]));
        drop(begin(std::slice::from_ref(&frames), None, false)?);
        Ok(())
    }

    #[test]
    fn selections_of_a_sequence_name_their_sidecars() {
        let frames = 100..=149;
        for (path, whole, selection) in [
            ("out/s09", "out/s09/meta.json", "out/s09/000100-000149.meta.json"),
            ("out/s09.v2/", "out/s09.v2/meta.json", "out/s09.v2/000100-000149.meta.json"),
            ("out/shot_%06d.exr", "out/shot.exr.meta.json", "out/shot_000100-000149.exr.meta.json"),
            ("out/%06d.exr", "out/meta.json", "out/000100-000149.exr.meta.json"),
            ("out/a.mp4", "out/a.mp4.meta.json", "out/a.mp4.meta.json"),
            ("out/a.png", "out/a.png.meta.json", "out/a.png.meta.json"),
            ("out/a.wav", "out/a.wav.meta.json", "out/a.wav.meta.json"),
        ] {
            let path = Path::new(path);
            assert_eq!(sidecar(path, "meta.json", None), Path::new(whole));
            assert_eq!(sidecar(path, "meta.json", Some(&frames)), Path::new(selection));
            if sequence(path) {
                let name = Path::new(selection).file_name().unwrap();
                assert_eq!(selection_of(path, name), Some(frames.clone()));
                // A record is never mistaken for a frame of its own sequence.
                let planned = plan(path, &test_outputs(), &frames, None);
                assert!(planned.iter().all(|(file, role)| file.file_name() != Some(name) || *role == Role::Receipt));
            }
        }
        let repeat = Path::new("repeat-%06d2-%06d.exr");
        let name = sidecar(repeat, "camera.json", Some(&(7..=1_000_000)));
        assert_eq!(name, Path::new("repeat-000007-10000002-000007-1000000.exr.camera.json"));
        assert_eq!(selection_of(repeat, name.as_os_str()), Some(7..=1_000_000));
        assert_eq!(selection_of(Path::new("shot_%06d.exr"), OsStr::new("take_000001-000002.exr.meta.json")), None);
    }

    #[test]
    fn disjoint_selections_of_one_sequence_run_at_once() -> Result<()> {
        let root = tempfile::tempdir()?;
        for destination in ["frames", "shot_%06d.exr"] {
            let path = root.path().join(destination);
            let one = std::slice::from_ref(&path);
            fs::create_dir_all(directory(&path))?;
            let (front, back) = (0..=9, 10..=19);
            let a = begin(one, Some(front.clone()), true)?;
            let b = begin(one, Some(back.clone()), true)?;
            for (frames, case) in [(Some(5..=12), "overlapping"), (Some(19..=19), "one shared frame"), (None, "whole clip")] {
                let error = begin(one, frames.clone(), frames.is_some()).err().expect(case);
                assert!(format!("{error:#}").contains("another vork process is writing"), "{case}");
            }
            // A still writes the output's own record, which live chunks clear.
            let error = begin(one, Some(30..=30), false).err().expect("still beside chunks");
            assert!(format!("{error:#}").contains("another vork process is writing"));
            let c = begin(one, Some(20..=20), true)?;
            for (run, frames) in [(&a, &front), (&b, &back)] {
                run.complete(&[(sidecar(&path, "meta.json", Some(frames)), b"{}".to_vec())])?;
            }
            drop((a, b, c));
            for frames in [&front, &back] {
                assert!(sidecar(&path, "meta.json", Some(frames)).exists());
            }
            let whole = begin(one, None, false)?;
            let error = begin(one, Some(0..=0), true).err().expect("whole clip is live");
            assert!(format!("{error:#}").contains("another vork process is writing"));
            whole.complete(&[(sidecar(&path, "meta.json", None), b"{}".to_vec())])?;
            drop(whole);
            assert!(sidecar(&path, "meta.json", Some(&front)).exists());
        }
        Ok(())
    }

    #[test]
    fn overwrite_keeps_previous_outputs_and_locks_until_finished() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-output-run-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        let cases = [
            (
                root.join("frames"),
                vec!["000000.png", "000003.depth.png", "000002.aov.old.png"],
                vec!["notes.png", "000003.unknown.png"],
            ),
            (
                root.join("still.png"),
                vec!["still.png", "still.depth.png", "still.aov.old.png"],
                vec!["other.png"],
            ),
            (
                root.join("clip-%06d.exr"),
                vec!["clip-000000.exr", "clip-000003.exr"],
                vec!["other-000000.exr"],
            ),
            (
                root.join("repeat-%06d2-%06d.exr"),
                vec!["repeat-0000002-000000.exr"],
                vec!["repeat-0000002-000001.exr"],
            ),
            (root.join("video.mp4"), vec!["video.mp4"], vec!["other.mp4"]),
        ];
        for (path, owned, unrelated) in cases {
            let directory = if path.extension().is_none() {
                &path
            } else {
                &root
            };
            fs::create_dir_all(directory)?;
            let first = begin(std::slice::from_ref(&path), None, false)?;
            for name in &owned {
                write_frame(&first, &path, &directory.join(name), b"old")?;
            }
            for name in &unrelated {
                fs::write(directory.join(name), "old")?;
            }
            first.complete(&["camera.json", "timings.json", "meta.json"].map(|suffix| (sidecar(&path, suffix, None), br#"{"version":1}"#.to_vec())))?;
            drop(first);
            let run = begin(std::slice::from_ref(&path), None, false)?;
            let conflict = begin(std::slice::from_ref(&path), None, false)
                .err()
                .expect("locked output");
            assert!(format!("{conflict:#}").contains("another vork process is writing"));
            // Admission removes nothing: this render replaces its own names.
            for suffix in ["meta.json", "camera.json", "timings.json"] {
                assert!(sidecar(&path, suffix, None).exists());
            }
            for name in owned.iter().chain(&unrelated) {
                assert_eq!(fs::read(directory.join(name))?, b"old", "{name}");
            }
            drop(run);
            let run = begin(std::slice::from_ref(&path), None, false)?;
            for name in &owned {
                write_frame(&run, &path, &directory.join(name), b"new")?;
            }
            run.complete(&[(sidecar(&path, "meta.json", None), br#"{"version":3}"#.to_vec())])?;
            let meta: serde_json::Value = serde_json::from_slice(&fs::read(sidecar(&path, "meta.json", None))?)?;
            assert_eq!((meta["schema"].as_str(), meta["version"].as_u64()), (Some(RECEIPT_SCHEMA), Some(3)));
            for name in &owned {
                assert_eq!(fs::read(directory.join(name))?, b"new", "{name}");
            }
            for name in &unrelated {
                assert_eq!(fs::read(directory.join(name))?, b"old", "{name}");
            }
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn still_refuses_unstamped_timing_and_keeps_every_file() -> Result<()> {
        // Audit 360-2: a file at the timing name that merely names this
        // destination is not proof of ownership. Refuse; remove nothing.
        // Movies and WAVs share the rule: a foreign receipt is refused and kept.
        for name in ["look.png", "clip.mp4", "tone.wav"] {
            let root = tempfile::tempdir()?;
            let still = root.path().join(name);
            let [meta, _, camera, timings] = SIDECARS.map(|suffix| sidecar(&still, suffix, None));
            let begin = || begin(std::slice::from_ref(&still), None, false);
            let unrelated = br#"{"version":4,"output":["look.png"],"sidecars":[],"stages":{"note":1}}"#;
            fs::write(&still, b"previous picture")?;
            fs::write(&timings, unrelated)?;
            let error = begin().err().expect("unstamped timing file must be refused");
            assert!(format!("{error:#}").contains(&format!("{name}.timings.json")));
            assert_eq!(fs::read(&timings)?, unrelated);
            assert_eq!(fs::read(&still)?, b"previous picture");
            fs::remove_file(&timings)?;

            // A foreign file at the receipt name is refused and kept.
            fs::write(&meta, b"{\"mine\":true}")?;
            let error = begin().err().expect("foreign receipt must be refused");
            assert!(format!("{error:#}").contains(&format!("{name}.meta.json")));
            assert_eq!(fs::read(&meta)?, b"{\"mine\":true}");

            // A markerless 0.8 bundle is refused the same way and kept whole.
            fs::write(&meta, b"{}")?;
            fs::write(&camera, b"camera")?;
            fs::write(&timings, unrelated)?;
            assert!(begin().is_err());
            for (path, bytes) in [(&meta, &b"{}"[..]), (&camera, b"camera"), (&timings, unrelated), (&still, b"previous picture")] {
                assert_eq!(fs::read(path)?, bytes);
            }
        }
        Ok(())
    }

    #[test]
    fn still_refuses_foreign_sidecars_before_removing_owned_outputs() -> Result<()> {
        let root = tempfile::tempdir()?;
        let still = root.path().join("look.png");
        let camera = sidecar(&still, "camera.json", None);
        let receipt = sidecar(&still, "meta.json", None);
        let scene = br#"{"version":2,"nodes":[]}"#;
        let begin = || begin(std::slice::from_ref(&still), None, false);
        let read = |path: &Path| -> Result<serde_json::Value> { Ok(serde_json::from_slice(&fs::read(path)?)?) };

        // A scene can already have the name of a possible sidecar.
        fs::write(&camera, scene)?;
        let error = begin().err().expect("foreign camera sidecar must be refused");
        assert!(format!("{error:#}").contains("look.png.camera.json"));
        assert_eq!(fs::read(&camera)?, scene);
        fs::remove_file(&camera)?;

        let run = begin()?;
        run.complete(&[
            (camera.clone(), br#"{"version":2,"generated":true}"#.to_vec()),
            (receipt.clone(), br#"{"version":3,"completion":1}"#.to_vec()),
        ])?;
        drop(run);
        let completion = fs::read(&receipt)?;
        assert_eq!(read(&receipt)?["schema"], RECEIPT_SCHEMA);
        assert_eq!(read(&receipt)?["output"], serde_json::json!(["look.png"]));

        // A user file can take the place of a once-owned sidecar.
        fs::remove_file(&camera)?;
        fs::write(&camera, scene)?;
        fs::write(&still, b"published picture")?;
        let error = begin().err().expect("replaced sidecar must be refused");
        assert!(format!("{error:#}").contains("look.png.camera.json"));
        assert_eq!(fs::read(&camera)?, scene);
        assert_eq!(fs::read(&receipt)?, completion);
        assert_eq!(fs::read(&still)?, b"published picture");
        fs::remove_file(&camera)?;

        // A receipt naming another destination is not this one's.
        let other = br#"{"schema":"vork/receipt","version":3,"output":["other.png"]}"#;
        fs::write(&receipt, other)?;
        assert!(begin().is_err());
        assert_eq!(fs::read(&receipt)?, other);
        // A receipt from before the schema field is ours only by its payload digest.
        let digest = payload_digest(&still).unwrap();
        fs::write(&receipt, format!(r#"{{"version":3,"payload_sha256":"{}"}}"#, "0".repeat(64)))?;
        assert!(begin().is_err());
        fs::write(&receipt, format!(r#"{{"version":3,"payload_sha256":"{digest}"}}"#))?;
        drop(begin()?);
        fs::write(&receipt, &completion)?;

        let rerender = begin()?;
        assert_eq!(fs::read(&receipt)?, completion);
        assert_eq!(fs::read(&still)?, b"published picture");
        rerender.complete(&[(receipt.clone(), br#"{"version":3,"completion":2}"#.to_vec())])?;
        assert_eq!(read(&receipt)?["completion"], 2);
        Ok(())
    }

    #[test]
    fn overlapping_namespaces_are_rejected_before_cleanup() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-output-overlap-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        for paths in [
            vec![root.clone(), root.join("000000.png")],
            vec![root.join("still.png"), root.join("still.depth.png")],
            vec![root.join("Still.png"), root.join("still.depth.png")],
            vec![root.join("still.png"), root.join("still.aov.mask.png")],
            vec![root.join("clip-%06d.exr"), root.join("clip-%06d.exr")],
        ] {
            let sentinel = root.join("000000.png"); fs::write(&sentinel, "live")?;
            assert!(format!("{:#}", begin(&paths, None, false).err().expect("overlap")).contains("overlapping"));
            assert_eq!(fs::read(&sentinel)?, b"live");
        }
        let nested = root.join("container.png"); fs::create_dir_all(&nested)?;
        fs::write(nested.join("000000.png"), "live")?;
        assert!(begin(&[nested.clone(), PathBuf::from(format!("{}/", nested.display()))], None, false).is_err());
        assert_eq!(fs::read(nested.join("000000.png"))?, b"live");
        let distinct = begin(&[root.join("a.png"),root.join("b.png"),root.join("video.mp4")], None, false)?;
        drop(distinct);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn overlapping_process_cannot_delete_live_frames() -> Result<()> {
        const CHILD: &str = "VORK_OUTPUT_OVERLAP_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            assert!(begin(&[PathBuf::from(root).join("000000.png")], None, false).is_err());
            return Ok(());
        }
        let root = std::env::temp_dir().join(format!("vork-output-process-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        let run = begin(std::slice::from_ref(&root), None, false)?;
        fs::write(root.join("000000.png"), "live")?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "output_run::tests::overlapping_process_cannot_delete_live_frames"])
            .env(CHILD, &root).status()?;
        assert!(status.success());
        assert_eq!(fs::read(root.join("000000.png"))?, b"live");
        drop(run); fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn processes_can_write_distinct_stills_in_one_directory() -> Result<()> {
        use crate::png_output::{CanvasPixels, FrameOutputWriter};
        use std::sync::Arc;

        fn write_still(run: &OutputRun, path: &Path, red: u8) -> Result<()> {
            let writer = FrameOutputWriter::canvas(path.to_owned(), run.sink(path), 1, 1, 1, 0, Default::default());
            let credit = Arc::new(crate::ring::Credit::default());
            let pixels = CanvasPixels::new(vec![red, 0, 0, 255], wgpu::TextureFormat::Rgba8Unorm);
            writer.push_canvas(0, Arc::new(pixels), Arc::new(credit.acquire()))?;
            writer.finish()
        }

        const CHILD: &str = "VORK_OUTPUT_STILLS_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            let root = PathBuf::from(root);
            let first = root.join("key_1.png");
            for path in [&first, &root.join("key_1.depth.png")] {
                let error = begin(std::slice::from_ref(path), None, false)
                    .err()
                    .expect("overlapping still");
                assert!(format!("{error:#}").contains("another vork process is writing"));
            }
            let second = root.join("key_2.png");
            let run = begin(std::slice::from_ref(&second), None, false)?;
            write_still(&run, &second, 128)?;
            run.complete(&[(sidecar(&second, "meta.json", None), b"{}".to_vec())])?;
            return Ok(());
        }

        let root = tempfile::tempdir()?;
        let first = root.path().join("key_1.png");
        let run = begin(std::slice::from_ref(&first), None, false)?;
        write_still(&run, &first, 255)?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "output_run::tests::processes_can_write_distinct_stills_in_one_directory",
            ])
            .env(CHILD, root.path())
            .status()?;
        assert!(status.success());
        assert_eq!(image::open(&first)?.into_rgba8().get_pixel(0, 0).0, [255, 0, 0, 255]);
        assert_eq!(image::open(root.path().join("key_2.png"))?.into_rgba8().get_pixel(0, 0).0, [128, 0, 0, 255]);
        assert!(!sidecar(&first, "meta.json", None).exists());
        assert!(sidecar(&root.path().join("key_2.png"), "meta.json", None).exists());

        // The first render failed before completion. It still released its claim.
        drop(run);
        let names = fs::read_dir(root.path())?.collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(
            names.len(),
            3,
            "only the pictures and the second manifest remain"
        );
        let run = begin(&[first], None, false)?;
        drop(run);
        Ok(())
    }

    #[test]
    fn admission_preserves_unrelated_files_with_claim_names() -> Result<()> {
        let root = tempfile::tempdir()?;
        let files: &[(&str, &[u8])] = &[
            (".vork-output-notes.claim", b""),
            (".vork-output-data.claim", b"[[{\"Byte\":42}]]"),
            (
                ".vork-output-invalid.claim",
                b"vork output claim v1 .vork-output-invalid.claim\ninvalid",
            ),
            #[cfg(unix)]
            (".vork-output-admission.tmp", b"notes"),
        ];
        for (name, contents) in files {
            fs::write(root.path().join(name), contents)?;
        }
        let path = root.path().join("still.png");
        let run = begin(std::slice::from_ref(&path), None, false)?;
        let error = begin(&[path], None, false).err().expect("live claim");
        assert!(format!("{error:#}").contains("another vork process is writing"));
        drop(run);
        assert_eq!(fs::read_dir(root.path())?.count(), files.len());
        for (name, contents) in files {
            assert_eq!(fs::read(root.path().join(name))?, *contents);
        }
        Ok(())
    }

    #[test]
    fn admission_keeps_claim_from_killed_process() -> Result<()> {
        use std::{
            io::Read,
            process::{Command, Stdio},
            thread,
            time::{Duration, Instant},
        };

        const CHILD: &str = "VORK_OUTPUT_KILLED_CHILD";
        const READY: &str = "claim-ready";
        if let Some(root) = std::env::var_os(CHILD) {
            let root = PathBuf::from(root);
            let _run = begin(&[root.join("still.png")], None, false)?;
            fs::File::create(root.join(READY))?;
            std::io::stdin().read(&mut [0])?;
            return Ok(());
        }

        let root = tempfile::tempdir()?;
        let mut child = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "output_run::tests::admission_keeps_claim_from_killed_process",
            ])
            .env(CHILD, root.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()?;
        // Keep stdin open so the child holds its claim until it is killed.
        let marker = root.path().join(READY);
        let deadline = Instant::now() + Duration::from_secs(30);
        let ready = (|| -> std::io::Result<bool> {
            loop {
                if marker.try_exists()? {
                    return Ok(true);
                }
                if child.try_wait()?.is_some() || Instant::now() >= deadline {
                    return Ok(false);
                }
                thread::sleep(Duration::from_millis(10));
            }
        })();
        let killed = child.kill();
        let status = child.wait()?;
        assert!(ready?, "child did not acquire an output claim ({status})");
        killed?;
        assert!(!status.success());
        fs::remove_file(marker)?;

        let mut entries = fs::read_dir(root.path())?;
        let abandoned = entries.next().expect("abandoned claim")?.path();
        assert!(abandoned.extension().is_some_and(|ext| ext == "claim"));
        let companion = entries.next().expect("legacy reservation")?.path();
        assert!(entries.next().is_none());
        let copied = root.path().join(".vork-output-copy.claim");
        fs::copy(&abandoned, &copied)?;

        // An unlocked claim is ignored and kept, as is a copy of it.
        let run = begin(&[root.path().join("still.png")], None, false)?;
        assert!(abandoned.exists());
        assert!(companion.exists());
        assert!(copied.exists());
        drop(run);
        assert_eq!(fs::read_dir(root.path())?.count(), 3);
        Ok(())
    }

    /// A run killed while it holds its claims leaves them; the next run takes them over
    /// instead of adding its own, so killed runs do not pile claims up. None is removed.
    #[test]
    fn killed_runs_reuse_abandoned_claims() -> Result<()> {
        use std::{io::Read, process::{Command, Stdio}, thread, time::{Duration, Instant}};
        const CHILD: &str = "VORK_OUTPUT_KILLED_REUSE_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            let root = PathBuf::from(root);
            let _run = begin(&[root.join("still.png")], None, false)?;
            fs::File::create(root.join("ready"))?;
            std::io::stdin().read(&mut [0])?;
            return Ok(());
        }
        let root = tempfile::tempdir()?;
        let claims = || -> Result<Vec<PathBuf>> {
            let mut claims: Vec<_> = fs::read_dir(root.path())?.map(|e| e.map(|e| e.path())).collect::<std::io::Result<_>>()?;
            claims.retain(|path| path.extension().is_some_and(|ext| ext == "claim"));
            claims.sort();
            Ok(claims)
        };
        for _ in 0..3 {
            let mut child = Command::new(std::env::current_exe()?)
                .args(["--exact", "output_run::tests::killed_runs_reuse_abandoned_claims"])
                .env(CHILD, root.path()).stdin(Stdio::piped()).stdout(Stdio::null()).spawn()?;
            let marker = root.path().join("ready");
            let deadline = Instant::now() + Duration::from_secs(30);
            while !marker.try_exists()? && child.try_wait()?.is_none() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }
            assert!(marker.try_exists()?, "child did not acquire an output claim");
            child.kill()?;
            child.wait()?;
            fs::remove_file(marker)?;
            assert_eq!(claims()?.len(), 2, "{:?}", claims()?);
        }
        let left = claims()?;
        drop(begin(&[root.path().join("still.png")], None, false)?);
        assert_eq!(claims()?, left);
        Ok(())
    }

    #[test]
    fn failed_wav_write_leaves_no_partial_file_or_claim() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("sound.wav");
        let run = begin(std::slice::from_ref(&path), None, false)?;
        run.write_wav(&path, &[[0.0, 0.0]])?;
        run.complete(&[(sidecar(&path, "meta.json", None), b"{}".to_vec())])?;
        drop(run);

        let run = begin(std::slice::from_ref(&path), None, false)?;
        assert!(run.write_wav(&path, &[[f32::NAN, 0.0]]).is_err());
        drop(run);
        // The earlier WAV and its manifest remain.
        assert!(path.is_file());
        assert_eq!(fs::read_dir(root.path())?.count(), 2);
        Ok(())
    }

    #[test]
    fn disjoint_sequences_share_a_folder_until_a_frame_pattern_overlaps() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = |name| root.path().join(name);
        let front = begin(&[path("front.%06d.exr")], None, false)?;
        let back = begin(&[path("back.%06d.exr")], None, false)?;
        let error = begin(&[path("front.%06d0.exr")], None, false)
            .err()
            .expect("overlapping EXR patterns");
        assert!(format!("{error:#}").contains("another vork process is writing"));
        let png = begin(&[root.path().to_owned()], None, false)?;
        drop((front, back, png));
        // Every claim is released and admission wrote nothing.
        assert_eq!(fs::read_dir(root.path())?.count(), 0);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn native_still_filenames_are_kept_when_color_is_deselected() -> Result<()> {
        use std::os::unix::ffi::OsStringExt;
        let root = std::env::temp_dir().join(format!("vork-output-native-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        let path = root.join(std::ffi::OsString::from_vec(b"still-\xff.png".to_vec()));
        fs::write(&path, "previous color")?;
        let run = begin(std::slice::from_ref(&path), None, false)?;
        assert_eq!(fs::read(&path)?, b"previous color", "a still is never withdrawn");
        drop(run);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn failed_invalidation_never_modifies_frames() -> Result<()> {
        let root =
            std::env::temp_dir().join(format!("vork-output-invalidate-{}", std::process::id()));
        fs::create_dir_all(root.join("meta.json"))?;
        fs::write(root.join("000000.png"), "previous")?;
        let error = begin(std::slice::from_ref(&root), None, false)
            .err()
            .expect("directory cannot be removed as a manifest");
        assert!(format!("{error:#}").contains("meta.json"));
        assert_eq!(fs::read(root.join("000000.png"))?, b"previous");
        assert_eq!(fs::read_dir(&root)?.count(), 2);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn failed_publication_invalidates_all_destinations() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-output-publish-{}", std::process::id()));
        let paths = [root.join("a"), root.join("b")];
        for path in &paths {
            fs::create_dir_all(path)?;
        }
        let run = begin(&paths, None, false)?;
        let metadata: Vec<_> = paths
            .iter()
            .map(|p| (sidecar(p, "meta.json", None), b"{}".to_vec()))
            .collect();
        // Fail the second rename after the first has succeeded.
        fs::create_dir(&metadata[1].0)?;
        assert!(run.complete(&metadata).is_err());
        assert!(metadata[0].0.exists(), "a published manifest is not withdrawn");
        assert!(metadata[1].0.is_dir());
        drop(run);
        // Each folder keeps its manifest name, and nothing else was written.
        assert_eq!(fs::read_dir(&paths[0])?.count(), 1);
        assert_eq!(fs::read_dir(&paths[1])?.count(), 1);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    /// One still's planes, published as the frame writer does.
    fn publish_planes(run: &OutputRun, still: &Path, planes: &[(&str, &[u8])]) -> Result<()> {
        run.sink(still).write_frames(planes.iter().map(|(suffix, bytes)| (png_frame_path(still, 0, suffix), bytes.to_vec())).collect())
    }

    const PLANES: [&str; 3] = [".png", ".depth.png", ".aov.mask.png"];

    fn still_outputs() -> Vec<Output> {
        vec![Output::Color, Output::Depth, Output::Aov("mask".into())]
    }

    /// Render the still `look.png` in `root` whose every file carries `generation`.
    fn render_generation(root: &Path, generation: &str) -> Result<()> {
        let still = root.join("look.png");
        let run = OutputRun::begin(std::slice::from_ref(&still), &still_outputs(), 0..=0, Selection::Clip, &Default::default())?;
        let bytes: Vec<_> = PLANES.iter().map(|suffix| format!("{generation} {suffix}").into_bytes()).collect();
        let planes: Vec<_> = PLANES.iter().zip(&bytes).map(|(suffix, bytes)| (*suffix, &bytes[..])).collect();
        publish_planes(&run, &still, &planes)?;
        run.write_sidecar(&sidecar(&still, "timings.json", None), format!(r#"{{"version":4,"run":"{generation}"}}"#).as_bytes())?;
        run.complete(&[(sidecar(&still, "meta.json", None), format!(r#"{{"version":3,"run":"{generation}"}}"#).into_bytes())])
    }

    fn native(bytes: &[u8]) -> OsString {
        #[cfg(unix)]
        { use std::os::unix::ffi::OsStrExt; OsStr::from_bytes(bytes).to_owned() }
        #[cfg(not(unix))]
        { std::str::from_utf8(bytes).expect("UTF-8 test name").into() }
    }

    /// The reader contract: whether every file the receipt lists under `files` holds
    /// the SHA-256 it records. None when there is no receipt or it lists no files.
    fn listed_files_match(receipt: &Path) -> Option<bool> {
        let record: serde_json::Value = serde_json::from_slice(&fs::read(receipt).ok()?).ok()?;
        let files = record.get("files")?.as_array().filter(|files| !files.is_empty())?;
        Some(files.iter().all(|file| {
            let path = parent(receipt).join(native(&stored_bytes(&file["name"]).expect("stored name")));
            payload_digest(&path).as_deref() == file["sha256"].as_str()
        }))
    }

    const CHILD_ROOT: &str = "VORK_OUTPUT_GENERATION_CHILD";

    /// Run `test` again in a child process with `CHILD_ROOT` set to `root` and
    /// `variable` (a publication step, `crash_point`) set to `step`.
    fn run_child(test: &str, root: &Path, variable: &str, step: &str) -> Result<std::process::ExitStatus> {
        Ok(std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", test, "--test-threads=1"])
            .env(CHILD_ROOT, root)
            .env(variable, step)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()?)
    }

    /// Where a still rerender over an earlier one passes: two occupied planes and the
    /// timing receipt are each journaled, moved aside and published; the named colour
    /// last; then the completion record is moved aside and published.
    const STILL_STEPS: [&str; 11] = ["journal:1", "displace:1", "publish:1", "displace:2", "publish:2", "publish:3",
        "journal:2", "displace:3", "publish:4", "displace:4", "publish:5"];

    /// Audit 364-1: a still rerender stopped at any step leaves no receipt that
    /// matches new bytes unless it is the new run's own. A receipt that stayed is told
    /// apart by its digests; nothing is withdrawn.
    #[test]
    fn stopped_still_rerender_leaves_no_receipt_that_matches_new_bytes() -> Result<()> {
        const TEST: &str = "output_run::tests::stopped_still_rerender_leaves_no_receipt_that_matches_new_bytes";
        if let Some(root) = std::env::var_os(CHILD_ROOT) {
            return render_generation(Path::new(&root), "new");
        }
        let mut states = Vec::new();
        for step in STILL_STEPS {
            let root = tempfile::tempdir()?;
            let still = root.path().join("look.png");
            render_generation(root.path(), "old")?;
            let receipt = sidecar(&still, "meta.json", None);
            let files: Vec<_> = PLANES.iter().map(|suffix| png_frame_path(&still, 0, suffix))
                .chain([sidecar(&still, "timings.json", None)]).collect();
            let old: Vec<_> = files.iter().map(fs::read).collect::<std::io::Result<_>>()?;
            let old_receipt = fs::read(&receipt)?;
            let completed = listed_files_match(&receipt);
            let status = run_child(TEST, root.path(), "VORK_OUTPUT_EXIT_AT", step)?;
            let changed = files.iter().zip(&old).any(|(file, old)| fs::read(file).ok().as_ref() != Some(old));
            let now = fs::read(&receipt).ok();
            let state = match &now {
                None => "none",
                Some(bytes) if *bytes == old_receipt => "old",
                Some(_) => "new",
            };
            states.push((step, completed, status.code(), changed, state, listed_files_match(&receipt)));
        }
        let table = states.iter().map(|(step, completed, code, changed, state, matches)| {
            format!("{step}: completed {completed:?}; exit {code:?}; files changed {changed}; receipt {state}; matches {matches:?}")
        }).collect::<Vec<_>>().join("\n");
        for (step, completed, code, changed, state, matches) in states {
            assert_eq!(completed, Some(true), "a completed render's receipt lists its files\n{table}");
            assert_eq!(code, Some(STOPPED), "{step}: the child stops at its step\n{table}");
            match state {
                "old" => assert_eq!(matches, Some(!changed), "{step}\n{table}"),
                "none" => assert_eq!(step, "displace:4", "only the receipt's own replacement leaves none\n{table}"),
                _ => {
                    assert_eq!(step, "publish:5", "the completion record is published last\n{table}");
                    assert_eq!(matches, Some(true), "{table}");
                }
            }
        }
        Ok(())
    }

    /// Audit 364-2: a rerender stopped at any step never makes the next run refuse
    /// what it published.
    #[test]
    fn stopped_write_never_blocks_the_retry() -> Result<()> {
        const TEST: &str = "output_run::tests::stopped_write_never_blocks_the_retry";
        if let Some(root) = std::env::var_os(CHILD_ROOT) {
            return render_generation(Path::new(&root), "new");
        }
        for step in STILL_STEPS {
            let root = tempfile::tempdir()?;
            render_generation(root.path(), "old")?;
            let status = run_child(TEST, root.path(), "VORK_OUTPUT_EXIT_AT", step)?;
            assert_eq!(status.code(), Some(STOPPED), "{step}");
            render_generation(root.path(), "retry").with_context(|| format!("retry after {step}"))?;
            let still = root.path().join("look.png");
            for suffix in PLANES {
                assert_eq!(fs::read(png_frame_path(&still, 0, suffix))?, format!("retry {suffix}").into_bytes(), "{step}");
            }
            assert_eq!(listed_files_match(&sidecar(&still, "meta.json", None)), Some(true), "{step}");
        }
        Ok(())
    }

    /// Audit 366-1: a file put at a planned name after admission is never replaced;
    /// the sibling set stops and the file the user named stays as it was.
    #[test]
    fn a_file_swapped_in_during_the_render_is_kept() -> Result<()> {
        let root = tempfile::tempdir()?;
        let still = root.path().join("look.png");
        render_generation(root.path(), "old")?;
        let run = OutputRun::begin(std::slice::from_ref(&still), &still_outputs(), 0..=0, Selection::Clip, &Default::default())?;
        let depth = png_frame_path(&still, 0, ".depth.png");
        fs::write(&depth, b"user depth")?;
        let error = publish_planes(&run, &still, &[(".png", b"new colour"), (".depth.png", b"new depth"), (".aov.mask.png", b"new mask")])
            .err().expect("a swapped-in depth refuses");
        assert!(format!("{error:#}").contains("look.depth.png"), "{error:#}");
        drop(run);
        assert_eq!(fs::read(&depth)?, b"user depth");
        assert_eq!(fs::read(&still)?, b"old .png");
        assert!(run_directories(root.path()).is_empty(), "nothing is left aside");
        // The earlier receipt stays, and no longer matches the depth it lists.
        let receipt = sidecar(&still, "meta.json", None);
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&fs::read(&receipt)?)?["run"], "old");
        assert_eq!(listed_files_match(&receipt), Some(false));
        Ok(())
    }

    /// Audit 366-1: a file that takes a name in the moment between vork moving its own
    /// earlier file aside and publishing the new one is kept, and the run fails.
    #[test]
    fn a_file_that_takes_the_name_while_vork_replaces_its_own_is_kept() -> Result<()> {
        const TEST: &str = "output_run::tests::a_file_that_takes_the_name_while_vork_replaces_its_own_is_kept";
        if let Some(root) = std::env::var_os(CHILD_ROOT) {
            return render_generation(Path::new(&root), "new");
        }
        let root = tempfile::tempdir()?;
        render_generation(root.path(), "old")?;
        let status = run_child(TEST, root.path(), "VORK_OUTPUT_SWAP_AT", "displace:1=intruder")?;
        assert!(!status.success());
        let still = root.path().join("look.png");
        assert_eq!(fs::read(png_frame_path(&still, 0, ".depth.png"))?, b"intruder");
        assert_eq!(fs::read(&still)?, b"old .png");
        assert_eq!(listed_files_match(&sidecar(&still, "meta.json", None)), Some(false));
        Ok(())
    }

    /// Audit 366-1: a file another program puts, during the render, at a name vork
    /// admitted as its own is kept, and the run fails naming it.
    #[test]
    fn swapped_in_over_vorks_own_file_is_kept() -> Result<()> {
        let root = tempfile::tempdir()?;
        let still = root.path().join("look.png");
        render_generation(root.path(), "old")?;
        let timings = sidecar(&still, "timings.json", None);
        let run = OutputRun::begin(std::slice::from_ref(&still), &still_outputs(), 0..=0, Selection::Clip, &Default::default())?;
        let swapped = root.path().join("notes");
        fs::write(&swapped, b"user notes")?;
        fs::rename(&swapped, &timings)?;
        let error = run.write_sidecar(&timings, br#"{"version":4,"run":"new"}"#).err().expect("a swapped-in file refuses");
        assert!(format!("{error:#}").contains("look.png.timings.json"), "{error:#}");
        drop(run);
        assert_eq!(fs::read(&timings)?, b"user notes");
        assert!(run_directories(root.path()).is_empty(), "nothing is left aside");
        Ok(())
    }

    /// Overwrite `path` in place with `bytes` (its length), keeping its file and its
    /// modification time, as an editor that preserves timestamps would.
    fn edit_in_place(path: &Path, bytes: &[u8]) -> Result<()> {
        let before = fs::metadata(path)?;
        assert_eq!(before.len(), bytes.len() as u64, "an equal-length edit");
        let mut file = fs::OpenOptions::new().write(true).open(path)?;
        file.write_all(bytes)?;
        file.set_modified(before.modified()?)?;
        drop(file);
        let after = fs::metadata(path)?;
        assert_eq!((after.len(), after.modified()?), (before.len(), before.modified()?));
        Ok(())
    }

    /// Audit 391-3: an in-place, equal-length edit of a file admission found to be
    /// vork's, with its inode, size and modification time kept, is not vork's when the
    /// run replaces it: the edit is kept and the run fails naming it. A sidecar here; a
    /// sequence frame in the next test.
    #[test]
    fn edited_sidecar_with_its_metadata_kept_is_not_replaced() -> Result<()> {
        let root = tempfile::tempdir()?;
        let still = root.path().join("look.png");
        render_generation(root.path(), "old")?;
        let timings = sidecar(&still, "timings.json", None);
        let run = OutputRun::begin(std::slice::from_ref(&still), &still_outputs(), 0..=0, Selection::Clip, &Default::default())?;
        let id = file_id(&timings);
        edit_in_place(&timings, br#"{"version":4,"run":"usr"}"#)?;
        assert_eq!(file_id(&timings), id);
        let error = run.write_sidecar(&timings, br#"{"version":4,"run":"new"}"#).err().expect("an edited sidecar refuses");
        assert!(format!("{error:#}").contains("look.png.timings.json"), "{error:#}");
        drop(run);
        assert_eq!(fs::read(&timings)?, br#"{"version":4,"run":"usr"}"#);
        assert!(run_directories(root.path()).is_empty(), "nothing is left aside");
        Ok(())
    }

    /// A file moved aside that cannot be read to check it is put back at its name, and
    /// the read error says so; if another file took the name meanwhile, the error names
    /// where it is kept. Its bytes are never removed.
    #[test]
    fn unreadable_file_moved_aside_goes_back_or_is_named() -> Result<()> {
        for taken in [None, Some(b"intruder".to_vec())] {
            let root = tempfile::tempdir()?;
            let still = root.path().join("look.png");
            render_generation(root.path(), "old")?;
            let timings = sidecar(&still, "timings.json", None);
            let old = fs::read(&timings)?;
            let run = OutputRun::begin(std::slice::from_ref(&still), &still_outputs(), 0..=0, Selection::Clip, &Default::default())?;
            VERIFY_FAULT.with(|fault| *fault.borrow_mut() = Some(taken.clone()));
            let error = format!("{:#}", run.write_sidecar(&timings, br#"{"version":4,"run":"new"}"#).err().expect("an unreadable file refuses"));
            assert!(error.contains("injected read error") && error.contains("look.png.timings.json"), "{error}");
            drop(run);
            match taken {
                None => {
                    assert!(error.contains("kept as it was"), "{error}");
                    assert_eq!(fs::read(&timings)?, old);
                    assert!(run_directories(root.path()).is_empty(), "nothing is left aside");
                }
                Some(intruder) => {
                    assert_eq!(fs::read(&timings)?, intruder);
                    let aside = error.rsplit("kept at ").next().and_then(|rest| rest.split(':').next()).expect("names where it is kept");
                    assert_eq!(fs::read(aside.trim())?, old, "{error}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn edited_frame_with_its_metadata_kept_is_not_replaced() -> Result<()> {
        let root = tempfile::tempdir()?;
        let frames = root.path().join("frames/");
        render_sequence(root.path(), 0..=2, Selection::Clip, "old")?;
        let run = OutputRun::begin(std::slice::from_ref(&frames), &[Output::Color], 0..=2, Selection::Clip, &Default::default())?;
        let frame = png_frame_path(&frames, 1, ".png");
        edit_in_place(&frame, b"usr 1")?;
        write_frame(&run, &frames, &png_frame_path(&frames, 0, ".png"), b"new 0")?;
        let error = write_frame(&run, &frames, &frame, b"new 1").err().expect("an edited frame refuses");
        assert!(format!("{error:#}").contains("000001.png"), "{error:#}");
        drop(run);
        assert_eq!(fs::read(&frame)?, b"usr 1");
        Ok(())
    }

    /// A refusal names every file that is not vork's.
    #[test]
    fn admission_names_every_foreign_file() -> Result<()> {
        let root = tempfile::tempdir()?;
        let still = root.path().join("look.png");
        for suffix in [".depth.png", ".aov.mask.png"] { fs::write(png_frame_path(&still, 0, suffix), b"user")?; }
        let error = OutputRun::begin(std::slice::from_ref(&still), &still_outputs(), 0..=0, Selection::Clip, &Default::default()).err().expect("foreign siblings");
        let error = format!("{error:#}");
        assert!(error.contains("look.depth.png") && error.contains("look.aov.mask.png"), "{error}");
        Ok(())
    }

    /// Render frames 0 to 2 of `root/frames/` (`frames`: which of them) with `generation`.
    fn render_sequence(root: &Path, frames: RangeInclusive<u32>, selection: Selection, generation: &str) -> Result<()> {
        let path = root.join("frames/");
        fs::create_dir_all(&path)?;
        let run = OutputRun::begin(std::slice::from_ref(&path), &[Output::Color], frames.clone(), selection, &Default::default())?;
        for frame in frames.clone() {
            write_frame(&run, &path, &png_frame_path(&path, frame as usize, ".png"), format!("{generation} {frame}").as_bytes())?;
        }
        let chunk = (selection == Selection::Chunk).then_some(&frames);
        run.complete(&[(sidecar(&path, "meta.json", chunk), format!(r#"{{"version":3,"run":"{generation}"}}"#).into_bytes())])
    }

    #[test]
    fn status_requires_one_receipt_for_all_channels_of_a_frame() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dir = root.path().join("frames/");
        fs::create_dir(&dir)?;
        let channels = ["000024.png", "000024.depth.png"];
        for (generation, chunk) in [("old", None), ("new", Some(24..=24))] {
            let files: Vec<_> = channels.iter().map(|name| serde_json::json!({
                "name": name, "sha256": sha256(format!("{generation} {name}").as_bytes())
            })).collect();
            fs::write(sidecar(&dir, "meta.json", chunk.as_ref()), serde_json::to_vec(&serde_json::json!({
                "schema": RECEIPT_SCHEMA, "output": ["."], "files": files
            }))?)?;
        }
        for name in channels { fs::write(dir.join(name), format!("old {name}"))?; }
        assert!(incomplete_frames(&dir, 24..=24)?.next().is_none());
        fs::write(dir.join(channels[0]), format!("new {}", channels[0]))?;
        assert_eq!(incomplete_frames(&dir, 24..=24)?.collect::<Vec<_>>(), [24]);
        fs::write(dir.join(channels[1]), format!("new {}", channels[1]))?;
        assert!(incomplete_frames(&dir, 24..=24)?.next().is_none());
        Ok(())
    }

    #[test]
    fn staged_replacement_identity_includes_input_contents_and_command() -> Result<()> {
        let root = tempfile::tempdir()?;
        let scene = root.path().join("scene.json");
        let receipt = root.path().join("frames/meta.json");
        let identify = |command: &str| {
            let mut inputs = Inputs::of([(scene.clone(), ResourceRead::File)])?;
            inputs.request = Some(resume::Request::new(command.to_owned()));
            resume::key(&inputs, &receipt)
        };
        fs::write(&scene, b"old")?;
        let key = identify("previs")?;
        assert_ne!(key, identify("final")?);
        fs::write(&scene, b"new")?;
        assert_ne!(key, identify("previs")?);
        Ok(())
    }

    #[test]
    fn interrupted_partial_publication_keeps_survivors_and_can_finish() -> Result<()> {
        const TEST: &str = "output_run::tests::interrupted_partial_publication_keeps_survivors_and_can_finish";
        fn draw(dir: &Path, range: RangeInclusive<u32>, selection: Selection, generation: &str, inputs: &Inputs) -> Result<()> {
            let path = dir.to_owned();
            let run = OutputRun::begin(&[path], &[Output::Color, Output::Depth, Output::Camera], range.clone(), selection, inputs)?;
            for i in range.clone() {
                for suffix in [".png", ".depth.png"] {
                    write_frame(&run, dir, &png_frame_path(dir, i as usize, suffix),
                        format!("{generation} {i} {suffix}").as_bytes())?;
                }
            }
            let chunk = (selection == Selection::Chunk).then_some(&range);
            run.complete(&[
                (sidecar(dir, "camera.json", chunk), serde_json::to_vec(&generation)?),
                (sidecar(dir, "timings.json", chunk), serde_json::to_vec(&range)?),
                (sidecar(dir, "meta.json", chunk), br#"{"version":3}"#.to_vec()),
            ])
        }
        fn render(root: &Path, range: RangeInclusive<u32>, selection: Selection, generation: &str) -> Result<Vec<u32>> {
            let dir = root.join("frames/");
            fs::create_dir_all(&dir)?;
            let mut inputs = Inputs { request: Some(resume::Request::new(format!("{generation}-{range:?}"))), ..Default::default() };
            let repair = resume::restore(std::slice::from_ref(&dir), range.clone(), selection,
                &[Output::Color, Output::Depth, Output::Camera], &inputs)?;
            if let Some(repair) = repair {
                inputs.lease = Some(repair.lease.clone());
                inputs.request = None;
                let drawn = repair.missing.clone();
                for span in drawn.chunk_by(|a, b| a.checked_add(1) == Some(*b)) {
                    let selection = if repair.whole_selection(span) { selection } else { Selection::Chunk };
                    draw(&dir, span[0]..=*span.last().unwrap(), selection, generation, &inputs)?;
                }
                repair.finish()?;
                return Ok(drawn);
            }
            draw(&dir, range.clone(), selection, generation, &inputs)?;
            Ok(range.collect())
        }
        if let Some(root) = std::env::var_os(CHILD_ROOT) {
            render(Path::new(&root), 1..=2, Selection::Chunk, "new")?;
            return Ok(());
        }
        for (layout, fragments, retirements, displacements) in
            [("whole", 2, 1, 4), ("adjacent", 2, 2, 4), ("same selection", 0, 1, 6)]
        {
            for (phase, count) in [("fragment", fragments), ("retire", retirements), ("retired", 1),
                ("displace", displacements), ("publish", 7)] {
                for n in 1..=count {
                    let root = tempfile::tempdir()?;
                    let frames = root.path().join("frames/");
                    if layout == "adjacent" {
                        render(root.path(), 0..=1, Selection::Chunk, "old")?;
                        render(root.path(), 2..=3, Selection::Chunk, "old")?;
                    } else {
                        render(root.path(), 0..=3, Selection::Clip, "old")?;
                        if layout == "same selection" {
                            render(root.path(), 1..=2, Selection::Chunk, "old")?;
                        }
                    }
                    let step = format!("{phase}:{n}");
                    assert_eq!(run_child(TEST, root.path(), "VORK_OUTPUT_EXIT_AT", &step)?.code(), Some(STOPPED), "{step}");
                    let missing: Vec<_> = incomplete_frames(&frames, 0..=3)?.collect();
                    if layout == "adjacent" && (step == "retire:1" || step == "fragment:2") {
                        assert!(missing == [1] || missing == [2], "{step} {missing:?}");
                    } else {
                        let expected = if phase == "fragment" || step == "publish:7" { vec![] } else { vec![1, 2] };
                        assert_eq!(missing, expected, "{step}");
                    }
                    let intact = matches!(phase, "fragment" | "retire");
                    let expected_draws = if intact { &[][..] } else { &missing };
                    assert_eq!(render(root.path(), 1..=2, Selection::Chunk, "new")?, expected_draws, "{layout} {step}");
                    if intact {
                        assert_eq!(listed_files_match(&sidecar(&frames, "meta.json", Some(&(1..=2)))),
                            Some(true), "{layout} {step}: replacement receipt");
                    }
                    assert!(incomplete_frames(&frames, 0..=3)?.next().is_none(), "{step}");
                    let names = fs::read_dir(&frames)?.map(|e| e.map(|entry| entry.file_name()))
                        .collect::<std::io::Result<Vec<_>>>()?;
                    for receipt in receipt_names(&frames, &names).into_iter().filter(|path| path.exists()) {
                        assert_eq!(listed_files_match(&receipt), Some(true), "{layout} {step}: {}", receipt.display());
                    }
                    for i in 0..=3 {
                        let generation = if (1..=2).contains(&i) { "new" } else { "old" };
                        for suffix in [".depth.png", ".png"] {
                            assert_eq!(fs::read_to_string(png_frame_path(&frames, i, suffix))?,
                                format!("{generation} {i} {suffix}"), "{step}");
                        }
                    }
                }
            }
        }
        // A different command can complete the same range before the old
        // command returns. Its success must invalidate the old recovery marker.
        let root = tempfile::tempdir()?;
        render(root.path(), 0..=3, Selection::Clip, "old")?;
        assert_eq!(run_child(TEST, root.path(), "VORK_OUTPUT_EXIT_AT", "publish:1")?.code(), Some(STOPPED));
        assert_eq!(render(root.path(), 1..=2, Selection::Chunk, "different")?, [1, 2]);
        assert_eq!(render(root.path(), 1..=2, Selection::Chunk, "new")?, [1, 2]);
        Ok(())
    }

    /// The warnings `work` records, by code, with their messages.
    fn warned(work: impl FnOnce() -> Result<()>) -> Result<Vec<(String, String)>> {
        let collector = crate::warnings::Collector::default();
        {
            let _scope = collector.enter();
            work()?;
        }
        Ok(collector.snapshot().into_iter().map(|warning| (warning.code.to_owned(), warning.dropped)).collect())
    }

    /// The names a completion record lists under `files`.
    fn files_of(receipt: &Path) -> Result<Vec<String>> {
        let record: serde_json::Value = serde_json::from_slice(&fs::read(receipt)?)?;
        Ok(record["files"].as_array().into_iter().flatten().map(|file| file["name"].as_str().unwrap_or("").to_owned()).collect())
    }

    /// b-export stale-frames: a shorter clip rendered over a longer one leaves the old
    /// tail in place and changes nothing else; its record lists exactly the frames it
    /// wrote, and the render warns, naming the tail and how to clear it.
    #[test]
    fn a_shorter_rerender_names_the_frames_it_leaves() -> Result<()> {
        let root = tempfile::tempdir()?;
        let frames = root.path().join("frames/");
        render_sequence(root.path(), 0..=5, Selection::Clip, "long")?;
        let warnings = warned(|| render_sequence(root.path(), 0..=2, Selection::Clip, "short"))?;
        let left: Vec<_> = warnings.iter().filter(|(code, _)| code == "output_leftovers").collect();
        assert_eq!(left.len(), 1, "{warnings:?}");
        assert!(left[0].1.contains("000003.png") && left[0].1.contains("000005.png") && left[0].1.contains("Delete them"), "{}", left[0].1);
        for frame in 3..=5 {
            assert_eq!(fs::read(png_frame_path(&frames, frame, ".png"))?, format!("long {frame}").into_bytes());
        }
        let whole = sidecar(&frames, "meta.json", None);
        let mut listed = files_of(&whole)?;
        listed.retain(|name| name.ends_with(".png"));
        assert_eq!(listed, ["000000.png", "000001.png", "000002.png"]);
        assert_eq!(listed_files_match(&whole), Some(true));
        // The tail stays vork's: the long clip renders again with no refusal and no warning.
        let again = warned(|| render_sequence(root.path(), 0..=5, Selection::Clip, "long2"))?;
        assert!(again.iter().all(|(code, _)| code != "output_leftovers"), "{again:?}");
        // A still that drops a channel names the sibling it leaves.
        let still = root.path().join("look.png");
        render_generation(root.path(), "both")?;
        let warnings = warned(|| {
            let run = OutputRun::begin(std::slice::from_ref(&still), &[Output::Color], 0..=0, Selection::Clip, &Default::default())?;
            publish_planes(&run, &still, &[(".png", b"colour")])?;
            run.complete(&[(sidecar(&still, "meta.json", None), br#"{"version":3}"#.to_vec())])
        })?;
        assert!(warnings.iter().any(|(code, message)| code == "output_leftovers" && message.contains("look.depth.png")), "{warnings:?}");
        Ok(())
    }

    #[test]
    fn interrupted_staging_preserves_the_entire_previous_generation() -> Result<()> {
        let root = tempfile::tempdir()?;
        let frames = root.path().join("frames/");
        render_sequence(root.path(), 0..=4, Selection::Clip, "old")?;
        let whole = frames.join("meta.json");
        let original = fs::read(&whole)?;
        let run = OutputRun::begin(std::slice::from_ref(&frames), &[Output::Color], 1..=3, Selection::Chunk, &Default::default())?;
        write_frame(&run, &frames, &frames.join("000001.png"), b"replacement")?;
        drop(run);
        assert_eq!(fs::read(&whole)?, original);
        assert_eq!(listed_files_match(&whole), Some(true));
        assert!(run_directories(&frames).is_empty());
        Ok(())
    }

    #[test]
    fn overlapping_channels_cannot_both_claim_one_frame() -> Result<()> {
        let root = tempfile::tempdir()?;
        let frames = root.path().join("frames");
        fs::create_dir(&frames)?;
        let paths = std::slice::from_ref(&frames);
        let _color = OutputRun::begin(paths, &[Output::Color], 1..=3, Selection::Chunk, &Default::default())?;
        assert!(OutputRun::begin(paths, &[Output::Depth], 2..=4, Selection::Chunk, &Default::default()).is_err());
        let _adjacent = OutputRun::begin(paths, &[Output::Depth], 4..=6, Selection::Chunk, &Default::default())?;
        Ok(())
    }

    #[test]
    fn partial_replacement_preserves_zero_coverage_exposure() -> Result<()> {
        let root = tempfile::tempdir()?;
        let frames = root.path().join("frames/");
        fs::create_dir(&frames)?;
        let run = OutputRun::begin(std::slice::from_ref(&frames), &[Output::Color], 0..=3, Selection::Clip, &Default::default())?;
        let empty = crate::Exposure { coverage: 0., clipped: Some(f64::NAN), near_black: f64::NAN, mean: f64::NAN };
        let covered = crate::Exposure { coverage: 1., clipped: Some(0.25), near_black: 0.5, mean: 0.75 };
        let rows = [(0, empty), (1, covered), (2, covered), (3, empty)];
        for &(i, _) in &rows {
            write_frame(&run, &frames, &png_frame_path(&frames, i, ".png"), b"original")?;
        }
        let metadata = serde_json::json!({
            "frames": rows.map(|(i, e)| serde_json::json!({"index": i, "exposure": e.json()})),
            "exposure": crate::shot::exposure_summary(&rows),
        });
        run.complete(&[(sidecar(&frames, "meta.json", None), serde_json::to_vec(&metadata)?)])?;
        drop(run);

        render_sequence(root.path(), 2..=2, Selection::Chunk, "replacement")?;
        for (range, survivors) in [(0..=1, &rows[..2]), (3..=3, &rows[3..])] {
            let receipt = sidecar(&frames, "meta.json", Some(&range));
            let record: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
            assert_eq!(record["exposure"], crate::shot::exposure_summary(survivors).unwrap());
            assert_eq!(listed_files_match(&receipt), Some(true));
        }
        Ok(())
    }

    #[test]
    fn partial_replacements_partition_overlapping_and_adjacent_ranges() -> Result<()> {
        let root = tempfile::tempdir()?;
        let frames = root.path().join("frames/");
        render_sequence(root.path(), 0..=7, Selection::Clip, "final")?;
        #[cfg(unix)]
        let receipt_mode = {
            use std::os::unix::fs::PermissionsExt;
            fs::metadata(frames.join("meta.json"))?.permissions().mode() & 0o777
        };
        for (range, generation) in [(2..=4, "middle"), (5..=6, "adjacent"), (1..=5, "overlap")] {
            render_sequence(root.path(), range, Selection::Chunk, generation)?;
        }
        let names = fs::read_dir(&frames)?.map(|e| e.map(|e| e.file_name())).collect::<std::io::Result<Vec<_>>>()?;
        let actual: Vec<_> = receipt_names(&frames, &names).into_iter().filter(|p| p.exists()).collect();
        assert_eq!(actual.len(), 4);
        for (range, generation) in [(0..=0,"final"), (1..=5,"overlap"), (6..=6,"adjacent"), (7..=7,"final")] {
            let receipt = sidecar(&frames, "meta.json", Some(&range));
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = fs::metadata(&receipt)?.permissions().mode() & 0o777;
                assert_eq!(mode, receipt_mode, "{} has mode {mode:o}, expected {receipt_mode:o}", receipt.display());
            }
            let record: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
            assert_eq!(record["run"], generation);
            assert_eq!(listed_files_match(&receipt), Some(true));
            assert_eq!(record["files"].as_array().unwrap().len(), range.count());
        }
        Ok(())
    }

    #[test]
    fn retiring_a_still_receipt_after_removing_its_frame_allows_another_frame() -> Result<()> {
        let root = tempfile::tempdir()?;
        let exr = root.path().join("edge.%06d.exr");
        let receipt = sidecar(&exr, "meta.json", None);
        let render = |frame: u32, payload: &[u8]| -> Result<()> {
            let run = OutputRun::begin(
                std::slice::from_ref(&exr),
                &[Output::Color],
                frame..=frame,
                Selection::Still,
                &Default::default(),
            )?;
            let out = exr_frame_path(&exr, frame as usize);
            run.sink(&exr).write_frames(vec![(out, payload.to_vec())])?;
            let meta = serde_json::json!({"version": 3, "frames": [{"index": frame}]});
            run.complete(&[(receipt.clone(), serde_json::to_vec(&meta)?)])
        };
        render(6, b"frame 6")?;
        fs::remove_file(exr_frame_path(&exr, 6))?;
        render(7, b"frame 7")?;
        assert!(!sidecar(&exr, "meta.json", Some(&(6..=6))).exists());
        assert_eq!(fs::read(exr_frame_path(&exr, 7))?, b"frame 7");
        assert_eq!(listed_files_match(&receipt), Some(true));
        let record: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
        assert_eq!(record["frames"], serde_json::json!([{"index": 7}]));
        Ok(())
    }

    #[test]
    fn partial_replacement_splits_only_intact_surviving_frames() -> Result<()> {
        let root = tempfile::tempdir()?;
        let frames = root.path().join("frames/");
        fs::create_dir(&frames)?;
        let channels = [Output::Color, Output::Depth];
        let render = |range: RangeInclusive<u32>, selection: Selection, generation: &str| -> Result<()> {
            let run = OutputRun::begin(std::slice::from_ref(&frames), &channels, range.clone(), selection, &Default::default())?;
            for i in range.clone() {
                for suffix in [".png", ".depth.png"] {
                    write_frame(&run, &frames, &png_frame_path(&frames, i as usize, suffix),
                        format!("{generation} {i} {suffix}").as_bytes())?;
                }
            }
            let rows: Vec<_> = range.clone().map(|i| serde_json::json!({"index": i})).collect();
            let chunk = (selection == Selection::Chunk).then_some(&range);
            let meta = serde_json::json!({"version": 3, "run": generation, "frames": rows});
            run.complete(&[(sidecar(&frames, "meta.json", chunk), serde_json::to_vec(&meta)?)])
        };
        render(0..=5, Selection::Clip, "old")?;
        fs::remove_file(png_frame_path(&frames, 1, ".png"))?;
        fs::write(png_frame_path(&frames, 4, ".png"), b"user edit")?;

        render(2..=2, Selection::Chunk, "new")?;
        assert!(!frames.join("meta.json").exists());
        let names = fs::read_dir(&frames)?.map(|e| e.map(|e| e.file_name())).collect::<std::io::Result<Vec<_>>>()?;
        let mut actual: Vec<_> = receipt_names(&frames, &names).into_iter().filter(|p| p.exists()).collect();
        actual.sort();
        let mut expected: Vec<_> = [0..=0, 2..=2, 3..=3, 5..=5].into_iter()
            .map(|r| sidecar(&frames, "meta.json", Some(&r))).collect();
        expected.sort();
        assert_eq!(actual, expected);
        for (range, generation) in [(0..=0, "old"), (2..=2, "new"), (3..=3, "old"), (5..=5, "old")] {
            let receipt = sidecar(&frames, "meta.json", Some(&range));
            let record: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
            assert_eq!(record["run"], generation);
            assert_eq!(listed_files_match(&receipt), Some(true));
        }
        assert_eq!(incomplete_frames(&frames, 0..=5)?.collect::<Vec<_>>(), [1, 4]);
        // Externally edited frame 4 remains protected; untouched depth sibling of deleted frame 1 remains ours.
        assert!(render(4..=4, Selection::Chunk, "blocked").is_err());
        assert_eq!(fs::read(png_frame_path(&frames, 4, ".png"))?, b"user edit");
        render(1..=1, Selection::Chunk, "repaired")?;
        assert_eq!(incomplete_frames(&frames, 0..=5)?.collect::<Vec<_>>(), [4]);
        Ok(())
    }

    #[test]
    fn take_inputs_protect_archives_and_manifest_members_by_identity() -> Result<()> {
        let root = tempfile::tempdir()?;
        let archive = root.path().join("spray.vtake");
        let directory = root.path().join("water");
        fs::create_dir(&directory)?;
        fs::write(&archive, b"archive")?;
        let manifest = directory.join("index.json");
        fs::write(&manifest, br#"{"version":1,"generation":"g","outputs":{"water":[{"time":[0,1],"topology":"Points","arrays":[],"file":12}]}}"#)?;
        let sample = directory.join("00000012");
        fs::write(&sample, b"sample")?;
        let inputs = Inputs::of([(archive.clone(), ResourceRead::Take), (directory.clone(), ResourceRead::Take)])?;
        for path in [archive, manifest, sample] {
            let alias = root.path().join("out");
            fs::hard_link(&path, &alias)?;
            assert!(inputs.refuse([&alias]).is_err(), "{}", path.display());
            fs::remove_file(alias)?;
        }
        Ok(())
    }

    /// b-export out-overwrites-input: no output name may be a file the scene reads, by
    /// identity: the named still, a frame a vork record vouches for, a link to the
    /// input, another spelling of its path. Refused before anything is written.
    #[test]
    fn outputs_never_replace_scene_inputs() -> Result<()> {
        let root = tempfile::tempdir()?;
        fs::create_dir_all(root.path().join("tex"))?;
        let texture = root.path().join("tex/brick.png");
        fs::write(&texture, b"brick")?;
        let inputs = Inputs::of([root.path().join("scene.json"), texture.clone()].map(|path| (path, ResourceRead::File)))?;
        let mut outs = vec![texture.clone(), root.path().join("tex/../tex/brick.png")];
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&texture, root.path().join("alias.png"))?;
            outs.push(root.path().join("alias.png"));
        }
        for out in outs {
            let error = OutputRun::begin(std::slice::from_ref(&out), &[Output::Color], 0..=0, Selection::Clip, &inputs).err().expect("refused");
            let error = format!("{error:#}");
            assert!(error.contains("output conflict") && error.contains("that the scene reads"), "{error}");
            assert_eq!(fs::read(&texture)?, b"brick");
            assert!(run_directories(root.path()).is_empty() && run_directories(&root.path().join("tex")).is_empty());
        }
        // A frame of an earlier render the scene now reads as footage, through its
        // sequence pattern: vork's record vouches for it, and it is still refused.
        let frames = root.path().join("frames/");
        render_sequence(root.path(), 0..=2, Selection::Clip, "plate")?;
        let inputs = Inputs::of([(frames.join("%06d.png"), ResourceRead::Footage)])?;
        let error = OutputRun::begin(std::slice::from_ref(&frames), &[Output::Color], 0..=2, Selection::Clip, &inputs).err().expect("refused");
        assert!(format!("{error:#}").contains("000001.png"), "{error:#}");
        assert_eq!(fs::read(png_frame_path(&frames, 1, ".png"))?, b"plate 1");
        // Unrelated inputs refuse nothing.
        let unrelated = Inputs::of([(texture.clone(), ResourceRead::File)])?;
        render_sequence(root.path(), 0..=2, Selection::Clip, "again")?;
        drop(OutputRun::begin(std::slice::from_ref(&frames), &[Output::Color], 0..=2, Selection::Clip, &unrelated)?);
        Ok(())
    }

    /// Audit 391-2: a literal file whose name has a frame field is an input by that
    /// name, whatever slot names it; only a footage slot also adds the frames its
    /// pattern names. A footage pattern whose frames cannot be listed is an error,
    /// not an empty set.
    #[test]
    fn inputs_named_like_sequences_are_literal_files() -> Result<()> {
        let root = tempfile::tempdir()?;
        for name in ["model%d.glb", "points%04d.bin", "plate%d.png"] { fs::write(root.path().join(name), name)?; }
        fs::write(root.path().join("plate7.png"), b"frame")?;
        fs::write(root.path().join("model7.glb"), b"another model")?;
        let inputs = Inputs::of([
            (root.path().join("model%d.glb"), ResourceRead::File),
            (root.path().join("points%04d.bin"), ResourceRead::File),
            (root.path().join("plate%d.png"), ResourceRead::Footage),
        ])?;
        for held in ["model%d.glb", "points%04d.bin", "plate%d.png", "plate7.png"] {
            assert!(inputs.holds(&root.path().join(held)).is_some(), "{held}");
        }
        assert!(inputs.holds(&root.path().join("model7.glb")).is_none(), "a model slot is not a sequence");
        let still = root.path().join("model%d.glb");
        let error = OutputRun::begin(std::slice::from_ref(&root.path().join("plate7.png")), &[Output::Color], 0..=0, Selection::Clip, &inputs).err().expect("refused");
        assert!(format!("{error:#}").contains("that the scene reads"), "{error:#}");
        assert_eq!(fs::read(&still)?, b"model%d.glb");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let locked = root.path().join("locked");
            fs::create_dir(&locked)?;
            fs::set_permissions(&locked, fs::Permissions::from_mode(0o300))?;
            let listed = Inputs::of([(locked.join("%04d.png"), ResourceRead::Footage)]);
            fs::set_permissions(&locked, fs::Permissions::from_mode(0o755))?;
            // Root lists any directory; everyone else is refused the listing.
            if fs::metadata(&locked).is_ok() && unsafe { libc::geteuid() } != 0 {
                assert!(listed.is_err(), "an unlistable pattern is an error");
            }
            assert!(Inputs::of([(root.path().join("absent/%04d.png"), ResourceRead::Footage)])?.paths.is_empty());
        }
        Ok(())
    }

    /// Audit 366-12: a colour-only still never examines or touches a depth image.
    #[test]
    fn colour_only_still_keeps_an_unrelated_depth_image() -> Result<()> {
        let root = tempfile::tempdir()?;
        let still = root.path().join("shot.png");
        let depth = png_frame_path(&still, 0, ".depth.png");
        fs::write(&depth, b"unrelated depth")?;
        let run = OutputRun::begin(std::slice::from_ref(&still), &[Output::Color], 0..=0, Selection::Clip, &Default::default())?;
        publish_planes(&run, &still, &[(".png", b"colour")])?;
        run.complete(&[(sidecar(&still, "meta.json", None), br#"{"version":3}"#.to_vec())])?;
        assert_eq!(fs::read(&depth)?, b"unrelated depth");
        assert_eq!(fs::read(&still)?, b"colour");
        assert_eq!(listed_files_match(&sidecar(&still, "meta.json", None)), Some(true));
        Ok(())
    }

    /// Audit 366-13: an output folder renders again after it is moved, although its
    /// timing receipt names the old absolute path.
    #[test]
    fn a_moved_output_folder_renders_again() -> Result<()> {
        let root = tempfile::tempdir()?;
        let (before, after) = (root.path().join("before"), root.path().join("after"));
        fs::create_dir_all(&before)?;
        let absolute = fs::canonicalize(&before)?;
        render_generation(&absolute, "old")?;
        let timing = fs::read_to_string(sidecar(&absolute.join("look.png"), "timings.json", None))?;
        assert!(timing.contains("old"));
        fs::rename(&before, &after)?;
        render_generation(&fs::canonicalize(&after)?, "moved")?;
        assert_eq!(fs::read(after.join("look.png"))?, b"moved .png");
        Ok(())
    }

    /// Audit 366-14: a completion record of any size is read for its ownership fields
    /// and replaced.
    #[test]
    fn a_receipt_over_64_mib_renders_again() -> Result<()> {
        let root = tempfile::tempdir()?;
        render_generation(root.path(), "old")?;
        let receipt = sidecar(&root.path().join("look.png"), "meta.json", None);
        let mut record: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
        record["frames"] = "x".repeat((64 << 20) + 1).into();
        fs::write(&receipt, serde_json::to_vec(&record)?)?;
        assert!(fs::metadata(&receipt)?.len() > 64 << 20);
        render_generation(root.path(), "new")?;
        assert!(fs::metadata(&receipt)?.len() < 1 << 20);
        Ok(())
    }

    /// Audit 366-15: a still with a non-UTF-8 name keeps its camera and timing
    /// sidecars' ownership across renders.
    #[cfg(unix)]
    #[test]
    fn native_basenames_keep_their_records() -> Result<()> {
        let root = tempfile::tempdir()?;
        let still = root.path().join(native(b"look-\xff.png"));
        // Volumes that refuse non-UTF-8 names (APFS) cannot hold this case.
        match fs::File::create_new(&still) {
            Ok(_) => fs::remove_file(&still)?,
            Err(error) if error.raw_os_error() == Some(libc::EILSEQ) => return Ok(()),
            Err(error) => return Err(error.into()),
        }
        let render = |generation: &str| -> Result<()> {
            let run = OutputRun::begin(std::slice::from_ref(&still), &[Output::Color, Output::Camera], 0..=0, Selection::Clip, &Default::default())?;
            publish_planes(&run, &still, &[(".png", generation.as_bytes())])?;
            run.write_sidecar(&sidecar(&still, "camera.json", None), generation.as_bytes())?;
            run.write_sidecar(&sidecar(&still, "timings.json", None), generation.as_bytes())?;
            run.complete(&[(sidecar(&still, "meta.json", None), br#"{"version":3}"#.to_vec())])
        };
        render("first")?;
        render("second")?;
        let receipt = sidecar(&still, "meta.json", None);
        let record: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
        assert_eq!(record["output"][0]["hex"], hex(b"look-\xff.png"));
        assert_eq!(listed_files_match(&receipt), Some(true));
        assert_eq!(fs::read(sidecar(&still, "camera.json", None))?, b"second");
        Ok(())
    }

    /// Kludge 366-1: successful runs leave their files and records only; admission
    /// reads the current records, not the history.
    #[test]
    fn successful_runs_leave_no_journals() -> Result<()> {
        let root = tempfile::tempdir()?;
        for generation in ["one", "two", "three"] { render_generation(root.path(), generation)?; }
        let mut names: Vec<_> = fs::read_dir(root.path())?.map(|entry| Ok(entry?.file_name())).collect::<Result<_>>()?;
        names.sort();
        assert_eq!(names, ["look.aov.mask.png", "look.depth.png", "look.png", "look.png.meta.json", "look.png.timings.json"]);
        Ok(())
    }

    /// A run that leaves a channel in place carries its record forward, so a later
    /// run that writes the channel again is not refused.
    #[test]
    fn records_of_untouched_channels_carry_forward() -> Result<()> {
        let root = tempfile::tempdir()?;
        let still = root.path().join("look.png");
        let receipt = sidecar(&still, "meta.json", None);
        render_generation(root.path(), "first")?;
        let run = OutputRun::begin(std::slice::from_ref(&still), &[Output::Color], 0..=0, Selection::Clip, &Default::default())?;
        publish_planes(&run, &still, &[(".png", b"colour only")])?;
        run.complete(&[(receipt.clone(), br#"{"version":3}"#.to_vec())])?;
        drop(run);
        let record: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
        let kept: Vec<_> = record["kept"].as_array().unwrap().iter().map(|file| file["name"].as_str().unwrap().to_owned()).collect();
        assert_eq!(kept, ["look.aov.mask.png", "look.depth.png", "look.png.timings.json"]);
        render_generation(root.path(), "third")?;
        Ok(())
    }

    /// 0.9.0 recorded a still's siblings in one ledger; it still vouches for them.
    #[test]
    fn a_0_9_0_sibling_ledger_vouches_for_its_files() -> Result<()> {
        use crate::sha256::Sha256;
        let root = tempfile::tempdir()?;
        let still = root.path().join("look.png");
        let depth = png_frame_path(&still, 0, ".depth.png");
        fs::write(&depth, b"0.9.0 depth")?;
        let key = format!("{:x}", Sha256::digest(b"look.png"));
        let ledger = root.path().join(format!(".vork-frames-{}", &key[..32]));
        let begin = || OutputRun::begin(std::slice::from_ref(&still), &[Output::Color, Output::Depth], 0..=0, Selection::Clip, &Default::default());
        fs::write(&ledger, format!("vork frames 1\n{} {}\n", blake3::hash(b"other"), hex(b"look.depth.png")))?;
        assert!(begin().is_err());
        fs::write(&ledger, format!("vork frames 1\n{} {}\n", blake3::hash(b"0.9.0 depth"), hex(b"look.depth.png")))?;
        let run = begin()?;
        publish_planes(&run, &still, &[(".png", b"colour"), (".depth.png", b"depth")])?;
        assert_eq!(fs::read(&depth)?, b"depth");
        Ok(())
    }

    #[test]
    fn large_payload_publish_records_exact_sha256_matching_disk() -> Result<()> {
        use crate::sha256::Sha256;
        let root = tempfile::tempdir()?;
        let exr = root.path().join("frame.%06d.exr");
        let receipt = sidecar(&exr, "meta.json", None);
        let payload: Vec<u8> = (0..(512 * 1024 + 137)).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let expected = format!("{:x}", Sha256::digest(&payload));
        assert_eq!(sha256(&payload), expected);
        let run = OutputRun::begin(std::slice::from_ref(&exr), &[Output::Color], 0..=0, Selection::Clip, &Default::default())?;
        let out_file = exr_frame_path(&exr, 0);
        run.sink(&exr).write_frames(vec![(out_file.clone(), payload.clone())])?;
        run.complete(&[(receipt.clone(), br#"{"version":3}"#.to_vec())])?;
        drop(run);
        assert_eq!(fs::read(&out_file)?, payload);
        assert_eq!(payload_digest(&out_file).as_deref(), Some(expected.as_str()));
        let record: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
        assert_eq!(record["files"][0]["sha256"].as_str(), Some(expected.as_str()));
        Ok(())
    }
}
