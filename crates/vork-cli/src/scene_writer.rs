//! Scene and builder outputs use the same buffer encoding and publication order.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Map, Value};
use vork_render::sha256::Sha256;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
};
use vork_limits::MIN_SCENE_BUFFER_SIDECAR_BYTES;
use vork_scene::v2::{Buffer, BufferType};
use vork_std::scatter;

const BUILDER_BUFFERS: &str = "vork-builder-buffers";

fn lexical_normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut stack: Vec<Component<'_>> = Vec::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => match stack.last() {
                Some(Component::Normal(_)) => {
                    stack.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => stack.push(component),
            },
            _ => stack.push(component),
        }
    }
    stack.into_iter().collect()
}

fn physical(path: &Path) -> Result<PathBuf> {
    match fs::canonicalize(path) {
        Ok(path) => Ok(path),
        Err(error) if error.kind() == ErrorKind::NotFound => {
            let normalized = lexical_normalize(path);
            if normalized != path {
                return physical(&normalized);
            }
            let (Some(parent), Some(name)) = (path.parent(), path.file_name()) else {
                return Ok(path.to_owned());
            };
            Ok(physical(parent)?.join(name))
        }
        Err(error) => Err(error).with_context(|| format!("resolve {}", path.display())),
    }
}

fn resource_exists_under(base: &Path, file: &str) -> bool {
    let rel = Path::new(file);
    if rel.file_name().is_none() {
        return false;
    }
    let joined = base.join(rel);
    let check = |candidate: &Path| {
        fs::metadata(candidate).is_ok() || vork_render::footage::has_sequence_frame(candidate)
    };
    if check(&joined) {
        return true;
    }
    let normalized = lexical_normalize(&joined);
    normalized != joined && check(&normalized)
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

/// Resolve the known source asset base directory at ingestion.
///
/// Named request or scene files resolve relative paths against their parent
/// folder; stdin (`-`) and inline JSON resolve against `cwd`.
pub(crate) fn source_base(cwd: &Path, argument_file: Option<&Path>) -> Result<PathBuf> {
    match argument_file {
        Some(path) => physical(&cwd.join(parent_dir(path))),
        None => physical(cwd),
    }
}

fn resolve_under(base: &Path, file: &str) -> Result<PathBuf> {
    let source = base.join(file);
    match (source.parent(), source.file_name()) {
        (Some(parent), Some(name)) => Ok(physical(parent)?.join(name)),
        _ => physical(&source),
    }
}

fn format_path_list(paths: &BTreeSet<String>) -> String {
    const LIMIT: usize = 5;
    let shown: Vec<String> = paths
        .iter()
        .take(LIMIT)
        .map(|path| format!("{path:?}"))
        .collect();
    if paths.len() > LIMIT {
        format!("{} (+{} more)", shown.join(", "), paths.len() - LIMIT)
    } else {
        shown.join(", ")
    }
}

/// Guard non-file inputs (stdin `-` or inline JSON) against silently rebasing a
/// scene whose relative paths belong to `--output`'s folder instead of `cwd`.
///
/// Non-file inputs always use `cwd` as their documented base and never switch
/// to `--output`'s folder. When a relative path is absent under `cwd` yet
/// exists under `--output`'s folder, return an actionable error instead of
/// compounding relative prefixes or substituting a file from `--output`.
pub(crate) fn check_piped_base_ambiguity(
    scene: &mut Value,
    cwd: &Path,
    output: &Path,
    guidance: &str,
) -> Result<()> {
    let cwd = physical(cwd)?;
    let out_dir = physical(&cwd.join(parent_dir(output)))?;
    if cwd == out_dir {
        return Ok(());
    }
    let mut only_in_out = BTreeSet::new();
    let mut in_both = BTreeSet::new();
    vork_scene::map_authored_resource_paths(scene, |file| {
        if !Path::new(file.as_str()).is_relative() {
            return Ok(());
        }
        let in_cwd = resource_exists_under(&cwd, file);
        let in_out = resource_exists_under(&out_dir, file);
        if !in_cwd && in_out {
            only_in_out.insert(file.clone());
        } else if in_cwd
            && in_out
            && resolve_under(&cwd, file)? != resolve_under(&out_dir, file)?
        {
            in_both.insert(file.clone());
        }
        Ok(())
    })?;
    if only_in_out.is_empty() {
        return Ok(());
    }
    let out_list = format_path_list(&only_in_out);
    if in_both.is_empty() {
        anyhow::bail!(
            "relative resource path(s) {out_list} do not exist under the current directory ({}) but exist under --output's directory ({}). {guidance}",
            cwd.display(),
            out_dir.display(),
        );
    }
    let both_list = format_path_list(&in_both);
    anyhow::bail!(
        "ambiguous relative resource paths for non-file input: {out_list} do not exist under the current directory ({}) but exist under --output's directory ({}), while {both_list} exist in both directories. {guidance}",
        cwd.display(),
        out_dir.display(),
    );
}

pub(crate) fn relocate_to_cwd(scene: &mut Value, base: &Path, cwd: &Path) -> Result<()> {
    let base = physical(base)?;
    let cwd = physical(cwd)?;
    if base != cwd {
        relocate(scene, &base, &cwd)?;
    }
    Ok(())
}

fn relative(path: &Path, directory: &Path) -> PathBuf {
    let common = path
        .components()
        .zip(directory.components())
        .take_while(|(a, b)| a == b)
        .count();
    if common == 0 {
        return path.to_owned();
    }
    directory
        .components()
        .skip(common)
        .map(|_| std::ffi::OsStr::new(".."))
        .chain(path.components().skip(common).map(|part| part.as_os_str()))
        .collect()
}

fn relocate(scene: &mut Value, base: &Path, directory: &Path) -> Result<()> {
    vork_scene::map_authored_resource_paths(scene, |file| {
        if file.is_empty() {
            return Ok(());
        }
        let relocated = relative(&resolve_under(base, file)?, directory);
        *file = relocated
            .to_str()
            .context("scene resource path must be UTF-8")?
            .into();
        Ok(())
    })
}

fn pack_buffer(
    name: &str,
    object: &Map<String, Value>,
    layout: BufferType,
    data: &[Value],
) -> Result<(u32, Vec<u8>)> {
    let count = u32::try_from(data.len())
        .with_context(|| format!("buffer {name}: element count must fit u32"))?;
    ensure!(
        ["file", "count"]
            .iter()
            .all(|key| object.get(*key).is_none_or(Value::is_null))
            && object
                .get("offset")
                .is_none_or(|v| v.is_null() || v.as_f64() == Some(0.)),
        "buffer {name}: inline data cannot have file, offset or count"
    );
    if let Some(dims) = object.get("dims").filter(|v| !v.is_null()) {
        let dims: [u32; 3] = serde_json::from_value(dims.clone()).with_context(|| {
            format!("buffer {name}: data length must match positive dims product")
        })?;
        ensure!(
            dims.into_iter().try_fold(1u32, u32::checked_mul) == Some(count),
            "buffer {name}: data length must match positive dims product"
        );
    }
    let buffer = Buffer {
        element_type: layout,
        data: None,
        file: None,
        grid: None,
        dims: None,
        offset: 0,
        count: None,
    };
    let packed: Vec<_> = buffer
        .inline_words(data)
        .with_context(|| format!("buffer {name}"))?
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    Ok((count, packed))
}

type BufferObject<'a> = (String, &'a mut Map<String, Value>, BufferType);

fn buffers<'a>(value: &'a mut Value, path: &str, out: &mut Vec<BufferObject<'a>>) {
    match value {
        Value::Object(object) => {
            if let Some(kind) = object.get("type").and_then(Value::as_str)
                && (object.get("data").is_some_and(Value::is_array)
                    || object.get("file").is_some_and(Value::is_string))
                && let Ok(layout) = BufferType::deserialize(serde::de::value::StrDeserializer::<
                    serde::de::value::Error,
                >::new(kind))
            {
                out.push((path.to_owned(), object, layout));
                return;
            }
            for (key, child) in object {
                buffers(child, &format!("{path}.{key}"), out);
            }
        }
        // Numeric arrays cannot contain buffer declarations.
        Value::Array(values) => {
            for (index, child) in values.iter_mut().enumerate() {
                if child.is_object() || child.is_array() {
                    buffers(child, &format!("{path}[{index}]"), out);
                }
            }
        }
        _ => {}
    }
}

fn staged(directory: &Path) -> Result<tempfile::NamedTempFile> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut builder = tempfile::Builder::new();
        builder.permissions(fs::Permissions::from_mode(0o666));
        Ok(builder.tempfile_in(directory)?)
    }
    #[cfg(not(unix))]
    {
        Ok(tempfile::Builder::new().tempfile_in(directory)?)
    }
}

struct Packed<T = Vec<u8>> {
    filename: String,
    bytes: T,
}

impl<T: AsRef<[u8]>> Packed<T> {
    /// Publish the immutable sidecar unless an identical one already exists.
    fn publish(&self, directory: &Path) -> Result<()> {
        let path = directory.join(&self.filename);
        vork_render::publish_immutable(&path, self.bytes.as_ref()).with_context(|| {
            format!("invalid existing buffer sidecar or publication failure: {}", path.display())
        })
    }
}

#[derive(Default)]
struct Packing {
    bytes: Vec<u8>,
    shared: HashMap<[u8; 32], usize>,
}

impl Packing {
    fn append(&mut self, packed: Vec<u8>) -> usize {
        let hash = Sha256::digest(&packed).into();
        if let Some(&offset) = self.shared.get(&hash)
            && self.bytes.get(offset..offset + packed.len()) == Some(packed.as_slice())
        {
            return offset;
        }
        let offset = self.bytes.len();
        if self.bytes.is_empty() {
            self.bytes = packed;
        } else {
            self.bytes.extend_from_slice(&packed);
        }
        self.shared.insert(hash, offset);
        offset
    }
}

fn externalize(
    scene: &mut Value,
    prefix: Option<&str>,
    columns: BTreeMap<String, scatter::Column>,
    sim_buffers: BTreeMap<String, (vork_std::sim::Buffer, u32, usize, std::sync::Arc<Vec<u32>>)>,
) -> Result<Option<Packed>> {
    scene.sort_all_objects();
    let mut packing = Packing::default();
    let mut column_buffers = Map::new();
    let mut column_references = Vec::new();
    // Scatter's top-level buffers precede the nodes in canonical order.
    // Keep the same offsets and deduplication as inline buffer packing.
    for (name, column) in columns {
        let layout = column.layout();
        let stride = layout.width() * 4;
        let buffer = if column.len().saturating_mul(stride) < MIN_SCENE_BUFFER_SIDECAR_BYTES {
            serde_json::to_value(column)?
        } else {
            let (count, packed) = column
                .pack()
                .with_context(|| format!("buffer scene.buffers.{name}"))
                .context(vork_render::failure::FailureKind::BufferValue)?;
            column_references.push((name.clone(), packing.append(packed), count));
            serde_json::json!({"type": layout})
        };
        column_buffers.insert(name, buffer);
    }

    let mut sim_references = Vec::new();
    if !sim_buffers.is_empty()
        && let Some(table) = scene.get_mut("buffers").and_then(Value::as_object_mut)
    {
        for (name, (buffer, count, row_bytes, words)) in sim_buffers {
            if row_bytes < MIN_SCENE_BUFFER_SIDECAR_BYTES {
                table.insert(name, buffer.to_json());
            } else {
                let mut packed = Vec::with_capacity(words.len() * 4);
                for &w in words.iter() {
                    packed.extend_from_slice(&w.to_le_bytes());
                }
                sim_references.push((name, packing.append(packed), count));
            }
        }
    }

    let mut objects = Vec::new();
    buffers(scene, "scene", &mut objects);
    let mut references = Vec::new();
    for (name, object, layout) in objects {
        let Some(data) = object.get("data").and_then(Value::as_array) else {
            continue;
        };
        let stride = layout.width() * 4;
        if data.len().saturating_mul(stride) < MIN_SCENE_BUFFER_SIDECAR_BYTES {
            continue;
        }
        let (count, packed) = pack_buffer(&name, object, layout, data)
            .context(vork_render::failure::FailureKind::BufferValue)?;
        references.push((object, packing.append(packed), count));
    }
    if references.is_empty() && column_references.is_empty() && sim_references.is_empty() {
        if !column_buffers.is_empty() {
            scene["buffers"] = Value::Object(column_buffers);
        }
        return Ok(None);
    }
    let bytes = packing.bytes;
    let hash = Sha256::digest(&bytes);
    let filename = match prefix {
        Some(prefix) => format!("{prefix}.buffers.{hash:x}.bin"),
        None => format!("{BUILDER_BUFFERS}/{hash:x}.bin"),
    };
    for (name, offset, count) in column_references {
        let object = column_buffers[&name]
            .as_object_mut()
            .expect("generated buffer");
        set_file_view(object, &filename, offset, count);
    }
    for (object, offset, count) in references {
        set_file_view(object, &filename, offset, count);
    }
    if !sim_references.is_empty()
        && let Some(table) = scene.get_mut("buffers").and_then(Value::as_object_mut)
    {
        for (name, offset, count) in sim_references {
            if let Some(object) = table.get_mut(&name).and_then(Value::as_object_mut) {
                set_file_view(object, &filename, offset, count);
            }
        }
    }
    if !column_buffers.is_empty() {
        scene["buffers"] = Value::Object(column_buffers);
    }
    Ok(Some(Packed { filename, bytes }))
}

fn set_file_view(object: &mut Map<String, Value>, filename: &str, offset: usize, count: u32) {
    object.remove("data");
    object.insert("file".into(), filename.into());
    object.insert("offset".into(), offset.into());
    object.insert("count".into(), count.into());
}

/// Saves publish immutable, content-named sidecars and never delete one:
/// another scene may reference any sidecar an earlier save wrote. Stdout
/// builders share a directory of sidecars independent of any destination.
pub(crate) fn write(
    document: Value,
    destination: Option<&Path>,
    base: &Path,
    builder: bool,
) -> Result<Option<Vec<u8>>> {
    write_document(document, destination, base, builder, BTreeMap::new(), BTreeMap::new())
}

pub(crate) fn write_sim(
    staged: vork_std::sim::StagedReply,
    mut packed: BTreeMap<String, (u32, usize, std::sync::Arc<Vec<u32>>)>,
    destination: Option<&Path>,
    base: &Path,
) -> Result<Option<Vec<u8>>> {
    let mut sim_buffers = BTreeMap::new();
    for (name, buffer) in staged.buffers {
        let (count, row_bytes, words) = packed
            .remove(&name)
            .with_context(|| format!("missing packed words for sim buffer {name}"))?;
        sim_buffers.insert(name, (buffer, count, row_bytes, words));
    }
    write_document(staged.response, destination, base, true, BTreeMap::new(), sim_buffers)
}

/// Bevel owns its typed mesh through the final write. Its buffers and JSON
/// fragment have already been admitted and need no intermediate value tree.
pub(crate) fn write_bevel(
    scene: &mut Value,
    base: &Path,
    key: &str,
    destination: Option<&Path>,
    inline: bool,
) -> Result<()> {
    let directory = match destination {
        Some(path) => {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            fs::create_dir_all(parent)?;
            fs::canonicalize(parent)?
        }
        None => std::env::current_dir()?,
    };
    let prefix = if let Some(path) = destination {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .context("give a UTF-8 scene filename")?;
        format!("{name}.buffers.")
    } else {
        format!("{BUILDER_BUFFERS}/")
    };
    vork_render::publish_bevel_fragment(
        scene,
        base,
        key,
        (!inline).then_some((&prefix, MIN_SCENE_BUFFER_SIDECAR_BYTES)),
        |json, packed| {
            let publish = |packed: Option<(&str, &[u8])>| -> Result<()> {
                if let Some((name, bytes)) = packed {
                    if destination.is_none() {
                        fs::create_dir_all(directory.join(BUILDER_BUFFERS))?;
                    }
                    Packed {
                        filename: name.to_owned(),
                        bytes,
                    }
                    .publish(&directory)?;
                }
                Ok(())
            };
            if let Some(path) = destination {
                let path = directory.join(path.file_name().context("give a scene filename")?);
                let mode = destination_mode(&path)?;
                publish(packed)?;
                persist_json(&directory, &path, mode, json)?;
            } else {
                publish(packed)?;
                let mut stdout = std::io::stdout().lock();
                stdout
                    .write_all(json)
                    .and_then(|()| stdout.write_all(b"\n"))
                    .map_err(crate::output::error)?;
            }
            Ok(())
        },
    )
}

pub(crate) fn write_scatter(
    fragment: scatter::Fragment,
    destination: Option<&Path>,
    base: &Path,
) -> Result<Option<Vec<u8>>> {
    let document = if fragment.nodes.is_empty() {
        serde_json::json!({})
    } else {
        Value::Object(Map::from_iter([(
            "nodes".into(),
            Value::Array(fragment.nodes),
        )]))
    };
    write_document(document, destination, base, false, fragment.buffers, BTreeMap::new())
}

fn write_document(
    mut document: Value,
    destination: Option<&Path>,
    base: &Path,
    builder: bool,
    columns: BTreeMap<String, scatter::Column>,
    sim_buffers: BTreeMap<String, (vork_std::sim::Buffer, u32, usize, std::sync::Arc<Vec<u32>>)>,
) -> Result<Option<Vec<u8>>> {
    fn scene(document: &mut Value, builder: bool) -> &mut Value {
        if builder {
            document.get_mut("scene").expect("simulation builder reply")
        } else {
            document
        }
    }
    let Some(destination) = destination else {
        let cwd = physical(&std::env::current_dir()?)?;
        let base = physical(base)?;
        let scene = scene(&mut document, builder);
        if base != cwd {
            relocate(scene, &base, &cwd)?;
        }
        let packed = externalize(scene, None, columns, sim_buffers)?;
        let json = serde_json::value_to_vec(&document)?;
        if let Some(packed) = packed {
            fs::create_dir_all(cwd.join(BUILDER_BUFFERS))?;
            packed.publish(&cwd)?;
        }
        return Ok(Some(json));
    };
    let parent = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let directory = fs::canonicalize(parent)?;
    let prefix = destination
        .file_name()
        .and_then(|name| name.to_str())
        .context("give a UTF-8 scene filename")?;
    let destination = directory.join(prefix);
    let mode = destination_mode(&destination)?;
    let scene = scene(&mut document, builder);
    relocate(scene, &physical(base)?, &directory)?;
    if let Some(packed) = externalize(scene, Some(prefix), columns, sim_buffers)? {
        packed.publish(&directory)?;
    }
    persist_json(
        &directory,
        &destination,
        mode,
        &serde_json::value_to_vec_pretty(&document)?,
    )?;
    Ok(None)
}

fn destination_mode(destination: &Path) -> Result<Option<fs::Permissions>> {
    Ok(match fs::symlink_metadata(destination) {
        Ok(info) => {
            ensure!(
                info.is_file(),
                "scene destination must be a regular file, not a symbolic link or directory"
            );
            Some(info.permissions())
        }
        Err(error) if error.kind() == ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    })
}

fn persist_json(
    directory: &Path,
    destination: &Path,
    mode: Option<fs::Permissions>,
    bytes: &[u8],
) -> Result<()> {
    let mut workspace = tempfile::Builder::new();
    workspace.prefix(".vork-scene-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        workspace.permissions(fs::Permissions::from_mode(0o700));
    }
    let staging = workspace.tempdir_in(directory)?;
    let mut temp = staged(staging.path())?;
    temp.write_all(bytes)?;
    temp.write_all(b"\n")?;
    if let Some(mode) = mode {
        temp.as_file().set_permissions(mode)?;
    }
    temp.persist(&destination)?;
    Ok(())
}

#[cfg(test)]
mod publication_tests {
    use super::*;

    #[test]
    fn failed_json_publication_reclaims_its_staging_file() -> Result<()> {
        let root = tempfile::tempdir()?;
        let destination = root.path().join("occupied");
        fs::create_dir(&destination)?;
        assert!(persist_json(root.path(), &destination, None, b"{}").is_err());
        let remaining = fs::read_dir(root.path())?.map(|item| item.map(|entry| entry.path())).collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(remaining, [destination]);
        Ok(())
    }

    #[test]
    fn lexical_normalize_resolves_parent_dirs_without_dropping_leading_dotdot() {
        assert_eq!(
            lexical_normalize(Path::new("/project/generated/../scene/a.slang")),
            PathBuf::from("/project/scene/a.slang")
        );
        assert_eq!(lexical_normalize(Path::new("/../a")), PathBuf::from("/a"));
        assert_eq!(lexical_normalize(Path::new("../../a")), PathBuf::from("../../a"));
        assert_eq!(lexical_normalize(Path::new("a/b/../../..")), PathBuf::from(".."));
    }

    #[test]
    fn source_base_and_piped_ambiguity_guard_enforce_known_base() -> Result<()> {
        let outer = tempfile::tempdir()?;
        let shared = outer.path().join("shared");
        let project = outer.path().join("project");
        let out = project.join("out");
        let other = project.join("other");
        let req_dir = project.join("reqs");
        fs::create_dir_all(&shared)?;
        fs::create_dir_all(&out)?;
        fs::create_dir_all(&other)?;
        fs::create_dir_all(&req_dir)?;
        fs::write(shared.join("sky.hdr"), b"hdr")?;
        fs::write(project.join("mesh.bin"), b"cwd")?;
        fs::write(out.join("mesh.bin"), b"out")?;
        fs::write(out.join("only-in-out.bin"), b"only-out")?;

        // Named request file resolves against its own parent, never cwd or --output.
        assert_eq!(
            source_base(&project, Some(Path::new("reqs/request.json")))?,
            physical(&req_dir)?,
        );
        assert_eq!(source_base(&project, None)?, physical(&project)?);

        // CWD-relative stdin scene with a colliding filename in out/ stays unambiguous on CWD.
        let mut cwd_scene = serde_json::json!({
            "version": 2,
            "nodes": [],
            "images": {"sky": {"file": "../shared/sky.hdr"}},
            "buffers": {
                "mesh": {"type": "f32", "file": "mesh.bin", "count": 1},
                "missing": {"type": "f32", "file": "does-not-exist.bin", "count": 1},
            },
        });
        check_piped_base_ambiguity(&mut cwd_scene, &project, Path::new("out/reply.json"), "hint")?;
        assert_eq!(cwd_scene["buffers"]["mesh"]["file"], "mesh.bin");

        // Stdin scene with a colliding filename AND an out/-only file is refused with an
        // actionable ambiguity error rather than silently switching mesh.bin to out/mesh.bin.
        let mut ambiguous = serde_json::json!({
            "version": 2,
            "nodes": [],
            "buffers": {
                "mesh": {"type": "f32", "file": "mesh.bin", "count": 1},
                "extra": {"type": "f32", "file": "only-in-out.bin", "count": 1},
            },
        });
        let err = check_piped_base_ambiguity(&mut ambiguous, &project, Path::new("out/reply.json"), "hint")
            .unwrap_err()
            .to_string();
        assert!(err.contains("only-in-out.bin"), "{err}");
        assert!(err.contains("mesh.bin"), "{err}");
        assert!(err.contains("exist in both directories"), "{err}");

        // Same scene with --output in another folder (where only-in-out.bin does not exist)
        // keeps CWD as base without switching mesh.bin.
        check_piped_base_ambiguity(&mut ambiguous, &project, Path::new("other/reply.json"), "hint")?;
        assert_eq!(ambiguous["buffers"]["mesh"]["file"], "mesh.bin");

        // Piped output-relative scene (even when the output folder does not yet exist) is refused.
        let mut piped_out = serde_json::json!({
            "version": 2,
            "nodes": [],
            "images": {"sky": {"file": "../../shared/sky.hdr"}},
        });
        let err = check_piped_base_ambiguity(&mut piped_out, &project, Path::new("fresh_out/reply.json"), "hint")
            .unwrap_err()
            .to_string();
        assert!(err.contains("../../shared/sky.hdr"), "{err}");
        Ok(())
    }
}
