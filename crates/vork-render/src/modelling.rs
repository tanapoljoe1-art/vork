//! Resolve operands with the same static geometry decoder used at installation.
use crate::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use vork_scene::{
    libraries::modelling::{self, Modelling},
    v2,
};
use vork_std::modelling::{Channel, Mesh};
use vork_limits::host::{Budget, Phase, Reservation};

type OwnedMesh<'a> = (Mesh, Reservation<'a>);

mod cache;
mod imported;
pub(super) mod publication;

/// A leaf operand's admitted buffers. Its identity covers everything the mesh
/// is built from, so an operation can find its cached result before any mesh
/// is built.
struct Operand<'a> {
    identity: blake3::Hash,
    buffers: buffers::SceneBuffers,
    names: Vec<String>,
    _charge: Reservation<'a>,
}

/// A leaf operand: a geometry-table mesh or a selected imported mesh.
enum Leaf<'a> {
    Table(Operand<'a>),
    Imported(imported::Selection<'a>),
}
impl Leaf<'_> {
    fn identity(&self) -> blake3::Hash {
        match self {
            Self::Table(operand) => operand.identity,
            Self::Imported(selection) => selection.identity,
        }
    }
}

fn load<'a>(scene: &Scene, name: &str, base: &Path, budget: &'a Budget) -> Result<Operand<'a>> {
    let mut retained = Phase::default().reserve(budget, "operand identity")?;
    let source = scene
        .geometry
        .get(name)
        .context("supply a geometry-table operand")?;
    ensure!(
        matches!(source.topology, v2::Topology::Triangles)
            && source.morphs.is_empty()
            && !computed_geometry::dynamic(scene, source),
        "freeze the operand to a static triangle mesh before modelling"
    );
    source
        .attributes
        .get("POSITION")
        .context("supply a POSITION buffer")?;
    // A known single stream can already prove that an operand cannot fit,
    // even when its backing file is unavailable.
    for id in source.attributes.values().chain(source.indices.iter()) {
        let buffer = scene.buffers.get(id).with_context(|| format!("unknown buffer {id}"))?;
        let shared = (buffer.file.is_none() || buffer.data.is_some())
            && (scene.generated_buffer_words.contains_key(id)
                || scene.export_snapshot.as_ref().is_some_and(|s| s.numeric.contains_key(id)));
        if !shared && let Some(count) = buffer.len() {
            let bytes = count as u128 * buffer.element_type.width() as u128 * 4;
            let limit = budget.available();
            ensure!(bytes <= limit as u128,
                "operand identity decoding needs at least {bytes} host bytes, available {limit}");
        }
    }
    scene.validate_geometry(name, source, &|buffer| {
        scene.buffers.get(buffer).context("missing operand buffer")
    })?;
    let custom = |channel: &str| !matches!(channel, "POSITION" | "NORMAL" | "TANGENT" | "TEXCOORD_0" | "TEXCOORD_1");
    let mut names = budget.buffer("operand custom attribute names", source.attributes.keys().filter(|c| custom(c)).count())?;
    for (channel, id) in &source.attributes {
        ensure!(
            !channel.starts_with("JOINTS_") && !channel.starts_with("WEIGHTS_"),
            "freeze the skin before modelling"
        );
        attributes::arity(scene.buffers[id].element_type)
            .with_context(|| format!("channel {channel} requires unsupported discrete interpolation; supply floating-point vertex attributes"))?;
        if custom(channel) {
            names.push(copy_name(budget, channel, &mut retained)?);
        }
    }
    let ids = source.attributes.values().chain(source.indices.iter());
    let mut keys = budget.buffer("operand column discovery", ids.clone().count())?;
    keys.extend(ids);
    keys.sort_unstable();
    keys.dedup();
    let file = |id: &String| {
        let buffer = &scene.buffers[id];
        buffer.file.as_deref().filter(|_| buffer.data.is_none()).map(Path::new)
    };
    keys.sort_unstable_by_key(|id| (file(id), scene.buffers[*id].offset));
    let mut columns = budget.buffer("operand column descriptors", keys.len())?;
    for group in keys.chunk_by(|a, b| file(a) == file(b)) {
        for &id in group {
            ensure!(!scene.writes_buffer(id), "freeze compute-written buffer {id} before modelling");
        }
        if let Some(file) = file(group[0]) {
            let path = std::path::absolute(base.join(file))?;
            read_file_columns(scene, group, path, budget, &mut columns, &mut retained)?;
        } else {
            for &id in group {
                columns.push((copy_name(budget, id, &mut retained)?, inline_column(scene, id, base, budget, &mut retained)?));
            }
        }
    }
    drop(keys);
    let data = vork_std::modelling::Named::from_unique_entries(columns.retain(&mut retained));
    let names = names.retain(&mut retained);
    buffers::validate_geometry_buffers(scene, name, source, &data)?;
    let mut identity = blake3::Hasher::new();
    serde::Serialize::serialize(source, &mut serde_json::Serializer::new(&mut identity))?;
    for (id, column) in &data {
        identity.update(&(id.len() as u64).to_le_bytes());
        identity.update(id.as_bytes());
        serde::Serialize::serialize(&column.element_type, &mut serde_json::Serializer::new(&mut identity))?;
        identity.update(&(column.words.len() as u64).to_le_bytes());
        identity.update(bytemuck::cast_slice(column.words.as_slice()));
    }
    Ok(Operand {
        identity: identity.finalize(),
        buffers: buffers::SceneBuffers {
            data,
            grids: BTreeMap::new(),
        },
        names,
        _charge: retained,
    })
}

fn copy_name<'a>(budget: &'a Budget, name: &str, owner: &mut Reservation<'a>) -> Result<String> {
    let bytes = budget.array("operand attribute name", name.len(), |i| name.as_bytes()[i])?;
    Ok(String::from_utf8(bytes.retain(owner))?)
}

/// Populate all selected (possibly overlapping) views of a sidecar in one receipt pass.
fn read_file_columns<'a>(
    scene: &Scene, group: &[&String], path: std::path::PathBuf, budget: &'a Budget,
    columns: &mut vork_limits::host::Array<'a, (String, buffers::AttributeData)>, retained: &mut Reservation<'a>,
) -> Result<()> {
    let export = vork_inputs::ExportBytes::current();
    let snapshot = export.clone().unwrap_or_default();
    let mut scratch = budget.array("operand receipt buffer", 8192, |_| 0u8)?;
    let capture = snapshot.stream_with_buffer(&path, &mut scratch, |reader, size, scratch| -> Result<()> {
        #[cfg(test)]
        SIDECAR_BYTES.with(|bytes| bytes.set(bytes.get() + size));
        let start = columns.len();
        for &id in group {
            let buffer = &scene.buffers[id];
            ensure!(buffer.grid.is_none(), "grid buffers cannot be used as numeric attributes");
            let count = usize::try_from(buffer.file_length(size)? / 4)?;
            let words = budget.array("operand identity decoding", count, |_| 0u32)?;
            columns.push((copy_name(budget, id, retained)?, buffers::AttributeData {
                element_type: buffer.element_type, width: buffer.element_type.width(),
                words: buffers::ColumnWords::Operand(words.retain(retained)),
            }));
        }
        let destinations = &mut columns[start..];
        let mut pos = 0;
        let mut first = 0;
        while first < group.len() {
            let begin = pos.max(scene.buffers[group[first]].offset);
            skip_operand_bytes(reader, begin - pos, scratch)?;
            let n = reader.read(scratch)?;
            ensure!(n > 0, "short operand sidecar");
            pos = begin + n as u64;
            for (id, column) in &mut destinations[first..] {
                let offset = scene.buffers[id.as_str()].offset;
                if offset >= pos { break; }
                let buffers::ColumnWords::Operand(words) = &mut column.words else { unreachable!() };
                let bytes: &mut [u8] = bytemuck::cast_slice_mut(words);
                let lo = begin.max(offset);
                let hi = pos.min(offset + bytes.len() as u64);
                if lo < hi {
                    bytes[(lo-offset) as usize..(hi-offset) as usize]
                        .copy_from_slice(&scratch[(lo-begin) as usize..(hi-begin) as usize]);
                }
            }
            while first < group.len() {
                let (id, column) = &destinations[first];
                if scene.buffers[id].offset + column.words.len() as u64 * 4 > pos { break; }
                first += 1;
            }
        }
        for (_, column) in destinations {
            let buffers::ColumnWords::Operand(words) = &mut column.words else { unreachable!() };
            for word in words.iter_mut() { *word = u32::from_le(*word); }
            ensure!(!column.element_type.is_float() || words.iter().all(|word| f32::from_bits(*word).is_finite()),
                "expected finite f32 values, found a nonfinite value");
        }
        Ok(())
    })?;
    if let Some(snapshot) = export {
        snapshot.pin_private_file(&path)?;
    } else if vork_inputs::Receipt::is_recording() {
        vork_inputs::Receipt::active().record(imported::OperandFile(path), Ok(capture.digest))?;
    }
    Ok(())
}

fn skip_operand_bytes(reader: &mut dyn std::io::Read, mut remaining: u64, scratch: &mut [u8]) -> std::io::Result<()> {
    while remaining != 0 {
        let size = remaining.min(scratch.len() as u64) as usize;
        reader.read_exact(&mut scratch[..size])?;
        remaining -= size as u64;
    }
    Ok(())
}

fn inline_column<'a>(
    scene: &Scene, id: &str, base: &Path, budget: &'a Budget,
    owner: &mut Reservation<'a>,
) -> Result<buffers::AttributeData> {
    let buffer = &scene.buffers[id];
    if scene.generated_buffer_words.contains_key(id)
        || scene.export_snapshot.as_ref().is_some_and(|s| s.numeric.contains_key(id))
        || buffer.data.as_ref().is_some_and(Vec::is_empty) && scene.empty_triangle_column(id)
    {
        return buffers::AttributeData::decode_for_scene(scene, id, base);
    }
    ensure!(buffer.grid.is_none(), "grid buffers cannot be used as numeric attributes");
    let width = buffer.element_type.width();
    let rows = buffer.len().context("missing numeric operand buffer length")?;
    let count = rows.checked_mul(width).context("buffer size overflow")?;
    ensure!(count > 0, "buffer is empty");
    let mut words = budget.array("operand identity decoding", count, |_| 0u32)?;
    if let Some(rows) = &buffer.data {
        buffer.fill_inline_words(rows, &mut words)?;
    } else {
        ensure!(buffer.dims.is_some(), "expected inline data or a file, found neither");
    }
    Ok(buffers::AttributeData {
        element_type: buffer.element_type, width, words: buffers::ColumnWords::Operand(words.retain(owner)),
    })
}

#[cfg(test)]
thread_local! {
    static SIDECAR_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static RESOLVED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn resolve<'a>(scene: &Scene, name: &str, operand: &Operand, budget: &'a Budget) -> Result<OwnedMesh<'a>> {
    let source = &scene.geometry[name];
    let buffers = &operand.buffers;
    let (g, geometry_charge) = buffers::triangle_geometry(scene, name, buffers, &operand.names, true, budget)?;
    #[cfg(test)]
    RESOLVED.with(|count| count.set(count.get() + 1));
    let (mut g, mut geometry_charge) = subdivision::prepare_static(budget, buffers, source, g, geometry_charge)?;
    let vertices = g.vertices.len();
    let triangles = g.indices.len() / 3;
    let builtins = |key: &str| match key {
        "NORMAL" => true,
        "TANGENT" => source.attributes.contains_key(key),
        "TEXCOORD_0" => g.uv_sets & 1 != 0,
        "TEXCOORD_1" => g.uv_sets & 2 != 0,
        _ => false,
    };
    let names = ["NORMAL", "TANGENT", "TEXCOORD_0", "TEXCOORD_1"];
    let mut phase = vork_limits::host::Phase::default();
    let positions = phase.array(vertices)?;
    let faces = phase.array(triangles)?;
    let slots = phase.array(triangles)?;
    let builtin_count = names.iter().filter(|key| builtins(key)).count();
    let descriptors = phase.array(builtin_count.checked_add(operand.names.len()).context("channel count overflow")?)?;
    let mut values = phase.arrays::<[f32; 4]>(vertices, builtin_count)?;
    let mut keys = [None, None, None, None];
    for (key, entry) in names.iter().zip(&mut keys) {
        if builtins(key) {
            *entry = Some(phase.array::<u8>(key.len())?);
        }
    }
    let mut allocation = phase.reserve(&budget, "operand mesh conversion")?;
    let mut owner = vork_limits::host::Phase::default().reserve(&budget, "operand mesh")?;
    let faces = allocation.fill(faces, |i| {
        let t = &g.indices[i * 3..][..3];
        [t[0], t[1], t[2]]
    })?.retain(&mut owner);
    let mut slots = allocation.fill(slots, |_| 0)?.retain(&mut owner);
    let slot_count = source
        .material_ranges
        .iter()
        .map(|r| r.material_index)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .context("material slot overflow")?;
    buffers::visit_groups(source, g.indices.len(), |r, slot| {
        slots[r.start / 3..r.end / 3].fill(slot as u32);
    })?;
    let mut channels = allocation.fill(descriptors, |_| {
        (String::new(), Channel { width: 0, values: Vec::new() })
    })?.retain(&mut owner);
    let mut destinations = channels.iter_mut();
    for (key, entry) in names.into_iter().zip(keys) {
        let Some(entry) = entry else { continue };
        let name = allocation.fill(entry, |i| key.as_bytes()[i])?.retain(&mut owner);
        let values = allocation.fill(values.next().unwrap(), |i| {
            let vertex = &g.vertices[i];
            match key {
                "NORMAL" => [vertex.NORMAL[0], vertex.NORMAL[1], vertex.NORMAL[2], 0.],
                "TANGENT" => vertex.TANGENT,
                _ => {
                    let [u, v] = vertex.texcoord(usize::from(key == "TEXCOORD_1"));
                    [u, v, 0., 0.]
                }
            }
        })?.retain(&mut owner);
        let width = match key { "NORMAL" => 3, "TANGENT" => 4, _ => 2 };
        *destinations.next().unwrap() = (String::from_utf8(name)?, Channel { width, values });
    }
    for key in &operand.names {
        let width = scene.buffers[&source.attributes[key]].element_type.width();
        let (name, values) = g.attributes.remove_entry(key).context("unavailable operand vertex attribute")?;
        let name = String::from_utf8(geometry_charge.take_vec(name.into_bytes())?.retain(&mut owner))?;
        let values = geometry_charge.take_vec(values)?.retain(&mut owner);
        *destinations.next().unwrap() = (name, Channel { width, values });
    }
    let mesh = Mesh {
        vertex_ids: geometry_charge.take_vec(g.vertex_ids)?.retain(&mut owner),
        positions: allocation.fill(positions, |i| g.vertices[i].POSITION)?.retain(&mut owner),
        faces,
        slots,
        slot_count,
        channels: vork_std::modelling::Channels::from_unique_entries(channels),
        missing: Default::default(),
    };
    drop(geometry_charge);
    Ok((mesh, owner))
}

type FileInputs = BTreeMap<PathBuf, v2::ExpansionFile>;

#[derive(Default)]
pub(super) struct Expansion {
    pub files: FileInputs,
    pub columns: vork_std::PackedColumns,
    /// Named terrain no node or operation draws, unbuilt.
    pub deferred: BTreeMap<String, Value>,
}

#[cfg(test)]
fn expand_with_budget(
    document: &mut Value,
    base: &Path,
    leaves: impl FnOnce(&mut Value, &Path, &BTreeSet<String>) -> Result<Expansion>,
    host_budget: impl Fn() -> u64,
    store: impl FnOnce() -> disk_cache::Store,
) -> Result<Expansion> {
    expand_for(document, base, leaves, host_budget, store, Output::Load)
}

pub(super) enum Output<'a> {
    Load,
    Json,
    Fragment(&'a str, &'a mut dyn FnMut(&Mesh, &Budget) -> Result<()>),
}

pub(super) fn expand_for(
    document: &mut Value,
    base: &Path,
    leaves: impl FnOnce(&mut Value, &Path, &BTreeSet<String>) -> Result<Expansion>,
    host_budget: impl Fn() -> u64,
    store: impl FnOnce() -> disk_cache::Store,
    output: Output<'_>,
) -> Result<Expansion> {
    fn is_op(v: &Value) -> bool {
        matches!(
            v.get("geo").and_then(Value::as_str),
            Some("boolean" | "bevel")
        )
    }
    fn inline(nodes: Option<&Value>, parent: &str, paths: &mut Vec<String>) {
        for (i, n) in nodes
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            let path = format!("{parent}/{i}");
            if n.get("geometry").is_some_and(is_op) {
                paths.push(format!("{path}/geometry"));
            }
            inline(n.get("children"), &format!("{path}/children"), paths);
        }
    }
    let mut paths = vec![];
    inline(document.get("nodes"), "/nodes", &mut paths);
    if !paths.is_empty() {
        // Inline operations are hoisted into the table, which must be one.
        match document.get("geometry") {
            None => document["geometry"] = Value::Object(Default::default()),
            Some(Value::Object(_)) => {}
            Some(other) => anyhow::bail!(
                "geometry must be a table of named geometry, found {}; write \"geometry\": {{\"name\": {{...}}}}",
                match other {
                    Value::Array(_) => "an array",
                    Value::String(_) => "a string",
                    Value::Number(_) => "a number",
                    Value::Bool(_) => "a boolean",
                    _ => "null",
                }
            ),
        }
    }
    let mut inline_keys = Vec::new();
    for path in paths {
        // Collected paths uniquely identify node slots, even for unnamed children.
        let mut id = format!("inline {path}");
        while document["geometry"].get(&id).is_some() {
            id.push('_');
        }
        let op = document
            .pointer_mut(&path)
            .context("missing inline operation")?
            .take();
        document["geometry"][id.as_str()] = op;
        *document.pointer_mut(&path).unwrap() = id.clone().into();
        inline_keys.push((id, path));
    }
    if !document
        .get("geometry")
        .and_then(Value::as_object)
        .is_some_and(|g| g.values().any(is_op))
    {
        return leaves(document, base, &BTreeSet::new());
    }
    let order = vork_std::operation_graph::order(document)?
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let mut operations = BTreeMap::new();
    let table = document["geometry"]
        .as_object_mut()
        .context("geometry must be a table")?;
    for key in &order {
        if is_op(&table[key]) {
            let op = table.remove(key).unwrap();
            operations.insert(
                key.clone(),
                serde_json::from_value::<Modelling>(op)
                    .with_context(|| format!("geometry {key}"))?,
            );
        }
    }
    let required = operations.values().flat_map(|op| match op {
        Modelling::Boolean(modelling::Boolean { inputs, .. }) => inputs.as_slice(),
        Modelling::Bevel(modelling::Bevel { input, .. }) => std::slice::from_ref(input),
    }).map(|input| input.name().to_owned()).collect();
    let Expansion { mut files, mut columns, deferred } = leaves(document, base, &required)?;
    let mut scene =
        Scene::parse_value_with_source(document.clone(), &[], None, || Ok(document.clone()))?;
    scene.generated_buffer_words = columns.clone();
    // Operation results by name, and the identity each was computed from.
    let subdivides = required.iter().any(|name| scene.geometry.get(name)
        .and_then(|source| source.subdivision.as_ref())
        .is_some_and(|settings| settings.render_levels > 0));
    let headroom = if subdivides || operations.values().any(|op| matches!(op, Modelling::Bevel { .. })) {
        usize::try_from(host_budget()).unwrap_or(usize::MAX)
    } else {
        usize::MAX
    };
    let budget = Budget::new(headroom);
    let mut meshes = BTreeMap::new();
    let mut identities = BTreeMap::new();
    let mut published = BTreeMap::new();
    let mut packed_charge = Phase::default().reserve(&budget, "modelling columns")?;
    // Leaf operands: admitted (and identified) once, built only on a miss.
    let mut operands = BTreeMap::new();
    let mut imported = imported::Sources::new(&scene, base, &budget);
    let mut leaves = BTreeMap::new();
    let mut failed = BTreeSet::new();
    let mut errors = vec![];
    let store = store();
    let operation_names = operations.keys().cloned().collect::<BTreeSet<_>>();
    for key in order {
        let Some(op) = operations.remove(&key) else {
            continue;
        };
        let bevel = matches!(op, Modelling::Bevel { .. });
        let room = &budget;
        let result = (|| -> Result<(blake3::Hash, OwnedMesh<'_>)> {
            let (inputs, parameters) = match &op {
                Modelling::Boolean(modelling::Boolean { inputs, operation }) => {
                    (inputs.as_slice(), serde_json::json!(["boolean", operation]))
                }
                Modelling::Bevel(modelling::Bevel {
                    input,
                    width,
                    segments,
                    angle,
                }) => (
                    std::slice::from_ref(input),
                    serde_json::json!(["bevel", width, segments, angle]),
                ),
            };
            let mut hash = blake3::Hasher::new();
            hash.update(env!("VORK_BUILD_ID").as_bytes());
            hash.update(std::env::consts::ARCH.as_bytes());
            hash.update(std::env::consts::OS.as_bytes());
            hash.update(&serde_json::to_vec(&parameters)?);
            for operand in inputs {
                let name = operand.name();
                ensure!(!failed.contains(name), "input {name} failed");
                // Operations are ordered after their inputs.
                let identity = match identities.get(name) {
                    Some(identity) => *identity,
                    None => {
                        if !operands.contains_key(name) {
                            let leaf = if scene.geometry.contains_key(name) {
                                load(&scene, name, base, room).map(Leaf::Table)
                            } else {
                                imported.select(name, &mut files, room).map(Leaf::Imported)
                            };
                            operands.insert(
                                name.to_owned(),
                                leaf.with_context(|| format!("operand {name}"))?,
                            );
                        }
                        operands[name].identity()
                    }
                };
                hash.update(identity.as_bytes());
                let trs = match operand {
                    vork_scene::libraries::modelling::GeometryOperand::Placed {
                        transform, ..
                    } => transform.clone(),
                    _ => v2::Transform::default(),
                };
                hash.update(&serde_json::to_vec(&trs)?);
            }
            let identity = hash.finalize();
            let path = store.path("geo-modelling", 3, identity);
            if let Some(hit) = cache::read(&path, room)? {
                return Ok((identity, hit));
            }
            for operand in inputs {
                let name = operand.name();
                if !meshes.contains_key(name) && !leaves.contains_key(name) {
                    leaves.insert(
                        name.to_owned(),
                        match &operands[name] {
                            Leaf::Table(operand) => resolve(&scene, name, operand, room),
                            Leaf::Imported(selection) => imported.mesh(selection, room),
                        }
                        .with_context(|| format!("operand {name}"))?,
                    );
                }
            }
            // Bevel borrows its input, so it admits the work the input's
            // size needs before copying any of it.
            let mesh = |operand: &vork_scene::libraries::modelling::GeometryOperand| {
                let name = operand.name();
                &meshes.get(name).unwrap_or_else(|| &leaves[name]).0
            };
            let result = match &op {
                Modelling::Boolean(modelling::Boolean { operation, .. }) => {
                    let result = vork_std::modelling::boolean_in(
                        *operation,
                        inputs.iter().map(|operand| (operand, mesh(operand).clone())).collect(),
                        room,
                    )?;
                    let resident = result.admit_resident(room)?;
                    (result, resident)
                }
                Modelling::Bevel(modelling::Bevel {
                    width,
                    segments,
                    angle,
                    ..
                }) => {
                    let input = inputs.last().context("bevel needs an input")?;
                    vork_std::modelling::bevel(mesh(input), input, *width, *segments, *angle, room)
                        .with_context(|| format!("operand {}", input.name()))?
                }
            };
            let _ = cache::write(&path, &result.0, room);
            Ok((identity, result))
        })();
        let result = result.and_then(|(identity, mesh)| {
            match output {
                Output::Load => {
                    let geometry = publication::pack(
                        &mesh.0, identity, &mut document["buffers"], &mut columns, room, &mut packed_charge,
                    )?;
                    document["geometry"][key.as_str()] = geometry;
                }
                Output::Json if bevel => {
                    published.insert(key.clone(), publication::serialize(&mesh.0, room)?);
                }
                Output::Json => document["geometry"][key.as_str()] = mesh.0.geometry(),
                Output::Fragment(..) => {}
            }
            Ok((identity, mesh))
        });
        match result {
            Ok((identity, mesh)) => {
                identities.insert(key.clone(), identity);
                meshes.insert(key, mesh);
            }
            Err(e) => {
                errors.push(format!("geometry {key}: {e:#}"));
                failed.insert(key);
            }
        }
    }
    let mut nodes = scene.nodes.iter().collect::<Vec<_>>();
    while let Some(n) = nodes.pop() {
        nodes.extend(n.children.iter());
        let NodeKind::Mesh {
            geometry,
            materials,
            instances,
            ..
        } = &n.kind
        else {
            continue;
        };
        if !operation_names.contains(geometry) {
            continue;
        }
        let Some((mesh, _charge)) = meshes.get(geometry) else {
            continue;
        };
        let used: BTreeSet<_> = mesh.slots.iter().copied().collect();
        for (slot, name) in materials.iter().enumerate() {
            if !used.contains(&(slot as u32)) {
                continue;
            }
            let Some(mat) = scene.materials.get(name) else {
                continue;
            };
            let mut required = BTreeSet::new();
            for input in mat.inputs.values() {
                // The built-in table samples its images at TEXCOORD_0. A
                // program owns its sampling and chooses its own coordinates.
                if matches!(input, v2::Input::Texture(_))
                    && mat.implementation() == v2::MaterialImplementation::OpenPbr
                {
                    required.insert("TEXCOORD_0".to_owned());
                }
                if let Some(attr) = input.attribute_binding()
                    && !instances
                        .as_ref()
                        .is_some_and(|inst| inst.attributes.contains_key(&attr.attribute))
                {
                    required.insert(attr.attribute.clone());
                }
            }
            for attr in required {
                if !mesh.channels.contains_key(&attr)
                    || mesh
                        .missing
                        .get(&attr)
                        .is_some_and(|s| s.contains(&(slot as u32)))
                {
                    errors.push(format!("geometry {geometry}, node {:?}, material {name}, slot {slot}: missing {attr}; supply the channel on the contributing operand",n.name));
                }
            }
        }
    }
    ensure!(errors.is_empty(), "{}", errors.join("; "));
    if let Output::Fragment(key, finish) = output {
        let (mesh, _) = meshes.get(key).context("missing requested bevel result")?;
        finish(mesh, &budget)?;
    }
    drop(meshes);
    drop(leaves);
    drop(operands);
    drop(imported);
    for (key, bytes) in published {
        document["geometry"][key.as_str()] = serde_json::from_slice(&bytes)?;
    }
    for (id, path) in inline_keys {
        let mesh = document["geometry"]
            .as_object_mut()
            .unwrap()
            .remove(&id)
            .unwrap();
        *document.pointer_mut(&path).unwrap() = mesh;
    }
    Ok(Expansion { files, columns, deferred })
}

/// An outward-wound indexed box centred on the origin.
#[cfg(test)]
pub(crate) fn box_columns(size: [f32; 3]) -> (Vec<[f32; 3]>, Vec<u32>) {
    let positions = (0..8)
        .map(|i| std::array::from_fn(|k| if i & (1 << k) == 0 { -size[k] / 2. } else { size[k] / 2. }))
        .collect();
    let mut indices = vec![];
    for axis in 0..3 {
        let u = 1 << ((axis + 1) % 3);
        let v = 1 << ((axis + 2) % 3);
        for top in [false, true] {
            let o = if top { 1 << axis } else { 0 };
            let (a, b) = if top { (u, v) } else { (v, u) };
            indices.extend([o, o + a, o + a + b, o, o + a + b, o + b]);
        }
    }
    (positions, indices)
}

#[cfg(all(test, vork_private_tests))]
#[path = "modelling_tests.rs"]
mod tests;

pub fn fracture(scene: &Value, options: Value, base: &Path) -> Result<Value> {
    let options: vork_std::modelling::fracture::Options = serde_json::from_value(options)?;
    ensure!(!options.name.trim().is_empty() && !options.name.contains(['.', '/']), "give a nonempty name without . or /");
    let input = options.input.clone();
    with_closed_mesh(scene, &input, base, |mesh| vork_std::modelling::fracture::build(mesh, options))
}

pub fn scatter_volume(scene: &Value, options: Value, base: &Path) -> Result<Value> {
    let options: vork_scene::libraries::geo::ScatterVolumeOptions = serde_json::from_value(options)?;
    ensure!(!options.name.trim().is_empty(), "give a nonempty scatter name");
    with_closed_mesh(scene, &options.geometry, base, |mesh| {
        let points: Vec<[f64; 3]> = vork_std::scatter::volume_points(mesh, options.volume_count, options.seed)?
            .into_iter()
            .map(|p| p.to_array())
            .collect();
        Ok(serde_json::json!({"points": points}))
    })
}

fn with_closed_mesh(scene: &Value, input: &str, base: &Path, f: impl FnOnce(&vork_std::modelling::Mesh) -> Result<Value>) -> Result<Value> {
    let mut doc = vork_std::operation_graph::operand_scene(scene, input);
    crate::expand_standard_geometry(&mut doc, base)?;
    let scene = Scene::parse_value_with_source(doc.clone(), &[], None, || Ok(doc))?;
    let budget = Budget::new(usize::try_from(subdivision::host_budget()).unwrap_or(usize::MAX));
    let operand = load(&scene, input, base, &budget)?;
    let (mesh, _charge) = resolve(&scene, input, &operand, &budget)?;
    f(&mesh)
}
