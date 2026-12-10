//! Recorded solvers. A bundled solver's expanded resources and passes are a
//! read-only view of its record in `simulation.solvers`: admission rebuilds
//! them from the record with the builder `vork sim` ran and compares the whole
//! expanded part exactly, on the typed scene. One check serves every recorded
//! library, and every path into rendering runs it.
use anyhow::{Result, anyhow};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use vork_scene::v2;

/// The solver that owns each expanded resource, by name.
#[derive(Default)]
struct Owned<'a> {
    geometry: HashMap<&'a str, &'a v2::SolverRecord>,
    programs: HashMap<&'a str, &'a v2::SolverRecord>,
    materials: HashMap<&'a str, &'a v2::SolverRecord>,
    buffers: HashMap<&'a str, &'a v2::SolverRecord>,
    nodes: HashMap<String, &'a v2::SolverRecord>,
    /// Materials running a callback program, whose controls stay authored.
    callbacks: HashSet<&'a str>,
    /// Indices of the repeats the solvers declare.
    repeats: HashSet<usize>,
}

fn solver_name(record: &v2::SolverRecord) -> &str {
    record.options.get("name").and_then(Value::as_str).unwrap_or("<unnamed>")
}

/// Every refusal names the way back: run the builder again.
fn refusal(library: &str, problem: impl std::fmt::Display) -> anyhow::Error {
    let command = library.replace('/', " ");
    anyhow!("{problem}; the expanded solver is read-only. Make request.json with this scene as `scene` and the solver's recorded `options` from `simulation.solvers` (or new options) as `options`. Run `vork {command} request.json --output reply.json` to regenerate the solver, then use `scene` from reply.json")
}

fn look_hint(library: &str, name: &str) -> Option<String> {
    let look = vork_std::sim::library_by_id(library)?.look_override?;
    Some(format!(
        ". To change the look, bind your own {} to node {name}{}'s `materials`",
        look.material_kind, look.node_suffix
    ))
}

fn show(value: Option<&Value>) -> String {
    let Some(value) = value else { return "absent".into() };
    // Typed values hold f32; a whole number reads as written.
    if let Some(x) = value.as_f64().filter(|x| x.fract() == 0. && x.abs() < 9e15 && !value.is_u64() && !value.is_i64()) {
        return format!("{}", x as i64);
    }
    let text = value.to_string();
    if text.chars().count() <= 48 { text } else { format!("{}…", text.chars().take(48).collect::<String>()) }
}

/// The first place two values differ, as a field path, the found value and the
/// rebuilt one. Numbers compare by value, whatever their spelling.
fn difference(found: &Value, expected: &Value) -> Option<(String, String, String)> {
    match (found, expected) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            keys.into_iter().find_map(|key| match (a.get(key), b.get(key)) {
                (Some(x), Some(y)) => difference(x, y).map(|(path, f, e)| (format!(".{key}{path}"), f, e)),
                (x, y) => Some((format!(".{key}"), show(x), show(y))),
            })
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some((String::new(), format!("{} entries", a.len()), format!("{} entries", b.len())));
            }
            a.iter().zip(b).enumerate()
                .find_map(|(i, (x, y))| difference(x, y).map(|(path, f, e)| (format!("[{i}]{path}"), f, e)))
        }
        // Equal spellings first: parsing every number twice dominates otherwise.
        (Value::Number(a), Value::Number(b)) if crate::json_eq::same_number(a, b) => None,
        _ if found == expected => None,
        _ => Some((String::new(), show(Some(found)), show(Some(expected)))),
    }
}

/// Two typed materials written as JSON, where a typed comparison found them
/// different: the first differing field. Their numbers are single precision,
/// shown exactly.
fn typed_difference(found: &impl serde::Serialize, expected: &impl serde::Serialize) -> (String, String, String) {
    fn exact(value: &mut Value) {
        match value {
            Value::Number(n) if !n.is_u64() && !n.is_i64() => {
                if let Some(x) = n.as_f64().and_then(|x| serde_json::Number::from_f64(x as f32 as f64)) { *n = x; }
            }
            Value::Array(items) => items.iter_mut().for_each(exact),
            Value::Object(fields) => fields.values_mut().for_each(exact),
            _ => {}
        }
    }
    let [mut found, mut expected] = [serde_json::to_value(found), serde_json::to_value(expected)].map(Result::unwrap_or_default);
    exact(&mut found);
    exact(&mut expected);
    difference(&found, &expected).unwrap_or_default()
}

/// A decoded buffer against a rebuilt one, without writing either as JSON:
/// the descriptor fields in name order, then the words installation uploads
/// for it against the rebuilt rows' words. Inline and file-backed rows
/// can carry the same values. Check the descriptor before reading the rows.
fn buffer_difference(found: &v2::Buffer, expected: &vork_std::sim::Buffer, words: impl FnOnce() -> Result<Arc<Vec<u32>>>)
    -> Result<Option<(String, String, String)>> {
    fn show<T: serde::Serialize>(value: &Option<T>) -> String {
        value.as_ref().map_or("absent".into(), |value| serde_json::to_string(value).unwrap_or_default())
    }
    let field = |name: &str, found: String, expected: String| Ok(Some((format!(".{name}"), found, expected)));
    let external = found.file.is_some() && expected.rows.is_some();
    if let Some(count) = found.count {
        let expected_count = expected.rows.as_ref().filter(|_| external).map(|rows| rows.len());
        if expected_count != Some(count as usize) {
            return field("count", count.to_string(), show(&expected_count));
        }
    }
    if found.dims != expected.dims {
        return field("dims", show(&found.dims), show(&expected.dims));
    }
    if found.file.is_some() && !external {
        return field("file", show(&found.file), "absent".into());
    }
    if found.grid.is_some() {
        return field("grid", show(&found.grid), "absent".into());
    }
    if found.offset != 0 && !external {
        return field("offset", found.offset.to_string(), "absent".into());
    }
    if found.element_type != expected.element_type {
        return field("type", show(&Some(found.element_type)), show(&Some(expected.element_type)));
    }
    let has_rows = found.data.is_some() || external;
    if has_rows != expected.rows.is_some() {
        return field("data", if has_rows { "rows" } else { "absent" }.into(),
            if expected.rows.is_some() { "rows" } else { "absent" }.into());
    }
    Ok(words_difference(found.element_type, &words()?, expected).map(|(path, f, e)| (format!(".data{path}"), f, e)))
}

/// Uploaded words against a rebuilt buffer's rows, or its zero cells: the
/// first differing row, as numbers.
fn words_difference(kind: v2::BufferType, found: &[u32], expected: &vork_std::sim::Buffer) -> Option<(String, String, String)> {
    use vork_std::sim::Number;
    let width = kind.width();
    let rows = found.len() / width;
    let cells = || expected.dims.map_or(0, |dims| dims.iter().map(|&d| d as usize).product());
    let (count, rebuilt) = match &expected.rows {
        Some(rebuilt) if rebuilt.width == width => (rebuilt.len(), Some(rebuilt)),
        Some(rebuilt) => return Some((String::new(), format!("rows of {width}"), format!("rows of {}", rebuilt.width))),
        None => (cells(), None),
    };
    if rows != count || found.len() % width != 0 {
        return Some((String::new(), format!("{rows} entries"), format!("{count} entries")));
    }
    let first_diff = match rebuilt {
        None => found.iter().position(|&w| w != 0),
        Some(rebuilt) => match (kind, &rebuilt.values) {
            (k, vork_std::sim::Values::Float(vals)) if k.is_float() => found
                .iter()
                .zip(vals.iter())
                .position(|(&w, &x)| {
                    let f = x as f32;
                    !f.is_finite() || f.to_bits() != w
                }),
            (k, vork_std::sim::Values::Whole(vals)) if k.is_float() => found
                .iter()
                .zip(vals.iter())
                .position(|(&w, &x)| {
                    let f = x as f64 as f32;
                    !f.is_finite() || f.to_bits() != w
                }),
            (
                v2::BufferType::U32 | v2::BufferType::Uvec2 | v2::BufferType::Uvec3 | v2::BufferType::Uvec4,
                vork_std::sim::Values::Whole(vals),
            ) => found
                .iter()
                .zip(vals.iter())
                .position(|(&w, &x)| x > u64::from(u32::MAX) || (x as u32) != w),
            _ => (0..found.len()).find(|&i| {
                let expected = kind.word(match rebuilt.number(i) {
                    Number::Whole(x) => v2::RowNumber::Unsigned(x),
                    Number::Float(x) => v2::RowNumber::Float(x),
                }).ok();
                Some(found[i]) != expected
            }),
        },
    };
    let row = first_diff? / width;
    let number = |word: u32| match kind {
        kind if kind.is_float() => f32::from_bits(word).to_string(),
        v2::BufferType::I32 | v2::BufferType::Ivec2 | v2::BufferType::Ivec3 | v2::BufferType::Ivec4 => (word as i32).to_string(),
        _ => word.to_string(),
    };
    let numbers: Vec<String> = found[row * width..(row + 1) * width].iter().copied().map(number).collect();
    let found = if width == 1 { numbers[0].clone() } else { format!("[{}]", numbers.join(",")) };
    let rebuilt = rebuilt.map_or_else(|| if width == 1 { "0".into() } else { format!("[{}]", vec!["0"; width].join(",")) },
        |rebuilt| rebuilt.row_json(row).to_string());
    Some((format!("[{row}]"), found, rebuilt))
}

/// A decoded program instance against a rebuilt one. Decoding resolves the
/// named program into its source; the rebuilt names it.
fn program_difference(scene: &v2::Scene, found: &v2::Program, expected: &Value) -> Result<Option<(String, String, String)>> {
    let expected: v2::Program = serde_json::from_value(expected.clone())?;
    let target = expected.program.as_deref();
    let origin = found.bundled_compute.as_deref().or(found.callback_origin.as_deref());
    let field = |name: &str, found: String, expected: String| Some((format!(".{name}"), found, expected));
    if origin != target {
        return Ok(field("program", show(origin.map(Value::from).as_ref()), show(target.map(Value::from).as_ref())));
    }
    if found.stop_output != expected.stop_output {
        let (f, e) = (serde_json::to_value(found.stop_output.as_ref())?, serde_json::to_value(expected.stop_output.as_ref())?);
        return Ok(field("stop_output", show(Some(&f)), show(Some(&e))));
    }
    if found.sim_callback != expected.sim_callback {
        let (f, e) = (serde_json::to_value(found.sim_callback)?, serde_json::to_value(expected.sim_callback)?);
        return Ok(field("sim_callback", show(Some(&f)), show(Some(&e))));
    }
    if found.schedule != expected.schedule {
        let (f, e) = (serde_json::to_value(found.schedule)?, serde_json::to_value(expected.schedule)?);
        return Ok(field("schedule", show(Some(&f)), show(Some(&e))));
    }
    if found.dispatch.map(v2::ComputeDispatch::threads) != expected.dispatch.map(v2::ComputeDispatch::threads) {
        let (f, e) = (serde_json::to_value(found.dispatch)?, serde_json::to_value(expected.dispatch)?);
        return Ok(field("dispatch", show(Some(&f)), show(Some(&e))));
    }
    let Some(target) = target else {
        if found.source != expected.source || found.file != expected.file {
            return Ok(field("source", "different".into(), "the current generated solver program".into()));
        }
        return Ok(None);
    };
    // What decoding the rebuilt instance would resolve it to.
    let resolved = match vork_scene::libraries::compute_program(target) {
        Some(source) => (Some(source), None, None),
        None => match scene.programs.get(target).filter(|template| template.bundled_compute.is_none() && template.callback_origin.is_none()) {
            Some(template) => (template.source.as_deref(), template.file.as_deref(), template.source_origin.as_deref()),
            None => return Ok(field("program", show(Some(&target.into())), "a bundled or scene program".into())),
        },
    };
    if (found.source.as_deref(), found.file.as_deref(), found.source_origin.as_deref()) != resolved {
        return Ok(field("source", "edited".into(), format!("the source of {target}")));
    }
    Ok(None)
}

/// Whether a part's material runs a simulation callback program. Following
/// the callback contract, its own inputs are the program's controls: authored
/// and animated like any material input. Its `__vork_sim_` bindings are the
/// solver's.
fn callback(part: &vork_std::sim::Part, material: &Value) -> bool {
    material["program"].as_str()
        .and_then(|program| part.tables.get("programs")?.get(program))
        .is_some_and(|program| program.get("sim_callback").is_some())
}

fn is_control(input: &str) -> bool {
    !input.starts_with("__vork_sim_")
}

fn without_controls(material: &v2::Material) -> v2::Material {
    let mut material = material.clone();
    material.inputs.retain(|input, _| !is_control(input));
    material
}

/// Admit every recorded solver and the scene's use of its expansion. This is
/// the one admission entry: document decoding runs it to refuse early, and
/// installation runs it on the scene it installs, so a typed install or a
/// session edit cannot dispatch a solver that differs from its record. It
/// runs before any device work and allocates by record size only; without a
/// record it costs one look at each program.
///
/// Admission resolves each buffer's words once, as installation uploads
/// them (during an identified export, the words captured with the export's
/// snapshot), and returns them: the solvers' own buffers, compared with the
/// rebuild, and the buffers the rebuild took as input, such as a fixed
/// collider's geometry. Installation uploads exactly these words for them.
pub(crate) fn admit(scene: &v2::Scene, base: &Path) -> Result<Admitted> {
    let records = scene.simulation.as_ref().map_or(&[][..], |sim| sim.solvers.as_slice());
    let mut owned = Owned::default();
    if records.is_empty() {
        unrecorded_kernels(scene, &owned)?;
        return Ok(Admitted::default());
    }
    let mut names = HashSet::new();
    for record in records {
        let name = solver_name(record);
        if !names.insert(name) {
            return Err(refusal(&record.library, format!("simulation.solvers records solver {name} more than once; keep one record per solver")));
        }
    }
    for lib in vork_std::sim::LIBRARIES {
        let matching: Vec<&v2::SolverRecord> = records
            .iter()
            .filter(|record| record.library == lib.library)
            .collect();
        if !matching.is_empty() {
            (lib.validate_records)(&matching).map_err(|error| refusal(lib.library, error))?;
        }
    }
    let read = std::cell::RefCell::new(BTreeMap::<String,Arc<Vec<u32>>>::new());
    let mut simulated_visuals = BTreeMap::<String, BTreeMap<String, vork_std::sim::SimulatedVisual>>::new();
    let words = |name: &str| -> Result<Arc<Vec<u32>>> {
        if let Some(words) = read.borrow().get(name) {
            return Ok(words.clone());
        }
        let words = crate::buffers::AttributeData::decode_for_scene(scene, name, base)?.words.shared();
        read.borrow_mut().insert(name.to_owned(), words.clone());
        Ok(words)
    };
    let mut nodes = Vec::new();
    let mut collider_column_budgets = BTreeMap::new();
    for record in records {
        let library = record.library.as_str();
        let label = format!("solver {} ({library})", solver_name(record));
        let part = vork_std::sim::regenerate(record, scene, &words, base)
            .map_err(|error| refusal(library, format!("{label}: its record no longer builds: {error:#}")))?;
        if let Some((buffer, budget)) = &part.collider_column_budget {
            collider_column_budgets.insert(buffer.clone(), *budget);
        }
        if let Some((asset, _)) = &part.simulated_asset {
            simulated_visuals.entry(asset.clone()).or_default().extend(part.simulated_visuals.clone());
        }
        if let Some(geometry) = part.tables.get("geometry").into_iter().flatten().find_map(|(key, value)| {
            (value.get("tile_grid").is_some()
                && scene.geometry.get(key).is_some_and(|shape| shape.take.is_some()))
                .then_some(key)
        }) {
            return Err(anyhow!("{label}: geometry {geometry}.take binds playback while the live solver still owns it. In the playback copy, remove simulation and its scheduled programs and materials, and remove geometry {geometry}.tile_grid. Keep the volume take binding. See `vork help take`"));
        }
        let repeats = compare(scene, &part, &words, library).map_err(|problem| refusal(library, format!(
            "{label}: {problem}. The scene may have been saved by an older vork build or the generated solver may have been edited"
        )))?;
        owned.repeats.extend(repeats);
        claim(&mut owned, record, &part, scene)?;
        nodes.extend(part.nodes.into_iter().map(|node| (node, record)));
    }
    for (node, record) in &nodes {
        let key = node["name"].as_str().unwrap_or_default();
        if let Some(other) = owned.nodes.insert(key.to_owned(), record) {
            return Err(refusal(&record.library, format!("solvers {} and {} both build node {key}; rename one", solver_name(other), solver_name(record))));
        }
    }
    compare_nodes(scene, &nodes)?;
    let mut ownership = ownership(&owned);
    ownership.collider_column_budgets = collider_column_budgets;
    used_read_only(scene, &owned, &ownership)?;
    Ok(Admitted { words: read.into_inner(), simulated_visuals, ownership })
}

/// Buffer words admission resolved, by buffer name.
#[derive(Clone,Debug,Default)]
pub(crate) struct Admitted {
    pub(crate) words:BTreeMap<String,Arc<Vec<u32>>>,
    /// What the recorded solvers own; the scene that installs carries it.
    pub(crate) ownership: v2::SolverOwnership,
    pub(crate) simulated_visuals: BTreeMap<String, BTreeMap<String, vork_std::sim::SimulatedVisual>>,
}

/// Record what a solver owns. Two solvers never build the same resource.
fn claim<'a>(owned: &mut Owned<'a>, record: &'a v2::SolverRecord, part: &vork_std::sim::Part, scene: &'a v2::Scene) -> Result<()> {
    let take = |kind: &str, set: &mut HashMap<&'a str, &'a v2::SolverRecord>, key: &'a str| match set.insert(key, record) {
        Some(other) => Err(refusal(&record.library, format!("solvers {} and {} both build {kind} {key}; rename one", solver_name(other), solver_name(record)))),
        None => Ok(()),
    };
    // Keys borrow the scene's names: every part resource was found in the scene.
    for key in part.buffers.keys() {
        take("buffers", &mut owned.buffers, scene.buffers.get_key_value(key).unwrap().0)?;
    }
    for key in part.tables.get("geometry").into_iter().flat_map(|table| table.keys()) {
        take("geometry", &mut owned.geometry, scene.geometry.get_key_value(key).unwrap().0)?;
    }
    for key in part.tables.get("programs").into_iter().flat_map(|table| table.keys()) {
        take("programs", &mut owned.programs, scene.programs.get_key_value(key).unwrap().0)?;
    }
    for (key, material) in part.tables.get("materials").into_iter().flatten() {
        let key = scene.materials.get_key_value(key).unwrap().0;
        take("materials", &mut owned.materials, key)?;
        if callback(part, material) {
            owned.callbacks.insert(key);
        }
    }
    Ok(())
}

/// The scene holds exactly the part's resources, its passes as one run in
/// each simulation list, and its repeats, on the part's clock. Returns the
/// indices of the solver's repeats.
fn compare(scene: &v2::Scene, part: &vork_std::sim::Part, words: vork_std::sim::BufferWords, library: &str) -> Result<Vec<usize>, String> {
    let error = |kind: &str, key: &str, (path, found, expected): (String, String, String)| {
        let mut problem = if kind == "programs" && path == ".source" {
            format!("programs {key}.source differs from {expected}")
        } else {
            format!("{kind} {key}{path} is {found} where the record builds {expected}")
        };
        let look_resource = matches!(kind, "materials" | "programs")
            && vork_std::sim::library_by_id(library)
                .and_then(|lib| lib.look_override)
                .is_some_and(|look| key.strip_prefix(&part.name) == Some(look.resource_suffix));
        if look_resource && let Some(hint) = look_hint(library, &part.name) {
            problem.push_str(&hint);
        }
        problem
    };
    for (key, expected) in &part.buffers {
        let found = scene.buffers.get(key).ok_or_else(|| format!("buffers {key} is missing"))?;
        if let Some(different) = buffer_difference(found, expected, || words(key)).map_err(|e| format!("buffers {key}: {e:#}"))? {
            return Err(error("buffers", key, different));
        }
    }
    // Tables in name order: materials, then programs.
    for (key, expected) in part.tables.get("materials").into_iter().flatten() {
        let found = scene.materials.get(key).ok_or_else(|| format!("materials {key} is missing"))?;
        let rebuilt: v2::Material = serde_json::from_value(expected.clone()).map_err(|e| format!("materials {key}: {e}"))?;
        let (found, rebuilt) = if callback(part, expected) {
            (std::borrow::Cow::Owned(without_controls(found)), without_controls(&rebuilt))
        } else {
            (std::borrow::Cow::Borrowed(found), rebuilt)
        };
        if *found != rebuilt {
            return Err(error("materials", key, typed_difference(&*found, &rebuilt)));
        }
    }
    for (key, expected) in part.tables.get("programs").into_iter().flatten() {
        let found = scene.programs.get(key).ok_or_else(|| format!("programs {key} is missing"))?;
        if let Some(different) = program_difference(scene, found, expected).map_err(|e| format!("programs {key}: {e:#}"))? {
            return Err(error("programs", key, different));
        }
    }
    for (key, expected) in part.tables.get("geometry").into_iter().flatten() {
        let found = scene.geometry.get(key).ok_or_else(|| format!("geometry {key} is missing"))?;
        let rebuilt: v2::Geometry = serde_json::from_value(expected.clone()).map_err(|e|format!("geometry {key}: {e}"))?;
        if serde_json::to_value(found).map_err(|e| e.to_string())? != serde_json::to_value(&rebuilt).map_err(|e| e.to_string())? {
            return Err(error("geometry",key,typed_difference(found,&rebuilt)));
        }
    }
    if let Some(kind) = part.tables.keys().find(|kind| !matches!(kind.as_str(), "programs" | "materials" | "geometry")) {
        return Err(format!("the record builds {kind}, which admission does not compare"));
    }
    let sim = scene.simulation.as_ref().ok_or("the scene has no simulation")?;
    if serde_json::from_value::<vork_time::Clock>(part.dt.clone()).map_err(|e| e.to_string())?.exact() != sim.dt.exact() {
        return Err(format!("simulation.dt differs from the record's dt {}", part.dt));
    }
    if part.seed.as_u64() != Some(sim.seed.into()) {
        return Err(format!("simulation.seed differs from the record's seed {}", part.seed));
    }
    // A pass belongs to the solver in every list it could appear in: its
    // occurrences in each list are exactly that list's run.
    let passes: HashSet<&str> = part.init.iter().chain(&part.steps).map(String::as_str).collect();
    let state: HashSet<&str> = part.state.iter().map(String::as_str).collect();
    let mut first_step = 0;
    for ((key, expected), list) in part.lists().into_iter().zip([&sim.state, &sim.init, &sim.steps]) {
        let ours = if key == "state" { &state } else { &passes };
        let found: Vec<usize> = list.iter().enumerate().filter(|(_, entry)| ours.contains(entry.as_str())).map(|(i, _)| i).collect();
        let contiguous = found.first().zip(found.last()).is_none_or(|(first, last)| last - first + 1 == found.len());
        if !contiguous || !found.iter().map(|&i| &list[i]).eq(expected.iter()) {
            return Err(match expected.first() {
                Some(first) => format!("simulation.{key} must hold the solver's {} entries, from {first}, once and in order", expected.len()),
                None => format!("simulation.{key} runs solver pass {}, which the record does not run there", list[found[0]]),
            });
        }
        if key == "steps" { first_step = found.first().copied().unwrap_or(0); }
    }
    // The repeats over the solver's steps are its own, offset to its first step.
    let block = first_step..first_step + part.steps.len();
    let authored: Vec<usize> = sim.repeats.iter().enumerate()
        .filter(|(_, repeat)| repeat.start < block.end && block.start < repeat.end).map(|(i, _)| i).collect();
    if authored.len() != part.repeats.len() {
        return Err(format!("simulation.repeats over its steps must be the {} the record builds", part.repeats.len()));
    }
    for (&index, expected) in authored.iter().zip(&part.repeats) {
        let mut expected = expected.clone();
        for field in ["start", "end"] {
            expected[field] = (expected[field].as_u64().unwrap_or(0) + first_step as u64).into();
        }
        let found = serde_json::to_value(&sim.repeats[index]).map_err(|e| e.to_string())?;
        let expected = serde_json::from_value::<v2::SimulationRepeat>(expected).and_then(serde_json::to_value).map_err(|e| e.to_string())?;
        if let Some((path, found, expected)) = difference(&found, &expected) {
            return Err(format!("simulation.repeats{path} is {found} where the record builds {expected}"));
        }
    }
    Ok(authored)
}

/// Each solver node is one top-level node equal to the rebuilt one.
fn compare_nodes(scene: &v2::Scene, nodes: &[(Value, &v2::SolverRecord)]) -> Result<()> {
    if nodes.is_empty() { return Ok(()); }
    let wanted: HashMap<&str, usize> = nodes.iter().enumerate().map(|(i, (node, _))| (node["name"].as_str().unwrap_or_default(), i)).collect();
    let mut found: Vec<(usize, Option<&v2::Node>)> = vec![(0, None); nodes.len()];
    fn visit<'a>(list: &'a [v2::Node], top: bool, wanted: &HashMap<&str, usize>, found: &mut [(usize, Option<&'a v2::Node>)]) {
        for node in list {
            if let Some(&i) = wanted.get(node.name.as_str()) {
                found[i].0 += 1;
                if top { found[i].1.get_or_insert(node); }
            }
            visit(&node.children, false, wanted, found);
        }
    }
    visit(&scene.nodes, true, &wanted, &mut found);
    for ((expected, record), (count, node)) in nodes.iter().zip(found) {
        let key = expected["name"].as_str().unwrap_or_default();
        let label = format!("solver {} ({})", solver_name(record), record.library);
        let problem = match node {
            None if count == 0 => format!("node {key} is missing"),
            Some(_) if count == 1 => {
                let node = node.unwrap();
                let found = serde_json::to_value(node)?;
                let mut rebuilt = serde_json::from_value::<v2::Node>(expected.clone()).and_then(serde_json::to_value)?;
                // Pure render-side look metadata (light linking, visibility,
                // object ID, mattes) is independent of simulated state,
                // geometry, instances and transforms; libraries may also opt in
                // to additional authored fields (such as materials or placement).
                if let (Some(rebuilt_obj), Some(found_obj)) = (rebuilt.as_object_mut(), found.as_object()) {
                    let extra = vork_std::sim::library_by_id(&record.library)
                        .and_then(|lib| lib.look_override)
                        .map_or(&[][..], |look| look.authored_node_fields);
                    for &field in vork_std::sim::NODE_LOOK_FIELDS.iter().chain(extra) {
                        match found_obj.get(field) {
                            Some(value) => { rebuilt_obj.insert(field.into(), value.clone()); }
                            None => { rebuilt_obj.remove(field); }
                        }
                    }
                }
                match difference(&found, &rebuilt) {
                    None => continue,
                    Some((path, found, expected)) => format!("node {key}{path} is {found} where the record builds {expected}"),
                }
            }
            _ => format!("node {key} must be one top-level node"),
        };
        let mut error = refusal(&record.library, format!("{label}: {problem}"));
        if let Some(hint) = look_hint(&record.library, solver_name(record)) {
            error = anyhow!("{error}{hint}");
        }
        return Err(error);
    }
    Ok(())
}

/// No program outside a record runs a recorded library's kernels.
fn unrecorded_kernels(scene: &v2::Scene, owned: &Owned) -> Result<()> {
    for (name, program) in &scene.programs {
        let Some(unit) = program.bundled_compute.as_deref() else { continue };
        let library = vork_std::sim::LIBRARIES.iter()
            .filter(|lib| !lib.allow_unrecorded_kernels)
            .map(|lib| lib.library)
            .find(|library| unit.strip_prefix(library).is_some_and(|rest| rest.starts_with('_')));
        if let Some(library) = library.filter(|_| !owned.programs.contains_key(name.as_str())) {
            return Err(refusal(library, format!("program {name} runs {unit}, which no solver record in simulation.solvers builds")));
        }
    }
    Ok(())
}

/// The solver resources other passes may only read.
fn ownership(owned: &Owned) -> v2::SolverOwnership {
    v2::SolverOwnership {
        buffers: owned.buffers.keys().map(|name| name.to_string()).collect(),
        programs: owned.programs.keys().map(|name| name.to_string()).collect(),
        collider_column_budgets: BTreeMap::new(),
        solver_materials: owned.materials.iter()
            .map(|(&name, record)| (name.to_owned(), solver_name(record).to_owned()))
            .collect(),
    }
}

/// Outside its record a solver is only read: no other pass runs a recorded
/// library's kernels or the solver's programs or writes its buffers, no other
/// repeat grows its buffers, and no track or take changes them. Other passes
/// bind the solver's buffers read-only; a callback's role slots stay writes.
fn used_read_only(scene: &v2::Scene, owned: &Owned, ownership: &v2::SolverOwnership) -> Result<()> {
    unrecorded_kernels(scene, owned)?;
    for (name, material, _) in scene.compute_materials() {
        if owned.materials.contains_key(name.as_str()) { continue; }
        if let Some(record) = owned.programs.get(material.program.as_str()) {
            return Err(refusal(&record.library, format!("material {name} runs solver program {}, which its record does not build", material.program)));
        }
        // Every binding: a read of one solver buffer may precede a write of another.
        if let Some((alias, bound, record)) = material.buffer_inputs().find_map(|(alias, bound)| {
            let record = owned.buffers.get(bound.as_str())?;
            scene.compute_binding_writable_under(ownership, &material.program, bound).then_some((alias, bound, record))
        }) {
            return Err(refusal(&record.library, format!("compute pass {name} can write solver buffer {bound} as {alias}; bind a copy")));
        }
    }
    let sim = scene.simulation.as_ref().expect("recorded solvers live in simulation");
    for (index, repeat) in sim.repeats.iter().enumerate().filter(|(index, _)| !owned.repeats.contains(index)) {
        let grown = repeat.grow.iter().flat_map(|grow| &grow.buffers);
        if let Some((buffer, record)) = grown.clone().find_map(|buffer| Some((buffer, owned.buffers.get(buffer.as_str())?))) {
            return Err(refusal(&record.library, format!("simulation.repeats[{index}] grows solver buffer {buffer}; only the solver's own repeat grows its buffers")));
        }
    }
    if let Some((buffer, record)) = scene.take_destinations().iter().find_map(|buffer| Some((buffer, owned.buffers.get(buffer.as_str())?))) {
        return Err(refusal(&record.library, format!("take playback writes solver buffer {buffer}")));
    }
    for (_, target) in scene.resolved_tracks()? {
        let (animated, record) = match &target {
            v2::TrackTarget::Material { material, input } if owned.materials.contains_key(material.as_str())
                && !(owned.callbacks.contains(material.as_str()) && is_control(input)) =>
                (format!("materials.{material}.inputs.{input}"), owned.materials[material.as_str()]),
            v2::TrackTarget::Node { node, .. } if owned.nodes.contains_key(node.as_str()) => (format!("node {node}"), owned.nodes[node.as_str()]),
            _ => continue,
        };
        return Err(refusal(&record.library, format!("an animation track changes solver {animated}")));
    }
    Ok(())
}

/// Nodes recorded solvers bake as fixed collision triangles.
pub(crate) fn fixed_nodes(scene: &v2::Scene) -> HashSet<String> {
    scene.simulation.iter().flat_map(|sim| &sim.solvers).flat_map(vork_std::sim::fixed_nodes).collect()
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use vork_scene::v2;

    #[test]
    fn audit_solver_rows_report_exact_difference() {
        let found = serde_json::from_str("[[9007199254740993]]").unwrap();
        let expected = serde_json::from_str("[[9007199254740992.0]]").unwrap();
        assert_eq!(super::difference(&found, &expected).unwrap().0, "[0][0]");
    }

    fn floor_scene() -> Value {
        json!({"version":2,
            "geometry":{
                "floor":{"attributes":{"POSITION":{"type":"vec3","data":[[-1,0,-1],[-1,0,1],[1,0,1],[1,0,-1]]}},
                    "indices":{"type":"u32","data":[0,1,2,0,2,3]}},
                "box":{"attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}},
            "nodes":[{"type":"mesh","name":"floor","geometry":"floor"}]})
    }

    fn options() -> Value {
        json!({"name":"rig","body":[{"geometry":"box","shape":{"type":"box","size":[0.5,0.5,0.5]},"translation":[0.5,0.25,0]}],
            "collider":[{"node":"floor","shape":{"type":"triangle_mesh"}}]})
    }

    fn expand(scene: Value, options: Value) -> Value {
        let request = json!({"scene":scene,"options":options}).to_string();
        vork_std::sim::evaluate("rigid", &request).unwrap()["scene"].take()
    }

    /// One box over a two-triangle floor, as `vork sim rigid` writes it.
    fn solver() -> Value {
        expand(floor_scene(), options())
    }

    fn admit(scene: &Value) -> anyhow::Result<()> {
        let bytes = serde_json::to_vec(scene).unwrap();
        crate::decode_scene_document(&bytes, std::path::Path::new("scene.json")).map(drop)
    }

    #[track_caller]
    fn refused(scene: &Value, diagnostic: &str) {
        let error = format!("{:#}", admit(scene).expect_err(diagnostic));
        assert!(error.contains(diagnostic), "{error}");
        assert!(error.contains("`vork sim rigid request.json --output reply.json`"), "{error}");
        assert!(error.contains("to regenerate the solver"), "{error}");
    }

    #[test]
    fn soft_contact_refusal_names_every_body_and_solver() {
        for count in [2, 5] {
            let records: Vec<_> = (0..count).map(|i| json!({
                "library": "sim/soft", "options": {"name": format!("jelly{i}"), "body": format!("cube{i}")}
            })).collect();
            let mut scene = solver();
            scene["simulation"]["solvers"] = json!(records);
            let message = format!("{:#}", admit(&scene).unwrap_err());
            assert!(message.contains("soft-to-soft contact is unsupported"), "{message}");
            for i in 0..count {
                assert!(message.contains(&format!("cube{i} (jelly{i})")), "{message}");
            }
        }
    }

    #[test]
    fn builder_output_is_admitted_and_records_its_options() {
        let scene = solver();
        admit(&scene).unwrap();
        let mut recorded = options();
        recorded["name"] = "rig".into();
        assert_eq!(scene["simulation"]["solvers"], json!([{"library":"sim/rigid","options":recorded}]));
    }

    #[test]
    fn tiled_volume_directory_keeps_rigid_attempt_columns() {
        let mut scene = typed(&solver());
        let keys = "rig_patch_kind".to_owned();
        let count = "rig_deferred".to_owned();
        let scratch = scene.attempt_scratch().unwrap();
        assert!(scratch.contains(&keys) && scratch.contains(&count));

        scene.geometry.insert("volume".into(), v2::Geometry {
            topology: v2::Topology::Volume,
            tile_grid: Some(v2::TileGrid {
                dimensions: [8, 8, 8],
                domain_size: None,
                keys: keys.clone(),
                count: count.clone(),
                ambient_kelvin: None,
            }),
            ..Default::default()
        });
        let mut expected = scratch;
        expected.remove(&keys);
        expected.remove(&count);
        assert_eq!(scene.attempt_scratch().unwrap(), expected);
    }

    /// Audit 207 item 1: a track on a query input changed what admission checked.
    #[test]
    fn animation_on_a_solver_pass_is_refused() {
        let mut scene = solver();
        scene["animation"] = json!([{"tracks":[{"path":["materials","rig_query_0","inputs","mesh_count"],"keys":[[0,1],[1,0]]}]}]);
        refused(&scene, "an animation track changes solver materials.rig_query_0.inputs.mesh_count");
    }

    /// Audit 207 item 2: a second sampler starting at the floor's second triangle.
    #[test]
    fn a_second_sampler_is_refused() {
        let base = solver();
        let first = base["materials"]["rig_sample_0"]["inputs"]["body"].as_u64().unwrap();
        assert_eq!(base["programs"]["rig_sample_0"]["dispatch"], 2, "the floor owns two triangle rows");
        // A name under the solver's prefix gains nothing.
        for name in ["rig_sample_9", "intruder"] {
            let mut scene = base.clone();
            scene["programs"][name] = scene["programs"]["rig_sample_0"].clone();
            scene["programs"][name]["dispatch"] = json!(1);
            scene["materials"][name] = scene["materials"]["rig_sample_0"].clone();
            scene["materials"][name]["program"] = json!(name);
            scene["materials"][name]["inputs"]["body"] = json!(first + 1);
            scene["simulation"]["init"].as_array_mut().unwrap().push(json!(name));
            refused(&scene, &format!("program {name} runs sim/rigid_sample_collider, which no solver record in simulation.solvers builds"));
        }
    }

    /// Audit 207 item 3: a sort over two groups broke the single-group contract.
    #[test]
    fn a_changed_sort_dispatch_is_refused() {
        let mut scene = solver();
        scene["programs"]["rig_sort_bounds"]["dispatch"] = json!(128);
        refused(&scene, "programs rig_sort_bounds.dispatch is 128 where the record builds 64");
        let mut scene = solver();
        scene["materials"]["rig_pair_offsets"]["inputs"]["lanes"] = json!(128);
        refused(&scene, "materials rig_pair_offsets.inputs.lanes is 128 where the record builds 64");
    }

    /// Audit 207 item 6: an oversized sampler dispatch reserved host memory by
    /// its size. The comparison reads only authored values.
    #[test]
    fn an_oversized_sampler_dispatch_is_refused_without_allocating() {
        let mut scene = solver();
        scene["programs"]["rig_sample_0"]["dispatch"] = json!(u32::MAX);
        refused(&scene, "programs rig_sample_0.dispatch is 4294967295 where the record builds 2");
    }

    #[test]
    fn bundled_rigid_passes_need_a_record() {
        let mut scene = solver();
        scene["simulation"].as_object_mut().unwrap().remove("solvers");
        refused(&scene, "which no solver record in simulation.solvers builds");
    }

    #[test]
    fn derived_columns_and_schedule_are_compared_with_the_rebuild() {
        let base = solver();
        let start = base["buffers"]["rig_mesh_start"]["data"][0].as_u64().unwrap() as usize;
        assert_eq!(base["buffers"]["rig_mesh_escape"]["data"], json!([start + 3, start + 2, start + 3]));
        // Audit 202: the left leaf escaping to the mesh end skipped the right triangle.
        let mut scene = base.clone();
        scene["buffers"]["rig_mesh_escape"]["data"][start + 1] = json!(start + 3);
        refused(&scene, &format!("buffers rig_mesh_escape.data[{}] is {} where the record builds {}", start + 1, start + 3, start + 2));
        let mut scene = base.clone();
        scene["materials"]["rig_sort_bounds"]["inputs"]["body_count"] = json!(2147483648_u64);
        refused(&scene, "materials rig_sort_bounds.inputs.body_count is 2147483648 where the record builds 1");
        let mut scene = base.clone();
        scene["buffers"]["rig_mesh_leaf"]["data"] = json!([0]);
        refused(&scene, "buffers rig_mesh_leaf.data is 1 entries where the record builds 3 entries");
        // The floor itself is an input: editing it changes the rebuilt rows.
        let mut scene = base.clone();
        scene["geometry"]["floor"]["attributes"]["POSITION"]["data"][0] = json!([-2, 0, -1]);
        refused(&scene, "buffers rig_");
        let mut scene = base.clone();
        scene["simulation"]["dt"] = json!("1/120");
        refused(&scene, "where the record builds");
        let mut scene = base.clone();
        let steps = scene["simulation"]["steps"].as_array_mut().unwrap();
        let last = steps.pop().unwrap();
        steps.insert(0, last);
        refused(&scene, "simulation.steps must hold the solver's");
        let mut scene = base.clone();
        scene["simulation"]["repeats"][0]["iterations"] = json!(8);
        refused(&scene, "simulation.repeats.iterations is 8 where the record builds 771");
        let mut scene = base.clone();
        scene["buffers"]["rig_remaining"]["file"] = json!("scratch.bin");
        refused(&scene, r#"buffers rig_remaining.file is "scratch.bin" where the record builds absent"#);
        let mut scene = base.clone();
        scene["buffers"]["rig_mesh_base"]["type"] = json!("i32");
        refused(&scene, r#"buffers rig_mesh_base.type is "i32" where the record builds "u32""#);
        let mut scene = base;
        scene["nodes"].as_array_mut().unwrap().retain(|node| node["name"] != "rig_pieces_0");
        refused(&scene, "node rig_pieces_0 is missing");
    }

    #[test]
    fn solver_buffers_accept_file_views_only_when_the_words_match() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rows.bin");
        let mut scene = solver();
        let buffer = scene["buffers"]["rig_mesh_base"].as_object_mut().unwrap();
        let data = buffer.remove("data").unwrap();
        let data = data.as_array().unwrap();
        let mut bytes = vec![0; 4];
        for word in data {
            bytes.extend((word.as_u64().unwrap() as u32).to_le_bytes());
        }
        std::fs::write(&path, &bytes)?;
        buffer.insert("file".into(), json!("rows.bin"));
        buffer.insert("offset".into(), json!(4));
        buffer.insert("count".into(), json!(data.len()));
        let scene = crate::decode_scene_document(&serde_json::to_vec(&scene)?, &dir.path().join("scene.json"))?;
        crate::admit_solvers(&scene, dir.path())?;

        let changed = u32::from_le_bytes(bytes[4..8].try_into()?) ^ 1;
        bytes[4..8].copy_from_slice(&changed.to_le_bytes());
        std::fs::write(path, &bytes)?;
        let error = crate::admit_solvers(&scene, dir.path()).err().expect("modified solver rows admitted");
        assert!(format!("{error:#}").contains("buffers rig_mesh_base.data[0]"), "{error:#}");
        Ok(())
    }

    /// Outside the solver its buffers bind read-only: a pass of any schedule
    /// that reads them is admitted, with loads and no stores or atomics,
    /// while the solver's own passes keep writing them.
    #[test]
    fn solver_buffers_are_read_only_outside_the_solver() {
        for buffer in ["rig_mesh_escape", "rig_local_vertex", "rig_position"] {
            for (schedule, list) in [("simulation", Some("init")), ("simulation", Some("steps")), ("frame", None)] {
                let mut scene = solver();
                scene["buffers"]["seen"] = json!({"type":"u32","data":[0]});
                scene["programs"]["read"] = json!({"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { seen_store(0, nodes_count); }",
                    "schedule":schedule,"dispatch":1});
                scene["materials"]["read"] = json!({"program":"read","inputs":{"nodes":{"buffer":buffer},"seen":{"buffer":"seen"}}});
                if let Some(list) = list {
                    scene["simulation"][list].as_array_mut().unwrap().push(json!("read"));
                    scene["simulation"]["state"].as_array_mut().unwrap().push(json!("seen"));
                }
                let loaded = typed(&scene);
                assert!(!loaded.compute_binding_writable("read", buffer), "{schedule} {buffer}");
                assert!(loaded.compute_binding_writable("read", "seen"), "{schedule} {buffer}");
                let declarations = crate::compute::stage_declarations(&loaded, &loaded.materials["read"]).unwrap();
                assert!(declarations.contains("nodes_load(uint i)") && !declarations.contains(" nodes_store(")
                    && !declarations.contains("nodes_atomic_min(uint"), "{declarations}");
                // The solver still writes it.
                let writer = loaded.compute_materials().find(|(_, material, _)| loaded.solver_ownership.programs.contains(&material.program)
                    && material.buffer_inputs().any(|(_, bound)| bound == buffer) && loaded.compute_binding_writable(&material.program, buffer));
                assert!(writer.is_some() || buffer != "rig_position", "no solver pass writes {buffer}");
                if let Some((_, writer, _)) = writer {
                    let reparsed = typed(&scene);
                    for copy in [loaded.clone(), reparsed] {
                        assert!(copy.compute_binding_writable(&writer.program, buffer));
                        assert!(!copy.compute_binding_writable("read", buffer));
                    }
                }
            }
        }
        // A second instance of a solver program runs the kernel on other inputs.
        let mut scene = solver();
        scene["materials"]["again"] = scene["materials"]["rig_order_pairs"].clone();
        refused(&scene, "material again runs solver program rig_order_pairs");
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn compiler_explains_solver_buffer_access() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        let profile = vork_scene::Profile::load("std/final")?;
        let mut scene = solver();
        scene["nodes"].as_array_mut().unwrap().push(json!({"type":"camera","name":"camera"}));
        scene["buffers"]["output"] = json!({"type":"f32","data":[0.0]});
        scene["buffers"]["flags"] = json!({"type":"u32","data":[0]});
        scene["materials"]["reader"] = json!({"program":"reader","inputs":{
            "mass":{"buffer":"rig_inverse_mass"},"nodes":{"buffer":"rig_mesh_escape"},"output":{"buffer":"output"},"flags":{"buffer":"flags"}
        }});
        for (body, missing, hint) in [
            ("output_atomic_min(0, 1.0);", "output_atomic_min", None),
            ("mass_store(0, 1.0);", "mass_store", Some("mass is bound read-only here")),
            ("nodes_atomic_min(0, 1u);", "nodes_atomic_min", Some("nodes is bound read-only here")),
            ("previous_output_store(0, 1.0);", "previous_output_store",
                Some("previous_output is bound read-only here: previous values are snapshots")),
            ("previous_flags_atomic_min(0, 1u);", "previous_flags_atomic_min",
                Some("previous_flags is bound read-only here: previous values are snapshots")),
        ] {
            scene["programs"]["reader"] = json!({
                "source": format!("struct Inputs {{}}; void compute(ComputeContext c, Inputs i) {{ {body} }}"),
                "schedule":"frame","dispatch":1
            });
            std::fs::write(&path, serde_json::to_vec(&scene)?)?;
            let error = crate::Renderer::check(&path, &profile, true).expect_err("invalid write compiled");
            let message = format!("{error:#}");
            assert!(message.contains(missing), "{message}");
            match hint {
                Some(hint) => assert!(message.contains("error[E33070]") && message.contains(&format!("hint: {hint}")), "{message}"),
                None => assert!(message.contains("error[E30015]") && !message.contains("bound read-only here"), "{message}"),
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn compiler_explains_callback_control_access() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        let profile = vork_scene::Profile::load("std/final")?;
        let mut scene = floor_scene();
        scene["nodes"].as_array_mut().unwrap().push(json!({"type":"camera","name":"camera"}));
        scene["buffers"] = json!({
            "swirl":{"type":"vec3","data":[[0,0,0]]},
            "flags":{"type":"u32","data":[0]},
        });
        for (call, alias, operation) in [
            ("swirl_store(0, float3(1., 0., 0.));", "swirl", "swirl_store"),
            ("flags_atomic_min(0, 1u);", "flags", "flags_atomic_min"),
        ] {
            scene["programs"] = json!({"lift":{"source":format!(
                "import sim; public struct Inputs {{}}; public float3 force(Cell c, Inputs i) {{ {call} return swirl_load(0); }}"
            )}});
            let request = json!({"scene":scene,"options":{"name":"gas","force":{"program":"lift"},
                "domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.125}}});
            let mut expanded = vork_std::sim::evaluate("smoke", &request.to_string())?["scene"].take();
            expanded["materials"]["gas_forces"]["inputs"]["swirl"] = json!({"buffer":"swirl"});
            expanded["materials"]["gas_forces"]["inputs"]["flags"] = json!({"buffer":"flags"});
            std::fs::write(&path, serde_json::to_vec(&expanded)?)?;
            let error = crate::Renderer::check(&path, &profile, true).expect_err("callback write compiled");
            let message = format!("{error:#}");
            assert!(message.contains("sim_callback.slang") && message.contains("error[E33070]"), "{message}");
            assert!(message.contains(operation), "{message}");
            assert!(message.contains(&format!("hint: {alias} is bound read-only here: callback control inputs")), "{message}");
        }
        Ok(())
    }

    /// A smoke solver's state is read by a pass after its steps, and the
    /// force callback reads that pass's output through a control binding:
    /// vorticity confinement without editing the expanded solver.
    #[test]
    fn a_pass_after_the_smoke_solver_reads_it_and_its_force_reads_the_pass() {
        let mut scene = floor_scene();
        scene["programs"] = json!({"lift":{"source":"import sim; public struct Inputs { float strength; }; public float3 force(Cell c, Inputs i) { return float3(0, i.strength, 0); }"}});
        let request = json!({"scene":scene,"options":{"name":"gas","force":{"program":"lift"},
            "domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.125}}});
        let mut scene = vork_std::sim::evaluate("smoke", &request.to_string()).unwrap()["scene"].take();
        scene["buffers"]["swirl"] = json!({"type":"vec3","dims":[8,8,8]});
        scene["programs"]["curl"] = json!({"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { swirl_store(c.id.x, velocity_load(c.id.x) * float(page_count)); }",
            "schedule":"simulation","dispatch":512});
        scene["materials"]["curl"] = json!({"program":"curl","inputs":{"velocity":{"buffer":"gas_velocity_centred"},
            "page":{"buffer":"gas_page"},"swirl":{"buffer":"swirl"}}});
        scene["simulation"]["steps"].as_array_mut().unwrap().push(json!("curl"));
        scene["simulation"]["state"].as_array_mut().unwrap().push(json!("swirl"));
        scene["materials"]["gas_forces"]["inputs"]["swirl"] = json!({"buffer":"swirl"});
        let typed = typed(&scene);
        for buffer in ["gas_velocity_centred", "gas_page"] {
            assert!(!typed.compute_binding_writable("curl", buffer), "{buffer}");
            assert!(typed.solver_ownership.buffers.contains(buffer), "{buffer}");
        }
        assert!(typed.compute_binding_writable("curl", "swirl"));
        assert!(!typed.compute_binding_writable("gas_forces", "swirl"));
        assert!(typed.compute_binding_writable("gas_forces", "gas_v2"));
        // A step cannot go between the solver's steps.
        let steps = scene["simulation"]["steps"].as_array_mut().unwrap();
        let curl = steps.pop().unwrap();
        steps.insert(1, curl);
        let error = format!("{:#}", admit(&scene).unwrap_err());
        assert!(error.contains("simulation.steps must hold the solver's"), "{error}");
    }

    /// Numbers compare by value, whatever spelling a tool wrote them in.
    #[test]
    fn rewritten_number_spellings_are_admitted() {
        fn respell(value: &mut Value) {
            match value {
                Value::Number(n) => if let Some(f) = n.as_f64() { *value = json!(f) },
                Value::Array(items) => items.iter_mut().for_each(respell),
                Value::Object(fields) => fields.values_mut().for_each(respell),
                _ => {}
            }
        }
        let mut scene = solver();
        respell(&mut scene["materials"]);
        assert_eq!(scene["materials"]["rig_sort_bounds"]["inputs"]["body_count"].to_string(), "1.0");
        admit(&scene).unwrap();
        let parse = |text: &str| serde_json::from_str::<Value>(text).unwrap();
        assert_eq!(super::difference(&parse("[1, 1e-05, 0.5, -2]"), &parse("[1.0, 1e-5, 5e-1, -2.0]")), None);
        assert!(super::difference(&parse("[1]"), &parse("[1.0000001]")).is_some());
    }

    /// Other solvers and passes may come before or after; the solver's own
    /// runs and repeat move with it.
    #[test]
    fn solvers_compose_with_other_simulation_passes() {
        let smoke = json!({"scene":floor_scene(),"options":{"name":"gas","dt":1.0/240.0,
            "domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.5}}});
        let mut scene = vork_std::sim::evaluate("smoke", &smoke.to_string()).unwrap()["scene"].take();
        scene["nodes"].as_array_mut().unwrap().push(json!({"type":"camera","name":"camera"}));
        let first_rigid_repeat = scene["simulation"]["repeats"].as_array().unwrap().len();
        let scene = expand(scene, options());
        let offset = scene["simulation"]["steps"].as_array().unwrap().iter().position(|s| s == "rig_free_velocity").unwrap();
        assert!(offset > 0 && scene["simulation"]["repeats"][first_rigid_repeat]["start"].as_u64().unwrap() as usize > offset);
        admit(&scene).unwrap();
    }

    #[test]
    fn smoke_volume_refusals_explain_how_to_bind_a_custom_medium() {
        let request = json!({"scene":floor_scene(),"options":{"name":"gas",
            "domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.5}}});
        let scene = vork_std::sim::evaluate("smoke", &request.to_string()).unwrap()["scene"].take();
        let volume = scene["nodes"].as_array().unwrap().iter()
            .position(|node| node["name"] == "gas_volume").unwrap();
        let mut moved = scene.clone();
        moved["nodes"][volume]["translation"] = json!([1, 2, 3]);
        let mut material_edit = scene.clone();
        material_edit["materials"]["gas_medium"]["inputs"]["extinction"] = json!(2);
        let mut source_edit = scene.clone();
        let source = scene["programs"]["gas_medium"]["source"].as_str().unwrap();
        source_edit["programs"]["gas_medium"]["source"] = json!(format!("{source}\n// authored medium"));
        for (edited, field) in [
            (moved, "node gas_volume.translation"),
            (material_edit, "materials gas_medium.inputs.extinction"),
            (source_edit.clone(), "programs gas_medium.source"),
        ] {
            let error = format!("{:#}", admit(&edited).unwrap_err());
            for expected in [field, "read-only", "bind your own medium material to node gas_volume's `materials`"] {
                assert!(error.contains(expected), "{error}");
            }
        }

        let mut rebound = scene;
        rebound["programs"]["custom_medium"] = source_edit["programs"]["gas_medium"].take();
        rebound["materials"]["custom_medium"] = rebound["materials"]["gas_medium"].clone();
        rebound["materials"]["custom_medium"]["program"] = json!("custom_medium");
        rebound["nodes"][volume]["materials"] = json!(["custom_medium"]);
        admit(&rebound).unwrap();
    }

    #[test]
    fn particle_points_allow_material_override_and_refusals_explain_how() {
        let request = json!({"scene":floor_scene(),"options":{"name":"embers","rate":120,"lifetime":1.5,"size":0.008}});
        let scene = vork_std::sim::evaluate("particles", &request.to_string()).unwrap()["scene"].take();
        let points = scene["nodes"].as_array().unwrap().iter()
            .position(|node| node["name"] == "embers_points").unwrap();
        let mut wrong_geometry = scene.clone();
        wrong_geometry["nodes"][points]["geometry"] = json!("box");
        let mut material_edit = scene.clone();
        material_edit["materials"]["embers_surface"]["inputs"]["tint"] = json!([1, 0.35, 0.04]);
        let mut source_edit = scene.clone();
        let source = scene["programs"]["embers_surface"]["source"].as_str().unwrap();
        source_edit["programs"]["embers_surface"]["source"] = json!(format!("{source}\n// authored surface"));
        for (edited, field) in [
            (wrong_geometry, "node embers_points.geometry"),
            (material_edit, "materials embers_surface.inputs.tint"),
            (source_edit, "programs embers_surface.source"),
        ] {
            let error = format!("{:#}", admit(&edited).unwrap_err());
            for expected in [field, "read-only", "bind your own material to node embers_points's `materials`"] {
                assert!(error.contains(expected), "{error}");
            }
        }

        // Named std/openpbr override (including animating the user's own material).
        let mut rebound = scene.clone();
        rebound["materials"]["ember"] = json!({"inputs": {
            "base_color": [1.0, 0.35, 0.04],
            "emission_color": [1.0, 0.35, 0.04],
            "emission_luminance": 6.0
        }});
        rebound["nodes"][points]["materials"] = json!(["ember"]);
        rebound["animation"] = json!([{"tracks": [{"path": ["materials", "ember", "inputs", "emission_luminance"], "keys": [[0, 4.0], [1, 8.0]]}]}]);
        admit(&rebound).unwrap();

        // Inline material override on <name>_points.
        let mut inline = scene;
        inline["nodes"][points]["materials"] = json!([{"inputs": {"base_color": [1.0, 0.35, 0.04], "emission_luminance": 6.0}}]);
        admit(&inline).unwrap();

        // Instanced mesh particles also allow overriding <name>_points.materials.
        let instanced_req = json!({"scene":floor_scene(),"options":{"name":"sparks","rate":60,"lifetime":1.0,"size":0.02,"geometry":"box"}});
        let mut instanced = vork_std::sim::evaluate("particles", &instanced_req.to_string()).unwrap()["scene"].take();
        let inst_points = instanced["nodes"].as_array().unwrap().iter()
            .position(|node| node["name"] == "sparks_points").unwrap();
        instanced["materials"]["glow"] = json!({"inputs": {"base_color": [1.0, 0.4, 0.05], "emission_color": [1.0, 0.4, 0.05], "emission_luminance": 5.0}});
        instanced["nodes"][inst_points]["materials"] = json!(["glow"]);
        admit(&instanced).unwrap();
    }

    #[test]
    fn saved_smoke_source_mismatch_can_be_rebuilt_with_recorded_options() {
        let options = json!({"name":"gas", "domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.125}});
        let request = json!({"scene":floor_scene(), "options":options});
        let current = vork_std::sim::evaluate("smoke", &request.to_string()).unwrap()["scene"].take();
        let advect = current["programs"]["gas_advect"]["source"].as_str().unwrap();
        let saved = advect.replace("4x4x4 block", "4³ block");
        assert_ne!(saved, advect);
        for source in [saved, format!("{advect}\n// changed source")] {
            let mut scene = current.clone();
            scene["programs"]["gas_advect"]["source"] = json!(source);
            let error = format!("{:#}", admit(&scene).expect_err("generated source differs"));
            for expected in ["programs gas_advect.source differs", "saved by an older vork build",
                "generated solver may have been edited", "`vork sim smoke request.json --output reply.json`",
                "`simulation.solvers`", "`options`"] {
                assert!(error.contains(expected), "{error}");
            }
            let options = scene["simulation"]["solvers"][0]["options"].clone();
            let request = json!({"scene":scene, "options":options});
            let rebuilt = vork_std::sim::evaluate("smoke", &request.to_string()).unwrap()["scene"].take();
            admit(&rebuilt).unwrap();
            assert_eq!(rebuilt, current);
        }
    }

    /// A force callback's own inputs are its controls: authored and animated
    /// like any material input. Its solver bindings are read-only.
    #[test]
    fn callback_controls_stay_authored() {
        let mut scene = floor_scene();
        scene["programs"] = json!({"wind":{"source":"import sim; public struct Inputs { float strength; }; public float3 force(Point p, Inputs i) { return float3(i.strength, 0, 0); }"}});
        let mut options = options();
        options["force"] = json!({"program":"wind","inputs":{"strength":1}});
        let base = expand(scene, options);
        assert_eq!(base["programs"]["rig_force"]["sim_callback"], "rigid_force");
        let mut scene = base.clone();
        scene["materials"]["rig_force"]["inputs"]["strength"] = json!(3);
        scene["animation"] = json!([{"tracks":[{"path":["materials","rig_force","inputs","strength"],"keys":[[0,0],[1,5]]}]}]);
        admit(&scene).unwrap();
        let mut scene = base.clone();
        scene["materials"]["rig_force"]["inputs"]["__vork_sim_position"] = json!({"buffer":"rig_velocity"});
        refused(&scene, "materials rig_force.inputs.__vork_sim_position.buffer is \"rig_velocity\" where the record builds \"rig_position\"");
        let mut scene = base;
        scene["programs"]["rig_force"]["dispatch"] = json!(3);
        refused(&scene, "programs rig_force.dispatch is 3 where the record builds 1");
    }

    #[test]
    fn a_second_node_under_a_solver_name_is_refused() {
        let mut scene = solver();
        let pieces = scene["nodes"].as_array().unwrap().iter().find(|node| node["name"] == "rig_pieces_0").unwrap().clone();
        scene["nodes"].as_array_mut().unwrap().push(json!({"name":"holder","children":[pieces]}));
        refused(&scene, "node rig_pieces_0 must be one top-level node");
    }

    /// Running the builder again under the recorded name replaces the solver.
    #[test]
    fn rerunning_the_builder_replaces_the_recorded_solver() {
        let scene = solver();
        let mut changed = options();
        changed["body"].as_array_mut().unwrap().push(json!({"geometry":"box","shape":{"type":"sphere","radius":0.25},"translation":[-0.5,0.5,0]}));
        let rebuilt = expand(scene, changed.clone());
        admit(&rebuilt).unwrap();
        assert_eq!(rebuilt["simulation"]["solvers"].as_array().unwrap().len(), 1);
        assert_eq!(rebuilt["simulation"]["solvers"][0]["options"]["body"], changed["body"]);
        assert_eq!(rebuilt["programs"]["rig_query_0"]["dispatch"], 2);
        assert_eq!(rebuilt, expand(floor_scene(), changed));
    }
    /// The force callback scene: a wind program with one control.
    fn wind() -> (Value, Value) {
        let mut scene = floor_scene();
        scene["programs"] = json!({"wind":{"source":"import sim; public struct Inputs { float strength; }; public float3 force(Point p, Inputs i) { return float3(i.strength, 0, 0); }"}});
        let mut options = options();
        options["force"] = json!({"program":"wind","inputs":{"strength":1}});
        (scene, options)
    }

    fn typed(scene: &Value) -> v2::Scene {
        crate::decode_scene_document(&serde_json::to_vec(scene).unwrap(), std::path::Path::new("scene.json")).unwrap()
    }

    /// Audit 214 item 1: a typed scene edited after loading is admitted again
    /// by the entry installation runs: an in-range wrong BVH leaf is refused.
    #[test]
    fn a_typed_edit_after_loading_is_refused_at_installation() {
        let mut scene = typed(&solver());
        let leaves = scene.buffers.get_mut("rig_mesh_leaf").unwrap().data.as_mut().unwrap();
        let real: Vec<(usize, Value)> = leaves.iter().cloned().enumerate().filter(|(_, leaf)| leaf.as_u64() != Some(u32::MAX.into())).collect();
        let ((i, a), b) = (real[0].clone(), real[1].1.clone());
        assert_ne!(a, b);
        leaves[i] = b.clone();
        let error = format!("{:#}", crate::admit_solvers(&scene, std::path::Path::new(".")).expect_err("edited leaf"));
        assert!(error.contains(&format!("buffers rig_mesh_leaf.data[{i}] is {b} where the record builds {a}")), "{error}");
    }

    /// Audit 214 item 1 on a device: `Renderer::install` refuses the edited
    /// typed scene before any device work.
    #[test]
    #[ignore = "requires a GPU (lavapipe is enough)"]
    fn renderer_install_admits_the_solver() {
        let r = crate::Renderer::new().unwrap();
        let mut scene = typed(&solver());
        // Audit 202: the left leaf escaping to the mesh end skips a triangle.
        let escapes = scene.buffers.get_mut("rig_mesh_escape").unwrap().data.as_mut().unwrap();
        escapes[1] = escapes[0].clone();
        let error = format!("{:#}", r.install(scene, std::path::Path::new(".")).err().expect("edited escape installed"));
        assert!(error.contains("buffers rig_mesh_escape.data"), "{error}");
        assert!(error.contains("to regenerate the solver"), "{error}");
    }

    /// Audit 214 item 2: a tick pass run again during initialization.
    #[test]
    fn a_solver_step_in_init_is_refused() {
        let mut scene = solver();
        scene["simulation"]["init"].as_array_mut().unwrap().push(json!("rig_free_velocity"));
        refused(&scene, "simulation.init must hold the solver's");
        // A list the solver has no entries in is checked too.
        let mut scene = solver();
        scene["simulation"]["state"].as_array_mut().unwrap().push(json!("rig_free_velocity"));
        scene["buffers"]["rig_free_velocity"] = json!({"type":"u32","data":[0]});
        admit(&scene).unwrap();
    }

    /// Work after the first solver in every list: a second solver, then a
    /// pass of the scene's own. A second solver's callback may read the
    /// first's state, so their order is the scene's meaning.
    fn with_reader(scene: Value) -> Value {
        let mut two = options();
        two["name"] = json!("two");
        two["collider"] = json!([]);
        two["body"][0]["translation"] = json!([4, 0.25, 0]);
        let mut scene = expand(scene, two);
        scene["buffers"]["seen"] = json!({"type":"u32","dims":[1,1,1]});
        scene["programs"]["reader"] = json!({"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { seen_store(0, 1); }",
            "schedule":"simulation","dispatch":1});
        scene["materials"]["reader"] = json!({"program":"reader","inputs":{"seen":{"buffer":"seen"}}});
        let sim = &mut scene["simulation"];
        sim["state"].as_array_mut().unwrap().push(json!("seen"));
        sim["init"].as_array_mut().unwrap().push(json!("reader"));
        sim["steps"].as_array_mut().unwrap().push(json!("reader"));
        scene
    }

    /// Audit 214 item 3: re-running a solver with its own options leaves the
    /// scene as it was; a downstream reader stays after it in every list.
    #[test]
    fn an_unchanged_rebuild_keeps_the_solver_in_place() {
        let scene = with_reader(solver());
        admit(&scene).unwrap();
        let rebuilt = expand(scene.clone(), options());
        for list in ["state", "init", "steps"] {
            assert_eq!(rebuilt["simulation"][list], scene["simulation"][list], "simulation.{list}");
        }
        assert_eq!(rebuilt["simulation"]["repeats"], scene["simulation"]["repeats"]);
        assert_eq!(rebuilt, scene);
        // Grown or shrunk, the solver keeps its place and its repeat follows.
        let mut changed = options();
        changed["collider"] = json!([]);
        let rebuilt = expand(scene, changed);
        for list in ["state", "init", "steps"] {
            let list = rebuilt["simulation"][list].as_array().unwrap();
            let first = |prefix: &str| list.iter().position(|entry| entry.as_str().unwrap().starts_with(prefix)).unwrap();
            assert!(first("rig_") < first("two_") && first("two_") < list.len() - 1, "{list:?}");
        }
        assert_eq!(rebuilt["simulation"]["steps"].as_array().unwrap().last().unwrap(), "reader");
        assert_eq!(rebuilt["simulation"]["solvers"][0]["options"]["name"], "rig");
        admit(&rebuilt).unwrap();
    }

    /// Audit 214 items 4 and 6: a callback control's authored value and its
    /// animation survive a re-run; an explicit change in the request wins.
    #[test]
    fn a_rebuild_keeps_authored_callback_controls() {
        let (scene, options) = wind();
        let mut scene = expand(scene, options.clone());
        scene["materials"]["rig_force"]["inputs"]["strength"] = json!(3);
        scene["materials"]["rig_force"]["inputs"]["gust"] = json!(0.5);
        let track = json!([{"tracks":[{"path":["materials","rig_force","inputs","gust"],"keys":[[0,0],[1,5]]}]}]);
        scene["animation"] = track.clone();
        admit(&scene).unwrap();
        let rebuilt = expand(scene.clone(), options.clone());
        assert_eq!(rebuilt["materials"]["rig_force"]["inputs"]["strength"], 3);
        assert_eq!(rebuilt["materials"]["rig_force"]["inputs"]["gust"], 0.5);
        assert_eq!(rebuilt["animation"], track);
        assert_eq!(rebuilt, scene);
        admit(&rebuilt).unwrap();
        let mut stronger = options;
        stronger["force"]["inputs"]["strength"] = json!(2);
        let rebuilt = expand(scene, stronger);
        assert_eq!(rebuilt["materials"]["rig_force"]["inputs"]["strength"], 2);
        assert_eq!(rebuilt["materials"]["rig_force"]["inputs"]["gust"], 0.5);
        admit(&rebuilt).unwrap();
    }

    /// Audit 214 item 7: corrected options rebuild a solver whose recorded
    /// inputs went missing.
    #[test]
    fn corrected_options_rebuild_a_solver_with_a_missing_input() {
        let mut scene = solver();
        let geometry = scene["geometry"].as_object_mut().unwrap();
        let shape = geometry.remove("box").unwrap();
        geometry.insert("crate".into(), shape);
        for node in scene["nodes"].as_array_mut().unwrap() {
            if node["geometry"] == "box" { node["geometry"] = json!("crate"); }
        }
        let mut corrected = options();
        corrected["body"][0]["geometry"] = json!("crate");
        let rebuilt = expand(scene, corrected.clone());
        assert_eq!(rebuilt["simulation"]["solvers"].as_array().unwrap().len(), 1);
        assert_eq!(rebuilt["simulation"]["solvers"][0]["options"]["body"], corrected["body"]);
        admit(&rebuilt).unwrap();
    }

    /// Audit 214 item 5: a repeat outside the solver grows a solver column.
    #[test]
    fn a_foreign_repeat_cannot_grow_a_solver_buffer() {
        let mut scene = with_reader(solver());
        scene["buffers"]["demand"] = json!({"type":"u32","data":[0]});
        let sim = &mut scene["simulation"];
        sim["state"].as_array_mut().unwrap().push(json!("demand"));
        let at = sim["steps"].as_array().unwrap().len() - 1;
        sim["repeats"].as_array_mut().unwrap().push(json!({"start":at,"end":at + 1,"iterations":2,
            "grow":{"count":"demand","buffers":["rig_friction"]}}));
        refused(&scene, "grows solver buffer rig_friction; only the solver's own repeat grows its buffers");
    }

    /// Audit 214 item 9: one solver recorded twice.
    #[test]
    fn a_duplicate_solver_record_is_refused() {
        let mut scene = solver();
        let records = scene["simulation"]["solvers"].as_array_mut().unwrap();
        records.push(records[0].clone());
        refused(&scene, "simulation.solvers records solver rig more than once");
    }

    /// Audit 226 item 1: a typed scene keeps the pristine leaf rows and
    /// supplies other words for upload. Admission checks the uploaded words.
    #[test]
    fn shadow_words_for_a_solver_buffer_are_admitted_as_uploaded() {
        let mut scene = typed(&solver());
        let leaves = crate::buffers::AttributeData::decode_for_scene(&scene, "rig_mesh_leaf", std::path::Path::new(".")).unwrap().words;
        let real: Vec<usize> = (0..leaves.len()).filter(|&i| leaves[i] != u32::MAX).collect();
        let mut swapped = leaves.to_vec();
        swapped.swap(real[0], real[1]);
        scene.generated_buffer_words.insert("rig_mesh_leaf".into(), swapped.into());
        let error = format!("{:#}", crate::admit_solvers(&scene, std::path::Path::new(".")).err().expect("shadowed leaf admitted"));
        assert!(error.contains(&format!("buffers rig_mesh_leaf.data[{}] is {} where the record builds {}", real[0], leaves[real[1]], leaves[real[0]])), "{error}");
        // An identified export's captured words are what it uploads, too.
        let mut scene = typed(&solver());
        let mut snapshot = v2::ExportSnapshot::default();
        let mut swapped = leaves.to_vec();
        swapped.swap(real[0], real[1]);
        snapshot.numeric.insert("rig_mesh_leaf".into(), swapped.into());
        scene.export_snapshot = Some(snapshot.into());
        let error = format!("{:#}", crate::admit_solvers(&scene, std::path::Path::new(".")).err().expect("captured leaf admitted"));
        assert!(error.contains("buffers rig_mesh_leaf.data["), "{error}");
    }

    /// Audit 226 item 3: a live file collider is read once. Installation
    /// uploads the triangles admission baked, even when the file changes in
    /// between; the solver's own buffers are uploaded as admitted too.
    #[test]
    fn installation_uploads_the_collider_words_admission_read() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("floor.bin");
        let floor = |y: f32| -> Vec<u8> {
            let positions = [[-1., y, -1.], [-1., y, 1.], [1., y, 1.], [1., y, -1.]];
            let mut bytes: Vec<u8> = positions.iter().flatten().flat_map(|v: &f32| v.to_le_bytes()).collect();
            bytes.extend([0u32, 1, 2, 0, 2, 3].iter().flat_map(|v| v.to_le_bytes()));
            bytes
        };
        std::fs::write(&path, floor(0.))?;
        let file = path.to_str().unwrap();
        let mut scene = floor_scene();
        scene["buffers"] = json!({"floor_position":{"type":"vec3","file":file,"count":4},
            "floor_index":{"type":"u32","file":file,"offset":48,"count":6}});
        scene["geometry"]["floor"] = json!({"attributes":{"POSITION":"floor_position"},"indices":"floor_index"});
        let scene = typed(&expand(scene, options()));
        let admitted = crate::admit_solvers(&scene, dir.path())?;
        // Raise the floor in place of the admitted file.
        std::fs::write(dir.path().join("next.bin"), floor(0.5))?;
        std::fs::rename(dir.path().join("next.bin"), &path)?;
        let uploaded = crate::buffers::SceneBuffers::decode_admitted(&scene, dir.path(), &admitted)?;
        assert_eq!(f32::from_bits(uploaded.data["floor_position"].words[1]), 0.);
        for name in ["floor_position", "floor_index", "rig_mesh_leaf", "rig_position"] {
            assert!(std::sync::Arc::ptr_eq(&uploaded.data[name].words.shared(), &admitted.words[name]), "{name}");
        }
        // Without the admitted words, a second read sees the new revision.
        let reread = crate::buffers::SceneBuffers::decode(&scene, dir.path())?;
        assert_eq!(f32::from_bits(reread.data["floor_position"].words[1]), 0.5);
        Ok(())
    }

    /// Audit 226 item 2: a foreign callback reads one solver buffer through
    /// its first binding and writes another through a later one.
    #[test]
    fn a_foreign_callback_writing_a_later_solver_binding_is_refused() {
        let mut scene = solver();
        scene["programs"]["gust"] = json!({"source":"import sim; public struct Inputs { float strength; }; public float3 force(Point p, Inputs i) { return float3(i.strength, 0, 0); }",
            "sim_callback":"smoke_force","schedule":"simulation","dispatch":1});
        scene["materials"]["gust"] = json!({"program":"gust","inputs":{
            "__vork_sim_a":{"buffer":"rig_position"},"__vork_sim_v2":{"buffer":"rig_velocity"}}});
        scene["simulation"]["steps"].as_array_mut().unwrap().push(json!("gust"));
        refused(&scene, "compute pass gust can write solver buffer rig_velocity as __vork_sim_v2");
    }

    /// Audit 240 item 1: a writer binds a buffer identical to the floor's
    /// inline rows. Both lower to one buffer, so the builder refuses the
    /// collider as admission does.
    #[test]
    fn a_writer_aliasing_an_inline_collider_buffer_is_refused_by_builder_and_admission() {
        let rows = floor_scene()["geometry"]["floor"]["attributes"]["POSITION"].clone();
        let writer = |scene: &mut Value| {
            scene["programs"]["push"] = json!({"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { points_store(0, points_load(1)); }",
                "schedule":"frame","dispatch":1});
            scene["materials"]["push"] = json!({"program":"push","inputs":{"points":{"buffer":rows.clone()}}});
        };
        let fixed = "triangle_mesh collider floor must be fixed";
        let mut scene = solver();
        writer(&mut scene);
        let error = format!("{:#}", admit(&scene).expect_err("admission admitted a written collider"));
        assert!(error.contains(fixed), "{error}");
        let mut authored = floor_scene();
        writer(&mut authored);
        let request = json!({"scene":authored,"options":options()}).to_string();
        let error = format!("{:#}", vork_std::sim::evaluate("rigid", &request).expect_err("the builder admitted a written collider"));
        assert!(error.contains(fixed), "{error}");
    }

    /// Builder and admission apply the same writability rule to collider
    /// buffers: a simulation pass reads non-state buffers read-only and writes
    /// only `simulation.state`, while a frame pass reads `simulation.state`
    /// read-only.
    #[test]
    fn collider_buffer_writability_matches_between_builder_and_admission() {
        let fixed = "triangle_mesh collider floor must be fixed";
        let named_floor = || {
            let mut scene = floor_scene();
            let pos = scene["geometry"]["floor"]["attributes"]["POSITION"].clone();
            scene["buffers"] = json!({"floor_pos": pos});
            scene["geometry"]["floor"]["attributes"]["POSITION"] = json!("floor_pos");
            scene
        };

        // Simulation pass reading a non-state collider buffer is read-only.
        let mut ro_sim = named_floor();
        ro_sim["programs"] = json!({"sense":{"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { let _ = points_load(0); }",
            "schedule":"simulation","dispatch":1}});
        ro_sim["materials"] = json!({"sense":{"program":"sense","inputs":{"points":{"buffer":"floor_pos"}}}});
        ro_sim["simulation"] = json!({"t0":0,"dt":"1/240","seed":1,"state":[],"init":["sense"],"steps":[]});
        let built = expand(ro_sim, options());
        admit(&built).expect("read-only simulation pass on non-state collider must be admitted");
        assert!(!typed(&built).compute_binding_writable("sense", "floor_pos"));

        // Putting the collider buffer in simulation.state makes the simulation pass a writer.
        let mut rw_sim = built.clone();
        rw_sim["simulation"]["state"].as_array_mut().unwrap().push(json!("floor_pos"));
        let error = format!("{:#}", admit(&rw_sim).expect_err("admission admitted a simulation-state written collider"));
        assert!(error.contains(fixed), "{error}");
        let request = json!({"scene":rw_sim,"options":options()}).to_string();
        let error = format!("{:#}", vork_std::sim::evaluate("rigid", &request).expect_err("builder admitted a simulation-state written collider"));
        assert!(error.contains(fixed), "{error}");

        // A frame pass binding a simulation.state buffer is read-only (builder and admission agree).
        let mut ro_frame = named_floor();
        ro_frame["programs"] = json!({"look":{"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { let _ = points_load(0); }",
            "schedule":"frame","dispatch":1}});
        ro_frame["materials"] = json!({"look":{"program":"look","inputs":{"points":{"buffer":"floor_pos"}}}});
        ro_frame["simulation"] = json!({"t0":0,"dt":"1/240","seed":1,"state":["floor_pos"],"init":[],"steps":[]});
        let built = expand(ro_frame, options());
        admit(&built).expect("frame pass reading simulation.state collider must be admitted");
        assert!(!typed(&built).compute_binding_writable("look", "floor_pos"));
    }

    /// Audit 226 item 4: the force program is renamed and the corrected
    /// options name it, with a triangle-mesh collider kept.
    #[test]
    fn corrected_force_options_repair_a_mesh_collider_scene() {
        let (scene, options) = wind();
        let mut scene = expand(scene, options.clone());
        let program = scene["programs"].as_object_mut().unwrap().remove("wind").unwrap();
        scene["programs"]["breeze"] = program;
        let mut corrected = options;
        corrected["force"]["program"] = json!("breeze");
        let request = json!({"scene":scene,"options":corrected}).to_string();
        let rebuilt = vork_std::sim::evaluate("rigid", &request).map_err(|e| format!("{e:#}")).expect("corrected options rebuild")["scene"].take();
        assert_eq!(rebuilt["programs"]["rig_force"]["program"], "breeze");
        admit(&rebuilt).unwrap();
    }

    /// Audit 226 item 5: a control the author deleted stays deleted when the
    /// same options run again, beside authored additions and new values.
    #[test]
    fn a_rebuild_keeps_a_deleted_callback_control_deleted() {
        let (scene, options) = wind();
        let mut scene = expand(scene, options.clone());
        assert_eq!(scene["materials"]["rig_force"]["inputs"]["strength"], 1);
        let inputs = scene["materials"]["rig_force"]["inputs"].as_object_mut().unwrap();
        inputs.remove("strength");
        inputs.insert("gust".into(), json!(0.5));
        admit(&scene).unwrap();
        let rebuilt = expand(scene.clone(), options.clone());
        assert_eq!(rebuilt["materials"]["rig_force"]["inputs"].get("strength"), None);
        assert_eq!(rebuilt["materials"]["rig_force"]["inputs"]["gust"], 0.5);
        assert_eq!(rebuilt, scene);
        // A changed request still wins.
        let mut stronger = options;
        stronger["force"]["inputs"]["strength"] = json!(2);
        let rebuilt = expand(scene, stronger);
        assert_eq!(rebuilt["materials"]["rig_force"]["inputs"]["strength"], 2);
        assert_eq!(rebuilt["materials"]["rig_force"]["inputs"]["gust"], 0.5);
    }

    #[test]
    fn particles_node_allows_authored_material_transform_and_visibility() {
        let request = json!({
            "scene": {"version": 2, "nodes": []},
            "options": {"name": "embers", "rate": 24, "lifetime": 1.0, "dt": "1/24"}
        }).to_string();
        let mut scene = vork_std::sim::evaluate("particles", &request).unwrap()["scene"].take();
        scene["programs"]["ember_look"] = json!({
            "source": "import vork; struct Inputs { Attribute<float> age; Attribute<float> temperature; }; Closure surface(ShadingContext c, Inputs i) { Closure r = {}; r.emission_color = float3(1., .4, .05); r.emission_luminance = max(0., read_attribute(i.temperature, c).value * (1. - read_attribute(i.age, c).value)); return r; }"
        });
        scene["materials"]["ember_look"] = json!({
            "program": "ember_look",
            "inputs": {"age": {"attribute": "age"}, "temperature": {"attribute": "temperature"}}
        });
        let node = scene["nodes"].as_array_mut().unwrap().iter_mut().find(|n| n["name"] == "embers_points").unwrap();
        node["materials"] = json!(["ember_look"]);
        node["translation"] = json!([1.0, 2.0, 3.0]);
        node["visible"] = json!(false);
        admit(&scene).expect("custom material, transform, and visibility on sim/particles node must be admitted");

        // Editing the generated geometry binding directly stays refused.
        let mut bad = scene.clone();
        bad["nodes"].as_array_mut().unwrap().iter_mut().find(|n| n["name"] == "embers_points").unwrap()["geometry"] = json!("other");
        let error = format!("{:#}", admit(&bad).expect_err("editing geometry must be refused"));
        assert!(error.contains("node embers_points.geometry"), "{error}");
        assert!(error.contains("vork sim particles"), "{error}");
    }

    #[test]
    fn solver_nodes_allow_render_look_metadata_and_preserve_on_rebuild() {
        let apply_look = |node: &mut Value, tag: &str| {
            node["light_link_tags"] = json!([tag]);
            node["visible"] = json!(true);
            node["visible_camera"] = json!(true);
            node["visible_shadow"] = json!(false);
            node["visible_diffuse"] = json!(false);
            node["visible_glossy"] = json!(false);
            node["visible_transmission"] = json!(false);
            node["pass_index"] = json!(42);
            node["is_holdout"] = json!(true);
            node["is_shadow_catcher"] = json!(true);
        };
        let assert_look = |node: &Value, tag: &str| {
            assert_eq!(node["light_link_tags"], json!([tag]));
            assert_eq!(node["visible_shadow"], json!(false));
            assert_eq!(node["visible_diffuse"], json!(false));
            assert_eq!(node["visible_glossy"], json!(false));
            assert_eq!(node["visible_transmission"], json!(false));
            assert_eq!(node["pass_index"], json!(42));
            assert_eq!(node["is_holdout"], json!(true));
            assert_eq!(node["is_shadow_catcher"], json!(true));
        };

        // sim/smoke: light_link_tags + visibility + mattes + custom medium + light linking, surviving rebuild.
        let mut base = floor_scene();
        base["nodes"].as_array_mut().unwrap().push(json!({
            "type": "light", "name": "billet_lamp", "shape": "point", "energy": 50,
            "translation": [0.5, 0.5, 0.5], "illuminates": ["forge_room"]
        }));
        base["nodes"][0]["light_link_tags"] = json!(["forge_room"]);
        let smoke_opts = json!({"name":"fire","domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.5}});
        let mut smoke = vork_std::sim::evaluate("smoke", &json!({"scene":base,"options":smoke_opts}).to_string()).unwrap()["scene"].take();
        let vol_idx = smoke["nodes"].as_array().unwrap().iter().position(|n| n["name"] == "fire_volume").unwrap();
        smoke["materials"]["custom_fire"] = smoke["materials"]["fire_medium"].clone();
        smoke["nodes"][vol_idx]["materials"] = json!(["custom_fire"]);
        apply_look(&mut smoke["nodes"][vol_idx], "fire_vol");
        admit(&smoke).unwrap();

        let mut smoke_opts2 = smoke_opts;
        smoke_opts2["buoyancy"] = json!(0.005);
        let smoke_rebuilt = vork_std::sim::evaluate("smoke", &json!({"scene":smoke,"options":smoke_opts2}).to_string()).unwrap()["scene"].take();
        admit(&smoke_rebuilt).unwrap();
        let vol_rebuilt = smoke_rebuilt["nodes"].as_array().unwrap().iter().find(|n| n["name"] == "fire_volume").unwrap();
        assert_look(vol_rebuilt, "fire_vol");
        assert_eq!(vol_rebuilt["materials"], json!(["custom_fire"]));

        // Solver-owned fields on smoke volume remain refused.
        for (field, value) in [("scale", json!([2, 2, 2])), ("active", json!(false))] {
            let mut bad = smoke_rebuilt.clone();
            bad["nodes"][vol_idx][field] = value;
            let error = format!("{:#}", admit(&bad).unwrap_err());
            assert!(error.contains(&format!("node fire_volume.{field}")), "{error}");
        }

        // sim/particles: render-look metadata + custom material + placement transform survive rebuild.
        let part_opts = json!({"name":"rain","rate":60,"lifetime":1.0,"size":0.01});
        let mut particles = vork_std::sim::evaluate("particles", &json!({"scene":floor_scene(),"options":part_opts}).to_string()).unwrap()["scene"].take();
        let pts_idx = particles["nodes"].as_array().unwrap().iter().position(|n| n["name"] == "rain_points").unwrap();
        particles["materials"]["drop"] = json!({"inputs": {"base_color": [0.8, 0.9, 1.0]}});
        particles["nodes"][pts_idx]["materials"] = json!(["drop"]);
        particles["nodes"][pts_idx]["translation"] = json!([1.0, 2.0, 3.0]);
        apply_look(&mut particles["nodes"][pts_idx], "rain_tag");
        admit(&particles).unwrap();

        let mut part_opts2 = part_opts;
        part_opts2["rate"] = json!(90);
        let part_rebuilt = vork_std::sim::evaluate("particles", &json!({"scene":particles,"options":part_opts2}).to_string()).unwrap()["scene"].take();
        admit(&part_rebuilt).unwrap();
        let pts_rebuilt = part_rebuilt["nodes"].as_array().unwrap().iter().find(|n| n["name"] == "rain_points").unwrap();
        assert_look(pts_rebuilt, "rain_tag");
        assert_eq!(pts_rebuilt["materials"], json!(["drop"]));
        assert_eq!(pts_rebuilt["translation"], json!([1.0, 2.0, 3.0]));

        // sim/rigid: render-look metadata allowed and preserved on rebuild, while materials stays options-owned.
        let mut rigid = solver();
        let piece_idx = rigid["nodes"].as_array().unwrap().iter().position(|n| n["name"] == "rig_pieces_0").unwrap();
        apply_look(&mut rigid["nodes"][piece_idx], "debris");
        admit(&rigid).unwrap();

        let mut rigid_mat_edit = rigid.clone();
        rigid_mat_edit["materials"]["override_mat"] = json!({"inputs": {"base_color": [1, 0, 0]}});
        rigid_mat_edit["nodes"][piece_idx]["materials"] = json!(["override_mat"]);
        refused(&rigid_mat_edit, "node rig_pieces_0.materials");

        let mut rigid_opts2 = options();
        rigid_opts2["gravity"] = json!([0, -5, 0]);
        let rigid_rebuilt = expand(rigid, rigid_opts2);
        admit(&rigid_rebuilt).unwrap();
        let piece_rebuilt = rigid_rebuilt["nodes"].as_array().unwrap().iter().find(|n| n["name"] == "rig_pieces_0").unwrap();
        assert_look(piece_rebuilt, "debris");
    }

    #[test]
    fn rational_dt_admits_across_smoke_particles_and_rigid() {
        // Smoke with rational dt ("1/96"), then particles inheriting and then with numeric 1/96.
        let smoke = vork_std::sim::evaluate("smoke", &json!({
            "scene": floor_scene(),
            "options": {"name": "fire", "dt": "1/96", "domain": {"center": [0.5, 0.5, 0.5], "size": [1, 1, 1], "voxel_size": 0.5}}
        }).to_string()).unwrap()["scene"].take();
        admit(&smoke).unwrap();

        let smoke_and_particles = vork_std::sim::evaluate("particles", &json!({
            "scene": smoke,
            "options": {"name": "sparks", "rate": 96, "lifetime": 1.0, "dt": 1.0 / 96.0}
        }).to_string()).unwrap()["scene"].take();
        admit(&smoke_and_particles).unwrap();

        // Rigid with rational dt ("1/120"), plus smoke sharing the exact clock.
        let mut rigid_opts = options();
        rigid_opts["dt"] = json!("1/120");
        let rigid = vork_std::sim::evaluate("rigid", &json!({
            "scene": floor_scene(),
            "options": rigid_opts
        }).to_string()).unwrap()["scene"].take();
        admit(&rigid).unwrap();

        let rigid_and_smoke = vork_std::sim::evaluate("smoke", &json!({
            "scene": rigid,
            "options": {"name": "plume", "dt": "1/120", "domain": {"center": [0.5, 0.5, 0.5], "size": [1, 1, 1], "voxel_size": 0.5}}
        }).to_string()).unwrap()["scene"].take();
        admit(&rigid_and_smoke).unwrap();
    }
}

