//! Engine-side simulation builders stage ordinary resources on a shared scene clock.
//!
//! A builder reads the scene and returns its whole contribution as a [`Part`].
//! `vork sim` inserts the part; a recorded library also writes its options to
//! `simulation.solvers`, and scene admission rebuilds the part from that record
//! with the same builder and compares it with the scene.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashSet};
use vork_scene::v2::{BufferType, Scene, SolverRecord};
pub mod rigid;
mod smoke;
mod collider_mesh;
mod collider_boundary;
mod smoke_colliders;
mod smoke_collider_admission;
pub use smoke_collider_admission::COLUMN_LIMIT as SMOKE_COLLIDER_COLUMN_LIMIT;
mod sparse;
pub use smoke::{OPEN_FLOOR_STATUS, sparse_source};
pub mod soft;

/// Build the ordinary rigid storage layout used by scenes with both sphere
/// and polyhedron contacts. The authored solid counts do not enter the shader.
pub fn rigid_setup_scene(prescribed_primitives: bool) -> Result<String> {
    let scene = json!({"version":2, "geometry":{"piece":{"attributes":{
        "POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}
    }}}, "nodes":[{"name":"floor","type":"mesh","geometry":"piece"}]});
    let mut options = json!({"body":[
        {"geometry":"piece","shape":{"type":"box","size":[1,1,1]}},
        {"geometry":"piece","shape":{"type":"sphere","radius":0.5}}
    ]});
    if prescribed_primitives {
        options["collider"] = json!([{"node":"floor","shape":{"type":"box","size":[4,1,4]}}]);
    } else {
        options["collider"] = json!([{"node":"floor","shape":{"type":"triangle_mesh"}}]);
    }
    let result = build("rigid", scene, &options, "setup")?;
    Ok(serde_json::to_string(&result["scene"])?)
}

/// Warm the fixed entries needed when a scene mixes stock and custom sources.
/// The named source here is the shipped inlet, so no user module enters setup.
pub fn smoke_callback_setup_scene() -> Result<String> {
    let inlet = include_str!("../../../../libraries/sim/smoke/adapters/inlet.slang");
    let scene = json!({"version":2,"nodes":[],"programs":{"inlet":{"source":inlet}}});
    let options = json!({"domain":{"origin":[0,0,0],"size":[1,1,1],"resolution":[2,2,2]},
        "source":[{"rate":[1,1,1]},{"program":"inlet"}]});
    let result = build("smoke", scene, &options, "setup")?;
    Ok(serde_json::to_string(&result["scene"])?)
}

pub fn evaluate(builder: &str, request: &str) -> Result<Value> {
    let mut call: Value = serde_json::from_str(request)?;
    check_keys(call.as_object().context("supply a simulation request object")?, "request", "simulation option", &["scene", "options"])?;
    let options = call
        .get_mut("options")
        .with_context(|| format!("sim/{builder}: supply options"))?
        .take();
    let name = solver_name(builder, options.as_object().with_context(|| format!("supply {builder} options"))?)?.to_owned();
    let scene = call
        .get_mut("scene")
        .filter(|scene| scene.is_object())
        .with_context(|| format!(
            "sim/{builder}: request.scene must be a JSON object. Put the scene JSON in this field and pass the request file as the command argument"
        ))?
        .take();
    build(builder, scene, &options, &name).map_err(|error| anyhow::anyhow!("{name}: {error:#}"))
}

fn check_keys(
    object: &Map<String, Value>,
    path: &str,
    kind: &str,
    allowed: &[&str],
) -> Result<()> {
    for key in object.keys().map(String::as_str) {
        if !allowed.contains(&key) {
            bail!("{path}: {}", vork_scene::v2::diagnostics::unknown(kind, key, allowed.iter().copied()));
        }
    }
    Ok(())
}

fn solver_name<'a>(builder: &str, options: &'a Map<String, Value>) -> Result<&'a str> {
    match builder {
        "rigid" => rigid::check_option_keys(options)?,
        "smoke" => smoke::check_option_keys(options)?,
        "soft" => check_keys(options, "options", "soft option", &["name", "body", "collider"])?,
        _ => bail!("unknown sim builder {builder}; use smoke, rigid or soft"),
    }
    let name = options
        .get("name")
        .and_then(Value::as_str)
        .with_context(|| format!("sim/{builder}: supply name"))?;
    ensure!(
        !name.trim().is_empty() && !name.contains(['/', '.']),
        "sim/{builder}: supply a name without / or ."
    );
    Ok(name)
}

/// Libraries whose builders record their options in `simulation.solvers`.
/// Their expanded resources and passes are a read-only view of that record:
/// admission rebuilds them with [`regenerate`] and refuses any difference.
pub const RECORDED: [&str; 3] = ["sim/rigid", "sim/smoke", "sim/soft"];

/// The builder of a recorded library, if it records.
fn recorded(library: &str) -> Option<&'static str> {
    RECORDED.iter().find(|recorded| **recorded == library)?.strip_prefix("sim/")
}

/// Midpoints and squared rest lengths keyed by undirected source edge.
pub type SoftEdges = BTreeMap<[usize; 2], (usize, f64)>;

#[derive(Clone, Debug)]
pub struct SoftVisual {
    pub geometry: String,
    pub edges: SoftEdges,
}

/// The whole contribution of one solver to a scene. Builders read the scene
/// and return a part; inserting it is the only write.
pub struct Part {
    /// Imported asset placement and composed body identity this solver owns.
    pub soft_visuals: BTreeMap<String,SoftVisual>,
    pub soft_body: Option<(String,String)>,
    /// Optional stable limit certificate, keyed by the smoke substep buffer.
    pub smoke_column_candidates: Option<(String, u32)>,
    pub name: String,
    /// Named buffers as typed rows. Admission compares them with the decoded
    /// scene without writing them as JSON.
    pub buffers: BTreeMap<String, Buffer>,
    /// The other named resources by scene table: programs, materials, geometry.
    pub tables: BTreeMap<String, Map<String, Value>>,
    /// Top-level nodes.
    pub nodes: Vec<Value>,
    pub state: Vec<String>,
    pub init: Vec<String>,
    pub steps: Vec<String>,
    /// Repeats over `steps`, indexed from the part's first step.
    pub repeats: Vec<Value>,
    /// The clock the part was built for.
    pub dt: Value,
    pub seed: Value,
    /// The receipt returned to the caller.
    pub added: Value,
}

/// A buffer a builder adds. Rows are kept as the numbers the builder made;
/// `vork sim` writes them as JSON.
#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    pub element_type: BufferType,
    pub dims: Option<[u32; 3]>,
    pub rows: Option<Rows>,
}

impl Buffer {
    pub fn to_json(&self) -> Value {
        let mut buffer = Map::new();
        buffer.insert("type".into(), serde_json::to_value(self.element_type).expect("buffer type"));
        if let Some(rows) = &self.rows {
            buffer.insert("data".into(), rows.to_json());
        }
        if let Some(dims) = self.dims {
            buffer.insert("dims".into(), Value::Array(dims.into_iter().map(Value::from).collect()));
        }
        Value::Object(buffer)
    }
}

/// Rows of `width` numbers each; a one-number row is written as a scalar.
#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    pub width: usize,
    pub values: Values,
}

/// Whole numbers stay whole: they are written without a fraction.
#[derive(Clone, Debug, PartialEq)]
pub enum Values {
    Float(Vec<f64>),
    Whole(Vec<u64>),
}

/// One number of a row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    Float(f64),
    Whole(u64),
}

impl From<Number> for Value {
    fn from(number: Number) -> Self {
        match number {
            Number::Float(x) => x.into(),
            Number::Whole(x) => x.into(),
        }
    }
}

impl Rows {
    pub fn floats(width: usize, values: Vec<f64>) -> Self {
        Self { width, values: Values::Float(values) }
    }

    pub fn wholes(values: Vec<u64>) -> Self {
        Self { width: 1, values: Values::Whole(values) }
    }

    pub fn len(&self) -> usize {
        self.count() / self.width
    }

    pub fn is_empty(&self) -> bool {
        self.count() == 0
    }

    fn count(&self) -> usize {
        match &self.values {
            Values::Float(values) => values.len(),
            Values::Whole(values) => values.len(),
        }
    }

    /// The `index`th number in row order.
    pub fn number(&self, index: usize) -> Number {
        match &self.values {
            Values::Float(values) => Number::Float(values[index]),
            Values::Whole(values) => Number::Whole(values[index]),
        }
    }

    /// The given rows, in the given order.
    pub fn select(&self, rows: &[usize]) -> Self {
        fn pick<T: Copy>(values: &[T], rows: &[usize], width: usize) -> Vec<T> {
            rows.iter().flat_map(|row| values[row * width..(row + 1) * width].iter().copied()).collect()
        }
        let width = self.width;
        let values = match &self.values {
            Values::Float(values) => Values::Float(pick(values, rows, width)),
            Values::Whole(values) => Values::Whole(pick(values, rows, width)),
        };
        Self { width, values }
    }

    pub fn row_json(&self, row: usize) -> Value {
        if self.width == 1 {
            return self.number(row).into();
        }
        Value::Array((row * self.width..(row + 1) * self.width).map(|i| self.number(i).into()).collect())
    }

    pub fn to_json(&self) -> Value {
        Value::Array((0..self.len()).map(|row| self.row_json(row)).collect())
    }

    /// Read rows written as JSON: a scalar or a list of numbers per row.
    fn from_json(rows: &[Value]) -> Result<Self> {
        let width = match rows.first() {
            Some(Value::Array(row)) => row.len(),
            _ => 1,
        };
        let mut numbers = Vec::with_capacity(rows.len() * width);
        for row in rows {
            match row {
                Value::Array(row) if row.len() == width && width > 0 => numbers.extend(row),
                Value::Number(_) if width == 1 => numbers.push(row),
                _ => bail!("give buffer rows of {width} numbers"),
            }
        }
        if numbers.iter().all(|number| number.is_u64()) {
            return Ok(Self { width, values: Values::Whole(numbers.iter().filter_map(|n| n.as_u64()).collect()) });
        }
        let values = numbers.iter().map(|number| number.as_f64().context("give numeric buffer rows")).collect::<Result<_>>()?;
        Ok(Self { width, values: Values::Float(values) })
    }
}

impl Part {
    /// The part's lists in `simulation`, by field name.
    pub fn lists(&self) -> [(&'static str, &[String]); 3] {
        [("state", &self.state), ("init", &self.init), ("steps", &self.steps)]
    }
}

/// Rebuild a recorded solver from its record against a loaded scene, with the
/// builder `vork sim` ran. The scene may already hold the solver's expansion.
/// `words` gives a scene buffer's words as installation uploads them.
pub fn regenerate(record: &SolverRecord, scene: &Scene, words: BufferWords, base: &std::path::Path) -> Result<Part> {
    let builder = recorded(&record.library).with_context(|| {
        format!("unknown solver library {}; recorded solvers are {}", record.library, RECORDED.join(", "))
    })?;
    let name = solver_name(builder, &record.options)?;
    part(builder, Source::Typed(scene, words, base), &record.options, name)
}

/// Nodes whose geometry a recorded solver baked as fixed collision triangles.
/// Their materials must not displace that geometry.
pub fn fixed_nodes(record: &SolverRecord) -> Vec<String> {
    match record.library.as_str() {
        "sim/rigid" => rigid::fixed_nodes(&record.options),
        _ => Vec::new(),
    }
}

/// A scene buffer's words by buffer name, as installation uploads them:
/// inline rows as single precision or u32, or the authored range of its file.
/// During an identified export these are the export's captured words.
pub type BufferWords<'a> = &'a dyn Fn(&str) -> Result<std::sync::Arc<Vec<u32>>>;

/// What a builder may read of the scene it extends.
enum Source<'a> {
    /// A scene document, as `vork sim` receives it, and what the recorded
    /// solver this build replaces owns. Buffer files are read relative to the
    /// working directory.
    Document(&'a Value, Option<&'a Part>),
    /// A loaded scene, as admission holds it, and the words of its buffers:
    /// during an identified export, the export's captured words.
    Typed(&'a Scene, BufferWords<'a>, &'a std::path::Path),
    /// Reconstruct owned names without resolving the current scene inputs.
    /// The old document supplies the size of geometry-dependent expansions.
    Names(&'a Value),
}

impl Source<'_> {
    fn has_geometry(&self, name: &str) -> bool {
        match self {
            Self::Document(scene, _) => scene["geometry"].get(name).is_some(),
            Self::Typed(scene, _, _) => scene.geometry.contains_key(name),
            Self::Names(_) => true,
        }
    }

    fn has_program(&self, name: &str) -> bool {
        match self {
            Self::Document(scene, _) => scene["programs"].get(name).is_some(),
            Self::Typed(scene, _, _) => scene.programs.contains_key(name),
            Self::Names(_) => true,
        }
    }

    /// The scene clock's `dt` or `seed`, when it has one.
    fn clock(&self, key: &str) -> Result<Option<Value>> {
        Ok(match self {
            Self::Document(scene, _) => scene["simulation"].get(key).cloned(),
            Self::Typed(scene, _, _) => match (&scene.simulation, key) {
                (Some(sim), "dt") => Some(serde_json::to_value(&sim.dt)?),
                (Some(sim), "seed") => Some(sim.seed.into()),
                _ => None,
            },
            Self::Names(_) => None,
        })
    }

    /// The scene as typed nodes, geometry and tracks, with its buffer words.
    /// None for [`Source::Names`].
    fn collider_scene<'n, R>(
        &self,
        nodes: impl Iterator<Item = Result<&'n str>>,
        read: impl FnOnce(&Scene, BufferWords) -> Result<R>,
    ) -> Result<Option<R>> {
        match self {
            Self::Document(scene, replaced) => {
                let nodes = nodes.collect::<Result<HashSet<_>>>()?;
                let programs = replaced.and_then(|part| part.tables.get("programs"));
                let scene = rigid::collider_scene(scene, &nodes, programs)?;
                let words = rigid::ColliderWords::read(&scene, &nodes);
                read(&scene, &|name| words.get(name)).map(Some)
            }
            Self::Typed(scene, words, _) => read(scene, *words).map(Some),
            Self::Names(_) => Ok(None),
        }
    }
}

fn part(builder: &str, source: Source, options: &Map<String, Value>, name: &str) -> Result<Part> {
    let mut assembly = Assembly {
        source,
        part: Part {
            soft_body: None,
            smoke_column_candidates: None,
            soft_visuals:BTreeMap::new(),
            name: name.to_owned(),
            buffers: BTreeMap::new(),
            tables: BTreeMap::new(),
            nodes: Vec::new(),
            state: Vec::new(),
            init: Vec::new(),
            steps: Vec::new(),
            repeats: Vec::new(),
            dt: Value::Null,
            seed: Value::Null,
            added: json!({}),
        },
    };
    match builder {
        "smoke" => smoke::expand(&mut assembly, options)?,
        "rigid" => rigid::expand(&mut assembly, options)?,
        "soft" => soft::expand(&mut assembly, options)?,
        _ => bail!("unknown sim builder {builder}; use smoke, rigid or soft"),
    }
    ensure!(!assembly.part.dt.is_null(), "sim/{builder} scheduled no passes");
    Ok(assembly.part)
}

fn build(builder: &str, mut scene: Value, options: &Value, name: &str) -> Result<Value> {
    let library = format!("sim/{builder}");
    let record = recorded(&library).is_some();
    let map = options.as_object().with_context(|| format!("supply {builder} options"))?;
    if builder == "soft" {
        for solver in scene["simulation"]["solvers"].as_array().into_iter().flatten() {
            let existing = &solver["options"]["name"];
            if solver["library"] == library && existing != name {
                bail!("soft-to-soft contact is unsupported: solver {existing} already exists; simulate one soft body per scene");
            }
        }
    }
    // Build against the complete scene: a solver being replaced is still in
    // it, with everything that refers to it, such as tracks on its callback
    // controls. Its resources then leave and the new ones take their places.
    let replaced = if record { replaced(&scene, name)? } else { None };
    let mut part = part(builder, Source::Document(&scene, replaced.as_ref().map(|(_, owned)| owned)), map, name)?;
    let added = part.added.clone();
    let slot = match replaced {
        Some((index, owned)) => remove(&mut scene, index, &owned, &mut part),
        None => Slot::default(),
    };
    let mut recorded_options = options.clone();
    recorded_options["name"] = name.into();
    insert(&mut scene, part, &slot)?;
    if record {
        let solvers = &mut scene["simulation"]["solvers"];
        if solvers.is_null() {
            *solvers = json!([]);
        }
        let solvers = solvers.as_array_mut().context("give simulation.solvers as a list")?;
        let record = object([("library", library.into()), ("options", recorded_options)]);
        solvers.insert(slot.record.unwrap_or(solvers.len()), record);
    }
    // Move the values: json! would serialize the whole scene again.
    Ok(object([("scene", scene), ("result", object([("added", added)]))]))
}

fn object<const N: usize>(fields: [(&str, Value); N]) -> Value {
    Value::Object(fields.into_iter().map(|(key, value)| (key.to_owned(), value)).collect())
}

/// Where a replaced solver sat: its replacement takes the same place in the
/// records, the top-level nodes and each simulation list.
#[derive(Default)]
struct Slot {
    record: Option<usize>,
    nodes: Option<usize>,
    lists: BTreeMap<&'static str, usize>,
}

/// Running a recorded builder again under a recorded name rebuilds that
/// solver: its record's index and what the old expansion owned, even if
/// the current inputs would generate a different set of resources.
fn replaced(scene: &Value, name: &str) -> Result<Option<(usize, Part)>> {
    let Some(records) = scene["simulation"]["solvers"].as_array() else {
        return Ok(None);
    };
    let found: Vec<usize> = records.iter().enumerate()
        .filter(|(_, record)| record["options"]["name"] == name).map(|(i, _)| i).collect();
    let [index] = found[..] else {
        ensure!(found.is_empty(), "simulation.solvers records {name} {} times; remove all but one", found.len());
        return Ok(None);
    };
    let old: SolverRecord = serde_json::from_value(records[index].clone())
        .with_context(|| format!("simulation.solvers: malformed record for {name}"))?;
    let builder = recorded(&old.library)
        .with_context(|| format!("simulation.solvers: unknown solver library {}", old.library))?;
    let source = if builder == "soft" { Source::Document(scene, None) } else { Source::Names(scene) };
    let owned = part(builder, source, &old.options, name)
        .with_context(|| format!("the recorded options of solver {name} no longer build; remove the solver from the scene or choose another name"))?;
    Ok(Some((index, owned)))
}

/// The old expansion and record leave the scene, and the slot they held is
/// returned. The old solver's callback controls are the author's: a control
/// the new options leave as the old ones had it keeps its authored value
/// (and its tracks, which name the same material).
fn remove(scene: &mut Value, index: usize, owned: &Part, new: &mut Part) -> Slot {
    keep_controls(scene, owned, new);
    let mut slot = Slot { record: Some(index), ..Slot::default() };
    let tables = owned.tables.iter().map(|(kind, entries)| (kind.as_str(), entries.keys().collect::<Vec<_>>()))
        .chain([("buffers", owned.buffers.keys().collect())]);
    for (kind, keys) in tables {
        if let Some(table) = scene[kind].as_object_mut() {
            for key in keys {
                table.remove(key);
            }
        }
    }
    let nodes: HashSet<&str> = owned.nodes.iter().filter_map(|n| n["name"].as_str()).collect();
    if let Some(list) = scene["nodes"].as_array_mut() {
        slot.nodes = list.iter().position(|node| node["name"].as_str().is_some_and(|n| nodes.contains(n)));
        list.retain(|node| !node["name"].as_str().is_some_and(|n| nodes.contains(n)));
    }
    let sim = &mut scene["simulation"];
    let passes: HashSet<&str> = owned.init.iter().chain(&owned.steps).map(String::as_str).collect();
    let state: HashSet<&str> = owned.state.iter().map(String::as_str).collect();
    for key in ["state", "init", "steps"] {
        let owned = if key == "state" { &state } else { &passes };
        let ours = |entry: &Value| entry.as_str().is_some_and(|s| owned.contains(s));
        let Some(list) = sim[key].as_array() else { continue };
        let Some(first) = list.iter().position(ours) else { continue };
        slot.lists.insert(key, first);
        if key == "steps" {
            // The repeats over the old steps leave; the others keep their
            // steps, which close over the gap.
            let kept: Vec<usize> = list.iter().enumerate().filter(|(_, step)| !ours(step)).map(|(i, _)| i).collect();
            let index = |i: u64| kept.partition_point(|&k| (k as u64) < i) as u64;
            let steps = list.clone();
            if let Some(repeats) = sim["repeats"].as_array_mut() {
                repeats.retain(|repeat| {
                    let range = repeat["start"].as_u64().unwrap_or(0)..repeat["end"].as_u64().unwrap_or(0);
                    !range.into_iter().any(|i| steps.get(i as usize).is_some_and(ours))
                });
                for repeat in repeats {
                    for field in ["start", "end"] {
                        if let Some(i) = repeat[field].as_u64() {
                            repeat[field] = index(i).into();
                        }
                    }
                }
            }
        }
        sim[key].as_array_mut().unwrap().retain(|entry| !ours(entry));
    }
    sim["solvers"].as_array_mut().unwrap().remove(index);
    slot
}

/// Carry a replaced solver's authored callback controls into its rebuild,
/// unless the new options change them. A control the author deleted stays
/// deleted: absence is authored too, and selects the program's initializer.
fn keep_controls(scene: &Value, old: &Part, new: &mut Part) {
    let callbacks = |part: &Part| -> HashSet<String> {
        part.tables.get("programs").into_iter().flatten()
            .filter(|(_, program)| program.get("sim_callback").is_some()).map(|(name, _)| name.clone()).collect()
    };
    let (old_callbacks, new_callbacks) = (callbacks(old), callbacks(new));
    let Some(materials) = new.tables.get_mut("materials") else { return };
    for (name, material) in materials {
        let Some(program) = material["program"].as_str() else { continue };
        let requested = |part: &Part| part.tables.get("materials").and_then(|m| m.get(name)).map(|m| m["inputs"].clone());
        let (Some(authored), Some(before)) = (scene["materials"][name]["inputs"].as_object(), requested(old)) else { continue };
        if !new_callbacks.contains(program) || !old_callbacks.contains(program)
            || scene["materials"][name]["program"] != program {
            continue;
        }
        let Some(inputs) = material["inputs"].as_object_mut() else { continue };
        let controls: std::collections::BTreeSet<String> = authored.keys()
            .chain(before.as_object().into_iter().flat_map(|before| before.keys()))
            .chain(inputs.keys())
            .filter(|input| !input.starts_with("__vork_sim_")).cloned().collect();
        for input in controls {
            if before.get(&input) != inputs.get(&input) {
                continue;
            }
            match authored.get(&input) {
                Some(value) => inputs.insert(input, value.clone()),
                None => inputs.remove(&input),
            };
        }
    }
}

/// Add a part to the scene on the scene clock: its resources, and its nodes
/// and passes at the slot a replaced solver held, else after the scene's own.
fn insert(scene: &mut Value, part: Part, slot: &Slot) -> Result<()> {
    fn contains_node(nodes: &[Value], name: &str) -> bool {
        nodes.iter().any(|node| {
            node["name"].as_str() == Some(name)
                || node["children"]
                    .as_array()
                    .is_some_and(|children| contains_node(children, name))
        })
    }
    let buffers = part.buffers.into_iter().map(|(key, buffer)| (key, buffer.to_json())).collect();
    for (kind, entries) in part.tables.into_iter().chain([("buffers".to_owned(), buffers)]) {
        if entries.is_empty() {
            continue;
        }
        if scene.get(&kind).is_none() {
            scene[&kind] = json!({});
        }
        let table = scene[&kind]
            .as_object_mut()
            .with_context(|| format!("give {kind} a name-to-resource map"))?;
        for (key, value) in entries {
            ensure!(
                !table.contains_key(&key),
                "duplicate {kind} name {key}; choose a distinct name"
            );
            table.insert(key, value);
        }
    }
    if !part.nodes.is_empty() {
        if scene.get("nodes").is_none() {
            scene["nodes"] = json!([]);
        }
        let nodes = scene["nodes"]
            .as_array_mut()
            .context("give nodes as a list")?;
        for node in &part.nodes {
            let key = node["name"].as_str().unwrap_or_default();
            ensure!(
                !contains_node(nodes, key),
                "duplicate node {key}; choose a distinct name"
            );
        }
        let at = slot.nodes.unwrap_or(nodes.len()).min(nodes.len());
        nodes.splice(at..at, part.nodes);
    }
    let clock = &mut scene["simulation"];
    if clock.is_null() {
        *clock = json!({});
    }
    ensure!(clock.is_object(), "give simulation an object");
    if clock.get("t0").is_none() {
        clock["t0"] = 0.into();
    }
    if let Some(old) = clock.get("dt") {
        let old: vork_time::Clock = serde_json::from_value(old.clone()).context("give dt positive finite seconds")?;
        let new: vork_time::Clock = serde_json::from_value(part.dt.clone())?;
        ensure!(old.exact() == new.exact(), "use the scene dt");
    }
    ensure!(
        clock.get("seed").is_none_or(|old| old == &part.seed),
        "use the scene seed"
    );
    clock["dt"] = part.dt;
    clock["seed"] = part.seed;
    for key in ["state", "init", "steps"] {
        if clock.get(key).is_none() {
            clock[key] = json!([]);
        }
    }
    let schedule: vork_scene::v2::Simulation =
        serde::Deserialize::deserialize(&*clock).context("simulation")?;
    ensure!(schedule.t0.as_f32().is_finite(), "simulation.t0: give finite seconds");
    let mut offset = 0;
    let added = part.steps.len() as u64;
    for (key, entries) in [("state", part.state), ("init", part.init), ("steps", part.steps)] {
        let list = clock[key]
            .as_array_mut()
            .context("give simulation ordered state, init and steps lists")?;
        let at = slot.lists.get(key).copied().unwrap_or(list.len()).min(list.len());
        list.splice(at..at, entries.into_iter().map(Value::from));
        if key == "steps" {
            offset = at as u64;
        }
    }
    if added > 0 || !part.repeats.is_empty() {
        if clock.get("repeats").is_none() {
            clock["repeats"] = json!([]);
        }
        let repeats = clock["repeats"]
            .as_array_mut()
            .context("give simulation an ordered repeats list")?;
        // Later repeats move past the inserted steps; none may span them.
        let mut before = 0;
        for repeat in repeats.iter_mut() {
            let start = repeat["start"].as_u64().context("repeat step index")?;
            let end = repeat["end"].as_u64().context("repeat step index")?;
            ensure!(!(start < offset && offset < end), "simulation.repeats [{start}, {end}) spans the solver's steps; end it before them or start it after");
            if start < offset {
                before += 1;
            } else {
                repeat["start"] = (start + added).into();
                repeat["end"] = (end + added).into();
            }
        }
        let mut own = Vec::with_capacity(part.repeats.len());
        for mut repeat in part.repeats {
            for field in ["start", "end"] {
                repeat[field] = (repeat[field].as_u64().context("repeat step index")? + offset).into();
            }
            own.push(repeat);
        }
        repeats.splice(before..before, own);
        if repeats.is_empty() {
            clock.as_object_mut().unwrap().remove("repeats");
        }
    }
    Ok(())
}

struct Assembly<'a> {
    source: Source<'a>,
    part: Part,
}
impl Assembly<'_> {
    fn resource(&self, local: &str) -> String {
        format!("{}_{}", self.part.name, local)
    }

    fn add_buffer(&mut self, local: &str, buffer: Buffer) -> Result<()> {
        let key = self.resource(local);
        ensure!(
            !self.part.buffers.contains_key(&key),
            "duplicate buffers name {key}; choose a distinct name"
        );
        self.part.buffers.insert(key.clone(), buffer);
        self.receipt("buffers", key);
        Ok(())
    }

    /// Add a buffer given as scene JSON.
    fn add_json_buffer(&mut self, local: &str, buffer: &Value) -> Result<()> {
        let element_type = serde_json::from_value(buffer["type"].clone()).context("give the buffer a type")?;
        let dims = buffer.get("dims").map(|dims| serde_json::from_value(dims.clone())).transpose()?;
        let rows = buffer.get("data").map(|rows| Rows::from_json(rows.as_array().context("give buffer data as rows")?)).transpose()?;
        self.add_buffer(local, Buffer { element_type, dims, rows })
    }

    fn add(&mut self, kind: &str, local: &str, mut value: Value) -> Result<()> {
        ensure!(kind != "buffers", "add buffers as typed rows");
        let key = self.resource(local);
        if kind == "nodes" {
            ensure!(
                !self.part.nodes.iter().any(|node| node["name"] == key.as_str()),
                "duplicate node {key}; choose a distinct name"
            );
            value["name"] = key.clone().into();
            self.part.nodes.push(value);
        } else {
            let table = self.part.tables.entry(kind.to_owned()).or_default();
            ensure!(
                !table.contains_key(&key),
                "duplicate {kind} name {key}; choose a distinct name"
            );
            table.insert(key.clone(), value);
        }
        self.receipt(kind, key);
        Ok(())
    }

    fn receipt(&mut self, kind: &str, key: String) {
        if self.part.added.get(kind).is_none() {
            self.part.added[kind] = json!([]);
        }
        self.part.added[kind].as_array_mut().unwrap().push(key.into());
    }

    /// The rows of a buffer this part added earlier.
    fn added_rows(&self, local: &str) -> Option<&Rows> {
        self.part.buffers.get(&self.resource(local))?.rows.as_ref()
    }

    fn simulation_dt(&self, options: &Map<String, Value>) -> Result<(Value, vork_time::Clock)> {
        let dt = match options.get("dt") {
            Some(dt) => dt.clone(),
            None => self.source.clock("dt")?.unwrap_or(json!("1/240")),
        };
        let parsed: vork_time::Clock =
            serde_json::from_value(dt.clone()).context("give dt positive finite seconds")?;
        ensure!(
            vork_scene::v2::Simulation::valid_dt(&parsed),
            "give dt positive finite binary32 seconds"
        );
        Ok((dt, parsed))
    }

    fn append_schedule(&mut self, options: &Map<String, Value>, schedule: &Value) -> Result<()> {
        let (dt, _) = self.simulation_dt(options)?;
        let seed = match options.get("seed") {
            Some(seed) => seed.clone(),
            None => self.source.clock("seed")?.unwrap_or(json!(1)),
        };
        ensure!(
            seed.as_u64().is_some_and(|x| x <= u32::MAX.into()),
            "give seed a u32"
        );
        self.part.dt = dt;
        self.part.seed = seed;
        for (key, list) in [("state", &mut self.part.state), ("init", &mut self.part.init), ("steps", &mut self.part.steps)] {
            for local in schedule[key].as_array().unwrap() {
                list.push(format!("{}_{}", self.part.name, local.as_str().unwrap()));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulation_request_and_smoke_and_soft_options_use_shared_suggestions() {
        let scene = json!({"version":2,"nodes":[],"programs":{"wind":{"file":"wind.slang"}}});
        for (kind, pointer, key, suggestion, path) in [
            ("rigid", "", "optinos", "options", "request"),
            ("soft", "/options", "bdy", "body", "options"),
            ("smoke", "/options", "extintion", "extinction", "options"),
            ("smoke", "/options/domain", "resoluton", "resolution", "options.domain"),
            ("smoke", "/options/source/0", "rtae", "rate", "options.source[0]"),
            ("smoke", "/options/source/1", "progam", "program", "options.source[1]"),
            ("smoke", "/options/modifier", "progam", "program", "options.modifier"),
            ("smoke", "/options/force", "progam", "program", "options.force"),
        ] {
            let mut request = json!({"scene":scene,"options":{"name":"test"}});
            if kind == "smoke" {
                request["options"] = json!({"name":"test",
                    "domain":{"origin":[0,0,0],"size":[1,1,1],"resolution":[2,2,2]},
                    "source":[{"rate":[1,0,0]},{"program":"wind"}],
                    "modifier":{"program":"wind"},"force":{"program":"wind"}});
            }
            request.pointer_mut(pointer).unwrap()[key] = json!(0);
            let error = evaluate(kind, &request.to_string()).unwrap_err().to_string();
            assert!(error.contains(&format!("{path}: unknown")) &&
                error.contains(&format!("option {key:?}; did you mean {suggestion:?}?")), "{error}");
        }
        let error = evaluate("smoke", &json!({"scene":scene, "options":{
            "name":"test","source":{"progam":"wind"}
        }}).to_string()).unwrap_err().to_string();
        assert!(error.contains("options.source: unknown smoke option \"progam\"; did you mean \"program\"?"), "{error}");
    }

    #[test]
    fn rigid_builder_seeds_the_initial_overlap_receipt_for_one_body() -> Result<()> {
        let request = json!({
            "scene":{"version":2,"geometry":{"box":{"std":"box"}},"nodes":[]},
            "options":{"name":"rig","body":[{"geometry":"box","shape":{"type":"box","size":[1,1,1]}}]}
        });
        let reply = evaluate("rigid", &request.to_string())?;
        let receipt = &reply["scene"]["buffers"]["rig_initial_overlap"];
        assert_eq!(receipt["dims"], json!([3, 1, 1]));
        assert_eq!(receipt["data"], json!([u32::MAX, 0, 0]));
        Ok(())
    }

    #[test]
    fn rigid_options_refuse_unknown_keys_with_their_path_and_a_suggestion() {
        let request = json!({
            "scene":{"version":2,"geometry":{"box":{"std":"box"}},"nodes":[]},
            "options":{"name":"rig","body":[{"geometry":"box","shape":{"type":"box","size":[1,1,1]}}]}
        });
        for (pointer, key, value, path, expected) in [
            ("/options", "gravty", json!(0), "options", "gravity"),
            ("/options/body/0", "velocty", json!([0,0,0]), "options.body[0]", "velocity"),
            ("/options/body/0/shape", "szie", json!([1,1,1]), "options.body[0].shape", "size"),
            ("/options/collider/0", "friciton", json!(0), "options.collider[0]", "friction"),
            ("/options/collider/0/shape", "tyep", json!("triangle_mesh"), "options.collider[0].shape", "type"),
            ("/options/force", "progam", json!("wind"), "options.force", "program"),
        ] {
            let mut input = request.clone();
            input["options"]["collider"] = json!([{"node":"floor","shape":{"type":"triangle_mesh"}}]);
            input["options"]["force"] = json!({});
            input.pointer_mut(pointer).unwrap()[key] = value;
            let error = evaluate("rigid", &input.to_string()).unwrap_err().to_string();
            assert!(error.contains(&format!("{path}: unknown rigid option {key:?}; did you mean {expected:?}?")), "{error}");
        }

        let mut input = request;
        input["options"]["absolutely_unrelated"] = json!(true);
        let error = evaluate("rigid", &input.to_string()).unwrap_err().to_string();
        assert!(error.contains("options: unknown rigid option \"absolutely_unrelated\""), "{error}");
        assert!(!error.contains("did you mean"), "{error}");
    }

    #[test]
    fn rigid_shape_type_is_checked_before_variant_fields() {
        let request = json!({
            "scene":{"version":2,"geometry":{"box":{"std":"box"}},"nodes":[]},
            "options":{"name":"rig","body":[{"geometry":"box","shape":{"type":"box","size":[1,1,1]}}],
                "collider":[{"node":"floor","shape":{"type":"triangle_mesh"}}]}
        });
        for (pointer, path, valid) in [
            ("/options/body/0/shape", "options.body[0].shape.type",
                "box, sphere, convex_hull"),
            ("/options/collider/0/shape", "options.collider[0].shape.type",
                "box, sphere, convex_hull, triangle_mesh"),
        ] {
            let mut input = request.clone();
            *input.pointer_mut(pointer).unwrap() = json!({"type":"spherr","radius":1});
            let error = evaluate("rigid", &input.to_string()).unwrap_err().to_string();
            assert!(error.contains(&format!("{path}: unknown collision shape type \"spherr\"; expected {valid}")), "{error}");
        }

        let mut input = request;
        input["options"]["body"][0]["shape"] = json!({"type":"triangle_mesh"});
        let error = evaluate("rigid", &input.to_string()).unwrap_err().to_string();
        assert!(error.contains("options.body[0].shape.type: unknown collision shape type \"triangle_mesh\"; expected box, sphere, convex_hull"), "{error}");
    }

    #[test]
    fn rigid_completes_and_checks_the_schedule_with_or_without_mesh_colliders() {
        let mut request = json!({
            "scene":{"version":2,"geometry":{"box":{"std":"box"}},
                "nodes":[{"type":"mesh","name":"floor","geometry":{"std":"box"}}],
                "simulation":{"t0":3}},
            "options":{"name":"run","body":[{"geometry":"box","shape":{"type":"box","size":[1,1,1]}}],
                "collider":[{"node":"floor","shape":{"type":"triangle_mesh"}}]}
        });
        let mut malformed = request.clone();
        malformed["scene"]["nodes"][0]["geometrry"] = json!("box");
        let error = evaluate("rigid", &malformed.to_string()).unwrap_err().to_string();
        assert!(error.starts_with("run:") && error.contains("nodes[0]")
            && error.contains("geometrry") && error.contains("did you mean"), "{error}");

        for collider in [request["options"]["collider"].clone(), json!([])] {
            request["options"]["collider"] = collider;
            request["scene"]["simulation"] = json!({"t0":3});
            let response = evaluate("rigid", &request.to_string()).unwrap();
            assert_eq!(response["scene"]["simulation"]["t0"], 3);
            assert_eq!(response["scene"]["simulation"]["dt"], "1/240");

            request["scene"]["simulation"]["unexpected"] = json!(1);
            let error = evaluate("rigid", &request.to_string()).unwrap_err().to_string();
            assert!(error.starts_with("run:") && error.contains("unexpected"), "{error}");
        }
    }

    #[test]
    fn rigid_fixed_mesh_rejects_mass_and_accepts_shared_collider_options() {
        let mut request = json!({
            "scene":{"version":2,"geometry":{"box":{"std":"box"},"floor_mesh":{"attributes":{
                "POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,0,1]]}
            }}},"nodes":[{"type":"mesh","name":"floor","geometry":"floor_mesh"}]},
            "options":{"name":"rig","body":[{"geometry":"box","shape":{"type":"box","size":[1,1,1]}}],
                "collider":[{"node":"floor","shape":{"type":"triangle_mesh"},"bounciness":0.5}]}
        });
        evaluate("rigid", &request.to_string()).unwrap();

        request["options"]["collider"][0]["mass"] = json!(2);
        let error = evaluate("rigid", &request.to_string()).unwrap_err().to_string();
        assert!(error.contains("options.collider[0]: unknown rigid option \"mass\""), "{error}");

        request["options"]["collider"][0]["shape"] = json!({"type":"box","size":[1,1,1]});
        evaluate("rigid", &request.to_string()).unwrap();
    }

    #[test]
    fn rigid_degenerate_triangle_names_its_node_and_geometry() {
        let request = json!({
            "scene":{"version":2,"geometry":{"box":{"std":"box"},"ramp_mesh":{"attributes":{
                "POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[2,0,0]]}
            }}},"nodes":[{"type":"mesh","name":"ramp","geometry":"ramp_mesh"}]},
            "options":{"name":"rig","body":[{"geometry":"box","shape":{"type":"box","size":[1,1,1]}}],
                "collider":[{"node":"ramp","shape":{"type":"triangle_mesh"}}]}
        });
        let error = evaluate("rigid", &request.to_string()).unwrap_err().to_string();
        assert!(error.contains("triangle_mesh collider \"ramp\" (geometry \"ramp_mesh\"): degenerate fixed mesh triangle 0"), "{error}");
    }

    /// The builder writes the scenes #4107's builder wrote, number for number:
    /// admission compares numbers by value, so a respelled interval would
    /// refuse every solver built before typed rows.
    #[test]
    fn the_interval_row_keeps_its_single_precision_spelling() {
        let scene = json!({"version":2,"geometry":{"box":{"attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}},"nodes":[]});
        let options = json!({"name":"rig","dt":"1/240","body":[{"geometry":"box","shape":{"type":"box","size":[1,1,1]}}]});
        let built = build("rigid", scene, &options, "rig").unwrap();
        assert_eq!(built["scene"]["buffers"]["rig_advance"]["data"].to_string(), "[0.004166667]");
        assert_eq!(built["scene"]["materials"]["rig_free_velocity"]["inputs"]["interval"].to_string(), "0.004166667");
    }

    /// Audit 226, ownership: removal derives what a recorded solver owns
    /// from its options alone. That must be exactly what the builder makes
    /// from the scene, whatever the meshes hold.
    #[test]
    fn ownership_from_the_record_matches_the_expansion() {
        fn names(part: &Part) -> Vec<String> {
            let mut names: Vec<String> = part.buffers.keys().cloned()
                .chain(part.tables.iter().flat_map(|(kind, table)| table.keys().map(move |key| format!("{kind}.{key}"))))
                .chain(part.nodes.iter().map(|node| format!("node {}", node["name"])))
                .chain(part.lists().into_iter().flat_map(|(list, entries)| entries.iter().map(move |entry| format!("{list}: {entry}"))))
                .collect();
            names.sort();
            names
        }
        let grid = |n: usize| -> Value {
            let points: Vec<Value> = (0..=n).flat_map(|i| (0..=n).map(move |j| json!([i, 0, j]))).collect();
            let index: Vec<usize> = (0..n).flat_map(|i| (0..n).flat_map(move |j| {
                let a = i * (n + 1) + j;
                [a, a + 1, a + n + 2, a, a + n + 2, a + n + 1]
            })).collect();
            json!({"attributes":{"POSITION":{"type":"vec3","data":points}},"indices":{"type":"u32","data":index}})
        };
        let scene = json!({"version":2,"programs":{"wind":{"source":"import sim; public struct Inputs { float strength; }; public float3 force(Point p, Inputs i) { return float3(i.strength, 0, 0); }"}},
            "geometry":{"box":{"std":"box"},"one":grid(1),"many":grid(6)},
            "nodes":[{"type":"mesh","name":"a","geometry":"one"},{"type":"mesh","name":"b","geometry":"many"}]});
        for (body, colliders) in [
            (json!({"type":"box","size":[1,1,1]}), json!([{"node":"a","shape":{"type":"triangle_mesh"}}])),
            (json!({"type":"box","size":[1,1,1]}), json!([{"node":"b","shape":{"type":"triangle_mesh"}},{"node":"a","shape":{"type":"triangle_mesh"}}])),
            (json!({"type":"sphere","radius":0.5}), json!([{"node":"b","shape":{"type":"triangle_mesh"}},{"node":"a","shape":{"type":"sphere","radius":1},"translation":[3,0,0]}])),
        ] {
            let options = json!({"name":"rig","body":[{"geometry":"box","shape":body}],"collider":colliders,
                "force":{"program":"wind","inputs":{"strength":1}}});
            let options = options.as_object().unwrap();
            let built = part("rigid", Source::Document(&scene, None), options, "rig").unwrap();
            let owned = part("rigid", Source::Names(&Value::Null), options, "rig").unwrap();
            assert_eq!(names(&owned), names(&built), "{options:?}");
        }
    }

    #[test]
    fn adding_a_second_soft_solver_is_refused_before_body_lookup() {
        let scene = json!({"version":2, "nodes":[], "simulation":{"solvers":[
            {"library":"sim/soft", "options":{"name":"fabric","body":"patch"}}
        ]}});
        let error = build("soft", scene, &json!({"body":"other_patch"}), "second").unwrap_err();
        assert!(error.to_string().contains("simulate one soft body per scene"), "{error}");
    }

    #[test]
    fn two_domains_append_to_one_clock_and_keep_separate_bindings() {
        let scene = json!({"version":2, "nodes":[], "programs":{"gust":{"file":"gust.slang"}}});
        let a = build("smoke", scene, &json!({"dt":"1/120"}), "first").unwrap();
        let b = build("smoke", a["scene"].clone(), &json!({}), "second").unwrap();
        let scene = &b["scene"];
        assert_eq!(scene["simulation"]["dt"], "1/120");
        assert_eq!(scene["nodes"].as_array().unwrap().len(), 2);
        let stages=["prepare_support","mark_support","tile_count","tile_offsets","tile_scatter",
            "tile_neighbours","advect","centre_velocity"];
        let expected:Vec<_>=["first","second"].into_iter().flat_map(|prefix|
            stages.iter().map(move |stage|format!("{prefix}_{stage}"))).collect();
        assert_eq!(scene["simulation"]["init"],json!(expected));
        for prefix in ["first","second"] {
            let source=scene["programs"][format!("{prefix}_forces")]["source"].as_str().unwrap();
            assert!(source.contains("sim/smoke/forces.slang") && source.contains("sparse_cell_pass"));
        }
        assert_eq!(
            scene["materials"]["second_advect"]["inputs"]["d"]["buffer"],
            "second_density"
        );
        let rebuilt=build("smoke",scene.clone(),&json!({}),"second").unwrap();
        assert_eq!(rebuilt["scene"]["simulation"],scene["simulation"]);
    }
    #[test]
    fn a_scene_path_is_refused_with_the_object_it_needs() {
        for request in [
            r#"{"scene":"base.json","options":{"name":"ink"}}"#,
            r#"{"scene":[],"options":{"name":"ink"}}"#,
        ] {
            let error = evaluate("smoke", request).unwrap_err().to_string();
            assert!(error.contains("request.scene must be a JSON object"), "{error}");
            assert!(error.contains("pass the request file as the command argument"), "{error}");
        }
    }
    #[test]
    fn staged_setup_scene_validates_its_buffer_shapes_and_bindings() {
        let recipe = smoke_callback_setup_scene().unwrap();
        let scene = vork_scene::v2::Scene::from_json_for_export(recipe.as_bytes(), recipe.as_bytes(), None).unwrap();
        let domain = scene.buffers["setup_domain"].data.as_ref().unwrap();
        assert_eq!(domain.len(), 2);
        assert!(domain.iter().all(|v| v.as_array().unwrap().len() == 3));

        let velocity = &scene.buffers["setup_velocity_centred"];
        assert_eq!(velocity.element_type, BufferType::Vec3);
        assert_eq!(velocity.dims, Some([512,1,1]));
        assert_eq!(scene.geometry["setup_volume"].tile_grid.as_ref().unwrap().dimensions,[2,2,2]);
        let simulation = scene.simulation.as_ref().unwrap();
        assert!(simulation.state.iter().any(|name| name == "setup_velocity_centred"));
        assert!(simulation.init.iter().any(|name| name == "setup_tile_scatter"));
        assert!(simulation.steps.iter().all(|name| name != "setup_tile_scatter"));
        assert_eq!(simulation.init.last().map(String::as_str), Some("setup_centre_velocity"));
        assert_eq!(simulation.steps.last().map(String::as_str), Some("setup_centre_velocity"));
    }
    #[test]
    fn smoke_colliders_regenerate_from_recorded_options() -> Result<()> {
        for geometry in ["box", "sphere"] {
            let request = json!({
                "scene":{"version":2,"geometry":{"mesh":{"std":geometry}},
                         "nodes":[{"type":"mesh","name":"wall","geometry":"mesh"}],
                         "animation":[{"tracks":[{"path":["nodes","wall","translation"],
                             "keys":[[0,[0,0,0]],[1,[0.1,0,0]]]}]}]},
                "options":{"name":"gas","collider":["wall"]}
            });
            let built = evaluate("smoke", &request.to_string())?;
            let scene = &built["scene"];
            let rebuild = json!({"scene":scene,"options":scene["simulation"]["solvers"][0]["options"]});
            assert_eq!(evaluate("smoke", &rebuild.to_string())?["scene"], *scene);

            for dispatch in [Value::Null, json!("damaged")] {
                let mut damaged = rebuild.clone();
                damaged["scene"]["programs"]["gas_collider_0_support"]["dispatch"] = dispatch;
                assert_eq!(evaluate("smoke", &damaged.to_string())?["scene"], *scene);
            }

            let mut damaged = rebuild.clone();
            damaged["scene"]["buffers"]["gas_collider_0_refit_order"]["data"] = json!([]);
            assert_eq!(evaluate("smoke", &damaged.to_string())?["scene"], *scene);

            for sidecar in [false, true] {
                let mut damaged = rebuild.clone();
                let buffers = damaged["scene"]["buffers"].as_object_mut().unwrap();
                if sidecar {
                    buffers.insert("gas_collider_0_nodes".into(), json!({"type":"uvec3","file":"missing.bin"}));
                } else {
                    buffers.remove("gas_collider_0_nodes");
                }
                assert_eq!(evaluate("smoke", &damaged.to_string())?["scene"], *scene);
            }
            let init = scene["simulation"]["init"].as_array().unwrap();
            let first = init.iter().position(|pass| pass == "gas_collider_0_refit_level_0").unwrap();
            let depth = init[first..].iter().take_while(|pass|
                pass.as_str().unwrap().starts_with("gas_collider_0_refit_level_")).count();
            let next = format!("gas_collider_0_refit_level_{depth}");
            let original = "gas_collider_0_refit_level_0";
            let mut damaged = rebuild.clone();
            assert!(damaged["scene"]["materials"].as_object_mut().unwrap().remove(original).is_some());
            assert_eq!(evaluate("smoke", &damaged.to_string())?["scene"], *scene);

            if geometry == "sphere" {
                assert!(depth > 1);
                // Remove an entire level, leaving the higher levels in the generated block.
                for missing in [0, depth / 2] {
                    let mut damaged = rebuild.clone();
                    let pass = format!("gas_collider_0_refit_level_{missing}");
                    for table in ["programs", "materials"] {
                        assert!(damaged["scene"][table].as_object_mut().unwrap().remove(&pass).is_some());
                    }
                    damaged["scene"]["simulation"]["init"].as_array_mut().unwrap()
                        .retain(|entry| *entry != pass);
                    assert_eq!(evaluate("smoke", &damaged.to_string())?["scene"], *scene);
                    damaged["scene"]["simulation"]["steps"].as_array_mut().unwrap()
                        .retain(|entry| *entry != pass);
                    assert_eq!(evaluate("smoke", &damaged.to_string())?["scene"], *scene);
                }
            }

            // An authored pass may reuse the shader and all four collider buffers.
            let pass = "gas_collider_0_refit_level_99";
            let mut edited = rebuild.clone();
            let authored = &mut edited["scene"];
            authored["programs"][pass] = scene["programs"][original].clone();
            let mut material = scene["materials"][original].clone();
            material["program"] = json!(pass);
            material["inputs"]["offset"] = json!(1);
            authored["materials"][pass] = material;
            let mut expected = authored.clone();
            expected["simulation"]["init"].as_array_mut().unwrap().push(json!(pass));
            let columns = init.iter().position(|entry| entry == "gas_collider_0_columns").unwrap();
            for position in [init.len(), columns] {
                let mut placed = edited.clone();
                placed["scene"]["simulation"]["init"].as_array_mut().unwrap().insert(position, json!(pass));
                assert_eq!(evaluate("smoke", &placed.to_string())?["scene"], expected);
            }

            // A consecutive name alone cannot claim another pass over level zero's range.
            for width in [scene["programs"][original]["dispatch"].clone(), json!(0)] {
                let mut edited = rebuild.clone();
                let authored = &mut edited["scene"];
                authored["programs"][&next] = scene["programs"][original].clone();
                authored["programs"][&next]["dispatch"] = width.clone();
                authored["materials"][&next] = scene["materials"][original].clone();
                authored["materials"][&next]["program"] = json!(next);
                if width == 0 {
                    authored["materials"][&next]["inputs"]["offset"] =
                        json!(scene["buffers"]["gas_collider_0_refit_order"]["data"].as_array().unwrap().len());
                }
                authored["simulation"]["init"].as_array_mut().unwrap().push(json!(next));
                assert_eq!(evaluate("smoke", &edited.to_string())?["scene"], edited["scene"]);
            }

            for (pass, position) in [("gas_collider_0_refit_level_99", init.len()),
                (next.as_str(), first + depth), ("authored_init", first)] {
                for change_source in [false, true] {
                    let mut edited = rebuild.clone();
                    let authored = &mut edited["scene"];
                    let mut program = authored["programs"][original].clone();
                    let mut material = authored["materials"][original].clone();
                    material["program"] = json!(pass);
                    if change_source {
                        program["source"] = json!("struct Inputs {}; void compute(ComputeContext tick, Inputs i) {}");
                    } else {
                        material["inputs"]["lower"]["buffer"] = json!("gas_collider_0_upper");
                    }
                    authored["programs"][pass] = program;
                    authored["materials"][pass] = material;
                    authored["simulation"]["init"].as_array_mut().unwrap().insert(position, json!(pass));
                    let mut expected_scene = authored.clone();
                    let repaired = &evaluate("smoke", &edited.to_string())?["scene"];
                    let mut expected = init.clone();
                    expected.push(json!(pass));
                    expected_scene["simulation"]["init"] = json!(expected);
                    assert_eq!(repaired, &expected_scene);
                }
            }
            let mut legacy = rebuild.clone();
            legacy["scene"]["materials"]["gas_collider_0_clear_mask"]["inputs"]
                .as_object_mut().unwrap().remove("incoming_crossings");
            let authored = "gas_collider_0_incoming_crossings";
            legacy["scene"]["buffers"].as_object_mut().unwrap().remove("gas_collider_0_end_crossings");
            legacy["scene"]["simulation"]["state"].as_array_mut().unwrap().retain(|v|
                v != authored && v != "gas_collider_0_end_crossings");
            legacy["scene"]["buffers"][authored] = json!({"type":"u32","data":[42]});
            let (_, owned) = replaced(&legacy["scene"], "gas")?.unwrap();
            assert!(!owned.buffers.contains_key(authored));
            let error = evaluate("smoke", &legacy.to_string()).unwrap_err();
            assert!(format!("{error:#}").contains(authored), "{error:#}");

            // Replace the mesh before rebuilding. The removed refit passes
            // belong to the previous tree, including its deepest levels.
            if geometry == "sphere" {
                let mut changed = rebuild;
                changed["scene"]["geometry"]["mesh"] = json!({"std":"box"});
                let mut fresh = request.clone();
                fresh["scene"]["geometry"]["mesh"] = json!({"std":"box"});
                assert_eq!(evaluate("smoke", &changed.to_string())?["scene"],
                           evaluate("smoke", &fresh.to_string())?["scene"]);
            }
        }
        Ok(())
    }

    #[test]
    fn smoke_replaces_a_union_when_a_fixed_wall_becomes_animated() -> Result<()> {
        let request = json!({"scene":{"version":2,"geometry":{"box":{"std":"box"}},
            "nodes":[{"type":"mesh","geometry":"box","name":"a"},
                     {"type":"mesh","geometry":"box","name":"b","translation":[0.25,0,0]}]},
            "options":{"name":"gas","collider":["a","b"]}});
        let built = evaluate("smoke", &request.to_string())?;
        assert!(built["scene"]["buffers"].get("gas_collider_0_fixed_positions").is_some());
        let mut rebuild = json!({"scene":built["scene"],"options":request["options"]});
        assert_eq!(evaluate("smoke",&rebuild.to_string())?["scene"], built["scene"]);
        let animation = json!([{"tracks":[{"path":["nodes","b","translation"],"keys":[[0,[0.25,0,0]],[1,[1,0,0]]]}]}]);
        rebuild["scene"]["animation"] = animation.clone();
        let mut fresh = request;
        fresh["scene"]["animation"] = animation;
        assert_eq!(evaluate("smoke",&rebuild.to_string())?["scene"], evaluate("smoke",&fresh.to_string())?["scene"]);
        Ok(())
    }

    #[test]
    fn smoke_contract() {
        let cases: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../libraries/sim/smoke/contract-cases.json"
        ))
        .unwrap();
        for case in cases {
            let mut options = case["options"].clone();
            options["name"] = "gas".into();
            let reply = evaluate(
                "smoke",
                &json!({"scene": case.get("scene").cloned().unwrap_or(json!({})), "options": options}).to_string(),
            );
            if let Some(error) = case["error"].as_str() {
                let message = reply.unwrap_err().to_string();
                assert!(message.contains(error), "{case}: {message}");
            } else {
                let reply = reply.unwrap_or_else(|error| panic!("{case}: {error:#}"));
                if let Some(prefix) = case["steps"].as_array() {
                    let actual = reply["scene"]["simulation"]["steps"].as_array().unwrap();
                    for (step, expected) in actual.iter().zip(prefix) {
                        assert_eq!(step.as_str().unwrap(), format!("gas_{}",expected.as_str().unwrap()));
                    }
                    assert!(actual.len() >= prefix.len());
                }
            }
        }
    }
}
