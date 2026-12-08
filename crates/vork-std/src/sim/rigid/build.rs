use vork_scene::libraries::rigid_receipt as receipt;
use super::check_keys;
use super::solids::{CollisionShape, Columns, column};
use crate::sim::{Assembly, Buffer, Rows};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The bundled recipe, parsed once per process.
static RECIPE: std::sync::LazyLock<Value> = std::sync::LazyLock::new(|| {
    serde_json::from_str(vork_scene::libraries::RIGID_RECIPE).expect("bundled rigid recipe")
});

/// Keys one sort workgroup orders in its own storage (BLOCK in sort_bounds).
pub(crate) const SORT_BLOCK: usize = 1024;
/// Leaves one refit workgroup carries up to its subtree root (SPAN in build_bounds).
pub(crate) const REFIT_SPAN: usize = 256;
/// Most lanes of one workgroup that test a pair's candidate axes together.
pub(crate) const AXIS_LANES: usize = 16;
/// Incoming convex-axis lanes to aim for: enough to fill a large GPU. Few
/// pair slots split each pair's axes; many already fill it one lane each.
pub(crate) const AXIS_THREADS: usize = 1 << 15;

/// Most continuous-collision sweeps per connected component incarnation.
pub(crate) const SWEEP_CAP: u8 = 255;

/// Threads available to solve one colour in the resident workgroup.
const RESIDENT_SOLVE_LANES: usize = 64;
// Medium scenes retain the resident solver's continued convergence passes.
const RESIDENT_BODY_LIMIT: usize = 2048;
const DENSE_ROWS: usize = 512;
const DENSE_COLOURS: usize = 32;

struct Schedule<'a, 's> {
    assembly: &'a mut Assembly<'s>,
    recipe: &'static Value,
    steps: Vec<String>,
    has_prescribed_primitives: bool,
}

impl Schedule<'_, '_> {
    fn pass(
        &mut self,
        operation: &str,
        local: &str,
        lanes: usize,
        overrides: Value,
    ) -> Result<String> {
        let mut inputs = self.recipe["materials"][operation]["inputs"].clone();
        for (k, v) in overrides.as_object().context("expected pass inputs")? {
            inputs[k] = v.clone();
        }
        for v in inputs
            .as_object_mut()
            .context("missing rigid setup material")?
            .values_mut()
        {
            if let Some(buffer) = v["buffer"].as_str() {
                *v = json!({"buffer":self.assembly.resource(buffer)});
            }
        }
        let mut unit = format!("sim/rigid_{operation}");
        if !self.has_prescribed_primitives {
            let world = format!("{unit}_world");
            if vork_scene::libraries::compute_program(&world).is_some() {
                unit = world;
            }
        }
        let mut program = self.recipe["programs"][operation].clone();
        program["program"] = json!(unit);
        program["dispatch"] = json!(lanes);
        self.assembly.add("programs",local,program)?;
        self.assembly.add(
            "materials",
            local,
            json!({"program":self.assembly.resource(local),"inputs":inputs}),
        )?;
        Ok(local.to_owned())
    }

    fn step(&mut self, op: &str, local: &str, lanes: usize, inputs: Value) -> Result<()> {
        let name = self.pass(op, local, lanes, inputs)?;
        self.steps.push(name);
        Ok(())
    }
}

pub(in crate::sim) fn check_option_keys(options: &serde_json::Map<String, Value>) -> Result<()> {
    check_keys(options, "options", &["name", "body", "collider", "dt", "seed", "gravity", "sleep", "force"])
}

pub(crate) fn expand(assembly: &mut Assembly, options: &serde_json::Map<String, Value>) -> Result<()> {
    // Name derivation for replacement can read a record with formerly ignored
    // keys. The replacement and render admission both validate their inputs.
    let check_options = !matches!(assembly.source, crate::sim::Source::Names(_));
    let notice = |path: &str, simplification: Option<(usize, usize)>| {
        if matches!(assembly.source, crate::sim::Source::Document(..))
            && let Some((input, cooked)) = simplification
        {
            use std::io::Write as _;
            let _ = writeln!(std::io::stderr().lock(), "notice: {path}.shape: cooked {input} input points to a {cooked}-vertex collision hull");
        }
    };
    if check_options && let Some(force) = options.get("force").and_then(Value::as_object) {
        check_keys(force, "options.force", &["program", "inputs"])?;
    }
    let bodies = options
        .get("body")
        .and_then(Value::as_array)
        .context("give body as a list of solids")?;
    ensure!(!bodies.is_empty(), "give at least one active body");
    let colliders = options
        .get("collider")
        .map(|v| v.as_array().context("give collider as a list"))
        .transpose()?
        .map(Vec::as_slice)
        .unwrap_or_default();
    let mut columns = Columns::default();
    let mut groups: BTreeMap<(&str, Vec<&str>), Vec<usize>> = BTreeMap::new();
    for (id, body) in bodies.iter().enumerate() {
        let path = format!("options.body[{id}]");
        let object = body.as_object().with_context(|| format!("give {path} as an object"))?;
        if check_options {
            check_keys(object, &path, &[
                "geometry", "materials", "shape", "mass", "translation", "rotation",
                "velocity", "angular_velocity", "friction", "bounciness",
            ])?;
        }
        let shape = CollisionShape::read(&body["shape"], &format!("{path}.shape"), false, check_options)?;
        let geometry_hint = || format!(
            "options.body[{id}].geometry: give a string key in scene.geometry (a native geometry definition, a {{\"std\": \"BUILDER\", ...}} shape, or a {{\"geo\": \"terrain\", ...}} shape)"
        );
        let geometry = body["geometry"]
            .as_str()
            .with_context(geometry_hint)?;
        ensure!(
            assembly.source.has_geometry(geometry),
            "{}; no entry named {geometry:?}", geometry_hint()
        );
        let materials = match body.get("materials") {
            Some(list) => list.as_array().and_then(|list| list.iter().map(Value::as_str).collect())
                .with_context(|| format!("body {id}: give materials as a list of names"))?,
            None => Vec::new(),
        };
        groups
            .entry((geometry, materials))
            .or_default()
            .push(id);
        let simplification = columns
            .solid(body, shape, true)
            .with_context(|| format!("body {id}"))?;
        notice(&path, simplification);
    }
    let mut collider_rows = Vec::new();
    let mut mesh_colliders = Vec::new();
    for (id, collider) in colliders.iter().enumerate() {
        let path = format!("options.collider[{id}]");
        let shape = CollisionShape::read_collider(collider, &path, check_options)?;
        if matches!(shape, CollisionShape::TriangleMesh) {
            mesh_colliders.push(collider);
        } else {
            let base = columns.len(column!("position"));
            notice(&path, columns.solid(collider, shape, false)?);
            collider_rows.push((collider, base, 1));
        }
    }
    let global_count = columns.len(column!("position"));
    let sphere_count = columns.floats(column!("sphere_radius")).iter()
        .filter(|radius| **radius > 0.).count();
    let mut mesh_count = 0;
    let mut meshes = mesh_colliders.into_iter().peekable();
    if meshes.peek().is_some() {
        let names = meshes.clone().map(|collider| {
            collider["node"].as_str().context("bind triangle_mesh to a fixed mesh node")
        });
        let baked = assembly.source.collider_scene(names, |scene, words| {
            let scene = super::mesh::ColliderScene::new(scene)?;
            for collider in meshes.by_ref() {
                let base = columns.len(column!("position"));
                let rows = super::mesh::bake(&scene, words, collider, base, &mut columns, sphere_count > 0)?;
                collider_rows.push((collider, base, rows));
                mesh_count += 1;
            }
            Ok(())
        })?;
        if baked.is_none() {
            // Names only: one triangle stands for each mesh. Every name and
            // schedule entry depends on a mesh's presence, not its triangles.
            for collider in meshes {
                let base = columns.len(column!("position"));
                let placement = super::solids::Placement::read(collider)?;
                columns.triangle([glam::DVec3::ZERO, glam::DVec3::X, glam::DVec3::Z], &placement)?;
                collider_rows.push((collider, base, 1));
                mesh_count += 1;
            }
        }
    }
    let count = columns.len(column!("position"));
    columns.whole(column!("neighbor_start"), columns.len(column!("neighbor_vertex")));
    let leaves = global_count
        .checked_next_power_of_two()
        .context("too many bodies")?;
    let active = bodies.len();
    let active_hull = columns.wholes(column!("face_count"))[..active].iter()
        .any(|faces| *faces > 0);
    // Pass selection reads the options, never a mesh's triangles, so the
    // solver's names and schedule follow from its record alone, as removal
    // derives them (`Source::Names`). A fixed mesh adds at least one
    // non-sphere row and an active hull is one, so counting each mesh once
    // decides this exactly as counting its triangles would.
    let hull_pairs = active_hull && global_count - sphere_count + mesh_count > 1;
    let pairs = active
        .checked_mul(count - active)
        .and_then(|v| {
            active
                .checked_mul(active - 1)
                .and_then(|n| v.checked_add(n / 2))
        })
        .context("pair address overflow")?
        .clamp(1, u32::MAX as usize / 4);
    let can_have_dense_island = active > RESIDENT_BODY_LIMIT;
    // This bound limits indices only. The first physical allocation holds
    // one pair. Worker lanes stride over the measured swept pairs.
    let pair_lanes = pairs.min(2 * active);
    let tick: vork_time::Clock = serde_json::from_value(match options.get("dt") {
        Some(dt) => dt.clone(),
        None => assembly.source.clock("dt")?.unwrap_or(json!("1/240")),
    })?;
    ensure!(
        vork_scene::v2::Simulation::valid_dt(&tick),
        "give positive finite dt"
    );
    let interval = tick.as_f32();
    let gravity = options
        .get("gravity")
        .cloned()
        .unwrap_or(json!([0., -9.81, 0.]));
    let gravity: [f32; 3] = serde_json::from_value(gravity)?;
    let mut plan = Schedule {
        assembly,
        recipe: &RECIPE,
        steps: Vec::new(),
        has_prescribed_primitives: global_count > active,
    };
    let clip_stride = 2 * columns
        .wholes(column!("corner_count"))
        .iter()
        .copied()
        .max()
        .unwrap_or(1) as usize;
    let scratch = pair_lanes
        .checked_mul(2 * clip_stride)
        .context("clip scratch address overflow")?;
    ensure!(
        scratch <= u32::MAX as usize,
        "reduce the number or complexity of collision shapes to fit u32 contact storage"
    );
    let features = |column| columns.len(column).max(1);
    let world_vertices = features(column!("local_vertex"));
    let world_faces = features(column!("local_normal"));
    let contact_distance = columns.floats(column!("inradius"))
        .iter()
        .take(active)
        .map(|radius| 0.02 * radius)
        .fold(0.001_f64, f64::min);
    let mut state = Vec::new();
    let mut contact_columns = Vec::new();
    for (name, buf) in plan.recipe["buffers"].as_object().unwrap() {
        if name.starts_with("instance_") || name == "piece"
            || (name == "corner_ring" && sphere_count == 0)
            || (matches!(name.as_str(), "colour_claims" | "dense_counts") && !can_have_dense_island)
        {
            continue;
        }
        let slots = match name.as_str() {
            "work_counts" => receipt::WORK_WORDS,
            "graph_cache" => 2,
            "colour_claims" => active * DENSE_COLOURS,
            "dense_counts" => DENSE_COLOURS + 1,
            "vertex" => world_vertices,
            "face_normal" => world_faces,
            "tree_min" | "tree_max" => 2 * leaves,
            "sorted" => leaves,
            // Fixed mesh triangles live in the resident mesh BVH. Only global
            // broad-phase leaves need swept trajectory envelopes.
            "tube_lower" | "tube_upper" => global_count,
            "corner_ring" | "required" | "remaining" | "remaining_word" | "advance" | "colour_count" | "cached_count" => 1,
            "pair_a" | "pair_b" | "feature_a" | "feature_b" | "normal" | "separation"
            | "witness_kind" | "clip_required" | "contact_count" | "colour"
            | "speculative" | "safe_interval" | "cached_a" | "cached_b" | "cached_constraint_count" | "cached_contacts" | "cached_kind"
            | "deferred" | "cached_deferred" | "patch_kind" | "patch_normal" | "cached_patch_kind" | "cached_patch_normal"
            | "cached_normal" | "cached_axes" | "colour_sizes" | "colour_offsets" | "colour_pairs" | "support_next" | "island_pairs" | "colour_end" => { contact_columns.push(plan.assembly.resource(name)); 1 },
            "clip_point" | "clip_edge" => scratch,
            "anchor_a"
            | "anchor_b"
            | "feature_in"
            | "feature_out"
            | "target_speed"
            | "normal_impulse"
            | "tangent_impulse"
            | "cached_feature_in"
            | "cached_local_a"
            | "cached_local_b"
            | "cached_feature_out"
            | "cached_normal_impulse"
            | "cached_tangent_impulse" => { contact_columns.push(plan.assembly.resource(name)); 4 },
            _ => count,
        };
        let element_type = serde_json::from_value(buf["type"].clone())?;
        let (rows, slots) = if let Some(rows) = columns.take(name) {
            let count = rows.len();
            (Some(rows), count)
        } else if name == "capacities" {
            (Some(Rows::wholes(vec![pairs as u64, clip_stride as u64])), 2)
        } else if name == "ccd_status" {
            let mut status = vec![u64::from(u32::MAX); receipt::STATUS_WORDS];
            status[receipt::EXHAUSTED + 3] = 0;
            status[receipt::UNCERTIFIED_SECONDS] = 0;
            (Some(Rows::wholes(status)), receipt::STATUS_WORDS)
        } else if name == "initial_overlap" {
            let values: Vec<u64> = serde_json::from_value(buf["data"].clone())?;
            let count = values.len();
            (Some(Rows::wholes(values)), count)
        } else if name == "advance" {
            // The single-precision interval as its shortest decimal, the
            // number the material inputs carry: one spelling in the scene.
            let shortest: f64 = interval.to_string().parse()?;
            (Some(Rows::floats(1, vec![shortest])), 1)
        } else {
            (None, slots)
        };
        let dims = Some([u32::try_from(slots).context("too many solver rows")?, 1, 1]);
        plan.assembly.add_buffer(name, Buffer { element_type, dims, rows })?;
        state.push(name.clone());
    }
    let mut init = Vec::new();
    let mut publish = Vec::new();
    let mut piece_mapping = Vec::new();
    for (index, ((geometry, materials), ids)) in groups.into_iter().enumerate() {
        let mut inputs = json!({});
        let mut instances = json!({"attributes": {}});
        for (alias, column, ty) in [
            ("instance_translation", "TRANSLATION", "vec3"),
            ("instance_rotation", "ROTATION", "vec4"),
            ("instance_position", "POSITION", "vec3"),
            ("instance_velocity", "velocity", "vec3"),
            // The rotation vector of the advance ending at the published tick.
            ("instance_turn", "turn", "vec3"),
            ("instance_id", "", "u32"),
            ("piece", "", "u32"),
        ] {
            let local = format!("group_{index}_{alias}");
            let rows = match alias {
                "piece" | "instance_id" => Rows::wholes(ids.iter().map(|id| *id as u64).collect()),
                // The authored render origin; solid() checked it is three finite numbers.
                "instance_translation" => Rows::floats(3, ids.iter().flat_map(|id| {
                    let translation = bodies[*id].get("translation").and_then(Value::as_array);
                    (0..3).map(move |i| translation.and_then(|t| t[i].as_f64()).unwrap_or(0.))
                }).collect()),
                "instance_turn" => Rows::floats(3, vec![0.; 3 * ids.len()]),
                _ => {
                    let source = match alias {
                        "instance_rotation" => "rotation",
                        "instance_velocity" => "velocity",
                        "instance_position" => "position",
                        _ => unreachable!(),
                    };
                    plan.assembly.added_rows(source).context("solver rows")?.select(&ids)
                }
            };
            let element_type = serde_json::from_value(ty.into())?;
            plan.assembly.add_buffer(&local, Buffer { element_type, dims: None, rows: Some(rows) })?;
            inputs[alias] = json!({"buffer":local});
            if alias == "instance_id" {
                instances["ids"] = plan.assembly.resource(&local).into();
            } else if !column.is_empty() {
                instances["attributes"][column] = plan.assembly.resource(&local).into();
            }
            state.push(local);
        }
        let local = format!("pieces_{index}");
        plan.assembly.add("nodes",&local,json!({"type":"mesh","geometry":geometry,"materials":materials,"instances":instances}))?;
        piece_mapping
            .push(json!({"geometry":geometry,"node":plan.assembly.resource(&local),"id":ids}));
        publish.push(plan.pass(
            "publish_instances",
            &format!("publish_{index}"),
            ids.len(),
            inputs,
        )?);
    }
    plan.assembly.part.added["pieces"] = json!(piece_mapping);
    // Primitive rows are contiguous. Each lane reads its own installed
    // geometry handle. Fixed meshes still share one handle across their rows.
    let primitive_count = global_count - active;
    if primitive_count > 0 {
        let mut inputs = json!({"body":active});
        for (i, (collider, _, _)) in collider_rows[..primitive_count].iter().enumerate() {
            let node = collider["node"].as_str().context("bind each collider to a mesh node")?;
            let key = if i == 0 { "collider".to_owned() } else { format!("collider_{i:010}") };
            inputs[key] = json!({"geometry":node});
        }
        let sample = plan.pass("sample_collider", "sample_0", primitive_count, inputs)?;
        init.push(sample.clone());
        plan.steps.push(sample);
    }
    for (index, (collider, body, rows)) in collider_rows.into_iter().enumerate().skip(primitive_count) {
        let node = collider["node"].as_str().context("bind each collider to a mesh node")?;
        init.push(plan.pass("sample_collider", &format!("sample_{index}"), rows,
            json!({"body":body,"collider":{"geometry":node}}))?);
    }
    // Samples own disjoint endpoint rows. Derive velocities together after
    // every sampler has read the same endpoint. Fixed triangles only need
    // their initial world pose, even when a primitive collider is animated.
    for (name, first, end) in [
        ("motion_0", active, global_count),
        ("motion_fixed", global_count, count),
    ] {
        if first == end { continue; }
        let motion = plan.pass(
            "kinematic_velocity", name, end - first,
            json!({"body":first, "wake_distance":0.01 * contact_distance}),
        )?;
        init.push(motion.clone());
        if first < global_count {
            plan.steps.push(motion);
        }
    }
    if count > global_count {
        init.push(plan.pass("pose_shape", "pose_fixed", count - global_count,
            json!({"fixed_start":global_count}))?);
    }
    if let Some(force) = options.get("force") {
        let program = force["program"]
            .as_str()
            .context("bind force with a program name")?;
        ensure!(
            plan.assembly.source.has_program(program),
            "unknown rigid force program {program}"
        );
        plan.assembly.add_buffer("force_status", Buffer {
            element_type: vork_scene::v2::BufferType::U32,
            dims: Some([4, 1, 1]),
            rows: Some(Rows::wholes(vec![u32::MAX.into(); 4])),
        })?;
        state.push("force_status".into());
        let mut inputs = force.get("inputs").cloned().unwrap_or(json!({}));
        ensure!(inputs.is_object(), "give force inputs as named values");
        for (alias, buffer) in [
            ("inverse_mass", "inverse_mass"),
            ("position", "position"),
            ("velocity", "velocity"),
            ("acceleration", "acceleration"),
            ("status", "force_status"),
        ] {
            inputs[format!("__vork_sim_{alias}")] =
                json!({"buffer":plan.assembly.resource(buffer)});
        }
        plan.assembly.add("programs","force", json!({"program":program,"sim_callback":"rigid_force","schedule":"simulation","dispatch":active}))?;
        plan.assembly.add(
            "materials",
            "force",
            json!({"program":plan.assembly.resource("force"),"inputs":inputs}),
        )?;
        plan.steps.push("force".into());
    }
    init.extend(publish.iter().cloned());
    plan.step(
        "free_velocity",
        "free_velocity",
        active,
        json!({"gravity":gravity,"interval":interval}),
    )?;
    let clock = |operation: u32, lanes: usize| json!({"operation":operation,"pair_capacity":pairs,
        "lanes":lanes,"sweep_cap":SWEEP_CAP});
    let begin_lanes = global_count.div_ceil(64) * 64;
    plan.step("clock", "begin_tick", begin_lanes, clock(0, begin_lanes))?;
    plan.step(
        "swept_bounds",
        "swept_bounds",
        global_count,
        json!({"interval":interval,"contact_distance":contact_distance}),
    )?;
    // Each broad-phase pass derives the heap from the body count; no heap
    // size is authored. Admission checks the count against the row layout.
    // Bitonic sort: one workgroup per block of keys, then for each wider run
    // a pass per stride of at least a block and a local pass for the rest.
    let blocks = (leaves / SORT_BLOCK).max(1);
    plan.step("sort_bounds", "sort_bounds", 64 * blocks, json!({"body_count":global_count,"run":0,"stride":0}))?;
    for run in std::iter::successors(Some(2 * SORT_BLOCK), |run| Some(2 * run)).take_while(|run| *run <= leaves) {
        for stride in std::iter::successors(Some(run / 2), |stride| Some(stride / 2)).take_while(|stride| *stride >= SORT_BLOCK) {
            plan.step("sort_bounds", &format!("sort_bounds_{run}_{stride}"), leaves / 2,
                json!({"body_count":global_count,"run":run,"stride":stride}))?;
        }
        plan.step("sort_bounds", &format!("sort_bounds_{run}"), 64 * blocks,
            json!({"body_count":global_count,"run":run,"stride":0}))?;
    }
    // A refit encloses every child regardless of leaf ordering. Sort once at
    // tick entry, then keep those leaf IDs for all component replays and holds.
    let sweep_start = plan.steps.len();
    plan.step("pose_shape", "pose_shape", global_count, json!({}))?;
    plan.steps.push("swept_bounds".into());
    // Refit each workgroup's subtree, then the levels above their roots.
    let roots = (leaves / REFIT_SPAN).max(1);
    plan.step("build_bounds", "build_bounds", 64 * roots, json!({"body_count":global_count,"subtree":REFIT_SPAN,"top":0}))?;
    if roots > 1 {
        plan.step("build_bounds", "build_bounds_top", 64, json!({"body_count":global_count,"subtree":REFIT_SPAN,"top":1}))?;
    }
    // Dynamic rows precede every collider. The lower ID owns a pair, so
    // only a dynamic row can emit one, including dynamic–collider pairs.
    for emit in [0, 1] {
        plan.step("query_pairs",&format!("query_{emit}"),active,json!({"body_count":global_count,"emit_pairs":emit,"mesh_count":mesh_count}))?;
        if emit == 0 {
            plan.step(
                "pair_offsets",
                "pair_offsets",
                64,
                json!({"body_count":active,"lanes":64,"capacity":pairs}),
            )?;
        }
    }
    plan.step(
        "order_pairs",
        "order_pairs",
        active,
        json!({"capacity":pairs}),
    )?;
    // Convex axes runs whole workgroups of pair slots. Incoming slots take
    // up to AXIS_LANES lanes each; outgoing pairs keep their pose and mostly
    // reuse the cached witness, one lane each.
    let axis_slots = |lanes: usize| pair_lanes.checked_mul(lanes)
        .map(|total| total.next_multiple_of(64) / lanes)
        .context("pair lane overflow");
    let pass = |op: &str, same_pose: u32| -> Result<(usize, Value)> {
        let mut inputs = json!({"pair_capacity":pairs,"pair_lanes":pair_lanes});
        if matches!(op, "convex_axes" | "face_contact") {
            inputs["contact_distance"] = contact_distance.into();
        }
        if same_pose != 0 { inputs["same_pose"] = json!(same_pose); }
        if op == "sphere_contact" {
            inputs["mesh_body_start"] = global_count.into();
        }
        if op != "convex_axes" { return Ok((pair_lanes, inputs)); }
        // A convex body can touch many triangles of the same mesh. One group
        // searches a pair's faces and edge products, with whole groups
        // striding over the actual pair stream once the lane budget fills.
        if mesh_count != 0 && same_pose == 0 {
            let lanes = 64;
            let slots = pairs.min(AXIS_THREADS / lanes);
            inputs["pair_lanes"] = json!(slots);
            inputs["axis_lanes"] = json!(lanes);
            return Ok((slots * lanes, inputs));
        }
        let lanes = if same_pose != 0 { 1 } else {
            1 << (AXIS_THREADS / pair_lanes).clamp(1, AXIS_LANES).ilog2()
        };
        let slots = axis_slots(lanes)?;
        inputs["pair_lanes"] = json!(slots);
        inputs["axis_lanes"] = json!(lanes);
        Ok((slots * lanes, inputs))
    };
    for op in [
        "convex_axes",
        "sphere_contact",
        "face_contact",
        "edge_contact",
    ] {
        let supported = if op == "sphere_contact" { sphere_count > 0 } else { hull_pairs };
        if !supported { continue; }
        let (lanes, inputs) = pass(op, 0)?;
        plan.step(op, op, lanes, inputs)?;
    }
    // Solving changes velocities while vertices, inertia and leaf membership
    // stay fixed. Refit the same tree to the outgoing swept bounds.
    let mut broad_and_axes = plan.steps[sweep_start..]
        .iter()
        .filter(|op| !op.starts_with("sort_bounds") && !matches!(op.as_str(), "pose_shape" | "face_contact" | "edge_contact"))
        .cloned()
        .collect::<Vec<_>>();
    for step in &mut broad_and_axes {
        if matches!(step.as_str(), "convex_axes" | "sphere_contact") {
            let (lanes, inputs) = pass(step, 1)?;
            *step = plan.pass(step, &format!("outgoing_{step}"), lanes, inputs)?;
        }
    }
    plan.step("prepare_contacts","prepare_contacts",pair_lanes,json!({"pair_capacity":pairs,"pair_lanes":pair_lanes,"interval":interval,"slop":0.5*contact_distance,"correction_fraction":0.2,"max_correction_speed":1.0,"restitution_threshold":0.5,"sweep_cap":SWEEP_CAP}))?;
    plan.step("wake_changes","wake_changes",64,json!({"pair_capacity":pairs,"lanes":64}))?;
    let island_inputs = |count_rest: u32| json!({
        "body_count":active, "pair_capacity":pairs,
        "lanes":64, "rest_ticks":if options.get("sleep").and_then(Value::as_bool) == Some(false) { 0 } else { 120 },
        "linear_limit":0.002, "angular_limit":0.004, "count_rest":count_rest
    });
    plan.step("islands", "wake_islands", 64, island_inputs(0))?;
    let colour_inputs = |roots| json!({"body_count":active,"pair_capacity":pairs,"lanes":64,
                                        "active":active,"colour_roots":roots});
    plan.step("color_pairs", "partition_pairs", 64, colour_inputs(0))?;
    plan.step("color_pairs", "color_pairs", 64 * active, colour_inputs(if can_have_dense_island { DENSE_ROWS } else { 1 }))?;
    if can_have_dense_island { dense_colouring(&mut plan, active, pair_lanes, pairs)?; }
    plan.step("support_load", "support_load", 64 * active, json!({"lanes":64,"pair_capacity":pairs,"gravity":gravity,"interval":interval}))?;
    // At least 12 passes; more, up to 24, while a pass still changes some
    // velocity by over 1% of one tick's gravity kick (0.01 mm/s without
    // gravity), so only islands that have not converged pay for them. A
    // jumbled pile never converges and always runs to the cap: 24 costs a
    // 200-body pile about 15% and holds the Jenga push at 1/480; 48 holds it
    // at 1/240 too but costs the pile 35-50%.
    let g = gravity.iter().map(|c| c * c).sum::<f32>().sqrt();
    // Keep the rounded tolerance recorded in existing solver assemblies. A
    // finite gravity component can overflow when squared even if the final
    // velocity tolerance fits comfortably in a shader float.
    let tolerance = 0.01 * g * interval;
    let tolerance = if tolerance.is_finite() {
        tolerance
    } else {
        let magnitude = gravity.map(f64::from).iter().map(|c| c * c).sum::<f64>().sqrt();
        (0.01 * magnitude * f64::from(interval)) as f32
    };
    ensure!(tolerance.is_finite(), "contact velocity tolerance exceeds the float range; reduce gravity or dt");
    let mut solve_inputs = json!({"pair_capacity":pairs,"iterations":12,"iteration_limit":24,
                                  "tolerance":tolerance.max(1e-5)});
    if can_have_dense_island { solve_inputs["max_rows"] = DENSE_ROWS.into(); }
    plan.step("solve_contacts", "solve_contacts", RESIDENT_SOLVE_LANES * active, solve_inputs)?;
    if can_have_dense_island {
        let mut iterations = Vec::new();
        for warm in [true, false] {
            let mut passes = Vec::new();
            for colour in 0..=DENSE_COLOURS {
                let dispatch = if colour == DENSE_COLOURS { 64 * active } else { active };
                passes.push(plan.pass("dense_solve", &format!("solve_{}_{}", if warm { "warm" } else { "iterate" }, colour),
                    dispatch, json!({"pair_capacity":pairs,"lanes":active,"colour_index":colour,
                                     "warm_start":u32::from(warm),"min_rows":DENSE_ROWS}))?);
            }
            // A dense island runs exactly 12 passes. The continued passes of
            // the resident solve need one maximum change across the whole
            // island, which here spans every workgroup and dispatch; until a
            // device-wide convergence test exists, dense islands keep the
            // fixed count they had before continued passes.
            for _ in 0..if warm { 1 } else { 12 } { iterations.extend_from_slice(&passes); }
        }
        plan.steps.extend(iterations);
    }
    plan.step("islands", "count_rest", 64, island_inputs(3))?;
    plan.step(
        "cache_contacts",
        "cache_contacts",
        pair_lanes,
        json!({"pair_capacity":pairs,"pair_lanes":pair_lanes}),
    )?;
    // A contact impulse can send a body toward a previously absent pair.
    // Recompute the swept pair set using the outgoing velocities before
    // certifying travel. Cache the solved impulses before reusing pair rows.
    plan.steps.extend(broad_and_axes);
    plan.step(
        "advance_limit",
        "advance_limit",
        pair_lanes,
        json!({"pair_capacity":pairs,"pair_lanes":pair_lanes,"contact_distance":contact_distance}),
    )?;
    plan.step("clock", "choose_advance", 64, clock(1, 64))?;
    plan.step("advance_pose", "advance_pose", global_count, json!({}))?;
    // Repeat indices count from the solver's first step; insertion offsets them.
    let start = sweep_start;
    let end = plan.steps.len();
    // Report stationary tails after every outgoing trajectory has been checked.
    plan.step("clock", "finish_tick", 1, clock(2, 1))?;
    plan.steps.extend(publish);
    plan.assembly.append_schedule(
        options,
        &json!({"state":state,"init":init,"steps":plan.steps}),
    )?;
    let grow = json!({"count":plan.assembly.resource("required"), "buffers":contact_columns});
    let until = json!({"buffer":plan.assembly.resource("remaining_word"), "equals":0});
    // B initial components and at most B-1 merged successors. Each incarnation
    // can consume the local sweep cap plus merge and hold verification passes.
    plan.assembly.part.repeats
        .push(json!({"start": start, "end": end, "iterations": (2 * active as u64 + 1) * (u64::from(SWEEP_CAP) + 2), "grow":grow, "until":until}));
    Ok(())
}


fn dense_colouring(plan: &mut Schedule<'_, '_>, active: usize, lanes: usize, pairs: usize) -> Result<()> {
    for round in 0..4 {
        for (phase, name, dispatch) in [(0, "clear", active * DENSE_COLOURS),
                                        (1, "propose", lanes), (2, "accept", lanes)] {
            plan.step("dense_colour", &format!("colour_{name}_{round}"), dispatch,
                json!({"phase":phase,"round_index":round,"lanes":lanes,"pair_capacity":pairs,
                       "body_count":active,"min_rows":DENSE_ROWS}))?;
        }
    }
    // The residual is canonical within each component, including when its
    // maximum degree exceeds the palette.
    for (phase, name, dispatch) in [
        (3, "colour_residual", active * 64),
        (4, "clear_colour_rows", active * DENSE_COLOURS),
        (5, "pack_colour_rows", lanes),
    ] {
        plan.step("dense_colour", name, dispatch, json!({
            "phase":phase, "round_index":0, "lanes":lanes, "pair_capacity":pairs,
            "min_rows":DENSE_ROWS, "body_count":active,
        }))?;
    }
    Ok(())
}
