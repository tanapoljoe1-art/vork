use vork_scene::libraries::rigid_receipt as receipt;
use super::check_keys;
use super::solids::{CollisionShape, Columns, column};
use crate::sim::{Assembly, Buffer, Rows};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Local name prefix for instanced piece mesh nodes (`{solver}_pieces_{index}`).
pub(super) const PIECES_PREFIX: &str = "pieces_";
/// Suffix of the first instanced pieces node (`{solver}_pieces_0`).
pub(super) const FIRST_PIECES_SUFFIX: &str = "_pieces_0";

/// The bundled recipe, parsed once per process.
static RECIPE: std::sync::LazyLock<Value> = std::sync::LazyLock::new(|| {
    serde_json::from_str(vork_scene::libraries::RIGID_RECIPE).expect("bundled rigid recipe")
});

/// Keys one sort workgroup orders in its own storage (BLOCK in sort_bounds).
pub(crate) const SORT_BLOCK: usize = 1024;
/// Leaves one refit workgroup carries up to its subtree root (SPAN in build_bounds).
pub(crate) const REFIT_SPAN: usize = 256;
/// Bodies one pair-offset scan workgroup covers (TILE in pair_offsets).
pub(crate) const PAIR_OFFSET_TILE: usize = 256;
/// Maximum active bodies covered by one top-level superblock tile (256^3 = 2^24),
/// which is also the largest consecutive integer exact in `v2::Input::Number(f32)`.
pub(crate) const MAX_ACTIVE_BODIES: usize = PAIR_OFFSET_TILE * PAIR_OFFSET_TILE * PAIR_OFFSET_TILE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PairOffsetPlan {
    pub(crate) blocks: usize,
    pub(crate) superblocks: usize,
    pub(crate) block_lanes: usize,
    pub(crate) superblock_lanes: usize,
}

impl PairOffsetPlan {
    pub(crate) fn for_active(active: usize) -> Result<Self> {
        ensure!(
            active <= MAX_ACTIVE_BODIES,
            "give at most {MAX_ACTIVE_BODIES} active bodies ({active} given)"
        );
        let blocks = active.div_ceil(PAIR_OFFSET_TILE).max(1);
        let superblocks = blocks.div_ceil(PAIR_OFFSET_TILE).max(1);
        let block_lanes = blocks
            .checked_mul(64)
            .context("pair offset block lane overflow")?;
        let superblock_lanes = superblocks
            .checked_mul(64)
            .context("pair offset superblock lane overflow")?;
        Ok(Self {
            blocks,
            superblocks,
            block_lanes,
            superblock_lanes,
        })
    }
}
/// Incoming convex-axis lanes to aim for: enough to fill a large GPU. Few
/// pair slots split each pair's axes; many already fill it one lane each.
pub(crate) const AXIS_THREADS: usize = 1 << 15;

/// Most continuous-collision sweeps per connected component incarnation.
pub(crate) const SWEEP_CAP: u8 = 255;

/// Threads available to solve one colour in the resident workgroup.
const RESIDENT_SOLVE_LANES: usize = 64;
// Medium scenes retain the resident solver's continued convergence passes.
const RESIDENT_BODY_LIMIT: usize = 512;
const DENSE_ROWS: usize = 512;
const DENSE_COLOURS: usize = 32;

struct Schedule<'a, 's> {
    assembly: &'a mut Assembly<'s>,
    recipe: &'static Value,
    steps: Vec<String>,
    has_prescribed_primitives: bool,
    has_compound: bool,
    contact_distance: f64,
    joint_colors: usize,
    measure_joint_load: bool,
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
        if self.joint_colors > 0 && matches!(operation, "islands" | "solve_contacts" | "query_pairs") {
            let bindings: &[&str] = match operation {
                "islands" => &["joint_kind", "joint_flags", "joint_endpoint", "joint_broken", "joint_reaction", "joint_couple"],
                "query_pairs" => &["joint_offsets", "joint_edges", "joint_endpoint", "joint_broken", "joint_flags"],
                _ => &["joint_kind", "joint_flags", "joint_endpoint", "joint_offsets", "joint_edges", "joint_color",
                    "joint_color_offsets", "joint_color_rows", "parent",
                    "joint_translation", "joint_rotation", "joint_limits", "joint_dof_limits", "joint_dof_spring", "joint_broken",
                    "member_size", "member_first", "member_rows", "joint_reaction", "joint_couple", "joint_support_linear", "joint_support_angular",
                    "support_velocity", "support_spin", "joint_iter_linear", "joint_iter_angular",
                    "joint_spring_linear", "joint_spring_angular", "joint_spring_support_linear", "joint_spring_support_angular",
                    "impact_onset", "pin_horizon", "joint_angle", "joint_next_angle"],
            };
            for &binding in bindings {
                inputs[binding] = json!({"buffer":self.assembly.resource(binding)});
            }
            if operation == "solve_contacts" {
                inputs["joint_colors"] = self.joint_colors.into();
                inputs["measure_load"] = u32::from(self.measure_joint_load).into();
            }
            unit.push_str("_joints");
        } else if !self.has_prescribed_primitives {
            let world = format!("{unit}_world");
            if vork_scene::libraries::compute_program(&world).is_some() {
                unit = world;
            }
        }
        if self.has_compound && matches!(
            operation,
            "query_pairs"
                | "order_pairs"
                | "wake_changes"
                | "cache_contacts"
                | "prepare_contacts"
                | "sphere_contact"
                | "analytic_contact"
                | "convex_axes"
                | "convex_axes_sat"
                | "face_contact"
                | "edge_contact"
                | "advance_limit"
        ) {
            for binding in ["shape_a", "shape_b"] {
                inputs[binding] = json!({"buffer": self.assembly.resource(binding)});
            }
            if matches!(
                operation,
                "wake_changes"
                    | "cache_contacts"
                    | "prepare_contacts"
                    | "sphere_contact"
                    | "analytic_contact"
                    | "convex_axes"
                    | "advance_limit"
            ) {
                for binding in ["cached_shape_a", "cached_shape_b"] {
                    inputs[binding] = json!({"buffer": self.assembly.resource(binding)});
                }
            }
            if matches!(
                operation,
                "query_pairs"
                    | "sphere_contact"
                    | "analytic_contact"
                    | "convex_axes"
                    | "convex_axes_sat"
                    | "face_contact"
                    | "edge_contact"
                    | "advance_limit"
            ) {
                for binding in ["part_offset", "part_rotation"] {
                    inputs[binding] = json!({"buffer": self.assembly.resource(binding)});
                }
            }
            if operation == "query_pairs" {
                for binding in [
                    "child_start",
                    "child_count",
                    "local_min",
                    "local_max",
                    "bound_radius",
                    "velocity",
                    "angular_velocity",
                    "motion_range",
                    "local_left",
                ] {
                    inputs[binding] = json!({"buffer": self.assembly.resource(binding)});
                }
                inputs["contact_distance"] = self.contact_distance.into();
            }
            unit.push_str("_compound");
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
    check_keys(
        options,
        "options",
        vork_scene::libraries::builders::schema_keys::<vork_scene::libraries::sim::RigidOptions>(),
    )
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
        check_keys(
            force,
            "options.force",
            vork_scene::libraries::builders::schema_keys::<vork_scene::libraries::sim::RigidForce>(),
        )?;
    }
    let bodies = options
        .get("body")
        .and_then(Value::as_array)
        .context("give body as a list of solids")?;
    ensure!(!bodies.is_empty(), "give at least one active body");
    let pair_scan = PairOffsetPlan::for_active(bodies.len())?;
    let colliders = options
        .get("collider")
        .map(|v| v.as_array().context("give collider as a list"))
        .transpose()?
        .map(Vec::as_slice)
        .unwrap_or_default();
    let mut columns = Columns::default();
    let mut groups: BTreeMap<(&str, Vec<&str>), Vec<usize>> = BTreeMap::new();
    let mut body_names = BTreeMap::new();
    let rest_ticks = if options.get("sleep").and_then(Value::as_bool) == Some(false) { 0 } else { 120 };
    let mut initial_rest = Vec::with_capacity(bodies.len());

    // Pre-decompose any `convex_decomposition` bodies or colliders once per unique (source, options).
    let mut decomp_requests: Vec<(bool, String, usize, f64, usize)> = Vec::new();
    let mut decomp_geoms: Vec<&str> = Vec::new();
    let mut decomp_nodes: Vec<Result<&str>> = Vec::new();
    for (id, body) in bodies.iter().enumerate() {
        let path = format!("options.body[{id}]");
        if body.get("shape").and_then(|s| s.get("type")).and_then(Value::as_str) == Some("convex_decomposition") {
            let shape = CollisionShape::read(&body["shape"], &format!("{path}.shape"), false, check_options)?;
            if let CollisionShape::ConvexDecomposition { max_hulls, concavity, resolution } = shape {
                let geom = body["geometry"].as_str().with_context(|| format!("{path}.geometry: give a string key in scene.geometry"))?;
                decomp_geoms.push(geom);
                decomp_requests.push((false, geom.to_owned(), max_hulls, concavity, resolution));
            }
        }
    }
    for (id, collider) in colliders.iter().enumerate() {
        let path = format!("options.collider[{id}]");
        if collider.get("shape").and_then(|s| s.get("type")).and_then(Value::as_str) == Some("convex_decomposition") {
            let shape = CollisionShape::read_collider(collider, &path, check_options)?;
            if let CollisionShape::ConvexDecomposition { max_hulls, concavity, resolution } = shape {
                let node = collider["node"].as_str().with_context(|| format!("{path}.node: give a collider node name"))?;
                decomp_nodes.push(Ok(node));
                decomp_requests.push((true, node.to_owned(), max_hulls, concavity, resolution));
            }
        }
    }
    let mut decomp_cache: std::collections::HashMap<(bool, String, usize, u64, usize), Vec<Vec<glam::DVec3>>> =
        std::collections::HashMap::new();
    if !decomp_requests.is_empty() {
        let _ = assembly.source.mesh_scene_with_geometries(
            decomp_nodes.into_iter(),
            decomp_geoms.into_iter(),
            &["POSITION"],
            |scene, words| {
                for &(is_node, ref name, max_hulls, concavity, resolution) in &decomp_requests {
                    let key = (is_node, name.clone(), max_hulls, concavity.to_bits(), resolution);
                    if decomp_cache.contains_key(&key) {
                        continue;
                    }
                    let (pts, tris) = if is_node {
                        super::mesh::node_triangles(scene, words, name)?
                    } else {
                        super::mesh::geometry_triangles(scene, words, name)?
                    };
                    let hulls = super::decompose::decompose(
                        &pts,
                        &tris,
                        super::decompose::DecomposeOptions {
                            max_hulls,
                            concavity,
                            resolution,
                        },
                    )?;
                    decomp_cache.insert(key, hulls);
                }
                Ok(())
            },
        )?;
    }
    let placeholder_hull = || -> Vec<Vec<glam::DVec3>> {
        vec![(0..8)
            .map(|i| {
                glam::DVec3::new(
                    (i & 1) as f64 - 0.5,
                    ((i >> 1) & 1) as f64 - 0.5,
                    ((i >> 2) & 1) as f64 - 0.5,
                )
            })
            .collect()]
    };

    for (id, body) in bodies.iter().enumerate() {
        let path = format!("options.body[{id}]");
        let object = body.as_object().with_context(|| format!("give {path} as an object"))?;
        if check_options {
            check_keys(
                object,
                &path,
                vork_scene::libraries::builders::schema_keys::<vork_scene::libraries::sim::RigidBody>(),
            )?;
        }
        let asleep = object.get("asleep").map(|v| v.as_bool()
            .with_context(|| format!("{path}.asleep: give true or false"))).transpose()?.unwrap_or(false);
        if asleep {
            for key in ["velocity", "angular_velocity"] {
                if let Some(value) = object.get(key) {
                    ensure!(super::solids::numbers::<3>(value)? == [0.; 3],
                        "{path}.asleep: give zero {key} to start at rest");
                }
            }
        }
        initial_rest.push(if asleep { rest_ticks } else { 0 });
        if let Some(value) = object.get("name") {
            let name = value.as_str().filter(|name| !name.trim().is_empty())
                .with_context(|| format!("{path}.name: give a nonempty body name"))?;
            ensure!(name != "world", "{path}.name: world is reserved for world attachments");
            if let Some(previous) = body_names.insert(name, id) {
                anyhow::bail!("{path}.name: {name:?} already names options.body[{previous}]; give each body a unique name");
            }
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
        let simplification = match shape {
            CollisionShape::Compound(children) => {
                columns.compound(body, children, &path, true, check_options).with_context(|| path.clone())?
            }
            CollisionShape::ConvexDecomposition { max_hulls, concavity, resolution } => {
                let key = (false, geometry.to_owned(), max_hulls, concavity.to_bits(), resolution);
                let hulls = decomp_cache.get(&key).cloned().unwrap_or_else(placeholder_hull);
                columns.compound_hulls(body, &hulls, true).with_context(|| path.clone())?;
                None
            }
            other => columns.solid(body, other, true).with_context(|| path.clone())?,
        };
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
            let simplification = match shape {
                CollisionShape::Compound(children) => {
                    columns.compound(collider, children, &path, false, check_options).with_context(|| path.clone())?
                }
                CollisionShape::ConvexDecomposition { max_hulls, concavity, resolution } => {
                    let node = collider["node"].as_str().with_context(|| format!("{path}.node: give a collider node name"))?;
                    let key = (true, node.to_owned(), max_hulls, concavity.to_bits(), resolution);
                    let hulls = decomp_cache.get(&key).cloned().unwrap_or_else(placeholder_hull);
                    columns.compound_hulls(collider, &hulls, false).with_context(|| path.clone())?;
                    None
                }
                other => columns.solid(collider, other, false).with_context(|| path.clone())?,
            };
            notice(&path, simplification);
            collider_rows.push((collider, base, 1));
        }
    }
    let global_count = columns.len(column!("position"));
    ensure!(
        global_count <= MAX_ACTIVE_BODIES,
        "give at most {MAX_ACTIVE_BODIES} active bodies and primitive colliders combined ({global_count} given)"
    );
    let mesh_sphere_contacts = columns.floats(column!("sphere_radius")).iter().any(|r| *r > 0.)
        || columns.has_sphere_child();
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
                let rows = super::mesh::bake(&scene, words, collider, base, &mut columns, mesh_sphere_contacts)?;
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
                let placement = super::solids::Placement::read_collider(collider)?;
                columns.float(column!("mesh_edge_info"), &[super::mesh::OPEN_EDGE_ANGLE, super::mesh::OPEN_EDGE_ANGLE, super::mesh::OPEN_EDGE_ANGLE, 0.]);
                columns.triangle([glam::DVec3::ZERO, glam::DVec3::X, glam::DVec3::Z], &placement)?;
                collider_rows.push((collider, base, 1));
                mesh_count += 1;
            }
        }
    }
    let mut joint_columns = BTreeMap::new();
    let mut joint_colors = 0;
    let mut joint_count = 0;
    let mut measure_joint_load = false;
    let mut has_glue = false;
    if let Some(rows) = options.get("joint") {
        let mut collider_names = BTreeMap::new();
        for (collider, first, _) in &collider_rows {
            let node = collider["node"].as_str().context("give a collider node name")?;
            ensure!(collider_names.insert(node, *first).is_none(), "ambiguous collider node {node:?}");
        }
        let joints = super::joints::read(rows, &body_names, &collider_names)?;
        joint_count = joints.len();
        measure_joint_load = joints.iter().any(|j| j.break_force.is_some() || j.break_torque.is_some());
        has_glue = joints.iter().any(|j| j.kind == super::joints::Kind::Glue);
        if !joints.is_empty() {
            (joint_columns, joint_colors) = super::joints::columns(&joints, bodies.len(), columns.floats(column!("local_centre")))?;
        }
    }
    let count = columns.len(column!("position"));
    let has_compound = columns.finalize_compounds(count)?;
    columns.whole(column!("neighbor_start"), columns.len(column!("neighbor_vertex")));
    let sphere_count = columns.floats(column!("sphere_radius")).iter()
        .filter(|radius| **radius > 0.).count();
    let analytic_count = columns.wholes(column!("shape_kind")).iter()
        .filter(|kind| **kind != 0).count();
    let leaves = global_count
        .checked_next_power_of_two()
        .context("too many bodies")?;
    let active = bodies.len();
    let active_hull = (0..active).any(|id| columns.body_has_hull(id));
    let total_hull_bodies = (0..global_count).filter(|&id| columns.body_has_hull(id)).count();
    // Pass selection reads the options, never a mesh's triangles, so the
    // solver's names and schedule follow from its record alone, as removal
    // derives them (`Source::Names`). A fixed mesh adds at least one
    // non-sphere row and an active hull is one, so counting each mesh once
    // decides this exactly as counting its triangles would.
    let hull_pairs = active_hull && total_hull_bodies + mesh_count > 1;
    let pairs = if has_compound {
        let active_parts: usize = (0..active).map(|id| columns.body_part_count(id)).sum();
        let total_parts: usize = (0..count).map(|id| columns.body_part_count(id)).sum();
        active_parts
            .checked_mul(total_parts - active_parts)
            .and_then(|v| {
                active_parts
                    .checked_mul(active_parts.saturating_sub(1))
                    .and_then(|n| v.checked_add(n / 2))
            })
            .context("pair address overflow")?
            .clamp(1, u32::MAX as usize / 4)
    } else {
        active
            .checked_mul(count - active)
            .and_then(|v| {
                active
                    .checked_mul(active - 1)
                    .and_then(|n| v.checked_add(n / 2))
            })
            .context("pair address overflow")?
            .clamp(1, u32::MAX as usize / 4)
    };
    let can_have_dense_island = active > RESIDENT_BODY_LIMIT && joint_count == 0;
    // This bound limits indices only. The first physical allocation holds
    // one pair. Worker lanes stride over the measured swept pairs.
    let pair_lanes = pairs.min(2 * active);
    let (_, tick) = assembly.simulation_dt(options)?;
    let interval = tick.as_f32();
    let gravity = options
        .get("gravity")
        .cloned()
        .unwrap_or(json!([0., -9.81, 0.]));
    let gravity: [f32; 3] = serde_json::from_value(gravity)?;
    let contact_distance = columns.floats(column!("inradius"))
        .iter()
        .take(active)
        .map(|radius| 0.02 * radius)
        .fold(0.001_f64, f64::min);
    let mut plan = Schedule {
        assembly,
        recipe: &RECIPE,
        steps: Vec::new(),
        has_prescribed_primitives: global_count > active,
        has_compound,
        contact_distance,
        joint_colors,
        measure_joint_load,
    };
    let clip_stride = 2 * columns
        .wholes(column!("corner_count"))
        .iter()
        .copied()
        .max()
        .unwrap_or(1) as usize;
    // Cap clip-scratch worker lanes so large body counts do not allocate
    // gigabytes of static polygon-clipping buffers; lanes stride over pairs.
    let face_lanes = pair_lanes.min(65_536);
    let scratch = face_lanes
        .checked_mul(2 * clip_stride)
        .context("clip scratch address overflow")?;
    ensure!(
        scratch <= u32::MAX as usize,
        "reduce the number or complexity of collision shapes to fit u32 contact storage"
    );
    let query_scratch_stride = if !has_compound {
        if mesh_count > 0 && active <= 32_768 { 32 } else if active <= 65_536 { 16 } else { 0 }
    } else {
        0
    };
    let mut state = Vec::new();
    let mut contact_columns = Vec::new();
    for (name, buf) in plan.recipe["buffers"].as_object().unwrap() {
        if name.starts_with("joint_") || name.starts_with("glue_") { continue; }
        if (name.starts_with("load_") || matches!(name.as_str(), "support_velocity" | "support_spin")) && joint_count == 0 { continue; }
        if name.starts_with("instance_") || name == "piece"
            || (name == "corner_ring" && sphere_count == 0)
            || (matches!(name.as_str(), "colour_claims" | "dense_counts" | "dense_dispatch" | "dense_roots" | "dense_pairs") && !can_have_dense_island)
        {
            continue;
        }
        let slots = match name.as_str() {
            "work_counts" => receipt::WORK_WORDS,
            "graph_cache" => 2,
            "colour_claims" => active * DENSE_COLOURS,
            "dense_counts" => 104,
            "dense_dispatch" => 106 * 3,
            "dense_roots" => 2 * active,
            "clock_scratch" => 8,
            "scan_blocks" => pair_scan.blocks,
            "scan_super" => pair_scan.superblocks,
            "radix_hist" => if active > 256 || leaves > SORT_BLOCK { 16 * global_count.div_ceil(256).min(256).max(1) + 16 } else { 1 },
            "tree_min" | "tree_max" => 2 * leaves,
            "sorted" => leaves,
            // Fixed mesh triangles live in the resident mesh BVH and are never
            // dynamic bodies, island members, or swept broad-phase leaves.
            "tube_lower" | "tube_upper" | "motion_range" | "pin_horizon"
            | "acceleration" | "last_acceleration" | "asleep" | "batch" | "counts" | "offsets"
            | "dense_impact" | "event_epoch" | "has_push"
            | "island_first" | "island_rest" | "island_size" | "island_support"
            | "limit_a" | "limit_b" | "local_active" | "local_bound" | "local_left"
            | "local_reset" | "local_step" | "local_sweeps" | "local_uncertified" | "local_witness"
            | "mask" | "member_first" | "member_index" | "member_rows" | "member_size"
            | "parent" | "physical_spin" | "physical_velocity" | "rest" | "sleep_root"
            | "support_count" | "support_head" | "support_incoming" | "support_load"
            | "support_moment" | "support_order" | "swept_min" | "swept_max"
            | "tick_changed" | "tick_velocity" | "turn" => global_count,
            "sat_queue_count" | "bounds_grew" | "load_count" | "event_count" | "corner_ring"
            | "mesh_base" | "mesh_start" | "mesh_end" | "mesh_lower" | "mesh_upper"
            | "mesh_escape" | "mesh_leaf" | "mesh_edge_info"
            | "required" | "remaining" | "remaining_word" | "advance" | "colour_count" | "cached_count" => 1,
            "pair_scratch" => if query_scratch_stride > 0 { (active * query_scratch_stride).max(1) } else { 1 },
            "motion_keys" => {
                if plan.has_prescribed_primitives {
                    contact_columns.push(plan.assembly.resource(name));
                }
                4
            },
            "event_words" => { contact_columns.push(plan.assembly.resource(name)); 5 },
            "sat_queue" | "load_link" | "load_span" | "load_linear" | "load_angular" | "impact_latch" | "cached_latch" | "impact_onset" | "pair_a" | "pair_b" | "feature_a" | "feature_b" | "normal" | "separation"
            | "witness_kind" | "clip_required" | "contact_count" | "colour"
            | "speculative" | "safe_interval" | "cached_a" | "cached_b" | "cached_constraint_count" | "cached_contacts" | "cached_kind"
            | "deferred" | "cached_deferred" | "patch_kind" | "patch_normal" | "cached_patch_kind" | "cached_patch_normal"
            | "cached_normal" | "cached_axes" | "colour_sizes" | "colour_offsets" | "colour_pairs" | "support_next" | "island_pairs" | "colour_end" | "dense_pairs" => { contact_columns.push(plan.assembly.resource(name)); 1 },
            "clip_point" | "clip_edge" => scratch,
            "anchor_a"
            | "anchor_b"
            | "feature_in"
            | "feature_out"
            | "impact_impulse" | "target_speed"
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
        } else if name == "rest" && initial_rest.iter().any(|&ticks| ticks != 0) {
            initial_rest.resize(global_count, 0);
            (Some(Rows::wholes(std::mem::take(&mut initial_rest))), global_count)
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
    for (name, rows) in joint_columns {
        let kind = match name.as_str() {
            "joint_rotation" | "joint_limits" | "joint_dof_spring" => "vec4",
            "joint_translation" => "vec3",
            "joint_dof_limits" => "vec2",
            _ => "u32",
        };
        let count = u32::try_from(rows.len()).context("too many joint rows")?;
        plan.assembly.add_buffer(&name, Buffer { element_type: serde_json::from_value(json!(kind))?,
            dims: Some([count,1,1]), rows: Some(rows) })?;
        state.push(name);
    }
    if joint_count > 0 {
        for (name, kind) in [("joint_broken","u32"), ("joint_reaction","vec3"), ("joint_couple","vec3"),
                              ("joint_support_linear","vec3"), ("joint_support_angular","vec3"),
                              ("joint_iter_linear","vec3"), ("joint_iter_angular","vec3"),
                              ("joint_spring_linear","vec3"), ("joint_spring_angular","vec3"),
                              ("joint_spring_support_linear","vec3"), ("joint_spring_support_angular","vec3"),
                              ("joint_history","u32"), ("joint_seed","u32"), ("joint_angle","f32"), ("joint_next_angle","f32")] {
            plan.assembly.add_buffer(name, Buffer { element_type: serde_json::from_value(json!(kind))?,
                dims: Some([u32::try_from(joint_count)?,1,1]), rows: None })?;
            state.push(name.into());
        }
    }
    if has_glue {
        let active_u32 = u32::try_from(active).context("too many glue bodies")?;
        for (name, kind) in [
            ("glue_parent", "u32"),
            ("glue_anchor", "u32"),
            ("glue_count", "u32"),
            ("glue_com", "vec4"),
            ("glue_rest_com", "vec4"),
            ("glue_vcom", "vec4"),
            ("glue_wcom", "vec4"),
            ("glue_phys_vcom", "vec4"),
            ("glue_phys_wcom", "vec4"),
        ] {
            plan.assembly.add_buffer(name, Buffer {
                element_type: serde_json::from_value(json!(kind))?,
                dims: Some([active_u32, 1, 1]),
                rows: None,
            })?;
            state.push(name.into());
        }
        let dynamic_ids: Vec<usize> = (0..active).collect();
        for (name, source, kind) in [
            ("glue_rest_pos", "position", "vec3"),
            ("glue_rest_rot", "rotation", "vec4"),
        ] {
            let rows = plan.assembly.added_rows(source).context("solver rows")?.select(&dynamic_ids);
            plan.assembly.add_buffer(name, Buffer {
                element_type: serde_json::from_value(json!(kind))?,
                dims: Some([active_u32, 1, 1]),
                rows: Some(rows),
            })?;
            state.push(name.into());
        }
    }
    if has_compound {
        for (name, kind) in [
            ("child_start", "u32"),
            ("child_count", "u32"),
            ("part_offset", "vec3"),
            ("part_rotation", "vec4"),
        ] {
            let rows = columns.take(name).with_context(|| format!("missing compound column {name}"))?;
            let slots = u32::try_from(rows.len()).context("too many compound rows")?;
            plan.assembly.add_buffer(
                name,
                Buffer {
                    element_type: serde_json::from_value(json!(kind))?,
                    dims: Some([slots, 1, 1]),
                    rows: Some(rows),
                },
            )?;
            state.push(name.into());
        }
        for name in ["shape_a", "shape_b", "cached_shape_a", "cached_shape_b"] {
            contact_columns.push(plan.assembly.resource(name));
            plan.assembly.add_buffer(
                name,
                Buffer {
                    element_type: vork_scene::v2::BufferType::U32,
                    dims: Some([1, 1, 1]),
                    rows: None,
                },
            )?;
            state.push(name.into());
        }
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
        let local = format!("{PIECES_PREFIX}{index}");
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
        let mut nodes = Vec::with_capacity(primitive_count);
        for (collider, _, _) in &collider_rows[..primitive_count] {
            let node = collider["node"].as_str().context("bind each collider to a mesh node")?;
            nodes.push(node);
        }
        let sample = plan.pass(
            "sample_collider",
            "sample_0",
            primitive_count,
            json!({"body": active, "colliders": {"geometries": nodes}}),
        )?;
        init.push(sample.clone());
        plan.steps.push(sample);
    }
    for (index, (collider, body, rows)) in collider_rows.into_iter().enumerate().skip(primitive_count) {
        let node = collider["node"].as_str().context("bind each collider to a mesh node")?;
        init.push(plan.pass("sample_collider", &format!("sample_{index}"), rows,
            json!({"body":body,"colliders":{"geometries":[node]}}))?);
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
    // Small heaps (<= SORT_BLOCK) run one workgroup bitonic pass; larger heaps
    // run an O(N) 30-bit 3D Morton code fixed-grid 4-bit GPU radix sort.
    if leaves <= SORT_BLOCK {
        plan.step("sort_bounds", "sort_bounds", 64, json!({"body_count":global_count,"run":0,"stride":0,"phase":0,"shift":0,"groups":1}))?;
    } else {
        let g = global_count.div_ceil(256).min(256).max(1);
        plan.step("sort_bounds", "sort_bounds_init", 1, json!({"body_count":global_count,"run":0,"stride":0,"phase":1,"shift":0,"groups":g}))?;
        plan.step("sort_bounds", "sort_bounds_aabb", begin_lanes, json!({"body_count":global_count,"run":0,"stride":0,"phase":2,"shift":0,"groups":g}))?;
        plan.step("sort_bounds", "sort_bounds_morton", leaves, json!({"body_count":global_count,"run":0,"stride":0,"phase":3,"shift":0,"groups":g}))?;
        for p in 0..8u32 {
            let src_is_b = p & 1;
            let shift = (4 * p) | (src_is_b << 5);
            plan.step("sort_bounds", &format!("sort_bounds_h{p}"), 64 * g, json!({"body_count":global_count,"run":0,"stride":0,"phase":4,"shift":shift,"groups":g}))?;
            plan.step("sort_bounds", &format!("sort_bounds_s{p}"), 16 * 64, json!({"body_count":global_count,"run":0,"stride":0,"phase":5,"shift":shift,"groups":g}))?;
            plan.step("sort_bounds", &format!("sort_bounds_g{p}"), 64, json!({"body_count":global_count,"run":0,"stride":0,"phase":6,"shift":shift,"groups":g}))?;
            let scatter_name = if p == 7 { "sort_bounds".to_owned() } else { format!("sort_bounds_w{p}") };
            plan.step("sort_bounds", &scatter_name, 64 * g, json!({"body_count":global_count,"run":0,"stride":0,"phase":7,"shift":shift,"groups":g}))?;
        }
    }
    // A refit encloses every child regardless of leaf ordering. Sort once at
    // tick entry, then keep those leaf IDs for all component replays and holds.
    if joint_count>0 {
        plan.step("joint_load","clear_joint_history",1,json!({"operation":0}))?;
        plan.step("joint_load","compact_joint_history",joint_count,json!({"operation":1}))?;
    }
    let sweep_start = plan.steps.len();
    plan.step("pose_shape", "pose_shape", global_count, json!({}))?;
    plan.steps.push("swept_bounds".into());
    // Refit each workgroup's subtree, then intermediate roots if needed, then the top levels.
    let roots = (leaves / REFIT_SPAN).max(1);
    plan.step("build_bounds", "build_bounds", 64 * roots, json!({"body_count":global_count,"subtree":REFIT_SPAN,"top":0}))?;
    if roots > REFIT_SPAN {
        let super_roots = roots / REFIT_SPAN;
        plan.step("build_bounds", "build_bounds_mid", 64 * super_roots, json!({"body_count":global_count,"subtree":REFIT_SPAN,"top":2}))?;
    }
    if roots > 1 {
        plan.step("build_bounds", "build_bounds_top", 64, json!({"body_count":global_count,"subtree":REFIT_SPAN,"top":1}))?;
    }
    // Dynamic rows precede every collider. The lower ID owns a pair, so
    // only a dynamic row can emit one, including dynamic–collider pairs.
    let sleep_skip: u32 = u32::from(joint_count == 0 && rest_ticks > 0);
    if sleep_skip != 0 {
        plan.step(
            "query_pairs",
            "wake_clear",
            active,
            json!({"body_count":global_count,"emit_pairs":2,"mesh_count":mesh_count,"active_count":active,"sleep_skip":1}),
        )?;
        plan.step(
            "query_pairs",
            "wake_scan",
            global_count,
            json!({"body_count":global_count,"emit_pairs":3,"mesh_count":mesh_count,"active_count":active,"sleep_skip":1}),
        )?;
        plan.step(
            "query_pairs",
            "wake_propagate",
            active,
            json!({"body_count":global_count,"emit_pairs":4,"mesh_count":mesh_count,"active_count":active,"sleep_skip":1}),
        )?;
    }
    for emit in [0, 1] {
        plan.step(
            "query_pairs",
            &format!("query_{emit}"),
            global_count,
            json!({"body_count":global_count,"emit_pairs":emit,"mesh_count":mesh_count,"active_count":active,"scratch_stride":query_scratch_stride,"sleep_skip":sleep_skip}),
        )?;
        if emit == 0 {
            plan.step(
                "pair_offsets",
                "pair_offsets",
                pair_scan.block_lanes,
                json!({"body_count":active,"lanes":pair_scan.block_lanes,"capacity":pairs,"phase":0}),
            )?;
            if pair_scan.blocks > 1 {
                plan.step(
                    "pair_offsets",
                    "pair_offsets_blocks",
                    pair_scan.superblock_lanes,
                    json!({"body_count":active,"lanes":pair_scan.superblock_lanes,"capacity":pairs,"phase":1}),
                )?;
                if pair_scan.superblocks > 1 {
                    plan.step(
                        "pair_offsets",
                        "pair_offsets_super",
                        64,
                        json!({"body_count":active,"lanes":64,"capacity":pairs,"phase":2}),
                    )?;
                }
                plan.step(
                    "pair_offsets",
                    "pair_offsets_apply",
                    pair_scan.block_lanes,
                    json!({"body_count":active,"lanes":pair_scan.block_lanes,"capacity":pairs,"phase":3}),
                )?;
            }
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
        if matches!(op, "convex_axes" | "face_contact" | "sphere_contact" | "analytic_contact") {
            inputs["contact_distance"] = contact_distance.into();
        }
        if same_pose != 0 {
            inputs["same_pose"] = json!(same_pose);
            inputs["skip_if_unmodified"] = json!(1);
        }
        if matches!(op, "convex_axes" | "sphere_contact" | "analytic_contact") {
            inputs["mesh_body_start"] = global_count.into();
        }
        if op == "face_contact" {
            inputs["pair_lanes"] = json!(face_lanes);
            return Ok((face_lanes, inputs));
        }
        if op != "convex_axes" { return Ok((pair_lanes, inputs)); }
        // Outgoing pairs keep their pose and reuse cached witnesses (1 lane/pair).
        // Incoming pairs run Phase 1 (1 lane/pair fast cache/box-box/GJK, queuing
        // surviving contacting/triangle hull pairs) followed by Phase 2 (64 lanes
        // per queued pair).
        let lanes = 1;
        let slots = if same_pose != 0 {
            axis_slots(1)?
        } else {
            pairs.min(AXIS_THREADS).max(pair_lanes).next_multiple_of(64)
        };
        inputs["pair_lanes"] = json!(slots);
        inputs["axis_lanes"] = json!(lanes);
        if same_pose == 0 {
            inputs["phase"] = json!(1);
        }
        Ok((slots * lanes, inputs))
    };
    for op in [
        "convex_axes",
        "sphere_contact",
        "analytic_contact",
        "face_contact",
        "edge_contact",
    ] {
        let supported = match op {
            "sphere_contact" => sphere_count > 0,
            "analytic_contact" => analytic_count > 0,
            _ => hull_pairs,
        };
        if !supported { continue; }
        let (lanes, inputs) = pass(op, 0)?;
        plan.step(op, op, lanes, inputs)?;
        if op == "convex_axes" {
            let sat_groups = pairs.min(AXIS_THREADS / 64).max(1);
            plan.step(
                "convex_axes_sat",
                "convex_axes_sat",
                sat_groups * 64,
                json!({
                    "pair_capacity": pairs,
                    "pair_lanes": sat_groups,
                    "contact_distance": contact_distance,
                    "skip_if_unmodified": 0,
                    "mesh_body_start": global_count,
                }),
            )?;
        }
    }
    // Solving changes velocities while vertices, inertia and leaf membership
    // stay fixed. Refit the same tree to the outgoing swept bounds, skipping
    // the entire outgoing broad and narrow phase when no swept AABB grew.
    let mut broad_and_axes = Vec::new();
    broad_and_axes.push(plan.pass(
        "swept_bounds",
        "outgoing_swept_bounds",
        global_count,
        json!({"interval":interval,"contact_distance":contact_distance,"track_growth":1}),
    )?);
    broad_and_axes.push(plan.pass(
        "build_bounds",
        "outgoing_build_bounds",
        64 * roots,
        json!({"body_count":global_count,"subtree":REFIT_SPAN,"top":0,"skip_if_unmodified":1}),
    )?);
    if roots > REFIT_SPAN {
        let super_roots = roots / REFIT_SPAN;
        broad_and_axes.push(plan.pass(
            "build_bounds",
            "outgoing_build_bounds_mid",
            64 * super_roots,
            json!({"body_count":global_count,"subtree":REFIT_SPAN,"top":2,"skip_if_unmodified":1}),
        )?);
    }
    if roots > 1 {
        broad_and_axes.push(plan.pass(
            "build_bounds",
            "outgoing_build_bounds_top",
            64,
            json!({"body_count":global_count,"subtree":REFIT_SPAN,"top":1,"skip_if_unmodified":1}),
        )?);
    }
    if sleep_skip != 0 {
        broad_and_axes.push(plan.pass(
            "query_pairs",
            "outgoing_wake_clear",
            active,
            json!({"body_count":global_count,"emit_pairs":2,"mesh_count":mesh_count,"skip_if_unmodified":1,"active_count":active,"sleep_skip":1}),
        )?);
        broad_and_axes.push(plan.pass(
            "query_pairs",
            "outgoing_wake_scan",
            global_count,
            json!({"body_count":global_count,"emit_pairs":3,"mesh_count":mesh_count,"skip_if_unmodified":1,"active_count":active,"sleep_skip":1}),
        )?);
        broad_and_axes.push(plan.pass(
            "query_pairs",
            "outgoing_wake_propagate",
            active,
            json!({"body_count":global_count,"emit_pairs":4,"mesh_count":mesh_count,"skip_if_unmodified":1,"active_count":active,"sleep_skip":1}),
        )?);
    }
    for emit in [0, 1] {
        broad_and_axes.push(plan.pass(
            "query_pairs",
            &format!("outgoing_query_{emit}"),
            global_count,
            json!({"body_count":global_count,"emit_pairs":emit,"mesh_count":mesh_count,"skip_if_unmodified":1,"active_count":active,"scratch_stride":query_scratch_stride,"sleep_skip":sleep_skip}),
        )?);
        if emit == 0 {
            broad_and_axes.push(plan.pass(
                "pair_offsets",
                "outgoing_pair_offsets",
                pair_scan.block_lanes,
                json!({"body_count":active,"lanes":pair_scan.block_lanes,"capacity":pairs,"skip_if_unmodified":1,"phase":0}),
            )?);
            if pair_scan.blocks > 1 {
                broad_and_axes.push(plan.pass(
                    "pair_offsets",
                    "outgoing_pair_offsets_blocks",
                    pair_scan.superblock_lanes,
                    json!({"body_count":active,"lanes":pair_scan.superblock_lanes,"capacity":pairs,"skip_if_unmodified":1,"phase":1}),
                )?);
                if pair_scan.superblocks > 1 {
                    broad_and_axes.push(plan.pass(
                        "pair_offsets",
                        "outgoing_pair_offsets_super",
                        64,
                        json!({"body_count":active,"lanes":64,"capacity":pairs,"skip_if_unmodified":1,"phase":2}),
                    )?);
                }
                broad_and_axes.push(plan.pass(
                    "pair_offsets",
                    "outgoing_pair_offsets_apply",
                    pair_scan.block_lanes,
                    json!({"body_count":active,"lanes":pair_scan.block_lanes,"capacity":pairs,"skip_if_unmodified":1,"phase":3}),
                )?);
            }
        }
    }
    broad_and_axes.push(plan.pass(
        "order_pairs",
        "outgoing_order_pairs",
        active,
        json!({"capacity":pairs,"skip_if_unmodified":1}),
    )?);
    for op in ["convex_axes", "sphere_contact", "analytic_contact"] {
        let supported = match op {
            "sphere_contact" => sphere_count > 0,
            "analytic_contact" => analytic_count > 0,
            _ => hull_pairs,
        };
        if !supported { continue; }
        let (lanes, inputs) = pass(op, 1)?;
        broad_and_axes.push(plan.pass(op, &format!("outgoing_{op}"), lanes, inputs)?);
        if op == "convex_axes" {
            let sat_groups = pairs.min(AXIS_THREADS / 64).max(1);
            broad_and_axes.push(plan.pass(
                "convex_axes_sat",
                "outgoing_convex_axes_sat",
                sat_groups * 64,
                json!({
                    "pair_capacity": pairs,
                    "pair_lanes": sat_groups,
                    "contact_distance": contact_distance,
                    "skip_if_unmodified": 1,
                    "mesh_body_start": global_count,
                }),
            )?);
        }
    }
    plan.step("prepare_contacts","prepare_contacts",pair_lanes,json!({"pair_capacity":pairs,"pair_lanes":pair_lanes,"interval":interval,"slop":0.5*contact_distance,"correction_fraction":0.2,"max_correction_speed":1.0,"restitution_threshold":0.004,"gravity":gravity,"sweep_cap":SWEEP_CAP,"sleep_skip":sleep_skip}))?;
    if pair_lanes > 64 {
        plan.step("wake_changes", "wake_changes_init", 1, json!({"pair_capacity":pairs,"lanes":1,"phase":1,"sleep_skip":sleep_skip}))?;
        plan.step("wake_changes", "wake_changes", pair_lanes, json!({"pair_capacity":pairs,"lanes":pair_lanes,"phase":2,"sleep_skip":sleep_skip}))?;
    } else {
        plan.step("wake_changes","wake_changes",64,json!({"pair_capacity":pairs,"lanes":64,"sleep_skip":sleep_skip}))?;
    }
    let island_inputs = |count_rest: u32, lanes: usize, phase: u32| json!({
        "body_count":active, "pair_capacity":pairs,
        "lanes":lanes, "rest_ticks":rest_ticks,
        "linear_limit":0.002, "angular_limit":0.004, "count_rest":count_rest,
        "phase":phase, "sleep_skip":sleep_skip
    });
    if active > 64 {
        let support_lanes = pair_lanes.max(active);
        plan.step("islands", "wake_islands_init", active, island_inputs(0, active, 1))?;
        plan.step("islands", "wake_islands_connect", pair_lanes, island_inputs(0, pair_lanes, 2))?;
        plan.step("islands", "wake_islands_roots", active, island_inputs(0, active, 3))?;
        plan.step("islands", "wake_islands_support", support_lanes, island_inputs(0, support_lanes, 4))?;
        plan.step("islands", "wake_islands", active, island_inputs(0, active, 5))?;
    } else {
        plan.step("islands", "wake_islands", 64, island_inputs(0, 64, 0))?;
    }
    let colour_inputs = |roots: usize, phase: u32, lanes: usize, shift: u32, groups: usize| json!({
        "body_count":active, "pair_capacity":pairs, "lanes":lanes,
        "active":active, "colour_roots":roots, "phase":phase, "shift":shift, "groups":groups
    });
    if active <= 256 {
        plan.step("color_pairs", "partition_pairs", 64, colour_inputs(0, 0, 64, 0, 1))?;
    } else {
        let g = active.div_ceil(256).min(256).max(1);
        let pair_bits = (usize::BITS - active.leading_zeros()).max(1);
        let pair_passes = pair_bits.div_ceil(4) as usize;
        let member_bits = (usize::BITS - (active - 1).leading_zeros()).max(1);
        let member_passes = member_bits.div_ceil(4) as usize;
        plan.step("color_pairs", "partition_zero", active, colour_inputs(0, 1, active, 0, g))?;
        plan.step("color_pairs", "partition_pairs_prep", pair_lanes,
            colour_inputs(0, 2, pair_lanes, (pair_passes % 2) as u32, g))?;
        for p in 0..pair_passes {
            let src_is_b = ((pair_passes - p) % 2) as u32;
            let shift = (4 * p) as u32 | (src_is_b << 5);
            plan.step("color_pairs", &format!("partition_pairs_h{p}"), 64 * g, colour_inputs(0, 3, 64 * g, shift, g))?;
            plan.step("color_pairs", &format!("partition_pairs_s{p}"), 16 * 64, colour_inputs(0, 4, 16 * 64, shift, g))?;
            plan.step("color_pairs", &format!("partition_pairs_g{p}"), 64, colour_inputs(0, 5, 64, shift, g))?;
            plan.step("color_pairs", &format!("partition_pairs_w{p}"), 64 * g, colour_inputs(0, 6, 64 * g, shift, g))?;
        }
        plan.step("color_pairs", "partition_pairs_ranges", pair_lanes, colour_inputs(0, 7, pair_lanes, 0, g))?;
        plan.step("color_pairs", "partition_members_prep", active,
            colour_inputs(0, 2, active, 2 | ((member_passes % 2) as u32), g))?;
        for p in 0..member_passes {
            let src_is_b = ((member_passes - p) % 2) as u32;
            let shift = (4 * p) as u32 | (src_is_b << 5) | (1 << 6);
            plan.step("color_pairs", &format!("partition_members_h{p}"), 64 * g, colour_inputs(0, 3, 64 * g, shift, g))?;
            plan.step("color_pairs", &format!("partition_members_s{p}"), 16 * 64, colour_inputs(0, 4, 16 * 64, shift, g))?;
            plan.step("color_pairs", &format!("partition_members_g{p}"), 64, colour_inputs(0, 5, 64, shift, g))?;
            plan.step("color_pairs", &format!("partition_members_w{p}"), 64 * g, colour_inputs(0, 6, 64 * g, shift, g))?;
        }
        plan.step("color_pairs", "partition_members_ranges", active, colour_inputs(0, 8, active, 0, g))?;
        plan.step("color_pairs", "partition_pairs", active, colour_inputs(0, 9, active, 0, g))?;
    }
    plan.step("color_pairs", "color_pairs", 64 * active, colour_inputs(if can_have_dense_island { DENSE_ROWS } else { 1 }, 0, 64, 0, 1))?;
    if can_have_dense_island { dense_colouring(&mut plan, active, pair_lanes, pairs)?; }
    if can_have_dense_island {
        for (phase, name, lanes) in [
            (5, "support_load_reset", 1),
            (1, "support_load_scan", pair_lanes),
            (2, "support_load_init", active),
            (3, "support_load_link", pair_lanes),
            (4, "support_load_dense", active),
        ] {
            plan.step("support_load", name, lanes, json!({
                "lanes":lanes, "pair_capacity":pairs, "gravity":gravity, "interval":interval,
                "max_rows":DENSE_ROWS, "phase":phase, "body_count":active
            }))?;
        }
    }
    plan.step("support_load", "support_load", 64 * active, json!({
        "lanes":64, "pair_capacity":pairs, "gravity":gravity, "interval":interval,
        "max_rows": if can_have_dense_island { DENSE_ROWS } else { 0 },
        "phase":0, "body_count":active
    }))?;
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
        plan.step("dense_colour", "dense_impact_scan", 64, json!({
            "phase":6, "round_index":0, "lanes":pair_lanes, "pair_capacity":pairs,
            "min_rows":DENSE_ROWS, "body_count":active, "indirect_slot":71,
        }))?;
        plan.step("dense_colour", "dense_plan_solve", 64, json!({
            "phase":15, "round_index":0, "lanes":pair_lanes, "pair_capacity":pairs,
            "min_rows":DENSE_ROWS, "body_count":active, "indirect_slot":0xffffu32,
        }))?;
        let mut iterations = Vec::new();
        // Solve dense contacts at pure physical velocity targets; when any
        // contact exceeds slop, run a velocity-free split-impulse push pass.
        for (phase, repeats) in [("warm", 1), ("physical", 11), ("capture", 1), ("iterate", 12)] {
            let physical = u32::from(phase == "physical" || phase == "capture");
            let slot_base = if physical != 0 { DENSE_COLOURS + 1 } else { 0 };
            let mut passes = Vec::new();
            for colour in 0..=DENSE_COLOURS {
                passes.push(plan.pass("dense_solve", &format!("solve_{phase}_{colour}"), 64,
                    json!({"pair_capacity":pairs,"lanes":active,"colour_index":colour,
                           "warm_start":u32::from(phase=="warm"),"physical":physical,
                           "capture":u32::from(phase=="capture"),"min_rows":DENSE_ROWS,
                           "indirect_slot":slot_base + colour,"push":0}))?);
            }
            for _ in 0..repeats { iterations.extend_from_slice(&passes); }
        }
        iterations.push(plan.pass("dense_solve", "solve_push_prep", 64,
            json!({"pair_capacity":pairs,"lanes":active,"colour_index":DENSE_COLOURS + 1,
                   "warm_start":0,"physical":0,"capture":0,"min_rows":DENSE_ROWS,
                   "indirect_slot":105,"push":2}))?);
        let mut push_passes = Vec::new();
        for colour in 0..=DENSE_COLOURS {
            push_passes.push(plan.pass("dense_solve", &format!("solve_push_{colour}"), 64,
                json!({"pair_capacity":pairs,"lanes":active,"colour_index":colour,
                       "warm_start":0,"physical":0,"capture":0,"min_rows":DENSE_ROWS,
                       "indirect_slot":72 + colour,"push":1}))?);
        }
        for _ in 0..16 { iterations.extend_from_slice(&push_passes); }
        plan.steps.extend(iterations);
    }
    if active > 64 {
        let support_lanes = pair_lanes.max(active);
        plan.step("islands", "count_rest_init", active, island_inputs(3, active, 1))?;
        plan.step("islands", "count_rest_support", support_lanes, island_inputs(3, support_lanes, 4))?;
        plan.step("islands", "count_rest", active, island_inputs(3, active, 5))?;
    } else {
        plan.step("islands", "count_rest", 64, island_inputs(3, 64, 0))?;
    }
    if measure_joint_load {
        plan.step("joint_load","check_impact_load",joint_count,json!({"operation":4}))?;
    }
    if has_glue {
        let glue_inputs = |phase: u32| json!({"phase":phase,"body_count":active,"pair_capacity":pairs});
        plan.step("glue_rigid", "glue_init", active, glue_inputs(0))?;
        plan.step("glue_rigid", "glue_connect", joint_count, glue_inputs(1))?;
        plan.step("glue_rigid", "glue_roots", active, glue_inputs(2))?;
        plan.step("glue_rigid", "glue_anchors", joint_count, glue_inputs(3))?;
        plan.step("glue_rigid", "glue_solve", active, glue_inputs(4))?;
        plan.step("glue_rigid", "glue_apply", active, glue_inputs(5))?;
    }
    plan.step("end_episodes","end_episodes",pair_lanes,json!({"pair_lanes":pair_lanes,"sleep_skip":sleep_skip}))?;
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
    let pair_lanes_64 = pair_lanes.div_ceil(64) * 64;
    if global_count <= 256 && pair_lanes <= 256 {
        plan.step("clock", "choose_advance", 64, clock(1, 64))?;
    } else {
        plan.step("clock", "choose_init", begin_lanes, clock(10, begin_lanes))?;
        plan.step("clock", "choose_bounds", pair_lanes_64, clock(11, pair_lanes_64))?;
        plan.step("clock", "choose_witness", pair_lanes_64, clock(12, pair_lanes_64))?;
        plan.step("clock", "choose_roots", begin_lanes, clock(13, begin_lanes))?;
        plan.step("clock", "choose_broadcast", begin_lanes, clock(14, begin_lanes))?;
        plan.step("clock", "choose_advance", 1, clock(1, 1))?;
    }
    plan.step("advance_pose", "advance_pose", global_count, json!({}))?;
    if has_glue {
        plan.step("glue_rigid", "glue_pose", active, json!({"phase":6,"body_count":active,"pair_capacity":pairs}))?;
    }
    if joint_count>0 {
        plan.step("joint_load","commit_joints",joint_count,json!({"operation":2}))?;
        plan.step("joint_load","check_joint_storage",1,json!({"operation":3}))?;
    }
    // Repeat indices count from the solver's first step; insertion offsets them.
    let start = sweep_start;
    let end = plan.steps.len();
    // Report stationary tails after every outgoing trajectory has been checked.
    if global_count <= 256 {
        plan.step("clock", "finish_tick", 1, clock(2, 1))?;
    } else {
        plan.step("clock", "finish_tick_scan", begin_lanes, clock(16, begin_lanes))?;
        plan.step("clock", "finish_tick", 1, clock(17, 1))?;
    }
    let finish_key = plan.assembly.resource("finish_tick");
    plan.assembly.part.tables.get_mut("programs").unwrap().get_mut(&finish_key).unwrap()["sim_receipt"] = json!("rigid");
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
    let direct = 0xffffu32;
    for (phase, name, dispatch) in [
        (9, "dense_reset_roots", 64),
        (10, "dense_find_roots", active),
        (11, "dense_plan_colour", 64),
    ] {
        plan.step("dense_colour", name, dispatch, json!({
            "phase":phase, "round_index":0, "lanes":lanes, "pair_capacity":pairs,
            "body_count":active, "min_rows":DENSE_ROWS, "indirect_slot":direct,
        }))?;
    }
    for round in 0..4 {
        for (phase, name, slot) in [(0, "clear", 66), (1, "propose", 67), (2, "accept", 67)] {
            plan.step("dense_colour", &format!("colour_{name}_{round}"), 64,
                json!({"phase":phase,"round_index":round,"lanes":lanes,"pair_capacity":pairs,
                       "body_count":active,"min_rows":DENSE_ROWS,"indirect_slot":slot}))?;
        }
    }
    plan.step("dense_colour", "dense_plan_extra", 64, json!({
        "phase":12, "round_index":0, "lanes":lanes, "pair_capacity":pairs,
        "body_count":active, "min_rows":DENSE_ROWS, "indirect_slot":direct,
    }))?;
    for round in 4..6 {
        for (phase, name, slot) in [(0, "clear", 70), (1, "propose", 69), (2, "accept", 69)] {
            plan.step("dense_colour", &format!("colour_{name}_{round}"), 64,
                json!({"phase":phase,"round_index":round,"lanes":lanes,"pair_capacity":pairs,
                       "body_count":active,"min_rows":DENSE_ROWS,"indirect_slot":slot}))?;
        }
    }
    // The residual is canonical within each component, including when its
    // maximum degree exceeds the palette.
    for (phase, name, slot) in [
        (13, "dense_plan_residual", direct),
        (3, "colour_residual", 68),
        (14, "dense_prefix_offsets", direct),
        (5, "pack_colour_rows", 67),
    ] {
        plan.step("dense_colour", name, 64, json!({
            "phase":phase, "round_index":0, "lanes":lanes, "pair_capacity":pairs,
            "min_rows":DENSE_ROWS, "body_count":active, "indirect_slot":slot,
        }))?;
    }
    Ok(())
}
