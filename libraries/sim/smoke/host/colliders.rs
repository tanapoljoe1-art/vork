//! Smoke boundary reconstruction from sampled mesh endpoints.
use super::super::{collider_boundary::{self, Boundary}, collider_mesh::refit_levels, Assembly};
use anyhow::{Context, Result};
use serde_json::{json, Value};

const REFIT_SOURCE: &str = include_str!("../../sparse/programs/collider_union.slang");
const REFIT_BUFFERS: [&str; 4] = ["refit_order", "nodes", "lower", "upper"];

pub(super) struct ColliderPlan {
    pub fixed_init_cells: Vec<String>,
    pub init_cells: Vec<String>,
    pub step_cells: Vec<String>,
    pub reset_cells: Vec<String>,
    pub cache_fixed: bool,
    pub omit_fixed_steps: bool,
    pub has_resets: bool,
}

/// Conservative tile-count bound for the compact fixed collider cache.
/// Guaranteed >= the number of tiles marked by `collider_support.slang` +
/// `collider_columns.slang` for every fixed mesh, while staying bounded by the
/// fixed meshes' tile footprints instead of growing with solver fluid tiles.
fn fixed_tile_capacity(
    meshes: &[Boundary],
    origin: [f32; 3],
    cell: [f32; 3],
    tile_dims: [u32; 3],
) -> u32 {
    let tile = [8. * cell[0], 8. * cell[1], 8. * cell[2]];
    let [nx, ny, nz] = tile_dims.map(|n| n as usize);
    let total = nx.saturating_mul(ny).saturating_mul(nz);
    if total == 0 {
        return 1;
    }
    let mut occupied = vec![0u64; total.div_ceil(64)];
    let mut set = |tx: usize, ty: usize, tz: usize| {
        let idx = tx + nx * (ty + ny * tz);
        occupied[idx >> 6] |= 1u64 << (idx & 63);
    };
    let mut col_z = vec![(u32::MAX, 0u32); nx * ny];
    for mesh in meshes {
        let Some(positions) = &mesh.fixed_positions else { continue };
        if mesh.triangles.is_empty() || positions.is_empty() {
            continue;
        }
        // Check topological closure & consistent orientation by vertex position
        // (meshes with UV seams or split face normals duplicate vertex indices):
        // every directed non-degenerate edge pairs with an opposite edge, so
        // signed z-ray crossings sum to zero above each column's highest triangle.
        let mut edges = std::collections::HashMap::<([u32; 3], [u32; 3]), i32>::with_capacity(mesh.triangles.len() * 2);
        let bit_point = |v: u32| positions[v as usize].map(|c| (c + 0.).to_bits());
        for &[a, b, c] in &mesh.triangles {
            let [pa, pb, pc] = [bit_point(a), bit_point(b), bit_point(c)];
            for (u, v) in [(pa, pb), (pb, pc), (pc, pa)] {
                if u == v { continue; }
                let (key, dir) = if u < v { ((u, v), 1) } else { ((v, u), -1) };
                *edges.entry(key).or_default() += dir;
            }
        }
        let closed = edges.values().all(|&balance| balance == 0);
        col_z.fill((u32::MAX, 0u32));
        for &[i0, i1, i2] in &mesh.triangles {
            let p0 = positions[i0 as usize];
            let p1 = positions[i1 as usize];
            let p2 = positions[i2 as usize];
            let lo = [p0[0].min(p1[0]).min(p2[0]), p0[1].min(p1[1]).min(p2[1]), p0[2].min(p1[2]).min(p2[2])];
            let hi = [p0[0].max(p1[0]).max(p2[0]), p0[1].max(p1[1]).max(p2[1]), p0[2].max(p1[2]).max(p2[2])];
            let mut first_raw = [0.0f32; 3];
            let mut last_raw = [0.0f32; 3];
            for a in 0..3 {
                let t_lo = (lo[a] - origin[a]) / tile[a];
                let t_hi = (hi[a] - origin[a]) / tile[a];
                let eps = 64. * f32::EPSILON * (t_lo.abs().max(t_hi.abs()) + 1.);
                first_raw[a] = (t_lo - eps).floor() - 1.;
                last_raw[a] = (t_hi + eps).floor() + 1.;
            }
            if first_raw[0] > (nx - 1) as f32 || last_raw[0] < 0.
                || first_raw[1] > (ny - 1) as f32 || last_raw[1] < 0.
            {
                continue;
            }
            let x0 = first_raw[0].max(0.) as usize;
            let x1 = last_raw[0].min((nx - 1) as f32) as usize;
            let y0 = first_raw[1].max(0.) as usize;
            let y1 = last_raw[1].min((ny - 1) as f32) as usize;
            // Triangles below z=0 clamp crossings to z=0; triangles above z=nz
            // can still cap an enclosing shell whose bottom lies inside/below.
            let z_lo_tri = if first_raw[2] > (nz - 1) as f32 {
                tile_dims[2]
            } else {
                first_raw[2].max(0.) as u32
            };
            let z_hi_tri = if last_raw[2] < 0. {
                0
            } else {
                last_raw[2].min((nz - 1) as f32) as u32
            };
            for ty in y0..=y1 {
                for tx in x0..=x1 {
                    let slot = &mut col_z[ty * nx + tx];
                    slot.0 = slot.0.min(z_lo_tri);
                    slot.1 = slot.1.max(z_hi_tri);
                }
            }
        }
        for ty in 0..ny {
            for tx in 0..nx {
                let (z0, z1) = col_z[ty * nx + tx];
                if z0 >= tile_dims[2] {
                    continue;
                }
                let end = if closed { z1 } else { tile_dims[2] - 1 };
                for tz in z0..=end {
                    set(tx, ty, tz as usize);
                }
            }
        }
    }
    let count: u32 = occupied.iter().map(|word| word.count_ones()).sum();
    count.max(1)
}

pub(super) fn install(
    assembly: &mut Assembly,
    names: &[String],
    grid: super::collider_admission::Grid,
    tile_dims:[u32;3],
    full_domain: bool,
    shape: &mut Value,
    admit_fire: impl Fn() -> Result<()>,
) -> Result<ColliderPlan> {
    if names.is_empty() {
        if !matches!(assembly.source, super::super::Source::Names(_)) {
            admit_fire()?;
        }
        return Ok(ColliderPlan {
            fixed_init_cells: Vec::new(),
            init_cells: Vec::new(),
            step_cells: Vec::new(),
            reset_cells: Vec::new(),
            cache_fixed: false,
            omit_fixed_steps: false,
            has_resets: false,
        });
    }
    let super::collider_admission::Grid { origin, cell, open, .. } = grid;
    let meshes = match assembly.source.collider_scene(names.iter().map(|n| Ok(n.as_str())),
        |scene, words| {
            let transforms = collider_boundary::fixed_transforms(scene, names)?;
            let fixed: Vec<bool> = (0..names.len()).map(|index| transforms.contains_key(&index)).collect();
            let candidates = super::collider_admission::admit(scene, words, names, &grid, &fixed)?;
            admit_fire()?;
            Ok((collider_boundary::build(scene, words, names, &transforms)?, candidates))
        })? {
        Some((meshes, candidates)) => {
            assembly.part.collider_column_budget = candidates.map(|candidates| (
                assembly.resource("substeps"),
                vork_scene::v2::ColliderColumnBudget {
                    candidates,
                    per_tick_limit: super::collider_admission::COLUMN_LIMIT,
                },
            ));
            meshes
        },
        None => {
            let super::super::Source::Names(scene) = assembly.source else { unreachable!() };
            let mut meshes = Vec::new();
            for index in 0..names.len() {
                let key = |field: &str| assembly.resource(&format!("collider_{index}_{field}"));
                let fixed = scene["materials"][key("refit")]["inputs"]["start"]["buffer"] == key("fixed_positions");
                meshes.push(Boundary { index, nodes: vec![[0,1,1]], vertices: 1, triangles: vec![[0;3]], order: vec![0],
                    fixed_positions: fixed.then(Vec::new) });
            }
            meshes
        }
    };
    assembly.add_json_buffer("any_jump",&json!({"type":"u32","data":[0]}))?;
    assembly.add_json_buffer("collider_clock_budget",&json!({"type":"u32","data":[0,0]}))?;
    let budget=assembly.resource("collider_clock_budget");
    assembly.part.state.push(budget.clone());
    let jumps=assembly.resource("any_jump");
    assembly.part.state.push(jumps.clone());
    assembly.add("programs","clear_jump",json!({"schedule":"simulation","dispatch":1,"program":"sim/sparse_collider_clock"}))?;
    assembly.add("materials","clear_jump",json!({"program":assembly.resource("clear_jump"),"inputs":{"any_jump":{"buffer":jumps},"budget":{"buffer":budget}}}))?;
    assembly.part.init.push(assembly.resource("clear_jump"));
    assembly.part.steps.push(assembly.resource("clear_jump"));
    let dynamic_flags: Vec<u32> = meshes.iter().map(|m| u32::from(m.fixed_positions.is_none())).collect();
    let any_fixed = dynamic_flags.iter().any(|&dynamic| dynamic == 0);
    let all_fixed = !dynamic_flags.is_empty() && dynamic_flags.iter().all(|&dynamic| dynamic == 0);
    // An all-fixed full-domain solver keeps its static directory and solid
    // fields intact in place after init, needing zero extra cache memory.
    // Sparse and mixed fixed scenes compact fixed tiles into a dedicated
    // cache sized only to the fixed colliders' tile footprint.
    let cache_fixed = match assembly.source {
        super::super::Source::Names(scene) => {
            any_fixed && scene["buffers"].get(assembly.resource("fixed_page")).is_some()
        }
        _ => any_fixed && !(all_fixed && full_domain),
    };
    let omit_fixed_steps = any_fixed;
    let has_resets = !all_fixed;
    let tile_count: u32 = tile_dims.into_iter().product();
    let fixed_blocks = tile_count.div_ceil(256);
    if cache_fixed {
        let fixed_cap = if matches!(assembly.source, super::super::Source::Names(_)) {
            1
        } else {
            fixed_tile_capacity(&meshes, origin, cell, tile_dims)
        };
        let fixed_cells = fixed_cap.checked_mul(512).context("fixed smoke collider cache exceeds u32")?;
        for (field, desc) in [
            ("fixed_mask", json!({"type":"u32","dims":tile_dims})),
            ("fixed_page", json!({"type":"u32","dims":tile_dims})),
            ("fixed_blocks", json!({"type":"u32","dims":[fixed_blocks,1,1]})),
            ("fixed_required", json!({"type":"u32","dims":[1,1,1]})),
            ("fixed_solid", json!({"type":"u32","dims":[fixed_cells,1,1]})),
            ("fixed_covered", json!({"type":"vec3","dims":[fixed_cells,1,1]})),
        ] {
            assembly.add_json_buffer(field, &desc)?;
            assembly.part.state.push(assembly.resource(field));
        }
        if open {
            assembly.add_json_buffer("fixed_covered_high", &json!({"type":"vec3","dims":[fixed_cells,1,1]}))?;
            assembly.part.state.push(assembly.resource("fixed_covered_high"));
        }
        assembly.add("programs", "clear_fixed_mask", json!({
            "schedule":"simulation","dispatch":tile_count,
            "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i){fixed_mask_store(c.id.x,0u);}"
        }))?;
        assembly.add("materials", "clear_fixed_mask", json!({
            "program":assembly.resource("clear_fixed_mask"),
            "inputs":{"fixed_mask":{"buffer":assembly.resource("fixed_mask")}}
        }))?;
        assembly.part.init.push(assembly.resource("clear_fixed_mask"));
        if !full_domain {
            assembly.add("programs", "mark_fixed_support", json!({
                "schedule":"simulation","dispatch":tile_count,
                "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i){if(fixed_page_load(c.id.x)!=0xffffffffu) support_atomic_or(c.id.x,1u);}"
            }))?;
            assembly.add("materials", "mark_fixed_support", json!({
                "program":assembly.resource("mark_fixed_support"),
                "inputs":{
                    "fixed_page":{"buffer":assembly.resource("fixed_page")},
                    "support":{"buffer":assembly.resource("support")}
                }
            }))?;
            assembly.part.steps.push(assembly.resource("mark_fixed_support"));
        }
    }
    let mut fixed_init_cells = Vec::new();
    let mut init_cells = Vec::new();
    let mut step_cells = Vec::new();
    let mut resets = Vec::new();
    // The clear-mask bindings record whether this expansion used the signed
    // crossing layout. Earlier expansions leave those column names available.
    let crossing_layout = match assembly.source {
        super::super::Source::Names(scene) => scene["materials"][assembly.resource("collider_0_clear_mask")]["inputs"]
            .get("incoming_crossings").is_some(),
        _ => true,
    };
    let joint = meshes.len() > 1 && crossing_layout;
    let mut vertex_offset = 0u32;
    let mut ranges = Vec::new();
    let mut faces = Vec::new();
    let mut forest = Vec::new();
    for Boundary { index: i, vertices, triangles: tri, order, nodes, fixed_positions } in meshes {
        let name = &names[i];
        let prefix = format!("collider_{i}");
        let column = |local: &str| format!("{prefix}_{local}");
        let fixed = fixed_positions.is_some();
        if joint {
            let first = u32::try_from(faces.len())?;
            let end = vertex_offset.checked_add(vertices).context("too many collider vertices")?;
            faces.extend(order.iter().map(|&id| tri[id as usize].map(|v| vertex_offset + v)));
            let root = u32::try_from(forest.len())?;
            let stop = root.checked_add(u32::try_from(nodes.len())?).context("too many collider nodes")?;
            forest.extend(nodes.iter().map(|&[offset, count, escape]| [first+offset, count, root+escape]));
            ranges.push([root, stop]);
            let pass = column("joint_pose");
            let pos = |field: &str| assembly.resource(&column(if fixed {"fixed_positions"} else {field}));
            let inputs = json!({"first":vertex_offset,"root":root,"owner":i,"incoming":{"buffer":pos("incoming")},
                "end":{"buffer":pos("end")},"motion":{"buffer":assembly.resource(&column("motion"))},
                "pose":{"buffer":assembly.resource("joint_pose")},"post":{"buffer":assembly.resource("joint_post")},
                "moving":{"buffer":assembly.resource("joint_moving")},"bounds":{"buffer":assembly.resource("joint_bounds")},
                "lower":{"buffer":assembly.resource(&column("lower"))},"upper":{"buffer":assembly.resource(&column("upper"))}});
            assembly.add("programs",&pass,json!({"schedule":"simulation","dispatch":vertices.max(stop-root),"source":
                include_str!("../programs/joint_pose.slang")}))?;
            assembly.add("materials",&pass,json!({"program":assembly.resource(&pass),"inputs":inputs}))?;
            vertex_offset=end;
        }
        if let Some(positions) = fixed_positions {
            let field = column("fixed_positions");
            assembly.add_json_buffer(&field, &json!({"type":"vec3","data":positions}))?;
            assembly.part.state.push(assembly.resource(&field));
        }
        let levels = if let super::super::Source::Names(scene) = assembly.source {
            let refit = assembly.resource(&column("refit"));
            let prefix = assembly.resource(&column("refit_level_"));
            let columns = assembly.resource(&column("columns"));
            let mut candidates = std::collections::BTreeMap::new();
            for key in ["init", "steps"] {
                let schedule = scene["simulation"][key].as_array().map(Vec::as_slice).unwrap_or_default();
                let refit_index = schedule.iter().position(|pass| *pass == refit);
                let block = refit_index.and_then(|at| {
                    let start = at + 1;
                    schedule[start..].iter().position(|pass| *pass == columns)
                        .map(|length| start..start + length)
                });
                // Only the uninterrupted generated run can identify a missing definition.
                let run_length = refit_index.map_or(0, |at| schedule[at+1..].iter().enumerate()
                    .take_while(|(depth, pass)| **pass == format!("{prefix}{depth}")).count());
                for (index, entry) in schedule.iter().enumerate() {
                    let Some(pass) = entry.as_str() else { continue };
                    let Some(suffix) = pass.strip_prefix(&prefix) else { continue };
                    let Ok(depth) = suffix.parse::<usize>() else { continue };
                    if suffix != depth.to_string() { continue; }
                    let in_run = refit_index.is_some_and(|at| index > at && index - at <= run_length);
                    let in_block = block.as_ref().is_some_and(|range| range.contains(&index));
                    if key == "steps" && !in_block { continue; }
                    let program_matches = scene["programs"].get(pass).map_or(in_run, |program|
                        program["schedule"] == "simulation" && program["source"] == REFIT_SOURCE);
                    let material_matches = scene["materials"].get(pass).map_or(in_run, |material|
                        material["program"] == pass && REFIT_BUFFERS.iter().all(|field|
                            material["inputs"][*field]["buffer"] == assembly.resource(&column(field))));
                    if program_matches && material_matches {
                        let recorded_block = candidates.entry(depth).or_insert(false);
                        *recorded_block |= in_block;
                    }
                }
            }
            let order = assembly.resource(&column("refit_order"));
            let capacity = scene["buffers"][order]["data"].as_array().map(Vec::len);
            let mut levels = Vec::new();
            let mut next_depth = 0;
            let mut next_offset = 0u64;
            for (depth, in_block) in candidates {
                let pass = format!("{prefix}{depth}");
                let offset = scene["materials"][&pass]["inputs"]["offset"].as_u64();
                let count = scene["programs"][&pass]["dispatch"].as_u64();
                let prefix = depth == levels.len();
                // The consecutive prefix can repair missing definitions and an empty
                // order buffer. Its surviving ranges must still be disjoint and nonempty.
                let (start, width) = if prefix {
                    (offset.unwrap_or(next_offset), count.unwrap_or(1))
                } else {
                    if !in_block { continue; }
                    let (Some(start), Some(width)) = (offset, count) else { continue };
                    (start, width)
                };
                // Each omitted level used at least one entry in refit_order.
                let Some(minimum) = next_offset.checked_add((depth - next_depth) as u64) else { continue };
                let Some(end) = start.checked_add(width) else { continue };
                if start < minimum || width == 0 { continue; }
                if !prefix && capacity.is_some_and(|size| end > size as u64) { continue; }
                levels.push((depth, Vec::new()));
                next_depth = depth + 1;
                next_offset = end;
            }
            levels
        } else {
            refit_levels(&nodes).with_context(|| format!("collider {name} hierarchy"))?
                .into_iter().enumerate().collect()
        };
        if !levels.is_empty() {
            let order: Vec<_> = levels.iter().flat_map(|(_, level)| level.iter().copied()).collect();
            let name = column("refit_order");
            assembly.add_json_buffer(&name, &json!({"type":"u32","data":order}))?;
            assembly.part.state.push(assembly.resource(&name));
        }
        for (local, desc) in [
            ("incoming_crossings",json!({"type":"u32","dims":tile_dims})),
            ("end_crossings",json!({"type":"u32","dims":tile_dims})),
            ("mask",json!({"type":"u32","dims":tile_dims})),
            ("start", json!({"type":"vec3","dims":[vertices,1,1]})),
            ("midpoint", json!({"type":"vec3","dims":[vertices,1,1]})),
            ("incoming", json!({"type":"vec3","dims":[vertices,1,1]})),
            ("motion", json!({"type":"u32","data":[0,0]})),
            ("end", json!({"type":"vec3","dims":[vertices,1,1]})),
            ("nodes", json!({"type":"uvec3","data":nodes})),
            ("order", json!({"type":"u32","data":order})),
            ("lower", json!({"type":"vec3","dims":[nodes.len(),1,1]})),
            ("upper", json!({"type":"vec3","dims":[nodes.len(),1,1]})),
            ("triangles", json!({"type":"uvec3","data":tri})),
        ] {
            if !crossing_layout && matches!(local, "incoming_crossings" | "end_crossings") { continue; }
            if fixed && matches!(local, "start" | "end" | "incoming" | "midpoint") { continue; }
            assembly.add_json_buffer(&column(local), &desc)?;
            assembly.part.state.push(assembly.resource(&column(local)));
        }
        for (local, source, dispatch, mut inputs, slots) in [
            (
                "clear_mask",
                "struct Inputs {}; void compute(ComputeContext tick, Inputs i){mask_store(tick.id.x,0u);incoming_crossings_store(tick.id.x,0u);end_crossings_store(tick.id.x,0u);}",
                tile_dims.into_iter().product(),
                json!({}),
                &["mask","incoming_crossings","end_crossings"][..],
            ),
            (
                "midpoint_vertices",
                "sim/sparse_collider_midpoint",
                vertices,
                json!({"collider":{"geometry":name},"incoming":{"buffer":assembly.resource(&column("midpoint"))}}),
                &[][..],
            ),
            (
                "incoming_vertices",
                "sim/sparse_collider_incoming",
                vertices,
                json!({"collider":{"geometry":name}}),
                &["incoming"][..],
            ),
            (
                "vertices",
                "sim/sparse_collider_vertices",
                vertices,
                json!({"collider":{"geometry":name},"any_jump":{"buffer":jumps}}),
                &["start","end","motion"],
            ),
            (
                "support",
                include_str!("../../sparse/collider_support.slang"),
                tri.len() as u32,
                json!({"origin":origin,"cell":cell,"substeps":{"buffer":assembly.resource("substeps")},"support":{"buffer":assembly.resource("support")}}),
                &["start","midpoint","incoming","end","motion","triangles","mask","incoming_crossings","end_crossings"],
            ),
            (
                "refit",
                include_str!("../../sparse/programs/collider_refit.slang"),
                nodes.len() as u32,
                json!({}),
                &["start","incoming","end","triangles","order","nodes","lower","upper"],
            ),
            (
                "columns",
                include_str!("../../sparse/programs/collider_columns.slang"),
                tile_dims[0]*tile_dims[1],
                json!({"support":{"buffer":assembly.resource("support")}}),
                &["mask","incoming_crossings","end_crossings"],
            ),
            (
                "cells",
                include_str!("../programs/collider_cells.slang"),
                1,
                json!({"origin":origin,"cell":cell,"solid":{"buffer":assembly.resource("solid")},
                       "wall_velocity":{"buffer":assembly.resource("wall_velocity")},"covered":{"buffer":assembly.resource("covered")}}),
                &["start","incoming","triangles","mask","order","nodes","lower","upper"],
            ),
        ] {
            if fixed && matches!(local, "vertices" | "incoming_vertices" | "midpoint_vertices") { continue; }
            let pass = column(local);
            for slot in slots {
                let field = if fixed && matches!(*slot, "start" | "end" | "incoming" | "midpoint") { "fixed_positions" } else { slot };
                inputs[slot] = json!({"buffer":assembly.resource(&column(field))});
            }
            let mut program = json!({"schedule":"simulation","dispatch":dispatch});
            if local == "columns" && fixed && cache_fixed {
                inputs["fixed_mask"] = json!({"buffer":assembly.resource("fixed_mask")});
                program["source"] = format!("#define SMOKE_FIXED\n{source}").into();
            } else if local == "cells" && open {
                inputs["covered_high"] = json!({"buffer":assembly.resource("covered_high")});
                inputs["wall_high"] = json!({"buffer":assembly.resource("wall_high")});
                program["source"] = format!("#define SMOKE_OPEN\n{source}").into();
            } else if matches!(local,"vertices"|"incoming_vertices"|"midpoint_vertices") {
                program["program"] = source.into();
            } else {
                program["source"] = source.into();
            }
            if local=="cells" && joint {
                program["source"]=format!("#define SMOKE_JOINT\n{}",program["source"].as_str().unwrap()).into();
                inputs["motion"]=json!({"buffer":assembly.resource(&column("motion"))});
            }
            if local=="cells" {
                if fixed {
                    program["source"]=format!("#define SMOKE_FIXED\n{}",program["source"].as_str().unwrap()).into();
                }
                if !fixed {
                    let post=column("reset_cells");
                    let mut point=inputs.clone();
                    for slot in ["start","incoming"] {point[slot]=json!({"buffer":assembly.resource(&column("end"))});}
                    point["any_jump"]=json!({"buffer":jumps});
                    let mut reset=program.clone();
                    reset["source"]=format!("#define SMOKE_RESET_POSE\n{}",program["source"].as_str().unwrap()).into();
                    assembly.add("programs",&post,reset)?;
                    assembly.add("materials",&post,json!({"program":assembly.resource(&post),"inputs":point}))?;
                    resets.push(post);
                }
            }
            assembly.add("programs", &pass, program)?;
            assembly.add(
                "materials",
                &pass,
                json!({"program":assembly.resource(&pass),"inputs":inputs}),
            )?;
            if local == "cells" {
                if fixed && omit_fixed_steps {
                    fixed_init_cells.push(pass);
                } else {
                    init_cells.push(pass.clone());
                    step_cells.push(pass);
                }
            } else {
                assembly.part.init.push(assembly.resource(&pass));
                if !fixed { assembly.part.steps.push(assembly.resource(&pass)); }
            }
            if local == "refit" {
                let mut offset = 0;
                for (depth, level) in &levels {
                    let name = column(&format!("refit_level_{depth}"));
                    let pass = assembly.resource(&name);
                    assembly.add("programs", &name, json!({"schedule":"simulation","dispatch":level.len(),
                        "source":REFIT_SOURCE}))?;
                    let mut inputs = json!({"offset":offset});
                    for field in REFIT_BUFFERS {
                        inputs[field] = json!({"buffer":assembly.resource(&column(field))});
                    }
                    assembly.add("materials", &name, json!({"program":pass,"inputs":inputs}))?;
                    assembly.part.init.push(pass.clone());
                    if !fixed { assembly.part.steps.push(pass); }
                    offset += level.len();
                }
            }
        }
        if joint {
            let pack = assembly.resource(&column("joint_pose"));
            assembly.part.init.push(pack.clone());
            if !fixed { assembly.part.steps.push(pack); }
        }
    }
    if cache_fixed {
        for (name, lanes, source, bindings) in [
            (
                "fixed_tile_count",
                fixed_blocks * 64,
                include_str!("../../sparse/count.slang"),
                &[("support", "fixed_mask"), ("page", "fixed_page"), ("blocks", "fixed_blocks")][..],
            ),
            (
                "fixed_tile_offsets",
                1,
                include_str!("../../sparse/offsets.slang"),
                &[("blocks", "fixed_blocks"), ("required", "fixed_required")][..],
            ),
            (
                "fixed_tile_scatter",
                tile_count,
                "struct Inputs {}; void compute(ComputeContext c, Inputs i){uint key=c.id.x;uint rank=fixed_page_load(key);if(rank==0xffffffffu) return;fixed_page_store(key,fixed_blocks_load(key/256u)+rank);}",
                &[("fixed_page", "fixed_page"), ("fixed_blocks", "fixed_blocks")][..],
            ),
        ] {
            assembly.add("programs", name, json!({"schedule":"simulation","dispatch":lanes,"source":source}))?;
            let inputs: serde_json::Map<String, Value> = bindings.iter()
                .map(|&(alias, buf)| (alias.to_owned(), json!({"buffer":assembly.resource(buf)})))
                .collect();
            let pass = assembly.resource(name);
            assembly.add("materials", name, json!({"program":pass,"inputs":inputs}))?;
            assembly.part.init.push(pass);
        }
    }
    if joint {
        for (field,desc) in [
            ("joint_faces",json!({"type":"uvec3","data":faces})),
            ("joint_nodes",json!({"type":"uvec3","data":forest})),
            ("joint_ranges",json!({"type":"uvec2","data":ranges})),
            ("joint_pose",json!({"type":"vec3","dims":[vertex_offset,1,1]})),
            ("joint_post",json!({"type":"vec3","dims":[vertex_offset,1,1]})),
            ("joint_bounds",json!({"type":"vec3","dims":[2*forest.len(),1,1]})),
            ("joint_moving",json!({"type":"u32","dims":[names.len(),1,1]})),
        ] {
            assembly.add_json_buffer(field,&desc)?;
            assembly.part.state.push(assembly.resource(field));
        }
        let mixed = cache_fixed && !all_fixed;
        if mixed {
            assembly.add_json_buffer("joint_dynamic",&json!({"type":"u32","data":dynamic_flags}))?;
            assembly.part.state.push(assembly.resource("joint_dynamic"));
        }
        let mut add_stationary = |pass: &str, pose: &str, moving_buf: Option<&str>, reset: bool, cached: bool| -> Result<()> {
            let mut source = String::new();
            let mut inputs = json!({"cell":cell,"origin":origin,"status":{"buffer":assembly.resource("outlet_status")}});
            for field in ["solid","covered"] { inputs[field]=json!({"buffer":assembly.resource(field)}); }
            for (slot,field) in [("ranges","joint_ranges"),("faces","joint_faces"),("pose",pose),("bounds","joint_bounds"),("tree","joint_nodes")] {
                inputs[slot]=json!({"buffer":assembly.resource(field)});
            }
            if cached {
                source.push_str("#define SMOKE_HAS_FIXED_CACHE\n");
                inputs["dynamic"]=json!({"buffer":assembly.resource("joint_dynamic")});
            }
            if reset {
                source.push_str("#define SMOKE_RESET_POSE\n#define moving_load(m) 0u\n");
                inputs["any_jump"]=json!({"buffer":jumps});
            } else if let Some(moving_buf) = moving_buf {
                inputs["moving"]=json!({"buffer":assembly.resource(moving_buf)});
            }
            if open {
                source.push_str("#define SMOKE_OPEN\n");
                for field in ["covered_high","wall_high"] {inputs[field]=json!({"buffer":assembly.resource(field)});}
            }
            source.push_str(include_str!("../programs/stationary_faces.slang"));
            assembly.add("programs",pass,json!({"schedule":"simulation","dispatch":1,"source":source}))?;
            assembly.add("materials",pass,json!({"program":assembly.resource(pass),"inputs":inputs}))?;
            Ok(())
        };
        if all_fixed && omit_fixed_steps {
            add_stationary("stationary_faces", "joint_pose", Some("joint_moving"), false, false)?;
            fixed_init_cells.insert(0, "stationary_faces".to_owned());
        } else if mixed {
            add_stationary("stationary_faces_fixed", "joint_pose", Some("joint_dynamic"), false, false)?;
            fixed_init_cells.insert(0, "stationary_faces_fixed".to_owned());
            add_stationary("stationary_faces", "joint_pose", Some("joint_moving"), false, true)?;
            init_cells.insert(0, "stationary_faces".to_owned());
            step_cells.insert(0, "stationary_faces".to_owned());
            add_stationary("stationary_reset_faces", "joint_post", None, true, true)?;
            resets.insert(0, "stationary_reset_faces".to_owned());
        } else {
            add_stationary("stationary_faces", "joint_pose", Some("joint_moving"), false, false)?;
            init_cells.insert(0, "stationary_faces".to_owned());
            step_cells.insert(0, "stationary_faces".to_owned());
            add_stationary("stationary_reset_faces", "joint_post", None, true, false)?;
            resets.insert(0, "stationary_reset_faces".to_owned());
        }
    }
    shape["solid"] = json!({"type":"u32"});
    shape["covered"] = json!({"type":"vec3"});
    if open { shape["covered_high"]=json!({"type":"vec3"}); }
    shape["wall_velocity"] = json!({"type":"vec3"});
    Ok(ColliderPlan {
        fixed_init_cells,
        init_cells,
        step_cells,
        reset_cells: resets,
        cache_fixed,
        omit_fixed_steps,
        has_resets,
    })
}
