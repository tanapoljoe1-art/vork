pub(super) mod collider_admission;
mod colliders;
mod plume;
use super::Assembly;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use vork_scene::libraries::{
    builders::schema_keys,
    sim::{SmokeDomain, SmokeLook, SmokeOptions, SmokeProgram, SmokeShaping, SmokeTurbulence},
};

const RECIPE: &str = include_str!("../compute.json");
pub const OPEN_FLOOR_STATUS: &str = "open_floor_status";

/// Warm the fixed entries needed when a scene mixes sphere and callback sources.
fn callback_setup_scenes() -> Result<Vec<String>> {
    let inlet = "import sim; public struct Inputs {}; public SmokeRate source(Cell c, Inputs i) { return {1., 1., 1.}; }";
    let scene = json!({"version":2,"nodes":[],"programs":{"inlet":{"source":inlet}}});
    let options = json!({
        "domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.5},
        "sources":[
            {"shape":"sphere","center":[0.5,0.5,0.5],"radius":0.25,"field":"density","operation":"add","value":1.0},
            {"program":"inlet"}
        ]
    });
    let result = super::build("smoke", scene, &options, "setup")?;
    Ok(vec![serde_json::to_string(&result["scene"])?])
}

pub(super) const LIBRARY: super::SimLibrary = super::SimLibrary {
    name: "smoke",
    library: "sim/smoke",
    help: include_str!("../HELP.txt"),
    help_has_all_marker: false,
    allow_unrecorded_kernels: true,
    replace_needs_document: false,
    look_override: Some(super::LookOverride {
        resource_suffix: "_medium",
        node_suffix: "_volume",
        material_kind: "medium material",
        authored_node_fields: &["materials"],
    }),
    setup_recipes: &[super::SetupRecipe {
        name: "smoke-callback",
        common: false,
        warm_pipelines: false,
        scenes: callback_setup_scenes,
    }],
    check_option_keys,
    validate_records: |_| Ok(()),
    fixed_nodes: |_| Vec::new(),
    post_build_validate: None,
    published_pose_groups: |_| std::collections::BTreeMap::new(),
    expand,
};

const RETIRED_OPTION_KEYS: &[(&str, &str)] = &[
    ("source", "sim/smoke.source"),
    ("radius", "sim/smoke.radius"),
    ("turbulence", "sim/smoke.turbulence"),
    ("buoyancy_scale", "sim/smoke.buoyancy_scale"),
    ("extinction", "sim/smoke.extinction"),
    ("emission", "sim/smoke.emission"),
    ("coolingRate", "sim/smoke.coolingRate"),
    ("burnRate", "sim/smoke.burnRate"),
];

pub(super) fn check_option_keys(options: &serde_json::Map<String, Value>) -> Result<()> {
    for &(old, key) in RETIRED_OPTION_KEYS {
        if options.contains_key(old) {
            bail!("{}", vork_scene::migration::message(key, &[]));
        }
    }
    super::check_schema_keys(options, "options", "smoke option", schema_keys::<SmokeOptions>())?;
    if let Some(domain) = options.get("domain") {
        let obj = domain.as_object().context("give options.domain as an object")?;
        if obj.contains_key("origin") {
            bail!("{}", vork_scene::migration::message("sim/smoke.domain.origin", &[]));
        }
        if obj.contains_key("resolution") {
            bail!("{}", vork_scene::migration::message("sim/smoke.domain.resolution", &[]));
        }
        super::check_schema_keys(obj, "options.domain", "smoke option", schema_keys::<SmokeDomain>())?;
    }
    if let Some(look) = options.get("look") {
        let obj = look.as_object().context("give options.look as an object")?;
        super::check_schema_keys(obj, "options.look", "look option", schema_keys::<SmokeLook>())?;
    }
    if let Some(shaping) = options.get("shaping") {
        let obj = shaping.as_object().context("give options.shaping as an object")?;
        super::check_schema_keys(obj, "options.shaping", "shaping option", schema_keys::<SmokeShaping>())?;
        if let Some(turb) = obj.get("turbulence") {
            let tobj = turb.as_object().context("give options.shaping.turbulence as an object")?;
            super::check_schema_keys(
                tobj,
                "options.shaping.turbulence",
                "turbulence option",
                schema_keys::<SmokeTurbulence>(),
            )?;
        }
    }
    for slot in ["modifier", "force"] {
        if let Some(callback) = options.get(slot) {
            let obj = callback.as_object().with_context(|| format!("give options.{slot} as an object"))?;
            super::check_schema_keys(obj, &format!("options.{slot}"), "smoke option", schema_keys::<SmokeProgram>())?;
        }
    }
    if let Some(sources) = options.get("sources") {
        let entries = sources.as_array().context("give options.sources as a list")?;
        for (index, entry) in entries.iter().enumerate() {
            let obj = entry.as_object().with_context(|| format!("give options.sources[{index}] as an object"))?;
            if obj.contains_key("program") {
                super::check_schema_keys(
                    obj,
                    &format!("options.sources[{index}]"),
                    "smoke option",
                    schema_keys::<SmokeProgram>(),
                )?;
            }
        }
    }
    Ok(())
}

// Projection has finished reading the force-stage velocity by the time the
// centered output is written. Stock forces update each MAC face using
// only its own incoming velocity and the neighbouring scalar quantities.
fn storage_column(name: &str, full_domain: bool) -> &str {
    if full_domain {
        return name;
    }
    match name {
        // Sources consume the advected density before divergence writes its RHS.
        "d1" => "rhs",
        "v2" => "velocity_centred",
        "edge1" => "edge2",
        "high1" => "high2",
        _ => name,
    }
}

pub(super) fn expand(assembly: &mut Assembly, options: &serde_json::Map<String, Value>) -> Result<()> {
    let scalar = |key: &str, default: f32| -> Result<f32> {
        let Some(value) = options.get(key) else {
            return Ok(default);
        };
        let n: f32 = serde_json::from_value(value.clone())
            .with_context(|| format!("give {key} a number"))?;
        ensure!(
            n.is_finite() && n >= 0.,
            "give {key} a finite nonnegative value"
        );
        Ok(n)
    };
    let vector = |value: &Value, key: &str| -> Result<[f32; 3]> {
        let v: [f32; 3] = serde_json::from_value(value.clone())
            .with_context(|| format!("give {key} three numbers"))?;
        ensure!(
            v.iter().all(|n| n.is_finite() && *n >= 0.),
            "give {key} three finite nonnegative numbers"
        );
        Ok(v)
    };
    let mut colliders: Vec<String> = options.get("collider")
        .map(|value| serde_json::from_value(value.clone()))
        .transpose().context("give collider a list of closed mesh node names")?
        .unwrap_or_default();
    // A node contributes one wall. Keep first-occurrence order for pass scheduling.
    let mut seen = std::collections::HashSet::new();
    colliders.retain(|name| seen.insert(name.clone()));

    let closed_faces = plume::faces(options.get("boundary"))?;
    let open = closed_faces != 63;
    let look = options
        .get("look")
        .map(|v| v.as_object().context("give look as an object"))
        .transpose()?;
    if let Some(look) = look {
        super::check_schema_keys(look, "options.look", "look option", schema_keys::<SmokeLook>())?;
    }
    let expansion = scalar("expansion", 0.)?;
    ensure!(
        open || expansion == 0.,
        "positive expansion requires boundary open to discharge the burned gas; use expansion 0 in a closed box"
    );
    let cooling_rate = scalar("cooling_rate", 1.6)?;
    let dissipation = scalar("dissipation", 0.)?;
    let viscosity = scalar("viscosity", 0.)?;
    let soot_yield = scalar("soot_yield", 0.35)?;
    let burn_rate = scalar("burn_rate", 4.)?;
    let buoyancy = scalar("buoyancy", 0.003)?;

    let callback = |value: &Value, slot: &str| -> Result<String> {
        let program = value
            .get("program")
            .and_then(Value::as_str)
            .with_context(|| format!("give {slot} a declared program name"))?;
        ensure!(
            assembly.source.has_program(program),
            "{slot}: unknown program {program}; supply a declared program name"
        );
        Ok(program.to_owned())
    };
    let modifier = options
        .get("modifier")
        .map(|v| callback(v, "modifier"))
        .transpose()?;
    let force = options
        .get("force")
        .map(|v| callback(v, "force"))
        .transpose()?;
    let sources = plume::ParsedSources::parse(options, |p| assembly.source.has_program(p))?;

    let has_source_callback = !sources.callbacks.is_empty();
    let staged = modifier.is_some() || has_source_callback;
    let has_fuel = sources.has_fuel || has_source_callback;
    let require_outlet = modifier.is_none() && expansion > 0. && !colliders.is_empty();
    let check_open_floor =
        (closed_faces & 4) == 0 && modifier.is_none() && burn_rate > 0. && has_fuel;

    let emission = look
        .and_then(|l| l.get("emission"))
        .map(|v| vector(v, "look.emission"))
        .transpose()?;
    let domain = plume::domain(&options.get("domain").cloned().unwrap_or_else(|| {
        json!({
            "center": [0.0, 0.5, 0.0],
            "size": [1.0, 1.0, 1.0],
            "voxel_size": 1.0 / 32.0
        })
    }))?;
    ensure!(
        domain.origin.iter().all(|x| x.is_finite()),
        "give domain a finite origin"
    );
    ensure!(
        domain.resolution.iter().all(|&n| n >= 2),
        "give domain at least two cells per axis"
    );
    let force_face_indices = force.is_some();
    let count = domain
        .resolution
        .iter()
        .try_fold(1u32, |a, &b| a.checked_mul(b))
        .context("reduce domain resolution to fit a u32 dispatch")?;
    ensure!(
        !force_face_indices || count.checked_mul(3).is_some(),
        "reduce domain resolution to fit custom force face indices"
    );
    let cell: [f32; 3] = std::array::from_fn(|i| domain.size[i] / domain.resolution[i] as f32);
    ensure!(
        cell.iter()
            .all(|&x| x.is_finite() && x > 0. && (x - cell[0]).abs() <= f32::EPSILON * x),
        "give domain positive finite cubic cells (size/resolution is [{:.6}, {:.6}, {:.6}] m; make all three equal)",
        cell[0], cell[1], cell[2]
    );
    let (_, clock) = assembly.simulation_dt(options)?;
    let dt = clock.as_f32();
    check_domain_arithmetic(&domain, cell[0])?;
    sources.check_step(
        &domain,
        cell[0],
        dt,
        buoyancy,
        cooling_rate,
        dissipation,
        viscosity,
        burn_rate,
        soot_yield,
        expansion,
        modifier.is_none(),
        force.is_none(),
    )?;

    let fine_res: Option<[u32; 3]> = if (sources.has_tracer || staged)
        && domain.resolution.iter().all(|&n| n >= 8)
    {
        match [
            domain.resolution[0].checked_mul(2),
            domain.resolution[1].checked_mul(2),
            domain.resolution[2].checked_mul(2),
        ] {
            [Some(fx), Some(fy), Some(fz)] => {
                let fine_tiles = fx
                    .div_ceil(8)
                    .checked_mul(fy.div_ceil(8))
                    .and_then(|n| n.checked_mul(fz.div_ceil(8)));
                let fine_cells = fx.checked_mul(fy).and_then(|n| n.checked_mul(fz));
                if fine_cells.is_some() && fine_tiles.is_some_and(|t| t > 0 && t <= 131_072) {
                    Some([fx, fy, fz])
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        None
    };

    let mut recipe: Value = serde_json::from_str(RECIPE)?;
    let detail_period = (5.5 * cell[0].sqrt()).clamp(0.75, 3.0);
    assembly.add_json_buffer("substeps", &json!({"type":"u32","data":[0,0,1]}))?;
    assembly.part.state.push(assembly.resource("substeps"));
    recipe["buffers"]["flame_prior"] = json!({"type":"f32"});
    recipe["buffers"]["v_hat"] = json!({"type":"vec3"});
    if fine_res.is_some() {
        for name in ["rest0", "rest1", "rest0_1", "rest1_1"] {
            recipe["buffers"][name] = json!({"type":"vec3"});
        }
        if staged {
            recipe["buffers"]["callback_delta"] = json!({"type":"vec3"});
        }
    }
    // Two-pass MC-MacCormack + dual-rest coordinate advection (for fine-band Wavelet Turbulence):
    // advect computes forward estimates into q_hat (aliased to v2) and v_hat, plus advected
    // rest displacements into rest0_1/rest1_1; advect_correct applies Selle et al. (2008)
    // revert-limited correction into d1/t1/fuel1/v1 and commits rest0/rest1.
    {
        let adv_inputs = recipe["materials"]["advect"]["inputs"].as_object_mut().unwrap();
        for key in ["d1", "t1", "fuel1", "v1"] {
            adv_inputs.remove(key);
        }
        adv_inputs.insert("q_hat".into(), json!({"buffer": "v2"}));
        adv_inputs.insert("v_hat".into(), json!({"buffer": "v_hat"}));
        if fine_res.is_some() {
            adv_inputs.insert("rest0".into(), json!({"buffer": "rest0"}));
            adv_inputs.insert("rest1".into(), json!({"buffer": "rest1"}));
            adv_inputs.insert("rest0_1".into(), json!({"buffer": "rest0_1"}));
            adv_inputs.insert("rest1_1".into(), json!({"buffer": "rest1_1"}));
            adv_inputs.insert("detail_period".into(), json!(detail_period));
        }
    }
    let dual_rest_define = if fine_res.is_some() { "#define SMOKE_DUAL_REST\n" } else { "" };
    recipe["programs"]["advect_correct"] = json!({
        "schedule": "simulation",
        "source": format!("{dual_rest_define}{}", include_str!("../programs/advect_correct.slang"))
    });
    let mut correct_inputs = json!({
        "d": {"buffer": "density"},
        "t": {"buffer": "temperature"},
        "fuel": {"buffer": "fuel"},
        "v": {"buffer": "velocity"},
        "q_hat": {"buffer": "v2"},
        "v_hat": {"buffer": "v_hat"},
        "d1": {"buffer": "d1"},
        "t1": {"buffer": "t1"},
        "fuel1": {"buffer": "fuel1"},
        "v1": {"buffer": "v1"}
    });
    if fine_res.is_some() {
        correct_inputs["rest0_1"] = json!({"buffer": "rest0_1"});
        correct_inputs["rest1_1"] = json!({"buffer": "rest1_1"});
        correct_inputs["rest0"] = json!({"buffer": "rest0"});
        correct_inputs["rest1"] = json!({"buffer": "rest1"});
    }
    recipe["materials"]["advect_correct"] = json!({
        "program": "advect_correct",
        "inputs": correct_inputs
    });
    for stage in ["init", "steps"] {
        let list = recipe["simulation"][stage].as_array_mut().unwrap();
        let pos = list.iter().position(|s| s == "advect").context("missing advect step")?;
        list.insert(pos + 1, json!("advect_correct"));
    }

    let full_domain = staged || force_face_indices;
    let pool = super::sparse::TilePool::new(domain.resolution, full_domain)?;
    let tile_lanes = pool.tile_count().min(128);
    let cell_lanes = tile_lanes * 512;

    assembly.add_json_buffer("spheres", &json!({"type":"vec3","data":sources.rows}))?;
    assembly.part.state.push(assembly.resource("spheres"));

    let surface_define = if sources.has_surface { "#define SMOKE_SURFACE_REGION\n" } else { "" };
    let fuel_define = if has_fuel { "#define SMOKE_FUEL_SOURCE\n" } else { "" };
    let combustion_src = include_str!("../programs/combustion.slang");

    if !staged {
        recipe["programs"]["sources"] = json!({
            "schedule": "simulation",
            "source": format!("{surface_define}{fuel_define}#define SMOKE_SPHERES\n{combustion_src}")
        });
    }
    assembly.add_json_buffer(
        "domain",
        &json!({"type":"vec3","data": [domain.origin, cell, [closed_faces as f32, 0.0, 0.0]]}),
    )?;
    // Every source reads the advected fields. Only the law publishes the next scalar generation.
    if staged {
        recipe["buffers"]["rates"] = json!({"type":"vec3"});
        recipe["simulation"]["state"]
            .as_array_mut()
            .unwrap()
            .push(json!("rates"));
        let mut stages = vec![json!("clear_rates")];
        assembly.add(
            "programs",
            "clear_rates",
            json!({"schedule":"simulation","dispatch":count,
            "source":include_str!("../programs/clear_rates.slang")}),
        )?;
        assembly.add(
            "materials",
            "clear_rates",
            json!({"program":assembly.resource("clear_rates"),
            "inputs":{"rates":{"buffer":assembly.resource("rates")}}}),
        )?;
        if modifier.is_some() && sources.has_tracer {
            let sphere_rates_src = format!(
                "{surface_define}#include \"sim/smoke/sphere.slang\"\n\
                 struct Inputs {{ float3 origin; float3 cell; uint sphere_count; }};\n\
                 void compute(ComputeContext ctx, Inputs i) {{\n\
                     uint id = ctx.id.x;\n\
                     uint3 p = sparse_cell_coord(keys_load(id >> 9), id & 511u, page_dims);\n\
                     float3 world = i.origin + (float3(p) + .5) * i.cell;\n\
                     float3 q = float3(d1_load(id), t1_load(id), fuel1_load(id));\n\
                     float3 after = float3(\n\
                         sphere_value(q.x, world, 0u, 0u, ctx.dt, i.sphere_count, i.cell.x),\n\
                         sphere_value(q.y, world, 1u, 0u, ctx.dt, i.sphere_count, i.cell.x),\n\
                         sphere_value(q.z, world, 3u, 0u, ctx.dt, i.sphere_count, i.cell.x));\n\
                     float3 delta = ctx.dt > 0. ? (after - q) / ctx.dt : float3(0.);\n\
                     rates_store(id, rates_load(id) + delta);\n\
                 }}\n"
            );
            recipe["programs"]["sphere_rates"] = json!({
                "schedule": "simulation",
                "source": sphere_rates_src
            });
            recipe["materials"]["sphere_rates"] = json!({
                "program": "sphere_rates",
                "inputs": {
                    "d1": {"buffer": "d1"},
                    "t1": {"buffer": "t1"},
                    "fuel1": {"buffer": "fuel1"},
                    "rates": {"buffer": "rates"},
                    "spheres": {"buffer": "spheres"},
                    "sphere_count": sources.count
                }
            });
            stages.push(json!("sphere_rates"));
        }
        for (index, program) in sources.callbacks.iter().enumerate() {
            let local = format!("source_{index}");
            add_callback(
                assembly,
                &local,
                "source",
                program.clone(),
                count,
                open,
                json!({}),
            )?;
            stages.push(json!(local));
        }
        if let Some(program) = &modifier {
            let mut extra = json!({});
            if fine_res.is_some() {
                extra["__vork_sim_callback_delta"] =
                    json!({"buffer": assembly.resource("callback_delta")});
                extra["__vork_sim_substeps"] = json!({"buffer": assembly.resource("substeps")});
            }
            add_callback(assembly, "modifier", "modifier", program.clone(), count, open, extra)?;
        } else {
            // The stock law publishes its measured burn. An authored modifier
            // owns its scalar law and leaves the zero-initialized flame alone.
            let fine_delta_define = if fine_res.is_some() {
                "#define SMOKE_FINE_CALLBACK_DELTA\n"
            } else {
                ""
            };
            recipe["programs"]["modifier"] = json!({
                "schedule": "simulation",
                "source": format!(
                    "{surface_define}{fuel_define}{fine_delta_define}#define SMOKE_SPHERES\n#define SMOKE_ACCUMULATED_RATES\n{combustion_src}"
                )
            });
            recipe["materials"]["modifier"] = recipe["materials"]["sources"].clone();
            recipe["materials"]["modifier"]["inputs"]["rates"] = json!({"buffer":"rates"});
            if fine_res.is_some() {
                recipe["materials"]["modifier"]["inputs"]["callback_delta"] =
                    json!({"buffer":"callback_delta"});
                recipe["materials"]["modifier"]["inputs"]["substeps"] =
                    json!({"buffer":"substeps"});
            }
        }
        stages.push(json!("modifier"));
        let steps = recipe["simulation"]["steps"].as_array_mut().unwrap();
        let index = steps.iter().position(|s| s == "sources").unwrap();
        steps.splice(index..=index, stages);
        recipe["programs"]
            .as_object_mut()
            .unwrap()
            .remove("sources");
    }

    if let Some(program) = &force {
        if sources.has_velocity {
            let vel_spheres_src = format!(
                "{surface_define}#include \"sim/smoke/sphere.slang\"\n\
                 struct Inputs {{ float3 origin; float3 cell; uint sphere_count; }};\n\
                 struct SmokeDomain {{\n\
                     int3 SMOKE_DIMS; float3 SMOKE_CELL; float3 SMOKE_ORIGIN;\n\
                     #include \"sim/smoke/grid.slang\"\n\
                     #ifdef SMOKE_SURFACE_REGION\n\
                     #include \"sim/smoke/surface_inflow.slang\"\n\
                     #endif\n\
                     void apply(ComputeContext ctx, Inputs i) {{\n\
                         uint id = ctx.id.x; int3 p = smoke_cell(id); float3 v = v1_load(id);\n\
                         for (int a = 0; a < 3; ++a) {{\n\
                             int3 e = int3(0); e[a] = 1; float3 q = float3(p); q[a] -= .5;\n\
                             #ifdef SMOKE_OPEN\n\
                             if (p[a] + 1 == SMOKE_DIMS[a]) {{\n\
                                 uint slot = smoke_high_slot(p, a);\n\
                                 if (!smoke_wall(p + e, a)) {{\n\
                                     #ifdef SMOKE_SURFACE_REGION\n\
                                     high1_store(slot, smoke_inlet_velocity(high1_load(slot), a, p + e, smoke_position(q + float3(e)), ctx.dt, i));\n\
                                     #else\n\
                                     high1_store(slot, sphere_value(high1_load(slot), smoke_position(q + float3(e)), 2u, uint(a), ctx.dt, i.sphere_count, i.cell.x));\n\
                                     #endif\n\
                                 }}\n\
                             }}\n\
                             #endif\n\
                             if (!smoke_wall(p, a)) {{\n\
                                 #ifdef SMOKE_SURFACE_REGION\n\
                                 v[a] = smoke_inlet_velocity(v[a], a, p, smoke_position(q), ctx.dt, i);\n\
                                 #else\n\
                                 v[a] = sphere_value(v[a], smoke_position(q), 2u, uint(a), ctx.dt, i.sphere_count, i.cell.x);\n\
                                 #endif\n\
                             }}\n\
                         }}\n\
                         v1_store(id, v);\n\
                     }}\n\
                 }};\n\
                 void compute(ComputeContext ctx, Inputs i) {{ SmokeDomain d = {{int3(SMOKE_RESOLUTION(v1_dims)), i.cell, i.origin}}; d.apply(ctx, i); }}\n"
            );
            recipe["programs"]["velocity_spheres"] = json!({
                "schedule": "simulation",
                "source": vel_spheres_src
            });
            let mut vel_inputs = json!({
                "v1": {"buffer": "v1"},
                "spheres": {"buffer": "spheres"},
                "sphere_count": sources.count
            });
            if open {
                vel_inputs["high1"] = json!({"buffer": "high1"});
            }
            recipe["materials"]["velocity_spheres"] = json!({
                "program": "velocity_spheres",
                "inputs": vel_inputs
            });
            let steps = recipe["simulation"]["steps"].as_array_mut().unwrap();
            let force_pos = steps.iter().position(|s| s == "forces").context("missing forces step")?;
            steps.insert(force_pos, json!("velocity_spheres"));
        }
        add_callback(assembly, "forces", "force", program.clone(), count, open, json!({}))?;
        recipe["programs"].as_object_mut().unwrap().remove("forces");
    } else {
        // Curl scratch aliases dead post-source columns (rhs, pressure, t1), leaving
        // fuel1 free for combustion. advect.slang overwrites all trial scratch outputs
        // even on rejected CFL trials so aliased columns remain retry-invariant.
        recipe["programs"]["plume_curl"] = json!({
            "schedule": "simulation",
            "source": include_str!("../programs/plume_curl.slang")
        });
        recipe["materials"]["plume_curl"] = json!({
            "program": "plume_curl",
            "inputs": {
                "d": {"buffer": "density"},
                "t": {"buffer": "temperature"},
                "v1": {"buffer": "v1"},
                "curl_x": {"buffer": "rhs"},
                "curl_y": {"buffer": "pressure"},
                "curl_z": {"buffer": "t1"}
            }
        });
        recipe["programs"]["forces"] = json!({
            "schedule": "simulation",
            "source": format!(
                "{surface_define}{fuel_define}#define SMOKE_SPHERES\n#define SMOKE_VORTICITY\n#define SMOKE_STOCK_SHAPING\n{}",
                include_str!("../programs/forces.slang")
            )
        });
        let force_inputs = recipe["materials"]["forces"]["inputs"].as_object_mut().unwrap();
        force_inputs.insert("curl_x".into(), json!({"buffer":"rhs"}));
        force_inputs.insert("curl_y".into(), json!({"buffer":"pressure"}));
        force_inputs.insert("curl_z".into(), json!({"buffer":"t1"}));
        let steps = recipe["simulation"]["steps"].as_array_mut().unwrap();
        let force_pos = steps.iter().position(|s| s == "forces").context("missing forces step")?;
        steps.insert(force_pos, json!("plume_curl"));
    }

    if check_open_floor {
        assembly.add_json_buffer(OPEN_FLOOR_STATUS, &json!({"type":"u32","data":[u32::MAX]}))?;
        recipe["programs"]["project"]["sim_receipt"] = json!("smoke_open_floor");
        let inputs = &mut recipe["materials"]["project"]["inputs"];
        for buffer in [OPEN_FLOOR_STATUS, "fuel", "flame"] {
            inputs[buffer] = json!({"buffer":buffer});
        }
        if staged {
            inputs["rates"] = json!({"buffer":"rates"});
        }
        if sources.has_fuel {
            inputs["spheres"] = json!({"buffer":"spheres"});
            inputs["sphere_count"] = sources.count.into();
        }
        if !colliders.is_empty() {
            inputs["wall_velocity"] = json!({"buffer":"wall_velocity"});
        }
    }
    if let Some(buffers) = assembly.part.added["buffers"].as_array() {
        for name in buffers.iter().filter_map(Value::as_str) {
            if let Some(local) = name
                .strip_prefix(&format!("{}_", assembly.part.name))
                .filter(|s| s.ends_with("_status"))
            {
                recipe["simulation"]["state"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!(local));
            }
        }
    }
    let scale = domain.size.map(|s| s * 0.5);
    if open {
        let [x, y, z] = domain.resolution.map(u64::from);
        let faces = u32::try_from(x*y + y*z + z*x).context("reduce exterior face count")?;
        ensure!(
            !force_face_indices || u64::from(count) * 3 + u64::from(faces) <= u64::from(u32::MAX),
            "reduce the open domain resolution to fit the exterior face indices"
        );
        for local in ["high", "high1", "high2"].into_iter().chain((!colliders.is_empty()).then_some("wall_high")) {
            if storage_column(local, full_domain) != local { continue; }
            assembly.add_json_buffer(local, &json!({"type":"f32","dims":[faces,1,1]}))?;
            recipe["simulation"]["state"].as_array_mut().unwrap().push(json!(local));
        }
        for (pass, buffers) in [
            ("advect", &["high","high1"][..]), ("advect_correct", &["high"][..]),
            ("forces", &["high1","high2"]),
            ("divergence", &["high2","flame"]), ("project", &["high","high2"]),
        ] {
            for buffer in buffers {
                recipe["materials"][pass]["inputs"][buffer] = json!({"buffer":buffer});
            }
        }
    }
    let centre_velocity = assembly.resource("centre_velocity");
    let velocity_centred = assembly.resource("velocity_centred");
    recipe["buffers"]["velocity_centred"] = json!({"type":"vec3"});
    let centre_source = include_str!("../programs/centre_velocity.slang");
    let define = if open { "#define SMOKE_OPEN\n" } else { "" };
    assembly.add("programs", "centre_velocity", json!({
        "schedule":"simulation","dispatch":count,"source":format!("{define}{centre_source}")
    }))?;
    let mut centre_inputs = json!({
        "velocity":{"buffer":assembly.resource("velocity")},
        "centred":{"buffer":velocity_centred}
    });
    if open {
        centre_inputs["high"] = json!({"buffer":assembly.resource("high")});
    }
    assembly.add("materials", "centre_velocity", json!({"program":centre_velocity,"inputs":centre_inputs}))?;
    recipe["simulation"]["state"].as_array_mut().unwrap().push(json!("velocity_centred"));
    for stage in ["init", "steps"] {
        recipe["simulation"][stage].as_array_mut().unwrap().push(json!("centre_velocity"));
    }
    assembly.add_json_buffer("shape",&json!({"type":"uvec3","data":[domain.resolution]}))?;
    assembly.add_json_buffer("old_page",&json!({"type":"u32","dims":pool.tile_dims()}))?;
    for name in ["old_page","shape"] { assembly.part.state.push(assembly.resource(name)); }
    let mut prep = vec![("prepare_support",include_str!("../programs/support.slang"),
        json!({"full_domain":u32::from(full_domain)}),vec!["support","page","old_page"])];
    if !full_domain {
        assembly.add_json_buffer("occupied", &json!({"type":"u32","dims":pool.tile_dims()}))?;
        assembly.part.state.push(assembly.resource("occupied"));
        let source = include_str!("../programs/mark_support.slang");
        let inputs = json!({
            "cell": cell,
            "origin": domain.origin,
            "sphere_count": sources.count,
            "vent": if require_outlet { 2 } else { u32::from(expansion > 0.) }
        });
        prep.push(("mark_inlet", source, inputs.clone(), vec!["support","old_page","occupied","shape","spheres"]));
        let mut slots = vec!["support","required","keys","occupied","d","t","fuel","v","shape","spheres"];
        if open { slots.extend(["high","edge","old_page"]); }
        prep.push(("mark_support", source, inputs, slots));
    }
    for (name,source,mut inputs,slots) in prep {
        for slot in slots {
            let column = match slot { "d"=>"density","t"=>"temperature","v"=>"velocity",other=>other };
            inputs[slot] = json!({"buffer":assembly.resource(column)});
        }
        let pass = assembly.resource(name);
        let source = if name.starts_with("mark_") {
            format!("{surface_define}{source}")
        } else { source.to_owned() };
        let source = source.as_str();
        let (source, lanes) = match name {
            "mark_inlet" => (format!("#define SMOKE_INLET_SCAN\n{source}"),pool.tile_count()),
            "mark_support" => {
                let boundary = if open { "#define SMOKE_OPEN\n#define SMOKE_AMBIENT_EDGE\n" } else { "" };
                let free_air = if open && colliders.is_empty() && expansion == 0. {
                    "#define SMOKE_FREE_AIR\n"
                } else { "" };
                let tracer = if open
                    && colliders.is_empty()
                    && force.is_none()
                    && sources.tracer_domain_safe()
                {
                    "#define SMOKE_TRACER_DOMAIN\n"
                } else {
                    ""
                };
                pool.reduce_committed_rows(&format!("{boundary}{free_air}{tracer}{source}"))
            }
            _ => (source.to_owned(),pool.tile_count()),
        };
        assembly.add("programs",name,json!({"schedule":"simulation","dispatch":lanes,"source":source}))?;
        assembly.add("materials",name,json!({"program":pass,"inputs":inputs}))?;
        assembly.part.init.push(pass.clone());
        if !full_domain { assembly.part.steps.push(pass); }
    }
    let grid = collider_admission::Grid {
        origin: domain.origin, cell, shape: domain.resolution, open, dt,
    };
    let admit_fire = || {
        if check_open_floor {
            use vork_scene::v2::experimental::{OPEN_FLOOR_STOCK_FIRE, admit_member};
            admit_member(OPEN_FLOOR_STOCK_FIRE, "sim/smoke options")?;
        }
        Ok(())
    };
    let collider_plan = colliders::install(
        assembly, &colliders, grid, pool.tile_dims(), full_domain, &mut recipe["buffers"], admit_fire,
    )?;
    if !colliders.is_empty() {
        let mut init_classify = vec![json!("clear_solids")];
        let mut step_classify = Vec::new();
        let high_clear=if open {"covered_high_store(c.id.x,float3(0.));"}else{""};
        let clear=format!("struct Inputs {{}}; void compute(ComputeContext c,Inputs i){{solid_store(c.id.x,0u);covered_store(c.id.x,float3(0.));wall_velocity_store(c.id.x,float3(0.));{high_clear}}}");
        assembly.add("programs","clear_solids",json!({"schedule":"simulation","dispatch":1,"source":clear}))?;
        assembly.add("materials","clear_solids",json!({"program":assembly.resource("clear_solids"),"inputs":{
            "solid":{"buffer":assembly.resource("solid")},"covered":{"buffer":assembly.resource("covered")},"wall_velocity":{"buffer":assembly.resource("wall_velocity")}}}))?;
        if open {
            let stage=assembly.resource("clear_solids");
            let column=assembly.resource("covered_high");
            assembly.part.tables.get_mut("materials").unwrap()[&stage]["inputs"]["covered_high"]=json!({"buffer":column});
        }
        if collider_plan.omit_fixed_steps {
            init_classify.extend(collider_plan.fixed_init_cells.iter().map(|name| json!(name)));
        }
        if collider_plan.cache_fixed {
            let high_cache = if open { "fixed_covered_high_store(dst,covered_high_load(id));" } else { "" };
            let cache_src = format!(
                "struct Inputs {{}}; void compute(ComputeContext c,Inputs i){{uint id=c.id.x;uint row=fixed_page_load(keys_load(id>>9));if(row==0xffffffffu) return;uint dst=row*512u+(id&511u);fixed_solid_store(dst,solid_load(id));fixed_covered_store(dst,covered_load(id));{high_cache}}}"
            );
            assembly.add("programs","cache_fixed_solids",json!({"schedule":"simulation","dispatch":1,"source":cache_src}))?;
            let mut cache_inputs = json!({
                "solid":{"buffer":assembly.resource("solid")},
                "covered":{"buffer":assembly.resource("covered")},
                "fixed_page":{"buffer":assembly.resource("fixed_page")},
                "fixed_solid":{"buffer":assembly.resource("fixed_solid")},
                "fixed_covered":{"buffer":assembly.resource("fixed_covered")}
            });
            if open {
                cache_inputs["covered_high"] = json!({"buffer":assembly.resource("covered_high")});
                cache_inputs["fixed_covered_high"] = json!({"buffer":assembly.resource("fixed_covered_high")});
            }
            assembly.add("materials","cache_fixed_solids",json!({"program":assembly.resource("cache_fixed_solids"),"inputs":cache_inputs}))?;
            init_classify.push(json!("cache_fixed_solids"));

            let high_restore = if open { "covered_high_store(id,fixed_covered_high_load(src));" } else { "" };
            let high_zero = if open { "covered_high_store(id,float3(0.));" } else { "" };
            let wall_high_zero = if open {
                "uint3 p=sparse_cell_coord(keys_load(id>>9),id&511u,page_dims); uint3 dims=shape_load(0); for(uint a=0;a<3;++a) if(p[a]+1u==dims[a]) wall_high_store(sparse_exterior_slot(p,dims,int(a)),0.);"
            } else { "" };
            let restore_src = format!(
                "struct Inputs {{}}; void compute(ComputeContext c,Inputs i){{uint id=c.id.x;uint row=fixed_page_load(keys_load(id>>9));if(row!=0xffffffffu){{uint src=row*512u+(id&511u);solid_store(id,fixed_solid_load(src));covered_store(id,fixed_covered_load(src));{high_restore}}}else{{solid_store(id,0u);covered_store(id,float3(0.));{high_zero}}}wall_velocity_store(id,float3(0.));{wall_high_zero}}}"
            );
            assembly.add("programs","restore_fixed_solids",json!({"schedule":"simulation","dispatch":1,"source":restore_src}))?;
            let mut restore_inputs = json!({
                "solid":{"buffer":assembly.resource("solid")},
                "covered":{"buffer":assembly.resource("covered")},
                "wall_velocity":{"buffer":assembly.resource("wall_velocity")},
                "fixed_page":{"buffer":assembly.resource("fixed_page")},
                "fixed_solid":{"buffer":assembly.resource("fixed_solid")},
                "fixed_covered":{"buffer":assembly.resource("fixed_covered")}
            });
            if open {
                restore_inputs["covered_high"] = json!({"buffer":assembly.resource("covered_high")});
                restore_inputs["fixed_covered_high"] = json!({"buffer":assembly.resource("fixed_covered_high")});
                restore_inputs["wall_high"] = json!({"buffer":assembly.resource("wall_high")});
            }
            assembly.add("materials","restore_fixed_solids",json!({"program":assembly.resource("restore_fixed_solids"),"inputs":restore_inputs}))?;
            step_classify.push(json!("restore_fixed_solids"));
        } else if !collider_plan.omit_fixed_steps {
            step_classify.push(json!("clear_solids"));
        }
        init_classify.extend(collider_plan.init_cells.iter().map(|name| json!(name)));
        step_classify.extend(collider_plan.step_cells.iter().map(|name| json!(name)));
        {
            recipe["buffers"]["region"] = json!({"type":"u32"});
            assembly.add_json_buffer("outlet_status",&json!({"type":"u32","data":[0]}))?;
            assembly.part.state.push(assembly.resource("outlet_status"));
            let static_in_place = collider_plan.omit_fixed_steps && !collider_plan.cache_fixed;
            for (stage,join) in [("seed_regions",0),("join_regions",1)] {
                assembly.add("programs",stage,json!({"schedule":"simulation","dispatch":1,
                    "source":format!("{define}{}",include_str!("../programs/regions.slang"))}))?;
                assembly.add("materials",stage,json!({"program":assembly.resource(stage),
                    "inputs":{"join":join,"solid":{"buffer":assembly.resource("solid")},"region":{"buffer":assembly.resource("region")}}}))?;
                init_classify.push(json!(stage));
                if !static_in_place {
                    step_classify.push(json!(stage));
                }
            }
        }
        recipe["simulation"]["init"].as_array_mut().unwrap().splice(0..0, init_classify);
        recipe["simulation"]["steps"].as_array_mut().unwrap().splice(0..0, step_classify);
        let steps=recipe["simulation"]["steps"].as_array_mut().unwrap();
        let div=steps.iter().position(|step|step=="divergence").unwrap();
        steps.insert(div,json!("solid_faces"));
        if collider_plan.has_resets {
            let jumps=assembly.resource("any_jump");
            let clear_reset = if collider_plan.cache_fixed {
                let high_restore = if open { "covered_high_store(id,fixed_covered_high_load(src));" } else { "" };
                let high_zero = if open { "covered_high_store(id,float3(0.));" } else { "" };
                format!(r#"struct Inputs {{}};
                    void compute(ComputeContext c,Inputs i) {{
                        if(any_jump_load(0)==0u) return;
                        uint id=c.id.x,region=region_load(id);
                        for(uint n=0;region!=0u && n<region_count;++n) {{
                            uint parent=region_load(region-1u);
                            if(parent==region) break;
                            region=parent;
                        }}
                        uint prior=solid_load(id);
                        uint saved=((prior&8u)<<5)|(region!=0u?512u:0u);
                        uint row=fixed_page_load(keys_load(id>>9));
                        if(row!=0xffffffffu) {{
                            uint src=row*512u+(id&511u);
                            solid_store(id,saved|fixed_solid_load(src));
                            covered_store(id,fixed_covered_load(src));
                            {high_restore}
                        }} else {{
                            solid_store(id,saved);
                            covered_store(id,float3(0.));
                            {high_zero}
                        }}
                        wall_velocity_store(id,float3(0.));
                    }}"#)
            } else {
                let base = r#"struct Inputs {};
                    void compute(ComputeContext c,Inputs i) {
                        if(any_jump_load(0)==0u) return;
                        uint id=c.id.x,region=region_load(id);
                        for(uint n=0;region!=0u && n<region_count;++n) {
                            uint parent=region_load(region-1u);
                            if(parent==region) break;
                            region=parent;
                        }
                        uint prior=solid_load(id);
                        solid_store(id,((prior&8u)<<5)|(region!=0u?512u:0u));
                        covered_store(id,float3(0.));wall_velocity_store(id,float3(0.));
                    }"#;
                if open {
                    base.replace("covered_store(id,float3(0.));","covered_high_store(id,float3(0.)); covered_store(id,float3(0.));")
                } else {
                    base.to_owned()
                }
            };
            for (local,src) in [("clear_reset",clear_reset),("finish_reset",include_str!("../programs/finish_reset.slang").to_owned())] {
                assembly.add("programs",local,json!({"schedule":"simulation","dispatch":1,"source":src}))?;
                let mut fields=json!({"any_jump":{"buffer":jumps}});
                let slots:&[&str]=if local=="clear_reset" {&["solid","region","covered","wall_velocity"]} else {&["solid","density","temperature","fuel","flame","outlet_status"]};
                for slot in slots {fields[slot]=json!({"buffer":assembly.resource(slot)});}
                if local=="clear_reset" {
                    if open { fields["covered_high"]=json!({"buffer":assembly.resource("covered_high")}); }
                    if collider_plan.cache_fixed {
                        for slot in ["fixed_page","fixed_solid","fixed_covered"] {
                            fields[slot]=json!({"buffer":assembly.resource(slot)});
                        }
                        if open { fields["fixed_covered_high"]=json!({"buffer":assembly.resource("fixed_covered_high")}); }
                    }
                }
                assembly.add("materials",local,json!({"program":assembly.resource(local),"inputs":fields}))?;
            }
            steps.push(json!("clear_reset"));
            steps.extend(collider_plan.reset_cells.iter().map(|pass|json!(pass)));
            steps.push(json!("finish_reset"));
        }
        let outlet_define = if require_outlet { "#define SMOKE_REQUIRE_OUTLET\n" } else { "" };
        assembly.add("programs","solid_faces",json!({"schedule":"simulation","dispatch":1,
            "source":format!("{define}{outlet_define}{}",include_str!("../programs/solid_faces.slang"))}))?;
        let mut inputs=serde_json::Map::new();
        for slot in ["solid","covered","wall_velocity","v2","flame","density","temperature","fuel"].into_iter()
            .chain(open.then_some(["covered_high","wall_high","high2"]).into_iter().flatten()) {
            inputs.insert(slot.into(),json!({"buffer":assembly.resource(storage_column(slot, full_domain))}));
        }
        if require_outlet {
            inputs.insert("status".into(),json!({"buffer":assembly.resource("outlet_status")}));
            inputs.insert("region".into(),json!({"buffer":assembly.resource("region")}));
        }
        assembly.add("materials","solid_faces",json!({"program":assembly.resource("solid_faces"),"inputs":inputs}))?;
    }
    let declarations = recipe["buffers"].take();
    let declarations = declarations.as_object().unwrap();
    let mut fields: Vec<_> = declarations.iter()
        .filter(|(name,_)| storage_column(name, full_domain) == name.as_str())
        .map(|(name,field)| (name.as_str(),field["type"].as_str().unwrap(),512)).collect();
    if open && !full_domain {
        fields.extend(["edge","edge2"].map(|name|(name,"f32",192)));
    }
    pool.install(assembly,&fields)?;
    recipe["simulation"]["state"].as_array_mut().unwrap().retain(|name|
        !name.as_str().is_some_and(|name| declarations.contains_key(name)));
    // In open air every interior face contributes the same diagonal weight,
    // including a face beside a missing tile. With a zero pressure seed the
    // first red update therefore needs only this cell's divergence.
    let uniform_open_air = open && !full_domain && colliders.is_empty();
    let tiled_pressure = uniform_open_air && domain.resolution.iter().all(|n| n % 8 == 0);
    let use_multigrid = tiled_pressure && pool.tile_count() > 8;
    let fine_relaxation = uniform_open_air.then_some(1.5_f32);
    let first_red_relaxation = (uniform_open_air && !use_multigrid).then_some(1.5_f32);
    if use_multigrid {
        for name in ["coarse_rhs", "coarse_p"] {
            assembly.add_json_buffer(name, &json!({"type":"f32","dims":pool.tile_dims()}))?;
            assembly.part.state.push(assembly.resource(name));
        }
        recipe["programs"]["pressure_restrict"] = json!({"schedule":"simulation",
            "source":include_str!("../programs/pressure_restrict.slang")});
        recipe["materials"]["pressure_restrict"] = json!({"program":"pressure_restrict","inputs":{
            "fine_rhs":{"buffer":"rhs"},"coarse_rhs":{"buffer":"coarse_rhs"},"coarse_p":{"buffer":"coarse_p"}
        }});
        for (local, colour) in [("pressure_coarse", 0), ("pressure_coarse_black", 1)] {
            recipe["programs"][local] = json!({"schedule":"simulation",
                "source":include_str!("../programs/pressure_coarse.slang")});
            recipe["materials"][local] = json!({"program":local,"inputs":{
                "colour":colour,"relaxation":1.5,
                "coarse_rhs":{"buffer":"coarse_rhs"},"coarse_p":{"buffer":"coarse_p"}
            }});
        }
        recipe["programs"]["pressure_prolong"] = json!({"schedule":"simulation",
            "source":include_str!("../programs/pressure_prolong.slang")});
        recipe["materials"]["pressure_prolong"] = json!({"program":"pressure_prolong","inputs":{
            "coarse_p":{"buffer":"coarse_p"},"pressure":{"buffer":"pressure"}
        }});
        let steps = recipe["simulation"]["steps"].as_array_mut().unwrap();
        let div = steps.iter().position(|s| s == "divergence").context("missing divergence step")?;
        let proj = steps.iter().position(|s| s == "project").context("missing project step")?;
        let mut mg_steps = vec![json!("pressure_restrict")];
        for _ in 0..24 {
            mg_steps.push(json!("pressure_coarse"));
            mg_steps.push(json!("pressure_coarse_black"));
        }
        mg_steps.push(json!("pressure_prolong"));
        for _ in 0..8 {
            mg_steps.push(json!("pressure"));
            mg_steps.push(json!("pressure_black"));
        }
        steps.splice((div + 1)..proj, mg_steps);
    } else if first_red_relaxation.is_some() {
        let steps = recipe["simulation"]["steps"].as_array_mut().unwrap();
        let first = steps.windows(2).position(|pair| pair[0] == "divergence" && pair[1] == "pressure")
            .context("missing first red pressure update after divergence")?;
        steps.remove(first + 1);
    }
    assembly.append_schedule(options, &recipe["simulation"])?;
    let control = assembly.resource("substeps");
    let block = assembly.part.repeats.last_mut().context("missing tile growth block")?;
    block["start"] = 0.into();
    block["end"] = assembly.part.steps.len().into();
    block["substeps"] = control.into();

    let mut materials = recipe["materials"].take();
    for (local, program) in recipe["programs"].as_object_mut().unwrap() {
        if open && let Some(name) = program["program"].as_str() {
            let source = vork_scene::libraries::compute_program(name).context("missing smoke pass")?;
            program.as_object_mut().unwrap().remove("program");
            program["source"] = format!("{define}{source}").into();
        } else if open && let Some(source) = program["source"].as_str() {
            program["source"] = format!("{define}{source}").into();
        }
        program["dispatch"] = count.into();
        let mut inputs = materials[local]["inputs"].take();
        for input in inputs.as_object_mut().unwrap().values_mut() {
            if let Some(name) = input.get("buffer").and_then(Value::as_str) {
                input["buffer"] = assembly.resource(storage_column(name, full_domain)).into();
            }
        }
        let mg_pass = matches!(local.as_str(), "pressure_restrict" | "pressure_coarse" | "pressure_coarse_black" | "pressure_prolong");
        if !mg_pass {
            if local != "plume_curl" {
                inputs["origin"] = json!(domain.origin);
            }
            inputs["cell"] = json!(cell);
        } else if matches!(local.as_str(), "pressure_coarse" | "pressure_coarse_black") {
            inputs["cell"] = json!(cell);
        }
        match local.as_str() {
            "sources" | "modifier" => {
                inputs["cooling_rate"] = cooling_rate.into();
                inputs["dissipation"] = dissipation.into();
                inputs["sharpening"] = sources.sharpening.into();
                inputs["spheres"] = json!({"buffer": assembly.resource("spheres")});
                inputs["sphere_count"] = sources.count.into();
                if has_fuel {
                    inputs["burn_rate"] = burn_rate.into();
                    inputs["soot_yield"] = soot_yield.into();
                    inputs["expansion"] = expansion.into();
                }
            }
            "forces" => {
                inputs["buoyancy"] = buoyancy.into();
                inputs["spheres"] = json!({"buffer": assembly.resource("spheres")});
                inputs["sphere_count"] = sources.count.into();
                inputs["swirl_size"] = sources.swirl.into();
                inputs["amplitude"] = sources.amplitude.into();
                inputs["threshold"] = sources.threshold.into();
                inputs["temperature_gate"] = u32::from(sources.temperature).into();
                inputs["disturbance"] = sources.disturbance.into();
                inputs["shredding"] = sources.shredding.into();
                inputs["vorticity"] = sources.vorticity.into();
                inputs["viscosity"] = viscosity.into();
            }
            "divergence" => inputs["expansion"] = expansion.into(),
            "pressure_black" => inputs["colour"] = 1.into(),
            _ => (),
        }
        if matches!(local.as_str(), "pressure" | "pressure_black")
            && let Some(relaxation) = fine_relaxation
        {
            inputs["relaxation"] = relaxation.into();
        }
        assembly.add("programs", local, program.take())?;
        assembly.add(
            "materials",
            local,
            json!({"program":assembly.resource(local),"inputs":inputs}),
        )?;
    }
    // All cell passes iterate compact rows. Advection reads the old directory
    // and writes the newly sorted rows; subsequent passes use the new directory.
    for name in ["init", "steps"].into_iter()
        .flat_map(|stage| recipe["simulation"][stage].as_array().unwrap().iter())
        .filter_map(Value::as_str).collect::<std::collections::BTreeSet<_>>()
    {
        let pass = assembly.resource(name);
        if matches!(name, "pressure_restrict" | "pressure_coarse" | "pressure_coarse_black" | "pressure_prolong") {
            let required_res = assembly.resource("required");
            let keys_res = assembly.resource("keys");
            let page_res = assembly.resource("page");
            let inputs = &mut assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"];
            inputs["required"] = json!({"buffer": required_res});
            inputs["keys"] = json!({"buffer": keys_res});
            if name != "pressure_restrict" {
                inputs["page"] = json!({"buffer": page_res});
            }
            let program = &mut assembly.part.tables.get_mut("programs").unwrap()[&pass];
            let source = program["source"].as_str().context("missing multigrid pass source")?.to_owned();
            let (dispatch, header) = match name {
                "pressure_restrict" => {
                    let groups = pool.tile_count().min(256);
                    (groups * 64, format!("#define MG_RESTRICT_GROUPS {groups}u\n"))
                }
                "pressure_coarse" | "pressure_coarse_black" => {
                    let lanes = pool.tile_count().min(16384);
                    (lanes, format!("#define MG_COARSE_LANES {lanes}u\n#define CLOSED_FACES {closed_faces}u\n"))
                }
                _ => {
                    let tiles = pool.tile_count().min(128);
                    (tiles * 512, format!("#define MG_PROLONG_TILES {tiles}u\n#define CLOSED_FACES {closed_faces}u\n#define SMOKE_PACKED_PRESSURE\n"))
                }
            };
            program["dispatch"] = dispatch.into();
            program["source"] = format!("{header}{source}").into();
            continue;
        }
        let callback = assembly.part.tables["programs"][&pass].get("sim_callback").is_some();
        let prefix = if callback {"__vork_sim_"} else {""};
        let members = ["required","keys","page","shape"];
        for member in members {
            let target = if !full_domain && name=="advect" && member=="page" {"old_page"} else {member};
            let binding = json!({"buffer":assembly.resource(target)});
            assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"][format!("{prefix}{member}")] = binding;
        }
        if name == "advect_correct" {
            let old_target = if !full_domain { "old_page" } else { "page" };
            assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"]["old_page"] =
                json!({"buffer": assembly.resource(old_target)});
            assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"]["substeps"] =
                json!({"buffer": assembly.resource("substeps")});
        }
        if matches!(name,"advect"|"centre_velocity") {
            let inputs=&mut assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"];
            for slot in ["flame","flame_prior","substeps"] {
                let target=format!("{}_{}",assembly.part.name,slot);
                inputs[slot]=json!({"buffer":target});
            }
            if name=="centre_velocity" {
                inputs["cell"]=json!(cell);
                let dt: vork_time::Clock=serde_json::from_value(assembly.part.dt.clone())?;
                inputs["outer_dt"]=json!(dt.as_f32());
            }
        }
        if open && !full_domain {
            let slots: &[&str] = match name {
                "advect" => &["edge","edge1","edge_page"],
                "advect_correct" => &["edge"],
                "forces" => &["edge1","edge2"],
                "divergence" => &["edge2"],
                "project" => &["edge","edge2"],
                "centre_velocity" => &["edge"],
                _ => &[],
            };
            for &slot in slots {
                let binding=json!({"buffer":assembly.resource(if slot=="edge_page" {"page"} else {storage_column(slot,full_domain)})});
                assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"][slot]=binding;
            }
        }
        let pressure = matches!(name,"pressure"|"pressure_black");
        if pressure {
            let binding = json!({"buffer":assembly.resource("neighbours")});
            assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"]["neighbours"] = binding;
        }
        let uses_solids = !colliders.is_empty()
            && (matches!(name,"advect"|"advect_correct"|"plume_curl"|"pressure"|"pressure_black"|"project")
                || (name == "forces" && force.is_none()));
        if uses_solids {
            if name == "plume_curl" {
                for slot in ["covered", "wall_velocity"] {
                    let binding = json!({"buffer": assembly.resource(slot)});
                    assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"][slot] = binding;
                }
            } else {
                for (alias,target) in [("solid","solid"),("solid_page","page")] {
                    let input=json!({"buffer":assembly.resource(target)});
                    assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"][alias]=input;
                }
                if name == "forces" {
                    for slot in ["covered", "wall_velocity"] {
                        let binding = json!({"buffer": assembly.resource(slot)});
                        assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"][slot] = binding;
                    }
                }
            }
        }
        let cut_faces=uses_solids && matches!(name,"pressure"|"pressure_black"|"project");
        if cut_faces {
            for slot in ["covered"].into_iter().chain(open.then_some("covered_high")) {
                let binding=json!({"buffer":assembly.resource(slot)});
                assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"][slot]=binding;
            }
        }
        let program = &mut assembly.part.tables.get_mut("programs").unwrap()[&pass];
        if pressure && !callback && tiled_pressure {
            let groups = pool.tile_count().min(512);
            let source = include_str!("../pressure_tile.slang");
            program["dispatch"] = (groups * 64).into();
            program.as_object_mut().unwrap().remove("program");
            program["source"] = format!("#define PRESSURE_GROUPS {groups}u\n#define CLOSED_FACES {closed_faces}u\n{source}").into();
            continue;
        }
        program["dispatch"] = (if pressure {cell_lanes/2} else {cell_lanes}).into();
        if !callback {
            let source = if let Some(bundled) = program["program"].as_str() {
                vork_scene::libraries::compute_program(bundled).context("missing smoke cell pass")?
            } else { program["source"].as_str().context("missing smoke cell source")? };
            let wrapped = sparse_source(source,tile_lanes);
            let wrapped = if open && closed_faces!=0 {
                format!("#define SMOKE_CLOSED_FACES {closed_faces}u\n{wrapped}")
            } else {wrapped};
            let wrapped = if name == "advect" {
                format!("#define SMOKE_MACCORMACK\n{dual_rest_define}{wrapped}")
            } else { wrapped };
            let wrapped = if matches!(name,"advect"|"advect_correct"|"centre_velocity") {
                let cfl = if !full_domain && colliders.is_empty() { "#define SMOKE_CFL 2.\n" } else { "" };
                format!("{cfl}#define SMOKE_SUBSTEPS\n{wrapped}")
            } else {wrapped};
            let wrapped = if open && !full_domain {format!("#define SMOKE_AMBIENT_EDGE\n{wrapped}")} else {wrapped};
            let wrapped = if name == "divergence" && let Some(relaxation) = first_red_relaxation {
                format!("#define SMOKE_FIRST_RED {relaxation}\n{wrapped}")
            } else { wrapped };
            let wrapped = if pressure { format!("#define SPARSE_CELL_COLOUR inputs.colour\n#define SMOKE_SPARSE_PRESSURE\n{wrapped}") } else { wrapped };
            let wrapped = if domain.resolution.iter().all(|n| n % 8 == 0) {
                format!("#define SPARSE_COMPLETE_TILES\n{wrapped}")
            } else { wrapped };
            let wrapped = if tiled_pressure && matches!(name, "divergence" | "project") {
                format!("#define SMOKE_PACKED_PRESSURE\n{wrapped}")
            } else { wrapped };
            let wrapped = if cut_faces { format!("#define SMOKE_CUT_FACES\n{wrapped}") } else {wrapped};
            let wrapped = if uses_solids { format!("#define SMOKE_COLLIDERS\n{wrapped}") } else {wrapped};
            let wrapped = if check_open_floor && name == "project" {
                let rates = if staged { "#define SMOKE_ACCUMULATED_RATES\n" } else { "" };
                let spheres = if sources.has_fuel {
                    format!("{surface_define}#define SMOKE_SPHERES\n")
                } else { String::new() };
                format!("#define SMOKE_WARN_OPEN_FLOOR\n{rates}{spheres}{wrapped}")
            } else { wrapped };
            program.as_object_mut().unwrap().remove("program");
            program["source"] = wrapped.into();
        }
    }
    // Sparse 2x fine Wavelet-Turbulence band (Kim et al. 2008): runs once per outer
    // tick after the coarse pressure-projected block finishes, allocating 8^3 fine
    // tiles strictly around material/inlets (never the clear-air pressure halo) with
    // its own independent growth arena and zero fine pressure solve.
    if let Some(fine_dims) = fine_res {
        let fine_tile_dims = fine_dims.map(|n| n.div_ceil(8));
        let fine_tiles = fine_tile_dims[0] * fine_tile_dims[1] * fine_tile_dims[2];
        let fine_blocks = fine_tiles.div_ceil(256);
        let fine_tile_lanes = fine_tiles.min(128);
        let fine_cell_lanes = fine_tile_lanes * 512;

        assembly.add_json_buffer("fine_shape", &json!({"type": "uvec3", "data": [fine_dims]}))?;
        assembly.part.state.push(assembly.resource("fine_shape"));
        for (name, dims) in [
            ("fine_support", fine_tile_dims),
            ("fine_page", fine_tile_dims),
            ("fine_old_page", fine_tile_dims),
            ("fine_occupied", fine_tile_dims),
            ("fine_blocks", [fine_blocks, 1, 1]),
            ("fine_block_offsets", [fine_blocks, 1, 1]),
            ("fine_required", [1, 1, 1]),
        ] {
            assembly.add_json_buffer(name, &json!({"type": "u32", "dims": dims}))?;
            assembly.part.state.push(assembly.resource(name));
        }
        let mut fine_grown = Vec::new();
        for (name, kind, width) in [
            ("fine_keys", "u32", 1u32),
            ("fine_density", "f32", 512),
            ("fine_temperature", "f32", 512),
            ("fine_fuel", "f32", 512),
            ("fine_flame", "f32", 512),
            ("fine_d1", "f32", 512),
            ("fine_t1", "f32", 512),
            ("fine_fuel1", "f32", 512),
            ("fine_q_hat", "vec3", 512),
            ("fine_velocity", "vec3", 512),
        ] {
            assembly.add_json_buffer(name, &json!({"type": kind, "dims": [width, 1, 1]}))?;
            let key = assembly.resource(name);
            assembly.part.state.push(key.clone());
            fine_grown.push(key);
        }

        let fine_start = assembly.part.steps.len();

        // 1. Coarse sub-grid wavelet energy (writes into dead coarse rhs scratch).
        let mut wt_e_src = sparse_source(include_str!("../programs/wavelet_energy.slang"), tile_lanes);
        if domain.resolution.iter().all(|n| n % 8 == 0) {
            wt_e_src = format!("#define SPARSE_COMPLETE_TILES\n{wt_e_src}");
        }
        if has_fuel {
            wt_e_src = format!("#define SMOKE_FUEL_SOURCE\n{wt_e_src}");
        }
        if !colliders.is_empty() {
            wt_e_src = format!("#define SMOKE_COLLIDERS\n{wt_e_src}");
        }
        let mut wt_e_inputs = json!({
            "cell": cell,
            "buoyancy": buoyancy,
            "viscosity": viscosity,
            "disturbance": sources.disturbance,
            "shredding": sources.shredding,
            "required": {"buffer": assembly.resource("required")},
            "keys": {"buffer": assembly.resource("keys")},
            "page": {"buffer": assembly.resource("page")},
            "shape": {"buffer": assembly.resource("shape")},
            "d": {"buffer": assembly.resource("density")},
            "t": {"buffer": assembly.resource("temperature")},
            "u": {"buffer": velocity_centred},
            "wavelet_e": {"buffer": assembly.resource("rhs")}
        });
        if !colliders.is_empty() {
            wt_e_inputs["wall_velocity"] = json!({"buffer": assembly.resource("wall_velocity")});
        }
        assembly.add("programs", "wavelet_energy", json!({"schedule": "simulation", "dispatch": cell_lanes, "source": wt_e_src}))?;
        assembly.add("materials", "wavelet_energy", json!({"program": assembly.resource("wavelet_energy"), "inputs": wt_e_inputs}))?;
        assembly.part.steps.push(assembly.resource("wavelet_energy"));

        // 2. Fine sparse tile support, prefix sum, reservation, and scatter.
        assembly.add("programs", "fine_prepare_support", json!({
            "schedule": "simulation", "dispatch": fine_tiles,
            "source": include_str!("../programs/support.slang")
        }))?;
        assembly.add("materials", "fine_prepare_support", json!({
            "program": assembly.resource("fine_prepare_support"),
            "inputs": {
                "full_domain": 0,
                "support": {"buffer": assembly.resource("fine_support")},
                "page": {"buffer": assembly.resource("fine_page")},
                "old_page": {"buffer": assembly.resource("fine_old_page")}
            }
        }))?;
        let fine_mark_src = if staged {
            format!("#define SMOKE_FINE_CALLBACK_DELTA\n{}", include_str!("../programs/fine_mark_support.slang"))
        } else {
            include_str!("../programs/fine_mark_support.slang").to_owned()
        };
        assembly.add("programs", "fine_mark_support", json!({
            "schedule": "simulation", "dispatch": fine_tiles,
            "source": fine_mark_src
        }))?;
        let mut fine_mark_inputs = json!({
            "cell": cell,
            "origin": domain.origin,
            "sphere_count": sources.count,
            "spheres": {"buffer": assembly.resource("spheres")},
            "support": {"buffer": assembly.resource("fine_support")},
            "fine_shape": {"buffer": assembly.resource("fine_shape")},
            "fine_occupied": {"buffer": assembly.resource("fine_occupied")},
            "coarse_page": {"buffer": assembly.resource("page")},
            "coarse_shape": {"buffer": assembly.resource("shape")},
            "coarse_d": {"buffer": assembly.resource("density")},
            "coarse_t": {"buffer": assembly.resource("temperature")},
            "coarse_fuel": {"buffer": assembly.resource("fuel")},
            "coarse_flame": {"buffer": assembly.resource("flame")},
            "coarse_u": {"buffer": velocity_centred},
            "coarse_e": {"buffer": assembly.resource("rhs")}
        });
        if staged {
            fine_mark_inputs["coarse_callback_delta"] =
                json!({"buffer": assembly.resource("callback_delta")});
        }
        assembly.add("materials", "fine_mark_support", json!({
            "program": assembly.resource("fine_mark_support"),
            "inputs": fine_mark_inputs
        }))?;
        assembly.add("programs", "fine_tile_count", json!({
            "schedule": "simulation", "dispatch": fine_blocks * 64,
            "source": include_str!("../../sparse/count.slang")
        }))?;
        assembly.add("materials", "fine_tile_count", json!({
            "program": assembly.resource("fine_tile_count"),
            "inputs": {
                "support": {"buffer": assembly.resource("fine_support")},
                "page": {"buffer": assembly.resource("fine_page")},
                "blocks": {"buffer": assembly.resource("fine_blocks")}
            }
        }))?;
        assembly.add("programs", "fine_tile_offsets", json!({
            "schedule": "simulation", "dispatch": 64,
            "program": "sim/sparse_reserve_rows"
        }))?;
        assembly.add("materials", "fine_tile_offsets", json!({
            "program": assembly.resource("fine_tile_offsets"),
            "inputs": {
                "counts": {"buffer": assembly.resource("fine_blocks")},
                "offsets": {"buffer": assembly.resource("fine_block_offsets")},
                "required": {"buffer": assembly.resource("fine_required")}
            }
        }))?;
        assembly.add("programs", "fine_tile_scatter", json!({
            "schedule": "simulation", "dispatch": fine_tiles,
            "source": include_str!("../../sparse/scatter.slang")
        }))?;
        assembly.add("materials", "fine_tile_scatter", json!({
            "program": assembly.resource("fine_tile_scatter"),
            "inputs": {
                "page": {"buffer": assembly.resource("fine_page")},
                "blocks": {"buffer": assembly.resource("fine_block_offsets")},
                "keys": {"buffer": assembly.resource("fine_keys")}
            }
        }))?;
        for local in [
            "fine_prepare_support",
            "fine_mark_support",
            "fine_tile_count",
            "fine_tile_offsets",
            "fine_tile_scatter",
        ] {
            let pass = assembly.resource(local);
            assembly.part.init.push(pass.clone());
            assembly.part.steps.push(pass);
        }

        // 3a. Synthesize 3-octave Kolmogorov divergence-free velocity u_coarse + u_wavelet
        // once per active fine cell into fine_velocity so fine_advect and fine_advect_correct
        // trace the exact same discrete velocity field.
        let mut fine_vel_src = sparse_source(include_str!("../programs/fine_velocity.slang"), fine_tile_lanes);
        if fine_dims.iter().all(|n| n % 8 == 0) {
            fine_vel_src = format!("#define SPARSE_COMPLETE_TILES\n{fine_vel_src}");
        }
        if open {
            fine_vel_src = format!("#define SMOKE_OPEN\n{fine_vel_src}");
            if closed_faces != 0 {
                fine_vel_src = format!("#define SMOKE_CLOSED_FACES {closed_faces}u\n{fine_vel_src}");
            }
            if !full_domain {
                fine_vel_src = format!("#define SMOKE_AMBIENT_EDGE\n{fine_vel_src}");
            }
        }
        if !colliders.is_empty() {
            fine_vel_src = format!("#define SMOKE_COLLIDERS\n{fine_vel_src}");
        }
        let mut fine_vel_inputs = json!({
            "cell": cell,
            "origin": domain.origin,
            "detail_period": detail_period,
            "required": {"buffer": assembly.resource("fine_required")},
            "keys": {"buffer": assembly.resource("fine_keys")},
            "page": {"buffer": assembly.resource("fine_page")},
            "shape": {"buffer": assembly.resource("fine_shape")},
            "fine_v": {"buffer": assembly.resource("fine_velocity")},
            "coarse_page": {"buffer": assembly.resource("page")},
            "coarse_shape": {"buffer": assembly.resource("shape")},
            "coarse_v": {"buffer": assembly.resource("velocity")},
            "coarse_e": {"buffer": assembly.resource("rhs")},
            "coarse_rest0": {"buffer": assembly.resource("rest0")},
            "coarse_rest1": {"buffer": assembly.resource("rest1")}
        });
        if open {
            fine_vel_inputs["coarse_high"] = json!({"buffer": assembly.resource("high")});
            if !full_domain {
                fine_vel_inputs["coarse_edge"] = json!({"buffer": assembly.resource("edge")});
            }
        }
        if !colliders.is_empty() {
            fine_vel_inputs["coarse_solid"] = json!({"buffer": assembly.resource("solid")});
        }
        assembly.add("programs", "fine_velocity", json!({
            "schedule": "simulation", "dispatch": fine_cell_lanes, "source": fine_vel_src
        }))?;
        assembly.add("materials", "fine_velocity", json!({
            "program": assembly.resource("fine_velocity"), "inputs": fine_vel_inputs
        }))?;
        assembly.part.steps.push(assembly.resource("fine_velocity"));

        // 3b. Forward pass of fine MC-MacCormack advection in pre-synthesized fine_velocity.
        let mut fine_adv_src = sparse_source(include_str!("../programs/fine_advect.slang"), fine_tile_lanes);
        if fine_dims.iter().all(|n| n % 8 == 0) {
            fine_adv_src = format!("#define SPARSE_COMPLETE_TILES\n{fine_adv_src}");
        }
        if !colliders.is_empty() {
            fine_adv_src = format!("#define SMOKE_COLLIDERS\n{fine_adv_src}");
        }
        let mut fine_adv_inputs = json!({
            "cell": cell,
            "origin": domain.origin,
            "required": {"buffer": assembly.resource("fine_required")},
            "keys": {"buffer": assembly.resource("fine_keys")},
            "page": {"buffer": assembly.resource("fine_page")},
            "old_page": {"buffer": assembly.resource("fine_old_page")},
            "shape": {"buffer": assembly.resource("fine_shape")},
            "coarse_shape": {"buffer": assembly.resource("shape")},
            "fine_d": {"buffer": assembly.resource("fine_density")},
            "fine_t": {"buffer": assembly.resource("fine_temperature")},
            "fine_fuel": {"buffer": assembly.resource("fine_fuel")},
            "fine_q_hat": {"buffer": assembly.resource("fine_q_hat")},
            "fine_v": {"buffer": assembly.resource("fine_velocity")}
        });
        if !colliders.is_empty() {
            fine_adv_inputs["coarse_page"] = json!({"buffer": assembly.resource("page")});
            fine_adv_inputs["coarse_solid"] = json!({"buffer": assembly.resource("solid")});
        }
        assembly.add("programs", "fine_advect", json!({
            "schedule": "simulation", "dispatch": fine_cell_lanes, "source": fine_adv_src
        }))?;
        assembly.add("materials", "fine_advect", json!({
            "program": assembly.resource("fine_advect"), "inputs": fine_adv_inputs
        }))?;
        assembly.part.steps.push(assembly.resource("fine_advect"));

        // 3b. Fine MC-MacCormack error correction with Selle et al. (2008) extrema revert.
        let mut fine_corr_src = sparse_source(include_str!("../programs/fine_advect_correct.slang"), fine_tile_lanes);
        if fine_dims.iter().all(|n| n % 8 == 0) {
            fine_corr_src = format!("#define SPARSE_COMPLETE_TILES\n{fine_corr_src}");
        }
        if !colliders.is_empty() {
            fine_corr_src = format!("#define SMOKE_COLLIDERS\n{fine_corr_src}");
        }
        let mut fine_corr_inputs = json!({
            "cell": cell,
            "origin": domain.origin,
            "required": {"buffer": assembly.resource("fine_required")},
            "keys": {"buffer": assembly.resource("fine_keys")},
            "page": {"buffer": assembly.resource("fine_page")},
            "old_page": {"buffer": assembly.resource("fine_old_page")},
            "shape": {"buffer": assembly.resource("fine_shape")},
            "coarse_shape": {"buffer": assembly.resource("shape")},
            "fine_d": {"buffer": assembly.resource("fine_density")},
            "fine_t": {"buffer": assembly.resource("fine_temperature")},
            "fine_fuel": {"buffer": assembly.resource("fine_fuel")},
            "fine_q_hat": {"buffer": assembly.resource("fine_q_hat")},
            "fine_v": {"buffer": assembly.resource("fine_velocity")},
            "fine_d1": {"buffer": assembly.resource("fine_d1")},
            "fine_t1": {"buffer": assembly.resource("fine_t1")},
            "fine_fuel1": {"buffer": assembly.resource("fine_fuel1")}
        });
        if !colliders.is_empty() {
            fine_corr_inputs["coarse_page"] = json!({"buffer": assembly.resource("page")});
            fine_corr_inputs["coarse_solid"] = json!({"buffer": assembly.resource("solid")});
        }
        assembly.add("programs", "fine_advect_correct", json!({
            "schedule": "simulation", "dispatch": fine_cell_lanes, "source": fine_corr_src
        }))?;
        assembly.add("materials", "fine_advect_correct", json!({
            "program": assembly.resource("fine_advect_correct"), "inputs": fine_corr_inputs
        }))?;
        assembly.part.steps.push(assembly.resource("fine_advect_correct"));

        // 4. Fine sources, combustion, collider clipping, and occupancy update.
        let mut fine_src_defs = String::new();
        if fine_dims.iter().all(|n| n % 8 == 0) {
            fine_src_defs.push_str("#define SPARSE_COMPLETE_TILES\n");
        }
        if sources.has_surface {
            fine_src_defs.push_str("#define SMOKE_SURFACE_REGION\n");
        }
        if !colliders.is_empty() {
            fine_src_defs.push_str("#define SMOKE_COLLIDERS\n");
        }
        if modifier.is_some() {
            fine_src_defs.push_str("#define SMOKE_FINE_MODIFIER_DELTA\n");
            fine_src_defs.push_str("#define SMOKE_FINE_CALLBACK_DELTA\n");
        } else {
            if sources.count > 0 {
                fine_src_defs.push_str("#define SMOKE_SPHERES\n");
            }
            if has_fuel {
                fine_src_defs.push_str("#define SMOKE_FUEL_SOURCE\n");
            }
            if staged {
                fine_src_defs.push_str("#define SMOKE_FINE_CALLBACK_DELTA\n");
            }
        }
        let fine_src_code = format!(
            "{fine_src_defs}{}",
            sparse_source(include_str!("../programs/fine_sources.slang"), fine_tile_lanes)
        );
        let mut fine_src_inputs = json!({
            "cell": cell,
            "origin": domain.origin,
            "cooling_rate": cooling_rate,
            "dissipation": dissipation,
            "sharpening": sources.sharpening,
            "required": {"buffer": assembly.resource("fine_required")},
            "keys": {"buffer": assembly.resource("fine_keys")},
            "page": {"buffer": assembly.resource("fine_page")},
            "shape": {"buffer": assembly.resource("fine_shape")},
            "coarse_page": {"buffer": assembly.resource("page")},
            "coarse_shape": {"buffer": assembly.resource("shape")},
            "fine_d1": {"buffer": assembly.resource("fine_d1")},
            "fine_t1": {"buffer": assembly.resource("fine_t1")},
            "fine_fuel1": {"buffer": assembly.resource("fine_fuel1")},
            "fine_d": {"buffer": assembly.resource("fine_density")},
            "fine_t": {"buffer": assembly.resource("fine_temperature")},
            "fine_fuel": {"buffer": assembly.resource("fine_fuel")},
            "fine_flame": {"buffer": assembly.resource("fine_flame")},
            "fine_occupied": {"buffer": assembly.resource("fine_occupied")}
        });
        if !colliders.is_empty() {
            fine_src_inputs["coarse_solid"] = json!({"buffer": assembly.resource("solid")});
        }
        if staged {
            fine_src_inputs["coarse_callback_delta"] =
                json!({"buffer": assembly.resource("callback_delta")});
        }
        if modifier.is_none() {
            if sources.count > 0 {
                fine_src_inputs["spheres"] = json!({"buffer": assembly.resource("spheres")});
                fine_src_inputs["sphere_count"] = sources.count.into();
            }
            if has_fuel {
                fine_src_inputs["burn_rate"] = burn_rate.into();
                fine_src_inputs["soot_yield"] = soot_yield.into();
                fine_src_inputs["expansion"] = expansion.into();
            }
        }
        assembly.add("programs", "fine_sources", json!({
            "schedule": "simulation", "dispatch": fine_cell_lanes, "source": fine_src_code
        }))?;
        assembly.add("materials", "fine_sources", json!({
            "program": assembly.resource("fine_sources"), "inputs": fine_src_inputs
        }))?;
        assembly.part.steps.push(assembly.resource("fine_sources"));

        let fine_end = assembly.part.steps.len();
        assembly.part.repeats.push(json!({
            "start": fine_start,
            "end": fine_end,
            "iterations": 1,
            "grow": {"count": assembly.resource("fine_required"), "buffers": fine_grown}
        }));
    }

    let (pub_dims, pub_keys, pub_count, pub_density, pub_temperature, pub_flame, pub_fuel, pub_velocity) =
        if let Some(fine_dims) = fine_res {
            (
                fine_dims,
                assembly.resource("fine_keys"),
                assembly.resource("fine_required"),
                assembly.resource("fine_density"),
                assembly.resource("fine_temperature"),
                assembly.resource("fine_flame"),
                assembly.resource("fine_fuel"),
                assembly.resource("fine_velocity"),
            )
        } else {
            (
                domain.resolution,
                assembly.resource("keys"),
                assembly.resource("required"),
                assembly.resource("density"),
                assembly.resource("temperature"),
                assembly.resource("flame"),
                assembly.resource("fuel"),
                velocity_centred,
            )
        };
    let medium = assembly.resource("medium");
    let volume = assembly.resource("volume");
    let extinction = if let Some(value) = look.and_then(|l| l.get("extinction")) {
        let n: f32 = serde_json::from_value(value.clone()).context("give look.extinction a number")?;
        ensure!(n.is_finite() && n >= 0., "give look.extinction a finite nonnegative value");
        n
    } else {
        1.6
    };
    let emission = emission.or_else(|| (!has_fuel && modifier.is_none()).then_some([0.; 3]));
    let mut inputs = json!({
        "extinction": extinction,
        "density": {"grid": pub_density},
        "temperature": {"grid": pub_temperature}
    });
    let source = if let Some(rgb) = emission {
        inputs["emission"] = json!(rgb);
        include_str!("../medium.slang")
    } else {
        inputs["flame"] = json!({"grid": pub_flame});
        inputs["ambient"] = json!(293.15);
        include_str!("../fire_medium.slang")
    };
    assembly.add("programs", "medium", json!({"source": source}))?;
    assembly.add("materials", "medium", json!({"program": medium, "inputs": inputs}))?;
    let mut geometry = json!({
        "topology": "volume",
        "tile_grid": {
            "dimensions": pub_dims,
            "domain_size": domain.size,
            "keys": pub_keys,
            "count": pub_count,
            "ambient_kelvin": 293.15
        },
        "attributes": {
            "flame": pub_flame,
            "density": pub_density,
            "temperature": pub_temperature,
            "fuel": pub_fuel,
            "velocity": pub_velocity
        }
    });
    if !colliders.is_empty() {
        geometry["status"] = json!({
            "buffer": assembly.resource("outlet_status"),
            "message": format!("{}: sealed fluid component (1: burning gas is sealed by colliders, open a path to an exterior face or set expansion to zero; 2: collider teleport into a sealed pocket, change the jump or provide an outlet; 4: stationary collider face exceeds 64 slice edges or 128 interior sweep events, simplify the collision mesh or refine the smoke grid)", assembly.part.name)
        });
    }
    assembly.add("geometry", "volume", geometry)?;
    let center: [f32; 3] = std::array::from_fn(|i| domain.origin[i] + scale[i]);
    ensure!(
        center.iter().all(|x| x.is_finite()),
        "reduce domain center or size to fit the volume node"
    );
    assembly.add("nodes", "volume", json!({"type":"mesh","geometry":volume,"materials":[medium],"translation":center,"scale":scale}))?;
    Ok(())
}

fn check_domain_arithmetic(domain: &plume::GridDomain, cell: f32) -> Result<()> {
    for (origin, size) in domain.origin.into_iter().zip(domain.size) {
        ensure!(
            (origin + size).is_finite(),
            "smoke domain origin + size overflows f32; reduce center or size"
        );
    }
    // pressure.slang sums up to six face weights, doubled at open faces.
    let cell_squared = cell * cell;
    let pressure_weight = 1. / cell_squared;
    ensure!(
        cell_squared.is_finite() && (12. * pressure_weight).is_finite() && pressure_weight > 0.,
        "smoke pressure weights 1/cell² exceed f32 range; change domain size or voxel_size"
    );
    Ok(())
}

fn add_callback(
    assembly: &mut Assembly,
    local: &str,
    role: &str,
    program: String,
    count: u32,
    open: bool,
    mut inputs: Value,
) -> Result<()> {
    let status = format!("{local}_status");
    // The first word selects the earliest failing tick. Three component minima
    // keep the full u32 element index and a deterministic field tie-break.
    assembly.add_json_buffer(&status, &json!({"type":"u32","data":([u32::MAX; 4])}))?;
    let mut bind = |alias: &str, buffer: &str| {
        inputs[format!("__vork_sim_{alias}")] = json!({"buffer":assembly.resource(buffer)});
    };
    bind("status", &status);
    bind("domain", "domain");
    bind("v", "v1");
    if open {
        bind("high", "high1");
        if role == "force" { bind("high2", "high2"); }
    }
    if role == "force" {
        bind("d", "density");
        bind("t", "temperature");
        bind("fuel", "fuel");
        bind("v2", "v2");
    } else {
        bind("d", "d1");
        bind("t", "t1");
        bind("fuel", "fuel1");
        bind("rates", "rates");
        if role == "modifier" {
            bind("density", "density");
            bind("temperature", "temperature");
            bind("out_fuel", "fuel");
        }
    }
    assembly.add(
        "programs",
        local,
        json!({"program":program,"schedule":"simulation","dispatch":count,"sim_callback":format!("smoke_{role}")}),
    )?;
    assembly.add(
        "materials",
        local,
        json!({"program":assembly.resource(local),"inputs":inputs}),
    )
}

pub fn sparse_source(source: &str, tile_lanes: u32) -> String {
    let source = format!("#define SMOKE_SPARSE\n#define SMOKE_RESOLUTION(dims) shape_load(0)\n{source}");
    super::sparse::cell_source(&source, tile_lanes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_checks_stock_equations_and_retry_range() {
        for (options, message) in [
            (
                json!({"sources":[{"shape":"sphere","center":[0,0.5,0],"radius":0.2,"field":"temperature","operation":"add","value":1e30}]}),
                "smoke step",
            ),
            (
                json!({"domain":{"center":[0,0,0],"size":[1e-19,1e-19,1e-19],"voxel_size":5e-20}}),
                "pressure weights",
            ),
            (
                json!({
                    "boundary": "open",
                    "expansion": 3e38,
                    "sources": [
                        {"shape":"sphere","center":[0,0.5,0],"radius":0.2,"field":"temperature","operation":"maximum","value":1000},
                        {"shape":"sphere","center":[0,0.5,0],"radius":0.2,"field":"fuel","operation":"maximum","value":1000000}
                    ]
                }),
                "combustion or expansion",
            ),
            (
                json!({"sources":[{"shape":"sphere","center":[0,0.5,0],"radius":0.2,"field":"temperature","operation":"add","value":300000}]}),
                "",
            ),
        ] {
            let mut options = options;
            options["name"] = json!("fire");
            let request = json!({"scene":{"version":2,"nodes":[]},"options":options});
            let result = super::super::evaluate("smoke", &request.to_string());
            if message.is_empty() {
                result.unwrap();
            } else {
                let error = result.unwrap_err();
                assert!(format!("{error:#}").contains(message), "{error:#}");
            }
        }
    }

    #[test]
    fn sparse_smoke_publishes_domain_shape_page_and_velocity_for_particles() -> Result<()> {
        for options in [
            json!({
                "name": "fire",
                "domain": {"center": [0, 2, 0], "size": [2, 4, 2], "voxel_size": 0.125},
                "sources": [
                    {"shape": "sphere", "center": [0, 0.3, 0], "radius": 0.25, "field": "density", "operation": "add", "value": 1.0},
                    {"shape": "sphere", "center": [0, 0.3, 0], "radius": 0.25, "field": "temperature", "operation": "add", "value": 3000.0},
                    {"shape": "sphere", "center": [0, 0.3, 0], "radius": 0.25, "field": "fuel", "operation": "add", "value": 1.5}
                ]
            }),
            json!({
                "name": "fire",
                "domain": {"center": [0, 2, 0], "size": [2, 4, 2], "voxel_size": 0.25},
                "sources": [{"shape": "sphere", "center": [0, 0.5, 0], "radius": 0.4, "region": "surface", "field": "density", "operation": "maximum", "value": 1.0}]
            }),
        ] {
            let request = json!({"scene": {"version": 2, "nodes": []}, "options": options});
            let reply = super::super::evaluate("smoke", &request.to_string())?;
            let buffers = reply["scene"]["buffers"].as_object().unwrap();
            for suffix in ["domain", "shape", "page", "velocity_centred", "temperature", "density"] {
                let key = format!("fire_{suffix}");
                assert!(buffers.contains_key(&key), "missing {key} in sparse smoke output");
            }
            assert!(buffers["fire_domain"]["data"].as_array().unwrap().len() >= 2);
        }
        Ok(())
    }

    #[test]
    fn full_domain_callbacks_use_ordinary_tile_traversal() -> Result<()> {
        // 48x48x48 = 216 tiles (> 128 tile_lanes cap) so ordinary tile traversal dispatches
        // cell_lanes (128 * 512) rather than tile_count * 512, without SPARSE_FIXED_DIRECTORY.
        let request = json!({
            "scene": {
                "version": 2,
                "nodes": [],
                "programs": {
                    "inlet": {"source": "import sim; public struct Inputs {}; public SmokeRate source(Cell c, Inputs i) { return {1., 0., 0.}; }"},
                    "gust": {"source": "import sim; public struct Inputs {}; public float3 force(Cell c, Inputs i) { return float3(1., 0., 0.); }"}
                }
            },
            "options": {
                "name": "gas",
                "boundary": "open",
                "burn_rate": 0,
                "domain": {"center": [0, 0, 0], "size": [4.8, 4.8, 4.8], "voxel_size": 0.1},
                "sources": [{"program": "inlet"}],
                "force": {"program": "gust"}
            }
        });
        let reply = super::super::evaluate("smoke", &request.to_string())?;
        let programs = reply["scene"]["programs"].as_object().unwrap();
        for (name, program) in programs {
            if let Some(src) = program.get("source").and_then(Value::as_str) {
                assert!(
                    !src.contains("SPARSE_FIXED_DIRECTORY"),
                    "{name} should not specialize SPARSE_FIXED_DIRECTORY"
                );
            }
        }
        assert_eq!(reply["scene"]["materials"]["gas_prepare_support"]["inputs"]["full_domain"], json!(1));
        assert_eq!(programs["gas_advect"]["dispatch"], json!(128 * 512));
        assert_eq!(programs["gas_pressure"]["dispatch"], json!(128 * 256));
        assert_eq!(programs["gas_source_0"]["dispatch"], json!(128 * 512));
        assert_eq!(programs["gas_forces"]["dispatch"], json!(128 * 512));
        Ok(())
    }

    #[test]
    fn fine_wavelet_band_uses_disjoint_repeat_and_preserves_coarse_buffers() -> Result<()> {
        // 16^3 smoke domain qualifies for 2x fine Wavelet-Turbulence band (32^3 = 64 fine tiles).
        let request = json!({
            "scene": {"version": 2, "nodes": []},
            "options": {
                "name": "plume",
                "boundary": "open",
                "domain": {"center": [0, 1, 0], "size": [1.6, 1.6, 1.6], "voxel_size": 0.1},
                "sources": [{"shape": "sphere", "center": [0, 0.4, 0], "radius": 0.2,
                             "field": "density", "operation": "add", "value": 2.0}]
            }
        });
        let reply = super::super::evaluate("smoke", &request.to_string())?;
        let sim = &reply["scene"]["simulation"];
        let repeats = sim["repeats"].as_array().unwrap();
        assert_eq!(repeats.len(), 2, "expected coarse repeat block 0 + disjoint fine repeat block 1");
        let c_end = repeats[0]["end"].as_u64().unwrap();
        let f_start = repeats[1]["start"].as_u64().unwrap();
        assert_eq!(c_end, f_start, "fine block must start right after coarse block");
        assert!(repeats[1].get("substeps").is_none(), "fine block runs once per outer tick without coarse CFL retry");
        assert_eq!(repeats[1]["grow"]["count"], json!("plume_fine_required"));
        let steps: Vec<&str> = sim["steps"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        let fine_steps = &steps[f_start as usize..];
        for expected in ["plume_wavelet_energy", "plume_fine_velocity", "plume_fine_advect", "plume_fine_advect_correct", "plume_fine_sources"] {
            assert!(fine_steps.contains(&expected), "missing fine step {expected} in {fine_steps:?}");
        }
        // Volume publishes 2x fine scalars & fine velocity while coarse buffers remain intact for sim/particles & vork ask.
        let vol = &reply["scene"]["geometry"]["plume_volume"];
        assert_eq!(vol["tile_grid"]["dimensions"], json!([32, 32, 32]));
        assert_eq!(vol["attributes"]["density"], json!("plume_fine_density"));
        assert_eq!(vol["attributes"]["temperature"], json!("plume_fine_temperature"));
        assert_eq!(vol["attributes"]["velocity"], json!("plume_fine_velocity"));
        assert_eq!(reply["scene"]["buffers"]["plume_fine_shape"]["data"], json!([[32, 32, 32]]));
        for coarse in ["plume_density", "plume_temperature", "plume_flame", "plume_velocity_centred", "plume_page", "plume_shape"] {
            assert!(reply["scene"]["buffers"].get(coarse).is_some(), "missing coarse buffer {coarse}");
        }
        // Tiny 4^3 domain falls back cleanly to 1x coarse volume.
        let tiny_req = json!({
            "scene": {"version": 2, "nodes": []},
            "options": {
                "name": "tiny",
                "boundary": "open",
                "domain": {"center": [0, 0.2, 0], "size": [0.4, 0.4, 0.4], "voxel_size": 0.1},
                "sources": [{"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.1,
                             "field": "density", "operation": "add", "value": 2.0}]
            }
        });
        let tiny_reply = super::super::evaluate("smoke", &tiny_req.to_string())?;
        assert_eq!(tiny_reply["scene"]["simulation"]["repeats"].as_array().unwrap().len(), 1);
        assert_eq!(tiny_reply["scene"]["geometry"]["tiny_volume"]["attributes"]["density"], json!("tiny_density"));
        assert!(tiny_reply["scene"]["buffers"].get("tiny_callback_delta").is_none());
        assert!(reply["scene"]["buffers"].get("plume_callback_delta").is_none());
        Ok(())
    }

    #[test]
    fn fine_band_callbacks_carry_dedicated_per_tick_delta_column() -> Result<()> {
        let base_programs = json!({
            "inlet": {"source": "import sim; public struct Inputs {}; public SmokeRate source(Cell c, Inputs i) { return {1., 0., 0.}; }"},
            "law": {"source": "import sim; public struct Inputs {}; public SmokeValues modifier(Cell c, SmokeRate r, Inputs i) { return {c.density, c.temperature, c.fuel}; }"}
        });
        let mod_req = json!({
            "scene": {"version": 2, "nodes": [], "programs": base_programs},
            "options": {
                "name": "modgas",
                "boundary": "closed",
                "domain": {"center": [0.4, 0.4, 0.4], "size": [0.8, 0.8, 0.8], "voxel_size": 0.1},
                "sources": [],
                "modifier": {"program": "law"}
            }
        });
        let mod_reply = super::super::evaluate("smoke", &mod_req.to_string())?;
        assert!(mod_reply["scene"]["buffers"].get("modgas_callback_delta").is_some());
        let mod_inputs = &mod_reply["scene"]["materials"]["modgas_modifier"]["inputs"];
        assert_eq!(mod_inputs["__vork_sim_callback_delta"]["buffer"], "modgas_callback_delta");
        assert_eq!(mod_inputs["__vork_sim_substeps"]["buffer"], "modgas_substeps");
        let mod_fine_inputs = &mod_reply["scene"]["materials"]["modgas_fine_sources"]["inputs"];
        assert_eq!(mod_fine_inputs["coarse_callback_delta"]["buffer"], "modgas_callback_delta");
        for stale in ["coarse_t1", "coarse_d1", "coarse_fuel1", "coarse_t", "coarse_d", "coarse_fuel", "coarse_rates"] {
            assert!(mod_fine_inputs.get(stale).is_none(), "modifier fine_sources must not bind stale scratch {stale}");
        }
        assert_eq!(
            mod_reply["scene"]["materials"]["modgas_fine_mark_support"]["inputs"]["coarse_callback_delta"]["buffer"],
            "modgas_callback_delta"
        );

        let src_req = json!({
            "scene": {"version": 2, "nodes": [], "programs": base_programs},
            "options": {
                "name": "srcgas",
                "boundary": "closed",
                "domain": {"center": [0.4, 0.4, 0.4], "size": [0.8, 0.8, 0.8], "voxel_size": 0.1},
                "sources": [{"program": "inlet"}]
            }
        });
        let src_reply = super::super::evaluate("smoke", &src_req.to_string())?;
        assert!(src_reply["scene"]["buffers"].get("srcgas_callback_delta").is_some());
        let comb_inputs = &src_reply["scene"]["materials"]["srcgas_modifier"]["inputs"];
        assert_eq!(comb_inputs["callback_delta"]["buffer"], "srcgas_callback_delta");
        assert_eq!(comb_inputs["substeps"]["buffer"], "srcgas_substeps");
        let src_fine_inputs = &src_reply["scene"]["materials"]["srcgas_fine_sources"]["inputs"];
        assert_eq!(src_fine_inputs["coarse_callback_delta"]["buffer"], "srcgas_callback_delta");
        assert!(src_fine_inputs.get("coarse_rates").is_none());
        assert!(src_fine_inputs.get("coarse_t").is_none());
        Ok(())
    }
}
