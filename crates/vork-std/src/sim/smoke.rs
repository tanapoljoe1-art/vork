use super::Assembly;
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

const RECIPE: &str = include_str!("../../../../libraries/sim/smoke/compute.json");
pub const OPEN_FLOOR_STATUS: &str = "open_floor_status";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Domain {
    origin: [f32; 3],
    size: [f32; 3],
    resolution: [u32; 3],
}

pub(super) fn check_option_keys(options: &serde_json::Map<String, Value>) -> Result<()> {
    let check = |object: &Value, path: &str, keys: &[&str]| {
        super::check_keys(object.as_object().with_context(|| format!("give {path} as an object"))?,
            path, "smoke option", keys)
    };
    super::check_keys(options, "options", "smoke option", &[
        "name", "domain", "dt", "seed", "source", "radius", "cooling_rate", "boundary",
        "expansion", "modifier", "force", "soot_yield", "burn_rate", "turbulence", "buoyancy",
        "emission", "extinction", "collider",
    ])?;
    if let Some(domain) = options.get("domain") {
        check(domain, "options.domain", &["origin", "size", "resolution"])?;
    }
    for slot in ["modifier", "force"] {
        if let Some(callback) = options.get(slot) {
            check(callback, &format!("options.{slot}"), &["program"])?;
        }
    }
    let check_source = |source: &Value, path: &str| {
        let keys: &[_] = if source.get("program").is_some() {
            &["program"]
        } else if source.get("rate").is_some() {
            &["rate"]
        } else {
            &["program", "rate"]
        };
        check(source, path, keys)
    };
    if let Some(source) = options.get("source") {
        if let Some(entries) = source.as_array() {
            for (index, entry) in entries.iter().enumerate() {
                check_source(entry, &format!("options.source[{index}]"))?;
            }
        } else {
            check_source(source, "options.source")?;
        }
    }
    Ok(())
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
    let colliders:Vec<String>=options.get("collider").map(|v|serde_json::from_value(v.clone()))
        .transpose().context("give collider a list of closed mesh node names")?.unwrap_or_default();
    let open = match options.get("boundary").map(Value::as_str) {
        None | Some(Some("closed")) => false,
        Some(Some("open")) => true,
        _ => bail!("give boundary as closed or open"),
    };
    let expansion = scalar("expansion", 0.)?;
    ensure!(open || expansion == 0.,
        "positive expansion requires boundary open to discharge the burned gas; use expansion 0 in a closed box");
    let cooling_rate = scalar("cooling_rate", 1.6)?;
    let soot_yield = scalar("soot_yield", 0.35)?;
    let burn_rate = scalar("burn_rate", 4.)?;
    let buoyancy = scalar("buoyancy", 0.003)?;
    let turbulence = scalar("turbulence", 0.8)?;
    let radius = scalar("radius", 0.1)?;
    ensure!(radius > 0., "give radius a positive value");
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
    let require_outlet = expansion > 0. && !colliders.is_empty() && modifier.is_none();
    let force = options
        .get("force")
        .map(|v| callback(v, "force"))
        .transpose()?;
    let mut contributions = Vec::new();
    let mut rate = [0.9, 2880., 1.];
    if let Some(source) = options.get("source") {
        let sources = source
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_else(|| std::slice::from_ref(source));
        rate = [0.; 3];
        for (index, entry) in sources.iter().enumerate() {
            if entry.get("program").is_some() {
                contributions.push((Some(callback(entry, &format!("source[{index}]"))?), [0.; 3]));
                continue;
            }
            let contribution = vector(
                entry.get("rate").context("give source a rate")?,
                "source.rate",
            )?;
            contributions.push((None, contribution));
            for (sum, n) in rate.iter_mut().zip(contribution) {
                *sum += n;
                ensure!(sum.is_finite(), "reduce total source.rate");
            }
        }
    }
    if options.get("source").is_none() {
        contributions.push((None, rate));
    }
    let staged = modifier.is_some() || contributions.iter().any(|(program, _)| program.is_some());
    let check_open_floor = open && modifier.is_none() && burn_rate > 0.
        && (staged || rate[2] > 0.);
    let emission = options
        .get("emission")
        .map(|v| vector(v, "emission"))
        .transpose()?;
    let domain: Domain =
        serde_json::from_value(options.get("domain").cloned().unwrap_or_else(|| {
            json!({
                "origin":[-0.5,0,-0.5], "size":[1,1,1], "resolution":[32,32,32]
            })
        }))
        .context("give domain origin, size and resolution")?;
    ensure!(
        domain.origin.iter().all(|x| x.is_finite()),
        "give domain a finite origin"
    );
    ensure!(
        domain.resolution.iter().all(|&n| n >= 2),
        "give domain at least two cells per axis"
    );
    let count = domain
        .resolution
        .iter()
        .try_fold(1u32, |a, &b| a.checked_mul(b))
        .context("reduce domain resolution to fit a u32 dispatch")?;
    ensure!(
        count.checked_mul(3).is_some(),
        "reduce domain resolution to fit the velocity buffer"
    );
    let cell: [f32; 3] = std::array::from_fn(|i| domain.size[i] / domain.resolution[i] as f32);
    ensure!(
        cell.iter()
            .all(|&x| x.is_finite() && x > 0. && (x - cell[0]).abs() <= f32::EPSILON * x),
        "give domain positive finite cubic cells"
    );
    let (_, clock) = assembly.simulation_dt(options)?;
    let dt = clock.as_f32();
    check_stock_arithmetic(
        &domain, cell[0], dt, radius, rate, cooling_rate, burn_rate, soot_yield,
        expansion, modifier.is_none(), force.is_none().then_some((buoyancy, turbulence)),
    )?;
    let mut recipe: Value = serde_json::from_str(RECIPE)?;
    assembly.add_json_buffer("substeps",&json!({"type":"u32","data":[0,0,1]}))?;
    assembly.part.state.push(assembly.resource("substeps"));
    recipe["buffers"]["flame_prior"] = json!({"type":"f32"});

    let full_domain = staged || force.is_some();
    let pool = super::sparse::TilePool::new(domain.resolution, full_domain)?;
    let tile_lanes = pool.tile_count().min(128);
    let cell_lanes = tile_lanes * 512;
    let inlet = rate.iter().any(|&n| n > 0.);
    // Every source reads the advected fields. Only the law publishes the next scalar generation.
    if staged || force.is_some() {
        assembly.add_json_buffer(
            "domain",
            &json!({"type":"vec3","data": [domain.origin,cell]}),
        )?;
    }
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
            "source":include_str!("../../../../libraries/sim/smoke/programs/clear_rates.slang")}),
        )?;
        assembly.add(
            "materials",
            "clear_rates",
            json!({"program":assembly.resource("clear_rates"),
            "inputs":{"rates":{"buffer":assembly.resource("rates")}}}),
        )?;
        let inlet = if contributions.iter().any(|(program, _)| program.is_none()) {
            assembly.add("programs","inlet", json!({"source":include_str!("../../../../libraries/sim/smoke/adapters/inlet.slang")}))?;
            Some(assembly.resource("inlet"))
        } else {
            None
        };
        for (index, (program, rate)) in contributions.into_iter().enumerate() {
            let local = format!("source_{index}");
            let inputs = if program.is_some() {
                json!({})
            } else {
                json!({"radius":radius,"rate":rate})
            };
            add_callback(
                assembly,
                &local,
                "source",
                program.or_else(|| inlet.clone()).unwrap(),
                count,
                open,
                inputs,
            )?;
            stages.push(json!(local));
        }
        if let Some(program) = modifier {
            add_callback(assembly, "modifier", "modifier", program, count, open, json!({}))?;
        } else {
            // The stock law publishes its measured burn. An authored modifier
            // owns its scalar law and leaves the zero-initialized flame alone.
            recipe["programs"]["modifier"] = json!({
                "schedule":"simulation",
                "source":concat!("#define SMOKE_ACCUMULATED_RATES\n",
                    include_str!("../../../../libraries/sim/smoke/programs/combustion.slang"))
            });
            recipe["materials"]["modifier"] = recipe["materials"]["sources"].clone();
            recipe["materials"]["modifier"]["inputs"]["rates"] = json!({"buffer":"rates"});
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
    if check_open_floor {
        assembly.add_json_buffer(OPEN_FLOOR_STATUS, &json!({"type":"u32","data":[u32::MAX]}))?;
        let inputs = &mut recipe["materials"]["project"]["inputs"];
        for buffer in [OPEN_FLOOR_STATUS, "fuel", "flame"] {
            inputs[buffer] = json!({"buffer":buffer});
        }
        if staged {
            inputs["rates"] = json!({"buffer":"rates"});
        }
        if !colliders.is_empty() {
            inputs["wall_velocity"] = json!({"buffer":"wall_velocity"});
        }
    }
    if let Some(program) = force {
        add_callback(assembly, "forces", "force", program, count, open, json!({}))?;
        recipe["programs"].as_object_mut().unwrap().remove("forces");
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
        ensure!(u64::from(count) * 3 + u64::from(faces) <= u64::from(u32::MAX),
            "reduce the open domain resolution to fit the exterior face indices");
        for local in ["high", "high1", "high2"].into_iter().chain((!colliders.is_empty()).then_some("wall_high")) {
            assembly.add_json_buffer(local, &json!({"type":"f32","dims":[faces,1,1]}))?;
            recipe["simulation"]["state"].as_array_mut().unwrap().push(json!(local));
        }
        for (pass, buffers) in [
            ("advect", &["high","high1"][..]), ("forces", &["high1","high2"]),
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
    let centre_source = include_str!("../../../../libraries/sim/smoke/programs/centre_velocity.slang");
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
    let mut prep = vec![("prepare_support",include_str!("../../../../libraries/sim/smoke/programs/support.slang"),
        json!({"full_domain":u32::from(full_domain)}),vec!["support","page","old_page"])];
    if !full_domain {
        assembly.add_json_buffer("occupied", &json!({"type":"u32","dims":pool.tile_dims()}))?;
        assembly.part.state.push(assembly.resource("occupied"));
        prep.push(("mark_support", include_str!("../../../../libraries/sim/smoke/programs/mark_support.slang"),
            json!({"radius":radius,"cell":cell,"inlet":u32::from(inlet),"vent":if require_outlet {2} else {u32::from(expansion>0.)}}),
            if open { vec!["support","old_page","occupied","d","t","fuel","v","shape","high"] }
            else { vec!["support","old_page","occupied","d","t","fuel","v","shape"] }));
    }
    for (name,source,mut inputs,slots) in prep {
        for slot in slots {
            let column = match slot { "d"=>"density","t"=>"temperature","v"=>"velocity",other=>other };
            inputs[slot] = json!({"buffer":assembly.resource(column)});
        }
        let pass = assembly.resource(name);
        let source = if open && name == "mark_support" { format!("#define SMOKE_OPEN\n{source}") } else { source.to_owned() };
        let lanes = if name == "mark_support" {
            pool.tile_count().checked_mul(64).context("smoke support dispatch exceeds u32")?
        } else { pool.tile_count() };
        assembly.add("programs",name,json!({"schedule":"simulation","dispatch":lanes,"source":source}))?;
        assembly.add("materials",name,json!({"program":pass,"inputs":inputs}))?;
        assembly.part.init.push(pass.clone());
        if !full_domain { assembly.part.steps.push(pass); }
    }
    let grid = super::smoke_collider_admission::Grid {
        origin: domain.origin, cell, shape: domain.resolution, open, dt,
    };
    let admit_fire = || {
        if check_open_floor {
            use vork_scene::v2::experimental::{OPEN_FLOOR_STOCK_FIRE, admit_member};
            admit_member(OPEN_FLOOR_STOCK_FIRE, "sim/smoke options")?;
        }
        Ok(())
    };
    let (collider_passes, reset_passes) = super::smoke_colliders::install(
        assembly, &colliders, grid, pool.tile_dims(), &mut recipe["buffers"], admit_fire,
    )?;
    if !collider_passes.is_empty() {
        let mut classify=vec![json!("clear_solids")];
        classify.extend(collider_passes.iter().map(|name|json!(name)));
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
        {
            recipe["buffers"]["region"] = json!({"type":"u32"});
            assembly.add_json_buffer("outlet_status",&json!({"type":"u32","data":[0]}))?;
            assembly.part.state.push(assembly.resource("outlet_status"));
            for (stage,join) in [("seed_regions",0),("join_regions",1)] {
                assembly.add("programs",stage,json!({"schedule":"simulation","dispatch":1,
                    "source":format!("{define}{}",include_str!("../../../../libraries/sim/smoke/programs/regions.slang"))}))?;
                assembly.add("materials",stage,json!({"program":assembly.resource(stage),
                    "inputs":{"join":join,"solid":{"buffer":assembly.resource("solid")},"region":{"buffer":assembly.resource("region")}}}))?;
                classify.push(json!(stage));
            }
        }
        for stage in ["init","steps"] {
            recipe["simulation"][stage].as_array_mut().unwrap().splice(0..0,classify.clone());
        }
        let steps=recipe["simulation"]["steps"].as_array_mut().unwrap();
        let div=steps.iter().position(|step|step=="divergence").unwrap();
        steps.insert(div,json!("solid_faces"));
        let jumps=assembly.resource("any_jump");
        let clear_reset=r#"struct Inputs {};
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
        for (local,src) in [("clear_reset",clear_reset),("finish_reset",include_str!("../../../../libraries/sim/smoke/programs/finish_reset.slang"))] {
            let src=if local=="clear_reset" && open {src.replace("covered_store(id,float3(0.));","covered_high_store(id,float3(0.)); covered_store(id,float3(0.));")}else{src.to_owned()};
            assembly.add("programs",local,json!({"schedule":"simulation","dispatch":1,"source":src}))?;
            let mut fields=json!({"any_jump":{"buffer":jumps}});
            let slots:&[&str]=if local=="clear_reset" {&["solid","region","covered","wall_velocity"]} else {&["solid","density","temperature","fuel","flame","outlet_status"]};
            for slot in slots {fields[slot]=json!({"buffer":assembly.resource(slot)});}
            if local=="clear_reset" && open { fields["covered_high"]=json!({"buffer":assembly.resource("covered_high")}); }
            assembly.add("materials",local,json!({"program":assembly.resource(local),"inputs":fields}))?;
        }
        steps.push(json!("clear_reset"));
        steps.extend(reset_passes.iter().map(|pass|json!(pass)));
        steps.push(json!("finish_reset"));
        let outlet_define = if require_outlet { "#define SMOKE_REQUIRE_OUTLET\n" } else { "" };
        assembly.add("programs","solid_faces",json!({"schedule":"simulation","dispatch":1,
            "source":format!("{define}{outlet_define}{}",include_str!("../../../../libraries/sim/smoke/programs/solid_faces.slang"))}))?;
        let mut inputs=serde_json::Map::new();
        for slot in ["solid","covered","wall_velocity","v2","flame","density","temperature","fuel"].into_iter()
            .chain(open.then_some(["covered_high","wall_high","high2"]).into_iter().flatten()) {
            inputs.insert(slot.into(),json!({"buffer":assembly.resource(slot)}));
        }
        if require_outlet {
            inputs.insert("status".into(),json!({"buffer":assembly.resource("outlet_status")}));
            inputs.insert("region".into(),json!({"buffer":assembly.resource("region")}));
        }
        assembly.add("materials","solid_faces",json!({"program":assembly.resource("solid_faces"),"inputs":inputs}))?;
    }
    let declarations = recipe["buffers"].take();
    let fields: Vec<_> = declarations.as_object().unwrap().iter()
        .map(|(name,field)| (name.as_str(),field["type"].as_str().unwrap(),512)).collect();
    pool.install(assembly,&fields)?;
    recipe["simulation"]["state"].as_array_mut().unwrap().retain(|name|
        !fields.iter().any(|(field,_,_)| name.as_str()==Some(field)));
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
            input["buffer"] = assembly.resource(input["buffer"].as_str().unwrap()).into();
        }
        inputs["cell"] = json!(cell);
        inputs["origin"] = json!(domain.origin);
        match local.as_str() {
            "sources" | "modifier" => inputs.as_object_mut().unwrap().extend(
                json!({"expansion":expansion,"radius":radius,"cooling_rate":cooling_rate,"rate":rate,"soot_yield":soot_yield,"burn_rate":burn_rate})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
            "forces" => inputs.as_object_mut().unwrap().extend(
                json!({"radius":radius,"buoyancy":buoyancy,"turbulence":turbulence})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
            "divergence" => inputs["expansion"] = expansion.into(),
            "project" if check_open_floor && !staged => {
                inputs["radius"] = radius.into();
                inputs["rate"] = json!(rate);
            }
            "pressure_black" => inputs["colour"] = 1.into(),
            _ => (),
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
    for name in recipe["simulation"]["steps"].as_array().unwrap().iter()
        .filter_map(Value::as_str).collect::<std::collections::BTreeSet<_>>()
    {
        let pass = assembly.resource(name);
        let callback = assembly.part.tables["programs"][&pass].get("sim_callback").is_some();
        let prefix = if callback {"__vork_sim_"} else {""};
        let members = ["required","keys","page","shape"];
        for member in members {
            let target = if !full_domain && name=="advect" && member=="page" {"old_page"} else {member};
            let binding = json!({"buffer":assembly.resource(target)});
            assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"][format!("{prefix}{member}")] = binding;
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
        let pressure = matches!(name,"pressure"|"pressure_black");
        if pressure {
            let binding = json!({"buffer":assembly.resource("neighbours")});
            assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"]["neighbours"] = binding;
        }
        let uses_solids=!colliders.is_empty() && matches!(name,"advect"|"pressure"|"pressure_black"|"project");
        if uses_solids {
            for (alias,target) in [("solid","solid"),("solid_page","page")] {
                let input=json!({"buffer":assembly.resource(target)});
                assembly.part.tables.get_mut("materials").unwrap()[&pass]["inputs"][alias]=input;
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
        let pass_lanes = if full_domain && !callback {
            pool.tile_count().checked_mul(512).context("sparse cell dispatch exceeds u32")?
        } else { cell_lanes };
        program["dispatch"] = (if pressure {pass_lanes/2} else {pass_lanes}).into();
        if !callback {
            let source = if let Some(bundled) = program["program"].as_str() {
                vork_scene::libraries::compute_program(bundled).context("missing smoke cell pass")?
            } else { program["source"].as_str().context("missing smoke cell source")? };
            let wrapped = sparse_source(source,tile_lanes);
            let wrapped = if matches!(name,"advect"|"centre_velocity") { format!("#define SMOKE_SUBSTEPS\n{wrapped}") } else {wrapped};
            let wrapped = if full_domain { format!("#define SPARSE_FIXED_DIRECTORY\n{wrapped}") } else { wrapped };
            let wrapped = if pressure { format!("#define SPARSE_CELL_COLOUR inputs.colour\n#define SMOKE_SPARSE_PRESSURE\n{wrapped}") } else { wrapped };
            let wrapped = if domain.resolution.iter().all(|n| n % 8 == 0) {
                format!("#define SPARSE_COMPLETE_TILES\n{wrapped}")
            } else { wrapped };
            let wrapped = if cut_faces { format!("#define SMOKE_CUT_FACES\n{wrapped}") } else {wrapped};
            let wrapped = if uses_solids { format!("#define SMOKE_COLLIDERS\n{wrapped}") } else {wrapped};
            let wrapped = if check_open_floor && name == "project" {
                let rates = if staged { "#define SMOKE_ACCUMULATED_RATES\n" } else { "" };
                format!("#define SMOKE_WARN_OPEN_FLOOR\n{rates}{wrapped}")
            } else { wrapped };
            program.as_object_mut().unwrap().remove("program");
            program["source"] = wrapped.into();
        }
    }
    let density = assembly.resource("density");
    let temperature = assembly.resource("temperature");
    let medium = assembly.resource("medium");
    let volume = assembly.resource("volume");
    let source = include_str!("../../../../libraries/sim/smoke/medium.slang");
    let mut inputs = json!({"extinction":scalar("extinction",1.6)?,
        "density":{"grid":density},"temperature":{"grid":temperature}});
    let source = if let Some(rgb) = emission {
        inputs["emission"] = json!(rgb);
        source
    } else {
        inputs["flame"] = json!({"grid":assembly.resource("flame")});
        inputs["ambient"] = json!(293.15);
        include_str!("../../../../libraries/sim/smoke/fire_medium.slang")
    };
    assembly.add("programs","medium",json!({"source":source}))?;
    assembly.add("materials","medium",json!({"program":medium,"inputs":inputs}))?;
    let mut geometry = json!({"topology":"volume","tile_grid":{"dimensions":domain.resolution,"domain_size":domain.size,"keys":assembly.resource("keys"),
        "count":assembly.resource("required"),"ambient_kelvin":293.15},"attributes":{"flame":assembly.resource("flame"),"density":density,"temperature":temperature,"fuel":assembly.resource("fuel"),"velocity":velocity_centred}});
    if !colliders.is_empty() {
        geometry["status"] = json!({
            "buffer":assembly.resource("outlet_status"),
            "message":format!("{}: sealed fluid component (1: burning gas is sealed by colliders, open a path to an exterior face or set expansion to zero; 2: collider teleport into a sealed pocket, change the jump or provide an outlet; 4: stationary collider face exceeds 64 slice edges or 128 interior sweep events, simplify the collision mesh or refine the smoke grid)",assembly.part.name)
        });
    }
    assembly.add("geometry", "volume", geometry)?;
    let center: [f32; 3] = std::array::from_fn(|i| domain.origin[i] + scale[i]);
    ensure!(
        center.iter().all(|x| x.is_finite()),
        "reduce domain origin or size to fit the volume node"
    );
    assembly.add("nodes", "volume", json!({"type":"mesh","geometry":volume,"materials":[medium],"translation":center,"scale":scale}))?;
    Ok(())
}

// Check the coefficients and the first tick from ambient air. Authored shader
// outputs and state reached on later seeks cannot be known to the builder.
fn check_stock_arithmetic(
    domain: &Domain, cell: f32, dt: f32, radius: f32, rate: [f32; 3],
    cooling: f32, burn: f32, soot: f32, expansion: f32, stock_law: bool,
    stock_force: Option<(f32, f32)>,
) -> Result<()> {
    for (origin, size) in domain.origin.into_iter().zip(domain.size) {
        ensure!((origin + size).is_finite(),
            "smoke domain origin + size overflows f32; reduce origin or size");
    }
    // pressure.slang sums up to six face weights, doubled at open faces.
    let cell_squared = cell * cell;
    let pressure_weight = 1. / cell_squared;
    ensure!(cell_squared.is_finite() && (12. * pressure_weight).is_finite() && pressure_weight > 0.,
        "smoke pressure weights 1/cell² exceed f32 range; change domain size or resolution");
    if rate != [0.; 3] {
        let [x, y, z] = domain.size;
        let x = (0.5 * x) / radius + 0.2;
        let y = (y / radius).max(1.);
        let z = (0.5 * z) / radius;
        ensure!((x*x + y*y + z*z).is_finite(),
            "smoke inlet squared distance/radius² exceeds f32 range; increase radius or reduce domain size");
    }
    let mut q = if stock_law { rate.map(|r| r * dt) } else { [0.; 3] };
    ensure!(q.iter().all(|x| x.is_finite()),
        "smoke source.rate * dt overflows f32; reduce source.rate or dt");
    let mut dilatation = 0.;
    if stock_law {
        ensure!((dt * cooling).is_finite() && (dt * burn).is_finite() && (dt * 30.).is_finite(),
            "smoke reaction rate * dt overflows f32; reduce cooling_rate, burn_rate or dt");
        // Bounding the unit-height Gaussian by one also bounds each positive
        // rate contribution. Bounds on burn and reaction products are monotone.
        let burned = q[2] * (1. - (-burn * dt).exp()) * ((q[1] - 300.) / 300.).clamp(0., 1.);
        let flame = burned / dt;
        q[0] += burned * soot;
        q[1] += burned * 1500.;
        dilatation = expansion * flame;
        ensure!(q[0].is_finite() && q[1].is_finite() && flame.is_finite()
            && dilatation.is_finite() && (dilatation * dt).is_finite(),
            "smoke first-tick combustion or expansion exceeds f32 range; reduce source.rate, soot_yield, expansion or dt");
    }
    let mut speed = 0.;
    if let Some((buoyancy, turbulence)) = stock_force {
        for (origin, size) in domain.origin.into_iter().zip(domain.size) {
            ensure!((origin.abs().max((origin + size).abs()) / radius).is_finite(),
                "smoke stock force position/radius overflows f32; increase radius or move the domain toward the origin");
        }
        // The MAC face averages two adjacent values. Bound the magnitude of
        // the vertical acceleration by the larger of the opposing terms.
        let acceleration = (buoyancy * q[1]).max(0.1 * q[0]).max(
            turbulence * (q[0] + q[1] / 1000.).min(1.),
        );
        speed = dt * acceleration;
        ensure!((2. * q[0]).is_finite() && (2. * q[1]).is_finite() && (2. * q[2]).is_finite()
            && (q[0] + q[1] / 1000.).is_finite() && (6. * speed / cell + dilatation).is_finite(),
            "smoke first-tick forcing or divergence exceeds f32 range; reduce source.rate, buoyancy, turbulence or dt");
    }
    // The stock CFL receipt cannot encode a factor above 2^31. The unprojected
    // force scale is dt*a and the expansion scale is one cell times div(v).
    // This is an admission bound on forcing, not a prediction of projection.
    let cell_travel = f64::from(speed) * f64::from(dt) / f64::from(cell)
        + f64::from(dilatation) * f64::from(dt);
    ensure!(cell_travel <= f64::from(1u32 << (u32::BITS - 1)),
        "smoke first-tick forcing exceeds the CFL retry clock range; reduce source.rate, buoyancy, turbulence, expansion or dt");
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
            (json!({"source":{"rate":[1e30,1e30,1e30]}}), "CFL retry clock"),
            (json!({"source":{"rate":[0,3e38,0]},"dt":2}), "source.rate * dt"),
            (json!({"domain":{"origin":[0,0,0],"size":[1e-19,1e-19,1e-19],
                "resolution":[2,2,2]}}), "pressure weights"),
            (json!({"boundary":"open","expansion":3e38,
                "source":{"rate":[0,1000000,1000000]}}), "combustion or expansion"),
            (json!({"source":{"rate":[0,300000,2]}}), ""),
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
}
