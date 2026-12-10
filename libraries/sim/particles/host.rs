use super::*;
use vork_scene::libraries::sim::{
    ParticleEmitter as Emitter, ParticleMesh, ParticleMeshKind, ParticleOptions as Options,
};

pub(super) const LIBRARY: SimLibrary = SimLibrary {
    name: "particles",
    library: "sim/particles",
    help: include_str!("HELP.txt"),
    help_has_all_marker: false,
    allow_unrecorded_kernels: false,
    replace_needs_document: false,
    look_override: Some(LookOverride {
        resource_suffix: "_surface",
        node_suffix: "_points",
        material_kind: "material",
        authored_node_fields: &["materials", "translation", "rotation", "scale", "visible"],
    }),
    setup_recipes: &[],
    check_option_keys: |_| Ok(()),
    validate_records: |_| Ok(()),
    fixed_nodes: |_| Vec::new(),
    post_build_validate: None,
    published_pose_groups: |_| BTreeMap::new(),
    expand,
};

pub(super) fn expand(a: &mut Assembly<'_>, options: &Map<String, Value>) -> Result<()> {
    let o: Options = serde_json::from_value(Value::Object(options.clone()))?;
    let (_, dt) = a.simulation_dt(options)?;

    ensure!(
        o.rate > 0 && o.lifetime.is_finite() && o.lifetime > 0.,
        "give positive rate and lifetime"
    );
    ensure!(o.drag.is_finite() && o.drag >= 0., "give nonnegative drag");
    let size = o.size.unwrap_or(0.01);
    ensure!(
        size.is_finite() && size > 0. && (2. * size).is_finite(),
        "give positive finite size"
    );
    ensure!(
        o.size.is_none() || o.source.is_none(),
        "choose size or source; set ParticleBirth.size in a source program"
    );
    let clock = dt.exact();
    let births: vork_time::exact::Rational =
        clock * vork_time::exact::Rational::from_integer(o.rate.into());
    let num = u32::try_from(births.numer())?;
    let den = u32::try_from(births.denom())?;
    ensure!(
        num.checked_add(den - 1).is_some(),
        "rate times dt exceeds the emitter phase range"
    );
    let cap = (f64::from(o.rate) * (f64::from(o.lifetime) + dt.as_f64())).ceil();
    ensure!(
        cap <= f64::from(i32::MAX),
        "emitter exceeds the particle slot limit"
    );
    let capacity = cap as u32;
    ensure!(
        capacity <= u32::MAX / 3,
        "particle vec3 column overflows the u32 word address space"
    );
    ensure!(
        f64::from(o.lifetime) / dt.as_f64() < f64::from(u32::MAX),
        "particle lifetime exceeds the tick range"
    );
    ensure!(
        o.velocity
            .iter()
            .chain(o.gravity.iter().flatten())
            .all(|v| v.is_finite()),
        "give finite velocity and gravity"
    );
    let columns = [
        ("birth_tick", "u32"),
        ("alive", "u32"),
        ("id", "u32"),
        ("age", "f32"),
        ("position", "vec3"),
        ("velocity", "vec3"),
        ("size", "f32"),
        ("color", "vec3"),
        ("temperature", "f32"),
        ("emission", "f32"),
    ];
    a.add_json_buffer("emitter", &json!({"type":"u32","dims":[6,1,1]}))?;
    let mut state = vec!["emitter"];
    for (key, ty) in columns {
        state.push(key);
        a.add_json_buffer(key, &json!({"type":ty,"dims":[capacity,1,1]}))?;
    }
    let emitter = json!({"buffer":a.resource("emitter")});
    let emit = json!({"emitter":emitter,"capacity":capacity,"numerator":num,"denominator":den});
    let mut advance = json!({"emitter":emitter,"capacity":capacity,"initial_velocity":o.velocity,
        "initial_size":size,"lifetime":o.lifetime,"gravity":o.gravity.unwrap_or([0.,-9.81,0.]),"drag":o.drag});
    for (key, _) in columns {
        advance[key] = json!({"buffer":a.resource(key)});
    }
    let mut advance_source = String::new();
    match o.emitter {
        None | Some(Emitter::Point(_)) => {}
        Some(Emitter::Mesh(ParticleMesh { kind, node })) => {
            let surface = kind == ParticleMeshKind::Surface;
            advance_source.push_str(if surface {
                "#define PARTICLE_MESH\n#define PARTICLE_SURFACE\n"
            } else {
                "#define PARTICLE_MESH\n"
            });
            advance["mesh"] = json!({"geometry":node});
        }
    }
    let mut steps = vec!["emit"];
    if let Some(force) = o.force {
        ensure!(
            a.source.has_program(&force.program),
            "unknown force program {}",
            force.program
        );
        let mut inputs = force.inputs;
        ensure!(
            !inputs.keys().any(|k| k.starts_with("__vork_sim_")),
            "reserved force input prefix __vork_sim_"
        );
        a.add_json_buffer(
            "acceleration",
            &json!({"type":"vec3","dims":[capacity,1,1]}),
        )?;
        a.add_json_buffer(
            "force_status",
            &json!({"type":"u32","data":vec![u32::MAX;4]}),
        )?;
        for (alias, key) in [
            ("alive", "alive"),
            ("position", "position"),
            ("velocity", "velocity"),
            ("id", "id"),
            ("acceleration", "acceleration"),
            ("status", "force_status"),
        ] {
            inputs.insert(
                format!("__vork_sim_{alias}"),
                json!({"buffer":a.resource(key)}),
            );
        }
        a.add("programs","force",json!({"program":force.program,"sim_callback":"particle_force","schedule":"simulation","dispatch":capacity}))?;
        a.add(
            "materials",
            "force",
            json!({"program":a.resource("force"),"inputs":inputs}),
        )?;
        advance["acceleration"] = json!({"buffer":a.resource("acceleration")});
        advance_source.push_str("#define PARTICLE_FORCE\n");
        steps.push("force");
        state.extend(["acceleration", "force_status"]);
    }
    if let Some(c) = o.collider {
        ensure!(
            (vork_limits::MIN_OBJECT_ID..=vork_limits::MAX_OBJECT_ID).contains(&c.object),
            "give the static collider pass_index"
        );
        let response = match c.response.as_str() {
            "bounce" => 0,
            "stick" => 1,
            "die" => 2,
            _ => bail!("choose bounce, stick or die"),
        };
        let restitution = c.restitution.unwrap_or(0.5);
        ensure!(
            (0.0..=1.0).contains(&restitution),
            "give restitution between 0 and 1"
        );
        advance_source += &format!(
            "#define PARTICLE_COLLIDER {}u\n#define PARTICLE_RESPONSE {}\n",
            c.object, response
        );
        advance["restitution"] = json!(restitution);
        a.add_json_buffer("stuck", &json!({"type":"u32","dims":[capacity,1,1]}))?;
        state.push("stuck");
        advance["stuck"] = json!({"buffer":a.resource("stuck")});
    }
    advance_source.push_str(include_str!(
        "advance.slang"
    ));
    for (key, count, source, inputs) in [
        (
            "emit",
            1,
            include_str!("emit.slang"),
            emit,
        ),
        ("advance", capacity, advance_source.as_str(), advance),
    ] {
        a.add(
            "programs",
            key,
            json!({"source":source,"schedule":"simulation","dispatch":count}),
        )?;
        a.add(
            "materials",
            key,
            json!({"program":a.resource(key),"inputs":inputs}),
        )?;
    }
    let shape = o.shape.as_deref().unwrap_or("sphere");
    ensure!(shape == "sphere", "choose sphere or supply geometry");
    let instances = o.geometry.is_some();
    ensure!(
        o.geometry.is_none() || o.shape.is_none(),
        "choose shape or geometry"
    );
    let blocks = capacity.div_ceil(256);
    for (key, ty, count) in [
        ("blocks", "u32", blocks),
        ("page", "u32", capacity),
        ("count", "u32", 1),
        ("centres", "vec3", capacity),
        ("widths", "f32", capacity),
        ("ids", "u32", capacity),
        ("tint", "vec3", capacity),
        ("radiance", "f32", capacity),
        ("ages", "f32", capacity),
        ("temperatures", "f32", capacity),
        ("velocities", "vec3", capacity),
        ("scale", "vec3", capacity),
    ] {
        if (key == "scale" && !instances) || (key == "widths" && instances) {
            continue;
        }
        a.add_json_buffer(key, &json!({"type":ty,"dims":[count,1,1]}))?;
        state.push(key);
    }
    for (key, count, source, bindings) in [
        (
            "rank",
            blocks * 64,
            include_str!("../sparse/count.slang"),
            &[("support", "alive"), ("page", "page"), ("blocks", "blocks")][..],
        ),
        (
            "offsets",
            1,
            include_str!("../sparse/offsets.slang"),
            &[("required", "count"), ("blocks", "blocks")][..],
        ),
        (
            "publish",
            capacity,
            include_str!("publish.slang"),
            &[
                ("page", "page"),
                ("blocks", "blocks"),
                ("centres", "centres"),
                ("position", "position"),
                ("size", "size"),
                ("ids", "ids"),
                ("id", "id"),
                ("tint", "tint"),
                ("color", "color"),
                ("radiance", "radiance"),
                ("emission", "emission"),
                ("ages", "ages"),
                ("age", "age"),
                ("temperatures", "temperatures"),
                ("temperature", "temperature"),
                ("velocities", "velocities"),
                ("velocity", "velocity"),
            ][..],
        ),
    ] {
        let mut inputs = json!({});
        for &(alias, column) in bindings {
            inputs[alias] = json!({"buffer":a.resource(column)});
        }
        let mut shader = source.to_owned();
        if key == "publish" {
            let output = if instances { "scale" } else { "widths" };
            inputs[output] = json!({"buffer":a.resource(output)});
            if instances {
                shader = format!("#define PARTICLE_INSTANCES\n{source}");
            }
        }
        a.add(
            "programs",
            key,
            json!({"source":shader,"schedule":"simulation","dispatch":count}),
        )?;
        a.add(
            "materials",
            key,
            json!({"program":a.resource(key),"inputs":inputs}),
        )?;
    }
    a.add(
        "programs",
        "surface",
        json!({"source":include_str!("surface.slang")}),
    )?;
    a.add(
        "materials",
        "surface",
        json!({"program":a.resource("surface"),"inputs":{
        "tint":{"attribute":"tint"},"radiance":{"attribute":"radiance"}}}),
    )?;
    let mut attributes = json!({
        "tint": a.resource("tint"),
        "radiance": a.resource("radiance"),
        "age": a.resource("ages"),
        "temperature": a.resource("temperatures"),
        "velocity": a.resource("velocities"),
    });
    let mut node =
        json!({"type":"mesh","geometry":a.resource("points"),"materials":[a.resource("surface")]});
    if let Some(geometry) = o.geometry {
        ensure!(
            a.source.has_geometry(&geometry),
            "unknown particle geometry {geometry}"
        );
        node["geometry"] = geometry.into();
        attributes["TRANSLATION"] = json!(a.resource("centres"));
        attributes["SCALE"] = json!(a.resource("scale"));
        node["instances"] =
            json!({"attributes":attributes,"count":a.resource("count"),"ids":a.resource("ids")});
    } else {
        attributes["POSITION"] = json!(a.resource("centres"));
        a.add(
            "geometry",
            "points",
            json!({"topology":"points","attributes":attributes,
            "widths":a.resource("widths"),"ids":a.resource("ids"),"count":a.resource("count")}),
        )?;
    }
    a.add("nodes", "points", node)?;
    steps.push("advance");
    if let Some(source) = o.source {
        ensure!(
            a.source.has_program(&source.program),
            "unknown source program {}",
            source.program
        );
        let mut inputs = source.inputs;
        ensure!(
            !inputs.keys().any(|k| k.starts_with("__vork_sim_")),
            "reserved source input prefix __vork_sim_"
        );
        for (key, _) in columns {
            if key == "birth_tick" {
                continue;
            }
            inputs.insert(
                format!("__vork_sim_{key}"),
                json!({"buffer":a.resource(key)}),
            );
        }
        a.add_json_buffer(
            "source_status",
            &json!({"type":"u32","data":vec![u32::MAX;4]}),
        )?;
        inputs.insert(
            "__vork_sim_status".into(),
            json!({"buffer":a.resource("source_status")}),
        );
        a.add("programs","source",json!({"program":source.program,"sim_callback":"particle_source","schedule":"simulation","dispatch":capacity}))?;
        a.add(
            "materials",
            "source",
            json!({"program":a.resource("source"),"inputs":inputs}),
        )?;
        state.push("source_status");
        steps.push("source");
    }
    steps.extend(["rank", "offsets", "publish"]);
    a.append_schedule(
        options,
        &json!({"state":state,"init":["rank","offsets","publish"],"steps":steps}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_builder_refuses_removed_birth_and_display_options() {
        for retired in [
            json!({"position": [1, 2, 3]}),
            json!({"color": [1, 1, 1]}),
            json!({"colour": [1, 1, 1]}),
            json!({"temperature": 20}),
            json!({"emission": 1}),
            json!({"emitter": {"type": "box", "size": [1, 1, 1]}}),
            json!({"emitter": {"type": "sphere", "radius": 1}}),
            json!({"shape": "disc"}),
            json!({"normal": [0, 1, 0]}),
        ] {
            let mut options = json!({"name": "sparks", "rate": 1, "lifetime": 1});
            options
                .as_object_mut()
                .unwrap()
                .extend(retired.as_object().unwrap().clone());
            assert!(
                build(
                    "particles",
                    json!({"version": 2, "nodes": []}),
                    &options,
                    "sparks"
                )
                .is_err(),
                "accepted retired option {retired}"
            );
        }
    }

    #[test]
    fn particle_size_option_sets_initial_size_and_validates() -> Result<()> {
        let base = json!({"version": 2, "nodes": []});
        let default_reply = build(
            "particles",
            base.clone(),
            &json!({"name": "embers", "rate": 10, "lifetime": 1}),
            "embers",
        )?;
        assert_eq!(
            default_reply["scene"]["materials"]["embers_advance"]["inputs"]["initial_size"],
            json!(0.01_f32)
        );

        let sized_reply = build(
            "particles",
            base.clone(),
            &json!({"name": "embers", "rate": 10, "lifetime": 1, "size": 0.025}),
            "embers",
        )?;
        assert_eq!(
            sized_reply["scene"]["materials"]["embers_advance"]["inputs"]["initial_size"],
            json!(0.025_f32)
        );
        assert_eq!(
            sized_reply["scene"]["simulation"]["solvers"][0]["options"]["size"],
            json!(0.025)
        );

        for invalid in [json!(0), json!(-0.01), json!(3e38)] {
            let error = build(
                "particles",
                base.clone(),
                &json!({"name": "embers", "rate": 10, "lifetime": 1, "size": invalid}),
                "embers",
            )
            .expect_err("accepted invalid size");
            assert!(
                format!("{error:#}").contains("give positive finite size"),
                "{error:#}"
            );
        }

        let with_program = json!({
            "version": 2,
            "programs": {"spawn": {"source": "import sim; public struct Inputs {}; export public ParticleBirth source(Point p, Inputs i) { ParticleBirth b; b.active = true; return b; }"}},
            "nodes": []
        });
        let conflict = build(
            "particles",
            with_program,
            &json!({"name": "embers", "rate": 10, "lifetime": 1, "size": 0.008, "source": {"program": "spawn"}}),
            "embers",
        )
        .expect_err("accepted size alongside source");
        assert!(
            format!("{conflict:#}").contains("choose size or source"),
            "{conflict:#}"
        );
        Ok(())
    }

    #[test]
    fn particles_expand_to_seekable_scene_columns() -> Result<()> {
        let options = json!({"name":"sparks","rate":3,"lifetime":1,"dt":"1/4"});
        let reply = build(
            "particles",
            json!({"version":2,"nodes":[]}),
            &options,
            "sparks",
        )?;
        let bytes = serde_json::to_vec(&reply["scene"])?;
        let scene = Scene::from_json_for_export(&bytes, &bytes, None)?;
        let sim = scene.simulation.as_ref().unwrap();
        let part = regenerate(
            &sim.solvers[0],
            &scene,
            &|_| bail!("unexpected file access"),
            std::path::Path::new("."),
        )?;
        assert_eq!(part.steps, sim.steps);
        assert_eq!(part.state, sim.state);
        assert_eq!(part.buffers["sparks_position"].dims, Some([4, 1, 1]));
        let attrs = &reply["scene"]["geometry"]["sparks_points"]["attributes"];
        assert_eq!(attrs["age"], "sparks_ages");
        assert_eq!(attrs["temperature"], "sparks_temperatures");
        assert_eq!(attrs["velocity"], "sparks_velocities");
        Ok(())
    }
}
