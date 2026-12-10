mod tests {
    use super::*;
    use serde_json::{Value, json};
    use vork_scene::libraries::rigid_receipt as layout;

    fn scene(programs: Value, options: Value) -> Result<Value> {
        let request = json!({"scene":{"version":2,"programs":programs,"nodes":[{"type":"camera","name":"camera"}]},
            "options":options});
        Ok(vork_std::sim::evaluate("smoke", &request.to_string())?["scene"].clone())
    }

    #[test]
    #[ignore = "requires Vulkan and pinned Slang"]
    fn plume_sources_sample_scalar_centres_and_mac_faces() -> Result<()> {
        let r = Renderer::new()?;
        let center = json!([11.5, 3.5, 3.5]);
        let sphere = |field: &str, op: &str, value: Value| json!({
            "shape":"sphere","center":center,"radius":1.0,
            "field":field,"operation":op,"value":value
        });
        let mut velocity = sphere("velocity","blend_to_target",json!([-2,0,0]));
        velocity["blend_rate"] = json!(4);
        let mut value = scene(json!({}),json!({
            "name":"gas","dt":0.125,"domain":{"center":[12,4,4],"size":[8,8,8],"voxel_size":1},
            "sources":[sphere("density","maximum",json!(2)),sphere("density","add",json!(4)),
                sphere("temperature","add",json!(80)),velocity],
            "buoyancy":0.02,"cooling_rate":2,
            "shaping":{"turbulence":{"amplitude":0.8,"swirl_size":4,"threshold_field":"density","threshold":1}}
        }))?;
        // Observe the provisional MAC velocity before projection reuses its column.
        // Leave the committed velocity at zero to isolate the two successive source steps.
        value["simulation"].as_object_mut().unwrap().remove("solvers");
        let steps=value["simulation"]["steps"].as_array_mut().unwrap();
        let end=steps.iter().position(|p|p=="gas_forces").unwrap()+1;
        let omitted=steps.split_off(end);
        value["simulation"]["repeats"][0]["end"]=json!(end);
        for pass in omitted {
            if !value["simulation"]["init"].as_array().unwrap().contains(&pass) {
                for table in ["programs","materials"] {
                    value[table].as_object_mut().unwrap().remove(pass.as_str().unwrap());
                }
            }
        }
        let frames=sample_columns(&r,&value,&[1,2],constants::SCENE_BUFFER_PAGE_BYTES,
            &["gas_density","gas_temperature","gas_velocity_centred"])?;
        let id=3+8*(3+8*3);
        let word=|tick:usize,field:usize,index:usize| f32::from_bits(frames[tick][field][index]);
        let close=|a:f32,b:f32| assert!((a-b).abs()<2e-5,"{a} vs {b}");
        close(word(0,0,id),2.5);
        close(word(0,0,id+1),0.);
        close(word(1,0,id),3.);
        close(word(1,1,id),10.*(-0.25f32).exp()+10.);
        // At the two X faces (x=11 and x=12, both distance 0.5 from the sphere
        // centre), the blend_to_target velocity source applies identically, plus
        // divergence-free curl turbulence (|dt * f_turb.x| <= 0.125 * 0.8 * sqrt(3)).
        let left=word(0,2,3*id);
        let right=word(0,2,3*(id+1));
        let target=-2.*(1.-(-0.25f32).exp());
        for face_vx in [left, right] {
            assert!((face_vx - target).abs() <= 0.18, "{face_vx} vs {target}");
        }
        close(word(0,2,3*(id+2)),0.);
        // The Y face sees 1.25 density (-0.5*d) and 5 excess K (0.02*T), plus
        // curl turbulence: dt*(0.02*5 - 0.5*1.25) = -0.065625 +/- curl.
        let lift=word(0,2,3*id+1);
        assert!((-0.25..0.12).contains(&lift),"{lift}");
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan and pinned Slang"]
    fn plume_surface_region_emits_hollow_shell_and_dt_consistent_directional_jet() -> Result<()> {
        let r = Renderer::new()?;
        let run_dt = |dt: f32| -> Result<(f32, f32, f32, f32, f32, f32)> {
            let mut value = scene(json!({}), json!({
                "name": "gas", "dt": dt,
                "domain": {"center": [4, 4, 4], "size": [8, 8, 8], "voxel_size": 1},
                "buoyancy": 0, "cooling_rate": 0,
                "sources": [
                    {"shape": "sphere", "center": [4.5, 4.5, 4.5], "radius": 2.0, "region": "surface",
                     "field": "density", "operation": "maximum", "value": 2.0},
                    {"shape": "sphere", "center": [4.0, 4.5, 4.5], "radius": 6.0, "region": "volume",
                     "field": "velocity", "operation": "add", "value": [0, 0, 16]},
                    {"shape": "sphere", "center": [4.0, 4.5, 4.5], "radius": 2.0, "region": "surface",
                     "field": "velocity", "operation": "maximum", "value": [4, 0, 0]}
                ]
            }))?;
            value["simulation"].as_object_mut().unwrap().remove("solvers");
            let steps = value["simulation"]["steps"].as_array_mut().unwrap();
            let end = steps.iter().position(|p| p == "gas_forces").unwrap() + 1;
            let omitted = steps.split_off(end);
            value["simulation"]["repeats"][0]["end"] = json!(end);
            for pass in omitted {
                if !value["simulation"]["init"].as_array().unwrap().contains(&pass) {
                    for table in ["programs", "materials"] {
                        value[table].as_object_mut().unwrap().remove(pass.as_str().unwrap());
                    }
                }
            }
            let frames = sample_columns(&r, &value, &[1], constants::SCENE_BUFFER_PAGE_BYTES,
                &["gas_density", "gas_velocity_centred"])?;
            let cell = |x: usize, y: usize, z: usize| x + 8 * (y + 8 * z);
            let d = |x: usize, y: usize, z: usize| f32::from_bits(frames[0][0][cell(x, y, z)]);
            let v = |x: usize, y: usize, z: usize, a: usize| f32::from_bits(frames[0][1][3 * cell(x, y, z) + a]);
            Ok((d(4, 4, 4), d(6, 4, 4), d(7, 4, 4), v(4, 4, 4, 0), v(6, 4, 4, 0), v(4, 4, 6, 2)))
        };
        let (d_in, d_shell, d_out, vx_in, vx_shell, vz_shell) = run_dt(0.125)?;
        let close = |a: f32, b: f32| assert!((a - b).abs() < 2e-5, "{a} vs {b}");
        close(d_in, 0.0);
        close(d_shell, 2.0);
        close(d_out, 0.0);
        close(vx_in, 0.0);
        // On shell face (6.0, 4.5, 4.5): w=1, weight = min(1, 0.125 * 4 / 2) = 0.25 -> vx = 1.0.
        close(vx_shell, 1.0);
        // Transverse z-face (4.5, 4.5, 6.0) is untouched by the x-jet; only the volume add acts.
        let r_z = ((0.5_f32).hypot(1.5)) / 6.0;
        let w_vol = 1.0 - r_z * r_z * (3.0 - 2.0 * r_z);
        close(vz_shell, 0.125 * w_vol * 16.0);
        // Halving dt halves per-substep jet impulse so momentum per second stays constant.
        let (_, _, _, _, vx_half, _) = run_dt(0.0625)?;
        close(vx_half, 0.5);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan and pinned Slang"]
    fn plume_projection_respects_each_physical_wall() -> Result<()> {
        let r = Renderer::new()?;
        for reverse in [false,true] {
            let mut boundary=json!({});
            for (axis, name) in ["x","y","z"].iter().enumerate() {
                let closed_low=(axis==1)^reverse;
                boundary[format!("{name}_min")]=json!(if closed_low {"closed"} else {"open"});
                boundary[format!("{name}_max")]=json!(if closed_low {"open"} else {"closed"});
            }
            let value=scene(json!({}),json!({"name":"gas","dt":0.125,"boundary":boundary,
                "domain":{"center":[4,4,4],"size":[8,8,8],"voxel_size":1},
                "sources":[{"shape":"sphere","center":[4,4,4],"radius":12,"field":"velocity",
                            "operation":"add","value":[1,1,1]}]}))?;
            let frames=sample_columns(&r,&value,&[1],constants::SCENE_BUFFER_PAGE_BYTES,
                &["gas_velocity","gas_high"])?;
            for axis in 0..3 {
                let mut coord=[4usize;3];
                coord[axis]=0;
                let id=coord[0]+8*(coord[1]+8*coord[2]);
                let low=f32::from_bits(frames[0][0][3*id+axis]);
                let high=f32::from_bits(frames[0][1][64*axis+36]);
                let (wall,outlet)=if (axis==1)^reverse {(low,high)} else {(high,low)};
                assert_eq!(wall,0.);
                assert!(outlet.abs()>1e-4,"axis {axis}, reverse {reverse}: {outlet}");
            }
        }
        Ok(())
    }

    #[test]
    fn failed_status_map_reports_the_callback() {
        let notices = crate::warnings::Collector::quiet();
        let _guard = notices.enter();
        report_map_error(
            wgpu::BufferAsyncError, "gas_modifier", "law", Kind::Callback(v2::SimCallback::named("smoke_modifier").unwrap()),
        );
        let warnings = notices.snapshot();
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, "smoke_diagnostic_readback_failed");
        assert_eq!(warnings[0].requested["program"], "law");
        assert!(
            warnings[0]
                .dropped
                .contains(&wgpu::BufferAsyncError.to_string())
        );
    }

    #[test]
    fn failed_ccd_status_map_reports_the_occurrence() {
        let notices = crate::warnings::Collector::quiet();
        let _guard = notices.enter();
        report_map_error(
            wgpu::BufferAsyncError, "boxes_finish", "rigid_clock", Kind::Receipt(v2::SimReceipt::named("rigid").unwrap()),
        );
        let warnings = notices.snapshot();
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, "rigid_diagnostic_readback_failed");
        assert_eq!(warnings[0].requested["occurrence"], "boxes_finish");
        assert_eq!(warnings[0].requested["status"], "ccd_status");
        assert_eq!(warnings[0].requested.get("tick"), Some(&Value::Null));
        assert!(warnings[0].dropped.contains(&wgpu::BufferAsyncError.to_string()));
    }

    #[test]
    fn modifier_rejects_two_outputs_bound_to_one_buffer() -> Result<()> {
        let mut value = scene(
            json!({"law":{"source":"import sim; public struct Inputs {}; public SmokeValues modifier(Cell c, SmokeRate r, Inputs i){return {1.,2.,3.};}"}}),
            json!({"name":"gas","modifier":{"program":"law"}}),
        )?;
        let materials = value["materials"].as_object_mut().unwrap();
        let mut modifier = materials.remove("gas_modifier").unwrap();
        modifier["inputs"]["__vork_sim_temperature"] =
            modifier["inputs"]["__vork_sim_density"].clone();
        materials.insert("edited_modifier".into(), modifier);
        let error = v2::Scene::from_json(&serde_json::to_vec(&value)?)
            .err()
            .context("accepted two modifier outputs bound to one buffer")?;
        let diagnostic = format!("{error:#}");
        for name in ["edited_modifier", "gas_density", "__vork_sim_density", "__vork_sim_temperature"] {
            assert!(diagnostic.contains(name), "{diagnostic}");
        }
        Ok(())
    }

    #[test]
    fn modifier_rejects_live_output_as_feed() -> Result<()> {
        let mut value = scene(
            json!({"law":{"source":"import sim; public struct Inputs {}; public SmokeValues modifier(Cell c, SmokeRate r, Inputs i){return {feed_load(0),0.,0.};}"}}),
            json!({"name":"gas","modifier":{"program":"law"}}),
        )?;
        value["materials"]["gas_modifier"]["inputs"]["feed"] = json!({"buffer":"gas_density"});
        let error = v2::Scene::from_json(&serde_json::to_vec(&value)?)
            .err()
            .context("accepted an alias of a live solver output")?;
        assert!(
            format!("{error:#}").contains("callback input feed reads buffer gas_density"),
            "{error:#}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn stock_injection_follows_translated_domain_in_both_schedules() -> Result<()> {
        let r = Renderer::new()?;
        let programs = json!({"zero":{"source":"import sim; public struct Inputs {}; public SmokeRate source(Cell c, Inputs i){return {0.,0.,0.};}"}});
        let mut reference: Option<Vec<Vec<u32>>> = None;
        for origin in [[-0.5_f64, 0., -0.5], [9.5, 2., -4.5]] {
            let center = [origin[0] + 0.5, origin[1] + 0.5, origin[2] + 0.5];
            let inlet = [origin[0] + 0.375, origin[1] + 0.375, origin[2] + 0.375];
            let spheres = vec![
                json!({"shape":"sphere","center":inlet,"radius":0.4,"field":"density","operation":"add","value":1}),
                json!({"shape":"sphere","center":inlet,"radius":0.4,"field":"temperature","operation":"add","value":600}),
                json!({"shape":"sphere","center":inlet,"radius":0.4,"field":"fuel","operation":"add","value":1}),
            ];
            let mut with_cb = spheres.clone();
            with_cb.push(json!({"program":"zero"}));
            for sources in [json!(spheres), json!(with_cb)] {
                let value = scene(
                    programs.clone(),
                    json!({"name":"gas","boundary":"closed","domain":{"center":center,"voxel_size":0.25,"size":[1,1,1]},
                    "sources":sources,"buoyancy":0}),
                )?;
                let replay = samples(&r, &value, &[1, 2, 1], 4096)?;
                let fields = &replay[0];
                assert_fields_close(fields, &replay[2]);
                assert!(fields[0].iter().any(|&v| f32::from_bits(v) > 0.001));
                if let Some(expected) = &reference {
                    assert_fields_close(&fields[..3], expected);
                } else {
                    reference = Some(fields[..3].to_vec());
                }
            }
        }
        Ok(())
    }

    fn samples(
        r: &Renderer,
        value: &Value,
        ticks: &[u32],
        page_bytes: usize,
    ) -> Result<Vec<Vec<Vec<u32>>>> {
        let dims: [usize; 3] = serde_json::from_value(value["buffers"]["gas_shape"]["data"][0].clone())?;
        let columns = ["gas_density", "gas_temperature", "gas_fuel", "gas_velocity", "gas_page"];
        let mut frames = sample_columns(r, value, ticks, page_bytes, &columns)?;
        for fields in &mut frames {
            let page = fields.pop().context("missing tile directory")?;
            for (field, width) in fields.iter_mut().zip([1, 1, 1, 3]) {
                let mut logical = Vec::with_capacity(dims.iter().product::<usize>() * width);
                for z in 0..dims[2] {
                    for y in 0..dims[1] {
                        for x in 0..dims[0] {
                            let key = x / 8 + dims[0].div_ceil(8) * (y / 8 + dims[1].div_ceil(8) * (z / 8));
                            let row = page[key];
                            if row == u32::MAX {
                                logical.resize(logical.len() + width, 0);
                            } else {
                                let offset = (512 * row as usize + x % 8 + 8 * (y % 8) + 64 * (z % 8)) * width;
                                logical.extend_from_slice(&field[offset..offset + width]);
                            }
                        }
                    }
                }
                *field = logical;
            }
        }
        Ok(frames)
    }

    fn sample_columns(
        r: &Renderer, value: &Value, ticks: &[u32], page_bytes: usize, columns: &[&str],
    ) -> Result<Vec<Vec<Vec<u32>>>> {
        sample_requests(r, value, page_bytes, columns, false, |sim| ticks.iter().map(|tick|
            vork_time::Request::Tick(*tick, sim.t0.clone(), sim.dt.clone())).collect())
    }

    fn sample_requests(
        r: &Renderer, value: &Value, page_bytes: usize, columns: &[&str], submit: bool,
        requests: impl FnOnce(&v2::Simulation) -> Vec<vork_time::Request>,
    ) -> Result<Vec<Vec<Vec<u32>>>> {
        let bytes = serde_json::to_vec(value)?;
        let scene = v2::Scene::from_json(&bytes)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let mut seed = ProgramBuffers::prepare_seed(r, &scene, &decoded, page_bytes, r.device.features())?;
        let (prepared, pages) = admit_seed(r, &scene, base, &mut seed, &[], &Default::default(), |seed| seed.reserve(r))?;
        let attrs = seed.install(pages);
        let compute = Compute::install(r, &scene, base, Some(&attrs), &prepared, None, &[], &[], &[],
            vork_time::Time::integer(24), 2., None, None, None, &[], &Default::default())?.unwrap();
        let mut cursor = compute.cursor.lock().unwrap();
        let sim = scene.simulation.as_ref().unwrap();
        let scratch = scene.attempt_scratch()?;
        if submit {
            let mut executor = SubmissionExecutor::new(None);
            executor.pacing.first = 1;
            executor.pacing.limit = 1;
            cursor.executor = Some(executor);
        }
        let mut cuts = 0;
        let samples = requests(sim).into_iter()
            .map(|request| {
                let mut encoder = r.device.create_command_encoder(&Default::default());
                if submit {
                    compute.advance_with(&mut encoder, &mut cursor, request, |encoder| {
                        let next = r.device.create_command_encoder(&Default::default());
                        crate::command_finish::Segments::submit(&r.queue, std::mem::replace(encoder,next));
                        cuts += 1;
                    })?;
                } else {
                    compute.advance(&mut encoder, &mut cursor, request)?;
                }
                r.queue.submit([encoder.finish()]);
                columns.iter()
                    .map(|field| {
                        if sim.state.iter().any(|name| name == field) && !scratch.contains(*field) {
                            let mut values = Vec::new();
                            for (page, offset, bytes) in compute.committed_column(&cursor, field)? {
                                values.extend(read_words(r, page, offset, (bytes / 4) as usize)?);
                            }
                            return Ok(values);
                        }
                        let binding = &attrs.bindings[*field];
                        let mut values = Vec::new();
                        for span in &binding.spans {
                            let range = (span.page as usize, u64::from(span.offset) * 4,
                                         u64::from(span.count) * u64::from(binding.width) * 4);
                            let (buffer, offset, bytes) = cursor.contact_storage.range(&attrs.storage, range);
                            values.extend(read_words(r, buffer, offset, (bytes / 4) as usize)?);
                        }
                        Ok(values)
                    })
                    .collect()
            })
            .collect::<Result<_>>()?;
        if submit { assert!(cuts > 1, "replay must cross physical submission boundaries"); }
        Ok(samples)
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rejected_smoke_advection_overwrites_trial_outputs_with_committed_state() -> Result<()> {
        let r = Renderer::new()?;
        let zero = "import sim; public struct Inputs {}; public float3 force(Cell c, Inputs i){return float3(0.);}";
        let mut value = scene(json!({"zero":{"source":zero}}),json!({"name":"gas","boundary":"open",
            "dt":1,"domain":{"center":[4,4,4],"size":[8,8,8],"voxel_size":1},
            "sources":[],"force":{"program":"zero"}}))?;
        value["simulation"].as_object_mut().unwrap().remove("solvers");
        // Seed spatially varying committed state (so any displaced transport shifts
        // the centre values) and sentinel stale values in every trial scratch column.
        value["programs"]["seed"] = json!({"schedule":"simulation","dispatch":512,
            "source": r#"struct Inputs {};
void compute(ComputeContext c, Inputs i) {
    uint id = c.id.x;
    float x = float(id & 7u);
    v_store(id, float3(2. + 0.1 * x, 0., 0.));
    d_store(id, 1. + x);
    t_store(id, 10. + x);
    fuel_store(id, 0.5 + 0.25 * x);
    rest0_store(id, float3(0.25 + 0.1 * x, 0.5, 0.75));
    rest1_store(id, float3(0.125 + 0.1 * x, 0.375, 0.625));
    q_hat_store(id, float3(-77., -76., -75.));
    v_hat_store(id, float3(-99., -98., -97.));
    rest0_1_store(id, float3(-11., -12., -13.));
    rest1_1_store(id, float3(-21., -22., -23.));
    d1_store(id, -55.);
    t1_store(id, -44.);
    fuel1_store(id, -33.);
    v1_store(id, float3(-88., -87., -86.));
    if (id < 192u) {
        high_store(id, 3.5);
        high1_store(id, -66.);
    }
}"#});
        value["materials"]["seed"] = json!({"program":"seed","inputs":{
            "v":{"buffer":"gas_velocity"},
            "d":{"buffer":"gas_density"},
            "t":{"buffer":"gas_temperature"},
            "fuel":{"buffer":"gas_fuel"},
            "rest0":{"buffer":"gas_rest0"},
            "rest1":{"buffer":"gas_rest1"},
            "q_hat":{"buffer":"gas_v2"},
            "v_hat":{"buffer":"gas_v_hat"},
            "rest0_1":{"buffer":"gas_rest0_1"},
            "rest1_1":{"buffer":"gas_rest1_1"},
            "d1":{"buffer":"gas_d1"},
            "t1":{"buffer":"gas_t1"},
            "fuel1":{"buffer":"gas_fuel1"},
            "v1":{"buffer":"gas_v1"},
            "high":{"buffer":"gas_high"},
            "high1":{"buffer":"gas_high1"}
        }});
        // Isolate one rejected advection + correction trial without automatic retry.
        // Rejected cells must skip displaced transport AND overwrite every trial
        // output with unmoved committed state so aliased scratch never leaks.
        value["simulation"]["init"].as_array_mut().unwrap().push(json!("seed"));
        value["simulation"]["steps"] = json!(["gas_advect", "gas_advect_correct"]);
        let init = value["simulation"]["init"].as_array().unwrap().clone();
        let unused: Vec<_> = value["programs"].as_object().unwrap().iter()
            .filter(|(name, program)| program["schedule"] == "simulation"
                && !init.iter().any(|pass| pass.as_str() == Some(name.as_str())))
            .map(|(name, _)| name.clone()).collect();
        for name in unused {
            value["programs"].as_object_mut().unwrap().remove(&name);
            value["materials"].as_object_mut().unwrap().remove(&name);
        }
        let repeat = &mut value["simulation"]["repeats"][0];
        repeat["end"] = json!(2);
        repeat.as_object_mut().unwrap().remove("substeps");
        let fields = sample_columns(&r, &value, &[1], 65536, &[
            "gas_substeps", "gas_v_hat", "gas_v2", "gas_v1",
            "gas_d1", "gas_t1", "gas_fuel1",
            "gas_rest0_1", "gas_rest1_1", "gas_rest0", "gas_rest1", "gas_high1",
        ])?;
        assert!(fields[0][0][0] >= 4, "expected CFL subdivision request >= 4, got {}", fields[0][0][0]);
        let centre = 4 + 8 * (4 + 8 * 4);
        let vec3_at = |col: usize| [
            f32::from_bits(fields[0][col][3 * centre]),
            f32::from_bits(fields[0][col][3 * centre + 1]),
            f32::from_bits(fields[0][col][3 * centre + 2]),
        ];
        let assert_vec3 = |label: &str, actual: [f32; 3], expected: [f32; 3]| {
            for a in 0..3 {
                assert!(
                    (actual[a] - expected[a]).abs() < 1e-6,
                    "{label}[{a}] = {}, expected {}",
                    actual[a], expected[a]
                );
            }
        };
        assert_vec3("gas_v_hat", vec3_at(1), [2.4, 0.0, 0.0]);
        assert_vec3("gas_v2(q_hat)", vec3_at(2), [5.0, 14.0, 1.5]);
        assert_vec3("gas_v1", vec3_at(3), [2.4, 0.0, 0.0]);
        for (col, label, expected) in [(4, "gas_d1", 5.0_f32), (5, "gas_t1", 14.0), (6, "gas_fuel1", 1.5)] {
            let actual = f32::from_bits(fields[0][col][centre]);
            assert!((actual - expected).abs() < 1e-6, "{label} = {actual}, expected {expected}");
        }
        assert_vec3("gas_rest0_1", vec3_at(7), [0.65, 0.5, 0.75]);
        assert_vec3("gas_rest1_1", vec3_at(8), [0.525, 0.375, 0.625]);
        assert_vec3("gas_rest0", vec3_at(9), [0.65, 0.5, 0.75]);
        assert_vec3("gas_rest1", vec3_at(10), [0.525, 0.375, 0.625]);
        let x_high_slot = 4 + 8 * 4;
        let high1 = f32::from_bits(fields[0][11][x_high_slot]);
        assert!((high1 - 3.5).abs() < 1e-6, "gas_high1[{x_high_slot}] = {high1}, expected 3.5");
        Ok(())
    }

    fn moving_wall_request() -> Value {
        json!({"options":{"name":"gas","dt":1,"boundary":"open",
            "domain":{"center":[0,0,0],"size":[1,1,1],"voxel_size":0.125},
            "sources":[],"buoyancy":0,"collider":["wall"]},
            "scene":{"version":2,"nodes":[{"type":"camera","name":"cam"},{"type":"mesh","name":"wall","geometry":"wall"}],
                "geometry":{"wall":{"attributes":{"POSITION":{"type":"vec3","data":[
                    [-0.2,-0.3,-0.2],[0.2,-0.3,-0.2],[0,-0.3,0.3],[0,0.3,0]]},
                    "NORMAL":{"type":"vec3","data":[[0,1,0],[0,1,0],[0,1,0],[0,1,0]]}},
                    "indices":{"type":"u32","data":[0,1,2,0,3,1,1,3,2,2,3,0]}}},
                "animation":[{"tracks":[{"path":["nodes","wall","translation"],"keys":[[0,[-1,0,0]],[1,[1,0,0]]]}]}]}})
    }

    fn wall_field(r: &Renderer, request: &Value, tick: u32, field: &str) -> Result<Vec<u32>> {
        let value = vork_std::sim::evaluate("smoke",&request.to_string())?;
        wall_scene_field(r, &value["scene"], tick, field)
    }

    fn wall_scene_field(r: &Renderer, scene: &Value, tick: u32, field: &str) -> Result<Vec<u32>> {
        Ok(wall_scene_fields(r, scene, &[tick], &[field])?.remove(0).remove(0))
    }

    fn wall_scene_fields(r: &Renderer, scene: &Value, ticks: &[u32], fields: &[&str]) -> Result<Vec<Vec<Vec<u32>>>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("wall.json");
        std::fs::write(&path, serde_json::to_vec(scene)?)?;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let scene = crate::load_with_settings_in(&path, settings, None, &Default::default())?;
        let sim = scene.simulation.as_ref().unwrap();
        let start = sim.t0.clone();
        let step = sim.dt.clone();
        let installed = r.install(scene, std::path::Path::new("."))?;
        let compute = installed.compute.as_ref().unwrap();
        let mut cursor = compute.cursor.lock().unwrap();
        ticks.iter().map(|&tick| {
            let mut encoder = r.device.create_command_encoder(&Default::default());
            let time = vork_time::Request::Tick(tick, start.clone(), step.clone());
            compute.advance_submitting(&mut encoder, &mut cursor, time, true)?;
            r.wait(Some(r.queue.submit([encoder.finish()])))?;
            fields.iter().map(|field| {
                let mut words = Vec::new();
                for (page, offset, bytes) in compute.committed_column(&cursor, field)? {
                    words.extend(read_words(r, page, offset, (bytes / 4) as usize)?);
                }
                Ok(words)
            }).collect()
        }).collect()
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn fixed_wall_union_preserves_internal_and_exterior_face_coverage() -> Result<()> {
        let r = Renderer::new()?;
        for (second_y, expected) in [(0.03125, 0.5), (0.09375, 1.0)] {
            let mut request = moving_wall_request();
            request["scene"]["animation"] = json!([]);
            request["scene"]["geometry"]["wall"] = json!({"std":"box","size":[2.,0.0625,0.25]});
            request["scene"]["nodes"][1]["translation"] = json!([0.,0.03125,0.0625]);
            request["scene"]["nodes"].as_array_mut().unwrap().push(json!({
                "type":"mesh","name":"second","geometry":"wall","translation":[0.,second_y,0.0625]}));
            request["options"]["collider"] = json!(["wall","second"]);
            for (field, x) in [("gas_covered",4), ("gas_covered_high",7)] {
                let result = wall_field(&r, &request, 1, field)?;
                let area = f32::from_bits(result[3*(x+8*(4+8*4))]);
                assert!((area-expected).abs()<1e-5, "{field}: {area} expected {expected}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn held_wall_union_uses_the_pose_during_the_tick() -> Result<()> {
        let _experimental = v2::experimental::override_for_test(true);
        let renderer = Renderer::new()?;
        let mut request = moving_wall_request();
        request["scene"]["geometry"] = json!({
            "wide":{"std":"box","size":[2.,0.0625,0.25]},
            "narrow":{"std":"box","size":[1.5,0.0625,0.25]}
        });
        request["scene"]["materials"]["blue"] = json!({"inputs":{"base_color":[0,0,1]}});
        request["scene"]["nodes"][1] = json!({"type":"mesh","name":"wall","geometry":"wide"});
        request["scene"]["nodes"].as_array_mut().unwrap().push(json!({
            "type":"mesh","name":"other","geometry":"narrow","materials":["blue"]
        }));
        request["options"]["collider"] = json!(["wall","other"]);
        for (other_y, expected) in [(0.03125, 0.5), (0.09375, 1.0)] {
            let tracks: Vec<_> = [("wall", 0.03125), ("other", other_y)].into_iter()
                .map(|(name,y)| json!({"path":["nodes",name,"translation"],"interpolation":"STEP",
                    "keys":[[0,[0,y,0.0625]],[2,[0,0.25,0.0625]]]})).collect();
            request["scene"]["animation"] = json!([{"tracks":tracks}]);
            let field = wall_field(&renderer, &request, 1, "gas_covered")?;
            let covered = f32::from_bits(field[3 * (4 + 8 * (4 + 8 * 4))]);
            assert!((covered - expected).abs() < 1e-5, "held walls at {other_y}: {covered}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn fixed_wall_union_splits_crossing_slice_edges_and_preserves_thin_strips() -> Result<()> {
        let renderer = Renderer::new()?;
        for height in [0.125, 0.125 / 256.] {
            let mut request = moving_wall_request();
            request["scene"]["animation"] = json!([]);
            for (name, reversed) in [("wall", false), ("other", true)] {
                // Two triangular prisms. Across the face their union has height
                // h * max(u,1-u), whose mean on the unit interval is 3h/4.
                let mut points = Vec::new();
                for x in [-1., 1.] {
                    for (y,z) in [(0.,0.), (0.125,0.), (0.125,height)] {
                        points.push([x, if reversed {0.125-y} else {y}, z]);
                    }
                }
                request["scene"]["geometry"][name] = json!({"attributes":{
                    "POSITION":{"type":"vec3","data":points},
                    "NORMAL":{"type":"vec3","data":vec![[1,0,0];6]}},
                    "indices":{"type":"u32","data":[0,2,1,3,4,5,0,1,4,0,4,3,1,2,5,1,5,4,2,0,3,2,3,5]}});
            }
            request["scene"]["nodes"].as_array_mut().unwrap().push(json!({
                "type":"mesh","name":"other","geometry":"other"}));
            request["options"]["collider"] = json!(["wall","other"]);
            let covered = wall_field(&renderer, &request, 1, "gas_covered")?;
            let area = f32::from_bits(covered[3*(4+8*(4+8*4))]);
            let expected = 0.75 * height as f32 / 0.125;
            assert!((area-expected).abs()<1e-6, "{height}: {area} expected {expected}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn fixed_wall_union_reports_dense_slice() -> Result<()> {
        let _experimental = v2::experimental::override_for_test(true);
        let renderer = Renderer::new()?;
        let mut request = moving_wall_request();
        request["scene"]["animation"] = json!([]);
        let mesh = &mut request["scene"]["geometry"]["wall"];
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        // Disjoint parallel strips inside one face of one collider. The other
        // collider is far away, so its hierarchy contributes no slice edges.
        for strip in 0..40 {
            let base = positions.len() as u32;
            for v in 0..8 {
                positions.push([if v & 1 == 0 { -0.04 } else { 0.04 },
                    if v & 2 == 0 { 0.01 } else { 0.12 },
                    (2 * strip + ((v >> 2) & 1)) as f32 / 1024.]);
            }
            indices.extend([0,4,6,0,6,2,1,3,7,1,7,5,0,1,5,0,5,4,
                2,6,7,2,7,3,0,2,3,0,3,1,4,5,7,4,7,6].map(|v| base + v));
        }
        mesh["attributes"]["NORMAL"]["data"] = json!(vec![[1,0,0];positions.len()]);
        mesh["attributes"]["POSITION"]["data"] = json!(positions);
        mesh["indices"]["data"] = json!(indices);
        request["scene"]["geometry"]["remote"] = json!({"std":"box"});
        request["scene"]["nodes"].as_array_mut().unwrap().push(json!({
            "type":"mesh","name":"remote","geometry":"remote","translation":[4,4,4]}));
        request["options"]["collider"] = json!(["wall","remote"]);
        let error = wall_field(&renderer, &request, 1, "gas_covered").expect_err("dense slice committed");
        let message = format!("{error:#}");
        assert!(message.contains("stationary collider face") && message.contains("(4)"), "{message}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn nested_wall_shells_use_nonzero_winding_throughout_the_domain() -> Result<()> {
        let r = Renderer::new()?;
        for cavity in [false, true] {
            let mut request = moving_wall_request();
            request["scene"]["animation"] = json!([]);
            let mesh = &mut request["scene"]["geometry"]["wall"];
            let mut positions = Vec::new();
            let mut indices = Vec::new();
            for (shell, extent) in [8., 4.].into_iter().enumerate() {
                for v in 0..8 {
                    positions.push(std::array::from_fn::<_,3,_>(|i| if v & (1<<i) == 0 { -extent } else { extent }));
                }
                for mut tri in [[0,4,6],[0,6,2],[1,3,7],[1,7,5],[0,1,5],[0,5,4],
                                [2,6,7],[2,7,3],[0,2,3],[0,3,1],[4,5,7],[4,7,6]] {
                    if shell == 1 && cavity { tri.swap(0,1); }
                    indices.extend(tri.map(|i| i + 8*shell));
                }
            }
            mesh["attributes"]["POSITION"]["data"] = json!(positions);
            mesh["attributes"]["NORMAL"]["data"] = json!(vec![[1,0,0];16]);
            mesh["indices"]["data"] = json!(indices);
            let mask = wall_field(&r, &request, 0, "gas_collider_0_mask")?;
            assert_eq!(mask[0] != 0, !cavity);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn unsupported_collider_motion_names_the_procedural_wall() -> Result<()> {
        let r = Renderer::new()?;
        for (clock, track, allowed) in [
            ("ctx.time", None, false),
            ("i.phase", Some(json!({"path":["materials","warp","inputs","phase"],"keys":[[0,0],[1,1]]})), false),
            ("i.phase", Some(json!({"path":["materials","warp","inputs","phase"],"interpolation":"STEP","keys":[[0,0],[0.5,0.09]]})), false),
            ("i.phase", Some(json!({"path":["materials","warp","inputs","color"],"keys":[[0,[1,0,0]],[1,[0,0,1]]]})), true),
        ] {
            let mut request = moving_wall_request();
            let scene = &mut request["scene"];
            scene["programs"]["warp"] = json!({"source":format!(
                "import vork; struct Inputs {{float phase; float3 color;}}; float3 displace(DisplacementContext ctx, Inputs i) {{float t={clock};return float3(t*(t-.5)*(t-1.),0.,0.);}} Closure surface(ShadingContext ctx,Inputs i) {{return unlit(i.color);}}")});
            scene["materials"]["warp"] = json!({"program":"warp","inputs":{"phase":0.25,"color":[1,0,0]}});
            scene["nodes"][1]["materials"] = json!(["warp"]);
            scene["animation"] = track.map_or_else(|| json!([]), |t| json!([{"tracks":[t]}]));
            if allowed {
                wall_field(&r, &request, 1, "gas_solid")?;
                continue;
            }
            let error = wall_field(&r, &request, 0, "gas_solid").unwrap_err();
            assert!(format!("{error:#}").contains("unsupported collider motion on wall"), "{error:#}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn collider_seek_accounts_substeps_in_their_display_frame() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        request["options"]["dt"] = json!("1/240");
        request["scene"]["animation"] = json!([]);
        for tick in [320, 723] {
            let ledger = wall_field(&r, &request, tick, "gas_collider_clock_budget")?;
            assert!(ledger[0] > 0 && (1..=256).contains(&ledger[1]), "{ledger:?}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn classified_shell_owns_the_diagonal_once() -> Result<()> {
        let mut request = moving_wall_request();
        request["scene"].as_object_mut().unwrap().remove("animation");
        let wall = &mut request["scene"]["geometry"]["wall"];
        let vertices: Vec<_> = (0..8).map(|i| std::array::from_fn::<_,3,_>(|axis|
            if i & (1<<axis) == 0 { -0.25 } else { 0.25 })).collect();
        wall["attributes"]["POSITION"]["data"] = json!(vertices);
        wall["attributes"]["NORMAL"]["data"] = json!(vec![[1,0,0];8]);
        // Each x-facing square has its diagonal on cell-centre rays.
        wall["indices"]["data"] = json!([0,4,6,0,6,2,1,3,7,1,7,5,
                                        0,1,5,0,5,4,2,6,7,2,7,3,
                                        0,2,3,0,3,1,4,5,7,4,7,6]);
        let solid = wall_field(&Renderer::new()?, &request, 0, "gas_solid")?;
        assert!(solid.len() >= 512);
        for id in 0..512 {
            let xyz = [id%8,(id/8)%8,id/64];
            let inside = |p: [usize;3]| p.iter().all(|v| (2..6).contains(v));
            // Cell interior (bit 3) comes from +x diagonal-owning crossings; MAC
            // face bits (0..3) come from sparse_cut_face's positive-axis slice
            // (half-open [min, max), so -0.25 faces are covered and coplanar +0.25
            // faces are open).
            let expected = if inside(xyz) { 8 | 1 | 2 | 4 } else { 0 };
            assert_eq!(solid[id],expected,"classification at {xyz:?}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn collider_contracted_diagonal_and_refit_bounds() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        request["scene"]["animation"] = json!([]);
        request["options"]["domain"] = json!({"center":[0.25,0.25,0.25],"size":[4,4,4],"voxel_size":0.5});
        let s = 1_f32 + 1./4096.;
        let positions: Vec<_> = (0..8).map(|i| std::array::from_fn::<_,3,_>(|axis|
            if i & (1<<axis) == 0 { -s } else { s })).collect();
        let mesh = &mut request["scene"]["geometry"]["wall"];
        mesh["attributes"]["POSITION"]["data"] = json!(positions);
        mesh["attributes"]["NORMAL"]["data"] = json!(vec![[1,0,0];8]);
        mesh["indices"]["data"] = json!([0,4,6,0,6,2,1,3,7,1,7,5,
                                         0,1,5,0,5,4,2,6,7,2,7,3,
                                         0,2,3,0,3,1,4,5,7,4,7,6]);
        let flags = wall_field(&r, &request, 0, "gas_solid")?;
        for (id, &word) in flags[..512].iter().enumerate() {
            let cell = [id%8, id/8%8, id/64];
            let inside = cell.iter().all(|&k| (1..=5).contains(&k));
            assert_eq!(word & 8 != 0, inside, "cell {cell:?}");
        }
        for (field, expected) in [("gas_collider_0_lower",-s),("gas_collider_0_upper",s)] {
            let bounds = wall_field(&r,&request,0,field)?;
            for &word in &bounds[..3] {
                assert!((f32::from_bits(word)-expected).abs()<1e-6, "{field}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn boundary_query_distinguishes_shells_along_and_across_the_ray() -> Result<()> {
        let _experimental = v2::experimental::override_for_test(true);
        let r = Renderer::new()?;
        let probe = r#"#define SPARSE_BOUNDARY_BVH
#include "sim/sparse/collider_queries.slang"
struct Inputs {};
void compute(ComputeContext tick, Inputs i) {
    uint n=0u, visits=0u;
    uint2 range;
    while(sparse_next_boundary_leaf(n,float3(0.),float3(.125),range)) visits+=range.y;
    result_store(0,visits);
}"#;
        for diagonal in [false,true] {
            let mut request=moving_wall_request();
            request["scene"]["animation"]=json!([]);
            let mesh=&mut request["scene"]["geometry"]["wall"];
            let mut positions=Vec::new();
            let mut indices=Vec::new();
            for shell in 0..256 {
                let distance=4.*shell as f32;
                for [x,y,z] in [[-0.2,-0.3,-0.2],[0.2,-0.3,-0.2],[0.,-0.3,0.3],[0.,0.3,0.]] {
                    positions.push([x+distance,y+if diagonal { distance } else { 0. },z]);
                }
                indices.extend([0,1,2,0,3,1,1,3,2,2,3,0].map(|v|v+4*shell));
            }
            mesh["attributes"]["POSITION"]["data"]=json!(positions);
            mesh["attributes"]["NORMAL"]["data"]=json!(vec![[1,0,0];positions.len()]);
            mesh["indices"]["data"]=json!(indices);
            let mut value=vork_std::sim::evaluate("smoke",&request.to_string())?;
            let scene=&mut value["scene"];
            // This diagnostic adds an operator to the expanded solver itself.
            scene["simulation"].as_object_mut().unwrap().remove("solvers");
            scene["buffers"]["visits"]=json!({"type":"u32","data":[0]});
            scene["programs"]["query"]=json!({"schedule":"simulation","dispatch":1,"source":probe});
            scene["materials"]["query"]=json!({"program":"query","inputs":{
                "nodes":{"buffer":"gas_collider_0_nodes"},"lower":{"buffer":"gas_collider_0_lower"},
                "upper":{"buffer":"gas_collider_0_upper"},"result":{"buffer":"visits"}}});
            scene["simulation"]["init"].as_array_mut().unwrap().push(json!("query"));
            scene["simulation"]["state"].as_array_mut().unwrap().push(json!("visits"));
            let count=wall_scene_field(&r,scene,0,"visits")?[0];
            if diagonal { assert!((4..=8).contains(&count), "diagonal visit count {count}"); }
            else { assert_eq!(count,1024); }
        }
        Ok(())
    }

    fn wall_velocity(r: &Renderer, request: &Value, tick: u32) -> Result<Vec<f32>> {
        Ok(wall_field(r, request, tick, "gas_velocity_centred")?
            .into_iter().map(f32::from_bits).collect())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn compensated_steps_preserve_continuous_wall_motion() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        let reference = wall_velocity(&r, &request, 1)?;
        let wall = request["scene"]["nodes"][1].take();
        request["scene"]["nodes"][1] = json!({"type":"node","name":"moving","children":[
            {"type":"node","name":"offset","children":[wall]}
        ]});
        let tracks = request["scene"]["animation"][0]["tracks"].as_array_mut().unwrap();
        tracks[0]["path"][1] = json!("moving");
        for (name, offset) in [("offset", 1), ("wall", -1)] {
            tracks.push(json!({"path":["nodes",name,"translation"],"interpolation":"STEP",
                "keys":[[0,[0,0,0]],[1,[offset,0,0]]]}));
        }
        let actual = wall_velocity(&r, &request, 1)?;
        assert_eq!(actual.len(), reference.len());
        let norm = reference.iter().map(|v| v*v).sum::<f32>().sqrt();
        let error = actual.iter().zip(reference).map(|(a,b)| (a-b).powi(2)).sum::<f32>().sqrt();
        assert!(norm > 0.01 && error < 0.03*norm, "reference {norm}, error {error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn residual_translation_step_does_not_sweep_the_wall() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        let mut wall = request["scene"]["nodes"][1].take();
        wall["translation"] = json!([-33554432,0,0]);
        request["scene"]["nodes"][1] = json!({"type":"node","name":"far","children":[
            {"type":"node","name":"near","children":[wall]}
        ]});
        request["scene"]["animation"][0]["tracks"] = json!([
            {"path":["nodes","far","translation"],"interpolation":"STEP",
             "keys":[[0,[33554432,0,0]],[0.5,[33554436,0,0]]]},
            {"path":["nodes","near","translation"],"interpolation":"STEP",
             "keys":[[0,[0,0,0]],[0.5,[-3,0,0]]]}
        ]);
        let velocity = wall_velocity(&r, &request, 1)?;
        assert!(!velocity.is_empty() && velocity.iter().all(|v| v.abs() < 1e-5));
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn wrapping_translation_crosses_resting_gas_before_the_seam() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        let reference = wall_velocity(&r, &request, 1)?;
        request["scene"]["animation"][0]["loop"] = json!(true);
        let velocity = wall_velocity(&r, &request, 1)?;
        let norm = reference.iter().map(|v| v*v).sum::<f32>().sqrt();
        assert_eq!(velocity.len(), reference.len());
        let error = velocity.iter().zip(reference).map(|(a,b)| (a-b).powi(2)).sum::<f32>().sqrt();
        assert!(norm > 0.01 && error < 0.03*norm, "reference {norm}, error {error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn shading_step_does_not_reset_a_statically_displaced_moving_wall() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        let scene = &mut request["scene"];
        scene["nodes"][1]["materials"] = json!(["wall_material"]);
        scene["programs"]["shift"] = json!({"source":
            "import vork; struct Inputs { float dx; float3 color; }; float3 displace(DisplacementContext c, Inputs i) { return float3(i.dx,0.,0.); } Closure surface(ShadingContext c, Inputs i) { return unlit(i.color); }"});
        scene["materials"]["wall_material"] = json!({"program":"shift","inputs":{"dx":0.01,"color":[1,0,0]}});
        scene["animation"][0]["tracks"][0]["keys"] = json!([[0,[-0.2,0,0]],[1,[0.2,0,0]]]);
        let reference = wall_field(&r, &request, 1, "gas_collider_0_motion")?;
        assert_eq!(reference[0], 0, "continuous wall should never request a reset");
        request["scene"]["animation"][0]["tracks"].as_array_mut().unwrap().push(json!({
            "path":["materials","wall_material","inputs","color"], "interpolation":"STEP",
            "keys":[[0,[1,0,0]],[1,[0,0,1]]]
        }));
        let actual = wall_field(&r, &request, 1, "gas_collider_0_motion")?;
        assert_eq!(actual, reference, "shading should not change collider motion");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn aimed_wall_teleports_on_a_target_step() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        request["scene"]["nodes"][1]["target"] = json!("aim");
        request["scene"]["nodes"].as_array_mut().unwrap().push(json!({"type":"node","name":"aim"}));
        request["scene"]["animation"][0]["tracks"] = json!([
            {"path":["nodes","aim","translation"],"interpolation":"STEP",
             "keys":[[0,[0,0,-2]],[0.5,[0.4,0,-2]]]}
        ]);
        let velocity = wall_velocity(&r, &request, 1)?;
        assert!(!velocity.is_empty() && velocity.iter().all(|v| v.abs() < 1e-5));
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn saved_wall_instance_samples_step_on_its_own_clock() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        request["options"]["dt"] = json!("3/4");
        let track = &mut request["scene"]["animation"][0]["tracks"][0];
        track["interpolation"] = json!("STEP");
        track["keys"] = json!([[0,[0,0,0]],[1,[0.09,0,0]]]);
        let mut value = vork_std::sim::evaluate("smoke", &request.to_string())?;
        let scene = &mut value["scene"];
        // An authored simulation has no builder record to regenerate at admission.
        scene["simulation"].as_object_mut().unwrap().remove("solvers");
        scene["buffers"]["offset"] = json!({"type":"f32","data":[0.25]});
        scene["nodes"][1]["instances"] = json!({"attributes":{"time_offset":"offset"}});
        let velocity = wall_scene_field(&r, scene, 1, "gas_velocity_centred")?;
        assert!(!velocity.is_empty() && velocity.into_iter().all(|v| f32::from_bits(v).abs() < 1e-5));
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn moving_smoke_wall_crosses_resting_gas_like_fine_ticks() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        let coarse = wall_velocity(&r,&request,1)?;
        // Wall travel requests sixteen pieces. Gas accelerated by the wall
        // triggers one further CFL subdivision of the outer tick.
        request["options"]["dt"]=json!("1/32");
        let fine = wall_velocity(&r,&request,32)?;
        let norm = fine.iter().map(|v|v*v).sum::<f32>().sqrt();
        assert!(norm>0.01,"wall did not transfer momentum");
        assert_eq!(coarse.len(),fine.len());
        let error = coarse.iter().zip(fine).map(|(a,b)|(a-b).powi(2)).sum::<f32>().sqrt();
        assert!(error < 0.03*norm,"relative velocity error {}",error/norm);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn reverse_played_smoke_wall_transfers_momentum() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        let animation = &mut request["scene"]["animation"][0];
        animation["speed"] = json!(-1);
        animation["offset"] = json!(1);
        let reversed = wall_velocity(&r, &request, 1)?;
        let mut forward = moving_wall_request();
        forward["scene"]["animation"][0]["tracks"][0]["keys"] =
            json!([[0,[1,0,0]],[1,[-1,0,0]]]);
        let reference = wall_velocity(&r, &forward, 1)?;
        assert_eq!(reversed.len(), reference.len());
        let norm = reference.iter().map(|v| v*v).sum::<f32>().sqrt();
        let error = reversed.iter().zip(reference).map(|(a,b)| (a-b).powi(2)).sum::<f32>().sqrt();
        assert!(norm > 0.01 && error < 0.03*norm, "reference {norm}, error {error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn returning_smoke_wall_transfers_momentum() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        request["scene"]["animation"][0]["tracks"][0]["keys"] =
            json!([[0,[-1,0,0]],[0.5,[1,0,0]],[1,[-1,0,0]]]);
        let coarse = wall_velocity(&r, &request, 1)?;
        request["options"]["dt"] = json!("1/64");
        let fine = wall_velocity(&r, &request, 64)?;
        assert_eq!(coarse.len(), fine.len());
        let norm = fine.iter().map(|v| v*v).sum::<f32>().sqrt();
        let error = coarse.iter().zip(fine).map(|(a,b)| (a-b).powi(2)).sum::<f32>().sqrt();
        assert!(norm > 0.01 && error < 0.05*norm, "reference {norm}, error {error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rotating_skinned_foot_returns_through_resting_gas() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = moving_wall_request();
        // A foot extending from its ankle rotates into the domain and back.
        // Its mesh node stays fixed. Only the skin joint drives the vertices.
        let geom = &mut scene["scene"]["geometry"]["wall"]["attributes"];
        geom["JOINTS_0"] = json!({"type":"uvec4","data":vec![[0,0,0,0];4]});
        geom["WEIGHTS_0"] = json!({"type":"vec4","data":vec![[1.,0.,0.,0.];4]});
        for point in geom["POSITION"]["data"].as_array_mut().unwrap() {
            point[0] = json!(point[0].as_f64().unwrap()+0.8);
        }
        scene["scene"]["buffers"]["bind"] = json!({"type":"mat4","data":[
            [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]]});
        scene["scene"]["nodes"][1]["skin"] =
            json!({"joints":["ankle"],"inverse_bind_matrices":"bind"});
        scene["scene"]["nodes"].as_array_mut().unwrap().push(
            json!({"name":"ankle","type":"node","translation":[0.8,0,0]}));
        scene["scene"]["animation"][0]["tracks"][0] = json!({
            "path":["nodes","ankle","rotation"],
            "keys":[[0,[0,0,0,1]],[0.5,[0,0,1,0]],[1,[0,0,0,1]]]});
        let coarse = wall_velocity(&r, &scene, 1)?;
        scene["options"]["dt"] = json!("1/128");
        let fine = wall_velocity(&r, &scene, 128)?;
        let norm = fine.iter().map(|v| v*v).sum::<f32>().sqrt();
        let error = coarse.iter().zip(&fine).map(|(a,b)| (a-b).powi(2)).sum::<f32>().sqrt();
        assert_eq!(coarse.len(),fine.len());
        assert!(norm>0.01 && error<0.05*norm,"foot reference {norm}, error {error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn composed_wall_path_enters_gas_between_equal_endpoints() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = moving_wall_request();
        let wall = scene["scene"]["nodes"][1].take();
        scene["scene"]["nodes"][1] = json!({"type":"node","name":"parent",
            "translation":[-3.8,0,0], "children":[wall]});
        // World x = -3.8 + (1+2t)(3-2t). The wall starts and finishes
        // outside at -0.8 and reaches 0.2 inside the gas halfway through.
        scene["scene"]["animation"][0]["tracks"] = json!([
            {"path":["nodes","parent","scale"],"keys":[[0,[1,1,1]],[1,[3,1,1]]]},
            {"path":["nodes","wall","translation"],"keys":[[0,[3,0,0]],[1,[1,0,0]]]},
            {"path":["nodes","wall","scale"],"keys":[[0,[1,1,1]],[1,[(1./3.),1,1]]]}
        ]);
        let coarse = wall_velocity(&r, &scene, 1)?;
        scene["options"]["dt"] = json!("1/64");
        let fine = wall_velocity(&r, &scene, 64)?;
        assert_eq!(coarse.len(), fine.len());
        let norm = fine.iter().map(|v| v*v).sum::<f32>().sqrt();
        let error = coarse.iter().zip(fine).map(|(a,b)| (a-b).powi(2)).sum::<f32>().sqrt();
        assert!(norm > 0.01 && error < 0.05*norm, "reference {norm}, error {error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn redundant_step_preserves_wall_motion_through_resting_gas() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        let reference = wall_velocity(&r, &request, 1)?;
        request["scene"]["animation"][0]["tracks"].as_array_mut().unwrap().push(json!({
            "path":["nodes","wall","scale"], "interpolation":"STEP",
            "keys":[[0,[1,1,1]],[1,[1,1,1]]]
        }));
        let actual = wall_velocity(&r, &request, 1)?;
        let norm = reference.iter().map(|v| v*v).sum::<f32>().sqrt();
        assert_eq!(actual.len(), reference.len());
        let error = actual.iter().zip(reference).map(|(a,b)| (a-b).powi(2)).sum::<f32>().sqrt();
        assert!(norm > 0.01 && error < 0.03*norm, "reference {norm}, error {error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn stepping_smoke_wall_commits_without_swept_momentum() -> Result<()> {
        let r = Renderer::new()?;
        let mut request = moving_wall_request();
        let track = &mut request["scene"]["animation"][0]["tracks"][0];
        track["keys"] = json!([[0,[-0.4,0,0]],[0.5,[0.4,0,0]]]);
        track["interpolation"] = json!("STEP");
        let velocity = wall_velocity(&r, &request, 1)?;
        assert!(!velocity.is_empty());
        assert!(velocity.iter().all(|v| v.abs() < 1e-5));
        // The only tile is 8³, x fastest. Compare occupied centres against the
        // same wall installed at its destination, including the vacated cells.
        let moved = wall_field(&r, &request, 1, "gas_solid")?;
        request["scene"]["animation"] = json!([]);
        request["scene"]["nodes"][1]["translation"] = json!([0.4,0,0]);
        let destination = wall_field(&r, &request, 1, "gas_solid")?;
        let occupied = |field: &[u32]| field.iter().enumerate()
            .filter_map(|(cell, mask)| (mask & 8 != 0).then_some(cell)).collect::<Vec<_>>();
        let expected = occupied(&destination);
        assert!(!expected.is_empty());
        assert_eq!(occupied(&moved), expected);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn reversed_step_at_tick_boundary_leaves_gas_at_rest() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = moving_wall_request();
        let layer = &mut scene["scene"]["animation"][0];
        layer["speed"] = json!(-1);
        layer["offset"] = json!(2);
        layer["tracks"][0]["interpolation"] = json!("STEP");
        layer["tracks"][0]["keys"] = json!([[0,[-0.4,0,0]],[1,[0.4,0,0]]]);
        for tick in [1, 2] {
            let velocity = wall_velocity(&r, &scene, tick)?;
            assert!(!velocity.is_empty() && velocity.iter().all(|v| v.abs() < 1e-5));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn continuous_crossing_before_a_real_jump_transfers_momentum() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = moving_wall_request();
        let reference = wall_velocity(&r, &scene, 1)?;
        // The wall is already outside the gas when it changes scale.
        scene["scene"]["animation"][0]["tracks"].as_array_mut().unwrap().push(json!({
            "path":["nodes","wall","scale"], "interpolation":"STEP",
            "keys":[[0,[1,1,1]],[1,[0.5,0.5,0.5]]]
        }));
        let velocity = wall_velocity(&r, &scene, 1)?;
        assert_eq!(reference.len(), velocity.len());
        let norm = reference.iter().map(|v| v*v).sum::<f32>().sqrt();
        let error = reference.iter().zip(velocity).map(|(a,b)| (a-b).powi(2)).sum::<f32>().sqrt();
        assert!(norm > 0.01 && error < 0.03*norm, "reference {norm}, error {error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn teleport_into_sealed_smoke_is_rejected() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = moving_wall_request();
        scene["options"]["boundary"] = json!("closed");
        let track = &mut scene["scene"]["animation"][0]["tracks"][0];
        track["interpolation"] = json!("STEP");
        track["keys"] = json!([[0,[-1,0,0]],[0.5,[0,0,0]]]);
        let error = wall_velocity(&r, &scene, 1).expect_err("sealed teleport committed");
        assert!(format!("{error:#}").contains("teleport"), "{error:#}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn over_budget_smoke_wall_names_the_collider_and_speed() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = moving_wall_request();
        scene["options"]["dt"] = json!("1/60");
        scene["scene"]["animation"][0]["tracks"][0]["keys"] =
            json!([[0,[-100,0,0]],["1/60",[100,0,0]]]);
        let error = wall_velocity(&r, &scene, 1).expect_err("excessive travel committed");
        let message = format!("{error:#}");
        assert!(message.contains("wall") && message.contains("cells/s") &&
            message.contains("per frame"), "{message}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn distant_smoke_wall_requests_no_subdivision() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = moving_wall_request();
        scene["scene"]["animation"][0]["tracks"][0]["keys"] =
            json!([[0,[-5,10,0]],[1,[5,10,0]]]);
        let clock = wall_field(&r,&scene,1,"gas_substeps")?;
        assert_eq!(clock[2],1,"outside motion replayed the tick");
        let support = wall_field(&r,&scene,1,"gas_support")?;
        assert!(support.iter().all(|word| *word==0), "outside sweep activated a tile");
        scene["scene"]["animation"][0]["tracks"][0]["keys"] =
            json!([[0,[-1,0,0]],[1,[0,0,0]]]);
        let clock = wall_field(&r,&scene,1,"gas_substeps")?;
        assert!(clock[2]>=16,"entering wall moved over half a cell per substep");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn cut_smoke_face_integrates_area_and_prescribed_flux() -> Result<()> {
        let r=Renderer::new()?;
        let mut scene=moving_wall_request();
        let geometry=&mut scene["scene"]["geometry"]["wall"];
        let points: Vec<_>=(0..8).map(|v| [
            if v&1==0 {-0.2} else {0.2},
            if v&2==0 {0.0625} else {0.25},
            if v&4==0 {-0.1} else {0.25}
        ]).collect();
        geometry["attributes"]["POSITION"]["data"]=json!(points);
        geometry["attributes"]["NORMAL"]["data"]=json!(vec![[0.,1.,0.];8]);
        geometry["indices"]["data"]=json!([0,2,3,0,3,1,4,5,7,4,7,6,
            0,1,5,0,5,4,2,6,7,2,7,3,0,4,6,0,6,2,1,3,7,1,7,5]);
        scene["scene"]["animation"][0]["tracks"][0]["keys"]=json!([[0,[0,0,0]],[1,[0.03125,0,0]]]);
        // The x=0 face spans [0,1/8] in y and z. Its upper half lies in
        // the box for the full interval. The prescribed x speed is 1/32 m/s.
        let x=3*(4+8*(4+8*4));
        let flux=f32::from_bits(wall_field(&r,&scene,1,"gas_wall_velocity")?[x]);
        assert!((flux-1./64.).abs()<1e-5,"covered-face flux {flux}");
        let coverage=f32::from_bits(wall_field(&r,&scene,1,"gas_covered")?[x]);
        assert!((coverage-0.5).abs()<1e-5,"face coverage {coverage}");

        // Scale along the face normal. At x=0 the local prescribed x
        // velocity is zero, even though the back of the box moves left.
        scene["scene"]["animation"][0]["tracks"][0]=json!({
            "path":["nodes","wall","scale"],"keys":[[0,[1,1,1]],[1,[1.125,1,1]]]
        });
        let wall=wall_field(&r,&scene,1,"gas_wall_velocity")?;
        let covered=wall_field(&r,&scene,1,"gas_covered")?;
        assert!(f32::from_bits(wall[x]).abs()<1e-6,"symmetric scale at x=0");
        let next_flux=f32::from_bits(wall[x+3]);
        assert!((next_flux-0.5*0.125*0.125/1.0625).abs()<1e-4,"scaled wall flux {next_flux}");
        assert!(f32::from_bits(covered[x+6]).abs()<1e-6,"face outside the swept box");
        assert!(f32::from_bits(wall[x+6]).abs()<1e-7,"uncovered face received momentum");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn fixed_smoke_collider_cache_survives_cfl_retry_and_mixed_union() -> Result<()> {
        let r = Renderer::new()?;
        let world_cells = |page: &[u32], data: &[u32], width: usize| -> std::collections::BTreeMap<(usize, usize), Vec<u32>> {
            let mut out = std::collections::BTreeMap::new();
            for (key, &row) in page.iter().enumerate() {
                if row == u32::MAX { continue; }
                let row = row as usize;
                for offset in 0..512 {
                    let base = (row * 512 + offset) * width;
                    if base + width <= data.len() {
                        let slice = &data[base..base + width];
                        if slice.iter().any(|&w| w != 0) {
                            out.insert((key, offset), slice.to_vec());
                        }
                    }
                }
            }
            out
        };

        // 1) A closed 512-triangle fixed sphere inside one 1/32 m cell certifies
        // at 512 (>256) projected candidates. Hot source + dt=1/24 forces CFL
        // subdivision in display frame 2; cached fixed coverage must complete
        // without hitting the recurring column-work limit and match the
        // equivalent uncached 1-key stationary collider cell-for-cell.
        let fixed_req = json!({
            "scene": {
                "version": 2,
                "nodes": [{"type":"camera"}, {
                    "type": "mesh",
                    "name": "tiny_ball",
                    "translation": [0.015625, 0.515625, 0.015625],
                    "geometry": {"std": "sphere", "radius": 0.005, "segments": 16, "rings": 17}
                }]
            },
            "options": {
                "name": "gas",
                "dt": 1.0 / 24.0,
                "buoyancy": 0.02,
                "collider": ["tiny_ball"],
                "sources": [
                    {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "density", "operation": "add", "value": 2.0},
                    {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "temperature", "operation": "add", "value": 200000.0},
                    {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "fuel", "operation": "add", "value": 4.0}
                ]
            }
        });
        let expanded = vork_std::sim::evaluate("smoke", &fixed_req.to_string())?["scene"].clone();
        let frames = wall_scene_fields(
            &r, &expanded, &[0, 3],
            &["gas_substeps", "gas_page", "gas_solid", "gas_covered", "gas_density"],
        )?;
        assert!(frames[1][0][2] > 1, "expected CFL subdivision at tick 3, got {:?}", frames[1][0]);
        let solid_t0 = world_cells(&frames[0][1], &frames[0][2], 1);
        let solid_t3 = world_cells(&frames[1][1], &frames[1][2], 1);
        let cov_t0 = world_cells(&frames[0][1], &frames[0][3], 3);
        let cov_t3 = world_cells(&frames[1][1], &frames[1][3], 3);
        assert!(!solid_t0.is_empty(), "expected fixed sphere solid/covered bits at init");
        assert_eq!(solid_t0, solid_t3, "cached fixed solid flags drifted by world cell across CFL retry");
        assert_eq!(cov_t0, cov_t3, "cached fixed face coverage drifted by world cell across CFL retry");

        // 2) Mixed fixed + moving colliders on an open boundary: cached fixed
        // floor slab + moving wall must match the uncached 1-key-floor reference
        // cell-for-cell on solid flags, covered fractions, and exterior coverage.
        let mut mixed = moving_wall_request();
        mixed["scene"]["nodes"].as_array_mut().unwrap().push(json!({
            "type": "mesh",
            "name": "fixed_slab",
            "translation": [0.0, -0.1, 0.0],
            "geometry": {"std": "box", "size": [1.6, 0.2, 1.6]}
        }));
        mixed["options"]["collider"] = json!(["fixed_slab", "wall"]);
        mixed["options"]["boundary"] = json!("open");
        mixed["options"]["sources"] = json!([
            {"shape": "sphere", "center": [0, 0.0, 0], "radius": 0.2, "field": "density", "operation": "add", "value": 1.0},
            {"shape": "sphere", "center": [0, 0.0, 0], "radius": 0.2, "field": "temperature", "operation": "add", "value": 200.0}
        ]);
        let mut uncached_mixed = mixed.clone();
        uncached_mixed["scene"]["animation"][0]["tracks"].as_array_mut().unwrap().push(json!({
            "path": ["nodes", "fixed_slab", "translation"],
            "keys": [[0, [0.0, -0.1, 0.0]]]
        }));
        let mixed_expanded = vork_std::sim::evaluate("smoke", &mixed.to_string())?["scene"].clone();
        let uncached_expanded = vork_std::sim::evaluate("smoke", &uncached_mixed.to_string())?["scene"].clone();
        let fields = ["gas_page", "gas_solid", "gas_covered", "gas_covered_high", "gas_density"];
        let mixed_frames = wall_scene_fields(&r, &mixed_expanded, &[1], &fields)?;
        let uncached_frames = wall_scene_fields(&r, &uncached_expanded, &[1], &fields)?;
        let m_solid = world_cells(&mixed_frames[0][0], &mixed_frames[0][1], 1);
        let u_solid = world_cells(&uncached_frames[0][0], &uncached_frames[0][1], 1);
        assert!(!m_solid.is_empty());
        assert_eq!(m_solid, u_solid, "mixed cached solid flags diverged by world cell");
        assert_eq!(
            world_cells(&mixed_frames[0][0], &mixed_frames[0][2], 3),
            world_cells(&uncached_frames[0][0], &uncached_frames[0][2], 3),
            "mixed cached covered fractions diverged by world cell"
        );
        assert_eq!(
            world_cells(&mixed_frames[0][0], &mixed_frames[0][3], 3),
            world_cells(&uncached_frames[0][0], &uncached_frames[0][3], 3),
            "mixed cached covered_high diverged by world cell"
        );
        assert_eq!(
            world_cells(&mixed_frames[0][0], &mixed_frames[0][4], 1),
            world_cells(&uncached_frames[0][0], &uncached_frames[0][4], 1),
            "mixed cached density diverged by world cell"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan and pinned Slang"]
    fn free_air_transport_halo_follows_the_material_wake() -> Result<()> {
        let r = Renderer::new()?;
        let mut value = scene(json!({}), json!({
            "name":"gas","boundary":"open",
            "sources":[{"shape":"sphere","center":[10.5,0.2,0.5],"radius":0.2,"field":"density","operation":"add","value":1}],
            "domain":{"center":[10.5,4.5,0.5],"size":[21,9,1],"voxel_size":0.125}
        }))?;
        value["simulation"].as_object_mut().unwrap().remove("solvers");
        // Seed one moving tile well away from the inlet. Discovery on the first
        // tick sees the same velocities with and without a prior material signal.
        let init = value["simulation"]["init"].as_array_mut().unwrap();
        init.retain(|pass| pass != "gas_mark_inlet");
        init.push(json!("seed_flow"));
        value["programs"]["gas_prepare_support"]["source"] = json!(
            "struct Inputs { uint full_domain; }; void compute(ComputeContext c,Inputs i) {
                old_page_store(c.id.x,c.dt>0. ? page_load(c.id.x) : 0xffffffffu);
                support_store(c.id.x,uint(c.dt<=0. && c.id.x==107u));
            }"
        );
        value["programs"]["seed_flow"] = json!({"schedule":"simulation","dispatch":512,
            "source":"struct Inputs { uint activity; }; void compute(ComputeContext c,Inputs i) {
                v_store(c.id.x,float3(.2,.001,0.));
                if (c.id.x==0u) occupied_store(107u,i.activity);
            }"});
        value["materials"]["seed_flow"] = json!({"program":"seed_flow","inputs":{
            "v":{"buffer":"gas_velocity"},"occupied":{"buffer":"gas_occupied"},"activity":0
        }});
        for (activity, transport) in [(1,false),(2,true)] {
            value["materials"]["seed_flow"]["inputs"]["activity"] = json!(activity);
            let samples = sample_columns(&r,&value,&[1],constants::SCENE_BUFFER_PAGE_BYTES,&["gas_page"])?;
            let page = &samples[0][0];
            assert_ne!(page[107],u32::MAX,"moving air was retired");
            assert_eq!(page[128],u32::MAX,"weak normal flow regenerated a pressure halo");
            assert_eq!(page[108]!=u32::MAX,transport,"outward momentum with activity {activity}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan and pinned Slang"]
    fn open_sparse_projection_owns_both_normal_faces() -> Result<()> {
        let r = Renderer::new()?;
        let mut value = scene(json!({}), json!({"name":"gas", "boundary":"open",
            "sources":[], "buoyancy":0,
            "domain":{"center":[2.5,0.5,0.5],"size":[5,1,1],"voxel_size":0.125}}))?;
        // A single interior tile along X, with both Y and Z physical faces open.
        // Its unit RHS and zero provisional velocity require div(v) = -1.
        value["simulation"].as_object_mut().unwrap().remove("solvers");
        value["programs"]["gas_prepare_support"]["source"] = json!(
            "struct Inputs { uint full_domain; }; void compute(ComputeContext c,Inputs i) {
                old_page_store(c.id.x,c.dt>0. ? page_load(c.id.x) : 0xffffffffu);
                support_store(c.id.x,uint(c.id.x==2u));
            }"
        );
        value["programs"]["unit_rhs"] = json!({"schedule":"simulation","dispatch":512,
            "source":"struct Inputs {}; void compute(ComputeContext c,Inputs i){rhs_store(c.id.x,1.);}"});
        value["materials"]["unit_rhs"] = json!({"program":"unit_rhs","inputs":{"rhs":{"buffer":"gas_rhs"}}});
        let steps = value["simulation"]["steps"].as_array_mut().unwrap();
        let start = steps.iter().position(|s|s=="gas_divergence").unwrap()+1;
        steps.insert(start,json!("unit_rhs"));
        let end = steps.len();
        value["simulation"]["repeats"][0]["end"] = json!(end);
        let frames = sample_columns(&r,&value,&[1],constants::SCENE_BUFFER_PAGE_BYTES,
            &["gas_velocity","gas_edge","gas_high","gas_pressure","gas_required"])?;
        let fields = &frames[0];
        assert_eq!(fields[4][0],1);
        let velocity = |id:usize, axis:usize| f32::from_bits(fields[0][3*id+axis]);
        let pressure = |id:usize| {
            let colour = (id ^ (id >> 3) ^ (id >> 6)) & 1;
            f32::from_bits(fields[3][colour * 256 + id / 2])
        };
        let mut max_residual = 0.0_f32;
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..8 {
                    let id = x+8*(y+8*z);
                    let mut divergence = 0.;
                    for (axis,(coordinate,stride)) in [(x,1),(y,8),(z,64)].into_iter().enumerate() {
                        let positive = if coordinate<7 {
                            velocity(id+stride,axis)
                        } else if axis==0 {
                            let high = f32::from_bits(fields[1][y+8*z]);
                            assert!((high-8.*pressure(id)).abs()<1e-5);
                            high
                        } else {
                            // The physical high planes are ordered X, Y, Z.
                            // Logical X starts at 16 in the resident tile.
                            let slot = if axis==1 {8*8 + 16+x+40*z} else {8*8+40*8 + 16+x+40*y};
                            f32::from_bits(fields[2][slot])
                        };
                        divergence += 8.*(positive-velocity(id,axis));
                    }
                    if x==0 { assert!((velocity(id,0)+8.*pressure(id)).abs()<1e-5); }
                    assert!(divergence.is_finite());
                    max_residual = max_residual.max((divergence+1.).abs());
                }
            }
        }
        assert!(max_residual<0.02,"unit RHS projection residual {max_residual}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn expanding_campfire_starts_with_a_local_pressure_band() -> Result<()> {
        let _experimental = v2::experimental::override_for_test(true);
        let r = Renderer::new()?;
        let scene = scene(json!({}), json!({"name":"gas","boundary":"open","expansion":1,
            "domain":{"center":[0,0.99,0],"size":[1.2,1.8,1.2],"voxel_size":0.025},
            "sources":[
                {"shape":"sphere","center":[0,0.26,0],"radius":0.17,"field":"density","operation":"add","value":0.5},
                {"shape":"sphere","center":[0,0.26,0],"radius":0.17,"field":"temperature","operation":"add","value":7200},
                {"shape":"sphere","center":[0,0.26,0],"radius":0.17,"field":"fuel","operation":"add","value":8}
            ]}))?;
        let frames = sample_columns(&r,&scene,&[0],constants::SCENE_BUFFER_PAGE_BYTES,&["gas_page","gas_required"])?;
        let page = &frames[0][0];
        let keys: Vec<_> = page.iter().enumerate().filter(|(_, row)| **row != u32::MAX).collect();
        assert_eq!(keys.len(),frames[0][1][0] as usize);
        assert!(!keys.is_empty() && keys.len() < page.len());
        for (rank,(key,row)) in keys.iter().enumerate() {
            assert_eq!(**row as usize,rank);
            assert!((key / 6) % 9 < 5, "source padding reached a distant ceiling tile");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn smoke_rewind_and_disk_seek_across_growth() -> Result<()> {
        let _experimental = v2::experimental::override_for_test(true);
        let r = Renderer::new()?;
        let value = scene(json!({}), json!({"name":"gas","boundary":"open","dt":1.0/60.0,
            "sources":[
                {"shape":"sphere","center":[0.125,0.06,0.125],"radius":0.06,"field":"density","operation":"add","value":1},
                {"shape":"sphere","center":[0.125,0.06,0.125],"radius":0.06,"field":"temperature","operation":"add","value":10000},
                {"shape":"sphere","center":[0.125,0.06,0.125],"radius":0.06,"field":"fuel","operation":"add","value":8}
            ],
            "domain":{"center":[0.125,2,0.125],"size":[0.25,4,0.25],"voxel_size":0.03125}}))?;
        let scene = v2::Scene::from_json(&serde_json::to_vec(&value)?)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let cache = tempfile::tempdir()?;
        let install = || -> Result<Compute> {
            let mut seed = ProgramBuffers::prepare_seed(&r, &scene, &decoded,
                constants::SCENE_BUFFER_PAGE_BYTES, r.device.features())?;
            let (prepared, pages) = admit_seed(&r, &scene, base, &mut seed, &[], &Default::default(), |seed| seed.reserve(&r))?;
            let attrs = seed.install(pages);
            let mut compute = Compute::install(&r, &scene, base, Some(&attrs), &prepared, None,
                &[], &[], &[], vork_time::Time::integer(24), 2., None, None, None,
                &[], &Default::default())?.context("missing smoke simulation")?;
            compute.checkpoint_store = disk_cache::Store::for_test(cache.path().to_owned());
            Ok(compute)
        };
        let sample = |compute: &Compute, tick| -> Result<_> {
            let sim = scene.simulation.as_ref().unwrap();
            let mut cursor = compute.cursor.lock().unwrap();
            let mut encoder = r.device.create_command_encoder(&Default::default());
            let saved = compute.advance_submitting(&mut encoder, &mut cursor,
                vork_time::Request::Tick(tick, sim.t0.clone(), sim.dt.clone()), true)?;
            r.wait(Some(r.queue.submit([encoder.finish()])))?;
            if let Some(saved) = saved {
                let (tx, rx) = std::sync::mpsc::channel();
                for buffer in &saved.buffers {
                    let tx = tx.clone();
                    buffer.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
                }
                drop(tx);
                r.wait(None)?;
                for result in rx { result?; }
                saved.publish();
            }
            let read = |name| -> Result<Vec<u32>> {
                let mut words = Vec::new();
                for (page, offset, bytes) in compute.committed_column(&cursor, name)? {
                    words.extend(read_words(&r, page, offset, (bytes / 4) as usize)?);
                }
                Ok(words)
            };
            let count = read("gas_required")?[0] as usize;
            let keys = read("gas_keys")?[..count].to_vec();
            let mut fields = Vec::new();
            for (name, width) in [("gas_density",1), ("gas_temperature",1), ("gas_fuel",1),
                ("gas_flame",1), ("gas_velocity_centred",3)] {
                fields.push(read(name)?[..count * 512 * width].to_vec());
            }
            Ok((keys, fields))
        };
        let original = install()?;
        let (initial, _) = sample(&original, 0)?;
        let tick = CHECKPOINT_INTERVAL;
        let expected = sample(&original, tick)?;
        let next = sample(&original, tick + 1)?;
        assert!(initial.len() > 1 && expected.0.len() > initial.len(), "no post-init growth");
        assert!(expected.1[3].iter().any(|&w| f32::from_bits(w) > 0.));
        sample(&original, 1)?;
        let check = |actual: &(Vec<u32>, Vec<Vec<u32>>), expected: &(Vec<u32>, Vec<Vec<u32>>)| {
            assert_eq!(actual.0, expected.0, "logical tile identities");
            assert_fields_close(&actual.1, &expected.1);
        };
        check(&sample(&original, tick + 1)?, &next);
        let fresh = install()?;
        let replayed = fresh.cursor.lock().unwrap().replay_ticks;
        check(&sample(&fresh, tick)?, &expected);
        assert_eq!(fresh.cursor.lock().unwrap().replay_ticks, replayed, "expected disk checkpoint hit");
        check(&sample(&fresh, tick + 1)?, &next);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn sealed_stock_reaction_accounts_for_fuel_and_soot() -> Result<()> {
        let r = Renderer::new()?;
        let source = "import sim; public struct Inputs {}; public SmokeRate source(Cell c, Inputs i) { return {8.,19200.,16.}; }";
        let value = scene(json!({"uniform":{"source":source}}),json!({"name":"gas","boundary":"closed","domain":{
            "center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.25},
            "dt":1.0/16.0,"sources":[{"program":"uniform"}],"burn_rate":4,"cooling_rate":0,"soot_yield":0.6}))?;
        let values = sample_columns(&r,&value,&[0,1],65536,&["gas_flame","gas_fuel","gas_density"])?;
        let burned = 1. - (-0.25_f32).exp();
        for logical in 0..64 {
            let cell = logical % 4 + 8 * ((logical / 4) % 4) + 64 * (logical / 16);
            assert!(f32::from_bits(values[0][0][cell]).abs() < 1e-7);
            for (column, expected) in [burned*16., 1.-burned, 0.5+0.6*burned].into_iter().enumerate() {
                let observed = f32::from_bits(values[1][column][cell]);
                assert!((observed-expected).abs() < 2e-5,"cell {cell} column {column}: {observed} vs {expected}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn open_floor_fire_warns_once_when_ambient_air_reaches_unburned_fuel() -> Result<()> {
        let _experimental = v2::experimental::override_for_test(true);
        let r = Renderer::new()?;
        let inlet = "
            import sim;
            public struct Inputs { public float bottom; };
            public SmokeRate source(Cell c, Inputs i) {
                if (c.position.y > i.bottom && c.position.y < i.bottom + c.cell_size.y)
                    return {1., 2880., 1.};
                return {};
            }";
        let lift = "
            import sim;
            public struct Inputs {};
            public float3 force(Cell c, Inputs i) {
                return float3(0., c.time < 0.04 ? -120. : 240., 0.);
            }";
        for (label, sources, bottom, expected) in [
            ("stock", json!([
                {"shape":"sphere","center":[0.5,0.1,0.5],"radius":0.25,"field":"density","operation":"add","value":1},
                {"shape":"sphere","center":[0.5,0.1,0.5],"radius":0.25,"field":"temperature","operation":"add","value":2880},
                {"shape":"sphere","center":[0.5,0.1,0.5],"radius":0.25,"field":"fuel","operation":"add","value":1}
            ]), 0., 1),
            ("fuel without flow", json!([
                {"shape":"sphere","center":[0.5,0.1,0.5],"radius":0.25,"field":"fuel","operation":"add","value":1}
            ]), 0., 0),
            ("cold smoke", json!([
                {"shape":"sphere","center":[0.5,0.1,0.5],"radius":0.25,"field":"density","operation":"add","value":1},
                {"shape":"sphere","center":[0.5,0.1,0.5],"radius":0.25,"field":"temperature","operation":"add","value":200}
            ]), 0., 0),
            ("authored floor", json!([{"program":"inlet"}]), 0., 1),
            ("authored above floor", json!([{"program":"inlet"}]), 0.125, 0),
        ] {
            let above_floor = bottom > 0.;
            let mut options = json!({"name":"gas","boundary":"open","dt":1.0/120.0,
                "domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.125},"sources":sources});
            if above_floor {
                options["force"] = json!({"program":"lift"});
            }
            let mut value = scene(
                json!({"inlet":{"source":inlet},"lift":{"source":lift}}), options,
            )?;
            if sources[0]["program"].is_string() {
                value["materials"]["gas_source_0"]["inputs"]["bottom"] = json!(bottom);
            }
            let notices = crate::warnings::Collector::quiet();
            let _scope = notices.enter();
            let frames = sample_columns(&r, &value, &[8, 9], 65536,
                &["gas_fuel", "gas_velocity", "gas_flame"])?;
            if above_floor {
                assert!(frames.iter().any(|fields| (0..512).step_by(64).any(|row|
                    (row..row + 8).any(|id| f32::from_bits(fields[0][id]) > 1e-7
                        && f32::from_bits(fields[1][3 * id + 1]) > 1e-4
                        && f32::from_bits(fields[2][id]) == 0.))),
                    "expected transported, unburned fuel at an inflowing floor face");
            }
            let warnings: Vec<_> = notices.snapshot().into_iter()
                .filter(|w| w.code == "smoke_fire_at_open_floor").collect();
            assert_eq!(warnings.len(), expected, "{label}");
            if let [warning] = warnings.as_slice() {
                assert_eq!(warning.requested["face"], "y_min");
                assert!(warning.dropped.contains("closed collider slab"));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn open_floor_campfire_ignites_when_collider_crosses_floor() -> Result<()> {
        let _experimental = v2::experimental::override_for_test(true);
        let r = Renderer::new()?;
        // The Sizzle campfire's floor is y=0 and its cells are 0.025 m.
        for (label, slab_y, expected_warnings) in [
            ("coplanar", -0.1, 1),
            ("crossing", -0.09375, 0),
        ] {
            let request = json!({
                "scene":{"version":2,"nodes":[{"type":"camera","name":"camera"},{
                    "type":"mesh","name":"floor_slab",
                    "geometry":{"std":"box","size":[1.6,0.2,1.6]},
                    "translation":[0.,slab_y,0.],"materials":["ground"]
                }],"materials":{"ground":{"inputs":{}}}},
                "options":{"name":"fire","boundary":"open","dt":1.0/24.0,
                    "domain":{"center":[0.,1.,0.],"size":[1.2,2.,1.2],"voxel_size":0.025},
                    // Keep the campfire bed hugging the open floor (top at y = 0.05 m,
                    // ~0.23 m wide) so open-floor ambient inflow cools it below ignition
                    // while a floor-crossing slab seals y_min and restores ignition.
                    "sources":[
                        {"shape":"sphere","center":[0.,-0.15,0.],"radius":0.2,"field":"density","operation":"add","value":24},
                        {"shape":"sphere","center":[0.,-0.15,0.],"radius":0.2,"field":"temperature","operation":"add","value":48000},
                        {"shape":"sphere","center":[0.,-0.15,0.],"radius":0.2,"field":"fuel","operation":"add","value":24}
                    ],"collider":["floor_slab"]}
            });
            let notices = crate::warnings::Collector::quiet();
            let _scope = notices.enter();
            let flame = wall_field(&r, &request, 72, "fire_flame")?;
            let warning_count = notices.snapshot().iter()
                .filter(|w| w.code == "smoke_fire_at_open_floor").count();
            let burning_cells = flame.iter().filter(|&&w| f32::from_bits(w) > 0.001).count();
            eprintln!("{label} slab: {warning_count} warning(s), {burning_cells} burning cells at 3 s");
            assert_eq!(warning_count, expected_warnings, "{label} slab");
            if expected_warnings == 1 {
                assert_eq!(burning_cells, 0, "{label} slab");
            } else {
                assert!(burning_cells > 0, "{label} slab should restore ignition");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn open_smoke_transports_through_every_exterior_face() -> Result<()> {
        let r = Renderer::new()?;
        let n = [4usize,6,8];
        let cells: usize = n.iter().product();
        let zero = "import sim; public struct Inputs {}; public float3 force(Cell c, Inputs i){return float3(0.);}";
        let mut value = scene(json!({"zero":{"source":zero}}),json!({"name":"gas","boundary":"open","dt":0.25,
            "domain":{"center":[2,3,4],"size":n,"voxel_size":1},"sources":[],"force":{"program":"zero"}}))?;
        // This operator fixture adds an ordinary initialization pass to prescribe
        // one uniform MAC field and a sheet of tracer beside its outflow face.
        value["simulation"].as_object_mut().unwrap().remove("solvers");
        value["programs"]["seed_flow"] = json!({"schedule":"simulation","dispatch":512,"source":"
            struct Inputs {uint axis; float direction;};
            void compute(ComputeContext c, Inputs i) {
                uint id=c.id.x;
                uint3 p=uint3(id&7u,(id>>3)&7u,id>>6);
                uint3 n=shape_load(0);
                if(any(p>=n)) return;
                float3 v=0.; v[i.axis]=i.direction; vel_store(id,v);
                uint outlet=i.direction>0. ? n[i.axis]-1u : 0u;
                density_store(id,p[i.axis]==outlet ? 1. : 0.);
                if(p[i.axis]+1u==n[i.axis]) {
                    uint slot=i.axis==0u ? p.y+n.y*p.z : i.axis==1u ? n.y*n.z+p.x+n.x*p.z
                        : (n.y+n.x)*n.z+p.x+n.x*p.y;
                    high_store(slot,i.direction);
                }
            }"});
        value["materials"]["seed_flow"] = json!({"program":"seed_flow","inputs":{
            "shape":{"buffer":"gas_shape"},"density":{"buffer":"gas_density"},
            "vel":{"buffer":"gas_velocity"},"high":{"buffer":"gas_high"}}});
        value["simulation"]["init"].as_array_mut().unwrap().push(json!("seed_flow"));
        let offsets = [0, n[1]*n[2], (n[1]+n[0])*n[2]];
        for axis in 0..3 {
            for direction in [-1f32,1.] {
                value["materials"]["seed_flow"]["inputs"]["axis"] = json!(axis);
                value["materials"]["seed_flow"]["inputs"]["direction"] = json!(direction);
                let ticks = sample_columns(&r,&value,&[1],65536,&["gas_d1","gas_velocity","gas_high"])?;
                let fields = &ticks[0];
                let remaining = fields[0].iter().map(|&w|f32::from_bits(w)).sum::<f32>();
                let area = (cells/n[axis]) as f32;
                assert!((remaining - 0.75*area).abs() < 2e-5*area,"axis {axis}, sign {direction}: {remaining}");
                for id in 0..cells {
                    let offset = id % n[0] + 8 * (id / n[0] % n[1]) + 64 * (id / (n[0]*n[1]));
                    let v = f32::from_bits(fields[1][3*offset+axis]);
                    assert!((v-direction).abs()<2e-5,"axis {axis}, cell {id}: {v}");
                }
                for &w in &fields[2][offsets[axis]..offsets[axis]+cells/n[axis]] {
                    assert!((f32::from_bits(w)-direction).abs()<2e-5);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn open_smoke_inflow_carries_ambient_tangential_momentum() -> Result<()> {
        let r = Renderer::new()?;
        let wind = [1f32, -2., 3.];
        let high: Vec<_> = wind.iter().flat_map(|&v| std::iter::repeat_n(v, 4)).collect();
        let source = r#"
            #define SMOKE_OPEN
            struct Domain {
                int3 SMOKE_DIMS;
                float3 SMOKE_CELL;
                float3 SMOKE_ORIGIN;
                #include "sim/smoke/velocity.slang"
            };
            struct Inputs {};
            void compute(ComputeContext c, Inputs i) {
                Domain domain = {int3(2),float3(1.),float3(0.)};
                int normal = int(c.id.x / 6u), component = int(c.id.x % 3u);
                int3 p = int3(0);
                p[normal] = (c.id.x / 3u) % 2u == 0u ? -1 : 3;
                result_store(c.id.x, domain.smoke_face(p,component));
            }"#;
        let scene = json!({
            "version":2, "nodes":[{"type":"camera","name":"camera"}],
            "buffers":{"vel":{"type":"vec3","data":vec![wind;8]},
                "high":{"type":"f32","data":high},"result":{"type":"f32","data":vec![0.;18]}},
            "programs":{"sample":{"dispatch":18,"schedule":"simulation","source":source}},
            "materials":{"sample":{"program":"sample","inputs":{
                "v":{"buffer":"vel"},"high":{"buffer":"high"},"result":{"buffer":"result"}}}},
            "simulation":{"t0":0,"dt":1,"seed":0,"state":["vel","high","result"],"init":["sample"],"steps":["sample"]}
        });
        let samples = sample_columns(&r,&scene,&[1],65536,&["result"])?;
        for normal in 0..3 {
            for side in 0..2 {
                let inward = (side == 0) == (wind[normal] > 0.);
                for component in 0..3 {
                    let expected = if inward && normal != component {0.} else {wind[component]};
                    let observed = f32::from_bits(samples[0][0][normal*6+side*3+component]);
                    assert!((observed-expected).abs()<1e-6,"normal {normal}, side {side}, component {component}: {observed}");
                }
            }
        }
        Ok(())
    }

    fn rigid_scene() -> Result<Value> {
        let request = json!({
            "scene":{"version":2,"nodes":[{"type":"camera","name":"camera"}],"geometry":{"piece":{"attributes":{
                "POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}}},
            "options":{"name":"rig","dt":(1.0 / 240.0),"gravity":[0,0,0],"body":[
                {"geometry":"piece","shape":{"type":"box","size":[0.5,0.5,0.5]},
                 "translation":[-0.3,0.1,0],"velocity":[8,0,0]},
                {"geometry":"piece","shape":{"type":"box","size":[0.5,0.5,0.5]},
                 "translation":[0.3,0,0]},
                {"geometry":"piece","shape":{"type":"box","size":[0.5,0.5,0.5]},
                 "translation":[0.8,0,0]}]}
        });
        Ok(vork_std::sim::evaluate("rigid", &request.to_string())?["scene"].clone())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_repeat_runs_each_edited_velocity_step() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = rigid_scene()?;
        // The first sweep consumes the whole interval with no contacts.
        scene["buffers"]["rig_position"]["data"] = json!([[0,0,0], [2,0,0], [4,0,0]]);
        scene["materials"]["rig_free_velocity"]["inputs"]["gravity"] = json!([0, -24, 0]);
        // The edited tail has side effects after the clock reaches zero. An
        // unrolled repeat takes at most 32 sweeps.
        scene["simulation"]["repeats"][0].as_object_mut().unwrap().remove("until");
        scene["simulation"]["repeats"][0]["iterations"] = json!(32);
        let repeat = &scene["simulation"]["repeats"][0];
        let start = repeat["start"].as_u64().unwrap() as usize;
        let end = repeat["end"].as_u64().unwrap() as usize;
        let iterations = repeat["iterations"].as_u64().unwrap() as usize;
        let steps = scene["simulation"]["steps"].as_array_mut().unwrap();
        assert_eq!(steps[end - 1], "rig_advance_pose");
        steps[end - 1] = json!("rig_free_velocity");
        let mut unrolled = steps[..start].to_vec();
        for _ in 0..iterations {
            unrolled.extend_from_slice(&steps[start..end]);
        }
        unrolled.extend_from_slice(&steps[end..]);
        scene["programs"].as_object_mut().unwrap().remove("rig_advance_pose");
        scene["materials"].as_object_mut().unwrap().remove("rig_advance_pose");

        let columns = ["rig_velocity"];
        let actual = sample_columns(&r, &scene, &[1], 65536, &columns)?;
        scene["simulation"]["steps"] = json!(unrolled);
        scene["simulation"]["repeats"] = json!([]);
        let expected = sample_columns(&r, &scene, &[1], 65536, &columns)?;
        // Each body gets one velocity update before the repeat and one per sweep.
        let expected_y = -(iterations as f32 + 1.) * 24. / 240.;
        for velocity in expected[0][0].chunks_exact(3) {
            assert!((f32::from_bits(velocity[1]) - expected_y).abs() <= 1e-5);
        }
        assert_fields_close(&actual[0], &expected[0]);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_dense_pair_columns_share_class_pages_and_replay() -> Result<()> {
        let r = Renderer::new()?;
        let mut value = rigid_scene()?;
        value["buffers"]["rig_position"]["data"] =
            json!([[0., 0., 0.], [0.35, 0., 0.], [0.15, 0.3, 0.]]);
        let scene = v2::Scene::from_json(&serde_json::to_vec(&value)?)?;
        let decoded = crate::buffers::SceneBuffers::decode(&scene, std::path::Path::new("."))?;
        let attrs = ProgramBuffers::install(&r, &scene, &decoded)?;
        let spec = scene.simulation.as_ref().unwrap().repeats[0].grow.as_ref().unwrap();
        let mut classes = std::collections::BTreeMap::new();
        for name in &spec.buffers {
            let [span] = attrs.bindings[name].spans.as_slice() else { panic!("split grow column") };
            let floats = r.device.features().contains(wgpu::Features::SHADER_FLOAT32_ATOMIC)
                && scene.buffers[name].element_type == v2::BufferType::F32;
            if let Some(previous) = classes.insert(floats, span.page) {
                assert_eq!(previous, span.page, "the dense pile's seed fits one binding per class");
            }
        }
        let poses = sample_columns(&r, &value, &[0, 1, 2, 0, 2], 65536,
            &["rig_position", "rig_rotation", "rig_ccd_status"])?;
        assert_eq!(poses[2][2][0], u32::MAX, "the dense pile must not fail");
        assert_eq!(poses[2][2][4], u32::MAX, "the dense pile must certify its tick");
        assert_fields_close(&poses[0][..2], &poses[3][..2]);
        assert_fields_close(&poses[2][..2], &poses[4][..2]);
        Ok(())
    }

    fn grow_scene() -> Value {
        json!({
            "version":2,"nodes":[{"type":"camera","name":"camera"}],
            "buffers":{
                "capacity":{"type":"u32","dims":[1,1,1]},
                "required":{"type":"u32","dims":[1,1,1]},
                "column":{"type":"f32","dims":[1,1,1]},
                "result":{"type":"f32","dims":[1,1,1]}
            },
            "simulation":{"t0":0,"dt":1,"seed":0,"state":["capacity","required","column","result"],
                "init":["init"],"steps":["step"],"repeats":[{"start":0,"end":1,"iterations":1,
                    "grow":{"count":"required","buffers":["column"]}}]},
            "materials":{
                "init":{"program":"init","inputs":{"column":{"buffer":"column"},"capacity":{"buffer":"capacity"}}},
                "step":{"program":"step","inputs":{"required":{"buffer":"required"},"column":{"buffer":"column"},
                    "result":{"buffer":"result"}}}
            },
            "programs":{
                "init":{"source":"struct Inputs {}; void compute(ComputeContext c,Inputs i){capacity_store(0,column_count+column_dims.x);}","dispatch":1,"schedule":"simulation"},
                "step":{"source":"struct Inputs {}; void compute(ComputeContext c,Inputs i){required_store(0,3u); if(column_count>=3u){column_store(2,column_load(2)+0.25);result_store(0,column_load(2));}}","dispatch":1,"schedule":"simulation"}
            }
        })
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_failed_growth_restores_committed_columns() -> Result<()> {
        let r = Renderer::new()?;
        let mut value = rigid_scene()?;
        value["buffers"]["rig_position"]["data"] =
            json!([[0., 0., 0.], [0.35, 0., 0.], [0.15, 0.3, 0.]]);
        let scene = v2::Scene::from_json(&serde_json::to_vec(&value)?)?;
        let mut scratch = std::collections::BTreeSet::new();
        for (_, material, program) in scene.compute_materials() {
            let Some(unit) = program.bundled_compute.as_deref() else { continue };
            for &alias in vork_scene::libraries::attempt_scratch(unit) {
                let (_, name) = material.buffer_inputs().find(|(key, _)| *key == alias).unwrap();
                scratch.insert(name);
            }
        }
        with_repeat_word_compute(&r, &value, |compute, sim| {
            let mut cursor = Cursor::default();
            let advance = |cursor: &mut Cursor, tick| -> Result<()> {
                let mut encoder = r.device.create_command_encoder(&Default::default());
                compute.advance_submitting(&mut encoder, cursor,
                    vork_time::Request::Tick(tick, sim.t0.clone(), sim.dt.clone()), true)?;
                r.queue.submit([encoder.finish()]);
                Ok(())
            };
            let read_generation = |cursor: &Cursor| -> Result<std::collections::BTreeMap<String, Vec<u32>>> {
                let mut columns = std::collections::BTreeMap::new();
                for name in &sim.state {
                    if scratch.contains(name) { continue; }
                    let mut words = Vec::new();
                    for (page, offset, bytes) in compute.committed_column(cursor, name)? {
                        words.extend(read_words(&r, page, offset, (bytes / 4) as usize)?);
                    }
                    columns.insert(name.clone(), words);
                }
                Ok(columns)
            };
            advance(&mut cursor, 0)?;
            let before = read_generation(&cursor)?;
            contacts::GROW_ALLOCATION_CAP.set(Some(("grown simulation columns", 0)));
            let failed = advance(&mut cursor, 1);
            contacts::GROW_ALLOCATION_CAP.set(None);
            let error = failed.expect_err("overlapping boxes must overflow the seed arena");
            // Both placement and allocation can refuse the overflowing attempt.
            // Its writes must be rolled back at either failure point.
            assert!(error.to_string().contains("rig_required requires 3 rows"), "{error:#}");
            for (name, words) in read_generation(&cursor)? {
                assert_eq!(words, before[&name], "failed attempt leaked writes to {name}");
            }
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn substepped_fire_publishes_the_interval_burn() -> Result<()> {
        let r=Renderer::new()?;
        let options=json!({"name":"gas","dt":0.05,"boundary":"closed",
            "sources":[
                {"shape":"sphere","center":[0.375,0.375,0.375],"radius":0.45,"field":"temperature","operation":"add","value":20000},
                {"shape":"sphere","center":[0.375,0.375,0.375],"radius":0.45,"field":"fuel","operation":"add","value":10}
            ],
            "buoyancy":0,
            "domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.25}});
        let mut divided=scene(json!({}),options.clone())?;
        // Force one subdivision through the generic demand word. The fine
        // reference runs the unmodified smoke builder at the same sample times.
        divided["simulation"].as_object_mut().unwrap().remove("solvers");
        divided["programs"]["demand"]=json!({"dispatch":1,"schedule":"simulation",
            "source":"struct Inputs {}; void compute(ComputeContext c,Inputs i){if(control_load(2)<2u)control_atomic_max(0,2u);}"});
        divided["materials"]["demand"]=json!({"program":"demand","inputs":{"control":{"buffer":"gas_substeps"}}});
        let steps=divided["simulation"]["steps"].as_array_mut().unwrap();
        steps.push(json!("demand"));
        let end=steps.len();
        divided["simulation"]["repeats"][0]["end"]=json!(end);
        let mut options=options;
        options["dt"]=json!(0.025);
        let fine=scene(json!({}),options)?;
        let fields=["gas_density","gas_temperature","gas_fuel","gas_flame"];
        let expected=sample_columns(&r,&fine,&[1,2],4096,&fields)?;
        let actual=sample_columns(&r,&divided,&[1,0,1],4096,&fields)?;
        assert_fields_close(&actual[0],&actual[2]);
        assert_fields_close(&actual[0][..3],&expected[1][..3]);
        assert!(actual[0][3].iter().any(|&v|f32::from_bits(v)>0.));
        for (i,&value) in actual[0][3].iter().enumerate() {
            let mean=(f32::from_bits(expected[0][3][i])+f32::from_bits(expected[1][3][i]))*0.5;
            assert!((f32::from_bits(value)-mean).abs()<1e-5);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn numerical_retry_restores_the_tick_and_subdivides_only_its_range() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene=grow_scene();
        scene["buffers"]["control"]=json!({"type":"u32","data":[0,0,1]});
        scene["buffers"]["outer"]=json!({"type":"f32","data":[0.]});
        scene["simulation"]["state"].as_array_mut().unwrap().extend([json!("control"),json!("outer")]);
        scene["simulation"]["steps"].as_array_mut().unwrap().push(json!("outer"));
        scene["simulation"]["repeats"][0]["substeps"]=json!("control");
        scene["materials"]["step"]["inputs"]["control"]=json!({"buffer":"control"});
        scene["programs"]["step"]["source"]=json!("struct Inputs {}; void compute(ComputeContext c,Inputs i){
            required_store(0,3u); if(column_count<3u) return;
            control_atomic_max(0,uint(ceil(4.*c.dt)));
            column_store(2,column_load(2)+c.dt);
            result_store(0,result_load(0)+c.time*c.dt);
        }");
        scene["materials"]["outer"]=json!({"program":"outer","inputs":{"value":{"buffer":"outer"}}});
        scene["programs"]["outer"]=json!({"schedule":"simulation","dispatch":1,"source":
            "struct Inputs {}; void compute(ComputeContext c,Inputs i){value_store(0,value_load(0)+c.dt*c.dt);}"});
        let frames=sample_columns(&r,&scene,&[1,2,1],4096,&["column","result","outer","control"])?;
        for (state,tick) in frames.iter().zip([1u32,2,1]) {
            let close=|value:u32,target:f32|assert!((f32::from_bits(value)-target).abs()<1e-5);
            close(state[0][2],tick as f32);
            close(state[1][0],if tick==1 {0.375} else {1.75});
            close(state[2][0],tick as f32);
            assert_eq!(state[3][1..],[3,4]);
        }
        Ok(())
    }

    fn grow_repeat_scene() -> Value {
        let mut scene = grow_scene();
        scene["programs"]["reset"] = json!({"source":
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) { required_store(0, 0u); }",
            "schedule":"simulation","dispatch":1});
        scene["materials"]["reset"] = json!({"program":"reset","inputs":{"required":{"buffer":"required"}}});
        let step = scene["programs"]["step"]["source"].as_str().unwrap()
            .replace("required_store(0,3u);", "if (required_load(0) == 3u) return; publish_stop(3u);");
        scene["programs"]["step"]["source"] = json!(step);
        scene["programs"]["step"]["stop_output"] = json!("required");
        scene["simulation"]["steps"] = json!(["reset", "step"]);
        let repeat = &mut scene["simulation"]["repeats"][0];
        repeat["start"] = json!(1);
        repeat["end"] = json!(2);
        repeat["iterations"] = json!(32);
        repeat["until"] = json!({"buffer":"required","equals":3});
        scene
    }

    fn repeat_word_scene(iterations: u8, conditional: bool, body: &str) -> Value {
        let mut scene = grow_scene();
        scene["simulation"]["steps"] = json!(["step", "step", "step"]);
        scene["simulation"]["repeats"] = json!([{"start":1,"end":2,"iterations":iterations}]);
        if conditional {
            scene["simulation"]["repeats"][0]["until"] = json!({"buffer":"required","equals":3});
        }
        scene["programs"]["step"]["stop_output"] = json!("flag");
        scene["buffers"]["required"]["data"] = json!([3]);
        scene["materials"]["step"]["inputs"].as_object_mut().unwrap().remove("required");
        scene["materials"]["step"]["inputs"]["flag"] = json!({"buffer":"required"});
        scene["materials"]["step"]["inputs"]["other"] = json!({"buffer":"capacity"});
        scene["programs"]["step"]["source"] = json!(format!(
            "struct Inputs {{}}; void publish(uint index) {{publish_stop(index == 0u ? 3u : index);}} \
             void compute(ComputeContext c, Inputs i) {{{body}}}"
        ));
        scene
    }

    fn with_repeat_word_compute(
        r: &Renderer,
        value: &Value,
        run: impl FnOnce(&Compute, &v2::Simulation) -> Result<()>,
    ) -> Result<()> {
        let scene = v2::Scene::from_json(&serde_json::to_vec(value)?)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let attrs = ProgramBuffers::install(r, &scene, &decoded)?;
        let compute = Compute::test_install(r, &scene, base, Some(&attrs), &[], &[], &[],
            vork_time::Time::integer(1), 12.)?.context("missing simulation")?;
        run(&compute, scene.simulation.as_ref().unwrap())
    }

    #[test]
    #[ignore = "requires GPU and pinned Slang"]
    fn immutable_growth_demand_needs_one_receipt_per_generation() -> Result<()> {
        let r = Renderer::new()?;
        let mut value = grow_scene();
        value["programs"]["step"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i){result_store(0,float(required_load(0)));}");
        with_repeat_word_compute(&r, &value, |compute, sim| {
            assert!(compute.immutable_tick_demands);
            let mut cursor = Cursor::default();
            let mut encoder = r.device.create_command_encoder(&Default::default());
            let tick = |n| vork_time::Request::Tick(n, sim.t0.clone(), sim.dt.clone());
            let before = contacts::DEMAND_READS.get();
            compute.advance_submitting(&mut encoder, &mut cursor, tick(5), true)?;
            assert_eq!(contacts::DEMAND_READS.get() - before, 1);
            compute.advance_submitting(&mut encoder, &mut cursor, tick(2), true)?;
            assert_eq!(contacts::DEMAND_READS.get() - before, 2, "rewinding invalidates the old receipt");
            Ok(())
        })?;
        with_repeat_word_compute(&r, &grow_scene(), |compute, sim| {
            assert!(!compute.immutable_tick_demands);
            let mut cursor = Cursor::default();
            let mut encoder = r.device.create_command_encoder(&Default::default());
            let before = contacts::DEMAND_READS.get();
            compute.advance_submitting(&mut encoder, &mut cursor, vork_time::Request::Tick(3, sim.t0.clone(), sim.dt.clone()), true)?;
            assert_eq!(contacts::DEMAND_READS.get() - before, 4, "overflow retries once and every writer supplies a fresh receipt");
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn repeat_stop_accepts_helper_ternary_and_intermediate() -> Result<()> {
        let r = Renderer::new()?;
        for body in [
            "publish(c.id.x);",
            "publish_stop(c.frame == 0u ? 3u : c.frame);",
            "uint value = flag_load(c.id.x); publish_stop(value);",
        ] {
            let scene = repeat_word_scene(32, true, body);
            with_repeat_word_compute(&r, &scene, |_, _| Ok(()))?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn two_sweep_repeat_checks_before_the_second_sweep() -> Result<()> {
        let r = Renderer::new()?;
        let scene = repeat_word_scene(2, true, "publish(0u);");
        with_repeat_word_compute(&r, &scene, |compute, _| {
            assert!(compute.tick_runs.iter().any(|(_, stop, _)| stop.as_ref().is_some_and(|stop| stop.readbacks.is_some())));
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn single_sweep_condition_preserves_replay_batching() -> Result<()> {
        let r = Renderer::new()?;
        assert!(r.device.features().contains(wgpu::Features::TIMESTAMP_QUERY));
        let mut submission_counts = Vec::new();
        for conditional in [false, true] {
            let scene = repeat_word_scene(1, conditional, "publish(0u);");
            with_repeat_word_compute(&r, &scene, |compute, sim| {
                let mut cursor = Cursor::default();
                let mut encoder = r.device.create_command_encoder(&Default::default());
                let mut submissions = 0;
                let mut boundary = |encoder: &mut wgpu::CommandEncoder| {
                    submissions += 1;
                    let next = r.device.create_command_encoder(&Default::default());
                    let serial = r.queue.submit([std::mem::replace(encoder, next).finish()]);
                    r.wait(Some(serial)).unwrap();
                };
                let tick = |n| vork_time::Request::Tick(n, sim.t0.clone(), sim.dt.clone());
                compute.advance_with(&mut encoder, &mut cursor, tick(1), &mut boundary)?;
                assert!(cursor.executor.as_ref().and_then(|group| group.submission_ms).is_some(), "first tick must yield submission feedback");
                let group = cursor.executor.as_mut().unwrap();
                group.target = 4;
                group.warming_up = false;
                compute.advance_with(&mut encoder, &mut cursor, tick(5), &mut boundary)?;
                // The scheduler submits its final replay chunk. Publish any
                // trailing bookkeeping without counting it as a replay cut.
                let serial = r.queue.submit([encoder.finish()]);
                r.wait(Some(serial))?;
                assert!(submissions < 7, "measured ticks should batch, got {submissions} submissions");
                submission_counts.push(submissions);
                Ok(())
            })?;
        }
        assert_eq!(submission_counts[0], submission_counts[1]);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn repeat_until_publishes_only_successful_sweeps() -> Result<()> {
        let r = Renderer::new()?;
        let mut value = grow_repeat_scene();
        let tick = |value: &Value| -> Result<(u64, f32)> {
            let scene = v2::Scene::from_json(&serde_json::to_vec(value)?)?;
            let base = std::path::Path::new(".");
            let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
            let attrs = ProgramBuffers::install(&r, &scene, &decoded)?;
            let compute = Compute::test_install(&r, &scene, base, Some(&attrs), &[], &[], &[],
                vork_time::Time::integer(1), 2.)?.context("missing simulation")?;
            let mut cursor = Cursor::default();
            let mut encoder = r.device.create_command_encoder(&Default::default());
            compute.advance_submitting(&mut encoder, &mut cursor, 1., true)?;
            r.queue.submit([encoder.finish()]);
            let span = &attrs.bindings["result"].spans[0];
            let value = read_words(&r, &attrs.storage[span.page as usize], u64::from(span.offset) * 4, 1)?[0];
            Ok((cursor.publications["result"], f32::from_bits(value)))
        };
        // A post-loop writer makes the demand at the stop fence provisional.
        // The suffix clears it, so the original one-row generation must fit.
        let mut cleared = value.clone();
        cleared["simulation"]["steps"] = json!(["reset", "step", "reset"]);
        let (_, still_seed) = tick(&cleared)?;
        assert!(still_seed.abs() <= 1e-5);
        // The same overflowing early stop can leave independent suffix writes
        // on the encoder. Both attempts execute the suffix; only one publishes.
        let mut suffix = value.clone();
        suffix["simulation"]["steps"] = json!(["reset", "step", "after"]);
        suffix["programs"]["after"] = json!({"source":
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) { result_store(0, result_load(0) + 1.0); }",
            "schedule":"simulation","dispatch":1});
        suffix["materials"]["after"] = json!({"program":"after","inputs":{"result":{"buffer":"result"}}});
        let (revisions, with_suffix) = tick(&suffix)?;
        assert_eq!(revisions, 2);
        assert!((with_suffix - 1.25).abs() <= 1e-5);

        let (short, result) = tick(&value)?;
        value["simulation"]["repeats"][0].as_object_mut().unwrap().remove("until");
        let (full, reference) = tick(&value)?;
        // The first attempt overflows. Its revisions roll back with its writes.
        assert_eq!(short, 1, "the first successful sweep satisfies until");
        assert_eq!(full, 32, "all fixed sweeps of the successful attempt publish");
        assert!((result - 0.25).abs() <= 1e-5);
        assert!((result - reference).abs() <= 1e-5);
        Ok(())
    }

    fn capped_grow_renderer() -> Result<Renderer> {
        grow_renderer_with_stage_limit(27)
    }

    fn grow_renderer_with_stage_limit(bindings: u32) -> Result<Renderer> {
        let mut r = Renderer::new()?;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let limits = wgpu::Limits {
            max_storage_buffers_per_shader_stage: bindings,
            max_storage_buffer_binding_size: 4096,
            ..adapter.limits()
        };
        (r.device, r.queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))?;
        r.adapter_info = adapter.get_info();
        r.errors = crate::gpu_memory::Errors::install(&r.device, Default::default());
        let cache_mode = crate::pipelines::Mode::for_device(
            crate::DeviceMode::Hardware, r.adapter_info.backend,
            &r.device,
        );
        r.compiler = crate::pipelines::Compiler::general(&r.device, &r.disk_cache, &r.adapter_info, cache_mode);
        Ok(r)
    }

    fn three_grow_columns(demand: &str) -> Value {
        let mut value = grow_scene();
        let names = ["column", "second", "third"];
        for (index, name) in names.into_iter().enumerate() {
            value["buffers"][name] = json!({
                "type":"f32","dims":[170,1,1],"data":vec![index as f32 + 0.25; 170],
            });
            value["materials"]["step"]["inputs"][name] = json!({"buffer":name});
        }
        value["simulation"]["state"] = json!(["capacity","required","result","column","second","third"]);
        value["simulation"]["repeats"][0]["grow"]["buffers"] = json!(names);
        value["programs"]["step"]["source"] = json!(format!(
            "struct Inputs {{}}; void compute(ComputeContext c, Inputs i) {{
                uint need = {demand};
                required_store(0,need);
                if (column_count >= need)
                    result_store(0,column_load(0)+2.*previous_second_load(0)+4.*previous_third_load(0));
            }}"
        ));
        value
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn init_demand_preserves_writes_and_seed_dimensions_on_rewind() -> Result<()> {
        let r = capped_grow_renderer()?;
        let mut value = grow_scene();
        value["materials"]["init"]["inputs"]["required"] = json!({"buffer":"required"});
        value["programs"]["init"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i) {
            required_store(0,2u); capacity_store(0,column_count + column_dims.x); column_store(1,7.0);
        }");
        value["programs"]["step"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i) {
            required_store(0,2u); result_store(0,column_load(1));
        }");
        let samples = sample_columns(&r, &value, &[1,0,1], 4096, &["capacity","result"])?;
        for sample in [&samples[0], &samples[2]] {
            assert_eq!(sample[0][0], 2);
            assert!((f32::from_bits(sample[1][0]) - 7.0).abs() <= 1e-5);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn exact_demand_searches_past_a_refused_combined_page() -> Result<()> {
        let r = capped_grow_renderer()?;
        let mut scene = grow_scene();
        scene["buffers"]["second"] = scene["buffers"]["column"].clone();
        scene["materials"]["step"]["inputs"]["second"] = json!({"buffer":"second"});
        scene["simulation"]["state"].as_array_mut().unwrap().push(json!("second"));
        scene["simulation"]["repeats"][0]["grow"]["buffers"] = json!(["column","second"]);
        scene["programs"]["step"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i) {
            required_store(0,16u); column_store(15,0.5); second_store(15,1.0);
            result_store(0,column_load(15)+second_load(15));
        }");
        contacts::GROW_ROLE_ATTEMPTS.with_borrow_mut(Vec::clear);
        contacts::GROW_ALLOCATION_CAP.set(Some(("grown simulation columns", 64)));
        let sample = sample_columns(&r, &scene, &[1], 4096, &["result"]);
        contacts::GROW_ALLOCATION_CAP.set(None);
        assert!((f32::from_bits(sample?[0][0][0]) - 1.5).abs() <= 1e-5);
        contacts::GROW_ROLE_ATTEMPTS.with_borrow(|sizes| assert_eq!(sizes, &[128,64,64]));
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_retries_minimum_after_allocation_refusal() -> Result<()> {
        let r = grow_renderer_with_stage_limit(4)?;
        let mut value = grow_scene();
        value["programs"]["step"]["source"] = json!(
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) {
                uint need = required_load(0) == 0u ? 64u : 65u;
                required_store(0,need);
                if (column_count >= need) {
                    float next = previous_column_load(0) + 0.25;
                    column_store(0,next);
                    result_store(0,next);
                }
            }"
        );
        for (label, limit) in [
            ("grown simulation columns", 260),
            ("previous simulation columns", 260),
            // The packed undo page also saves the required and result words.
            ("uncommitted simulation tick", 268),
        ] {
            contacts::GROW_ROLE_ATTEMPTS.with_borrow_mut(Vec::clear);
            contacts::GROW_ALLOCATION_CAP.set(Some((label, limit)));
            let samples = sample_columns(&r, &value, &[1, 2], 4096, &["result"]);
            contacts::GROW_ALLOCATION_CAP.set(None);
            let samples = samples?;
            for (sample, expected) in samples.iter().zip([0.25, 0.5]) {
                assert!((f32::from_bits(sample[0][0]) - expected).abs() <= 1e-5, "{label}");
            }
            contacts::GROW_ROLE_ATTEMPTS.with_borrow(|sizes| {
                assert!(sizes.iter().any(|&bytes| bytes > limit) && sizes.last() == Some(&limit), "{label}: {sizes:?}");
            });
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_preferred_falls_back_at_every_reservation_ordinal() -> Result<()> {
        let r = capped_grow_renderer()?;
        let mut value = grow_scene();
        value["programs"]["step"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i) {
            uint need = required_load(0) == 0u ? 16u : 17u;
            required_store(0,need);
            column_store(0,previous_column_load(0)+0.25);
            result_store(0,float(column_count)+column_load(0));
        }");
        let run = |ordinal| -> Result<f32> {
            contacts::FAIL_PREFERRED.set(ordinal);
            let samples = sample_columns(&r, &value, &[1,2], 4096, &["result"]);
            contacts::FAIL_PREFERRED.set(None);
            Ok(f32::from_bits(samples?[1][0][0]))
        };
        assert!((run(None)? - 18.5).abs() < 1e-5);
        let count = contacts::PREFERRED_ORDINAL.get();
        assert!(count >= 5, "expected pages, undo, binding records and bind groups");
        for ordinal in 1..=count {
            assert!((run(Some(ordinal))? - 17.5).abs() < 1e-5, "reservation {ordinal}/{count}");
        }
        Ok(())
    }

    /// A preferred layout whose search exhausts its budget must not stop
    /// growth: the exact demand gets its own search.
    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_preferred_planning_budget_falls_back_to_exact_demand() -> Result<()> {
        let r = capped_grow_renderer()?;
        let mut value = grow_scene();
        value["programs"]["step"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i) {
            uint need = required_load(0) == 0u ? 16u : 17u;
            required_store(0,need);
            column_store(0,previous_column_load(0)+0.25);
            result_store(0,float(column_count)+column_load(0));
        }");
        contacts::EXHAUST_PREFERRED_PLANNING.set(true);
        let samples = sample_columns(&r, &value, &[1, 2], 4096, &["result"]);
        contacts::EXHAUST_PREFERRED_PLANNING.set(false);
        // Tick two wants 17 rows and prefers 18; the exact demand is admitted.
        assert!((f32::from_bits(samples?[1][0][0]) - 17.5).abs() < 1e-5);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_packing_respects_each_pass_previous_readers() -> Result<()> {
        let r = grow_renderer_with_stage_limit(4)?;
        let mut value = grow_scene();
        let names = ["column", "second", "third", "fourth"];
        for (index, name) in names.into_iter().enumerate() {
            value["buffers"][name] = json!({
                "type":"f32","dims":[170,1,1],"data":vec![index as f32 + 0.25; 170],
            });
            value["materials"]["step"]["inputs"][name] = json!({"buffer":name});
        }
        value["buffers"]["result"]["dims"] = json!([2,1,1]);
        value["simulation"]["state"] = json!(["capacity","required","result","column","second","third","fourth"]);
        value["simulation"]["repeats"][0]["grow"]["buffers"] = json!(names);
        value["simulation"]["steps"] = json!(["step", "other"]);
        value["materials"]["other"] = value["materials"]["step"].clone();
        value["materials"]["other"]["program"] = json!("other");
        value["programs"]["other"] = value["programs"]["step"].clone();
        // At 510 rows two columns fit per page. Each pass can bind two current
        // grow pages but can only afford one of those pages as previous state.
        for (pass, written, previous, result) in [
            ("step", "column", "previous_column_load(0) + previous_third_load(0)", 0),
            ("other", "second", "previous_second_load(0) + previous_fourth_load(0)", 1),
        ] {
            value["programs"][pass]["source"] = json!(format!(
                "struct Inputs {{}}; void compute(ComputeContext c, Inputs i) {{
                    required_store(0,510u);
                    if (column_count >= 510u) {{
                        {written}_store(0,{written}_load(0)+1.);
                        result_store({result},column_load(0)+second_load(0)+third_load(0)+fourth_load(0)+{previous});
                    }}
                }}"
            ));
        }
        let samples = sample_columns(&r, &value, &[1, 0, 1], 4096, &["result"])?;
        for index in [0, 2] {
            for (&word, expected) in samples[index][0].iter().zip([10.5, 13.5]) {
                assert!((f32::from_bits(word) - expected).abs() <= 1e-5);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_packing_shares_previous_bindings() -> Result<()> {
        let r = grow_renderer_with_stage_limit(4)?;
        // The control/result page leaves three slots. 340 rows fit on one
        // grow page, 510 fit on two, and the preferred 680 would need three.
        let value = three_grow_columns("required_load(0) == 0u ? 340u : 510u");
        let samples = sample_columns(&r, &value, &[1, 2, 0, 2], 4096, &["result"])?;
        for index in [0, 1, 3] {
            assert!((f32::from_bits(samples[index][0][0]) - 11.75).abs() <= 1e-5);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_rising_demand_reallocates_geometrically() -> Result<()> {
        let r = capped_grow_renderer()?;
        let mut value = grow_scene();
        value["programs"]["step"]["source"] = json!(
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) {
                uint need = required_load(0) + 1u;
                required_store(0,need);
                if (column_count >= need) result_store(0,float(need));
            }"
        );
        contacts::GROW_ALLOCATIONS.set(0);
        contacts::RELOCATED_BYTES.set(0);
        let samples = sample_columns(&r, &value, &[64], 4096, &["result"])?;
        assert!((f32::from_bits(samples[0][0][0]) - 64.).abs() <= 1e-5);
        let allocations = contacts::GROW_ALLOCATIONS.get();
        // Check the amortized growth contract: an eighth of spare capacity
        // bounds cumulative prefix copies to roughly eight final extents.
        assert!(contacts::RELOCATED_BYTES.get() <= 9 * 64 * 4);
        assert!(allocations < 32, "allocated on {allocations} of 64 ticks");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_undo_excludes_unrelated_read_only_state() -> Result<()> {
        let r = capped_grow_renderer()?;
        let mut value = grow_scene();
        value["buffers"]["read_only"] = json!({"type":"f32","dims":[127,1,1]});
        value["simulation"]["state"].as_array_mut().unwrap().push(json!("read_only"));
        value["programs"]["reader"] = json!({"source":"struct Inputs {}; void compute(ComputeContext c,Inputs i) {
            result_store(0,result_load(0)+read_only_load(0)); }","dispatch":1,"schedule":"simulation"});
        value["materials"]["reader"] = json!({"program":"reader","inputs":{
            "result":{"buffer":"result"},"read_only":{"buffer":"read_only"}}});
        value["simulation"]["steps"].as_array_mut().unwrap().push(json!("reader"));
        let scene = v2::Scene::from_json(&serde_json::to_vec(&value)?)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let attrs = ProgramBuffers::install(&r,&scene,&decoded)?;
        let compute = Compute::test_install(&r,&scene,base,Some(&attrs),&[],&[],&[],
            vork_time::Time::integer(24),2.)?.unwrap();
        let span = &attrs.bindings["read_only"].spans[0];
        let start = u64::from(span.offset)*4;
        let end = start + u64::from(span.count)*4;
        let bytes: u64 = compute.transaction_ranges.iter().filter(|(p,_,_)| *p == span.page as usize)
            .map(|&(_,offset,size)| end.min(offset+size).saturating_sub(start.max(offset))).sum();
        assert_eq!(bytes,0,"read-only state overlaps an undo copy");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_reserves_split_animated_inputs_before_writes() -> Result<()> {
        let r = capped_grow_renderer()?;
        let mut value = grow_scene();
        value["materials"]["step"]["inputs"]["amount"] = json!(1.);
        value["programs"]["step"]["source"] = json!("struct Inputs {float amount=1.;};
            void compute(ComputeContext c, Inputs i) {required_store(0,2u); result_store(0,i.amount);}");
        value["animation"] = json!([{"tracks":[{"path":["materials","step","inputs","amount"],
            "keys":[[0,1],[1,9]]}]}]);
        let scene = v2::Scene::from_json(&serde_json::to_vec(&value)?)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let attrs = ProgramBuffers::install(&r, &scene, &decoded)?;
        let compute = Compute::test_install(&r, &scene, base, Some(&attrs), &[], &[], &[],
            vork_time::Time::integer(1), 2.)?.unwrap();
        let mut cursor = Cursor::default();
        let advance = |cursor: &mut Cursor, time| -> Result<()> {
            let mut encoder = r.device.create_command_encoder(&Default::default());
            compute.advance_paged(&mut encoder, cursor, time, 16, |_| {})?;
            r.queue.submit([encoder.finish()]);
            Ok(())
        };
        contacts::ASSERT_NO_ATTEMPT_ALLOCATIONS.set(true);
        struct ResetTrace;
        impl Drop for ResetTrace {
            fn drop(&mut self) { contacts::ASSERT_NO_ATTEMPT_ALLOCATIONS.set(false); }
        }
        let _trace = ResetTrace;
        advance(&mut cursor, 1.)?;
        contacts::GROW_ALLOCATION_CAP.set(Some(("simulation sampled inputs", 0)));
        let refused = advance(&mut cursor, 2.);
        contacts::GROW_ALLOCATION_CAP.set(None);
        assert!(format!("{:#}", refused.unwrap_err()).contains("simulation sampled inputs"));
        assert_eq!(cursor.simulation, Some(1));
        let span = &attrs.bindings["result"].spans[0];
        let sample = || -> Result<f32> { Ok(f32::from_bits(read_words(&r, &attrs.storage[span.page as usize],
            u64::from(span.offset)*4, 1)?[0])) };
        assert!((sample()? - 1.).abs() < 1e-5);
        advance(&mut cursor, 2.)?;
        assert!((sample()? - 9.).abs() < 1e-5);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_refuses_over_budget_before_allocating_pages() -> Result<()> {
        let r = grow_renderer_with_stage_limit(4)?;
        let value = three_grow_columns("680u");
        contacts::GROW_ALLOCATIONS.set(0);
        let error = sample_columns(&r, &value, &[1], 4096, &["result"])
            .err().context("over-budget pass unexpectedly accepted 680 rows")?;
        let diagnostic = format!("{error:#}");
        assert!(diagnostic.contains("compute step") && diagnostic.contains("4 bindings per stage")
            && diagnostic.contains("4096 bytes per binding"), "{diagnostic}");
        assert_eq!(contacts::GROW_ALLOCATIONS.get(), 0, "rejected layout allocated GPU pages");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_seed_and_retry_pair_unequal_columns() -> Result<()> {
        let r = capped_grow_renderer()?;
        let mut value = grow_scene();
        let names = ["column", "other_large", "small_a", "small_b"];
        // 2k, 2k, k, k at k=170 fit one seed page and two pages at scale two.
        // At k=340, the same case needs two pages at install.
        for k in [170, 340] {
            for (i, name) in names.iter().enumerate() {
                let rows = if i < 2 { 2*k } else { k };
                value["buffers"][name] = json!({"type":"f32","dims":[rows,1,1],"data": vec![i as f32 + 0.25; rows]});
                value["materials"]["step"]["inputs"][name] = json!({"buffer":name});
            }
            value["simulation"]["state"] = json!(["capacity","required","result","column","other_large","small_a","small_b"]);
            value["simulation"]["repeats"][0]["grow"]["buffers"] = json!(names);
            let demand = 340;
            value["programs"]["step"]["source"] = json!(format!(
                "struct Inputs {{}}; void compute(ComputeContext c,Inputs i) {{required_store(0,{demand}u);
                 if(small_a_count>={demand}u) result_store(0,previous_column_load(0)+2.*other_large_load(0)+
                 4.*previous_small_a_load(0)+8.*small_b_load(0));}}"));
            let scene = v2::Scene::from_json(&serde_json::to_vec(&value)?)?;
            let decoded = crate::buffers::SceneBuffers::decode(&scene, std::path::Path::new("."))?;
            let attrs = ProgramBuffers::install(&r, &scene, &decoded)?;
            let pages: BTreeSet<_> = names.iter().map(|name| attrs.bindings[*name].spans[0].page).collect();
            assert_eq!(pages.len(), if k == 170 {1} else {2});
            let states = sample_columns(&r, &value, &[1, 0, 1], 4096, &["result"])?;
            for tick in [0, 2] { assert!((f32::from_bits(states[tick][0][0]) - 37.75).abs() <= 1e-5); }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_callback_error_keeps_authored_signature_across_page_sizes() -> Result<()> {
        let r = capped_grow_renderer()?;
        let mut value = grow_scene();
        for index in 0..10 {
            let name = format!("extra_{index}");
            value["buffers"][&name] = json!({"type":"u32","dims":[1,1,1]});
            value["simulation"]["state"].as_array_mut().unwrap().push(json!(name));
            value["materials"]["step"]["inputs"][&name] = json!({"buffer":name});
        }
        let mut scene = v2::Scene::from_json(&serde_json::to_vec(&value)?)?;
        let program = scene.programs.get_mut("step").unwrap();
        program.sim_callback = Some(v2::SimCallback::named("rigid_force").unwrap());
        program.callback_origin = Some("authored_force".into());
        program.source = Some("import sim; public struct Inputs {}; public float3 force(Point p, Inputs i) { return missing_force; }".into());
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        for page_bytes in [4096, 4] {
            let attrs = ProgramBuffers::install_with_page_limit(&r, &scene, &decoded, page_bytes)?;
            let error = prepare(&r, &scene, base, Some(&attrs), &[])
                .err().context("preparation accepted a malformed callback")?;
            let diagnostic = format!("{error:#}");
            assert!(diagnostic.contains("authored_force must export public float3 force(Point p, Inputs i)"), "{diagnostic}");
            assert!(diagnostic.contains("missing_force"), "{diagnostic}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_columns_fit_the_device_stage_budget_and_retry() -> Result<()> {
        let r = capped_grow_renderer()?;
        let mut value = grow_scene();
        let mut step = String::from(
            "struct Inputs { float bias = 0.25; }; void compute(ComputeContext c, Inputs i) { required_store(0,3u); if (column_count < 3u) return; float total = 0.;",
        );
        let mut grow = Vec::new();
        for index in 0..32 {
            let name = if index == 0 { "column".into() } else { format!("column_{index:02}") };
            value["buffers"][&name] = json!({"type":"f32","dims":[1,1,1],"data":[0.25]});
            value["materials"]["step"]["inputs"][&name] = json!({"buffer":name});
            if index != 0 {
                value["simulation"]["state"].as_array_mut().unwrap().push(json!(name));
            }
            grow.push(name.clone());
            use std::fmt::Write as _;
            let read = if index % 2 == 0 { format!("previous_{name}") } else { name.clone() };
            write!(step, "{name}_store(2,{read}_load(0)+i.bias); total += {name}_load(2);")?;
        }
        step.push_str("result_store(0,total);}");
        value["simulation"]["repeats"][0]["grow"]["buffers"] = json!(grow);
        value["programs"]["step"]["source"] = json!(step);
        let samples = sample_columns(&r, &value, &[0, 1, 0, 1], 4096, &["capacity", "result"])?;
        assert_eq!(samples[0][0][0], 2, "init must see one seed row and one declared element");
        for index in [0, 2] {
            assert!(f32::from_bits(samples[index][1][0]).abs() <= 1e-5);
        }
        for index in [1, 3] {
            assert!((f32::from_bits(samples[index][1][0]) - 16.).abs() <= 1e-5);
        }
        // At scale 97, ten whole columns fit in each 4 KiB page. Verify
        // current and previous reads after splitting and again after rewind.
        value["programs"]["step"]["source"] = json!(step.replace("required_store(0,3u)", "required_store(0,97u)"));
        let split = sample_columns(&r, &value, &[1, 0, 1], 4096, &["result"])?;
        for index in [0, 2] {
            assert!((f32::from_bits(split[index][0][0]) - 16.).abs() <= 1e-5);
        }
        // Each column fits at 513 rows, but 32 current pages alone exceed
        // the stage budget before the previous-state bindings are counted.
        value["programs"]["step"]["source"] = json!(step.replace("required_store(0,3u)", "required_store(0,513u)"));
        let error = sample_columns(&r, &value, &[1], 4096, &["result"])
            .err().context("over-budget pass unexpectedly accepted 513 rows")?;
        let diagnostic = format!("{error:#}");
        assert!(diagnostic.contains("compute step") && diagnostic.contains("4096 bytes per binding")
            && diagnostic.contains("27 bindings"), "{diagnostic}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn grow_history_seed_placement_matches_compiled_reflection() -> Result<()> {
        let r = capped_grow_renderer()?;
        let make_scene = |cols: &[(&str, u32)], step_source: &str| -> Value {
            let mut value = grow_scene();
            value["buffers"]["result"] = json!({"type":"u32","dims":[1,1,1],"data":[0]});
            let mut state = vec![json!("capacity"), json!("required"), json!("result")];
            let mut grow_names = Vec::new();
            value["materials"]["step"]["inputs"] = json!({
                "required": {"buffer": "required"},
                "result": {"buffer": "result"},
            });
            value["materials"]["init"]["inputs"] = json!({
                "capacity": {"buffer": "capacity"},
                "column": {"buffer": cols[0].0},
            });
            value["programs"]["init"]["source"] = json!(
                "struct Inputs {}; void compute(ComputeContext c, Inputs i) { capacity_store(0, column_count); }"
            );
            for &(name, init_val) in cols {
                value["buffers"][name] = json!({"type":"u32","dims":[1,1,1],"data":[init_val]});
                value["materials"]["step"]["inputs"][name] = json!({"buffer": name});
                state.push(json!(name));
                grow_names.push(name);
            }
            value["simulation"]["state"] = json!(state);
            value["simulation"]["repeats"][0]["grow"]["buffers"] = json!(grow_names);
            value["programs"]["step"]["source"] = json!(step_source);
            value
        };
        let run_case = |renderer: &Renderer, value: &Value, base: &std::path::Path, col_a: &str, col_b: &str, expect_split: bool, expected_result: u32| -> Result<()> {
            let scene = v2::Scene::from_json(&serde_json::to_vec(value)?)?;
            let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
            let mut seed = ProgramBuffers::prepare_seed(renderer, &scene, &decoded, 4096, renderer.device.features())?;
            let (prepared, pages) = admit_seed(renderer, &scene, base, &mut seed, &[], &Default::default(), |s| s.reserve(renderer))?;
            let attrs = seed.install(pages);
            let page_a = attrs.bindings[col_a].spans[0].page;
            let page_b = attrs.bindings[col_b].spans[0].page;
            assert_eq!(page_a != page_b, expect_split, "seed page split mismatch for ({col_a}={page_a}, {col_b}={page_b})");
            let compute = Compute::install(renderer, &scene, base, Some(&attrs), &prepared, None, &[], &[], &[],
                vork_time::Time::integer(24), 2., None, None, None, &[], &Default::default())?.unwrap();
            let sim = scene.simulation.as_ref().unwrap();
            let mut cursor = compute.cursor.lock().unwrap();
            contacts::GROW_PIPELINE_REBUILDS.set(0);
            let mut encoder = renderer.device.create_command_encoder(&Default::default());
            compute.advance(&mut encoder, &mut cursor, vork_time::Request::Tick(1, sim.t0.clone(), sim.dt.clone()))?;
            renderer.queue.submit([encoder.finish()]);
            assert_eq!(contacts::GROW_PIPELINE_REBUILDS.get(), 0, "runtime growth rebuilt pipelines despite aligned seed");
            assert!(cursor.contact_storage.capacities(&compute)[0] >= 8, "expected runtime growth");
            let mut out = Vec::new();
            for (page, offset, bytes) in compute.committed_column(&cursor, "result")? {
                out.extend(read_words(renderer, page, offset, (bytes / 4) as usize)?);
            }
            assert_eq!(out[0], expected_result);
            Ok(())
        };

        // 1. Prefix-colliding aliases: reading previous_a_b_load must not mark `a` as history.
        let prefix = make_scene(
            &[("a", 3), ("a_b", 5)],
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) {
                required_store(0, 8u);
                if (a_count >= 8u) {
                    a_store(0, a_load(0) + 1u);
                    a_b_store(0, previous_a_b_load(0) + 10u);
                    result_store(0, a_load(0) + previous_a_b_load(0) * 100u);
                }
            }",
        );
        run_case(&r, &prefix, std::path::Path::new("."), "a", "a_b", true, 504)?;

        // 2. Comment mentioning previous_a_load must not split seed pages.
        let comment = make_scene(
            &[("a", 3), ("b", 5)],
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) {
                // previous_a_load(0) is only in a comment
                required_store(0, 8u);
                if (a_count >= 8u) {
                    a_store(0, a_load(0) + 1u);
                    result_store(0, a_load(0) + b_load(0) * 10u);
                }
            }",
        );
        run_case(&r, &comment, std::path::Path::new("."), "a", "b", false, 54)?;

        // 3. Imported helper reading previous_a_load must split seed pages even though source omits previous_.
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("helper.slang"), "uint read_history(uint i) { return previous_a_load(i); }\n")?;
        let imported = make_scene(
            &[("a", 3), ("b", 5)],
            "#include \"helper.slang\"\nstruct Inputs {}; void compute(ComputeContext c, Inputs i) {
                required_store(0, 8u);
                if (a_count >= 8u) {
                    a_store(0, read_history(0) + 2u);
                    result_store(0, a_load(0) + b_load(0) * 10u);
                }
            }",
        );
        run_case(&r, &imported, dir.path(), "a", "b", true, 55)?;

        // 4. Tight stage budget (3 slots: 1 fixed + 1 shared grow + 1 shared previous) falls back to unsplit.
        let tight = grow_renderer_with_stage_limit(3)?;
        run_case(&tight, &prefix, std::path::Path::new("."), "a", "a_b", false, 504)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_grow_history_seed_matches_runtime_growth_without_rebuilds() -> Result<()> {
        let r = Renderer::new()?;
        let value = rigid_scene()?;
        let scene = v2::Scene::from_json(&serde_json::to_vec(&value)?)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let mut seed = ProgramBuffers::seed(&r, &scene, &decoded)?;
        let (prepared, pages) = admit_seed(&r, &scene, base, &mut seed, &[], &Default::default(), |s| s.reserve(&r))?;
        let attrs = seed.install(pages);
        let compute = Compute::install(&r, &scene, base, Some(&attrs), &prepared, None, &[], &[], &[],
            vork_time::Time::integer(24), 2., None, None, None, &[], &Default::default())?.unwrap();
        let sim = scene.simulation.as_ref().unwrap();
        let grow = sim.repeats.iter().find_map(|rep| rep.grow.as_ref()).context("missing rigid grow")?;
        let history_ranges: BTreeSet<_> = compute.previous_state.ranges.iter()
            .map(|&(_, page, offset, _)| (page, offset)).collect();
        let mut history_pages = BTreeSet::new();
        let mut non_history_pages = BTreeSet::new();
        for name in &grow.buffers {
            let span = &attrs.bindings[name].spans[0];
            let key = (span.page as usize, u64::from(span.offset) * 4);
            if history_ranges.contains(&key) {
                history_pages.insert(span.page);
            } else {
                non_history_pages.insert(span.page);
            }
        }
        assert!(!history_pages.is_empty(), "expected rigid history grow columns");
        assert!(history_pages.is_disjoint(&non_history_pages),
            "rigid seed mixed history {history_pages:?} and non-history {non_history_pages:?} pages");
        let seed_rows = compute.arenas[0].seed_rows();
        let mut cursor = compute.cursor.lock().unwrap();
        contacts::GROW_PIPELINE_REBUILDS.set(0);
        for tick in 1..=8 {
            let mut encoder = r.device.create_command_encoder(&Default::default());
            compute.advance(&mut encoder, &mut cursor, vork_time::Request::Tick(tick, sim.t0.clone(), sim.dt.clone()))?;
            r.queue.submit([encoder.finish()]);
        }
        assert!(cursor.contact_storage.capacities(&compute)[0] > seed_rows, "expected rigid contact growth");
        assert_eq!(contacts::GROW_PIPELINE_REBUILDS.get(), 0, "rigid contact growth triggered pipeline rebuilds");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_growth_rewind_preserves_init_dimensions() -> Result<()> {
        let r = Renderer::new()?;
        for value in [grow_scene(), grow_repeat_scene()] {
            let states = sample_columns(&r, &value, &[0, 1, 0], 65536, &["capacity", "result"])?;
            assert_eq!(states[0][0][0], 2);
            assert!((f32::from_bits(states[1][1][0]) - 0.25).abs() <= 1e-5);
            assert_eq!(states[2][0][0], states[0][0][0], "rewind must expose declared dimensions to init");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_growth_checkpoint_is_found_by_a_fresh_session() -> Result<()> {
        let r = Renderer::new()?;
        for value in [grow_scene(), grow_repeat_scene()] {
            check_growth_checkpoint(&r, &value)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn split_growth_checkpoint_is_found_by_a_fresh_session() -> Result<()> {
        check_growth_checkpoint(&capped_grow_renderer()?, &split_growth_scene())
    }

    /// Three 600-row columns (two with history, one without): the history class
    /// shares one page on an ordinary device (2 pages total), and splits across
    /// separate pages under the capped renderer's 4096-byte bindings (3 pages).
    fn split_growth_scene() -> Value {
        let mut value = grow_repeat_scene();
        let names = ["column", "second", "third"];
        for name in names {
            value["buffers"][name] = json!({"type":"f32","dims":[200,1,1]});
            value["materials"]["step"]["inputs"][name] = json!({"buffer":name});
        }
        value["simulation"]["state"] = json!(["capacity","required","result","column","second","third"]);
        let repeat = &mut value["simulation"]["repeats"][0];
        repeat["grow"]["buffers"] = json!(names);
        repeat["until"]["equals"] = json!(600);
        value["programs"]["step"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i) {
            if(required_load(0)==600u) return; publish_stop(600u); if(column_count<600u) return;
            column_store(599,previous_column_load(599)+0.125); second_store(599,previous_second_load(599)+0.125);
            third_store(599,column_load(599)+second_load(599)); result_store(0,third_load(599));}");
        value
    }

    /// A checkpoint holds logical columns, so another page packing of the
    /// same state resumes it. Generated accessors and the simulation engine
    /// decide what the state is, so a change to either re-simulates.
    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn checkpoint_resumes_across_packing_but_not_engine_semantics() -> Result<()> {
        let wide = Renderer::new()?;
        let capped = capped_grow_renderer()?;
        let value = split_growth_scene();
        let scene = v2::Scene::from_json(&serde_json::to_vec(&value)?)?;
        let sim = scene.simulation.as_ref().unwrap();
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let cache = tempfile::tempdir()?;
        // This device's own engine, adapter and driver identity, as a renderer opens it.
        let store = disk_cache::Store::new(&wide.adapter_info, &wide.device).rooted(cache.path().to_owned());
        // A fresh session seeks to the checkpoint tick: (result, pages, ticks simulated).
        let session = |r: &Renderer, store: disk_cache::Store| -> Result<(f32, usize, u64)> {
            let attrs = ProgramBuffers::install(r, &scene, &decoded)?;
            let mut compute = Compute::test_install(r, &scene, base, Some(&attrs), &[], &[], &[],
                vork_time::Time::integer(1), 70.)?.context("missing simulation")?;
            compute.checkpoint_store = store;
            let mut cursor = Cursor::default();
            let mut encoder = r.device.create_command_encoder(&Default::default());
            let saved = compute.advance(&mut encoder, &mut cursor,
                vork_time::Request::Tick(CHECKPOINT_INTERVAL, sim.t0.clone(), sim.dt.clone()))?;
            r.queue.submit([encoder.finish()]);
            if let Some(saved) = saved {
                let (tx, rx) = std::sync::mpsc::channel();
                for buffer in &saved.buffers {
                    let tx = tx.clone();
                    buffer.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
                }
                drop(tx);
                r.wait(None)?;
                for result in rx { result?; }
                saved.publish();
            }
            r.wait(None)?;
            let pages: BTreeSet<_> = ["column", "second", "third"].iter().map(|name| {
                let binding = &attrs.bindings[*name];
                let span = &binding.spans[0];
                let column = (span.page as usize, u64::from(span.offset) * 4, u64::from(span.count * binding.width) * 4);
                cursor.contact_storage.range(&compute.pages, column).0.clone()
            }).collect();
            let span = &attrs.bindings["result"].spans[0];
            let result = f32::from_bits(read_words(r, &attrs.storage[span.page as usize],
                u64::from(span.offset) * 4, 1)?[0]);
            Ok((result, pages.len(), cursor.replay_ticks))
        };
        let (expected, wide_pages, simulated) = session(&wide, store.clone())?;
        assert_eq!(simulated, u64::from(CHECKPOINT_INTERVAL));
        let (restored, capped_pages, simulated) = session(&capped, store.clone())?;
        assert!(
            capped_pages > wide_pages,
            "the capped device must split columns across more pages than the wide device (wide={wide_pages}, capped={capped_pages})"
        );
        assert_eq!(simulated, 0, "another packing of the same logical state must resume the checkpoint");
        assert!((restored - expected).abs() <= 1e-5, "{restored} vs {expected}");

        super::ACCESSOR_REVISION.store(1, std::sync::atomic::Ordering::Relaxed);
        let accessors = session(&wide, store.clone());
        super::ACCESSOR_REVISION.store(0, std::sync::atomic::Ordering::Relaxed);
        let (result, _, simulated) = accessors?;
        assert_eq!(simulated, u64::from(CHECKPOINT_INTERVAL), "changed accessors must not resume older state");
        assert!((result - expected).abs() <= 1e-5);

        let (result, _, simulated) = session(&wide, store.with_simulation_engine(b"another engine"))?;
        assert_eq!(simulated, u64::from(CHECKPOINT_INTERVAL), "another engine must not resume older state");
        assert!((result - expected).abs() <= 1e-5);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn sparse_halo_growth_checkpoint_preserves_directory_fields_and_history() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = grow_scene();
        // A one-tile seed activates a center and its six face neighbors.
        // Each admitted tile owns 8^3 voxels; its directory and field have
        // independent element types and the same required-tile receipt.
        scene["buffers"]["directory"] = json!({"type":"u32","dims":[1,1,1]});
        scene["buffers"]["column"]["dims"] = json!([512,1,1]);
        scene["simulation"]["state"].as_array_mut().unwrap().push(json!("directory"));
        scene["simulation"]["repeats"][0]["grow"]["buffers"] = json!(["directory","column"]);
        scene["materials"]["step"]["inputs"]["directory"] = json!({"buffer":"directory"});
        scene["programs"]["step"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c,Inputs i) {
            required_store(0,7u);
            for (uint tile=0u;tile<7u;++tile) {
                directory_store(tile,tile+1u);
                uint voxel=tile*512u+511u;
                column_store(voxel,previous_column_load(voxel)+0.25);
            }
            result_store(0,column_load(directory_load(6u)*512u-1u));
        }");
        check_growth_checkpoint(&r, &scene)
    }

    fn check_growth_checkpoint(r: &Renderer, value: &Value) -> Result<()> {
        let scene = v2::Scene::from_json(&serde_json::to_vec(value)?)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let install = || -> Result<_> {
            let attrs = ProgramBuffers::install(r, &scene, &decoded)?;
            let compute = Compute::test_install(r, &scene, base, Some(&attrs), &[], &[], &[],
                vork_time::Time::integer(1), 70.)?.context("missing simulation")?;
            Ok((attrs, compute))
        };
        let cache = tempfile::tempdir()?;
        let seek = |compute: &Compute, cursor: &mut Cursor, tick| -> Result<_> {
            let mut encoder = r.device.create_command_encoder(&Default::default());
            let sim = scene.simulation.as_ref().unwrap();
            let saved = compute.advance(&mut encoder, cursor,
                vork_time::Request::Tick(tick, sim.t0.clone(), sim.dt.clone()))?;
            r.queue.submit([encoder.finish()]);
            if let Some(saved) = saved {
                let (tx, rx) = std::sync::mpsc::channel();
                for buffer in &saved.buffers {
                    let tx = tx.clone();
                    buffer.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
                }
                drop(tx);
                r.wait(None)?;
                for result in rx { result?; }
                saved.publish();
            }
            Ok(())
        };
        let read_result = |attrs: &ProgramBuffers| -> Result<f32> {
            let span = &attrs.bindings["result"].spans[0];
            Ok(f32::from_bits(read_words(r, &attrs.storage[span.page as usize],
                u64::from(span.offset) * 4, 1)?[0]))
        };
        let (attrs, mut compute) = install()?;
        compute.checkpoint_store = disk_cache::Store::for_test(cache.path().to_owned());
        seek(&compute, &mut Cursor::default(), CHECKPOINT_INTERVAL + 1)?;
        let expected = read_result(&attrs)?;
        assert!((expected - 16.25).abs() <= 1e-5);

        let (fresh_attrs, mut fresh) = install()?;
        fresh.checkpoint_store = compute.checkpoint_store.clone();
        let mut cursor = Cursor::default();
        contacts::GROW_ALLOCATION_CAP.set(Some(("uncommitted simulation tick", 0)));
        let exact = seek(&fresh, &mut cursor, CHECKPOINT_INTERVAL);
        let continuation = exact.as_ref().ok().map(|_| seek(&fresh, &mut cursor, CHECKPOINT_INTERVAL + 1));
        contacts::GROW_ALLOCATION_CAP.set(None);
        exact?;
        assert!(continuation.unwrap().is_err(), "continuation must admit its writable ranges");
        assert_eq!(cursor.simulation, Some(CHECKPOINT_INTERVAL));
        assert!((read_result(&fresh_attrs)? - 16.0).abs() <= 1e-5);
        cursor.replay_ticks = 0;
        let sim = scene.simulation.as_ref().unwrap();
        fresh.plan_requests(&mut cursor, [CHECKPOINT_INTERVAL, CHECKPOINT_INTERVAL + 1].into_iter()
            .map(|tick| vork_time::Request::Tick(tick, sim.t0.clone(), sim.dt.clone())))?;
        seek(&fresh, &mut cursor, CHECKPOINT_INTERVAL + 1)?;
        assert_eq!(cursor.replay_ticks, 1, "only the tick after the grown checkpoint should replay");
        assert!((read_result(&fresh_attrs)? - expected).abs() <= 1e-5);
        // The successor used the same placement and size as the pinned tick.
        std::fs::remove_file(fresh.checkpoint_path(CHECKPOINT_INTERVAL).unwrap())?;
        seek(&fresh, &mut cursor, CHECKPOINT_INTERVAL)?;
        assert_eq!(cursor.replay_ticks, 1);
        assert!((read_result(&fresh_attrs)? - 16.0).abs() <= 1e-5);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn gpu_only_simulation_scrub_cache_avoids_tick_zero_rewind() -> Result<()> {
        let r = Renderer::new()?;
        let value = split_growth_scene();
        let scene = v2::Scene::from_json(&serde_json::to_vec(&value)?)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let attrs = ProgramBuffers::install(&r, &scene, &decoded)?;
        let mut compute = Compute::test_install(&r, &scene, base, Some(&attrs), &[], &[], &[],
            vork_time::Time::integer(1), 64.)?.context("missing simulation")?;
        compute.gpu_only_checkpoints = true;
        let sim = scene.simulation.as_ref().unwrap();
        let seek = |cursor: &mut Cursor, tick: u32| -> Result<()> {
            let mut encoder = r.device.create_command_encoder(&Default::default());
            let _ = compute.advance(&mut encoder, cursor,
                vork_time::Request::Tick(tick, sim.t0.clone(), sim.dt.clone()))?;
            r.queue.submit([encoder.finish()]);
            r.wait(None)?;
            Ok(())
        };
        let read_result = || -> Result<f32> {
            let span = &attrs.bindings["result"].spans[0];
            Ok(f32::from_bits(read_words(&r, &attrs.storage[span.page as usize],
                u64::from(span.offset) * 4, 1)?[0]))
        };

        let mut cursor = Cursor::default();
        seek(&mut cursor, 48)?;
        assert_eq!(cursor.replay_ticks, 48);
        assert!((read_result()? - 12.0).abs() <= 1e-5);

        // Backward scrub to tick 20 should restore tick 16 from scrub_cache and replay only 4 ticks.
        cursor.replay_ticks = 0;
        seek(&mut cursor, 20)?;
        assert_eq!(cursor.replay_ticks, 4, "backward scrub should restore tick 16 from scrub cache");
        assert!((read_result()? - 5.0).abs() <= 1e-5);

        // Forward scrub back to previously visited tick 48 should hit scrub_cache with 0 replayed ticks.
        cursor.replay_ticks = 0;
        seek(&mut cursor, 48)?;
        assert_eq!(cursor.replay_ticks, 0, "forward scrub to cached tick 48 should replay 0 ticks");
        assert!((read_result()? - 12.0).abs() <= 1e-5);

        // Dirtying simulation clears stale scrub snapshots so rewind starts from seed.
        cursor.simulation_dirty = true;
        cursor.replay_ticks = 0;
        seek(&mut cursor, 20)?;
        assert_eq!(cursor.replay_ticks, 20, "dirty simulation must ignore stale scrub snapshots");
        assert!((read_result()? - 5.0).abs() <= 1e-5);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_undersized_clip_arena_holds_certified_pose() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = rigid_scene()?;
        let grow = scene["simulation"]["repeats"][0]["grow"]["buffers"].as_array().unwrap().clone();
        for name in grow {
            let dim = &mut scene["buffers"][name.as_str().unwrap()]["dims"][0];
            *dim = json!(dim.as_u64().unwrap() * 3);
        }
        scene["buffers"]["rig_position"]["data"] = json!([[-0.2,0.1,0],[0.2,0,0],[0.8,0,0]]);
        scene["buffers"]["rig_capacities"]["data"][1] = json!(1);
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let poses = sample_columns(&r, &scene, &[0, 1, 2], 65536, &["rig_position", "rig_rotation"])?;
        let capacity = warnings.snapshot().into_iter().find(|w| w.code == "rigid_contact_capacity")
            .context("missing undersized rigid clip diagnostic")?;
        assert_eq!(capacity.requested["storage"], "clip vertices per polygon");
        assert_eq!(capacity.requested["tick"], 0);
        assert_eq!(capacity.requested["required"], 8);
        assert_fields_close(&poses[1], &poses[0]);
        assert_fields_close(&poses[2], &poses[0]);
        Ok(())
    }

    #[test]
    #[ignore = "requires an L4 and pinned Slang"]
    fn unknown_replay_dispatches_fit_submission_budget() -> Result<()> {
        forced_replay(false, 1, false)
    }

    #[test]
    #[ignore = "requires an L4 and pinned Slang"]
    fn early_exit_repeated_replay_fits_submission_budget() -> Result<()> {
        forced_replay(true, 1, false)
    }

    #[test]
    #[ignore = "requires an L4 and pinned Slang"]
    fn long_replay_reuses_submission_queries() -> Result<()> {
        forced_replay(true, 256, false)
    }

    #[test]
    #[ignore = "requires an L4 and pinned Slang"]
    fn cheap_prefix_isolates_unseen_heavy_tiles() -> Result<()> {
        forced_replay(false, 1, true)
    }

    #[test]
    #[ignore = "requires an L4 and pinned Slang"]
    fn cheap_dependent_frames_share_submissions() -> Result<()> {
        frame_seek(false, true)
    }

    #[test]
    #[ignore = "requires an L4 and pinned Slang"]
    fn unseen_heavy_frame_runs_alone_during_seek() -> Result<()> {
        frame_seek(true, true)
    }

    #[test]
    #[ignore = "requires an L4 and pinned Slang"]
    fn unseen_heavy_independent_frame_runs_alone_during_seek() -> Result<()> {
        frame_seek(true, false)
    }

    #[test]
    #[ignore = "requires an L4 and pinned Slang"]
    fn unseen_heavy_shutter_tiles_run_alone_during_seek() -> Result<()> {
        let r = Renderer::new()?;
        let mut fixture = json!({
            "version":2, "nodes":[], "render":{"motion_blur":{"shutter":1}},
            "buffers":{"state":{"type":"u32","data":[0]},
                "p":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}},
            "geometry":{"mesh":{"attributes":{"POSITION":"p"}}},
            "simulation":{"t0":0,"dt":1,"seed":0,"state":["state"],"init":["init"],"steps":["step"]},
            "materials":{"init":{"program":"init","inputs":{"state":{"buffer":"state"}}},
                "step":{"program":"step","inputs":{"state":{"buffer":"state"}}}},
            "programs":{"init":{"dispatch":1,"schedule":"simulation","source":
                "struct Inputs {}; void compute(ComputeContext c, Inputs i){state_store(0,0u);}"},
                "step":{"dispatch":1,"schedule":"simulation","source":
                "struct Inputs {}; void compute(ComputeContext c, Inputs i){state_store(0,state_load(0)+1u);}"}}
        });
        for index in 0..4 {
            let name = format!("pose_{index}");
            fixture["materials"][&name] = json!({"program":name,"inputs":{"p":{"buffer":"p"},"state":{"buffer":"state"}}});
            fixture["programs"][&name] = json!({"dispatch":1,"schedule":"frame","source":format!(
                "struct Inputs {{}}; void compute(ComputeContext c, Inputs i) {{
                    float3 p = p_load(0);
                    p.x += (c.time + float(state_load(0))) * 0.01;
                    if (frac(c.time) != 0.0) {{
                        uint x = asuint(p.z) + 1u;
                        [loop] for(uint n=0;n<3000000;n++){{x=(x^(x>>11))*1664525u+{}u;}}
                        p.y += 1.0;
                        p.z = float(x & 255u) * 0.000001;
                    }}
                    p_store(0,p);
                }}", 1013904223 + index)});
        }
        let scene = v2::from_test_value(fixture)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let attrs = ProgramBuffers::install(&r, &scene, &decoded)?;
        let compute = Compute::test_install(&r, &scene, base, Some(&attrs), &[], &[], &[],
            vork_time::Time::integer(1), 10.)?.unwrap();
        assert!(compute.frame_reads_simulation);
        let p = &attrs.bindings["p"].spans[0];
        let read_pose = || -> Result<[f32; 2]> {
            let words = read_words(&r, &attrs.storage[p.page as usize], u64::from(p.offset) * 4, 2)?;
            Ok([f32::from_bits(words[0]), f32::from_bits(words[1])])
        };
        let check_pose = |expected_x: f32, expected_y: f32| -> Result<()> {
            let [x, y] = read_pose()?;
            assert!((x - expected_x).abs() < 0.00001 && (y - expected_y).abs() < 0.00001,
                "seek pose ({x}, {y}) differs from ({expected_x}, {expected_y})");
            Ok(())
        };
        let mut cursor = Cursor::default();
        let mut encoder = r.device.create_command_encoder(&Default::default());
        compute.advance_submitting(&mut encoder, &mut cursor, 8., true)?;
        r.wait(Some(r.queue.submit([encoder.finish()])))?;
        check_pose(2.88, 0.)?;

        // The nominal seek has run these kernels at integer times. Only the
        // shutter work takes their heavy branch, so that cost is still unseen.
        let mut encoder = r.device.create_command_encoder(&Default::default());
        let mut probe = SubmissionTimer::new(&compute);
        let mut counts = Vec::new();
        let mut longest = 0_f64;
        probe.stamp(&mut encoder, false);
        let mut submit = |encoder: &mut wgpu::CommandEncoder| {
            let slot = probe.next;
            probe.finish(encoder, 1, compute.timestamp_period);
            let next = r.device.create_command_encoder(&Default::default());
            r.wait(Some(r.queue.submit([std::mem::replace(encoder, next).finish()]))).unwrap();
            longest = longest.max(probe.slots[slot].1.value().unwrap());
            counts.push(read_pose().unwrap()[1]);
            probe.stamp(encoder, false);
        };
        compute.advance_with(&mut encoder, &mut cursor, 8.25, &mut submit)?;
        submit(&mut encoder);
        eprintln!("longest shutter seek submission {longest:.3} ms, cumulative pose tiles {counts:?}");
        assert_eq!(counts, [1., 2., 3., 4., 4.], "unmeasured shutter tiles must be submitted alone");
        assert!(longest <= constants::SAMPLE_GROUP_GPU_MS);
        check_pose(2.89, 4.)?;
        compute.advance_submitting(&mut encoder, &mut cursor, 8., true)?;
        r.wait(Some(r.queue.submit([encoder.finish()])))?;
        check_pose(2.88, 0.)
    }

    fn frame_seek(heavy: bool, dependent: bool) -> Result<()> {
        let r = Renderer::new()?;
        let mut fixture = json!({
            "version":2,"nodes":[], "buffers":{"state":{"type":"u32","data":[0]},"seen":{"type":"u32","data":[0]}},
            "simulation":{"t0":0,"dt":1,"seed":0,"state":["state"],"init":["init"],"steps":["step"]},
            "materials":{"init":{"program":"init","inputs":{"state":{"buffer":"state"}}},
                "step":{"program":"step","inputs":{"state":{"buffer":"state"}}},
                "frame":{"program":"frame","inputs":{"state":{"buffer":"state"},"seen":{"buffer":"seen"}}}},
            "programs":{"init":{"dispatch":1,"schedule":"simulation","source":"struct Inputs {}; void compute(ComputeContext c, Inputs i){state_store(0,0u);}"},
                "step":{"dispatch":1,"schedule":"simulation","source":
                "struct Inputs {}; void compute(ComputeContext c, Inputs i){state_store(0,state_load(0)+1u);}"},
                "frame":{"dispatch":1,"schedule":"frame","source":
                "struct Inputs {}; void compute(ComputeContext c, Inputs i){seen_store(0,seen_load(0)+state_load(0));}"}}
        });
        if heavy {
            fixture["buffers"]["seen"]["data"] = json!([0, 1, 0]);
            fixture["programs"]["frame"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i){
                uint x=seen_load(1); [loop] for(uint n=0;n<3000000;n++){x=(x^(x>>11))*1664525u+1013904223u;}
                seen_store(1,x);seen_store(2,seen_load(2)+1u);seen_store(0,seen_load(0)+state_load(0));}");
        }
        if !dependent {
            for section in ["materials", "programs"] {
                for name in ["init", "step"] {
                    fixture[section].as_object_mut().unwrap().remove(name);
                }
            }
            fixture.as_object_mut().unwrap().remove("simulation");
            fixture["materials"]["frame"]["inputs"].as_object_mut().unwrap().remove("state");
            let source = fixture["programs"]["frame"]["source"].as_str().unwrap().replace("state_load(0)", "uint(c.time)");
            fixture["programs"]["frame"]["source"] = json!(source);
        }
        let scene = v2::from_test_value(fixture)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let attrs = ProgramBuffers::install(&r, &scene, &decoded)?;
        let compute = Compute::test_install(&r, &scene, base, Some(&attrs), &[], &[], &[],
            vork_time::Time::integer(1), 257.)?.unwrap();
        assert_eq!(compute.frame_reads_simulation, dependent);
        let mut cursor = Cursor::default();
        let mut encoder = r.device.create_command_encoder(&Default::default());
        let mut submissions = 1;
        let target = if heavy { 8 } else { 256 };
        let seen = &attrs.bindings["seen"].spans[0];
        let state = dependent.then(|| &attrs.bindings["state"].spans[0]);
        let mut probe = heavy.then(|| SubmissionTimer::new(&compute));
        let mut longest = 0_f64;
        let mut pending = std::collections::VecDeque::new();
        if let Some(timer) = &probe { timer.stamp(&mut encoder, false); }
        let mut first_frame = false;
        compute.advance_with(&mut encoder, &mut cursor, target as f32, |encoder| {
            submissions += 1;
            let next = r.device.create_command_encoder(&Default::default());
            if let Some(timer) = &mut probe {
                let slot = timer.next;
                timer.finish(encoder, 1, compute.timestamp_period);
                let serial = r.queue.submit([std::mem::replace(encoder, next).finish()]);
                if !first_frame {
                    let frames = read_words(&r, &attrs.storage[seen.page as usize], u64::from(seen.offset + 2)*4, 1).unwrap()[0];
                    if frames > 0 {
                        let ticks = state.map_or(0, |state| {
                            read_words(&r, &attrs.storage[state.page as usize], u64::from(state.offset)*4, 1).unwrap()[0]
                        });
                        assert_eq!((frames, ticks), (1, 0), "unmeasured frame shared solver work");
                        first_frame = true;
                    }
                }
                pending.push_back((slot, serial));
                if pending.len() == REPLAY_SLOTS {
                    let (oldest, serial) = pending.pop_front().unwrap();
                    r.wait(Some(serial)).unwrap();
                    longest = longest.max(timer.slots[oldest].1.value().unwrap());
                }
                timer.stamp(encoder, false);
            } else {
                r.queue.submit([std::mem::replace(encoder, next).finish()]);
            }
        })?;
        // Include the trailing encoder in the independent seek measurement.
        // On the old path it contains the entire seek.
        if !dependent {
            let timer = probe.as_mut().unwrap();
            let slot = timer.next;
            timer.finish(&mut encoder, 1, compute.timestamp_period);
            let serial = r.queue.submit([encoder.finish()]);
            pending.push_back((slot, serial.clone()));
            r.wait(Some(serial))?;
        } else {
            r.wait(Some(r.queue.submit([encoder.finish()])))?;
        }
        assert_eq!(read_words(&r, &attrs.storage[seen.page as usize], u64::from(seen.offset)*4, 1)?, [target*(target+1)/2]);
        eprintln!("seek through frame {target}, dependent {dependent}, {submissions} submissions");
        if let Some(timer) = &mut probe {
            for (slot, _) in pending {
                longest = longest.max(timer.slots[slot].1.value().unwrap());
            }
            eprintln!("longest frame replay submission {longest:.3} ms");
            assert!(first_frame && longest <= constants::SAMPLE_GROUP_GPU_MS);
        } else { assert!(submissions < 200); }
        Ok(())
    }

    fn forced_replay(repeated: bool, ticks: u32, prefix: bool) -> Result<()> {
        let r = Renderer::new()?;
        let mut scene_json = json!({
            "version":2,"nodes":[],"buffers":{"state":{"type":"u32","data":[1]}},
            "simulation":{"t0":0,"dt":1,"seed":0,"init":["init"],"state":["state"],"steps":["step"]},
            "materials":{"init":{"program":"init","inputs":{"state":{"buffer":"state"}}},
                "step":{"program":"step","inputs":{"state":{"buffer":"state"}}}},
            "programs":{"init":{"dispatch":1,"schedule":"simulation","source":
                "struct Inputs {}; void compute(ComputeContext c, Inputs i) { state_store(0,1u); }"},
                "step":{"dispatch":1,"schedule":"simulation","source":
                "struct Inputs {}; void compute(ComputeContext c, Inputs i) { uint x=state_load(0); [loop] for(uint n=0;n<3000000;n++){x=(x^(x>>11))*1664525u+1013904223u;} state_store(0,x); }"}}
        });
        if prefix {
            scene_json["buffers"]["state"]["data"] = json!([1, 0, 0]);
            let heavy = scene_json["programs"]["step"]["source"].as_str().unwrap()
                .replace("state_store(0,x);", "state_store(0,x);state_store(2,state_load(2)+1u);");
            scene_json["programs"]["step"]["source"] = json!(heavy);
            scene_json["programs"]["cheap"] = scene_json["programs"]["step"].clone();
            scene_json["programs"]["cheap"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i){state_store(1,state_load(1)+1u);}");
            scene_json["materials"]["cheap"] = scene_json["materials"]["step"].clone();
            scene_json["materials"]["cheap"]["program"] = json!("cheap");
            let mut steps = vec!["cheap"; 32];
            steps.push("step");
            scene_json["simulation"]["steps"] = json!(steps);
        }
        if repeated {
            let source = scene_json["programs"]["step"]["source"].as_str().unwrap()
                .replace("uint x=state_load(0);", "uint x=state_load(0); if(x==1u){state_store(0,2u);return;}");
            scene_json["programs"]["step"]["source"] = json!(if ticks > 1 {source.replace("3000000", "8")} else {source});
            scene_json["simulation"]["steps"] = json!(vec!["step"; 32]);
        } else {
            let material = scene_json["materials"]["step"].clone();
            for index in 1..if prefix { 4 } else { 32 } {
                let name = format!("step_{index}");
                scene_json["materials"][&name] = material.clone();
                if prefix {
                    let mut program = scene_json["programs"]["step"].clone();
                    program["source"] = json!(program["source"].as_str().unwrap()
                        .replace("1013904223u", &format!("{}u", 1013904223 + index)));
                    scene_json["programs"][&name] = program;
                    scene_json["materials"][&name]["program"] = json!(name);
                    scene_json["simulation"]["steps"].as_array_mut().unwrap().push(json!(name));
                }
            }
        }
        let scene = v2::from_test_value(scene_json)?;
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let attrs = ProgramBuffers::install(&r, &scene, &decoded)?;
        let compute = Compute::test_install(&r, &scene, base, Some(&attrs), &[], &[], &[],
            vork_time::Time::integer(24), 2.)?.context("missing simulation")?;
        let mut cursor = Cursor::default();
        let mut encoder = r.device.create_command_encoder(&Default::default());
        cursor.measure_tick = prefix;
        let state = &attrs.bindings["state"].spans[0];
        let mut progress = [0, 0];
        let mut largest_prefix = 0;
        let mut probe = SubmissionTimer::new(&compute);
        let mut times = Vec::new();
        let mut previous = Vec::new();
        probe.stamp(&mut encoder, false);
        compute.advance_with(&mut encoder, &mut cursor, ticks as f32, |encoder| {
            probe.finish(encoder, 1, compute.timestamp_period);
            let next = r.device.create_command_encoder(&Default::default());
            let serial = r.queue.submit([std::mem::replace(encoder, next).finish()]);
            if prefix {
                let words = read_words(&r, &attrs.storage[state.page as usize], u64::from(state.offset)*4 + 4, 2).unwrap();
                if words[1] > progress[1] {
                    assert_eq!(words[..], [progress[0], progress[1] + 1], "first heavy tile must be alone");
                }
                largest_prefix = largest_prefix.max(words[0] - progress[0]);
                progress.copy_from_slice(&words);
            }
            previous.push(serial);
            // Independent instrumentation also uses a fixed ring. Before reuse
            // wait for the oldest submission only.
            if previous.len() == REPLAY_SLOTS {
                r.wait(Some(previous.remove(0))).unwrap();
                times.push(probe.slots[probe.next].1.value().unwrap());
            }
            probe.stamp(encoder, false);
        })?;
        let serial = r.queue.submit([encoder.finish()]);
        r.wait(Some(serial))?;
        for offset in REPLAY_SLOTS - previous.len()..REPLAY_SLOTS {
            times.push(probe.slots[(probe.next + offset) % REPLAY_SLOTS].1.value().unwrap());
        }
        if prefix {
            assert_eq!(progress, [32, 4]);
            assert!(largest_prefix >= 4);
            let tick = cursor.measured_tick_ms().context("missing whole tick")?;
            let total: f64 = times.iter().sum();
            eprintln!("split tick {tick:.3} ms, independent submission sum {total:.3} ms");
            assert!((tick - total).abs() < total * 0.05);
        }
        let group = cursor.executor.as_ref().unwrap();
        let ring = group.timer.as_ref().unwrap();
        assert_eq!(ring.slots.len(), REPLAY_SLOTS);
        if ticks > 1 {
            let original_queries = ring.queries.clone();
            let mut encoder = r.device.create_command_encoder(&Default::default());
            compute.advance_submitting(&mut encoder, &mut cursor, (ticks + 1) as f32, true)?;
            let serial = r.queue.submit([encoder.finish()]);
            r.wait(Some(serial))?;
            assert_eq!(cursor.executor.as_ref().unwrap().timer.as_ref().unwrap().queries, original_queries);
        }
        let longest = times.iter().copied().fold(0., f64::max);
        eprintln!("{ticks} ticks, repeated {repeated}, {} submissions, longest {longest:.3} ms, {REPLAY_SLOTS} query pairs", times.len());
        if ticks == 1 { assert!(times.iter().sum::<f64>() > constants::SAMPLE_GROUP_GPU_MS); }
        else { assert!(times.len() > REPLAY_SLOTS && times.len() < ticks as usize * 32); }
        assert!(longest <= constants::SAMPLE_GROUP_GPU_MS);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_undersized_pair_arena_holds_certified_pose() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = rigid_scene()?;
        let grow = scene["simulation"]["repeats"][0]["grow"]["buffers"].as_array().unwrap().clone();
        for name in grow {
            let dim = &mut scene["buffers"][name.as_str().unwrap()]["dims"][0];
            *dim = json!(dim.as_u64().unwrap() * 3);
        }
        // Two candidates in tick zero, one allowed by the active limit.
        scene["buffers"]["rig_position"]["data"] = json!([[-0.3,0.1,0],[0.15,0,0],[0.56,0,0]]);
        scene["buffers"]["rig_capacities"]["data"][0] = json!(1);
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let poses = sample_columns(&r, &scene, &[0, 1, 2], 65536, &["rig_position", "rig_rotation"])?;
        let warnings = warnings.snapshot();
        let capacity = warnings.iter().find(|w| w.code == "rigid_contact_capacity")
            .context("missing undersized rigid pair diagnostic")?;
        assert_eq!(capacity.requested["storage"], "pairs");
        assert_eq!(capacity.requested["tick"], 0);
        assert_eq!(capacity.requested["required"], 2);
        assert_fields_close(&poses[1], &poses[0]);
        assert_fields_close(&poses[2], &poses[0]);
        Ok(())
    }

    /// Audit 202's execution oracle (restored after audit 214): a failure
    /// recorded right after pair emission, or after the advance limit, in
    /// tick 0 is reported for that tick and holds the starting pose; without
    /// it the struck body moves. Admission refuses such a writer in a scene,
    /// so this internal fixture installs the solver's passes directly.
    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_failure_recorded_mid_tick_holds_pose() -> Result<()> {
        const FAILURE: &str = "struct Inputs {};
void compute(ComputeContext ctx, Inputs inputs) {
    ccd_status_atomic_min(1, ctx.id.x);
    ccd_status_atomic_exchange(2, 5);
    ccd_status_atomic_exchange(3, 0);
    ccd_status_atomic_compare_exchange(0, 0xffffffff, ctx.frame);
}";
        let r = Renderer::new()?;
        let control = sample_columns(&r, &rigid_scene()?, &[0, 1], 65536, &["rig_position"])?;
        let moved = (f32::from_bits(control[1][0][0]) - f32::from_bits(control[0][0][0])).abs();
        assert!(moved > 1e-3, "control body moved only {moved} m");
        for step in ["rig_query_1", "rig_advance_limit"] {
            let mut scene = rigid_scene()?;
            scene["programs"]["record_failure"] = json!({"source":FAILURE,"schedule":"simulation","dispatch":1});
            scene["materials"]["record_failure"] = json!({"program":"record_failure","inputs":{"ccd_status":{"buffer":"rig_ccd_status"}}});
            let steps = scene["simulation"]["steps"].as_array_mut().unwrap();
            let at = steps.iter().position(|s| s == step).unwrap() + 1;
            steps.insert(at, json!("record_failure"));
            for repeat in scene["simulation"]["repeats"].as_array_mut().unwrap() {
                for field in ["start", "end"] {
                    let i = repeat[field].as_u64().unwrap();
                    if i as usize >= at { repeat[field] = json!(i + 1); }
                }
            }
            let warnings = crate::warnings::Collector::quiet();
            let _scope = warnings.enter();
            let poses = sample_columns(&r, &scene, &[0, 1, 2], 65536, &["rig_position", "rig_rotation"])?;
            let failure = warnings.snapshot().into_iter().find(|w| w.code == "rigid_invalid_bvh")
                .with_context(|| format!("no failure reported after {step}"))?;
            assert_eq!(failure.requested["tick"], 0, "after {step}");
            assert_eq!(failure.requested["body"], 0, "after {step}");
            assert_fields_close(&poses[1], &poses[0]);
            assert_fields_close(&poses[2], &poses[0]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn collider_ending_tick_counts_dispatches_and_resolves_timestamps() -> Result<()> {
        let r = Renderer::new()?;
        let mut scene = v2::Scene::from_json(&serde_json::to_vec(&rigid_scene()?)?)?;
        let sim = scene.simulation.as_mut().unwrap();
        sim.steps = ["rig_free_velocity", "rig_begin_tick", "rig_publish_0"].map(str::to_owned).into();
        sim.repeats.clear();
        // Exercise the replay scheduler without introducing a mesh install
        // dependency. A separate render exercises the real collider kernel.
        scene.programs.get_mut("rig_publish_0").unwrap().bundled_compute =
            Some("sim/rigid_sample_collider".into());
        let base = std::path::Path::new(".");
        let decoded = crate::buffers::SceneBuffers::decode(&scene, base)?;
        let attrs = ProgramBuffers::install(&r, &scene, &decoded)?;
        let compute = Compute::test_install(&r, &scene, base, Some(&attrs), &[], &[], &[],
            vork_time::Time::integer(24), 2.)?.context("missing simulation")?;
        let sim = scene.simulation.as_ref().unwrap();
        let tick = vork_time::Request::Tick(1, sim.t0.clone(), sim.dt.clone());
        for timed in [false, true] {
            let mut cursor = Cursor::default();
            if !timed {
                cursor.disable_timestamps = true;
            } else if !r.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                continue;
            }
            let mut encoder = r.device.create_command_encoder(&Default::default());
            let mut submissions = 0;
            compute.advance_with(&mut encoder, &mut cursor, tick.clone(), |encoder| {
                submissions += 1;
                let replacement = r.device.create_command_encoder(&Default::default());
                r.queue.submit([std::mem::replace(encoder, replacement).finish()]);
            })?;
            assert!((1..=3).contains(&submissions));
            let submission = r.queue.submit([encoder.finish()]);
            r.wait(Some(submission))?;
            if timed {
                let timer = cursor.executor.as_mut().unwrap().timer.as_mut().unwrap();
                assert!(timer.slots.iter_mut().any(|(_, cost, _)| cost.value().is_some()));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_contacts_survive_backward_and_direct_seek() -> Result<()> {
        let r = Renderer::new()?;
        let scene = &rigid_scene()?;
        let fields = ["rig_position", "rig_rotation", "rig_ccd_status"];
        let history = sample_columns(&r, scene, &[0,1,2,3,4,5,6,7,8,4,8,7], 65536, &fields)?;
        let direct = sample_columns(&r, scene, &[8], 65536, &fields)?;
        let mut fixed = (*scene).clone();
        fixed["simulation"]["repeats"][0].as_object_mut().unwrap().remove("until");
        fixed["simulation"]["repeats"][0]["iterations"] = json!(32);
        let full = sample_columns(&r, &fixed, &[8], 65536, &fields)?;
        for (status, what) in [(&history[8][2], "solver"), (&direct[0][2], "direct seek"),
                               (&full[0][2], "the fixed sweep schedule")] {
            assert_eq!(status[0], u32::MAX, "{what} must not fail");
            assert_eq!(status[4], u32::MAX, "{what} must certify the tick");
            assert_eq!(status[layout::EXHAUSTED], u32::MAX, "{what} must not run out of sweeps");
        }
        let scalar = |v: u32| f64::from(f32::from_bits(v));
        // Contact transfers momentum to the initially stationary body.
        assert!(scalar(history[8][0][3]) > 0.31);
        for (a,b) in [(&history[9],&history[4]),(&history[10],&history[8]),
                      (&history[11],&history[7]),(&direct[0],&history[8]),(&full[0],&history[8])] {
            for (p,q) in a[0].chunks_exact(3).zip(b[0].chunks_exact(3)) {
                let distance = p.iter().zip(q).map(|(&x,&y)| (scalar(x)-scalar(y)).powi(2)).sum::<f64>().sqrt();
                assert!(distance <= 0.0005, "rigid replay displacement {distance} m");
            }
            for (p,q) in a[1].chunks_exact(4).zip(b[1].chunks_exact(4)) {
                let dot = p.iter().zip(q).map(|(&x,&y)| scalar(x)*scalar(y)).sum::<f64>();
                let norm = |v: &[u32]| v.iter().map(|&x|scalar(x).powi(2)).sum::<f64>().sqrt();
                let angle = 2. * (dot.abs() / (norm(p)*norm(q))).min(1.).acos().to_degrees();
                assert!(angle <= 0.1, "rigid replay rotation {angle} degrees");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_shutter_and_submission_boundaries_preserve_next_contact_tick() -> Result<()> {
        let r = Renderer::new()?;
        let scene = rigid_scene()?;
        let fields = ["rig_position", "rig_rotation", "rig_velocity", "rig_angular_velocity",
                      "rig_ccd_status", "rig_cached_count", "rig_cached_a", "rig_cached_b",
                      "rig_cached_contacts", "rig_cached_normal_impulse", "rig_cached_tangent_impulse"];
        let shutter = vork_time::Request::from(7.5f32 / 240.);
        let mut sequential = sample_requests(&r, &scene, 65536, &fields, false, |sim| {
            let mut requests: Vec<_> = (1..=9).map(|n| vork_time::Request::Tick(n,sim.t0.clone(),sim.dt.clone())).collect();
            requests.insert(7, shutter.clone());
            requests
        })?;
        let forward_shutter = sequential.remove(7);
        let replay = sample_requests(&r, &scene, 65536, &fields, true, |sim| {
            let tick = |n| vork_time::Request::Tick(n,sim.t0.clone(),sim.dt.clone());
            vec![tick(9), tick(4), shutter, tick(8), tick(9)]
        })?;
        let mut reserved = scene.clone();
        let grow = scene["simulation"]["repeats"][0]["grow"]["buffers"].as_array().unwrap();
        assert!(sequential.iter().any(|state| state[5][0] > 1), "scene must outgrow its single seed pair");
        for name in grow {
            let size = &mut reserved["buffers"][name.as_str().unwrap()]["dims"][0];
            *size = json!(3 * size.as_u64().unwrap());
        }
        let presized = sample_columns(&r, &reserved, &[8,9], 65536, &fields)?;
        let mut published = scene.clone();
        published["render"] = json!({"fps":240,"duration":"1/24","resolution":[32,32]});
        // Expose the solver columns as attributes of a small point output.
        // Eighteen rows cover the receipt and all twelve possible contact
        // points between these three bodies. Read only live patch impulses.
        let mut source = String::from("struct Inputs {}; void compute(ComputeContext c, Inputs i) {uint k=c.id.x;");
        let mut inputs = json!({});
        let mut attributes = json!({});
        for (i, name) in fields.iter().enumerate() {
            let out = format!("take_field_{i}");
            let ty = &scene["buffers"][*name]["type"];
            let zero = match ty.as_str() {
                Some("vec4") => json!([0,0,0,0]),
                Some("vec3") => json!([0,0,0]),
                _ => json!(0),
            };
            published["buffers"][&out] = json!({"type":ty,"data":vec![zero;18]});
            inputs[format!("s{i}")] = json!({"buffer":name});
            inputs[format!("d{i}")] = json!({"buffer":out});
            source.push_str(&format!("if(k<s{i}_count) d{i}_store(k,s{i}_load(k));"));
            attributes[if i==0 {"POSITION"} else {*name}] = json!(out);
        }
        source.push_str("id_store(k,k<3 ? body_id_load(k) : k);}");
        published["buffers"]["take_ids"] = json!({"type":"u32","data":vec![0;18]});
        inputs["body_id"] = json!({"buffer":"rig_group_0_instance_id"});
        inputs["id"] = json!({"buffer":"take_ids"});
        published["programs"]["take_probe"] = json!({"schedule":"frame","dispatch":18,"source":source});
        published["materials"]["take_probe"] = json!({"program":"take_probe","inputs":inputs});
        published["geometry"]["probe"] = json!({"topology":"points","attributes":attributes,"ids":"take_ids",
                                                "widths":{"type":"f32","data":vec![0.001;18]}});
        published["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","name":"probe","geometry":"probe"}));
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("scene.json");
        let archive = dir.path().join("simulation.vtake");
        std::fs::write(&file,serde_json::to_vec(&published)?)?;
        let generation = r.publish_take(&file,&archive)?;
        let reader = vork_take::Reader::open(&archive,&generation)?;
        let mut exported = Vec::new();
        for tick in [8,9] {
            let time = vork_time::Time::new(tick,240)?;
            let sample = reader.read("probe",&vork_time::exact::Germ::point(time.exact()))?;
            let words = |name: &str| -> Result<Vec<u32>> {
                let (_, data) = sample.arrays.iter().find(|(array,_)| array.semantic==name)
                    .with_context(|| format!("missing exported {name}"))?;
                Ok(data.chunks_exact(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect())
            };
            assert_eq!(words("ids")?[..3], [0,1,2]);
            let mut columns = Vec::new();
            for (i, name) in fields.iter().enumerate() {
                let mut column = words(if i==0 {"POSITION"} else {*name})?;
                column.truncate(sequential[tick as usize-1][i].len());
                columns.push(column);
            }
            exported.push(columns);
        }
        for (observed, expected) in [(&replay[0], &sequential[8]), (&replay[1], &sequential[3]),
                                     (&replay[2], &forward_shutter), (&replay[3], &sequential[7]), (&replay[4], &sequential[8]),
                                     (&exported[0], &sequential[7]), (&exported[1], &sequential[8]),
                                     (&presized[0], &sequential[7]), (&presized[1], &sequential[8])] {
            assert_fields_close(&observed[..4], &expected[..4]);
            assert_eq!(observed[4], expected[4], "contact diagnostics");
            let pairs = expected[5][0] as usize;
            assert_eq!(observed[5][0] as usize, pairs);
            for index in 6..=8 {
                assert_eq!(observed[index][..pairs], expected[index][..pairs], "{}", fields[index]);
            }
            for pair in 0..pairs {
                let points = expected[8][pair] as usize;
                for (index, width) in [(9,1),(10,3)] {
                    let start = 4 * pair * width;
                    for slot in start..start + points * width {
                        let actual = f32::from_bits(observed[index][slot]);
                        let reference = f32::from_bits(expected[index][slot]);
                        assert!((actual-reference).abs() <= 1e-5, "{} pair {pair}: {actual} vs {reference}", fields[index]);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rigid_status_reports_each_populated_notice_once() {
        let notices = crate::warnings::Collector::quiet();
        let _guard = notices.enter();
        let reported = AtomicBool::default();
        let exhausted = AtomicBool::default();
        let mut words = [u32::MAX; layout::STATUS_WORDS];
        words[layout::EXHAUSTED + 3] = 0;
        words[layout::UNCERTIFIED_SECONDS] = 0;
        let contract = v2::SimReceipt::named("rigid").unwrap().contract();
        let report = |words: &[u32]| {
            for diagnostic in (contract.decode)(words, "rig_finish_tick", &reported, &exhausted) {
                emit(diagnostic);
            }
        };
        report(&words);

        let checkpoint = crate::warnings::Checkpoint::current().unwrap();
        // A missing first tick suppresses the group even when its payload is set.
        words[layout::EXHAUSTED + 1..layout::EXHAUSTED_ROOT].copy_from_slice(&[7, u32::MAX, 1]);
        words[layout::EXHAUSTED_ROOT] = 7;
        words[layout::UNCERTIFIED_SECONDS] = 0.125f32.to_bits();
        report(&words);
        assert!(notices.snapshot().is_empty());
        assert!(!checkpoint.emitted());

        words[layout::EXHAUSTED] = 9;
        report(&words);
        let checkpoint = crate::warnings::Checkpoint::current().unwrap();
        words[layout::EXHAUSTED + 3] = 2;
        report(&words);
        assert!(!checkpoint.emitted());
        let warnings = notices.snapshot();
        let codes: Vec<_> = warnings.iter().map(|w| w.code).collect();
        assert_eq!(codes, ["rigid_sweeps_exhausted"]);
        assert_eq!(warnings[0].requested["tick"], 9);
        assert_eq!(warnings[0].requested["components"], 1);
        assert_eq!(warnings[0].requested["bodies"], json!([7]));
        assert_eq!(warnings[0].requested["component"], 7);
        assert_eq!(warnings[0].requested["uncertified_seconds"], 0.125);
        assert!(warnings[0].dropped.contains("advanced 0.125 seconds uncertified"), "{}", warnings[0].dropped);
        assert!(!reported.load(Ordering::Relaxed), "an exhausted budget is not a failure");

        // A later solver failure is independent of the notice group.
        words[layout::FAIL_TICK..layout::EXHAUSTED]
            .copy_from_slice(&[220, 6, 4, 0]);
        report(&words);
        let warnings = notices.snapshot();
        assert_eq!(warnings.len(), 2);
        assert_eq!(warnings[1].code, "rigid_nonfinite_velocity");
        assert_eq!(warnings[1].requested["tick"], 220);
        assert_eq!(warnings[1].requested["body"], 6);
    }

    /// Insert a pass after the advance limit that keeps every pair among the
    /// first `stalled` bodies from certifying more than a fraction of a
    /// microsecond: a pair the clock can never certify. Admission refuses
    /// such a writer in a scene, so this internal fixture installs it directly.
    fn stall_pairs(scene: &mut Value, stalled: u32) {
        const STALL: &str = "struct Inputs { uint stalled; uint pair_capacity; };
void compute(ComputeContext ctx, Inputs inputs) {
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    for (uint pair = ctx.id.x; pair < count; pair += 64)
        if (pair_b_load(pair) < inputs.stalled)
            safe_interval_store(pair, min(remaining_load(0), 1e-7));
}";
        let capacity = scene["materials"]["rig_advance_limit"]["inputs"]["pair_capacity"].clone();
        scene["programs"]["stall"] = json!({"source":STALL,"schedule":"simulation","dispatch":64});
        let inputs: serde_json::Map<String, Value> = ["required", "pair_b", "safe_interval", "remaining"].iter()
            .map(|name| (name.to_string(), json!({"buffer":format!("rig_{name}")})))
            .chain([("stalled".into(), json!(stalled)), ("pair_capacity".into(), capacity)])
            .collect();
        scene["materials"]["stall"] = json!({"program":"stall","inputs":inputs});
        let steps = scene["simulation"]["steps"].as_array_mut().unwrap();
        let at = steps.iter().position(|s| s == "rig_advance_limit").unwrap() + 1;
        steps.insert(at, json!("stall"));
        for repeat in scene["simulation"]["repeats"].as_array_mut().unwrap() {
            for field in ["start", "end"] {
                let i = repeat[field].as_u64().unwrap();
                if i as usize >= at { repeat[field] = json!(i + 1); }
            }
        }
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_elastic_strike_uses_the_incident_velocity_at_contact() -> Result<()> {
        let r = Renderer::new()?;
        let ball = |x: f64, vx: f64| json!({
            "geometry":"piece","shape":{"type":"sphere","radius":0.01},
            "mass":1,"bounciness":1,"friction":0,"translation":[x,0,0],"velocity":[vx,0,0]
        });
        let request = json!({
            "scene":{"version":2,"nodes":[{"type":"camera","name":"camera"}],"geometry":{"piece":{
                "attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}}},
            "options":{"name":"rig","dt":(1.0 / 240.0),"gravity":[0,0,0],"body":[ball(-0.03,30.),ball(0.,0.)]}
        });
        let scene = vork_std::sim::evaluate("rigid", &request.to_string())?["scene"].clone();
        let sample = sample_columns(&r, &scene, &[1], 65536, &["rig_position", "rig_velocity"])?;
        // Equal masses exchange velocities at t = 0.01 / 30 s. Allow
        // 0.2 mm for the rigid builder's finite contact shell.
        for (body, x, vx) in [(0, -0.02, 0.), (1, 0.115, 30.)] {
            let position = f32::from_bits(sample[0][0][3 * body]);
            let velocity = f32::from_bits(sample[0][1][3 * body]);
            assert!((position - x).abs() <= 0.0002, "body {body} x = {position}");
            assert!((velocity - vx).abs() <= 0.01, "body {body} vx = {velocity}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_sliding_sphere_applies_friction_at_impact() -> Result<()> {
        let r = Renderer::new()?;
        let request = json!({
            "scene":{"version":2,"geometry":{"piece":{"attributes":{
                "POSITION":{"type":"vec3","data":[[0,0,0],[0.01,0,0],[0,0.01,0]]},
                "NORMAL":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1]]}}}},
                "nodes":[{"type":"camera","name":"camera"}]},
            "options":{"name":"rig","dt":(1.0 / 240.0),"gravity":[0,0,0],
                "body":[{"geometry":"piece","shape":{"type":"sphere","radius":0.01},"mass":1,
                    "translation":[-0.06,0,0],"velocity":[30,12,0],"friction":1,"bounciness":0},
                    {"geometry":"piece","mass":1e9,"shape":{"type":"box","size":[0.002,0.5,0.5]},
                    "friction":1,"bounciness":0}]}
        });
        let scene = vork_std::sim::evaluate("rigid", &request.to_string())?["scene"].clone();
        let sample = sample_columns(&r, &scene, &[1], 65536, &["rig_position", "rig_velocity"])?;
        // The solid sphere sticks at the witness after slipping at 12 m/s.
        // I = 2mr²/5 gives a post-impact centre speed of 5/7 of its incident speed.
        let hit = 0.049 / 30.;
        let rolling_speed = 12. * 5. / 7.;
        let expected_y = 12. * hit + rolling_speed * (1. / 240. - hit);
        let y = f32::from_bits(sample[0][0][1]);
        let vy = f32::from_bits(sample[0][1][1]);
        assert!((y - expected_y).abs() < 0.0002, "first-tick centre y = {y}");
        assert!((vy - rolling_speed).abs() < 0.01, "first-tick centre vy = {vy}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_overlapping_shards_have_surface_anchors() -> Result<()> {
        // In this pose the selected incident triangle is outside the finite
        // reference face. Another triangle overlaps it by about 0.25 mm.
        let renderer = Renderer::new()?;
        let request = include_str!("../tests/fixtures/rigid-overlapping-shards.json");
        let scene = vork_std::sim::evaluate("rigid", request)?["scene"].clone();
        let sample = sample_columns(&renderer, &scene, &[1], 65536,
            &["rig_cached_count", "rig_cached_constraint_count"])?;
        assert_eq!(sample[0][0][0], 1, "the two overlapping bodies must be paired");
        assert!(sample[0][1][0] > 0, "the contact solver received no anchors");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_irregular_hull_tumbles_off_its_first_support_vertex() -> Result<()> {
        let renderer = Renderer::new()?;
        let request = json!({
            "scene":{"version":2,"render":{"duration":1},"geometry":{"piece":{"attributes":{
                "POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]},
                "NORMAL":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1]]}}}},
                "nodes":[{"type":"camera","name":"camera"},{"type":"mesh","name":"floor","geometry":"piece","translation":[0,-0.25,0]}]},
            "options":{"name":"rig","dt":(1.0 / 240.0),"body":[{"geometry":"piece","mass":1.152,
                "friction":0.7,"translation":[0,0.63658,0],"rotation":[0.22813,0.42647,-0.36367,0.79613],
                "shape":{"type":"convex_hull","vertices":[[-0.05937,-0.05208,-0.0007],
                    [0.09544,-0.00578,0.0098],[0.08614,0.06321,0.00288],[0.04143,-0.0211,0.02272],
                    [-0.11619,-0.00019,-0.02004],[-0.10839,0.01953,0.02969],
                    [-0.04337,-0.04417,-0.02426],[0.10431,0.04057,-0.02009]]}}],
                "collider":[{"node":"floor","friction":0.7,"shape":{"type":"box","size":[4,0.5,4]}}]}
        });
        let scene = vork_std::sim::evaluate("rigid", &request.to_string())?["scene"].clone();
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("scene.json");
        let archive = dir.path().join("rock.vtake");
        std::fs::write(&file, serde_json::to_vec(&scene)?)?;
        let result = renderer.publish_take_with_result(&file, &archive)?;
        assert!(result.rigid_uncertified.is_empty(), "rock exhausted its sweep budget");
        let reader = vork_take::Reader::open(&archive, &result.generation)?;
        let time = vork_time::exact::Germ::point(vork_time::Time::integer(1).exact());
        let sample = reader.read("rig_pieces_0", &time)?;
        let vertical = |name: &str| -> Result<f32> {
            let (_, bytes) = sample.arrays.iter().find(|(array, _)| array.semantic == name)
                .with_context(|| format!("missing rock {name}"))?;
            Ok(f32::from_le_bytes(bytes[4..8].try_into()?))
        };
        let height = vertical("POSITION")?;
        let vertical_speed = vertical("velocity")?;
        // The initial vertex arrests the centre near 0.051 m. A resting
        // face puts it below 0.04 m while still supported by the floor.
        assert!((0.01..0.04).contains(&height), "rock centre at {height} m");
        assert!(vertical_speed.abs() < 0.05, "rock moving at {vertical_speed} m/s");
        Ok(())
    }

    // The striker grazes the stationary ball along normal (0.6, 0.8).
    // Neither incoming sweep reaches the third ball's horizontal track.
    // After the impulse the second ball moves at (27, 36) m/s. Its free
    // path and the third ball's path cross halfway through the tick, even
    // though their start and end poses on those paths are disjoint.
    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_outgoing_paths_cross_between_endpoints() -> Result<()> {
        let r = Renderer::new()?;
        let ball = |position: [f64; 3], velocity: [f64; 3]| json!({
            "geometry":"piece", "shape":{"type":"sphere","radius":0.01},
            "mass":1, "friction":0, "bounciness":0,
            "translation":position, "velocity":velocity
        });
        let bodies = [
            ball([-0.011994, -0.015992, 0.], [150., 0., 0.]),
            ball([0., 0., 0.], [0., 0., 0.]),
            ball([0.15, 0.075, 0.], [-45., 0., 0.]),
            ball([0.15, 0.095, 0.], [-45., 0., 0.]),
        ];
        let request = json!({
            "scene":{"version":2,"nodes":[{"type":"camera","name":"camera"}],"geometry":{"piece":{
                "attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}}},
            "options":{"name":"rig","dt":(1.0 / 240.0),"gravity":[0,0,0],"body":bodies}
        });
        let scene = vork_std::sim::evaluate("rigid", &request.to_string())?["scene"].clone();
        let samples = sample_columns(&r, &scene, &[1, 0, 1], 65536, &["rig_velocity", "rig_position", "rig_work_counts", "rig_parent"])?;
        let struck_y = f32::from_bits(samples[0][0][7]);
        assert!(struck_y > 1., "crossing missed: third ball y velocity {struck_y} m/s");
        let upper_y = f32::from_bits(samples[0][0][10]);
        assert!(upper_y > 1., "impact did not propagate along the second row: {upper_y} m/s");
        // Bodies 0/1 and 2/3 start in separate rows. Their outgoing paths
        // cross between endpoints, invalidating both provisional trajectories.
        for state in [&samples[0], &samples[2]] {
            assert_eq!(state[2][7], 1, "outgoing component joins");
            assert!(state[3].iter().take(4).all(|&root| root == 0));
        }
        for (played, replayed) in samples[0][..2].iter().zip(&samples[2][..2]) {
            for (&a, &b) in played.iter().zip(replayed) {
                assert!((f32::from_bits(a) - f32::from_bits(b)).abs() <= 1e-5);
            }
        }
        Ok(())
    }

    // Audit 230: a pair the clock cannot certify must not let another body
    // tunnel. A row of 2 cm cubes stays stalled at x = -1 while a 2 cm cube
    // flies at 30 m/s (12.5 cm per tick) toward a 1 cm wall 20 cm away; with
    // every body taking the uncertified remainder it would cross in tick 1.
    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_stalled_pair_does_not_let_another_body_tunnel() -> Result<()> {
        let r = Renderer::new()?;
        let cube = json!({"type":"box","size":[0.02,0.02,0.02]});
        let mut bodies: Vec<Value> = (0..5).map(|i| json!({"geometry":"piece","shape":cube,
            "translation":[-1. + 0.0201 * f64::from(i), 0, 0]})).collect();
        bodies.push(json!({"geometry":"piece","shape":cube,"translation":[-0.2,0,0],"velocity":[30,0,0]}));
        bodies.push(json!({"geometry":"piece","shape":{"type":"box","size":[0.01,0.5,0.5]},"mass":1e6}));
        let request = json!({
            "scene":{"version":2,"nodes":[{"type":"camera","name":"camera"}],"geometry":{"piece":{"attributes":{
                "POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}}},
            "options":{"name":"rig","dt":(1.0 / 240.0),"gravity":[0,-9.81,0],"body":bodies}
        });
        let built = vork_std::sim::evaluate("rigid", &request.to_string())?["scene"].clone();
        let x = |samples: &[Vec<Vec<u32>>], tick: usize, body: usize| f64::from(f32::from_bits(samples[tick][0][3 * body]));
        let fields = ["rig_position", "rig_ccd_status", "rig_work_counts", "rig_velocity"];

        // One stalled pair (bodies 0 and 1).
        let mut scene = built.clone();
        stall_pairs(&mut scene, 2);
        let notices = crate::warnings::Collector::quiet();
        let scope = notices.enter();
        let samples = sample_columns(&r, &scene, &[0, 1, 8], 65536, &fields)?;
        drop(scope);
        let status = &samples[2][1];
        assert_eq!(status[0], u32::MAX, "no hard failure: {:?}", notices.snapshot());
        // The cube reaches the wall's front face (x = -0.015) and stops there.
        let flown = x(&samples, 2, 5);
        assert!(flown > -0.05 && flown < -0.01, "flying cube crossed the wall or stopped short: x = {flown}");
        assert!(x(&samples, 2, 6).abs() < 1e-3, "wall moved to {}", x(&samples, 2, 6));
        assert_eq!(status[layout::EXHAUSTED + 1..layout::EXHAUSTED + 3], [0, 1]);
        assert_eq!(status[layout::EXHAUSTED_ROOT], 0);
        // Nothing holds: the stalled pair finishes every tick uncertified and
        // keeps falling under gravity (8 ticks at 1/240 s reach 0.327 m/s).
        for body in [0, 1] {
            let vy = f64::from(f32::from_bits(samples[2][3][3 * body + 1]));
            assert!((vy + 9.81 * 8. / 240.).abs() < 0.01, "stalled body {body} fell at {vy} m/s");
        }
        assert!(f32::from_bits(status[layout::UNCERTIFIED_SECONDS]) > 0.004);
        assert_eq!(status[layout::EXHAUSTED + 3] - samples[1][1][layout::EXHAUSTED + 3], 7, "one exhausted component per tick");
        let exhausted = notices.snapshot().into_iter().find(|w| w.code == "rigid_sweeps_exhausted")
            .context("missing exhausted-component notice")?;
        assert_eq!(exhausted.requested["bodies"], json!([0, 1]));

        // Stalling every pair in the same row still leaves the flying cube
        // its full first-tick flight before the wall impact in tick two.
        let mut scene = built;
        stall_pairs(&mut scene, 5);
        let notices = crate::warnings::Collector::quiet();
        let scope = notices.enter();
        let samples = sample_columns(&r, &scene, &[0, 1], 65536, &fields)?;
        drop(scope);
        let status = &samples[1][1];
        assert_eq!(status[0], u32::MAX);
        assert_eq!(status[layout::EXHAUSTED], 0, "tick 0 must run out of sweeps");
        let moved = x(&samples, 1, 5) - x(&samples, 0, 5);
        assert!((moved - 0.125).abs() < 0.0002, "unrelated cube advanced {moved} m");
        assert!(notices.snapshot().iter().any(|w| w.code == "rigid_sweeps_exhausted"));
        Ok(())
    }

    // Two thin tiles cross at 40 degrees with centres 2 mm apart (the f08
    // spiral's crossing arms); a free box falls half a metre away. Neither
    // the crossing nor any tick that runs out of sweeps may stop the box.
    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn rigid_crossed_tiles_do_not_hold_a_free_body() -> Result<()> {
        let r = Renderer::new()?;
        let (tile, half) = (json!({"type":"box","size":[0.024,0.048,0.0075]}), 20f64.to_radians());
        let request = json!({
            "scene":{"version":2,"nodes":[{"type":"camera","name":"camera"}],"geometry":{"piece":{"attributes":{
                "POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}}},
            "options":{"name":"rig","dt":(1.0 / 240.0),"body":[
                {"geometry":"piece","shape":tile,"translation":[0,0.3,0],"mass":0.006},
                {"geometry":"piece","shape":tile,"translation":[0.002,0.3,0],"mass":0.006,
                 "rotation":[0,half.sin(),0,half.cos()]},
                {"geometry":"piece","shape":{"type":"box","size":[0.05,0.05,0.05]},
                 "translation":[0.5,0.3,0],"mass":0.1}]}
        });
        let scene = vork_std::sim::evaluate("rigid", &request.to_string())?["scene"].clone();
        let notices = crate::warnings::Collector::quiet();
        let _scope = notices.enter();
        let samples = sample_columns(&r, &scene, &[0, 48], 65536, &["rig_position", "rig_ccd_status"])?;
        let at = |tick: usize, body: usize| -> [f64; 3] {
            std::array::from_fn(|k| f64::from(f32::from_bits(samples[tick][0][3 * body + k])))
        };
        let y = |tick: usize, body: usize| at(tick, body)[1];
        assert_eq!(samples[1][1][0], u32::MAX, "no hard failure: {:?}", notices.snapshot());
        // 48 ticks of free fall from rest drop 0.196 m.
        let drop = y(0, 2) - y(1, 2);
        assert!((drop - 0.5 * 9.81 * 0.2f64.powi(2)).abs() < 0.01, "free box dropped {drop} m");
        // The contact solver separates the crossed tiles while they fall.
        assert!(y(1, 0) < 0.2 && y(1, 1) < 0.2, "tiles held: {} {}", y(1, 0), y(1, 1));
        let apart = at(1, 0).iter().zip(at(1, 1)).map(|(p, q)| (p - q).powi(2)).sum::<f64>().sqrt();
        assert!(apart > 0.004, "crossed tiles stayed {apart} m apart");
        Ok(())
    }

    // Use physical field values when comparing replay and staged schedules.
    fn assert_fields_close(actual: &[Vec<u32>], expected: &[Vec<u32>]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.len(), expected.len());
            for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                let (a, b) = (f32::from_bits(a), f32::from_bits(b));
                assert!((a - b).abs() <= 1e-5, "element {index}: {a} vs {b}");
            }
        }
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn omitted_callback_inputs_keep_slang_defaults() -> Result<()> {
        let r = Renderer::new()?;
        let programs = json!({
            "inject":{"source":r#"
                import sim;
                public struct Inputs {
                    internal static const float defaultRate = 2.;
                    public float rate = defaultRate;
                    public float amount;
                };
                public SmokeRate source(Cell c, Inputs i) { return {i.rate, i.amount, 0.}; }
            "#},
            "integrate":{"source":r#"
                import sim;
                public struct Inputs {};
                public SmokeValues modifier(Cell c, SmokeRate rate, Inputs i) {
                    return {c.density + c.dt * rate.density, c.temperature + c.dt * rate.temperature, 0.};
                }
            "#}
        });
        let options = json!({
            "name":"gas", "boundary":"closed", "domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.25},
            "sources":[{"program":"inject"}], "modifier":{"program":"integrate"},
            "buoyancy":0, "dt":0.125
        });
        let value = scene(programs, options)?;
        let actual = samples(&r, &value, &[1], 65536)?;
        for (column, expected) in actual[0].iter().zip([0.25_f32, 0.]) {
            for &word in column {
                let observed = f32::from_bits(word);
                assert!((observed - expected).abs() <= 1e-5, "{observed} vs {expected}");
            }
        }

        let mut explicit = value;
        explicit["materials"]["gas_source_0"]["inputs"]["rate"] = json!(2.);
        explicit["materials"]["gas_source_0"]["inputs"]["amount"] = json!(0.);
        assert_fields_close(&samples(&r, &explicit, &[1], 65536)?[0], &actual[0]);
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn callbacks_reduce_before_law_and_replay() -> Result<()> {
        let r = Renderer::new()?;
        let programs = json!({
            "inject":{"source":"import sim; public struct Inputs { public float multiplier; }; public SmokeRate source(Cell c, Inputs i) { return {feed_load(feed_count-1)*i.multiplier, 0., 0.}; }"},
            "integrate":{"source":"import sim; public struct Inputs {}; public SmokeValues modifier(Cell c, SmokeRate rate, Inputs i) {return {c.density + c.dt * (rate.density + 1.),0.,0.};}"}
        });
        let base = json!({"name":"gas","boundary":"closed","domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.25},
            "sources":[{"program":"inject"},{"shape":"sphere","center":[0.5,0.5,0.5],"radius":0.25,"field":"density","operation":"add","value":0},{"program":"inject"}],"modifier":{"program":"integrate"},
            "buoyancy":0,"dt":0.125});
        let mut mixed = scene(programs.clone(), base.clone())?;
        // Disable the fixed density-dependent downward acceleration to keep later ticks uniform.
        mixed["programs"]["gas_forces"]["source"] = json!(
            "struct Inputs {float3 cell;float3 origin;uint sphere_count;float buoyancy;float swirl_size;float amplitude;uint temperature_gate;float threshold;float vorticity;}; void compute(ComputeContext c, Inputs i){v2_store(c.id.x,float3(0.));}"
        );
        mixed["programs"]["gas_forces"]
            .as_object_mut()
            .unwrap()
            .remove("program");
        for (slot, multiplier) in [(0, 1.), (1, 2.)] {
            let inputs = &mut mixed["materials"][format!("gas_source_{slot}")]["inputs"];
            inputs["feed"] = json!({"buffer":"feed"});
            inputs["multiplier"] = json!(multiplier);
        }
        for length in [1, 1500] {
            let mut feed = vec![0.; length];
            feed[length - 1] = 2.;
            mixed["buffers"]["feed"] = json!({"type":"f32","data":feed});
            let replay = samples(&r, &mixed, &[0, 1, 2, 3, 1, 3], 4096)?;
            assert!(replay[0][0].iter().all(|&w| w == 0));
            assert!(replay[1][0].iter().all(|&w| w == 0.875_f32.to_bits()));
            assert_fields_close(&replay[1], &replay[4]);
            assert_fields_close(&replay[3], &replay[5]);
            assert_fields_close(&samples(&r, &mixed, &[3], 4096)?[0], &replay[3]);
        }
        // Sequential edits are internal. Exercise the real modifier adapter at
        // each boundary with separate input and output field generations.
        let expected = samples(&r, &mixed, &[3], 4096)?;
        for index in 0..=2 {
            let mut edited = mixed.clone();
            edited["programs"]["identity"] = json!({"source":"import sim; public struct Inputs {}; public SmokeValues modifier(Cell c, SmokeRate r, Inputs i) {return {c.density,c.temperature,c.fuel};}"});
            edited["programs"]["edit"] = edited["programs"]["gas_modifier"].clone();
            edited["programs"]["edit"]["program"] = json!("identity");
            edited["materials"]["edit"] = edited["materials"]["gas_modifier"].clone();
            edited["materials"]["edit"]["program"] = json!("edit");
            for (alias, original, output) in [
                ("d", "gas_d1", "density"),
                ("t", "gas_t1", "temperature"),
                ("fuel", "gas_fuel1", "out_fuel"),
            ] {
                let name = format!("edit_{alias}");
                edited["buffers"][&name] = edited["buffers"][original].clone();
                edited["simulation"]["state"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!(name));
                edited["materials"]["edit"]["inputs"][format!("__vork_sim_{output}")] =
                    json!({"buffer":name});
                for pass in (index..2)
                    .map(|n| format!("gas_source_{n}"))
                    .chain(std::iter::once("gas_modifier".into()))
                {
                    edited["materials"][pass]["inputs"][format!("__vork_sim_{alias}")] =
                        json!({"buffer":name});
                }
            }
            let passes = edited["simulation"]["steps"].as_array_mut().unwrap();
            let first = passes.iter().position(|p| p == "gas_source_0").unwrap();
            passes.insert(first + index, json!("edit"));
            assert_fields_close(&samples(&r, &edited, &[3], 4096)?[0], &expected[0]);
        }
        let mut empty = base;
        empty["sources"] = json!([]);
        let values = samples(&r, &scene(programs, empty)?, &[1], 4096)?;
        assert!(values[0][0].iter().all(|&w| w == 0.125_f32.to_bits()));
        Ok(())
    }
    #[test]
    #[ignore = "requires a GPU or lavapipe and pinned Slang"]
    fn signed_source_temperature_and_invalid_channels_preserve_fuel() -> Result<()> {
        let r = Renderer::new()?;
        let notices = crate::warnings::Collector::quiet();
        let _guard = notices.enter();
        let programs = json!({
            "heat":{"source":"import sim; public struct Inputs {}; public SmokeRate source(Cell c, Inputs i){return {2., 12., 3.};}"},
            "cool":{"source":"import sim; public struct Inputs {}; public SmokeRate source(Cell c, Inputs i){return {-1.,-4.,2.};}"},
            "law":{"source":"import sim; public struct Inputs {}; public SmokeValues modifier(Cell c, SmokeRate r, Inputs i){return {r.density,r.temperature,r.fuel};}"}
        });
        let value = scene(programs, json!({"name":"gas", "dt":1.0/240.0, "boundary":"closed",
            "domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.25},
            "sources":[{"program":"heat"},{"program":"cool"}],"modifier":{"program":"law"}}))?;
        let frames = samples(&r, &value, &[1, 2, 0, 1], 4096)?;
        for frame in [&frames[0], &frames[1], &frames[3]] {
            for (column, expected) in frame.iter().zip([2_f32, 8., 5.]) {
                assert!(column.iter().all(|word| f32::from_bits(*word) == expected));
            }
        }
        let notices = notices.snapshot();
        let invalid: Vec<_> = notices.iter().filter(|w| w.code == "invalid_smoke_callback").collect();
        assert_eq!(invalid.len(), 1, "{notices:?}");
        assert_eq!(invalid[0].requested["program"], "cool");
        assert_eq!(invalid[0].requested["field"], "density");
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn invalid_results_are_local_and_replay_only_warns_once() -> Result<()> {
        let r = Renderer::new()?;
        let notices = crate::warnings::Collector::quiet();
        let _guard = notices.enter();
        let programs = json!({
            "bad_rate":{"source":"import sim; public struct Inputs {}; public SmokeRate source(Cell c, Inputs i){return {-1.,0.,0.};}"},
            "bad_law":{"source":"import sim; public struct Inputs {}; public SmokeValues modifier(Cell c, SmokeRate r, Inputs i){if (c.position.x < 0.5) return {1.,-1.,0.}; return {2.,0.,1.};}"},
            "overflow":{"source":"import sim; public struct Inputs {}; public float3 force(Cell c, Inputs i){return float3(3e38,0.,0.);}"}
        });
        let options = json!({"name":"gas","boundary":"closed","domain":{"center":[0.5,0.5,0.5],"size":[1,1,1],"voxel_size":0.25},
            "dt":2,"sources":[{"program":"bad_rate"}],"modifier":{"program":"bad_law"},"force":{"program":"overflow"}});
        let mut value = scene(programs, options)?;
        let mut density = vec![0.; 512];
        for z in 0..4 {
            for y in 0..4 {
                density[64 * z + 8 * y..64 * z + 8 * y + 4].fill(0.5);
            }
        }
        value["buffers"]["gas_density"]["data"] = json!(density);
        let result = samples(&r, &value, &[1, 2, 0, 1], 4096)?;
        assert_fields_close(&result[0], &result[3]);
        for id in 0..64 {
            assert_eq!(
                f32::from_bits(result[0][0][id]),
                if id % 4 < 2 { 0.5 } else { 2. }
            );
            assert_eq!(
                f32::from_bits(result[0][2][id]),
                if id % 4 < 2 { 0. } else { 1. }
            );
        }
        assert!(result[0][3].iter().all(|&v| f32::from_bits(v) == 0.));
        let warnings: Vec<_> = notices
            .snapshot()
            .into_iter()
            .filter(|w| w.code == "invalid_smoke_callback")
            .collect();
        assert_eq!(warnings.len(), 3, "{warnings:?}");
        for (program, element, field) in [
            ("bad_rate", 0, "density"),
            ("bad_law", 0, "temperature"),
            ("overflow", 3, "x"),
        ] {
            let w = warnings
                .iter()
                .find(|w| w.requested["program"] == program)
                .unwrap();
            assert!(
                w.dropped
                    .contains(&format!("tick 0, element {element}, field {field}")),
                "{w:?}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU or lavapipe and pinned Slang"]
    fn plume_curl_t1_aliasing_is_cfl_retry_invariant() -> Result<()> {
        let r = Renderer::new()?;
        let aliased = scene(json!({}), json!({
            "name": "gas",
            "dt": 0.25,
            "domain": {"center": [0, 8, 0], "size": [16, 16, 16], "voxel_size": 0.5},
            "sources": [
                {"shape": "sphere", "center": [0, 3, 0], "radius": 2.5, "field": "density", "operation": "add", "value": 1.2},
                {"shape": "sphere", "center": [0, 3, 0], "radius": 2.5, "field": "temperature", "operation": "add", "value": 160.0},
                {"shape": "sphere", "center": [0, 3, 0], "radius": 2.5, "field": "velocity", "operation": "blend_to_target", "value": [1.0, 18.0, 0.0], "blend_rate": 8.0}
            ],
            "buoyancy": 0.02,
            "cooling_rate": 0.2,
            "shaping": {"turbulence": {"swirl_size": 4.0, "amplitude": 2.0, "threshold_field": "density", "threshold": 0.01}}
        }))?;
        assert_eq!(aliased["materials"]["gas_plume_curl"]["inputs"]["curl_z"]["buffer"], "gas_t1");

        let mut dedicated = aliased.clone();
        dedicated["simulation"].as_object_mut().unwrap().remove("solvers");
        for axis in ["x", "y", "z"] {
            let name = format!("gas_ref_curl_{axis}");
            dedicated["buffers"][&name] = json!({"type": "f32", "dims": [512, 1, 1]});
            dedicated["simulation"]["state"].as_array_mut().unwrap().push(json!(&name));
            dedicated["simulation"]["repeats"][0]["grow"]["buffers"].as_array_mut().unwrap().push(json!(&name));
            for pass in ["gas_plume_curl", "gas_forces"] {
                dedicated["materials"][pass]["inputs"][format!("curl_{axis}")] = json!({"buffer": &name});
            }
        }

        let ticks = [1, 2, 3, 4];
        let cols = &["gas_density", "gas_temperature", "gas_velocity", "gas_substeps"];
        let a = sample_columns(&r, &aliased, &ticks, constants::SCENE_BUFFER_PAGE_BYTES, cols)?;
        let d = sample_columns(&r, &dedicated, &ticks, constants::SCENE_BUFFER_PAGE_BYTES, cols)?;
        let max_substeps = a.iter().map(|frame| frame[3][2]).max().unwrap_or(0);
        assert!(max_substeps >= 2, "expected multi-substep CFL retry, got max_substeps={max_substeps}");
        for (tick_idx, (af, df)) in a.iter().zip(d.iter()).enumerate() {
            assert_eq!(af[3], df[3], "substeps diverged at tick {}", ticks[tick_idx]);
            for (field_idx, field) in ["density", "temperature", "velocity"].iter().enumerate() {
                assert_eq!(
                    af[field_idx], df[field_idx],
                    "bit-exact mismatch in {field} at tick {}",
                    ticks[tick_idx]
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU or lavapipe and pinned Slang"]
    fn unrestricted_smoke_callbacks_inject_into_empty_and_clipped_tiles() -> Result<()> {
        let r = Renderer::new()?;
        // 10x11x9 spans 2x2x2 tiles with every axis clipped at the high edge.
        // Source and force stay completely silent until tick 3 (time >= 0.25 at dt = 0.125),
        // then inject density and accelerate quiescent air in the clipped far corner tile (row 7).
        let programs = json!({
            "delayed_inlet": {"source": r#"
                import sim;
                public struct Inputs {};
                public SmokeRate source(Cell c, Inputs i) {
                    if (c.time < 0.25) return {0., 0., 0.};
                    if (all(c.position >= float3(0.85, 0.95, 0.75))) return {4., 0., 0.};
                    return {0., 0., 0.};
                }
            "#},
            "delayed_gust": {"source": r#"
                import sim;
                public struct Inputs {};
                public float3 force(Cell c, Inputs i) {
                    if (c.time < 0.25) return float3(0.);
                    if (c.position.x >= 0.75) return float3(2., 0., 0.);
                    return float3(0.);
                }
            "#}
        });
        for boundary in ["open", "closed"] {
            let value = scene(programs.clone(), json!({
                "name": "gas",
                "boundary": boundary,
                "dt": 0.125,
                "domain": {"center": [0.5, 0.55, 0.45], "size": [1.0, 1.1, 0.9], "voxel_size": 0.1},
                "sources": [{"program": "delayed_inlet"}],
                "force": {"program": "delayed_gust"},
                "buoyancy": 0,
                "cooling_rate": 0,
                "burn_rate": 0
            }))?;
            let frames = sample_columns(
                &r,
                &value,
                &[1, 2, 3],
                constants::SCENE_BUFFER_PAGE_BYTES,
                &["gas_density", "gas_velocity", "gas_required"],
            )?;
            // Every tile stays admitted across ticks so delayed callbacks can write anywhere.
            for frame in &frames {
                assert_eq!(frame[2][0], 8, "{boundary}: expected all 8 tiles admitted");
            }
            // Ticks 1 and 2 (t = 0.0, 0.125): completely silent -> zero everywhere.
            for silent in [&frames[0], &frames[1]] {
                assert!(
                    silent[0].iter().all(|&w| f32::from_bits(w) == 0.0),
                    "{boundary}: unexpected density before delayed onset"
                );
                assert!(
                    silent[1].iter().all(|&w| f32::from_bits(w) == 0.0),
                    "{boundary}: unexpected velocity before delayed onset"
                );
            }
            // Tick 3 (t = 0.25): corner cell (9, 10, 8) sits in clipped tile 7 at local (1, 2, 0).
            let density = &frames[2][0];
            let velocity = &frames[2][1];
            let tile7_cell = |lx: usize, ly: usize, lz: usize| 7 * 512 + lx + 8 * (ly + 8 * lz);
            let corner_d = f32::from_bits(density[tile7_cell(1, 2, 0)]);
            assert!(
                (corner_d - 0.5).abs() <= 1e-5,
                "{boundary}: expected corner density 0.5 (4.0 * 0.125), got {corner_d}"
            );
            // Out-of-bounds padding voxels in tile 7 (lx >= 2 or ly >= 3 or lz >= 1) must stay 0.
            for lz in 0..8 {
                for ly in 0..8 {
                    for lx in 0..8 {
                        if lx < 2 && ly < 3 && lz < 1 {
                            continue;
                        }
                        let idx = tile7_cell(lx, ly, lz);
                        assert_eq!(
                            f32::from_bits(density[idx]),
                            0.0,
                            "{boundary}: clipped padding density leaked at tile 7 local ({lx},{ly},{lz})"
                        );
                        for c in 0..3 {
                            assert_eq!(
                                f32::from_bits(velocity[3 * idx + c]),
                                0.0,
                                "{boundary}: clipped padding velocity leaked at tile 7 local ({lx},{ly},{lz}) axis {c}"
                            );
                        }
                    }
                }
            }
            // Open domain accelerated ambient air along +X in the clipped far tile;
            // closed domain enforces zero net flux through the clipped high-X wall.
            let vx_corner = f32::from_bits(velocity[3 * tile7_cell(1, 2, 0)]);
            if boundary == "open" {
                assert!(
                    vx_corner > 0.05,
                    "open: expected delayed force to accelerate quiescent air in clipped tile 7, got vx={vx_corner}"
                );
            } else {
                // Closed box enforces zero normal flux on low faces and reduces the
                // initial 2.5 s^-1 step-force divergence across clipped tiles by >50x.
                let mut max_div = 0.0_f32;
                let v_at = |x: usize, y: usize, z: usize, axis: usize| -> f32 {
                    let row = (x >> 3) + 2 * ((y >> 3) + 2 * (z >> 3));
                    let off = (x & 7) + 8 * ((y & 7) + 8 * (z & 7));
                    f32::from_bits(velocity[3 * (row * 512 + off) + axis])
                };
                for z in 0..9 {
                    for y in 0..11 {
                        assert_eq!(v_at(0, y, z, 0), 0.0, "closed x=0 wall velocity leaked");
                        for x in 0..10 {
                            let dx = (if x + 1 < 10 { v_at(x + 1, y, z, 0) } else { 0.0 }) - v_at(x, y, z, 0);
                            let dy = (if y + 1 < 11 { v_at(x, y + 1, z, 1) } else { 0.0 }) - v_at(x, y, z, 1);
                            let dz = (if z + 1 < 9 { v_at(x, y, z + 1, 2) } else { 0.0 }) - v_at(x, y, z, 2);
                            max_div = max_div.max(((dx + dy + dz) / 0.1).abs());
                        }
                    }
                }
                assert!(max_div < 0.05, "closed clipped domain projection divergence too large: {max_div}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU or lavapipe and pinned Slang"]
    fn fine_smoke_callbacks_preserve_identity_modifier_and_substepped_pulses() -> Result<()> {
        let r = Renderer::new()?;
        let domain = json!({"center": [0.4, 0.4, 0.4], "size": [0.8, 0.8, 0.8], "voxel_size": 0.1});

        // 1. Identity modifier with nonzero heat and stock forces (plume_curl aliases curl_z to t1).
        // On tick 1 we seed uniform (d=1, T=500); on tick 2 the modifier is pure identity.
        // Fine temperature must remain ~500 across the whole 16^3 fine grid rather than doubling.
        let id_scene = scene(
            json!({
                "id_mod": {"source": r#"
                    import sim;
                    public struct Inputs {};
                    public SmokeValues modifier(Cell c, SmokeRate r, Inputs i) {
                        if (c.time < 0.05) return {1.0, 500.0, 0.0};
                        return {c.density, c.temperature, c.fuel};
                    }
                "#}
            }),
            json!({
                "name": "gas",
                "boundary": "closed",
                "dt": 0.1,
                "buoyancy": 0.0,
                "cooling_rate": 0.0,
                "domain": domain,
                "sources": [],
                "modifier": {"program": "id_mod"}
            }),
        )?;
        assert_eq!(id_scene["materials"]["gas_plume_curl"]["inputs"]["curl_z"]["buffer"], "gas_t1");
        let id_frames = sample_columns(
            &r,
            &id_scene,
            &[1, 2],
            constants::SCENE_BUFFER_PAGE_BYTES,
            &["gas_temperature", "gas_fine_temperature", "gas_substeps"],
        )?;
        assert_eq!(id_frames[1][2], vec![0, 0, 1], "expected single substep on identity modifier case");
        for (tick_idx, frame) in id_frames.iter().enumerate() {
            let fine_t: Vec<f32> = frame[1].iter().map(|&w| f32::from_bits(w)).collect();
            let min_t = fine_t.iter().copied().fold(f32::INFINITY, f32::min);
            let max_t = fine_t.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (min_t - 500.0).abs() < 1.0 && (max_t - 500.0).abs() < 1.0,
                "tick {}: identity modifier with stock forces corrupted fine temperature (min={min_t}, max={max_t})",
                tick_idx + 1
            );
        }

        // 2. Time-varying source callback over a rejected trial followed by CFL subdivision
        // (both first-half and second-half pulses, plus nonzero cooling_rate on the first-half pulse).
        let gust = r#"
            import sim;
            public struct Inputs {};
            public float3 force(Cell c, Inputs i) { return float3(30.0, 0.0, 0.0); }
        "#;
        let pulse_first = scene(
            json!({
                "pulse": {"source": r#"
                    import sim;
                    public struct Inputs {};
                    public SmokeRate source(Cell c, Inputs i) {
                        if (c.time < 0.05) return {4.0, 4000.0, 0.0};
                        return {0.0, 0.0, 0.0};
                    }
                "#},
                "gust": {"source": gust}
            }),
            json!({
                "name": "gas",
                "boundary": "open",
                "dt": 0.1,
                "buoyancy": 0.0,
                "cooling_rate": 4.0,
                "burn_rate": 0.0,
                "domain": domain,
                "sources": [{"program": "pulse"}],
                "force": {"program": "gust"}
            }),
        )?;
        let f1 = sample_columns(
            &r,
            &pulse_first,
            &[1],
            constants::SCENE_BUFFER_PAGE_BYTES,
            &["gas_density", "gas_fine_density", "gas_temperature", "gas_fine_temperature", "gas_substeps"],
        )?;
        let n_sub = f1[0][4][2];
        assert!(n_sub >= 2, "expected rejected trial followed by CFL subdivision, got substeps={:?}", f1[0][4]);
        let dt_sub = 0.1_f32 / n_sub as f32;
        let mut expected_d1 = 0.0_f32;
        let mut expected_t1 = 0.0_f32;
        for k in 0..n_sub {
            expected_t1 *= (-4.0 * dt_sub).exp();
            if (k as f32) * dt_sub < 0.05 {
                expected_d1 += 4.0 * dt_sub;
                expected_t1 += 4000.0 * dt_sub;
            }
        }
        let max_fine_d1 = f1[0][1].iter().map(|&w| f32::from_bits(w)).fold(0.0_f32, f32::max);
        let max_fine_t1 = f1[0][3].iter().map(|&w| f32::from_bits(w)).fold(0.0_f32, f32::max);
        assert!(
            (max_fine_d1 - expected_d1).abs() < 1e-3,
            "first-half source pulse fine density {max_fine_d1} != expected {expected_d1} ({n_sub} substeps)"
        );
        assert!(
            (max_fine_t1 - expected_t1).abs() < 0.5,
            "first-half source pulse fine temperature {max_fine_t1} != expected {expected_t1} ({n_sub} substeps)"
        );

        let pulse_second = scene(
            json!({
                "pulse": {"source": r#"
                    import sim;
                    public struct Inputs {};
                    public SmokeRate source(Cell c, Inputs i) {
                        if (c.time >= 0.05) return {4.0, 4000.0, 0.0};
                        return {0.0, 0.0, 0.0};
                    }
                "#},
                "gust": {"source": gust}
            }),
            json!({
                "name": "gas",
                "boundary": "open",
                "dt": 0.1,
                "buoyancy": 0.0,
                "cooling_rate": 0.0,
                "burn_rate": 0.0,
                "domain": domain,
                "sources": [{"program": "pulse"}],
                "force": {"program": "gust"}
            }),
        )?;
        let f2 = sample_columns(
            &r,
            &pulse_second,
            &[1],
            constants::SCENE_BUFFER_PAGE_BYTES,
            &["gas_fine_density", "gas_fine_temperature", "gas_substeps"],
        )?;
        assert_eq!(f2[0][2][2], n_sub);
        let expected_d2 = 0.4 - expected_d1;
        let max_fine_d2 = f2[0][0].iter().map(|&w| f32::from_bits(w)).fold(0.0_f32, f32::max);
        assert!(
            (max_fine_d2 - expected_d2).abs() < 1e-3,
            "second-half source pulse fine density {max_fine_d2} != expected {expected_d2} (must not scale last rate by outer dt)"
        );

        // 3. Modifier first-half pulse over a rejected trial followed by CFL subdivision.
        let mod_pulse = scene(
            json!({
                "mod_pulse": {"source": r#"
                    import sim;
                    public struct Inputs {};
                    public SmokeValues modifier(Cell c, SmokeRate r, Inputs i) {
                        if (c.time < 0.05) return {c.density + 4.0 * c.dt, c.temperature + 4000.0 * c.dt, c.fuel};
                        return {c.density, c.temperature, c.fuel};
                    }
                "#},
                "gust": {"source": gust}
            }),
            json!({
                "name": "gas",
                "boundary": "open",
                "dt": 0.1,
                "buoyancy": 0.0,
                "cooling_rate": 0.0,
                "burn_rate": 0.0,
                "domain": domain,
                "sources": [],
                "modifier": {"program": "mod_pulse"},
                "force": {"program": "gust"}
            }),
        )?;
        let fm = sample_columns(
            &r,
            &mod_pulse,
            &[1],
            constants::SCENE_BUFFER_PAGE_BYTES,
            &["gas_fine_density", "gas_fine_temperature", "gas_substeps"],
        )?;
        assert_eq!(fm[0][2][2], n_sub);
        let max_fine_dm = fm[0][0].iter().map(|&w| f32::from_bits(w)).fold(0.0_f32, f32::max);
        let max_fine_tm = fm[0][1].iter().map(|&w| f32::from_bits(w)).fold(0.0_f32, f32::max);
        assert!(
            (max_fine_dm - expected_d1).abs() < 1e-3,
            "first-half modifier pulse fine density {max_fine_dm} != expected {expected_d1}"
        );
        assert!(
            (max_fine_tm - expected_d1 * 1000.0).abs() < 0.5,
            "first-half modifier pulse fine temperature {max_fine_tm} != expected {}",
            expected_d1 * 1000.0
        );
        Ok(())
    }
}
