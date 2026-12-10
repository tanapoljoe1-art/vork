#[test]
fn collider_translation_uses_the_subtree_placement_frame() -> Result<()> {
    let node = |name: &str, x: f32| -> Result<EvalNode> {
        Ok(EvalNode {
            camera: None,
            node: vork_scene::v2::from_test_value(serde_json::json!({
                "name": name,
                "translation": [x, 0.0, 0.0],
            }))?,
            parent: None,
            world: Mat4::from_translation(Vec3::new(x, 0.0, 0.0)),
            dynamic: false,
            embedded: None,
        })
    };
    let nodes = [node("source", 10.0)?, node("placement", 40.0)?];
    let worlds = [nodes[0].world, nodes[1].world];
    let sampled = values::SampledNodes::new(&nodes, &[None, None]);
    let reference = crate::geometry_reference::Reference {
        object: 0,
        root: install::MeshRoot {
            node: 0,
            subtree_placement: Some((1, 0)),
            local: Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)),
            time_offset: 0.0,
            instance_index: None,
            imported_visibility: 0,
            imported_pose: None,
            closed_solid: false,
        },
        slot: 0,
        vertex_word: 0,
        palette_word: 0,
        count: 0,
        area: None,
    };
    let frame = ColliderFrame::sample(&reference.root, &sampled, &worlds);
    assert_eq!(frame.columns[3], [43.0, 0.0, 0.0]);
    assert_eq!(frame.translation_residual, [0.0; 3]);
    Ok(())
}

#[test]
fn area_cdf_wgsl_parses_and_validates() -> Result<()> {
    let module = wgpu::naga::front::wgsl::parse_str(AREA_CDF_WGSL)
        .map_err(|error| anyhow::anyhow!("WGSL parse failed: {}", error.emit_to_string(AREA_CDF_WGSL)))?;
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    );
    validator.validate(&module)?;
    let entries: Vec<&str> = module.entry_points.iter().map(|ep| ep.name.as_str()).collect();
    assert_eq!(entries, ["area_faces", "area_blocks", "area_supers"]);
    Ok(())
}

fn read_particle_column(r: &Renderer, installed: &InstalledScene, name: &str) -> Result<Vec<u32>> {
    installed.compute.as_ref().context("missing compute")?.read_scope_column(r, name)
}

fn advance_particles_to_tick(
    r: &Renderer,
    installed: &InstalledScene,
    sim: &vork_scene::v2::Simulation,
    tick: u32,
) -> Result<()> {
    installed.compute.as_ref().context("missing compute")?.advance_to_tick(r, sim, tick)
}

#[test]
#[ignore = "requires GPU and pinned Slang"]
fn surface_particles_sample_world_area_and_skip_degenerate_triangles() -> Result<()> {
    let r = Renderer::new()?;
    // Mesh spanning >256 faces (multiple 256-face blocks, including an
    // all-degenerate middle block):
    // - 2 leading degenerate triangles at x = -50
    // - Triangle A at x in [0, 1], y in [0, 2] (area = 1.0)
    // - 300 interior degenerate triangles at x = -50
    // - Triangle B at x in [10, 13], y in [0, 6] (area = 9.0)
    // - 10 trailing degenerate triangles at x = -50
    let positions = vec![
        [-50.0f32, 0.0, 0.0], [-50.0, 0.0, 0.0], [-50.0, 1.0, 0.0],
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0],
        [10.0, 0.0, 0.0], [13.0, 0.0, 0.0], [10.0, 6.0, 0.0],
    ];
    let normals = vec![[0.0f32, 0.0, 1.0]; positions.len()];
    let mut indices: Vec<u32> = Vec::new();
    for _ in 0..2 { indices.extend([0, 1, 2]); }
    indices.extend([3, 4, 5]);
    for _ in 0..300 { indices.extend([0, 1, 2]); }
    indices.extend([6, 7, 8]);
    for _ in 0..10 { indices.extend([0, 1, 2]); }

    let base = serde_json::json!({
        "version": 2,
        "buffers": {
            "pos": {"type": "vec3", "data": positions},
            "nrm": {"type": "vec3", "data": normals},
            "idx": {"type": "u32", "data": indices},
        },
        "geometry": {
            "emitter_mesh": {"attributes": {"POSITION": "pos", "NORMAL": "nrm"}, "indices": "idx"},
        },
        "materials": {"mat": {}},
        "nodes": [
            {"type": "mesh", "name": "emitter", "geometry": "emitter_mesh", "materials": ["mat"]},
            {"type": "camera", "name": "camera", "translation": [0, 0, 10]},
        ],
        "render": {"camera": "camera", "resolution": [32, 32], "fps": 1, "duration": 2},
    });
    let req = serde_json::json!({
        "scene": base,
        "options": {
            "name": "sparks",
            "rate": 4000,
            "lifetime": 2.0,
            "dt": 1.0,
            "gravity": [0, 0, 0],
            "velocity": [0, 0, 0],
            "emitter": {"type": "surface", "node": "emitter"},
        }
    });
    let expanded = vork_std::sim::evaluate("particles", &req.to_string())?["scene"].take();
    let scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(expanded)?;
    let sim = scene.simulation.clone().context("missing simulation")?;
    let installed = r.install(scene, std::path::Path::new("."))?;

    advance_particles_to_tick(&r, &installed, &sim, 1)?;
    let alive = read_particle_column(&r, &installed, "sparks_alive")?;
    let ids = read_particle_column(&r, &installed, "sparks_id")?;
    let pos_words = read_particle_column(&r, &installed, "sparks_position")?;
    let mut on_a = 0usize;
    let mut on_b = 0usize;
    for i in 0..4000usize {
        assert_eq!(alive[i], 1, "slot {i} should be alive");
        assert_eq!(ids[i], i as u32, "slot {i} birth ID must be deterministic");
        let x = f32::from_bits(pos_words[i * 3]);
        let y = f32::from_bits(pos_words[i * 3 + 1]);
        let z = f32::from_bits(pos_words[i * 3 + 2]);
        assert!(z.abs() < 1e-5, "z must stay on surface plane: {z}");
        if x >= -1e-4 && x <= 1.0 + 1e-4 && y >= -1e-4 && y <= 2.0 + 1e-4 {
            on_a += 1;
        } else if x >= 10.0 - 1e-4 && x <= 13.0 + 1e-4 && y >= -1e-4 && y <= 6.0 + 1e-4 {
            on_b += 1;
        } else {
            anyhow::bail!("particle {i} landed off valid triangles (e.g. degenerate): ({x}, {y}, {z})");
        }
    }
    assert_eq!(on_a + on_b, 4000);
    let frac_b = on_b as f64 / 4000.0;
    assert!((frac_b - 0.9).abs() < 0.03, "expected ~0.9 on area-9 triangle, got {frac_b:.4} ({on_b}/4000)");

    // Rewind and re-advance: deterministic IDs and identical bit-for-bit positions.
    advance_particles_to_tick(&r, &installed, &sim, 0)?;
    advance_particles_to_tick(&r, &installed, &sim, 1)?;
    assert_eq!(read_particle_column(&r, &installed, "sparks_id")?, ids);
    assert_eq!(read_particle_column(&r, &installed, "sparks_position")?, pos_words);

    // Non-uniform world scale: two equal local triangles (XY plane vs YZ plane),
    // stretched 9x along X -> 9:1 world-area ratio.
    let scaled_base = serde_json::json!({
        "version": 2,
        "buffers": {
            "pos": {"type": "vec3", "data": [
                [0,0,0], [1,0,0], [0,1,0],
                [0,0,10], [0,1,10], [0,0,11],
            ]},
            "nrm": {"type": "vec3", "data": [
                [0,0,1],[0,0,1],[0,0,1], [1,0,0],[1,0,0],[1,0,0]
            ]},
            "idx": {"type": "u32", "data": [0,1,2, 3,4,5]},
        },
        "geometry": {
            "emitter_mesh": {"attributes": {"POSITION": "pos", "NORMAL": "nrm"}, "indices": "idx"},
        },
        "materials": {"mat": {}},
        "nodes": [
            {"type": "mesh", "name": "emitter", "geometry": "emitter_mesh", "materials": ["mat"], "scale": [9, 1, 1]},
            {"type": "camera", "name": "camera", "translation": [0, 0, 10]},
        ],
        "render": {"camera": "camera", "resolution": [32, 32], "fps": 1, "duration": 2},
    });
    let scaled_req = serde_json::json!({
        "scene": scaled_base,
        "options": {
            "name": "sparks", "rate": 4000, "lifetime": 2.0, "dt": 1.0,
            "gravity": [0, 0, 0], "velocity": [0, 0, 0],
            "emitter": {"type": "surface", "node": "emitter"},
        }
    });
    let scaled_scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(
        vork_std::sim::evaluate("particles", &scaled_req.to_string())?["scene"].take(),
    )?;
    let scaled_sim = scaled_scene.simulation.clone().context("missing simulation")?;
    let scaled_installed = r.install(scaled_scene, std::path::Path::new("."))?;
    advance_particles_to_tick(&r, &scaled_installed, &scaled_sim, 1)?;
    let scaled_pos = read_particle_column(&r, &scaled_installed, "sparks_position")?;
    let on_xy = (0..4000usize).filter(|&i| f32::from_bits(scaled_pos[i * 3 + 2]) < 5.0).count();
    let frac_xy = on_xy as f64 / 4000.0;
    assert!((frac_xy - 0.9).abs() < 0.03, "expected ~0.9 on stretched XY triangle, got {frac_xy:.4}");

    // All-degenerate (zero total area) mesh emits zero live particles.
    let degen_base = serde_json::json!({
        "version": 2,
        "buffers": {
            "pos": {"type": "vec3", "data": [[0,0,0], [1,0,0], [2,0,0]]},
            "nrm": {"type": "vec3", "data": [[0,0,1], [0,0,1], [0,0,1]]},
            "idx": {"type": "u32", "data": [0,1,2, 0,1,2]},
        },
        "geometry": {
            "emitter_mesh": {"attributes": {"POSITION": "pos", "NORMAL": "nrm"}, "indices": "idx"},
        },
        "materials": {"mat": {}},
        "nodes": [
            {"type": "mesh", "name": "emitter", "geometry": "emitter_mesh", "materials": ["mat"]},
            {"type": "camera", "name": "camera", "translation": [0, 0, 10]},
        ],
        "render": {"camera": "camera", "resolution": [32, 32], "fps": 1, "duration": 2},
    });
    let degen_req = serde_json::json!({
        "scene": degen_base,
        "options": {
            "name": "sparks", "rate": 64, "lifetime": 2.0, "dt": 1.0,
            "gravity": [0, 0, 0], "velocity": [0, 0, 0],
            "emitter": {"type": "surface", "node": "emitter"},
        }
    });
    let degen_scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(
        vork_std::sim::evaluate("particles", &degen_req.to_string())?["scene"].take(),
    )?;
    let degen_sim = degen_scene.simulation.clone().context("missing simulation")?;
    let degen_installed = r.install(degen_scene, std::path::Path::new("."))?;
    advance_particles_to_tick(&r, &degen_installed, &degen_sim, 1)?;
    let degen_alive = read_particle_column(&r, &degen_installed, "sparks_alive")?;
    let degen_count = read_particle_column(&r, &degen_installed, "sparks_count")?;
    assert!(degen_alive.iter().all(|&a| a == 0), "zero-area emitter must not emit live particles");
    assert_eq!(degen_count[0], 0);

    // Multi-superblock mesh (>65,536 faces, exercising area_supers):
    // face 10 in superblock 0 has area 1.0, face 66,000 in superblock 1 has area 9.0,
    // all other 66,098 faces are degenerate.
    let mut big_indices: Vec<u32> = Vec::with_capacity(66_100 * 3);
    for f in 0..66_100u32 {
        match f {
            10 => big_indices.extend([3, 4, 5]),
            66_000 => big_indices.extend([6, 7, 8]),
            _ => big_indices.extend([0, 1, 2]),
        }
    }
    let big_base = serde_json::json!({
        "version": 2,
        "buffers": {
            "pos": {"type": "vec3", "data": positions},
            "nrm": {"type": "vec3", "data": normals},
            "idx": {"type": "u32", "data": big_indices},
        },
        "geometry": {
            "emitter_mesh": {"attributes": {"POSITION": "pos", "NORMAL": "nrm"}, "indices": "idx"},
        },
        "materials": {"mat": {}},
        "nodes": [
            {"type": "mesh", "name": "emitter", "geometry": "emitter_mesh", "materials": ["mat"]},
            {"type": "camera", "name": "camera", "translation": [0, 0, 10]},
        ],
        "render": {"camera": "camera", "resolution": [32, 32], "fps": 1, "duration": 2},
    });
    let big_req = serde_json::json!({
        "scene": big_base,
        "options": {
            "name": "sparks", "rate": 2000, "lifetime": 2.0, "dt": 1.0,
            "gravity": [0, 0, 0], "velocity": [0, 0, 0],
            "emitter": {"type": "surface", "node": "emitter"},
        }
    });
    let big_scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(
        vork_std::sim::evaluate("particles", &big_req.to_string())?["scene"].take(),
    )?;
    let big_sim = big_scene.simulation.clone().context("missing simulation")?;
    let big_installed = r.install(big_scene, std::path::Path::new("."))?;
    advance_particles_to_tick(&r, &big_installed, &big_sim, 1)?;
    let big_pos = read_particle_column(&r, &big_installed, "sparks_position")?;
    let mut big_a = 0usize;
    let mut big_b = 0usize;
    for i in 0..2000usize {
        let x = f32::from_bits(big_pos[i * 3]);
        if x >= -1e-4 && x <= 1.0 + 1e-4 {
            big_a += 1;
        } else if x >= 10.0 - 1e-4 && x <= 13.0 + 1e-4 {
            big_b += 1;
        } else {
            anyhow::bail!("superblock test particle {i} landed on degenerate triangle: x={x}");
        }
    }
    assert_eq!(big_a + big_b, 2000);
    let big_frac_b = big_b as f64 / 2000.0;
    assert!((big_frac_b - 0.9).abs() < 0.04, "expected ~0.9 in superblock 1, got {big_frac_b:.4}");
    Ok(())
}

#[test]
#[ignore = "requires GPU and pinned Slang"]
fn surface_particles_prepare_area_cdf_once_per_changed_pose() -> Result<()> {
    let r = Renderer::new()?;
    let make_scene = |animation: serde_json::Value, morph: bool| -> Result<serde_json::Value> {
        let mut scene = serde_json::json!({
            "version": 2,
            "buffers": {
                "pos": {"type": "vec3", "data": [
                    [0,0,0], [1,0,0], [0,1,0],
                    [0,0,10], [0,1,10], [0,0,11],
                ]},
                "nrm": {"type": "vec3", "data": [
                    [0,0,1],[0,0,1],[0,0,1], [1,0,0],[1,0,0],[1,0,0]
                ]},
                "idx": {"type": "u32", "data": [0,1,2, 3,4,5]},
            },
            "geometry": {
                "emitter_mesh": {"attributes": {"POSITION": "pos", "NORMAL": "nrm"}, "indices": "idx"},
            },
            "materials": {"mat": {}},
            "nodes": [
                {"type": "mesh", "name": "emitter", "geometry": "emitter_mesh", "materials": ["mat"]},
                {"type": "camera", "name": "camera", "translation": [0, 0, 10]},
            ],
            "animation": animation,
            "render": {"camera": "camera", "resolution": [32, 32], "fps": 1, "duration": 10},
        });
        if morph {
            scene["buffers"]["morph_pos"] = serde_json::json!({
                "type": "vec3",
                "data": [
                    [0,0,0], [0,0,0], [0,0,0],
                    [0,0,0], [0,2,0], [0,0,2],
                ]
            });
            scene["geometry"]["emitter_mesh"]["morphs"] = serde_json::json!({
                "grow": {"POSITION": "morph_pos"}
            });
            scene["nodes"][0]["morph_weights"] = serde_json::json!({"grow": 0.0});
        }
        let req = serde_json::json!({
            "scene": scene,
            "options": {
                "name": "sparks", "rate": 200, "lifetime": 1.0, "dt": 1.0,
                "gravity": [0, 0, 0], "velocity": [0, 0, 0],
                "emitter": {"type": "surface", "node": "emitter"},
            }
        });
        Ok(vork_std::sim::evaluate("particles", &req.to_string())?["scene"].take())
    };

    // 1. Static emitter: 8 ticks -> exactly 1 area CDF build total.
    let static_scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(make_scene(serde_json::json!([]), false)?)?;
    let static_sim = static_scene.simulation.clone().context("missing simulation")?;
    let static_installed = r.install(static_scene, std::path::Path::new("."))?;
    advance_particles_to_tick(&r, &static_installed, &static_sim, 8)?;
    assert_eq!(static_installed.compute.as_ref().unwrap().area_rebuilds(), 1, "static emitter must build area CDF once");

    // 2. Purely translating emitter: linear 3x3 is invariant -> 1 build across 8 ticks,
    //    while emitted particle world positions follow the translation.
    let trans_scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(make_scene(serde_json::json!([{
        "tracks": [{"path": ["nodes", "emitter", "translation"], "keys": [[0, [0,0,0]], [8, [80,0,0]]]}]
    }]), false)?)?;
    let trans_sim = trans_scene.simulation.clone().context("missing simulation")?;
    let trans_installed = r.install(trans_scene, std::path::Path::new("."))?;
    advance_particles_to_tick(&r, &trans_installed, &trans_sim, 8)?;
    assert_eq!(trans_installed.compute.as_ref().unwrap().area_rebuilds(), 1, "purely translating emitter must not rebuild area CDF");
    let trans_pos = read_particle_column(&r, &trans_installed, "sparks_position")?;
    let trans_alive = read_particle_column(&r, &trans_installed, "sparks_alive")?;
    let latest_x: Vec<f32> = (0..trans_alive.len())
        .filter(|&i| trans_alive[i] != 0)
        .map(|i| f32::from_bits(trans_pos[i * 3]))
        .collect();
    assert!(latest_x.iter().any(|&x| x >= 69.0), "translated particles should spawn near x=70: {latest_x:?}");

    // 3. Stepped non-uniform scale: holds [1,1,1] for ticks 0..3, jumps to [9,1,1] for ticks 3..6,
    //    collapses to [0,0,0] for tick 6..8 -> exactly 3 builds total (once per distinct scale!).
    let scale_scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(make_scene(serde_json::json!([{
        "tracks": [{
            "path": ["nodes", "emitter", "scale"],
            "interpolation": "STEP",
            "keys": [[0, [1,1,1]], [3, [9,1,1]], [6, [0,0,0]]]
        }]
    }]), false)?)?;
    let scale_sim = scale_scene.simulation.clone().context("missing simulation")?;
    let scale_installed = r.install(scale_scene, std::path::Path::new("."))?;
    advance_particles_to_tick(&r, &scale_installed, &scale_sim, 6)?;
    assert_eq!(scale_installed.compute.as_ref().unwrap().area_rebuilds(), 2, "stepped scale should build once per distinct scale pose");
    advance_particles_to_tick(&r, &scale_installed, &scale_sim, 7)?;
    assert_eq!(scale_installed.compute.as_ref().unwrap().area_rebuilds(), 3);
    let collapsed_count = read_particle_column(&r, &scale_installed, "sparks_count")?;
    assert_eq!(collapsed_count[0], 0, "collapsed zero-scale pose must emit zero particles");

    // 4. Stepped morph deformation: holds weight=0 for ticks 0..3, jumps to weight=1 for ticks 3..6
    //    -> 2 builds total, and particles born at weight=1 shift to ~90% on the grown YZ triangle.
    let morph_scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(make_scene(serde_json::json!([{
        "tracks": [{
            "path": ["nodes", "emitter", "morph_weights", "grow"],
            "interpolation": "STEP",
            "keys": [[0, 0.0], [3, 1.0]]
        }]
    }]), true)?)?;
    let morph_sim = morph_scene.simulation.clone().context("missing simulation")?;
    let morph_installed = r.install(morph_scene, std::path::Path::new("."))?;
    advance_particles_to_tick(&r, &morph_installed, &morph_sim, 6)?;
    assert_eq!(morph_installed.compute.as_ref().unwrap().area_rebuilds(), 2, "stepped morph should build once per distinct deformed pose");
    let morph_pos = read_particle_column(&r, &morph_installed, "sparks_position")?;
    let morph_alive = read_particle_column(&r, &morph_installed, "sparks_alive")?;
    let live: Vec<usize> = (0..morph_alive.len()).filter(|&i| morph_alive[i] != 0).collect();
    assert_eq!(live.len(), 200);
    let on_yz = live.iter().filter(|&&i| f32::from_bits(morph_pos[i * 3 + 2]) > 5.0).count();
    let frac_yz = on_yz as f64 / live.len() as f64;
    assert!(frac_yz > 0.78, "morphed YZ triangle (9x area) should dominate births, got {frac_yz:.3} ({on_yz}/200)");
    Ok(())
}
