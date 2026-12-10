use super::*;

#[test]
fn geometry_sampling_phase_follows_the_compiled_reference_view() -> Result<()> {
    use serde_json::json;
    let renderer = pollster::block_on(Renderer::create(
        crate::DeviceNeeds::ALL,
        crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: true }),
    ))?;
    let mut source = json!({
        "version": 2,
        "buffers": {
            "sample": {"type": "f32", "data": [0]},
            "history": {"type": "f32", "data": [0]},
            "points": {"type": "vec3", "data": [[0,0,0], [1,0,0], [0,1,0]]},
            "normals": {"type": "vec3", "data": [[0,0,1], [0,0,1], [0,0,1]]}
        },
        "geometry": {"surface": {"attributes": {"POSITION": "points", "NORMAL": "normals"}}},
        "materials": {
            "mat": {},
            "sample": {"program": "sample", "inputs": {
                "value": {"buffer": "sample"},
                "body": {"geometry": "unused"},
                "collider": {"geometry": "wall"},
                "collider_previous": {"buffer": "history"},
                "collider_current": {"buffer": "history"}
            }}
        },
        "programs": {"sample": {"schedule": "simulation", "dispatch": 1}},
        "simulation": {"t0": 0, "dt": "1/8", "seed": 0, "state": ["sample", "history"],
                       "init": ["sample"], "steps": ["sample"]},
        "nodes": [
            {"type": "mesh", "name": "wall", "geometry": "surface", "materials": ["mat"]},
            {"type": "mesh", "name": "unused", "geometry": "surface", "materials": ["mat"]},
            {"type": "camera", "name": "camera", "translation": [0,0,4]}
        ]
    });
    for (read, phase) in [
        ("geometry_to_world(i.collider,geometry_POSITION_load(i.collider,0u))", tick_order::Sample::Start),
        ("_vork_geometry_tick_end_position(i.collider,0u)", tick_order::Sample::End),
    ] {
        source["programs"]["sample"]["source"] = json!(format!(
            "import vork; struct Inputs {{Geometry body; Geometry collider;}};
            void compute(ComputeContext c,Inputs i) {{value_store(0,({read}).x);}}"
        ));
        let scene = renderer.install(v2::from_test_value(source.clone())?, Path::new("."))?;
        let compute = scene.compute.as_ref().context("missing simulation compute")?;
        let (run, _, _) = &compute.tick_runs[0];
        assert_eq!(run.ranges[0].0, phase);
    }
    Ok(())
}

// Read the public interface from actual generated Slang, not a second expected
// symbol list. Bodies, resource declarations and private implementation names
// are deliberately excluded; return types, overloads and constants are retained.
fn interface(source: &str) -> BTreeSet<String> {
    let mut result = BTreeSet::new();
    let declarations = source
        .lines()
        .filter(|line| !line.starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n");
    let mut depth = 0;
    let mut start = 0;
    for (at, c) in declarations.char_indices() {
        if depth == 0 && (c == ';' || c == '{') {
            let text = declarations[start..at].trim();
            let text = text.strip_prefix("extern ").unwrap_or(text);
            if let Some(text) = text.strip_prefix("static const ").or_else(|| text.strip_prefix("property ")) {
                let words: Vec<_> = text.split_whitespace().collect();
                if words.len() >= 2 && !words[1].starts_with('_') {
                    result.insert(format!("{} {}", words[0], words[1]));
                }
            } else if let Some((head, parameters)) = text.split_once('(') {
                if !head.contains("[[") {
                    let words: Vec<_> = head.split_whitespace().collect();
                    if words.len() == 2
                        && !words[1].starts_with('_')
                        && !words[1].starts_with("vork_")
                    {
                        let types = parameters
                            .trim_end_matches(')')
                            .split(',')
                            .filter(|p| !p.trim().is_empty())
                            .map(|p| p.split_whitespace().next().unwrap())
                            .collect::<Vec<_>>()
                            .join(",");
                        result.insert(format!("{} {}({types})", words[0], words[1]));
                    }
                }
            }
            start = at + 1;
        }
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    start = at + 1;
                }
            }
            _ => {}
        }
    }
    for line in source.lines().filter(|line| line.starts_with("#define ")) {
        result.insert(line.split_whitespace().collect::<Vec<_>>().join(" "));
    }
    result
}

#[test]
fn catalog_matches_generated_compute_interface() -> Result<()> {
    let r = pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
    let base = Path::new(".");
    // Every buffer element kind, dimensions, atomics, previous state, numbered
    // and semantic geometry attributes, optional streams, and Geometry overloads.
    let mut value = serde_json::json!({
        "version":2,"nodes":[{"type":"camera"},{"type":"mesh","name":"mesh","geometry":"proxy"}],"render":{},
        "buffers":{"proxy_positions":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}},
        "programs":{"all":{"source":"struct Inputs { Geometry mesh; }; Closure surface(ShadingContext c,Inputs i){return unlit(float3(.2,.4,.6));} void compute(ComputeContext c,Inputs i){}", "schedule":"install","dispatch":1}},
        "materials":{"all":{"program":"all","inputs":{"mesh":{"geometry":"mesh"},"meshes":{"geometries":["mesh"]}}}},
        "geometry":{"proxy":{"attributes":{"POSITION":"proxy_positions"}},"shape":{"attributes":{"POSITION":"v3","NORMAL":"v3","TANGENT":"v4","TEXCOORD_0":"v2","COLOR_1":"v4","JOINTS_2":"u4","WEIGHTS_3":"v4","TEXCOORD_bad":"f"},"widths":"f","ids":"u","count":"u"}}
    });
    use v2::BufferType::*;
    for (name, kind) in [
        ("f", F32),
        ("i", I32),
        ("u", U32),
        ("v2", Vec2),
        ("v3", Vec3),
        ("v4", Vec4),
        ("ivec2", Ivec2),
        ("ivec3", Ivec3),
        ("ivec4", Ivec4),
        ("uvec2", Uvec2),
        ("uvec3", Uvec3),
        ("u4", Uvec4),
        ("matrix", Mat4),
        ("fluid_status", U32),
    ] {
        // An exhaustive match makes adding a buffer kind require test coverage.
        let ty = match kind {
            F32 => "f32",
            I32 => "i32",
            U32 => "u32",
            Vec2 => "vec2",
            Vec3 => "vec3",
            Vec4 => "vec4",
            Ivec2 => "ivec2",
            Ivec3 => "ivec3",
            Ivec4 => "ivec4",
            Uvec2 => "uvec2",
            Uvec3 => "uvec3",
            Uvec4 => "uvec4",
            Mat4 => "mat4",
        };
        let datum = match kind {
            F32 | I32 | U32 => serde_json::json!(1),
            Ivec2 | Uvec2 | Vec2 => serde_json::json!([0, 0]),
            Ivec3 | Uvec3 | Vec3 => serde_json::json!([0, 0, 0]),
            Ivec4 | Vec4 | Uvec4 => serde_json::json!([0, 0, 0, 1]),
            Mat4 => serde_json::json!([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
        };
        value["buffers"][name] =
            serde_json::json!({"type":ty,"data":[datum.clone(),datum.clone(),datum]});
        let grid = format!("grid_{name}");
        value["buffers"][&grid] = serde_json::json!({"type":ty,"dims":[1,1,1]});
        value["materials"]["all"]["inputs"][&grid] = serde_json::json!({"buffer":grid});
        value["materials"]["all"]["inputs"][name] = serde_json::json!({"buffer":name});
    }
    value["buffers"]["live"] = serde_json::json!({"type":"u32","data":[3]});
    value["materials"]["all"]["inputs"]["live"] = serde_json::json!({"buffer":"live"});
    value["geometry"]["shape"]["count"] = serde_json::json!("live");
    for points in [false, true] {
        let mut case = value.clone();
        if points {
            case["geometry"]["shape"]["topology"] = serde_json::json!("points");
            let attributes = case["geometry"]["shape"]["attributes"]
                .as_object_mut()
                .unwrap();
            for name in ["NORMAL", "TANGENT", "TEXCOORD_0"] {
                attributes.remove(name);
            }
        } else {
            let geometry = case["geometry"]["shape"].as_object_mut().unwrap();
            for name in ["widths", "ids", "count"] {
                geometry.remove(name);
            }
        }
        check_case(&r, base, case)?;
    }
    Ok(())
}

fn check_case(r: &Renderer, base: &Path, value: serde_json::Value) -> Result<()> {
    let mut scene = crate::test_scene(value, base)?;
    let decoded = buffers::SceneBuffers::decode(&scene, base)?;
    let named = ProgramBuffers::install(r, &scene, &decoded)?;
    let declarations = stage_declarations(&scene, &scene.materials["all"])?;
    let sim_index = PrepareSimIndex::new(&scene);
    let cache = PrepareCache::default();
    let expected = prepare_program(
        r,
        &scene,
        base,
        &named,
        &named,
        Some(&scene.geometry["shape"]),
        false,
        &scene.materials["all"],
        &scene.programs["all"],
        &sim_index,
        &cache,
    )?;
    let actual = interface(&declarations);
    eprintln!(
        "catalog/generated interface: {} signatures, constants and defines",
        actual.len()
    );
    assert_eq!(
        actual,
        interface(expected.header.strip_prefix(CONTEXT_BINDINGS).unwrap())
    );

    // Generate calls from the catalog itself: an added declaration must also
    // type-check in the unused compute body during surface compilation, and
    // have a real implementation when the same module compiles as compute.
    let mut body = String::new();
    for symbol in &actual {
        if symbol.starts_with("#define ") {
            let name = symbol.split_whitespace().nth(1).unwrap();
            writeln!(
                body,
                "\n#ifndef {name}\n#error missing generated define\n#endif"
            )?;
        } else if let Some((head, parameters)) = symbol.split_once('(') {
            let name = head.split_whitespace().nth(1).unwrap();
            let arguments = parameters
                .trim_end_matches(')')
                .split(',')
                .filter(|ty| !ty.is_empty())
                .map(|ty| {
                    if ty == "Geometry" {
                        "i.mesh".to_owned()
                    } else {
                        format!("({ty})0")
                    }
                })
                .collect::<Vec<_>>()
                .join(",");
            writeln!(body, "{name}({arguments});")?;
        } else {
            let name = symbol.split_whitespace().nth(1).unwrap();
            writeln!(body, "{{ let value = {name}; }}")?;
        }
    }
    let source = scene.programs["all"].source.as_ref().unwrap().replace(
        "void compute(ComputeContext c,Inputs i){}",
        &format!("void compute(ComputeContext c,Inputs i){{{body}}}"),
    );
    scene.programs.get_mut("all").unwrap().source = Some(source);
    let (source, origin) = programs::material_source(&scene, base, "all")?;
    vork_slang::Compiler::discover().compile_surface(
        &programs::abi(),
        &source,
        &origin,
        "allaccessors",
    )?;
    let abi = programs::abi();
    let mut modules: Vec<_> = crate::native::SOURCES
        .iter()
        .map(|(name, source)| (name.to_string(), source.to_string()))
        .collect();
    modules.extend(abi.native_modules());
    let surface = format!(
        "import vork;\n{source}\n[[vk::binding(0,0)]] RWStructuredBuffer<float4> result; [shader(\"compute\")][numthreads(1,1,1)] void main(){{result[0]=float4(surface((ShadingContext)0,(Inputs)0).base_color,1.);}}"
    );
    modules.push(("catalog_surface".into(), surface));
    let modules: Vec<_> = modules
        .iter()
        .map(|(name, source)| (name.as_str(), source.as_str()))
        .collect();
    use wgpu::Features;
    // Exercise both Vulkan page layouts. Slang's Metal target requires the
    // integer fallback even when the fixture's Noop device offers float atomics.
    let targets: [(_, &[Features]); 2] = [
        (
            crate::forward_variant::SPIRV_TARGET,
            &[Features::SHADER_FLOAT32_ATOMIC, Features::empty()],
        ),
        (crate::forward_variant::METAL_TARGET, &[Features::empty()]),
    ];
    for ((_, target, options), page_features) in targets {
        let mut flags = vec!["-target", target, "-O2", "-matrix-layout-row-major"];
        flags.extend_from_slice(options);
        let compiler = vork_slang::Compiler::discover();
        for &features in page_features {
            let named = ProgramBuffers::install_with_page_limit_and_features(
                r,
                &scene,
                &decoded,
                constants::SCENE_BUFFER_PAGE_BYTES,
                features,
            )?;
            let sim_index = PrepareSimIndex::new(&scene);
            let cache = PrepareCache::default();
            let prepared = prepare_program_inner(
                r,
                features,
                &scene,
                base,
                &named,
                &named,
                Some(&scene.geometry["shape"]),
                false,
                &scene.materials["all"],
                &scene.programs["all"],
                &sim_index,
                &cache,
            )?;
            let compute = prepared.artifact.slang.replacen(
                vork_slang::COMPUTE_PAGE_INTERFACE, &prepared.native_pages, 1,
            );
            let mut compute_modules = modules.clone();
            compute_modules.push(("catalog_compute", &compute));
            let code = compiler.compile_modules(
                &compute_modules,
                "catalog_compute",
                &[("vork_entry", "compute")],
                &flags,
            )?;
            assert!(!code.is_empty(), "catalog_compute {target} {features:?}");
            eprintln!(
                "compiled catalog_compute -> {target} {features:?}: {} bytes",
                code.len()
            );
        }
        let code = compiler.compile_modules(
            &modules,
            "catalog_surface",
            &[("main", "compute")],
            &flags,
        )?;
        assert!(!code.is_empty(), "catalog_surface {target}");
        eprintln!("compiled catalog_surface -> {target}: {} bytes", code.len());
    }
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang"]
fn multi_page_compute_reflects_only_the_read_history_page() -> Result<()> {
    let r = crate::test_renderer()?;
    let base = Path::new(".");
    let scene = crate::test_scene(serde_json::json!({
        "version":2,"render":{},"nodes":[{"type":"camera"}],
        "buffers":{
            "a":{"type":"u32","data":vec![1;64]},
            "b":{"type":"u32","data":vec![2;64]},
            "c":{"type":"u32","data":vec![3;64]}
        },
        "programs":{"step":{"schedule":"install","dispatch":64,
            "source":"struct Inputs {}; void compute(ComputeContext ctx,Inputs i){uint j=ctx.id.x; c_store(j,a_load(j)+b_load(j)+previous_b_load(j));}"
        }},
        "materials":{"step":{"program":"step","inputs":{"a":{"buffer":"a"},"b":{"buffer":"b"},"c":{"buffer":"c"}}}}
    }), base)?;
    let decoded = buffers::SceneBuffers::decode(&scene, base)?;
    let named = ProgramBuffers::install_with_page_limit(&r, &scene, &decoded, 256)?;
    let sim_index = PrepareSimIndex::new(&scene);
    let cache = PrepareCache::default();
    let prepared = prepare_program(&r,&scene,base,&named,&named,None,false,&scene.materials["step"],&scene.programs["step"],&sim_index,&cache)?;
    assert_eq!(prepared.used.len(), 3);
    let reflected = used_compute_bindings(&prepared.artifact.wgsl)?;
    let history: Vec<_> = prepared.implicit.iter().filter_map(|binding| match binding.input {
        GeometryInput::Previous(page) if reflected.contains(&binding.binding) => Some(page),
        _ => None,
    }).collect();
    assert_eq!(history, [named.bindings["b"].spans[0].page]);
    Ok(())
}

#[test]
fn geometry_array_uses_one_shader_and_installs_empty_arrays() -> Result<()> {
    use serde_json::json;
    let renderer = pollster::block_on(Renderer::create(
        crate::DeviceNeeds::ALL,
        crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: true }),
    ))?;
    let base = Path::new(".");
    let make_scene = |handles: &[&str], extra_unused_geometry: bool| {
        let mut nodes = vec![json!({"type": "camera", "name": "camera", "translation": [0, 0, 4]})];
        for i in 0..5 {
            nodes.push(json!({
                "type": "mesh",
                "name": format!("m{i}"),
                "geometry": "surface",
                "materials": ["mat"],
                "translation": [i as f32 + 1.0, 0.0, 0.0]
            }));
        }
        let mut materials = json!({
            "mat": {},
            "sample": {"program": "sample", "inputs": {
                "out": {"buffer": "out"},
                "colliders": {"geometries": handles}
            }}
        });
        let mut programs = json!({
            "sample": {
                "schedule": "install",
                "dispatch": 8,
                "source": "import vork; struct Inputs {}; void compute(ComputeContext c, Inputs i) { uint lane = c.id.x; if (lane == 0u) out_store(0u, float(colliders_count())); else out_store(lane, geometry_to_world(colliders_at(lane - 1u), float3(0.)).x); }"
            }
        });
        if extra_unused_geometry {
            programs["other"] = json!({
                "schedule": "install",
                "dispatch": 1,
                "source": "import vork; struct Inputs { Geometry unused; }; void compute(ComputeContext c, Inputs i) { unused_out_store(0u, 1.0); }"
            });
            materials["other"] = json!({
                "program": "other",
                "inputs": {"unused_out": {"buffer": "unused_out"}, "unused": {"geometry": "m0"}}
            });
        }
        json!({
            "version": 2,
            "buffers": {
                "out": {"type": "f32", "data": vec![0.0; 8]},
                "unused_out": {"type": "f32", "data": [0.0]},
                "points": {"type": "vec3", "data": [[0,0,0], [1,0,0], [0,1,0]]},
                "normals": {"type": "vec3", "data": [[0,0,1], [0,0,1], [0,0,1]]}
            },
            "geometry": {"surface": {"attributes": {"POSITION": "points", "NORMAL": "normals"}}},
            "materials": materials,
            "programs": programs,
            "nodes": nodes
        })
    };

    let mut shader_key = None;
    for (handles, extra_unused) in [
        (&[][..], false),
        (&[][..], true),
        (&["m0"][..], false),
        (&["m0", "m1", "m2", "m3", "m4"][..], false),
    ] {
        let value = make_scene(handles, extra_unused);
        let scene = v2::from_test_value(value.clone())?;
        let decoded = buffers::SceneBuffers::decode(&scene, base)?;
        let named = ProgramBuffers::install(&renderer, &scene, &decoded)?;
        let prepared = prepare(&renderer, &scene, base, Some(&named), &[])?;
        let unit = &prepared[&("sample".to_owned(), None)];
        if let Some((expected_key, expected_header)) = &shader_key {
            assert_eq!(*expected_key, unit.key, "handle count {} must reuse one compiled shader", handles.len());
            assert_eq!(expected_header, &unit.header, "handle count {} must keep identical generated header", handles.len());
        } else {
            shader_key = Some((unit.key, unit.header.clone()));
        }
        if handles.is_empty() {
            // Even when another program has an unused Geometry input, empty
            // Geometries keeps count_record.x == 0 so no reference table read can occur.
            assert_eq!(unit.layout[2][0], 0, "empty Geometries must zero count_record.x");
            assert_eq!(unit.layout[3][3], 0, "empty Geometries must encode descriptor.w == 0");
        }
        let installed = renderer.install(v2::from_test_value(value)?, base)?;
        assert!(installed.compute.is_some());
    }
    Ok(())
}

#[test]
fn writable_binding_macro_applies_to_any_writable_alias() -> Result<()> {
    use serde_json::json;
    let renderer = pollster::block_on(Renderer::create(
        crate::DeviceNeeds::ALL,
        crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: true }),
    ))?;
    let scene = json!({
        "version": 2,
        "buffers": {
            "custom_receipt": {"type": "u32", "data": [0]},
            "readonly_input": {"type": "u32", "data": [7]}
        },
        "materials": {
            "sim_step": {
                "program": "sim_step",
                "inputs": {"readonly_input": {"buffer": "readonly_input"}}
            },
            "step": {
                "program": "step",
                "inputs": {
                    "custom_receipt": {"buffer": "custom_receipt"},
                    "readonly_input": {"buffer": "readonly_input"}
                }
            }
        },
        "programs": {
            "sim_step": {
                "schedule": "simulation",
                "dispatch": 1,
                "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) { readonly_input_store(0u, readonly_input_load(0u)); }"
            },
            "step": {
                "schedule": "frame",
                "dispatch": 1,
                "source": "struct Inputs {};\nvoid compute(ComputeContext c, Inputs i) {\n#ifndef VORK_BOUND_custom_receipt\n#error missing generic VORK_BOUND_ macro on writable binding\n#endif\n#ifdef VORK_BOUND_readonly_input\n#error read-only binding must not define VORK_BOUND_\n#endif\ncustom_receipt_store(0u, readonly_input_load(0u));\n}"
            }
        },
        "simulation": {
            "t0": 0,
            "dt": "1/8",
            "seed": 0,
            "state": ["readonly_input"],
            "init": ["sim_step"],
            "steps": ["sim_step"]
        },
        "nodes": [{"type": "camera", "name": "camera", "translation": [0, 0, 4]}]
    });
    let parsed = v2::from_test_value(scene)?;
    let decls = stage_declarations(&parsed, &parsed.materials["step"])?;
    assert!(decls.contains("#define VORK_BOUND_custom_receipt 1"), "{decls}");
    assert!(!decls.contains("VORK_BOUND_readonly_input"), "{decls}");
    assert!(!decls.contains("VORK_FLUID_STATUS_BOUND"), "{decls}");
    let installed = renderer.install(parsed, Path::new("."))?;
    assert!(installed.compute.is_some());
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang"]
fn geometry_array_executes_empty_single_and_multi_slot_handles() -> Result<()> {
    use serde_json::json;
    let r = crate::test_renderer()?;
    let base = Path::new(".");
    for (handles, expected) in [
        (&[][..], vec![0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        (&["m0"][..], vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        (&["m0", "m1", "m2", "m3", "m4"][..], vec![5.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0]),
    ] {
        let mut nodes = vec![json!({"type": "camera", "name": "camera", "translation": [0, 0, 4]})];
        for i in 0..5 {
            nodes.push(json!({
                "type": "mesh",
                "name": format!("m{i}"),
                "geometry": "surface",
                "materials": ["mat"],
                "translation": [i as f32 + 1.0, 0.0, 0.0]
            }));
        }
        let value = json!({
            "version": 2,
            "buffers": {
                "out": {"type": "f32", "data": vec![-1.0; 8]},
                "points": {"type": "vec3", "data": [[0,0,0], [1,0,0], [0,1,0]]},
                "normals": {"type": "vec3", "data": [[0,0,1], [0,0,1], [0,0,1]]}
            },
            "geometry": {"surface": {"attributes": {"POSITION": "points", "NORMAL": "normals"}}},
            "materials": {
                "mat": {},
                "sample": {"program": "sample", "inputs": {
                    "out": {"buffer": "out"},
                    "colliders": {"geometries": handles}
                }}
            },
            "programs": {
                "sample": {
                    "schedule": "simulation",
                    "dispatch": 8,
                    "source": "import vork; struct Inputs {}; void compute(ComputeContext c, Inputs i) { uint lane = c.id.x; if (lane == 0u) out_store(0u, float(colliders_count())); else out_store(lane, geometry_to_world(colliders_at(lane - 1u), float3(0.)).x); }"
                }
            },
            "simulation": {
                "t0": 0,
                "dt": "1/8",
                "seed": 0,
                "state": ["out"],
                "init": ["sample"],
                "steps": ["sample"]
            },
            "nodes": nodes
        });
        let installed = r.install(v2::from_test_value(value)?, base)?;
        let mut frame = installed.create_frame_slot(&r, Default::default())?;
        frame.submit_outputs(
            &installed,
            &r,
            vork_time::Request::Frame(0, vork_time::Time::integer(24)),
            ReadbackOutputs::default(),
        )?;
        frame.collect(&r)?;
        let compute = installed.compute.as_ref().context("missing compute")?;
        let cursor = compute.cursor.lock().unwrap();
        let mut words = Vec::new();
        for (buf, offset, size) in compute.committed_column(&cursor, "out")? {
            words.extend(read_words(&r, buf, offset, (size / 4) as usize)?);
        }
        let actual: Vec<f32> = words.into_iter().map(f32::from_bits).collect();
        assert_eq!(actual, expected, "geometries {handles:?}");
    }
    Ok(())
}
