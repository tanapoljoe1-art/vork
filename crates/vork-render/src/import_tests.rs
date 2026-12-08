    #[test]
    fn optional_node_instancing_warns_for_each_affected_node() {
        let collector = crate::warnings::Collector::default();
        let _scope = collector.enter();
        let root = std::env::temp_dir().join(format!("vork-optional-instancing-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let data: Vec<u8> = [-1f32,0.,0., 1.,0.,0., 0.,1.,0., -3.,0.,0., -1.,0.,0., 1.,0.,0., 3.,0.,0.]
            .into_iter().flat_map(f32::to_le_bytes).collect();
        std::fs::write(root.join("mesh.bin"), data).unwrap();
        let asset = serde_json::json!({"asset":{"version":"2.0"},"extensionsUsed":["EXT_mesh_gpu_instancing"],
            "buffers":[{"uri":"mesh.bin","byteLength":84}],
            "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":48}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-1,0,0],"max":[1,1,0]},
                {"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "nodes":[{"name":"first","mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"TRANSLATION":1}}}},
                {"name":"second","mesh":0,"translation":[0,2,0],"scale":[2,1,1],"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"TRANSLATION":1}}}}],
            "scenes":[{"nodes":[0,1]}],"scene":0});
        let path = root.join("scene.gltf");
        std::fs::write(&path, serde_json::to_vec(&asset).unwrap()).unwrap();
        super::open(&path).unwrap();
        std::fs::remove_dir_all(root).unwrap();
        let warnings = collector.snapshot();
        assert_eq!(warnings.len(), 2);
        assert!(warnings.iter().all(|warning| warning.code == "gltf_instancing" && warning.dropped.contains("Export separate mesh nodes")));
    }
    #[test]
    fn cyclic_node_hierarchies_are_errors() {
        for nodes in [
            serde_json::json!([{"children":[0]}]),
            serde_json::json!([{"children":[1]},{"children":[2]},{"children":[0]}]),
            serde_json::json!([{}, {"children":[1]}]),
        ] {
            let bytes = serde_json::to_vec(&serde_json::json!({"asset":{"version":"2.0"},"nodes":nodes})).unwrap();
            let error = super::from_slice(&bytes).unwrap_err().to_string();
            assert!(error.contains("node hierarchy contains a cycle"), "{error}");
        }
    }

    #[test]
    fn node_hierarchy_rejects_shared_descendants_and_repeated_children() {
        for nodes in [
            serde_json::json!([{"children": [1, 2]}, {"children": [3]}, {"children": [3]}, {}]),
            serde_json::json!([{"children": [3, 3]}, {}, {}, {}]),
        ] {
            let bytes = serde_json::to_vec(&serde_json::json!({
                "asset": {"version": "2.0"}, "nodes": nodes, "scenes": [{"nodes": [0]}],
            })).unwrap();
            let error = super::from_slice(&bytes).expect_err("node 3 has two incoming edges");
            assert!(error.to_string().contains("node 3 has more than one incoming child edge"), "{error}");
        }
    }

    #[test]
    fn scene_roots_must_be_distinct_and_parentless() {
        for (roots, reason) in [
            (serde_json::json!([0, 0]), "lists root node 0 more than once"),
            (serde_json::json!([1]), "root node 1 has a parent"),
        ] {
            let bytes = serde_json::to_vec(&serde_json::json!({
                "asset": {"version": "2.0"}, "nodes": [{"children": [1]}, {}],
                "scenes": [{"nodes": [0]}, {"nodes": roots}], "scene": 0,
            })).unwrap();
            let error = super::from_slice(&bytes).expect_err("scene 1 has invalid roots");
            assert!(error.to_string().contains(&format!("glTF scene 1 {reason}")), "{error}");
        }
    }

    #[test]
    fn distinct_scenes_can_share_a_root() {
        super::from_slice(br#"{
            "asset": {"version": "2.0"},
            "nodes": [{"children": [1]}, {}, {}],
            "scenes": [{"nodes": [0]}, {"nodes": [2, 0]}]
        }"#).unwrap();
    }

    #[test]
    fn geometry_admission_respects_storage_before_allocation_limits() {
        let limits = wgpu::Limits {max_buffer_size: 256 << 20,
            max_storage_buffer_binding_size: 128 << 20, ..Default::default()};
        let limit = u64::from(limits.max_storage_buffer_binding_size);
        let node = "spray";
        assert_eq!(super::admit_geometry_streams(&limits, node, [limit; 3]).unwrap(), limit);
        // The random-scene regression fits a device allocation but cannot be
        // bound for hit reconstruction. Refuse before creating GPU resources.
        for stream in 0..3 {
            let mut bytes = [16; 3]; bytes[stream] = 181_678_560;
            let error = super::admit_geometry_streams(&limits, node, bytes).unwrap_err();
            assert_eq!(crate::failure::exit_code(&error), 4);
            let error = format!("{error:#}");
            assert!(error.contains("node \"spray\", geometry upload")
                && error.contains(["vertices", "attributes", "indices"][stream])
                && error.contains("181678560") && error.contains("134217728"), "{error}");
        }
        let generous = wgpu::Limits {max_storage_buffer_binding_size: 256 << 20, ..limits.clone()};
        super::admit_geometry_streams(&generous, node, [181_678_560; 3]).unwrap();
        let small = wgpu::Limits {max_buffer_size: 64 << 20, ..limits};
        assert_eq!(super::admit_geometry_streams(&small, node, [16; 3]).unwrap(), 64 << 20);
    }
    use super::*;

    #[test]
    fn unsupported_asset_formats_report_the_format_before_parsing() {
        for path in ["mesh.obj", "scene.abc"] {
            let error = format!("{:#}", open(Path::new(path)).unwrap_err());
            assert!(error.contains("unsupported asset format"), "{error}");
            assert!(error.contains("glTF/GLB, FBX, USD, SPZ and Gaussian PLY"), "{error}");
        }
        for bytes in [b"Kaydara FBX Binary  \0\x1a\0".as_slice(), b"  ; FBX 7.4.0 project file"] {
            let error = format!("{:#}", from_slice(bytes).unwrap_err());
            assert!(error.contains("Use the .fbx file extension"), "{error}");
        }
        assert!(format!("{:#}", from_slice(b"{bad gltf json").unwrap_err()).contains("key must be a string"));
    }

    fn glb(json: &[u8], length: u32) -> Vec<u8> {
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(length.to_le_bytes());
        bytes.extend((json.len() as u32).to_le_bytes());
        bytes.extend(b"JSON");
        bytes.extend(json);
        bytes
    }

    /// QA fuzz reproducers. Each panicked in gltf-json's validation, gltf's
    /// unwraps and `unreachable!` type matches, or vork's bufferView slice; each
    /// is now an error naming the problem.
    #[test]
    #[cfg(vork_private_tests)]
    fn malformed_documents_are_errors() {
        let seeds = Path::new(env!("CARGO_MANIFEST_DIR")).join("../vork-fuzz/seeds/gltf");
        for (seed, cause) in [
            ("position-accessor-out-of-range.gltf", "the glTF parser failed on malformed input (upstream panic at gltf-json-1.4.1/src/mesh.rs:151"),
            ("image-without-source.gltf", "glTF image 0 has neither a uri nor a bufferView"),
            ("image-view-without-mime-type.glb", "glTF image 0 is stored in a bufferView without the required mimeType"),
            ("image-view-past-buffer.glb", "glTF bufferView 5 (172 bytes at offset 574) runs past buffer 0 (272 bytes)"),
            ("buffer-uri-not-utf8.gltf", "correct the percent-encoded URI"),
            ("index-accessor-type.gltf", "indices: accessor 2 is Vec2 F32; glTF allows [Scalar] of [U8, U16, U32]"),
            ("texcoord-accessor-type.gltf", "TexCoords(0): accessor 2 is Vec2 U32; glTF allows [Vec2] of [U8, U16, F32]"),
            ("accessor-element-size.glb", "animation 0 channel 0 input: accessor 4 is Vec3 F32; glTF allows [Scalar] of [F32]"),
        ] {
            let error = format!("{:#}", crate::fuzz::gltf(&seeds.join(seed)).expect_err(seed));
            assert!(error.contains(cause), "{seed}: {error}");
        }
    }

    /// Install reads morph targets and inverse bind matrices by vertex and joint
    /// index; a short accessor is refused when the document is read.
    #[test]
    fn short_morph_targets_and_inverse_bind_matrices_are_errors() {
        let buffer = serde_json::json!([{"byteLength": 64, "uri": format!("data:application/octet-stream;base64,{}", "A".repeat(86) + "==")}]);
        let views = serde_json::json!([{"buffer": 0, "byteLength": 64}]);
        let vec3 = |count: usize| serde_json::json!({"bufferView": 0, "componentType": 5126, "count": count, "type": "VEC3", "min": [0, 0, 0], "max": [0, 0, 0]});
        for (target, name) in [("POSITION", "POSITION"), ("NORMAL", "NORMAL")] {
            let document = serde_json::json!({"asset": {"version": "2.0"}, "buffers": buffer, "bufferViews": views,
                "accessors": [vec3(3), vec3(1)],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "targets": [{target: 1}]}]}]});
            let error = from_slice(&serde_json::to_vec(&document).unwrap()).unwrap_err().to_string();
            assert!(error.contains(&format!("morph target 0 {name}: accessor 1 has 1 elements for 3 vertices")), "{error}");
        }
        let document = serde_json::json!({"asset": {"version": "2.0"}, "buffers": buffer, "bufferViews": views,
            "accessors": [vec3(3), vec3(2)], "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}]});
        let error = from_slice(&serde_json::to_vec(&document).unwrap()).unwrap_err().to_string();
        assert!(error.contains("Normals: accessor 1 has 2 elements for 3 vertices"), "{error}");
        // Within a primitive a wrong type is reported before a short count,
        // wherever each sits: a short NORMAL with a mistyped morph target.
        let document = serde_json::json!({"asset": {"version": "2.0"}, "buffers": buffer, "bufferViews": views,
            "accessors": [vec3(3), vec3(2), {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC2"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "targets": [{"POSITION": 2}]}]}]});
        let error = from_slice(&serde_json::to_vec(&document).unwrap()).unwrap_err().to_string();
        assert!(error.contains("morph target 0: accessor 2 is Vec2 F32"), "{error}");
        // Install reads skin influences and named attributes by vertex index too;
        // the document check is their only guard.
        for (name, accessor) in [
            ("JOINTS_0", serde_json::json!({"bufferView": 0, "componentType": 5123, "count": 2, "type": "VEC4"})),
            ("WEIGHTS_0", serde_json::json!({"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC4"})),
            ("_TEMPERATURE", serde_json::json!({"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"})),
        ] {
            let document = serde_json::json!({"asset": {"version": "2.0"}, "buffers": buffer, "bufferViews": views,
                "accessors": [vec3(3), accessor], "meshes": [{"primitives": [{"attributes": {"POSITION": 0, name: 1}}]}]});
            let error = from_slice(&serde_json::to_vec(&document).unwrap()).unwrap_err().to_string();
            assert!(error.contains("accessor 1 has 2 elements for 3 vertices"), "{name}: {error}");
        }
        let document = serde_json::json!({"asset": {"version": "2.0"}, "buffers": buffer, "bufferViews": views,
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 1, "type": "MAT4"}],
            "nodes": [{}, {}], "skins": [{"joints": [0, 1], "inverseBindMatrices": 0}]});
        let error = from_slice(&serde_json::to_vec(&document).unwrap()).unwrap_err().to_string();
        assert!(error.contains("skin 0: inverse bind matrices accessor 0 has 1 elements for 2 joints"), "{error}");
        let document = serde_json::json!({"asset": {"version": "2.0"}, "buffers": buffer, "bufferViews": views,
            "accessors": [vec3(3), vec3(3)],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "targets": [{"POSITION": 1}]}]}]});
        from_slice(&serde_json::to_vec(&document).unwrap()).unwrap();
    }

    #[test]
    fn short_accessor_stride_is_an_error() {
        let bytes=br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":12,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAA"}],"bufferViews":[{"buffer":0,"byteLength":12,"byteStride":4}],"accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"VEC3","min":[0,0,0],"max":[0,0,0]}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}
"#;
        let error=from_slice(bytes).unwrap_err().to_string();
        assert!(error.contains("byteStride 4 is smaller than its 12-byte element"),"{error}");
        let bytes=br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":16,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAAAAAA=="}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":1},{"buffer":0,"byteOffset":4,"byteLength":12,"byteStride":4}],"accessors":[{"componentType":5126,"count":1,"type":"VEC3","min":[0,0,0],"max":[0,0,0],"sparse":{"count":1,"indices":{"bufferView":0,"componentType":5121},"values":{"bufferView":1}}}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}
"#;
        let error=from_slice(bytes).unwrap_err().to_string();
        assert!(error.contains("sparse views must not declare byteStride"),"{error}");
    }

    #[test]
    fn malformed_glb_lengths_are_errors() {
        // Fuzz reproducers: a declared length below the header underflows gltf's `length - 12`
        // in Glb::from_reader (version 2) and Glb::from_slice (version 0).
        for bytes in [*b"glTF\x02\0\0\0\0\0\0\0", *b"glTF\0\0\0\0\0\0\0\0"] {
            let error = from_slice(&bytes).unwrap_err().to_string();
            assert!(error.contains("GLB header length 0"), "{error}");
        }
        let json = br#"{"asset":{"version":"2.0"}}     "#;
        let length = 20 + json.len() as u32;
        let error = from_slice(&glb(json, u32::MAX)).unwrap_err().to_string();
        assert!(error.contains("GLB header length"), "{error}");
        let mut chunk_past_end = glb(json, length);
        chunk_past_end[12] += 4;
        let error = from_slice(&chunk_past_end).unwrap_err().to_string();
        assert!(error.contains("GLB chunk at byte 12"), "{error}");
        let error = from_slice(&glb(json, 16)[..16]).unwrap_err().to_string();
        assert!(error.contains("GLB chunk header at byte 12"), "{error}");
        // A chunk appended past the declared length is not read.
        let mut appended = glb(json, length);
        appended.extend(4u32.to_le_bytes());
        appended.extend(b"BIN\0");
        appended.extend([0; 4]);
        let error = from_slice(&appended).unwrap_err().to_string();
        assert!(error.contains("GLB header length"), "{error}");
        assert!(from_slice(&glb(json, length)).unwrap().blob.is_none());
    }

    #[test]
    fn gltf_json_accepts_a_leading_byte_order_mark() {
        let json = br#"{"asset":{"version":"2.0"},"nodes":[{"name":"a"}]}"#;
        let document = from_slice(&[b"\xEF\xBB\xBF".as_slice(), json].concat()).unwrap().document;
        assert_eq!(document.nodes().next().unwrap().name(), Some("a"));
        // Binary glTF has no byte-order mark, valid or with a malformed length.
        let json = br#"{"asset":{"version":"2.0"}}     "#;
        for length in [20 + json.len() as u32, 12] {
            let error = from_slice(&[b"\xEF\xBB\xBF".as_slice(), &glb(json, length)].concat()).unwrap_err().to_string();
            assert!(error.contains("byte-order mark precedes binary glTF"), "{error}");
        }
    }

    #[test]
    fn audit090i_influence_sets_are_paired_and_numbered_before_sizing() {
        use gltf::Semantic::{Joints, Positions, Weights};
        assert_eq!(super::influence_sets([Positions, Joints(0), Weights(0), Joints(1), Weights(1)].into_iter()).unwrap(), 2);
        assert_eq!(super::influence_sets([Positions].into_iter()).unwrap(), 0);
        // One high-numbered pair used to size the table at 4,000,000 sets per vertex.
        let sparse = super::influence_sets([Positions, Joints(3_999_999), Weights(3_999_999)].into_iter()).unwrap_err();
        assert!(format!("{sparse:#}").contains("JOINTS_0 is missing (the mesh names JOINTS_3999999)"), "{sparse:#}");
        let unpaired = super::influence_sets([Joints(0), Joints(1), Weights(0)].into_iter()).unwrap_err();
        assert!(format!("{unpaired:#}").contains("pair JOINTS_n with WEIGHTS_n"), "{unpaired:#}");
    }

    #[test]
    fn audit090i_nested_draw_paths_share_their_ancestors() {
        // A chain of 30,000 nodes each drawing a mesh: every draw's path is one
        // link onto its parent's, not a copy of up to 30,000 ancestors.
        let depth = 30_000;
        let drawn = std::thread::Builder::new()
            .stack_size(256 << 10)
            .spawn(move || {
                let mut paths = vec![super::NodePath::default()];
                for index in 0..depth {
                    let next = paths.last().unwrap().child(index, String::new());
                    paths.push(next);
                }
                let leaf = paths.last().unwrap();
                assert_eq!(leaf.len(), depth);
                assert_eq!(leaf.last(), Some(&(depth - 1, String::new())));
                assert_eq!(leaf.ancestors().count(), depth);
                assert_eq!(leaf.nodes().first().map(|node| node.0), Some(0));
                // Each link is held by its own draw and its child's link only.
                let links = paths.iter().filter_map(|path| path.0.as_ref());
                assert!(links.map(std::sync::Arc::strong_count).all(|count| count <= 2));
                // Equal ancestry compares equal across separately built paths.
                let rebuilt: super::NodePath = (0..3).map(|index| (index, String::new())).collect();
                assert_eq!(rebuilt, paths[3]);
                assert_ne!(rebuilt, paths[4]);
                // Draws of one node share its link, so its identity groups them.
                assert_eq!(paths[3].clone().identity(), paths[3].identity());
                assert_ne!(rebuilt.identity(), paths[3].identity());
                // Dropping the whole chain unlinks it iteratively within a small stack.
                drop(paths);
            })
            .unwrap()
            .join();
        assert!(drawn.is_ok());
    }

    #[test]
    fn gltf_strips_fans_and_lines_keep_triangle_winding_and_source_slots() -> Result<()> {
        use gltf::mesh::Mode;
        use serde_json::json;
        let positions = [[0f32,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]];
        let mut bytes: Vec<u8> = positions.into_iter().flatten().flat_map(f32::to_le_bytes).collect();
        bytes.extend([0, 1, 3, 2]);
        let document = super::from_slice(&serde_json::to_vec(&json!({
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":52}],
            "bufferViews":[{"buffer":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":4}],
            "accessors":[
                {"bufferView":0,"componentType":5126,"type":"VEC3","count":4,"min":[0,0,0],"max":[1,1,0]},
                {"bufferView":1,"componentType":5121,"type":"SCALAR","count":4}
            ],
            "meshes":[{"primitives":[
                {"attributes":{"POSITION":0},"mode":1},
                {"attributes":{"POSITION":0},"mode":5},
                {"attributes":{"POSITION":0},"mode":0},
                {"attributes":{"POSITION":0},"mode":6,"indices":1}
            ]}],
            "scenes":[{"nodes":[0,1]}],"nodes":[{"mesh":0},{"mesh":0}]
        }))?)?.document;
        let selected = super::SelectedNodes::new(&document)?;
        let buffers = [gltf::buffer::Data(bytes)];
        let triangles = selected.primitives(&document).map(|(node,p)| {
            Ok((node,p.index(),p.mode(),super::TrianglePositions::read(&p,&buffers)?.indices))
        }).collect::<Result<Vec<_>>>()?;
        assert_eq!(triangles, [
            (0,1,Mode::TriangleStrip,vec![0,1,2,2,1,3]), (0,3,Mode::TriangleFan,vec![0,1,3,0,3,2]),
            (1,1,Mode::TriangleStrip,vec![0,1,2,2,1,3]), (1,3,Mode::TriangleFan,vec![0,1,3,0,3,2]),
        ]);
        let collector = crate::warnings::Collector::default();
        let _scope = collector.enter();
        let path = std::path::Path::new("modes.gltf");
        super::warn_source_features(&document, path);
        super::warn_source_features(&document, path);
        let warnings = collector.snapshot();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].dropped.contains("LINES, POINTS"));
        Ok(())
    }

    #[test]
    fn required_volume_preserves_thickness_and_declaration() -> Result<()> {
        let extensions = ["KHR_materials_transmission", "KHR_materials_volume"];
        let mut asset = serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": extensions,
            "materials": [{"extensions": {
                "KHR_materials_volume": {"thicknessFactor": 0.5},
                "KHR_materials_transmission": {"transmissionFactor": 1}
            }}]
        });
        for required in [false, true] {
            if required {
                asset["extensionsRequired"] = serde_json::json!(extensions);
            }
            let gltf = super::from_slice(&serde_json::to_vec(&asset)?)?;
            let material = gltf.materials().next().unwrap();
            assert_eq!(material.volume().unwrap().thickness_factor(), 0.5);
            assert_eq!(material.transmission().unwrap().transmission_factor(), 1.0);
            if required {
                assert!(gltf.extensions_required().eq(extensions));
            }
        }
        Ok(())
    }

    #[test]
    fn gltf_required_extensions_precede_schema_errors_in_gltf_and_glb() -> Result<()> {
        use serde_json::json;
        let required = ["KHR_draco_mesh_compression", "KHR_texture_basisu", "EXT_texture_webp",
            "EXT_meshopt_compression", "KHR_meshopt_compression", "KHR_mesh_quantization", "KHR_animation_pointer"];
        let json = serde_json::to_vec(&json!({"asset":{"version":"2.0"},"extensionsRequired":required,
            "textures":[{}],"animations":[{"channels":[{"sampler":0,"target":{"path":"pointer"}}],"samplers":[]}]}))?;
        let glb = gltf::binary::Glb {
            header:gltf::binary::Header{magic:*b"glTF",version:2,length:0},json:(&json[..]).into(),bin:None,
        }.to_vec()?;
        for bytes in [&json[..], &glb] {
            let err = super::from_slice(bytes).unwrap_err().to_string();
            assert!(err.contains("Re-export"), "{err}");
            for extension in required { assert!(err.contains(extension), "{err}"); }
        }
        Ok(())
    }

    #[test]
    fn gltf_admission_reads_core_images_and_skips_ignored_alternates() -> Result<()> {
        let mut json = serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["EXT_texture_webp"],
            "images": [{"uri": "core.png"}, {"uri": "https://example.invalid/alternate.webp"}],
            "textures": [{"source": 0, "extensions": {"EXT_texture_webp": {"source": 1}}}]
        });
        let base = std::path::Path::new(".");
        let gltf = super::from_slice(&serde_json::to_vec(&json)?)?;
        assert_eq!(super::validate_sources(super::ImageUse::Render, &gltf.document, None, base)?, [base.join("core.png")]);

        // A core reference to the same image still requires URI validation.
        json["textures"].as_array_mut().unwrap().push(serde_json::json!({"source": 1}));
        let gltf = super::from_slice(&serde_json::to_vec(&json)?)?;
        let error = super::validate_sources(super::ImageUse::Render, &gltf.document, None, base).unwrap_err();
        assert!(format!("{error:#}").contains("https://example.invalid/alternate.webp"));
        Ok(())
    }

    #[test]
    fn gltf_alternate_export_dependencies_keep_the_avif_sidecar() -> Result<()> {
        let gltf = super::from_slice(br#"{
            "asset":{"version":"2.0"},"extensionsUsed":["EXT_texture_webp","EXT_texture_avif"],
            "images":[{"uri":"webp.img"},{"uri":"core.png"},{"uri":"avif.img"}],
            "textures":[{"source":1,"extensions":{"EXT_texture_webp":{"source":0},"EXT_texture_avif":{"source":2}}}]
        }"#)?;
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let dependencies = |usage| super::validate_sources(usage, &gltf.document, None, base);
        assert_eq!(dependencies(super::ImageUse::Render)?, [base.join("core.png")]);
        assert_eq!(dependencies(super::ImageUse::ExportDependencies)?, [base.join("core.png"), base.join("avif.img")]);
        Ok(())
    }

    #[test]
    fn optional_pointer_preserves_node_channels_and_clip_indices() -> Result<()> {
        let bytes = br#"{
            "asset":{"version":"2.0"},"extensionsUsed":["KHR_animation_pointer"],
            "nodes":[{}],"buffers":[{"byteLength":16}],
            "bufferViews":[{"buffer":0,"byteLength":4},{"buffer":0,"byteOffset":4,"byteLength":12}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"SCALAR"},
                         {"bufferView":1,"componentType":5126,"count":1,"type":"VEC3"}],
            "animations":[
                {"name":"pointer only","samplers":[{"input":0,"output":1}],"channels":[
                    {"sampler":0,"target":{"path":"pointer","extensions":{"KHR_animation_pointer":{"pointer":"/nodes/0/translation"}}}}]},
                {"name":"mixed","samplers":[{"input":0,"output":1}],"channels":[
                    {"sampler":0,"target":{"path":"pointer","extensions":{"KHR_animation_pointer":{"pointer":"/nodes/0/scale"}}}},
                    {"sampler":0,"target":{"node":0,"path":"translation"}}]}
            ]
        }"#;
        let document = super::from_slice(bytes)?.document;
        let mut clips = document.animations();
        assert_eq!(clips.next().unwrap().channels().count(), 0);
        let clip = clips.next().unwrap();
        let channels = clip.channels().collect::<Vec<_>>();
        assert_eq!((clip.index(),clip.name(),channels.len()), (1,Some("mixed"),1));
        assert_eq!(channels[0].target().property(), gltf::animation::Property::Translation);
        Ok(())
    }

#[test]
fn static_point_clouds_append_exact_pages_without_searching_reusable_mesh_pages() -> anyhow::Result<()> {
    let upload = crate::points::ExpandedUpload::new(
        1, 8, vork_scene::v2::PointShape::Disc, false, &[], std::iter::empty(),
    );
    let layout = upload.layout;
    let disc = crate::points::disc_shape(8)?;
    let mut pages = super::GeometryPages::default();
    let limit = 4096;
    // Even a compatible page with enough spare capacity stays independent.
    assert_eq!(pages.pack(layout, vec![1; 12], vec![2; 20], &[0, 0, 0], limit, false), (0, 0, 0));
    pages.pages[0].vertices.reserve(limit);
    pages.pages[0].attributes.reserve(limit);
    pages.pages[0].indices.reserve(limit / 4);

    for cloud in 1..=128 {
        let (vertices, attributes) = layout.pack(&disc.vertices, &[], &disc.attributes);
        let pointers = (vertices.as_ptr(), attributes.as_ptr());
        assert_eq!(pages.pack(layout, vertices, attributes, &disc.indices, limit, true), (cloud, 0, 0));
        let page = &pages.pages[cloud];
        assert_eq!((page.vertices.as_ptr(), page.attributes.as_ptr()), pointers);
        assert_eq!(page.indices, disc.indices);
    }

    assert_eq!(pages.reusable, [0]);
    assert_eq!(pages.pack(layout, vec![3; 12], vec![4; 20], &[0, 0, 0], limit, false), (0, 12, 12));
    assert_eq!(pages.pages.len(), 129);
    Ok(())
}

fn mixed_point_pages(mesh_first: bool) -> anyhow::Result<(super::GeometryPages, u64, u64)> {
    let cloud = crate::points::discs(&[[0., 0., 0.], [2., 0., 0.]], &[1., 0.5], &[[0., 0., 1.]; 2], 8)?;
    let mesh = (&cloud.vertices[..3], &[0, 1, 2][..], false);
    let point = (cloud.vertices.as_slice(), cloud.indices.as_slice(), true);
    let order = if mesh_first { [mesh, point] } else { [point, mesh] };
    let layout = crate::geometry::VertexLayout::for_vertices(&cloud.vertices, false);
    let mut pages = super::GeometryPages::default();
    let mut sizes = [0; 2];
    for (vertices, indices, expanded) in order {
        let (packed, attributes) = layout.pack(vertices, &[], &cloud.attributes);
        pages.pack(layout, packed, attributes, indices, 4096, expanded);
        sizes[usize::from(expanded)] = layout.stream_bytes(vertices.len(), indices.len())?.iter().sum();
    }
    Ok((pages, sizes[0], sizes[1]))
}

#[test]
fn mixed_mesh_and_point_pages_share_the_device_limit() -> anyhow::Result<()> {
    let (device, _) = wgpu::Device::noop(&Default::default());
    let errors = crate::gpu_memory::Errors::default();
    for mesh_first in [true, false] {
        let (pages, mesh, cloud) = mixed_point_pages(mesh_first)?;
        let limit = mesh + cloud - 1;
        let mut resources = crate::install::StaticResources::default();
        let error = resources.upload_geometry_pages(pages, None, &device, &errors, false,
            limit).unwrap_err();
        assert!(error.to_string().contains(&format!("{limit} bytes of device memory available")));

        let (pages, ..) = mixed_point_pages(mesh_first)?;
        let uploaded = resources.upload_geometry_pages(pages, None, &device, &errors, false,
            mesh + cloud)?;
        assert_eq!(uploaded.iter().flatten().map(wgpu::Buffer::size).sum::<u64>(), mesh + cloud);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires a Vulkan device"]
fn changed_mesh_page_uses_reserved_vulkan_memory_at_zero_headroom() -> anyhow::Result<()> {
    use std::num::NonZeroU32;

    // The worker limit is process-wide.
    const CHILD: &str = "VORK_STATIC_PAGE_WORKER_LIMIT_TEST";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--ignored", "--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env(CHILD, "1")
            .status()?;
        anyhow::ensure!(status.success(), "Vulkan page upload test failed: {status}");
        return Ok(());
    }

    crate::set_gpu_memory_budget(NonZeroU32::new(2048).unwrap());
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
    let errors = crate::gpu_memory::Errors::install(&device, Default::default());
    let mut previous = crate::install::StaticResources::default();
    let (pages, ..) = mixed_point_pages(true)?;
    let original = previous.upload_geometry_pages(pages, Some(&Default::default()), &device, &errors,
        false, u64::MAX)?;
    let cache = crate::residency::Cache::new(&crate::gpu_memory::ledger(&device));
    let idle = crate::gpu_memory::buffer_init(&device, "idle cache", &[0; 4096], wgpu::BufferUsages::VERTEX);
    errors.check()?;
    drop(cache.insert(idle, 4096));
    crate::gpu_memory::poll(&device)?;

    let (used, _) = crate::residency::gpu_usage_headroom(&device).unwrap();
    let limit = NonZeroU32::new((used >> 20).try_into()?).unwrap();
    crate::set_gpu_memory_budget(limit);
    assert_eq!(crate::residency::available(&device), Some(0));
    let reserved = || device.generate_allocator_report().unwrap().total_reserved_bytes;
    let before = reserved();

    let (mut pages, ..) = mixed_point_pages(true)?;
    pages.pages[0].vertices[0] ^= 1;
    let mut next = crate::install::StaticResources::default();
    let changed = next.upload_geometry_pages(pages, Some(&previous), &device, &errors,
        false, u64::from(limit.get()) << 20)?;
    assert!(cache.is_resident());
    assert_eq!(reserved(), before);
    assert_ne!(changed[0][1], original[0][1]);
    assert_eq!(changed[0][0], original[0][0]);
    assert_eq!(changed[0][2], original[0][2]);
    assert_eq!(changed[1], original[1]);

    // A small page can use reserved memory, but a page larger than the
    // entire worker allowance must be refused before allocating any stream.
    crate::set_gpu_memory_budget(NonZeroU32::new(1).unwrap());
    let (mut pages, ..) = mixed_point_pages(true)?;
    pages.pages[0].vertices.resize(1 << 20, 0);
    let capacity = crate::points::ExpandedBudget::default().device_room(u64::MAX);
    let error = next.upload_geometry_pages(pages, None, &device, &errors, false, capacity).unwrap_err();
    assert!(error.to_string().contains("static geometry pages"), "{error:#}");
    assert!(error.is::<crate::gpu_memory::DeviceLimit>(), "{error:#}");
    assert_eq!(reserved(), before);
    Ok(())
}

#[test]
fn unchanged_point_page_reinstall_reserves_only_new_streams() -> anyhow::Result<()> {
    let (device, _) = wgpu::Device::noop(&Default::default());
    let errors = crate::gpu_memory::Errors::default();
    let mut previous = crate::install::StaticResources::default();
    let (pages, mesh, cloud) = mixed_point_pages(true)?;
    let original = previous.upload_geometry_pages(pages, Some(&Default::default()), &device, &errors,
        false, mesh + cloud)?;

    let mut next = crate::install::StaticResources::default();
    let (mut pages, ..) = mixed_point_pages(true)?;
    // A second placement of the same expanded cloud shares its streams.
    let point = &pages.pages[1];
    let (layout, vertices, attributes, indices) =
        (point.layout, point.vertices.clone(), point.attributes.clone(), point.indices.clone());
    pages.pack(layout, vertices, attributes, &indices, 4096, true);
    let reused = next.upload_geometry_pages(pages, Some(&previous), &device, &errors,
        false, 0)?;
    assert_eq!(reused[0], original[0]);
    assert_eq!(reused[1], original[1]);
    assert_eq!(reused[2], original[1]);

    let (mut pages, ..) = mixed_point_pages(true)?;
    pages.pages[1].vertices[0] ^= 1;
    let changed = next.upload_geometry_pages(pages, Some(&previous), &device, &errors,
        false, u64::MAX)?;
    assert_ne!(changed[1][1], original[1][1]);
    assert_eq!(changed[1][0], original[1][0]);
    assert_eq!(changed[1][2], original[1][2]);

    let (pages, ..) = mixed_point_pages(true)?;
    let error = next.upload_geometry_pages(pages, Some(&previous), &device, &errors,
        true, mesh + cloud).unwrap_err();
    let ray_inputs: u64 = original.iter().flat_map(|page| [&page[1], &page[2]])
        .map(wgpu::Buffer::size).sum();
    assert!(error.to_string().contains(&format!("{ray_inputs} bytes")));

    let (other_device, _) = wgpu::Device::noop(&Default::default());
    let (pages, ..) = mixed_point_pages(true)?;
    let replaced = next.upload_geometry_pages(pages, Some(&previous), &other_device, &errors,
        false, mesh + cloud)?;
    for (new, old) in replaced.iter().flatten().zip(original.iter().flatten()) {
        assert_ne!(new, old);
    }
    Ok(())
}

#[test]
fn worker_budget_refuses_static_mesh_pages_and_shared_point_objects() -> anyhow::Result<()> {
    // Each invocation needs its own process-wide worker allowance.
    const CHILD: &str = "VORK_GEOMETRY_INSTALL_BUDGET_TEST";
    if std::env::var_os(CHILD).is_none() {
        let cache = tempfile::tempdir()?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env(CHILD, "1").env("VORK_CACHE_DIR", cache.path()).status()?;
        anyhow::ensure!(status.success(), "budgeted scene install failed: {status}");
        return Ok(());
    }

    crate::set_gpu_memory_budget(std::num::NonZeroU32::new(1).unwrap());
    let renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL,
        crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false })))?;
    let dir = tempfile::tempdir()?;
    let count = 90_000usize;
    let positions: Vec<_> = (0..count).map(|i| [i as f32, (i % 2) as f32, 0.]).collect();
    std::fs::write(dir.path().join("positions.bin"), bytemuck::cast_slice(&positions))?;
    let indices: Vec<_> = (0..count as u32).collect();
    std::fs::write(dir.path().join("indices.bin"), bytemuck::cast_slice(&indices))?;
    std::fs::write(dir.path().join("widths.bin"), bytemuck::cast_slice(&vec![0.1f32; count]))?;
    for (geometry, stage) in [
        (serde_json::json!({"attributes":{"POSITION":"p"}, "indices":"i"}), "static geometry pages"),
        (serde_json::json!({"attributes":{"POSITION":"p"}, "widths":"w", "topology":"points"}), "object storage"),
    ] {
        let mut scene: vork_scene::Scene = serde_json::from_value(serde_json::json!({
            "version":2, "render":{"resolution":[64,64]}, "geometry":{"g":geometry}, "materials":{"m":{}},
            "buffers":{"p":{"file":"positions.bin","type":"vec3"}, "i":{"file":"indices.bin","type":"u32"},
                       "w":{"file":"widths.bin","type":"f32"}},
            "nodes":[{"type":"camera","translation":[0,0,5]},
                     {"type":"mesh","name":"geometry","geometry":"g","materials":["m"]}]
        }))?;
        scene.render.settings = vork_scene::Settings::for_test_profile("std/final", Default::default());
        let error = renderer.install(scene, dir.path()).err().expect("scene exceeded worker budget");
        assert!(error.is::<crate::gpu_memory::DeviceLimit>() && error.to_string().contains(stage), "{error:#}");
    }
    Ok(())
}
