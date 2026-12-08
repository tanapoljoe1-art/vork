use super::*;

fn fixture(name: &str, source: &[u8]) -> Result<gltf::Gltf> {
    open(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/import/usd/tests")
            .join(name),
        source,
        None,
        true,
        None,
    )
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_instancer_honors_prototypes_and_masks() -> Result<()> {
    let asset = fixture("instances.usda", include_bytes!("tests/instances.usda"))?;
    let scatter = asset
        .nodes()
        .find(|node| node.name() == Some("/Scatter"))
        .unwrap();
    let mut placements = scatter
        .children()
        .filter_map(|node| {
            let prototype = node.children().next()?;
            let transform = glam::Mat4::from_cols_array_2d(&node.transform().matrix())
                * glam::Mat4::from_cols_array_2d(&prototype.transform().matrix());
            Some((transform.w_axis.to_array(), prototype.mesh()?.index()))
        })
        .collect::<Vec<_>>();
    placements.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    assert_eq!(
        placements.iter().map(|p| p.0).collect::<Vec<_>>(),
        [[1., 3., 0., 1.], [2., 0., 0., 1.], [4., 0., 0., 1.]]
    );
    assert_eq!(placements[1].1, placements[2].1);
    assert_ne!(placements[0].1, placements[1].1);
    assert_eq!(asset.meshes().count(), 3);
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_native_occurrences_share_prototype_mesh_storage() -> Result<()> {
    let external = include_str!("tests/instances.usda");
    let internal = external.replace("@native_model.usda@</Model>", "</Model>")
        + include_str!("tests/native_model.usda")
            .split_once('\n')
            .unwrap()
            .1;
    for source in [external, internal.as_str()] {
        let asset = fixture("instances.usda", source.as_bytes())?;
        let mesh = |name| {
            asset
                .nodes()
                .find(|node| node.name() == Some(name))
                .unwrap()
                .mesh()
                .unwrap()
                .index()
        };
        assert_eq!(mesh("/One/Native"), mesh("/Two/Native"));
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_instancer_animates_placements_and_holds_masks() -> Result<()> {
    let asset = fixture(
        "scatter_motion.usda",
        include_bytes!("tests/scatter_motion.usda"),
    )?;
    assert_eq!(asset.meshes().count(), 1);
    let blob = asset.blob.as_deref().unwrap();
    let clip = asset
        .animations()
        .next()
        .context("missing point instancer clip")?;
    let mut seen = 0;
    for channel in clip.channels() {
        let node = channel.target().node();
        let name = node.name().unwrap();
        let reader = channel.reader(|_| Some(blob));
        assert_eq!(
            reader.read_inputs().unwrap().collect::<Vec<_>>(),
            [0.5, 1.5]
        );
        use gltf::animation::{Interpolation, util::ReadOutputs};
        match reader.read_outputs().unwrap() {
            ReadOutputs::Translations(values) => {
                let x = if name == "/Scatter/#12" { 1. } else { 2. };
                assert_eq!(values.collect::<Vec<_>>(), [[x, 0., 0.], [x + 2., 0., 0.]]);
                assert_eq!(channel.sampler().interpolation(), Interpolation::Linear);
            }
            ReadOutputs::Scales(values) => {
                let start = if name == "/Scatter/#12/#visibility" {
                    1.
                } else {
                    0.
                };
                assert_eq!(values.collect::<Vec<_>>(), [[start; 3], [1. - start; 3]]);
                assert_eq!(channel.sampler().interpolation(), Interpolation::Step);
            }
            _ => panic!("unexpected point instance channel"),
        }
        seen += 1;
    }
    assert_eq!(seen, 4);
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_motion_preserves_sampled_points_and_seconds() -> Result<()> {
    let asset = fixture("motion.usda", include_bytes!("tests/motion.usda"))?;
    let blob = asset.blob.as_deref().unwrap();
    let clip = asset.animations().next().context("missing USD animation")?;
    let mut translation = false;
    let mut weights = false;
    for channel in clip.channels() {
        let reader = channel.reader(|_| Some(blob));
        let times = reader.read_inputs().unwrap().collect::<Vec<_>>();
        use gltf::animation::util::ReadOutputs;
        match reader.read_outputs().unwrap() {
            ReadOutputs::Translations(values) => {
                translation = true;
                assert_eq!(channel.target().node().name(), Some("/Motion"));
                assert_eq!(times, [0.5, 1.5]);
                assert_eq!(values.collect::<Vec<_>>(), [[1., 0., 0.], [5., 0., 0.]]);
            }
            ReadOutputs::MorphTargetWeights(_) => {
                weights = true;
                assert_eq!(times, [0.5, 1.5]);
                let node = channel.target().node();
                assert_eq!(node.name(), Some("/Motion/Triangle"));
                let prim = node.mesh().unwrap().primitives().next().unwrap();
                assert_eq!(
                    prim.reader(|_| Some(blob)).read_positions().unwrap().nth(1),
                    Some([1., 0., 0.])
                );
                let deltas = prim
                    .reader(|_| Some(blob))
                    .read_morph_targets()
                    .filter_map(|(positions, _, _)| positions.and_then(|mut p| p.nth(1)))
                    .collect::<Vec<_>>();
                assert!(deltas.contains(&[1., 0., 0.]));
            }
            _ => {}
        }
    }
    assert!(translation && weights);
    let changing = asset
        .nodes()
        .find(|node| node.name() == Some("/Changing"))
        .unwrap();
    let primitive = changing.mesh().unwrap().primitives().next().unwrap();
    assert_eq!(primitive.morph_targets().len(), 0);
    assert_eq!(
        primitive
            .reader(|_| Some(blob))
            .read_positions()
            .unwrap()
            .count(),
        3
    );
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_full_binding_wins_with_all_purpose_fallback() -> Result<()> {
    let asset = fixture("purpose.usda", include_bytes!("tests/purpose.usda"))?;
    let materials = |path| {
        asset
            .nodes()
            .find(|node| node.name() == Some(path))
            .unwrap()
            .mesh()
            .unwrap()
            .primitives()
            .map(|prim| prim.material().name().unwrap().to_owned())
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(
        materials("/Model/Part"),
        ["/Face".to_owned(), "/Render".to_owned()].into()
    );
    assert_eq!(materials("/AllPurpose"), ["/StandIn".to_owned()].into());
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_collapsed_parent_keeps_siblings_and_reset_children() -> Result<()> {
    let asset = fixture("collapsed.usda", include_bytes!("tests/collapsed.usda"))?;
    let scene = asset.default_scene().unwrap();
    let root = |name| {
        scene
            .nodes()
            .find(|node| node.name() == Some(name))
            .unwrap()
    };
    assert!(root("/Sibling").mesh().is_some());
    assert_eq!(
        root("/Collapsed").children().next().unwrap().name(),
        Some("/Collapsed/Child")
    );
    let reset = root("/Collapsed/Reset");
    assert_eq!(reset.transform().matrix()[3], [3., 0., 0., 1.]);
    assert!(reset.mesh().is_some());
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_independent_surface_textures_keep_their_channels() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let pixels = [
        ("color.png", [180, 140, 90, 0]),
        ("mask.png", [204, 0, 0, 13]),
        ("rough.png", [0, 85, 0, 255]),
        ("metal.png", [102, 0, 0, 0]),
    ];
    for (name, rgba) in pixels {
        image::save_buffer(
            directory.path().join(name),
            &rgba,
            1,
            1,
            image::ColorType::Rgba8,
        )?;
    }
    let asset = open(
        &directory.path().join("surface.usda"),
        include_bytes!("tests/surface.usda"),
        None,
        true,
        None,
    )?;
    let surface = asset
        .materials()
        .find(|material| material.name() == Some("/Surface"))
        .unwrap();
    assert_eq!(surface.alpha_mode(), gltf::material::AlphaMode::Mask);
    assert_eq!(surface.alpha_cutoff(), Some(0.4));
    let pbr = surface.pbr_metallic_roughness();
    assert!(pbr.metallic_roughness_texture().is_none());
    assert_eq!(pbr.metallic_factor(), 0.6);
    let check = |input: shading::TextureInput, file: &str, value: u8| -> Result<()> {
        let texture = asset.textures().nth(input.texture).unwrap();
        let gltf::image::Source::Uri { uri, .. } = texture.source().source() else {
            panic!("missing source URI");
        };
        assert!(uri.ends_with(file), "{uri}");
        let path = uri.strip_prefix("file:").unwrap();
        let sample = image::open(path)?.into_rgba8().get_pixel(0, 0)[usize::from(input.channel)];
        assert_eq!(sample, value, "{file}");
        Ok(())
    };
    let inputs = texture_inputs(&surface)?;
    check(inputs.geometry_opacity.unwrap(), "mask.png", 204)?;
    check(inputs.specular_roughness.unwrap(), "rough.png", 85)?;
    assert!(inputs.base_metalness.is_none());
    let metal = asset
        .materials()
        .find(|material| material.name() == Some("/MetalMap"))
        .unwrap();
    check(
        texture_inputs(&metal)?.base_metalness.unwrap(),
        "metal.png",
        102,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit265_holds_inherited_visibility_across_reset_stacks() -> Result<()> {
    use gltf::animation::{Interpolation, util::ReadOutputs};
    let asset = fixture("visibility.usda", include_bytes!("tests/visibility.usda"))?;
    let clip = asset
        .animations()
        .next()
        .context("missing visibility clip")?;
    let blob = asset.blob.as_deref().unwrap();
    for path in ["/Parent/Reset", "/Parent/Scatter/#0/Triangle"] {
        let mesh = asset
            .nodes()
            .find(|n| n.name() == Some(path))
            .context(path)?;
        assert!(mesh.mesh().is_some(), "{path} has no geometry");
        let mut ancestors = vec![mesh.index()];
        while let Some(parent) = asset.nodes().find(|n| {
            n.children()
                .any(|c| c.index() == *ancestors.last().unwrap())
        }) {
            ancestors.push(parent.index());
        }
        let gate = clip
            .channels()
            .find(|c| ancestors.contains(&c.target().node().index()))
            .context("mesh has no inherited visibility track")?;
        assert_eq!(gate.sampler().interpolation(), Interpolation::Step);
        let reader = gate.reader(|_| Some(blob));
        let times = reader.read_inputs().unwrap().collect::<Vec<_>>();
        let ReadOutputs::Scales(scales) = reader.read_outputs().unwrap() else {
            panic!("expected a held visibility scale");
        };
        let scales = scales.collect::<Vec<_>>();
        for (time, expected) in [(0.999, false), (1., true), (1.999, true), (2., false)] {
            let i = times.partition_point(|t| *t <= time).saturating_sub(1);
            assert_eq!(scales[i], [f32::from(expected); 3], "{path} at {time}");
        }
        if path.ends_with("/Reset") {
            assert!(
                !ancestors
                    .iter()
                    .any(|&id| asset.nodes().nth(id).unwrap().name() == Some("/Parent"))
            );
            assert_eq!(mesh.transform().matrix()[3], [3., 0., 0., 1.]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit275_prunes_disjoint_visibility_across_reset_stacks() -> Result<()> {
    let asset = fixture(
        "disjoint_visibility.usda",
        include_bytes!("tests/disjoint_visibility.usda"),
    )?;
    let mut drawn = asset
        .nodes()
        .filter(|node| node.mesh().is_some())
        .map(|node| node.name().unwrap().to_owned())
        .collect::<Vec<_>>();
    drawn.sort();
    assert_eq!(
        drawn,
        [
            "/Outer/#0/Parent/Overlap/Triangle",
            "/Parent/Overlap/Triangle"
        ],
    );
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit275_warns_when_an_empty_instancer_gains_members() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = fixture(
        "empty_instancer.usda",
        include_bytes!("tests/empty_instancer.usda"),
    )?;
    assert_eq!(asset.meshes().count(), 0);
    let notices = warnings.snapshot();
    assert!(
        notices.iter().any(|warning| {
            warning.code == "usd_import"
                && warning.requested["path"] == "/Scatter"
                && warning.requested["field"] == "positions"
                && warning.dropped.contains("point membership changes")
        }),
        "{notices:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit265_bounds_nested_point_instancers() -> Result<()> {
    let error = fixture("nested.usda", include_bytes!("tests/nested.usda"))
        .err()
        .context("expanded 65,536 leaf meshes without reporting an instancer limit")?;
    let message = format!("{error:#}");
    assert!(
        message.contains("point instancer")
            && message.contains("/Scatter")
            && message.contains("limit"),
        "{message}"
    );
    // Below the limit, repeated animated placements share their clip accessors.
    let small = include_str!("tests/nested.usda")
        .replace("</Scatter/L03>", "</Scatter/Triangle>")
        .replace(
            "point3f[] positions = [(0, 0, 0), (2, 0, 0)]",
            "point3f[] positions.timeSamples = {0: [(0, 0, 0), (2, 0, 0)], 24: [(1, 0, 0), (3, 0, 0)]}",
        );
    let asset = fixture("nested.usda", small.as_bytes())?;
    assert_eq!(asset.meshes().count(), 1);
    assert_eq!(asset.nodes().filter(|n| n.mesh().is_some()).count(), 8);
    let clip = asset
        .animations()
        .next()
        .context("missing nested placement animation")?;
    let copies = clip
        .channels()
        .filter(|c| {
            c.target()
                .node()
                .name()
                .is_some_and(|name| name.ends_with("/L02/#0"))
        })
        .map(|c| c.sampler().output().index())
        .collect::<Vec<_>>();
    assert_eq!(copies.len(), 4);
    assert!(copies.iter().all(|&accessor| accessor == copies[0]));
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit351_admits_instancer_targets_beneath_an_over_before_expanding() -> Result<()> {
    // The nested assembly sits beneath an over, outside the default traversal,
    // and is reached only as a point-instancer prototype.
    let targeted = |levels| {
        nested_instances(levels).replace(
            "def Xform \"World\"",
            "over \"Protos\" {\ndef Xform \"World\"",
        ) + "}\ndef PointInstancer \"Scatter\" {\n rel prototypes = [</Protos/World>]\n int[] protoIndices = [0, 0]\n point3f[] positions = [(0, 0, 0), (4, 0, 0)]\n}\n"
    };
    let file =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/import/usd/tests/instancer_targets.usda");
    let source = targeted(25);
    let opened = open(&file, source.as_bytes(), None, false, None)
        .err()
        .context("kept instancer prototype proxies without admitting them")?;
    let found = dependencies(&file, source.as_bytes(), |_| unreachable!())
        .err()
        .context("dependency discovery kept instancer prototype proxies")?;
    for error in [opened, found] {
        let message = format!("{error:#}");
        // The count comes from the instance graph, before any proxy is kept.
        assert!(
            message.contains("instancer_targets.usda")
                && message.contains("too large to import")
                && message.contains("instance /Protos/World alone expands to 67108863 prims"),
            "{message}"
        );
    }
    // Within the budget, the prototype beneath the over imports.
    let asset = open(&file, targeted(3).as_bytes(), None, false, None)?;
    assert!(asset.nodes().any(|n| n.mesh().is_some()));
    Ok(())
}

/// Each level holds two instanceable references to the level below; one triangle at the leaf.
fn nested_instances(levels: usize) -> String {
    let mut text = String::from(
        "#usda 1.0\nclass Mesh \"L0\" {\n int[] faceVertexCounts = [3]\n int[] faceVertexIndices = [0, 1, 2]\n point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n}\n",
    );
    for level in 1..=levels {
        text += &format!("class Xform \"L{level}\" {{\n");
        for name in ["A", "B"] {
            text += &format!(
                " def \"{name}\" (instanceable = true\n prepend references = </L{}>) {{}}\n",
                level - 1
            );
        }
        text += "}\n";
    }
    text + &format!(
        "def Xform \"World\" (instanceable = true\n prepend references = </L{levels}>) {{}}\n"
    )
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit090i_refuses_nested_instances_before_expanding() -> Result<()> {
    // 25 levels compose 2^26 - 1 prims from 26 small definitions.
    let source = nested_instances(25);
    let file =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/import/usd/tests/nested_instances.usda");
    let opened = open(&file, source.as_bytes(), None, false, None)
        .err()
        .context("expanded 33 million instance proxies without a composition limit")?;
    let found = dependencies(&file, source.as_bytes(), |_| unreachable!())
        .err()
        .context("dependency discovery expanded the nested instances")?;
    // The count of 67108863 comes from the instance graph: the reader counts
    // before it keeps anything, so no proxy was expanded (no clock involved).
    for error in [opened, found] {
        let message = format!("{error:#}");
        assert!(
            message.contains("nested_instances.usda")
                && message.contains("too large to import")
                && message.contains("instance /World alone expands to 67108863 prims")
                && message.contains("reduce instance nesting"),
            "{message}"
        );
    }
    // Within the budget, every occurrence imports.
    let asset = open(&file, nested_instances(3).as_bytes(), None, false, None)?;
    assert_eq!(asset.nodes().filter(|n| n.mesh().is_some()).count(), 8);
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit090i_resolves_a_long_prototype_list_once() -> Result<()> {
    // 30,000 prototype targets and one placement: the relationship used to be
    // resolved again for every ordinal (10,000 targets took 57 s in the reader).
    let count = 30_000;
    let mut source = String::from("#usda 1.0\n( metersPerUnit = 1 )\ndef PointInstancer \"Scatter\" {\n rel prototypes = [");
    source += &(0..count).map(|i| format!("</Scatter/Protos/P{i}>")).collect::<Vec<_>>().join(", ");
    source += "]\n int[] protoIndices = [0]\n point3f[] positions = [(2, 0, 0)]\n def Scope \"Protos\" {\n";
    source += "  def Mesh \"P0\" {\n   uniform token subdivisionScheme = \"none\"\n   int[] faceVertexCounts = [3]\n   int[] faceVertexIndices = [0, 1, 2]\n   point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n  }\n";
    for i in 1..count {
        source += &format!("  def Xform \"P{i}\" {{}}\n");
    }
    source += " }\n}\n";
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/import/usd/tests/prototypes.usda");
    let started = std::time::Instant::now();
    let asset = open(&file, source.as_bytes(), None, false, None)?;
    let elapsed = started.elapsed();
    assert!(elapsed < std::time::Duration::from_secs(60), "{elapsed:?}");
    let placed = asset
        .nodes()
        .filter(|node| node.children().any(|child| child.mesh().is_some()))
        .map(|node| node.transform().decomposed().0)
        .collect::<Vec<_>>();
    assert!(placed.contains(&[2., 0., 0.]), "{placed:?}");
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit265_preserves_rotation_winding() -> Result<()> {
    use gltf::animation::util::ReadOutputs;
    let asset = fixture("spin.usda", include_bytes!("tests/spin.usda"))?;
    let source =
        Stage::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src/import/usd/tests/spin.usda"))?;
    let blob = asset.blob.as_deref().unwrap();
    let clip = asset
        .animations()
        .next()
        .context("multi-turn spin has no clip")?;
    let rotation = clip
        .channels()
        .find(|c| c.target().property() == gltf::animation::Property::Rotation)
        .context("multi-turn spin has no rotation track")?;
    let reader = rotation.reader(|_| Some(blob));
    let times = reader.read_inputs().unwrap().collect::<Vec<_>>();
    let ReadOutputs::Rotations(values) = reader.read_outputs().unwrap() else {
        panic!("expected rotations");
    };
    let values = values
        .into_f32()
        .map(glam::Quat::from_array)
        .collect::<Vec<_>>();
    for time in [0.0625, 0.125, 0.1875, 0.375, 0.625, 0.875] {
        let right = times
            .partition_point(|t| *t <= time)
            .clamp(1, times.len() - 1);
        let left = right - 1;
        let f = (time - times[left]) / (times[right] - times[left]);
        let predicted = values[left].slerp(values[right], f) * glam::Vec3::X;
        source.set_time(f64::from(time) * 24.);
        let expected = source.local(0)?.0.transform_vector3(glam::DVec3::X);
        assert!(
            predicted.as_dvec3().abs_diff_eq(expected, 1e-4),
            "{time}: {predicted} vs {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_unusable_polygons_drop_with_one_warning_per_prim() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = fixture("degenerate.usda", include_bytes!("tests/degenerate.usda"))?;
    // The quad (two triangles) and the doubled-corner quad (its triangle) remain.
    let corners = asset
        .meshes()
        .flat_map(|mesh| mesh.primitives())
        .map(|primitive| primitive.indices().unwrap().count())
        .sum::<usize>();
    assert_eq!(corners, 9);
    let notices = warnings
        .snapshot()
        .into_iter()
        .filter(|warning| warning.code == "usd_import")
        .collect::<Vec<_>>();
    assert_eq!(notices.len(), 1, "{notices:?}");
    assert_eq!(notices[0].requested["path"], "/Root/Faces");
    assert_eq!(notices[0].requested["field"], "faceVertexIndices");
    assert!(
        notices[0]
            .dropped
            .starts_with("Dropped 5 of 7 polygons: 4 degenerate")
            && notices[0].dropped.contains("1 twisted"),
        "{}",
        notices[0].dropped
    );
    Ok(())
}

/// Audit 322: a face with no corners is dropped with a warning, not a panic;
/// the good triangle beside it is drawn, static or animated.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit322_drops_a_zero_corner_face() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = fixture("zero_corner.usda", include_bytes!("tests/zero_corner.usda"))?;
    let blob = asset.blob.as_deref().unwrap();
    for name in ["/Static", "/Animated"] {
        let node = asset
            .nodes()
            .find(|node| node.name() == Some(name))
            .with_context(|| format!("{name} was dropped"))?;
        let primitive = node.mesh().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|_| Some(blob));
        assert_eq!(reader.read_positions().unwrap().count(), 3, "{name}");
    }
    let notices = warnings
        .snapshot()
        .into_iter()
        .filter(|warning| warning.requested["field"] == "faceVertexIndices")
        .collect::<Vec<_>>();
    assert_eq!(notices.len(), 2, "{notices:?}");
    for (notice, path) in notices.iter().zip(["/Static", "/Animated"]) {
        assert_eq!(notice.requested["path"], path);
        assert!(notice.dropped.starts_with("Dropped 1 of 2 polygons: 1 degenerate"), "{notice:?}");
    }
    Ok(())
}

/// Audit 322: a triangle collinear at both keys but with area between them
/// keeps its face, and its morph target reproduces the halfway pose.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit322_keeps_a_triangle_with_area_between_keys() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = fixture("spanning.usda", include_bytes!("tests/spanning.usda"))?;
    let blob = asset.blob.as_deref().unwrap();
    let node = asset
        .nodes()
        .find(|node| node.name() == Some("/Spanning"))
        .context("the spanning triangle was dropped")?;
    let primitive = node.mesh().unwrap().primitives().next().unwrap();
    let reader = primitive.reader(|_| Some(blob));
    let start = reader.read_positions().unwrap().collect::<Vec<_>>();
    let deltas = reader
        .read_morph_targets()
        .filter_map(|(positions, _, _)| positions.map(|p| p.collect::<Vec<_>>()))
        .collect::<Vec<_>>();
    assert_eq!((start.len(), deltas.len()), (3, 1), "{deltas:?}");
    let corner = |weight: f32, i: usize| {
        glam::Vec3::from(start[i]) + weight * glam::Vec3::from(deltas[0][i])
    };
    let area = |weight: f32| (corner(weight, 1) - corner(weight, 0)).cross(corner(weight, 2) - corner(weight, 0)).length();
    assert!(area(0.) < 1e-6 && area(1.) < 1e-6, "{start:?} {deltas:?}");
    // At halfway B = (0.5, 1) and C = (1, 0.5): twice the area is 0.75.
    assert!((area(0.5) - 0.75).abs() < 1e-5, "{}", area(0.5));
    let notices = warnings.snapshot();
    assert!(
        notices.iter().all(|warning| warning.requested["field"] != "faceVertexIndices"),
        "{notices:?}"
    );
    Ok(())
}

/// A point-animated mesh of `triangles` copies of one moving triangle and
/// `repeated` faces of one repeated point, with 100 delta targets.
fn budget_asset(triangles: usize, repeated: usize) -> String {
    let counts = vec!["3"; triangles + repeated].join(", ");
    let indices = std::iter::repeat_n("0, 1, 2", triangles)
        .chain(std::iter::repeat_n("0, 0, 0", repeated))
        .collect::<Vec<_>>()
        .join(", ");
    let samples = (0..=100)
        .map(|key| format!("{key}: [(0, 0, 0), (1, {}, 0), (0, 1, 0)],", key as f32 / 100.))
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "#usda 1.0\n(\n    metersPerUnit = 1\n    startTimeCode = 0\n    endTimeCode = 100\n    timeCodesPerSecond = 24\n)\n\
         def Mesh \"Budget\"\n{{\n    uniform token subdivisionScheme = \"none\"\n\
         int[] faceVertexCounts = [{counts}]\n    int[] faceVertexIndices = [{indices}]\n\
         point3f[] points.timeSamples = {{\n{samples}\n}}\n}}\n"
    )
}

/// Audit 322: the point-clip budget charges the corners the mesh keeps, so a
/// clip whose emitted geometry fits plays, and one whose does not is frozen.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit322_budget_charges_the_corners_kept() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let targets = |triangles: usize, repeated: usize| -> Result<(usize, bool)> {
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let path = directory.path().join(format!("budget-{triangles}-{repeated}.usda"));
        let asset = open(&path, budget_asset(triangles, repeated).as_bytes(), None, true, None)?;
        let primitive = asset.meshes().next().context("no mesh")?.primitives().next().unwrap();
        let frozen = warnings
            .snapshot()
            .iter()
            .any(|warning| warning.requested["field"] == "points" && warning.dropped.contains("budget"));
        Ok((primitive.morph_targets().count(), frozen))
    };
    // One moving triangle among 13,000 repeated-point faces. Charging every face
    // three corners (39,003) would exceed the budget; the 3 kept fit it.
    assert_eq!(targets(1, 13_000)?, (100, false));
    // 13,000 kept triangles (39,000 corners) exceed it.
    assert_eq!(targets(13_000, 0)?, (0, true));
    Ok(())
}

/// Audit 366-4: a point-animated mesh of one moving triangle and one face of
/// 30,000 corners that names three points on a line at every key imports its
/// clip, drops the face, and holds the face's corners about once while judging
/// it. Posing the face at every key and midpoint before judging it took
/// 30,000 x 201 x 12 bytes (72 MB).
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit366_judges_a_many_corner_animated_face_one_pose_at_a_time() -> Result<()> {
    let corners = 30_000;
    let indices = std::iter::once("0, 1, 2".to_owned())
        .chain(std::iter::repeat_n("3".to_owned(), corners - 2))
        .chain(["4, 5".to_owned()])
        .collect::<Vec<_>>()
        .join(", ");
    let samples = (0..=100)
        .map(|key| {
            let t = key as f32 / 100.;
            format!("{key}: [(0, 0, 0), (1, {t}, 0), (0, 1, 0), (0, 0, 2), (1, 0, 2), ({}, 0, 2)],", 2. + t)
        })
        .collect::<Vec<_>>()
        .join("\n");
    let usda = format!(
        "#usda 1.0\n(\n    metersPerUnit = 1\n    startTimeCode = 0\n    endTimeCode = 100\n    timeCodesPerSecond = 24\n)\n\
         def Mesh \"Budget\"\n{{\n    uniform token subdivisionScheme = \"none\"\n\
         int[] faceVertexCounts = [3, {corners}]\n    int[] faceVertexIndices = [{indices}]\n\
         point3f[] points.timeSamples = {{\n{samples}\n}}\n}}\n"
    );
    let directory = tempfile::tempdir()?;
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let path = directory.path().join("many-corners.usda");
    let (asset, peak) = crate::test_heap::peak(|| open(&path, usda.as_bytes(), None, true, None));
    let asset = asset?;
    let primitive = asset.meshes().next().context("no mesh")?.primitives().next().unwrap();
    assert_eq!(primitive.morph_targets().count(), 100);
    let notices = warnings.snapshot();
    let dropped = notices
        .iter()
        .filter(|warning| warning.requested["field"] == "faceVertexIndices")
        .collect::<Vec<_>>();
    assert!(
        dropped.len() == 1 && dropped[0].dropped.contains("Dropped 1 of 2 polygons"),
        "{notices:?}"
    );
    assert!(
        notices.iter().all(|warning| !warning.dropped.contains("budget")),
        "{notices:?}"
    );
    assert!(peak < 24 << 20, "{peak} bytes held importing the mesh");
    Ok(())
}

/// Audit 298: a point-animated triangle that starts collinear keeps its face
/// and its motion.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit298_keeps_a_triangle_that_opens_after_the_stage_start() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = fixture("opening.usda", include_bytes!("tests/opening.usda"))?;
    let blob = asset.blob.as_deref().unwrap();
    let node = asset
        .nodes()
        .find(|node| node.name() == Some("/Opening"))
        .context("the opening triangle was dropped")?;
    let primitive = node.mesh().unwrap().primitives().next().unwrap();
    let reader = primitive.reader(|_| Some(blob));
    assert_eq!(reader.read_positions().unwrap().count(), 3);
    let deltas = reader
        .read_morph_targets()
        .filter_map(|(positions, _, _)| positions.map(|p| p.collect::<Vec<_>>()))
        .collect::<Vec<_>>();
    assert_eq!(deltas.len(), 1);
    assert!(deltas[0].contains(&[0., 1., 0.]), "{deltas:?}");
    let notices = warnings.snapshot();
    assert!(
        notices
            .iter()
            .all(|warning| warning.requested["field"] != "faceVertexIndices"),
        "{notices:?}"
    );
    Ok(())
}

/// Audit 298: the colour space authored on a diffuse texture reaches the
/// material, so an OpenEXR declared sRGB is decoded as sRGB.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit298_diffuse_texture_keeps_its_authored_colour_space() -> Result<()> {
    let directory = tempfile::tempdir()?;
    image::Rgb32FImage::from_raw(1, 1, vec![0.5; 3])
        .unwrap()
        .save(directory.path().join("color.exr"))?;
    let asset = open(
        &directory.path().join("asset.usda"),
        include_bytes!("tests/diffuse_colorspace.usda"),
        None,
        true,
        None,
    )?;
    let space = |name: &str| -> Result<Option<shading::SourceColorSpace>> {
        let material = asset
            .materials()
            .find(|material| material.name() == Some(name))
            .context("missing material")?;
        assert!(
            material
                .pbr_metallic_roughness()
                .base_color_texture()
                .is_some()
        );
        Ok(texture_inputs(&material)?.base_color.map(|input| input.color_space))
    };
    assert_eq!(space("/Declared")?, Some(shading::SourceColorSpace::Srgb));
    assert_eq!(space("/Undeclared")?, Some(shading::SourceColorSpace::Auto));
    Ok(())
}

/// The two images `texture_inputs.usda` reads: white, and a red left half
/// beside a blue right half.
pub(crate) fn texture_inputs_images(directory: &Path) -> Result<()> {
    image::RgbImage::from_pixel(16, 4, image::Rgb([255; 3])).save(directory.join("white.png"))?;
    image::RgbImage::from_fn(16, 4, |x, _| image::Rgb(if x < 8 { [255, 0, 0] } else { [0, 0, 255] }))
        .save(directory.join("halves.png"))?;
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn missing_package_images_warn_for_each_authoring_layer() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let path = Path::new("material.usdz");
    let bytes = include_bytes!("../../../../vork-usd/tests/material.usdz");
    let deps = dependencies(path, bytes, |_| anyhow::bail!("unexpected external layer"))?;
    assert!(deps.optional_images.is_empty());
    let asset = open(path, bytes, None, true, None)?;
    assert_eq!(asset.images().count(), 0);
    let notices = warnings.snapshot();
    for (prim, image) in [("/Root/Image", "root.png"), ("/Child/Image", "child.png")] {
        assert!(notices.iter().any(|notice| notice.requested["path"] == prim
            && notice.requested["field"] == "inputs:file" && notice.dropped.contains(image)), "{notices:?}");
    }
    Ok(())
}

/// Audit 090b-8, 9 and 10: the diffuse texture keeps its scale and bias, an
/// emissive texture is read, and each texture node keeps its wrap modes.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit090b_texture_inputs_keep_transform_emission_and_wrapping() -> Result<()> {
    use gltf::texture::WrappingMode::{ClampToEdge, MirroredRepeat, Repeat};
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let directory = tempfile::tempdir()?;
    texture_inputs_images(directory.path())?;
    let asset = open(
        &directory.path().join("asset.usda"),
        include_bytes!("tests/texture_inputs.usda"),
        None,
        true,
        None,
    )?;
    let material = |name: &str| {
        asset
            .materials()
            .find(|material| material.name() == Some(name))
            .with_context(|| format!("missing material {name}"))
    };
    let scaled = texture_inputs(&material("/Scaled")?)?.base_color.context("diffuse texture")?;
    assert_eq!((scaled.scale, scaled.bias), ([1., 0., 0., 1.], [0., 0., 0.25, 0.]));
    assert_eq!(scaled.color_space, shading::SourceColorSpace::Raw);

    let glowing = material("/Glowing")?;
    let emission = texture_inputs(&glowing)?.emission_color.context("emissive texture")?;
    assert_eq!(glowing.emissive_texture().map(|info| info.texture().index()), Some(emission.texture));
    assert_eq!(glowing.emissive_factor(), [1.; 3]);
    assert_eq!(glowing.pbr_metallic_roughness().base_color_factor()[..3], [0.; 3]);
    // The same file with the same wrapping is one texture.
    assert_eq!(emission.texture, scaled.texture);

    let wrap = |name: &str| -> Result<(usize, usize, [u32; 2])> {
        let input = texture_inputs(&material(name)?)?.base_color.context("diffuse texture")?;
        let texture = asset.textures().nth(input.texture).context("missing texture")?;
        let sampler = texture.sampler();
        Ok((input.texture, texture.source().index(), [sampler.wrap_s() as u32, sampler.wrap_t() as u32]))
    };
    let clamped = wrap("/Clamped")?;
    let mirrored = wrap("/Mirrored")?;
    assert_eq!(wrap("/Scaled")?.2, [Repeat as u32; 2]);
    assert_eq!(clamped.2, [ClampToEdge as u32; 2]);
    // `black` has no sampler form: it clamps, with a warning.
    assert_eq!(mirrored.2, [MirroredRepeat as u32, ClampToEdge as u32]);
    // One image, two textures for two wrappings.
    assert_eq!(clamped.1, mirrored.1);
    assert_ne!(clamped.0, mirrored.0);
    let notices = warnings.snapshot();
    let black = notices
        .iter()
        .filter(|warning| warning.requested["field"] == "inputs:wrapT")
        .collect::<Vec<_>>();
    assert_eq!(black.len(), 1, "{notices:?}");
    assert!(black[0].dropped.contains("\"black\""), "{}", black[0].dropped);
    Ok(())
}

/// Audit 090i-9: an authored Preview Surface IOR reaches the material; one the
/// installer cannot draw keeps 1.5 with a warning naming the shader.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit090i_preview_surface_ior_is_forwarded() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let material = |name: &str, ior: &str| {
        format!(
            "def Material \"{name}\" {{\n token outputs:surface.connect = </{name}/Preview.outputs:surface>\n def Shader \"Preview\" {{\n  uniform token info:id = \"UsdPreviewSurface\"\n  color3f inputs:diffuseColor = (0, 0, 0)\n{ior}  token outputs:surface\n }}\n}}\n"
        )
    };
    let mesh = |name: &str, binding: &str, x: f32| {
        format!(
            "def Mesh \"{name}\" ( prepend apiSchemas = [\"MaterialBindingAPI\"] ) {{\n rel material:binding = </{binding}>\n uniform token subdivisionScheme = \"none\"\n int[] faceVertexCounts = [3]\n int[] faceVertexIndices = [0, 1, 2]\n point3f[] points = [({x}, 0, 0), ({}, 0, 0), ({x}, 1, 0)]\n}}\n",
            x + 1.
        )
    };
    let source = String::from("#usda 1.0\n")
        + &mesh("Diamond", "Dense", 0.)
        + &mesh("Plain", "Default", 2.)
        + &mesh("Bubble", "Thin", 4.)
        + &material("Dense", "  float inputs:ior = 2.4\n")
        + &material("Default", "")
        + &material("Thin", "  float inputs:ior = 0.5\n");
    let asset = fixture("ior.usda", source.as_bytes())?;
    let ior = |name: &str| {
        asset
            .materials()
            .find(|material| material.name() == Some(name))
            .unwrap()
            .ior()
    };
    assert!(ior("/Dense").is_some_and(|ior| (ior - 2.4).abs() < 1e-6), "{:?}", ior("/Dense"));
    assert_eq!(ior("/Default"), None);
    assert_eq!(ior("/Thin"), None);
    let notices = warnings
        .snapshot()
        .into_iter()
        .filter(|warning| warning.code == "usd_import")
        .collect::<Vec<_>>();
    assert_eq!(notices.len(), 1, "{notices:?}");
    assert_eq!(notices[0].requested["path"], "/Thin/Preview");
    assert_eq!(notices[0].requested["field"], "inputs:ior");
    Ok(())
}

/// Audit 090i-8: authored `primvars:normals`, indexed or not, are drawn, and
/// take precedence over the built-in `normals` attribute.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_audit090i_primvar_normals_are_read_first() -> Result<()> {
    let source = r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Mesh "Vertex" {
    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    normal3f[] primvars:normals = [(1, 0, 0), (0, 1, 0), (0, 0, 1)] ( interpolation = "vertex" )
}
def Mesh "Both" {
    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(2, 0, 0), (3, 0, 0), (2, 1, 0)]
    normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1)] ( interpolation = "vertex" )
    normal3f[] primvars:normals = [(0, 1, 0), (1, 0, 0)] ( interpolation = "faceVarying" )
    int[] primvars:normals:indices = [1, 0, 1]
}
"#;
    let asset = fixture("normals.usda", source.as_bytes())?;
    let blob = asset.blob.as_deref().unwrap();
    // (position, normal) per corner, in position order: triangulation may rotate corners.
    let corners = |name: &str| -> Vec<([f32; 3], [f32; 3])> {
        let mesh = asset
            .nodes()
            .find(|node| node.name() == Some(name))
            .and_then(|node| node.mesh())
            .unwrap();
        let primitive = mesh.primitives().next().unwrap();
        let reader = primitive.reader(|_| Some(blob));
        let mut corners = reader
            .read_positions()
            .unwrap()
            .zip(reader.read_normals().expect("NORMAL"))
            .collect::<Vec<_>>();
        corners.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        corners
    };
    assert_eq!(
        corners("/Vertex"),
        [([0., 0., 0.], [1., 0., 0.]), ([0., 1., 0.], [0., 0., 1.]), ([1., 0., 0.], [0., 1., 0.])]
    );
    assert_eq!(
        corners("/Both"),
        [([2., 0., 0.], [1., 0., 0.]), ([2., 1., 0.], [1., 0., 0.]), ([3., 0., 0.], [0., 1., 0.])]
    );
    Ok(())
}

const SUBDIVISION_CUBE: &str = "
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
    point3f[] points = [(-1,-1,-1), (1,-1,-1), (1,1,-1), (-1,1,-1),
                        (-1,-1,1), (1,-1,1), (1,1,1), (-1,1,1)]
";

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_polygon_indices_reuse_vertices_and_keep_uv_seams() -> Result<()> {
    let geometry = "int[] faceVertexCounts = [4, 4]
        int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4]
        point3f[] points = [(0,0,0), (1,0,0), (2,0,0), (0,1,0), (1,1,0), (2,1,0)]";
    let normals = r#"normal3f[] normals = [(0,0,1)] (interpolation = "constant")"#;
    let seam = r#"texCoord2f[] primvars:st = [(0,0), (0.5,0), (1,0), (0,1), (0.5,1), (1,1), (0.75,0)] (
        interpolation = "faceVarying"
    )
        int[] primvars:st:indices = [0, 1, 4, 3, 6, 2, 5, 4]"#;
    for (settings, expected_vertices) in [(normals.to_owned(), 6), (format!("{normals}\n{seam}"), 7)] {
        let asset = subdivision_fixture(geometry, Some("none"), &settings)?;
        let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|_| asset.blob.as_deref());
        let positions = reader.read_positions().unwrap().collect::<Vec<_>>();
        let indices = reader.read_indices().context("indexed USD triangles")?.into_u32().collect::<Vec<_>>();
        assert_eq!(positions.len(), expected_vertices);
        assert_eq!(indices.len(), 12);
        if expected_vertices == 7 {
            let uvs = reader.read_tex_coords(0).context("indexed USD texture coordinates")?;
            let mut seam = positions.iter().zip(uvs.into_f32())
                .filter_map(|(point, uv)| (*point == [1., 0., 0.]).then_some(uv[0]))
                .collect::<Vec<_>>();
            seam.sort_by(f32::total_cmp);
            assert_eq!(seam, [0.5, 0.75]);
        }
    }
    Ok(())
}

fn subdivided(
    geometry: &str,
    scheme: Option<&str>,
    levels: Option<u32>,
    settings: &str,
) -> Result<(Vec<[f32; 3]>, Vec<String>)> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let settings = levels.map_or_else(|| settings.to_owned(), |levels| {
        format!("custom uniform int vork:subdivisionLevel = {levels}\n{settings}")
    });
    let asset = subdivision_fixture(geometry, scheme, &settings)?;
    let prim = asset.meshes().next().unwrap().primitives().next().unwrap();
    let reader = prim.reader(|_| asset.blob.as_deref());
    let vertices = reader.read_positions().unwrap().collect::<Vec<_>>();
    let positions = reader.read_indices().unwrap().into_u32().map(|i| vertices[i as usize]).collect();
    let messages = warnings.snapshot().into_iter()
        .filter(|notice| notice.code == "usd_subdivision")
        .map(|notice| {
            assert_eq!(notice.requested["path"], "/Cage");
            notice.dropped
        })
        .collect();
    Ok((positions, messages))
}

fn subdivision_fixture(geometry: &str, scheme: Option<&str>, settings: &str) -> Result<gltf::Gltf> {
    let scheme = scheme.map_or(String::new(), |name| {
        format!("uniform token subdivisionScheme = \"{name}\"")
    });
    let source = format!("#usda 1.0\n( metersPerUnit = 1 )\ndef Mesh \"Cage\" {{\n{scheme}\n{geometry}\n{settings}\n}}");
    fixture("subdivision.usda", source.as_bytes())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_none_keeps_the_polygon_mesh() -> Result<()> {
    let (cage, messages) = subdivided(SUBDIVISION_CUBE, Some("none"), Some(2), "")?;
    assert_eq!(cage.len(), 36);
    assert!(cage.iter().flatten().all(|v| v.abs() == 1.));
    assert!(messages.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_without_a_level_keeps_the_control_cage() -> Result<()> {
    let polygon = subdivided(SUBDIVISION_CUBE, Some("none"), None, "")?;
    for scheme in [None, Some("catmullClark"), Some("bilinear")] {
        assert_eq!(subdivided(SUBDIVISION_CUBE, scheme, None, "")?, polygon);
    }
    assert_eq!(subdivided(SUBDIVISION_CUBE, None, Some(0), "")?, polygon);
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_honors_the_authored_level_and_default_scheme() -> Result<()> {
    for (levels, quads_per_face) in [(1, 4), (2, 16)] {
        let (smooth, messages) = subdivided(SUBDIVISION_CUBE, None, Some(levels), "")?;
        assert_eq!(smooth.len(), 6 * quads_per_face * 6);
        assert!(smooth.iter().all(|p| p[0].abs() + p[1].abs() + p[2].abs() < 2.8));
        assert!(messages.is_empty());
        assert_eq!(subdivided(SUBDIVISION_CUBE, Some("catmullClark"), Some(levels), "")?, (smooth, messages));
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_invalid_levels_warn_and_keep_the_control_cage() -> Result<()> {
    for authored in [
        "custom uniform int vork:subdivisionLevel = -1",
        "custom uniform float vork:subdivisionLevel = 2",
    ] {
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let asset = subdivision_fixture(SUBDIVISION_CUBE, None, authored)?;
        let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
        assert_eq!(primitive.indices().unwrap().count(), 36);
        let messages = warnings.snapshot();
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert_eq!(messages[0].requested["field"], "vork:subdivisionLevel");
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_bilinear_keeps_the_cage_shape() -> Result<()> {
    let (bilinear, messages) = subdivided(SUBDIVISION_CUBE, Some("bilinear"), Some(2), "")?;
    assert_eq!(bilinear.len(), 6 * 16 * 6);
    assert!(bilinear.iter().all(|p| p.iter().any(|v| v.abs() == 1.)));
    assert!(bilinear.contains(&[1., 1., 1.]));
    assert!(messages.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_loop_falls_back_with_a_warning() -> Result<()> {
    let triangle = "int[] faceVertexCounts = [3]\nint[] faceVertexIndices = [0, 1, 2]
                    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]";
    let (loop_cage, messages) = subdivided(triangle, Some("loop"), Some(2), "")?;
    assert_eq!(loop_cage.len(), 3);
    assert_eq!(messages.len(), 1);
    assert!(messages[0].contains("loop") && messages[0].contains("control cage"));
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_edge_crease_sharpness_per_chain_and_per_edge() -> Result<()> {
    let chain = "int[] creaseIndices = [4, 5, 6, 7, 4]\nint[] creaseLengths = [5]";
    let (sharp, messages) = subdivided(SUBDIVISION_CUBE, None, Some(2),
        &format!("{chain}\nfloat[] creaseSharpnesses = [10]"))?;
    assert!(messages.is_empty());
    let (per_edge, messages) = subdivided(SUBDIVISION_CUBE, None, Some(2),
        &format!("{chain}\nfloat[] creaseSharpnesses = [10, 10, 10, 10]"))?;
    assert_eq!(sharp, per_edge);
    assert!(messages.is_empty());
    assert!(sharp.iter().filter(|v| (v[2] - 1.).abs() < 1e-6).count() > 96);

    let (mixed, messages) = subdivided(SUBDIVISION_CUBE, None, Some(2),
        &format!("{chain}\nfloat[] creaseSharpnesses = [10, 0.5, 0, 0]"))?;
    assert!(messages.is_empty());
    let (smooth, _) = subdivided(SUBDIVISION_CUBE, None, Some(2), "")?;
    assert_ne!(mixed, sharp);
    assert_ne!(mixed, smooth);
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_warns_once_for_unsupported_or_invalid_features() -> Result<()> {
    let quad = "int[] faceVertexCounts = [4]\nint[] faceVertexIndices = [0, 1, 2, 3]
                point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]";
    let settings = "int[] creaseIndices = [0, 2]\nint[] creaseLengths = [2]
                    float[] creaseSharpnesses = [2]\nint[] cornerIndices = [0]
                    float[] cornerSharpnesses = [10]\ntoken interpolateBoundary = \"none\"";
    let (points, messages) = subdivided(quad, None, Some(2), settings)?;
    assert_eq!(points.len(), 96);
    assert_eq!(messages.len(), 1);
    for field in ["creaseIndices", "creaseLengths", "creaseSharpnesses",
                  "cornerIndices", "cornerSharpnesses", "interpolateBoundary"] {
        assert!(messages[0].contains(field), "{messages:?}");
    }
    let (_, messages) = subdivided(quad, None, Some(2), "")?;
    assert_eq!(messages.len(), 1);
    assert!(messages[0].contains("edgeAndCorner"));
    let (_, messages) = subdivided(quad, None, Some(2), "token interpolateBoundary = \"edgeOnly\"")?;
    assert!(messages.is_empty());
    let (_, messages) = subdivided(quad, Some("none"), Some(2), settings)?;
    assert!(messages.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_keeps_material_subsets_uvs_and_point_motion() -> Result<()> {
    let source = r#"#usda 1.0
(
    metersPerUnit = 1
    startTimeCode = 0
    endTimeCode = 1
)
def Material "Inset" {}
def Mesh "Surface" {
    custom uniform int vork:subdivisionLevel = 2
    uniform token subdivisionScheme = "catmullClark"
    token interpolateBoundary = "edgeOnly"
    token faceVaryingLinearInterpolation = "cornersOnly"
    int[] faceVertexCounts = [4, 4]
    int[] faceVertexIndices = [1,2,5,4, 2,3,6,5]
    point3f[] points.timeSamples = {
        0: [(5,5,5), (0,0,0), (1,0,0), (2,0,0), (0,1,0), (1,1,0), (2,1,0)],
        1: [(9,9,9), (0,0,1), (1,0,1), (2,0,1), (0,1,1), (1,1,1), (2,1,1)]
    }
    texCoord2f[] primvars:st = [(0,0), (0.25,0), (0.25,1), (0,1),
                               (0.75,0), (1,0), (1,1), (0.75,1)] (
        interpolation = "faceVarying"
    )
    def GeomSubset "Right" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = [1]
        rel material:binding = </Inset>
    }
}
"#;
    let asset = fixture("subdivision_motion.usda", source.as_bytes())?;
    let mesh = asset.meshes().next().unwrap();
    assert_eq!(mesh.primitives().len(), 2);
    for primitive in mesh.primitives() {
        let right = primitive.material().name() == Some("/Inset");
        let reader = primitive.reader(|_| asset.blob.as_deref());
        let positions = reader.read_positions().unwrap().collect::<Vec<_>>();
        let uvs = reader.read_tex_coords(0).unwrap().into_f32().collect::<Vec<_>>();
        assert_eq!(primitive.indices().unwrap().count(), 96);
        assert_eq!(positions.len(), 25);
        assert_eq!(uvs.len(), positions.len());
        assert!(uvs.iter().all(|uv| if right { uv[0] >= 0.749 } else { uv[0] <= 0.251 }));
        let deltas = reader.read_morph_targets().next().unwrap().0.unwrap().collect::<Vec<_>>();
        assert_eq!(deltas.len(), positions.len());
        assert!(deltas.iter().all(|d| d[0] == 0. && d[1] == 0. && (d[2] - 1.).abs() < 1e-6));
    }
    assert_eq!(asset.animations().count(), 1);
    Ok(())
}

/// Posed asset-space positions of every drawn USD mesh at each time in
/// seconds, by prim path and source point: morph targets, then the skin, as the
/// renderer deforms them. Corners that share a source point agree.
type Posed = HashMap<String, Vec<Option<glam::Vec3>>>;

fn posed_points(asset: &gltf::Gltf, file: &Path, seconds: &[f32]) -> Result<Vec<Posed>> {
    use glam::Vec3;
    let doc = &asset.document;
    let buffers = crate::import::buffers(doc, file.parent(), asset.blob.clone())?;
    let scene = if doc.animations().count() > 0 {
        json!({"animation":[{"clip":{"target":"actor","index":0}}]})
    } else {
        json!({})
    };
    let (actor, _) = crate::animation::actor(doc, &buffers, scene, &mut Default::default())?;
    seconds
        .iter()
        .map(|&time| {
            let pose = actor.pose(time);
            let mut meshes = HashMap::new();
            for node in doc.nodes() {
                let Some(mesh) = node.mesh() else { continue };
                let matrices = actor.matrices(&pose, node.index(), node.skin().map(|s| s.index()));
                let weights = &pose.weights[node.index()];
                let mut points = Vec::<Option<Vec3>>::new();
                for primitive in mesh.primitives() {
                    let reader = primitive.reader(|b| Some(&buffers[b.index()]));
                    let mut positions = reader.read_positions().unwrap().map(Vec3::from).collect::<Vec<_>>();
                    for (target, (morph, _, _)) in reader.read_morph_targets().enumerate() {
                        let weight = weights.get(target).copied().unwrap_or(0.);
                        for (p, d) in positions.iter_mut().zip(morph.into_iter().flatten()) {
                            *p += Vec3::from(d) * weight;
                        }
                    }
                    let posed = if node.skin().is_some() {
                        let mut skinned = vec![Vec3::ZERO; positions.len()];
                        for set in 0.. {
                            let Some(joints) = reader.read_joints(set) else { break };
                            let sets = joints.into_u16().zip(reader.read_weights(set).unwrap().into_f32());
                            for (vertex, (joints, weights)) in sets.enumerate() {
                                for (j, w) in joints.into_iter().zip(weights) {
                                    skinned[vertex] += matrices[j as usize].transform_point3(positions[vertex]) * w;
                                }
                            }
                        }
                        skinned
                    } else {
                        positions.iter().map(|&p| matrices[0].transform_point3(p)).collect()
                    };
                    let extras: Value = serde_json::from_str(primitive.extras().as_ref().unwrap().get())?;
                    for (p, source) in posed.into_iter().zip(extras["source_points"].as_array().unwrap()) {
                        let source = source.as_u64().unwrap() as usize;
                        if points.len() <= source {
                            points.resize(source + 1, None);
                        }
                        if let Some(seen) = points[source] {
                            assert!(seen.abs_diff_eq(p, 1e-5), "corners of one point disagree: {seen} {p}");
                        }
                        points[source] = Some(p);
                    }
                }
                meshes.insert(node.name().unwrap().to_owned(), points);
            }
            Ok(meshes)
        })
        .collect()
}

fn skel_fixture(name: &str, source: &[u8]) -> Result<(gltf::Gltf, PathBuf)> {
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/import/usd/tests")
        .join(name);
    Ok((fixture(name, source)?, file))
}

const SKEL_REFINED_SCHEME: &str =
    "uniform token subdivisionScheme = \"catmullClark\"\n    custom uniform int vork:subdivisionLevel = 2";

/// #5022 step 3: the two-joint bar at the start, the middle and the 90 degree
/// end of its bend, against the analytic pose. The top ring is bound to the
/// upper joint, which turns about Z at (0, 1, 0).
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_bar_bends_at_start_middle_and_end() -> Result<()> {
    let (asset, file) = skel_fixture("skel_bar.usda", include_bytes!("tests/skel_bar.usda"))?;
    let names = asset.nodes().map(|n| n.name().unwrap_or("").to_owned()).collect::<Vec<_>>();
    let skin = asset.skins().next().context("missing skin")?;
    assert_eq!(
        skin.joints().map(|j| names[j.index()].as_str()).collect::<Vec<_>>(),
        ["/Root/SR/Skel/j0", "/Root/SR/Skel/j0/j1"]
    );
    let bar = asset.nodes().find(|n| n.name() == Some("/Root/SR/bar")).unwrap();
    assert_eq!(bar.skin().map(|s| s.index()), Some(skin.index()));
    let rest = [
        [-0.2, 2., -0.2],
        [0.2, 2., -0.2],
        [0.2, 2., 0.2],
        [-0.2, 2., 0.2],
    ];
    for (time, posed) in [0., 0.5, 1.].into_iter().zip(posed_points(&asset, &file, &[0., 0.5, 1.])?) {
        let points = &posed["/Root/SR/bar"];
        let turn = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2 * time);
        for (i, rest) in rest.iter().enumerate() {
            let expected = glam::Vec3::Y + turn * (glam::Vec3::from(*rest) - glam::Vec3::Y);
            let got = points[8 + i].unwrap();
            assert!(got.abs_diff_eq(expected, 1e-5), "t={time} point {}: {got} != {expected}", 8 + i);
        }
        // The lower rings stay on the root joint.
        assert!(points[0].unwrap().abs_diff_eq(glam::vec3(-0.2, 0., -0.2), 1e-6));
    }
    // A subdivided bar carries refined influences: at rest it is the refined
    // surface; at the end its tip is turned with the upper joint.
    let refined = include_str!("tests/skel_bar.usda").replace(
        "uniform token subdivisionScheme = \"none\"",
        SKEL_REFINED_SCHEME,
    );
    let warnings = crate::warnings::Collector::quiet();
    let scope = warnings.enter();
    let asset = fixture("skel_bar.usda", refined.as_bytes())?;
    drop(scope);
    // Refined weights are an approximation of skinning the cage; it is named.
    let named = warnings.snapshot().into_iter().filter(|n| n.code == "usd_subdivision").collect::<Vec<_>>();
    assert!(named.len() == 1 && named[0].dropped.contains("skinning before subdivision"), "{named:?}");
    let poses = posed_points(&asset, &file, &[0., 1.])?;
    let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
    let blob = asset.blob.as_deref().unwrap();
    let reader = primitive.reader(|_| Some(blob));
    let positions = reader.read_positions().unwrap().map(glam::Vec3::from).collect::<Vec<_>>();
    let weights = reader.read_weights(0).unwrap().into_f32().collect::<Vec<_>>();
    assert!(weights.iter().all(|w| (w.iter().sum::<f32>() - 1.).abs() < 1e-5));
    let extras: Value = serde_json::from_str(primitive.extras().as_ref().unwrap().get())?;
    let rows = extras["source_points"].as_array().unwrap();
    let top = (0..positions.len()).max_by(|&a, &b| positions[a].y.total_cmp(&positions[b].y)).unwrap();
    let row = rows[top].as_u64().unwrap() as usize;
    let at_rest = poses[0]["/Root/SR/bar"][row].unwrap();
    assert!(at_rest.abs_diff_eq(positions[top], 1e-5), "{at_rest} != {}", positions[top]);
    // The refined tip blends both joints by its refined weights.
    let joints = reader.read_joints(0).unwrap().into_u16().collect::<Vec<_>>();
    let turn = |p: glam::Vec3| glam::Vec3::Y + glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2) * (p - glam::Vec3::Y);
    let expected = joints[top]
        .iter()
        .zip(weights[top])
        .map(|(&joint, weight)| weight * if joint == 0 { positions[top] } else { turn(positions[top]) })
        .sum::<glam::Vec3>();
    assert!(weights[top][..2].iter().sum::<f32>() > 0.99 && joints[top][..2].contains(&1));
    let end = poses[1]["/Root/SR/bar"][row].unwrap();
    assert!(end.abs_diff_eq(expected, 1e-4), "{end} != {expected}");
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_checks_the_emitted_blend_shape_budget_once_per_mesh() -> Result<()> {
    let source = include_str!("tests/skel_shape.usda");
    for scheme in ["none", "catmullClark", "bilinear"] {
        let stage = source.replace("subdivisionScheme = \"none\"", &format!(
            "subdivisionScheme = \"{scheme}\"\n            custom uniform int vork:subdivisionLevel = 2"
        ));
        super::skel::EMITTED_SHAPE_BUDGET_CHECKS.set(0);
        let asset = fixture("skel_shape.usda", stage.as_bytes())?;
        let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
        assert_eq!(primitive.indices().unwrap().count() > 36, scheme != "none", "{scheme}");
        assert_eq!(primitive.morph_targets().len(), 1, "{scheme}");
        assert_eq!(super::skel::EMITTED_SHAPE_BUDGET_CHECKS.get(), 1, "{scheme}");
    }
    Ok(())
}

/// #5022 step 4: a shape-only rig. The blend shape becomes a named morph
/// target whose weight follows the animation's blendShapeWeights.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_blend_shape_lifts_the_top_face() -> Result<()> {
    let (asset, file) = skel_fixture("skel_shape.usda", include_bytes!("tests/skel_shape.usda"))?;
    let mesh = asset.meshes().next().unwrap();
    assert_eq!(mesh.extras().as_ref().map(|e| e.get()), Some(r#"{"targetNames":["up"]}"#));
    assert_eq!(asset.skins().count(), 0);
    for (time, posed) in [0., 0.5, 1.].into_iter().zip(posed_points(&asset, &file, &[0., 0.5, 1.])?) {
        let points = &posed["/Root/SR/cube"];
        for (i, point) in points.iter().enumerate() {
            let y = point.unwrap().y;
            let expected = if i >= 4 { 1. + time } else { 0. };
            assert!((y - expected).abs() < 1e-5, "t={time} point {i}: y {y} != {expected}");
        }
    }
    // normalOffsets displace the authored normals of the points they name.
    let shaded = include_str!("tests/skel_shape.usda")
        .replace(
            "uniform token subdivisionScheme",
            "normal3f[] normals = [(0,-1,0), (0,-1,0), (0,-1,0), (0,-1,0), (0,1,0), (0,1,0), (0,1,0), (0,1,0)] (interpolation = \"vertex\")\n            uniform token subdivisionScheme",
        )
        .replace("uniform int[] pointIndices", "uniform vector3f[] normalOffsets = [(0.5, 0, 0), (0.5, 0, 0), (0.5, 0, 0), (0.5, 0, 0)]\n                uniform int[] pointIndices");
    let asset = fixture("skel_shape.usda", shaded.as_bytes())?;
    let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
    let extras: Value = serde_json::from_str(primitive.extras().as_ref().unwrap().get())?;
    let rows = extras["source_points"].as_array().unwrap();
    let reader = primitive.reader(|_| asset.blob.as_deref());
    let (_, normals, _) = reader.read_morph_targets().next().unwrap();
    let normals = normals.expect("NORMAL target").collect::<Vec<_>>();
    assert_eq!(normals.len(), rows.len());
    for (row, normal) in rows.iter().zip(normals) {
        let expected = if row.as_u64().unwrap() >= 4 { [0.5, 0., 0.] } else { [0.; 3] };
        assert_eq!(normal, expected, "source point {row}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_sub_shape_query_reports_unavailable_targets() -> Result<()> {
    let path = Path::new("skel_shape.usda");
    let scene = Scene::read(path, include_bytes!("tests/skel_shape.usda"), |_| {
        anyhow::bail!("unexpected external layer")
    })?;
    assert!(scene.stage.skinning_sub_shapes(scene.ids["/Root"]).is_err());
    let mesh = scene.ids["/Root/SR/cube"];
    assert!(!scene.stage.skinning_sub_shapes(mesh)?.is_empty());
    Ok(())
}

/// The binding OpenUSD resolves: a skeleton inherited from the SkelRoot, the
/// prim's own joint order, rigid (constant) influences, a sparse animation over
/// the rest pose, the SkelRoot's placement and an inbetween keyed where its
/// target crosses it. A skinned prim outside every SkelRoot is named.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_resolves_inherited_binding_joint_order_and_inbetweens() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let source = include_bytes!("../../../native/usd/tests/skel.usda");
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("native/usd/tests/skel.usda");
    let asset = open(&file, source, None, true, None)?;
    let names = asset.nodes().map(|n| n.name().unwrap_or("").to_owned()).collect::<Vec<_>>();
    let bar = asset.nodes().find(|n| n.name() == Some("/Rig/Bar")).unwrap();
    let skin = bar.skin().context("missing skin")?;
    assert_eq!(
        skin.joints().map(|j| names[j.index()].as_str()).collect::<Vec<_>>(),
        ["/Rig/Skel/Root/Tip"]
    );
    let mesh = bar.mesh().unwrap();
    assert_eq!(
        mesh.extras().as_ref().map(|e| e.get()),
        Some(r#"{"targetNames":["Lift:half","Lift"]}"#)
    );
    let blob = asset.blob.as_deref().unwrap();
    let clip = asset.animations().next().unwrap();
    let weights = clip
        .channels()
        .find(|c| c.target().property() == gltf::animation::Property::MorphTargetWeights)
        .unwrap();
    let reader = weights.reader(|_| Some(blob));
    let times = reader.read_inputs().unwrap().collect::<Vec<_>>();
    assert_eq!(times, [0., 5. / 24., 10. / 24.]);
    let gltf::animation::util::ReadOutputs::MorphTargetWeights(values) = reader.read_outputs().unwrap() else {
        panic!("weights")
    };
    assert_eq!(values.into_f32().collect::<Vec<_>>(), [0., 0., 1., 0., 0., 1.]);
    // Half way the inbetween applies in full, then the rigid skin turns the
    // tip joint 45 degrees about Z at (0, 1, 0); the SkelRoot sits at x = 3.
    let posed = posed_points(&asset, &file, &[5. / 24.])?;
    let tip = posed[0]["/Rig/Bar"][2].unwrap();
    let turned = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_4) * glam::vec3(0., 1.25, 0.);
    let expected = glam::vec3(3., 1., 0.) + turned;
    assert!(tip.abs_diff_eq(expected, 1e-5), "{tip} != {expected}");
    let notices = warnings
        .snapshot()
        .into_iter()
        .filter(|w| w.code == "usd_import")
        .collect::<Vec<_>>();
    assert!(
        notices.iter().any(|n| n.requested["path"] == "/Loose"
            && n.requested["field"] == "skel:skeleton"
            && n.dropped.contains("outside every SkelRoot")),
        "{notices:?}"
    );
    // The binding API is applied, not reported as unsupported.
    assert!(!notices.iter().any(|n| n.requested["field"] == "SkelBindingAPI"), "{notices:?}");
    Ok(())
}

/// Each point-instanced occurrence of a rig binds its own skeleton occurrence.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_point_instanced_rigs_bind_their_own_joints() -> Result<()> {
    let (asset, file) = skel_fixture("skel_crowd.usda", include_bytes!("tests/skel_crowd.usda"))?;
    let names = asset.nodes().map(|n| n.name().unwrap_or("").to_owned()).collect::<Vec<_>>();
    let mut bound = asset
        .nodes()
        .filter_map(|n| {
            let skin = n.skin()?;
            let joint = skin.joints().next()?;
            Some((names[n.index()].clone(), names[joint.index()].clone()))
        })
        .collect::<Vec<_>>();
    bound.sort();
    assert_eq!(
        bound,
        [
            ("/Crowd/#0/Rig/Body".to_owned(), "/Crowd/#0/Rig/Skel/Root".to_owned()),
            ("/Crowd/#1/Rig/Body".to_owned(), "/Crowd/#1/Rig/Skel/Root".to_owned()),
        ]
    );
    let posed = posed_points(&asset, &file, &[10. / 24.])?;
    assert!(posed[0]["/Crowd/#1/Rig/Body"][0].unwrap().abs_diff_eq(glam::vec3(5., 1., 0.), 1e-5));
    Ok(())
}

/// #5022 step 5: posed points against OpenUSD's own skinning, point by point,
/// for each stage and time of the reference (UsdSkelSkinningQuery, or
/// BakeSkinning where blend shapes need it). Blender, MayaUSD and Reality
/// Composer Pro exports and Pixar's UsdSkel test stages. Dual-quaternion
/// meshes are reported without asserting accuracy because vork shows them linear.
/// Surface fixtures and their baked cages author an explicit subdivision level.
#[test]
#[ignore = "requires VORK_USDSKEL_DIR with assets/*.usda and ref/*.json from reference.py"]
fn usd_skel_matches_openusd_skinning() -> Result<()> {
    let root = PathBuf::from(std::env::var("VORK_USDSKEL_DIR")?);
    let names = std::env::var("VORK_USDSKEL_STAGES")
        .unwrap_or_else(|_| {
            "rig,rig_subsurf,skinned,mirrored,shifted,instanced,blendshape,AnimatedMorphCube.usdc,lbs,blendshapes,blendshapesWithNormals,fox,cesiumman,dqs,hummingbird.usdz,chameleon.usdz,drummer.usdz".into()
        });
    let failures = skinning_reference_failures(&root, &names)?;
    assert!(failures.is_empty(), "{failures:#?}");
    Ok(())
}

fn skinning_reference_failures(root: &Path, names: &str) -> Result<Vec<String>> {
    let mut failures = Vec::new();
    for name in names.split(',') {
        let (stem, file) = match name.rsplit_once('.') {
            Some((stem, _)) => (stem, root.join("assets").join(name)),
            None => (name, root.join("assets").join(format!("{name}.usda"))),
        };
        let reference: Value = serde_json::from_slice(&std::fs::read(root.join("ref").join(format!("{stem}.json")))?)?;
        let codes = reference["times"].as_array().unwrap().iter().map(|t| t.as_f64().unwrap()).collect::<Vec<_>>();
        let scene = read_skinning_reference(&file)?;
        let surface_rows = reference["surfaces"].as_object();
        let asset = super::stage::lower(&scene, &file, true, None)?;
        let rate = scene.stage.units()?.rate;
        let seconds = codes.iter().map(|t| (t / rate) as f32).collect::<Vec<_>>();
        let posed = posed_points(&asset, &file, &seconds)?;
        // A subdivided reference is a surface: compare nearest points both ways.
        for (path, rows) in surface_rows.into_iter().flatten() {
            let cage_points = require_skinning_refinement(&scene, &file, path)?;
            for ((code, row), posed) in codes.iter().zip(rows.as_array().unwrap()).zip(&posed) {
                let expected = row
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| {
                        let p = p.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<_>>();
                        glam::Vec3::from_slice(&p)
                    })
                    .collect::<Vec<_>>();
                let got = posed[path].iter().flatten().copied().collect::<Vec<_>>();
                ensure!(got.len() > cage_points,
                    "{} {path} t={code}: expected refined points, got {} from a {cage_points}-point cage",
                    file.display(), got.len());
                let farthest = |from: &[glam::Vec3], to: &[glam::Vec3]| {
                    from.iter()
                        .map(|p| to.iter().map(|q| p.distance(*q)).fold(f32::INFINITY, f32::min))
                        .fold(0f32, f32::max)
                };
                let worst = farthest(&got, &expected).max(farthest(&expected, &got));
                eprintln!(
                    "{name} {path} t={code}: surface distance {worst:.3e} m ({} and {} vertices)",
                    got.len(),
                    expected.len()
                );
                // OpenUSD's skinned cage at this time, subdivided by vork's own
                // planner: skin-then-subdivide, row for row (bake_cage.py).
                let cage = root.join("assets").join(format!("{stem}_cage_{}.usda", *code as i64));
                if cage.is_file() {
                    let baked_scene = read_skinning_reference(&cage)?;
                    let baked_points = require_skinning_refinement(&baked_scene, &cage, "/Cage")?;
                    let baked = super::stage::lower(&baked_scene, &cage, false, None)?;
                    let exact = posed_points(&baked, &cage, &[0.])?.remove(0).remove("/Cage").unwrap();
                    let rows = &posed[path];
                    ensure!(exact.iter().flatten().count() > baked_points,
                        "{}: expected a refined baked cage", cage.display());
                    assert_eq!(rows.len(), exact.len());
                    let (mut worst, mut mean) = (0f32, 0f32);
                    for (a, b) in rows.iter().zip(&exact) {
                        let d = a.unwrap().distance(b.unwrap());
                        worst = worst.max(d);
                        mean += d / rows.len() as f32;
                    }
                    eprintln!("{name} {path} t={code}: against the subdivided skinned cage worst {worst:.3e} m, mean {mean:.3e} m");
                }
            }
        }
        for (path, rows) in reference["meshes"].as_object().into_iter().flatten() {
            let dual_quaternion = scene.ids.get(path).is_some_and(|&prim| {
                matches!(scene.stage.skinning(prim), Ok(Some(skinning)) if skinning.method == 1)
            });
            for ((code, row), posed) in codes.iter().zip(rows.as_array().unwrap()).zip(&posed) {
                let Some(points) = posed.get(path) else {
                    eprintln!("{name} {path}: not drawn");
                    break;
                };
                let mut worst = 0f32;
                let mut size = 0f32;
                for (i, expected) in row.as_array().unwrap().iter().enumerate() {
                    let e = expected.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<_>>();
                    let expected = glam::Vec3::from_slice(&e);
                    size = size.max(expected.abs().max_element());
                    if let Some(Some(p)) = points.get(i) {
                        worst = worst.max(p.distance(expected));
                    }
                }
                eprintln!("{name} {path} t={code}: worst {worst:.3e} m over {} points (extent {size:.2})", row.as_array().unwrap().len());
                if worst > 1e-4 * size.max(1.) && !dual_quaternion {
                    failures.push(format!("{name} {path} t={code}: {worst}"));
                }
            }
        }
    }
    Ok(failures)
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_oracle_checks_linear_mesh_in_mixed_stage_under_any_name() -> Result<()> {
    let root = tempfile::tempdir()?;
    let assets = root.path().join("assets");
    let refs = root.path().join("ref");
    std::fs::create_dir(&assets)?;
    std::fs::create_dir(&refs)?;
    std::fs::write(assets.join("bar.usda"), include_bytes!("tests/skel_bar.usda"))?;
    let mixed = r#"#usda 1.0
(
    subLayers = [@bar.usda@]
)
over "Root" {
    over "SR" {
        def Mesh "twist" (
            prepend references = </Root/SR/bar>
        ) {
            uniform token primvars:skel:skinningMethod = "dualQuaternion"
        }
    }
}
"#;
    // Both meshes deliberately miss the reference by the same amount.
    let reference = json!({"times": [0], "meshes": {
        "/Root/SR/bar": [[[10, 0, 0]]],
        "/Root/SR/twist": [[[10, 0, 0]]]
    }});
    for name in ["dqs", "renamed"] {
        std::fs::write(assets.join(format!("{name}.usda")), mixed)?;
        std::fs::write(refs.join(format!("{name}.json")), reference.to_string())?;
        let failures = skinning_reference_failures(root.path(), name)?;
        assert!(matches!(&failures[..], [one] if one.starts_with(&format!("{name} /Root/SR/bar "))),
            "{failures:#?}");
    }
    Ok(())
}

fn read_skinning_reference(file: &Path) -> Result<vork_usd::Scene> {
    vork_usd::Scene::read(file, &std::fs::read(file)?, |layer| Ok(std::fs::read(layer)?))
}

fn require_skinning_refinement(scene: &vork_usd::Scene, file: &Path, path: &str) -> Result<usize> {
    let prim = *scene.ids.get(path)
        .with_context(|| format!("{}: missing {path}", file.display()))?;
    let field = c"vork:subdivisionLevel";
    ensure!(
        scene.stage.authored(prim, field)
            && scene.stage.field_type(prim, field).as_deref() == Some("int")
            && scene.stage.number(prim, field).is_some_and(|level| level > 0.),
        "{} {path}: the refinement fixture must author a positive int vork:subdivisionLevel",
        file.display()
    );
    Ok(scene.stage.float3_array(prim, c"points")?
        .with_context(|| format!("{} {path}: missing cage points", file.display()))?
        .len() / 3)
}

fn usd_import_notices(warnings: &crate::warnings::Collector, field: &str) -> Vec<String> {
    warnings
        .snapshot()
        .into_iter()
        .filter(|n| n.code == "usd_import" && n.requested["field"] == field)
        .map(|n| n.dropped)
        .collect()
}

/// The subdivision planner refines only the points faces use. A skinned
/// cage and a shape-keyed cage, each with an unused first point, refine their
/// joint influences and blend-shape offsets exactly as without that point.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_subdivision_refines_deformers_of_used_points_only() -> Result<()> {
    /// Prepend an unused point weighted to the other joint, and renumber
    /// every per-point reference.
    fn unused_first(source: &str) -> String {
        let edit = |line: &str, prefix: &str, change: &dyn Fn(&str) -> String| {
            let Some(at) = line.find(prefix) else { return None };
            let open = at + prefix.len();
            let close = open + line[open..].find(']').unwrap();
            Some(format!("{}{}{}", &line[..open], change(&line[open..close]), &line[close..]))
        };
        let shift = |list: &str| list.split(", ").map(|i| (i.parse::<u32>().unwrap() + 1).to_string()).collect::<Vec<_>>().join(", ");
        source
            .lines()
            .map(|line| {
                edit(line, "faceVertexIndices = [", &shift)
                    .or_else(|| edit(line, "pointIndices = [", &shift))
                    .or_else(|| edit(line, "points = [", &|list| format!("(9, 9, 9), {list}")))
                    .or_else(|| edit(line, "jointIndices = [", &|list| format!("1, {list}")))
                    .or_else(|| edit(line, "jointWeights = [", &|list| format!("1, {list}")))
                    .unwrap_or_else(|| line.to_owned())
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
    /// Every vertex's position, joints, weights and morph offsets, in order.
    fn streams(asset: &gltf::Gltf) -> Vec<String> {
        let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|_| asset.blob.as_deref());
        let positions = reader.read_positions().unwrap().collect::<Vec<_>>();
        let joints = reader.read_joints(0).map(|j| j.into_u16().collect::<Vec<_>>());
        let weights = reader.read_weights(0).map(|w| w.into_f32().collect::<Vec<_>>());
        let morphs = reader
            .read_morph_targets()
            .map(|(p, _, _)| p.unwrap().collect::<Vec<_>>())
            .collect::<Vec<_>>();
        (0..positions.len())
            .map(|v| {
                let morph = morphs.iter().map(|m| m[v]).collect::<Vec<_>>();
                format!(
                    "{:.5?} {:?} {:.5?} {:.5?}",
                    positions[v],
                    joints.as_ref().map(|j| j[v]),
                    weights.as_ref().map(|w| w[v]),
                    morph
                )
            })
            .collect()
    }
    for (name, source) in [
        ("skel_bar.usda", include_str!("tests/skel_bar.usda")),
        ("skel_shape.usda", include_str!("tests/skel_shape.usda")),
    ] {
        let refined = source.replace(
            "uniform token subdivisionScheme = \"none\"",
            SKEL_REFINED_SCHEME,
        );
        let padded = unused_first(&refined);
        assert!(padded.contains("(9, 9, 9), ") && padded != refined);
        let expected = streams(&fixture(name, refined.as_bytes())?);
        let actual = streams(&fixture(name, padded.as_bytes())?);
        assert!(expected.len() > 12, "{name}: not refined");
        assert_eq!(actual, expected, "{name}");
    }
    Ok(())
}

/// OpenUSD deforms a skel-bound intrinsic shape rigidly by its joint. The
/// importer draws a Cube and a Sphere so bound at rest, unskinned, and names
/// each.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_bound_intrinsic_shapes_draw_at_rest_named() -> Result<()> {
    let shape = |kind: &str| format!(r#"
        def {kind} "{kind}" (prepend apiSchemas = ["SkelBindingAPI"])
        {{
            int[] primvars:skel:jointIndices = [0] (elementSize = 1; interpolation = "constant")
            float[] primvars:skel:jointWeights = [1] (elementSize = 1; interpolation = "constant")
            rel skel:skeleton = </Root/SR/Skel>
        }}"#);
    let source = format!(r#"#usda 1.0
(
    defaultPrim = "Root"
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "Root"
{{
    def SkelRoot "SR"
    {{
        def Skeleton "Skel"
        {{
            uniform matrix4d[] bindTransforms = [( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) )]
            uniform token[] joints = ["j0"]
            uniform matrix4d[] restTransforms = [( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) )]
        }}
        {}
        {}
    }}
}}
"#, shape("Cube"), shape("Sphere"));
    let warnings = crate::warnings::Collector::quiet();
    let scope = warnings.enter();
    let asset = fixture("skel_gprims.usda", source.as_bytes())?;
    drop(scope);
    assert_eq!(asset.skins().count(), 0);
    let notices = warnings.snapshot();
    for kind in ["Cube", "Sphere"] {
        let path = format!("/Root/SR/{kind}");
        let node = asset.nodes().find(|n| n.name() == Some(path.as_str())).unwrap();
        assert!(node.mesh().is_some() && node.skin().is_none(), "{kind}");
        let named = notices.iter().filter(|n| {
            n.requested["path"] == path.as_str() && n.requested["field"] == "skel:skeleton"
                && n.dropped.contains("intrinsic shape")
        });
        assert_eq!(named.count(), 1, "{kind}: {notices:?}");
    }
    Ok(())
}

/// Influences OpenUSD resolves but vork cannot read (a joint index outside
/// the prim's joints, a negative weight) leave the mesh unskinned and named,
/// and no skin binds to it: a skin needs influences on every primitive. Its
/// blend shapes still animate.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_rejected_influences_leave_the_mesh_unskinned() -> Result<()> {
    let bar = include_str!("tests/skel_bar.usda");
    for broken in [
        bar.replace("jointIndices = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]", "jointIndices = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2]"),
        bar.replace("jointWeights = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]", "jointWeights = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1]"),
    ] {
        assert_ne!(broken, bar);
        let warnings = crate::warnings::Collector::quiet();
        let scope = warnings.enter();
        let asset = fixture("skel_bar.usda", broken.as_bytes())?;
        drop(scope);
        let named = usd_import_notices(&warnings, "primvars:skel:jointIndices");
        assert!(named.len() == 1 && named[0].contains("unskinned"), "{named:?}");
        assert_eq!(asset.skins().count(), 0);
        let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
        assert!(primitive.get(&gltf::Semantic::Joints(0)).is_none());
    }
    // A blend shape on a mesh whose influences are rejected keeps animating.
    let shape = include_str!("tests/skel_shape.usda").replace(
        "rel skel:skeleton = </Root/SR/Skel>",
        "int[] primvars:skel:jointIndices = [3] (elementSize = 1\n interpolation = \"constant\")\n float[] primvars:skel:jointWeights = [1] (elementSize = 1\n interpolation = \"constant\")\n rel skel:skeleton = </Root/SR/Skel>",
    );
    let warnings = crate::warnings::Collector::quiet();
    let scope = warnings.enter();
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/import/usd/tests/skel_shape.usda");
    let asset = fixture("skel_shape.usda", shape.as_bytes())?;
    drop(scope);
    let named = usd_import_notices(&warnings, "primvars:skel:jointIndices");
    assert!(named.len() == 1 && named[0].contains("unskinned"), "{named:?}");
    assert_eq!(asset.skins().count(), 0);
    let posed = posed_points(&asset, &file, &[1.])?;
    assert!((posed[0]["/Root/SR/cube"][4].unwrap().y - 2.).abs() < 1e-5);
    Ok(())
}

/// A point-instanced crowd of rigs: `placements` Rig occurrences of one
/// skeleton with `joints` root joints whose names are `name` bytes long.
fn skel_crowd(placements: usize, joints: usize, name: usize) -> String {
    let identity = "((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))";
    let list = |item: &dyn Fn(usize) -> String, n: usize| (0..n).map(item).collect::<Vec<_>>().join(", ");
    format!(
        r#"#usda 1.0
def PointInstancer "Crowd"
{{
    point3f[] positions = [{positions}]
    int[] protoIndices = [{indices}]
    rel prototypes = [</Crowd/Protos/Rig>]
    def Scope "Protos"
    {{
        def SkelRoot "Rig" (prepend apiSchemas = ["SkelBindingAPI"])
        {{
            rel skel:skeleton = </Crowd/Protos/Rig/Skel>
            def Skeleton "Skel"
            {{
                uniform matrix4d[] bindTransforms = [{binds}]
                uniform token[] joints = [{names}]
                uniform matrix4d[] restTransforms = [{binds}]
            }}
            def Mesh "Body" (prepend apiSchemas = ["SkelBindingAPI"])
            {{
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
                int[] primvars:skel:jointIndices = [0] (elementSize = 1
                    interpolation = "constant")
                float[] primvars:skel:jointWeights = [1] (elementSize = 1
                    interpolation = "constant")
                uniform token subdivisionScheme = "none"
            }}
        }}
    }}
}}
"#,
        positions = list(&|i| format!("({i}, 0, 0)"), placements),
        indices = list(&|_| "0".into(), placements),
        binds = list(&|_| identity.into(), joints),
        names = list(&|j| format!("\"j{j:0>name$}\""), joints),
    )
}

/// Joints of each instanced Skeleton occurrence count toward the instancer
/// expansion limits, both nodes and path bytes, before any node is built.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_instanced_joints_count_toward_the_expansion_limit() -> Result<()> {
    let asset = fixture("skel_crowd.usda", skel_crowd(20, 100, 4).as_bytes())?;
    assert_eq!(asset.nodes().filter(|n| n.name().is_some_and(|n| n.contains("/Skel/"))).count(), 2000);
    assert_eq!(asset.skins().count(), 20);
    // 150 placements of 1,000 joints: 150,000 joint nodes, a few hundred others.
    // 1,000 placements of 20 joints named in 2 kB: 40 MB of joint paths.
    for crowd in [skel_crowd(150, 1000, 4), skel_crowd(1000, 20, 2000)] {
        let error = fixture("skel_crowd.usda", crowd.as_bytes()).unwrap_err();
        assert!(format!("{error:#}").contains("point instancer expansion limit exceeded"), "{error:#}");
    }
    Ok(())
}

/// A subdivision cage whose blend shapes fit as authored but not once
/// refined drops them, named, before refining any: 40 single-point shapes
/// on a 32 x 32 quad grid refine to 98,304 corners each.
#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_skel_refined_blend_shapes_over_budget_are_dropped_before_refinement() -> Result<()> {
    let n = 32;
    let points = (0..=n).flat_map(|z| (0..=n).map(move |x| format!("({x}, 0, {z})"))).collect::<Vec<_>>();
    let quads = (0..n)
        .flat_map(|z| (0..n).map(move |x| z * (n + 1) + x))
        .map(|i| format!("{}, {}, {}, {}", i, i + n + 1, i + n + 2, i + 1))
        .collect::<Vec<_>>();
    let shapes = 40;
    let names = (0..shapes).map(|s| format!("\"s{s}\"")).collect::<Vec<_>>().join(", ");
    let targets = (0..shapes).map(|s| format!("</Root/SR/grid/s{s}>")).collect::<Vec<_>>().join(", ");
    let prims = (0..shapes)
        .map(|s| format!("def BlendShape \"s{s}\" {{\n uniform vector3f[] offsets = [(0, 1, 0)]\n uniform int[] pointIndices = [{s}]\n}}"))
        .collect::<Vec<_>>()
        .join("\n");
    for scheme in ["catmullClark", "bilinear"] {
        let stage = format!(
            r#"#usda 1.0
(
    endTimeCode = 24
    startTimeCode = 0
    upAxis = "Y"
)
def Xform "Root"
{{
    def SkelRoot "SR"
    {{
        def Skeleton "Skel"
        {{
            uniform matrix4d[] bindTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))]
            uniform token[] joints = ["j0"]
            uniform matrix4d[] restTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))]
            rel skel:animationSource = </Root/SR/Skel/Anim>
            def SkelAnimation "Anim"
            {{
                uniform token[] blendShapes = [{names}]
                float[] blendShapeWeights.timeSamples = {{ 0: [{zeros}], 24: [{ones}] }}
            }}
        }}
        def Mesh "grid" (prepend apiSchemas = ["SkelBindingAPI"])
        {{
            int[] faceVertexCounts = [{counts}]
            int[] faceVertexIndices = [{quads}]
            point3f[] points = [{points}]
            uniform token[] skel:blendShapes = [{names}]
            rel skel:blendShapeTargets = [{targets}]
            rel skel:skeleton = </Root/SR/Skel>
            uniform token subdivisionScheme = "{scheme}"
            custom uniform int vork:subdivisionLevel = 2
            {prims}
        }}
    }}
}}
"#,
            zeros = vec!["0"; shapes].join(", "),
            ones = vec!["1"; shapes].join(", "),
            counts = vec!["4"; quads.len()].join(", "),
            quads = quads.join(", "),
            points = points.join(", "),
        );
        let warnings = crate::warnings::Collector::quiet();
        let scope = warnings.enter();
        let asset = fixture("skel_grid.usda", stage.as_bytes())?;
        drop(scope);
        let named = usd_import_notices(&warnings, "skel:blendShapes");
        assert!(named.len() == 1 && named[0].contains("without blend shapes"), "{scheme}: {named:?}");
        let mesh = asset.meshes().next().unwrap();
        assert!(mesh.extras().is_none() && mesh.primitives().all(|p| p.morph_targets().len() == 0));
        // Unsubdivided, the same shapes fit and draw.
        if scheme == "bilinear" {
            let asset = fixture("skel_grid.usda", stage.replace("\"bilinear\"", "\"none\"").as_bytes())?;
            assert_eq!(asset.meshes().next().unwrap().primitives().next().unwrap().morph_targets().len(), shapes);
        }
    }
    Ok(())
}

#[path = "tests/visible.rs"]
mod visible;

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_ignores_unused_and_hole_only_points() -> Result<()> {
    let quad = "int[] faceVertexCounts = [4]
                int[] faceVertexIndices = [0, 1, 2, 3]
                point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]";
    let with_hole = "int[] faceVertexCounts = [4, 3]
                     int[] faceVertexIndices = [1, 2, 4, 5, 3, 4, 6]
                     int[] holeIndices = [1]
                     point3f[] points = [(9,9,9), (0,0,0), (1,0,0), (8,8,8),
                                         (1,1,0), (0,1,0), (7,7,7)]";
    let read = |geometry, settings| -> Result<_> {
        let settings = format!("custom uniform int vork:subdivisionLevel = 2\n{settings}");
        let asset = subdivision_fixture(geometry, None, &settings)?;
        let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|_| asset.blob.as_deref());
        Ok((
            reader.read_positions().unwrap().collect::<Vec<_>>(),
            reader.read_tex_coords(0).unwrap().into_f32().collect::<Vec<_>>(),
        ))
    };
    let expected = read(quad, r#"token interpolateBoundary = "edgeOnly"
        int[] creaseLengths = [2]
        int[] creaseIndices = [1, 2]
        float[] creaseSharpnesses = [10]
        texCoord2f[] primvars:st = [(0,0), (1,0), (1,1), (0,1)] (interpolation = "vertex")"#)?;
    assert_eq!(expected.0.len(), 25);
    assert_eq!(read(with_hole, r#"token interpolateBoundary = "edgeOnly"
        int[] creaseLengths = [2]
        int[] creaseIndices = [2, 4]
        float[] creaseSharpnesses = [10]
        texCoord2f[] primvars:st = [(9,9), (0,0), (1,0), (8,8), (1,1), (0,1), (7,7)] (interpolation = "vertex")"#)?, expected);
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_morphs_include_the_posed_surface_normals() -> Result<()> {
    let source = r#"#usda 1.0
( metersPerUnit = 1
  startTimeCode = 0
  endTimeCode = 1 )
def Mesh "Sheet" {
    custom uniform int vork:subdivisionLevel = 2
    uniform token subdivisionScheme = "catmullClark"
    token interpolateBoundary = "edgeOnly"
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    point3f[] points.timeSamples = {
        0: [(0,0,0), (1,0,0), (1,1,0), (0,1,0)],
        1: [(0,0,0), (1,0,0), (1,0,1), (0,0,1)]
    }
}
"#;
    let asset = fixture("subdivision_morph_normals.usda", source.as_bytes())?;
    let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
    let reader = primitive.reader(|_| asset.blob.as_deref());
    let (positions, normals, _) = reader.read_morph_targets().next().unwrap();
    let normals = normals.expect("subdivided point clips need normal deltas");
    assert_eq!(positions.unwrap().count(), 25);
    for (base, delta) in reader.read_normals().unwrap().zip(normals) {
        let posed = glam::Vec3::from(base) + glam::Vec3::from(delta);
        assert!(posed.abs_diff_eq(-glam::Vec3::Y, 1e-5), "{posed:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_reports_all_applied_api_losses_after_replay() -> Result<()> {
    let source = br#"#usda 1.0
def Xform "A" (prepend apiSchemas = ["ColorSpaceAPI", "ShadowAPI"]) {}
def Xform "B" (prepend apiSchemas = ["ColorSpaceAPI"]) {}
over "Hidden" {
    def Xform "Prototype" (prepend apiSchemas = ["ShadowAPI"]) {}
}
def PointInstancer "Scatter" {
    rel prototypes = </Hidden/Prototype>
    int[] protoIndices = [0]
    point3f[] positions = [(0, 0, 0)]
}
"#;
    let check = crate::warnings::Collector::quiet();
    let _scope = check.enter();
    let (_, cached) = crate::warnings::Notices::capture(|| {
        for name in ["first.usda", "second.usda"] {
            fixture(name, source)?;
        }
        Ok(())
    })?;
    let expected = check.snapshot();
    assert_eq!(expected.len(), 8, "{expected:?}");
    for (warnings, file) in expected.chunks_exact(4).zip(["first.usda", "second.usda"]) {
        for (warning, (path, api)) in warnings.iter().zip([
            ("/A", "ColorSpaceAPI"),
            ("/A", "ShadowAPI"),
            ("/B", "ColorSpaceAPI"),
            ("/Hidden/Prototype", "ShadowAPI"),
        ]) {
            assert_eq!(warning.code, "usd_import");
            assert!(warning.requested["file"].as_str().unwrap().ends_with(file));
            assert_eq!(warning.requested["path"], path);
            assert_eq!(warning.requested["field"], api);
            assert!(warning.dropped.contains("unsupported"));
        }
    }
    let check = crate::warnings::Collector::quiet();
    let _scope = check.enter();
    cached.replay();
    cached.replay();
    assert_eq!(check.snapshot(), expected);
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_bilinear_has_independent_patch_normals() -> Result<()> {
    let asset = normal_cube("bilinear", "")?;
    let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
    let reader = primitive.reader(|_| asset.blob.as_deref());
    let normals = reader.read_normals().unwrap().map(glam::Vec3::from).collect::<Vec<_>>();
    let positions = reader.read_positions().unwrap().map(glam::Vec3::from).collect::<Vec<_>>();
    assert_eq!(positions.len(), 150);
    let indices = reader.read_indices().unwrap().into_u32().map(|i| i as usize).collect::<Vec<_>>();
    assert_eq!(indices.len(), 576);
    for triangle in indices.chunks_exact(3) {
        let [a, b, c] = [positions[triangle[0]], positions[triangle[1]], positions[triangle[2]]];
        let expected = (b - a).cross(c - a).normalize();
        assert!(triangle.iter().all(|&i| normals[i].abs_diff_eq(expected, 1e-6)));
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_sharp_crease_has_independent_fan_normals() -> Result<()> {
    let asset = normal_cube("catmullClark", "int[] creaseIndices = [4, 5, 6, 7, 4]
                                           int[] creaseLengths = [5]
                                           float[] creaseSharpnesses = [10]")?;
    let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
    let reader = primitive.reader(|_| asset.blob.as_deref());
    let normals = reader.read_normals().unwrap().map(glam::Vec3::from).collect::<Vec<_>>();
    let positions = reader.read_positions().unwrap().collect::<Vec<_>>();
    assert_eq!(primitive.indices().unwrap().count(), 576);
    assert!(positions.len() < 576);
    assert!(positions.iter().zip(&normals).any(|(p, n)| {
        (p[2] - 1.).abs() < 1e-6 && n.abs_diff_eq(glam::Vec3::Z, 1e-6)
            && positions.iter().zip(&normals).any(|(other, side)| other == p && n.dot(*side) < 0.9)
    }), "a crease position needs both the planar top normal and a distinct side normal");
    Ok(())
}

fn normal_cube(scheme: &str, settings: &str) -> Result<gltf::Gltf> {
    let source = format!(r#"#usda 1.0
( metersPerUnit = 1 )
def Mesh "Cage" {{
    uniform token subdivisionScheme = "{scheme}"
    custom uniform int vork:subdivisionLevel = 2
    {SUBDIVISION_CUBE}
    {settings}
}}
"#);
    fixture("subdivision_sharp_normals.usda", source.as_bytes())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_deformable_annotation_does_not_bind_a_visual() -> Result<()> {
    let source = format!(r#"#usda 1.0
( metersPerUnit = 1 )
def Xform "Body" (prepend apiSchemas = ["OmniPhysicsDeformableBodyAPI"]) {{
    def Mesh "Surface" {{
        custom uniform int vork:subdivisionLevel = 2
        {SUBDIVISION_CUBE}
    }}
    def Xform "Rigid" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {{
        def Mesh "Surface" {{
            custom uniform int vork:subdivisionLevel = 2
            {SUBDIVISION_CUBE}
        }}
    }}
}}
"#);
    let asset = fixture("subdivision_unbound.usda", source.as_bytes())?;
    let count = |name| asset.nodes().find(|node| node.name() == Some(name)).unwrap()
        .mesh().unwrap().primitives().next().unwrap().indices().unwrap().count();
    assert_eq!(count("/Body/Surface"), 576);
    assert_eq!(count("/Body/Rigid/Surface"), 576);
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_invalid_normals_warn_and_keep_renderable_geometry() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let source = format!(r#"#usda 1.0
( metersPerUnit = 1 )
def Mesh "Indexed" {{
    custom uniform int vork:subdivisionLevel = 2
    {SUBDIVISION_CUBE}
    normal3f[] primvars:normals = [(0, 0, 1)] (interpolation = "constant")
    int[] primvars:normals:indices = [100]
}}
def Mesh "Nonfinite" {{
    custom uniform int vork:subdivisionLevel = 2
    {SUBDIVISION_CUBE}
    normal3f[] normals = [(nan, 0, 1)] (interpolation = "constant")
}}
"#);
    let asset = fixture("subdivision_invalid_normals.usda", source.as_bytes())?;
    for (path, field) in [("/Indexed", "primvars:normals"), ("/Nonfinite", "normals")] {
        let mesh = asset.nodes().find(|n| n.name() == Some(path)).unwrap().mesh().unwrap();
        let primitive = mesh.primitives().next().unwrap();
        let normals = primitive.reader(|_| asset.blob.as_deref()).read_normals().unwrap();
        assert_eq!(normals.count(), 98);
        let messages = warnings.snapshot();
        let matching = messages.iter()
            .filter(|n| n.code == "usd_invalid_normals" && n.requested["path"] == path)
            .collect::<Vec<_>>();
        assert_eq!(matching.len(), 1, "{path} {messages:?}");
        assert_eq!(matching[0].requested["field"], field);
        assert!(matching[0].dropped.contains("invalid"));
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_empty_meshes_keep_their_nodes_and_drawable_relatives() -> Result<()> {
    let source = r#"#usda 1.0
(
    startTimeCode = 0
    endTimeCode = 2
)
def Mesh "Missing" {
    double3 xformOp:translate = (2, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Mesh "Child" {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    }
}
def Mesh "Empty" {
    point3f[] points = []
}
def Mesh "Later" {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points.timeSamples = {0: [], 1: [], 2: [LATER_POINTS]}
}
def Mesh "LaterStillEmpty" {
    point3f[] points.timeSamples = {0: [], 1: []}
}
def Mesh "PointOnly" {
    point3f[] points = [(0, 0, 0)]
}
def Mesh "Sibling" {
    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
}
"#;
    let later_points = format!("{}(0, 1, 0)", "(0, 0, 0), ".repeat(32_768));
    let source = source.replace("LATER_POINTS", &later_points);
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = fixture("empty.usda", source.as_bytes())?;
    let node = |path| asset.nodes().find(|node| node.name() == Some(path)).unwrap();
    assert_eq!(node("/Missing").children().next().unwrap().name(), Some("/Missing/Child"));
    assert_eq!(node("/Missing").transform().matrix()[3][0], 0.02);
    assert!(node("/Missing/Child").mesh().is_some());
    assert!(node("/Sibling").mesh().is_some());

    let notices = warnings.snapshot();
    assert_eq!(notices.len(), 5, "{notices:?}");
    for (notice, (path, field, reason)) in notices.iter().zip([
        ("/Missing", "points", "has no points"),
        ("/Empty", "points", "has no points"),
        ("/Later", "points", "Later point samples are authored"),
        ("/LaterStillEmpty", "points", "Later point samples are authored"),
        ("/PointOnly", "faceVertexCounts", "has no faces"),
    ]) {
        assert!(node(path).mesh().is_none());
        assert_eq!(notice.requested["path"], path);
        assert_eq!(notice.requested["field"], field);
        assert!(notice.dropped.contains(reason), "{notice:?}");
    }
    let malformed = include_str!("tests/triangle.usda").replace("[0, 1, 2]", "[0, 1, 3]");
    let error = fixture("bad-indices.usda", malformed.as_bytes()).unwrap_err();
    assert!(format!("{error:#}").contains("USD face index out of bounds"));

    for (field, source) in [
        ("points", r#"string points = "broken""#),
        ("faceVertexCounts", r#"string faceVertexCounts = "broken"
            point3f[] points = [(0, 0, 0)]"#),
    ] {
        let source = format!("#usda 1.0\ndef Mesh \"Broken\" {{\n    {source}\n}}\n");
        let error = fixture("bad-array.usda", source.as_bytes()).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("bad-array.usda /Broken"), "{message}");
        assert!(message.contains(&format!("read USD field {field}")), "{message}");
    }
    Ok(())
}


#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_polygon_invalid_normals_warn_and_keep_the_cage() -> Result<()> {
    for (field, authored) in [
        ("normals", r#"normal3f[] normals = [(nan, 0, 1)] (interpolation = "constant")"#),
        ("primvars:normals", r#"normal3f[] primvars:normals = [(0, 0, 1)] (interpolation = "constant")
            int[] primvars:normals:indices = [100]"#),
    ] {
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let asset = subdivision_fixture(SUBDIVISION_CUBE, Some("none"), authored)?;
        let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
        assert_eq!(primitive.indices().unwrap().count(), 36);
        assert!(primitive.get(&gltf::Semantic::Normals).is_none());
        let messages = warnings.snapshot();
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert_eq!(messages[0].code, "usd_invalid_normals");
        assert_eq!(messages[0].requested["field"], field);
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_shared_mesh_losses_are_reported_for_each_native_instance() -> Result<()> {
    for (counts, indices, draws) in [("3, 3", "0, 1, 2, 0, 1, 1", true), ("3", "0, 1, 1", false)] {
        let source = format!(r#"#usda 1.0
class Xform "Source" {{
    def Mesh "Mesh" {{
        custom uniform int vork:subdivisionLevel = 2
        uniform token subdivisionScheme = "loop"
        int[] faceVertexCounts = [{counts}]
        int[] faceVertexIndices = [{indices}]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    }}
}}
def Xform "First" (instanceable = true
    prepend references = </Source>) {{}}
def Xform "Second" (instanceable = true
    prepend references = </Source>) {{}}
"#);
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let file = Path::new("native-instances.usda");
        let scene = Scene::read(file, source.as_bytes(), |_| anyhow::bail!("unexpected external layer"))?;
        let first = scene.ids["/First/Mesh"];
        let second = scene.ids["/Second/Mesh"];
        let prototype = scene.stage.prototype_path(first).context("expected a native instance proxy")?;
        assert_eq!(scene.stage.prototype_path(second).as_deref(), Some(prototype.as_str()));
        let asset = stage::lower(&scene, file, false, None)?;
        assert_eq!(asset.meshes().count(), usize::from(draws));

        let notices = warnings.snapshot();
        assert_eq!(notices.len(), 4, "{notices:?}");
        for path in ["/First/Mesh", "/Second/Mesh"] {
            for (code, field, reason) in [
                ("usd_import", "faceVertexIndices", "degenerate"),
                ("usd_subdivision", "subdivisionScheme", "unsupported"),
            ] {
                assert_eq!(notices.iter().filter(|notice| {
                    notice.code == code && notice.requested["file"] == json!(file)
                        && notice.requested["path"] == path
                        && notice.requested["field"] == field && notice.dropped.contains(reason)
                }).count(), 1, "{notices:?}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_bound_only_install_decodes_with_the_admitted_visual_binding() -> Result<()> {
    use crate::{DeviceMode, DeviceNeeds, InstallOptions, InstalledScene, NoopWork, Renderer};
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("bound.usda"), format!(r#"#usda 1.0
( metersPerUnit = 1 )
def Mesh "Surface" {{
    custom uniform int vork:subdivisionLevel = 2
    {SUBDIVISION_CUBE}
    int[] cornerIndices = [0]
    float[] cornerSharpnesses = [10]
}}
"#))?;
    let mut scene: vork_scene::Scene = vork_scene::v2::from_test_value(json!({
        "version": 2,
        "nodes": [
            {"type": "asset", "name": "bound", "file": "bound.usda"},
            {"type": "asset", "name": "also_bound", "file": "bound.usda"},
            {"type": "camera", "name": "camera"}
        ]
    }))?;
    scene.render.settings.object_grey = true;
    let r = pollster::block_on(Renderer::create(DeviceNeeds::ALL, DeviceMode::Noop(NoopWork::Compile)))?;
    // Keep the asset installation and animation registration live without
    // allocating solver GPU storage for this placement.
    let mut options = InstallOptions {
        gpu_color: false,
        readback: Default::default(),
        ..Default::default()
    };
    for placement in ["bound", "also_bound"] {
        options.admitted.soft_visuals.insert(placement.into(), BTreeMap::from([
            ("/Surface".into(), vork_std::sim::SoftVisual {
                geometry: "surface".into(), edges: BTreeMap::new(),
            }),
        ]));
    }
    let base = dir.path();
    let outputs = crate::compositor::output_plan(&r, &scene, base, &options)?;
    let effects = crate::plan::EffectPlan::for_scene(&scene);
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let mut timing = crate::timing::InstallStages::new(std::time::Instant::now(), "test install");
    InstalledScene::new(
        &r, scene, base, outputs, effects, false, false, &BTreeMap::new(),
        Some(false), &Default::default(), &options, &options.opened, &mut timing,
    )?;
    let messages = warnings.snapshot();
    let subdivision: Vec<_> = messages.iter().filter(|n| n.code == "usd_subdivision").collect();
    assert_eq!(subdivision.len(), 1, "{messages:?}");
    assert!(subdivision[0].dropped.contains("simulation-bound"), "{messages:?}");
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_subdivision_preserves_control_points_only_on_the_bound_occurrence() -> Result<()> {
    let source = format!(r#"#usda 1.0
( metersPerUnit = 1 )
class Xform "Model" {{
    def Mesh "Surface" {{
        custom uniform int vork:subdivisionLevel = 2
        {SUBDIVISION_CUBE}
    }}
}}
def Xform "Bound" (instanceable = true
                   prepend references = </Model>) {{}}
def Xform "Free" (instanceable = true
                  prepend references = </Model>) {{}}
"#);
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("bound.usda");
    std::fs::write(&path, source)?;
    let binding = crate::import::SoftVisuals::from([(
        String::from("/Bound/Surface"),
        vork_std::sim::SoftVisual { geometry: "surface".into(), edges: BTreeMap::new() },
    )]);
    let asset = crate::import::open_with_soft_visuals(&path, None, true, Some(&binding))?;
    let primitive = |path| asset.nodes().find(|n| n.name() == Some(path)).unwrap()
        .mesh().unwrap().primitives().next().unwrap();
    let bound = primitive("/Bound/Surface");
    let free = primitive("/Free/Surface");
    assert_eq!(bound.indices().unwrap().count(), 36);
    assert_eq!(bound.get(&gltf::Semantic::Positions).unwrap().count(), 8);
    assert_eq!(free.indices().unwrap().count(), 576);
    let extras: Value = serde_json::from_str(bound.extras().as_ref().unwrap().get())?;
    let ids = extras["source_points"].as_array().unwrap().iter()
        .map(|p| p.as_u64().unwrap()).collect::<std::collections::BTreeSet<_>>();
    assert_eq!(ids.into_iter().collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_empty_point_instance_prototype_is_bound_once() -> Result<()> {
    for (points, field) in [
        ("[(0, 0, 0), (1, 0, 0)]", "faceVertexIndices"),
        ("[]", "points"),
    ] {
        let source = format!(r#"#usda 1.0
def PointInstancer "Scatter" {{
    rel prototypes = [</Scatter/Mesh>]
    int[] protoIndices = [0, 0, 0]
    point3f[] positions = [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    def Mesh "Mesh" {{
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 1]
        point3f[] points = {points}
    }}
}}
"#);
        let file = Path::new("empty-prototype.usda");
        let scene = Scene::read(file, source.as_bytes(), |_| anyhow::bail!("unexpected external layer"))?;
        let prim = scene.ids["/Scatter/Mesh"];
        let placements = scene.stage.placements(scene.ids["/Scatter"])?;
        assert_eq!(placements.len(), 3);
        assert!(placements.iter().all(|p| p.prototype == 0 && p.visible != 0));
        let input = mesh::MeshInput {
            scene: &scene,
            file,
            conversion: glam::DMat4::IDENTITY,
            time: scene.stage.start_time(),
            rate: scene.stage.units()?.rate,
            animate: false,
        };
        scene.stage.set_time(input.time);
        let mut meshes = mesh::Meshes::default();
        let mut geometry = crate::import::geometry::Geometry::default();
        let mut shading = shading::Shading::default();
        let mut bind = || meshes.bind(&input, prim, "Mesh", &mut geometry, &HashMap::new(), &mut shading, &[], None, false);
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        assert!(bind()?.is_none());
        let checkpoint = crate::warnings::Checkpoint::current().unwrap();
        for _ in &placements[1..] {
            assert!(bind()?.is_none());
        }
        assert!(!checkpoint.emitted(), "repeated prototype binding submitted another warning");
        let notices = warnings.snapshot();
        assert_eq!(notices.len(), 1, "{notices:?}");
        assert_eq!(notices[0].requested["path"], "/Scatter/Mesh");
        assert_eq!(notices[0].requested["field"], field);
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_shared_mesh_array_failures_use_the_reported_instance_path() -> Result<()> {
    for (setting, field, fallback) in [
        (
            r#"uniform token subdivisionScheme = "none"
               string[] holeIndices.timeSamples = { 0: None, 1: ["bad"] }"#,
            "holeIndices",
            "Showing the stage-start pose",
        ),
        (
            r#"custom uniform int vork:subdivisionLevel = 2
               string[] creaseIndices = ["bad"]"#,
            "creaseIndices",
            "Showing the control cage",
        ),
    ] {
        let source = format!(r#"#usda 1.0
(startTimeCode = 0
 endTimeCode = 1)
class Xform "Source" {{
    def Mesh "Mesh" {{
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points.timeSamples = {{
            0: [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            1: [(0, 0, 0), (1, 0, 0), (0, 2, 0)]
        }}
        {setting}
    }}
}}
def Xform "First" (instanceable = true
    prepend references = </Source>) {{}}
def Xform "Second" (instanceable = true
    prepend references = </Source>) {{}}
"#);
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let asset = fixture("shared-read-failure.usda", source.as_bytes())?;
        assert_eq!(asset.meshes().count(), 1);
        let notices = warnings.snapshot();
        assert_eq!(notices.len(), 2, "{notices:?}");
        for (notice, path) in notices.iter().zip(["/First/Mesh", "/Second/Mesh"]) {
            assert_eq!(notice.requested["path"], path);
            assert!(notice.dropped.starts_with(fallback), "{notice:?}");
            assert!(notice.dropped.contains(&format!("read USD field {field}")), "{notice:?}");
            assert!(notice.dropped.contains("native USD array query failed"), "{notice:?}");
        }
        assert_eq!(notices[0].dropped, notices[1].dropped);
        assert!(!notices[0].dropped.contains("/First/Mesh"), "{notices:?}");
        assert!(!notices[0].dropped.contains("/Second/Mesh"), "{notices:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_missing_image_reports_its_opinion_layer_path() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("root.usda");
    let layer = temp.path().join("layers");
    std::fs::create_dir(&layer)?;
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    for name in ["missing image.png", "missing%literal.png"] {
        let source = include_str!("tests/diffuse_colorspace.usda")
            .replace("@color.exr@", &format!("@textures/{name}@"));
        std::fs::write(layer.join("mesh.usda"), source)?;
        let asset = open(&root, b"#usda 1.0\n(subLayers = [@layers/mesh.usda@])\n", None, false, None)?;
        let image = asset.images().next().unwrap();
        assert!(crate::materials::gltf_image_source(
            &image, &[], temp.path(), Path::new("."), &Default::default(), true,
        )?.is_none());
        assert_eq!(warnings.snapshot().last().unwrap().requested["file"], json!(layer.join("textures").join(name)));
    }
    assert_eq!(warnings.snapshot().len(), 2);
    Ok(())
}
