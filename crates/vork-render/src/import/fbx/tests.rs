use super::*;

fn triangle(up: i32, front: i32, sign: i32, vertices: &str, polygon: &str) -> String {
    format!(
        r#"; FBX 7.4.0 project file
FBXHeaderExtension: {{ FBXHeaderVersion: 1003
 FBXVersion: 7400
}}
GlobalSettings: {{
 Properties70: {{
 P: "UpAxis","int","","",{up}
 P: "UpAxisSign","int","","",1
 P: "FrontAxis","int","","",{front}
 P: "FrontAxisSign","int","","",1
 P: "CoordAxis","int","","",0
 P: "CoordAxisSign","int","","",{sign}
 P: "UnitScaleFactor","double","","",1
 }}
}}
Objects: {{
 Model: 10,"Model::A/%#","Null" {{ }}
 Model: 73,"Model::Part","Mesh" {{ }}
 Model: 91,"Model::Part","Mesh" {{ }}
 Geometry: 42,"Geometry::Mesh","Mesh" {{
 Vertices: *9 {{ a: {vertices} }}
 PolygonVertexIndex: *3 {{ a: {polygon} }}
 }}
}}
Connections: {{
 C: "OO",10,0
 C: "OO",73,10
 C: "OO",91,10
 C: "OO",42,73
 C: "OO",42,91
}}
"#
    )
}

#[test]
fn fbx_scene_target_uses_source_id() -> Result<()> {
    let file = triangle(1, 2, 1, "0,0,0,100,0,0,0,100,0", "0,1,-3");
    let doc = open(file.as_bytes(), Path::new("triangle.fbx"))?.document;
    let index = crate::import::identity::nodes(&doc, true)?.resolve("#73")?;
    assert_ne!(index, 73);
    crate::import::identity::assert_scene_target(&doc, true, "actor/#73", index)
}

#[test]
fn centimetres_axes_mirror_and_source_ids() -> Result<()> {
    for (up, front, sign, vertices, polygon) in [
        (1, 2, 1, "0,0,0,100,0,0,0,100,0", "0,1,-3"),
        (1, 2, -1, "0,0,0,-100,0,0,0,100,0", "0,2,-2"),
        (2, 1, 1, "0,0,0,100,0,0,0,0,100", "0,2,-2"),
    ] {
        let file = triangle(up, front, sign, vertices, polygon);
        let asset = open(file.as_bytes(), Path::new("triangle.fbx"))?;
        let doc = &asset.document;
        let names: Vec<_> = doc.nodes().filter_map(|n| n.name()).collect();
        assert!(
            names.contains(&"/A%2F%25%23/Part#73") && names.contains(&"/A%2F%25%23/Part#91"),
            "{names:?}"
        );
        let ids = crate::import::identity::nodes(doc, true)?;
        assert_eq!(ids.resolve("#73")?, ids.resolve("Part#73")?);
        let ambiguity = ids.resolve("Part").unwrap_err().to_string();
        assert!(ambiguity.contains("#73") && ambiguity.contains("#91"));
        assert_eq!(doc.meshes().len(), 1);
        let root = doc.scenes().next().unwrap().nodes().next().unwrap();
        let child = root.children().next().unwrap();
        let world = glam::Mat4::from_cols_array_2d(&root.transform().matrix())
            * glam::Mat4::from_cols_array_2d(&child.transform().matrix());
        let mesh = child.mesh().unwrap();
        let primitive = mesh.primitives().next().unwrap();
        let reader = primitive.reader(|_| asset.blob.as_deref());
        let positions: Vec<_> = reader
            .read_positions()
            .unwrap()
            .map(|v| world.transform_point3(v.into()))
            .collect();
        for expected in [glam::Vec3::ZERO, glam::Vec3::X, glam::Vec3::Y] {
            assert!(
                positions.iter().any(|p| p.abs_diff_eq(expected, 1e-5)),
                "{positions:?}"
            );
        }
        let face_normal = (positions[1] - positions[0])
            .cross(positions[2] - positions[0])
            .normalize();
        let vertex_normal = world
            .inverse()
            .transpose()
            .transform_vector3(reader.read_normals().unwrap().next().unwrap().into())
            .normalize();
        assert!(face_normal.dot(vertex_normal) > 0.999);
    }
    Ok(())
}

#[test]
fn legacy_sockets_preserve_colour_coverage_and_highlight_width() -> Result<()> {
    let fixture = triangle(1, 2, 1, "0,0,0,100,0,0,0,100,0", "0,1,-3");
    for (model, specular) in [("lambert", 0.), ("phong", 0.4)] {
        let material = format!(
            r#"
 Material: 975,"Material::Finish","" {{
  Version: 102
  ShadingModel: "{model}"
  Properties70: {{
   P: "DiffuseColor","Color","","A",0.2,0.4,0.6
   P: "DiffuseFactor","Number","","A",0.5
   P: "SpecularFactor","Number","","A",0.4
   P: "ShininessExponent","Number","","A",30
   P: "TransparentColor","Color","","A",0.5,0.5,0.5
   P: "TransparencyFactor","Number","","A",0.5
  }}
 }}
"#
        );
        let file = fixture
            .replace("Objects: {", &format!("Objects: {{{material}"))
            .replace("Connections: {", "Connections: {\n C: \"OO\",975,73");
        let doc = open(file.as_bytes(), Path::new("surface.fbx"))?.document;
        let surface = doc.materials().next().unwrap();
        assert_eq!(surface.name(), Some("/Materials/Finish"));
        let pbr = surface.pbr_metallic_roughness();
        let base = pbr.base_color_factor();
        for (actual, expected) in base.into_iter().zip([0.1, 0.2, 0.3, 0.75]) {
            assert!((actual - expected).abs() < 1e-6);
        }
        let roughness = if model == "phong" { 0.5 } else { 1. };
        assert!((pbr.roughness_factor() - roughness).abs() < 1e-6);
        assert!(
            surface
                .extension_value("KHR_materials_transmission")
                .is_none()
        );
        let extension = surface.extension_value("KHR_materials_specular").unwrap();
        assert!((extension["specularFactor"].as_f64().unwrap() - specular).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn one_node_keeps_both_mesh_connections() -> Result<()> {
    let file = triangle(1, 2, 1, "0,0,0,100,0,0,0,100,0", "0,1,-3")
        .replace(
            "Objects: {",
            r#"Objects: {
 Geometry: 43,"Geometry::Offset","Mesh" {
 Vertices: *9 { a: 300,0,0,400,0,0,300,100,0 }
 PolygonVertexIndex: *3 { a: 0,1,-3 }
 }"#,
        )
        .replace("Connections: {", "Connections: {\n C: \"OO\",43,73");
    let asset = open(file.as_bytes(), Path::new("two.fbx"))?;
    let node = asset
        .nodes()
        .find(|n| n.name().is_some_and(|s| s.ends_with("#73")))
        .unwrap();
    let ranges: Vec<_> = node
        .mesh()
        .unwrap()
        .primitives()
        .map(|p| p.bounding_box())
        .collect();
    assert_eq!(ranges.len(), 2);
    let extent = ranges
        .iter()
        .map(|b| b.max[0])
        .fold(f32::NEG_INFINITY, f32::max)
        - ranges
            .iter()
            .map(|b| b.min[0])
            .fold(f32::INFINITY, f32::min);
    assert!(extent > 3.9);
    Ok(())
}

#[test]
fn authored_corner_color_and_tangent_survive_lowering() -> Result<()> {
    let file = triangle(1, 2, 1, "0,0,0,100,0,0,0,100,0", "0,1,-3").replace(
        " Vertices:",
        r#"
 LayerElementColor: 0 {
 MappingInformationType: "ByPolygonVertex"
 ReferenceInformationType: "Direct"
 Colors: *12 { a: 1,0,0,1,0,1,0,1,0,0,1,0.5 }
 }
 LayerElementTangent: 0 {
 MappingInformationType: "ByPolygonVertex"
 ReferenceInformationType: "Direct"
 Tangents: *9 { a: 0,1,1,0,1,1,0,1,1 }
 }
 LayerElementBinormal: 0 {
 MappingInformationType: "ByPolygonVertex"
 ReferenceInformationType: "Direct"
 Binormals: *9 { a: -1,0,0,-1,0,0,-1,0,0 }
 }
 LayerElementUV: 0 {
 MappingInformationType: "ByPolygonVertex"
 ReferenceInformationType: "Direct"
 UV: *6 { a: 0,0,1,0,0,1 }
 }
 Layer: 0 {
 LayerElement: { Type: "LayerElementColor"
 TypedIndex: 0 }
 LayerElement: { Type: "LayerElementTangent"
 TypedIndex: 0 }
 LayerElement: { Type: "LayerElementBinormal"
 TypedIndex: 0 }
 LayerElement: { Type: "LayerElementUV"
 TypedIndex: 0 }
 }
 Vertices:"#,
    );
    let asset = open(file.as_bytes(), Path::new("paint.fbx"))?;
    let primitive = asset.meshes().next().unwrap().primitives().next().unwrap();
    let reader = primitive.reader(|_| asset.blob.as_deref());
    let colors: Vec<_> = reader
        .read_colors(0)
        .expect("COLOR_0")
        .into_rgba_f32()
        .collect();
    assert!(colors.contains(&[0., 0., 1., 0.5]));
    for tangent in reader.read_tangents().expect("TANGENT") {
        assert_eq!(tangent, [0., 1., 0., -1.]);
    }
    Ok(())
}

fn paint_fixture() -> String {
    triangle(1, 2, 1, "0,0,0,100,0,0,0,100,0", "0,1,-3")
        .replace(
            "Objects: {",
            r#"Objects: {
 Material: 101,"Material::Paint","" {
 ShadingModel: "lambert"
 }
 Texture: 102,"Texture::Paint","" {
 Type: "TextureVideoClip"
 RelativeFilename: "paint.png"
 FileName: "paint.png"
 }
 "#,
        )
        .replace(
            "Connections: {",
            r#"Connections: {
 C: "OO",101,73
 C: "OP",102,101,"DiffuseColor""#,
        )
}

#[test]
fn missing_external_texture_is_a_dependency() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("paint.fbx");
    let file = paint_fixture().replace(
        " Vertices:",
        r#"
 LayerElementUV: 0 {
 MappingInformationType: "ByPolygonVertex"
 ReferenceInformationType: "Direct"
 UV: *6 { a: 0,0,1,0,0,1 }
 }
 Layer: 0 {
 LayerElement: { Type: "LayerElementUV"
 TypedIndex: 0 }
 }
 Vertices:"#,
    );
    std::fs::write(&path, file)?;
    let inspect =
        || super::super::validate_file(crate::import::ImageUse::Render, &path, directory.path(), |p| std::fs::File::open(p));
    let texture = directory.path().join("paint.png");
    std::fs::write(&texture, [])?;
    assert!(
        inspect()?.optional_images.contains(&texture),
        "readable baseline"
    );
    std::fs::remove_file(&texture)?;
    assert!(
        inspect()?.optional_images.contains(&texture),
        "missing sidecar must remain observable"
    );
    std::fs::create_dir(&texture)?;
    assert!(inspect()?.optional_images.contains(&texture));
    let diagnostic = format!(
        "{:#}",
        open(&std::fs::read(&path)?, &path)
            .err()
            .context("a sampled directory must fail")?
    );
    assert!(
        diagnostic.contains("paint.png") && diagnostic.contains("regular file"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn audit158_unused_bad_image_does_not_block_dependency_admission() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("paint.fbx");
    let texture = directory.path().join("paint.png");
    std::fs::create_dir(&texture)?;
    let file = include_str!("../../../../vork-cli/tests/fixtures/ask-asset/paint.fbx");
    for unused in [
        file.replace("102,101,\"DiffuseColor\"", "102,101,\"AmbientColor\""),
        file.replace(" C: \"OO\",101,10", "")
            .replace(" C: \"OO\",101,11", ""),
    ] {
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        std::fs::write(&path, &unused)?;
        let dependencies =
            super::super::validate_file(crate::import::ImageUse::Render, &path, directory.path(), |path| std::fs::File::open(path))?;
        assert!(dependencies.optional_images.contains(&texture));
        assert_eq!(open(unused.as_bytes(), &path)?.images().len(), 0);
        assert!(warnings.snapshot().iter().any(|warning| {
            warning.code == "fbx_import" && warning.dropped.contains("paint.png")
        }));
    }
    let error = open(file.as_bytes(), &path)
        .err()
        .context("a sampled directory must fail")?;
    assert!(format!("{error:#}").contains("paint.png"));
    Ok(())
}

#[test]
fn shared_surface_keeps_map_on_mesh_with_uvs() -> Result<()> {
    let directory = tempfile::tempdir()?;
    std::fs::write(directory.path().join("paint.png"), [])?;
    let file = paint_fixture()
        .replace(
            " FileName:",
            r#"
 Properties70: {
 P: "UVSet","KString","","","Paint"
 }
 FileName:"#,
        )
        .replace(
            " Vertices:",
            r#"
 LayerElementUV: 0 {
 Name: "Paint"
 MappingInformationType: "ByPolygonVertex"
 ReferenceInformationType: "Direct"
 UV: *6 { a: 0,0,1,0,0,1 }
 }
 Layer: 0 {
 LayerElement: { Type: "LayerElementUV"
 TypedIndex: 0 }
 }
 Vertices:"#,
        )
        .replace(
            " C: \"OO\",42,91",
            r#" C: "OO",43,91
 C: "OO",101,91"#,
        )
        .replace(
            "Objects: {",
            r#"Objects: {
 Geometry: 43,"Geometry::Bare","Mesh" {
 Vertices: *9 { a: 300,0,0,400,0,0,300,100,0 }
 PolygonVertexIndex: *3 { a: 0,1,-3 }
 }"#,
        );
    let asset = open(file.as_bytes(), &directory.path().join("paint.fbx"))?;
    for (id, textured) in [("#73", true), ("#91", false)] {
        let node = asset
            .nodes()
            .find(|n| n.name().is_some_and(|s| s.ends_with(id)))
            .unwrap();
        let primitive = node.mesh().unwrap().primitives().next().unwrap();
        assert_eq!(
            primitive
                .material()
                .pbr_metallic_roughness()
                .base_color_texture()
                .is_some(),
            textured,
            "{id}"
        );
    }
    Ok(())
}

fn take_fixture(begin: i64, moving: bool) -> String {
    let ticks = 46_186_158_000;
    let stack = format!(
        r#"Objects: {{
 AnimationStack: 110,"AnimStack::Hold","" {{
 Properties70: {{
 P: "LocalStart","KTime","Time","",{}
 P: "LocalStop","KTime","Time","",{}
 }}
 }}
 AnimationLayer: 111,"AnimLayer::Base","" {{ }}"#,
        begin * ticks,
        (begin + 2) * ticks
    );
    let text = triangle(1, 2, 1, "0,0,0,100,0,0,0,100,0", "0,1,-3")
        .replace("Objects: {", &stack)
        .replace("Connections: {", "Connections: {\n C: \"OO\",111,110");
    if !moving {
        return text;
    }
    let curve = format!(
        r#"Objects: {{
 AnimationCurveNode: 112,"AnimCurveNode::T","" {{ Properties70: {{
 P: "d|X","Number","","A",0
 }} }}
 AnimationCurve: 113,"AnimCurve::X","" {{
 KeyTime: *2 {{ a: {},{} }}
 KeyValueFloat: *2 {{ a: 0,100 }}
 KeyAttrFlags: *1 {{ a: 4 }}
 KeyAttrDataFloat: *4 {{ a: 0,0,0,0 }}
 KeyAttrRefCount: *1 {{ a: 2 }}
 }}"#,
        begin * ticks,
        (begin + 2) * ticks
    );
    text.replace("Objects: {", &curve).replace(
        "Connections: {",
        r#"Connections: {
 C: "OO",112,111
 C: "OP",112,10,"Lcl Translation"
 C: "OP",113,112,"d|X""#,
    )
}

#[test]
fn audit158_oversized_take_keeps_its_clip_index() -> Result<()> {
    let oversized = take_fixture(0, true)
        .replace("Hold", "Oversized")
        .replace("92372316000", "1847446320000000");
    let valid = take_fixture(0, true);
    // Insert the oversized stack's objects and connections with distinct IDs.
    let objects = oversized
        .split_once("Objects: {")
        .unwrap()
        .1
        .split_once(" Model: 10,")
        .unwrap()
        .0;
    let connections = oversized
        .split_once("Connections: {")
        .unwrap()
        .1
        .split_once(" C: \"OO\",10,0")
        .unwrap()
        .0;
    let new_ids = |text: &str| {
        text.replace("110", "210")
            .replace("111", "211")
            .replace("112", "212")
            .replace("113", "213")
    };
    let file = valid
        .replacen("Objects: {", &format!("Objects: {{{}", new_ids(objects)), 1)
        .replacen(
            "Connections: {",
            &format!("Connections: {{{}", new_ids(connections)),
            1,
        );
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = open(file.as_bytes(), Path::new("takes.fbx"))?;
    assert!(warnings.snapshot().iter().any(|warning| {
        warning.requested["path"] == "Oversized"
            && warning.dropped.contains("oversized animation stack")
    }));
    let clips: Vec<_> = asset
        .animations()
        .map(|clip| (clip.name(), clip.channels().count()))
        .collect();
    assert_eq!(clips.len(), 2, "{clips:?}");
    assert_eq!(clips[0], (Some("Oversized"), 0));
    assert_eq!(clips[1].0, Some("Hold"));
    assert!(clips[1].1 > 0);

    let buffers = crate::import::buffers(&asset.document, None, asset.blob)?;
    for (selection, expected_x) in [
        (json!({}), 0.),
        (json!({"index":1}), 0.5),
        (json!({"name":"Hold"}), 0.5),
    ] {
        let mut clip = selection;
        clip["target"] = json!("actor");
        let (actor, _) = crate::animation::actor(
            &asset.document,
            &buffers,
            json!({"animation":[{"clip":clip}]}),
            &mut Default::default(),
        )?;
        for (time, expected) in [(1., expected_x), (0.25, expected_x / 4.), (1., expected_x)] {
            let actual = actor.pose(time).worlds[0].w_axis.x;
            assert!((actual.abs() - expected).abs() < 1e-5, "{actual} at {time}");
        }
    }
    Ok(())
}

#[test]
fn take_times_are_local_to_the_clip() -> Result<()> {
    for begin in [-10, 10] {
        let asset = open(take_fixture(begin, true).as_bytes(), Path::new("move.fbx"))?;
        let clip = asset.document.animations().next().unwrap();
        let channel = clip
            .channels()
            .find(|c| c.target().property() == gltf::animation::Property::Translation)
            .unwrap();
        let reader = channel.reader(|_| asset.blob.as_deref());
        let gltf::animation::util::ReadOutputs::Translations(values) =
            reader.read_outputs().unwrap()
        else {
            unreachable!()
        };
        let at_one = reader
            .read_inputs()
            .unwrap()
            .zip(values)
            .find(|(t, _)| (*t - 1.).abs() < 1e-5)
            .unwrap();
        assert!((at_one.1[0].abs() - 0.5).abs() < 1e-5, "{at_one:?}");
        let sampler = channel.sampler();
        assert_eq!(sampler.input().min(), Some(json!([0.])));
        assert_eq!(sampler.input().max(), Some(json!([2.])));
    }
    Ok(())
}

#[test]
fn empty_take_has_no_pose_channels() -> Result<()> {
    let file = tempfile::tempdir()?;
    let path = file.path().join("hold.fbx");
    std::fs::write(&path, take_fixture(0, false))?;
    let asset = crate::import::open(&path)?;
    let clip = asset.document.animations().next().unwrap();
    assert_eq!(clip.channels().count(), 0);
    for name in ["A/%#", "Unrelated"] {
        let target = json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":name,"translation":[3,2,1]}]});
        let (doc, buffers, _) = gltf::import_slice(serde_json::to_vec(&target)?)?;
        let (actor, _) = crate::animation::actor(
            &doc,
            &buffers,
            json!({"animation":[{"loop":true,"clip":{"target":"actor","file":path,"name":"Hold"}}]}),
            &mut Default::default(),
        )?;
        for t in [0., 1., 2.5] {
            assert!(actor.pose(t).worlds[0].abs_diff_eq(
                glam::Mat4::from_translation(glam::Vec3::new(3., 2., 1.)),
                1e-6
            ));
        }
    }
    Ok(())
}

fn shape_quad_fixture(smooth: bool, scale: &str) -> String {
    triangle(1, 2, 1, "0,0,0,100,0,0,100,100,0,0,100,0", "0,1,2,-4")
        .replace("Vertices: *9", "Vertices: *12")
        .replace("PolygonVertexIndex: *3", "PolygonVertexIndex: *4")
        .replace(
            "Vertices: *12",
            &format!(
                "Smoothness: {}\n RenderDivisionLevels: 1\n Vertices: *12",
                if smooth { 2 } else { 0 }
            ),
        )
        .replace(
            "Model::Part\",\"Mesh\" { }",
            &format!(
                r#"Model::Part","Mesh" {{ Properties70: {{
 P: "GeometricScaling","Vector3D","Vector","",{scale}
 }} }}"#
            ),
        )
        .replace(
            "Objects: {",
            r#"Objects: {
 Deformer: 101,"Deformer::Shape","BlendShape" { }
 Deformer: 102,"SubDeformer::Lift","BlendShapeChannel" { FullWeights: *1 { a: 100 } }
 Geometry: 103,"Geometry::Lift","Shape" {
 Indexes: *1 { a: 0 }
 Vertices: *3 { a: 0,0,100 }
 Normals: *3 { a: 1,0,0 }
 }
 Deformer: 104,"Deformer::Skin","Skin" { }
 Deformer: 105,"SubDeformer::Bone","Cluster" {
 Indexes: *4 { a: 0,1,2,3 }
 Weights: *4 { a: 1,1,1,1 }
 }
 Model: 106,"Model::Bone","LimbNode" { }"#,
        )
        .replace(
            "Connections: {",
            r#"Connections: {
 C: "OO",101,42
 C: "OO",102,101
 C: "OO",103,102
 C: "OO",104,42
 C: "OO",105,104
 C: "OO",106,105
 C: "OO",106,0"#,
        )
}

fn shape_quad(smooth: bool, scale: &str) -> Result<gltf::Gltf> {
    open(
        shape_quad_fixture(smooth, scale).as_bytes(),
        Path::new("quad.fbx"),
    )
}

#[test]
fn audit158_shared_deformed_attachments_have_stable_addresses() -> Result<()> {
    let file = shape_quad_fixture(false, "1,1,1")
        .replace(
            "Objects: {",
            r#"Objects: {
 Geometry: 43,"Geometry::Primary","Mesh" {
 Vertices: *9 { a: 300,0,0,400,0,0,300,100,0 }
 PolygonVertexIndex: *3 { a: 0,1,-3 }
 }"#,
        )
        .replace(
            " C: \"OO\",42,91",
            " C: \"OO\",42,91\n C: \"OO\",43,73\n C: \"OO\",43,91",
        );
    let reordered = file
        .replace(" Model: 73,", " Model: -1,")
        .replace(" Model: 91,", " Model: 73,")
        .replace(" Model: -1,", " Model: 91,");
    let addresses = |file: &str| -> Result<(Vec<String>, Vec<usize>)> {
        let doc = open(file.as_bytes(), Path::new("instances.fbx"))?.document;
        let ids = crate::import::identity::nodes(&doc, true)?;
        let names = crate::import::identity::scene_names(&doc, true, "actor")?;
        let mut addresses = Vec::new();
        let mut indices = Vec::new();
        for owner_id in ["#73", "#91"] {
            let owner = doc.nodes().nth(ids.resolve(owner_id)?).unwrap();
            let extra = owner
                .children()
                .next()
                .context("missing extra attachment")?;
            assert!(extra.skin().is_some());
            let address = &names[extra.index()];
            assert_eq!(ids.resolve(extra.name().unwrap())?, extra.index());
            addresses.push(address.clone());
            indices.push(extra.index());
        }
        assert_ne!(addresses[0], addresses[1]);
        for address in &addresses {
            let index = ids.resolve(address.strip_prefix("actor/").unwrap())?;
            crate::import::identity::assert_scene_target(&doc, true, address, index)?;
        }
        Ok((addresses, indices))
    };
    let (original, original_indices) = addresses(&file)?;
    let (reordered, reordered_indices) = addresses(&reordered)?;
    assert_eq!(original, reordered);
    assert_ne!(original_indices, reordered_indices);

    let only_one_extra = file.replace(" C: \"OO\",43,91", "");
    let doc = open(only_one_extra.as_bytes(), Path::new("instances.fbx"))?.document;
    let ids = crate::import::identity::nodes(&doc, true)?;
    let extra = doc.nodes().nth(ids.resolve("#42")?).unwrap();
    assert_eq!(
        crate::import::identity::clip_node_name(extra.name(), true).as_deref(),
        Some("Mesh")
    );
    Ok(())
}

#[test]
fn subdivision_preserves_skin_and_sparse_shape() -> Result<()> {
    let asset = shape_quad(true, "1,1,1")?;
    let mesh = asset.document.meshes().next().unwrap();
    let primitive = mesh.primitives().next().unwrap();
    let reader = primitive.reader(|_| asset.blob.as_deref());
    let buffers = crate::import::buffers(&asset.document, None, asset.blob.clone())?;
    let node = asset.document.nodes().find(|n| n.skin().is_some()).unwrap();
    let skin = node.skin().unwrap();
    let joint = skin.joints().next().unwrap();
    let (actor, _) = crate::animation::actor(
        &asset.document,
        &buffers,
        json!({"animation":[{"tracks":[{"path":["nodes","actor","nodes",joint.name().unwrap(),"translation"],"keys":[[0,[0,0,0]],[1,[0,1,0]]]}]}]}),
        &mut Default::default(),
    )?;
    let matrices = |time| actor.matrices(&actor.pose(time), node.index(), Some(skin.index()));
    let rest = matrices(0.);
    let moved = matrices(1.);
    let influences = reader
        .read_joints(0)
        .unwrap()
        .into_u16()
        .zip(reader.read_weights(0).unwrap().into_f32());
    let (delta, _, _) = reader.read_morph_targets().next().unwrap();
    let mut centre = false;
    let mut edge = false;
    for ((p, d), (j, w)) in reader
        .read_positions()
        .unwrap()
        .zip(delta.unwrap())
        .zip(influences)
    {
        let position = glam::Vec3::from_array(p) + glam::Vec3::from_array(d);
        let displacement: glam::Vec3 = j
            .into_iter()
            .zip(w)
            .map(|(i, weight)| {
                (moved[i as usize].transform_point3(position)
                    - rest[i as usize].transform_point3(position))
                    * weight
            })
            .sum();
        assert!(
            displacement.abs_diff_eq(glam::Vec3::Y, 1e-5),
            "{displacement:?}"
        );
        if (p[0] - 0.5).abs() < 1e-5 && (p[1] - 0.5).abs() < 1e-5 {
            assert!((d[2].abs() - 0.25).abs() < 1e-5);
            centre = true;
        }
        if (p[0] - 0.5).abs() < 1e-5 && p[1].abs() < 1e-5 {
            assert!((d[2].abs() - 0.5).abs() < 1e-5);
            edge = true;
        }
    }
    assert!(centre && edge);
    Ok(())
}

#[test]
fn morph_normal_preserves_transverse_component_under_scale() -> Result<()> {
    for (scale, expected) in [("1,1,1", 1.), ("2,2,2", 1.), ("2,1,4", 2.)] {
        let asset = shape_quad(false, scale)?;
        let mesh = asset.document.meshes().next().unwrap();
        let primitive = mesh.primitives().next().unwrap();
        let reader = primitive.reader(|_| asset.blob.as_deref());
        let (_, normals, _) = reader.read_morph_targets().next().unwrap();
        let x = normals.unwrap().map(|v| v[0].abs()).fold(0., f32::max);
        assert!((x - expected).abs() < 1e-5, "{scale} produced {x}");
    }
    Ok(())
}

/// A below A, which stretches X; B drops A's scale (InheritType Rrs), so its
/// local after A's emitted world is a stretch then a turn. B sits `distance`
/// source units from A.
fn compensated(distance: &str) -> String {
    triangle(1, 2, 1, "0,0,0,100,0,0,0,100,0", "0,1,-3")
        .replace(
            r#" Model: 10,"Model::A/%#","Null" { }"#,
            &format!(
                r#" Model: 10,"Model::A/%#","Null" {{ Properties70: {{
 P: "Lcl Scaling","Lcl Scaling","","A",2,1,1
 }} }}
 Model: 11,"Model::B","Null" {{ Properties70: {{
 P: "InheritType","enum","","",2
 P: "Lcl Rotation","Lcl Rotation","","A",0,0,45
 P: "Lcl Translation","Lcl Translation","","A",{distance},0,0
 }} }}"#
            ),
        )
        .replace(" C: \"OO\",73,10\n", " C: \"OO\",11,10\n C: \"OO\",73,11\n")
}

#[test]
fn a_joint_that_drops_its_parents_scale_keeps_its_sheared_local_exactly() -> Result<()> {
    // Rig transforms, import boundary: B's stretch-then-turn local is no
    // translation, rotation and scale. The importer carries that local as a
    // matrix: B's world stays the source's rigid frame instead of a silently
    // decomposed one. Audit 366-9: at 1e9 source units (1e7 m) from A the
    // comparison once took its tolerance from the translation, passed a unit
    // linear error and reinstated A's stretch on B.
    for distance in ["10", "1000000000"] {
        b_keeps_its_rigid_frame(&compensated(distance)).with_context(|| format!("B at {distance}"))?;
    }
    Ok(())
}

fn b_keeps_its_rigid_frame(file: &str) -> Result<()> {
    let asset = open(file.as_bytes(), Path::new("inherit.fbx"))?;
    let doc = &asset.document;
    let b = doc.nodes().find(|n| n.name().is_some_and(|name| name.ends_with("/B"))).context("node B")?;
    assert!(matches!(b.transform(), gltf::scene::Transform::Matrix { .. }), "B lost its shear to channels");
    let mut world = glam::Mat4::from_cols_array_2d(&b.transform().matrix());
    let mut node = b.index();
    while let Some(parent) = doc.nodes().find(|n| n.children().any(|c| c.index() == node)) {
        world = glam::Mat4::from_cols_array_2d(&parent.transform().matrix()) * world;
        node = parent.index();
    }
    // The source's B is rigid (unit conversion is uniform): equal column
    // lengths, perpendicular columns.
    let linear = glam::Mat3::from_mat4(world);
    let lengths = [linear.x_axis.length(), linear.y_axis.length(), linear.z_axis.length()];
    assert!((lengths[0] - lengths[1]).abs() < 1e-5 * lengths[0] && (lengths[0] - lengths[2]).abs() < 1e-5 * lengths[0], "{linear}");
    assert!(linear.x_axis.dot(linear.y_axis).abs() < 1e-5 * lengths[0] * lengths[0], "{linear}");
    // Binding and playback carry the same matrix exactly.
    let imported = crate::animation::fk::gltf_local(&b);
    assert!(imported.exact.is_some());
    Ok(())
}

#[test]
fn animating_only_morph_weights_keeps_a_sheared_mesh_node_exact() -> Result<()> {
    // Audit 366-7: the mesh node Part drops A's stretch (InheritType Rrs) and
    // turns, so its rest local is a matrix. A take that animates only its
    // blend-shape weight moves vertices, never the node: the matrix stays
    // and the weights channel plays on it.
    let ticks = 46_186_158_000_i64;
    let file = triangle(1, 2, 1, "0,0,0,100,0,0,0,100,0", "0,1,-3")
        .replace(
            r#" Model: 10,"Model::A/%#","Null" { }"#,
            r#" Model: 10,"Model::A/%#","Null" { Properties70: {
 P: "Lcl Scaling","Lcl Scaling","","A",2,1,1
 } }"#,
        )
        .replace(
            r#" Model: 73,"Model::Part","Mesh" { }"#,
            r#" Model: 73,"Model::Part","Mesh" { Properties70: {
 P: "InheritType","enum","","",2
 P: "Lcl Rotation","Lcl Rotation","","A",0,0,45
 } }"#,
        )
        .replace(" C: \"OO\",91,10\n", "")
        .replace(" C: \"OO\",42,91\n", "")
        .replace(
            "Objects: {",
            &format!(
                r#"Objects: {{
 Deformer: 101,"Deformer::Shape","BlendShape" {{ }}
 Deformer: 102,"SubDeformer::Lift","BlendShapeChannel" {{ FullWeights: *1 {{ a: 100 }} }}
 Geometry: 103,"Geometry::Lift","Shape" {{
 Indexes: *1 {{ a: 0 }}
 Vertices: *3 {{ a: 0,0,100 }}
 }}
 AnimationStack: 110,"AnimStack::Smile","" {{ Properties70: {{
 P: "LocalStart","KTime","Time","",0
 P: "LocalStop","KTime","Time","",{stop}
 }} }}
 AnimationLayer: 111,"AnimLayer::Base","" {{ }}
 AnimationCurveNode: 112,"AnimCurveNode::DeformPercent","" {{ Properties70: {{
 P: "d|DeformPercent","Number","","A",0
 }} }}
 AnimationCurve: 113,"AnimCurve::","" {{
 KeyTime: *2 {{ a: 0,{stop} }}
 KeyValueFloat: *2 {{ a: 0,100 }}
 KeyAttrFlags: *1 {{ a: 4 }}
 KeyAttrDataFloat: *4 {{ a: 0,0,0,0 }}
 KeyAttrRefCount: *1 {{ a: 2 }}
 }}"#,
                stop = 2 * ticks
            ),
        )
        .replace(
            "Connections: {",
            r#"Connections: {
 C: "OO",101,42
 C: "OO",102,101
 C: "OO",103,102
 C: "OO",111,110
 C: "OO",112,111
 C: "OP",112,102,"DeformPercent"
 C: "OP",113,112,"d|DeformPercent""#,
        );
    let asset = open(file.as_bytes(), Path::new("smile.fbx"))?;
    let doc = &asset.document;
    let part = doc.nodes().find(|n| n.mesh().is_some()).context("mesh node")?;
    let animation = doc.animations().next().context("take")?;
    let paths: Vec<_> = animation
        .channels()
        .filter(|c| c.target().node().index() == part.index())
        .map(|c| c.target().property())
        .collect();
    assert_eq!(paths, [gltf::animation::Property::MorphTargetWeights]);
    let gltf::scene::Transform::Matrix { matrix } = part.transform() else {
        anyhow::bail!("animating weights replaced Part's sheared matrix with channels");
    };
    let linear = glam::Mat3::from_mat4(glam::Mat4::from_cols_array_2d(&matrix));
    assert!(linear.x_axis.dot(linear.y_axis).abs() > 0.1, "Part's local is not sheared: {linear}");
    assert!(crate::animation::fk::gltf_local(&part).exact.is_some());
    Ok(())
}

fn subdiv_quad_fixture(levels: i64, empty: bool) -> String {
    let geometry = if empty {
        format!(
            r#"  Geometry: 42,"Geometry::Empty","Mesh" {{
    Smoothness: 2
    RenderDivisionLevels: {levels}
  }}"#
        )
    } else {
        format!(
            r#"  Geometry: 42,"Geometry::Quad","Mesh" {{
    Smoothness: 2
    RenderDivisionLevels: {levels}
    Vertices: *12 {{ a: 0,0,0,100,0,0,100,100,0,0,100,0 }}
    PolygonVertexIndex: *4 {{ a: 0,1,2,-4 }}
  }}"#
        )
    };
    format!(
        r#"; FBX 7.4.0 project file
Objects: {{
{geometry}
  Model: 73,"Model::Part","Mesh" {{ }}
}}
Connections: {{
  C: "OO",42,73
  C: "OO",73,0
}}
"#
    )
}

#[test]
fn oversized_subdivision_falls_back_to_control_cage_with_warning() -> Result<()> {
    // Issue #5713: level 12 on a single quad, overflow levels, and negative
    // levels (which ufbx reads into u32) must fall back to the control cage
    // within bounded time and memory instead of hanging or exhausting RAM.
    for levels in [12_i64, 100, -1] {
        let file = subdiv_quad_fixture(levels, false);
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let asset = open(file.as_bytes(), Path::new("subdiv.fbx"))?;
        let primitive = asset
            .document
            .meshes()
            .next()
            .context("quad mesh")?
            .primitives()
            .next()
            .context("quad primitive")?;
        assert_eq!(
            primitive.indices().context("quad indices")?.count(),
            6,
            "level {levels} should fall back to the 2-triangle control cage"
        );
        assert!(
            warnings.snapshot().iter().any(|warning| {
                warning.code == "fbx_import"
                    && warning.requested["field"] == "subdivision"
                    && warning.dropped.contains("control cage")
            }),
            "level {levels} should warn about falling back to the control cage"
        );
    }

    // An empty mesh with a huge level must not spin inside ufbx's level loop.
    let empty = subdiv_quad_fixture(i64::from(i32::MAX), true);
    let asset = open(empty.as_bytes(), Path::new("empty_subdiv.fbx"))?;
    assert_eq!(asset.document.meshes().count(), 0);

    // A normal subdivision level still refines the quad into 16 quads (32 triangles).
    let valid = subdiv_quad_fixture(2, false);
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = open(valid.as_bytes(), Path::new("valid_subdiv.fbx"))?;
    let primitive = asset
        .document
        .meshes()
        .next()
        .context("refined mesh")?
        .primitives()
        .next()
        .context("refined primitive")?;
    assert_eq!(primitive.indices().context("refined indices")?.count(), 96);
    assert!(
        !warnings
            .snapshot()
            .iter()
            .any(|warning| warning.requested["field"] == "subdivision"),
        "valid subdivision should not emit a fallback warning"
    );
    Ok(())
}

#[test]
fn subdivision_allocator_and_budget_limits_bound_memory_and_accumulate() -> Result<()> {
    // Exercise both the ufbx allocator memory_limit path (past the O(1) floor
    // check, including a skinned mesh with materials) and cumulative budget
    // charging across multiple subdivided meshes.
    let skinned = shape_quad_fixture(true, "1,1,1").replace(
        "RenderDivisionLevels: 1",
        "RenderDivisionLevels: 4",
    );
    let scene = load(skinned.as_bytes(), Path::new("skinned.fbx"), false, false)?;
    let mesh = &scene.meshes[0];
    let (temp_min, result_min) = subdivide_floor(mesh, mesh.subdivision_render_levels)
        .map_err(anyhow::Error::msg)?;
    let floor = temp_min.max(result_min);

    // A budget just above the topological floor passes the pre-check but trips
    // ufbx's own temp/result allocator limit cleanly without crashing.
    let tight = Budget::new(floor + 1);
    let err = subdivide_mesh(mesh, &tight)
        .err()
        .context("tight budget should fail inside ufbx")?;
    assert!(err.contains("memory limit"), "expected ufbx MemoryLimit, got: {err}");

    // A budget that fits one subdivision retains its actual result_memory_used
    // and rejects a second subdivision once remaining headroom is exhausted.
    let generous = Budget::new(8 << 20);
    let (first, _reservation) = subdivide_mesh(mesh, &generous).map_err(anyhow::Error::msg)?;
    let result_info = first
        .subdivision_result
        .as_ref()
        .context("subdivision result metadata")?;
    let used = result_info.result_memory_used;
    let peak = used.max(result_info.temp_memory_used);
    assert!(used > 0);
    assert_eq!(generous.available(), (8 << 20) - used);

    // Give enough room for one subdivision (plus slack for chunk rounding),
    // then verify repeated subdivisions cannot exceed the shared budget.
    let shared = Budget::new(peak.saturating_add(used / 2).saturating_add(64 << 10));
    let mut held = Vec::new();
    held.push(subdivide_mesh(mesh, &shared).map_err(anyhow::Error::msg)?);
    let mut exhausted = false;
    for _ in 0..8 {
        match subdivide_mesh(mesh, &shared) {
            Ok(item) => held.push(item),
            Err(_) => {
                exhausted = true;
                break;
            }
        }
    }
    assert!(exhausted, "shared subdivision budget must bound repeated meshes");
    Ok(())
}

#[test]
fn fbx_load_enforces_allocator_memory_limit() -> Result<()> {
    let file = subdiv_quad_fixture(1, false);
    let err = load_with_limit(file.as_bytes(), Path::new("tiny.fbx"), false, false, 64)
        .err()
        .context("tiny load limit should fail")?;
    assert!(
        err.to_string().contains("memory limit"),
        "expected ufbx load MemoryLimit error, got: {err:#}"
    );
    assert_eq!(load_memory_limit(1024, 0), None);
    assert_eq!(load_memory_limit(1024, 1), None);
    assert_eq!(load_memory_limit(1024, 1 << 40), Some(LOAD_MEMORY_FLOOR));
    assert_eq!(
        load_memory_limit(32 << 20, 1 << 40),
        Some((32usize << 20) * LOAD_MEMORY_SCALE)
    );
    assert_eq!(load_memory_limit(32 << 20, 128 << 20), Some(64 << 20));
    Ok(())
}

#[test]
fn smooth_mesh_with_non_polygon_faces_does_not_abort_or_fabricate_quads() -> Result<()> {
    // Issue #5871: a smooth mesh with only point or line faces used to abort
    // inside ufbx's ufbxi_finalize_mesh assertion (stale num_*_faces copied
    // from the source mesh). Non-polygon-only meshes skip subdivision cleanly
    // and mixed meshes fall back to the control cage while omitting point/line
    // faces.
    let point_repro = br#"Objects:{Geometry: 42,"","Mesh"{ Smoothness: 2
RenderDivisionLevels:1 Vertices: *1{ a:0,0,0,0,0,0,10,1,0,0,0,0 }
 PolygonVertexIndex:-4 }
Model:73,"rt","" }Connections: {C: "OO",42,73"#;

    // Direct ufbx::subdivide_mesh must also not abort on point-face-only meshes.
    let scene = load(point_repro, Path::new("point_repro.fbx"), false, false)?;
    assert_eq!(scene.meshes[0].num_point_faces, 1);
    assert_eq!(scene.meshes[0].num_triangles, 0);
    let subdivided = ufbx::subdivide_mesh(
        &scene.meshes[0],
        1,
        ufbx::SubdivideOpts {
            temp_allocator: allocator_opts(1 << 20),
            result_allocator: allocator_opts(1 << 20),
            ..Default::default()
        },
    )
    .map_err(|e| anyhow::anyhow!("direct ufbx::subdivide_mesh failed: {e:?}"))?;
    assert_eq!(subdivided.num_empty_faces, 0);
    assert_eq!(subdivided.num_point_faces, 0);
    assert_eq!(subdivided.num_line_faces, 0);
    assert_eq!(subdivided.max_face_triangles, 2);

    // Full FBX lowering omits point-only and line-only smooth meshes cleanly.
    let line_only = r#"; FBX 7.4.0 project file
Objects: {
  Geometry: 42,"Geometry::Line","Mesh" {
    Smoothness: 2
    RenderDivisionLevels: 1
    Vertices: *6 { a: 0,0,0,100,0,0 }
    PolygonVertexIndex: *2 { a: 0,-2 }
  }
  Model: 73,"Model::Line","Mesh" { }
}
Connections: {
  C: "OO",42,73
  C: "OO",73,0
}
"#;
    for (name, bytes) in [
        ("point_repro.fbx", point_repro.as_slice()),
        ("line_only.fbx", line_only.as_bytes()),
    ] {
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let asset = open(bytes, Path::new(name))?;
        assert_eq!(
            asset.document.meshes().count(),
            0,
            "{name} should omit point/line faces instead of fabricating quads"
        );
        let snapshot = warnings.snapshot();
        assert!(
            snapshot.iter().any(|w| w.code == "fbx_import" && w.requested["field"] == "mesh faces"),
            "{name} should warn about omitting point/line faces"
        );
        assert!(
            !snapshot.iter().any(|w| w.requested["field"] == "subdivision"),
            "{name} has no polygon faces and should not emit a control-cage fallback warning"
        );
    }

    // Mixed smooth meshes (valid quad plus a stray point or line face) must
    // fall back to the control cage, keeping only the quad's 2 triangles.
    for (name, indices) in [
        ("mixed_point.fbx", "0,1,2,-4,-1"),
        ("mixed_line.fbx", "0,1,2,-4,0,-2"),
    ] {
        let count = indices.split(',').count();
        let mixed = format!(
            r#"; FBX 7.4.0 project file
Objects: {{
  Geometry: 42,"Geometry::Mixed","Mesh" {{
    Smoothness: 2
    RenderDivisionLevels: 1
    Vertices: *12 {{ a: 0,0,0,100,0,0,100,100,0,0,100,0 }}
    PolygonVertexIndex: *{count} {{ a: {indices} }}
  }}
  Model: 73,"Model::Mixed","Mesh" {{ }}
}}
Connections: {{
  C: "OO",42,73
  C: "OO",73,0
}}
"#
        );
        let mixed_scene = load(mixed.as_bytes(), Path::new(name), false, false)?;
        let err = subdivide_mesh(&mixed_scene.meshes[0], &Budget::new(1 << 20))
            .err()
            .context("mixed non-polygon mesh should refuse subdivision")?;
        assert!(
            err.contains("non-polygon faces"),
            "{name} should explain non-polygon fallback, got: {err}"
        );
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let asset = open(mixed.as_bytes(), Path::new(name))?;
        let primitive = asset
            .document
            .meshes()
            .next()
            .context("mixed control cage mesh")?
            .primitives()
            .next()
            .context("mixed control cage primitive")?;
        assert_eq!(
            primitive.indices().context("mixed indices")?.count(),
            6,
            "{name} should fall back to the 2-triangle quad control cage and omit point/line faces"
        );
        assert!(
            warnings.snapshot().iter().any(|w| {
                w.code == "fbx_import" && w.requested["field"] == "mesh faces"
            }),
            "{name} should warn about omitting point/line faces"
        );
    }
    Ok(())
}
