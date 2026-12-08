//! Rig export: native chains through evaluated ancestors and the imported
//! character writer through the common qualification and report path.
use super::*;

const CHAIN: &str = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
    "nodes":[{"name":"hip","children":[1]},{"name":"knee","translation":[1,0,0],"children":[2]},
    {"name":"foot","translation":[1,0,0]}]}"#;

struct Case(tempfile::TempDir);
impl Case {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("actor.gltf"), CHAIN).unwrap();
        Self(dir)
    }
    fn export(&self, scene: Value, root: &str) -> Export {
        let file = self.0.path().join("scene.json");
        std::fs::write(&file, serde_json::to_vec(&scene).unwrap()).unwrap();
        Export {
            scene: file,
            out: self.0.path().join("out.glb"),
            root: Some(root.to_owned()),
            ..Default::default()
        }
    }
}

fn report(export: &Export) -> Value {
    serde_json::from_slice(&std::fs::read(export.out.with_extension("export.json")).unwrap())
        .unwrap()
}

fn issue<'a>(report: &'a Value, code: &str) -> Option<&'a Value> {
    report["issues"].as_array().unwrap().iter().find(|i| i["code"] == code)
}

/// World matrix of a named node in a published asset, by ordinary matrix FK.
fn exported_world(path: &Path, name: &str) -> Result<Mat4> {
    fn walk(node: gltf::Node<'_>, parent: Mat4, name: &str) -> Option<Mat4> {
        let current = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if node.name() == Some(name) {
            return Some(current);
        }
        node.children().find_map(|child| walk(child, current, name))
    }
    let asset = import::open(path)?;
    let scene = asset.document.scenes().next().context("no scene")?;
    scene
        .nodes()
        .find_map(|root| walk(root, Mat4::IDENTITY, name))
        .with_context(|| format!("missing exported {name}"))
}

fn native_chain() -> Value {
    json!([{"name":"hip","children":[{"name":"knee","translation":[1,0,0],
        "children":[{"name":"foot","translation":[1,0,0]}]}]}])
}

#[test]
fn native_chain_reaches_its_goal_under_scaled_and_aimed_ancestors() -> Result<()> {
    let goal = Vec3::new(1., 1.2, 0.);
    let mounts = [
        ("scaled", json!({"name":"mount","scale":[2,1,1]})),
        (
            "rotated nonuniform",
            json!({"name":"mount","scale":[1,1.6,0.7],"rotation":{"euler":[0.3,0.2,0.1]}}),
        ),
        ("aimed", json!({"name":"mount","translation":[0.3,0,0],"target":"look"})),
    ];
    for (label, mut mount) in mounts {
        mount["children"] = native_chain();
        for time in [0., 1.] {
            let c = Case::new();
            let scene = json!({"version":2,"nodes":[
                {"name":"actor","children":[mount.clone()],
                 "rig":[{"ik":["hip","knee","foot"],"target":"mark","pole":"knee_mark"}]},
                {"name":"mark","translation":goal.to_array()},
                {"name":"knee_mark","translation":[0.5,3,0]},
                {"name":"look","translation":[0,0,-4]}],
                "animation":[{"tracks":[{"path":["nodes","look","translation"],
                    "keys":[[0,[0,0,-4]],[1,[3,1,-2]]]}]}]});
            let mut e = c.export(scene, "actor");
            e.at = Some(vork_time::Clock::from(time));
            e.run()?;
            let mount = exported_world(&e.out, "mount")?;
            // Precondition: the goal is inside the chain's reach in the mount's own space.
            assert!(mount.inverse().transform_point3(goal).length() < 1.95, "{label}");
            let tip = exported_world(&e.out, "foot")?.w_axis.truncate();
            assert!(tip.distance(goal) < 1e-4, "{label} at {time}: tip {tip}");
        }
    }
    Ok(())
}

#[test]
fn a_nested_owner_cannot_silently_replace_the_outer_solve() -> Result<()> {
    let c = Case::new();
    let scene = json!({"version":2,"nodes":[
        {"name":"actor","rig":[{"name":"outer","ik":["hip","knee","foot"],"target":"a"}],
         "children":[{"name":"inner","rig":[{"name":"inner","ik":["hip","knee","foot"],"target":"b"}],
            "children":native_chain()}]},
        {"name":"a","translation":[1,1,0]},
        {"name":"b","translation":[1,-1,0]}]});
    let e = c.export(scene, "actor");
    e.run()?;
    let tip = exported_world(&e.out, "foot")?.w_axis.truncate();
    assert!(tip.distance(Vec3::new(1., 1., 0.)) < 1e-4, "tip {tip}");
    Ok(())
}

#[test]
fn an_absent_goal_leaves_the_incoming_pose() -> Result<()> {
    let c = Case::new();
    let scene = json!({"version":2,"nodes":[
        {"name":"actor","children":native_chain(),
         "rig":[{"ik":["hip","knee","foot"],"target":"mark"}]},
        {"name":"mark","translation":[1,1,0],"active":[0,1]}],
        "animation":[{"tracks":[{"path":["nodes","mark","translation"],
            "keys":[[0,[1,1,0]],[1,[1,-1,0]]]}]}]});
    for (time, expected) in [(0.5, Vec3::X), (1.5, Vec3::X * 2.)] {
        let mut e = c.export(scene.clone(), "actor");
        e.at = Some(vork_time::Clock::from(time));
        e.run()?;
        let tip = exported_world(&e.out, "foot")?.w_axis.truncate();
        assert!(tip.distance(expected) < 1e-4, "at {time}: tip {tip}");
    }
    Ok(())
}

fn character(parent: Value) -> Value {
    let mut holder = parent;
    holder["name"] = json!("holder");
    holder["children"] = json!([{"type":"asset","name":"actor","file":"actor.gltf",
        "rig":[{"ik":["hip","knee","foot"],"target":"mark"}]}]);
    json!({"version":2,"nodes":[holder,{"name":"mark","translation":[1,1,0]}]})
}

#[test]
fn a_character_the_scene_hides_is_refused_through_the_common_report() -> Result<()> {
    let c = Case::new();
    let visible = c.export(character(json!({})), "actor");
    visible.run()?;
    assert!(visible.out.exists());
    let tip = exported_world(&visible.out, "foot")?.w_axis.truncate();
    assert!(tip.distance(Vec3::new(1., 1., 0.)) < 1e-4, "tip {tip}");
    for (field, value) in [("visible", json!(false)), ("is_holdout", json!(true))] {
        let c = Case::new();
        let mut parent = json!({});
        parent[field] = value;
        let e = c.export(character(parent), "actor");
        let error = e.run().unwrap_err();
        assert!(format!("{error:#}").contains("visibility"), "{field}: {error:#}");
        assert!(!e.out.exists(), "{field}");
        let report = report(&e);
        assert_eq!(report["status"], "failed");
        assert!(issue(&report, "visibility").is_some(), "{field}: {report}");
    }
    Ok(())
}

#[test]
fn sampled_character_motion_requires_the_resampling_acknowledgement() -> Result<()> {
    let c = Case::new();
    let mut scene = character(json!({}));
    scene["animation"] = json!([{"tracks":[{"path":["nodes","actor","nodes","knee","rotation"],
        "interpolation":"STEP",
        "keys":[[0,[0,0,0,1]],[0.5,[0,0,0.70710677,0.70710677]]]}]}]);
    scene["render"] = json!({"fps":4});
    let mut e = c.export(scene, "actor");
    e.frame_start = Some(0);
    e.frame_end = Some(3);
    let error = e.run().unwrap_err();
    assert!(format!("{error:#}").contains("animation_resampling"), "{error:#}");
    assert!(!e.out.exists());
    let refused = report(&e);
    assert_eq!(issue(&refused, "animation_resampling").unwrap()["acknowledged"], false);
    e.allow_losses.push("animation_resampling".into());
    e.run()?;
    assert!(e.out.exists());
    let published = report(&e);
    assert_eq!(published["status"], "complete");
    assert_eq!(issue(&published, "animation_resampling").unwrap()["acknowledged"], true);
    Ok(())
}

/// A sheared matrix-only local holding a mesh with one morph target, beside
/// an arm whose IK makes the asset a character.
const SHEARED_FACE: &str = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
    "nodes":[{"name":"Root","children":[1,2]},
    {"name":"Face","matrix":[1,0,0,0, 0.5,1,0,0, 0,0,1,0, 0,1,0,1],"mesh":0},
    {"name":"Arm","translation":[1,0,0],"children":[3]},{"name":"Hand","translation":[1,0,0],"children":[4]},
    {"name":"Tip","translation":[1,0,0]}],
    "meshes":[{"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1}]}],"weights":[0]}],
    "buffers":[{"byteLength":72,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"}],
    "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":36}],
    "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
    {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[0,0,1]}]}"#;

#[test]
fn an_exact_matrix_joint_keeps_its_morph_weights_in_stills_and_clips() -> Result<()> {
    // Audit 366-6: the exporter skipped an exact-matrix joint before writing
    // its sampled weights, then removed the source animations, so the face's
    // expression vanished from both a posed still and a baked clip.
    let c = Case::new();
    std::fs::write(c.0.path().join("face.gltf"), SHEARED_FACE)?;
    let scene = json!({"version":2,"render":{"fps":4},
        "nodes":[{"type":"asset","name":"actor","file":"face.gltf",
            "rig":[{"ik":["Arm","Hand","Tip"],"target":"mark"}]},
            {"name":"mark","translation":[2.5,0.5,0]}],
        "animation":[{"tracks":[{"path":["nodes","actor","nodes","Face","morph_weights","#0"],
            "keys":[[0,0],[1,1]]}]}]});
    let shear = Mat4::from_cols_array(&[1., 0., 0., 0., 0.5, 1., 0., 0., 0., 0., 1., 0., 0., 1., 0., 1.]);
    fn named<'a>(doc: &'a gltf::Document, name: &str) -> Result<gltf::Node<'a>> {
        doc.nodes().find(|n| n.name() == Some(name)).with_context(|| format!("missing {name}"))
    }

    let mut still = c.export(scene.clone(), "actor");
    still.at = Some(0.5f64.into());
    still.run()?;
    let (doc, _, _) = gltf::import(&still.out)?;
    let face = named(&doc, "Face")?;
    assert!(matches!(face.transform(), gltf::scene::Transform::Matrix { .. }), "still lost Face's matrix");
    assert!(exported_world(&still.out, "Face")?.abs_diff_eq(shear, 1e-6));
    let weights = face.weights().context("still dropped Face's weights")?;
    assert!((weights[0] - 0.5).abs() < 1e-5, "{weights:?}");

    let mut clip = c.export(scene, "actor");
    clip.frame_start = Some(0);
    clip.frame_end = Some(3);
    clip.allow_losses.push("animation_resampling".into());
    clip.run()?;
    let (doc, buffers, _) = gltf::import(&clip.out)?;
    let face = named(&doc, "Face")?;
    assert!(matches!(face.transform(), gltf::scene::Transform::Matrix { .. }), "clip lost Face's matrix");
    let animation = doc.animations().next().context("clip has no animation")?;
    // glTF animates no node with a matrix: the weights play on Face's mesh,
    // carried by an identity child in the same place.
    for channel in animation.channels() {
        let node = channel.target().node();
        assert!(matches!(node.transform(), gltf::scene::Transform::Decomposed { .. }), "channel targets matrix node {:?}", node.name());
    }
    let channel = animation
        .channels()
        .find(|c| c.target().property() == gltf::animation::Property::MorphTargetWeights)
        .context("clip dropped Face's weights")?;
    let carrier = channel.target().node();
    assert!(carrier.mesh().is_some() && face.children().any(|c| c.index() == carrier.index()));
    assert!(face.mesh().is_none());
    let carrier_name = carrier.name().context("unnamed carrier")?.to_owned();
    assert!(exported_world(&clip.out, &carrier_name)?.abs_diff_eq(shear, 1e-6));
    let gltf::animation::util::ReadOutputs::MorphTargetWeights(values) =
        channel.reader(|b| Some(&buffers[b.index()])).read_outputs().context("weights")?
    else {
        anyhow::bail!("weights channel has other outputs");
    };
    let values: Vec<f32> = values.into_f32().collect();
    for (got, want) in values.iter().zip([0., 0.25, 0.5, 0.75]) {
        assert!((got - want).abs() < 1e-5, "{values:?}");
    }
    assert_eq!(values.len(), 4);
    Ok(())
}

fn morph_scene(root: &str) -> Value {
    json!({"version":2,"render":{"fps":4},
        "nodes":[{"type":"asset","name":root,"file":"face.gltf",
            "rig":[{"ik":["Arm","Hand","Tip"],"target":"mark"}]},
            {"name":"mark","translation":[2.5,0.5,0]}]})
}

fn write_face(case: &Case, source: &Value) -> Result<()> {
    std::fs::write(case.0.path().join("face.gltf"), serde_json::to_vec(source)?)?;
    Ok(())
}

fn bake_morph_clip(export: &mut Export) -> Result<(gltf::Document, Vec<gltf::buffer::Data>)> {
    export.frame_start = Some(0);
    export.frame_end = Some(3);
    export.allow_losses.push("animation_resampling".into());
    export.run()?;
    let (doc, buffers, _) = gltf::import(&export.out)?;
    Ok((doc, buffers))
}

#[test]
fn component_tracks_keep_implicit_rest_weights_at_mesh_width() -> Result<()> {
    for (count, component, exact) in [(2, 0, true), (3, 1, false)] {
        let case = Case::new();
        let mut source: Value = serde_json::from_str(SHEARED_FACE)?;
        source["meshes"][0].as_object_mut().unwrap().remove("weights");
        source["meshes"][0]["primitives"][0]["targets"] =
            json!(vec![json!({"POSITION":1}); count]);
        if !exact {
            source["nodes"][1].as_object_mut().unwrap().remove("matrix");
        }
        write_face(&case, &source)?;
        let mut scene = morph_scene("actor");
        scene["animation"] = json!([{"tracks":[
            {"path":["nodes","actor","nodes","Face","morph_weights",format!("#{component}")],
             "keys":[[0,0],[1,1]]}
        ]}]);
        let weights = |value| {
            let mut key = vec![0.; count];
            key[component] = value;
            key
        };
        let mut export = case.export(scene, "actor");
        export.at = Some(0.5f64.into());
        export.run()?;
        let (still, _, _) = gltf::import(&export.out)?;
        assert_eq!(still.nodes().nth(1).unwrap().weights(), Some(weights(0.5).as_slice()));

        export.at = None;
        let (doc, buffers) = bake_morph_clip(&mut export)?;
        let channel = doc.animations().next().unwrap().channels()
            .find(|c| c.target().property() == gltf::animation::Property::MorphTargetWeights)
            .context("missing weights channel")?;
        assert_eq!(channel.target().node().weights(), Some(weights(0.).as_slice()));
        let gltf::animation::util::ReadOutputs::MorphTargetWeights(keys) =
            channel.reader(|b| Some(&buffers[b.index()])).read_outputs().context("weights")?
        else {
            anyhow::bail!("weights channel has other outputs");
        };
        assert_eq!(
            keys.into_f32().collect::<Vec<_>>(),
            [0., 0.25, 0.5, 0.75].into_iter().flat_map(weights).collect::<Vec<_>>(),
            "{count} targets, component {component}"
        );
    }
    Ok(())
}

#[test]
fn wide_morph_rows_export_as_one_scalar_accessor() -> Result<()> {
    for (frames, width) in [(10_000, 100), (2_000, 257)] {
        let case = Case::new();
        let mut source: Value = serde_json::from_str(SHEARED_FACE)?;
        source["meshes"][0].as_object_mut().unwrap().remove("weights");
        source["meshes"][0]["primitives"][0]["targets"] = json!(vec![json!({"POSITION":1}); width]);
        write_face(&case, &source)?;
        let mut clip = case.export(morph_scene("actor"), "actor");
        clip.frame_start = Some(0);
        clip.frame_end = Some(frames - 1);
        clip.allow_losses.push("animation_resampling".into());
        clip.run()?;
        let (doc, buffers, _) = gltf::import(&clip.out)?;
        let channel = doc.animations().next().unwrap().channels()
            .find(|c| c.target().property() == gltf::animation::Property::MorphTargetWeights)
            .context("missing weights channel")?;
        let output = channel.sampler().output();
        assert_eq!(output.dimensions(), gltf::accessor::Dimensions::Scalar);
        assert_eq!(output.count(), frames as usize * width);
        let gltf::animation::util::ReadOutputs::MorphTargetWeights(values) =
            channel.reader(|b| Some(&buffers[b.index()])).read_outputs().context("weights")?
        else {
            anyhow::bail!("weights channel has other outputs");
        };
        assert!(values.into_f32().all(|weight| weight == 0.));
    }
    Ok(())
}

#[test]
fn instancing_follows_each_mesh_to_its_morph_carrier() -> Result<()> {
    const INSTANCING: &str = "EXT_mesh_gpu_instancing";
    const UNRELATED: &str = "VORK_test_node";
    let case = Case::new();
    let mut source: Value = serde_json::from_str(SHEARED_FACE)?;
    source["extensionsUsed"] = json!([INSTANCING, UNRELATED]);
    source["nodes"][1]["extensions"] = json!({
        INSTANCING: {"attributes":{"TRANSLATION":0}}, UNRELATED: {"value":42}
    });
    source["nodes"].as_array_mut().unwrap().push(json!({
        "name":"FlatFace","mesh":0,"matrix":[0,0,0,0, 0,1,0,0, 0,0,1,0, 0,2,0,1],
        "extensions":{INSTANCING:{"attributes":{"TRANSLATION":1}}}
    }));
    source["nodes"][0]["children"].as_array_mut().unwrap().push(json!(5));
    write_face(&case, &source)?;
    let (doc, _) = bake_morph_clip(&mut case.export(morph_scene("actor"), "actor"))?;
    for (joint, accessor) in [(1, 0), (5, 1)] {
        let parent = doc.nodes().nth(joint).unwrap();
        assert!(parent.mesh().is_none());
        assert!(parent.extension_value(INSTANCING).is_none());
        assert_eq!(parent.extension_value(UNRELATED), (joint == 1).then_some(&json!({"value":42})));
        let carrier = parent.children().next().context("missing carrier")?;
        assert_eq!(carrier.mesh().map(|m| m.index()), Some(0));
        assert_eq!(
            carrier.extension_value(INSTANCING),
            Some(&json!({"attributes":{"TRANSLATION":accessor}}))
        );
        assert!(carrier.extension_value(UNRELATED).is_none());
        assert!(doc.animations().next().unwrap().channels().any(|c|
            c.target().node().index() == carrier.index()
                && c.target().property() == gltf::animation::Property::MorphTargetWeights
        ));
    }
    Ok(())
}

#[test]
fn carrier_names_use_joint_indices_and_avoid_occupied_names() -> Result<()> {
    for (face, preferred) in [(Some("Face"), "Face mesh 1"), (None, " mesh 1")] {
        let case = Case::new();
        let mut source: Value = serde_json::from_str(SHEARED_FACE)?;
        let nodes = source["nodes"].as_array_mut().unwrap();
        if face.is_none() {
            nodes[1].as_object_mut().unwrap().remove("name");
        }
        let second = nodes[1].clone();
        nodes.push(second);
        nodes.push(json!({"name":format!("{preferred}_")}));
        nodes[0]["children"].as_array_mut().unwrap().extend([json!(5), json!(6)]);
        write_face(&case, &source)?;
        // The wrapper and a source node occupy the first two names for joint 1.
        let (doc, _) = bake_morph_clip(&mut case.export(morph_scene(preferred), preferred))?;
        assert_eq!(
            doc.nodes().nth(1).unwrap().children().next().unwrap().name(),
            Some(format!("{preferred}__").as_str())
        );
        assert_eq!(
            doc.nodes().nth(5).unwrap().children().next().unwrap().name(),
            Some(format!("{} mesh 5", face.unwrap_or("")).as_str())
        );
    }
    Ok(())
}

#[test]
#[cfg(vork_private_tests)] // export-example-private: reads private walk examples and glTF assets
fn selected_characters_bake_their_own_clips_without_an_ik_rig() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    for (scene, root) in [("fox-walk.json", "fox"), ("humanoid-walk.json", "walker")] {
        let mut export = Export {
            scene: examples.join(scene),
            out: dir.path().join(format!("{root}.glb")),
            root: Some(root.into()),
            frame_start: Some(0),
            frame_end: Some(23),
            ..Default::default()
        };
        let error = export.run().unwrap_err();
        assert!(format!("{error:#}").contains("animation_resampling"), "{root}: {error:#}");
        assert!(!export.out.exists());
        export.allow_losses.push("animation_resampling".into());
        export.run()?;
        let clip = import::open(&export.out)?;
        let blob = clip.blob.as_deref().unwrap();
        assert_eq!(clip.skins().len(), 1);
        assert_eq!(clip.meshes().len(), 1);
        assert_eq!(clip.animations().len(), 1);
        let animation = clip.animations().next().unwrap();
        let times = animation.channels().next().unwrap()
            .reader(|_| Some(blob)).read_inputs().unwrap().collect::<Vec<_>>();
        assert_eq!(times.len(), 24);
        assert_eq!(times[0], 0.);

        // A snapshot at the end of the range should carry the same joint pose.
        let fps: vork_scene::Time = serde_json::from_value(report(&export)["fps"].clone())?;
        export.frame_start = None;
        export.frame_end = None;
        export.at = Some(format!("{}/{}", 23 * fps.denominator(), fps.numerator()).parse()?);
        export.out = dir.path().join(format!("{root}-snapshot.glb"));
        export.run()?;
        let snapshot = import::open(&export.out)?;
        assert_eq!(snapshot.animations().len(), 0);
        let mut moving_joints = 0;
        let joints = clip.skins().next().unwrap().joints().map(|joint| joint.index()).collect::<BTreeSet<_>>();
        for channel in animation.channels() {
            let index = channel.target().node().index();
            if !joints.contains(&index) {
                continue;
            }
            let reader = channel.reader(|_| Some(blob));
            let gltf::animation::util::ReadOutputs::Rotations(values) = reader.read_outputs().unwrap() else {
                continue;
            };
            let keys = values.into_f32().map(glam::Quat::from_array).collect::<Vec<_>>();
            assert_eq!(keys.len(), times.len());
            if keys.iter().skip(1).any(|key| key.dot(keys[0]).abs() < 0.9999) {
                moving_joints += 1;
            }
            let (_, expected, _) = snapshot.nodes().nth(index).unwrap().transform().decomposed();
            assert!(keys.last().unwrap().dot(glam::Quat::from_array(expected)).abs() > 0.99999);
        }
        assert!(moving_joints > 0, "{root} exports a static pose instead of its clip");
    }
    Ok(())
}

#[test]
#[cfg(vork_private_tests)] // export-example-private: reads private walk examples and glTF assets
fn character_visibility_is_qualified_on_the_exported_mesh_at_each_sample() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    for (example, root, target, mesh) in [
        ("fox-walk.json", "fox", "fox", "fox"),
        ("humanoid-walk.json", "walker", "Armature", "Cesium_Man"),
    ] {
        let mut scene: Value = serde_json::from_slice(&std::fs::read(examples.join(example))?)?;
        let actor = scene["nodes"].as_array_mut().unwrap().iter_mut()
            .find(|node| node["name"] == root).unwrap();
        actor["file"] = json!(examples.join(actor["file"].as_str().unwrap()));
        scene["animation"].as_array_mut().unwrap().push(json!({"tracks":[{
            "path":["nodes",root,"nodes",target,"visible"], "interpolation":"STEP",
            "keys":[[0,true],["1/4",false],["3/4",true]]
        }]}));
        scene["render"]["fps"] = json!(4);

        let path = dir.path().join(example);
        std::fs::write(&path, serde_json::to_vec(&scene)?)?;
        let mut export = Export {
            scene: path,
            out: dir.path().join(format!("{root}-visible.glb")),
            root: Some(root.into()),
            at: Some("1/8".parse()?),
            allow_losses: vec!["animation_resampling".into()],
            ..Default::default()
        };
        export.run()?;
        assert!(export.out.exists());

        export.out = dir.path().join(format!("{root}-hidden.glb"));
        export.at = Some("3/8".parse()?);
        for clip in [false, true] {
            if clip {
                export.at = None;
                export.frame_start = Some(0);
                export.frame_end = Some(3);
            }
            let error = export.run().unwrap_err();
            assert!(!export.out.exists(), "{root} clip={clip}");
            let receipt = report(&export);
            assert_eq!(receipt["status"], "failed");
            let visibility = issue(&receipt, "visibility")
                .unwrap_or_else(|| panic!("{root} clip={clip}: {error:#}"));
            assert_eq!(visibility["source"], format!("{root}/{mesh}"));
            assert_eq!(visibility["severity"], "error");
            assert_eq!(receipt["issues"].as_array().unwrap().iter()
                .filter(|i| i["code"] == "visibility").count(), 1);
        }
    }
    Ok(())
}

#[test]
#[cfg(vork_private_tests)] // export-example-private: reads private Fox.glb asset
fn character_report_records_exact_clock_and_resolved_input_identity() -> Result<()> {
    let c = Case::new();
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let asset = c.0.path().join("Fox.glb");
    let mut bytes = std::fs::read(examples.join("assets/Fox.glb"))?;
    std::fs::write(&asset, &bytes)?;
    let mut export = c.export(json!({
        "version":2,
        "nodes":[{"type":"asset","name":"fox","file":"Fox.glb"}],
        "animation":[{"clip":{"target":"fox","name":"Walk"}}]
    }), "fox");
    export.at = Some("7/12".parse()?);
    let first = export.run()?;
    assert_eq!(first, report(&export));
    assert_eq!(first["source_clock"], "7/12");
    assert_eq!(first["time"], json!(export.at.as_ref().unwrap().as_f32()));
    assert_eq!(first["selection"]["root"], "fox");
    assert_eq!(first["counts"]["skins"], 1);
    assert_eq!(first["target"]["specification"], "glTF 2.0");
    assert_eq!(first["counts"]["animations"], 0);

    export.at = Some("5/12".parse()?);
    let second = export.run()?;
    assert_eq!(second["source_clock"], "5/12");
    assert_ne!(first["time"], second["time"]);
    assert_eq!(first["source_hash"], second["source_hash"]);

    // Change a joint name in place, keeping its clip channels' node indices.
    let name = b"b_Hip_01";
    let start = bytes.windows(name.len()).position(|value| value == name).unwrap();
    bytes[start..start + name.len()].copy_from_slice(b"b_Hip_02");
    std::fs::write(&asset, bytes)?;
    let changed = export.run()?;
    assert_ne!(second["source_hash"], changed["source_hash"]);
    assert_eq!(second["time"], changed["time"]);
    assert!(import::open(&export.out)?.nodes().any(|node| node.name() == Some("b_Hip_02")));
    Ok(())
}

#[test]
fn character_clip_embeds_retained_texture_sources() -> Result<()> {
    let case = Case::new();
    let dir = case.0.path();
    let blue = include_bytes!("../../tests/fixtures/alternate-images/blue.avif");
    std::fs::write(dir.join("blue.avif"), blue)?;
    image::RgbImage::from_pixel(1, 1, image::Rgb([220, 30, 30])).save(dir.join("red.png"))?;
    let mut source: Value = serde_json::from_str(SHEARED_FACE)?;
    source["extensionsUsed"] = json!(["EXT_texture_webp", "EXT_texture_avif", "KHR_texture_transform", "VRMC_vrm"]);
    source["extensionsRequired"] = json!(["KHR_texture_transform"]);
    source["extensions"] = json!({"VRMC_vrm":{"meta":{"thumbnailImage":1}}});
    source["images"] = json!([{"uri":"missing.webp"},{"uri":"red.png"},{"uri":"blue.avif"}]);
    source["textures"] = json!([
        {"source":1,"extensions":{"EXT_texture_webp":{"source":0},"EXT_texture_avif":{"source":2}}},
        {"source":1,"extensions":{"EXT_texture_webp":{"source":2}}}
    ]);
    source["materials"] = json!([{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}]);
    source["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] =
        json!({"KHR_texture_transform":{"offset":[0.5,0.0]}});
    source["meshes"][0]["primitives"][0]["material"] = json!(0);
    source["nodes"][1].as_object_mut().unwrap().remove("matrix");
    // The time grid and morph values both use [0.0, 1.0].
    source["buffers"].as_array_mut().unwrap().push(json!({
        "byteLength":8,"uri":"data:application/octet-stream;base64,AAAAAAAAgD8="}));
    source["bufferViews"]
        .as_array_mut()
        .unwrap()
        .push(json!({"buffer":1,"byteLength":8}));
    source["accessors"].as_array_mut().unwrap().push(json!({
        "bufferView":2,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}));
    source["animations"] = json!([{"name":"Smile","samplers":[{"input":2,"output":2}],
        "channels":[{"sampler":0,"target":{"node":1,"path":"weights"}}]}]);
    write_face(&case, &source)?;
    let mut scene = morph_scene("actor");
    scene["animation"] = json!([{"clip":{"target":"actor","name":"Smile"}}]);
    let mut export = case.export(scene, "actor");
    export.frame_start = Some(0);
    export.frame_end = Some(3);
    export.allow_losses.push("animation_resampling".into());
    export.run()?;
    for name in ["face.gltf", "red.png", "blue.avif"] {
        std::fs::remove_file(dir.join(name))?;
    }
    crate::fuzz::gltf(&export.out)?;
    let gltf::Gltf { document, blob } = gltf::Gltf::open(&export.out)?;
    let buffers = import::buffers(&document, None, blob)?;
    let textures: Vec<_> = document.textures().collect();
    assert!(
        textures
            .iter()
            .all(|t| t.source().index() == 0 && t.extension_value("EXT_texture_webp").is_none())
    );
    assert_eq!(
        document.extensions_used().collect::<BTreeSet<_>>(),
        BTreeSet::from(["EXT_texture_avif", "KHR_texture_transform", "VRMC_vrm"])
    );
    assert_eq!(document.extensions_required().collect::<Vec<_>>(), ["KHR_texture_transform"]);
    assert_eq!(
        document.extension_value("VRMC_vrm").unwrap()["meta"]["thumbnailImage"],
        0
    );
    assert_eq!(
        textures[0].extension_value("EXT_texture_avif").unwrap()["source"],
        1
    );
    let images: Vec<_> = document.images().collect();
    assert_eq!(images.len(), 2);
    let bytes = |i: usize| crate::materials::encoded_image(&images[i], &buffers, None);
    assert_eq!(
        image::load_from_memory(&bytes(0)?.0)?.to_rgb8().as_raw(),
        &[220, 30, 30]
    );
    assert_eq!(bytes(1)?.0.as_ref(), blue.as_slice());
    let channel = document
        .animations()
        .flat_map(|a| a.channels())
        .find(|c| c.target().property() == gltf::animation::Property::MorphTargetWeights)
        .unwrap();
    let gltf::animation::util::ReadOutputs::MorphTargetWeights(values) = channel
        .reader(|b| Some(&buffers[b.index()]))
        .read_outputs()
        .unwrap()
    else {
        unreachable!()
    };
    assert_eq!(values.into_f32().collect::<Vec<_>>(), [0., 0.25, 0.5, 0.75]);
    Ok(())
}

#[test]
fn character_export_preserves_images_referenced_by_opaque_extensions() -> Result<()> {
    let case = Case::new();
    let dir = case.0.path();
    for (name, pixel) in [("red.png", [220, 30, 30]), ("thumb.png", [30, 220, 30])] {
        image::RgbImage::from_pixel(1, 1, image::Rgb(pixel)).save(dir.join(name))?;
    }
    let mut source: Value = serde_json::from_str(SHEARED_FACE)?;
    source["extensionsUsed"] = json!(["EXT_texture_webp", "VENDOR_preview"]);
    source["extensions"] = json!({"VENDOR_preview": {"previewImage": 0}});
    source["images"] = json!([{"uri":"thumb.png"}, {"uri":"red.png"}]);
    source["textures"] = json!([{"source":1,"extensions":{"EXT_texture_webp":{"source":0}}}]);
    write_face(&case, &source)?;
    let export = case.export(morph_scene("actor"), "actor");
    export.run()?;
    let (doc, _, images) = gltf::import(&export.out)?;
    assert_eq!(
        doc.extension_value("VENDOR_preview").unwrap()["previewImage"],
        0
    );
    assert_eq!(images[0].pixels, [30, 220, 30]);
    assert_eq!(doc.textures().next().unwrap().source().index(), 1);
    assert_eq!(images[1].pixels, [220, 30, 30]);
    std::fs::remove_file(dir.join("thumb.png"))?;
    assert!(export.run().is_err());
    Ok(())
}
