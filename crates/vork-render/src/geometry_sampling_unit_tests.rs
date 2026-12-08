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
    };
    let frame = reference.frame(&sampled, &worlds);
    assert_eq!(frame.columns[3], [43.0, 0.0, 0.0]);
    assert_eq!(frame.translation_residual, [0.0; 3]);
    Ok(())
}
