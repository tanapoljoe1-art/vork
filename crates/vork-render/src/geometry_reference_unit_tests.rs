mod skin_curve_tests {
    use super::*;
    #[test]
    fn positive_root_influences_require_a_resolved_joint() {
        let joints = [0,99,99,99,1,7,0,0];
        let weights = [1_f32,0.,0.,0.,0.5,0.5,0.,0.].map(f32::to_bits);
        for (size, expected) in [(0,"strand 0 references joint 0"),(2,"strand 1 references joint 7")] {
            let message = validate_strand_joints("fur","body",size,&joints,&weights).unwrap_err().to_string();
            assert!(message.contains(expected) && message.contains(&format!("palette size {size}")));
        }
        validate_strand_joints("fur","body",8,&joints,&weights).unwrap();
    }
}

#[test]
fn checkpoints_keep_collider_key_data_and_the_shared_loop_clock() -> Result<()> {
    use serde_json::json;
    use vork_scene::v2;

    let mut source = json!({
        "version": 2,
        "buffers": {
            "sample": {"type": "f32", "data": [0]},
            "points": {"type": "vec3", "data": [[0,0,0], [1,0,0], [0,1,0]]},
            "body_times": {"type": "f32", "data": [0,1]},
            "body_values": {"type": "vec3", "data": [[0,0,0], [1,0,0]]},
            "camera_times": {"type": "f32", "data": [0,2]},
            "camera_values": {"type": "vec3", "data": [[0,0,4], [0,0,5]]}
        },
        "geometry": {"surface": {"attributes": {"POSITION": "points"}}},
        "materials": {
            "mat": {},
            "sample": {"program": "sample", "inputs": {
                "sample": {"buffer": "sample"}, "body": {"geometry": "body"}
            }}
        },
        "programs": {"sample": {"schedule": "simulation", "dispatch": 1,
            "source": "struct Inputs { Geometry body; }; void compute(ComputeContext c, Inputs i) { sample_store(0,0.); }"}},
        "simulation": {"t0": 0, "dt": "1/8", "seed": 0, "state": ["sample"],
                       "init": ["sample"], "steps": ["sample"]},
        "nodes": [
            {"type": "mesh", "name": "body", "geometry": "surface", "materials": ["mat"]},
            {"type": "camera", "name": "camera", "translation": [0,0,4]}
        ],
        "animation": [{"loop": true, "tracks": [
            {"path": ["nodes", "body", "translation"],
             "keys": {"times": "body_times", "values": "body_values"}},
            {"path": ["nodes", "camera", "translation"],
             "keys": {"times": "camera_times", "values": "camera_values"}}
        ]}]
    });
    let scene = v2::from_test_value(source.clone())?;
    let dependencies = rows(&scene);
    assert!(dependencies.contains("body_times"));
    assert!(dependencies.contains("body_values"));
    assert!(dependencies.contains("camera_times"));
    assert!(!dependencies.contains("camera_values"));

    source["animation"][0]["tracks"][1]["keys"] = json!([[0,[0,0,4]], [2,[0,0,5]]]);
    let before = lineage(&v2::from_test_value(source.clone())?).unwrap();
    source["animation"][0]["tracks"][1]["keys"][1][0] = json!(3);
    assert_ne!(lineage(&v2::from_test_value(source.clone())?), Some(before));

    source["animation"][0]["loop"] = json!(false);
    let before = lineage(&v2::from_test_value(source.clone())?).unwrap();
    source["animation"][0]["tracks"][1]["keys"][1][0] = json!(4);
    assert_eq!(lineage(&v2::from_test_value(source)?), Some(before));
    Ok(())
}
