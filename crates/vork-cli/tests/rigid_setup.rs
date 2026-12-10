mod support;

use serde_json::{Value, json};
use std::{
    io::Write,
    process::{Command, Stdio},
};

fn build(mut scene: Value, bodies: Value, colliders: Value) -> String {
    scene["version"] = 2.into();
    scene["geometry"]["box"] = json!({"std":"box"});
    let mut options = json!({"name":"rig","body":bodies});
    if !colliders.is_null() {
        options["collider"] = colliders;
    }
    let request = json!({"scene":scene,"options":options});
    let mut child = Command::new(support::binary())
        .args(["sim", "rigid", "-", "--inline"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    write!(child.stdin.take().unwrap(), "{request}").unwrap();
    let result = child.wait_with_output().unwrap();
    let warnings = String::from_utf8(result.stderr).unwrap();
    assert!(result.status.success(), "{warnings}");
    let result: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(
        result["result"]["added"]["pieces"][0]["node"],
        "rig_pieces_0"
    );
    warnings
}

fn sphere(at: [f64; 3]) -> Value {
    json!({"geometry":"box","translation":at,"shape":{"type":"sphere","radius":0.25}})
}

fn cube(at: [f64; 3]) -> Value {
    json!({"geometry":"box","translation":at,"shape":{"type":"box","size":[1,1,1]}})
}

#[test]
fn reports_one_pair_for_a_sphere_crossing_two_triangles_of_the_same_node() {
    let scene = json!({"nodes":[{"type":"mesh","name":"bowl","geometry":{
        "attributes":{"POSITION":{"type":"vec3","data":[[-1,0,-1],[-1,0,1],[1,0,1],[1,0,-1]]}},
        "indices":{"type":"u32","data":[0,1,2,0,2,3]}}}]});
    let colliders = json!([{"node":"bowl","shape":{"type":"triangle_mesh"}}]);
    let warning = build(
        scene.clone(),
        json!([sphere([0., 0.247, 0.])]),
        colliders.clone(),
    );
    assert_eq!(warning.lines().count(), 1, "{warning}");
    assert!(warning.contains(r#"1 initially penetrating pair(s); "rig_pieces_0" (instance ID 0) and "bowl" by 3.000 mm"#), "{warning}");
    // Coplanar with the triangles, outside their finite edges.
    let clean = build(
        scene,
        json!([sphere([1.2, 0., 1.2]), sphere([0., 0.25, 0.])]),
        colliders,
    );
    assert!(clean.is_empty(), "{clean}");
}

#[test]
fn touching_at_decimal_dimensions_is_silent() {
    let scene = json!({"nodes":[{"type":"mesh","name":"floor","geometry":"box",
        "translation":[0,-0.02,0]}]});
    let mut body = sphere([0., 0.008, 0.]);
    body["shape"]["radius"] = json!(0.008);
    let warning = build(
        scene,
        json!([body]),
        json!([{"node":"floor","shape":{"type":"box","size":[1,0.04,1]}}]),
    );
    assert!(warning.is_empty(), "{warning}");
}

#[test]
fn touching_tall_stack_and_wall_at_decimal_dimensions_are_silent() {
    let scene = json!({"nodes":[{"type":"mesh","name":"floor","geometry":"box",
        "translation":[0,-0.5,0]}]});
    let floor = json!([{"node":"floor","shape":{"type":"box","size":[20,1,20]}}]);
    // 60-box tower of 0.15 m cubes: binary32 rounding produces ~1e-4 mm noise on touching faces.
    let tower: Vec<_> = (0..60)
        .map(|i| json!({"geometry":"box","translation":[0.0, 0.075 + f64::from(i) * 0.15, 0.0],
            "shape":{"type":"box","size":[0.15,0.15,0.15]}}))
        .collect();
    let warning = build(scene.clone(), json!(tower), floor.clone());
    assert!(warning.is_empty(), "{warning}");
    // Genuine 0.5 mm penetration still reports cleanly.
    let real = build(
        scene,
        json!([{"geometry":"box","translation":[0.0, 0.0995, 0.0],
            "shape":{"type":"box","size":[0.2,0.2,0.2]}}]),
        floor,
    );
    assert!(
        real.contains(r#"1 initially penetrating pair(s); "rig_pieces_0" (instance ID 0) and "floor" by 0.500 mm"#),
        "{real}"
    );
}

#[test]
fn reports_a_paddle_at_its_animated_parents_start_pose() {
    let scene = json!({"nodes":[{"name":"wheel","translation":[10,0,0],"children":[
        {"type":"mesh","name":"paddle","geometry":"box","translation":[0.75,0,0]}]}],
        "animation":[{"tracks":[{"path":["nodes","wheel","translation"],"keys":[[0,[0,0,0]],[1,[10,0,0]]]}]}]});
    let warnings = build(
        scene,
        json!([cube([0., 0., 0.])]),
        json!([{"node":"paddle","shape":{"type":"box","size":[1,1,1]}}]),
    );
    assert_eq!(warnings.lines().count(), 1, "{warnings}");
    assert!(
        warnings.contains(r#""rig_pieces_0" (instance ID 0) and "paddle" by 250.000 mm"#),
        "{warnings}"
    );
}

#[test]
fn ranks_and_caps_warnings_for_a_rotated_cube_lattice() {
    let mut bodies: Vec<_> = (0..8)
        .flat_map(|pair| {
            let x = f64::from(pair * 4);
            let mut a = cube([x, 0., 0.]);
            let half_angle = std::f64::consts::FRAC_PI_8;
            a["rotation"] = json!([0., half_angle.sin(), 0., half_angle.cos()]);
            [a, cube([x + 1.2 - f64::from(pair) / 100., 0., 0.])]
        })
        .collect();
    // The broad phase finds these parallel bars, but an oriented axis separates them.
    for (x, z) in [(40., 0.), (40.2, 0.2)] {
        let angle = std::f64::consts::FRAC_PI_8;
        bodies.push(json!({"geometry":"box","translation":[x,0.,z],
            "rotation":[0.,angle.sin(),0.,angle.cos()],"shape":{"type":"box","size":[2.,0.1,0.1]}}));
    }
    let warning = build(json!({"nodes":[]}), json!(bodies), json!([]));
    assert_eq!(warning.lines().count(), 1, "{warning}");
    assert!(
        warning.contains("8 initially penetrating pair(s)"),
        "{warning}"
    );
    assert_eq!(warning.matches(" by ").count(), 5, "{warning}");
    assert!(warning.contains("3 more"), "{warning}");
    let worst = warning.find("(instance ID 14)").unwrap();
    assert!(
        worst < warning.find("(instance ID 12)").unwrap(),
        "{warning}"
    );
}

#[test]
fn sphere_inside_convex_hull_reports_the_distance_to_exit() {
    let hull = json!({"geometry":"box","shape":{"type":"convex_hull",
        "vertices":[[0,0,0],[1,0,0],[0,1,0],[0,0,1]]}});
    let warning = build(
        json!({"nodes":[]}),
        json!([hull, sphere([0.2, 0.2, 0.2])]),
        Value::Null,
    );
    assert!(warning.contains(r#"1 initially penetrating pair(s); "rig_pieces_0" (instance ID 0) and "rig_pieces_0" (instance ID 1) by 450.000 mm"#), "{warning}");
}

#[test]
fn euler_rotation_works_in_cli_rigid_setup() {
    let mut a = cube([0., 0., 0.]);
    a["rotation"] = json!({"euler": [0., std::f64::consts::FRAC_PI_4, 0.]});
    let warning = build(
        json!({"nodes":[{"type":"mesh","name":"ramp","geometry":"box","translation":[0,-2,0],"rotation":{"euler":[0.1,0.,0.]}}]}),
        json!([a, cube([1.2, 0., 0.])]),
        json!([{"node":"ramp","shape":{"type":"box","size":[4,0.2,4]}}]),
    );
    assert!(
        warning.contains(r#"1 initially penetrating pair(s); "rig_pieces_0" (instance ID 0) and "rig_pieces_0" (instance ID 1)"#),
        "{warning}"
    );
}

#[test]
fn node_bound_collider_rejects_translation_and_honors_node_transform() {
    // Reproduces #6311: passing translation on a node-bound box collider must fail
    // instead of silently placing the collider at the bound node's origin.
    let bad_request = json!({
        "scene": {
            "version": 2,
            "geometry": {
                "piece": {"std": "box", "size": [0.1, 0.1, 0.1]},
                "wall": {"std": "box", "size": [1.0, 1.0, 0.2]}
            },
            "nodes": [
                {"type": "mesh", "name": "wall_back", "geometry": "wall", "translation": [0, 0, 0]}
            ]
        },
        "options": {
            "name": "jenga_sim",
            "body": [{
                "geometry": "piece",
                "shape": {"type": "box", "size": [0.1, 0.1, 0.1]},
                "translation": [0, 0.05, 0]
            }],
            "collider": [{
                "node": "wall_back",
                "shape": {"type": "box", "size": [1.0, 1.0, 0.2]},
                "translation": [-0.2, 0.825, 0.395]
            }]
        }
    });
    let mut child = Command::new(support::binary())
        .args(["sim", "rigid", "-", "--inline"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    write!(child.stdin.take().unwrap(), "{bad_request}").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success(), "expected refusal for collider.translation");
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("options.collider[0].translation")
            && stderr.contains("\"wall_back\"")
            && stderr.contains("transform or animate the node instead"),
        "{stderr}"
    );

    // Moving the transform onto the bound node succeeds with zero initial penetration.
    let good_request = json!({
        "scene": {
            "version": 2,
            "geometry": {
                "piece": {"std": "box", "size": [0.1, 0.1, 0.1]},
                "wall": {"std": "box", "size": [1.0, 1.0, 0.2]}
            },
            "nodes": [
                {"type": "camera", "name": "camera", "translation": [0, 1, 4]},
                {"type": "mesh", "name": "wall_back", "geometry": "wall", "translation": [-0.2, 0.825, 0.395]}
            ]
        },
        "options": {
            "name": "jenga_sim",
            "body": [{
                "geometry": "piece",
                "shape": {"type": "box", "size": [0.1, 0.1, 0.1]},
                "translation": [0, 0.05, 0]
            }],
            "collider": [{
                "node": "wall_back",
                "shape": {"type": "box", "size": [1.0, 1.0, 0.2]}
            }]
        }
    });
    let mut child = Command::new(support::binary())
        .args(["sim", "rigid", "-", "--inline"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    write!(child.stdin.take().unwrap(), "{good_request}").unwrap();
    let ok_out = child.wait_with_output().unwrap();
    let warning = String::from_utf8(ok_out.stderr).unwrap();
    assert!(ok_out.status.success(), "{warning}");
    assert!(warning.is_empty(), "{warning}");

    // Render/check admission must also reject a scene whose solver record carries collider.translation.
    let mut reply: Value = serde_json::from_slice(&ok_out.stdout).unwrap();
    reply["scene"]["simulation"]["solvers"][0]["options"]["collider"][0]["translation"] =
        json!([-0.2, 0.825, 0.395]);
    let dir = tempfile::tempdir().unwrap();
    let scene_path = dir.path().join("legacy.json");
    std::fs::write(&scene_path, serde_json::to_vec(&reply["scene"]).unwrap()).unwrap();
    let check_out = Command::new(support::binary())
        .args(["check", scene_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!check_out.status.success(), "expected vork check refusal for collider.translation");
    let check_err = String::from_utf8(check_out.stderr).unwrap();
    assert!(
        check_err.contains("options.collider[0].translation")
            && check_err.contains("\"wall_back\"")
            && check_err.contains("transform or animate the node instead"),
        "{check_err}"
    );
}
