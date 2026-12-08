//! CPU read-back must also work when no rendering device is available.
use serde_json::{Value, json};
use std::{
    io::Write,
    path::PathBuf,
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
};

mod support;
use support::binary;

struct Fixture(PathBuf);

impl Fixture {
    fn new(scene: Value) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "vork-ask-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("scene.json"), serde_json::to_vec(&scene).unwrap()).unwrap();
        Self(root)
    }
    fn run(&self, questions: &Value, stdin: bool) -> Output {
        self.run_with_args(questions, stdin, &[])
    }
    fn run_with_args(&self, questions: &Value, stdin: bool, args: &[&str]) -> Output {
        let mut command = Command::new(binary());
        command
            .env("VORK_GPU", "no-such-device")
            .env("VK_ICD_FILENAMES", self.0.join("no-vulkan.json"))
            .env("VORK_NO_UPDATE_NOTIFIER", "1")
            .arg("ask")
            .arg(self.0.join("scene.json"));
        if stdin {
            command.arg("-");
        } else {
            command.arg(questions.to_string());
        }
        command.args(args);
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        if stdin {
            child
                .stdin
                .take()
                .unwrap()
                .write_all(questions.to_string().as_bytes())
                .unwrap();
        }
        child.wait_with_output().unwrap()
    }
    fn ask(&self, questions: Value) -> Value {
        let result = self.run(&questions, true);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(
            result.stderr.is_empty(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        serde_json::from_slice(&result.stdout).unwrap()
    }
}

#[test]
fn audio_only_ask_validates_an_explicit_camera() {
    let query = json!([{"audio":"group","window":[0,0.01],"read":"loudness"}]);
    let world = Fixture::new(json!({"version":2,"nodes":[{"name":"group"},{"name":"view","type":"camera"}]}));
    let canvas = Fixture::new(json!({"version":2,"composition":{"space":"2d"},"nodes":[{"name":"group"}]}));
    let level = world.ask(query.clone());
    assert_eq!(level[0]["peak"], 0.0);
    assert_eq!(canvas.ask(query.clone()), level);
    let valid = world.run_with_args(&query, true, &["--set", "camera=view"]);
    assert!(valid.status.success(), "{}", String::from_utf8_lossy(&valid.stderr));
    assert_eq!(serde_json::from_slice::<Value>(&valid.stdout).unwrap(), level);
    for (fixture, expected) in [(&world, "unknown camera"), (&canvas, "requires a 3D view")] {
        let refused = fixture.run_with_args(&query, true, &["--set", "camera=missing"]);
        let error = String::from_utf8_lossy(&refused.stderr);
        assert_eq!(refused.status.code(), Some(2), "{error}");
        assert!(refused.stdout.is_empty() && error.contains(expected), "{error}");
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn canvas_ask_keeps_audio_and_picture_answers_in_batch_order() {
    let canvas = Fixture::new(json!({
        "version":2, "composition":{"space":"2d"},
        "nodes":[{"name":"bar","type":"path","d":"M10 10H60V200H10Z","fill":"white"}]
    }));
    let audio = json!({"audio":"bar","window":[0,0.01],"read":"loudness"});
    let bounds = json!({"node":"bar","read":"bounds"});
    let level = canvas.ask(json!([audio]));
    assert_eq!(level[0]["peak"], 0.0);
    assert_eq!(
        canvas.ask(json!([bounds, audio])),
        json!([[[10.0,10.0],[60.0,200.0]], level[0]])
    );
}

#[test]
fn canvas_effects_refuse_spatial_questions_as_usage_errors() {
    let canvas = Fixture::new(json!({
        "version":2, "composition":{"space":"2d"}, "render":{"resolution":[640,360]},
        "nodes":[
            {"name":"backdrop","filter":"blur(3px)","composition":{"space":"3d","camera":"cam"},"children":[
                {"name":"cam","type":"camera","translation":[0,1,5],"target":[0,0,0]},
                {"name":"box","type":"mesh","geometry":{"std":"box"}}
            ]},
            {"name":"panel","filter":"blur(2px)","children":[
                {"name":"label","type":"path","d":"M0 0H10V10H0Z","fill":"white"}
            ]},
            {"name":"bar","type":"path","d":"M10 10H60V200H10Z","fill":"white"}
        ]
    }));
    let bar = json!({"node":"bar","read":"bounds"});
    for (node, read, effect) in [("box", "screen", "backdrop"), ("label", "bounds", "panel")] {
        let question = json!({"node":node,"read":read});
        for batch in [json!([question]), json!([bar, question])] {
            let refused = canvas.run(&batch, false);
            let error = String::from_utf8_lossy(&refused.stderr);
            assert_eq!(refused.status.code(), Some(2), "{error}");
            assert!(refused.stdout.is_empty(), "{refused:?}");
            assert!(error.contains(&format!("{read} of node {node:?}")), "{error}");
            assert!(error.contains(&format!("mask, clip or filter on {effect:?}")), "{error}");
        }
    }
    assert_eq!(canvas.ask(json!([bar])), json!([[[10.0,10.0],[60.0,200.0]]]));
    assert!(!canvas.ask(json!([{"node":"box","read":"bounds"}]))[0].is_null());
}

#[test]
fn half_turn_keeps_the_glyphs_ink_box_in_place() {
    // Inter's U+01AB has a control point beyond its rightmost ink. A half turn
    // about the control hull would displace both horizontal edges.
    let f = Fixture::new(json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[400,400]},"nodes":[{"type":"text","name":"g",
        "content":"ƫ","font":"inter.ttf","font-size":200,"fill":"white"}],
        "animation":[{"tracks":[{"path":["nodes","g","glyphs",0,"rotation"],
            "keys":[[0,{"euler":[0,0,0]}],[1,{"euler":[0,0,std::f64::consts::PI]}]]}]}]}));
    std::fs::write(f.0.join("inter.ttf"),
        include_bytes!("../../moda-engine/tests/fixtures/fonts/inter/Inter_24pt-Regular.ttf")).unwrap();
    let boxes = f.ask(json!([{"node":"g","read":"bounds","at":0},{"node":"g","read":"bounds","at":1}]));
    for corner in 0..2 {
        for axis in 0..2 {
            let edge = |i: usize| boxes[i][corner][axis].as_f64().unwrap();
            assert!((edge(0) - edge(1)).abs() < 1e-3, "{boxes}");
        }
    }
}

fn triangle() -> Value {
    json!({"version":2,"render":{"resolution":[320,240]},
      "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[0,1,0]]}},
      "geometry":{"tri":{"attributes":{"POSITION":"p"}}},
      "nodes":[{"name":"parent","translation":[2,0,0],"children":[{"type":"mesh","name":"hero","geometry":"tri"}]},
        {"type":"camera","name":"camera","translation":[0,0,5]}]})
}

#[test]
fn world_camera_reads_with_an_animated_canvas_property() {
    let fixture = Fixture::new(json!({
        "version":2,
        "nodes":[
            {"type":"camera","name":"camera","translation":[0,0,5]},
            {"name":"panel","composition":{"space":"2d"},"children":[
                {"type":"path","name":"progress","d":"M0 0 L100 0","stroke":"white",
                    "stroke-dasharray":[100,100]}
            ]}
        ],
        "images":{"picture":{"render":{"root":"panel","resolution":[100,20]}}},
        "animation":[{"tracks":[
            {"path":["nodes","progress","stroke-dashoffset"],"keys":[[0,100],[1,0]]},
            {"path":["nodes","camera","translation"],"keys":[[0,[0,0,5]],[1,[2,0,5]]]}
        ]}]
    }));
    let result = fixture.ask(json!([{"node":"camera","read":"transform","at":[0,0.5,1]}]));
    for (index, x) in [0, 1, 2].into_iter().enumerate() {
        near(&result[0][index][12], &json!(x));
    }
}

fn near(actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                near(a, b);
            }
        }
        _ => assert!(
            (actual.as_f64().unwrap() - expected.as_f64().unwrap()).abs() < 1e-5,
            "{actual} != {expected}"
        ),
    }
}

fn pixel_enclosure(actual: &Value, geometric: [f64; 4]) {
    for (i, expected) in geometric.into_iter().enumerate() {
        let edge = actual[i].as_i64().expect("integer pixel edge") as f64;
        let outward = if i < 2 {
            expected - edge
        } else {
            edge - expected
        };
        // The shared camera evaluates in f32; a value on an integer boundary
        // can conservatively cover the adjacent pixel after outward rounding.
        assert!(
            (-1e-5..=1.00001).contains(&outward),
            "{actual} does not enclose {geometric:?}"
        );
    }
}

#[test]
fn canvas_world_node_reads_match_the_standalone_reproduction() {
    let world = json!({"version":2,"render":{"resolution":[640,360],"fps":24,"duration":1},
        "nodes":[
            {"type":"camera","name":"c","translation":[0,1,4],"target":[0,0.5,0]},
            {"type":"light","name":"env","shape":"environment","color":[1,1,1],"energy":1},
            {"type":"mesh","name":"b","geometry":{"std":"box","size":[1,1,1]},"translation":[0,0.5,0]}
        ]});
    let canvas = Fixture::new(json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[640,360],"fps":24,"duration":1,"background":"#203040"},
        "nodes":[{"name":"w","composition":{"space":"3d"},"children":world["nodes"]},
            {"name":"label","type":"path","d":"M560 280H640V360H560Z","fill":"#00ff88"}]}));
    let mut reads = json!([
        {"node":"b","read":"screen","at":0},
        {"node":"b","read":"screen","camera":"c","at":0},
        {"node":"b","read":"transform"},
        {"node":"b","read":"bounds"},
    ]);
    let expected = Fixture::new(world).ask(reads.clone());
    reads.as_array_mut().unwrap().push(json!({"node":"label","read":"screen"}));
    let result = canvas.ask(reads);
    assert_eq!(&result.as_array().unwrap()[..4], expected.as_array().unwrap().as_slice());
    near(&result[3], &json!([[-0.5,0,-0.5],[0.5,1,0.5]]));
    assert_eq!(result[4], json!({"box":[560,280,640,360],"inside":1.0}));
}

#[test]
fn canvas_world_reads_follow_picture_placement_and_the_world_clock() {
    let mut world = triangle();
    world["render"]["resolution"] = json!([640,480]);
    world["nodes"][0]["translation"] = json!([0,0,0]);
    world["nodes"].as_array_mut().unwrap().push(json!({"type":"camera","name":"alternate","translation":[1,0,5]}));
    world["render"]["camera"] = json!("camera");
    world["animation"] = json!([{"tracks":[{"path":["nodes","parent","translation"],"keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}]);
    let canvas = Fixture::new(json!({"version":2,"composition":{"space":"2d","viewBox":[10,20,320,240]},
        "render":{"resolution":[640,480],"duration":2},
        "buffers":world["buffers"],"geometry":world["geometry"],
        "nodes":[
            {"name":"other","composition":{"space":"3d"},"children":[{"type":"camera","name":"other-camera"}]},
            {"name":"group","composition":{"space":"2d"},"translation":[25,15,0],"children":[
                {"name":"placed","composition":{"space":"3d","camera":"camera"},"active":[0,1],"time":{"speed":2,"duration":1},
                    "children":world["nodes"],"animation":[{"tracks":[{"path":["children","parent","translation"],"keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}]}
            ]}
        ]}));
    let standalone = Fixture::new(world).ask(json!([
        {"node":"hero","read":"screen","camera":"alternate","at":[0,0.5]},
        {"node":"hero","read":"transform","at":[0,0.5]},
        {"node":"hero","read":"bounds","at":0.5}
    ]));
    assert_ne!(standalone[0][0]["box"], standalone[0][1]["box"]);
    let actual = canvas.ask(json!([
        {"node":"hero","read":"screen","camera":"alternate","at":[0,0.25,1]},
        {"node":"hero","read":"transform","at":[0,0.25,1]},
        {"node":"hero","read":"bounds","at":0.25}
    ]));
    for i in 0..2 {
        let projected = &standalone[0][i];
        let expected: Vec<i64> = projected["box"].as_array().unwrap().iter()
            .zip([50,30,50,30]).map(|(edge, offset)| edge.as_i64().unwrap() + offset).collect();
        assert_eq!(actual[0][i]["box"], json!(expected));
        assert_eq!(actual[0][i]["depth"], projected["depth"]);
    }
    assert_eq!(actual[0][2], Value::Null);
    assert_eq!(actual[1][2], Value::Null);
    assert_eq!(&actual[1].as_array().unwrap()[..2], standalone[1].as_array().unwrap().as_slice());
    assert_eq!(actual[2], standalone[2]);
}

#[test]
fn canvas_world_screen_intersects_the_camera_capture_before_placement() {
    let mut canvas = json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[400,400]},
        "materials":{"optics":{"program":"std/camera","inputs":{"projection":"ortho","fit":"vertical","ortho_scale":4}}},
        "nodes":[{"name":"world","translation":[-200,0,0],"composition":{"space":"3d"},"children":[
            {"type":"camera","name":"camera","translation":[0,0,5],"material":"optics"},
            {"type":"mesh","name":"miss","geometry":{"std":"box","size":[1,1,1]},"translation":[2.75,0,0]},
            {"type":"mesh","name":"partial","geometry":{"std":"box","size":[1,1,1]},"translation":[2,0,0]}
        ]}]});
    let query = json!([{"node":"miss","read":"screen"},{"node":"partial","read":"screen"}]);
    let translated = Fixture::new(canvas.clone()).ask(query.clone());
    pixel_enclosure(&translated[0]["box"], [225., 150., 325., 250.]);
    assert_eq!(translated[0]["inside"], 0.);
    assert!((translated[1]["inside"].as_f64().unwrap() - 0.5).abs() < 0.011);

    canvas["nodes"][0]["translation"] = json!([25,0,0]);
    let page_clipped = Fixture::new(canvas.clone()).ask(query.clone());
    assert!((page_clipped[1]["inside"].as_f64().unwrap() - 0.25).abs() < 0.011);

    // Both projected boxes still fit on the page after a 45 degree rotation.
    // The missed box's output enclosure overlaps the rotated capture, but
    // none of its source pixels are in the camera image.
    canvas["nodes"][0]["translation"] = json!([-230,390,0]);
    canvas["nodes"][0]["rotation"] = json!([0,0,-0.38268343,0.92387953]);
    let rotated = Fixture::new(canvas).ask(query);
    for row in rotated.as_array().unwrap() {
        assert!(row["box"].as_array().unwrap().iter().all(|edge| (0..=400).contains(&edge.as_i64().unwrap())));
    }
    assert_eq!(rotated[0]["inside"], 0.);
    near(&rotated[1]["inside"], &translated[1]["inside"]);
}

#[test]
fn canvas_world_screen_refuses_a_root_compositor_but_world_bounds_still_read() {
    let canvas = Fixture::new(json!({"version":2,"composition":{"space":"2d","compositor":["flip"]},
        "materials":{"flip":{"program":"flip"}},
        "programs":{"flip":{"source":"import vork; public float4 composite(CompositeContext ctx) { return compositor_sample(float2(1. - ctx.uv.x, ctx.uv.y)); }"}},
        "nodes":[{"name":"world","composition":{"space":"3d"},"children":[
            {"type":"camera","name":"camera","translation":[0,0,5]},
            {"type":"mesh","name":"box","geometry":{"std":"box","size":[1,1,1]},"translation":[1,0,0]}
        ]}]}));
    let output = canvas.run(&json!([{"node":"box","read":"screen"}]), true);
    let error = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{error}");
    assert!(error.contains("screen of node \"box\"") && error.contains("root composition.compositor"), "{error}");
    let result = canvas.ask(json!([{"node":"box","read":"transform"},{"node":"box","read":"bounds"}]));
    near(&result[0][12], &json!(1));
    near(&result[1], &json!([[0.5,-0.5,-0.5],[1.5,0.5,0.5]]));
}

#[test]
fn canvas_world_reads_follow_nested_canvas_and_world_clocks() {
    let canvas = Fixture::new(json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[160,90],"duration":2},
        "images":{"picture":{"render":{"root":"panel","resolution":[64,32]}}},
        "nodes":[
            {"name":"label","type":"path","d":"M0 0H10V10H0Z","fill":"#fff"},
            {"name":"front","composition":{"space":"3d"},"time":{"speed":2,"duration":2},"children":[
                {"type":"camera","name":"front_camera"},
                {"name":"panel","composition":{"space":"2d"},"time":{"offset":"1/4","duration":2},"children":[
                    {"name":"deep","composition":{"space":"3d"},"active":[0,1],"time":{"speed":2,"duration":2},
                        "animation":[{"tracks":[{"path":["children","box","translation"],"keys":[[0,[0,0,0]],[2,[2,0,0]]]}]}],
                        "children":[{"type":"camera","name":"deep_camera"},
                            {"type":"mesh","name":"box","geometry":{"std":"box","size":[1,1,1]}}]}
                ]}
            ]}
        ]}));
    let rows = canvas.ask(json!([
        {"node":"box","read":"transform","at":[0,"1/8",1]},
        {"node":"label","read":"screen"},
        {"node":"box","read":"bounds","at":"1/8"},
        {"node":"front_camera","read":"transform"}
    ]));
    near(&rows[0][0][12], &json!(0.5));
    near(&rows[0][1][12], &json!(1));
    assert_eq!(rows[0][2], Value::Null);
    assert_eq!(rows[1], json!({"box":[0,0,10,10],"inside":1.0}));
    near(&rows[2], &json!([[0.5,-0.5,-0.5],[1.5,0.5,0.5]]));
    assert!(rows[3].is_array());

    let output = canvas.run(&json!([{"node":"box","read":"screen","at":"1/8"}]), true);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("used as a 3D texture"));
}

#[test]
fn first_canvas_world_reads_cross_two_or_three_textures() {
    for crossings in [2, 3] {
        let mut world = json!({
            "name":"leaf_world","composition":{"space":"3d"},"time":{"duration":2},
            "animation":[{"tracks":[{"path":["children","box","translation"],
                "keys":[[0,[0,0,0]],[2,[2,0,0]]]}]}],
            "children":[{"type":"camera","name":"leaf_camera"},
                {"type":"mesh","name":"box","geometry":{"std":"box","size":[1,1,1]}}]
        });
        let mut images = serde_json::Map::new();
        for level in 0..crossings {
            let canvas = format!("panel_{level}");
            images.insert(format!("picture_{level}"), json!({
                "render":{"root":canvas,"resolution":[64,32]}
            }));
            world = json!({
                "name":format!("world_{level}"),"composition":{"space":"3d"},"time":{"duration":2},
                "children":[{"type":"camera","name":format!("camera_{level}")},
                    {"name":canvas,"composition":{"space":"2d"},
                        "time":{"offset":"1/4","duration":2},"children":[world]}]
            });
        }
        let fixture = Fixture::new(json!({
            "version":2,"composition":{"space":"2d"},
            "render":{"resolution":[160,90],"duration":2},"images":images,"nodes":[world]
        }));
        let x = f64::from(crossings) / 4.0;
        // Each invocation starts cold and asks only for the leaf.
        let transform = fixture.ask(json!([{"node":"box","read":"transform","at":0}]));
        near(&transform[0][12], &json!(x));
        let bounds = fixture.ask(json!([{"node":"box","read":"bounds","at":0}]));
        near(&bounds[0], &json!([[x-0.5,-0.5,-0.5],[x+0.5,0.5,0.5]]));
    }
}

#[test]
fn canvas_world_reads_use_imported_node_names() {
    let canvas = Fixture::new(json!({"version":2,"composition":{"space":"2d"},"nodes":[
        {"name":"w","composition":{"space":"3d"},"children":[
            {"type":"camera","name":"camera","translation":[0,0,5]},
            {"type":"asset","name":"rig","file":"rig.gltf","translation":[2,0,0]},
            {"type":"asset","file":"rig.gltf","translation":[3,0,0]}
        ]},
        {"name":"unrelated","composition":{"space":"3d"},"children":[
            {"type":"camera","name":"another_camera"},
            {"type":"asset","file":"missing.gltf"}
        ]}
    ]}));
    std::fs::write(canvas.0.join("rig.gltf"),
        include_str!("../../vork-render/tests/goldens/skinned-box.gltf")).unwrap();
    let result = canvas.ask(json!([{"node":"rig/joint","read":"transform"},{"node":"#2/joint","read":"transform"}]));
    near(&result[0][12], &json!(2));
    near(&result[1][12], &json!(3));
}

#[test]
fn asset_info_checks_the_complete_source_report_with_or_without_a_scene_reference() {
    // The root face winds toward +Z. The child turns that same mesh halfway around Y.
    let f = Fixture::new(serde_json::from_str(include_str!("fixtures/ask-asset/scene.json")).unwrap());
    std::fs::write(f.0.join("front.glb"), include_bytes!("fixtures/ask-asset/front.glb")).unwrap();
    let question = json!({"asset":"front.glb","read":"info"});
    let mut expected: Value = serde_json::from_str(include_str!("fixtures/ask-asset/expected.json")).unwrap();

    let result = f.ask(json!([question, {"node":"hero","read":"bounds"}, question]));
    let file = &mut expected["warnings"][0]["requested"]["file"];
    *file = json!(f.0.join("front.glb"));
    assert_eq!(result[0], expected);
    near(&result[1], &json!([[99,0,-3],[104,2,1]]));
    assert_eq!(result[2], expected);
    expected["warnings"][0]["requested"]["file"] = json!(std::path::Path::new(".").join("front.glb"));

    let mut child = Command::new(binary())
        .current_dir(&f.0)
        .env("VORK_GPU", "no-such-device")
        .env("VORK_NO_UPDATE_NOTIFIER", "1")
        .args(["ask", "-", &json!([question]).to_string()])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().unwrap();
    child.stdin.take().unwrap().write_all(br#"{"version":2,"nodes":[]}"#).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success() && output.stderr.is_empty(), "{}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(serde_json::from_slice::<Value>(&output.stdout).unwrap(), json!([expected]));

    let invalid = f.run(&json!([{"asset":"front.glb","read":"info","at":0}]), false);
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains(r#""at" is not valid"#));
}

#[test]
fn asset_info_distinguishes_material_swaps_on_shared_meshes() {
    let f = Fixture::new(json!({
        "version":2,"materials":{"white":{"inputs":{"base_color":[1,1,1]}}},
        "nodes":[{"type":"asset","file":"original.gltf","materials":{"*":"white"}}]
    }));
    let original = include_str!("fixtures/ask-asset/primitive-materials.gltf");
    let mut swapped: Value = serde_json::from_str(original).unwrap();
    swapped["meshes"][1]["primitives"][0]["material"] = json!(2);
    swapped["meshes"][2]["primitives"][0]["material"] = json!(0);
    std::fs::write(f.0.join("original.gltf"), original).unwrap();
    std::fs::write(f.0.join("swapped.gltf"), swapped.to_string()).unwrap();

    let reports = f.ask(json!([
        {"asset":"original.gltf","read":"info"}, {"asset":"swapped.gltf","read":"info"}
    ]));
    assert_eq!(reports[0]["materials"], reports[1]["materials"]);
    for (report, body, cap) in [(&reports[0], 0, 2), (&reports[1], 2, 0)] {
        assert_eq!(report["primitive_material_count"], 3);
        assert_eq!(report["primitive_materials"], json!([
            {"mesh":1,"primitive":0,"material":body},
            {"mesh":1,"primitive":1,"material":null},
            {"mesh":2,"primitive":0,"material":cap}
        ]));
    }
}

#[test]
fn asset_info_caps_primitive_material_rows_across_meshes() {
    let f = Fixture::new(json!({"version":2,"nodes":[]}));
    let mut source: Value =
        serde_json::from_str(include_str!("fixtures/ask-asset/primitive-materials.gltf")).unwrap();
    let body = source["meshes"][1]["primitives"][0].clone();
    let cap = source["meshes"][2]["primitives"][0].clone();
    source["meshes"][1]["primitives"] = json!(vec![body; 1023]);
    source["meshes"][2]["primitives"] = json!([cap, cap]);
    std::fs::write(f.0.join("large.gltf"), source.to_string()).unwrap();

    let answer = f.ask(json!([{"asset":"large.gltf","read":"info"}]));
    assert_eq!(answer[0]["primitive_material_count"], 1025);
    let rows = answer[0]["primitive_materials"].as_array().unwrap();
    assert_eq!(rows.len(), 1024);
    assert_eq!(rows[1023], json!({"mesh":2,"primitive":0,"material":2}));
}

#[test]
fn asset_info_reports_the_import_convention_without_claiming_model_facing() {
    let f = Fixture::new(json!({"version":2,"nodes":[]}));
    // The Tripo deer's measured bounds, represented by two triangles facing -Z.
    let min = [-0.19078368_f32, -0.49997067, -0.37067884];
    let max = [0.19089882_f32, 0.49979421, 0.37063342];
    let positions: Vec<u8> = [min[2], max[2]]
        .into_iter()
        .flat_map(|z| [[min[0], min[1], z], [min[0], max[1], z], [max[0], min[1], z]])
        .flatten()
        .flat_map(f32::to_le_bytes)
        .collect();
    std::fs::write(f.0.join("p.bin"), positions).unwrap();
    let gltf = json!({
        "asset":{"version":"2.0"},
        "scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "buffers":[{"uri":"p.bin","byteLength":72}],
        "bufferViews":[{"buffer":0,"byteLength":72}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":6,"type":"VEC3","min":min,"max":max}]
    });
    std::fs::write(f.0.join("deer-bounds.gltf"), gltf.to_string()).unwrap();

    let answer = f.ask(json!([{"asset":"deer-bounds.gltf","read":"info"}]));
    let info = &answer[0];
    assert_eq!(info["import_convention"], json!({"up":[0,1,0],"front":[0,0,1],"meters_per_unit":1}));
    assert!(!info.as_object().unwrap().contains_key("forward"));
    let identity = json!([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    near(&info["source_to_vork"], &identity);
    near(&info["nodes"][0]["transform"], &identity);
    near(&info["bounds"]["asset"], &json!([min,max]));
    near(&info["bounds"]["vork"], &json!([min,max]));
}

#[test]
fn asset_info_distinguishes_base_color_edits_on_the_same_material() {
    let f = Fixture::new(json!({"version":2,"materials":{"white":{}},
        "nodes":[{"type":"asset","file":"coral.gltf","materials":{"*":"white"}}]}));
    let coral = [0.75, 0.25, 0.125, 0.5];
    let blue = [0.03125, 0.0625, 0.875, 0.5];
    let source = include_str!("fixtures/ask-asset/primitive-materials.gltf");
    for (file, factor) in [("coral.gltf", coral), ("blue.gltf", blue)] {
        let mut model: Value = serde_json::from_str(source).unwrap();
        model["materials"][2]["pbrMetallicRoughness"]["baseColorFactor"] = json!(factor);
        std::fs::write(f.0.join(file), model.to_string()).unwrap();
    }

    let reports = f.ask(json!([
        {"asset":"coral.gltf","read":"info"}, {"asset":"blue.gltf","read":"info"}
    ]));
    assert_eq!(reports[0]["primitive_materials"], reports[1]["primitive_materials"]);
    for (report, factor) in [(&reports[0], coral), (&reports[1], blue)] {
        assert_eq!(report["material_count"], 3);
        assert_eq!(report["materials"], json!([
            {"index":null,"name":null,"has_textures":false,"base_color_factor":[1.0,1.0,1.0,1.0]},
            {"index":0,"name":"Teal","has_textures":false,"base_color_factor":[1.0,1.0,1.0,1.0]},
            {"index":2,"name":"Coral","has_textures":false,"base_color_factor":factor}
        ]));
    }
}

#[test]
fn asset_info_caps_node_rows_but_keeps_all_placements_in_bounds() {
    let f = Fixture::new(json!({"version":2,"nodes":[]}));
    let mut positions = Vec::new();
    for coordinate in [0f32,0.,0., 1.,0.,0., 0.,1.,0.] {
        positions.extend(coordinate.to_le_bytes());
    }
    std::fs::write(f.0.join("p.bin"), positions).unwrap();
    let mut nodes: Vec<_> = (0..1100).map(|i| json!({"mesh":0,"translation":[i,0,0]})).collect();
    nodes.push(json!({"mesh":0,"translation":[2222,0,0],"scale":[1,0,1]}));
    let gltf = json!({
        "asset":{"version":"2.0"},"scenes":[{"nodes":(0..nodes.len()).collect::<Vec<_>>()}],
        "nodes":nodes,"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "buffers":[{"uri":"p.bin","byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}]
    });
    std::fs::write(f.0.join("large.gltf"), gltf.to_string()).unwrap();
    let answer = f.ask(json!([{"asset":"large.gltf","read":"info"}]));
    assert_eq!(answer[0]["node_count"], 1101);
    assert_eq!(answer[0]["nodes"].as_array().unwrap().len(), 1024);
    assert_eq!(answer[0]["counts"]["instances"], 1101);
    near(&answer[0]["bounds"]["asset"], &json!([[0,0,0],[2223,1,0]]));
    near(&answer[0]["bounds"]["vork"], &json!([[0,0,0],[1100,1,0]]));
}

#[test]
fn asset_info_handles_a_deep_chain_and_warns_for_reached_cameras() {
    let f = Fixture::new(json!({"version":2,"nodes":[]}));
    let depth = 200_000;
    let mut nodes: Vec<_> = (1..depth)
        .map(|child| json!({"children":[child]}))
        .collect();
    nodes.push(json!({"camera":0,"name":"deep"}));
    nodes.push(json!({"camera":0,"name":"unreachable"}));
    let source = json!({
        "asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":nodes,
        "cameras":[{"type":"perspective","perspective":{"yfov":0.6,"znear":0.01}}]
    });
    std::fs::write(f.0.join("deep.gltf"), source.to_string()).unwrap();
    let answer = f.ask(json!([{"asset":"deep.gltf","read":"info"}]));
    assert_eq!(answer[0]["node_count"], depth);
    assert_eq!(answer[0]["nodes"].as_array().unwrap().len(), 1024);
    assert_eq!(answer[0]["warning_count"], 1);
    assert_eq!(answer[0]["warnings"][0]["code"], "camera_far_clip");
    assert_eq!(
        answer[0]["warnings"][0]["requested"]["camera"],
        "deep.gltf/deep"
    );
}

#[test]
fn asset_info_bounds_match_the_node_query_in_deformed_rest_poses() {
    for (skinned, node_weights, expected) in [
        (false, None, json!([[-1, -1, -1], [1, 1, 1]])),
        (
            false,
            Some(0.5),
            json!([[-0.75, -0.75, -0.75], [0.75, 0.75, 0.75]]),
        ),
        (true, None, json!([[2, -1, -1], [4, 1, 1]])),
    ] {
        let f = Fixture::new(json!({"version":2,"nodes":[
            {"type":"asset","name":"rig","file":"rig.gltf"}]}));
        let mut source: Value = serde_json::from_str(include_str!(
            "../../vork-render/tests/goldens/skinned-box.gltf"
        ))
        .unwrap();
        source["scenes"][0]["nodes"] = json!([2, 1]);
        source["nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"parent","children":[0]}));
        source["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION":0}]);
        source["meshes"][0]["weights"] = json!([1]);
        if let Some(weight) = node_weights {
            source["nodes"][0]["weights"] = json!([weight]);
        }
        if skinned {
            source["nodes"][1]["translation"] = json!([3, 0, 0]);
        } else {
            source["nodes"][0].as_object_mut().unwrap().remove("skin");
        }
        std::fs::write(f.0.join("rig.gltf"), source.to_string()).unwrap();
        let result = f.ask(json!([{"asset":"rig.gltf","read":"info"},
            {"node":"rig","read":"bounds"}]));
        near(&result[1], &expected);
        for space in ["asset", "vork"] {
            near(&result[0]["bounds"][space], &result[1]);
            near(&result[0]["nodes"][0]["bounds"][space], &result[1]);
            near(&result[0]["nodes"][1]["bounds"][space], &result[1]);
        }
    }
}

#[test]
fn gaussian_assets_share_cpu_transforms_and_support_bounds() {
    let fixture=Fixture::new(json!({"version":2,"nodes":[
        {"type":"asset","name":"capture","file":"point.ply","translation":[2,-1,4],"scale":[2,3,4]}]}));
    let mut ply=String::from("ply\nformat ascii 1.0\nelement vertex 1\n");
    for name in ["x","y","z","scale_0","scale_1","scale_2","opacity","rot_0","rot_1","rot_2","rot_3","f_dc_0","f_dc_1","f_dc_2"] {
        ply.push_str(&format!("property float {name}\n"));
    }
    ply.push_str("end_header\n1 2 3 0 -1 -2 0 1 0 0 0 0.1 0.2 0.3\n");
    std::fs::write(fixture.0.join("point.ply"),ply).unwrap();
    let result=fixture.ask(json!([{"node":"capture","read":"transform"},{"node":"capture","read":"bounds"},
        {"asset":"point.ply","read":"info"}]));
    near(&result[0],&json!([2,0,0,0,0,3,0,0,0,0,4,0,2,-1,4,1]));
    let y=9.0*(-1.0f64).exp();let z=12.0*(-2.0f64).exp();
    near(&result[1],&json!([[-2,5.-y,16.-z],[10,5.+y,16.+z]]));
    let info = &result[2];
    assert_eq!(info["format"], "ply");
    assert_eq!(info["counts"], json!({"vertices":0,"triangles":0,"instances":1,"splats":1,"flat_normal_primitives":0}));
    assert_eq!(info["nodes"], json!([]));
    assert_eq!(info["primitive_materials"], json!([]));
    assert_eq!(info["primitive_material_count"], 0);
    assert_eq!(info.get("import_convention"), Some(&Value::Null));
    near(&info["bounds"]["asset"], &json!([[-2,2.-y/3.,3.-z/4.],[4,2.+y/3.,3.+z/4.]]));
    assert_eq!(info["bounds"]["asset"], info["bounds"]["vork"]);
}

#[test]
fn ordered_batches_stdin_world_subtree_and_empty() {
    let fixture = Fixture::new(triangle());
    let questions = json!([{"node":"hero","read":"transform"},{"node":"parent","read":"bounds"},{"node":"camera","read":"bounds"},{"field":"nodes.hero.translation"}]);
    let result = fixture.ask(questions.clone());
    near(
        &result[0],
        &json!([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1]),
    );
    near(&result[1], &json!([[1, -1, 0], [3, 1, 0]]));
    assert_eq!(result[2], Value::Null);
    near(&result[3], &json!([0, 0, 0]));
    let direct = fixture.run(&questions, false);
    assert!(direct.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&direct.stdout).unwrap(),
        result
    );
    assert_eq!(fixture.ask(json!([])), json!([]));
}

#[test]
fn fields_and_worlds_share_step_linear_and_cubic_values() {
    for (interpolation, keys, expected) in [
        (
            "STEP",
            json!([[0, [0, 0, 0]], [2, [4, 0, 0]]]),
            json!([0, 0, 4]),
        ),
        (
            "LINEAR",
            json!([[0, [0, 0, 0]], [2, [4, 0, 0]]]),
            json!([0, 1, 4]),
        ),
        // Hermite at u=.25: h10 * duration * outgoing derivative = .5625.
        (
            "CUBICSPLINE",
            json!([
                [0, [0, 0, 0], [0, 0, 0], [2, 0, 0]],
                [2, [0, 0, 0], [0, 0, 0], [0, 0, 0]]
            ]),
            json!([0, 0.5625, 0]),
        ),
    ] {
        let mut scene = triangle();
        scene["animation"] = json!([{"tracks":[{"path":["nodes","hero","translation"],"keys":keys,"interpolation":interpolation}]}]);
        let fixture = Fixture::new(scene);
        let result = fixture.ask(json!([{"field":"nodes.hero.translation","at":[0,"1/2",2]},
          {"node":"hero","read":"transform","at":[0,"1/2",2]},
          {"node":"hero","read":"bounds","at":[0,"1/2",2]}]));
        for i in 0..3 {
            near(&result[0][i][0], &expected[i]);
            near(
                &result[1][i][12],
                &json!(2. + expected[i].as_f64().unwrap()),
            );
            near(
                &result[2][i][0][0],
                &json!(1. + expected[i].as_f64().unwrap()),
            );
        }
    }
}

#[test]
fn unnamed_node_cannot_be_selected_by_an_empty_field_segment() {
    let fixture = Fixture::new(json!({"version":2,"nodes":[{"translation":[1,2,3]}]}));
    let output = fixture.run(&json!([{"field":"nodes..translation"}]), true);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let error = String::from_utf8_lossy(&output.stderr);
    assert_eq!(error.lines().count(), 1, "{error}");
    assert!(error.contains("named node"), "{error}");
}

#[test]
fn material_defaults_keep_declared_types_and_empty_times_refuse() {
    let mut scene = triangle();
    scene["materials"] = json!({"paint": {},"optics":{"program":"std/camera"}});
    let fixture = Fixture::new(scene);
    let defaults = fixture.ask(json!([
        {"field":"materials.paint.inputs.geometry_thin_walled"},
        {"field":"materials.optics.inputs.lens"},
        {"field":"materials.optics.inputs.projection"},
        {"field":"materials.optics.inputs.use_dof"},
        {"field":"materials.optics.inputs.aperture_blades"}
    ]));
    assert_eq!(defaults[0], json!(false));
    near(&defaults[1], &json!(50));
    assert_eq!(defaults[2], json!("persp"));
    assert_eq!(defaults[3], json!(false));
    assert_eq!(defaults[4].as_u64(), Some(0));
    for node in ["hero", "missing"] {
        let output = fixture.run(&json!([{"node":node,"read":"bounds","at":[]}]), true);
        assert!(!output.status.success() && output.stdout.is_empty());
        let message = String::from_utf8(output.stderr).unwrap();
        assert_eq!(message.lines().count(), 1);
        assert!(
            message.contains("at must contain a scene time"),
            "{message}"
        );
    }
}

#[test]
fn imported_camera_render_notices_do_not_escape_question_diagnostics() {
    for projection in [
        json!({"type":"perspective","perspective":{"yfov":0.6,"znear":0.01}}),
        json!({"type":"orthographic","orthographic":{"xmag":2,"ymag":2,"znear":0,"zfar":100}}),
    ] {
        let fixture = Fixture::new(
            json!({"version":2,"nodes":[{"type":"asset","name":"rig","file":"camera.gltf"}]}),
        );
        std::fs::write(
            fixture.0.join("camera.gltf"),
            serde_json::to_vec(&json!({
                "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
                "nodes":[{"camera":0,"name":"view","translation":[0,0,8]}],"cameras":[projection]
            }))
            .unwrap(),
        )
        .unwrap();
        let output = fixture.run(&json!([{"buffer":"missing"}]), true);
        assert!(!output.status.success() && output.stdout.is_empty());
        let message = String::from_utf8(output.stderr).unwrap();
        assert_eq!(message.lines().count(), 1, "{message}");
        assert!(message.contains("unknown buffer"), "{message}");
        let values = fixture.ask(json!([{"node":"rig/view","read":"transform"}]));
        near(&values[0][14], &json!(8));
    }
}

#[test]
fn typed_buffer_ranges_counts_and_file_offsets() {
    let fixture = Fixture::new(json!({"version":2,"nodes":[],"buffers":{
      "unsigned":{"type":"u32","data":[0,4294967295_u64]},"signed":{"type":"i32","data":[-2147483648,7]},
      "vectors":{"type":"vec3","data":[[1,2,3],[4,5,6]]},
      "file":{"type":"f32","file":"values.bin","offset":4,"count":2}}}));
    std::fs::write(
        fixture.0.join("values.bin"),
        [99_f32, 2.5, -3.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let result = fixture.ask(
        json!([{"buffer":"unsigned"},{"buffer":"signed"},{"buffer":"vectors","range":[1,1]},
      {"buffer":"vectors","range":[2,0]},{"buffer":"vectors","read":"count"},{"buffer":"file"}]),
    );
    assert_eq!(
        result,
        json!([[0,4294967295_u64],[-2147483648_i64,7],[[4.,5.,6.]],[],{"count":2,"capacity":2},[2.5,-3.]])
    );
}

#[test]
fn empty_instanced_group_checks_bounds_selector() {
    let fixture = Fixture::new(json!({"version":2,"nodes":[{"type":"node","name":"group",
        "instances":{"attributes":{"TRANSLATION":{"type":"vec3","data":[[0,0,0]]}}}}]}));
    let bounds = |instance| json!([{"node":"group","read":"bounds","instance":instance}]);
    assert_eq!(fixture.ask(bounds(0)), json!([null]));
    let invalid = fixture.run(&bounds(999), true);
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("outside the live count"));
}

#[test]
fn instance_selection_live_count_and_time_offset() {
    let mut scene = triangle();
    scene["buffers"]["placements"] = json!({"type":"vec3","data":[[0,0,0],[5,0,0]]});
    scene["buffers"]["offsets"] = json!({"type":"f32","data":[0,1]});

    scene["nodes"][0]["children"][0]["instances"] =
        json!({"attributes":{"TRANSLATION":"placements","time_offset":"offsets"}});
    scene["animation"] = json!([{"tracks":[{"path":["nodes","hero","translation"],"keys":[[0,[0,0,0]],[2,[2,0,0]]]}]}]);
    let fixture = Fixture::new(scene);
    let result = fixture.ask(
        json!([{"node":"hero","read":"transform"},{"node":"hero","read":"transform","instance":1},
      {"node":"hero","read":"bounds"},{"node":"hero","read":"bounds","instance":1}]),
    );
    near(&result[0][12], &json!(2));
    near(&result[1][12], &json!(8));
    near(&result[2], &json!([[1, -1, 0], [9, 1, 0]]));
    near(&result[3], &json!([[7, -1, 0], [9, 1, 0]]));
}

const THREE_BY_TWO_PNG: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 3, 0, 0, 0, 2, 8, 2,
        0, 0, 0, 18, 22, 241, 77, 0, 0, 0, 14, 73, 68, 65, 84, 120, 156, 99, 168, 135, 1, 6, 56,
        11, 0, 89, 96, 8, 239, 238, 131, 155, 210, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
];


#[test]
fn image_headers_are_read_without_pixels_or_device() {
    let fixture =
        Fixture::new(json!({"version":2,"nodes":[],"images":{"plate":{"file":"plate.png"}}}));
    std::fs::write(fixture.0.join("plate.png"), THREE_BY_TWO_PNG).unwrap();
    assert_eq!(
        fixture.ask(json!([{"image":"plate","read":"info"}])),
        json!([{"width":3,"height":2}])
    );
}

#[test]
fn movie_time_field_uses_the_showing_nodes_clock() {
    let mut scene = triangle();
    scene["images"] = json!({"movie":{"file":"plate.mp4"}});
    scene["materials"] = json!({"paint":{"inputs":{"base_color":{"image":"movie"}}}});
    scene["nodes"][0]["children"][0]["materials"] = json!(["paint"]);
    scene["nodes"][0]["children"][0]["time"] = json!({"offset":"1/4","speed":"3/2","duration":1});
    let fixture = Fixture::new(scene);
    std::fs::write(fixture.0.join("plate.mp4"), include_bytes!("../../vork-render/tests/fixtures/small-movie.mp4")).unwrap();
    near(&fixture.ask(json!([{"field":"images.movie.time","at":"1/6"}])), &json!([0.5]));
}

#[test]
fn camera_fit_shift_orthographic_and_cut_use_output_pixels() {
    let mut scene = triangle();
    scene["nodes"][0]["translation"] = json!([0, 0, 0]);
    scene["nodes"][1]["material"] = json!("optics");
    scene["materials"] = json!({"optics":{"program":"std/camera","inputs":{"projection":"ortho","fit":"vertical","ortho_scale":4,"shift":[0.1,0.2]}}});
    scene["nodes"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"camera","name":"behind","translation":[0,0,-5]}));
    scene["render"]["camera"] = json!("camera");
    scene["animation"] = json!([{"tracks":[{"path":["render","camera"],"interpolation":"STEP","keys":[[0,"camera"],[1,"behind"]]}]}]);
    let fixture = Fixture::new(scene);
    let result=fixture.ask(json!([{"node":"hero","read":"screen","at":[0,1]},
      {"node":"hero","read":"screen","at":1,"camera":"camera"},{"field":"render.camera","at":[0,1]}]));
    // Vertical extent = four metres; one metre = sixty pixels. Shift offsets
    // the optical centre by (-24,+48) pixels at this output resolution.
    pixel_enclosure(&result[0][0]["box"], [76., 108., 196., 228.]);
    near(&result[0][0]["depth"], &json!([5, 5]));
    assert_eq!(result[0][1], Value::Null);
    assert_eq!(result[1], result[0][0]);
    assert_eq!(result[2], json!(["camera", "behind"]));
}

#[test]
fn native_morph_tracks_use_zero_for_omitted_weights() {
    let mut scene = triangle();
    scene["buffers"]["delta"] = json!({"type":"vec3","data":[[0,0,0],[0,0,0],[0,2,0]]});
    scene["geometry"]["tri"]["morphs"] = json!({"grow":{"POSITION":"delta"}});
    scene["animation"] = json!([{"weight":0.5,"tracks":[
        {"path":["nodes","hero","morph_weights","grow"],"keys":[[0,0],[1,1]]}
    ]}]);
    let result = Fixture::new(scene).ask(json!([
        {"node":"camera","read":"transform"},
        {"field":"nodes.hero.morph_weights.grow","at":[0,0.5,1]},
        {"node":"hero","read":"bounds","at":1}
    ]));
    near(&result[0][14], &json!(5));
    near(&result[1], &json!([0,0.25,0.5]));
    near(&result[2], &json!([[1,-1,0],[3,2,0]]));
}

#[test]
fn native_skin_and_morph_are_evaluated_before_world_bounds() {
    let mut scene = triangle();
    scene["buffers"]["j"] = json!({"type":"uvec4","data":[[0,0,0,0],[0,0,0,0],[1,0,0,0]]});
    scene["buffers"]["w"] = json!({"type":"vec4","data":[[2,0,0,0],[1,0,0,0],[3,0,0,0]]});
    scene["buffers"]["bind"] = json!({"type":"mat4","data":[[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]]});
    scene["buffers"]["delta"] = json!({"type":"vec3","data":[[0,0,0],[0,0,0],[0,1,0]]});
    scene["geometry"]["tri"]["attributes"]["JOINTS_0"] = json!("j");
    scene["geometry"]["tri"]["attributes"]["WEIGHTS_0"] = json!("w");
    scene["geometry"]["tri"]["morphs"] = json!({"grow":{"POSITION":"delta"}});
    scene["nodes"][0]["children"][0]["skin"] =
        json!({"joints":["root","bend"],"inverse_bind_matrices":"bind"});
    scene["nodes"][0]["children"][0]["morph_weights"] = json!({"grow":0.5});
    scene["nodes"]
        .as_array_mut()
        .unwrap()
        .extend([json!({"name":"root"}), json!({"name":"bend"})]);
    scene["animation"] = json!([{"tracks":[{"path":["nodes","bend","translation"],"keys":[[0,[0,0,0]],[2,[0,0,2]]]}]}]);
    let fixture = Fixture::new(scene);
    let result = fixture.ask(json!([{"node":"hero","read":"bounds","at":[0,1]}]));
    // Skin palette is inverse(mesh world) * joint world * inverse bind.
    near(&result[0][0], &json!([[-1, -1, 0], [1, 1.5, 0]]));
    near(&result[0][1], &json!([[-1, -1, 0], [1, 1.5, 1]]));
}

#[test]
fn aperture_envelope_keeps_focus_plane_and_expands_defocus() {
    let mut scene = triangle();
    scene["nodes"][0]["translation"] = json!([0, 0, 0]);
    scene["nodes"][1]["material"] = json!("optics");
    scene["materials"] = json!({"optics":{"program":"std/camera","inputs":{"use_dof":true,"focus_distance":5,"aperture_fstop":1,"aperture_ratio":0.5}}});
    scene["animation"] = json!([{"tracks":[{"path":["materials","optics","inputs","focus_distance"],"keys":[[0,5],[1,10]]}]}]);
    let fixture = Fixture::new(scene);
    let result = fixture.ask(json!([{"node":"hero","read":"screen","at":[0,1]},
      {"field":"materials.optics.inputs.focus_distance","at":[0,1]}]));
    near(&result[1], &json!([5, 10]));
    let half = 800. / 9.;
    pixel_enclosure(
        &result[0][0]["box"],
        [160. - half, 120. - half, 160. + half, 120. + half],
    );
    pixel_enclosure(
        &result[0][1]["box"],
        [
            160. - half - 10. / 9.,
            120. - half - 5. / 9.,
            160. + half + 10. / 9.,
            120. + half + 5. / 9.,
        ],
    );
}

#[test]
fn screen_is_geometric_beyond_clip_planes_and_supports_orthographic_crossing() {
    let mut scene = triangle();
    scene["nodes"][0]["translation"] = json!([0, 0, 0]);
    scene["nodes"][1]["material"] = json!("optics");
    scene["materials"] =
        json!({"optics":{"program":"std/camera","inputs":{"clip_start":1,"clip_end":4}}});
    scene["animation"] = json!([{"tracks":[{"path":["nodes","hero","translation"],"keys":[[0,[0,0,0]],[1,[0,0,4.9]],[2,[0,0,10]]]}]}]);
    let fixture = Fixture::new(scene.clone());
    let values = fixture.ask(json!([{"node":"hero","read":"screen","at":[0,1,2]}]));
    assert!(values[0][0].is_object() && values[0][1].is_object());
    near(&values[0][0]["depth"], &json!([5, 5]));
    near(&values[0][1]["depth"], &json!([0.1, 0.1]));
    assert!(values[0][2].is_null());
    scene["animation"] = json!([]);
    scene["nodes"][1]["translation"] = json!([0, 0, 0]);
    scene["buffers"]["p"]["data"] = json!([[-1, -1, -1], [1, -1, 0], [0, 1, 1]]);
    scene["materials"]["optics"]["inputs"] =
        json!({"projection":"ortho","fit":"vertical","ortho_scale":4});
    let crossing = Fixture::new(scene);
    let values = crossing.ask(json!([{"node":"hero","read":"screen"}]));
    pixel_enclosure(&values[0]["box"], [100., 60., 220., 180.]);
    near(&values[0]["depth"], &json!([0, 1]));
}

#[test]
fn perspective_crossing_uses_the_authored_near_plane() {
    let mut scene = triangle();
    scene["nodes"][0]["translation"] = json!([0, 0, 0]);
    scene["nodes"][1]["translation"] = json!([0, 0, 0]);
    scene["nodes"][1]["material"] = json!("optics");
    scene["buffers"]["p"]["data"] = json!([[-1, -1, -1], [1, -1, 0], [0, 1, 1]]);
    scene["materials"] = json!({"optics":{"program":"std/camera","inputs":{"clip_start":0.25}}});
    let fixture = Fixture::new(scene);
    let result = fixture.ask(json!([{"node":"hero","read":"screen"}]));
    let half = 16000. / 9.;
    pixel_enclosure(
        &result[0]["box"],
        [160. - half, 120. - half, 160. + half, 120. + half],
    );
    near(&result[0]["depth"], &json!([0.25, 1]));
}

#[test]
fn forward_perspective_bounds_crossing_near_plane_are_clipped() {
    for plane in [4.25, 5., 5.75] {
        let mut scene = triangle();
        scene["nodes"][0]["translation"] = json!([0, 0, 0]);
        scene["nodes"][1]["material"] = json!("optics");
        scene["buffers"]["p"]["data"] = json!([[-1, -1, -1], [1, -1, 1], [0, 1, 0]]);
        scene["materials"] =
            json!({"optics":{"program":"std/camera","inputs":{"clip_start":plane}}});
        let fixture = Fixture::new(scene);
        let result = fixture.ask(json!([{"node":"hero","read":"screen"}]));
        let half = 4000. / (9. * plane);
        pixel_enclosure(
            &result[0]["box"],
            [160. - half, 120. - half, 160. + half, 120. + half],
        );
        near(&result[0]["depth"], &json!([plane, 6]));
    }
}

#[test]
fn imported_clip_skin_and_local_fields_share_the_sampled_pose() {
    let fixture = Fixture::new(json!({"version":2,"nodes":[
      {"type":"asset","name":"rig","file":"rig.gltf","translation":[2,0,0],"scale":[2,2,2]}],
      "animation":[{"clip":{"target":"rig","index":0}}]}));
    std::fs::write(
        fixture.0.join("rig.gltf"),
        include_str!("../../vork-render/tests/goldens/skinned-box.gltf"),
    )
    .unwrap();
    let result = fixture.ask(
        json!([{"field":"nodes.rig/joint.translation","at":[0,0.5,1]},
      {"node":"rig","read":"bounds","at":[0,1]},{"node":"rig/joint","read":"transform","at":0.5}]),
    );
    near(
        &result[0],
        &json!([[-0.7, 0, 0], [0, 0.3, 0], [0.7, 0.6, 0]]),
    );
    near(
        &result[1],
        &json!([
            [[-0.4, -1, -1], [1.6, 1, 1]],
            [[2.4, 0.2, -1], [4.4, 2.2, 1]]
        ]),
    );
    near(&result[2][12], &json!(2));
    near(&result[2][13], &json!(0.6));
}

#[test]
fn imported_morph_defaults_and_partial_named_tracks_match_explicit_zeroes() {
    for skinned in [false, true] {
        for animated in [false, true] {
            let mut answers = Vec::new();
            for explicit in [false, true] {
                let mut source: Value = serde_json::from_str(include_str!(
                    "../../vork-render/tests/goldens/skinned-box.gltf"
                ))
                .unwrap();
                source["nodes"][0]["name"] = json!("morphed");
                if !skinned {
                    source["nodes"][0].as_object_mut().unwrap().remove("skin");
                }
                let mesh = &mut source["meshes"][0];
                let position = mesh["primitives"][0]["attributes"]["POSITION"].clone();
                mesh["primitives"][0]["targets"] =
                    json!([{"POSITION":position},{"POSITION":position}]);
                mesh["extras"] = json!({"targetNames":["first","second"]});
                if explicit {
                    mesh["weights"] = json!([0, 0]);
                } else {
                    mesh.as_object_mut().unwrap().remove("weights");
                }
                source["nodes"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("weights");
                let mut scene = json!({"version":2,"nodes":[
                    {"type":"asset","name":"rig","file":"rig.gltf"}]});
                if animated {
                    scene["animation"] = json!([{"tracks":[{
                        "path":["nodes","rig","nodes","morphed","morph_weights","first"],
                        "keys":[[0,0],[1,0.5]]}]}]);
                }
                let fixture = Fixture::new(scene);
                std::fs::write(fixture.0.join("rig.gltf"), source.to_string()).unwrap();
                answers.push(fixture.ask(json!([{"node":"rig","read":"bounds","at":[0,1]}])));
            }
            near(&answers[0], &answers[1]);
            assert_eq!(answers[0][0][0] != answers[0][0][1], animated);
        }
    }
}

#[test]
fn gpu_written_geometry_refuses_only_dependent_answers() {
    let mut scene = triangle();
    scene["programs"] = json!({"move":{"source":"import vork; struct Inputs {}; void compute(ComputeContext ctx, Inputs i) { p_store(ctx.id.x,float3(0.)); }",
      "dispatch":3,"schedule":"frame"}});
    scene["materials"]["move"] = serde_json::json!({"program":"move","inputs":{"p":{"buffer":"p"}}});
    let fixture = Fixture::new(scene);
    near(
        &fixture.ask(json!([{"field":"nodes.hero.translation"}])),
        &json!([[0, 0, 0]]),
    );
    for question in [
        json!({"buffer":"p"}),
        json!({"buffer":"p","read":"count"}),
        json!({"node":"hero","read":"bounds"}),
        json!({"ray":{"origin":[2,0,5],"direction":[0,0,-1]}}),
    ] {
        let output = fixture.run(&json!([question]), true);
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
        assert!(
            stderr.contains("not built yet: this answer needs the GPU program"),
            "{stderr}"
        );
    }
}

#[test]
fn refusals_are_one_line_and_never_emit_partial_answers() {
    let fixture = Fixture::new(triangle());
    for (question, needle) in [
        (json!({"node":"","read":"bounds"}), "give the node a name"),
        (json!({"node":"absent","read":"transform"}), "node"),
        (json!({"node":"hero","read":"coverage"}), "not built yet"),
        (json!({"node":"hero","read":"luminance"}), "not built yet"),
        (json!({"node":"hero","read":"info"}), "property"),
        (json!({"node":"title","read":"size"}), "text address key with read size"),
        (json!({"node":"curve","read":"length"}), "path address key with read length"),
        (json!({"field":"nodes.hero.no_such_field"}), "field"),
        (json!({"buffer":"p","range":[2,2]}), "range"),
        (json!({"buffer":"p","file":"never.bin"}), "not built yet"),
        (
            json!({"node":"hero","read":"transform","instance":0}),
            "instance",
        ),
        (json!({"geometry":"tri"}), "not built yet"),
        (json!({"pixel":[1,2]}), "not built yet"),
        (json!({"ray":{"origin":[0,0,0]}}), "ray.direction is required"),
        (json!({"ray":{"origin":[0,0,0],"direction":[0,0,0]}}), "nonzero"),
        (json!({"ray":{"origin":[0,0],"direction":[0,0,1]}}), "three finite numbers"),
        (json!({"ray":{"origin":[0,0,0],"direction":[0,0,1],"max_distance":-1}}), "max_distance"),
        (json!({"ray":{"origin":[0,0,0],"direction":[0,0,1],"min_distance":1}}), "not a ray field"),
        (json!({"ray":{"origin":[0,0,0],"direction":[0,0,1]},"read":"hit"}), "property"),
        (json!({"ray":"hero"}), "ray must be"),
        (json!({"text":"title"}), "not built yet"),
        (json!({"path":"curve"}), "not built yet"),
        (json!({"audio":"voice"}), "window"),
        (json!({"audio":"voice","window":[0,0.01]}), "unknown node"),
        (json!({"image":"plate"}), "not built yet"),
    ] {
        let result = fixture.run(&json!([{"field":"version"},question]), true);
        assert!(!result.status.success(), "{question}");
        assert!(result.stdout.is_empty(), "{question}");
        let error = String::from_utf8_lossy(&result.stderr);
        assert_eq!(error.lines().count(), 1, "{question}: {error}");
        assert!(error.contains(needle), "{question}: {error}");
    }
    assert!(!fixture.0.join("never.bin").exists());
}

#[test]
#[cfg(not(target_os = "macos"))]
fn cached_update_notices_do_not_add_diagnostic_lines() {
    let fixture = Fixture::new(triangle());
    std::fs::create_dir_all(fixture.0.join("vork")).unwrap();
    let checked = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    std::fs::write(fixture.0.join("vork/update-notice.json"),
        json!({"checked":checked,"release":{"version":"999.0.0","vorkUpdate":{"reason":"cached test notice"}}}).to_string()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_vork"))
        .env_remove("CI")
        .env_remove("VORK_NO_UPDATE_NOTIFIER")
        .env("XDG_CACHE_HOME", &fixture.0)
        .env("LOCALAPPDATA", &fixture.0)
        .arg("ask")
        .arg(fixture.0.join("scene.json"))
        .arg(r#"[{"node":"hero","read":"coverage"}]"#)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(stderr.lines().count(), 1, "{stderr}");
    assert!(stderr.contains("not built yet"), "{stderr}");
}

#[test]
fn compositor_fields_preserve_nullable_values_in_output_and_captures() {
    for fields in [
        json!({}),
        json!({"name":null,"resolution":null}),
        json!({"name":"glow","resolution":0.5}),
        json!({"name":"glow","resolution":[80,60]}),
    ] {
        let mut scene = triangle();
        let mut entry = fields.clone();
        entry["material"] = json!("effect");
        scene["materials"] = json!({"effect":{"program":"std/bloom","inputs":{
            "source":{"channel":"color"},"original":{"channel":"color"}}}});
        scene["composition"]["space"] = "3d".into(); scene["composition"]["compositor"] = json!([entry]);
        scene["images"] = json!({"capture":{"composition":{"compositor":[entry]},"render":{
            "camera":"camera"}}});
        let fixture = Fixture::new(scene);
        for prefix in ["composition", "images.capture.composition"] {
            let value = fixture.ask(json!([
                {"field":format!("{prefix}.compositor.0.name")},
                {"field":format!("{prefix}.compositor.0.resolution")},
                {"field":format!("{prefix}.compositor")}
            ]));
            assert_eq!(value[0], fields["name"]);
            assert_eq!(value[1], fields["resolution"]);
            assert_eq!(value[2][0]["name"], fields["name"]);
            assert_eq!(value[2][0]["resolution"], fields["resolution"]);
            assert!(value[2][0].as_object().unwrap().contains_key("name"));
            assert!(value[2][0].as_object().unwrap().contains_key("resolution"));
        }
    }
}

#[test]
fn canvas_uses_sampled_geometry_and_layout_without_a_device() {
    let fixture = Fixture::new(json!({
        "version":2,"composition":{"space":"2d"},"render":{"resolution":[120,80]},
        "nodes":[{"name":"group","children":[
            {"type":"path","name":"bar","d":"M0 0 H40 V10 H0 Z","fill":"red"},
            {"type":"path","name":"curve","d":"M0 0 C0 40 60 40 60 0 Q80 20 100 0 Z","pathLength":1}
        ]},{"type":"text","name":"title","content":"Title","font":"font.ttf","font-size":20}],
        "animation":[{"tracks":[{"path":["nodes","group","translation"],"interpolation":"LINEAR",
            "keys":[[0,[10,20,0]],[1,[30,20,0]]]}]}]
    }));
    std::fs::write(
        fixture.0.join("font.ttf"),
        include_bytes!("../../vork-std/tests/fonts/LiberationSans-Regular.ttf"),
    )
    .unwrap();
    let answers = fixture.ask(json!([
        {"node":"bar","read":"transform","at":0.5},
        {"node":"bar","read":"bounds","at":[1,0.5,0]},
        {"node":"bar","read":"screen","at":0.5},
        {"text":"title","read":"size"},
        {"path":"curve","read":"length"}
    ]));
    near(
        &answers[0],
        &json!([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 20, 20, 0, 1]),
    );
    near(
        &answers[1],
        &json!([
            [[30, 20], [70, 30]],
            [[20, 20], [60, 30]],
            [[10, 20], [50, 30]]
        ]),
    );
    assert_eq!(answers[2], json!({"box":[20,20,60,30],"inside":1.0}));
    let text = &answers[3];
    assert_eq!(text["line_count"], 1);
    assert!(text["lines"][0]["baseline"].as_f64().unwrap() > 0.);
    near(&text["box"][1][0], &text["lines"][0]["advance"]);
    // Chromium SVGPathElement.getTotalLength() on the same closed cubic and quadratic.
    assert!((answers[4].as_f64().unwrap() - 241.0612335205078).abs() < 0.002);
    let refused = fixture.run(
        &json!([{"node":"bar","read":"bounds"},{"text":"bar","read":"size"}]),
        false,
    );
    assert!(!refused.status.success());
    assert!(refused.stdout.is_empty());
    assert_eq!(String::from_utf8_lossy(&refused.stderr).lines().count(), 1);
}

#[test]
#[ignore = "requires a real GPU and ffmpeg for the reference frame"]
fn canvas_bounds_match_drawn_text_and_stroke() {
    let fixture = Fixture::new(json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[320,128],"background":"white"},"nodes":[
        {"type":"text","name":"title","content":"Title","font":"font.ttf","font-size":48,
            "translation":[8,12,0],"fill":"black"},
        {"name":"lower","translation":[12,88,0],"children":[{"type":"path","name":"bar",
            "d":"M0 0 H180 V12 H0 Z","stroke":"black","stroke-width":4,"fill":"black"}]}]}));
    std::fs::write(
        fixture.0.join("font.ttf"),
        include_bytes!("../../vork-std/tests/fonts/LiberationSans-Regular.ttf"),
    )
    .unwrap();
    let answers =
        fixture.ask(json!([{"node":"title","read":"bounds"},{"node":"lower","read":"bounds"}]));
    let frame = fixture.0.join("frame.png");
    let output = Command::new(binary())
        .arg("render")
        .arg(fixture.0.join("scene.json"))
        .arg("--out")
        .arg(&frame)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let pixels = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&frame)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()
        .unwrap();
    assert!(pixels.status.success());
    assert_eq!(pixels.stdout.len(), 320 * 128 * 3);
    for (index, rows) in [(0, 0..80), (1, 80..128)] {
        let mut edges = [320, 128, 0, 0];
        for y in rows {
            for x in 0..320 {
                if pixels.stdout[(y * 320 + x) * 3] < 128 {
                    edges = [
                        edges[0].min(x),
                        edges[1].min(y),
                        edges[2].max(x + 1),
                        edges[3].max(y + 1),
                    ];
                }
            }
        }
        for (j, edge) in edges.into_iter().enumerate() {
            let measured = answers[index][j / 2][j % 2].as_f64().unwrap();
            assert!(
                (measured - edge as f64).abs() <= 2.,
                "item {index} edge {j}: {measured} vs {edge}"
            );
        }
    }
}

#[test]
fn canvas_bounds_keep_paths_on_both_sides_of_a_degenerate_fill() {
    let mut paths = (0..70)
        .map(|i| json!({"type":"path","d":"M0 0H4V4H0Z","fill":"red",
                        "translation":[i * 5, 2, 0]}))
        .collect::<Vec<_>>();
    paths[0]["name"] = json!("first");
    paths[35] = json!({"type":"path","d":"M0 0L4 0","fill":"red","translation":[175, 2, 0]});
    paths[69]["name"] = json!("last");
    let fixture = Fixture::new(json!({
        "version":2,"composition":{"space":"2d"},"render":{"resolution":[360,16]},
        "nodes":[{"name":"group","translation":[2,1,0],"children":paths}]
    }));
    let answers = fixture.ask(json!([
        {"node":"first","read":"bounds"},
        {"node":"last","read":"bounds"},
        {"node":"group","read":"bounds"}
    ]));
    near(&answers[0], &json!([[2,3],[6,7]]));
    near(&answers[1], &json!([[347,3],[351,7]]));
    near(&answers[2], &json!([[2,3],[351,7]]));
}

#[test]
fn canvas_time_lists_remeasure_styled_paths_and_reflow_text() {
    let fixture = Fixture::new(json!({
        "version":2,"composition":{"space":"2d"},"render":{"resolution":[200,100]},
        "nodes":[{"type":"path","name":"bar","d":"M0 0H10V10H0Z"},
                 {"type":"text","name":"title","content":"Title Title","font":"font.ttf","width":85}],
        "animation":[{"tracks":[
            {"path":["nodes","bar","d"],"keys":[[0,"M0 0H10V10H0Z"],[2,"M0 0H30V50H0Z"]]},
            {"path":["nodes","title","font-size"],"keys":[[0,16],[2,32]]}
        ]}]
    }));
    std::fs::write(fixture.0.join("font.ttf"), include_bytes!("../../vork-std/tests/fonts/LiberationSans-Regular.ttf")).unwrap();
    let answers = fixture.ask(json!([
        {"path":"bar","read":"length","at":[2,1,0]},
        {"text":"title","read":"size","at":[2,0,2]}
    ]));
    near(&answers[0], &json!([160,100,40]));
    let large = &answers[1][0];
    assert_eq!(large, &answers[1][2]);
    assert_eq!(large["line_count"], 2);
    assert_eq!(answers[1][1]["line_count"], 1);
    assert!(large["lines"][1]["baseline"].as_f64().unwrap() > large["lines"][0]["baseline"].as_f64().unwrap());
    assert!(large["lines"][0]["advance"].as_f64().unwrap() <= 85.);
}

#[test]
fn movie_info_reads_the_header_when_no_picture_decodes() {
    let fixture = Fixture::new(json!({"version":2,"composition":{"space":"2d"},"nodes":[],
        "images":{"film":{"file":"header.mp4"}}}));
    let path = fixture.0.join("header.mp4");
    let encoded = Command::new("ffmpeg").args(["-nostdin","-v","error","-f","lavfi","-i",
        "color=white:s=64x48:r=4:d=1","-c:v","libx264","-threads","1","-movflags","+faststart"])
        .arg(&path).status().unwrap();
    assert!(encoded.success());
    // Keep the stream and sample tables but erase all four encoded samples.
    let mut bytes = std::fs::read(&path).unwrap();
    let payload = bytes.windows(4).position(|w| w == b"mdat").unwrap() + 4;
    bytes[payload..].fill(0);
    std::fs::write(path, bytes).unwrap();
    assert_eq!(fixture.ask(json!([{"image":"film","read":"info"}])),
        json!([{"width":64,"height":48,"fps":4,"duration":1.0}]));
}

#[test]
fn canvas_image_info_reads_stills_and_samples_sequence_time() {
    let fixture = Fixture::new(json!({
        "version":2, "composition":{"space":"2d"}, "render":{"fps":2},
        "images":{"still":{"file":"frame.03.png"},"clip":{"file":"frame.%02d.png"}},
        "nodes":[{"type":"path","name":"picture","d":"M0 0H10V10H0Z","fill":{"image":"still"}}],
        "animation":[{"tracks":[
            {"path":["images","clip","time"],"keys":[[0,0],[1,"1/2"]]},
            {"path":["nodes","picture","translation"],"keys":[[0,[0,0,0]],[1,[10,0,0]]]}
        ]}]
    }));
    let one_pixel = [
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82,
        0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0, 31, 21, 196,
        137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 240,
        31, 0, 5, 0, 1, 255, 137, 153, 61, 29, 0, 0, 0, 0, 73, 69,
        78, 68, 174, 66, 96, 130,
    ];
    std::fs::write(fixture.0.join("frame.03.png"), one_pixel).unwrap();
    std::fs::write(fixture.0.join("frame.04.png"), THREE_BY_TWO_PNG).unwrap();
    let answers = fixture.ask(json!([
        {"node":"picture","read":"bounds","at":0},
        {"image":"still","read":"info"},
        {"image":"clip","read":"info","at":[0,"999/1000",1]},
        {"node":"picture","read":"bounds","at":1}
    ]));
    assert_eq!(answers[0], json!([[0.0,0.0],[10.0,10.0]]));
    assert_eq!(answers[1], json!({"width":1,"height":1}));
    assert_eq!(answers[2], json!([
        {"width":1,"height":1},{"width":1,"height":1},{"width":3,"height":2}
    ]));
    assert_eq!(answers[3], json!([[10.0,0.0],[20.0,10.0]]));
}

#[test]
fn simulated_buffer_reads_are_admitted_before_any_device_work() {
    // The fixture has no device: each refusal here happens before one is needed.
    let fixture = Fixture::new(json!({"version":2,"nodes":[{"type":"camera"}],
        "buffers":{"grid":{"type":"vec3","dims":[64,64,64]},"painted":{"type":"u32","dims":[1,1,1]}},
        "simulation":{"t0":0,"dt":0.125,"seed":1,"state":["grid"],"init":["fill"],"steps":["fill"]},
        "materials":{"fill":{"program":"fill","inputs":{"grid":{"buffer":"grid"}}},
            "paint":{"program":"paint","inputs":{"painted":{"buffer":"painted"}}}},
        "programs":{
            "fill":{"dispatch":262144,"schedule":"simulation","source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { grid_store(c.id.x, float3(1.)); }"},
            "paint":{"dispatch":1,"schedule":"frame","source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { painted_store(0, 7); }"}}}));
    for (question, needles) in [
        (json!({"buffer":"grid"}), vec!["786432 values, over the 262144-value limit", "range [first,count]"]),
        (json!({"buffer":"grid","range":[0,65536],"at":[1,2]}), vec!["393216 values"]),
        (json!({"buffer":"painted"}), vec!["not built yet: this answer needs the GPU program writing buffer \"painted\"", "simulation.state"]),
    ] {
        let output = fixture.run(&json!([{"field":"version"}, question]), true);
        assert!(!output.status.success(), "{question}");
        assert!(output.stdout.is_empty(), "{question}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
        for needle in needles {
            assert!(stderr.contains(needle), "{question}: {stderr}");
        }
    }
}

#[test]
fn rigid_attempt_scratch_refuses_before_any_device_work() {
    let request = json!({
        "scene": {"version": 2, "render": {"duration": 1},
            "geometry": {"piece": {"attributes": {
                "POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]},
                "NORMAL": {"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1]]}}}},
            "nodes": [{"type": "camera", "name": "camera"},
                {"type": "mesh", "name": "floor", "geometry": "piece", "translation": [0, -0.25, 0]}]},
        "options": {"name": "rig", "dt": "1/60", "body": [{"geometry": "piece", "mass": 1, "friction": 0.5,
            "translation": [0, 0.5, 0], "shape": {"type": "sphere", "radius": 0.1}}],
            "collider": [{"node": "floor", "friction": 0.5, "shape": {"type": "box", "size": [4, 0.5, 4]}}]}
    });
    let scene = vork_std::sim::evaluate("rigid", &request.to_string()).unwrap()["scene"].clone();
    let scratch = scene["simulation"]["state"].as_array().unwrap().iter()
        .filter_map(Value::as_str).find(|name| name.ends_with("safe_interval")).unwrap().to_owned();
    let fixture = Fixture::new(scene);
    let output = fixture.run(&json!([{"buffer": scratch, "read": "count", "at": 1}]), true);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("rigid solver scratch") && stderr.contains(&scratch), "{stderr}");
}

/// Every std shape and a few transforms, spread along X so each ray meets one shape.
fn shapes() -> Value {
    json!({"version":2,"nodes":[
        {"type":"mesh","name":"box","geometry":{"std":"box","size":[2,2,2]}},
        {"type":"mesh","name":"grid","translation":[10,0,0],"geometry":{"std":"grid","size":[4,4]}},
        {"type":"mesh","name":"cylinder","translation":[20,0,0],"geometry":{"std":"cylinder","radius":1,"height":2}},
        {"type":"mesh","name":"cone","translation":[30,0,0],"geometry":{"std":"cone","radius":1,"height":2}},
        {"type":"mesh","name":"sphere","translation":[40,0,0],"geometry":{"std":"sphere","radius":1}},
        {"type":"mesh","name":"torus","translation":[50,0,0],"geometry":{"std":"torus","radius":1,"tube":0.25}},
        {"type":"mesh","name":"capsule","translation":[60,0,0],"geometry":{"std":"capsule","radius":0.5,"height":2}},
        {"type":"camera","name":"camera","translation":[0,0,10]},
        {"type":"light","name":"panel","shape":"rectangle","size":4,"translation":[0,0,3]}]})
}

fn ray(origin: [f64; 3], direction: [f64; 3]) -> Value {
    json!({"ray":{"origin":origin,"direction":direction}})
}

/// A hit on `node` at `point`. A flat face has exactly `normal`; a facet of a
/// curved std shape leans from the smooth `normal` by less than 18 degrees.
fn hit(answer: &Value, node: &str, point: [f64; 3], normal: [f64; 3], facet: bool) {
    assert_eq!(answer["node"], node, "{answer}");
    let vector = |key: &str| -> [f64; 3] { std::array::from_fn(|i| answer[key][i].as_f64().unwrap()) };
    let (p, n) = (vector("point"), vector("normal"));
    for i in 0..3 {
        assert!((p[i] - point[i]).abs() <= 1e-5, "point {answer} != {point:?}");
        assert!(facet || (n[i] - normal[i]).abs() <= 1e-5, "normal {answer} != {normal:?}");
    }
    let length = n.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((length - 1.).abs() < 1e-5, "{answer}");
    let cosine = (0..3).map(|i| n[i] * normal[i]).sum::<f64>();
    assert!(cosine > 0.95, "normal {answer} != {normal:?}");
}

#[test]
fn rays_hit_each_std_shape_at_its_surface_facing_the_origin() {
    let fixture = Fixture::new(shapes());
    let answers = fixture.ask(json!([
        ray([0.3, 0.2, 5.], [0., 0., -1.]),
        ray([10.5, 3., 0.25], [0., -2., 0.]),
        ray([10.5, -2., 0.25], [0., 1., 0.]),
        ray([20.2, 5., 0.1], [0., -1., 0.]),
        ray([20., 0.3, 5.], [0., 0., -1.]),
        ray([30.2, -5., 0.1], [0., 1., 0.]),
        ray([30., 0., 5.], [0., 0., -1.]),
        ray([40., 0., 5.], [0., 0., -1.]),
        ray([40., 5., 0.], [0., -1., 0.]),
        ray([51., 5., 0.], [0., -1., 0.]),
        ray([50., 5., 0.], [0., -1., 0.]),
        ray([60., 5., 0.], [0., -1., 0.]),
        ray([60., 0.5, 5.], [0., 0., -1.]),
    ]));
    // Flat faces and caps are exact; a vertex or edge on the ray gives an exact point.
    hit(&answers[0], "box", [0.3, 0.2, 1.], [0., 0., 1.], false);
    assert_eq!(answers[0]["distance"], 4.0, "{answers}");
    hit(&answers[1], "grid", [10.5, 0., 0.25], [0., 1., 0.], false);
    assert_eq!(answers[1]["distance"], 3.0, "{answers}");
    // From below, the normal faces the origin.
    hit(&answers[2], "grid", [10.5, 0., 0.25], [0., -1., 0.], false);
    hit(&answers[3], "cylinder", [20.2, 1., 0.1], [0., 1., 0.], false);
    hit(&answers[5], "cone", [30.2, -1., 0.1], [0., -1., 0.], false);
    // Curved sides are their triangles: the facet normal leans by up to half a segment.
    hit(&answers[4], "cylinder", [20., 0.3, 1.], [0., 0., 1.], true);
    let slope = 1. / 5f64.sqrt();
    hit(&answers[6], "cone", [30., 0., 0.5], [0., slope, 2. * slope], true);
    hit(&answers[7], "sphere", [40., 0., 1.], [0., 0., 1.], true);
    hit(&answers[8], "sphere", [40., 1., 0.], [0., 1., 0.], true);
    hit(&answers[9], "torus", [51., 0.25, 0.], [0., 1., 0.], true);
    assert_eq!(answers[10], Value::Null, "the ray passes through the hole");
    hit(&answers[11], "capsule", [60., 1., 0.], [0., 1., 0.], true);
    hit(&answers[12], "capsule", [60., 0.5, 0.5], [0., 0., 1.], true);
    for answer in answers.as_array().unwrap().iter().filter(|a| !a.is_null()) {
        assert_eq!(answer.as_object().unwrap().len(), 4, "{answer}");
        assert!(answer["distance"].as_f64().unwrap() > 0., "{answer}");
    }
}

#[test]
fn rays_take_the_nearest_drawn_surface_within_their_length() {
    let fixture = Fixture::new(json!({"version":2,"nodes":[
        {"type":"mesh","name":"far","translation":[0,0,-4],"geometry":{"std":"box","size":[2,2,2]}},
        {"type":"mesh","name":"near","geometry":{"std":"box","size":[2,2,2]}},
        {"type":"mesh","name":"hidden","visible":false,"translation":[0,0,3],"geometry":{"std":"box","size":[2,2,2]}},
        {"name":"hidden_group","visible":false,"translation":[0,0,6],"children":[
            {"type":"mesh","name":"hidden_child","geometry":{"std":"box","size":[2,2,2]}}]},
        {"type":"mesh","name":"flat","scale":[1,0,1],"translation":[0,0,8],"geometry":{"std":"box","size":[2,2,2]}},
        {"type":"camera","name":"camera","translation":[0,0,4]},
        {"type":"light","name":"bulb","shape":"point","radius":0.5,"translation":[0,0,2]},
        {"name":"empty","translation":[0,0,1.5]}]}));
    let answers = fixture.ask(json!([
        ray([0.5, 0.5, 20.], [0., 0., -1.]),
        ray([0.5, 0.5, -20.], [0., 0., 1.]),
        {"ray":{"origin":[0.5,0.5,20],"direction":[0,0,-1],"max_distance":18.5}},
        {"ray":{"origin":[0.5,0.5,20],"direction":[0,0,-1],"max_distance":19}},
        ray([0.5, 5., 20.], [0., 0., -1.]),
        ray([0., 0., 0.], [0., 0., -1.]),
    ]));
    hit(&answers[0], "near", [0.5, 0.5, 1.], [0., 0., 1.], false);
    assert_eq!(answers[0]["distance"], 19.0);
    hit(&answers[1], "far", [0.5, 0.5, -5.], [0., 0., -1.], false);
    assert_eq!(answers[2], Value::Null, "{answers}");
    hit(&answers[3], "near", [0.5, 0.5, 1.], [0., 0., 1.], false);
    assert_eq!(answers[4], Value::Null, "{answers}");
    // From inside a closed mesh, the far wall faces back toward the origin.
    hit(&answers[5], "near", [0., 0., -1.], [0., 0., 1.], false);
}

#[test]
fn rays_follow_animation_nesting_instances_and_assets() {
    let f = Fixture::new(json!({"version":2,
        "buffers":{"offsets":{"type":"vec3","data":[[0,0,0],[3,0,0],[6,0,0]]}},
        "nodes":[
            {"type":"mesh","name":"mover","geometry":{"std":"box","size":[1,1,1]}},
            {"name":"arm","translation":[0,10,0],"rotation":{"euler":[0,std::f64::consts::FRAC_PI_2,0]},"scale":[2,2,2],
             "children":[{"type":"mesh","name":"hand","translation":[1,0,0],"geometry":{"std":"box","size":[1,1,1]}}]},
            {"type":"mesh","name":"crowd","translation":[0,20,0],"geometry":{"std":"box","size":[1,1,1]},
             "instances":{"attributes":{"TRANSLATION":"offsets"}}},
            {"type":"asset","name":"bottle","file":"original.gltf","translation":[0,30,-1],"scale":[2,2,2],
             "nodes":{"Cap":{"visible":false}}}],
        "animation":[{"tracks":[{"path":["nodes","mover","translation"],"keys":[[0,[0,0,0]],[1,[0,0,-2]]]}]}]}));
    std::fs::write(f.0.join("original.gltf"), include_str!("fixtures/ask-asset/primitive-materials.gltf")).unwrap();
    let answers = f.ask(json!([
        {"ray":{"origin":[0.1,0.2,5],"direction":[0,0,-1]},"at":[0,1]},
        {"ray":{"origin":[0.1,0.2,5],"direction":[0,0,-1]},"at":0.5},
        ray([0.25, 10.5, 5.], [0., 0., -1.]),
        ray([3.2, 20.1, 5.], [0., 0., -1.]),
        ray([4.5, 20.1, 5.], [0., 0., -1.]),
        ray([4.5, 30.5, 5.], [0., 0., -1.]),
        ray([0.5, 30.5, 5.], [0., 0., -1.]),
    ]));
    // The same ray meets the box where it is at each time.
    hit(&answers[0][0], "mover", [0.1, 0.2, 0.5], [0., 0., 1.], false);
    hit(&answers[0][1], "mover", [0.1, 0.2, -1.5], [0., 0., 1.], false);
    assert_eq!(answers[0][1]["distance"], 6.5);
    hit(&answers[1], "mover", [0.1, 0.2, -0.5], [0., 0., 1.], false);
    // A quarter turn about Y and a scale of 2 put the child at z=-2, one metre deep.
    hit(&answers[2], "hand", [0.25, 10.5, -1.], [0., 0., 1.], false);
    hit(&answers[3], "crowd", [3.2, 20.1, 0.5], [0., 0., 1.], false);
    assert_eq!(answers[3]["instance"], 1, "{answers}");
    assert_eq!(answers[4], Value::Null, "between instances");
    // Imported nodes answer with their scene names; an override hides one.
    hit(&answers[5], "bottle/Body copy", [4.5, 30.5, -1.], [0., 0., 1.], false);
    hit(&answers[6], "bottle/Body", [0.5, 30.5, -1.], [0., 0., 1.], false);
}

#[test]
fn rays_refuse_geometry_without_triangles_only_where_it_could_be_nearer() {
    let mut scene = shapes();
    scene["buffers"] = json!({"strand":{"type":"vec3","data":[[0,0,3],[0,1,3],[0,2,3],[0,3,3]]},
        "widths":{"type":"f32","data":[0.1,0.1,0.1,0.1]},"counts":{"type":"u32","data":[4]}});
    scene["geometry"] = json!({"hair":{"topology":"curves","attributes":{"POSITION":"strand"},"widths":"widths","curve_vertex_counts":"counts"}});
    scene["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","name":"hair","geometry":"hair"}));
    let fixture = Fixture::new(scene);
    // Behind the box, or off to the side, the curve cannot be the answer.
    let answers = fixture.ask(json!([ray([0., 0.2, -5.], [0., 0., 1.]), ray([0.3, -0.5, 5.], [0., 0., -1.])]));
    hit(&answers[0], "box", [0., 0.2, -1.], [0., 0., -1.], false);
    hit(&answers[1], "box", [0.3, -0.5, 1.], [0., 0., 1.], false);
    let output = fixture.run(&json!([ray([0., 1., 5.], [0., 0., -1.])]), true);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(stderr.lines().count(), 1, "{stderr}");
    assert!(stderr.contains("not built yet: ray hits on curves geometry; node \"hair\""), "{stderr}");
}

#[test]
fn rays_and_extras_need_a_3d_scene() {
    let canvas = Fixture::new(json!({"version":2,"composition":{"space":"2d"},"nodes":[{"name":"group"}]}));
    let output = canvas.run(&json!([ray([0., 0., 5.], [0., 0., -1.])]), true);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("rays require a 3D scene"));
}

#[test]
fn node_extras_are_kept_and_read_back_as_authored() {
    let extras = json!({"vp_id":"obj_01JD5Y8V9P3T2Q7W4X6Z8C0B1N","n":1.5,"tags":["a","b"],
        "nested":{"render":{"compositor":["x"]},"children":[{"extras":1}]}});
    let fixture = Fixture::new(json!({"version":2,"nodes":[
        {"name":"group","extras":{"vp_id":"obj_group"},"children":[
            {"type":"mesh","name":"hero","geometry":{"std":"box"},"extras":extras}]},
        {"type":"camera","name":"camera","translation":[0,0,5],"extras":{}},
        {"type":"light","name":"key","shape":"point","extras":null}]}));
    let answers = fixture.ask(json!([
        {"field":"nodes.hero.extras"},
        {"field":"nodes.hero.extras.vp_id"},
        {"field":"nodes"},
        {"field":"nodes.camera.extras"},
    ]));
    assert_eq!(answers[0], extras);
    assert_eq!(answers[1], "obj_01JD5Y8V9P3T2Q7W4X6Z8C0B1N");
    assert_eq!(answers[2][0]["extras"], json!({"vp_id":"obj_group"}));
    assert_eq!(answers[2][0]["children"][0]["extras"], extras);
    assert_eq!(answers[3], json!({}));
    // extras: null reads back as no extras.
    assert!(answers[2][2].get("extras").is_none(), "{answers}");
    let refused = Fixture::new(json!({"version":2,"nodes":[{"name":"hero","extras":[1]}]}));
    let output = refused.run(&json!([{"field":"nodes.hero.extras"}]), true);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("extras"), "{stderr}");
}
