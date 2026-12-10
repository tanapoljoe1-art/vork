//! A kept-alive worker keeps its device and installation across whole-document
//! reopens that only change values, and its pictures are byte-identical to
//! one-shot renders of the same documents.
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};

mod support;
#[path = "support/render_refusals.rs"]
mod render_refusals;
use support::binary;

fn scene(energy: f32, ball: f32) -> serde_json::Value {
    serde_json::json!({"version":2,"render":{"resolution":[64,48],"duration":1},"nodes":[
        {"type":"mesh","name":"ball","translation":[0,0.5,0],"geometry":{"std":"sphere","radius":ball,"segments":24,"rings":12},
            "materials":[{"inputs":{"base_color":[0.8,0.3,0.2],"specular_roughness":0.4}}]},
        {"type":"mesh","name":"floor","geometry":{"std":"grid","size":[20,20]},"materials":[{"inputs":{"base_color":[0.5,0.5,0.5],"specular_roughness":0.7}}]},
        {"type":"light","name":"key","shape":"point","translation":[1.5,3,2],"energy":energy,"radius":0,"color":[1,0.9,0.8]},
        {"type":"camera","name":"cam","translation":[0,1.2,3.5]}]})
}
/// The scene with two unnamed compositor entries whose order changes the picture.
fn composited(order: [&str; 2]) -> serde_json::Value {
    let mut document = scene(140., 0.5);
    document["programs"] = serde_json::json!({
        "offset": {"source": "struct Inputs { float amount=0.1; }; float4 composite(CompositeContext ctx, Inputs inputs) { float4 c=compositor_sample(ctx.uv); return float4(c.rgb+inputs.amount,c.a); }"},
        "gain": {"source": "struct Inputs { float gain=0.5; }; float4 composite(CompositeContext ctx, Inputs inputs) { float4 c=compositor_sample(ctx.uv); return float4(c.rgb*inputs.gain,c.a); }"}});
    document["materials"] = serde_json::json!({"offset": {"program": "offset"}, "gain": {"program": "gain"}});
    document["composition"]["space"] = "3d".into(); document["composition"]["compositor"] = serde_json::json!(order);
    document
}
const RENDER_ARGS: [&str; 6] = ["--profile", "std/draft", "--set", "samples=1", "--set", "denoise=false"];

fn cold_with(root: &Path, document: &serde_json::Value, name: &str, extra: &[&str]) -> Vec<u8> {
    let scene_path = root.join(format!("{name}.json"));
    std::fs::write(&scene_path, serde_json::to_vec(document).unwrap()).unwrap();
    let out = root.join(format!("{name}.png"));
    let output = Command::new(binary()).arg("render").arg(&scene_path).args(RENDER_ARGS).args(extra)
        .arg("--out").arg(&out).stdout(Stdio::piped()).stderr(Stdio::piped()).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    std::fs::read(out).unwrap()
}
fn cold(root: &Path, document: &serde_json::Value, name: &str) -> Vec<u8> { cold_with(root, document, name, &[]) }
/// The one-shot CLI's error line for a scene path, without the `Error: ` prefix.
fn cold_error(scene_path: &Path) -> String {
    let output = Command::new(binary()).arg("render").arg(scene_path).args(RENDER_ARGS)
        .arg("--out").arg(scene_path.with_extension("png")).stdout(Stdio::piped()).stderr(Stdio::piped()).output().unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    stderr.lines().find_map(|line| line.strip_prefix("Error: ")).unwrap_or_else(|| panic!("no error line in {stderr}")).to_owned()
}

struct Session { child: std::process::Child, replies: BufReader<std::process::ChildStdout> }
impl Session {
    fn start() -> Self {
        Self::command(Command::new(binary()))
    }
    fn profiled(log: &Path) -> Self {
        let mut command = Command::new(binary());
        command.env("MODA_RENDER_PROFILE", "1").stderr(std::fs::File::create(log).unwrap());
        Self::command(command)
    }
    fn command(mut command: Command) -> Self {
        let mut child = command.arg("session")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let replies = BufReader::new(child.stdout.take().unwrap());
        Self { child, replies }
    }
    fn send(&mut self, request: serde_json::Value) -> serde_json::Value {
        self.write(&request);
        self.read(&request["id"])
    }
    fn write(&mut self, request: &serde_json::Value) {
        let stdin = self.child.stdin.as_mut().unwrap();
        writeln!(stdin, "{request}").unwrap();
        stdin.flush().unwrap();
    }
    fn read(&mut self, id: &serde_json::Value) -> serde_json::Value {
        let mut line = String::new();
        assert!(self.replies.read_line(&mut line).unwrap() > 0, "worker closed stdout before reply {id}");
        let reply = vork_scene::diagnostics::read_value(line.as_bytes()).unwrap();
        assert_eq!(&reply["id"], id, "{reply}");
        reply
    }
    /// Open the whole document in memory; `base` is where its relative files live.
    fn open(&mut self, id: u32, document: &serde_json::Value, base: &Path) -> serde_json::Value {
        self.send(serde_json::json!({"id": id, "op": "open", "document": document, "base": base}))
    }
    fn render(&mut self, id: u32, out: &Path) -> serde_json::Value {
        let reply = self.send(serde_json::json!({"id": id, "op": "render", "out": out, "profile": "std/draft",
            "set": {"samples": 1, "denoise": false}}));
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["frames"], 1, "{reply}");
        assert_eq!(reply["provisional"], false, "{reply}");
        reply
    }
}

/// A request line that is not UTF-8 (a Latin-1 file name, say) is refused like
/// any malformed request; the session answers it and keeps serving.
#[test]
fn a_request_that_is_not_utf8_is_refused_and_the_session_continues() {
    let mut session = Session::start();
    let stdin = session.child.stdin.as_mut().unwrap();
    stdin.write_all(b"{\"id\":1,\"op\":\"open\",\"scene\":\"caf\xe9.json\"}\n").unwrap();
    stdin.flush().unwrap();
    let refused = session.read(&serde_json::json!(1));
    assert_eq!(refused["ok"], false, "{refused}");
    assert_eq!(refused["kind"], "usage", "{refused}");
    assert!(refused["error"].as_str().unwrap().contains("request is not UTF-8 text"), "{refused}");
    assert_eq!(session.send(serde_json::json!({"id": 2, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn profile_read_error_names_working_directory() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let nested = root.join("nested");
    std::fs::create_dir(&nested).unwrap();
    let source = nested.join("scene.json");
    std::fs::write(&source, r#"{"version":2,"render":{"duration":1},"nodes":[{"type":"camera"}]}"#).unwrap();
    std::fs::write(nested.join("look.json"), r#"{"version":1,"base":"std/previs"}"#).unwrap();

    let mut command = Command::new(binary());
    command.current_dir(&root);
    let mut session = Session::command(command);
    let opened = session.send(json!({"id":1,"op":"open","scene":"nested/scene.json"}));
    assert_eq!(opened["ok"], true, "{opened}");
    let rejected = session.send(json!({"id":2,"op":"render","profile":"look.json","out":"session.wav"}));
    assert_eq!(rejected["kind"], "usage", "{rejected}");
    let expected = format!("read profile look.json (relative to working directory {})", root.display());
    assert!(rejected["error"].as_str().unwrap().contains(&expected), "{rejected}");

    let one_shot = Command::new(binary()).current_dir(&root)
        .args(["render", "nested/scene.json", "--profile", "look.json", "--out", "fresh.wav"])
        .output().unwrap();
    assert_eq!(one_shot.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&one_shot.stderr);
    assert!(stderr.contains(&expected), "{stderr}");

    let rendered = session.send(json!({"id":3,"op":"render","profile":"nested/look.json","out":"session.wav"}));
    assert_eq!(rendered["ok"], true, "{rendered}");
    assert_eq!(session.send(json!({"id":4,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

fn assert_open(mut reply: serde_json::Value, expected: serde_json::Value) {
    let preparation = reply.as_object_mut().unwrap().remove("_internal").expect("open preparation");
    assert_eq!(preparation["revision"], expected["revision"]);
    assert_eq!(reply, expected);
}

#[test]
fn picture_admission_matches_across_commands() {
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("multiple.json");
    let out = root.path().join("side.png");
    let mut document = scene(140., 0.5);
    document["nodes"].as_array_mut().unwrap().push(
        json!({"type":"camera","name":"side","translation":[1.2,1.1,3.5]}),
    );
    std::fs::write(&source, document.to_string()).unwrap();
    let mut session = Session::start();
    assert_eq!(session.send(json!({"id":1,"op":"open","scene":source}))["ok"], true);
    let gpu = std::env::var("VORK_GPU_TESTS").as_deref() == Ok("1");
    // An ordinary still may seek past duration. Only certified simulation times are bounded.
    for (profile, settings, at, bad_edit, succeeds) in [
        (vork_scene::DEFAULT_PROFILE, json!({}), 0, true, false),
        ("std/previs", json!({}), 0, false, false),
        ("std/path", json!({"camera":"missing"}), 0, false, false),
        ("std/unknown", json!({}), 0, false, false),
        ("std/previs", json!({"camera":"side","fps":12,"resolution":[32,24]}), 2, false, true),
        ("std/path", json!({"camera":"side","samples":1,"denoise":false}), 0, false, true),
    ] {
        if succeeds && !gpu { continue; }
        let source = if bad_edit { root.path().join("bad-edit.json") } else { source.clone() };
        let reply = if bad_edit {
            let mut edited = document.clone();
            edited["nodes"][2]["energy"] = json!(-1);
            std::fs::write(&source, edited.to_string()).unwrap();
            session.send(json!({"id":2,"op":"open","scene":source}))
        } else {
            session.send(json!({"id":2,"op":"render","out":out,"profile":profile,"set":settings,"at":at}))
        };
        assert_eq!(reply["ok"], succeeds, "{reply}");
        let pixels = succeeds.then(|| std::fs::read(&out).unwrap());
        for op in ["check", "render"] {
            let mut command = Command::new(binary());
            command.arg(op).arg(&source).args(["--profile", profile]);
            if op == "render" { command.arg("--out").arg(&out).arg("--at").arg(at.to_string()); }
            for (key, value) in settings.as_object().unwrap() {
                command.arg("--set").arg(format!("{key}={value}"));
            }
            let output = command.output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.success(), succeeds, "{op}: {stderr}");
            if !succeeds {
                let (_, error) = stderr.split_once("Error: ").expect("CLI diagnostic");
                let error = error.trim_end();
                let session_error = reply["error"].as_str().expect("session diagnostic");
                let source_context = format!("load scene {}: ", source.display());
                let diagnostic = if bad_edit {
                    assert_eq!(error, format!("{source_context}invalid light radiance"));
                    error
                } else if profile == "std/previs" && settings == json!({}) {
                    assert!(error.contains("requires render.camera"), "{op}: {error}");
                    error.strip_prefix(&source_context).unwrap_or(error)
                } else { error };
                assert_eq!(session_error, diagnostic, "{op}: {settings}");
            } else if op == "render" {
                let meta: serde_json::Value = serde_json::from_slice(
                    &std::fs::read(root.path().join("side.png.meta.json")).unwrap()).unwrap();
                assert_eq!(meta["frames"][0]["camera"], "side");
                assert_eq!(std::fs::read(&out).unwrap(), *pixels.as_ref().unwrap());
            }
        }
    }
    if gpu {
        // Reopen prepares the revision independently of the previous delivery.
        // An explicit render still validates its range using the overridden rate.
        let look = json!({"id":3,"op":"render","out":out,"profile":"std/previs",
            "set":{"camera":"side","fps":12},"frame_start":6,"frame_end":6});
        let prior = session.send(look.clone());
        assert_eq!(prior["ok"], true, "{prior}");
        document["render"]["duration"] = json!(0.25);
        let shorter = root.path().join("shorter.json");
        std::fs::write(&shorter, document.to_string()).unwrap();
        let reopened = session.send(json!({"id":4,"op":"open","scene":shorter}));
        assert_eq!(reopened["revision"], prior["revision"].as_u64().unwrap() + 1, "{reopened}");
        let rejected = session.send(look.clone());
        let cli = Command::new(binary()).arg("render").arg(&shorter).arg("--out").arg(&out)
            .args(["--profile","std/previs","--set","camera=side","--set","fps=12",
                "--frame-start","6","--frame-end","6"]).output().unwrap();
        assert_eq!(cli.status.code(), Some(2), "{rejected}");
        assert_eq!(rejected["kind"], "usage", "{rejected}");
        let stderr = String::from_utf8(cli.stderr).unwrap();
        assert_eq!(rejected["error"], stderr.split_once("Error: ").unwrap().1.trim_end());
        let mut next_look = look;
        next_look["frame_start"] = json!(2);
        next_look["frame_end"] = json!(2);
        let next = session.send(next_look);
        assert_eq!(next["revision"], reopened["revision"], "{next}");
        assert_eq!(next["install_reused"], true, "{next}");
    }
    session.send(json!({"id":3,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn unknown_render_set_key_is_an_invalid_request() {
    use serde_json::json;
    let mut session = Session::start();
    let reply = session.send(json!({"id":1,"op":"render","out":"unused.png","set":{"unknown":1}}));
    assert_eq!(reply["kind"], "usage", "{reply}");
    assert_eq!(reply["code"], "invalid_request", "{reply}");
    assert!(reply["error"].as_str().unwrap().contains("unknown render-call field unknown"), "{reply}");
    session.send(json!({"id":2,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn ask_device_setup_failure_keeps_its_wire_code() {
    use serde_json::json;
    let mut command = Command::new(binary());
    command.env("VORK_GPU", "no-such-device");
    let mut session = Session::command(command);
    let document = json!({"version":2,"nodes":[{"type":"camera"}],
        "buffers":{"grid":{"type":"f32","data":[0]}},
        "simulation":{"t0":0,"dt":0.125,"seed":1,"state":["grid"],"init":["fill"],"steps":["fill"]},
        "materials":{"fill":{"program":"fill","inputs":{"grid":{"buffer":"grid"}}}},
        "programs":{"fill":{"dispatch":1,"schedule":"simulation",
            "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { grid_store(0, 1.); }"}}});
    let opened = session.send(json!({"id":1,"op":"open","document":document}));
    assert_eq!(opened["ok"], true, "{opened}");
    let reply = session.send(json!({"id":2,"op":"ask","questions":[{"buffer":"grid","at":0}]}));
    assert_eq!(reply["code"], "setup_failure", "{reply}");
    let message = reply["error"].as_str().unwrap();
    assert!(message.contains("no-such-device") && message.contains("vork setup"), "{reply}");
    assert_eq!(message.lines().count(), 1);
    session.send(json!({"id":3,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn requests_before_open_return_no_open_scene_code() {
    use serde_json::json;
    let mut session = Session::start();
    for (id, request) in [
        (1, json!({"id":1,"op":"render","out":{"reply":"rgba8"}})),
        (2, json!({"id":2,"op":"render","out":"clip.mp4"})),
        (3, json!({"id":3,"op":"ask","questions":[{"clip":"info"}]})),
    ] {
        let reply = session.send(request);
        assert_eq!(reply["id"], id, "{reply}");
        assert_eq!(reply["ok"], false, "{reply}");
        assert_eq!(reply["kind"], "usage", "{reply}");
        assert_eq!(reply["code"], "no_open_scene", "{reply}");
    }
    session.send(json!({"id":4,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn three_d_questions_and_options_on_a_canvas_return_requires_3d_scene_code() {
    use serde_json::json;
    let mut session = Session::start();
    let canvas = json!({
        "version": 2,
        "composition": {"space": "2d"},
        "render": {"resolution": [64, 48]},
        "nodes": [{"name": "group"}, {"name": "render.camera"}]
    });
    let opened = session.send(json!({"id":1,"op":"open","document":canvas}));
    assert_eq!(opened["ok"], true, "{opened}");

    for (id, request) in [
        (2, json!({"id":2,"op":"ask","questions":[{"clip":"info"},{"field":"render.camera"}]})),
        (3, json!({"id":3,"op":"ask","questions":[{"field":"nodes"}]})),
        (4, json!({"id":4,"op":"ask","questions":[{"view":"camera"}]})),
        (5, json!({"id":5,"op":"ask","questions":[{"buffer":"grid"}]})),
        (6, json!({"id":6,"op":"ask","questions":[{"ray":{"origin":[0,0,5],"direction":[0,0,-1]}}]})),
        (7, json!({"id":7,"op":"ask","questions":[{"node":"group","read":"rig"}]})),
        (8, json!({"id":8,"op":"ask","questions":[{"node":"group","read":"bounds","instance":0}]})),
        (9, json!({"id":9,"op":"ask","questions":[{"node":"group","read":"screen","camera":"cam"}]})),
        (10, json!({"id":10,"op":"render","out":{"reply":"object_index"}})),
        (11, json!({"id":11,"op":"render","out":{"reply":"rgba8"},"frame_budget":{"target_ms":33.3}})),
        (12, json!({"id":12,"op":"render","out":{"reply":"rgba8"},"set":{"camera":"cam"}})),
    ] {
        let reply = session.send(request);
        assert_eq!(reply["id"], id, "{reply}");
        assert_eq!(reply["ok"], false, "{reply}");
        assert_eq!(reply["kind"], "usage", "{reply}");
        assert_eq!(reply["code"], "requires_3d_scene", "{reply}");
        assert!(
            !reply["error"].as_str().unwrap_or("").contains("unknown canvas node"),
            "{reply}"
        );
    }

    // A genuine 2D canvas question about a missing node still reports invalid_scene.
    let missing = session.send(json!({"id":13,"op":"ask","questions":[{"node":"missing","read":"bounds"}]}));
    assert_eq!(missing["ok"], false, "{missing}");
    assert_eq!(missing["kind"], "scene", "{missing}");
    assert_eq!(missing["code"], "invalid_scene", "{missing}");
    assert!(missing["error"].as_str().unwrap().contains("unknown canvas node"), "{missing}");

    session.send(json!({"id":14,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn session_ask_view_camera_errors_match_canvas_and_zero_camera_scenes() {
    use serde_json::json;
    let mut session = Session::start();

    // 2D canvas both without and with a node named "camera" reports view unavailable on a canvas.
    for (open_id, ask_id, node_name) in [(1, 2, "bg"), (3, 4, "camera")] {
        let canvas = json!({
            "version": 2,
            "composition": {"space": "2d", "viewBox": [0, 0, 128, 96]},
            "render": {"duration": 1.0, "fps": 24, "resolution": [128, 96], "background": "#102030"},
            "nodes": [{"name": node_name, "type": "path", "d": "M0 0H128V96H0Z", "fill": "#3399ee"}]
        });
        assert_eq!(session.send(json!({"id": open_id, "op": "open", "document": canvas}))["ok"], true);
        let reply = session.send(json!({"id": ask_id, "op": "ask", "questions": [{"view": "camera"}]}));
        assert_eq!(reply["ok"], false, "{reply}");
        assert_eq!(reply["kind"], "usage", "{reply}");
        assert_eq!(reply["code"], "requires_3d_scene", "{reply}");
        let err = reply["error"].as_str().unwrap_or("");
        assert!(err.contains("ask: view is unavailable on a canvas"), "{reply}");
        assert!(!err.contains("unknown canvas node"), "{reply}");
    }

    // 3D scene without a camera reports view vs screen accurately.
    let no_camera = json!({
        "version": 2,
        "render": {"duration": 1.0, "fps": 24, "resolution": [64, 48]},
        "materials": {"red": {"program": "std/openpbr", "inputs": {"base_color": [0.8, 0.15, 0.1]}}},
        "nodes": [{"type": "mesh", "name": "box", "geometry": {"std": "sphere", "radius": 0.7}, "materials": ["red"]}]
    });
    assert_eq!(session.send(json!({"id": 5, "op": "open", "document": no_camera}))["ok"], true);
    for (id, question) in [
        (6, json!({"view": "camera"})),
        (7, json!({"view": "camera", "read": "target"})),
    ] {
        let reply = session.send(json!({"id": id, "op": "ask", "questions": [question]}));
        assert_eq!(reply["ok"], false, "{reply}");
        assert_eq!(reply["kind"], "scene", "{reply}");
        assert_eq!(reply["code"], "invalid_scene", "{reply}");
        let err = reply["error"].as_str().unwrap_or("");
        assert!(err.contains("ask: view requires a camera"), "{reply}");
        assert!(!err.contains("screen"), "{reply}");
    }
    let screen = session.send(json!({"id": 8, "op": "ask", "questions": [{"node": "box", "read": "screen"}]}));
    assert_eq!(screen["ok"], false, "{screen}");
    assert_eq!(screen["kind"], "scene", "{screen}");
    assert_eq!(screen["code"], "invalid_scene", "{screen}");
    assert!(screen["error"].as_str().unwrap_or("").contains("ask: screen requires a camera"), "{screen}");

    assert_eq!(session.send(json!({"id": 9, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn session_camera_override_diagnostic_names_supported_spelling() {
    use serde_json::json;
    let mut session = Session::start();
    for key in ["set.camera", "render.camera"] {
        let reply = session.send(json!({"id":1,"op":"render","out":"unused.png","set":{(key):"side"}}));
        assert_eq!(reply["kind"], "usage", "{reply}");
        let error = reply["error"].as_str().unwrap();
        assert!(error.contains(key) && error.contains(r#""set":{"camera":"NAME"}"#), "{reply}");
    }
    session.send(json!({"id":2,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn session_can_select_camera_added_after_an_implicit_look() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut document = scene(140., 0.5);
    let mut session = Session::start();
    let opened = session.open(1, &document, root);
    assert_eq!(opened["ok"], true, "{opened}");
    let profile = "std/previs";
    let settings = json!({"samples":1,"denoise":false});
    let (main, _) = compare_look(&mut session, root, &document, profile, settings.clone(), 0.);

    document["nodes"].as_array_mut().unwrap().push(
        json!({"type":"camera","name":"side","translation":[1.2,1.1,3.5]}),
    );
    let reopened = session.open(2, &document, root);
    assert_eq!(reopened["revision"], 2, "{reopened}");
    assert_eq!(reopened["_internal"]["install_count"], 0, "{reopened}");

    let source = root.join("ambiguous.json");
    std::fs::write(&source, document.to_string()).unwrap();
    let refused = session.send(json!({"id":3,"op":"render","profile":profile,
        "out":root.join("ambiguous.png"),"set":settings}));
    let cli = cold_error(&source);
    let diagnostic = cli.strip_prefix(&format!("load scene {}: ", source.display())).unwrap_or(&cli);
    assert_eq!(refused["error"], diagnostic, "{refused}");

    let mut selected = settings.clone();
    selected["camera"] = json!("side");
    let (side, render) = compare_look(&mut session, root, &document, profile, selected, 0.);
    assert_eq!(render["revision"], 2, "{render}");
    assert_ne!(main, side);

    document["animation"] = json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"cam"]]}]}]);
    let reopened = session.open(4, &document, root);
    assert_eq!(reopened["revision"], 3, "{reopened}");
    let (cut, _) = compare_look(&mut session, root, &document, profile, settings, 0.);
    assert_eq!(cut, main);
    session.send(json!({"id":5,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn session_render_selects_an_unassigned_camera_like_the_cli() {
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut document = scene(140., 0.5);
    document["nodes"].as_array_mut().unwrap().push(
        json!({"type":"camera","name":"dbg","translation":[1.2,1.1,3.5]}),
    );
    let mut session = Session::start();
    let open = session.open(1, &document, root);
    assert_eq!(open["ok"], true, "{open}");
    let missing = session.send(json!({"id":2,"op":"render","out":root.join("unselected.png")}));
    let error = missing["error"].as_str().expect("ambiguous camera refusal");
    assert!(error.contains("--set camera=NAME") && error.contains(r#""set":{"camera":"NAME"}"#), "{error}");
    if std::env::var("VORK_GPU_TESTS").as_deref() == Ok("1") {
        let settings = json!({"camera":"dbg","samples":1,"denoise":false});
        compare_look(&mut session, root, &document, "std/previs", settings.clone(), 0.);
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("kept.png.meta.json")).unwrap()).unwrap();
        assert_eq!(metadata["frames"][0]["camera"], "dbg");
        let missing = session.send(json!({"id":3,"op":"render","out":root.join("unselected.png")}));
        assert_eq!(missing["error"], error);
        document["nodes"][0]["geometry"]["radius"] = json!(0.75);
        let reopened = session.open(4, &document, root);
        assert_eq!(reopened["ok"], true, "{reopened}");
        let (working, _) = compare_look(&mut session, root, &document, "std/previs", settings.clone(), 0.);
        document["nodes"][0]["materials"] = json!([{"program":{"source":"INVALID SLANG PROGRAM"}}]);
        let refused = session.open(6, &document, root);
        assert_eq!(refused["kind"], "scene", "{refused}");
        assert!(refused["error"].as_str().unwrap().contains("program"), "{refused}");
        let after = session.send(json!({"id":7,"op":"render","out":root.join("after.png"),
            "at":0,"profile":"std/previs","set":settings}));
        assert_eq!(after["revision"], reopened["revision"], "{after}");
        assert_eq!(after["install_reused"], true, "{after}");
        assert_eq!(std::fs::read(root.join("after.png")).unwrap(), working);
    }
    session.send(json!({"id":5,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn audio_only_reopen_does_not_need_a_camera_selection() {
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let mut document = scene(140., 0.5);
    document["nodes"].as_array_mut().unwrap().push(json!({"type":"camera","name":"side"}));
    let mut session = Session::start();
    assert_eq!(session.open(1, &document, root.path())["ok"], true);
    let rendered = session.send(json!({"id":2,"op":"render","out":root.path().join("audio.wav")}));
    assert_eq!(rendered["ok"], true, "{rendered}");
    document["nodes"][0]["geometry"]["radius"] = json!(0.75);
    let reopened = session.open(3, &document, root.path());
    assert_eq!(reopened["revision"], 2, "{reopened}");
    assert_eq!(reopened["_internal"]["install_count"], 0, "{reopened}");
    session.send(json!({"id":4,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn selected_camera_reopen_defers_preparation_after_camera_rename() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let mut original = scene(140., 0.5);
    original["nodes"].as_array_mut().unwrap().push(
        json!({"type":"camera","name":"side","translation":[1.2,1.1,3.5]}),
    );
    let mut session = Session::start();
    assert_eq!(session.open(1, &original, root.path())["ok"], true);
    let render = |id, camera: &str| json!({"id":id,"op":"render","at":0,"out":root.path().join(format!("{id}.png")),
        "profile":"std/previs","set":{"camera":camera,"samples":1,"denoise":false}});
    let first = session.send(render(2, "side"));
    assert_eq!(first["ok"], true, "{first}");

    // The document passes source admission. The omitted stage is detected by installation.
    let mut invalid = original.clone();
    invalid["geometry_stages"] = json!(["deform", "compute"]);
    invalid["nodes"][0]["materials"] = json!([{"program":{
        "source":"import vork; struct Inputs {}; float3 displace(DisplacementContext c, Inputs i) { return float3(0, 0, .1 * c.POSITION.x); } Closure surface(ShadingContext c, Inputs i) { return unlit(float3(1, 0, 0)); }"
    }}]);
    let reopened = session.open(3, &invalid, root.path());
    assert_eq!(reopened["ok"], false, "{reopened}");
    assert!(reopened["error"].as_str().unwrap().contains("geometry_stages omits displace"), "{reopened}");
    let after = session.send(render(4, "side"));
    assert_eq!(after["ok"], true, "{after}");
    assert_eq!(after["revision"], 1, "{after}");
    assert_eq!(after["install_reused"], true, "{after}");

    original["nodes"][0]["geometry"]["radius"] = json!(0.75);
    let reopened = session.open(5, &original, root.path());
    assert_eq!(reopened["revision"], 2, "{reopened}");
    assert_eq!(reopened["_internal"]["install_count"], 1, "{reopened}");
    let warm = session.send(render(6, "side"));
    assert_eq!(warm["install_reused"], true, "{warm}");

    let mut renamed = original;
    renamed["nodes"][3]["name"] = json!("cam_bowl");
    renamed["nodes"][4]["name"] = json!("cam_queue");
    let reopened = session.open(7, &renamed, root.path());
    assert_eq!(reopened["revision"], 3, "{reopened}");
    assert_eq!(reopened["_internal"]["install_count"], 0, "{reopened}");
    let after = session.send(render(8, "cam_queue"));
    assert_eq!(after["ok"], true, "{after}");
    assert_eq!(after["revision"], 3, "{after}");
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.path().join("8.png.meta.json")).unwrap()).unwrap();
    assert_eq!(metadata["frames"][0]["camera"], "cam_queue");

    let mut unselected = render(9, "cam_queue");
    unselected["set"].as_object_mut().unwrap().remove("camera");
    let ambiguous = session.send(unselected.clone());
    let error = ambiguous["error"].as_str().unwrap();
    assert!(error.contains("requires render.camera") && error.contains(r#"scene cameras: "cam_bowl", "cam_queue""#),
        "{ambiguous}");
    let stale = session.send(render(10, "side"));
    assert!(stale["error"].as_str().unwrap().contains(r#"unknown camera "side"; scene cameras: "cam_bowl", "cam_queue""#),
        "{stale}");

    renamed["nodes"][4]["name"] = json!("queue");
    renamed["render"]["camera"] = json!("cam_bowl");
    invalid["nodes"][3]["name"] = renamed["nodes"][3]["name"].clone();
    invalid["nodes"][4]["name"] = renamed["nodes"][4]["name"].clone();
    invalid["render"]["camera"] = renamed["render"]["camera"].clone();
    let rejected = session.open(11, &invalid, root.path());
    assert_eq!(rejected["ok"], false, "{rejected}");
    assert!(rejected["error"].as_str().unwrap().contains("geometry_stages omits displace"), "{rejected}");
    let kept = session.send(render(12, "cam_queue"));
    assert_eq!(kept["ok"], true, "{kept}");
    assert_eq!(kept["revision"], 3, "{kept}");
    assert_eq!(kept["install_reused"], true, "{kept}");

    let reopened = session.open(13, &renamed, root.path());
    assert_eq!(reopened["revision"], 4, "{reopened}");
    assert_eq!(reopened["_internal"]["install_count"], 1, "{reopened}");
    unselected["id"] = json!(14);
    let authored = session.send(unselected);
    assert_eq!(authored["ok"], true, "{authored}");
    assert_eq!(authored["revision"], 4, "{authored}");
    assert_eq!(authored["install_reused"], true, "{authored}");
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.path().join("9.png.meta.json")).unwrap()).unwrap();
    assert_eq!(metadata["frames"][0]["camera"], "cam_bowl");
    session.send(json!({"id":15,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn session_seeks_to_the_last_key_with_height_fog_and_no_duration() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut document = scene(140., 0.5);
    document["render"].as_object_mut().unwrap().remove("duration");
    document["render"]["fps"] = json!(24);
    document["nodes"].as_array_mut().unwrap().push(json!({
        "type":"light","shape":"environment","color":[1,1,1],
        "medium":{"program":"std/height_fog","inputs":{"density":0.2,"falloff":0.4}}
    }));
    document["animation"] = json!([{"tracks":[{
        "path":["nodes","ball","translation"], "keys":[[0,[0,0.5,0]],[14,[0.3,0.5,0]]]
    }]}]);
    let mut session = Session::start();
    let open = session.open(1, &document, root);
    assert_eq!(open["ok"], true, "{open}");
    let settings = json!({"samples":1,"denoise":false});
    let (first, _) = compare_look(&mut session, root, &document, "std/path", settings.clone(), 0.);
    let (last, reply) = compare_look(&mut session, root, &document, "std/path", settings, 14.);
    assert_ne!(first, last);
    assert_eq!(reply["install_reused"], true, "{reply}");
    session.send(json!({"id":2,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn refused_asset_reopen_keeps_the_imported_camera_selectable() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut gltf = serde_json::to_vec(&json!({
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"camera":0,"name":"view","translation":[0,1.2,3.5]}],
        "cameras":[{"type":"perspective","perspective":{"yfov":0.6,"znear":0.1}}]
    })).unwrap();
    gltf.resize(gltf.len().next_multiple_of(4), b' ');
    let len = gltf.len() as u32;
    let mut container = b"glTF".to_vec();
    for word in [2, len + 20, len] { container.extend(word.to_le_bytes()); }
    container.extend(b"JSON");
    container.extend(gltf);
    let asset = root.join("camera.glb");
    std::fs::write(&asset, container).unwrap();
    let mut document = scene(140., 0.5);
    document["render"]["camera"] = json!("cam");
    document["nodes"].as_array_mut().unwrap().push(json!({"type":"asset","name":"rig","file":"camera.glb"}));

    let mut session = Session::start();
    let open = session.open(0, &document, root);
    assert_eq!(open["ok"], true, "{open}");
    let render = |session: &mut Session, id, file| session.send(json!({
        "id":id,"op":"render","out":root.join(file),"at":0,"profile":"std/previs",
        "set":{"camera":"rig/view","samples":1,"denoise":false}
    }));
    let before = render(&mut session, 1, "before.png");
    assert_eq!(before["ok"], true, "{before}");
    std::fs::write(&asset, b"corrupt replacement").unwrap();
    let reopen = session.open(2, &document, root);
    assert_eq!(reopen["ok"], false, "{reopen}");
    assert!(reopen["error"].as_str().unwrap().contains("camera.glb"), "{reopen}");
    let after = render(&mut session, 3, "after.png");
    assert_eq!(after["ok"], true, "{after}");
    assert_eq!(after["revision"], before["revision"], "{after}");
    assert_eq!(std::fs::read(root.join("after.png")).unwrap(), std::fs::read(root.join("before.png")).unwrap());
    assert_eq!(session.send(json!({"id":4,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn session_admits_stock_camera_optics_when_selected() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    for (inputs, error) in [(json!({"lens":-1}), Some("lens")), (json!({"unknown_input":1}), Some("unknown_input")),
                            (json!({"use_dof":true}), None)] {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let mut document = scene(140., 0.5);
        document["render"]["camera"] = json!("cam");
        document["nodes"].as_array_mut().unwrap().push(json!({"type":"camera","name":"spare",
            "material":{"program":"std/camera","inputs":inputs}}));
        let mut session = Session::start();
        let open = session.open(0, &document, root);
        assert_eq!(open["ok"], true, "{open}");
        for (id, camera) in [(1, "cam"), (2, "spare"), (3, "cam")] {
            let out = root.join(format!("{id}.png"));
            let reply = session.send(json!({"id":id,"op":"render","out":out,"at":0,"profile":"std/previs",
                "set":{"camera":camera,"samples":1,"denoise":false}}));
            if let Some(error) = error.filter(|_| camera == "spare") {
                assert_eq!(reply["ok"], false, "{reply}");
                assert!(reply["error"].as_str().unwrap().contains(error), "{reply}");
            } else {
                assert_eq!(reply["ok"], true, "{reply}");
                let meta: serde_json::Value = serde_json::from_slice(
                    &std::fs::read(root.join(format!("{id}.png.meta.json"))).unwrap()).unwrap();
                let aperture = meta["warnings"].as_array().unwrap().iter()
                    .any(|warning| warning["requested"]["feature"] == "physical aperture");
                assert_eq!(aperture, camera == "spare", "{meta}");
            }
        }
        assert_eq!(session.send(json!({"id":4,"op":"close"}))["ok"], true);
        assert!(session.child.wait().unwrap().success());
    }
}

#[test]
fn final_session_checks_spare_camera_range_when_selected() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut document = scene(140., 0.5);
    document["render"]["camera"] = json!("cam");
    document["nodes"].as_array_mut().unwrap().push(json!({
        "type":"camera", "name":"spare", "translation":[30_000_000, 0, 4]
    }));
    let mut session = Session::start();
    let open = session.open(0, &document, root);
    assert_eq!(open["ok"], true, "{open}");
    for (id, camera) in [(1, "cam"), (2, "spare"), (3, "cam")] {
        let reply = session.send(json!({
            "id":id, "op":"render", "out":root.join(format!("{id}.png")), "at":0, "profile":"std/final",
            "set":{"camera":camera,"samples":1,"denoise":false}
        }));
        assert_eq!(reply["ok"], camera == "cam", "{reply}");
        if camera == "spare" {
            let error = reply["error"].as_str().unwrap();
            assert!(error.contains("camera \"spare\"") && error.contains("translation"), "{reply}");
        }
    }
    assert_eq!(session.send(json!({"id":4,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn reused_camera_switch_reports_obstruction_for_float_colour() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    for exhaust_budget in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let mut document = json!({"version":2,"render":{"resolution":[32,24],"camera":"front","duration":1},"nodes":[
            {"type":"camera","name":"front","translation":[0,0,4]},
            {"type":"camera","name":"inside","material":{"program":"std/camera","inputs":{"lens":70}}},
            {"type":"mesh","name":"solid","geometry":{"std":"box","size":[2,2,2]}},
            {"type":"light","shape":"environment","energy":1}
        ]});
        if exhaust_budget {
            // Only the first placement contains the second eye.
            let positions: Vec<_> = (0..16_384).map(|i| [i * 4, 0, 0]).collect();
            document["nodes"][2]["instances"] = json!({"attributes":{"TRANSLATION":{"type":"vec3","data":positions}}});
        }
        let mut session = Session::start();
        let open = session.open(0, &document, root);
        assert_eq!(open["ok"], true, "{open}");
        for (id, camera) in [(1, "front"), (2, "inside"), (3, "front")] {
            let out = root.join(format!("{id}.%06d.exr"));
            let at = if camera == "inside" { 0.5 } else { 0.0 };
            let reply = session.send(json!({"id":id,"op":"render","out":out,"at":at,"profile":"std/previs",
                "set":{"camera":camera,"samples":1,"denoise":false}}));
            assert_eq!(reply["ok"], true, "{reply}");
            if !exhaust_budget {
                assert_eq!(reply["install_reused"], id > 1, "{reply}");
                if id > 1 { assert_eq!(reply["_internal"]["install_ms"], 0, "{reply}"); }
            }
            let meta: serde_json::Value = serde_json::from_slice(
                &std::fs::read(root.join(format!("{id}.exr.meta.json"))).unwrap(),
            ).unwrap();
            let warning = meta["warnings"].as_array().unwrap().iter()
                .find(|warning| warning["code"] == "camera_inside_mesh");
            assert_eq!(warning.is_some(), camera == "inside", "{meta}");
        }
        assert_eq!(session.send(json!({"id":4,"op":"close"}))["ok"], true);
        assert!(session.child.wait().unwrap().success());
    }
}

#[test]
fn install_warns_only_for_sealed_analytic_lights() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    for (case, expected) in [
        ("sealed", true), ("unsealed", false), ("glass", false),
        ("open_shade", false), ("open_can_spot", false), ("spot", true),
        ("sphere_light", true), ("area_light", true), ("protruding_area", false),
        ("cutout", false), ("unlinked_caster", false), ("shadow_invisible", false),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let mut document = json!({"version":2,"render":{"resolution":[32,24]},"nodes":[
            {"type":"camera","name":"view","translation":[0,0,4]},
            {"type":"mesh","name":"shade","geometry":{"std":"sphere","radius":1,"segments":24,"rings":12}},
            {"type":"light","name":"key","shape":"point","radius":0,"energy":20}
        ]});
        match case {
            "unsealed" => document["nodes"][2]["translation"] = json!([2,0,0]),
            "glass" => document["nodes"][1]["materials"] = json!([{"inputs":{"transmission_weight":1}}]),
            "cutout" => document["nodes"][1]["materials"] = json!([{"inputs":{"geometry_opacity":0.5}}]),
            "spot" => document["nodes"][2]["shape"] = json!("spot"),
            "sphere_light" => document["nodes"][2]["radius"] = json!(0.2),
            "area_light" | "protruding_area" => {
                document["nodes"][2].as_object_mut().unwrap().remove("radius");
                document["nodes"][2]["shape"] = json!("rectangle");
                document["nodes"][2]["size"] = json!(if case == "area_light" { 0.5 } else { 2.5 });
            }
            "unlinked_caster" => document["nodes"][2]["shadowed_by"] = json!([]),
            "shadow_invisible" => document["nodes"][1]["visible_shadow"] = json!(false),
            "open_shade" | "open_can_spot" => {
                // Leave -X open, away from both the spot and the diagnostic rays.
                document["nodes"][1]["geometry"] = json!("open_box");
                document["buffers"] = json!({
                    "positions":{"type":"vec3","data":[
                        [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                        [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]
                    ]},
                    "indices":{"type":"u32","data":[
                        0,2,1, 0,3,2, 0,1,5, 0,5,4, 3,7,6, 3,6,2,
                        4,5,6, 4,6,7, 1,2,6, 1,6,5
                    ]}
                });
                document["geometry"] = json!({"open_box":{"topology":"triangles",
                    "attributes":{"POSITION":"positions"},"indices":"indices"}});
                if case == "open_can_spot" { document["nodes"][2]["shape"] = json!("spot"); }
            }
            _ => {}
        }
        let source = root.join("scene.json");
        let out = root.join("render.png");
        std::fs::write(&source, document.to_string()).unwrap();
        let result = Command::new(binary()).arg("render").arg(source).args(RENDER_ARGS)
            .arg("--out").arg(&out).output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success() && out.is_file(), "{case}: {stderr}");
        let lines: Vec<_> = stderr.lines().filter(|line| line.contains("sealed inside opaque mesh")).collect();
        if expected {
            assert_eq!(lines, [r#"WARNING: Light "key" is sealed inside opaque mesh "shade" and lights nothing outside it. Move the light outside, set visible_shadow: false on "shade", make "shade" transmissive, or give "shade" an emissive material."#], "{case}: {stderr}");
        } else {
            assert!(lines.is_empty(), "{case}: {stderr}");
        }
    }
}

/// Indexed triangles with explicit vertex normals for enclosure fixtures.
#[derive(Default)]
struct Faces { positions: Vec<[f32; 3]>, normals: Vec<[f32; 3]>, indices: Vec<u32> }

impl Faces {
    fn vertex(&mut self, position: [f32; 3], normal: [f32; 3]) -> u32 {
        self.positions.push(position);
        self.normals.push(normal);
        self.positions.len() as u32 - 1
    }

    /// Six faces with per-face normals, facing out or (for a cavity wall) in.
    fn flat_box(&mut self, center: [f32; 3], half: f32, inward: bool) {
        for axis in 0..3 {
            for side in [-1f32, 1.] {
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut normal = [0.; 3];
                normal[axis] = if inward { -side } else { side };
                let corners = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)].map(|(a, b): (f32, f32)| {
                    let mut p = center;
                    p[axis] += side * half;
                    p[u] += a * half;
                    p[v] += b * half;
                    self.vertex(p, normal)
                });
                let order = if (side < 0.) != inward { [0, 2, 1, 0, 3, 2] } else { [0, 1, 2, 0, 2, 3] };
                self.indices.extend(order.map(|i| corners[i]));
            }
        }
    }

    /// A closed octahedron with smooth (radial) vertex normals. With `flat`, its
    /// first face uses its own corners with the face normal.
    fn octahedron(&mut self, radius: f32, flat: bool) {
        let base = self.positions.len() as u32;
        for axis in 0..3 {
            for side in [1f32, -1.] {
                let mut p = [0.; 3];
                p[axis] = side;
                self.vertex(p.map(|v| v * radius), p);
            }
        }
        for octant in 0..8u32 {
            let signs = [0, 1, 2].map(|bit| if octant >> bit & 1 == 0 { 1f32 } else { -1. });
            let corner = |axis: usize| base + axis as u32 * 2 + u32::from(signs[axis] < 0.);
            let mut face = [corner(0), corner(1), corner(2)];
            if signs.iter().product::<f32>() < 0. { face.swap(1, 2); }
            if flat && octant == 0 {
                let normal = [1. / 3f32.sqrt(); 3];
                face = face.map(|i| self.vertex(self.positions[i as usize], normal));
            }
            self.indices.extend(face);
        }
    }
}

fn sealed_glass_scene() -> serde_json::Value {
    serde_json::json!({"version":2,"render":{"resolution":[32,24]},"nodes":[
        {"type":"camera","name":"view","translation":[0,0,4]},
        {"type":"mesh","name":"bell","geometry":{"std":"sphere","radius":1,"segments":24,"rings":12},
         "materials":[{"inputs":{"transmission_weight":1}}]},
        {"type":"mesh","name":"gem","translation":[0.09,0.06,0.07],"geometry":{"std":"sphere","radius":0.15}},
        {"type":"light","name":"key","shape":"point","radius":0,"energy":20,"translation":[2,0,1]}
    ]})
}

#[test]
fn install_warns_only_for_receivers_sealed_in_solid_glass() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    for (case, expected) in [
        ("solid_bell", true), ("hollow_bell", true), ("thin_walled", false),
        ("inside_light", false), ("inside_emitter", false), ("outside_emitter", true),
        ("moving_light", false), ("light_turns_on_inside", false), ("moving_emitter", false),
        ("world_only", true), ("open_bowl", false), ("unlinked_caster", false),
        ("camera_hidden", false), ("offscreen", false), ("raster", false),
        // A sun enables the pane connection for clear flat glass (audit 289 item 6).
        // Broad sources disable automatic photon caustics on the pane-route cases
        // so they continue testing sealed-glass pane geometry; flat_case_photon
        // verifies a small lamp activates photon caustics and suppresses the warning.
        ("flat_case", true), ("flat_case_photon", false), ("flat_case_sun", false),
        ("flat_triangle_sun", true), ("triangulated_pane_sun", true),
        ("disjoint_flat_sun", true),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let mut document = sealed_glass_scene();
        match case {
            "thin_walled" => document["nodes"][1]["materials"][0]["inputs"]["geometry_thin_walled"] = json!(true),
            "inside_light" => document["nodes"][3]["translation"] = json!([0.4,0.2,0.1]),
            "inside_emitter" | "outside_emitter" | "moving_emitter" => {
                let x = if case == "inside_emitter" { 0.45 } else { 2. };
                document["nodes"].as_array_mut().unwrap().push(json!({
                    "type":"mesh","name":"glow","translation":[x,0.1,0.2],
                    "geometry":{"std":"sphere","radius":0.07},
                    "materials":[{"inputs":{"emission_luminance":50,"emission_color":[1,1,1]}}]
                }));
            }
            "world_only" => { document["nodes"].as_array_mut().unwrap().pop(); }
            "unlinked_caster" => document["nodes"][3]["shadowed_by"] = json!([]),
            "camera_hidden" => document["nodes"][2]["visible_camera"] = json!(false),
            "offscreen" => document["nodes"][0]["translation"] = json!([4,0,4]),
            "open_bowl" | "hollow_bell" => {
                // For the open case, leave -X open, away from the winding rays.
                // For the hollow case, close the outside and add a reversed inner wall.
                let mut positions = vec![
                    [-1.,-1.,-1.],[1.,-1.,-1.],[1.,1.,-1.],[-1.,1.,-1.],
                    [-1.,-1.,1.],[1.,-1.,1.],[1.,1.,1.],[-1.,1.,1.],
                ];
                let mut indices = vec![
                    0,2,1, 0,3,2, 0,1,5, 0,5,4, 3,7,6, 3,6,2,
                    4,5,6, 4,6,7, 1,2,6, 1,6,5,
                ];
                if case == "hollow_bell" {
                    indices.extend([0,4,7, 0,7,3]);
                    let inside = indices.chunks_exact(3)
                        .flat_map(|face| [face[0] + 8, face[2] + 8, face[1] + 8])
                        .collect::<Vec<_>>();
                    indices.extend(inside);
                    let inner_positions = positions.iter().map(|p| p.map(|v| v * 0.75)).collect::<Vec<_>>();
                    positions.extend(inner_positions);
                }
                document["nodes"][1]["geometry"] = json!("shell");
                document["buffers"] = json!({
                    "positions":{"type":"vec3","data":positions},
                    "indices":{"type":"u32","data":indices}
                });
                document["geometry"] = json!({"shell":{"topology":"triangles",
                    "attributes":{"POSITION":"positions"},"indices":"indices"}});
            }
            "flat_case" | "flat_case_photon" | "flat_case_sun" | "flat_triangle_sun" | "triangulated_pane_sun" | "disjoint_flat_sun" => {
                let mut shell = Faces::default();
                if case.starts_with("flat_case") {
                    // A hollow display case: the sun crosses two parallel flat walls.
                    shell.flat_box([0.; 3], 1., false);
                    shell.flat_box([0.; 3], 0.75, true);
                } else {
                    // Smooth normals, except one flat face or a disjoint flat box.
                    shell.octahedron(1.2, case != "disjoint_flat_sun");
                    if case == "triangulated_pane_sun" {
                        let [a, b, c] = shell.indices[..3].try_into().unwrap();
                        let center = shell.vertex([1.2 / 3.; 3], shell.normals[a as usize]);
                        shell.indices.splice(..3, [a, b, center, b, c, center, c, a, center]);
                    }
                    if case == "disjoint_flat_sun" { shell.flat_box([3., 0., 0.], 0.3, false); }
                }
                document["nodes"][1]["geometry"] = json!("shell");
                document["nodes"][1]["materials"][0]["inputs"]["specular_roughness"] = json!(0);
                document["buffers"] = json!({
                    "positions":{"type":"vec3","data":shell.positions},
                    "normals":{"type":"vec3","data":shell.normals},
                    "indices":{"type":"u32","data":shell.indices}
                });
                document["geometry"] = json!({"shell":{"topology":"triangles",
                    "attributes":{"POSITION":"positions","NORMAL":"normals"},"indices":"indices"}});
                if case != "flat_case_photon" {
                    document["nodes"][3]["radius"] = json!(0.5);
                }
                if case.ends_with("_sun") {
                    document["nodes"].as_array_mut().unwrap().push(json!({"type":"light","name":"sun",
                        "shape":"sun","energy":3,"angle":0.5,"rotation":[-0.38268343,0,0,0.92387953]}));
                }
            }
            _ => {}
        }
        let track = match case {
            "moving_light" | "moving_emitter" => {
                let node = if case == "moving_light" { "key" } else { "glow" };
                Some(json!({"path":["nodes",node,"translation"],"keys":[[0,[2,0,1]],[12,[0.3,0,0]]]}))
            }
            "light_turns_on_inside" => {
                document["nodes"].as_array_mut().unwrap().push(json!({
                    "type":"light","name":"inside","shape":"point","radius":0,"energy":0,"translation":[0.3,0,0]
                }));
                Some(json!({"path":["nodes","inside","energy"],"keys":[[0,0],[12,20]]}))
            }
            _ => None,
        };
        if let Some(track) = track {
            document["render"]["duration"] = json!(1);
            document["animation"] = json!([{"tracks":[track]}]);
        }
        let source = root.join("scene.json");
        let out = root.join("render.png");
        std::fs::write(&source, document.to_string()).unwrap();
        let profile = if case == "raster" { "std/final" } else { "std/path" };
        let result = Command::new(binary()).arg("render").arg(source)
            .args(["--profile", profile, "--set", "samples=1", "--set", "denoise=false"])
            .arg("--out").arg(&out).output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success() && out.is_file(), "{case}: {stderr}");
        let lines: Vec<_> = stderr.lines().filter(|line| line.contains("is inside solid glass")).collect();
        if expected {
            assert_eq!(lines, [r#"WARNING: "gem" is inside solid glass "bell" and every light is outside it, so std/path will render it dark or noisy. For a display case, set geometry_thin_walled: true on "bell"; otherwise put a light inside it."#], "{case}: {stderr}");
        } else {
            assert!(lines.is_empty(), "{case}: {stderr}");
        }
    }
}

#[test]
fn kept_world_only_warns_for_static_glass_enclosure() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    for moved in [None, Some("gem"), Some("bell")] {
        let mut document = sealed_glass_scene();
        document["render"]["duration"] = json!(1);
        if let Some(node) = moved {
            document["animation"] = json!([{"tracks":[{
                "path":["nodes",node,"translation"],"keys":[[0,[0.09,0.06,0.07]],[12,[1.5,0.06,0.07]]]
            }]}]);
        }
        let mut session = Session::start();
        let opened = session.open(0, &document, root);
        assert_eq!(opened["ok"], true, "{opened}");
        let [first_warned, last_warned] = [(1, 0), (2, 12)].map(|(id, at)| {
            let out = root.join(format!("{id}.png"));
            let reply = session.send(json!({"id":id,"op":"render","out":out,"at":at,"profile":"std/path",
                "set":{"samples":1,"denoise":false}}));
            assert_eq!(reply["ok"], true, "{moved:?} frame {at}: {reply}");
            assert_eq!(reply["install_reused"], id == 2, "{moved:?} frame {at}: {reply}");
            let meta: serde_json::Value = serde_json::from_slice(
                &std::fs::read(out.with_extension("png.meta.json")).unwrap()).unwrap();
            meta["warnings"].as_array().unwrap().iter()
                .any(|warning| warning["code"] == "object_sealed_in_glass")
        });
        session.send(json!({"id":3,"op":"close"}));
        assert!(session.child.wait().unwrap().success());
        assert_eq!(last_warned, moved.is_none(), "{moved:?} frame 12");
        assert_eq!(first_warned, moved.is_none(), "{moved:?} frame 0");
    }
}

#[test]
fn camera_track_edit_preserves_enclosure_warnings() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    let root = tempfile::tempdir().unwrap();
    let mut document = sealed_glass_scene();
    document["nodes"].as_array_mut().unwrap().push(json!({
        "type":"mesh","name":"shade","translation":[2,0,1],
        "geometry":{"std":"sphere","radius":0.2}
    }));
    document["render"]["duration"] = json!(1);
    document["animation"] = json!([{"tracks":[{
        "path":["nodes","view","translation"],"keys":[[0,[0,0,4]],[12,[4,0,4]]]
    }]}]);
    let mut session = Session::start();
    for (id, camera_x, visible) in [(1, 4, false), (3, 0, true)] {
        document["animation"][0]["tracks"][0]["keys"][1][1][0] = json!(camera_x);
        let opened = session.open(id, &document, root.path());
        assert_eq!(opened["ok"], true, "{opened}");
        let reply = session.send(json!({"id":id+1,"op":"render","out":root.path().join("view.png"),
            "at":12,"profile":"std/path","set":{"samples":1,"denoise":false}}));
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["install_reused"], id == 3, "{reply}");
        let warnings = reply["result"]["warnings"].as_array().unwrap();
        assert!(warnings.iter().any(|w| w["code"] == "light_sealed_in_mesh"), "{reply}");
        assert_eq!(warnings.iter().any(|w| w["code"] == "object_sealed_in_glass"), visible, "{reply}");
    }
    session.send(json!({"id":5,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn final_reports_missing_lighting_in_receipts() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    let mut room = json!({"version":2,"render":{"resolution":[32,24],"root":"room"},
        "materials":{"glow":{"inputs":{"emission_luminance":2}}},"nodes":[
        {"type":"node","name":"room","children":[
            {"type":"camera","name":"view","translation":[0,0,4]},
            {"type":"mesh","name":"panel","geometry":{"std":"grid","size":[1,1]},
             "rotation":{"euler":[std::f32::consts::FRAC_PI_2,0,0]},"materials":["glow"],"light_link_tags":["room"]},
            {"type":"mesh","name":"second_panel","geometry":{"std":"grid","size":[1,1]},
             "translation":[0,0,0.5],"rotation":{"euler":[-std::f32::consts::FRAC_PI_2,0,0]},
             "materials":["glow"],"light_link_tags":["room"]},
            {"type":"light","name":"dark_world","shape":"environment","energy":0},
            {"type":"light","name":"key","shape":"point","translation":[0,1,2],"energy":20,"illuminates":["outside"]}
        ]},
        {"type":"mesh","name":"outside","geometry":{"std":"box","size":[1,1,1]},
         "translation":[5,0,0],"light_link_tags":["outside"]}
    ]});
    let mut shade = json!({"version":2,"render":{"resolution":[32,24]},"nodes":[
        {"type":"camera","name":"view","translation":[0,0,4]},
        {"type":"mesh","name":"shade","geometry":{"std":"sphere","radius":1,"segments":24,"rings":12},
         "materials":[{"inputs":{"geometry_thin_walled":true,"subsurface_weight":0.8}}]},
        {"type":"light","name":"bulb","shape":"point","radius":0,"energy":20}
    ]});
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let check = |case: &str, document: &serde_json::Value, profile: &str, expected: &[&str]| {
        let mut session = Session::start();
        let opened = session.open(1, document, root);
        assert_eq!(opened["ok"], true, "{case}: {opened}");
        let out = root.join(format!("{case}.png"));
        let reply = session.send(json!({"id":2,"op":"render","out":out,"at":0,"profile":profile,
            "set":{"samples":1,"denoise":false}}));
        assert_eq!(reply["ok"], true, "{case}: {reply}");
        let receipt: serde_json::Value = serde_json::from_slice(
            &std::fs::read(out.with_extension("png.meta.json")).unwrap()).unwrap();
        let observed: Vec<_> = receipt["warnings"].as_array().unwrap().iter()
            .filter_map(|warning| warning["code"].as_str())
            .filter(|code| matches!(*code, "raster_emissive_bounces" | "raster_light_through_shade" | "light_sealed_in_mesh"))
            .collect();
        session.send(json!({"id":3,"op":"close"}));
        assert!(session.child.wait().unwrap().success());
        assert_eq!(observed, expected, "{case}: {receipt}");
    };
    check("linked_key_outside_root", &room, "std/final", &["raster_emissive_bounces"]);
    room["nodes"][0]["children"][4]["illuminates"] = json!(["room"]);
    room["nodes"][0]["children"][4]["energy"] = json!(1e-6);
    check("weak_linked_key", &room, "std/final", &["raster_emissive_bounces"]);
    room["nodes"][0]["children"].as_array_mut().unwrap().pop();
    let mut single_panel = room.clone();
    single_panel["nodes"][0]["children"].as_array_mut().unwrap().remove(2);
    check("single_emissive_plane", &single_panel, "std/final", &[]);
    let panel = &mut single_panel["nodes"][0]["children"][1];
    panel["geometry"] = json!({"attributes":{"POSITION":{"type":"vec3",
        "data":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,-1,0],[1,1,0],[-1,1,0]]}}});
    panel["rotation"] = json!({"euler":[0,-std::f32::consts::FRAC_PI_4,0]});
    check("node_tilt", &single_panel, "std/final", &[]);
    let panel = &mut single_panel["nodes"][0]["children"][1];
    panel.as_object_mut().unwrap().remove("rotation");
    for point in panel["geometry"]["attributes"]["POSITION"]["data"].as_array_mut().unwrap() {
        let x = point[0].as_f64().unwrap() * std::f64::consts::FRAC_1_SQRT_2;
        point[0] = json!(x);
        point[2] = json!(x);
    }
    check("baked_tilt", &single_panel, "std/final", &[]);
    single_panel["nodes"][0]["children"][1]["geometry"]["attributes"]["POSITION"]["data"][5][2] = json!(0);
    check("folded_panel", &single_panel, "std/final", &["raster_emissive_bounces"]);
    room["render"].as_object_mut().unwrap().remove("root");
    check("emissive_room_path", &room, "std/path", &[]);
    check("closed_shade", &shade, "std/final", &["raster_light_through_shade"]);
    check("closed_shade_path", &shade, "std/path", &[]);
    shade["nodes"][2]["translation"] = json!([0,0,2]);
    check("bulb_outside", &shade, "std/final", &[]);
    shade["nodes"][2].as_object_mut().unwrap().remove("translation");
    for (factor, value) in [("base_metalness", json!(1)), ("base_weight", json!(0)), ("subsurface_color", json!([0,0,0]))] {
        shade["nodes"][1]["materials"][0]["inputs"][factor] = value;
        check(factor, &shade, "std/final", &[]);
        shade["nodes"][1]["materials"][0]["inputs"].as_object_mut().unwrap().remove(factor);
    }
    let mut crowded = shade.clone();
    // Each unrelated placement consumes an outer and an emitter check.
    crowded["nodes"].as_array_mut().unwrap().push(json!({
        "type":"mesh","name":"distant_boxes","geometry":{"std":"box","size":[1,1,1]},
        "instances":{"attributes":{"TRANSLATION":{"type":"vec3","data":vec![[1000,0,0];8193]}}}
    }));
    check("shade_at_scan_limit", &crowded, "std/final", &["raster_light_through_shade"]);
    shade["nodes"].as_array_mut().unwrap().push(json!({
        "type":"mesh","name":"housing","geometry":{"std":"sphere","radius":0.5,"segments":24,"rings":12}
    }));
    check("nested_opaque_housing", &shade, "std/final", &["light_sealed_in_mesh"]);
    shade["render"]["duration"] = json!(1);
    for node in ["housing", "bulb"] {
        shade["animation"] = json!([{"tracks":[{
            "path":["nodes",node,"translation"],"keys":[[0,[0,0,0]],[12,[2,0,0]]]
        }]}]);
        let expected = if node == "housing" { &["raster_light_through_shade"][..] } else { &[] };
        check(node, &shade, "std/final", expected);
    }
}

#[test]
fn kept_world_keeps_enclosure_warnings_across_unrelated_edits() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    // Each step edits the open document, renders, and expects (warning, reused install).
    type Edit = fn(&mut serde_json::Value);
    let mut glass = json!({"version":2,"render":{"resolution":[32,24]},
        "materials":{"paint":{"inputs":{"base_color":[0.5,0.5,0.5]}}},
        // An opaque custom receiver admits an in-place buffer edit.
        "geometry":{"gem":{"topology":"triangles","indices":"gem_indices",
            "attributes":{"POSITION":"gem_positions","NORMAL":"gem_normals"}}},
        "nodes":[
            {"type":"camera","name":"view","translation":[0,0,4]},
            {"type":"mesh","name":"bell","geometry":{"std":"sphere","radius":1,"segments":24,"rings":12},
             "materials":[{"inputs":{"transmission_weight":1}}]},
            {"type":"mesh","name":"gem","geometry":"gem"},
            {"type":"light","name":"key","shape":"point","radius":0,"energy":20,"translation":[2,0,1]},
            {"type":"mesh","name":"side","geometry":{"std":"box","size":[0.3,0.3,0.3]},
             "translation":[1.6,-0.8,0],"materials":["paint"]}
        ]});
    let mut faces = Faces::default();
    faces.octahedron(0.15, false);
    for p in &mut faces.positions { p[0] += 0.09; p[1] += 0.06; p[2] += 0.07; }
    glass["buffers"] = json!({"gem_positions":{"type":"vec3","data":faces.positions},
        "gem_normals":{"type":"vec3","data":faces.normals},"gem_indices":{"type":"u32","data":faces.indices}});
    let moved: Edit = |document| {
        let mut faces = Faces::default();
        faces.octahedron(0.15, false);
        for p in &mut faces.positions { p[0] += 2.5; }
        document["buffers"]["gem_positions"]["data"] = json!(faces.positions);
    };
    let glass_steps: [(&str, Edit, bool); 6] = [
        ("unrelated material", |d| d["materials"]["paint"]["inputs"]["base_color"] = json!([0.2,0.6,0.3]), true),
        ("light colour and power", |d| { d["nodes"][3]["energy"] = json!(35); d["nodes"][3]["color"] = json!([1,0.8,0.6]); }, true),
        ("camera", |d| d["nodes"][0]["translation"] = json!([0.05,0.02,4]), true),
        ("receiver outside the frame", |d| d["nodes"][0]["translation"] = json!([4,0,4]), false),
        ("receiver back in the frame", |d| d["nodes"][0]["translation"] = json!([0,0,4]), true),
        ("receiver geometry", moved, false),
    ];
    let mut shade = json!({"version":2,"render":{"resolution":[32,24]},
        "materials":{"paint":{"inputs":{"base_color":[0.5,0.5,0.5]}}},
        "nodes":[
            {"type":"camera","name":"view","translation":[0,0,4]},
            {"type":"mesh","name":"shade","geometry":{"std":"sphere","radius":1,"segments":24,"rings":12}},
            {"type":"light","name":"key","shape":"point","radius":0,"energy":20},
            {"type":"mesh","name":"side","geometry":{"std":"box","size":[0.3,0.3,0.3]},
             "translation":[1.6,-0.8,0],"materials":["paint"]}
        ]});
    let shade_steps: [(&str, Edit, bool); 3] = [
        ("unrelated material", |d| d["materials"]["paint"]["inputs"]["base_color"] = json!([0.2,0.6,0.3]), true),
        ("light colour and power", |d| { d["nodes"][2]["energy"] = json!(35); d["nodes"][2]["color"] = json!([1,0.8,0.6]); }, true),
        ("light off", |d| d["nodes"][2]["energy"] = json!(0), false),
    ];
    let mut room = shade.clone();
    room["nodes"][1]["materials"] = json!([{"inputs":{"emission_luminance":2}}]);
    room["nodes"][2]["energy"] = json!(0);
    let room_steps: [(&str, Edit, bool); 1] = [
        ("weak lamp on", |d| d["nodes"][2]["energy"] = json!(1e-6), true),
    ];
    for (code, profile, document, steps) in [
        ("object_sealed_in_glass", "std/path", &mut glass, &glass_steps[..]),
        ("light_sealed_in_mesh", "std/path", &mut shade, &shade_steps[..]),
        ("raster_emissive_bounces", "std/final", &mut room, &room_steps[..]),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let mut session = Session::start();
        let mut id = 0;
        let mut step = |session: &mut Session, document: &serde_json::Value, name: &str| {
            id += 2;
            let opened = session.open(id, document, root);
            assert_eq!(opened["ok"], true, "{code} {name}: {opened}");
            let out = root.join(format!("{id}.png"));
            let reply = session.send(json!({"id":id + 1,"op":"render","out":out,"at":0,"profile":profile,
                "set":{"samples":1,"denoise":false}}));
            assert_eq!(reply["ok"], true, "{code} {name}: {reply}");
            let meta: serde_json::Value = serde_json::from_slice(
                &std::fs::read(root.join(format!("{id}.png.meta.json"))).unwrap()).unwrap();
            let warned = meta["warnings"].as_array().unwrap().iter().any(|warning| warning["code"] == code);
            (warned, reply["install_reused"] == true)
        };
        assert_eq!(step(&mut session, document, "open"), (true, false), "{code}");
        for &(name, edit, expected) in steps {
            edit(document);
            assert_eq!(step(&mut session, document, name), (expected, true), "{code} {name}");
            // A fresh installation of the edited document agrees.
            let mut fresh = Session::start();
            assert_eq!(step(&mut fresh, document, name).0, expected, "{code} {name}: fresh install");
            fresh.send(json!({"id":1,"op":"close"}));
            assert!(fresh.child.wait().unwrap().success());
        }
        session.send(json!({"id":1,"op":"close"}));
        assert!(session.child.wait().unwrap().success());
    }
}

#[test]
fn medium_include_edits_refresh_an_open_session() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let header = root.join("glow.slang");
    std::fs::write(root.join("fog.slang"), r#"
#include "glow.slang"
struct Inputs {};
MediumCoefficients medium(MediumContext c, Inputs i) {
    MediumCoefficients m = {};
    m.absorption = float3(0.5);
    m.emission = glow(c.position);
    return m;
}
"#).unwrap();
    let document = json!({
        "version": 2,
        "render": {"resolution":[16,16]},
        "programs": {"fog":{"file":"fog.slang"}},
        "nodes": [
            {"type":"camera"},
            {"type":"light","shape":"environment","energy":0,"medium":{"program":"fog"}}
        ]
    });
    let mut session = Session::start();
    std::fs::write(&header, "float3 glow(float3 p) { return float3(0.5, 0., 0.); }").unwrap();
    let opened = session.open(1, &document, root);
    assert_eq!(opened["ok"], true, "{opened}");
    let mut render = |id| {
        let out = root.join(format!("glow-{id}.png"));
        let reply = session.send(json!({"id":id,"op":"render","out":out,"profile":"std/path",
            "set":{"samples":1,"denoise":false}}));
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["revision"], opened["revision"], "{reply}");
        (reply, std::fs::read(out).unwrap())
    };
    let (_, red) = render(2);
    let (unchanged, _) = render(3);
    assert_eq!(unchanged["install_reused"], true, "{unchanged}");
    std::fs::write(&header, "float3 glow(float3 p) { return float3(0., 0., 0.5); }").unwrap();
    let (refreshed, blue) = render(4);
    assert_eq!(refreshed["install_reused"], false, "{refreshed}");
    assert_ne!(red, blue);
    assert_eq!(session.send(json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}


#[test]
fn camera_selection_matches_authored_views_and_keeps_the_installation() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut document = scene(140., 0.5);
    document["render"]["camera"] = json!("cam");
    document["nodes"].as_array_mut().unwrap().push(
        json!({"type":"camera","name":"side view","translation":[1.2,1.1,3.5]}),
    );
    // Use previs so automatic indirect placement is independent of the camera.
    let render = |doc: &serde_json::Value, name: &str, camera: Option<&str>| {
        let source = root.join(format!("{name}.json"));
        let out = root.join(format!("{name}.png"));
        std::fs::write(&source, doc.to_string()).unwrap();
        let mut command = Command::new(binary());
        command.arg("render").arg(&source).arg("--out").arg(&out)
            .args(["--profile", "std/previs", "--set", "samples=1", "--set", "denoise=false"]);
        if let Some(camera) = camera { command.args(["--set", &format!("camera={camera}")]); }
        let output = command.output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        std::fs::read(out).unwrap()
    };
    let front = render(&document, "authored-front", None);
    let mut authored_side = document.clone();
    authored_side["render"]["camera"] = json!("side view");
    let side = render(&authored_side, "authored-side", None);
    assert_ne!(front, side);
    assert_eq!(render(&document, "override-side", Some("side view")), side);
    assert_eq!(render(&authored_side, "override-front", Some("cam")), front);

    let mut session = Session::start();
    assert_eq!(session.open(0, &document, root)["ok"], true);
    for (id, camera, expected, name) in [
        (1, None, &front, "cam"),
        (3, Some("side view"), &side, "side view"),
        (4, None, &front, "cam"),
    ] {
        let out = root.join(format!("kept-{id}.png"));
        let mut set = json!({"samples":1,"denoise":false});
        if let Some(camera) = camera { set["camera"] = json!(camera); }
        let reply = session.send(json!({"id":id,"op":"render","out":out,"profile":"std/previs","set":set}));
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["revision"], 1, "{reply}");
        assert_eq!(reply["installs"], 1, "{reply}");
        assert_eq!(reply["reuse"], if id == 1 { "reinstalled" } else { "updated" }, "{reply}");
        assert_eq!(&std::fs::read(&out).unwrap(), expected);
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join(format!("kept-{id}.png.meta.json"))).unwrap(),
        ).unwrap();
        assert_eq!(meta["frames"][0]["camera"], name);

        if id == 1 {
            let bad = session.send(json!({"id":2,"op":"render","out":out,"profile":"std/previs","set":{"camera":"missing"}}));
            assert_eq!(bad["kind"], "usage", "{bad}");
            let error = bad["error"].as_str().unwrap();
            assert!(error.contains("missing") && error.contains("cam") && error.contains("side view"), "{bad}");
        }
    }
    assert_eq!(session.send(json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn sampling_edits_retain_raster_installation_and_match_fresh_pictures() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("SKIP GPU session test: set VORK_GPU_TESTS=1 on a supported GPU");
        return;
    }
    let scratch = std::env::temp_dir().join(format!("vork-session-sample-edits-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let root = scratch.as_path();
    let mut document: serde_json::Value = serde_json::from_str(include_str!("../../../examples/first-scene.json")).unwrap();
    document["render"]["resolution"] = serde_json::json!([64, 48]);
    let mut session = Session::start();
    assert_eq!(session.open(0, &document, root)["ok"], true);
    let mut references = std::collections::BTreeMap::new();
    for (index, (samples, seed)) in [(1, 0), (16, 0), (16, 31), (64, 31), (16, 0), (1, 0)].into_iter().enumerate() {
        let fresh = references.entry((samples, seed)).or_insert_with(|| {
            let setting = format!("samples={samples}");
            let seed_setting = format!("seed={seed}");
            cold_with(root, &document, &format!("fresh-{index}"), &["--set", &setting, "--set", &seed_setting])
        });
        let out = root.join(format!("kept-{index}.png"));
        let reply = session.send(serde_json::json!({
            "id": index + 1, "op": "render", "out": out, "profile": "std/draft",
            "set": {"samples": samples, "seed": seed, "denoise": false}
        }));
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["installs"], 1, "{reply}");
        assert_eq!(reply["device_reused"], index != 0, "{reply}");
        assert_eq!(reply["install_reused"], index != 0, "{reply}");
        assert_eq!(reply["reuse"], if index == 0 { "reinstalled" } else if index == 2 { "reused" } else { "updated" }, "{reply}");
        assert_eq!(reply["report"]["render_settings"]["samples"], samples, "{reply}");
        assert_eq!(std::fs::read(out).unwrap(), *fresh, "samples={samples}");
        assert_eq!(references[&(1, 0)] == references[&(samples, seed)], samples == 1, "samples={samples}");
    }
    assert!(references[&(16, 0)] != references[&(16, 31)], "editing the seed must change the picture");
    assert_eq!(session.send(serde_json::json!({"id": 7, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(scratch).unwrap();
}

#[test]
fn camera_reopens_use_the_delivered_installation_after_the_first_render() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    let root = std::env::temp_dir().join(format!("vork-session-camera-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let original = scene(60., 0.5);
    let mut moved = original.clone();
    moved["nodes"][3]["translation"][0] = 0.3.into();
    let mut session = Session::start();
    assert_eq!(session.open(1, &original, &root)["ok"], true);
    let reopened = session.open(2, &moved, &root);
    assert_open(reopened, serde_json::json!({"id": 2, "ok": true, "revision": 2, "reuse": "reloaded",
        "changed": [["nodes", "cam", "translation"]]}));

    for (id, document, reuse) in [(3, &moved, false), (5, &original, true)] {
        if reuse {
            assert_eq!(session.open(id - 1, document, &root)["reuse"], "updated");
        }
        let out = root.join(format!("kept-{id}.png"));
        let rendered = session.send(serde_json::json!({"id": id, "op": "render", "out": out, "profile": "std/draft",
            "set": {"samples": 1, "denoise": false, "resolution": "32x24"}}));
        assert_eq!(rendered["ok"], true, "{rendered}");
        assert_eq!(rendered["device_reused"], reuse, "{rendered}");
        assert_eq!(rendered["install_reused"], reuse, "{rendered}");
        assert_eq!(rendered["installs"], 1, "{rendered}");
        assert_eq!(rendered["reuse"], if reuse { "reused" } else { "reinstalled" }, "{rendered}");
        let fresh = cold_with(&root, document, &format!("fresh-{id}"), &["--set", "resolution=32x24"]);
        assert_eq!(std::fs::read(out).unwrap(), fresh);
    }
    assert_eq!(session.send(serde_json::json!({"id": 6, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn reopened_documents_reuse_what_they_can_and_match_one_shot_pictures() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("SKIP GPU session test: set VORK_GPU_TESTS=1 on a supported GPU");
        return;
    }
    let root = std::env::temp_dir().join(format!("vork-session-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let (dim, bright, bigger) = (scene(60., 0.5), scene(140., 0.5), scene(140., 0.7));
    let (first, second) = (composited(["offset", "gain"]), composited(["gain", "offset"]));
    let cold_dim = cold(&root, &dim, "cold-dim");
    let cold_bright = cold(&root, &bright, "cold-bright");
    let cold_bigger = cold(&root, &bigger, "cold-bigger");
    let cold_first = cold(&root, &first, "cold-first");
    let cold_second = cold(&root, &second, "cold-second");
    assert!(cold_dim != cold_bright && cold_bright != cold_bigger && cold_first != cold_second, "the edits must change the picture");
    let scene_path = root.join("cold-dim.json");

    let mut session = Session::start();
    // The first open has nothing to compare with.
    let reply = session.send(serde_json::json!({"id": 1, "op": "open", "scene": scene_path}));
    assert_open(reply, serde_json::json!({"id": 1, "ok": true, "revision": 1, "reuse": "reinstalled", "changed": []}));
    let rendered = session.render(2, &root.join("s0.png"));
    assert_eq!(rendered["reuse"], "reinstalled");
    assert_eq!(rendered["installs"], 1);
    assert_eq!(rendered["device_reused"], false, "{rendered}");
    assert_eq!(rendered["install_reused"], false, "{rendered}");
    assert_eq!(std::fs::read(root.join("s0.png")).unwrap(), cold_dim, "first session render differs from the one-shot render");

    // The identical document again: nothing dropped, nothing written.
    let reply = session.send(serde_json::json!({"id": 3, "op": "open", "scene": scene_path}));
    assert_open(reply, serde_json::json!({"id": 3, "ok": true, "revision": 2, "reuse": "reused", "changed": []}));
    let again = session.render(4, &root.join("s0b.png"));
    assert_eq!(again["reuse"], "reused", "{again}");
    assert_eq!(again["installs"], 1);
    assert_eq!(again["device_reused"], true);
    assert_eq!(again["install_reused"], true);
    assert_eq!(std::fs::read(root.join("s0b.png")).unwrap(), cold_dim);

    // A light energy change is written into the installed records in place.
    let reply = session.open(5, &bright, &root);
    assert_open(reply, serde_json::json!({"id": 5, "ok": true, "revision": 3, "reuse": "updated", "changed": [["nodes", "key", "energy"]]}));
    let updated = session.render(6, &root.join("s1.png"));
    assert_eq!(updated["reuse"], "reused", "{updated}");
    assert_eq!(updated["installs"], 1);
    assert_eq!(updated["install_reused"], true);
    assert_eq!(std::fs::read(root.join("s1.png")).unwrap(), cold_bright, "value-updated session render differs from the one-shot render");

    // Geometry is an installed fact: the document is reinstalled on the kept device.
    let reply = session.open(7, &bigger, &root);
    assert_open(reply, serde_json::json!({"id": 7, "ok": true, "revision": 4, "reuse": "reloaded", "changed": [["nodes", "ball", "geometry", "radius"]]}));
    // The open prepared the candidate under the last render's options and kept
    // it, so this render draws from it without installing again.
    let reinstalled = session.render(8, &root.join("s2.png"));
    assert_eq!(reinstalled["reuse"], "reused", "{reinstalled}");
    assert_eq!(reinstalled["installs"], 2);
    assert_eq!(reinstalled["device_reused"], true);
    assert_eq!(reinstalled["install_reused"], true, "{reinstalled}");
    assert_eq!(std::fs::read(root.join("s2.png")).unwrap(), cold_bigger, "reinstalled session render differs from the one-shot render");

    // A document the loader refuses fails at its authored path; the previous revision still renders.
    let mut broken = bigger.clone();
    broken["nodes"][2]["energy"] = "bright".into();
    let reply = session.open(9, &broken, &root);
    assert_eq!(reply["ok"], false);
    assert_eq!(reply["kind"], "scene", "{reply}");
    assert!(reply["error"].as_str().unwrap().contains("energy"), "{reply}");
    let kept = session.render(10, &root.join("s2b.png"));
    assert_eq!(kept["revision"], 4);
    assert_eq!(kept["reuse"], "reused", "{kept}");
    assert_eq!(kept["installs"], 2);
    let refused_warning = serde_json::json!({
        "code": "session_edit_refused", "requested": {"operation": "open"},
        "dropped": "Rendered revision 4. The latest session edit was refused."
    });
    assert_eq!(kept["warnings"].as_array().unwrap().last().unwrap(), &serde_json::json!({
        "code":"session_edit_refused", "subject":{"operation":"open"}, "message":refused_warning["dropped"]
    }));
    assert!(kept["result"]["warnings"].as_array().unwrap().contains(&refused_warning), "{kept}");
    assert_eq!(std::fs::read(root.join("s2b.png")).unwrap(), cold_bigger);

    // What only an install can refuse is refused by open too, with the one-shot's
    // error: a program that does not compile, a missing external buffer, a missing
    // scene file. The previous revision keeps rendering after each.
    let mut invalid = bigger.clone();
    invalid["nodes"][0]["materials"] = serde_json::json!([{"program": {"source": "THIS IS NOT A VALID SLANG PROGRAM"}}]);
    std::fs::write(root.join("invalid.json"), serde_json::to_vec(&invalid).unwrap()).unwrap();
    let invalid_error = cold_error(&root.join("invalid.json")).replace("invalid.json", "(document)");
    assert!(invalid_error.contains("materials[0].program"), "{invalid_error}");
    // The compiler's diagnostic runs over several lines; the one-shot's first line is the contract.
    let first_line = |reply: &serde_json::Value| reply["error"].as_str().unwrap().lines().next().unwrap().to_owned();
    let reply = session.open(30, &invalid, &root);
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(first_line(&reply), invalid_error, "{reply}");
    // The same refused document again is refused again, not remembered as current.
    let reply = session.open(36, &invalid, &root);
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(first_line(&reply), invalid_error, "{reply}");
    let mut unreadable = bigger.clone();
    unreadable["buffers"] = serde_json::json!({"positions": {"type": "vec3", "file": "missing.bin", "count": 3}});
    unreadable["nodes"][0]["geometry"] = serde_json::json!({"attributes": {"POSITION": "positions"}});
    std::fs::write(root.join("unreadable.json"), serde_json::to_vec(&unreadable).unwrap()).unwrap();
    let reply = session.open(31, &unreadable, &root);
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(reply["error"], cold_error(&root.join("unreadable.json")).replace("unreadable.json", "(document)"), "{reply}");
    let missing = root.join("nope.json");
    let reply = session.send(serde_json::json!({"id": 32, "op": "open", "scene": missing}));
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(reply["kind"], "io", "{reply}");
    assert_eq!(reply["error"], cold_error(&missing), "{reply}");
    let kept = session.render(33, &root.join("s2c.png"));
    assert_eq!(kept["revision"], 4);
    assert_eq!(kept["reuse"], "reused", "{kept}");
    assert_eq!(kept["installs"], 2);
    assert_eq!(kept["warnings"].as_array().unwrap().last().unwrap(), &serde_json::json!({
        "code":"session_edit_refused", "subject":{"operation":"open"}, "message":refused_warning["dropped"]
    }));
    assert!(kept["result"]["warnings"].as_array().unwrap().contains(&refused_warning), "{kept}");
    assert_eq!(std::fs::read(root.join("s2c.png")).unwrap(), cold_bigger);

    // set values spelled as the CLI spells them are read as the CLI reads them.
    let cold_small = cold_with(&root, &bigger, "cold-small", &["--set", "resolution=32x24"]);
    let reply = session.send(serde_json::json!({"id": 34, "op": "render", "out": root.join("small.png"), "profile": "std/draft",
        "set": {"samples": "1", "denoise": false, "resolution": "32x24"}}));
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["installs"], 2, "{reply}");
    assert_eq!(std::fs::read(root.join("small.png")).unwrap(), cold_small);
    let reply = session.send(serde_json::json!({"id": 35, "op": "render", "out": root.join("small.png"), "set": {"resolution": "wide"}}));
    assert_eq!(reply["kind"], "usage", "{reply}");

    // The first picture available: one sample, no denoise, labelled in the reply and
    // the sidecar; the final render after it is the ordinary one.
    let early = session.send(serde_json::json!({"id": 50, "op": "render", "out": root.join("early.png"), "profile": "std/draft",
        "set": {"samples": 4, "denoise": false}, "provisional": true}));
    assert_eq!(early["ok"], true, "{early}");
    assert_eq!(early["provisional"], true, "{early}");
    assert_eq!(early["report"]["render_settings"]["samples"], 1, "{early}");
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("early.png.meta.json")).unwrap()).unwrap();
    assert_eq!(meta["provisional"], true, "{meta}");
    let cold_four = cold_with(&root, &bigger, "cold-four", &["--set", "samples=4"]);
    let final_render = session.send(serde_json::json!({"id": 51, "op": "render", "out": root.join("final.png"), "profile": "std/draft",
        "set": {"samples": 4, "denoise": false}}));
    assert_eq!(final_render["ok"], true, "{final_render}");
    assert_eq!(final_render["provisional"], false, "{final_render}");
    assert_eq!(std::fs::read(root.join("final.png")).unwrap(), cold_four, "final after a provisional render differs from the one-shot render");
    assert_ne!(std::fs::read(root.join("early.png")).unwrap(), cold_four, "the provisional picture must differ from the final");
    let final_meta: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("final.png.meta.json")).unwrap()).unwrap();
    assert!(final_meta.get("provisional").is_none(), "{final_meta}");

    // A render that cannot read an external file fails before touching the device,
    // and nothing stale survives: restore the file and the installation is current again.
    let mut external = bigger.clone();
    external["buffers"] = serde_json::json!({"positions": {"type": "vec3", "file": "positions.bin", "count": 3}});
    external["nodes"][0]["geometry"] = serde_json::json!({"attributes": {"POSITION": "positions"}});
    let positions: Vec<u8> = [[-1f32, -1., 0.], [1., -1., 0.], [0., 1., 0.]].iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(root.join("positions.bin"), &positions).unwrap();
    let cold_triangle = cold(&root, &external, "cold-triangle");
    let reply = session.open(40, &external, &root);
    assert_eq!(reply["ok"], true, "{reply}");
    let before = session.render(41, &root.join("tri0.png"));
    assert_eq!(std::fs::read(root.join("tri0.png")).unwrap(), cold_triangle);
    std::fs::remove_file(root.join("positions.bin")).unwrap();
    let reply = session.send(serde_json::json!({"id": 42, "op": "render", "out": root.join("tri1.png"), "profile": "std/draft", "set": {"samples": 1, "denoise": false}}));
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(reply["kind"], "io", "{reply}");
    assert!(reply["error"].as_str().unwrap().contains("positions.bin"), "{reply}");
    std::fs::write(root.join("positions.bin"), &positions).unwrap();
    let after = session.render(43, &root.join("tri2.png"));
    assert!(!after["result"]["warnings"].as_array().unwrap().iter()
        .any(|warning| warning["code"] == "session_edit_refused"), "{after}");
    assert_eq!(after["reuse"], "reused", "{after}");
    assert_eq!(after["installs"], before["installs"], "{after}");
    assert_eq!(after["device_reused"], true, "{after}");
    assert_eq!(std::fs::read(root.join("tri2.png")).unwrap(), cold_triangle, "recovered render differs from the one-shot render");

    // Unnamed compositor entries pair by position: a reorder reloads that part and
    // the picture equals a cold render of the reordered document.
    let reply = session.open(11, &first, &root);
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["reuse"], "reloaded", "{reply}");
    // Render uses the authored installation already prepared by open.
    let composed = session.render(12, &root.join("s3.png"));
    assert_eq!(composed["reuse"], "reused", "{composed}");
    assert_eq!(composed["install_reused"], true, "{composed}");
    assert_eq!(std::fs::read(root.join("s3.png")).unwrap(), cold_first, "composited session render differs from the one-shot render");
    let reply = session.open(13, &second, &root);
    assert_open(reply, serde_json::json!({"id": 13, "ok": true, "revision": 7, "reuse": "reloaded",
        "changed": [["composition", "compositor"]]}));
    let reordered = session.render(14, &root.join("s4.png"));
    assert_eq!(reordered["reuse"], "reused", "{reordered}");
    assert_eq!(std::fs::read(root.join("s4.png")).unwrap(), cold_second, "reordered session render differs from the one-shot render");
    // An unchanged authored document keeps the already composited installation.
    let reply = session.open(19, &second, &root);
    assert_open(reply, serde_json::json!({"id": 19, "ok": true, "revision": 8, "reuse": "reused", "changed": []}));
    let again = session.render(20, &root.join("s4b.png"));
    assert_eq!(again["reuse"], "reused", "{again}");
    assert_eq!(std::fs::read(root.join("s4b.png")).unwrap(), cold_second);

    // An external program file is read again on every identical reopen: a broken file
    // is refused (twice), and the restored file is accepted and renders like cold.
    let gain = "import session_gain; struct Inputs { float gain=0.5; }; float4 composite(CompositeContext ctx, Inputs inputs) { float4 c=compositor_sample(ctx.uv); return float4(c.rgb*session_scale(inputs.gain),c.a); }";
    let imported = root.join("session_gain.slang");
    let original = "public float session_scale(float x) { return x; }";
    std::fs::write(&imported, original).unwrap();
    std::fs::write(root.join("gain.slang"), gain).unwrap();
    let mut filed = scene(140., 0.5);
    filed["programs"] = serde_json::json!({"gain": {"file": "gain.slang"}});
    filed["materials"] = serde_json::json!({"gain": {"program": "gain"}});
    filed["composition"]["space"] = "3d".into(); filed["composition"]["compositor"] = serde_json::json!(["gain"]);
    let cold_filed = cold(&root, &filed, "cold-filed");
    // Without a previous delivery both opens publish structurally valid revisions.
    {
        let mut initial = Session::start();
        assert_eq!(initial.open(1, &filed, &root)["revision"], 1);
        assert_eq!(initial.open(2, &invalid, &root)["revision"], 2);
        let failed = initial.send(serde_json::json!({"id": 3, "op": "render",
            "profile": "std/draft", "out": root.join("invalid-look.png"),
            "set": {"samples": 1, "denoise": false}}));
        assert_eq!(failed["ok"], false, "{failed}");
        assert_eq!(first_line(&failed), invalid_error, "{failed}");
        let current = initial.send(serde_json::json!({"id": 6, "op": "ask",
            "questions": [{"field": "nodes.key.energy"}]}));
        assert_eq!(current["revision"], 2, "{current}");
        assert_eq!(current["answers"], serde_json::json!([140.0]), "{current}");
        assert_eq!(initial.open(4, &filed, &root)["revision"], 3);
        let recovered = initial.render(5, &root.join("initial-recovered.png"));
        assert_eq!(recovered["revision"], 3);
        assert_eq!(recovered["installs"], 1);
        assert_eq!(std::fs::read(root.join("initial-recovered.png")).unwrap(), cold_filed);
    }
    let reply = session.open(21, &filed, &root);
    assert_eq!(reply["ok"], true, "{reply}");
    session.render(22, &root.join("f0.png"));
    assert_eq!(std::fs::read(root.join("f0.png")).unwrap(), cold_filed);
    // The render reads the file again, not only the open: an edit between the two
    // invalidates the retained installation and renders like a one-shot of the edit.
    let reply = session.open(60, &filed, &root);
    assert_eq!(reply["ok"], true, "{reply}");
    std::fs::write(&imported, "public float session_scale(float x) { return 0.5*x; }").unwrap();
    let cold_dimmer = cold(&root, &filed, "cold-dimmer");
    assert_ne!(cold_dimmer, cold_filed);
    let cold_small_dimmer = cold_with(&root, &filed, "cold-dimmer-small", &["--set", "resolution=32x24"]);
    let edited = session.render(61, &root.join("f0b.png"));
    assert_eq!(edited["ok"], true, "{edited}");
    assert_eq!(edited["install_reused"], false, "{edited}");
    assert_eq!(std::fs::read(root.join("f0b.png")).unwrap(), cold_dimmer, "render after an external program edit differs from the one-shot of the edited state");
    std::fs::write(root.join("gain.slang"), "THIS IS NOT A VALID SLANG PROGRAM").unwrap();
    for id in [23, 24] {
        let reply = session.open(id, &filed, &root);
        assert_eq!(reply["ok"], false, "{reply}");
        assert!(reply["error"].as_str().unwrap().contains("gain.slang"), "{reply}");
    }
    // A rejected open keeps the last successfully rendered revision reproducible
    // even while the candidate's external source is still invalid.
    let reply = session.render(25, &root.join("f1.png"));
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["revision"], edited["revision"], "{reply}");
    assert_eq!(std::fs::read(root.join("f1.png")).unwrap(), cold_dimmer);
    let smaller = session.send(serde_json::json!({"id": 250, "op": "render", "out": root.join("rollback-small.png"),
        "profile": "std/draft", "set": {"samples": 1, "denoise": false, "resolution": "32x24"}}));
    assert_eq!(smaller["ok"], true, "{smaller}");
    assert_eq!(std::fs::read(root.join("rollback-small.png")).unwrap(), cold_small_dimmer);
    std::fs::write(&imported, original).unwrap();
    std::fs::write(root.join("gain.slang"), gain).unwrap();
    let reply = session.open(26, &filed, &root);
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["reuse"], "reloaded", "{reply}");
    let restored = session.render(27, &root.join("f2.png"));
    assert_eq!(restored["reuse"], "reused", "{restored}");
    assert_eq!(std::fs::read(root.join("f2.png")).unwrap(), cold_filed, "restored-program render differs from the one-shot render");

    // Usage errors are replies, not worker deaths; the removed patch request too.
    let reply = session.send(serde_json::json!({"id": 15, "op": "open", "scene": scene_path, "document": {}}));
    assert_eq!(reply["kind"], "usage", "{reply}");
    assert!(reply["error"].as_str().unwrap().contains("not both"), "{reply}");
    let reply = session.send(serde_json::json!({"id": 16, "op": "render", "out": root.join("x.webp")}));
    assert_eq!(reply["kind"], "usage", "{reply}");
    let reply = session.send(serde_json::json!({"id": 17, "op": "patch", "ops": []}));
    assert_eq!(reply["kind"], "usage", "{reply}");
    // A render whose options are refused leaves nothing behind: the next open of a
    // valid document succeeds and its render matches the one-shot.
    let reply = session.send(serde_json::json!({"id": 62, "op": "render", "out": root.join("bad.png"), "profile": "std/draft", "set": {"samples": 0, "denoise": false}}));
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(reply["kind"], "usage", "{reply}");
    let reply = session.open(63, &bigger, &root);
    assert_eq!(reply["ok"], true, "{reply}");
    let recovered = session.render(64, &root.join("s2b.png"));
    assert_eq!(recovered["ok"], true, "{recovered}");
    assert_eq!(std::fs::read(root.join("s2b.png")).unwrap(), cold_bigger, "render after a refused render differs from the one-shot render");

    let reply = session.send(serde_json::json!({"id": 18, "op": "close"}));
    assert_eq!(reply, serde_json::json!({"id": 18, "ok": true}));
    let status = session.child.wait().unwrap();
    assert!(status.success(), "{status}");
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn warm_fixed_path_stages_are_counted_in_session_consumption() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let document = scene(140., 0.5);
    // Start a fresh process for the second install so it reads compiled code
    // from disk instead of reusing the installed pipelines in memory.
    for name in ["first.png", "warm.png"] {
        let stages = root.join(format!("{name}.stages.jsonl"));
        let mut command = Command::new(binary());
        command.env("VORK_PATH_STAGE_EVENTS", &stages);
        let mut session = Session::command(command);
        let opened = session.open(1, &document, root);
        assert_eq!(opened["ok"], true, "{opened}");
        let reply = session.send(json!({"id":2,"op":"render","out":root.join(name),
            "profile":"std/path","set":{"samples":1,"denoise":false}}));
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["_internal"]["install_count"], 1, "{reply}");
        assert_eq!(session.send(json!({"id":3,"op":"close"}))["ok"], true);
        assert!(session.child.wait().unwrap().success());
        if name == "warm.png" {
            // Each request in this built-in scene loads a fixed raygen stage.
            // Other artifacts can contribute hits even without those reads.
            let fixed_stages = std::fs::read_to_string(&stages).unwrap().lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .filter(|event| event["event"] == "path_stage_request").count() as u64;
            assert!(fixed_stages > 0, "{reply}");
            let compiler = &reply["_internal"]["compiler"];
            assert_eq!(compiler["slang_code_generation"]["count"], 0, "{reply}");
            assert!(compiler["artifact_cache_hits"].as_u64().unwrap() >= fixed_stages,
                "{fixed_stages} fixed path stages requested: {reply}");
        }
    }
}

#[test]
fn program_preparation_and_render_consumption_charge_work_once() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut session = Session::start();
    let mut document = composited(["offset", "gain"]);
    // Put the temp directory's random name and the full timestamp into a Slang
    // token so this run has its own artifact keys and still shares setup artifacts.
    let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let nonce = blake3::hash(format!("{}:{started}", root.display()).as_bytes());
    let body = |offset: &str| format!("struct Inputs {{}}; float4 composite(CompositeContext c, Inputs i) {{
        float scale_{nonce} = {offset};
        return compositor_sample(c.uv) * scale_{nonce};
    }}");
    let set = |document: &mut serde_json::Value, source: String| document["programs"]["offset"]["source"] = source.into();
    set(&mut document, body("0.1"));
    let first = session.open(1, &document, root);
    assert_eq!(first["_internal"]["install_count"], 0, "{first}");
    let first = session.render(2, &root.join("first.png"));
    assert_eq!(first["_internal"]["install_count"], 1, "{first}");

    for (step, (value, compiles)) in [("0.2", true), ("0.1", false)].into_iter().enumerate() {
        let revision = step + 2;
        let id = (step * 3 + 3) as u32;
        set(&mut document, body(value));
        let opened = session.open(id, &document, root);
        let preparation = &opened["_internal"];
        assert_eq!(opened["ok"], true, "{opened}");
        assert_eq!(preparation["revision"], revision, "{opened}");
        assert_eq!(preparation["install_count"], 1, "{opened}");
        assert_eq!(opened["reuse"], if compiles { "recompiled" } else { "reloaded" }, "{opened}");
        let compiler = &preparation["compiler"];
        assert_eq!(compiler["slang_code_generation"]["count"].as_u64().unwrap() > 0, compiles, "{opened}");
        if !compiles { assert!(compiler["artifact_cache_hits"].as_u64().unwrap() > 0, "{opened}"); }
        for render in 1..=2 {
            let reply = session.render(id + render, &root.join(format!("look-{id}-{render}.png")));
            let consumed = &reply["_internal"];
            assert_eq!(consumed["revision"], revision, "{reply}");
            assert_eq!(reply["reuse"], "reused", "{reply}");
            assert_eq!(consumed["reuse"], "reused", "{reply}");
            assert_eq!(consumed["install_count"], 0, "{reply}");
            assert_eq!(consumed["install_ms"], 0, "{reply}");
            // The first draw can build its delivery pipeline from the installed
            // program. The second draw has both the install and that pipeline.
            if render == 2 {
                assert_eq!(consumed["compiler"]["slang_code_generation"]["count"], 0, "{reply}");
            }
            assert_eq!(reply["installs"], revision, "{reply}");
        }
    }
    assert_eq!(session.send(json!({"id":9,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn end_of_input_closes_the_worker_without_a_device() {
    let mut child = Command::new(binary()).arg("session")
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "not json").unwrap();
        writeln!(stdin, r#"{{"id": 7, "op": "render", "out": "x.png"}}"#).unwrap();
        writeln!(stdin, r#"{{"id": 8, "op": "open", "scene": "/nonexistent/scene.json"}}"#).unwrap();
        writeln!(stdin, r#"{{"id": 9, "op": "open"}}"#).unwrap();
    }
    drop(child.stdin.take());
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");
    let replies: Vec<serde_json::Value> = String::from_utf8_lossy(&output.stdout).lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(replies.len(), 4, "{replies:?}");
    assert_eq!(replies[0]["kind"], "usage");
    assert_eq!(replies[1]["id"], 7);
    assert!(replies[1]["error"].as_str().unwrap().contains("no scene is open"), "{replies:?}");
    assert_eq!(replies[2]["ok"], false);
    assert_eq!(replies[3]["kind"], "usage", "{replies:?}");
    assert!(!String::from_utf8_lossy(&output.stderr).contains("panicked"), "{output:?}");
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn eof_from_write_only_pipe_or_idle_noncanonical_terminal_closes_the_worker() {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::time::{Duration, Instant};

    fn expect_eof(stdin: Stdio, source: &str) {
        let mut child = Command::new(binary()).arg("session")
            .stdin(stdin).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= deadline {
                child.kill().unwrap();
                let output = child.wait_with_output().unwrap();
                panic!("{source}: worker did not exit at EOF: {output:?}");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success() && output.stdout.is_empty(), "{source}: {output:?}");
    }

    let (_reader, writer) = std::io::pipe().unwrap();
    expect_eof(Stdio::from(writer), "write-only pipe");

    let (mut master, mut slave) = (-1, -1);
    // SAFETY: openpty writes to both descriptors on success; optional arguments are null.
    assert_eq!(unsafe {
        libc::openpty(&mut master, &mut slave, std::ptr::null_mut(), std::ptr::null(), std::ptr::null())
    }, 0, "{}", std::io::Error::last_os_error());
    // SAFETY: both descriptors are newly opened and each is owned once.
    let (_master, slave) = unsafe { (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave)) };
    let fd = slave.as_raw_fd();
    let mut termios = std::mem::MaybeUninit::<libc::termios>::uninit();
    // SAFETY: tcgetattr initializes termios on success.
    assert_eq!(unsafe { libc::tcgetattr(fd, termios.as_mut_ptr()) }, 0);
    let mut termios = unsafe { termios.assume_init() };
    termios.c_lflag &= !libc::ICANON;
    termios.c_cc[libc::VMIN] = 0;
    termios.c_cc[libc::VTIME] = 1;
    // SAFETY: termios contains the slave's settings with the read mode adjusted.
    assert_eq!(unsafe { libc::tcsetattr(fd, libc::TCSANOW, &termios) }, 0);
    expect_eof(Stdio::from(slave), "idle noncanonical terminal");
}

/// Expansion consumes sources before file admission; compare its current output
/// with the actual installation, including after a render-time source edit.
#[test]
fn expanded_sources_refresh_without_reopening_and_keep_the_installed_snapshot() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("SKIP GPU session test: set VORK_GPU_TESTS=1 on a supported GPU");
        return;
    }
    let root = std::env::temp_dir().join(format!("vork-session-expansion-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let font = root.join("font.ttf");
    let regular = include_bytes!("../../vork-std/tests/fonts/LiberationSans-Regular.ttf");
    let bold = include_bytes!("../../vork-std/tests/fonts/LiberationSans-Bold.ttf");
    let mut session = Session::start();
    let mut references: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = None;
    for placement in ["inline", "named", "nested"] {
        let geometry = serde_json::json!({"std":"text","body":"WWii","font":"font.ttf",
            "size":1,"align_x":"center","align_y":"center"});
        let mut doc = serde_json::json!({"version":2,"render":{"resolution":[128,64]},"nodes":[
            {"type":"mesh","geometry":geometry,"materials":[{"inputs":{"base_color":[0.05,0.05,0.05],"specular_weight":0}}]},
            {"type":"camera","translation":[0,0,4],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":1.5,"fit":"vertical"}}},
            {"type":"light","shape":"environment","color":[1,1,1]}]});
        if placement == "named" {
            doc["geometry"] = serde_json::json!({"letters":geometry});
            doc["nodes"][0]["geometry"] = "letters".into();
        } else if placement == "nested" {
            doc["nodes"][0] = serde_json::json!({"children":[doc["nodes"][0]]});
        }
        // All three placements expand the exact same geometry, so compute the three
        // one-shot cold references once and verify every placement against them.
        let (before, after, shifted) = references.get_or_insert_with(|| {
            std::fs::write(&font, regular).unwrap();
            let before = cold(&root, &doc, &format!("{placement}-regular"));
            std::fs::write(&font, bold).unwrap();
            let after = cold(&root, &doc, &format!("{placement}-bold"));
            assert_ne!(before, after, "the replacement must change visible glyphs");
            let mut shifted_doc = doc.clone();
            shifted_doc["nodes"][1]["translation"] = serde_json::json!([0.1,0,4]);
            let shifted = cold(&root, &shifted_doc, &format!("{placement}-shifted"));
            (before, after, shifted)
        });
        let (before, after, shifted) = (before.as_slice(), after.as_slice(), shifted.as_slice());
        std::fs::write(&font, regular).unwrap();
        assert_eq!(session.open(1, &doc, &root)["ok"], true);
        let out = root.join("session.png");
        session.render(2, &out);
        assert_eq!(std::fs::read(&out).unwrap(), before);
        assert_eq!(session.render(3, &out)["install_reused"], true);
        // Reviewer's witness: replace the font at the same path without open.
        std::fs::write(&font, bold).unwrap();
        let changed = session.render(4, &out);
        assert_eq!(changed["install_reused"], false, "{changed}");
        assert_eq!(changed["device_reused"], true, "{changed}");
        assert_eq!(std::fs::read(&out).unwrap(), after);
        assert_eq!(session.render(5, &out)["install_reused"], true);
        // Last-open was A; actual install is B. Reopening A must not keep B.
        std::fs::write(&font, regular).unwrap();
        let restored = session.open(6, &doc, &root);
        assert_eq!(restored["reuse"], "reloaded", "{restored}");
        session.render(7, &out);
        assert_eq!(std::fs::read(&out).unwrap(), before);
        // A value edit after rendering B must compare with B's snapshot.
        std::fs::write(&font, bold).unwrap();
        session.render(8, &out);
        doc["nodes"][1]["translation"] = serde_json::json!([0.1,0,4]);
        let updated = session.open(9, &doc, &root);
        assert_eq!(updated["reuse"], "updated", "{updated}");
        let rendered = session.render(10, &out);
        assert_eq!(rendered["reuse"], "reused", "{rendered}");
        assert_eq!(std::fs::read(&out).unwrap(), shifted);
        for corrupt in [false, true] {
            if corrupt { std::fs::write(&font, b"not a font").unwrap(); }
            else { std::fs::remove_file(&font).unwrap(); }
            let rejected = session.send(serde_json::json!({"id":11,"op":"render","out":out,"profile":"std/draft"}));
            assert_eq!(rejected["ok"], false, "{rejected}");
            assert!(rejected["error"].as_str().unwrap().contains("font"), "{rejected}");
            assert_eq!(session.open(14, &doc, &root)["ok"], false);
            session.render(15, &out);
            assert_eq!(std::fs::read(&out).unwrap(), shifted);
            std::fs::write(&font, bold).unwrap();
            let repaired = session.render(12, &out);
            assert_eq!(repaired["device_reused"], true, "{repaired}");
            assert_eq!(repaired["install_reused"], true, "{repaired}");
            assert_eq!(std::fs::read(&out).unwrap(), shifted);
        }
    }
    assert_eq!(session.send(serde_json::json!({"id":13,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn footage_still_reaps_the_compositor_decoder() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-footage-still-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let clip = Command::new("ffmpeg").current_dir(&root)
        .args(["-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=128x64:r=4:d=4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "clip.mp4"])
        .output().expect("install ffmpeg for footage tests");
    assert!(clip.status.success(), "{}", String::from_utf8_lossy(&clip.stderr));

    let document = serde_json::json!({
        "version":2, "composition":{"space":"2d","color_space":"Linear Rec.709","compositor":["copy"]},
        "render":{"resolution":[128,64],"background":"transparent"},
        "nodes":[], "images":{"plate":{"file":"clip.mp4"}},
        "materials":{"copy":{"inputs":{"plate":{"image":"plate"}},"program":{"source":
            "import vork; struct Inputs { Image plate; }; float4 composite(CompositeContext c, Inputs i) { return compositor_sample(i.plate,c.uv); }"}}}
    });
    let scene = root.join("scene.json");
    std::fs::write(&scene, serde_json::to_vec(&document).unwrap()).unwrap();
    let render = || Command::new(binary()).arg("render").arg(&scene)
        .arg("--out").arg(root.join("still.png")).output().unwrap();
    let output = render();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    for message in ["Broken pipe", "Error muxing", "Error closing file", "Error writing trailer"] {
        assert!(!stderr.contains(message), "{stderr}");
    }
    let png = std::fs::read(root.join("still.png")).unwrap();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    // A pinned descriptor has no filename extension for FFprobe to guess from.
    // An actual MP4 header still identifies the demuxer and its missing moov.
    let path = root.join("clip.mp4");
    let original = std::fs::read(&path).unwrap();
    assert_eq!(&original[4..8], b"ftyp");
    let header = u32::from_be_bytes(original[..4].try_into().unwrap()) as usize;
    for (input, cause) in [(&original[..header], "moov atom not found"),
                           (b"not a playable movie".as_slice(), "probe video")] {
        std::fs::write(&path, input).unwrap();
        let output = render();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        for expected in ["clip.mp4", "restore a playable movie", cause] {
            assert!(stderr.contains(expected), "{stderr}");
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}

/// Admission and retention must agree for every sampled source, including changes
/// between requests. These fixtures use only builtins so authored programs cannot
/// accidentally disable the dependency path under test.
#[test]
fn sampled_sources_match_ordinary_renders_and_invalidate_missing_images() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("SKIP GPU session test: set VORK_GPU_TESTS=1 on a supported GPU");
        return;
    }
    let root = std::env::temp_dir().join(format!("vork-session-sources-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    const GREEN: &[u8] = &[137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 16, 0, 0, 0, 16, 8, 2, 0, 0, 0, 144, 145, 104, 54, 0, 0, 0, 21, 73, 68, 65, 84, 120, 156, 99, 96, 248, 207, 64, 26, 26, 213, 48, 170, 97, 248, 106, 0, 0, 145, 234, 255, 1, 36, 164, 229, 140, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130];
    const MAGENTA: &[u8] = &[137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 16, 0, 0, 0, 16, 8, 2, 0, 0, 0, 144, 145, 104, 54, 0, 0, 0, 22, 73, 68, 65, 84, 120, 156, 99, 248, 207, 240, 159, 36, 196, 48, 170, 97, 84, 195, 240, 213, 0, 0, 32, 211, 254, 16, 23, 153, 202, 184, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130];
    for (name, data) in [("plate.png", GREEN), ("0001.png", GREEN), ("0002.png", MAGENTA), ("magenta.png", MAGENTA)] {
        std::fs::write(root.join(name), data).unwrap();
    }
    let document = |file: &str| serde_json::json!({"version":2,
        "render":{"resolution":[64,48],"duration":1},
        "images":{"plate":{"file":file}},
        "materials":{"world":{"program":"std/environment_image","inputs":{"image":{"image":"plate"}}}},
        "nodes":[{"type":"light","shape":"environment","material":"world","energy":1},{"type":"camera"}]});
    let mut session = Session::start();
    // A real file retains; media follows ordinary enumeration/decoding and installs
    // again. Both opening a path and opening a document exercise the public worker.
    let movie = Command::new("ffmpeg").args(["-v", "error", "-y", "-loop", "1", "-i"])
        .arg(root.join("plate.png")).args(["-t", "0.1", "-c:v", "ffv1"])
        .arg(root.join("clip.mkv")).output().expect("install ffmpeg for movie tests");
    assert!(movie.status.success(), "{}", String::from_utf8_lossy(&movie.stderr));
    for (index, (file, retain)) in [("plate.png", true), ("%04d.png", false), ("clip.mkv", false)].iter().enumerate() {
        let doc = document(file);
        let name = format!("source-{index}");
        let expected = cold(&root, &doc, &name);
        let opened = session.send(serde_json::json!({"id":100,"op":"open","scene":root.join(format!("{name}.json"))}));
        assert_eq!(opened["ok"], true, "{opened}");
        for attempt in 0..2 {
            let path = root.join(format!("source-{index}-{attempt}.png"));
            let rendered = session.render(101, &path);
            if attempt == 1 { assert_eq!(rendered["install_reused"], *retain, "{rendered}"); }
            assert_eq!(std::fs::read(path).unwrap(), expected, "{file}");
        }
        assert_eq!(session.open(102, &doc, &root)["ok"], true);
        let reopened = session.render(103, &root.join("reopened.png"));
        assert_eq!(reopened["install_reused"], *retain, "{reopened}");
        assert_eq!(std::fs::read(root.join("reopened.png")).unwrap(), expected);
    }
    // A source can return to the last-open bytes after a render installed other
    // bytes. Opening must compare with the actual installation, not last-open.
    let mut file = document("plate.png");
    // Exercise disk replacement on a retained world with an authored consumer.
    file["programs"] = serde_json::json!({"pass": {"source": "struct Inputs {}; float4 composite(CompositeContext ctx, Inputs inputs) { return compositor_sample(ctx.uv); }"}});
    file["materials"]["pass"] = serde_json::json!({"program": "pass"});
    file["composition"] = serde_json::json!({"space":"3d", "compositor":["pass"]});
    assert_eq!(session.open(114, &file, &root)["ok"], true);
    session.render(115, &root.join("file-before.png"));
    std::fs::write(root.join("plate.png"), MAGENTA).unwrap();
    let edited = cold(&root, &file, "file-edited");
    let reply = session.render(116, &root.join("file-after.png"));
    assert_ne!(edited, std::fs::read(root.join("file-before.png")).unwrap());
    assert_eq!(reply["install_reused"], false, "{reply}");
    assert_eq!(std::fs::read(root.join("file-after.png")).unwrap(), edited);
    std::fs::write(root.join("plate.png"), GREEN).unwrap();
    let restored = session.open(117, &file, &root);
    assert_eq!(restored["reuse"], "reloaded", "{restored}");
    session.render(118, &root.join("file-restored.png"));
    assert_eq!(std::fs::read(root.join("file-restored.png")).unwrap(), std::fs::read(root.join("file-before.png")).unwrap());
    let sequence = document("%04d.png");
    assert_eq!(session.open(104, &sequence, &root)["ok"], true);
    let later = cold_with(&root, &sequence, "later", &["--at", "0.1"]);
    let reply = session.send(serde_json::json!({"id":105,"op":"render","out":root.join("later-session.png"),
        "at":0.1,"profile":"std/draft","set":{"samples":1,"denoise":false}}));
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(std::fs::read(root.join("later-session.png")).unwrap(), later);
    assert_ne!(later, cold(&root, &sequence, "first-frame"));

    let missing = document("missing.png");
    let magenta = cold(&root, &document("magenta.png"), "expected-magenta");
    let missing_path = root.join("missing.json");
    std::fs::write(&missing_path, serde_json::to_vec(&missing).unwrap()).unwrap();
    let output = Command::new(binary()).arg("render").arg(&missing_path).args(RENDER_ARGS)
        .arg("--out").arg(root.join("cold-missing.png")).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(String::from_utf8_lossy(&output.stderr).contains("magenta"));
    assert_eq!(std::fs::read(root.join("cold-missing.png")).unwrap(), magenta);
    assert_eq!(session.open(106, &missing, &root)["ok"], true);
    let mut first = None;
    for attempt in 0..2 {
        let path = root.join(format!("missing-{attempt}.png"));
        let reply = session.render(107, &path);
        assert_eq!(reply["install_reused"], true, "{reply}");
        let warnings = &reply["result"]["warnings"];
        assert_eq!(warnings[0]["code"], "missing_image", "{reply}");
        if let Some(installs) = first { assert_eq!(reply["installs"], installs, "{reply}"); }
        else { first = reply["installs"].as_u64(); }
        assert_eq!(std::fs::read(path).unwrap(), magenta);
    }
    // Repair, edit and remove the file without reopening the document.
    for (data, name) in [(GREEN, "repaired"), (MAGENTA, "edited")] {
        std::fs::write(root.join("missing.png"), data).unwrap();
        let expected = cold(&root, &missing, name);
        let path = root.join(format!("session-{name}.png"));
        let reply = session.render(108, &path);
        assert_eq!(reply["install_reused"], false, "{reply}");
        assert_eq!(std::fs::read(path).unwrap(), expected);
    }
    std::fs::remove_file(root.join("missing.png")).unwrap();
    let reply = session.render(109, &root.join("removed.png"));
    assert_eq!(reply["install_reused"], false, "{reply}");
    assert!(reply["result"]["warnings"].to_string().contains("missing_image"), "{reply}");
    assert_eq!(std::fs::read(root.join("removed.png")).unwrap(), magenta);
    assert_eq!(session.open(110, &missing, &root)["ok"], true);
    let mut unused = document("plate.png");
    unused["images"]["unused"] = serde_json::json!({"file":"unused-missing.png"});
    let expected = cold(&root, &unused, "unused");
    assert_eq!(session.open(112, &unused, &root)["ok"], true);
    let reply = session.render(113, &root.join("unused-session.png"));
    assert_eq!(reply["install_reused"], true, "{reply}");
    assert_eq!(std::fs::read(root.join("unused-session.png")).unwrap(), expected);
    assert_eq!(session.send(serde_json::json!({"id":111,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn canvas_repeats_install_warnings_and_resamples_keyed_paint_warnings() {
    use serde_json::{Value, json};

    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("SKIP GPU session test: set VORK_GPU_TESTS=1 on a supported GPU");
        return;
    }
    let root = std::env::temp_dir().join(format!("vork-session-warnings-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let root = root.as_path();
    let document = json!({
        "version": 2, "composition": {"space": "2d"},
        "render": {"resolution": [32, 24], "duration": 2, "fps": 2},
        "images": {"static": {"file": "static.png"}, "keyed": {"file": "keyed.png"}},
        "nodes": [
            {"type": "path", "name": "static", "d": "M0 0H16V24H0Z", "fill": {"image": "static", "fit": "fill"}},
            {"type": "path", "name": "keyed", "d": "M16 0H32V24H16Z", "fill": "lime"}
        ],
        "animation": [{"tracks": [{"path": ["nodes", "keyed", "fill"], "interpolation": "STEP",
            "keys": [[0, "lime"], [1, {"image": "keyed", "fit": "fill"}]]}]}]
    });
    let read_warnings = |name: &str| -> Value {
        let bytes = std::fs::read(root.join(format!("{name}.png.meta.json"))).unwrap();
        serde_json::from_slice::<Value>(&bytes).unwrap()["warnings"].clone()
    };
    let fresh = [cold_with(root, &document, "early", &["--at", "0"]),
                 cold_with(root, &document, "late", &["--at", "1"])];
    let fresh_warnings = [read_warnings("early"), read_warnings("late")];
    assert_eq!(fresh_warnings[0].as_array().unwrap().len(), 1);
    assert_eq!(fresh_warnings[1].as_array().unwrap().len(), 2);
    assert_eq!(fresh_warnings[0][0], fresh_warnings[1][0]);
    assert_eq!(fresh_warnings[1][1]["requested"]["file"], root.join("keyed.png").to_str().unwrap());
    assert_ne!(fresh[0], fresh[1]);

    let mut session = Session::start();
    assert_eq!(session.open(0, &document, root)["ok"], true);
    for (id, sample) in [1, 1, 0, 0, 1].into_iter().enumerate() {
        let name = format!("look-{id}");
        let out = root.join(format!("{name}.png"));
        let reply = session.send(json!({"id": id + 1, "op": "render", "out": out,
            "at": sample, "profile": "std/draft", "set": {"samples": 1, "denoise": false}}));
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["install_reused"], id != 0, "{reply}");
        assert_eq!(reply["installs"], 1, "{reply}");
        assert_eq!(reply["result"]["warnings"], fresh_warnings[sample], "{reply}");
        assert_eq!(read_warnings(&name), fresh_warnings[sample]);
        assert_eq!(std::fs::read(out).unwrap(), fresh[sample]);
    }
    // The next look adopts the restored still at the same published revision.
    std::fs::copy(root.join("early.png"), root.join("static.png")).unwrap();
    let repaired = cold_with(root, &document, "repaired", &["--at", "0"]);
    let out = root.join("look-repaired.png");
    let reply = session.render(10, &out);
    assert_eq!(reply["installs"], 2, "{reply}");
    assert_eq!(reply["result"]["warnings"], json!([]), "{reply}");
    assert_eq!(std::fs::read(out).unwrap(), repaired);

    // A changed open prepares at zero. Its keyed warning belongs to frame zero,
    // while the first requested look at time one still receives the install warning.
    let mut changed = document;
    changed["images"]["static"]["file"] = "other.png".into();
    changed["animation"][0]["tracks"][0]["keys"] =
        json!([[0, {"image": "keyed", "fit": "fill"}], [1, "lime"]]);
    let fresh = cold_with(root, &changed, "changed", &["--at", "1"]);
    let fresh_warnings = read_warnings("changed");
    assert_eq!(fresh_warnings.as_array().unwrap().len(), 1);
    assert_eq!(fresh_warnings[0]["requested"]["file"], root.join("other.png").to_str().unwrap());
    let opened = session.open(11, &changed, root);
    assert_eq!(opened["reuse"], "reloaded", "{opened}");
    let out = root.join("look-changed.png");
    let reply = session.send(json!({"id": 12, "op": "render", "out": out,
        "at": 1, "profile": "std/draft", "set": {"samples": 1, "denoise": false}}));
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["install_reused"], true, "{reply}");
    assert_eq!(reply["installs"], 3, "{reply}");
    assert_eq!(reply["result"]["warnings"], fresh_warnings, "{reply}");
    assert_eq!(std::fs::read(out).unwrap(), fresh);
    assert_eq!(session.send(json!({"id": 13, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn randomized_canvas_edits_patch_one_install_and_match_fresh_frames() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let directory = std::env::temp_dir().join(format!("vork-canvas-edits-{}", std::process::id()));
    let root = directory.as_path();
    std::fs::create_dir_all(root).unwrap();
    std::fs::write(root.join("font.ttf"), include_bytes!("../../vork-std/tests/fonts/LiberationSans-Regular.ttf")).unwrap();
    for (file, input) in [("a.mp4", "testsrc2=s=128x80:r=8:d=1"), ("b.mp4", "smptebars=s=128x80:r=8:d=1")] {
        let output = Command::new("ffmpeg").current_dir(root)
            .args(["-v", "error", "-f", "lavfi", "-i", input, "-c:v", "libx264", "-threads", "1", file]).output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    }
    let mut doc = json!({"version":2, "composition":{"space":"2d"},
        "render":{"resolution":[128,80], "fps":8, "duration":1},
        "images":{"plate":{"file":"a.mp4"}}, "nodes":[
            {"type":"path","name":"plate","d":"M0 0H128V80H0Z","fill":{"image":"plate","fit":"fill"}},
            {"type":"path","name":"box","d":"M0 0H38V18H0Z","fill":"white"},
            {"type":"text","name":"title","content":"A","font":"font.ttf","font-size":18,"fill":"white","translation":[12,20,0]}]});
    let mut session = Session::start();
    let mut seed = 2907u32;
    let mut random = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
    let mut edits = [0, 1, 2, 3];
    for step in 0..17 {
        if step > 0 {
            let slot = (step - 1) % edits.len();
            if slot == 0 {
                for i in (1..edits.len()).rev() { edits.swap(i, random() as usize % (i + 1)); }
            }
            match edits[slot] {
                0 => doc["nodes"][2]["content"] = format!("Edit {step}").into(),
                1 => doc["nodes"][2]["translation"] = json!([step + 2, 22 + random() % 18, 0]),
                2 => doc["nodes"][1]["fill"] = format!("#{:06x}", random()).into(),
                _ => doc["images"]["plate"]["file"] = if doc["images"]["plate"]["file"] == "a.mp4" { "b.mp4" } else { "a.mp4" }.into(),
            }
        }
        let opened = session.open(1, &doc, root);
        assert_eq!(opened["reuse"], if step == 0 { "reinstalled" } else { "updated" }, "step {step}: {opened}");
        let at = format!("{}/8", random() % 8);
        let out = root.join("look.png");
        let rendered = session.send(json!({"id":2,"op":"render","out":out,"at":at,"profile":"std/draft","set":{"samples":1,"denoise":false}}));
        assert_eq!(rendered["installs"], 1, "step {step}: {rendered}");
        assert_eq!(rendered["install_reused"], step > 0, "step {step}: {rendered}");
        let expected = cold_with(root, &doc, "fresh", &["--at", &at]);
        assert!(std::fs::read(&out).unwrap() == expected, "session differs from fresh at edit {step}, time {at}");
    }
    // Replace the bytes under the currently painted name. A refused candidate must still
    // render the previously published movie, including a seek that needs its pinned file.
    let current = doc["images"]["plate"]["file"].as_str().unwrap();
    let replacement = if current == "a.mp4" { "b.mp4" } else { "a.mp4" };
    let published = cold_with(root, &doc, "published", &["--at", "3/8"]);
    std::fs::copy(root.join(replacement), root.join("replacement.mp4")).unwrap();
    std::fs::rename(root.join("replacement.mp4"), root.join(current)).unwrap();
    let mut broken = doc.clone();
    broken["nodes"][2]["translation"] = json!([4, 8, 9]);
    assert_eq!(session.open(4, &broken, root)["ok"], false);
    let out = root.join("look.png");
    let look = json!({"id":5,"op":"render","out":out,"at":"3/8","profile":"std/draft","set":{"samples":1,"denoise":false}});
    assert_eq!(session.send(look.clone())["ok"], true);
    assert!(std::fs::read(&out).unwrap() == published, "refusal lost the pinned movie");
    let opened = session.open(6, &doc, root);
    assert_eq!(opened["reuse"], "updated", "{opened}");
    assert_eq!(session.send(look.clone())["installs"], 1);
    let replaced = cold_with(root, &doc, "replaced", &["--at", "3/8"]);
    assert!(replaced != published);
    assert!(std::fs::read(&out).unwrap() == replaced, "replacement kept the old decoder");

    // The current frame is 3/8. A title edit and another look there need no movie samples.
    doc["nodes"][2]["content"] = "New title".into();
    let opened = session.open(7, &doc, root);
    assert_eq!(opened["reuse"], "updated", "{opened}");
    let mut profiled = look;
    profiled["diagnostics"] = true.into();
    let rendered = session.send(profiled);
    assert_eq!(rendered["install_reused"], true, "{rendered}");
    let timings: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("look.png.timings.json")).unwrap()).unwrap();
    assert_eq!(timings["breakdown"]["input_decode_ms"].as_f64(), Some(0.), "title edit decoded the held movie");

    session.send(json!({"id":3,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

/// A direct matte needs its image publication when the edited document is planned at open.
#[test]
fn replacing_a_canvas_image_publishes_it_before_mask_planning() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-session-matte-image-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let output = root.join("session.png");
    let mut doc = json!({"version":2, "composition":{"space":"2d"}, "render":{"resolution":[128,64]},
        "images":{"plate":{"file":"plate.mp4"}}, "nodes":[
            {"type":"path","name":"cut","d":"M0 0H64V64H0Z","fill":{"image":"plate"},"mask-type":"luminance"},
            {"type":"path","name":"body","d":"M0 0H64V64H0Z","fill":"red","mask":"cut"},
            {"type":"path","name":"swatch","d":"M64 0H128V64H64Z","fill":{"image":"plate"}}
        ]});
    let mut session = Session::start();
    let mut previous = None;
    for (file, source, reuse) in [
        ("plate.mp4", Some("color=black:s=64x64"), Some("reinstalled")),
        ("plate.mp4", Some("color=white:s=64x64"), Some("updated")),
        ("wide.mp4", Some("color=gray:s=128x64"), Some("updated")),
        ("still.png", Some("color=blue:s=64x64"), None),
        ("still.png", Some("color=white:s=128x64"), None),
        ("still.png", None, Some("reused")),
    ] {
        if let Some(source) = source {
            let encoded = Command::new("ffmpeg").args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                source, "-frames:v", "1", "-threads", "1"]).arg(root.join(file)).output().unwrap();
            assert!(encoded.status.success(), "{}", String::from_utf8_lossy(&encoded.stderr));
        }
        doc["images"]["plate"]["file"] = file.into();
        let expected = cold(&root, &doc, "fresh");
        let opened = session.open(1, &doc, &root);
        assert_eq!(opened["ok"], true, "{file} {source:?}: {opened}");
        if let Some(reuse) = reuse { assert_eq!(opened["reuse"], reuse, "{opened}"); }
        session.render(2, &output);
        assert_eq!(std::fs::read(&output).unwrap(), expected, "{file} {source:?}");
        if let Some(before) = previous.as_ref() {
            assert_eq!(before == &expected, source.is_none(), "{file} {source:?}");
        }
        previous = Some(expected);
    }
    session.send(json!({"id":3,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

// Each completed render prints the cumulative count, including work in the preceding open.
fn input_decode_calls(log: &Path) -> u64 {
    let contents = std::fs::read_to_string(log).unwrap();
    let totals = contents.lines().rev().find_map(|line| line.strip_prefix("canvas host profile (inclusive process totals): ")).unwrap();
    serde_json::from_str::<serde_json::Value>(totals).unwrap()["canvas.input_decode"]["calls"].as_u64().unwrap()
}

#[test]
fn ordinary_clip_swap_decodes_only_the_requested_frame() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-session-clip-swap-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    for (file, pattern) in [("a.mp4", "testsrc2"), ("b.mp4", "smptebars")] {
        let output = Command::new("ffmpeg").args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
            &format!("{pattern}=s=64x64:r=4:d=6"), "-c:v", "libx264", "-threads", "1"]).arg(root.join(file)).output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    }
    let mut doc = json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[64,64],"fps":4,"duration":6},
        "images":{"clip":{"file":"a.mp4"}},"nodes":[{"name":"shot","type":"path","d":"M0 0H64V64H0Z","fill":{"image":"clip"}},
        {"name":"badge","type":"path","d":"M0 0H8V8H0Z","fill":"red"}]});
    let log = root.join("profile.log");
    let out = root.join("look.png");
    let mut session = Session::profiled(&log);
    let look = json!({"op":"render","at":5,"out":out,"profile":"std/draft","set":{"samples":1,"denoise":false}});
    assert_eq!(session.open(1, &doc, &root)["reuse"], "reinstalled");
    assert_eq!(session.send(look.clone())["ok"], true);
    let initial = input_decode_calls(&log);
    // Measure the installation checks shared by an edit and look with the movie held.
    doc["nodes"][1]["fill"] = "blue".into();
    assert_eq!(session.open(2, &doc, &root)["reuse"], "updated");
    assert_eq!(session.send(look.clone())["ok"], true);
    let mut last = input_decode_calls(&log);
    let edit_checks = last - initial;
    let mut previous = std::fs::read(&out).unwrap();
    for same_path in [false, true] {
        if same_path {
            std::fs::rename(root.join("a.mp4"), root.join("b.mp4")).unwrap();
        } else {
            doc["images"]["clip"]["file"] = "b.mp4".into();
        }
        let opened = session.open(3, &doc, &root);
        assert_eq!(opened["reuse"], "updated", "{opened}");
        assert_eq!(session.send(look.clone())["ok"], true);
        let count = input_decode_calls(&log);
        assert_eq!(count - last, edit_checks + 1, "expected only the requested movie frame, same path = {same_path}");
        last = count;
        let pixels = std::fs::read(&out).unwrap();
        assert!(pixels != previous && pixels == cold_with(&root, &doc, "fresh", &["--at","5"]));
        previous = pixels;
    }
    session.send(json!({"op":"close"}));
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn collapsed_matte_tracks_a_shared_movie_publication_across_seeks() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-shared-matte-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let movie = Command::new("ffmpeg").args(["-nostdin","-v","error","-y","-f","lavfi","-i",
        "color=white:s=32x32:r=1:d=3","-c:v","libx264","-threads","1"]).arg(root.join("film.mp4")).status().unwrap();
    assert!(movie.success());
    let doc = json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[64,32],"fps":1,"duration":3},
        "images":{"film":{"file":"film.mp4"}},"nodes":[
            {"type":"path","name":"reader","d":"M0 0H32V32H0Z","fill":{"image":"film"}},
            {"scale":[0,1,1],"children":[{"type":"path","name":"matte","d":"M32 0H64V32H32Z",
                "fill":{"image":"film"},"mask-type":"alpha"}]},
            {"type":"path","d":"M32 0H64V32H32Z","fill":"red","mask":"matte"}],
        "animation":[{"tracks":[{"path":["nodes","reader","visible"],"interpolation":"STEP",
            "keys":[[0,false],[1,true],[2,false]]}]}]});
    let mut session = Session::start();
    let opened = session.open(1, &doc, &root);
    assert_eq!(opened["ok"], true, "{opened}");
    let path = root.join("look.png");
    for at in [0, 1, 2, 1, 0] {
        let reply = session.send(json!({"op":"render","at":at,"out":path}));
        assert_eq!(reply["ok"], true, "{reply}");
        let pixels = Command::new("ffmpeg").args(["-v","error","-i"]).arg(&path)
            .args(["-pix_fmt","rgba","-f","rawvideo","-"]).output().unwrap();
        assert!(pixels.status.success());
        assert_eq!(pixels.stdout.len(), 64 * 32 * 4);
        for x in [16, 48] {
            assert_eq!(pixels.stdout[(16 * 64 + x) * 4 + 3], if at == 1 { 255 } else { 0 }, "x={x} at {at}");
        }
    }
    session.send(json!({"op":"close"}));
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn canvas_edit_restores_a_movie_matte_hidden_at_the_last_look() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-session-matte-seek-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let movie = Command::new("ffmpeg").args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
        "testsrc2=s=64x64:r=4:d=6", "-c:v", "libx264", "-threads", "1"]).arg(root.join("clip.mp4")).output().unwrap();
    assert!(movie.status.success(), "{}", String::from_utf8_lossy(&movie.stderr));

    std::fs::copy(root.join("clip.mp4"), root.join("late.mp4")).unwrap();
    // Switching image paints hides one movie without changing the matte's retained row form.
    let mut doc = json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[64,64],"fps":4,"duration":6},
        "images":{"matte":{"file":"clip.mp4"},"late":{"file":"late.mp4"}},
        "nodes":[{"type":"path","name":"cut","d":"M0 0H64V64H0Z","fill":{"image":"matte","fit":"fill"},"mask-type":"luminance"},
            {"type":"path","name":"body","d":"M0 0H64V64H0Z","fill":"red","stroke":"white","stroke-width":1,"mask":"cut"}],
        "animation":[{"tracks":[{"path":["nodes","cut","fill"],"interpolation":"STEP",
            "keys":[[0,{"image":"matte","fit":"fill"}],[1,{"image":"late","fit":"fill"}]]}]}]});
    let out = root.join("look.png");
    let look = |session: &mut Session, at: u32| {
        let reply = session.send(json!({"op":"render","at":at,"out":out,"profile":"std/draft","diagnostics":true,
            "set":{"samples":1,"denoise":false}}));
        assert_eq!(reply["ok"], true, "{reply}");
        std::fs::read(&out).unwrap()
    };
    let log = root.join("profile.log");
    let mut session = Session::profiled(&log);
    assert_eq!(session.open(1, &doc, &root)["reuse"], "reinstalled");
    assert!(look(&mut session, 5) == cold_with(&root, &doc, "before", &["--at","5"]));
    doc["nodes"][1]["fill"] = "blue".into();
    let opened = session.open(2, &doc, &root);
    assert_eq!(opened["reuse"], "updated", "{opened}");
    let late = cold_with(&root, &doc, "late", &["--at","5"]);
    let zero = cold_with(&root, &doc, "zero", &["--at","0"]);
    assert!(late != zero);
    assert!(look(&mut session, 5) == late);
    assert!(look(&mut session, 0) == zero);

    // Refuse the same stroke once with its zero-time matte held, then with only the
    // late matte held. Looking again at the held instant needs no movie sample.
    doc["nodes"][1]["stroke-dasharray"] = json!([1e-9, 1e-9]);
    let mut refusal_calls = Vec::new();
    for (at, held) in [(0, &zero), (5, &late)] {
        assert!(look(&mut session, at) == *held);
        let before = input_decode_calls(&log);
        let refused = session.open(3, &doc, &root);
        assert!(refused["error"].as_str().is_some_and(|s| s.starts_with("update scene") && s.contains("stroke-dasharray") && s.contains("budget")), "{refused}");
        assert!(look(&mut session, at) == *held, "refusal lost the held frame");
        let timings: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("look.png.timings.json")).unwrap()).unwrap();
        assert_eq!(timings["breakdown"]["input_decode_ms"].as_f64(), Some(0.), "rollback look decoded a movie");
        refusal_calls.push(input_decode_calls(&log) - before);
    }
    assert_eq!(refusal_calls[1], refusal_calls[0] + 1, "missing zero-time matte must be published before the stroke refusal");
    assert!(look(&mut session, 0) == zero, "refusal left the matte bound to the failed edit");
    session.send(json!({"op":"close"}));
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

/// Reopens retain compatible canvas rows and refresh changed external image bytes.
#[test]
fn a_canvas_exports_its_color_channel_when_all_channels_are_selected() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let dir = tempfile::tempdir().unwrap();
    let doc = serde_json::json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[16,16]},
        "nodes":[{"name":"mark","type":"path","d":"M2 2H12V12H2Z","fill":"red"}]});
    let expected = cold(dir.path(), &doc, "default");
    assert_eq!(cold_with(dir.path(), &doc, "all", &["--channels", "all"]), expected);
}

#[test]
fn canvas_sessions_reuse_the_document_and_match_one_shot_pictures() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("SKIP GPU session test: set VORK_GPU_TESTS=1 on a supported GPU");
        return;
    }
    let root = std::env::temp_dir().join(format!("vork-session-canvas-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    const GREEN: &[u8] = &[137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 16, 0, 0, 0, 16, 8, 2, 0, 0, 0, 144, 145, 104, 54, 0, 0, 0, 21, 73, 68, 65, 84, 120, 156, 99, 96, 248, 207, 64, 26, 26, 213, 48, 170, 97, 248, 106, 0, 0, 145, 234, 255, 1, 36, 164, 229, 140, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130];
    const MAGENTA: &[u8] = &[137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 16, 0, 0, 0, 16, 8, 2, 0, 0, 0, 144, 145, 104, 54, 0, 0, 0, 22, 73, 68, 65, 84, 120, 156, 99, 248, 207, 240, 159, 36, 196, 48, 170, 97, 84, 195, 240, 213, 0, 0, 32, 211, 254, 16, 23, 153, 202, 184, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130];
    std::fs::write(root.join("plate.png"), GREEN).unwrap();
    let document = |fill: &str| serde_json::json!({"version": 2, "composition": {"space": "2d"},
        "render": {"resolution": [96, 64]},
        "images": {"plate": {"file": "plate.png"}},
        "nodes": [
            {"name": "picture", "type": "path", "d": "M8 8H56V56H8Z", "fill": {"image": "plate", "fit": "fill"}},
            {"name": "box", "type": "path", "d": "M48 16H88V48H48Z", "fill": fill, "stroke": "white", "stroke-width": 2}]});
    let mut session = Session::start();
    let red = document("red");
    let expected = cold(&root, &red, "canvas-red");
    assert_eq!(session.open(1, &red, &root)["ok"], true);
    // The first render builds the document; the second draws from the kept one.
    let first = session.render(2, &root.join("red-1.png"));
    assert_eq!(first["install_reused"], false, "{first}");
    assert_eq!(std::fs::read(root.join("red-1.png")).unwrap(), expected);
    let second = session.render(3, &root.join("red-2.png"));
    assert_eq!((&second["device_reused"], &second["install_reused"], &second["reuse"]),
        (&serde_json::json!(true), &serde_json::json!(true), &serde_json::json!("reused")), "{second}");
    assert_eq!(std::fs::read(root.join("red-2.png")).unwrap(), expected);
    // The identical document again is kept as it is.
    let reopened = session.open(4, &red, &root);
    assert_eq!(reopened["reuse"], "reused", "{reopened}");
    // A paint edit patches the installed rows during open.
    let blue = document("blue");
    let expected = cold(&root, &blue, "canvas-blue");
    let opened = session.open(5, &blue, &root);
    assert_eq!((&opened["ok"], &opened["reuse"]), (&serde_json::json!(true), &serde_json::json!("updated")), "{opened}");
    let reply = session.render(6, &root.join("blue.png"));
    assert_eq!(reply["device_reused"], true, "{reply}");
    assert_eq!(std::fs::read(root.join("blue.png")).unwrap(), expected);
    // A changed image file is read again, not served from the process's image store.
    std::fs::write(root.join("plate.png"), MAGENTA).unwrap();
    let expected = cold(&root, &blue, "canvas-magenta");
    let reply = session.render(7, &root.join("magenta.png"));
    assert_eq!(reply["install_reused"], false, "{reply}");
    assert_eq!(std::fs::read(root.join("magenta.png")).unwrap(), expected);
    let reply = session.render(8, &root.join("magenta-2.png"));
    assert_eq!(reply["install_reused"], true, "{reply}");
    assert_eq!(std::fs::read(root.join("magenta-2.png")).unwrap(), expected);
    // A candidate that fails to open leaves the revision and the installation as they were.
    let revision = reply["revision"].clone();
    let mut broken = blue.clone();
    broken["nodes"].as_array_mut().unwrap().push(serde_json::json!(
        {"name": "label", "type": "text", "content": "x", "font": "missing.ttf", "font-size": 12}));
    let failed = session.open(9, &broken, &root);
    assert_eq!(failed["ok"], false, "{failed}");
    let reply = session.render(10, &root.join("after-failed-open.png"));
    assert_eq!((&reply["revision"], &reply["install_reused"], &reply["reuse"]),
        (&revision, &serde_json::json!(true), &serde_json::json!("reused")), "{reply}");
    assert_eq!(std::fs::read(root.join("after-failed-open.png")).unwrap(), expected);
    // Images no paint names are not read: a missing file or a movie among them does not stop reuse.
    let mut unused = blue.clone();
    unused["images"]["absent"] = serde_json::json!({"file": "absent.png"});
    unused["images"]["movie"] = serde_json::json!({"file": "unused.mp4"});
    assert_eq!(session.open(11, &unused, &root)["ok"], true);
    let reply = session.render(12, &root.join("unused-1.png"));
    assert_eq!(std::fs::read(root.join("unused-1.png")).unwrap(), expected);
    let installs = reply["installs"].clone();
    let reply = session.render(13, &root.join("unused-2.png"));
    assert_eq!((&reply["install_reused"], &reply["reuse"], &reply["installs"]),
        (&serde_json::json!(true), &serde_json::json!("reused"), &installs), "{reply}");
    assert_eq!(std::fs::read(root.join("unused-2.png")).unwrap(), expected);
    // A 3D scene showing a canvas picture of the same file, after the file changed: the picture reads the file
    // again, not the pixels the canvas before it left in the process's image store.
    std::fs::write(root.join("plate.png"), GREEN).unwrap();
    let world = serde_json::json!({"version": 2, "render": {"resolution": [128, 64], "motion_blur": {"shutter": 0}},
        "buffers": {
            "p": {"type": "vec3", "data": [[-2,-1,0],[2,-1,0],[2,1,0],[-2,1,0]]},
            "n": {"type": "vec3", "data": [[0,0,1],[0,0,1],[0,0,1],[0,0,1]]},
            "uv": {"type": "vec2", "data": [[0,1],[1,1],[1,0],[0,0]]},
            "idx": {"type": "u32", "data": [0,1,2,0,2,3]}},
        "geometry": {"screen": {"attributes": {"POSITION": "p", "NORMAL": "n", "TEXCOORD_0": "uv"}, "indices": "idx"}},
        "images": {"plate": {"file": "plate.png"}, "picture": {"render": {"root": "ui", "resolution": [128, 64]}}},
        "materials": {"screen": {"inputs": {"base_color": [0,0,0], "emission_color": {"image": "picture"}, "emission_luminance": 1}}},
        "nodes": [
            {"name": "camera", "type": "camera", "translation": [0,0,5], "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 4}}},
            {"name": "screen", "type": "mesh", "geometry": "screen", "materials": ["screen"]},
            {"name": "ui", "composition": {"space": "2d", "viewBox": [0,0,128,64]}, "children": [
                {"name": "bar", "type": "path", "d": "M10 10H118V54H10Z", "fill": {"image": "plate", "fit": "fill"}}]}]});
    let expected = cold(&root, &world, "world-green");
    assert_eq!(session.open(20, &world, &root)["ok"], true);
    session.render(21, &root.join("world-green-session.png"));
    assert_eq!(std::fs::read(root.join("world-green-session.png")).unwrap(), expected);
    std::fs::write(root.join("plate.png"), MAGENTA).unwrap();
    let expected = cold(&root, &world, "world-magenta");
    session.render(22, &root.join("world-magenta-session.png"));
    assert_eq!(std::fs::read(root.join("world-magenta-session.png")).unwrap(), expected);
    assert_eq!(session.send(serde_json::json!({"id": 14, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

/// Every look uses the same delivery options in a new process and the live worker.
fn render_looks(session: &mut Session, root: &Path, doc: &serde_json::Value,
    profile: &str, settings: serde_json::Value, at: f32, fresh: &Path, kept: &Path) -> serde_json::Value {
    render_fresh_look(root, doc, profile, &settings, at, fresh);
    render_kept_look(session, profile, settings, at, kept)
}

fn render_fresh_look(root: &Path, doc: &serde_json::Value, profile: &str,
    settings: &serde_json::Value, at: f32, fresh: &Path) {
    let path = root.join("fresh.json");
    std::fs::write(&path, serde_json::to_vec(doc).unwrap()).unwrap();
    let mut command = Command::new(binary());
    command.arg("render").arg(path).args(["--profile", profile, "--at", &at.to_string()]);
    for (key, value) in settings.as_object().unwrap() {
        let text = value.as_str().map(str::to_owned).unwrap_or_else(|| value.to_string());
        command.args(["--set", &format!("{key}={text}")]);
    }
    let output = command.arg("--out").arg(fresh).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

fn render_kept_look(session: &mut Session, profile: &str, settings: serde_json::Value,
    at: f32, kept: &Path) -> serde_json::Value {
    let result = session.send(serde_json::json!({"id":1,"op":"render","out":kept,"at":at,"profile":profile,"set":settings}));
    assert_eq!(result["ok"], true, "{result}");
    result
}

fn compare_look(session: &mut Session, root: &Path, doc: &serde_json::Value,
    profile: &str, settings: serde_json::Value, at: f32) -> (Vec<u8>, serde_json::Value) {
    let fresh = root.join("fresh.png");
    let kept = root.join("kept.png");
    let result = render_looks(session, root, doc, profile, settings, at, &fresh, &kept);
    let picture = std::fs::read(fresh).unwrap();
    assert_eq!(std::fs::read(kept).unwrap(), picture);
    (picture, result)
}

#[test]
fn retained_mesh_can_gain_a_vertex_and_triangle() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut session = Session::start();
    let mut doc = json!({"version":2,"render":{"resolution":[64,64]},
        "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[1,1,0]]},
                   "i":{"type":"u32","data":[0,1,2]}},
        "geometry":{"panel":{"attributes":{"POSITION":"p"},"indices":"i"}},
        "materials":{"lamp":{"inputs":{"emission_color":[1,1,1],"emission_luminance":1}}},
        "nodes":[{"name":"camera","type":"camera","translation":[0,0,5]},
                 {"name":"panel","type":"mesh","geometry":"panel","materials":["lamp"]}]});
    let settings = json!({"samples":1,"denoise":false});
    let opened = session.open(1, &doc, root);
    assert_eq!(opened["ok"], true, "{opened}");
    let (triangle, first) = compare_look(&mut session, root, &doc, "std/path", settings.clone(), 0.);
    let mut invalid = doc.clone();
    invalid["buffers"]["i"]["data"] = json!([0,1,9]);
    let rejected = session.open(2, &invalid, root);
    assert_eq!(rejected["ok"], false, "{rejected}");
    let (after_failure, _) = compare_look(&mut session, root, &doc, "std/path", settings.clone(), 0.);
    assert_eq!(triangle, after_failure);
    doc["buffers"]["p"]["data"].as_array_mut().unwrap().push(json!([-1.25,1,0]));
    doc["buffers"]["i"]["data"] = json!([0,1,2,0,2,3]);
    let opened = session.open(2, &doc, root);
    assert_eq!(opened["ok"], true, "{opened}");
    let (quad, edited) = compare_look(&mut session, root, &doc, "std/path", settings, 0.);
    assert!(quad != triangle, "the added triangle should cover visible pixels");
    assert_eq!(opened["_internal"]["install_count"], 0, "{opened}");
    assert_eq!(edited["installs"], first["installs"], "{edited}");
    assert_eq!(session.send(json!({"id":3,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn in_place_light_edit_refreshes_delivery_warnings() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let temp = std::env::temp_dir().join(format!("vork-session-warning-{}", std::process::id()));
    std::fs::create_dir_all(&temp).unwrap();
    let root = temp.as_path();
    let start = |name| {
        let mut command = Command::new(binary());
        command.stderr(std::fs::File::create(root.join(name)).unwrap());
        Session::command(command)
    };
    let warnings = |text: &str| text.lines()
        .filter(|line| ["WARNING: ", "  requested: ", "  dropped: "].iter().any(|prefix| line.starts_with(*prefix)))
        .map(str::to_owned).collect::<Vec<_>>();
    let mut doc = scene(80., 0.5);
    doc["nodes"][2]["visible_shadow"] = false.into();
    doc["nodes"][1]["materials"][0]["inputs"]["base_diffuse_roughness"] = 0.4.into();

    let mut kept = start("kept.log");
    assert_eq!(kept.open(1, &doc, root)["ok"], true);
    let before = kept.render(2, &root.join("before.png"));
    let before_log = std::fs::read_to_string(root.join("kept.log")).unwrap();
    let before_warnings = &before["result"]["warnings"];
    assert_eq!(before_warnings[0]["code"], "light_visibility");
    assert_eq!(before_warnings[0]["requested"]["node"]["energy"], 80.0);
    assert_eq!(before_warnings[1]["code"], "openpbr_approximation");

    doc["nodes"][2]["energy"] = 200.into();
    let opened = kept.open(3, &doc, root);
    assert_eq!(opened["reuse"], "updated", "{opened}");
    let updated = kept.render(4, &root.join("kept.png"));
    assert_eq!(updated["reuse"], "reused", "{updated}");
    assert_eq!(updated["installs"], before["installs"]);
    assert_eq!(kept.send(serde_json::json!({"id": 5, "op": "close"}))["ok"], true);
    assert!(kept.child.wait().unwrap().success());

    let mut fresh = start("fresh.log");
    assert_eq!(fresh.open(1, &doc, root)["ok"], true);
    let reference = fresh.render(2, &root.join("fresh.png"));
    assert_eq!(fresh.send(serde_json::json!({"id": 3, "op": "close"}))["ok"], true);
    assert!(fresh.child.wait().unwrap().success());

    let emitted = &updated["result"]["warnings"];
    assert_eq!(emitted, &reference["result"]["warnings"]);
    assert_eq!(emitted[0]["requested"]["node"]["energy"], 200.0);
    assert_eq!(emitted[1], before_warnings[1]);
    let render_metadata = |name: &str| {
        use vork_render::sha256::Sha256;

        let path = root.join(format!("{name}.meta.json"));
        let mut meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let receipt = meta.as_object_mut().unwrap();
        assert_eq!(receipt.remove("output"), Some(serde_json::json!([name])));
        let timings = format!("{name}.timings.json");
        let Some(serde_json::Value::Array(mut files)) = receipt.remove("files") else {
            panic!("missing file inventory for {name}");
        };
        files.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
        let expected = [name, timings.as_str()].map(|file| {
            let data = std::fs::read(root.join(file)).unwrap();
            serde_json::json!({"name": file, "sha256": format!("{:x}", Sha256::digest(data))})
        });
        assert_eq!(files, expected, "receipt for {name}");
        meta
    };
    assert_eq!(&render_metadata("before.png")["warnings"], before_warnings);
    let kept_meta = render_metadata("kept.png");
    let fresh_meta = render_metadata("fresh.png");
    assert_eq!(kept_meta, fresh_meta);
    assert_eq!(&kept_meta["warnings"], emitted);
    let kept_log = std::fs::read_to_string(root.join("kept.log")).unwrap();
    let fresh_log = std::fs::read_to_string(root.join("fresh.log")).unwrap();
    assert_eq!(warnings(&kept_log[before_log.len()..]), warnings(&fresh_log));
    assert_eq!(std::fs::read(root.join("kept.png")).unwrap(), std::fs::read(root.join("fresh.png")).unwrap());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn moving_inside_a_dielectric_refreshes_camera_containment() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-session-facts-{}",std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut session = Session::start();
    let mut doc = scene(140., 1.);
    doc["nodes"][0]["materials"][0]["inputs"] = serde_json::json!({"transmission_weight":1,"specular_roughness":0,
        "transmission_color":[0.1,0.7,0.3],"transmission_depth":0.3});
    let look = |session: &mut Session, doc: &serde_json::Value| {
        let result = render_looks(session, &root, doc, "std/path",
            serde_json::json!({"samples":2,"denoise":false}), 0.,
            &root.join("fresh-%06d.exr"), &root.join("kept-%06d.exr"));
        let kept = read_session_exr(&root, "kept", 64 * 48);
        let fresh = read_session_exr(&root, "fresh", 64 * 48);
        assert!(kept.iter().chain(&fresh).all(|value| value.is_finite()));
        let max_abs = kept.iter().zip(&fresh).map(|(a, b)| (a - b).abs()).fold(0., f32::max);
        assert!(max_abs <= 1e-3, "kept vs fresh maximum linear RGB error: {max_abs}");
        (kept, result)
    };
    assert_eq!(session.open(1,&doc,&root)["ok"],true);
    let (outside, before) = look(&mut session, &doc);
    let outside_pose = doc["nodes"][3]["translation"].clone();
    doc["nodes"][3]["translation"] = serde_json::json!([0,0.5,0]);
    let opened = session.open(2,&doc,&root);
    let (inside, after) = look(&mut session, &doc);
    let rmse = (inside.iter().zip(&outside).map(|(a, b)| (a - b).powi(2)).sum::<f32>()
        / inside.len() as f32).sqrt();
    assert!(rmse > 1e-2, "outside vs inside linear RGB RMSE: {rmse}");
    assert_eq!(opened["reuse"], "updated", "{opened}");
    assert_eq!(after["installs"], before["installs"]);

    for pose in [outside_pose, serde_json::json!([0,0.5,0])] {
        doc["nodes"][3]["translation"] = pose;
        let opened = session.open(3,&doc,&root);
        assert_eq!(opened["reuse"], "updated", "{opened}");
    }
    session.send(serde_json::json!({"id":3,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn scalar_edit_preserves_folded_material_tint() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-session-folded-{}",std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut session = Session::start();
    let settings = serde_json::json!({"samples":1,"denoise":false});
    let mut doc = scene(140.,0.8);
    doc["programs"] = serde_json::json!({"paint":{"source":"import vork; struct Inputs {float3 tint; float gain;}; Closure surface(ShadingContext c, Inputs i){Closure result={}; result.base_color=i.tint*i.gain; result.geometry_opacity=1; return result;}"}});
    doc["materials"] = serde_json::json!({"paint":{"program":"paint","inputs":{"tint":[1,0,0],"gain":1}}});
    doc["nodes"][0]["materials"] = serde_json::json!(["paint"]);
    doc["animation"] = serde_json::json!([{"tracks":[{"path":["materials","paint","inputs","tint"],"keys":[[0,[0,1,0]]]}]}]);
    assert_eq!(session.open(3,&doc,&root)["ok"],true);
    let (before,_) = compare_look(&mut session,&root,&doc,"std/final",settings.clone(),0.);
    doc["materials"]["paint"]["inputs"]["gain"] = 0.3.into();
    assert_eq!(session.open(4,&doc,&root)["ok"],true);
    let (after,_) = compare_look(&mut session,&root,&doc,"std/final",settings,0.);
    assert_ne!(before,after);
    session.send(serde_json::json!({"id":5,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn mixed_canvas_retains_target_across_delivery_requests() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let children = scene(80., 0.5)["nodes"].clone();
    let doc = serde_json::json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[64,48]},"nodes":[
            {"name":"world","composition":{"space":"3d"},"children":children},
            {"name":"caption","type":"path","d":"M8 8H32V16H8Z","fill":"red"}
        ]});
    let mut session = Session::start();
    assert_eq!(session.open(1, &doc, root.path())["ok"], true);
    for (index, (resolution, samples, denoise)) in [
        ([64,48],1,false), ([32,24],1,false), ([32,24],3,false), ([32,24],3,true), ([64,48],3,true),
    ].into_iter().enumerate() {
        let settings = serde_json::json!({"resolution":resolution,"samples":samples,"denoise":denoise});
        let (_, reply) = compare_look(&mut session, root.path(), &doc, "std/path", settings, 0.);
        assert_eq!(reply["installs"], 1, "{reply}");
        assert_eq!(reply["install_reused"], index != 0, "{reply}");
    }
    // Prepare a valid light edit followed by an unbuildable second child.
    // The old revision must still draw under the last requested delivery.
    let mut edited = doc.clone();
    edited["nodes"][0]["children"][2]["energy"] = 250.into();
    let mut refused = edited.clone();
    refused["nodes"].as_array_mut().unwrap().push(serde_json::json!({
        "name":"broken", "composition":{"space":"3d"}, "children":[
            {"type":"camera"}, {"type":"mesh","geometry":{"std":"box"},
             "materials":[{"program":{"source":"invalid shader"}}]}]
    }));
    let settings = serde_json::json!({"resolution":[64,48],"samples":3,"denoise":true});
    assert_eq!(session.open(3, &refused, root.path())["ok"], false);
    let (before, prior) = compare_look(&mut session, root.path(), &doc, "std/path", settings.clone(), 0.);
    assert_eq!(prior["revision"], 1);
    let accepted = session.open(4, &edited, root.path());
    assert_eq!(accepted["reuse"], "updated", "{accepted}");
    let (after, reply) = compare_look(&mut session, root.path(), &edited, "std/path", settings, 0.);
    assert_ne!(before, after);
    assert_eq!(reply["revision"], 2);
    assert_eq!(reply["installs"], 1);
    session.send(serde_json::json!({"id":2,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn path_session_reinstalls_for_pinned_clip_and_reuses_it_for_still() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut doc: serde_json::Value = serde_json::from_str(include_str!(
        "../../vork-render/src/fixtures/path-callables.json"
    )).unwrap();
    doc["render"]["resolution"] = serde_json::json!([32,24]);
    doc["render"]["duration"] = 1.into();
    // Keep the authored surface and medium. Drop unrelated camera and environment callables.
    for i in [0, 2] {
        doc["nodes"][i].as_object_mut().unwrap().remove("material");
    }
    let mut session = Session::start();
    assert_eq!(session.open(1, &doc, root.path())["ok"], true);
    let timings = |relative_path: &str| -> serde_json::Value {
        let path = root.path().join(relative_path);
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    };
    let still = |id, name| serde_json::json!({"id":id,"op":"render","out":root.path().join(name),
        "at":0,"profile":"std/path","set":{"samples":1,"denoise":false}});
    let first = session.send(still(2, "still"));
    assert_eq!(first["ok"], true, "{first}");
    assert_eq!(first["install_reused"], false, "{first}");
    let still_timings = timings("still/timings.json");
    assert!(still_timings["deferred_variants"].as_u64().is_some_and(|count| count > 0), "{still_timings}");
    let clip = session.send(serde_json::json!({"id":3,"op":"render","out":root.path().join("clip"),
        "frame_start":0,"frame_end":1,"profile":"std/path","set":{"samples":1,"denoise":false}}));
    assert_eq!(clip["ok"], true, "{clip}");
    assert_eq!(clip["device_reused"], true, "{clip}");
    // A kept clip pins its executable choice at the request boundary and can
    // draw from the same installation as the still.
    assert_eq!(clip["install_reused"], true, "{clip}");
    let clip_timings = timings("clip/000000-000001.timings.json");
    let samples = clip_timings["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 2);
    assert_eq!(samples[0]["variants_pending"].as_bool().unwrap(),
        samples[1]["variants_pending"].as_bool().unwrap());
    let last = session.send(still(4, "still-again"));
    assert_eq!(last["ok"], true, "{last}");
    assert_eq!(last["install_reused"], true, "{last}");
    assert_eq!(last["installs"], 1, "{last}");
    let frame = |name: &str| std::fs::read(root.path().join(name).join("000000.png")).unwrap();
    assert_eq!(frame("still"), frame("clip"));
    assert_eq!(frame("clip"), frame("still-again"));
    session.send(serde_json::json!({"id":5,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn changing_explicit_denoise_retains_the_install() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-session-delivery-{}",std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut doc = scene(1.,0.6);
    doc["nodes"][0]["materials"][0]["inputs"]["emission_luminance"] = 20.into();
    doc["nodes"][0]["materials"][0]["inputs"]["emission_color"] = serde_json::json!([1,0.3,0.1]);
    let mut hair = scene(140.,0.6);
    hair["nodes"].as_array_mut().unwrap().push(serde_json::json!({"type":"mesh","name":"strands",
        "geometry":{"topology":"curves","attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[0,1,0],[0.05,1.5,0],[0.1,2,0]]}},
            "widths":{"type":"f32","data":[0.15,0.15,0.1,0.05]},"curve_vertex_counts":{"type":"u32","data":[4]}},
        "materials":[{"program":"std/hair"}]}));
    let mut invalid = hair.clone();
    // The scene and shader are valid. Candidate installation discovers that
    // this mesh needs a stage the document omitted.
    invalid["geometry_stages"] = serde_json::json!(["deform", "compute"]);
    invalid["nodes"][0]["materials"] = serde_json::json!([{"program": {
        "source": "import vork; struct Inputs {}; float3 displace(DisplacementContext c, Inputs i) { return float3(0, 0, .1 * c.POSITION.x); } Closure surface(ShadingContext c, Inputs i) { return unlit(float3(1, 0, 0)); }"
    }}]);
    let delivery_root = root.join("delivery");
    let hair_path_root = root.join("hair-path");
    std::fs::create_dir_all(&delivery_root).unwrap();
    std::fs::create_dir_all(&hair_path_root).unwrap();

    // The two sessions are independent; overlapping them lets the cold
    // std/hair Path stage compile run alongside the delivery, rollback, and
    // Previs checks without changing any scene or assertion.
    std::thread::scope(|scope| {
        let hair_path = scope.spawn(|| {
            let mut session = Session::start();
            assert_eq!(session.open(2, &hair, &hair_path_root)["ok"], true);
            let (denoised, _) = compare_look(
                &mut session, &hair_path_root, &hair, "std/path", serde_json::json!({"samples":2}), 0.,
            );
            let (raw, _) = compare_look(
                &mut session, &hair_path_root, &hair, "std/path", serde_json::json!({"samples":2,"denoise":false}), 0.,
            );
            assert_ne!(denoised, raw);
            session.send(serde_json::json!({"id":3,"op":"close"}));
            assert!(session.child.wait().unwrap().success());
        });

        let mut session = Session::start();
        assert_eq!(session.open(1, &doc, &delivery_root)["ok"], true);
        let (_, first) = compare_look(
            &mut session, &delivery_root, &doc, "std/path", serde_json::json!({"samples":2,"denoise":true}), 0.,
        );
        let (_, result) = compare_look(
            &mut session, &delivery_root, &doc, "std/path", serde_json::json!({"samples":2,"denoise":false}), 0.,
        );
        assert_eq!(first["report"]["render_settings"]["denoise"], true, "{first}");
        assert_eq!(result["report"]["render_settings"]["denoise"], false, "{result}");
        assert_eq!(result["install_reused"], true, "{result}");
        compare_look(&mut session, &delivery_root, &doc, "std/previs", serde_json::json!({}), 0.);
        let (before, previs) = compare_look(
            &mut session, &delivery_root, &doc, "std/previs", serde_json::json!({"denoise":false}), 0.,
        );
        assert_eq!(previs["install_reused"], true, "{previs}");
        let rejected = session.open(2, &invalid, &delivery_root);
        assert_eq!(rejected["ok"], false, "{rejected}");
        assert!(rejected["error"].as_str().unwrap().contains("geometry_stages omits displace"), "{rejected}");
        let kept_prior = delivery_root.join("prior-kept.png");
        let prior = session.send(serde_json::json!({
            "id": 1, "op": "render", "out": &kept_prior, "at": 0., "profile": "std/previs",
            "set": {"denoise": false}
        }));
        assert_eq!(prior["ok"], true, "{prior}");
        assert_eq!(std::fs::read(&kept_prior).unwrap(), before);
        assert_eq!(prior["revision"], 1, "{prior}");
        assert_eq!(prior["install_reused"], true, "{prior}");

        let opened = session.open(3, &hair, &delivery_root);
        assert_eq!(opened["ok"], true, "{opened}");
        let fresh = delivery_root.join("hair-fresh.png");
        let kept = delivery_root.join("hair-kept.png");
        let result = render_looks(
            &mut session, &delivery_root, &hair, "std/previs", serde_json::json!({"denoise":false}), 0.,
            &fresh, &kept,
        );
        let picture = std::fs::read(kept).unwrap();
        assert!(!picture.is_empty());
        assert_eq!(picture, std::fs::read(fresh).unwrap());
        let warnings = result["result"]["warnings"].as_array().unwrap();
        assert!(warnings.iter().any(|warning| {
            warning["code"] == "raster_approximation"
                && warning["requested"]["feature"] == "physical hair"
                && warning["requested"]["node"] == "strands"
                && warning["dropped"].as_str().is_some_and(|s| s.contains("drawn as lit curves"))
        }), "{result}");
        session.send(serde_json::json!({"id":4,"op":"close"}));
        assert!(session.child.wait().unwrap().success());

        hair_path.join().unwrap();
    });
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn seeking_across_a_camera_cut_reinstalls_probe_placement() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-session-cut-{}",std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut session = Session::start();
    let mut doc = scene(140.,0.6);
    let mut other = doc["nodes"][3].clone();
    other["name"] = "second".into();
    other["translation"] = serde_json::json!([2,1,4]);
    doc["nodes"].as_array_mut().unwrap().push(other);
    doc["animation"] = serde_json::json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"cam"],[0.5,"second"]]}]}]);
    assert_eq!(session.open(2,&doc,&root)["ok"],true);
    let settings = serde_json::json!({"denoise":false,"samples":1});
    let (first,_) = compare_look(&mut session,&root,&doc,"std/draft",settings.clone(),0.);
    let (second,result) = compare_look(&mut session,&root,&doc,"std/draft",settings,0.75);
    assert_ne!(first,second);
    assert_eq!(result["install_reused"],false,"{result}");
    session.send(serde_json::json!({"id":3,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn rejected_open_replays_keyed_fonts() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-session-keyed-font-{}",std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let regular = include_bytes!("../../vork-std/tests/fonts/LiberationSans-Regular.ttf");
    let bold = include_bytes!("../../vork-std/tests/fonts/LiberationSans-Bold.ttf");
    std::fs::write(root.join("regular.ttf"),regular).unwrap();
    for rich_content in [false,true] {
        std::fs::write(root.join("keyed.ttf"),bold).unwrap();
        let mut doc = serde_json::json!({"version":2,"composition":{"space":"2d","viewBox":[0,0,128,64]},
            "render":{"resolution":[128,64]},"nodes":[{"name":"inputs","type":"text","font":"regular.ttf",
                "content":"WWii","font-size":32,"fill":"#ffffff","translation":[4,8,0],
                "animation":[{"tracks":[{"path":["font"],"keys":[[0,"keyed.ttf"]]}]}]}]});
        if rich_content {
            doc["nodes"][0].as_object_mut().unwrap().remove("animation");
            doc["animation"] = serde_json::json!([{"tracks":[{"path":["nodes","inputs","content"],"interpolation":"STEP",
                "keys":[[0,[{"content":"WWii","font":["keyed.ttf"]}]]]}]}]);
        }
        let small = cold_with(&root,&doc,"published-small",&["--set","resolution=64x32"]);
        let mut session = Session::start();
        let opened = session.open(1,&doc,&root);
        assert_eq!(opened["ok"],true,"{opened}");
        let questions = serde_json::json!([{"text":"inputs","read":"size"}]);
        let published = session.send(serde_json::json!({"id":10,"op":"ask","questions":questions}));
        assert_eq!(published["ok"], true, "{published}");
        session.render(2,&root.join("large.png"));
        std::fs::write(root.join("keyed.ttf"),regular).unwrap();
        assert_ne!(small,cold_with(&root,&doc,"replacement-small",&["--set","resolution=64x32"]));
        assert_eq!(session.open(3,&serde_json::json!({"version":0}),&root)["ok"],false);
        let result = session.send(serde_json::json!({"id":4,"op":"render","out":root.join("small.png"),
            "profile":"std/draft","set":{"samples":1,"denoise":false,"resolution":"64x32"}}));
        assert_eq!(result["ok"],true,"{result}");
        assert_eq!(small,std::fs::read(root.join("small.png")).unwrap());
        let held = session.send(serde_json::json!({"id":11,"op":"ask","questions":questions}));
        assert_eq!(held["ok"], true, "{held}");
        assert_eq!(held["revision"], published["revision"]);
        assert_eq!(held["answers"], published["answers"]);

        let reopened = session.open(12, &doc, &root);
        assert_eq!(reopened["ok"], true, "{reopened}");
        let replacement = session.send(serde_json::json!({"id":13,"op":"ask","questions":questions}));
        assert_eq!(replacement["ok"], true, "{replacement}");
        assert_eq!(replacement["revision"], reopened["revision"]);
        assert_ne!(replacement["answers"], published["answers"]);
        session.send(serde_json::json!({"id":5,"op":"close"}));
        assert!(session.child.wait().unwrap().success());
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn asset_info_path_spellings_share_the_opened_revision() {
    use serde_json::json;

    let root = tempfile::tempdir().unwrap();
    let file = root.path().join("hero.gltf");
    let source = |name| {
        json!({"asset":{"version":"2.0"},
        "scenes":[{"nodes":[0]}],"nodes":[{"name":name,"mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "buffers":[{"uri":"points.bin","byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
            "min":[0,0,0],"max":[2,1,0]}]})
    };
    let write_points = |width| {
        let bytes = [0f32, 0., 0., width, 0., 0., 0., 1., 0.]
            .map(f32::to_le_bytes)
            .concat();
        let swap = root.path().join("points.swap");
        std::fs::write(&swap, bytes).unwrap();
        std::fs::rename(swap, root.path().join("points.bin")).unwrap();
    };
    std::fs::write(&file, source("original").to_string()).unwrap();
    write_points(1.);
    let doc = json!({"version":2,"nodes":[{"type":"asset","name":"hero","file":"hero.gltf"}]});
    let mut command = Command::new(binary());
    command
        .env("VORK_GPU", "no-such-device")
        .env("VK_ICD_FILENAMES", root.path().join("no-vulkan.json"));
    let mut session = Session::command(command);
    let opened = session.open(1, &doc, root.path());
    assert_eq!(opened["ok"], true, "{opened}");

    let replacement = root.path().join("replacement.gltf");
    std::fs::write(&replacement, source("replacement").to_string()).unwrap();
    std::fs::rename(&replacement, &file).unwrap();
    write_points(2.);
    let unbound = root.path().join("unbound.gltf");
    std::fs::write(&unbound, source("live").to_string()).unwrap();
    let questions = json!([{"asset":"hero.gltf","read":"info"},
        {"asset":"./hero.gltf","read":"info"},{"asset":file,"read":"info"},
        {"asset":"unbound.gltf","read":"info"}]);
    let ask = |session: &mut Session, id, revision, name, width| {
        let reply = session.send(json!({"id":id,"op":"ask","questions":questions}));
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["revision"], revision);
        for answer in &reply["answers"].as_array().unwrap()[..3] {
            assert_eq!(answer["nodes"][0]["name"], name, "{reply}");
            assert_eq!(answer["bounds"]["asset"][1][0], width);
            assert_eq!(answer, &reply["answers"][0]);
        }
        assert_eq!(reply["answers"][3]["nodes"][0]["name"], "live");
        assert_eq!(reply["answers"][3]["bounds"]["asset"][1][0], 2.);
    };
    ask(&mut session, 2, 1, "original", 1.);
    let reopened = session.open(3, &doc, root.path());
    assert_eq!(reopened["ok"], true, "{reopened}");
    ask(&mut session, 4, 2, "replacement", 2.);
    std::fs::remove_file(&file).unwrap();
    ask(&mut session, 5, 2, "replacement", 2.);
    session.send(json!({"id":6,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn eof_releases_assets_published_before_the_first_render() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = std::env::temp_dir().join(format!("vork-session-eof-files-{}",std::process::id()));
    let private = root.join("private");
    std::fs::create_dir_all(&private).unwrap();
    std::fs::write(root.join("font.ttf"),include_bytes!("../../vork-std/tests/fonts/LiberationSans-Regular.ttf")).unwrap();
    let doc = serde_json::json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[32,32]},
        "nodes":[{"type":"text","content":"A","font":"font.ttf","font-size":16}]});
    let mut command = Command::new(binary());
    command.env("TMPDIR",&private);
    let mut session = Session::command(command);
    let opened = session.open(1,&doc,&root);
    assert_eq!(opened["ok"],true,"{opened}");
    let copies = || std::fs::read_dir(&private).unwrap().flatten()
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("vork-revision-")).count();
    assert!(copies()>0);
    drop(session.child.stdin.take());
    assert!(session.child.wait().unwrap().success());
    assert_eq!(copies(),0);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn authored_colour_fallback_refreshes_the_picture_and_the_query_together() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = std::env::temp_dir().join(format!("vork-authored-fonts-{}", std::process::id()));
    let root = directory.as_path();
    std::fs::create_dir_all(root).unwrap();
    std::fs::write(root.join("declared.ttf"), include_bytes!("../../vork-std/tests/fonts/LiberationSans-Regular.ttf")).unwrap();
    let doc = json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[128,128]},
        "nodes":[{"type":"text","name":"tick","content":"✅","font":["declared.ttf","fallback.ttf"],"font-size":64}]});
    let start = || {
        let mut worker = Session::start();
        let reply = worker.open(1, &doc, root);
        assert_eq!(reply["ok"], true, "{reply}");
        worker
    };
    let ask = |worker: &mut Session| {
        let reply = worker.send(json!({"id":2,"op":"ask","questions":[{"text":"tick","read":"size"}]}));
        assert_eq!(reply["ok"], true, "{reply}");
        reply["answers"].clone()
    };
    let close = |mut worker: Session| {
        worker.send(json!({"id":9,"op":"close"}));
        assert!(worker.child.wait().unwrap().success());
    };
    let path = root.join("fallback.ttf");
    std::fs::write(&path, include_bytes!("../../moda-text/tests/fonts/colour/Narrow.ttf")).unwrap();
    let mut kept = start();
    kept.render(3, &root.join("before.png"));
    let before = ask(&mut kept);
    std::fs::write(&path, include_bytes!("../../moda-text/tests/fonts/colour/Wide.ttf")).unwrap();
    assert_eq!(ask(&mut kept), before);
    kept.render(4, &root.join("kept.png"));
    let mut fresh = start();
    fresh.render(5, &root.join("fresh.png"));
    let after = ask(&mut fresh);
    assert_ne!(before, after);
    assert_eq!(ask(&mut kept), after);
    let after = std::fs::read(root.join("fresh.png")).unwrap();
    assert_ne!(std::fs::read(root.join("before.png")).unwrap(), after);
    assert_eq!(std::fs::read(root.join("kept.png")).unwrap(), after);
    close(kept);
    close(fresh);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn query_only_asset_keeps_the_actual_read_error_until_the_next_look() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = std::env::temp_dir().join(format!("vork-query-failure-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let root = directory.as_path();
    let file = root.join("plate.png");
    let scene = json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[32,32]},
        "images":{"plate":{"file":"plate.png"}},"nodes":[{"type":"path","d":"M0 0H32V32Z","fill":"red"}]});
    let mut kept = Session::start();
    assert_eq!(kept.open(1, &scene, root)["ok"], true);
    let info = |worker: &mut Session| {
        let answer = worker.send(json!({"op":"ask","questions":[{"image":"plate","read":"info"}]}));
        assert_eq!(answer["ok"], false);
        answer["error"].as_str().unwrap().to_owned()
    };
    let missing = info(&mut kept);
    assert!(missing.contains(file.to_str().unwrap()));
    std::fs::create_dir(&file).unwrap();
    assert_eq!(info(&mut kept), missing);
    kept.render(2, &root.join("refresh.png"));
    let mut fresh = Session::start();
    assert_eq!(fresh.open(3, &scene, root)["ok"], true);
    let directory = info(&mut fresh);
    assert_ne!(directory, missing);
    assert!(directory.contains(file.to_str().unwrap()));
    assert_eq!(info(&mut kept), directory);
    for mut worker in [kept, fresh] {
        drop(worker.child.stdin.take());
        assert!(worker.child.wait().unwrap().success());
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn canvas_asks_follow_successful_refreshes_and_replay_rejected_inputs() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;

    const LANDSCAPE: &[u8] = b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x10\x00\x00\x00\x08\x08\x02\x00\x00\x00\x7f\x14\xe8\xc0\x00\x00\x00\x14\x49\x44\x41\x54\x78\x9c\x63\xf8\xcf\xc0\x40\x12\x22\x4d\xf5\xa8\x06\x22\x11\x00\x24\xc6\x7f\x81\xde\x4a\x7d\xa2\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82";
    const PORTRAIT: &[u8] = b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x08\x00\x00\x00\x10\x08\x02\x00\x00\x00\xa4\xe8\xa9\x2a\x00\x00\x00\x12\x49\x44\x41\x54\x78\x9c\x63\x60\x60\xf8\x8f\x03\x8d\x4a\x0c\x80\x04\x00\x23\xdd\x7f\x81\x27\xb2\xf1\xd3\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82";
    const SQUARE: &[u8] = b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x0c\x00\x00\x00\x0c\x08\x02\x00\x00\x00\xd9\x17\xcb\xb0\x00\x00\x00\x12\x49\x44\x41\x54\x78\x9c\x63\x60\xf8\xcf\x40\x18\x8d\x2a\x1a\x8c\x8a\x00\x6c\x20\x8f\x71\xf6\x00\xce\x6f\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82";
    for with_program in [false, true] {
        let directory = std::env::temp_dir().join(format!("vork-session-fresh-{}-{with_program}", std::process::id()));
        let root = directory.as_path();
        std::fs::create_dir_all(root).unwrap();
        let write = |png| {
            std::fs::write(root.join("plate.png"), png).unwrap();
            std::fs::write(root.join("spare.png"), png).unwrap();
        };
        let mut doc = json!({
            "version":2, "composition":{"space":"2d"}, "render":{"resolution":[32,32]},
            "images":{"paint":{"file":"plate.png"}, "unused":{"file":"spare.png"}},
            "nodes":[{"type":"path","d":"M0 0H32V32H0Z","fill":{"image":"paint","fit":"contain"}}],
        });
        if with_program { doc["programs"] = json!({"authored":{"source":"import vork;"}}); }
        let mut worker = Session::start();
        let ask = |worker: &mut Session, id, revision, width, height| {
            let reply = worker.send(json!({"id":id,"op":"ask","questions":[
                {"image":"paint","read":"info"}, {"image":"unused","read":"info"}
            ]}));
            assert_eq!(reply["revision"], revision, "{reply}");
            assert_eq!(reply["answers"], json!([
                {"width":width,"height":height}, {"width":width,"height":height}
            ]), "{reply}");
        };

        write(LANDSCAPE);
        assert_eq!(worker.open(1, &doc, root)["ok"], true);
        ask(&mut worker, 2, 1, 16, 8);
        let red = root.join("red.png");
        assert_eq!(worker.render(3, &red)["revision"], 1);

        write(PORTRAIT);
        ask(&mut worker, 4, 1, 16, 8);
        let blue = root.join("blue.png");
        assert_eq!(worker.render(5, &blue)["revision"], 1);
        ask(&mut worker, 6, 1, 8, 16);
        assert_ne!(std::fs::read(red).unwrap(), std::fs::read(&blue).unwrap());

        write(SQUARE);
        assert_eq!(worker.open(7, &json!({"version":0}), root)["ok"], false);
        ask(&mut worker, 8, 1, 8, 16);
        let replay = root.join("replay.png");
        assert_eq!(worker.render(9, &replay)["revision"], 1);
        assert_eq!(std::fs::read(replay).unwrap(), std::fs::read(blue).unwrap());

        assert_eq!(worker.open(10, &doc, root)["ok"], true);
        ask(&mut worker, 11, 2, 12, 12);
        if !with_program {
            let before = root.join("before-unused-change.png");
            worker.render(12, &before);
            std::fs::write(root.join("spare.png"), PORTRAIT).unwrap();
            let after = root.join("after-unused-change.png");
            let refreshed = worker.render(13, &after);
            assert_eq!(refreshed["revision"], 2);
            assert_eq!(refreshed["install_reused"], true, "{refreshed}");
            assert_eq!(std::fs::read(before).unwrap(), std::fs::read(after).unwrap());
            let reply = worker.send(json!({"id":14,"op":"ask","questions":[
                {"image":"paint","read":"info"}, {"image":"unused","read":"info"}
            ]}));
            assert_eq!(reply["revision"], 2);
            assert_eq!(reply["answers"], json!([
                {"width":12,"height":12}, {"width":8,"height":16}
            ]));
        }

        assert_eq!(worker.send(json!({"id":15,"op":"close"}))["ok"], true);
        assert!(worker.child.wait().unwrap().success());
        std::fs::remove_dir_all(root).unwrap();
    }
}

/// Run from the crate directory with the checked-in Water assets staged.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
#[ignore = "requires an isolated 32 GiB Linux/glibc L4 host and a cold driver cache"]
#[cfg(vork_private_tests)]
fn water_finishes_all_four_profiles_in_one_session() {
    fn idle_anon_kib(session: &Session, step: &str) -> u64 {
        use std::time::{Duration, Instant};

        let started = Instant::now();
        let mut stable_since = started;
        let mut low = u64::MAX;
        let mut high = 0;
        let parent = session.child.id();
        let children = std::fs::read_to_string(format!("/proc/{parent}/task/{parent}/children")).unwrap();
        let worker = children.split_whitespace().find(|pid| {
            std::fs::read_link(format!("/proc/{pid}/exe")).ok()
                == std::fs::read_link(format!("/proc/{parent}/exe")).ok()
        }).expect("GPU session worker");
        let rollup_path = format!("/proc/{worker}/smaps_rollup");
        loop {
            // Minimal procfs implementations expose the per-mapping counters
            // without the kernel's rollup. Anonymous is additive across VMAs.
            let memory = match std::fs::read_to_string(&rollup_path) {
                Ok(rollup) => rollup,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound =>
                    std::fs::read_to_string(format!("/proc/{worker}/smaps")).unwrap(),
                Err(error) => panic!("{step}: {rollup_path}: {error}"),
            };
            let kib = memory.lines().filter_map(|line| line.strip_prefix("Anonymous:"))
                .map(|value| value.split_whitespace().next().unwrap().parse::<u64>().unwrap())
                .reduce(|total, value| total + value)
                .unwrap_or_else(|| panic!("{step}: missing Anonymous for worker {worker}"));
            let now = Instant::now();
            low = low.min(kib);
            high = high.max(kib);
            if high - low > 16 * 1024 {
                stable_since = now;
                low = kib;
                high = kib;
            }
            // Give deferred compilation time to retire, then require a stable RSS band.
            if now - started >= Duration::from_secs(10) && now - stable_since >= Duration::from_secs(3) {
                eprintln!("{step}: settled anonymous RSS {kib} KiB");
                return kib;
            }
            assert!(now - started < Duration::from_secs(60),
                "{step}: anonymous RSS did not settle within 60 s (last sample {kib} KiB)");
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    let scene = Path::new("../../examples/water/scene.json").canonicalize().unwrap(); // export-example-private: only compiled with VORK_PRIVATE_TESTS=1
    let output = std::env::temp_dir().join(format!("vork-session-water-{}", std::process::id()));
    std::fs::create_dir(&output).unwrap();
    let mut command = Command::new(binary());
    for variable in ["VORK_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "__GL_SHADER_DISK_CACHE_PATH"] {
        let cache = output.join(variable);
        std::fs::create_dir(&cache).unwrap();
        command.env(variable, cache);
    }
    let mut session = Session::command(command);
    let opened = session.send(serde_json::json!({"id": "open", "op": "open", "scene": scene}));
    assert_eq!(opened["ok"], true, "{opened}");
    let opened_kib = idle_anon_kib(&session, "open");
    // Cold L4 open retained 0.44 GiB with trimming and nearly 5 GiB without.
    assert!(opened_kib <= 2 * 1024 * 1024, "open: anonymous RSS {opened_kib} KiB after reply");
    for profile in ["path", "previs", "draft", "final"] {
        let picture = output.join(format!("{profile}.png"));
        let reply = session.send(serde_json::json!({
            "id": profile, "op": "render", "profile": format!("std/{profile}"),
            "at": 0, "out": picture, "set": {
                "resolution": "160x90", "samples": 2, "seed": 17, "denoise": false
            }
        }));
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["device_reused"], profile != "path", "{reply}");
        assert_eq!(reply["result"]["frames"], 1, "{reply}");
        assert!(picture.metadata().unwrap().len() > 0);
        // Cold Water grew by 20 GiB across installs on a base that survived
        // the switch. Allow 4 GiB above this device's own open measurement.
        let idle_kib = idle_anon_kib(&session, profile);
        assert!(idle_kib <= opened_kib + 4 * 1024 * 1024,
            "std/{profile}: anonymous RSS {idle_kib} KiB after reply, opened at {opened_kib} KiB");
    }
    session.send(serde_json::json!({"id":"close","op":"close"}));
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(output).unwrap();
}

/// An earlier missing lookup can become the import a canvas graph uses.
#[test]
fn canvas_program_repeat_observes_shadowed_imports_and_replays_refused_edits() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = std::env::temp_dir().join(format!("vork-session-canvas-import-{}", std::process::id()));
    let root = directory.as_path();
    std::fs::create_dir_all(root).unwrap();
    std::fs::create_dir(root.join("sub")).unwrap();
    std::fs::write(root.join("sub/wrapper.slang"), "import helper; public float wrapped(){return value();}").unwrap();
    let module = |value| format!("public float value(){{return {value};}}");
    let helper = root.join("helper.slang");
    let shadow = root.join("sub/helper.slang");
    std::fs::write(&helper, module("0.25")).unwrap();
    let doc = json!({"version":2,"composition":{"space":"2d","compositor":["paint"]},
        "render":{"resolution":[32,32]},"nodes":[],
        "materials":{"paint":{"program":{"source":"import sub.wrapper; struct Inputs {}; float4 composite(CompositeContext c, Inputs i){return float4(wrapped(),0.,0.,1.);}"}}}});
    let path = root.join("kept.png");
    let mut session = Session::start();
    assert_eq!(session.open(1, &doc, root)["ok"], true);
    let check = |session: &mut Session, id, reused: bool, fresh: &[u8]| {
        let reply = session.render(id, &path);
        assert_eq!(reply["install_reused"], reused, "{reply}");
        assert_eq!(std::fs::read(&path).unwrap(), fresh);
    };
    let original = cold(root, &doc, "original");
    session.render(2, &path);
    check(&mut session, 3, true, &original);
    std::fs::write(&shadow, module("0.75")).unwrap();
    let after = cold(root, &doc, "shadow");
    assert_ne!(original, after);
    check(&mut session, 4, false, &after);
    check(&mut session, 5, true, &after);
    std::fs::write(&shadow, "INVALID MODULE").unwrap();
    assert_eq!(session.open(6, &doc, root)["ok"], false);
    check(&mut session, 7, true, &after);
    std::fs::remove_file(shadow).unwrap();
    check(&mut session, 8, false, &original);
    assert_eq!(session.send(json!({"id":9,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn embedded_world_observes_imports_across_caption_edits_and_delivery_changes() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    std::fs::write(root.join("font.ttf"), include_bytes!("../../vork-std/tests/fonts/LiberationSans-Regular.ttf")).unwrap();
    std::fs::create_dir(root.join("sub")).unwrap();
    std::fs::write(root.join("sub/wrapper.slang"), "import helper; public float wrapped(){return value();}").unwrap();
    let shader = "import vork; import sub.wrapper; struct Inputs {}; Closure surface(ShadingContext c, Inputs i){Closure s={}; s.emission_color=float3(wrapped(),0.,0.); s.emission_luminance=1.; return s;}";
    std::fs::write(root.join("paint.slang"), shader).unwrap();
    let leaf = root.join("helper.slang");
    let shadow = root.join("sub/helper.slang");
    let module = |value| format!("public float value(){{return {value};}}");
    std::fs::write(&leaf, module("0.2")).unwrap();
    let mut doc = json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[64,48],"background":"#987654"},
        "programs":{"paint":{"file":"paint.slang"}},"nodes":[
        {"name":"world","composition":{"space":"3d"},"children":[
            {"type":"camera","translation":[0,0,4]},
            {"type":"mesh","geometry":{"std":"box","size":[8,8,1]}}]},
        {"name":"caption","filter":"drop-shadow(0px 2px 2px black)","children":[
            {"name":"line","type":"path","d":"M2 1H61V2H2Z","fill":"white"},
            {"name":"label","type":"text","width":48,"text-align":"right","font":"font.ttf",
             "font-size":10,"translation":[1,6,0],"fill":"white","content":"WHEEL"}]}]});
    let mut session = Session::start();
    let png = root.join("kept.png");
    let check = |worker: &mut Session, id, fresh: &[u8]| {
        let result = worker.render(id, &png);
        assert_eq!(std::fs::read(&png).unwrap(), fresh);
        result
    };
    for used in [false, true] {
        if used { doc["nodes"][0]["children"][1]["materials"] = json!([{"program":"paint"}]); }
        let opened = session.open(1, &doc, root);
        assert_eq!(opened["ok"], true, "{opened}");
        let fresh = cold(root, &doc, "fresh");
        let first = check(&mut session, 2, &fresh);
        let repeat = check(&mut session, 3, &fresh);
        assert_eq!(repeat["installs"], first["installs"]);
        assert_eq!(repeat["install_reused"], true, "{repeat}");
    }
    let before = std::fs::read(&png).unwrap();
    let installs = session.render(3, &png)["installs"].clone();
    doc["nodes"][1]["children"][1]["content"] = "WHEEL.".into();
    let edited = session.open(4, &doc, root);
    assert_eq!(edited["reuse"], "updated", "{edited}");
    let caption = cold(root, &doc, "caption");
    assert_ne!(caption, before);
    assert_eq!(check(&mut session, 5, &caption)["installs"], installs);
    let mut prior = caption;
    for (path, value) in [(&leaf, "0.5"), (&shadow, "0.8")] {
        std::fs::write(path, module(value)).unwrap();
        let fresh = cold(root, &doc, "fresh");
        assert_ne!(fresh, prior);
        let refreshed = check(&mut session, 6, &fresh);
        assert_eq!(refreshed["install_reused"], false, "{refreshed}");
        prior = fresh;
    }
    std::fs::write(&shadow, "INVALID MODULE").unwrap();
    assert_eq!(session.open(7, &doc, root)["ok"], false);
    check(&mut session, 8, &prior);
    std::fs::write(&shadow, module("0.8")).unwrap();
    compare_look(&mut session, root, &doc, "std/draft", json!({"resolution":[32,24],"samples":1,"denoise":false}), 0.);
    session.send(json!({"id":9,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn reused_canvas_refuses_to_overwrite_an_embedded_assets_sidecar() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../vork-render/tests/fixtures/breadth-uv-1");
    let texture = root.join("quadrants.png");
    std::fs::copy(fixture.join("uv.gltf"), root.join("uv.gltf")).unwrap();
    std::fs::copy(fixture.join("quadrants.png"), &texture).unwrap();
    let original = std::fs::read(&texture).unwrap();
    let doc = json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[32,32],"background":"#987654"},
        "nodes":[{"name":"world","composition":{"space":"3d"},"children":[
            {"type":"camera","translation":[0,0,4]},
            {"type":"asset","file":"uv.gltf"}]}]});
    let mut session = Session::start();
    assert_eq!(session.open(1, &doc, root)["ok"], true);
    let render = |session: &mut Session, id, out: &Path| {
        session.send(json!({"op":"render","id":id,"out":out,"profile":"std/previs",
            "set":{"samples":1,"denoise":false}}))
    };
    assert_eq!(render(&mut session, 2, &root.join("first.png"))["ok"], true);
    let reused = render(&mut session, 3, &root.join("reused.png"));
    assert_eq!(reused["ok"], true, "{reused}");
    assert_eq!(reused["install_reused"], true, "{reused}");

    let reply = render(&mut session, 4, &texture);
    assert_eq!(reply["ok"], false, "{reply}");
    assert!(reply["error"].as_str().unwrap().contains("the scene reads"), "{reply}");
    assert_eq!(std::fs::read(&texture).unwrap(), original);
    assert_eq!(session.send(json!({"op":"close","id":5}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn canvas_view_compiler_diagnostics_repeat_on_each_look() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let root = std::env::temp_dir().join(format!("vork-session-view-warning-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let source = "#warning retained_view_diagnostic\nimport std.view; struct Inputs {}; ViewResult view(ViewContext c, Inputs i){return finish_view(c.color,c,1.);}";
    let doc = json!({"version":2, "composition":{"space":"2d","view":{"program":{"source":source}}},
        "render":{"resolution":[32,32]}, "nodes":[]});
    let path = root.join("scene.json");
    let png = root.join("fresh.png");
    let log = root.join("worker.log");
    std::fs::write(&path, doc.to_string()).unwrap();
    let fresh = Command::new(binary()).arg("render").arg(&path).arg("--out").arg(&png)
        .args(["--profile","std/draft","--set","samples=1","--set","denoise=false"]).output().unwrap();
    assert!(fresh.status.success(), "{}", String::from_utf8_lossy(&fresh.stderr));
    let count = |s: &str| s.lines().filter(|line| line.contains("retained_view_diagnostic")).count();
    let expected = count(&String::from_utf8_lossy(&fresh.stderr));
    assert!(expected > 0);
    let mut command = Command::new(binary());
    command.stderr(std::fs::File::create(&log).unwrap());
    let mut session = Session::command(command);
    assert_eq!(session.open(1, &doc, &root)["ok"], true);
    let mut previous = count(&std::fs::read_to_string(&log).unwrap());
    for id in [2, 3] {
        let out = root.join(format!("look-{id}.png"));
        session.render(id, &out);
        let total = count(&std::fs::read_to_string(&log).unwrap());
        assert_eq!(total - previous, expected);
        assert_eq!(std::fs::read(out).unwrap(), std::fs::read(&png).unwrap());
        previous = total;
    }
    assert_eq!(session.send(json!({"id":4,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn bundled_view_lookups_follow_the_installed_display_through_edit_and_replay() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    for rollback in [false, true] {
        let root = std::env::temp_dir().join(format!("vork-bundled-view-{}-{rollback}", std::process::id()));
        std::fs::create_dir_all(root.join("std/std")).unwrap();
        let mut doc = json!({"version":2, "composition":{"space":"2d"}, "render":{"resolution":[32,32]},
            "nodes":[{"name":"box","type":"path","fill":"red","d":"M2 2H29V29H2Z"}]});
        if rollback { doc["images"] = json!({"unused":{"file":"query.png"}}); }
        let start = || {
            let mut command = Command::new(binary());
            command.current_dir(&root);
            Session::command(command)
        };
        let look = |session: &mut Session, id: u32, file: &str| {
            let reply = session.send(json!({"op":"render","id":id,"out":[{"file":root.join(file),"display":"Display P3"}]}));
            assert_eq!(reply["ok"], true, "{reply}");
            reply
        };
        let mut worker = start();
        assert_eq!(worker.open(1, &doc, &root)["ok"], true);
        let srgb = root.join("srgb.png");
        worker.render(2, &srgb);
        if rollback {
            std::fs::copy(&srgb, root.join("query.png")).unwrap();
            assert_eq!(worker.open(3, &json!({"version":0}), &root)["ok"], false);
        }
        look(&mut worker, 4, "first-p3.png");
        if rollback {
            std::fs::remove_file(root.join("query.png")).unwrap();
        } else {
            // A row edit can keep the GPU target, including its previously compiled display.
            doc["nodes"][0]["fill"] = "blue".into();
            assert_eq!(worker.open(5, &doc, &root)["ok"], true);
        }
        // The bundled view probes this path before using its supplied std.view.
        // A directory changes the lookup result while leaving that module usable.
        std::fs::create_dir(root.join("std/std/view.slang-module")).unwrap();
        assert_eq!(look(&mut worker, 6, "changed.png")["install_reused"], false);
        assert_eq!(look(&mut worker, 7, "repeat.png")["install_reused"], true);
        let mut fresh = start();
        assert_eq!(fresh.open(1, &doc, &root)["ok"], true);
        look(&mut fresh, 2, "fresh.png");
        for file in ["changed.png", "repeat.png"] {
            assert_eq!(std::fs::read(root.join(file)).unwrap(), std::fs::read(root.join("fresh.png")).unwrap());
        }
        for worker in [&mut worker, &mut fresh] {
            assert_eq!(worker.send(json!({"id":8,"op":"close"}))["ok"], true);
            assert!(worker.child.wait().unwrap().success());
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn proxy_returns_deep_node_answers() {
    let mut node = serde_json::json!({"name":"leaf","type":"camera"});
    for i in 0..70 {
        node = serde_json::json!({"name":format!("level{i}"),"children":[node]});
    }
    let mut session = Session::start();
    let opened = session.send(serde_json::json!({"id":1,"op":"open","document":{"version":2,"nodes":[node]}}));
    assert_eq!(opened["ok"], true, "{opened}");
    let reply = session.send(serde_json::json!({"id":2,"op":"ask","questions":[{"field":"nodes"}]}));
    assert_eq!(reply["ok"], true, "{reply}");
    assert!(reply["answers"].to_string().contains("leaf"));
    session.send(serde_json::json!({"id":3,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[path = "../../test_thin_film.rs"]
mod test_thin_film;
use test_thin_film::{assert_linear_session_rgb, assert_thin_film_edit, read_session_exr};

#[test]
fn warm_surface_looks_follow_transitive_import_edits() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    use serde_json::json;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let leaf = root.join("fixture_hue.slang");
    std::fs::write(
        root.join("fixture_wrapper.slang"),
        "import fixture_hue; public float3 tint() { return rgb(); }",
    )
    .unwrap();
    let write_color = |value| {
        std::fs::write(
            &leaf,
            format!("public float3 rgb() {{ return float3({value}); }}"),
        )
        .unwrap();
    };
    write_color("0.25,0.5,0.75");
    let doc = json!({
        "version":2, "render":{"resolution":[8,8]},
        "programs":{"glow":{"source":"import vork; import fixture_wrapper; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { Closure s={}; s.base_weight=0.; s.specular_weight=0.; s.emission_color=tint(); s.emission_luminance=1.; return s; }"}},
        "nodes":[
            {"type":"camera","translation":[0,0,4]},
            {"type":"mesh","geometry":{"std":"box","size":[10,10,1]},"materials":[{"program":"glow"}]}
        ]
    });
    let mut session = Session::start();
    assert_eq!(session.open(1, &doc, root)["ok"], true);
    for (source, expected) in [
        ("0.25,0.5,0.75", [0.5, 0.75, 0.25]),
        ("0.75,0.25,0.5", [0.25, 0.5, 0.75]),
        ("0.25,0.5,0.75", [0.5, 0.75, 0.25]),
    ] {
        write_color(source);
        render_looks(
            &mut session,
            root,
            &doc,
            "std/draft",
            json!({"samples":1,"denoise":false}),
            0.,
            &root.join("fresh-%06d.exr"),
            &root.join("kept-%06d.exr"),
        );
        let kept = read_session_exr(root, "kept", 64);
        let fresh = read_session_exr(root, "fresh", 64);
        assert_linear_session_rgb(&kept, &fresh);
        for (plane, expected) in kept.chunks_exact(64).zip(expected) {
            assert!(
                plane.iter().all(|v| (v - expected).abs() < 0.001),
                "expected {expected}, got {plane:?}"
            );
        }
    }
    assert_eq!(session.send(json!({"id":2,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn warm_refraction_preserves_thin_film_on_the_material_behind_the_pane() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut session = Session::start();
    assert_thin_film_edit("thin_film_weight", 120, 0, 1, |index, doc| {
        assert_eq!(session.open(index as u32 + 2, doc, root)["ok"], true);
        let settings = serde_json::json!({"samples":128,"denoise":false,"seed":17});
        let kept = root.join("kept-%06d.exr");
        // The third edit restores the first document, frame and seed.
        let reference = if index == 1 { "coated" } else { "bare" };
        if index < 2 {
            let fresh = root.join(format!("{reference}-%06d.exr"));
            // Run the kept session first so its thin-film pipeline compiles once
            // and populates the shared cache before the fresh reference runs.
            render_kept_look(&mut session, "std/path", settings.clone(), 0., &kept);
            render_fresh_look(root, doc, "std/path", &settings, 0., &fresh);
        } else {
            render_kept_look(&mut session, "std/path", settings, 0., &kept);
        }
        (read_session_exr(root, "kept", 64), read_session_exr(root, reference, 64))
    });
    assert_eq!(session.send(serde_json::json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn depth_attachments_draw_the_kept_canvas_and_raster_visibility() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    use serde_json::json;

    const WIDTH: usize = 1920;
    const HEIGHT: usize = 1080;
    const PATHS: usize = 10_000;
    let position = |i: usize| (16 + i % 125 * 10, 16 + i / 125 * 10);
    let paths: Vec<_> = (0..PATHS)
        .map(|i| {
            let (x, y) = position(i);
            json!({
                "type": "path", "name": format!("m{i}"), "translation": [x, y, 0],
                "d": "M4 0A4 4 0 1 1 -4 0A4 4 0 1 1 4 0Z", "fill": "#ff0000"
            })
        })
        .collect();
    let mut document = json!({
        "version": 2, "composition": {"space": "2d"},
        "render": {"resolution": [WIDTH, HEIGHT], "background": "#101a2a"},
        "nodes": [{"name": "field", "children": paths}]
    });
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    std::fs::write(root.join("first.json"), document.to_string()).unwrap();
    document["nodes"][0]["children"][PATHS - 1]["fill"] = json!("#0000ff");
    std::fs::write(root.join("edited.json"), document.to_string()).unwrap();

    let decode = |path: &Path| {
        let decoded = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .output()
            .unwrap();
        assert!(
            decoded.status.success(),
            "{}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        decoded.stdout
    };

    // The many-path canvas renders against a multisampled D24S8 attachment.
    let mut session = Session::start();
    let mut pictures = Vec::new();
    for (id, scene, name) in [
        (1, Some("first.json"), "first.png"),
        (3, None, "repeat.png"),
        (5, Some("edited.json"), "edited.png"),
    ] {
        if let Some(scene) = scene {
            let reply = session.send(json!({"id": id, "op": "open", "scene": root.join(scene)}));
            assert_eq!(reply["ok"], true, "{reply}");
        }
        let out = root.join(name);
        let reply = session.send(json!({
            "id": id + 1, "op": "render", "at": 0, "set": {"seed": 1}, "out": [&out]
        }));
        assert_eq!(reply["ok"], true, "{reply}");
        let pixels = decode(&out);
        assert_eq!(pixels.len(), WIDTH * HEIGHT * 3);
        pictures.push(pixels);
    }
    session.send(json!({"id": 7, "op": "close"}));
    assert!(session.child.wait().unwrap().success());
    let [first, repeat, edited] = pictures.as_slice() else {
        unreachable!()
    };
    assert!(
        first.chunks_exact(3).any(|pixel| pixel != &first[..3]),
        "first kept canvas frame is uniform"
    );
    assert!(
        first == repeat,
        "an unchanged kept canvas rendered differently"
    );
    let (x, y) = position(PATHS - 1);
    let offset = (y * WIDTH + x) * 3;
    assert_eq!(&first[offset..offset + 3], &[255, 0, 0]);
    assert_eq!(&edited[offset..offset + 3], &[0, 0, 255]);

    // The starter scene exercises the D32 visibility attachment from #4240.
    let starter = root.join("starter.json");
    std::fs::write(&starter, include_str!("../../../examples/first-scene.json")).unwrap();
    let raster = root.join("raster.png");
    let rendered = Command::new(binary())
        .arg("render")
        .arg(starter)
        .args([
            "--profile", "std/previs", "--set", "resolution=320x180",
            "--set", "samples=2", "--set", "denoise=false",
        ])
        .arg("--out")
        .arg(&raster)
        .output()
        .unwrap();
    assert!(
        rendered.status.success(),
        "{}",
        String::from_utf8_lossy(&rendered.stderr)
    );
    let pixels = decode(&raster);
    assert_eq!(pixels.len(), 320 * 180 * 3);
    let green_patch = |x: usize, y: usize| -> u32 {
        (y..y + 16)
            .flat_map(|row| (x..x + 16).map(move |col| (row * 320 + col) * 3 + 1))
            .map(|offset| u32::from(pixels[offset]))
            .sum()
    };
    assert!(
        green_patch(152, 82) > green_patch(8, 8) + 12 * 256,
        "the D32 visibility pass did not draw the starter sphere"
    );
}

#[test]
fn rgba8_still_reply_keeps_following_json_framed() {
    use std::io::Read;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::start();
    let canvas = serde_json::json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[17,9],"background":"red"},"nodes":[]});
    for (document, width, height) in [(canvas, 17, 9), (scene(140., 0.5), 64, 48)] {
        assert_eq!(session.open(1, &document, root.path())["ok"], true);
        let reply = session.send(serde_json::json!({"id":2,"op":"render","profile":"std/draft",
            "provisional":true,"out":{"reply":"rgba8"}}));
        assert_eq!(reply["ok"], true, "{reply}");
        let length = width * height * 4;
        assert_eq!(reply["result"]["pixels"], serde_json::json!({
            "format":"rgba8","width":width,"height":height,"bytes":length}));
        let mut bytes = vec![0; length];
        session.replies.read_exact(&mut bytes).unwrap();
        if width == 17 { assert!(bytes.chunks_exact(4).all(|p| p == [255, 0, 0, 255])); }
        assert_eq!(root.path().read_dir().unwrap().count(), 0);
    }
    assert_eq!(session.send(serde_json::json!({"id":3,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn jpeg_reply_quality_and_length_leave_the_next_line_readable() {
    use serde_json::json;
    use std::io::Read;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::start();
    assert_eq!(session.open(1, &scene(140., 0.5), root.path())["ok"], true);
    let request = |id: u32, out: serde_json::Value| json!({"id":id,"op":"render","profile":"std/previs",
        "out":out,"set":{"resolution":[65,33],"seed":7}});
    for quality in [json!(0), json!(101), json!("85"), json!(0.5)] {
        assert_eq!(session.send(request(2, json!({"reply":"jpeg","quality":quality})))["kind"], "usage");
    }
    let reply = session.send(request(3, json!({"reply":"jpeg","quality":85})));
    assert_eq!(reply["ok"], true, "{reply}");
    let meta = &reply["result"]["pixels"];
    assert_eq!(meta["format"], "jpeg");
    let mut bytes = vec![0; meta["bytes"].as_u64().unwrap() as usize];
    session.replies.read_exact(&mut bytes).unwrap();
    assert!(bytes.starts_with(&[0xff, 0xd8]) && bytes.ends_with(&[0xff, 0xd9]));
    let file = root.path().join("still.jpg");
    let mut all = request(4, json!(file));
    all["channels"] = json!(["all"]);
    assert_eq!(session.send(all)["kind"], "usage");
    assert!(!file.exists());
    assert_eq!(session.send(request(4, json!(file)))["ok"], true);
    assert_eq!(std::fs::read(file).unwrap(), bytes);
    assert_eq!(session.send(json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn hello_reports_the_protocol_without_ending_the_session() {
    use serde_json::json;
    let mut session = Session::start();
    let hello = session.send(json!({"id":"probe","op":"hello"}));
    assert_eq!(hello["ok"], true, "{hello}");
    assert_eq!(hello["protocol"], 1, "{hello}");
    let features = hello["features"].as_array().unwrap();
    for feature in ["rgba8", "supersedes", "progressive", "view", "ray", "extras", "object_index", "clip", "jpeg"] {
        assert!(features.contains(&json!(feature)), "{hello}");
    }
    assert!(hello["vork"].as_str().unwrap().starts_with(env!("CARGO_PKG_VERSION")), "{hello}");
    let refused = session.send(json!({"id":2,"op":"hello","version":1}));
    assert_eq!(refused["kind"], "usage", "{refused}");
    // A reply without a revision is not a close: the session keeps serving.
    assert_eq!(session.send(json!({"id":3,"op":"hello"}))["protocol"], 1);
    assert_eq!(session.send(json!({"id":4,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn close_with_unknown_fields_is_refused_without_ending_the_session() {
    use serde_json::json;
    let mut session = Session::start();
    let opened = session.send(json!({"id":1,"op":"open","document":{"version":2,"nodes":[]}}));
    assert_eq!(opened["ok"], true, "{opened}");

    let refused = session.send(json!({"id":"c1","op":"close","extra":123}));
    assert_eq!(refused["ok"], false, "{refused}");
    assert_eq!(refused["kind"], "usage", "{refused}");
    assert_eq!(refused["code"], "invalid_request", "{refused}");
    assert!(refused["error"].as_str().unwrap().contains("unknown field `extra`"), "{refused}");

    // Both the supervisor and worker keep serving with the open scene intact.
    let hello = session.send(json!({"id":"h1","op":"hello"}));
    assert_eq!(hello["ok"], true, "{hello}");
    assert_eq!(hello["protocol"], 1, "{hello}");
    let asked = session.send(json!({"id":"a1","op":"ask","questions":[{"clip":"info"}]}));
    assert_eq!(asked["ok"], true, "{asked}");
    assert_eq!(asked["revision"], opened["revision"], "{asked}");

    let closed = session.send(json!({"id":"c2","op":"close"}));
    assert_eq!(closed["ok"], true, "{closed}");
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn object_index_replies_name_the_node_under_each_pixel_and_keep_the_installation() {
    use serde_json::json;
    use std::io::Read;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::start();
    assert_eq!(session.open(1, &scene(140., 0.5), root.path())["ok"], true);
    // Looking down at the ball from above: the ball fills the centre, the floor the rest.
    let view = json!({"translation":[0,4,0],"rotation":{"euler":[-1.5707963,0,0]},"lens":35,"fit":"vertical","clip_start":0.05,"clip_end":100});
    let request = |id: u32, out: serde_json::Value| json!({"id":id,"op":"render","profile":"std/previs","out":out,"view":view,
        "set":{"resolution":[64,48]}});
    let ids = |reply: &serde_json::Value, session: &mut Session| -> Vec<u16> {
        assert_eq!(reply["ok"], true, "{reply}");
        let meta = &reply["result"]["object_index"];
        assert_eq!((meta["format"].as_str(), meta["width"].as_u64(), meta["height"].as_u64(), meta["bytes"].as_u64()),
            (Some("u16"), Some(64), Some(48), Some(64 * 48 * 2)), "{reply}");
        let mut bytes = vec![0; 64 * 48 * 2];
        session.replies.read_exact(&mut bytes).unwrap();
        bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
    };
    let both = session.send(request(2, json!([{"reply":"rgba8"},{"reply":"object_index"}])));
    let pixels = read_rgba8(&mut session, &both);
    assert_eq!(pixels.len(), 64 * 48 * 4);
    let first = ids(&both, &mut session);
    let names: std::collections::HashMap<u64, String> = both["result"]["object_index"]["object_ids"].as_array().unwrap().iter()
        .map(|entry| (entry["pass_index"].as_u64().unwrap(), entry["name"].as_str().unwrap().to_owned())).collect();
    let name_at = |ids: &[u16], x: usize, y: usize| names.get(&u64::from(ids[y * 64 + x])).cloned().unwrap_or_default();
    assert_eq!(name_at(&first, 32, 24), "ball", "{both}");
    assert_eq!(name_at(&first, 1, 1), "floor", "{both}");
    // Listed in either order, both replies reuse the installation.
    let again = session.send(request(3, json!([{"reply":"object_index"},{"reply":"rgba8"}])));
    assert_eq!(read_rgba8(&mut session, &again), pixels);
    assert_eq!(ids(&again, &mut session), first);
    assert_eq!(again["installs"], both["installs"], "{again}");
    // The IDs alone: the same picture of IDs, without pixels.
    let alone = session.send(request(4, json!({"reply":"object_index"})));
    assert!(alone["result"]["pixels"].is_null(), "{alone}");
    assert_eq!(ids(&alone, &mut session), first);
    assert_eq!(session.send(json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

/// std/camera inputs and placements shared by the view and node-camera renders.
fn view_cameras() -> [serde_json::Value; 3] {
    use serde_json::json;
    [
        json!({"translation":[0.4,1.1,3.2],"rotation":[-0.08,0.06,0.005,0.995],"lens":35,"fit":"vertical","sensor_height":24,"clip_start":0.05,"clip_end":100}),
        // Moved and zoomed: an in-place edit of the first.
        json!({"translation":[-0.6,1.4,2.8],"rotation":{"euler":[-0.2,-0.25,0]},"lens":50,"fit":"vertical","sensor_height":24,"clip_start":0.05,"clip_end":100}),
        json!({"translation":[0,1,4],"projection":"ortho","fit":"vertical","ortho_scale":2.5,"clip_start":0.05,"clip_end":100}),
    ]
}

/// The same camera as a scene node, selected by name.
fn with_camera_node(document: &serde_json::Value, view: &serde_json::Value) -> serde_json::Value {
    let mut document = document.clone();
    let mut inputs = view.as_object().unwrap().clone();
    let mut node = serde_json::json!({"type":"camera","name":"probe"});
    for key in ["translation", "rotation"] {
        if let Some(value) = inputs.remove(key) { node[key] = value; }
    }
    node["material"] = serde_json::json!({"program":"std/camera","inputs":inputs});
    document["nodes"].as_array_mut().unwrap().push(node);
    document
}

fn read_rgba8(session: &mut Session, reply: &serde_json::Value) -> Vec<u8> {
    use std::io::Read;
    assert_eq!(reply["ok"], true, "{reply}");
    let mut bytes = vec![0; reply["result"]["pixels"]["bytes"].as_u64().unwrap() as usize];
    session.replies.read_exact(&mut bytes).unwrap();
    bytes
}

/// Mean and largest absolute channel difference.
fn rgba8_difference(a: &[u8], b: &[u8]) -> (f64, u8) {
    assert_eq!(a.len(), b.len());
    let mean = a.iter().zip(b).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / a.len() as f64;
    (mean, a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0))
}

/// Multi-sample `std/path` renders accumulate beauty via parallel float32 atomics
/// and unpack packed direct guides per batch, so identical RNG exposures (and
/// progressive continuations or OIDN-filtered deliveries) can differ by a 1-LSB
/// rounding flip on occasional quantized RGBA8 channels.
fn assert_rgba8_matches(actual: &[u8], expected: &[u8], context: impl std::fmt::Display) {
    let (mean, max) = rgba8_difference(actual, expected);
    assert!(
        mean < 0.05 && max <= 2,
        "{context}: mean {mean:.4} max {max} exceeds parallel-accumulation tolerance"
    );
}

/// Same-camera repeat renders must be byte-identical for deterministic raster profiles
/// (`std/previs`, `std/final`); only multi-sample `std/path` allows parallel-accumulation
/// rounding tolerance.
fn assert_repeat_render_matches(profile: &str, actual: &[u8], expected: &[u8]) {
    if profile == "std/path" {
        assert_rgba8_matches(actual, expected, profile);
    } else {
        assert_eq!(actual, expected, "{profile}");
    }
}

#[test]
fn repeat_render_comparison_requires_exact_bytes_for_raster_profiles() {
    let reference = vec![100u8; 32];
    let mut perturbed = reference.clone();
    perturbed[0] = 101;
    assert_repeat_render_matches("std/path", &perturbed, &reference);
    for profile in ["std/previs", "std/final"] {
        assert_repeat_render_matches(profile, &reference, &reference);
        let result = std::panic::catch_unwind(|| {
            assert_repeat_render_matches(profile, &perturbed, &reference);
        });
        assert!(result.is_err(), "{profile} repeat render must reject a 1-level pixel drift");
    }
}

#[test]
fn view_renders_match_camera_nodes_and_move_without_installing() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let base = scene(140., 0.5);
    let cameras = view_cameras();
    for profile in ["std/previs", "std/final", "std/path"] {
        let render = |id: u32| json!({"id":id,"op":"render","profile":profile,"out":{"reply":"rgba8"},
            "set":{"samples":4,"seed":3,"denoise":false}});
        // References: each camera as a node of the document, selected by name.
        let mut references = Vec::new();
        let mut session = Session::start();
        for (i, camera) in cameras.iter().enumerate() {
            assert_eq!(session.open(1, &with_camera_node(&base, camera), root.path())["ok"], true);
            let mut request = render(2 + i as u32);
            request["set"]["camera"] = "probe".into();
            let reply = session.send(request);
            references.push(read_rgba8(&mut session, &reply));
        }
        assert_eq!(session.send(json!({"id":9,"op":"close"}))["ok"], true);
        assert!(session.child.wait().unwrap().success());

        let mut session = Session::start();
        assert_eq!(session.open(1, &base, root.path())["ok"], true);
        let plain = session.send(render(2));
        let authored = read_rgba8(&mut session, &plain);
        let mut replies = Vec::new();
        for (i, camera) in cameras.iter().enumerate() {
            let mut request = render(3 + i as u32);
            request["view"] = camera.clone();
            let reply = session.send(request);
            let pixels = read_rgba8(&mut session, &reply);
            let (mean, max) = rgba8_difference(&pixels, &references[i]);
            eprintln!("{profile} view {i}: reuse {} installs {} install_ms {} wall_ms {}; mean {mean:.4} max {max} against the node",
                reply["reuse"], reply["installs"], reply["timing"]["install_ms"], reply["timing"]["wall_ms"]);
            assert!(mean < 0.05 && max <= 2, "{profile} view {i}: mean {mean} max {max} against the camera node");
            assert_ne!(pixels, authored, "{profile} view {i} drew the authored camera");
            replies.push(reply);
        }
        // The first view installs once; moving and zooming it is an in-place edit; a
        // projection change installs again, as the same edit to a camera node would.
        assert_eq!(replies[0]["reuse"], "reinstalled", "{profile}: {}", replies[0]);
        assert_eq!(replies[0]["installs"], plain["installs"].as_u64().unwrap() + 1, "{profile}");
        assert_eq!(replies[1]["reuse"], "updated", "{profile}: {}", replies[1]);
        assert_eq!(replies[1]["install_reused"], true, "{profile}: {}", replies[1]);
        assert_eq!(replies[1]["installs"], replies[0]["installs"], "{profile}: {}", replies[1]);
        assert_eq!(replies[2]["reuse"], "reinstalled", "{profile}: {}", replies[2]);
        // The open document never contained the view: drawing it again needs no open.
        let again = session.send(render(7));
        assert_repeat_render_matches(profile, &read_rgba8(&mut session, &again), &authored);
        assert_eq!(again["revision"], plain["revision"], "{profile}");
        assert_eq!(session.send(json!({"id":8,"op":"close"}))["ok"], true);
        assert!(session.child.wait().unwrap().success());
    }
}

#[test]
fn view_renders_supersede_and_are_superseded_without_installing() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut document = scene(140., 0.5);
    // Two cameras and no render.camera: only a selection can render it.
    document["nodes"].as_array_mut().unwrap().push(json!({"type":"camera","name":"side","translation":[3,1,0]}));
    let [first, moved, _] = view_cameras();
    let mut session = Session::start();
    assert_eq!(session.open(1, &document, root.path())["ok"], true);
    let view = |id: u32, camera: &serde_json::Value, samples: u32| json!({"id":id,"op":"render","profile":"std/path",
        "out":{"reply":"rgba8"},"view":camera,"set":{"samples":samples,"seed":5,"denoise":false}});
    let supersede = |session: &mut Session, long: serde_json::Value, mut replacement: serde_json::Value| {
        let (target, by) = (long["id"].clone(), replacement["id"].clone());
        replacement["supersedes"] = target.clone();
        session.write(&long);
        // Let the long render start drawing before it is replaced.
        std::thread::sleep(std::time::Duration::from_millis(500));
        let sent = std::time::Instant::now();
        session.write(&replacement);
        let stopped = session.read(&target);
        eprintln!("render {target} replied {:.0} ms after its replacement was sent", sent.elapsed().as_secs_f64() * 1000.);
        assert_eq!(stopped["ok"], false, "{stopped}");
        assert_eq!(stopped["kind"], "superseded", "{stopped}");
        assert_eq!(stopped["superseded_by"], by, "{stopped}");
        let replaced = session.read(&by);
        let pixels = read_rgba8(session, &replaced);
        (replaced, pixels)
    };
    // A view render replaces a long render through a scene camera.
    let discarded = root.path().join("discarded.png");
    let (_, first_pixels) = supersede(&mut session, json!({"id":2,"op":"render","profile":"std/path","out":discarded,
        "set":{"camera":"cam","samples":4096,"denoise":false}}), view(3, &first, 1));
    assert!(!discarded.exists());
    let warm = session.send(view(4, &first, 1));
    assert_eq!(read_rgba8(&mut session, &warm), first_pixels);
    // A long view render is replaced by a moved view, in place.
    let (replaced, moved_pixels) = supersede(&mut session, view(5, &first, 4096), view(6, &moved, 1));
    assert_ne!(moved_pixels, first_pixels);
    assert_eq!(replaced["reuse"], "updated", "{replaced}");
    assert_eq!(replaced["install_reused"], true, "{replaced}");
    assert_eq!(replaced["installs"], warm["installs"], "{replaced}");
    // Moving back draws the first picture again.
    let back = session.send(view(7, &first, 1));
    assert_eq!(read_rgba8(&mut session, &back), first_pixels);
    assert_eq!(back["installs"], warm["installs"], "{back}");
    assert_eq!(session.send(json!({"id":8,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn view_progressive_exposure_matches_one_render_and_provisional_is_labelled() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let [camera, ..] = view_cameras();
    let mut session = Session::start();
    assert_eq!(session.open(1, &scene(140., 0.5), root.path())["ok"], true);
    let render = |id: u32, samples: u32| json!({"id":id,"op":"render","profile":"std/path","out":{"reply":"rgba8"},
        "view":camera,"set":{"samples":samples,"seed":17,"denoise":false}});
    let whole = session.send(render(2, 8));
    let reference = read_rgba8(&mut session, &whole);
    let mut prefix = render(3, 1);
    prefix["sample_budget"] = 8.into();
    let first = session.send(prefix);
    assert_eq!(first["result"]["samples"], 1, "{first}");
    read_rgba8(&mut session, &first);
    // The continuation inherits the view.
    let settled = session.send(json!({"id":4,"op":"render","out":{"reply":"rgba8"},"continue_from":3,"set":{"samples":7}}));
    assert_eq!(settled["result"]["samples"], 8, "{settled}");
    assert_rgba8_matches(&read_rgba8(&mut session, &settled), &reference, "view progressive continuation");
    assert_eq!(settled["installs"], whole["installs"], "{settled}");
    let mut provisional = render(5, 8);
    provisional["provisional"] = true.into();
    let early = session.send(provisional);
    assert_eq!(early["provisional"], true, "{early}");
    read_rgba8(&mut session, &early);
    assert_eq!(session.send(json!({"id":6,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn superseding_still_delivers_only_replacement_pixels_and_keeps_installation() {
    use serde_json::json;
    use std::io::Read;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::start();
    assert_eq!(session.open(1, &scene(140., 0.5), root.path())["ok"], true);
    let mut request = json!({"id":2,"op":"render","profile":"std/path","out":{"reply":"rgba8"},
        "set":{"samples":1,"denoise":false}});
    let warm = session.send(request.clone());
    assert_eq!(warm["ok"], true, "{warm}");
    let mut pixels = vec![0; 64 * 48 * 4];
    session.replies.read_exact(&mut pixels).unwrap();
    request["id"] = 3.into();
    request["set"]["samples"] = 256.into();
    let discarded = root.path().join("discarded.png");
    request["out"] = json!(discarded);
    session.write(&request);
    request["out"] = json!({"reply":"rgba8"});
    request["id"] = 4.into();
    request["supersedes"] = 3.into();
    request["set"]["samples"] = 1.into();
    session.write(&request);
    let stopped = session.read(&json!(3));
    assert_eq!(stopped["ok"], false, "{stopped}");
    assert_eq!(stopped["kind"], "superseded", "{stopped}");
    assert_eq!(stopped["superseded_by"], 4);
    assert!(!discarded.exists());
    let replacement = session.read(&json!(4));
    assert_eq!(replacement["ok"], true, "{replacement}");
    assert_eq!(replacement["installs"], warm["installs"]);
    assert_eq!(replacement["device_reused"], true);
    assert_eq!(replacement["result"]["pixels"]["bytes"], pixels.len());
    session.replies.read_exact(&mut pixels).unwrap();
    assert_eq!(session.send(json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn exr_rate_overflow_is_a_scene_error_in_worlds_and_canvases() {
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("scene.json");
    let exr = root.path().join("%06d.exr");
    let message = "EXR rate numerator exceeds i32";
    for (space, mut document) in [
        ("world", scene(140., 0.5)),
        ("canvas", json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[64,48]},"nodes":[]})),
    ] {
        document["render"]["fps"] = "3000000001/100000000".into();
        std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        let output = Command::new(binary()).arg("render").arg(&path)
            .arg("--out").arg(&exr).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(message), "{space}: {stderr}");
        let mut session = Session::start();
        let opened = session.open(1, &document, root.path());
        assert_eq!(opened["ok"], true, "{space}: {opened}");
        let refused = session.send(json!({"id":2,"op":"render","out":exr}));
        assert_eq!(session.send(json!({"id":3,"op":"close"}))["ok"], true);
        assert!(session.child.wait().unwrap().success());
        assert_eq!((output.status.code(), refused["kind"].as_str()), (Some(3), Some("scene")), "{space}: {refused}");
        assert_eq!(refused["ok"], false, "{space}: {refused}");
        assert!(refused["error"].as_str().unwrap().contains(message), "{space}: {refused}");
    }
}

#[test]
fn refused_renders_preserve_the_active_still_and_delivered_prefix() {
    use serde_json::{Value, json};
    use std::io::Read;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::start();
    let mut document = composited(["offset", "gain"]);
    document["composition"]["compositor"][0] = json!({"material":"offset","resolution":2});
    document["render"]["fps"] = 2.into();
    document["render"]["background"] = "transparent".into();
    let opened = session.open(1, &document, root.path());
    assert_eq!(opened["ok"], true, "{opened}");
    let still = |id, samples, resolution_override| {
        let mut request = json!({"id":id,"op":"render","profile":"std/path","out":{"reply":"rgba8"},
            "set":{"samples":samples,"seed":17,"denoise":false}});
        if resolution_override { request["set"]["resolution"] = json!([64,48]); }
        request
    };
    let pixels = |session: &mut Session, reply: &Value| {
        assert_eq!(reply["result"]["pixels"]["bytes"], 64*48*4, "{reply}");
        let mut bytes = vec![0; 64*48*4];
        session.replies.read_exact(&mut bytes).unwrap();
        bytes
    };
    let control = session.send(still(2, 8, true));
    let reference = pixels(&mut session, &control);
    let png = root.path().join("look.png");
    for (i, options) in render_refusals::cases(&png).into_iter().enumerate() {
        let id = 10 + 10*i;
        // Use the authored resolution for the active still, prefix and continuation
        // around the missing AOV refusal.
        let resolution_override = options["channels"] != json!(["aov:missing"]);
        let mut refusal = options;
        refusal["op"] = "render".into();
        refusal["id"] = (id+1).into();
        refusal["supersedes"] = id.into();
        session.write(&still(id, 8, resolution_override));
        session.write(&refusal);
        let active = session.read(&json!(id));
        assert_rgba8_matches(&pixels(&mut session, &active), &reference, &refusal);
        let rejected = session.read(&json!(id+1));
        assert_eq!(rejected["ok"], false, "{refusal}: {rejected}");

        let mut prefix = still(id+2, 1, resolution_override);
        prefix["sample_budget"] = 8.into();
        let delivered = session.send(prefix);
        pixels(&mut session, &delivered);
        refusal.as_object_mut().unwrap().remove("supersedes");
        refusal["id"] = (id+3).into();
        let ordinary = session.send(refusal.clone());
        assert_eq!(ordinary["kind"], rejected["kind"], "{refusal}");
        assert_eq!(ordinary["ok"], false, "{refusal}: {ordinary}");
        let expected = if refusal["set"]["resolution"] == json!([2147483648_u32,48]) {
            Some(("scene", "compositor resolution overflows"))
        } else if refusal["set"]["fps"] == r#""3000000001/100000000""# {
            if refusal["out"] == "%06d.exr" { Some(("scene", "EXR rate numerator exceeds i32")) }
            else { Some(("usage", "MP4 cannot represent fps")) }
        } else { None };
        if let Some((kind, message)) = expected {
            for reply in [&rejected, &ordinary] {
                assert_eq!(reply["kind"], kind, "{reply}");
                assert!(reply["error"].as_str().unwrap().contains(message), "{reply}");
            }
        }
        let mut continuation = still(id+4, 7, resolution_override);
        continuation["continue_from"] = (id+2).into();
        let resumed = session.send(continuation);
        assert_eq!(resumed["result"]["samples"], 8, "{refusal}: {resumed}");
        assert_eq!(resumed["revision"], control["revision"]);
        assert_eq!(resumed["installs"], control["installs"]);
        assert_rgba8_matches(&pixels(&mut session, &resumed), &reference, &refusal);
    }
    assert_eq!(session.send(json!({"id":999,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn declared_budget_prefix_and_continuation_match_one_shot() {
    verify_declared_budget(scene(140., 0.5), false);
}

#[test]
fn embedded_world_continuation_matches_one_shot() {
    let mut document = scene(140., 0.5);
    let children = document["nodes"].take();
    document["composition"] = serde_json::json!({"space":"2d","viewBox":[0,0,64,48]});
    document["nodes"] = serde_json::json!([{"name":"world","composition":{"space":"3d"},"children":children}]);
    verify_declared_budget(document, false);
}

#[test]
fn refused_mp4_preserves_the_delivered_exposure() {
    let mut document = scene(140., 0.5);
    document["composition"] = serde_json::json!({"space":"3d","compositor":[{"material":{"program":{
        "source":"struct Inputs {}; float4 composite(CompositeContext c, Inputs i) { return float4(compositor_sample(c.uv).rgb * .5, .5); }"
    }}}]});
    verify_declared_budget(document, true);
}

fn verify_declared_budget(document: serde_json::Value, refuse_mp4: bool) {
    use serde_json::json;
    use std::io::Read;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::start();
    assert_eq!(session.open(1, &document, root.path())["ok"], true);
    let render = json!({"id":2,"op":"render","profile":"std/path","out":{"reply":"rgba8"},
        "set":{"samples":8,"seed":17,"denoise":false}});
    let read = |session: &mut Session, request, expected_samples| {
        let reply = session.send(request);
        assert_eq!(reply["ok"], true, "{reply}");
        if let Some(n) = expected_samples {
            assert_eq!(reply["result"]["samples"], serde_json::Value::from(n), "{reply}");
        }
        assert_eq!(reply["result"]["pixels"]["bytes"], 64*48*4);
        let mut pixels = vec![0; 64*48*4];
        session.replies.read_exact(&mut pixels).unwrap();
        (reply, pixels)
    };
    let reported_denoise = |reply: &serde_json::Value| {
        let settings = &reply["report"]["render_settings"];
        if settings["canvas"] == true {
            settings["worlds"][0]["denoise"].clone()
        } else {
            settings["denoise"].clone()
        }
    };
    let (reference_reply, reference) = read(&mut session, render.clone(), None);
    assert_eq!(reported_denoise(&reference_reply), false, "{reference_reply}");
    let mut prefix = render.clone();
    prefix["id"] = 3.into();
    prefix["sample_budget"] = 8.into();
    prefix["set"]["samples"] = 1.into();
    let (first_reply, first) = read(&mut session, prefix.clone(), Some(1u32));
    assert_eq!(reported_denoise(&first_reply), false, "{first_reply}");
    assert_eq!(session.open(30, &json!({"version":0}), root.path())["ok"], false);
    let invalid = session.send(json!({"id":31,"op":"render","out":{"reply":"rgba8"},"set":{"denoise":42}}));
    assert_eq!(invalid["kind"], "usage", "{invalid}");
    if refuse_mp4 {
        let path = root.path().join("refused.mp4");
        let refused = session.send(json!({"id":32,"op":"render","profile":"std/previs",
            "out":path,"frame_start":0,"frame_end":0}));
        assert_eq!(refused["kind"], "usage", "{refused}");
        assert!(refused["error"].as_str().unwrap().contains("MP4 requires an opaque final image"), "{refused}");
        assert!(!path.exists());
    }
    let mut continuation = render;
    continuation["id"] = 4.into();
    continuation["continue_from"] = 3.into();
    continuation["set"]["samples"] = 7.into();
    let (settled_reply, settled) = read(&mut session, continuation.clone(), Some(8));
    assert_eq!(reported_denoise(&settled_reply), false, "{settled_reply}");
    assert!(first != reference, "first sample displayed the completed reference");
    assert_rgba8_matches(&settled, &reference, "settled RGBA8 components vs one-shot");
    // Independent filtered control using the same sample budget and 1-sample prefix.
    let mut filtered_control_request = prefix.clone();
    filtered_control_request["id"] = 39.into();
    filtered_control_request["set"]["denoise"] = true.into();
    let (filtered_control_reply, filtered_control) = read(&mut session, filtered_control_request, Some(1));
    assert_eq!(reported_denoise(&filtered_control_reply), true, "{filtered_control_reply}");
    assert_ne!(filtered_control, first, "filtered control must differ from raw prefix on this scene");
    // Ask for a filtered first picture and keep sampling the original raw exposure.
    prefix["id"] = 40.into();
    prefix["out"]["denoise"] = true.into();
    let (filtered_reply, filtered_first) = read(&mut session, prefix, Some(1));
    assert_eq!(reported_denoise(&filtered_reply), true, "{filtered_reply}");
    assert_ne!(filtered_first, first, "filtered first delivery returned raw prefix pixels");
    assert_rgba8_matches(&filtered_first, &filtered_control, "filtered first delivery must match filtered control for the same sample budget and prefix");
    continuation["id"] = 41.into();
    continuation["continue_from"] = 40.into();
    continuation["out"]["denoise"] = false.into();
    let (continued_reply, continued) = read(&mut session, continuation, Some(8));
    assert_eq!(reported_denoise(&continued_reply), false, "{continued_reply}");
    assert_rgba8_matches(&continued, &reference, "continued RGBA8 components vs one-shot");
    assert_eq!(session.send(json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn stop_after_file_publication_keeps_the_completed_frame() {
    use std::sync::Arc;
    use vork_render::shot::{Shot, StopSignal, worker::{Worker, Source}};
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    struct Published(std::path::PathBuf);
    impl StopSignal for Published {
        fn requested(&self) -> bool { self.0.exists() }
        fn superseding(&self) -> bool { true }
    }
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("published.png");
    let mut worker = Worker::new();
    worker.open(Source::Document {document:scene(140., 0.5), base:root.path()}).unwrap();
    let shot = Shot { out:vec![path.clone().into()], at:Some("0".parse().unwrap()), stop:Some(Arc::new(Published(path.clone()))),
        profile:Some(vork_scene::Profile::load("std/path").unwrap()),
        settings:[("samples".into(),1.into())].into_iter().collect(), ..Default::default() };
    let (report, _) = worker.render(shot).unwrap();
    assert!(path.is_file());
    assert_eq!(report["frames"], 1);
    assert_eq!(report["interrupted"], false);
}

#[test]
fn sample_boundary_stop_retires_the_world_on_the_same_device() {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    use vork_render::shot::{Shot, StopSignal, worker::{Worker, Source}};
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    struct AfterTwoSamples(AtomicUsize);
    impl StopSignal for AfterTwoSamples {
        fn requested(&self) -> bool { self.0.fetch_add(1, Ordering::Relaxed) >= 3 }
    }
    let root = tempfile::tempdir().unwrap();
    let mut worker = Worker::new();
    worker.open(Source::Document {document:scene(140., 0.5), base:root.path()}).unwrap();
    let signal = Arc::new(AfterTwoSamples(AtomicUsize::new(0)));
    let shot = Shot {
        stop: Some(signal.clone()), reply_pixels: Some(Default::default()), no_write: true,
        out: vec![], outputs: vec![vork_render::shot::Output::Color],
        profile: Some(vork_scene::Profile::load("std/path").unwrap()),
        settings: [("samples".into(),32.into()), ("denoise".into(),false.into())].into_iter().collect(),
        ..Default::default()
    };
    let mut replacement = shot.clone();
    replacement.stop = None;
    replacement.reply_pixels = Some(Default::default());
    let (stopped, _) = worker.render(shot).unwrap();
    assert_eq!(stopped["frames"], 0);
    assert_eq!(stopped["interrupted"], true);
    assert!(signal.0.load(Ordering::Relaxed) < 32);
    let (rendered, _) = worker.render(replacement).unwrap();
    assert_eq!(rendered["frames"], 1);
    assert_eq!(rendered["device_reused"], true);
    assert_eq!(rendered["install_reused"], true);
}

#[test]
fn fixed_stage_audit_excludes_only_authored_environment_bakes() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    use serde_json::json;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let source = root.join("authored.slang");
    std::fs::write(&source,
        "struct Inputs {}; float3 environment(EnvironmentContext ctx, Inputs inputs) { return float3(0.2, 0.3, 0.4); }").unwrap();
    std::fs::write(
        root.join("t.hdr"),
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n\x80\x60\x40\x80\x40\x60\x80\x80",
    ).unwrap();
    let mut document = scene(140., 0.5);
    document["nodes"].as_array_mut().unwrap().push(
        json!({"type":"light", "shape":"environment", "material":"world"}));
    document["programs"] = json!({"authored":{"file":"authored.slang"}});
    document["images"] = json!({"map":{"file":"t.hdr", "color_space":"Linear Rec.709"}});
    for (name, material, fixed) in [
        ("authored", json!({"program":"authored"}), false),
        ("bundled", json!({"program":"std/environment_image", "inputs":{"image":{"image":"map"}}}), true),
    ] {
        document["materials"] = json!({"world":material});
        let path = root.join(format!("{name}.json"));
        std::fs::write(&path, document.to_string()).unwrap();
        let output = Command::new(binary()).arg("render").arg(path)
            .args(["--profile", "std/previs", "--at", "0"])
            .arg("--out").arg(root.join(format!("{name}.png")))
            .env("VORK_CHECK_FIXED_STAGES", "1")
            .env("VORK_TRACE_DRIVER_CACHE", "1")
            .output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{name}: {stderr}");
        let bake = stderr.lines().any(|line| {
            line.starts_with("vork fixed stage ") && line.ends_with(": environment program bake")
        });
        assert_eq!(bake, fixed, "{name}: {stderr}");
        assert!(stderr.lines().any(|line| line.starts_with("vork driver pipeline ")
            && line.ends_with(": environment program bake")), "{name}: {stderr}");
    }
}

fn certified_medium_shutter_scene() -> serde_json::Value {
    use serde_json::json;
    let mut document = scene(140., 0.5);
    document["render"]["duration"] = json!(1);
    document["render"]["fps"] = json!(10);
    document["render"]["motion_blur"] = json!({"shutter":1,"position":"center"});
    document["programs"] = json!({"fog": {"source": "import vork; struct Inputs {}; MediumCoefficients medium(MediumContext ctx, Inputs inputs) { MediumCoefficients m = {}; m.absorption = float3(0.8 + 0.4 * ctx.position.z + 0.01 * ctx.time); return m; }"}});
    document["materials"] = json!({"fog": {"program": "fog"}});
    document["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh", "name":"fog", "geometry":{"std":"box", "size":[2,2,2]}, "materials":["fog"]}));
    document
}

#[test]
fn thin_numeric_medium_source_edit_rechecks_spatial_admission() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut document = certified_medium_shutter_scene();
    let source = |factor| format!("import vork; struct Inputs {{float density;}}; MediumCoefficients medium(MediumContext c, Inputs i) {{
        MediumCoefficients m = {{}}; m.absorption = float3(i.density * {factor}.0 * max(0.0, 1.0 + c.position.z)); return m; }}");
    document["materials"]["fog"]["inputs"] = json!({"density": 1.0});
    let mut session = Session::start();
    for (id, factor, reused) in [(1, 1, false), (3, 2, true), (5, 70, false)] {
        document["programs"]["fog"]["source"] = json!(source(factor));
        let opened = session.open(id, &document, root);
        assert_eq!(opened["ok"], true, "{opened}");
        let frame = root.join(format!("edit-{id}.png"));
        let rendered = session.send(json!({"id":id+1,"op":"render","out":frame,"profile":"std/path",
            "set":{"samples":1,"denoise":false}}));
        assert_eq!(rendered["ok"], true, "{rendered}");
        if id > 1 {
            assert_eq!(opened["_internal"]["install_count"], u32::from(!reused), "{opened}");
            if reused { assert_eq!(opened["reuse"], "updated", "{opened}"); }
        }
    }
    session.send(json!({"id":7,"op":"close"}));
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn certified_medium_shutter_admits_only_recorded_times() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let document = certified_medium_shutter_scene();
    let source = root.join("fog.json");
    std::fs::write(&source, document.to_string()).unwrap();
    let cli = Command::new(binary()).arg("render").arg(&source)
        .args(["--profile", "std/path", "--at", "1.02", "--set", "samples=1", "--set", "denoise=false", "--out"])
        .arg(root.join("boundary.png")).output().unwrap();
    assert!(cli.status.success(), "{}", String::from_utf8_lossy(&cli.stderr));

    let mut session = Session::start();
    assert_eq!(session.open(1, &document, root)["ok"], true);
    let render = |session: &mut Session, id, at, samples| session.send(json!({
        "id":id, "op":"render", "at":at, "out":root.join(format!("{id}.png")),
        "profile":"std/path", "set":{"samples":samples,"denoise":false},
    }));
    let boundary = render(&mut session, 2, 1.02, 1);
    assert_eq!(boundary["ok"], true, "{boundary}");
    assert_eq!(session.send(json!({"id":3,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn certified_medium_shutter_refusal_keeps_the_installation() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let document = certified_medium_shutter_scene();
    let mut session = Session::start();
    assert_eq!(session.open(1, &document, root)["ok"], true);
    let render = |session: &mut Session, id, at, samples| session.send(json!({
        "id":id, "op":"render", "at":at, "out":root.join(format!("{id}.png")),
        "profile":"std/path", "set":{"samples":samples,"denoise":false},
    }));
    let warm = render(&mut session, 2, 0.5, 2);
    assert_eq!(warm["ok"], true, "{warm}");
    let refused = render(&mut session, 3, 1.04, 2);
    let next = render(&mut session, 4, 0.5, 2);
    assert_eq!(refused["kind"], "usage", "{refused}");
    assert!(!root.join("3.png").exists());
    assert_eq!(next["install_reused"], true, "{next}");
    let error = refused["error"].as_str().unwrap();
    let sampled_time = error.split_once("medium time ").unwrap().1.split_whitespace().next().unwrap()
        .parse::<f32>().unwrap();
    assert!((sampled_time - 1.065).abs() < 1e-6, "{error}");

    let source = root.join("fog.json");
    std::fs::write(&source, document.to_string()).unwrap();
    let cli = Command::new(binary()).arg("render").arg(&source)
        .args(["--profile", "std/path", "--at", "1.04", "--set", "samples=2", "--set", "denoise=false", "--out"])
        .arg(root.join("refused.png")).output().unwrap();
    let stderr = String::from_utf8(cli.stderr).unwrap();
    assert_eq!(cli.status.code(), Some(2), "{stderr}");
    assert_eq!(stderr.lines().find_map(|line| line.strip_prefix("Error: ")), Some(error));
    assert_eq!(session.send(json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn certified_medium_time_refusal_matches_cli_and_keeps_the_session() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut document = scene(140., 0.5);
    document["render"]["duration"] = 12.into();
    document["programs"] = json!({"fog": {"source": "import vork; struct Inputs {}; MediumCoefficients medium(MediumContext ctx, Inputs inputs) { MediumCoefficients m = {}; m.absorption = float3(0.8 + 0.4 * ctx.position.z + 0.01 * ctx.time); return m; }"}});
    document["materials"] = json!({"fog": {"program": "fog"}});
    document["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh", "name":"fog", "geometry":{"std":"box", "size":[2,2,2]}, "materials":["fog"]}));
    let source = root.join("fog.json");
    std::fs::write(&source, document.to_string()).unwrap();
    let mut session = Session::start();
    assert_eq!(session.open(1, &document, root)["ok"], true);
    let render = |session: &mut Session, id, at, out: &Path| session.send(json!({
        "id": id, "op": "render", "out": out, "at": at, "profile": "std/path",
        "set": {"samples": 1, "denoise": false},
    }));
    let good = root.join("good.png");
    let rendered = render(&mut session, 2, 0, &good);
    assert_eq!(rendered["ok"], true, "{rendered}");

    let refused = root.join("refused.png");
    let reply = render(&mut session, 3, 16, &refused);
    let cli = Command::new(binary()).arg("render").arg(&source)
        .args(["--profile", "std/path", "--at", "16", "--set", "samples=1", "--set", "denoise=false", "--out"])
        .arg(&refused).output().unwrap();
    let stderr = String::from_utf8(cli.stderr).unwrap();
    assert_eq!(reply["kind"], "usage", "session: {reply}; CLI: {stderr}");
    assert_eq!(cli.status.code(), Some(2), "{stderr}");
    let error = reply["error"].as_str().unwrap();
    assert_eq!(stderr.lines().find_map(|line| line.strip_prefix("Error: ")), Some(error));
    assert!(error.contains("time 16") && error.contains("[0, 12]") && error.contains("render.duration"), "{error}");
    assert!(!refused.exists());

    let next = render(&mut session, 4, 1, &good);
    assert_eq!(next["ok"], true, "{next}");
    assert_eq!(next["install_reused"], true, "{next}");
    assert_eq!(session.send(json!({"id": 5, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn file_session_reports_the_work_and_writes_effective_settings_and_timings() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::{Value, json};

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let source = root.join("scene.json");
    let replacement = root.join("other.json");
    let mut document = scene(140., 0.5);
    std::fs::write(&source, document.to_string()).unwrap();
    std::fs::write(&replacement, document.to_string()).unwrap();
    let mut session = Session::start();
    let open = |session: &mut Session, id, path: &Path| session.send(json!({"id":id,"op":"open","scene":path}));
    let out = root.join("session.png");
    let render = |session: &mut Session, id| session.send(json!({
        "id":id,"op":"render","out":out,"profile":"std/previs","at":0,
        "set":{"samples":2,"denoise":false,"seed":73},
    }));
    let read = |name| serde_json::from_slice::<Value>(&std::fs::read(root.join(name)).unwrap()).unwrap();

    assert_eq!(open(&mut session, 1, &source)["ok"], true);
    let first = render(&mut session, 2);
    assert_eq!(first["ok"], true, "{first}");
    assert!(first["timing"]["install_ms"].as_f64().unwrap() > 0.);
    let settings = &read("session.png.meta.json")["render_settings"];
    assert_eq!(settings["profile"]["name"], "std/previs");
    assert_eq!(settings["samples"], 2);
    assert_eq!(settings["adaptive"], false);
    assert_eq!(settings["denoise"], false);
    assert_eq!(settings["seed"], 73);
    assert_eq!(settings, &first["report"]["render_settings"]);
    assert_eq!(first["timing"]["install_ms"], read("session.png.timings.json")["install_ms"]);
    assert_eq!(first["timing"]["first_frame_ms"], read("session.png.timings.json")["first_frame_ms"]);

    let reused = open(&mut session, 3, &source);
    assert_eq!(reused["reuse"], "reused");
    assert_eq!(reused["_internal"]["install_ms"].as_f64(), Some(0.));
    document["nodes"][0]["geometry"]["radius"] = 0.6.into();
    std::fs::write(&source, document.to_string()).unwrap();
    let reloaded = open(&mut session, 4, &source);
    assert_eq!(reloaded["reuse"], "reloaded", "{reloaded}");
    assert!(reloaded["_internal"]["install_ms"].as_f64().unwrap() > 0., "{reloaded}");
    let consumed = render(&mut session, 5);
    assert_eq!(consumed["reuse"], "reused", "{consumed}");
    assert_eq!(consumed["timing"]["install_ms"], 0);
    assert_eq!(read("session.png.timings.json")["install_ms"], 0);
    let replaced = open(&mut session, 6, &replacement);
    assert_eq!(replaced["reuse"], "replaced", "{replaced}");
    assert!(replaced["_internal"]["install_ms"].as_f64().unwrap() > 0., "{replaced}");
    assert_eq!(session.send(json!({"id":7,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn canvas_enclosure_warnings_follow_the_embedded_camera_on_each_still() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let document = json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[32,24],"duration":3},"nodes":[
            {"name":"world","composition":{"space":"3d"},"children":[
                {"type":"camera","name":"cam","translation":[0,0,4]},
                {"type":"light","name":"key","shape":"point","radius":1,"energy":100}
            ],"animation":[{"tracks":[{"path":["children","cam","translation"],
                "keys":[[0,[0,0,4]],[1,[0,0,0.5]],[2,[0,0,4]]]}]}]}
        ]});
    let source = root.path().join("canvas.json");
    std::fs::write(&source, document.to_string()).unwrap();
    let mut session = Session::start();
    assert_eq!(session.open(1, &document, root.path())["ok"], true);
    for (at, enclosed) in [(0, false), (1, true), (2, false)] {
        let fresh = Command::new(binary()).arg("render").arg(&source).args(RENDER_ARGS)
            .args(["--at", &at.to_string()]).arg("--out").arg(root.path().join("fresh.png"))
            .output().unwrap();
        let stderr = String::from_utf8_lossy(&fresh.stderr);
        assert!(fresh.status.success(), "{stderr}");
        let kept = session.send(json!({"id":at+2,"op":"render","out":root.path().join("kept.png"),
            "at":at,"profile":RENDER_ARGS[1],"set":{"samples":1,"denoise":false}}));
        assert_eq!(kept["ok"], true, "{kept}");
        assert_eq!(kept["install_reused"], at != 0, "{kept}");
        let warnings = kept["result"]["warnings"].as_array().unwrap();
        assert_eq!(stderr.contains("encloses camera \"cam\""), enclosed, "fresh at {at}: {stderr}");
        assert_eq!(warnings.iter().filter(|w| w["code"] == "light_encloses_scene").count(),
            usize::from(enclosed), "retained at {at}: {kept}");
    }
    assert_eq!(session.send(json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn check_warns_about_enclosing_spherical_lights_but_not_area_lights() {
    use serde_json::json;

    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("enclosing.json");
    let mut document = scene(200., 0.3);
    document["nodes"][1]["geometry"]["size"] = json!([4, 4]);
    document["nodes"][3]["translation"] = json!([0, 2.5, 4]);
    for (light, subject) in [
        (json!({"shape":"point","radius":0.5}), None),
        (json!({"shape":"point","radius":3}), Some("scene bounds")),
        (json!({"shape":"spot","radius":6}), Some("camera")),
        (json!({"shape":"rectangle","size":12}), None),
    ] {
        let mut light = light;
        light["type"] = "light".into();
        light["name"] = "key".into();
        light["energy"] = 200.into();
        light["translation"] = json!([1, 2, 1]);
        document["nodes"][2] = light;
        std::fs::write(&source, document.to_string()).unwrap();
        let output = Command::new(binary()).arg("check").arg(&source).args(["--profile", "std/path"]).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        match subject {
            Some(subject) => {
                let warning = stderr.lines().find(|line| line.contains("usually a unit error")).expect(&stderr);
                let radius = &document["nodes"][2]["radius"];
                assert!(warning.contains(&format!("light \"key\" has radius {radius} m")), "{warning}");
                assert!(warning.contains(subject) && warning.contains("distance"), "{warning}");
            }
            None => assert!(!stderr.contains("usually a unit error"), "{stderr}"),
        }
    }
}

#[test]
fn published_fbx_uses_the_opened_texture_after_rejected_edit() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("paint.fbx"), include_bytes!("fixtures/ask-asset/paint.fbx")).unwrap();
    let tex = root.join("paint.png");
    std::fs::write(&tex, include_bytes!("fixtures/ask-asset/paint.png")).unwrap();
    let scene = json!({"version":2,"render":{"resolution":[128,96]},"nodes":[
        {"type":"asset","name":"panels","file":"paint.fbx"},
        {"type":"camera","name":"camera","translation":[0,0,3],"material":{"program":"std/camera"}},
        {"type":"light","name":"sun","shape":"sun","energy":2}
    ]});
    let mut worker = Session::start();
    let reply = worker.open(1, &scene, root);
    assert_eq!(reply["ok"], true, "{reply}");
    let ask = |worker: &mut Session, id| {
        let reply = worker.send(json!({"id":id,"op":"ask","questions":[{"asset":"paint.fbx","read":"info"}]}));
        assert_eq!(reply["ok"], true, "{reply}");
        assert!(reply["answers"][0]["materials"].as_array().unwrap().iter().any(|m| m["has_textures"] == true));
    };
    ask(&mut worker, 2);
    worker.render(3, &root.join("original.png"));
    std::fs::write(&tex, b"broken replacement").unwrap();
    assert_eq!(worker.open(4, &json!({"version":0}), root)["ok"], false);
    ask(&mut worker, 5);
    worker.render(6, &root.join("replay.png"));
    let redness = |name: &str| {
        let pixels = Command::new("ffmpeg").args(["-v","error","-i"]).arg(root.join(name))
            .args(["-f","rawvideo","-pix_fmt","rgb24","-"]).output().unwrap();
        assert!(pixels.status.success());
        pixels.stdout.chunks_exact(3).filter(|p| i32::from(p[0]) > i32::from(p[1]) + 40).count()
    };
    let original = redness("original.png");
    assert!(original > 50);
    assert!(redness("replay.png").abs_diff(original) <= original / 20);
    worker.send(json!({"id":7,"op":"close"}));
    assert!(worker.child.wait().unwrap().success());
}

#[test]
fn pane_surface_tracks_aggregate_sun_power_and_evaluated_opacity() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    use serde_json::json;
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let mut reference = None;
    for (case, transmission, roughness, opacity, cutoff) in [
        ("opaque", 0., 0., 1., -1.), ("rough", 1., 0.4, 1., -1.),
        ("solid", 1., 0., 1., -1.), ("masked", 1., 0., 0.75, 0.5),
    ] {
        let pane = transmission == 1. && roughness == 0.;
        // Camera below the slab sees a diffuse receiver lit only by a delta sun.
        // Off-axis opaque/rough solids keep the directly lit receiver visible.
        let mut doc = json!({"version":2,"render":{"resolution":[24,24]},
            "materials":{"floor":{"inputs":{"base_color":[0.001,0.001,0.001],"specular_weight":0.0}},
                "glass":{"inputs":{"transmission_weight":transmission,"specular_roughness":roughness,
                    "specular_ior":1.5,"geometry_opacity":opacity,"alpha_cutoff":cutoff}}},
            "nodes":[
                {"type":"mesh","name":"floor","geometry":{"std":"box","size":[6,0.02,6]},
                    "materials":["floor"],"translation":[0,-0.01,0]},
                {"type":"camera","translation":[0,0.95,0.001],"target":[0,0,0]},
                {"type":"mesh","name":"slab","geometry":{"std":"box","size":[20,0.02,20]},
                    "materials":["glass"],"translation":[if pane {0} else {40},1,0]},
                {"type":"light","shape":"environment","energy":0}
            ]});
        for name in ["a", "b"] {
            doc["nodes"].as_array_mut().unwrap().push(json!({"type":"light","name":name,"shape":"sun",
                "energy":0,"angle":0,"rotation":[-0.70710678,0,0,0.70710678]}));
        }
        let mut session = Session::start();
        for (step, (a, b)) in [(0,0), (3,0), (0,3), (0,0)].into_iter().enumerate() {
            doc["nodes"][4]["energy"] = a.into();
            doc["nodes"][5]["energy"] = b.into();
            let opened = session.open(1, &doc, root);
            assert_eq!(opened["ok"], true, "{opened}");
            let name = format!("{case}-{step}");
            let samples = if pane && a + b > 0 { 64 } else { 4 };
            let render = session.send(json!({"id":2,"op":"render","profile":"std/path","at":0,
                "out":root.join(format!("{name}-%06d.exr")),
                "set":{"samples":samples,"denoise":false,"seed":if case == "masked" {81} else {73}}}));
            assert_eq!(render["ok"], true, "{render}");
            let expected = if pane { [1,2,2,3][step] } else { 1 };
            assert_eq!(render["installs"], expected, "{name}");
            let rgb = read_session_exr(root, &name, 24*24);
            let mean = rgb.iter().sum::<f32>() / rgb.len() as f32;
            if a+b == 0 {
                assert!(mean.abs() < 1e-8, "{name}: {mean}");
            } else {
                assert!(mean > 1e-5, "{name}: {mean}");
                if case == "solid" { reference = Some(mean); }
                if case == "masked" {
                    let ratio = mean / reference.unwrap();
                    assert!((ratio-1.).abs() < 0.03, "{name}: masked/solid {ratio}");
                }
            }
        }
        session.send(json!({"id":3,"op":"close"}));
        assert!(session.child.wait().unwrap().success());
    }
}

// The Vulkan setup audit records the digest of each fixed Surface raygen.
#[cfg(target_os = "linux")]
fn check_surface_response_edit(weight: &str) {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let mut document = scene(140., 0.5);
    document["materials"] = serde_json::json!({"paint":{"inputs":{"base_metalness":0.3}}});
    document["nodes"][0]["materials"] = serde_json::json!(["paint"]);
    let start = |label: &str| {
        let log = root.join(format!("{label}.log"));
        let mut command = Command::new(binary());
        command.env("VORK_CHECK_FIXED_STAGES", "1")
            .stderr(std::fs::File::create(&log).unwrap());
        (Session::command(command), log)
    };
    let render = |session: &mut Session, doc: &serde_json::Value| {
        let opened = session.open(1, doc, root);
        assert_eq!(opened["ok"], true, "{opened}");
        let reply = session.send(serde_json::json!({"id":2,"op":"render","at":0,"profile":"std/path",
            "set":{"samples":1,"denoise":false},"out":root.join("frame.png")}));
        assert_eq!(reply["ok"], true, "{reply}");
        reply["installs"].as_u64().unwrap()
    };
    let digest = |log: &Path| {
        let text = std::fs::read_to_string(log).unwrap();
        text.lines().filter_map(|line| line.split_once(": path stage 0 ("))
            .last().and_then(|(_, tail)| tail.strip_suffix(')')).expect("fixed Surface digest").to_owned()
    };
    let close = |mut session: Session| {
        session.send(serde_json::json!({"id":3,"op":"close"}));
        assert!(session.child.wait().unwrap().success());
    };
    // The fixed-stage audit reads prepared shader inputs. Prime the fixtures
    // with ordinary sessions so this test also works with a plain setup cache.
    let mut prime = Session::start();
    render(&mut prime, &document);
    let mut layered_doc = document.clone();
    layered_doc["materials"]["paint"]["inputs"][weight] = 0.5.into();
    render(&mut prime, &layered_doc);
    close(prime);
    let (mut editing, log) = start("editing");
    assert_eq!(render(&mut editing, &document), 1);
    let narrow = digest(&log);
    document["materials"]["paint"]["inputs"]["base_metalness"] = 0.6.into();
    assert_eq!(render(&mut editing, &document), 1);
    document["materials"]["paint"]["inputs"][weight] = 0.5.into();
    assert_eq!(render(&mut editing, &document), 2);
    let widened = digest(&log);
    close(editing);
    assert_ne!(narrow, widened, "{weight} must widen Surface");
    let (mut fresh, fresh_log) = start("fresh");
    render(&mut fresh, &document);
    assert_eq!(digest(&fresh_log), widened);
    close(fresh);
}

#[cfg(target_os = "linux")]
mod surface_response_edits {
    #[test] fn coat() { super::check_surface_response_edit("coat_weight"); }
    #[test] fn fuzz() { super::check_surface_response_edit("fuzz_weight"); }
    #[test] fn transmission() { super::check_surface_response_edit("transmission_weight"); }
    #[test] fn subsurface() { super::check_surface_response_edit("subsurface_weight"); }
    #[test] fn film() { super::check_surface_response_edit("thin_film_weight"); }
}

#[test]
fn session_ask_answers_rays_and_node_extras_from_the_open_revision() {
    use serde_json::json;
    let document = json!({"version":2,"nodes":[
        {"type":"mesh","name":"block","geometry":{"std":"box","size":[2,2,2]},"extras":{"vp_id":"obj_block"}},
        {"type":"camera","name":"cam","translation":[0,0,5]}]});
    let questions = json!([{"ray":{"origin":[0.5,0.5,5],"direction":[0,0,-1]}}, {"field":"nodes.block.extras.vp_id"}]);
    let mut session = Session::start();
    assert_eq!(session.send(json!({"id":1,"op":"open","document":document}))["ok"], true);
    let reply = session.send(json!({"id":2,"op":"ask","questions":questions}));
    assert_eq!(reply["answers"], json!([{"node":"block","point":[0.5,0.5,1.0],"normal":[0.0,0.0,1.0],"distance":4.0},"obj_block"]), "{reply}");
    let mut moved = document.clone();
    moved["nodes"][0]["translation"] = json!([0,0,-1]);
    moved["nodes"][0]["extras"]["vp_id"] = json!("obj_moved");
    assert_eq!(session.send(json!({"id":3,"op":"open","document":moved}))["ok"], true);
    let reply = session.send(json!({"id":4,"op":"ask","questions":questions}));
    assert_eq!(reply["revision"], 2, "{reply}");
    assert_eq!(reply["answers"], json!([{"node":"block","point":[0.5,0.5,0.0],"normal":[0.0,0.0,1.0],"distance":5.0},"obj_moved"]), "{reply}");
    assert_eq!(session.send(json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn session_ask_reads_canvas_world_nodes_from_the_open_revision() {
    use serde_json::json;
    let mut document = json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[320,240]},
        "nodes":[{"name":"world","composition":{"space":"3d"},"children":[
            {"type":"mesh","name":"block","geometry":{"std":"box","size":[2,2,2]}},
            {"type":"camera","name":"cam","translation":[0,0,5]}
        ]}]});
    let mut command = Command::new(binary());
    command.env("VORK_GPU", "no-such-device");
    let mut session = Session::command(command);
    let ask = |session: &mut Session, id| session.send(json!({"id":id,"op":"ask","questions":[
        {"node":"block","read":"transform"},{"node":"block","read":"screen"}
    ]}));
    assert_eq!(session.send(json!({"id":1,"op":"open","document":document}))["ok"], true);
    let first = ask(&mut session, 2);
    assert_eq!(first["ok"], true, "{first}");
    assert_eq!(first["answers"][0][12], 0.0);
    document["nodes"][0]["children"][0]["translation"] = json!([1,0,0]);
    assert_eq!(session.send(json!({"id":3,"op":"open","document":document}))["ok"], true);
    let second = ask(&mut session, 4);
    assert_eq!(second["revision"], 2, "{second}");
    assert_eq!(second["answers"][0][12], 1.0);
    assert!(second["answers"][1]["box"][0].as_i64().unwrap() > first["answers"][1]["box"][0].as_i64().unwrap());
    assert_eq!(session.send(json!({"id":5,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn extras_edits_keep_the_installation_and_name_their_paths() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("SKIP GPU session test: set VORK_GPU_TESTS=1 on a supported GPU");
        return;
    }
    use serde_json::json;
    let root = std::env::temp_dir().join(format!("vork-session-extras-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut base = scene(140., 0.5);
    base["nodes"][0]["extras"] = json!({"vp_id":"obj_a"});
    let mut session = Session::start();
    assert_eq!(session.open(1, &base, &root)["ok"], true);
    let first = session.render(2, &root.join("e0.png"));
    assert_eq!(first["installs"], 1, "{first}");

    // Only tool data changed: nothing is prepared, written or installed.
    let mut tagged = base.clone();
    tagged["nodes"][0]["extras"]["vp_id"] = json!("obj_b");
    tagged["nodes"][1]["extras"] = json!({"vp_id":"obj_floor"});
    let reply = session.open(3, &tagged, &root);
    assert_eq!(reply["_internal"]["install_count"], 0, "{reply}");
    assert_open(reply, json!({"id": 3, "ok": true, "revision": 2, "reuse": "reused",
        "changed": [["nodes", "ball", "extras", "vp_id"], ["nodes", "floor", "extras"]]}));
    let again = session.render(4, &root.join("e1.png"));
    assert_eq!((&again["reuse"], &again["installs"], &again["install_reused"], &again["device_reused"]),
        (&json!("reused"), &json!(1), &json!(true), &json!(true)), "{again}");
    assert_eq!(std::fs::read(root.join("e1.png")).unwrap(), std::fs::read(root.join("e0.png")).unwrap());

    // Beside a value edit, extras do not stop the in-place update.
    let mut dimmer = tagged.clone();
    dimmer["nodes"][2]["energy"] = json!(60.);
    dimmer["nodes"][0]["extras"]["note"] = json!("dim");
    let reply = session.open(5, &dimmer, &root);
    assert_open(reply, json!({"id": 5, "ok": true, "revision": 3, "reuse": "updated",
        "changed": [["nodes", "ball", "extras", "note"], ["nodes", "key", "energy"]]}));
    let updated = session.render(6, &root.join("e2.png"));
    assert_eq!((&updated["reuse"], &updated["installs"]), (&json!("reused"), &json!(1)), "{updated}");
    let answers = session.send(json!({"id":7,"op":"ask","questions":[{"field":"nodes.ball.extras"}]}));
    assert_eq!(answers["answers"], json!([{"vp_id":"obj_b","note":"dim"}]), "{answers}");
    assert_eq!(session.send(json!({"id":8,"op":"close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn opted_in_open_streams_progress_before_its_failure() {
    use serde_json::json;
    let mut session = Session::start();
    let hello = session.send(json!({"op":"hello","id":1}));
    assert!(hello["features"].as_array().unwrap().contains(&json!("progress")));
    session.write(&json!({"op":"open","id":2,"progress":true}));
    let mut previous = None;
    loop {
        let record = session.read(&json!(2));
        if record.get("ok").is_some() {
            assert_eq!(record["ok"], false);
            assert!(previous.is_some());
            break;
        }
        assert_eq!(record["event"], "progress");
        let counts = ["elapsed_ms","jobs_done","jobs_total","pipelines_done","pipelines_total"]
            .map(|key| record[key].as_u64().unwrap());
        assert!(counts[1] <= counts[2] && counts[3] <= counts[4]);
        if let Some(prior) = previous {
            assert!(counts.into_iter().zip(prior).all(|(current, old)| current >= old));
        }
        previous = Some(counts);
    }
    assert_eq!(session.send(json!({"op":"close","id":3}))["ok"], true);
}

#[test]
fn progress_opt_in_applies_only_to_its_request() {
    use serde_json::json;
    let mut session = Session::start();
    session.write(&json!({"op":"open","id":1,"progress":true}));
    session.write(&json!({"op":"open","id":2}));
    let first = session.read(&json!(1));
    assert_eq!(first["event"], "progress");
    loop {
        let record = session.read(&json!(1));
        if record.get("ok").is_some() {
            assert_eq!(record["ok"], false);
            break;
        }
        assert_eq!(record["event"], "progress");
    }
    assert_eq!(session.read(&json!(2))["ok"], false);
}

#[test]
fn clip_facts_follow_the_open_revision_and_exact_export_clock() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let mut session = Session::start();
    for (space, fps, duration, count, step) in [
        ("3d", json!(7), json!(0.7142857142857143), 5, "1/7"),
        ("2d", json!("24000/1001"), json!("1001/12000"), 2, "1001/24000"),
        ("3d", json!("30000/1001"), json!("1/10"), 3, "1001/30000"),
    ] {
        let document = json!({"version":2,"composition":{"space":space},
            "render":{"resolution":[32,32],"duration":duration,"fps":fps},
            "nodes":if space == "3d" { json!([{"type":"camera"}]) } else { json!([]) }});
        let opened = session.open(1, &document, dir.path());
        assert_eq!(opened["ok"], true, "{opened}");
        let reply = session.send(json!({"id":2,"op":"ask","questions":[{"clip":"info"}]}));
        assert_eq!(reply["revision"], opened["revision"], "{reply}");
        let facts = &reply["answers"][0];
        assert_eq!(facts["frame_count"], count, "{reply}");
        assert_eq!(facts["first_frame"], 0);
        assert_eq!(facts["last_frame"], count - 1);
        assert_eq!(facts["frame_duration"], step);
    }
}

#[test]
#[ignore = "renders a sequence; requires a supported GPU"]
fn clip_facts_match_the_written_sequence() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let document = json!({"version":2,"render":{"resolution":[32,32],"duration":"1/10",
        "fps":"30000/1001"},"nodes":[{"type":"camera"}]});
    let mut session = Session::start();
    assert_eq!(session.open(1, &document, dir.path())["ok"], true);
    let reply = session.send(json!({"id":2,"op":"ask","questions":[{"clip":"info"}]}));
    let facts = &reply["answers"][0];
    let frames = dir.path().join("frames");
    let rendered = session.send(json!({"id":3,"op":"render","out":frames,"profile":"std/previs"}));
    assert_eq!(rendered["ok"], true, "{rendered}");
    assert_eq!(rendered["result"]["frames"], facts["frame_count"]);
    let mut names: Vec<_> = std::fs::read_dir(frames).unwrap().map(|entry| entry.unwrap().file_name())
        .filter_map(|name| name.into_string().ok()).filter(|name| name.ends_with(".png")).collect();
    names.sort();
    assert_eq!(names, ["000000.png", "000001.png", "000002.png"]);
}

#[test]
fn scene_camera_view_round_trips_an_unnamed_tracking_camera() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut document = scene(140., 0.5);
    let camera = document["nodes"].as_array_mut().unwrap().pop().unwrap();
    let mut camera = camera.as_object().unwrap().clone();
    camera.remove("name");
    camera.insert("target".into(), json!("ball"));
    document["nodes"].as_array_mut().unwrap().push(json!({"type":"node","name":"rig","children":[camera]}));
    document["animation"] = json!([{"tracks":[{"path":["nodes","rig","translation"],
        "keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}]);
    let mut session = Session::start();
    let opened = session.open(1, &document, root.path());
    assert_eq!(opened["ok"], true, "{opened}");
    for at in [0., 0.5] {
        let answer = session.send(json!({"op":"ask","questions":[
            {"view":"camera","at":at},
            {"view":"camera","read":"target","at":at}
        ]}));
        assert_eq!(answer["ok"], true, "{answer}");
        let view = &answer["answers"][0];
        assert!(view.get("target").is_none(), "view stays 1:1 with render.view: {view}");
        assert_eq!(answer["answers"][1], json!([0.0, 0.5, 0.0]));
        assert_eq!(view["fit"], "auto");
        let mut render = json!({"op":"render","at":at,"profile":"std/previs","out":{"reply":"rgba8"}});
        let reference = session.send(render.clone());
        let expected = read_rgba8(&mut session, &reference);
        render["view"] = view.clone();
        let actual = session.send(render);
        assert_eq!(read_rgba8(&mut session, &actual), expected);
    }
}

#[test]
fn progressive_exposure_with_call_overrides_and_per_step_denoise() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut document = scene(140., 0.5);
    document["render"]["duration"] = 2.into();
    document["render"]["fps"] = 24.into();
    document["nodes"].as_array_mut().unwrap().push(json!({
        "type": "camera", "name": "side", "translation": [2.8, 1.4, 2.0], "target": "ball"
    }));
    let mut session = Session::start();
    assert_eq!(session.open(1, &document, root.path())["ok"], true);

    let read_size = |session: &mut Session, reply: &serde_json::Value, width: u64, height: u64| {
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["pixels"]["width"], width, "{reply}");
        assert_eq!(reply["result"]["pixels"]["height"], height, "{reply}");
        assert_eq!(reply["result"]["pixels"]["bytes"], width * height * 4, "{reply}");
        read_rgba8(session, reply)
    };
    let has_oidn = |reply: &serde_json::Value| {
        !reply["result"]["warnings"].to_string().contains("denoiser_unavailable")
    };

    let cam_reply = session.send(json!({
        "id": 2, "op": "render", "profile": "std/path", "at": 0.5, "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "fps": 30, "camera": "cam", "samples": 8, "seed": 17, "denoise": false}
    }));
    let cam_ref = read_size(&mut session, &cam_reply, 48, 32);

    let side_reply = session.send(json!({
        "id": 3, "op": "render", "profile": "std/path", "at": 0.5, "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "fps": 30, "camera": "side", "samples": 8, "seed": 17, "denoise": false}
    }));
    let side_ref = read_size(&mut session, &side_reply, 48, 32);
    assert_ne!(side_ref, cam_ref, "set.camera override did not select the side camera");

    let filtered_reply = session.send(json!({
        "id": 4, "op": "render", "profile": "std/path", "at": 0.5, "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "fps": 30, "camera": "side", "samples": 8, "seed": 17, "denoise": true}
    }));
    let filtered_ref = read_size(&mut session, &filtered_reply, 48, 32);
    assert!(has_oidn(&filtered_reply), "expected OIDN denoiser to be available: {filtered_reply}");
    assert_eq!(filtered_reply["report"]["render_settings"]["denoise"], true, "{filtered_reply}");
    assert_ne!(filtered_ref, side_ref, "expected filtered reference to differ from raw");

    let filtered4_reply = session.send(json!({
        "id": 5, "op": "render", "profile": "std/path", "at": 0.5, "sample_budget": 8,
        "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "fps": 30, "camera": "side", "samples": 4, "seed": 17, "denoise": true}
    }));
    assert_eq!(filtered4_reply["result"]["samples"], 4, "{filtered4_reply}");
    assert_eq!(filtered4_reply["report"]["render_settings"]["denoise"], true, "{filtered4_reply}");
    let filtered4_ref = read_size(&mut session, &filtered4_reply, 48, 32);

    // Default std/path progressive exposure with resolution, fps and camera overrides
    // plus per-delivery denoise toggling (raw -> denoised -> raw).
    let step1 = session.send(json!({
        "id": 10, "op": "render", "profile": "std/path", "at": 0.5, "sample_budget": 8,
        "out": {"reply": "rgba8", "denoise": false},
        "set": {"resolution": [48, 32], "fps": 30, "camera": "side", "samples": 2, "seed": 17}
    }));
    assert_eq!(step1["result"]["samples"], 2, "{step1}");
    assert_eq!(step1["report"]["render_settings"]["denoise"], false, "{step1}");
    let raw2 = read_size(&mut session, &step1, 48, 32);
    assert_ne!(raw2, side_ref);

    // Continuation inherits resolution, fps, camera and seed.
    let step2 = session.send(json!({
        "id": 11, "op": "render", "continue_from": 10,
        "out": {"reply": "rgba8", "denoise": true},
        "set": {"samples": 2}
    }));
    assert_eq!(step2["result"]["samples"], 4, "{step2}");
    assert_eq!(step2["install_reused"], true, "{step2}");
    assert_eq!(step2["report"]["render_settings"]["denoise"], true, "{step2}");
    let step2_pixels = read_size(&mut session, &step2, 48, 32);
    assert_rgba8_matches(&step2_pixels, &filtered4_ref, "filtered continuation step must match 4/8 filtered control");

    // Continuation repeats resolution, fps, camera and seed explicitly and delivers raw 8 spp.
    let step3 = session.send(json!({
        "id": 12, "op": "render", "profile": "std/path", "at": 0.5, "continue_from": 11,
        "out": {"reply": "rgba8", "denoise": false},
        "set": {"resolution": [48, 32], "fps": 30, "camera": "side", "samples": 4, "seed": 17}
    }));
    assert_eq!(step3["result"]["samples"], 8, "{step3}");
    assert_eq!(step3["install_reused"], true, "{step3}");
    assert_eq!(step3["report"]["render_settings"]["denoise"], false, "{step3}");
    assert_rgba8_matches(&read_size(&mut session, &step3, 48, 32), &side_ref, "raw 8/8 continuation must match raw reference");

    // Raw-first (initial set.denoise=false, omitted out.denoise) then filtered continuation
    // must accumulate guides from sample zero, reuse the installation, and match the single
    // filtered reference (#5832).
    let raw_first = session.send(json!({
        "id": 20, "op": "render", "profile": "std/path", "at": 0.5, "sample_budget": 8,
        "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "fps": 30, "camera": "side", "samples": 4, "seed": 17, "denoise": false}
    }));
    assert_eq!(raw_first["result"]["samples"], 4, "{raw_first}");
    assert_eq!(raw_first["report"]["render_settings"]["denoise"], false, "{raw_first}");
    assert_eq!(raw_first["install_reused"], true, "{raw_first}");
    let raw4 = read_size(&mut session, &raw_first, 48, 32);
    assert_ne!(filtered4_ref, raw4, "expected 4/8 filtered control to differ from 4/8 raw prefix");

    let filtered_after_raw = session.send(json!({
        "id": 21, "op": "render", "continue_from": 20,
        "out": {"reply": "rgba8", "denoise": true},
        "set": {"samples": 4}
    }));
    assert_eq!(filtered_after_raw["result"]["samples"], 8, "{filtered_after_raw}");
    assert_eq!(filtered_after_raw["install_reused"], true, "{filtered_after_raw}");
    let filtered_pixels = read_size(&mut session, &filtered_after_raw, 48, 32);
    assert_eq!(filtered_after_raw["report"]["render_settings"]["denoise"], true, "{filtered_after_raw}");
    assert_rgba8_matches(&filtered_pixels, &filtered_ref, "raw-first then filtered continuation must match single filtered reference");

    // Filtered-first (initial set.denoise=false, out.denoise=true) then raw continuation
    // matches the single raw reference and reuses the installation.
    let filtered_first = session.send(json!({
        "id": 30, "op": "render", "profile": "std/path", "at": 0.5, "sample_budget": 8,
        "out": {"reply": "rgba8", "denoise": true},
        "set": {"resolution": [48, 32], "fps": 30, "camera": "side", "samples": 4, "seed": 17, "denoise": false}
    }));
    assert_eq!(filtered_first["result"]["samples"], 4, "{filtered_first}");
    assert_eq!(filtered_first["install_reused"], true, "{filtered_first}");
    assert_eq!(filtered_first["report"]["render_settings"]["denoise"], true, "{filtered_first}");
    let filtered_first_pixels = read_size(&mut session, &filtered_first, 48, 32);
    assert_ne!(filtered_first_pixels, raw4, "filtered-first delivery returned raw prefix pixels");
    assert_rgba8_matches(&filtered_first_pixels, &filtered4_ref, "filtered-first delivery must match 4/8 filtered control");

    let raw_after_filtered = session.send(json!({
        "id": 31, "op": "render", "continue_from": 30,
        "out": {"reply": "rgba8", "denoise": false},
        "set": {"samples": 4}
    }));
    assert_eq!(raw_after_filtered["result"]["samples"], 8, "{raw_after_filtered}");
    assert_eq!(raw_after_filtered["install_reused"], true, "{raw_after_filtered}");
    assert_eq!(raw_after_filtered["report"]["render_settings"]["denoise"], false, "{raw_after_filtered}");
    assert_rgba8_matches(&read_size(&mut session, &raw_after_filtered, 48, 32), &side_ref, "raw continuation after filtered-first must match raw reference");

    assert_eq!(session.send(json!({"id": 32, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn viewer_session_sequence_delivers_live_and_progressive_renders() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut document = scene(140., 0.5);
    document["render"]["resolution"] = json!([128, 72]);
    document["render"]["duration"] = 2.into();
    document["render"]["fps"] = 24.into();
    let scene_path = root.path().join("scene.json");
    std::fs::write(&scene_path, serde_json::to_vec(&document).unwrap()).unwrap();

    let mut session = Session::start();
    // 1. hello
    let greeting = session.send(json!({"id": 1, "op": "hello"}));
    assert_eq!(greeting["ok"], true, "{greeting}");
    assert_eq!(greeting["protocol"], 1, "{greeting}");
    let features = greeting["features"].as_array().expect("hello features");
    for feature in ["rgba8", "supersedes", "progressive", "view", "clip"] {
        assert!(features.iter().any(|item| item == feature), "missing {feature}: {greeting}");
    }

    // 2. open scene by path
    let opened = session.send(json!({"id": 2, "op": "open", "scene": scene_path}));
    assert_eq!(opened["ok"], true, "{opened}");
    assert_eq!(opened["revision"], 1, "{opened}");

    // 3. ask clip facts
    let asked = session.send(json!({"id": 3, "op": "ask", "questions": [{"clip": "info"}]}));
    assert_eq!(asked["ok"], true, "{asked}");
    let clip = &asked["answers"][0];
    assert_eq!(clip["frame_count"], 48, "{asked}");
    assert_eq!(clip["first_frame"], 0, "{asked}");
    assert_eq!(clip["last_frame"], 47, "{asked}");
    assert_eq!(clip["fps"], 24, "{asked}");
    assert_eq!(clip["frame_duration"], "1/24", "{asked}");
    assert_eq!(clip["resolution"], json!([128, 72]), "{asked}");

    let read_size = |session: &mut Session, reply: &serde_json::Value, width: u64, height: u64| {
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["pixels"]["width"], width, "{reply}");
        assert_eq!(reply["result"]["pixels"]["height"], height, "{reply}");
        assert_eq!(reply["result"]["pixels"]["bytes"], width * height * 4, "{reply}");
        read_rgba8(session, reply)
    };

    // 4. live viewport-style raster frames with set.resolution
    let live1 = session.send(json!({
        "id": 4, "op": "render", "out": {"reply": "rgba8"}, "at": 0,
        "profile": "std/previs", "set": {"resolution": [64, 36]}
    }));
    read_size(&mut session, &live1, 64, 36);
    let live2 = session.send(json!({
        "id": 5, "op": "render", "out": {"reply": "rgba8"}, "at": "1/24",
        "profile": "std/previs", "set": {"resolution": [64, 36]}
    }));
    assert_eq!(live2["install_reused"], true, "{live2}");
    read_size(&mut session, &live2, 64, 36);

    // 5. Rendered progressive exposure 8 / 16 / 32 / 64 with set.resolution and denoise on a step
    let step8 = session.send(json!({
        "id": 10, "op": "render", "out": {"reply": "rgba8", "denoise": false}, "at": 0,
        "profile": "std/path", "set": {"resolution": [64, 36], "samples": 8, "seed": 17},
        "sample_budget": 64
    }));
    assert_eq!(step8["result"]["samples"], 8, "{step8}");
    assert_eq!(step8["report"]["render_settings"]["denoise"], false, "{step8}");
    read_size(&mut session, &step8, 64, 36);

    let step16 = session.send(json!({
        "id": 11, "op": "render", "out": {"reply": "rgba8", "denoise": false}, "at": 0,
        "profile": "std/path", "set": {"resolution": [64, 36], "samples": 8, "seed": 17},
        "continue_from": 10
    }));
    assert_eq!(step16["result"]["samples"], 16, "{step16}");
    assert_eq!(step16["install_reused"], true, "{step16}");
    assert_eq!(step16["report"]["render_settings"]["denoise"], false, "{step16}");
    read_size(&mut session, &step16, 64, 36);

    let step32 = session.send(json!({
        "id": 12, "op": "render", "out": {"reply": "rgba8", "denoise": false}, "at": 0,
        "profile": "std/path", "set": {"resolution": [64, 36], "samples": 16, "seed": 17},
        "continue_from": 11
    }));
    assert_eq!(step32["result"]["samples"], 32, "{step32}");
    assert_eq!(step32["install_reused"], true, "{step32}");
    assert_eq!(step32["report"]["render_settings"]["denoise"], false, "{step32}");
    read_size(&mut session, &step32, 64, 36);

    let step64 = session.send(json!({
        "id": 13, "op": "render", "out": {"reply": "rgba8", "denoise": true}, "at": 0,
        "profile": "std/path", "set": {"resolution": [64, 36], "samples": 32, "seed": 17},
        "continue_from": 12
    }));
    assert_eq!(step64["result"]["samples"], 64, "{step64}");
    assert_eq!(step64["install_reused"], true, "{step64}");
    if !step64["result"]["warnings"].to_string().contains("denoiser_unavailable") {
        assert_eq!(step64["report"]["render_settings"]["denoise"], true, "{step64}");
    }
    read_size(&mut session, &step64, 64, 36);

    // 6. A superseding new progressive exposure replaces an in-flight exposure and can be continued.
    session.write(&json!({
        "id": 20, "op": "render", "out": {"reply": "rgba8", "denoise": false}, "at": "1/24",
        "profile": "std/path", "set": {"resolution": [64, 36], "samples": 512, "seed": 17},
        "sample_budget": 512
    }));
    session.write(&json!({
        "id": 21, "op": "render", "out": {"reply": "rgba8", "denoise": true}, "at": "2/24",
        "profile": "std/path", "set": {"resolution": [64, 36], "samples": 8, "seed": 17},
        "sample_budget": 64, "supersedes": 20
    }));
    let stopped = session.read(&json!(20));
    assert_eq!(stopped["ok"], false, "{stopped}");
    assert_eq!(stopped["kind"], "superseded", "{stopped}");
    assert_eq!(stopped["superseded_by"], 21, "{stopped}");

    let replacement = session.read(&json!(21));
    assert_eq!(replacement["result"]["samples"], 8, "{replacement}");
    assert_eq!(replacement["install_reused"], true, "{replacement}");
    read_size(&mut session, &replacement, 64, 36);

    let continued = session.send(json!({
        "id": 22, "op": "render", "out": {"reply": "rgba8", "denoise": false}, "at": "2/24",
        "profile": "std/path", "set": {"resolution": [64, 36], "samples": 8, "seed": 17},
        "continue_from": 21
    }));
    assert_eq!(continued["result"]["samples"], 16, "{continued}");
    assert_eq!(continued["install_reused"], true, "{continued}");
    read_size(&mut session, &continued, 64, 36);

    assert_eq!(session.send(json!({"id": 23, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn denoiser_unavailable_warning_follows_each_delivery_that_asks_for_denoise() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let missing_oidn = root.path().join("missing-oidn").join("libOpenImageDenoise.so.2");
    let mut command = Command::new(binary());
    command.env("VORK_OIDN", &missing_oidn);
    let mut session = Session::command(command);
    let document = scene(140., 0.5);
    assert_eq!(session.open(1, &document, root.path())["ok"], true);

    let has_warning = |reply: &serde_json::Value| {
        let top = reply["warnings"].as_array().is_some_and(|list|
            list.iter().any(|w| w["code"] == "denoiser_unavailable"));
        let res = reply["result"]["warnings"].as_array().is_some_and(|list|
            list.iter().any(|w| w["code"] == "denoiser_unavailable"));
        assert_eq!(top, res, "top-level and result warnings disagreed: {reply}");
        top
    };

    // Progressive exposure: raw steps install and reuse without denoiser_unavailable;
    // the final delivery asking out.denoise=true reuses the install and carries the warning.
    let step1 = session.send(json!({
        "id": 10, "op": "render", "profile": "std/path", "at": 0.5, "sample_budget": 8,
        "out": {"reply": "rgba8", "denoise": false},
        "set": {"resolution": [48, 32], "samples": 2, "seed": 17}
    }));
    assert_eq!(step1["ok"], true, "{step1}");
    assert_eq!(step1["report"]["render_settings"]["denoise"], false, "{step1}");
    assert!(!has_warning(&step1), "raw initial step must not warn denoiser_unavailable: {step1}");
    read_rgba8(&mut session, &step1);

    let step2 = session.send(json!({
        "id": 11, "op": "render", "continue_from": 10,
        "out": {"reply": "rgba8", "denoise": false}, "set": {"samples": 2}
    }));
    assert_eq!(step2["ok"], true, "{step2}");
    assert_eq!(step2["install_reused"], true, "{step2}");
    assert_eq!(step2["report"]["render_settings"]["denoise"], false, "{step2}");
    assert!(!has_warning(&step2), "raw continuation must not warn denoiser_unavailable: {step2}");
    read_rgba8(&mut session, &step2);

    let step3 = session.send(json!({
        "id": 12, "op": "render", "continue_from": 11,
        "out": {"reply": "rgba8", "denoise": true}, "set": {"samples": 4}
    }));
    assert_eq!(step3["ok"], true, "{step3}");
    assert_eq!(step3["install_reused"], true, "{step3}");
    assert_eq!(step3["report"]["render_settings"]["denoise"], false, "{step3}");
    assert!(has_warning(&step3), "filtered delivery must carry denoiser_unavailable: {step3}");
    let unfiltered_progressive = read_rgba8(&mut session, &step3);

    // Second exposure starting with set.denoise=false and alternating out.denoise across steps:
    // every delivery that asks for denoise warns, raw deliveries do not, and the install stays reused.
    let raw_start = session.send(json!({
        "id": 20, "op": "render", "profile": "std/path", "at": 0.5, "sample_budget": 8,
        "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "samples": 2, "seed": 17, "denoise": false}
    }));
    assert_eq!(raw_start["ok"], true, "{raw_start}");
    assert_eq!(raw_start["install_reused"], true, "{raw_start}");
    assert!(!has_warning(&raw_start), "{raw_start}");
    read_rgba8(&mut session, &raw_start);

    let filtered_mid = session.send(json!({
        "id": 21, "op": "render", "continue_from": 20,
        "out": {"reply": "rgba8", "denoise": true}, "set": {"samples": 2}
    }));
    assert_eq!(filtered_mid["ok"], true, "{filtered_mid}");
    assert_eq!(filtered_mid["install_reused"], true, "{filtered_mid}");
    assert!(has_warning(&filtered_mid), "{filtered_mid}");
    read_rgba8(&mut session, &filtered_mid);

    let raw_mid = session.send(json!({
        "id": 22, "op": "render", "continue_from": 21,
        "out": {"reply": "rgba8", "denoise": false}, "set": {"samples": 2}
    }));
    assert_eq!(raw_mid["ok"], true, "{raw_mid}");
    assert_eq!(raw_mid["install_reused"], true, "{raw_mid}");
    assert!(!has_warning(&raw_mid), "{raw_mid}");
    read_rgba8(&mut session, &raw_mid);

    let filtered_end = session.send(json!({
        "id": 23, "op": "render", "continue_from": 22,
        "out": {"reply": "rgba8", "denoise": true}, "set": {"samples": 2}
    }));
    assert_eq!(filtered_end["ok"], true, "{filtered_end}");
    assert_eq!(filtered_end["install_reused"], true, "{filtered_end}");
    assert!(has_warning(&filtered_end), "{filtered_end}");
    assert_rgba8_matches(&read_rgba8(&mut session, &filtered_end), &unfiltered_progressive, "alternating progressive fallback vs unfiltered progressive");

    // Non-progressive renders reusing the same install: explicit denoise=false stays silent;
    // profile-default or explicit denoise=true warns on every delivery without reinstalling.
    let raw_still = session.send(json!({
        "id": 30, "op": "render", "profile": "std/path", "at": 0.5,
        "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "samples": 8, "seed": 17, "denoise": false}
    }));
    assert_eq!(raw_still["ok"], true, "{raw_still}");
    assert_eq!(raw_still["install_reused"], true, "{raw_still}");
    assert!(!has_warning(&raw_still), "{raw_still}");
    assert_rgba8_matches(&read_rgba8(&mut session, &raw_still), &unfiltered_progressive, "raw still vs unfiltered progressive");

    for (id, set) in [
        (31, json!({"resolution": [48, 32], "samples": 2, "seed": 17})),
        (32, json!({"resolution": [48, 32], "samples": 2, "seed": 17, "denoise": true})),
    ] {
        let reply = session.send(json!({
            "id": id, "op": "render", "profile": "std/path", "at": 0.5,
            "out": {"reply": "rgba8"}, "set": set
        }));
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["install_reused"], true, "{reply}");
        assert_eq!(reply["installs"], 1, "{reply}");
        assert_eq!(reply["report"]["render_settings"]["denoise"], false, "{reply}");
        assert!(has_warning(&reply), "{reply}");
        read_rgba8(&mut session, &reply);
    }

    assert_eq!(session.send(json!({"id": 33, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn denoiser_unavailable_prepared_candidate_reuses_without_reinstall_or_stale_warning() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let missing_oidn = root.path().join("missing-oidn").join("libOpenImageDenoise.so.2");
    let mut command = Command::new(binary());
    command.env("VORK_OIDN", &missing_oidn);
    let mut session = Session::command(command);
    let mut document = scene(140., 0.5);
    assert_eq!(session.open(1, &document, root.path())["ok"], true);

    let has_warning = |reply: &serde_json::Value| {
        let top = reply["warnings"].as_array().is_some_and(|list|
            list.iter().any(|w| w["code"] == "denoiser_unavailable"));
        let res = reply["result"]["warnings"].as_array().is_some_and(|list|
            list.iter().any(|w| w["code"] == "denoiser_unavailable"));
        assert_eq!(top, res, "top-level and result warnings disagreed: {reply}");
        top
    };

    // Establish std/path as the session's last delivery.
    let initial = session.send(json!({
        "id": 10, "op": "render", "profile": "std/path", "at": 0.5,
        "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "samples": 2, "seed": 17}
    }));
    assert_eq!(initial["ok"], true, "{initial}");
    assert!(has_warning(&initial), "{initial}");
    read_rgba8(&mut session, &initial);

    // A structural open runs worker::prepare_candidate under the last delivery.
    // It must resolve unavailable OIDN via install_plan so installed.warnings stays clean.
    document["nodes"].as_array_mut().unwrap().push(json!({
        "type": "light", "name": "fill", "shape": "point",
        "translation": [-1.5, 2.5, 2], "energy": 40, "radius": 0, "color": [0.8, 0.9, 1]
    }));
    let reopened = session.open(11, &document, root.path());
    assert_eq!(reopened["ok"], true, "{reopened}");

    let raw_still = session.send(json!({
        "id": 12, "op": "render", "profile": "std/path", "at": 0.5,
        "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "samples": 2, "seed": 17, "denoise": false}
    }));
    assert_eq!(raw_still["ok"], true, "{raw_still}");
    assert_eq!(raw_still["install_reused"], true, "must reuse prepared std/path candidate: {raw_still}");
    assert!(!has_warning(&raw_still), "raw still after prepare_candidate must not replay denoiser_unavailable: {raw_still}");
    read_rgba8(&mut session, &raw_still);

    let prog_raw = session.send(json!({
        "id": 13, "op": "render", "profile": "std/path", "at": 0.5, "sample_budget": 4,
        "out": {"reply": "rgba8", "denoise": false},
        "set": {"resolution": [48, 32], "samples": 2, "seed": 17}
    }));
    assert_eq!(prog_raw["ok"], true, "{prog_raw}");
    assert_eq!(prog_raw["install_reused"], true, "{prog_raw}");
    assert!(!has_warning(&prog_raw), "raw progressive step after prepare_candidate must not warn: {prog_raw}");
    read_rgba8(&mut session, &prog_raw);

    let prog_final = session.send(json!({
        "id": 14, "op": "render", "continue_from": 13,
        "out": {"reply": "rgba8", "denoise": true}, "set": {"samples": 2}
    }));
    assert_eq!(prog_final["ok"], true, "{prog_final}");
    assert_eq!(prog_final["install_reused"], true, "{prog_final}");
    assert!(has_warning(&prog_final), "filtered progressive step must carry denoiser_unavailable: {prog_final}");
    read_rgba8(&mut session, &prog_final);

    // Establish std/final with explicit denoise=true as the last delivery, then structurally reopen.
    let final_explicit = session.send(json!({
        "id": 20, "op": "render", "profile": "std/final", "at": 0.5,
        "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "samples": 2, "denoise": true}
    }));
    assert_eq!(final_explicit["ok"], true, "{final_explicit}");
    assert!(has_warning(&final_explicit), "{final_explicit}");
    read_rgba8(&mut session, &final_explicit);

    document["nodes"].as_array_mut().unwrap().push(json!({
        "type": "light", "name": "rim", "shape": "point",
        "translation": [0, 2.5, -2], "energy": 30, "radius": 0, "color": [1, 1, 1]
    }));
    let reopened_final = session.open(21, &document, root.path());
    assert_eq!(reopened_final["ok"], true, "{reopened_final}");

    // Switching from prepared explicit denoise=true to default std/final (reconstruct=auto,
    // explicit_denoise=None) exercises InstalledScene::set_request_denoise and must reuse
    // without reinstalling or replaying denoiser_unavailable.
    let final_auto = session.send(json!({
        "id": 22, "op": "render", "profile": "std/final", "at": 0.5,
        "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "samples": 2}
    }));
    assert_eq!(final_auto["ok"], true, "{final_auto}");
    assert_eq!(final_auto["install_reused"], true, "set_request_denoise must reuse prepared std/final candidate: {final_auto}");
    assert!(!has_warning(&final_auto), "std/final default fallback must not replay denoiser_unavailable: {final_auto}");
    read_rgba8(&mut session, &final_auto);

    let final_explicit_again = session.send(json!({
        "id": 23, "op": "render", "profile": "std/final", "at": 0.5,
        "out": {"reply": "rgba8"},
        "set": {"resolution": [48, 32], "samples": 2, "denoise": true}
    }));
    assert_eq!(final_explicit_again["ok"], true, "{final_explicit_again}");
    assert_eq!(final_explicit_again["install_reused"], true, "{final_explicit_again}");
    assert!(has_warning(&final_explicit_again), "{final_explicit_again}");
    read_rgba8(&mut session, &final_explicit_again);

    assert_eq!(session.send(json!({"id": 24, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn session_camera_view_target_advertises_feature_and_answers_batched_reads() {
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::start();
    let hello = session.send(json!({"id": 1, "op": "hello"}));
    assert_eq!(hello["ok"], true, "{hello}");
    let features = hello["features"].as_array().expect("features array");
    assert!(
        features.iter().any(|f| f == "camera_view_target"),
        "expected camera_view_target in hello features: {hello}"
    );

    let doc = json!({
        "version": 2,
        "render": {"resolution": [160, 90], "duration": 2, "camera": "aimed"},
        "nodes": [
            {
                "type": "node", "name": "holder", "translation": [1, 0, 0],
                "children": [{"type": "node", "name": "focus_node", "translation": [0, 1.5, -2]}]
            },
            {"type": "camera", "name": "aimed", "translation": [0, 2, 5], "target": "focus_node"},
            {"type": "camera", "name": "free", "translation": [0, 2, 5]}
        ],
        "animation": [{"tracks": [
            {"path": ["nodes", "holder", "translation"], "keys": [[0, [1, 0, 0]], [1, [3, 0, 0]]]},
            {"path": ["render", "camera"], "keys": [[0, "aimed"], [1, "free"]]}
        ]}]
    });
    let opened = session.open(2, &doc, root.path());
    assert_eq!(opened["ok"], true, "{opened}");

    let reply = session.send(json!({
        "id": 3,
        "op": "ask",
        "questions": [
            {"view": "camera", "at": 0.5},
            {"view": "camera", "read": "target", "at": 0.5},
            {"view": "camera", "read": "target", "at": 1.5}
        ]
    }));
    assert_eq!(reply["ok"], true, "{reply}");
    assert!(reply["answers"][0].get("target").is_none(), "{reply}");
    assert_eq!(reply["answers"][1], json!([2.0, 1.5, -2.0]));
    assert_eq!(reply["answers"][2], serde_json::Value::Null);

    // 2D canvas refuses view target with requires_3d_scene.
    let canvas = json!({
        "version": 2,
        "composition": {"space": "2d"},
        "render": {"resolution": [64, 64]},
        "nodes": []
    });
    assert_eq!(session.open(4, &canvas, root.path())["ok"], true);
    let refused = session.send(json!({
        "id": 5,
        "op": "ask",
        "questions": [{"view": "camera", "read": "target"}]
    }));
    assert_eq!(refused["ok"], false, "{refused}");
    assert_eq!(refused["code"], "requires_3d_scene", "{refused}");

    assert_eq!(session.send(json!({"id": 6, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn progressive_sample_budget_on_non_progressive_raster_refuses_before_gpu_install() {
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::start();

    let repro_scene = json!({
        "version": 2,
        "render": {"duration": 1.0, "fps": 24, "resolution": [128, 96]},
        "materials": {
            "red": {"program": "std/openpbr", "inputs": {"base_color": [0.8, 0.15, 0.1]}},
            "cam_mat": {"program": "std/camera", "inputs": {"lens": 35.0, "fit": "vertical"}}
        },
        "nodes": [
            {"type": "camera", "name": "cam", "translation": [0, 1.5, 4.5], "target": "box", "material": "cam_mat"},
            {"type": "mesh", "name": "box", "geometry": {"std": "sphere", "radius": 0.7}, "translation": [0, 0.7, 0], "materials": ["red"]},
            {"type": "light", "name": "key", "shape": "rectangle", "translation": [2.5, 4.0, 3.0], "target": [0, 0, 0], "energy": 600, "size": 3}
        ]
    });
    assert_eq!(session.open(1, &repro_scene, root.path())["ok"], true);

    let assert_refused = |reply: &serde_json::Value, label: &str| {
        assert_eq!(reply["ok"], false, "{label}: {reply}");
        assert_eq!(reply["kind"], "usage", "{label}: {reply}");
        assert_eq!(reply["code"], "invalid_request", "{label}: {reply}");
        assert!(
            reply["error"].as_str().unwrap_or("").contains("per-sample exposure"),
            "{label}: {reply}"
        );
    };

    for (label, request) in [
        ("previs 2/4", json!({"id": "p_previs", "op": "render", "profile": "std/previs", "sample_budget": 4, "set": {"samples": 2}, "out": {"reply": "rgba8"}})),
        ("final 2/4", json!({"id": "p_final", "op": "render", "profile": "std/final", "sample_budget": 4, "set": {"samples": 2}, "out": {"reply": "rgba8"}})),
        ("default profile 2/4", json!({"id": "p_default", "op": "render", "sample_budget": 4, "set": {"samples": 2}, "out": {"reply": "rgba8"}})),
        ("previs 1/1", json!({"id": "p_previs_1", "op": "render", "profile": "std/previs", "sample_budget": 1, "set": {"samples": 1}, "out": {"reply": "rgba8"}})),
        ("final 1/1", json!({"id": "p_final_1", "op": "render", "profile": "std/final", "sample_budget": 1, "set": {"samples": 1}, "out": {"reply": "rgba8"}})),
    ] {
        let reply = session.send(request);
        assert_refused(&reply, label);
    }

    // Even when a scene enables motion blur, std/previs uses pinhole_instant and cannot run per-sample exposures.
    let mut with_motion_blur = repro_scene.clone();
    with_motion_blur["render"]["motion_blur"] = json!({"shutter": 0.5});
    assert_eq!(session.open(2, &with_motion_blur, root.path())["ok"], true);
    let previs_mb = session.send(json!({
        "id": "p_previs_mb", "op": "render", "profile": "std/previs",
        "sample_budget": 4, "set": {"samples": 2}, "out": {"reply": "rgba8"}
    }));
    assert_refused(&previs_mb, "previs with motion_blur");

    // Static zero shutter without shutter animation is also not a per-sample exposure on std/final.
    let mut zero_shutter = repro_scene.clone();
    zero_shutter["render"]["motion_blur"] = json!({"shutter": 0.0});
    assert_eq!(session.open(3, &zero_shutter, root.path())["ok"], true);
    let final_zero = session.send(json!({
        "id": "p_final_zero", "op": "render", "profile": "std/final",
        "sample_budget": 4, "set": {"samples": 2}, "out": {"reply": "rgba8"}
    }));
    assert_refused(&final_zero, "final with static zero shutter");

    // 2D canvas with an embedded 3D world also refuses progressive raster before GPU install.
    let mut canvas_doc = repro_scene;
    let children = canvas_doc["nodes"].take();
    canvas_doc["composition"] = json!({"space": "2d", "viewBox": [0, 0, 128, 96]});
    canvas_doc["nodes"] = json!([{"name": "world", "composition": {"space": "3d"}, "children": children}]);
    assert_eq!(session.open(4, &canvas_doc, root.path())["ok"], true);
    for profile in ["std/previs", "std/final"] {
        let reply = session.send(json!({
            "id": format!("canvas_{profile}"), "op": "render", "profile": profile,
            "sample_budget": 4, "set": {"samples": 2}, "out": {"reply": "rgba8"}
        }));
        assert_refused(&reply, &format!("canvas {profile}"));
    }

    assert_eq!(session.send(json!({"id": "c1", "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}

#[test]
fn progressive_sample_budget_with_animated_shutter_refuses_zero_shutter_as_usage() {
    use serde_json::json;
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let root = tempfile::tempdir().unwrap();
    let mut document = scene(140., 0.5);
    document["render"]["duration"] = 2.into();
    document["render"]["fps"] = 24.into();
    document["render"]["motion_blur"] = json!({"shutter": 0.0});
    document["animation"] = json!([{
        "tracks": [{
            "path": ["render", "motion_blur", "shutter"],
            "keys": [[0.0, 0.0], [1.0, 1.0]]
        }]
    }]);

    let mut session = Session::start();
    assert_eq!(session.open(1, &document, root.path())["ok"], true);

    // At t=0 the animated shutter is 0, so std/final has no per-sample exposure; must refuse as usage, not device.
    let refused = session.send(json!({
        "id": 2, "op": "render", "profile": "std/final", "at": 0.0,
        "sample_budget": 4, "set": {"samples": 2, "seed": 17, "denoise": false},
        "out": {"reply": "rgba8"}
    }));
    assert_eq!(refused["ok"], false, "{refused}");
    assert_eq!(refused["kind"], "usage", "{refused}");
    assert_eq!(refused["code"], "invalid_request", "{refused}");
    assert!(
        refused["error"].as_str().unwrap_or("").contains("per-sample exposure"),
        "{refused}"
    );

    // At t=1 the animated shutter is 1, so std/final has a per-sample exposure and progressive continuation matches one-shot.
    let reference_reply = session.send(json!({
        "id": 3, "op": "render", "profile": "std/final", "at": 1.0,
        "set": {"samples": 4, "seed": 17, "denoise": false},
        "out": {"reply": "rgba8"}
    }));
    assert_eq!(reference_reply["ok"], true, "{reference_reply}");
    let reference = read_rgba8(&mut session, &reference_reply);

    let step1 = session.send(json!({
        "id": 4, "op": "render", "profile": "std/final", "at": 1.0,
        "sample_budget": 4, "set": {"samples": 2, "seed": 17, "denoise": false},
        "out": {"reply": "rgba8"}
    }));
    assert_eq!(step1["ok"], true, "{step1}");
    assert_eq!(step1["result"]["samples"], 2, "{step1}");
    read_rgba8(&mut session, &step1);

    let step2 = session.send(json!({
        "id": 5, "op": "render", "continue_from": 4,
        "set": {"samples": 2},
        "out": {"reply": "rgba8"}
    }));
    assert_eq!(step2["ok"], true, "{step2}");
    assert_eq!(step2["result"]["samples"], 4, "{step2}");
    assert_eq!(read_rgba8(&mut session, &step2), reference);

    assert_eq!(session.send(json!({"id": 6, "op": "close"}))["ok"], true);
    assert!(session.child.wait().unwrap().success());
}
