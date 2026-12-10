#![cfg(unix)]

use std::{
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

mod support;

fn crash_stage() -> String {
    vork_render::vulkan_surface_stage_pipeline_label()
}

fn scene(dir: &Path) -> PathBuf {
    let source = dir.join("scene.json");
    std::fs::write(&source, include_bytes!("../../../scenes/path-cornell.json")).unwrap();
    source
}

fn command(cache: &Path) -> Command {
    let mut command = Command::new(
        support::binary(),
    );
    command.env("VORK_CACHE_DIR", cache);
    command
}

fn diagnostic(stderr: &[u8]) -> String {
    let stderr = String::from_utf8_lossy(stderr);
    let error = stderr
        .lines()
        .find(|line| line.starts_with("Error: "))
        .expect(&stderr);
    error.to_owned()
}

#[test]
#[ignore = "requires a Vulkan ray-tracing adapter (including lavapipe) and pinned Slang"]
fn first_render_signal_names_the_pipeline_and_clean_retry_succeeds() {
    let root = tempfile::tempdir().unwrap();
    let mut render = command(root.path());
    render
        .arg("render")
        .arg(scene(root.path()))
        .arg("--out")
        .arg(root.path().join("picture.png"))
        .args([
            "--at",
            "0",
            "--profile",
            "std/path",
            "--set",
            "resolution=32x24",
            "--set",
            "samples=1",
            "--set",
            "denoise=false",
        ]);
    let crash_stage = crash_stage();
    let crash = render
        .env("VORK_TEST_KILL_PIPELINE", &crash_stage)
        .output()
        .unwrap();
    let message = diagnostic(&crash.stderr);
    assert_eq!(crash.status.code(), Some(4), "{message}");
    assert!(
        message.contains(&crash_stage)
            && message.contains("(Vulkan, vendor")
            && message.contains("driver "),
        "{message}"
    );
    assert!(message.contains("SIGKILL"), "{message}");

    let retry = render
        .env_remove("VORK_TEST_KILL_PIPELINE")
        .output()
        .unwrap();
    assert_eq!(
        retry.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&retry.stderr)
    );
    assert!(root.path().join("picture.png").is_file());
}

#[test]
#[ignore = "requires a Vulkan ray-tracing adapter (including lavapipe) and pinned Slang"]
fn kept_session_returns_a_typed_compile_error_and_accepts_more_requests() {
    let root = tempfile::tempdir().unwrap();
    let crash_stage = crash_stage();
    let mut worker = command(root.path())
        .arg("session")
        .env("VORK_TEST_KILL_PIPELINE", &crash_stage)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = worker.stdin.take().unwrap();
    let mut output = BufReader::new(worker.stdout.take().unwrap());
    let mut send = |request: serde_json::Value| -> serde_json::Value {
        writeln!(input, "{request}").unwrap();
        let mut reply = String::new();
        output.read_line(&mut reply).unwrap();
        serde_json::from_str(&reply).expect(&reply)
    };
    let source = scene(root.path());
    let opened = send(serde_json::json!({"id":1,"op":"open","scene":source}));
    assert_eq!(opened["ok"], true, "{opened}");
    let render = |id: u8| {
        serde_json::json!({
            "id": id, "op": "render", "out": [root.path().join("picture.png")],
            "at": 0, "profile": "std/path",
            "set": {"resolution":[32,24],"samples":1,"denoise":false}
        })
    };
    let failure = send(render(2));
    assert_eq!(failure["id"], 2, "{failure}");
    assert_eq!(failure["kind"], "device", "{failure}");
    let message = failure["error"].as_str().unwrap();
    assert!(
        message.contains(&crash_stage)
            && message.contains("(Vulkan, vendor")
            && message.contains("driver "),
        "{failure}"
    );
    std::fs::write(
        &source,
        r#"{"version":2,"nodes":[{"type":"camera","name":"replacement"}]}"#,
    )
    .unwrap();
    let retry = send(serde_json::json!({"id":3,"op":"ask","questions":[{"field":"nodes"}]}));
    assert_eq!(retry["id"], 3, "{retry}");
    assert_eq!(retry["ok"], false, "{retry}");
    assert!(retry["error"].as_str().unwrap().contains("open"), "{retry}");
    let reopened = send(serde_json::json!({"id":5,"op":"open","scene":source}));
    assert_eq!(reopened["revision"], 2, "{reopened}");
    let reply = send(serde_json::json!({"id":4,"op":"close"}));
    assert_eq!(reply, serde_json::json!({"id":4,"ok":true}));
    assert!(worker.wait().unwrap().success());
}
