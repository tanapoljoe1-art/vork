use std::process::{Command, Stdio};

mod support;

fn stdout_test_command(root: &std::path::Path) -> impl Fn(&[&str]) -> Command {
    let source = std::path::Path::new(env!("CARGO_BIN_EXE_vork"));
    let executable = root.join(source.file_name().unwrap());
    if std::fs::hard_link(source, &executable).is_err() {
        std::fs::copy(source, &executable).unwrap();
    }
    let downloads = root.canonicalize().unwrap().join("downloads");
    std::fs::create_dir(&downloads).unwrap();
    let download_base = url::Url::from_directory_path(&downloads).unwrap();
    if let Some(platform) = vork_render::vdb_setup_platform() {
        // Serve a native helper that passes the installed-converter probe.
        let probe = root.join("converter_fixture.rs");
        let helper_name = format!("vork-vdb{}", std::env::consts::EXE_SUFFIX);
        let helper = root.join(&helper_name);
        std::fs::write(&probe, r#"fn main() {
            assert_eq!(std::env::args().nth(1).as_deref(), Some("--version"));
            println!("vork-vdb 1");
        }"#).unwrap();
        let compiler = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let output = Command::new(compiler).arg(&probe).arg("-o").arg(&helper).output().unwrap();
        assert!(output.status.success(), "compile converter fixture: {output:?}");

        let encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut tar = tar::Builder::new(encoder);
        let helper_bytes = std::fs::read(&helper).unwrap();
        for (path, bytes) in [
            (helper_name.as_str(), helper_bytes.as_slice()),
            ("dependencies.json", br#"{"components":[{"notices":["test-LICENSE.txt"]}]}"#),
            ("licenses/test-LICENSE.txt", b"fixture notice"),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            tar.append_data(&mut header, path, bytes).unwrap();
        }
        let archive = tar.into_inner().unwrap().finish().unwrap();
        let version = env!("CARGO_PKG_VERSION");
        let name = format!("vork-vdb-{version}-{platform}.tar.gz");
        let digest = <sha2::Sha256 as sha2::Digest>::digest(&archive);
        std::fs::write(downloads.join(&name), archive).unwrap();
        std::fs::write(downloads.join("SHA256SUMS"), format!("{digest:x}  {name}\n")).unwrap();

        // Seed the installation through setup, stopping before device discovery.
        let output = Command::new(&executable)
            .args(["setup", "--skip-warmup"])
            .env("VORK_GPU", "invalid-test-selection")
            .env("VORK_NO_UPDATE_NOTIFIER", "1")
            .env("VORK_DOWNLOAD_BASE", download_base.as_str())
            .output().unwrap();
        assert!(matches!(vork_render::vdb_managed_helper(&executable), Ok(Some(_))), "{output:?}");
    }
    move |args| {
        let mut command = Command::new(&executable);
        command.args(args)
            .env("VORK_NO_UPDATE_NOTIFIER", "1")
            .env("VORK_DOWNLOAD_BASE", download_base.as_str());
        command
    }
}

#[test]
fn closed_consumers_terminate_successfully_without_panics() {
    let fixture = tempfile::tempdir().unwrap();
    let root = fixture.path().join("project");
    let project = root.to_str().unwrap();
    let command = stdout_test_command(fixture.path());
    let setup = if vork_render::vdb_setup_platform().is_some() {
        vec!["setup"]
    } else {
        // The worker starts by writing progress before any device checks.
        vec!["setup", "--warmup-worker"]
    };
    for args in [vec!["std", "rounded_box", "{}"], vec!["help", "programs", "--all"],
        vec!["init", project], setup, vec!["--help"], vec!["--version"]] {
        let mut child = command(&args)
            .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        drop(child.stdout.take());
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success(), "{args:?}: {output:?}");
        assert!(output.stderr.is_empty(), "{args:?}: {output:?}");
    }
}

/// Runs `vork render` with stderr already closed, as when an agent reads a
/// prefix of the diagnostics (`vork render ... 2>&1 | head`) and vork still
/// writes progress, notices, warnings or its error.
fn render_with_closed_stderr(scene: &std::path::Path, out: &std::path::Path) -> std::process::ExitStatus {
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    Command::new(env!("CARGO_BIN_EXE_vork")).arg("render").arg(scene)
        .args(["--profile", "std/draft", "--set", "samples=1", "--set", "denoise=false", "--out"]).arg(out)
        .env("VORK_NO_UPDATE_NOTIFIER", "1").stdout(Stdio::null()).stderr(writer).status().unwrap()
}

/// A refused render keeps its own exit status (5, a missing file) when its
/// error cannot be written, rather than crashing.
#[test]
fn a_closed_stderr_keeps_a_refusals_exit_status() {
    let dir = tempfile::tempdir().unwrap();
    let status = render_with_closed_stderr(&dir.path().join("missing.json"), &dir.path().join("missing.png"));
    assert_eq!(status.code(), Some(5), "a refused render lost its status writing its error: {status:?}");
}

/// The render goes on and writes its picture when stderr is closed.
#[test]
fn a_closed_stderr_never_stops_a_render() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("SKIP GPU stdout test: set VORK_GPU_TESTS=1 on a supported GPU");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let scene = dir.path().join("scene.json");
    std::fs::write(&scene, serde_json::to_vec(&serde_json::json!({"version":2,"render":{"resolution":[16,16],"duration":1},"nodes":[
        {"type":"mesh","name":"ball","geometry":{"std":"sphere","radius":0.5,"segments":12,"rings":6}},
        {"type":"light","name":"key","shape":"point","translation":[1,2,2],"energy":40},
        {"type":"camera","name":"cam","translation":[0,0,3]}]})).unwrap()).unwrap();
    let out = dir.path().join("out.png");
    let status = render_with_closed_stderr(&scene, &out);
    assert!(status.success(), "{status:?}");
    assert!(std::fs::metadata(&out).unwrap().len() > 0);
}

#[cfg(target_os = "linux")]
#[test]
fn real_stdout_errors_are_filesystem_failures() {
    let fixture = tempfile::tempdir().unwrap();
    let root = fixture.path().join("project");
    let command = stdout_test_command(fixture.path());
    for args in [vec!["std", "rounded_box", "{}"], vec!["help"],
        vec!["init", root.to_str().unwrap()], vec!["setup"], vec!["--help"], vec!["--version"]] {
        let output = command(&args)
            .stdout(std::fs::File::options().write(true).open("/dev/full").unwrap()).output().unwrap();
        assert_eq!(output.status.code(), Some(5), "{args:?}: {output:?}");
        assert!(!String::from_utf8_lossy(&output.stderr).contains("panicked"), "{output:?}");
    }
    if vork_render::vdb_setup_platform().is_some() {
        let binary = fixture.path().join("vork");
        let active = vork_render::vdb_managed_helper(&binary).unwrap().unwrap();
        let output = command(&["setup", "--skip-warmup"])
            .env("VORK_DOWNLOAD_BASE", fixture.path().join("other-mirror"))
            .stdout(std::fs::File::options().write(true).open("/dev/full").unwrap())
            .output().unwrap();
        assert_eq!(output.status.code(), Some(5), "{output:?}");
        assert_eq!(vork_render::vdb_managed_helper(&binary).unwrap(), Some(active));
    }
}

#[test]
fn consumer_can_close_after_reading_a_prefix() {
    use std::io::Read;
    let mut child = Command::new(env!("CARGO_BIN_EXE_vork")).args(["std", "rounded_box", "{}"])
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    stdout.read_exact(&mut [0u8; 1]).unwrap();
    drop(stdout);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
}

#[test]
fn usd_setup_fails_when_the_reader_cannot_be_fetched() {
    let Some((platform, _)) = vork_render::usd_component() else { return };
    let fixture = tempfile::tempdir().unwrap();
    let mirror = url::Url::from_directory_path(fixture.path().join("no-downloads")).unwrap();
    let output = stdout_test_command(fixture.path())(&["setup", "--usd"])
        .env("VORK_DOWNLOAD_BASE", mirror.as_str())
        .output().unwrap();
    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("SHA256SUMS"), "{stderr}");
    let version = env!("CARGO_PKG_VERSION");
    assert!(!fixture.path().join("usd").join(version).exists(), "{platform}: {stderr}");
}

#[test]
fn gpu_status_output_uses_the_same_stdout_policy() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("SKIP GPU stdout test: set VORK_GPU_TESTS=1 on a supported GPU");
        return;
    }
    use std::io::{BufRead, BufReader};
    let mut setup = Command::new(env!("CARGO_BIN_EXE_vork")).arg("setup")
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut headers = BufReader::new(setup.stdout.take().unwrap());
    // Setup may report converter status before the CLI version, OS and FFmpeg.
    let mut line = String::new();
    loop {
        assert!(headers.read_line(&mut line).unwrap() > 0);
        if line.starts_with("FFmpeg version:") { break; }
        line.clear();
    }
    drop(headers);
    let output = setup.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(!String::from_utf8_lossy(&output.stderr).contains("panicked"), "{output:?}");

    let root = std::env::temp_dir().join(format!("vork-gpu-stdout-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let scene = root.join("scene.json");
    std::fs::write(&scene, r#"{"version":2,"nodes":[{"type":"camera"}],"render":{"resolution":[1,1]}}"#).unwrap();
    for full in [false, true] {
        if full && !cfg!(target_os = "linux") { continue; }
        let stdout = if full { Stdio::from(std::fs::File::options().write(true).open("/dev/full").unwrap()) }
            else { Stdio::piped() };
        let mut child = Command::new(env!("CARGO_BIN_EXE_vork")).arg("render").arg(&scene)
            .args(["--profile", "std/draft", "--set", "denoise=false", "--set", "samples=1", "--out"])
            .arg(root.join("frame.png")).stdout(stdout).stderr(Stdio::piped()).spawn().unwrap();
        drop(child.stdout.take());
        let output = child.wait_with_output().unwrap();
        assert_eq!(output.status.code(), Some(if full {5} else {0}), "{output:?}");
        assert!(!String::from_utf8_lossy(&output.stderr).contains("panicked"), "{output:?}");
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn compiler_warning_lines_exclude_cli_notices() {
    let text = "warning[E56005]: 'precise' qualifier is not supported on target 'wgsl'\n --> force.slang:65:3\n\
        warning: could not prefer the packaged Vulkan pipeline cache: Permission denied\n\
        WARNING: near-black frame\nwarning[]: not a code";
    assert_eq!(support::compiler_warnings(text),
        ["warning[E56005]: 'precise' qualifier is not supported on target 'wgsl'"]);
}

// Compiler diagnostics are not user output: a plain render must print none.
#[test]
#[ignore = "requires a GPU and pinned Slang"]
fn plain_renders_print_no_compiler_warnings() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("scene.json"), include_str!("../../../examples/first-scene.json")).unwrap();
    let binary = support::binary();
    for profile in ["std/final", "std/path"] {
        let output = Command::new(&binary).current_dir(dir.path()).env("VORK_NO_UPDATE_NOTIFIER", "1")
            .args(["render", "scene.json", "--profile", profile, "--at", "0",
                "--set", "resolution=64x36", "--set", "samples=2", "--out", "frame.png"])
            .output().unwrap();
        assert!(output.status.success(), "{profile}: {output:?}");
        let text = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        let warnings = support::compiler_warnings(&text);
        assert!(warnings.is_empty(), "{profile}: compiler warnings in a plain render:\n{}", warnings.join("\n"));
    }
}

#[test]
fn a_closed_stderr_preserves_clap_usage_errors() {
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let status = Command::new(env!("CARGO_BIN_EXE_vork")).arg("--invalid-option")
        .stderr(writer).status().unwrap();
    assert_eq!(status.code(), Some(2));
}

#[test]
fn a_consumer_can_close_after_a_binary_session_header() {
    use std::io::{BufRead, BufReader, Write};
    use serde_json::json;

    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return; }
    let dir = tempfile::tempdir().unwrap();
    let scene = dir.path().join("scene.json");
    std::fs::write(&scene, r#"{"version":2,"nodes":[{"type":"camera"}],"render":{"resolution":[1024,1024]}}"#).unwrap();
    for kind in ["rgba8", "object_index"] {
        let mut child = Command::new(support::binary()).arg("session")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        for request in [
            json!({"id":1,"op":"open","scene":scene}),
            json!({"id":2,"op":"render","profile":"std/final","out":{"reply":kind},"set":{"samples":1,"denoise":false}}),
        ] {
            writeln!(child.stdin.as_mut().unwrap(), "{request}").unwrap();
            let mut header = String::new();
            stdout.read_line(&mut header).unwrap();
            let reply: serde_json::Value = serde_json::from_str(&header).unwrap();
            assert_eq!(reply["ok"], true, "{reply}");
        }
        drop(stdout);
        assert!(child.wait().unwrap().success(), "{kind}");
    }
}
