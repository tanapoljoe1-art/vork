//! Exercise path sample and bounce budgets through the CLI.
use serde_json::{Value, json};
use std::{fs, process::Command};

mod support;

#[test]
#[ignore = "requires a raster GPU, pinned Slang and ffmpeg"]
fn final_shutter_broadens_a_moving_edge() {
    let tests = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let binary = std::env::var_os("VORK_BIN").unwrap_or_else(|| env!("CARGO_BIN_EXE_vork").into());
    assert!(Command::new("python3").arg(tests.join("final_shutter.py")).arg(binary)
        .arg(tests.join("fixtures/path_profile_emissive_edge.json")).status().unwrap().success());
}

#[test]
#[ignore = "requires a ray-query GPU, pinned Slang and ffmpeg"]
fn animated_shutter_preserves_edge_stratification() {
    let dir = tempfile::tempdir().unwrap();
    // Vertical motion blurs the horizontal boundaries. The vertical edge
    // still covers half of each centre pixel throughout the shutter.
    fs::write(
        dir.path().join("edge.json"),
        include_str!("fixtures/path_profile_emissive_edge.json"),
    )
    .unwrap();
    let mut profile: Value = serde_json::from_str(include_str!("../../../libraries/std/profiles/path.json")).unwrap();
    profile["sampling"]["samples"] = json!(64);
    profile["reconstruct"] = json!("none");
    profile["sampling"]["noise_target"] = Value::Null;

    let mut render = |seed: u32, time: &str| {
        profile["sampling"]["seed"] = json!(seed);
        fs::write(dir.path().join("profile.json"), profile.to_string()).unwrap();
        let binary = std::env::var_os("VORK_BIN").unwrap_or_else(|| env!("CARGO_BIN_EXE_vork").into());
        let result = Command::new(binary).current_dir(dir.path())
            .args(["render", "edge.json", "--profile", "profile.json", "--at", time, "--out", "edge.%06d.exr"])
            .output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let picture = fs::read_dir(dir.path()).unwrap().map(|entry| entry.unwrap().path())
            .find(|path| path.extension().is_some_and(|ext| ext == "exr")).unwrap();
        let result = Command::new("ffmpeg").current_dir(dir.path())
            .args(["-v","error","-i"]).arg(&picture)
            .args(["-frames:v","1","-pix_fmt","gbrpf32le","-f","rawvideo","-"])
            .output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        fs::remove_file(picture).unwrap();
        assert_eq!(result.stdout.len(), 97 * 97 * 12);
        result.stdout[..97 * 97 * 4].chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64).collect::<Vec<_>>()
    };
    let variance = |image: &[f64]| {
        let rows: Vec<_> = image.chunks_exact(97).skip(32).take(33).collect();
        let contrast = rows[0][64] - rows[0][32];
        assert!(contrast > 0.);
        let edge: Vec<_> = rows.iter().map(|row| (row[48] - row[32]) / contrast).collect();
        let mean = edge.iter().sum::<f64>() / edge.len() as f64;
        assert!((mean - 0.5).abs() < 0.05, "edge coverage {mean}");
        edge.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (edge.len() - 1) as f64
    };
    let fixed = render(0, "0.25");
    let rescrambled = render(1, "0.25");
    // Allow one hit per pixel of RMS error, in units of full edge contrast.
    assert!(variance(&rescrambled) <= variance(&fixed) + 1. / 64_f64.powi(2));
    // `path.animated_seed` is retired; deliberate per-frame scrambles use `sampling.seed`.
    let next = render(2, "0.30");
    assert_ne!(
        rescrambled[32 * 97..65 * 97],
        next[32 * 97..65 * 97],
        "distinct sampling.seed values repeated a scramble"
    );
}

#[test]
#[ignore = "requires a ray-query GPU, pinned Slang and ffmpeg"]
fn installed_profile_controls_path_samples_and_bounces() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let source = fs::canonicalize(support::binary()).unwrap();
    let binary = support::installed_binary(&source, root);
    let runtime = source.parent().unwrap();

    let profiles = root.join("libraries/std/profiles");
    fs::create_dir_all(&profiles).unwrap();
    let installed_path = runtime.join("libraries/std/profiles/path.json");
    fs::write(profiles.join("path.json"), fs::read(installed_path).unwrap_or_else(|_| {
        include_bytes!("../../../libraries/std/profiles/path.json").to_vec()
    })).unwrap();
    fs::write(root.join("scene.json"), include_bytes!("../../../scenes/path-cornell.json")).unwrap();

    let render = |name: &str, samples: u32, bounces: u8, overrides: &[&str]| {
        // Edit the same installed name between invocations. Only the JSON differs.
        fs::write(profiles.join("budget-test.json"), json!({
            "version": 1, "base": "std/path", "reconstruct": "none",
            "sampling": {"samples": "auto", "auto_samples": 2, "fallback_samples": samples, "noise_target": null},
            "secondary": {"bounces": bounces}
        }).to_string()).unwrap();
        let pattern = format!("{name}-%06d.exr");
        let frame = format!("{name}-000000.exr");
        let result = binary().current_dir(root).args([
            "render", "scene.json", "--profile", "std/budget-test", "--at", "0",
            "--set", "resolution=64x48", "--out", &pattern,
        ]).args(overrides).output().unwrap();
        assert!(result.status.success(), "{name}: {}", String::from_utf8_lossy(&result.stderr));

        let metadata: Value = serde_json::from_slice(
            &fs::read(root.join(format!("{name}.exr.meta.json"))).unwrap()
        ).unwrap();
        assert_eq!(metadata["profile"]["name"], "std/budget-test");
        assert_eq!(metadata["render_settings"]["samples"], samples);
        assert_eq!(metadata["profile"]["blocks"]["secondary"]["bounces"], bounces);
        let pixels = Command::new("ffmpeg").current_dir(root)
            .args(["-v", "error", "-i", &frame, "-frames:v", "1", "-pix_fmt", "gbrpf32le", "-f", "rawvideo", "-"])
            .output().unwrap();
        assert!(pixels.status.success(), "{}", String::from_utf8_lossy(&pixels.stderr));
        assert_eq!(pixels.stdout.len(), 64 * 48 * 12);
        pixels.stdout
    };
    let low = render("low-samples", 1, 0, &[]);
    let direct = render("direct", 16, 0, &[]);
    let restated = render("direct-restated", 16, 0, &["--set", "denoise=false"]);
    let indirect = render("indirect", 16, 4, &[]);
    assert_eq!(direct, restated, "restating reconstruction changed the picture");
    assert_ne!(low, direct, "changing automatic samples did not affect the picture");
    assert_ne!(direct, indirect, "changing path bounce depth did not affect the picture");
}
