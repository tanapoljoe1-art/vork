use std::process::Command;

mod support;

#[test]
#[ignore = "renders pictures; requires a supported GPU and pinned Slang"]
fn short_range_reports_its_completed_frame_count() {
    let dir = tempfile::tempdir().unwrap();
    let scene = dir.path().join("scene.json");
    std::fs::write(&scene, r#"{"version":2,"render":{"resolution":[32,32],"fps":4,"duration":2},"nodes":[{"type":"camera"}]}"#).unwrap();
    let frames = dir.path().join("frames");
    let output = Command::new(support::binary())
        .arg("render").arg(&scene)
        .args(["--profile", "std/previs", "--set", "samples=1", "--set", "denoise=false",
            "--frame-start", "2", "--frame-end", "5", "--out"])
        .arg(&frames).output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.lines().any(|line| line.contains(" 4/4 (100%)") && line.ends_with("; done")), "{stderr}");
    for frame in 2..=5 {
        assert!(frames.join(format!("{frame:06}.png")).is_file());
    }
}

#[test]
#[ignore = "renders pictures; requires a supported GPU and pinned Slang"]
fn diagnostic_adapter_matches_world_and_canvas_timing_receipts() {
    let dir = std::env::temp_dir().join(format!("vork-adapter-diagnostics-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (space, nodes) in [
        ("2d", serde_json::json!([{"type":"path","d":"M0 0H8V8H0Z","fill":"red"}])),
        ("3d", serde_json::json!([{"type":"camera"}])),
    ] {
        let scene = dir.join(format!("{space}.json"));
        std::fs::write(&scene, serde_json::json!({
            "version": 2, "composition": {"space": space}, "nodes": nodes,
            "render": {"resolution": [8, 8]}
        }).to_string()).unwrap();
        let output = Command::new(support::binary())
            .arg("render").arg(scene)
            .args(["--profile", "std/draft", "--set", "denoise=false", "--at", "0", "--diagnostics", "--out"])
            .arg(dir.join(format!("{space}.%06d.exr")))
            .output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let lines: Vec<_> = stderr.lines().filter_map(|line| line.strip_prefix("adapter: ")).collect();
        assert_eq!(lines.len(), 1, "{stderr}");
        let adapter: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        let timings: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join(format!("{space}.exr.timings.json"))).unwrap()
        ).unwrap();
        assert_eq!(adapter["name"], timings["device"]);
        assert_eq!(adapter["backend"], timings["backend"]);
        assert!(adapter["driver"].is_string() && adapter["driver_info"].is_string());
        if space == "2d" {
            assert_eq!(timings["canvas"], true);
        } else {
            assert_eq!(timings["invalid_pixel_count"], 0);
        }
        assert!(dir.join(format!("{space}.000000.exr")).is_file());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn decode_rgba(path: &std::path::Path) -> Vec<u8> {
    let output=Command::new("ffmpeg").args(["-v","error","-i"]).arg(path)
        .args(["-f","rawvideo","-pix_fmt","rgba","pipe:1"]).output().unwrap();
    assert!(output.status.success(),"{}",String::from_utf8_lossy(&output.stderr));
    output.stdout
}

#[test]
#[cfg(vork_private_tests)] // export-example-private: reads private compositor glare shader
#[ignore = "renders images; requires a supported GPU, pinned Slang and OIDN"]
fn implicit_still_notice_requires_written_output() {
    let dir = std::env::temp_dir().join(format!("vork-range-diagnostics-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.json");
    let image = dir.join("still.png");
    for (size, explicit) in [(6, false), (0, false), (1, true)] {
        let _ = std::fs::remove_file(&image);
        std::fs::write(&scene, serde_json::json!({
            "version":2,"nodes":[{"type":"camera","name":"cam"}],
            "materials":{"glow":{"program":{"file":concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/compositor-effects/glare.slang")},"inputs":{"size":size}}}, // export-example-private: cfg(vork_private_tests) fixture
            "composition":{"space":"3d","compositor":["glow"]},"render":{"duration":1,"resolution":[8,8]}
        }).to_string()).unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_vork"));
        command.arg("render").arg(&scene).args(["--profile","std/draft","--out"]).arg(&image);
        if explicit { command.args(["--at","0"]); }
        let output = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.success(), size != 6, "{stderr}");
        assert_eq!(image.exists(), size != 6, "{stderr}");
        assert_eq!(stderr.contains("rendered t=0"), size != 6 && !explicit, "{stderr}");
        if size == 6 {
            for expected in ["composition.compositor[0]", "glow", "received 6", "[0, 1]"] {
                assert!(stderr.contains(expected), "missing {expected}: {stderr}");
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "renders images; requires a real GPU, pinned Slang and OIDN"]
fn duplicate_environments_refuse_with_named_alternative() {
    let dir = std::env::temp_dir().join(format!("vork-environment-diagnostics-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.json");
    std::fs::write(&scene, serde_json::json!({"version":2,"nodes":[
        {"type":"camera"},
        {"type":"light","shape":"environment","name":"world_a"},
        {"type":"node","children":[{"type":"light","shape":"environment","name":"world_b","energy":2}]}
    ],"render":{"resolution":[8,8]}}).to_string()).unwrap();
    for profile in ["std/draft", "std/final", "std/path"] {
        let image = dir.join("still.png");
        let output = Command::new(env!("CARGO_BIN_EXE_vork"))
            .arg("render").arg(&scene).args(["--profile", profile, "--set", "samples=1", "--set", "denoise=false", "--out"])
            .arg(&image).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{stderr}");
        for expected in ["world_a", "world_b", "additional environment lights are unavailable", "precomposite"] {
            assert!(stderr.contains(expected), "{profile}: {stderr}");
        }
        assert!(!image.exists());
        assert!(!dir.join("still.png.meta.json").exists());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "renders images; requires a real GPU, pinned Slang and OIDN"]
fn failed_producer_stops_the_range_without_publishing_successors() {
    let dir = std::env::temp_dir().join(format!("vork-refused-frame-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.json");
    // Frame 1 (t=0.25) alone has infinite environment radiance.
    std::fs::write(&scene, serde_json::json!({
        "version":2,
        "programs":{"world":{"source":"struct Inputs {}; float3 environment(EnvironmentContext ctx, Inputs inputs){ return ctx.time>0.2 && ctx.time<0.3 ? float3(asfloat(0x7f800000u)) : float3(0.2,0.3,0.4); }"}},
        "materials":{"world":{"program":"world"}},
        "nodes":[{"type":"camera"},{"type":"light","shape":"environment","material":"world"}],
        "render":{"fps":4,"duration":0.75,"resolution":[8,8],"background":"environment"}
    }).to_string()).unwrap();
    let frames = dir.join("frames");
    let output = Command::new(support::binary())
        .arg("render").arg(&scene).args(["--profile", "std/path", "--set", "samples=1", "--set", "denoise=false", "--out"])
        .arg(&frames).output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("environment radiance must be finite"), "{stderr}");
    assert!(!frames.join("000001.png").exists(), "failed producer wrote an image: {stderr}");
    assert!(!frames.join("000002.png").exists(), "queued successor escaped publication failure: {stderr}");
    assert!(!frames.join("meta.json").exists(), "an incomplete output publishes no meta.json");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "renders images; requires a real GPU and pinned Slang"]
fn dropped_light_samples_warn_and_publish_without_diagnostics() {
    let dir = std::env::temp_dir().join(format!("vork-dropped-light-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.json");
    std::fs::write(&scene, serde_json::json!({
        "version":2,
        "programs":{"camera":{"source":"struct Inputs {}; CameraRay camera(CameraContext c,Inputs i){CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=0.01;r.t_max=100.;return r;}"},"filter":{"source":"struct Inputs {}; float4 composite(CompositeContext c,Inputs i){return compositor_sample(c.uv)*float4(.2,.5,.7,1.);}"},"bad":{"source":"import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs inputs) { return unlit(float3(0.)); } Closure lit(ShadingContext ctx, Inputs inputs, Lighting light) { return unlit(ctx.time < 0.1 ? float3(asfloat(0x7f800000u)) : float3(0.)); }"}},
        "materials":{"bad":{"program":"bad"}},
        "buffers":{"p":{"type":"vec3","data":[[-100,-100,-2],[100,-100,-2],[0,100,-2]]}},
        "geometry":{"triangle":{"attributes":{"POSITION":"p"},"indices":{"type":"u32","data":[0,1,2]}}},
        "nodes":[{"type":"camera","material":{"program":"camera"}},{"type":"mesh","geometry":"triangle","materials":["bad"]}],
        "composition":{"space":"3d","compositor":[{"program":"filter"}]},"render":{"fps":4,"duration":0.5,"resolution":[8,8]}
    }).to_string()).unwrap();
    let clay_frames = dir.join("clay-previs");
    let output = Command::new(support::binary())
        .arg("render").arg(&scene)
        .args(["--profile", "std/previs", "--set", "samples=1", "--out"]).arg(&clay_frames)
        .output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains("camera without a projective calibration"), "{stderr}");
    assert!(stderr.contains("drawn with a standard perspective lens"), "{stderr}");
    for file in ["000000.png", "000001.png", "meta.json"] {
        assert!(std::fs::metadata(clay_frames.join(file)).unwrap().len() > 0, "{file}");
    }
    // Omitting clay inherits the bundled rig, which skips lit material hooks.
    let inherited_previs = dir.join("inherited-previs.json");
    std::fs::write(&inherited_previs, r#"{"version":3,"base":"std/previs","reconstruct":"none"}"#).unwrap();
    let output = Command::new(support::binary())
        .arg("render").arg(&scene)
        .arg("--profile").arg(&inherited_previs)
        .args(["--set", "samples=1", "--out"]).arg(dir.join("inherited-previs"))
        .output().unwrap();
    assert_eq!(output.status.code(), Some(0), "{}", String::from_utf8_lossy(&output.stderr));

    // Clear the inherited rig so the lit hook reaches the deliberately poisoned frame.
    let lit_previs = dir.join("lit-previs.json");
    std::fs::write(&lit_previs, r#"{"version":3,"base":"std/previs","shading":"material","fragment":null,"reconstruct":"none"}"#).unwrap();
    let lit_previs = lit_previs.to_str().unwrap();
    for (profile, label) in [(lit_previs, "lit-previs"), ("std/final", "std-final"), ("std/path", "std-path")] {
    for diagnostics in [false, true] {
        let frames = dir.join(format!("{label}-{diagnostics}"));
        let video=dir.join("marker.mp4");
        let exr=dir.join("linear-%06d.exr");
        let mut command = Command::new(support::binary());
        command.arg("render").arg(&scene).args(["--profile", profile, "--set", "samples=1", "--out"]).arg(&frames);
        if diagnostics { command.args(["--diagnostics","--png-depth","16"]); }
        if profile=="std/path" && diagnostics {command.arg("--out").arg(&video).arg("--out").arg(&exr);}
        let output = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        if profile != "std/path" {
            // Raster falls back to a perspective lens and reaches the deliberately poisoned frame.
            assert_eq!(output.status.code(), Some(4), "{label}: {stderr}");
            assert!(stderr.contains("camera without a projective calibration"), "{label}: {stderr}");
            assert!(stderr.contains("drawn with a standard perspective lens"), "{label}: {stderr}");
            assert!(stderr.contains("non-finite scene-linear radiance"), "{label}: {stderr}");
            assert!(!frames.join("000000.png").exists(), "{label} published invalid radiance");
            assert!(!frames.join("meta.json").exists(), "{label} published an incomplete receipt");
            continue;
        }
        assert!(output.status.success(), "{stderr}");
        let metadata: serde_json::Value = serde_json::from_slice(&std::fs::read(frames.join("meta.json")).unwrap()).unwrap();
        assert_eq!(metadata["frames"][0]["dropped_light_samples"], 64, "{metadata}");
        assert_eq!(metadata["frames"][1]["dropped_light_samples"], 0, "counter resets between exposures: {metadata}");
        assert_eq!(metadata["frames"][0]["invalid_pixel_count"],64);
        assert_eq!(metadata["frames"][0]["invalid_pixels"]["camera"]["coordinates"].as_array().unwrap().len(),32);
        assert_eq!(metadata["frames"][1]["invalid_pixel_count"],0);
        assert_eq!(stderr.lines().filter(|line| {
            line.starts_with("WARNING:") && line.contains("non-finite camera/light samples")
        }).count(), 1, "{stderr}");
        assert_eq!(metadata["warnings"].as_array().unwrap().iter().filter(|warning| {
            warning["code"] == "nonfinite_samples"
        }).count(), 1, "{metadata}");
        assert!(stderr.contains("first frame 0 camera ("),"{stderr}");
        assert!(stderr.contains("64 pixels") && stderr.contains("marked magenta"),"{stderr}");
        assert!(decode_rgba(&frames.join("000000.png")).chunks_exact(4).all(|p|p==[255,0,255,255]));
        assert!(decode_rgba(&frames.join("000001.png")).chunks_exact(4).all(|p|p!=[255,0,255,255]));
        if profile=="std/path" && diagnostics {
            assert!(decode_rgba(&dir.join("linear-000000.exr")).chunks_exact(4).all(|p|p==[255,0,255,255]));
            let decoded=decode_rgba(&video);
            assert_eq!(decoded.len(),8*8*4*2);
            assert!(decoded[..8*8*4].chunks_exact(4).all(|p|p[0]>=245 && p[1]<=10 && p[2]>=245));
            assert!(decoded[8*8*4..].chunks_exact(4).all(|p|p[0]<245 || p[2]<245));
        }
        for frame in 0..2 { assert!(frames.join(format!("{frame:06}.png")).exists()); }
        if diagnostics {
            let timing: serde_json::Value = serde_json::from_slice(&std::fs::read(frames.join("timings.json")).unwrap()).unwrap();
            assert_eq!(timing["samples"][0]["dropped_light_samples"], 64);
            assert_eq!(timing["samples"][1]["dropped_light_samples"], 0);
        }
    }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[cfg(unix)]
#[ignore = "renders images; requires a supported GPU and pinned Slang"]
fn file_program_imports_ignore_unreadable_scene_descendants() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("vork-import-directories-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("palette.slang"), "public float3 palette(){return float3(0.2,0.4,0.8);}").unwrap();
    std::fs::write(dir.join("surface.slang"), "import palette; struct Inputs{}; Closure surface(ShadingContext ctx, Inputs inputs){return unlit(palette());}").unwrap();
    std::fs::write(dir.join("scene.json"), serde_json::json!({
        "version":2,
        "programs":{"paint":{"file":"surface.slang"}},
        "nodes":[{"type":"camera","translation":[0,0,3],"target":[0,0,0]},
            {"type":"mesh","geometry":{"std":"rounded_box"},"materials":[{"program":"paint"}]}],
        "render":{"resolution":[16,16]}
    }).to_string()).unwrap();
    let mut blocked_directories = Vec::new();
    let mut renders = Vec::new();
    for (index, layout) in ["blocked", "one/two/blocked", "home/Library"].iter().enumerate() {
        let shot = dir.join(index.to_string());
        std::fs::create_dir(&shot).unwrap();
        for file in ["palette.slang", "surface.slang", "scene.json"] {
            std::fs::copy(dir.join(file), shot.join(file)).unwrap();
        }
        let blocked = shot.join(layout);
        std::fs::create_dir_all(&blocked).unwrap();
        std::fs::set_permissions(&blocked, std::fs::Permissions::from_mode(0)).unwrap();
        blocked_directories.push(blocked);
        for relative in [false, true] {
            let output_directory = dir.join(format!("output-{index}-{relative}"));
            std::fs::create_dir(&output_directory).unwrap();
            let image = output_directory.join("frame.png");
            let child = Command::new(env!("CARGO_BIN_EXE_vork"))
                .current_dir(&shot)
                .env("VORK_CACHE_DIR", dir.join(format!("cache-{index}-{relative}")))
                .arg("render").arg(if relative { "scene.json".into() } else { shot.join("scene.json") })
                .args(["--profile", "std/draft", "--set", "samples=1", "--set", "denoise=false", "--out"])
                .arg(&image).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::piped())
                .spawn().unwrap();
            renders.push((layout, relative, image, child));
        }
    }
    // Run the six independent cold renders together. Keep permissions blocked
    // until every process exits, including both path spellings of each scene.
    let outputs: Vec<_> = renders.into_iter().map(|(layout, relative, image, child)| {
        (layout, relative, image, child.wait_with_output().unwrap())
    }).collect();
    for blocked in blocked_directories {
        std::fs::set_permissions(blocked, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    for (layout, relative, image, output) in outputs {
        assert!(output.status.success(), "{layout}, relative={relative}: {}", String::from_utf8_lossy(&output.stderr));
        assert!(image.exists());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "renders images; requires a real GPU and pinned Slang"]
fn finite_fog_cutouts_render_without_lost_paths() {
    let dir = std::env::temp_dir().join(format!("vork-fog-warnings-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let positions: Vec<_> = (0..4096).flat_map(|i| {
        let z = -(i as f32) * 0.001;
        [[-10., -10., z], [10., -10., z], [0., 10., z]]
    }).collect();
    let mut scene = serde_json::json!({
        "version":2, "render":{"resolution":[8,8],"fps":4,"duration":0.5},
        "buffers":{"p":{"type":"vec3","data":positions}},
        "geometry":{"cutouts":{"attributes":{"POSITION":"p"}}},
        "programs":{"fog":{"source":include_str!("../../vork-render/tests/fixtures/fog-constant.slang")}},
        "materials":{
            "fog":{"program":"fog","inputs":{"absorption":[0.01,0.01,0.01],"scattering":[0,0,0]}},
            "cutout":{"inputs":{"geometry_opacity":0.1,"alpha_cutoff":0.5}}
        },
        "nodes":[{"type":"camera","translation":[0,0,2]},
            {"type":"light","shape":"environment","medium":"fog"},
            {"type":"mesh","geometry":"cutouts","materials":["cutout"]}]
    });
    for clean in [false, true] {
        if clean { scene["nodes"].as_array_mut().unwrap().pop(); }
        let path = dir.join("scene.json");
        std::fs::write(&path, scene.to_string()).unwrap();
        for sequence in [false, true] {
            let destination = dir.join(if sequence {"frames"} else {"still.png"});
            let output = Command::new(support::binary())
                .arg("render").arg(&path).args(["--profile", "std/path", "--set", "samples=1", "--set", "denoise=false", "--out"])
                .arg(&destination).output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{stderr}");
            let meta = if sequence {destination.join("meta.json")} else {dir.join("still.png.meta.json")};
            let metadata: serde_json::Value = serde_json::from_slice(&std::fs::read(meta).unwrap()).unwrap();
            let warnings = metadata["warnings"].as_array().unwrap();
            let frames = metadata["frames"].as_array().unwrap();
            assert!(warnings.iter().all(|w| w["code"] == "near_black_frame"), "{metadata}");
            assert!(!stderr.contains("[fog_watchdog]"), "{stderr}");
            for frame in frames {
                assert_eq!(frame["terminated_medium_paths"], 0, "finite cutouts lost camera samples: {metadata}");
                assert_eq!(frame["discarded_medium_radiance"], 0.0, "{metadata}");
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "renders images; requires a real GPU and pinned Slang"]
fn nonfinite_path_warnings_match_actual_drops_and_reset_between_frames() {
    let dir = std::env::temp_dir().join(format!("vork-path-warnings-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.json");
    // A non-origin AOV patch produces real non-finite camera samples on frame 0.
    // The same program is finite on frame 1.
    std::fs::write(&scene, serde_json::json!({
        "version":2, "render":{"resolution":[64,64],"fps":4,"duration":0.5,
            "aovs":[{"name":"bad","type":"value"}]},
        "buffers":{"p":{"type":"vec3","data":[[0,0,0],[0.03125,0,0],[0.03125,0.03125,0],[0,0.03125,0]]}},
        "geometry":{"quad":{"attributes":{"POSITION":"p"},"indices":{"type":"u32","data":[0,1,2,0,2,3]}}},
        "programs":{"bad":{"source":"import vork; struct Inputs { Aov value; }; Closure surface(ShadingContext c, Inputs i) { return unlit(float3(.4)); } void aov(ShadingContext c, Inputs i, inout AovOutputs o) { write_aov(o,i.value,c.time<.1 ? asfloat(0x7fc00000u) : .5); }"}},
        "materials":{"bad":{"program":"bad","inputs":{"value":{"aov":"bad"}}}},
        "nodes":[{"type":"camera","translation":[0,0,2],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2}}},
            {"type":"light","shape":"environment","color":[0.18,0.18,0.18]},
            {"type":"mesh","geometry":"quad","materials":["bad"]}]
    }).to_string()).unwrap();
    for sequence in [false, true] {
        let destination = dir.join(if sequence {"frames"} else {"still.png"});
        let output = Command::new(support::binary())
            .arg("render").arg(&scene).args(["--profile", "std/path", "--set", if sequence {"samples=4"} else {"samples=1"}, "--set", if sequence {"denoise=true"} else {"denoise=false"}, "--channels", "all", "--out"])
            .arg(&destination).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let meta = if sequence {destination.join("meta.json")} else {dir.join("still.png.meta.json")};
        let metadata: serde_json::Value = serde_json::from_slice(&std::fs::read(meta).unwrap()).unwrap();
        let count = metadata["frames"][0]["dropped_path_samples"].as_u64().unwrap();
        assert!(count > 0, "fixture must trigger real path drops: {metadata}");
        let coordinates=metadata["frames"][0]["invalid_pixels"]["camera"]["coordinates"].as_array().unwrap();
        assert!(!coordinates.is_empty());
        assert!(coordinates.iter().all(|p|p[0].as_u64().unwrap()>0 && p[1].as_u64().unwrap()>0));
        let image=if sequence {destination.join("000000.png")} else {destination.clone()};
        let rgba=decode_rgba(&image);
        for xy in coordinates {
            let pixel=(xy[1].as_u64().unwrap()*64+xy[0].as_u64().unwrap()) as usize;
            assert_eq!(&rgba[pixel*4..pixel*4+4],&[255,0,255,255]);
        }
        assert_eq!(rgba.chunks_exact(4).filter(|p|*p==[255,0,255,255]).count() as u64,
            metadata["frames"][0]["invalid_pixel_count"].as_u64().unwrap(),"valid neighbours must remain unmarked");
        assert_eq!(stderr.matches("WARNING:").count(),1,"{stderr}");
        assert_eq!(metadata["warnings"][0]["code"],"nonfinite_samples","{metadata}");
        assert!(stderr.contains("first frame 0 camera ("),"{stderr}");
        assert!(stderr.contains("marked magenta") && stderr.contains("frames[].invalid_pixels"),"{stderr}");
        if sequence {
            assert_eq!(metadata["frames"][1]["dropped_path_samples"], 0);
            assert_eq!(metadata["frames"][1]["invalid_pixel_count"],0);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "renders images; requires a GPU, pinned Slang, OIDN and ffmpeg"]
fn invalid_capture_pixels_keep_named_coordinates_after_filtering() {
    let dir=std::env::temp_dir().join(format!("vork-invalid-capture-{}",std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scene=dir.join("scene.json");
    std::fs::write(&scene,serde_json::json!({
        "version":2,
        "programs":{
            "bad":{"source":"import vork; struct Inputs {}; Closure surface(ShadingContext c,Inputs i){return unlit(float3(0.));} Closure lit(ShadingContext c,Inputs i,Lighting l){return unlit(c.time<.1 ? float3(asfloat(0x7f800000u)) : float3(0.));}"},
            "filter":{"source":"struct Inputs {}; float4 composite(CompositeContext c,Inputs i){return compositor_sample(c.uv)*float4(.2,.5,.7,1.);}"},
            "copy":{"source":"struct Inputs {Image source;}; float4 composite(CompositeContext c,Inputs i){return compositor_sample(i.source,c.uv);}"}
        },
        "images":{"feed":{"composition":{"compositor":[{"program":"filter"}]},"render":{"camera":"capture","resolution":[8,8]}}},
        "materials":{"bad":{"program":"bad"}},
        "buffers":{"p":{"type":"vec3","data":[[-100,-100,-2],[100,-100,-2],[0,100,-2]]}},
        "geometry":{"triangle":{"attributes":{"POSITION":"p"},"indices":{"type":"u32","data":[0,1,2]}}},
        "nodes":[{"type":"camera","name":"main","target":[0,0,1]},{"type":"camera","name":"capture"},
            {"type":"mesh","geometry":"triangle","materials":["bad"]}],
        "composition":{"space":"3d","view":{"program":"std/standard","inputs":{}},"compositor":[{"program":"copy","inputs":{"source":{"image":"feed"}}}]},"render":{"camera":"main","fps":4,"duration":0.5,"resolution":[16,8]}
    }).to_string()).unwrap();
    let frames=dir.join("frames");
    // The receiver fills the capture camera's image. The main camera faces away.
    let output=Command::new(support::binary())
        .arg("render").arg(&scene).args(["--profile","std/path","--set","samples=1","--out"]).arg(&frames).output().unwrap();
    let stderr=String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(),"{stderr}");
    let metadata:serde_json::Value=serde_json::from_slice(&std::fs::read(frames.join("meta.json")).unwrap()).unwrap();
    let pixels=metadata["frames"][0]["invalid_pixels"]["image:feed"]["coordinates"].as_array().unwrap();
    assert_eq!(pixels.len(),32,"{metadata}");
    assert_eq!(metadata["frames"][0]["invalid_pixels"]["image:feed"]["count"],64);
    assert_eq!(metadata["frames"][0]["invalid_pixel_count"],64,"only the sampled image sees the bad material");
    assert!(metadata["frames"][0]["invalid_pixels"]["camera"].is_null(),"main beauty must get its marker from image publication");
    assert!(pixels.iter().all(|p|p[0].as_u64().unwrap()<8 && p[1].as_u64().unwrap()<8));
    assert_eq!(metadata["frames"][1]["invalid_pixel_count"],0,"{metadata}");
    let rgba=decode_rgba(&frames.join("000000.png"));
    assert_eq!(rgba.len(),16*8*4);
    // The capture's marker reaches the main picture as colour, through the view and its output dither.
    let marked=|p:&[u8]|p[0]>=254 && p[1]<=1 && p[2]>=254 && p[3]==255;
    assert!(rgba.chunks_exact(4).all(marked));
    assert!(decode_rgba(&frames.join("000001.png")).chunks_exact(4).all(|p|!marked(p)));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "renders canvas text; requires a real GPU, pinned Slang and ffmpeg"]
fn canvas_text_stroke_is_centred_and_paints_over_fill() {
    let dir = std::env::temp_dir().join(format!("vork-canvas-stroke-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.json");
    let image = dir.join("stroke.png");
    let font = dir.join("font.ttf");
    std::fs::write(&font, include_bytes!("../../vork-std/tests/fonts/LiberationSans-Regular.ttf")).unwrap();
    std::fs::write(&scene, serde_json::json!({"version":2,"composition":{"space":"2d"},
        "render":{"resolution":[600,300],"background":"white"},"nodes":[
            {"type":"text","name":"plain","content":"I","font":font,"font-size":200,"fill":"black","translation":[50,20,0]},
            {"type":"text","name":"filled","content":"I","font":font,"font-size":200,"fill":"black","stroke":"red","stroke-width":10,"translation":[200,20,0]},
            {"type":"text","name":"outline","content":"I","font":font,"font-size":200,"fill":"none","stroke":"red","stroke-width":10,"translation":[350,20,0]}
        ]}).to_string()).unwrap();
    let output = Command::new(support::binary())
        .arg("render").arg(&scene).arg("--out").arg(&image).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let rgba = decode_rgba(&image);
    let pixel = |x: usize, y: usize| &rgba[(y * 600 + x) * 4..(y * 600 + x) * 4 + 4];
    let rows: Vec<_> = (0..300).filter(|&y| (0..150).any(|x| pixel(x,y)[0] < 128)).collect();
    let y = rows[rows.len()/2];
    let bounds = |lo: usize, hi: usize| {
        let ink: Vec<_> = (lo..hi).filter(|&x| pixel(x,y)[1] < 128).collect();
        (*ink.first().unwrap() as i32, *ink.last().unwrap() as i32)
    };
    let plain = bounds(0,150);
    for (lo, hi, offset) in [(150,300,150), (300,450,300)] {
        let b = bounds(lo,hi);
        assert!((b.0 - offset - (plain.0 - 5)).abs() <= 1, "left half-width: plain {plain:?}, stroke {b:?}");
        assert!((b.1 - offset - (plain.1 + 5)).abs() <= 1, "right half-width: plain {plain:?}, stroke {b:?}");
        for x in [plain.0 + offset + 2, plain.1 + offset - 2] {
            let p = pixel(x as usize,y);
            assert!(p[0] > 220 && p[1] < 30 && p[2] < 30, "stroke's inner half must be red over the fill: {p:?}");
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "renders images; requires a real GPU and pinned Slang"]
fn previs_clay_ignores_material_lighting() {
    let dir = std::env::temp_dir().join(format!("vork-previs-emission-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.json");
    let mut value=serde_json::json!({"version":2,
        "materials":{"source":{"inputs":{"base_weight":0,"specular_weight":0,"emission_luminance":683}},
            "receiver":{"inputs":{"specular_weight":0}}},
        "nodes":[{"type":"camera","translation":[0,0,5]},
            {"name":"source","type":"mesh","geometry":{"std":"rounded_box","size":[1,1,1],"radius":0},"materials":["source"],"translation":[0,0,2]},
            {"name":"receiver","type":"mesh","geometry":{"std":"rounded_box","size":[4,4,1],"radius":0},"materials":["receiver"]}],
        "render":{"resolution":[32,32]}});
    let mut reference = None;
    for (lit,raw) in [(true,false),(false,false),(true,true)] {
        value["materials"]["receiver"]["inputs"]["base_weight"]=i32::from(lit).into();
        std::fs::write(&scene,value.to_string()).unwrap();
        let image=dir.join(if raw {"raw.png"} else if lit {"lit.png"} else {"unlit.png"});
        let mut command=Command::new(env!("CARGO_BIN_EXE_vork"));
        command.arg("render").arg(&scene).args(["--profile","std/previs","--set","resolution=32x32","--out"]).arg(&image);
        if raw {command.args(["--set","denoise=false"]);}
        let output=command.output().unwrap();
        let stderr=String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success() && image.exists(),"{stderr}");
        assert!(!stderr.contains("WARNING:"), "{stderr}");
        let pixels = decode_rgba(&image);
        assert!(pixels.chunks_exact(4).any(|p| p[0] > 20 && p[0] == p[1] && p[1] == p[2]));
        if let Some(previous) = reference.replace(pixels.clone()) {
            assert!(pixels == previous, "clay must ignore the receiver material");
        }
        let metadata:serde_json::Value=serde_json::from_slice(&std::fs::read(dir.join(format!("{}.meta.json",image.file_name().unwrap().to_str().unwrap()))).unwrap()).unwrap();
        if raw {assert_eq!(metadata["render_settings"]["denoise"],false,"explicit denoise=false must win: {metadata}");}
        let notices=metadata["warnings"].as_array().unwrap();
        assert!(notices.is_empty(), "{metadata}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "renders images; requires a real GPU and pinned Slang"]
fn openpbr_scatter_uses_path_transport_and_warns_on_raster() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;

    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let binary = std::env::var("VORK_TEST_BIN")
        .or_else(|_| std::env::var("VORK_BIN"))
        .unwrap_or_else(|_| env!("CARGO_BIN_EXE_vork").into());
    let stderr_path = dir.join("session.stderr");
    let mut child = Command::new(&binary)
        .arg("session")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(std::fs::File::create(&stderr_path).unwrap())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut send = |request: serde_json::Value| -> serde_json::Value {
        writeln!(stdin, "{request}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };

    let mut value = serde_json::json!({"version":2,
        "materials":{"paint":{"inputs":{"base_color":[0.6,0.2,0.1],"transmission_weight":0.3,"transmission_depth":1}}},
        "nodes":[{"type":"camera","translation":[0,0,5]},
            {"type":"light","shape":"environment"},
            {"name":"box","type":"mesh","geometry":{"std":"rounded_box","size":[2,2,2],"radius":0.2},"materials":["paint"]}],
        "render":{"resolution":[32,32]}});
    let mut req_id = 1u64;
    let mut stderr_offset = 0usize;
    for profile in ["std/previs", "std/draft", "std/final", "std/path"] {
        let mut reference = None;
        for (case, additions, warn) in [
            ("absent", serde_json::json!({}), false),
            ("neutral", serde_json::json!({"base_diffuse_roughness":0,"transmission_scatter":[0,0,0],"transmission_scatter_anisotropy":0}), false),
            ("rough", serde_json::json!({"base_diffuse_roughness":0.5}), true),
            ("scatter", serde_json::json!({"transmission_scatter":[0.2,0.4,0.6]}), true),
            ("anisotropy", serde_json::json!({"transmission_scatter_anisotropy":-0.5}), true),
            ("combined", serde_json::json!({"base_diffuse_roughness":1,"transmission_scatter":[0.2,0.4,0.6],"transmission_scatter_anisotropy":1}), true),
        ] {
            value["materials"]["paint"]["inputs"] = serde_json::json!({"base_color":[0.6,0.2,0.1],"transmission_weight":0.3,"transmission_depth":1});
            value["materials"]["paint"]["inputs"].as_object_mut().unwrap().extend(additions.as_object().unwrap().clone());
            let opened = send(serde_json::json!({"id": req_id, "op": "open", "document": value, "base": dir}));
            req_id += 1;
            assert_eq!(opened["ok"], true, "{profile} {case}: {opened}");
            let image = dir.join(format!("{}-{case}.png", profile.replace('/', "-")));
            let reply = send(serde_json::json!({
                "id": req_id, "op": "render", "profile": profile, "at": 0,
                "set": {"samples": 4, "seed": 42, "denoise": false}, "out": image
            }));
            req_id += 1;
            let all_stderr = std::fs::read(&stderr_path).unwrap();
            let stderr = String::from_utf8_lossy(&all_stderr[stderr_offset..]);
            stderr_offset = all_stderr.len();
            assert!(reply["ok"] == true && image.exists(), "{profile} {case}: {reply} {stderr}");
            let warn = warn && (profile != "std/path" || matches!(case, "rough" | "combined"));
            let diagnostic = if profile == "std/path" {
                "WARNING: material paint: base_diffuse_roughness uses Lambert diffuse"
            } else {
                "WARNING: material paint: OpenPBR approximation for "
            };
            assert_eq!(stderr.lines().filter(|line| line.starts_with(diagnostic)).count(),
                usize::from(warn), "{profile} {case}: {stderr}");
            let metadata: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join(format!("{}.meta.json", image.file_name().unwrap().to_str().unwrap()))).unwrap()).unwrap();
            let warnings: Vec<_> = metadata["warnings"].as_array().unwrap().iter().filter(|w| w["code"] == "openpbr_approximation").collect();
            assert_eq!(warnings.len(), usize::from(warn));
            if warn { assert_eq!(warnings[0]["requested"]["material"], "paint"); }
            let pixels = decode_rgba(&image);
            if let Some(reference) = &reference {
                if profile == "std/path" && matches!(case, "scatter" | "combined") {
                    assert_ne!(&pixels, reference, "{profile} {case}");
                } else {
                    assert_eq!(&pixels, reference, "{profile} {case}");
                }
            }
            else { assert!(pixels.chunks_exact(4).any(|p| p[0] > 0), "empty fixture"); reference = Some(pixels); }
        }
    }
    assert_eq!(send(serde_json::json!({"id": req_id, "op": "close"}))["ok"], true);
    assert!(child.wait().unwrap().success());
}

#[test]
#[ignore = "renders images; requires a GPU, pinned Slang and ffmpeg"]
fn authored_nonfinite_normals_keep_the_unperturbed_frame_and_name_the_source() {
    let dir = tempfile::tempdir().unwrap();
    let scene_path = dir.path().join("scene.json");
    let source = r#"
        import vork;
        struct Inputs { bool invalid = false; };
        Closure surface(ShadingContext c, Inputs i) {
            Closure result = {};
            result.base_color = float3(.27, .53, .14);
            result.coat_weight = .3;
            if (i.invalid && c.POSITION.y > 0.) {
                result.geometry_normal = float3(asfloat(0x7fc00000u), 0., 1.);
                result.geometry_coat_normal = float3(0., asfloat(0x7f800000u), 1.);
            }
            return result;
        }
    "#;
    let scene = serde_json::json!({
        "version": 2,
        "programs": {"grain": {"source": source}},
        "materials": {"varnish": {"program": "grain"}, "clean": {"program": "grain"}},
        "nodes": [
            {"type": "camera"},
            {"type": "light", "shape": "environment", "color": [1,1,1]},
            {"type": "mesh", "name": "table", "geometry": {"std": "sphere"}, "translation": [-0.65,0,-4], "materials": ["varnish"]},
            {"type": "mesh", "name": "chair", "geometry": {"std": "sphere"}, "translation": [0.65,0,-4], "materials": ["clean"]}
        ],
        "render": {"resolution": [32, 24]}
    });
    for profile in ["std/path", "std/final"] {
        let render = |invalid| {
            let destination = dir.path().join(if invalid { "invalid.png" } else { "control.png" });
            let mut scene = scene.clone();
            scene["materials"]["varnish"]["inputs"]["invalid"] = serde_json::json!(invalid);
            std::fs::write(&scene_path, scene.to_string()).unwrap();
            let output = Command::new(support::binary()).arg("render").arg(&scene_path)
                .args(["--profile", profile, "--set", "samples=1", "--set", "denoise=false", "--set", "seed=31", "--out"])
                .arg(&destination).output().unwrap();
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(output.status.success(), "{profile}: {stderr}");
            (decode_rgba(&destination), stderr)
        };
        let (control, control_stderr) = render(false);
        assert!(!control_stderr.contains("returned a non-finite normal"), "{control_stderr}");
        let (recovered, stderr) = render(true);
        assert_eq!(recovered, control, "{profile}: fallback must match the unperturbed render");
        assert!(recovered.chunks_exact(4).all(|pixel| pixel != [255, 0, 255, 255]));
        assert_eq!(stderr.matches("returned a non-finite normal").count(), 1, "{stderr}");
        for name in ["varnish", "grain", "table"] {
            assert!(stderr.contains(name), "{stderr}");
        }
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("invalid.png.meta.json")).unwrap()
        ).unwrap();
        assert_eq!(meta["frames"][0]["invalid_pixel_count"], 0, "{meta}");
        let warnings: Vec<_> = meta["warnings"].as_array().unwrap().iter()
            .filter(|warning| warning["code"] == "authored_normal_nonfinite").collect();
        assert_eq!(warnings.len(), 1, "{meta}");
        assert_eq!(warnings[0]["requested"], serde_json::json!({
            "object": "table", "material": "varnish", "program": "grain"
        }));
    }
}

#[test]
#[ignore = "renders images; requires a GPU and pinned Slang"]
fn authored_normal_warning_names_the_marked_member_of_a_batched_draw() {
    check_authored_normal_warning_sources(false, &[("right", "varnish")]);
}

#[test]
#[ignore = "renders images; requires a GPU and pinned Slang"]
fn authored_normal_warnings_preserve_identical_material_bindings() {
    check_authored_normal_warning_sources(true, &[("left", "paint"), ("right", "varnish")]);
}

fn check_authored_normal_warning_sources(distinct_materials: bool, expected: &[(&str, &str)]) {
    let dir = tempfile::tempdir().unwrap();
    let scene_path = dir.path().join("scene.json");
    let destination = dir.path().join("frame.png");
    let source = r#"
        import vork;
        struct Inputs {};
        Closure surface(ShadingContext c, Inputs i) {
            Closure result = {};
            result.base_color = float3(.27, .53, .14);
            if (BAD_NORMAL) {
                result.geometry_normal = float3(asfloat(0x7fc00000u), 0., 1.);
            }
            return result;
        }
    "#.replace("BAD_NORMAL", if distinct_materials { "abs(c.POSITION.x) > .1" } else { "c.POSITION.x > 0." });
    let mut scene = serde_json::json!({
        "version": 2,
        "programs": {"grain": {"source": source}},
        "materials": {"varnish": {"program": "grain"}},
        "nodes": [
            {"type": "camera"},
            {"type": "light", "shape": "environment", "color": [1,1,1]},
            {"type": "mesh", "name": "left", "geometry": {"std": "sphere", "radius": 0.45}, "translation": [-0.65,0,-4], "materials": ["varnish"]},
            {"type": "mesh", "name": "right", "geometry": {"std": "sphere", "radius": 0.45}, "translation": [0.65,0,-4], "materials": ["varnish"]}
        ],
        "render": {"resolution": [32, 24]}
    });
    if distinct_materials {
        scene["materials"]["paint"] = scene["materials"]["varnish"].clone();
        scene["nodes"][2]["materials"][0] = serde_json::json!("paint");
    }
    std::fs::write(&scene_path, scene.to_string()).unwrap();
    for profile in ["std/path", "std/final"] {
        let output = Command::new(support::binary()).arg("render").arg(&scene_path)
            .args(["--profile", profile, "--set", "samples=1", "--set", "denoise=false", "--set", "seed=31", "--out"])
            .arg(&destination).output().unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success(), "{profile}: {stderr}");
        let reported: Vec<_> = stderr.lines()
            .filter(|line| line.contains("returned a non-finite normal")).collect();
        assert_eq!(reported.len(), expected.len(), "{profile}: {stderr}");
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("frame.png.meta.json")).unwrap()
        ).unwrap();
        let warnings: Vec<_> = meta["warnings"].as_array().unwrap().iter()
            .filter(|warning| warning["code"] == "authored_normal_nonfinite").collect();
        assert_eq!(warnings.len(), expected.len(), "{profile}: {meta}");
        for &(object, material) in expected {
            assert!(reported.iter().any(|line| line.contains(
                &format!("material {material:?}, program \"grain\", object {object:?}")
            )), "{profile}: {stderr}");
            assert!(warnings.iter().any(|warning| warning["requested"] == serde_json::json!({
                "object": object, "material": material, "program": "grain"
            })), "{profile}: {meta}");
        }
        std::fs::remove_file(&destination).unwrap();
    }
}

#[test]
#[ignore = "publishes and renders takes; requires a supported GPU and pinned Slang"]
fn simulation_take_refuses_nonfinite_values_at_the_producing_tick() {
    let test = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/sim_nonfinite_takes.py");
    assert!(Command::new("python3")
        .arg(test)
        .env("VORK_BIN", support::binary())
        .status().expect("run take publication checks").success());
}

// Sizzle's origami wood normalised a zero-length tangent. A NaN tangent (base or
// coat) on an anisotropic closure must keep the unperturbed tangent like a NaN
// normal does, instead of turning paths magenta (path) or refusing the frame (final).
#[test]
#[ignore = "renders images; requires a GPU, pinned Slang and ffmpeg"]
fn authored_nonfinite_tangents_keep_the_unperturbed_frame_and_name_the_source() {
    let dir = tempfile::tempdir().unwrap();
    let scene_path = dir.path().join("scene.json");
    let source = r#"
        import vork;
        struct Inputs { bool invalid = false; };
        Closure surface(ShadingContext c, Inputs i) {
            Closure result = {};
            result.base_color = float3(.45, .28, .15);
            result.specular_roughness = .3;
            result.specular_roughness_anisotropy = .6;
            result.coat_weight = .4;
            result.coat_roughness = .2;
            result.coat_roughness_anisotropy = .5;
            if (i.invalid) {
                float3 t = c.TANGENT.xyz * 0.;
                result.geometry_tangent = normalize(t);
                result.geometry_coat_tangent = float3(asfloat(0x7f800000u), 0., 0.);
            }
            return result;
        }
    "#;
    let scene = serde_json::json!({
        "version": 2,
        "programs": {"wood": {"source": source}},
        "materials": {"wood": {"program": "wood"}},
        "nodes": [
            {"type": "camera"},
            {"type": "light", "shape": "environment", "color": [1,1,1]},
            {"type": "light", "shape": "point", "radius": 0.2, "energy": 40, "translation": [1,2,-2]},
            {"type": "mesh", "name": "table", "geometry": {"std": "sphere"}, "translation": [0,0,-4], "materials": ["wood"]}
        ],
        "render": {"resolution": [32, 24]}
    });
    for profile in ["std/path", "std/final"] {
        let render = |invalid| {
            let destination = dir.path().join(if invalid { "invalid.png" } else { "control.png" });
            let mut scene = scene.clone();
            scene["materials"]["wood"]["inputs"] = serde_json::json!({"invalid": invalid});
            std::fs::write(&scene_path, scene.to_string()).unwrap();
            let output = Command::new(support::binary()).arg("render").arg(&scene_path)
                .args(["--profile", profile, "--set", "samples=4", "--set", "denoise=false", "--set", "seed=31", "--out"])
                .arg(&destination).output().unwrap();
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(output.status.success(), "{profile}: {stderr}");
            (decode_rgba(&destination), stderr)
        };
        let (control, control_stderr) = render(false);
        assert!(!control_stderr.contains("non-finite"), "{control_stderr}");
        let (recovered, stderr) = render(true);
        assert!(recovered.chunks_exact(4).all(|pixel| pixel != [255, 0, 255, 255]), "{profile}: magenta pixels");
        // The fallback is the control's own tangent: the same picture within noise.
        let mean = recovered.iter().zip(&control).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / control.len() as f64;
        assert!(mean < 1., "{profile}: mean difference {mean} from the unperturbed render");
        assert_eq!(stderr.matches("returned a non-finite normal or tangent").count(), 1, "{stderr}");
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("invalid.png.meta.json")).unwrap()
        ).unwrap();
        assert_eq!(meta["frames"][0]["invalid_pixel_count"], 0, "{meta}");
        let warnings: Vec<_> = meta["warnings"].as_array().unwrap().iter()
            .filter(|warning| warning["code"] == "authored_normal_nonfinite").collect();
        assert_eq!(warnings.len(), 1, "{meta}");
        assert_eq!(warnings[0]["requested"], serde_json::json!({
            "object": "table", "material": "wood", "program": "wood"
        }));
    }
}

#[test]
#[ignore = "publishes rigid takes; requires a supported GPU and pinned Slang"]
fn rigid_take_reports_each_uncertified_island_in_stderr_and_index() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let walls = [0.0, 2.0].into_iter().enumerate().flat_map(|(lane, centre)| {
        [-1.0, 1.0].into_iter().enumerate().map(move |(side, sign)| {
            let name = format!("wall_{lane}_{side}");
            // A shallow pinch can admit the rest of the tick after contact
            // solving. Start with deeper overlaps so both islands spend their
            // sweep budget.
            let start = [centre + sign * 0.20, 0.0, 0.0];
            let end = [centre + sign * 0.15, 0.0, 0.0];
            json!({"type":"mesh","geometry":name,"name":name,"translation":start,
                "animation":[{"tracks":[{"path":["translation"],"keys":[[0,start],["1/240",end]]}]}]})
        })
    }).collect::<Vec<_>>();
    let mut geometry = json!({"piece":{"std":"box","size":[0.5,0.5,0.5]}});
    let mut nodes = vec![json!({"type":"camera","name":"camera","translation":[1,1.4,4],"target":[1,0,0]})];
    let colliders = walls.iter().map(|node| {
        geometry[node["name"].as_str().unwrap()] = json!({"std":"box","size":[0.5,1,1]});
        json!({"node":node["name"],"shape":{"type":"box","size":[0.5,1,1]}})
    }).collect::<Vec<_>>();
    nodes.extend(walls);
    let bodies = [0, 2, 8].map(|x| json!({
        "geometry":"piece","translation":[x,0,0],"shape":{"type":"box","size":[0.5,0.5,0.5]}
    }));
    let request = json!({
        "scene":{"version":2,"geometry":geometry,"nodes":nodes,
            "render":{"duration":"1/240","fps":240,"resolution":[64,40]}},
        "options":{"name":"rig","gravity":[0,0,0],"sleep":false,"body":bodies,"collider":colliders}
    });
    let request_path = dir.path().join("request.json");
    std::fs::write(&request_path, request.to_string()).unwrap();
    let built = Command::new(support::binary()).current_dir(dir.path())
        .args(["sim", "rigid"]).arg(request_path).output().unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let reply: serde_json::Value = serde_json::from_slice(&built.stdout).unwrap();
    let scene = dir.path().join("scene.json");
    std::fs::write(&scene, reply["scene"].to_string()).unwrap();

    let take = dir.path().join("pinched.vtake");
    let publish = Command::new(support::binary()).args(["take", "publish"])
        .arg(scene).arg("--output").arg(&take).output().unwrap();
    let stderr = String::from_utf8(publish.stderr).unwrap();
    assert!(publish.status.success(), "{stderr}");
    let exhausted = stderr.lines().find(|line| line.contains(concat!(
        "rigid_sweeps_exhausted: solver \"rig\", ",
        "bodies [\"rig_pieces_0 (instance ID 0)\", \"rig_pieces_0 (instance ID 1)\"], ticks 1 through 1: advanced "
    )));
    assert!(exhausted.is_some_and(|line| line.ends_with("seconds uncertified")), "{stderr}");
    assert!(!stderr.contains("rigid_unresolved_impact"), "{stderr}");

    let reader = vork_take::Reader::open_archive(&take).unwrap();
    let intervals = reader.rigid_intervals().unwrap();
    let entry = intervals.iter().find(|entry| entry.tick == 1).unwrap();
    assert_eq!(entry.solver, "rig");
    assert_eq!(entry.outputs, ["rig_pieces_0"]);
    assert_eq!(entry.islands.iter().map(|island| island.id).collect::<Vec<_>>(), [0, 1]);
    for island in &entry.islands {
        assert_eq!(island.bodies, [island.id]);
        assert!(island.uncertified_seconds.is_some_and(|seconds| seconds > 0.003));
        assert!(island.limiting_elements.contains(&island.id));
    }
    // Capture writes only sweeps-exhausted notices; unresolved impacts are read from older takes.
    assert!(matches!(&entry.notices[..], [
        vork_take::RigidNotice::RigidSweepsExhausted { island: 0 },
        vork_take::RigidNotice::RigidSweepsExhausted { island: 1 },
    ]), "{:?}", entry.notices);
}

#[test]
#[ignore = "renders pictures; requires a supported GPU and pinned Slang"]
fn matched_panes_warn_only_when_a_crossing_is_truncated() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let scene = dir.path().join("scene.json");
    let mut control = None;
    // Each closed pane presents two interfaces. The two thin-walled box
    // faces use transparent depth independently of the six solid panes.
    for (solids, thin, limited) in [(1,0,false), (5,0,false), (6,0,false), (7,0,true), (6,1,false)] {
        let mut nodes = vec![
            json!({"type":"camera","translation":[0,0,5],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2.5}}}),
            json!({"type":"light","shape":"environment","energy":1}),
        ];
        for i in 0..(solids + thin) {
            nodes.push(json!({"type":"mesh","name":format!("pane-{i}"),"geometry":{"std":"box","size":[3,3,0.03]},
                "translation":[0,0,1.0-0.15*f64::from(i)],"materials":[{"inputs":{"base_color":[1,1,1],
                "transmission_weight":1,"transmission_color":[1,1,1],"specular_roughness":0,"specular_ior":1,
                "geometry_thin_walled":i < thin}}]}));
        }
        std::fs::write(&scene, json!({"version":2,"render":{"resolution":[32,32],"background":[1,1,1]},"nodes":nodes}).to_string()).unwrap();
        let image = dir.path().join(format!("panes-{solids}-{thin}.png"));
        let output = Command::new(support::binary()).arg("render").arg(&scene)
            .args(["--profile","std/path","--at","0","--out"]).arg(&image).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(image.with_extension("png.meta.json")).unwrap()).unwrap();
        let warning = meta["warnings"].as_array().unwrap().iter().find(|w| w["code"] == "transparent_crossing_limit");
        assert_eq!(warning.is_some(), limited, "{meta}");
        if let Some(warning) = warning { assert_eq!(warning["requested"]["node"], "pane-6"); }
        let picture = decode_rgba(&image);
        assert_eq!(picture.len(), 32 * 32 * 4);
        let expected = control.get_or_insert_with(|| picture.clone());
        assert_eq!(picture == *expected, !limited, "{solids} solid and {thin} thin panes");
    }
}

#[test]
#[ignore = "renders pictures; requires a supported GPU and pinned Slang"]
fn animation_crossing_limit_warnings_deduplicate_stderr_and_summary() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let scene = dir.path().join("scene.json");
    // 33 lower-priority liquid slabs inside a higher-priority glass shell produce
    // 66 submerged crossings (> the internal 64-crossing transparent/submerged limit)
    // on every frame of the animation while staying below the 12-crossing solid limit.
    let slabs: Vec<_> = (0..33)
        .map(|i| [0.0, 0.0, 0.8 - 0.05 * f64::from(i)])
        .collect();
    let doc = json!({
        "version": 2,
        "render": {"resolution": [32, 32], "fps": 4, "duration": 1, "background": [1, 1, 1]},
        "materials": {
            "glass": {
                "priority": 2,
                "inputs": {
                    "base_color": [1, 1, 1],
                    "transmission_weight": 1,
                    "transmission_color": [1, 1, 1],
                    "specular_roughness": 0,
                    "specular_ior": 1
                }
            },
            "liquid": {
                "priority": 1,
                "inputs": {
                    "base_color": [1, 1, 1],
                    "transmission_weight": 1,
                    "transmission_color": [1, 1, 1],
                    "specular_roughness": 0,
                    "specular_ior": 1.33
                }
            }
        },
        "nodes": [
            {"type": "camera", "translation": [0, 0, 5], "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 2.5}}},
            {"type": "light", "shape": "environment", "energy": 1},
            {"type": "mesh", "name": "wine_bottle", "geometry": {"std": "box", "size": [4, 4, 2]}, "materials": ["glass"]},
            {
                "type": "mesh",
                "name": "wine_liquid",
                "geometry": {"std": "box", "size": [3, 3, 0.01]},
                "materials": ["liquid"],
                "instances": {"attributes": {"TRANSLATION": {"type": "vec3", "data": slabs}}}
            }
        ]
    });
    std::fs::write(&scene, doc.to_string()).unwrap();
    let frames = dir.path().join("frames");
    let output = Command::new(support::binary()).arg("render").arg(&scene)
        .args(["--profile", "std/path", "--frame-start", "0", "--frame-end", "3", "--out"]).arg(&frames)
        .output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert_eq!(
        stderr.matches("REQUESTED EFFECT DROPPED [transparent_crossing_limit]").count(),
        1,
        "per-frame crossing warning should print detailed block once, got:\n{stderr}"
    );
    assert!(
        stderr.contains("internal 64-crossing per-path limit")
            && stderr.contains("submerged lower-priority overlapping dielectric boundaries")
            && stderr.contains("12-crossing solid limit from min(secondary.bounces, secondary.transmission.bounces)"),
        "warning should clarify both crossing limits:\n{stderr}"
    );
    assert!(
        stderr.contains(r#"WARNING: 1 RENDER WARNING(S): transparent_crossing_limit (4 frames: 0-3 at node "wine_liquid")."#),
        "summary line should deduplicate per-frame codes and preserve range + node:\n{stderr}"
    );
    let meta: serde_json::Value = serde_json::from_slice(
        &std::fs::read(frames.join("000000-000003.meta.json")).unwrap(),
    ).unwrap();
    let crossing_warnings: Vec<_> = meta["warnings"].as_array().unwrap().iter()
        .filter(|w| w["code"] == "transparent_crossing_limit")
        .collect();
    assert_eq!(crossing_warnings.len(), 4, "{meta}");
    for (frame, warning) in crossing_warnings.iter().enumerate() {
        assert_eq!(warning["requested"]["frame"], frame as u64, "{meta}");
        assert_eq!(warning["requested"]["node"], "wine_liquid", "{meta}");
    }
}

#[test]
#[ignore = "renders pictures; requires a supported GPU, pinned Slang and FFmpeg"]
fn ranged_mp4_take_render_leaves_no_private_tmpdir_entries() {
    use serde_json::json;
    use vork_take::{Array, Scalar, Topology, Writer};

    let dir = tempfile::tempdir().unwrap();
    let take_path = dir.path().join("hero.vtake");
    let mut writer = Writer::new(dir.path(), "gen-6313".into()).unwrap();
    let positions: Vec<u8> = [0.0f32, 0.0, 0.0].into_iter().flat_map(f32::to_le_bytes).collect();
    let widths = 0.25f32.to_le_bytes();
    writer.append("embers", vork_time::Time::ZERO, Topology::Points, &[
        (Array { semantic: "POSITION".into(), scalar: Scalar::F32, components: 3, count: 1 }, &positions),
        (Array { semantic: "widths".into(), scalar: Scalar::F32, components: 1, count: 1 }, &widths),
    ]).unwrap();
    writer.publish(&take_path).unwrap();

    // Minimal valid stereo 16-bit PCM WAV (0.1s at 48 kHz) so audio also exercises PrivateInput.
    let wav_path = dir.path().join("tone.wav");
    let data_bytes: u32 = 4800 * 4;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
    wav.extend_from_slice(&48_000u32.to_le_bytes());
    wav.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for _ in 0..4800 {
        wav.extend_from_slice(&3000i16.to_le_bytes());
        wav.extend_from_slice(&(-3000i16).to_le_bytes());
    }
    std::fs::write(&wav_path, wav).unwrap();

    let scene_path = dir.path().join("scene.json");
    std::fs::write(&scene_path, json!({
        "version": 2,
        "render": {"resolution": [32, 32], "fps": 24, "duration": "1/12"},
        "buffers": {
            "pos": {"type": "vec3", "data": [[0, 0, 0]]},
            "wid": {"type": "f32", "data": [0.25]}
        },
        "geometry": {
            "embers": {
                "topology": "points",
                "attributes": {"POSITION": "pos"},
                "widths": "wid",
                "take": "hero.vtake",
                "generation": "gen-6313",
                "output": "embers"
            }
        },
        "nodes": [
            {"type": "camera", "name": "cam", "translation": [0, 0, 3]},
            {"type": "light", "shape": "environment", "energy": 1},
            {"type": "mesh", "name": "embers_mesh", "geometry": "embers"},
            {"name": "music", "audio": {"file": "tone.wav"}}
        ]
    }).to_string()).unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let out_mp4 = dir.path().join("clip.mp4");
    let output = Command::new(support::binary())
        .arg("render").arg(&scene_path)
        .args(["--profile", "std/final", "--set", "samples=1", "--set", "denoise=false",
            "--frame-start", "0", "--frame-end", "1", "--out"])
        .arg(&out_mp4)
        .env("TMPDIR", tmp.path())
        .env("TEMP", tmp.path())
        .env("TMP", tmp.path())
        .output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");

    let meta: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.path().join("clip.mp4.meta.json")).unwrap(),
    ).unwrap();
    assert!(meta["picture_identity"].as_str().is_some_and(|s| s.starts_with("v3:picture:")), "{meta}");
    assert!(meta["audio_identity"].as_str().is_some_and(|s| s.starts_with("v3:audio:")), "{meta}");

    let leaked: Vec<_> = std::fs::read_dir(tmp.path()).unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.file_name())
        .filter(|name| name.to_string_lossy().starts_with(".tmp"))
        .collect();
    assert!(leaked.is_empty(), "private export temp dirs leaked in TMPDIR: {leaked:?}");
}
