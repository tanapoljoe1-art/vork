use serde_json::{Value, json};
use std::{io::Write, process::{Command, Output, Stdio}};

mod support;
use support::binary;

fn check(scene: &Value) -> Output { check_profile(scene, "std/path") }

fn check_profile(scene: &Value, profile: &str) -> Output {
    let mut child = Command::new(binary())
        .args(["check", "-", "--profile", profile])
        // A check must not consult device selection or try this invalid ICD.
        .env("VORK_GPU", "not-a-device")
        .env("VK_ICD_FILENAMES", "/missing/check-must-not-open-vulkan.json")
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().unwrap();
    child.stdin.take().unwrap().write_all(scene.to_string().as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn picture_admission_reports_ambiguous_camera_alongside_missing_asset() {
    let root = tempfile::tempdir().unwrap();
    let file = root.path().join("scene.json");
    std::fs::write(&file, json!({"version":2,"nodes":[
        {"type":"camera","name":"front"}, {"type":"camera","name":"side"},
        {"type":"asset","file":"missing.glb"},
    ]}).to_string()).unwrap();
    for mode in ["check", "render"] {
        let mut command = Command::new(binary());
        command.arg(mode).arg(&file).env("VORK_NO_UPDATE_NOTIFIER", "1");
        if mode == "render" { command.arg("--out").arg(root.path().join("still.png")); }
        let output = command.output().unwrap();
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{mode}: {error}");
        assert!(error.contains("requires render.camera"), "{mode}: {error}");
        assert!(error.contains("missing.glb"), "{mode}: {error}");
    }
}
#[test]
fn source_admission_reports_independent_files_and_references_before_device_startup() {
    let scene = json!({"version":2,"nodes":[{"type":"camera","material":"filemat"},{"type":"light","shape":"point","image":"ies"},
        {"type":"light","shape":"environment","material":"two"},{"type":"asset","file":"missing-one.gltf"},{"type":"asset","file":"unsupported-two.obj"}],
        "buffers":{"first":{"type":"f32","file":"missing-first.bin"},"second":{"type":"f32","file":"missing-second.bin"}},
        "programs":{"file":{"file":"missing-program.slang"}},
        "images":{"ies":{"file":"missing-profile.ies"},"clip":{"file":"missing-movie.mp4"}},
        "materials":{"filemat":{"program":"file"},"one":{"program":"missing-first-program","inputs":{"map":{"image":"ies"}}},
            "two":{"program":"std/color","inputs":{"map":{"image":"clip"}}}}});
    for render in [false, true] {
        let output = if render {
            let mut child = Command::new(env!("CARGO_BIN_EXE_vork"))
                .args(["render", "-", "--out", "/tmp/vork-refuseearly-must-not-write.png"])
                .env("VORK_GPU", "not-a-device").env("VK_ICD_FILENAMES", "/missing/no-native-device.json")
                .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
            child.stdin.take().unwrap().write_all(scene.to_string().as_bytes()).unwrap();
            child.wait_with_output().unwrap()
        } else {check(&scene)};
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{error}");
        for expected in ["missing-one.gltf", "unsupported-two.obj", "missing-first.bin", "missing-second.bin",
            "missing-program.slang", "missing-profile.ies", "missing-movie.mp4", "missing-first-program", "library-only module"] {
            assert!(error.contains(expected), "missing {expected}: {error}");
        }
        assert!(!error.contains("not-a-device"), "native device selection ran: {error}");
        assert!(!error.contains("preparing scene, shaders and encoder"), "{error}");
    }
}

#[test]
fn cheap_refusals_keep_actionable_fixes() {
    for (scene, expected) in [
        (json!({"version":123,"nodes":[{"type":"camera"}]}), "rewrite the scene"),
        (json!({"version":2,"nodes":[{"type":"camera"}],"buffers":{"grid":{"type":"f32","grid":"density","file":"missing-volume.vdb"}}}), "restore the grid file"),
        (json!({"version":2,"nodes":[{"type":"camera"}],"materials":{"bad":{"program":"unknown-program"}}}), "choose a material program"),
    ] { let output=check(&scene);let error=String::from_utf8_lossy(&output.stderr);assert!(!output.status.success());assert!(error.contains(expected),"{error}"); }

    let output = check(&json!({
        "version": 2,
        "nodes": [{"type": "camera"}, {"type": "asset", "file": "scene.obj"}]
    }));
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{error}");
    assert!(error.contains("unsupported asset format .obj:") && error.contains("scene.obj"), "{error}");
    assert!(error.contains("supported formats are glTF/GLB, FBX, USD, SPZ and Gaussian PLY"), "{error}");
    assert!(!error.contains("not-a-device"), "{error}");
    assert!(!error.contains("preparing scene, shaders and encoder"), "{error}");
}

#[test]
fn missing_fbx_reports_the_file_and_fix() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("scene.fbx");
    let missing = std::fs::metadata(&path).unwrap_err();
    let output = check(&json!({
        "version": 2,
        "nodes": [{"type": "camera"}, {"type": "asset", "name": "model", "file": path}]
    }));
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{error}");
    assert!(error.contains(r#"asset node "model".file"#), "{error}");
    assert!(error.contains("scene.fbx"), "{error}");
    assert!(error.contains("restore a valid asset and its referenced files"), "{error}");
    assert!(error.contains(&missing.to_string()), "{error}");
    Ok(())
}

#[cfg(unix)]
#[test]
fn vdb_override_launch_diagnostics_keep_the_os_cause() -> anyhow::Result<()> {
    use std::{fs, os::unix::fs::PermissionsExt};

    let root = tempfile::tempdir()?;
    fs::write(root.path().join("density.vdb"), b"converter input")?;
    let scene = json!({
        "version": 2,
        "nodes": [{"type": "camera"}],
        "buffers": {"density": {"type": "f32", "grid": "density", "file": "density.vdb"}}
    });
    let scene_path = root.path().join("scene.json");
    fs::write(&scene_path, serde_json::to_vec(&scene)?)?;
    let missing = root.path().join("missing-vork-vdb");
    let denied = root.path().join("denied-vork-vdb");
    fs::write(&denied, b"#!/bin/sh\nexit 0\n")?;
    fs::set_permissions(&denied, fs::Permissions::from_mode(0o644))?;
    for helper in [missing, denied] {
        let cause = Command::new(&helper).output().unwrap_err();
        let output = Command::new(binary())
            .arg("check")
            .arg(&scene_path)
            .args(["--profile", "std/path"])
            .env("VORK_VDB", &helper)
            .output()?;
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{error}");
        assert!(error.contains(helper.to_str().unwrap()), "{error}");
        assert!(error.contains("Correct or unset VORK_VDB"), "{error}");
        assert!(error.contains(&cause.to_string()), "{error}");
        assert!(!error.contains("found no file"), "{error}");
    }
    Ok(())
}

#[test]
fn buffer_ranges_sequence_holes_and_light_ies_are_admitted_together() {
    let root = std::env::temp_dir().join(format!("vork-source-ranges-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("short.bin"), [0; 4]).unwrap();
    for n in [0, 2] {std::fs::create_dir_all(root.join(format!("plate{n:04}.png"))).unwrap();}
    std::fs::create_dir_all(root.join("buffer-directory.bin")).unwrap();
    let scene = json!({"version":2,"nodes":[{"type":"camera"},{"type":"light","shape":"point","image":"ies"},
        {"type":"mesh","geometry":{"std":"box"},"materials":["plate"]}],
        "buffers":{"truncated":{"type":"f32","file":root.join("short.bin"),"count":4},
            "directory":{"type":"f32","file":root.join("buffer-directory.bin"),"count":1}},
        "images":{"sequence":{"file":root.join("plate%04d.png")},"ies":{"file":root.join("missing-local.ies")}},
        "materials":{"plate":{"inputs":{"base_color":{"image":"sequence"}}}}});
    let output = check(&scene);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    for expected in ["truncated", "too short", "missing frames: 1", "plate0000.png", "plate0002.png", "buffer-directory.bin", "missing-local.ies", "restore"] {
        assert!(error.contains(expected), "missing {expected}: {error}");
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn source_admission_keeps_unused_program_and_image_files_unopened() {
    let scene = json!({"version":2,"nodes":[{"type":"camera"}],
        "programs":{"unused":{"file":"unused-missing-program.slang"}},
        "materials":{"unused":{"program":"unused","inputs":{"map":{"image":"unused"}}}},
        "images":{"unused":{"file":"unused-missing-image.png"}}});
    let output = check(&scene);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{error}");
    assert!(!error.contains("unused-missing"), "{error}");
}

#[test]
fn installation_refusals_keep_their_source_and_fix() {
    let root = std::env::temp_dir().join(format!("vork-install-refusals-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    // Self-contained valid PNG: renderer fixtures are private in source exports.
    std::fs::write(root.join("map.png"), &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82,
        0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0, 31, 21, 196,
        137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 240,
        31, 0, 5, 0, 1, 255, 137, 153, 61, 29, 0, 0, 0, 0, 73, 69,
        78, 68, 174, 66, 96, 130,
    ]).unwrap();
    std::fs::write(root.join("tilt.ies"), b"IESNA:LM-63-2002\nTILT=INCLUDE\n").unwrap();
    for (scene, expected) in [
        (json!({"version":2,"nodes":[{"type":"camera"}],"programs":{"broken":{"source":"this is not Slang;"}},
            "composition":{"space":"3d","view":{"program":"broken"}},"render":{"resolution":[16,16]}}), "broken"),
        (json!({"version":2,"nodes":[{"type":"camera"},{"type":"light","shape":"point","image":"ies"}],
            "render":{"resolution":[16,16]},"images":{"ies":{"file":root.join("tilt.ies")}}}), "re-export the profile without a tilt table"),
        (json!({"version":2,"nodes":[{"type":"camera"},{"type":"mesh","geometry":"triangle","materials":["paint"]}],
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,-3],[1,-1,-3],[0,1,-3]]}},
            "render":{"resolution":[16,16]},"geometry":{"triangle":{"attributes":{"POSITION":"p"}}},
            "images":{"map":{"file":root.join("map.png")}},"materials":{"paint":{"inputs":{"base_color":{"image":"map"}}}}}),
            "add that UV set to the geometry"),
    ] {
        let output = check(&scene);
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{scene}: {error}");
        assert!(error.contains(expected), "missing {expected}: {error}");
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn changing_image_displacement_keeps_its_warning() {
    let scene = json!({"version":2,"render":{"resolution":[16,16]},"nodes":[{"type":"camera","name":"camera"},{"type":"node","name":"empty"},
        {"type":"mesh","geometry":{"std":"box"},"materials":["surface"]}],
        "images":{"capture":{"render":{"camera":"camera","root":"empty"}}},
        "programs":{"surface":{"source":"struct Inputs {Image image;}; Closure surface(ShadingContext c, Inputs i) {return unlit(float3(.5));} float3 displace(DisplacementContext c, Inputs i) {return sample(i.image,c.POSITION.xy,c).rgb*.1;}"}},
        "materials":{"surface":{"program":"surface","inputs":{"image":{"image":"capture"}}}}});
    let output = check_profile(&scene, "std/final");
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{error}");
    assert!(error.contains("displacement_image"), "{error}");
}

#[test]
fn missing_display_data_refuses_instead_of_substituting() {
    let scene = json!({"version":2,"nodes":[{"type":"camera"}],
        "composition":{"space":"3d","view":{"program":"std/agx","inputs":{"lut":{"image":"lut"}}}},"render":{},
        "images":{"lut":{"file":"missing-colour-transform.exr"}}});
    let output=check(&scene);let error=String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(error.contains("restore display image missing-colour-transform.exr"),"{error}");
    assert!(!error.contains("missing_image"),"{error}");
}

#[test]
fn imported_sources_collect_missing_and_truncated_buffers_before_native_startup() {
    let root = std::env::temp_dir().join(format!("vork-imported-sources-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("short buffer.bin"), [0; 4]).unwrap();
    std::fs::write(root.join("target.gltf"), json!({"asset":{"version":"2.0"}}).to_string()).unwrap();
    // A directory is an invalid image source on every platform, without relying
    // on permissions (which are ineffective when tests run as root).
    std::fs::create_dir_all(root.join("image-directory.png")).unwrap();
    std::fs::create_dir_all(root.join("environment.hdr")).unwrap();
    for name in ["mesh.gltf", "clip.gltf"] {
        std::fs::write(root.join(name), json!({"asset":{"version":"2.0"},
            "buffers":[{"uri":"missing-one.bin","byteLength":36},
                {"uri":"short%20buffer.bin","byteLength":36},
                {"uri":"missing-two.bin","byteLength":12}],
            "images":[{"uri":"image-directory.png"}]}).to_string()).unwrap();
    }
    for clip in [false, true] {
        let mut scene = json!({"version":2,"nodes":[{"type":"camera","name":"camera"}]});
        // The imported failures must aggregate with ordinary source failures.
        scene["nodes"].as_array_mut().unwrap().extend([
            json!({"type":"light","shape":"point","image":"ies"}),
            json!({"type":"light","shape":"environment","material":"environment"}),
            json!({"type":"mesh","geometry":{"std":"box"},"materials":["movie"]})
        ]);
        scene["images"] = json!({"ies":{"file":root.join("missing.ies")},
            "hdr":{"file":root.join("environment.hdr")},
            "movie":{"file":root.join("missing.mp4")}});
        scene["materials"] = json!({"movie":{"inputs":{"base_color":{"image":"movie"}}},
            "environment":{"program":"std/environment_image","inputs":{"image":{"image":"hdr"}}}});
        if clip {
            scene["nodes"].as_array_mut().unwrap().push(json!({"type":"asset","name":"rig","file":root.join("target.gltf")}));
            scene["animation"] = json!([{"clip":{"target":"rig","file":root.join("clip.gltf"),"index":0}}]);
        } else {
            scene["nodes"].as_array_mut().unwrap().push(json!({"type":"asset","file":root.join("mesh.gltf")}));
        }
        let mut child = Command::new(env!("CARGO_BIN_EXE_vork"))
            .args(["render", "-", "--out", "/tmp/vork-imported-sources-must-not-write.png"])
            .env("VORK_GPU", "not-a-device")
            .env("VK_ICD_FILENAMES", "/missing/no-native-device.json")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        child.stdin.take().unwrap().write_all(scene.to_string().as_bytes()).unwrap();
        let output = child.wait_with_output().unwrap();
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{error}");
        for expected in ["missing-one.bin", "missing-two.bin", "short%20buffer.bin", "expected 36 bytes",
            "image-directory.png", "environment.hdr", "missing.ies", "missing.mp4", "restore the buffer file", "restore the image file"] {
            assert!(error.contains(expected), "missing {expected}: {error}");
        }
        assert!(!error.contains("not-a-device"), "native device startup ran: {error}");
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
#[cfg(unix)]
fn nonregular_document_and_font_sources_refuse_without_blocking() {
    let root = std::env::temp_dir().join(format!("vork-nonregular-sources-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let pipe = root.join("source.gltf");
    assert!(Command::new("mkfifo").arg(&pipe).status().unwrap().success());
    let target = root.join("target.gltf");
    std::fs::write(&target, json!({"asset":{"version":"2.0"}}).to_string()).unwrap();
    let camera = json!({"type":"camera","name":"camera"});
    let scenes = [
        json!({"version":2,"nodes":[camera.clone(),{"type":"asset","file":pipe}]}),
        json!({"version":2,"nodes":[camera.clone(),{"type":"asset","name":"rig","file":target}],"animation":[{"clip":{"target":"rig","file":pipe,"index":0}}]}),
        json!({"version":2,"nodes":[camera,{"type":"mesh","geometry":{"std":"text","body":"A","font":pipe}}]}),
    ];
    for scene in scenes {
        let mut child = Command::new(env!("CARGO_BIN_EXE_vork"))
            .args(["render", "-", "--out", "/tmp/vork-nonregular-must-not-write.png"])
            .env("VORK_GPU", "not-a-device")
            .env("VK_ICD_FILENAMES", "/missing/no-native-device.json")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        child.stdin.take().unwrap().write_all(scene.to_string().as_bytes()).unwrap();
        // Bound the child so a blocking open is a test failure, not a stuck suite.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while child.try_wait().unwrap().is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        if child.try_wait().unwrap().is_none() {
            child.kill().unwrap();
            let output = child.wait_with_output().unwrap();
            panic!("source admission blocked on {scene}: {}", String::from_utf8_lossy(&output.stderr));
        }
        let output = child.wait_with_output().unwrap();
        let error = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(5), "{scene}: {error}");
        for expected in ["source.gltf", "not a regular file", "restore"] {
            assert!(error.contains(expected), "missing {expected}: {error}");
        }
        assert!(!error.contains("not-a-device"), "native startup ran: {error}");
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn sibling_io_failures_keep_io_exit_and_schema_failures_keep_precedence() {
    for count in [1, 2, 3] {
        let buffers: serde_json::Map<String, Value> = (0..count).map(|i|
            (format!("buffer{i}"), json!({"type":"f32","file":format!("missing-category-{i}.bin")}))).collect();
        let scene = json!({"version":2,"nodes":[{"type":"camera"}],"buffers":buffers});
        let output = check(&scene);
        let error = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(5), "{error}");
        for i in 0..count {
            assert!(error.contains(&format!("missing-category-{i}.bin")), "{error}");
        }
        assert!(error.contains("restore"), "{error}");
        let mut mixed = scene;
        mixed["materials"] = json!({"bad":{"program":"unknown-category-program"}});
        let output = check(&mixed);
        let error = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(3), "{error}");
        assert!(error.contains("unknown-category-program") && error.contains("missing-category-0.bin"), "{error}");
    }
}

#[test]
fn imported_buffer_io_keeps_the_importer_exit_category() {
    let root = std::env::temp_dir().join(format!("vork-imported-category-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    for count in [1, 2] {
        let buffers: Vec<Value> = (0..count).map(|i| json!({"uri":format!("missing-{i}.bin"),"byteLength":4})).collect();
        let path = root.join("source.gltf");
        std::fs::write(&path, json!({"asset":{"version":"2.0"},"buffers":buffers}).to_string()).unwrap();
        let output = check(&json!({"version":2,"nodes":[{"type":"camera"},{"type":"asset","file":path}]}));
        let error = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(3), "{error}");
        for i in 0..count {assert!(error.contains(&format!("missing-{i}.bin")), "{error}");}
        assert!(error.contains("restore the buffer file"), "{error}");
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn fog_source_admission_accepts_shared_surface_boundaries() {
    let medium = "import vork; struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) { return MediumCoefficients(); }";
    let surface = "import vork; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { return Closure(); }";
    let carrier = json!({"type":"mesh","geometry":{"std":"box"},"materials":["mist"]});
    let world = json!({"type":"light","shape":"environment","medium":"mist"});
    let shared = format!("{medium} Closure surface(ShadingContext c, Inputs i) {{ return Closure(); }}");
    for (node, volume) in [
        (world, medium), (carrier.clone(), medium), (carrier, shared.as_str()),
    ] {
        let scene = json!({"version":2,"nodes":[{"type":"camera"},
            {"type":"mesh","geometry":{"std":"box"},"materials":["paint"]},node],
            "programs":{"volume":{"source":volume},"surface":{"source":surface}},
            "materials":{"mist":{"program":"volume"},"paint":{"program":"surface"}}});
        // Source admission precedes device selection for all three bindings.
        let mut child = Command::new(binary())
            .args(["render", "-", "--profile", "std/path", "--out", "/tmp/vork-fog-admission-must-not-write.png"])
            .env("WGPU_BACKEND", "not-a-backend")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        child.stdin.take().unwrap().write_all(scene.to_string().as_bytes()).unwrap();
        let rendered = child.wait_with_output().unwrap();
        let checked = check(&scene);
        assert!(checked.status.success(), "{}", String::from_utf8_lossy(&checked.stderr));
        let error = String::from_utf8_lossy(&rendered.stderr);
        assert!(!rendered.status.success() && error.contains("unsupported WGPU_BACKEND"), "{error}");
    }
}

#[test]
fn fog_source_admission_keeps_unconsumed_slots_and_builtin_surfaces() {
    let medium = "import vork; struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) { return MediumCoefficients(); }";
    let surface = "import vork; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { return Closure(); }";
    let mut scene=json!({"version":2,"nodes":[{"type":"camera"},
        {"type":"mesh","geometry":{"std":"box"},"materials":["paint","mist"]}],
        "programs":{"volume":{"source":medium},"surface":{"source":surface}},
        "materials":{"mist":{"program":"volume"},"paint":{"program":"surface"}}});
    let output=check(&scene);
    assert!(output.status.success(),"unused medium slot: {}",String::from_utf8_lossy(&output.stderr));
    scene["materials"]["paint"]=json!({"program":"std/openpbr"});
    scene["nodes"].as_array_mut().unwrap().push(json!({"type":"light","shape":"environment","medium":"mist"}));
    let output=check(&scene);
    assert!(output.status.success(),"builtin surfaces with fog: {}",String::from_utf8_lossy(&output.stderr));
}

#[test]
fn surface_only_source_admission_does_not_start_slang() {
    let root = std::env::temp_dir().join(format!("vork-dry-admission-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    for (index, source) in [
        "import vork; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { return Closure(); }",
        "import \n vork ; import std.texture; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { Closure s = {}; s.base_color = float3(.2,.6,.8); return s; } // colour edit",
    ].into_iter().enumerate() {
        let file = root.join("paint.slang");
        std::fs::write(&file, source).unwrap();
        for program in [json!({"source":source}), json!({"file":file})] {
            let scene = json!({"version":2,"nodes":[{"type":"camera"},
                {"type":"mesh","geometry":{"std":"box"},"materials":["paint"]}],
                "materials":{"paint":{"program":program}}});
            let mut child = Command::new(env!("CARGO_BIN_EXE_vork"))
                .args(["render", "-", "--profile", "std/path", "--out"])
                .arg(root.join("must-not-render.png"))
                .env("VORK_SLANGC", root.join("missing-slangc"))
                .env("VORK_CACHE_DIR", root.join(format!("cache-{index}")))
                .env("WGPU_BACKEND", "not-a-backend")
                .env("VK_ICD_FILENAMES", "/missing/dry-admission-must-not-open-vulkan.json")
                .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
            child.stdin.take().unwrap().write_all(scene.to_string().as_bytes()).unwrap();
            let output = child.wait_with_output().unwrap();
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(error.contains("unsupported WGPU_BACKEND"), "source admission started the compiler: {error}");
            assert!(!root.join("must-not-render.png").exists());
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn indirect_medium_declarations_admit_shared_boundaries() {
    let root = std::env::temp_dir().join(format!("vork-indirect-fog-admission-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let medium = "import vork; struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) { return MediumCoefficients(); }";
    std::fs::write(root.join("mist_impl.slang"), medium).unwrap();
    for source in [
        "import mist_impl;".to_owned(),
        "import mist_impl; Closure surface(ShadingContext c, Inputs i) { return Closure(); }".to_owned(),
        "#include \"mist_impl.slang\"".to_owned(),
        format!("#define ENTRY medium\n{}", medium.replace("medium(", "ENTRY(")),
    ] {
        let file = root.join("carrier.slang");
        std::fs::write(&file, &source).unwrap();
        let scene = json!({"version":2,"nodes":[{"type":"camera"},
            {"type":"mesh","geometry":{"std":"box"},"materials":["paint"]},
            {"children":[{"type":"mesh","geometry":{"std":"box"},"materials":["mist"]}]}],
            "materials":{"mist":{"program":{"file":file}},
                "paint":{"program":{"source":"import vork; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { return Closure(); }"}}}});
        let mut child = Command::new(env!("CARGO_BIN_EXE_vork"))
            .args(["render", "-", "--profile", "std/path", "--out"])
            .arg(root.join("must-not-render.png"))
            .env("WGPU_BACKEND", "not-a-backend")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        child.stdin.take().unwrap().write_all(scene.to_string().as_bytes()).unwrap();
        let output = child.wait_with_output().unwrap();
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains("unsupported WGPU_BACKEND"), "{error}");
        assert_eq!(error.lines().filter(|line| line.starts_with("Error:")).count(), 1, "{error}");
        assert!(!root.join("must-not-render.png").exists());
    }
    std::fs::remove_dir_all(root).unwrap();
}

// Keep the subprocess bound here: a regression must fail instead of hanging the suite.
fn check_canvas_bounded(scene: &Value) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_vork"))
        .args(["check", "-"])
        .env("VORK_GPU", "not-a-device")
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(scene.to_string().as_bytes()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        if child.try_wait().unwrap().is_some() { return child.wait_with_output().unwrap(); }
        if std::time::Instant::now() >= deadline {
            child.kill().unwrap();
            let _ = child.wait();
            panic!("canvas admission exceeded five seconds");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[test]
fn qa_2d_tiny_dash_refuses_excessive_expansion_in_one_line() {
    for (d, pattern, offset, length, cap) in [
        ("M20 20H110V100H20Z", json!([1e-8, 1e-8]), 0., None, "butt"),
        ("M20 20H110V100H20Z", json!([0., 1e-8, 1e-8]), 3., None, "butt"),
        ("M20 20H110V100H20Z", json!([1., 1.]), -2., Some(1e12), "butt"),
        ("M0 0 L100000 100000", json!([0.0001, 0.0001]), 0., None, "butt"),
        ("M0 0 L1000 0", json!([0.0001, 0.0001]), 0., None, "butt"),
        ("M0 0 L1000 0", json!([0.001, 0.001]), 0., None, "round"),
    ] {
        let mut path = json!({"name":"box","type":"path","d":d,
            "fill":"red","stroke":"white","stroke-width":2,"stroke-linecap":cap,
            "stroke-dasharray":pattern,"stroke-dashoffset":offset});
        if let Some(length) = length { path["pathLength"] = json!(length); }
        let output = check_canvas_bounded(&json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[64,64]},"nodes":[path]}));
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{d} {pattern}: {error}");
        assert_eq!(error.lines().count(), 1, "{error}");
        assert!(error.contains("stroke-dasharray") && error.contains("budget"), "{error}");
    }
}

#[test]
fn qa_2d_reference_cycles_refuse_even_when_unused_or_invisible() {
    for (first, second) in [("clip-path", "clip-path"), ("mask", "mask"), ("clip-path", "mask")] {
        let mut a = json!({"name":"a","visible":false});
        let mut b = json!({"name":"b"});
        a[first] = json!("b"); b[second] = json!("a");
        let output = check_canvas_bounded(&json!({"version":2,"composition":{"space":"2d"},"nodes":[a,b]}));
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "cycle admitted");
        assert_eq!(error.lines().count(), 1, "{error}");
        assert!(error.contains("cycle") && (error.contains("node \"a\"") || error.contains("node \"b\"")), "{error}");
    }
    for field in ["clip-path", "mask"] {
        let mut node = json!({"name":"self"}); node[field] = json!("self");
        let output = check_canvas_bounded(&json!({"version":2,"composition":{"space":"2d"},"nodes":[node]}));
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success() && error.lines().count() == 1 && error.contains("cycle"), "{error}");
    }
    let output = check_canvas_bounded(&json!({"version":2,"composition":{"space":"2d"},
        "nodes":[{"name":"parent","children":[{"name":"child","mask":"parent"}]}]}));
    assert!(!output.status.success(), "cycle through a child admitted");
    assert!(String::from_utf8_lossy(&output.stderr).contains("cycle"));
    // Shared definitions form a DAG, which remains legal.
    let output = check_canvas_bounded(&json!({"version":2,"composition":{"space":"2d"},
        "nodes":[{"name":"a","mask":"shared"},{"name":"b","clip-path":"shared"},{"name":"shared"}]}));
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

#[test]
fn missing_file_diagnostics_name_the_authored_path_resolution_and_field() {
    let root = std::env::temp_dir().join(format!("vork-missing-references-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("rig.gltf"), r#"{"asset":{"version":"2.0"}}"#).unwrap();
    std::fs::write(root.join("mesh.gltf"), r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"absent%20data.bin","byteLength":4}]}"#).unwrap();
    let world = || json!({"version":2, "nodes":[{"type":"camera","name":"camera"}]});
    let mut asset = world();
    asset["nodes"].as_array_mut().unwrap().push(json!({"type":"asset","name":"hero","file":"absent.glb"}));
    let mut splat = asset.clone();
    splat["nodes"][1]["file"] = json!("absent.spz");
    let mut sidecar = asset.clone();
    sidecar["nodes"][1]["file"] = json!("mesh.gltf");
    let mut clip = asset.clone();
    clip["nodes"][1]["file"] = json!("rig.gltf");
    clip["animation"] = json!([{"clip":{"target":"hero","file":"absent.gltf","index":0}}]);
    let mut audio = world();
    audio["nodes"][0]["audio"] = json!({"file":"absent.wav"});
    let mut buffer = world();
    buffer["buffers"] = json!({"positions":{"type":"f32","file":"absent.bin"}});
    let mut grid = world();
    grid["buffers"] = json!({"density":{"type":"f32","grid":"density","file":"absent.vdb"}});
    let mut source = world();
    source["composition"] = json!({"space":"3d","view":{"program":"paint"}});
    source["programs"] = json!({"paint":{"file":"absent.slang"}});
    let mut ies = world();
    ies["nodes"].as_array_mut().unwrap().push(json!({"type":"light","shape":"point","image":"profile"}));
    ies["images"] = json!({"profile":{"file":"absent.ies"}});
    let mut environment = world();
    environment["nodes"].as_array_mut().unwrap().push(json!({"type":"light","shape":"environment","material":"sky"}));
    environment["materials"] = json!({"sky":{"program":"std/environment_image","inputs":{"image":{"image":"panorama"}}}});
    environment["images"] = json!({"panorama":{"file":"absent.mp4"}});
    let mut sequence = environment.clone();
    sequence["images"]["panorama"]["file"] = json!("absent-dir/sky%04d.exr");
    let mut display = world();
    display["composition"] = json!({"space":"3d","view":{"program":"std/agx","inputs":{"lut":{"image":"lut"}}}});
    display["images"] = json!({"lut":{"file":"absent.exr"}});
    let mut include = world();
    include["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","geometry":{"std":"box"},"materials":["surface"]}));
    include["materials"] = json!({"surface":{"program":"paint"}});
    std::fs::write(root.join("carrier.slang"), "#include \"absent-dir/helper.slang\"\n").unwrap();
    include["programs"] = json!({"paint":{"file":"carrier.slang"}});
    let mut import = include.clone();
    std::fs::write(root.join("importer.slang"), "import absent_module;\n").unwrap();
    import["programs"]["paint"]["file"] = json!("importer.slang");
    let mut display_png = display.clone();
    display_png["images"]["lut"]["file"] = json!("absent.png");
    let mut geometry_font = world();
    geometry_font["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","name":"title","geometry":{"std":"text","body":"A","font":"absent.ttf"}}));

    let assert_diagnostic = |message: &str, field: &str, authored: &str, resolved: &str| {
        assert_eq!(message.trim_end().lines().count(), 1, "{message}");
        assert!(message.contains(field), "{message}");
        assert!(message.contains(&format!("{authored:?}")) || message.contains(&format!("restore display image {authored}")), "{message}");
        assert_eq!(message.matches(&format!("{:?}", root.join(resolved))).count(), 1, "{message}");
    };
    let scene_path = root.join("scene_final.json");
    for (scene, field, authored, resolved) in [
        (asset, r#"asset node "hero".file"#, "absent.glb", "absent.glb"),
        (splat, r#"asset node "hero".file"#, "absent.spz", "absent.spz"),
        (sidecar, "glTF buffers[0].uri", "absent%20data.bin", "absent data.bin"),
        (clip, "animation[0].clip.file", "absent.gltf", "absent.gltf"),
        (audio, r#"node "camera".audio.file"#, "absent.wav", "absent.wav"),
        (buffer, "buffers.positions.file", "absent.bin", "absent.bin"),
        (grid, "buffers.density.file", "absent.vdb", "absent.vdb"),
        (source, "programs.paint.file", "absent.slang", "absent.slang"),
        (ies, "images.profile.file", "absent.ies", "absent.ies"),
        (environment, "images.panorama.file", "absent.mp4", "absent.mp4"),
        (sequence, "images.panorama.file", "absent-dir/sky%04d.exr", "absent-dir/sky%04d.exr"),
        (display, "images.lut.file", "absent.exr", "absent.exr"),
        (display_png, "images.lut.file", "absent.png", "absent.png"),
        (geometry_font, r#"node "title": geometry: read font"#, "absent.ttf", "absent.ttf"),
        (include, "carrier.slang:1:", "absent-dir/helper.slang", "absent-dir/helper.slang"),
        (import, "importer.slang:1:", "absent_module.slang", "absent_module.slang"),
    ] {
        std::fs::write(&scene_path, scene.to_string()).unwrap();
        for mode in ["check", "render", "session"] {
            let mut child = Command::new(env!("CARGO_BIN_EXE_vork"));
            child.arg(mode).env("WGPU_BACKEND", "not-a-backend").env("VORK_NO_UPDATE_NOTIFIER", "1");
            if mode == "session" {
                child.stdin(Stdio::piped());
            } else {
                child.arg(&scene_path).args(["--profile", "std/path"]);
                if mode == "render" { child.arg("--out").arg(root.join("must-not-render.png")); }
            }
            let mut child = child.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
            if mode == "session" {
                writeln!(child.stdin.take().unwrap(), "{}", json!({"id":1,"op":"open","scene":scene_path})).unwrap();
            }
            let output = child.wait_with_output().unwrap();
            let error = String::from_utf8_lossy(&output.stderr);
            if mode == "session" {
                let reply: Value = serde_json::from_slice(&output.stdout).unwrap();
                assert_diagnostic(reply["error"].as_str().unwrap_or_else(|| panic!("{reply}: {error}")), field, authored, resolved);
            } else {
                assert!(!output.status.success(), "{mode} admitted {scene}");
                let (_, diagnostic) = error.split_once("Error: ").unwrap_or_else(|| panic!("{mode}: {error}"));
                assert_diagnostic(diagnostic, field, authored, resolved);
            }
        }
    }

    for (scene, field, file) in [
        (json!({"version":2,"composition":{"space":"2d"},"nodes":[
            {"type":"text","name":"headline","font":"absent.ttf","content":"A"}]}),
            r#"node "headline".font"#, "absent.ttf"),
        (json!({"version":2,"composition":{"space":"2d"},
            "nodes":[{"type":"path","name":"screen","d":"M0 0H8V8H0Z","fill":{"image":"plate"}}],
            "images":{"plate":{"file":"absent.mp4"}}}),
            "images.plate.file", "absent.mp4"),
        (json!({"version":2,"composition":{"space":"2d"},
            "nodes":[{"type":"path","name":"screen","d":"M0 0H8V8H0Z","fill":{"image":"plate"}}],
            "images":{"plate":{"file":"absent-dir/plate%04d.png"}}}),
            "images.plate.file", "absent-dir/plate%04d.png"),
        (json!({"version":2,"composition":{"space":"2d"},
            "nodes":[{"type":"path","name":"screen","d":"M0 0H8V8H0Z","fill":{"material":"ink"}}],
            "materials":{"ink":{"program":"fragment"}},
            "programs":{"fragment":{"file":"absent-fragment.slang"}}}),
            "programs.fragment.file", "absent-fragment.slang"),
    ] {
        std::fs::write(&scene_path, scene.to_string()).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_vork")).arg("check").arg(&scene_path)
            .env("VORK_NO_UPDATE_NOTIFIER", "1").output().unwrap();
        assert!(!output.status.success(), "{scene}");
        assert_diagnostic(&String::from_utf8_lossy(&output.stderr), field, file, file);
    }
    #[cfg(unix)]
    {
        let frame = root.join("frame0001.png");
        std::os::unix::fs::symlink("missing-target.png", &frame).unwrap();
        let scene = json!({"version":2,"composition":{"space":"2d"},
            "nodes":[{"type":"path","name":"screen","d":"M0 0H8V8H0Z","fill":{"image":"plate"}}],
            "images":{"plate":{"file":"frame%04d.png"}}});
        std::fs::write(&scene_path, scene.to_string()).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_vork")).arg("check").arg(&scene_path)
            .env("VORK_NO_UPDATE_NOTIFIER", "1").output().unwrap();
        assert!(!output.status.success());
        let error = String::from_utf8_lossy(&output.stderr);
        assert_diagnostic(&error, "images.plate.file", "frame%04d.png", "frame%04d.png");
        let resolved_frame = root.canonicalize().unwrap().join(frame.file_name().unwrap());
        assert!(error.contains(resolved_frame.to_str().unwrap()), "{error}");
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn local_ies_admission_is_independent_of_compositor_and_aovs() {
    let root = tempfile::tempdir().unwrap();
    let profile = root.path().join("light.ies");
    let mut scene = json!({
        "version":2, "nodes":[{"type":"camera"},{"type":"light","shape":"point","image":"profile"}],
        "images":{"profile":{"file":profile}},
        "programs":{"paint":{"source":"struct Inputs {}; float4 composite(CompositeContext c, Inputs i) { return float4(1.,0.,0.,1.); }"}},
        "composition":{"space":"3d","compositor":[{"program":"paint"}]}, "render":{"resolution":[16,16]}
    });
    for aovs in [json!([]), json!([{"name":"mask","type":"value"}])] {
        scene["render"]["aovs"] = aovs;
        std::fs::write(&profile, b"IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 2 1 1 1 0 0 0 1 1 10\n0 180\n0\n100 100\n").unwrap();
        let valid = check(&scene);
        assert!(valid.status.success(), "{}", String::from_utf8_lossy(&valid.stderr));
        std::fs::write(&profile, b"IESNA:LM-63-2002\nTILT=INCLUDE\n").unwrap();
        for preset in ["std/path", "std/final"] {
            let invalid = check_profile(&scene, preset);
            let error = String::from_utf8_lossy(&invalid.stderr);
            assert!(!invalid.status.success() && error.contains("re-export the profile without a tilt table"), "{preset}: {error}");
        }
    }
}
