use std::process::Command;

mod support;

#[path = "../src/constants.rs"]
mod constants;

#[allow(dead_code)]
#[path = "../std_help.rs"]
mod std_help;

fn help_args(args: &[&str]) -> String {
    let output = Command::new(support::binary())
        .env_remove("VORK_HELP_EXAMPLE_MARKERS")
        .arg("help").args(args)
        .output()
        .unwrap();
    assert!(output.status.success(), "help {args:?}: {output:?}");
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("<!--"), "raw help marker in {args:?}");
    text
}

fn help(topic: &str) -> String { help_args(&[topic]) }

#[test]
fn public_topics_are_marker_free_and_suggestions_resolve() {
    let index = help_args(&[]);
    let topics = index.split_once("\nTOPICS\n").unwrap().1.split("\n\n").next().unwrap();
    let mut checked = std::collections::BTreeSet::new();
    for row in topics.lines().filter_map(|line| line.split_once(": ")) {
        for topic in row.1.split(", ") {
            if checked.insert(topic) {
                assert!(!help(topic).trim().is_empty(), "empty help for {topic}");
            }
        }
    }
    for &topic in constants::HELP_TOPICS {
        if topic == "field" {
            help_args(&["field", "node.audio"]);
            continue;
        }
        if checked.insert(topic) {
            help(topic);
        }
        help_args(&[topic, "--all"]);
    }
    for (typo, nearest) in [("soudn", "sound"), ("aduio", "audio"), ("feild", "")] {
        let output = Command::new(support::binary()).args(["help", typo]).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{typo}: {output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        if !nearest.is_empty() {
            assert!(stderr.contains(&format!("did you mean {nearest:?}?")), "{stderr}");
        }
        let (_, suggestions) = stderr.split_once("): ").unwrap();
        let (topics, _) = suggestions.split_once(';').unwrap();
        for topic in topics.split(", ") {
            help(topic);
        }
    }
}

#[test]
fn root_help_lists_every_geo_sim_and_doc_topic() {
    use std::collections::BTreeSet;
    use std::path::Path;

    let root = help_args(&[]);
    let topics_block = root.split_once("\nTOPICS\n").unwrap().1.split("\nUse vork help").next().unwrap();
    let listed: BTreeSet<&str> = topics_block
        .lines()
        .filter_map(|line| line.split_once(": "))
        .flat_map(|(_, row)| row.split(", "))
        .map(str::trim)
        .collect();

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");

    // Every libraries/geo/*/HELP.txt topic must be listed in root help and resolve.
    assert!(listed.contains("geo"), "root help omitted geo");
    let mut geo_topics = BTreeSet::new();
    for entry in std::fs::read_dir(repo_root.join("libraries/geo")).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() && path.join("HELP.txt").is_file() {
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            let topic = format!("geo/{name}");
            if vork_scene::v2::experimental::visible(&topic) {
                assert!(listed.contains(topic.as_str()), "root help omitted {topic}");
                let page = help(&topic);
                assert!(!page.trim().is_empty(), "empty help for {topic}");
                assert_eq!(help_args(&["geo", &name]), page, "geo {name} disagrees with {topic}");
                geo_topics.insert(topic);
            }
        }
    }
    assert!(geo_topics.contains("geo/fracture") && geo_topics.contains("geo/ocean"),
        "expected geo/fracture and geo/ocean in {geo_topics:?}");

    // Every registered simulation library topic must be listed in root help.
    assert!(listed.contains("sim"), "root help omitted sim");
    for lib in vork_std::sim::LIBRARIES {
        if vork_scene::v2::experimental::visible(lib.library) {
            assert!(listed.contains(lib.library), "root help omitted {}", lib.library);
        }
    }

    // Every docs/help/*.md topic (except index.md) must be listed in root help.
    for entry in std::fs::read_dir(repo_root.join("docs/help")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) == Some("md") {
            let stem = path.file_stem().unwrap().to_str().unwrap();
            if stem != "index" && vork_scene::v2::experimental::visible(stem) {
                assert!(listed.contains(stem), "root help omitted docs/help/{stem}.md");
            }
        }
    }
}

#[test]
fn parallel_mp4_points_to_the_join_example_once() {
    assert!(help("parallel-mp4").contains("vork help parallel-mp4 --all"));
    let full = help_args(&["parallel-mp4", "--all"]);
    assert!(full.contains("chunk-export.py --frames TOTAL"), "{full}");
    assert!(!full.contains("vork help parallel-mp4 --all"), "{full}");
}

#[test]
fn captions_and_audio_help_point_to_the_authoring_workflows() {
    let captions = help("captions");
    assert!(captions.contains("examples/animation-recipes/captions.py"));
    assert!(captions.contains("save the JSON from stdout"));
    let sound = help("sound");
    assert_eq!(sound, help("audio"));
    assert!(sound.starts_with("SOUND\n") && sound.contains("--out sound.wav"));
    assert!(help("render").contains("vork help sound"));
    assert!(help("2d").contains("For data visualization"));
}

fn upgrade_080() -> String {
    let text = help_args(&["upgrade", "--all"]);
    let (_, versions) = text.split_once("0.8.0 (from 0.7.0)").unwrap();
    let (this, _) = versions.split_once("0.7.0 (from 0.6.3)").unwrap();
    this.to_owned()
}

#[test]
fn final_level_one_upgrade_example_keeps_eight_undenoised_samples() {
    let upgrade = upgrade_080();
    let (_, example) = upgrade.split_once("replace {\"version\":1,\"level\":1} with").unwrap();
    let document = example.trim_start().split_once(" to keep").unwrap().0;
    let profile = vork_scene::Profile::parse("from-upgrade.json", document.as_bytes()).unwrap();
    let call = vork_scene::CallOverrides::default();
    let settings = profile.resolve(&call.settings).unwrap();
    assert_eq!(settings.samples, 8);
    assert!(settings.integrator.denoiser().is_none());
    assert!(settings.fallback.is_none());
}

#[test]
fn fracture_and_volume_scatter_are_documented_in_geo_help() {
    assert_eq!(help_args(&["std", "camera"]), help("std/camera"));
    assert_eq!(help_args(&["std", "hair"]), help("std/hair"));
    let geo_overview = help("geo");
    assert!(geo_overview.contains("fracture(scene, name, input, sites,"), "{geo_overview}");
    assert!(!geo_overview.contains("pieces="), "{geo_overview}");
    assert!(geo_overview.contains("volume_count=None"), "{geo_overview}");
    let fracture_doc = help("geo/fracture");
    assert_eq!(help_args(&["geo", "fracture"]), fracture_doc);
    assert!(fracture_doc.contains("sites"), "{fracture_doc}");
    assert!(!fracture_doc.contains("pieces="), "{fracture_doc}");
    assert!(help("geo/scatter").contains("volume_count"));
}

#[test]
fn geo_mesh_builders_document_the_generated_mesh_key() {
    use std::io::Write;
    use std::process::Stdio;

    let geo_overview = help("geo");
    assert!(geo_overview.contains("<name>_mesh"), "{geo_overview}");

    for (builder, example) in [
        ("bevel", include_str!("../../../libraries/geo/bevel/example.json")),
        ("boolean", include_str!("../../../libraries/geo/boolean/example.json")),
        ("terrain", include_str!("../../../libraries/geo/terrain/example.json")),
        ("ocean", include_str!("../../../libraries/geo/ocean/example.json")),
    ] {
        let input: serde_json::Value = serde_json::from_str(example).unwrap();
        let name = input["name"].as_str().unwrap();
        let mut child = Command::new(support::binary())
            .args(["geo", builder, "--inline", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(example.as_bytes()).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success(), "{builder}: {}", String::from_utf8_lossy(&output.stderr));
        let fragment: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let expected_key = format!("{name}_mesh");
        assert!(
            fragment["geometry"].get(&expected_key).is_some(),
            "{builder} did not emit geometry {expected_key}: {:?}",
            fragment["geometry"].as_object().map(|m| m.keys().collect::<Vec<_>>())
        );

        let topic = format!("geo/{builder}");
        let doc = help(&topic);
        assert!(doc.contains("<name>_mesh"), "{topic} should document <name>_mesh:\n{doc}");
        let cli_help = Command::new(support::binary())
            .args(["geo", builder, "--help"])
            .output()
            .unwrap();
        assert!(cli_help.status.success(), "vork geo {builder} --help: {cli_help:?}");
        let cli_help_text = String::from_utf8(cli_help.stdout).unwrap();
        assert!(
            cli_help_text.contains("<name>_mesh"),
            "vork geo {builder} --help should document <name>_mesh:\n{cli_help_text}"
        );
    }

    let terrain_name_field = help_args(&["field", "geo/terrain.name"]);
    assert!(
        terrain_name_field.contains("<name>_mesh"),
        "geo/terrain.name field help should document <name>_mesh:\n{terrain_name_field}"
    );
}

#[test]
fn unknown_canvas_terms_point_to_existing_help() {
    for (topic, destinations) in [
        ("canvas", &["2d", "composition", "nodes"][..]),
        ("mask", &["field node.mask"]),
        ("clip", &["field node.clip-path"]),
        ("effect", &["field node.filter", "compositor"]),
        ("filter", &["field node.filter"]),
        ("blend", &["field node.mix-blend-mode"]),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vork"))
            .args(["help", topic])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{topic}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        for destination in destinations {
            assert!(stderr.contains(&format!("`vork help {destination}`")), "{stderr}");
            help_args(&destination.split_whitespace().collect::<Vec<_>>());
        }
    }
    for topic in ["paint", "compositor"] {
        let page = help(topic);
        assert!(page.lines().any(|line| {
            ["vork help std --all", "std/bloom", "std.procedurals"].iter().all(|term| line.contains(term))
        }), "{topic} is missing the std pointer");
    }
}

#[test]
fn primitive_and_object_topics_resolve_generated_fields() {
    for topic in ["composition", "camera", "mesh", "light", "asset"] {
        let fields = help_args(&["field", topic]);
        let expected = if topic == "composition" {
            format!("For a motion-graphics clip, see vork help 2d.\n{fields}")
        } else {
            fields
        };
        assert_eq!(help(topic), expected, "{topic}");
        assert_eq!(help_args(&[topic, "--all"]), expected, "{topic}");
    }
    let fields = help_args(&["field", "text"]);
    for args in [&["text"][..], &["text", "--all"][..]] {
        let page = help_args(args);
        let (pointer, generated) = page.split_once("\n\n").expect("3D text pointer");
        assert!(pointer.contains("std text builder") && pointer.contains("vork help std --all"), "{pointer}");
        assert!(pointer.contains("vork help 2d"), "{pointer}");
        assert_eq!(generated, fields);
    }
    assert!(fields.contains("node.font-size (text):"));
    assert!(!fields.contains("node.d (path):"));
    assert!(help("path").contains("node.pathLength (path):"));
    assert!(!help("path").contains("node.font (text):"));
    assert!(help("composition").contains("composition.space:"));
}

#[test]
fn path_topic_points_to_profiles_before_the_canvas_fields() {
    let fields = help_args(&["field", "path"]);
    for args in [&["path"][..], &["path", "--all"][..]] {
        let page = help_args(args);
        let (canvas, rest) = page.split_once('\n').unwrap();
        assert!(canvas.contains("vork help 2d"), "{canvas}");
        let (pointer, rest) = rest.split_once('\n').unwrap();
        assert!(pointer.contains("std/path") && pointer.contains("vork help profiles"), "{pointer}");
        assert_eq!(rest, fields);
    }
}

#[test]
fn motion_graphics_help_routes_to_a_complete_example() {
    for topic in [&[][..], &["composition"], &["text"], &["path"], &["nodes"], &["paint"],
        &["images"], &["animation"], &["captions"], &["compositor"], &["sequences"], &["outputs"],
        &["examples"]] {
        assert!(help_args(topic).contains("vork help 2d"), "{topic:?}");
    }
    let guide = help("2d");
    let (_, example) = guide.split_once("```json\n").unwrap();
    let (json, _) = example.split_once("\n```").unwrap();
    let scene = vork_scene::v2::Scene::from_json(json.as_bytes()).unwrap();
    assert_eq!(scene.track_targets().unwrap()[0][0].to_string(),
        r#"["nodes","title","words","2","opacity"]"#);
    for args in [&["2d"][..], &["text"], &["captions"], &["examples"], &["field", "node.font"]] {
        assert!(help_args(args).contains("Aileron-Bold.otf"), "{args:?}");
    }
    let words = help_args(&["field", "node.words"]);
    for term in ["animation target only", "whitespace-separated", "attached punctuation", "glyphs"] {
        assert!(words.contains(term), "{words}");
    }
}

#[test]
fn profiles_help_documents_and_parses_per_lobe_bounce_objects() {
    let page = help_args(&["profiles", "--all"]);
    for field in [
        "secondary.diffuse.bounces",
        "secondary.glossy.bounces",
        "secondary.transmission.bounces",
    ] {
        assert!(page.contains(field), "profiles --all lost {field}:\n{page}");
    }
    let (_, after) = page
        .split_once("for example\n")
        .expect("profiles --all missing per-lobe bounce example");
    let example = after
        .lines()
        .next()
        .unwrap()
        .trim()
        .trim_end_matches('.');
    let profile = vork_scene::Profile::parse("per-lobe.json", example.as_bytes()).unwrap();
    let settings = profile.resolve(&Default::default()).unwrap();
    let bounces = settings.integrator.path().unwrap().quality.bounces;
    assert_eq!((bounces.total, bounces.diffuse, bounces.glossy, bounces.transmission), (6, 3, 4, 6));
}

#[test]
fn custom_path_profile_denoise_help_matches_inheritance() {
    let profile = vork_scene::Profile::parse("fixed-sampling.json",
        br#"{"version":3,"base":"std/path","sampling":{"noise_target":null}}"#).unwrap();
    let settings = profile.resolve(&Default::default()).unwrap();
    assert!(matches!(&settings.integrator, vork_scene::Integrator::Path(path) if !path.quality.adaptive.enabled));
    assert!(settings.integrator.denoiser().is_some());
    let page = help_args(&["profiles", "--all"]);
    let line = page.lines().find(|line| line.starts_with("settings.denoise:")).unwrap();
    assert!(line.contains("custom profiles inherit their base") && !line.contains("custom profile files false"), "{line}");
}

#[test]
fn help_routes_concepts_fields_and_diagnostics_without_losing_the_schema() {
    for (topic, knob) in [("profiles", "settings.seed"), ("profiles", "settings.denoise")] {
        assert!(!help(topic).lines().any(|line| line.starts_with(knob)), "field line in the {topic} concept page");
        let all = help_args(&[topic, "--all"]);
        assert!(all.lines().any(|line| line.starts_with(knob) && line.contains("; default")), "{topic} --all lost {knob}");
    }
    let denoise = help_args(&["field", "settings.denoise"]);
    assert!(denoise.contains("std/final true, std/path true, std/previs false; custom profiles inherit their base"));
    let summary = help_args(&[]);
    assert!(summary.contains("Edit scene.json") && summary.contains("TOPICS"));
    assert!(summary.contains("vork help --all"));
    assert!(!summary.contains("COMMON FIELDS"));
    let root = help_args(&["--all"]);
    assert!(root.starts_with(summary.trim_end()));
    assert!(!root.contains("--set KEY=VALUE accepts"));
    assert!(help("render").contains("--set KEY=VALUE accepts"));
    for (topic, detail) in [
        ("upgrade", "0.8.0 (from 0.7.0)"),
        ("limits", "Canvas nodes support transform"),
        ("outputs", "EXR channels:"),
        ("render", "SESSION"),
    ] {
        assert!(help(topic).contains(&format!("vork help {topic} --all")));
        assert!(!help(topic).contains(detail));
        assert!(help_args(&[topic, "--all"]).contains(detail));
    }
    for (topic, field, declaration) in [
        ("cameras", "node.material (camera):", "material: material-name|inline material|null = null; omitted = std/camera"),
        ("lights", "node.energy (light):", "energy: number|null; sun W/m²; local W; environment multiplier"),
        ("nodes", "node.geometry (mesh):", "geometry: geometry-name|inline geometry"),
    ] {
        assert!(root.contains(declaration), "root lost {field}");
        assert!(!help_args(&[topic, "--all"]).contains(field), "duplicate {field}");
    }
    assert!(help_args(&["profiles", "--all"]).contains("settings.seed:"));
    assert!(!help("render").contains("settings.seed:"));
    assert!(help("diagnostics").contains("VORK_CACHE_BYTES"));
    assert!(help_args(&["diagnostics", "--all"]).contains("VORK_CACHE_BYTES"));
    assert!(root.contains("repeat --out PATH"));
    let outputs = help("outputs");
    assert!(outputs.contains("vork help outputs --all") && !outputs.contains("<!--"));
    let outputs_all = help_args(&["outputs", "--all"]);
    for contract in ["camera.json", "depth_unit_m", "view_normal RGB8", "motion RGB16", "EXR channels", "aov"] {
        assert!(outputs_all.contains(contract), "outputs --all lost {contract}");
    }
    for detail in ["EXR channels:", "--exr-codec", "OUT.meta.json", "view axis for calibrated", "along the generated ray otherwise"] {
        assert!(outputs_all.contains(detail), "outputs --all lost {detail}");
    }
    assert!(root.contains("all includes render.aovs"));
    assert!(root.contains("applies to every --out"));
    let std_all = help_args(&["std", "--all"]);
    // Deep library signatures and inputs remain one --all away.
    for (library, detail) in [("std", "std.color: blackbody"), ("blender", "blender/filmic look:")] {
        assert!(!help(library).contains(detail), "{library} default shows {detail}");
        assert!(help_args(&[library, "--all"]).contains(detail), "{library} --all lost {detail}");
    }
    // Participating media remain internal; launch help must not advertise them.
    let blender_all = help_args(&["blender", "--all"]);
    for removed in ["absorption_color", "blender.volume", "blender/principled_volume"] {
        assert!(!blender_all.contains(removed), "blender --all advertises removed media: {removed}");
    }
    // The removed scatter builder must not return; OpenPBR inputs such as transmission_scatter may appear.
    assert!(!std_all.lines().any(|line| line.trim_start().starts_with("scatter:")), "std --all advertises the removed scatter builder");
    // Root keeps the fragment contract; retained signatures remain on demand.
    assert!(root.contains("Std builders return {buffers,geometry}"));
    let std_page = help("std");
    assert!(std_page.contains("inline JSON, a file path, or - for stdin"));
    let programs_page = help("programs");
    for builder in ["box", "sphere", "grid", "cylinder", "cone", "torus", "capsule", "revolve", "sweep"] {
        let signature = format!("{builder}:");
        assert!(!root.contains(&signature), "root includes advanced signature {signature}");
        assert!(std_all.lines().any(|line| line.starts_with(&signature)), "std --all missing {builder}");
        assert!(std_page.contains(builder), "std page missing {builder}");
        assert!(programs_page.contains(builder), "programs page missing {builder}");
    }
    assert!(std_all.contains("rounded_box:"));
    for page in [&root, &std_all] {
        assert!(page.contains("omit name: the table key or inline position owns identity"));
    }
    assert!(std_all.contains("vork std expand scene.json > expanded.json"));
    assert!(std_all.contains("Expansion does not validate the whole scene"));
    assert!(std_all.contains("Image references are relative to the working directory by default. Pass an existing scene_dir for a scene saved elsewhere."));
    assert!(!root.contains("rounded_box:"));
    for flag in ["--help", "-h"] {
        let command_help = Command::new(env!("CARGO_BIN_EXE_vork"))
            .env_remove("VORK_HELP_EXAMPLE_MARKERS")
            .args(["std", flag]).output().unwrap();
        assert!(command_help.status.success());
        let command_help = String::from_utf8(command_help.stdout).unwrap();
        assert!(command_help.contains("vork std expand scene.json > expanded.json"));
        assert!(!command_help.contains("<!--"));
        assert!(!command_help.contains("rounded_box:"));
    }
    let schema: serde_json::Value = serde_json::from_str(include_str!("../../../packages/ts/scene.schema.json")).unwrap();
    assert_eq!(schema["$defs"]["Settings"]["properties"]["denoise"]["default"], false);
    assert!(schema["properties"]["render"]["default"].get("settings").is_none(), "render settings are not scene content");
    assert!(schema["$defs"]["Settings"].is_object());
}

#[test]
fn field_and_program_routes_and_topic_suggestions() {
    assert!(help_args(&["field", "node.target"]).contains("aims -Z"));
    assert!(help_args(&["field", "settings.seed"]).contains("u32"));
    let geometry = help_args(&["field", "geometry"]);
    assert!(geometry.contains("geometry.material_ranges.start: u32; first index offset, a multiple of 3"));
    assert!(geometry.contains("geometry.material_ranges.count: u32; number of indices, a multiple of 3"));
    for path in ["mesh.instances.attributes"] {
        assert!(help_args(&["field", path]).contains("JSON shape: {name: string|Buffer object}"));
    }
    assert!(help_args(&["nodes", "--all"]).lines().any(|line|
        line.starts_with("node.instances.attributes (mesh):") && line.contains("JSON shape: {name: string|Buffer object}")));
    assert!(!help_args(&["--all"]).contains("JSON shape:"));
    let abi = help_args(&["programs", "--all"]);
    assert!(abi.lines().any(|line| line.contains("material.inputs.NAME")));
    for name in ["struct ShadingContext", "struct ViewContext", "struct Closure"] {
        assert!(abi.contains(name), "missing {name}");
    }
    let typo = Command::new(env!("CARGO_BIN_EXE_vork")).args(["help", "camras"]).output().unwrap();
    assert_eq!(typo.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&typo.stderr).contains("cameras"));
}

#[test]
fn styled_run_fields_are_listed_with_text_nodes() {
    let nodes = help_args(&["nodes", "--all"]);
    let runs = help_args(&["field", "run"]);
    let fields: Vec<_> = include_str!("../../vork-scene/src/v2/reference.txt")
        .lines().filter(|line| line.starts_with("run.")).collect();
    assert!(!fields.is_empty(), "styled-run field reference is missing");
    for field in fields {
        assert_eq!(nodes.lines().filter(|line| *line == field).count(), 1,
            "nodes --all lost styled-run field {field}");
        assert_eq!(runs.lines().filter(|line| *line == field).count(), 1,
            "run object lookup lost {field}");
    }
}

#[test]
fn every_field_remains_addressable_without_duplicate_topic_listings() {
    let topics: String = ["contract", "nodes", "cameras", "lights", "materials", "paint", "geometry", "buffers",
        "images", "animation", "render", "outputs", "profiles", "programs", "compositor", "std", "geo", "geo/terrain"]
        .iter().map(|topic| help_args(&[topic, "--all"])).collect();
    let root = help_args(&["--all"]);
    // Parse API object blocks back to full wire paths, independent of field selection.
    let mut fields = std::collections::BTreeMap::<String, Vec<&str>>::new();
    let mut object = None;
    for line in root.lines() {
        if let Some(title) = line.strip_suffix(" {") {
            object = Some(match title {
                "Scene" => ("scene", ""), "Node" => ("node", ""),
                "Mesh (type: mesh)" => ("node", "mesh"),
                "Asset (type: asset)" => ("node", "asset"),
                "Camera (type: camera)" => ("node", "camera"),
                "Light (type: light)" => ("node", "light"),
                "Text (type: text, canvas)" => ("node", "text"),
                "Path (type: path, canvas)" => ("node", "path"),
                "Material" => ("material", ""), "Texture binding" => ("material.texture", ""),
                "Attribute binding" => ("material.attribute", ""), "AOV binding" => ("material.aov", ""),
                "Geometry" => ("geometry", ""), "Buffer" => ("buffer", ""), "Image" => ("image", ""),
                "Layer" => ("animation.layer", ""), "Track" => ("animation.track", ""), "Render" => ("render", ""),
                _ => panic!("unknown API object {title}"),
            });
        } else if line == "}" { object = None; }
        else if let (Some((prefix, variant)), Some(field)) = (object, line.strip_prefix("  ")) {
            let (name, declaration) = field.split_once(": ").unwrap();
            let path = if variant.is_empty() { format!("{prefix}.{name}") }
                else { format!("{prefix}.{name} ({variant})") };
            fields.entry(path).or_default().push(declaration);
        }
    }
    for line in include_str!("../../vork-scene/src/v2/reference.txt").lines().filter(|line| !line.is_empty()) {
        let (path, fact) = line.split_once(": ").unwrap();
        assert_eq!(help_args(&["field", path]).lines().filter(|entry| *entry == line).count(), 1, "field lookup lost {line}");
        let in_root = vork_scene::v2::api_field(line);
        assert_eq!(topics.lines().filter(|entry| *entry == line).count(), usize::from(!in_root && !vork_scene::v2::lookup_only_field(line)), "{line}");
        if !in_root { continue; }
        if path.starts_with("node [type=") {
            let variant = path.strip_prefix("node [type=\"").unwrap().strip_suffix("\"]").unwrap();
            assert!(root.contains(&format!("type: {variant}")) || variant == "node" && root.contains("type: node"));
        } else if path == "material.inputs (std/openpbr)" {
            assert!(root.contains(&fact.replace("OpenPBR Surface; accepted inputs:", "std/openpbr inputs:")));
        } else if !path.contains('.') {
            let spelling = match path {
                "coordinates" => "right-handed Y-up; camera local -Z",
                "names" => "Names exclude '/'", "paths" => "paths are scene-relative",
                "structure" => "Topology and program code are fixed",
                "normal maps" => "Normal maps: tangent-space +Y", "colour" => "linear Rec.709",
                _ => panic!("unverified root fact {path}"),
            };
            assert!(root.contains(spelling), "{line}");
        } else {
            let declarations = fields.get(path).unwrap_or_else(|| panic!("root lost {line}"));
            assert_eq!(declarations.len(), 1, "duplicate root field {path}");
            // The root page omits advanced tuning guidance and schema-shape detail.
            let fact = fact.split_once("; JSON shape:").map_or(fact, |(f, _)| f);
            let fact = fact.split_once("; when to change:").map_or(fact, |(f, _)| f);
            let (fact, default) = fact.rsplit_once("; default ").map_or((fact, None), |(f,d)| (f, Some(d)));
            let ty = fact.split("; ").next().unwrap();
            let expected = default.map_or_else(|| ty.to_owned(), |d| format!("{ty} = {d}"));
            assert_eq!(declarations[0].split("; ").next().unwrap(), expected, "{line}");
        }
    }
    assert!(!include_str!("../../vork-scene/src/v2/reference.txt").lines()
        .any(|line| line.starts_with("hair.")));
    let std = help_args(&["std", "--all"]);
    assert!(std.contains("std/hair.parametrization: enum color|melanin|absorption"));
    let retired = Command::new(env!("CARGO_BIN_EXE_vork"))
        .args(["help", "field", "hair.roughness"]).output().unwrap();
    assert_eq!(retired.status.code(), Some(2));
    assert!(root.contains("OpenPBR Surface 1.1.1") && root.contains("TOPIC [--all]"));
    assert!(root.contains("std/openpbr inputs: base_weight base_color"));
    assert!(!help("materials").contains("OpenPBR Surface 1.1.1"));
}

#[test]
fn image_render_help_matches_capture_fields_and_settings() {
    let help = help_args(&["field", "image.render"]);
    for field in ["camera", "root", "resolution", "background"] {
        assert!(help.contains(&format!("image.render.{field}:")), "{field}");
    }
    assert!(help_args(&["field", "image.composition"]).contains("image.composition.compositor:"));
    assert!(help.contains("inherits the parent’s profile settings, including its sample budget and any --set samples override"));
    assert!(help.contains("closed shutter"));
    assert!(help_args(&["images", "--all"]).contains("aperture sampling is renderer-selected"));
    assert!(!help.contains("image.render.seed") && !help.contains("image.render.motion_blur"));
}

fn field_error(path: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_vork"))
        .args(["help", "field", path]).output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    let error = String::from_utf8(output.stderr).unwrap();
    assert_eq!(error.lines().count(), 1, "{error}");
    error
}

#[test]
fn wrong_field_prefix_points_to_the_field_and_setting_override() {
    for (path, expected) in [
        ("render.seed", "settings.seed (profile setting; set with --set seed=...)"),
        ("camera.energy", "node.energy (light)"),
        ("render.denoise", "settings.denoise (profile setting; set with --set denoise=...)"),
    ] {
        let error = field_error(path);
        assert!(error.contains(expected), "{error}");
        assert!(!error.contains("Nearest valid names"), "{error}");
    }
}

#[test]
fn library_and_program_field_lookups_point_to_library_help() {
    for library in ["std", "blender"] {
        for path in [library.to_owned(), format!("{library}/unknown_program")] {
            let error = field_error(&path);
            assert!(error.contains("Nearest valid names"), "{error}");
            assert!(error.contains(&format!("vork help {library} --all`")), "{error}");
        }
    }
}

#[test]
fn field_typos_rank_full_paths_leaves_and_prefix_areas() {
    for (path, expected) in [
        ("composition.veiw", "composition.view"),
        ("node.enrgy", "node.energy (light)"),
        ("settings.sed", "settings.seed"),
        ("render.motion_blur.shuter", "render.motion_blur.shutter"),
    ] {
        let error = field_error(path);
        assert!(error.contains(&format!("did you mean {expected:?}?")), "{error}");
    }
}

#[test]
fn procedural_help_exposes_callable_signatures_and_enum_spelling() {
    assert!(help_args(&["blender", "--all"]).contains("blender.procedurals: noise"));
    let all = help_args(&["blender", "--all"]);
    for signature in ["noise(p, NoiseOptions", "noise_color(p, NoiseOptions", "voronoi(p, VoronoiOptions",
        "white_noise(p, dimensions=3", "gabor(p, GaborOptions",
        "Smooth_F1", "Chebychev",
        "NoiseType: FBM"] {
        assert!(all.contains(signature), "missing {signature}");
    }
    assert!(!all.contains("noise(ctx.rest_position)"));
    assert!(help_args(&["programs", "--all"]).contains("Closure|Blend|Hair surface(ShadingContext, Inputs)"));
}


#[test]
fn camera_enum_tokens_come_from_program_reflection() {
    for (field,tokens) in [("projection","persp|ortho"),("fit","auto|horizontal|vertical")] {
        let line=format!("std/camera.{field}: enum {tokens}");
        for text in [help("cameras"),help_args(&["std","--all"]),help_args(&["field","std/camera"]),help_args(&["field",&format!("std/camera.{field}")])] {
            assert!(text.contains(&line),"missing {line} in {text}");
        }
    }
}

#[test]
fn help_closed_pipe_exits_successfully() {
    use std::process::{Command, Stdio};
    let mut child = Command::new(env!("CARGO_BIN_EXE_vork"))
        .args(["help", "std", "--all"])
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    drop(child.stdout.take());
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(output.stderr.is_empty(), "{}", String::from_utf8_lossy(&output.stderr));
}

#[test]
fn optics_and_compositor_programs_are_directly_findable() {
    let camera = help("std/camera");
    assert!(camera.contains("std/camera.lens: number; mm; default 50"));
    assert!(camera.contains("std/camera.shift: vec2; default [0,0]"));
    for name in ["lens", "sensor_width", "ortho_scale", "shift", "clip_start", "use_dof", "aperture_ratio"] {
        let line = format!("std/camera.{name}:");
        assert!(camera.contains(&line), "{line}");
        assert!(help_args(&["field", &format!("std/camera.{name}")]).contains(&line));
    }
    assert!(help_args(&["field", "camera.material"]).contains("node.material (camera)"));
    let compositor=help_args(&["compositor","--all"]);
    assert!(compositor.contains("compositor_sample(image,uv)"));
    let root=help_args(&[]);
    assert!(!root.contains("post: colour adaptation"));
    assert!(!root.contains("blender: Blender Slang functions"));
}

#[cfg(target_os = "linux")]
#[test]
fn stdout_filesystem_failure_keeps_io_category() {
    let output = Command::new(env!("CARGO_BIN_EXE_vork")).arg("help")
        .stdout(std::fs::File::options().write(true).open("/dev/full").unwrap()).output().unwrap();
    assert_eq!(output.status.code(), Some(5), "{output:?}");
}

#[test]
fn material_pages_include_the_generated_input_contract() {
    for (program, example) in [
        ("std/soil", r#""inputs":{"tint":{"attribute":"COLOR_0"}}"#),
        ("std/ground", r#""inputs":{"tint":{"attribute":"COLOR_0"}}"#),
        ("std/stone", r#""inputs":{"tint":{"attribute":"_TINT"}}"#),
    ] {
        let contract = help_args(&["field", program]);
        assert!(contract.contains(&format!("{program}.tint: Attribute(3, Float); default unbound")));
        for args in [&[program][..], &[program, "--all"]] {
            let text = help_args(args);
            let prose = text.strip_suffix(&contract)
                .unwrap_or_else(|| panic!("help {args:?} is missing its generated inputs:\n{text}"));
            assert!(prose.contains(example), "{text}");
        }
    }
}

#[test]
fn bundled_program_contracts_are_exactly_addressable() {
    for program in ["std/hair", "std/sky", "std/text"] {
        let exact = help_args(&["field", program]);
        if program == "std/text" {
            assert_eq!(help(program), exact);
        } else {
            assert!(help(program).ends_with(&exact));
        }
        assert!(help_args(&["std", "--all"]).contains(&exact));
    }
    assert!(!help("cameras").contains("std/hair."));
}

#[test]
fn every_bundled_program_input_is_addressable() {
    for library in vork_scene::libraries::LIBRARIES {
        let listing = help_args(&[library.name, "--all"]);
        for module in library.modules.iter().filter(|module| module.material) {
            let fields = help_args(&["field", module.name]);
            assert!(!fields.is_empty(), "{}", module.name);
            for line in fields.lines() {
                let path = line.split_once(':').unwrap().0;
                assert_eq!(help_args(&["field", path]).trim(), line);
                assert!(listing.contains(line), "{path}");
            }
        }
    }
    for field in ["std/agx.exposure", "std/openpbr.emission_luminance", "std/openpbr.transmission_depth", "material.inputs.transmission_depth"] {
        assert!(help_args(&["field", field]).contains("default"));
    }
    assert!(help_args(&["field", "std/agx.exposure"]).contains("stops"));
    assert!(help_args(&["field", "std/agx.lut"]).contains("default bundled image"));
    let error = field_error("std/agx.exposur");
    assert!(error.contains("std/agx.exposure") && error.contains("vork help std --all"));
}

#[test]
fn std_arguments_accept_inline_json_files_and_stdin() {
    check_builder_arguments(["std", "rounded_box"], "{}");
}

#[test]
fn smoke_help_resolves_aliases_and_exposes_commands() {
    let smoke = help("smoke");
    assert_eq!(smoke, help("sim/smoke"));
    assert_eq!(smoke, help_args(&["sim", "smoke"]));
    assert!(!smoke.contains("simulation.repeats"), "smoke pressure repeats are solver-owned");
    for command in [
        "vork sim smoke",
        "--output",
        "vork help take",
        "vork help programs",
        "vork ask",
    ] {
        assert!(smoke.contains(command), "smoke help missing {command}");
    }
}

#[test]
fn sim_callback_help_documents_every_sim_slang_struct_member() {
    use std::collections::{BTreeMap, BTreeSet};

    // Parse every `public struct Name { public <type> <field>[ = ...]; ... }` in libraries/sim/sim.slang.
    let sim_slang = include_str!("../../../libraries/sim/sim.slang");
    let mut structs: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut current: Option<(String, Vec<(String, String)>)> = None;
    for raw_line in sim_slang.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("public struct ") {
            let name = rest.split([' ', '{']).next().unwrap().to_owned();
            current = Some((name, Vec::new()));
            continue;
        }
        if let Some((_, fields)) = current.as_mut() {
            if line.starts_with('}') {
                let (name, fields) = current.take().unwrap();
                structs.insert(name, fields);
                continue;
            }
            if let Some(member) = line.strip_prefix("public ")
                && let Some(decl) = member.strip_suffix(';')
            {
                let decl = decl.split('=').next().unwrap().trim();
                if decl.contains('(') {
                    continue;
                }
                let mut parts = decl.split_whitespace();
                if let (Some(ty), Some(field), None) = (parts.next(), parts.next(), parts.next()) {
                    fields.push((ty.to_owned(), field.to_owned()));
                }
            }
        }
    }
    assert!(structs.contains_key("Point") && structs.contains_key("Cell"), "{structs:?}");

    // Discover every sim library that registers callbacks in libraries/sim/hooks.rs.
    let sim_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../libraries/sim");
    let hooks_index = std::fs::read_to_string(sim_dir.join("hooks.rs")).unwrap();
    let mut libs = Vec::new();
    let mut cursor = hooks_index.as_str();
    while let Some(pos) = cursor.find("include!(\"") {
        let after = &cursor[pos + "include!(\"".len()..];
        let end = after.find("\")").unwrap();
        let rel = &after[..end];
        let lib = rel.strip_suffix("/hooks.rs").expect("expected <lib>/hooks.rs");
        libs.push(lib.to_owned());
        cursor = &after[end + 2..];
    }
    assert!(!libs.is_empty(), "libraries/sim/hooks.rs must list callback libraries");

    let parse_documented_struct = |text: &str, name: &str| -> Option<Vec<(String, String)>> {
        let needle = format!("{name} {{");
        let start = text.find(&needle)?;
        let after = &text[start + needle.len()..];
        let end = after.find('}')?;
        let body = &after[..end];
        let mut members = Vec::new();
        for item in body.split(';') {
            let decl = item.split('=').next().unwrap().trim();
            if decl.is_empty() {
                continue;
            }
            let mut parts = decl.split_whitespace();
            if let (Some(ty), Some(field), None) = (parts.next(), parts.next(), parts.next()) {
                members.push((ty.to_owned(), field.to_owned()));
            }
        }
        Some(members)
    };

    for lib in &libs {
        let hooks_src = std::fs::read_to_string(sim_dir.join(lib).join("hooks.rs")).unwrap();
        let mut used_structs = BTreeSet::new();
        for line in hooks_src.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("signature:") {
                let sig = rest.trim().trim_end_matches(',').trim_matches('"');
                for token in sig.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                    if structs.contains_key(token) {
                        used_structs.insert(token.to_owned());
                    }
                }
            }
        }
        assert!(!used_structs.is_empty(), "sim/{lib} hooks should reference sim.slang structs");

        let topic = format!("sim/{lib}");
        let short = help(lib);
        let full_topic = help(&topic);
        let all = help_args(&[&topic, "--all"]);
        assert_eq!(short, full_topic, "vork help {lib} and vork help {topic} should agree");

        for page in [&full_topic, &all] {
            for struct_name in &used_structs {
                let expected = &structs[struct_name];
                let documented = parse_documented_struct(page, struct_name).unwrap_or_else(|| {
                    panic!("{topic} help must document `{struct_name} {{ ... }}`")
                });
                assert_eq!(
                    &documented, expected,
                    "{topic} help `{struct_name}` members drifted from libraries/sim/sim.slang"
                );
            }
        }
    }
}

#[test]
fn sim_arguments_accept_inline_json_files_and_stdin() {
    check_builder_arguments(["sim", "smoke"], r#"{"scene":{"version":2,"nodes":[]},"options":{"name":"gas"}}"#);
}

fn check_builder_arguments(builder: [&str; 2], request: &str) {
    use std::{io::Write, process::Stdio};
    let dir = tempfile::tempdir().unwrap();
    let with_bom = format!("\u{feff}{request}");
    std::fs::write(
        dir.path().join("options with spaces.json"),
        with_bom.as_bytes(),
    )
    .unwrap();
    std::fs::write(dir.path().join("{}"), br#"{"name":"wrong"}"#).unwrap();
    std::fs::write(dir.path().join("bad.json"), "{").unwrap();
    let command = |argument: &str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_vork"));
        command
            .current_dir(dir.path())
            .args(builder).arg(argument);
        command
    };

    let inline = command(request).output().unwrap();
    assert!(inline.status.success(), "{inline:?}");
    assert!(!String::from_utf8_lossy(&inline.stdout).contains("wrong"));
    let file = command("options with spaces.json").output().unwrap();
    assert!(file.status.success(), "{file:?}");
    assert_eq!(file.stdout, inline.stdout);

    let mut child = command("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(with_bom.as_bytes())
        .unwrap();
    let stdin = child.wait_with_output().unwrap();
    assert!(stdin.status.success(), "{stdin:?}");
    assert_eq!(stdin.stdout, inline.stdout);

    let missing = command("missing.json").output().unwrap();
    assert_eq!(missing.status.code(), Some(3));
    let message = String::from_utf8_lossy(&missing.stderr);
    assert!(
        message.contains("inline JSON, a file path, or - for stdin")
            && message.contains("no such file"),
        "{message}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let private = dir.path().join("private");
        std::fs::create_dir(&private).unwrap();
        std::fs::write(private.join("options.json"), "{}").unwrap();
        std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o600)).unwrap();
        let denied = std::fs::metadata(private.join("options.json"))
            .is_err_and(|error| error.kind() == std::io::ErrorKind::PermissionDenied);
        let inaccessible = command("private/options.json").output().unwrap();
        std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o700)).unwrap();
        if denied {
            // Real I/O failures use the CLI's filesystem exit code.
            assert_eq!(inaccessible.status.code(), Some(5));
            let message = String::from_utf8_lossy(&inaccessible.stderr);
            assert!(
                message.contains("private/options.json") && message.contains("Permission denied"),
                "{message}"
            );
        }
    }
    let bad = command("bad.json").output().unwrap();
    assert_eq!(bad.status.code(), Some(3));
    let message = String::from_utf8_lossy(&bad.stderr);
    assert!(
        message.contains(&format!("invalid JSON in {} argument file", builder[0])) && message.contains("bad.json"),
        "{message}"
    );
}

#[test]
fn quoted_help_arguments_match_separate_arguments() {
    for (quoted, separate) in [
        ("programs --all", vec!["programs", "--all"]),
        ("field node.target", vec!["field", "node.target"]),
        ("  profiles  ", vec!["profiles"]),
        ("--all", vec!["--all"]),
    ] {
        assert_eq!(help_args(&[quoted]), help_args(&separate));
    }
    for args in [vec!["nope --all"], vec!["programs extra"], vec!["field node.target extra"], vec!["field node.target", "other"]] {
        let output = Command::new(env!("CARGO_BIN_EXE_vork")).arg("help").args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
}

#[test]
fn deferred_help_contracts_are_explicit_on_public_routes() {
    for args in [vec!["field", "image.file"], vec!["images", "--all"], vec!["--all"]] {
        let text = help_args(&args);
        assert!(text.contains("half-float"), "missing image precision: {args:?}");
        assert!(!text.contains("exact data"));
    }
    for field in ["node.size", "node.size_y"] {
        assert!(help_args(&["field", field]).contains("only rectangle or ellipse"));
    }
    let cameras = help("cameras");
    for contract in ["full width", "full height", "width/height", "Horizontal", "Vertical", "Auto", "scene bounds"] {
        assert!(cameras.contains(contract), "camera help lost {contract}");
    }
    assert!(help_args(&["outputs", "--all"]).contains("EXR stills require %06d"));
    assert!(help("profiles").contains("unchanged evaluated scene inputs, frame identity, render settings and backend"));
    assert!(help("sdk").contains("Regenerate SDK-written scenes with the matching SDK after upgrading."));
}

#[test]
fn fluid_help_names_geometry_and_buffer_output_namespaces() {
    for args in [&["fluid"][..], &["fluid", "--all"][..]] {
        let text = help_args(args);
        for key in [
            "geometry[\"water\"]", "buffers[\"surface\"]",
            "geometry[\"floor_film\"]", "buffers[\"film_surface\"]",
            "geometry[\"whitewater\"]", "buffers[\"white_draw_position\"]",
            "buffers[\"white_width\"]", "buffers[\"white_count\"]",
            "buffers[\"white_draw_id\"]", "whitewater_budget > 0",
        ] {
            assert!(text.contains(key), "{args:?} lost output contract {key}");
        }
    }
}

#[test]
fn active_help_describes_built_output() {
    let field = help_args(&["field", "node.active"]);
    assert!(field.contains("false removes picture and sound"), "{field}");
}

#[test]
fn path_stroke_shape_includes_supported_image_paint() {
    for field in ["node.stroke (path)", "node.fill (path)"] {
        let paint = help_args(&["field", field]);
        assert!(paint.contains("ImagePaint object"), "{paint}");
    }
}

#[test]
fn fill_help_lists_image_fit_options() {
    let fill = help_args(&["field", "node.fill"]);
    for kind in ["path", "text"] {
        assert!(fill.lines().any(|line| {
            line.starts_with(&format!("node.fill ({kind}):"))
                && line.contains("fit: contain|cover|fill|none|null")
        }), "{fill}");
    }
}

#[test]
fn canvas_limits_are_explicit_where_the_features_are_advertised() {
    for topic in ["render", "sdk", "limits"] {
        for args in [vec![topic], vec![topic, "--all"]] {
            assert!(!help_args(&args).contains("Sessions reject canvas documents"), "{args:?}");
        }
    }
    for args in [["ask", "--all"], ["limits", "--all"]] {
        assert!(help_args(&args).contains("Canvas nodes support transform"), "{args:?}");
    }
    assert!(help("ask").contains("Canvas nodes support transform"));
    let restriction = "A canvas inside a canvas cannot set viewBox or preserveAspectRatio";
    assert!(help("nodes").contains(restriction));
    for topic in ["images", "limits"] {
        assert!(help(topic).contains("For nested canvas fields, see vork help nodes"));
        assert!(!help_args(&[topic, "--all"]).contains(restriction));
    }
    for field in ["composition.viewBox", "composition.preserveAspectRatio"] {
        assert!(help_args(&["field", field]).contains("unsupported on a canvas inside a canvas"), "{field}");
    }
}

#[test]
fn std_slang_topics_cover_every_export_and_alias() {
    use std::collections::BTreeMap;

    let index = help_args(&["std", "--all"]);
    for module in vork_scene::libraries::library("std").unwrap().modules {
        let page = help(module.name);
        let leaf = module.name.strip_prefix("std/").unwrap();
        assert!(index.lines().any(|line| line.trim() == module.name));
        assert!(page.lines().any(|line| line == module.name));
        assert_eq!(page, help_args(&["std", leaf]));
        assert_eq!(page, help(&format!("std.{leaf}")));

        // This inventory is independent of the help generator. Count overloads
        // individually and require a declaration line for each.
        let mut exports = BTreeMap::new();
        for line in module.source.lines() {
            let Some(decl) = line.strip_prefix("public ").or_else(|| line.strip_prefix("export ")) else {
                continue;
            };
            let head = decl.split(['(', '<']).next().unwrap();
            let words = head.split_whitespace().collect::<Vec<_>>();
            if let [ty, name] = words[..]
                && !matches!(ty, "struct" | "interface" | "enum")
                && !head.contains(['{', ';', '='])
            {
                *exports.entry(name).or_insert(0) += 1;
            }
        }
        let examples = page.lines().filter(|line| line.starts_with("  Example  ")).count();
        assert!(examples >= exports.values().sum::<usize>(), "{}", module.name);
        for (name, count) in exports {
            let declarations = page.lines().filter(|line| {
                line.split_once('(').is_some_and(|(head, _)| {
                    let head = head.split('<').next().unwrap();
                    !head.starts_with(char::is_whitespace)
                        && head.split_whitespace().nth(1) == Some(name)
                })
            }).count();
            assert_eq!(declarations, count, "{}/{name}", module.name);
        }
    }

    assert!(help("std/color").contains("  nm — wavelength in nanometres\n  Example  wavelength();"));

    let procedurals = help("std/procedurals");
    for line in [
        "float noise(float3 vector, NoiseOptions options = NoiseOptions())",
        "float3 direction = float3(1.41421356237,1.41421356237,0.)",
        "    float detail = 2. — additional octaves after the base octave",
        "  Example  NoiseOptions options = NoiseOptions(); options.scale = 8.0; options.detail = 3.0; float value = noise(float3(0.12, 0.34, 0.56), options);",
    ] {
        assert!(procedurals.contains(line), "{line}");
    }
}

#[test]
fn procedural_help_is_independent_of_constructor_formatting() {
    let source = include_str!("../../../libraries/std/procedurals.slang");
    let notes = include_str!("../../../docs/help/std-slang.txt").replace("\r\n", "\n");
    let reformatted = source.replace(
        "public __init() {}",
        "public\n    __init /* default constructor */ (\n    )\n    {\n    }",
    );
    assert_ne!(source, reformatted);

    let generate = |procedurals| {
        let modules = vork_scene::libraries::library("std").unwrap().modules;
        std_help::generate_index(&notes, modules.iter().map(|module| {
            let source = if module.name == "std/procedurals" { procedurals } else { module.source };
            (module.name, source, module.material)
        }))
    };
    let original = generate(source);
    assert!(original.contains("\\n    float scale = 5. —"));
    assert_eq!(original, generate(&reformatted));

    let whitespace = source.replace("public float noise(", "public\tfloat noise(");
    assert_ne!(source, whitespace);
    assert_eq!(original, generate(&whitespace));
}

#[test]
fn shader_help_reads_each_top_level_declaration() {
    let source = concat!(
        "struct Hidden { public float method() { return 0; } }; ",
        "public\tfloat first() { return 1; } export\r\nfloat second();",
    );
    let index = std_help::generate_index("", [("std/test", source, false)]);
    assert!(index.contains("float first()"));
    assert!(index.contains("float second()"));
    assert!(!index.contains("method()"));
}

#[test]
fn terrain_help_documents_every_accepted_option() {
    fn check_fields(value: &serde_json::Value, path: &str, help: &str) {
        if let Some(fields) = value.as_object() {
            for (key, value) in fields {
                let path = format!("{path}.{key}");
                assert!(help.lines().any(|line| line.starts_with(&format!("{path}: "))), "{path}");
                check_fields(value, &path, help);
            }
        }
        if let Some(items) = value.as_array() {
            for item in items {
                check_fields(item, &format!("{path}[]"), help);
            }
        }
    }

    let options = serde_json::json!({
        "name": "hill",
        "height": [[0, 0], [0, 1]],
        "spacing": 2,
        "origin": [1, 2],
        "noise": {"amplitude": 0.1, "wavelength": 8, "seed": 1},
        "erode": {"steps": 2, "rain": 0.02, "repose": 0.6},
        "strata": {
            "beds": [{"thickness": 2, "erodibility": 0.5}],
            "datum": 1,
            "dip": [0.1, 0.2],
            "warp": {"amplitude": 0.2, "wavelength": 10, "seed": 2}
        },
        "cliffs": {
            "joints": [{"strike": 0, "spacing": 4}, {"strike": 1, "spacing": 5}],
            "retreat": 0.5,
            "seed": 3
        },
        "height_mask": [0, 1],
        "slope_mask": [0.1, 0.5]
    });
    serde_json::from_str::<vork_scene::libraries::terrain::TerrainOptions>(&options.to_string())
        .expect("the documented terrain options must be accepted");

    let terrain = help("geo/terrain");
    check_fields(&options, "geo/terrain", &terrain);
    assert_eq!(help_args(&["geo", "terrain", "--all"]), terrain);
    let erode = help("geo/terrain.erode");
    assert_eq!(help_args(&["field", "geo/terrain.erode"]), erode);
    check_fields(&options["erode"], "geo/terrain.erode", &erode);

    let defaults: vork_scene::libraries::terrain::TerrainOptions = serde_json::from_str(
        r#"{"name":"hill","height":[[0,0],[0,1]],"spacing":2,"erode":{"steps":2,"rain":0.02}}"#,
    ).unwrap();
    let repose = serde_json::to_string(&defaults.erode.unwrap().repose).unwrap();
    assert!(erode.lines().any(|line| line.starts_with("geo/terrain.erode.repose: ")
        && line.ends_with(&format!("(default {repose})"))));
    assert!(erode.lines().any(|line| line.starts_with("geo/terrain.erode.rain: ")
        && line.ends_with("(required)")));

    let command = Command::new(support::binary()).args(["geo", "terrain", "--help"])
        .output().unwrap();
    assert!(command.status.success(), "{command:?}");
    check_fields(&options, "geo/terrain", &String::from_utf8(command.stdout).unwrap());
}

#[test]
fn node_kind_help_surfaces_type_specific_fields_before_common_node_fields() {
    for (topic, specific) in [
        ("asset", "node.file (asset):"),
        ("path", "node.stroke-dasharray (path):"),
        ("text", "node.font (text):"),
        ("mesh", "node.geometry (mesh):"),
    ] {
        let page = help(topic);
        let specific_pos = page.find(specific).unwrap_or_else(|| panic!("{specific} missing from {topic}"));
        let common_pos = page.find("node.active:").unwrap_or_else(|| panic!("node.active missing from {topic}"));
        assert!(specific_pos < common_pos, "{topic}: expected {specific} before common node.active");
    }
}

#[test]
fn fresh_agent_help_discovery_and_recipes() {
    let root = help_args(&[]);
    assert!(root.contains("sim/particles"), "root help should list sim/particles");
    assert!(help("sim").contains("sim particles"), "sim help should list sim particles");

    let help_3d = Command::new(support::binary()).args(["help", "3d"]).output().unwrap();
    assert!(!help_3d.status.success());
    let stderr = String::from_utf8_lossy(&help_3d.stderr);
    assert!(stderr.contains("vork help nodes"), "vork help 3d should point to nodes: {stderr}");

    let help_cloth = Command::new(support::binary()).args(["help", "cloth"]).output().unwrap();
    assert!(!help_cloth.status.success());
    let cloth_stderr = String::from_utf8_lossy(&help_cloth.stderr);
    assert!(cloth_stderr.contains("vork help sim/soft"), "vork help cloth should point to sim/soft: {cloth_stderr}");

    let particles = help("sim/particles");
    assert!(particles.contains("public struct Inputs") && particles.contains("ParticleBirth"), "sim/particles help should document callback types");
    assert!(particles.contains("size is constant particle radius") && particles.contains("<name>_points.materials") && particles.contains("embers_points"), "sim/particles help should document constant size, _points material override, and orange ember example");
    assert!(help_args(&["std", "--all"]).contains("sun_elevation"), "std --all should list vork std sky options");
}

#[test]
fn take_help_discovers_subcommands_and_export_flags() {
    let take_help = help("take");
    for command in ["vork take publish", "vork take export", "vork take events"] {
        assert!(take_help.contains(command), "vork help take missing {command}:\n{take_help}");
    }

    let take_cmd_help = Command::new(support::binary()).args(["take", "--help"]).output().unwrap();
    assert!(take_cmd_help.status.success(), "{take_cmd_help:?}");
    let take_cmd_help = String::from_utf8(take_cmd_help.stdout).unwrap();
    for subcommand in ["events", "export", "publish"] {
        assert!(
            take_cmd_help.lines().any(|line| line.trim_start().starts_with(subcommand)),
            "vork take --help missing subcommand {subcommand}:\n{take_cmd_help}"
        );
    }

    let export_cmd_help = Command::new(support::binary()).args(["take", "export", "--help"]).output().unwrap();
    assert!(export_cmd_help.status.success(), "{export_cmd_help:?}");
    let export_cmd_help = String::from_utf8(export_cmd_help.stdout).unwrap();
    for token in ["vork take export", "--output", "<FILE>"] {
        assert!(export_cmd_help.contains(token), "vork take export --help missing {token}:\n{export_cmd_help}");
    }
}

#[test]
fn photon_caustics_help_exposes_identifiers_and_routes() {
    let lights = help_args(&["lights", "--all"]);
    for identifier in ["secondary.indirect_clamp", "photon_caustics_unavailable", "mask_caustic"] {
        assert!(lights.contains(identifier), "lights --all missing {identifier}");
    }

    for (label, page) in [
        ("profiles", help("profiles")),
        ("profiles --all", help_args(&["profiles", "--all"])),
        ("limits --all", help_args(&["limits", "--all"])),
    ] {
        assert!(page.contains("vork help lights --all"), "{label} missing route to vork help lights --all");
    }
    assert!(help_args(&["profiles", "--all"]).contains("secondary.indirect_clamp"));
}

#[test]
fn help_exposes_texcoord_0_identifier() {
    for (label, page) in [
        ("materials", help("materials")),
        ("geometry --all", help_args(&["geometry", "--all"])),
        ("programs --all", help_args(&["programs", "--all"])),
    ] {
        assert!(page.contains("TEXCOORD_0"), "{label} help should name TEXCOORD_0");
    }
}

#[test]
fn lightgroup_help_exposes_partition_and_clamp_identifiers() {
    for topic in ["outputs", "compositor", "lights"] {
        let text = help_args(&[topic, "--all"]);
        for identifier in ["lightgroup", "noisy_image.rgb", "secondary.indirect_clamp"] {
            assert!(
                text.contains(identifier),
                "{topic} --all missing {identifier:?}:\n{text}"
            );
        }
    }
    assert!(help_args(&["outputs", "--all"]).contains("vork help profiles --all"));
}
