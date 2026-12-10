//! Build-time Slang compilation: every hand-written entry point becomes SPIR-V
//! (Vulkan) and MSL (Metal) plus Slang's reflection for both, embedded through
//! `$OUT_DIR/slang_shaders.rs`. Both targets compile on every host so the
//! layout tests check the Metal resource indices on Linux too.
use std::{
    fmt::Write,
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Mutex, Once,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};
use vork_slang::renderer_registry;

#[path = "src/forward_variant.rs"]
#[allow(dead_code)]
mod forward_variant;
use forward_variant::{ForwardKey, METAL_TARGET, NATIVE_OPTIMIZATION, SLANG_FLAGS, SPIRV_TARGET, Stage};

#[path = "src/resolve_native.rs"]
#[allow(dead_code)] // material_base serves the runtime resolve pass only.
mod resolve_native;
#[path = "src/camera_native.rs"]
mod camera_native;
#[path = "src/surface_native.rs"]
mod surface_native;
use surface_native::SurfaceInterface;
#[path = "src/camera_dispatch_native.rs"]
#[allow(dead_code)]
mod camera_dispatch_native;

struct ShaderUnit<'a> {
    name: String,
    path: PathBuf,
    entry: &'a str,
    stage: &'a str,
}

impl<'a> ShaderUnit<'a> {
    fn new(name: String, path: PathBuf, entry: &'a str, stage: &'a str) -> Self {
        Self { name, path, entry, stage }
    }
}

/// Generated Slang modules importable by both build-time shaders and runtime
/// variant workspaces. Registering each module here writes it to `slang-modules`
/// and emits it directly into `native::SOURCES`, eliminating a separate
/// hand-maintained filename allowlist.
struct RuntimeModules {
    dir: PathBuf,
    exported: std::collections::BTreeMap<String, PathBuf>,
}

impl RuntimeModules {
    fn new(dir: PathBuf) -> Self {
        fs::create_dir_all(&dir).unwrap();
        Self { dir, exported: std::collections::BTreeMap::new() }
    }

    fn write(&mut self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let path = self.dir.join(format!("{name}.slang"));
        fs::write(&path, contents).unwrap();
        let previous = self.exported.insert(name.to_owned(), path.clone());
        assert!(previous.is_none(), "duplicate runtime generated Slang module {name}");
        path
    }

    fn copy(&mut self, name: &str, source: &str) -> PathBuf {
        println!("cargo:rerun-if-changed={source}");
        let path = self.dir.join(format!("{name}.slang"));
        fs::copy(source, &path).unwrap();
        let previous = self.exported.insert(name.to_owned(), path.clone());
        assert!(previous.is_none(), "duplicate runtime generated Slang module {name}");
        path
    }

    /// Remove stale files left by earlier builds so `-I` never resolves an
    /// unregistered generated module.
    fn prune_stale(&self) {
        let keep: std::collections::BTreeSet<&Path> =
            self.exported.values().map(PathBuf::as_path).collect();
        prune_dir(&self.dir, &keep);
    }
}

fn prune_dir(dir: &Path, keep: &std::collections::BTreeSet<&Path>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            prune_dir(&path, keep);
            let _ = fs::remove_dir(&path);
        } else if !keep.contains(path.as_path()) {
            fs::remove_file(&path).unwrap();
        }
    }
}

/// Each shader owns its entry list beside its source (`<module>.entries`).
fn entries() -> Vec<(String, String, String)> {
    let mut files: Vec<_> = fs::read_dir("shaders")
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "entries"))
        .collect();
    files.sort();
    let mut entries = Vec::new();
    for file in files {
        let module = file.file_stem().unwrap().to_str().unwrap();
        assert!(
            file.with_extension("slang").is_file(),
            "missing shader for {}",
            file.display()
        );
        for line in fs::read_to_string(&file).unwrap().lines() {
            let line = line.split('#').next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            let words: Vec<_> = line.split_whitespace().collect();
            assert!(
                words.len() == 2 && matches!(words[1], "vertex" | "fragment" | "compute"),
                "invalid entry in {}: {line}",
                file.display()
            );
            entries.push((module.to_owned(), words[0].to_owned(), words[1].to_owned()));
        }
    }
    entries
}

// A pass owns resource-register defines and compiler options beside its source.
fn module_options(command: &mut Command, module: &Path, entry: Option<&str>, target: Option<&str>) {
    if let Some(flag) = forward_variant::raster_film_flag(module.file_stem().unwrap().to_str().unwrap(), entry) {
        command.arg(flag);
    }
    let path = module.with_extension("defines");
    if let Ok(defines) = fs::read_to_string(&path) {
        for define in defines.split_whitespace() {
            command.arg(format!("-D{define}"));
        }
    }
    // Module validation emits target-independent IR. Options such as fp-mode
    // require a target and belong to the native entry compilation below.
    if let Some(target) = target {
        for define in target_defines(module, target) {
            command.arg(format!("-D{define}"));
        }
        if let Ok(flags) = fs::read_to_string(module.with_extension("flags")) {
            command.args(flags.split_whitespace());
        }
        if let Ok(flags) = fs::read_to_string(module.with_extension(format!("{target}.flags"))) {
            command.args(flags.split_whitespace());
        }
    }
}

// Target-specific compiler boundaries must not change the other backend.
fn target_defines(module: &Path, target: &str) -> Vec<String> {
    fs::read_to_string(module.with_extension(format!("{target}.defines")))
        .unwrap_or_default().split_whitespace().map(str::to_owned).collect()
}

// A module may restrict its registered native artifacts beside its entries.
// Modules may omit a target when their entry is not used by that backend.
fn targets(module: &Path) -> Vec<&'static str> {
    match fs::read_to_string(module.with_extension("targets")) {
        Ok(text) => {
            assert_eq!(text.trim(), "spirv", "unsupported target list for {}", module.display());
            vec!["spirv"]
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => vec!["spirv", "metal"],
        Err(e) => panic!("{}: {e}", module.display()),
    }
}

/// Keep shipped pipeline identity independent of when the code is hashed.
fn input_key(code: &[u8], entry: &str, metal: bool, threads: (u32, u32, u32), safe_math: bool) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"shipped-entry-v2");
    hash.update(&[u8::from(metal)]);
    if metal {
        hash.update(&[u8::from(safe_math)]);
    }
    for part in [code, entry.as_bytes()] {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    let threads = if metal { threads } else { (0, 0, 0) };
    for size in [threads.0, threads.1, threads.2] {
        hash.update(&size.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// Runs one compiler process with its diagnostics in `log`. Spawning briefly
/// holds a few descriptors (log file, /dev/null, exec pipe); one spawn at a time
/// keeps the build's open files independent of core count, and the parent holds
/// none while the compiler runs.
pub(super) fn run(mut command: Command, log: &Path) -> Result<(), String> {
    static SPAWNING: Mutex<()> = Mutex::new(());
    let mut child = {
        let _guard = SPAWNING.lock().unwrap_or_else(|e| e.into_inner());
        let file = fs::File::create(log)
            .map_err(|e| format!("cannot create {}: {e}", log.display()))?;
        let child = command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(file)
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", command.get_program().to_string_lossy()));
        // The command owns the parent's copy of the log file; close it now.
        drop(command);
        child?
    };
    let status = child.wait().map_err(|e| format!("waiting for slangc: {e}"))?;
    if status.success() {
        static CACHE_WARNING: Once = Once::new();
        if !CACHE_WARNING.is_completed()
            && fs::metadata(log).is_ok_and(|metadata| metadata.len() > 0)
            && let Ok(diagnostics) = fs::read_to_string(log)
            && let Some(warning) = diagnostics.lines().find(|line| line.starts_with("Slang shared cache: "))
        {
            CACHE_WARNING.call_once(|| println!("cargo:warning={warning}"));
        }
        let _ = fs::remove_file(log);
        Ok(())
    } else {
        let diagnostics = fs::read_to_string(log).unwrap_or_default();
        let _ = fs::remove_file(log);
        Err(format!("{status}\n{diagnostics}"))
    }
}

/// Returns the compiler version and content identity of embedded runtime modules.
/// Targets this build compiles (`VORK_SHADER_TARGETS`, comma-separated:
/// spirv, metal). Default both, so layout tests check Metal indices on every
/// host; a Linux check that runs no Metal tests can set `spirv`.
fn host_targets() -> Vec<String> {
    println!("cargo:rerun-if-env-changed=VORK_SHADER_TARGETS");
    match std::env::var("VORK_SHADER_TARGETS") {
        Ok(list) if !list.trim().is_empty() => {
            let targets: Vec<String> = list.split(',').map(|t| t.trim().to_owned()).filter(|t| !t.is_empty()).collect();
            for t in &targets { assert!(t == "spirv" || t == "metal", "VORK_SHADER_TARGETS: unknown target {t}"); }
            assert!(std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() != Ok("apple") || targets.iter().any(|t| t == "metal"),
                "VORK_SHADER_TARGETS must include metal on Apple targets");
            targets
        }
        _ => vec!["spirv".into(), "metal".into()],
    }
}

pub fn compile(out: &Path, closure_dir: &Path, packages: &crate::build_lock::RendererPackages) -> (String, blake3::Hash) {
    let slangc = crate::shader_cache::compiler();
    let compiler = vork_slang::Compiler::new(&slangc);
    let mut compiler_key = crate::shader_cache::toolchain(&slangc);
    let pin: serde_json::Value = serde_json::from_slice(&fs::read("../../dist/slang.json").unwrap()).unwrap();
    assert_eq!(pin["version"].as_str(), Some(vork_slang::VERSION));
    compiler_key.update(vork_slang::VERSION.as_bytes());
    let toolchain_id = compiler_key.finalize().to_string();
    let admission = out.join("slang-version.key");
    if fs::read_to_string(&admission).ok().as_ref() != Some(&toolchain_id) {
        compiler.version().expect("renderer needs the pinned Slang toolchain");
        fs::write(admission, &toolchain_id).unwrap();
    }
    let export_frame = "native/curves/export_frame.slang";
    println!("cargo:rerun-if-changed={export_frame}");
    let export_cpp = out.join("export_curve_frame.cpp");
    let status = std::process::Command::new(&slangc)
        .args([export_frame, "-I", "shaders", "-target", "cpp", "-o"])
        .arg(&export_cpp)
        .status()
        .expect("start Slang for the export curve frame");
    assert!(status.success(), "compile the export curve frame to C++");
    cc::Build::new().cpp(true).std("c++17").file(export_cpp).compile("vork_export_curve_frame");
    let dir = out.join("slang");
    fs::create_dir_all(&dir).unwrap();
    // Runtime-importable generated modules live in `slang-modules` and flow
    // straight into `native::SOURCES`. Build-only imports and per-entry
    // wrappers stay in separate directories so they never leak into runtime.
    let mut runtime_modules = RuntimeModules::new(out.join("slang-modules"));
    let build_imports = out.join("slang-build-imports");
    fs::create_dir_all(&build_imports).unwrap();
    let build_entries = out.join("slang-entries");
    fs::create_dir_all(&build_entries).unwrap();
    fs::write(out.join("path_queue_tail.rs"), crate::path_queue_tail::rust()).unwrap();
    runtime_modules.write("path_queue_tail", crate::path_queue_tail::slang());
    runtime_modules.write("camera_crossing_layout", crate::path_queue_tail::camera_crossing_slang());
    fs::write(out.join("path_uniform.rs"), crate::path_queue_tail::uniform_rust()).unwrap();
    runtime_modules.write("path_uniform", crate::path_queue_tail::uniform_slang());
    runtime_modules.write("path_uniform_flags", crate::path_queue_tail::uniform_flags_slang());
    runtime_modules.write("vork_object", crate::object_abi::slang());
    runtime_modules.write("material_bindings", crate::binding_abi::material_source());
    runtime_modules.write("vork_constants", renderer_registry::generate(true));
    runtime_modules.copy("program_trace", "../vork-slang/src/trace_types.slang");
    runtime_modules.copy("vork_sampling", "../vork-slang/src/vork_sampling.slang");
    runtime_modules.copy("vork_procedurals", "../vork-slang/src/vork_procedurals.slang");
    // The same core and Rust-registry constants used by std programs and the oracle.
    runtime_modules.copy("std_opacity", "shaders/std_opacity.slang");
    runtime_modules.copy("openpbr_core", "../../libraries/std/openpbr_core.slang");
    runtime_modules.write("vork_openpbr_constants", renderer_registry::generate(true));
    fs::write(
        out.join("constants.wgsl"),
        renderer_registry::generate(false),
    )
    .unwrap();
    // Use the same reflected input decoder and dispatch bridge as installed cameras.
    let camera_source="../../libraries/std/camera.slang";
    println!("cargo:rerun-if-changed={camera_source}");
    println!("cargo:rerun-if-changed=src/camera_dispatch_native.rs");
    let abi=vork_slang::Abi {aov_count:0,context:vork_slang::Abi::spec_context(),closure:vork_slang::openpbr_fields()};
    let mut camera_key = compiler_key.clone();
    for tree in ["../vork-slang/src", "../../libraries"] {
        println!("cargo:rerun-if-changed={tree}");
        crate::hash_tree(Path::new(tree), &mut camera_key);
    }
    for source in ["build_slang.rs", "src/camera_dispatch_native.rs"] {
        camera_key.update(&fs::read(source).unwrap());
    }
    packages.hash_package_closure("vork-slang", &mut camera_key);
    camera_key.update(abi.cache_identity().unwrap().as_bytes());
    camera_key.update(&serde_json::to_vec(&abi.native_modules()).unwrap());
    let camera_key = camera_key.finalize().to_string();
    let record = out.join("camera-build-inputs.json");
    let cached = fs::read(&record).ok().and_then(|bytes|
        serde_json::from_slice::<(String, Vec<(String, String)>, String)>(&bytes).ok());
    let (modules, image_environment) = match cached {
        Some((key, modules, image_environment)) if key == camera_key => (modules, image_environment),
        _ => {
            let camera = compiler.compile_camera(&abi, &fs::read_to_string(camera_source).unwrap(),
                Path::new("std/camera.slang"), "shippedcamera").expect("compile shipped standard camera");
            let modules = camera_dispatch_native::generate(&abi, [(1, &camera)]).modules;
            let origin = "std/environment_image.slang";
            let source = fs::read_to_string(Path::new("../../libraries").join(origin)).unwrap();
            let environment = compiler.compile_environment(&abi, &source, Path::new(origin), "shippedenvironment")
                .expect("compile shipped image environment");
            let image_environment = environment.camera_slang(false).unwrap();
            fs::write(record, serde_json::to_vec(&(&camera_key, &modules, &image_environment)).unwrap()).unwrap();
            (modules, image_environment)
        }
    };
    // The shipped raster compositor owns this image program. At runtime Path
    // links the scene's environment alongside the standard camera modules.
    let mut build_import_files = Vec::new();
    let env_path = build_imports.join("camera_environment.slang");
    fs::write(&env_path, image_environment).unwrap();
    build_import_files.push(env_path);
    fs::write(out.join("camera-dispatch-modules.json"), serde_json::to_vec(&modules).unwrap()).unwrap();
    for (name, source) in modules {
        let path = build_imports.join(format!("{name}.slang"));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, source).unwrap();
        build_import_files.push(path);
    }
    let keep_build_imports: std::collections::BTreeSet<&Path> =
        build_import_files.iter().map(PathBuf::as_path).collect();
    prune_dir(&build_imports, &keep_build_imports);
    // Entries, then the precompiled generic colour stages (one per stage and technique).
    let entries = entries();
    let mut units: Vec<_> = entries
        .iter()
        .map(|(module, entry, stage)| {
            ShaderUnit::new(
                format!("{module}_{entry}"),
                Path::new("shaders").join(format!("{module}.slang")),
                entry.as_str(),
                stage.as_str(),
            )
        })
        .collect();
    let mut resolve_module = None;
    for ShaderUnit { name, path, entry, .. } in &mut units {
        if path.file_stem().is_some_and(|s| s == "resolve") {
            let text = fs::read_to_string(&*path).unwrap();
            *path = build_entries.join(format!("{name}.slang"));
            let (source, defines) = resolve_native::source(&text, entry);
            fs::write(&*path, source).unwrap();
            fs::write(path.with_extension("defines"), defines).unwrap();
            resolve_module.get_or_insert_with(|| path.clone());
        }
    }
    runtime_modules.write("camera_config", camera_native::config_source());
    runtime_modules.write("decoupled", camera_native::evaluation_source(&fs::read_to_string("shaders/decoupled.slang").unwrap()));
    runtime_modules.write(
        "camera_program_eval",
        format!(
            "{}\n{}\n{}",
            camera_native::tables_declarations(false),
            camera_native::closure_defaults_source(true),
            fs::read_to_string("shaders/camera_program_eval.slang").unwrap(),
        ),
    );
    runtime_modules.write(
        "hit_program_eval",
        format!(
            "{}\n{}",
            camera_native::closure_defaults_source(true),
            fs::read_to_string("shaders/hit_program_eval.slang").unwrap(),
        ),
    );
    runtime_modules.prune_stale();
    let mut camera_names = Vec::new();
    for recipe in camera_native::RECIPES {
        let ray_modes: &[bool] = match recipe.rays {
            camera_native::CameraRays::Both | camera_native::CameraRays::SharedNoRays => &[false, true],
            camera_native::CameraRays::RaysOnly => &[true],
        };
        for &ray in ray_modes {
            camera_names.push((ray, recipe));
            // Binning never traces rays. Keep both layout recipes below, but compile one module.
            if ray && recipe.rays == camera_native::CameraRays::SharedNoRays { continue; }
            let name = format!("camera_{}_{}", u8::from(ray), recipe.stage);
            let path = build_entries.join(format!("{name}.slang"));
            fs::write(&path, recipe.entry_source()).unwrap();
            let defines = recipe.defines(ray);
            fs::write(path.with_extension("defines"), defines.join(" ")).unwrap();
            fs::write(path.with_extension("spirv.defines"), "VORK_CAMERA_SLANG_OUTLINE VORK_SURFACE_SLANG_OUTLINE").unwrap();
            fs::write(path.with_extension("spirv.flags"), camera_native::COMPILER_FLAGS.join(" ")).unwrap();
            units.push(ShaderUnit::new(name, path, recipe.entry, "compute"));
        }
    }
    let mut surfaces=Vec::new();
    for family in surface_native::SurfaceKernel::ALL {
        for rays in [false,true] {
            if rays && !family.camera() {continue;}
            for probes in [false,true] { for coverage in [false,true] { for boundaries in [0,1] {
                if boundaries>0 && (!rays || !probes || !coverage || !matches!(family,surface_native::SurfaceKernel::Evaluate|surface_native::SurfaceKernel::Occupancy)) {continue;}
                if family==surface_native::SurfaceKernel::Occupancy && boundaries==0 {continue;}
                if coverage && family.camera() && !rays {continue;}
                if !probes && matches!(family,surface_native::SurfaceKernel::Probes|surface_native::SurfaceKernel::Directional) {continue;}
                if family==surface_native::SurfaceKernel::Indirect && (!probes || !rays) {continue;}
                let name=format!("surface_{}_{}_{}_{}_{}",family.name(),u8::from(rays),u8::from(probes),u8::from(coverage),boundaries);
                let path=build_entries.join(format!("{name}.slang"));
                fs::write(&path,forward_variant::late_variant_module(&family.source(),family.camera() && rays)).unwrap();
                let mut defines=vec!["VORK_NO_IMPLICIT".to_owned(),"VORK_AOV_COUNT=0".to_owned(),"VORK_SURFACE_SLANG_OUTLINE".to_owned()];
                if matches!(family, surface_native::SurfaceKernel::Gi | surface_native::SurfaceKernel::Reflections) {
                    defines.push("VORK_NO_STUDIO_LIGHTING".into());
                }
                // All shipped surfaces require installation's no-containment proof.
                // Candidate record layout is independent: opaque connections keep
                // the compact reader without retaining the solid discovery walk.
                defines.push("VORK_NO_SHADOW_CONTAINMENT".into());
                if coverage {defines.push("VORK_PROGRAM_COVERAGE".into());}
                else {defines.push("VORK_NO_CONNECTION_TRANSMISSION".into());}
                if boundaries>0 {defines.push("VORK_RAY_REFRACTION".into());}
                if rays {defines.push("VORK_RAY_BINDINGS".into());}
                if probes {defines.extend(["VORK_PROBES".into(),format!("VORK_PROBE_BINDING={}",if family.camera() {9} else {0})]);}
                if family.camera() {
                    defines.extend(["VORK_CAMERA_SPLIT".into(),format!("VORK_REFRACTION_BOUNDARIES={boundaries}"),"VORK_FIBRE_BINDING=4".into()]);
                    fs::write(path.with_extension("spirv.flags"),camera_native::COMPILER_FLAGS.join(" ")).unwrap();
                }
                fs::write(path.with_extension("defines"),defines.join(" ")).unwrap();
                fs::write(path.with_extension("targets"),"spirv").unwrap();
                let interface = SurfaceInterface { family, rays, probes, coverage, boundaries, packed_attributes: false };
                units.push(ShaderUnit::new(name.clone(), path.clone(), "surface_main", "compute"));
                surfaces.push((interface, name.clone()));
                if family == surface_native::SurfaceKernel::Evaluate && !coverage {
                    let name = format!("{name}_attributes");
                    let packed = build_entries.join(format!("{name}.slang"));
                    fs::copy(&path, &packed).unwrap();
                    let mut packed_defines = defines.clone();
                    packed_defines.extend(["VORK_HIT_ATTRIBUTE_TABLE".into(), "VORK_CAMERA_ATTRIBUTE_TABLE".into()]);
                    fs::write(packed.with_extension("defines"), packed_defines.join(" ")).unwrap();
                    fs::write(packed.with_extension("spirv.flags"), camera_native::COMPILER_FLAGS.join(" ")).unwrap();
                    fs::write(packed.with_extension("targets"), "spirv").unwrap();
                    units.push(ShaderUnit::new(name.clone(), packed, "surface_main", "compute"));
                    surfaces.push((SurfaceInterface { packed_attributes: true, ..interface }, name));
                }
                if !probes && !coverage && matches!(family, surface_native::SurfaceKernel::Gi | surface_native::SurfaceKernel::Reflections) {
                    // Built-in secondary shading can read named inputs from the
                    // packed hit records without compiling the scene's varying width.
                    let name = format!("surface_{}_packed_attributes", family.name());
                    let packed = build_entries.join(format!("{name}.slang"));
                    fs::copy(&path, &packed).unwrap();
                    defines.extend(["VORK_HIT_ATTRIBUTE_TABLE".into(), "VORK_PACKED_SECONDARY_HITS".into(), "VORK_NO_FILM".into()]);
                    fs::write(packed.with_extension("defines"), defines.join(" ")).unwrap();
                    fs::write(packed.with_extension("targets"), "spirv").unwrap();
                    units.push(ShaderUnit::new(name.clone(), packed, "surface_main", "compute"));
                    surfaces.push((SurfaceInterface { packed_attributes: true, ..interface }, name));
                }
            }}}
        }
    }
    let generics = Stage::ALL.map(ForwardKey::generic);
    // Built-in geometry stages vary only with the named-attribute count. Ship
    // every supported count, including table-material attribute reads.
    let mut streams = Vec::new();
    for attributes in 1..=8u32 {
        for (module, entry, stage) in [
            ("depth", "main_vs", "vertex"),
            ("depth", "shadow_vs", "vertex"),
            ("decoupled_visibility", "masked_vs", "vertex"),
            ("decoupled_visibility", "transparent_fragments_fs", "fragment"),
            ("decoupled_visibility", "transparent_triangles_fs", "fragment"),
        ] {
            let name = format!("stream_{attributes}_{module}_{entry}");
            let path = build_entries.join(format!("{name}.slang"));
            fs::write(&path, fs::read_to_string(format!("shaders/{module}.slang")).unwrap()).unwrap();
            fs::write(path.with_extension("defines"), format!("VORK_ATTRIBUTES={attributes}")).unwrap();
            streams.push((attributes, module, entry, name.clone()));
            units.push(ShaderUnit::new(name, path, entry, stage));
        }
    }
    let mut controls = Vec::new();
    for attributes in 0..=8u32 {
        for denoise in [false, true] {
            for key in &generics {
                let name = if attributes==0 && !denoise {key.name()} else {format!("{}_a{attributes}_d{}", key.name(), u8::from(denoise))};
                controls.push((attributes, denoise, key.stage as usize, name.clone()));
                let path = build_entries.join(format!("{name}.slang"));
                fs::write(&path, key.module_with(None)).unwrap();
                let mut defines = format!("VORK_ATTRIBUTES={attributes}");
                if denoise {defines.push_str(" VORK_DENOISE");}
                fs::write(path.with_extension("defines"), defines).unwrap();
                let (entry, stage) = key.entry();
                units.push(ShaderUnit::new(name, path, entry, stage));
            }
        }
    }
    // Bundled libraries, for std.color's single blackbody (light_temperature.slang).
    println!("cargo:rerun-if-changed=../../libraries/std/color.slang");
    let static_include = [
        Path::new("shaders"),
        Path::new("shaders/generated"),
        Path::new("shaders/include"),
        closure_dir,
        Path::new("../../libraries"),
    ];
    let include = [
        runtime_modules.dir.as_path(),
        build_imports.as_path(),
        static_include[0],
        static_include[1],
        static_include[2],
        static_include[3],
        static_include[4],
    ];
    // Compile shared modules even before their last WGSL consumer is ported.
    // This also validates every new per-file module without a central list.
    let mut modules: Vec<_> = fs::read_dir("shaders")
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "slang"))
        .collect();
    modules.sort();
    for file in ["build_slang.rs", "build_shader_cache.rs", "../vork-slang/src/metal_source.rs",
        "../vork-slang/src/spirv.rs"] {
        compiler_key.update(&fs::read(file).unwrap());
    }
    packages.hash_package_closure("vork-slang", &mut compiler_key);
    let cache = crate::shader_cache::Cache::new(compiler_key, &include, out, &slangc);
    let parallelism = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    let validate = |module: &Path| {
        let mut command = Command::new(&slangc);
        match module.file_stem().and_then(|stem| stem.to_str()) {
            Some("decoupled") => {
                command.arg(runtime_modules.dir.join("decoupled.slang")).arg("-DVORK_CAMERA_SPLIT");
                module_options(&mut command, module, None, None);
            }
            Some("camera_program_eval") => {
                command.arg(runtime_modules.dir.join("camera_program_eval.slang"))
                    .args(["-DVORK_CAMERA_SPLIT", "-DVORK_NO_IMPLICIT", "-DVORK_NO_CURVES", "-DVORK_NO_POINTS"]);
                module_options(&mut command, module, None, None);
            }
            Some("hit_program_eval") => {
                command.arg(runtime_modules.dir.join("hit_program_eval.slang"))
                    .args(["-DVORK_NO_IMPLICIT", "-DVORK_NO_CURVES", "-DVORK_NO_POINTS"]);
                module_options(&mut command, module, None, None);
            }
            Some("resolve") => {
                // The generated resolve module carries its diagnostic binding.
                let source = resolve_module.as_deref().expect("generate a resolve entry");
                command.arg(source);
                module_options(&mut command, source, None, None);
            }
            _ => {
                command.arg(module);
                module_options(&mut command, module, None, None);
            }
        }
        for path in include {
            command.arg("-I").arg(path);
        }
        let out = dir.join(module.file_name().unwrap()).with_extension("slang-module");
        command
            .arg("-DVORK_NO_PROCEDURAL_HITS")
            .args(["-warnings-as-errors", "all"])
            .arg("-o")
            .arg(&out);
        if let Err(e) = cache.compile(command, &out, &out.with_extension("slang-module.log"), None, || Ok(())) {
            panic!("slangc {}: {e}", module.display());
        }
    };
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..parallelism.min(modules.len()) {
            scope.spawn(|| {
                while let Some(module) = modules.get(next.fetch_add(1, Ordering::Relaxed)) {
                    validate(module);
                }
            });
        }
    });
    let host = host_targets();
    let mut jobs: Vec<_> = units
        .iter()
        .flat_map(|u| [SPIRV_TARGET, METAL_TARGET].into_iter().filter(|t| host.iter().any(|h| h == t.1)).filter(move |t| targets(&u.path).contains(&t.1)).map(move |t| (u, t)))
        .collect();
    // Schedule the heaviest shader families first (LPT) so multi-second units
    // overlap with smaller entries instead of forming a serial straggler tail.
    jobs.sort_by_key(|(u, (_, target, _))| {
        let rank: u8 = if u.name.starts_with("surface_evaluate") {
            0
        } else if u.name.starts_with("gi_ray")
            || u.name.starts_with("reflections_hits")
            || u.name.starts_with("probe_update")
            || (u.name.starts_with("camera_") && u.name.contains("evaluate"))
        {
            1
        } else if u.name.starts_with("surface_") || u.name.starts_with("camera_") {
            2
        } else if u.name.contains("_controls_") || u.name.starts_with("resolve_") {
            3
        } else {
            4
        };
        (rank, u8::from(*target == "metal"))
    });
    // Each compiler process holds its own linked IR. Respect Cargo's build
    // parallelism instead of launching every entry/target at once on small hosts.
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let metal_safe_math = Mutex::new(std::collections::HashSet::<String>::new());
    let cache = &cache;
    let errors: Vec<String> = std::thread::scope(|scope| {
        let runs: Vec<_> = (0..parallelism.min(jobs.len()))
            .map(|_| {
                let (slangc, dir, include, jobs, next, failed, metal_safe_math) =
                    (&slangc, &dir, &include, &jobs, &next, &failed, &metal_safe_math);
                scope.spawn(move || -> Result<(), String> {
                    while !failed.load(Ordering::Relaxed) {
                        let Some(&(ShaderUnit { name, path, entry, stage }, (ext, target, flags))) =
                            jobs.get(next.fetch_add(1, Ordering::Relaxed))
                        else {
                            break;
                        };
                        let stem = dir.join(format!("{name}.{ext}"));
                        let mut command = Command::new(slangc);
                        command.arg(path);
                        module_options(&mut command, path, Some(entry), Some(target));
                        if target == "metal" {
                            if *stage == "vertex" {command.args(["-DVORK_MATERIAL_WORDS_REGISTER=t3","-DVORK_FRAME_LIGHTS_REGISTER=t30","-DVORK_FRAME_CLUSTERS_REGISTER=b29","-DVORK_POINT_WORDS_REGISTER=t2"]);}
                            command.args(forward_variant::hit_kernel_registers(
                                path.file_stem().unwrap().to_str().unwrap(),
                                path.file_stem().unwrap() == "probe_update"));
                        }
                        for dir in include {
                            command.arg("-I").arg(dir);
                        }
                        command
                            .args(["-target", target, "-entry", entry, "-stage", stage])
                            .args(SLANG_FLAGS)
                            .arg("-zero-initialize")
                            .arg(NATIVE_OPTIMIZATION)
                            .arg("-DVORK_NO_PROCEDURAL_HITS")
                            .args(["-warnings-as-errors", "all"])
                            .args(flags)
                            .arg("-o")
                            .arg(&stem)
                            .arg("-reflection-json")
                            .arg(stem.with_extension(format!("{ext}.json")));
                        let args:Vec<_>=command.get_args().map(|arg|arg.to_owned()).collect();
                        if target == "metal" && vork_slang::metal_source::requests_safe_math(&args) {
                            metal_safe_math.lock().unwrap().insert(name.clone());
                        }
                        let reflection = stem.with_extension(format!("{ext}.json"));
                        let result = cache.compile(command, &stem, &stem.with_extension(format!("{ext}.log")), Some(&reflection), || {
                            // Outlining and shared helper boundaries constrain Slang, not the driver:
                            // keeping SPIR-V OpFunction DontInline in shipped shaders breaks Blackwell
                            // Vulkan compute pipelines (issue #5865). Normalize before embedding/hashing
                            // so shipped identities use actual code.
                            if target == "spirv" {
                                let mut code = fs::read(&stem).map_err(|e| e.to_string())?;
                                vork_slang::spirv::allow_driver_inlining(&mut code).map_err(|e| e.to_string())?;
                                fs::write(&stem, code).map_err(|e| e.to_string())?;
                            }
                            // Shipped MSL is finished exactly as runtime shaders are
                            // (initialised locals, the precise contract's directives).
                            if target=="metal" {
                                let source=vork_slang::metal_source::finalize(&args,fs::read(&stem).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
                                fs::write(&stem,source).map_err(|e|e.to_string())?;
                            }
                            Ok(())
                        });
                        if let Err(e) = result {
                            failed.store(true, Ordering::Relaxed);
                            return Err(format!("slangc {name} ({target}): {e}"));
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        runs.into_iter()
            .filter_map(|run| run.join().unwrap().err())
            .collect()
    });
    assert!(errors.is_empty(), "{}", errors.join("\n"));
    let metal_safe_math = metal_safe_math.into_inner().unwrap();
    cache.prune_shared();
    // Preserve active outputs while compiling: warm cached Rust builds can still
    // reference them. Prune only entries absent from this branch's complete set.
    let expected: std::collections::BTreeSet<_> = units.iter().flat_map(|u| {
        ["spv", "metal", "spv.json", "metal.json"].map(|ext| format!("{}.{ext}", u.name))
    }).collect();
    for file in fs::read_dir(&dir).unwrap() {
        let file = file.unwrap().path();
        if file.extension().is_some_and(|ext| ext == "spv" || ext == "metal" || ext == "json")
            && !expected.contains(file.file_name().unwrap().to_str().unwrap()) {
            fs::remove_file(file).unwrap();
        }
    }
    let mut rust = String::from(
        "#[cfg(any(target_vendor = \"apple\", test))]\n\
         mod slang_shaders_metal {\n\
             include!(concat!(env!(\"OUT_DIR\"), \"/slang_shaders_metal.rs\"));\n\
         }\n",
    );
    let host_metal = host.iter().any(|h| h == "metal");
    let mut metal_rust = format!("#[cfg(test)]\npub(crate) const EMBEDDED_METAL: bool = {host_metal};\n");
    // Each distinct compiled SPIR-V module is one static, so the executable holds
    // its bytes once however many entries and tables name it. Each `Compiled` entry
    // is itself a `static` so `include_str!` for MSL and reflection JSON is emitted
    // once in `native.rs` with native UTF-8 checking instead of CTFE `from_utf8`.
    let mut embedded = std::collections::BTreeMap::<[u8; 32], String>::new();
    let mut embed_spirv = |rust: &mut String, file: String| -> String {
        let code = fs::read(&file).unwrap();
        let next = embedded.len();
        embedded.entry(*blake3::hash(&code).as_bytes()).or_insert_with(|| {
            let name = format!("EMBEDDED_{next}");
            writeln!(
                rust,
                "#[cfg(any(not(target_vendor = \"apple\"), test))] static {name}: [u8; {}] = *include_bytes!({file:?});",
                code.len(),
            ).unwrap();
            name
        }).clone()
    };
    for ShaderUnit { name, path: module, entry, stage, .. } in &units {
        let metal = targets(module).contains(&"metal") && host_metal;
        if !metal {
            let _ = fs::remove_file(dir.join(format!("{name}.metal.key")));
            fs::write(dir.join(format!("{name}.metal")), "").unwrap();
            fs::write(dir.join(format!("{name}.metal.json")), "").unwrap();
        }
        let path = |ext: &str| dir.join(format!("{name}.{ext}")).display().to_string();
        // Metal takes the threadgroup size of a passthrough compute module from the
        // descriptor; wgpu names it num_workgroups. Zero makes every dispatch a no-op.
        let threads = if *stage == "compute" {
            let reflection: serde_json::Value = serde_json::from_str(
                &fs::read_to_string(path(if metal { "metal.json" } else { "spv.json" })).unwrap()
            ).unwrap();
            let size = reflection["entryPoints"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["name"] == *entry)
                .and_then(|e| e["threadGroupSize"].as_array())
                .unwrap_or_else(|| panic!("{name}: no threadGroupSize in reflection"));
            let size: Vec<u32> = size.iter().map(|v| v.as_u64().unwrap().try_into().unwrap()).collect();
            (size[0], size[1], size[2])
        } else {
            (0, 0, 0)
        };
        let safe_math = metal && metal_safe_math.contains(name);
        let spirv_key = input_key(&fs::read(path("spv")).unwrap(), entry, false, threads, false);
        let metal_bytes = fs::read(path("metal")).unwrap();
        let metal_key = input_key(&metal_bytes, entry, true, threads, safe_math);
        let empty_metal_key = input_key(&[], entry, true, threads, false);
        let spirv = embed_spirv(&mut rust, path("spv"));
        let msl_expr = if metal_bytes.is_empty() {
            "\"\"".to_owned()
        } else {
            format!("include_str!({:?})", path("metal"))
        };
        writeln!(
            metal_rust,
            "pub(crate) const {upper}_MSL: &str = {msl_expr};\n\
             pub(crate) const {upper}_KEY: [u8; 32] = {metal_key:?};\n\
             pub(crate) const {upper}_SAFE_MATH: bool = {safe_math};",
            upper = name.to_uppercase(),
        )
        .unwrap();
        writeln!(
            rust,
            "pub(crate) static {upper}: Compiled = Compiled {{ name: \"{name}\", entry: \"{entry}\", \
             spirv: {{ #[cfg(any(not(target_vendor = \"apple\"), test))] const SPIRV: &[u8] = &{spirv}; \
             #[cfg(not(any(not(target_vendor = \"apple\"), test)))] const SPIRV: &[u8] = &[]; SPIRV }}, \
             msl: {{ #[cfg(any(target_vendor = \"apple\", test))] const MSL: &str = slang_shaders_metal::{upper}_MSL; \
             #[cfg(not(any(target_vendor = \"apple\", test)))] const MSL: &str = \"\"; MSL }}, \
             metal_math_mode: {{ #[cfg(any(target_vendor = \"apple\", test))] const MODE: wgpu::ShaderMathMode = wgpu::ShaderMathMode::from_safe(slang_shaders_metal::{upper}_SAFE_MATH); \
             #[cfg(not(any(target_vendor = \"apple\", test)))] const MODE: wgpu::ShaderMathMode = wgpu::ShaderMathMode::Fast; MODE }}, \
             input_keys: [{spirv_key:?}, {{ \
             #[cfg(any(target_vendor = \"apple\", test))] const KEY: [u8; 32] = slang_shaders_metal::{upper}_KEY; \
             #[cfg(not(any(target_vendor = \"apple\", test)))] const KEY: [u8; 32] = {empty_metal_key:?}; KEY }}], \
             threads: {threads:?}, \
             #[cfg(test)] stage: \"{stage}\", #[cfg(test)] spirv_reflection: include_str!({:?}), \
             #[cfg(test)] msl_reflection: include_str!({:?}) }};",
            path("spv.json"),
            path("metal.json"),
            upper = name.to_uppercase(),
        )
        .unwrap();
    }
    let all: Vec<_> = units
        .iter()
        .map(|u| format!("&{}", u.name.to_uppercase()))
        .collect();
    writeln!(
        rust,
        "#[cfg(test)]\npub(crate) const ALL: &[&Compiled] = &[{}];",
        all.join(", ")
    )
    .unwrap();
    let cameras: Vec<_> = camera_names.iter().map(|(r, recipe)| {
        let compiled_ray = *r && recipe.rays != camera_native::CameraRays::SharedNoRays;
        format!(
            "({}, \"{}\", &CAMERA_{}_{})",
            u8::from(*r),
            recipe.stage,
            u8::from(compiled_ray),
            recipe.stage.to_uppercase()
        )
    }).collect();
    writeln!(rust,"pub(crate) const CAMERAS: &[(u8,&str,&Compiled)]=&[{}];",cameras.join(",")).unwrap();
    writeln!(rust, "use crate::surface_native::{{SurfaceInterface, SurfaceKernel}};").unwrap();
    writeln!(rust, "pub(crate) const SURFACES: &[(SurfaceInterface, &Compiled)] = &[").unwrap();
    for (interface, name) in surfaces {
        let SurfaceInterface { family, rays, probes, coverage, boundaries, packed_attributes } = interface;
        writeln!(
            rust,
            "    (SurfaceInterface {{ family: SurfaceKernel::{family:?}, rays: {rays}, probes: {probes}, \
             coverage: {coverage}, boundaries: {boundaries}, packed_attributes: {packed_attributes} }}, &{}),",
            name.to_uppercase(),
        ).unwrap();
    }
    writeln!(rust, "];").unwrap();
    let stream_consts: Vec<_> = streams.iter().map(|(a,m,e,n)|format!("({a}, \"{m}\", \"{e}\", &{})",n.to_uppercase())).collect();
    writeln!(rust,"pub(crate) const STREAMS: &[(u32,&str,&str,&Compiled)] = &[{}];",stream_consts.join(",")).unwrap();
    let control_consts: Vec<_> = controls.iter().map(|(a,d,s,n)|format!("({a},{d},{s},&{})",n.to_uppercase())).collect();
    writeln!(rust,"pub(crate) const CONTROL_GENERICS: &[(u32,bool,usize,&Compiled)] = &[{}];",control_consts.join(",")).unwrap();
    // Every module a runtime variant compile imports, written to its workspace.
    let mut sources = Vec::new();
    let mut source_names = std::collections::BTreeSet::new();
    let mut source_identity = blake3::Hasher::new();
    let mut record_source = |stem: &str, file: &Path| {
        let bytes = fs::read(file).unwrap();
        source_identity.update(&(stem.len() as u64).to_le_bytes());
        source_identity.update(stem.as_bytes());
        source_identity.update(&(bytes.len() as u64).to_le_bytes());
        source_identity.update(&bytes);
        if source_names.insert(stem.to_owned()) {
            sources.push(format!(
                "({stem:?}, include_str!({:?}))",
                fs::canonicalize(file).unwrap()
            ));
        }
    };
    for (stem, file) in &runtime_modules.exported {
        record_source(stem, file);
    }
    for dir in static_include {
        let mut files: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        files.sort();
        for file in files
            .into_iter()
            .filter(|f| f.extension().is_some_and(|e| e == "slang"))
        {
            let stem = file.file_stem().unwrap().to_string_lossy().into_owned();
            record_source(&stem, &file);
        }
    }
    // Fixed geometry and material-record readers import these standard modules
    // even when the scene contributes no material include directory.
    for name in ["std/normal_filter","std/gaussian_math"] {
        let file = Path::new("../../libraries").join(format!("{name}.slang"));
        println!("cargo:rerun-if-changed={}", file.display());
        record_source(name, &file);
    }
    writeln!(
        rust,
        "pub(crate) const SOURCES: &[(&str, &str)] = &[{}];",
        sources.join(", ")
    )
    .unwrap();
    let runtime_names: Vec<_> = runtime_modules.exported.keys().map(|name| format!("{name:?}")).collect();
    writeln!(
        rust,
        "#[cfg(test)]\npub(crate) const GENERATED_RUNTIME_MODULES: &[&str] = &[{}];",
        runtime_names.join(", ")
    )
    .unwrap();
    fs::write(out.join("slang_shaders_metal.rs"), metal_rust).unwrap();
    fs::write(out.join("slang_shaders.rs"), rust).unwrap();
    (toolchain_id, source_identity.finalize())
}
