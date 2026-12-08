#[path = "../vork-slang/build_tool_path.rs"]
mod build_tool_path;
mod slang_prelude;
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    build_tool_path::configure();
    // Compile the same Slang entry points used by the renderer into the host
    // bake. The generated code and its prelude are build-time inputs only.
    let shaders = PathBuf::from("../vork-render/shaders");
    let shader = shaders.join("terrain_erosion.slang");
    println!("cargo:rerun-if-changed={}", shader.display());
    for source in ["src/terrain/host.cpp", "../../dist/slang.json"] {
        println!("cargo:rerun-if-changed={source}");
    }
    for name in ["VORK_SLANGC", "VORK_BUILD_REAL_SLANGC"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let name = format!("slangc{}", env::consts::EXE_SUFFIX);
    let compiler = env::var_os("VORK_BUILD_REAL_SLANGC")
        .or_else(|| env::var_os("VORK_SLANGC"))
        .map(PathBuf::from)
        .or_else(|| {
            env::split_paths(&env::var_os("PATH").unwrap_or_default())
                .map(|dir| dir.join(&name))
                .find(|path| path.is_file())
        })
        .expect("install the pinned Slang toolchain and set VORK_SLANGC (docs/BUILD.md)");
    let include = compiler.parent().unwrap().join("../include");
    println!("cargo:rerun-if-changed={}", compiler.display());
    println!("cargo:rerun-if-changed={}", include.display());

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    // Emit the renderer's generated module locally so either crate can build first.
    let modules = out.join("slang-modules");
    fs::create_dir_all(&modules).unwrap();
    fs::write(
        modules.join("vork_constants.slang"),
        vork_slang::renderer_registry::generate(true),
    )
    .unwrap();

    let generated = out.join("terrain_stages.cpp");
    let mut command = Command::new(&compiler);
    command
        .arg(shader)
        .arg("-I")
        .arg(shaders)
        .arg("-I")
        .arg(modules)
        .args(["-DTERRAIN_HOST=1", "-target", "cpp"]);
    for entry in ["outflux", "exchange", "gather", "weather", "slump"] {
        command.args(["-entry", entry, "-stage", "compute"]);
    }
    assert!(
        command
            .arg("-o")
            .arg(&generated)
            .status()
            .expect("run slangc")
            .success(),
        "compile terrain Slang for host execution"
    );

    // Slang can emit the prelude path from its own build machine. Resolve
    // against the selected toolchain, just like the filesystem companion.
    let source = fs::read_to_string(&generated).unwrap();
    let source = slang_prelude::resolve(&source).expect("resolve generated Slang C++ prelude");
    fs::write(&generated, source).unwrap();

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(include)
        .include(out)
        .file("src/terrain/host.cpp")
        .warnings(false) // Generated Slang C++.
        .compile("vork_terrain_host");
}
