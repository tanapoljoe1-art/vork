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
    for source in ["src/terrain/host.cpp", "src/sky_host.cpp", "../../libraries/std/sky.slang", "../../dist/slang.json"] {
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

    // Compile std/sky's atmospheric sun-transmission from the same Slang source.
    let sky_entry = out.join("sky_host_entry.slang");
    fs::write(
        &sky_entry,
        r#"[__AttributeUsage(_AttributeTargets.Var)]
struct InputRangeAttribute { float min; float max; bool min_closed; bool max_closed; };
#define SKY_HOST 1
#include "sky.slang"

[[vk::binding(0,0)]] ConstantBuffer<Inputs> host_inputs : register(b0);
[[vk::binding(1,0)]] RWStructuredBuffer<float> host_out : register(u1);

[numthreads(1,1,1)]
void sky_sun_host(uint3 id : SV_DispatchThreadID) {
    let i = host_inputs;
    let sun = sky_sun_direction(i);
    let irradiance = SKY_SOLAR * sky_sun_transmission(sky_origin(i), sun, i);
    host_out[0] = sun.x;
    host_out[1] = sun.y;
    host_out[2] = sun.z;
    host_out[3] = irradiance.x;
    host_out[4] = irradiance.y;
    host_out[5] = irradiance.z;
}
"#,
    )
    .unwrap();
    let sky_generated = out.join("sky_stages.cpp");
    let mut sky_command = Command::new(&compiler);
    sky_command
        .arg(&sky_entry)
        .args(["-I", "../../libraries/std"])
        .args(["-target", "cpp", "-entry", "sky_sun_host", "-stage", "compute"])
        .arg("-o")
        .arg(&sky_generated);
    assert!(
        sky_command
            .status()
            .expect("run slangc on sky.slang")
            .success(),
        "compile sky Slang for host execution"
    );
    let sky_source = fs::read_to_string(&sky_generated).unwrap();
    let sky_source = slang_prelude::resolve(&sky_source).expect("resolve generated sky C++ prelude");
    fs::write(&sky_generated, sky_source).unwrap();

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(include)
        .include(out)
        .file("src/terrain/host.cpp")
        .file("src/sky_host.cpp")
        .warnings(false) // Generated Slang C++.
        .compile("vork_terrain_host");
}
