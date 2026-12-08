//! Native tool lookup for build scripts that invoke Slang and C/C++ compilers.
pub fn configure() {
    println!("cargo:rerun-if-env-changed=VORK_BUILD_TOOL_PATH");
    if let Some(path) = std::env::var_os("VORK_BUILD_TOOL_PATH") {
        // SAFETY: both build scripts call this first in their single-threaded
        // main, before starting workers or initializing any native libraries.
        unsafe { std::env::set_var("PATH", path) };
    } else {
        println!("cargo:rerun-if-env-changed=PATH");
    }
}
