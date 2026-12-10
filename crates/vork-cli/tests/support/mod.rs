#[allow(dead_code)]
pub(super) fn binary() -> std::ffi::OsString {
    let binary = std::env::var_os("VORK_BIN").unwrap_or_else(|| env!("CARGO_BIN_EXE_vork").into());
    let path = std::path::Path::new(&binary);
    // Resolve explicit relative paths before callers set the child's working directory.
    if path.is_relative()
        && binary
            .as_encoded_bytes()
            .iter()
            .any(|&byte| std::path::is_separator(char::from(byte)))
    {
        return std::path::absolute(path)
            .expect("resolve VORK_BIN from the test working directory")
            .into_os_string();
    }
    binary
}

/// Lines in Slang's diagnostic format (`warning[E56005]: ...`). A plain `warning:` line is the
/// CLI's own notice, such as a packaged pipeline cache it could not prefer, and is not one.
#[allow(dead_code)]
pub(super) fn compiler_warnings(text: &str) -> Vec<&str> {
    text.lines().filter(|line| line.split_once("warning[E").is_some_and(|(_, rest)|
        rest.split_once("]:").is_some_and(|(code, _)| !code.is_empty() && code.bytes().all(|b| b.is_ascii_digit()))))
        .collect()
}

/// Run a CLI with an isolated executable directory for tests that replace installed data.
#[allow(dead_code)]
pub(super) fn installed_binary(
    source: &std::path::Path,
    destination: &std::path::Path,
) -> impl Fn() -> std::process::Command {
    use std::{fs, path::Path, process::Command};
    let link = |source: &Path| {
        let target = destination.join(source.file_name().unwrap());
        if fs::hard_link(source, &target).is_err() {
            fs::copy(source, &target).unwrap();
        }
        target
    };
    let bin = link(source);
    let runtime = source.parent().unwrap();
    let suffix = std::env::consts::EXE_SUFFIX;
    let helper = runtime.join(format!("vork-slang-filesystem{suffix}"));
    if helper.is_file() {
        link(&helper);
    }
    let slang = runtime.join("slang/bin").join(format!("slangc{suffix}"));
    move || {
        let mut command = Command::new(&bin);
        if std::env::var_os("VORK_SLANGC").is_none() && slang.is_file() {
            command.env("VORK_SLANGC", &slang);
        }
        command
    }
}

#[path = "../../../test_scene_fixtures.rs"]
mod test_scene_fixtures;

#[allow(dead_code)]
pub(super) fn with_test_settings(scene: &str, settings: &str) -> serde_json::Result<serde_json::Value> {
    test_scene_fixtures::with_test_settings(scene, settings)
}

#[allow(dead_code)]
pub(super) fn write_authored(path: &std::path::Path, scene: &serde_json::Value) -> anyhow::Result<Option<vork_scene::Profile>> {
    test_scene_fixtures::write_authored_with(path, scene, vork_scene::Profile::parse)
}

#[allow(dead_code)]
pub(super) fn replace_integrator(scene: &mut serde_json::Value, integrator: serde_json::Value) {
    test_scene_fixtures::replace_integrator(scene, integrator);
}
