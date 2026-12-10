//! Shared JSON scene-fixture helpers used by `vork-scene` (`test-support`) and
//! `vork-cli` integration tests without enabling `test-support` in `vork-cli`.
use std::path::Path;

/// Merge a preset test-settings JSON document into a scene fixture.
#[allow(dead_code)]
pub fn with_test_settings(scene: &str, settings: &str) -> serde_json::Result<serde_json::Value> {
    let mut scene: serde_json::Value = serde_json::from_str(scene)?;
    let settings: serde_json::Value = serde_json::from_str(settings)?;
    scene["render"]["settings"] = settings;
    Ok(scene)
}

/// Write a scene document holding preset `render.settings` as the repo's
/// convention: `<stem>.json`, `<stem>.profile.json`, and
/// `<stem>.profile.test-settings.json`, returning the parsed profile when
/// settings were present.
#[allow(dead_code)]
pub fn write_authored_with<P>(
    path: &Path,
    scene: &serde_json::Value,
    parse_profile: impl FnOnce(&str, &[u8]) -> anyhow::Result<P>,
) -> anyhow::Result<Option<P>> {
    let mut scene = scene.clone();
    let settings = scene
        .get_mut("render")
        .and_then(|render| render.as_object_mut())
        .and_then(|render| render.remove("settings"));
    std::fs::write(path, serde_json::to_vec(&scene)?)?;
    let Some(settings) = settings else { return Ok(None) };
    let sibling = path.with_file_name(format!(
        "{}.profile.json",
        path.file_stem().unwrap_or_default().to_string_lossy()
    ));
    let forced = sibling.with_extension("test-settings.json");
    std::fs::write(forced, serde_json::to_vec(&settings)?)?;
    let strategy = if settings["integrator"] == "path" { "std/path" } else { "std/final" };
    let text = serde_json::to_vec(&serde_json::json!({
        "version": 1,
        "base": strategy,
        "reconstruct": "none"
    }))?;
    std::fs::write(&sibling, &text)?;
    parse_profile(&sibling.to_string_lossy(), &text).map(Some)
}

/// Replace `render.settings` integrator fields while keeping `seed` and `samples`.
#[allow(dead_code)]
pub fn replace_integrator(scene: &mut serde_json::Value, integrator: serde_json::Value) {
    let settings = &mut scene["render"]["settings"];
    let kept: serde_json::Map<_, _> = settings
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(key, _)| matches!(key.as_str(), "seed" | "samples"))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let mut replaced = integrator.as_object().cloned().unwrap_or_default();
    replaced.extend(kept);
    *settings = replaced.into();
}
