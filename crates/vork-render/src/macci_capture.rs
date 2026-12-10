//! MacCI installs the scene with Metal shader selection on a no-op device.

use super::*;

pub(super) fn enabled() -> bool {
    std::env::var_os("VORK_MACCI_CAPTURE_DIR").is_some()
}

#[cfg(target_os = "macos")]
pub(super) fn directory() -> Option<std::path::PathBuf> {
    std::env::var_os("VORK_MACCI_CAPTURE_DIR").map(Into::into)
}

// Callable libraries normally go straight to the Metal HAL. Include those
// exact sources alongside the callers recorded by the no-op backend.
#[cfg(target_os = "macos")]
pub(super) fn path_materials(directory: &std::path::Path, units: &[wgpu::hal::metal::MaterialUnit]) -> Result<()> {
    for unit in units {
        let file = format!("material-{}", blake3::hash(unit.source.as_bytes()));
        std::fs::write(directory.join(format!("{file}.metal")), &unit.source)?;
        std::fs::write(directory.join(format!("{file}.identity")), format!("path material\0{}\0", unit.name))?;
    }
    Ok(())
}

#[test]
#[ignore = "run by internal/macci/macci.py"]
fn capture() -> Result<()> {
    anyhow::ensure!(cfg!(target_os = "macos"), "MacCI requires the macOS path installer");
    anyhow::ensure!(enabled(), "VORK_MACCI_CAPTURE_DIR is required");
    let path = std::path::PathBuf::from(
        std::env::var_os("MACCI_SCENE").context("MACCI_SCENE is required")?,
    );
    let profile = vork_scene::Profile::load(&std::env::var("MACCI_PROFILE")?)?;
    let settings = profile.resolve(&Default::default())?;
    let scene = load_with_settings(&path, settings, None)?;
    let renderer = pollster::block_on(Renderer::create(DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
    let variants = match std::env::var("MACCI_VARIANT")?.as_str() {
        "setup" => pipelines::VariantCompile::Setup,
        "inline" => pipelines::VariantCompile::Inline,
        other => anyhow::bail!("unknown variant mode {other}"),
    };
    let installed = renderer.install_with_options(
        scene,
        path.parent().context("scene path has no parent")?,
        InstallOptions {
            variants,
            ..Default::default()
        },
    )?;
    let _slot = installed.create_frame_slot(&renderer, Default::default())?;
    renderer.finish_shader_warmup()?;
    let directory = std::env::var_os("VORK_MACCI_CAPTURE_DIR")
        .context("VORK_MACCI_CAPTURE_DIR is required")?;
    std::fs::write(
        std::path::PathBuf::from(directory).join("capture-capabilities"),
        "shared\nnative-path\n",
    )?;
    Ok(())
}
