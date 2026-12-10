//! Lower a composed USD scene into the existing asset expansion pipeline.
mod gprim;
mod mesh;
mod motion;
mod scatter;
mod shading;
mod skel;
mod stage;
mod visibility;
#[cfg(test)]
pub(crate) mod tests;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
};
pub(crate) use shading::{Coordinates, SourceColorSpace, TextureInput, texture_inputs};
pub(crate) use vork_usd::is_file;
pub use vork_usd::{usd_component, validate_reader};
use vork_usd::{Scene, Stage};
pub(crate) fn dependencies(
    path: &Path,
    bytes: &[u8],
    read: impl FnMut(&Path) -> Result<Vec<u8>>,
) -> Result<super::Dependencies> {
    let scene = Scene::read(path, bytes, read)?;
    let root = std::path::absolute(path)?;
    let required = scene
        .layer_paths()
        .filter(|&p| *p != root)
        .cloned()
        .collect();
    scene.stage.set_time(scene.stage.start_time());
    let optional_images = (0..scene.stage.len())
        .filter_map(|i| match scene.texture(i)? {
            vork_usd::Texture::File(path) => Some(path),
            vork_usd::Texture::Packaged(_) | vork_usd::Texture::Unresolved(_) => None,
        })
        .collect();
    Ok(super::Dependencies {
        required,
        optional_images,
    })
}

pub(crate) fn published_dependencies(
    path: &Path,
    files: &crate::asset_revision::SourceFiles,
) -> Result<super::Dependencies> {
    let bytes = files.source(path).read()?;
    dependencies(path, &bytes, |layer| Ok(files.source(layer).read()?))
}

pub(crate) fn open(
    path: &Path,
    bytes: &[u8],
    files: Option<&crate::asset_revision::SourceFiles>,
    animation: bool,
    simulated_visuals: Option<&super::SimulatedVisuals>,
) -> Result<gltf::Gltf> {
    let scene = Scene::read(path, bytes, |p| {
        Ok(if let Some(files) = files {
            files.source(p).read()?
        } else {
            vork_inputs::bytes(p)?.to_vec()
        })
    })?;
    stage::lower(&scene, path, animation, simulated_visuals)
}

fn loss(file: &Path, path: &str, field: &str, message: &str) {
    loss_with_code("usd_import", file, path, field, message);
}

fn loss_with_code(code: &'static str, file: &Path, path: &str, field: &str, message: &str) {
    crate::warnings::dropped(
        code,
        json!({"file":crate::warnings::source_name(file),"path":path,"field":field}),
        message.into(),
    );
}

/// Coverage diagnostics have a per-prim identity so distinct omitted fields
/// remain visible in the same inspection or render.
fn visible_loss(file: &Path, path: &str, field: &std::ffi::CStr, message: &str) {
    crate::warnings::dropped(
        "usd_visible_content",
        json!({"file":crate::warnings::source_name(file),"path":path,"field":field.to_string_lossy()}),
        message.into(),
    );
}
