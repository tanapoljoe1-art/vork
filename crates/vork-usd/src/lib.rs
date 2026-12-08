//! Compose private input revisions with the installed OpenUSD reader.
mod known_fields;

mod native;
mod physics;

use anyhow::{Context, Result};
pub use native::{
    Influence, Placement, Skinning, Stage, SubShape, SubShapeKind, Unbound, Units, validate_reader,
};
pub use physics::{Field, PhysicsIntent, PrimIntent};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
};

pub fn is_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            ["usd", "usda", "usdc", "usdz"]
                .iter()
                .any(|s| ext.eq_ignore_ascii_case(s))
        })
}

/// Release archive suffix and the reader path within the installed archive.
pub fn usd_component() -> Option<(&'static str, &'static str)> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Some(("linux-x64", "lib/libvork_usd_reader.so")),
        ("macos", "aarch64") => Some(("darwin-arm64", "lib/libvork_usd_reader.dylib")),
        ("windows", "x86_64") => Some(("windows-x64", "lib/vork_usd_reader.dll")),
        _ => None,
    }
}

fn library_path() -> Result<PathBuf> {
    let (_, library) = usd_component().with_context(|| {
        format!(
            "USD import is not yet available on {}",
            std::env::consts::OS
        )
    })?;
    let executable = std::env::current_exe()?.canonicalize()?;
    // Plug resolves its resource includes with globbing. A Win32 verbatim
    // prefix introduces a literal question mark into the glob pattern.
    #[cfg(windows)]
    let executable = {
        let path = executable
            .to_str()
            .context("USD runtime path must be UTF-8")?;
        if let Some(tail) = path.strip_prefix(r"\\?\UNC\") {
            PathBuf::from(format!(r"\\{tail}"))
        } else {
            PathBuf::from(path.strip_prefix(r"\\?\").unwrap_or(path))
        }
    };
    let mut path = executable
        .with_file_name("usd")
        .join(env!("CARGO_PKG_VERSION"));
    path.extend(library.split('/'));
    Ok(path)
}

pub struct Scene {
    pub stage: Stage,
    _copies: tempfile::TempDir,
    layers: BTreeMap<PathBuf, PathBuf>,
    pub paths: Vec<String>,
    pub ids: HashMap<String, usize>,
}

pub enum Texture {
    File(PathBuf),
    Packaged(String),
    Unresolved(String),
}

impl Scene {
    pub fn read(
        path: &Path,
        root: &[u8],
        mut read: impl FnMut(&Path) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let copies = tempfile::tempdir()?;
        let root_path = std::path::absolute(path)?;
        let mut todo: Vec<(PathBuf, Option<(PathBuf, String)>)> = vec![(root_path.clone(), None)];
        let mut mapped = HashMap::new();
        let mut layers = BTreeMap::new();
        let make_copy = |index: usize, name: &Path| -> Result<PathBuf> {
            Ok(copies
                .path()
                .join(index.to_string())
                .join(name.file_name().context("USD layer without filename")?))
        };
        let first = make_copy(0, path)?;
        mapped.insert(root_path.clone(), first.clone());
        while let Some((name, arc)) = todo.pop() {
            let copy = mapped[&name].clone();
            std::fs::create_dir_all(copy.parent().unwrap())?;
            if let Some((owner, authored)) = arc {
                let bytes = read(&name).with_context(|| {
                    format!(
                        "USD layer {} has a composition arc to {authored:?} (resolved to {}). Restore the target or correct the arc.",
                        owner.display(), name.display()
                    )
                })?;
                std::fs::write(&copy, bytes)?;
            } else {
                std::fs::write(&copy, root)?;
            }
            layers.insert(copy.canonicalize()?, name.clone());
            native::localize(&copy, &name, |reference| {
                let anchor = name.parent().context("invalid USD layer anchor")?;
                let target = normalize(&anchor.join(reference));
                if !mapped.contains_key(&target) {
                    let next = make_copy(mapped.len(), &target)?;
                    mapped.insert(target.clone(), next);
                    todo.push((target.clone(), Some((name.clone(), reference.to_owned()))));
                }
                Ok(mapped[&target]
                    .to_str()
                    .context("USD layer name is not UTF-8")?
                    .into())
            })
            .with_context(|| format!("resolve USD layer {}", name.display()))?;
        }
        let stage =
            Stage::open(&first).with_context(|| format!("open USD stage {}", path.display()))?;
        let paths = (0..stage.len())
            .map(|i| stage.prim_path(i).context("missing composed USD path"))
            .collect::<Result<Vec<_>>>()?;
        let ids = paths
            .iter()
            .enumerate()
            .map(|(i, p)| (p.clone(), i))
            .collect();
        Ok(Self {
            stage,
            _copies: copies,
            layers,
            paths,
            ids,
        })
    }
    pub fn layer_paths(&self) -> impl Iterator<Item = &PathBuf> {
        self.layers.values()
    }

    pub fn physics(&self, mut diagnose: impl FnMut(&str, &str, &str)) -> Result<PhysicsIntent> {
        physics::intent(self, &mut diagnose)
    }

    pub fn texture(&self, prim: usize) -> Option<Texture> {
        if let Some(path) = self.stage.packaged_asset_path(prim, c"inputs:file") {
            return Some(Texture::Packaged(path));
        }
        let file = self.stage.asset_path(prim, c"inputs:file")?;
        let layer = self
            .stage
            .asset_anchor(prim, c"inputs:file")
            .and_then(|anchor| Path::new(&anchor).canonicalize().ok())
            .and_then(|anchor| self.layers.get(&anchor))
            // A root package is itself in the layer map. Only loose layers
            // have a host directory against which authored assets can resolve.
            .filter(|layer| {
                !layer
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("usdz"))
            })
            .and_then(|layer| layer.parent());
        Some(match layer {
            Some(directory) => Texture::File(normalize(&directory.join(file))),
            None => Texture::Unresolved(file),
        })
    }
}

fn normalize(path: &Path) -> PathBuf {
    let mut result = PathBuf::new();
    for c in path.components() {
        match c {
            std::path::Component::ParentDir => {
                result.pop();
            }
            std::path::Component::CurDir => {}
            other => result.push(other),
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the installed OpenUSD reader"]
    fn missing_package_images_keep_their_authored_names() -> Result<()> {
        let scene = Scene::read(
            Path::new("material.usdz"),
            include_bytes!("../tests/material.usdz"),
            |_| anyhow::bail!("package unexpectedly requested an external layer"),
        )?;
        for (prim, expected) in [("/Root/Image", "root.png"), ("/Child/Image", "child.png")] {
            assert!(
                matches!(scene.texture(scene.ids[prim]), Some(Texture::Unresolved(name)) if name == expected)
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the installed OpenUSD reader"]
    fn missing_composition_target_names_the_layer_that_owns_the_arc() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().join("root.usda");
        let child = temp.path().join("layers/child.usda");
        let source = br#"#usda 1.0
(subLayers = [@layers/child.usda@])
"#;
        for arc in [
            "#usda 1.0\ndef Xform \"Missing\" (prepend references = @./missing.usda@) {}\n",
            "#usda 1.0\n(subLayers = [@./missing.usda@])\n",
        ] {
            let result = Scene::read(&root, source, |path| {
                if path == child {
                    return Ok(arc.as_bytes().to_vec());
                }
                assert_eq!(path, child.with_file_name("missing.usda"));
                Err(std::io::Error::from(std::io::ErrorKind::NotFound).into())
            });
            let error = result.err().context("expected missing dependency")?;
            assert_eq!(
                error.downcast_ref::<std::io::Error>().unwrap().kind(),
                std::io::ErrorKind::NotFound
            );
            let diagnostic = format!("{error:#}");
            assert!(
                diagnostic.contains(&format!("USD layer {}", child.display())),
                "{diagnostic}"
            );
            assert!(diagnostic.contains("./missing.usda"), "{diagnostic}");
            assert!(
                diagnostic.contains(&child.with_file_name("missing.usda").display().to_string()),
                "{diagnostic}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the installed OpenUSD reader"]
    fn unusable_rates_name_the_authored_field() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().join("rates.usda");
        for field in ["framesPerSecond", "timeCodesPerSecond"] {
            for rate in [0, -24] {
                let source =
                    format!("#usda 1.0\n(\n    {field} = {rate}\n)\ndef Xform \"Root\" {{}}\n");
                let result = Scene::read(&root, source.as_bytes(), |_| unreachable!())
                    .and_then(|scene| scene.stage.units());
                let error = result.err().context("expected refusal for invalid rate")?;
                let diagnostic = format!("{error:#}");
                assert!(diagnostic.contains(field), "{diagnostic}");
                if field == "framesPerSecond" {
                    assert!(
                        diagnostic.contains(&format!("{}:3:", root.display())),
                        "{diagnostic}"
                    );
                }
            }
        }
        Ok(())
    }
}
