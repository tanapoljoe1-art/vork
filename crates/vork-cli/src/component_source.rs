//! Select optional component sources from the installed package layout.
use anyhow::{Context, Result};
use std::{fs, path::Path};

use super::setup_component::{mirror_base, published_release_base};

const VERSION: &str = env!("CARGO_PKG_VERSION");
// Standalone builds use the published converter with the version 1 helper protocol.
// Release and development packages supply the converter for their own revision.
pub(crate) const DEVELOPMENT_VDB_VERSION: &str = "0.8.0";

pub(crate) struct ComponentSource {
    pub base: String,
    pub label: &'static str,
}

impl ComponentSource {
    pub(crate) fn for_usd(runtime: &Path) -> Result<Option<Self>> {
        Self::select_usd(
            runtime,
            mirror_base(),
            std::env::var("VORK_REPO").ok().as_deref(),
            env!("CARGO_PKG_VERSION_PRE") == "dev",
        )
    }

    fn select_usd(
        runtime: &Path,
        mirror: Option<String>,
        repo: Option<&str>,
        development: bool,
    ) -> Result<Option<Self>> {
        Ok(Self::local(runtime, mirror)?.or_else(|| {
            (!development).then(|| Self {
                base: published_release_base(repo, VERSION),
                label: "published release",
            })
        }))
    }

    pub(crate) fn for_vdb(runtime: &Path) -> Result<(Self, &'static str)> {
        Self::select_vdb(
            runtime,
            mirror_base(),
            std::env::var("VORK_REPO").ok().as_deref(),
        )
    }

    pub(crate) fn select_vdb(
        runtime: &Path,
        mirror: Option<String>,
        repo: Option<&str>,
    ) -> Result<(Self, &'static str)> {
        if let Some(source) = Self::local(runtime, mirror)? {
            return Ok((source, VERSION));
        }
        // The same CLI binary can be assembled into a release archive or used
        // straight from Cargo. The release manifest is staged by the packager.
        let (version, label) = if runtime.join("vork-release.json").is_file() {
            (VERSION, "published release")
        } else {
            (DEVELOPMENT_VDB_VERSION, "pinned development converter")
        };
        Ok((
            Self {
                base: published_release_base(repo, version),
                label,
            },
            version,
        ))
    }

    fn local(runtime: &Path, mirror: Option<String>) -> Result<Option<Self>> {
        let bundle = runtime.join("components");
        match fs::symlink_metadata(&bundle) {
            Ok(_) => {
                let base = url::Url::from_directory_path(&bundle)
                    .ok()
                    .with_context(|| {
                        format!("invalid component bundle path {}", bundle.display())
                    })?;
                return Ok(Some(Self {
                    base: base.into(),
                    label: "development package",
                }));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error).with_context(|| format!("inspect {}", bundle.display()));
            }
        }
        Ok(mirror.map(|base| Self {
            base,
            label: "configured mirror",
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usd_release_selection_requires_a_published_build() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let runtime = temp.path();
        let repo = Some("owner/repo");
        assert!(ComponentSource::select_usd(runtime, None, repo, true)?.is_none());
        let source = ComponentSource::select_usd(runtime, None, repo, false)?.unwrap();
        assert_eq!(source.label, "published release");
        assert_eq!(
            source.base,
            format!("https://github.com/owner/repo/releases/download/v{VERSION}")
        );
        Ok(())
    }

    #[test]
    fn package_layout_selects_the_component_source() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let runtime = temp.path().canonicalize()?;
        let mirror = "https://example.com/mirror";
        let (source, version) = ComponentSource::select_vdb(&runtime, None, Some("owner/repo"))?;
        assert_eq!(version, DEVELOPMENT_VDB_VERSION);
        assert_eq!(
            source.base,
            "https://github.com/owner/repo/releases/download/v0.8.0"
        );

        fs::write(runtime.join("vork-release.json"), b"{}")?;
        let (source, version) = ComponentSource::select_vdb(&runtime, None, Some("owner/repo"))?;
        assert_eq!(source.label, "published release");
        assert_eq!(version, VERSION);
        assert_eq!(
            source.base,
            format!("https://github.com/owner/repo/releases/download/v{VERSION}")
        );

        let (source, version) = ComponentSource::select_vdb(&runtime, Some(mirror.into()), None)?;
        assert_eq!(source.label, "configured mirror");
        assert_eq!(source.base, mirror);
        assert_eq!(version, VERSION);

        let bundled = runtime.join("components");
        fs::create_dir(&bundled)?;
        let (source, version) = ComponentSource::select_vdb(&runtime, Some(mirror.into()), None)?;
        assert_eq!(source.label, "development package");
        assert_eq!(version, VERSION);
        assert_eq!(
            url::Url::parse(&source.base)?.to_file_path().unwrap(),
            bundled
        );
        Ok(())
    }
}
