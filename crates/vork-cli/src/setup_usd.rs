//! The optional OpenUSD reader: `vork setup --usd` requires it; `vork setup --all`
//! installs it after GPU setup and only warns when it cannot.
use super::component_source::ComponentSource;
use super::setup_component::{
    download, download_checksums, extract_tar_gz, http_agent, lock_install,
    record_component_manifest, replace_directory_atomically, verify,
};
use anyhow::{Context, Result, ensure};
use std::{io::Write, path::Path, time::Duration};

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// `vork setup --usd`: a reader that cannot be installed fails the command.
pub(super) fn install() -> Result<()> {
    install_component(true)
}

/// `vork setup --all`, after GPU setup: a failure warns and leaves setup's exit status alone.
pub(super) fn install_for_setup() {
    if vork_render::usd_component().is_none() {
        return;
    }
    if let Err(error) = install_component(false) {
        let _ = writeln!(std::io::stderr(), "warning: OpenUSD reader not installed: {error:#}. USD import needs it; retry with `vork setup --usd`."
        );
    }
}

fn install_component(required: bool) -> Result<()> {
    let (platform, library) = vork_render::usd_component().with_context(|| {
        format!(
            "USD import is not yet available on {}",
            std::env::consts::OS
        )
    })?;
    let executable = std::env::current_exe()?.canonicalize()?;
    let runtime = executable.parent().context("find vork runtime directory")?;
    install_from(
        &runtime.join("usd").join(VERSION),
        platform,
        library,
        || ComponentSource::for_usd(runtime),
        required,
    )
}

fn install_from(
    destination: &Path,
    platform: &str,
    library: &str,
    source: impl FnOnce() -> Result<Option<ComponentSource>>,
    required: bool,
) -> Result<()> {
    install_from_with(
        destination,
        platform,
        library,
        source,
        required,
        vork_render::validate_usd_reader,
    )
}

fn install_from_with(
    destination: &Path,
    platform: &str,
    library: &str,
    source: impl FnOnce() -> Result<Option<ComponentSource>>,
    required: bool,
    validate: impl Fn(&Path) -> Result<()>,
) -> Result<()> {
    // Reuse a complete, verified installation without writing to the install tree.
    if is_complete_usd_install(destination, library, &validate).is_ok() {
        return Ok(());
    }
    let parent = destination
        .parent()
        .context("missing USD install directory")?;
    // The lock sits beside the version directory: usd/<version>.setup-lock.
    let _lock = lock_install(&parent.join(format!("{VERSION}.setup")))?;
    if is_complete_usd_install(destination, library, &validate).is_ok() {
        return Ok(());
    }
    let name = format!("vork-usd-{VERSION}-{platform}.tar.gz");
    let source = source()?.with_context(|| {
        format!(
            "vork v{VERSION} is a development build and no {name} is published for it; set VORK_DOWNLOAD_BASE to a directory or URL holding SHA256SUMS and {name}"
        )
    })?;

    let base = &source.base;
    output!("OpenUSD reader source: {}", source.label);
    let agent = http_agent(Duration::from_secs(120));
    let sums = download_checksums(&agent, base, VERSION)?;
    if !sums.lines().any(|line| {
        line.split_once(char::is_whitespace)
            .is_some_and(|(_, file)| file.trim_start().trim_start_matches('*') == name)
    }) {
        ensure!(!required, "SHA256SUMS has no checksum for {name}");
        output!("USD reader unavailable in this source for {platform}; continuing setup");
        return Ok(());
    }
    let bytes = download(&agent, base, &name, 64 << 20)?;
    verify(&sums, &name, &bytes)?;
    let staging = tempfile::tempdir_in(parent)?;
    let extracted = extract_tar_gz(&bytes, staging.path(), 256 << 20, true, "USD", |path, _| {
        ensure!(
            path.starts_with("lib") || path.starts_with("licenses"),
            "unexpected USD archive path {}",
            path.display()
        );
        Ok(())
    })?;
    let mut extracted_files = vec![format!("{VERSION}.setup-lock")];
    extracted_files.extend(extracted.files.into_iter().map(|rel| format!("{VERSION}/{rel}")));
    let mut extracted_dirs = vec![VERSION.to_string()];
    extracted_dirs.extend(extracted.dirs.into_iter().map(|rel| format!("{VERSION}/{rel}")));
    is_complete_usd_install(staging.path(), library, &validate)
        .with_context(|| format!("validate release USD reader {name}"))?;
    // An earlier reader for this version can predate the native ABI in the
    // executable. Move it aside only after the replacement validates.
    replace_directory_atomically(staging.path(), destination, "USD reader", |_| Ok(()))?;
    if let Err(error) = record_component_manifest(parent, &extracted_files, &extracted_dirs) {
        let _ = writeln!(
            std::io::stderr(),
            "warning: OpenUSD reader ownership manifest unchanged: {error:#}"
        );
    }
    output!("Installed USD reader at {}", destination.display());
    Ok(())
}

const REQUIRED_USD_FILES: &[&str] = &[
    "lib/usd/omniUsdPhysicsDeformableSchema/resources/generatedSchema.usda",
    "lib/usd/physxSchema/resources/generatedSchema.usda",
    "lib/usd/plugInfo.json",
    "lib/usd/usdPhysics/resources/generatedSchema.usda",
    "licenses/OpenUSD-LICENSE.txt",
];

fn is_complete_usd_install(
    root: &Path,
    library: &str,
    validate: &impl Fn(&Path) -> Result<()>,
) -> Result<()> {
    for required in std::iter::once(library).chain(REQUIRED_USD_FILES.iter().copied()) {
        ensure!(
            root.join(required).is_file(),
            "USD reader missing {required}"
        );
    }
    validate(&root.join(library))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn usd_reader_archive(library: &str, library_bytes: &[u8], plug_info: &[u8]) -> Result<Vec<u8>> {
        let encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut tar = tar::Builder::new(encoder);
        for (name, bytes) in std::iter::once((library, library_bytes)).chain(
            REQUIRED_USD_FILES.iter().map(|&rel| {
                let bytes = if rel == "lib/usd/plugInfo.json" {
                    plug_info
                } else {
                    b"fixture".as_slice()
                };
                (rel, bytes)
            }),
        ) {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            tar.append_data(&mut header, name, bytes)?;
        }
        Ok(tar.into_inner()?.finish()?)
    }

    #[test]
    fn setup_repairs_missing_plugin_registry() -> Result<()> {
        let platform = "linux-x64";
        let library = "lib/libvork_usd_reader.so";
        let library_bytes = b"fixture-usd-reader";
        let plug_info = br#"{"Includes": ["*/resources/"]}"#;

        let mirror = tempfile::tempdir()?;
        let archive = usd_reader_archive(library, library_bytes, plug_info)?;
        let name = format!("vork-usd-{VERSION}-{platform}.tar.gz");
        let digest = vork_render::sha256::Sha256::digest(&archive);
        fs::write(mirror.path().join(&name), &archive)?;
        fs::write(
            mirror.path().join("SHA256SUMS"),
            format!("{digest:x}  {name}\n"),
        )?;
        let base = url::Url::from_directory_path(mirror.path()).unwrap();

        let installed = tempfile::tempdir()?;
        let destination = installed.path().join("usd").join(VERSION);
        let validate = |lib: &Path| {
            ensure!(
                fs::read(lib)? == library_bytes,
                "unexpected USD reader library"
            );
            Ok(())
        };
        let downloads = std::cell::Cell::new(0usize);
        let setup = || {
            install_from_with(
                &destination,
                platform,
                library,
                || {
                    downloads.set(downloads.get() + 1);
                    Ok(Some(ComponentSource {
                        base: base.to_string(),
                        label: "test mirror",
                    }))
                },
                true,
                validate,
            )
        };
        setup()?;
        assert_eq!(downloads.get(), 1);
        let registry = destination.join("lib/usd/plugInfo.json");
        assert_eq!(fs::read(&registry)?, plug_info);
        fs::remove_file(&registry)?;
        setup()?;
        assert_eq!(downloads.get(), 2);
        assert_eq!(fs::read(&registry)?, plug_info);
        install_from_with(
            &destination,
            platform,
            library,
            || panic!("complete reader should be reused"),
            true,
            validate,
        )
    }

    #[test]
    fn exhaustive_setup_can_continue_when_release_omits_usd() -> Result<()> {
        let release = tempfile::tempdir()?;
        let installed = tempfile::tempdir()?;
        // A release whose only advertised artifact is the CLI package.
        fs::write(
            release.path().join("SHA256SUMS"),
            "abc123  vork-linux-x64.tar.gz\n",
        )?;
        let base = url::Url::from_directory_path(release.path()).unwrap();
        let destination = installed.path().join("usd");
        install_from(
            &destination,
            "linux-x64",
            "lib/libvork_usd_reader.so",
            || {
                Ok(Some(ComponentSource {
                    base: base.to_string(),
                    label: "test mirror",
                }))
            },
            false,
        )?;
        assert!(!destination.exists());

        let error = install_from(
            &destination,
            "linux-x64",
            "lib/libvork_usd_reader.so",
            || {
                Ok(Some(ComponentSource {
                    base: base.to_string(),
                    label: "test mirror",
                }))
            },
            true,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("vork-usd-"));
        let name = format!("vork-usd-{}-linux-x64.tar.gz", env!("CARGO_PKG_VERSION"));
        fs::write(
            release.path().join("SHA256SUMS"),
            format!("abc123  {name}\n"),
        )?;
        let error = install_from(
            &destination,
            "linux-x64",
            "lib/libvork_usd_reader.so",
            || {
                Ok(Some(ComponentSource {
                    base: base.to_string(),
                    label: "test mirror",
                }))
            },
            false,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains(&name));
        Ok(())
    }

    #[test]
    fn checksum_mismatch_installs_nothing() -> Result<()> {
        let release = tempfile::tempdir()?;
        let installed = tempfile::tempdir()?;
        let name = format!("vork-usd-{VERSION}-linux-x64.tar.gz");
        fs::write(release.path().join(&name), b"not the published archive")?;
        fs::write(
            release.path().join("SHA256SUMS"),
            format!("{}  {name}\n", "0".repeat(64)),
        )?;
        let base = url::Url::from_directory_path(release.path()).unwrap();
        let destination = installed.path().join("usd");
        for required in [false, true] {
            let error = install_from(
                &destination,
                "linux-x64",
                "lib/libvork_usd_reader.so",
                || {
                    Ok(Some(ComponentSource {
                        base: base.to_string(),
                        label: "test mirror",
                    }))
                },
                required,
            )
            .unwrap_err();
            assert!(
                format!("{error:#}").contains("SHA-256 mismatch"),
                "{error:#}"
            );
            assert!(!destination.exists());
        }
        Ok(())
    }

    #[test]
    fn unpublished_release_fails_without_a_download() {
        let installed = tempfile::tempdir().unwrap();
        let error = install_from(
            &installed.path().join("usd"),
            "linux-x64",
            "lib/libvork_usd_reader.so",
            || Ok(None),
            false,
        )
        .unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains(&format!("vork-usd-{VERSION}-linux-x64.tar.gz")),
            "{message}"
        );
        assert!(message.contains("VORK_DOWNLOAD_BASE"), "{message}");
    }

    fn populate_complete_usd_tree(root: &Path, library: &str) -> Result<()> {
        for rel in std::iter::once(library).chain(REQUIRED_USD_FILES.iter().copied()) {
            let path = root.join(rel);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, b"fixture")?;
        }
        Ok(())
    }

    #[test]
    fn ready_reader_reuses_read_only_install_without_writing_or_locking() -> Result<()> {
        let work = tempfile::tempdir()?;
        let usd_dir = work.path().join("usd");
        let destination = usd_dir.join(VERSION);
        let library = "lib/libvork_usd_reader.so";
        populate_complete_usd_tree(&destination, library)?;
        let lock = usd_dir.join(format!("{VERSION}.setup-lock"));

        // Even on a writable install tree, reusing a ready reader must not
        // create a lock file or write anything under the install directory.
        for required in [false, true] {
            install_from_with(
                &destination,
                "linux-x64",
                library,
                || panic!("complete reader should be reused"),
                required,
                |lib| {
                    ensure!(lib.is_file(), "missing reader library");
                    Ok(())
                },
            )?;
            assert!(
                !lock.exists(),
                "reusing a ready USD reader must not create {}",
                lock.display()
            );
            assert!(!usd_dir.join(".vork-installed").exists());
        }

        // Obstruct the lock path so any attempt to lock fails on every platform.
        fs::create_dir(&lock)?;
        for required in [false, true] {
            install_from_with(
                &destination,
                "linux-x64",
                library,
                || panic!("complete reader should be reused"),
                required,
                |_| Ok(()),
            )?;
        }
        fs::remove_dir(&lock)?;

        // On Linux/macOS, also verify against a read-only install tree.
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let _read_only = super::super::setup_component::ReadOnlyTreeGuard::apply(&usd_dir)?;
            for required in [false, true] {
                install_from_with(
                    &destination,
                    "linux-x64",
                    library,
                    || panic!("complete reader should be reused"),
                    required,
                    |lib| {
                        ensure!(lib.is_file(), "missing reader library");
                        Ok(())
                    },
                )?;
            }
            assert!(!lock.exists());

            // A failing validation must still fall through to locking rather
            // than silently reusing a broken reader.
            if unsafe { libc::geteuid() } != 0 {
                let error = install_from_with(
                    &destination,
                    "linux-x64",
                    library,
                    || panic!("should fail on read-only lock before selecting a source"),
                    true,
                    |_| anyhow::bail!("corrupt reader"),
                )
                .unwrap_err();
                assert!(
                    format!("{error:#}").contains("open component setup lock"),
                    "{error:#}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn concurrent_install_rechecks_after_acquiring_lock() -> Result<()> {
        let work = tempfile::tempdir()?;
        let destination = work.path().join("usd").join(VERSION);
        let library = "lib/libvork_usd_reader.so";
        populate_complete_usd_tree(&destination, library)?;

        let attempts = std::cell::Cell::new(0usize);
        install_from_with(
            &destination,
            "linux-x64",
            library,
            || panic!("post-lock re-check should reuse reader installed by sibling"),
            true,
            |_| {
                let n = attempts.get() + 1;
                attempts.set(n);
                if n == 1 {
                    anyhow::bail!("not ready before lock");
                }
                Ok(())
            },
        )?;
        assert_eq!(attempts.get(), 2);
        Ok(())
    }
}
