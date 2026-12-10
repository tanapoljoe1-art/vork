use super::component_source::ComponentSource;
use super::setup_component::{
    download, download_checksums, extract_tar_gz, http_agent, lock_install,
    record_component_manifest, replace_directory_atomically, verify, write_file_atomically,
};
use anyhow::{Context, Result, ensure};
use vork_render::sha256::Sha256;
use std::{
    fs,
    io::{self, Read, Write},
    path::Path,
    time::Duration,
};
use vork_render::{VdbSetupState, vdb_helper_path, vdb_setup_state_path};

const LIMIT: u64 = 64 * 1024 * 1024;
const HELPER_DIGEST: &str = "helper.sha256";

fn valid_notice(name: &str) -> bool {
    name.as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        && name.contains('-')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte))
}

fn extract(bytes: &[u8], stage: &Path, executable: &str) -> Result<()> {
    fs::create_dir(stage.join("licenses"))?;
    extract_tar_gz(bytes, stage, LIMIT, false, "converter", |path, _| {
        let name = path
            .to_str()
            .context("invalid converter archive filename")?;
        if let Some(license) = name.strip_prefix("licenses/") {
            ensure!(
                valid_notice(license),
                "invalid converter licence filename {name}"
            );
        } else {
            ensure!(
                name == executable || name == "dependencies.json",
                "unexpected converter archive entry {name}"
            );
        }
        Ok(())
    })?;
    ensure!(
        payload_complete(&stage.join(executable)),
        "converter archive must include the helper, licence manifest and declared notices"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(stage.join(executable), fs::Permissions::from_mode(0o755))?;
    }
    let helper = stage.join(executable);
    let digest = helper_digest(&helper)?;
    check_launch(&helper)?;
    fs::write(stage.join(HELPER_DIGEST), digest)?;
    Ok(())
}

#[derive(serde::Deserialize)]
struct Manifest {
    components: Vec<Component>,
}

#[derive(serde::Deserialize)]
struct Component {
    notices: Vec<String>,
}

fn helper_digest(helper: &Path) -> Result<String> {
    let mut file = fs::File::open(helper)?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file() && (1..=LIMIT).contains(&metadata.len()),
        "invalid OpenVDB converter size"
    );
    let mut digest = Sha256::new();
    let size = io::copy(&mut (&mut file).take(LIMIT + 1), &mut digest)?;
    ensure!(size == metadata.len(), "OpenVDB converter size changed");
    Ok(format!("{:x}\n", digest.finalize()))
}

fn check_launch(helper: &Path) -> Result<()> {
    let output = std::process::Command::new(helper)
        .arg("--version")
        .output()
        .with_context(|| format!("run {}", helper.display()))?;
    ensure!(
        output.status.success()
            && matches!(
                output.stdout.as_slice(),
                b"vork-vdb 1\n" | b"vork-vdb 1\r\n"
            ),
        "OpenVDB converter at {} failed the version check ({}). stdout: {:?}, stderr: {:?}",
        helper.display(),
        output.status,
        String::from_utf8_lossy(&output.stdout).trim(),
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(())
}

fn source_key(source: &ComponentSource, version: &str) -> String {
    // Keep mirror URLs (which may include credentials) out of the receipt.
    let identity = format!("{}\n{}\n{}", version, source.label, source.base);
    format!("{:x}", Sha256::digest(identity))
}

fn installed(helper: &Path) -> bool {
    payload_complete(helper)
        && fs::read_to_string(helper.with_file_name(HELPER_DIGEST))
            .ok()
            .zip(helper_digest(helper).ok())
            .is_some_and(|(expected, actual)| expected == actual)
        && check_launch(helper).is_ok()
}

impl Manifest {
    fn notices(&self) -> impl Iterator<Item = &str> {
        self.components
            .iter()
            .flat_map(|component| component.notices.iter().map(String::as_str))
    }
}

fn dependency_manifest(path: &Path) -> Option<Manifest> {
    let json = fs::read_to_string(path).ok()?;
    serde_json::from_str(&json).ok()
}

fn payload_complete(helper: &Path) -> bool {
    if !helper.is_file() {
        return false;
    }
    let Some(manifest) = dependency_manifest(&helper.with_file_name("dependencies.json")) else {
        return false;
    };
    let licenses = helper.with_file_name("licenses");
    let mut notices = manifest.notices().peekable();
    notices.peek().is_some()
        && notices.all(|notice| valid_notice(notice) && licenses.join(notice).is_file())
}

pub fn install_for_setup() -> Result<()> {
    let executable = match std::env::current_exe().and_then(|path| path.canonicalize()) {
        Ok(executable) => executable,
        Err(error) => {
            let _ = writeln!(
                io::stderr(),
                "warning: OpenVDB converter setup failed: locate vork executable: {error}"
            );
            return Ok(());
        }
    };
    setup_converter(
        &executable,
        vork_render::vdb_setup_platform(),
        ComponentSource::for_vdb,
    )
}

fn active_and_installed(executable: &Path, helper: &Path) -> bool {
    vork_render::vdb_managed_helper(executable)
        .ok()
        .flatten()
        .as_deref()
        == Some(helper)
        && installed(helper)
}

fn setup_converter(
    executable: &Path,
    platform: Option<&str>,
    select: impl FnOnce(&Path) -> Result<(ComponentSource, &'static str)>,
) -> Result<()> {
    let Some(platform) = platform else {
        return Ok(());
    };
    let state_path = vdb_setup_state_path(executable);
    let runtime = executable.parent().context("find vork runtime directory")?;
    let selection = select(runtime).map(|(source, version)| {
        let key = source_key(&source, version);
        let helper = vdb_helper_path(executable, &key);
        (source, version, key, helper)
    });
    if let Ok((_, _, _, helper)) = &selection
        && active_and_installed(executable, helper)
    {
        return Ok(());
    }
    let _lock = match lock_install(&state_path) {
        Ok(lock) => lock,
        Err(error) => {
            let _ = writeln!(
                io::stderr(),
                "warning: OpenVDB converter selection unchanged: {error:#}"
            );
            return Ok(());
        }
    };
    if let Ok((_, _, _, helper)) = &selection
        && active_and_installed(executable, helper)
    {
        return Ok(());
    }
    let result = match selection {
        Ok((source, version, key, helper)) => {
            if installed(&helper) {
                Ok((key, helper, false))
            } else {
                output!("OpenVDB converter source: {}", source.label);
                install(&helper, &source.base, version, platform).map(|()| (key, helper, true))
            }
        }
        Err(error) => Err(error),
    };
    let (receipt, ready_key) = match result {
        Ok((key, helper, changed)) => {
            let receipt = record_state(executable, &VdbSetupState::Ready(key.clone()));
            if changed && receipt.is_ok() {
                output!("Installed OpenVDB converter at {}", helper.display());
            }
            (receipt, Some(key))
        }
        Err(error) => {
            let cause = format!("{error:#}");
            let _ = writeln!(
                io::stderr(),
                "warning: OpenVDB converter setup failed: {cause}"
            );
            (record_state(executable, &VdbSetupState::Failed(cause)), None)
        }
    };
    if let Err(error) = receipt {
        let _ = writeln!(
            io::stderr(),
            "warning: OpenVDB converter selection unchanged: {error:#}"
        );
    } else if let Err(error) = record_vdb_manifest(executable, ready_key.as_deref()) {
        let _ = writeln!(
            io::stderr(),
            "warning: OpenVDB converter ownership manifest unchanged: {error:#}"
        );
    }
    Ok(())
}

fn record_vdb_manifest(executable: &Path, ready_key: Option<&str>) -> Result<()> {
    let state_path = vdb_setup_state_path(executable);
    let directory = state_path.parent().context("find vork component directory")?;
    let state_name = state_path
        .file_name()
        .and_then(|n| n.to_str())
        .context("invalid OpenVDB setup receipt name")?
        .to_string();
    let lock_name = state_path
        .with_extension("setup-lock")
        .file_name()
        .and_then(|n| n.to_str())
        .context("invalid OpenVDB setup lock name")?
        .to_string();
    let mut files = vec![state_name, lock_name];
    let mut dirs = Vec::new();
    if let Some(key) = ready_key {
        let helper = vdb_helper_path(executable, key);
        if let Ok(rel_helper) = helper.strip_prefix(directory)
            && let Some(parent_rel) = rel_helper.parent()
            && let Some(exe_name) = helper.file_name().and_then(|n| n.to_str())
        {
            let prefix = parent_rel.to_string_lossy().replace('\\', "/");
            files.push(format!("{prefix}/{exe_name}"));
            files.push(format!("{prefix}/dependencies.json"));
            files.push(format!("{prefix}/{HELPER_DIGEST}"));
            dirs.push(prefix.clone());
            dirs.push(format!("{prefix}/licenses"));
            if let Some(manifest) = dependency_manifest(&helper.with_file_name("dependencies.json")) {
                for notice in manifest.notices() {
                    if valid_notice(notice) {
                        files.push(format!("{prefix}/licenses/{notice}"));
                    }
                }
            }
        }
    }
    record_component_manifest(directory, &files, &dirs)
}

fn record_state(executable: &Path, state: &VdbSetupState) -> Result<()> {
    let path = vdb_setup_state_path(executable);
    write_file_atomically(&path, |file| {
        serde_json::to_writer(&mut *file, state)?;
        #[cfg(unix)]
        if let VdbSetupState::Ready(key) = state {
            use std::os::unix::fs::PermissionsExt;
            let helper = vdb_helper_path(executable, key);
            let read_bits = fs::metadata(helper)?.permissions().mode() & 0o444;
            file.as_file()
                .set_permissions(fs::Permissions::from_mode(0o200 | read_bits))
                .context("set OpenVDB setup receipt permissions")?;
        }
        Ok(())
    })
    .context("publish OpenVDB setup receipt")
}

fn install(helper: &Path, base: &str, version: &str, platform: &str) -> Result<()> {
    let destination = helper
        .parent()
        .context("find converter installation directory")?;
    let parent = destination
        .parent()
        .context("find vork component directory")?;
    let agent = http_agent(Duration::from_secs(30));
    let name = format!("vork-vdb-{version}-{platform}.tar.gz");
    let sums = download_checksums(&agent, base, version)?;
    let bytes = download(&agent, base, &name, LIMIT)?;
    verify(&sums, &name, &bytes)?;

    fs::create_dir_all(parent)?;
    let staging = tempfile::tempdir_in(parent)?;
    let tree = staging.path().join("tree");
    fs::create_dir(&tree)?;
    extract(
        &bytes,
        &tree,
        helper
            .file_name()
            .and_then(|name| name.to_str())
            .context("converter filename")?,
    )?;
    replace_directory_atomically(&tree, destination, "converter", |existing| {
        // Only retire a tree with the converter's expected file layout.
        let previous_manifest = dependency_manifest(&existing.join("dependencies.json"));
        for entry in fs::read_dir(existing)? {
            let entry = entry?;
            let expected =
                fs::symlink_metadata(tree.join(entry.file_name())).with_context(|| {
                    format!(
                        "unexpected file in converter directory: {}",
                        entry.path().display()
                    )
                })?;
            let kind = entry.file_type()?;
            ensure!(
                kind == expected.file_type(),
                "unexpected file type at {}",
                entry.path().display()
            );
            if kind.is_dir() {
                for notice in fs::read_dir(entry.path())? {
                    let notice = notice?;
                    let name = notice.file_name();
                    let previously_declared = name.to_str().is_some_and(|name| {
                        valid_notice(name)
                            && previous_manifest
                                .iter()
                                .flat_map(Manifest::notices)
                                .any(|notice| notice == name)
                    });
                    ensure!(
                        notice.file_type()?.is_file()
                            && (previously_declared
                                || tree.join("licenses").join(name).is_file()),
                        "unexpected file in converter directory: {}",
                        notice.path().display()
                    );
                }
            }
        }
        Ok(())
    })
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::*;
    use anyhow::bail;

    use std::{
        io::{BufRead, BufReader},
        net::TcpListener,
        os::unix::fs::PermissionsExt,
        time::Instant,
    };

    const VERSION: &str = env!("CARGO_PKG_VERSION");
    const PLATFORM: &str = "linux-x64";

    #[test]
    fn unsupported_platform_leaves_path_fallback_available() -> Result<()> {
        let runtime = tempfile::tempdir()?;
        let executable = runtime.path().join("vork");
        fs::write(&executable, [])?;
        setup_converter(&executable, None, |_| panic!("selected a managed source"))?;
        assert!(!runtime.path().join("vdb").exists());
        assert_eq!(vork_render::vdb_managed_helper(&executable)?, None);
        Ok(())
    }

    #[test]
    fn unpublishable_failure_receipt_allows_gpu_setup_to_continue() -> Result<()> {
        let runtime = tempfile::tempdir()?;
        let executable = runtime.path().join("vork");
        fs::write(&executable, [])?;
        fs::create_dir_all(vdb_setup_state_path(&executable))?;
        setup_converter(&executable, Some(PLATFORM), |_| bail!("unavailable source"))
    }

    fn converter_archive(notice: &str) -> Result<Vec<u8>> {
        let encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut tar = tar::Builder::new(encoder);
        let script =
            format!("#!/bin/sh\n[ \"$1\" = --version ] || exit 1\necho 'vork-vdb 1'\n# {notice}\n");
        let manifest = format!(r#"{{"components":[{{"notices":["{notice}"]}}]}}"#);
        let notice_path = format!("licenses/{notice}");
        for (name, bytes) in [
            ("vork-vdb", script.as_bytes()),
            ("dependencies.json", manifest.as_bytes()),
            (notice_path.as_str(), b"notice".as_slice()),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            tar.append_data(&mut header, name, bytes)?;
        }
        Ok(tar.into_inner()?.finish()?)
    }

    #[test]
    fn standalone_and_release_install_from_the_selected_release() -> Result<()> {
        let work = tempfile::tempdir()?;
        let runtime = work.path().canonicalize()?;
        let executable = runtime.join("vork");
        fs::write(&executable, [])?;
        let archive = converter_archive("openvdb-LICENSE")?;

        // The standalone server has only the pinned release. The release server
        // first advertises a bad digest, then serves the valid checksum.
        for (released, valid) in [(false, true), (true, false), (true, true)] {
            if released {
                fs::write(runtime.join("vork-release.json"), b"{}")?;
            }
            let (mut source, version) = ComponentSource::select_vdb(&runtime, None, None)?;
            let selected_url = url::Url::parse(&source.base)?;
            let served_version = if released {
                VERSION
            } else {
                crate::component_source::DEVELOPMENT_VDB_VERSION
            };
            let route = format!("/voyager-so/vork/releases/download/v{served_version}");
            let name = format!("vork-vdb-{served_version}-{PLATFORM}.tar.gz");
            let digest = if valid {
                Sha256::digest(&archive)
            } else {
                Sha256::digest(b"tampered")
            };
            let sums = format!("{digest:x}  {name}\n");
            let listener = TcpListener::bind("127.0.0.1:0")?;
            source.base = format!("http://{}{}", listener.local_addr()?, selected_url.path());
            listener.set_nonblocking(true)?;
            let payload = archive.clone();
            let server = std::thread::spawn(move || -> io::Result<()> {
                let deadline = Instant::now() + Duration::from_secs(10);
                for (asset, body) in [("SHA256SUMS", sums.as_bytes()), (&name, &payload)] {
                    let mut socket = loop {
                        match listener.accept() {
                            Ok((socket, _)) => break socket,
                            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                                if Instant::now() >= deadline {
                                    return Err(io::Error::new(
                                        io::ErrorKind::TimedOut,
                                        format!("no request for {asset}"),
                                    ));
                                }
                                std::thread::sleep(Duration::from_millis(10));
                            }
                            Err(error) => return Err(error),
                        }
                    };
                    socket.set_read_timeout(Some(Duration::from_secs(5)))?;
                    socket.set_write_timeout(Some(Duration::from_secs(5)))?;
                    let mut lines = BufReader::new(&socket).lines();
                    let request = lines.next().transpose()?.unwrap_or_default();
                    for line in lines {
                        if line?.is_empty() {
                            break;
                        }
                    }
                    if request != format!("GET {route}/{asset} HTTP/1.1") {
                        socket.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
                        return Err(io::Error::other(format!("unexpected request {request}")));
                    }
                    write!(
                        socket,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )?;
                    socket.write_all(body)?;
                }
                Ok(())
            });
            let expected = vdb_helper_path(&executable, &source_key(&source, version));
            let setup = setup_converter(&executable, Some(PLATFORM), |_| Ok((source, version)));
            server.join().unwrap()?;
            setup?;
            let result = vork_render::vdb_managed_helper(&executable);
            if valid {
                assert_eq!(result?, Some(expected.clone()));
                assert!(installed(&expected));
                let receipt_mode = fs::metadata(vdb_setup_state_path(&executable))?
                    .permissions()
                    .mode();
                let helper_mode = fs::metadata(&expected)?.permissions().mode();
                assert_eq!(receipt_mode & 0o777, 0o200 | (helper_mode & 0o444));
            } else {
                let error = result.unwrap_err();
                assert!(error.to_string().contains("SHA-256 mismatch"), "{error:#}");
                assert!(!expected.exists());
            }
        }
        Ok(())
    }

    #[test]
    fn source_switch_activates_only_the_verified_converter() -> Result<()> {
        let work = tempfile::tempdir()?;
        let runtime = work.path().canonicalize()?;
        let executable = runtime.join("vork");
        fs::write(&executable, [])?;
        let (mut standalone, pinned_version) = ComponentSource::select_vdb(&runtime, None, None)?;
        let standalone_files = runtime.join("standalone");
        fs::create_dir(&standalone_files)?;
        standalone.base = url::Url::from_directory_path(&standalone_files)
            .unwrap()
            .into();
        write_archive(&standalone_files, pinned_version, "openvdb-LICENSE")?;
        setup_converter(&executable, Some(PLATFORM), |_| {
            Ok((standalone, pinned_version))
        })?;
        let active = || vork_render::vdb_managed_helper(&executable);
        let pinned = active()?.unwrap();
        assert!(installed(&pinned));

        let files_a = runtime.join("mirror-a");
        let files_b = runtime.join("mirror-b");
        fs::create_dir(&files_a)?;
        fs::create_dir(&files_b)?;
        let mirror = |files: &Path| {
            let base = url::Url::from_directory_path(files).unwrap().into();
            ComponentSource::select_vdb(&runtime, Some(base), None)
        };
        write_archive(&files_a, VERSION, "mirror-a-LICENSE")?;
        setup_converter(&executable, Some(PLATFORM), |_| mirror(&files_a))?;
        let a = active()?.unwrap();
        assert_ne!(pinned, a);
        fs::remove_dir_all(&files_a)?;

        let lock = vdb_setup_state_path(&executable).with_extension("setup-lock");
        fs::remove_file(&lock)?;
        setup_converter(&executable, Some(PLATFORM), |_| mirror(&files_a))?;
        assert!(
            !lock.exists(),
            "reusing the active converter must be read-only"
        );
        {
            let _read_only = super::super::setup_component::ReadOnlyTreeGuard::apply(&runtime.join("vdb"))?;
            setup_converter(&executable, Some(PLATFORM), |_| mirror(&files_a))?;
            assert!(!lock.exists());
            assert_eq!(active()?, Some(a.clone()));
        }
        fs::create_dir(&lock)?;
        setup_converter(&executable, Some(PLATFORM), |_| mirror(&files_b))?;
        assert_eq!(active()?, Some(a.clone()));
        fs::remove_dir(&lock)?;

        // A missing checksum file and a downloaded archive with a bad checksum
        // both block managed conversion, leaving A intact for offline recovery.
        setup_converter(&executable, Some(PLATFORM), |_| mirror(&files_b))?;
        assert!(active().unwrap_err().to_string().contains("SHA256SUMS"));
        write_archive(&files_b, VERSION, "mirror-b-LICENSE")?;
        let name = format!("vork-vdb-{VERSION}-{PLATFORM}.tar.gz");
        fs::write(
            files_b.join("SHA256SUMS"),
            format!("{}  {name}\n", "0".repeat(64)),
        )?;
        setup_converter(&executable, Some(PLATFORM), |_| mirror(&files_b))?;
        assert!(
            active()
                .unwrap_err()
                .to_string()
                .contains("SHA-256 mismatch")
        );
        let (source_b, version) = mirror(&files_b)?;
        assert!(!vdb_helper_path(&executable, &source_key(&source_b, version)).exists());
        assert!(installed(&a));
        setup_converter(&executable, Some(PLATFORM), |_| mirror(&files_a))?;
        assert_eq!(active()?, Some(a));

        write_archive(&files_b, VERSION, "mirror-b-LICENSE")?;
        setup_converter(&executable, Some(PLATFORM), |_| mirror(&files_b))?;
        let b = active()?.unwrap();
        assert!(
            b.with_file_name("licenses")
                .join("mirror-b-LICENSE")
                .is_file()
        );
        fs::remove_dir_all(&files_b)?;
        setup_converter(&executable, Some(PLATFORM), |_| mirror(&files_b))?;
        assert_eq!(active()?, Some(b.clone()));

        // A new component version at the same URL gets its own installation.
        fs::create_dir(&files_b)?;
        let other_version = "99.0.0";
        write_archive(&files_b, other_version, "new-version-LICENSE")?;
        setup_converter(&executable, Some(PLATFORM), |_| {
            Ok((mirror(&files_b)?.0, other_version))
        })?;
        let newer = active()?.unwrap();
        assert_ne!(newer, b);
        assert!(fs::read_to_string(newer)?.ends_with("# new-version-LICENSE\n"));
        Ok(())
    }

    fn write_archive(source: &Path, version: &str, notice: &str) -> Result<()> {
        let archive = format!("vork-vdb-{version}-{PLATFORM}.tar.gz");
        let bytes = converter_archive(notice)?;
        fs::write(source.join(&archive), &bytes)?;
        fs::write(
            source.join("SHA256SUMS"),
            format!("{:x}  {archive}\n", Sha256::digest(&bytes)),
        )?;
        Ok(())
    }

    #[test]
    fn reinstall_repairs_damaged_helpers_with_intact_notices() -> Result<()> {
        let work = tempfile::tempdir()?;
        let source = work.path().join("release");
        fs::create_dir(&source)?;
        write_archive(&source, VERSION, "openvdb-LICENSE")?;
        let base = url::Url::from_directory_path(&source).unwrap();
        let helper = work.path().join("installed/vork-vdb");
        install(&helper, base.as_str(), VERSION, PLATFORM)?;
        assert!(installed(&helper));

        fs::write(&helper, [])?;
        assert!(!installed(&helper));
        install(&helper, base.as_str(), VERSION, PLATFORM)?;
        assert!(installed(&helper));

        // Preserve the size and runnable program while changing its digest.
        let mut altered = fs::read(&helper)?;
        let last_comment_byte = altered.len() - 2;
        altered[last_comment_byte] = b'X';
        fs::write(&helper, altered)?;
        check_launch(&helper)?;
        assert!(!installed(&helper));
        install(&helper, base.as_str(), VERSION, PLATFORM)?;
        assert!(installed(&helper));

        fs::set_permissions(&helper, fs::Permissions::from_mode(0o644))?;
        assert!(!installed(&helper));
        install(&helper, base.as_str(), VERSION, PLATFORM)?;
        assert!(installed(&helper));
        Ok(())
    }
}
