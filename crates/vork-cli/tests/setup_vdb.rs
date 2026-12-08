#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64"),
))]
#[test]
fn setup_reads_an_explicit_converter_mirror() -> anyhow::Result<()> {
    let work = tempfile::tempdir()?;
    let source = std::path::Path::new(env!("CARGO_BIN_EXE_vork"));
    let binary = work.path().join(source.file_name().unwrap());
    if std::fs::hard_link(source, &binary).is_err() {
        std::fs::copy(source, &binary)?;
    }
    let mirror = work.path().join("mirror");
    std::fs::create_dir(&mirror)?;
    let base = url::Url::from_directory_path(&mirror).unwrap();
    let output = std::process::Command::new(binary)
        .args(["setup", "--skip-warmup"])
        .env("VORK_DOWNLOAD_BASE", base.as_str())
        .env("VORK_CACHE_DIR", work.path().join("cache"))
        .env("VORK_NO_UPDATE_NOTIFIER", "1")
        .output()?;
    // An empty mirror must reach the component downloader before GPU setup.
    let stderr = String::from_utf8_lossy(&output.stderr);
    let sums = base.join("SHA256SUMS")?;
    assert!(
        stderr.contains(concat!(
            "OpenVDB converter setup failed: could not read SHA256SUMS for vork v",
            env!("CARGO_PKG_VERSION"),
        )),
        "{stderr}"
    );
    assert!(stderr.contains(&format!("open {sums}")), "{stderr}");
    Ok(())
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64"),
))]
#[test]
fn setup_diagnostics_and_receipt_redact_mirror_credentials() -> anyhow::Result<()> {
    use std::{
        fs,
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        path::Path,
        process::Command,
        time::{Duration, Instant},
    };

    const PATH_TOKEN: &str = "mirror-path-token";
    let work = tempfile::tempdir()?;
    let source = Path::new(env!("CARGO_BIN_EXE_vork"));
    let binary = work.path().join(source.file_name().unwrap());
    if fs::hard_link(source, &binary).is_err() {
        fs::copy(source, &binary)?;
    }
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let address = listener.local_addr()?;
    listener.set_nonblocking(true)?;
    let server = std::thread::spawn(move || -> std::io::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
                    let mut lines = BufReader::new(&stream).lines();
                    assert_eq!(
                        lines.next().transpose()?.as_deref(),
                        Some(format!("GET /{PATH_TOKEN}/SHA256SUMS HTTP/1.1").as_str())
                    );
                    for line in lines {
                        if line?.is_empty() {
                            break;
                        }
                    }
                    return stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
                Err(error)
                    if error.kind() == std::io::ErrorKind::WouldBlock
                        && Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(error) => return Err(error),
            }
        }
    });
    let output = Command::new(&binary)
        .args(["setup", "--skip-warmup"])
        .env(
            "VORK_DOWNLOAD_BASE",
            format!("http://mirror-user:mirror-pass@{address}/{PATH_TOKEN}"),
        )
        .env("VORK_GPU", "invalid-test-selection")
        .env("VORK_NO_UPDATE_NOTIFIER", "1")
        .env("NO_PROXY", "127.0.0.1")
        .env("no_proxy", "127.0.0.1")
        .output();
    server.join().unwrap()?;
    let output = output?;
    let progress = String::from_utf8(output.stdout)?;
    let warning = String::from_utf8(output.stderr)?;
    let receipt = fs::read_to_string(vork_render::vdb_setup_state_path(&binary))?;
    for text in [&progress, &warning, &receipt] {
        for secret in ["mirror-user", "mirror-pass", PATH_TOKEN] {
            assert!(!text.contains(secret), "mirror credential leaked");
        }
    }
    assert!(progress.contains("OpenVDB converter source: configured mirror"));
    for text in [&warning, &receipt] {
        assert!(
            text.contains(&format!(
                "SHA256SUMS (mirror origin http://{address}) was not found (HTTP 404)"
            )),
            "{text}"
        );
    }
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn failed_mirror_switch_blocks_managed_conversion_but_allows_override() -> anyhow::Result<()> {
    use std::{fs, path::Path, process::Command};

    let work = tempfile::tempdir()?;
    let root = work.path().canonicalize()?;
    let source = Path::new(env!("CARGO_BIN_EXE_vork"));
    let binary = root.join("vork");
    if fs::hard_link(source, &binary).is_err() {
        fs::copy(source, &binary)?;
    }
    fs::copy(
        source.with_file_name("vork-slang-filesystem"),
        root.join("vork-slang-filesystem"),
    )?;
    fs::create_dir(root.join("libraries"))?;
    std::os::unix::fs::symlink(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../libraries/std"),
        root.join("libraries/std"),
    )?;
    let mirror = root.join("mirror-a");
    fs::create_dir(&mirror)?;
    let encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    let mut tar = tar::Builder::new(encoder);
    for (name, bytes) in [
        (
            "vork-vdb",
            br#"#!/bin/sh
if [ "$1" = --version ]; then
    echo 'vork-vdb 1'
    exit 0
fi
printf '%s\n' "$2" > "$VORK_TEST_CONVERTER_SENTINEL"
echo 'sentinel converter invoked' >&2
exit 1
"#
            .as_slice(),
        ),
        (
            "dependencies.json",
            br#"{"components":[{"notices":["test-LICENSE"]}]}"#,
        ),
        ("licenses/test-LICENSE", b"fixture notice"),
    ] {
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        tar.append_data(&mut header, name, bytes)?;
    }
    let archive = tar.into_inner()?.finish()?;
    let name = concat!("vork-vdb-", env!("CARGO_PKG_VERSION"), "-linux-x64.tar.gz");
    let digest = <sha2::Sha256 as sha2::Digest>::digest(&archive);
    fs::write(mirror.join(name), archive)?;
    fs::write(mirror.join("SHA256SUMS"), format!("{digest:x}  {name}\n"))?;

    let sentinel = root.join("converter-invoked");
    let command = || {
        let mut command = Command::new(&binary);
        command
            .current_dir(&root)
            .env("VORK_GPU", "invalid-test-selection")
            .env("VORK_NO_UPDATE_NOTIFIER", "1")
            .env("VORK_CACHE_DIR", root.join("cache"))
            .env("VORK_TEST_CONVERTER_SENTINEL", &sentinel)
            .env_remove("VORK_VDB");
        command
    };
    let setup = |mirror: &Path| {
        command()
            .args(["setup", "--skip-warmup"])
            .env(
                "VORK_DOWNLOAD_BASE",
                url::Url::from_directory_path(mirror).unwrap().as_str(),
            )
            .output()
    };
    let output = setup(&mirror)?;
    let helper = vork_render::vdb_managed_helper(&binary)?.expect("mirror A installed");
    assert!(String::from_utf8_lossy(&output.stdout).contains("Installed OpenVDB converter"));

    fs::write(
        root.join("volume.vdb"),
        b"fixture passed to the sentinel helper",
    )?;
    let mut scene: serde_json::Value = serde_json::from_str(vork_scene::STARTER_SCENE)?;
    scene["buffers"]["test_density"] = serde_json::json!({
        "type": "f32", "file": "volume.vdb", "grid": "density"
    });
    fs::write(root.join("scene.json"), scene.to_string())?;
    let check = || {
        let mut command = command();
        command.args(["check", "scene.json", "--profile", "std/path"]);
        command
    };
    let assert_invoked = |output: std::process::Output| -> anyhow::Result<()> {
        assert!(!output.status.success(), "{output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("sentinel converter invoked"),
            "{output:?}"
        );
        assert_eq!(fs::read_to_string(&sentinel)?, "density\n");
        fs::remove_file(&sentinel)?;
        Ok(())
    };
    assert_invoked(check().output()?)?;

    let output = setup(&root.join("mirror-b"))?;
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("SHA256SUMS"),
        "{output:?}"
    );
    let output = check().output()?;
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        !output.status.success()
            && stderr.contains("OpenVDB converter unavailable")
            && stderr.contains("SHA256SUMS"),
        "{stderr}"
    );
    assert!(!sentinel.exists());
    assert_invoked(check().env("VORK_VDB", helper).output()?)?;
    Ok(())
}
