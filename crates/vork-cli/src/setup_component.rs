//! Shared release transport, integrity and installation lock for optional components.
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{fs, io::Read, path::Path};

const VERSION: &str = env!("CARGO_PKG_VERSION");

pub(crate) fn download(agent: &ureq::Agent, base: &str, name: &str, limit: u64) -> Result<Vec<u8>> {
    let url = format!("{}/{name}", base.trim_end_matches('/'));
    let parsed = url::Url::parse(&url).context("invalid component download URL")?;
    if parsed.scheme() == "file" {
        let mut display_url = parsed.clone();
        display_url.set_query(None);
        display_url.set_fragment(None);
        let path = parsed
            .to_file_path()
            .map_err(|()| anyhow::anyhow!("invalid local release URL {display_url}"))?;
        let file = fs::File::open(path).with_context(|| format!("open {display_url}"))?;
        return read_download(file, display_url.as_str(), name, limit);
    }
    // A remote mirror can carry credentials anywhere in its base URL.
    let source = format!("{name} (mirror origin {})", parsed.origin().ascii_serialization());
    let mut response = match agent.get(&url).call() {
        Ok(response) => response,
        // Transport error strings can include request or redirect URLs.
        Err(ureq::Error::StatusCode(404)) => return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound, format!("{source} was not found (HTTP 404)")).into()),
        Err(ureq::Error::StatusCode(status)) => bail!("download {source}: HTTP {status}"),
        Err(ureq::Error::Timeout(stage)) => bail!("download {source}: timeout ({stage})"),
        Err(ureq::Error::Io(error)) => bail!("download {source}: {}", error.kind()),
        Err(ureq::Error::HostNotFound) => bail!("download {source}: host not found"),
        Err(_) => bail!("download {source}: HTTP request failed"),
    };
    read_download(
        response.body_mut().as_reader(),
        &source,
        name,
        limit,
    )
}

pub(crate) fn download_checksums(agent: &ureq::Agent, base: &str, version: &str) -> Result<String> {
    download(agent, base, "SHA256SUMS", vork_limits::MAX_SETUP_CHECKSUM_BYTES)
        .and_then(|bytes| String::from_utf8(bytes).map_err(Into::into))
        .with_context(|| format!("could not read SHA256SUMS for vork v{version}"))
}

fn read_download(reader: impl Read, url: &str, name: &str, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            let kind = error.kind();
            match ureq::Error::from(error) {
                ureq::Error::Timeout(stage) => anyhow::anyhow!("read {url}: timeout ({stage})"),
                _ => anyhow::anyhow!("read {url}: {kind}"),
            }
        })?;
    ensure!(
        bytes.len() as u64 <= limit,
        "{name} exceeds its download size limit of {limit} bytes"
    );
    Ok(bytes)
}

pub(crate) fn verify(sums: &str, name: &str, bytes: &[u8]) -> Result<()> {
    let mut matches = sums.lines().filter_map(|line| {
        let (digest, file) = line.split_once(char::is_whitespace)?;
        (file.trim_start().trim_start_matches('*') == name).then_some(digest)
    });
    let expected = matches
        .next()
        .with_context(|| format!("SHA256SUMS has no checksum for {name}"))?;
    ensure!(matches.next().is_none(), "duplicate checksum for {name}");
    ensure!(
        format!("{:x}", Sha256::digest(bytes)).eq_ignore_ascii_case(expected),
        "SHA-256 mismatch for {name}"
    );
    Ok(())
}

/// The release mirror URL from VORK_DOWNLOAD_BASE, which also accepts a directory.
pub(crate) fn mirror_base() -> Option<String> {
    std::env::var("VORK_DOWNLOAD_BASE")
        .ok()
        .filter(|base| !base.is_empty())
        .map(normalize_mirror_base)
}

fn normalize_mirror_base(base: String) -> String {
    let is_http_url = base.split_once("://").is_some_and(|(scheme, _)| {
        scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
    });
    if base.starts_with("file:") || is_http_url {
        return base;
    }
    // Resolve symlinks and parent components before URL parsing. Still form a URL
    // for a missing directory so download can report the missing release file.
    let absolute = fs::canonicalize(&base).or_else(|_| std::path::absolute(&base));
    absolute
        .ok()
        .and_then(|path| url::Url::from_directory_path(path).ok())
        .map_or(base, String::from)
}

pub(crate) fn published_release_base(repo: Option<&str>, version: &str) -> String {
    let repo = repo
        .filter(|repo| !repo.is_empty())
        .unwrap_or("voyager-so/vork");
    format!("https://github.com/{repo}/releases/download/v{version}")
}

/// Pipeline seeds continue to resolve through the release or its configured mirror.
pub(crate) fn release_base() -> String {
    mirror_base().unwrap_or_else(|| {
        published_release_base(std::env::var("VORK_REPO").ok().as_deref(), VERSION)
    })
}

pub(crate) fn lock_install(error_path: &Path) -> Result<fs::File> {
    let parent = error_path
        .parent()
        .context("find vork component directory")?;
    fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    // Keep the lock file in place so concurrent setup processes share it.
    let lock = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(error_path.with_extension("setup-lock"))
        .context("open component setup lock")?;
    lock.lock().context("lock component installation")?;
    Ok(lock)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        time::Duration,
    };

    #[test]
    fn plain_mirror_directories_can_be_downloaded_from() -> Result<()> {
        let working_dir = std::env::current_dir()?;
        let mirror = tempfile::Builder::new()
            .prefix("release mirror #1 %20 ")
            .tempdir_in(&working_dir)?;
        fs::write(mirror.path().join("SHA256SUMS"), b"checksums")?;
        let relative = mirror.path().strip_prefix(&working_dir)?;
        let file_url = url::Url::from_directory_path(mirror.path().canonicalize()?).unwrap();
        let agent = ureq::Agent::new_with_defaults();

        for path in [mirror.path(), relative] {
            let base = normalize_mirror_base(path.to_str().unwrap().into());
            assert_eq!(download(&agent, &base, "SHA256SUMS", 1024)?, b"checksums");
            assert_eq!(base, file_url.as_str());
        }
        let base = normalize_mirror_base(file_url.to_string());
        assert_eq!(download(&agent, &base, "SHA256SUMS", 1024)?, b"checksums");
        Ok(())
    }

    #[test]
    fn mirror_urls_are_preserved() {
        for base in [
            "file:///tmp/release%20mirror/",
            "https://example.com/releases/v0.9.0/",
            "HTTPS://example.com/releases/v0.9.0/",
            "http://example.com/releases/v0.9.0/",
        ] {
            assert_eq!(normalize_mirror_base(base.into()), base);
        }
    }

    #[test]
    fn release_checksums_name_the_download_limit() -> Result<()> {
        let mirror = tempfile::tempdir()?;
        let base = url::Url::from_directory_path(mirror.path())
            .expect("absolute temporary directory");
        let path = mirror.path().join("SHA256SUMS");
        let agent = ureq::Agent::new_with_defaults();
        let cap = vork_limits::MAX_SETUP_CHECKSUM_BYTES;
        let file = fs::File::create(path)?;
        file.set_len(cap)?;
        assert_eq!(download_checksums(&agent, base.as_str(), VERSION)?.len() as u64, cap);
        file.set_len(cap + 1)?;
        let message = format!("{:#}", download_checksums(&agent, base.as_str(), VERSION).unwrap_err());
        assert!(message.contains(&format!("SHA256SUMS exceeds its download size limit of {cap} bytes")), "{message}");
        Ok(())
    }

    #[test]
    fn stalled_body_reports_timeout() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let base = format!("http://{}", listener.local_addr()?);
        let (done, wait) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || -> std::io::Result<()> {
            let (mut socket, _) = listener.accept()?;
            socket.set_read_timeout(Some(Duration::from_secs(5)))?;
            for line in BufReader::new(&socket).lines() {
                if line?.is_empty() {
                    break;
                }
            }
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 128\r\n\r\na")?;
            let _ = wait.recv_timeout(Duration::from_secs(5));
            Ok(())
        });
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .timeout_recv_body(Some(Duration::from_millis(100)))
            .build()
            .into();
        let result = download(&agent, &base, "SHA256SUMS", 1024);
        drop(done);
        server.join().unwrap()?;
        let message = result.unwrap_err().to_string();
        assert!(message.contains("timeout"), "{message}");
        Ok(())
    }

    #[test]
    fn missing_checksums_identify_asset_origin_and_version() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let base = format!("http://{}", listener.local_addr()?);
        let server = std::thread::spawn(move || -> std::io::Result<()> {
            let (mut socket, _) = listener.accept()?;
            socket.set_read_timeout(Some(Duration::from_secs(5)))?;
            for line in BufReader::new(&socket).lines() {
                if line?.is_empty() {
                    break;
                }
            }
            socket.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
        });
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .timeout_global(Some(Duration::from_secs(5)))
            .build()
            .into();
        let message = format!(
            "{:#}",
            download_checksums(&agent, &format!("{base}/release/v1"), VERSION).unwrap_err()
        );
        assert!(message.contains(&format!("SHA256SUMS (mirror origin {base})")), "{message}");
        assert!(!message.contains(&format!("{base}/SHA256SUMS")), "{message}");
        assert!(message.contains("HTTP 404"), "{message}");
        assert!(message.contains(VERSION), "{message}");
        server.join().unwrap()?;
        Ok(())
    }
}
