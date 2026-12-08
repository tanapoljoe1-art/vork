//! Package-built Metal IR shares the portable shader store. The GPU-specific
//! machine code still lives in the existing driver-keyed PSO cache.
use std::{collections::BTreeMap, io, path::{Path, PathBuf}, sync::OnceLock};

use wgpu::hal::metal;

const METAL_LIBRARY_SUFFIX: &str = ".metal-library-v1.entry.xz";

#[derive(serde::Deserialize)]
struct Catalogue {
    metal_compiler: Option<String>,
    files: BTreeMap<String, String>,
}

fn read_catalogue(shaders: &Path) -> io::Result<Option<Catalogue>> {
    let bytes = match std::fs::read(shaders.join("manifest.json")) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound && !shaders.try_exists()? => return Ok(None),
        Err(error) => return Err(error),
    };
    let catalogue: Catalogue = serde_json::from_slice(&bytes)?;
    let has_libraries = catalogue.files.keys().any(|name| name.ends_with(METAL_LIBRARY_SUFFIX));
    if has_libraries && catalogue.metal_compiler.as_deref().is_none_or(str::is_empty) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Metal libraries require a compiler identity"));
    }
    Ok(has_libraries.then_some(catalogue))
}

fn cached_catalogue<'a>(slot: &'a OnceLock<Option<Catalogue>>, shaders: &Path) -> anyhow::Result<Option<&'a Catalogue>> {
    crate::pipelines::try_init(slot, || Ok(read_catalogue(shaders)?)).map(Option::as_ref)
}

fn catalogue() -> Option<&'static Catalogue> {
    static CATALOGUE: OnceLock<Option<Catalogue>> = OnceLock::new();
    static WARNING: std::sync::Once = std::sync::Once::new();
    let shaders = crate::disk_cache::shipped_shaders()?;
    match cached_catalogue(&CATALOGUE, shaders) {
        Ok(catalogue) => catalogue,
        Err(error) => {
            WARNING.call_once(|| diagnostic!("warning: could not read packaged Metal shader manifest {}: {error}; compiling from source",
                shaders.join("manifest.json").display()));
            None
        }
    }
}

pub(crate) fn archive_identity() -> Option<blake3::Hash> {
    static IDENTITY: OnceLock<Option<blake3::Hash>> = OnceLock::new();
    let catalogue = catalogue()?;
    *IDENTITY.get_or_init(|| {
        let mut key = blake3::Hasher::new();
        key.update(b"metal-library-inputs-v1\0");
        let mut files = catalogue.files.iter().filter(|(name, _)| name.ends_with(METAL_LIBRARY_SUFFIX)).peekable();
        files.peek()?;
        for (name, digest) in files {
            key.update(name.as_bytes()).update(b"\0").update(digest.as_bytes()).update(b"\0");
        }
        Some(key.finalize())
    })
}

fn entry(store: &crate::disk_cache::Store, source: &str, safe_math: bool, compiler: &str) -> PathBuf {
    let mut key = blake3::Hasher::new();
    // v1 targets macOS 15 / Metal 3.2 and preserves invariant positions.
    key.update(compiler.as_bytes()).update(b"\0").update(&[u8::from(safe_math)]);
    key.update(source.as_bytes());
    store.path("metal-library", 1, key.finalize())
}

pub(crate) fn install() {
    metal::PACKAGED_LIBRARY.get_or_init(|| |source, safe_math| {
        let catalogue = catalogue()?;
        let store = crate::disk_cache::Store::host_paths();
        let path = entry(&store, source, safe_math, catalogue.metal_compiler.as_deref()?);
        let name = path.file_name()?.to_str()?;
        let digest = catalogue.files.get(&format!("{name}.xz"))?;
        let shaders = crate::disk_cache::shipped_shaders()?;
        Some(crate::disk_cache::read_packaged_metal_library(&store, &path, shaders, digest).ok_or(()))
    });
}

pub(crate) fn source_dir() -> Option<PathBuf> {
    std::env::var_os("VORK_PREPARE_METAL_SOURCES").map(PathBuf::from)
}

pub(crate) fn capture(directory: &Path, source: &str) -> std::io::Result<()> {
    let safe_math = metal::passthrough_safe_math(source);
    let mode = if safe_math { "safe" } else { "fast" };
    let compiler = std::env::var("VORK_PREPARE_METAL_COMPILER").map_err(std::io::Error::other)?;
    let target = entry(&crate::disk_cache::Store::host_paths(), source, safe_math, &compiler);
    // Independent preparation jobs can produce the same name and bytes. The
    // package compiler reads the staging directory after all jobs have joined.
    std::fs::write(directory.join(mode).join(target.file_name().unwrap()).with_extension("entry.metal"), source)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packaged_metal_manifest_distinguishes_missing_and_invalid() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let shaders = temp.path().join("shaders");
        assert!(read_catalogue(&shaders)?.is_none());
        std::fs::create_dir(&shaders)?;
        assert!(read_catalogue(&shaders).is_err());
        let slot = OnceLock::new();
        assert!(cached_catalogue(&slot, &shaders).is_err());
        let manifest = shaders.join("manifest.json");
        std::fs::write(&manifest, "{")?;
        assert!(read_catalogue(&shaders).is_err());
        std::fs::write(&manifest, r#"{"files":{"portable.entry.xz":"digest"}}"#)?;
        assert!(read_catalogue(&shaders)?.is_none());
        std::fs::write(&manifest, r#"{"files":{"hash.metal-library-v1.entry.xz":"digest"}}"#)?;
        assert!(read_catalogue(&shaders).is_err());
        std::fs::write(&manifest, r#"{"metal_compiler":"compiler","files":{"hash.metal-library-v1.entry.xz":"digest"}}"#)?;
        assert!(cached_catalogue(&slot, &shaders)?.is_some());
        Ok(())
    }
}
