use std::{fs, path::Path};

/// Hash a whole source tree in deterministic path order.
pub(crate) fn hash_tree(path: &Path, hash: &mut blake3::Hasher) {
    hash_directory(Path::new(""), path, hash);
}

fn hash_directory(root: &Path, path: &Path, hash: &mut blake3::Hasher) {
    let mut entries: Vec<_> = fs::read_dir(root.join(path))
        .unwrap()
        .map(|e| path.join(e.unwrap().file_name()))
        .collect();
    entries.sort();
    for path in entries {
        if root.join(&path).is_dir() {
            hash_directory(root, &path, hash);
        } else {
            let name = path.to_string_lossy();
            let bytes = fs::read(root.join(&path)).unwrap();
            hash.update(&(name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(&bytes);
        }
    }
}

// Shared implementation of storage, sampled collider geometry, and ray hit tables.
const SHARED_EXECUTOR_FILES: &[&str] = &[
    "src/buffers.rs",
    "src/buffers_storage_planner.rs",
    "src/geometry_chain.rs",
    "src/geometry_stage_source.rs",
    "src/geometry.rs",
    "src/values.rs",
    "src/passes/deform.rs",
    "shaders/deform.slang",
    "src/buffers/triangles.rs",
    "src/targets.rs",
    "src/rt.rs",
    "src/object_abi.rs",
    "src/rigid_publication.rs",
];

pub(crate) fn hash_executor(root: &Path, hash: &mut blake3::Hasher) {
    hash_directory(root, Path::new("src/compute"), hash);
    for &file in SHARED_EXECUTOR_FILES {
        let bytes = fs::read(root.join(file)).unwrap();
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
}
