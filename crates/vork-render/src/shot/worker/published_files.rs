//! Immutable copies of admitted assets for a failed edit. Each generation
//! shares unchanged files with its predecessor. Installations read from these copies.
use super::*;
use std::{collections::BTreeMap, sync::Arc};
use tempfile::{Builder, TempPath};

type Copies = BTreeMap<PathBuf, (FileVersion, Arc<TempPath>)>;

/// URI discovery and publication share each container's immutable bytes. The
/// receipt can adopt an earlier copy only with its normal file-generation proof.
pub(super) struct Capture<'a> {
    pub(super) assets: vork_inputs::Receipt,
    pub(super) previous: Option<&'a RevisionSources>,
    pub(super) containers: Copies,
}

impl<'a> Capture<'a> {
    pub(super) fn new(assets: vork_inputs::Receipt, previous: Option<&'a RevisionSources>) -> Self {
        Self { assets, previous, containers: Default::default() }
    }

    pub(super) fn inspect(&mut self, scene: &Scene, base: &Path, media: &crate::footage::Opened) -> Result<crate::InputSources> {
        crate::inspect_sources_with(scene, base, crate::InputIdentity::Reuse, media, |path| self.container(path))
    }

    fn container(&mut self, path: &Path) -> std::io::Result<std::fs::File> {
        use std::{fs::File, io};
        let key = std::path::absolute(path)?;
        let query = FileRead { path: path.to_owned(), held: None };
        if let Some(prior) = self.previous { self.assets.adopt_file(&prior.assets, &query); }
        let _scope = self.assets.enter();
        let mut captured = None;
        let version = vork_inputs::read_with(query, |_, signal| {
            let source;
            let (mut file, target) = if let Some(signal) = signal {
                (signal.file(), signal.target().to_owned())
            } else {
                let target = path.canonicalize()?;
                source = crate::source_file(path)?;
                (&source, target)
            };
            if !file.metadata()?.is_file() {
                return Err(io::Error::new(io::ErrorKind::InvalidInput,
                    format!("{} is not a regular file; restore a readable regular file or correct its path", path.display())));
            }
            let mut copy = crate::asset_revision::temporary_copy(path)?;
            io::copy(&mut file, copy.as_file_mut())?;
            let saved = Arc::new(copy.into_temp_path());
            let content = crate::asset_revision::content(&saved)?;
            captured = Some(saved);
            Ok(FileVersion { target, content, binding: None })
        })?;
        let prior = self.previous.and_then(|p| p.published.assets.get(&key));
        let saved = captured.or_else(|| self.containers.get(&key).or(prior)
            .filter(|(old, _)| old == &version).map(|(_, saved)| saved.clone()))
            .ok_or_else(|| io::Error::other(format!("missing captured container {}", path.display())))?;
        let file = File::open(&*saved)?;
        self.containers.insert(key, (version, saved));
        Ok(file)
    }
}


#[derive(Default)]
pub(super) struct PublishedFiles {
    pub(super) media: crate::footage::Opened,
    assets: Copies,
    containers: Arc<std::sync::Mutex<BTreeMap<PathBuf, Option<TempPath>>>>,
}

impl PublishedFiles {
    pub(super) fn live(media: &crate::footage::Opened) -> Self {
        Self { media: media.pins(), ..Default::default() }
    }

    pub(super) fn capture(files: &[(PathBuf, FileVersion)], previous: &Self, media: &crate::footage::Opened, mut containers: Copies) -> Result<Self> {
        let mut published = BTreeMap::new();
        let mut media = media.pins();
        media.files.publish();
        for (path, version) in files {
            // Held movies and sound files retain their authored spelling. The
            // rollback render receives this same map, including after a rename.
            if media.held(path)?.is_some() { continue; }
            let absolute = std::path::absolute(path)?;
            let saved = if let Some((_, copy)) = previous.assets.get(&absolute).filter(|(old, _)| old == version) {
                copy.clone()
            } else if let Some((_, copy)) = containers.remove(&absolute) {
                copy
            } else {
                crate::asset_revision::save(path, version)?
            };
            media.files.bind(path, Ok(saved.clone()))?;
            published.insert(absolute, (version.clone(), saved));
        }
        Ok(Self { media, assets: published, ..Default::default() })
    }

    pub(super) fn saved(&self, path: &Path) -> Result<Option<&Path>> {
        let path = std::path::absolute(path)?;
        Ok(self.assets.get(&path).map(|(_, copy)| copy.as_ref().as_ref()))
    }

    pub(super) fn query_scene(&self, scene: &Arc<Scene>, base: &Path, complete: bool) -> Result<Arc<Scene>> {
        self.relocated(scene, base, None, !complete && !scene.is_canvas())
    }

    pub(super) fn install_scene(&self, scene: &Arc<Scene>, base: &Path, files: Option<&[(PathBuf, FileVersion)]>) -> Result<Arc<Scene>> {
        // Canvas identity hashes the resolved scene. Relocate only its draw
        // inputs when admission proves that list complete.
        if files.is_none() && !scene.is_canvas() {
            // Worlds without a complete install closure still use live admission.
            return Ok(scene.clone());
        }
        self.relocated(scene, base, files.filter(|_| scene.is_canvas()), false)
    }

    pub(super) fn same_paths(self: &Arc<Self>, previous: &Arc<Self>) -> bool {
        fn containers_empty(containers: &std::sync::Mutex<BTreeMap<PathBuf, Option<TempPath>>>) -> bool {
            containers.lock().unwrap().is_empty()
        }
        Arc::ptr_eq(self, previous)
            || (self.assets.is_empty() && previous.assets.is_empty())
            || (self.assets.len() == previous.assets.len()
                && self.assets.iter().zip(&previous.assets).all(|(
                    (left_path, (left_version, left_copy)),
                    (right_path, (right_version, right_copy)),
                )| {
                    left_path == right_path && left_version == right_version && Arc::ptr_eq(left_copy, right_copy)
                })
                && (Arc::ptr_eq(&self.containers, &previous.containers)
                    || (containers_empty(&self.containers) && containers_empty(&previous.containers))))
    }

    pub(super) fn retain_install_containers(&mut self, previous: &Self) {
        self.containers.clone_from(&previous.containers);
    }

    /// Source modules use the compiler's original virtual paths. Other resources
    /// use private files. Rewrite glTF sidecar URIs before handing them to gltf.
    fn relocated(&self, scene: &Arc<Scene>, base: &Path, install_files: Option<&[(PathBuf, FileVersion)]>, query_buffers_only: bool) -> Result<Arc<Scene>> {
        if self.assets.is_empty() { return Ok(scene.clone()); }
        let mut scene = (**scene).clone();
        let included = |path: &Path| {
            install_files.is_none_or(|files| files.binary_search_by(|(file, _)| file.as_path().cmp(path)).is_ok())
        };
        let mut containers = self.containers.lock().unwrap();
        {
            let executable = std::env::current_exe()?.canonicalize()?;
            let (package, source) = crate::display_program::library_roots(&executable)?;
            for library in vork_scene::libraries::LIBRARIES {
                for data in library.images {
                    if let vork_scene::libraries::ProgramImage::File(relative) = data.image {
                        for root in std::iter::once(&package).chain(source.as_ref()) {
                            let path = root.join(relative);
                            if included(&path) && let Some((_, copy)) = self.assets.get(&path) {
                                scene.library_files.insert(path, copy.to_path_buf());
                            }
                        }
                    }
                }
            }
        }
        // Rewrite containers while the field still identifies the resource type.
        fn node_files<'a>(nodes: &'a mut [Node], files: &mut Vec<&'a mut String>) {
            for node in nodes {
                files.extend(node.animation.iter_mut().filter_map(|l| l.clip.as_mut()?.file.as_mut()));
                if let NodeKind::Asset { file, .. } = &mut node.kind {
                    if !crate::splats::is_file(&*file) { files.push(file); }
                }
                node_files(&mut node.children, files);
            }
        }
        let fields = scene.fields_mut();
        let mut files: Vec<_> = fields.animation.iter_mut().filter_map(|l| l.clip.as_mut()?.file.as_mut()).collect();
        node_files(&mut fields.nodes, &mut files);
        for file in files {
            let path = base.join(&*file);
            if crate::import::usd::is_file(&path) { continue; }
            if !included(&path) { continue; }
            let original = std::path::absolute(&path)?;
            let Some((_, copy)) = self.assets.get(&original) else { continue };
            if !containers.contains_key(&original) {
                containers.insert(original.clone(), self.container(&original, copy.as_ref(), query_buffers_only)?);
            }
            if let Some(container) = &containers[&original] {
                self.media.files.alias(container, &path);
                *file = container.to_str().context("revision resource path is not UTF-8")?.to_owned();
            }
        }
        // Image readers receive the binding with their Opened input. The scene
        // carries the author's spelling through checks, warnings and refusals.
        let images = std::mem::take(&mut scene.images);
        let programs = std::mem::take(&mut scene.programs);
        scene.map_resource_paths(|file| {
            let path = base.join(&*file);
            // USD resolves composition and textures against the authored layer names.
            if crate::import::usd::is_file(&path) { return Ok(()); }
            if included(&path) && let Some(copy) = self.saved(&path)? {
                *file = copy.to_str().context("revision resource path is not UTF-8")?.to_owned();
            }
            Ok(())
        })?;
        scene.images = images;
        scene.programs = programs;
        Ok(Arc::new(scene))
    }

    fn container(&self, original: &Path, saved: &Path, query_buffers_only: bool) -> Result<Option<TempPath>> {
        if crate::import::fbx::is_file(original) {
            // The captured FBX keeps its extension. Its reader resolves images
            // through this generation using their authored directory.
            return Ok(None);
        }
        let bytes = std::fs::read(saved)?;
        let mut glb = bytes.starts_with(b"glTF").then(|| gltf::binary::Glb::from_slice(&bytes)).transpose()?;
        let json = glb.as_ref().map_or(bytes.as_slice(), |container| container.json.as_ref());
        let mut doc: serde_json::Value = serde_json::from_slice(vork_scene::diagnostics::without_bom(json))?;
        let mut changed = false;
        let images = crate::import::ImageIndices::for_json(&doc);
        for table in ["buffers", "images"] {
            for (index, entry) in doc.get_mut(table).and_then(serde_json::Value::as_array_mut).into_iter().flatten().enumerate() {
                if table == "images" && images.slot(index).is_none() { continue; }
                let Some(uri) = entry["uri"].as_str().filter(|u| !u.starts_with("data:")) else { continue; };
                let directory = original.parent().context("glTF directory")?;
                let source = crate::import::external(uri, directory)?.context("external glTF sidecar requires a path")?;
                let binding = self.assets.get(&std::path::absolute(&source)?);
                // CPU world import reads glTF buffers. A missing optional glTF
                // image can leave this query with only a partial publication.
                if query_buffers_only && table == "images" && binding.is_none() { continue; }
                let (_, blob) = binding.with_context(|| format!("missing published glTF sidecar {}", source.display()))?;
                entry["uri"] = crate::import::file_uri(blob)?.into();
                changed = true;
            }
        }
        if !changed { return Ok(None); }
        let mut copy = Builder::new().prefix("vork-revision-").suffix(if glb.is_some() { ".glb" } else { ".gltf" }).tempfile()?;
        if let Some(glb) = &mut glb {
            glb.json = serde_json::to_vec(&doc)?.into();
            glb.to_writer(copy.as_file_mut())?;
        } else {
            serde_json::to_writer(copy.as_file_mut(), &doc)?;
        }
        Ok(Some(copy.into_temp_path()))
    }
}

#[cfg(test)]
mod publication_tests {
    use super::*;

    #[test]
    fn captured_ascii_fbx_uses_its_admitted_reader() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let original = dir.path().join("mesh.fbx");
        std::fs::write(&original, b"; FBX 7.4.0 project file\nFBXHeaderExtension: { FBXVersion: 7400 }\nObjects: { Model: 10,\"Model::Part\",\"Null\" { } }\nConnections: { C: \"OO\",10,0 }\n")?;
        let publication = PublishedFiles::default();
        publication.container(&original, &original, false)?;
        Ok(())
    }
    #[test]
    fn gltf_alternate_publication_relocates_only_admitted_uris() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let core = dir.path().join("core.png");
        std::fs::write(&core, b"core")?;
        let version = FileVersion::read(&core)?;
        let saved = crate::asset_revision::save(&core, &version)?;
        let mut publication = PublishedFiles::default();
        publication.assets.insert(core.clone(), (version, saved.clone()));
        let original = dir.path().join("source.gltf");
        std::fs::write(&original, br#"{"asset":{"version":"2.0"},"extensionsUsed":["EXT_texture_webp"],
            "images":[{"uri":"https://example.invalid/ignored.webp"},{"uri":"core.png"}],
            "textures":[{"source":1,"extensions":{"EXT_texture_webp":{"source":0}}}]}"#)?;
        let published = publication.container(&original, &original, false)?.unwrap();
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(published)?)?;
        assert_eq!(doc["textures"][0]["source"], 1);
        assert_eq!(doc["images"][1]["uri"], crate::import::file_uri(&saved)?);
        assert_eq!(doc["images"][0]["uri"], "https://example.invalid/ignored.webp");
        Ok(())
    }

    #[test]
    fn same_paths_matches_reused_asset_copies_and_retained_containers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let badge = dir.path().join("badge.png");
        std::fs::write(&badge, b"badge-v1")?;
        let version = FileVersion::read(&badge)?;
        let media = crate::footage::Opened::default();
        let files = [(badge.clone(), version.clone())];
        let first = Arc::new(PublishedFiles::capture(&files, &Default::default(), &media, Default::default())?);
        let second = Arc::new(PublishedFiles::capture(&files, &first, &media, Default::default())?);
        assert!(!Arc::ptr_eq(&first, &second));
        assert!(second.same_paths(&first));

        // A rewritten container requires container retention to keep the same paths.
        first.containers.lock().unwrap().insert(dir.path().join("mesh.gltf"), None);
        assert!(!second.same_paths(&first));
        let mut retained = PublishedFiles::capture(&files, &first, &media, Default::default())?;
        retained.retain_install_containers(&first);
        let retained = Arc::new(retained);
        assert!(retained.same_paths(&first));

        // A changed static asset writes a new private copy and invalidates path equality.
        std::fs::write(&badge, b"badge-v2")?;
        let changed = FileVersion::read(&badge)?;
        let updated = Arc::new(PublishedFiles::capture(&[(badge, changed)], &first, &media, Default::default())?);
        assert!(!updated.same_paths(&first));
        Ok(())
    }

}
