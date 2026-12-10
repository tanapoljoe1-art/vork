//! Component identities for independently delivered picture and sound.
use std::{collections::{BTreeMap, BTreeSet}, path::{Path, PathBuf}};
use anyhow::{Context, Result, ensure};
use vork_scene::Scene;
use crate::{identity::digest, programs::{self, session_inputs}};

struct ReferencedPrograms<'a> {
    /// Non-compute authored programs invoked by scene materials, views,
    /// compositors, or propagation: `(bare, materials)`.
    standard: BTreeMap<&'a str, (bool, Vec<&'a vork_scene::v2::Material>)>,
    /// Non-compute authored programs invoked as 2D canvas paints.
    paint: BTreeSet<&'a str>,
}

fn referenced_non_compute_programs(scene: &Scene) -> Result<ReferencedPrograms<'_>> {
    use vork_scene::v2::{Material, NameOr, Node, NodeKind, PaintInput};

    let mut material_names = BTreeSet::new();
    let mut inline_views = Vec::new();
    let mut record_view = |view: NameOr<Material>| match view {
        NameOr::Name(name) => { material_names.insert(name); }
        NameOr::Inline(material) => inline_views.push(material),
    };
    record_view(scene.view());
    for entry in scene.compositor() {
        material_names.insert(entry.material().clone());
    }
    for image in scene.images.values().filter(|image| image.render.is_some()) {
        for entry in image.compositor() {
            material_names.insert(entry.material().clone());
        }
    }
    fn visit_nodes(
        nodes: &[Node],
        materials: &mut BTreeSet<String>,
        inline_views: &mut Vec<Material>,
    ) {
        for node in nodes {
            if let Some(composition) = &node.composition {
                match composition.local_view() {
                    NameOr::Name(name) => { materials.insert(name); }
                    NameOr::Inline(material) => inline_views.push(material),
                }
                for entry in &composition.compositor {
                    materials.insert(entry.material().clone());
                }
            }
            match &node.kind {
                NodeKind::Mesh { materials: bindings, .. } => {
                    materials.extend(bindings.iter().cloned());
                }
                NodeKind::Asset { materials: bindings, nodes, .. } => {
                    materials.extend(vork_scene::AssetNodeOverrides::material_names(bindings, nodes).cloned());
                }
                NodeKind::Camera { material: Some(material), .. } => {
                    materials.insert(material.clone());
                }
                NodeKind::Light { material, medium, .. } => {
                    materials.extend(material.iter().chain(medium).cloned());
                }
                _ => {}
            }
            visit_nodes(&node.children, materials, inline_views);
        }
    }
    visit_nodes(&scene.nodes, &mut material_names, &mut inline_views);

    let mut standard: BTreeMap<&str, (bool, Vec<&Material>)> = BTreeMap::new();
    if let Some(propagation) = &scene.propagation
        && let Some((name, program)) = scene.programs.get_key_value(&propagation.program)
        && !program.is_compute()
    {
        standard.entry(name.as_str()).or_default().0 = true;
    }
    for name in &material_names {
        let Some(material) = scene.materials.get(name) else { continue };
        let Some((program_name, program)) = scene.programs.get_key_value(&material.program) else { continue };
        if program.is_compute() { continue; }
        standard.entry(program_name.as_str()).or_default().1.push(material);
    }
    for material in &inline_views {
        let Some((program_name, program)) = scene.programs.get_key_value(&material.program) else { continue };
        if program.is_compute() { continue; }
        standard.entry(program_name.as_str()).or_default().0 = true;
    }

    let reads = scene.paint_reads();
    reads.check()?;
    let mut paint = BTreeSet::new();
    for read in reads.all() {
        if let PaintInput::Material(name) = &read.input
            && let Some(material) = scene.materials.get(name)
            && let Some((program_name, program)) = scene.programs.get_key_value(&material.program)
            && !program.is_compute()
        {
            paint.insert(program_name.as_str());
        }
    }

    Ok(ReferencedPrograms { standard, paint })
}

/// Resolve imports on the CPU with the same compiler receipts as installation.
/// Only programs that the scene invokes are resolved; unreferenced entries in
/// `scene.programs` (such as simulation callback templates left in a playback
/// scene) are skipped, matching `vork check` and single-frame rendering.
pub(super) fn resolve_programs(scene: &Scene, base: &Path, inputs: &session_inputs::Capture) -> Result<()> {
    if scene.programs.is_empty() { return Ok(()); }
    let store = crate::disk_cache::Store::host();
    let compiler = vork_slang::Compiler::discover();
    let abi = programs::abi();
    for (name, program) in scene.programs.iter().filter(|(_, program)| program.is_compute()) {
        let mut headers = BTreeSet::new();
        for material in scene.materials.values().filter(|m| &m.program == name) {
            headers.insert(crate::compute::stage_declarations(scene, material)?);
        }
        if headers.is_empty() { headers.insert(String::new()); }
        let (source, origin) = programs::program_source(base, name, program)?;
        for header in headers {
            let receipt = programs::bound_program_identity(&store, &compiler, &abi, &source, &origin, &header)
                .with_context(|| format!("resolve inputs for program {name:?}"))?;
            inputs.lock().unwrap().record(&receipt)?;
        }
    }
    let referenced = referenced_non_compute_programs(scene)?;
    for (name, (bare, materials)) in referenced.standard {
        let mut units = BTreeSet::new();
        if bare {
            let (source, origin) = programs::material_source(scene, base, name)?;
            units.insert((source, origin, String::new()));
        }
        for material in materials {
            let surface = programs::SurfaceSource::material(material);
            let (source, origin) = surface.source(scene, base)?;
            let header = surface.buffer_header(scene)?;
            units.insert((source, origin, header));
        }
        for (source, origin, header) in units {
            let receipt = programs::bound_program_identity(&store, &compiler, &abi, &source, &origin, &header)
                .with_context(|| format!("resolve inputs for program {name:?}"))?;
            inputs.lock().unwrap().record(&receipt)?;
        }
    }
    if !referenced.paint.is_empty() {
        let paint_compiler = compiler.for_paint();
        for name in referenced.paint {
            let (source, origin) = programs::material_source(scene, base, name)?;
            let receipt = programs::bound_program_identity(&store, &paint_compiler, &abi, &source, &origin, "")
                .with_context(|| format!("resolve inputs for program {name:?}"))?;
            inputs.lock().unwrap().record(&receipt)?;
        }
    }
    Ok(())
}

/// Publish a proof only when admission can enumerate and read all inputs.
/// Relative source names keep copies staged in different worker directories
/// comparable. The cache's canonical target paths serve local reuse only.
pub(super) fn picture(
    scene: &Scene,
    base: &Path,
    files: BTreeSet<PathBuf>,
    profile: &vork_scene::Profile,
    build_version: Option<&str>,
    inputs: &session_inputs::Capture,
    opened: &crate::footage::Opened,
    suppress_camera_cuts: bool,
) -> Result<String> {
    let capture = scene.export_snapshot.as_ref().context("scene replay inputs were not admitted")?;
    for (name, buffer) in &scene.buffers {
        if buffer.grid.is_some() {
            crate::vdb::Grid::captured(scene, name, base)?;
        } else if let Some(file) = &buffer.file {
            let path = std::path::absolute(base.join(file))?;
            ensure!(capture.files.contains_key(&path) && (capture.numeric.contains_key(name) || scene.generated_buffer_words.contains_key(name)),
                "numeric buffer {name:?} was not captured at export admission");
        }
    }
    let base = std::path::absolute(if base.as_os_str().is_empty() { Path::new(".") } else { base })?;
    let executable = std::env::current_exe()?.canonicalize()?;
    let (package, source) = crate::display_program::library_roots(&executable)?;
    let library = package.join("libraries");
    let source_library = source.map(|root| root.join("libraries"));
    let key = |path: &Path, content: blake3::Hash| -> Result<_> {
        let path = std::path::absolute(path)?;
        let library_relative = path.strip_prefix(&library).ok()
            .or_else(|| path.strip_prefix(source_library.as_ref()?).ok());
        let (scope, key) = if let Some(relative) = library_relative {
            ("library", relative)
        } else if let Ok(relative) = path.strip_prefix(&base) {
            ("scene", relative)
        } else {
            ("absolute", path.as_path())
        };
        Ok((scope, key.to_str().with_context(|| format!("input path {key:?} is not UTF-8"))?.to_owned(),
            content.to_hex().to_string()))
    };
    let mut assets = Vec::with_capacity(files.len());
    for path in files {
        let file = capture.files.get(&std::path::absolute(&path)?)
            .with_context(|| format!("input {} was not captured at export admission", path.display()))?;
        if !file.whole_asset { continue; }
        let content = blake3::Hash::from_bytes(file.digest);
        assets.push(key(&path, content)?);
    }
    for (path, content) in capture.inputs.asset_digests() { assets.push(key(&path, content)?); }
    assets.sort_unstable();
    assets.dedup();
    let mut programs = inputs.lock().unwrap().seal_sources()
        .map(|(path, content)| key(path, content)).collect::<Result<Vec<_>>>()?;
    programs.sort_unstable();
    let mut decoded_grids = Vec::new();
    for (path, file) in &capture.files {
        for ((name, width), grid) in &file.grids {
            decoded_grids.push((key(path, blake3::Hash::from_bytes(grid.digest))?, name.as_str(), *width));
        }
    }
    decoded_grids.sort_unstable();

    let projected = crate::audio::has_audio(&scene.nodes)
        .then(|| picture_scene(scene, &base))
        .transpose()?;
    let picture = projected.as_ref().unwrap_or(scene);

    // The normalized scene carries the fixed clock, seed, ordered passes,
    // bindings, initial data and animation. Bundled dispatch roles are lost
    // during serialization but affect how the scheduler samples endpoints.
    let replay = scene.simulation.as_ref().map(|_| -> Result<_> {
        let roles = scene.programs.iter().filter_map(|(name, program)|
            program.bundled_compute.as_ref().map(|role| (name, role))).collect::<Vec<_>>();
        let columns = scene.generated_buffer_words.iter()
            .filter(|(name, _)| picture.buffers.contains_key(*name))
            .map(|(name, words)|
            (name, blake3::hash(bytemuck::cast_slice(words.as_slice())).to_hex().to_string()))
            .collect::<Vec<_>>();
        let compiler = vork_slang::Compiler::discover().version()
            .context("capture simulation compiler identity")?;
        Ok((roles, columns, compiler, vork_slang::ABI_VERSION, env!("VORK_REPLAY_BUILD_ID")))
    }).transpose()?;
    let numeric: Vec<_> = capture.numeric.iter()
        .filter(|(name, _)| picture.buffers.contains_key(*name))
        .map(|(name, words)| {
            let mut hash = blake3::Hasher::new();
            for word in words.iter() { hash.update(&word.to_le_bytes()); }
            (name, hash.finalize().to_hex().to_string())
        }).collect();
    let fallback = scene.render.settings.fallback;
    // Snapshot the picture byte set before opening any audio used solely to infer
    // a clock. The length is the clock input; remixing samples preserves it.
    let clock_lengths = crate::animation::Plan::export_clock_lengths(scene, &base, opened)?;
    let identity = digest(&(
        "vork-export-picture-v3",
        picture,
        clock_lengths,
        assets,
        (programs, replay, decoded_grids, numeric),
        (&profile.blocks.primary, &profile.blocks.secondary, &profile.blocks.sampling, &profile.blocks.reconstruct, &profile.blocks.shading),
        (scene.render.settings.explicit_denoise, scene.render.settings.approximate_field_boundaries, suppress_camera_cuts),
        (fallback.map(|f| f.keep_samples), fallback.map(|f| f.samples), scene.render.settings.studio_clay),
        env!("VORK_EXPORT_BUILD_ID"),
        env!("CARGO_PKG_VERSION"),
        env!("VORK_BUILD_PROFILE"),
        option_env!("VORK_NATIVE_FOOTAGE_READER"),
        build_version,
    ))?;
    Ok(format!("v3:picture:{identity}"))
}

// Keep node topology and shared time controls. Gain keys can extend a
// looping layer's domain, so retain their times and interpolation in that case.
fn picture_scene(scene: &Scene, base: &Path) -> Result<Scene> {
    use vork_scene::v2::{Keys, Node, NodeKind, Track};

    fn gain(track: &Track) -> bool {
        matches!(track.path.as_slice(), [.., audio, gain] if audio == "audio" && gain == "gain")
    }
    fn keep(tracks: &Option<Vec<Track>>) -> bool {
        !tracks.as_ref().is_some_and(|tracks| !tracks.is_empty() && tracks.iter().all(gain))
    }
    fn mask(scene: &Scene, base: &Path, tracks: &mut Option<Vec<Track>>, looping: bool) -> Result<()> {
        let Some(tracks) = tracks else { return Ok(()) };
        if !looping {
            tracks.retain(|track| !gain(track));
            return Ok(());
        }
        for track in tracks.iter_mut().filter(|track| gain(track)) {
            match &mut track.keys {
                Keys::Inline(keys) => {
                    for key in keys {
                        for value in &mut key[1..] { *value = 0.into(); }
                    }
                }
                Keys::Buffers { times, .. } => {
                    let (times, width) = crate::animation::numeric_buffer(scene, times, base, None)?;
                    ensure!(width == 1, "time buffer must be scalar");
                    // Only the endpoints of this gain curve can affect pictures.
                    let (first, rest) = times.split_first().context("time buffer must not be empty")?;
                    track.keys = Keys::Inline(std::iter::once(first).chain(rest.last())
                        .map(|&time| vec![time.into(), 0.into()]).collect());
                }
            }
        }
        Ok(())
    }
    fn visit(scene: &Scene, base: &Path, nodes: &mut [Node], keep_buffers: &mut BTreeSet<String>) -> Result<()> {
        for node in nodes {
            node.audio = None;
            node.animation.retain(|layer| keep(&layer.tracks));
            for layer in &mut node.animation {
                mask(scene, base, &mut layer.tracks, layer.looping)?;
            }
            if let NodeKind::Mesh { instances, skin, .. } = &node.kind {
                if let Some(instances) = instances {
                    keep_buffers.extend(instances.take_columns().map(|(_, name)| name).chain(&instances.count).cloned());
                }
                if let Some(skin) = skin {
                    keep_buffers.insert(skin.inverse_bind_matrices.clone());
                }
            }
            visit(scene, base, &mut node.children, keep_buffers)?;
        }
        Ok(())
    }
    let mut projected = scene.clone();
    let mut keep_buffers = BTreeSet::new();
    visit(scene, base, &mut projected.nodes, &mut keep_buffers)?;
    projected.animation.retain(|layer| keep(&layer.tracks));
    for layer in &mut projected.animation {
        mask(scene, base, &mut layer.tracks, layer.looping)?;
    }

    // A column removed from animation may still feed another picture stage.
    keep_buffers.extend(animation_buffers(&projected).into_iter().map(str::to_owned));
    for geometry in scene.geometry.values() {
        keep_buffers.extend(geometry.take_columns().map(|(_, name)| name)
            .chain(&geometry.indices).chain(&geometry.curve_vertex_counts).chain(&geometry.count)
            .chain(geometry.status.iter().map(|status| &status.buffer))
            .chain(geometry.morphs.values().flat_map(|morph| std::iter::once(&morph.POSITION).chain(&morph.NORMAL)))
            .cloned());
    }
    for material in scene.materials.values() {
        keep_buffers.extend(material.inputs.values().filter_map(|input| match input {
            vork_scene::v2::Input::Buffer(binding) => Some(binding.buffer.clone()),
            vork_scene::v2::Input::Grid(binding) => Some(binding.grid.clone()),
            _ => None,
        }));
    }
    if let Some(simulation) = &scene.simulation {
        keep_buffers.extend(simulation.state.iter().cloned());
    }
    let animation = animation_buffers(scene);
    projected.buffers.retain(|name, _| !animation.contains(name.as_str()) || keep_buffers.contains(name));
    Ok(projected)
}

#[cfg(test)]
fn identify(
    scene: &Scene, base: &Path, files: BTreeSet<PathBuf>, profile: &vork_scene::Profile,
    build_version: Option<&str>, inputs: &session_inputs::Capture,
) -> Result<String> {
    picture(scene, base, files, profile, build_version, inputs, &Default::default(), false)
}

/// The mix compiler resolves the authored tracks, including clocks that rely on
/// a track's buffered keys and time endpoints shared by a looping layer.
fn animation_buffers(scene: &Scene) -> BTreeSet<&str> {
    use vork_scene::v2::{Keys, Node, PartitionSpan, Track};
    fn layer<'a>(names: &mut BTreeSet<&'a str>, tracks: &'a Option<Vec<Track>>, span: &'a PartitionSpan) {
        names.extend(span.buffers.iter().map(String::as_str));
        for track in tracks.iter().flatten() {
            if let Keys::Buffers { times, values } = &track.keys {
                names.extend([times.as_str(), values.as_str()]);
            }
        }
    }
    fn visit<'a>(nodes: &'a [Node], names: &mut BTreeSet<&'a str>) {
        for node in nodes {
            for owned in &node.animation { layer(names, &owned.tracks, &owned.partition_span); }
            visit(&node.children, names);
        }
    }
    let mut names = BTreeSet::new();
    for global in &scene.animation { layer(&mut names, &global.tracks, &global.partition_span); }
    visit(&scene.nodes, &mut names);
    names
}

/// A sound decoder can need the same backing as a numeric view. Pin it
/// before capturing the view, without making it a whole-file picture input.
pub(crate) fn pin_shared_sound(scene: &Scene, base: &Path, inputs: &vork_inputs::ExportBytes) -> Result<()> {
    if !crate::audio::may_have_audio(scene) { return Ok(()); }
    let buffer_paths = scene.buffers.values().filter_map(|buffer| buffer.file.as_ref())
        .map(|file| std::path::absolute(base.join(file))).collect::<std::io::Result<BTreeSet<_>>>()?;
    if buffer_paths.is_empty() { return Ok(()); }
    let media = scene.nodes.iter().flat_map(|node| scene.audio_sources(node))
        .chain(scene.images.values().filter_map(|image| image.file.as_ref())
            .filter(|file| crate::footage::is_media(Path::new(file))).cloned());
    for file in media {
        let path = std::path::absolute(base.join(file))?;
        if buffer_paths.contains(&path) && !inputs.uses_whole_asset(&path) {
            inputs.pin_private_file(&path).with_context(|| format!("capture shared audio input {}", path.display()))?;
        }
    }
    Ok(())
}

/// WAV needs the same animation views as movie sound, without admitting
/// unrelated picture buffers, programs or textures.
pub(super) fn capture_sound(scene: &mut std::sync::Arc<Scene>, base: &Path, inputs: &vork_inputs::ExportBytes) -> Result<()> {
    let mut projected = scene.as_ref().clone();
    let names = animation_buffers(scene);
    projected.buffers.retain(|name, _| names.contains(name.as_str()));
    let mut projected = std::sync::Arc::new(projected);
    crate::capture_export_inputs(&mut projected, base, inputs, &Default::default())?;
    std::sync::Arc::make_mut(scene).export_snapshot = projected.export_snapshot.clone();
    Ok(())
}

pub(super) fn sound<T>(
    scene: &Scene, base: &Path, build_version: Option<&str>, render: impl FnOnce() -> Result<T>,
) -> Result<(T, String)> {
    use vork_scene::v2::Node;
    use crate::sha256::Sha256;
    fn buses(nodes: &[Node], parent: Option<usize>, out: &mut Vec<serde_json::Value>) {
        for node in nodes {
            let address = out.len();
            out.push(serde_json::json!([node.name, parent, node.active, node.time, node.audio, node.animation]));
            buses(&node.children, Some(address), out);
        }
    }
    let bytes = scene.export_snapshot.as_ref().context("audio inputs were not admitted")?;
    let base = std::path::absolute(if base.as_os_str().is_empty() { Path::new(".") } else { base })?;
    let (result, paths) = vork_inputs::observe_assets(render);
    let result = result?;
    let assets = paths.iter().map(|path| {
        let name = path.strip_prefix(&base).unwrap_or(path);
        let hash = bytes.inputs.digest(path)?;
        Ok((name.to_str().context("audio input path is not UTF-8")?, hash.to_hex().to_string()))
    }).collect::<Result<Vec<_>>>()?;
    let mut assets = assets;
    assets.sort_unstable();
    let mut nodes = Vec::new();
    buses(&scene.nodes, None, &mut nodes);
    // Soundtracks follow movie bindings, including animated paints and text
    // layout. Preserve those authored inputs when the mix can read movies.
    let movies = scene.images.values().any(|image| image.file.as_ref().is_some_and(|file| {
        let path = Path::new(file);
        crate::footage::is_media(path) && !crate::footage::is_sequence(path)
    }));
    let movie_bindings = movies.then(|| {
        let reads: Vec<_> = scene.composite_reads.iter()
            .map(|(name, reads)| (name, reads.previous, &reads.channels)).collect();
        (&scene.nodes, &scene.composition, &scene.images, &scene.materials, scene.render.resolution, reads)
    });
    let numeric = animation_buffers(scene).into_iter().map(|name| {
        let data = crate::buffers::AttributeData::decode_for_scene(scene, name, &base)?;
        let mut hash = Sha256::new();
        for word in data.words.iter() { hash.update(word.to_le_bytes()); }
        Ok((name, data.element_type, format!("{:x}", hash.finalize())))
    }).collect::<Result<Vec<_>>>()?;
    let id = digest(&(
        "vork-export-audio-v3", (scene.render.fps, &scene.render.duration, &scene.render.root),
        nodes, &scene.animation, numeric, movie_bindings, assets,
        env!("VORK_EXPORT_BUILD_ID"), build_version,
    ))?;
    Ok((result, format!("v3:audio:{id}")))
}

#[derive(Clone)]
pub(crate) struct Identity {
    pub picture: Option<String>,
    pub audio: Option<String>,
}

/// Called after finalization (including mux), while this run owns the destination.
pub(crate) fn record(meta: &mut serde_json::Value, identity: &Identity, path: &Path) -> Result<()> {
    use crate::sha256::Sha256;
    let mut hash = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut hash)?;
    meta["payload_sha256"] = format!("{:x}", hash.finalize()).into();
    let combined = match (&identity.picture, &identity.audio) {
        (Some(picture), Some(audio)) => {
            let hash = Sha256::digest(format!("vork-export-av-v3\n{picture}\n{audio}"));
            format!("v3:av:{hash:x}")
        }
        (Some(component), None) | (None, Some(component)) => component.clone(),
        (None, None) => anyhow::bail!("export identity has no components"),
    };
    if let Some(picture) = &identity.picture { meta["picture_identity"] = picture.as_str().into(); }
    if let Some(audio) = &identity.audio { meta["audio_identity"] = audio.as_str().into(); }
    meta["export_identity"] = combined.into();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaced_grid_keeps_the_density_certified_at_admission() -> Result<()> {
        check_replaced_grid(true)
    }

    #[test]
    fn replaced_grid_keeps_numeric_views_certified_without_simulation() -> Result<()> {
        check_replaced_grid(false)
    }

    fn check_replaced_grid(simulation: bool) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let path = base.join("density.nvdb");
        let mut bytes = include_bytes!("../../tests/fixtures/grid-density.nvdb").to_vec();
        std::fs::write(&path, &bytes)?;
        let mut authored = serde_json::json!({
            "version": 2,
            "buffers": {
                "density": {"type":"f32","file":"density.nvdb","grid":"density"},
                "density_word": {"type":"f32","file":"./density.nvdb","offset":820,"count":1},
                "state": {"type":"u32","data":[0]}
            },
            "programs": {"tick":{"source":"struct Inputs {}; void compute(ComputeContext ctx, Inputs i) { state_store(ctx.id.x, state_load(ctx.id.x)); }",
                "schedule":"simulation","dispatch":1}},
            "materials":{"tick":{"program":"tick","inputs":{"state":{"buffer":"state"}}}},
            "simulation":{"t0":0,"dt":"1/32","seed":7,"state":["state"],"init":["tick"],"steps":["tick"]},
            "nodes":[{"type":"camera","name":"camera","translation":[0,0,3]}]
        });
        if !simulation {
            for field in ["simulation", "programs", "materials"] {
                authored.as_object_mut().unwrap().remove(field);
            }
        }
        let scene: Scene = vork_scene::v2::from_test_value(authored)?;
        let ordinary = std::sync::Arc::new(scene);
        let mut opened = crate::footage::Opened::default();
        opened.files.export = Some(Default::default());
        let (admitted, files) = crate::admit_scene(ordinary.clone(), &base.join("scene.json"),
            None::<crate::shot::SceneEdit>, crate::InputIdentity::Export, &opened, crate::validate)?;
        let profile = vork_scene::Profile::load("std/path")?;
        let files = files.context("complete export closure")?;
        let inputs = Default::default();
        resolve_programs(&admitted, base, &inputs)?;
        let proof = || identify(&admitted, base, files.clone(), &profile, None, &inputs);
        let original_proof = proof()?;
        // The fixture's single active root tile stores 0.2. Replace its density.
        bytes[820..824].copy_from_slice(&0.8f32.to_le_bytes());
        let replacement = base.join("next.nvdb");
        std::fs::write(&replacement, bytes)?;
        std::fs::rename(replacement, &path)?;
        let worker_scene = Scene::clone(&admitted);
        let decoded = std::thread::scope(|scope| {
            vork_scene::scene_thread().spawn_scoped(scope, || {
                crate::buffers::SceneBuffers::decode(&worker_scene, base)
            }).map(|worker| worker.join().expect("decode worker panicked"))
        })??;
        assert!((decoded.grids["density"].range.1 - 0.2).abs() < 1e-6,
            "installed density changed under {original_proof}: {:?}", decoded.grids["density"].range);
        let numeric_density = |decoded: &crate::buffers::SceneBuffers| {
            f32::from_bits(decoded.data["density_word"].words[0])
        };
        assert!((numeric_density(&decoded) - 0.2).abs() < 1e-6,
            "installed numeric density changed under {original_proof}: {}", numeric_density(&decoded));
        assert_eq!(proof()?, original_proof);
        let mut incomplete = Scene::clone(&admitted);
        incomplete.export_snapshot = Some(Default::default());
        let error = crate::buffers::SceneBuffers::decode(&incomplete, base)
            .err().context("incomplete export capture decoded from disk")?;
        assert!(error.to_string().contains("sparse grid buffer \"density\" was not captured"));
        assert!(identify(&incomplete, base, files.clone(), &profile, None, &inputs).is_err());
        let decoded = crate::buffers::SceneBuffers::decode(&ordinary, base)?;
        assert!((decoded.grids["density"].range.1 - 0.8).abs() < 1e-6);
        assert!((numeric_density(&decoded) - 0.8).abs() < 1e-6);
        let mut fresh = ordinary;
        crate::capture_export_inputs(&mut fresh, base, &Default::default(), &Default::default())?;
        let fresh_proof = identify(&fresh, base, files, &profile, None, &inputs)?;
        assert_ne!(fresh_proof, original_proof);
        let decoded = crate::buffers::SceneBuffers::decode(&fresh, base)?;
        assert!((decoded.grids["density"].range.1 - 0.8).abs() < 1e-6);
        assert!((numeric_density(&decoded) - 0.8).abs() < 1e-6);
        Ok(())
    }

    /// A glTF binary holding a two-triangle floor at height `y`: positions,
    /// then u32 indices, in its BIN chunk. Returns the bytes and the two
    /// views' byte offsets.
    fn floor_glb(y: f32) -> (Vec<u8>, usize, usize) {
        let positions: [[f32; 3]; 4] = [[-1., y, -1.], [-1., y, 1.], [1., y, 1.], [1., y, -1.]];
        let mut bin: Vec<u8> = positions.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        bin.extend([0u32, 1, 2, 0, 2, 3].iter().flat_map(|v| v.to_le_bytes()));
        let mut json = serde_json::json!({"asset":{"version":"2.0"},"buffers":[{"byteLength":bin.len()}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":24}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[-1,y,-1],"max":[1,y,1]},
                {"bufferView":1,"componentType":5125,"count":6,"type":"SCALAR"}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})
            .to_string().into_bytes();
        while json.len() % 4 != 0 { json.push(b' '); }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut glb = Vec::new();
        for word in [0x4654_6c67u32, 2, total as u32, json.len() as u32, 0x4e4f_534a] { glb.extend(word.to_le_bytes()); }
        glb.extend(&json);
        for word in [bin.len() as u32, 0x004e_4942] { glb.extend(word.to_le_bytes()); }
        let positions = glb.len();
        glb.extend(&bin);
        (glb, positions, positions + 48)
    }

    /// The rigid solver's fixed collider reads its triangles from a glTF
    /// file. An identified export admits the solver from the words it
    /// captured: replacing the file afterwards changes neither what
    /// installation admits nor what it uploads, while a fresh load of the
    /// replaced file refuses the stale expansion.
    #[test]
    fn replaced_collider_file_keeps_the_admitted_solver() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let path = base.join("floor.glb");
        let (glb, positions, indices) = floor_glb(0.);
        std::fs::write(&path, &glb)?;
        let file = path.to_str().context("utf-8 temp path")?;
        let authored = serde_json::json!({"version":2,
            "buffers":{"floor_position":{"type":"vec3","file":file,"offset":positions,"count":4},
                "floor_index":{"type":"u32","file":file,"offset":indices,"count":6}},
            "geometry":{"floor":{"attributes":{"POSITION":"floor_position"},"indices":"floor_index"},
                "box":{"attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}},
            "nodes":[{"type":"mesh","name":"floor","geometry":"floor"},{"type":"camera","name":"camera","translation":[0,1,4]}]});
        let options = serde_json::json!({"name":"rig","body":[{"geometry":"box","shape":{"type":"box","size":[0.5,0.5,0.5]},"translation":[0.5,0.25,0]}],
            "collider":[{"node":"floor","shape":{"type":"triangle_mesh"}}]});
        let request = serde_json::json!({"scene":authored,"options":options}).to_string();
        let expanded = serde_json::to_vec(&vork_std::sim::evaluate("rigid", &request)?["scene"])?;
        let scene_path = base.join("scene.json");
        let scene = crate::decode_scene_document(&expanded, &scene_path)?;
        let mut opened = crate::footage::Opened::default();
        opened.files.export = Some(Default::default());
        let (admitted, _files) = crate::admit_scene(scene.into(), &scene_path,
            None::<crate::shot::SceneEdit>, crate::InputIdentity::Export, &opened, crate::validate)?;
        let captured = crate::buffers::AttributeData::decode_for_scene(&admitted, "floor_position", base)?.words;
        // Raise the floor in place of the admitted file.
        let replacement = base.join("next.glb");
        std::fs::write(&replacement, floor_glb(0.5).0)?;
        std::fs::rename(replacement, &path)?;
        crate::admit_solvers(&admitted, base)?;
        let installed = crate::buffers::AttributeData::decode_for_scene(&admitted, "floor_position", base)?.words;
        assert_eq!(installed.as_slice(), captured.as_slice());
        assert_eq!(f32::from_bits(installed[1]), 0.);
        let error = format!("{:#}", crate::decode_scene_document(&expanded, &scene_path).err().context("stale solver admitted")?);
        assert!(error.contains("where the record builds") && error.contains("to regenerate the solver"), "{error}");
        // The live reader is never reached under an active export.
        let export = vork_inputs::ExportBytes::default();
        let receipt = vork_inputs::Receipt::for_export(export);
        let _scope = receipt.enter();
        crate::decode_scene_document(&expanded, &scene_path)?;
        Ok(())
    }

    #[test]
    fn export_capture_reports_all_malformed_grid_buffers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let mut bytes = include_bytes!("../../tests/fixtures/grid-density.nvdb").to_vec();
        bytes[32..40].fill(0);
        for file in ["a.nvdb", "b.nvdb"] {
            std::fs::write(base.join(file), &bytes)?;
        }
        std::fs::write(base.join("words.bin"), 1u32.to_le_bytes())?;
        let mut scene: std::sync::Arc<Scene> = vork_scene::v2::from_test_value::<Scene>(serde_json::json!({
            "version": 2,
            "buffers": {
                "first": {"type":"f32","file":"a.nvdb","grid":"density"},
                "second": {"type":"f32","file":"b.nvdb","grid":"density"},
                "words": {"type":"u32","file":"words.bin"}
            },
            "nodes":[{"type":"camera","name":"camera","translation":[0,0,3]}]
        }))?.into();
        let error = crate::capture_export_inputs(&mut scene, base, &Default::default(), &Default::default()).expect_err("malformed grids");
        let diagnostic = format!("{error:#}");
        for (name, file) in [("first", "a.nvdb"), ("second", "b.nvdb")] {
            assert!(diagnostic.lines().any(|line| line.contains(name) && line.contains(file) && line.contains("invalid raw NanoVDB size")),
                "{diagnostic}");
        }
        assert!(scene.export_snapshot.is_none());
        assert!(scene.generated_buffer_words.is_empty());
        Ok(())
    }

    #[test]
    fn proof_tracks_the_embedded_build_and_effective_profile() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut scene = Scene::from_json(br#"{"version":2,"composition":{"space":"2d"},"nodes":[]}"#)?;
        scene.export_snapshot = Some(Default::default());
        let profile = |name| vork_scene::Profile::parse(name, br#"{"version":1,"base":"std/final"}"#);
        let local = profile("/worker/a.json")?;
        scene.render.settings = local.resolve(&Default::default())?;
        let proof = |scene: &Scene, profile: &vork_scene::Profile, build_version: Option<&str>| {
            identify(scene, dir.path(), Default::default(), profile, build_version,
                &Default::default()).unwrap()
        };
        let original = proof(&scene, &local, Some("build-a"));
        assert_eq!(original, proof(&scene, &profile("/other/b.json")?, Some("build-a")));
        assert_ne!(original, proof(&scene, &local, Some("build-b")));
        let bundled = vork_scene::Profile::load("std/final")?;
        let mut final_scene = scene.clone();
        final_scene.render.settings = bundled.resolve(&Default::default())?;
        let mut kept_budget = final_scene.clone();
        kept_budget.render.settings.fallback.as_mut().expect("std/final denoises by default").keep_samples = true;
        assert_ne!(proof(&final_scene, &bundled, None), proof(&kept_budget, &bundled, None));
        scene.render.settings.seed += 1;
        assert_ne!(original, proof(&scene, &local, Some("build-a")));
        Ok(())
    }

    #[test]
    fn shared_sequence_range_keeps_the_same_export_proof() -> Result<()> {
        use std::{fs, io::{Seek, Write}, sync::Arc};

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("frame0000.png");
        let offset = 2 * 1024 * 1024;
        let mut file = fs::File::create(&path)?;
        file.seek(std::io::SeekFrom::Start(offset))?;
        file.write_all(&17u32.to_le_bytes())?;
        let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
            "version": 2,
            "composition": {"space": "2d"},
            "buffers": {"shared_word": {"type": "u32", "file": "frame0000.png", "offset": offset, "count": 1}},
            "nodes": []
        }))?)?;
        let profile = vork_scene::Profile::load("std/final")?;
        let proof = |preload| -> Result<_> {
            let inputs = vork_inputs::ExportBytes::default();
            if preload {
                inputs.read_regular(&path)?;
            }
            inputs.admit_reopenable(&path)?;
            let mut scene = Arc::new(scene.clone());
            let paths = BTreeSet::from([path.clone()]);
            crate::capture_export_inputs(&mut scene, dir.path(), &inputs, &paths)?;
            let data = crate::buffers::AttributeData::decode_for_scene(&scene, "shared_word", dir.path())?;
            assert_eq!(data.words.as_slice(), &[17]);
            identify(&scene, dir.path(), paths, &profile, None, &Default::default())
        };
        assert_eq!(proof(true)?, proof(false)?);
        Ok(())
    }

    #[test]
    fn resolve_programs_skips_unreferenced_simulation_callbacks_and_tracks_referenced_imports() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        std::fs::write(base.join("tint.slang"), "module tint; public float3 glow() { return float3(0.2, 0.5, 0.8); }\n")?;
        let authored = serde_json::json!({
            "version": 2,
            "programs": {
                "ember_force_prog": {
                    "source": "import sim; public struct Inputs {}; public float3 force(Point p, Inputs i) { return domain_load(0); }"
                },
                "unused_file_prog": {
                    "file": "missing_callback.slang"
                },
                "unused_material_prog": {
                    "source": "struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { return unlit(missing_buf_load(0)); }"
                },
                "used_surface": {
                    "source": "import vork; import tint; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { return unlit(glow()); }"
                }
            },
            "materials": {
                "unused_mat": {"program": "unused_material_prog"},
                "used_mat": {"program": "used_surface"}
            },
            "geometry": {
                "tri": {"attributes": {"POSITION": {"type": "vec3", "data": [[0,0,0],[1,0,0],[0,1,0]]}}}
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 3]},
                {"type": "mesh", "name": "card", "geometry": "tri", "materials": ["used_mat"]}
            ]
        });
        let scene: Scene = vork_scene::v2::from_test_value(authored)?;
        scene.validate()?;
        let inputs = session_inputs::Capture::default();
        resolve_programs(&scene, base, &inputs)?;
        let sealed: Vec<PathBuf> = inputs.lock().unwrap().seal_sources().map(|(path, _)| path.to_path_buf()).collect();
        let tint = std::path::absolute(base.join("tint.slang"))?;
        assert!(sealed.iter().any(|path| path == &tint), "referenced import must be captured: {sealed:?}");
        assert!(!sealed.iter().any(|path| path.ends_with("missing_callback.slang")), "unreferenced program file must not be read: {sealed:?}");
        Ok(())
    }

    #[test]
    fn resolve_programs_resolves_active_sim_callback_and_skips_template() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        std::fs::write(base.join("wind.slang"), "module wind; public float3 gust() { return float3(1.0, 0.0, 0.0); }\n")?;
        let authored = serde_json::json!({
            "version": 2,
            "buffers": {
                "domain": {"type": "vec3", "data": [[0,0,0],[0.1,0.1,0.1]]},
                "alive": {"type": "u32", "data": [1]},
                "position": {"type": "vec3", "data": [[0,0,0]]},
                "velocity": {"type": "vec3", "data": [[0,0,0]]},
                "id": {"type": "u32", "data": [1]},
                "acceleration": {"type": "vec3", "dims": [1,1,1]},
                "force_status": {"type": "u32", "data": [4294967295u32, 4294967295u32, 4294967295u32, 4294967295u32]}
            },
            "programs": {
                "ember_force_prog": {
                    "source": "import sim; import wind; public struct Inputs {}; public float3 force(Point p, Inputs i) { return domain_load(0) + gust(); }"
                },
                "ember_force": {
                    "program": "ember_force_prog",
                    "sim_callback": "particle_force",
                    "schedule": "simulation",
                    "dispatch": 1
                }
            },
            "materials": {
                "ember_force": {
                    "program": "ember_force",
                    "inputs": {
                        "domain": {"buffer": "domain"},
                        "__vork_sim_alive": {"buffer": "alive"},
                        "__vork_sim_position": {"buffer": "position"},
                        "__vork_sim_velocity": {"buffer": "velocity"},
                        "__vork_sim_id": {"buffer": "id"},
                        "__vork_sim_acceleration": {"buffer": "acceleration"},
                        "__vork_sim_status": {"buffer": "force_status"}
                    }
                }
            },
            "simulation": {
                "t0": 0, "dt": "1/60", "seed": 1,
                "state": ["alive", "position", "velocity", "id", "acceleration", "force_status"],
                "init": ["ember_force"],
                "steps": ["ember_force"]
            },
            "nodes": [{"type": "camera", "name": "cam", "translation": [0, 0, 3]}]
        });
        let scene = Scene::from_json(&serde_json::to_vec(&authored)?)?;
        scene.validate()?;
        let inputs = session_inputs::Capture::default();
        resolve_programs(&scene, base, &inputs)?;
        let sealed: Vec<PathBuf> = inputs.lock().unwrap().seal_sources().map(|(path, _)| path.to_path_buf()).collect();
        let wind = std::path::absolute(base.join("wind.slang"))?;
        assert!(sealed.iter().any(|path| path == &wind), "active callback import must be captured: {sealed:?}");
        Ok(())
    }

    #[test]
    fn resolve_programs_handles_canvas_paint_programs_and_skips_unreferenced_programs() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        std::fs::write(base.join("ink_helper.slang"), "module ink_helper; import vork; public float4 swatch(PaintContext c) { return float4(c.uv.x, 0.0, 0.0, 1.0); }\n")?;
        let authored = serde_json::json!({
            "version": 2,
            "composition": {"space": "2d", "viewBox": [0, 0, 64, 64]},
            "programs": {
                "ink": {
                    "source": "import vork; import ink_helper; struct Inputs {}; float4 paint(PaintContext c, Inputs i) { return swatch(c); }"
                },
                "unused_sim_cb": {
                    "source": "import sim; public struct Inputs {}; public float3 force(Point p, Inputs i) { return domain_load(0); }"
                }
            },
            "materials": {
                "ink_mat": {"program": "ink"}
            },
            "nodes": [
                {"type": "path", "name": "box", "d": "M0 0H64V64H0Z", "fill": {"material": "ink_mat"}}
            ]
        });
        let scene: Scene = vork_scene::v2::from_test_value(authored)?;
        scene.validate()?;
        let inputs = session_inputs::Capture::default();
        resolve_programs(&scene, base, &inputs)?;
        let sealed: Vec<PathBuf> = inputs.lock().unwrap().seal_sources().map(|(path, _)| path.to_path_buf()).collect();
        let helper = std::path::absolute(base.join("ink_helper.slang"))?;
        assert!(sealed.iter().any(|path| path == &helper), "canvas paint import must be captured: {sealed:?}");
        Ok(())
    }
}

#[cfg(all(test, unix))]
mod held_revision_tests {
    use super::*;
    use anyhow::{Context, Result, ensure};
    use std::{fs, os::unix::fs::symlink, process::Command, sync::Arc};

    #[test]
    fn export_wav_decodes_only_the_requested_prefix() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("long.wav");
        vork_audio::write_wav(&path, &vec![[0.25, -0.25]; 48_000 * 4])?;
        let files = vork_inputs::ExportBytes::default();
        let _scope = vork_inputs::Receipt::for_export(files.clone()).enter();
        let opened = crate::footage::Opened::default();
        let source = opened.audio(&path)?;
        let first_frame_samples = 48_000 / 24;
        let prefix = source.prefix(first_frame_samples)?;
        assert_eq!(source.frames()?, 48_000 * 4);
        assert_eq!(prefix.frames.len(), first_frame_samples);
        assert!((prefix.frames[first_frame_samples - 1][0] - 0.25).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn shared_wav_replacement_keeps_admitted_samples_and_numeric_view() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let path = base.join("sound.wav");
        for (name, amplitude) in [("sound.wav", "0.25"), ("next.wav", "0.75")] {
            ensure!(Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i"])
                .arg(format!("aevalsrc={amplitude}|{amplitude}:s=48000:d=0.1"))
                .args(["-c:a", "pcm_s16le"]).arg(base.join(name)).status()?.success(),
                "create {name}");
        }
        // WAV chunks are word-aligned, while a u32 view needs four-byte alignment.
        // The constant stereo tail contains the same PCM value at either channel.
        let offset = (fs::metadata(&path)?.len() - 4) & !3;
        let scene: Scene = serde_json::from_value(serde_json::json!({
            "version":2, "buffers":{"tail":{"type":"u32","file":"sound.wav","offset":offset,"count":1}},
            "nodes":[{"type":"camera","name":"camera","audio":{"file":"sound.wav"}}]
        }))?;
        let profile = vork_scene::Profile::load("std/final")?;
        let admit = |replace: bool| -> Result<_> {
            let files = vork_inputs::ExportBytes::default();
            let _scope = vork_inputs::Receipt::for_export(files.clone()).enter();
            let opened = &crate::footage::Opened::default();
            let files = crate::inspect_files(&scene, base, crate::InputIdentity::Export, opened)?
                .context("shared audio and numeric file")?;
            let mut scene = Arc::new(scene.clone());
            crate::capture_export_inputs(&mut scene, base, opened.files.export.as_ref().unwrap(), &files)?;
            if replace { fs::rename(base.join("next.wav"), &path)?; }
            let proof = identify(&scene, base, files, &profile, None, &Default::default())?;
            let samples = opened.audio(&path)?.prefix(100)?;
            let data = crate::buffers::AttributeData::decode_for_scene(&scene, "tail", base)?;
            Ok((proof, samples.frames[80][0], (data.words[0] as i16) as f32 / 32768.))
        };
        let original = admit(false)?;
        let replaced = admit(true)?;
        let fresh = admit(false)?;
        assert_eq!(original.0, replaced.0);
        assert_ne!(replaced.0, fresh.0);
        assert!((replaced.1 - 0.25).abs() < 0.001);
        assert!((fresh.1 - 0.75).abs() < 0.001);
        assert!((replaced.2 - replaced.1).abs() < 0.001);
        assert!((fresh.2 - fresh.1).abs() < 0.001);
        Ok(())
    }

    #[test]
    fn directory_switch_keeps_the_admitted_mix_pictures_and_export_proof() -> Result<()> {
        let root = tempfile::tempdir()?;
        let base = root.path();
        for (name, color, hz) in [("a", "red", 330), ("b", "blue", 990)] {
            fs::create_dir(base.join(name))?;
            ensure!(Command::new("ffmpeg").args(["-v","error","-f","lavfi","-i"])
                .arg(format!("color={color}:s=16x16:r=5:d=1"))
                .args(["-f","lavfi","-i"]).arg(format!("sine=frequency={hz}:duration=1"))
                .args(["-c:v","libx264","-c:a","pcm_s16le"]).arg(base.join(name).join("clip.mkv"))
                .status()?.success(), "create {name} fixture");
        }
        let current = base.join("current");
        symlink("a", &current)?;
        let path = current.join("clip.mkv");
        let mut scene: Scene = serde_json::from_value(serde_json::json!({
            "version":2,"composition":{"space":"2d"},"images":{"clip":{"file":"current/clip.mkv"}},
            "nodes":[{"type":"path","d":"M0 0H1V1Z","fill":{"image":"clip"},"audio":{"file":"current/clip.mkv"}}]
        }))?;
        scene.export_snapshot = Some(Default::default());
        let new_opened = || {
            let _scope = vork_inputs::Receipt::for_export(Default::default()).enter();
            crate::footage::Opened::default()
        };
        let opened = new_opened();
        let files = crate::inspect_files(&scene, base, crate::InputIdentity::Export, &opened)?
            .context("complete export closure")?;
        let proof = |media: &crate::footage::Opened| -> Result<_> {
            let mut admitted = Arc::new(scene.clone());
            crate::capture_export_inputs(&mut admitted, base, media.files.export.as_ref().unwrap(), &files)?;
            identify(&admitted, base, files.clone(), &vork_scene::Profile::load("std/final")?,
                None, &Default::default()).context("export proof")
        };
        let mix = |media: &crate::footage::Opened|
            crate::audio::Mix::new_in(&scene, base, media)?.render(0., 0.25, None);
        let pixels = |media: &crate::footage::Opened| -> Result<_> {
            Ok(media.source(&path)?.frame(0., vork_time::Time::integer(24), 32)?.to_rgba8())
        };
        // With only a painted movie, admission must also bind the input that
        // proof will hash, before the first pixel reader opens.
        let mut silent = scene.clone();
        silent.nodes[0].audio = None;
        let paint = new_opened();
        let painted_files = crate::inspect_files(&silent, base, crate::InputIdentity::Export, &paint)?
            .context("painted export closure")?;
        let held = paint.held(&path)?.context("painted movie admitted")?;
        assert!(painted_files.contains(&path));
        let control = new_opened();
        // The explicit alias probe reads a second spelling outside the scene.
        // Test decoder sharing on its own admission so both compared exports
        // consume exactly the authored paths.
        let aliases = new_opened();
        let pin = aliases.revision(&path)?;
        assert!(Arc::ptr_eq(&pin, &aliases.revision(&base.join("a/clip.mkv"))?));
        let (a_proof, a_sound, a_picture) = (proof(&control)?, mix(&control)?, pixels(&control)?);
        symlink("b", base.join("next"))?;
        fs::rename(base.join("next"), &current)?;
        assert!(Arc::ptr_eq(&held, &paint.revision(&path)?));
        assert_eq!(pixels(&paint)?, a_picture);
        assert_eq!(proof(&opened)?, a_proof);
        assert_eq!(mix(&opened)?, a_sound);
        assert_eq!(pixels(&opened)?, a_picture);
        let fresh = new_opened();
        assert_ne!(proof(&fresh)?, a_proof);
        assert_ne!(mix(&fresh)?, a_sound);
        assert_ne!(pixels(&fresh)?, a_picture);
        Ok(())
    }
}
