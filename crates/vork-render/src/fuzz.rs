//! CPU-only parser entry points for `crates/vork-fuzz`; not renderer API.
//! Each runs the decoding a scene install performs on user files, without a device.
use anyhow::{Context, Result, ensure};
use std::path::Path;

/// LM-63 photometry, as exact emitters and IES image sources decode it.
pub fn ies(bytes: &[u8]) -> Result<()> {
    crate::ies::parse(bytes)?.words();
    crate::ies::decode(bytes).map(drop)
}

/// The texture side images are bounded by without a device: llvmpipe's and Apple
/// GPUs' 2D limit.
pub(crate) const MAX_SIDE: u32 = 16384;

/// A scene image file as material installation decodes and converts it; the
/// path supplies only the extension that selects the decoder.
pub fn image(path: &Path, bytes: &[u8]) -> Result<()> {
    let data =
        crate::materials::decoded_data(crate::texture_source::decode(path, bytes, MAX_SIDE)?)?;
    if !crate::materials::eight_bit(data.format) {
        crate::materials::half_texels(&data, true)?;
    }
    Ok(())
}

/// A scene buffer file: numeric attributes, or a raw NanoVDB grid. Other grid
/// files would run the external loader process, so they are rejected here.
pub fn buffer(buffer: &vork_scene::v2::Buffer, base: &Path) -> Result<()> {
    if buffer.grid.is_none() {
        return crate::buffers::AttributeData::decode(buffer, base).map(drop);
    }
    let path = base.join(buffer.file.as_deref().context("grid file required")?);
    let bytes = std::fs::read(path)?;
    ensure!(
        bytes.len() >= 736 && matches!(&bytes[..8], b"NanoVDB0" | b"NanoVDB1"),
        "fuzzing reads raw NanoVDB grids only"
    );
    crate::vdb::Grid::load(buffer, base).map(drop)
}

/// Ear clipping of polygon cages.
pub fn polygon(positions: &[[f32; 3]], indices: &[u32], sizes: &[u32]) -> Result<()> {
    crate::polygon::triangulate(positions, indices, sizes).map(drop)
}

fn consume<T>(items: impl IntoIterator<Item=T>) {
    for item in items {std::hint::black_box(item);}
}

/// glTF document compatibility, buffers and embedded images as installation reads
/// them (`materials::load_cached`); external URIs are refused rather than read.
pub fn gltf(path: &Path) -> Result<()> {
    let base = path.parent().unwrap_or(Path::new("."));
    let _ = crate::import::validate_file(
        crate::import::ImageUse::Render,
        path,
        base,
        |p| std::fs::File::open(p),
    );
    let gltf::Gltf { document, blob } = crate::import::open(path)?;
    let buffers = crate::import::buffers(&document, None, blob)?;
    let images = crate::import::ImageIndices::for_document(&document, crate::import::ImageUse::Render);
    for image in document.images().filter(|image| images.slot(image.index()).is_some()) {
        let source = image.source();
        let encoded = crate::materials::encoded_image(&image, &buffers, None)?.0;
        crate::materials::image_metadata(&source, &encoded, MAX_SIDE)?;
        crate::materials::decode_image_bytes(&source, &encoded, MAX_SIDE)?;
    }
    for mesh in document.meshes() {
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
            reader.read_positions().map(consume);
            reader.read_normals().map(consume);
            reader.read_tangents().map(consume);
            reader.read_indices().map(|i| consume(i.into_u32()));
            for set in 0..2 {
                reader.read_tex_coords(set).map(|i| consume(i.into_f32()));
                reader.read_colors(set).map(|i| consume(i.into_rgba_f32()));
                reader.read_joints(set).map(|i| consume(i.into_u16()));
                reader.read_weights(set).map(|i| consume(i.into_f32()));
            }
            for (p, n, t) in reader.read_morph_targets() {
                p.map(consume);
                n.map(consume);
                t.map(consume);
            }
        }
    }
    for skin in document.skins() {
        let reader = skin.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
        reader.read_inverse_bind_matrices().map(consume);
    }
    for animation in document.animations() {
        for channel in animation.channels() {
            let reader = channel.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
            reader.read_inputs().map(consume);
            reader.read_outputs().map(|o| match o {
                gltf::animation::util::ReadOutputs::Translations(i) => consume(i),
                gltf::animation::util::ReadOutputs::Rotations(i) => consume(i.into_f32()),
                gltf::animation::util::ReadOutputs::Scales(i) => consume(i),
                gltf::animation::util::ReadOutputs::MorphTargetWeights(i) => consume(i.into_f32()),
            });
        }
    }
    Ok(())
}

/// The destination `kind` selects in `directory`: bits 0-1 a frame directory, an
/// EXR sequence, a PNG still or a video; bit 2 a frame range rather than the
/// whole clip; bit 3 that range as a chunk; bit 4 claims held by a live run.
fn output_destination(directory: &Path, kind: u8) -> (std::path::PathBuf, Option<std::ops::RangeInclusive<u32>>, bool) {
    let name = ["frames/", "shot_%06d.exr", "still.png", "clip.mp4"][usize::from(kind & 3)];
    (directory.join(name), (kind & 4 != 0).then_some(2..=5), kind & 8 != 0)
}

/// Every name an earlier run of `kind`'s destination can leave in `directory`
/// that the next run reads back: sidecars, frames, a claim and a frame ledger.
pub fn output_names(directory: &Path, kind: u8) -> Vec<std::path::PathBuf> {
    use crate::output_run::{exr_frame_path, png_frame_path, sidecar};
    let (destination, frames, _) = output_destination(directory, kind);
    let chunks = [None, Some(2..=5), Some(0..=3)];
    let mut names: Vec<_> = ["meta.json", "meta.json.pending", "camera.json", "timings.json"].iter()
        .flat_map(|suffix| chunks.iter().map(|chunk| sidecar(&destination, suffix, chunk.as_ref())))
        .collect();
    for frame in frames.unwrap_or(0..=3) {
        names.push(png_frame_path(&destination, frame as usize, ".png"));
        names.push(png_frame_path(&destination, frame as usize, ".depth.png"));
        names.push(exr_frame_path(&destination, frame as usize));
    }
    let folder = if crate::output_run::directory_marked(&destination) { destination.clone() } else { directory.to_owned() };
    names.push(folder.join(".vork-output-fuzz.claim"));
    names.push(crate::output_run::legacy_ledger(&destination));
    names
}

/// A render's output admission, frame writes and completion over whatever
/// `directory` already holds (see `output_names`).
pub fn output(directory: &Path, kind: u8) -> Result<()> {
    use crate::output_run::{Destination, OutputRun, Selection, exr_frame_path, png_frame_path, sidecar};
    let (destination, frames, chunk) = output_destination(directory, kind);
    std::fs::create_dir_all(directory.join("frames"))?;
    // A live run holds a shared lock on each of its claims.
    let mut held = Vec::new();
    if kind & 16 != 0 {
        for entry in std::fs::read_dir(directory)?.chain(std::fs::read_dir(directory.join("frames"))?) {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "claim") && let Ok(file) = std::fs::File::open(&path)
                && file.lock_shared().is_ok() {
                held.push(file);
            }
        }
    }
    let selection = if chunk && frames.is_some() { Selection::Chunk } else if frames.is_some() { Selection::Still } else { Selection::Clip };
    let run = OutputRun::begin(std::slice::from_ref(&destination), &[crate::png_output::Output::Color],
        frames.clone().unwrap_or(0..=3), selection, &Default::default())?;
    for frame in frames.clone().unwrap_or(0..=3) {
        let path = match Destination::of(&destination) {
            Destination::Exr => exr_frame_path(&destination, frame as usize),
            Destination::Video => break,
            _ => png_frame_path(&destination, frame as usize, ".png"),
        };
        run.sink(&destination).write_frames(vec![(path, b"frame".to_vec())])?;
    }
    let meta = sidecar(&destination, "meta.json", frames.as_ref().filter(|_| chunk));
    run.complete(&[(meta, br#"{"version":1}"#.to_vec())])
}

/// USD/USDA/USDC/USDZ dependency discovery, stage lowering (meshes, gprims,
/// subdivision, shading, UsdSkel, motion, scatter, visibility) and physics intent.
pub fn usd(path: &Path, bytes: &[u8]) -> Result<()> {
    let refuse = |_: &Path| anyhow::bail!("external USD layer refused in fuzzing");
    let _ = crate::import::usd::dependencies(path, bytes, refuse);
    let _ = crate::import::usd::open(path, bytes, None, true, None);
    if let Ok(scene) = vork_usd::Scene::read(path, bytes, refuse) {
        let _ = scene.physics(|_, _, _| {});
    }
    Ok(())
}

/// FBX dependency discovery and lowering via ufbx (meshes, deformers, shading, animations).
pub fn fbx(bytes: &[u8]) -> Result<()> {
    let path = Path::new("asset.fbx");
    let _ = crate::import::fbx::dependencies(bytes, path, Path::new("."));
    let _ = crate::import::fbx::open(bytes, path);
    Ok(())
}

/// Full image decoding pipelines for textures, environments, materials, canvas
/// paints and USD auto-sRGB metadata inspection.
pub fn image_color(
    path: &Path,
    bytes: &[u8],
    explicit: Option<vork_scene::v2::ColorSpace>,
    destination: vork_scene::v2::WorkingColorSpace,
) -> Result<()> {
    if let Ok(format) = image::ImageFormat::from_path(path) {
        let _ = crate::texture_source::header(format, bytes, MAX_SIDE);
        let _ = crate::texture_source::usd_auto_srgb(format, bytes);
    }
    let _ = crate::texture_source::decode_color(path, bytes, MAX_SIDE, explicit, destination);
    let _ = crate::texture_source::decode_light(path, bytes, MAX_SIDE, explicit, destination);
    let _ = crate::texture_source::decode_material(path, bytes, MAX_SIDE, explicit, destination);
    let _ = crate::texture_source::decode_png16_bytes(bytes, MAX_SIDE);
    let _ = crate::texture_source::decode_canvas_paint(path, bytes, MAX_SIDE, explicit);
    let _ = crate::texture_source::decode_canvas_graph(path, bytes, MAX_SIDE, explicit, destination);
    Ok(())
}

/// Raw NanoVDB grid parsing and voxel range validation (in-process Rust path).
pub fn vdb_raw(bytes: &[u8], width: u32) -> Result<()> {
    let name = bytes.get(40..296).unwrap_or_default();
    let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
    let name = String::from_utf8_lossy(&name[..end]);
    crate::vdb::Grid::raw(bytes, &name, width).map(drop)
}

/// `VORKVDB1` converter wire-protocol decoding and voxel range validation.
pub fn vdb_protocol(bytes: &[u8], width: u32) -> Result<()> {
    crate::vdb::Grid::decode(bytes, width).map(drop)
}

/// OpenVDB / NanoVDB loading through the external `vork-vdb` helper when `VORK_VDB` is set.
pub fn vdb_openvdb(path: &Path, grid: &str, vec3: bool) -> Result<()> {
    if std::env::var_os("VORK_VDB").is_none() {
        return Ok(());
    }
    let buffer = vork_scene::v2::Buffer {
        element_type: if vec3 {
            vork_scene::v2::BufferType::Vec3
        } else {
            vork_scene::v2::BufferType::F32
        },
        data: None,
        file: Some(path.file_name().context("grid filename")?.to_string_lossy().into_owned()),
        grid: Some(grid.to_owned()),
        dims: None,
        offset: 0,
        count: None,
    };
    crate::vdb::Grid::load(&buffer, path.parent().unwrap_or(Path::new("."))).map(drop)
}
