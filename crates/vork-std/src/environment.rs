//! HDR preprocessing belongs to authoring, not scene installation.
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sun {
    pub rotation: [f32; 4],
    pub color: [f32; 3],
    pub intensity: f32,
    pub angle: f32,
}
const ENV_CORE_BACKGROUND_MIN_ANGLE: f64 = 5.0f64.to_radians();
const ENV_CORE_BACKGROUND_MIN_TEXELS: f64 = 4.;
const ENV_CORE_MAX_ANGLE: f64 = 40.0f64.to_radians();
const ENV_CORE_BACKGROUND_SAMPLES: u32 = 32;
const ENV_CORE_BACKGROUND_CONTRAST: f32 = 4.;
const ENV_CORE_PEAK_FRACTION: f32 = 0.01;

pub fn split(image: &image::Rgb32FImage, threshold: f32) -> (image::Rgb32FImage, Option<Sun>) {
    let residual = core_residual(image, threshold);
    let sun = measure(image, &residual);
    if sun.is_some() {
        (residual, sun)
    } else {
        (image.clone(), None)
    }
}
fn measure(image: &image::Rgb32FImage, residual_image: &image::Rgb32FImage) -> Option<Sun> {
    let mut sun = None;
    let mut energy = glam::DVec3::ZERO;
    let mut moment = glam::DVec3::ZERO;
    let mut extent = 0f64;
    let width = image.width();
    let height = image.height();

    let longitude: Vec<_> = (0..width)
        .map(|x| {
            let phi = std::f64::consts::TAU * ((x as f64 + 0.5) / width as f64 - 0.5);
            (phi.cos(), phi.sin())
        })
        .collect();
    for y in 0..height {
        let omega = texel_solid_angle(width, height, y);
        let theta = std::f64::consts::PI * (y as f64 + 0.5) / height as f64;
        let (sin_theta, cos_theta) = (theta.sin(), theta.cos());
        for x in 0..width {
            let pixel = image.get_pixel(x, y);
            let radiance = glam::DVec3::new(pixel[0] as f64, pixel[1] as f64, pixel[2] as f64);
            let p = residual_image.get_pixel(x, y);
            let excess = radiance - glam::DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
            let (cos_phi, sin_phi) = longitude[x as usize];
            let direction = glam::DVec3::new(sin_theta * cos_phi, cos_theta, sin_theta * sin_phi);
            if excess.max_element() > 0. {
                extent += omega;
            }
            energy += excess * omega;
            moment += direction * excess.length() * omega;
        }
    }
    if energy.max_element() > 0. && moment.length_squared() > 1e-20 {
        let angle = (2. * (1. - extent / std::f64::consts::TAU).clamp(-1., 1.).acos()) as f32;
        let power = energy.max_element();
        // Preserve the measured RGB integral when represented by a uniform cap.
        // The sun evaluator expects normal irradiance, not cap-integrated radiance.
        let intensity = power * (angle as f64 * 0.25).cos().powi(2);
        sun = Some(Sun {
            rotation: glam::Quat::from_rotation_arc(Vec3::NEG_Z, (-moment.normalize()).as_vec3())
                .to_array(),
            color: (energy / power).as_vec3().to_array(),
            intensity: intensity as f32,
            // Match the measured support solid angle with a circular emitter:
            // omega = 2*pi*(1-cos(diameter/2)). This measures source extent,
            // independently of its radiance or extracted energy.
            angle,
        });
    }
    sun
}

fn texel_solid_angle(width: u32, height: u32, y: u32) -> f64 {
    use std::f64::consts::{PI, TAU};
    let step = PI / f64::from(height);
    TAU / f64::from(width) * ((step * f64::from(y)).cos() - (step * f64::from(y + 1)).cos())
}

fn texel_direction(w: u32, h: u32, x: u32, y: u32) -> glam::DVec3 {
    use std::f64::consts::{PI, TAU};
    let theta = PI * (f64::from(y) + 0.5) / f64::from(h);
    let phi = TAU * ((f64::from(x) + 0.5) / f64::from(w) - 0.5);
    glam::DVec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin())
}

fn peak(image: &image::Rgb32FImage, x: u32, y: u32) -> f32 {
    image.get_pixel(x, y).0.into_iter().fold(0., f32::max)
}

fn core_floor(image: &image::Rgb32FImage, axis: glam::DVec3, maximum: f32, threshold: f32) -> Option<f32> {
    let (w, h) = image.dimensions();
    let tangent = axis.any_orthonormal_vector();
    let bitangent = axis.cross(tangent);
    let mut radius = ENV_CORE_BACKGROUND_MIN_ANGLE
        .max(ENV_CORE_BACKGROUND_MIN_TEXELS * std::f64::consts::PI / h as f64);
    let mut ring = Vec::new();
    let background = loop {
        ring.clear();
        for k in 0..ENV_CORE_BACKGROUND_SAMPLES {
            let a = std::f64::consts::TAU * k as f64 / ENV_CORE_BACKGROUND_SAMPLES as f64;
            let d = axis * radius.cos() + (tangent * a.cos() + bitangent * a.sin()) * radius.sin();
            let u = (d.z.atan2(d.x) / std::f64::consts::TAU + 0.5).rem_euclid(1.);
            let v = d.y.clamp(-1., 1.).acos() / std::f64::consts::PI;
            ring.push(peak(
                image,
                (u * w as f64) as u32,
                ((v * h as f64) as u32).min(h - 1),
            ));
        }
        ring.sort_by(f32::total_cmp);
        let background = ring[ring.len() / 2];
        if maximum > background * ENV_CORE_BACKGROUND_CONTRAST {
            break background;
        }
        if radius >= ENV_CORE_MAX_ANGLE {
            return None;
        }
        radius = (radius * 2.).min(ENV_CORE_MAX_ANGLE);
    };
    Some(threshold.max(background))
}

// Visit one above-threshold component with longitudinal wrap. Mark texels
// when queued so even a broad area is visited once.
fn component(
    image: &image::Rgb32FImage,
    seed: (u32, u32),
    cutoff: f32,
    seen: &mut [bool],
    pixels: &mut Vec<(u32, u32)>,
) -> (u32, u32) {
    let (w, h) = image.dimensions();
    pixels.clear();
    let mut enqueue = |pixels: &mut Vec<_>, x, y| {
        let at = y as usize * w as usize + x as usize;
        if !seen[at] && peak(image, x, y) > cutoff {
            seen[at] = true;
            pixels.push((x, y));
        }
    };
    enqueue(pixels, seed.0, seed.1);
    let mut brightest = seed;
    let mut cursor = 0;
    while let Some(&(x, y)) = pixels.get(cursor) {
        if peak(image, x, y) >= peak(image, brightest.0, brightest.1) {
            brightest = (x, y);
        }
        enqueue(pixels, (x + w - 1) % w, y);
        enqueue(pixels, (x + 1) % w, y);
        if y > 0 {
            enqueue(pixels, x, y - 1);
        }
        if y + 1 < h {
            enqueue(pixels, x, y + 1);
        }
        cursor += 1;
    }
    brightest
}

fn core_residual(image: &image::Rgb32FImage, threshold: f32) -> image::Rgb32FImage {
    let (w, h) = image.dimensions();
    let mut seen = vec![false; w as usize * h as usize];
    let mut core_seen = vec![false; seen.len()];
    let mut region = Vec::new();
    let mut core = Vec::new();
    let mut best = Vec::new();
    let mut best_floor = 0.;
    let mut best_power = 0.;
    let min_dot = ENV_CORE_MAX_ANGLE.cos();

    // A hot pixel can be brighter than the sun. Compare the extracted power
    // of compact cores, using the same solid angle and RGB as the sun fit.
    for (x, y, p) in image.enumerate_pixels() {
        if seen[y as usize * w as usize + x as usize]
            || p.0.into_iter().fold(0., f32::max) <= threshold
        {
            continue;
        }
        let (x, y) = component(image, (x, y), threshold, &mut seen, &mut region);
        let maximum = peak(image, x, y);
        let axis = texel_direction(w, h, x, y);
        let Some(floor) = core_floor(image, axis, maximum, threshold) else {
            continue;
        };
        let cutoff = floor.max(maximum * ENV_CORE_PEAK_FRACTION);
        let pixels = if cutoff > threshold {
            component(image, (x, y), cutoff, &mut core_seen, &mut core);
            &mut core
        } else {
            &mut region
        };
        let energy = pixels.iter().try_fold(glam::DVec3::ZERO, |energy, &(x, y)| {
            if texel_direction(w, h, x, y).dot(axis) < min_dot {
                return None;
            }
            let pixel = Vec3::from_array(image.get_pixel(x, y).0);
            let excess = pixel - pixel * (floor / pixel.max_element());
            Some(energy + excess.as_dvec3() * texel_solid_angle(w, h, y))
        });
        if let Some(power) = energy.map(|energy| energy.max_element()) {
            if power > best_power {
                best_power = power;
                best_floor = floor;
                std::mem::swap(&mut best, pixels);
            }
        }
    }
    let mut residual = image.clone();
    for (x, y) in best {
        let weight = best_floor / peak(image, x, y);
        residual.get_pixel_mut(x, y).0 = image.get_pixel(x, y).0.map(|value| value * weight);
    }
    residual
}

fn resolve_scene_dir(path: Option<&Path>) -> Result<PathBuf> {
    let Some(path) = path else {
        return std::env::current_dir().context("read environment working directory");
    };
    let dir = std::path::absolute(path)?;
    ensure!(
        dir.is_dir(),
        "environment scene_dir must be a directory: {}",
        path.display()
    );
    Ok(dir)
}

// The fragment can be embedded in a scene whose parent is the supplied directory.
fn asset_reference(absolute: &Path, scene_dir: &Path) -> Result<PathBuf> {
    // Keep paths already rooted at the scene directory, including symlink names.
    if let Ok(tail) = absolute.strip_prefix(scene_dir) {
        return Ok(tail.to_path_buf());
    }
    // Resolve directory aliases before emitting parent traversals. Keep the
    // final component as authored, including any EXR sequence placeholder.
    let target = absolute
        .parent()
        .context("environment asset directory")?
        .canonicalize()?
        .join(absolute.file_name().context("environment asset filename")?);
    let base = scene_dir.canonicalize()?;
    for (levels, ancestor) in base.ancestors().enumerate() {
        if ancestor.has_root() && let Ok(tail) = target.strip_prefix(ancestor) {
            let mut relative = PathBuf::new();
            relative.extend(std::iter::repeat_n("..", levels));
            relative.push(tail);
            return Ok(relative);
        }
    }

    // Windows drives and UNC shares can have different roots.
    Ok(absolute.to_path_buf())
}

use vork_scene::libraries::std_helpers::EnvironmentImageOptions as Options;
fn options(argument: &str) -> Result<Options> {
    let o: Options = serde_json::from_str(argument).context("read environment arguments")?;
    ensure!(
        !o.file.is_empty(),
        "environment requires a source file path"
    );
    ensure!(
        o.fps.is_none_or(|fps| fps > vork_time::Time::ZERO),
        "environment fps must be positive"
    );
    ensure!(
        !o.name.is_empty() && o.threshold.is_finite() && o.threshold > 0.,
        "environment requires a name and positive finite threshold"
    );
    ensure!(
        Path::new(&o.output)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exr")),
        "environment output must be an EXR path"
    );
    ensure!(
        matches!(
            o.color_space.as_deref(),
            None | Some("sRGB" | "Linear Rec.709" | "Non-Color")
        ),
        "unknown environment color_space; use sRGB, Linear Rec.709, or Non-Color"
    );
    Ok(o)
}

fn output_directory(output: &Path) -> Result<&Path> {
    let dir = output.parent().context("environment output directory")?;
    ensure!(
        dir.is_dir(),
        "environment output directory does not exist or is not a directory: {}",
        dir.display()
    );
    Ok(dir)
}

fn output_file(path: &Path) -> Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => {
            ensure!(
                metadata.is_file() || metadata.is_symlink() && path.is_file(),
                "environment output must be a regular file: {}",
                path.display()
            );
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => {
            Err(error).with_context(|| format!("inspect environment output {}", path.display()))
        }
    }
}

// The CLI calls this before probing a movie or an image sequence.
#[doc(hidden)]
pub fn validate_arguments(argument: &str) -> Result<()> {
    let o = options(argument)?;
    output_directory(&std::path::absolute(&o.output)?)?;
    resolve_scene_dir(o.scene_dir.as_deref())?;
    Ok(())
}

/// An authoring operation: writes a residual EXR and returns ordinary scene
/// declarations. The caller supplies the application's single persistent store.
pub fn prepare(
    argument: &str,
    mut cached: impl FnMut(blake3::Hash) -> Option<Vec<u8>>,
    mut publish: impl FnMut(blake3::Hash, &[u8]),
) -> Result<String> {
    let o = options(argument)?;
    let source = std::path::absolute(&o.file)?;
    let output = std::path::absolute(&o.output)?;
    ensure!(
        source != output,
        "environment output must differ from source"
    );
    let scene_dir = resolve_scene_dir(o.scene_dir.as_deref())?;
    let dir = output_directory(&output)?;
    if output_file(&output)? {
        let identity = file_identity(&output)
            .with_context(|| format!("identify environment output {}", output.display()))?;
        let source_identity = file_identity(&source)
            .with_context(|| format!("identify environment source {}", source.display()))?;
        ensure!(
            identity.is_none() || identity != source_identity,
            "environment output must differ from source: {}",
            output.display()
        );
    }
    let source_reference = asset_reference(&source, &scene_dir)?;
    let output_reference = asset_reference(&output, &scene_dir)?;
    let format = image::ImageFormat::from_path(&o.file)
        .with_context(|| format!("identify environment image format for {}", o.file))?;
    let srgb = match o.color_space.as_deref() {
        Some("sRGB") => true,
        Some("Linear Rec.709" | "Non-Color") => false,
        None => !Path::new(&o.file)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("hdr") || e.eq_ignore_ascii_case("exr")),
        _ => anyhow::bail!("unknown color_space"),
    };
    let mut staging = tempfile::Builder::new();
    staging.prefix(".vork-environment-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        staging.permissions(std::fs::Permissions::from_mode(0o666));
    }
    let mut staged = staging
        .tempfile_in(dir)
        .with_context(|| format!("prepare environment output {}", output.display()))?;
    let bytes =
        std::fs::read(&o.file).with_context(|| format!("read environment image {}", o.file))?;
    let decode_image = || -> Result<image::Rgb32FImage> {
        let mut image = crate::hdr::load_from_memory_with_format(&bytes, format)
            .with_context(|| format!("decode environment image {}", o.file))?
            .into_rgb32f();
        if srgb {
            for p in image.pixels_mut() {
                for v in &mut p.0 {
                    *v = vork_scene::v2::srgb_to_linear(*v);
                }
            }
        }
        Ok(image)
    };
    let mut h = blake3::Hasher::new();
    h.update(&bytes);
    h.update(&o.threshold.to_le_bytes());
    h.update(&[srgb as u8]);
    h.update(include_bytes!("environment.rs"));
    let key = h.finalize();
    let decode = |data: &[u8]| -> Option<(image::Rgb32FImage, Option<Sun>)> {
        let w = u32::from_le_bytes(data.get(..4)?.try_into().ok()?);
        let height = u32::from_le_bytes(data.get(4..8)?.try_into().ok()?);
        let n = u32::from_le_bytes(data.get(8..12)?.try_into().ok()?) as usize;
        let sun = serde_json::from_slice(data.get(12..12 + n)?).ok()?;
        let pixels = data.get(12 + n..)?;
        if pixels.len() != w as usize * height as usize * 12 {
            return None;
        }
        let pixels = pixels
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        Some((image::Rgb32FImage::from_raw(w, height, pixels)?, sun))
    };
    let (residual, sun) = if let Some(value) = cached(key).and_then(|d| decode(&d)) {
        value
    } else {
        let image = decode_image()?;
        ensure!(
            image
                .pixels()
                .all(|p| p.0.iter().all(|v| v.is_finite() && *v >= 0.)),
            "environment radiance must be finite and nonnegative"
        );
        let value = split(&image, o.threshold);
        let metadata = serde_json::to_vec(&value.1)?;
        let mut data = Vec::new();
        data.extend(value.0.width().to_le_bytes());
        data.extend(value.0.height().to_le_bytes());
        data.extend((metadata.len() as u32).to_le_bytes());
        data.extend(metadata);
        for v in value.0.as_raw() {
            data.extend(v.to_le_bytes());
        }
        publish(key, &data);
        value
    };
    let full = decode_image()?;
    let mut weighted = image::Rgba32FImage::new(full.width(), full.height());
    for ((dst, full), residual) in weighted
        .pixels_mut()
        .zip(full.pixels())
        .zip(residual.pixels())
    {
        let peak = full.0.into_iter().fold(0f32, f32::max);
        let left = residual.0.into_iter().fold(0f32, f32::max);
        let weight = if peak > 0. { (left / peak).min(1.) } else { 1. };
        *dst = image::Rgba([weight, weight, weight, 1.]);
    }
    {
        use exr::prelude::{Encoding, Image, Layer, SpecificChannels, Vec2, WritableImage};
        let channels = SpecificChannels::rgba(|Vec2(x, y): Vec2<usize>| {
            let p = weighted.get_pixel(x as u32, y as u32);
            (p[0], p[1], p[2], p[3])
        });
        let attributes = sequence_attributes();
        let mut writer = std::io::BufWriter::new(staged.as_file_mut());
        Image::from_layer(Layer::new(
            (weighted.width() as usize, weighted.height() as usize),
            attributes,
            Encoding::SMALL_LOSSLESS,
            channels,
        ))
        .write()
        .to_buffered(&mut writer)
        .with_context(|| format!("write weighted environment EXR {}", output.display()))?;
        writer.flush()
            .with_context(|| format!("flush weighted environment EXR {}", output.display()))?;
    }
    let image_name = format!("{}_image", o.name);
    let weight_name = format!("{}_lighting_weight", o.name);
    let material = format!("{}_radiance", o.name);
    let mut nodes = vec![
        serde_json::json!({"type":"light","name":o.name,"shape":"environment","material":material}),
    ];
    if let Some(s) = sun {
        nodes.push(serde_json::json!({"type":"light","name":format!("{}_sun",o.name),"shape":"sun","visible_camera":false,"rotation":s.rotation,"color":s.color,"energy":s.intensity,"angle":s.angle}));
    }
    let fragment = serde_json::to_string(
        &serde_json::json!({"images":{image_name.clone():{"file":source_reference,"color_space":if srgb {"sRGB"} else {"Linear Rec.709"},"wrap_t":"clamp_to_edge"},weight_name.clone():{"file":output_reference,"color_space":"Non-Color","wrap_t":"clamp_to_edge"}},"materials":{material.clone():{"program":"std/environment_image","inputs":{"image":{"image":image_name},"lighting_weight":{"image":weight_name}}}},"nodes":nodes}),
    )?;
    staged
        .persist(&output)
        .with_context(|| format!("publish environment output {}", output.display()))?;
    Ok(fragment)
}

// Generated EXR sequences use an index clock (one frame per second), recorded
// in the standard EXR header. STEP tracks map source presentation times to it;
// playback therefore does not depend on the destination scene's frame rate.
fn sequence_attributes() -> exr::prelude::LayerAttributes {
    exr::prelude::LayerAttributes {
        frames_per_second: Some((1, 1)),
        ..Default::default()
    }
}

// Follow symlinks and identify hard links without retaining one open file per
// frame. Only missing paths lack an identity; other errors must stop the write.
fn file_identity(path: &Path) -> std::io::Result<Option<(u64, u128)>> {
    vork_inputs::path_file_identity(path)
}

/// The host supplies the opened source files and streams decoded frames; std owns splitting.
pub fn prepare_frames(
    argument: &str,
    inputs: &[std::path::PathBuf],
    times: &[vork_time::Clock],
    mut frame: impl FnMut(&vork_time::Clock) -> Result<image::DynamicImage>,
    mut cached: impl FnMut(blake3::Hash) -> Option<Vec<u8>>,
    mut publish: impl FnMut(blake3::Hash, &[u8]),
) -> Result<String> {
    let o = options(argument)?;
    ensure!(
        !times.is_empty(),
        "environment footage has no displayed frames"
    );
    let output = std::path::absolute(&o.output)?;
    let dir = output_directory(&output)?;

    // Refuse every destination before decoding or writing any frame. Retain
    // the original input identity: prepare() only sees the staged EXR.
    let mut input_identities = std::collections::HashSet::new();
    for input in inputs {
        if let Some(identity) = file_identity(&input)
            .with_context(|| format!("identify environment source {}", input.display()))?
        {
            input_identities.insert(identity);
        }
    }
    let scene_dir = resolve_scene_dir(o.scene_dir.as_deref())?;
    let stem = output
        .file_stem()
        .context("environment output filename")?
        .to_string_lossy();
    let source_pattern = asset_reference(
        &dir.join(format!("{stem}.source.%06d.exr")),
        &scene_dir,
    )?;
    let weight_pattern =
        asset_reference(&dir.join(format!("{stem}.%06d.exr")), &scene_dir)?;
    let names: Vec<_> = (0..times.len())
        .map(|index| {
            [
                format!("{stem}.source.{index:06}.exr"),
                format!("{stem}.{index:06}.exr"),
            ]
        })
        .collect();
    for name in names.iter().flatten() {
        let destination = dir.join(name);
        if output_file(&destination)? {
            let identity = file_identity(&destination).with_context(|| {
                format!("identify environment output {}", destination.display())
            })?;
            ensure!(
                identity.is_none_or(|identity| !input_identities.contains(&identity)),
                "environment output must differ from source: {}",
                destination.display()
            );
        }
    }
    let name = o.name;
    let image_name = format!("{name}_image");
    let weight_name = format!("{name}_lighting_weight");
    let sun_name = format!("{name}_sun");
    let staging = tempfile::Builder::new()
        .prefix(".vork-environment-")
        .tempdir_in(dir)
        .with_context(|| format!("stage environment sequence in {}", dir.display()))?;
    let mut options: serde_json::Value = serde_json::from_str(argument)?;
    options.as_object_mut().unwrap().remove("scene_dir");
    if o.color_space.is_none() {
        options["color_space"] = if Path::new(&o.file)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exr") || e.eq_ignore_ascii_case("hdr"))
        {
            "Linear Rec.709"
        } else {
            "sRGB"
        }
        .into();
    }
    let mut result = None;
    let mut fields = ["rotation", "color", "energy", "angle"].map(|field| (field, Vec::new()));
    let mut clocks = Vec::new();
    for (index, (time, [source_name, weight_name])) in times.iter().zip(&names).enumerate() {
        let source = frame(time)
            .with_context(|| format!("decode environment frame {index} from {}", o.file))?
            .into_rgba32f();
        let staged_source = staging.path().join(source_name);
        {
            use exr::prelude::*;
            let channels = SpecificChannels::rgba(|Vec2(x, y): Vec2<usize>| {
                let p = source.get_pixel(x as u32, y as u32);
                (p[0], p[1], p[2], p[3])
            });
            Image::from_layer(Layer::new(
                (source.width() as usize, source.height() as usize),
                sequence_attributes(),
                Encoding::SMALL_LOSSLESS,
                channels,
            ))
            .write()
            .to_file(&staged_source)
            .with_context(|| {
                format!(
                    "stage environment source {}",
                    dir.join(source_name).display()
                )
            })?;
        }
        options["file"] = serde_json::json!(staged_source);
        options["output"] = serde_json::json!(staging.path().join(weight_name));
        let fragment: serde_json::Value = serde_json::from_str(&prepare(
            &serde_json::to_string(&options)?,
            &mut cached,
            &mut publish,
        )?)?;
        let sun=fragment["nodes"].get(1).cloned().unwrap_or_else(||serde_json::json!({"type":"light","shape":"sun","name":sun_name,"visible_camera":false,"rotation":[0,0,0,1],"color":[0,0,0],"energy":0,"angle":0}));
        for (field, keys) in &mut fields {
            keys.push(serde_json::json!([time, sun[*field]]));
        }
        clocks.push(serde_json::json!([time, index as f64 + 0.5]));
        if result.is_none() {
            let mut first = fragment;
            if first["nodes"].as_array().unwrap().len() == 1 {
                first["nodes"].as_array_mut().unwrap().push(sun);
            }
            result = Some(first);
        }
    }
    let mut result = result.unwrap();
    result["images"][&image_name]["file"] = serde_json::json!(source_pattern);
    result["images"][&weight_name]["file"] = serde_json::json!(weight_pattern);
    let mut tracks=fields.into_iter().map(|(field,keys)|serde_json::json!({"path":["nodes",sun_name,field],"interpolation":"STEP","keys":keys})).collect::<Vec<_>>();
    tracks.push(serde_json::json!({"path":["images",image_name,"time"],"interpolation":"STEP","keys":clocks}));
    tracks.push(serde_json::json!({"path":["images",weight_name,"time"],"interpolation":"STEP","keys":clocks}));
    result["animation"] = serde_json::json!([{"tracks":tracks}]);
    let fragment = serde_json::to_string(&result)?;
    publish_frames(staging.path(), dir, names.iter().flatten())?;
    Ok(fragment)
}

// Back up existing outputs before replacing any of them, so a late publish
// failure can restore them and remove new outputs from this invocation.
fn publish_frames<'a>(
    staging: &Path,
    dir: &Path,
    names: impl Iterator<Item = &'a String>,
) -> Result<()> {
    let backups = staging.join("previous");
    std::fs::create_dir(&backups).context("stage environment output backups")?;
    let entries = names
        .map(|name| {
            let output = dir.join(name);
            let backup = backups.join(name);
            let previous = if output_file(&output)? {
                std::fs::hard_link(&output, &backup)
                    .with_context(|| format!("back up environment output {}", output.display()))?;
                Some(backup)
            } else {
                None
            };
            Ok((staging.join(name), output, previous))
        })
        .collect::<Result<Vec<_>>>()?;
    for (index, (source, output, _)) in entries.iter().enumerate() {
        if let Err(error) = std::fs::rename(source, output) {
            let mut recovery = String::new();
            for (_, output, backup) in entries[..index].iter().rev() {
                let restored = if let Some(backup) = backup {
                    std::fs::rename(backup, output)
                } else {
                    std::fs::remove_file(output)
                };
                if let Err(error) = restored {
                    recovery.push_str(&format!(
                        "; could not restore {}: {error}",
                        output.display()
                    ));
                }
            }
            return Err(error).with_context(|| {
                format!("publish environment output {}{recovery}", output.display())
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_rates_reject_invalid_values_before_decoding() {
        for fps in [
            serde_json::json!("0/1"),
            serde_json::json!("-30000/1001"),
            serde_json::json!("1/0"),
            serde_json::json!("bad"),
        ] {
            let argument =
                serde_json::json!({"file":"missing.mov","output":"weighted.exr","fps":fps})
                    .to_string();
            assert!(
                prepare_frames(
                    &argument,
                    &[],
                    &[0_f32.into()],
                    |_| panic!("invalid rate must be rejected first"),
                    |_| None,
                    |_, _| {}
                )
                .is_err()
            );
            assert!(prepare(&argument, |_| None, |_, _| {}).is_err());
        }
    }
    #[test]
    fn percent_video_name_reaches_decoder() {
        let argument =
            serde_json::json!({"file":"100%clip.mov","output":"weighted.exr"}).to_string();
        let error = prepare_frames(
            &argument,
            &["100%clip.mov".into()],
            &[0_f32.into()],
            |_| anyhow::bail!("decoder reached"),
            |_| None,
            |_, _| {},
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("decoder reached"));
    }
    #[test]
    fn failed_frame_preserves_existing_outputs() -> Result<()> {
        let root = tempfile::tempdir()?;
        let output = root.path().join("weighted.exr");
        let existing = root.path().join("weighted.000000.exr");
        std::fs::write(&existing, b"previous output")?;
        let argument = serde_json::json!({"file":"input.mov","output":output}).to_string();
        let mut decoded = 0;
        let error = prepare_frames(
            &argument,
            &[],
            &[0_f32.into(), 1_f32.into()],
            |_| {
                decoded += 1;
                ensure!(decoded == 1, "bad second frame");
                Ok(image::DynamicImage::ImageRgba32F(image::Rgba32FImage::from_pixel(
                    4, 2, image::Rgba([1., 1., 1., 1.]),
                )))
            },
            |_| None,
            |_, _| {},
        ).unwrap_err();
        assert!(format!("{error:#}").contains("bad second frame"));
        assert_eq!(std::fs::read(existing)?, b"previous output");
        assert_eq!(std::fs::read_dir(root.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn frame_outputs_cannot_overwrite_input_sequence() -> Result<()> {
        let root =
            std::env::temp_dir().join(format!("vork-environment-collision-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        for suffix in ["", ".source"] {
            let input = root.join(format!("weighted{suffix}.000000.exr"));
            let bytes = b"source must survive";
            std::fs::write(&input, bytes)?;
            let argument=serde_json::json!({"file":root.join(format!("weighted{suffix}.%06d.exr")),"output":root.join("weighted.exr")}).to_string();
            let error = prepare_frames(
                &argument,
                &[input.clone()],
                &[0_f32.into()],
                |_| panic!("must reject before decoding"),
                |_| None,
                |_, _| {},
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("output must differ from source"),
                "{error}"
            );
            assert_eq!(std::fs::read(input)?, bytes);
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn frame_outputs_cannot_overwrite_hard_linked_input() -> Result<()> {
        let root =
            std::env::temp_dir().join(format!("vork-environment-hard-link-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let input = root.join("input.000000.exr");
        let bytes = b"source must survive";
        std::fs::write(&input, bytes)?;
        for suffix in ["", ".source"] {
            let destination = root.join(format!("weighted{suffix}.000000.exr"));
            std::fs::hard_link(&input, &destination)?;
            let argument=serde_json::json!({"file":root.join("input.%06d.exr"),"output":root.join("weighted.exr")}).to_string();
            let error = prepare_frames(
                &argument,
                &[input.clone()],
                &[0_f32.into()],
                |_| panic!("must reject before decoding"),
                |_| None,
                |_, _| {},
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("output must differ from source"),
                "{error}"
            );
            assert_eq!(std::fs::read(&input)?, bytes);
            assert_eq!(std::fs::read(&destination)?, bytes);
            std::fs::remove_file(destination)?;
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn core_split_preserves_camera_rgb_and_measured_rgb_energy() -> Result<()> {
        let mut image = image::Rgb32FImage::from_pixel(512, 256, image::Rgb([2., 3., 4.]));
        for y in 120..124 {
            for x in 250..254 {
                image.put_pixel(x, y, image::Rgb([2e6, 1e6, 5e5]));
            }
        }
        let (residual, sun) = split(&image, 10.);
        let sun = sun.context("isolated core")?;
        let mut removed = glam::DVec3::ZERO;
        for y in 0..image.height() {
            let omega = std::f64::consts::TAU / image.width() as f64
                * ((std::f64::consts::PI * y as f64 / image.height() as f64).cos()
                    - (std::f64::consts::PI * (y + 1) as f64 / image.height() as f64).cos());
            for x in 0..image.width() {
                removed += (Vec3::from_array(image.get_pixel(x, y).0)
                    - Vec3::from_array(residual.get_pixel(x, y).0))
                .as_dvec3()
                    * omega;
            }
        }
        let represented = Vec3::from_array(sun.color).as_dvec3() * sun.intensity as f64
            / (sun.angle as f64 * 0.25).cos().powi(2);
        assert!((represented - removed).abs().max_element() < removed.max_element() * 1e-6);
        assert_eq!(residual.get_pixel(0, 0), image.get_pixel(0, 0));
        let root =
            std::env::temp_dir().join(format!("vork-std-environment-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let input = root.join("source.exr");
        let scene_dir = root.join("scene");
        std::fs::create_dir_all(&scene_dir)?;
        let output = scene_dir.join("weighted.exr");
        image.save(&input)?;
        let argument = serde_json::json!({"file":input,"output":output,"scene_dir":scene_dir}).to_string();
        let mut cache = std::collections::HashMap::new();
        let first = prepare(
            &argument,
            |_| None,
            |key, data| {
                cache.insert(key, data.to_vec());
            },
        )?;
        let second = prepare(
            &argument,
            |key| cache.get(&key).cloned(),
            |_, _| panic!("extraction should hit content cache"),
        )?;
        assert_eq!(first, second);
        let weighted = image::open(&output)?.into_rgba32f();
        for ((full, weight), residual) in
            image.pixels().zip(weighted.pixels()).zip(residual.pixels())
        {
            for k in 0..3 {
                assert!((full[k] * weight[0] - residual[k]).abs() < 0.001);
            }
        }
        let fragment: serde_json::Value = serde_json::from_str(&first)?;
        assert_eq!(fragment["nodes"][1]["shape"], "sun");
        assert_eq!(fragment["nodes"][1]["visible_camera"], false);
        assert_eq!(fragment["images"]["environment_image"]["file"], serde_json::json!(Path::new("..").join("source.exr")));
        assert_eq!(fragment["images"]["environment_lighting_weight"]["file"], "weighted.exr");
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn compact_core_outweighs_hot_pixel() -> Result<()> {
        let mut image = image::Rgb32FImage::from_pixel(256, 128, image::Rgb([1.; 3]));
        // A connected source straddling the wrap seam has more power than a
        // hotter pixel in an unrelated part of the sky.
        for x in [254, 255, 0, 1] {
            image.put_pixel(x, 50, image::Rgb([100.; 3]));
        }
        image.put_pixel(100, 60, image::Rgb([200.; 3]));

        let (residual, sun) = split(&image, 10.);
        assert_eq!(residual.get_pixel(100, 60), image.get_pixel(100, 60));
        for x in [254, 255, 0, 1] {
            assert_eq!(residual.get_pixel(x, 50).0, [10.; 3]);
        }
        assert!(sun.context("compact core")?.intensity > 0.);
        Ok(())
    }

    #[test]
    fn broad_and_zero_energy_fields_do_not_create_lights() {
        for rgb in [[0.; 3], [1000.; 3]] {
            let image = image::Rgb32FImage::from_pixel(64, 32, image::Rgb(rgb));
            let (residual, sun) = split(&image, 10.);
            assert_eq!(residual, image);
            assert!(sun.is_none());
        }
    }
    #[test]
    fn frame_preprocessing_preserves_vfr_clock_and_step_lights() -> Result<()> {
        let root =
            std::env::temp_dir().join(format!("vork-std-environment-vfr-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let argument=serde_json::json!({"file":"source.mov","output":root.join("weighted.exr"),"scene_dir":root,"fps":"30000/1001"}).to_string();
        let result = prepare_frames(
            &argument,
            &[],
            &[0_f32.into(), 0.04_f32.into(), 0.15_f32.into()],
            |time| {
                Ok(image::DynamicImage::ImageRgb32F(
                    image::Rgb32FImage::from_pixel(8, 4, image::Rgb([time.as_f32(), 0., 0.])),
                ))
            },
            |_| None,
            |_, _| {},
        )?;
        let fragment: serde_json::Value = serde_json::from_str(&result)?;
        assert_eq!(fragment["images"]["environment_image"]["file"], "weighted.source.%06d.exr");
        assert_eq!(fragment["images"]["environment_lighting_weight"]["file"], "weighted.%06d.exr");
        let tracks = fragment["animation"][0]["tracks"].as_array().unwrap();
        assert_eq!(tracks.len(), 6);
        let clocks = tracks.last().unwrap();
        assert_eq!(clocks["interpolation"], "STEP");
        assert_eq!(clocks["keys"][2][0], serde_json::json!(0.15f32));
        assert!((clocks["keys"][2][1].as_f64().unwrap() - 2.5).abs() < 1e-6);
        assert!(root.join("weighted.000002.exr").exists());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn prepare_accepts_rgbe_radiance_hdr() -> Result<()> {
        let mut pixels = vec![image::Rgb([1.0f32, 2.0, 4.0]); 64 * 32];
        pixels[16 * 64 + 32] = image::Rgb([1000.0, 500.0, 250.0]);
        let mut radiance = Vec::new();
        image::codecs::hdr::HdrEncoder::new(&mut radiance).encode(&pixels, 64, 32)?;
        let rest = radiance
            .strip_prefix(b"#?RADIANCE\n")
            .context("encoded HDR starts with #?RADIANCE")?;
        let mut rgbe = Vec::with_capacity(b"#?RGBE\n".len() + rest.len());
        rgbe.extend_from_slice(b"#?RGBE\n");
        rgbe.extend_from_slice(rest);

        let dir = tempfile::tempdir()?;
        let rad_path = dir.path().join("rad.hdr");
        let rgbe_path = dir.path().join("rgbe.hdr");
        let rad_out = dir.path().join("rad-weight.exr");
        let rgbe_out = dir.path().join("rgbe-weight.exr");
        std::fs::write(&rad_path, &radiance)?;
        std::fs::write(&rgbe_path, &rgbe)?;

        let rad_arg = serde_json::json!({"file": rad_path, "output": rad_out, "scene_dir": dir.path()}).to_string();
        let rgbe_arg = serde_json::json!({"file": rgbe_path, "output": rgbe_out, "scene_dir": dir.path()}).to_string();
        let rad_res: serde_json::Value = serde_json::from_str(&prepare(&rad_arg, |_| None, |_, _| {})?)?;
        let rgbe_res: serde_json::Value = serde_json::from_str(&prepare(&rgbe_arg, |_| None, |_, _| {})?)?;
        assert_eq!(rgbe_res["nodes"], rad_res["nodes"]);
        assert_eq!(
            image::open(&rgbe_out)?.into_rgba32f().into_raw(),
            image::open(&rad_out)?.into_rgba32f().into_raw(),
        );
        Ok(())
    }
}
