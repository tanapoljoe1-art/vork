//! Material images keep their file precision: 16-bit integer and float channels
//! reach shading from 16-bit textures, 8-bit channels from 8-bit textures.
use super::*;
use serde_json::{Value, json};

fn directory(name: &str) -> Result<PathBuf> {
    let base = std::env::temp_dir().join(format!("vork-texture-precision-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&base)?;
    Ok(base)
}

/// An emission-only quad filling a `width`x`height` orthographic frame with
/// `image` (nearest texels unless `filter` names a min filter).
fn emission_scene(width: u32, height: u32, image: Value) -> Value {
    let aspect = height as f32 / width as f32;
    json!({"version":2,
        "composition":{"space":"3d","view":{"program":"std/standard","inputs":{}}},"render":{"dither":false,"resolution":[width,height],"background":[0,0,0],"settings":{"integrator":"raster","samples":1,"reflections":"environment"}},
        "images":{"source":image},
        "materials":{"m":{"inputs":{"base_weight":0,"specular_weight":0,"emission_luminance":1,
            "emission_color":{"image":"source"}}}},
        "buffers":{"p":{"type":"vec3","data":[[-1,-aspect,0],[1,-aspect,0],[1,aspect,0],[-1,aspect,0]]},
            "uv":{"type":"vec2","data":[[0,1],[1,1],[1,0],[0,0]]},
            "n":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1],[0,0,1]]},
            "i":{"type":"u32","data":[0,1,2,0,2,3]}},
        "geometry":{"quad":{"attributes":{"POSITION":"p","NORMAL":"n","TEXCOORD_0":"uv"},"indices":"i"}},
        "nodes":[{"type":"mesh","geometry":"quad","materials":["m"]},
            {"type":"camera","translation":[0,0,3],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2}}}]})
}

/// Scene-linear RGBA before the view transform.
fn render_linear(r: &Renderer, scene: Value, base: &Path) -> Result<Vec<[f32; 4]>> {
    let scene = r.install(vork_scene::v2::from_test_value(scene)?, base)?;
    let mut frame = scene.create_frame_slot(r, ReadbackPrecision::Float)?;
    frame.submit_outputs(&scene, r, 0., ReadbackOutputs {
        float: FloatOutputs { color: true, ..Default::default() },
        ..Default::default()
    })?;
    frame.collect(r)?.linear_rgba.context("linear colour readback")
}

fn nearest(file: &str, color_space: &str) -> Value {
    json!({"file":file,"color_space":color_space,"mag_filter":"nearest","min_filter":"nearest"})
}

fn distinct(row: &[[f32; 4]]) -> usize {
    let mut values: Vec<u32> = row.iter().map(|p| p[0].to_bits()).collect();
    values.sort_unstable();
    values.dedup();
    values.len()
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn sixteen_bit_png_gradient_keeps_more_than_256_levels() -> Result<()> {
    let r = crate::test_renderer()?;
    let base = directory("png16")?;
    let width = 1024u32;
    let codes: Vec<u16> = (0..width).map(|x| ((x as f64 * 65535. / (width - 1) as f64).round()) as u16).collect();
    image::ImageBuffer::<image::Luma<u16>, _>::from_raw(width, 1, codes.clone()).unwrap().save(base.join("ramp16.png"))?;
    let bytes: Vec<u8> = codes.iter().map(|c| ((u32::from(*c) + 128) / 257) as u8).collect();
    image::GrayImage::from_raw(width, 1, bytes).unwrap().save(base.join("ramp8.png"))?;
    let row = |pixels: Vec<[f32; 4]>| pixels[..width as usize].to_vec();
    for (color_space, decode) in [("Non-Color", false), ("sRGB", true)] {
        let sixteen = row(render_linear(&r, emission_scene(width, 4, nearest("ramp16.png", color_space)), &base)?);
        let eight = row(render_linear(&r, emission_scene(width, 4, nearest("ramp8.png", color_space)), &base)?);
        eprintln!("{color_space}: 16-bit ramp {} levels, 8-bit ramp {} levels", distinct(&sixteen), distinct(&eight));
        assert!(distinct(&eight) <= 256, "{color_space}: 8-bit control has {} levels", distinct(&eight));
        assert!(distinct(&sixteen) > 900, "{color_space}: 16-bit ramp kept only {} levels", distinct(&sixteen));
        let mut error = 0f32;
        for (x, p) in sixteen.iter().enumerate() {
            let v = f32::from(codes[x]) / 65535.;
            let expected = if decode { texture_source::decode_srgb(v) } else { v };
            // Half-float texture and colour target: 11 significant bits.
            error = error.max((p[0] - expected).abs() / expected.max(1. / 64.));
            assert!(p[0] == p[1] && p[1] == p[2], "grey stays grey: {p:?}");
        }
        assert!(error < 2e-3, "{color_space}: 16-bit ramp relative error {error}");
    }
    std::fs::remove_dir_all(base)?;
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn float_exr_and_hdr_values_above_one_render_above_one() -> Result<()> {
    let r = crate::test_renderer()?;
    let base = directory("float")?;
    // Exact in RGBE as well as binary32; 1e6 clamps to the half-float maximum.
    let values = [0.25f32, 1.5, 4., 16., 300., 1000., 60000., 1e6];
    let width = values.len();
    exr::prelude::write_rgb_file(base.join("ramp.exr"), width, 1, |x, _| (values[x], values[x] * 0.5, values[x] * 2.))?;
    image::Rgb32FImage::from_fn(width as u32, 1, |x, _| image::Rgb([values[x as usize]; 3])).save(base.join("ramp.hdr"))?;
    for (file, tolerance) in [("ramp.exr", 2e-3f32), ("ramp.hdr", 1e-2)] {
        // Float files default to linear (Blender's default colour space for .exr/.hdr).
        let image = json!({"file":file,"mag_filter":"nearest","min_filter":"nearest"});
        let pixels = render_linear(&r, emission_scene(width as u32, 2, image), &base)?;
        for (x, value) in values.iter().enumerate() {
            let expected = if file.ends_with("exr") { [*value, value * 0.5, value * 2.] } else { [*value; 3] };
            for (channel, expected) in expected.into_iter().enumerate() {
                let expected = expected.min(constants::HALF_FLOAT_MAX);
                let got = pixels[x][channel];
                assert!((got - expected).abs() <= tolerance * expected, "{file} texel {x} channel {channel}: {got}, expected {expected}");
            }
        }
    }
    std::fs::remove_dir_all(base)?;
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn float_mips_average_values_above_one() -> Result<()> {
    let r = crate::test_renderer()?;
    let base = directory("mips")?;
    // A one-texel 0/8 checker minified 16x: only the filtered mip chain gives 4.
    exr::prelude::write_rgb_file(base.join("checker.exr"), 128, 128, |x, y| {
        let v = if (x + y) % 2 == 0 { 8f32 } else { 0. };
        (v, v, v)
    })?;
    image::ImageBuffer::<image::Luma<u16>, _>::from_fn(128, 128, |x, y| image::Luma([if (x + y) % 2 == 0 { 65535 } else { 0 }]))
        .save(base.join("checker.png"))?;
    for (file, expected) in [("checker.exr", 4f32), ("checker.png", 0.5)] {
        let image = json!({"file":file,"color_space":"Non-Color"});
        let pixels = render_linear(&r, emission_scene(8, 8, image), &base)?;
        for p in &pixels {
            assert!((p[0] - expected).abs() < 0.02 * expected, "{file}: minified checker {p:?}, expected {expected}");
        }
    }
    std::fs::remove_dir_all(base)?;
    Ok(())
}

#[test]
fn half_texels_expand_decode_and_clamp() -> Result<()> {
    use gltf::image::{Data, Format};
    let f16 = |bits: u16| half::f16::from_bits(bits).to_f32();
    let la16 = Data { width: 1, height: 1, format: Format::R16G16, pixels: [32768u16, 65535].iter().flat_map(|v| v.to_ne_bytes()).collect() };
    let texels = materials::half_texels(&la16, true)?;
    let grey = texture_source::decode_srgb(32768. / 65535.);
    assert!((f16(texels[0]) - grey).abs() < 1e-3 && texels[0] == texels[1] && texels[1] == texels[2]);
    assert_eq!(f16(texels[3]), 1., "alpha is never sRGB-decoded");
    let rgb = Data { width: 1, height: 1, format: Format::R32G32B32FLOAT, pixels: [-2f32, 3.5, 1e9].iter().flat_map(|v| v.to_ne_bytes()).collect() };
    let texels = materials::half_texels(&rgb, false)?;
    assert_eq!(texels.iter().map(|t| f16(*t)).collect::<Vec<_>>(), [-2., 3.5, constants::HALF_FLOAT_MAX, 1.]);
    let nan = Data { width: 1, height: 1, format: Format::R32G32B32FLOAT, pixels: [f32::NAN, 0., 0.].iter().flat_map(|v| v.to_ne_bytes()).collect() };
    assert!(materials::half_texels(&nan, false).is_err());
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn integer16_material_formats_follow_adapter_support() -> Result<()> {
    use wgpu::{Features, TextureFormat::*, TextureFormatFeatureFlags, TextureUsages};

    let r = crate::test_renderer()?;
    let base = directory("formats")?;
    let slots = Default::default();
    let mut textures = materials::TextureInstaller::new(&r, &slots);
    image::ImageBuffer::from_pixel(4, 4, image::Luma([12573u16])).save(base.join("r.png"))?;
    image::ImageBuffer::from_pixel(4, 4, image::LumaA([12573u16, 31380])).save(base.join("rg.png"))?;
    image::ImageBuffer::from_pixel(4, 4, image::Rgb([12573u16, 31380, 65535])).save(base.join("rgb.png"))?;
    for (file, unorm, half) in [
        ("r.png", R16Unorm, R16Float),
        ("rg.png", Rg16Unorm, Rg16Float),
        ("rgb.png", Rgba16Unorm, Rgba16Float),
    ] {
        let format = r.adapter.get_texture_format_features(unorm);
        let supported = r.device.features().contains(
            Features::TEXTURE_FORMAT_16BIT_NORM | Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
        ) && format.flags.contains(TextureFormatFeatureFlags::FILTERABLE) && format.allowed_usages.contains(
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT
        );
        for srgb in [false, true] {
            let view = textures.file_image(base.join(file), srgb)?;
            let actual = view.texture().format();
            eprintln!("{:?}: {file}, sRGB={srgb}, {actual:?}", r.adapter_info.backend);
            assert_eq!(actual, if supported && !srgb { unorm } else { half });
            assert_eq!(view.texture().mip_level_count(), 3);
        }
    }
    r.errors.check()?;
    std::fs::remove_dir_all(base)?;
    Ok(())
}

#[test]
fn unorm16_mip_support_resolution_and_receipt_validation() -> Result<()> {
    use wgpu::{Features, TextureFormat::*, TextureFormatFeatureFlags, TextureFormatFeatures, TextureUsages};

    let full = TextureFormatFeatures {
        allowed_usages: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT,
        flags: TextureFormatFeatureFlags::FILTERABLE,
    };
    let required = Features::TEXTURE_FORMAT_16BIT_NORM | Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;

    // Missing either required device feature disables all 16-bit unorm mips.
    for features in [
        Features::empty(),
        Features::TEXTURE_FORMAT_16BIT_NORM,
        Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
    ] {
        let support = materials::Unorm16MipSupport::from_target(features, |_| full);
        assert_eq!(support.bits(), 0);
        for format in [R16Unorm, Rg16Unorm, Rgba16Unorm] {
            assert!(!support.supports(format));
        }
    }

    // Per-format filtering and usage requirements are resolved independently.
    let partial = materials::Unorm16MipSupport::from_target(required, |format| match format {
        R16Unorm => full,
        Rg16Unorm => TextureFormatFeatures { flags: TextureFormatFeatureFlags::empty(), ..full },
        Rgba16Unorm => TextureFormatFeatures {
            allowed_usages: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            ..full
        },
        _ => full,
    });
    assert!(partial.supports(R16Unorm));
    assert!(!partial.supports(Rg16Unorm));
    assert!(!partial.supports(Rgba16Unorm));
    assert!(!partial.supports(R16Float));
    assert!(!partial.supports(Rg16Float));
    assert!(!partial.supports(Rgba8Unorm));

    for bits in 0u8..=0b111 {
        assert_eq!(materials::Unorm16MipSupport::from_bits(bits)?.bits(), bits);
    }
    for invalid in [0b1000u8, 0xff] {
        assert!(materials::Unorm16MipSupport::from_bits(invalid).is_err());
    }

    // Receipt validation rejects masks claiming unorm16 support without device features.
    let base = pollster::block_on(Renderer::create_device(
        DeviceNeeds::ALL, DeviceMode::Noop(NoopWork::Recipes), Default::default(), None,
    ))?;
    let mut caps = disk_cache::RasterCapabilities::capture(&base.adapter, &base.device);
    assert!(caps.unorm16_mips(Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES).is_err());
    caps.unorm16_mips = 0;
    assert_eq!(caps.unorm16_mips(Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)?.bits(), 0);
    caps.unorm16_mips = 0b101;
    assert_eq!(caps.unorm16_mips(required)?.bits(), 0b101);
    caps.unorm16_mips = 0b1000;
    assert!(caps.unorm16_mips(required).is_err());

    // Serialized receipts missing unorm16_mips are refused instead of silently defaulting.
    let mut json_caps = serde_json::to_value(&caps)?;
    json_caps.as_object_mut().unwrap().remove("unorm16_mips");
    assert!(serde_json::from_value::<disk_cache::RasterCapabilities>(json_caps).is_err());
    Ok(())
}

#[test]
fn setup_recipe_replay_uses_captured_unorm16_mip_capabilities() -> Result<()> {
    use wgpu::Features;

    let base = pollster::block_on(Renderer::create_device(
        DeviceNeeds::ALL, DeviceMode::Noop(NoopWork::Recipes), Default::default(), None,
    ))?;
    let template = disk_cache::RasterCapabilities::capture(&base.adapter, &base.device);
    let enabled = Features::from_bits(template.enabled_features).expect("valid enabled features");
    assert!(enabled.contains(
        Features::TEXTURE_FORMAT_16BIT_NORM | Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
    ));
    assert_eq!(template.unorm16_mips, 0b111);

    let mut catalogues = std::collections::BTreeSet::new();
    for mask in [0b000u8, 0b001, 0b101, 0b111] {
        let mut caps_json = serde_json::to_value(&template)?;
        caps_json["unorm16_mips"] = json!(mask);
        let caps: disk_cache::RasterCapabilities = serde_json::from_value(caps_json)?;

        let renderer = pollster::block_on(Renderer::create_device(
            DeviceNeeds::ALL, DeviceMode::Noop(NoopWork::Recipes), Default::default(), Some((&caps, false)),
        ))?;
        let capture = renderer.recipe_capture.clone().expect("recipe recorder");
        materials::warm_high_precision_mips(&renderer);

        // R16Float and Rg16Float are always warmed.
        assert!(renderer.pipelines.high_precision_mips[0].get().is_some());
        assert!(renderer.pipelines.high_precision_mips[1].get().is_some());
        // R16Unorm, Rg16Unorm, Rgba16Unorm follow the captured capability mask,
        // never the permissive Noop adapter.
        for bit in 0..3 {
            let expected = (mask & (1 << bit)) != 0;
            assert_eq!(
                renderer.pipelines.high_precision_mips[2 + bit].get().is_some(),
                expected,
                "mask={mask:#05b}, unorm bit={bit}",
            );
        }
        assert!(catalogues.insert(*capture.catalogue()?.as_bytes()), "mask={mask:#05b} reused another catalogue digest");
    }
    assert_eq!(catalogues.len(), 4);
    Ok(())
}
