//! GPU coverage for the path contribution clamp shared by every accumulation site.
use super::*;

#[test]
#[ignore = "requires Metal/Vulkan and pinned Slang; scripts/ci-tests.py --suite gpu"]
fn clamp_sample_drops_nonfinite_and_keeps_finite_clamp() -> Result<()> {
    let renderer = Renderer::new()?;
    let inf = f32::INFINITY;
    let nan = f32::NAN;
    // [r, g, b, limit] -> (expected rgb, expected scale, expected valid).
    let cases: [([f32; 4], [f32; 3], f32, bool); 13] = [
        // Non-finite input is dropped whatever the limit, including the unclamped direct limit 0.
        ([inf, 0., 0., 10.], [0.; 3], 0., false),
        ([-inf, 1., 1., 10.], [0.; 3], 0., false),
        ([nan, 1., 1., 10.], [0.; 3], 0., false),
        ([inf, 0., 0., 0.], [0.; 3], 0., false),
        ([1., nan, 1., 0.], [0.; 3], 0., false),
        ([inf, -inf, 0., 0.], [0.; 3], 0., false),
        // Finite behaviour is unchanged: below the limit, limit off, and clamped by mean |RGB|.
        ([3., 6., 9., 10.], [3., 6., 9.], 1., true),
        ([300., 600., 900., 0.], [300., 600., 900.], 1., true),
        ([30., 60., 90., 10.], [5., 10., 15.], 1. / 6., true),
        ([-30., 0., 0., 5.], [-15., 0., 0.], 0.5, true),
        ([3e30, 0., 0., 10.], [30., 0., 0.], 1e-29, true),
        ([0., 0., 0., 10.], [0.; 3], 1., true),
        ([3e-28, 6e-28, 9e-28, 1e-28], [0.5e-28, 1e-28, 1.5e-28], 1. / 6., true),
    ];
    let inputs: Vec<[f32; 4]> = cases.iter().map(|c| c.0).collect();
    let source = format!(r#"
import sample_clamp;
[[vk::binding(0,0)]] StructuredBuffer<float4> cases;
[[vk::binding(1,0)]] RWStructuredBuffer<float4> results;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> diagnostics;
[shader("compute")][numthreads(64,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {{
    if(id.x>={count}u) return;
    let c=cases[id.x];
    uint dropped=0u;
    let r=clamp_sample_result(c.xyz,c.w,dropped);
    results[id.x*2u]=float4(r.value,r.scale);
    results[id.x*2u+1u]=float4(clamp_sample(c.xyz,c.w,dropped),r.valid ? 1. : 0.);
    record_dropped_light_samples(diagnostics,dropped);
}}
"#, count = inputs.len());
    let d = &renderer.device;
    let entries: Vec<_> = (0..3).map(|binding| pipelines::buffer_entry(binding,
        wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage {read_only: binding==0})).collect();
    let pipeline = medium::test_pipeline(&renderer, &source, &medium::Native::default(), &entries, (64,1,1))?;
    use wgpu::util::DeviceExt;
    let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("clamp sample cases"), contents: bytemuck::cast_slice(&inputs), usage: wgpu::BufferUsages::STORAGE,
    });
    let bytes = (inputs.len()*2*16) as u64;
    let output = d.create_buffer(&wgpu::BufferDescriptor {label: None, size: bytes,
        usage: wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false});
    let readback = d.create_buffer(&wgpu::BufferDescriptor {label: None, size: bytes,
        usage: wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST, mapped_at_creation: false});
    let mut initial = materials::SHADER_DIAGNOSTICS_INIT;
    initial[vork_slang::registry::DROPPED_LIGHT_SAMPLES_WORD as usize] = u32::MAX - 2;
    let counters = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("drop counters"), contents: bytemuck::cast_slice(&initial),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let counter_readback = d.create_buffer(&wgpu::BufferDescriptor {label: None,
        size: materials::SHADER_DIAGNOSTICS_BYTES,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false});
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {label: None,
        layout: &pipeline.get_bind_group_layout(0), entries: &[
            wgpu::BindGroupEntry {binding: 0, resource: input.as_entire_binding()},
            wgpu::BindGroupEntry {binding: 1, resource: output.as_entire_binding()},
            wgpu::BindGroupEntry {binding: 2, resource: counters.as_entire_binding()},
        ]});
    let mut encoder = d.create_command_encoder(&Default::default());
    {let mut pass = encoder.begin_compute_pass(&Default::default());
     pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);
     pass.dispatch_workgroups(1,1,1);}
    encoder.copy_buffer_to_buffer(&output,0,&readback,0,bytes);
    encoder.copy_buffer_to_buffer(&counters,0,&counter_readback,0,materials::SHADER_DIAGNOSTICS_BYTES);
    let submitted = renderer.queue.submit([encoder.finish()]);
    let (tx,rx) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read,..,move |r| {let _=tx.send(r);});
    let (counter_tx,counter_rx) = std::sync::mpsc::channel();
    counter_readback.map_async(wgpu::MapMode::Read,..,move |r| {let _=counter_tx.send(r);});
    d.poll(wgpu::PollType::Wait {submission_index:Some(submitted),timeout:None})?;
    rx.recv()??;
    counter_rx.recv()??;
    let counter_map = counter_readback.get_mapped_range(..);
    let counts: &[u32] = bytemuck::cast_slice(&counter_map);
    let offset = vork_slang::registry::DROPPED_LIGHT_SAMPLES_WORD as usize;
    assert_eq!(counts[offset], 9, "twelve drops, aggregated in pairs, carry past u32::MAX; finite samples do not count");
    assert_eq!(counts[offset+1], 1);
    renderer.errors.check()?;
    let mapped = readback.get_mapped_range(..);
    let results: &[[f32;4]] = bytemuck::cast_slice(&mapped);
    for (i, ((input, expected, expected_scale, expected_valid), pair)) in cases.iter().zip(results.chunks_exact(2)).enumerate() {
        let clamped = pair[0];
        let scalar = pair[1];
        for k in 0..3 {
            assert!(clamped[k].is_finite() && (clamped[k]-expected[k]).abs() <= 1e-5*expected[k].abs(),
                "clamp_sample_result value case {i} {input:?}: got {clamped:?}, expected {expected:?}");
            assert!(scalar[k].is_finite() && (scalar[k]-expected[k]).abs() <= 1e-5*expected[k].abs(),
                "clamp_sample case {i} {input:?}: got {scalar:?}, expected {expected:?}");
        }
        assert!(clamped[3].is_finite() && (clamped[3]-expected_scale).abs() <= 1e-5*expected_scale.abs(),
            "clamp_sample_result scale case {i} {input:?}: got {}, expected {expected_scale}", clamped[3]);
        assert_eq!(scalar[3] != 0., *expected_valid,
            "clamp_sample_result valid case {i} {input:?}: got {}, expected {expected_valid}", scalar[3]);
    }
    Ok(())
}

fn render_grouped_clamp_scene(
    renderer: &Renderer,
    scene: &serde_json::Value,
    light_groups: Vec<String>,
) -> Result<FrameOutput> {
    let grouped = !light_groups.is_empty();
    let readback = ReadbackOutputs {
        float: FloatOutputs {
            color: true,
            noisy_image: true,
            ..Default::default()
        },
        light_groups: grouped,
        ..Default::default()
    };
    let mut options = InstallOptions::default();
    options.readback = readback;
    options.light_groups = light_groups;
    let installed = renderer.install_with_options(
        test_scene(scene.clone(), std::path::Path::new("."))?,
        std::path::Path::new("."),
        options,
    )?;
    let mut slot = installed.create_frame_slot(renderer, ReadbackPrecision::Float)?;
    slot.submit_outputs(&installed, renderer, 0., readback)?;
    slot.collect(renderer)
}

#[test]
#[ignore = "requires Metal/Vulkan and pinned Slang; scripts/ci-tests.py --suite gpu"]
fn grouped_nonfinite_miss_preserves_earlier_finite_radiance() -> Result<()> {
    let renderer = Renderer::new()?;
    // Left half hits a finite emissive mirror that reflects into a non-finite
    // environment (secondary miss). Right half misses directly into the same
    // non-finite environment with a camera-visible sun present (primary miss
    // constituent split). Both halves must match light groups OFF.
    let scene = serde_json::json!({
        "version": 2,
        "programs": {
            "bad_sky": {
                "source": "struct Inputs {}; float3 environment(EnvironmentContext ctx, Inputs inputs) { return float3(1e25); }"
            }
        },
        "materials": {
            "bad_sky": {"program": "bad_sky"},
            "panel": {
                "lightgroup": "panel",
                "inputs": {
                    "base_weight": 1,
                    "base_color": [1, 1, 1],
                    "base_metalness": 1,
                    "specular_weight": 1,
                    "specular_roughness": 0,
                    "emission_luminance": 1,
                    "emission_color": [0.6, 0.3, 0.1]
                }
            }
        },
        "buffers": {
            "p": {"type": "vec3", "data": [[-4, -4, 0], [0, -4, 0], [0, 4, 0], [-4, 4, 0]]},
            "n": {"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]]},
            "idx": {"type": "u32", "data": [0, 1, 2, 0, 2, 3]}
        },
        "geometry": {
            "half_quad": {"attributes": {"POSITION": "p", "NORMAL": "n"}, "indices": "idx"}
        },
        "nodes": [
            {
                "type": "camera",
                "translation": [0, 0, 3],
                "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 2}}
            },
            {"type": "mesh", "name": "panel", "geometry": "half_quad", "materials": ["panel"]},
            {
                "type": "light",
                "shape": "environment",
                "material": "bad_sky",
                "energy": 1e20,
                "lightgroup": "sky"
            },
            {
                "type": "light",
                "shape": "sun",
                "rotation": [0, 0, 0, 1],
                "angle": 0.1,
                "color": [0.2, 0.4, 0.8],
                "energy": 1,
                "visible_camera": true,
                "lightgroup": "sun"
            }
        ],
        "render": {
            "resolution": [8, 4],
            "background": "environment",
            "settings": {
                "integrator": "path",
                "samples": 1,
                "denoiser": null
            }
        }
    });

    let ungrouped = render_grouped_clamp_scene(&renderer, &scene, Vec::new())?;
    let grouped = render_grouped_clamp_scene(
        &renderer,
        &scene,
        vec!["panel".into(), "sky".into(), "sun".into()],
    )?;

    assert!(
        ungrouped.timing.dropped_light_samples >= 32,
        "every pixel must trigger the non-finite miss clamp: {:?}",
        ungrouped.timing
    );
    assert_eq!(
        ungrouped.timing.dropped_path_samples, 0,
        "ungrouped baseline must not drop path samples: {:?}",
        ungrouped.timing
    );
    assert_eq!(
        grouped.timing.dropped_light_samples,
        ungrouped.timing.dropped_light_samples,
        "grouped dropped light sample count must match ungrouped"
    );
    assert_eq!(
        grouped.timing.dropped_path_samples, 0,
        "grouped non-finite miss must not poison path samples: {:?}",
        grouped.timing
    );
    let g_inv = grouped.timing.invalid_pixels.get("camera").expect("grouped camera invalid pixels");
    let u_inv = ungrouped.timing.invalid_pixels.get("camera").expect("ungrouped camera invalid pixels");
    assert_eq!(g_inv.count, u_inv.count, "grouped invalid pixel count must match ungrouped");
    assert_eq!(g_inv.coordinates, u_inv.coordinates, "grouped invalid pixel coordinates must match ungrouped");

    let ungrouped_rgb = ungrouped.noisy_rgba.as_ref().expect("ungrouped noisy_rgba");
    let grouped_rgb = grouped.noisy_rgba.as_ref().expect("grouped noisy_rgba");
    assert_eq!(ungrouped_rgb.len(), grouped_rgb.len());
    let panel_lg = grouped.light_groups.get("panel").expect("panel light group");
    let sky_lg = grouped.light_groups.get("sky").expect("sky light group");
    let sun_lg = grouped.light_groups.get("sun").expect("sun light group");
    for y in 0..4usize {
        for x in 0..8usize {
            let idx = y * 8 + x;
            let u = ungrouped_rgb[idx];
            let g = grouped_rgb[idx];
            for c in 0..3 {
                assert!(
                    g[c].is_finite() && (g[c] - u[c]).abs() <= 1e-4 * u[c].abs().max(1.),
                    "pixel ({x},{y}) ch {c}: grouped={g:?} vs ungrouped={u:?}"
                );
                let lg_sum = panel_lg[idx][c] + sky_lg[idx][c] + sun_lg[idx][c];
                assert!(
                    lg_sum.is_finite() && (lg_sum - g[c]).abs() <= 1e-4 * g[c].abs().max(1.),
                    "pixel ({x},{y}) ch {c}: light group sum {lg_sum} != beauty {}",
                    g[c]
                );
            }
            assert_eq!(sky_lg[idx], [0., 0., 0.], "dropped sky must write zero at ({x},{y})");
            if x <= 1 {
                assert!(
                    g[0] >= 0.59 && g[1] >= 0.29 && g[2] >= 0.09,
                    "panel pixel ({x},{y}) lost earlier finite emission: {g:?}"
                );
                assert!(
                    (panel_lg[idx][0] - 0.6).abs() < 1e-3
                        && (panel_lg[idx][1] - 0.3).abs() < 1e-3
                        && (panel_lg[idx][2] - 0.1).abs() < 1e-3,
                    "panel light group lost finite emission at ({x},{y}): {:?}",
                    panel_lg[idx]
                );
            } else if x >= 6 {
                assert_eq!([g[0], g[1], g[2]], [0., 0., 0.], "dropped primary miss should be zero at ({x},{y}): {g:?}");
                assert_eq!(panel_lg[idx], [0., 0., 0.], "primary miss panel group must be zero at ({x},{y})");
                assert_eq!(sun_lg[idx], [0., 0., 0.], "dropped primary sun split must write zero at ({x},{y})");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Metal/Vulkan and pinned Slang; scripts/ci-tests.py --suite gpu"]
fn grouped_nonfinite_medium_analytic_preserves_earlier_finite_radiance() -> Result<()> {
    let renderer = Renderer::new()?;
    // Scattering world medium with finite emission and an emissive backdrop, plus
    // a point light whose analytic 1/r^2 contribution overflows f32 to +Inf in
    // resolve_segment_light. Grouped and ungrouped renders must agree and keep
    // all earlier finite emission.
    let scene = serde_json::json!({
        "version": 2,
        "programs": {
            "fog": {"source": include_str!("../tests/fixtures/fog-constant.slang")}
        },
        "materials": {
            "backdrop": {
                "lightgroup": "backdrop",
                "inputs": {
                    "base_weight": 0,
                    "specular_weight": 0,
                    "emission_luminance": 1,
                    "emission_color": [0.4, 0.2, 0.1]
                }
            }
        },
        "buffers": {
            "p": {"type": "vec3", "data": [[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]]},
            "n": {"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]]},
            "idx": {"type": "u32", "data": [0, 1, 2, 0, 2, 3]}
        },
        "geometry": {
            "wall": {"attributes": {"POSITION": "p", "NORMAL": "n"}, "indices": "idx"}
        },
        "nodes": [
            {
                "type": "camera",
                "translation": [0, 0, 3],
                "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 0.02}}
            },
            {"type": "mesh", "name": "wall", "geometry": "wall", "materials": ["backdrop"]},
            {
                "type": "light",
                "shape": "environment",
                "energy": 0,
                "lightgroup": "sky",
                "medium": {
                    "program": "fog",
                    "inputs": {"scattering": [0.5, 0.5, 0.5], "emission": [0.2, 0.3, 0.4]}
                }
            },
            {
                "type": "light",
                "shape": "point",
                "translation": [0, 0, 1.5],
                "radius": 0,
                "energy": 1e37,
                "color": [1, 1, 1],
                "lightgroup": "lamp"
            }
        ],
        "render": {
            "resolution": [8, 8],
            "background": [0, 0, 0],
            "settings": {
                "integrator": "path",
                "samples": 2,
                "denoiser": null
            }
        }
    });

    let ungrouped = render_grouped_clamp_scene(&renderer, &scene, Vec::new())?;
    let grouped = render_grouped_clamp_scene(
        &renderer,
        &scene,
        vec!["backdrop".into(), "lamp".into(), "sky".into(), "ungrouped".into()],
    )?;

    assert!(
        ungrouped.timing.dropped_light_samples > 0,
        "test must trigger non-finite medium analytic clamp: {:?}",
        ungrouped.timing
    );
    assert_eq!(
        ungrouped.timing.dropped_path_samples, 0,
        "ungrouped baseline must not drop path samples: {:?}",
        ungrouped.timing
    );
    assert_eq!(
        grouped.timing.dropped_light_samples,
        ungrouped.timing.dropped_light_samples,
        "grouped dropped light sample count must match ungrouped"
    );
    assert_eq!(
        grouped.timing.dropped_path_samples, 0,
        "grouped non-finite medium analytic term must not poison path samples: {:?}",
        grouped.timing
    );
    let g_inv = grouped.timing.invalid_pixels.get("camera").expect("grouped camera invalid pixels");
    let u_inv = ungrouped.timing.invalid_pixels.get("camera").expect("ungrouped camera invalid pixels");
    assert_eq!(g_inv.count, u_inv.count, "grouped invalid pixel count must match ungrouped");
    assert_eq!(g_inv.coordinates, u_inv.coordinates, "grouped invalid pixel coordinates must match ungrouped");

    let ungrouped_rgb = ungrouped.noisy_rgba.as_ref().expect("ungrouped noisy_rgba");
    let grouped_rgb = grouped.noisy_rgba.as_ref().expect("grouped noisy_rgba");
    assert_eq!(ungrouped_rgb.len(), grouped_rgb.len());
    let backdrop_lg = grouped.light_groups.get("backdrop").expect("backdrop light group");
    let sky_lg = grouped.light_groups.get("sky").expect("sky light group");
    let lamp_lg = grouped.light_groups.get("lamp").expect("lamp light group");
    let ungrouped_lg = grouped.light_groups.get("ungrouped").expect("ungrouped light group");
    let mut dropped_lamp_pixels = 0usize;
    for (idx, (u, g)) in ungrouped_rgb.iter().zip(grouped_rgb).enumerate() {
        for c in 0..3 {
            assert!(
                g[c].is_finite() && (g[c] - u[c]).abs() <= 1e-4 * u[c].abs().max(1.),
                "pixel {idx} ch {c}: grouped={g:?} vs ungrouped={u:?}"
            );
            let lg_sum = backdrop_lg[idx][c] + sky_lg[idx][c] + lamp_lg[idx][c] + ungrouped_lg[idx][c];
            assert!(
                lg_sum.is_finite() && (lg_sum - g[c]).abs() <= 1e-4 * g[c].abs().max(1.),
                "pixel {idx} ch {c}: light group sum {lg_sum} != beauty {}",
                g[c]
            );
        }
        assert!(lamp_lg[idx].iter().all(|v| v.is_finite()), "lamp light group non-finite at pixel {idx}");
        if lamp_lg[idx] == [0., 0., 0.] {
            dropped_lamp_pixels += 1;
        }
        assert!(
            backdrop_lg[idx][0] + ungrouped_lg[idx][0] > 0.01
                && backdrop_lg[idx][1] + ungrouped_lg[idx][1] > 0.01
                && backdrop_lg[idx][2] + ungrouped_lg[idx][2] > 0.01,
            "pixel {idx} lost finite medium/backdrop emission: backdrop={:?} ungrouped={:?}",
            backdrop_lg[idx],
            ungrouped_lg[idx]
        );
    }
    assert!(
        dropped_lamp_pixels > 0,
        "expected dropped medium analytic samples to leave zero lamp contribution on affected pixels"
    );
    Ok(())
}
