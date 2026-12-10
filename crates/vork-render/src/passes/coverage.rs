//! Per-view storage requested by live coverage image reads. The camera writes
//! into the composition word table so coverage consumes no extra Metal binding.
use crate::*;
use vork_slang::registry::*;
use std::collections::BTreeMap;

#[derive(Clone)]
pub(crate) struct Coverage {
    pub buffer: wgpu::Buffer,
    pub header: u32,
    pub ranks: Option<u32>,
    pub overflow_nodes: u32,
    pub masks: BTreeMap<String, u32>,
    clear_start: u64,
}

impl Coverage {
    pub fn new(s: &InstalledScene, r: &Renderer, render: &vork_scene::Render, size: [u32; 2], prefix: u64) -> Result<Option<Self>> {
        let mut channels = compositor::coverage_reads(&s.compositor, &render.compositor);
        if channels.is_empty() { return Ok(None); }

        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let ranked = channels.remove("object_index_coverage");
        // Header: rank plane, overflow heads, allocator, overflow nodes, node
        // capacity, number of masks. Each mask describes a float sum, an AOV
        // index or membership bitset, and the length of that bitset.
        let header = u32::try_from(prefix / 4)?;
        let mut params = vec![0u32; COV_HEADER_WORDS + COV_MASK_WORDS * channels.len()];
        params[COV_HEADER_MASKS] = channels.len() as u32;
        let mut masks = BTreeMap::new();
        for (i, key) in channels.iter().enumerate() {
            let desc = COV_HEADER_WORDS + i * COV_MASK_WORDS;
            if let Some(name) = key.strip_prefix("coverage_aov:") {
                params[desc + COV_MASK_AOV] = 1 + u32::try_from(render.aovs.iter().position(|a| a.name == name).context("coverage AOV missing")?)?;
            } else {
                let ids = key.strip_prefix("coverage_ids:").context("coverage membership")?.split(',').filter(|s| !s.is_empty())
                    .map(str::parse::<u32>).collect::<Result<Vec<_>, _>>()?;
                let start = params.len();
                let words = ids.iter().copied().filter(|id| *id <= vork_limits::MAX_OBJECT_ID).max().map_or(0, |id| id / 32 + 1);
                params[desc + COV_MASK_IDS] = header + start as u32;
                params[desc + COV_MASK_ID_WORDS] = words;
                params.resize(start + words as usize, 0);
                for id in ids.into_iter().filter(|id| *id / 32 < words) {
                    params[start + (id / 32) as usize] |= 1 << (id % 32);
                }
            }
        }
        let clear_start = prefix + params.len() as u64 * 4;
        let mut end = clear_start / 4;
        let mut reserve = |count: u64| -> Result<u32> {
            let at = end;
            end = end.checked_add(count).context("coverage address overflow")?;
            Ok(u32::try_from(at)?)
        };
        let ranks = if ranked {
            params[COV_HEADER_RANKS] = reserve(pixels * (COV_RANKS * COV_PAIR_WORDS) as u64)?;
            params[COV_HEADER_HEADS] = reserve(pixels)?;
            params[COV_HEADER_ALLOCATOR] = reserve(1)?;
            // Four inline IDs cover most pixels. Additional distinct IDs use
            // a shared sparse pool and remain eligible for every later rank.
            let nodes = pixels.div_ceil(64).max(1024).max(u64::from(s.reservations.coverage_nodes));
            params[COV_HEADER_NODES] = reserve(nodes * COV_NODE_WORDS as u64)?;
            params[COV_HEADER_CAPACITY] = u32::try_from(nodes)?;
            Some(params[COV_HEADER_RANKS])
        } else { None };
        for (i, key) in channels.into_iter().enumerate() {
            let at = reserve(pixels)?;
            params[COV_HEADER_WORDS + i * COV_MASK_WORDS + COV_MASK_SUM] = at;
            masks.insert(key, at);
        }
        let bytes = end * 4;
        gpu_memory::storage_binding(&r.device.limits(), "raster coverage", bytes, "reduce resolution or requested coverage planes")?;
        let sequence_copy = if s.render.settings.integrator.denoiser().is_some_and(|d| d.sequence) {
            wgpu::BufferUsages::COPY_SRC
        } else {
            wgpu::BufferUsages::empty()
        };
        let buffer = gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some("camera composition weights and coverage"), size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | sequence_copy, mapped_at_creation: false,
        });
        r.queue.write_buffer(&buffer, prefix, bytemuck::cast_slice(&params));
        Ok(Some(Self { buffer, header, ranks, overflow_nodes:params[COV_HEADER_CAPACITY], masks, clear_start }))
    }

    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.buffer, self.clear_start, None);
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires real GPU and pinned Slang"]
fn coverage_at_each_progressive_reply() -> Result<()> {
    use serde_json::json;
    let renderer = Renderer::new()?;
    let mut input = vork_scene::v2::with_test_settings(
        include_str!("../../../../scenes/nodes/program-aovs.json"),
        r#"{"samples":8,"pinhole_instant":false}"#,
    )?;
    input["render"]["motion_blur"] = json!({"shutter":1});
    input["render"]["resolution"] = json!([9,9]);
    input["nodes"][0]["pass_index"] = json!(12);
    let source = input["programs"]["aovs"]["source"].as_str().unwrap()
        .replace("inputs.heat,ctx.TEXCOORD_0.x", "inputs.heat,100000.");
    input["programs"]["aovs"]["source"] = json!(source);
    input["programs"]["check"] = json!({"source":r#"import vork;
struct Inputs { Image ranks; Image mask; Image heat; };
float4 composite(CompositeContext ctx, Inputs i) {
    int2 p=int2(ctx.uv*ctx.size);
    return float4(compositor_coverage(i.ranks,p,0u).coverage, compositor_load(i.mask,p).x,
        compositor_load(i.heat,p).x/100000.,1.);
}"#});
    input["composition"]["compositor"] = json!([{"material":{"program":"check","inputs":{
        "ranks":{"channel":"object_index_coverage"},"mask":{"coverage":{"object_index":[12]}},
        "heat":{"channel":"aov:heat","resolve":"coverage"}
    }}}]);
    let scene = renderer.install(vork_scene::v2::from_test_value(input)?, std::path::Path::new("."))?;
    let render = |slot: &mut FrameSlot, window| -> Result<_> {
        slot.sample_window = window;
        slot.submit_outputs(&scene, &renderer, 0.25, ReadbackOutputs {
            float: FloatOutputs { color: true, ..Default::default() }, ..Default::default()
        })?;
        Ok(slot.collect(&renderer)?.linear_rgba.unwrap())
    };
    let mut slot = scene.create_frame_slot(&renderer, ReadbackPrecision::Float)?;
    let reference = render(&mut slot, None)?;
    for (first, end) in [(0,1),(1,4),(4,8)] {
        let pixels = render(&mut slot, Some(crate::shot::SampleWindow {first,end,budget:8, denoise: None}))?;
        assert_eq!(pixels[40], [1.;4], "center at {end} samples");
        if end == 8 { assert_eq!(pixels, reference); }
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires real GPU and pinned Slang"]
fn retry_keeps_accepted_coverage() -> Result<()> {
    use crate::shot::SampleWindow;
    use serde_json::json;

    let renderer = Renderer::new()?;
    let mut input = vork_scene::v2::with_test_settings(
        include_str!("../../../../scenes/nodes/program-aovs.json"),
        r#"{"samples":8,"pinhole_instant":false}"#,
    )?;
    input["render"]["motion_blur"] = json!({"shutter":1});
    input["render"]["resolution"] = json!([9,9]);
    input["nodes"][0]["pass_index"] = json!(600);
    input["materials"]["veil"] = json!({"program":"std/openpbr","opacity":"transmittance",
        "inputs":{"geometry_opacity":0.01}});
    for id in 1..=32 {
        input["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","name":format!("veil{id}"),
            "geometry":"tile","materials":["veil"],"translation":[0,0,0.01 * id as f32],"pass_index":id}));
    }
    // The opaque tile hides the stack only at the first shutter sample.
    let first_time = 0.25 + (crate::sampling::shutter_time(0, 8) - 0.5) / 12.;
    input["animation"] = json!([{"tracks":[{"path":["nodes","Generated","translation"],
        "keys":[[first_time-0.005,[0,0,0]],[first_time,[0,0,1]],[first_time+0.005,[0,0,0]]]}]}]);
    input["programs"]["check"] = json!({"source":r#"import vork;
struct Inputs { Image ranks; Image mask; };
float4 composite(CompositeContext ctx, Inputs i) {
    int2 p=int2(ctx.uv*ctx.size);
    let a=compositor_coverage(i.ranks,p,0u);
    let b=compositor_coverage(i.ranks,p,1u);
    return float4(a.id==600u?a.coverage:-1.,b.id==32u?b.coverage:-1.,compositor_load(i.mask,p).x,1.);
}"#});
    input["composition"]["compositor"] = json!([{"material":{"program":"check","inputs":{
        "ranks":{"channel":"object_index_coverage"},"mask":{"coverage":{"object_index":[600]}}
    }}}]);
    let mut scene = renderer.install(vork_scene::v2::from_test_value(input)?, std::path::Path::new("."))?;
    let mut slot = scene.create_frame_slot(&renderer, ReadbackPrecision::Float)?;
    let outputs = ReadbackOutputs { float: FloatOutputs { color: true, ..Default::default() }, ..Default::default() };
    let mut render = |window| -> Result<_> {
        slot.sample_window = window;
        let before = scene.reservations.coverage_nodes;
        let pixels = scene.render_frame_readback(&renderer, &mut slot, 0.25, outputs)?.unpack()?.linear_rgba.unwrap();
        Ok((pixels, scene.reservations.coverage_nodes > before))
    };
    let (prefix, _) = render(Some(SampleWindow { first: 0, end: 1, budget: 8, denoise: None }))?;
    assert_eq!(prefix[40][2], 1.);
    let (retried, grew) = render(Some(SampleWindow { first: 1, end: 8, budget: 8, denoise: None }))?;
    assert!(grew, "continuation must exhaust the ranked-ID pool");
    let (reference, grew_again) = render(None)?;
    assert!(!grew_again);
    assert!(reference[40][0] > 0. && reference[40][1] > 0.);
    assert_eq!(retried, reference);
    Ok(())
}
