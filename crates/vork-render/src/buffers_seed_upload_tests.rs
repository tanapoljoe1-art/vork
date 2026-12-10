use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::Result;

use super::{ProgramBuffers, SeedBuffers};

fn busy_work(r: &crate::Renderer) -> wgpu::Buffer {
    let shader = r.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("seed upload busy queue probe"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var<storage, read_write> out_words: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var acc = id.x ^ 0x9e3779b9u;
    for (var i = 0u; i < 131072u; i = i + 1u) {
        acc = acc * 1664525u + 1013904223u + i;
    }
    out_words[id.x & 63u] = acc;
}
"#
            .into(),
        ),
    });
    let output = r.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("seed upload busy output"),
        size: 256,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let pipeline = r.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("seed upload busy pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind_group = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("seed upload busy bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: output.as_entire_binding(),
        }],
    });
    let mut encoder = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(65535, 1, 1);
    }
    r.queue.submit([encoder.finish()]);
    output
}

fn read_words(r: &crate::Renderer, buffer: &wgpu::Buffer, offsets: &[u64]) -> Result<Vec<u32>> {
    let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("seed upload verify readback"),
        size: (offsets.len() * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = r.device.create_command_encoder(&Default::default());
    for (index, &offset) in offsets.iter().enumerate() {
        encoder.copy_buffer_to_buffer(buffer, offset, &readback, (index * 4) as u64, 4);
    }
    let submission = crate::command_finish::Segments::submit(&r.queue, encoder);
    let (send, receive) = std::sync::mpsc::sync_channel(1);
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = send.send(result);
    });
    r.wait(Some(submission))?;
    receive.recv()??;
    let words = bytemuck::cast_slice(&readback.get_mapped_range(..)).to_vec();
    Ok(words)
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn large_seed_pages_bound_staging_memory_and_preserve_data() -> Result<()> {
    let r = crate::test_renderer()?;
    let page_bytes = 96usize * 1024 * 1024;
    let page_words = page_bytes / 4;
    let sample_offsets: [u64; 6] = [
        0,
        crate::upload::CHUNK_BYTES as u64,
        (crate::upload::CHUNK_BYTES * 2) as u64,
        64 * 1024 * 1024,
        (64 + 16) * 1024 * 1024,
        (page_bytes - 4) as u64,
    ];
    let mut pages = Vec::with_capacity(2);
    for page_index in 0..2u32 {
        let mut words = vec![0u32; page_words];
        for (sample_index, &byte_offset) in sample_offsets.iter().enumerate() {
            let word_index = (byte_offset / 4) as usize;
            words[word_index] = 0x5eed_0000 ^ (page_index << 8) ^ (sample_index as u32);
        }
        pages.push(words);
    }
    let seed = SeedBuffers {
        declarations: ProgramBuffers {
            storage: Vec::new(),
            initial_identity: BTreeMap::new(),
            bindings: BTreeMap::new(),
        },
        pages,
    };

    let dest_bytes = (page_bytes * 2) as u64;
    let max_staging = (crate::upload::CHUNK_BYTES * 2) as u64;

    // Cold ring on a busy device: two consecutive 96 MiB pages (>64 MiB each)
    // must never exceed destination bytes + the 2-slot reusable staging ring.
    let _busy = busy_work(&r);
    let cold_budget =
        wgpu::optional_allocations::Budget::new(dest_bytes + max_staging, || Some(u64::MAX));
    let start = Instant::now();
    let gpu_pages = cold_budget
        .run(|| seed.reserve(&r))
        .map_err(|e| {
            anyhow::anyhow!(
                "large seed upload exceeded bounded staging cap ({} MiB dest + {} MiB ring): {e}",
                dest_bytes / (1024 * 1024),
                max_staging / (1024 * 1024),
            )
        })??;
    let cold_reserve_ms = start.elapsed().as_secs_f64() * 1000.0;
    let cold_used = cold_budget.used();
    assert!(
        cold_used <= dest_bytes + max_staging,
        "live memory ({cold_used} bytes) exceeded destination + bounded ring ({} bytes)",
        dest_bytes + max_staging
    );
    eprintln!(
        "CASE_BUSY_COLD_2x96: reserve_ms={cold_reserve_ms:.2}, used={} MiB, dest={} MiB, staging={} MiB",
        cold_used / (1024 * 1024),
        dest_bytes / (1024 * 1024),
        cold_used.saturating_sub(dest_bytes) / (1024 * 1024),
    );

    // Verify uploaded sentinel words across every 16 MiB and 64 MiB boundary.
    for (page_index, buffer) in gpu_pages.iter().enumerate() {
        let actual = read_words(&r, buffer, &sample_offsets)?;
        let expected: Vec<u32> = (0..sample_offsets.len())
            .map(|sample_index| 0x5eed_0000 ^ ((page_index as u32) << 8) ^ (sample_index as u32))
            .collect();
        assert_eq!(actual, expected, "page {page_index} sentinel mismatch");
    }
    drop(gpu_pages);
    r.wait(None)?;

    // Warm ring on a subsequent upload: reuses the two staging slots with zero
    // additional staging allocations.
    let warm_budget = wgpu::optional_allocations::Budget::new(dest_bytes, || Some(u64::MAX));
    let t0 = Instant::now();
    let warm_pages = warm_budget
        .run(|| seed.reserve(&r))
        .map_err(|e| anyhow::anyhow!("warm ring reuse allocated extra staging memory: {e}"))??;
    let warm_reserve_ms = t0.elapsed().as_secs_f64() * 1000.0;
    r.wait(None)?;
    let warm_drained_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(warm_budget.used(), dest_bytes);
    eprintln!(
        "CASE_IDLE_WARM_2x96: reserve_ms={warm_reserve_ms:.2}, drained_ms={warm_drained_ms:.2}, used={} MiB, extra_staging=0 MiB",
        warm_budget.used() / (1024 * 1024),
    );
    drop(warm_pages);
    r.wait(None)?;
    Ok(())
}
