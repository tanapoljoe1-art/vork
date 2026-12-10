//! Packed proposal for one published emission field. Dense and sparse field
//! producers provide the same (tile address, emission bound) pairs. A tile is
//! a rectangular block of cells; edge tiles can have smaller physical volume.

use anyhow::{Result, ensure};

pub(crate) fn tile_width(dims: [u32; 3]) -> u32 {
    dims.into_iter().max().unwrap().div_ceil(8).max(1)
}

pub(crate) struct EmissionTile {
    pub address: u32,
    pub cells: u32,
    pub bound: f32,
}

/// GPU records in address order for both inverse-CDF and point-PDF lookup.
/// The CDF endpoints are the authoritative probabilities (also after rounding).
pub(crate) fn tile_distribution(
    tiles: impl IntoIterator<Item = EmissionTile>,
) -> Result<Vec<[u32; 2]>> {
    let tiles = tiles.into_iter();
    let mut sums = Vec::with_capacity(tiles.size_hint().0.min(1 << 16));
    let mut total = 0.0;
    for tile in tiles {
        ensure!(
            tile.bound.is_finite() && tile.bound >= 0.0 && tile.cells > 0,
            "invalid emission bound or empty volume tile"
        );
        if tile.bound == 0.0 {
            continue;
        }
        ensure!(
            sums.last()
                .is_none_or(|&(address, _)| address < tile.address),
            "emitting tiles must have unique, ascending addresses"
        );
        // All cells in the volume share a world-space Jacobian. It cancels
        // during normalization and is applied when converting the PDF to m^-3.
        total += f64::from(tile.bound) * f64::from(tile.cells);
        sums.push((tile.address, total));
    }
    // path_sampler.sample_unit draws the centers of 2^23 equal bins. Snap
    // boundaries to bin edges so replay measures the discrete draw exactly.
    // Reserve one bin for each remaining positive tile, including partial edges.
    const BINS: usize = 1 << 23;
    let count = sums.len();
    ensure!(count <= BINS, "more emitting tiles than path sample bins");
    let mut previous = 0;
    Ok(sums
        .into_iter()
        .enumerate()
        .map(|(index, (address, sum))| {
            let nearest = ((sum / total) * BINS as f64).round() as usize;
            let end = nearest.clamp(previous + 1, BINS - (count - index - 1));
            previous = end;
            [address, (end as f32 / BINS as f32).to_bits()]
        })
        .collect())
}

pub(crate) struct DenseTile {
    pub address: u32,
    pub origin: [u32; 3],
    pub end: [u32; 3],
    pub cells: u32,
}

/// Enumerate a dense publication's tiles in address order without packing a CDF.
/// Each tile carries its address, half-open local cell range, and cell count.
pub(crate) fn dense_tile_specs(
    dims: [u32; 3],
    width: u32,
) -> Result<impl ExactSizeIterator<Item = DenseTile>> {
    ensure!(
        width > 0 && dims.iter().all(|&n| n > 0),
        "invalid dense emission grid dimensions"
    );
    let counts = dims.map(|n| n.div_ceil(width));
    let tile_count = counts
        .into_iter()
        .try_fold(1u32, u32::checked_mul)
        .ok_or_else(|| anyhow::anyhow!("volume emission tile count overflow"))?;
    dims.map(|n| n.min(width))
        .into_iter()
        .try_fold(1u32, u32::checked_mul)
        .ok_or_else(|| anyhow::anyhow!("volume emission tile size overflow"))?;
    Ok((0..tile_count).map(move |address| {
        let origin = [
            address % counts[0],
            address / counts[0] % counts[1],
            address / counts[0] / counts[1],
        ]
        .map(|n| n * width);
        let end: [u32; 3] = std::array::from_fn(|i| origin[i].saturating_add(width).min(dims[i]));
        let cells = (end[0] - origin[0]) * (end[1] - origin[1]) * (end[2] - origin[2]);
        DenseTile {
            address,
            origin,
            end,
            cells,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run_kernel(r: &crate::Renderer, kernel: &str, words: &[u32]) -> Result<Vec<f32>> {
        use crate::{medium, pipelines};
        let input = crate::init(
            &r.device,
            "emission proposal",
            bytemuck::cast_slice(words),
            wgpu::BufferUsages::STORAGE,
        );
        let entries = [
            pipelines::buffer_entry(
                0,
                wgpu::ShaderStages::COMPUTE,
                wgpu::BufferBindingType::Storage { read_only: false },
            ),
            pipelines::buffer_entry(
                1,
                wgpu::ShaderStages::COMPUTE,
                wgpu::BufferBindingType::Storage { read_only: true },
            ),
        ];
        let pipeline =
            medium::test_pipeline(r, kernel, &medium::Native::default(), &entries, (64, 1, 1))?;
        let output = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
            ],
        });
        let mut encoder = r.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        r.queue.submit([encoder.finish()]);
        crate::emitter_weights::tests::read(r, &output)
    }

    #[test]
    #[ignore = "requires pinned Slang and a GPU"]
    fn dark_partial_corner_is_reachable_and_has_reverse_density() -> Result<()> {
        let dims = [57; 3];
        let width = tile_width(dims);
        let records = tile_distribution(dense_tile_specs(dims, width)?.map(|tile| {
            let lower_endpoint = if tile.origin == [56; 3] { 0. } else { 1. };
            EmissionTile {
                address: tile.address,
                cells: tile.cells,
                bound: lower_endpoint + 0.001,
            }
        }))?;
        let words = [records.len() as u32, 57, 57, 57, width]
            .into_iter()
            .chain(records.into_iter().flatten())
            .collect::<Vec<_>>();
        let kernel = r#"
import volume_emission;
import path_sampler;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[[vk::binding(1,0)]] StructuredBuffer<uint> words;
export uint medium_word(uint index) { return words[index]; }
[shader("compute")][numthreads(64,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    let p=volume_emission_proposal(0u);
    float3 point;
    let pdf=p.sample(sample_unit(0xffffffffu),float3(.5),1.,point);
    result[id.x]=float4(all(point==float3(56.5)) ? 1. : 0.,pdf,p.pdf(float3(56.5),1.),0.);
}
"#;
        let data = run_kernel(&crate::Renderer::new()?, kernel, &words)?;
        assert_eq!(&data[..3], &[1., 1. / 8388608., 1. / 8388608.]);
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang and a GPU"]
    fn proposal_pdf_matches_replay_in_scaled_world_space() -> Result<()> {
        use crate::Renderer;
        let r = Renderer::new()?;
        let kernel = r#"
import volume_emission;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[[vk::binding(1,0)]] StructuredBuffer<uint> words;
export uint medium_word(uint index) { return words[index]; }
[shader("compute")][numthreads(64,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    let p=volume_emission_proposal(0u);
    let cell=emission_cell_volume(p.grid_cells,float3x3(2.,0.,0.,0.,3.,0.,0.,0.,4.));
    float3 point;
    let pdf=p.sample((float(id.x)+.5)/64.,float3(.375,.5,.5),cell,point);
    let chord=emission_chord(float3(0.),float3(.5,0.,0.),10.);
    result[id.x]=float4(point.x,pdf,p.pdf(point,cell),chord);
}
"#;
        // Five cells in X, two occupied tiles, with a partial tile at the boundary.
        let words = [2, 5, 1, 1, 2, 0, 0.25f32.to_bits(), 2, 1f32.to_bits()];
        let data = run_kernel(&r, kernel, &words)?;
        for (i, sample) in data.chunks_exact(4).enumerate() {
            let mass_per_cell = if i < 16 { 0.25 / 2. } else { 0.75 };
            assert_eq!(sample[0] < 2., i < 16);
            assert!((sample[1] - mass_per_cell / (8. * 24. / 5.)).abs() < 1e-7);
            assert_eq!(sample[1], sample[2]);
            assert_eq!(sample[3], 4.);
        }
        Ok(())
    }
    #[test]
    fn extreme_weights_keep_a_draw_for_every_positive_tile() -> Result<()> {
        for peak in 0..5 {
            let records = tile_distribution((0..5).map(|address| EmissionTile {
                address,
                cells: 1,
                bound: if address == peak {
                    f32::MAX
                } else {
                    f32::MIN_POSITIVE
                },
            }))?;
            let mut start = 0.;
            for [_, bits] in records {
                let end = f32::from_bits(bits) * 8388608.;
                assert_eq!(end.fract(), 0.);
                assert!(start + 0.5 < end);
                start = end;
            }
            assert_eq!(start, 8388608.);
        }
        Ok(())
    }

    #[test]
    fn partial_edge_tile_has_smaller_volume() -> Result<()> {
        let cdf = tile_distribution(dense_tile_specs([5, 1, 1], 2)?.map(|tile| EmissionTile {
            address: tile.address,
            cells: tile.cells,
            bound: if tile.origin[0] >= 2 { 1. } else { 0. },
        }))?;
        assert_eq!([cdf[0][0], cdf[1][0]], [1, 2]);
        assert!((f32::from_bits(cdf[0][1]) - 2. / 3.).abs() <= 0.5 / 8388608.);
        assert_eq!(f32::from_bits(cdf[1][1]), 1.);
        Ok(())
    }
    #[test]
    fn dense_tile_specs_enumerate_geometry_and_reject_invalid_grids() -> Result<()> {
        let specs = dense_tile_specs([5, 3, 1], 2)?.collect::<Vec<_>>();
        assert_eq!(specs.len(), 6);
        assert_eq!(specs[0].address, 0);
        assert_eq!((specs[0].origin, specs[0].end, specs[0].cells), ([0, 0, 0], [2, 2, 1], 4));
        assert_eq!(specs[2].address, 2);
        assert_eq!((specs[2].origin, specs[2].end, specs[2].cells), ([4, 0, 0], [5, 2, 1], 2));
        assert_eq!(specs[5].address, 5);
        assert_eq!((specs[5].origin, specs[5].end, specs[5].cells), ([4, 2, 0], [5, 3, 1], 1));
        assert!(dense_tile_specs([5, 0, 1], 2).is_err());
        assert!(dense_tile_specs([5, 1, 1], 0).is_err());
        assert!(dense_tile_specs([u32::MAX, u32::MAX, 1], 1).is_err());
        assert!(dense_tile_specs([u32::MAX, u32::MAX, 1], u32::MAX).is_err());
        Ok(())
    }
    #[test]
    fn edge_tile_mass_and_reverse_probability_agree() -> Result<()> {
        let tile = |address, cells, bound| EmissionTile {
            address,
            cells,
            bound,
        };
        let entries = tile_distribution([tile(0, 8, 1.), tile(1, 8, 0.), tile(2, 2, 4.)])?;
        assert_eq!(entries, [[0, 0.5f32.to_bits()], [2, 1f32.to_bits()]]);
        assert!(tile_distribution([tile(0, 4, 0.)])?.is_empty());
        Ok(())
    }
}
