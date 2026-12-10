//! Dense publication adapter for the grid-independent emission proposal.
use super::*;
pub(super) type SparseProposals = std::collections::BTreeMap<(u32, Vec<u32>), Vec<[u32; 2]>>;

fn publish_emission(r: &Renderer, table: &wgpu::Buffer, destination: u32, entries: &[[u32; 2]]) {
    let start = u64::from(destination) * 4;
    if !entries.is_empty() {
        r.queue.write_buffer(table, start + 20, bytemuck::cast_slice(entries));
    }
    r.queue.write_buffer(table, start, bytemuck::bytes_of(&(entries.len() as u32)));
}

pub(crate) enum TilePayload {
    Emission(Vec<[u32;2]>),
    Extinction(Vec<u32>),
}
pub(crate) struct TileCertificate {
    pub extinction: bool,
    pub material: String,
    pub report_failure: std::sync::Once,
    pub evaluator: std::sync::Arc<vork_slang::MediumBoundsEvaluator>,
    pub cache: std::sync::Mutex<Option<(Vec<u32>, Result<TilePayload>)>>,
    pub words: Vec<Option<u32>>,
    pub ranges: std::collections::BTreeMap<usize, vork_slang::MediumInputRange>,
    pub grids: Vec<(String, usize)>,
    pub temporal_slots: std::collections::BTreeSet<usize>,
    pub destination: u32,
    pub dims: [u32; 3],
    pub world: Option<(Vec3, Vec3)>,
    pub times: [f32; 2],
}
struct TileReduction {
    name: String,
    dims: [u32; 3],
    groups: [u32; 3],
    params: wgpu::Buffer,
    range: wgpu::Buffer,
    readback_offset: u64,
}

pub(super) struct TiledFields {
    pub(super) emitters: Vec<TileCertificate>,
    tiles: Vec<TileReduction>,
    tile_pipeline: Option<wgpu::ComputePipeline>,
}

impl TiledFields {
    pub(super) fn install(
        r: &Renderer,
        scene: &Scene,
        buffers: &ProgramBuffers,
        fields: &[Field],
        range_words: usize,
        emitters: Vec<TileCertificate>,
    ) -> Result<(Self, u64)> {
        let mut tiles = Vec::new();
        let mut bytes = (fields.len() * range_words * 4) as u64;
        for field in fields {
            let dims = scene.buffers[&field.name].dims.unwrap();
            if !emitters
                .iter()
                .any(|e| e.dims == dims && e.grids.iter().any(|(name, slot)| name == &field.name && !e.temporal_slots.contains(slot)))
            {
                continue;
            }
            let width = crate::volume_emission::tile_width(dims);
            let groups = dims.map(|n| n.div_ceil(width));
            let size = 8 * u64::from(groups.into_iter().product::<u32>());
            let first = u32::try_from(field.destinations[0] / 4 + 2)?;
            let params = init(
                &r.device,
                "emission tile field",
                bytemuck::cast_slice(&[
                    dims[0],
                    dims[1],
                    dims[2],
                    width,
                    first,
                    buffers.bindings[&field.name].width,
                    0,
                    0,
                ]),
                wgpu::BufferUsages::UNIFORM,
            );
            let range = crate::gpu_memory::buffer(
                &r.device,
                &wgpu::BufferDescriptor {
                    label: Some("emission tile ranges"),
                    size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            );
            tiles.push(TileReduction {
                name: field.name.clone(),
                dims,
                groups,
                params,
                range,
                readback_offset: bytes,
            });
            bytes += size;
        }
        let tile_pipeline = (!tiles.is_empty()).then(|| {
            let shader = crate::timing::shader_module(
                &r.device,
                wgpu::ShaderModuleDescriptor {
                    label: Some("emission tile reduction"),
                    source: wgpu::ShaderSource::Wgsl(include_str!("emission_tiles.wgsl").into()),
                },
            );
            r.compiler.compute(&wgpu::ComputePipelineDescriptor {
                label: Some("emission tile reduction"),
                layout: None,
                module: &shader,
                entry_point: Some("reduce"),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Ok((
            Self {
                emitters,
                tiles,
                tile_pipeline,
            },
            bytes,
        ))
    }
    pub(super) fn encode(
        &self,
        r: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        table: &wgpu::Buffer,
        readback: &wgpu::Buffer,
    ) {
        if let Some(pipeline) = &self.tile_pipeline {
            let layout = pipeline.get_bind_group_layout(0);
            for tile in &self.tiles {
                let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("emission field"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: table.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: tile.range.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: tile.params.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(tile.groups[0], tile.groups[1], tile.groups[2]);
                drop(pass);
                encoder.copy_buffer_to_buffer(
                    &tile.range,
                    0,
                    readback,
                    tile.readback_offset,
                    tile.range.size(),
                );
            }
        }
    }
    pub(super) fn publish(
        &self,
        r: &Renderer,
        table: &wgpu::Buffer,
        ranges: &[u32],
        values: &std::collections::BTreeMap<&str, [u32; 2]>,
        sparse: Option<&std::collections::BTreeMap<String, crate::sparse_volume::Channel>>,
        sparse_proposals: &mut SparseProposals,
    ) {
        for emitter in &self.emitters {
            // The bounds, input envelopes and transform domain define the
            // proposal completely. Sessions can reuse it after a repeated seek
            // while each still writes to its own frame's material table.
            let mut signature = Vec::new();
            let mut local = Vec::new();
            let mut sparse_guide = false;
            for (name, slot) in &emitter.grids {
                let global = values[name.as_str()];
                signature.extend(global);
                if !emitter.extinction && let Some(channel) = sparse.and_then(|fields| fields.get(name))
                    && channel.live_scalar_dims == Some(emitter.dims) {
                    let tiles = channel.emission_ranges.get_or_init(||
                        crate::vdb::tiles::emission_ranges(&channel.words, emitter.dims));
                    signature.extend_from_slice(tiles);
                    local.push((*slot, tiles.as_slice()));
                    sparse_guide = true;
                    continue;
                }
                // A temporal descriptor samples both generations at displaced positions.
                // Only the global union certifies both reads.
                if emitter.temporal_slots.contains(slot) {
                    continue;
                }
                if let Some(field) = self
                    .tiles
                    .iter()
                    .find(|f| f.name == *name && f.dims == emitter.dims)
                {
                    let start = field.readback_offset as usize / 4;
                    let tile_ranges = &ranges[start..start + field.range.size() as usize / 4];
                    signature.extend_from_slice(tile_ranges);
                    local.push((*slot, tile_ranges));
                }
            }
            let sparse_key = sparse_guide.then(|| (emitter.destination, signature.clone()));
            if let Some(entries) = sparse_key.as_ref().and_then(|key| sparse_proposals.get(key)) {
                publish_emission(r, table, emitter.destination, entries);
                continue;
            }
            let mut cache = emitter.cache.lock().unwrap();
            if !cache.as_ref().is_some_and(|(old, _)| *old == signature) {
                let mut words = emitter.words.clone();
                for (name, slot) in &emitter.grids {
                    let [lo, hi] = values[name.as_str()];
                    words[slot + 4] = Some(lo);
                    words[slot + 5] = Some(hi);
                }
                let world = emitter
                    .world
                    .map(|(lo, hi)| std::array::from_fn(|i| [lo[i], hi[i]]));
                let distribution = if emitter.extinction {
                    Ok(TilePayload::Extinction(dense_majorants(emitter, &words, &local, world)))
                } else {
                    dense_emission(emitter, &words, &local, world, sparse_guide).map(TilePayload::Emission)
                };
                // An unprovable emitter retains segment sampling. Clearing the count
                // also invalidates an earlier generation after a seek or input edit.
                if let Err(error) = &distribution {
                    emitter.report_failure.call_once(|| crate::warnings::dropped(
                        "volume_emission_proposal",
                        serde_json::json!({"material": emitter.material}),
                        format!("volume emission uses segment sampling: {error:#}"),
                    ));
                }
                *cache = Some((signature, distribution));
            }
            let start = u64::from(emitter.destination) * 4;
            let entries = match cache.as_ref().unwrap().1.as_ref() {
                Ok(TilePayload::Extinction(bounds)) => {
                    r.queue.write_buffer(table,start,bytemuck::cast_slice(bounds));
                    continue;
                }
                Ok(TilePayload::Emission(entries)) => entries.as_slice(),
                Err(_) => &[],
            };
            publish_emission(r, table, emitter.destination, entries);
            if let Some(key) = sparse_key {
                sparse_proposals.insert(key, entries.to_vec());
            }
        }
    }
}

fn dense_emission(
    emitter: &TileCertificate,
    words: &[Option<u32>],
    local: &[(usize, &[u32])],
    world: Option<[[f32; 2]; 3]>,
    sparse_guide: bool,
) -> Result<Vec<[u32; 2]>> {
    // Tile proofs refine the optional carrier-wide emission certificate.
    if emitter.evaluator.emission_bound(
        words, &emitter.ranges, [[-1., 1.]; 3], world, emitter.times,
    ).is_ok_and(|bound| bound == 0.) {
        return Ok(Vec::new());
    }
    let dims = emitter.dims;
    let width = crate::volume_emission::tile_width(dims);
    let mut certified_ranges = emitter.ranges.clone();
    // The lower snapshot guides advected fields. A uniform component keeps
    // support for light newly visible at the other shutter endpoint.
    let specs = crate::volume_emission::dense_tile_specs(dims, width)?;
    let mut tiles = Vec::with_capacity(specs.len());
    let mut approximate = sparse_guide;
    let mut peak = 0.0f32;
    for tile in specs {
        let pos = std::array::from_fn(|i| {
            [
                2. * tile.origin[i] as f32 / dims[i] as f32 - 1.,
                2. * tile.end[i] as f32 / dims[i] as f32 - 1.,
            ]
        });
        for &(slot, tile_ranges) in local {
            let offset = tile.address as usize * 2;
            let (lo, hi) = crate::medium::sparse_sample_range(
                f32::from_bits(tile_ranges[offset]),
                f32::from_bits(tile_ranges[offset + 1]),
            );
            certified_ranges.insert(
                slot,
                vork_slang::MediumInputRange::GridTile {
                    position: pos,
                    values: [lo, hi],
                },
            );
        }
        let certified = (!sparse_guide).then(|| emitter.evaluator.emission_bound(
            words, &certified_ranges, pos, world, emitter.times,
        )).and_then(Result::ok);
        let bound = certified.unwrap_or_else(|| {
            approximate = true;
            emitter.evaluator.emission_guide(words, &certified_ranges, pos, world, emitter.times)
                .unwrap_or(1.)
        });
        peak = peak.max(bound);
        tiles.push(crate::volume_emission::EmissionTile {
            address: tile.address,
            cells: tile.cells,
            bound,
        });
    }
    if approximate {
        for tile in &mut tiles {
            tile.bound = if peak == 0. { 1. } else { tile.bound / peak + 0.001 };
        }
    }
    crate::volume_emission::tile_distribution(tiles)
}

/// Reduction tiles intersecting a closed interval of sample coordinates. On
/// an exact tile face either neighbor may be selected by rounded arithmetic.
fn reduction_span(interval: [f32; 2], cells: u32, width: u32) -> std::ops::RangeInclusive<u32> {
    let last = i64::from(cells.div_ceil(width) - 1);
    let project = |p: f32| (f64::from(p) + 1.) * 0.5 * f64::from(cells) / f64::from(width);
    let low = (project(interval[0]).ceil() as i64 - 1).clamp(0, last);
    let high = (project(interval[1]).floor() as i64).clamp(0, last);
    low as u32..=high as u32
}

/// Each reduction tile includes the interpolation halo. Union tiles across
/// the entire padded Cartesian cell. A warped lookup can only use its local
/// range when its whole coordinate interval lies inside that same cell.
fn dense_majorants(
    proof: &TileCertificate,
    words: &[Option<u32>],
    local: &[(usize, &[u32])],
    world: Option<[[f32; 2]; 3]>,
) -> Vec<u32> {
    let dims = proof.dims;
    let width = crate::volume_emission::tile_width(dims);
    let counts = dims.map(|n| n.div_ceil(width));
    use vork_slang::registry::{SPATIAL_CELLS, SPATIAL_SIDE as SIDE};
    let step = 2. / SIDE as f32;
    (0..SPATIAL_CELLS).map(|cell| {
        let coord = [cell % SIDE, (cell / SIDE) % SIDE, cell / (SIDE * SIDE)];
        let pos = coord.map(|i| [-1. + (i as f32 - 0.25) * step, -1. + (i as f32 + 1.25) * step]);
        let span: [_; 3] = std::array::from_fn(|axis| reduction_span(pos[axis], dims[axis], width));
        let mut ranges = proof.ranges.clone();
        for &(slot, values) in local {
            let mut low = f32::INFINITY;
            let mut high = f32::NEG_INFINITY;
            for z in span[2].clone() {
                for y in span[1].clone() {
                    for x in span[0].clone() {
                        let offset = (2 * (x + counts[0] * (y + counts[1] * z))) as usize;
                        low = low.min(f32::from_bits(values[offset]));
                        high = high.max(f32::from_bits(values[offset + 1]));
                    }
                }
            }
            let (low, high) = crate::medium::sparse_sample_range(low, high);
            ranges.insert(slot, vork_slang::MediumInputRange::GridTile {
                position: pos,
                values: [low.min(0.), high.max(0.)],
            });
        }
        proof.evaluator.extinction_bound(words, &ranges, pos, world, proof.times)
            .unwrap_or(f32::MAX).to_bits()
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires pinned Slang"]
    fn coarse_emission_error_still_certifies_tiles() -> Result<()> {
        let abi = crate::programs::abi();
        let source = r#"
            struct Inputs {};
            MediumCoefficients medium(MediumContext c, Inputs i) {
                MediumCoefficients m;
                float x = c.position.x;
                m.emission = float3(1. / (0.5 + x * (x + 0.125)));
                return m;
            }
        "#;
        let program = vork_slang::Compiler::discover().compile_medium(
            &abi, source, std::path::Path::new("tile-emission.slang"), "tileemission",
        )?;
        let mut emitter = TileCertificate {
            extinction: false,
            material: "tile-emission".into(),
            evaluator: program.bounds_evaluator(&abi)?.into(),
            dims: [2, 1, 1],
            times: [0., 0.],
            destination: 0,
            world: None,
            words: Vec::new(),
            ranges: Default::default(),
            grids: Vec::new(),
            temporal_slots: Default::default(),
            report_failure: std::sync::Once::new(),
            cache: Default::default(),
        };
        // Across zero, interval multiplication admits a negative lower bound
        // for x*(x+0.125). Each half of the carrier proves the denominator positive.
        assert!(emitter.evaluator.emission_bound(
            &[], &emitter.ranges, [[-1., 1.]; 3], None, emitter.times,
        ).is_err());
        let entries = dense_emission(&emitter, &[], &[], None, false)?;
        let &[[0, split], [1, end]] = entries.as_slice() else {
            panic!("expected both emitting tiles, got {entries:?}");
        };
        let split = f32::from_bits(split);
        assert!(0. < split && split < 1.);
        assert_eq!(f32::from_bits(end), 1.);
        emitter.dims = [1; 3];
        assert_eq!(dense_emission(&emitter, &[], &[], None, false)?, [[0, 1f32.to_bits()]]);
        assert_eq!(dense_emission(&emitter, &[], &[], None, true)?, [[0, 1f32.to_bits()]]);
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn certified_and_approximate_proposals_match_single_pass_weights() -> Result<()> {
        let abi = crate::programs::abi();
        // Part 1: certified vs sparse-guide on a partial-edge 1D grid (dims=[9,1,1], width=2 ->
        // 5 tiles of sizes 2,2,2,2,1). Emission is 4 for x > 0 and 0 for x <= 0.
        let step_source = r#"
            struct Inputs {};
            MediumCoefficients medium(MediumContext c, Inputs i) {
                MediumCoefficients m;
                m.emission = float3(c.position.x > 0. ? 4. : 0.);
                return m;
            }
        "#;
        let program = vork_slang::Compiler::discover().compile_medium(
            &abi, step_source, std::path::Path::new("step-emission.slang"), "stepemission",
        )?;
        let emitter = TileCertificate {
            extinction: false,
            material: "step-emission".into(),
            evaluator: program.bounds_evaluator(&abi)?.into(),
            dims: [9, 1, 1],
            times: [0., 0.],
            destination: 0,
            world: None,
            words: Vec::new(),
            ranges: Default::default(),
            grids: Vec::new(),
            temporal_slots: Default::default(),
            report_failure: std::sync::Once::new(),
            cache: Default::default(),
        };
        let certified = dense_emission(&emitter, &[], &[], None, false)?;
        // Tiles 0 ([-1,-5/9]) and 1 ([-5/9,-1/9]) certify to 0 and are omitted.
        // Tiles 2 ([-1/9,3/9], 2 cells), 3 ([3/9,7/9], 2 cells), 4 ([7/9,1], 1 cell) certify to 4.
        let expected_certified = crate::volume_emission::tile_distribution([
            crate::volume_emission::EmissionTile { address: 2, cells: 2, bound: 4. },
            crate::volume_emission::EmissionTile { address: 3, cells: 2, bound: 4. },
            crate::volume_emission::EmissionTile { address: 4, cells: 1, bound: 4. },
        ])?;
        assert_eq!(certified, expected_certified);

        let sparse = dense_emission(&emitter, &[], &[], None, true)?;
        let expected_sparse = crate::volume_emission::tile_distribution([
            crate::volume_emission::EmissionTile { address: 0, cells: 2, bound: 0.001 },
            crate::volume_emission::EmissionTile { address: 1, cells: 2, bound: 0.001 },
            crate::volume_emission::EmissionTile { address: 2, cells: 2, bound: 1.001 },
            crate::volume_emission::EmissionTile { address: 3, cells: 2, bound: 1.001 },
            crate::volume_emission::EmissionTile { address: 4, cells: 1, bound: 1.001 },
        ])?;
        assert_eq!(sparse, expected_sparse);

        // Part 2: partial certification fallback (tile 0 certifies to 0, tile 2 fails
        // emission_bound across a zero-crossing denominator and switches the whole grid
        // to approximate mode, applying the guide floor to earlier certified tiles too).
        let mixed_source = r#"
            struct Inputs {};
            MediumCoefficients medium(MediumContext c, Inputs i) {
                MediumCoefficients m;
                float x = c.position.x;
                m.emission = float3(x < -0.5 ? 0. : 1. / (0.01 + x * (x + 0.5)));
                return m;
            }
        "#;
        let mixed_program = vork_slang::Compiler::discover().compile_medium(
            &abi, mixed_source, std::path::Path::new("mixed-emission.slang"), "mixedemission",
        )?;
        let mixed = TileCertificate {
            extinction: false,
            material: "mixed-emission".into(),
            evaluator: mixed_program.bounds_evaluator(&abi)?.into(),
            dims: [9, 1, 1],
            times: [0., 0.],
            destination: 0,
            world: None,
            words: Vec::new(),
            ranges: Default::default(),
            grids: Vec::new(),
            temporal_slots: Default::default(),
            report_failure: std::sync::Once::new(),
            cache: Default::default(),
        };
        let fallback = dense_emission(&mixed, &[], &[], None, false)?;
        // Tile 0 certified 0, but later tiles fail certification so tile 0 must still
        // receive positive floor support in the single packed approximate CDF.
        assert_eq!(fallback.len(), 5);
        assert_eq!(fallback.iter().map(|r| r[0]).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
        assert!(f32::from_bits(fallback[0][1]) > 0.);
        assert_eq!(f32::from_bits(fallback[4][1]), 1.);

        // Part 3: all-zero sparse guide (peak == 0) produces uniform cell-weighted support
        // when the carrier-wide range is non-zero (e.g. lower snapshot dark, upper snapshot lit).
        let grid_source = r#"
            import std.grid;
            struct Inputs { FloatGrid flame; };
            MediumCoefficients medium(MediumContext c, Inputs i) {
                MediumCoefficients m;
                m.emission = float3(max(0., sample_grid(i.flame, c.position)));
                return m;
            }
        "#;
        let grid_program = vork_slang::Compiler::discover().compile_medium(
            &abi, grid_source, std::path::Path::new("grid-emission.slang"), "gridemission",
        )?;
        let slot = grid_program.inputs.fields[0].offset as usize;
        let mut words = vec![None; slot + 6];
        words[slot + 4] = Some(0f32.to_bits());
        words[slot + 5] = Some(2f32.to_bits());
        let grid_emitter = TileCertificate {
            extinction: false,
            material: "grid-emission".into(),
            evaluator: grid_program.bounds_evaluator(&abi)?.into(),
            dims: [9, 1, 1],
            times: [0., 0.],
            destination: 0,
            world: None,
            words: words.clone(),
            ranges: Default::default(),
            grids: vec![("flame".into(), slot)],
            temporal_slots: Default::default(),
            report_failure: std::sync::Once::new(),
            cache: Default::default(),
        };
        let zero_ranges = vec![0f32.to_bits(); 10];
        let uniform = dense_emission(&grid_emitter, &words, &[(slot, &zero_ranges)], None, true)?;
        let expected_uniform = crate::volume_emission::tile_distribution([
            crate::volume_emission::EmissionTile { address: 0, cells: 2, bound: 1. },
            crate::volume_emission::EmissionTile { address: 1, cells: 2, bound: 1. },
            crate::volume_emission::EmissionTile { address: 2, cells: 2, bound: 1. },
            crate::volume_emission::EmissionTile { address: 3, cells: 2, bound: 1. },
            crate::volume_emission::EmissionTile { address: 4, cells: 1, bound: 1. },
        ])?;
        assert_eq!(uniform, expected_uniform);
        Ok(())
    }

    #[test]
    fn tile_union_includes_neighbors_on_faces_and_partial_end_tiles() {
        assert_eq!(reduction_span([-0.5, 0.], 16, 2), 1..=4);
        assert_eq!(reduction_span([-1.125, -0.875], 17, 3), 0..=0);
        assert_eq!(reduction_span([0.875, 1.125], 17, 3), 5..=5);
        assert_eq!(reduction_span([-1.125, 1.125], 1, 2), 0..=0);
    }
}
