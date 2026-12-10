//! Ray acceleration for the same indexed cubic control stream on both backends.
use super::span::{BezierGeometry, cone_count};
use crate::init;
use anyhow::{Context, Result};
use wgpu::{BlasGeometries, BufferUsages};

pub(crate) struct CurveAcceleration {
    pub control_mapping: Vec<u32>,
    pub posed_cones: bool,
    pub blas: Option<wgpu::Blas>,
    pub controls: wgpu::Buffer,
    pub segments: wgpu::Buffer,
    pub source: wgpu::Buffer,
    pub cones: Option<wgpu::Buffer>,
    boxes: Option<(wgpu::Buffer, wgpu::BlasAabbGeometrySizeDescriptor)>,
}

const INACTIVE_BOX: [f32; 6] = [f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0];
const POSED_SLOTS_PER_SPAN: u32 = super::span::MAX_CONES_PER_SEGMENT + 1;

fn evaluate(p: &[[f32; 4]; 4], t: f32) -> [f32; 4] {
    let lerp = |a: f32, b: f32| (b - a).mul_add(t, a);
    std::array::from_fn(|i| {
        let q = lerp(p[1][i], p[2][i]);
        lerp(
            lerp(lerp(p[0][i], p[1][i]), q),
            lerp(q, lerp(p[2][i], p[3][i])),
        )
    })
}

fn pack_cone_vertex(point: [f32; 4], capped: bool) -> [u32; 4] {
    [
        point[0].to_bits(),
        point[1].to_bits(),
        point[2].to_bits(),
        point[3].to_bits() | if capped { 0x8000_0000 } else { 0 },
    ]
}

/// Shared-vertex cone buffer layout (words):
///   `[0..4]`: header (`[meta_word_offset, 0, 0, 0]`)
///   `[4..meta_word_offset]`: `float4` shared vertices `(x, y, z, radius | cap_sign_bit)`
///   `[meta_word_offset..]`: per-primitive cold metadata `[span_id, (step << 4) | count]`
/// Each active primitive `p` spans `(verts[p], verts[p + 1])`; strand breaks emit
/// one inactive `NaN` AABB so adjacent strands share no endpoints.
fn lower_cones(geometry: &BezierGeometry) -> Result<(Vec<u32>, Vec<[f32; 6]>)> {
    let mut verts: Vec<[u32; 4]> = Vec::new();
    let mut meta: Vec<[u32; 2]> = Vec::new();
    let mut boxes: Vec<[f32; 6]> = Vec::new();
    let mut last_end: Option<[f32; 4]> = None;
    for (id, &first) in geometry.segments.iter().enumerate() {
        let p: &[[f32; 4]; 4] = geometry.controls[first as usize..first as usize + 4].try_into()?;
        let strand = geometry.source[id][1];
        let root = id == 0 || geometry.source[id - 1][1] != strand;
        let tip = geometry.source.get(id + 1).is_none_or(|s| s[1] != strand);
        let count = cone_count(p);
        let continuous = !root && last_end == Some(p[0]);
        if !continuous {
            if !verts.is_empty() {
                boxes.push(INACTIVE_BOX);
                meta.push([0, 0]);
            }
            verts.push(pack_cone_vertex(p[0], root));
        }
        let mut start = p[0];
        let span_id = u32::try_from(id)?;
        for step in 0..count {
            let t = (step + 1) as f32 / count as f32;
            let end = if step + 1 == count {
                p[3]
            } else {
                evaluate(p, t)
            };
            boxes.push(std::array::from_fn(|i| {
                let k = i % 3;
                if i < 3 {
                    (start[k] - start[3]).min(end[k] - end[3])
                } else {
                    (start[k] + start[3]).max(end[k] + end[3])
                }
            }));
            meta.push([span_id, (step << 4) | count]);
            verts.push(pack_cone_vertex(end, tip && step + 1 == count));
            start = end;
        }
        last_end = if tip { None } else { Some(start) };
    }
    let meta_word_offset = u32::try_from(4 + verts.len() * 4).context("curve cone buffer overflow")?;
    let mut words = Vec::with_capacity(4 + verts.len() * 4 + meta.len() * 2);
    words.extend_from_slice(&[meta_word_offset, 0, 0, 0]);
    for v in &verts {
        words.extend_from_slice(v);
    }
    for m in &meta {
        words.extend_from_slice(m);
    }
    Ok((words, boxes))
}

impl CurveAcceleration {
    pub(crate) fn upload(
        d: &wgpu::Device,
        backend: wgpu::Backend,
        geometry: &BezierGeometry,
        rays: bool,
        dynamic: bool,
    ) -> Result<Self> {
        let control_count = u32::try_from(geometry.controls.len())?;
        let segment_count = u32::try_from(geometry.segments.len())?;
        for (label, bytes) in [
            ("curve controls", u64::from(control_count) * 16),
            ("curve span records", u64::from(segment_count) * 20),
        ] {
            crate::gpu_memory::storage_binding(
                &d.limits(),
                label,
                bytes,
                "split the strands across geometries",
            )?;
        }
        let native = rays && backend == wgpu::Backend::Metal;
        let input = if native {
            BufferUsages::BLAS_INPUT
        } else {
            BufferUsages::empty()
        };
        let controls = init(
            d,
            "curve controls",
            bytemuck::cast_slice(&geometry.controls),
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC | input,
        );
        // A native refit can reuse only immutable index topology. The generic
        // chunked upload adds COPY_DST, so initialize this small table mapped.
        let indices: &[u8] = bytemuck::cast_slice(&geometry.segments);
        let segments = crate::gpu_memory::buffer_init_with(
            d,
            "curve span indices",
            indices.len(),
            if native {
                BufferUsages::BLAS_INPUT
            } else {
                BufferUsages::STORAGE
            },
            usize::MAX,
            |start, view| crate::gpu_memory::copy_init_chunk(indices, start, view),
        );
        // Key and strand are authored identities. The other three values avoid
        // searching for strand endpoints while reconstructing each ray hit.
        let mut spans = Vec::with_capacity(geometry.segments.len());
        for strand in geometry.source.chunk_by(|a, b| a[1] == b[1]) {
            let reciprocal = (1.0 / strand.len() as f32).to_bits();
            for (i, &[key, id]) in strand.iter().enumerate() {
                spans.push([
                    geometry.segments[spans.len()],
                    key,
                    id,
                    i as u32,
                    reciprocal,
                ]);
            }
        }
        let source = init(
            d,
            "curve span shading coordinates",
            bytemuck::cast_slice(&spans),
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let control_mapping = if dynamic {
            super::positions_changed(geometry)
        } else {
            Vec::new()
        };
        if dynamic || !rays {
            return Ok(Self {
                control_mapping,
                posed_cones: dynamic && rays && !native,
                blas: None,
                controls,
                segments,
                source,
                cones: None,
                boxes: None,
            });
        }
        let (size, boxes, cones) = if native {
            (
                wgpu::BlasGeometrySizeDescriptors::Curves {
                    control_count,
                    segment_count,
                },
                None,
                None,
            )
        } else {
            let (cones, bounds) = lower_cones(geometry)?;
            crate::gpu_memory::storage_binding(
                &d.limits(),
                "curve cone hits",
                std::mem::size_of_val(cones.as_slice()) as u64,
                "split the strands across geometries",
            )?;
            let size = wgpu::BlasAabbGeometrySizeDescriptor {
                count: u32::try_from(bounds.len()).context("curve cone count exceeds u32")?,
                flags: wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION,
            };
            let boxes = init(
                d,
                "curve cone bounds",
                bytemuck::cast_slice(&bounds),
                BufferUsages::BLAS_INPUT | BufferUsages::COPY_DST,
            );
            let cones = init(
                d,
                "curve cone hits",
                bytemuck::cast_slice(&cones),
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
            );
            (
                wgpu::BlasGeometrySizeDescriptors::Aabbs {
                    descriptors: vec![size.clone()],
                },
                Some((boxes, size)),
                Some(cones),
            )
        };
        let blas = d.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("smooth curve strands"),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            size,
        );
        Ok(Self {
            control_mapping,
            posed_cones: false,
            blas: Some(blas),
            controls,
            segments,
            source,
            cones,
            boxes,
        })
    }

    pub(crate) fn build(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(blas) = &self.blas else { return };
        let geometry = match &self.boxes {
            Some((bounds, size)) => BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry {
                size,
                buffer: bounds,
                offset: 0,
                stride: 24,
            }]),
            None => BlasGeometries::Curves {
                controls: &self.controls,
                indices: &self.segments,
            },
        };
        encoder.build_acceleration_structures(
            [&wgpu::BlasBuildEntry { blas, geometry }],
            std::iter::empty(),
        );
    }
}

/// A frame slot owns its posed controls, cone buffers and BLAS. Fixed primitive
/// addresses permit refit while the active cone count follows the current bend.
pub(crate) struct PosedCurves {
    pub blas: wgpu::Blas,
    pub cones: Option<wgpu::Buffer>,
    procedural: Option<(
        wgpu::ComputePipeline,
        wgpu::BindGroup,
        wgpu::Buffer,
        wgpu::BlasAabbGeometrySizeDescriptor,
    )>,
}
impl PosedCurves {
    pub(crate) fn new(
        r: &crate::Renderer,
        shape: &CurveAcceleration,
        controls: &wgpu::Buffer,
    ) -> Result<Self> {
        let d = &r.device;
        let count = u32::try_from(shape.source.size() / 20)?;
        let (size, cones, procedural) = if r.adapter_info.backend == wgpu::Backend::Metal {
            (
                wgpu::BlasGeometrySizeDescriptors::Curves {
                    control_count: u32::try_from(controls.size() / 16)?,
                    segment_count: count,
                },
                None,
                None,
            )
        } else {
            let count = count
                .checked_mul(POSED_SLOTS_PER_SPAN)
                .context("posed curve cone count overflow")?;
            let meta_offset = 4u64
                .checked_add(u64::from(count) * 4)
                .and_then(|w| u32::try_from(w).ok())
                .context("posed curve cone buffer overflow")?;
            let cones_bytes = (u64::from(meta_offset) + u64::from(count) * 2) * 4;
            crate::gpu_memory::storage_binding(
                &d.limits(),
                "posed curve cones",
                cones_bytes,
                "split the moving strands across geometries",
            )?;
            let buffer = |label, size, usage| {
                crate::gpu_memory::buffer(
                    d,
                    &wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage,
                        mapped_at_creation: false,
                    },
                )
            };
            let cones = buffer(
                "posed curve cones",
                cones_bytes,
                BufferUsages::STORAGE,
            );
            let boxes = buffer(
                "posed curve bounds",
                u64::from(count) * 24,
                BufferUsages::STORAGE | BufferUsages::BLAS_INPUT,
            );
            let module = crate::timing::shader_module(
                d,
                wgpu::ShaderModuleDescriptor {
                    label: Some("posed curve bounds"),
                    source: wgpu::ShaderSource::Wgsl(include_str!("posed_cones.wgsl").into()),
                },
            );
            let pipeline = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("posed curve bounds"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: r.compiler.cache(),
            });
            let entries: Vec<_> = [controls, &shape.source, &cones, &boxes]
                .into_iter()
                .enumerate()
                .map(|(i, b)| crate::entry(i as u32, b.as_entire_binding()))
                .collect();
            let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("posed curve bounds"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let size = wgpu::BlasAabbGeometrySizeDescriptor {
                count,
                flags: wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION,
            };
            (
                wgpu::BlasGeometrySizeDescriptors::Aabbs {
                    descriptors: vec![size.clone()],
                },
                Some(cones),
                Some((pipeline, bind, boxes, size)),
            )
        };
        let blas = d.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("posed curve acceleration"),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::PreferUpdate,
            },
            size,
        );
        Ok(Self {
            blas,
            cones,
            procedural,
        })
    }
    pub(crate) fn build(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        shape: &CurveAcceleration,
        controls: &wgpu::Buffer,
    ) {
        let geometry = if let Some((pipeline, bind, boxes, size)) = &self.procedural {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("posed curve bounds"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind, &[]);
            let groups = size.count.div_ceil(64);
            pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
            drop(pass);
            BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry {
                size,
                buffer: boxes,
                offset: 0,
                stride: 24,
            }])
        } else {
            BlasGeometries::Curves {
                controls,
                indices: &shape.segments,
            }
        };
        encoder.build_acceleration_structures(
            [&wgpu::BlasBuildEntry {
                blas: &self.blas,
                geometry,
            }],
            std::iter::empty(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_vertex_cones_pack_caps_spacers_and_meta() -> Result<()> {
        // Strand 0: 2 linear spans (3 keys, tapering to 0.0 tip radius).
        // Strand 1: 1 linear span (2 keys, both root and tip caps on one cone).
        let points = [
            [0., 0., 0., 0.2],
            [3., 0., 0., 0.1],
            [6., 0., 0., 0.0],
            [0., 3., 0., 0.3],
            [3., 3., 0., 0.3],
        ];
        let geometry = BezierGeometry::new(&points, &[3, 2], true).map_err(anyhow::Error::msg)?;
        let (words, boxes) = lower_cones(&geometry)?;
        let meta_offset = words[0] as usize;
        // Strand 0: 3 shared vertices (2 cones) + 1 NaN spacer; Strand 1: 2 vertices (1 cone).
        assert_eq!(boxes.len(), 4);
        assert!(boxes[2][0].is_nan(), "strand break must emit an inactive NaN AABB");
        assert!(boxes[0][0].is_finite() && boxes[1][0].is_finite() && boxes[3][0].is_finite());
        assert_eq!(meta_offset, 4 + 5 * 4);
        let vert_w = |v: usize| words[4 + v * 4 + 3];
        // Strand 0: root (v0) capped, shared middle (v1) uncapped, zero-radius tip (v2) capped (-0.0).
        assert_ne!(vert_w(0) & 0x8000_0000, 0);
        assert_eq!(vert_w(1) & 0x8000_0000, 0);
        assert_eq!(vert_w(2), 0x8000_0000, "zero-radius tip keeps sign bit with 0.0 magnitude");
        // Strand 1 (primitive 3 -> vertices 3 and 4): both root and tip capped.
        assert_ne!(vert_w(3) & 0x8000_0000, 0);
        assert_ne!(vert_w(4) & 0x8000_0000, 0);
        // Metadata matches (span_id, (step << 4) | count).
        assert_eq!(&words[meta_offset..meta_offset + 2], &[0, 1]);
        assert_eq!(&words[meta_offset + 2..meta_offset + 4], &[1, 1]);
        assert_eq!(&words[meta_offset + 6..meta_offset + 8], &[2, 1]);
        Ok(())
    }
}
