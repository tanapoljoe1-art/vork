//! Sub-tick instanced pose interpolation reads a committed tick pair without
//! modifying simulation pages. Any simulation that publishes instanced poses
//! (`TRANSLATION`, `ROTATION`, `POSITION` centre, and per-tick `turn` rotation
//! vector) plugs into this generic path via [`vork_std::sim::PublishedPoseGroup`].
use crate::buffers::{AttributeBinding, ProgramBuffers};
use std::collections::BTreeMap;
use vork_std::sim::PublishedPoseGroup;

pub(crate) struct VelocitySlot {
    pub offset: u64,
    pub sources: Vec<String>,
}

pub(crate) struct Upper {
    copies: Vec<(usize, u64, u64, u64)>,
    receipts: Vec<(usize, u64, u64)>,
    pub words: u64,
    pub archive: BTreeMap<usize, ArchivePose>,
    pub velocity: Vec<VelocitySlot>,
}

#[derive(Clone, Copy)]
pub(crate) struct ArchivePose {
    pub weight: u64,
    pub rows: u32,
}

#[derive(Clone)]
pub(crate) struct Pose {
    pub centre: AttributeBinding,
    pub(crate) weight: u64,
    pub(crate) receipt: Option<u64>,
    pub(crate) next_centre: u64,
    pub(crate) turn: u64,
}

impl Upper {
    pub fn new() -> Self {
        Self {
            copies: Vec::new(),
            receipts: Vec::new(),
            words: 1,
            archive: BTreeMap::new(),
            velocity: Vec::new(),
        }
    }

    pub fn add_velocity(&mut self, sources: Vec<String>) -> u64 {
        let offset = self.words;
        self.words += 2;
        self.velocity.push(VelocitySlot { offset, sources });
        offset
    }

    pub fn add(&mut self, group: &PublishedPoseGroup, buffers: &ProgramBuffers) -> Option<Pose> {
        let centre = buffers.bindings.get(&group.centre)?;
        let turn = buffers.bindings.get(&group.turn)?;
        if centre.width != 3 || turn.width != 3 || centre.count != turn.count {
            return None;
        }
        let [w0, w1, w2] = group.certification.each_ref().map(|(name, row)| {
            let binding = buffers.bindings.get(name)?;
            let span = binding
                .spans
                .iter()
                .find(|s| *row >= s.first && *row - s.first < s.count)?;
            Some((
                span.page as usize,
                u64::from(span.offset + *row - span.first) * 4,
            ))
        });
        let receipt = self.words;
        for (page, offset) in [w0?, w1?, w2?] {
            self.copies.push((page, offset, self.words * 4, 4));
            self.receipts.push((page, offset, 4));
            self.words += 1;
        }
        let mut add = |binding: &AttributeBinding| {
            let start = self.words;
            let width = u64::from(binding.width);
            for span in &binding.spans {
                self.copies.push((
                    span.page as usize,
                    u64::from(span.offset) * 4,
                    (start + u64::from(span.first) * width) * 4,
                    u64::from(span.count) * width * 4,
                ));
            }
            self.words += u64::from(binding.count) * width;
            start
        };
        Some(Pose {
            centre: centre.clone(),
            weight: 0,
            receipt: Some(receipt),
            next_centre: add(centre),
            turn: add(turn),
        })
    }

    pub fn add_archive(&mut self, node: usize, centre: &AttributeBinding) -> Pose {
        let weight = self.words;
        let next_centre = weight + 1;
        let turn = next_centre + u64::from(centre.count) * 3;
        self.words = turn + u64::from(centre.count) * 3;
        self.archive
            .insert(node, ArchivePose { weight, rows: centre.count });
        Pose {
            centre: centre.clone(),
            weight,
            receipt: None,
            next_centre,
            turn,
        }
    }

    pub fn receipt_ranges(&self) -> impl Iterator<Item = (usize, u64, u64)> + '_ {
        self.receipts.iter().copied()
    }

    pub fn has_live(&self) -> bool {
        !self.copies.is_empty()
    }

    pub fn capture(
        &self,
        pages: &[wgpu::Buffer],
        encoder: &mut wgpu::CommandEncoder,
        upper: &wgpu::Buffer,
    ) {
        for &(page, offset, dest, size) in &self.copies {
            encoder.copy_buffer_to_buffer(&pages[page], offset, upper, dest, size);
        }
    }
}

pub(crate) const SHADER: &str = r#"
fn pose_rotate(q:vec4<f32>, v:vec3<f32>)->vec3<f32> {
    let t=2.*cross(q.xyz,v);
    return v+q.w*t+cross(q.xyz,t);
}
// Advance a quaternion by a fraction of a world rotation vector. Endpoints
// alone fix a rotation only up to whole and half turns, so a spin past half a
// turn per tick needs the full rotation vector.
fn pose_turn(q:vec4<f32>, turn:vec3<f32>, weight:f32)->vec4<f32> {
    let angle=length(turn);
    let half=0.5*weight*angle;
    let axis=turn*select(0.5*weight,sin(half)/angle,half>1e-5);
    let cosine=cos(half);
    return normalize(vec4(cosine*q.xyz+q.w*axis+cross(axis,q.xyz),cosine*q.w-dot(axis,q.xyz)));
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    /// A body turning about z through its local pivot (0, 1, 0) from (2, 1)
    /// with its centre moving from (2, 2) to (4, 2) over one tick.
    #[test]
    fn shutter_pose_follows_the_advance_turn_and_holds_uncertified_advances() -> Result<()> {
        let renderer = crate::Renderer::new()?;
        let device = &renderer.device;
        let mut source = String::from(SHADER);
        source.push_str(crate::compute::FINITE_WGSL);
        source.push_str(
            "
@group(0) @binding(0) var<storage,read> current_0:array<u32>;
@group(0) @binding(1) var<storage,read> pose_upper:array<u32>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
",
        );
        source.push_str("struct DrawRecord { centre:u32,weight:u32,receipt:u32,next_centre:u32,turn:u32 }
            struct Pose { t:vec3<f32>,q:vec4<f32>,valid:bool }
            fn vector3(column:u32,row:u32,previous:bool,absent:vec3<f32>)->vec3<f32> {
                let p=row*3u;
                return bitcast<vec3<f32>>(vec3(current_0[p],current_0[p+1u],current_0[p+2u]));
            }");
        source.push_str(include_str!("instance_bridge_pose.wgsl"));
        source.push_str(
            "
@compute @workgroup_size(1) fn main() {
    let pose=apply_pose(DrawRecord(0u,0u,1u,4u,7u),0u,vec3(2.,1.,0.),vec4(0.,0.,0.,1.));
    output[0]=pose.t.x;
    output[1]=pose.t.y;
    output[2]=pose.q.z;
    output[3]=pose.q.w;
    output[4]=select(0.,1.,pose.valid);
}
",
        );
        let pipeline = crate::compute::pipeline_layout(
            &renderer,
            &source,
            "instance shutter test",
            &[Some(true), Some(true), Some(false)],
            "main",
        );
        let centre = crate::init(
            device,
            "left centre",
            bytemuck::cast_slice(&[2f32, 2., 0.]),
            wgpu::BufferUsages::STORAGE,
        );
        use std::f32::consts::{FRAC_1_SQRT_2, PI};
        let held = [2., 1., 0., 1., 1.];
        // Halfway through a quarter turn, three quarters of a turn (the
        // shorter arc between its endpoints runs backwards) and two and a
        // half turns. A nonfinite upper centre or turn is refused.
        for (sweeps, flags, status, x, turn, expected) in [
            (1, 0, u32::MAX, 4., PI / 2., [3. + FRAC_1_SQRT_2, 2. - FRAC_1_SQRT_2, (PI / 8.).sin(), (PI / 8.).cos(), 1.]),
            (1, 0, u32::MAX, 4., 1.5 * PI, [3. + FRAC_1_SQRT_2, 2. + FRAC_1_SQRT_2, (0.375 * PI).sin(), (0.375 * PI).cos(), 1.]),
            (1, 0, u32::MAX, 4., 5. * PI, [4., 2., -FRAC_1_SQRT_2, -FRAC_1_SQRT_2, 1.]),
            (2, 0, u32::MAX, 4., PI / 2., [3. + FRAC_1_SQRT_2, 2. - FRAC_1_SQRT_2, (PI / 8.).sin(), (PI / 8.).cos(), 1.]),
            (0, 0, u32::MAX, 4., PI / 2., held),
            (1, 1, u32::MAX, 4., PI / 2., held),
            (1, 0, 9, 4., PI / 2., held),
            (1, 0, u32::MAX, f32::NAN, PI / 2., [f32::NAN, f32::NAN, (PI / 8.).sin(), (PI / 8.).cos(), 0.]),
            (1, 0, u32::MAX, 4., f32::INFINITY, [f32::NAN, f32::NAN, f32::NAN, f32::NAN, 0.]),
        ] {
            let mut words = vec![0.5f32.to_bits(), sweeps, flags, status];
            words.extend([x, 2., 0., 0., 0., turn].map(f32::to_bits));
            let upper = crate::init(device, "right pose", bytemuck::cast_slice(&words), wgpu::BufferUsages::STORAGE);
            let output = crate::init(
                device,
                "shutter pose",
                &[0; 20],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("shutter pose readback"),
                size: 20,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[&centre, &upper, &output]
                    .into_iter()
                    .enumerate()
                    .map(|(index, buffer)| wgpu::BindGroupEntry {
                        binding: index as u32,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect::<Vec<_>>(),
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, 20);
            let (send, receive) = std::sync::mpsc::channel();
            encoder.map_buffer_on_submit(&staging, wgpu::MapMode::Read, .., move |result| {
                let _ = send.send(result);
            });
            renderer.wait(Some(renderer.queue.submit([encoder.finish()])))?;
            receive.recv()??;
            let mapped = staging.get_mapped_range(..);
            let actual = bytemuck::cast_slice::<u8, f32>(&mapped);
            // A refused pose is only checked for its flag.
            let compared = if expected[4] == 0. { &actual[4..] } else { actual };
            for (actual, expected) in compared.iter().zip(&expected[5 - compared.len()..]) {
                assert!((actual - expected).abs() < 1e-5, "turn {turn}, x {x}: {actual} vs {expected}");
            }
        }
        Ok(())
    }
}
