//! Shared per-tick moving-collider sampling for simulations:
//! - Discrete discontinuity / reset intervals (e.g. smoke and sparse colliders).
//! - Adaptive piecewise-linear pose trajectories (e.g. rigid prescribed colliders).
//! Both share one PoseChanges cache and one collider-frame evaluator per tick.
use super::*;
use crate::{
    buffers::{ProgramBuffers, SceneBuffers},
    geometry_sampling::{ColliderNodes, Inputs},
};
use glam::{Mat3, Quat};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use vork_time::exact::{Germ, Rational};

pub(super) struct Collider {
    row: usize,
    nodes: ColliderNodes,
    root: install::MeshRoot,
    centre: Vec3,
    radius: f32,
}

pub(crate) struct Plan {
    arena: String,
    colliders: Vec<Collider>,
    ranges: Vec<(usize, u64, u64)>,
    keys: (usize, u64, u64),
    count: usize,
    tolerance: f32,
}

struct Pose {
    centre: Vec3,
    orientation: Quat,
}

impl Pose {
    fn error(&self, a: &Self, b: &Self, fraction: f32, radius: f32) -> f32 {
        let q = a.orientation.slerp(b.orientation, fraction);
        let chord = (q - self.orientation)
            .length()
            .min((q + self.orientation).length());
        self.centre.distance(a.centre.lerp(b.centre, fraction)) + 2. * radius * chord
    }
}

fn buffer_input<'a>(material: &'a v2::Material, alias: &str) -> Option<&'a str> {
    material
        .buffer_inputs()
        .find(|(name, _)| *name == alias)
        .map(|(_, buffer)| buffer.as_str())
}

impl Plan {
    pub(crate) fn install(
        geometry: &Inputs,
        scene: &v2::Scene,
        decoded: &SceneBuffers,
        buffers: &ProgramBuffers,
    ) -> Result<Vec<Self>> {
        let Some(sim) = &scene.simulation else {
            return Ok(Vec::new());
        };
        let steps: HashSet<&str> = sim.steps.iter().map(String::as_str).collect();
        let arena_for_buffer: HashMap<&str, &str> = sim
            .repeats
            .iter()
            .filter_map(|repeat| repeat.grow.as_ref())
            .flat_map(|grow| grow.buffers.iter().map(move |buf| (buf.as_str(), grow.count.as_str())))
            .collect();

        let mut consumers = HashMap::new();
        for (_, material, program) in scene.compute_materials() {
            let Some(consumer) =
                vork_scene::libraries::simulation::replay(program.bundled_compute.as_deref())
                    .trajectory_consumer
            else {
                continue;
            };
            if let Some(link) = buffer_input(material, consumer.link) {
                consumers.insert(link, (material, consumer));
            }
        }
        if consumers.is_empty() {
            return Ok(Vec::new());
        }

        let mut plans = Vec::new();
        for (_, material, program) in scene.compute_materials() {
            if !steps.contains(material.program.as_str()) {
                continue;
            }
            let Some(sampler) =
                vork_scene::libraries::simulation::replay(program.bundled_compute.as_deref())
                    .trajectory_sampler
            else {
                continue;
            };
            let Some(link) = buffer_input(material, sampler.link) else {
                continue;
            };
            let Some(&(consumer_material, consumer)) = consumers.get(link) else {
                continue;
            };
            let Some(ranges_name) = buffer_input(consumer_material, consumer.ranges) else {
                continue;
            };
            let Some(ranges) = buffers.bindings.get(ranges_name) else {
                continue;
            };
            let Some(keys_name) = buffer_input(consumer_material, consumer.keys) else {
                continue;
            };
            let Some(&arena_name) = arena_for_buffer.get(keys_name) else {
                continue;
            };
            let centres_name = buffer_input(material, sampler.local_centre)
                .context("missing collider trajectory local_centre buffer")?;
            let radii_name = buffer_input(consumer_material, consumer.bound_radius)
                .context("missing collider trajectory bound_radius buffer")?;
            let spheres_name = buffer_input(consumer_material, consumer.sphere_radius)
                .context("missing collider trajectory sphere_radius buffer")?;
            let centres = &decoded.data[centres_name].words;
            let radii = &decoded.data[radii_name].words;
            let spheres = &decoded.data[spheres_name].words;
            let base_tol = match consumer_material.inputs.get(consumer.tolerance_input) {
                Some(v2::Input::Number(v)) => *v,
                _ => 0.0005,
            };
            let tolerance = base_tol * consumer.tolerance_scale;
            let first_row = match material.inputs.get(sampler.first_row) {
                Some(v2::Input::Number(v)) => *v as usize,
                _ => 0,
            };
            let node_names: Vec<&str> = match material.inputs.get(sampler.geometries) {
                Some(v2::Input::Geometries(list)) => {
                    list.geometries.iter().map(String::as_str).collect()
                }
                Some(v2::Input::Geometry(single)) => vec![single.geometry.as_str()],
                _ => continue,
            };
            let mut colliders = Vec::new();
            for (offset, node) in node_names.into_iter().enumerate() {
                let row = first_row + offset;
                let nodes = geometry.collider_nodes(node)?;
                if geometry.animated_collider(&nodes) {
                    let reference = geometry
                        .reference
                        .as_ref()
                        .and_then(|table| {
                            table
                                .references
                                .iter()
                                .find(|r| geometry.reference_name(&r.root) == node)
                        })
                        .context("missing collider trajectory reference")?;
                    let centre = Vec3::from_array(std::array::from_fn(|k| {
                        f32::from_bits(centres[3 * row + k])
                    }));
                    colliders.push(Collider {
                        row,
                        nodes,
                        root: reference.root.clone(),
                        centre,
                        radius: f32::from_bits(radii[row]).max(f32::from_bits(spheres[row])),
                    });
                }
            }
            if colliders.is_empty() {
                continue;
            }
            let spans = |binding: &crate::buffers::AttributeBinding| {
                binding
                    .spans
                    .iter()
                    .map(|s| {
                        (
                            s.page as usize,
                            u64::from(s.offset) * 4,
                            u64::from(s.count) * u64::from(binding.width) * 4,
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let key_binding = &buffers.bindings[keys_name];
            let [keys] = spans(key_binding)
                .try_into()
                .map_err(|_| anyhow::anyhow!("split collider trajectory seed"))?;
            plans.push(Self {
                arena: arena_name.to_owned(),
                colliders,
                ranges: spans(ranges),
                keys,
                count: ranges.count as usize,
                tolerance,
            });
        }
        Ok(plans)
    }

    pub(super) fn sample_tick(
        geometry: &Inputs,
        start: &Germ,
        end: &Germ,
        changes: &mut crate::geometry_sampling::PoseChanges,
        device: &wgpu::Device,
    ) -> Result<(Vec<Upload>, usize)> {
        let roots: Vec<_> = geometry
            .collider_motion
            .iter()
            .flat_map(|plan| plan.colliders.iter().map(|c| &c.root))
            .collect();
        // Cache only collider frames. Exact keys distinguish both sides of
        // discontinuities and allow different solvers to share evaluations.
        let mut frames = HashMap::new();
        let mut base = 0;
        let uploads = geometry
            .collider_motion
            .iter()
            .map(|plan| {
                let upload = plan.sample(geometry, changes, start, end, device, |index, at| {
                    let sampled = match frames.entry(at) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            let pose = geometry.collider_frames(
                                &vork_time::Request::Exact(e.key().clone()),
                                |sample| {
                                    roots
                                        .iter()
                                        .map(|root| {
                                            let [x, y, z, t] =
                                                sample(root).columns.map(Vec3::from_array);
                                            Mat4::from_cols(
                                                x.extend(0.),
                                                y.extend(0.),
                                                z.extend(0.),
                                                t.extend(1.),
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                },
                            )?;
                            e.insert(pose)
                        }
                    };
                    Ok(sampled[base + index])
                })?;
                base += plan.colliders.len();
                Ok(upload)
            })
            .collect::<Result<_>>()?;
        Ok((uploads, frames.len() * roots.len()))
    }

    fn sample(
        &self,
        geometry: &Inputs,
        changes: &mut crate::geometry_sampling::PoseChanges,
        start: &Germ,
        end: &Germ,
        device: &wgpu::Device,
        mut frame_at: impl FnMut(usize, Germ) -> Result<Mat4>,
    ) -> Result<Upload> {
        let mut ranges = vec![[0u32; 2]; self.count];
        let mut keys = Vec::<[f32; 4]>::new();
        for (index, collider) in self.colliders.iter().enumerate() {
            let shift = vork_time::Request::Numeric(collider.root.time_offset).exact()?;
            let lo = start.add(&shift);
            let hi = end.add(&shift);
            let mut edges = geometry
                .collider_events(&collider.nodes, changes, start.value(), end.value())?
                .into_keys()
                .map(|t| t + shift.value())
                .filter(|t| t > lo.value() && t < hi.value())
                .collect::<Vec<_>>();
            edges.insert(0, lo.value().clone());
            edges.push(hi.value().clone());
            let first = u32::try_from(keys.len() / 4)?;
            let mut sample = |at: Germ| -> Result<Pose> {
                let frame = frame_at(index, at)?;
                let x = frame.x_axis.truncate().normalize();
                let z = x.cross(frame.y_axis.truncate()).normalize();
                let orientation = Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z)).normalize();
                let centre = frame.transform_point3(collider.centre);
                ensure!(
                    orientation.is_finite() && centre.is_finite(),
                    "nonfinite prescribed collider frame"
                );
                Ok(Pose {
                    centre,
                    orientation,
                })
            };
            let offset =
                |t: &Rational| -> Result<f32> { Germ::point(t.clone()).sub(&lo).numeric() };
            let push = |keys: &mut Vec<[f32; 4]>, a: &Pose, b: &Pose, t0: f32, t1: f32| {
                keys.extend([
                    a.centre.extend(t0).to_array(),
                    b.centre.extend(t1).to_array(),
                    a.orientation.to_array(),
                    b.orientation.to_array(),
                ]);
            };
            for pair in edges.windows(2) {
                let a = sample(Germ::right(pair[0].clone()))?;
                let b = sample(Germ::left(pair[1].clone()))?;
                let mut stack = vec![(pair[0].clone(), a, pair[1].clone(), b)];
                while let Some((left, a, right, b)) = stack.pop() {
                    let mid = (&left + &right) / Rational::from_integer(2.into());
                    let t0 = offset(&left)?;
                    let t1 = offset(&right)?;
                    let tm = offset(&mid)?;
                    let m = sample(Germ::point(mid.clone()))?;
                    let mut error = m.error(&a, &b, 0.5, collider.radius);
                    // A cubic translation can cross its endpoint chord at the midpoint.
                    for (near, f) in [(&left, 0.25), (&right, 0.75)] {
                        let t = (&mid + near) / Rational::from_integer(2.into());
                        error =
                            error.max(sample(Germ::point(t))?.error(&a, &b, f, collider.radius));
                    }
                    let precision = 8.
                        * f32::EPSILON
                        * a.centre
                            .abs()
                            .max(b.centre.abs())
                            .max_element()
                            .max(collider.radius);
                    if tm > t0 && tm < t1 && error > self.tolerance.max(precision) {
                        stack.push((
                            mid.clone(),
                            Pose {
                                centre: m.centre,
                                orientation: m.orientation,
                            },
                            right,
                            b,
                        ));
                        stack.push((left, a, mid, m));
                    } else if t1 > t0 {
                        push(&mut keys, &a, &b, t0, t1);
                    }
                }
            }
            let at_end = sample(hi.clone())?;
            let t = offset(hi.value())?;
            push(&mut keys, &at_end, &at_end, t, t);
            // A keyed collider can sit still for many ticks. Its regular pose
            // sampler already represents these intervals exactly.
            let start = first as usize * 4;
            let matches_end = |centre: [f32; 4], rotation: [f32; 4]| {
                let q = Quat::from_array(rotation);
                centre[..3] == at_end.centre.to_array()
                    && (q == at_end.orientation || q == -at_end.orientation)
            };
            if keys[start..]
                .chunks_exact(4)
                .all(|k| matches_end(k[0], k[2]) && matches_end(k[1], k[3]))
            {
                keys.truncate(start);
            } else {
                ranges[collider.row] = [first, u32::try_from(keys.len() / 4)? - first];
            }
        }
        let range_bytes = bytemuck::cast_slice(ranges.as_slice());
        let key_bytes = bytemuck::cast_slice(keys.as_slice());
        let data = [range_bytes, key_bytes].concat();
        Ok(Upload {
            arena: self.arena.clone(),
            ranges: self.ranges.clone(),
            keys: self.keys,
            count: u32::try_from(keys.len() / 4)?,
            range_bytes: range_bytes.len() as u64,
            key_bytes: key_bytes.len() as u64,
            buffer: contacts::upload(
                device,
                "collider trajectories",
                &data,
                wgpu::BufferUsages::COPY_SRC,
            )?,
        })
    }
}

/// Sample all moving colliders for a single simulation tick across every
/// participating solver (discrete pose intervals and continuous trajectories),
/// sharing one PoseChanges cache and one frame evaluator.
pub(super) fn sample_tick<'a>(
    geometry: &Inputs,
    lo: &Germ,
    hi: &Germ,
    interval_sections: impl Iterator<Item = (usize, Vec<(usize, &'a ColliderNodes)>)>,
    device: &wgpu::Device,
) -> Result<(BTreeMap<usize, PoseIntervals>, Vec<Upload>)> {
    let mut intervals = BTreeMap::new();
    let mut changes = BTreeMap::new();
    for (section, targets) in interval_sections {
        let mut edges = BTreeSet::new();
        let mut resets = BTreeMap::<_, BTreeSet<usize>>::new();
        for (dispatch_index, nodes) in targets {
            for (time, jump) in geometry.collider_events(nodes, &mut changes, lo.value(), hi.value())? {
                if jump {
                    resets.entry(time.clone()).or_default().insert(dispatch_index);
                }
                if &time < hi.value() {
                    edges.insert(time);
                }
            }
        }
        if !edges.is_empty() || !resets.is_empty() {
            edges.insert(lo.value().clone());
            edges.insert(hi.value().clone());
            intervals.insert(
                section,
                PoseIntervals {
                    edges: edges.into_iter().collect(),
                    resets,
                },
            );
        }
    }
    let motion = if geometry.collider_motion.is_empty() {
        Vec::new()
    } else {
        Plan::sample_tick(geometry, lo, hi, &mut changes, device)?.0
    };
    Ok((intervals, motion))
}

pub(super) struct Upload {
    arena: String,
    ranges: Vec<(usize, u64, u64)>,
    keys: (usize, u64, u64),
    count: u32,
    range_bytes: u64,
    key_bytes: u64,
    buffer: wgpu::Buffer,
}

impl Upload {
    pub(super) fn record(
        &self,
        compute: &Compute,
        cursor: &Cursor,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<Option<(usize, u32)>> {
        let index = compute
            .arenas
            .iter()
            .position(|a| a.name == self.arena)
            .context("missing collider trajectory arena")?;
        if cursor.contact_storage.capacity(&compute.arenas[index]) < self.count {
            return Ok(Some((index, self.count)));
        }
        let mut from = 0;
        for &span in &self.ranges {
            encoder.copy_buffer_to_buffer(
                &self.buffer,
                from,
                &compute.pages[span.0],
                span.1,
                span.2,
            );
            from += span.2;
        }
        if self.key_bytes != 0 {
            let (buffer, to, _) = cursor.contact_storage.range(&compute.pages, self.keys);
            encoder.copy_buffer_to_buffer(
                &self.buffer,
                self.range_bytes,
                buffer,
                to,
                self.key_bytes,
            );
        }
        Ok(None)
    }
}
