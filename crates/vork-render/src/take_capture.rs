//! Read evaluated implicit fields directly from the pages consumed by the draw.
use std::io::Write as _;
use crate::{InstalledScene, Renderer, rigid_publication::TakeReceipt};
use anyhow::{Context, Result, ensure};
use std::{collections::{BTreeMap, BTreeSet}, ops::Range, sync::mpsc, time::{Duration, Instant}};

pub(crate) fn scalar_type(element: vork_scene::BufferType) -> vork_take::Scalar {
    use vork_scene::BufferType::*;
    match element {
        I32 | Ivec2 | Ivec3 | Ivec4 => vork_take::Scalar::I32,
        U32 | Uvec2 | Uvec3 | Uvec4 => vork_take::Scalar::U32,
        F32 | Vec2 | Vec3 | Vec4 | Mat4 => vork_take::Scalar::F32,
    }
}

pub(crate) fn triangle_indices(
    geometry: &vork_scene::v2::Geometry,
    buffers: &crate::buffers::SceneBuffers,
) -> Result<std::sync::Arc<Vec<u32>>> {
    if let Some(name) = &geometry.indices {
        Ok(buffers.data[name].words.shared())
    } else {
        let count = u32::try_from(buffers.data[&geometry.attributes["POSITION"]].count())?;
        Ok(std::sync::Arc::new((0..count).collect()))
    }
}

#[derive(serde::Serialize)]
pub struct TakePublishResult {
    pub generation: String,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub rigid_uncertified: BTreeMap<String, vork_take::UncertifiedSummary>,
}

impl Renderer {
    pub fn publish_take(
        &self,
        scene_path: &std::path::Path,
        output: &std::path::Path,
    ) -> Result<String> {
        Ok(self.publish_take_with_result(scene_path, output)?.generation)
    }

    pub fn publish_take_with_result(
        &self,
        scene_path: &std::path::Path,
        output: &std::path::Path,
    ) -> Result<TakePublishResult> {
        self.publish_take_with_ticks(scene_path, output, false)
    }

    pub fn publish_take_with_ticks(
        &self,
        scene_path: &std::path::Path,
        output: &std::path::Path,
        ticks: bool,
    ) -> Result<TakePublishResult> {
        vork_take::Writer::check_destination(output)?;
        let mut scene = crate::load_scene_document(scene_path)?;
        let profile = vork_scene::Profile::load("std/path")?;
        scene.apply_settings(profile.resolve(&Default::default())?)?;
        let base = scene_path.parent().unwrap_or(std::path::Path::new("."));
        self.install_with_options(scene, base, crate::InstallOptions::for_take())?
            .publish_take(self, output, ticks)
    }
}

impl crate::InstallOptions {
    pub(crate) fn for_take() -> Self {
        Self {
            simulation_outputs_only: true,
            gpu_color: false,
            readback: Default::default(),
            ..Default::default()
        }
    }
}

pub struct PendingField {
    staging: wgpu::Buffer,
    ready: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    submission: wgpu::SubmissionIndex,
    field_bytes: usize,
    status_messages: Vec<String>,
    pub dimensions: [u32; 3],
    /// Column-major transform from integer voxel centres to world space.
    pub grid_to_world: [f64; 16],
}

impl InstalledScene {
    /// Stage a field at an exact producer request. Later seeks can be submitted
    /// before the caller collects these bytes.
    pub fn stage_take_field(
        &self,
        renderer: &Renderer,
        node: &str,
        time: vork_time::Time,
    ) -> Result<PendingField> {
        let mut placements = self.draws.iter().filter_map(|draw| {
            let root = &self.roots[draw.object as usize];
            let field = draw.implicit.as_ref()?;
            (self.nodes[root.node].node.name == node).then_some((root, field, &draw.instances))
        });
        let (root, field, instances) = placements
            .next()
            .with_context(|| format!("no installed implicit field on node {node:?}"))?;
        ensure!(
            placements.next().is_none() && instances.len() == 1,
            "take field {node:?} has multiple placements"
        );
        let request = vork_time::Request::Exact(vork_time::exact::Germ::point(time.exact()));
        let mut samples = self.animation.samples();
        let mut nodes = crate::values::sample_storage(&self.nodes);
        let mut worlds: Vec<_> = self.nodes.iter().map(|n| n.world).collect();
        crate::values::sample_pose_inputs(
            &self.nodes,
            &self.assets,
            &self.animation,
            &self.targets,
            &request,
            &mut samples,
            &mut nodes,
            &mut worlds,
        )?;
        let world = root.world(&worlds).as_dmat4();
        let step = glam::DVec3::from_array(field.dims.map(|d| 2. / f64::from(d)));
        let local = glam::DMat4::from_translation(step * 0.5 - glam::DVec3::ONE)
            * glam::DMat4::from_scale(step);
        let grid_to_world = (world * local).to_cols_array();
        let bytes = field
            .dims
            .into_iter()
            .try_fold(4u64, |n, d| n.checked_mul(d.into()))
            .context("field byte size overflow")?;
        let size = bytes
            .checked_add(4 * field.statuses.len() as u64)
            .context("field staging size overflow")?;
        ensure!(
            size <= renderer.device.limits().max_buffer_size,
            "field exceeds GPU staging buffer limit"
        );
        let staging = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("take field and solver receipts"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        advance(self.compute.as_ref(), &mut encoder, request, self.take_instances.as_ref())?;
        for (page, span) in &field.spans {
            encoder.copy_buffer_to_buffer(
                page,
                u64::from(span.offset) * 4,
                &staging,
                u64::from(span.first) * 4,
                u64::from(span.count) * 4,
            );
        }
        let mut status_messages = Vec::with_capacity(field.statuses.len());
        for (i, (message, page, offset)) in field.statuses.iter().enumerate() {
            encoder.copy_buffer_to_buffer(page, *offset, &staging, bytes + i as u64 * 4, 4);
            status_messages.push(message.clone());
        }
        let (tx, ready) = mpsc::channel();
        encoder.map_buffer_on_submit(&staging, wgpu::MapMode::Read, .., move |value| {
            let _ = tx.send(value);
        });
        let submission = renderer.queue.submit([encoder.finish()]);
        Ok(PendingField {
            staging,
            ready,
            submission,
            field_bytes: bytes.try_into()?,
            status_messages,
            dimensions: field.dims,
            grid_to_world,
        })
    }
}

fn advance(
    compute: Option<&crate::compute::Compute>,
    encoder: &mut wgpu::CommandEncoder,
    request: vork_time::Request,
    rigid: Option<&RigidCapture>,
) -> Result<()> {
    let mut cursor = compute.map(|c| c.cursor.lock().unwrap());
    if let (Some(compute), Some(cursor)) = (compute, cursor.as_mut()) {
        compute.advance_take(encoder, cursor, &request, rigid.map(|r| &r.status_buffers))?;
    }
    Ok(())
}

impl PendingField {
    /// Return packed little-endian f32 values, x contiguous, after checking
    /// the solver's receipts from the same submission.
    pub fn collect(self, renderer: &Renderer) -> Result<Vec<u8>> {
        self.with_bytes(renderer, |bytes| Ok(bytes.to_vec()))
    }

    fn with_bytes<T>(self, renderer: &Renderer, use_bytes: impl FnOnce(&[u8]) -> Result<T>) -> Result<T> {
        renderer.wait(Some(self.submission))?;
        self.ready.recv()??;
        let mapped = self.staging.get_mapped_range(..);
        for (message, word) in self
            .status_messages
            .iter()
            .zip(mapped[self.field_bytes..].chunks_exact(4))
        {
            let status = u32::from_le_bytes(word.try_into()?);
            ensure!(status == 0, "{message} (code {status})");
        }
        use_bytes(&mapped[..self.field_bytes])
    }
}

impl InstalledScene {
    /// Publish the displayed implicit fields over the installed output clock.
    fn publish_take(&mut self, renderer: &Renderer, path: &std::path::Path, every_tick: bool) -> Result<TakePublishResult> {
        use vork_take::{Array, Scalar, Topology, Writer};
        let fields: std::collections::BTreeSet<_> = self
            .draws
            .iter()
            .filter(|draw| draw.implicit.is_some())
            .map(|draw| {
                self.nodes[self.roots[draw.object as usize].node]
                    .node
                    .name
                    .clone()
            })
            .collect();
        let volumes: Vec<_> = self.nodes.iter().enumerate().filter_map(|(index, node)| {
            let vork_scene::NodeKind::Mesh {geometry,..} = &node.node.kind else {return None};
            self.scene.geometry[geometry].tile_grid.as_ref()?;
            Some((index,geometry.clone()))
        }).collect();
        let mut streams = std::collections::BTreeMap::new();
        for (index, draw) in self
            .draws
            .iter()
            .enumerate()
            .filter(|(_, draw)| draw.computed)
        {
            let root = &self.roots[draw.object as usize];
            let node = &self.nodes[root.node].node;
            let vork_scene::NodeKind::Mesh { geometry, .. } = &node.kind else {
                continue;
            };
            let g = &self.scene.geometry[geometry];
            if !matches!(
                g.topology,
                vork_scene::Topology::Points | vork_scene::Topology::Triangles
            ) {
                continue;
            }
            // Publication reads the compute source buffers. The live chain
            // carries predecessor columns into its separate evaluated buffer.
            ensure!(
                draw.final_stage == Some(crate::geometry_chain::Kind::Compute)
                    && g.subdivision.is_none()
                    && g.face_vertex_counts.is_none(),
                "take output {} requires post-compute geometry evaluation; publish captures the compute stage, so keep compute the last geometry stage and triangulate without subdivision",
                node.name
            );
            if draw.deform.is_some() {
                let carried: Vec<_> = crate::geometry_chain::DEFORMED_COLUMNS
                    .into_iter()
                    .zip(crate::geometry_chain::carried_deformation_columns(&self.scene, g))
                    .filter_map(|(semantic, carried)| {
                        (carried && g.attributes.contains_key(semantic)).then_some(semantic)
                    })
                    .collect();
                ensure!(
                    carried.is_empty(),
                    "take output {} cannot capture {} from native deformation before compute; write those columns in the compute producer to publish this mesh",
                    node.name,
                    carried.join(", ")
                );
            }
            if let Some((_, instance)) =
                streams.insert(node.name.clone(), (index, root.instance_index))
            {
                ensure!(
                    instance == root.instance_index,
                    "take output {} has multiple instance clocks",
                    node.name
                );
            }
        }
        ensure!(
            !volumes.is_empty() || !fields.is_empty() || !streams.is_empty() || self.take_instances.is_some(),
            "scene has no evaluated fields, triangles, points or rigid instances to publish"
        );
        let rate = self.render.fps;
        let frames = crate::shot::clip_frame_count(&self.render)?;
        let mut random = [0; 16];
        getrandom::fill(&mut random).map_err(|e| anyhow::anyhow!("create take generation: {e}"))?;
        let generation = format!("{:032x}", u128::from_le_bytes(random));
        let directory = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        let mut writer = Writer::new(directory, generation.clone())?;
        let mut times = std::collections::BTreeSet::new();
        let mut samples = self.animation.samples();
        for frame in 0..frames {
            let nominal = vork_time::Request::Frame(frame.try_into()?, rate);
            let instant = nominal.exact()?;
            let insert = |at: &vork_time::exact::Rational,
                          times: &mut std::collections::BTreeSet<_>|
             -> Result<()> {
                times.insert(vork_time::Time::new(
                    at.numer().try_into()?,
                    at.denom().try_into()?,
                )?);
                Ok(())
            };
            insert(instant.value(), &mut times)?;
            self.animation
                .sample_shutter(nominal.numeric()?, &mut samples, &self.render);
            let shutter = samples
                .render
                .as_ref()
                .unwrap_or(&self.render)
                .motion_blur
                .as_ref();
            if let Some(blur) = shutter.filter(|s| s.shutter > 0.) {
                let width = vork_time::exact::ieee(blur.shutter)? / rate.exact();
                for position in [-0.5, 0.5] {
                    let offset =
                        vork_time::exact::ieee(position + blur.position.offset())? * &width;
                    let endpoint = (instant.value() + offset).max(Default::default());
                    let endpoint = self.animation.clamp_camera_request(
                        &instant,
                        &vork_time::exact::Germ::point(endpoint),
                        self.camera,
                    )?;
                    insert(endpoint.value(), &mut times)?;
                }
            }
        }
        let rigid = self.take_instances.as_ref();
        if let Some(capture) = rigid {
            writer.compact_instances();
            for output in &capture.outputs {
                ensure!(!fields.contains(&output.name) && !streams.contains_key(&output.name),
                    "take output {} has both evaluated mesh and rigid instance columns", output.name);
            }
        }
        let sim = self.scene.simulation.as_ref();
        let mut ticks = std::collections::BTreeSet::new();
        let mut rigid_ticks = std::collections::BTreeSet::new();
        let mut last_tick = 0;
        let request = |time: vork_time::Time| {
            vork_time::Request::Exact(vork_time::exact::Germ::point(time.exact()))
        };
        if let Some(sim) = sim {
            let last_sample = *times.last().context("empty take clock")?;
            // A take covers its whole duration, so a render at any frame rate stays inside it.
            let end = last_sample.exact().max(self.render.duration.exact());
            let end_request = vork_time::Request::Exact(vork_time::exact::Germ::point(end.clone()));
            last_tick = crate::compute::simulation_tick(sim, end_request)?;
            let tick_time = |tick| -> Result<vork_time::Time> {
                let instant = vork_time::Request::Tick(tick, sim.t0.clone(), sim.dt.clone()).exact()?;
                let value = instant.value();
                vork_time::Time::new(value.numer().try_into()?, value.denom().try_into()?)
            };
            if tick_time(last_tick)?.exact() < end {
                last_tick += 1;
            }
            if rigid.is_some() && !every_tick {
                rigid_ticks.extend([0, last_tick]);
                for &time in &times {
                    let tick = crate::compute::simulation_tick(sim, request(time))?;
                    rigid_ticks.insert(tick);
                    if tick_time(tick)? < time { rigid_ticks.insert(tick + 1); }
                }
            }
            for tick in 0..=last_tick {
                ticks.insert(tick_time(tick)?);
            }
            let exact = |clock: &vork_time::Clock| -> Result<vork_time::Time> {
                let value = clock.exact();
                vork_time::Time::new(value.numer().try_into()?, value.denom().try_into()?)
            };
            let clock = vork_take::Clock { t0: exact(&sim.t0)?, dt: exact(&sim.dt)? };
            // An output holds between solver ticks only if nothing else writes it. A per-frame
            // producer, such as one that writes positions at each shutter time, or a played take
            // changes it in between, so it stays exact only at its recorded samples.
            let compute = self.compute.as_ref();
            let mesh_outputs = fields.iter().chain(streams.keys())
                .chain(volumes.iter().map(|(index, _)| &self.nodes[*index].node.name));
            for name in mesh_outputs {
                let node = self.nodes.iter().find(|n| &n.node.name == name).context("take output node")?;
                let vork_scene::NodeKind::Mesh { geometry, .. } = &node.node.kind else {
                    anyhow::bail!("take output {name} is not geometry");
                };
                if compute.is_some_and(|c| c.holds_between_ticks(&self.scene.geometry[geometry])) {
                    writer.set_clock(name, clock)?;
                }
            }
            for output in rigid.iter().flat_map(|capture| &capture.outputs) {
                writer.set_clock(&output.name, clock)?;
            }
        }
        let started = Instant::now();
        let mut last_progress = started;
        if let Some(&time) = ticks.first() {
            let _ = writeln!(std::io::stderr(), "take publish: tick 0/{last_tick}, t={}s, ETA estimating", time.as_f64());
        }
        let output_count = fields.len() + volumes.len() + streams.len() + rigid.map_or(0, |r| r.outputs.len());
        let warnings = crate::warnings::Collector::default();
        let _scope = warnings.enter();
        let mut seen_warnings = 0;
        let mut uncertified_runs = UncertifiedRuns::default();
        let frame_seconds = rate.as_f64().recip();
        let mut prefix_end = None;
        let mut rigid_report = RigidReport::default();
        for &time in times.union(&ticks) {
            let tick = sim.map(|sim| crate::compute::simulation_tick(sim, request(time))).transpose()?;
            let canonical = ticks.contains(&time);
            let keep_rigid = canonical && (every_tick || tick.is_some_and(|tick| rigid_ticks.contains(&tick)));
            // Non-rigid geometry keeps its original solver and render sampling.
            let keep_geometry = canonical || times.contains(&time);
            let mut rigid_intervals = Vec::new();
            let interval = writer.interval(time, |interval| {
                if let Some(capture) = rigid.filter(|_| canonical) {
                    let tick = tick.context("rigid take has no simulation clock")?;
                    rigid_intervals = capture.capture(renderer, self.compute.as_ref(), time,
                        tick, keep_rigid, interval, &mut rigid_report)?;
                }
                for (index, geometry) in &volumes {
                    let node = &self.nodes[*index].node.name;
                    self.take_volume(renderer, *index, geometry, time, keep_geometry, interval)
                        .with_context(|| format!("output {node:?}"))?;
                }
                for (node, (draw, _)) in &streams {
                    self.take_geometry_columns(renderer, *draw, time, keep_geometry, interval)
                        .with_context(|| format!("output {node:?}"))?;
                }
                for node in &fields {
                    let result = (|| {
                        let field = self.stage_take_field(renderer, node, time)?;
                        let topology = Topology::Grid {
                            dimensions: field.dimensions,
                            grid_to_world: field.grid_to_world,
                        };
                        field.with_bytes(renderer, |bytes| {
                            let array = Array {
                                scalar: Scalar::F32,
                                components: 1,
                                count: (bytes.len() / 4) as u64,
                                semantic: "phi".into(),
                            };
                            check_sample(interval, node, topology, &[(array, bytes)], keep_geometry)
                        })
                    })();
                    result.with_context(|| format!("output {node:?}"))?;
                }
                Ok(())
            });
            let wrote_samples = match interval {
                Ok(wrote_samples) => wrote_samples,
                Err(error) => {
                    uncertified_runs.update(&[], frame_seconds, &rigid_report);
                    let clock = tick.map_or_else(String::new, |tick| format!("tick {tick}, "));
                    let error = error.context(format!("take publish refused at {clock}t={}s", time.as_f64()));
                    if let Some(end) = prefix_end {
                        let prefix = path.with_extension(format!("partial-{generation}.vtake"));
                        if let Err(save) = writer.publish(&prefix) {
                            return Err(error.context(format!("could not save playable prefix: {save:#}")));
                        }
                        return Err(error.context(format!(
                            "saved playable prefix through t={}s at {} (generation {generation})",
                            end, prefix.display()
                        )));
                    }
                    return Err(error);
                }
            };
            if wrote_samples && (rigid.is_none() || keep_rigid) && writer.output_count() == output_count {
                prefix_end = Some(time.as_f64());
            }
            if canonical {
                uncertified_runs.update(&rigid_intervals, frame_seconds, &rigid_report);
            }
            let warnings = warnings.snapshot();
            let new_warnings = warnings.len();
            let notices = warnings.into_iter().skip(seen_warnings).filter_map(|warning| {
                match warning.code {
                    "invalid_rigid_callback" | "invalid_smoke_callback"
                    | "rigid_diagnostic_readback_failed" | "smoke_diagnostic_readback_failed" => {
                        Some(vork_take::SimulationNotice {
                            code: warning.code.into(), details: warning.requested, message: warning.dropped,
                        })
                    }
                    _ => None,
                }
            }).collect();
            seen_warnings = new_warnings;
            writer.record_diagnostics(rigid_intervals, notices);
            if let Some(tick) = tick.filter(|_| canonical) {
                let now = Instant::now();
                if tick == 1 || tick == last_tick || now.duration_since(last_progress) >= Duration::from_secs(5) {
                    let eta = now.duration_since(started).as_secs_f64()
                        * f64::from(last_tick - tick) / (f64::from(tick) + 1.);
                    let _ = writeln!(std::io::stderr(), "take publish: tick {tick}/{last_tick}, t={}s, ETA {eta:.0}s", time.as_f64());
                    last_progress = now;
                }
            }
        }
        uncertified_runs.update(&[], frame_seconds, &rigid_report);
        let rigid_uncertified = writer.rigid_uncertified().clone();
        writer.publish(path)?;
        if let Some(summary) = rigid_report.summary(&rigid_uncertified, &uncertified_runs) {
            let _ = writeln!(std::io::stderr(), "{summary}");
        }
        Ok(TakePublishResult { generation, rigid_uncertified })
    }
}

fn check_sample(
    interval: &mut vork_take::Interval<'_>,
    node: &str,
    topology: vork_take::Topology,
    arrays: &[(vork_take::Array, &[u8])],
    store: bool,
) -> Result<()> {
    use vork_take::Topology;
    if let Topology::Grid { grid_to_world, .. } | Topology::SparseVolume { grid_to_world, .. } = &topology
        && let Some(element) = grid_to_world.iter().position(|value| !value.is_finite())
    {
        anyhow::bail!("attribute \"grid_to_world\": non-finite value at element {element}");
    }
    for (array, bytes) in arrays {
        if let Some((element, component, value)) = array.invalid_component(bytes) {
            let problem = if value.is_finite() { "negative width" } else { "non-finite value" };
            anyhow::bail!("attribute {:?}: {problem} at element {element}, component {component} ({value})", array.semantic);
        }
    }
    if store {
        interval.append(node, topology, arrays)?;
    }
    Ok(())
}

impl InstalledScene {
    fn take_volume(
        &self,
        renderer: &Renderer,
        node: usize,
        geometry: &str,
        time: vork_time::Time,
        pack: bool,
        interval: &mut vork_take::Interval<'_>,
    ) -> Result<()> {
        use vork_take::{Array, Scalar, Topology};
        let geometry = &self.scene.geometry[geometry];
        let grid = geometry.tile_grid.as_ref().unwrap();
        let compute = self.compute.as_ref().context("sparse volume requires a producer")?;
        let request = vork_time::Request::Exact(vork_time::exact::Germ::point(time.exact()));
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        let channels = {
            let mut cursor = compute.cursor.lock().unwrap();
            compute.advance_take(&mut encoder, &mut cursor, &request,
                self.take_instances.as_ref().map(|r| &r.status_buffers))?;
            crate::sparse_volume::capture(renderer, compute, &cursor, &self.scene, geometry,
                |_| true, pack, &mut encoder, None)?
        };
        if !pack {
            return Ok(());
        }
        let mut samples = self.animation.samples();
        let mut nodes = crate::values::sample_storage(&self.nodes);
        let mut worlds: Vec<_> = self.nodes.iter().map(|n| n.world).collect();
        crate::values::sample_pose_inputs(&self.nodes, &self.assets, &self.animation, &self.targets,
            &request, &mut samples, &mut nodes, &mut worlds)?;
        let step = glam::DVec3::from_array(grid.dimensions.map(|n| 2. / f64::from(n)));
        let local = glam::DMat4::from_translation(0.5 * step - glam::DVec3::ONE)
            * glam::DMat4::from_scale(step);
        let topology = Topology::SparseVolume {
            dimensions: grid.dimensions,
            ambient_kelvin: grid.ambient_kelvin,
            grid_to_world: (worlds[node].as_dmat4() * local).to_cols_array(),
        };
        let arrays: Vec<_> = channels.iter().map(|channel| {
            let array = Array {
                scalar: Scalar::U32,
                components: 1,
                count: channel.words.len() as u64,
                semantic: channel.name.clone(),
            };
            (array, bytemuck::cast_slice(&channel.words))
        }).collect();
        check_sample(interval, &self.nodes[node].node.name, topology, &arrays, true)
    }

    fn take_geometry_columns(
        &self,
        renderer: &Renderer,
        index: usize,
        time: vork_time::Time,
        store: bool,
        interval: &mut vork_take::Interval<'_>,
    ) -> Result<()> {
        use vork_take::{Array, Topology};
        let draw = &self.draws[index];
        let node = &self.nodes[self.roots[draw.object as usize].node].node;
        let vork_scene::NodeKind::Mesh { geometry, .. } = &node.kind else {
            anyhow::bail!("expected geometry on {}", node.name);
        };
        let g = &self.scene.geometry[geometry];
        let compute = self.compute.as_ref().context("geometry producer missing")?;
        let buffers = compute
            .geometry_buffers(draw.object)
            .context("geometry columns missing")?;
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        advance(
            Some(compute),
            &mut encoder,
            vork_time::Request::Exact(vork_time::exact::Germ::point(time.exact())),
            self.take_instances.as_ref(),
        )?;
        let mut columns = Vec::new();
        let mut size = 0;
        for (semantic, name) in g.take_columns()
            .chain(g.count.iter().map(|n| ("count", n)))
            .chain(g.status.iter().map(|s| ("status", &s.buffer)))
        {
            let binding = buffers
                .bindings
                .get(name)
                .with_context(|| format!("missing geometry column {name}"))?;
            let scalar = scalar_type(self.scene.buffers[name].element_type);
            columns.push((semantic, binding, scalar, size));
            size += u64::from(binding.count) * u64::from(binding.width) * 4;
        }
        ensure!(
            size > 0 && size <= renderer.device.limits().max_buffer_size,
            "invalid geometry staging size {size}"
        );
        let staging = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("take geometry columns and live count"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for (_, binding, _, start) in &columns {
            let stride = u64::from(binding.width) * 4;
            for span in &binding.spans {
                encoder.copy_buffer_to_buffer(
                    &buffers.storage[span.page as usize],
                    u64::from(span.offset) * 4,
                    &staging,
                    start + u64::from(span.first) * stride,
                    u64::from(span.count) * stride,
                );
            }
        }
        let (tx, ready) = mpsc::channel();
        encoder.map_buffer_on_submit(&staging, wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        let submission = renderer.queue.submit([encoder.finish()]);
        renderer.wait(Some(submission))?;
        ready.recv()??;
        let mapped = staging.get_mapped_range(..);
        let mut live = buffers.bindings[&g.attributes["POSITION"]].count;
        for (semantic, _, _, start) in &columns {
            if *semantic == "count" || *semantic == "status" {
                let offset = usize::try_from(*start)?;
                let word = u32::from_le_bytes(mapped[offset..offset + 4].try_into()?);
                if *semantic == "count" {
                    live = word;
                } else {
                    ensure!(
                        word == 0,
                        "{}: {} ({word})",
                        node.name,
                        g.status.as_ref().unwrap().message
                    );
                }
            }
        }
        let mut arrays = Vec::new();
        for (semantic, binding, scalar, start) in columns {
            if semantic == "count" || semantic == "status" {
                continue;
            }
            ensure!(
                live <= binding.count,
                "{} live elements exceed {semantic} capacity",
                node.name
            );
            let end = start + u64::from(live) * u64::from(binding.width) * 4;
            let data = &mapped[usize::try_from(start)?..usize::try_from(end)?];
            arrays.push((
                Array {
                    scalar,
                    components: binding.width.try_into()?,
                    count: live.into(),
                    semantic: semantic.into(),
                },
                data,
            ));
        }
        let topology = if matches!(g.topology, vork_scene::Topology::Triangles) {
            if store {
                let indices = &self.take_indices[geometry];
                arrays.push((
                    Array {
                        scalar: vork_take::Scalar::U32,
                        components: 1,
                        count: indices.len().try_into()?,
                        semantic: "indices".into(),
                    },
                    bytemuck::cast_slice(indices.as_slice()),
                ));
            }
            Topology::Triangles
        } else {
            Topology::Points
        };
        check_sample(interval, &node.name, topology, &arrays, store)
    }
}

struct RigidOutput {
    name: String,
    solver: usize,
    columns: Vec<(vork_take::Array, Range<usize>)>,
}

struct RigidSolver {
    name: String,
    receipt: TakeReceipt<usize>,
    columns: [Range<usize>; 5],
    colliders: Vec<(Range<u32>, String)>,
}

type TakeCopies = Vec<(wgpu::Buffer, u64, u64, u64)>;
pub(crate) struct RigidCapture {
    outputs: Vec<RigidOutput>,
    status_buffers: BTreeSet<String>,
    solvers: Vec<RigidSolver>,
    copies: TakeCopies,
    staging: wgpu::Buffer,
}

fn stage_column(
    buffers: &crate::buffers::ProgramBuffers,
    name: &str,
    rows: u32,
    copies: &mut TakeCopies,
    size: &mut u64,
) -> Result<Range<usize>> {
    let binding = &buffers.bindings[name];
    let start = *size;
    let stride = u64::from(binding.width) * 4;
    ensure!(rows <= binding.count, "take column {name} has fewer than {rows} rows");
    *size += u64::from(rows) * stride;
    for span in binding.spans.iter().filter(|span| span.first < rows) {
        let count = span.count.min(rows - span.first);
        copies.push((buffers.storage[span.page as usize].clone(), u64::from(span.offset) * 4,
            start + u64::from(span.first) * stride, u64::from(count) * stride));
    }
    Ok(start.try_into()?..(*size).try_into()?)
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

impl RigidCapture {
    pub(crate) fn install(
        renderer: &Renderer,
        scene: &vork_scene::Scene,
        buffers: &crate::buffers::ProgramBuffers,
        nodes: &[crate::install::EvalNode],
        roots: &[crate::install::MeshRoot],
        draws: &[crate::install::Draw],
        owners: &BTreeMap<String, crate::programs::solvers::RigidReceiptOwner>,
    ) -> Result<Option<Self>> {
        use vork_scene::NodeKind;
        let groups = crate::rigid_publication::groups(scene);
        let drawn: std::collections::BTreeSet<_> = draws.iter()
            .map(|draw| roots[draw.object as usize].node).collect();
        let mut outputs = Vec::new();
        let mut copies = Vec::new();
        let mut size = 0u64;
        let mut solver_indices = BTreeMap::new();
        let mut solvers = Vec::new();
        for index in drawn {
            let node = &nodes[index].node;
            let NodeKind::Mesh { instances: Some(inst), .. } = &node.kind else { continue; };
            let Some(group) = inst.attributes.get("TRANSLATION").and_then(|name| groups.get(name)) else { continue; };
            ensure!(inst.count.is_none() && inst.ids.is_some()
                && inst.attributes.get("ROTATION") == Some(&group.rotation)
                && inst.attributes.get("POSITION") == Some(&group.centre)
                && inst.attributes.get("turn") == Some(&group.turn),
                "rigid take output {} needs its published pose and identity columns", node.name);
            let mut columns = Vec::new();
            for (semantic, name) in inst.take_columns() {
                let binding = &buffers.bindings[name];
                let range = stage_column(buffers, name, binding.count, &mut copies, &mut size)?;
                columns.push((vork_take::Array {
                    scalar: scalar_type(scene.buffers[name].element_type),
                    components: binding.width.try_into()?,
                    count: binding.count.into(),
                    semantic: semantic.into(),
                }, range));
            }
            let solver = match solver_indices.entry(&group.status) {
                std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let index = solvers.len();
                    let receipt = group.stage_take_receipt(|name, row| {
                        let binding = &buffers.bindings[name];
                        let span = binding.spans.iter().find(|s| row >= s.first && row - s.first < s.count)
                            .context("missing rigid interval receipt")?;
                        let offset = size.try_into()?;
                        copies.push((buffers.storage[span.page as usize].clone(),
                            u64::from(span.offset + row - span.first) * 4, size, 4));
                        size += 4;
                        Ok(offset)
                    })?;
                    let mut columns = std::array::from_fn(|_| 0..0);
                    // Only active bodies have island membership. The solver's
                    // later collider rows can still appear as witness IDs.
                    let owner = owners.get(&group.status).with_context(|| {
                        format!("rigid take output {:?} has no admitted solver record", node.name)
                    })?;
                    for (range, name) in columns.iter_mut().zip(&group.interval_columns) {
                        *range = stage_column(buffers, name, owner.bodies, &mut copies, &mut size)?;
                    }
                    solvers.push(RigidSolver { name: owner.name.clone(), receipt, columns, colliders: group.colliders.clone() });
                    *entry.insert(index)
                }
            };
            outputs.push(RigidOutput { name: node.name.clone(), solver, columns });
        }
        if outputs.is_empty() {
            return Ok(None);
        }
        ensure!(size <= renderer.device.limits().max_buffer_size, "rigid take staging exceeds GPU buffer limit");
        let staging = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rigid take tick and interval receipts"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Ok(Some(Self { outputs, status_buffers: solver_indices.into_keys().cloned().collect(), solvers, copies, staging }))
    }

    fn capture(
        &self,
        renderer: &Renderer,
        compute: Option<&crate::compute::Compute>,
        time: vork_time::Time,
        tick: u32,
        store: bool,
        interval: &mut vork_take::Interval<'_>,
        report: &mut RigidReport,
    ) -> Result<Vec<vork_take::RigidInterval>> {
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        advance(compute, &mut encoder,
            vork_time::Request::Exact(vork_time::exact::Germ::point(time.exact())), Some(self))?;
        for (page, offset, start, size) in &self.copies {
            encoder.copy_buffer_to_buffer(page, *offset, &self.staging, *start, *size);
        }
        let (tx, ready) = mpsc::channel();
        encoder.map_buffer_on_submit(&self.staging, wgpu::MapMode::Read, .., move |value| {
            let _ = tx.send(value);
        });
        let submission = renderer.queue.submit([encoder.finish()]);
        renderer.wait(Some(submission))?;
        ready.recv()??;
        let mapped = self.staging.get_mapped_range(..);
        let result = self.write_samples(&mapped, tick, store, interval, report);
        drop(mapped);
        self.staging.unmap();
        result
    }

    fn write_samples(
        &self,
        mapped: &[u8],
        tick: u32,
        store: bool,
        interval: &mut vork_take::Interval<'_>,
        report: &mut RigidReport,
    ) -> Result<Vec<vork_take::RigidInterval>> {
        let mut certified = Vec::with_capacity(self.solvers.len());
        let mut intervals = Vec::new();
        for (index, solver) in self.solvers.iter().enumerate() {
            let outputs = || self.outputs.iter().filter(|output| output.solver == index);
            let TakeReceipt { sweeps, exhausted, initial_overlap, .. } = solver.check_receipt(mapped, outputs())?;
            let can_interpolate = tick == 0 || (sweeps == 1 && exhausted == 0);
            certified.push(can_interpolate);
            let captured = (!can_interpolate).then(|| {
                let mut interval = solver.interval(mapped, tick, sweeps);
                interval.outputs = outputs().map(|output| output.name.clone()).collect();
                interval
            });
            let summary = report.solvers.entry(solver.name.clone()).or_insert_with(|| SolverReport {
                colliders: solver.colliders.clone(),
                ..Default::default()
            });
            summary.advances += u64::from(tick != 0);
            summary.uncertified += u64::from(!can_interpolate);
            summary.record(initial_overlap, outputs(), mapped);
            intervals.extend(captured);
        }
        for output in &self.outputs {
            let certified = certified[output.solver];
            let topology = vork_take::Topology::Instances { certified };
            let arrays: Vec<_> = output.columns.iter().map(|(array, range)| {
                (array.clone(), &mapped[range.clone()])
            }).collect();
            check_sample(interval, &output.name, topology, &arrays, store)
                .with_context(|| format!("output {:?}", output.name))?;
        }
        Ok(intervals)
    }
}

impl RigidSolver {
    fn check_receipt<'a>(
        &self,
        mapped: &[u8],
        mut outputs: impl Iterator<Item = &'a RigidOutput>,
    ) -> Result<TakeReceipt<u32>> {
        let receipt = self.receipt.decode(mapped);
        let tick = receipt.fail_tick;
        if tick == u32::MAX {
            return Ok(receipt);
        }
        let detail = crate::compute::rigid_failure_reason(receipt.fail_code, receipt.required);
        let body = receipt.fail_body;
        if body == u32::MAX {
            anyhow::bail!(
                "rigid solver group {:?} refused the advance from tick {tick}: {detail}. No single element is at fault.",
                self.name
            );
        }
        let id = body.to_le_bytes();
        if let Some(owner) = outputs.find(|candidate| candidate.columns.iter().any(|(column, range)| {
            column.semantic == "id" && mapped[range.clone()].chunks_exact(4).any(|word| word == id)
        })) {
            anyhow::bail!(
                "node {:?} (instance ID {body}): rigid solver refused the advance from tick {tick}: {detail}",
                owner.name
            );
        }
        if let Some(node) = collider_label(&self.colliders, body) {
            anyhow::bail!(
                "collider node {node:?}: rigid solver refused the advance from tick {tick}: {detail}"
            );
        }
        anyhow::bail!(
            "rigid solver group {:?} refused the advance from tick {tick}, instance ID {body}: {detail}",
            self.name
        );
    }

    fn interval(&self, bytes: &[u8], tick: u32, sweeps: u32) -> vork_take::RigidInterval {
        use vork_take::{RigidInterval, RigidIsland, RigidNotice};
        let [parent, local_sweeps, uncertified, limit_a, limit_b] = self.columns.each_ref().map(|range| &bytes[range.clone()]);
        let read = |column: &[u8], row: u32| word(column, row as usize * 4);
        let mut groups = BTreeMap::<u32, Vec<u32>>::new();
        for (body, root) in parent.chunks_exact(4).enumerate() {
            let root = u32::from_le_bytes(root.try_into().unwrap());
            if read(local_sweeps, root) != 0 {
                groups.entry(root).or_default().push(body as u32);
            }
        }
        let mut notices = Vec::new();
        let islands: Vec<_> = groups.into_iter().filter_map(|(id, bodies)| {
            let sweeps = read(local_sweeps, id);
            let seconds = f32::from_bits(read(uncertified, id));
            if sweeps <= 1 && seconds <= 0. && bodies.len() == 1 {
                return None;
            }
            let limiting_elements = if seconds > 0. {
                notices.push(RigidNotice::RigidSweepsExhausted { island: id });
                [read(limit_a, id), read(limit_b, id)].into_iter().filter(|&row| row != u32::MAX).collect()
            } else {
                Vec::new()
            };
            Some(RigidIsland { id, bodies, sweeps, uncertified_seconds: (seconds > 0.).then_some(seconds), limiting_elements })
        }).collect();
        RigidInterval { tick, solver: self.name.clone(), outputs: Vec::new(), sweeps, islands, notices }
    }
}

#[derive(Default)]
struct RigidReport {
    solvers: BTreeMap<String, SolverReport>,
}

#[derive(Default)]
struct SolverReport {
    bodies: BTreeMap<u32, BodyReport>,
    colliders: Vec<(Range<u32>, String)>,
    advances: u64,
    uncertified: u64,
    initial_overlap: Option<(u32, [u32; 2])>,
    worst_gain: Option<(f64, u32)>,
}

struct BodyReport {
    output: String,
    lowest_speed: f64,
}

impl SolverReport {
    fn record<'a>(
        &mut self,
        [overlaps, a, b]: [u32; 3],
        outputs: impl Iterator<Item = &'a RigidOutput>,
        mapped: &[u8],
    ) {
        if overlaps != u32::MAX {
            self.initial_overlap = Some((overlaps, [a, b]));
        }
        for output in outputs {
            let column = |semantic| output.columns.iter()
                .find(|(column, _)| column.semantic == semantic)
                .map(|(_, range)| &mapped[range.clone()]);
            let (Some(ids), Some(velocities)) = (column("id"), column("velocity")) else { continue };
            for (id, velocity) in ids.chunks_exact(4).zip(velocities.chunks_exact(12)) {
                let id = word(id, 0);
                let xyz = [0, 4, 8].map(|offset| f64::from(f32::from_bits(word(velocity, offset))));
                let speed = glam::DVec3::from_array(xyz).length();
                let body = self.bodies.entry(id).or_insert_with(|| BodyReport {
                    output: output.name.clone(),
                    lowest_speed: speed,
                });
                body.lowest_speed = body.lowest_speed.min(speed);
                let gain = speed - body.lowest_speed;
                if self.worst_gain.is_none_or(|(worst, _)| gain > worst) {
                    self.worst_gain = Some((gain, id));
                }
            }
        }
    }

    fn label(&self, id: u32) -> String {
        if let Some(body) = self.bodies.get(&id) {
            format!("{} (instance ID {id})", body.output)
        } else if let Some(node) = collider_label(&self.colliders, id) {
            node.to_owned()
        } else {
            format!("instance ID {id}")
        }
    }

    fn labels(&self, ids: &[u32]) -> Vec<String> {
        ids.iter().map(|&id| self.label(id)).collect()
    }
}

fn collider_label(colliders: &[(Range<u32>, String)], id: u32) -> Option<&str> {
    colliders.iter().find(|(range, _)| range.contains(&id)).map(|(_, node)| node.as_str())
}

impl RigidReport {
    fn summary(
        &self,
        totals: &BTreeMap<String, vork_take::UncertifiedSummary>,
        runs: &UncertifiedRuns,
    ) -> Option<String> {
        use std::fmt::Write;
        if self.solvers.is_empty() {
            return None;
        }
        let mut summary = "take publish summary:".to_owned();
        for (name, solver) in &self.solvers {
            let SolverReport { advances, uncertified, .. } = solver;
            let percent = if *advances == 0 { 0. } else { 100. * *uncertified as f64 / *advances as f64 };
            let total = totals.get(name).map_or(0., vork_take::UncertifiedSummary::seconds);
            let longest = runs.longest.get(name);
            let seconds = longest.map_or(0., |(seconds, _)| *seconds);
            write!(summary, " solver {name:?}: {total:.9} s degraded, longest degraded run {seconds:.9} s").unwrap();
            if let Some((_, body)) = longest {
                write!(summary, " on {:?}", solver.label(*body)).unwrap();
            }
            write!(summary, ", {uncertified}/{advances} uncertified advances ({percent:.1}%)").unwrap();
            if let Some((gain, body)) = solver.worst_gain {
                write!(summary, ", worst speed gained {gain:.6} m/s on {:?}", solver.label(body)).unwrap();
            } else {
                summary.push_str(", worst speed gained unavailable");
            }
            if let Some((overlaps, [a, b])) = solver.initial_overlap.filter(|(count, _)| *count > 0) {
                write!(summary, ", {overlaps} initial overlaps, first {:?} and {:?}", solver.label(a), solver.label(b)).unwrap();
            }
            summary.push(';');
        }
        summary.pop();
        Some(summary)
    }
}

// Track body identities across island splits and merges. Bodies whose
// uncertified runs end together with the same history share a warning. The
// take retains each tick.
#[derive(Default)]
struct UncertifiedRuns {
    active: BTreeMap<(String, u32), (u32, u32, f64)>,
    longest: BTreeMap<String, (f64, u32)>,
}

impl UncertifiedRuns {
    fn update(&mut self, intervals: &[vork_take::RigidInterval], frame_seconds: f64, report: &RigidReport) {
        for ((solver, start, end, bits), bodies) in self.finished(intervals) {
            let seconds = f64::from_bits(bits);
            let longest = self.longest.entry(solver.clone()).or_insert((seconds, bodies[0]));
            if seconds > longest.0 {
                *longest = (seconds, bodies[0]);
            }
            let bodies = report.solvers[&solver].labels(&bodies);
            let severity = if seconds > frame_seconds { "WARNING: " } else { "" };
            let _ = writeln!(std::io::stderr(), "{severity}rigid_sweeps_exhausted: solver {solver:?}, bodies {bodies:?}, ticks {start} through {end}: advanced {seconds:.9} seconds uncertified");
        }
    }

    fn finished(&mut self, intervals: &[vork_take::RigidInterval])
        -> BTreeMap<(String, u32, u32, u64), Vec<u32>>
    {
        let mut previous = std::mem::take(&mut self.active);
        for interval in intervals {
            let tick = interval.tick;
            for island in &interval.islands {
                let Some(uncertified) = island.uncertified_seconds else { continue };
                for &body in &island.bodies {
                    let key = (interval.solver.clone(), body);
                    let (start, _, seconds) = previous.remove(&key).unwrap_or((tick, tick, 0.));
                    self.active.insert(key, (start, tick, seconds + f64::from(uncertified)));
                }
            }
        }
        let mut ended = BTreeMap::<_, Vec<u32>>::new();
        for ((solver, body), (start, end, seconds)) in previous {
            ended.entry((solver, start, end, seconds.to_bits())).or_default().push(body);
        }
        ended
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_heap;
    use vork_take::{Array, Reader, RigidNotice, Scalar, Topology, Writer};
    use vork_time::{Time, exact::Germ};

    #[test]
    fn rigid_receipt_names_the_solver_for_capacity_and_the_node_for_a_body() {
        let solver = RigidSolver {
            name: "crowd".into(),
            colliders: vec![(20..25, "paddle".into())],
            columns: std::array::from_fn(|_| 0..0),
            receipt: TakeReceipt {
                sweeps: 0, exhausted: 20, fail_tick: 4, fail_body: 16, fail_code: 12,
                required: 8, initial_overlap: [0; 3],
            },
        };
        let output = |index, offset| RigidOutput {
            name: format!("crowd_pieces_{index}"),
            solver: 0,
            columns: vec![(Array {
                scalar: Scalar::U32,
                components: 1,
                count: 1,
                semantic: "id".into(),
            }, offset..offset + 4)],
        };
        let outputs = [output(0, 24), output(1, 28)];
        let bytes = |words: [u32; 8]| words.map(u32::to_le_bytes).concat();
        let capacity = bytes([2, 41, 96, 0, u32::MAX, 1, 1, 17]);
        let error = solver.check_receipt(&capacity, outputs.iter()).unwrap_err();
        assert_eq!(
            error.to_string(),
            "rigid solver group \"crowd\" refused the advance from tick 41: rigid contact storage needs 96 pairs. No single element is at fault."
        );
        let bad_body = bytes([2, 41, 0, 4, 17, 0, 1, 17]);
        let error = solver.check_receipt(&bad_body, outputs.iter()).unwrap_err();
        assert!(error.to_string().starts_with(
            "node \"crowd_pieces_1\" (instance ID 17): rigid solver refused the advance from tick 41: integrated velocity is nonfinite"
        ));
        let bad_collider = bytes([2, 41, 0, 2, 23, 0, 1, 17]);
        let error = solver.check_receipt(&bad_collider, outputs.iter()).unwrap_err();
        assert!(error.to_string().starts_with(
            "collider node \"paddle\": rigid solver refused the advance from tick 41:"
        ));
        let success = bytes([1, u32::MAX, 0, 0, u32::MAX, 0, 1, 17]);
        let receipt = solver.check_receipt(&success, outputs.iter()).unwrap();
        assert_eq!((receipt.sweeps, receipt.exhausted), (1, 0));
    }

    #[test]
    fn rigid_interval_names_uncertified_members_and_leaves_out_free_islands() {
        let none = u32::MAX;
        let columns = [
            [0, 0, 2, 3, 3, 5],
            [255, 0, 1, 2, 0, 0],
            [0.003f32.to_bits(), 0, 0, 0, 0, 0],
            [1, none, none, none, none, none],
            [5, none, none, none, none, none],
        ];
        let bytes: Vec<_> = columns.into_iter().flatten().flat_map(u32::to_le_bytes).collect();
        let capture = RigidSolver {
            name: "rig".into(),
            colliders: Vec::new(),
            receipt: TakeReceipt {
                sweeps: 0, exhausted: 20, fail_tick: 4, fail_body: 16, fail_code: 12,
                required: 8, initial_overlap: [0; 3],
            },
            columns: [0..24, 24..48, 48..72, 72..96, 96..120],
        };
        let interval = capture.interval(&bytes, 7, 257);
        assert_eq!(interval.tick, 7);
        assert_eq!(interval.islands.len(), 2);
        assert_eq!(interval.islands[0].bodies, [0, 1]);
        assert_eq!(interval.islands[0].limiting_elements, [1, 5]);
        assert!((interval.islands[0].uncertified_seconds.unwrap() - 0.003).abs() < 1e-7);
        assert_eq!(interval.islands[1].bodies, [3, 4]);
        assert!(interval.islands[1].uncertified_seconds.is_none());
        assert!(matches!(&interval.notices[..], [RigidNotice::RigidSweepsExhausted { island: 0 }]));
    }

    #[test]
    fn rigid_take_summary_measures_continuous_uncertified_runs() {
        use vork_take::{RigidInterval, RigidIsland, RigidNotice};

        let output = RigidOutput {
            name: "marbles".into(),
            solver: 0,
            columns: [
                ("id", Scalar::U32, 1, 0..4),
                ("velocity", Scalar::F32, 3, 4..16),
            ].into_iter().map(|(semantic, scalar, components, range)| {
                (Array { scalar, components, count: 1, semantic: semantic.into() }, range)
            }).collect(),
        };
        let mut summary = SolverReport {
            colliders: vec![(12..13, "press".into())],
            ..Default::default()
        };
        let tick = |tick| RigidInterval {
            tick,
            solver: "rig".into(),
            outputs: vec!["marbles".into()],
            sweeps: 255,
            islands: vec![RigidIsland {
                id: 0, bodies: vec![0], sweeps: 255, uncertified_seconds: Some(0.002),
                limiting_elements: vec![0, 12],
            }],
            notices: vec![RigidNotice::RigidSweepsExhausted { island: 0 }],
        };
        let sample = |vx: f32| [0, vx.to_bits(), 0, 0].map(u32::to_le_bytes).concat();
        summary.record([u32::MAX, 0, 0], [&output].into_iter(), &sample(10.));
        for index in 1..=110 {
            summary.record([1, 0, 12], [&output].into_iter(), &sample(10. + index as f32));
        }
        // Gain includes free advances and is measured from an earlier speed.
        summary.record([1, 0, 12], [&output].into_iter(), &sample(200.));
        summary.record([1, 0, 12], [&output].into_iter(), &sample(203.));
        assert_eq!(summary.worst_gain, Some((193., 0)));
        assert_eq!(summary.initial_overlap, Some((1, [0, 12])));
        assert_eq!(summary.labels(&[0, 12]), ["marbles (instance ID 0)", "press"]);

        // A reversal at the same speed is not a speed gain.
        summary.record([1, 0, 12], [&output].into_iter(), &sample(-203.));
        assert_eq!(summary.worst_gain, Some((193., 0)));

        summary.advances = 112;
        summary.uncertified = 111;
        let report = RigidReport { solvers: BTreeMap::from([("rig".into(), summary)]) };
        let dir = tempfile::tempdir().unwrap();
        let mut writer = Writer::new(dir.path(), "g".into()).unwrap();
        let mut runs = UncertifiedRuns::default();
        for i in 1..=110 {
            let intervals = vec![tick(i)];
            runs.update(&intervals, 1. / 24., &report);
            writer.record_diagnostics(intervals, Vec::new());
        }
        runs.update(&[], 1. / 24., &report);
        let summary = report.summary(writer.rigid_uncertified(), &runs).unwrap();
        assert_eq!(summary.lines().count(), 1);
        assert!(summary.contains(r#"0.220000010 s degraded, longest degraded run 0.220000010 s on "marbles (instance ID 0)""#), "{summary}");
        assert!(summary.contains("111/112 uncertified advances (99.1%)"), "{summary}");
        assert!(summary.contains(r#"worst speed gained 193.000000 m/s on "marbles (instance ID 0)""#), "{summary}");
        assert!(summary.contains(r#"first "marbles (instance ID 0)" and "press""#), "{summary}");
    }

    #[test]
    fn exhausted_warning_accumulates_each_bodys_uncertified_time_across_an_island_split() {
        let interval = |tick, bodies| vork_take::RigidInterval {
            tick, solver: "pile".into(), outputs: vec![], sweeps: 64, notices: vec![],
            islands: vec![vork_take::RigidIsland {
                id: 1, bodies, sweeps: 64, uncertified_seconds: Some(0.03125), limiting_elements: vec![],
            }],
        };
        let mut runs = UncertifiedRuns::default();
        assert!(runs.finished(&[interval(10, vec![1, 2, 3])]).is_empty());
        let released = runs.finished(&[interval(11, vec![1, 3])]);
        assert_eq!(released[&("pile".into(), 10, 10, 0.03125_f64.to_bits())], [2]);
        let released = runs.finished(&[]);
        assert_eq!(released[&("pile".into(), 10, 11, 0.0625_f64.to_bits())], [1, 3]);
        assert!(runs.finished(&[]).is_empty());
    }

    #[test]
    fn publication_streams_borrowed_outputs_and_discards_a_rejected_interval() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("prefix.vtake");
        let mut writer = Writer::new(directory.path(), "generation".into())?;
        // Stand in for mapped producer data. Keep this allocation outside the
        // measurement and reuse it as each successive output is staged.
        let payload = vec![0; 1 << 20];
        let names: Vec<_> = (0..16).map(|i| format!("points-{i}")).collect();
        let column = Array {
            scalar: Scalar::F32,
            components: 1,
            count: (payload.len() / 4) as u64,
            semantic: "value".into(),
        };
        let write = |writer: &mut Writer, time, store, fail| writer.interval(time, |interval| {
            for name in &names {
                check_sample(interval, name, Topology::Points, &[(column.clone(), &payload)], store)?;
            }
            if fail {
                let mut last = column.clone();
                last.count = 1;
                check_sample(interval, "last", Topology::Points, &[(last, &f32::NAN.to_le_bytes())], store)?;
            }
            Ok(())
        });
        let (accepted, stored_bytes) = test_heap::peak(|| write(&mut writer, Time::ZERO, true, false));
        assert!(accepted?);
        let (checked, checked_bytes) = test_heap::peak(|| write(&mut writer, Time::integer(1), false, false));
        assert!(!checked?);
        let (rejected, rejected_bytes) = test_heap::peak(|| write(&mut writer, Time::integer(2), true, true));
        assert!(rejected.unwrap_err().to_string().contains("non-finite value at element 0"));
        for bytes in [stored_bytes, checked_bytes, rejected_bytes] {
            assert!(bytes < 64 * 1024, "retained {bytes} heap bytes while streaming");
        }
        eprintln!("peak extra heap: stored {stored_bytes}, check-only {checked_bytes}, rejected {rejected_bytes} bytes");
        writer.publish(&path)?;
        let reader = Reader::open(&path, "generation")?;
        let seek = Germ::point(Time::integer(2).exact());
        assert_eq!(reader.outputs().count(), names.len());
        for name in &names {
            assert_eq!(reader.sample_times(name)?.collect::<Vec<_>>(), [Time::ZERO]);
            assert_eq!(reader.held_time(name, &seek)?, Time::ZERO);
        }
        assert_eq!(reader.read(&names[0], &seek)?.arrays[0].1.len(), payload.len());
        assert!(path.metadata()?.len() < (names.len() * payload.len() + 8192) as u64);
        Ok(())
    }
}
