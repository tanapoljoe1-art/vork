//! Read evaluated implicit fields directly from the pages consumed by the draw.
use std::io::Write as _;
use crate::{InstalledScene, Renderer};
use anyhow::{Context, Result, ensure};
use std::{collections::{BTreeMap, BTreeSet}, ops::Range, sync::{Mutex, mpsc}, time::{Duration, Instant}};
use vork_std::sim::{TakeObserver, TakeTickStatus};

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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub events: Option<vork_take::EventStreams>,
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
    instances: Option<&InstanceTakeCapture>,
) -> Result<()> {
    advance_with_receipt(compute, encoder, request, instances, None)
}

fn advance_with_receipt(
    compute: Option<&crate::compute::Compute>,
    encoder: &mut wgpu::CommandEncoder,
    request: vork_time::Request,
    instances: Option<&InstanceTakeCapture>,
    piggyback: Option<&mut crate::compute::PiggybackReceipt<'_>>,
) -> Result<()> {
    let mut cursor = compute.map(|c| c.cursor.lock().unwrap());
    if let (Some(compute), Some(cursor)) = (compute, cursor.as_mut()) {
        compute.advance_take_with_receipt(encoder, cursor, &request, instances.map(|r| &r.status_buffers), piggyback)?;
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
            let geometry = self.native_simulated_visuals.get(&node.name).unwrap_or(geometry);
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
            "scene has no evaluated fields, triangles, points or simulated instances to publish"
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
        let instances = self.take_instances.as_ref();
        let has_rigid = instances.is_some_and(|c| !c.outputs.is_empty());
        let mut observers_guard = instances.map(|c| c.observers.lock().unwrap());
        if let Some(capture) = instances {
            if has_rigid {
                writer.compact_instances();
            }
            for name in capture.outputs.iter().map(|o| &o.name).chain(capture.rows.iter().map(|r| &r.name)) {
                ensure!(!fields.contains(name) && !streams.contains_key(name)
                    && !volumes.iter().any(|(index, _)| &self.nodes[*index].node.name == name),
                    "take output {name} has both evaluated mesh and computed instance columns");
            }
        }
        let sim = self.scene.simulation.as_ref();
        let mut ticks = std::collections::BTreeSet::new();
        let mut instance_ticks = std::collections::BTreeSet::new();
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
            if has_rigid && !every_tick {
                instance_ticks.extend([0, last_tick]);
                for &time in &times {
                    let tick = crate::compute::simulation_tick(sim, request(time))?;
                    instance_ticks.insert(tick);
                    if tick_time(tick)? < time { instance_ticks.insert(tick + 1); }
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
                let geometry = self.native_simulated_visuals.get(name).unwrap_or(geometry);
                if compute.is_some_and(|c| c.holds_between_ticks(&self.scene.geometry[geometry])) {
                    writer.set_clock(name, clock)?;
                }
            }
            for output in instances.iter().flat_map(|capture| &capture.rows) {
                if output.holds_between_ticks {
                    writer.set_clock(&output.name, clock)?;
                }
            }
            for output in instances.iter().flat_map(|capture| &capture.outputs) {
                writer.set_clock(&output.name, clock)?;
            }
        }
        let started = Instant::now();
        let mut last_progress = started;
        if let Some(&time) = ticks.first() {
            let _ = writeln!(std::io::stderr(), "take publish: tick 0/{last_tick}, t={}s, ETA estimating", time.as_f64());
        }
        let output_count = fields.len() + volumes.len() + streams.len()
            + instances.map_or(0, |r| r.outputs.len() + r.rows.len());
        let warnings = crate::warnings::Collector::default();
        let _scope = warnings.enter();
        let mut seen_warnings = 0;
        let frame_seconds = rate.as_f64().recip();
        let mut prefix_end = None;
        let mut pending_instances = instances.map(|_| PendingInstances::new());
        for &time in times.union(&ticks) {
            let tick = sim.map(|sim| crate::compute::simulation_tick(sim, request(time))).transpose()?;
            let canonical = ticks.contains(&time);
            let keep_rigid = canonical && has_rigid && (every_tick || tick.is_some_and(|tick| instance_ticks.contains(&tick)));
            let has_rows_this_time = instances.is_some_and(|capture| capture.has_rows_at(canonical));
            // Non-instanced geometry keeps its original solver and render sampling.
            let keep_geometry = canonical || times.contains(&time);
            let has_non_instanced = !volumes.is_empty() || !streams.is_empty() || !fields.is_empty();
            let mut intervals = Vec::new();
            let interval = writer.interval(time, |interval| {
                if let (Some(capture), Some(observers), Some(pending)) = (
                    instances,
                    observers_guard.as_deref_mut(),
                    pending_instances.as_mut(),
                ) {
                    if canonical && (has_rigid || has_rows_this_time) {
                        let tick = tick.context("instanced take has no simulation clock")?;
                        intervals = capture.capture(renderer, self.compute.as_ref(), time,
                            tick, keep_rigid, !has_non_instanced, interval, observers, pending)?;
                    } else if has_rows_this_time {
                        capture.flush_pending(renderer, interval, observers, pending)?;
                        capture.capture_frame_rows(renderer, self.compute.as_ref(), time, interval)?;
                    } else if has_non_instanced {
                        capture.flush_pending(renderer, interval, observers, pending)?;
                    }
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
                    if let Some(observers) = observers_guard.as_deref_mut() {
                        for observer in observers.iter_mut() {
                            observer.update_degraded_runs(&[], frame_seconds);
                        }
                    }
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
            if wrote_samples && (!has_rigid || keep_rigid) && writer.output_count() == output_count {
                prefix_end = Some(time.as_f64());
            }
            if canonical
                && let Some(observers) = observers_guard.as_deref_mut()
            {
                for observer in observers.iter_mut() {
                    observer.update_degraded_runs(&intervals, frame_seconds);
                }
            }
            let warnings = warnings.snapshot();
            let new_warnings = warnings.len();
            let notices = warnings.into_iter().skip(seen_warnings).filter_map(|warning| {
                (vork_scene::v2::SimCallback::is_diagnostic_code(warning.code)
                    || vork_scene::v2::SimReceipt::is_readback_error_code(warning.code))
                .then(|| vork_take::SimulationNotice {
                    code: warning.code.into(), details: warning.requested, message: warning.dropped,
                })
            }).collect();
            seen_warnings = new_warnings;
            writer.record_diagnostics(intervals, notices)?;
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
        if let (Some(capture), Some(observers), Some(pending)) = (
            instances,
            observers_guard.as_deref_mut(),
            pending_instances.as_mut(),
        ) && pending.has_work()
            && let Some(&last_time) = times.union(&ticks).last()
        {
            writer.interval(last_time, |interval| {
                capture.flush_pending(renderer, interval, observers, pending)
            })?;
        }
        if let Some(observers) = observers_guard.as_deref_mut() {
            for observer in observers.iter_mut() {
                observer.update_degraded_runs(&[], frame_seconds);
            }
        }
        let rigid_uncertified = writer.rigid_uncertified().clone();
        let has_events = writer.has_event_sources();
        writer.publish(path)?;
        let events = has_events.then(|| vork_take::Reader::open(path, &generation).map(vork_take::EventStreams)).transpose()?;
        if let Some(observers) = observers_guard.as_deref()
            && !observers.is_empty()
        {
            let mut segments: Vec<(&str, String)> = observers
                .iter()
                .map(|o| (o.solver_name(), o.summary_segment(&rigid_uncertified)))
                .collect();
            segments.sort_by(|a, b| a.0.cmp(b.0));
            let mut summary = "take publish summary:".to_owned();
            for (_, segment) in segments {
                summary.push_str(&segment);
                summary.push(';');
            }
            summary.pop();
            let _ = writeln!(std::io::stderr(), "{summary}");
        }
        Ok(TakePublishResult { generation, events, rigid_uncertified })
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
        let compute = self.compute.as_ref().context("geometry producer missing")?;
        let (geometry, buffers) = if let Some(visual) = self.native_simulated_visuals.get(&node.name) {
            (
                visual,
                self.simulated_visual_buffers
                    .as_ref()
                    .context("simulated visual geometry columns missing")?,
            )
        } else {
            (
                geometry,
                compute
                    .geometry_buffers(draw.object)
                    .context("geometry columns missing")?,
            )
        };
        let g = &self.scene.geometry[geometry];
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

struct InstanceOutput {
    name: String,
    solver: usize,
    columns: Vec<(vork_take::Array, Range<usize>)>,
}

struct EventStreamCapture {
    solver: String,
    solver_index: usize,
    count: Range<usize>,
    epoch_copies: TakeCopies,
    epoch_bytes: u64,
    payload: (usize, u64, u64),
    row_bytes: u64,
}

type TakeCopies = Vec<(wgpu::Buffer, u64, u64, u64)>;
struct InstanceRowOutput {
    name: String,
    count: Option<usize>,
    holds_between_ticks: bool,
    columns: Vec<(vork_take::Array, Range<usize>)>,
}

struct PendingEventSlice {
    stream_index: usize,
    tick: u32,
    start_time: f64,
    payload: Range<usize>,
    epochs: Option<Range<usize>>,
}

struct PendingInstances {
    encoder: Option<wgpu::CommandEncoder>,
    event_staging: Option<(wgpu::Buffer, u64)>,
    event_cursor: u64,
    event_slices: Vec<PendingEventSlice>,
    receipt_bytes: Vec<u8>,
}

impl PendingInstances {
    fn new() -> Self {
        Self {
            encoder: None,
            event_staging: None,
            event_cursor: 0,
            event_slices: Vec::new(),
            receipt_bytes: Vec::new(),
        }
    }

    fn has_work(&self) -> bool {
        self.encoder.is_some() || !self.event_slices.is_empty()
    }

    fn clear_pending(&mut self) {
        self.encoder = None;
        self.event_cursor = 0;
        self.event_slices.clear();
    }
}

pub(crate) struct InstanceTakeCapture {
    rows: Vec<InstanceRowOutput>,
    outputs: Vec<InstanceOutput>,
    status_buffers: BTreeSet<String>,
    observers: Mutex<Vec<Box<dyn TakeObserver>>>,
    events: Vec<EventStreamCapture>,
    dt: Option<f64>,
    receipt_copies: TakeCopies,
    receipt_staging: Option<wgpu::Buffer>,
    output_copies: TakeCopies,
    output_staging: Option<wgpu::Buffer>,
    diagnostic_copies: TakeCopies,
    diagnostic_staging: Option<wgpu::Buffer>,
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

fn stage_instance_columns(
    scene: &vork_scene::Scene,
    buffers: &crate::buffers::ProgramBuffers,
    inst: &vork_scene::v2::Instances,
    copies: &mut TakeCopies,
    size: &mut u64,
) -> Result<Vec<(vork_take::Array, Range<usize>)>> {
    let mut columns = Vec::new();
    for (semantic, name) in inst.take_columns() {
        let binding = buffers.bindings.get(name)
            .with_context(|| format!("missing instance take column {name}"))?;
        let range = stage_column(buffers, name, binding.count, copies, size)?;
        columns.push((vork_take::Array {
            scalar: scalar_type(scene.buffers[name].element_type),
            components: binding.width.try_into()?,
            count: binding.count.into(),
            semantic: semantic.into(),
        }, range));
    }
    Ok(columns)
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

impl InstanceTakeCapture {
    pub(crate) fn install(
        renderer: &Renderer,
        scene: &vork_scene::Scene,
        buffers: &crate::buffers::ProgramBuffers,
        nodes: &[crate::install::EvalNode],
        roots: &[crate::install::MeshRoot],
        draws: &[crate::install::Draw],
    ) -> Result<Option<Self>> {
        use vork_scene::NodeKind;
        let groups = vork_std::sim::published_pose_groups(scene);
        let drawn: std::collections::BTreeSet<_> = draws.iter()
            .map(|draw| roots[draw.object as usize].node).collect();
        let mut outputs = Vec::new();
        let mut receipt_copies = Vec::new();
        let mut receipt_size = 0u64;
        let mut output_copies = Vec::new();
        let mut output_size = 0u64;
        let mut diagnostic_copies = Vec::new();
        let mut diagnostic_size = 0u64;
        let mut rows = Vec::new();
        let mut solver_indices = BTreeMap::new();
        let mut observers: Vec<Box<dyn TakeObserver>> = Vec::new();
        let mut events = Vec::new();
        for index in drawn {
            let node = &nodes[index].node;
            let NodeKind::Mesh { instances: Some(inst), .. } = &node.kind else { continue; };
            if let Some((translation, group)) = inst.attributes.get("TRANSLATION")
                .and_then(|name| groups.get(name).map(|g| (name, g)))
            {
                ensure!(inst.count.is_none() && inst.ids.is_some()
                    && inst.attributes.get("ROTATION") == Some(&group.rotation)
                    && inst.attributes.get("POSITION") == Some(&group.centre)
                    && inst.attributes.get("turn") == Some(&group.turn),
                    "instanced take output {} needs its published pose and identity columns", node.name);
                let columns = stage_instance_columns(scene, buffers, inst, &mut output_copies, &mut output_size)?;
                let solver = match solver_indices.entry(&group.status) {
                    std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let index = observers.len();
                        let mut observer = (group.make_observer)(scene, translation)?;
                        observer.stage_receipt(&mut |name, row| {
                            let binding = &buffers.bindings[name];
                            let span = binding.spans.iter().find(|s| row >= s.first && row - s.first < s.count)
                                .context("missing simulation interval receipt")?;
                            let offset = receipt_size.try_into()?;
                            receipt_copies.push((buffers.storage[span.page as usize].clone(),
                                u64::from(span.offset + row - span.first) * 4, receipt_size, 4));
                            receipt_size += 4;
                            Ok(offset)
                        })?;
                        observer.stage_diagnostics(&mut |name, rows| {
                            stage_column(buffers, name, rows, &mut diagnostic_copies, &mut diagnostic_size)
                        })?;
                        if let Some(stream) = &group.events {
                            let count = stage_column(buffers, &stream.count, 1, &mut receipt_copies, &mut receipt_size)?;
                            let mut epoch_copies = Vec::new();
                            let mut epoch_bytes = 0u64;
                            let rows = group.element_count.with_context(|| {
                                format!("instanced take output {:?} has no admitted element count", node.name)
                            })?;
                            let _ = stage_column(buffers, &stream.epochs, rows, &mut epoch_copies, &mut epoch_bytes)?;
                            let words = &buffers.bindings[&stream.payload];
                            let [span] = words.spans.as_slice() else {
                                anyhow::bail!("invalid event seed column for {}", observer.solver_name())
                            };
                            events.push(EventStreamCapture {
                                solver: observer.solver_name().to_owned(),
                                solver_index: index,
                                count,
                                epoch_copies,
                                epoch_bytes,
                                payload: (span.page as usize, u64::from(span.offset) * 4, u64::from(span.count) * u64::from(words.width) * 4),
                                row_bytes: stream.row_bytes,
                            });
                        }
                        observers.push(observer);
                        *entry.insert(index)
                    }
                };
                outputs.push(InstanceOutput { name: node.name.clone(), solver, columns });
                continue;
            }
            if inst.take.is_some() {
                continue;
            }
            let compute_written = inst.count.as_ref().is_some_and(|name| scene.compute_writes_buffer(name, |_| true))
                || inst.take_columns().any(|(_, name)| scene.compute_writes_buffer(name, |_| true));
            if !compute_written {
                continue;
            }
            let is_frame_written = |name: &str| {
                scene.compute_writes_buffer(name, |program| program.schedule == Some(vork_scene::v2::ComputeSchedule::Frame))
            };
            let take_dests = scene.take_destinations();
            let holds_between_ticks = scene.simulation.is_some()
                && inst.take_columns().all(|(_, name)| !is_frame_written(name) && !take_dests.contains(name))
                && inst.count.as_ref().is_none_or(|name| !is_frame_written(name) && !take_dests.contains(name));
            let columns = stage_instance_columns(scene, buffers, inst, &mut output_copies, &mut output_size)?;
            let count = inst.count.as_ref()
                .map(|count| Ok::<_, anyhow::Error>(stage_column(buffers, count, 1, &mut output_copies, &mut output_size)?.start))
                .transpose()?;
            rows.push(InstanceRowOutput { name: node.name.clone(), count, holds_between_ticks, columns });
        }
        if outputs.is_empty() && rows.is_empty() {
            return Ok(None);
        }
        let max_buf = renderer.device.limits().max_buffer_size;
        let make_staging = |label, size: u64| -> Result<Option<wgpu::Buffer>> {
            if size == 0 { return Ok(None); }
            ensure!(size <= max_buf, "instance take staging exceeds GPU buffer limit");
            Ok(Some(renderer.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })))
        };
        let receipt_staging = make_staging("instance take interval receipts", receipt_size)?;
        let output_staging = make_staging("instance take output columns", output_size)?;
        let diagnostic_staging = make_staging("instance take degraded diagnostics", diagnostic_size)?;
        let dt = (!outputs.is_empty())
            .then(|| Ok::<_, anyhow::Error>(scene.simulation.as_ref().context("missing simulation clock")?.dt.as_f64()))
            .transpose()?;
        Ok(Some(Self {
            rows,
            outputs,
            status_buffers: solver_indices.into_keys().cloned().collect(),
            observers: Mutex::new(observers),
            events,
            dt,
            receipt_copies,
            receipt_staging,
            output_copies,
            output_staging,
            diagnostic_copies,
            diagnostic_staging,
        }))
    }

    fn has_rows_at(&self, canonical: bool) -> bool {
        self.rows.iter().any(|row| canonical || !row.holds_between_ticks)
    }

    fn capture_frame_rows(
        &self,
        renderer: &Renderer,
        compute: Option<&crate::compute::Compute>,
        time: vork_time::Time,
        interval: &mut vork_take::Interval<'_>,
    ) -> Result<()> {
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        advance(
            compute,
            &mut encoder,
            vork_time::Request::Exact(vork_time::exact::Germ::point(time.exact())),
            Some(self),
        )?;
        let staging = self.output_staging.as_ref().context("missing instance take output staging")?;
        for (page, offset, start, size) in &self.output_copies {
            encoder.copy_buffer_to_buffer(page, *offset, staging, *start, *size);
        }
        let (tx, rx) = mpsc::channel();
        encoder.map_buffer_on_submit(staging, wgpu::MapMode::Read, .., move |v| { let _ = tx.send(v); });
        let submission = renderer.queue.submit([encoder.finish()]);
        renderer.wait(Some(submission))?;
        rx.recv()??;
        let result = {
            let mapped = staging.get_mapped_range(..);
            self.write_row_samples(&mapped, false, interval)
        };
        staging.unmap();
        result
    }

    fn write_row_samples(
        &self,
        mapped: &[u8],
        canonical: bool,
        interval: &mut vork_take::Interval<'_>,
    ) -> Result<()> {
        for output in &self.rows {
            if !canonical && output.holds_between_ticks {
                continue;
            }
            let live = output.count.map(|offset| word(mapped, offset));
            let mut arrays = Vec::with_capacity(output.columns.len());
            for (column, range) in &output.columns {
                if let Some(live) = live {
                    ensure!(u64::from(live) <= column.count, "take {} live count exceeds {}", output.name, column.semantic);
                    let mut column = column.clone();
                    column.count = live.into();
                    let bytes = live as usize * usize::from(column.components) * 4;
                    arrays.push((column, &mapped[range.start..range.start + bytes]));
                } else {
                    arrays.push((column.clone(), &mapped[range.clone()]));
                }
            }
            check_sample(interval, &output.name, vork_take::Topology::InstanceRows, &arrays, true)
                .with_context(|| format!("output {:?}", output.name))?;
        }
        Ok(())
    }

    fn stage_events_for_tick(
        &self,
        renderer: &Renderer,
        compute: Option<&crate::compute::Compute>,
        tick: u32,
        start_time: f64,
        statuses: &[TakeTickStatus],
        encoder: &mut wgpu::CommandEncoder,
        pending: &mut PendingInstances,
    ) -> Result<bool> {
        let mut needed = 0u64;
        for stream in &self.events {
            let count = word(&pending.receipt_bytes, stream.count.start);
            if count == 0 { continue; }
            let payload_bytes = u64::from(count).checked_mul(stream.row_bytes).context("simulation event extent overflow")?;
            let epoch_bytes = if statuses[stream.solver_index].needs_event_epochs { stream.epoch_bytes } else { 0 };
            needed = needed.checked_add(payload_bytes).and_then(|n| n.checked_add(epoch_bytes))
                .context("batched event staging overflow")?;
        }
        if needed == 0 {
            return Ok(true);
        }
        let capacity = pending.event_staging.as_ref().map_or(0, |(_, cap)| *cap);
        if pending.event_cursor + needed > capacity {
            if !pending.event_slices.is_empty() {
                // Caller must flush queued event slices before reusing the ring buffer.
                return Ok(false);
            }
            let alloc = needed.max(4 * 1024 * 1024);
            ensure!(alloc <= renderer.device.limits().max_buffer_size, "simulation event staging exceeds GPU buffer limit");
            let buf = renderer.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("batched simulation events"),
                size: alloc,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            pending.event_staging = Some((buf, alloc));
            pending.event_cursor = 0;
        }
        let (staging, _) = pending.event_staging.as_ref().unwrap();
        let compute = compute.context("missing event producer")?;
        for (stream_index, stream) in self.events.iter().enumerate() {
            let count = word(&pending.receipt_bytes, stream.count.start);
            if count == 0 { continue; }
            let (buffer, offset, available) = compute.take_column(stream.payload);
            let payload_bytes = u64::from(count).checked_mul(stream.row_bytes).context("simulation event extent overflow")?;
            ensure!(payload_bytes <= available, "simulation event extent exceeds committed arena");
            let payload_start = pending.event_cursor;
            encoder.copy_buffer_to_buffer(&buffer, offset, staging, payload_start, payload_bytes);
            pending.event_cursor += payload_bytes;
            let epochs = if statuses[stream.solver_index].needs_event_epochs && stream.epoch_bytes > 0 {
                let epoch_start = pending.event_cursor;
                for (page, src_off, rel_dst, len) in &stream.epoch_copies {
                    encoder.copy_buffer_to_buffer(page, *src_off, staging, epoch_start + *rel_dst, *len);
                }
                pending.event_cursor += stream.epoch_bytes;
                Some(usize::try_from(epoch_start)?..usize::try_from(pending.event_cursor)?)
            } else {
                None
            };
            pending.event_slices.push(PendingEventSlice {
                stream_index,
                tick,
                start_time,
                payload: usize::try_from(payload_start)?..usize::try_from(payload_start + payload_bytes)?,
                epochs,
            });
        }
        Ok(true)
    }

    fn decode_pending_events(
        &self,
        mapped_events: &[u8],
        pending: &mut PendingInstances,
        interval: &mut vork_take::Interval<'_>,
        observers: &mut [Box<dyn TakeObserver>],
    ) -> Result<()> {
        for slice in pending.event_slices.drain(..) {
            let stream = &self.events[slice.stream_index];
            let epochs = slice.epochs.as_ref().map_or(&[][..], |r| &mapped_events[r.clone()]);
            let rows = observers[stream.solver_index].decode_events(
                &mapped_events[slice.payload],
                epochs,
                slice.tick,
                slice.start_time,
            )?;
            interval.events(&stream.solver, &rows)?;
        }
        pending.event_cursor = 0;
        Ok(())
    }

    fn flush_pending(
        &self,
        renderer: &Renderer,
        interval: &mut vork_take::Interval<'_>,
        observers: &mut [Box<dyn TakeObserver>],
        pending: &mut PendingInstances,
    ) -> Result<()> {
        let Some(encoder) = pending.encoder.take() else { return Ok(()); };
        let has_events = !pending.event_slices.is_empty();
        let event_ready = if has_events {
            let (staging, _) = pending.event_staging.as_ref().unwrap();
            let (tx, rx) = mpsc::channel();
            encoder.map_buffer_on_submit(staging, wgpu::MapMode::Read, .., move |v| { let _ = tx.send(v); });
            Some(rx)
        } else {
            None
        };
        let submission = renderer.queue.submit([encoder.finish()]);
        if let Some(rx) = event_ready {
            renderer.wait(Some(submission))?;
            rx.recv()??;
            let result = {
                let (staging, _) = pending.event_staging.as_ref().unwrap();
                let mapped = staging.get_mapped_range(..);
                self.decode_pending_events(&mapped, pending, interval, observers)
            };
            pending.event_staging.as_ref().unwrap().0.unmap();
            result?;
        }
        Ok(())
    }

    fn capture(
        &self,
        renderer: &Renderer,
        compute: Option<&crate::compute::Compute>,
        time: vork_time::Time,
        tick: u32,
        store: bool,
        can_defer: bool,
        interval: &mut vork_take::Interval<'_>,
        observers: &mut [Box<dyn TakeObserver>],
        pending: &mut PendingInstances,
    ) -> Result<Vec<vork_take::RigidInterval>> {
        let mut encoder = pending.encoder.take()
            .unwrap_or_else(|| renderer.device.create_command_encoder(&Default::default()));
        let mut piggyback = self.receipt_staging.as_ref().map(|staging| crate::compute::PiggybackReceipt {
            copies: &self.receipt_copies,
            staging,
            bytes: std::mem::take(&mut pending.receipt_bytes),
            captured: false,
        });
        advance_with_receipt(
            compute,
            &mut encoder,
            vork_time::Request::Exact(vork_time::exact::Germ::point(time.exact())),
            Some(self),
            piggyback.as_mut(),
        )?;
        let piggyback_captured = match piggyback {
            Some(p) => {
                pending.receipt_bytes = p.bytes;
                p.captured
            }
            None => false,
        };
        let mut statuses = Vec::with_capacity(observers.len());
        let mut any_exhausted = false;
        if piggyback_captured {
            for observer in observers.iter() {
                match observer.check_fast_tick(&pending.receipt_bytes) {
                    Ok(status) => {
                        if status.needs_diagnostics { any_exhausted = true; }
                        statuses.push(status);
                    }
                    Err(error) => {
                        pending.clear_pending();
                        return Err(error);
                    }
                }
            }
        }
        // Fast path: non-stored tick with clean piggybacked receipt — keep the GPU running
        // without copying output/diagnostic buffers or calling renderer.wait().
        if can_defer && !store && piggyback_captured && !any_exhausted && self.rows.is_empty() {
            for (observer, &status) in observers.iter_mut().zip(&statuses) {
                observer.record_fast_tick(&pending.receipt_bytes, tick, status);
            }
            let tick_start = time.as_f64() - self.dt.unwrap_or(0.);
            if !self.stage_events_for_tick(
                renderer,
                compute,
                tick,
                tick_start,
                &statuses,
                &mut encoder,
                pending,
            )? {
                // Event staging ring is full: flush queued ticks first, then stage this tick's events.
                pending.encoder = Some(encoder);
                self.flush_pending(renderer, interval, observers, pending)?;
                let mut next_encoder = renderer.device.create_command_encoder(&Default::default());
                let staged = self.stage_events_for_tick(
                    renderer,
                    compute,
                    tick,
                    tick_start,
                    &statuses,
                    &mut next_encoder,
                    pending,
                )?;
                ensure!(staged, "failed to stage simulation events after ring flush");
                pending.encoder = Some(next_encoder);
            } else {
                pending.encoder = Some(encoder);
            }
            return Ok(Vec::new());
        }

        // Sync path: stored tick, tick 0, degraded tick, or non-piggybacked scene.
        let need_receipt_copy = self.receipt_staging.is_some() && (!piggyback_captured || any_exhausted);
        let need_output_copy = (store || !self.rows.is_empty()) && self.output_staging.is_some();
        let need_diag_copy = self.diagnostic_staging.is_some() && (any_exhausted || (!piggyback_captured && tick > 0));
        // If we already know event counts from piggyback, stage this tick's events on the same submit!
        let mut events_staged_on_sync = false;
        let tick_start = time.as_f64() - self.dt.unwrap_or(0.);
        if piggyback_captured && !any_exhausted {
            if !self.stage_events_for_tick(
                renderer,
                compute,
                tick,
                tick_start,
                &statuses,
                &mut encoder,
                pending,
            )? {
                pending.encoder = Some(encoder);
                self.flush_pending(renderer, interval, observers, pending)?;
                encoder = renderer.device.create_command_encoder(&Default::default());
                let staged = self.stage_events_for_tick(
                    renderer,
                    compute,
                    tick,
                    tick_start,
                    &statuses,
                    &mut encoder,
                    pending,
                )?;
                ensure!(staged, "failed to stage simulation events after ring flush");
            }
            events_staged_on_sync = true;
        }
        if need_receipt_copy {
            let staging = self.receipt_staging.as_ref().unwrap();
            for (page, offset, start, size) in &self.receipt_copies {
                encoder.copy_buffer_to_buffer(page, *offset, staging, *start, *size);
            }
        }
        if need_output_copy {
            let staging = self.output_staging.as_ref().unwrap();
            for (page, offset, start, size) in &self.output_copies {
                encoder.copy_buffer_to_buffer(page, *offset, staging, *start, *size);
            }
        }
        if need_diag_copy {
            let staging = self.diagnostic_staging.as_ref().unwrap();
            for (page, offset, start, size) in &self.diagnostic_copies {
                encoder.copy_buffer_to_buffer(page, *offset, staging, *start, *size);
            }
        }
        let map_buf = |encoder: &mut wgpu::CommandEncoder, buf: &wgpu::Buffer| {
            let (tx, rx) = mpsc::channel();
            encoder.map_buffer_on_submit(buf, wgpu::MapMode::Read, .., move |v| { let _ = tx.send(v); });
            rx
        };
        let receipt_rx = need_receipt_copy.then(|| map_buf(&mut encoder, self.receipt_staging.as_ref().unwrap()));
        let output_rx = need_output_copy.then(|| map_buf(&mut encoder, self.output_staging.as_ref().unwrap()));
        let diag_rx = need_diag_copy.then(|| map_buf(&mut encoder, self.diagnostic_staging.as_ref().unwrap()));
        let event_rx = (!pending.event_slices.is_empty())
            .then(|| map_buf(&mut encoder, &pending.event_staging.as_ref().unwrap().0));
        let mapped_events = event_rx.is_some();
        let submission = renderer.queue.submit([encoder.finish()]);
        renderer.wait(Some(submission))?;
        if let Some(rx) = receipt_rx { rx.recv()??; }
        if let Some(rx) = output_rx { rx.recv()??; }
        if let Some(rx) = diag_rx { rx.recv()??; }
        if let Some(rx) = event_rx { rx.recv()??; }

        let result = (|| -> Result<Vec<vork_take::RigidInterval>> {
            let receipt_guard = need_receipt_copy.then(|| self.receipt_staging.as_ref().unwrap().get_mapped_range(..));
            let output_guard = need_output_copy.then(|| self.output_staging.as_ref().unwrap().get_mapped_range(..));
            let output_bytes: Option<&[u8]> = output_guard.as_deref();
            let diag_guard = need_diag_copy.then(|| self.diagnostic_staging.as_ref().unwrap().get_mapped_range(..));
            let diag_bytes: Option<&[u8]> = diag_guard.as_deref();

            let (intervals, sync_statuses) = {
                let receipt_bytes: &[u8] = match &receipt_guard {
                    Some(guard) => guard,
                    None => &pending.receipt_bytes,
                };
                self.write_samples(receipt_bytes, output_bytes, diag_bytes, tick, store, interval, observers)?
            };
            if !pending.event_slices.is_empty() {
                let event_guard = pending.event_staging.as_ref().unwrap().0.get_mapped_range(..);
                self.decode_pending_events(&event_guard, pending, interval, observers)?;
            }
            if !events_staged_on_sync {
                let receipt_bytes: &[u8] = match &receipt_guard {
                    Some(guard) => guard,
                    None => &pending.receipt_bytes,
                };
                for stream in &self.events {
                    stream.capture_into(
                        renderer,
                        compute,
                        receipt_bytes,
                        sync_statuses[stream.solver_index].needs_event_epochs,
                        tick,
                        tick_start,
                        interval,
                        &mut *observers[stream.solver_index],
                    )?;
                }
            } else {
                // Ensure quiet solvers still register their event stream key.
                for stream in &self.events {
                    interval.events::<serde_json::Value>(&stream.solver, &[])?;
                }
            }
            Ok(intervals)
        })();
        if need_receipt_copy { self.receipt_staging.as_ref().unwrap().unmap(); }
        if need_output_copy { self.output_staging.as_ref().unwrap().unmap(); }
        if need_diag_copy { self.diagnostic_staging.as_ref().unwrap().unmap(); }
        if mapped_events { pending.event_staging.as_ref().unwrap().0.unmap(); }
        if result.is_err() {
            pending.clear_pending();
        }
        result
    }

    fn write_samples(
        &self,
        receipt_bytes: &[u8],
        output_bytes: Option<&[u8]>,
        diag_bytes: Option<&[u8]>,
        tick: u32,
        store: bool,
        interval: &mut vork_take::Interval<'_>,
        observers: &mut [Box<dyn TakeObserver>],
    ) -> Result<(Vec<vork_take::RigidInterval>, Vec<TakeTickStatus>)> {
        let mut certified = Vec::with_capacity(observers.len());
        let mut statuses = Vec::with_capacity(observers.len());
        let mut intervals = Vec::new();
        for (index, observer) in observers.iter_mut().enumerate() {
            let outputs = || self.outputs.iter().filter(|output| output.solver == index);
            let resolve_output = |body: u32| -> Option<String> {
                let mapped = output_bytes?;
                let id = body.to_le_bytes();
                outputs()
                    .find(|candidate| {
                        candidate.columns.iter().any(|(column, range)| {
                            column.semantic == "id"
                                && mapped[range.clone()].chunks_exact(4).any(|word| word == id)
                        })
                    })
                    .map(|owner| owner.name.clone())
            };
            let status = observer.check_sync_tick(receipt_bytes, &resolve_output)?;
            statuses.push(status);
            let can_interpolate = tick == 0 || status.certified;
            certified.push(can_interpolate);
            let captured = (tick != 0 && status.needs_diagnostics).then(|| {
                let diag = diag_bytes.expect("degraded tick must stage diagnostic columns");
                observer.decode_interval(
                    diag,
                    tick,
                    status.sweeps,
                    outputs().map(|output| output.name.clone()).collect(),
                )
            }).flatten();
            let output_slices: Vec<(&str, Option<&[u8]>, Option<&[u8]>)> = if let Some(mapped) = output_bytes {
                outputs()
                    .map(|output| {
                        let col = |semantic| {
                            output.columns.iter()
                                .find(|(column, _)| column.semantic == semantic)
                                .map(|(_, range)| &mapped[range.clone()])
                        };
                        (output.name.as_str(), col("id"), col("velocity"))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            observer.record_sync_tick(receipt_bytes, tick, status, &output_slices);
            if let Some(captured) = captured {
                intervals.push(captured);
            }
        }
        if let Some(mapped) = output_bytes {
            self.write_row_samples(mapped, true, interval)?;
            if store {
                for output in &self.outputs {
                    let certified = certified[output.solver];
                    let topology = vork_take::Topology::Instances { certified };
                    let arrays: Vec<_> = output.columns.iter().map(|(array, range)| {
                        (array.clone(), &mapped[range.clone()])
                    }).collect();
                    check_sample(interval, &output.name, topology, &arrays, true)
                        .with_context(|| format!("output {:?}", output.name))?;
                }
            }
        }
        Ok((intervals, statuses))
    }
}

impl EventStreamCapture {
    fn read(&self, renderer: &Renderer, compute: &crate::compute::Compute, count: u32, read_epochs: bool) -> Result<(Vec<u8>, Vec<u8>)> {
        let (buffer, offset, available) = compute.take_column(self.payload);
        let payload_size = u64::from(count).checked_mul(self.row_bytes).context("simulation event extent overflow")?;
        ensure!(payload_size <= available, "simulation event extent exceeds committed arena");
        let epoch_size = if read_epochs { self.epoch_bytes } else { 0 };
        let total = payload_size.checked_add(epoch_size).context("simulation event staging overflow")?;
        let staging = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("committed simulation events"), size: total,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&buffer, offset, &staging, 0, payload_size);
        if read_epochs && epoch_size > 0 {
            for (page, src_off, rel_dst, len) in &self.epoch_copies {
                encoder.copy_buffer_to_buffer(page, *src_off, &staging, payload_size + *rel_dst, *len);
            }
        }
        let (send, ready) = mpsc::channel();
        encoder.map_buffer_on_submit(&staging, wgpu::MapMode::Read, .., move |v| { let _ = send.send(v); });
        let submission = renderer.queue.submit([encoder.finish()]);
        renderer.wait(Some(submission))?;
        ready.recv()??;
        let mapped = staging.get_mapped_range(..);
        let split = usize::try_from(payload_size)?;
        let payload = mapped[..split].to_vec();
        let epochs = mapped[split..].to_vec();
        drop(mapped);
        staging.unmap();
        Ok((payload, epochs))
    }

    fn capture_into(
        &self,
        renderer: &Renderer,
        compute: Option<&crate::compute::Compute>,
        receipt_bytes: &[u8],
        read_epochs: bool,
        tick: u32,
        start: f64,
        interval: &mut vork_take::Interval<'_>,
        observer: &mut dyn TakeObserver,
    ) -> Result<()> {
        let count = word(receipt_bytes, self.count.start);
        let rows: Vec<serde_json::Value> = if count == 0 {
            Vec::new()
        } else {
            let compute = compute.context("missing event producer")?;
            let (bytes, epochs) = self.read(renderer, compute, count, read_epochs)?;
            observer.decode_events(&bytes, &epochs, tick, start)?
        };
        interval.events(&self.solver, &rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_heap;
    use vork_take::{Array, Reader, Scalar, Topology, Writer};
    use vork_time::{Time, exact::Germ};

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
