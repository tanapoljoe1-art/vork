//! A take is an evaluated producer. The same typed storage feeds implicit
//! acceleration, point gathering and historical shutter poses.
use crate::{
    animation,
    buffers::ProgramBuffers,
    compute::{Cursor, instance_shutter::ArchivePose},
    install::{Draw, EvalNode, MeshRoot},
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::{Arc, Mutex},
};
use vork_scene::{BufferType, NodeKind, Scene, Topology};
use vork_take::{Array, Playback, Snapshot};
use vork_time::{Request, Time, exact::Germ};

/// Point gathering and its history already consume a named count. Give a
/// count-less playback destination the same installed storage as counted points.
pub(crate) fn prepare_counts(scene: &mut Scene) {
    if !scene.geometry.values().any(|g| g.take.is_some() && g.count.is_none() && matches!(g.topology, Topology::Points)) { return; }
    let fields = scene.fields_mut();
    for (name, geometry) in &mut fields.geometry {
        if geometry.take.is_none() || !matches!(geometry.topology, Topology::Points)
            || geometry.count.is_some() {
            continue;
        }
        let mut count = format!("{name} take count");
        while fields.buffers.contains_key(&count) { count.push('_'); }
        fields.buffers.insert(count.clone(), vork_scene::Buffer {
            element_type: BufferType::U32, data: Some(vec![0.into()]),
            file: None, grid: None, dims: None, offset: 0, count: None,
        });
        geometry.count = Some(count);
    }
}

/// Raster playback uses the shared sphere topology and the take's live point rows.
pub(crate) fn point_shape(
    source: &vork_scene::v2::Geometry,
    buffers: &crate::buffers::SceneBuffers,
    sides: usize,
) -> Result<crate::geometry::Geometry> {
    use crate::Vec3;
    let centers = buffers.data[&source.attributes["POSITION"]].floats::<3>()?;
    let widths = buffers.data[source.widths.as_ref().context("points require widths")?]
        .floats::<1>()?.into_iter().map(|[width]| width).collect::<Vec<_>>();
    ensure!(!centers.is_empty() && centers.len() == widths.len(), "point widths must match POSITION");
    ensure!(centers.iter().flatten().all(|value| value.is_finite())
        && widths.iter().all(|width| width.is_finite() && *width >= 0.),
        "point positions must be finite and widths finite and nonnegative");
    let mut shape = crate::points::shape(sides)?;
    shape.bounds = centers.iter().zip(&widths).fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), (&center, &width)| {
            let center = Vec3::from_array(center);
            (lo.min(center - width * 0.5), hi.max(center + width * 0.5))
        });
    shape.point_centers = centers;
    shape.point_widths = widths;
    shape.shared_point_shape = true;
    Ok(shape)
}

struct Target {
    name: String,
    element: BufferType,
    capacity: u32,
    pages: Vec<(wgpu::Buffer, crate::buffers::AttributeSpan)>,
}
impl Target {
    fn upload(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        bytes: &[u8],
        count: u64,
    ) -> Result<()> {
        let stride = self.element.width() as u64 * 4;
        ensure!(
            count <= self.capacity.into() && count * stride == bytes.len() as u64,
            "take count or stride differs from buffer {}",
            self.name
        );
        if count == 0 {
            return Ok(());
        }
        let staging = crate::init(device, "take upload", bytes, wgpu::BufferUsages::COPY_SRC);
        for (page, span) in &self.pages {
            let n = count
                .saturating_sub(span.first.into())
                .min(span.count.into());
            if n > 0 {
                encoder.copy_buffer_to_buffer(
                    &staging,
                    u64::from(span.first) * stride,
                    page,
                    u64::from(span.offset) * 4,
                    n * stride,
                );
            }
        }
        Ok(())
    }
}

/// The command buffer owns a pending write until submission or discard. A
/// subsequent encoder may only reuse a pose known to be on the queue.
#[derive(Default)]
struct Residency {
    submitted: Option<Time>,
    pending: usize,
}

struct PendingUpload(Arc<Mutex<Residency>>);

impl PendingUpload {
    fn record(residency: &Arc<Mutex<Residency>>, encoder: &wgpu::CommandEncoder, time: Time) {
        residency.lock().unwrap().pending += 1;
        let pending = Self(residency.clone());
        encoder.on_submitted(move |_| pending.submit(time));
    }

    fn submit(self, time: Time) {
        self.0.lock().unwrap().submitted = Some(time);
    }
}

impl Drop for PendingUpload {
    fn drop(&mut self) {
        self.0.lock().unwrap().pending -= 1;
    }
}

#[derive(Debug)]
pub(crate) struct InvalidTake(String);

impl std::fmt::Display for InvalidTake {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for InvalidTake {}

struct Output {
    volume: bool,
    node_name: String,
    node: usize,
    name: String,
    reader: Arc<Mutex<Playback>>,
    instances: bool,
    pose_archive: bool,
    columns: BTreeMap<String, Target>,
    count: Option<Target>,
    dims: Option<[u32; 3]>,
    indices: Option<Arc<Vec<u32>>>,
    residency: Arc<Mutex<Residency>>,
}

impl Output {
    fn target(&self, semantic: &str) -> Result<&Target> {
        // The implicit surface takes its sole scalar grid by role.
        if self.dims.is_some() {
            self.columns.values().next()
        } else {
            self.columns.get(semantic)
        }.context("unknown take attribute")
    }

    /// Say when the take cannot show what its producer showed at this time.
    fn warn_unfaithful_hold(&self, reader: &Playback, at: &Germ) -> Result<()> {
        let problem = match reader.hold(&self.name, at)? {
            vork_take::Hold::Faithful => return Ok(()),
            vork_take::Hold::PastEnd { last } => format!(
                "after the take ends at {}s, so it holds the last sample. Publish the take with a render.duration \
                 that covers this render", last.as_f64()),
            vork_take::Hold::MissingTicks { held } => format!(
                "where the take holds the sample at {}s because it lacks the consecutive simulation ticks needed \
                 for interpolation. Frame-sampled takes can skip ticks. Republish the producer with \
                 `vork take publish --ticks` to record every tick", held.as_f64()),
            vork_take::Hold::Unrecorded { held } => format!(
                "which the take did not record, so it holds the sample at {}s. This output is exact only at its \
                 recorded times, because something other than the simulation changes it between ticks or the take \
                 predates per-tick recording. Where motion blur needs it between those times, render its producer \
                 live instead of playing the take",
                held.as_f64()),
        };
        crate::warnings::first_approximation("take_sample_held",
            serde_json::json!({"node": self.node_name, "output": self.name}),
            format!("Node {:?} plays take output {:?} at t={}s, {problem}.", self.node_name, self.name, at.numeric()?));
        Ok(())
    }

    fn is_indices(&self, array: &Array) -> bool {
        !self.instances && array.semantic == "indices"
    }

    fn admit_columns<'a>(
        &self,
        topology: &vork_take::Topology,
        columns: impl ExactSizeIterator<Item = &'a Array> + Clone,
    ) -> Result<u64> {
        use vork_take::Topology;
        match (topology, self.dims, &self.indices, self.instances, self.pose_archive) {
            (Topology::Grid { dimensions, .. }, Some(dims), None, false, false) => {
                ensure!(*dimensions == dims, "take grid dimensions differ for {}", self.name);
            }
            (Topology::Points, None, None, false, false)
            | (Topology::Triangles, None, Some(_), false, false) => {}
            (Topology::Instances { .. }, None, None, true, true) if self.count.is_none() => {}
            (Topology::InstanceRows, None, None, true, false) => {}
            _ => anyhow::bail!("take topology differs for {}", self.name),
        }
        ensure!(
            columns.len() == self.columns.len() + usize::from(self.indices.is_some()),
            "take column count differs for {}", self.name
        );
        let live = columns.clone().find(|array| !self.is_indices(array))
            .context("empty take sample")?.count;
        let mut seen = BTreeSet::new();
        for array in columns {
            if self.is_indices(array) {
                let indices = self.indices.as_ref().context("unexpected take triangle indices")?;
                ensure!(
                    seen.insert(array.semantic.as_str()) && array.scalar == vork_take::Scalar::U32
                        && array.components == 1 && array.count == indices.len() as u64,
                    "take index topology differs from installed mesh {}", self.name
                );
                continue;
            }
            ensure!(
                array.count == live && seen.insert(array.semantic.as_str()),
                "inconsistent take columns"
            );
            let target = self.target(&array.semantic)?;
            ensure!(
                array.scalar == crate::take_capture::scalar_type(target.element)
                    && usize::from(array.components) == target.element.width(),
                "take type differs for {}", target.name
            );
            if self.dims.is_some() || self.indices.is_some() || (self.instances && self.count.is_none()) {
                ensure!(live == u64::from(target.capacity), "incomplete take geometry");
            } else {
                ensure!(live <= u64::from(target.capacity),
                    "take count or stride differs from buffer {}", target.name);
            }
        }
        Ok(live)
    }

    fn invalid_take(&self, attribute: &str, time: Time, problem: &str, detail: impl std::fmt::Display) -> anyhow::Error {
        crate::failure::scene(InvalidTake(format!(
            "node {:?}, attribute {attribute:?}: the simulation produced {problem} at t={}s ({detail}). Republish after fixing simulation output {:?}",
            self.node_name, time.as_f64(), self.name
        )).into())
    }

    fn check_column(&self, array: &vork_take::Array, bytes: &[u8], time: Time) -> Result<()> {
        if let Some((element, component, value)) = array.invalid_component(bytes) {
            let problem = if value.is_finite() { "a negative width" } else { "non-finite values" };
            return Err(self.invalid_take(&array.semantic, time, problem,
                format_args!("element {element}, component {component}")));
        }
        Ok(())
    }
}

pub(crate) struct Takes {
    animation: Arc<animation::Plan>,
    outputs: Vec<Output>,
    names: BTreeSet<String>,
    pub canonical_inputs: bool,
    load_ns: std::sync::atomic::AtomicU64,
}
/// Columns that can supply canonical simulation input during replay.
pub(crate) fn simulation_bindings(scene: &Scene) -> impl Iterator<Item = &String> {
    scene.compute_materials()
        .filter(|(_, _, program)| program.schedule == Some(vork_scene::v2::ComputeSchedule::Simulation))
        .flat_map(|(_, material, _)| material.buffer_inputs().map(|(_, name)| name))
}

impl Takes {
    pub fn install(
        scene: &Scene,
        base: &Path,
        opened: &crate::footage::Opened,
        buffer_data: &crate::buffers::SceneBuffers,
        nodes: &[EvalNode],
        roots: &[MeshRoot],
        draws: &[Draw],
        buffers: &ProgramBuffers,
        animation: Arc<animation::Plan>,
    ) -> Result<Option<Self>> {
        let mut outputs = Vec::new();
        let mut names = BTreeSet::new();
        let mut load_ns = 0;
        let mut readers = BTreeMap::new();
        for node in draws.iter().map(|draw| roots[draw.object as usize].node).collect::<BTreeSet<_>>() {
            let mesh = &nodes[node].node;
            let NodeKind::Mesh { geometry, instances, .. } = &mesh.kind else { continue; };
            let Some(g) = scene.geometry.get(geometry) else { continue; };
            let mut add = |spec: (&str, &Option<String>, &Option<String>),
                           columns: Vec<(&str, &String)>, count: Option<&String>,
                           dims, indices, instances| -> Result<()> {
                let (file, generation, name) = spec;
                let path = base.join(file);
                let generation = generation.as_deref().context("take generation")?;
                let name = name.as_deref().context("take output")?;
                let start = std::time::Instant::now();
                let reader = match readers.entry((path.clone(), generation.to_owned())) {
                    std::collections::btree_map::Entry::Occupied(entry) => Arc::clone(entry.get()),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let reader = if opened.has_take(&path)? {
                            let archive = opened.take(&path)?;
                            ensure!(archive.generation() == generation, "take generation mismatch");
                            Playback::Native(archive)
                        } else {
                            ensure!(scene.export_snapshot.is_none(), "take {} was not admitted for export", path.display());
                            Playback::open(&path, generation)?
                        };
                        Arc::clone(entry.insert(Arc::new(Mutex::new(reader))))
                    }
                };
                let mut pose_archive = false;
                {
                    let reader = reader.lock().unwrap();
                    let zero = Germ::point(Time::ZERO.exact());
                    reader.held_time(name, &zero)?;
                    if instances {
                        let Playback::Native(archive) = &*reader else {
                            anyhow::bail!("instanced take playback requires a native .vtake archive");
                        };
                        match archive.topology(name, &zero)? {
                            vork_take::Topology::InstanceRows => {}
                            vork_take::Topology::Instances { .. } => {
                                ensure!(count.is_none(),
                                    "take output {name:?} contains fixed instanced poses; remove instances.count");
                                ensure!(archive.has_column(name, &zero, "turn")?,
                                    "take output {name:?}: this take was published before instanced takes recorded per-tick turn; publish it again");
                                let has_key = |key: &str| columns.iter().any(|(semantic, _)| *semantic == key);
                                ensure!(
                                    ["id", "TRANSLATION", "ROTATION", "POSITION", "turn"].into_iter().all(has_key),
                                    "take output {name:?} contains instanced poses and requires ids, TRANSLATION, ROTATION, POSITION and turn"
                                );
                                for key in ["POSITION", "turn"] {
                                    let buf = columns.iter().find(|(s, _)| *s == key).unwrap().1;
                                    ensure!(scene.buffers[buf].element_type == BufferType::Vec3,
                                        "take output {name:?}: instanced pose attribute {key} requires a vec3 buffer");
                                }
                                pose_archive = true;
                            }
                            _ => anyhow::bail!("take output {name:?} does not contain instances"),
                        }
                    }
                }
                load_ns += start.elapsed().as_nanos() as u64;
                let mut target = |name: &String| -> Result<Target> {
                    ensure!(names.insert(name.clone()), "take playback destinations must be distinct: {name}");
                    let binding = buffers.bindings.get(name)
                        .with_context(|| format!("missing GPU destination {name}"))?;
                    let pages = binding.spans.iter()
                        .map(|s| (buffers.storage[s.page as usize].clone(), s.clone())).collect();
                    Ok(Target {
                        name: name.clone(),
                        element: scene.buffers[name].element_type,
                        capacity: binding.count,
                        pages,
                    })
                };
                let columns = columns.into_iter().map(|(key, name)| Ok((key.to_owned(), target(name)?)))
                    .collect::<Result<_>>()?;
                let count = count.map(target).transpose()?;
                outputs.push(Output {
                    node_name: mesh.name.clone(),
                    volume: !instances && matches!(g.topology,Topology::Volume),
                    node, name: name.into(), reader, columns, count, dims, indices, instances,
                    pose_archive,
                    residency: Default::default(),
                });
                Ok(())
            };
            if let Some(file) = &g.take {
                let dims = matches!(g.topology, Topology::Implicit)
                    .then(|| scene.buffers[g.attributes.values().next().unwrap()].dims).flatten();
                let indices = matches!(g.topology, Topology::Triangles)
                    .then(|| crate::take_capture::triangle_indices(g, buffer_data)).transpose()?;
                add((file, &g.generation, &g.output), g.take_columns().collect(), g.count.as_ref(), dims, indices, false)
                    .with_context(|| format!("node {:?}, take {}", mesh.name, base.join(file).display()))?;
            }
            if let Some(inst) = instances && let Some(file) = &inst.take {
                add((file, &inst.generation, &inst.output), inst.take_columns().collect(), inst.count.as_ref(), None, None, true)
                    .with_context(|| format!("node {:?}, take {}", mesh.name, base.join(file).display()))?;
            }
        }
        let canonical_inputs = scene.compute_materials().any(|(_, material, _)| {
            material.buffer_inputs().any(|(_, buffer)| names.contains(buffer))
                || material.inputs.values().any(|input| match input {
                    vork_scene::Input::Geometry(binding) => outputs.iter().any(|o| !o.instances && nodes[o.node].node.name == binding.geometry),
                    vork_scene::Input::Geometries(binding) => binding.geometries.iter().any(|g| outputs.iter().any(|o| !o.instances && nodes[o.node].node.name == *g)),
                    _ => false,
                })
        });
        Ok((!outputs.is_empty()).then_some(Self {
            canonical_inputs,
            animation,
            outputs,
            names,
            load_ns: load_ns.into(),
        }))
    }

    pub fn volume_channels(&self,time:&Request) -> Result<Vec<(String,crate::sparse_volume::Channel)>> {
        let mut result=Vec::new();
        self.visit(time,|o,at| {
            if !o.volume {return Ok(());}
            let mut reader=o.reader.lock().unwrap();
            o.warn_unfaithful_hold(&reader,at)?;
            let sample=reader.read(&o.name,at)?;
            ensure!(matches!(sample.topology,vork_take::Topology::SparseVolume{..}),"take output {} requires sparse volume channels",o.name);
            ensure!(sample.arrays.len()==o.columns.len(),"sparse take channel count differs for {}",o.name);
            let mut seen=BTreeSet::new();
            for (array,bytes) in sample.arrays {
                let name=array.semantic;
                ensure!(seen.insert(name.clone()) && array.scalar==vork_take::Scalar::U32 && array.components==1,
                    "invalid sparse take column {name}");
                let target=o.columns.get(&name).context("unknown sparse take channel")?;
                let grid = crate::vdb::Grid::raw(&bytes, &name, target.element.width() as u32)
                    .map_err(|error| match error.downcast_ref::<crate::vdb::NonFinite>() {
                        Some(cause) => o.invalid_take(&name, sample.time, "non-finite values", cause),
                        None => error,
                    })?;
                result.push((target.name.clone(),crate::sparse_volume::Channel{live_scalar_dims:None,emission_ranges:Default::default(),name,words:grid.words.to_vec(),range:grid.range}));
            }
            Ok(())
        })?;
        Ok(result)
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1_000_000.
    }

    pub fn has_destination(&self, name: &str) -> bool { self.names.contains(name) }

    pub fn has_pose_archive(&self, node: usize) -> bool {
        self.outputs.iter().any(|output| output.node == node && output.pose_archive)
    }

    pub fn varies(&self, names: &BTreeSet<String>) -> bool {
        !self.names.is_disjoint(names)
    }

    /// Sub-tick elapsed seconds since the held sample for a non-volume take
    /// driving any buffer in `sources`. Returns `None` if no take drives them.
    pub fn sub_tick_elapsed(&self, sources: &[String], time: &Request) -> Result<Option<f32>> {
        let Some(output) = self.outputs.iter().find(|output| {
            !output.volume
                && output
                    .columns
                    .values()
                    .chain(output.count.iter())
                    .any(|target| sources.contains(&target.name))
        }) else {
            return Ok(None);
        };
        let mut samples = self.animation.samples();
        self.animation
            .sample_request_into(time.numeric()?, time, &mut samples)?;
        let scene = time.exact()?;
        let Some(at) = self.animation.local_instant(&samples, output.node, &scene) else {
            return Ok(Some(0.));
        };
        let reader = output.reader.lock().unwrap();
        Ok(Some(reader.elapsed_in_interval(&output.name, &at)?))
    }

    pub fn publish_sources(&self, cursor: &mut Cursor) {
        for name in &self.names {
            cursor.publish_source(name);
        }
        if self.outputs.iter().any(|o| o.instances) {
            cursor.publish_placement();
        }
    }

    fn visit(
        &self,
        time: &Request,
        mut visit: impl FnMut(&Output, &Germ) -> Result<()>,
    ) -> Result<()> {
        let mut samples = self.animation.samples();
        self.animation
            .sample_request_into(time.numeric()?, time, &mut samples)?;
        let scene = time.exact()?;
        for output in &self.outputs {
            if let Some(at) = self.animation.local_instant(&samples, output.node, &scene) {
                visit(output, &at)?;
            }
        }
        Ok(())
    }
    /// Requests sharing a held sample can still differ in playback fidelity.
    pub fn warn_unfaithful_holds(&self, requests: &[Request]) -> Result<()> {
        for group in requests.chunk_by(|a, b| a == b) {
            self.visit(&group[0], |output, at| {
                output.warn_unfaithful_hold(&output.reader.lock().unwrap(), at)
            })?;
        }
        Ok(())
    }

    pub fn append_key(&self, time: &Request, key: &mut Vec<u8>) -> Result<()> {
        self.visit(time, |o, at| {
            key.extend_from_slice(&(o.node as u64).to_le_bytes());
            key.extend_from_slice(
                &o.reader
                    .lock()
                    .unwrap()
                    .held_time(&o.name, at)?
                    .to_le_bytes(),
            );
            Ok(())
        })
    }
    /// Stage the certified upper endpoints for this shutter sample. The
    /// held tick stays in the ordinary take destinations and pose history.
    pub fn instance_shutter_upper(
        &self,
        time: &Request,
        enabled: bool,
        poses: &BTreeMap<usize, ArchivePose>,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        upper: &wgpu::Buffer,
    ) -> Result<()> {
        for pose in poses.values() {
            encoder.clear_buffer(upper, pose.weight * 4, Some(4));
        }
        if !enabled {
            return Ok(());
        }
        self.visit(time, |output, at| {
            let Some(pose) = poses.get(&output.node).filter(|_| output.pose_archive) else { return Ok(()); };
            let mut reader = output.reader.lock().unwrap();
            let Playback::Native(reader) = &mut *reader else { unreachable!("native take admitted at install"); };
            let Some((next, weight)) = reader.interval(&output.name, at)? else { return Ok(()); };
            let next_time = next;
            let next = Germ::point(next_time.exact());
            let vork_take::Topology::Instances { certified } = reader.topology(&output.name, &next)? else {
                anyhow::bail!("take topology differs for {}", output.name);
            };
            if !certified {
                return Ok(());
            }
            let start = std::time::Instant::now();
            for endpoint in [at, &next] {
                let sample = reader.sample(&output.name, endpoint)?;
                output.admit_columns(sample.topology(), sample.columns())?;
            }
            let held_ids = reader.read_column(&output.name, at, "id")?;
            let next_ids = reader.read_column(&output.name, &next, "id")?;
            ensure!(held_ids.1 == next_ids.1, "instanced take {} changed row identities during an advance", output.name);
            // The interpolation reads the upper centre and the advance's turn.
            // The placement bridge checks both, as it does for live poses.
            let mut bytes = Vec::with_capacity((1 + pose.rows as usize * 6) * 4);
            bytes.extend_from_slice(&weight.to_le_bytes());
            for (key, width) in [("POSITION", 3), ("turn", 3)] {
                let (array, data) = reader.read_column(&output.name, &next, key)?;
                ensure!(array.scalar == vork_take::Scalar::F32 && array.components == width
                    && array.count == u64::from(pose.rows), "take {} has invalid upper {key} rows", output.name);
                output.check_column(&array, &data, next_time)?;
                bytes.extend_from_slice(&data);
            }
            let staging = crate::init(device, "instanced take shutter pose", &bytes, wgpu::BufferUsages::COPY_SRC);
            encoder.copy_buffer_to_buffer(&staging, 0, upper, pose.weight * 4, bytes.len() as u64);
            self.load_ns.fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        })
    }

    pub fn upload(
        &self,
        time: &Request,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor,
    ) -> Result<()> {
        self.visit(time, |o, at| {
            if o.volume {return Ok(());}
            let mut reader = o.reader.lock().unwrap();
            o.warn_unfaithful_hold(&reader, at)?;
            let held = reader.held_time(&o.name, at)?;
            {
                let residency = o.residency.lock().unwrap();
                if residency.pending == 0 && residency.submitted == Some(held) { return Ok(()); }
            }
            let start = std::time::Instant::now();
            let mut upload = |arrays: &mut dyn Iterator<Item = Result<(Array, Vec<u8>)>>| -> Result<()> {
                for column in arrays {
                    let (array, bytes) = column?;
                    if o.is_indices(&array) {
                        let indices = o.indices.as_ref().context("unexpected take triangle indices")?;
                        ensure!(
                            bytes.chunks_exact(4).zip(indices.iter()).all(|(b, &index)| b == index.to_le_bytes()),
                            "take index topology differs from installed mesh {}", o.name
                        );
                        continue;
                    }
                    let target = o.target(&array.semantic)?;
                    o.check_column(&array, &bytes, held)?;
                    target.upload(device, encoder, &bytes, array.count)?;
                    cursor.publish_source(&target.name);
                }
                Ok(())
            };
            let live = match &mut *reader {
                Playback::Native(reader) => {
                    let mut sample = reader.sample(&o.name, at)?;
                    let live = o.admit_columns(sample.topology(), sample.columns())?;
                    upload(&mut sample.read_columns())?;
                    live
                }
                Playback::Interchange(reader) => {
                    let Snapshot { topology, arrays, .. } = reader.read(&o.name, at)?;
                    let live = o.admit_columns(&topology, arrays.iter().map(|(array, _)| array))?;
                    upload(&mut arrays.into_iter().map(Ok))?;
                    live
                }
            };
            if let Some(target) = &o.count {
                target.upload(device, encoder, &u32::try_from(live)?.to_le_bytes(), 1)?;
                cursor.publish_source(&target.name);
            }
            if o.instances {
                cursor.publish_placement();
            }
            PendingUpload::record(&o.residency, encoder, held);
            self.load_ns.fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vork_take::{Scalar, Topology, Writer};

    #[test]
    fn rigid_tick_gap_warns_how_to_republish() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rigid.vtake");
        let mut writer = Writer::new(dir.path(), "generation".into())?;
        writer.set_clock("pieces", vork_take::Clock { t0: Time::ZERO, dt: Time::new(1, 60)? })?;
        let id = Array { scalar: Scalar::U32, components: 1, count: 1, semantic: "id".into() };
        for tick in [18, 20, 21] {
            writer.append("pieces", Time::new(tick, 60)?, Topology::Instances { certified: true },
                &[(id.clone(), &0u32.to_le_bytes())])?;
        }
        writer.publish(&path)?;
        let output = Output {
            volume: false, node_name: "node".into(), node: 0, name: "pieces".into(),
            reader: Arc::new(Mutex::new(Playback::open(&path, "generation")?)),
            instances: true, pose_archive: true, count: None, dims: None, indices: None,
            residency: Default::default(), columns: BTreeMap::new(),
        };
        let reader = output.reader.lock().unwrap();
        let warnings = crate::warnings::Collector::default();
        let _scope = warnings.enter();
        for at in [Time::new(18, 60)?, Time::new(41, 120)?] {
            output.warn_unfaithful_hold(&reader, &Germ::point(at.exact()))?;
        }
        assert!(warnings.snapshot().is_empty());
        output.warn_unfaithful_hold(&reader, &Germ::point(Time::new(32, 100)?.exact()))?;
        assert!(warnings.snapshot().iter().any(|w| w.code == "take_sample_held"
            && w.dropped.contains("--ticks")));
        Ok(())
    }

    #[test]
    fn native_point_columns_are_admitted_before_reading_payloads() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("points.vtake");
        let mut writer = Writer::new(directory.path(), "generation".into())?;
        let position = Array { scalar: Scalar::F32, components: 3, count: 1, semantic: "POSITION".into() };
        let width = Array { scalar: Scalar::F32, components: 1, count: 1, semantic: "width".into() };
        writer.append("points", Time::ZERO, Topology::Points, &[
            (position.clone(), &[0; 12]),
            (width.clone(), &[0; 4]),
        ])?;
        writer.append("points", Time::integer(1), Topology::Points, &[
            (position.clone(), &[0; 12]),
            (position.clone(), &[0; 12]),
        ])?;
        writer.append("points", Time::integer(2), Topology::Points, &[
            (Array { count: 2, ..position }, &[0; 24]),
            (Array { count: 2, ..width }, &[0; 8]),
        ])?;
        writer.publish(&path)?;

        let reader = Arc::new(Mutex::new(Playback::open(&path, "generation")?));
        let target = |name: &str, element| Target {
            name: name.into(), element, capacity: 1, pages: Vec::new(),
        };
        let output = Output {
            volume: false, node_name: "node".into(), node: 0, name: "points".into(),
            reader: Arc::clone(&reader), instances: false, pose_archive: false, count: None, dims: None,
            indices: None, residency: Default::default(),
            columns: BTreeMap::from([
                ("POSITION".into(), target("position", BufferType::Vec3)),
                ("width".into(), target("width", BufferType::F32)),
            ]),
        };
        let mut reader = reader.lock().unwrap();
        let Playback::Native(reader) = &mut *reader else { unreachable!() };
        let at = |tick| Germ::point(Time::integer(tick).exact());
        let mut sample = reader.sample("points", &at(0))?;
        assert_eq!(output.admit_columns(sample.topology(), sample.columns())?, 1);
        assert_eq!(sample.read_columns().next().unwrap()?.0.semantic, "POSITION");
        for (tick, expected) in [(1, "inconsistent take columns"), (2, "take count or stride")] {
            let sample = reader.sample("points", &at(tick))?;
            let error = output.admit_columns(sample.topology(), sample.columns()).unwrap_err();
            assert!(error.to_string().starts_with(expected), "{error:#}");
        }
        Ok(())
    }

    #[test]
    fn sub_tick_elapsed_matches_point_take_and_ignores_unrelated_buffers() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("points.vtake");
        let mut writer = Writer::new(directory.path(), "generation".into())?;
        let position = Array { scalar: Scalar::F32, components: 3, count: 1, semantic: "POSITION".into() };
        for tick in [0, 1, 2] {
            writer.append("points", Time::new(tick, 4)?, Topology::Points, &[(position.clone(), &[0; 12])])?;
        }
        writer.publish(&path)?;
        let target = |name: &str, element| Target { name: name.into(), element, capacity: 1, pages: Vec::new() };
        let takes = Takes {
            animation: Arc::new(animation::Plan::default()),
            outputs: vec![Output {
                volume: false, node_name: "rain".into(), node: 0, name: "points".into(),
                reader: Arc::new(Mutex::new(Playback::open(&path, "generation")?)),
                instances: false, pose_archive: false, count: None, dims: None, indices: None,
                residency: Default::default(),
                columns: BTreeMap::from([("POSITION".into(), target("rain_pos", BufferType::Vec3))]),
            }],
            names: BTreeSet::from(["rain_pos".into()]),
            canonical_inputs: false,
            load_ns: Default::default(),
        };
        let owned = ["rain_pos".to_owned()];
        let foreign = ["other_pos".to_owned()];
        assert_eq!(takes.sub_tick_elapsed(&foreign, &Request::Numeric(0.125))?, None);
        assert_eq!(takes.sub_tick_elapsed(&owned, &Request::Numeric(0.0))?, Some(0.0));
        assert!((takes.sub_tick_elapsed(&owned, &Request::Numeric(0.125))?.unwrap() - 0.125).abs() < 1e-6);
        assert!((takes.sub_tick_elapsed(&owned, &Request::Numeric(0.375))?.unwrap() - 0.125).abs() < 1e-6);
        assert_eq!(takes.sub_tick_elapsed(&owned, &Request::Numeric(0.5))?, Some(0.0));
        assert_eq!(takes.sub_tick_elapsed(&owned, &Request::Numeric(0.75))?, Some(0.0));
        Ok(())
    }

    #[test]
    fn instance_rows_admit_fixed_and_counted_columns_without_ids() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("inst.vtake");
        let mut writer = Writer::new(directory.path(), "generation".into())?;
        let tr = |count| Array { scalar: Scalar::F32, components: 3, count, semantic: "TRANSLATION".into() };
        let heat = |count| Array { scalar: Scalar::F32, components: 1, count, semantic: "heat".into() };
        writer.append("streaks", Time::ZERO, Topology::InstanceRows, &[
            (tr(2), &[0; 24]),
            (heat(2), &[0; 8]),
        ])?;
        writer.append("streaks", Time::integer(1), Topology::InstanceRows, &[
            (tr(1), &[0; 12]),
            (heat(1), &[0; 4]),
        ])?;
        writer.append("streaks", Time::integer(2), Topology::InstanceRows, &[
            (tr(3), &[0; 36]),
            (heat(3), &[0; 12]),
        ])?;
        writer.publish(&path)?;

        let reader = Arc::new(Mutex::new(Playback::open(&path, "generation")?));
        let target = |name: &str, element, capacity| Target {
            name: name.into(), element, capacity, pages: Vec::new(),
        };
        let make_output = |counted: bool| Output {
            volume: false, node_name: "streaks".into(), node: 0, name: "streaks".into(),
            reader: Arc::clone(&reader), instances: true, pose_archive: false,
            count: counted.then(|| target("count", BufferType::U32, 1)),
            dims: None, indices: None, residency: Default::default(),
            columns: BTreeMap::from([
                ("TRANSLATION".into(), target("t", BufferType::Vec3, 2)),
                ("heat".into(), target("h", BufferType::F32, 2)),
            ]),
        };
        let fixed = make_output(false);
        let counted = make_output(true);
        let mut reader = reader.lock().unwrap();
        let Playback::Native(reader) = &mut *reader else { unreachable!() };
        let at = |tick| Germ::point(Time::integer(tick).exact());

        let s0 = reader.sample("streaks", &at(0))?;
        assert_eq!(fixed.admit_columns(s0.topology(), s0.columns())?, 2);
        assert_eq!(counted.admit_columns(s0.topology(), s0.columns())?, 2);
        let err = fixed.admit_columns(&Topology::Instances { certified: true }, s0.columns()).unwrap_err();
        assert!(err.to_string().contains("take topology differs"), "{err:#}");

        let s1 = reader.sample("streaks", &at(1))?;
        assert_eq!(counted.admit_columns(s1.topology(), s1.columns())?, 1);
        let err = fixed.admit_columns(s1.topology(), s1.columns()).unwrap_err();
        assert!(err.to_string().contains("incomplete take geometry"), "{err:#}");

        let s2 = reader.sample("streaks", &at(2))?;
        let err = counted.admit_columns(s2.topology(), s2.columns()).unwrap_err();
        assert!(err.to_string().contains("take count or stride"), "{err:#}");
        Ok(())
    }
}
