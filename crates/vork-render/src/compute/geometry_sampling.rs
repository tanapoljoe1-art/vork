//! Canonical, read-only geometry inputs. The compute cursor chooses every time;
//! this owner only samples a pose and records GPU work into that cursor's encoder.
use crate::buffers::ProgramBuffers;
use crate::geometry_reference::ColliderFrame;
use crate::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

struct Job {
    root: install::MeshRoot,
    native: Option<Native>,
    normals: Option<crate::geometry_stage_source::Normals>,
    displacement: Option<displacement::Canonical>,
    timed_displacement: bool,
    displacement_first: bool,
    source: Option<crate::geometry_stage_source::Source>,
    count: u32,
    palette_word: Option<u32>,
    reference_slot: Option<usize>,
    reference_copy: Option<(wgpu::Buffer, u64, u64)>,
    scatter: wgpu::ComputePipeline,
    scatter_bind: wgpu::BindGroup,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AreaParams {
    slot: u32,
    faces: u32,
    blocks: u32,
    supers: u32,
    face_word: u32,
    block_word: u32,
    super_word: u32,
    vertex_stride: u32,
    header_words: u32,
    _pad: [u32; 3],
}
const _: () = assert!(size_of::<AreaParams>() == 48);

#[derive(Clone, Copy, PartialEq, Eq)]
struct AreaPose {
    linear_bits: [[u32; 3]; 3],
    deform: Option<blake3::Hash>,
}

struct AreaPipelines {
    faces: wgpu::ComputePipeline,
    blocks: wgpu::ComputePipeline,
    supers: wgpu::ComputePipeline,
}

struct AreaJob {
    slot: usize,
    area: crate::geometry_reference::AreaTable,
    bind: wgpu::BindGroup,
    max_groups: u32,
    last_pose: std::sync::Mutex<Option<AreaPose>>,
    #[cfg(test)]
    rebuilds: std::sync::atomic::AtomicUsize,
}

const AREA_CDF_WGSL: &str = r#"
struct AreaParams {
    slot: u32,
    faces: u32,
    blocks: u32,
    supers: u32,
    face_word: u32,
    block_word: u32,
    super_word: u32,
    vertex_stride: u32,
    header_words: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read_write> words: array<u32>;
@group(0) @binding(1) var<uniform> params: AreaParams;

var<workgroup> partial: array<f32, 64>;
var<workgroup> group_total: f32;

fn load_pos(vbase: u32, vcount: u32, index: u32) -> vec3<f32> {
    if (index >= vcount) {
        return vec3<f32>(0.0);
    }
    let at = vbase + index * params.vertex_stride;
    return vec3<f32>(
        bitcast<f32>(words[at]),
        bitcast<f32>(words[at + 1u]),
        bitcast<f32>(words[at + 2u]),
    );
}

fn scan_64(lane: u32, v: f32, init: f32) -> f32 {
    partial[lane] = v;
    workgroupBarrier();
    if (lane == 0u) {
        var acc = init;
        for (var i = 0u; i < 64u; i = i + 1u) {
            let x = partial[i];
            partial[i] = acc;
            acc = acc + x;
        }
        group_total = acc;
    }
    workgroupBarrier();
    return partial[lane];
}

@compute @workgroup_size(64)
fn area_faces(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let row = params.slot * params.header_words;
    let vcount = words[row];
    let vbase = words[row + 2u];
    let tbase = words[row + 3u];
    let c0 = vec3<f32>(
        bitcast<f32>(words[row + 4u]),
        bitcast<f32>(words[row + 5u]),
        bitcast<f32>(words[row + 6u]),
    );
    let c1 = vec3<f32>(
        bitcast<f32>(words[row + 7u]),
        bitcast<f32>(words[row + 8u]),
        bitcast<f32>(words[row + 9u]),
    );
    let c2 = vec3<f32>(
        bitcast<f32>(words[row + 10u]),
        bitcast<f32>(words[row + 11u]),
        bitcast<f32>(words[row + 12u]),
    );
    var b = wg.x;
    while (b < params.blocks) {
        let first = b * 256u + lane * 4u;
        var w = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let f = first + j;
            if (f < params.faces) {
                let ta = tbase + f * 3u;
                let p0 = load_pos(vbase, vcount, words[ta]);
                let p1 = load_pos(vbase, vcount, words[ta + 1u]);
                let p2 = load_pos(vbase, vcount, words[ta + 2u]);
                let d1 = p1 - p0;
                let d2 = p2 - p0;
                let e1 = d1.x * c0 + d1.y * c1 + d1.z * c2;
                let e2 = d2.x * c0 + d2.y * c1 + d2.z * c2;
                let area = length(cross(e1, e2));
                w[j] = select(0.0, area, area > 0.0 && area <= 3.4028234663852886e38);
            }
        }
        let s0 = w[0];
        let s1 = s0 + w[1];
        let s2 = s1 + w[2];
        let s3 = s2 + w[3];
        let prefix = scan_64(lane, s3, 0.0);
        let c = array<f32, 4>(prefix + s0, prefix + s1, prefix + s2, prefix + s3);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let f = first + j;
            if (f < params.faces) {
                words[params.face_word + f] = bitcast<u32>(c[j]);
            }
        }
        if (lane == 0u) {
            words[params.block_word + b] = bitcast<u32>(group_total);
        }
        workgroupBarrier();
        b = b + num_wg.x;
    }
}

@compute @workgroup_size(64)
fn area_blocks(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    var s = wg.x;
    while (s < params.supers) {
        let first = s * 256u + lane * 4u;
        var w = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let b = first + j;
            if (b < params.blocks) {
                w[j] = bitcast<f32>(words[params.block_word + b]);
            }
        }
        let s0 = w[0];
        let s1 = s0 + w[1];
        let s2 = s1 + w[2];
        let s3 = s2 + w[3];
        let prefix = scan_64(lane, s3, 0.0);
        let c = array<f32, 4>(prefix + s0, prefix + s1, prefix + s2, prefix + s3);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let b = first + j;
            if (b < params.blocks) {
                words[params.block_word + b] = bitcast<u32>(c[j]);
            }
        }
        if (lane == 0u) {
            words[params.super_word + s] = bitcast<u32>(group_total);
        }
        workgroupBarrier();
        s = s + num_wg.x;
    }
}

@compute @workgroup_size(64)
fn area_supers(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    var carry = 0.0;
    var chunk = 0u;
    while (chunk < params.supers) {
        let first = chunk + lane * 4u;
        var w = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let s = first + j;
            if (s < params.supers) {
                w[j] = bitcast<f32>(words[params.super_word + s]);
            }
        }
        let s0 = w[0];
        let s1 = s0 + w[1];
        let s2 = s1 + w[2];
        let s3 = s2 + w[3];
        let prefix = scan_64(lane, s3, carry);
        let c = array<f32, 4>(prefix + s0, prefix + s1, prefix + s2, prefix + s3);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let s = first + j;
            if (s < params.supers) {
                words[params.super_word + s] = bitcast<u32>(c[j]);
            }
        }
        carry = group_total;
        workgroupBarrier();
        chunk = chunk + 256u;
    }
}
"#;

struct Native {
    deform: Deform,
    params: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

pub(crate) struct Inputs {
    pub reference: Option<crate::geometry_reference::Table>,
    pub(crate) collider_motion: Vec<compute::collider_motion::Plan>,
    materials: Option<materials::FrameMaterials>,
    publish: Option<wgpu::ComputePipeline>,
    device: wgpu::Device,
    pipeline: wgpu::ComputePipeline,
    nodes: Vec<EvalNode>,
    assets: Vec<Asset>,
    animation: std::sync::Arc<animation::Plan>,
    targets: crate::targets::Plan,
    pages: BTreeMap<(u32, u32), wgpu::Buffer>,
    jobs: Vec<Job>,
    displacement_tracks: BTreeMap<String, BTreeSet<String>>,
    area_pipelines: Option<AreaPipelines>,
    area_jobs: Vec<AreaJob>,
}

#[derive(Default)]
pub(crate) struct ChangedNodes {
    transforms: BTreeSet<usize>,
    morphs: BTreeSet<usize>,
    materials: BTreeSet<(String, String)>,
}

pub(crate) type PoseChanges = BTreeMap<vork_time::exact::Rational, ChangedNodes>;

pub(crate) struct ColliderNodes {
    dependencies: BTreeSet<usize>,
    mesh: usize,
    pose_roots: Vec<usize>,
    materials: BTreeMap<String, BTreeSet<String>>,
}

fn sampled_translation(root: &install::MeshRoot, nodes: &values::SampledNodes<'_>, worlds: &[Mat4]) -> glam::DVec3 {
    let mut i = root.frame();
    let mut offset = worlds[i].as_dmat4().transform_vector3(
        root.local.w_axis.truncate().as_dvec3(),
    );
    loop {
        let node = &nodes[i];
        if node.embedded.is_some() {
            offset += worlds[i].w_axis.truncate().as_dvec3();
            break;
        }
        let local = Vec3::from_array(node.node.transform.translation).as_dvec3();
        let Some(parent) = node.parent else {
            offset += local;
            break;
        };
        offset += worlds[parent].as_dmat4().transform_vector3(local);
        i = parent;
    }
    offset
}

impl Inputs {
    pub(crate) fn collider_nodes(&self, name: &str) -> Result<ColliderNodes> {
        let mesh = self.nodes.iter().position(|node| node.node.name == name)
            .with_context(|| format!("unknown collider node {name}"))?;
        ensure!(!self.jobs.iter().any(|job| job.root.node == mesh && job.timed_displacement),
            "unsupported collider motion on {name}: animated procedural displacement has no swept bound; bind an undisplaced collision mesh");
        let mut roots = vec![mesh];
        if let NodeKind::Mesh { skin: Some(skin), .. } = &self.nodes[mesh].node.kind {
            for joint in &skin.joints {
                roots.push(self.nodes.iter().position(|node| node.node.name == *joint)
                    .with_context(|| format!("unknown joint {joint} of collider {name}"))?);
            }
        }
        let mut dependencies = BTreeSet::new();
        let mut pending = roots.clone();
        while let Some(index) = pending.pop() {
            if !dependencies.insert(index) { continue; }
            pending.extend(self.nodes[index].parent);
            pending.extend(self.targets.rig_dependencies[index].iter().copied());
            pending.extend(self.targets.aims[index].and_then(crate::targets::Aim::node));
        }
        let mut materials = BTreeMap::new();
        if self.jobs.iter().any(|job| job.root.node == mesh && job.displacement.is_some()) {
            if let NodeKind::Mesh { materials: names, .. } = &self.nodes[mesh].node.kind {
                for name in names.iter() {
                    if let Some(inputs) = self.displacement_tracks.get(name) {
                        materials.insert(name.clone(), inputs.clone());
                    }
                }
            }
        }
        Ok(ColliderNodes { dependencies, mesh, pose_roots: roots, materials })
    }

    pub(crate) fn collider_events(&self, nodes: &ColliderNodes, cache: &mut PoseChanges,
        lo: &vork_time::exact::Rational, hi: &vork_time::exact::Rational)
        -> Result<BTreeMap<vork_time::exact::Rational,bool>> {
        let embedded = nodes.dependencies.iter().filter_map(|&i| {
            self.nodes[i].embedded.map(|(asset,node,_,_)| (asset,node))
        }).collect();
        let reference = self.reference.as_ref().and_then(|table|
            table.references.iter().find(|r| r.root.node == nodes.mesh))
            .context("missing collider geometry reference")?;
        let offset = vork_time::exact::ieee(reference.root.time_offset)?;
        let mut events = self.animation.collider_events(&nodes.dependencies, &embedded, &nodes.materials,
            &(lo + &offset), &(hi + &offset))?;
        for (time, reset) in &mut events {
            if !*reset { continue; }
            use std::collections::btree_map::Entry;
            let changes = match cache.entry(time.clone()) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(self.changed_pose_inputs(time)?),
            };
            *reset = changes.morphs.contains(&nodes.mesh)
                || changes.materials.iter().any(|(material, input)|
                    nodes.materials.get(material).is_some_and(|fields| fields.contains(input)))
                || nodes.pose_roots.iter().any(|i| changes.transforms.contains(i));
        }
        Ok(events.into_iter().map(|(time, reset)| (time - &offset, reset)).collect())
    }

    fn changed_pose_inputs(&self, time: &vork_time::exact::Rational) -> Result<ChangedNodes> {
        use vork_time::exact::Germ;
        let pose = |instant| -> Result<_> {
            let mut samples = self.animation.samples();
            let mut values = values::sample_storage(&self.nodes);
            let mut worlds: Vec<_> = self.nodes.iter().map(|node| node.world).collect();
            values::sample_pose_inputs(&self.nodes, &self.assets, &self.animation,
                &self.targets, vork_time::Request::Exact(instant), &mut samples,
                &mut values, &mut worlds)?;
            Ok((worlds, values, samples))
        };
        let (left, before, before_samples) = pose(Germ::left(time.clone()))?;
        let (right, after, after_samples) = pose(Germ::right(time.clone()))?;
        let mut changes = ChangedNodes { materials: self.animation.changed_material_inputs(&before_samples, &after_samples), ..Default::default() };
        if let Some(table) = &self.reference {
            let before_nodes = values::SampledNodes::new(&self.nodes, &before);
            let after_nodes = values::SampledNodes::new(&self.nodes, &after);
            for reference in &table.references {
                if ColliderFrame::sample(&reference.root, &before_nodes, &left) != ColliderFrame::sample(&reference.root, &after_nodes, &right) {
                    changes.transforms.insert(reference.root.node);
                }
            }
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if left[i] != right[i] { changes.transforms.insert(i); }
            let a = &before[i].as_ref().unwrap_or(node).node.kind;
            let b = &after[i].as_ref().unwrap_or(node).node.kind;
            if matches!((a, b), (NodeKind::Mesh { morph_weights: a, .. },
                NodeKind::Mesh { morph_weights: b, .. }) if a != b) {
                changes.morphs.insert(i);
            }
        }
        Ok(changes)
    }

    pub(crate) fn animated_collider(&self, nodes:&ColliderNodes)->bool {
        nodes.dependencies.iter().any(|&i| self.nodes[i].dynamic)
    }
    pub(crate) fn reference_name(&self, root:&install::MeshRoot)->&str { &self.nodes[root.node].node.name }
    /// Evaluate the scene once at the requested clock and sample every collider
    /// frame from that pose. Geometry references and trajectory keys use the
    /// same local-to-world composition, including the translation residual.
    pub(crate) fn collider_frames<T>(
        &self, at: &vork_time::Request,
        consume: impl FnOnce(&dyn Fn(&install::MeshRoot) -> ColliderFrame) -> T,
    ) -> Result<T> {
        let mut samples = self.animation.samples();
        let mut values = values::sample_storage(&self.nodes);
        let mut worlds: Vec<_> = self.nodes.iter().map(|n| n.world).collect();
        values::sample_pose_inputs(&self.nodes, &self.assets, &self.animation, &self.targets,
            at, &mut samples, &mut values, &mut worlds)?;
        let nodes = values::SampledNodes::new(&self.nodes, &values);
        Ok(consume(&|root| ColliderFrame::sample(root, &nodes, &worlds)))
    }

    pub(crate) fn page(&self, object: u32, page: u32) -> Option<&wgpu::Buffer> {
        self.pages.get(&(object, page))
    }

    pub(crate) fn new(
        r: &Renderer,
        scene: &Scene,
        decoded: &buffers::SceneBuffers,
        named: &ProgramBuffers,
        required: &BTreeSet<String>,
        references: &BTreeSet<String>,
        rest_positions: &BTreeSet<String>,
        area_targets: &BTreeSet<String>,
        nodes: &[EvalNode],
        assets: &[Asset],
        animation: &std::sync::Arc<animation::Plan>,
        targets: &crate::targets::Plan,
        roots: &[install::MeshRoot],
        draws: &[install::Draw],
        order: &[crate::geometry_chain::Kind],
        displacement: Option<&displacement::Pipeline>,
        displacement_tracks: BTreeMap<String, BTreeSet<String>>,
        material_table: &materials::MaterialTable,
        objects: &[Object],
        attribute_names: &[String],
    ) -> Result<Option<Self>> {
        use crate::geometry_chain::Kind;
        let deform_before_compute = Kind::before(order, Kind::Deform, Kind::Compute);
        let displace_before_compute = Kind::before(order, Kind::Displace, Kind::Compute);
        let reference =
            crate::geometry_reference::Table::new(r, scene, decoded, nodes, roots, draws, references, rest_positions, area_targets)?;
        let referenced: BTreeSet<_> = reference
            .iter()
            .flat_map(|table| table.references.iter().map(|reference| reference.object))
            .collect();
        let selected: Vec<_> = draws
            .iter()
            .filter(|draw| draw.computed || referenced.contains(&draw.object))
            .filter(|draw| {
                matches!(&nodes[roots[draw.object as usize].node].node.kind,
                NodeKind::Mesh {geometry, ..} if referenced.contains(&draw.object) || required.contains(geometry)
                    && (compute::geometry_has_deformation(scene,&scene.geometry[geometry]) || draw.displacement.is_some()))
            })
            .collect();
        if selected.is_empty() && reference.is_none() {
            return Ok(None);
        }
        let (area_pipelines, area_jobs) = if let Some(table) = &reference
            && table.references.iter().any(|reference| reference.area.is_some())
        {
            let group = r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("geometry surface area CDF"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("geometry surface area CDF"),
                bind_group_layouts: &[Some(&group)],
                immediate_size: 0,
            });
            let module = crate::timing::shader_module(&r.device, wgpu::ShaderModuleDescriptor {
                label: Some("geometry surface area CDF"),
                source: wgpu::ShaderSource::Wgsl(AREA_CDF_WGSL.into()),
            });
            let make_pipeline = |entry_point: &str| {
                r.compiler.compute(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: r.compiler.cache(),
                })
            };
            let pipelines = AreaPipelines {
                faces: make_pipeline("area_faces"),
                blocks: make_pipeline("area_blocks"),
                supers: make_pipeline("area_supers"),
            };
            let max_groups = r.device.limits().max_compute_workgroups_per_dimension.max(1);
            let mut jobs = Vec::new();
            for reference in &table.references {
                let Some(area) = reference.area else { continue };
                let params = AreaParams {
                    slot: u32::try_from(reference.slot)?,
                    faces: area.faces,
                    blocks: area.blocks,
                    supers: area.supers,
                    face_word: area.face_word,
                    block_word: area.block_word,
                    super_word: area.super_word,
                    vertex_stride: DeformedVertex::WORDS as u32,
                    header_words: crate::geometry_reference::HEADER_WORDS as u32,
                    _pad: [0; 3],
                };
                let params_buffer = init(
                    &r.device,
                    "geometry surface area params",
                    bytemuck::bytes_of(&params),
                    wgpu::BufferUsages::UNIFORM,
                );
                let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("geometry surface area CDF"),
                    layout: &group,
                    entries: &[
                        entry(0, table.buffer.as_entire_binding()),
                        entry(1, params_buffer.as_entire_binding()),
                    ],
                });
                jobs.push(AreaJob {
                    slot: reference.slot,
                    area,
                    bind,
                    max_groups,
                    last_pose: std::sync::Mutex::new(None),
                    #[cfg(test)]
                    rebuilds: std::sync::atomic::AtomicUsize::new(0),
                });
            }
            (Some(pipelines), jobs)
        } else {
            (None, Vec::new())
        };
        let pipeline = passes::deform::pipeline(r, &std::sync::OnceLock::new());
        let mut result = Self {
            reference,
            collider_motion: Vec::new(),
            materials: if selected.iter().any(|draw| {
                draw.displacement.is_some()
                    && (displace_before_compute || referenced.contains(&draw.object))
            }) {
                Some(material_table.canonical(r)?)
            } else {
                None
            },
            publish: None,
            device: r.device.clone(),
            pipeline,
            nodes: nodes.to_vec(),
            assets: assets.to_vec(),
            animation: animation.clone(),
            targets: targets.clone(),
            pages: BTreeMap::new(),
            jobs: Vec::new(),
            displacement_tracks,
            area_pipelines,
            area_jobs,
        };
        result.collider_motion=compute::collider_motion::Plan::install(&result,scene,decoded,named)?;
        if result.materials.is_some() {
            result.publish = Some(compute::pipeline_layout(
                r,
                "@group(0) @binding(0) var<storage,read_write> source:array<atomic<u32>>; @group(0) @binding(1) var<storage,read_write> destination:array<atomic<u32>>; @compute @workgroup_size(1) fn main() {atomicMax(&destination[0],atomicExchange(&source[0],0u));atomicMin(&destination[1],atomicExchange(&source[1],0xffffffffu));}",
                "publish canonical geometry diagnostics",
                &[Some(false), Some(false)],
                "main",
            ));
        }
        let mut encoder = r.device.create_command_encoder(&Default::default());
        let mut installed = BTreeSet::new();
        for draw in selected {
            if !installed.insert(draw.object) {
                continue;
            }
            let root = &roots[draw.object as usize];
            let NodeKind::Mesh { geometry, skin, .. } = &nodes[root.node].node.kind else {
                unreachable!()
            };
            let shape = &scene.geometry[geometry];
            let packed = (draw.computed && required.contains(geometry))
                .then(|| compute::predecessor_plan(named, shape))
                .transpose()?;
            for (page, size) in packed
                .iter()
                .flat_map(|plan| plan.sizes.iter())
                .copied()
                .enumerate()
            {
                let target = crate::gpu_memory::buffer(
                    &r.device,
                    &wgpu::BufferDescriptor {
                        label: Some("read-only evaluated predecessor columns"),
                        size,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    },
                );
                result.pages.insert((draw.object, page as u32), target);
            }
            for &(source_page, source_offset, page, offset, bytes) in
                packed.iter().flat_map(|plan| plan.copies.iter())
            {
                encoder.copy_buffer_to_buffer(
                    &named.storage[source_page as usize],
                    source_offset,
                    &result.pages[&(draw.object, page)],
                    offset,
                    bytes,
                );
            }
            let deform_before_compute = deform_before_compute || referenced.contains(&draw.object);
            let displace_before_compute =
                displace_before_compute || referenced.contains(&draw.object);
            let native = deform_before_compute && draw.deform.is_some();
            let displaced = displace_before_compute && draw.displacement.is_some();
            if !native && !displaced {
                continue;
            }
            ensure!(
                shape.subdivision.is_none(),
                "sampled compute predecessor requires a control cage; place subdivision after compute"
            );
            let get = |semantic: &str| {
                shape
                    .attributes
                    .get(semantic)
                    .map(|name| &decoded.data[name])
            };
            let positions = get("POSITION")
                .context("sampled predecessor POSITION")?
                .floats::<3>()?;
            let count = positions.len();
            let normals = get("NORMAL")
                .map(|data| data.floats::<3>())
                .transpose()?
                .unwrap_or_else(|| vec![[0.; 3]; count]);
            // Preserve all source rows, including rows omitted by render-side
            // flat-normal corner expansion. Input identity is authored identity.
            let mut canonical = geometry::Geometry::channels(
                positions,
                normals,
                vec![[[0.; 2]; 2]; count],
                Vec::new(),
                0,
            );
            canonical.indices = shape.indices.as_ref().map_or_else(
                || (0..count as u32).collect(),
                |name| decoded.data[name].words.to_vec(),
            );
            for (set, name) in ["TEXCOORD_0", "TEXCOORD_1"].iter().enumerate() {
                if let Some(data) = get(name) {
                    for (vertex, uv) in canonical.vertices.iter_mut().zip(data.floats::<2>()?) {
                        if set == 0 {
                            vertex.TEXCOORD_0 = uv;
                        } else {
                            vertex.TEXCOORD_1 = uv;
                        }
                    }
                }
            }
            buffers::apply_point_attributes(
                scene,
                geometry,
                decoded,
                attribute_names,
                count,
                1,
                &mut canonical,
            )?;
            if let Some(tangents) = get("TANGENT") {
                for (vertex, value) in canonical.vertices.iter_mut().zip(tangents.floats::<4>()?) {
                    vertex.TANGENT = value;
                }
            }
            // The complete authored row domain is retained, even for unused rows.
            let deform = if native {
                let binding = draw
                    .deform
                    .as_ref()
                    .unwrap()
                    .native
                    .clone()
                    .context("native compute predecessor binding")?;
                buffers::deformation(r, decoded, shape, skin.as_ref(), &canonical, binding)?
            } else {
                None
            };
            let geometry_bytes = count as u64 * DeformedVertex::BYTES;
            let limit = u64::from(r.device.limits().max_storage_buffer_binding_size)
                .min(r.device.limits().max_buffer_size);
            ensure!(
                geometry_bytes * 2 <= limit,
                crate::gpu_memory::device_limit("canonical predecessor", format_args!("{} bytes",geometry_bytes*2), format_args!("{limit} bytes"), "split geometry into smaller objects")
            );
            let buffer = |label, size, usage| {
                crate::gpu_memory::buffer(
                    &r.device,
                    &wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage,
                        mapped_at_creation: false,
                    },
                )
            };
            let output = buffer(
                "canonical native geometry",
                geometry_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let displacement_first = Kind::before(order, Kind::Displace, Kind::Deform);
            let mut normals = None;
            let displaced = if displaced {
                let materials: BTreeSet<_> = draws
                    .iter()
                    .filter(|other| other.object == draw.object)
                    .map(|other| other.material)
                    .collect();
                ensure!(
                    materials.len() == 1,
                    "canonical displacement on node {:?} requires one material; split the node into separately named geometry objects",
                    nodes[root.node].node.name
                );
                let mesh = displacement::Mesh::new(r, &canonical, attribute_names, true)?;
                let input = if native && !displacement_first {
                    &output
                } else {
                    &mesh.source
                };
                if !shape.attributes.contains_key("NORMAL") {
                    normals = Some(crate::geometry_stage_source::Normals::new(
                        r,
                        input,
                        &canonical.indices,
                        count as u32,
                    )?);
                }
                Some(displacement::Canonical::new(
                    r,
                    displacement.context("canonical displacement pipeline")?,
                    &mesh,
                    Some(normals.as_ref().map_or(input, |normals| &normals.output)),
                    objects[draw.object as usize].material_index[0],
                    objects[draw.object as usize].metadata[2],
                    draw.object,
                ))
            } else {
                None
            };
            let source = if displacement_first {
                deform
                    .as_ref()
                    .zip(displaced.as_ref())
                    .map(|(native, displaced)| {
                        crate::geometry_stage_source::Source::new(
                            r,
                            &native.source,
                            &displaced.geometry,
                            count as u32,
                        )
                    })
                    .transpose()?
            } else {
                None
            };
            let native = if let Some(deform) = deform {
                let param_bytes =
                    ((4 + deform.joints * 16 + deform.targets).div_ceil(4) * 16) as u64;
                ensure!(
                    param_bytes <= limit,
                    crate::gpu_memory::device_limit("canonical skin palette", format_args!("{param_bytes} bytes"), format_args!("{limit} bytes"), "split the skin into smaller objects")
                );
                let params = buffer(
                    "canonical predecessor palette",
                    param_bytes,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                let unused = buffer(
                    "unused predecessor history",
                    16,
                    wgpu::BufferUsages::STORAGE,
                );
                let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("canonical predecessor deformation"),
                    layout: &result.pipeline.get_bind_group_layout(0),
                    entries: &[
                        entry(
                            0,
                            source
                                .as_ref()
                                .map_or(&deform.source, |source| &source.buffer)
                                .as_entire_binding(),
                        ),
                        entry(1, deform.influences.as_entire_binding()),
                        entry(2, deform.morphs.as_entire_binding()),
                        entry(3, params.as_entire_binding()),
                        entry(4, output.as_entire_binding()),
                        entry(5, params.as_entire_binding()),
                        entry(6, unused.as_entire_binding()),
                    ],
                });
                Some(Native {
                    deform,
                    params,
                    bind,
                })
            } else {
                None
            };
            let final_output = if displacement_first && native.is_some() || displaced.is_none() {
                &output
            } else {
                &displaced.as_ref().unwrap().geometry.output.buffer
            };
            let semantics: Vec<_> = [
                ("POSITION", 0u32, 3u32),
                ("NORMAL", 3, 3),
                ("TANGENT", 6, 4),
            ]
            .into_iter()
            .filter_map(|(semantic, offset, width)| {
                shape
                    .attributes
                    .get(semantic)
                    .and_then(|name| {
                        packed
                            .as_ref()
                            .and_then(|plan| plan.buffers.bindings.get(name))
                    })
                    .map(|binding| (binding, offset, width))
            })
            .collect();
            let pages: BTreeSet<_> = semantics
                .iter()
                .flat_map(|(binding, _, _)| binding.spans.iter().map(|span| span.page))
                .collect();
            let storage_limit=crate::pipelines::scalar_storage_limit(&r.device.limits(),r.adapter_info.backend==wgpu::Backend::Metal,0);
            ensure!(
                pages.len() + 1 <= storage_limit as usize,
                crate::gpu_memory::device_limit("deformed predecessor pages", format_args!("{} storage bindings",pages.len()+1), format_args!("{} storage bindings",storage_limit), "split geometry into smaller objects")
            );
            let slots: BTreeMap<_, _> = pages
                .iter()
                .enumerate()
                .map(|(slot, &page)| (page, slot as u32 + 1))
                .collect();
            let mut code =
                String::from("@group(0) @binding(0) var<storage,read> source:array<u32>;\n");
            for (&page, &slot) in &slots {
                writeln!(
                    code,
                    "@group(0) @binding({slot}) var<storage,read_write> page_{page}:array<u32>;"
                )?;
            }
            writeln!(
                code,
                "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>) {{let i=id.x;if(i>={count}u) {{return;}}"
            )?;
            for (binding, offset, width) in semantics {
                ensure!(
                    binding.count as usize == count && binding.width == width,
                    "deformed predecessor channel has incompatible rows"
                );
                for span in &binding.spans {
                    let end = span.first + span.count;
                    writeln!(code, "if(i>={}u && i<{end}u) {{", span.first)?;
                    for component in 0..width {
                        writeln!(
                            code,
                            "page_{}[{}u+(i-{}u)*{width}u+{component}u]=source[i*{}u+{}u];",
                            span.page,
                            span.offset,
                            span.first,
                            std::mem::size_of::<DeformedVertex>() / 4,
                            offset + component
                        )?;
                    }
                    code.push_str("}\n");
                }
            }
            code.push_str("}\n");
            let mut types = vec![Some(true)];
            types.extend(pages.iter().map(|_| Some(false)));
            let scatter =
                compute::pipeline_layout(r, &code, "publish evaluated predecessor", &types, "main");
            let mut entries = vec![entry(0, final_output.as_entire_binding())];
            entries.extend(slots.iter().map(|(&page, &slot)| {
                entry(slot, result.pages[&(draw.object, page)].as_entire_binding())
            }));
            let scatter_bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("publish evaluated predecessor"),
                layout: &scatter.get_bind_group_layout(0),
                entries: &entries,
            });
            let reference_entry = result
                .reference
                .as_ref()
                .and_then(|table| {
                    table
                        .references
                        .iter()
                        .find(|reference| reference.object == draw.object)
                });
            result.jobs.push(Job {
                root: root.clone(),
                palette_word: reference_entry
                    .filter(|_| skin.is_some())
                    .map(|reference| reference.palette_word),
                reference_slot: reference_entry.map(|reference| reference.slot),
                reference_copy: reference_entry
                    .map(|reference| {
                        (
                            final_output.clone(),
                            u64::from(reference.vertex_word) * 4,
                            u64::from(reference.count) * DeformedVertex::BYTES,
                        )
                    }),
                native,
                normals,
                timed_displacement: draw.displacement.as_ref().is_some_and(|mesh| mesh.timed),
                displacement: displaced,
                displacement_first,
                source,
                count: count as u32,
                scatter,
                scatter_bind,
            });
        }
        crate::command_finish::Segments::submit(&r.queue, encoder);
        Ok(Some(result))
    }

    pub(crate) fn publish_errors(
        &self,
        r: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
    ) {
        let (Some(pipeline), Some(materials)) = (&self.publish, &self.materials) else {
            return;
        };
        let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("canonical geometry diagnostics"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, materials.shader_errors.as_entire_binding()),
                entry(1, destination.as_entire_binding()),
            ],
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    #[cfg(test)]
    pub(crate) fn area_rebuilds(&self) -> usize {
        self.area_jobs
            .iter()
            .map(|job| job.rebuilds.load(std::sync::atomic::Ordering::Relaxed))
            .sum()
    }

    pub(crate) fn sample(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        request: &vork_time::Request,
    ) -> Result<()> {
        let mut deform_hashes: BTreeMap<usize, blake3::Hash> = BTreeMap::new();
        for job in &self.jobs {
            let mut deform_hash = job
                .reference_slot
                .filter(|slot| self.area_jobs.iter().any(|area| area.slot == *slot))
                .map(|_| blake3::Hasher::new());
            let mut samples = self.animation.samples();
            let mut values = values::sample_storage(&self.nodes);
            let mut worlds: Vec<_> = self.nodes.iter().map(|node| node.world).collect();
            let shifted = if job.root.time_offset == 0. {
                request.clone()
            } else {
                vork_time::Request::Exact(
                    request
                        .exact()?
                        .add(&vork_time::Request::Numeric(job.root.time_offset).exact()?),
                )
            };
            values::sample_pose_inputs(
                &self.nodes,
                &self.assets,
                &self.animation,
                &self.targets,
                &shifted,
                &mut samples,
                &mut values,
                &mut worlds,
            )?;
            if let Some(materials) = &self.materials {
                for (binding, value) in self
                    .animation
                    .material_values(&samples, job.root.time_offset)
                {
                    let upload = if binding.storage.is_some() {
                        let words = programs::sample_words(value, binding);
                        Some((
                            binding.slot as u64 * 4,
                            bytemuck::cast_slice(&words).to_vec(),
                        ))
                    } else if let (animation::Sample::Numeric(value), Some((at, width))) = (
                        value,
                        materials::value_location(binding.slot, binding.parameter),
                    ) {
                        Some((at, bytemuck::cast_slice(&value[..width]).to_vec()))
                    } else {
                        None
                    };
                    if let Some((at, bytes)) = upload {
                        if let Some(hash) = &mut deform_hash {
                            hash.update(&at.to_le_bytes());
                            hash.update(&bytes);
                        }
                        let source = init(
                            &self.device,
                            "canonical material input",
                            &bytes,
                            wgpu::BufferUsages::COPY_SRC,
                        );
                        encoder.copy_buffer_to_buffer(
                            &source,
                            0,
                            &materials.records,
                            at,
                            source.size(),
                        );
                    }
                }
            }
            if job.displacement.is_some() && job.timed_displacement
                && let Some(hash) = &mut deform_hash
            {
                hash.update(&shifted.numeric()?.to_bits().to_le_bytes());
            }
            let displace = |encoder: &mut wgpu::CommandEncoder| -> Result<()> {
                if let Some(displaced) = &job.displacement {
                    if let Some(normals) = &job.normals {
                        normals.encode(encoder);
                    }
                    displaced.encode(
                        &self.device,
                        encoder,
                        self.materials.as_ref().unwrap(),
                        shifted.numeric()?,
                        Mat4::IDENTITY,
                    )?;
                }
                Ok(())
            };
            if job.displacement_first {
                displace(encoder)?;
            }
            if let Some(data) = &job.native {
                if let Some(source) = &job.source {
                    source.encode(encoder);
                }
                let native = data.deform.native.as_ref().unwrap();
                let node = values[native.mesh]
                    .as_ref()
                    .unwrap_or(&self.nodes[native.mesh]);
                let NodeKind::Mesh { morph_weights, .. } = &node.node.kind else {
                    unreachable!()
                };
                let (matrices, weights) = native.palette(&worlds, morph_weights);
                let mut words = passes::deform::header(&data.deform).to_vec();
                let palette_size = matrices.len() as u64 * 64;
                let palette_start = words.len() as u64 * 4;
                for matrix in matrices {
                    words.extend(matrix.to_cols_array());
                }
                words.extend(
                    (0..data.deform.targets).map(|index| weights.get(index).copied().unwrap_or(0.)),
                );
                words.resize(data.params.size() as usize / 4, 0.);
                if let Some(hash) = &mut deform_hash {
                    hash.update(bytemuck::cast_slice(&words));
                }
                let upload = init(
                    &self.device,
                    "canonical predecessor palette upload",
                    bytemuck::cast_slice(&words),
                    wgpu::BufferUsages::COPY_SRC,
                );
                if let (Some(word), Some(table)) = (job.palette_word, &self.reference) {
                    if palette_size > 0 {
                        encoder.copy_buffer_to_buffer(&upload, palette_start, &table.buffer,
                            u64::from(word) * 4, palette_size);
                    }
                }
                encoder.copy_buffer_to_buffer(&upload, 0, &data.params, 0, data.params.size());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &data.bind, &[]);
                    pass.dispatch_workgroups(
                        data.deform.count.div_ceil(constants::DEFORM_GROUP),
                        1,
                        1,
                    );
                }
            }
            if !job.displacement_first {
                displace(encoder)?;
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&job.scatter);
                pass.set_bind_group(0, &job.scatter_bind, &[]);
                pass.dispatch_workgroups(job.count.div_ceil(64), 1, 1);
            }
            if let (Some(table), Some((source, offset, bytes))) =
                (&self.reference, &job.reference_copy)
            {
                encoder.copy_buffer_to_buffer(source, 0, &table.buffer, *offset, *bytes);
            }
            if let (Some(slot), Some(hash)) = (job.reference_slot, deform_hash) {
                deform_hashes.insert(slot, hash.finalize());
            }
        }
        if let Some(table) = &self.reference {
            // The reference headers precede all variable geometry, area CDF
            // and skin data. Refresh their matrices with one ordered buffer copy.
            let mut headers = table.headers.clone();
            let mut linear_frames: BTreeMap<usize, [[u32; 3]; 3]> = BTreeMap::new();
            for group in table.references.chunk_by(|a, b| a.root.time_offset == b.root.time_offset) {
                let request = vork_time::Request::Exact(
                    request
                        .exact()?
                        .add(&vork_time::Request::Numeric(group[0].root.time_offset).exact()?),
                );
                self.collider_frames(&request, |sample| {
                    for reference in group {
                        let frame = sample(&reference.root);
                        if !self.area_jobs.is_empty() && reference.area.is_some() {
                            linear_frames.insert(
                                reference.slot,
                                [
                                    frame.columns[0].map(f32::to_bits),
                                    frame.columns[1].map(f32::to_bits),
                                    frame.columns[2].map(f32::to_bits),
                                ],
                            );
                        }
                        let first = reference.slot * crate::geometry_reference::HEADER_WORDS + 4;
                        headers[first..first + 16].copy_from_slice(bytemuck::cast_slice(std::slice::from_ref(&frame)));
                    }
                })?;
            }
            if !headers.is_empty() {
                let upload = init(
                    &self.device,
                    "canonical collider frame",
                    bytemuck::cast_slice(&headers),
                    wgpu::BufferUsages::COPY_SRC,
                );
                encoder.copy_buffer_to_buffer(&upload, 0, &table.buffer, 0, upload.size());
            }
            if let Some(pipelines) = &self.area_pipelines {
                for area_job in &self.area_jobs {
                    let Some(&linear_bits) = linear_frames.get(&area_job.slot) else { continue };
                    let pose = AreaPose {
                        linear_bits,
                        deform: deform_hashes.get(&area_job.slot).copied(),
                    };
                    let mut last_pose = area_job.last_pose.lock().expect("area pose lock poisoned");
                    if last_pose.as_ref() == Some(&pose) {
                        continue;
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&pipelines.faces);
                        pass.set_bind_group(0, &area_job.bind, &[]);
                        pass.dispatch_workgroups(area_job.area.blocks.min(area_job.max_groups), 1, 1);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&pipelines.blocks);
                        pass.set_bind_group(0, &area_job.bind, &[]);
                        pass.dispatch_workgroups(area_job.area.supers.min(area_job.max_groups), 1, 1);
                    }
                    if area_job.area.supers > 1 {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&pipelines.supers);
                        pass.set_bind_group(0, &area_job.bind, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    *last_pose = Some(pose);
                    #[cfg(test)]
                    area_job.rebuilds.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        Ok(())
    }
}

impl ColliderFrame {
    fn sample(root: &install::MeshRoot, nodes: &values::SampledNodes<'_>, worlds: &[Mat4]) -> crate::geometry_reference::ColliderFrame {
        // Compose sampled local offsets before rounding the translation. The
        // linear part comes from the evaluated pose (including aim and rig).
        let offset = sampled_translation(root, nodes, worlds);
        let world = root.world(worlds);
        let high = offset.as_vec3();
        crate::geometry_reference::ColliderFrame {
            columns: [
                world.x_axis.truncate().to_array(),
                world.y_axis.truncate().to_array(),
                world.z_axis.truncate().to_array(),
                high.to_array(),
            ],
            translation_residual: (offset - high.as_dvec3()).as_vec3().to_array(),
            padding: 0,
        }
    }
}

#[cfg(test)]
include!("../geometry_sampling_unit_tests.rs");
