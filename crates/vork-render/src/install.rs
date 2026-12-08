//! InstalledScene: the immutable GPU scene built once per shot.
use super::*;
use crate::import::bindings::asset_material_slots;
use vork_slang::registry::{FLAG_LIT_HOOK, FLAG_LIT_IGNORES_RGB, FLAG_TERMINAL_LIT};
use vork_slang::registry::{
    OBJECT_ATTRIBUTE_ROW_WORD, OBJECT_HEADER_WORDS, PRIMITIVE_ID_AFFINE, PRIMITIVE_ID_EXPLICIT,
    PRIMITIVE_ID_LOCAL, PRIMITIVE_ID_STRAND,
};

/// The input pointer follows every optional prefix and both dispatch slots.
struct ProgramMaterialWords {
    slots: [u32; 3],
    lit: bool,
    cached: Option<Vec<u32>>,
    optical: Option<[u32; vork_slang::registry::OPTICAL_WORDS]>,
    inputs: Vec<u32>,
}

impl ProgramMaterialWords {
    fn append(&self, table: &mut Vec<u32>) -> u32 {
        if self.lit {
            table.push(self.slots[2]);
        }
        if let Some(surface) = &self.cached {
            table.extend_from_slice(surface);
        }
        if let Some(optical) = &self.optical {
            table.extend_from_slice(optical);
        }
        table.extend_from_slice(&self.slots[..2]);
        let inputs = table.len() as u32;
        table.extend_from_slice(&self.inputs);
        inputs
    }
}

fn attribute_destination_width(
    scene: &Scene,
    material: &str,
    input: &str,
    programs: Option<&programs::Programs>,
) -> Result<u32> {
    match scene.materials[material].implementation() {
        vork_scene::v2::MaterialImplementation::OpenPbr => {
            match vork_scene::OpenPbrParam::find(input).context("OpenPBR attribute input")?.kind {
                vork_scene::OpenPbrKind::Float => Ok(1),
                vork_scene::OpenPbrKind::Color3 => Ok(3),
                _ => anyhow::bail!("attribute requires a numeric destination"),
            }
        }
        vork_scene::v2::MaterialImplementation::Source(_) => {
            let instance = programs::instance(scene, material)?.context("attribute program instance")?;
            let (width, scalar) = programs.and_then(|p| p.attribute_type(&instance, input))
                .context("attribute bindings require Attribute<T> Inputs")?;
            // Imported mesh and splat streams deliver floating-point values.
            ensure!(scalar == vork_slang::AttributeScalar::Float,
                "material {material}: input {input} requires a matching integer column");
            Ok(width)
        }
    }
}

/// Attribute normalized resources to every authored slot, preserving sharing.
pub(crate) fn medium_use_sites(nodes: &[Node], media: &std::collections::BTreeSet<&str>) -> Vec<String> {
    fn visit(nodes: &[Node], parent: &str, media: &std::collections::BTreeSet<&str>, labels: &mut Vec<String>) {
        for (index, node) in nodes.iter().enumerate() {
            let path = format!("{parent}[{index}]");
            let label = format!("{path} ({:?})", node.name);
            let mut slot = |property: String, material: &str| {
                if media.contains(material) {
                    labels.push(format!("{label}.{property} (medium material {material:?})"));
                }
            };
            match &node.kind {
                NodeKind::Mesh { materials, .. } => for (index, material) in materials.iter().enumerate() {
                    slot(format!("materials[{index}]"), material);
                },
                NodeKind::Asset { materials, nodes, .. } => {
                    for (name, material) in materials {
                        slot(format!("materials[{name:?}]"), material);
                    }
                    for (node, overrides) in nodes {
                        for (name, material) in &overrides.materials {
                            slot(format!("nodes[{node:?}].materials[{name:?}]"), material);
                        }
                    }
                }
                NodeKind::Light { medium: Some(material), .. } => slot("medium (world medium)".into(), material),
                _ => {},
            }
            visit(&node.children, &format!("{path}.children"), media, labels);
        }
    }
    let mut labels = Vec::new();
    visit(nodes, "nodes", media, &mut labels);
    labels
}

/// Resolve delivered bindings before choosing providers. Reflection identifies
/// medium stages; native ranges and selected glTF scenes identify uses. This is
/// the single admission decision for effects with no delivery evaluator, not an
/// authored-scene rewrite. Approximate surface/environment providers remain live.
#[derive(Default)]
pub(crate) struct TransportFacts {
    pub bound_materials: std::collections::BTreeSet<String>,
    bound_surface_materials: std::collections::BTreeSet<String>,
    pub material_nodes: std::collections::BTreeMap<String, std::collections::BTreeSet<crate::raster_admission::Placement>>,
    pub computed_meshes: Vec<crate::raster_admission::Placement>,
    pub media: bool,
    /// Bound features raster transport cannot draw, with the node path using each.
    pub raster_reasons: Vec<(crate::raster_admission::BoundEffect, crate::raster_admission::Placement)>,
    pub hair: bool,
    pub finite_media: std::collections::BTreeSet<String>,
    pub computed_carriers: bool,
}

pub(crate) fn admit_delivery_effects(r:&Renderer,scene:&Scene,base:&Path,allow_media:bool)->Result<(std::collections::BTreeMap<String,programs::Stages>, TransportFacts)> {
    let stages=programs::mesh_stages(r,scene,base)?;
    let mut hair_materials=std::collections::BTreeSet::new();
    let abi=programs::abi();
    let compiler=vork_slang::Compiler::discover();
    let animated=materials::animated_inputs(scene)?;
    // Compile every surface source variant once, in parallel, before the
    // serial admission loop below consumes the results. Retain them directly:
    // cache persistence can be disabled or refused, so prewarming alone would
    // compile twice in that case.
    let mut sources=std::collections::BTreeMap::new();
    for (name,stage) in &stages {
        let material=&scene.materials[name];
        if !stage.surface || material.implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {continue;}
        let source = programs::SurfaceSource::material(material);
        if let std::collections::btree_map::Entry::Vacant(entry) = sources.entry(source) {
            let text = entry.key().source(scene, base)?;
            let compiler = entry.key().compiler(scene, &compiler)?;
            entry.insert((text, compiler));
        }
    }
    let unique:Vec<_>=sources.values().collect();
    let compiled=programs::parallel_map(&unique,|((source,origin),compiler)| programs::compile(r,compiler,&abi,source,origin))?;
    let compiled:std::collections::BTreeMap<_,_>=sources.keys().zip(compiled).collect();
    for (name,stage) in &stages {
        let material=&scene.materials[name];
        if !stage.surface || material.implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {continue;}
        let program = &compiled[&programs::SurfaceSource::material(material)];
        if !program.capabilities.hair {continue;}
        let values=programs::input_values(material)?;
        let dynamic=animated.get(name).cloned().unwrap_or_default();
        let words=program.inputs.effect_words(&values,&dynamic)?;
        // Hair is a closure type; only its bound scattering effect needs a path owner.
        if program.effect_probe()?.capabilities(&words).physical_hair {hair_materials.insert(name.clone());}
    }
    let facts = bound_effects(scene, base, &stages, allow_media, &hair_materials)?;
    Ok((stages,facts))
}

/// Source admission and installation use the same stage and binding decision.
/// Closed-mesh topology can be checked without compiling a surface kernel.
pub(crate) fn admit_stage_effects(scene:&Scene,base:&Path,stages:&std::collections::BTreeMap<String,programs::Stages>)->Result<()> {
    if scene.render.settings.approximate_path_looks && !scene.render.settings.integrator.is_path() { return Ok(()); }
    if !stages.values().any(|stage| stage.medium && stage.surface) { return Ok(()); }
    bound_effects(scene, base, stages, true, &Default::default()).map(|_| ())
}

pub(crate) fn native_material_slots(geometry: &vork_scene::v2::Geometry) -> std::collections::BTreeSet<usize> {
    if geometry.material_ranges.is_empty() { return [0].into_iter().collect(); }
    geometry.material_ranges.iter().filter(|range| range.count > 0)
        .map(|range| range.material_index as usize).collect()
}

#[test]
fn inherited_camera_visibility_names_every_restricting_placement() -> Result<()> {
    let mut document = serde_json::json!({
        "version": 2,
        "render": {"settings": {"integrator": "path"}},
        "nodes": [
            {"type": "camera", "name": "cam"},
            {"type": "node", "name": "parent", "visible_camera": false, "children": [
                {"type": "node", "name": "middle", "children": [
                    {"type": "mesh", "name": "carrier", "geometry": {"std": "sphere"},
                     "materials": ["fog"]}
                ]}
            ]}
        ],
        "materials": {"fog": {"program": "std/height_fog"}}
    });
    let stages = [("fog".to_owned(), programs::Stages { medium: true, ..Default::default() })].into();
    let carrier_address = "nodes[1].children[0].children[0]";
    for hidden in [true, false] {
        document["nodes"][1]["children"][0]["children"][0]["visible_camera"] = (!hidden).into();
        let scene = crate::test_scene(document.clone(), Path::new("."))?;
        let notices = crate::warnings::Collector::quiet();
        let _scope = notices.enter();
        bound_effects(&scene, Path::new("."), &stages, true, &Default::default())?;
        let warnings = notices.snapshot();
        let [warning] = warnings.as_slice() else { bail!("expected one carrier warning, got {warnings:?}"); };
        assert_eq!(warning.code, "medium_hidden_from_camera");
        assert_eq!(warning.requested["address"], carrier_address);
        let mut restrictions = vec![serde_json::json!({"node": "`parent`", "address": "nodes[1]"})];
        if hidden {
            restrictions.push(serde_json::json!({"node": "`parent/middle/carrier`", "address": carrier_address}));
            assert!(warning.dropped.contains(&format!("and `parent/middle/carrier` ({carrier_address})")));
        }
        assert_eq!(warning.requested["restrictions"], serde_json::json!(restrictions));
        assert!(warning.dropped.contains("Enable visible_camera on `parent` (nodes[1])"));
    }
    Ok(())
}

fn bound_effects(scene:&Scene,base:&Path,stages:&std::collections::BTreeMap<String,programs::Stages>,allow_media:bool,hair_materials:&std::collections::BTreeSet<String>)->Result<TransportFacts> {
    let mut refused=std::collections::BTreeSet::new();
    let mut environments=Vec::new();
    let mut documents=std::collections::HashMap::new();
    let mut facts=TransportFacts::default();
    fn visit(nodes:&[Node],scene:&Scene,base:&Path,stages:&std::collections::BTreeMap<String,programs::Stages>,
        documents:&mut std::collections::HashMap<PathBuf,gltf::Document>,environments:&mut Vec<String>,refused:&mut std::collections::BTreeSet<String>,next:&mut usize,allow_media:bool,facts:&mut TransportFacts,hair_materials:&std::collections::BTreeSet<String>,parent:&str,parent_address:&str,
        inherited_visibility:u32,camera_restrictions:&mut Vec<crate::raster_admission::Placement>)->Result<()> {
        for (sibling, node) in nodes.iter().enumerate() {
            let index=*next;*next+=1;
            let label=format!("node {index} ({:?})",node.name);
            let path=crate::raster_admission::node_path(parent,node);
            let address=crate::raster_admission::node_address(parent_address,sibling);
            let object=crate::raster_admission::Placement::new(parent,address.clone(),node,&scene.origins);
            let local_visibility = crate::lights::object_visibility_mask(&node.visibility);
            let effective_visibility = inherited_visibility & local_visibility;
            let hides_camera = local_visibility & crate::constants::RAY_CAMERA == 0;
            if hides_camera {
                camera_restrictions.push(object.clone());
            }
            let mut medium=|slot:String,name:&str| {
                facts.bound_materials.insert(name.to_owned());
                if stages.get(name).is_some_and(|stage| stage.surface) {
                    facts.bound_surface_materials.insert(name.to_owned());
                }
                if scene.render.settings.approximate_path_looks {
                    facts.material_nodes.entry(name.to_owned()).or_default().insert(object.clone());
                }
                if hair_materials.contains(name) {
                    facts.hair = true;
                    facts.raster_reasons.push((crate::raster_admission::BoundEffect::PhysicalHair, object.clone()));
                }
                let carrier = stages.get(name).is_some_and(|stage| stage.medium);
                if carrier {
                    if effective_visibility & crate::constants::RAY_VOLUME != 0
                        && !stages[name].surface && scene.render.settings.integrator.is_path()
                        && effective_visibility & crate::constants::RAY_CAMERA == 0
                    {
                        let node = object.label();
                        let restrictions = camera_restrictions.iter().map(|placement| {
                            serde_json::json!({"node": placement.label(), "address": placement.address})
                        }).collect::<Vec<_>>();
                        let edits = camera_restrictions.iter().map(|placement| {
                            format!("{} ({})", placement.label(), placement.address)
                        }).collect::<Vec<_>>().join(" and ");
                        crate::warnings::dropped(
                            "medium_hidden_from_camera",
                            serde_json::json!({"node": node, "address": object.address,
                                "visible_camera": false, "restrictions": restrictions}),
                            format!("{node}: camera rays skip medium {name:?}. Enable visible_camera on {edits} to let its medium affect camera rays."),
                        );
                    }
                    facts.media = true;
                    facts.raster_reasons.push((crate::raster_admission::BoundEffect::ParticipatingMedia, object.clone()));
                    facts.finite_media.insert(name.to_owned());
                    if !allow_media {
                        refused.insert(format!("{label}.{slot}: participating media are unavailable in delivery (material {name:?}); bake the medium into an image plate and composite it, or render the volume externally"));
                    }
                }
                carrier
            };
            match &node.kind {
                NodeKind::Mesh {geometry,instances,..} => {
                    let geometry=&scene.geometry[geometry];
                    let bindings=MaterialBindings::compile(scene,node,None,stages)?;
                    if scene.render.settings.integrator.probe_volume().is_some() && computed_geometry::dynamic(scene, geometry) {
                        facts.computed_meshes.push(object.clone());
                    }
                    let mut computed_carrier = false;
                    for slot in native_material_slots(geometry) {
                        if let Some(name) = bindings.source.select(Some(slot)) {
                            if stages.get(name).is_some_and(|stage| stage.medium && stage.surface)
                                && !scene.render.settings.approximate_path_looks {
                                ensure!(matches!(geometry.topology, vork_scene::Topology::Triangles),
                                    "{label}: material {name} needs a closed triangle mesh for its interior medium");
                            }
                            computed_carrier |= medium(format!("materials[{slot}]"), name)
                                && instances.as_ref().is_some_and(|instances| instances.count.is_some());
                        }
                    }
                    facts.computed_carriers |= computed_carrier;
                    facts.media |= matches!(geometry.topology,vork_scene::v2::Topology::Volume);
                    if !allow_media && matches!(geometry.topology,vork_scene::v2::Topology::Volume) {
                        refused.insert(format!("{label}: participating media are unavailable in delivery (grid volume); render the volume externally and composite an image plate"));
                    }
                }
                NodeKind::Asset {file,materials,..} if crate::splats::is_file(file) => {
                    if let Some(name) = splat_material(materials)? {medium("materials".into(), &name);}
                }
                NodeKind::Asset {file,materials,nodes} if !materials.is_empty() || nodes.values().any(|n| !n.materials.is_empty()) => {
                    let path=base.join(file);
                    if !documents.contains_key(&path) {
                        let files = scene.export_snapshot.as_ref().map(|_| crate::asset_revision::SourceFiles::for_scene(scene));
                        let gltf = crate::import::open_for_install(&path, files.as_ref(), false)
                            .with_context(||format!("read installed material bindings from {}",path.display()))?;
                        documents.insert(path.clone(), gltf.document);
                    }
                    let doc=&documents[&path];
                    let bindings=MaterialBindings::compile(scene,node,Some(doc),stages)?;
                    let selected = import::SelectedNodes::new(doc)?;
                    for slot in imported_material_slots(doc, &selected, &bindings.source.node_slots) {
                        if let Some(name)=bindings.source.select(slot) {medium(format!("materials[{slot:?}]"),name);}
                    }
                }
                NodeKind::Light {shape:vork_scene::LightShape::Environment,medium,..} => {
                    facts.bound_materials.extend(medium.iter().cloned());
                    facts.media |= medium.is_some();
                    // A world medium has no shared surface/boundary callback.
                    environments.push(label.clone());
                    if let Some(name)=medium.as_ref().filter(|_|!allow_media) {
                        refused.insert(format!("{label}.medium: participating media are unavailable in delivery (world material {name:?}); bake the medium into an image plate and composite it, or render the medium externally"));
                    }
                }
                _=>{}
            }
            visit(&node.children,scene,base,stages,documents,environments,refused,next,allow_media,facts,hair_materials,&path,&address,effective_visibility,camera_restrictions)?;
            if hides_camera {
                camera_restrictions.pop();
            }
        }
        Ok(())
    }
    visit(&scene.nodes,scene,base,stages,&mut documents,&mut environments,&mut refused,&mut 0,allow_media,&mut facts,hair_materials,"","",crate::constants::RAY_VISIBILITY_ALL,&mut Vec::new())?;
    if let Some(first)=environments.first() {
        for extra in &environments[1..] {
            refused.insert(format!("{extra}: additional environment lights are unavailable; combine its contribution with {first} in one environment program or precomposite the environment maps"));
        }
    }
    ensure!(refused.is_empty(),"unsupported effects:\n{}",refused.into_iter().collect::<Vec<_>>().join("\n"));
    Ok(facts)
}

/// Authored material names bound to a mesh's material slots (glTF material
/// indices or native geometry groups); unbound imported slots keep glTF materials.
struct MaterialBindings {
    source: import::bindings::MaterialSlots,
    /// Program instances of the bound non-OpenPBR materials.
    programs: std::collections::BTreeMap<String, std::sync::Arc<programs::Instance>>,
}
pub(crate) fn splat_material(materials: &std::collections::BTreeMap<String, String>) -> Result<Option<String>> {
    let (mut slots, _) = asset_material_slots(materials, None, 1, false)?;
    Ok(slots.pop().flatten())
}

impl MaterialBindings {
    fn compile(input: &Scene, source: &Node, doc: Option<&gltf::Document>, stages: &std::collections::BTreeMap<String, programs::Stages>) -> Result<Self> {
        let source = import::bindings::MaterialSlots::new(&source.kind, doc)?;
        let mut programs = std::collections::BTreeMap::new();
        for name in source.slots.iter().flatten().chain(source.default.iter()) {
            if stages.get(name).is_none_or(|s| s.surface)
                && !programs.contains_key(name)
                && let Some(program) = programs::instance(input, name)?
            {
                programs.insert(name.clone(), std::sync::Arc::new(program));
            }
        }
        Ok(Self { source, programs })
    }
}

#[derive(Clone)]
pub(crate) struct ImplicitField {
    pub source: String,
    pub statuses: Vec<(String, wgpu::Buffer, u64)>,
    pub dims: [u32;3],
    pub acceleration: std::sync::Arc<crate::implicit_acceleration::Acceleration>,
    pub spans: Vec<(wgpu::Buffer, buffers::AttributeSpan)>,
}
#[derive(Clone)]
pub(crate) struct Draw {
    pub(crate) curves: Option<std::sync::Arc<crate::curves::CurveAcceleration>>,
    pub(crate) curve_attribute_stride: u32,
    pub(crate) procedural_points: Option<std::sync::Arc<crate::procedural_points::Geometry>>,
    /// Raster indices are pulled from a shared sphere; the CPU mesh can be released.
    pub(crate) pulled_points: bool,
    /// An authored point installed as a unit shape with one transform per row.
    pub(crate) point_placement: Option<vork_scene::v2::PointShape>,
    pub(crate) implicit: Option<ImplicitField>,
    pub(crate) sort_order: usize,
    pub(crate) vertices: wgpu::Buffer,
    pub(crate) attributes: wgpu::Buffer,
    pub(crate) layout: crate::geometry::VertexLayout,
    /// Bit n: the geometry has TEXCOORD_n (material taps may read only those).
    pub(crate) uv_sets: u8,
    pub(crate) exit_geometry: Option<std::sync::Arc<crate::geometry::Geometry>>,
    pub(crate) exit_bvh: Option<wgpu::Buffer>,
    pub(crate) indices: wgpu::Buffer,
    /// Immutable topology for validated BLAS refits; shared across frame slots.
    pub(crate) refit_indices: Option<wgpu::Buffer>,
    /// Shared static page; evaluated-layout and compute geometry own their buffers.
    pub(crate) geometry_page: Option<usize>,
    pub(crate) triangle_source: Option<blake3::Hash>,
    pub(crate) vertex_offset: u64,
    pub(crate) index_offset: u64,
    pub(crate) count: u32,
    /// Vertices addressed by this draw's indices (ray BLAS input range).
    pub(crate) vertex_count: u32,
    /// BLAS triangles that must be visited as nonopaque ray candidates.
    pub(crate) ray_nonopaque: bool,
    /// Both UV sets and vertex alpha per index for compact candidate coverage.
    /// Released once install has built the ray table.
    pub(crate) ray_corners: Option<std::sync::Arc<Vec<[f32; 5]>>>,
    pub(crate) material: usize,
    pub(crate) material_slot: Option<usize>,
    pub(crate) object: u32,
    pub(crate) instances: std::ops::Range<u32>,
    pub(crate) sort_stride: usize,
    pub(crate) local: Mat4,
    pub(crate) gltf_node: (usize, String),
    pub(crate) gltf_path: import::NodePath,
    pub(crate) primitive_start: u32,
    pub(crate) center: Vec3,
    pub(crate) bounds: (Vec3, Vec3),
    pub(crate) generated_bounds: (Vec3, Vec3),
    pub(crate) computed: bool,
    pub(crate) deform: Option<Deform>,
    pub(crate) displacement: Option<std::sync::Arc<displacement::Mesh>>,
    pub(crate) final_stage: Option<crate::geometry_chain::Kind>,
    /// Matching complete evaluation inputs may share a frame-private range.
    pub(crate) displacement_leader: Option<usize>,
}
impl Draw {
    pub(crate) fn rasterized(&self) -> bool {self.count>0 || self.computed}
    pub(crate) fn evaluated(&self) -> bool {self.computed || self.deform.is_some() || self.displacement.is_some()}
    pub(crate) fn evaluation_leader(&self) -> Option<usize> {
        self.displacement_leader.or_else(|| self.deform.as_ref().map(|d| d.leader))
    }
    pub(crate) fn bound_words(&self) -> [u32; OBJECT_ATTRIBUTE_ROW_WORD] {
        let (minimum, maximum) = self.generated_bounds;
        let extent = maximum - minimum;
        let (lo, hi) = if self.procedural_points.is_some() { self.generated_bounds } else { self.bounds };
        let bounded = !self.evaluated() && lo.is_finite() && hi.is_finite();
        [minimum.x, minimum.y, minimum.z, extent.x, extent.y, extent.z,
            lo.x, lo.y, lo.z, hi.x, hi.y, hi.z, if bounded { 1. } else { 0. }].map(f32::to_bits)
    }
    pub(crate) fn attribute_offset(&self) -> u64 {
        self.vertex_offset / self.layout.vertex_stride() * self.layout.attribute_stride()
    }
}
#[derive(Clone)]
pub(crate) struct EvalNode {
    pub(crate) camera: Option<crate::camera_program::State>,
    pub(crate) node: Node,
    pub(crate) parent: Option<usize>,
    pub(crate) world: Mat4,
    pub(crate) dynamic: bool,
    pub(crate) embedded: Option<(usize, usize, usize, Option<f32>)>,
}
#[derive(Clone)]
pub(crate) struct MeshRoot {
    pub(crate) node: usize,
    /// Instanced subtree frame and flattened placement row (outer row × child count + child row).
    pub(crate) subtree_placement: Option<(usize, u32)>,
    pub(crate) local: Mat4,
    pub(crate) time_offset: f32,
    pub(crate) instance_index: Option<u32>,
    pub(crate) imported_visibility: u32,
    pub(crate) imported_pose: Option<(usize, usize)>,
    /// Closure proof for the owning solid, carried with the root through draw grouping.
    pub(crate) closed_solid: bool,
}
impl MeshRoot {
    pub(crate) fn time_offset_key(&self) -> u32 {
        if self.time_offset == 0. { 0 } else { self.time_offset.to_bits() }
    }
    /// Placed by the same node, local transform and time offset as `other`.
    pub(crate) fn same_placement(&self, other: &Self) -> bool {
        self.node == other.node && self.frame() == other.frame() && self.local == other.local && self.time_offset == other.time_offset
    }
    pub(crate) fn frame(&self) -> usize {
        self.subtree_placement.map_or(self.node, |(frame, _)| frame)
    }
    pub(crate) fn placement_index(&self) -> Option<u32> {
        self.subtree_placement.map(|(_, index)| index).or(self.instance_index)
    }
    pub(crate) fn world(&self, worlds: &[Mat4]) -> Mat4 {
        worlds[self.frame()] * self.local
    }
}

/// Keep the inputs and storage needed by the simulation consumer. Publication
/// also needs frame passes that write its drawn outputs. If compute depends on
/// drawn geometry, retain the world so object identities and sampling stay intact.
pub(crate) fn simulation_outputs(scene: Scene, base: &std::path::Path, state_reads: Option<&std::collections::BTreeSet<String>>) -> Result<Scene> {
    use std::collections::BTreeSet;
    use vork_scene::v2::{ComputeSchedule, Topology};

    let Some(sim) = &scene.simulation else { return Ok(scene) };
    let state_only = state_reads.is_some();
    let frame_pass = |program: &vork_scene::v2::Program| program.is_compute() && program.schedule == Some(ComputeSchedule::Frame);
    let relevant = |program: &vork_scene::v2::Program| !state_only || !frame_pass(program);
    // A source that cannot be read here is judged at compile time, on the whole scene.
    let reads_drawn = !sim.solvers.is_empty()
        || scene.compute_materials().any(|(_, material, program)|
            relevant(program) && crate::geometry_reference::targets(material).next().is_some())
        || scene.programs.iter().filter(|(_, program)| program.is_compute() && relevant(program)).any(|(name, program)|
            programs::program_source(base, name, program).map_or(true, |(text, _)| crate::rt::source_may_trace(&text)));
    if reads_drawn {
        return Ok(scene);
    }

    let written = |name: &String| scene.take_destinations().contains(name) || scene.compute_writes_buffer(name, relevant);
    let receives = scene.geometry.values().any(|g| g.tile_grid.is_some() || g.take.is_some() || g.output.is_some()
        || g.status.is_some() || g.count.is_some() || matches!(g.topology, Topology::Volume | Topology::Implicit)
        || g.attributes.values().chain(&g.indices).chain(&g.widths).chain(&g.ids).chain(&g.curve_vertex_counts)
            .chain(g.morphs.values().flat_map(|m| std::iter::once(&m.POSITION).chain(&m.NORMAL))).any(written));
    let mut places = false;
    if !state_only {
        scene.visit_space_nodes(|node, _| {
            if let NodeKind::Mesh { instances: Some(instances), .. } = &node.kind {
                places |= instances.take.is_some() || instances.count.is_some()
                    || instances.attributes.values().chain(&instances.ids).any(written);
            }
        });
    }
    let sim_inputs: BTreeSet<_> = crate::take_playback::simulation_bindings(&scene).collect();
    let reads_instance_take = scene.instance_takes().any(|(_, instances)|
        instances.take_destinations().any(|name|
            sim_inputs.contains(name) || state_reads.is_some_and(|reads| reads.contains(name))));
    if receives || places || reads_instance_take {
        return Ok(scene);
    }
    let frame: BTreeSet<_> = scene.programs.iter()
        .filter(|(_, program)| frame_pass(program))
        .map(|(name, _)| name.clone()).collect();
    let kept: BTreeSet<_> = scene.compute_materials()
        .filter(|(_, _, program)| !frame_pass(program))
        .map(|(name, _, _)| name.clone()).collect();
    let mut reduced = scene;
    let fields = reduced.fields_mut();
    fields.nodes = vec![serde_json::from_value(serde_json::json!({"type": "camera"}))?];
    fields.materials.retain(|name, _| kept.contains(name));
    fields.programs.retain(|name, _| !frame.contains(name));
    fields.images.retain(|_, image| image.render.is_none());
    fields.composition = None;
    fields.propagation = None;
    // Selectors named dropped nodes; the one camera left is the default.
    fields.render.camera = None;
    fields.render.root = None;
    // Weight tracks can only target a later named layer. Follow them back
    // from the retained material tracks, preserving each source layer's span.
    let mut layers = BTreeSet::new();
    let mut animation = Vec::new();
    for mut layer in std::mem::take(&mut fields.animation).into_iter().rev() {
        if layer.retain_tracks(|track| match track.path.as_slice() {
            [table, material, ..] if table == "materials" => kept.contains(material),
            [table, layer, property] if table == "animation" && property == "weight" => layers.contains(layer),
            _ => false,
        })? {
            layers.extend(layer.name.iter().cloned());
            animation.push(layer);
        }
    }
    animation.reverse();
    fields.animation = animation;
    Ok(reduced)
}

/// Structural choices fixed for one install, independent of other installs.
pub struct InstallOptions {
    /// Library program whose setup configuration is being prepared.
    pub(crate) preparation_program: Option<String>,
    pub(crate) opened: crate::footage::Opened,
    pub(crate) previous_resources: Option<StaticResources>,
    /// Host loops that need raster transport refuse a path request before allocating path views.
    pub(crate) raster_only: bool,
    /// The publication consumer reads compute outputs without rendering a view.
    pub(crate) simulation_outputs_only: bool,
    /// Asked-for state buffers keep their producers during the output install.
    pub(crate) simulation_state_reads: Option<std::collections::BTreeSet<String>>,
    pub(crate) request_denoise: bool,
    /// Initial requested scene time in seconds, used for pose and camera initialization.
    pub initial_time: vork_time::Request,
    pub(crate) diagnose_camera: bool,
    pub(crate) keep_camera_diagnostics: bool,
    /// Render requests diagnose sealed glass using their own camera and time.
    pub(crate) defer_sealed_glass: bool,
    pub(crate) suppress_camera_cuts: bool,
    /// Per-install render settings; None uses the scene's render settings.
    pub render: Option<vork_scene::Render>,
    /// CPU planes frames may read back. The graph prunes readback, and its
    /// pixel buffer, when nothing is read; frames may request only these planes.
    pub readback: crate::ReadbackOutputs,
    /// Internal delivery intent; library installs retain GPU colour by default.
    pub(crate) gpu_color: bool,
    /// The display the view's result is encoded for: the render call's `output.display`. A world inside a
    /// canvas keeps the default, sRGB: it renders for the canvas, whose encoding that is.
    pub(crate) display: crate::output_device::Target,
    /// The view also keeps its result floating point (dithered, unquantized and unclamped) in the frame's
    /// staging planes: a world inside a canvas hands the canvas that picture.
    pub(crate) view_picture: bool,
    /// Initial frame storage; collection can request growth through `FrameRedo`.
    pub reservations: crate::Reservations,
    /// The pictures of the scene's canvas nodes, by image name, split from the scene before it installs.
    pub(crate) canvases: std::collections::BTreeMap<String, crate::canvas_world::Picture>,
    pub(crate) variants: pipelines::VariantCompile,
    /// Buffer words solver admission checked, uploaded for those buffers.
    pub(crate) admitted: programs::solvers::Admitted,
    #[cfg(test)]
    pub(crate) test_msaa4: bool,
    #[cfg(test)]
    pub(crate) test_standalone_controls: bool,
    /// Internal transport fixtures only; delivery drivers retain release admission.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_participating_media: bool,
    /// Scattering continuation budget for analytic path-medium fixtures.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_volume_bounces: u32,
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_convex_media: bool,
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_force_general_media: bool,
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_convex_work_limit: Option<u32>,
    /// Qualification-only cap; absent from scene content and release policy.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_medium_batch_rows: Option<u32>,
}
impl InstallOptions {
    /// Match a one-frame shot: no later frame can use a background variant.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-support"))]
    pub fn single_frame_for_test() -> Self {
        Self { variants: pipelines::VariantCompile::delivery(true), ..Self::default() }
    }

    /// Raster coverage samples, independent of the exposure sample budget.
    pub(crate) fn raster_samples(&self, render: &vork_scene::Render) -> u32 {
        let msaa = matches!(render.settings.integrator.aa(), vork_scene::Antialiasing::Msaa4);
        #[cfg(test)]
        let msaa = msaa || self.test_msaa4;
        if msaa { constants::RASTER_MSAA_SAMPLES } else { 1 }
    }
}

impl Default for InstallOptions {
    fn default() -> Self {
        Self {
            preparation_program: None,
            opened: Default::default(),
            previous_resources: None,
            raster_only: false,
            simulation_outputs_only: false,
            simulation_state_reads: None,
            request_denoise: false,
            initial_time: vork_time::Request::Numeric(0.),
            diagnose_camera: false,
            keep_camera_diagnostics: false,
            defer_sealed_glass: false,
            suppress_camera_cuts: false,
            render: None,
            readback: crate::ReadbackOutputs {
                float: crate::FloatOutputs::ALL,
                ..crate::ReadbackOutputs::ALL
            },
            gpu_color: true,
            display: Default::default(),
            view_picture: false,
            reservations: Default::default(),
            canvases: Default::default(),
            variants: Default::default(),
            admitted: Default::default(),
            #[cfg(test)]
            test_msaa4: false,
            #[cfg(test)]
            test_standalone_controls: false,
            #[cfg(any(test, feature = "test-support"))]
            test_participating_media: cfg!(test),
            #[cfg(any(test, feature = "test-support"))]
            test_volume_bounces: 0,
            #[cfg(any(test, feature = "test-support"))]
            test_convex_media: false,
            #[cfg(any(test, feature = "test-support"))]
            test_force_general_media: false,
            #[cfg(any(test, feature = "test-support"))]
            test_convex_work_limit: None,
            #[cfg(any(test, feature = "test-support"))]
            test_medium_batch_rows: None,
        }
    }
}
pub(crate) struct MaterialBufferCopy {
    pub name: String,
    pub source: wgpu::Buffer,
    pub source_bytes: u64,
    pub destination_bytes: u64,
    pub size_bytes: u64,
}


pub struct InstalledScene {
    /// Evaluated index of the request-owned camera, before imported nodes.
    pub(crate) session_view: Option<usize>,
    pub(crate) take_instances: Option<crate::take_capture::RigidCapture>,
    pub(crate) take_indices: std::collections::BTreeMap<String, std::sync::Arc<Vec<u32>>>,
    pub(crate) pinned_variants: bool,
    pub(crate) ray_history: Option<Box<crate::frame::RayHistory>>,
    pub(crate) initial_pose_time: vork_time::Request,
    /// A nested world may submit while its parent holds the device path pool.
    pub(crate) nested_world: bool,
    pub(crate) warnings: crate::warnings::Notices,
    pub(crate) opened: crate::footage::Opened,
    pub(crate) static_resources: StaticResources,
    pub(crate) editable_camera_poses: Vec<bool>,
    pub(crate) edit_animated_inputs: std::collections::BTreeMap<String, std::collections::BTreeSet<String>>,
    pub(crate) first_program_material: Option<String>,
    pub(crate) authored_normal_warnings: std::sync::Arc<crate::frame::AuthoredNormalWarnings>,
    pub(crate) editable_bindings: std::collections::BTreeMap<String, (usize, materials::BindingSignature, bool, usize)>,
    pub(crate) compiler_inputs: Option<std::sync::Arc<std::sync::Mutex<vork_slang::InstalledInputs>>>,
    pub(crate) geometry_stages: Vec<crate::geometry_chain::Kind>,
    pub(crate) has_subsurface: bool,
    camera_emission_only: bool,
    pub(crate) has_catchers: bool,
    pub(crate) footage: std::collections::BTreeMap<String, crate::footage::Installed>,
    pub(crate) file_images: std::collections::BTreeMap<String, wgpu::TextureView>,
    pub(crate) reservations: crate::Reservations,
    pub(crate) sampling: crate::sampling::Parameters,
    /// Shared exposure error word, protected by the normal submission lock.
    pub(crate) displacement: Option<displacement::Pipeline>,
    pub(crate) shadows: crate::residency::Cache<crate::shadows::Persistent>,
    /// Colour history shared by every frame slot for `integrator.aa(): temporal`.
    pub(crate) compute: Option<compute::Compute>,
    pub(crate) dense: Option<crate::dense::Dense>,
    pub(crate) computed_geometry: Vec<Option<crate::computed_geometry::Mesh>>,
    pub(crate) compositor: std::collections::HashMap<String, compositor::Program>,
    pub(crate) image_order: Vec<String>,
    /// Installed provider choices in image_order, independent of the main view.
    pub(crate) image_settings: Vec<vork_scene::v2::Settings>,
    pub(crate) main_outputs: compositor::Dependencies,
    pub(crate) main_subset: Option<crate::render_images::Subset>,
    pub(crate) capture_controls: bool,
    /// CPU planes this install may read back.
    pub(crate) readback: crate::ReadbackOutputs,
    pub(crate) animation: std::sync::Arc<animation::Plan>,
    pub(crate) pipelines: std::sync::Arc<CachedPipelines>,
    pub(crate) plan: crate::plan::ScenePlan,
    pub(crate) graph: crate::graph::Graph,
    pub(crate) transients: crate::graph::Transients,
    pub(crate) path: Option<crate::passes::path::Pipeline>,
    pub(crate) reflections: Option<pipelines::Drawn<wgpu::ComputePipeline>>,
    /// Decoupled shading kernels and the camera's draw table.
    pub(crate) decoupled: Option<crate::passes::decoupled::Install>,
    pub(crate) software_geometry: Option<crate::passes::decoupled::RasterGeometry>,
    pub(crate) gi: Option<pipelines::Drawn<wgpu::ComputePipeline>>,
    pub(crate) gi_budget: [crate::raster_budget::Budget; 2],
    pub(crate) reflection_budget: crate::raster_budget::Budget,
    /// The irradiance volume when the scene enables probes.
    pub(crate) probes: Option<crate::probes::Volume>,
    pub(crate) fibre: Option<crate::fibre_transport::Persistent>,
    pub(crate) geometry_pipelines:
        std::collections::HashMap<pipelines::GeometryKey, wgpu::RenderPipeline>,
    pub(crate) vertex_defaults: wgpu::Buffer,
    /// One zero camera-instance word per object: a draw reads its direct instance ID.
    pub(crate) direct_instances: wgpu::Buffer,
    pub(crate) environment: environment::Environment,
    pub(crate) scattering_fits: wgpu::TextureView,
    pub(crate) spectral: bool,
    pub(crate) dispersion_only: bool,
    pub(crate) photon_bounds: Option<[f32; 4]>,
    pub(crate) propagation_base: u32,
    pub(crate) shared_connection_visibility: bool,
    pub(crate) full_coverage_masks: u32,
    pub(crate) curve_projection: std::collections::HashMap<usize,crate::curves::ProjectionGeometry>,
    pub(crate) curve_sides: std::collections::HashMap<String,usize>,
    pub(crate) camera_views: std::collections::BTreeMap<String,Vec<[u32;2]>>,
    pub(crate) camera_exterior: bool,
    /// Descriptors in each live staged path's initial interior row
    /// (passes::path::Occupancy::interior_row), and the most solids one path
    /// can retain at once (interior_bound). Collection widens the row toward
    /// the bound through Reservations::path_interior_row.
    pub(crate) path_interior_row: u32,
    pub(crate) path_interior_bound: u32,
    pub(crate) film_radius: Option<f32>,
    pub(crate) camera_solids: Vec<crate::passes::path::PathSolid>,
    pub(crate) camera_obstructions: crate::mesh_obstruction::Obstructions,
    pub(crate) camera_programs: Vec<crate::camera_program::Instance>,
    pub(crate) surface_dependencies: Vec<vork_slang::ProgramDependencies>,
    pub(crate) links: lights::links::Links,
    pub(crate) medium_base: u32,
    pub(crate) medium_edit: Option<medium::EditLayout>,
    pub(crate) medium_vacuum: Vec<medium::VacuumCertificate>,
    /// Environment program input words: the first program words after the records.
    pub(crate) environment_base: u32,
    pub(crate) has_media: bool,
    pub(crate) has_interior_media: bool,
    pub(crate) mesh_source_lighting: bool,
    pub(crate) medium_certified_times: Option<[f32;2]>,
    pub(crate) emitter_profiles: std::collections::HashMap<usize,u32>,
    pub(crate) assets: Vec<Asset>,
    pub(crate) scene: Scene,
    pub(crate) render: vork_scene::Render,
    pub(crate) nodes: Vec<EvalNode>,
    pub(crate) targets: crate::targets::Plan,
    pub(crate) dynamic_objects: Vec<usize>,
    pub(crate) instance_poses: OnceLock<Option<crate::instance_poses::Plan>>,
    pub(crate) roots: Vec<MeshRoot>,
    pub(crate) transmission_nodes: std::sync::Arc<crate::frame::TransmissionNodes>,
    pub(crate) object_ids: std::sync::Arc<serde_json::Value>,
    pub(crate) camera: usize,
    pub(crate) light_plan: LightPlan,
    pub(crate) pane_suns: Vec<usize>,
    /// Material records read by the published sealed-light and sealed-glass proofs.
    pub(crate) sealed_materials: std::collections::BTreeSet<usize>,
    pub(crate) sealed_glass: Vec<crate::mesh_obstruction::SealedReceiver>,
    pub(crate) draws: Vec<Draw>,
    pub(crate) implicit_fields: Vec<ImplicitField>,
    /// Static acceleration structures when the scene chooses a ray technique.
    pub(crate) rays: Option<crate::rt::Rays>,
    pub(crate) draw_groups: Vec<std::ops::Range<usize>>,
    pub(crate) materials: Vec<Material>,
    pub(crate) surface_bucket_count: u32,
    /// The scene material table: records, texture views and samplers.
    pub(crate) material_table: materials::MaterialTable,
    pub(crate) checked_shader_capacity: bool,
    pub(crate) objects: std::sync::Arc<Vec<Object>>,
    pub(crate) display_program: crate::display_program::Stage,
    /// Unique raster vertex and attribute buffer bytes; excludes indices and deformation workspace.
    pub geometry_vertex_bytes: u64,
    pub install_time: Duration,
    pub(crate) install_stages_ms: Vec<(&'static str, f64)>,
    pub pipeline_ms: f64,
    pub environment_install_ms: f64,
    pub material_bind_ms: f64,
    pub asset_decode_ms: f64,
    pub texture_upload_ms: f64,
    pub texture_cache_hits: usize,
}
fn imported_material_slots(
    doc: &gltf::Document,
    selected: &import::SelectedNodes,
    routing: &import::NodeMaterialSlots,
) -> std::collections::BTreeSet<Option<usize>> {
    selected.primitives(doc).map(|(node, p)| routing.slot(node, p.material().index())).collect()
}

/// A light whose emission reaches receivers through shadow rays. Environment lighting never does; an extracted sun is its own node.
fn shadowed_light(kind: &NodeKind) -> bool {
    matches!(kind, NodeKind::Light { shape, .. } if !matches!(shape, vork_scene::LightShape::Environment)) && kind.casts_shadows()
}

impl InstalledScene {
    /// Descriptors in each live staged path's interior row: the initial row,
    /// widened by collection after a path filled it, never past the bound.
    pub(crate) fn staged_interior_row(&self) -> u32 {
        self.path_interior_row.max(self.reservations.path_interior_row).min(self.path_interior_bound)
    }
    pub(crate) fn camera_lighting_facts(&self, camera: &crate::passes::decoupled::Install) -> crate::passes::decoupled::LightingFacts<'_> {
        crate::passes::decoupled::LightingFacts {
            scene: &self.scene, plan: &self.plan, cameras: &self.camera_programs, nodes: &self.nodes,
            lights: &self.light_plan, has_catchers: self.has_catchers, has_media: self.has_media,
            spectral: self.spectral, probe_lit: camera.probe_lit(), evaluation_words: camera.evaluation_words, materials: camera.materials, emission_only: self.camera_emission_only,
            mesh_source_lighting: self.mesh_source_lighting,
        }
    }

    fn check_visibility_budget(&self, renderer: &Renderer, render: &vork_scene::Render, samples: u32) -> Result<()> {
        use crate::{graph::Pass, passes::decoupled};
        let Some(camera) = &self.decoupled else { return Ok(()); };
        let graph = crate::graph::Graph::for_view(&self.plan, self.readback.any(), self.main_outputs, &render.settings)?;
        if graph.runs(Pass::Visibility) || (self.pipelines.field_controls && graph.runs(Pass::Forward)) {
            let limits = decoupled::camera_limits(renderer.device.limits());
            let shape = camera.view_shape(&self.plan, self.reservations.visibility_pool);
            let (exposure, _) = crate::plan::sampling_counts(render, true);
            decoupled::admit_camera(renderer.planning_memory(renderer.camera_memory), self.camera_lighting_facts(camera), render, &graph, exposure, samples, None, shape, &limits)?;
        }
        Ok(())
    }

    pub(crate) fn uses_device_path_pool(&self) -> bool {
        !self.nested_world && self.path.is_some()
    }

    /// The frame's passes and the scene's programs, to name a GPU failure. A
    /// lost device reports only the failed submission, which holds the whole frame.
    pub(crate) fn gpu_work(&self) -> String {
        let passes: Vec<_> = self.graph.passes().iter().map(|p| format!("{p:?}")).collect();
        let mut work = format!("passes {}", passes.join(", "));
        if !self.scene.programs.is_empty() {
            work += &format!("; scene programs {}", self.scene.programs.keys().cloned().collect::<Vec<_>>().join(", "));
        }
        work
    }
    pub(crate) fn retain_shadows(&self) -> Result<std::sync::Arc<crate::shadows::Persistent>> {
        self.shadows.get_or_try_init(|| {
            Ok((crate::shadows::Persistent::new(self)?, 0))
        })
    }
    pub(crate) fn shadows(&self) -> std::sync::Arc<crate::shadows::Persistent> {
        self.shadows.get().expect("installed shadows")
    }
    pub(crate) fn new(
        r: &Renderer,
        scene: Scene,
        base: &Path,
        outputs: compositor::OutputPlan,
        effects: EffectPlan,
        background_pipelines: bool,
        automatic_probes: bool,
        stages: &std::collections::BTreeMap<String, programs::Stages>,
        spectral: Option<bool>,
        transport: &TransportFacts,
        options: &InstallOptions,
        opened: &crate::footage::Opened,
        timing: &mut crate::timing::InstallStages,
    ) -> Result<Self> {
        std::thread::scope(|scope| Self::new_scoped(r, scene, base, outputs, effects, background_pipelines, automatic_probes, stages, spectral, transport, options, opened, timing, scope))
    }

    fn new_scoped<'scope>(
        r: &'scope Renderer,
        scene: Scene,
        base: &Path,
        outputs: compositor::OutputPlan,
        mut effects: EffectPlan,
        _background_pipelines: bool,
        automatic_probes: bool,
        stages: &std::collections::BTreeMap<String, programs::Stages>,
        spectral: Option<bool>,
        transport: &TransportFacts,
        options: &InstallOptions,
        opened: &crate::footage::Opened,
        timing: &mut crate::timing::InstallStages,
        scope: &'scope std::thread::Scope<'scope, '_>,
    ) -> Result<Self> {
        timing.begin("discover programs and prepare geometry inputs");
        let InstallOptions { readback, ref variants, reservations, .. } = *options;
        let geometry_stages: Vec<_> = scene.geometry_stages.iter().copied()
            .map(crate::geometry_chain::Kind::from_scene).collect();
        for (index,kind) in geometry_stages.iter().enumerate() {
            ensure!(!geometry_stages[..index].contains(kind),"geometry stages[{index}] repeats {kind:?}; remove the duplicate built-in stage");
        }
        let compositor::OutputPlan { programs: compositor, output_dependencies, allocation_dependencies, image_order: planned_image_order } = outputs;
        // Subtree roots select what a view draws. An install that reads only
        // simulation outputs (take publication, ask) draws no view.
        if !options.simulation_outputs_only {
            crate::render_images::require_supported_capture_roots(&scene, &planned_image_order)?;
        }
        effects.outputs = Some(allocation_dependencies);
        // A kept view can enable denoising on a later frame. Install the guide
        // capability once; the per-view graph selects the requested post pass.
        effects.denoise |= options.request_denoise;
        effects.denoise &= allocation_dependencies.beauty;
        if !allocation_dependencies.beauty && !allocation_dependencies.catcher {
            effects.indirect=false; effects.ray_indirect=false; effects.reflections=false;
            effects.probes=false; effects.fibre=false; effects.subsurface=false; effects.denoise=false;
        }
        let input = &scene;
        if !input.render.aovs.is_empty() {
            if output_dependencies.beauty || output_dependencies.aovs || output_dependencies.catcher {
                crate::aov::check_storage(&r.device.limits(), &input.render)?;
            }
            for name in &planned_image_order {
                let render=input.images[name].resolved_render(&input.render).expect("a rendered image");
                let (d,_)=compositor::dependencies(&compositor,&render.compositor);
                if d.beauty || d.aovs || d.catcher {
                    crate::aov::check_storage(&r.device.limits(), &render)?;
                }
            }
        }
        let mut render = scene.main_render();
        let scene_inputs=options.simulation_outputs_only || allocation_dependencies.beauty || allocation_dependencies.coverage || allocation_dependencies.controls()
            || allocation_dependencies.aovs || allocation_dependencies.catcher;
        if !scene_inputs {effects.implicit=false;}
        // Display preparation and environment installation are independent.
        // In particular, cold BRDF qualification must not hold up host shader
        // preparation while it waits for its bounded GPU probes. Scope both
        // jobs so every error path joins before scene/device resources go away.
        let revision_files = vork_slang::RevisionFiles::current();
        let compiler_inputs = programs::session_inputs::current();
        let warnings = crate::warnings::Collector::current();
        let (display_program, mut environment, environment_install_ms) = std::thread::scope(|scope| -> Result<_> {
            let environment = scope.spawn(|| {
                let _revision = revision_files.enter();
                let _inputs = programs::session_inputs::enter(compiler_inputs.clone());
                let _warning_scope = warnings.as_ref().map(|collector| collector.enter());
                crate::warnings::Notices::defer(|| -> Result<_> {
                    let start = Instant::now();
                    let environment = if scene_inputs {environment::Environment::new_in(
                        r, environment_node::Settings::from_scene(&scene)?, &scene, base, opened, effects,
                    )?} else {environment::Environment::unused(r)};
                    Ok((environment, start.elapsed().as_secs_f64() * 1000.))
                })
            });
            let display = crate::display_program::prepare(r, &scene, base, options.display, opened, options.view_picture)
                .and_then(|program| program.install(r));
            let (environment, notices) = environment.join().map_err(|_| anyhow::anyhow!("environment installation worker panicked"))?;
            // Publish after display preparation, in either worker completion order.
            notices.replay();
            let (environment, elapsed) = environment?;
            Ok((display?, environment, elapsed))
        })?;
        // Preorder: an authored node's index is its position in the scene tree walk.
        let mut nodes = Vec::new();
        fn flatten(input: &[Node], parent: Option<usize>, nodes: &mut Vec<EvalNode>) {
            for n in input {
                let id = nodes.len();
                let dynamic = parent.is_some_and(|p| nodes[p].dynamic);
                let world =
                    parent.map_or(Mat4::IDENTITY, |p| nodes[p].world) * n.transform.matrix();
                let mut node = n.without_children();
                if let NodeKind::Light {
                    shape, energy: intensity, ..
                } = &mut node.kind
                {
                    intensity.get_or_insert(shape.default_energy());
                }
                nodes.push(EvalNode { camera: None,
                    node,
                    parent,
                    world,
                    dynamic,
                    embedded: None,
                });
                flatten(&n.children, Some(id), nodes);
            }
        }
        flatten(&scene.nodes, None, &mut nodes);
        let session_view = scene.nodes.last().filter(|node| node.is_session_view()).map(|_| nodes.len() - 1);
        let propagation=crate::propagation::prepare(r,input,base)?;
        let buffer_data = buffers::SceneBuffers::decode_admitted(input, base, &options.admitted)?;
        let mut animation = animation::Plan::compile_in(input, base, Some(&buffer_data.data), opened)?;
        if options.suppress_camera_cuts { animation.suppress_camera_cuts(); }
        let curve_projection = crate::curves::projection_geometry(input,&nodes,&buffer_data)?;
        let mut camera_views=crate::camera_program::views(input,&nodes,&animation,&options.initial_time,&planned_image_order);
        if options.previous_resources.is_some() && render.settings.integrator.probe_volume().is_none()
            && planned_image_order.is_empty() && curve_projection.is_empty() && !animation.plays_camera_cuts() {
            crate::camera_program::retain_stock_views(r, input, &mut camera_views, &nodes, &render)?;
        }
        let mut camera_programs=crate::camera_program::install(r,input,&mut nodes,base,&camera_views)?;
        let spectral_materials = if spectral == Some(false) { Vec::new() } else {
            crate::camera_program::spectral_requirements(r,input,base,stages,&transport.bound_materials)?
        };
        let spectral = spectral.unwrap_or(!spectral_materials.is_empty());
        let dispersion_only = spectral && !spectral_materials.is_empty() && spectral_materials.iter().all(|(_,requirement)|
            *requirement == vork_slang::SpectralRequirement::DispersiveInterface);
        let camera_native=(spectral || !camera_programs.is_empty()).then(||std::sync::Arc::new(crate::camera_program::native(&mut camera_programs)));
        environment.node = environment.settings.source;
        let mut links = lights::links::Links::new(&nodes)?;
        if render.settings.integrator.probe_volume().is_some() {
            ensure!(environment.node.is_none_or(|world| links.illuminates(world).all),
                "retained indirect lighting cannot represent environment illuminates receiver links: the aggregate field mixes World and local sources; omit illuminates or render with path transport");
        }
        animation::seed_morph_weights(input, &mut nodes);
        let mut node_names: std::collections::HashMap<String, usize> = nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| !node.node.name.is_empty())
            .map(|(index, node)| (node.node.name.clone(), index))
            .collect();
        let curve_sides = crate::curves::project(input, &nodes, &curve_projection, &animation, &camera_views)?;
        if !input.render.settings.integrator.is_path() {buffers::admit_points(input, &buffer_data, &curve_sides)?;}
        let target_names: std::collections::HashSet<String> = nodes.iter().flat_map(|n| {
            let aim = match &n.node.target { Some(vork_scene::AimTarget::Node(name)) => Some(name), _ => None };
            let focus = match &n.node.kind { NodeKind::Camera {focus_object, ..} => focus_object.as_ref(), _ => None };
            aim.into_iter().chain(focus).cloned()
        }).collect();
        let target_names = target_names.iter().map(String::as_str).collect();
        let mut embedded = Vec::new();
        let mut imported_camera_materials=vork_scene::v2::Table::new();
        let pipeline_start = Instant::now();
        let mut decoded = std::collections::HashMap::new();
        let mut image_decoders = materials::ImageDecoders::default();
        // Imported glTF keeps its factors and texture taps in the shared material table.
        let image_order = planned_image_order.clone();
        let image_slots = image_order.iter().enumerate().map(|(slot,name)|(name.clone(),slot)).collect();
        let mut textures = TextureInstaller::new(r, &image_slots);
        if let Some(previous) = options.previous_resources.as_ref().filter(|p| p.device.as_ref() == Some(&r.device)) {
            textures.previous_views = Some(previous.views.clone());
        }
        textures.opened = opened.clone();
        textures.canvases = options.canvases.clone();
        textures.fps = render.fps;
        let mut imported_materials=std::collections::BTreeMap::new();
        let mut imported_glass_names = std::collections::BTreeMap::new();
        let mut asset_bindings = std::collections::HashMap::new();
        // Only USD lowering depends on the admitted solver bindings. Group
        // image selection, material discovery and draw upload by the document
        // that a placement will actually use.
        let asset_keys: Vec<_> = nodes.iter().enumerate().map(|(id, node)| {
            let NodeKind::Asset { file, .. } = &node.node.kind else { return None; };
            if crate::splats::is_file(file) { return None; }
            let bound = crate::import::usd::is_file(file.as_ref())
                && options.admitted.soft_visuals.contains_key(&node.node.name);
            Some((file.clone(), bound.then_some(id)))
        }).collect();
        let embedded_clips: std::collections::HashSet<_> = nodes.iter().zip(&asset_keys)
            .filter_map(|(node, key)| {
                let key = key.as_ref()?;
                animation.clips_for_asset(&node.node.name).any(|(_, clip)| clip.file.is_none()).then_some(key)
            }).collect();
        let mut decoded_assets = std::collections::HashMap::new();
        for (node_id, node) in nodes.iter().enumerate() {
            let NodeKind::Asset {file,..}=&node.node.kind else {continue;};
            let Some(asset_key) = &asset_keys[node_id] else { continue; };
            if !decoded_assets.contains_key(asset_key) {
                let path = base.join(file);
                let mut selection = None;
                let soft_visuals = options.admitted.soft_visuals.get(&node.node.name);
                let (doc,buffers,images)=materials::load_cached_selected(&path,&r.disk_cache,&mut image_decoders,r.device.limits().max_texture_dimension_2d, Some(&opened.files), embedded_clips.contains(asset_key), soft_visuals, |doc| {
                    if !render.settings.object_grey || crate::import::fbx::is_file(path.as_ref()) { return Ok(None); }
                    let selected = selection.insert(import::SelectedNodes::new(doc)?);
                    let mut images = std::collections::BTreeSet::new();
                    // A binding-specific document can serve only its own placement.
                    let placements = asset_key.1.map_or(0..nodes.len(), |id| id..id + 1);
                    for id in placements {
                        if asset_keys[id].as_ref() != Some(asset_key) { continue; }
                        let bindings = MaterialBindings::compile(input, &nodes[id].node, Some(doc), stages)?;
                        let reachable = imported_material_slots(doc, selected, &bindings.source.node_slots);
                        for material in doc.materials().filter(|m| reachable.contains(&m.index()) && bindings.source.select(m.index()).is_none()) {
                            if material.alpha_mode() == gltf::material::AlphaMode::Opaque {
                                continue;
                            }
                            if crate::import::usd::is_file(&path) {
                                if let Some(input) = crate::import::usd::texture_inputs(&material)?.geometry_opacity {
                                    let texture = doc.textures().nth(input.texture).context("missing USD opacity texture")?;
                                    images.insert(texture.source().index());
                                }
                            } else if let Some(texture) = material.pbr_metallic_roughness().base_color_texture() {
                                images.insert(texture.texture().source().index());
                            }
                        }
                    }
                    Ok(Some(images))
                })
                    .map_err(|error| crate::source_error(error,
                        || vork_scene::v2::diagnostics::file_reference(&format!("asset node {:?}.file", node.node.name), file, &path),
                        |error| error))?;
                let selected = match selection {
                    Some(selected) => selected,
                    None => import::SelectedNodes::new(&doc)?,
                };
                let loaded = std::rc::Rc::new(((Some(doc), buffers, images), None));
                decoded_assets.insert(asset_key, (loaded, selected));
            }
            let (loaded, selected) = &decoded_assets[asset_key];
            let ((doc,buffers,images),_)=&**loaded;
            let doc=doc.as_deref().unwrap();
            if !scene_inputs {continue;}
            let bindings=MaterialBindings::compile(input,&node.node,Some(doc), stages)?;
            let reachable=imported_material_slots(doc, selected, &bindings.source.node_slots);
            for source in std::iter::once(None).chain(doc.materials().map(Some)) {
                let slot=source.as_ref().and_then(|m|m.index());
                let key=(file.clone(),slot);
                if !reachable.contains(&slot) || bindings.source.select(slot).is_some() || imported_materials.contains_key(&key) {continue;}
                let path = base.join(file);
                let fbx = crate::import::fbx::is_file(&path).then_some((path.as_path(), buffers.as_slice()));
                let (material, solid_transmission) = materials::install_gltf_surface(&mut textures, doc, source.as_ref(), images, render.settings.object_grey, fbx, crate::import::usd::is_file(&path))?;
                if solid_transmission {
                    let name = source.as_ref().and_then(|m| m.name()).map(str::to_owned)
                        .unwrap_or_else(|| slot.map_or_else(|| "default".to_owned(), |slot| format!("#{slot}")));
                    imported_glass_names.insert(key.clone(), name);
                }
                imported_materials.insert(key,material);
            }
            asset_bindings.insert(node_id, bindings);
        }
        for (node, key) in nodes.iter_mut().zip(&asset_keys) {
            let (NodeKind::Asset {file,nodes: overrides,..}, Some(key)) = (&mut node.node.kind, key) else {continue};
            if overrides.is_empty() {continue;}
            let ((doc,..),..) = &*decoded_assets[key].0;
            let doc=doc.as_ref().context("missing asset document")?;
            crate::import::identity::bind_node_overrides(doc, crate::import::fbx::is_file(file.as_ref()), overrides)?;
        }
        let mut program_material_names = std::collections::BTreeSet::new();
        for node in nodes.iter().filter(|_|scene_inputs) {
            match &node.node.kind {
                NodeKind::Mesh { materials, .. } => program_material_names.extend(materials.iter()),
                NodeKind::Asset { materials, nodes, .. } => {
                    program_material_names.extend(vork_scene::AssetNodeOverrides::material_names(materials, nodes))
                }
                _ => {}
            }
        }
        let native_program_materials = program_material_names
            .iter()
            .filter(|name| stages[name.as_str()].surface)
            .map(|name| Ok(programs::instance(input, name)?.map(|p| (name.as_str(), p))))
            .filter_map(Result::transpose)
            .collect::<Result<Vec<_>>>()?;
        let attribute_names = if scene_inputs {crate::attributes::names(input)?} else {Vec::new()};
        let attributes=attribute_names.len() as u32;
        let required_locations=vork_slang::registry::VISIBILITY_LENS_LOCATION+1+attributes.saturating_sub(8);
        let limits=r.device.limits();
        let raster_attributes=nodes.iter().any(|node|matches!(&node.node.kind,NodeKind::Mesh {..})
            || matches!(&node.node.kind,NodeKind::Asset {file,..} if !crate::splats::is_file(file)));
        // The most named attributes both checks below admit on this device; up
        // to eight take no inter-stage check. Refusals state it (vork help limits).
        let fit=(limits.max_vertex_attributes+8).saturating_sub(vork_slang::registry::VISIBILITY_LENS_LOCATION+1)
            .min(limits.max_inter_stage_shader_variables.saturating_sub(14).max(8));
        ensure!(!raster_attributes || required_locations <= limits.max_vertex_attributes,
            crate::gpu_memory::device_limit("material attribute vertex layout", format_args!("{required_locations} locations ({attributes} named attributes)"), format_args!("max_vertex_attributes={}; this device fits {fit} named attributes on meshes",limits.max_vertex_attributes), "reduce named material attributes"));

        if attributes>8 && raster_attributes {
            let varying_locations=14+attributes;
            ensure!(varying_locations<=limits.max_inter_stage_shader_variables,
                crate::gpu_memory::device_limit("material attribute pipeline", format_args!("{varying_locations} inter-stage locations ({attributes} named attributes)"), format_args!("max_inter_stage_shader_variables={}; this device fits {fit} named attributes on meshes",limits.max_inter_stage_shader_variables), "reduce named material attributes"));
        }
        timing.begin("compile programs and prove bound effects");
        let programs = programs::install(
            r, input, native_program_materials.iter().map(|(name, p)| (*name, p)), base,
            allocation_dependencies.aovs,
        )?;
        timing.begin("plan shader and materials");
        let computed_attribute_sources: std::collections::HashSet<_> = input.compute_materials()
            .flat_map(|(_, m, _)| m.buffer_inputs().map(|(_, b)| b))
            .chain(input.take_destinations()).collect();
        let animated_inputs = materials::animated_inputs(input)?;
        let clay_glass: std::collections::HashSet<_> = if render.settings.object_grey {
            input.materials.iter().filter_map(|(name, material)| {
                let animated = animated_inputs.get(name).is_some_and(|inputs| inputs.contains("transmission_weight"));
                materials::authored_solid_transmission(material, animated).then_some(name.as_str())
            }).collect()
        } else { Default::default() };
        // One installed capability summary drives both graph reservation and
        // material validity. Program outputs need no sentinel input names.
        let mut transmission_materials=std::collections::BTreeSet::new();
        let mut only_lit = imported_materials.is_empty() && nodes.iter().all(|node| match &node.node.kind {
            NodeKind::Mesh {geometry, materials, ..} => native_material_slots(&input.geometry[geometry]).into_iter().all(|slot| slot < materials.len()),
            NodeKind::Asset {file, ..} => !crate::splats::is_file(file),
            _ => true,
        });
        let mut spatial_subsurface = false;
        let mut reflecting_lit_materials = Vec::new();
        let splat_materials:std::collections::HashSet<_>=nodes.iter().filter_map(|node|match &node.node.kind {
            NodeKind::Asset {file,materials,..} if crate::splats::is_file(file)=>Some(materials.values().map(String::as_str)),
            _=>None,
        }).flatten().collect();
        for name in &program_material_names {
            if !stages[*name].surface { continue; }
            let bound = transport.bound_surface_materials.contains(*name);
            if let Some(instance) = programs::instance(input, name)? {
                let capabilities=programs.as_ref().context("material program was not compiled")?.capabilities(&instance)?;
                if splat_materials.contains(name.as_str()) {crate::splats::material_capabilities(&capabilities)?;}
                spatial_subsurface |= bound && capabilities.spatial_subsurface;
                only_lit &= !bound || capabilities.lit;
                if bound && programs::Programs::lit_reflects(&capabilities) {
                    reflecting_lit_materials.push(name.as_str().to_owned());
                }
                if capabilities.transmission && bound {transmission_materials.insert(*name);}
            } else {
                let record=materials::openpbr_values(input, Some(name), animated_inputs.get(*name).unwrap_or(&Default::default()), |_| Ok(0))?;
                if splat_materials.contains(name.as_str()) {crate::splats::material_capabilities(&record.capabilities)?;}
                spatial_subsurface |= bound && record.spatial_subsurface();
                only_lit &= !bound;
                if record.transmissive && bound {transmission_materials.insert(*name);}
            }
        }

        // The lit hook consumes the original diffuse lighting. A returned
        // physical closure can still receive reflections from scene geometry.
        // Refraction's first reflected event also consumes projection.z; keep
        // that transport mode intact whenever a material may transmit.
        if only_lit && transmission_materials.is_empty() && !effects.path {
            effects.indirect=false;
            effects.ray_indirect=false;
            if reflecting_lit_materials.is_empty() {
                effects.reflections=false;
                render.settings.integrator.raster_mut().unwrap().reflections=vork_scene::Reflections::Environment;
            }
        }

        // Solid scattering needs mesh chords. Any transmitting caster needs RGB
        // straight connections for every receiver; scalar depth maps cannot
        // represent its closure throughput. Both use the shared ray providers.
        // Without a shadowed light no receiver issues a light connection, so
        // the caster needs neither provider. Assets may import lights.
        let material_spatial_subsurface=spatial_subsurface;
        let spatial_subsurface=material_spatial_subsurface && !effects.path;
        let transmitting_casters=!effects.path
            && nodes.iter().any(|node| shadowed_light(&node.node.kind) || matches!(node.node.kind, NodeKind::Asset{..}))
            && nodes.iter().enumerate().any(|(id,node)| {
            if buffers::node_visibility_mask(&nodes,id)&constants::RAY_SHADOW==0
                && !crate::plan::shadow_visibility_animated(&nodes,id,&animation) {return false;}
            match &node.node.kind {
                NodeKind::Mesh{materials,..}=>materials.iter().any(|name|transmission_materials.contains(name)),
                NodeKind::Asset{..}=>true,
                _=>false,
            }
        });
        let seed_buffers = input
            .programs
            .values()
            .any(|p| p.is_compute())
            .then_some(()).or_else(|| (input.buffers.values().any(|b| b.dims.is_some()) || input.geometry.values().any(|g|crate::computed_geometry::dynamic(input,g))
                || !input.take_destinations().is_empty()).then_some(()))
            .filter(|_| scene_inputs)
            .map(|_| buffers::ProgramBuffers::seed(r, input, &buffer_data))
            .transpose()?;
        let packed_predecessors = nodes.iter().filter_map(|node| match &node.node.kind {
            NodeKind::Mesh {geometry,materials,..} if materials.iter().any(|name|stages.get(name).is_some_and(|stage|stage.displaces()))=>Some(geometry.clone()),
            _=>None,
        }).collect();
        let (prepared_compute, program_buffers) = match seed_buffers {
            Some(mut seed) => {
                let (programs, pages) = compute::admit_seed(r, input, base, &mut seed,
                    &nodes.iter().map(|node| Some(&node.node)).collect::<Vec<_>>(), &packed_predecessors, |seed| seed.reserve(r))?;
                (programs, Some(seed.install(pages)))
            }
            None => (Default::default(), None),
        };
        let (reference_names, rest_positions)=compute::reference_geometries(input, &prepared_compute)?;
        let compute_trace=prepared_compute.values().any(|p|!p.artifact.queries.is_empty());
        let mut query_identity=compute_trace.then(blake3::Hasher::new);
        if let Some(hash)=&mut query_identity {
            hash.update(&serde_json::to_vec(input)?);
            for (name,data) in &buffer_data.data {hash.update(name.as_bytes());hash.update(&(data.words.len() as u64).to_le_bytes());hash.update(bytemuck::cast_slice(&data.words));}
        }

        let program_trace=programs.as_ref().is_some_and(|p|p.dependencies().trace);
        effects.trace=program_trace;
        ensure!(!program_trace || !input.geometry.values().any(|g|matches!(g.topology,vork_scene::v2::Topology::Implicit)), "trace does not yet support implicit geometry; use evaluated triangle geometry");
        ensure!(!program_trace || !crate::splats::present(input), "trace does not support Gaussian splats; remove trace from the program or the splat asset from the scene");
        let mut promoted_transport=spatial_subsurface || transmitting_casters;
        if promoted_transport {
            let raster=render.settings.integrator.raster_mut().unwrap();
            if spatial_subsurface {raster.subsurface_method=Some(vork_scene::v2::SubsurfaceMethod::Thickness);}
            // Transmitting casters require RGB ray connections.
            if transmitting_casters {raster.shadow_method=vork_scene::ShadowMethod::Ray;}
        }
        effects.subsurface = effects.raster_diffusion(spatial_subsurface);
        let approximate_path_looks = !effects.path && render.settings.approximate_path_looks;
        effects.fibre = !effects.path && programs.as_ref().is_some_and(|p|p.has_physical_hair());

        #[cfg(any(test, feature = "test-support"))]
        let qualified_media = input.delivery || options.test_convex_media;
        #[cfg(not(any(test, feature = "test-support")))]
        let qualified_media = true;
        let mut medium = if scene_inputs && !approximate_path_looks {
            medium::install(r, input, environment.settings.medium.as_deref(), base, transport)?
        } else { None };

        if qualified_media {
            if let Some(medium) = medium.as_mut() {
                // Select a boundary representation after geometry is available; neither
                // representation imposes shape/count admission.
                medium.native.convex = false;
                #[cfg(any(test, feature = "test-support"))]
                if options.test_convex_media {medium.native.convex=true;}
                #[cfg(any(test, feature = "test-support"))]
                if options.test_convex_media || options.test_convex_work_limit.is_some() {medium.native.work_limit = options.test_convex_work_limit;}
            }
        }

        ensure!(medium.is_none() || effects.path,"internal error: participating media require complete-camera path transport");
        if effects.path && let Some(error)=medium.as_ref().and_then(|m|m.native.sampled_error.as_ref()) {return Err(crate::failure::scene(anyhow::Error::new(crate::medium::SampledRefusal(error.clone()))));}
        let raster_samples = options.raster_samples(&scene.render);
        let requested_refraction = crate::rt::ray_refraction(&scene);
        let other_ray_options = crate::rt::installed_rays(&scene, false);
        let geometry_transport = requested_refraction || other_ray_options || crate::rt::installed_shadow_rays(&scene,&nodes) || promoted_transport || program_trace || compute_trace;
        // Decoded mesh emitters can request volume rays after geometry upload.
        let geometry_rays = geometry_transport || (medium.as_ref().is_some_and(|m| !m.native.scattering_free)
            && r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
        // Device preflight treats every unknown program/asset as transmissive.
        // Installation already knows authored surface capabilities; a medium,
        // environment or opaque program must not specialize surface connections.
        let connection_transmission = geometry_transport && (!transmission_materials.is_empty()
            || input.geometry.values().any(|g|matches!(g.topology,vork_scene::v2::Topology::Implicit))
            || nodes.iter().any(|node|matches!(node.node.kind,NodeKind::Asset{..})));
        let field_controls = !effects.path && input.geometry.values().any(|g|matches!(g.topology,vork_scene::v2::Topology::Implicit));
        let mut slang = crate::slang_forward::SlangScene {
            preparation_program: options.preparation_program.clone(),
            no_local_surface_sources: false,
            flat_surface_lamps: false,
            probe_table_attributes: !attribute_names.is_empty() && input.materials.values().any(|material|
                material.implementation()==vork_scene::v2::MaterialImplementation::OpenPbr
                    && material.inputs.values().any(|value|value.attribute_binding().is_some())),
            camera_table_attributes: false,
            object_grey: render.settings.object_grey,
            base_color_emission: render.settings.base_color_emission,
            studio_lighting: false,
            center_lighting: false,
            mesh_surface_calls: false, hit_attribute_table:false,
            area_spread: Some(nodes.iter().any(|node| matches!(node.node.kind, NodeKind::Light { spread, .. } if spread < std::f32::consts::PI))),
            queued: false, photon_bounds: None, batch_shadow_domains:false,
                setup_catalogue: false, surface_calls: None, setup_lit_direction: false,
                revision_files,
                installed_inputs: compiler_inputs.clone(),
                program_trace,
                approximate_field_boundaries: render.settings.approximate_field_boundaries && field_controls,
                propagation: propagation.clone(),
                camera: camera_native,
                environment: environment.primary.clone(),
                programs: programs.as_ref().and_then(|p| p.native.clone()),
                aov_count: input.render.aovs.len(),
                attributes: attribute_names.len() as u32,
                textures: 1, samplers: 1,
                camera_consumers: Default::default(),
                ray_refraction: requested_refraction,
                connection_transmission, pane_connection:false, ranked_coverage:allocation_dependencies.coverage, surface_coverage:false, attribute_coverage:false, evaluated_coverage:false, shadow_capacity:0,
                no_shadow_containment: false, no_boundary_transactions: false, no_points: false, procedural_hits: false, native_curves:false, unit_ior: false, unit_boundary_ior: false, no_gltf_tint: false, gltf_dielectric_specular: false, surface_response: Default::default(), direct_surface_slots: Vec::new(),
                probes: effects.probes,
                fibre: effects.fibre,
                denoise: effects.denoise,
                no_spatial_lighting: false,
                centroid_composition: false,
                opaque_camera_slots: false,
                opaque_camera_composition: false,
                field_controls,
                path_fields: false,
                path_field_sources: false,
                dispersion_only,
                triangle_flight: !effects.implicit,
                native_triangle_closest: false,
                opaque_transport_surfaces: false,
                shared_lamp_hits: false,
                closest_filter_programs: Default::default(),
                software_raster: r.adapter_info.device_type == wgpu::DeviceType::Cpu,
                medium: medium.as_ref().map(|m|std::sync::Arc::new(m.native.clone())),
            };
        // Program input words follow the material records in one buffer.
        let mut material_words = environment.primary.as_ref().map_or_else(Vec::new,|p|p.words.clone());
        let propagation_offset=material_words.len();
        if let Some(p)=&propagation {material_words.extend_from_slice(&p.words);}
        for camera in &mut camera_programs {camera.offset=material_words.len();material_words.extend_from_slice(&camera.words);}
        let mut animated_program_records = std::collections::HashMap::new();
        let mut boundary_answers = std::collections::HashMap::new();
        let callable_slots = programs.as_ref().map(|p| p.callable_slots()).unwrap_or_default();
        let mut word_offsets = std::collections::HashMap::<(u32, Vec<u32>), u32>::new();
        let mut pipeline_ms = pipeline_start.elapsed().as_secs_f64() * 1000.;
        let mut asset_decode_ms = 0.;
        let image_order = planned_image_order.clone();
        let mut views: Vec<_> = std::iter::once(render.clone()).chain(image_order.iter()
            .map(|name| input.images[name].resolved_render(&render).expect("a rendered image"))).map(|mut view| {
                if let Some(raster)=view.settings.integrator.raster_mut() {
                    if spatial_subsurface {raster.subsurface_method=Some(vork_scene::v2::SubsurfaceMethod::Thickness);}
                    if transmitting_casters {raster.shadow_method=vork_scene::ShadowMethod::Ray;}
                }
                view
            }).collect();
        slang.studio_lighting = views.iter().any(|view| view.settings.studio_clay.is_some());
        slang.center_lighting = views.iter().any(|view| view.settings.center_lighting);
        let mut assets = Vec::new();
        let mut draws: Vec<Draw> = Vec::new();
        let mut materials = Vec::new();
        let mut objects = Vec::new();
        let mut roots = Vec::new();
        let mut source_cache = animation::SourceCache::new(opened.files.clone());
        let mut animation_sources = std::collections::HashMap::<String, Asset>::new();
        let mut material_ranges = std::collections::HashMap::<String, (Vec<usize>, usize, std::sync::Arc<import::bindings::MaterialSlots>)>::new();
        let mut authored_material_sources = std::collections::HashMap::new();
        let mut material_ids = std::collections::HashMap::new();
        // Record index of each authored material name, shared by all its uses.
        let mut signatures = std::collections::BTreeMap::new();
        let mut native_ids = std::collections::BTreeMap::<String, usize>::new();
        // Install static geometry in shared, bounded vertex/index pages. Draw order and
        // local indices remain unchanged; each draw keeps its byte offsets.
        let mut geometry_pages = import::GeometryPages::default();
        let mut expanded_point_budget = crate::points::ExpandedBudget::default();
        timing.begin("assemble geometry and material records");
        let placeholder = init(
            &r.device,
            "geometry placeholder",
            &[0; 96],
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX | wgpu::BufferUsages::STORAGE,
        );
        let mut splat_clouds=std::collections::HashMap::<_,std::sync::Arc<vork_splat::Cloud>>::new();
        let mut rigid_primitives = std::collections::HashMap::new();
        let mut geometry_ranges = std::collections::HashMap::<_, std::ops::Range<usize>>::new();
        let mut point_columns = std::collections::HashMap::new();
        let mut point_placements = std::collections::HashMap::new();
        let mut hashed_query_assets = std::collections::HashSet::new();
        for (node_id, node) in nodes.iter().enumerate() {
            if !scene_inputs && matches!(node.node.kind,NodeKind::Mesh {..}) {continue;}
            let (native_mesh, asset_source) = match &node.node.kind {
                NodeKind::Mesh {
                    geometry,
                    materials,
                    ..
                } => {
                    if approximate_path_looks && matches!(input.geometry[geometry].topology, vork_scene::Topology::Volume) {
                        // A grid has no surface. Its installation bounds are invisible.
                        continue;
                    }
                    (Some((geometry, materials)), None)
                }
                NodeKind::Asset {
                    file,
                    materials,
                    nodes: overrides,
                } => (None, Some((file, materials, overrides))),
                _ => continue,
            };
            let object = objects.len() as u32;
            objects.push(Object::new(node.world));
            let decode_start = Instant::now();
            let soft_visuals=options.admitted.soft_visuals.get(&node.node.name);
            let (mut key, mut material_key) = match (native_mesh, asset_source) {
                (Some((geometry, materials)), _) => (
                    format!("mesh:{geometry}"),
                    format!("mesh:{geometry}:{}", serde_json::to_string(materials)?),
                ),
                (_, Some((path, materials, nodes))) => {
                    let local: Vec<_> = nodes.iter().filter(|(_, n)| !n.materials.is_empty())
                        .map(|(node, n)| (node, &n.materials)).collect();
                    (format!("asset:{path}"), format!("asset:{path}:{}", serde_json::to_string(&(materials, local))?))
                }
                _ => unreachable!(),
            };
            if soft_visuals.is_some() { key.push_str(&format!(":soft:{node_id}"));material_key.push_str(&format!(":soft:{node_id}")); }
            let is_splat=asset_source.is_some_and(|(path,..)|crate::splats::is_file(path));
            let path_curves = native_mesh.is_some_and(|(name,_)|
                matches!(input.geometry[name.as_str()].topology,vork_scene::v2::Topology::Curves));
            let stream_layout = native_mesh.is_some_and(|(name,_)| crate::computed_geometry::dynamic(input, &input.geometry[name.as_str()]));
            if let Some((name,_)) = native_mesh.filter(|(name,_)| input.geometry[name.as_str()].point_shape() == vork_scene::v2::PointShape::Disc) {
                ensure!(!stream_layout, "geometry {name:?}: point_shape disc needs authored point rows (material displace may move them); computed, counted and take-played points support only spheres so far");
            }
            let evaluated_layout=soft_visuals.is_some() || stream_layout || match (native_mesh,asset_source) {
                (Some((_,materials)),_)=>materials.iter().any(|name|stages.get(name).is_some_and(|s|s.displaces())),
                (_,Some((_,materials,nodes)))=>vork_scene::AssetNodeOverrides::material_names(materials, nodes).any(|name|stages.get(name).is_some_and(|s|s.displaces())),
                _=>false,
            };
            ensure!(!is_splat || !evaluated_layout,"Gaussian splats do not support displacement programs; transform their asset node or replace the surface material");
            let sphere_cloud = input.render.settings.integrator.is_path() && native_mesh.is_some_and(|(name,_)| matches!(input.geometry[name].topology,vork_scene::Topology::Points));
            // Authored displacement translates each point as a unit. Keep one
            // raster shape and one row per point, as for take playback.
            let compact_displaced_points = if let Some((name, [material])) =
                native_mesh.map(|(name, materials)| (name, materials.as_slice()))
            {
                let source = &input.geometry[name];
                let candidate = !sphere_cloud && !stream_layout && evaluated_layout
                    // Retained probe placement still voxelizes the installed
                    // triangle ranges on the host.
                    && scene.render.settings.integrator.probe_volume().is_none()
                    && matches!(source.topology, vork_scene::Topology::Points)
                    && source.point_shape() == vork_scene::v2::PointShape::Sphere
                    && source.material_ranges.is_empty() && source.subdivision.is_none()
                    && source.morphs.is_empty() && soft_visuals.is_none()
                    && matches!(node.node.kind, NodeKind::Mesh { skin: None, .. })
                    // Screen-space solid exits still consume a triangle tree.
                    && !transmission_materials.contains(material);
                if candidate {
                    let instance = programs::instance(input, material)?
                        .with_context(|| format!("material {material}: displaced surface program instance is missing"))?;
                    programs.as_ref()
                        .with_context(|| format!("material {material}: displaced surface program was not compiled"))?
                        .capabilities(&instance)?
                        .displacement
                } else { false }
            } else { false };
            // Immutable spheres share a mesh. Each placement supplies its point
            // attributes through the same object row used for instance attributes.
            let shared_points = !sphere_cloud && native_mesh.is_some_and(|(name, materials)| {
                let source = &input.geometry[name.as_str()];
                matches!(source.topology, vork_scene::Topology::Points)
                    && !evaluated_layout && !program_trace && !compute_trace
                    && !reference_names.contains(&node.node.name)
                    && matches!(node.node.kind, NodeKind::Mesh { instances: None, skin: None, .. })
                    && source.morphs.is_empty()
                    && source.material_ranges.is_empty() && source.count.is_none()
                    && source.ids.is_none() && source.status.is_none() && source.subdivision.is_none()
                    && materials.iter().all(|name| {
                        let material = &input.materials[name];
                        material.program == "std/openpbr" && material.inputs.values().all(|value|
                            matches!(value, vork_scene::v2::Input::Number(_) | vork_scene::v2::Input::Vector(_)
                                | vork_scene::v2::Input::Bool(_) | vork_scene::v2::Input::Token(_)
                                | vork_scene::v2::Input::Attribute(_)))
                    })
            });
            if shared_points {
                let (name, _) = native_mesh.unwrap();
                let source = &input.geometry[name];
                point_columns.insert(node_id, &source.attributes);
                point_placements.insert(node_id, buffers::point_placements(input, name, source, &buffer_data)?);
            }
            let expanded_points = native_mesh.and_then(|(name, _)| {
                let source = &input.geometry[name];
                (!sphere_cloud && !shared_points && !compact_displaced_points && source.take.is_none()
                    && matches!(source.topology, vork_scene::Topology::Points)).then(|| {
                    let positions = &buffer_data.data[&source.attributes["POSITION"]];
                    crate::points::ExpandedUpload::new(positions.count(), curve_sides[name],
                        source.point_shape(), evaluated_layout, &attribute_names,
                        buffers::retained_point_columns(input, name, &buffer_data, &attribute_names))
                })
            });
            let point_memory = expanded_points.as_ref()
                .map(|points| points.memory(&node.node.name, &r.device.limits())).transpose()?;
            let key = (key, shared_points, evaluated_layout, compact_displaced_points);
            let imported = asset_keys[node_id].as_ref().map(|key| &decoded_assets[key]);
            let selected = imported.map(|(_, selected)| selected);
            let loaded = if let Some((loaded, _)) = imported {
                if evaluated_layout
                    && let Some(hash) = &mut query_identity
                    && hashed_query_assets.insert(key.clone())
                {
                    let ((doc, buffers, _), ..) = &**loaded;
                    hash.update(&serde_json::to_vec(doc.as_ref().unwrap().as_json())?);
                    for buffer in buffers.iter() {
                        hash.update(&(buffer.0.len() as u64).to_le_bytes());
                        hash.update(&buffer.0);
                    }
                }
                std::rc::Rc::clone(loaded)
            } else if let Some(loaded) = decoded.get(&key) {
                std::rc::Rc::clone(loaded)
            } else {
                let (loaded, geometry) = if sphere_cloud {
                    ((None,std::sync::Arc::new(vec![]),Default::default()),None)
                } else if is_splat {
                    let (file,..)=asset_source.unwrap();
                    let path = base.join(file);
                    let cloud=crate::splats::read_in(&path, &opened.files,crate::residency::available(&r.device).unwrap_or(u64::MAX))
                        .map_err(|error| crate::source_error(error,
                            || vork_scene::v2::diagnostics::file_reference(&format!("asset node {:?}.file", node.node.name), file, &path),
                            |error| error))?;
                    splat_clouds.insert(key.clone(),std::sync::Arc::new(cloud));
                    ((None,std::sync::Arc::new(vec![]),Default::default()),None)
                } else if path_curves {
                    ((None,std::sync::Arc::new(vec![]),Default::default()),None)
                } else {
                    let (name, _) = native_mesh.unwrap();
                    let source = &input.geometry[name];
                    let geometry = if shared_points && source.point_shape() == vork_scene::v2::PointShape::Disc {
                        crate::points::disc_shape(curve_sides[name])?
                    } else if shared_points {
                        crate::points::shape(curve_sides[name])?
                    } else if compact_displaced_points {
                        buffers::displaced_point_shape(input, name, &buffer_data, &attribute_names, curve_sides[name])?
                    } else if source.take.is_some() && matches!(source.topology, vork_scene::Topology::Points) {
                        crate::take_playback::point_shape(source, &buffer_data, curve_sides[name])
                            .with_context(|| format!("node {:?}, playback point geometry", node.node.name))?
                    } else {
                        let sides = curve_sides.get(name.as_str()).copied().unwrap_or(8);
                        if let Some(memory) = &point_memory {
                            expanded_point_budget.admit_device(&node.node.name, memory,
                                || crate::residency::available(&r.device), r.device_memory)?;
                            expanded_point_budget.admit_decode(&node.node.name, memory, crate::subdivision::host_headroom())?;
                        }
                        buffers::geometry_v2(input, name, &buffer_data, &attribute_names, sides, Some(&r.disk_cache))?
                    };
                    let geometry = crate::subdivision::prepare(r, &buffer_data, &input.geometry[name.as_str()], geometry)
                        .map_err(|error| anyhow::anyhow!("geometry {name:?}: {error:#}"))?;
                    ((None, std::sync::Arc::new(vec![]), Default::default()), Some(std::sync::Arc::new(geometry)))
                };
                let loaded = std::rc::Rc::new((loaded, geometry));
                decoded.insert(key.clone(), std::rc::Rc::clone(&loaded));
                loaded
            };
            let ((doc, buffers, _), geometry) = &*loaded;
            let imported_bindings = if scene_inputs && doc.is_some() {
                Some(asset_bindings.remove(&node_id)
                    .context("internal error: missing material prepass bindings for a document-backed placement")?)
            } else {
                None
            };
            if path_curves { objects[object as usize].material_index[1] = PRIMITIVE_ID_STRAND; }
            asset_decode_ms += decode_start.elapsed().as_secs_f64() * 1000.;
            let asset_id = (asset_source.is_some() && !is_splat).then_some(assets.len());
            if let (Some(asset), Some((file, _, overrides))) = (asset_id, asset_source) {
                let doc = doc.as_ref().context("asset requires a glTF document")?;
                let selected = selected.context("internal error: missing selected nodes for a document-backed placement")?;
                buffers::validate_subtree_asset(&nodes, node_id, doc, selected)?;
                let prefix = crate::import::identity::scene_prefix(&node.node.name, node_id);
                let names = crate::import::identity::scene_names(doc, crate::import::fbx::is_file(file.as_ref()), &prefix)?;
                lights::import_selected(
                    doc,
                    selected,
                    node_id,
                    asset,
                    node.world,
                    &names, &target_names,
                    overrides,
                    &mut embedded, &mut imported_camera_materials,
                )?;
            }
            let native_deformation = match &node.node.kind {
                NodeKind::Mesh { geometry, skin, .. } => {
                    skin.is_some() || !input.geometry[geometry.as_str()].morphs.is_empty()
                }
                _ => false,
            };
            let native_binding = if native_deformation {
                Some(buffers::native_binding(
                    input,
                    &nodes,
                    &node_names,
                    node_id,
                    &buffer_data,
                )?)
            } else {
                None
            };
            if let Some((path, ..)) = asset_source.filter(|_|!is_splat) {
                let doc = doc.as_ref().context("asset requires a glTF document")?;
                // Bound USD and ordinary placements can carry different point clips.
                let source_key = if soft_visuals.is_some() && crate::import::usd::is_file(path.as_ref()) {
                    &key.0
                } else {
                    path
                };
                let clips: Vec<_> = animation.clips_for_asset(&node.node.name).collect();
                let animation_key = format!("{source_key}:{}", serde_json::to_string(&clips)?);
                let template = if let Some(template) = animation_sources.get(&animation_key) {
                    template.clone()
                } else {
                    let template =
                        Asset::cached(doc, buffers, &clips, base, source_key, &mut source_cache)?;
                    animation_sources.insert(animation_key, template.clone());
                    template
                };
                assets.push(template.register_native(
                    &mut animation,
                    doc,
                    &node.node.name,
                    asset_id.expect("glTF asset registered"),
                    asset_source.unwrap().2,
                )?.bind_rig(doc,node_id,&node.node)?);
            }
            // Imported cameras and their animation remain live without mesh
            // consumers; material installation and geometry uploads do not.
            if !scene_inputs {continue;}
            let asset_animated = if native_mesh.is_some() || is_splat {
                native_deformation
            } else {
                assets[asset_id.expect("glTF asset registered")].animated()
            };
            let (material_map, default_material, material_source) = if let Some(range) =
                material_ranges.get(&material_key)
            {
                range.clone()
            } else {
                let bindings = match imported_bindings {
                    Some(bindings) => bindings,
                    None => MaterialBindings::compile(input, &node.node, None, stages)?,
                };
                if let Some(doc) = &doc
                    && bindings.source.slots.iter().flatten().chain(&bindings.source.default)
                        .any(|name| input.materials[name].inputs.values().any(|v| v.attribute_binding().is_some()))
                {
                    for (node, primitive) in selected.unwrap().primitives(doc) {
                        if let Some(name) = bindings.source.on_node(node, primitive.material().index())
                            && let Some(material) = input.materials.get(name)
                        {
                            for (input_name,value) in &material.inputs {
                                if let Some(binding) = value.attribute_binding() {
                                    let accessor=primitive.attributes().find(|(semantic,_)|semantic.to_string()==binding.attribute).map(|(_,a)|a)
                                        .with_context(||format!("asset material input {input_name}: missing attribute {:?}",binding.attribute))?;
                                    let width = attribute_destination_width(input, name, input_name, programs.as_ref())?;
                                    attributes::validate(&binding,width,accessor.dimensions().multiplicity() as u32)?;
                                }
                            }
                        }
                    }
                }
                if is_splat {
                    if let Some(name)=bindings.source.select(Some(0)) {
                        let material=&input.materials[name];
                        for (input_name,value) in &material.inputs {
                            let Some(binding)=value.attribute_binding() else {continue;};
                            let source=crate::splats::attribute(&splat_clouds[&key].metadata,&binding.attribute)?>>24;
                            let width = attribute_destination_width(input, name, input_name, programs.as_ref())?;
                            attributes::validate(&binding,width,source)?;
                        }
                    }
                }
                // Tracks write one material's record, so animated records are never shared.
                let mut retain = |material: materials::PendingMaterial, shared: bool| {
                    if !shared {
                        materials.push(material);
                        return materials.len() - 1;
                    }
                    *material_ids.entry(material.key()).or_insert_with(|| {
                        let index = materials.len();
                        materials.push(material);
                        index
                    })
                };
                let mut make_material = |source: Option<&gltf::Material<'_>>,
                                         slot: Option<usize>|
                 -> Result<usize> {
                    let Some(name) = bindings.source.select(slot) else {
                        let material = if doc.is_some() {
                            let key=(asset_source.unwrap().0.clone(),source.and_then(|m|m.index()));
                            imported_materials[&key].clone()
                        } else {
                            materials::install_openpbr(&mut textures, input, None, base, &Default::default(), &attribute_names, false)?.0
                        };
                        return Ok(retain(material, true));
                    };
                    if let Some(&index) = native_ids.get(name) {
                        return Ok(index);
                    }
                    // Interior records are unique to the binding, including authored programs.
                    let mut retain_surface = |mut material: materials::PendingMaterial, shared| {
                        if effects.path && stages[name].medium {
                            material.record.tag[2] |= vork_slang::registry::FLAG_INTERIOR_MEDIUM;
                        }
                        retain(material, shared && !stages[name].medium)
                    };
                    let index = if !stages[name].surface {
                        retain(materials::PendingMaterial::medium_boundary(), false)
                    } else if let Some(program) = bindings.programs.get(name) {
                        let programs = programs
                            .as_ref()
                            .context("material program was not compiled")?;
                        // Program images pack their table words into the input words.
                        let mut image_words = std::collections::BTreeMap::new();
                        let clay_images = programs.clay_images(program);
                        for image in &program.images {
                            if clay_images.is_some_and(|used| !used.contains(&image.input)) {
                                image_words.insert(image.input.clone(), 0);
                                continue;
                            }
                            let (view, sampler) = textures.program_image(image, base)?;
                            image_words.insert(image.input.clone(), textures.slot(view, sampler));
                        }
                        let (id, words) = programs.pack(program, &image_words, input, base)
                            .with_context(|| format!("materials.{name}.inputs: program {}", program.name))?;
                        let authored = &input.materials[name];
                        // Equal initial cells do not make distinct mutable grids aliases.
                        let editable = options.previous_resources.is_some() && !stages[name].medium
                            && !stages[name].displacement && !animated_inputs.contains_key(name);
                        if editable {
                            signatures.insert(name.to_owned(), programs.binding_signature(program, id)?);
                        }
                        let unique_inputs=editable || animated_inputs.contains_key(name) || authored.inputs.values().any(|value|
                            matches!(value,vork_scene::v2::Input::Grid(binding) if computed_attribute_sources.contains(&binding.grid)));
                        let mut material = materials::PendingMaterial::program(
                            id,
                            authored.double_sided,
                        );
                        material.record.extra[0] = f32::from_bits(authored.priority as u32);
                        // Whole-unit effects survive edits to any material input word.
                        let unit = programs.compiled_surface(id).capabilities;
                        if unit.lit { material.record.tag[2] |= FLAG_LIT_HOOK; }
                        if unit.lit_reads_direction { material.record.tag[2] |= vork_slang::registry::FLAG_LIT_READS_DIRECTION; }
                        if unit.lit_ignores_rgb && !crate::proofs::Group::Response.disabled() {
                            material.record.tag[2] |= FLAG_LIT_IGNORES_RGB;
                        }
                        if unit.lit && !unit.lit_reflects && !crate::proofs::Group::Response.disabled() {
                            material.record.tag[2] |= FLAG_TERMINAL_LIT;
                        }
                        if !crate::proofs::Group::Response.disabled() && !unit.opacity && !unit.scattering && !unit.transmission && !unit.lit && !unit.hair && !unit.lobes {
                            material.record.tag[2] |= vork_slang::registry::FLAG_NO_SURFACE_SCATTER;
                        }
                        if unit.dependencies.surface_differentials {
                            material.record.tag[2] |= vork_slang::registry::FLAG_SURFACE_DIFFERENTIALS;
                        }
                        // A bounded blend's effects include every leaf, independent of its weights.
                        if !unit.opacity && !unit.transmission && (!unit.lobes || unit.blend_lobes.is_some())
                            && !unit.lit && !unit.hair && !unit.dependencies.trace
                        {
                            material.record.tag[2] |= vork_slang::registry::FLAG_OPAQUE_BLOCKER;
                        }
                        let capabilities = programs.capabilities(program)?;
                        // A lit hook can replace the closure after surface evaluation.
                        material.zero_program_absorption_depth = !crate::proofs::Group::Constant.disabled() && capabilities.zero_surface_transmission_depth && !unit.lit;
                        material.zero_surface_metal = capabilities.zero_surface_metal && !unit.lit;
                        if let Some(rgb) = capabilities.constant_emission.filter(|_| !unit.dependencies.trace) {
                            material.install_program_emission(rgb);
                        } else if capabilities.emission {
                            material.set_emission_guide(programs.emission_guide(program));
                        }
                        material.hair=programs.is_hair(program);
                        material.physical_hair=programs.is_physical_hair(program);
                        material.response_program = if capabilities.scattering {crate::forward_variant::FEATURE_SCATTERING} else {0}
                            | if capabilities.anisotropy {crate::forward_variant::FEATURE_ANISOTROPY} else {0}
                            | if capabilities.coat_anisotropy {crate::forward_variant::FEATURE_COAT_ANISOTROPY} else {0}
                            | if capabilities.film {crate::forward_variant::FEATURE_FILM} else {0}
                            | if capabilities.coat {materials::FEATURE_COAT} else {0}
                            | if capabilities.fuzz {materials::FEATURE_FUZZ} else {0}
                            | if capabilities.tint {materials::FEATURE_TINT} else {0}
                            // The surface stage's lobe is proven. A reflecting lit stage's
                            // closure has no such proof, so it keeps the lobe possible.
                            | if capabilities.subsurface || capabilities.lit_reflects {crate::forward_variant::FEATURE_SUBSURFACE} else {0}
                            | if capabilities.weighted_ior {materials::FEATURE_WEIGHTED_IOR} else {0};
                        if !programs.is_hair(program) && (crate::proofs::Group::Coverage.disabled() || capabilities.opacity || capabilities.transmission) {
                            material.integrate_opacity(authored.opacity, capabilities.transmission, programs.coverage_varies(program));
                        }
                        material.program_coverage = Some(if !capabilities.opacity {
                            materials::ClosestCoverage::Full
                        } else if programs.zero_coverage(program) {
                            material.install_program_zero_coverage();
                            materials::ClosestCoverage::Empty
                        } else {
                            materials::ClosestCoverage::Filtered
                        });
                        if material.surface_coverage() && programs.fractional_coverage(program) {
                            material.record.tag[2] |= vork_slang::registry::FLAG_FRACTIONAL_COVERAGE;
                        }
                        material.lobes = capabilities.lobes;
                        material.lit = capabilities.lit;
                        material.source_emission = capabilities.emission;
                        // Replaying a Blend for hit emission cannot contribute if every leaf is dark.
                        if !crate::proofs::Group::Constant.disabled() && !capabilities.emission && !unit.dependencies.trace {
                            material.record.tag[2] |= vork_slang::registry::FLAG_NO_PROGRAM_EMISSION;
                        }
                        let cached = if !crate::proofs::Group::Constant.disabled() && effects.path && program.buffers.is_empty() && !animated_inputs.contains_key(name) {
                            programs.compiled_surface(id).constant_surface(&crate::programs::abi(), &words)
                        } else { None };
                        if cached.is_some() {
                            material.record.tag[2] |= vork_slang::registry::FLAG_CONSTANT_SURFACE;
                        }
                        let mut optical = None;
                        if capabilities.transmission && !crate::proofs::Group::Constant.disabled() {
                            let proof = boundary_answers.entry(id).or_insert_with(||
                                programs.compiled_surface(id).constant_boundary(&crate::programs::abi()));
                            match proof {
                                Some(vork_slang::BoundaryFacts::NoSolid) =>
                                    material.record.tag[2] |= vork_slang::registry::FLAG_NO_SOLID_BOUNDARY,
                                Some(vork_slang::BoundaryFacts::Optical(words)) => {
                                    material.record.tag[2] |= vork_slang::registry::FLAG_CONSTANT_BOUNDARY;
                                    // A fully covered solid with a fixed, non-unit bulk IOR
                                    // cannot supply a straight null crossing. The shadow ray
                                    // can stop before retaining the hit for closure evaluation.
                                    if !unit.opacity && !unit.dependencies.trace
                                        && vork_slang::registry::optical_blocks_straight_crossing(words)
                                    {
                                        material.record.tag[2] |= vork_slang::registry::FLAG_OPAQUE_BLOCKER;
                                    }
                                    optical = Some(*words);
                                }
                                None => {}
                            }
                        }
                        let record = ProgramMaterialWords {
                            slots: callable_slots[id as usize - 1],
                            lit: unit.lit,
                            cached,
                            optical,
                            inputs: words,
                        };
                        material.record.tag[3] = if unique_inputs {
                            record.append(&mut material_words)
                        } else {
                            *word_offsets.entry((id, record.inputs.clone()))
                                .or_insert_with(|| record.append(&mut material_words))
                        };
                        if animated_inputs.contains_key(name) {
                            animated_program_records.insert(material.record.tag[3], record);
                        }
                        retain_surface(material, !unique_inputs)
                    } else {
                        let animated = animated_inputs.get(name);
                        let editable = options.previous_resources.is_some() && !stages[name].medium && animated.is_none();
                        let (material, signature) = materials::install_openpbr(
                            &mut textures,
                            input,
                            Some(name),
                            base,
                            animated.unwrap_or(&Default::default()), &attribute_names, editable,
                        )?;
                        if let Some(signature) = signature { signatures.insert(name.to_owned(), signature); }
                        retain_surface(material, !editable && animated.is_none())
                    };
                    native_ids.insert(name.to_owned(), index);
                    Ok(index)
                };
                let mut map = Vec::new();
                let mut needs_default = false;
                if is_splat {
                    map.push(make_material(None,Some(0))?);
                } else if let Some((_, slots)) = native_mesh {
                    for slot in 0..slots.len().max(1) {
                        map.push(make_material(None, Some(slot))?);
                    }
                } else {
                    let document=doc.as_ref().context("asset requires a glTF document")?;
                    // The prepass uses reachability to install imported surfaces.
                    // Recompute it only for a new material range.
                    let reachable = imported_material_slots(document, selected.unwrap(), &bindings.source.node_slots);
                    needs_default = reachable.contains(&None);
                    for material in document.materials() {
                        // Keep glTF's document indices for the geometry uploader;
                        // unreachable slots are never read and need no installation.
                        map.push(if reachable.contains(&material.index()) {make_material(Some(&material),material.index())?} else {0});
                    }
                    for slot in map.len()..bindings.source.slots.len() {
                        map.push(if reachable.contains(&Some(slot)) { make_material(None, Some(slot))? } else { 0 });
                    }
                }
                let default = if native_mesh.is_some() || is_splat {
                    map.first().copied().context("native mesh requires material slots")?
                } else if needs_default {
                    make_material(None,None)?
                } else {0};
                let range = (map, default, std::sync::Arc::new(bindings.source));
                material_ranges.insert(material_key, range.clone());
                range
            };
            if !native_program_materials.is_empty()
                || !clay_glass.is_empty() || !imported_glass_names.is_empty()
                || material_map.iter().chain([&default_material]).any(|&id| materials.get(id).is_some_and(materials::PendingMaterial::known_solid_transmission))
            {
                authored_material_sources.insert(node_id, std::sync::Arc::clone(&material_source));
            }
            let node_slots = &material_source.node_slots;
            let bound_material = |slot: Option<usize>| {
                if native_mesh.is_some_and(|(_, slots)| slots.is_empty()) {
                    default_material
                } else {
                    slot.map_or(default_material, |index| material_map[index])
                }
            };
            // Bind geometry is immutable even for animated instances. Only
            // the asset binding, palettes and frame outputs are instance-private.
            let animated = asset_animated;
            let geometry_key = (
                key.clone(),
                animated,
                native_binding.as_ref().map(|binding| binding.joints.len()),
                // Imported UVs are packed according to the effective material.
                // Reuse geometry only when its source-to-packed mapping agrees.
                doc.as_ref().map(|doc| {
                    let layout = |slot: Option<usize>| {
                        let id = slot.map_or(default_material, |index| material_map[index]);
                        materials.get(id).map_or([0, 1], |m| m.uv_sources)
                    };
                    let base: Vec<_> = doc.materials().map(|m| layout(m.index())).chain([layout(None)]).collect();
                    (base, node_slots.uv_overrides(layout))
                }),
            );
            if let Some(range) = geometry_ranges.get(&geometry_key) {
                for i in range.clone() {
                    let source = &draws[i];
                    draws.push(Draw {
                        curves: source.curves.clone(),
                        curve_attribute_stride: source.curve_attribute_stride,
                        procedural_points: source.procedural_points.clone(),
                        pulled_points: source.pulled_points,
                        point_placement: source.point_placement,
                        implicit: source.implicit.clone(),
                        sort_order: 0,
                        vertices: source.vertices.clone(),
                        attributes: source.attributes.clone(),
                        layout: source.layout,
                        uv_sets: source.uv_sets,
                        exit_geometry: source.exit_geometry.clone(),
                        exit_bvh: source.exit_bvh.clone(),
                        indices: source.indices.clone(),
                        refit_indices: source.refit_indices.clone(),
                        geometry_page: source.geometry_page,
                        triangle_source: source.triangle_source,
                        vertex_offset: source.vertex_offset,
                        index_offset: source.index_offset,
                        count: source.count,
                        vertex_count: source.vertex_count,
                        ray_nonopaque: false,
                        ray_corners: None,
                        material: bound_material(node_slots.slot(source.gltf_node.0, source.material_slot)),
                        material_slot: source.material_slot,
                        object,
                        instances: object..object + 1,
                        sort_stride: 1,
                        local: source.local,
                        gltf_node: source.gltf_node.clone(),
                        gltf_path: source.gltf_path.clone(),
                        primitive_start: source.primitive_start,
                        center: source.center,
                        bounds: source.bounds,
                        generated_bounds: source.generated_bounds,
                        computed: source.computed,
                        displacement: None,
                        final_stage: None,
                        displacement_leader: None,
                        deform: source.deform.as_ref().map(|d| {
                            let mut d = d.clone();
                            d.asset = asset_id;
                            if let Some(binding) = &native_binding {
                                d.native = Some(std::sync::Arc::clone(binding));
                            }
                            d
                        }),
                    });
                }
                roots.push(MeshRoot {
                    node: node_id,
                    subtree_placement: None,
                    local: Mat4::IDENTITY,
                    time_offset: 0.,
                    instance_index: None,
                    imported_visibility: constants::RAY_VISIBILITY_ALL,
                    imported_pose: None,
                    closed_solid: false,
                });
                continue;
            }
            let draw_start = draws.len();
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            let mut import = import::GeometryUpload {
                node_name: &node.node.name,
                soft_visuals,
                attribute_names: &attribute_names,
                evaluated_layout,
                stream_layout,
                asset: asset_id,
                animated: asset_animated,
                usd: asset_source.is_some_and(|(path, ..)| crate::import::usd::is_file(path.as_ref())),
                r,
                rays: geometry_rays,
                retained: options.previous_resources.is_some(),
                buffers: &buffers,
                draws: &mut draws,
                object,
                node_slots,
                material_map: &material_map,
                materials: &materials,
                default: default_material,
                pages: &mut geometry_pages,
                placeholder: &placeholder,
                min: &mut min,
                max: &mut max,
                rigid_primitives: rigid_primitives.entry(key.clone()).or_default(),
                path: import::NodePath::default(),
            };
            if sphere_cloud {
                let (name,materials) = native_mesh.unwrap();
                let displaces=materials.iter().any(|name|stages.get(name).is_some_and(|stage|stage.displaces()));
                crate::procedural_points::upload_points(&mut import,input,name,&buffer_data,displaces)
                    .with_context(|| format!("node {:?}, analytic point upload", node.node.name))?;
            } else if is_splat {
                crate::splats::upload(&mut import,&splat_clouds[&key])?;
            } else if path_curves {
                crate::curves::upload(&mut import,input,native_mesh.unwrap().0,&buffer_data,!effects.path)?;
            } else if let Some(geometry) = geometry {
                let (name, _) = native_mesh.expect("native geometry has a mesh node");
                let source = &input.geometry[name.as_str()];
                let deform = if let Some(binding) = &native_binding {
                    let skin = match &node.node.kind {
                        NodeKind::Mesh { skin, .. } => skin.as_ref(),
                        _ => None,
                    };
                    buffers::deformation(
                        r,
                        &buffer_data,
                        source,
                        skin,
                        geometry,
                        std::sync::Arc::clone(binding),
                    )?
                } else {
                    None
                };
                let groups = buffers::groups(source, geometry.indices.len())?;
                import.upload(
                    geometry,
                    point_memory.as_ref().map(|memory| (memory, &mut expanded_point_budget)),
                    deform,
                    default_material,
                    (0, String::new()),
                    Mat4::IDENTITY,
                )?;
                if import.draws.len() > draw_start {
                    let upload = import.draws.pop().unwrap();
                    for (range, slot) in groups {
                        if range.is_empty() {
                            continue;
                        }
                        let mut draw = upload.clone();
                        draw.point_placement = shared_points.then(|| source.point_shape());
                        draw.index_offset += (range.start * std::mem::size_of::<u32>()) as u64;
                        if !geometry.shared_point_shape { draw.count = range.len() as u32; }
                        draw.primitive_start = (range.start / 3) as u32;
                        draw.bounds = if geometry.shared_point_shape { geometry.bounds } else { geometry.range_bounds(range) };
                        draw.center = (draw.bounds.0 + draw.bounds.1) * 0.5;
                        draw.material = bound_material(Some(slot));
                        draw.material_slot = Some(slot);
                        import.draws.push(draw);
                    }
                }
            } else if let Some(doc) = doc {
                import.upload_selected(doc, selected.unwrap())?;
            }
            // Light- or camera-only glTF assets are valid and draw nothing.
            ensure!(
                draws.len() == draw_start || (min.is_finite() && max.is_finite()),
                "glTF geometry has no finite bounds"
            );
            geometry_ranges.insert(geometry_key, draw_start..draws.len());
            roots.push(MeshRoot {
                node: node_id,
                subtree_placement: None,
                local: Mat4::IDENTITY,
                time_offset: 0.,
                instance_index: None,
                imported_visibility: constants::RAY_VISIBILITY_ALL,
                imported_pose: None,
                closed_solid: false,
            });
        }
        // Check the effective draw material, including asset overrides and reused geometry.
        for draw in &draws {
            let material = &materials[draw.material];
            let missing = material.uv_sets() & !draw.uv_sets;
            if missing == 0 { continue; }
            let uv = material.uv_sources[missing.trailing_zeros() as usize];
            let node_id = roots[draw.object as usize].node;
            let node = &nodes[node_id].node;
            if let NodeKind::Asset { file, materials: overrides, nodes } = &node.kind
                && let Some(key) = &asset_keys[node_id]
            {
                if crate::import::usd::is_file(file.as_ref()) {
                    bail!("USD asset {file:?}, prim {}: the effective material reads UV set {uv}, which the geometry lacks. Author primvars:st for UV set 0 or change the material binding.", draw.gltf_node.1);
                }
                let ((doc, ..), ..) = &*decoded_assets[key].0;
                let doc = doc.as_ref().context("missing glTF document")?;
                let mesh = doc.nodes().nth(draw.gltf_node.0).and_then(|node| node.mesh())
                    .context("missing imported glTF mesh")?;
                let fbx = crate::import::fbx::is_file(file.as_ref());
                let names = |bindings| -> Result<Option<String>> {
                    let (slots, default) = asset_material_slots(bindings, Some(doc), doc.materials().len(), fbx)?;
                    Ok(draw.material_slot.map_or(default, |slot| slots[slot].clone()))
                };
                let local = nodes.get(&format!("#{}", draw.gltf_node.0))
                    .map(|n| names(&n.materials)).transpose()?.flatten();
                let name = local.or(names(overrides)?).unwrap_or_else(|| match draw.material_slot {
                    Some(slot) => doc.materials().nth(slot).and_then(|m| m.name()).map_or_else(
                        || format!("#{slot}"), |name| format!("{name:?} (#{slot})")),
                    None => "default".into(),
                });
                let mesh_name = mesh.name().map_or_else(
                    || format!("#{}", mesh.index()), |name| format!("{name:?} (#{})", mesh.index()),
                );
                bail!("glTF asset {file:?}, mesh {mesh_name}, material {name} reads TEXCOORD_{uv}, which the primitive lacks; add that UV set or change the texture binding");
            }
            bail!("a material texture reads TEXCOORD_{uv} (uv{uv}), which its geometry lacks; add that UV set to the geometry or change the texture binding");
        }
        drop(decoded_assets);
        drop(decoded);
        drop(splat_clouds);
        if geometry_rays {
            let budget = crate::rt::blas_triangle_budget(&r.device.limits());
            #[cfg(feature = "test-support")]
            let test_limit = std::env::var_os("VORK_TEST_BLAS_TRIANGLE_LIMIT")
                .map(|value| {
                    value.to_str().context("expected a BLAS triangle limit")?
                        .parse::<std::num::NonZeroU32>().context("expected a positive BLAS triangle limit")
                })
                .transpose()?;
            #[cfg(feature = "test-support")]
            let budget = test_limit.map_or(budget, |limit| budget.min(limit.get()));
            let index_budget = budget * 3;
            if draws.iter().any(|draw| draw.count > index_budget) {
                let mut parts = Vec::with_capacity(draws.len());
                for draw in draws {
                    if draw.count <= index_budget || draw.procedural_points.is_some() || draw.curves.is_some()
                        || draw.exit_geometry.as_ref().is_some_and(|g| !g.point_centers.is_empty()) {
                        parts.push(draw);
                        continue;
                    }
                    ensure!(index_budget > 0, "device cannot build one ray triangle");
                    #[cfg(feature = "test-support")]
                    let first_part = parts.len();
                    for start in (0..draw.count).step_by(index_budget as usize) {
                        let mut part = draw.clone();
                        part.count = (draw.count - start).min(index_budget);
                        part.index_offset += u64::from(start) * 4;
                        part.primitive_start += start / 3;
                        parts.push(part);
                    }
                    #[cfg(feature = "test-support")]
                    if test_limit.is_some() {
                        for part in &parts[first_part..] {
                            let _ = writeln!(std::io::stderr(), "test BLAS part {} {}", part.primitive_start, part.count / 3);
                        }
                    }
                }
                draws = parts;
            }
        }
        buffers::instances(&nodes, &mut roots, &mut objects, &mut draws, &buffer_data, point_placements)?;
        let mut refused_geometry_effects = std::collections::BTreeSet::new();
        for draw in &mut draws {
            let node = &nodes[roots[draw.object as usize].node].node;
            if let NodeKind::Mesh { geometry, .. } = &node.kind {
                draw.computed = crate::computed_geometry::dynamic(input, &input.geometry[geometry]);
            } else if let Some(paths)=options.admitted.soft_visuals.get(&node.name) {
                draw.computed=paths.contains_key(&draw.gltf_node.1);
            }
        }
        // Segmentation IDs are authored metadata, independent of transform slots.
        let mut segmentation = buffers::SegmentationIds::new(input, &buffer_data)?;
        let mut imported_nodes = buffers::ImportedNodes::default();
        let source_roots = std::mem::take(&mut roots);
        let source_objects = std::mem::take(&mut objects);
        if nodes.iter().any(|node| matches!(node.node.kind, NodeKind::Node { instances: Some(_) })) {
            let limits = r.device.limits();
            let limit = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size)
                / size_of::<GpuObject>() as u64;
            let mut rows = 0_u64;
            for draw in &draws {
                rows += draw.instances.len() as u64;
                ensure!(rows <= limit.min(u32::MAX as u64),
                    "subtree {:?}: {rows} render placements exceed object storage capacity ({} rows); reduce the geometry instance count",
                    nodes[source_roots[draw.object as usize].node].node.name, limit.min(u32::MAX as u64));
            }
            roots.try_reserve_exact(rows as usize)?;
            objects.try_reserve_exact(rows as usize)?;
        }
        for draw in &mut draws {
            let node = source_roots[draw.object as usize].node;
            let imported = imported_nodes.resolve(node, &nodes[node].node, &draw.gltf_path, &mut links)?;
            let imported_visibility = imported.visibility;
            let object_groups = imported.groups;
            let draw_id = segmentation.prepare(node, &draw.gltf_path, &imported, &nodes, &buffer_data)?;
            let first = objects.len() as u32;
            for original in draw.instances.clone() {
                let mut root = source_roots[original as usize].clone();
                let id = draw_id.instance(root.instance_index)?;
                root.imported_visibility = imported_visibility;
                root.imported_pose = draw.deform.as_ref().and_then(|d| d.asset.map(|asset| (asset,d.node)));
                root.local *= draw.local;
                let world = nodes[root.frame()].world * root.local;
                let mut value = source_objects[original as usize];
                value.model = world;
                value.previous_model = world;
                value.next_model = world;
                value.opacity[1] = id as f32;
                value.metadata[3] = root.instance_index.unwrap_or(0);
                value.metadata[0] = object_groups;
                value.metadata[1] =
                    (if buffers::node_collapsed(&nodes, node) {0} else {buffers::node_visibility_mask(&nodes, node)}) & root.imported_visibility | buffers::node_matte_flags(&nodes,node);
                objects.push(value);
                roots.push(root);
            }
            draw.object = first;
            draw.instances = first..objects.len() as u32;
        }

        // A scene edit reinstalls these records. Animated imported visibility and
        // computed placements retain the per-event traversal. A surface samples
        // a transmission event only through a transmissive (or hair) response,
        // so without one an object's transmission visibility reaches no event.
        let event_mask = connection_events(draws.iter().any(|draw|
            materials[draw.material].transmissive || materials[draw.material].hair));
        let fixed_visibility = !animation.targets().any(|target| matches!(target,
            vork_scene::TrackTarget::Node {property:vork_scene::NodeProperty::Visibility(_),..}
            | vork_scene::TrackTarget::Imported {property:vork_scene::NodeProperty::Visibility(_),..}));
        let root_mask = |root: &MeshRoot| buffers::node_visibility_mask(&nodes, root.node) & root.imported_visibility;
        let fixed_roots = fixed_visibility && roots.iter().all(|root| {
            root.imported_pose.is_none() && !nodes[root.node].dynamic
                && !crate::compute::places_instances(input,&nodes[root.node].node)
        });
        let shared_connection_visibility = fixed_roots
            && roots.iter().all(|root| rays_agree(root_mask(root), event_mask));
        // Shadow connections see both faces. A replayed continuation's closest
        // hit gives the same blocker only when its ray mask and sidedness agree
        // for every object either ray can see.
        let shared_lamp_visibility = fixed_roots
            && roots.iter().all(|root| rays_agree(root_mask(root), REPLAY_VISIBILITY))
            && draws.iter().all(|draw| materials[draw.material].record.tag[2] & constants::FLAG_DOUBLE_SIDED != 0
                || draw.instances.clone().all(|object| root_mask(&roots[object as usize]) & REPLAY_VISIBILITY == 0));
        timing.begin("plan transport and draw layouts");
        let object_ids = segmentation.metadata();
        let mut static_resources = StaticResources::default();
        let uploaded_pages = static_resources.upload_geometry_pages(
            geometry_pages, options.previous_resources.as_ref(), &r.device, &r.errors, geometry_rays,
            expanded_point_budget.device_room(r.device_memory),
        )?;
        for draw in &mut draws {
            if let Some(page) = draw.geometry_page {
                let [attributes, vertices, indices] = &uploaded_pages[page];
                draw.vertices = vertices.clone();
                draw.attributes = attributes.clone();
                draw.indices = indices.clone();
            }
        }
        drop(uploaded_pages);
        for (index, node) in embedded.iter().enumerate() {
            ensure!(
                node_names
                    .insert(node.node.name.clone(), nodes.len() + index)
                    .is_none(),
                "imported node name {:?} is ambiguous",
                node.node.name
            );
        }
        // Imported asset cameras remain selectable, but do not make the authored
        // scene camera ambiguous. Authored nodes precede imports for default selection.
        let authored_camera_count = nodes
            .iter()
            .filter(|n| matches!(n.node.kind, NodeKind::Camera { .. }))
            .count();
        for node in &mut embedded {
            if let Some((asset, _, _, _)) = node.embedded { node.dynamic |= assets[asset].animated(); }
        }
        nodes.extend(embedded);
        if !imported_camera_materials.is_empty() {
            let imported: vork_scene::Scene=serde_json::from_value(serde_json::json!({"version":2,"nodes":[],"materials":imported_camera_materials,"render":{"resolution":render.resolution}}))?;
            let camera_views=crate::camera_program::views(input,&nodes,&animation,&options.initial_time,&planned_image_order);
            let mut added=crate::camera_program::install(r,&imported,&mut nodes,base,&camera_views)?;
            for camera in &mut added {camera.offset=material_words.len();material_words.extend_from_slice(&camera.words);}
            camera_programs.extend(added);
            slang.camera=Some(std::sync::Arc::new(crate::camera_program::native(&mut camera_programs)));
        }
        // Resolve only the omitted start camera, after buffers and clips are compiled.
        // Use the same ordered layer sampling as every rendered frame.
        if render.camera.is_none() {
            render.camera = animation.start_camera(&render, &options.initial_time);
        }
        let camera = nodes
            .iter()
            .position(|n| {
                matches!(n.node.kind, NodeKind::Camera { .. })
                    && render
                        .camera
                        .as_deref()
                        .is_none_or(|name| n.node.name == name)
            })
            .context("install requires a camera matching render.camera")?;
        ensure!(
            render.camera.is_some() || authored_camera_count <= 1,
            "a scene with {authored_camera_count} authored cameras requires render.camera, --set camera=NAME, or a session render with \"set\":{{\"camera\":\"NAME\"}}"
        );
        // Instances with a time offset phase animated materials as they phase motion:
        // each (record, offset) pair gets its own record copy, written at time + offset.
        let material_inputs = animation.material_inputs();
        let animated: std::collections::BTreeSet<usize> = material_inputs
            .iter()
            .filter_map(|(material, _)| native_ids.get(material).copied())
            .collect();
        let mut phased = std::collections::BTreeMap::<(usize, u32), usize>::new();
        for draw in draws.iter().filter(|d| animated.contains(&d.material)) {
            for object in draw.instances.clone() {
                let offset = roots[object as usize].time_offset;
                if offset != 0. {
                    phased
                        .entry((draw.material, offset.to_bits()))
                        .or_insert_with(|| {
                            let mut material = materials[draw.material].clone();
                            if material.record.tag[0] != 0 {
                                let record = &animated_program_records[&material.record.tag[3]];
                                material.record.tag[3] = record.append(&mut material_words);
                            }
                            materials.push(material);
                            materials.len() - 1
                        });
                }
            }
        }
        // Material tracks write the record of their material, wherever it is used.
        {
            let records: Vec<_> = materials.iter().map(|m| m.record).collect();
            let records: &[u8] = bytemuck::cast_slice(&records);
            for target in material_inputs {
                if matches!(input.materials[&target.0].implementation(), vork_scene::v2::MaterialImplementation::Source(_)) { continue; }
                let mut slots = vec![];
                if let Some(&slot) = native_ids.get(&target.0) {
                    slots.push((slot, 0.));
                    slots.extend(
                        phased
                            .iter()
                            .filter(|((s, _), _)| *s == slot)
                            .map(|(&(_, bits), &copy)| (copy, f32::from_bits(bits))),
                    );
                }
                let offsets: std::collections::HashMap<_, _> = slots.iter().copied().collect();
                let slots: Vec<usize> = slots.iter().map(|s| s.0).collect();
                let bindings = materials::track_targets((&target.0, &target.1), &slots, records)?
                    .into_iter()
                    .map(|(slot, parameter, value)| animation::MaterialBinding {
                        slot,
                        parameter,
                        storage: None, enum_tokens: None,
                        default: animation::Sample::numeric(value),
                        offset: offsets[&slot],
                    })
                    .collect();
                animation.bind_material(&target, bindings)?;
            }
        }
        // Non-OpenPBR consumers resolve words after the table's final placement.
        for target in animation.material_inputs() {
            if matches!(input.materials[&target.0].implementation(), vork_scene::v2::MaterialImplementation::Source(_)) {
                animation.bind_material(&target, vec![])?;
            }
        }
        animation.mark_nodes(&mut nodes, camera)?;
        buffers::validate_subtree_placement_tracks(&nodes, &animation)?;
        // A program's `time` input is its node's local time (rule 7), which programs cannot read yet:
        // a program that reads `time` under a node clock is refused with one line.
        for (index, node) in nodes.iter().enumerate().filter(|(index, _)| animation.under_clock(*index)) {
            let refuse = |what: String| anyhow::anyhow!("node {:?}: {what} reads time, and a program's time under a node clock is not in this release; key its inputs instead", node.node.name);
            let materials: Vec<&String> = match &node.node.kind {
                NodeKind::Mesh { materials, .. } => materials.iter().collect(),
                NodeKind::Asset { materials, nodes, .. } => vork_scene::AssetNodeOverrides::material_names(materials, nodes).collect(),
                _ => Vec::new(),
            };
            for material in materials {
                if let (Some(programs), Some(instance)) = (programs.as_ref(), programs::instance(input, material)?) {
                    if programs.reads_time(&instance) { return Err(refuse(format!("material {material:?}"))); }
                }
            }
            if let Some(program) = camera_programs.iter().find(|p| p.node == index && p.uses_time) {
                return Err(refuse(format!("camera material {:?}", program.material)));
            }
            if environment.node == Some(index) && environment.uses_time() { return Err(refuse("the environment program".into())); }
            if environment.node == Some(index) && medium.as_ref().is_some_and(|m| m.native.time_dependent) { return Err(refuse("the medium program".into())); }
        }
        let targets = crate::targets::Plan::compile(&mut nodes)?;
        for asset in &mut assets {asset.bind_rig_inputs(&targets);}
        animation.finish_asset_bindings()?;
        let mut samples = animation.samples();
        let mut values = crate::values::sample_storage(&nodes);
        let mut worlds = nodes.iter().map(|node| node.world).collect::<Vec<_>>();
        // Reference sampling coordinates use the canonical pose, including
        // camera targets, rather than the still call's seek time.
        let (probe_frame,probe_eyes) = if automatic_probes && render.settings.integrator.probe_volume().is_some() {
            let mut canonical_samples=animation.samples();
            let mut canonical_values=crate::values::sample_storage(&nodes);
            let mut canonical_worlds=worlds.clone();
            crate::values::sample_pose(&nodes,&assets,&animation,&targets,&environment,0.,
                &mut canonical_samples,&mut canonical_values,&mut canonical_worlds)?;
            let canonical_objects=objects.iter().zip(&roots).map(|(object,root)| {
                let mut object=*object;object.model=root.world(&canonical_worlds);object
            }).collect::<Vec<_>>();
            let eyes=nodes.iter().enumerate().filter(|(_,n)|matches!(n.node.kind,NodeKind::Camera {..}))
                .map(|(i,_)|canonical_worlds[i].w_axis.truncate()).collect::<Vec<_>>();
            (Some(crate::probes::placement::Frame::for_camera(&nodes[camera],canonical_worlds[camera],&draws,&canonical_objects,&render)),Some(eyes))
        } else {(None,None)};
        crate::values::sample_pose(&nodes, &assets, &animation, &targets, &environment, options.initial_time.clone(),
            &mut samples, &mut values, &mut worlds)?;
        for (node, world) in nodes.iter_mut().zip(&worlds) { node.world = *world; }
        if scene_inputs && !options.simulation_outputs_only && !render.settings.integrator.is_path()
            && !render.settings.center_lighting {
            let active = animation.camera_at_request(&options.initial_time, camera)?;
            let animated = animation.material_inputs();
            for program in &camera_programs {
                let index = program.node;
                let node = values[index].as_ref().unwrap_or(&nodes[index]);
                if animation.absent(&samples, index) || crate::camera_program::calibration_varies(program, node, &animated) {
                    continue;
                }
                if let Some(state) = &node.camera {
                    for [width, height] in crate::camera_program::view_resolutions(
                        input, &render, &planned_image_order, &node.node.name, index == active, index == camera,
                    ) {
                        let calibration = state.calibration(width as f32 / height as f32)?;
                        crate::camera_program::admit_raster_range(&render.settings, state, calibration,
                            worlds[index].w_axis.truncate())?;
                    }
                }
            }
        }
        // Object tables predate animation compilation; downstream bounds and probe
        // fitting must see the same evaluated placement as node/camera initialization.
        for (root, object) in roots.iter().zip(&mut objects) {
            let world = root.world(&worlds);
            object.model = world;
            object.previous_model = world;
            object.next_model = world;
        }
        // Asset contents were unknown during reservation. Opaque imports, and
        // imports without shadowed lights, retain the original shadow
        // representation after material decoding.
        let light_shadow_rays = crate::rt::installed_shadow_rays(&scene, &nodes);
        let connection_changed=transmitting_casters && (!nodes.iter().any(|node| shadowed_light(&node.node.kind)) || !draws.iter().any(|draw| {
            materials[draw.material].transmissive && draw.instances.clone().any(|object| {
                let id=roots[object as usize].node;
                buffers::node_visibility_mask(&nodes,id)&constants::RAY_SHADOW!=0
                    || crate::plan::shadow_visibility_animated(&nodes,id,&animation)
            })
        }));
        if connection_changed {
            promoted_transport=spatial_subsurface;
            if let Some(medium)=&mut medium {
                slang.medium=Some(std::sync::Arc::new(medium.native.clone()));
            }
            for view in std::iter::once(&mut render).chain(views.iter_mut()) {
                if let Some(raster)=view.settings.integrator.raster_mut() {
                    raster.shadow_method=scene.render.settings.integrator.shadow_method();
                }
            }
        }
        if !reflecting_lit_materials.is_empty() && views.iter().any(|view|
            view.settings.approximate_path_looks && view.settings.integrator.reflections()==Some(vork_scene::Reflections::Environment))
        {
            crate::warnings::approximated("lit_environment_reflections",
                serde_json::json!({"materials":reflecting_lit_materials,"stage":"lit","reflections":"environment"}),
                "Environment reflections shade reflecting lit outputs with world light. Use std/final or std/path for reflections of scene geometry.".into());
        }
        let limits = r.device.limits();
        // Captures share this installed light_plan. Media also consumes map transport.
        // The profile resolution is a quality floor. Large authored views and
        // captures need correspondingly sized maps, bounded by the actual GPU.
        let fibre_view_side=std::iter::once(render.resolution).flatten().max().unwrap_or(1);
        let mut light_plan = LightPlan::logical(&nodes, &limits, medium.is_some(), &animation.animated_radii(), render.settings.max_direct_lights)?;
        slang.no_local_surface_sources = light_plan.capacity() == 0;
        slang.flat_surface_lamps = light_plan.capacity() <= crate::passes::path::FLAT_LAMP_CAPACITY as usize;
        // Mesh rasterization cannot supply nominal controls for an analytic light body.
        effects.implicit |= effects.path && allocation_dependencies.controls() && light_plan.camera_spheres;
        if let Some(medium) = &mut medium {
            // Keep animated/imported reservations: an empty installed plan is
            // the proof, not the current frame's zero light count or energy.
            slang.medium=Some(std::sync::Arc::new(medium.native.clone()));
        }
        light_plan.blackbody = crate::light_temperature::table(r, &nodes)?;
        ensure!(r.device.features().contains(wgpu::Features::BUFFER_BINDING_ARRAY),
            crate::gpu_memory::DeviceLimit("shadow depth-bounds tables require buffer binding arrays on this backend".into()));
        // Thin and solid interfaces use the same scene continuation. Refine
        // transport against installed materials, independently of solid occupancy.
        let ray_refraction = requested_refraction && draws.iter().any(|draw| materials[draw.material].transmissive);
        slang.ray_refraction = ray_refraction;
        let mut ray_shadows = light_shadow_rays || ray_refraction || effects.probes || promoted_transport || program_trace || compute_trace;
        let mut rays = other_ray_options || ray_refraction || light_shadow_rays || promoted_transport || program_trace || compute_trace;
        // Refine imported reservations against the same decoded material table
        // used by the graph. Keep the preflight conservative only until here.
        // Mesh emission is a medium light source even when no other effect
        // requested scene rays. Reuse the installed source and hit tables.
        let medium_sources=medium.as_ref().is_some_and(|m|!m.native.scattering_free) && draws.iter().any(|draw| crate::emitters::has_sampleable_surface(draw)
            && materials[draw.material].physical_emitter() && draw.instances.clone().any(|object| {
                let root=&roots[object as usize];let node=root.node;
                let visible_track=std::iter::successors(Some(node),|&id|nodes[id].parent).any(|id|animation.targets().any(|target|matches!(target,
                    vork_scene::TrackTarget::Node {node,property:vork_scene::NodeProperty::Visibility(vork_scene::Ray::All)} if *node==nodes[id].node.name)));
                let imported_track=root.imported_pose.is_some() && animation.targets().any(|target|matches!(target,
                    vork_scene::TrackTarget::Imported {asset,property:vork_scene::NodeProperty::Visibility(vork_scene::Ray::All),..} if *asset==nodes[node].node.name));
                (buffers::node_visibility_mask(&nodes,node)&constants::RAY_VOLUME!=0 || visible_track)
                    && (root.imported_visibility&constants::RAY_VOLUME!=0 || imported_track)
                    && (objects[object as usize].metadata[1]&constants::RAY_VOLUME!=0
                        || visible_track || imported_track || nodes[node].dynamic)
            }));
        rays |= medium_sources;
        ray_shadows |= medium_sources;
        let transport_needed=allocation_dependencies.beauty || allocation_dependencies.coverage || allocation_dependencies.aovs
            || allocation_dependencies.catcher || (effects.implicit && !options.simulation_outputs_only);
        if !transport_needed {
            effects.path=false; effects.subsurface=false; effects.fibre=false;
            slang.ray_refraction=false; slang.connection_transmission=false;
            slang.medium=None;
        }
        // This is the lowered/compiled proof, including imported and program alpha.
        // Resolve it before choosing the shared opaque pipeline registry.
        slang.unit_ior = !crate::proofs::Group::Response.disabled() && materials.iter().all(|material|!material.weighted_ior());
        slang.unit_boundary_ior = !crate::proofs::Group::Response.disabled() && materials.iter().filter(|material|material.transmissive).all(|material|!material.weighted_ior());
        slang.no_gltf_tint = !crate::proofs::Group::Response.disabled() && materials.iter().all(|material|!material.gltf_tint());
        slang.native_curves = draws.iter().any(|draw|draw.curves.is_some());
        slang.triangle_flight &= !slang.native_curves;
        slang.procedural_hits = slang.native_curves || draws.iter().any(|draw|draw.procedural_points.is_some());
        for draw in &draws {
            let Some(points) = &draw.procedural_points else { continue };
            if !materials[draw.material].solid_transmission() { continue; }
            use crate::procedural_points::Primitive;
            match points.primitive {
                Primitive::Sphere => {}
                Primitive::Disc => anyhow::bail!("point_shape disc has no closed dielectric boundary; set geometry_thin_walled: true or use sphere points or a closed triangle mesh"),
                Primitive::Gaussian => anyhow::bail!("Gaussian splats have no closed dielectric boundary; use a closed triangle mesh or a thin-walled std/openpbr material"),
            }
        }
        slang.no_points = !draws.iter().any(|draw|draw.exit_geometry.as_ref().is_some_and(|g|!g.point_centers.is_empty()));
        let mut installed_materials: Vec<_> = materials.iter().map(materials::PendingMaterial::finish).collect();
        // Pick the stage from the original facts before widening the response keys.
        // Deferred dispersion uses the general spectral response even for otherwise base-only materials.
        use crate::slang_forward::SurfaceResponse;
        let response = materials::installed_features(&installed_materials);
        let has_subsurface = response & materials::FEATURE_SUBSURFACE != 0;
        let scattering_fits = environment::Environment::scattering_volume(r, scene_inputs, &installed_materials);
        slang.surface_response = if crate::proofs::Group::Stages.disabled() || response & materials::FEATURE_FILM != 0 {
            SurfaceResponse::Full
        } else if !dispersion_only && !crate::proofs::Group::Response.disabled() && slang.triangle_flight && !slang.procedural_hits
            && response & (materials::FEATURE_COAT | materials::FEATURE_FUZZ | materials::FEATURE_SUBSURFACE
                | materials::FEATURE_TRANSMISSION) == 0 {
            SurfaceResponse::Base
        } else {
            SurfaceResponse::NoFilm
        };
        if crate::proofs::Group::Response.disabled() {
            use crate::forward_variant::*;
            for material in &mut installed_materials {
                material.features |= FEATURE_COAT | FEATURE_FUZZ | FEATURE_TINT | FEATURE_FILM
                    | FEATURE_ANISOTROPY | FEATURE_COAT_ANISOTROPY | FEATURE_WEIGHTED_IOR;
            }
        }
        // Volume continuations can reach the carrier through its occupancy mask.
        // The general triangle traversal skips medium-only carriers. A volume
        // scatter consumes a bounce, so only actual surfaces can add null rounds.
        let triangle_transport = !crate::proofs::Group::Coverage.disabled() && slang.triangle_flight
            && !slang.procedural_hits && !program_trace && !crate::catcher::has_catchers(input);
        slang.opaque_transport_surfaces = triangle_transport && draws.iter().all(|draw| {
            let material = &installed_materials[draw.material];
            material.medium_boundary || (!material.surface_coverage && !materials[draw.material].transmissive)
        });
        slang.triangle_flight &= !slang.procedural_hits && !draws.iter().any(|draw| installed_materials[draw.material].medium_boundary);
        slang.native_triangle_closest = triangle_transport && slang.triangle_flight && !medium_sources;
        slang.closest_filter_programs = draws.iter().map(|draw| &installed_materials[draw.material])
            .filter(|material| material.closest_coverage == materials::ClosestCoverage::Filtered)
            .map(|material| material.program).collect();
        slang.camera_table_attributes = draws.iter().any(|draw| {
            let material = &installed_materials[draw.material];
            material.program == 0 && material.table_attribute_slots != 0
        });
        slang.surface_coverage = draws.iter().any(|draw|installed_materials[draw.material].surface_coverage);
        slang.evaluated_coverage = rays && draws.iter().any(|draw| {
            crate::rt::uses_evaluated_coverage(draw, &installed_materials[draw.material])
        });
        slang.attribute_coverage = attributes != 0 && draws.iter().any(|draw|installed_materials[draw.material].coverage_inputs == materials::CoverageInputs::Attribute);
        slang.connection_transmission = rays && (draws.iter().any(|draw|materials[draw.material].transmissive) || input.geometry.values().any(|g|matches!(g.topology,vork_scene::v2::Topology::Implicit)));
        // Field carriers are absent from the triangle ray masks. Their exact
        // crossing walk owns absorption; triangle containment cannot find them.
        slang.no_shadow_containment=!crate::proofs::Group::Constant.disabled() && !draws.iter().any(|draw| {
            if !materials[draw.material].solid_absorption() {return false;}
            let node=&nodes[roots[draw.object as usize].node].node;
            !matches!(&node.kind,NodeKind::Mesh {geometry,..} if matches!(input.geometry[geometry].topology,vork_scene::v2::Topology::Implicit))
        });
        // Reuse the proven overlap capacity before launching shader compilation.
        // Compute placement is not installed yet; reserve all domains when it
        // can change placements. Ordinary animation/deformation is already known.
        let shadow_solids=if rays {crate::passes::path::solids_for(&draws,&roots,|m|materials[m].solid_transmission())?} else {Default::default()};
        let pane_geometry = effects.path && slang.connection_transmission && slang.triangle_flight
            && !slang.procedural_hits && slang.medium.is_none() && slang.propagation.is_none()
            && draws.iter().any(|draw| materials[draw.material].pane_candidate()
                && draw.instances.clone().any(|row| shadow_solids.boundaries[row as usize] != u32::MAX)
                // Both pane crossings require constant vertex normals on the hit triangle.
                // Runtime geometry can acquire a flat face after installation.
                && (draw.computed || draw.deform.is_some()
                    || programs.as_ref().is_some_and(|p| p.displaces(materials[draw.material].record.tag[0]))
                    || draw.exit_geometry.as_ref().is_none_or(|geometry| {
                        let first = draw.primitive_start as usize * 3;
                        geometry.indices[first..first + draw.count as usize].chunks_exact(3).any(|face| {
                            let normal = geometry.vertices[face[0] as usize].NORMAL;
                            face[1..].iter().all(|&i| geometry.vertices[i as usize].NORMAL == normal)
                        })
                    })));
        // Retain the suns whose power can affect the installed Surface.
        let pane_suns: Vec<_> = light_plan.nodes.iter().copied().filter(|&id| {
            if !pane_geometry { return false; }
            let NodeKind::Light { shape: vork_scene::LightShape::Sun, .. } = &nodes[id].node.kind else { return false };
            let events = constants::RAY_DIFFUSE | constants::RAY_SPECULAR | constants::RAY_TRANSMISSION;
            let animated = nodes[id].dynamic;
            links.illuminates(id).all && links.shadowed_by(id).all && crate::rt::traces_shadows(&nodes[id].node.kind)
                && (animated || buffers::node_visibility_mask(&nodes, id) & events == events)
        }).collect();
        slang.pane_connection = pane_suns.iter().any(|&id| {
            let NodeKind::Light { energy, color, .. } = &nodes[id].node.kind else { unreachable!() };
            nodes[id].dynamic || lights::sun_powered(*energy, *color)
        });
        let pane_materials: Vec<bool> = if slang.pane_connection {
            materials.iter().map(|material| material.pane_candidate()).collect()
        } else { Vec::new() };
        // Retain the closure proof before compiling capacity-specialized shadows.
        use crate::passes::path::{SolidClosure, prove_solid_closure};
        let moving_positions = |draw: &Draw, node: usize| {
            if programs.as_ref().is_some_and(|p| p.displaces(materials[draw.material].record.tag[0])) {
                return None;
            }
            if draw.computed {
                let NodeKind::Mesh { geometry, .. } = &nodes[node].node.kind else { return None; };
                let g = &input.geometry[geometry];
                if g.count.is_some() || g.status.is_some() { return None; }
                return Some(draw.deform.is_some() || crate::computed_geometry::spatial(input, g));
            }
            Some(draw.deform.is_some())
        };
        let shadow_closure = prove_solid_closure(&shadow_solids, &draws, &roots, moving_positions);
        for (root, &owner) in roots.iter_mut().zip(&shadow_solids.owners) {
            root.closed_solid = matches!(shadow_closure.get(owner as usize), Some(SolidClosure::Closed));
        }

        let glass_material = |draw: &Draw| {
            let node = roots[draw.object as usize].node;
            let authored = authored_material_sources.get(&node)
                .and_then(|source| source.on_node(draw.gltf_node.0, draw.material_slot));
            let known = materials[draw.material].known_solid_transmission();
            if let Some(name) = authored {
                // The clay record can be shared by opaque, thin and solid
                // surfaces. Look up the authored binding in that profile.
                if render.settings.object_grey && input.materials[name].program == "std/openpbr" {
                    return clay_glass.contains(name).then_some(name);
                }
                return known.then_some(name);
            }
            match &nodes[node].node.kind {
                NodeKind::Asset { file, .. } => imported_glass_names.get(&(file.clone(), draw.material_slot)).map(String::as_str),
                _ => None,
            }
        };
        let validation_solids;
        let validation_closure;
        let (closure_solids, closure) = if rays && !render.settings.object_grey {
            (&shadow_solids, &shadow_closure)
        } else {
            // No ray queries are required to validate a mesh. Clay may also
            // omit the very glass that needs validation.
            validation_solids = crate::passes::path::solids_for_draws(&draws, &roots, |draw| glass_material(draw).is_some())?;
            validation_closure = prove_solid_closure(&validation_solids, &draws, &roots, moving_positions);
            (&validation_solids, &validation_closure)
        };
        if closure.iter().any(|value| matches!(value, SolidClosure::Open(_))) {
            for draw in &draws {
                if draw.implicit.is_some() || draw.exit_geometry.as_ref().is_none_or(|g| !g.point_centers.is_empty() && g.point_normals.is_empty()) {
                    continue;
                }
                if !draw.instances.clone().any(|row| {
                    let solid = closure_solids.boundaries[row as usize] as usize;
                    closure.get(solid).is_some_and(|value| value.open_on(draw))
                }) { continue; }

                let Some(material) = glass_material(draw) else { continue; };
                let node_id = roots[draw.object as usize].node;
                let node = &nodes[node_id].node;
                let object = if node.name.is_empty() {
                    crate::raster_admission::node_label("", node, &input.origins)
                } else {
                    format!("object `{}`", node.name)
                };
                crate::warnings::first_approximation("open_solid_transmission",
                    serde_json::json!({"node": node.name, "node_index": node_id, "material": material}),
                    format!("{object} uses solid glass material `{material}` on an open surface. Close the mesh, or set geometry_thin_walled: true for a single sheet."));
            }
        }
        // Prove absence of the contact/priority feature independently of the
        // conservative volume occupancy bound (open media may have finite faces).
        timing.begin("bound dielectric contact and shadow occupancy");
        let contact_solids=crate::passes::path::occupancy(&shadow_solids,&draws,&roots,&nodes,&objects,None,&animation,&targets).solids;
        slang.no_boundary_transactions=shadow_solids.count>0 && !nodes.iter().any(|n|crate::compute::places_instances(input,&n.node))
            && !input.geometry.values().any(|g|matches!(g.topology,vork_scene::v2::Topology::Implicit))
            && crate::passes::path::prove_plain_boundaries(&contact_solids,draws.iter().filter(|d|materials[d.material].solid_transmission())
                .map(|d|materials[d.material].record.extra[0].to_bits() as i32)).0;

        // Only absorbing domains enter containment. Clear transmitting solids
        // still need the closure proof above for camera occupancy, but must not
        // reserve shadow records (especially with unrelated compute placement).
        let contained=if shadow_solids.count==0 {Default::default()}
            else {crate::passes::path::solids_for(&draws,&roots,|m|materials[m].solid_absorption())?};
        slang.shadow_capacity=if nodes.iter().any(|n|crate::compute::places_instances(input,&n.node)) {contained.count}
            else {crate::passes::path::occupancy(&contained,&draws,&roots,&nodes,&objects,None,&animation,&targets).overlap};
        // The same installed fact selects both the candidate evaluator and
        // the hit tables it reads, including shadow-only raster views.
        let program_coverage = medium_sources
            || slang.full_candidate_inputs(programs.as_ref().and_then(|p|p.native.as_ref()).is_some_and(|p|p.capabilities.coverage))
            || (effects.fibre && rays);

        if let Some(medium)=&mut medium {
            medium.native.mesh_sources=medium_sources;
            // Imported lights are resolved here. Their shapes stay fixed across poses.
            medium.native.local_lights=nodes.iter().any(|node| matches!(
                node.node.kind, NodeKind::Light { shape: vork_scene::LightShape::Point
                    | vork_scene::LightShape::Spot | vork_scene::LightShape::Rectangle
                    | vork_scene::LightShape::Ellipse, .. }
            ));
            medium.native.punctual_lights=nodes.iter().any(|node| matches!(
                node.node.kind, NodeKind::Light { shape: vork_scene::LightShape::Point | vork_scene::LightShape::Spot, .. }
            ));
        }
        // Imported assets reserve possible light connections before their contents
        // are known. Enforce transport requirements only after that reservation
        // has been refined against the actual lights and material draws.
        ensure!(!light_shadow_rays || r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            crate::gpu_memory::DeviceLimit("effect unavailable: light shadows need hardware ray queries; use a ray-query capable adapter".into()));
        if promoted_transport {
            ensure!(r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY | crate::rt::HIT_BUFFER_FEATURES),
                crate::gpu_memory::DeviceLimit("surface transport needs mesh-thickness or RGB light-connection ray queries and hit buffers; use a GPU supporting ray queries".into()));

        }
        let coverage_hits = program_coverage || slang.evaluated_coverage;
        ensure!(!rays || !coverage_hits || r.device.features().contains(crate::rt::HIT_BUFFER_FEATURES), crate::gpu_memory::DeviceLimit("ray material visibility requires storage buffer binding arrays".into()));
        (slang.textures,slang.samplers)=textures.counts()?;
        let descriptor_elements=u64::from(slang.textures)+u64::from(slang.samplers)
            +u64::from(crate::passes::decoupled::EVALUATION_PAGES)
            +u64::from(constants::VISIBILITY_REFLECTION_WORDS)+u64::from(constants::RAY_HIT_BUFFERS)+crate::camera_native::TABLES.iter().map(|t|t.resources.len() as u64).sum::<u64>();
        ensure!(slang.samplers <= limits.max_binding_array_sampler_elements_per_shader_stage,
            crate::gpu_memory::device_limit("scene material samplers", format_args!("{} samplers",slang.samplers), format_args!("max_binding_array_sampler_elements_per_shader_stage={}",limits.max_binding_array_sampler_elements_per_shader_stage), "reuse material image samplers or reduce material image inputs"));
        ensure!(descriptor_elements <= u64::from(limits.max_binding_array_elements_per_shader_stage),
            crate::gpu_memory::device_limit("scene material/ray tables", format_args!("{descriptor_elements} descriptors"), format_args!("max_binding_array_elements_per_shader_stage={}",limits.max_binding_array_elements_per_shader_stage), "reduce material image inputs or geometry buffer pool sizes"));
        // The shared builtin registry is point-capable. Preserve the no-point
        // proof by using the scene-keyed registry for its lean hit variants.
        let builtin=!slang.procedural_hits && !slang.software_raster && !slang.no_points && propagation.is_none() && !spectral && camera_programs.is_empty() && slang.environment.is_none() && programs.is_none() && medium.is_none()
            && !ray_shadows && !slang.ray_refraction && !slang.connection_transmission && !slang.surface_coverage && !effects.denoise && !effects.probes && render.aovs.is_empty()
            && slang.attributes==0 && slang.textures==vork_slang::registry::MATERIAL_TEXTURE_CAPACITY && slang.samplers==vork_slang::registry::MATERIAL_SAMPLER_CAPACITY;
        // Material bindings can be prepared before kernel planning. The final
        // registry creates the same descriptor layout from these installed facts.
        let mat_layout=r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some("material"),entries:&pipelines::material_entries_for(slang.textures.max(1),slang.samplers.max(1))});
        for d in &draws {
            if let Some(a) = &d.deform {
                if a.native.is_none() {
                    assets[a.asset.expect("glTF deformation has an asset")].active = true;
                }
            }
        }
        timing.begin("pack material and slot tables");
        // One immutable storage array in the scene material table.
        // Keep a sentinel for scenes without geometry (zero-sized bindings are invalid).
        // Texture taps follow the program words; identical tap lists share words.
        let mut tap_offsets = std::collections::HashMap::<Vec<u32>, u32>::new();
        let mut records = Vec::with_capacity(materials.len().max(1));
        let mut surface_buckets = std::collections::HashMap::new();
        for (material, installed) in materials.iter().zip(&installed_materials) {
            use crate::forward_variant::*;
            let mut record = material.record;
            let features = installed.features;
            let possible = [
                features & FEATURE_COAT != 0, features & FEATURE_FUZZ != 0,
                features & FEATURE_FILM != 0, features & FEATURE_TRANSMISSION != 0,
                installed.subsurface, features & FeatureMask::from(SHADING_METAL) != 0
                    && !material.zero_surface_metal,
            ];
            let mask = possible.into_iter().enumerate().fold(0u8, |mask, (bit, on)| mask | (u8::from(on) << bit));
            // Group hits by callable and common material response.
            let variant = match mask { 0 | 32 | 1 | 33 | 40 | 48 => mask, _ => 63 };
            let program = if record.tag[2] & vork_slang::registry::FLAG_CONSTANT_SURFACE != 0 { 0 } else { record.tag[0] };
            let next_bucket = surface_buckets.len() as u32;
            let bucket = *surface_buckets.entry((program, variant)).or_insert(next_bucket);
            record.extra[3] = vork_slang::registry::pack_surface_bucket(bucket, installed.subsurface);
            // Every fact it reads is final here: programs, tracks and imports are installed.
            if crate::proofs::Group::Coverage.disabled() {
                record.tag[2] &= !vork_slang::registry::FLAG_OPAQUE_BLOCKER;
            }
            record.tag[2] &= !vork_slang::registry::FLAG_CONSTANT_PROGRAM_EMISSION;
            if material.emits() && material.constant_source_emission() {
                record.tag[2] |= vork_slang::registry::FLAG_CONSTANT_PROGRAM_EMISSION;
            } else if !material.emits() && record.tag[2] & vork_slang::registry::FLAG_GLTF_UNLIT == 0 {
                record.tag[2] |= vork_slang::registry::FLAG_DARK_SOURCE;
            }
            if material.null_connection() {record.tag[2] |= vork_slang::registry::FLAG_NULL_CONNECTION;}
            if !material.taps.is_empty() {
                let words: Vec<u32> = material.taps.iter().flatten().copied().collect();
                record.tag[1] = *tap_offsets.entry(words).or_insert_with_key(|words| {
                    let offset = material_words.len() as u32;
                    material_words.extend_from_slice(words);
                    offset
                });
            }
            records.push(record);
        }
        slang.gltf_dielectric_specular = crate::proofs::Group::Response.disabled() || records.iter().any(|record|
            record.tag[2] & vork_slang::registry::FLAG_GLTF_DIELECTRIC_SPECULAR != 0);
        slang.plan_surface_calls(transport.bound_surface_materials.iter()
            .filter_map(|name| native_ids.get(name)).map(|&index| &records[index]));
        if records.is_empty() {
            records.push(materials::MaterialRecord::zeroed());
        }
        let record_words =
            (records.len() * std::mem::size_of::<materials::MaterialRecord>() / 4) as u32;
        for camera in &mut camera_programs {
            let start=camera.offset;
            programs::bind_inputs(&mut animation,&camera.material,&camera.program.inputs,&mut material_words[start..start+camera.words.len()],record_words as usize+start,0.)?;
            if let Some(state)=&mut nodes[camera.node].camera {state.offset=record_words as usize+start;state.words.clone_from_slice(&material_words[start..start+camera.words.len()]);}
            camera.offset+=record_words as usize;
        }
        if let Some(primary)=&environment.primary {
            ensure!(!primary.spatial || (records.len()==1 && materials.is_empty()),"spatial environments require an empty geometry table");
            programs::bind_inputs(&mut animation,&primary.material,&primary.layout,
                &mut material_words[..primary.words.len()],record_words as usize,0.)?;
        }
        for (record, material) in records.iter_mut().zip(&materials) {
            if record.tag[0] != 0 {
                record.tag[3] += record_words;
            }
            if !material.taps.is_empty() {
                record.tag[1] += record_words;
            }
        }
        if let Some(medium) = &mut medium {
            #[cfg(not(any(test, feature="test-support")))]
            let force_general=false;
            #[cfg(any(test, feature="test-support"))]
            let force_general=options.test_force_general_media;
            let static_models = roots.iter().zip(&objects).map(|(root,object)|
                (!nodes[root.node].dynamic && root.imported_pose.is_none()).then_some(object.model)
            ).collect::<Vec<_>>();
            let volume_motion = !render.settings.pinhole_instant && (animation.has_shutter_animation()
                || crate::plan::effective_shutter(&render).is_some_and(|m| m.shutter > 0.));
            medium.mesh_words(&static_models, input, &draws, &roots, &native_ids, &buffer_data, |object| {
                match &nodes[roots[object as usize].node].node.kind {
                    NodeKind::Mesh { geometry, .. } => Some(&input.geometry[geometry]),
                    _ => None,
                }
            }, stages, qualified_media && !force_general, volume_motion).with_context(|| {
                let names=stages.iter().filter(|(_,stage)|stage.medium).map(|(name,_)|name.as_str())
                    .chain(environment.settings.medium.as_deref()).collect();
                format!("medium domains: {}",medium_use_sites(&scene.nodes,&names).join(", "))
            })?;
            if slang.medium.is_some() {
                slang.medium=Some(std::sync::Arc::new(medium.native.clone()));
            }
        }
        // Only lights explicitly consuming an IES asset retain source-knot data.
        // The material-word table is shared by every radiance consumer.
        let mut emitter_profiles=std::collections::HashMap::new();
        let mut profile_assets=std::collections::HashMap::<String,u32>::new();
        for (id,node) in nodes.iter().enumerate() {
            if let NodeKind::Light { shape, image: Some(name), .. } = &node.node.kind {
                if matches!(shape,vork_scene::LightShape::Environment) {continue;}
                let address=if let Some(address)=profile_assets.get(name) {*address} else {
                    let image=input.images.get(name).context("missing emitter profile image")?;
                    let file=image.file.as_ref().context("local emission profiles require an IES file")?;
                    let path=base.join(file);
                    let bytes = opened.files.source(&path).read().map_err(|error| crate::source_error(error.into(),
                        || vork_scene::v2::diagnostics::file_reference(&format!("{}.file", vork_scene::v2::diagnostics::member("images", name)), file, &path),
                        |error| error.context(format!("read emission profile {}",path.display()))))?;
                    let profile = crate::ies::parse(&bytes)
                        .map_err(|error| crate::texture_source::decode_context(error, "decode IES emission profile", &path))
                        .with_context(|| format!("images.{name}.file: expected LM-63 Type C photometry"))?;
                    let address=record_words+u32::try_from(material_words.len())?;
                    if effects.path { material_words.extend(profile.words()); }
                    profile_assets.insert(name.clone(),address);address
                };
                if !approximate_path_looks {
                    ensure!(render.settings.integrator.is_path(), "light {:?}.image ({name:?}): local IES emission requires a path integrator; raster sampled-emitter integration is not installed yet", node.node.name);
                }
                if effects.path {
                    emitter_profiles.insert(id,address);
                }
            }
        }
        let medium_base = record_words + material_words.len() as u32;
        if let Some(medium) = &mut medium {
            medium.words[14] = programs.as_ref().map_or(0, programs::Programs::callable_count);
            medium.words[17] = medium.words[14] + u32::try_from(medium.native.point_entries.len())?;
            material_words.extend_from_slice(&medium.words);
        }
        // Generated bounds are geometry data, shared across all instances. The
        // existing reserved object word addresses them in the retained table.
        let mut generated_offsets = std::collections::HashMap::new();
        let mut instance_attribute_rows = std::collections::HashMap::new();
        let mut material_attribute_sources = Vec::new();
        let reads_primitive_ids = compute_trace || programs.as_ref().is_some_and(|p| p.native.is_some());
        for (draw_index, draw) in draws.iter().enumerate() {
            let words = draw.bound_words();
            let point_attributes = point_columns.get(&roots[draw.object as usize].node);
            let provenance = (reads_primitive_ids && point_attributes.is_none() && draw.procedural_points.is_none() && !draw.pulled_points)
                .then_some(draw.exit_geometry.as_ref()).flatten();
            let source_ids = provenance.map(|geometry| {
                let first = draw.primitive_start as usize;
                &geometry.primitive_ids[first..first + draw.count as usize / 3]
            });
            // Pulled points keep the same primitive order as repeated spheres.
            let triangles_per_point = draw.exit_geometry.as_ref().filter(|g| g.shared_point_shape)
                .map(|g| (g.indices.len() / 3) as u32);
            let (id_mode, id_words) = if let Some(triangles) = triangles_per_point.as_ref() {
                (vork_slang::registry::PRIMITIVE_ID_POINT, std::slice::from_ref(triangles))
            } else if draw.curves.is_none() {
                source_ids.map_or((PRIMITIVE_ID_EXPLICIT, &[][..]), primitive_id_row)
            } else {
                (PRIMITIVE_ID_EXPLICIT, source_ids.unwrap_or_default())
            };
            let provenance = provenance.filter(|_| id_mode != PRIMITIVE_ID_LOCAL);
            let identity=provenance.or_else(||draw.exit_geometry.as_ref().filter(|g|g.shared_point_shape))
                .map(|geometry|(false,std::sync::Arc::as_ptr(geometry) as usize,draw.primitive_start,draw.count))
                // Gaussian source IDs are the identity map for the complete
                // capture. Every storage chunk of an object shares this row.
                .or_else(||draw.procedural_points.as_ref().map(|geometry|(true,0,0,geometry.capture_count)));
            for object in draw.instances.clone() {
                let root = &roots[object as usize];
                let node = &nodes[root.node].node;
                let mut row = vec![0u32; 3 + attribute_names.len() * 4];
                let mut published = Vec::new();
                for (slot, name) in attribute_names.iter().enumerate() {
                    let source = match &node.kind {
                        NodeKind::Mesh { geometry, instances: Some(instances), .. } =>
                            instances.attributes.get(crate::attributes::instance_name(input, geometry, name)),
                        _ => None,
                    };
                    if let Some(name) = source {
                        let column=&buffer_data.data[name];
                        match crate::attributes::scalar(column.element_type) {
                            vork_slang::AttributeScalar::Int => row[1] |= 1 << slot,
                            vork_slang::AttributeScalar::Uint => row[2] |= 1 << slot,
                            _ => (),
                        }
                    }
                    if vork_scene::v2::is_color_attribute(name) {
                        row[3 + slot * 4 + 3] = if (row[1]|row[2]) & (1 << slot) != 0 {1} else {1f32.to_bits()};
                    }
                    if let Some(source) = source.filter(|source| computed_attribute_sources.contains(source)) {
                        row[0] |= 1 << slot;
                        let NodeKind::Mesh { instances: Some(instances), .. } = &node.kind else { unreachable!() };
                        published.push((source.clone(), instances.count.clone(), root.instance_index.expect("instance row"), slot));
                    } else if let Some(source) = source.filter(|_| (row[1]|row[2]) & (1 << slot) != 0) {
                        let column=&buffer_data.data[source];
                        let start=root.instance_index.context("missing instance row")? as usize * column.width;
                        row[0] |= 1 << slot;
                        let at=3 + slot*4;
                        row[at..at+column.width].copy_from_slice(&column.words[start..start+column.width]);
                    } else if let Some(value) = point_attributes.and_then(|columns| columns.get(name))
                        .and_then(|source| buffer_data.data[source].point_value(root.instance_index.unwrap_or(object - draw.instances.start) as usize))
                        .or_else(|| crate::attributes::instance_value(input, node, root.instance_index, name, &buffer_data)) {
                        row[0] |= 1 << slot;
                        row[3+slot*4..3+(slot+1)*4].copy_from_slice(&value.map(f32::to_bits));
                    }
                }
                // Computed rows cannot alias by their initial values: each row
                // retains its source identity and publishes into frame-private words.
                let attribute_row = if !published.is_empty() {
                    let offset = record_words + material_words.len() as u32;
                    material_words.extend_from_slice(&row);
                    material_attribute_sources.extend(published.into_iter().map(|(source, count, index, slot)|
                        (source, count, index, offset + 3 + slot as u32 * 4)));
                    offset
                } else if row[0] == 0 { 0 } else {
                    *instance_attribute_rows.entry(row).or_insert_with_key(|row| {
                        let offset = record_words + material_words.len() as u32;
                        material_words.extend_from_slice(row);
                        offset
                    })
                };
                let offset = *generated_offsets.entry((words, identity, id_mode, attribute_row,
                    draw.deform.as_ref().map(|_|draw_index),
                    programs.as_ref().is_some_and(|p|p.displaces(records[draw.material].tag[0]))
                        .then_some((draw.material,root.time_offset.to_bits())))).or_insert_with(|| {
                    let offset = record_words + material_words.len() as u32;
                    let mut header = [0; OBJECT_HEADER_WORDS];
                    header[..OBJECT_ATTRIBUTE_ROW_WORD].copy_from_slice(&words);
                    header[OBJECT_ATTRIBUTE_ROW_WORD] = attribute_row;
                    material_words.extend_from_slice(&header);
                    material_words.extend_from_slice(id_words);
                    if let Some(geometry)=&draw.procedural_points {
                        material_words.extend(0..geometry.capture_count);
                    }
                    offset
                });
                objects[object as usize].metadata[2] = offset;
                if id_mode != PRIMITIVE_ID_EXPLICIT {
                    objects[object as usize].material_index[1] = id_mode;
                }
            }
        }
        for name in animation.material_inputs().into_iter().map(|(name, _)| name).collect::<std::collections::BTreeSet<_>>() {
            if input.materials[&name].implementation() == vork_scene::v2::MaterialImplementation::OpenPbr { continue; }
            if let Some(&slot) = native_ids.get(&name) {
                for (slot, offset) in std::iter::once((slot, 0.)).chain(phased.iter().filter(|((s, _), _)| *s == slot).map(|(&(_, bits), &copy)| (copy, f32::from_bits(bits)))) {
                    let record = records[slot];
                    if record.tag[0] != 0 {
                        let layout = programs.as_ref().unwrap().input_layout(record.tag[0]);
                        let relative = record.tag[3] as usize - record_words as usize;
                        programs::bind_inputs(&mut animation, &name, layout,
                            &mut material_words[relative..relative + layout.words], record.tag[3] as usize, offset)?;
                    }
                }
            }
        }
        let (mut dense_destinations, dense_certificates, emission_certificates, medium_vacuum) = if let Some(medium) = &mut medium {
            let table = &mut material_words[(medium_base - record_words) as usize..];
            medium.bind_inputs(&mut animation, table, medium_base as usize)?;
            let certificates = medium.certify_inputs(input, &animation, medium_base, table).with_context(|| {
                let names = stages.iter().filter(|(_, stage)| stage.medium).map(|(name, _)| name.as_str())
                    .chain(environment.settings.medium.as_deref()).collect();
                format!("medium domains: {}", medium_use_sites(&scene.nodes, &names).join(", "))
            })?;
            if medium.native.spatial_majorants && slang.medium.is_some() {
                slang.medium=Some(std::sync::Arc::new(medium.native.clone()));
            }
            certificates
        } else {
            vork_slang::progress::medium_majorants([]);
            Default::default()
        };
        let animation = std::sync::Arc::new(animation);
        for asset in &mut assets {
            asset.attach_plan(std::sync::Arc::clone(&animation));
        }
        links.finish(&mut material_words, record_words, &mut objects)?;
        // Naming a medium's carrier includes its medium: mesh carriers read their
        // object's groups; the world medium reads its environment light's here.
        if let (Some(_), Some(world)) = (&medium, environment.node) {
            material_words[(medium_base - record_words) as usize + vork_slang::registry::MEDIUM_WORLD_GROUPS] = links.groups[world];
        }
        let mut dynamic_material_buffers = Vec::new();
        let mut buffer_addresses = std::collections::BTreeMap::new();
        if let Some(programs) = &programs {
            for (name, &slot) in &native_ids {
                let material = &input.materials[name];
                if material.buffer_inputs().next().is_none() { continue; }
                for copy in std::iter::once(slot).chain(phased.iter().filter(|((s,_),_)| *s == slot).map(|(_, &copy)| copy)) {
                    let record = &records[copy];
                    if record.tag[0] == 0 { continue; }
                    let layout = programs.input_layout(record.tag[0]);
                    let descriptors = (record.tag[3] - record_words) as usize + layout.words;
                    for (index, (_, buffer)) in material.buffer_inputs().enumerate() {
                        let data = &buffer_data.data[buffer];
                        let address = match buffer_addresses.entry(buffer) {
                            std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                            std::collections::btree_map::Entry::Vacant(entry) => {
                                let address = record_words.checked_add(u32::try_from(material_words.len())?).context("material buffer address overflow")?;
                                material_words.extend_from_slice(&data.words);
                                if input.writes_buffer(buffer) {
                                    dynamic_material_buffers.push((buffer.clone(), address));
                                }
                                *entry.insert(address)
                            }
                        };
                        let offset = descriptors + index * 2;
                        material_words[offset] = address;
                        material_words[offset + 1] = u32::try_from(data.count())?;
                    }
                }
            }
        }
        let table_bytes = std::mem::size_of_val(records.as_slice()) as u64 + material_words.len() as u64 * 4;
        admit_material_table(&r.device.limits(), table_bytes, 0)?;
        // Surface/compute consumers sample the exposure clock. Main final-only
        // compositor images sample the nominal output clock after accumulation.
        let mut sampled_media:std::collections::BTreeSet<_>=textures.footage.keys().cloned().collect();
        for name in &planned_image_order {
            sampled_media.extend(compositor::image_reads(&compositor,input.images[name].compositor()));
        }
        let final_media=if output_dependencies.color {compositor::image_reads(&compositor,input.compositor())} else {Default::default()};
        let mut file_images = std::collections::BTreeMap::new();
        // Compositor image handles reuse the exact scene texture installation.
        let mut post_materials=std::collections::BTreeSet::new();
        let mut add=|names:&[vork_scene::v2::CompositeEntry]| {
            let (_,live)=compositor::dependencies(&compositor,names);
            post_materials.extend(names.iter().zip(live).filter(|(_,reader)|reader.is_some()).map(|(entry,_)|entry.material().clone()));
        };
        if output_dependencies.color {add(input.compositor());}
        for name in &planned_image_order {add(input.images[name].compositor());}
        for name in post_materials {
            let material=&input.materials[&name];
            for (field,value) in &material.inputs {
                if !compositor[&name].reads_input(field) {continue;}
                if let vork_scene::v2::Input::Texture(binding) = value {
                    let image = &input.images[&binding.image];
                    if image.render.is_none() && !file_images.contains_key(&binding.image) {
                        let (slot, _) = textures.scene_image(&binding.image,image,base)?;
                        if let materials::TextureSlot::File(view) = slot {file_images.insert(binding.image.clone(),view);}
                    }
                }
            }
        }
        for (name,image) in &mut textures.footage {
            image.per_sample=sampled_media.contains(name);
            image.final_compositor=final_media.contains(name);
        }
        let view = input.view_material()?.0;
        let editable_bindings = signatures.into_iter().filter(|(name, _)|
            view.as_ref() != Some(name) && !compositor.contains_key(name)
            && !nodes.iter().any(|node| match &node.node.kind {
                NodeKind::Camera { material, .. } => material.as_ref() == Some(name),
                NodeKind::Light { material, medium, .. } => material.as_ref() == Some(name) || medium.as_ref() == Some(name),
                _ => false,
            })
        ).map(|(name, signature)| {
            let slot = native_ids[&name];
            let offset = if matches!(signature, materials::BindingSignature::Program(..)) { records[slot].tag[3] as usize } else {
                (slot * std::mem::size_of::<materials::MaterialRecord>()
                    + std::mem::offset_of!(materials::MaterialRecord, values)) / 4
            };
            (name, (offset, signature, records[slot].tag[2] & vork_slang::registry::FLAG_CONSTANT_SURFACE != 0, slot))
        }).collect();
        let material_bind_ms = timing.begin("plan geometry, compute and transport");
        // A wholly diffuse scene only uses selected-lamp MIS. Keep tracked
        // and programmed responses eligible even if currently diffuse.
        let specular_lamp_receiver = shared_lamp_visibility && draws.iter().any(|draw|
            materials[draw.material].may_sample_specular());
        drop(materials);
        let mut materials = installed_materials;
        if rays {
            crate::rt::prepare_coverage(&mut draws, &materials)?;
        }
        // Decide geometry-effect admission once, from installed draws, bindings and
        // material facts. None of these failures has an approximate evaluator.
        if programs.as_ref().is_some_and(|p| p.has_displacement()) {
            let mut assignment_groups = std::collections::HashMap::<_, Vec<&Draw>>::new();
            for draw in &draws {
                let root = &roots[draw.object as usize];
                assignment_groups.entry((root.node, root.instance_index, draw.gltf_node.0))
                    .or_default().push(draw);
            }
            // Displacement precedes the compute/material publication. Resolve
            // this unsupported bound dependency per material owner, preserving
            // static uses of the same program on other nodes.
            let computed_instance_displacement: std::collections::HashSet<_> = if computed_attribute_sources.is_empty() {
                std::collections::HashSet::new()
            } else { draws.iter().filter_map(|draw| {
                let program = programs.as_ref().unwrap();
                let record = &records[draw.material];
                if !program.displaces(record.tag[0]) { return None; }
                let node = roots[draw.object as usize].node;
                let NodeKind::Mesh { geometry, instances: Some(instances), .. } = &nodes[node].node.kind else { return None; };
                program.displacement_descriptors(record.tag[0], (record.tag[3] - record_words) as usize, &material_words)
                    .iter().any(|(_, descriptor)| {
                        let name = &attribute_names[(descriptor[0] & 255) as usize];
                        instances.attributes.get(crate::attributes::instance_name(input, geometry, name))
                            .is_some_and(|source| computed_attribute_sources.contains(source))
                    })
                    .then_some((draw.material, node))
            }).collect() };
            let displaces = |draw: &Draw| programs.as_ref().unwrap()
                .displaces(records[draw.material].tag[0])
                && !computed_instance_displacement.contains(&(draw.material, roots[draw.object as usize].node));
            for group in assignment_groups.values() {
                // Single-material domains and surface-only differences cannot conflict.
                // Avoid per-vertex storage for those common cases.
                if group.iter().all(|draw| draw.material == group[0].material)
                    || !group.iter().any(|draw| displaces(draw)) { continue; }
                let mut assignments = std::collections::HashMap::new();
                // Record displaced assignments first, then check rigid siblings.
                for displaced_pass in [true, false] {
                    for draw in group {
                        if displaces(draw) != displaced_pass || draw.procedural_points.is_some() { continue; }
                        let Some(geometry) = draw.exit_geometry.as_ref() else { continue; };
                        // Source POSITION accessor/index identities survive imported
                        // normal/attribute splits. Only referenced vertices participate.
                        let first = draw.primitive_start as usize * 3;
                        for &vertex in &geometry.indices[first..first + draw.count as usize] {
                            let identity = geometry.vertex_ids.get(vertex as usize)
                                .copied().unwrap_or(u64::from(vertex));
                            if let Some(&material) = assignments.get(&identity) {
                                if material!=draw.material {
                                    refused_geometry_effects.insert(format!("node {:?}: conflicting displacement materials on shared geometry would omit displacement; use one displacement material or split the geometry",nodes[roots[draw.object as usize].node].node.name));
                                }
                            }
                            if displaced_pass { assignments.insert(identity, draw.material); }
                        }
                    }
                }
            }
            let mut displacement_seams = std::collections::HashMap::<_, Vec<u32>>::new();
            for draw in &draws {
                let record = &records[draw.material];
                let Some(programs) = programs.as_ref().filter(|p| p.displaces(record.tag[0])) else {
                    continue;
                };
                let node=&nodes[roots[draw.object as usize].node].node;
                let implicit=matches!(&node.kind,NodeKind::Mesh {geometry,..} if matches!(input.geometry[geometry].topology,vork_scene::v2::Topology::Implicit));
                if implicit || draw.procedural_points.is_some() || computed_instance_displacement.contains(&(draw.material, roots[draw.object as usize].node)) { continue; }
                let root = &roots[draw.object as usize];
                let descriptors = programs.displacement_descriptors(
                    record.tag[0],
                    (record.tag[3] - record_words) as usize,
                    &material_words,
                );
                let geometry = draw
                    .exit_geometry
                    .as_ref()
                    .context("displacement requires triangle geometry")?;
                if geometry.shared_point_shape
                    || (!geometry.point_centers.is_empty() && programs.displacement_uses_normal(record.tag[0])) {
                    continue;
                }
                // With no vertex-varying inputs, every seam comparison is the
                // same empty tuple, independent of instance identity or time.
                if descriptors.is_empty() && !programs.displacement_uses_normal(record.tag[0]) {continue;}
                let first = draw.primitive_start as usize * 3;
                for &index in &geometry.indices[first..first + draw.count as usize] {
                    let vertex = index as usize;
                    let identity = geometry
                        .vertex_ids
                        .get(vertex)
                        .copied()
                        .unwrap_or(vertex as u64);
                    let mut values = Vec::new();
                    if programs.displacement_uses_normal(record.tag[0]) {
                        values.extend(geometry.vertices[vertex].NORMAL.map(f32::to_bits));
                    }
                    for (width, descriptor) in &descriptors {
                        let slot = (descriptor[0] & 255) as usize;
                        let channel = descriptor[0] >> 8;
                        let instance = crate::attributes::instance_value(input, &nodes[root.node].node,
                            root.instance_index, &attribute_names[slot], &buffer_data);
                        let attribute = instance.as_ref().or_else(|| geometry.attributes
                            .get(&attribute_names[slot]).map(|values| &values[vertex]))
                            .context("bound displacement attribute missing")?;
                        for component in 0..*width as usize {
                            let source = if channel < 4 {
                                channel as usize
                            } else {
                                component
                            };
                            values.push(
                                (attribute[source] * f32::from_bits(descriptor[component + 1]))
                                    .to_bits(),
                            );
                        }
                    }
                    let key = (root.node, root.instance_index, draw.gltf_node.0, identity);
                    if let Some(before) = displacement_seams.insert(key, values.clone()) {
                        if before!=values {
                            refused_geometry_effects.insert(format!("node {:?}: inconsistent displacement attributes at shared vertices would omit displacement; use continuous attributes or split the geometry",nodes[root.node].node.name));
                        }
                    }
                }
            }
            for draw in &draws {
                let program = programs.as_ref().unwrap();
                let tag = records[draw.material].tag[0];
                if !program.displaces(tag) { continue; }
                let node = &nodes[roots[draw.object as usize].node].node;
                let alternative = if computed_instance_displacement.contains(&(draw.material, roots[draw.object as usize].node)) {
                    Some("displacement sampling computed instance attributes; use static/authored attribute values or pre-baked displaced geometry")
                } else if draw.computed && draw.exit_geometry.as_ref().is_some_and(|g|!g.point_centers.is_empty()) {
                    Some("displacement on computed point geometry; compute offsets in the geometry producer or use triangle geometry")
                } else if matches!(&node.kind, NodeKind::Mesh {geometry,..} if matches!(input.geometry[geometry].topology,vork_scene::v2::Topology::Implicit)) {
                    Some("displacement on implicit geometry; evolve the scalar field or use pre-baked triangle geometry")
                } else if draw.exit_geometry.as_ref().is_some_and(|g| !g.point_centers.is_empty()) && program.displacement_uses_normal(tag) {
                    Some("normal-dependent point displacement; use an authored direction attribute or triangle geometry")
                } else { None };
                if let Some(alternative) = alternative {
                    refused_geometry_effects.insert(format!("node {:?}: entirely omitted {alternative}", node.name));
                }
            }
        }
        let compute_nodes: std::collections::HashSet<usize> = nodes.iter().enumerate()
            .filter_map(|(i, node)| crate::compute::places_instances(input, &node.node).then_some(i))
            .collect();
        if !compute_nodes.is_empty() && views.iter().any(|view| !view.settings.integrator.is_path()) {
            let transparent_nodes: std::collections::BTreeSet<_> = draws.iter()
                .filter(|draw| materials[draw.material].transparent)
                .map(|draw| roots[draw.object as usize].node)
                .filter(|node| compute_nodes.contains(node))
                .collect();
            if !transparent_nodes.is_empty() {
                let view_names = std::iter::once("main render".to_owned())
                    .chain(image_order.iter().map(|name| format!("rendered image {name:?}")));
                for (view, name) in views.iter().zip(view_names) {
                    if view.settings.integrator.is_path() { continue; }
                    let included = crate::render_images::included_nodes(&nodes, view.root.as_deref())?;
                    for &node in transparent_nodes.iter().filter(|&&node| included[node]) {
                        refused_geometry_effects.insert(format!("{name}, node {:?}: raster transparency requires authored placements for depth sorting; use std/path for this view or an opaque material for this node", nodes[node].node.name));
                    }
                }
            }
        }
        ensure!(refused_geometry_effects.is_empty(), "unsupported geometry effects:\n{}", refused_geometry_effects.into_iter().collect::<Vec<_>>().join("\n"));

        let mut displacement_tracks = std::collections::BTreeMap::<String, std::collections::BTreeSet<String>>::new();
        let displacement = if let Some(shaders) = programs.as_ref().filter(|p| p.has_displacement()) {
            let mut displacement_meshes = std::collections::HashMap::new();
            let mut animated_displacement = std::collections::HashSet::new();
            for (name, input) in animation.material_inputs() {
                let Some(&slot) = native_ids.get(&name) else { continue; };
                let tag = records[slot].tag[0];
                if shaders.displaces(tag) && shaders.displacement_reads_input(tag, &input) {
                    animated_displacement.insert(slot);
                    displacement_tracks.entry(name).or_default().insert(input);
                }
            }
            for (&(slot, _), &copy) in &phased {
                if animated_displacement.contains(&slot) { animated_displacement.insert(copy); }
            }
            for draw in &mut draws {
                if programs.as_ref().unwrap().displaces(records[draw.material].tag[0]) {
                    ensure!(
                        draw.layout.deform,
                        "displacement geometry must carry evaluated vertex frames"
                    );
                    let geometry = draw
                        .exit_geometry
                        .as_ref()
                        .context("displacement requires retained triangle geometry")?;
                    let timed = animated_displacement.contains(&draw.material) || shaders.displacement_timed(records[draw.material].tag[0]);
                    let key = (std::sync::Arc::as_ptr(geometry), timed);
                    let mesh = if let Some(mesh) = displacement_meshes.get(&key) {
                        std::sync::Arc::clone(mesh)
                    } else {
                        let mesh = displacement::Mesh::new(r, geometry, &attribute_names, timed)
                            .with_context(|| format!("node {:?}, material displacement setup",
                                nodes[roots[draw.object as usize].node].node.name))?;
                        displacement_meshes.insert(key, mesh.clone());
                        mesh
                    };
                    draw.displacement = Some(mesh);
                }
            }
            draws
                .iter()
                .any(|d| d.displacement.is_some())
                .then(|| {
                    displacement::Pipeline::new(
                        r,
                        programs.as_ref().and_then(|p| p.native.as_deref()).unwrap(),
                        &mat_layout,
                        attribute_names.len(),
                        draws.iter().any(|draw|draw.computed && draw.displacement.is_some() && draw.layout.custom!=0)
                            && crate::geometry_chain::Kind::before(&geometry_stages,crate::geometry_chain::Kind::Compute,crate::geometry_chain::Kind::Displace),
                    )
                })
                .transpose()?
        } else {
            None
        };
        // Only beauty views consume solid exit traversal. Path controls and
        // shadow passes do not. Include every reachable render-image capture.
        let mut needs_raster_solid_exit = vec![false; nodes.len()];
        if !effects.path {
            for settings in views.iter().filter(|settings| settings.settings.integrator.raster().is_some_and(|r| r.refraction != vork_scene::Refraction::Ray)) {
                let included = crate::render_images::included_nodes(&nodes, settings.root.as_deref())?;
                for (needed, included) in needs_raster_solid_exit.iter_mut().zip(included) {
                    *needed |= included;
                }
            }
        }
        let mut exit_trees = std::collections::HashMap::new();
        // Whether a path solid is closed spans all its material groups, opaque
        // ones included: every draw of a mesh that owns a solid records its range's edges.
        // Rows are renumbered by group_draws below, so occupancy's solids are built again after it.
        let shadow_occupancy=rays && draws.iter().any(|d|materials[d.material].solid_absorption);
        let probe_field=render.settings.integrator.probe_volume().map(|(volume,_)| {
            let eyes=probe_eyes.clone().unwrap_or_else(||nodes.iter().filter(|n| matches!(n.node.kind, NodeKind::Camera { .. }))
                .map(|n| n.world.w_axis.truncate()).collect::<Vec<_>>());
            let demand=nodes.iter().any(|n| crate::compute::places_instances(input,&n.node));
            crate::probes::placement::Field::in_frame(&volume,&draws,&objects,&eyes,demand,probe_frame.unwrap_or_default(),&r.device,&r.probe_placement)
        }).transpose()?;
        let included = if fixed_visibility || options.diagnose_camera {
            render.root.as_deref()
                .map(|root| crate::render_images::included_nodes(&nodes, Some(root)))
                .transpose()?
        } else { None };
        timing.begin("check sealed lights");
        let mut sealed_materials = std::collections::BTreeSet::new();
        if fixed_visibility && !options.simulation_outputs_only {
            let final_raster = render.settings.integrator.raster().is_some()
                && !render.settings.center_lighting && allocation_dependencies.beauty;
            let mut sealed = crate::mesh_obstruction::sealed_lights(input,
                &crate::values::SampledNodes::new(&nodes, &values), &worlds, &light_plan, &links,
                &draws, &roots, &objects, &materials, final_raster.then_some(records.as_slice()),
                included.as_deref(), &animation, &samples, &options.initial_time);
            // Direct lights cannot replace the contribution from a missing bounce.
            if final_raster {
                let mut emitters = std::collections::BTreeSet::new();
                let mut has_receiver = false;
                let mut placement = None;
                let mut single_placement = true;
                let mut surfaces = Vec::new();
                for draw in &draws {
                    let material = &materials[draw.material];
                    if material.zero_opacity || (!material.source_emission && !material.receives_lighting) { continue; }
                    for row in draw.instances.clone().map(|row| row as usize) {
                        let id = roots[row].node;
                        if included.as_ref().is_some_and(|mask| !mask[id]) || animation.absent(&samples, id) { continue; }
                        let mask = objects[row].metadata[1];
                        let emits = material.source_emission && mask & (constants::RAY_DIFFUSE | constants::RAY_SPECULAR) != 0;
                        let receives = material.receives_lighting && mask & constants::RAY_CAMERA != 0;
                        if emits { emitters.insert(draw.material); }
                        has_receiver |= receives;
                        if single_placement && (emits || receives) {
                            let key = (id, roots[row].placement_index(), objects[row].model);
                            single_placement = *placement.get_or_insert(key) == key
                                && !crate::compute::places_instances(input, &nodes[id].node);
                            if single_placement { surfaces.push(draw); }
                        }
                    }
                }
                if has_receiver && !emitters.is_empty()
                    && !(single_placement && crate::mesh_obstruction::coplanar_surfaces(&surfaces)) {
                    sealed.materials.extend(emitters);
                    crate::warnings::refreshable(crate::warnings::WarningSource::EmissiveBounce, vec![crate::warnings::RenderWarning {
                        code: "raster_emissive_bounces",
                        requested: serde_json::json!({"lighting":"mesh emission"}),
                        dropped: "std/final omits higher-bounce illumination from emissive meshes in this scene. Use std/path to render it.".into(),
                    }]);
                }
            }
            if !sealed.warnings.is_empty() {
                crate::warnings::refreshable(crate::warnings::WarningSource::SealedLights, sealed.warnings);
            }
            sealed_materials = sealed.materials;
        }
        timing.begin("check sealed glass");
        let sealed_glass = if fixed_visibility && !options.simulation_outputs_only
            && render.settings.integrator.is_path()
            && medium.is_none() && slang.propagation.is_none() && !effects.implicit
        {
            crate::mesh_obstruction::sealed_glass(input,
                &crate::values::SampledNodes::new(&nodes, &values), &worlds,
                &light_plan, &environment, &links, &pane_materials, &draws, &roots,
                &objects, &materials, &records, &animated, included.as_deref(), &animation, &samples)
        } else { Default::default() };
        timing.begin("check camera and prepare exit geometry");
        let camera_obstructions = if options.diagnose_camera {
            let initial = animation.camera_at_request(&options.initial_time, camera).ok();
            let can_switch = options.keep_camera_diagnostics && !animation.plays_camera_cuts()
                && probe_field.is_none() && curve_sides.is_empty() && planned_image_order.is_empty()
                && nodes[camera].camera.as_ref().is_some_and(|state| state.standard_camera);
            let alternatives = nodes.iter().enumerate().filter_map(|(index, node)| {
                (can_switch && Some(index) != initial && node.camera.as_ref().is_some_and(|state| state.standard_camera)
                    && camera_views.contains_key(&node.node.name)).then_some(index)
            });
            crate::mesh_obstruction::detect_views(input, &nodes, initial.into_iter().chain(alternatives),
                &draws, &roots, &objects, &materials, included.as_deref(), &animation,
                &options.initial_time, fixed_visibility)
        } else { Default::default() };
        let mut refit_topology = std::collections::HashMap::new();
        for draw in &mut draws {
            // A program can fold its displacement away. Such points retain the
            // installed vertex streams and must not select compact vertex pulling.
            if draw.curves.is_none() && !draw.computed && draw.displacement.is_none() {draw.layout.points=false;}
            if let Some(geometry) = draw.exit_geometry.take() {
                if rays && draw.evaluated() && !draw.layout.points && draw.procedural_points.is_none() {
                    draw.refit_indices = Some(refit_topology.entry(draw.indices.clone()).or_insert_with(|| {
                        init(&r.device, "immutable BLAS topology", bytemuck::cast_slice(&geometry.indices), wgpu::BufferUsages::BLAS_INPUT)
                    }).clone());
                }
                if materials[draw.material].solid_transmission
                    && !ray_refraction
                    && needs_raster_solid_exit[roots[draw.object as usize].node]
                {
                    let key = (draw.vertices.clone(), draw.vertex_offset);
                    draw.exit_bvh = Some(exit_trees
                        .entry(key)
                        .or_insert_with(|| crate::transmission::mesh(&r.device, draw, &geometry))
                        .clone());
                }
                if draw.computed || !geometry.point_centers.is_empty() { draw.exit_geometry=Some(geometry); }
            }
        }
        let mut jobs = std::collections::HashMap::new();
        for draw in &mut draws {
            if let Some(deform) = &mut draw.deform {
                let key = (
                    deform.source.clone(),
                    deform.native.as_ref().map(|binding| binding.mesh),
                    deform.asset,
                    deform.node,
                    deform.skin,
                    roots[draw.object as usize].time_offset.to_bits(),
                );
                let next = jobs.len();
                deform.job = *jobs.entry(key).or_insert(next);
            }
        }
        let medium_materials: std::collections::HashSet<usize> = transport.finite_media.iter()
            .filter(|_| medium.is_some()).filter_map(|name| native_ids.get(name).copied()).collect();
        // CPU-fitted fibre captures cannot bound GPU-written placements.
        // Probe support covers the cameras' complete clip regions and captures
        // through the current computed TLAS after placement publication.
        if rays && !compute_nodes.is_empty() {
            ensure!(!effects.fibre,
                "computed ray placement does not support CPU-fitted fibre captures; render with path transport");
            let moving_medium = draws.iter().any(|draw| medium_materials.contains(&draw.material)
                && compute_nodes.contains(&roots[draw.object as usize].node));
            ensure!(!moving_medium,
                "computed ray placement does not support moving medium boundaries; certified medium domains must follow the same GPU placement snapshot");
        }
        let mut carrier_rows = if medium.as_ref().is_some_and(|m| m.words[1] != 0) {
            vec![0; objects.len()]
        } else { Vec::new() };
        // Authored bindings may share a GPU material record. Resolve the source
        // name while each logical draw still has its own primitive and node.
        let program_materials: std::collections::BTreeMap<_, _> = native_ids.iter()
            .filter(|(_, slot)| materials[**slot].program != 0)
            .map(|(name, _)| (name.as_str(), std::sync::Arc::new(crate::frame::AuthoredNormalMaterial {
                name: name.clone(),
                program: input.materials[name].program.clone(),
            })))
            .collect();
        let normal_materials = draws.iter().filter(|draw| materials[draw.material].program != 0)
            .filter_map(|draw| {
                let node = roots[draw.object as usize].node;
                let source = authored_material_sources.get(&node)?;
                let name = source.on_node(draw.gltf_node.0, draw.material_slot)?;
                Some((draw.object, program_materials.get(name)?))
            })
            .collect();
        drop(authored_material_sources);
        let (draw_groups, normal_rows) = group_draws(
            &nodes,
            &compute_nodes,
            &reference_names,
            &materials,
            &mut draws,
            &mut objects,
            &mut roots,
            &mut carrier_rows,
            &normal_materials,
            r.device
                .features()
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
        );
        let mut solids = if effects.path || ray_refraction || shadow_occupancy {
            crate::passes::path::solids(&draws, &roots, &materials)?
        } else { Default::default() };
        if let Some(medium) = &medium {
            // Draw grouping assigns final object rows and dense dielectric IDs.
            // Both independent fog and surface-owned volumes use the final rows.
            let start = (medium_base - record_words + medium.words[0]) as usize;
            let count = medium.words[1] as usize;
            let descriptors = &mut material_words[start..start + count * constants::MEDIUM_BOUND_WORDS];
            for descriptor in descriptors.chunks_exact_mut(constants::MEDIUM_BOUND_WORDS) {
                let object = carrier_rows[descriptor[0] as usize];
                descriptor[0] = object;
                if descriptor[3] >> 31 != 0 {
                    descriptor[5] = solids.boundaries.get(object as usize).copied().unwrap_or(u32::MAX);
                }
            }
        }
        let mut record_bytes = bytemuck::cast_slice::<_, u8>(&records).to_vec();
        record_bytes.extend_from_slice(bytemuck::cast_slice(&material_words));
        let material_table = textures.table(&mat_layout, record_bytes, shadow_solids.count>0)?;
        let mut leaders = std::collections::HashMap::new();
        for (index, draw) in draws.iter_mut().enumerate() {
            if let Some(deform) = &mut draw.deform {
                deform.leader = *leaders.entry(deform.job).or_insert(index);
            }
        }
        let mut evaluations = std::collections::HashMap::new();
        for (index, draw) in draws.iter_mut().enumerate() {
            if let Some(mesh) = &draw.displacement {
                let object = draw.object as usize;
                let key = (std::sync::Arc::as_ptr(mesh), draw.material,
                    roots[object].time_offset.to_bits(), objects[object].metadata[2],
                    draw.deform.as_ref().map(|d| d.job),draw.computed.then_some(draw.object));
                draw.displacement_leader = Some(*evaluations.entry(key).or_insert(index));
            }
        }
        // Surface snapshots (including phased copies) have their own packed
        // descriptors. Publish both cells and range into every retained copy.
        if let Some(programs)=&programs {
            for (name,&slot) in &native_ids {
                for copy in std::iter::once(slot).chain(phased.iter().filter(|((s,_),_)|*s==slot).map(|(_, &copy)|copy)) {
                    let record=records[copy];
                    if record.tag[0]==0 {continue;}
                    let layout=programs.input_layout(record.tag[0]);
                    let base=record.tag[3] as usize;
                    for field in &layout.fields {
                        if !matches!(field.ty,vork_slang::Type::FloatGrid|vork_slang::Type::VectorGrid) {continue;}
                        let Some(vork_scene::v2::Input::Grid(binding))=input.materials[name].inputs.get(&field.name) else {continue;};
                        if input.buffers[&binding.grid].dims.is_none() || !computed_attribute_sources.contains(&binding.grid) {continue;}
                        let descriptor=material_words[base-record_words as usize+field.offset];
                        dense_destinations.push((binding.grid.clone(),record.tag[3]+descriptor+4));
                    }
                }
            }
        }
        dense_destinations.sort();
        dense_destinations.dedup();
        let dense=if scene_inputs {crate::dense::Dense::install(r, input, program_buffers.as_ref(), dense_destinations, dense_certificates, emission_certificates,
            medium.iter().flat_map(|medium| medium.motion_inputs()), medium_base, table_bytes)?} else {None};

        let mut field_objects=std::collections::BTreeMap::<String,u32>::new();
        for draw in &draws {
            if let NodeKind::Mesh {geometry,..}=&nodes[roots[draw.object as usize].node].node.kind {
                let geometry=&input.geometry[geometry];
                if matches!(geometry.topology,vork_scene::v2::Topology::Implicit) {
                    let name=geometry.attributes.values().next().unwrap();
                    field_objects.entry(name.clone()).and_modify(|object|*object=(*object).min(draw.instances.start)).or_insert(draw.instances.start);
                }
            }
        }
        let mut implicit_fields=std::collections::BTreeMap::<String,ImplicitField>::new();
        for draw in &mut draws {
            let node=&nodes[roots[draw.object as usize].node].node;
            if let NodeKind::Mesh {geometry,..}=&node.kind {
                let geometry=&input.geometry[geometry];
                if matches!(geometry.topology,vork_scene::v2::Topology::Implicit) {
                    ensure!(!draw.evaluated(), "implicit geometry cannot use skinning or displacement; evolve the scalar field instead");
                    ensure!(!medium_materials.contains(&draw.material), "implicit geometry does not yet support a material medium stage");
                    // Implicit fields have one surface and no material ranges.
                    if let NodeKind::Mesh {materials:bindings,..}=&node.kind
                        && let Some(name)=bindings.first()
                        && stages.get(name).is_some_and(|s| s.surface)
                    {
                        let subsurface=if let Some(instance)=programs::instance(input,name)? {
                            programs.as_ref().context("implicit material program")?.is_subsurface(&instance)
                        } else {materials::openpbr_values(input,Some(name),animated_inputs.get(name).unwrap_or(&Default::default()),|_|Ok(0))?.capabilities.subsurface};
                        ensure!(!subsurface, "implicit geometry does not yet support subsurface scattering");
                    }
                    let name=geometry.attributes.values().next().unwrap();
                    let pages=program_buffers.as_ref().unwrap();
                    let dims=input.buffers[name].dims.unwrap();
                    let spans:Vec<_>=pages.bindings[name].spans.iter().map(|s|(pages.storage[s.page as usize].clone(),s.clone())).collect();
                    if !implicit_fields.contains_key(name) {
                        let acceleration=std::sync::Arc::new(crate::implicit_acceleration::Acceleration::new(r,dims,&spans,field_objects[name])?);
                        implicit_fields.insert(name.clone(),ImplicitField {source:name.clone(),statuses:Vec::new(),dims,spans,acceleration});
                    }
                    if let Some(status)=&geometry.status {
                        let binding=&pages.bindings[&status.buffer];
                        ensure!(binding.count==1 && binding.width==1,"geometry.status requires one u32 element");
                        let span=&binding.spans[0];
                        implicit_fields.get_mut(name).unwrap().statuses.push((
                            format!("node {:?}: {}",node.name,status.message),
                            pages.storage[span.page as usize].clone(),u64::from(span.offset)*4));
                    }
                    for object in draw.instances.clone() {objects[object as usize].metadata[1] |= vork_slang::registry::OBJECT_IMPLICIT;}
                    draw.implicit=Some(implicit_fields[name].clone());
                }
            }
        }
        for draw in &mut draws {
            use crate::geometry_chain::Kind;
            draw.final_stage = geometry_stages.iter().copied().rev().find(|stage| match stage {
                Kind::Deform => draw.deform.is_some(),
                Kind::Compute => draw.computed,
                Kind::Displace => draw.displacement.is_some(),
            });
            let name=&nodes[roots[draw.object as usize].node].node.name;
            for (stage,active) in [(vork_scene::v2::GeometryStage::Deform,draw.deform.is_some()),(vork_scene::v2::GeometryStage::Compute,draw.computed),(vork_scene::v2::GeometryStage::Displace,draw.displacement.is_some())] {
                ensure!(!active || input.geometry_stages.contains(&stage),"geometry_stages omits {} required by node {:?}; add \"{}\" to geometry_stages",stage.name(),name,stage.name());
            }
        }
        let sources: Vec<_> = nodes.iter().enumerate().map(|(i,n)|
            (!crate::compute::places_instances(input,&n.node) || compute_nodes.contains(&i)).then_some(&n.node)).collect();
        // A source row cannot represent several displaced flat corners when
        // deformation can change their normals independently.
        for draw in draws.iter().filter(|draw|draw.deform.is_some() && draw.displacement.is_some()) {
            let root=&roots[draw.object as usize];
            let node=&nodes[root.node].node;
            let NodeKind::Mesh {geometry,..}=&node.kind else {continue;};
            let shape=&input.geometry[geometry];
            let canonical=reference_names.contains(&node.name) || draw.computed && crate::geometry_chain::Kind::before(&geometry_stages,crate::geometry_chain::Kind::Displace,crate::geometry_chain::Kind::Compute);
            if !canonical || shape.attributes.contains_key("NORMAL") || !programs.as_ref().unwrap().displacement_uses_normal(records[draw.material].tag[0]) {continue;}
            if let Some(indices)=&shape.indices {
                let mut used=std::collections::HashSet::new();
                ensure!(buffer_data.data[indices].words.iter().all(|&vertex|used.insert(vertex)),
                    "node {:?}: normal-dependent canonical displacement has shared deforming flat-normal rows; author NORMAL or split triangle vertices before compute",node.name);
            }
        }
        // Canonical geometry dispatches run during compute initialization, so
        // their objects need the same material routing as presentation draws.
        for draw in &draws {
            for object in draw.instances.clone() {
                objects[object as usize].material_index[0] = phased
                    .get(&(draw.material, roots[object as usize].time_offset.to_bits()))
                    .copied()
                    .unwrap_or(draw.material)
                    as u32;
            }
        }
        let geometry_inputs = if !reference_names.is_empty() || draws.iter().any(|draw| draw.computed
            && matches!(&nodes[roots[draw.object as usize].node].node.kind,
                NodeKind::Mesh {geometry,..} if compute::geometry_has_deformation(input,&input.geometry[geometry]) || draw.displacement.is_some())) {
            let required = compute::predecessor_geometries(&prepared_compute)?;
            crate::geometry_sampling::Inputs::new(r, input, &buffer_data,
                program_buffers.as_ref().context("geometry input buffers")?, &required, &reference_names, &rest_positions,
                &nodes, &assets, &animation, &targets, &roots, &draws,
                &geometry_stages, displacement.as_ref(), displacement_tracks, &material_table, &objects, &attribute_names)?
        } else { None };
        let takes = if scene_inputs && !input.take_destinations().is_empty() {
            crate::take_playback::Takes::install(input, base, opened, &buffer_data, &nodes, &roots, &draws,
                program_buffers.as_ref().context("missing take destination buffers")?, animation.clone())?
        } else { None };
        let omit_simulation_replay = approximate_path_looks && !options.simulation_outputs_only
            && crate::raster_admission::omits_simulation_replay(input);
        let only_omitted_compute = omit_simulation_replay && takes.is_none()
            && !draws.iter().any(|draw| draw.computed)
            && input.compute_materials().all(|(_, _, program)| program.schedule == Some(vork_scene::v2::ComputeSchedule::Simulation));
        let mut compute = if scene_inputs && !only_omitted_compute {compute::Compute::install(
            r,
            input,
            base,
            program_buffers.as_ref(),
            &prepared_compute,
            Some(crate::compute_trace::Scene {nodes:&nodes,objects:&objects,materials:&materials,integrator:&render.settings.integrator,words:&material_words,word_base:record_words as usize,identity:query_identity.map(|h|h.finalize())}),
            &sources,
            &roots,
            &draws,
            render.fps,
            render.duration.clone(),
            geometry_inputs,
            takes,
            None,
            &dynamic_material_buffers,
            opened,
        )?} else {None};
        if let Some(compute) = &mut compute {
            if omit_simulation_replay {
                compute.omit_simulation_replay();
            }
            compute.bind_material_attributes(r, program_buffers.as_ref().unwrap(), material_attribute_sources)?;
        }
        if let Some(compute) = &compute {
            for (i, draw) in draws.iter().enumerate() {
                if compute.computed_draw(i) {
                    for object in draw.instances.clone() {
                        let root = &mut roots[object as usize];
                        nodes[root.node].dynamic = true;
                        root.local = Mat4::IDENTITY;
                        let previous = objects[object as usize];
                        objects[object as usize] = Object {
                            model: nodes[root.node].world,
                            previous_model: nodes[root.node].world,
                            next_model: nodes[root.node].world,
                            ..previous
                        };
                    }
                }
            }
        }
        let computed_geometry = draws.iter().map(|draw| {
            if !draw.computed { return Ok(None); }
            let node = &nodes[roots[draw.object as usize].node].node;
            let (geometry,buffers)=if let NodeKind::Mesh { geometry, .. }=&node.kind {
                (geometry,compute.as_ref().and_then(|compute|compute.geometry_buffers(draw.object))
                    .context("computed geometry requires object-private solver storage")?)
            } else {
                let geometry=options.admitted.soft_visuals.get(&node.name).and_then(|paths|paths.get(&draw.gltf_node.1))
                    .context("missing soft visual geometry")?;
                (&geometry.geometry,program_buffers.as_ref().context("soft visual particle storage")?)
            };
            let historical_attributes=draw.displacement.is_some() && draw.layout.custom!=0 && crate::geometry_chain::Kind::before(&geometry_stages,
                crate::geometry_chain::Kind::Compute,crate::geometry_chain::Kind::Displace);
            crate::computed_geometry::Mesh::new(r, &input.geometry[geometry], draw, &attribute_names, buffers,historical_attributes, matches!(node.kind, NodeKind::Asset { .. }))
                .map(Some).with_context(|| format!("node {:?}, computed geometry setup", node.name))
        }).collect::<Result<Vec<_>>>()?;
        let path_media=medium.as_ref().map(|m|m.words[1]);
        let plan = crate::plan::ScenePlan::new(
            effects, &render, &draws, &materials, &nodes, &roots, &objects, &light_plan, &animation,
            rays, compute.as_ref(),
        );
        let mut plan = plan;
        plan.visibility_samples=output_dependencies.visibility_samples(&render.settings,plan.visibility_samples);
        if !allocation_dependencies.beauty && !allocation_dependencies.coverage && !allocation_dependencies.aovs && !allocation_dependencies.catcher && !effects.implicit {
            plan.decoupled=false; plan.screen_refraction=false; plan.cluster=false;
            plan.effects.path=false;
        }
        if (ray_refraction || plan.effects.path) && solids.boundaries.is_empty() {
            // Thin-only transport still queries the common per-object/instance
            // identity tables. Every entry explicitly denotes no solid owner.
            solids.boundaries.resize(objects.len(),u32::MAX);
            solids.owners.resize(objects.len(),u32::MAX);
        }
        timing.begin("bound path dielectric occupancy");
        let occupancy=crate::passes::path::occupancy(&solids,&draws,&roots,&nodes,&objects,compute.as_ref(),&animation,&targets);
        // Camera containment can only find an interior if some sample starts
        // within a solid's bounds. Prove that none does, for every reachable
        // camera at every view size and for the whole install, or keep the query.
        let kept_view = options.previous_resources.is_some() || options.view_picture;
        let film_radius = render.settings.integrator.path().map(|p| p.quality.film_filter.width);
        let camera_exterior = plan.effects.path && occupancy.camera_exterior(|| {
            let resolutions:Vec<[u32;2]>=std::iter::once(render.resolution)
                .chain(crate::camera_program::views(input,&nodes,&animation,&options.initial_time,&planned_image_order).into_values().flatten()).collect();
            crate::camera_program::origin_balls(&camera_programs,&nodes,&animated_inputs,&resolutions,film_radius,
                |node|crate::passes::path::position_at_rest(node,&nodes,&animation,&targets))
        })?;
        // A thin-only walk retains an empty occupancy state. One unused slot
        // keeps the existing transport specialization distinct from no transport;
        // real solid capacity remains the geometry-derived bound.
        timing.begin("prepare render graph and transport queues");
        let refraction_capacity=occupancy.refraction_capacity(ray_refraction);
        if plan.decoupled {
            crate::passes::decoupled::supported(&plan, !ray_refraction && medium.as_ref().is_some_and(|m|m.words[1]>0) && draws.iter().any(|d|materials[d.material].solid_transmission))?;

        }
        plan.effects.image_feedback = (rays || effects.probes || effects.fibre)
            && input.image_reads(None).iter().any(|name|
                input.images.get(name).is_some_and(|image| image.render.is_some()));
        let graph = crate::graph::Graph::new(&plan, readback.any())?;
        let transients = crate::graph::Transients::new(&graph, &r.residency);
        let random_walk=plan.effects.path && material_spatial_subsurface
            && render.settings.integrator.subsurface_method()==Some(vork_scene::v2::SubsurfaceMethod::RandomWalk);
        let subsurface_ids=if random_walk {crate::passes::path::mesh_identities(&draws,&roots)?} else {Vec::new()};
        // All-directional and all-area scenes benefit from folding emitter sampling
        // in the hit kernels. Point, spot and mixed scenes share the record path.
        use crate::forward_variant::{FEATURE_LIGHT_AREA, FEATURE_LIGHT_SUN, FEATURE_LIGHT_TYPES};
        use vork_scene::LightShape;
        let mut kinds = 0;
        for &index in &light_plan.nodes {
            if let NodeKind::Light { shape, .. } = &nodes[index].node.kind {
                kinds |= match shape {
                    LightShape::Sun => FEATURE_LIGHT_SUN,
                    LightShape::Rectangle | LightShape::Ellipse => FEATURE_LIGHT_AREA,
                    LightShape::Point | LightShape::Spot => FEATURE_LIGHT_TYPES,
                    LightShape::Environment => 0,
                };
            }
        }
        let mut light_features = match kinds {
            // Environment lighting has its own path and needs no local-emitter code.
            0 => 0,
            _ => {
                let types = match kinds {
                    FEATURE_LIGHT_SUN | FEATURE_LIGHT_AREA => kinds,
                    _ => FEATURE_LIGHT_TYPES,
                };
                types | materials::FEATURE_PUNCTUAL | materials::FEATURE_FINITE
                    | materials::FEATURE_RECTANGLE | materials::FEATURE_ELLIPSE
            }
        };
        if light_plan.nodes.iter().any(|&i| crate::rt::traces_shadows(&nodes[i].node.kind)) {
            light_features |= materials::FEATURE_SHADOW_RAYS;
        }
        // Ray hits can reach every installed material, including off-camera draws.
        // Capture the union before raster's variant budget can replace individual
        // material keys with its generic fallback.
        let hit_material_features = materials.iter().fold(materials::FEATURE_SPECIALIZED, |union, m| union | m.features);
        if let Some(compute) = &mut compute {
            compute.prepare_bridge(r, &draws, &objects)?;
        }
        // Ray shadow candidates read other materials' opacity, not only the
        // receiver's textures. Never prune that lookup using the receiver key.
        let ray_alpha = if ray_shadows {
            materials::texture_feature("geometry_opacity")
        } else {
            0
        };
        for material in &mut materials {
            material.features |= light_features | ray_alpha;
        }
        // Lit-only programs have no surface continuation or boundary walk.
        let lit_camera_programs = materials.iter().filter(|m| m.features & materials::FEATURE_LIT != 0)
            .map(|m| m.program).collect();
        // Independent hit kernels share immutable installed material facts. Compile
        // Slang and create driver pipelines concurrently, joining before drawing.
        // The hit union already contains every candidate’s texture facts;
        // raster’s receiver-only alpha expansion would erase that global proof.
        let features = hit_material_features | light_features;
        let mut visibility = vec![plan.visibility_samples];
        if !render.settings.pinhole_instant && animation.has_shutter_animation() { visibility.push(1); }
        if plan.decoupled {
            if allocation_dependencies.coverage {visibility.push(4);}
            for settings in &views[1..] {
                visibility.push(crate::render_images::camera_sampling(&nodes, settings, camera)?.2);
            }
        }
        materials::bound_features(&mut materials, draws.iter().map(|d| (d.layout, d.material)));
        // Controls and camera evaluations compile the same authored source for
        // independent GPU stages. Install both concurrently before any draw.
        let geometry_keys:std::collections::HashSet<pipelines::GeometryKey> =
            draws
                .iter()
                .zip(&plan.draws)
                .filter(|(draw,_)|draw.rasterized())
                .flat_map(|(draw, flags)| {
                    pipelines::Role::kinds(flags, plan.decoupled).iter().copied().chain(crate::fibre_transport::Stage::ALL.into_iter().filter(|_|plan.effects.fibre && flags.hair).map(|stage|crate::bundles::Kind::Fibre(stage,false))).filter(|&kind|graph.draws(kind)).map(|kind| {
                        pipelines::Role::geometry_key(kind, flags, &materials[draw.material],
                            draw.layout, slang.field_controls || slang.software_raster)
                    })
                })
                .collect();
        let camera_kernels = plan.decoupled.then(|| {
            let fixed_draws = !medium_sources && !program_trace && !slang.field_controls
                && !nodes.iter().any(|node| crate::compute::places_instances(input, &node.node));
            crate::passes::decoupled::KernelPlan::new(&draws, features, &plan, &render, &visibility, &records,
                &lit_camera_programs, refraction_capacity, !emitter_profiles.is_empty(), &mut slang,
                programs.as_ref(), &materials, fixed_draws)
        }).transpose()?;
        let empty = programs::Programs::default();
        let installed_programs=programs.as_ref().unwrap_or(&empty);
        let opaque = vork_slang::registry::FLAG_OPAQUE_BLOCKER;
        let instances: Vec<_> = draws
            .iter()
            .enumerate()
            .flat_map(|(i, d)| d.instances.clone().map(move |object| (i, object)))
            .collect();
        slang.path_fields = draws.iter().any(|draw| draw.implicit.is_some());
        let mut queues = crate::passes::path::StageQueues {
            propagation: slang.propagation.is_some(),
            medium: path_media.is_some(),
            first_outputs: None,
            mesh_sources: crate::emitters::has_sources(&draws, &instances, &materials, false),
            deferred_mesh_sources: instances.iter().any(|&(index, _)| {
                let draw = &draws[index];
                records[draw.material].tag[2] & vork_slang::registry::FLAG_CONSTANT_PROGRAM_EMISSION == 0
                    && crate::emitters::supports(draw, &materials[draw.material], false)
            }),
            fields: slang.path_fields,
            volume_emitters: slang.propagation.is_none() && medium.as_ref().is_some_and(|m| m.native.volume_emitters),
            field_emitters: draws.iter().any(|d| d.implicit.is_some() && crate::emitters::field_source(&materials[d.material])),
            physical_hair: installed_programs.has_physical_hair(),
            authored_queries: installed_programs.dependencies().trace,
            opaque_endpoints: records.iter().any(|r| r.tag[2] & vork_slang::registry::FLAG_NO_SURFACE_SCATTER != 0),
            lit_receivers: installed_programs.has_lit(),
            lit_visibility: records.iter().any(|r| r.tag[2] & (FLAG_LIT_HOOK | FLAG_LIT_IGNORES_RGB) == FLAG_LIT_HOOK) && (slang.propagation.is_some() || nodes.iter().any(|n|
                matches!(n.node.kind, NodeKind::Asset { .. }) || matches!(&n.node.kind, NodeKind::Light { shape, .. }
                    if !matches!(shape, vork_scene::LightShape::Environment) && (medium.is_some() || solids.count!=0 || n.node.kind.casts_shadows())))),
            // A kept camera may later enter a solid. Retain its boundary
            // pipeline with the installation and use the current proof at dispatch.
            camera_boundary: !camera_exterior || (kept_view && !occupancy.solids.is_empty()),
            solid: solids.count != 0,
            walk: random_walk,
            measure_optics: camera_programs.iter().any(|c| c.sensor),
            weight_arrivals: spectral || camera_programs.iter().any(|c| c.spectral || c.sensor),
            thickness: has_subsurface && render.settings.integrator.subsurface_method()==Some(vork_scene::v2::SubsurfaceMethod::Thickness),
            shadow_shade: records.iter().any(|r| r.tag[2] & (opaque | constants::FLAG_VERTEX_ALPHA) != opaque),
        };
        slang.path_field_sources = queues.field_emitters || queues.volume_emitters;
        slang.no_local_surface_sources &= !queues.mesh_sources && !slang.path_field_sources;
        // The geometry and visibility proofs are install facts. Compile the
        // lamp tree and MIS replay out of both hot stages on other scenes.
        slang.shared_lamp_hits = specular_lamp_receiver && light_plan.nodes.len()>1
            && slang.propagation.is_none() && !slang.procedural_hits && medium.is_none()
            && !queues.fields && !queues.authored_queries && !queues.shadow_shade
            // Replay keeps its receiver state in the boundary queues' interface record.
            && !queues.solid && !queues.camera_boundary
            && !queues.weight_arrivals && !queues.physical_hair && !crate::catcher::has_catchers(input);
        // GPU-authored extents require a device-side bound before a sun launch can own them.
        if render.settings.integrator.path().is_some_and(|p| p.quality.caustics.photon)
        {
            let reason = if draws.iter().enumerate().any(|(i,d)| d.evaluated() || compute.as_ref().is_some_and(|c| c.computed_draw(i))) {
                Some("the scene has GPU-evaluated geometry")
            } else if !queues.solid { Some("the scene has no proven closed dielectric solid") }
            else if !instances.iter().any(|&(index,_)| {
                let draw = &draws[index];
                records[draw.material].tag[2] & vork_slang::registry::FLAG_CONSTANT_PROGRAM_EMISSION != 0
                    && crate::emitters::supports(draw, &materials[draw.material], false)
            }) && {
                let possible_visibility = animation.possible_visibility_masks(&nodes);
                !light_plan.nodes.iter().copied().any(|id| {
                    crate::lights::photon_lamp(&nodes[id], id, possible_visibility[id], &links)
                })
            } { Some("no eligible sun, rectangle light or mesh emitter illuminates the scene") }
            else if queues.propagation { Some("the scene uses custom propagation") }
            else if queues.medium { Some("the scene contains a participating medium") }
            else if queues.fields { Some("the scene uses implicit fields") }
            else if queues.lit_receivers { Some("the scene uses custom lit receivers") }
            else if spectral && !dispersion_only { Some("the scene uses spectral transport beyond glass dispersion") }
            else if camera_programs.iter().any(|c| !c.standard_camera || c.sensor || c.spectral) { Some("the camera uses custom rays or sensor response") }
            else if crate::catcher::has_mattes(input) { Some("the scene uses matte catchers") }
            else { None };
            if reason.is_none() {
                // Bound every possible first dielectric. Open or moving boundaries
                // require a per-frame bound before their light paths can be owned.
                let bounds = occupancy.solids.iter().try_fold((Vec3::splat(f32::INFINITY),Vec3::splat(f32::NEG_INFINITY)), |(lo,hi), solid| {
                    solid.rest_bounds.map(|(a,b)| (lo.min(a),hi.max(b)))
                });
                if let Some((lo,hi)) = bounds {
                    let center = (lo+hi)*0.5;
                    let radius = (hi-lo).length()*0.5;
                    if center.is_finite() && radius.is_finite() && radius>0. {
                        slang.photon_bounds=Some([center.x,center.y,center.z,radius]);
                    }
                }
            }
            if slang.photon_bounds.is_none() {
                let reason = reason.unwrap_or("the dielectric solids lack finite stationary bounds");
                crate::warnings::dropped_once("photon_caustics_unavailable",
                    serde_json::json!({"path.caustics.photon":true,"reason":reason}),
                    format!("Photon caustics are unavailable because {reason}. Rendering with ordinary path tracing."));
            }
        }
        let sealed_glass = if slang.photon_bounds.is_none() {
            sealed_materials.extend(sealed_glass.materials);
            sealed_glass.receivers
        } else { Vec::new() };
        queues.camera_boundary |= slang.photon_bounds.is_some();
        // A scattered camera ray can enqueue a second coverage walk for
        // ray-owned controls, AOVs or denoising guides.
        let needs_medium_outputs = plan.effects.implicit || slang.propagation.is_some()
            || slang.denoise || (!render.aovs.is_empty() && allocation_dependencies.aovs
                && (installed_programs.writes_aovs() || crate::catcher::has_mattes(input)));
        // A proved opaque authored surface can color a guide, but cannot reject
        // a triangle candidate or contribute a transmitting contact.
        let blocks = |flags: u32| flags & (opaque | constants::FLAG_VERTEX_ALPHA) == opaque;
        let triangle_guides = queues.medium && !plan.effects.implicit && slang.denoise
            && render.aovs.is_empty() && !slang.procedural_hits
            && records.iter().all(|record| record.tag[0] == 0 || blocks(record.tag[2]));
        queues.plan_first_outputs(needs_medium_outputs, triangle_guides, || {
            // Include installed records a device-authored placement can select.
            !slang.procedural_hits && records.iter().all(|record|
                record.tag[0] == 0 && blocks(record.tag[2]))
        });
        timing.begin("install path trace stages");
        let mut trace = if plan.effects.path && transport_needed {
            crate::passes::path::install_trace(r, &slang, installed_programs, options, queues)?
        } else { None };
        // The view table sizes their arena (passes::path::interior_reservation).
        if let Some(trace) = &mut trace { trace.interiors = occupancy.overlap > 0; }
        // Each live staged path retains one row of this many solid descriptors.
        let (path_interior_row, path_interior_bound) = (occupancy.interior_row(), occupancy.interior_bound());
        timing.begin("plan and compile pipelines");
        let mut kernels:Vec<_>=camera_kernels.iter().flat_map(|plan|plan.kernels.iter().copied()).collect();
        let probe_kernels = crate::probes::kernels(features);
        if plan.effects.probes { kernels.extend(probe_kernels); }
        let instances: Vec<_> = draws
            .iter()
            .enumerate()
            .flat_map(|(i, d)| d.instances.clone().map(move |object| (i, object)))
            .collect();
        // The GI bit can omit fractional triangles only if no geometric trace
        // or compact probe evaluator observes it. Compute snapshots own a separate TLAS.
        let full_coverage_masks = if !crate::proofs::Group::Coverage.disabled() && rays && !plan.effects.trace && !plan.effects.path && !plan.effects.probes
            && draws.iter().any(|d| d.ray_nonopaque && materials[d.material].fractional_coverage) {
            let mut equivalent = if fixed_visibility { constants::RAY_VISIBILITY_ALL } else { 0 };
            for &(draw, object) in &instances {
                if equivalent == 0 { break; }
                let draw = &draws[draw];
                let material = &materials[draw.material];
                if draw.implicit.is_some() || (draw.ray_nonopaque && material.fractional_coverage) { continue; }
                let root = &roots[object as usize];
                if root.imported_pose.is_some() || draw.computed { equivalent = 0; break; }
                // Collapse and absence remove all ray bits together. Compare
                // the authored memberships before either can hide an instance.
                let mask = buffers::node_visibility_mask(&nodes, root.node) & root.imported_visibility;
                equivalent &= if !material.transparent && mask & constants::RAY_DIFFUSE != 0 { mask } else { !mask };
            }
            equivalent | constants::RAY_GI_OCCLUDER
        } else { 0 };
        let mesh_source_lighting = (plan.effects.reflections || plan.effects.ray_indirect || plan.effects.probes)
            && crate::emitters::has_sources(&draws, &instances, &materials, true);
        use crate::forward_variant::{
            FEATURE_SECONDARY_EXACT_LIGHTS, FEATURE_SECONDARY_NO_MESH_EMITTERS, FEATURE_SECONDARY_SINGLE_LIGHT,
        };
        let mut secondary_features = features;
        // Capacity includes animated lights that can appear in later frames.
        let light_capacity = light_plan.capacity();
        if light_capacity <= vork_slang::renderer_registry::REG_ANALYTIC_LIGHT_SAMPLES as usize {
            secondary_features |= FEATURE_SECONDARY_EXACT_LIGHTS;
        }
        if light_capacity <= 1 {
            secondary_features |= FEATURE_SECONDARY_SINGLE_LIGHT;
        }
        // Path can share the ray table, where transparent sources also qualify.
        if !mesh_source_lighting && (!plan.effects.path || !crate::emitters::has_sources(&draws, &instances, &materials, false)) {
            secondary_features |= FEATURE_SECONDARY_NO_MESH_EMITTERS;
        }
        let emitter_profiles_present = !emitter_profiles.is_empty();
        let reflections_kernel = plan.effects.reflections.then_some(
            pipelines::ProgramKernel::Reflections { features: secondary_features, emitter_profiles: emitter_profiles_present },
        );
        let gi_kernel = plan.effects.ray_indirect.then_some(
            pipelines::ProgramKernel::Gi { features: secondary_features, emitter_profiles: emitter_profiles_present },
        );
        kernels.extend(reflections_kernel);
        kernels.extend(gi_kernel);
        let emission_only = draws.iter().all(|draw| !materials[draw.material].receives_lighting);
        slang.no_spatial_lighting = emission_only || mesh_source_lighting
            || !plan.effects.denoise || plan.transparent || plan.effects.path || plan.effects.subsurface
            || medium.is_some() || spectral || records.iter().any(|record|record.tag[0]!=0)
            || light_plan.capacity()>vork_slang::renderer_registry::REG_ANALYTIC_LIGHT_SAMPLES as usize;
        // Emission-only views also use the compact centroid kernel. Their view
        // flags skip the gather, and they need no general transparency walks.
        slang.centroid_composition = (!slang.no_spatial_lighting || emission_only) && camera_kernels.as_ref().is_some_and(|camera| camera.implicit_slots)
            && !plan.effects.subsurface && !plan.screen_refraction;
        let has_catchers = crate::catcher::has_catchers(&scene) && (allocation_dependencies.beauty || allocation_dependencies.catcher);
        if let Some(camera) = &camera_kernels {
            use crate::{graph::Pass, passes::decoupled};
            let graph = crate::graph::Graph::for_view(&plan, readback.any(), output_dependencies, &render.settings)?;
            if graph.runs(Pass::Visibility) || (field_controls && graph.runs(Pass::Forward)) {
                let facts = decoupled::LightingFacts {
                    scene: &scene, plan: &plan, cameras: &camera_programs, nodes: &nodes, lights: &light_plan,
                    has_catchers, has_media: medium.is_some(), spectral, probe_lit: camera.probe_lit(),
                    evaluation_words: camera.evaluation_words, materials: camera.material_count, emission_only, mesh_source_lighting,
                };
                let shape = decoupled::ViewShape::new(&plan, camera.table_only(), refraction_capacity,
                    reservations.visibility_pool, decoupled::mesh_corners(&draws));
                let (exposure, _) = crate::plan::sampling_counts(&render, true);
                decoupled::admit_camera(r.planning_memory(r.camera_memory), facts, &render, &graph, exposure, plan.visibility_samples, None, shape,
                    &decoupled::camera_limits(r.device.limits()))?;
            }
        }
        let (pipelines, kernel_inputs) = if builtin {
            (r.cached_pipelines(raster_samples), Default::default())
        } else {
            r.program_pipelines(raster_samples, ray_shadows, slang.clone(), &geometry_keys, &kernels)?
        };
        let geometry_recipes = pipelines.declare_geometry(geometry_keys);
        let camera_recipes = camera_kernels.as_ref()
            .map(|plan| crate::passes::decoupled::CameraRecipes::declare(r, &pipelines, plan, &kernel_inputs, variants))
            .transpose()?;
        let reflections_recipe = reflections_kernel.map(|kernel| {
            pipelines::KernelRecipe::declare(r, &pipelines, kernel, &kernel_inputs, variants, "hardware reflections")
        });
        let gi_recipe = gi_kernel.map(|kernel| {
            pipelines::KernelRecipe::declare(r, &pipelines, kernel, &kernel_inputs, variants, "ray-traced diffuse indirect")
        });
        let probe_recipes = render.settings.integrator.probe_volume().map(|(_, bounces)| {
            let recipes = crate::probes::declare_pipelines(r, &pipelines, probe_kernels, &kernel_inputs, variants);
            (recipes, bounces)
        });
        timing.begin("finish textures and pipelines");
        let cached=&*pipelines;
        let effects_compiler=Some({let pipelines=pipelines.clone();scope.spawn(move ||pipelines.ensure_effects(r,effects))});
        let probe_compiler = probe_recipes.map(|(recipes, bounces)| {
            let pipelines = pipelines.clone();
            (scope.spawn(move || crate::probes::pipelines(r, &pipelines, recipes)), bounces)
        });
        // Independently authored AOVs and catcher references require fixed sampling.
        let path = trace.map(|trace| {
            let quality = &render.settings.integrator.path().expect("path trace").quality;
            let adaptive = quality.adaptive.enabled && render.aovs.is_empty() && !crate::catcher::has_catchers(input) && std::env::var_os("VORK_AUDIT_FIXED_SAMPLES").is_none();
            crate::passes::path::Pipeline::new(r, trace, adaptive, random_walk, path_media, quality.bounces.volume, options)
        });
        let asset_pipeline_start = Instant::now();
        let (decoupled, reflections, gi, geometry_pipelines) = std::thread::scope(|scope| {
            let assets = scope.spawn(|| cached.ensure_assets(r, &plan));
            let geometry = scope.spawn(|| pipelines.install_geometry(r, &geometry_recipes));
            let reflections = reflections_recipe.map(|recipe| {
                let pipelines = &pipelines;
                scope.spawn(move || pipelines.install_hit(r, recipe, variants))
            });
            let gi = gi_recipe.map(|recipe| {
                let pipelines = &pipelines;
                scope.spawn(move || pipelines.install_hit(r, recipe, variants))
            });
            let decoupled = camera_kernels.as_ref().zip(camera_recipes).map(|(kernels, recipes)|
                crate::passes::decoupled::Install::new(r, &pipelines, &draws, &plan, &render,
                    ray_refraction, refraction_capacity, variants, kernels, recipes)).transpose();
            use pipelines::join;
            join(assets)?;
            anyhow::Ok((decoupled?,
             reflections.map(join).transpose()?,
             gi.map(join).transpose()?,
             join(geometry)?))
        })?;
        let software_geometry = (pipelines.software_raster && !plan.decoupled && graph.rasterizes()).then(|| crate::passes::decoupled::RasterGeometry::new(r,&draws,&plan)).transpose()?;
        // Stop at a driver failure creating these pipelines instead of building
        // the rest of the scene on a lost device.
        r.errors.check()?;
        let mut default_channels=vec![0f32,0.,0.,0.,1.,1.,1.,1.];
        if let Some(stride)=draws.iter().filter(|d|d.curves.is_some() && d.rasterized()).map(|d|d.layout.attribute_stride()).max() {
            default_channels.resize(default_channels.len().max(stride as usize/4),0.);
        }
        let vertex_defaults = init(
            &r.device,
            "default vertex channels",
            bytemuck::cast_slice(&default_channels),
            wgpu::BufferUsages::VERTEX,
        );
        pipeline_ms +=
            asset_pipeline_start.elapsed().as_secs_f64() * 1000. + textures.pipeline_ms.get();
        // Texture GPU work runs while geometry and its pipelines are installed.
        // Complete readback/alpha correction before any shadow or colour draw.
        // Decoder ownership outlives source metadata; unused images retain the
        // same error behavior and every worker finishes before scene readiness.
        image_decoders.finish()?;
        let texture_finish = Instant::now();
        textures.preparation.finish(r)?;
        textures.upload_ms.set(textures.upload_ms.get() + texture_finish.elapsed().as_secs_f64() * 1000.);
        let object_bytes = (objects.len().max(1) * std::mem::size_of::<GpuObject>()) as u64;
        let object_limit = crate::residency::buffer_room(&r.device, limits.max_buffer_size.min(limits.max_storage_buffer_binding_size), object_bytes);
        ensure!(
            object_bytes <= object_limit,
            crate::gpu_memory::device_limit(format_args!("object storage (backend {:?}, adapter {:?}, driver {:?})",r.adapter_info.backend,r.adapter_info.name,r.adapter_info.driver), format_args!("{object_bytes} bytes"), format_args!("{object_limit} bytes"), "reduce geometry instance count")
        );
        let direct_instances = init(&r.device, "direct camera instances",
            bytemuck::cast_slice(&vec![0u32; objects.len().max(1)]), wgpu::BufferUsages::VERTEX);
        let geometry_vertex_bytes = draws
            .iter()
            .flat_map(|d| [d.vertices.clone(), d.attributes.clone()])
            .collect::<std::collections::HashSet<_>>()
            .iter()
            .map(|buffer| buffer.size())
            .sum();
        // The compute bridge broadcasts one evaluated parent per draw. GPU-written
        // transforms must never enter the per-instance CPU dirty/upload path.
        let dynamic_objects = roots
            .iter()
            .enumerate()
            .filter_map(|(i, root)| {
                let computed = compute.as_ref().and_then(|c| {
                    draws.iter().enumerate().find(|(id, d)| {
                        c.computed_draw(*id) && d.instances.contains(&(i as u32))
                    }).map(|(_, d)| d.instances.start as usize)
                });
                match computed {
                    Some(parent) => (i == parent).then_some(i),
                    None => (nodes[root.node].dynamic || root.imported_pose.is_some()).then_some(i),
                }
            })
            .collect();
        let empty_blas = Default::default();
        let retained_blas = options.previous_resources.as_ref().map(|previous| {
            let same_device = previous.device.as_ref() == Some(&r.device);
            (if same_device { previous.blas.as_ref() } else { &empty_blas }, &mut static_resources.blas)
        });
        timing.begin("install acceleration structures");
        // Compute queries have their own immutable acceleration snapshot.
        // View acceleration structures are consumed only by rendered frames.
        let rays = (rays && !options.simulation_outputs_only)
            .then(|| crate::rt::Rays::new(r, &draws, &instances, &objects, &plan.casters.instances[0], ray_refraction || effects.ray_indirect || effects.reflections || crate::rt::other_hit_surfaces(&scene) || program_coverage || program_trace, full_coverage_masks != 0, &materials, &render.settings.integrator, film_radius, &solids.boundaries, &solids.owners, &subsurface_ids, &occupancy.solids, medium_sources, retained_blas))
            .transpose()?;
        timing.begin("release installation temporaries");
        // Point shape construction and immutable compute-query snapshots need
        // the retained source topology. Only computed publications keep it after
        // their installation lowerings have acquired the shared shape.
        for draw in &mut draws {
            if !draw.computed && draw.exit_geometry.as_ref().is_some_and(|g|!g.point_centers.is_empty()) {draw.exit_geometry=None;}
        }
        timing.begin("finish scene resources and join install workers");
        let capture_controls = input.materials.values().any(|m| {
            m.implementation() != vork_scene::v2::MaterialImplementation::OpenPbr
                && m.inputs.values().any(|v| {
                    let name = match v {
                        vork_scene::v2::Input::Texture(t) => Some(&t.image),
                        _ => None,
                    };
                    name.is_some_and(|n| input.images.get(n).is_some_and(|i| i.render.is_some()))
                })
        });
        let fibre = if effects.fibre {
            let suns:Vec<_>=light_plan.nodes.iter().map(|&i|matches!(&nodes[i].node.kind,NodeKind::Light {shape:vork_scene::LightShape::Sun,..})).collect();
            let resolution=light_plan.nodes.iter().map(|&i| match &nodes[i].node.kind {
                NodeKind::Light {..}=>crate::constants::FIBRE_CAPTURE_RESOLUTION.max(fibre_view_side),_=>1
            }).max().unwrap_or(1);
            let capture_plan=crate::fibre_transport::Plan::new(&suns,resolution,r.planning_memory(r.max_texture_allocation),&limits)?;
            Some(crate::fibre_transport::Persistent::new(r,capture_plan,suns.len(),&pipelines.fibre_capture_layout,
                programs.as_ref().map_or(Default::default(), |p|p.dependencies()),plan.deform))
        } else {None};
        let probes = probe_compiler.map(|(compiler, bounces)| {
            let dependencies = programs.as_ref().map_or(Default::default(), |p| p.dependencies());
            let timed = dependencies.time || medium.as_ref().is_some_and(|m| crate::proofs::Group::Fog.disabled() || m.native.time_dependent) || compute.is_some() || plan.deform || animation.has_material_bindings();
            {
                let mut field=probe_field.context("retained indirect lighting: missing receiver field")?;
                if let Some(rays)=rays.as_ref().filter(|r|r.probe_emitters) {field.header.visibility_policy[3]=rays.emitters;}
                let pipelines = pipelines::join(compiler)?;
                crate::probes::Volume::new(r, pipelines, field, bounces, timed, plan.exposure_samples, !render.settings.pinhole_instant && animation.has_shutter_animation(), dependencies, dependencies.time || compute.is_some() || plan.deform || animation.has_material_bindings(), !programs.as_ref().is_some_and(|p|p.has_lit()))
            }
        }).transpose()?;
        for draw in &mut draws {
            draw.ray_corners = None;
            if draw.computed {draw.exit_geometry=None;}
        }

        let effect_wait = Instant::now();
        if let Some(compiler) = effects_compiler {
            compiler.join().map_err(|panic| crate::failure::panicked("scene effect pipeline compiler", panic))??;
        }
        pipeline_ms += effect_wait.elapsed().as_secs_f64() * 1000.;
        let sampling = crate::sampling::Parameters::new(&r.device, &scene, &render, allocation_dependencies, plan.exposure_samples);
        if options.previous_resources.is_some() {
            static_resources.device.get_or_insert_with(|| r.device.clone());
            static_resources.views = std::sync::Arc::new(textures.resident.take());
        }
        if let Some(capture) = &compiler_inputs {
            ensure!(capture.lock().unwrap().valid(), "compiler inputs changed during installation; retry the command");
        }
        let mut take_indices = std::collections::BTreeMap::new();
        if options.simulation_outputs_only {
            for (name, geometry) in &input.geometry {
                if matches!(geometry.topology, vork_scene::Topology::Triangles)
                    && crate::computed_geometry::dynamic(input, geometry) {
                    take_indices.insert(name.clone(), crate::take_capture::triangle_indices(geometry, &buffer_data)?);
                }
            }
        }
        let take_instances = if options.simulation_outputs_only {
            program_buffers.as_ref().map(|buffers| {
                crate::take_capture::RigidCapture::install(r, input, buffers, &nodes, &roots, &draws, &options.admitted.rigid_receipts)
            }).transpose()?.flatten()
        } else {
            None
        };
        let glass_rows: std::collections::HashMap<_, _> = draws.iter().filter(|draw| materials[draw.material].transmissive)
            .flat_map(|draw| draw.instances.clone()).map(|row| (row, roots[row as usize].node)).collect();
        let labels = std::sync::Arc::new(crate::frame::AuthoredNodeLabels::new(
            glass_rows.values().copied().chain(normal_rows.iter().map(|row| row.node)),
            |i| (nodes[i].parent, nodes[i].node.name.as_str())));
        let transmission_nodes = crate::frame::TransmissionNodes { owners: glass_rows, labels: labels.clone() };
        let installed = Self {
            session_view,
            take_indices,
            take_instances,
            pinned_variants: options.variants.fallback(),
            ray_history: None,
            initial_pose_time: options.initial_time.clone(),
            warnings: Default::default(),
            opened: opened.clone(),
            nested_world: options.view_picture,
            compiler_inputs,
            editable_camera_poses: Vec::new(),
            edit_animated_inputs: if kept_view {animated_inputs} else {Default::default()},
            first_program_material: native_ids.iter().find(|(_, slot)| materials[**slot].program != 0)
                .map(|(name, _)| scene.origins.get(&format!("materials.{name}"))
                    .filter(|_| name.starts_with('~')).map(|paths| paths.join(", ")).unwrap_or_else(|| name.clone())),
            authored_normal_warnings: std::sync::Arc::new(crate::frame::AuthoredNormalWarnings { rows: normal_rows, labels }),
            editable_bindings,
            static_resources,
            has_subsurface,
            camera_emission_only: emission_only,
            has_catchers,
            geometry_stages,
            footage: std::mem::take(&mut textures.footage), file_images,
            reservations,
            sampling,
            displacement,
            compositor,
            image_order: planned_image_order,
            image_settings: views.into_iter().skip(1).map(|view| view.settings).collect(),
            main_outputs: output_dependencies,
            shadows: crate::residency::Cache::new(&r.residency),
            compute,
            dense,
            computed_geometry,
            rays,
            animation,
            dynamic_objects,
            instance_poses: Default::default(),
            pipelines,
            camera_obstructions,
            camera_solids: if kept_view && plan.effects.path && occupancy.solids.iter().all(|solid| solid.rest_bounds.is_some()) {occupancy.solids} else {Vec::new()},
            plan,
            graph,
            transients,
            path,
            reflections,
            decoupled,
            software_geometry,
            gi,
            gi_budget: Default::default(),
            reflection_budget: Default::default(),
            probes,
            fibre,
            geometry_vertex_bytes,
            geometry_pipelines,
            vertex_defaults,
            direct_instances,
            environment,
            scattering_fits,
            shared_connection_visibility,
            full_coverage_masks,
            propagation_base: record_words + propagation_offset as u32,
            curve_projection: if kept_view {curve_projection} else {Default::default()},
            curve_sides, camera_views,
            camera_exterior,
            path_interior_row,
            path_interior_bound,
            film_radius,
            camera_programs,
            spectral,
            dispersion_only,
            photon_bounds: slang.photon_bounds,
            links,
            medium_edit: if options.previous_resources.is_some() { medium.as_ref().map(|m| m.edit_layout()).transpose()?.flatten() } else { None },
            medium_base,
            medium_vacuum,
            environment_base: record_words,
            has_media: medium.is_some(),
            has_interior_media: medium.is_some() && transport.finite_media.iter().any(|name| stages[name].surface),
            mesh_source_lighting,
            medium_certified_times: medium.as_ref().filter(|m| m.needs_time_certificate(input)).map(|_| medium::certification_times(input)),
            emitter_profiles,
            assets,
            pipeline_ms,
            environment_install_ms,
            checked_shader_capacity: true,
            material_table,
            material_bind_ms,
            asset_decode_ms,
            texture_upload_ms: textures.upload_ms.get(),
            texture_cache_hits: textures.cache_hits.get(),
            render,
            scene,
            nodes,
            targets,
            roots,
            transmission_nodes: std::sync::Arc::new(transmission_nodes),
            object_ids: std::sync::Arc::new(serde_json::Value::Array(object_ids)),
            camera,
            light_plan,
            pane_suns,
            sealed_materials,
            sealed_glass,
            draws,
            implicit_fields:implicit_fields.into_values().collect(),
            draw_groups,
            materials,
            surface_bucket_count: (surface_buckets.len() as u32).max(1),
            objects: std::sync::Arc::new(objects),
            display_program,
            surface_dependencies: programs.as_ref().map_or(Default::default(), |p|p.program_dependencies()),
            main_subset: None,
            capture_controls,
            readback,
            install_time: Duration::ZERO,
            install_stages_ms: Vec::new(),
        };
        Ok(installed)
    }
    pub(crate) fn set_request_denoise(&mut self, renderer: &Renderer, settings: &vork_scene::Settings) -> Result<bool> {
        let active = &self.render.settings;
        let denoiser = settings.integrator.denoiser();
        if active.integrator.denoiser() == denoiser && active.reconstruct == settings.reconstruct
            && active.explicit_denoise == settings.explicit_denoise { return Ok(true); }
        if !self.image_order.is_empty() || self.scene.has_composition_parts()
            || self.warnings.contains_code("denoiser_unavailable")
            || active.integrator.is_path() != settings.integrator.is_path()
            || (settings.reconstruct || denoiser.is_some()) && !self.plan.effects.denoise
            || denoiser.is_some() && crate::denoise::ensure_runtime(renderer).is_err()
        {
            return Ok(false);
        }
        for current in [&mut self.render.settings, &mut self.scene.render.settings] {
            let slot = match &mut current.integrator {
                vork_scene::Integrator::Path(path) => &mut path.denoiser,
                vork_scene::Integrator::Raster(raster) => &mut raster.denoiser,
            };
            *slot = denoiser.cloned();
            current.reconstruct = settings.reconstruct;
            current.explicit_denoise = settings.explicit_denoise;
        }
        Ok(true)
    }

    /// Frame slots own the output attachments. Reuse the world when the new
    /// camera extent preserves its install-time geometry and camera proofs.
    pub(crate) fn resize_view(&mut self, renderer: &Renderer, scene: &Scene) -> Result<bool> {
        let size = scene.render.resolution;
        let old = self.render.resolution;
        if old == size { return Ok(true); }
        let fibre_side = |[w, h]: [u32; 2]| crate::constants::FIBRE_CAPTURE_RESOLUTION.max(w.max(h));
        if self.fibre.is_some() && fibre_side(old) != fibre_side(size) { return Ok(false); }
        // Custom or animated optics can lose their calibration at a new aspect.
        // Re-evaluate a static standard lens at the requested extent.
        if u64::from(old[0]) * u64::from(size[1]) != u64::from(size[0]) * u64::from(old[1]) {
            for camera in &self.camera_programs {
                if !camera.standard_camera || self.edit_animated_inputs.contains_key(&camera.material) {
                    return Ok(false);
                }
                let state = self.nodes[camera.node].camera.as_ref().expect("installed camera");
                state.calibration(size[0] as f32 / size[1] as f32)?;
            }
        }
        let camera = self.session_view.map(|_| Node::SESSION_VIEW_NAME).or(scene.render.camera.as_deref());
        let views = crate::camera_program::views_for_camera(scene, &self.nodes, &self.animation,
            &self.initial_pose_time, &self.image_order, camera);
        if !self.curve_sides.is_empty() && crate::curves::project(scene, &self.nodes, &self.curve_projection, &self.animation, &views)? != self.curve_sides {
            return Ok(false);
        }
        let mut render = self.render.clone();
        render.resolution = size;
        let studio_workspace = self.graph.views.entries[self.graph.views.camera].studio_workspace
            .map(|_| crate::passes::resolve::studio_workspace(&renderer.device.limits(), size, self.pipelines.raster_samples)).transpose()?;
        self.check_visibility_budget(renderer, &render, self.plan.visibility_samples)?;
        if !self.camera_solids.is_empty() {
            let resolutions: Vec<_> = std::iter::once(size).chain(views.values().flatten().copied()).collect();
            let balls = crate::camera_program::origin_balls(&self.camera_programs, &self.nodes, &self.edit_animated_inputs,
                &resolutions, self.film_radius, |id| crate::passes::path::position_at_rest(id, &self.nodes, &self.animation, &self.targets))?;
            self.camera_exterior = crate::passes::path::camera_exterior(&self.camera_solids, balls.as_deref());
        }
        self.render = render;
        self.scene.render.resolution = size;
        self.camera_views = views;
        let camera = &mut self.graph.views.entries[self.graph.views.camera];
        camera.extent = size;
        camera.studio_workspace = studio_workspace;
        camera.path_budget = Default::default();
        self.transients.submit.lock().unwrap().invalidate_captures();
        self.gi_budget = Default::default();
        self.reflection_budget = Default::default();
        if let Some(camera) = &mut self.decoupled { camera.reset_budgets(); }
        Ok(true)
    }

    /// Retained shots have released their frame slots before changing budgets.
    pub(crate) fn set_sampling(&mut self, r: &Renderer, samples: u32, seed: u32) -> Result<()> {
        if samples == self.render.settings.samples && seed == self.render.settings.seed {
            return Ok(());
        }
        use vork_limits::{MAX_RENDER_SAMPLES, MIN_RENDER_SAMPLES};
        ensure!((MIN_RENDER_SAMPLES..=MAX_RENDER_SAMPLES).contains(&samples),
            "render samples must be in {MIN_RENDER_SAMPLES}..={MAX_RENDER_SAMPLES}");
        let mut render = self.render.clone();
        render.settings.samples = samples;
        render.settings.seed = seed;
        let (exposure, visibility, passes) =
            crate::plan::ScenePlan::sample_reservations(&render, self.plan.effects.path, self.animation.has_shutter_animation());
        let visibility=self.main_outputs.visibility_samples(&render.settings,visibility);
        self.check_visibility_budget(r, &render, visibility)?;
        if let Some(decoupled) = &mut self.decoupled {
            let image_visibility = if self.image_settings.iter().any(|s| !s.integrator.is_path()) { samples } else { 1 };
            decoupled.set_visibility_budget(r, &self.pipelines, visibility.max(image_visibility))?;
        }

        let sampling = crate::sampling::Parameters::new(&r.device, &self.scene, &render, self.plan.effects.outputs.unwrap_or_default(), exposure);
        if let Some(probes) = &mut self.probes
            && probes.set_exposure_budget(r, exposure)?
            && let Some(shadows) = self.shadows.get() {
            self.shadows.insert(shadows.rebind_probes(probes.storage()), 0);
        }

        for settings in &mut self.image_settings {
            settings.samples = samples;
        }
        for view in &mut self.graph.views.entries[self.graph.views.images.clone()] {
            let crate::views::ViewKind::Image { render: image, .. } = &mut view.kind else { unreachable!("installed image view") };
            image.settings.settings.samples = samples;
            (image.exposure_samples, image.visibility_samples) = crate::plan::sampling_counts(&image.settings, false);
        }
        for image in self.footage.values_mut().filter_map(|image| image.canvas.as_mut()) {
            image.set_sample_budget(samples);
        }
        if !self.image_order.is_empty() {
            self.transients.submit.lock().unwrap().invalidate_captures();
        }
        self.scene.render.settings.samples = samples;
        self.scene.render.settings.seed = seed;
        self.render = render;
        self.sampling = sampling;
        self.gi_budget = Default::default();
        self.reflection_budget = Default::default();
        if let Some(camera) = &mut self.decoupled { camera.reset_budgets(); }
        (self.plan.exposure_samples, self.plan.visibility_samples, self.plan.samples) = (exposure, visibility, passes);
        r.errors.check()
    }

    pub fn render(&self) -> &vork_scene::Render {
        &self.render
    }
    /// Change the fallback used by the frame and the authored camera cut track.
    /// A different camera is reusable only where the installation already proved
    /// its optics and origins, and no installed view or geometry depends on the choice.
    pub(crate) fn select_camera(&mut self, name: Option<&str>, diagnostic: Option<&vork_time::Request>) -> bool {
        if self.scene.render.camera.as_deref() == name { return true; }
        if self.animation.plays_camera_cuts() || self.probes.is_some() || !self.curve_sides.is_empty()
            || !self.image_order.is_empty() || !self.nodes[self.camera].camera.as_ref().is_some_and(|state| state.standard_camera) {
            return false;
        }
        let Some(camera) = self.nodes.iter().position(|node| matches!(node.node.kind, NodeKind::Camera { .. })
            && name.is_none_or(|name| node.node.name == name)) else { return false };
        let node = &self.nodes[camera];
        if !node.camera.as_ref().is_some_and(|state| state.standard_camera)
            || !self.camera_views.get(&node.node.name).is_some_and(|sizes| sizes.contains(&self.render.resolution))
            || diagnostic.is_some_and(|request| !self.camera_obstructions.covers(camera, request)) {
            return false;
        }
        self.camera = camera;
        self.render.camera = name.map(str::to_owned);
        self.scene.render.camera.clone_from(&self.render.camera);
        true
    }

    pub(crate) fn obstruction_at(&self, request: &vork_time::Request) -> Option<crate::mesh_obstruction::Obstruction> {
        let camera = self.animation.camera_at_request(request, self.camera).ok()?;
        self.camera_obstructions.get(camera, request)
    }

    /// The name of the camera that renders at `time` (camera cuts included).
    pub fn camera_name_at_request(&self, time:&vork_time::Request) -> Result<&str> {
        Ok(&self.nodes[self.animation.camera_at_request(time,self.camera)?].node.name)
    }
    pub fn scene(&self) -> &Scene {
        &self.scene
    }
    /// Transient bytes all frame slots and views requested, and bytes the
    /// frame graph allocated for them.
    pub fn transient_bytes(&self) -> (u64, u64) {
        self.transients.bytes()
    }
    pub fn depth_unit_m(&self) -> f32 {
        self.nodes[self.camera].camera.as_ref().and_then(|c|c.calibration(self.render.resolution[0] as f32/self.render.resolution[1] as f32).ok().flatten()).map_or(1.,|c|c[1][1]/65535.)
    }
    /// Spill arena bytes for a new frame slot: the interiors the current view
    /// table can keep live, or the larger demand a replay has already learned.
    /// Views and samples change on retained installs, so this is evaluated per
    /// slot rather than once at install.
    pub(crate) fn spill_reservation(&self, r: &Renderer) -> u64 {
        self.reservations.dielectric_spill.max(crate::passes::path::interior_reservation(self, r).unwrap_or(0))
    }
    pub(crate) fn refresh_frame_slot(&self, r: &Renderer, slot: &mut FrameSlot) -> Result<()> {
        self.refresh_volume_slot(r, slot, slot.volume_endpoints)
    }

    pub(crate) fn refresh_volume_slot(&self, r: &Renderer, slot: &mut FrameSlot, volume_endpoints: bool) -> Result<()> {
        ensure!(!slot.pending, "cannot replace a submitted frame slot");
        let precision = if slot.view.float_output { crate::ReadbackPrecision::Float } else { crate::ReadbackPrecision::Packed };
        let mut replacement = FrameSlot::new_recording(self, r, precision, None, volume_endpoints)?;
        std::mem::swap(&mut replacement.ring, &mut slot.ring);
        std::mem::swap(&mut replacement.spare_ring, &mut slot.spare_ring);
        replacement.ring.rebind_pixels(&replacement.view.post.pixels);
        for ring in &mut replacement.spare_ring { ring.rebind_pixels(&replacement.view.post.pixels); }
        if let Some((output, bind)) = &replacement.ring.output {
            replacement.view.output = output.clone();
            replacement.view.output_bind = bind.clone();
        } else {
            // Library attachments set through set_output are not ring-owned.
            replacement.view.output = slot.view.output.clone();
            replacement.view.output_bind = slot.view.output_bind.clone();
        }
        replacement.nominal_frame = slot.nominal_frame;
        replacement.nominal_request = slot.nominal_request.clone();
        // The new accumulation buffers contain none of the accepted prefix.
        // Replay it with the same shutter sequence and requested endpoint.
        replacement.sample_window = slot.sample_window.map(|window| crate::shot::SampleWindow { first: 0, ..window });
        replacement.stream_samples = slot.stream_samples;
        replacement.stop_still = slot.stop_still.clone();
        replacement.profile = slot.profile;
        replacement.write_color = slot.write_color;
        replacement.retain_simulation_checkpoint = slot.retain_simulation_checkpoint;
        replacement.completed = slot.completed.take();
        *slot = replacement;
        Ok(())
    }

    /// Render one frame, growing frame storage on the same installation if needed.
    pub fn render_frame(&mut self, r: &Renderer, slot: &mut FrameSlot, time: f32) -> Result<crate::FrameOutput> {
        self.render_frame_readback(r, slot, time, slot.all_outputs())?.unpack()
    }

    pub(crate) fn render_frame_readback(&mut self, r: &Renderer, slot: &mut FrameSlot, time: f32, outputs: ReadbackOutputs) -> Result<FrameReadback> {
        let request = vork_time::Request::Numeric(time);
        let index = request.nearest_frame(self.render.fps)?;
        crate::shot::expose_until_accepted(r, self, std::slice::from_mut(slot), 0, index, &request, outputs, |_, _| {})
    }

    /// Drain rejected work and rebuild only frame storage, preserving encoder surfaces
    /// and outstanding output leases. The scene and its shared caches stay installed.
    /// Callers must include every frame slot of this install: all are replaced
    /// (Transients::begin_generation); on error they are unusable.
    pub fn redo_frame(
        &mut self, r: &Renderer, slots: &mut [FrameSlot],
        mut demand: crate::Reservations, frame: usize,
    ) -> Result<u32> {
        ensure!(!slots.is_empty(), "redo needs a frame slot");
        let mut growths = 0;

        loop {
            let mut pending = slots.iter_mut().filter(|slot| slot.pending).collect::<Vec<_>>();
            pending.sort_unstable_by_key(|slot| slot.publication_sequence());
            for slot in pending {
                let independent = self.graph.views.images.is_empty();
                match slot.collect_for_redo(r, independent) {
                    Ok(()) => {},
                    Err(error) if crate::failure::cause::<crate::frame::LoopExhaustion>(&error).is_some()
                        && self.transients.check_recording().is_err() => {
                        return Err(error.context(crate::frame::RefusedDuringRedo { frame: slot.nominal_frame, demand }));
                    }
                    // A refused successor keeps no completed frame: it is resubmitted
                    // after the redo, and the frame loop handles its refusal then.
                    Err(error) if crate::failure::cause::<crate::FrameRefused>(&error).is_some() => {},
                    Err(error) => match error.downcast_ref::<crate::FrameRedo>() {
                        Some(redo) => {
                            demand=demand.max(redo.0);

                        },
                        None => return Err(error),
                    },
                }
            }
            let grown = self.reservations.max(demand);
            ensure!(grown != self.reservations,
                crate::gpu_memory::DeviceLimit(format!("frame storage cannot grow beyond {:?}: a shading band of camera evaluations, or a merge batch of transparent fragments, needs more records than the device can address",
                    self.reservations)));

            // Slot order need not be submission order. Another drained slot can
            // reveal probe demand after we have already collected a successor.
            if grown.probe_pages > self.reservations.probe_pages {
                for slot in slots.iter_mut() {
                    slot.completed = None;
                }
                self.probes.as_mut().context("probe demand without installed probes")?.rebuild(r)?;
                // Every shadow reader pins the old probe bindings. Rebuild the
                // shared dependency and invalidate all provisional captures.
                let replacement=self.shadows().rebind_probes(self.probes.as_ref().unwrap().storage());
                self.shadows.insert(replacement, 0);
            }
            self.transients.probe_collection = Default::default();
            if grown.visibility_pool > self.reservations.visibility_pool
                || grown.fragment_regions != self.reservations.fragment_regions
                || grown.transparent_fragments > self.reservations.transparent_fragments
                || grown.shading_evaluations > self.reservations.shading_evaluations
            {
                // Provisional camera passes skip expensive shading on overflow.
                // Start the larger recording with its cold budget.
                if let Some(camera) = &mut self.decoupled { camera.reset_budgets(); }
            }
            self.reservations = grown;
            growths += 1;
            self.transients.publication_checks = Default::default();
            self.transients.begin_generation();
            for slot in slots.iter_mut() {
                self.refresh_frame_slot(r, slot)?;
            }
            self.transients.release_previous_generations();
            self.transients.submit.lock().unwrap().invalidate_captures();
            if !self.requires_previous_images() { return Ok(growths); }
            if frame == 0 {
                let mut encoder = r.device.create_command_encoder(&Default::default());
                for image in self.graph.views.image_renders() { image.clear(&mut encoder); }
                crate::command_finish::Segments::submit(&r.queue, encoder);
                self.transients.submit.lock().unwrap().image_revision += 1;
                return Ok(growths);
            }
            let mut warm_slot = self.create_frame_slot(r, Default::default())?;
            let slot = &mut warm_slot;
            slot.write_color = true;
            // Restore the previous published generation before pre-capture readers.
            // Seek replay also restores temporal history and frame simulations.
            let warm = slot.submit_indexed_outputs(self, r, u32::try_from(frame - 1)?, vork_time::Request::Frame(u32::try_from(frame-1)?,self.render.fps), crate::ReadbackOutputs::default())
                .and_then(|()| slot.collect_readback(r).map(drop));
            match warm {
                Ok(()) => return Ok(growths),
                // The previous frame was refused and skipped; its replay is too.
                Err(error) if crate::failure::cause::<crate::FrameRefused>(&error).is_some() => return Ok(growths),
                Err(error) => match error.downcast_ref::<crate::FrameRedo>() {
                    Some(redo) => {demand=redo.0;},
                    None => return Err(error),
                },
            }
        }
    }

    pub(crate) fn requires_previous_images(&self) -> bool {
        !self.graph.views.images.is_empty() && (
            self.probes.as_ref().is_some_and(|p| p.dependencies.images)
            || self.fibre.as_ref().is_some_and(|p| p.dependencies.images)
        )
    }

    pub fn create_frame_slot(
        &self,
        r: &Renderer,
        precision: crate::ReadbackPrecision,
    ) -> Result<FrameSlot> {
        r.errors.check()?;
        let slot = FrameSlot::new(self, r, precision);
        r.errors.check()?;
        slot
    }
}

/// Primitive-major slots let the persistent recorder issue one instanced draw per
/// geometry/material group, even when an instance has several primitives.
fn group_draws(
    nodes: &[EvalNode],
    compute_nodes: &std::collections::HashSet<usize>,
    reference_nodes: &std::collections::BTreeSet<String>,
    materials: &[Material],
    draws: &mut Vec<Draw>,
    objects: &mut Vec<Object>,
    roots: &mut Vec<MeshRoot>,
    carrier_rows: &mut [u32],
    normal_materials: &std::collections::HashMap<u32, &std::sync::Arc<crate::frame::AuthoredNormalMaterial>>,
    transparent_instancing: bool,
) -> (Vec<std::ops::Range<usize>>, Vec<crate::frame::AuthoredNormalRow>) {
    let mut group_ids = std::collections::HashMap::new();
    let mut groups: Vec<Vec<Draw>> = Vec::new();
    for draw in draws.drain(..) {
        let node_index = roots[draw.object as usize].node;
        let node = &nodes[node_index];
        // A canonical geometry reference samples one node's pose and uses its
        // draw's object slot. Keep that node at the head of its own batch.
        let private_node = (compute_nodes.contains(&node_index)
            || reference_nodes.contains(&node.node.name)).then_some(node_index);
        let group = if transparent_instancing || (!materials[draw.material].transparent) {
            let key = (
                (
                    draw.vertices.clone(),
                    draw.attributes.clone(),
                    draw.indices.clone(),
                    draw.vertex_offset,
                    draw.index_offset,
                    draw.count,
                    draw.material,
                    draw.primitive_start,
                ),
                (
                    node.dynamic,
                    private_node,
                    materials[draw.material].transparent,
                    // Sorted transparency remaps instances into any draw slot in the
                    // group. Every slot must bind the same exit geometry.
                    draw.exit_bvh.clone(),
                    draw.deform.as_ref().map(|deform| deform.job),
                    draw.displacement.as_ref().map(|_|(roots[draw.object as usize].time_offset.to_bits(), objects[draw.object as usize].metadata[2])),
                ),
            );
            *group_ids.entry(key).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            })
        } else {
            // Preserve transparent tie order and keep per-instance deform outputs private.
            groups.push(Vec::new());
            groups.len() - 1
        };
        groups[group].push(draw);
    }
    let old_objects = std::mem::take(objects);
    let old_roots = std::mem::take(roots);
    let mut draw_groups = Vec::new();
    let mut normal_rows = Vec::new();
    for group in groups {
        let first_draw = draws.len();
        let first_object = objects.len() as u32;
        let transparent = materials[group[0].material].transparent;
        let mut shared = group[0].clone();
        // Computed streams own object-private solver state. A draw cannot bind
        // one object's evaluated output across another object's instance slot.
        let private = transparent || shared.computed;
        // Preserve authored primitive/instance order even when two primitives
        // share geometry. This also preserves opaque depth ties.
        let mut instances: Vec<_> = group
            .iter()
            .flat_map(|draw| {
                draw.instances
                    .clone()
                    .enumerate()
                    .map(move |(i, object)| (draw.sort_order + i * draw.sort_stride, draw, object))
            })
            .collect();
        instances.sort_by_key(|&(order, _, _)| order);
        for (order, draw, original) in instances {
            let object = objects.len() as u32;
            if !carrier_rows.is_empty() { carrier_rows[original as usize] = object; }
            objects.push(old_objects[original as usize]);
            let root = &old_roots[original as usize];
            roots.push(root.clone());
            if materials[draw.material].program != 0
                && let Some(&material) = normal_materials.get(&draw.object)
            {
                normal_rows.push(crate::frame::AuthoredNormalRow {
                    row: object,
                    node: root.node,
                    material: std::sync::Arc::clone(material),
                });
            }
            if private {
                let mut instance = draw.clone();
                instance.object = object;
                instance.instances = object..object + 1;
                instance.sort_order = order;
                draws.push(instance);
            }
        }
        if !private {
            shared.object = first_object;
            shared.instances = first_object..objects.len() as u32;
            draws.push(shared);
        }
        let range = first_draw..draws.len();
        draw_groups.extend(std::iter::repeat_n(range.clone(), range.len()));
    }
    (draw_groups, normal_rows)
}

/// Immutable geometry buffers and sampled textures from one session generation.
#[derive(Clone, Default)]
pub(crate) struct StaticResources {
    blas: std::sync::Arc<crate::rt::StaticBlas>,
    views: std::sync::Arc<materials::ResidentViews>,
    device: Option<wgpu::Device>,
    buffers: std::sync::Arc<std::collections::HashMap<(blake3::Hash, u32), wgpu::Buffer>>,
}

impl StaticResources {
    pub(crate) fn upload_geometry_pages(
        &mut self,
        pages: import::GeometryPages,
        previous: Option<&Self>,
        device: &wgpu::Device,
        errors: &crate::gpu_memory::Errors,
        rays: bool,
        capacity: u64,
    ) -> Result<Vec<[wgpu::Buffer; 3]>> {
        let resident = previous.filter(|resources| resources.device.as_ref() == Some(device));
        // An empty slot owns one new allocation. Other streams with the same
        // key share that slot, including when the previous generation used a
        // different device. A fresh install keeps its existing unkeyed path.
        let mut reservations = std::collections::HashMap::new();
        let mut needed = 0u64;
        let page_keys: Vec<_> = pages.pages.iter().map(|page| {
            page.streams(rays).map(|(_, bytes, usage)| {
                let size = crate::gpu_memory::buffer_init_size(bytes.len()) as u64;
                if previous.is_none() {
                    needed += size;
                    return None;
                }
                let key = (blake3::hash(bytes), usage.bits());
                reservations.entry(key).or_insert_with(|| {
                    let buffer = resident.and_then(|resources| resources.buffers.get(&key)).cloned();
                    if buffer.is_none() {
                        needed += size;
                    }
                    buffer
                });
                Some(key)
            })
        }).collect();
        if needed != 0 {
            let resident_bytes = resident.map_or(0, |resources| {
                resources.buffers.values().map(wgpu::Buffer::size).sum()
            });
            let available = crate::residency::buffer_room(device, capacity.saturating_sub(resident_bytes), needed);
            ensure!(needed <= available, crate::gpu_memory::device_limit(
                "static geometry pages", format_args!("{needed} bytes"),
                format_args!("{available} bytes of device memory available"),
                "reduce mesh detail, the point count or rendered resolution"));
        }

        // New streams can fit in reserved blocks. Buffer initialization
        // attempts native allocation before reclaiming a cache on OOM.
        let mut uploaded = Vec::with_capacity(page_keys.len());
        for (page, keys) in pages.pages.into_iter().zip(page_keys) {
            let mut upload = |(label, bytes, usage), key: Option<(blake3::Hash, u32)>| {
                let slot = key.map(|key| reservations.get_mut(&key).unwrap());
                if let Some(Some(buffer)) = &slot {
                    return Ok::<_, anyhow::Error>(buffer.clone());
                }
                let buffer = init(device, label, bytes, usage);
                errors.check()?;
                if let Some(slot) = slot {
                    *slot = Some(buffer.clone());
                }
                Ok(buffer)
            };
            let [attributes, vertices, indices] = page.streams(rays);
            let [attribute_key, vertex_key, index_key] = keys;
            uploaded.push([
                upload(attributes, attribute_key)?,
                upload(vertices, vertex_key)?,
                upload(indices, index_key)?,
            ]);
        }
        if !reservations.is_empty() {
            self.device = Some(device.clone());
            self.buffers = std::sync::Arc::new(reservations.into_iter().map(|(key, buffer)| (key, buffer.unwrap())).collect());
        }
        Ok(uploaded)
    }
}

#[cfg(test)]
impl StaticResources {
    /// Measure GPU buffers retained by this generation without prolonging their lifetime.
    pub(crate) fn retained_buffer_bytes(&self) -> impl Fn() -> u64 + Send + Sync + use<> {
        let buffers = std::sync::Arc::downgrade(&self.buffers);
        move || buffers.upgrade().map_or(0, |map| map.values().map(wgpu::Buffer::size).sum())
    }
}

/// The rays whose blockers lamp-hit replay compares: the specular continuation
/// that replays (Surface's `forward_mask`) and the NEE shadow connection.
const REPLAY_VISIBILITY: u32 = crate::constants::RAY_SPECULAR | crate::constants::RAY_SHADOW;

/// The surface events a grouped connection may merge. Transmission is an
/// event only where some response transmits.
fn connection_events(transmits: bool) -> u32 {
    use crate::constants::{RAY_DIFFUSE, RAY_SPECULAR, RAY_TRANSMISSION};
    RAY_DIFFUSE | RAY_SPECULAR | if transmits {RAY_TRANSMISSION} else {0}
}

/// Two rays that one estimator stands in for find the same blockers in an
/// object only if the object is visible to all of them or to none. Ray types
/// outside `rays` never reach the comparison, so an object seen only by them
/// (an invisible ghost keeps its default transmission bit) leaves it on.
fn rays_agree(object_mask: u32, rays: u32) -> bool {
    let mask = object_mask & rays;
    mask == 0 || mask == rays
}

#[cfg(test)]
mod shared_visibility_tests {
    use super::*;
    use crate::constants::{RAY_CAMERA, RAY_DIFFUSE, RAY_SHADOW, RAY_SPECULAR, RAY_TRANSMISSION, RAY_VOLUME};

    #[test]
    fn objects_seen_only_by_other_rays_keep_shared_visibility() {
        // A node with every visible_* flag off but transmission: the default for
        // render-invariants' invisible ghost.
        let ghost = RAY_TRANSMISSION;
        assert!(rays_agree(ghost, REPLAY_VISIBILITY));
        assert!(rays_agree(ghost, connection_events(false)));
        // Once a response transmits, the ghost blocks transmission connections
        // that a grouped diffuse connection would not see.
        assert!(!rays_agree(ghost, connection_events(true)));
        let all = RAY_CAMERA | RAY_SHADOW | RAY_DIFFUSE | RAY_SPECULAR | RAY_TRANSMISSION | RAY_VOLUME;
        assert!(rays_agree(all, REPLAY_VISIBILITY) && rays_agree(all, connection_events(true)));
        // A shadow-only caster blocks NEE but not the replayed continuation.
        assert!(!rays_agree(RAY_SHADOW, REPLAY_VISIBILITY));
        assert!(!rays_agree(RAY_SPECULAR, REPLAY_VISIBILITY));
        assert!(!rays_agree(RAY_DIFFUSE, connection_events(false)));
    }
}

pub(crate) fn admit_material_table(limits: &wgpu::Limits, bytes: u64, hair: u64) -> Result<()> {
    crate::gpu_memory::storage_binding(limits,
        &format!("material table including {hair} bytes of hair exit geometry and {} other bytes", bytes - hair),
        bytes, "reduce material data or hair exit geometry, or use a GPU with a larger storage binding limit")
}

#[cfg(test)]
mod static_geometry_tests {
    use super::*;

    #[test]
    fn mixed_material_table_checks_total_binding_size() -> Result<()> {
        let limits = wgpu::Limits {max_storage_buffer_binding_size: 200, ..Default::default()};
        admit_material_table(&limits, 200, 100)?;
        let error = admit_material_table(&limits, 210, 100).unwrap_err().to_string();
        assert!(error.contains("100 bytes of hair exit geometry and 110 other bytes"), "{error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn point_sphere_key_is_independent_of_triangle_name_and_order() -> Result<()> {
        use serde_json::json;
        let r = crate::test_renderer()?;
        let mut value = json!({"version":2,"render":{"resolution":[8,8]},
            "buffers":{"p":{"type":"vec3","data":[[0,0,-2]]},"w":{"type":"f32","data":[0.2]},
                       "t":{"type":"vec3","data":[[-1,-1,-3],[1,-1,-3],[0,1,-3]]}},
            "geometry":{"dust":{"topology":"points","attributes":{"POSITION":"p"},"widths":"w"},
                        "dust:unit-sphere":{"attributes":{"POSITION":"t"}}},
            "materials":{"m":{"program":"std/openpbr"}},
            "nodes":[{"type":"mesh","geometry":"dust","materials":["m"]},
                     {"type":"mesh","geometry":"dust:unit-sphere","materials":["m"]},{"type":"camera"}]});
        for point in [0,1] {
            let installed = r.install(vork_scene::v2::from_test_value(value.clone())?, Path::new("."))?;
            assert!(installed.draws[point].count > 3);
            assert_eq!(installed.draws[1-point].count, 3);
            value["nodes"].as_array_mut().unwrap().swap(0,1);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn large_static_geometry_uses_bounded_upload_with_contiguous_offsets() -> Result<()> {
        let r = crate::test_renderer()?;
        // Force two full chunks and a short final chunk without a large GPU allocation.
        let data: Vec<u8> = (0..36).collect();
        let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC;
        let before = crate::command_finish::submission_count();
        let geometry = crate::gpu_memory::buffer_init_with(&r.device, "test static geometry", data.len(), usage, 16, |start, view| {
            crate::gpu_memory::copy_init_chunk(&data, start, view);
        });
        r.errors.check()?;
        assert!(crate::command_finish::submission_count() - before >= 3);

        let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("static geometry readback"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = r.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&geometry, 0, &readback, 0, readback.size());
        let submission = r.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        r.wait(Some(submission))?;
        receive.recv()??;
        {
            let contents = readback.get_mapped_range(..);
            assert_eq!(&*contents, &data);
        }
        readback.unmap();
        Ok(())
    }
}

#[cfg(test)]
#[path = "install_subsurface_tests.rs"]
mod subsurface_tests;

#[cfg(all(test, vork_private_tests))]
include!("install_material_binding_tests_private.rs");

fn primitive_id_row(ids: &[u32]) -> (u32, &[u32]) {
    let Some(base) = ids.first() else {
        return (PRIMITIVE_ID_LOCAL, &[]);
    };
    if ids.iter().enumerate().all(|(local, &id)| id.checked_sub(*base) == Some(local as u32)) {
        if *base == 0 {
            (PRIMITIVE_ID_LOCAL, &[])
        } else {
            (PRIMITIVE_ID_AFFINE, std::slice::from_ref(base))
        }
    } else {
        (PRIMITIVE_ID_EXPLICIT, ids)
    }
}

#[cfg(test)]
mod primitive_provenance_tests {
    use super::*;

    #[test]
    fn split_draws_reconstruct_authored_rows() {
        let source = [0, 1, 2, 3, 4, 5, 4, 3, 3];
        assert_eq!(primitive_id_row(&source[..3]), (PRIMITIVE_ID_LOCAL, &[][..]));
        assert_eq!(primitive_id_row(&source[3..6]), (PRIMITIVE_ID_AFFINE, &[3][..]));
        assert_eq!(primitive_id_row(&source[6..]), (PRIMITIVE_ID_EXPLICIT, &[4, 3, 3][..]));
        assert_eq!(primitive_id_row(&[u32::MAX, 0]), (PRIMITIVE_ID_EXPLICIT, &[u32::MAX, 0][..]));
    }
}

#[cfg(test)]
mod simulation_outputs_tests {
    use super::*;
    use serde_json::json;

    /// A counter simulation beside a drawn box, a frame program reading the
    /// state, and a view selecting the box.
    fn scene() -> serde_json::Value {
        json!({"version": 2, "render": {"camera": "eye", "root": "box"},
            "nodes": [{"type": "camera", "name": "eye"}, {"type": "mesh", "name": "box", "geometry": "tri", "materials": ["look"]}],
            "geometry": {"tri": {"attributes": {"POSITION": "tri_p", "NORMAL": "tri_n"}}},
            "buffers": {"count": {"type": "u32", "dims": [1, 1, 1]}, "painted": {"type": "u32", "dims": [1, 1, 1]},
                "tri_p": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]},
                "tri_n": {"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1]]}},
            "materials": {"look": {"inputs": {"base_color": [1, 0, 0]}},
                "bump": {"program": "bump", "inputs": {"count": {"buffer": "count"}}},
                "paint": {"program": "paint", "inputs": {"count": {"buffer": "count"}, "painted": {"buffer": "painted"}}}},
            "simulation": {"t0": 0, "dt": 0.125, "seed": 1, "state": ["count"], "init": ["bump"], "steps": ["bump"]},
            "programs": {
                "bump": {"dispatch": 1, "schedule": "simulation", "source":
                    "struct Inputs {}; void compute(ComputeContext c, Inputs i) { count_store(0, count_load(0) + 1); }"},
                "paint": {"dispatch": 1, "schedule": "frame", "source":
                    "struct Inputs {}; void compute(ComputeContext c, Inputs i) { painted_store(0, count_load(0)); }"}}})
    }
    fn reduced(value: serde_json::Value) -> Result<bool> {
        let scene: Scene = vork_scene::v2::from_test_value(value)?;
        let kept = simulation_outputs(scene, Path::new("."), Some(&Default::default()))?;
        kept.validate()?;
        Ok(kept.nodes.len() == 1 && !kept.programs.contains_key("paint") && kept.materials.contains_key("bump"))
    }

    #[test]
    fn simulation_outputs_drop_what_the_simulation_cannot_read() -> Result<()> {
        assert!(reduced(scene())?, "drawn nodes, their materials, the view and frame programs go");
        // A program that may trace keeps its ray targets.
        let mut traced = scene();
        traced["programs"]["bump"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i) { \
            count_store(0, trace(float3(0.), float3(0., -1., 0.), 0., 1.).hit ? 1u : 0u); }");
        assert!(!reduced(traced)?);
        // So does a program reaching code this rule does not read.
        let mut included = scene();
        included["programs"]["bump"]["source"] = json!("#include \"step.slang\"\nstruct Inputs {}; void compute(ComputeContext c, Inputs i) { step(c); }");
        let scene_value: Scene = vork_scene::v2::from_test_value(included)?;
        assert_eq!(simulation_outputs(scene_value, Path::new("."), Some(&Default::default()))?.nodes.len(), 2);
        // A program file is judged by its text: this one cannot trace.
        let directory = tempfile::tempdir()?;
        std::fs::write(directory.path().join("bump.slang"),
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) { count_store(0, count_load(0) + 1); }")?;
        let mut filed = scene();
        filed["programs"]["bump"] = json!({"dispatch": 1, "schedule": "simulation", "file": "bump.slang"});
        let scene_value: Scene = vork_scene::v2::from_test_value(filed)?;
        assert_eq!(simulation_outputs(scene_value, directory.path(), Some(&Default::default()))?.nodes.len(), 1);
        // A named collider is read through the drawn scene.
        let mut collider = scene();
        collider["materials"]["bump"]["inputs"]["wall"] = json!({"geometry": "box"});
        let scene_value: Scene = vork_scene::v2::from_test_value(collider)?;
        assert_eq!(simulation_outputs(scene_value, Path::new("."), Some(&Default::default()))?.nodes.len(), 2);
        // A frame program publishing drawn geometry is what take publication records.
        let mut published = scene();
        published["buffers"]["p"] = json!({"type": "vec3", "data": [[0, 0, 0], [0, 0, 0], [0, 0, 0]]});
        published["geometry"]["dots"] = json!({"attributes": {"POSITION": "p", "NORMAL": "tri_n"}});
        published["nodes"].as_array_mut().unwrap().push(json!({"type": "mesh", "name": "dots", "geometry": "dots", "materials": ["look"]}));
        published["materials"]["paint"]["inputs"]["p"] = json!({"buffer": "p"});
        published["programs"]["paint"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i) { p_store(c.id.x, float3(count_load(0))); }");
        assert!(reduced(published.clone())?);
        let scene_value: Scene = vork_scene::v2::from_test_value(published)?;
        assert_eq!(simulation_outputs(scene_value, Path::new("."), None)?.nodes.len(), 3);
        // Instance placement the simulation writes is a drawn output only take
        // publication reads; a state read drops it.
        let mut placed = scene();
        placed["buffers"]["at"] = json!({"type": "vec3", "data": [[0, 0, 0]]});
        placed["simulation"]["state"] = json!(["count", "at"]);
        placed["materials"]["bump"]["inputs"]["at"] = json!({"buffer": "at"});
        placed["nodes"][1]["instances"] = json!({"attributes": {"TRANSLATION": "at"}});
        assert!(reduced(placed.clone())?);
        let scene_value: Scene = vork_scene::v2::from_test_value(placed)?;
        assert_eq!(simulation_outputs(scene_value, Path::new("."), None)?.nodes.len(), 2, "take publication records the placement");
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn single_frame_install_skips_background_path_calls() {
    let options = InstallOptions::single_frame_for_test();
    assert!(!options.variants.specialize_path_calls(false));
    assert!(matches!(options.variants, pipelines::VariantCompile::Fallback));
}
