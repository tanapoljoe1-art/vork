//! Read-only geometry handles. Connectivity and row identities are immutable;
//! the compute cursor refreshes poses at each canonical input sample.
use crate::*;
use std::collections::{BTreeMap, BTreeSet};

/// Words per geometry reference header row in `vork_reference_words`.
pub(crate) const HEADER_WORDS: usize = 28;

/// Dynamic portion of a reference row, following its four geometry words.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ColliderFrame {
    pub columns: [[f32; 3]; 4],
    pub translation_residual: [f32; 3],
    pub padding: u32,
}
const _: () = assert!(size_of::<ColliderFrame>() == 64);

pub(crate) fn names(scene: &vork_scene::v2::Scene) -> BTreeSet<String> {
    scene.compute_materials()
        .flat_map(|(_, material, _)| targets(material))
        .cloned()
        .collect()
}

pub(crate) fn targets(material: &vork_scene::v2::Material) -> impl Iterator<Item = &String> {
    material.inputs.values().flat_map(|input| match input {
        vork_scene::v2::Input::Geometry(binding) => std::slice::from_ref(&binding.geometry),
        vork_scene::v2::Input::Geometries(binding) => binding.geometries.as_slice(),
        _ => &[],
    })
}
pub(crate) fn handle(scene: &vork_scene::v2::Scene, name: &str) -> Result<u32> {
    names(scene)
        .iter()
        .position(|candidate| candidate == name)
        .map(|i| i as u32)
        .with_context(|| format!("geometry input {name:?}: bind a named mesh object"))
}
/// The scene facts a named collider's sampled pose and rows follow over time:
/// the referenced nodes, every node that places, aims or skins them, the
/// tracks that move those nodes, and their geometry records. Disk checkpoints
/// of a simulation that samples colliders carry this lineage (and the decoded
/// rows, through the initial identities), so an edit elsewhere (a camera,
/// a light, a render material) keeps them. None when the closure cannot be
/// named from the scene alone: imported or rigged nodes, a clip moving one
/// of them, a take-played or placed collider, or a node in the closure whose
/// name does not identify it (unnamed or repeated). Those keep GPU-only
/// checkpoints. The installed table (object numbers the solver sees through
/// `geometry_object_id`, decoded rows) and each collider's decoded placement
/// join the identity at install (`Table::identity`).
pub(crate) fn lineage(scene: &vork_scene::v2::Scene) -> Option<blake3::Hash> {
    let mut hash = blake3::Hasher::new();
    checkpoint_inputs(scene, Some(&mut hash))?;
    Some(hash.finalize())
}

fn checkpoint_inputs(
    scene: &vork_scene::v2::Scene,
    mut hash: Option<&mut blake3::Hasher>,
) -> Option<BTreeSet<String>> {
    use vork_scene::v2::{AimTarget, Keys, Layer, Node, NodeKind, Track};

    fn track_inputs<'a>(
        hash: Option<&mut blake3::Hasher>,
        buffers: &mut BTreeSet<String>,
        layer: &Layer,
        source_tracks: &[Track],
        sampled_tracks: impl IntoIterator<Item = &'a Track>,
    ) -> Option<()> {
        // The whole layer supplies the clock, including tracks on other nodes.
        let span = layer.track_partition_span(source_tracks).ok()?;
        if let Some(hash) = hash {
            serde_json::to_writer(hash, &(
                layer.source_span, &layer.source_clock_span, &span.endpoints, &span.buffers,
            )).ok()?;
        }
        buffers.extend(span.buffers);
        for track in sampled_tracks {
            if let Keys::Buffers { times, values } = &track.keys {
                buffers.insert(times.clone());
                buffers.insert(values.clone());
            }
        }
        Some(())
    }
    type Index<'a> = BTreeMap<&'a str, Option<(&'a Node, Option<&'a str>)>>;
    // A repeated name maps to None: the closure cannot say which node it means.
    fn index<'a>(nodes: &'a [Node], parent: Option<&'a str>, out: &mut Index<'a>) {
        for node in nodes {
            out.entry(&node.name).and_modify(|seen| *seen = None).or_insert(Some((node, parent)));
            index(&node.children, Some(&node.name), out);
        }
    }
    let mut nodes = Index::new();
    index(&scene.nodes, None, &mut nodes);
    let references = names(scene);
    let mut closure = BTreeSet::new();
    let mut pending: Vec<String> = references.iter().cloned().collect();
    while let Some(name) = pending.pop() {
        if !closure.insert(name.clone()) { continue; }
        if name.is_empty() { return None; }
        let (node, parent) = (*nodes.get(name.as_str())?)?;
        if !node.rig.is_empty() || matches!(node.kind, NodeKind::Asset { .. }) || compute::places_instances(scene, node) {
            return None;
        }
        pending.extend(parent.map(str::to_owned));
        if let Some(AimTarget::Node(target)) = &node.target { pending.push(target.clone()); }
        if let NodeKind::Mesh { skin: Some(skin), .. } = &node.kind { pending.extend(skin.joints.iter().cloned()); }
    }
    let mut animation_buffers = BTreeSet::new();
    for name in &closure {
        let (node, parent) = nodes[name.as_str()]?;
        for layer in &node.animation {
            let tracks = layer.tracks.as_deref().unwrap_or_default();
            track_inputs(hash.as_deref_mut(), &mut animation_buffers, &Layer::from_node(layer), tracks, tracks)?;
        }
        if let Some(hash) = hash.as_deref_mut() {
            let mut node = serde_json::to_value(node).ok()?;
            node.as_object_mut()?.remove("children");
            serde_json::to_writer(&mut *hash, &node).ok()?;
            hash.update(&parent.map_or(0, |_| 1u8).to_le_bytes());
            hash.update(parent.unwrap_or("").as_bytes());
        }
    }
    for name in &references {
        let NodeKind::Mesh { geometry, .. } = &nodes[name.as_str()]?.0.kind else { return None };
        let shape = scene.geometry.get(geometry)?;
        if shape.take.is_some() { return None; }
        if let Some(hash) = hash.as_deref_mut() {
            hash.update(geometry.as_bytes());
            serde_json::to_writer(hash, shape).ok()?;
        }
    }
    // Tracks on nodes outside the closure cannot move a collider; any other
    // track path is kept, whatever it names.
    let moves = |track: &vork_scene::v2::Track| track.path.first().map(String::as_str) != Some("nodes")
        || track.path.get(1).is_some_and(|node| closure.contains(node));
    for layer in &scene.animation {
        if layer.clip.as_ref().is_some_and(|clip| closure.contains(&clip.target)) { return None; }
        let source_tracks = layer.tracks.as_deref().unwrap_or_default();
        let tracks: Vec<_> = source_tracks.iter().filter(|track| moves(track)).collect();
        if tracks.is_empty() { continue; }
        track_inputs(hash.as_deref_mut(), &mut animation_buffers, layer, source_tracks, tracks.iter().copied())?;
        if let Some(hash) = hash.as_deref_mut() {
            let mut layer = serde_json::to_value(layer).ok()?;
            let layer = layer.as_object_mut()?;
            layer.remove("tracks");
            layer.remove("clip");
            serde_json::to_writer(&mut *hash, &layer).ok()?;
            serde_json::to_writer(hash, &tracks).ok()?;
        }
    }
    Some(animation_buffers)
}

/// Scene buffers whose decoded rows or keyframes a named collider samples.
pub(crate) fn rows(scene: &vork_scene::v2::Scene) -> BTreeSet<String> {
    fn visit(nodes: &[vork_scene::v2::Node], references: &BTreeSet<String>, scene: &vork_scene::v2::Scene, out: &mut BTreeSet<String>) {
        for node in nodes {
            if let vork_scene::v2::NodeKind::Mesh { geometry, skin, .. } = &node.kind {
                if references.contains(&node.name) {
                    if let Some(shape) = scene.geometry.get(geometry) {
                        out.extend(shape.attributes.values().cloned());
                        out.extend(shape.indices.iter().cloned());
                        out.extend(shape.morphs.values().flat_map(|morph| std::iter::once(morph.POSITION.clone()).chain(morph.NORMAL.clone())));
                    }
                    out.extend(skin.as_ref().map(|skin| skin.inverse_bind_matrices.clone()));
                }
            }
            visit(&node.children, references, scene, out);
        }
    }
    let mut out = BTreeSet::new();
    let references = names(scene);
    if !references.is_empty() {
        visit(&scene.nodes, &references, scene, &mut out);
        if let Some(animation_buffers) = checkpoint_inputs(scene, None) {
            out.extend(animation_buffers);
        }
    }
    out
}
pub(crate) fn validate_dependencies(
    scene: &vork_scene::v2::Scene,
    nodes: &[EvalNode],
) -> Result<()> {
    let mut graph = BTreeMap::<String, BTreeSet<String>>::new();
    for node in nodes {
        let vork_scene::v2::NodeKind::Mesh { geometry, .. } = &node.node.kind else {
            continue;
        };
        let shape = &scene.geometry[geometry];
        let (programs, _) = compute::geometry_solver_dependencies(
            scene,
            shape.attributes.values().cloned().collect(),
        );
        let targets = programs.iter().map(|name| &scene.materials[name])
            .flat_map(|material| material.inputs.values())
            .flat_map(|input| match input {
                vork_scene::v2::Input::Geometry(binding) => std::slice::from_ref(&binding.geometry),
                vork_scene::v2::Input::Geometries(binding) => binding.geometries.as_slice(),
                _ => &[],
            })
            .cloned()
            .collect();
        graph.insert(node.node.name.clone(), targets);
    }
    fn visit(
        name: &str,
        graph: &BTreeMap<String, BTreeSet<String>>,
        stack: &mut Vec<String>,
        done: &mut BTreeSet<String>,
    ) -> Result<()> {
        if let Some(at) = stack.iter().position(|item| item == name) {
            let mut cycle = stack[at..].to_vec();
            cycle.push(name.into());
            bail!(
                "geometry dependency cycle: {}; remove a geometry reference from this cycle or use an independent collider",
                cycle.join(" -> ")
            );
        }
        if done.contains(name) {
            return Ok(());
        }
        stack.push(name.into());
        for target in graph.get(name).into_iter().flatten() {
            visit(target, graph, stack, done)?;
        }
        stack.pop();
        done.insert(name.into());
        Ok(())
    }
    let mut done = BTreeSet::new();
    for name in graph.keys() {
        visit(name, &graph, &mut Vec::new(), &mut done)?;
    }
    Ok(())
}
/// Only referenced programs acquire a table declaration or storage binding.
pub(crate) fn header(binding: u32, count_record: usize, endpoint: Option<u32>) -> String {
    let stride = DeformedVertex::WORDS;
    let normal = DeformedVertex::NORMAL_WORD;
    let residual_word = 4 + std::mem::offset_of!(ColliderFrame, translation_residual) / 4;
    let header_words = HEADER_WORDS;
    let mut header = format!(
        r#"
[[vk::binding({binding},0)]] StructuredBuffer<uint> vork_reference_words;
uint _vork_geometry_word(Geometry g,uint offset) {{if(vork_slot(g)>=vork_binding_record({count_record}u).x) return 0u; return vork_reference_words[vork_slot(g)*{header_words}u+offset];}}
uint geometry_vertex_count(Geometry g) {{return _vork_geometry_word(g,0u);}}
uint geometry_object_id(Geometry g) {{return _vork_geometry_word(g,20u);}}
uint geometry_source_vertex_load(Geometry g,uint i) {{return i<geometry_vertex_count(g) ? i : 0xffffffffu;}}
uint geometry_triangle_count(Geometry g) {{return _vork_geometry_word(g,1u);}}
float3 _vork_geometry_position(StructuredBuffer<uint> words,Geometry g,uint i) {{
    if(vork_slot(g)>=vork_binding_record({count_record}u).x) return float3(0.);
    let row=vork_slot(g)*{header_words}u;
    if(i>=words[row]) return float3(0.);
    let at=words[row+2u]+i*{stride}u;
    return asfloat(uint3(words[at],words[at+1u],words[at+2u]));
}}
float3 geometry_POSITION_load(Geometry g,uint i) {{return _vork_geometry_position(vork_reference_words,g,i);}}
// Keep this accessor visible to portable compute capability reflection, including through helpers.
float3 _vork_decode_rest_position(uint3 words) {{
    __target_switch {{
        case wgsl: __intrinsic_asm "vork_decode_rest_position($0)";
        default: return asfloat(words);
    }}
}}
float _vork_decode_surface_area(uint word) {{
    __target_switch {{
        case wgsl: __intrinsic_asm "vork_decode_surface_area($0)";
        default: return asfloat(word);
    }}
}}
uint _vork_geometry_cdf_pick(uint base,uint count,float total,float u) {{
    float target=u*total;
    bool strict=target<total;
    uint lo=0u;
    uint hi=count-1u;
    while(lo<hi) {{
        uint mid=lo+((hi-lo)>>1u);
        float v=_vork_decode_surface_area(vork_reference_words[base+mid]);
        if(strict ? (v<=target) : (v<total)) lo=mid+1u;
        else hi=mid;
    }}
    return lo;
}}
bool _vork_geometry_sample_area_face(Geometry g,float3 u,out uint face) {{
    uint faces=geometry_triangle_count(g);
    uint face_base=_vork_geometry_word(g,24u);
    uint block_base=_vork_geometry_word(g,25u);
    uint super_base=_vork_geometry_word(g,26u);
    if(faces==0u || face_base==0u || block_base==0u || super_base==0u) {{face=0u; return false;}}
    uint blocks=((faces-1u)>>8u)+1u;
    uint supers=((blocks-1u)>>8u)+1u;
    float total=_vork_decode_surface_area(vork_reference_words[super_base+supers-1u]);
    if(!(total>0.) || !isfinite(total)) {{face=0u; return false;}}
    uint s=_vork_geometry_cdf_pick(super_base,supers,total,u.x);
    uint block_start=s<<8u;
    uint block_count=min(256u,blocks-block_start);
    float block_total=_vork_decode_surface_area(vork_reference_words[block_base+block_start+block_count-1u]);
    if(!(block_total>0.) || !isfinite(block_total)) {{face=0u; return false;}}
    uint b=block_start+_vork_geometry_cdf_pick(block_base+block_start,block_count,block_total,u.y);
    uint face_start=b<<8u;
    uint face_count=min(256u,faces-face_start);
    float face_total=_vork_decode_surface_area(vork_reference_words[face_base+face_start+face_count-1u]);
    if(!(face_total>0.) || !isfinite(face_total)) {{face=0u; return false;}}
    face=face_start+_vork_geometry_cdf_pick(face_base+face_start,face_count,face_total,u.z);
    return true;
}}
float3 geometry_rest_position(Geometry g,uint i) {{
    if(i>=geometry_vertex_count(g) || _vork_geometry_word(g,23u)==0u) return float3(0.);
    let at=_vork_geometry_word(g,23u)+i*3u;
    return _vork_decode_rest_position(uint3(vork_reference_words[at],vork_reference_words[at+1u],vork_reference_words[at+2u]));
}}
float3 geometry_NORMAL_load(Geometry g,uint i) {{
    if(i>=geometry_vertex_count(g)) return float3(0.);
    let at=_vork_geometry_word(g,2u)+i*{stride}u+{normal}u;
    return asfloat(uint3(vork_reference_words[at],vork_reference_words[at+1u],vork_reference_words[at+2u]));
}}
uint3 geometry_triangle_load(Geometry g,uint i) {{
    if(i>=geometry_triangle_count(g)) return uint3(0u);
    let at=_vork_geometry_word(g,3u)+i*3u;
    return uint3(vork_reference_words[at],vork_reference_words[at+1u],vork_reference_words[at+2u]);
}}
float3 geometry_skin_point(Geometry g,uint joint,float3 p) {{
    if(joint>=_vork_geometry_word(g,21u)) return p;
    uint at=_vork_geometry_word(g,22u)+joint*16u;
    float3 result=float3(0.);
    float4 v=float4(p,1.);
    for(uint c=0;c<4u;c++,at+=4u)
        result+=v[c]*asfloat(uint3(vork_reference_words[at],vork_reference_words[at+1u],vork_reference_words[at+2u]));
    return result;
}}
float3 _vork_geometry_matrix_column(StructuredBuffer<uint> words,Geometry g,uint column) {{
    if(vork_slot(g)>=vork_binding_record({count_record}u).x) return float3(0.);
    let at=vork_slot(g)*{header_words}u+4u+column*3u;
    return asfloat(uint3(words[at],words[at+1u],words[at+2u]));
}}
float3 _vork_geometry_direction_to_world(StructuredBuffer<uint> words,Geometry g,float3 direction) {{
    return direction.x*_vork_geometry_matrix_column(words,g,0u)
        +direction.y*_vork_geometry_matrix_column(words,g,1u)
        +direction.z*_vork_geometry_matrix_column(words,g,2u);
}}
float3 geometry_direction_to_world(Geometry g,float3 direction) {{
    return _vork_geometry_direction_to_world(vork_reference_words,g,direction);
}}
float3 _vork_geometry_translation_residual(Geometry g) {{
    let at={residual_word}u;
    return asfloat(uint3(_vork_geometry_word(g,at),_vork_geometry_word(g,at+1u),_vork_geometry_word(g,at+2u)));
}}
float3 geometry_relative_translation(Geometry g,float3 origin,float3 residual) {{
    float3 low=_vork_geometry_translation_residual(g);
    return (_vork_geometry_matrix_column(vork_reference_words,g,3u)-origin)+(low-residual);
}}
float3 geometry_to_world(Geometry g,float3 p) {{
    return geometry_direction_to_world(g,p)+_vork_geometry_matrix_column(vork_reference_words,g,3u);
}}
"#
    );
    if let Some(binding) = endpoint {
        header.push_str(&format!(r#"
[[vk::binding({binding},0)]] StructuredBuffer<uint> vork_endpoint_reference_words;
float3 _vork_geometry_tick_end_position(Geometry g,uint i) {{
    let p=_vork_geometry_position(vork_endpoint_reference_words,g,i);
    return _vork_geometry_direction_to_world(vork_endpoint_reference_words,g,p)
        +_vork_geometry_matrix_column(vork_endpoint_reference_words,g,3u);
}}
float3 _vork_geometry_tick_end_direction(Geometry g,float3 direction) {{
    return _vork_geometry_direction_to_world(vork_endpoint_reference_words,g,direction);
}}
"#));
    }
    header
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AreaTable {
    pub faces: u32,
    pub blocks: u32,
    pub supers: u32,
    pub face_word: u32,
    pub block_word: u32,
    pub super_word: u32,
}

pub(crate) struct Reference {
    pub object: u32,
    pub root: install::MeshRoot,
    pub slot: usize,
    pub vertex_word: u32,
    pub palette_word: u32,
    pub count: u32,
    pub area: Option<AreaTable>,
}
pub(crate) struct Table {
    pub buffer: wgpu::Buffer,
    pub references: Vec<Reference>,
    pub headers: Vec<u32>,
    /// Digest of the installed words: decoded rows, counts and object numbers.
    pub content: blake3::Hash,
}
/// The builder has strand weights but only a symbolic mesh name. At install
/// the target palette and the decoded rows (including file buffers) coexist.
fn validate_skin_curve_bindings(
    scene: &vork_scene::v2::Scene,
    buffers: &buffers::SceneBuffers,
    target: &str,
    palette_size: usize,
) -> Result<()> {
    for (name, material) in &scene.materials {
        let Some(vork_scene::v2::Input::Geometry(body)) = material.inputs.get("body") else { continue };
        if body.geometry != target { continue; }
        let Some(program) = scene.programs.get(&material.program) else { continue };
        if program.source.as_deref() != Some(vork_std::SKIN_CURVES_PROGRAM) { continue; }
        let column = |field| material.buffer_inputs().find_map(|(alias, buffer)| (alias == field).then_some(buffer)).and_then(|buffer| buffers.data.get(buffer))
            .with_context(|| format!("skin-curves {name:?} requires a {field} buffer"));
        let joints = column("joints")?;
        let weights = column("weights")?;
        ensure!(joints.width == 4 && weights.width == 4 && joints.count() == weights.count(),
            "skin-curves {name:?} needs one joint and weight vector per strand");
        validate_strand_joints(name, target, palette_size, &joints.words, &weights.words)?;
    }
    Ok(())
}

fn validate_strand_joints(name: &str, target: &str, palette_size: usize, joints: &[u32], weights: &[u32]) -> Result<()> {
    for (lane, (&joint, &weight)) in joints.iter().zip(weights).enumerate() {
        ensure!(f32::from_bits(weight) <= 0. || (joint as usize) < palette_size,
            "skin-curves {name:?} strand {} references joint {joint} of {target:?} (palette size {palette_size}); bind each positive weight to a joint in the target skin",
            lane / 4);
    }
    Ok(())
}

impl Table {
    /// Everything the table gives a solver besides the node poses the scene
    /// lineage covers: the installed words (decoded rows, counts and the object
    /// numbers solvers read through `geometry_object_id`, which move when an
    /// unrelated mesh is drawn first) and each reference's decoded placement.
    /// The sampled frame composes the node's world with the root's local
    /// transform and samples it at the root's time offset, so an instance
    /// column that only places the collider keys the checkpoint by its values,
    /// not by the buffer names the lineage sees. The object number is a table
    /// word, so the digest carries it; the slot ties a placement to its row.
    pub(crate) fn identity(&self, hash: &mut blake3::Hasher) {
        hash.update(self.content.as_bytes());
        for reference in &self.references {
            hash.update(&(reference.slot as u64).to_le_bytes());
            hash.update(bytemuck::cast_slice(&reference.root.local.to_cols_array()));
            hash.update(&reference.root.time_offset.to_le_bytes());
            hash.update(&reference.root.instance_index.map_or(u64::MAX, u64::from).to_le_bytes());
        }
    }
    pub(crate) fn new(
        r: &Renderer,
        scene: &vork_scene::v2::Scene,
        decoded: &buffers::SceneBuffers,
        nodes: &[EvalNode],
        roots: &[install::MeshRoot],
        draws: &[install::Draw],
        active: &BTreeSet<String>,
        rest_targets: &BTreeSet<String>,
        area_targets: &BTreeSet<String>,
    ) -> Result<Option<Self>> {
        validate_dependencies(scene, nodes)?;
        let names = names(scene);
        if active.is_empty() {
            return Ok(None);
        }
        let mut words = vec![0; names.len() * HEADER_WORDS];
        let mut references = Vec::new();
        let mut static_vertices = BTreeMap::new();
        let mut topology = BTreeMap::new();
        let mut rest_positions = BTreeMap::new();
        for (index, name) in names.iter().enumerate().filter(|(_, name)| active.contains(*name)) {
            let node = nodes
                .iter()
                .position(|node| node.node.name == *name)
                .with_context(|| {
                    format!("geometry reference {name:?}: object does not exist; name a mesh node")
                })?;
            let object = draws
                .iter()
                .find(|draw| roots[draw.object as usize].node == node)
                .map(|draw| draw.object)
                .with_context(|| format!(
                    "geometry reference {name:?}: requires one mesh object; put each collider instance on its own named node"
                ))?;
            let root = &roots[object as usize];
            // Material ranges have separate render object slots, but reference
            // the same complete source mesh. Distinguish actual instances even
            // when their placements happen to be identical.
            ensure!(
                draws.iter()
                    .filter(|draw| roots[draw.object as usize].node == node)
                    .flat_map(|draw| draw.instances.clone())
                    .map(|object| &roots[object as usize])
                    .filter(|other| other.node == node)
                    .all(|other| root.same_placement(other)
                        && root.instance_index == other.instance_index),
                "geometry reference {name:?}: requires one mesh object; put each collider instance on its own named node"
            );
            scene.admit_geometry_reference(&nodes[node].node)?;
            let vork_scene::v2::NodeKind::Mesh { geometry, skin, .. } = &nodes[node].node.kind else {
                unreachable!("admitted geometry references are meshes");
            };
            let node_draws: Vec<_> = draws.iter()
                .filter(|draw| roots[draw.object as usize].node == node).collect();
            ensure!(
                node_draws.iter().all(|draw| draw.displacement.is_none())
                    || node_draws.iter().map(|draw| draw.material).collect::<BTreeSet<_>>().len() == 1,
                "canonical displacement on node {name:?} requires one material; split the node into separately named geometry objects"
            );
            let shape = &scene.geometry[geometry];
            let positions = &decoded.data[&shape.attributes["POSITION"]];
            let count = u32::try_from(positions.count())?;
            // Canonical sampling overwrites evaluated vertex rows per object.
            // Topology and rest positions always stay in the authored row domain.
            let immutable = node_draws.iter().all(|draw| !draw.evaluated());
            let vertex_word = if let (true, Some(&offset)) = (immutable, static_vertices.get(geometry)) {
                offset
            } else {
                let offset = u32::try_from(words.len())?;
                let normals = decoded.data[&shape.attributes["NORMAL"]].floats::<3>()?;
                for (position, normal) in positions.floats::<3>()?.into_iter().zip(normals) {
                    let vertex = DeformedVertex { POSITION: position, NORMAL: normal, TANGENT: [1., 0., 0., 1.] };
                    words.extend_from_slice(bytemuck::cast_slice(std::slice::from_ref(&vertex)));
                }
                if immutable {
                    static_vertices.insert(geometry, offset);
                }
                offset
            };
            let (triangle_word, triangle_count) = if let Some(&range) = topology.get(geometry) {
                range
            } else {
                let offset = u32::try_from(words.len())?;
                let index_count = if let Some(name) = &shape.indices {
                    let indices = &decoded.data[name].words;
                    words.extend_from_slice(indices);
                    u32::try_from(indices.len())?
                } else {
                    words.extend(0..count);
                    count
                };
                let range = (offset, index_count / 3);
                topology.insert(geometry, range);
                range
            };
            words[index * HEADER_WORDS..index * HEADER_WORDS + 4].copy_from_slice(&[
                count,
                triangle_count,
                vertex_word,
                triangle_word,
            ]);
            words[index * HEADER_WORDS + 20] = object;
            for material in scene.materials.values().filter(|m| matches!(m.inputs.get("body"), Some(vork_scene::v2::Input::Geometry(g)) if g.geometry == *name)) {
                let Some(program) = scene.programs.get(&material.program) else { continue };
                if program.source.as_deref() == Some(vork_std::SURFACE_CURVES_PROGRAM) {
                    let triangles = material.buffer_inputs().find(|(alias, _)| *alias == "triangle").and_then(|(_, k)| decoded.data.get(k))
                        .context("skin-curves attachment needs a triangle buffer")?;
                    for (strand, &t) in triangles.words.iter().enumerate() {
                        ensure!(t < triangle_count, "skin-curves strand {strand} references missing triangle {t} on {name:?}");
                    }
                }
            }
            if rest_targets.contains(name) {
                let offset = match rest_positions.entry(geometry) {
                    std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let offset = u32::try_from(words.len())?;
                        words.extend_from_slice(&positions.words);
                        *entry.insert(offset)
                    }
                };
                words[index * HEADER_WORDS + 23] = offset;
            }
            let area = if area_targets.contains(name) && triangle_count > 0 {
                let blocks = triangle_count.div_ceil(256);
                let supers = blocks.div_ceil(256);
                let face_word = u32::try_from(words.len())?;
                words.resize(words.len().checked_add(triangle_count as usize).context("surface area CDF exceeds addressable words")?, 0);
                let block_word = u32::try_from(words.len())?;
                words.resize(words.len().checked_add(blocks as usize).context("surface area block CDF exceeds addressable words")?, 0);
                let super_word = u32::try_from(words.len())?;
                words.resize(words.len().checked_add(supers as usize).context("surface area superblock CDF exceeds addressable words")?, 0);
                words[index * HEADER_WORDS + 24] = face_word;
                words[index * HEADER_WORDS + 25] = block_word;
                words[index * HEADER_WORDS + 26] = super_word;
                Some(AreaTable { faces: triangle_count, blocks, supers, face_word, block_word, super_word })
            } else {
                None
            };
            let palette_word = u32::try_from(words.len())?;
            let joints = skin.as_ref().map_or(0, |s| s.joints.len());
            validate_skin_curve_bindings(scene, decoded, name, joints)?;
            words[index * HEADER_WORDS + 21] = u32::try_from(joints)?;
            words[index * HEADER_WORDS + 22] = palette_word;
            for _ in 0..joints {
                words.extend(Mat4::IDENTITY.to_cols_array().map(f32::to_bits));
            }
            references.push(Reference {
                palette_word,
                object,
                root: root.clone(),
                slot: index,
                vertex_word,
                count,
                area,
            });
        }
        let bytes = words.len() as u64 * 4;
        let limit = u64::from(r.device.limits().max_storage_buffer_binding_size)
            .min(r.device.limits().max_buffer_size);
        ensure!(
            bytes <= limit,
            crate::gpu_memory::device_limit("geometry reference table", format_args!("{bytes} bytes"), format_args!("{limit} bytes"), "use smaller collision proxies")
        );
        let content = blake3::hash(bytemuck::cast_slice(&words));
        let buffer = init(
            &r.device,
            "canonical geometry references",
            bytemuck::cast_slice(&words),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        references.sort_by(|a, b| a.root.time_offset.total_cmp(&b.root.time_offset));
        let headers = words[..names.len() * HEADER_WORDS].to_vec();
        Ok(Some(Self { buffer, references, headers, content }))
    }
}

#[cfg(test)]
include!("../geometry_reference_unit_tests.rs");
