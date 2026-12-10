//! Install inline geometry and retain contiguous instance records.
use super::*;
use crate::install::{Draw, EvalNode, MeshRoot};
use serde_json::json;
use vork_limits::{MAX_INSTALL_POINT_TRIANGLE_INSTANCES, MAX_OBJECT_ID, MIN_OBJECT_ID};

/// Maximum radial sides for a raster point sphere/disc so tessellation stays
/// smooth without growing unboundedly with render resolution or near-plane sweeps.
const MAX_RASTER_POINT_SIDES: usize = 64;
/// Per-geometry triangle budget for raster point clouds (e.g. 60k points at
/// 8 sides = 2.88M triangles, well under u32 index/instance limits).
const RASTER_POINT_TRIANGLE_BUDGET: u64 = 4_000_000;
/// Per-geometry expanded vertex budget for multi-point clouds so expanded
/// raster point spheres stay well below ~50 MB instead of ~1 MB/point.
const RASTER_EXPANDED_POINT_VERTEX_BUDGET: u64 = 500_000;

/// Bound a raster point geometry's radial sides independently of render
/// resolution while keeping triangle and expanded-vertex counts modest.
pub(crate) fn bounded_raster_point_sides(
    raw_sides: usize,
    shape: vork_scene::v2::PointShape,
    points: u64,
    instances: u64,
) -> usize {
    use vork_limits::MIN_RADIAL_SIDES;
    let mut sides = raw_sides.clamp(MIN_RADIAL_SIDES, MAX_RASTER_POINT_SIDES);
    let total_points = points.saturating_mul(instances.max(1));
    while sides > MIN_RADIAL_SIDES {
        let tris_ok = crate::points::triangles_per_point(sides, shape)
            .ok()
            .and_then(|t| t.checked_mul(total_points))
            .is_some_and(|total| total <= RASTER_POINT_TRIANGLE_BUDGET);
        let verts_ok = points <= 1
            || crate::points::vertices_per_point(sides, shape)
                .ok()
                .and_then(|v| (v as u64).checked_mul(points))
                .is_some_and(|total| total <= RASTER_EXPANDED_POINT_VERTEX_BUDGET);
        if tris_ok && verts_ok {
            break;
        }
        sides -= 1;
    }
    sides
}

/// Cap projected raster point sides for every non-adaptive point geometry.
pub(crate) fn cap_raster_point_sides(
    scene: &Scene,
    nodes: &[EvalNode],
    projection: &std::collections::HashMap<usize, crate::curves::ProjectionGeometry>,
    sides: &mut std::collections::HashMap<String, usize>,
) {
    let mut counts: std::collections::HashMap<&str, (u64, u64)> = std::collections::HashMap::new();
    for (&index, proj) in projection {
        let NodeKind::Mesh { geometry, .. } = &nodes[index].node.kind else { continue };
        let source = &scene.geometry[geometry];
        if !matches!(source.topology, vork_scene::v2::Topology::Points) { continue; }
        if crate::computed_geometry::dynamic(scene, source)
            && source.point_shape() == vork_scene::v2::PointShape::Sphere
        {
            continue;
        }
        let (points, instances) = proj.point_counts();
        counts
            .entry(geometry.as_str())
            .and_modify(|(p, i)| {
                *p = (*p).max(points);
                *i = i.saturating_add(instances);
            })
            .or_insert((points, instances));
    }
    for (name, (points, instances)) in counts {
        if let Some(entry) = sides.get_mut(name) {
            let shape = scene.geometry[name].point_shape();
            *entry = bounded_raster_point_sides(*entry, shape, points, instances);
        }
    }
}

fn admit_point_triangle_instances(triangles: u64, instances: u64, total: &mut u64) -> Result<()> {
    let expanded = triangles.checked_mul(instances).context("expanded triangle instance count overflow")?;
    *total = total.checked_add(expanded).context("expanded triangle instance count overflow")?;
    ensure!(*total <= MAX_INSTALL_POINT_TRIANGLE_INSTANCES,
        "point spheres expand to {total} triangle instances, exceeding the install-time point work limit of {MAX_INSTALL_POINT_TRIANGLE_INSTANCES}; reduce geometry density or instance count");
    Ok(())
}

/// Check point expansion before allocating its sphere meshes or installing GPU work.
/// When `omit_on_limit` is true (raster profiles approximating path looks), nodes
/// that exceed the install-time point limits are returned in the omission map
/// `(node_name, geometry_name) -> reason` instead of refusing the scene.
pub(crate) fn admit_points_collect(
    scene: &Scene,
    attributes: &SceneBuffers,
    sides: &std::collections::HashMap<String, usize>,
    omit_on_limit: bool,
) -> Result<std::collections::HashMap<(String, String), String>> {
    fn visit(
        scene: &Scene,
        nodes: &[Node],
        attributes: &SceneBuffers,
        sides: &std::collections::HashMap<String, usize>,
        omit_on_limit: bool,
        total: &mut u64,
        omitted: &mut std::collections::HashMap<(String, String), String>,
    ) -> Result<()> {
        for node in nodes {
            if let NodeKind::Mesh { geometry, instances, .. } = &node.kind {
                let name = geometry;
                let geometry = &scene.geometry[geometry];
                if matches!(geometry.topology, vork_scene::v2::Topology::Points) {
                    let points = attributes.data[&geometry.attributes["POSITION"]].count() as u64;
                    let instances = instances.as_ref().map(|i| instance_count(i, attributes)).transpose()?.unwrap_or(1) as u64;
                    let mut candidate_total = *total;
                    let check = if crate::computed_geometry::dynamic(scene, geometry)
                        && geometry.point_shape() == vork_scene::v2::PointShape::Sphere
                    {
                        let triangles = u64::from(crate::points::ADAPTIVE_RT_TRIANGLES);
                        admit_point_triangle_instances(points.checked_mul(triangles).context("point triangle count overflow")?, instances, &mut candidate_total)
                            .with_context(|| format!("node {:?}: {points} adaptive sphere points, {instances} instances", node.name))
                    } else {
                        let radial_sides = sides[name];
                        let triangles = crate::points::triangles_per_point(radial_sides, geometry.point_shape())?;
                        let point_tris = points.checked_mul(triangles).context("point triangle count overflow")?;
                        admit_point_triangle_instances(point_tris, instances, &mut candidate_total)
                            .and_then(|()| {
                                let point_indices = point_tris.checked_mul(3).context("point index count overflow")?;
                                ensure!(
                                    u32::try_from(point_indices).is_ok(),
                                    "point spheres expand to {point_indices} triangle indices, exceeding the u32 index limit of {}; reduce geometry density or point count",
                                    u32::MAX
                                );
                                Ok(())
                            })
                            .with_context(|| format!("node {:?}: {points} points, {radial_sides} sides per {:?}, {instances} instances", node.name, geometry.point_shape()))
                    };
                    match check {
                        Ok(()) => *total = candidate_total,
                        Err(error) if omit_on_limit => {
                            omitted.insert((node.name.clone(), name.clone()), format!("{error:#}"));
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
            visit(scene, &node.children, attributes, sides, omit_on_limit, total, omitted)?;
        }
        Ok(())
    }
    let mut omitted = std::collections::HashMap::new();
    visit(scene, &scene.nodes, attributes, sides, omit_on_limit, &mut 0, &mut omitted)?;
    Ok(omitted)
}

/// Check point expansion before allocating its sphere meshes or installing GPU work.
#[cfg(test)]
pub(crate) fn admit_points(scene: &Scene, attributes: &SceneBuffers, sides: &std::collections::HashMap<String, usize>) -> Result<()> {
    admit_points_collect(scene, attributes, sides, false)?;
    Ok(())
}

pub(crate) fn instance_count(definition: &vork_scene::Instances, buffers: &SceneBuffers) -> Result<usize> {
    let name = definition.ids.iter().chain(definition.attributes.values()).next().context("instances.attributes must contain at least one column")?;
    let count = buffers.data.get(name).context("unknown instance buffer")?.count();
    for name in definition.attributes.values() {
        ensure!(buffers.data.get(name).context("unknown instance buffer")?.count() == count,
            "instance attribute columns must have equal counts");
    }
    Ok(count)
}

pub(crate) fn instance_transforms(definition: &vork_scene::Instances, buffers: &SceneBuffers) -> Result<Vec<Mat4>> {
    let count = instance_count(definition, buffers)?;
    let transforms = InstanceTransforms::new(definition, |name| {
        buffers.data.get(name).context("unknown instance buffer")
    })?;
    let mut matrices = Vec::new();
    matrices.try_reserve_exact(count)?;
    for i in 0..count {
        matrices.push(transforms.at(i)?);
    }
    Ok(matrices)
}

pub(crate) struct InstanceTransforms<'a> {
    translations: Option<&'a [u32]>,
    rotations: Option<&'a [u32]>,
    scales: Option<&'a [u32]>,
}

impl<'a> InstanceTransforms<'a> {
    pub(crate) fn new(
        definition: &vork_scene::Instances,
        buffer: impl Fn(&str) -> Result<&'a AttributeData>,
    ) -> Result<Self> {
        let column = |semantic, width| -> Result<Option<&'a [u32]>> {
            let Some(name) = definition.attributes.get(semantic) else { return Ok(None); };
            let data = buffer(name)?;
            ensure!(data.width == width, "attribute requires {width} components");
            Ok(Some(&data.words))
        };
        Ok(Self {
            translations: column("TRANSLATION", 3)?,
            rotations: column("ROTATION", 4)?,
            scales: column("SCALE", 3)?,
        })
    }

    /// Decode a row within the validated instance column capacity.
    pub(crate) fn at(&self, i: usize) -> Result<Mat4> {
        fn row<const N: usize>(words: &[u32], i: usize) -> [f32; N] {
            std::array::from_fn(|component| f32::from_bits(words[i * N + component]))
        }
        let translation = self.translations.map_or(Vec3::ZERO, |words| Vec3::from_array(row(words, i)));
        let rotation = self.rotations.map_or(glam::Quat::IDENTITY, |words| glam::Quat::from_array(row(words, i)));
        let scale = self.scales.map_or(Vec3::ONE, |words| Vec3::from_array(row(words, i)));
        ensure!(rotation.is_finite() && (rotation.length_squared()-1.).abs() <= 1e-4,
            "instance ROTATION must be a unit XYZW quaternion");
        let local = Mat4::from_scale_rotation_translation(scale, rotation.normalize(), translation);
        ensure!(translation.is_finite() && scale.is_finite() && local.is_finite(),
            "instance TRS must produce a finite affine matrix");
        Ok(local)
    }
}

/// Rigid point placements share the same unit-radius mesh and segmentation owner.
pub(crate) fn point_placements(scene: &Scene, name: &str, source: &vork_scene::v2::Geometry, buffers: &SceneBuffers) -> Result<Vec<Mat4>> {
    let normals = crate::points::disc_normals(scene, name, source, buffers)?;
    use vork_scene::v2::{BufferType, diagnostics::buffer_reference};
    let positions_name = &source.attributes["POSITION"];
    let widths_name = source.widths.as_ref().context("points require widths")?;
    let positions = &buffers.data[positions_name];
    let widths = &buffers.data[widths_name];
    let decode = || -> Result<Vec<Mat4>> {
        ensure!(positions.element_type == BufferType::Vec3, "POSITION requires vec3");
        ensure!(widths.element_type == BufferType::F32, "point widths require f32");
        ensure!(positions.count() > 0, "points require at least one position");
        ensure!(widths.count() == positions.count(), "expected {} widths to match POSITION, found {}", positions.count(), widths.count());
        for (attribute, buffer) in &source.attributes {
            let count = buffers.data[buffer].count();
            ensure!(count == positions.count(), "geometry {name:?}, {}: expected {} {attribute} elements, found {count}",
                buffer_reference(buffer, &scene.buffers[buffer]), positions.count());
        }
        positions.words.chunks_exact(3).zip(widths.words.iter()).enumerate().map(|(row, (position, &width))| {
            let center = Vec3::new(f32::from_bits(position[0]), f32::from_bits(position[1]), f32::from_bits(position[2]));
            let diameter = f32::from_bits(width);
            ensure!(diameter >= 0. && diameter.is_finite() && center.is_finite(), "point positions must be finite and widths finite and nonnegative");
            let radius = diameter * 0.5;
            ensure!((center + radius).is_finite() && (center - radius).is_finite(), "point sphere positions overflow");
            Ok(match normals.get(row) {
                Some(&normal) => crate::points::disc_placement(center, radius, Vec3::from(normal)),
                None => Mat4::from_scale_rotation_translation(Vec3::splat(radius), glam::Quat::IDENTITY, center),
            })
        }).collect()
    };
    decode().with_context(|| format!("geometry {name:?}, widths {} (POSITION {})",
        buffer_reference(widths_name, &scene.buffers[widths_name]),
        buffer_reference(positions_name, &scene.buffers[positions_name])))
}

fn draw_storage_error() -> std::io::Error {
    std::io::ErrorKind::OutOfMemory.into()
}

fn instance_draw_storage(shared: usize, deforming: usize, placements: usize, path_bytes: usize,
    available: &mut u64) -> Result<usize> {
    if placements == 0 { return Ok(0); }
    let records = deforming.checked_mul(placements).and_then(|n| n.checked_add(shared))
        .ok_or_else(draw_storage_error)?;
    let bytes = records.checked_mul(std::mem::size_of::<Draw>())
        .and_then(|n| n.checked_add(path_bytes.checked_mul(placements)?))
        .and_then(|n| n.checked_add(placements.checked_mul(size_of::<Object>() + size_of::<MeshRoot>())?))
        .ok_or_else(draw_storage_error)?;
    if bytes as u64 > *available {
        return Err(draw_storage_error().into());
    }
    *available -= bytes as u64;
    Ok(records)
}

#[test]
fn a_draw_only_budget_cannot_admit_deforming_placements() {
    let mut available = (4 * std::mem::size_of::<Draw>()) as u64;
    assert!(instance_draw_storage(0, 1, 4, 0, &mut available).is_err());
}

#[test]
fn admission_counts_only_stored_instance_draws() {
    let mut available = (size_of::<Draw>() * 8 + 103 * (size_of::<Object>() + size_of::<MeshRoot>())) as u64;
    assert_eq!(instance_draw_storage(4, 0, 100, 0, &mut available).unwrap(), 4);
    assert!(instance_draw_storage(1, 1, 4, 0, &mut available).is_err());
    assert!(instance_draw_storage(1, 1, 3, 1, &mut available).is_err());
    assert!(instance_draw_storage(0, usize::MAX, 2, 0, &mut available).is_err());
    assert_eq!(instance_draw_storage(1, 1, 3, 0, &mut available).unwrap(), 4);
    assert_eq!(available, 0);
}

/// Find the placement frame and the authored local transform from that frame to a draw node.
pub(crate) fn subtree_placement(nodes: &[EvalNode], mut node: usize) -> Option<(usize, Mat4, &vork_scene::Instances)> {
    let mut ancestor = nodes[node].parent;
    while let Some(frame) = ancestor {
        if let NodeKind::Node { instances: Some(columns) } = &nodes[frame].node.kind {
            let mut relative = Mat4::IDENTITY;
            while node != frame {
                relative = nodes[node].node.transform.matrix() * relative;
                node = nodes[node].parent.expect("descendant lies under instance frame");
            }
            return Some((frame, relative, columns));
        }
        ancestor = nodes[frame].parent;
    }
    None
}

pub(crate) fn validate_subtree_asset(
    nodes: &[EvalNode],
    node: usize,
    doc: &gltf::Document,
    selected: &crate::import::SelectedNodes,
) -> Result<()> {
    if subtree_placement(nodes, node).is_some() {
        for (child, _) in selected.nodes(doc) {
            ensure!(child.camera().is_none() && child.light().is_none(),
                "asset {:?}, imported node #{}: instanced subtrees cannot place cameras or lights; import the mesh separately",
                nodes[node].node.name, child.index());
        }
    }
    Ok(())
}

pub(crate) fn validate_subtree_placement_tracks(nodes: &[EvalNode], animation: &crate::animation::Plan) -> Result<()> {
    for (index, node) in nodes.iter().enumerate() {
        if animation.transforms_node(index) && subtree_placement(nodes, index).is_some() {
            anyhow::bail!("node {:?}: animate the instanced subtree root instead of its children", node.node.name);
        }
    }
    Ok(())
}

pub(crate) fn instances(
    nodes: &[EvalNode],
    roots: &mut Vec<MeshRoot>,
    objects: &mut Vec<Object>,
    draws: &mut Vec<Draw>,
    attributes: &SceneBuffers,
    mut point_placements: std::collections::HashMap<usize, Vec<Mat4>>,
) -> Result<()> {
    let old_roots = std::mem::take(roots);
    let mut grouped: Vec<Vec<Draw>> = (0..old_roots.len()).map(|_| Vec::new()).collect();
    for draw in std::mem::take(draws) {
        grouped[draw.object as usize].push(draw);
    }
    let old_objects = std::mem::take(objects);
    let subtrees: Vec<_> = old_roots.iter().map(|root| subtree_placement(nodes, root.node)).collect();
    let mut subtree_matrices = std::collections::HashMap::new();
    for (frame, _, columns) in subtrees.iter().flatten() {
        if let std::collections::hash_map::Entry::Vacant(entry) = subtree_matrices.entry(*frame) {
            entry.insert(instance_transforms(columns, attributes)
                .with_context(|| format!("node {:?}, subtree instances", nodes[*frame].node.name))?);
        }
    }
    if !subtree_matrices.is_empty() || grouped.iter().flatten().any(|draw| draw.layout.deform) {
        // When the OS has no estimate, rely on checked sizes and fallible reservations.
        let observed = vork_slang::host_memory::Monitor::new().and_then(|monitor| monitor.sample());
        let mut available = observed.map_or(u64::MAX, |sample| sample.available - sample.available / 8);
        let mut total = 0usize;
        let mut output_count = 0usize;
        let mut scratch_peak = 0usize;
        for ((root, sources), subtree) in old_roots.iter().zip(&grouped).zip(&subtrees) {
            if subtree.is_some() && sources.is_empty() { continue; }
            let repeated = subtree.as_ref().map_or(1, |(frame, ..)| subtree_matrices[frame].len());
            let placements = match &nodes[root.node].node.kind {
                NodeKind::Mesh { instances: Some(instances), .. } => instance_count(instances, attributes)?,
                _ => point_placements.get(&root.node).map_or(1, Vec::len),
            };
            let combined = placements.checked_mul(repeated).ok_or_else(draw_storage_error)?;
            output_count = output_count.checked_add(combined).ok_or_else(draw_storage_error)?;
            if let NodeKind::Mesh { instances: Some(definition), .. } = &nodes[root.node].node.kind {
                // Decoded TRS columns overlap the matrices. Offsets are decoded after TRS drops.
                let columns: usize = [("TRANSLATION", 12), ("ROTATION", 16), ("SCALE", 12)]
                    .iter().filter(|(name, _)| definition.attributes.contains_key(*name))
                    .map(|(_, bytes)| *bytes).sum();
                let offsets = usize::from(definition.attributes.contains_key("time_offset")) * size_of::<f32>();
                let scratch = placements.checked_mul(size_of::<Mat4>() + columns.max(offsets))
                    .ok_or_else(draw_storage_error)?;
                scratch_peak = scratch_peak.max(scratch);
            }
            let mut deforming = 0;
            let mut path_bytes = 0usize;
            for draw in sources.iter().filter(|draw| draw.layout.deform) {
                deforming += 1;
                path_bytes = path_bytes.checked_add(draw.gltf_node.1.len())
                    .ok_or_else(draw_storage_error)?;
            }
            let records = instance_draw_storage(sources.len() - deforming, deforming, combined, path_bytes, &mut available)
                .with_context(|| format!("node {:?}: {combined} placements; reduce the instance count", nodes[root.node].node.name))?;
            total = total.checked_add(records).ok_or_else(draw_storage_error)?;
        }
        if scratch_peak as u64 > available { return Err(draw_storage_error().into()); }
        ensure!(u32::try_from(output_count).is_ok(), "{output_count} placements overflow object storage; reduce the scene instance count");
        objects.try_reserve_exact(output_count)?;
        roots.try_reserve_exact(output_count)?;
        draws.try_reserve_exact(total)?;
    }
    let mut sort_order = 0;
    for (((root, source_draws), old_object), subtree) in old_roots.into_iter().zip(grouped).zip(old_objects).zip(subtrees) {
        if subtree.is_some() && source_draws.is_empty() { continue; }
        let node = &nodes[root.node];
        let definition = match &node.node.kind {
            NodeKind::Mesh { instances, .. } => instances.as_ref(),
            _ => None,
        };
        let points = point_placements.remove(&root.node);
        if definition.is_none() && points.is_none() && subtree.is_none() {
            let id = objects.len() as u32;
            objects.push(old_object);
            roots.push(root);
            draws.extend(source_draws.into_iter().map(|mut d| {
                d.object = id;
                d.instances = id..id + 1;
                d.sort_order = sort_order;
                sort_order += 1;
                d
            }));
            continue;
        }
        let point_rows = points.is_some();
        let data = match definition {
            Some(definition) => instance_transforms(definition, attributes)?,
            None => points.unwrap_or_else(|| vec![Mat4::IDENTITY]),
        };
        let data_count = data.len();
        let offsets = definition.and_then(|d| d.attributes.get("time_offset"))
            .map(|name| -> Result<_> {
                let data = &attributes.data[name];
                ensure!(
                    matches!(data.element_type, ::vork_scene::v2::BufferType::F32),
                    "time_offset requires f32"
                );
                ensure!(
                    data.count() == data_count,
                    "time_offset count differs from instance columns"
                );
                data.floats::<1>()
            })
            .transpose()?;
        let first = objects.len() as u32;
        let (frame, relative, placements) = match subtree {
            Some((frame, relative, _)) => (Some(frame), relative, subtree_matrices[&frame].as_slice()),
            None => (None, Mat4::IDENTITY, std::slice::from_ref(&Mat4::IDENTITY)),
        };
        for (placement, &transform) in placements.iter().enumerate() {
            let placed = transform * relative;
            for (i, &native) in data.iter().enumerate() {
                let offset = offsets.as_ref().map_or(0., |v| v[i][0]);
                let local = match frame {
                    Some(_) => placed * native,
                    None => native,
                };
                let mut values = Object::new(nodes[frame.unwrap_or(root.node)].world * local);
                values.material_index = old_object.material_index;
                objects.push(values);
                roots.push(MeshRoot {
                    node: root.node,
                    subtree_placement: frame.map(|frame| (frame, (placement * data_count + i) as u32)),
                    local,
                    time_offset: offset,
                    instance_index: if definition.is_some() || (frame.is_some() && point_rows) {
                        Some(i as u32)
                    } else {
                        frame.map(|_| placement as u32)
                    },
                    imported_visibility: constants::RAY_VISIBILITY_ALL,
                    imported_pose: None,
                    closed_solid: false,
                });
            }
        }
        let placement_count = objects.len() - first as usize;
        let stride = source_draws.len();
        for (i, mut draw) in source_draws.into_iter().enumerate() {
            draw.object = first;
            draw.instances = first..objects.len() as u32;
            draw.sort_order = sort_order + i;
            draw.sort_stride = stride;
            if draw.layout.deform {
                for instance in 0..placement_count {
                    let mut instance_draw = draw.clone();
                    instance_draw.object = first + instance as u32;
                    instance_draw.instances = instance_draw.object..instance_draw.object + 1;
                    instance_draw.sort_order = sort_order + instance * stride + i;
                    instance_draw.sort_stride = 1;
                    draws.push(instance_draw);
                }
            } else if !draw.instances.is_empty() {
                draws.push(draw);
            }
        }
        sort_order += placement_count * stride;
    }
    Ok(())
}

/// Every scene buffer decoded once at install; geometry, instances, skins and
/// tracks read from it, and it is dropped once install finishes.
pub(crate) struct SceneBuffers {
    pub(crate) data: vork_std::modelling::Named<AttributeData>,
    pub(crate) grids: std::collections::BTreeMap<String, crate::vdb::Grid>,
}

pub(crate) enum ColumnWords {
    Shared(std::sync::Arc<Vec<u32>>),
    Operand(Vec<u32>),
}
impl ColumnWords {
    pub(crate) fn shared(&self) -> std::sync::Arc<Vec<u32>> {
        match self {
            Self::Shared(words) => words.clone(),
            Self::Operand(words) => std::sync::Arc::new(words.clone()),
        }
    }
}
impl From<Vec<u32>> for ColumnWords {
    fn from(words: Vec<u32>) -> Self { Self::Shared(words.into()) }
}
impl Default for ColumnWords {
    fn default() -> Self { Self::Operand(Vec::new()) }
}
impl std::ops::Deref for ColumnWords {
    type Target = Vec<u32>;
    fn deref(&self) -> &Vec<u32> {
        match self { Self::Shared(words) => words, Self::Operand(words) => words }
    }
}

pub(crate) struct AttributeData {
    pub(crate) element_type: ::vork_scene::v2::BufferType,
    pub(crate) words: ColumnWords,
    pub(crate) width: usize,
}
impl AttributeData {
    pub(crate) fn point_value(&self, index: usize) -> Option<[f32; 4]> {
        let width = crate::attributes::arity(self.element_type).ok()? as usize;
        let row = &self.words[index * width..(index + 1) * width];
        Some(Self::decode_point_row(row))
    }

    fn decode_point_row(row: &[u32]) -> [f32; 4] {
        let mut value = [0., 0., 0., 1.];
        if row.len() == 1 {
            value[..3].fill(f32::from_bits(row[0]));
        } else {
            for (out, word) in value.iter_mut().zip(row) { *out = f32::from_bits(*word); }
        }
        value
    }

    /// Decode a scene view using its admitted words when present.
    pub(crate) fn decode_for_scene(scene: &Scene, name: &str, base: &Path) -> Result<Self> {
        let buffer = scene.buffers.get(name).with_context(|| format!("unknown buffer {name:?}"))?;
        if buffer.data.as_ref().is_some_and(Vec::is_empty) && scene.empty_triangle_column(name) {
            return Ok(Self { element_type: buffer.element_type, width: buffer.element_type.width(), words: Default::default() });
        }
        if let Some(words) = scene.generated_buffer_words.get(name)
            .or_else(|| scene.export_snapshot.as_ref()?.numeric.get(name)) {
            return Ok(Self { element_type: buffer.element_type, width: buffer.element_type.width(), words: ColumnWords::Shared(words.clone()) });
        }
        ensure!(scene.export_snapshot.is_none() || buffer.file.is_none(),
            "numeric buffer {name:?} was not captured at export admission");
        Self::decode(buffer, base)
    }

    /// Decode an uncaptured descriptor. Export readers use `decode_for_scene`.
    pub(crate) fn decode(buffer: &::vork_scene::v2::Buffer, base: &Path) -> Result<Self> {
        let words = buffer.words(|file| {
            let path = base.join(file);
            let file = crate::source_file(&path)
                .with_context(|| format!("open buffer {}", path.display()))?;
            let size = file.metadata()?.len();
            buffer.read_file_view(file, size, &path)
        })?;
        Ok(Self {
            element_type: buffer.element_type,
            words: words.into(),
            width: buffer.element_type.width(),
        })
    }
    pub(crate) fn count(&self) -> usize {
        self.words.len() / self.width
    }
    pub(crate) fn floats<const N: usize>(&self) -> Result<Vec<[f32; N]>> {
        ensure!(self.width == N, "attribute requires {N} components");
        Ok(self
            .words
            .chunks_exact(N)
            .map(|row| std::array::from_fn(|i| f32::from_bits(row[i])))
            .collect())
    }
}
/// Validate install-time vertex and instance streams before material binding.
pub(crate) fn validate_attributes(scene: &::vork_scene::v2::Scene) -> Result<()> {
    fn visit(scene: &Scene, nodes: &[Node]) -> Result<()> {
        for node in nodes {
            if let NodeKind::Mesh { instances: Some(instances), .. } = &node.kind {
                for (name, buffer) in &instances.attributes {
                    ensure!(scene.buffers[buffer].element_type.width() <= 4, "node {:?}: instance attribute {name} requires one to four components", node.name);
                }
            }
            visit(scene, &node.children)?;
        }
        Ok(())
    }
    visit(scene, &scene.nodes)
}

fn duplicate_id(words: &[u32]) -> Option<u32> {
    let mut seen = std::collections::HashSet::with_capacity(words.len());
    words.iter().copied().find(|id| !seen.insert(*id))
}

impl SceneBuffers {
    pub(crate) fn decode(scene: &::vork_scene::v2::Scene, base: &Path) -> Result<Self> {
        Self::decode_admitted(scene, base, &Default::default())
    }

    /// Decode every buffer, taking the words solver admission checked for
    /// the buffers it read: those are read once, and uploaded as admitted.
    pub(crate) fn decode_admitted(scene: &::vork_scene::v2::Scene, base: &Path,
        admitted: &crate::programs::solvers::Admitted) -> Result<Self> {
        let mut data = vork_std::modelling::Named::default();
        let mut grids = std::collections::BTreeMap::new();
        let mut errors = Vec::new();
        for (name, buffer) in &scene.buffers {
            let result = (|| -> Result<()> {
            if buffer.dims.is_some() && buffer.is_volume_grid() {
                grids.insert(name.clone(), crate::vdb::Grid { words: Default::default(), bounds: (Vec3::splat(-1.), Vec3::ONE), range: (0., 0.) });
            }
            if buffer.grid.is_some() {
                grids.insert(name.clone(), crate::vdb::Grid::load_for_scene(scene, name, base)?);
                return Ok(());
            }
            let column = match admitted.words.get(name) {
                Some(words) => AttributeData { element_type: buffer.element_type, width: buffer.element_type.width(), words: ColumnWords::Shared(words.clone()) },
                None => AttributeData::decode_for_scene(scene, name, base)?,
            };
            data.insert(name.clone(), column);
            Ok(())
            })();
            if let Err(error) = result {
                if error.is::<crate::vdb::OverrideLaunch>() {
                    let reference = vork_scene::v2::diagnostics::scene_buffer_reference(scene, name);
                    errors.push(format!("{reference}: {error:#}"));
                    continue;
                }
                let error = buffer_source_error(scene, name, base, error);
                errors.push(format!("{error:#}; restore the buffer/grid file or correct its data, offset and count"));
            }
        }
        ensure!(errors.is_empty(), "{}", errors.join("\n"));
        for (name, geometry) in &scene.geometry {
            if let Err(error) = validate_geometry_buffers(scene, name, geometry, &data) {
                errors.push(format!("{error:#}"));
                continue;
            }
            if !crate::computed_geometry::dynamic(scene, geometry) {
                if let Some(ids) = &geometry.ids {
                    if let Some(id) = duplicate_id(&data[ids].words) {
                        errors.push(format!("geometry {name}: duplicate point identity {id} in immutable ids buffer {ids}"));
                    }
                }
            }
        }
        let mut nodes: Vec<_> = scene.nodes.iter().collect();
        while let Some(node) = nodes.pop() {
            nodes.extend(&node.children);
            if let NodeKind::Mesh { instances: Some(instances), .. } = &node.kind {
                if let Some(ids) = &instances.ids {
                    if instances.count.is_none() && !scene.writes_buffer(ids) {
                        if let Some(id) = duplicate_id(&data[ids].words) {
                            errors.push(format!("node {:?}: duplicate instance identity {id} in buffer {ids}", node.name));
                        }
                    }
                }
            }
        }
        ensure!(errors.is_empty(), "{}", errors.join("\n"));
        Ok(Self { data, grids })
    }
}

/// Check source values before projection or tessellation derives geometry counts.
pub(crate) fn validate_geometry_buffers(
    scene: &Scene,
    geometry_name: &str,
    geometry: &vork_scene::v2::Geometry,
    data: &vork_std::modelling::Named<AttributeData>,
) -> Result<()> {
    use vork_scene::v2::{Topology, diagnostics::buffer_reference};
    if matches!(geometry.topology, Topology::Implicit | Topology::Volume) {
        return Ok(());
    }
    let position = &geometry.attributes["POSITION"];
    let vertices = data[position].count();
    let reference = |name: &str| buffer_reference(name, &scene.buffers[name]);
    if let Some(name) = &geometry.widths {
        let widths = &data[name].words;
        let context = || format!("geometry {geometry_name:?}, widths {} (POSITION {})",
            reference(name), reference(position));
        ensure!(widths.len() == vertices,
            "{}: expected {} bytes for {vertices} widths to match POSITION, found {} bytes",
            context(), vertices * 4, std::mem::size_of_val(widths.as_slice()));
        if let Some((slot, width)) = widths.iter().copied().map(f32::from_bits)
            .enumerate().find(|&(_, width)| !width.is_finite() || width < 0.)
        {
            bail!("{}: expected finite, nonnegative widths, found {width} at element {slot}; check the source data and byte offset", context());
        }
        if let Some(counts) = &geometry.curve_vertex_counts {
            let total: u64 = data[counts].words.iter().map(|&count| u64::from(count)).sum();
            ensure!(total == vertices as u64,
                "geometry {geometry_name:?}, curve_vertex_counts {}, widths {} (POSITION {}): expected curve vertex counts and width count to match {vertices} positions, found {total} curve vertices and {} widths",
                reference(counts), reference(name), reference(position), widths.len());
        }
    }
    if let Some(name) = &geometry.indices {
        let indices = &data[name].words;
        if geometry.face_vertex_counts.is_some() {
            crate::polygon::validate_index_range(indices, vertices, "polygon")
                .with_context(|| format!("geometry {geometry_name:?}, {} (POSITION {})",
                    reference(name), reference(position)))?;
        } else {
            ensure!(indices.len() % 3 == 0,
                "geometry {geometry_name:?}, {}: expected an index count divisible by 3, found {}",
                reference(name), indices.len());
            crate::polygon::validate_index_range(indices, vertices, "triangle")
                .with_context(|| format!("geometry {geometry_name:?}, {} (POSITION {})",
                    reference(name), reference(position)))?;
        }
    }
    Ok(())
}

pub(crate) fn buffer_source_error(scene: &Scene, name: &str, base: &Path, error: anyhow::Error) -> anyhow::Error {
    use vork_scene::v2::diagnostics::{file_reference, member, scene_buffer_reference};
    let buffer = &scene.buffers[name];
    let reference = scene_buffer_reference(scene, name);
    match &buffer.file {
        Some(file) => crate::source_error(error,
            || {
                let resolved = file_reference(&format!("{}.file", member("buffers", name)), file, &base.join(file));
                format!("{reference}: expected a readable buffer file, found no file ({resolved})")
            },
            |error| error.context(reference.clone())),
        None => error.context(reference),
    }
}

/// Decode the authored diameter exactly once when packing cubic controls.
pub(crate) fn curve_geometry(
    source: &vork_scene::v2::Geometry,
    buffers: &SceneBuffers,
) -> Result<crate::curves::BezierGeometry> {
    use vork_scene::v2::BufferType;
    let positions = &buffers.data[&source.attributes["POSITION"]];
    let widths = &buffers.data[source.widths.as_ref().context("curves require widths")?];
    let counts = &buffers.data[source.curve_vertex_counts.as_ref().context("curves require curve_vertex_counts")?];
    ensure!(positions.element_type == BufferType::Vec3 && widths.element_type == BufferType::F32 &&
        counts.element_type == BufferType::U32, "curves require vec3 positions, f32 widths and u32 counts");
    ensure!(positions.count() == widths.count(), "curve width count differs from positions");
    let keys: Vec<_> = positions.words.chunks_exact(3).zip(widths.words.iter()).map(|(p, &w)| [
        f32::from_bits(p[0]), f32::from_bits(p[1]), f32::from_bits(p[2]), f32::from_bits(w) * 0.5,
    ]).collect();
    crate::curves::BezierGeometry::new(&keys, &counts.words, source.basis == Some(vork_scene::v2::CurveBasis::Linear)).map_err(anyhow::Error::msg)
}

/// Install standard vertex channels directly from the v2 geometry table.
pub(crate) fn geometry_v2(
    scene: &Scene,
    geometry_name: &str,
    attributes: &SceneBuffers,
    names: &[String],
    curve_sides: usize,
    cache: Option<&crate::disk_cache::Store>,
) -> Result<crate::geometry::Geometry> {
    use ::vork_scene::v2::{BufferType, diagnostics::buffer_reference};
    let source = &scene.geometry[geometry_name];
    let reference = |name: &str| buffer_reference(name, &scene.buffers[name]);
    if matches!(source.topology, ::vork_scene::v2::Topology::Implicit) {
        // Installation bounds only. Never submitted as visible triangles.
        return Ok(crate::vdb::bounds_geometry((Vec3::splat(-1.),Vec3::ONE)));
    }
    if matches!(source.topology, ::vork_scene::v2::Topology::Volume) {
        let mut bounds = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for name in source.attributes.values() {
            let grid = attributes.grids.get(name).context("volume field requires a grid buffer")?;
            bounds = (bounds.0.min(grid.bounds.0), bounds.1.max(grid.bounds.1));
        }
        ensure!(bounds.0.is_finite() && bounds.1.is_finite(), "volume requires grid fields");
        return Ok(crate::vdb::bounds_geometry(bounds));
    }
    let get = |name: &str| -> Result<&AttributeData> {
        let buffer = source
            .attributes
            .get(name)
            .with_context(|| format!("missing geometry attribute {name}"))?;
        attributes
            .data
            .get(buffer)
            .with_context(|| format!("unknown attribute buffer {buffer}"))
    };
    let positions = get("POSITION")?;
    ensure!(
        matches!(positions.element_type, BufferType::Vec3),
        "POSITION requires vec3"
    );
    if matches!(source.topology, ::vork_scene::v2::Topology::Triangles) {
        let room = vork_limits::host::Budget::new(usize::MAX);
        return triangle_geometry(scene, geometry_name, attributes, names, true, &room).map(|(geometry, _)| geometry);
    }
    let positions = positions.floats::<3>()?;
    if matches!(source.topology, ::vork_scene::v2::Topology::Points) {
        let widths_name = source.widths.as_ref().context("points require widths")?;
        let widths = attributes.data.get(widths_name)
            .context("unknown point widths buffer")?;
        ensure!(widths.element_type == BufferType::F32, "point widths require f32");
        let widths: Vec<_> = widths.floats::<1>()?.into_iter().map(|v| v[0]).collect();
        let normals = crate::points::disc_normals(scene, geometry_name, source, attributes)?;
        let mut geometry = crate::points::cached_points(&positions, &widths, &normals, curve_sides, cache)
            .with_context(|| format!("geometry {geometry_name:?}, widths {} (POSITION {})", reference(widths_name), reference(&source.attributes["POSITION"])))?;
        let point_count = positions.len();
        let point_vertices = geometry.vertices.len() / point_count;
        geometry.point_centers = positions;
        geometry.point_widths = widths;
        geometry.point_normals = normals;
        for (id, triangle) in geometry.primitive_ids.iter_mut().zip(geometry.indices.chunks_exact(3)) {
            *id = triangle[0] / point_vertices as u32;
        }
        apply_point_attributes(scene, geometry_name, attributes, names, point_count, point_vertices, &mut geometry)?;
        return Ok(geometry);
    }
    anyhow::bail!("geometry {geometry_name:?} requires the curve control-point loader")
}

mod triangles;
pub(crate) use triangles::triangle_geometry;

pub(crate) fn displaced_point_shape(
    scene: &Scene,
    name: &str,
    buffers: &SceneBuffers,
    names: &[String],
    sides: usize,
) -> Result<crate::geometry::Geometry> {
    let mut shape = crate::take_playback::point_shape(&scene.geometry[name], buffers, sides)?;
    shape.attributes = point_attribute_columns(scene, name, buffers, names, shape.point_centers.len(), 1)?.into();
    Ok(shape)
}

pub(crate) fn retained_point_columns<'a>(
    scene: &'a Scene,
    geometry: &'a str,
    attributes: &'a SceneBuffers,
    names: &'a [String],
) -> impl Iterator<Item = (&'a str, &'a AttributeData, usize)> + Clone + 'a {
    scene.geometry[geometry].attributes.iter().filter_map(move |(name, buffer)| {
        if crate::attributes::instance_name(scene, geometry, name) != name
            || (!names.contains(name) && name != "COLOR_0") {
            return None;
        }
        let data = &attributes.data[buffer];
        let width = crate::attributes::arity(data.element_type).ok()? as usize;
        Some((name.as_str(), data, width))
    })
}

fn point_attribute_columns(
    scene: &Scene,
    geometry_name: &str,
    attributes: &SceneBuffers,
    names: &[String],
    point_count: usize,
    repeats: usize,
) -> Result<std::collections::BTreeMap<String, Vec<[f32; 4]>>> {
    let mut values_by_name = std::collections::BTreeMap::new();
    use ::vork_scene::v2::diagnostics::buffer_reference;
    for (name, buffer) in &scene.geometry[geometry_name].attributes {
        let data = &attributes.data[buffer];
        ensure!(data.count() == point_count,
            "geometry {geometry_name:?}, {}: expected {point_count} {name} elements, found {}",
            buffer_reference(buffer, &scene.buffers[buffer]), data.count());
    }
    for (name, data, width) in retained_point_columns(scene, geometry_name, attributes, names) {
        let rows = point_count.checked_mul(repeats).context("point attribute column is too large")?;
        let mut values = Vec::with_capacity(rows);
        for row in data.words.chunks_exact(width) {
            values.extend(std::iter::repeat_n(AttributeData::decode_point_row(row), repeats));
        }
        values_by_name.insert(name.to_owned(), values);
    }
    Ok(values_by_name)
}

pub(crate) fn curve_attribute_rows(
    scene: &Scene, name: &str, data: &SceneBuffers, names: &[String], count: usize,
) -> Result<(Vec<[f32; 4]>, u32)> {
    let columns = point_attribute_columns(scene, name, data, names, count, 1)?;
    if columns.is_empty() {
        return Ok((vec![[1.; 4]], 0));
    }
    let color = columns.get("COLOR_0");
    let slots: Vec<_> = names.iter().map(|n| columns.get(n)).collect();
    let stride = 1 + slots.len();
    let mut rows = Vec::with_capacity(count.checked_mul(stride).context("curve attribute count overflow")?);
    for i in 0..count {
        rows.push(color.map_or([1.; 4], |values| values[i]));
        rows.extend(slots.iter().map(|column| column.map_or([0.; 4], |values| values[i])));
    }
    Ok((rows, u32::try_from(stride * 4)?))
}

pub(crate) fn apply_point_attributes(
    scene: &Scene,
    geometry_name: &str,
    attributes: &SceneBuffers,
    names: &[String],
    point_count: usize,
    repeats: usize,
    geometry: &mut crate::geometry::Geometry,
) -> Result<()> {
    geometry.attributes.extend(point_attribute_columns(scene, geometry_name, attributes, names, point_count, repeats)?);
    if let Some(colors) = geometry.attributes.get("COLOR_0") {
        for (v, c) in geometry.vertices.iter_mut().zip(colors) {
            v.COLOR_0 = *c;
        }
    }
    Ok(())
}

/// Geometry group ranges are index ranges, independent of vertex allocation.
pub(crate) fn groups(
    source: &::vork_scene::v2::Geometry,
    count: usize,
) -> Result<Vec<(std::ops::Range<usize>, usize)>> {
    let mut groups = Vec::with_capacity(source.material_ranges.len().max(1));
    visit_groups(source, count, |range, slot| groups.push((range, slot)))?;
    Ok(groups)
}

pub(crate) fn visit_groups(
    source: &::vork_scene::v2::Geometry,
    count: usize,
    mut visit: impl FnMut(std::ops::Range<usize>, usize),
) -> Result<()> {
    if source.material_ranges.is_empty() {
        visit(0..count, 0);
        return Ok(());
    }
    let covered: usize = source.material_ranges.iter().map(|g| g.count as usize).sum();
    ensure!(
        covered == count,
        "geometry material_ranges cover {covered} of {count} indices; they must partition the index range"
    );
    for group in &source.material_ranges {
        let start = group.start as usize;
        let end = start.checked_add(group.count as usize)
            .context("geometry material_ranges range overflow")?;
        ensure!(end <= count, "geometry material_ranges entry requires an in-range index range");
        visit(start..end, group.material_index as usize);
    }
    Ok(())
}

#[cfg(test)]
#[path = "buffers_buffer_decode_tests.rs"]
mod buffer_decode_tests;

pub(crate) fn inherit_visibility(
    into: &mut ::vork_scene::v2::Visibility,
    from: &::vork_scene::v2::Visibility,
) {
    into.visible &= from.visible;
    into.camera &= from.camera;
    into.shadow &= from.shadow;
    into.diffuse &= from.diffuse;
    into.glossy &= from.glossy;
    into.transmission &= from.transmission;
}

/// What a draw's imported node inherits from its asset node's overrides.
#[derive(Clone)]
pub(crate) struct ImportedNode {
    /// Ray visibility, ANDed down the imported ancestry.
    pub(crate) visibility: u32,
    /// The nearest explicit segmentation ID and the imported node that sets it.
    pub(crate) id: Option<(u32, crate::import::NodePath)>,
    /// Light-link membership: the asset node's groups united with each
    /// imported ancestor's tags.
    pub(crate) groups: u32,
}

/// Resolves imported overrides once per imported node, parent first, and
/// looks them up per draw. Resolving them per draw walked every draw's
/// ancestry, which made a deep hierarchy quadratic (audits 366-10, 379-4).
#[derive(Default)]
pub(crate) struct ImportedNodes(crate::import::Inherited<ImportedNode>);

impl ImportedNodes {
    pub(crate) fn resolve(
        &mut self,
        root: usize,
        source: &Node,
        path: &crate::import::NodePath,
        links: &mut crate::lights::links::Links,
    ) -> Result<ImportedNode> {
        let above = |links: &crate::lights::links::Links| ImportedNode {
            visibility: constants::RAY_VISIBILITY_ALL,
            id: None,
            groups: links.groups[root],
        };
        let NodeKind::Asset { nodes: overrides, .. } = &source.kind else {
            return Ok(above(links));
        };
        if overrides.is_empty() {
            return Ok(above(links));
        }
        let top = above(links);
        self.0.resolve(root, path, || Ok(top), |parent, node| {
            let (index, name) = node.last().context("imported node path is empty")?;
            let Some(own) = imported_override(overrides, *index, name) else {
                return Ok(parent.clone());
            };
            Ok(ImportedNode {
                visibility: parent.visibility
                    & own.visibility.as_ref().map_or(constants::RAY_VISIBILITY_ALL, crate::lights::object_visibility_mask),
                id: own.pass_index.map(|id| (u32::from(id), node.clone())).or_else(|| parent.id.clone()),
                groups: match &own.light_link_tags {
                    Some(tags) => links.imported_groups(parent.groups, tags)?,
                    None => parent.groups,
                },
            })
        })
    }
}

pub(crate) fn imported_override<'a>(
    overrides: &'a ::vork_scene::v2::Table<::vork_scene::v2::AssetNodeOverrides>,
    index: usize,
    name: &str,
) -> Option<&'a ::vork_scene::v2::AssetNodeOverrides> {
    overrides
        .get(&format!("#{index}"))
        .or_else(|| overrides.get(name))
}

pub(crate) struct DrawId<'a> {
    base: Option<u32>,
    instances: Option<&'a [u32]>,
}
impl DrawId<'_> {
    pub(crate) fn instance(&self, index: Option<u32>) -> Result<u32> {
        if let Some(ids) = self.instances {
            Ok(*ids
                .get(index.context("instance ID requires an instance index")? as usize)
                .context("instance ID count differs from instance columns")?)
        } else {
            self.base.context("missing segmentation ID")
        }
    }
}
pub(crate) struct SegmentationIds {
    reserved: std::collections::HashSet<u32>,
    assigned: std::collections::HashMap<(usize, Option<usize>), u32>,
    metadata: std::collections::BTreeMap<u32, serde_json::Value>,
    owners: std::collections::HashSet<(u32, usize, Option<usize>)>,
    next: u32,
}
impl SegmentationIds {
    pub(crate) fn new(
        input: &::vork_scene::v2::Scene,
        attributes: &SceneBuffers,
    ) -> Result<Self> {
        let mut reserved = std::collections::HashSet::new();
        fn reserve(reserved: &mut std::collections::HashSet<u32>, id: u32) -> Result<()> {
            ensure!(
                (MIN_OBJECT_ID..=MAX_OBJECT_ID).contains(&id),
                "object ID must be {MIN_OBJECT_ID}..={MAX_OBJECT_ID}; 0 is background"
            );
            reserved.insert(id);
            Ok(())
        }
        fn visit(
            nodes: &[::vork_scene::v2::Node],
            attributes: &SceneBuffers,
            reserved: &mut std::collections::HashSet<u32>,
        ) -> Result<()> {
            use ::vork_scene::v2::{BufferType, NodeKind};
            for node in nodes {
                if let Some(id) = node.pass_index {
                    reserve(reserved, u32::from(id))?;
                }
                match &node.kind {
                    NodeKind::Asset { nodes, .. } => {
                        for node in nodes.values() {
                            if let Some(id) = node.pass_index {
                                reserve(reserved, u32::from(id))?;
                            }
                        }
                    }
                    NodeKind::Mesh {
                        instances: Some(instances),
                        ..
                    } => {
                        if let Some(buffer) = instances.attributes.get("pass_index") {
                            let data = &attributes.data;
                            let ids = data.get(buffer).context("unknown instance ID buffer")?;
                            ensure!(
                                matches!(ids.element_type, BufferType::U32) && ids.width == 1,
                                "instance id requires scalar u32"
                            );
                            ensure!(
                                ids.count() == instance_count(instances, attributes)?,
                                "instance ID count differs from instance columns"
                            );
                            for &id in ids.words.iter() {
                                reserve(reserved, id)?;
                            }
                        }
                    }
                    _ => {}
                }
                visit(&node.children, attributes, reserved)?;
            }
            Ok(())
        }
        visit(&input.nodes, attributes, &mut reserved)?;
        Ok(Self {
            reserved,
            assigned: Default::default(),
            metadata: Default::default(),
            owners: Default::default(),
            next: MIN_OBJECT_ID,
        })
    }
    fn automatic(&mut self, node: usize, imported: Option<&(usize, String)>, nodes: &[EvalNode]) -> Result<u32> {
        let owner = (node, imported.map(|(index, _)| *index));
        if let Some(id) = self.assigned.get(&owner) {
            return Ok(*id);
        }
        while self.reserved.contains(&self.next) {
            self.next += 1;
        }
        ensure!(
            self.next <= MAX_OBJECT_ID,
            "at least {} distinct segmentation IDs requested (limit {MAX_OBJECT_ID}) at subtree {:?}{}; group repeated objects with instances or share an explicit pass_index on a parent",
            self.reserved.len() + self.assigned.len() + 1,
            nodes[node].node.name,
            imported.map_or_else(String::new, |(index, name)| format!(", imported node {name:?} (#{index})")),
        );
        let id = self.next;
        self.next += 1;
        self.assigned.insert(owner, id);
        Ok(id)
    }
    fn record(
        &mut self,
        id: u32,
        owner: usize,
        name: &str,
        imported: Option<&(usize, String)>,
        instances: Option<usize>,
    ) {
        if !self.owners.insert((id, owner, imported.map(|v| v.0))) {
            return;
        }
        let mut metadata = json!({"pass_index":id,"node_index":owner,"name":name});
        if let Some((index, name)) = imported {
            metadata["gltf_node_index"] = json!(index);
            metadata["gltf_node_name"] = json!(name);
        }
        if let Some(count) = instances {
            metadata["instance_count"] = json!(count);
        }
        if let Some(previous) = self.metadata.get_mut(&id) {
            previous
                .as_object_mut()
                .unwrap()
                .entry("owners")
                .or_insert(json!([]))
                .as_array_mut()
                .unwrap()
                .push(metadata);
        } else {
            self.metadata.insert(id, metadata);
        }
    }
    /// Resolve subtree ownership once per draw; instance lookup below is O(1).
    pub(crate) fn prepare<'a>(
        &mut self,
        node: usize,
        path: &crate::import::NodePath,
        inherited: &ImportedNode,
        nodes: &[EvalNode],
        attributes: &'a SceneBuffers,
    ) -> Result<DrawId<'a>> {
        let source = &nodes[node].node;
        if let NodeKind::Mesh {
            instances: Some(instances),
            ..
        } = &source.kind
        {
            if let Some(buffer) = instances.attributes.get("pass_index") {
                let ids = &attributes
                    .data
                    .get(buffer)
                    .context("unknown instance ID buffer")?
                    .words;
                let mut counts = std::collections::BTreeMap::new();
                for &id in ids.iter() {
                    *counts.entry(id).or_insert(0usize) += 1;
                }
                for (id, count) in counts {
                    self.record(id, node, &nodes[node].node.name, None, Some(count));
                }
                return Ok(DrawId {
                    base: None,
                    instances: Some(ids),
                });
            }
        }
        let mut explicit = None;
        let mut owner = node;
        let mut imported = None;
        let mut current = Some(node);
        while let Some(index) = current {
            if let Some(id) = nodes[index].node.pass_index {
                explicit = Some(u32::from(id));
                owner = index;
                break;
            }
            current = nodes[index].parent;
        }
        if let Some((id, set_by)) = &inherited.id {
            explicit = Some(*id);
            owner = node;
            imported = set_by.last().cloned();
        }
        let id = if let Some(id) = explicit {
            id
        } else {
            if matches!(source.kind, NodeKind::Asset { .. }) {
                imported = path.last().cloned();
            }
            self.automatic(owner, imported.as_ref(), nodes)?
        };
        self.record(id, owner, &nodes[owner].node.name, imported.as_ref(), None);
        Ok(DrawId {
            base: Some(id),
            instances: None,
        })
    }
    pub(crate) fn metadata(self) -> Vec<serde_json::Value> {
        self.metadata.into_values().collect()
    }
}

#[cfg(test)]
#[path = "buffers_segmentation_tests.rs"]
mod segmentation_tests;

pub(crate) fn deformation(
    r: &Renderer,
    attributes: &SceneBuffers,
    source: &::vork_scene::v2::Geometry,
    skin_definition: Option<&::vork_scene::v2::Skin>,
    geometry: &crate::geometry::Geometry,
    binding: std::sync::Arc<crate::geometry::NativeDeform>,
) -> Result<Option<Deform>> {
    use ::vork_scene::v2::BufferType;
    if skin_definition.is_none() && source.morphs.is_empty() {
        return Ok(None);
    }
    let count = geometry.refinement.as_ref().map_or_else(|| if geometry.vertex_ids.is_empty() {geometry.vertices.len()} else {attributes.data[&source.attributes["POSITION"]].count()}, |r|r.positions.len());
    let joint_count = skin_definition.map_or(1, |skin| skin.joints.len());
    let influences: Vec<Influence> = if skin_definition.is_some() {
        let joints = &attributes.data[source
            .attributes
            .get("JOINTS_0")
            .context("skin requires JOINTS_0 attribute")?];
        let weights = &attributes.data[source
            .attributes
            .get("WEIGHTS_0")
            .context("skin requires WEIGHTS_0 attribute")?];
        ensure!(joints.count() == count, "JOINTS_0 requires matching uvec4");
        ensure!(weights.count() == count, "WEIGHTS_0 requires matching vec4");
        joints
            .words
            .chunks_exact(4)
            .zip(weights.floats::<4>()?)
            .map(|(joints, weights)| Influence {
                JOINTS_0: joints.try_into().unwrap(),
                WEIGHTS_0: weights,
            })
            .collect()
    } else {
        vec![
            Influence {
                JOINTS_0: [0; 4],
                WEIGHTS_0: [1., 0., 0., 0.]
            };
            count
        ]
    };
    let mut morphs = Vec::new();
    for morph in source.morphs.values() {
        let positions = &attributes.data[&morph.POSITION];
        ensure!(
            matches!(positions.element_type, BufferType::Vec3) && positions.count() == count,
            "morph positions require matching vec3"
        );
        let normals = if let Some(name) = &morph.NORMAL {
            let normals = &attributes.data[name];
            ensure!(
                matches!(normals.element_type, BufferType::Vec3) && normals.count() == count,
                "morph normals require matching vec3"
            );
            normals.floats::<3>()?
        } else {
            vec![[0.; 3]; count]
        };
        for (position, normal) in positions.floats::<3>()?.into_iter().zip(normals) {
            morphs.extend(position);
            morphs.extend(normal);
            morphs.extend([0.; 3]);
        }
    }
    if let Some(refinement) = &geometry.refinement {
        let positions = morphs.chunks_exact(constants::MORPH_FLOATS).map(|v| [v[0],v[1],v[2]]).collect();
        let mut cpu = crate::subdivision::CpuDeform::new(std::sync::Arc::clone(refinement), influences, positions, joint_count)?;
        cpu.base = geometry.vertices.clone();
        let mut deform = crate::geometry::deformation(r, None, 0, None, &geometry.vertices,
            vec![Influence {JOINTS_0:[0;4],WEIGHTS_0:[1.,0.,0.,0.]}; geometry.vertices.len()],
            vec![0.; 3*geometry.vertices.len()*constants::MORPH_FLOATS], 1, 1, 3)?;
        deform.cpu = Some(std::sync::Arc::new(cpu));
        deform.native = Some(binding);
        return Ok(Some(deform));
    }
    // Flat corners retain their authored vertex identity. Expand the same skin
    // and morph records; subdivision above still consumes its shared cage.
    let (influences,morphs) = if geometry.vertex_ids.is_empty() {(influences,morphs)} else {
        let influences=geometry.vertex_ids.iter().map(|&id|influences[id as usize]).collect();
        let mut expanded=Vec::with_capacity(geometry.vertices.len()*source.morphs.len()*constants::MORPH_FLOATS);
        for target in 0..source.morphs.len() {for &id in &geometry.vertex_ids {
            let at=(target*count+id as usize)*constants::MORPH_FLOATS;
            expanded.extend_from_slice(&morphs[at..at+constants::MORPH_FLOATS]);
        }}
        (influences,expanded)
    };
    let mut deform = crate::geometry::deformation(
        r,
        None,
        0,
        None,
        &geometry.vertices,
        influences,
        morphs,
        joint_count,
        1,
        source.morphs.len(),
    )?;
    deform.native = Some(binding);
    Ok(Some(deform))
}

pub(crate) fn native_binding(
    scene: &::vork_scene::v2::Scene,
    nodes: &[EvalNode],
    node_names: &std::collections::HashMap<String, usize>,
    mesh: usize,
    attributes: &SceneBuffers,
) -> Result<std::sync::Arc<crate::geometry::NativeDeform>> {
    use ::vork_scene::v2::BufferType;
    let source = &nodes[mesh].node;
    let NodeKind::Mesh {
        geometry,
        skin,
        morph_weights,
        ..
    } = &source.kind
    else {
        bail!("deformation source is not a mesh")
    };
    let geometry = &scene.geometry[geometry];
    ensure!(
        morph_weights
            .keys()
            .all(|name| geometry.morphs.contains_key(name)),
        "unknown morph weight on mesh {:?}",
        source.name
    );
    let joints = if let Some(skin) = skin {
        let inverse = &attributes.data[&skin.inverse_bind_matrices];
        ensure!(
            matches!(inverse.element_type, BufferType::Mat4)
                && inverse.count() == skin.joints.len(),
            "inverse-bind count must match joints"
        );
        skin.joints
            .iter()
            .zip(inverse.floats::<16>()?)
            .map(|(name, inverse)| {
                let joint = *node_names.get(name).with_context(|| {
                    format!("skin joint {name:?} must name exactly one installed node")
                })?;
                let inverse = Mat4::from_cols_array(&inverse);
                ensure!(
                    inverse.is_finite() && inverse.determinant() != 0.,
                    "inverse-bind matrix must be finite and invertible"
                );
                Ok((joint, inverse))
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        vec![(mesh, Mat4::IDENTITY)]
    };
    Ok(std::sync::Arc::new(crate::geometry::NativeDeform {
        mesh,
        joints: std::sync::Arc::new(joints),
        morphs: std::sync::Arc::new(geometry.morphs.keys().cloned().collect()),
    }))
}

/// The same local node masks feed install values and slot-local sampled values.
pub(crate) fn node_visibility_mask<N>(nodes: &N, node: usize) -> u32
where
    N: std::ops::Index<usize, Output = EvalNode> + ?Sized,
{
    let mut mask = constants::RAY_VISIBILITY_ALL;
    let mut current = Some(node);
    while let Some(index) = current {
        mask &= lights::object_visibility_mask(&nodes[index].node.visibility);
        current = nodes[index].parent;
    }
    mask
}

/// Geometry inherits collapsed scale; analytic lights only inherit visibility.
pub(crate) fn node_collapsed<N: std::ops::Index<usize, Output = EvalNode> + ?Sized>(nodes: &N, node: usize) -> bool {
    let mut current = Some(node);
    while let Some(index) = current {
        if nodes[index].node.transform.scale.contains(&0.) {return true;}
        current = nodes[index].parent;
    }
    false
}

/// Install-time bindings into persistent compute storage. Decode remains shared
/// with geometry, skin and tracks; no second CPU copy/cache is retained.
pub(crate) struct ProgramBuffers {
    pub storage: Vec<wgpu::Buffer>,
    pub initial_identity: std::collections::BTreeMap<String, blake3::Hash>,
    pub bindings: std::collections::BTreeMap<String, AttributeBinding>,
}
#[derive(Clone)]
pub(crate) struct AttributeBinding {
    pub count: u32,
    pub width: u32,
    pub spans: Vec<AttributeSpan>,
}
#[derive(Clone, Debug)]
pub(crate) struct AttributeSpan {
    pub page: u32,
    pub offset: u32,
    pub first: u32,
    pub count: u32,
}
fn seed_column_placement(sizes: &[u64], limit: u64) -> Result<Vec<(usize, u64)>> {
    use crate::buffers_storage_planner::{Column, place, MAX_STORAGE_PLAN_BACKTRACK_ATTEMPTS};
    let columns: Vec<_> = sizes.iter().map(|&size| Column {
        class: 0, size, alignment: 1, current: Vec::new(), previous: Vec::new(),
    }).collect();
    place(&columns, &[], limit, MAX_STORAGE_PLAN_BACKTRACK_ATTEMPTS)
        .map_err(|error| anyhow::anyhow!("simulation seed placement: {error:?}"))
}

#[cfg(test)]
#[path = "buffers_grow_tests.rs"]
mod grow_tests;

impl ProgramBuffers {
    #[cfg(test)]
    pub fn install(r: &Renderer, scene: &Scene, decoded: &SceneBuffers) -> Result<Self> {
        Self::install_with_page_limit(r, scene, decoded, constants::SCENE_BUFFER_PAGE_BYTES)
    }
    #[cfg(test)]
    pub(crate) fn install_with_page_limit(r: &Renderer, scene: &Scene, decoded: &SceneBuffers, page_bytes: usize) -> Result<Self> {
        Self::install_with_page_limit_and_features(r, scene, decoded, page_bytes, r.device.features())
    }

    #[cfg(test)]
    pub(crate) fn install_with_page_limit_and_features(
        r: &Renderer,
        scene: &Scene,
        decoded: &SceneBuffers,
        page_bytes: usize,
        features: wgpu::Features,
    ) -> Result<Self> {
        let seed = Self::prepare_seed(r, scene, decoded, page_bytes, features)?;
        let pages = seed.reserve(r)?;
        Ok(seed.install(pages))
    }

    pub(crate) fn seed(r: &Renderer, scene: &Scene, decoded: &SceneBuffers) -> Result<SeedBuffers> {
        // Keep simulation static columns on one page up to 1 GiB (clamped by
        // device binding limits) so scaling from 100 to 1M bodies preserves the
        // same page count and avoids cold shader recompilation. Large pages
        // stream through the renderer's bounded staging ring in storage_upload.
        let page_bytes = if scene.simulation.is_some() {
            1024 * 1024 * 1024
        } else {
            constants::SCENE_BUFFER_PAGE_BYTES
        };
        Self::prepare_seed(r, scene, decoded, page_bytes, r.device.features())
    }

    pub(crate) fn prepare_seed(
        r: &Renderer, scene: &Scene, decoded: &SceneBuffers, page_bytes: usize, features: wgpu::Features,
    ) -> Result<SeedBuffers> {
        let mut names: std::collections::BTreeSet<String> = scene
            .compute_materials()
            .flat_map(|(_, m, _)| m.buffer_inputs().map(|(_, name)| name.clone()))
            .collect();
        names.extend(scene.buffers.iter().filter(|(_,b)|b.dims.is_some()).map(|(n,_)|n.clone()));
        names.extend(scene.simulation.iter().flat_map(|s| s.state.iter().cloned()));
        // Status is a retained consumer even when no compute program writes it.
        names.extend(scene.geometry.values().filter_map(|g|g.status.as_ref()).map(|s|s.buffer.clone()));
        for g in scene.geometry.values().filter(|g| crate::computed_geometry::dynamic(scene,g)) {
            names.extend(g.buffer_dependencies().cloned());
        }
        fn instances(scene: &Scene, nodes: &[Node], names: &mut std::collections::BTreeSet<String>) {
            for node in nodes {
                if let NodeKind::Mesh {
                    instances: Some(inst),
                    ..
                } = &node.kind
                {
                    if inst.take.is_some()
                        || crate::compute::places_instances(scene, node)
                        || inst.take_columns().any(|(_, name)| scene.writes_buffer(name))
                    {
                        names.extend(
                            inst.ids
                                .iter()
                                .chain(inst.attributes.values())
                                .chain(inst.count.iter())
                                .cloned(),
                        );
                    }
                }
                instances(scene, &node.children, names);
            }
        }
        instances(scene, &scene.nodes, &mut names);
        let separate_state = scene.frame_reads_simulation();
        // A frame pass may bind state for reads and its own output for writes.
        // Keep them on separate GPU pages so state is read-only even on a mixed dispatch.
        let mut names: Vec<_> = names.into_iter().collect();
        // A storage binding has one atomic element type. Isolate scalar float pages
        // so a native atomic add and integer operations never alias that binding.
        let floats = features.contains(wgpu::Features::SHADER_FLOAT32_ATOMIC);
        // Growable columns in one declaration have the same scale factor.
        let binding_words = (r.device.limits().max_storage_buffer_binding_size as usize / 4)
            .min((r.device.limits().max_buffer_size / 4).min(u64::from(u32::MAX)) as usize);
        let mut owners = std::collections::BTreeMap::new();
        if let Some(sim) = &scene.simulation {
            for (owner, grow) in sim.repeats.iter().filter_map(|r| r.grow.as_ref()).enumerate() {
                let largest = grow.buffers.iter().map(|name| decoded.data[name].words.len())
                    .max().context("empty grow buffers")?;
                ensure!(largest <= binding_words, crate::gpu_memory::device_limit(
                    format_args!("simulation growth for {}",grow.count), format_args!("{largest} words in one column"),
                    format_args!("{binding_words} words per storage binding"), "reduce the initial growth column size"));
                for (ordinal, name) in grow.buffers.iter().enumerate() {
                    owners.insert(name.as_str(), (owner, ordinal));
                }
            }
        }
        let page_class = |name: &str| (
            owners.get(name).map(|&(owner, _)| owner),
            separate_state && scene.is_simulation_state(name),
            floats && scene.buffers[name].element_type == vork_scene::v2::BufferType::F32,
        );
        names.sort_by_key(|name| (page_class(name), owners.get(name.as_str()).map(|&(_, ordinal)| ordinal)));
        let limit = binding_words.min(page_bytes / 4);
        let mut pages: Vec<Vec<u32>> = vec![vec![]];
        let mut bindings = std::collections::BTreeMap::new();
        let mut initial_identity = std::collections::BTreeMap::new();
        let callback_inputs: std::collections::BTreeSet<_> = scene.compute_materials()
            .filter(|(_, _, program)| program.sim_callback.is_some())
            .flat_map(|(_, material, _)| material.buffer_inputs().filter_map(move |(_, name)| {
                (!scene.compute_binding_writable(&material.program, name)).then_some(name.as_str())
            })).collect();
        let mut previous_class = None;
        let mut grow_slots = std::collections::BTreeMap::new();
        for group in names.chunk_by_mut(|a, b| page_class(a) == page_class(b)) {
            if page_class(&group[0]).0.is_none() { continue; }
            let sizes: Vec<_> = group.iter().map(|name| decoded.data[name].words.len() as u64).collect();
            for (name, placement) in group.iter().zip(seed_column_placement(&sizes, binding_words as u64)?) {
                grow_slots.insert(name.clone(), placement);
            }
            group.sort_by_key(|name| grow_slots[name]);
        }
        let mut first_page = 0;
        for name in names {
            let data = &decoded.data[&name];
            let class = page_class(&name);
            if previous_class.replace(class) != Some(class) {
                if !pages.last().unwrap().is_empty() { pages.push(Vec::new()); }
                first_page = pages.len() - 1;
            }
            if scene.is_simulation_state(&name) || callback_inputs.contains(name.as_str()) {
                initial_identity.insert(name.clone(), decoded_identity(data)?);
            }
            let limit = class.0.map_or(limit, |_| binding_words);
            ensure!(data.width <= limit, crate::gpu_memory::device_limit(format_args!("compute buffer {name} element"), format_args!("{} words",data.width), format_args!("{limit} words"), "reduce the compute element width"));
            let mut spans = Vec::new();
            let mut first = 0;
            while first < data.count() {
                let page = if let Some(&(slot, _)) = grow_slots.get(&name) {
                    let page = first_page + slot;
                    if pages.len() <= page { pages.resize_with(page + 1, Vec::new); }
                    page
                } else {
                    pages.len() - 1
                };
                let count = ((limit - pages[page].len()) / data.width).min(data.count() - first);
                if count == 0 {
                    pages.push(vec![]);
                    continue;
                }
                spans.push(AttributeSpan {
                    page: u32::try_from(page)?,
                    offset: u32::try_from(pages[page].len())?,
                    first: u32::try_from(first)?,
                    count: u32::try_from(count)?,
                });
                pages[page].extend_from_slice(
                    &data.words[first * data.width..(first + count) * data.width],
                );
                first += count;
            }
            bindings.insert(
                name,
                AttributeBinding {
                    count: u32::try_from(data.count())?,
                    width: u32::try_from(data.width)?,
                    spans,
                },
            );
        }
        // Rows a simulation samples through a named collider join its lineage too.
        if scene.simulation.is_some() {
            for name in crate::geometry_reference::rows(scene) {
                if let (false, Some(data)) = (initial_identity.contains_key(&name), decoded.data.get(&name)) {
                    initial_identity.insert(name, decoded_identity(data)?);
                }
            }
        }
        Ok(SeedBuffers {
            declarations: Self { storage: Vec::new(), bindings, initial_identity },
            pages,
        })
    }
}

fn decoded_identity(data: &AttributeData) -> Result<blake3::Hash> {
    let mut identity = blake3::Hasher::new();
    identity.update(&serde_json::to_vec(&data.element_type)?);
    identity.update(&(data.words.len() as u64).to_le_bytes());
    identity.update(bytemuck::cast_slice(&data.words));
    Ok(identity.finalize())
}

pub(crate) struct SeedBuffers {
    pub declarations: ProgramBuffers,
    pages: Vec<Vec<u32>>,
}

impl SeedBuffers {
    pub(crate) fn repack(&mut self, names: &[&str], placements: &[(usize, u64)]) -> Result<()> {
        // Fixed pages precede the grow classes and keep their addresses.
        let first = names.iter().filter_map(|name| self.declarations.bindings[*name].spans.first())
            .map(|span| span.page as usize).min().context("empty growable seed")?;
        let original = self.pages.split_off(first);
        for (&name, &(slot, offset)) in names.iter().zip(placements) {
            let binding = self.declarations.bindings.get_mut(name).unwrap();
            let [span] = binding.spans.as_mut_slice() else { anyhow::bail!("expected a contiguous grow column for {name}") };
            let page = first + slot;
            if page >= self.pages.len() { self.pages.resize_with(page + 1, Vec::new); }
            let size = (u64::from(span.count) * u64::from(binding.width)) as usize;
            let start = offset as usize;
            let end = start + size;
            let target = &mut self.pages[page];
            target.resize(target.len().max(end), 0);
            let old = span.offset as usize;
            target[start..end].copy_from_slice(&original[span.page as usize - first][old..old + size]);
            span.page = page.try_into()?;
            span.offset = offset.try_into()?;
        }
        Ok(())
    }

    pub(crate) fn storage_bytes(&self) -> Result<u64> {
        self.pages.iter().try_fold(0u64, |bytes, page| {
            bytes.checked_add(page.len().max(1) as u64 * 4)
        }).context("simulation seed page size overflow")
    }

    pub fn reserve(&self, r: &Renderer) -> Result<Vec<wgpu::Buffer>> {
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        self.pages
            .iter()
            .map(|words| {
                let bytes: &[u8] = if words.is_empty() {
                    &[0; 4]
                } else {
                    bytemuck::cast_slice(words)
                };
                crate::compute::storage_upload(
                    &r.device,
                    "persistent scene buffer page",
                    bytes,
                    usage,
                )
            })
            .collect()
    }

    pub fn install(mut self, pages: Vec<wgpu::Buffer>) -> ProgramBuffers {
        self.declarations.storage = pages;
        self.declarations
    }
}

#[cfg(test)]
#[path = "buffers_admission_tests.rs"]
mod admission_tests;

#[cfg(test)]
#[path = "buffers_instance_trs_tests.rs"]
mod instance_trs_tests;

/// Object matte flags inherit down authored groups and imported asset roots.
pub(crate) fn node_matte_flags<N: std::ops::Index<usize, Output = EvalNode> + ?Sized>(nodes:&N,node:usize)->u32 {
    let mut flags=0;
    for index in std::iter::successors(Some(node),|&i|nodes[i].parent) {
        if nodes[index].node.is_holdout {flags|=vork_slang::registry::OBJECT_HOLDOUT;}
        if nodes[index].node.is_shadow_catcher {flags|=vork_slang::registry::OBJECT_CATCHER;}
    }
    flags
}


#[cfg(test)]
#[path = "buffers_flat_normal_tests.rs"]
mod flat_normal_tests;

#[cfg(test)]
#[path = "buffers_seed_upload_tests.rs"]
mod seed_upload_tests;
