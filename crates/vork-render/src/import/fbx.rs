//! Lower ufbx's evaluated rest scene into the document consumed by asset installation.
mod deform;
mod shading;
use anyhow::{Context, Result, ensure};
use glam::{DMat4, DVec3};
use serde_json::{Value, json};
pub(crate) use shading::bind_surface;
use shading::{Textures, shading};
use std::{collections::{HashMap, HashSet}, path::Path};
use vork_limits::host::{Budget, Phase, Reservation};

/// Base per-allocator limit for loading small FBX files; larger files scale
/// with input size up to half of the available host budget.
const LOAD_MEMORY_FLOOR: usize = 256 << 20;
const LOAD_MEMORY_SCALE: usize = 64;
/// Per-allocator cap for FBX smooth-mesh subdivision and animation baking,
/// bounded further by half of the available host budget.
const SUBDIVIDE_MEMORY_LIMIT: usize = 256 << 20;

fn allocator_opts(memory_limit: usize) -> ufbx::AllocatorOpts {
    debug_assert!(memory_limit > 0, "ufbx treats a zero memory_limit as SIZE_MAX");
    ufbx::AllocatorOpts {
        memory_limit: memory_limit.max(1),
        ..Default::default()
    }
}

fn half_host_budget(host_budget: u64) -> usize {
    usize::try_from(host_budget / 2).unwrap_or(usize::MAX)
}

fn load_memory_limit(input_bytes: usize, host_budget: u64) -> Option<usize> {
    let half = half_host_budget(host_budget);
    (half > 0).then(|| half.min(input_bytes.saturating_mul(LOAD_MEMORY_SCALE).max(LOAD_MEMORY_FLOOR)))
}

fn subdivide_budget_bytes(host_budget: u64) -> usize {
    SUBDIVIDE_MEMORY_LIMIT.min(half_host_budget(host_budget))
}

/// Exact lower bounds on `ufbx::subdivide_mesh` temp and result allocations
/// from topological quad growth alone, before invoking `ufbx`.
fn subdivide_floor(mesh: &ufbx::Mesh, levels: u32) -> Result<(usize, usize), String> {
    let growth = levels
        .checked_sub(1)
        .and_then(|exp| 4u64.checked_pow(exp));
    let faces = growth.and_then(|g| u64::try_from(mesh.num_indices).ok()?.checked_mul(g));
    let quad_indices = faces.and_then(|f| f.checked_mul(4));
    let tri_corners = faces.and_then(|f| f.checked_mul(6));
    let (Some(faces), Some(quad_indices), Some(tri_corners)) = (faces, quad_indices, tri_corners) else {
        return Err(format!("subdivision level {levels} exceeds the u32 mesh index limit"));
    };
    if quad_indices > u64::from(u32::MAX) || tri_corners > u64::from(u32::MAX) {
        return Err(format!("subdivision level {levels} exceeds the u32 mesh index limit"));
    }

    let uv_sets = mesh.uv_sets.iter().filter(|set| set.vertex_uv.exists).count() as u64;
    let color_sets = mesh.color_sets.iter().filter(|set| set.vertex_color.exists).count() as u64;
    let index_streams = 2u64
        .saturating_add(uv_sets)
        .saturating_add(color_sets)
        .saturating_add(u64::from(mesh.vertex_crease.exists));
    let per_face_bytes = (size_of::<ufbx::Face>() as u64)
        .saturating_add(if !mesh.material_parts.is_empty() { size_of::<u32>() as u64 } else { 0 })
        .saturating_add(if !mesh.face_material.is_empty() { size_of::<u32>() as u64 } else { 0 })
        .saturating_add(if !mesh.face_group.is_empty() { size_of::<u32>() as u64 } else { 0 })
        .saturating_add(u64::from(!mesh.face_smoothing.is_empty()))
        .saturating_add(u64::from(!mesh.face_hole.is_empty()))
        .saturating_add(if !mesh.edges.is_empty() { size_of::<ufbx::Edge>() as u64 } else { 0 });

    let result_min = faces
        .saturating_mul(per_face_bytes)
        .saturating_add(quad_indices.saturating_mul(index_streams).saturating_mul(size_of::<u32>() as u64));
    // Normal generation at the final level always allocates a full topology table in temp.
    let temp_min = quad_indices.saturating_mul(size_of::<ufbx::TopoEdge>() as u64);

    let to_usize = |bytes: u64| {
        usize::try_from(bytes)
            .map_err(|_| format!("subdivision level {levels} exceeds addressable host memory"))
    };
    Ok((to_usize(temp_min)?, to_usize(result_min)?))
}

fn subdivide_mesh<'a>(
    mesh: &ufbx::Mesh,
    budget: &'a Budget,
) -> Result<(ufbx::MeshRoot, Reservation<'a>), String> {
    if mesh.num_empty_faces > 0 || mesh.num_point_faces > 0 || mesh.num_line_faces > 0 {
        return Err("mesh contains non-polygon faces".to_owned());
    }
    let levels = mesh.subdivision_render_levels;
    let (temp_min, result_min) = subdivide_floor(mesh, levels)?;
    let available = budget.available();
    let needed = temp_min.max(result_min);
    if available == 0 || needed > available {
        return Err(format!(
            "subdivision level {levels} needs at least {needed} bytes with {available} bytes available"
        ));
    }
    let surface = ufbx::subdivide_mesh(
        mesh,
        levels as usize,
        ufbx::SubdivideOpts {
            temp_allocator: allocator_opts(available),
            result_allocator: allocator_opts(available),
            evaluate_source_vertices: !mesh.blend_deformers.is_empty() || !mesh.skin_deformers.is_empty(),
            evaluate_skin_weights: !mesh.skin_deformers.is_empty(),
            boundary: mesh.subdivision_boundary,
            uv_boundary: mesh.subdivision_uv_boundary,
            ..Default::default()
        },
    )
    .map_err(|e| {
        if e.type_ == ufbx::ErrorType::MemoryLimit {
            format!("subdivision level {levels} exceeded the {available} byte memory limit")
        } else {
            format!("{e:?}")
        }
    })?;
    let used = surface
        .subdivision_result
        .as_ref()
        .map_or(0, |result| result.result_memory_used);
    let mut phase = Phase::default();
    phase
        .array::<u8>(used)
        .and_then(|_| phase.reserve(budget, "FBX subdivision"))
        .map_err(|e| e.to_string())
        .map(|reservation| (surface, reservation))
}

pub(crate) fn is_file(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("fbx"))
}

fn source_id(element: &ufbx::Element) -> i64 {
    element
        .dom_node
        .as_ref()
        .and_then(|node| node.values.first())
        .filter(|value| value.type_ == ufbx::DomValueType::Number)
        .map_or(i64::from(element.element_id), |value| value.value_int)
}

fn segment(element: &ufbx::Element, duplicate: bool) -> String {
    super::identity::segment(&element.name, source_id(element), duplicate)
}

fn matrix(m: ufbx::Matrix) -> DMat4 {
    DMat4::from_cols_array(&[
        m.m00, m.m10, m.m20, 0., m.m01, m.m11, m.m21, 0., m.m02, m.m12, m.m22, 0., m.m03, m.m13,
        m.m23, 1.,
    ])
}

type Trs = (DVec3, glam::DQuat, DVec3);

/// A node's local relative to its emitted parent `world`, as channels, and
/// the exact local matrix when no channels reconstruct it (local shear the
/// source's inheritance mode or scale compensation leaves after the emitted
/// parent). The source's explicit channels are kept when they evaluate to the
/// same local; otherwise the canonical decomposition, odd parity on X.
fn local(node: &ufbx::Node, world: DMat4) -> (Trs, Option<DMat4>) {
    let explicit = || {
        let trs = node.local_transform;
        (
            DVec3::new(trs.scale.x, trs.scale.y, trs.scale.z),
            glam::DQuat::from_xyzw(trs.rotation.x, trs.rotation.y, trs.rotation.z, trs.rotation.w)
                .normalize(),
            DVec3::new(trs.translation.x, trs.translation.y, trs.translation.z),
        )
    };
    let exact = matrix(node.node_to_world);
    let local = if world.determinant() != 0. {
        world.inverse() * exact
    } else {
        matrix(node.node_to_parent)
    };
    if local.determinant() == 0. {
        return (explicit(), None);
    }
    let source = explicit();
    if reconstructs(source, local) {
        return (source, None);
    }
    let (s, r, t) = local.to_scale_rotation_translation();
    let canonical = (s, r.normalize(), t);
    let sheared = !reconstructs(canonical, local);
    (canonical, sheared.then_some(local))
}

/// Whether channels evaluate to `local`, each basis column and the
/// translation measured at its own scale. One tolerance from the largest
/// entry would let a joint far from its parent pass a unit linear error and
/// silently drop its scale compensation.
fn reconstructs((s, r, t): Trs, local: DMat4) -> bool {
    let rebuilt = DMat4::from_scale_rotation_translation(s, r, t);
    (0..4).all(|i| {
        let (a, b) = (rebuilt.col(i).truncate(), local.col(i).truncate());
        let length = if i == 3 { b.length().max(1.) } else { b.length() };
        (a - b).abs().max_element() <= 1e-6 * length
    })
}

fn local_trs(node: &ufbx::Node, world: DMat4) -> Trs {
    local(node, world).0
}

fn loss(file: &Path, path: &str, field: &str, result: &str) {
    crate::warnings::dropped_once(
        "fbx_import",
        json!({"file":crate::warnings::source_name(file),
        "path":path,"field":field}),
        result.to_owned(),
    );
}

use super::geometry::Geometry;

impl Geometry {
    fn mesh(
        &mut self,
        mesh: &ufbx::Mesh,
        bake: DMat4,
        materials: &[u32],
        uv_names: &[String],
        skin: Option<&ufbx::SkinDeformer>,
    ) -> Result<Option<usize>> {
        let mut primitives = Vec::new();
        let mut indices = vec![0; mesh.max_face_triangles * 3];
        let normal_matrix = bake.inverse().transpose();
        let reverse = bake.determinant() < 0.;
        for part in &mesh.material_parts {
            let mut positions = Vec::new();
            let mut normals = Vec::new();
            let mut colors = Vec::new();
            let mut tangents = Vec::new();
            let mut control_points = Vec::new();
            let mut normal_lengths = Vec::new();
            let mut uvs = vec![Vec::new(); mesh.uv_sets.len()];
            for &face in &part.face_indices {
                if mesh.face_hole.get(face as usize) == Some(&true) {
                    continue;
                }
                let count = mesh.triangulate_face(&mut indices, mesh.faces[face as usize]) as usize;
                for triangle in indices[..count * 3].chunks_exact(3) {
                    let mut corners = [triangle[0], triangle[1], triangle[2]];
                    if reverse {
                        corners.swap(1, 2);
                    }
                    for index in corners {
                        let i = index as usize;
                        if skin.is_some() || !mesh.blend_deformers.is_empty() {
                            control_points.push(mesh.vertex_indices[i]);
                        }
                        let p = mesh.vertex_position[i];
                        positions.push(
                            bake.transform_point3(DVec3::new(p.x, p.y, p.z))
                                .as_vec3()
                                .to_array(),
                        );
                        if mesh.vertex_normal.exists && normal_matrix.is_finite() {
                            let n = mesh.vertex_normal[i];
                            let transformed = normal_matrix.transform_vector3(DVec3::new(n.x, n.y, n.z));
                            if !mesh.blend_deformers.is_empty() {
                                normal_lengths.push(transformed.length());
                            }
                            normals.push(transformed.normalize_or_zero().as_vec3().to_array());
                        }
                        if mesh.vertex_color.exists {
                            let c = mesh.vertex_color[i];
                            colors.push([c.x as f32, c.y as f32, c.z as f32, c.w as f32]);
                        }
                        if mesh.vertex_tangent.exists
                            && mesh.vertex_bitangent.exists
                            && let Some(normal) = normals.last()
                        {
                            let n = glam::Vec3::from_array(*normal).as_dvec3();
                            let t = mesh.vertex_tangent[i];
                            let b = mesh.vertex_bitangent[i];
                            let t = bake.transform_vector3(DVec3::new(t.x, t.y, t.z));
                            let t = (t - n * n.dot(t)).normalize_or_zero();
                            let b = bake.transform_vector3(DVec3::new(b.x, b.y, b.z));
                            // Emitted UVs reverse V, so increasing V follows the negative bitangent.
                            let sign = if n.cross(t).dot(b) > 0. { -1. } else { 1. };
                            tangents.push([t.x as f32, t.y as f32, t.z as f32, sign]);
                        }
                        for (set, values) in mesh.uv_sets.iter().zip(&mut uvs) {
                            let uv = set.vertex_uv[i];
                            values.push([uv.x as f32, 1. - uv.y as f32]);
                        }
                    }
                }
            }
            if positions.is_empty() {
                continue;
            }
            let mut triangles = vec![0u32; positions.len()];
            let mut streams = vec![ufbx::VertexStream::new(&mut positions)];
            if !normals.is_empty() {
                streams.push(ufbx::VertexStream::new(&mut normals));
            }
            if !colors.is_empty() {
                streams.push(ufbx::VertexStream::new(&mut colors));
            }
            if !tangents.is_empty() {
                streams.push(ufbx::VertexStream::new(&mut tangents));
            }
            streams.extend(
                uvs.iter_mut()
                    .map(|uv| ufbx::VertexStream::new(uv.as_mut_slice())),
            );
            if !normal_lengths.is_empty() {
                streams.push(ufbx::VertexStream::new(&mut normal_lengths));
            }
            if !control_points.is_empty() {
                streams.push(ufbx::VertexStream::new(&mut control_points));
            }
            let index_limit = usize::try_from(crate::subdivision::host_budget()).unwrap_or(usize::MAX);
            ensure!(
                index_limit > 0,
                "index FBX mesh {}: host memory budget exhausted",
                mesh.element.name
            );
            let unique =
                ufbx::generate_indices(&mut streams, &mut triangles, allocator_opts(index_limit))
                    .map_err(|e| anyhow::anyhow!("index FBX mesh {}: {e:?}", mesh.element.name))?;
            let offset = self.bytes.len();
            for index in &triangles {
                self.bytes.extend(index.to_le_bytes());
            }
            let indices = self.accessors.len();
            self.accessors.push(json!({"bufferView":self.views.len(),"count":triangles.len(),"componentType":5125,"type":"SCALAR"}));
            self.views
                .push(json!({"buffer":0,"byteOffset":offset,"byteLength":triangles.len()*4}));
            let mut attrs = json!({"POSITION":self.attribute(&positions[..unique],"VEC3",true)});
            if !normals.is_empty() {
                attrs["NORMAL"] = json!(self.attribute(&normals[..unique], "VEC3", false));
            }
            if !colors.is_empty() {
                attrs["COLOR_0"] = json!(self.attribute(&colors[..unique], "VEC4", false));
            }
            if !tangents.is_empty() {
                attrs["TANGENT"] = json!(self.attribute(&tangents[..unique], "VEC4", false));
            }
            for (i, uv) in uvs.iter().enumerate() {
                let accessor = json!(self.attribute(&uv[..unique], "VEC2", false));
                if i == 0 {
                    attrs["TEXCOORD_0"] = accessor.clone();
                }
                if let Some(slot) = uv_names
                    .iter()
                    .position(|name| name == mesh.uv_sets[i].name.as_ref())
                {
                    attrs[format!("TEXCOORD_{}", slot + 1)] = accessor;
                }
            }
            let mut primitive = json!({"attributes":attrs,"indices":indices});
            deform::attributes(
                self,
                &mut primitive,
                mesh,
                &control_points[..control_points.len().min(unique)],
                skin,
                &normal_lengths,
                bake,
            );
            if let Some(slot) = materials.get(part.index as usize) {
                primitive["material"] = json!(slot);
            }
            primitives.push(primitive);
        }
        if primitives.is_empty() {
            return Ok(None);
        }
        self.meshes
            .push(json!({"name":mesh.element.name.as_ref(),"primitives":primitives}));
        let names: Vec<_> = mesh
            .blend_deformers
            .iter()
            .flat_map(|d| d.channels.iter())
            .flat_map(|c| {
                c.keyframes.iter().map(|k| {
                    if c.keyframes.len() == 1 {
                        c.element.name.as_ref()
                    } else {
                        k.shape.element.name.as_ref()
                    }
                })
            })
            .collect();
        if !names.is_empty() {
            self.meshes.last_mut().unwrap()["extras"] = json!({"targetNames":names});
        }
        Ok(Some(self.meshes.len() - 1))
    }
}

pub(crate) fn open(bytes: &[u8], file: &Path) -> Result<gltf::Gltf> {
    open_resolved(bytes, file, None, true)
}

fn load(bytes: &[u8], file: &Path, dependencies_only: bool, animation: bool) -> Result<ufbx::SceneRoot> {
    let limit = load_memory_limit(bytes.len(), crate::subdivision::host_budget()).ok_or_else(|| {
        anyhow::anyhow!(
            "{} /: host memory budget exhausted while loading FBX.",
            file.display()
        )
    })?;
    load_with_limit(bytes, file, dependencies_only, animation, limit)
}

fn load_with_limit(
    bytes: &[u8],
    file: &Path,
    dependencies_only: bool,
    animation: bool,
    memory_limit: usize,
) -> Result<ufbx::SceneRoot> {
    ensure!(
        memory_limit > 0,
        "{} /: host memory budget exhausted while loading FBX.",
        file.display()
    );
    ufbx::load_memory(
        bytes,
        ufbx::LoadOpts {
            temp_allocator: allocator_opts(memory_limit),
            result_allocator: allocator_opts(memory_limit),
            target_axes: ufbx::axes_right_handed_y_up(),
            target_unit_meters: 1.,
            space_conversion: ufbx::SpaceConversion::ModifyGeometry,
            handedness_conversion_axis: ufbx::MirrorAxis::X,
            file_format: ufbx::FileFormat::Fbx,
            ignore_geometry: dependencies_only,
            ignore_animation: !animation,
            retain_dom: !dependencies_only,
            generate_missing_normals: true,
            ..Default::default()
        },
    )
    .map_err(|e| {
        if e.type_ == ufbx::ErrorType::MemoryLimit {
            anyhow::anyhow!(
                "{} /: FBX load exceeded the {memory_limit} byte memory limit ({e:?}). Split or simplify the FBX asset.",
                file.display()
            )
        } else {
            anyhow::anyhow!(
                "{} /: {e:?}. Repair the file or re-export as FBX.",
                file.display()
            )
        }
    })
}

pub(crate) fn dependencies(
    bytes: &[u8],
    file: &Path,
    base: &Path,
) -> Result<Vec<std::path::PathBuf>> {
    let scene = load(bytes, file, true, false)?;
    let mut paths = std::collections::BTreeSet::new();
    for texture in scene
        .materials
        .iter()
        .flat_map(|material| material.textures.iter().map(|binding| &binding.texture))
    {
        if texture.content.is_empty()
            && let Some((name, _)) = shading::external_image(texture)
        {
            paths.insert(base.join(name));
        }
    }
    for path in &paths {
        if let Err(error) = crate::asset_revision::SourceFiles::default().source(path).open_regular()
            && error.kind() != std::io::ErrorKind::NotFound
        {
            loss(
                file,
                &path.to_string_lossy(),
                "external texture",
                &format!("Could not open this FBX texture ({error}). Restore a readable regular image file."),
            );
        }
    }
    Ok(paths.into_iter().collect())
}

pub(crate) fn open_resolved(
    bytes: &[u8],
    file: &Path,
    sources: Option<&crate::asset_revision::SourceFiles>,
    animation: bool,
) -> Result<gltf::Gltf> {
    let scene = load(bytes, file, false, animation)?;
    let mut geometry = Geometry::default();
    let mut textures = Textures::default();
    textures.sources = sources;
    let mut materials = vec![Value::Null; scene.materials.len()];
    let mut material_counts = HashMap::new();
    for m in &scene.materials {
        *material_counts.entry(m.element.name.as_ref()).or_insert(0) += 1;
    }
    let paths: Vec<_> = scene
        .materials
        .iter()
        .map(|m| {
            format!(
                "/Materials/{}",
                segment(&m.element, material_counts[m.element.name.as_ref()] > 1)
            )
        })
        .collect();
    let mut variants = HashMap::new();
    let mut nodes = Vec::new();
    let mut roots = Vec::new();
    let mut ids = HashMap::new();
    let mut bindings = Vec::new();
    let mut morph_sources = Vec::new();
    let mut cache = HashMap::new();
    let subdivide_budget = Budget::new(subdivide_budget_bytes(crate::subdivision::host_budget()));
    let mut subdivided = HashMap::new();
    let mut authored_names = None;
    let mut sheared_channels = HashMap::new();
    let mut queue = vec![(
        &*scene.root_node,
        String::new(),
        None::<usize>,
        DMat4::IDENTITY,
    )];
    while let Some((parent, path, parent_index, world)) = queue.pop() {
        let mut counts = HashMap::new();
        for child in &parent.children {
            *counts.entry(child.element.name.as_ref()).or_insert(0) += 1;
        }
        for child in &parent.children {
            let path = format!(
                "{path}/{}",
                segment(&child.element, counts[child.element.name.as_ref()] > 1)
            );
            let exact = matrix(child.node_to_world);
            let ((s, r, t), sheared) = local(child, world);
            let emitted = world * sheared.unwrap_or_else(|| DMat4::from_scale_rotation_translation(s, r, t));
            let mut node = json!({"name":path,"extras":{"source_id":source_id(&child.element)},"translation":t.to_array(),"rotation":r.to_array(),"scale":s.to_array()});
            if let Some(sheared) = sheared {
                // Carry the local exactly for geometry, skins and children.
                // Animation and rotation edits of this joint are refused or
                // reported where they would drop the shear.
                let object = node.as_object_mut().unwrap();
                for field in ["translation", "rotation", "scale"] {
                    object.remove(field);
                }
                node["matrix"] = json!(sheared.as_mat4().to_cols_array());
                sheared_channels.insert(nodes.len(), (s, r, t));
            }
            let mut attachments = Vec::new();
            for mesh in child.all_attribs.iter().filter_map(|a| ufbx::as_mesh(a)) {
                if mesh.num_line_faces + mesh.num_point_faces > 0 {
                    loss(
                        file,
                        &path,
                        "mesh faces",
                        "Omitting line and point faces. Export them as a triangle mesh.",
                    );
                }
                let mut bake = matrix(child.geometry_to_node);
                if !emitted.abs_diff_eq(exact, 1e-10) {
                    if emitted.determinant() != 0. {
                        bake = emitted.inverse() * matrix(child.geometry_to_world);
                    } else {
                        loss(
                            file,
                            &path,
                            "transform",
                            "Showing the local transform approximation under a zero-scale parent. Bake the mesh in world space to preserve its shape.",
                        );
                    }
                }
                if bake.determinant() == 0. && mesh.vertex_normal.exists {
                    loss(
                        file,
                        &path,
                        "normals",
                        "Using face normals after a zero-scale geometric transform. Apply the transform and regenerate normals in the source tool.",
                    );
                }
                let mut slots: Vec<_> =
                    child.materials.iter().map(|m| m.element.typed_id).collect();
                let available: std::collections::HashSet<_> = mesh
                    .uv_sets
                    .iter()
                    .map(|uv| uv.name.to_string())
                    .chain(mesh.vertex_uv.exists.then(String::new))
                    .collect();
                for part in mesh
                    .material_parts
                    .iter()
                    .filter(|part| part.num_triangles > 0)
                {
                    let Some(slot) = slots.get_mut(part.index as usize) else {
                        continue;
                    };
                    let source = *slot as usize;
                    let material = &scene.materials[source];
                    let mut names: Vec<_> = material
                        .textures
                        .iter()
                        .map(|binding| binding.texture.uv_set.as_ref())
                        .map(|name| if name == "default" { "" } else { name })
                        .filter(|name| available.contains(*name))
                        .collect();
                    names.sort_unstable();
                    names.dedup();
                    *slot = *variants.entry((source, names)).or_insert_with(|| {
                        textures.available = Some(available.clone());
                        textures.used_sets.clear();
                        let mut variant = shading(
                            file,
                            &path,
                            material,
                            &mut geometry,
                            &mut textures,
                            scene.settings.unit_meters,
                        );
                        variant["name"] = json!(paths[source]);
                        if materials[source].is_null() {
                            materials[source] = variant;
                            source as u32
                        } else {
                            variant["extras"]["source_slot"] = json!(source);
                            let index = materials.len() as u32;
                            materials.push(variant);
                            index
                        }
                    });
                }
                let key = (
                    mesh.element.typed_id,
                    bake.to_cols_array().map(f64::to_bits),
                    slots.clone(),
                );
                let smooth = mesh.num_triangles > 0
                    && mesh.subdivision_render_levels > 0
                    && matches!(
                        mesh.subdivision_display_mode,
                        ufbx::SubdivisionDisplayMode::Smooth
                            | ufbx::SubdivisionDisplayMode::HullAndSmooth
                    );
                let surface = if smooth {
                    let result = subdivided
                        .entry(mesh.element.typed_id)
                        .or_insert_with(|| subdivide_mesh(mesh, &subdivide_budget));
                    match result {
                        Ok((surface, _)) => &**surface,
                        Err(reason) => {
                            loss(
                                file,
                                &path,
                                "subdivision",
                                &format!(
                                    "Showing the control cage ({reason}). Apply subdivision in the source tool."
                                ),
                            );
                            mesh
                        }
                    }
                } else {
                    mesh
                };
                let skin = deform::skin(mesh, bake, file, &path);
                let index = match cache.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        *e.insert(geometry.mesh(surface, bake, &slots, &textures.uv_sets, skin)?)
                    }
                };
                if let Some(index) = index {
                    attachments.push((
                        index,
                        mesh,
                        skin.map(|skin| (skin.element.typed_id, bake)),
                        deform::weights(surface),
                    ));
                }
                if mesh.all_deformers.len() > mesh.skin_deformers.len() + mesh.blend_deformers.len()
                {
                    loss(
                        file,
                        &path,
                        "deformers",
                        "Showing rest geometry. Bake a static mesh to preserve a posed shape.",
                    );
                }
            }
            let index = nodes.len();
            let mut mesh_children = Vec::new();
            if attachments.len() > 1
                && attachments
                    .iter()
                    .all(|(_, _, skin, weights)| skin.is_none() && weights.is_empty())
            {
                let primitives: Vec<_> = attachments
                    .iter()
                    .flat_map(|(index, ..)| {
                        geometry.meshes[*index]["primitives"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .cloned()
                    })
                    .collect();
                node["mesh"] = json!(geometry.meshes.len());
                geometry
                    .meshes
                    .push(json!({"name":path,"primitives":primitives}));
            } else if !attachments.is_empty() {
                // glTF skins and morph weights belong to a node. Give additional
                // deformed meshes their own local identity transform under it.
                attachments.sort_by_key(|(_, mesh, ..)| {
                    !child
                        .mesh
                        .as_ref()
                        .is_some_and(|m| m.element.typed_id == mesh.element.typed_id)
                });
                for (offset, (mesh_index, mesh, skin, weights)) in
                    attachments.into_iter().enumerate()
                {
                    let target = index + offset;
                    let target_node = if offset == 0 {
                        &mut node
                    } else {
                        let mesh_id = source_id(&mesh.element);
                        let shared_extra = mesh.element.instances.iter().filter(|owner| {
                            owner.mesh.as_ref().is_some_and(|primary| {
                                primary.element.typed_id != mesh.element.typed_id
                            })
                        }).nth(1).is_some();
                        let (leaf, id) = if shared_extra {
                            // The owner and mesh IDs together identify a placement.
                            let mut leaf = format!("Mesh ({}, {mesh_id})", source_id(&child.element));
                            let authored_names = authored_names.get_or_insert_with(|| {
                                scene.nodes.iter().map(|n| n.element.name.as_ref())
                                    .chain(scene.meshes.iter().map(|m| m.element.name.as_ref()))
                                    .collect::<HashSet<_>>()
                            });
                            while authored_names.contains(leaf.as_str()) {
                                leaf.push('_');
                            }
                            (leaf, None)
                        } else {
                            (segment(&mesh.element, true), Some(mesh_id))
                        };
                        mesh_children.push(json!({"name":format!("{path}/{leaf}"),"extras":{"source_id":id}}));
                        mesh_children.last_mut().unwrap()
                    };
                    target_node["mesh"] = json!(mesh_index);
                    if let Some((skin, bake)) = skin {
                        bindings.push((target, skin, bake));
                    }
                    if !weights.is_empty() {
                        target_node["weights"] = json!(weights);
                        morph_sources.push((target, mesh.element.typed_id as usize));
                    }
                }
                if !mesh_children.is_empty() {
                    node["children"] =
                        json!((index + 1..=index + mesh_children.len()).collect::<Vec<_>>());
                }
            } else if matches!(
                child.attrib_type,
                ufbx::ElementType::NurbsSurface
                    | ufbx::ElementType::NurbsCurve
                    | ufbx::ElementType::LineCurve
            ) {
                loss(
                    file,
                    &path,
                    "geometry",
                    "Keeping the transform and omitting the curve or surface. Tessellate it to a mesh in the source tool.",
                );
            } else if child.camera.is_some() || child.light.is_some() {
                loss(
                    file,
                    &path,
                    "attribute",
                    "Only the transform is imported. Place a camera or light at this node.",
                );
            }
            ids.insert(child.element.typed_id, index);
            nodes.push(node);
            nodes.extend(mesh_children);
            if let Some(i) = parent_index {
                let children = &mut nodes[i]["children"];
                if children.is_null() {
                    *children = json!([]);
                }
                children.as_array_mut().unwrap().push(json!(index));
            } else {
                roots.push(index);
            }
            queue.push((child, path, Some(index), emitted));
        }
    }
    ensure!(
        !nodes.is_empty(),
        "{} /: empty FBX scene. Export a mesh or transform hierarchy.",
        file.display()
    );
    for material in &scene.materials {
        let slot = material.element.typed_id as usize;
        if materials[slot].is_null() {
            textures.available = Some(Default::default());
            textures.used_sets.clear();
            materials[slot] = shading(
                file,
                &paths[slot],
                material,
                &mut geometry,
                &mut textures,
                scene.settings.unit_meters,
            );
        }
    }
    if let Some(error) = textures.error.take() {
        return Err(error);
    }
    deform::bind(&mut geometry, &mut nodes, &scene, &ids, bindings);
    let animations = if animation { deform::animations(&mut geometry, &nodes, &scene, &ids, &morph_sources, file)? } else { Vec::new() };
    // Transform channels replace a matrix: a joint whose rest local is
    // sheared but whose transform animates plays its nearest channels, and
    // says so.
    for channel in animations.iter().filter_map(|a| a["channels"].as_array()).flatten() {
        let Some(index) = channel["target"]["node"].as_u64().map(|i| i as usize) else { continue };
        // Morph weights move vertices, never the node: the matrix stays.
        if channel["target"]["path"] == "weights" {
            continue;
        }
        if let Some((s, r, t)) = sheared_channels.remove(&index) {
            let node = nodes[index].as_object_mut().unwrap();
            node.remove("matrix");
            node.insert("translation".into(), json!(t.as_vec3().to_array()));
            node.insert("rotation".into(), json!(r.as_quat().to_array()));
            node.insert("scale".into(), json!(s.as_vec3().to_array()));
            loss(
                file,
                nodes[index]["name"].as_str().unwrap_or("/"),
                "transform",
                "Approximating an animated joint's sheared rest transform with translation, rotation and scale. Bake deformation in the source tool.",
            );
        }
    }
    let mut doc = json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":roots}],"nodes":nodes,
        "animations":animations,"skins":geometry.skins,"images":textures.images,"samplers":textures.samplers,"textures":textures.textures,"materials":materials,"meshes":geometry.meshes,"accessors":geometry.accessors,"bufferViews":geometry.views});
    if !geometry.bytes.is_empty() {
        doc["buffers"] = json!([{"byteLength":geometry.bytes.len()}]);
    }
    let document = gltf::Document::from_json(serde_json::from_value(doc)?)
        .context("lower FBX geometry for asset installation")?;
    // The lowered document meets the same rules as a glTF file.
    super::check_document(gltf::Gltf {
        document,
        blob: Some(geometry.bytes),
    })
    .context("lower FBX geometry for asset installation")
}

#[cfg(test)]
mod tests;
