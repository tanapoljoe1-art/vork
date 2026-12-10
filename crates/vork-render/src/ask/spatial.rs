use super::evaluation::{CpuScene, Pose};
use crate::{buffers, programs};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use std::borrow::Cow;
use vork_scene::{NodeKind, v2};

pub(super) type Bounds = (Vec3, Vec3);

/// What a mesh node draws, as CPU answers see it.
pub(super) enum Surface {
    /// Triangle corners, three per triangle.
    Triangles(Vec<[f32; 3]>),
    /// Corners of boxes enclosing geometry without CPU triangles, named by its kind.
    Enclosed(&'static str, Vec<[f32; 3]>),
}
impl Surface {
    fn points(self) -> Vec<[f32; 3]> {
        match self {
            Self::Triangles(points) | Self::Enclosed(_, points) => points,
        }
    }
}

pub(super) fn include(bounds: &mut Option<Bounds>, p: Vec3) -> Result<()> {
    ensure!(
        p.is_finite(),
        "ask: evaluated geometry is not finite; correct its positions or animation"
    );
    *bounds = Some(bounds.map_or((p, p), |(lo, hi)| (lo.min(p), hi.max(p))));
    Ok(())
}

/// Decode influence columns into the renderer's shared vertex-major evaluator.
fn deform(
    positions: &mut Vec<[f32; 3]>,
    sets: &[(Vec<[u32; 4]>, Vec<[f32; 4]>)],
    matrices: &[Mat4],
    morphs: &[[f32; 3]],
    weights: &[f32],
) -> Result<()> {
    ensure!(
        sets.iter()
            .all(|(j, w)| j.len() == positions.len() && w.len() == positions.len()),
        "skin attribute count differs from positions"
    );
    ensure!(
        morphs.len() == positions.len() * weights.len(),
        "morph count differs from positions"
    );
    let count = sets.len().max(1);
    let mut influences = Vec::with_capacity(positions.len() * count);
    for i in 0..positions.len() {
        if sets.is_empty() {
            influences.push(crate::animation::Influence {
                JOINTS_0: [0; 4],
                WEIGHTS_0: [1., 0., 0., 0.],
            });
        } else {
            influences.extend(sets.iter().map(|(j, w)| crate::animation::Influence {
                JOINTS_0: j[i],
                WEIGHTS_0: w[i],
            }));
        }
    }
    crate::deformation::normalize(&mut influences, positions.len(), count, matrices.len())?;
    *positions =
        crate::deformation::positions(positions, &influences, count, morphs, matrices, weights);
    Ok(())
}

type SkinColumns = Vec<(Vec<[u32; 4]>, Vec<[f32; 4]>)>;

pub(super) struct ImportedPrimitive<'a> {
    primitive: gltf::Primitive<'a>,
    pub triangles: crate::import::TrianglePositions,
    pub flat: bool,
    morphs: Vec<[f32; 3]>,
    target_count: usize,
    skin: Option<SkinColumns>,
}

impl<'a> ImportedPrimitive<'a> {
    pub fn read(primitive: gltf::Primitive<'a>, buffers: &[gltf::buffer::Data]) -> Result<Self> {
        let triangles = crate::import::TrianglePositions::read(&primitive, buffers)?;
        let reader = primitive.reader(|b| Some(&buffers[b.index()]));
        let flat = reader.read_normals().is_none();
        let targets = reader.read_morph_targets();
        let target_count = targets.len();
        let mut morphs = Vec::new();
        for (delta, _, _) in targets {
            if let Some(delta) = delta {
                ensure!(
                    delta.len() == triangles.positions.len(),
                    "morph count differs from positions"
                );
                morphs.extend(delta);
            } else {
                morphs.resize(morphs.len() + triangles.positions.len(), [0.; 3]);
            }
        }
        Ok(Self {
            primitive,
            triangles,
            flat,
            morphs,
            target_count,
            skin: None,
        })
    }

    pub fn material(&self) -> Option<usize> {
        self.primitive.material().index()
    }

    /// Skin palettes put points in asset space. Without a skin, the result is
    /// in the mesh's local space and the caller applies the placement.
    pub fn points(
        &mut self,
        buffers: &[gltf::buffer::Data],
        weights: &[f32],
        palette: Option<&[Mat4]>,
    ) -> Result<(Cow<'_, [[f32; 3]]>, &[u32])> {
        if palette.is_none() && self.target_count == 0 {
            return Ok((
                Cow::Borrowed(&self.triangles.positions),
                &self.triangles.indices,
            ));
        }
        let mut positions = self.triangles.positions.clone();
        // Missing defaults and short named tracks leave the remaining targets at zero.
        let weights: Vec<_> = (0..self.target_count)
            .map(|target| weights.get(target).copied().unwrap_or(0.))
            .collect();
        let sets = if palette.is_some() {
            if self.skin.is_none() {
                self.skin = Some(read_skin_columns(&self.primitive, buffers)?);
            }
            self.skin.as_deref().unwrap()
        } else {
            &[]
        };
        deform(
            &mut positions,
            sets,
            palette.unwrap_or(&[Mat4::IDENTITY]),
            &self.morphs,
            &weights,
        )?;
        Ok((Cow::Owned(positions), &self.triangles.indices))
    }
}

fn read_skin_columns(
    primitive: &gltf::Primitive<'_>,
    buffers: &[gltf::buffer::Data],
) -> Result<SkinColumns> {
    let count = primitive
        .attributes()
        .filter_map(|(semantic, _)| match semantic {
            gltf::Semantic::Joints(i) => Some(i + 1),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    ensure!(count > 0, "skinned mesh requires joint influences");
    let reader = primitive.reader(|b| Some(&buffers[b.index()]));
    (0..count)
        .map(|i| {
            let joints = reader
                .read_joints(i)
                .context("missing JOINTS set")?
                .into_u16()
                .map(|v| v.map(u32::from))
                .collect();
            let weights = reader
                .read_weights(i)
                .context("missing WEIGHTS set")?
                .into_f32()
                .collect();
            Ok((joints, weights))
        })
        .collect()
}

impl CpuScene {
    fn authored_buffer(&self, name: &str) -> Result<&buffers::AttributeData> {
        ensure!(
            !self.scene.writes_buffer(name),
            "not built yet: this answer needs the GPU program writing buffer {name:?}"
        );
        self.buffers
            .data
            .get(name)
            .with_context(|| format!("ask: unknown numeric buffer {name:?}"))
    }

    fn displacement(&self, name: &str) -> Result<()> {
        let material = self
            .scene
            .materials
            .get(name)
            .context("unknown mesh material")?;
        if material.implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {
            return Ok(());
        }
        let binding = programs::SurfaceSource::material(material);
        let key = binding.key();
        // Program declarations belong to the open revision and are independent of pose.
        let mut stages = self.displacement_stages.borrow_mut();
        let displaces = if let Some(&known) = stages.get(&key) {
            known
        } else {
            let compiler = binding.compiler(&self.scene, &vork_slang::Compiler::discover())?;
            let (source, origin) = binding.source(&self.scene, &self.base)?;
            let (exports, _) = compiler.stages(&programs::abi(), &source, &origin)?;
            let displaces = exports.contains("displace");
            stages.insert(key, displaces);
            displaces
        };
        ensure!(
            !displaces,
            "not built yet: this answer needs the GPU program {:?}",
            material.program
        );
        Ok(())
    }

    pub fn placements(
        &self,
        node: usize,
        pose: &Pose,
        instance: Option<usize>,
    ) -> Result<Vec<(Mat4, f32)>> {
        let (NodeKind::Mesh { instances: Some(definition), .. }
            | NodeKind::Node { instances: Some(definition) }) = &pose.nodes[node].node.kind
        else {
            ensure!(
                instance.is_none(),
                "ask: instance requires an instanced node"
            );
            return Ok(vec![(Mat4::IDENTITY, 0.)]);
        };
        for name in definition
            .attributes
            .values()
            .chain(definition.count.iter())
        {
            self.authored_buffer(name)?;
        }
        let transforms = buffers::instance_transforms(definition, &self.buffers)?;
        let count = self.live_instance_count(definition, transforms.len())?;
        if let Some(i) = instance {
            ensure!(i < count, "ask: instance is outside the live count");
        }
        let offsets = self.instance_offsets(definition)?;
        Ok(transforms
            .into_iter()
            .take(count)
            .enumerate()
            .filter(|(i, _)| instance.is_none_or(|wanted| wanted == *i))
            .map(|(i, m)| (m, offsets.as_ref().map_or(0., |v| v[i][0])))
            .collect())
    }

    fn live_instance_count(&self, definition: &vork_scene::Instances, capacity: usize) -> Result<usize> {
        let count = definition
            .count
            .as_ref()
            .map(|name| self.authored_buffer(name).map(|b| b.words[0] as usize))
            .transpose()?
            .unwrap_or(capacity);
        ensure!(
            count <= capacity,
            "ask: instance count exceeds capacity; reduce the authored count"
        );
        Ok(count)
    }

    fn instance_offsets(&self, definition: &vork_scene::Instances) -> Result<Option<Vec<[f32; 1]>>> {
        definition
            .attributes
            .get("time_offset")
            .map(|name| self.authored_buffer(name)?.floats::<1>())
            .transpose()
    }

    /// Candidate rows in their own clocks, before asking for placement data.
    pub(super) fn ray_instance_times(&self, definition: &vork_scene::Instances) -> Result<Vec<(usize, f32)>> {
        let capacity = buffers::instance_count(definition, &self.buffers)?;
        let offsets = self.instance_offsets(definition)?;
        // With shifted clocks, the capacity is enough to rule out a wholly hidden
        // mesh even if only the GPU knows its live count.
        let count = if offsets.is_some()
            && definition.count.as_ref().is_some_and(|name| self.scene.writes_buffer(name))
        {
            capacity
        } else {
            self.live_instance_count(definition, capacity)?
        };
        Ok((0..count).map(|i| (i, offsets.as_ref().map_or(0., |v| v[i][0]))).collect())
    }

    pub(super) fn ray_instance_transforms(&self, definition: &vork_scene::Instances) -> Result<buffers::InstanceTransforms<'_>> {
        if let Some(name) = &definition.count {
            self.authored_buffer(name)?;
        }
        buffers::InstanceTransforms::new(definition, |name| self.authored_buffer(name))
    }

    fn native_points(&self, node: usize, pose: &Pose, plans: &mut std::collections::HashMap<String, vork_mesh::Plan>) -> Result<Vec<[f32; 3]>> {
        Ok(self.native_surface(node, pose, plans)?.points())
    }

    /// What a mesh node draws, in its own space; nothing for other nodes.
    pub(super) fn native_surface(&self, node: usize, pose: &Pose, plans: &mut std::collections::HashMap<String, vork_mesh::Plan>) -> Result<Surface> {
        let NodeKind::Mesh {
            geometry: name,
            skin: binding,
            morph_weights,
            materials,
            ..
        } = &pose.nodes[node].node.kind
        else {
            return Ok(Surface::Triangles(Vec::new()));
        };
        for material in materials {
            self.displacement(material)?;
        }
        let source = &self.scene.geometry[name];
        if matches!(
            source.topology,
            v2::Topology::Implicit | v2::Topology::Volume
        ) {
            // These are the renderer's installed field extents, not an isosurface
            // extraction or a claim about occupied voxels.
            for buffer in source.attributes.values() {
                ensure!(
                    !self.scene.writes_buffer(buffer),
                    "not built yet: this answer needs the GPU program writing buffer {buffer:?}"
                );
            }
            let geometry = buffers::geometry_v2(&self.scene, name, &self.buffers, &[], 0, None)?;
            let kind = if matches!(source.topology, v2::Topology::Implicit) { "implicit" } else { "volume" };
            return Ok(Surface::Enclosed(kind, corners(geometry.bounds).map(|p| p.to_array()).to_vec()));
        }
        for name in source
            .attributes
            .values()
            .chain(source.indices.iter())
            .chain(source.widths.iter())
            .chain(source.count.iter())
        {
            self.authored_buffer(name)?;
        }
        if matches!(source.topology, v2::Topology::Curves) {
            self.authored_buffer(source.curve_vertex_counts.as_deref().context("missing curve counts")?)?;
            let curves = buffers::curve_geometry(source, &self.buffers)?;
            return Ok(Surface::Enclosed("curves", curves.span_bounds().flat_map(|(lo, hi)|
                corners((Vec3::from_array(lo), Vec3::from_array(hi))).map(|v| v.to_array())
            ).collect()));
        }
        if !matches!(source.topology, v2::Topology::Triangles) {
            // Widths describe diameter. Their enclosing cubes conservatively contain the
            // renderer's camera-dependent sphere tessellation without constructing it.
            let positions = self
                .authored_buffer(&source.attributes["POSITION"])?
                .floats::<3>()?;
            let widths = self
                .authored_buffer(source.widths.as_deref().context("missing widths")?)?
                .floats::<1>()?;
            ensure!(
                positions.len() == widths.len(),
                "width count differs from positions"
            );
            let count = source
                .count
                .as_ref()
                .map(|n| self.authored_buffer(n).map(|b| b.words[0] as usize))
                .transpose()?
                .unwrap_or(positions.len());
            ensure!(count <= positions.len(), "point count exceeds capacity");
            return Ok(Surface::Enclosed("points", positions
                .into_iter()
                .zip(widths)
                .take(count)
                .flat_map(|(p, w)| {
                    let p = Vec3::from_array(p);
                    corners((p - Vec3::splat(w[0] * 0.5), p + Vec3::splat(w[0] * 0.5)))
                        .map(|v| v.to_array())
                })
                .collect()));
        }
        let mut positions = self
            .authored_buffer(&source.attributes["POSITION"])?
            .floats::<3>()?;
        let mut indices = source
            .indices
            .as_ref()
            .map(|n| self.authored_buffer(n).map(|b| b.words.to_vec()))
            .transpose()?
            .unwrap_or_else(|| (0..positions.len() as u32).collect());
        // Renderer installation triangulates the rest cage before deformation.
        if !source
            .subdivision
            .as_ref()
            .is_some_and(|s| s.render_levels > 0)
        {
            if let Some(faces) = &source.face_vertex_counts {
                indices = crate::polygon::triangulate(&positions, &indices, faces)?;
            }
        }
        let mut morphs = Vec::new();
        let mut weights = Vec::new();
        for (name, morph) in &source.morphs {
            let delta = self.authored_buffer(&morph.POSITION)?.floats::<3>()?;
            ensure!(
                delta.len() == positions.len(),
                "morph count differs from positions"
            );
            morphs.extend(delta);
            weights.push(morph_weights.get(name).copied().unwrap_or(0.));
        }
        if binding.is_some() {
            self.authored_buffer(&binding.as_ref().unwrap().inverse_bind_matrices)?;
            let names = self
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| !n.node.name.is_empty())
                .map(|(i, n)| (n.node.name.clone(), i))
                .collect();
            let binding =
                buffers::native_binding(&self.scene, &self.nodes, &names, node, &self.buffers)?;
            let (matrices, _) = binding.palette(&pose.worlds, morph_weights);
            let joints = self.authored_buffer(
                source
                    .attributes
                    .get("JOINTS_0")
                    .context("skin requires JOINTS_0")?,
            )?;
            let skin_weights = self
                .authored_buffer(
                    source
                        .attributes
                        .get("WEIGHTS_0")
                        .context("skin requires WEIGHTS_0")?,
                )?
                .floats::<4>()?;
            let joints = joints
                .words
                .chunks_exact(4)
                .map(|j| j.try_into().unwrap())
                .collect();
            deform(
                &mut positions,
                &[(joints, skin_weights)],
                &matrices,
                &morphs,
                &weights,
            )?;
        } else if !morphs.is_empty() {
            deform(&mut positions, &[], &[Mat4::IDENTITY], &morphs, &weights)?;
        }
        if source.subdivision.as_ref().is_some_and(|s| s.render_levels > 0) {
            let plan = match plans.entry(name.clone()) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    #[cfg(test)]
                    CAGE_BUILDS.set(CAGE_BUILDS.get() + 1);
                    let rest = buffers::geometry_v2(&self.scene, name, &self.buffers, &[], 0, None)?;
                    let room = vork_limits::host::Budget::new(
                        usize::try_from(crate::subdivision::host_budget()).unwrap_or(usize::MAX),
                    );
                    let admission = crate::subdivision::plan_admission(&room);
                    let (plan, _) = crate::subdivision::control_plan(&self.buffers, source, &rest, &indices, &admission)?;
                    entry.insert(plan)
                }
            };
            positions = plan.evaluate(&positions);
            indices.clone_from(&plan.indices);
        }
        ensure!(
            indices.len() % 3 == 0 && indices.iter().all(|&i| (i as usize) < positions.len()),
            "invalid triangle indices"
        );
        Ok(Surface::Triangles(indices.into_iter().map(|i| positions[i as usize]).collect()))
    }

    fn imported_points(&self, asset: usize, local: usize, pose: &Pose) -> Result<Vec<[f32; 3]>> {
        if self.imports[asset].document.nodes().nth(local).context("unknown imported node")?.mesh().is_none() {
            return Ok(Vec::new());
        }
        self.imported_triangles(asset, local, &self.asset_pose(asset, pose))
    }

    /// An asset's own nodes, sampled with the scene pose.
    pub(super) fn asset_pose(&self, asset: usize, pose: &Pose) -> std::sync::Arc<crate::animation::Pose> {
        self.assets[asset].scene_pose(&pose.samples, &self.animation, &pose.worlds, &pose.nodes[self.assets[asset].owner].node)
    }

    /// Triangle corners of an imported node's mesh, in its asset's space.
    pub(super) fn imported_triangles(&self, asset: usize, local: usize, sampled: &crate::animation::Pose) -> Result<Vec<[f32; 3]>> {
        let imported = &self.imports[asset];
        let source = imported
            .document
            .nodes()
            .nth(local)
            .context("unknown imported node")?;
        let Some(mesh) = source.mesh() else {
            return Ok(Vec::new());
        };
        let palette = source
            .skin()
            .map(|skin| self.assets[asset].matrices(sampled, local, Some(skin.index())));
        let transform = if palette.is_some() {
            Mat4::IDENTITY
        } else {
            sampled.worlds[local]
        };
        let mut result = Vec::new();
        for primitive in mesh.primitives().filter(crate::import::is_triangle_primitive) {
            if let Some(name) = imported.material_slots.on_node(local, primitive.material().index()) {
                self.displacement(name)?;
            }
            let mut primitive = ImportedPrimitive::read(primitive, &imported.buffers)?;
            let (points, indices) = primitive.points(
                &imported.buffers,
                &sampled.weights[local],
                palette.as_deref(),
            )?;
            result.extend(indices.iter().map(|&index| {
                transform
                    .transform_point3(Vec3::from(points[index as usize]))
                    .to_array()
            }));
        }
        Ok(result)
    }

    /// A Gaussian capture asset's installed support bounds, including its tails, in its node's space.
    pub(super) fn splat_bounds(&self, node: usize) -> Result<Option<Bounds>> {
        let NodeKind::Asset {file, materials, ..} = &self.nodes[node].node.kind else { return Ok(None) };
        if !crate::splats::is_file(file) {
            return Ok(None);
        }
        for material in materials.values() { self.displacement(material)?; }
        let cloud=crate::splats::read(&self.base.join(file),u64::MAX)?;
        let mut local=None;
        for point in 0..cloud.metadata.count as usize {
            let (lo,hi)=cloud.shape(point).bounds(3.)?;
            include(&mut local,lo)?;include(&mut local,hi)?;
        }
        Ok(local)
    }

    pub(super) fn for_subtree_placement(
        &self,
        node: usize,
        pose: &Pose,
        instance: Option<usize>,
        mut visit: impl FnMut(Mat4, Option<usize>) -> Result<()>,
    ) -> Result<()> {
        let Some((frame, relative, definition)) = buffers::subtree_placement(&self.nodes, node) else {
            return visit(pose.worlds[node], None);
        };
        let count = buffers::instance_count(definition, &self.buffers)?;
        let transforms = self.ray_instance_transforms(definition)?;
        let range = if let Some(i) = instance {
            ensure!(i < count, "node {:?}: instance {i} is outside {count} placements", self.nodes[frame].node.name);
            i..i + 1
        } else {
            0..count
        };
        for i in range {
            let world = pose.worlds[frame] * transforms.at(i)? * relative;
            if world.as_dmat4().determinant() != 0. {
                visit(world, Some(i))?;
            }
        }
        Ok(())
    }

    pub fn bounds(
        &self,
        root: usize,
        pose: &Pose,
        request: &vork_time::Request,
        instance: Option<usize>,
    ) -> Result<Option<Bounds>> {
        let subtree = matches!(self.nodes[root].node.kind, NodeKind::Node { instances: Some(_) });
        if let (Some(index), NodeKind::Node { instances: Some(definition) }) = (instance, &self.nodes[root].node.kind) {
            let count = self.live_instance_count(definition, buffers::instance_count(definition, &self.buffers)?)?;
            ensure!(index < count, "ask: instance is outside the live count");
        } else if instance.is_some() {
            self.placements(root, pose, instance)?;
        }
        let group_instance = instance.filter(|_| subtree);
        let mut plans = std::collections::HashMap::new();
        let mut bounds = None;
        for node in 0..self.nodes.len() {
            if !self.under(node, root) {
                continue;
            }
            if let Some((asset, local, owner, _)) = self.nodes[node].embedded {
                let points = self.imported_points(asset, local, pose)?;
                self.for_subtree_placement(owner, pose, group_instance, |world, _| {
                    for &p in &points {
                        include(&mut bounds, world.transform_point3(Vec3::from_array(p)))?;
                    }
                    Ok(())
                })?;
            } else if let Some(local) = self.splat_bounds(node)? {
                // Object transforms act on the same domain used by rendering.
                self.for_subtree_placement(node, pose, group_instance, |world, _| {
                    for point in corners(local) {
                        include(&mut bounds, world.transform_point3(point))?;
                    }
                    Ok(())
                })?;
            } else if matches!(self.nodes[node].node.kind, NodeKind::Mesh { .. }) {
                let mut placements = self.placements(node, pose, if node == root { instance } else { None })?;
                placements.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
                for group in placements.chunk_by(|a, b| a.1 == b.1) {
                    let offset = group[0].1;
                    let shifted;
                    let pose = if offset == 0. {
                        pose
                    } else {
                        shifted = self.sample_offset(request, offset)?;
                        &shifted
                    };
                    let points = self.native_points(node, pose, &mut plans)?;
                    for &(local, _) in group {
                        self.for_subtree_placement(node, pose, group_instance, |world, _| {
                            let matrix = world * local;
                            for &p in &points {
                                include(&mut bounds, matrix.transform_point3(Vec3::from_array(p)))?;
                            }
                            Ok(())
                        })?;
                    }
                }
            }
        }
        Ok(bounds)
    }

    fn camera_index(&self, pose: &Pose, name: Option<&str>, caller: &str) -> Result<usize> {
        Ok(if let Some(name) = name.or(pose.render.camera.as_deref()) {
            self.node(name)?
        } else {
            let authored: Vec<_> = pose
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| {
                    n.embedded.is_none() && matches!(n.node.kind, NodeKind::Camera { .. })
                })
                .map(|(i, _)| i)
                .collect();
            ensure!(
                authored.len() <= 1,
                if caller == "screen" {
                    "ask: select a camera with render.camera or camera"
                } else {
                    "ask: select a camera with render.camera"
                }
            );
            authored
                .first()
                .copied()
                .or_else(|| {
                    pose.nodes
                        .iter()
                        .position(|n| matches!(n.node.kind, NodeKind::Camera { .. }))
                })
                .with_context(|| format!("ask: {caller} requires a camera"))?
        })
    }

    fn active_camera(&self, pose: &Pose) -> Result<usize> {
        let index = self.camera_index(pose, None, "view")?;
        ensure!(
            matches!(pose.nodes[index].node.kind, NodeKind::Camera { .. }),
            "ask: selected node must be a camera"
        );
        ensure!(
            !self.animation.absent(&pose.samples, index),
            "ask: camera {:?} is absent (active)",
            pose.nodes[index].node.name
        );
        Ok(index)
    }

    pub fn camera_target(&self, pose: &Pose) -> Result<serde_json::Value> {
        let index = self.active_camera(pose)?;
        let target = self.targets.target_world(
            index,
            &pose.worlds,
            &pose.nodes[index].node,
            |target| self.animation.absent(&pose.samples, target),
        )?;
        Ok(match target {
            Some(point) => {
                ensure!(
                    point.is_finite(),
                    "ask: camera target is not finite; correct the target or its animation"
                );
                serde_json::json!(point.to_array())
            }
            None => serde_json::Value::Null,
        })
    }

    pub fn camera_view(&self, pose: &Pose) -> Result<serde_json::Value> {
        let index = self.active_camera(pose)?;
        let NodeKind::Camera { material, focus_object } = &pose.nodes[index].node.kind else {
            unreachable!("active_camera checks NodeKind::Camera")
        };
        let default: v2::Material = serde_json::from_value(serde_json::json!({"program":"std/camera"}))?;
        let optics = material.as_ref().map_or(&default, |name| &pose.materials[name]);
        ensure!(optics.program == "std/camera", "ask: view requires a std/camera program");
        let mut view = serde_json::Map::new();
        for (name, value) in self.input_defaults(material.as_deref().unwrap_or("~view-default"), optics)? {
            if let Some(value) = value { view.insert(name, value); }
        }
        for (name, value) in &optics.inputs {
            view.insert(name.clone(), serde_json::to_value(value)?);
        }
        if let Some(target) = focus_object {
            let focus = crate::targets::focus_distance(pose.worlds[index], pose.worlds[self.node(target)?]);
            view.insert("focus_distance".into(), focus.into());
        }
        let camera = crate::values::node_view(index, &pose.nodes, &pose.worlds)?;
        let rotation = glam::Quat::from_mat4(&camera).conjugate().normalize();
        view.insert("rotation".into(), serde_json::json!(rotation.to_array()));
        view.insert("translation".into(), serde_json::json!(pose.worlds[index].w_axis.truncate().to_array()));
        Ok(view.into())
    }

    pub fn camera(
        &self,
        pose: &Pose,
        name: Option<&str>,
        time: f32,
    ) -> Result<(Mat4, Mat4, [[f32; 4]; 4])> {
        let camera = self.camera_index(pose, name, "screen")?;
        let NodeKind::Camera {
            material,
            focus_object,
        } = &pose.nodes[camera].node.kind
        else {
            anyhow::bail!("ask: camera must name a camera node")
        };
        let default: v2::Material =
            serde_json::from_value(serde_json::json!({"program":"std/camera"}))?;
        let material = material
            .as_ref()
            .map_or(&default, |name| &pose.materials[name]);
        ensure!(
            material.program == "std/camera",
            "not built yet: this answer needs the GPU program {:?}",
            material.program
        );
        let mut programs = self.cameras.borrow_mut();
        if !programs.contains_key(&material.program) {
            let (source, origin) =
                programs::material_source(&self.scene, &self.base, &material.program)?;
            let program = vork_slang::Compiler::discover().compile_camera(
                &programs::abi(),
                &source,
                &origin,
                "askcamera",
            )?;
            programs.insert(material.program.clone(), std::sync::Arc::new(program));
        }
        let program = programs[&material.program].clone();
        drop(programs);
        let values = material
            .inputs
            .iter()
            .map(|(k, v)| Ok((k.clone(), serde_json::to_value(v)?)))
            .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
        let words = program.inputs.pack(&values, |name, _| {
            anyhow::bail!("ask: camera input {name} must be numeric")
        })?;
        let focus = focus_object
            .as_ref()
            .map(|name| {
                Ok::<_, anyhow::Error>(crate::targets::focus_distance(
                    pose.worlds[camera],
                    pose.worlds[self.node(name)?],
                ))
            })
            .transpose()?
            .unwrap_or(-1.);
        let state = crate::camera_program::State {
            raster: None, node: pose.nodes[camera].node.name.as_str().into(),
            program,
            standard_camera: material.program == "std/camera",
            words,
            offset: 0,
            focus,
            time: Some(time),
            evaluated: Default::default(),
        };
        let [width, height] = pose.render.resolution;
        ensure!(
            width > 0 && height > 0,
            "ask: screen requires a positive output resolution"
        );
        let aspect = width as f32 / height as f32;
        let calibration = state
            .calibration(aspect)?
            .context("ask: screen for an uncalibrated camera is not built yet")?;
        let mut node = pose.nodes[camera].clone();
        node.camera = Some(state);
        Ok((
            crate::values::node_view(camera, &pose.nodes, &pose.worlds)?,
            crate::values::camera_projection(&node, aspect),
            calibration,
        ))
    }
}

pub(super) fn corners((lo, hi): Bounds) -> [Vec3; 8] {
    std::array::from_fn(|i| {
        Vec3::new(
            if i & 1 == 0 { lo.x } else { hi.x },
            if i & 2 == 0 { lo.y } else { hi.y },
            if i & 4 == 0 { lo.z } else { hi.z },
        )
    })
}

#[cfg(test)]
thread_local! { static CAGE_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[test]
fn offset_instances_share_one_rest_cage() -> Result<()> {
    use serde_json::json;
    let mut document: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/audit110-seam.json"))?;
    document["buffers"] = json!({"offsets":{"type":"f32","data":[0.,1.,0.,1.]}});
    document["nodes"][0]["instances"] = json!({"attributes":{"time_offset":"offsets"}});
    let scene = vork_scene::Scene::from_json(&serde_json::to_vec(&document)?)?;
    CAGE_BUILDS.set(0);
    super::scene(scene, std::path::Path::new("."), &json!([{"node":"strip","read":"bounds"}]))?;
    assert_eq!(CAGE_BUILDS.get(), 1);
    Ok(())
}

#[cfg(test)]
#[test]
fn camera_target_tracks_nodes_animated_points_cuts_and_unaimed_cameras() -> Result<()> {
    use serde_json::json;
    let vec3 = |v: &serde_json::Value| -> [f32; 3] {
        let a = v.as_array().expect("expected [x, y, z]");
        assert_eq!(a.len(), 3);
        [
            a[0].as_f64().unwrap() as f32,
            a[1].as_f64().unwrap() as f32,
            a[2].as_f64().unwrap() as f32,
        ]
    };

    // 1. Unnamed camera under an animated rig aimed at a moving child node,
    // batched with {"view":"camera"} in one pose evaluation.
    let unnamed = vork_scene::Scene::from_json(&serde_json::to_vec(&json!({
        "version": 2,
        "render": {"resolution": [160, 90], "duration": 2},
        "nodes": [
            {
                "type": "node", "name": "target_parent", "translation": [1, 0, 0],
                "children": [{"type": "node", "name": "subject", "translation": [0, 2, -1]}]
            },
            {
                "type": "node", "name": "rig", "translation": [0, 1, 5],
                "children": [{"type": "camera", "target": "subject", "rotation": {"euler": [0, 0, 0.2]}}]
            }
        ],
        "animation": [{"tracks": [
            {"path": ["nodes", "target_parent", "translation"], "keys": [[0, [1, 0, 0]], [1, [3, 2, 4]]]},
            {"path": ["nodes", "rig", "translation"], "keys": [[0, [0, 1, 5]], [1, [2, 1, 5]]]}
        ]}]
    }))?)?;
    super::evaluation::CPU_POSES.set(0);
    let answers = super::scene(
        unnamed,
        std::path::Path::new("."),
        &json!([
            {"view": "camera", "at": 0.5},
            {"view": "camera", "read": "target", "at": 0.5}
        ]),
    )?;
    assert_eq!(super::evaluation::CPU_POSES.get(), 1, "batched view + target must share one pose");
    assert!(answers[0].get("target").is_none(), "camera view stays 1:1 with render.view");
    assert!(Vec3::from_array(vec3(&answers[1])).abs_diff_eq(Vec3::new(2., 3., 1.), 1e-4));

    // 2. Camera cuts across animated point target, node target, and unaimed camera.
    let cuts = vork_scene::Scene::from_json(&serde_json::to_vec(&json!({
        "version": 2,
        "render": {"resolution": [160, 90], "duration": 3, "camera": "pt_cam"},
        "nodes": [
            {"type": "node", "name": "pivot", "translation": [-2, 0.5, 3]},
            {"type": "camera", "name": "pt_cam", "translation": [0, 1, 5], "target": [0, 0, 0]},
            {"type": "camera", "name": "node_cam", "translation": [0, 2, 6], "target": "pivot"},
            {"type": "camera", "name": "free_cam", "translation": [0, 2, 6]}
        ],
        "animation": [{"tracks": [
            {"path": ["nodes", "pt_cam", "target"], "keys": [[0, [0, 0, 0]], [1, [4, 2, -2]]]},
            {"path": ["render", "camera"], "keys": [[0, "pt_cam"], [1, "node_cam"], [2, "free_cam"]]}
        ]}]
    }))?)?;
    let answers = super::scene(
        cuts,
        std::path::Path::new("."),
        &json!([{"view": "camera", "read": "target", "at": [0.5, 1.5, 2.5]}]),
    )?;
    let list = answers[0].as_array().expect("list of targets");
    assert_eq!(list.len(), 3);
    assert!(Vec3::from_array(vec3(&list[0])).abs_diff_eq(Vec3::new(2., 1., -1.), 1e-4));
    assert!(Vec3::from_array(vec3(&list[1])).abs_diff_eq(Vec3::new(-2., 0.5, 3.), 1e-4));
    assert_eq!(list[2], serde_json::Value::Null);

    // 3. Non-std/camera program still answers target without invoking Slang.
    let custom = vork_scene::Scene::from_json(&serde_json::to_vec(&json!({
        "version": 2,
        "render": {"resolution": [160, 90], "duration": 1},
        "programs": {"broken_cam": {"source": "not valid slang;"}},
        "materials": {"lens": {"program": "broken_cam", "inputs": {"k": 1.0}}},
        "nodes": [{"type": "camera", "name": "cam", "translation": [0, 1, 5], "target": [1, 2, 3], "material": "lens"}]
    }))?)?;
    let target = super::scene(custom.clone(), std::path::Path::new("."), &json!([{"view": "camera", "read": "target"}]))?;
    assert!(Vec3::from_array(vec3(&target[0])).abs_diff_eq(Vec3::new(1., 2., 3.), 1e-4));
    let view_err = super::scene(custom, std::path::Path::new("."), &json!([{"view": "camera"}])).unwrap_err();
    assert!(view_err.to_string().contains("std/camera"), "{view_err:#}");

    // 4. Absent active camera refuses cleanly; unknown view read refuses cleanly.
    let absent = vork_scene::Scene::from_json(&serde_json::to_vec(&json!({
        "version": 2,
        "render": {"resolution": [160, 90], "duration": 2},
        "nodes": [{"type": "camera", "name": "cam", "translation": [0, 1, 5], "target": [0, 0, 0]}],
        "animation": [{"tracks": [{"path": ["nodes", "cam", "active"], "keys": [[0, true], [1, false]]}]}]
    }))?)?;
    let err = super::scene(absent.clone(), std::path::Path::new("."), &json!([{"view": "camera", "read": "target", "at": 1.5}])).unwrap_err();
    assert!(err.to_string().contains("absent (active)"), "{err:#}");
    let bad_read = super::scene(absent, std::path::Path::new("."), &json!([{"view": "camera", "read": "focal_length"}])).unwrap_err();
    assert!(bad_read.to_string().contains("view has no requested property"), "{bad_read:#}");
    Ok(())
}

#[cfg(test)]
#[test]
fn missing_and_ambiguous_camera_errors_name_the_asking_query() -> Result<()> {
    use serde_json::json;
    let base = std::path::Path::new(".");

    let geometry = json!({
        "tri": {"attributes": {"POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}}}
    });
    let no_camera_bytes = serde_json::to_vec(&json!({
        "version": 2,
        "render": {"resolution": [64, 48]},
        "geometry": geometry,
        "nodes": [{"type": "mesh", "name": "box", "geometry": "tri"}]
    }))?;
    let no_camera = vork_scene::Scene::from_json_for_export(&no_camera_bytes, &no_camera_bytes, None)?;
    for question in [
        json!([{"view": "camera"}]),
        json!([{"view": "camera", "read": "target"}]),
    ] {
        let err = super::scene(no_camera.clone(), base, &question).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("ask: view requires a camera"), "{msg}");
        assert!(!msg.contains("screen"), "{msg}");
    }
    let screen_err = super::scene(no_camera, base, &json!([{"node": "box", "read": "screen"}])).unwrap_err();
    assert!(format!("{screen_err:#}").contains("ask: screen requires a camera"), "{screen_err:#}");

    let two_cameras_bytes = serde_json::to_vec(&json!({
        "version": 2,
        "render": {"resolution": [64, 48]},
        "geometry": geometry,
        "nodes": [
            {"type": "mesh", "name": "box", "geometry": "tri"},
            {"type": "camera", "name": "cam_a", "translation": [0, 0, 5]},
            {"type": "camera", "name": "cam_b", "translation": [5, 0, 0]}
        ]
    }))?;
    let two_cameras = vork_scene::Scene::from_json_for_export(&two_cameras_bytes, &two_cameras_bytes, None)?;
    for question in [
        json!([{"view": "camera"}]),
        json!([{"view": "camera", "read": "target"}]),
    ] {
        let err = super::scene(two_cameras.clone(), base, &question).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("ask: select a camera with render.camera"), "{msg}");
        assert!(!msg.contains("or camera"), "{msg}");
    }
    let screen_err = super::scene(two_cameras, base, &json!([{"node": "box", "read": "screen"}])).unwrap_err();
    assert!(
        format!("{screen_err:#}").contains("ask: select a camera with render.camera or camera"),
        "{screen_err:#}"
    );
    Ok(())
}
