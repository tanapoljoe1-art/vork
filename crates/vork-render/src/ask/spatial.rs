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

    fn displacement(&self, material: &str) -> Result<()> {
        let material = self
            .scene
            .materials
            .get(material)
            .context("unknown mesh material")?;
        if material.implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {
            return Ok(());
        }
        let binding = programs::SurfaceSource::material(material);
        let compiler = binding.compiler(&self.scene, &vork_slang::Compiler::discover())?;
        let (source, origin) = binding.source(&self.scene, &self.base)?;
        let (stages, _) = compiler.stages(&programs::abi(), &source, &origin)?;
        ensure!(
            !stages.contains("displace"),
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

    pub fn camera(
        &self,
        pose: &Pose,
        name: Option<&str>,
        time: f32,
    ) -> Result<(Mat4, Mat4, [[f32; 4]; 4])> {
        let camera = if let Some(name) = name.or(pose.render.camera.as_deref()) {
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
                "ask: select a camera with render.camera or camera"
            );
            authored
                .first()
                .copied()
                .or_else(|| {
                    pose.nodes
                        .iter()
                        .position(|n| matches!(n.node.kind, NodeKind::Camera { .. }))
                })
                .context("ask: screen requires a camera")?
        };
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
