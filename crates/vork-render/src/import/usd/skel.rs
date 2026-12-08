//! UsdSkel lowered onto the asset's joints, skins and morph targets.
//!
//! OpenUSD resolves every binding: inherited skeletons, the prim's joint
//! order, rigid influences, the animation's joint and blend shape order, rest
//! fallbacks and inbetweens. This module maps the resolved data onto glTF
//! semantics. UsdSkel skins points into skeleton space and ignores the skinned
//! prim's own transform, as glTF does: joint nodes sit beneath the Skeleton
//! prim's node, and each inverse bind matrix folds in geomBindTransform.
use super::*;
use glam::DMat4;
use mesh::{MeshInput, motion_fits};
use vork_limits::host::{self, Budget, Phase};
use vork_usd::{Skinning, SubShape, SubShapeKind, Unbound};

/// The most joints one skinned prim may name: glTF joint indices are 16-bit.
const MAX_JOINTS: usize = 1 << 16;
/// Bytes of joint matrices sampled for one skeleton's clip.
const JOINT_SAMPLE_BUDGET: usize = 128 << 20;

/// Joint nodes of one Skeleton occurrence.
pub(super) struct Skeleton {
    joints: Vec<usize>,
    /// Inverse bind transforms in stage coordinates.
    inverse_binds: Vec<DMat4>,
}

/// A skinned occurrence, bound once every skeleton occurrence has its joints.
pub(super) struct Skin {
    node: usize,
    path: String,
    /// Occurrence path of the skeleton.
    skeleton: String,
    /// The skeleton joint of each of the prim's joint indices.
    joints: Vec<usize>,
    geom_bind: DMat4,
}

/// Per-point deformation one skinned prim carries into its mesh streams.
pub(super) struct Deformers {
    pub(super) influences: Option<Influences>,
    pub(super) shapes: Vec<Shape>,
}

/// A fixed number of (joint, weight) entries per point; zero weights pad.
#[derive(Clone)]
pub(super) struct Influences {
    per_point: usize,
    entries: Vec<(u16, f32)>,
}

pub(super) struct Shape {
    /// The reader's sub-shape index, which orders animated weights.
    pub(super) sub_shape: usize,
    pub(super) name: String,
    pub(super) positions: Vec<[f32; 3]>,
    pub(super) normals: Option<Vec<[f32; 3]>>,
}

impl Influences {
    /// glTF influence sets for the given rows: JOINTS_n and WEIGHTS_n.
    pub(super) fn sets(&self, rows: &[u32]) -> Vec<(Vec<[u16; 4]>, Vec<[f32; 4]>)> {
        (0..self.per_point.div_ceil(4))
            .map(|set| {
                rows.iter()
                    .map(|&row| {
                        let (mut joints, mut weights) = ([0; 4], [0.; 4]);
                        for k in 0..4 {
                            if let Some(&(joint, weight)) = self
                                .entries
                                .get(row as usize * self.per_point + set * 4 + k)
                                .filter(|_| set * 4 + k < self.per_point)
                            {
                                joints[k] = joint;
                                weights[k] = weight;
                            }
                        }
                        (joints, weights)
                    })
                    .unzip()
            })
            .collect()
    }

    /// Influences of refined vertices: each takes its stencil's weighted sum of
    /// its control points' influences, keeping every joint that contributes.
    /// glTF gives every vertex as many entries as the widest row, so a stencil
    /// touching many joints widens all of them: the padded vertex rows and the
    /// influence sets of the `corners` emitted corners are admitted against
    /// `room` before they are allocated. A stencil names control `c` as
    /// `used[c]`, or as itself when `used` is empty.
    pub(super) fn refine(
        &self,
        stencils: &[Vec<(u32, f32)>],
        used: &[usize],
        corners: usize,
        room: &Budget,
    ) -> Result<Self, host::Error> {
        let mut row = Vec::new();
        let per_point = stencils
            .iter()
            .map(|stencil| self.blend(stencil, used, &mut row))
            .max()
            .unwrap_or(0)
            .max(1);
        // Per emitted corner and set: four joints and four weights, built for
        // each material subset and copied into the GLB.
        let count = stencils.len().checked_mul(per_point).ok_or(host::Error::Layout)?;
        let sets = corners.checked_mul(per_point.div_ceil(4)).ok_or(host::Error::Layout)?;
        let mut phase = Phase::default();
        phase.array::<(u16, f32)>(count)?;
        phase.arrays::<([u16; 4], [f32; 4])>(sets, 2)?;
        let _admitted = phase.reserve(room, "USD refined joint influences")?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(count).map_err(host::Error::Allocation)?;
        for stencil in stencils {
            self.blend(stencil, used, &mut row);
            entries.extend((0..per_point).map(|k| row.get(k).copied().unwrap_or((0, 0.))));
        }
        Ok(Self { per_point, entries })
    }

    /// One refined vertex's influences into `row`, heaviest first; their count.
    fn blend(&self, stencil: &[(u32, f32)], used: &[usize], row: &mut Vec<(u16, f32)>) -> usize {
        row.clear();
        for &(control, s) in stencil {
            let control = used.get(control as usize).copied().unwrap_or(control as usize);
            let start = control * self.per_point;
            for &(joint, weight) in &self.entries[start..start + self.per_point] {
                if weight == 0. {
                    continue;
                }
                match row.iter_mut().find(|(j, _)| *j == joint) {
                    Some((_, sum)) => *sum += s * weight,
                    None => row.push((joint, s * weight)),
                }
            }
        }
        row.retain(|&(_, weight)| weight > 0.);
        row.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        row.len()
    }
}

impl Deformers {
    /// Joint influences and blend shape offsets per source point, in stage
    /// coordinates. Each part that cannot be read is named and left out.
    pub(super) fn read(
        input: &MeshInput<'_>,
        prim: usize,
        skinning: &Skinning,
        points: usize,
    ) -> Self {
        let stage = &input.scene.stage;
        let path = &input.scene.paths[prim];
        let influences = (skinning.influences > 0)
            .then(|| {
                let joints = usize::try_from(skinning.joints).unwrap_or(0);
                ensure!(
                    joints <= MAX_JOINTS,
                    "it names {joints} joints; at most {MAX_JOINTS} are supported"
                );
                let per_point = usize::try_from(skinning.influences)?;
                let raw = stage
                    .skinning_influences(prim, points)
                    .filter(|raw| raw.len() == per_point * points)
                    .context("OpenUSD could not expand its joint influences to its points")?;
                let entries = raw
                    .iter()
                    .map(|influence| {
                        // OpenUSD refuses the whole skin for one bad index, as here.
                        let joint = usize::try_from(influence.joint).ok().filter(|&j| j < joints)?;
                        let weight = influence.weight;
                        Some((u16::try_from(joint).ok()?, weight))
                            .filter(|_| weight.is_finite() && weight >= 0.)
                    })
                    .collect::<Option<Vec<_>>>()
                    .context("a joint index lies outside its joints, or a weight is negative or not finite")?;
                Ok::<_, anyhow::Error>(Influences { per_point, entries })
            })
            .transpose()
            .unwrap_or_else(|error| {
                loss(
                    input.file,
                    path,
                    "primvars:skel:jointIndices",
                    &format!("Showing the mesh unskinned: {error:#}."),
                );
                None
            });
        let mut shapes = Vec::new();
        if skinning.sub_shapes > 0 {
            let subs = match stage.skinning_sub_shapes(prim) {
                Ok(subs) => subs,
                Err(error) => {
                    loss(input.file, path, "skel:blendShapeTargets",
                        &format!("Showing the mesh without blend shapes: {error:#}."));
                    return Self { influences, shapes };
                }
            };
            let count = subs.iter().filter(|s| s.kind() != SubShapeKind::Null).count();
            if !shapes_fit(input, prim, count, 0, points) {
                return Self { influences, shapes };
            }
            for (i, sub) in subs.iter().enumerate() {
                if sub.kind() == SubShapeKind::Null {
                    continue;
                }
                let name = stage
                    .skinning_sub_shape_name(prim, i)
                    .unwrap_or_else(|| format!("#{i}"));
                let indices = stage.skinning_point_indices(prim, sub.shape as usize);
                let scatter = |values: Vec<f32>, normal: bool| {
                    // Unauthored offsets displace nothing (a shape may carry normals only).
                    if values.is_empty() {
                        return Some(vec![[0.; 3]; points]);
                    }
                    let indices = indices.as_deref()?;
                    let offsets = values.chunks_exact(3);
                    let rows = if indices.is_empty() {
                        (offsets.len() == points).then(|| (0..points).collect::<Vec<_>>())?
                    } else {
                        (offsets.len() == indices.len()).then_some(())?;
                        indices
                            .iter()
                            .map(|&i| usize::try_from(i).ok().filter(|&i| i < points))
                            .collect::<Option<Vec<_>>>()?
                    };
                    let mut dense = vec![[0.; 3]; points];
                    for (row, offset) in rows.into_iter().zip(offsets) {
                        let offset = glam::Vec3::from_slice(offset).as_dvec3();
                        let converted = input.conversion.transform_vector3(offset);
                        // Normal offsets turn with the basis; the stage scale stays with positions.
                        let converted = if normal {
                            converted / input.conversion.x_axis.truncate().length()
                        } else {
                            converted
                        };
                        dense[row] = converted.as_vec3().to_array();
                    }
                    dense.iter().flatten().all(|v| v.is_finite()).then_some(dense)
                };
                let Some(positions) = stage
                    .skinning_offsets(prim, i, false)
                    .and_then(|values| scatter(values, false))
                else {
                    loss(
                        input.file,
                        path,
                        "skel:blendShapeTargets",
                        &format!(
                            "Leaving out blend shape {name}: its offsets do not match its pointIndices or the mesh's points."
                        ),
                    );
                    continue;
                };
                let normals = stage
                    .skinning_offsets(prim, i, true)
                    .filter(|values| !values.is_empty())
                    .and_then(|values| scatter(values, true));
                shapes.push(Shape {
                    sub_shape: i,
                    name,
                    positions,
                    normals,
                });
            }
        }
        Self { influences, shapes }
    }

    /// Drop the blend shapes, naming it, when each one's `points` rows and
    /// `corners` emitted corners exceed the mesh animation budget.
    pub(super) fn fit_shapes(&mut self, input: &MeshInput<'_>, prim: usize, corners: usize, points: usize) {
        #[cfg(test)]
        EMITTED_SHAPE_BUDGET_CHECKS.set(EMITTED_SHAPE_BUDGET_CHECKS.get() + 1);
        if !self.shapes.is_empty() && !shapes_fit(input, prim, self.shapes.len(), corners, points) {
            self.shapes.clear();
        }
    }

    /// Carry the deformers through subdivision to `corners` emitted corners.
    /// The plan's controls are the points named by `used`, or all points when
    /// it is empty. Offsets are linear in the control points; authored normal
    /// offsets give way to subdivision normals. Influences that do not fit
    /// `room` once refined leave the mesh unskinned, named.
    pub(super) fn refine(
        &mut self,
        input: &MeshInput<'_>,
        prim: usize,
        plan: &vork_mesh::Plan,
        used: &[usize],
        corners: usize,
        room: &Budget,
    ) {
        if let Some(influences) = self.influences.take() {
            match influences.refine(&plan.stencils, used, corners, room) {
                Ok(refined) => self.influences = Some(refined),
                Err(error) => loss(
                    input.file,
                    &input.scene.paths[prim],
                    "primvars:skel:jointIndices",
                    &format!("Showing the mesh unskinned: its joint influences, refined for subdivision, do not fit: {error}."),
                ),
            }
        }
        for shape in &mut self.shapes {
            shape.positions = if used.is_empty() {
                plan.evaluate(&shape.positions)
            } else {
                plan.evaluate(&used.iter().map(|&i| shape.positions[i]).collect::<Vec<_>>())
            };
            shape.normals = None;
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static EMITTED_SHAPE_BUDGET_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether `count` blend shapes fit the mesh animation budget; names the loss
/// when they do not.
fn shapes_fit(input: &MeshInput<'_>, prim: usize, count: usize, corners: usize, points: usize) -> bool {
    let fits = motion_fits(count, corners, points, 0, 0);
    if !fits {
        loss(
            input.file,
            &input.scene.paths[prim],
            "skel:blendShapes",
            "Showing the mesh without blend shapes: their offsets exceed the mesh animation budget.",
        );
    }
    fits
}

impl stage::Lowering<'_> {
    /// The prim's skinning binding, naming why one OpenUSD would not apply is
    /// left out and each setting that is substituted.
    pub(super) fn skinning(&self, prim: usize, path: &str) -> Option<Skinning> {
        let file = self.input.file;
        let skinning = match self.input.scene.stage.skinning(prim) {
            Ok(skinning) => skinning?,
            Err(unbound) => {
                let (field, why) = match unbound {
                    Unbound::OutsideSkelRoot => (
                        "skel:skeleton",
                        "it lies outside every SkelRoot, which OpenUSD requires to skin a prim",
                    ),
                    Unbound::NoSkeleton => ("skel:skeleton", "it inherits no skel:skeleton"),
                    Unbound::InvalidSkeleton => (
                        "skel:skeleton",
                        "OpenUSD rejects its skeleton's joint topology or bind transforms",
                    ),
                    Unbound::InvalidInfluences => (
                        "primvars:skel:jointIndices",
                        "OpenUSD rejects its joint influences or blend shape targets (check their sizes and elementSize)",
                    ),
                };
                loss(file, path, field, &format!("Showing the rest pose: {why}."));
                return None;
            }
        };
        match skinning.method {
            0 => {}
            1 => loss(
                file,
                path,
                "skel:skinningMethod",
                "Dual-quaternion skinning is shown as linear blend skinning; twists may pinch.",
            ),
            _ => loss(
                file,
                path,
                "skel:skinningMethod",
                "Using linear blend skinning in place of an unknown skinning method.",
            ),
        }
        if skinning.varying != 0 && self.input.animate {
            loss(
                file,
                path,
                "primvars:skel:jointWeights",
                "Using stage-start joint influences and geomBindTransform: time-varying skinning properties are not animated.",
            );
        }
        Some(skinning)
    }

    /// Bind one skinned occurrence: its skin resolves against the skeleton's
    /// occurrence once every node exists; blend shapes get their weights now.
    /// A mesh whose influences were left out keeps its blend shapes, unskinned.
    pub(super) fn skin_occurrence(
        &mut self,
        node: usize,
        prim: usize,
        path: &str,
        scope: Option<usize>,
        skinning: &Skinning,
        bound: &mesh::Bound,
    ) -> Result<Vec<motion::Track>> {
        let shapes = bound.shapes.as_slice();
        let stage = &self.input.scene.stage;
        let file = self.input.file;
        let Some(skeleton) = stage.skinning_skeleton(prim) else {
            return Ok(Vec::new());
        };
        let Some(&skeleton_prim) = self.input.scene.ids.get(&skeleton) else {
            loss(
                file,
                path,
                "skel:skeleton",
                &format!("Showing the rest pose: its skeleton {skeleton} is not part of the composed stage."),
            );
            return Ok(Vec::new());
        };
        if bound.skinned {
            let joints = stage
                .skinning_joints(prim)
                .filter(|map| map.len() == usize::try_from(skinning.joints).unwrap_or(0))
                .and_then(|map| {
                    let mut seen = std::collections::HashSet::new();
                    map.into_iter()
                        .map(|j| usize::try_from(j).ok().filter(|&j| seen.insert(j)))
                        .collect::<Option<Vec<_>>>()
                });
            match joints {
                Some(joints) => self.skins.push(Skin {
                    node,
                    path: path.to_owned(),
                    skeleton: self.occurrence_path(path, prim, scope, &skeleton),
                    joints,
                    geom_bind: DMat4::from_cols_array(&skinning.geom_bind),
                }),
                None => loss(
                    file,
                    path,
                    "skel:joints",
                    &format!("Showing the rest pose: skel:joints names a joint twice or one that {skeleton} lacks."),
                ),
            }
        }
        if shapes.is_empty() {
            return Ok(Vec::new());
        }
        let (start, track) = self.shape_weights(prim, path, skeleton_prim, shapes)?;
        self.nodes[node]["weights"] = json!(start);
        Ok(track.into_iter().collect())
    }

    /// The path of `target` in the same prototype occurrence as `path`, the
    /// occurrence of `prim` within the prototype rooted at `scope`.
    fn occurrence_path(&self, path: &str, prim: usize, scope: Option<usize>, target: &str) -> String {
        let paths = &self.input.scene.paths;
        let within = |full: &str, root: &str| {
            full.strip_prefix(root)
                .filter(|rest| rest.is_empty() || rest.starts_with('/'))
                .map(str::to_owned)
        };
        if let Some(root) = scope
            && let Some(relative) = within(&paths[prim], &paths[root])
            && let Some(target) = within(target, &paths[root])
            && let Some(prefix) = path.strip_suffix(relative.as_str())
        {
            return format!("{prefix}{target}");
        }
        target.to_owned()
    }

    /// Weights of the emitted sub-shapes at the stage start, and their clip.
    fn shape_weights(
        &mut self,
        prim: usize,
        path: &str,
        skeleton: usize,
        shapes: &[usize],
    ) -> Result<(Vec<f32>, Option<motion::Track>)> {
        let stage = &self.input.scene.stage;
        let file = self.input.file;
        let select = |weights: Vec<f32>| {
            shapes
                .iter()
                .map(|&i| weights.get(i).copied().filter(|w| w.is_finite()))
                .collect::<Option<Vec<_>>>()
        };
        let Some(start) = stage.skinning_weights(prim, true).and_then(select) else {
            loss(
                file,
                path,
                "blendShapeWeights",
                "Showing blend shapes at zero weight: the animation's weights could not be read.",
            );
            return Ok((vec![0.; shapes.len()], None));
        };
        if !self.input.animate {
            return Ok((start, None));
        }
        let base = self.input.time;
        let times = match stage.skeleton_times(skeleton, true) {
            Ok(times) => motion::samples(times),
            Err(error) => {
                loss(
                    file,
                    path,
                    "blendShapeWeights",
                    &format!("Showing the stage-start blend shape weights: could not read animated weight times ({error:#})."),
                );
                return Ok((start, None));
            }
        };
        if times.is_empty() || (times.len() == 1 && base >= 0.) {
            return Ok((start, None));
        }
        let kinks = match stage.skinning_sub_shapes(prim) {
            Ok(subs) => kinks(&subs),
            Err(error) => {
                loss(file, path, "blendShapeWeights",
                    &format!("Sampling only at authored weight times: {error:#}. Inbetween crossings may be missed."));
                Vec::new()
            }
        };
        let limit = JOINT_SAMPLE_BUDGET / size_of::<f32>() / shapes.len();
        let sampled = (|| {
            let keyed = crossing_keys(&times, &kinks, limit, |t| {
                stage.set_time(t);
                stage.skinning_weights(prim, false)
            })?;
            let mut values = Vec::with_capacity(keyed.len() * shapes.len());
            for &t in &keyed {
                stage.set_time(t);
                values.extend(select(stage.skinning_weights(prim, true)?)?.into_iter().map(|w| [w]));
            }
            let seconds = motion::seconds(&keyed, self.input.rate).ok()?;
            Some((seconds, values))
        })();
        stage.set_time(base);
        let Some((seconds, values)) = sampled else {
            loss(
                file,
                path,
                "blendShapeWeights",
                "Showing the stage-start blend shape weights: the animated weights could not be sampled within the clip budget.",
            );
            return Ok((start, None));
        };
        let track = motion::Track::new(&mut self.geometry, &seconds, &values, "SCALAR", "weights");
        Ok((start, Some(track)))
    }

    /// The joint nodes one occurrence of a Skeleton prim adds, and the bytes
    /// their names add past the occurrence's path.
    pub(super) fn joint_names(&self, prim: usize) -> (usize, usize) {
        let stage = &self.input.scene.stage;
        (0..)
            .map_while(|j| stage.token_item(prim, c"joints", j))
            .fold((0, 0), |(joints, bytes), name| (joints + 1, bytes + name.len() + 1))
    }

    /// Joint nodes beneath a Skeleton prim's node, posed at the stage start and
    /// animated by its animation source.
    pub(super) fn skeleton(&mut self, prim: usize, path: &str, node: usize) -> Result<()> {
        let stage = &self.input.scene.stage;
        let file = self.input.file;
        let names = (0..)
            .map_while(|j| stage.token_item(prim, c"joints", j))
            .collect::<Vec<_>>();
        let count = names.len();
        let Some(parents) = stage
            .skeleton_parents(prim)
            .filter(|parents| parents.len() == count)
            .and_then(|parents| {
                parents
                    .into_iter()
                    .enumerate()
                    .map(|(j, p)| match usize::try_from(p) {
                        Ok(p) if p < j => Some(Some(p)),
                        Err(_) => Some(None),
                        Ok(_) => None,
                    })
                    .collect::<Option<Vec<_>>>()
            })
        else {
            loss(
                file,
                path,
                "joints",
                "Prims bound to this skeleton show their rest pose: OpenUSD rejects its joint topology.",
            );
            return Ok(());
        };
        let Some((binds, inverse_binds)) = stage
            .skeleton_transforms(prim, false)
            .filter(|binds| binds.len() == count)
            .and_then(|binds| {
                let inverse = binds
                    .iter()
                    .map(|m| (m.determinant() != 0.).then(|| m.inverse()))
                    .collect::<Option<Vec<_>>>()?;
                Some((binds, inverse))
            })
        else {
            loss(
                file,
                path,
                "bindTransforms",
                "Prims bound to this skeleton show their rest pose: its bind transforms are missing, mis-sized or singular.",
            );
            return Ok(());
        };
        let basis = self.input.conversion;
        let inverse = basis.inverse();
        let convert = |m: DMat4| basis * m * inverse;
        let locals = match stage
            .skeleton_transforms(prim, true)
            .filter(|locals| locals.len() == count)
        {
            Some(locals) => locals,
            None => {
                loss(
                    file,
                    path,
                    "restTransforms",
                    "Posing the joints at their bind transforms: the skeleton has no restTransforms for joints its animation does not cover.",
                );
                (0..count)
                    .map(|j| parents[j].map_or(binds[j], |p| inverse_binds[p] * binds[j]))
                    .collect()
            }
        };
        let locals = locals.into_iter().map(convert).collect::<Vec<_>>();
        let tracks = if self.input.animate {
            self.joint_samples(prim, path, count)
        } else {
            None
        };
        let mut joints = Vec::with_capacity(count);
        for j in 0..count {
            let name = format!("{path}/{}", names[j]);
            let mut node_json = json!({"matrix":locals[j].to_cols_array(),"name":&name,"extras":{"usd_path":&name}});
            motion::singular_pose(locals[j], &mut node_json);
            let joint_tracks = match &tracks {
                Some((times, samples)) => match motion::transform_keys(
                    locals[j],
                    samples[j].iter().copied().map(convert).collect(),
                    times,
                    &mut self.geometry,
                    &mut node_json,
                )? {
                    Some(tracks) => tracks,
                    None => {
                        loss(
                            file,
                            &name,
                            "rotations",
                            "Showing this joint's stage-start pose: its animated transform has shear an asset clip cannot represent.",
                        );
                        Vec::new()
                    }
                },
                None => Vec::new(),
            };
            let parent = parents[j].map_or(node, |p| joints[p]);
            let index = self.push(node_json, Some(parent));
            for track in joint_tracks {
                self.motion.attach(index, track);
            }
            joints.push(index);
        }
        let inverse_binds = inverse_binds.into_iter().map(convert).collect();
        self.skeletons.insert(
            path.to_owned(),
            Skeleton {
                joints,
                inverse_binds,
            },
        );
        Ok(())
    }

    /// Joint-local transforms at each joint transform sample, unconverted.
    #[allow(clippy::type_complexity)]
    fn joint_samples(
        &self,
        prim: usize,
        path: &str,
        count: usize,
    ) -> Option<(Vec<[f32; 1]>, Vec<Vec<DMat4>>)> {
        let stage = &self.input.scene.stage;
        let base = self.input.time;
        let fail = |why: &str| {
            loss(
                self.input.file,
                path,
                "skel:animationSource",
                &format!("Showing the stage-start pose: {why}."),
            );
            None
        };
        let times = match stage.skeleton_times(prim, false) {
            Ok(times) => motion::samples(times),
            Err(error) => return fail(&format!("could not read joint transform times ({error:#})")),
        };
        if times.is_empty() || (times.len() == 1 && base >= 0.) {
            return None;
        }
        if count.saturating_mul(times.len()).saturating_mul(size_of::<DMat4>()) > JOINT_SAMPLE_BUDGET {
            return fail(&format!(
                "{count} joints sampled {} times exceed the joint clip budget",
                times.len()
            ));
        }
        let Ok(seconds) = motion::seconds(&times, self.input.rate) else {
            return fail("its sample times exceed asset clip precision");
        };
        let mut samples = vec![Vec::with_capacity(times.len()); count];
        for &time in &times {
            stage.set_time(time);
            let Some(locals) = stage
                .skeleton_transforms(prim, true)
                .filter(|locals| locals.len() == count)
            else {
                stage.set_time(base);
                return fail("OpenUSD could not evaluate its joint transforms at every sample");
            };
            for (joint, local) in samples.iter_mut().zip(locals) {
                joint.push(local);
            }
        }
        stage.set_time(base);
        Some((seconds, samples))
    }

    /// Attach each skin once every skeleton occurrence has its joints.
    pub(super) fn finish_skins(&mut self) {
        for skin in std::mem::take(&mut self.skins) {
            let Some(skeleton) = self.skeletons.get(&skin.skeleton) else {
                loss(
                    self.input.file,
                    &skin.path,
                    "skel:skeleton",
                    &format!(
                        "Showing the rest pose: its skeleton {} has no imported joints.",
                        skin.skeleton
                    ),
                );
                continue;
            };
            let Some(joints) = skin
                .joints
                .iter()
                .map(|&j| skeleton.joints.get(j).copied())
                .collect::<Option<Vec<_>>>()
            else {
                loss(
                    self.input.file,
                    &skin.path,
                    "skel:joints",
                    &format!("Showing the rest pose: it names joints {} lacks.", skin.skeleton),
                );
                continue;
            };
            let basis = self.input.conversion;
            let geom_bind = basis * skin.geom_bind * basis.inverse();
            let matrices = skin
                .joints
                .iter()
                .map(|&j| (skeleton.inverse_binds[j] * geom_bind).as_mat4().to_cols_array())
                .collect::<Vec<_>>();
            let accessor = self.geometry.attribute(&matrices, "MAT4", false);
            self.nodes[skin.node]["skin"] = json!(self.geometry.skins.len());
            self.geometry
                .skins
                .push(json!({"joints":joints,"inverseBindMatrices":accessor}));
        }
    }
}

/// Each blend shape target with an inbetween, and the sorted weights of all
/// its sub-shapes: where its sub-shape weights bend as its weight changes.
fn kinks(subs: &[SubShape]) -> Vec<(usize, Vec<f32>)> {
    let mut targets = std::collections::BTreeMap::<usize, (bool, Vec<f32>)>::new();
    for sub in subs {
        let (inbetween, weights) = targets.entry(sub.shape as usize).or_default();
        *inbetween |= sub.kind() == SubShapeKind::Inbetween;
        weights.extend(Some(sub.weight).filter(|w| w.is_finite()));
    }
    targets
        .into_iter()
        .filter(|(_, (inbetween, _))| *inbetween)
        .map(|(target, (_, mut weights))| {
            weights.sort_by(f32::total_cmp);
            weights.dedup();
            (target, weights)
        })
        .collect()
}

/// Key times for blend shape weights sampled at `times`. Inbetweens make each
/// sub-shape's weight piecewise linear in its target's weight, so a key is
/// added wherever a target's weight, linear between adjacent samples, crosses
/// one of its `kinks`. `weights` reads the targets' weights at a time; only the
/// previous sample's are kept. None when a weight cannot be read or the
/// distinct keys would exceed `limit`, which is checked before reading and
/// after each span between samples. A span holds at most one crossing per
/// kink, so its scratch list is bounded by the sub-shapes already read.
fn crossing_keys(
    times: &[f64],
    kinks: &[(usize, Vec<f32>)],
    limit: usize,
    mut weights: impl FnMut(f64) -> Option<Vec<f32>>,
) -> Option<Vec<f64>> {
    if times.len() > limit {
        return None;
    }
    let mut keyed = Vec::with_capacity(times.len());
    let mut span = Vec::new();
    let mut previous: Option<(f64, Vec<f32>)> = None;
    for (i, &time) in times.iter().enumerate() {
        if !kinks.is_empty() {
            let current = weights(time)?;
            if let Some((before, last)) = &previous {
                span.clear();
                for (target, kinks) in kinks {
                    let (Some(&a), Some(&b)) = (last.get(*target), current.get(*target)) else {
                        continue;
                    };
                    if !(a.is_finite() && b.is_finite()) {
                        continue;
                    }
                    let (low, high) = (a.min(b), a.max(b));
                    let crossed = kinks[kinks.partition_point(|&k| k <= low)..].iter().take_while(|&&k| k < high);
                    span.extend(
                        crossed
                            .map(|&kink| before + (time - before) * f64::from((kink - a) / (b - a)))
                            // A crossing rounded onto a sample is that sample's key.
                            .filter(|t| t > before && *t < time),
                    );
                }
                // Targets crossing at the same time share one key.
                span.sort_by(f64::total_cmp);
                span.dedup();
                // This sample and the ones after it are keyed too.
                if keyed.len() + span.len() + times.len() - i > limit {
                    return None;
                }
                keyed.extend_from_slice(&span);
            }
            previous = Some((time, current));
        }
        keyed.push(time);
    }
    Some(keyed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// One refined vertex blending eight controls, each bound to its own joint,
    /// widens every refined row to eight; the padded rows and the emitted
    /// corners' sets are admitted before allocation.
    #[test]
    fn refined_influences_are_admitted_at_their_padded_width() {
        let controls = Influences {
            per_point: 1,
            entries: (0..8).map(|j| (j, 1.)).collect(),
        };
        let mut stencils = vec![(0..8).map(|c| (c, 0.125)).collect::<Vec<_>>()];
        stencils.extend((0..999).map(|v| vec![(v % 8, 1.)]));
        let corners = 3000;
        let demand = 1000 * 8 * size_of::<(u16, f32)>() + corners * 2 * 2 * size_of::<([u16; 4], [f32; 4])>();
        let refined = controls.refine(&stencils, &[], corners, &Budget::new(demand)).unwrap();
        assert_eq!((refined.per_point, refined.entries.len()), (8, 8000));
        assert!(refined.entries[..8].iter().all(|&(_, w)| w == 0.125));
        assert_eq!(refined.entries[8..16], [(0, 1.), (0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.)]);
        let sets = refined.sets(&[0, 1]);
        assert_eq!(sets.len(), 2);
        assert!(matches!(
            controls.refine(&stencils, &[], corners, &Budget::new(demand - 1)),
            Err(host::Error::Capacity { .. })
        ));
    }

    fn reads(log: &Cell<usize>, weight: impl Fn(f64) -> f32) -> impl FnMut(f64) -> Option<Vec<f32>> {
        move |t| {
            log.set(log.get() + 1);
            Some(vec![weight(t)])
        }
    }

    /// Keys where a target's weight crosses its inbetweens, in time order.
    #[test]
    fn inbetween_crossings_are_keyed_in_order() {
        let calls = Cell::new(0);
        let kinks = [(0, vec![0., 0.5, 1.])];
        let keyed = crossing_keys(&[0., 1., 2.], &kinks, 100, reads(&calls, |t| t as f32 * 0.75)).unwrap();
        let expected = [0., 2. / 3., 1., 4. / 3., 2.];
        assert!(keyed.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6) && keyed.len() == 5, "{keyed:?}");
        // Without inbetweens no target weight is read.
        let keyed = crossing_keys(&[0., 1., 2.], &[], 100, reads(&calls, |_| unreachable!())).unwrap();
        assert_eq!((keyed, calls.get()), (vec![0., 1., 2.], 3));
    }

    /// Targets crossing their inbetweens at the same time share one key, so a
    /// clip needing exactly the limit's distinct keys keeps its animation.
    #[test]
    fn simultaneous_crossings_are_charged_once() {
        let kinks = [(0, vec![0., 0.5, 1.]), (1, vec![0., 0.5, 1.])];
        let both = |t: f64| Some(vec![t as f32, t as f32]);
        assert_eq!(crossing_keys(&[0., 1.], &kinks, 3, both), Some(vec![0., 0.5, 1.]));
        assert_eq!(crossing_keys(&[0., 1.], &kinks, 2, both), None);
        // Distinct crossings are each charged.
        let apart = |t: f64| Some(vec![t as f32, t as f32 * 2.]);
        assert_eq!(crossing_keys(&[0., 1.], &kinks, 4, apart), Some(vec![0., 0.25, 0.5, 1.]));
        assert_eq!(crossing_keys(&[0., 1.], &kinks, 3, apart), None);
    }

    /// An over-budget clip stops before reading weights when its samples alone
    /// exceed the limit, and as soon as crossings would.
    #[test]
    fn inbetween_keys_stop_at_the_clip_limit() {
        let calls = Cell::new(0);
        let kinks = [(0, (1..1000).map(|k| k as f32 / 1000.).collect::<Vec<_>>())];
        let times = (0..1000).map(f64::from).collect::<Vec<_>>();
        assert!(crossing_keys(&times, &kinks, 999, reads(&calls, |_| 0.)).is_none());
        assert_eq!(calls.get(), 0);
        // The first span crosses 999 inbetweens: stopped after two reads.
        assert!(crossing_keys(&times, &kinks, 1500, reads(&calls, |t| t.min(1.) as f32)).is_none());
        assert_eq!(calls.get(), 2);
    }
}
