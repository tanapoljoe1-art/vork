use super::*;
use crate::import::geometry::Geometry;
use glam::{DMat4, DVec3, Vec3};
use std::{borrow::Cow, ffi::CStr};

mod display;

const ST: &CStr = c"primvars:st";

/// A local primvar takes precedence. Only constant values inherit, and an
/// intervening nonconstant value stops inheritance.
fn primvar_owner(scene: &Scene, prim: usize, field: &CStr) -> Option<usize> {
    let mut path = scene.paths[prim].as_str();
    while let Some(&id) = scene.ids.get(path) {
        if scene.stage.authored(id, field) {
            return (id == prim
                || scene.stage.interpolation(id, field).as_deref() == Some("constant"))
            .then_some(id);
        }
        path = path.rsplit_once('/')?.0;
    }
    None
}

struct Channel<const W: usize> {
    values: Vec<[f32; W]>,
    indices: Option<Vec<i32>>,
    interpolation: String,
}
impl<const W: usize> Channel<W> {
    fn sample(&self, face: usize, corner: usize, point: usize) -> Result<[f32; W]> {
        let row = self.row(face, corner, point)?;
        self.values
            .get(row)
            .copied()
            .context("missing USD attribute row")
    }

    fn row(&self, face: usize, corner: usize, point: usize) -> Result<usize> {
        let source = match self.interpolation.as_str() {
            "constant" => 0,
            "uniform" => face,
            "faceVarying" => corner,
            "vertex" | "varying" => point,
            mode => anyhow::bail!("unknown USD interpolation {mode}"),
        };
        if let Some(indices) = &self.indices {
            Ok(usize::try_from(*indices.get(source).context("missing indexed primvar row")?)?)
        } else {
            Ok(source)
        }
    }

}
fn channel<const W: usize>(
    stage: &Stage,
    prim: usize,
    field: &CStr,
    values: Option<Vec<f32>>,
    index_field: &CStr,
) -> Result<Option<Channel<W>>> {
    let Some(values) = values.filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    ensure!(
        values.len() % W == 0 && values.iter().all(|x| x.is_finite()),
        "invalid USD primvar"
    );
    Ok(Some(Channel {
        values: values
            .chunks_exact(W)
            .map(|v| v.try_into().unwrap())
            .collect(),
        indices: stage.int_array(prim, index_field)?,
        interpolation: stage
            .interpolation(prim, field)
            .context("USD attribute without interpolation")?,
    }))
}

#[derive(Eq, Hash, PartialEq)]
struct VertexKey {
    point: u32,
    normal: Option<usize>,
    uv: Option<usize>,
    display: Option<[u32; 4]>,
}

#[derive(Default)]
struct Primitive {
    vertices: HashMap<VertexKey, u32>,
    indices: Vec<u32>,
    points: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    display: Vec<[f32; 4]>,
    sources: Vec<u32>,
    normal_sources: Vec<usize>,
}

impl Primitive {
    /// Reuse a point within the same normal, UV and display domains. The index
    /// still records every triangle corner, including its original winding.
    fn corner(
        &mut self, point: u32, normal: Option<usize>, uv: Option<usize>, display: Option<[f32; 4]>,
    ) -> Result<bool> {
        use std::collections::hash_map::Entry;
        let key = VertexKey { point, normal, uv, display: display.map(|rgba| rgba.map(f32::to_bits)) };
        match self.vertices.entry(key) {
            Entry::Occupied(entry) => {
                self.indices.push(*entry.get());
                Ok(false)
            }
            Entry::Vacant(entry) => {
                let index = u32::try_from(self.points.len()).context("too many USD vertices")?;
                entry.insert(index);
                self.indices.push(index);
                self.display.extend(display);
                Ok(true)
            }
        }
    }
}
type PointClip = (Vec<[f32; 1]>, Vec<Vec<[f32; 3]>>, Option<usize>);

#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct FaceMaterial {
    slot: usize,
    // Only uniform primvars add a color stream. The flag records whether the
    // faces in that stream need an alpha-blended fallback material.
    display_blend: Option<bool>,
}

struct CoarseFace {
    face: usize,
    slot: FaceMaterial,
    display: Option<[f32; 4]>,
    end: usize,
}

struct Refined {
    groups: BTreeMap<FaceMaterial, Primitive>,
    normal_targets: Vec<Vec<[f32; 3]>>,
}

#[derive(Default)]
struct MeshGeometry {
    primitives: Vec<(FaceMaterial, Value)>,
    weights: Option<motion::Track>,
    /// Blend shape sub-shapes drawn as morph targets, by reader index, and their names.
    shapes: Vec<usize>,
    names: Vec<String>,
    /// Whether every primitive carries joint influences, so a skin may bind.
    skinned: bool,
    losses: Vec<MeshLoss>,
}

/// One drawn occurrence of a mesh.
#[derive(Clone)]
pub(super) struct Bound {
    pub(super) mesh: usize,
    pub(super) weights: Option<motion::Track>,
    pub(super) shapes: Vec<usize>,
    pub(super) skinned: bool,
}

struct MeshLoss {
    code: &'static str,
    field: &'static str,
    reason: Cow<'static, str>,
}

impl MeshLoss {
    fn new(field: &'static str, reason: impl Into<Cow<'static, str>>) -> Self {
        Self { code: "usd_import", field, reason: reason.into() }
    }

    fn report(&self, input: &MeshInput<'_>, prim: usize) {
        super::loss_with_code(self.code, input.file, &input.scene.paths[prim], self.field, &self.reason);
    }
}

/// The retained subdivision planner needs whole polygons and shared USD point
/// indices. Subdivide this cage before partitioning its triangles by material.
#[derive(Default)]
struct Cage {
    sizes: Vec<u32>,
    indices: Vec<u32>,
    faces: Vec<usize>,
    corners: Vec<usize>,
    slots: Vec<FaceMaterial>,
    display: Vec<[f32; 4]>,
}

impl Cage {
    fn refine(
        mut self,
        input: &MeshInput<'_>,
        prim: usize,
        levels: u32,
        simple: bool,
        points: &[[f32; 3]],
        uv: Option<&Channel<2>>,
        motion: &mut Option<PointClip>,
        deformers: &mut Option<skel::Deformers>,
        dropped: &mut Vec<String>,
    ) -> Result<Refined> {
        use crate::subdivision::host_budget;
        use vork_limits::host::{Budget, Phase};
        use vork_mesh::{Layout, Plan};

        let stage = &input.scene.stage;
        let mut edges = HashMap::<[u32; 2], usize>::new();
        let mut valence = vec![0; points.len()];
        let mut offset = 0;
        for &size in &self.sizes {
            let face = &self.indices[offset..offset + size as usize];
            offset += face.len();
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                *edges.entry([a.min(b), a.max(b)]).or_default() += 1;
                valence[a as usize] += 1;
            }
        }
        let crease_fields = [c"creaseIndices", c"creaseLengths", c"creaseSharpnesses"];
        let corner_fields = [c"cornerIndices", c"cornerSharpnesses"];
        let (mut creases, invalid) = edge_creases(
            &stage.int_array(prim, crease_fields[0])?.unwrap_or_default(),
            &stage.int_array(prim, crease_fields[1])?.unwrap_or_default(),
            &stage.float_array(prim, crease_fields[2])?.unwrap_or_default(),
            &edges,
        );
        if invalid {
            dropped.push("invalid entries in creaseIndices, creaseLengths or creaseSharpnesses".into());
        }
        if simple && !creases.is_empty() {
            dropped.push("creaseIndices, creaseLengths and creaseSharpnesses (bilinear positions are linear)".into());
        }
        if stage.int_array(prim, corner_fields[0])?.is_some_and(|v| !v.is_empty())
            || stage.float_array(prim, corner_fields[1])?.is_some_and(|v| !v.is_empty())
        {
            dropped.push("cornerIndices and cornerSharpnesses".into());
        }
        let boundary = stage.token(prim, c"interpolateBoundary");
        let boundary = boundary.as_deref().unwrap_or("edgeAndCorner");
        if edges.iter().any(|([a, b], &uses)| {
            uses == 1 && match boundary {
                "edgeOnly" => false,
                "edgeAndCorner" => !simple && (valence[*a as usize] == 1 || valence[*b as usize] == 1),
                _ => true,
            }
        }) {
            dropped.push(format!("interpolateBoundary = \"{boundary}\" (using edgeOnly)"));
        }
        if !simple && self.sizes.contains(&3)
            && let Some(rule) = stage.token(prim, c"triangleSubdivisionRule")
            && rule != "catmullClark"
        {
            dropped.push(format!("triangleSubdivisionRule = \"{rule}\" (using catmullClark)"));
        }
        let mut uv_indices = Vec::new();
        let uv_sets = if let Some(uv) = uv {
            let mode = stage.token(prim, c"faceVaryingLinearInterpolation");
            let mode = mode.as_deref().unwrap_or("cornersPlus1");
            if uv.interpolation == "faceVarying" && mode != "cornersOnly" && !simple {
                dropped.push(format!("faceVaryingLinearInterpolation = \"{mode}\" (using cornersOnly for primvars:st)"));
            } else if matches!(uv.interpolation.as_str(), "vertex" | "varying") && !simple {
                dropped.push(format!("primvars:st interpolation = \"{}\" (using face-varying UV refinement)", uv.interpolation));
            }
            let mut start = 0;
            for (&face, &size) in self.faces.iter().zip(&self.sizes) {
                let end = start + size as usize;
                for (&corner, &point) in self.corners[start..end].iter().zip(&self.indices[start..end]) {
                    uv_indices.push(u32::try_from(uv.row(face, corner, point as usize)?)?);
                }
                start = end;
            }
            vec![(uv_indices.as_slice(), uv.values.as_slice())]
        } else {
            Vec::new()
        };
        if input.animate {
            for field in crease_fields {
                if stage.time_samples(prim, Some(field))?.len() > 1 {
                    dropped.push(format!("animated {} (using its stage-start value)", field.to_string_lossy()));
                }
            }
        }
        // USD's primvar rows and crease validation use the original point IDs.
        // Only the geometric planner and its input samples need a dense domain.
        if simple {
            creases.clear();
        }
        let mut used = Vec::new();
        let controls = if valence.contains(&0) {
            for (old, mapped) in valence.iter_mut().enumerate() {
                if *mapped != 0 {
                    *mapped = used.len();
                    used.push(old);
                }
            }
            for point in &mut self.indices {
                *point = valence[*point as usize] as u32;
            }
            for (edge, _) in &mut creases {
                *edge = edge.map(|i| valence[i as usize] as u32);
            }
            Cow::Owned(used.iter().map(|&i| points[i]).collect())
        } else {
            Cow::Borrowed(points)
        };

        let room = Budget::new(usize::try_from(host_budget()).unwrap_or(usize::MAX));
        let sizes = Some(self.sizes.as_slice());
        let layout = Layout::new_in(&room, controls.len(), &self.indices, sizes, &creases, levels, simple, true, &uv_sets)?;
        let corners = usize::try_from(layout.indices)?;
        let vertices = usize::try_from(layout.vertices)?;
        if let Some((times, samples, _)) = motion {
            // At most one normal row per triangle corner. Include the input
            // and refined deltas, and both the normal rows and GLB normals.
            ensure!(motion_fits(samples.len(), corners, points.len().saturating_add(vertices), times.len(), corners),
                "refining the baked USD point clip exceeds the mesh animation budget");
        }
        if let Some(deformers) = deformers.as_mut() {
            deformers.fit_shapes(input, prim, corners, points.len().saturating_add(vertices));
        }
        // Alongside the plan, allow for evaluated positions, normals, UVs and
        // their triangle-corner streams, including the copy into GLB.
        let mut streams = Phase::default();
        streams.array::<[u8; 80]>(corners)?;
        // Vertex deduplication keys include the display value.
        streams.array::<Option<[u32; 4]>>(corners)?;
        if !self.display.is_empty() {
            // The emitted color stream and its copy into the GLB buffer.
            streams.array::<[f32; 8]>(corners)?;
        }
        streams.array::<[u8; 48]>(vertices)?;
        let mut retained = streams.reserve(&room, "USD subdivision conversion streams")?;
        let (plan, mut uvs, corner_normals) =
            Plan::build_in_with_corner_normals(&room, &mut retained, &layout, &self.indices, sizes, &creases, &uv_sets)?;
        let positions = plan.evaluate(controls.as_ref());
        ensure!(positions.iter().flatten().all(|x| x.is_finite()), "nonfinite subdivision positions");
        let normals = corner_normals.evaluate(&positions, &plan.indices);
        let uv = uvs.pop();
        let mut groups = BTreeMap::<FaceMaterial, Primitive>::new();
        for (triangle, &face) in plan.primitive_ids.iter().enumerate() {
            let slot = self.slots[face as usize];
            let group = groups.entry(slot).or_default();
            let display = slot.display_blend.map(|_| self.display[face as usize]);
            for corner in triangle * 3..triangle * 3 + 3 {
                let index = plan.indices[corner];
                let row = corner_normals.rows[corner];
                // The planner's vertex index already distinguishes UV seams.
                if !group.corner(index, Some(row), None, display)? {
                    continue;
                }
                group.points.push(positions[index as usize]);
                group.normals.push(normals[row]);
                group.sources.push(index);
                if motion.is_some() {
                    group.normal_sources.push(row);
                }
                if let Some(uv) = &uv {
                    let [u, v] = uv[index as usize];
                    group.uvs.push([u, 1. - v]);
                }
            }
        }
        let mut normal_targets = Vec::new();
        if let Some((_, samples, _)) = motion {
            let mut refined_samples = Vec::with_capacity(samples.len());
            let mut deltas = Vec::with_capacity(used.len());
            for sample in samples.iter() {
                let delta = if used.is_empty() {
                    plan.evaluate(sample)
                } else {
                    deltas.clear();
                    deltas.extend(used.iter().map(|&i| sample[i]));
                    plan.evaluate(&deltas)
                };
                let posed = positions.iter().zip(&delta)
                    .map(|(&p, &d)| (Vec3::from(p) + Vec3::from(d)).to_array())
                    .collect::<Vec<_>>();
                ensure!(posed.iter().flatten().all(|x| x.is_finite())
                    && delta.iter().flatten().all(|x| x.is_finite()), "nonfinite subdivision point sample");
                let mut target = corner_normals.evaluate(&posed, &plan.indices);
                for (n, &base) in target.iter_mut().zip(&normals) {
                    *n = (Vec3::from(*n) - Vec3::from(base)).to_array();
                }
                normal_targets.push(target);
                refined_samples.push(delta);
            }
            *samples = refined_samples;
        }
        if let Some(deformers) = deformers {
            deformers.refine(input, prim, &plan, &used, corners, &room);
            if deformers.influences.is_some() {
                // Skinning is not linear in the control points: OpenUSD skins
                // the cage and refines the posed points; an asset skin cannot.
                dropped.push(
                    "skinning before subdivision (the refined surface is skinned with refined joint weights, so it can differ slightly from OpenUSD's subdivided skinned cage where a joint bends sharply)".into(),
                );
            }
        }
        Ok(Refined { groups, normal_targets })
    }
}

/// USD permits one sharpness per chain or one per edge across all chains.
fn edge_creases(
    indices: &[i32],
    lengths: &[i32],
    sharpness: &[f32],
    edges: &HashMap<[u32; 2], usize>,
) -> (Vec<([u32; 2], f32)>, bool) {
    let Some(total) = lengths.iter().try_fold(0usize, |sum, &len| {
        usize::try_from(len).ok().filter(|&n| n >= 2).and_then(|n| sum.checked_add(n))
    }) else {
        return (Vec::new(), true);
    };
    let per_chain = sharpness.len() == lengths.len();
    if total != indices.len() || (!per_chain && sharpness.len() != total - lengths.len()) {
        return (Vec::new(), true);
    }
    let mut invalid = false;
    let mut creases = BTreeMap::<[u32; 2], f32>::new();
    let (mut point, mut edge) = (0, 0);
    for (chain, &len) in lengths.iter().enumerate() {
        let end = point + len as usize;
        for pair in indices[point..end].windows(2) {
            let weight = sharpness[if per_chain { chain } else { edge }];
            edge += 1;
            let [a, b] = [pair[0].min(pair[1]) as u32, pair[0].max(pair[1]) as u32];
            if weight.is_nan() || weight < 0. || a == b || !edges.contains_key(&[a, b]) {
                invalid = true;
            } else if weight > 0. {
                let entry = creases.entry([a, b]).or_default();
                *entry = entry.max(weight.min(10.));
            }
        }
        point = end;
    }
    (creases.into_iter().collect(), invalid)
}

/// Faces with no triangles. Render and warn: one bad face never refuses the
/// asset; each mesh reports how many it dropped and why.
#[derive(Default)]
struct Unusable {
    degenerate: usize,
    twisted: usize,
    corners: Vec<u32>,
    /// One posed copy of the face being judged, reused for every pose.
    pose: Vec<[f32; 3]>,
}

/// The poses one face is judged at: the stage start, then, for an animated
/// face, each key of its point clip and the midpoint of each span between
/// keys. Weights blend neighbouring keys linearly, so a triangle's edge cross
/// product is quadratic over a span: one with no area at both keys and the
/// midpoint has none anywhere between them.
///
/// Poses are made one at a time into one buffer, so judging a face holds its
/// corners once however many keys the clip has (audit 366-4).
#[derive(Clone, Copy)]
struct Poses<'a> {
    /// The face's corner points at the stage start.
    start: &'a [[f32; 3]],
    indices: &'a [i32],
    /// The clip's point deltas per key, and which key is the stage start (it
    /// has no delta).
    clip: Option<(&'a [Vec<[f32; 3]>], Option<usize>)>,
}
impl<'a> Poses<'a> {
    fn count(&self) -> usize {
        self.clip.map_or(1, |(samples, base)| {
            let keys = samples.len() + usize::from(base.is_some());
            1 + keys + keys.saturating_sub(1)
        })
    }

    /// Pose `number`: 0 is the stage start, then each key followed by the
    /// midpoint to the next key. Made in `out` unless it is the stage start.
    fn at<'b>(&self, number: usize, out: &'b mut Vec<[f32; 3]>) -> &'b [[f32; 3]]
    where
        'a: 'b,
    {
        let Some((samples, base)) = self.clip.filter(|_| number > 0) else {
            return self.start;
        };
        // The delta of one point at one key; the stage-start key has none.
        let delta = |key: usize, point: usize| match base {
            Some(base) if key == base => Vec3::ZERO,
            Some(base) if key > base => Vec3::from(samples[key - 1][point]),
            _ => Vec3::from(samples[key][point]),
        };
        let (key, middle) = ((number - 1) / 2, (number - 1) % 2 == 1);
        out.clear();
        for (&corner, &point) in self.start.iter().zip(self.indices) {
            let point = point as usize;
            let offset = if middle {
                (delta(key, point) + delta(key + 1, point)) * 0.5
            } else {
                delta(key, point)
            };
            out.push((Vec3::from(corner) + offset).to_array());
        }
        out
    }
}

impl Unusable {
    /// Triangles of one face as corner indices, written to `triangles`; false
    /// when the face is dropped. A face is dropped only when none of its
    /// `poses` triangulates it, so an animated face that starts collinear and
    /// opens later, or only between keys, is kept; at a zero-area pose it draws
    /// nothing. The first pose that triangulates ends the search.
    ///
    /// Repeated corners (the same index twice in a row, or on a static face the
    /// same position) collapse first, so a quad with a doubled corner draws as
    /// its triangle. Animated corners that meet at one pose may part at
    /// another, so an animated face first takes the first pose that
    /// triangulates all its distinct indices; collapsing by position is the
    /// fallback when none does.
    fn triangulate(&mut self, poses: Poses<'_>, triangles: &mut Vec<u32>) -> bool {
        let indices = poses.indices;
        // Audit 322: a face of fewer than three corners, zero included, has no
        // pose to try.
        if indices.len() < 3 {
            triangles.clear();
            self.degenerate += 1;
            return false;
        }
        let count = poses.count();
        let mut pose = std::mem::take(&mut self.pose);
        let kept = 'judged: {
            if count > 1 {
                for number in 0..count {
                    let polygon = poses.at(number, &mut pose);
                    if self.attempt(polygon, |a, b| indices[a] == indices[b], triangles).is_ok() {
                        break 'judged true;
                    }
                }
            }
            let mut first = None;
            for number in 0..count {
                let polygon = poses.at(number, &mut pose);
                match self.attempt(polygon, |a, b| polygon[a] == polygon[b], triangles) {
                    Ok(()) => break 'judged true,
                    Err(error) => {
                        first.get_or_insert(error);
                    }
                }
            }
            match first {
                Some(crate::polygon::Unusable::Twisted) => self.twisted += 1,
                _ => self.degenerate += 1,
            }
            false
        };
        self.pose = pose;
        kept
    }

    /// Triangulate one pose of a face after collapsing consecutive corners that
    /// `same` judges repeated.
    fn attempt(
        &mut self,
        polygon: &[[f32; 3]],
        same: impl Fn(usize, usize) -> bool,
        triangles: &mut Vec<u32>,
    ) -> Result<(), crate::polygon::Unusable> {
        triangles.clear();
        let corners = &mut self.corners;
        corners.clear();
        for corner in 0..polygon.len() {
            if corners.last().is_none_or(|&last| !same(last as usize, corner)) {
                corners.push(corner as u32);
            }
        }
        while corners.len() > 1 && same(corners[0] as usize, corners[corners.len() - 1] as usize) {
            corners.pop();
        }
        match corners[..] {
            [_, _, _] => {
                // The ear clipper's test for its last triangle, without its buffers.
                let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(polygon[corners[i] as usize]));
                let wide = (b.as_dvec3() - a.as_dvec3()).cross(c.as_dvec3() - a.as_dvec3());
                let narrow = (b - a).cross(c - a);
                if wide.is_finite() && narrow.is_finite() && narrow.as_dvec3().dot(wide) > 0. {
                    triangles.extend_from_slice(corners);
                    Ok(())
                } else {
                    Err(crate::polygon::Unusable::Degenerate("degenerate triangle"))
                }
            }
            _ if corners.len() < 3 => Err(crate::polygon::Unusable::Degenerate("fewer than three distinct corners")),
            _ => crate::polygon::clip(polygon, corners, triangles),
        }
    }

    fn loss(&self, faces: usize) -> Option<MeshLoss> {
        let dropped = self.degenerate + self.twisted;
        if dropped == 0 {
            return None;
        }
        let mut why = Vec::new();
        if self.degenerate > 0 {
            why.push(format!("{} degenerate (no area, or fewer than three distinct corners)", self.degenerate));
        }
        if self.twisted > 0 {
            why.push(format!("{} twisted or self-intersecting (no triangulation keeps one facing)", self.twisted));
        }
        Some(MeshLoss::new(
            "faceVertexIndices",
            format!(
                "Dropped {dropped} of {faces} polygons: {}.",
                why.join(", ")
            ),
        ))
    }
}

/// Bytes of point animation one mesh may carry.
const MOTION_BUDGET: usize = 128 << 20;

/// Whether a point clip fits the budget: per delta target, the input point
/// deltas, the emitted corner deltas and the weight keys. Refined clips also
/// carry evaluated normal rows and a GLB normal target. The input is bounded
/// before the samples are read, with no corners; the emitted corners are
/// charged once topology has kept them.
pub(super) fn motion_fits(targets: usize, corners: usize, points: usize, keys: usize, normal_rows: usize) -> bool {
    let normal_bytes = if normal_rows == 0 { 0 } else { normal_rows.saturating_add(corners).saturating_mul(12) };
    targets.saturating_mul(
        corners
            .saturating_mul(36)
            .saturating_add(points.saturating_mul(12))
            .saturating_add(keys.saturating_mul(4))
            .saturating_add(normal_bytes),
    ) <= MOTION_BUDGET
}

/// The normals a mesh draws with: an authored `primvars:normals` (which may be
/// indexed) takes precedence over the built-in `normals` attribute, as in OpenUSD.
fn normal_field(stage: &Stage, prim: usize) -> &'static CStr {
    if stage.authored(prim, c"primvars:normals") {
        c"primvars:normals"
    } else {
        c"normals"
    }
}

fn mesh_normals(
    stage: &Stage,
    prim: usize,
    field: &CStr,
    faces: &[CoarseFace],
    corners: &[usize],
    indices: &[i32],
) -> Result<Option<Channel<3>>> {
    let normals = channel::<3>(
        stage,
        prim,
        field,
        stage.float3_array(prim, field)?,
        if field == c"normals" { c"normals:indices" } else { c"primvars:normals:indices" },
    )?;
    if let Some(normals) = &normals {
        let mut start = 0;
        for face in faces {
            for &corner in &corners[start..face.end] {
                let normal = normals.sample(face.face, corner, indices[corner] as usize)?;
                ensure!(normal != [0.; 3], "zero-length normal");
            }
            start = face.end;
        }
    }
    Ok(normals)
}

/// Whether a face names at least three points and can have area at some pose.
fn spans_three_points(indices: &[i32]) -> bool {
    let Some(&a) = indices.first() else {
        return false;
    };
    let Some(&b) = indices.iter().find(|&&i| i != a) else {
        return false;
    };
    indices.iter().any(|&i| i != a && i != b)
}

pub(super) struct MeshInput<'a> {
    pub(super) scene: &'a Scene,
    pub(super) file: &'a Path,
    pub(super) conversion: DMat4,
    pub(super) time: f64,
    pub(super) rate: f64,
    pub(super) animate: bool,
}

impl MeshInput<'_> {
    fn emit(
        &self,
        prim: usize,
        kind: &str,
        geometry: &mut Geometry,
        subsets: &[usize],
        bindings: &[Option<usize>],
        uniform_owners: Option<[Option<usize>; 2]>,
        st_owner: Option<usize>,
        skinning: Option<&vork_usd::Skinning>,
        soft_bound: bool,
    ) -> Result<MeshGeometry> {
        let stage = &self.scene.stage;
        let conversion = self.conversion;
        let (raw, counts, indices, generated_normals) = if kind == "Mesh" {
            let raw = stage.float3_array(prim, c"points")?.unwrap_or_default();
            if raw.is_empty() {
                let later = stage.time_samples(prim, Some(c"points"))?
                    .into_iter()
                    .any(|time| time > self.time);
                let reason = if later {
                    "Skipping the mesh draw because points are empty at stage start. Later point samples are authored. Bake a take that starts with drawable points."
                } else {
                    "Skipping the mesh draw because it has no points. Author points to make it drawable."
                };
                return Ok(MeshGeometry {
                    losses: vec![MeshLoss::new("points", reason)],
                    ..Default::default()
                });
            }
            let counts = stage.int_array(prim, c"faceVertexCounts")?;
            let indices = stage.int_array(prim, c"faceVertexIndices")?;
            if counts.as_ref().is_none_or(Vec::is_empty) && indices.as_ref().is_none_or(Vec::is_empty) {
                return Ok(MeshGeometry {
                    losses: vec![MeshLoss::new("faceVertexCounts", "Skipping the mesh draw because it has no faces at stage start. Author faces at the start of the take to make it drawable.")],
                    ..Default::default()
                });
            }
            (raw, counts.context("missing face counts")?, indices.context("missing face indices")?, None)
        } else {
            let Some(shape) = gprim::read(self, prim, kind)? else {
                return Ok(MeshGeometry::default());
            };
            (shape.points, shape.counts, shape.indices, Some(Channel {
                values: shape.normals,
                indices: None,
                interpolation: "faceVarying".into(),
            }))
        };
        let points = raw
            .chunks_exact(3)
            .map(|p| {
                conversion
                    .transform_point3(DVec3::new(p[0] as _, p[1] as _, p[2] as _))
                    .as_vec3()
                    .to_array()
            })
            .collect::<Vec<_>>();
        ensure!(
            points.iter().flatten().all(|v| v.is_finite()),
            "nonfinite USD points"
        );
        let holes = stage
            .int_array(prim, c"holeIndices")?
            .unwrap_or_default()
            .into_iter()
            .collect::<std::collections::HashSet<_>>();
        let uv = st_owner
            .map(|owner| {
                let mut values = stage.float2_array(owner, ST)?;
                // A constant primvar can be a scalar float2 or an array.
                if values.is_none() && stage.interpolation(owner, ST).as_deref() == Some("constant") {
                    values = stage.numeric_components(owner, ST)?
                        .filter(|values| values.len() == 2)
                        .map(|values| values.into_iter().map(|v| v as f32).collect());
                }
                channel::<2>(
                    stage,
                    owner,
                    ST,
                    values,
                    c"primvars:st:indices",
                )
            })
            .transpose()?
            .flatten();
        let reverse = stage.token(prim, c"orientation").as_deref() == Some("leftHanded");
        let mut losses = Vec::new();
        let level_field = c"vork:subdivisionLevel";
        // USD's scheme selects the subdivision rules. Refinement is a separate
        // choice, and defaults to the control cage as in Hydra at low complexity.
        let levels = if kind == "Mesh" && stage.authored(prim, level_field) {
            match stage.number(prim, level_field) {
                Some(level) if (0. ..=f64::from(i32::MAX)).contains(&level)
                    && level.fract() == 0.
                    && stage.field_type(prim, level_field).as_deref() == Some("int") => level as u32,
                _ => {
                    losses.push(MeshLoss::new("vork:subdivisionLevel",
                        "Showing the control cage. Author a nonnegative uniform int for the subdivision level."));
                    0
                }
            }
        } else {
            0
        };
        let scheme = (levels > 0).then(|| stage.token(prim, c"subdivisionScheme")).flatten();
        let scheme = if levels == 0 { "none" } else { scheme.as_deref().unwrap_or("catmullClark") };
        let mut dropped = Vec::new();
        let mut cage = match scheme {
            "none" => None,
            "catmullClark" | "bilinear" if !soft_bound => Some(Cage::default()),
            "catmullClark" | "bilinear" => {
                dropped.push("the simulation-bound visual mesh needs its original control points".into());
                None
            }
            _ => {
                dropped.push(format!("subdivisionScheme = \"{scheme}\" is unsupported"));
                None
            }
        };
        let mut slots = vec![0; counts.len()];
        for (index, &subset) in subsets.iter().enumerate() {
            let faces = stage.int_array(subset, c"indices")
                .with_context(|| format!("read material subset {}", self.scene.paths[subset]))?;
            for face in faces.unwrap_or_default() {
                *slots
                    .get_mut(usize::try_from(face)?)
                    .context("material subset outside mesh")? = index + 1;
            }
        }
        let mut deformers =
            skinning.map(|skinning| skel::Deformers::read(self, prim, skinning, points.len()));
        let shaped = deformers.as_ref().is_some_and(|d| !d.shapes.is_empty());
        // Point samples come first: a face is judged at every pose it takes.
        let mut motion = if self.animate && kind == "Mesh" && !shaped {
            self.point_samples(prim, &raw, &counts, &indices, &mut losses)?
        } else {
            None
        };
        if self.animate && shaped && stage.time_samples(prim, Some(c"points"))?.len() > 1 {
            losses.push(MeshLoss::new(
                "points",
                "Showing the stage-start points beneath the blend shapes: animated points and blend shapes on one prim are not combined.",
            ));
        }
        let mut coarse_faces = Vec::new();
        let mut coarse_corners = Vec::new();
        let mut display = None;
        let mut unusable = Unusable::default();
        let (mut corners, mut triangles) = (Vec::new(), Vec::new());
        let mut start = 0usize;
        for (face, &count) in counts.iter().enumerate() {
            let n = usize::try_from(count)?;
            let end = start.checked_add(n).context("USD face overflow")?;
            let face_indices = indices
                .get(start..end)
                .context("USD face exceeds index array")?;
            if !holes.contains(&(face as i32)) {
                corners.clear();
                for &i in face_indices {
                    corners.push(*points.get(i as usize).context("USD face index out of bounds")?);
                }
                // Most animated faces triangulate at the stage start; only the
                // rest are posed at each key and between keys.
                let clip = match &motion {
                    Some((_, samples, base)) if spans_three_points(face_indices) => {
                        Some((samples.as_slice(), *base))
                    }
                    _ => None,
                };
                let usable = unusable.triangulate(
                    Poses {
                        start: &corners,
                        indices: face_indices,
                        clip,
                    },
                    &mut triangles,
                );
                if !usable {
                    start = end;
                    continue;
                }
                let slot = slots[face];
                let face_display = uniform_owners
                    .filter(|_| bindings[slot].is_none())
                    .and_then(|owners| {
                        display.get_or_insert_with(|| display::Display::read(stage, owners, &mut losses)).sample(face)
                    });
                let slot = FaceMaterial { slot, display_blend: face_display.map(|rgba| rgba[3] < 1.) };
                if let Some(cage) = &mut cage {
                    if let Some(rgba) = face_display {
                        cage.display.resize(cage.slots.len(), [1.; 4]);
                        cage.display.push(rgba);
                    }
                    let corners = &unusable.corners;
                    let order = (0..corners.len()).map(|i| {
                        if reverse && i != 0 { corners.len() - i } else { i }
                    });
                    cage.sizes.push(corners.len() as u32);
                    cage.slots.push(slot);
                    for i in order {
                        let corner = corners[i] as usize;
                        cage.indices.push(face_indices[corner] as u32);
                        cage.corners.push(start + corner);
                    }
                    cage.faces.push(face);
                }
                for triangle in triangles.chunks_exact(3) {
                    let order = if reverse { [0, 2, 1] } else { [0, 1, 2] };
                    coarse_corners.extend(order.map(|i| start + triangle[i] as usize));
                }
                coarse_faces.push(CoarseFace { face, slot, display: face_display, end: coarse_corners.len() });
            }
            start = end;
        }
        ensure!(
            start == indices.len(),
            "USD face counts do not consume all indices"
        );
        if let Some(display) = display {
            display.record_invalid(&mut losses);
        }
        losses.extend(unusable.loss(counts.len()));
        let refined = cage.filter(|cage| !cage.sizes.is_empty()).and_then(|cage| {
            match cage.refine(self, prim, levels, scheme == "bilinear", &points, uv.as_ref(), &mut motion, &mut deformers, &mut dropped) {
                Ok(refined) => Some(refined),
                Err(error) => {
                    dropped.push(format!("subdivision could not be evaluated ({error:#})"));
                    None
                }
            }
        });

        let field = normal_field(stage, prim);
        let field_name = field.to_str().unwrap();
        let normal = match mesh_normals(stage, prim, field, &coarse_faces, &coarse_corners, &indices) {
            Err(error) => {
                losses.push(MeshLoss {
                    code: "usd_invalid_normals",
                    field: field_name,
                    reason: format!("Dropped invalid USD normals ({error:#}). Using geometry normals.").into(),
                });
                generated_normals
            }
            Ok(normal) => normal.or(generated_normals),
        };
        let is_refined = refined.is_some();
        let (groups, normal_targets) = if let Some(refined) = refined {
            if normal.is_some() {
                dropped.push(format!("{field_name} (using subdivision normals)"));
            }
            (refined.groups, refined.normal_targets)
        } else {
            if motion.is_some() && normal.is_some()
                && stage.time_samples(prim, Some(field)).is_ok_and(|times| times.len() > 1)
            {
                losses.push(MeshLoss::new(
                    field_name,
                    "Showing stage-start normals on the animated mesh. Bake deformation with evaluated normals.",
                ));
            }
            let mut groups = BTreeMap::<FaceMaterial, Primitive>::new();
            let mut start = 0;
            for face in coarse_faces {
                let group = groups.entry(face.slot).or_default();
                for &corner in &coarse_corners[start..face.end] {
                    let point = indices[corner] as u32;
                    let index = point as usize;
                    let normal_row = normal.as_ref().map(|n| n.row(face.face, corner, index)).transpose()?;
                    let uv_row = uv.as_ref().map(|uv| uv.row(face.face, corner, index)).transpose()?;
                    if !group.corner(point, normal_row, uv_row, face.display)? {
                        continue;
                    }
                    group.points.push(points[index]);
                    group.sources.push(point);
                    if let Some((normal, row)) = normal.as_ref().zip(normal_row) {
                        let row = Vec3::from(*normal.values.get(row).context("missing USD attribute row")?).as_dvec3();
                        group.normals.push(conversion.transform_vector3(row).normalize_or_zero().as_vec3().to_array());
                    }
                    if let Some((uv, row)) = uv.as_ref().zip(uv_row) {
                        let [u, v] = *uv.values.get(row).context("missing USD attribute row")?;
                        group.uvs.push([u, 1. - v]);
                    }
                }
                start = face.end;
            }
            (groups, Vec::new())
        };
        if !dropped.is_empty() {
            let outcome = if groups.is_empty() {
                "No drawable polygons remain. Omitted USD subdivision settings"
            } else if is_refined {
                "Using subdivision with these omitted or substituted USD settings"
            } else {
                "Showing the control cage"
            };
            losses.push(MeshLoss {
                code: "usd_subdivision",
                field: "subdivisionScheme",
                reason: format!("{outcome}: {}.", dropped.join("; ")).into(),
            });
        }
        let mut motion = motion.filter(|_| !groups.is_empty());
        if let Some((times, samples, _)) = &motion
            && !is_refined
        {
            // A consumer may still expand the corners to generate flat normals.
            let corners = groups.values().map(|group| group.indices.len()).sum::<usize>();
            if !motion_fits(samples.len(), corners, points.len(), times.len(), 0) {
                losses.push(MeshLoss::new(
                    "points",
                    "Showing the stage-start pose. The baked USD point clip exceeds the mesh animation budget.",
                ));
                motion = None;
            }
        }
        if let Some(deformers) = deformers.as_mut()
            && !is_refined
        {
            // As for the point clip, a consumer may expand the corners.
            let corners = groups.values().map(|group| group.indices.len()).sum::<usize>();
            deformers.fit_shapes(self, prim, corners, points.len());
        }
        let influences = deformers.as_ref().and_then(|d| d.influences.as_ref());
        let shapes = deformers.as_ref().map_or(&[][..], |d| d.shapes.as_slice());
        let mut primitives = Vec::new();
        for (slot, group) in groups {
            let mut attr = json!({"POSITION":geometry.attribute(&group.points,"VEC3",true)});
            if !group.normals.is_empty() {
                attr["NORMAL"] = json!(geometry.attribute(&group.normals, "VEC3", false));
            }
            if !group.uvs.is_empty() {
                attr["TEXCOORD_0"] = json!(geometry.attribute(&group.uvs, "VEC2", false));
            }
            if let Some(influences) = influences {
                for (set, (joints, weights)) in influences.sets(&group.sources).into_iter().enumerate() {
                    attr[format!("JOINTS_{set}")] = json!(geometry.joints(&joints));
                    attr[format!("WEIGHTS_{set}")] = json!(geometry.attribute(&weights, "VEC4", false));
                }
            }
            if !group.display.is_empty() {
                attr["COLOR_0"] = json!(geometry.attribute(&group.display, "VEC4", false));
            }
            let mut primitive = json!({"attributes":attr,"indices":geometry.indices(&group.indices)});
            // Unit tests map emitted vertices back to their USD points.
            if soft_bound || cfg!(test) {
                primitive["extras"] = json!({"source_points":group.sources});
            }
            if !shapes.is_empty() {
                let targets = shapes
                    .iter()
                    .map(|shape| {
                        let rows = |values: &[[f32; 3]]| {
                            group.sources.iter().map(|&i| values[i as usize]).collect::<Vec<_>>()
                        };
                        let mut target =
                            json!({"POSITION":geometry.attribute(&rows(&shape.positions), "VEC3", true)});
                        // Normal offsets displace authored normals only.
                        if let Some(normals) = shape.normals.as_deref().filter(|_| !group.normals.is_empty()) {
                            target["NORMAL"] = json!(geometry.attribute(&rows(normals), "VEC3", false));
                        }
                        target
                    })
                    .collect::<Vec<_>>();
                primitive["targets"] = json!(targets);
            } else if let Some((_, samples, _)) = &motion {
                let targets = samples
                    .iter()
                    .enumerate()
                    .map(|(target, sample)| {
                        let deltas = group
                            .sources
                            .iter()
                            .map(|&i| sample[i as usize])
                            .collect::<Vec<_>>();
                        let mut attrs = json!({"POSITION":geometry.attribute(&deltas, "VEC3", true)});
                        if let Some(normals) = normal_targets.get(target) {
                            let deltas = group.normal_sources.iter().map(|&row| normals[row]).collect::<Vec<_>>();
                            attrs["NORMAL"] = json!(geometry.attribute(&deltas, "VEC3", false));
                        }
                        attrs
                    })
                    .collect::<Vec<_>>();
                primitive["targets"] = json!(targets);
            }
            primitives.push((slot, primitive));
        }
        let weights = motion.map(|(times, samples, base_index)| {
            // The base pose already represents zero weights. Every remaining
            // sample has one delta target, and linear weights blend its neighbors.
            let mut weights = vec![[0.]; times.len() * samples.len()];
            for (target, key) in (0..times.len())
                .filter(|&key| Some(key) != base_index)
                .enumerate()
            {
                weights[key * samples.len() + target] = [1.];
            }
            motion::Track::new(geometry, &times, &weights, "SCALAR", "weights")
        });
        Ok(MeshGeometry {
            primitives,
            weights,
            shapes: shapes.iter().map(|shape| shape.sub_shape).collect(),
            names: shapes.iter().map(|shape| shape.name.clone()).collect(),
            skinned: influences.is_some(),
            losses,
        })
    }

    fn point_samples(
        &self,
        prim: usize,
        base: &[f32],
        counts: &[i32],
        indices: &[i32],
        losses: &mut Vec<MeshLoss>,
    ) -> Result<Option<PointClip>> {
        let stage = &self.scene.stage;
        let field = c"points";
        let topology = [
            (c"faceVertexCounts", Some(counts.to_vec())),
            (c"faceVertexIndices", Some(indices.to_vec())),
            (c"holeIndices", stage.int_array(prim, c"holeIndices")?),
        ];
        let evaluated = (|| {
            for (field, base) in topology {
                for t in stage.time_samples(prim, Some(field))? {
                    stage.set_time(t);
                    if stage.int_array(prim, field)? != base {
                        losses.push(MeshLoss::new(
                            "topology",
                            "Showing the stage-start pose. Bake topology-varying geometry to a take.",
                        ));
                        return Ok(None);
                    }
                }
            }
            let mut times = motion::samples(stage.time_samples(prim, Some(field))?);
            if times.is_empty() || (times.len() == 1 && self.time >= 0.) {
                return Ok(None);
            }
            // Represent the rest pose without a delta whenever the stage start
            // lies on the clip's nonnegative clock.
            if self.time >= 0. && !times.contains(&self.time) {
                times.push(self.time);
                times.sort_by(f64::total_cmp);
            }
            let base_index = times.iter().position(|&time| time == self.time);
            let targets = times.len() - usize::from(base_index.is_some());
            if !motion_fits(targets, 0, base.len() / 3, times.len(), 0) {
                losses.push(MeshLoss::new(
                    "points",
                    "Showing the stage-start pose. The baked USD point clip exceeds the mesh animation budget.",
                ));
                return Ok(None);
            }
            let mut samples = Vec::with_capacity(targets);
            for (key, &time) in times.iter().enumerate() {
                if Some(key) == base_index {
                    continue;
                }
                stage.set_time(time);
                let Some(points) = stage
                    .float3_array(prim, field)?
                    .filter(|p| p.len() == base.len())
                else {
                    losses.push(MeshLoss::new(
                        "points",
                        "Showing the stage-start pose. Bake point samples with changing point counts to a take.",
                    ));
                    return Ok(None);
                };
                let deltas = points
                    .chunks_exact(3)
                    .zip(base.chunks_exact(3))
                    .map(|(p, b)| {
                        let delta = DVec3::new(
                            f64::from(p[0]) - f64::from(b[0]),
                            f64::from(p[1]) - f64::from(b[1]),
                            f64::from(p[2]) - f64::from(b[2]),
                        );
                        self.conversion
                            .transform_vector3(delta)
                            .as_vec3()
                            .to_array()
                    })
                    .collect::<Vec<_>>();
                ensure!(
                    deltas.iter().flatten().all(|v| v.is_finite()),
                    "nonfinite USD point sample"
                );
                samples.push(deltas);
            }
            Ok(Some((
                motion::seconds(&times, self.rate)?,
                samples,
                base_index,
            )))
        })();
        stage.set_time(self.time);
        match evaluated {
            Ok(samples) => Ok(samples),
            Err(error) => {
                losses.push(MeshLoss::new(
                    "points",
                    format!(
                        "Showing the stage-start pose. Could not bake USD mesh motion ({error:#})."
                    ),
                ));
                Ok(None)
            }
        }
    }
}

#[derive(Clone, Eq, Hash, PartialEq)]
struct MeshSource {
    prototype: String,
    soft_bound: bool,
    // Occurrences can share topology but inherit coordinates from different roots.
    st_owner: Option<String>,
    // Only uniform display opinions affect vertex data and partition geometry.
    // Constant display is resolved per occurrence during material binding.
    uniform_display: Option<[Option<String>; 2]>,
    unbound: Vec<bool>,
}

#[derive(Default)]
pub(super) struct Meshes {
    sources: HashMap<MeshSource, MeshGeometry>,
    bound: HashMap<(MeshSource, Vec<Option<usize>>), usize>,
    occurrences: HashMap<(usize, bool), Option<Bound>>,
}

impl Meshes {
    pub(super) fn bind(
        &mut self,
        input: &MeshInput<'_>,
        prim: usize,
        kind: &str,
        geometry: &mut Geometry,
        materials: &HashMap<String, usize>,
        shading: &mut shading::Shading,
        subsets: &[usize],
        skinning: Option<&vork_usd::Skinning>,
        soft_bound: bool,
    ) -> Result<Option<Bound>> {
        let occurrence = (prim, soft_bound);
        if let Some(bound) = self.occurrences.get(&occurrence) {
            return Ok(bound.clone());
        }
        let stage = &input.scene.stage;
        let prototype = |id: usize| stage.prototype_path(id)
            .unwrap_or_else(|| input.scene.paths[id].clone());
        let material = |prim| {
            stage
                .material(prim, c"full")
                .and_then(|path| materials.get(&path).copied())
        };
        let base = material(prim);
        let bindings = std::iter::once(base)
            .chain(subsets.iter().map(|&subset| material(subset).or(base)))
            .collect::<Vec<_>>();
        let owners = if bindings.iter().any(Option::is_none) {
            display::owners(input.scene, prim)
        } else {
            [None; 2]
        };
        let uniform = display::has_uniform(stage, owners);
        let st_owner = primvar_owner(input.scene, prim, ST);
        let source = MeshSource {
            // A skinned occurrence keeps its own streams: its binding may be
            // inherited from outside the prototype it shares.
            prototype: if skinning.is_some() { input.scene.paths[prim].clone() } else { prototype(prim) },
            soft_bound,
            st_owner: st_owner.map(prototype),
            uniform_display: uniform.then(|| owners.map(|owner| owner.map(prototype))),
            unbound: if uniform {
                bindings.iter().map(Option::is_none).collect()
            } else {
                Vec::new()
            },
        };
        if !self.sources.contains_key(&source) {
            let mesh = input.emit(
                prim, kind, geometry, subsets, &bindings, uniform.then_some(owners), st_owner, skinning, soft_bound,
            )?;
            self.sources.insert(source.clone(), mesh);
        }
        let mesh = &self.sources[&source];
        for notice in &mesh.losses {
            notice.report(input, prim);
        }
        if mesh.primitives.is_empty() {
            self.occurrences.insert(occurrence, None);
            return Ok(None);
        }
        let double_sided = stage.number(prim, c"doubleSided").map_or(kind == "Plane", |value| value != 0.);
        let has_st = mesh.primitives[0].1["attributes"].get("TEXCOORD_0").is_some();
        let constant = if !uniform
            && owners.iter().any(Option::is_some)
            && mesh.primitives.iter().any(|(face, _)| bindings[face.slot].is_none())
        {
            let mut losses = Vec::new();
            let mut display = display::Display::read(stage, owners, &mut losses);
            let rgba = display.sample(0);
            display.record_invalid(&mut losses);
            for notice in &losses {
                notice.report(input, prim);
            }
            rgba
        } else {
            None
        };
        let mut missing_st = false;
        let effective = mesh.primitives.iter().map(|(face, _)| {
            if let Some(source) = bindings[face.slot] {
                let (variant, fallback) = shading.variant(source, has_st, double_sided)?;
                missing_st |= fallback;
                Ok(Some(variant))
            } else if let Some(blend) = face.display_blend {
                Ok(Some(shading.display_material([1_f32.to_bits(); 4], blend, double_sided)))
            } else if let Some(rgba) = constant.or(double_sided.then_some([1.; 4])) {
                Ok(Some(shading.display_material(rgba.map(f32::to_bits), rgba[3] < 1., double_sided)))
            } else {
                Ok(None)
            }
        }).collect::<Result<Vec<_>>>()?;
        if missing_st {
            visible_loss(input.file, &input.scene.paths[prim], c"primvars:st",
                "Using the texture readers' fallback coordinates. Author primvars:st to map the textures.");
        }
        let index = *self.bound.entry((source, effective.clone())).or_insert_with(|| {
            let primitives = mesh.primitives.iter().zip(effective).map(|((_, primitive), material)| {
                let mut primitive = primitive.clone();
                if let Some(material) = material {
                    primitive["material"] = json!(material);
                }
                primitive
            }).collect::<Vec<_>>();
            let index = geometry.meshes.len();
            let mut json = json!({"primitives":primitives});
            if !mesh.names.is_empty() {
                json["extras"] = json!({"targetNames":mesh.names});
            }
            geometry.meshes.push(json);
            index
        });
        let binding = Bound {
            mesh: index,
            weights: mesh.weights,
            shapes: mesh.shapes.clone(),
            skinned: mesh.skinned,
        };
        self.occurrences.insert(occurrence, Some(binding.clone()));
        Ok(Some(binding))
    }
}

#[cfg(test)]
mod tests {
    use super::{motion_fits, spans_three_points, Poses, Unusable, MOTION_BUDGET};
    use glam::Vec3;

    /// One static face whose corners are `indices`.
    fn still<'a>(indices: &'a [i32], start: &'a [[f32; 3]]) -> Poses<'a> {
        Poses { start, indices, clip: None }
    }

    /// One static face whose corners are distinct indices.
    fn face(faces: &mut Unusable, polygon: &[[f32; 3]], triangles: &mut Vec<u32>) -> bool {
        let indices = (0..polygon.len() as i32).collect::<Vec<_>>();
        faces.triangulate(still(&indices, polygon), triangles)
    }

    /// A face of points 0..n at the stage start (the first key) and at one
    /// later key.
    fn animated(faces: &mut Unusable, start: &[[f32; 3]], later: &[[f32; 3]], triangles: &mut Vec<u32>) -> bool {
        let indices = (0..start.len() as i32).collect::<Vec<_>>();
        let deltas = later.iter().zip(start).map(|(&l, &s)| (Vec3::from(l) - Vec3::from(s)).to_array());
        let samples = vec![deltas.collect::<Vec<_>>()];
        faces.triangulate(Poses { start, indices: &indices, clip: Some((&samples, Some(0))) }, triangles)
    }

    #[test]
    fn unusable_faces_are_counted_and_repeated_corners_collapse() {
        let mut faces = Unusable::default();
        let mut triangles = Vec::new();
        let square = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        assert!(face(&mut faces, &square, &mut triangles));
        assert_eq!(triangles.len(), 6);
        // A doubled corner, by position, draws as the remaining triangle.
        let doubled = [[0., 0., 0.], [1., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        assert!(face(&mut faces, &doubled, &mut triangles));
        let mut kept = triangles.clone();
        kept.sort_unstable();
        assert_eq!(kept, [0, 1, 3]);
        // A doubled corner by index on a static face, the same way.
        assert!(faces.triangulate(still(&[0, 1, 1, 3], &doubled), &mut triangles));
        // Poly Haven book_encyclopedia_set_01: corners coincide in pairs.
        let pairs = [[0., 0., 0.], [0., 1., 0.], [0., 1., 0.], [0., 0., 0.]];
        assert!(!face(&mut faces, &pairs, &mut triangles));
        assert!(triangles.is_empty());
        assert!(!face(&mut faces, &square[..2], &mut triangles));
        assert!(!face(&mut faces, &[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], &mut triangles));
        // Poly Haven decorative_book_set_01: twisted quads.
        let twisted = [[0., 0., 0.], [2., 2., 0.], [2., 0., 0.], [0., 1., 0.]];
        assert!(!face(&mut faces, &twisted, &mut triangles));
        assert!(triangles.is_empty());
        assert_eq!((faces.degenerate, faces.twisted), (3, 1));
    }

    /// Audit 298: an animated face is judged at every pose, not the stage start.
    #[test]
    fn animated_faces_are_judged_at_every_pose() {
        let mut faces = Unusable::default();
        let mut triangles = Vec::new();
        // A triangle that starts collinear and opens at the next sample keeps
        // all three corners.
        let opening = [[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]];
        assert!(animated(&mut faces, &opening, &[[0., 0., 0.], [1., 1., 0.], [2., 0., 0.]], &mut triangles));
        let mut kept = triangles.clone();
        kept.sort_unstable();
        assert_eq!(kept, [0, 1, 2]);
        // A quad whose corners 1 and 2 meet at the stage start and part later
        // keeps all four corners, not the stage-start triangle.
        let parting = [[0., 0., 0.], [1., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let parted = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        assert!(animated(&mut faces, &parting, &parted, &mut triangles));
        let mut kept = triangles.clone();
        kept.sort_unstable();
        kept.dedup();
        assert_eq!((triangles.len(), kept), (6, vec![0, 1, 2, 3]));
        // Still a triangle when its corners stay together at every pose.
        let together = [[0., 0., 0.], [2., 0., 0.], [2., 0., 0.], [0., 1., 0.]];
        assert!(animated(&mut faces, &parting, &together, &mut triangles));
        assert_eq!(triangles.len(), 3);
        // Dropped only when no pose has area.
        let flat = [[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]];
        assert!(!animated(&mut faces, &opening, &flat, &mut triangles));
        assert_eq!((faces.degenerate, faces.twisted), (1, 0));
    }

    /// Audit 322: a face with no corners is dropped, static or animated.
    #[test]
    fn zero_corner_faces_are_dropped() {
        let mut faces = Unusable::default();
        let mut triangles = vec![0, 1, 2];
        assert!(!faces.triangulate(still(&[], &[]), &mut triangles));
        assert!(triangles.is_empty());
        assert!(!animated(&mut faces, &[], &[], &mut triangles));
        assert!(!animated(&mut faces, &[[0., 0., 0.]], &[[1., 0., 0.]], &mut triangles));
        assert_eq!((faces.degenerate, faces.twisted), (3, 0));
    }

    /// Audit 322: a triangle flat at both keys keeps its face when it has area
    /// between them.
    #[test]
    fn a_triangle_with_area_only_between_keys_is_kept() {
        let start = [[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]];
        // B and C move to (0, 2) and (0, 1): collinear again, and at halfway
        // B = (0.5, 1), C = (1, 0.5).
        let samples = vec![vec![[0., 0., 0.], [-1., 2., 0.], [-2., 1., 0.]]];
        let poses = Poses { start: &start, indices: &[0, 1, 2], clip: Some((&samples, Some(0))) };
        let mut out = Vec::new();
        // The stage start, then the start key, the midpoint and the end key.
        assert_eq!(poses.count(), 4);
        assert_eq!(poses.at(0, &mut out), start);
        assert_eq!(poses.at(1, &mut out), start);
        assert_eq!(poses.at(2, &mut out), [[0., 0., 0.], [0.5, 1., 0.], [1., 0.5, 0.]]);
        assert_eq!(poses.at(3, &mut out), [[0., 0., 0.], [0., 2., 0.], [0., 1., 0.]]);
        let mut faces = Unusable::default();
        let mut triangles = Vec::new();
        assert!(faces.triangulate(poses, &mut triangles));
        let mut kept = triangles.clone();
        kept.sort_unstable();
        assert_eq!(kept, [0, 1, 2]);
        // With no stage-start key, each sample is a key.
        let two = vec![samples[0].clone(), vec![[0.; 3]; 3]];
        let poses = Poses { clip: Some((&two, None)), ..poses };
        assert_eq!(poses.count(), 4);
        assert_eq!(poses.at(1, &mut out), [[0., 0., 0.], [0., 2., 0.], [0., 1., 0.]]);
        assert_eq!(poses.at(2, &mut out), [[0., 0., 0.], [0.5, 1., 0.], [1., 0.5, 0.]]);
        assert_eq!(poses.at(3, &mut out), start);
    }

    /// Audit 366-4: judging a many-corner face over a long clip holds one pose
    /// of its corners at a time. Holding every pose at once took 30,000
    /// corners x 201 poses x 12 bytes (72 MB) for a face no pose keeps.
    #[test]
    fn a_many_corner_face_is_judged_one_pose_at_a_time() {
        let corners = 30_000;
        // Three points that stay on one line, named by a face that repeats the
        // first: it spans three points, so it is posed at every key.
        let mut indices = vec![0; corners - 2];
        indices.extend([1, 2]);
        let start = indices.iter().map(|&i| [i as f32, 0., 0.]).collect::<Vec<_>>();
        let samples = (1..=100)
            .map(|key| vec![[0.; 3], [0.; 3], [key as f32 / 100., 0., 0.]])
            .collect::<Vec<_>>();
        let poses = Poses { start: &start, indices: &indices, clip: Some((&samples, Some(0))) };
        assert_eq!(poses.count(), 202);
        let mut faces = Unusable::default();
        let mut triangles = Vec::new();
        let (kept, peak) = crate::test_heap::peak(|| faces.triangulate(poses, &mut triangles));
        assert!(!kept);
        assert_eq!((faces.degenerate, faces.twisted), (1, 0));
        // One pose (360 KB) and the collapsed corners (120 KB), with room for
        // a vector's growth.
        assert!(peak < 2 << 20, "{peak} bytes held judging one face");
    }

    #[test]
    fn faces_of_fewer_than_three_points_are_never_posed() {
        assert!(spans_three_points(&[0, 1, 2]));
        assert!(spans_three_points(&[0, 0, 1, 1, 2]));
        assert!(!spans_three_points(&[0, 1, 0, 1]));
        assert!(!spans_three_points(&[4, 4, 4]));
        assert!(!spans_three_points(&[]));
    }

    /// Audit 322: the budget charges the corners topology keeps.
    #[test]
    fn motion_budget_charges_kept_corners() {
        assert!(motion_fits(100, 3, 3, 101, 0));
        assert!(!motion_fits(100, 39_003, 3, 101, 0));
        assert!(motion_fits(1, 0, MOTION_BUDGET / 12, 0, 0));
        assert!(!motion_fits(1, 0, MOTION_BUDGET / 12 + 1, 0, 0));
        assert!(!motion_fits(usize::MAX, 1, 1, 1, 0));
        let corner_count = MOTION_BUDGET / 36;
        assert!(motion_fits(1, corner_count, 0, 0, 0));
        assert!(!motion_fits(1, corner_count, 0, 0, corner_count));
    }
}
