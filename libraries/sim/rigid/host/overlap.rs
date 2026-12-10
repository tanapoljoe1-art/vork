//! Builder-only diagnostics over the collision shapes the rigid solver will use.
use super::build::FIRST_PIECES_SUFFIX;
use super::solids::{SHAPE_CAPSULE, SHAPE_CYLINDER, column, column_name};
use anyhow::{Context, Result};
use glam::{DMat3, DQuat, DVec2, DVec3, Mat4};
use serde_json::Value;
use std::io::Write as _;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};
use vork_scene::v2::{Node, NodeProperty, Scene, TrackTarget};

const REPORTED_PAIRS: usize = 5;

/// Warn on stderr if any active rigid body initially penetrates another body or collider.
/// `sample_poses` is called only when one or more collider nodes have animated transforms at `t0`.
pub fn warn_initial_overlaps<F>(scene: &Scene, pieces: &[Value], sample_poses: F) -> Result<()>
where
    F: FnOnce(&[&str], &vork_time::Clock) -> Result<Vec<(String, Mat4)>>,
{
    let first = pieces
        .first()
        .and_then(|group| group["node"].as_str())
        .context("missing rigid pieces")?;
    let name = first
        .strip_suffix(FIRST_PIECES_SUFFIX)
        .context("missing rigid solver name")?;
    let sim = scene
        .simulation
        .as_ref()
        .context("missing rigid simulation")?;
    let record = sim
        .solvers
        .iter()
        .find(|record| record.options.get("name").and_then(Value::as_str) == Some(name))
        .context("missing rigid solver record")?;
    let body_options = record
        .options
        .get("body")
        .and_then(Value::as_array)
        .context("missing rigid bodies")?;
    let active = body_options.len();
    let mut names = vec![""; active];
    for group in pieces {
        let node = group["node"]
            .as_str()
            .context("missing rigid pieces node")?;
        for id in group["id"].as_array().context("missing rigid pieces IDs")? {
            names[id.as_u64().context("missing rigid piece ID")? as usize] = node;
        }
    }
    let colliders: Vec<_> = record
        .options
        .get("collider")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|entry| {
            Ok((
                entry["node"].as_str().context("missing collider name")?,
                &entry["shape"],
            ))
        })
        .collect::<Result<_>>()?;
    let mut poses = static_poses(scene, &colliders);
    let missing: Vec<&str> = poses
        .iter()
        .filter_map(|(&node, world)| world.is_none().then_some(node))
        .collect();
    if !missing.is_empty() {
        match sample_poses(&missing, &sim.t0) {
            Ok(sampled) => {
                for (node, world) in sampled {
                    if let Some(slot) = poses.get_mut(node.as_str()) {
                        *slot = Some(world);
                    }
                }
            }
            Err(error) => {
                let _ = writeln!(
                    std::io::stderr(),
                    "WARNING: rigid setup {name:?}: could not sample initial collider nodes {missing:?}: {error:#}"
                );
            }
        }
    }

    let rows = Rows::new(scene, name);
    let mut bodies: Vec<_> = body_options
        .iter()
        .enumerate()
        .map(|(id, body)| rows.body(id, box_half(&body["shape"]), None))
        .collect();
    let mut meshes = Vec::new();
    for (node, shape) in colliders
        .iter()
        .filter(|(_, shape)| shape["type"] != "triangle_mesh")
    {
        let id = bodies.len();
        names.push(node);
        let pose = poses
            .get(node)
            .copied()
            .flatten()
            .and_then(ColliderPose::new);
        bodies.push(rows.body(id, box_half(shape), pose));
        if pose.is_none() {
            // Keep solver IDs aligned without adding this unsampled collider to the tree.
            bodies[id].bounds = Bounds::EMPTY;
        }
    }
    for (index, (node, _)) in colliders
        .iter()
        .filter(|(_, shape)| shape["type"] == "triangle_mesh")
        .enumerate()
    {
        if let Some(pose) = poses
            .get(node)
            .copied()
            .flatten()
            .and_then(ColliderPose::new)
        {
            meshes.push((
                *node,
                pose,
                rows.mesh_start[index]..rows.mesh_end[index],
            ));
        }
    }

    let mut leaves: Vec<_> = bodies
        .iter()
        .enumerate()
        .filter_map(|(id, body)| body.bounds.is_valid().then_some((id, body.bounds)))
        .collect();
    let tree = TreeNode::build(&mut leaves);
    let mut overlaps = Overlaps::default();
    for (id, body) in bodies[..active].iter().enumerate() {
        let mut index = 0;
        while let Some(node) = tree.get(index) {
            if node.last <= id || !node.bounds.intersects(body.bounds) {
                index = node.escape;
                continue;
            }
            if let Some(other) = node.body {
                let d = depth(body, &bodies[other]);
                if d > fp32_touch_tolerance(body, &bodies[other]) {
                    overlaps.record(
                        id,
                        names[other],
                        (other < active).then_some(other),
                        d,
                    );
                }
            }
            index += 1;
        }
        for &(node, pose, ref range) in &meshes {
            let bounds = body
                .bounds
                .in_frame(pose.rotation.conjugate(), pose.translation);
            let mut deepest = 0.0_f64;
            let mut index = range.start;
            while index < range.end {
                let triangle_bounds = Bounds {
                    min: rows.mesh_lower[index],
                    max: rows.mesh_upper[index],
                };
                if !triangle_bounds.intersects(bounds) {
                    index = rows.mesh_escape[index];
                    continue;
                }
                let leaf = rows.mesh_leaf[index];
                if leaf != u32::MAX as usize {
                    let triangle = rows.body(leaf, None, Some(pose));
                    let d = depth(body, &triangle);
                    if d > fp32_touch_tolerance(body, &triangle) {
                        deepest = deepest.max(d);
                    }
                }
                index += 1;
            }
            overlaps.record(id, node, None, deepest);
        }
    }
    if let Some(report) = overlaps.report(name, &names) {
        let _ = writeln!(std::io::stderr(), "{report}");
    }
    Ok(())
}

fn box_half(shape: &Value) -> Option<DVec3> {
    (shape["type"] == "box").then(|| vector(shape["size"].as_array().unwrap()) * 0.5)
}

/// Most colliders have a static node path. Animated paths, including targets
/// and rigs, use the caller's CPU pose evaluator.
fn static_poses<'a>(
    scene: &Scene,
    colliders: &[(&'a str, &Value)],
) -> BTreeMap<&'a str, Option<Mat4>> {
    let names: BTreeSet<_> = colliders.iter().map(|&(name, _)| name).collect();
    if names.is_empty() {
        return BTreeMap::new();
    }
    let tracked: BTreeSet<_> = match scene.resolved_tracks() {
        Ok(tracks) => tracks
            .into_iter()
            .filter_map(|(_, target)| match target {
                TrackTarget::Node {
                    node,
                    property:
                        NodeProperty::Translation
                        | NodeProperty::Rotation
                        | NodeProperty::Scale
                        | NodeProperty::Target,
                    ..
                } => Some(node),
                _ => None,
            })
            .collect(),
        Err(_) => return names.into_iter().map(|name| (name, None)).collect(),
    };
    fn visit<'a>(
        nodes: &[Node],
        names: &BTreeSet<&'a str>,
        tracked: &BTreeSet<String>,
        parent: Option<Mat4>,
        out: &mut BTreeMap<&'a str, Option<Mat4>>,
    ) {
        for node in nodes {
            let world = parent
                .filter(|_| {
                    node.target.is_none() && node.rig.is_empty() && !tracked.contains(&node.name)
                })
                .map(|world| world * node.transform.matrix());
            if let Some(&name) = names.get(node.name.as_str()) {
                out.insert(name, world);
            }
            visit(&node.children, names, tracked, world, out);
        }
    }
    let mut poses = BTreeMap::new();
    visit(
        &scene.nodes,
        &names,
        &tracked,
        Some(Mat4::IDENTITY),
        &mut poses,
    );
    poses
}

#[derive(Clone, Copy)]
struct ColliderPose {
    world: glam::DMat4,
    rotation: DQuat,
    translation: DVec3,
}

impl ColliderPose {
    fn new(world: Mat4) -> Option<Self> {
        let world = world.as_dmat4();
        // The solver removes scale and shear from the orientation. It uses
        // the full affine transform for the centre; fixed triangle vertices
        // already carry the residual linear map.
        let x = world.x_axis.truncate().try_normalize()?;
        let z = x
            .cross(world.y_axis.truncate().try_normalize()?)
            .try_normalize()?;
        let rotation = DQuat::from_mat3(&DMat3::from_cols(x, z.cross(x), z)).normalize();
        Some(Self {
            world,
            rotation,
            translation: world.w_axis.truncate(),
        })
    }
}

// Read the same single-precision words the solver receives, then do the
// overlap math in double precision. This also keeps a shared decimal size and
// its matching placement tangent after both are rounded for upload.
fn scalar(value: &Value) -> f64 {
    f64::from(value.as_f64().unwrap() as f32)
}

fn vector(row: &[Value]) -> DVec3 {
    DVec3::from_array(std::array::from_fn(|axis| scalar(&row[axis])))
}

enum RawColumn<'a> {
    Words(&'a [u32]),
    Json(&'a [Value]),
}

fn raw_column<'a>(scene: &'a Scene, solver: &str, col: usize) -> RawColumn<'a> {
    let key = format!("{solver}_{}", column_name(col));
    if let Some(words) = scene.generated_buffer_words.get(&key) {
        return RawColumn::Words(words.as_slice());
    }
    RawColumn::Json(
        scene
            .buffers
            .get(&key)
            .and_then(|buffer| buffer.data.as_deref())
            .unwrap_or_default(),
    )
}

fn decode_indices(values: RawColumn<'_>) -> Vec<usize> {
    match values {
        RawColumn::Words(words) => words.iter().map(|&w| w as usize).collect(),
        RawColumn::Json(values) => values.iter().map(|v| v.as_u64().unwrap() as usize).collect(),
    }
}

fn decode_scalars(values: RawColumn<'_>) -> Vec<f64> {
    match values {
        RawColumn::Words(words) => words.iter().map(|&w| f64::from(f32::from_bits(w))).collect(),
        RawColumn::Json(values) => values.iter().map(scalar).collect(),
    }
}

fn decode_vec2s(values: RawColumn<'_>) -> Vec<[f64; 2]> {
    match values {
        RawColumn::Words(words) => words
            .chunks_exact(2)
            .map(|c| [f64::from(f32::from_bits(c[0])), f64::from(f32::from_bits(c[1]))])
            .collect(),
        RawColumn::Json(values) => values
            .iter()
            .map(|v| {
                let row = v.as_array().unwrap();
                [scalar(&row[0]), scalar(&row[1])]
            })
            .collect(),
    }
}

fn decode_vectors(values: RawColumn<'_>) -> Vec<DVec3> {
    match values {
        RawColumn::Words(words) => words
            .chunks_exact(3)
            .map(|c| DVec3::new(f64::from(f32::from_bits(c[0])), f64::from(f32::from_bits(c[1])), f64::from(f32::from_bits(c[2]))))
            .collect(),
        RawColumn::Json(values) => values.iter().map(|v| vector(v.as_array().unwrap())).collect(),
    }
}

fn decode_quats(values: RawColumn<'_>) -> Vec<DQuat> {
    match values {
        RawColumn::Words(words) => words
            .chunks_exact(4)
            .map(|c| {
                DQuat::from_xyzw(
                    f64::from(f32::from_bits(c[0])),
                    f64::from(f32::from_bits(c[1])),
                    f64::from(f32::from_bits(c[2])),
                    f64::from(f32::from_bits(c[3])),
                )
                .normalize()
            })
            .collect(),
        RawColumn::Json(values) => values
            .iter()
            .map(|v| {
                let row = v.as_array().unwrap();
                DQuat::from_array(std::array::from_fn(|i| row[i].as_f64().unwrap())).normalize()
            })
            .collect(),
    }
}

/// Pre-decoded numeric columns, keyed by `solids::column!` indices so every
/// column name stays compile-time checked against `solids::COLUMNS`.
struct Rows {
    position: Vec<DVec3>,
    rotation: Vec<DQuat>,
    local_centre: Vec<DVec3>,
    sphere_radius: Vec<f64>,
    box_half: Vec<DVec3>,
    shape_kind: Vec<usize>,
    shape_params: Vec<[f64; 2]>,
    child_start: Vec<usize>,
    child_count: Vec<usize>,
    part_offset: Vec<DVec3>,
    part_rotation: Vec<DQuat>,
    local_min: Vec<DVec3>,
    local_max: Vec<DVec3>,
    local_vertex: Vec<DVec3>,
    vertex_start: Vec<usize>,
    vertex_count: Vec<usize>,
    local_normal: Vec<DVec3>,
    face_vertex: Vec<usize>,
    face_start: Vec<usize>,
    face_count: Vec<usize>,
    edge_start: Vec<usize>,
    edge_count: Vec<usize>,
    edge_begin: Vec<usize>,
    edge_end: Vec<usize>,
    mesh_start: Vec<usize>,
    mesh_end: Vec<usize>,
    mesh_lower: Vec<DVec3>,
    mesh_upper: Vec<DVec3>,
    mesh_escape: Vec<usize>,
    mesh_leaf: Vec<usize>,
}

impl Rows {
    fn new(scene: &Scene, solver: &str) -> Self {
        Self {
            position: decode_vectors(raw_column(scene, solver, column!("position"))),
            rotation: decode_quats(raw_column(scene, solver, column!("rotation"))),
            local_centre: decode_vectors(raw_column(scene, solver, column!("local_centre"))),
            sphere_radius: decode_scalars(raw_column(scene, solver, column!("sphere_radius"))),
            box_half: decode_vectors(raw_column(scene, solver, column!("box_half"))),
            shape_kind: decode_indices(raw_column(scene, solver, column!("shape_kind"))),
            shape_params: decode_vec2s(raw_column(scene, solver, column!("shape_params"))),
            child_start: decode_indices(raw_column(scene, solver, column!("child_start"))),
            child_count: decode_indices(raw_column(scene, solver, column!("child_count"))),
            part_offset: decode_vectors(raw_column(scene, solver, column!("part_offset"))),
            part_rotation: decode_quats(raw_column(scene, solver, column!("part_rotation"))),
            local_min: decode_vectors(raw_column(scene, solver, column!("local_min"))),
            local_max: decode_vectors(raw_column(scene, solver, column!("local_max"))),
            local_vertex: decode_vectors(raw_column(scene, solver, column!("local_vertex"))),
            vertex_start: decode_indices(raw_column(scene, solver, column!("vertex_start"))),
            vertex_count: decode_indices(raw_column(scene, solver, column!("vertex_count"))),
            local_normal: decode_vectors(raw_column(scene, solver, column!("local_normal"))),
            face_vertex: decode_indices(raw_column(scene, solver, column!("face_vertex"))),
            face_start: decode_indices(raw_column(scene, solver, column!("face_start"))),
            face_count: decode_indices(raw_column(scene, solver, column!("face_count"))),
            edge_start: decode_indices(raw_column(scene, solver, column!("edge_start"))),
            edge_count: decode_indices(raw_column(scene, solver, column!("edge_count"))),
            edge_begin: decode_indices(raw_column(scene, solver, column!("edge_begin"))),
            edge_end: decode_indices(raw_column(scene, solver, column!("edge_end"))),
            mesh_start: decode_indices(raw_column(scene, solver, column!("mesh_start"))),
            mesh_end: decode_indices(raw_column(scene, solver, column!("mesh_end"))),
            mesh_lower: decode_vectors(raw_column(scene, solver, column!("mesh_lower"))),
            mesh_upper: decode_vectors(raw_column(scene, solver, column!("mesh_upper"))),
            mesh_escape: decode_indices(raw_column(scene, solver, column!("mesh_escape"))),
            mesh_leaf: decode_indices(raw_column(scene, solver, column!("mesh_leaf"))),
        }
    }

    fn shape_body(&self, shape_id: usize, centre: DVec3, rotation: DQuat, half: Option<DVec3>) -> Body<'_> {
        let radius = self.sphere_radius[shape_id];
        let kind = self.shape_kind.get(shape_id).copied().unwrap_or(0);
        let params = self.shape_params.get(shape_id).copied().unwrap_or([0., 0.]);
        let local = Bounds {
            min: self.local_min[shape_id],
            max: self.local_max[shape_id],
        };
        let (shape, bounds) = if radius > 0. {
            (
                Shape::Sphere(radius),
                Bounds {
                    min: centre - radius,
                    max: centre + radius,
                },
            )
        } else if kind == SHAPE_CYLINDER {
            (
                Shape::Cylinder(params[0], params[1]),
                local.in_frame(rotation, -(rotation.conjugate() * centre)),
            )
        } else if kind == SHAPE_CAPSULE {
            (
                Shape::Capsule(params[0], params[1]),
                local.in_frame(rotation, -(rotation.conjugate() * centre)),
            )
        } else {
            let bh = half.or_else(|| {
                let h = self.box_half.get(shape_id).copied().unwrap_or(DVec3::ZERO);
                (h.x > 0.).then_some(h)
            });
            let shape = if let Some(half) = bh {
                Shape::Box(half)
            } else {
                Shape::Hull(self.hull_axes(shape_id))
            };
            (
                shape,
                local.in_frame(rotation, -(rotation.conjugate() * centre)),
            )
        };
        Body {
            centre,
            rotation,
            shape,
            bounds,
        }
    }

    fn body(&self, id: usize, half: Option<DVec3>, pose: Option<ColliderPose>) -> Body<'_> {
        let (centre, rotation) = match pose {
            Some(pose) => (
                pose.world.transform_point3(self.local_centre[id]),
                pose.rotation,
            ),
            None => (self.position[id], self.rotation[id]),
        };
        let ccount = self.child_count.get(id).copied().unwrap_or(0);
        if ccount > 0 {
            let cstart = self.child_start[id];
            let mut children = Vec::with_capacity(ccount);
            let mut bounds = Bounds::EMPTY;
            for s in cstart..cstart + ccount {
                let child_centre = centre + rotation * self.part_offset[s];
                let child_rot = (rotation * self.part_rotation[s]).normalize();
                let child = self.shape_body(s, child_centre, child_rot, None);
                bounds = bounds.union(child.bounds);
                children.push(child);
            }
            return Body {
                centre,
                rotation,
                shape: Shape::Compound(children),
                bounds,
            };
        }
        self.shape_body(id, centre, rotation, half)
    }

    fn range(start: &[usize], count: &[usize], id: usize) -> Range<usize> {
        let start = start[id];
        start..start + count[id]
    }

    fn vertices(&self, id: usize) -> &[DVec3] {
        &self.local_vertex[Self::range(&self.vertex_start, &self.vertex_count, id)]
    }

    fn hull_axes(&self, id: usize) -> HullAxes<'_> {
        let mut normals = Vec::new();
        for f in Self::range(&self.face_start, &self.face_count, id) {
            let n = self.local_normal[f];
            if !normals.iter().any(|&prior: &DVec3| prior.cross(n).length_squared() <= 1e-24) {
                normals.push(n);
            }
        }
        let mut edge_dirs = Vec::new();
        for e in Self::range(&self.edge_start, &self.edge_count, id) {
            let dir = (self.local_vertex[self.edge_end[e]] - self.local_vertex[self.edge_begin[e]]).normalize();
            if !edge_dirs.iter().any(|&prior: &DVec3| prior.cross(dir).length_squared() <= 1e-24) {
                edge_dirs.push(dir);
            }
        }
        HullAxes { rows: self, id, normals, edge_dirs }
    }

    fn faces(&self, id: usize) -> impl Iterator<Item = (DVec3, DVec3)> + '_ {
        Self::range(&self.face_start, &self.face_count, id)
            .map(|f| (self.local_normal[f], self.local_vertex[self.face_vertex[f]]))
    }

    fn edges(&self, id: usize) -> impl Iterator<Item = (DVec3, DVec3)> + '_ {
        Self::range(&self.edge_start, &self.edge_count, id).map(|e| {
            let start = self.local_vertex[self.edge_begin[e]];
            (start, self.local_vertex[self.edge_end[e]] - start)
        })
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    min: DVec3,
    max: DVec3,
}

impl Bounds {
    const EMPTY: Self = Self {
        min: DVec3::INFINITY,
        max: DVec3::NEG_INFINITY,
    };

    fn is_valid(self) -> bool {
        self.min.cmple(self.max).all()
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    fn intersects(self, other: Self) -> bool {
        self.min.cmple(other.max).all() && other.min.cmple(self.max).all()
    }

    fn centre(self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    /// Bound the box after rotation about the supplied origin.
    fn in_frame(self, rotation: DQuat, origin: DVec3) -> Self {
        let basis = DMat3::from_quat(rotation);
        let half = (self.max - self.min) * 0.5;
        let half =
            basis.x_axis.abs() * half.x + basis.y_axis.abs() * half.y + basis.z_axis.abs() * half.z;
        let centre = rotation * (self.centre() - origin);
        Self {
            min: centre - half,
            max: centre + half,
        }
    }
}

struct TreeNode {
    bounds: Bounds,
    last: usize,
    escape: usize,
    body: Option<usize>,
}

impl TreeNode {
    fn build(leaves: &mut [(usize, Bounds)]) -> Vec<Self> {
        let layout = crate::sim::bvh::preorder_bvh(
            leaves,
            1,
            |slice| crate::sim::bvh::max_centre_extent_axis(slice, |&(_, b)| b.centre()),
            |&(_, b)| b.centre(),
            |&(id, _)| id,
        );
        let mut tree: Vec<Self> = layout
            .iter()
            .enumerate()
            .map(|(i, n)| Self {
                bounds: Bounds::EMPTY,
                last: 0,
                escape: n.escape,
                body: (n.escape == i + 1).then(|| leaves[n.first].0),
            })
            .collect();
        for i in (0..layout.len()).rev() {
            if layout[i].escape == i + 1 {
                let (id, bounds) = leaves[layout[i].first];
                tree[i].bounds = bounds;
                tree[i].last = id;
            } else {
                let left = i + 1;
                let right = layout[left].escape;
                tree[i].bounds = tree[left].bounds.union(tree[right].bounds);
                tree[i].last = tree[left].last.max(tree[right].last);
            }
        }
        tree
    }
}

struct HullAxes<'a> {
    rows: &'a Rows,
    id: usize,
    normals: Vec<DVec3>,
    edge_dirs: Vec<DVec3>,
}

enum Shape<'a> {
    Sphere(f64),
    Cylinder(f64, f64),
    Capsule(f64, f64),
    Box(DVec3),
    Hull(HullAxes<'a>),
    Compound(Vec<Body<'a>>),
}

struct Body<'a> {
    centre: DVec3,
    rotation: DQuat,
    shape: Shape<'a>,
    bounds: Bounds,
}

impl Body<'_> {
    fn normals(&self) -> &[DVec3] {
        match &self.shape {
            Shape::Hull(hull) => &hull.normals,
            Shape::Cylinder(_, _) | Shape::Capsule(_, _) => &[DVec3::Y],
            _ => &DVec3::AXES,
        }
    }

    fn edges(&self) -> &[DVec3] {
        match &self.shape {
            Shape::Hull(hull) => &hull.edge_dirs,
            Shape::Cylinder(_, _) | Shape::Capsule(_, _) => &[DVec3::Y],
            _ => &DVec3::AXES,
        }
    }

    fn project(&self, local_axis: DVec3) -> (f64, f64) {
        match &self.shape {
            Shape::Box(half) => {
                let radius = half.dot(local_axis.abs());
                (-radius, radius)
            }
            Shape::Cylinder(radius, half_height) => {
                let radial = (local_axis.x * local_axis.x + local_axis.z * local_axis.z).sqrt();
                let ext = half_height * local_axis.y.abs() + radius * radial;
                (-ext, ext)
            }
            Shape::Capsule(radius, half_segment) => {
                let ext = half_segment * local_axis.y.abs() + radius;
                (-ext, ext)
            }
            Shape::Hull(hull) => hull
                .rows
                .vertices(hull.id)
                .iter()
                .map(|&vertex| local_axis.dot(vertex))
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), p| {
                    (min.min(p), max.max(p))
                }),
            Shape::Sphere(_) | Shape::Compound(_) => unreachable!("spheres and compounds are dispatched before SAT"),
        }
    }

    /// Signed distance to the solid boundary, or unsigned distance to a
    /// two-sided triangle. A closest point lies on a face or an edge.
    fn distance(&self, point: DVec3) -> f64 {
        let p = self.rotation.conjugate() * (point - self.centre);
        match &self.shape {
            Shape::Box(half) => {
                let outside = p.abs() - *half;
                outside.max(DVec3::ZERO).length() + outside.max_element().min(0.)
            }
            Shape::Hull(hull) => {
                let (rows, id) = (hull.rows, hull.id);
                let edge_distance = || {
                    rows.edges(id)
                        .map(|(v, edge)| {
                            let offset = p - v;
                            let t = (offset.dot(edge) / edge.length_squared()).clamp(0., 1.);
                            (offset - t * edge).length()
                        })
                        .fold(f64::INFINITY, f64::min)
                };
                if rows.face_count[id] == 2 {
                    let [a, b, c] = std::array::from_fn(|i| {
                        rows.local_vertex[rows.vertex_start[id] + i]
                    });
                    let normal = (b - a).cross(c - a);
                    let inside = [(a, b), (b, c), (c, a)]
                        .into_iter()
                        .all(|(u, v)| normal.dot((v - u).cross(p - u)) >= 0.);
                    return if inside {
                        normal.normalize().dot(p - a).abs()
                    } else {
                        edge_distance()
                    };
                }
                let max_plane = rows
                    .faces(id)
                    .map(|(n, anchor)| n.dot(p - anchor))
                    .fold(f64::NEG_INFINITY, f64::max);
                if max_plane <= 0. {
                    return max_plane;
                }
                let face = rows
                    .faces(id)
                    .filter_map(|(n, anchor)| {
                        let plane = n.dot(p - anchor);
                        let projected = p - plane * n;
                        (plane >= 0.
                            && rows
                                .faces(id)
                                .all(|(other, v)| other.dot(projected - v) <= 1e-12))
                        .then_some(plane)
                    })
                    .fold(f64::INFINITY, f64::min);
                face.min(edge_distance())
            }
            Shape::Sphere(radius) => p.length() - *radius,
            Shape::Cylinder(radius, half_height) => {
                let rho = (p.x * p.x + p.z * p.z).sqrt();
                let outside = DVec2::new(rho - *radius, p.y.abs() - *half_height);
                outside.max(DVec2::ZERO).length() + outside.max_element().min(0.)
            }
            Shape::Capsule(radius, half_segment) => {
                let y = p.y.clamp(-*half_segment, *half_segment);
                (p - DVec3::new(0., y, 0.)).length() - *radius
            }
            Shape::Compound(children) => children
                .iter()
                .map(|c| c.distance(point))
                .fold(f64::INFINITY, f64::min),
        }
    }
}

/// Maximum overlap attributable to binary32 quantization of body poses,
/// half-extents, local vertices, and quaternions for a mathematically touching pair.
fn fp32_touch_tolerance(a: &Body<'_>, b: &Body<'_>) -> f64 {
    let scale = a
        .bounds
        .min
        .abs()
        .max(a.bounds.max.abs())
        .max(b.bounds.min.abs())
        .max(b.bounds.max.abs())
        .max_element();
    16.0 * f64::from(f32::EPSILON) * scale.max(1e-3)
}

fn depth(a: &Body, b: &Body) -> f64 {
    if let Shape::Compound(children) = &a.shape {
        return children
            .iter()
            .filter(|c| c.bounds.intersects(b.bounds))
            .map(|c| depth(c, b))
            .fold(0.0_f64, f64::max);
    }
    if let Shape::Compound(children) = &b.shape {
        return children
            .iter()
            .filter(|c| a.bounds.intersects(c.bounds))
            .map(|c| depth(a, c))
            .fold(0.0_f64, f64::max);
    }
    if let Shape::Sphere(radius) = a.shape {
        return radius - b.distance(a.centre);
    }
    if let Shape::Sphere(radius) = b.shape {
        return radius - a.distance(b.centre);
    }
    // Work in A's local frame. The only mixed axes are edge cross products.
    let rotation = a.rotation.conjugate() * b.rotation;
    let offset = a.rotation.conjugate() * (b.centre - a.centre);
    let mut depth = f64::INFINITY;
    let mut test = |axis: DVec3| {
        let (a_min, a_max) = a.project(axis);
        let (b_min, b_max) = b.project(rotation.conjugate() * axis);
        let shift = offset.dot(axis);
        depth = depth.min((a_max - b_min - shift).min(b_max + shift - a_min));
        depth > 0.
    };
    for &axis in a.normals() {
        if !test(axis) {
            return 0.;
        }
    }
    for &axis in b.normals() {
        if !test(rotation * axis) {
            return 0.;
        }
    }
    for &edge in a.edges() {
        for &other in b.edges() {
            let cross = edge.cross(rotation * other);
            let length = cross.length();
            if length > 1e-12 && !test(cross / length) {
                return 0.;
            }
        }
    }
    if matches!(a.shape, Shape::Cylinder(_, _) | Shape::Capsule(_, _))
        || matches!(b.shape, Shape::Cylinder(_, _) | Shape::Capsule(_, _))
    {
        let rad_a = DVec3::new(offset.x, 0., offset.z);
        if rad_a.length_squared() > 1e-24 && !test(rad_a.normalize()) {
            return 0.;
        }
        let axis_b = rotation * DVec3::Y;
        let rad_b = offset - offset.dot(axis_b) * axis_b;
        if rad_b.length_squared() > 1e-24 && !test(rad_b.normalize()) {
            return 0.;
        }
        if offset.length_squared() > 1e-24 && !test(offset.normalize()) {
            return 0.;
        }
    }
    depth
}

#[derive(Default)]
struct Overlaps<'a> {
    count: usize,
    worst: Vec<(f64, usize, &'a str, Option<usize>)>,
}

impl<'a> Overlaps<'a> {
    fn record(&mut self, a: usize, node: &'a str, b: Option<usize>, depth: f64) {
        if !depth.is_finite() || depth <= 0. {
            return;
        }
        self.count += 1;
        let entry = (depth, a, node, b);
        let at = self.worst.partition_point(|prior| {
            prior
                .0
                .total_cmp(&depth)
                .reverse()
                .then((prior.1, prior.2, prior.3).cmp(&(a, node, b)))
                .is_le()
        });
        if at < REPORTED_PAIRS {
            self.worst.insert(at, entry);
            self.worst.truncate(REPORTED_PAIRS);
        }
    }

    fn report(&self, solver: &str, names: &[&str]) -> Option<String> {
        use std::fmt::Write;
        if self.count == 0 {
            return None;
        }
        let mut message = format!(
            "WARNING: rigid setup {solver:?}: {} initially penetrating pair(s)",
            self.count
        );
        for &(depth, a, node, b) in &self.worst {
            write!(message, "; {:?} (instance ID {a}) and {node:?}", names[a]).unwrap();
            if let Some(b) = b {
                write!(message, " (instance ID {b})").unwrap();
            }
            if depth < 0.000_001 {
                write!(message, " by {:.3e} mm", depth * 1000.).unwrap();
            } else {
                write!(message, " by {:.3} mm", depth * 1000.).unwrap();
            }
        }
        if self.count > self.worst.len() {
            write!(message, "; {} more", self.count - self.worst.len()).unwrap();
        }
        Some(message)
    }
}
