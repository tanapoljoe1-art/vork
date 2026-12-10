//! Flatten immutable collision features and body-space tensors into GPU rows.
use super::{MassProperties, check_keys, hull};
use crate::sim::{Rows, Values};
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DQuat, DVec3};
use serde_json::Value;
use std::collections::HashMap;
use std::rc::Rc;

pub(super) enum CollisionShape<'a> {
    Box(&'a Value),
    Sphere(&'a Value),
    Cylinder(&'a Value, &'a Value),
    Capsule(&'a Value, &'a Value),
    ConvexHull(&'a Value),
    Compound(&'a Value),
    ConvexDecomposition {
        max_hulls: usize,
        concavity: f64,
        resolution: usize,
    },
    TriangleMesh,
}

impl<'a> CollisionShape<'a> {
    pub(super) fn read_collider(collider: &'a Value, path: &str, check_options: bool) -> Result<Self> {
        use vork_scene::libraries::{
            builders::schema_keys,
            sim::{RigidMeshCollider, RigidPrimitiveCollider},
        };
        let object = collider.as_object().with_context(|| format!("give {path} as an object"))?;
        let shape = Self::read(&collider["shape"], &format!("{path}.shape"), true, check_options)?;
        if check_options {
            let is_mesh = matches!(shape, Self::TriangleMesh);
            for key in ["translation", "rotation", "velocity", "angular_velocity"] {
                if object.contains_key(key) {
                    let node = object
                        .get("node")
                        .and_then(Value::as_str)
                        .map(|n| format!("node {n:?}"))
                        .unwrap_or_else(|| "the bound mesh node".to_owned());
                    if is_mesh {
                        anyhow::bail!(
                            "{path}.{key}: triangle_mesh colliders are fixed to {node}; set the transform on the node instead"
                        );
                    }
                    anyhow::bail!(
                        "{path}.{key}: colliders take their pose and motion from {node}; transform or animate the node instead"
                    );
                }
            }
            if is_mesh {
                check_keys(object, path, schema_keys::<RigidMeshCollider>())?;
            } else {
                check_keys(object, path, schema_keys::<RigidPrimitiveCollider>())?;
            }
        }
        Ok(shape)
    }

    pub(super) fn read_child(shape: &'a Value, path: &str, check_options: bool) -> Result<Self> {
        use vork_scene::libraries::{
            builders::schema_keys,
            sim::{RigidBox, RigidCapsule, RigidConvexHull, RigidCylinder, RigidSphere},
        };
        let object = shape.as_object().with_context(|| format!("give {path} as an object"))?;
        let expected = "box, sphere, cylinder, capsule, convex_hull";
        let kind = shape["type"].as_str()
            .with_context(|| format!("{path}.type: give a compound child shape type; expected {expected}"))?;
        match kind {
            "box" => {
                if check_options { check_keys(object, path, schema_keys::<RigidBox>())?; }
                Ok(Self::Box(&shape["size"]))
            }
            "sphere" => {
                if check_options { check_keys(object, path, schema_keys::<RigidSphere>())?; }
                Ok(Self::Sphere(&shape["radius"]))
            }
            "cylinder" => {
                if check_options { check_keys(object, path, schema_keys::<RigidCylinder>())?; }
                Ok(Self::Cylinder(&shape["radius"], &shape["height"]))
            }
            "capsule" => {
                if check_options { check_keys(object, path, schema_keys::<RigidCapsule>())?; }
                Ok(Self::Capsule(&shape["radius"], &shape["height"]))
            }
            "convex_hull" => {
                if check_options { check_keys(object, path, schema_keys::<RigidConvexHull>())?; }
                Ok(Self::ConvexHull(&shape["vertices"]))
            }
            _ => anyhow::bail!("{path}.type: unknown compound child shape type {kind:?}; expected {expected}"),
        }
    }

    pub(super) fn read(shape: &'a Value, path: &str, collider: bool, check_options: bool) -> Result<Self> {
        use vork_scene::libraries::{
            builders::schema_keys,
            sim::{
                RigidBox, RigidCapsule, RigidCompound, RigidConvexDecomposition, RigidConvexHull,
                RigidCylinder, RigidSphere, RigidTriangleMesh,
            },
        };
        let object = shape.as_object().with_context(|| format!("give {path} as an object"))?;
        let expected = if collider {
            "box, sphere, cylinder, capsule, convex_hull, compound, convex_decomposition, triangle_mesh"
        } else {
            "box, sphere, cylinder, capsule, convex_hull, compound, convex_decomposition"
        };
        let kind = shape["type"].as_str()
            .with_context(|| format!("{path}.type: give a collision shape type; expected {expected}"))?;
        match kind {
            "box" => {
                if check_options {
                    check_keys(object, path, schema_keys::<RigidBox>())?;
                }
                Ok(Self::Box(&shape["size"]))
            }
            "sphere" => {
                if check_options {
                    check_keys(object, path, schema_keys::<RigidSphere>())?;
                }
                Ok(Self::Sphere(&shape["radius"]))
            }
            "cylinder" => {
                if check_options {
                    check_keys(object, path, schema_keys::<RigidCylinder>())?;
                }
                Ok(Self::Cylinder(&shape["radius"], &shape["height"]))
            }
            "capsule" => {
                if check_options {
                    check_keys(object, path, schema_keys::<RigidCapsule>())?;
                }
                Ok(Self::Capsule(&shape["radius"], &shape["height"]))
            }
            "convex_hull" => {
                if check_options {
                    check_keys(object, path, schema_keys::<RigidConvexHull>())?;
                }
                Ok(Self::ConvexHull(&shape["vertices"]))
            }
            "compound" => {
                if check_options {
                    check_keys(object, path, schema_keys::<RigidCompound>())?;
                }
                Ok(Self::Compound(&shape["children"]))
            }
            "convex_decomposition" => {
                if check_options {
                    check_keys(object, path, schema_keys::<RigidConvexDecomposition>())?;
                }
                let max_hulls = match object.get("max_hulls") {
                    Some(v) => {
                        let n = v.as_u64().with_context(|| format!("{path}.max_hulls: give an integer between 1 and 64"))?;
                        ensure!((1..=64).contains(&n), "{path}.max_hulls: give an integer between 1 and 64");
                        n as usize
                    }
                    None => 16,
                };
                let concavity = match object.get("concavity") {
                    Some(v) => {
                        let c = v.as_f64().with_context(|| format!("{path}.concavity: give a finite number in [0, 1]"))?;
                        ensure!(c.is_finite() && (0.0..=1.0).contains(&c), "{path}.concavity: give a finite number in [0, 1]");
                        c
                    }
                    None => 0.0025,
                };
                let resolution = match object.get("resolution") {
                    Some(v) => {
                        let r = v.as_u64().with_context(|| format!("{path}.resolution: give an integer between 8 and 64"))?;
                        ensure!((8..=64).contains(&r), "{path}.resolution: give an integer between 8 and 64");
                        r as usize
                    }
                    None => 32,
                };
                Ok(Self::ConvexDecomposition { max_hulls, concavity, resolution })
            }
            "triangle_mesh" if collider => {
                if check_options {
                    check_keys(object, path, schema_keys::<RigidTriangleMesh>())?;
                }
                Ok(Self::TriangleMesh)
            }
            _ => anyhow::bail!("{path}.type: unknown collision shape type {kind:?}; expected {expected}"),
        }
    }
}

/// Every column the solver's rows fill, by buffer name.
const COLUMNS: &[&str] = &[
    "position",
    "rotation",
    "velocity",
    "angular_velocity",
    "local_centre",
    "inverse_mass",
    "sphere_radius",
    "box_half",
    "shape_kind",
    "shape_params",
    "friction",
    "bounciness",
    "inertia_x",
    "inertia_y",
    "inertia_z",
    "local_inverse_x",
    "local_inverse_y",
    "local_inverse_z",
    "vertex_start",
    "vertex_count",
    "face_start",
    "edge_start",
    "local_vertex",
    "neighbor_start",
    "neighbor_vertex",
    "local_min",
    "local_max",
    "bound_radius",
    "local_normal",
    "face_vertex",
    "corner_start",
    "corner_count",
    "corner_vertex",
    "edge_begin",
    "edge_end",
    "edge_face_a",
    "edge_face_b",
    "inradius",
    "face_count",
    "edge_count",
    "mesh_start",
    "mesh_base",
    "mesh_end",
    "mesh_lower",
    "mesh_upper",
    "mesh_escape",
    "mesh_leaf",
    "mesh_edge_info",
    "corner_ring",
    "child_start",
    "child_count",
    "part_offset",
    "part_rotation",
];

/// A column's index, resolved at compile time where it is named.
pub(super) const fn index(name: &str) -> usize {
    let mut i = 0;
    while i < COLUMNS.len() {
        let (a, b) = (COLUMNS[i].as_bytes(), name.as_bytes());
        if a.len() == b.len() {
            let mut j = 0;
            while j < a.len() && a[j] == b[j] {
                j += 1;
            }
            if j == a.len() {
                return i;
            }
        }
        i += 1;
    }
    panic!("unknown rigid solver column")
}

/// The buffer-name suffix for a column index resolved via `column!`.
pub(super) const fn column_name(index: usize) -> &'static str {
    COLUMNS[index]
}

/// The index of a named solver column.
macro_rules! column {
    ($name:literal) => {
        const { $crate::sim::rigid::solids::index($name) }
    };
}
pub(super) use column;

/// The solver's rows by column, as typed numbers.
pub(super) struct Columns {
    pub rows: Vec<Option<Rows>>,
    /// Equal shapes of equal mass share one hull, its features and its mass
    /// properties: building them is a pure function of those inputs.
    shapes: HashMap<Vec<u64>, Rc<Shape>>,
    /// Unique polyhedral geometry rows already uploaded into the shared shape
    /// tables (`local_vertex`, `local_normal`, `corner_*`, `edge_*`, `neighbor_*`).
    uploaded: HashMap<Vec<u64>, UploadedShape>,
    /// Canonical features for any axis-aligned box (faces 0..5 = +X,-X,+Y,-Y,+Z,-Z;
    /// edges 0..3 along +X, 4..7 along +Y, 8..11 along +Z).
    box_features: Option<Rc<hull::Features>>,
    /// A two-sided triangle's features do not depend on its vertices.
    triangle: Option<Rc<hull::Features>>,
    /// Compound bodies awaiting child-shape row finalization after mesh baking.
    pending_compounds: Vec<(usize, bool, Vec<CompoundPart>)>,
}

struct CompoundPart {
    shape: Rc<Shape>,
    translation: DVec3,
    rotation: DQuat,
    parent_centre: DVec3,
}

#[derive(Clone, Copy)]
struct UploadedShape {
    vertex_start: usize,
    vertex_count: usize,
    face_start: usize,
    face_count: usize,
    edge_start: usize,
    edge_count: usize,
    local_min: DVec3,
    local_max: DVec3,
    bound_radius: f64,
    inradius: f64,
}

pub(super) const SHAPE_POLY_OR_SPHERE: usize = 0;
pub(super) const SHAPE_CYLINDER: usize = 1;
pub(super) const SHAPE_CAPSULE: usize = 2;

/// A collision shape in render-pivot coordinates.
struct Shape {
    mass: f64,
    volume: f64,
    properties: MassProperties,
    points: Vec<DVec3>,
    features: Option<Rc<hull::Features>>,
    sphere_radius: f64,
    box_half: DVec3,
    geom_key: Option<Vec<u64>>,
    shape_kind: usize,
    shape_params: [f64; 2],
}

/// What a solid takes from its body or collider entry besides its shape.
pub(super) struct Placement {
    rotation: DQuat,
    translation: DVec3,
    velocity: DVec3,
    angular_velocity: DVec3,
    friction: f64,
    bounciness: f64,
}

/// `N` numbers from a JSON list, read in place.
pub(super) fn numbers<const N: usize>(value: &Value) -> Result<[f64; N]> {
    let expected = || format!("give {N} numbers");
    let list = value.as_array().filter(|list| list.len() == N).with_context(expected)?;
    let mut numbers = [0.; N];
    for (number, value) in numbers.iter_mut().zip(list) {
        *number = value.as_f64().with_context(expected)?;
    }
    Ok(numbers)
}

impl Placement {
    fn read_material(body: &Value) -> Result<(f64, f64)> {
        let mut material = [0.; 2];
        for (slot, (key, default)) in material.iter_mut().zip([("friction", 0.5), ("bounciness", 0.)]) {
            let v = body
                .get(key)
                .map(|v| v.as_f64().context(key))
                .transpose()?
                .unwrap_or(default);
            ensure!(
                v >= 0. && (key != "bounciness" || v <= 1.),
                "give nonnegative friction and bounciness between zero and one"
            );
            *slot = v;
        }
        Ok((material[0], material[1]))
    }

    pub(super) fn read(body: &Value) -> Result<Self> {
        let rotation = body
            .get("rotation")
            .map(|v| {
                vork_scene::v2::Rotation::parse(v)
                    .map(|q| DQuat::from_array(q.map(f64::from)))
            })
            .transpose()?
            .unwrap_or(DQuat::IDENTITY);
        ensure!(
            rotation.is_finite() && rotation.length_squared() > 0.,
            "rotation must be finite and nonzero"
        );
        let vector = |key| -> Result<DVec3> {
            let v = body
                .get(key)
                .map(|v| numbers::<3>(v).map(DVec3::from_array))
                .transpose()
                .with_context(|| format!("give three {key} components"))?
                .unwrap_or(DVec3::ZERO);
            ensure!(v.as_vec3().is_finite(), "give finite {key} components");
            Ok(v)
        };
        let translation = vector("translation")?;
        let velocity = vector("velocity")?;
        let angular_velocity = vector("angular_velocity")?;
        let (friction, bounciness) = Self::read_material(body)?;
        Ok(Self {
            rotation: rotation.normalize(),
            translation,
            velocity,
            angular_velocity,
            friction,
            bounciness,
        })
    }

    pub(super) fn read_collider(collider: &Value) -> Result<Self> {
        let (friction, bounciness) = Self::read_material(collider)?;
        Ok(Self {
            rotation: DQuat::IDENTITY,
            translation: DVec3::ZERO,
            velocity: DVec3::ZERO,
            angular_velocity: DVec3::ZERO,
            friction,
            bounciness,
        })
    }
}

fn key(tag: u64, mass: f64, values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    [tag, mass.to_bits()].into_iter().chain(values.into_iter().map(f64::to_bits)).collect()
}

fn geom_key(tag: u64, values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    std::iter::once(tag).chain(values.into_iter().map(f64::to_bits)).collect()
}

fn canonical_box_features() -> hull::Features {
    // Vertices i in 0..8 have signs ((i&1)?+:-, (i&2)?+:-, (i&4)?+:-).
    // Faces 0..5: +X, -X, +Y, -Y, +Z, -Z in CCW outward order.
    let faces = vec![
        vec![1, 3, 7, 5],
        vec![0, 4, 6, 2],
        vec![2, 6, 7, 3],
        vec![0, 1, 5, 4],
        vec![4, 5, 7, 6],
        vec![0, 2, 3, 1],
    ];
    // Edges 0..3 along +X (bit0=y>0, bit1=z>0), 4..7 along +Y (bit0=x>0, bit1=z>0),
    // 8..11 along +Z (bit0=x>0, bit1=y>0). Each pair [face_a, face_b] satisfies
    // cross(normal[face_a], normal[face_b]) == +axis.
    let edges = [
        ([0, 1], [3, 5]), ([2, 3], [5, 2]), ([4, 5], [4, 3]), ([6, 7], [2, 4]),
        ([0, 2], [5, 1]), ([1, 3], [0, 5]), ([4, 6], [1, 4]), ([5, 7], [4, 0]),
        ([0, 4], [1, 3]), ([1, 5], [3, 0]), ([2, 6], [2, 1]), ([3, 7], [0, 2]),
    ]
    .into_iter()
    .map(|(vertices, faces)| hull::Edge { vertices, faces })
    .collect();
    hull::Features { faces, edges }
}

fn shape_local_bounds(shape: &Shape) -> Result<(DVec3, DVec3, f64, f64)> {
    let Shape { properties, points, features, sphere_radius, shape_kind, shape_params, .. } = shape;
    let sphere_radius = *sphere_radius;
    let shape_kind = *shape_kind;
    let shape_params = *shape_params;
    let (mut lower, mut upper, mut radius, mut inradius) = if shape_kind == SHAPE_CYLINDER {
        let [r, hh] = shape_params;
        (DVec3::new(-r, -hh, -r), DVec3::new(r, hh, r), (r * r + hh * hh).sqrt(), r.min(hh))
    } else if shape_kind == SHAPE_CAPSULE {
        let [r, hh] = shape_params;
        let total_half = hh + r;
        (DVec3::new(-r, -total_half, -r), DVec3::new(r, total_half, r), total_half, r)
    } else if points.is_empty() {
        (DVec3::splat(-sphere_radius), DVec3::splat(sphere_radius), 0.0_f64, sphere_radius)
    } else {
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY), 0.0_f64, f64::INFINITY)
    };
    for p in points {
        let local = *p - properties.centre;
        lower = lower.min(local);
        upper = upper.max(local);
        radius = radius.max(local.length());
    }
    if let Some(features) = features {
        for face in &features.faces {
            let a = points[face[0]];
            let normal = hull::face_normal(points, face)?;
            ensure!(normal.as_vec3().is_finite(), "degenerate hull face");
            inradius = inradius.min(normal.dot(a - properties.centre));
        }
    }
    Ok((lower, upper, radius, inradius))
}

impl Default for Columns {
    fn default() -> Self {
        Self {
            rows: vec![None; COLUMNS.len()],
            shapes: HashMap::new(),
            uploaded: HashMap::new(),
            box_features: None,
            triangle: None,
            pending_compounds: Vec::new(),
        }
    }
}

impl Columns {
    pub(super) fn len(&self, column: usize) -> usize {
        self.rows[column].as_ref().map_or(0, Rows::len)
    }

    pub(super) fn floats(&self, column: usize) -> &[f64] {
        match self.rows[column].as_ref().map(|rows| &rows.values) {
            Some(Values::Float(values)) => values,
            _ => &[],
        }
    }

    pub(super) fn wholes(&self, column: usize) -> &[u64] {
        match self.rows[column].as_ref().map(|rows| &rows.values) {
            Some(Values::Whole(values)) => values,
            _ => &[],
        }
    }

    /// The rows of a column by buffer name, if any solid filled it.
    pub(super) fn take(&mut self, name: &str) -> Option<Rows> {
        self.rows[COLUMNS.iter().position(|column| *column == name)?].take()
    }

    pub(super) fn float(&mut self, column: usize, row: &[f64]) {
        let rows = self.rows[column].get_or_insert_with(|| Rows::floats(row.len(), Vec::new()));
        debug_assert_eq!(rows.width, row.len(), "{}", COLUMNS[column]);
        match &mut rows.values {
            Values::Float(values) => values.extend_from_slice(row),
            Values::Whole(_) => unreachable!("column {} holds whole numbers", COLUMNS[column]),
        }
    }

    pub(super) fn vector(&mut self, column: usize, v: DVec3) {
        self.float(column, &v.to_array());
    }

    pub(super) fn whole(&mut self, column: usize, value: usize) {
        let rows = self.rows[column].get_or_insert_with(|| Rows::wholes(Vec::new()));
        match &mut rows.values {
            Values::Whole(values) => values.push(value as u64),
            Values::Float(_) => unreachable!("column {} holds fractions", COLUMNS[column]),
        }
    }

    pub(super) fn solid(&mut self, body: &Value, shape: CollisionShape<'_>, dynamic: bool) -> Result<Option<(usize, usize)>> {
        let mass = body
            .get("mass")
            .map(|v| v.as_f64().context("give mass in kg"))
            .transpose()?
            .unwrap_or(1.);
        let (shape, simplification) = self.shape(shape, mass)?;
        let placement = if dynamic {
            Placement::read(body)?
        } else {
            Placement::read_collider(body)?
        };
        self.push(&shape, &placement, dynamic)?;
        Ok(simplification)
    }

    /// Build a compound solid from explicit `shape.children`.
    pub(super) fn compound(
        &mut self,
        body: &Value,
        children: &Value,
        path: &str,
        dynamic: bool,
        check_options: bool,
    ) -> Result<Option<(usize, usize)>> {
        use vork_scene::libraries::{builders::schema_keys, sim::RigidCompoundChild};
        let list = children
            .as_array()
            .with_context(|| format!("{path}.shape.children: give a nonempty list of child shapes"))?;
        ensure!(
            !list.is_empty(),
            "{path}.shape.children: compound shape needs at least one child"
        );
        let mut parts = Vec::with_capacity(list.len());
        let mut simplification = None;
        for (idx, child) in list.iter().enumerate() {
            let cpath = format!("{path}.shape.children[{idx}]");
            let obj = child
                .as_object()
                .with_context(|| format!("give {cpath} as an object"))?;
            if check_options {
                check_keys(obj, &cpath, schema_keys::<RigidCompoundChild>())?;
            }
            let cshape = CollisionShape::read_child(&child["shape"], &format!("{cpath}.shape"), check_options)?;
            let (shape, simp) = self.shape(cshape, 1.0).with_context(|| cpath.clone())?;
            if simplification.is_none() {
                simplification = simp;
            }
            let translation = child
                .get("translation")
                .map(|v| numbers::<3>(v).map(DVec3::from_array))
                .transpose()
                .with_context(|| format!("{cpath}.translation: give three numbers"))?
                .unwrap_or(DVec3::ZERO);
            ensure!(translation.as_vec3().is_finite(), "{cpath}.translation: give finite components");
            let rotation = child
                .get("rotation")
                .map(|v| {
                    vork_scene::v2::Rotation::parse(v)
                        .map(|q| DQuat::from_array(q.map(f64::from)))
                })
                .transpose()
                .with_context(|| format!("{cpath}.rotation"))?
                .unwrap_or(DQuat::IDENTITY);
            ensure!(
                rotation.is_finite() && rotation.length_squared() > 0.,
                "{cpath}.rotation: must be finite and nonzero"
            );
            parts.push((shape, translation, rotation.normalize()));
        }
        self.push_compound(body, parts, dynamic)?;
        Ok(simplification)
    }

    /// Build a compound solid from decomposed convex hull point clouds in local space.
    pub(super) fn compound_hulls(
        &mut self,
        body: &Value,
        hulls: &[Vec<DVec3>],
        dynamic: bool,
    ) -> Result<()> {
        ensure!(!hulls.is_empty(), "convex_decomposition produced no convex hulls");
        let mut parts = Vec::with_capacity(hulls.len());
        for pts in hulls {
            let (shape, _) = self.shape_hull_points(pts.clone(), 1.0)?;
            parts.push((shape, DVec3::ZERO, DQuat::IDENTITY));
        }
        self.push_compound(body, parts, dynamic)
    }

    fn push_compound(
        &mut self,
        body: &Value,
        parts: Vec<(Rc<Shape>, DVec3, DQuat)>,
        dynamic: bool,
    ) -> Result<()> {
        let mass = body
            .get("mass")
            .map(|v| v.as_f64().context("give mass in kg"))
            .transpose()?
            .unwrap_or(1.);
        let placement = if dynamic {
            Placement::read(body)?
        } else {
            Placement::read_collider(body)?
        };
        let mass_parts: Vec<(f64, MassProperties, DVec3, DQuat)> = parts
            .iter()
            .map(|(s, t, q)| (s.volume, s.properties.clone(), *t, *q))
            .collect();
        let properties = MassProperties::compound(mass, &mass_parts)?;

        let mut parent_min = DVec3::splat(f64::INFINITY);
        let mut parent_max = DVec3::splat(f64::NEG_INFINITY);
        let mut parent_bound = 0.0_f64;
        let mut parent_inradius = f64::INFINITY;
        let mut pending_parts = Vec::with_capacity(parts.len());

        for (shape, translation, rotation) in parts {
            let (cmin, cmax, cbound, cinradius) = shape_local_bounds(&shape)?;
            let offset = translation + rotation * shape.properties.centre - properties.centre;
            for ix in 0..2 {
                for iy in 0..2 {
                    for iz in 0..2 {
                        let corner = DVec3::new(
                            if ix == 0 { cmin.x } else { cmax.x },
                            if iy == 0 { cmin.y } else { cmax.y },
                            if iz == 0 { cmin.z } else { cmax.z },
                        );
                        let p = offset + rotation * corner;
                        parent_min = parent_min.min(p);
                        parent_max = parent_max.max(p);
                    }
                }
            }
            let outer = cbound.max(shape.sphere_radius);
            parent_bound = parent_bound.max(offset.length() + outer);
            parent_inradius = parent_inradius.min(cinradius);
            pending_parts.push(CompoundPart {
                shape,
                translation,
                rotation,
                parent_centre: properties.centre,
            });
        }
        ensure!(
            parent_min.as_vec3().is_finite() && parent_max.as_vec3().is_finite(),
            "compound shape bounds must be finite"
        );

        let body_id = self.len(column!("position"));
        let rotation = placement.rotation;
        let centre = placement.translation + rotation * properties.centre;
        self.vector(column!("position"), centre);
        self.float(column!("rotation"), &rotation.to_array());
        self.vector(column!("velocity"), placement.velocity);
        self.vector(column!("angular_velocity"), placement.angular_velocity);
        self.vector(column!("local_centre"), properties.centre);
        let inverse_mass = if dynamic { mass.recip() } else { 0. };
        ensure!(
            !dynamic || (inverse_mass as f32).is_normal(),
            "use a mass whose inverse is a normal single-precision number"
        );
        self.float(column!("inverse_mass"), &[inverse_mass]);
        self.float(column!("sphere_radius"), &[0.]);
        self.vector(column!("box_half"), DVec3::ZERO);
        self.whole(column!("shape_kind"), SHAPE_POLY_OR_SPHERE);
        self.float(column!("shape_params"), &[0., 0.]);
        self.float(column!("friction"), &[placement.friction]);
        self.float(column!("bounciness"), &[placement.bounciness]);
        let inverse = if dynamic {
            properties.inertia.inverse()
        } else {
            DMat3::ZERO
        };
        ensure!(
            inverse.to_cols_array().into_iter().all(|v| v == 0. || (v as f32).is_normal()),
            "adjust mass or shape dimensions so nonzero inverse inertia components are normal single-precision numbers"
        );
        for (key, v) in [
            (column!("inertia_x"), properties.inertia.x_axis),
            (column!("inertia_y"), properties.inertia.y_axis),
            (column!("inertia_z"), properties.inertia.z_axis),
            (column!("local_inverse_x"), inverse.x_axis),
            (column!("local_inverse_y"), inverse.y_axis),
            (column!("local_inverse_z"), inverse.z_axis),
        ] {
            ensure!(
                v.as_vec3().is_finite(),
                "mass or shape dimensions exceed single-precision inertia"
            );
            self.vector(key, v);
        }
        self.whole(column!("vertex_start"), 0);
        self.whole(column!("vertex_count"), 0);
        self.whole(column!("face_start"), 0);
        self.whole(column!("edge_start"), 0);
        self.vector(column!("local_min"), parent_min);
        self.vector(column!("local_max"), parent_max);
        self.float(column!("bound_radius"), &[parent_bound]);
        self.float(column!("inradius"), &[if dynamic { parent_inradius } else { 0. }]);
        self.whole(column!("face_count"), 0);
        self.whole(column!("edge_count"), 0);
        self.pending_compounds.push((body_id, dynamic, pending_parts));
        Ok(())
    }

    /// Finalize pending compound child shapes after fixed meshes are baked.
    /// Returns `true` when at least one compound body or collider exists.
    pub(super) fn finalize_compounds(&mut self, body_count: usize) -> Result<bool> {
        if self.pending_compounds.is_empty() {
            return Ok(false);
        }
        let pending = std::mem::take(&mut self.pending_compounds);
        let mut child_start = vec![0usize; body_count];
        let mut child_count = vec![0usize; body_count];
        let mut part_offset = vec![DVec3::ZERO; body_count];
        let mut part_rotation = vec![DQuat::IDENTITY; body_count];

        for (body_id, dynamic, parts) in pending {
            let start = part_offset.len();
            child_start[body_id] = start;
            child_count[body_id] = parts.len();
            for part in parts {
                let uploaded = self.upload_shape(&part.shape)?;
                let offset = part.translation + part.rotation * part.shape.properties.centre - part.parent_centre;
                part_offset.push(offset);
                part_rotation.push(part.rotation);
                self.float(column!("sphere_radius"), &[part.shape.sphere_radius]);
                self.vector(column!("box_half"), part.shape.box_half);
                self.whole(column!("shape_kind"), part.shape.shape_kind);
                self.float(column!("shape_params"), &part.shape.shape_params);
                self.whole(column!("vertex_start"), uploaded.vertex_start);
                self.whole(column!("vertex_count"), uploaded.vertex_count);
                self.whole(column!("face_start"), uploaded.face_start);
                self.whole(column!("face_count"), uploaded.face_count);
                self.whole(column!("edge_start"), uploaded.edge_start);
                self.whole(column!("edge_count"), uploaded.edge_count);
                self.vector(column!("local_min"), uploaded.local_min);
                self.vector(column!("local_max"), uploaded.local_max);
                self.float(column!("bound_radius"), &[uploaded.bound_radius]);
                self.float(column!("inradius"), &[if dynamic { uploaded.inradius } else { 0. }]);
            }
        }
        for s in child_start {
            self.whole(column!("child_start"), s);
        }
        for c in child_count {
            self.whole(column!("child_count"), c);
        }
        for o in part_offset {
            self.vector(column!("part_offset"), o);
        }
        for q in part_rotation {
            self.float(column!("part_rotation"), &q.to_array());
        }
        Ok(true)
    }

    pub(super) fn has_sphere_child(&self) -> bool {
        self.pending_compounds
            .iter()
            .any(|(_, _, parts)| parts.iter().any(|p| p.shape.sphere_radius > 0.))
    }

    pub(super) fn body_has_hull(&self, body_id: usize) -> bool {
        let faces = self.wholes(column!("face_count"));
        if faces[body_id] > 0 {
            return true;
        }
        let counts = self.wholes(column!("child_count"));
        if body_id < counts.len() && counts[body_id] > 0 {
            let start = self.wholes(column!("child_start"))[body_id] as usize;
            let count = counts[body_id] as usize;
            return faces[start..start + count].iter().any(|&f| f > 0);
        }
        false
    }

    pub(super) fn body_part_count(&self, body_id: usize) -> usize {
        let counts = self.wholes(column!("child_count"));
        if body_id < counts.len() && counts[body_id] > 0 {
            counts[body_id] as usize
        } else {
            1
        }
    }

    /// One face of a fixed triangle mesh: a two-sided static triangle.
    pub(super) fn triangle(&mut self, points: [DVec3; 3], placement: &Placement) -> Result<()> {
        let features = match &self.triangle {
            Some(features) => {
                let [a, b, c] = points;
                ensure!((b - a).cross(c - a).length_squared() > 0., "degenerate hull triangle");
                features.clone()
            }
            None => {
                let features = Rc::new(hull::features(&points, &[[0, 1, 2], [0, 2, 1]])?);
                self.triangle = Some(features.clone());
                features
            }
        };
        let shape = Shape {
            mass: 1.,
            volume: 1.,
            properties: MassProperties { centre: DVec3::ZERO, inertia: DMat3::ZERO },
            points: points.to_vec(),
            features: Some(features),
            sphere_radius: 0.,
            box_half: DVec3::ZERO,
            geom_key: None,
            shape_kind: SHAPE_POLY_OR_SPHERE,
            shape_params: [0., 0.],
        };
        self.push(&shape, placement, false)
    }

    fn shape_hull_points(&mut self, points: Vec<DVec3>, mass: f64) -> Result<(Rc<Shape>, Option<(usize, usize)>)> {
        let k = key(1, mass, points.iter().flat_map(|p| p.to_array()));
        let gk = geom_key(1, points.iter().flat_map(|p| p.to_array()));
        if let Some(shape) = self.shapes.get(&k) {
            return Ok((shape.clone(), None));
        }
        let original = points.len();
        let (points, triangles, simplified) = hull::cook(points)?;
        let simplification = simplified.then_some((original, points.len()));
        let (properties, volume) = MassProperties::hull_with_volume(mass, &points, &triangles)?;
        let features = Some(Rc::new(hull::features(&points, &triangles)?));
        let shape = Rc::new(Shape {
            mass,
            volume,
            properties,
            points,
            features,
            sphere_radius: 0.,
            box_half: DVec3::ZERO,
            geom_key: Some(gk),
            shape_kind: SHAPE_POLY_OR_SPHERE,
            shape_params: [0., 0.],
        });
        self.shapes.insert(k, shape.clone());
        Ok((shape, simplification))
    }

    fn shape(&mut self, shape: CollisionShape<'_>, mass: f64) -> Result<(Rc<Shape>, Option<(usize, usize)>)> {
        let (key, gkey, size) = match shape {
            CollisionShape::Sphere(radius) => {
                let radius = radius.as_f64().context("give sphere radius in metres")?;
                let properties = MassProperties::sphere(mass, radius)?;
                let volume = (4.0 / 3.0) * std::f64::consts::PI * radius * radius * radius;
                return Ok((Rc::new(Shape {
                    mass,
                    volume,
                    properties,
                    points: Vec::new(),
                    features: None,
                    sphere_radius: radius,
                    box_half: DVec3::ZERO,
                    geom_key: None,
                    shape_kind: SHAPE_POLY_OR_SPHERE,
                    shape_params: [0., 0.],
                }), None));
            }
            CollisionShape::Cylinder(radius, height) => {
                let radius = radius.as_f64().context("give cylinder radius in metres")?;
                let height = height.as_f64().context("give cylinder height in metres")?;
                let properties = MassProperties::cylinder(mass, radius, height)?;
                let volume = std::f64::consts::PI * radius * radius * height;
                return Ok((Rc::new(Shape {
                    mass,
                    volume,
                    properties,
                    points: Vec::new(),
                    features: None,
                    sphere_radius: 0.,
                    box_half: DVec3::ZERO,
                    geom_key: None,
                    shape_kind: SHAPE_CYLINDER,
                    shape_params: [radius, 0.5 * height],
                }), None));
            }
            CollisionShape::Capsule(radius, height) => {
                let radius = radius.as_f64().context("give capsule radius in metres")?;
                let height = height.as_f64().context("give capsule total height in metres")?;
                let properties = MassProperties::capsule(mass, radius, height)?;
                let half_segment = (0.5 * height - radius).max(0.0);
                let straight = (height - 2.0 * radius).max(0.0);
                let volume = std::f64::consts::PI * radius * radius * straight
                    + (4.0 / 3.0) * std::f64::consts::PI * radius * radius * radius;
                return Ok((Rc::new(Shape {
                    mass,
                    volume,
                    properties,
                    points: Vec::new(),
                    features: None,
                    sphere_radius: 0.,
                    box_half: DVec3::ZERO,
                    geom_key: None,
                    shape_kind: SHAPE_CAPSULE,
                    shape_params: [radius, half_segment],
                }), None));
            }
            CollisionShape::Box(size) => {
                let size = DVec3::from_array(numbers::<3>(size)
                    .context("give three box dimensions in metres")?);
                (key(0, mass, size.to_array()), geom_key(0, size.to_array()), size)
            }
            CollisionShape::ConvexHull(vertices) => {
                let hint = "give convex hull vertices in render-pivot coordinates";
                let points = vertices.as_array().context(hint)?.iter()
                    .map(|point| numbers::<3>(point).map(DVec3::from_array))
                    .collect::<Result<Vec<_>>>()
                    .context(hint)?;
                return self.shape_hull_points(points, mass);
            }
            CollisionShape::Compound(_) | CollisionShape::ConvexDecomposition { .. } => {
                unreachable!("compound shapes are built via Columns::compound / compound_hulls")
            }
            CollisionShape::TriangleMesh => unreachable!("fixed mesh triangles are baked separately"),
        };
        if let Some(shape) = self.shapes.get(&key) {
            return Ok((shape.clone(), None));
        }
        let points: Vec<_> = (0..8)
            .map(|i| {
                DVec3::new(
                    (i & 1) as f64 - 0.5,
                    ((i >> 1) & 1) as f64 - 0.5,
                    ((i >> 2) & 1) as f64 - 0.5,
                ) * size
            })
            .collect();
        let properties = MassProperties::solid_box(mass, size)?;
        let volume = size.x * size.y * size.z;
        let features = Some(self.box_features.get_or_insert_with(|| Rc::new(canonical_box_features())).clone());
        let box_half = size * 0.5;
        let shape = Rc::new(Shape {
            mass,
            volume,
            properties,
            points,
            features,
            sphere_radius: 0.,
            box_half,
            geom_key: Some(gkey),
            shape_kind: SHAPE_POLY_OR_SPHERE,
            shape_params: [0., 0.],
        });
        self.shapes.insert(key, shape.clone());
        Ok((shape, None))
    }

    fn upload_shape(&mut self, shape: &Shape) -> Result<UploadedShape> {
        if let Some(gkey) = &shape.geom_key
            && let Some(&cached) = self.uploaded.get(gkey)
        {
            return Ok(cached);
        }
        let Shape { properties, points, features, sphere_radius, shape_kind, shape_params, .. } = shape;
        let sphere_radius = *sphere_radius;
        let shape_kind = *shape_kind;
        let shape_params = *shape_params;
        let vs = self.len(column!("local_vertex"));
        let fs = self.len(column!("local_normal"));
        let es = self.len(column!("edge_begin"));
        let (mut lower, mut upper, mut radius, mut inradius) = if shape_kind == SHAPE_CYLINDER {
            let [r, hh] = shape_params;
            (
                DVec3::new(-r, -hh, -r),
                DVec3::new(r, hh, r),
                (r * r + hh * hh).sqrt(),
                r.min(hh),
            )
        } else if shape_kind == SHAPE_CAPSULE {
            let [r, hh] = shape_params;
            let total_half = hh + r;
            (
                DVec3::new(-r, -total_half, -r),
                DVec3::new(r, total_half, r),
                total_half,
                r,
            )
        } else if points.is_empty() {
            (
                DVec3::splat(-sphere_radius),
                DVec3::splat(sphere_radius),
                0.0_f64,
                sphere_radius,
            )
        } else {
            (
                DVec3::splat(f64::INFINITY),
                DVec3::splat(f64::NEG_INFINITY),
                0.0_f64,
                f64::INFINITY,
            )
        };
        for p in points {
            let local = *p - properties.centre;
            lower = lower.min(local);
            upper = upper.max(local);
            radius = radius.max(local.length());
            self.vector(column!("local_vertex"), local);
        }
        if let Some(features) = features {
            // Only larger hulls walk their adjacency. Keep the offset rows
            // aligned with local vertices, including boxes and mesh triangles.
            let mut neighbors = vec![Vec::new(); if points.len() > 8 { points.len() } else { 0 }];
            if !neighbors.is_empty() {
                for edge in &features.edges {
                    let [a, b] = edge.vertices;
                    neighbors[a].push(b);
                    neighbors[b].push(a);
                }
            }
            for i in 0..points.len() {
                self.whole(column!("neighbor_start"), self.len(column!("neighbor_vertex")));
                if let Some(neighbors) = neighbors.get(i) {
                    for &j in neighbors {
                        self.whole(column!("neighbor_vertex"), vs + j);
                    }
                }
            }
            for face in &features.faces {
                let a = points[face[0]];
                let normal = hull::face_normal(points, face)?;
                ensure!(normal.as_vec3().is_finite(), "degenerate hull face");
                inradius = inradius.min(normal.dot(a - properties.centre));
                self.vector(column!("local_normal"), normal);
                self.whole(column!("face_vertex"), vs + face[0]);
                let corners = self.len(column!("corner_vertex"));
                self.whole(column!("corner_start"), corners);
                self.whole(column!("corner_count"), face.len());
                for v in face {
                    self.whole(column!("corner_vertex"), vs + v);
                }
            }
            for edge in &features.edges {
                self.whole(column!("edge_begin"), vs + edge.vertices[0]);
                self.whole(column!("edge_end"), vs + edge.vertices[1]);
                self.whole(column!("edge_face_a"), fs + edge.faces[0]);
                self.whole(column!("edge_face_b"), fs + edge.faces[1]);
            }
        }
        let uploaded = UploadedShape {
            vertex_start: vs,
            vertex_count: points.len(),
            face_start: fs,
            face_count: self.len(column!("local_normal")) - fs,
            edge_start: es,
            edge_count: self.len(column!("edge_begin")) - es,
            local_min: lower,
            local_max: upper,
            bound_radius: radius,
            inradius,
        };
        if let Some(gkey) = &shape.geom_key {
            self.uploaded.insert(gkey.clone(), uploaded);
        }
        Ok(uploaded)
    }

    fn push(&mut self, shape: &Shape, placement: &Placement, dynamic: bool) -> Result<()> {
        let Shape { mass, properties, sphere_radius, box_half, shape_kind, shape_params, .. } = shape;
        let sphere_radius = *sphere_radius;
        let box_half = *box_half;
        let shape_kind = *shape_kind;
        let shape_params = *shape_params;
        let rotation = placement.rotation;
        let centre = placement.translation + rotation * properties.centre;
        self.vector(column!("position"), centre);
        self.float(column!("rotation"), &rotation.to_array());
        self.vector(column!("velocity"), placement.velocity);
        self.vector(column!("angular_velocity"), placement.angular_velocity);
        self.vector(column!("local_centre"), properties.centre);
        let inverse_mass = if dynamic { mass.recip() } else { 0. };
        ensure!(
            !dynamic || (inverse_mass as f32).is_normal(),
            "use a mass whose inverse is a normal single-precision number"
        );
        self.float(column!("inverse_mass"), &[inverse_mass]);
        self.float(column!("sphere_radius"), &[sphere_radius]);
        self.vector(column!("box_half"), box_half);
        self.whole(column!("shape_kind"), shape_kind);
        self.float(column!("shape_params"), &shape_params);
        self.float(column!("friction"), &[placement.friction]);
        self.float(column!("bounciness"), &[placement.bounciness]);
        let inverse = if dynamic {
            properties.inertia.inverse()
        } else {
            DMat3::ZERO
        };
        ensure!(
            inverse.to_cols_array().into_iter().all(|v| v == 0. || (v as f32).is_normal()),
            "adjust mass or shape dimensions so nonzero inverse inertia components are normal single-precision numbers"
        );
        for (key, v) in [
            (column!("inertia_x"), properties.inertia.x_axis),
            (column!("inertia_y"), properties.inertia.y_axis),
            (column!("inertia_z"), properties.inertia.z_axis),
            (column!("local_inverse_x"), inverse.x_axis),
            (column!("local_inverse_y"), inverse.y_axis),
            (column!("local_inverse_z"), inverse.z_axis),
        ] {
            ensure!(
                v.as_vec3().is_finite(),
                "mass or shape dimensions exceed single-precision inertia"
            );
            self.vector(key, v);
        }
        let uploaded = self.upload_shape(shape)?;
        self.whole(column!("vertex_start"), uploaded.vertex_start);
        self.whole(column!("vertex_count"), uploaded.vertex_count);
        self.whole(column!("face_start"), uploaded.face_start);
        self.whole(column!("edge_start"), uploaded.edge_start);
        self.vector(column!("local_min"), uploaded.local_min);
        self.vector(column!("local_max"), uploaded.local_max);
        self.float(column!("bound_radius"), &[uploaded.bound_radius]);
        self.float(column!("inradius"), &[if dynamic { uploaded.inradius } else { 0. }]);
        self.whole(column!("face_count"), uploaded.face_count);
        self.whole(column!("edge_count"), uploaded.edge_count);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_inverse_mass_and_inertia_must_survive_gpu_conversion() {
        let build = |mass: f64, size: f64, dynamic| {
            let body = serde_json::json!({ "mass": mass });
            let dimensions = serde_json::json!([size, size, size]);
            Columns::default().solid(&body, CollisionShape::Box(&dimensions), dynamic)
        };
        // The unit box from #5752 has finite inertia but subnormal inverse mass.
        assert!(build(1e39, 1., true).is_err());
        // Inverse mass is normal here, but the inverse diagonal is subnormal.
        assert!(build(1e37, 8., true).is_err());
        assert!(build(1e37, 1., true).is_ok());
        assert!(build(1e39, 1., false).is_ok());
    }

    #[test]
    fn placement_rotation_accepts_node_euler_syntax_and_rejects_bad_forms() {
        let angles = [0.3_f32, -0.4, 1.2];
        let expected = vork_scene::v2::Rotation::Euler { euler: angles }.quaternion();
        let placement = Placement::read(&serde_json::json!({
            "rotation": { "euler": [0.3, -0.4, 1.2] }
        }))
        .unwrap();
        for (got, want) in placement.rotation.to_array().into_iter().zip(expected) {
            assert!((got - f64::from(want)).abs() < 1e-6, "got {got}, want {want}");
        }
        // Scientific notation inside {"euler": ...} parses under arbitrary_precision.
        let small: Value = serde_json::from_str(r#"{"rotation":{"euler":[1e-5,0,0]}}"#).unwrap();
        let small_rot = Placement::read(&small).unwrap().rotation;
        assert!((small_rot.x - (0.5e-5_f64).sin()).abs() < 1e-7);
        for bad in [
            serde_json::json!([0, 0, 0]),
            serde_json::json!([0, 0, 0, 0]),
            serde_json::json!({"euler": [0, 0]}),
            serde_json::json!({"euler": [0, 0, 0], "order": "ZYX"}),
            serde_json::json!({"euler": [1e40, 0, 0]}),
            serde_json::Value::Null,
        ] {
            assert!(
                Placement::read(&serde_json::json!({"rotation": bad})).is_err(),
                "expected error for {bad}"
            );
        }
    }

    #[test]
    fn canonical_box_features_match_axis_order_and_outward_wedges() {
        let size = DVec3::new(2., 3., 4.);
        let points: Vec<_> = (0..8)
            .map(|i| {
                DVec3::new(
                    (i & 1) as f64 - 0.5,
                    ((i >> 1) & 1) as f64 - 0.5,
                    ((i >> 2) & 1) as f64 - 0.5,
                ) * size
            })
            .collect();
        let feat = canonical_box_features();
        let expected_normals = [DVec3::X, -DVec3::X, DVec3::Y, -DVec3::Y, DVec3::Z, -DVec3::Z];
        assert_eq!(feat.faces.len(), 6);
        for (f, &want) in feat.faces.iter().zip(&expected_normals) {
            assert_eq!(f.len(), 4);
            let n = (points[f[1]] - points[f[0]]).cross(points[f[2]] - points[f[0]]).normalize();
            assert!(n.abs_diff_eq(want, 1e-14), "face normal {n} != {want}");
        }
        assert_eq!(feat.edges.len(), 12);
        for (idx, edge) in feat.edges.iter().enumerate() {
            let dir = (points[edge.vertices[1]] - points[edge.vertices[0]]).normalize();
            let want_dir = [DVec3::X, DVec3::Y, DVec3::Z][idx / 4];
            assert!(dir.abs_diff_eq(want_dir, 1e-14), "edge {idx} dir {dir} != {want_dir}");
            let wedge = expected_normals[edge.faces[0]].cross(expected_normals[edge.faces[1]]);
            assert!(wedge.abs_diff_eq(dir, 1e-14), "edge {idx} wedge {wedge} != {dir}");
            for &face in &edge.faces {
                assert!(feat.faces[face].contains(&edge.vertices[0]));
                assert!(feat.faces[face].contains(&edge.vertices[1]));
            }
        }
    }

    #[test]
    fn identical_shapes_share_one_local_table_slice_across_masses() {
        let mut cols = Columns::default();
        let dims = serde_json::json!([0.1, 0.2, 0.3]);
        for i in 0..10 {
            let body = serde_json::json!({ "mass": 1.0 + i as f64 });
            cols.solid(&body, CollisionShape::Box(&dims), i < 8).unwrap();
        }
        assert_eq!(cols.len(column!("position")), 10);
        assert_eq!(cols.len(column!("local_vertex")), 8);
        assert_eq!(cols.len(column!("local_normal")), 6);
        assert_eq!(cols.len(column!("edge_begin")), 12);
        assert_eq!(cols.wholes(column!("vertex_start")), &[0; 10]);
        assert_eq!(cols.wholes(column!("face_start")), &[0; 10]);
        assert_eq!(cols.wholes(column!("edge_start")), &[0; 10]);
        assert!(cols.floats(column!("inradius"))[0] > 0.);
        assert_eq!(cols.floats(column!("inradius"))[9], 0.);
    }

    #[test]
    fn compound_body_computes_combined_com_inertia_and_child_tables() {
        let mut cols = Columns::default();
        // L-bracket made of two equal-volume boxes: horizontal base and vertical leg
        let children = serde_json::json!([
            {"shape": {"type": "box", "size": [0.16, 0.04, 0.08]}, "translation": [0.0, 0.02, 0.0]},
            {"shape": {"type": "box", "size": [0.04, 0.12, 0.08]}, "translation": [-0.06, 0.10, 0.0]}
        ]);
        let body = serde_json::json!({ "mass": 0.8, "translation": [0.0, 0.0, 0.0] });
        cols.compound(&body, &children, "options.body[0]", true, true).unwrap();
        // Plus one single-shape floor collider
        let floor_dims = serde_json::json!([4.0, 0.2, 4.0]);
        let floor = serde_json::json!({});
        cols.solid(&floor, CollisionShape::Box(&floor_dims), false).unwrap();

        assert!(!cols.has_sphere_child());
        let has_compound = cols.finalize_compounds(2).unwrap();
        assert!(has_compound);
        assert_eq!(cols.wholes(column!("child_start")), &[2, 0]);
        assert_eq!(cols.wholes(column!("child_count")), &[2, 0]);
        assert_eq!(cols.body_part_count(0), 2);
        assert_eq!(cols.body_part_count(1), 1);
        assert!(cols.body_has_hull(0));
        // Combined CoM: base vol 0.000512 at (0, 0.02, 0), leg vol 0.000384 at (-0.06, 0.10, 0)
        // Ratio 4:3 -> CoM = (-0.06 * 3/7, (0.02*4 + 0.10*3)/7, 0) = (-0.025714, 0.054286, 0)
        let com = cols.floats(column!("position"));
        assert!((com[0] - (-0.06 * 3.0 / 7.0)).abs() < 1e-6);
        assert!((com[1] - ((0.02 * 4.0 + 0.10 * 3.0) / 7.0)).abs() < 1e-6);
        // Child offsets are relative to the combined CoM
        let offsets = cols.floats(column!("part_offset"));
        // Index 2 (first child): (0, 0.02, 0) - com
        assert!((offsets[6] - (0.0 - com[0])).abs() < 1e-6);
        assert!((offsets[7] - (0.02 - com[1])).abs() < 1e-6);
        // Reject empty children
        let mut bad = Columns::default();
        let empty = serde_json::json!([]);
        assert!(bad.compound(&body, &empty, "options.body[0]", true, true).is_err());
    }
}
