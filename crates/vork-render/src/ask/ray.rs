//! The nearest surface along a world-space ray, read from the same evaluated
//! geometry as bounds: triangles after placement, deformation and instancing.
use super::evaluation::{CpuScene, Pose};
use super::spatial::{Bounds, Surface, corners};
use anyhow::{Context, Result, ensure};
use glam::{DMat4, DVec3, Mat4, Vec3};
use serde_json::{Value, json};
use std::collections::HashMap;
use vork_scene::NodeKind;

/// A ray question: a world-space origin and unit direction, and the farthest
/// hit distance in metres.
pub(super) struct Ray {
    origin: DVec3,
    direction: DVec3,
    max_distance: f64,
}

impl Ray {
    pub(super) fn parse(value: &Value) -> Result<Self> {
        let object = value
            .as_object()
            .context("ask: ray must be {\"origin\":[x,y,z],\"direction\":[x,y,z]}; see vork help ask")?;
        for key in object.keys() {
            ensure!(
                matches!(key.as_str(), "origin" | "direction" | "max_distance"),
                "ask: ray.{key} is not a ray field; give origin, direction and optional max_distance"
            );
        }
        let vector = |key: &str| -> Result<DVec3> {
            let value = object
                .get(key)
                .with_context(|| format!("ask: ray.{key} is required: [x,y,z] in world metres"))?;
            serde_json::from_value::<[f64; 3]>(value.clone())
                .ok()
                .map(DVec3::from_array)
                .filter(|v| v.is_finite())
                .with_context(|| format!("ask: ray.{key} must be three finite numbers"))
        };
        let origin = vector("origin")?;
        let direction = vector("direction")?;
        let length = direction.length();
        ensure!(
            length > 0. && length.is_finite(),
            "ask: ray.direction must be a nonzero vector"
        );
        let max_distance = match object.get("max_distance") {
            None => f64::INFINITY,
            Some(value) => value
                .as_f64()
                .filter(|d| d.is_finite() && *d >= 0.)
                .context("ask: ray.max_distance must be a finite number of metres, at least 0")?,
        };
        Ok(Self {
            origin,
            direction: direction / length,
            max_distance,
        })
    }

    /// Where the ray enters a box, if it does within its length.
    fn entry(&self, (lo, hi): (DVec3, DVec3)) -> Option<f64> {
        let (mut near, mut far) = (0f64, self.max_distance);
        for axis in 0..3 {
            let (o, d) = (self.origin[axis], self.direction[axis]);
            if d == 0. {
                if o < lo[axis] || o > hi[axis] {
                    return None;
                }
                continue;
            }
            let (a, b) = ((lo[axis] - o) / d, (hi[axis] - o) / d);
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
        (near <= far).then_some(near)
    }
}

/// A ray in a placement's space, sheared so it runs along +Z (Woop, Benthin and
/// Wald 2013). Edges shared by two triangles are evaluated identically, so a ray
/// through an edge or corner hits one of them and never slips between. An affine
/// placement keeps the ray parameter, so the hit distance is the world distance.
struct Sheared {
    origin: DVec3,
    axes: [usize; 3],
    shear: [f64; 3],
}

impl Sheared {
    fn new(origin: DVec3, direction: DVec3) -> Self {
        let a = direction.abs();
        let z = if a.x >= a.y && a.x >= a.z { 0 } else if a.y >= a.z { 1 } else { 2 };
        let (mut x, mut y) = ((z + 1) % 3, (z + 2) % 3);
        if direction[z] < 0. {
            std::mem::swap(&mut x, &mut y);
        }
        Self {
            origin,
            axes: [x, y, z],
            shear: [direction[x] / direction[z], direction[y] / direction[z], 1. / direction[z]],
        }
    }

    /// The ray parameter where it crosses the triangle, edges and corners included.
    fn hit(&self, corners: [DVec3; 3]) -> Option<f64> {
        let [x, y, z] = self.axes;
        let [sx, sy, sz] = self.shear;
        let [a, b, c] = corners.map(|p| {
            let p = p - self.origin;
            DVec3::new(p[x] - sx * p[z], p[y] - sy * p[z], sz * p[z])
        });
        let u = c.x * b.y - c.y * b.x;
        let v = a.x * c.y - a.y * c.x;
        let w = b.x * a.y - b.y * a.x;
        if (u < 0. || v < 0. || w < 0.) && (u > 0. || v > 0. || w > 0.) {
            return None;
        }
        let determinant = u + v + w;
        (determinant != 0.).then(|| (u * a.z + v * b.z + w * c.z) / determinant)
    }
}

/// The nearest triangle hit so far, with its corners in world space.
struct Hit {
    distance: f64,
    node: usize,
    instance: Option<usize>,
    corners: [DVec3; 3],
}

/// Drawn geometry without CPU triangles that the ray reaches.
struct Enclosed {
    distance: f64,
    node: usize,
    kind: &'static str,
}

impl CpuScene {
    /// The nearest surface the ray hits at this pose, or null. Hidden subtrees,
    /// cameras, lights and empty nodes are never hit; per-ray visibility flags do
    /// not apply. Geometry without CPU triangles refuses when it could be nearer.
    pub(super) fn ray(&self, pose: &Pose, request: &vork_time::Request, ray: &Ray) -> Result<Value> {
        let mut nearest = None;
        let mut enclosed: Option<Enclosed> = None;
        let mut reached = |distance: Option<f64>, node: usize, kind: &'static str| {
            if let Some(distance) = distance
                && enclosed.as_ref().is_none_or(|nearer| distance < nearer.distance)
            {
                enclosed = Some(Enclosed { distance, node, kind });
            }
        };
        let mut plans = HashMap::new();
        let mut assets = HashMap::new();
        for node in 0..self.nodes.len() {
            if let NodeKind::Mesh { instances, .. } = &pose.nodes[node].node.kind
                && self.nodes[node].embedded.is_none()
            {
                let shifted_clock = instances.as_ref().is_some_and(|i| i.attributes.contains_key("time_offset"));
                if !shifted_clock && !shown(pose, node) {
                    continue;
                }
                let mut times = match instances {
                    Some(definition) => self.ray_instance_times(definition)?,
                    None => vec![(0, 0.)],
                };
                times.sort_by(|a, b| a.1.total_cmp(&b.1));
                let mut transforms = None;
                for group in times.chunk_by(|a, b| a.1 == b.1) {
                    let offset = group[0].1;
                    let shifted;
                    let pose = if offset == 0. {
                        pose
                    } else {
                        shifted = self.sample_offset(request, offset)?;
                        &shifted
                    };
                    if shifted_clock && !shown(pose, node) {
                        continue;
                    }
                    if transforms.is_none() && let Some(definition) = instances {
                        transforms = Some(self.ray_instance_transforms(definition)?);
                    }
                    let surface = self.native_surface(node, pose, &mut plans)?;
                    for &(instance, _) in group {
                        let local = match &transforms {
                            Some(transforms) => transforms.at(instance)?,
                            None => Mat4::IDENTITY,
                        };
                        self.for_subtree_placement(node, pose, None, |world, placement| {
                            let matrix = world * local;
                            let instance = instances.is_some().then_some(instance).or(placement);
                            match &surface {
                                Surface::Triangles(triangles) => trace(ray, matrix, triangles, node, instance, &mut nearest)?,
                                Surface::Enclosed(kind, points) => reached(world_box(matrix, points)?.and_then(|b| ray.entry(b)), node, kind),
                            }
                            Ok(())
                        })?;
                    }
                }
                continue;
            }
            if !shown(pose, node) {
                continue;
            }
            if let Some((asset, local, owner, _)) = self.nodes[node].embedded {
                let imported = &self.imports[asset].document;
                if imported.nodes().nth(local).context("unknown imported node")?.mesh().is_none() {
                    continue;
                }
                let sampled = assets.entry(asset).or_insert_with(|| self.asset_pose(asset, pose));
                if sampled.visibility[local] == 0 || sampled.collapsed[local] {
                    continue;
                }
                let triangles = self.imported_triangles(asset, local, sampled)?;
                self.for_subtree_placement(owner, pose, None, |world, instance| {
                    trace(ray, world, &triangles, node, instance, &mut nearest)
                })?;
            } else if let Some(local) = self.splat_bounds(node)? {
                let points = corners(local).map(|p| p.to_array());
                self.for_subtree_placement(node, pose, None, |world, _| {
                    reached(world_box(world, &points)?.and_then(|b| ray.entry(b)), node, "Gaussian splat");
                    Ok(())
                })?;
            }
        }
        if let Some(Enclosed { distance, node, kind }) = enclosed
            && nearest.as_ref().is_none_or(|hit: &Hit| distance <= hit.distance)
        {
            anyhow::bail!(
                "not built yet: ray hits on {kind} geometry; node {:?} is nearer than any triangle on this ray",
                self.nodes[node].node.name
            );
        }
        let Some(hit) = nearest else {
            return Ok(Value::Null);
        };
        let [a, b, c] = hit.corners;
        let mut normal = (b - a).cross(c - a).normalize();
        if normal.dot(ray.direction) > 0. {
            normal = -normal;
        }
        ensure!(
            normal.is_finite(),
            "ask: evaluated geometry is not finite; correct its positions or animation"
        );
        let name = &self.nodes[hit.node].node.name;
        let mut answer = json!({
            "node": (!name.is_empty()).then_some(name),
            "point": (ray.origin + ray.direction * hit.distance).as_vec3().to_array(),
            "normal": normal.as_vec3().to_array(),
            "distance": hit.distance as f32,
        });
        if let Some(instance) = hit.instance {
            answer["instance"] = json!(instance);
        }
        Ok(answer)
    }
}

/// Drawn at this pose: visible with its ancestors and not collapsed by a zero scale.
fn shown(pose: &Pose, mut node: usize) -> bool {
    loop {
        let evaluated = &pose.nodes[node];
        if !evaluated.node.visibility.visible || evaluated.node.transform.scale.contains(&0.) {
            return false;
        }
        match evaluated.parent {
            Some(parent) => node = parent,
            None => return true,
        }
    }
}

/// Keep the nearer of `nearest` and the ray's nearest hit on these triangles.
fn trace(
    ray: &Ray,
    matrix: Mat4,
    triangles: &[[f32; 3]],
    node: usize,
    instance: Option<usize>,
    nearest: &mut Option<Hit>,
) -> Result<()> {
    let matrix: DMat4 = matrix.as_dmat4();
    // A zero world scale hides the placement.
    if triangles.is_empty() || matrix.determinant() == 0. {
        return Ok(());
    }
    let inverse = matrix.inverse();
    let local = Sheared::new(
        inverse.transform_point3(ray.origin),
        inverse.transform_vector3(ray.direction),
    );
    // Strictly nearer than the hit so far; at most the ray's length.
    let mut limit = nearest.as_ref().map_or(ray.max_distance.next_up(), |hit| hit.distance);
    let mut found = None;
    for triangle in triangles.chunks_exact(3) {
        let corners = [0, 1, 2].map(|i| DVec3::from_array(triangle[i].map(f64::from)));
        ensure!(
            corners.iter().all(|p| p.is_finite()),
            "ask: evaluated geometry is not finite; correct its positions or animation"
        );
        if let Some(distance) = local.hit(corners)
            && distance >= 0.
            && distance < limit
        {
            limit = distance;
            found = Some(corners);
        }
    }
    if let Some(corners) = found {
        *nearest = Some(Hit {
            distance: limit,
            node,
            instance,
            corners: corners.map(|p| matrix.transform_point3(p)),
        });
    }
    Ok(())
}

/// The world box of points placed by `matrix`; none for no points.
fn world_box(matrix: Mat4, points: &[[f32; 3]]) -> Result<Option<(DVec3, DVec3)>> {
    let mut bounds: Option<Bounds> = None;
    for &p in points {
        super::spatial::include(&mut bounds, matrix.transform_point3(Vec3::from_array(p)))?;
    }
    Ok(bounds.map(|(lo, hi)| (lo.as_dvec3(), hi.as_dvec3())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ask::Reader;

    #[test]
    fn different_rays_reuse_material_declarations_until_reopen() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let path = base.join("paint.slang");
        std::fs::write(
            &path,
            "import vork;\n\
             struct Inputs {};\n\
             Closure surface(ShadingContext c, Inputs i) { Closure x = {}; return x; }\n",
        )?;
        let scene = std::sync::Arc::new(crate::test_scene(
            json!({
                "version": 2,
                "render": {"duration": 2},
                "nodes": [
                    {"type": "camera", "name": "camera", "translation": [0, 0, 3]},
                    {"name": "box_a", "type": "mesh", "geometry": {"std": "box", "size": [2, 2, 2]}, "materials": ["paint_a"]},
                    {"name": "box_b", "type": "mesh", "translation": [4, 0, 0], "geometry": {"std": "box", "size": [2, 2, 2]}, "materials": ["paint_b"]}
                ],
                "materials": {
                    "paint_a": {"program": "paint", "inputs": {}},
                    "paint_b": {"program": "paint", "inputs": {}}
                },
                "programs": {"paint": {"file": "paint.slang"}},
                "animation": [{"tracks": [
                    {"path": ["nodes", "box_b", "active"], "keys": [[0, false], [1, true]]}
                ]}]
            }),
            base,
        )?);
        let open = || Reader::new(scene.clone(), base, Default::default(), None);
        let ray = |x, at| json!([{"ray": {"origin": [x, 0, 3], "direction": [0, 0, -1]}, "at": at}]);
        let reader = open();
        assert_eq!(reader.ask(&ray(0, 0), None)?[0]["node"], "box_a");
        // Subsequent rays and other materials sharing the same program reuse this revision's declarations.
        std::fs::write(&path, "invalid Slang")?;
        assert!(reader.ask(&ray(8, 0), None)?[0].is_null());
        assert_eq!(reader.ask(&ray(4, 1), None)?[0]["node"], "box_b");
        assert!(open().ask(&ray(0, 0), None).is_err());
        Ok(())
    }

    #[test]
    fn displaced_material_refusal_is_cached_until_reopen() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let path = base.join("bump.slang");
        std::fs::write(
            &path,
            "import vork;\n\
             struct Inputs {};\n\
             float3 displace(DisplacementContext c, Inputs i) { return c.NORMAL * 0.1; }\n\
             Closure surface(ShadingContext c, Inputs i) { Closure x = {}; return x; }\n",
        )?;
        let scene = std::sync::Arc::new(crate::test_scene(
            json!({
                "version": 2,
                "nodes": [
                    {"type": "camera", "name": "camera", "translation": [0, 0, 3]},
                    {"name": "box", "type": "mesh", "geometry": {"std": "box", "size": [2, 2, 2]}, "materials": ["bump"]}
                ],
                "materials": {"bump": {"program": "bump", "inputs": {}}},
                "programs": {"bump": {"file": "bump.slang"}}
            }),
            base,
        )?);
        let open = || Reader::new(scene.clone(), base, Default::default(), None);
        let ray = |x| json!([{"ray": {"origin": [x, 0, 3], "direction": [0, 0, -1]}}]);
        let reader = open();
        let first = reader.ask(&ray(0), None).unwrap_err();
        assert!(format!("{first:#}").contains("not built yet: this answer needs the GPU program"), "{first:#}");
        // Overwrite with non-displacing code; same reader keeps the cached refusal until reopen.
        std::fs::write(
            &path,
            "import vork;\n\
             struct Inputs {};\n\
             Closure surface(ShadingContext c, Inputs i) { Closure x = {}; return x; }\n",
        )?;
        let second = reader.ask(&ray(3), None).unwrap_err();
        assert!(format!("{second:#}").contains("not built yet: this answer needs the GPU program"), "{second:#}");
        assert_eq!(open().ask(&ray(0), None)?[0]["node"], "box");
        Ok(())
    }
}
