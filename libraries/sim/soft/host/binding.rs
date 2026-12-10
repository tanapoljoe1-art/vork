//! Closest rest triangles for a separate render surface. The point-to-face
//! offset is transported in the face frame, preserving pile height and prints.
use anyhow::{Result, ensure};
use glam::DVec3;

pub struct Binding {
    pub face: usize,
    pub weights: [f64; 3],
    pub offset: [f64; 3],
}

struct Node {
    lo: DVec3,
    hi: DVec3,
    start: usize,
    end: usize,
    children: Option<[usize; 2]>,
}

pub struct Boundary<'a> {
    points: &'a [DVec3],
    triangles: &'a [[usize; 3]],
    order: Vec<usize>,
    nodes: Vec<Node>,
}

impl Boundary<'_> {
    pub fn new<'a>(points: &'a [DVec3], triangles: &'a [[usize; 3]]) -> Result<Boundary<'a>> {
        ensure!(!triangles.is_empty(), "empty visual binding boundary");
        let mut boundary = Boundary {
            points,
            triangles,
            order: (0..triangles.len()).collect(),
            nodes: Vec::new(),
        };
        boundary.partition(0, triangles.len());
        Ok(boundary)
    }
    fn partition(&mut self, start: usize, end: usize) -> usize {
        let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for &i in &self.order[start..end] {
            for v in self.triangles[i] {
                lo = lo.min(self.points[v]);
                hi = hi.max(self.points[v]);
            }
        }
        let index = self.nodes.len();
        self.nodes.push(Node {
            lo,
            hi,
            start,
            end,
            children: None,
        });
        if end - start > 8 {
            let axis = (hi - lo).max_position();
            let centroid = |i: usize| {
                self.triangles[i]
                    .iter()
                    .map(|&v| self.points[v][axis])
                    .sum::<f64>()
            };
            let mid = (end - start) / 2;
            self.order[start..end].select_nth_unstable_by(mid, |&i, &j| {
                centroid(i).total_cmp(&centroid(j)).then(i.cmp(&j))
            });
            let left = self.partition(start, start + mid);
            let right = self.partition(start + mid, end);
            self.nodes[index].children = Some([left, right]);
        }
        index
    }
    fn distance(&self, node: usize, p: DVec3) -> f64 {
        let n = &self.nodes[node];
        p.distance_squared(p.clamp(n.lo, n.hi))
    }
    fn nearest(&self, node: usize, p: DVec3, best: &mut (f64, usize, DVec3)) {
        let n = &self.nodes[node];
        if self.distance(node, p) > best.0 {
            return;
        }
        if let Some([mut a, mut b]) = n.children {
            if self.distance(a, p) > self.distance(b, p) {
                std::mem::swap(&mut a, &mut b);
            }
            self.nearest(a, p, best);
            self.nearest(b, p, best);
        } else {
            for &i in &self.order[n.start..n.end] {
                let [a, b, c] = self.triangles[i].map(|v| self.points[v]);
                let weights = closest_weights(p, a, b, c);
                let d = p.distance_squared(weights.x * a + weights.y * b + weights.z * c);
                if d < best.0 || (d == best.0 && i < best.1) {
                    *best = (d, i, weights);
                }
            }
        }
    }
    pub fn bind(&self, p: DVec3) -> Result<Binding> {
        let mut best = (f64::INFINITY, usize::MAX, DVec3::ZERO);
        self.nearest(0, p, &mut best);
        ensure!(best.0.is_finite(), "no finite face for visual point");
        let (_, face, w) = best;
        let [a, b, c] = self.triangles[face].map(|v| self.points[v]);
        let u = (b - a).normalize();
        let n = (b - a).cross(c - a).normalize();
        let v = n.cross(u);
        let delta = p - (w.x * a + w.y * b + w.z * c);
        Ok(Binding {
            face,
            weights: w.to_array(),
            offset: [delta.dot(u), delta.dot(v), delta.dot(n)],
        })
    }
}

// If the orthogonal projection is outside the triangle the closest point
// lies on one of its three closed edges.
fn closest_weights(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let e = b - a;
    let f = c - a;
    let n = e.cross(f);
    let nn = n.length_squared();
    let u = (p - a).cross(f).dot(n) / nn;
    let v = e.cross(p - a).dot(n) / nn;
    if u >= 0. && v >= 0. && u + v <= 1. {
        return DVec3::new(1. - u - v, u, v);
    }
    let pts = [a, b, c];
    let axes = [DVec3::X, DVec3::Y, DVec3::Z];
    let mut dist = f64::INFINITY;
    let mut w = DVec3::X;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let edge = pts[j] - pts[i];
        let t = ((p - pts[i]).dot(edge) / edge.length_squared()).clamp(0., 1.);
        let d = p.distance_squared(pts[i] + edge * t);
        if d < dist {
            dist = d;
            w = axes[i] * (1. - t) + axes[j] * t;
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_offset_follows_rotated_face_and_ties_choose_first_face() {
        let p = [DVec3::ZERO, DVec3::X, DVec3::Y];
        let faces = [[0, 1, 2], [0, 1, 2]];
        let boundary = Boundary::new(&p, &faces).unwrap();
        for point in [DVec3::new(0.25, 0.25, 0.02), DVec3::new(-0.1, 0.5, 0.02)] {
            let b = boundary.bind(point).unwrap();
            assert_eq!(b.face, 0);
            let q = glam::DQuat::from_rotation_y(1.2);
            let reconstructed =
                q * p[1] * b.weights[1] + q * p[2] * b.weights[2] + q * DVec3::from(b.offset);
            assert!(reconstructed.distance(q * point) < 1e-12);
        }
    }
}

pub struct Visual {
    pub path: String,
    pub edges: super::super::VisualEdges,
    pub points: Vec<DVec3>,
    pub faces: Vec<[usize; 3]>,
    pub boundary_rows: Vec<[usize; 3]>,
    pub weights: Vec<[f64; 3]>,
    pub offsets: Vec<[f64; 3]>,
    pub world_to_mesh: glam::DMat4,
}

pub fn visuals(
    stage: &vork_usd::PhysicsIntent,
    body_path: &str,
    placement: glam::DMat4,
    body: &super::rest::Body,
) -> Result<Vec<Visual>> {
    use super::rest::{points, triangles};
    use anyhow::Context;
    let basis = super::rest::stage_basis(stage);
    let boundary_points: Vec<_> = body
        .embedding
        .iter()
        .map(|(ids, w)| ids.iter().zip(w).map(|(&i, &v)| body.rest[i] * v).sum())
        .collect();
    let boundary = Boundary::new(&boundary_points, &body.faces)?;
    let cooking_path = stage.prims[body_path]
        .fields
        .get("physxDeformableBody:cookingSourceMesh")
        .and_then(|f| f.value.get(0))
        .and_then(|v| v.as_str());
    let mut visuals = Vec::new();
    for (path, prim) in &stage.prims {
        if prim.body.as_deref() != Some(body_path)
            || prim.prim_type != "Mesh"
            || matches!(prim.purpose.as_deref(), Some("guide" | "proxy"))
        {
            continue;
        }
        let world = placement * basis * glam::DMat4::from_cols_array(&prim.world);
        let mut render_points = points(prim, "points", world)?;
        let pose = if prim
            .fields
            .contains_key("deformablePose:default:omniphysics:points")
        {
            points(prim, "deformablePose:default:omniphysics:points", world)?
        } else {
            render_points.clone()
        };
        ensure!(
            pose.len() == render_points.len(),
            "{path}: bind pose count differs from render points"
        );
        let counts = prim
            .fields
            .get("faceVertexCounts")
            .and_then(|f| f.value.as_array())
            .context("missing visual mesh face counts")?;
        ensure!(
            counts.iter().all(|v| v.as_u64() == Some(3)),
            "{path}: triangulate soft visual mesh"
        );
        let faces = triangles(prim, "faceVertexIndices", pose.len())?;
        let direct = cooking_path == Some(path.as_str())
            || prim
                .schemas
                .iter()
                .any(|s| s == "OmniPhysicsSurfaceDeformableSimAPI");
        let mut faces=faces;
        let mut pose=pose;
        let edges = if direct && !body.sample_edges.is_empty() {
            faces=body.faces.clone();
            body.sample_edges.clone()
        } else if !direct && matches!(body.elements, super::rest::Elements::Volume {..}) {
            let (refined,edges)=super::sampling::refine(&mut pose,&faces,3.0_f64.sqrt()*body.contact[0])?;
            faces=refined;
            edges
        } else { Default::default() };
        let mut ordered: Vec<_>=edges.iter().collect();
        ordered.sort_unstable_by_key(|(_, (mid,_))| *mid);
        for (&[a,b],&(mid,_)) in ordered {
            ensure!(mid==render_points.len(),"{path}: invalid visual split order");
            render_points.push((render_points[a]+render_points[b])*0.5);
            if direct { pose.push((pose[a]+pose[b])*0.5); }
        }
        let mut rows = Vec::with_capacity(pose.len());
        let mut weights = Vec::with_capacity(pose.len());
        let mut offsets = Vec::with_capacity(pose.len());
        if direct {
            ensure!(
                pose.len() == boundary_points.len(),
                "{path}: source identity count mismatch"
            );
            for i in 0..pose.len() {
                rows.push([i; 3]);
                weights.push([1., 0., 0.]);
                offsets.push([0.; 3]);
            }
        } else {
            for p in pose {
                let bind = boundary.bind(p)?;
                rows.push(body.faces[bind.face]);
                weights.push(bind.weights);
                offsets.push(bind.offset);
            }
        }
        let world_to_mesh = basis * world.inverse();
        ensure!(
            world_to_mesh.is_finite(),
            "{path}: singular visual bind transform"
        );
        visuals.push(Visual {
            path: path.clone(),
            edges,
            points: render_points
                .iter()
                .map(|&p| world_to_mesh.transform_point3(p))
                .collect(),
            faces,
            boundary_rows: rows,
            weights,
            offsets,
            world_to_mesh,
        });
    }
    Ok(visuals)
}
