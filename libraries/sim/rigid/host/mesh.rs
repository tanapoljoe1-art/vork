//! Immutable local-space triangle hierarchy for a fixed collider. Preorder
//! nodes carry an escape index so a GPU traversal needs no bounded stack.
//!
//! The hierarchy is acceleration data derived from the solver's triangle
//! rows. It is part of the expanded solver, which scene admission rebuilds
//! from the solver record and compares exactly, so no authored node is trusted.
use super::solids::column;
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Mat3, Mat4, Quat, Vec3};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use vork_scene::v2::{
    Active, Buffer, BufferType, FileSpans, Node as SceneNode, NodeKind, NodeProperty, Scene, Topology, TrackTarget,
};

/// One preorder node, local to its mesh: `escape` is the first node after
/// this subtree and `triangle` is the mesh-local triangle of a leaf.
pub(super) struct Node {
    pub lower: Vec3,
    pub upper: Vec3,
    pub escape: u32,
    pub triangle: Option<u32>,
}

struct Leaf {
    lower: DVec3,
    upper: DVec3,
    centre: DVec3,
    triangle: u32,
}

fn surface_area(lower: DVec3, upper: DVec3) -> f64 {
    let e = (upper - lower).max(DVec3::ZERO);
    2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
}

/// Deterministic 16-bin SAH preorder BVH builder with escape indices.
/// Preserves the exact same single-precision leaf bounds and preorder escape
/// layout while tightening internal bounds on heterogeneous architectural and
/// terrain meshes compared to naive median splitting.
fn sah_preorder_bvh(leaves: &mut [Leaf]) -> Vec<Node> {
    const BINS: usize = 16;

    fn recurse(leaves: &mut [Leaf], nodes: &mut Vec<Node>) -> (DVec3, DVec3) {
        let index = nodes.len();
        nodes.push(Node {
            lower: Vec3::ZERO,
            upper: Vec3::ZERO,
            escape: 0,
            triangle: None,
        });
        if leaves.len() == 1 {
            let leaf = &leaves[0];
            nodes[index].lower = leaf.lower.as_vec3();
            nodes[index].upper = leaf.upper.as_vec3();
            nodes[index].escape = (index + 1) as u32;
            nodes[index].triangle = Some(leaf.triangle);
            return (leaf.lower, leaf.upper);
        }

        let (mut c_lo, mut c_hi) = (leaves[0].centre, leaves[0].centre);
        for leaf in &leaves[1..] {
            c_lo = c_lo.min(leaf.centre);
            c_hi = c_hi.max(leaf.centre);
        }
        let extent = c_hi - c_lo;
        let fallback_axis = extent.max_position();

        let mut split_idx = leaves.len() / 2;
        let mut used_sah = false;

        if leaves.len() > 4 && extent[fallback_axis] > 0.0 {
            let mut best_cost = f64::INFINITY;
            let mut best_axis = fallback_axis;
            let mut best_bin = 0usize;

            for axis in 0..3 {
                let span = extent[axis];
                if span <= 0.0 {
                    continue;
                }
                let inv_span = (BINS as f64) / span;
                let mut bin_lo = [DVec3::INFINITY; BINS];
                let mut bin_hi = [DVec3::NEG_INFINITY; BINS];
                let mut bin_count = [0usize; BINS];

                for leaf in leaves.iter() {
                    let b = (((leaf.centre[axis] - c_lo[axis]) * inv_span) as usize).min(BINS - 1);
                    bin_lo[b] = bin_lo[b].min(leaf.lower);
                    bin_hi[b] = bin_hi[b].max(leaf.upper);
                    bin_count[b] += 1;
                }

                let mut prefix_area = [0.0_f64; BINS - 1];
                let mut prefix_count = [0usize; BINS - 1];
                let (mut lo, mut hi, mut cnt) = (DVec3::INFINITY, DVec3::NEG_INFINITY, 0usize);
                for b in 0..(BINS - 1) {
                    if bin_count[b] > 0 {
                        lo = lo.min(bin_lo[b]);
                        hi = hi.max(bin_hi[b]);
                        cnt += bin_count[b];
                    }
                    prefix_count[b] = cnt;
                    prefix_area[b] = if cnt > 0 { surface_area(lo, hi) } else { 0.0 };
                }

                let (mut r_lo, mut r_hi, mut r_cnt) = (DVec3::INFINITY, DVec3::NEG_INFINITY, 0usize);
                for b in (1..BINS).rev() {
                    if bin_count[b] > 0 {
                        r_lo = r_lo.min(bin_lo[b]);
                        r_hi = r_hi.max(bin_hi[b]);
                        r_cnt += bin_count[b];
                    }
                    let l_cnt = prefix_count[b - 1];
                    if l_cnt == 0 || r_cnt == 0 {
                        continue;
                    }
                    let cost = (l_cnt as f64) * prefix_area[b - 1]
                        + (r_cnt as f64) * surface_area(r_lo, r_hi);
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_bin = b;
                    }
                }
            }

            if best_bin > 0 && best_cost.is_finite() {
                let span = extent[best_axis];
                let inv_span = (BINS as f64) / span;
                let mut left = 0usize;
                let mut right = leaves.len();
                while left < right {
                    let b = (((leaves[left].centre[best_axis] - c_lo[best_axis]) * inv_span) as usize)
                        .min(BINS - 1);
                    if b < best_bin {
                        left += 1;
                    } else {
                        right -= 1;
                        leaves.swap(left, right);
                    }
                }
                if left > 0 && left < leaves.len() {
                    split_idx = left;
                    used_sah = true;
                }
            }
        }

        if !used_sah {
            leaves.select_nth_unstable_by(split_idx, |a, b| {
                a.centre[fallback_axis]
                    .total_cmp(&b.centre[fallback_axis])
                    .then(a.triangle.cmp(&b.triangle))
            });
        }

        let (left_slice, right_slice) = leaves.split_at_mut(split_idx);
        let (l_lo, l_hi) = recurse(left_slice, nodes);
        let (r_lo, r_hi) = recurse(right_slice, nodes);
        let lower = l_lo.min(r_lo);
        let upper = l_hi.max(r_hi);
        nodes[index].lower = lower.as_vec3();
        nodes[index].upper = upper.as_vec3();
        nodes[index].escape = nodes.len() as u32;
        (lower, upper)
    }

    let mut nodes = Vec::with_capacity(2 * leaves.len());
    recurse(leaves, &mut nodes);
    nodes
}

/// Build the hierarchy of single-precision triangles, as the solver's rows
/// store them. Bounds are exact: the minimum of single-precision values is
/// one of them, and the split uses deterministic 16-bin SAH with a total-order
/// median fallback, so the result depends only on the triangles and their order.
pub(super) fn hierarchy(triangles: &[[Vec3; 3]]) -> Result<Vec<Node>> {
    ensure!(
        !triangles.is_empty() && triangles.len() <= (u32::MAX as usize).div_ceil(2),
        "fixed mesh needs a representable nonempty triangle hierarchy"
    );
    let mut leaves = Vec::with_capacity(triangles.len());
    for (index, triangle) in triangles.iter().enumerate() {
        ensure!(
            triangle.iter().all(|v| v.is_finite()),
            "invalid fixed mesh triangle {index}"
        );
        let [a, b, c] = triangle.map(|v| v.as_dvec3());
        ensure!(
            (b - a).cross(c - a).length_squared() > 0.,
            "degenerate fixed mesh triangle {index}"
        );
        leaves.push(Leaf {
            lower: a.min(b).min(c),
            upper: a.max(b).max(c),
            centre: (a + b + c) / 3.,
            triangle: index as u32,
        });
    }
    Ok(sah_preorder_bvh(&mut leaves))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_links_skip_disjoint_subtrees_and_keep_authored_ids() {
        let triangles: Vec<_> = [10., 80., 1., -20., 4.]
            .map(|x| {
                let p = Vec3::X * x;
                [p, p + Vec3::Y, p + Vec3::Z]
            })
            .into();
        let nodes = hierarchy(&triangles).unwrap();
        let mut hits = Vec::new();
        let mut i = 0;
        while let Some(node) = nodes.get(i) {
            if node.upper.x < 0. || node.lower.x > 5. {
                assert!(node.escape as usize > i);
                i = node.escape as usize;
            } else {
                hits.extend(node.triangle);
                i += 1;
            }
        }
        hits.sort();
        assert_eq!(hits, [2, 4]);
    }

    #[test]
    fn edge_info_classifies_flat_convex_concave_open_and_t_junction_edges() {
        // Two coplanar floor triangles sharing diagonal (0,0,0)-(1,0,1), normal +Y:
        // T0: (0,0,0), (0,0,1), (1,0,1) -> edge 0: (0,0,0)-(0,0,1) open, edge 1: (0,0,1)-(1,0,1) open, edge 2: (1,0,1)-(0,0,0) flat
        // T1: (0,0,0), (1,0,1), (1,0,0) -> edge 0: (0,0,0)-(1,0,1) flat, edge 1: (1,0,1)-(1,0,0) step, edge 2: (1,0,0)-(0,0,0) open
        // T2: vertical step rising +Y at x=1: (1,0,0), (1,0,1), (1,1,1) -> concave wrt T1 (+pi/2)
        // T3: top of step going +X at y=1: (1,1,0), (1,1,1), (2,1,1) -> shares (1,1,0)-(1,1,1) with T4 (vertical)
        // Let's also test a convex 90-degree fold: T4 drops -Y from T0's edge 0: (0,0,1), (0,0,0), (0,-1,0)
        let tris = vec![
            [Vec3::new(0., 0., 0.), Vec3::new(0., 0., 1.), Vec3::new(1., 0., 1.)],
            [Vec3::new(0., 0., 0.), Vec3::new(1., 0., 1.), Vec3::new(1., 0., 0.)],
            [Vec3::new(1., 0., 0.), Vec3::new(1., 0., 1.), Vec3::new(1., 1., 1.)],
            [Vec3::new(0., 0., 1.), Vec3::new(0., 0., 0.), Vec3::new(0., -1., 0.)],
        ];
        let info = edge_info(&tris);
        let half_pi = std::f64::consts::FRAC_PI_2;
        // T0 edge 0 (convex 90 deg drop to T3): negative half_pi
        assert!((info[0][0] + half_pi).abs() < 1e-5, "convex edge: {:?}", info[0]);
        // T0 edge 1 (open boundary)
        assert_eq!(info[0][1], OPEN_EDGE_ANGLE);
        // T0 edge 2 (flat diagonal seam with T1)
        assert_eq!(info[0][2], 0.0);
        // T1 edge 0 (flat diagonal seam with T0)
        assert_eq!(info[1][0], 0.0);
        // T1 edge 1 (concave 90 deg wall T2 rising +Y): positive half_pi
        assert!((info[1][1] - half_pi).abs() < 1e-5, "concave edge: {:?}", info[1]);
        // T1 edge 2 (open boundary)
        assert_eq!(info[1][2], OPEN_EDGE_ANGLE);

        // Non-manifold T-junction: flat floor T_a + flat continuation T_b + rising wall T_c all on edge (0,0,0)-(0,0,1).
        let tjunc = vec![
            [Vec3::new(0., 0., 0.), Vec3::new(0., 0., 1.), Vec3::new(-1., 0., 0.)],
            [Vec3::new(0., 0., 1.), Vec3::new(0., 0., 0.), Vec3::new(1., 0., 0.)],
            [Vec3::new(0., 0., 1.), Vec3::new(0., 0., 0.), Vec3::new(0., 1., 0.)],
        ];
        let tinfo = edge_info(&tjunc);
        assert_eq!(tinfo[0][0], 0.0, "T-junction edge must clamp on both sides");
    }

    #[test]
    fn sah_hierarchy_covers_heterogeneous_triangles_deterministically() {
        // Large floor triangles + dense cluster of tiny bevel triangles (architectural mesh pattern).
        let mut tris = vec![
            [Vec3::new(-50., 0., -50.), Vec3::new(-50., 0., 50.), Vec3::new(50., 0., 50.)],
            [Vec3::new(-50., 0., -50.), Vec3::new(50., 0., 50.), Vec3::new(50., 0., -50.)],
        ];
        for i in 0..64 {
            let x = 10.0 + (i % 8) as f32 * 0.05;
            let z = 10.0 + (i / 8) as f32 * 0.05;
            tris.push([
                Vec3::new(x, 0.1, z),
                Vec3::new(x, 0.1, z + 0.04),
                Vec3::new(x + 0.04, 0.12, z),
            ]);
        }
        let nodes_a = hierarchy(&tris).unwrap();
        let nodes_b = hierarchy(&tris).unwrap();
        assert_eq!(nodes_a.len(), nodes_b.len());
        let mut leaves = Vec::new();
        for (a, b) in nodes_a.iter().zip(&nodes_b) {
            assert_eq!(a.lower, b.lower);
            assert_eq!(a.upper, b.upper);
            assert_eq!(a.escape, b.escape);
            assert_eq!(a.triangle, b.triangle);
            if let Some(t) = a.triangle {
                leaves.push(t);
            }
        }
        leaves.sort();
        assert_eq!(leaves, (0..tris.len() as u32).collect::<Vec<_>>());
    }
}

/// Use regular scene expansion and lowering so collider resources resolve as
/// they would at admission. Expand only drawn generator geometry, omit the
/// solver programs this build replaces, and keep only `simulation.state` from
/// any partial or existing schedule so `Scene::writes_buffer` classifies
/// simulation-state and read-only bindings the same way admission does.
pub(crate) fn collider_scene_with_geometries(document: &Value, base: &std::path::Path, nodes: &HashSet<&str>,
    geometries: &HashSet<&str>, replaced: Option<&Map<String, Value>>) -> Result<Scene> {
    let document = document.as_object().context("supply a scene object")?;
    let mut scene = crate::expand::expand_drawn_with_geometries(document, base, nodes, geometries)?;
    if let (Some(owned), Some(programs)) = (replaced, scene.get_mut("programs").and_then(Value::as_object_mut)) {
        programs.retain(|name, _| !owned.contains_key(name));
    }
    let state: Vec<Value> = scene
        .get("simulation")
        .and_then(|sim| sim.get("state"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|entry| entry.is_string())
        .cloned()
        .collect();
    let root = scene.as_object_mut().context("supply a scene object")?;
    if state.is_empty() {
        root.remove("simulation");
    } else {
        root.insert(
            "simulation".into(),
            serde_json::json!({"t0": 0, "dt": 1, "seed": 0, "state": state, "init": [], "steps": []}),
        );
    }
    let source = serde_json::value_to_vec(&scene)?;
    Scene::parse_value_with_source(scene, &source, None, || vork_scene::v2::diagnostics::read_document(&source))
}

/// Extract local-space indexed triangles for a named geometry (used by `convex_decomposition`).
pub(super) fn geometry_triangles(
    scene: &Scene,
    words: crate::sim::BufferWords,
    geometry_name: &str,
) -> Result<(Vec<DVec3>, Vec<[usize; 3]>)> {
    let shape = scene
        .geometry
        .get(geometry_name)
        .with_context(|| format!("convex_decomposition: unknown geometry {geometry_name:?}"))?;
    ensure!(
        shape.take.is_none()
            && shape.subdivision.is_none()
            && shape.face_vertex_counts.is_none()
            && matches!(shape.topology, Topology::Triangles),
        "convex_decomposition: geometry {geometry_name:?} must be an undeformed triangle mesh"
    );
    let positions = shape
        .attributes
        .get("POSITION")
        .with_context(|| format!("convex_decomposition: geometry {geometry_name:?} is missing POSITION"))?;
    let load_words = |name: &str, kind: BufferType| -> Result<Arc<Vec<u32>>> {
        ensure!(
            !scene.writes_buffer(name),
            "convex_decomposition: geometry {geometry_name:?} must use constant position and index buffers"
        );
        let buffer = scene.buffers.get(name).with_context(|| format!("unknown buffer {name}"))?;
        ensure!(
            buffer.element_type == kind && buffer.grid.is_none(),
            "convex_decomposition: give {} {kind:?} rows for {geometry_name:?}",
            if kind == BufferType::Vec3 { "position" } else { "index" }
        );
        let w = words(name).with_context(|| format!("buffer {name}"))?;
        ensure!(w.len() % kind.width() == 0, "buffer {name}: give whole {kind:?} rows");
        Ok(w)
    };
    let pos_words = load_words(positions, BufferType::Vec3)?;
    let points: Vec<DVec3> = pos_words
        .chunks_exact(3)
        .map(|p| Vec3::from_array(std::array::from_fn(|i| f32::from_bits(p[i]))).as_dvec3())
        .collect();
    ensure!(
        points.iter().all(|v| v.as_vec3().is_finite()),
        "convex_decomposition: nonfinite vertex in geometry {geometry_name:?}"
    );
    let indices: Vec<usize> = match &shape.indices {
        Some(index) => load_words(index, BufferType::U32)?.iter().map(|&i| i as usize).collect(),
        None => (0..points.len()).collect(),
    };
    ensure!(
        indices.len() % 3 == 0 && !indices.is_empty(),
        "convex_decomposition: geometry {geometry_name:?} needs nonempty triangle indices in triples"
    );
    let mut tris = Vec::with_capacity(indices.len() / 3);
    for (idx, t) in indices.chunks_exact(3).enumerate() {
        ensure!(
            t.iter().all(|&i| i < points.len()),
            "convex_decomposition: invalid triangle {idx} in geometry {geometry_name:?}"
        );
        let [a, b, c] = [points[t[0]], points[t[1]], points[t[2]]];
        if (b - a).cross(c - a).length_squared() > 0.0 {
            tris.push([t[0], t[1], t[2]]);
        }
    }
    ensure!(
        !tris.is_empty(),
        "convex_decomposition: geometry {geometry_name:?} has no nondegenerate triangles"
    );
    Ok((points, tris))
}

/// Extract local-space indexed triangles of a mesh node (used by `convex_decomposition` colliders).
pub(super) fn node_triangles(
    scene: &Scene,
    words: crate::sim::BufferWords,
    node_name: &str,
) -> Result<(Vec<DVec3>, Vec<[usize; 3]>)> {
    let mut path = Vec::new();
    ensure!(
        find(&scene.nodes, node_name, &mut path),
        "convex_decomposition: unknown collider node {node_name:?}"
    );
    let NodeKind::Mesh { geometry, .. } = &path.last().unwrap().kind else {
        anyhow::bail!("convex_decomposition collider {node_name:?}: bind a native mesh node");
    };
    geometry_triangles(scene, words, geometry)
}

/// The path from a root to the named node.
fn find<'a>(nodes: &'a [SceneNode], name: &str, path: &mut Vec<&'a SceneNode>) -> bool {
    for node in nodes {
        path.push(node);
        if node.name == name || find(&node.children, name, path) {
            return true;
        }
        path.pop();
    }
    false
}

pub(super) struct ColliderScene<'a> {
    scene: &'a Scene,
    targets: Vec<TrackTarget>,
}

impl<'a> ColliderScene<'a> {
    pub(super) fn new(scene: &'a Scene) -> Result<Self> {
        let targets = scene
            .resolved_tracks()?
            .into_iter()
            .map(|(_, target)| target)
            .collect();
        Ok(Self { scene, targets })
    }
}

fn unit_axis(axis: Vec3) -> Vec3 {
    let scale = axis.abs().max_element();
    if axis.is_finite() && scale > 0. {
        (axis / scale).normalize()
    } else {
        Vec3::ZERO
    }
}

/// The corners at one position form a ring: each corner names the next
/// corner at its position as `(triangle << 2) | corner`, and the last names
/// the first, so a search from any corner visits every triangle that shares
/// the vertex, and through it every triangle that shares an edge. Match
/// positions because render meshes can split their vertices at UV seams.
/// A corner that no other triangle touches names itself.
fn corner_rings(triangles: &[[Vec3; 3]], base: usize) -> Result<Vec<[usize; 3]>> {
    ensure!(
        base + triangles.len() <= 1 << 30,
        "reduce the fixed triangle count below 2^30 for sphere contacts"
    );
    let key = |p: Vec3| p.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() });
    let mut rings: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    for (triangle, points) in triangles.iter().enumerate() {
        for (corner, &point) in points.iter().enumerate() {
            rings.entry(key(point)).or_default().push(3 * triangle + corner);
        }
    }
    let mut next = vec![[0; 3]; triangles.len()];
    for corners in rings.into_values() {
        for (i, &corner) in corners.iter().enumerate() {
            let following = corners[(i + 1) % corners.len()];
            next[corner / 3][corner % 3] = (base + following / 3) << 2 | following % 3;
        }
    }
    Ok(next)
}

/// Open boundary edge sentinel (> pi) for `edge_info`.
pub(super) const OPEN_EDGE_ANGLE: f64 = 10.0;

/// Precompute per-edge signed dihedral angles for internal-edge Voronoi normal
/// clamping (adapted from Bullet Physics `btInternalEdgeUtility`, zlib license).
///
/// For each triangle `(v0, v1, v2)` with normal `n = normalize((v1-v0)x(v2-v0))`
/// and directed edge `e = (v_e -> v_{(e+1)%3})`, let `out = normalize(edge x n)`
/// point outward in the triangle plane. For every neighbour sharing that undirected
/// edge (matched by quantized vertex position so UV-split vertices weld cleanly),
/// let `theta = atan2(dot(w, n), dot(w, out))` where `w` is the neighbour's third
/// vertex projected perpendicular to the edge:
/// - `theta == 0`: flat coplanar seam -> both sides clamp (`0.0`).
/// - `theta < 0`: convex on `+n` side (max tilt `-theta`), concave on `-n` (`0.0`).
/// - `theta > 0`: concave on `+n` side (`0.0`), convex on `-n` (max tilt `+theta`).
/// Across multiple neighbours (non-manifold edges), each side keeps the minimum
/// allowed convex tilt; at most one side can be positive, so one signed scalar
/// encodes both sides exactly (`OPEN_EDGE_ANGLE` when the edge has no neighbour).
pub(super) fn edge_info(triangles: &[[Vec3; 3]]) -> Vec<[f64; 4]> {
    let vkey = |p: Vec3| p.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() });
    let ekey = |a: Vec3, b: Vec3| {
        let ka = vkey(a);
        let kb = vkey(b);
        if ka <= kb { (ka, kb) } else { (kb, ka) }
    };
    let mut adjacency: HashMap<([u32; 3], [u32; 3]), Vec<(usize, DVec3)>> =
        HashMap::with_capacity(triangles.len() * 3 / 2);
    for (ti, tri) in triangles.iter().enumerate() {
        for e in 0..3 {
            let a = tri[e];
            let b = tri[(e + 1) % 3];
            let opp = tri[(e + 2) % 3].as_dvec3();
            adjacency.entry(ekey(a, b)).or_default().push((ti, opp));
        }
    }
    let mut out = Vec::with_capacity(triangles.len());
    for (ti, tri) in triangles.iter().enumerate() {
        let p = tri.map(|v| v.as_dvec3());
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let mut angles = [OPEN_EDGE_ANGLE; 3];
        if n.length_squared() > 0.5 {
            for e in 0..3 {
                let a = tri[e];
                let b = tri[(e + 1) % 3];
                let Some(neighbors) = adjacency.get(&ekey(a, b)) else {
                    continue;
                };
                let edge_dir = (p[(e + 1) % 3] - p[e]).normalize_or_zero();
                let out_dir = edge_dir.cross(n).normalize_or_zero();
                if edge_dir.length_squared() <= 0.5 || out_dir.length_squared() <= 0.5 {
                    continue;
                }
                let mut has_neighbor = false;
                let mut max_pos = std::f64::consts::PI;
                let mut max_neg = std::f64::consts::PI;
                for &(other_ti, opp) in neighbors {
                    if other_ti == ti {
                        continue;
                    }
                    let mut w = opp - p[e];
                    w -= edge_dir * w.dot(edge_dir);
                    if w.length_squared() <= 1e-24 {
                        continue;
                    }
                    has_neighbor = true;
                    let theta = w.dot(n).atan2(w.dot(out_dir));
                    max_pos = max_pos.min((-theta).max(0.0));
                    max_neg = max_neg.min(theta.max(0.0));
                }
                if has_neighbor {
                    // Snap fp32 coplanar noise (< 1e-4 rad ~ 0.006 deg) to exact flat seam.
                    if max_pos < 1e-4 {
                        max_pos = 0.0;
                    }
                    if max_neg < 1e-4 {
                        max_neg = 0.0;
                    }
                    angles[e] = if max_pos > 0.0 {
                        -max_pos
                    } else if max_neg > 0.0 {
                        max_neg
                    } else {
                        0.0
                    };
                }
            }
        }
        out.push([angles[0], angles[1], angles[2], 0.0]);
    }
    out
}

/// A fixed triangle has two oriented faces. Its solver row is an immutable
/// support, and its stable ID is the mesh base plus the authored triangle ID.
pub(super) fn bake(
    colliders: &ColliderScene,
    words: crate::sim::BufferWords,
    collider: &serde_json::Value,
    base: usize,
    columns: &mut super::solids::Columns,
    sphere_contacts: bool,
) -> Result<usize> {
    let name = collider["node"]
        .as_str()
        .context("bind triangle_mesh to a fixed mesh node")?;
    let authored = colliders.scene;
    let mut path = Vec::new();
    ensure!(
        find(&authored.nodes, name, &mut path),
        "unknown fixed mesh node {name}"
    );
    let fixed = || {
        format!(
            "triangle_mesh collider {name} must be fixed; bind a static triangle proxy or use a convex collider for rigid motion"
        )
    };
    for target in &colliders.targets {
        if let TrackTarget::Node { node, property } = target {
            let moves = matches!(
                property,
                NodeProperty::Rotation
                    | NodeProperty::Translation
                    | NodeProperty::Scale
                    | NodeProperty::Target
                    | NodeProperty::Active
            ) || node == name && matches!(property, NodeProperty::MorphWeight(_));
            ensure!(
                !moves || !path.iter().any(|n| &n.name == node),
                "{}",
                fixed()
            );
        }
    }
    ensure!(
        path.iter()
            .all(|n| n.target.is_none() && matches!(n.active, Active::On(true))),
        "{}; remove targeting and active windows from the collider and its ancestors",
        fixed()
    );
    let NodeKind::Mesh {
        geometry,
        instances,
        skin,
        morph_weights,
        ..
    } = &path.last().unwrap().kind
    else {
        anyhow::bail!("triangle_mesh collider {name}: bind a native mesh node");
    };
    let shape = authored
        .geometry
        .get(geometry)
        .context("bind triangle_mesh to named geometry")?;
    ensure!(
        instances.is_none()
            && skin.is_none()
            && morph_weights.values().all(|&weight| weight == 0.)
            && shape.take.is_none()
            && shape.subdivision.is_none()
            && shape.face_vertex_counts.is_none()
            && matches!(shape.topology, Topology::Triangles),
        "{}; give one undeformed triangle mesh",
        fixed()
    );
    let world = path.iter().fold(Mat4::IDENTITY, |world, node| {
        world * node.transform.matrix()
    });
    let linear = Mat3::from_mat4(world);
    let x = unit_axis(linear.x_axis);
    let y = unit_axis(linear.y_axis);
    let third = unit_axis(linear.z_axis);
    let cross = x.cross(y);
    // Match sample_collider: bound roundoff by the sum of the six determinant
    // term magnitudes. A small volume without cancellation remains valid.
    use glam::Vec3Swizzles;
    let (ax, ay, az) = (x.abs(), y.abs(), third.abs());
    let cofactor_bound = ax.yzx() * ay.zxy() + ax.zxy() * ay.yzx();
    ensure!(
        cross.dot(third).abs() > (8. * f32::EPSILON) * cofactor_bound.dot(az),
        "triangle_mesh collider {name}: give a finite, nonsingular world transform"
    );
    let z = unit_axis(cross);
    let rotation = Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z)).normalize();
    // The sampler uses the same proper rotation. Bake the residual linear map
    // into the vertices and BVH, including inherited shear or a reflection.
    let residual = (Mat3::from_quat(rotation.conjugate()) * linear).as_dmat3();
    let positions = shape
        .attributes
        .get("POSITION")
        .context("give fixed mesh POSITION")?;
    // The rows the GPU reads, through the caller: what installation uploads.
    let words = |name: &str, kind: BufferType| -> Result<std::sync::Arc<Vec<u32>>> {
        ensure!(
            !authored.writes_buffer(name),
            "{}; use constant position and index buffers",
            fixed()
        );
        let buffer = authored.buffers.get(name).with_context(|| format!("unknown buffer {name}"))?;
        ensure!(buffer.element_type == kind && buffer.grid.is_none(),
            "give fixed triangle collision geometry {} {kind:?} rows", if kind == BufferType::Vec3 { "position" } else { "index" });
        let words = words(name).with_context(|| format!("buffer {name}"))?;
        ensure!(words.len() % kind.width() == 0, "buffer {name}: give whole {kind:?} rows");
        Ok(words)
    };
    let position_words = words(positions, BufferType::Vec3)?;
    // The solver stores single-precision rows. Round once here so the
    // hierarchy below and admission's rebuild read the same triangles.
    let points: Vec<Vec3> = position_words
        .chunks_exact(3)
        .map(|p| (residual * Vec3::from_array(std::array::from_fn(|i| f32::from_bits(p[i]))).as_dvec3()).as_vec3())
        .collect();
    let indices: Vec<usize> = match &shape.indices {
        Some(index) => words(index, BufferType::U32)?.iter().map(|&i| i as usize).collect(),
        None => (0..points.len()).collect(),
    };
    ensure!(
        indices.len() % 3 == 0,
        "fixed mesh needs triangle indices in triples"
    );
    let mut tris = Vec::with_capacity(indices.len() / 3);
    for (index, t) in indices.chunks_exact(3).enumerate() {
        ensure!(
            t.iter().all(|&i| i < points.len()),
            "invalid fixed mesh triangle {index}"
        );
        tris.push([points[t[0]], points[t[1]], points[t[2]]]);
    }
    let nodes = hierarchy(&tris)
        .with_context(|| format!("triangle_mesh collider {name:?} (geometry {geometry:?})"))?;
    if sphere_contacts {
        for corners in corner_rings(&tris, base)? {
            for next in corners {
                columns.whole(column!("corner_ring"), next);
            }
        }
    }
    for info in edge_info(&tris) {
        columns.float(column!("mesh_edge_info"), &info);
    }
    let start = columns.len(column!("mesh_escape"));
    columns.whole(column!("mesh_start"), start);
    columns.whole(column!("mesh_base"), base);
    columns.whole(column!("mesh_end"), start + nodes.len());
    for n in nodes {
        // Double precision carries each single-precision bound exactly.
        columns.vector(column!("mesh_lower"), n.lower.as_dvec3());
        columns.vector(column!("mesh_upper"), n.upper.as_dvec3());
        columns.whole(column!("mesh_escape"), start + n.escape as usize);
        columns.whole(
            column!("mesh_leaf"),
            n.triangle.map_or(u32::MAX as usize, |t| base + t as usize),
        );
    }
    let placement = super::solids::Placement::read_collider(collider)?;
    for tri in &tris {
        columns.triangle(tri.map(|v| v.as_dvec3()), &placement)?;
    }
    Ok(tris.len())
}

/// The position and index words of the collider nodes' geometry, for
/// `vork sim`, through the one buffer decoder. A file is read once for all
/// of the views the colliders take from it: one recorded host input of those
/// views, or during an identified export one stream of the export's bytes.
/// Admission passes the words installation uploads instead.
pub(crate) struct ColliderWords(BTreeMap<String, std::result::Result<Arc<Vec<u32>>, String>>);

impl ColliderWords {
    #[cfg(test)]
    pub(crate) fn read(scene: &Scene, nodes: &HashSet<&str>) -> Self {
        Self::read_with_geometries(scene, std::path::Path::new("."), nodes, &HashSet::new(), &["POSITION"])
    }

    pub(crate) fn read_with_geometries(
        scene: &Scene,
        base: &std::path::Path,
        nodes: &HashSet<&str>,
        geometries: &HashSet<&str>,
        attributes: &[&str],
    ) -> Self {
        let mut views: BTreeMap<&str, &Buffer> = BTreeMap::new();
        let mut collect_geom = |geometry: &str| {
            let Some(shape) = scene.geometry.get(geometry) else { return };
            for buffer in attributes
                .iter()
                .filter_map(|&attr| shape.attributes.get(attr))
                .chain(&shape.indices)
            {
                views.extend(scene.buffers.get_key_value(buffer).map(|(name, view)| (name.as_str(), view)));
            }
        };
        for name in nodes {
            let mut path = Vec::new();
            if !find(&scene.nodes, name, &mut path) { continue }
            let Some(NodeKind::Mesh { geometry, .. }) = path.last().map(|node| &node.kind) else { continue };
            collect_geom(geometry);
        }
        for &geometry in geometries {
            collect_geom(geometry);
        }
        let mut files: BTreeMap<&str, Vec<(&str, &Buffer)>> = BTreeMap::new();
        let mut words = BTreeMap::new();
        for (name, view) in views {
            match &view.file {
                Some(file) if view.data.is_none() && view.grid.is_none() => files.entry(file).or_default().push((name, view)),
                _ => { words.insert(name.to_owned(), view.words(|_| anyhow::bail!("a view without a file")).map(Arc::new)
                    .map_err(|error| format!("{error:#}"))); }
            }
        }
        for (file, views) in files {
            let path = base.join(file);
            let spans = FileSpans::observed(&path, views.iter().map(|(_, view)| *view));
            for (name, view) in views {
                let decoded = spans.as_ref().map_err(|error| format!("{error:#}"))
                    .and_then(|spans| spans.words(view).map(Arc::new).map_err(|error| format!("{error:#}")));
                words.insert(name.to_owned(), decoded.map_err(|error| format!("read buffer file {file}: {error}")));
            }
        }
        Self(words)
    }

    pub(crate) fn get(&self, name: &str) -> Result<Arc<Vec<u32>>> {
        match self.0.get(name).with_context(|| format!("buffer {name} is not a collider position or index view"))? {
            Ok(words) => Ok(words.clone()),
            Err(error) => anyhow::bail!("{error}"),
        }
    }
}

#[cfg(test)]
mod collider_tests {
    use serde_json::json;
    use std::sync::Arc;
    fn parse(scene: &serde_json::Value) -> vork_scene::v2::Scene {
        let bytes = serde_json::to_vec(scene).unwrap();
        vork_scene::v2::Scene::parse_json_with_source(&bytes, &bytes, None).unwrap()
    }
    fn bake(scene: &vork_scene::v2::Scene, collider: &serde_json::Value, base: usize,
        columns: &mut super::super::solids::Columns) -> anyhow::Result<usize> {
        let nodes = std::collections::HashSet::from([collider["node"].as_str().unwrap()]);
        let words = super::ColliderWords::read(scene, &nodes);
        super::bake(&super::ColliderScene::new(scene)?, &|name| words.get(name), collider, base, columns, true)
    }
    #[test]
    fn fixed_mesh_uses_disjoint_triangle_ids_and_tracks_fixed_ancestors() {
        let mut scene = json!({"version":2,"geometry":{"floor":{"attributes":{"POSITION":{"type":"vec3","data":[[-1,0,-1],[-1,0,1],[1,0,1],[1,0,-1]]}},
                        "indices":{"type":"u32","data":[0,1,2,0,2,3]}}},
                    "nodes":[{"name":"parent","children":[{"type":"mesh","name":"floor","geometry":"floor"}]}]});
        let collider = json!({"node":"floor","shape":{"type":"triangle_mesh"}});
        let mut columns = super::super::solids::Columns::default();
        assert_eq!(bake(&parse(&scene), &collider, 3, &mut columns).unwrap(), 2);
        let mut leaves = columns.wholes(super::column!("mesh_leaf")).to_vec();
        leaves.retain(|v| *v != u32::MAX as u64);
        leaves.sort();
        assert_eq!(leaves, vec![3, 4]);
        assert_eq!(columns.wholes(super::column!("face_count")), [2; 2]);
        scene["animation"] = json!([{"tracks":[{"path":["nodes","parent","rotation"],"keys":[[0,[0,0,0,1]],[1,[0,1,0,0]]]}]}]);
        assert!(bake(&parse(&scene), &collider, 3, &mut columns).is_err());
    }

    /// Every corner's ring visits every triangle at its position, however
    /// many there are and whatever their angles: a closed 600-triangle fan
    /// with a fold, split vertices included. A lone corner names itself.
    #[test]
    fn corner_rings_visit_every_triangle_at_a_position() {
        let sides = 600;
        let rim = |k: usize| {
            let angle = std::f32::consts::TAU * k as f32 / sides as f32;
            glam::Vec3::new(angle.cos(), 0., -angle.sin())
        };
        let mut triangles: Vec<[glam::Vec3; 3]> =
            (0..sides).map(|k| [glam::Vec3::ZERO, rim(k), rim(k + 1)]).collect();
        triangles[sides - 1][2].y = 0.5;
        triangles[0][1].y = 0.5;
        // A detached triangle far away: its corners touch nothing.
        triangles.push([glam::Vec3::splat(5.), glam::Vec3::new(6., 5., 5.), glam::Vec3::new(5., 6., 5.)]);
        let base = 7;
        let rings = super::corner_rings(&triangles, base).unwrap();
        let ring = |triangle: usize, corner: usize| {
            let start = (base + triangle) << 2 | corner;
            let mut members = vec![start];
            let mut link = rings[triangle][corner];
            while link != start {
                assert!(members.len() <= 3 * triangles.len(), "the ring at {triangle}:{corner} never closes");
                members.push(link);
                link = rings[(link >> 2) - base][link & 3];
            }
            members.sort();
            members
        };
        // The centre joins every triangle, the folded ones included.
        let all: Vec<usize> = (0..sides).map(|k| (base + k) << 2).collect();
        for k in [0, 1, 299, sides - 1] {
            assert_eq!(ring(k, 0), all);
        }
        // A rim vertex joins the two triangles beside it, across the fold too.
        assert_eq!(ring(5, 2), [(base + 5) << 2 | 2, (base + 6) << 2 | 1]);
        assert_eq!(ring(0, 2), [base << 2 | 2, (base + 1) << 2 | 1]);
        assert_eq!(ring(sides, 1), [(base + sides) << 2 | 1]);
    }

    /// A file-backed collider bakes the words the caller supplies (at
    /// admission, the words installation uploads), the same rows as inline.
    #[test]
    fn file_backed_collider_bakes_the_supplied_words() {
        let positions: [[f32; 3]; 4] = [[-1., 0., -1.], [-1., 0., 1.], [1., 0., 1.], [1., 0., -1.]];
        let collider = json!({"node":"floor","shape":{"type":"triangle_mesh"}});
        let node = json!([{"type":"mesh","name":"floor","geometry":"floor"}]);
        let mut inline = super::super::solids::Columns::default();
        bake(&parse(&json!({"version":2,"geometry":{"floor":{"attributes":{"POSITION":{"type":"vec3","data":positions}},
            "indices":{"type":"u32","data":[0,1,2,0,2,3]}}},"nodes":node})), &collider, 0, &mut inline).unwrap();
        let filed = parse(&json!({"version":2,"buffers":{
                "position":{"type":"vec3","file":"absent.glb","offset":8,"count":4},
                "index":{"type":"u32","file":"absent.glb","offset":56,"count":6}},
            "geometry":{"floor":{"attributes":{"POSITION":"position"},"indices":"index"}},"nodes":node}));
        let words = |name: &str| -> anyhow::Result<Arc<Vec<u32>>> {
            Ok(Arc::new(match name {
                "position" => positions.iter().flatten().map(|v| v.to_bits()).collect(),
                "index" => vec![0, 1, 2, 0, 2, 3],
                _ => anyhow::bail!("unexpected buffer {name}"),
            }))
        };
        let mut captured = super::super::solids::Columns::default();
        super::bake(&super::ColliderScene::new(&filed).unwrap(), &words, &collider, 0, &mut captured, true).unwrap();
        assert!(inline.rows == captured.rows);
    }
}
