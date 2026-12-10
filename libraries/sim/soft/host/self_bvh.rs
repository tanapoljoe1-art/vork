//! Host-side immutable self-collision BVH preparation for surface cloth.
//!
//! Precomputes read-only rest bounds, vertex/edge feature ownership masks,
//! per-vertex lowest common ancestors, and proven rest geodesic-to-Euclidean
//! detour bounds so `self_refit` only updates dynamic bounds and rotation cones
//! and `cloth_self_generate` prunes flat/low-curvature patches in O(1).
use glam::{DVec2, DVec3};
use std::collections::{BTreeMap, VecDeque};

pub(super) struct PreparedSelfBvh {
    pub leaves: usize,
    pub order: Vec<usize>,
    pub rest_lo: Vec<[f32; 3]>,
    pub rest_hi: Vec<[f32; 3]>,
    pub feature_mask: Vec<u32>,
    pub rest_detour: Vec<f32>,
    pub vertex_lca: Vec<u32>,
}

pub(super) fn prepare(
    rest: &[DVec3],
    faces: &[[usize; 3]],
    detection_margin: f64,
) -> PreparedSelfBvh {
    let face_count = faces.len();
    let leaves = (face_count.next_power_of_two() / 4).max(1);
    let node_count = 2 * leaves;

    let centres: Vec<_> = faces
        .iter()
        .map(|ids| (rest[ids[0]] + rest[ids[1]] + rest[ids[2]]) / 3.0)
        .collect();
    let mut order: Vec<usize> = (0..face_count).collect();
    crate::sim::bvh::order_power_of_two(&mut order, |&i| centres[i], |&i| i);

    let rest_f32: Vec<[f32; 3]> = rest.iter().map(|p| p.as_vec3().to_array()).collect();

    // Immutable rest AABBs for the complete binary tree (nodes 1..2*leaves).
    let mut rest_lo = vec![[0.0_f32; 3]; node_count];
    let mut rest_hi = vec![[0.0_f32; 3]; node_count];
    for leaf in 0..leaves {
        let mut lo = [1e30_f32; 3];
        let mut hi = [-1e30_f32; 3];
        let start = (4 * leaf).min(face_count);
        let end = (start + 4).min(face_count);
        for &face in &order[start..end] {
            for &v in &faces[face] {
                let p = rest_f32[v];
                for axis in 0..3 {
                    lo[axis] = lo[axis].min(p[axis]);
                    hi[axis] = hi[axis].max(p[axis]);
                }
            }
        }
        rest_lo[leaves + leaf] = lo;
        rest_hi[leaves + leaf] = hi;
    }
    for node in (1..leaves).rev() {
        let l = 2 * node;
        let r = l + 1;
        for axis in 0..3 {
            rest_lo[node][axis] = rest_lo[l][axis].min(rest_lo[r][axis]);
            rest_hi[node][axis] = rest_hi[l][axis].max(rest_hi[r][axis]);
        }
    }

    // Immutable feature-ownership mask per ordered face position (matches original
    // cloth_face_features: bit k owns vertex k iff face is its minimum incident face;
    // bit 3+k owns undirected edge k iff face is the minimum face sharing that edge).
    let mut min_vertex_face = vec![usize::MAX; rest.len()];
    let mut min_edge_face = BTreeMap::<(usize, usize), usize>::new();
    for (face, &ids) in faces.iter().enumerate() {
        for k in 0..3 {
            let a = ids[k];
            let b = ids[(k + 1) % 3];
            min_vertex_face[a] = min_vertex_face[a].min(face);
            min_edge_face.entry((a.min(b), a.max(b))).or_insert(face);
        }
    }
    let mut feature_mask = Vec::with_capacity(face_count);
    for &face in &order {
        let ids = faces[face];
        let mut mask = 0_u32;
        for k in 0..3 {
            let a = ids[k];
            let b = ids[(k + 1) % 3];
            if min_vertex_face[a] == face {
                mask |= 1_u32 << k;
            }
            if min_edge_face[&(a.min(b), a.max(b))] == face {
                mask |= 8_u32 << k;
            }
        }
        feature_mask.push(mask);
    }

    // Per-vertex LCA of all incident face leaves in the complete binary tree.
    let mut min_leaf = vec![u32::MAX; rest.len()];
    let mut max_leaf = vec![0_u32; rest.len()];
    let mut pos_in_order = vec![0usize; face_count];
    for (pos, &face) in order.iter().enumerate() {
        pos_in_order[face] = pos;
        let leaf_node = (leaves + pos / 4) as u32;
        for &v in &faces[face] {
            min_leaf[v] = min_leaf[v].min(leaf_node);
            max_leaf[v] = max_leaf[v].max(leaf_node);
        }
    }
    let mut vertex_lca = vec![0_u32; rest.len()];
    for v in 0..rest.len() {
        if min_leaf[v] <= max_leaf[v] {
            let diff = min_leaf[v] ^ max_leaf[v];
            let shift = 32 - diff.leading_zeros();
            vertex_lca[v] = min_leaf[v] >> shift;
        }
    }

    let rest_detour = compute_rest_detours(
        rest,
        faces,
        &order,
        &pos_in_order,
        leaves,
        detection_margin,
    );

    PreparedSelfBvh {
        leaves,
        order,
        rest_lo,
        rest_hi,
        feature_mask,
        rest_detour,
        vertex_lca,
    }
}

/// Compute a sound upper bound on the rest geodesic-to-Euclidean stretch factor
/// `L_rest(gamma) / ||y - x||` (for `||y - x|| >= detection_margin`) for each BVH node.
/// Returns `0.0` for any node that cannot be certified (disconnected, nonmanifold,
/// closed or with holes, wide rest normal cone, or deeply non-convex contour).
fn compute_rest_detours(
    rest: &[DVec3],
    faces: &[[usize; 3]],
    order: &[usize],
    pos_in_order: &[usize],
    leaves: usize,
    detection_margin: f64,
) -> Vec<f32> {
    let face_count = faces.len();
    let node_count = 2 * leaves;
    let mut detours = vec![0.0_f32; node_count];
    if face_count == 0 {
        return detours;
    }

    // Build oriented half-edge adjacency once in O(F log F).
    // If a directed edge appears twice (nonmanifold), mark it invalid so nodes
    // containing it fail connectedness/contour certification.
    let mut directed = BTreeMap::<(usize, usize), Option<usize>>::new();
    for (f, &ids) in faces.iter().enumerate() {
        for k in 0..3 {
            let edge = (ids[k], ids[(k + 1) % 3]);
            directed
                .entry(edge)
                .and_modify(|slot| *slot = None)
                .or_insert(Some(f));
        }
    }
    let mut face_adj = vec![[None; 3]; face_count];
    let mut face_manifold = vec![true; face_count];
    let mut face_normals = vec![DVec3::ZERO; face_count];
    for (f, &ids) in faces.iter().enumerate() {
        let u = rest[ids[1]] - rest[ids[0]];
        let v = rest[ids[2]] - rest[ids[0]];
        let n = u.cross(v);
        let len = n.length();
        if len > 1e-18 {
            face_normals[f] = n / len;
        }
        for k in 0..3 {
            let a = ids[k];
            let b = ids[(k + 1) % 3];
            if directed.get(&(a, b)).copied().flatten() != Some(f) {
                face_manifold[f] = false;
            }
            if let Some(twin) = directed.get(&(b, a)) {
                match *twin {
                    Some(nb) => face_adj[f][k] = Some(nb),
                    None => face_manifold[f] = false,
                }
            }
        }
    }

    let mut visited = vec![0_u32; face_count];
    let mut next_vert = vec![0usize; rest.len()];
    let mut vert_stamp = vec![0_u32; rest.len()];
    let mut stamp = 0_u32;
    let mut queue = VecDeque::new();
    let mut boundary_edges = Vec::new();
    let mut loop_verts = Vec::new();
    let mut poly = Vec::new();

    let leaf_depth = leaves.ilog2();
    for node in 1..node_count {
        let depth = node.ilog2();
        let span_leaves = 1usize << (leaf_depth - depth);
        let first_leaf = (node - (1usize << depth)) * span_leaves;
        let start = (4 * first_leaf).min(face_count);
        let end = (4 * (first_leaf + span_leaves)).min(face_count);
        let count = end - start;
        if count == 0 {
            continue;
        }

        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            visited.fill(0);
            vert_stamp.fill(0);
            stamp = 1;
        }

        queue.clear();
        boundary_edges.clear();
        let seed = order[start];
        visited[seed] = stamp;
        queue.push_back(seed);
        let mut visited_count = 0usize;
        let mut normal_sum = DVec3::ZERO;
        let mut all_valid = true;

        while let Some(f) = queue.pop_front() {
            visited_count += 1;
            let n = face_normals[f];
            if !face_manifold[f] || n == DVec3::ZERO {
                all_valid = false;
                break;
            }
            normal_sum += n;
            let ids = faces[f];
            for k in 0..3 {
                if let Some(nb) = face_adj[f][k] {
                    let nb_pos = pos_in_order[nb];
                    if nb_pos >= start && nb_pos < end {
                        if visited[nb] != stamp {
                            visited[nb] = stamp;
                            queue.push_back(nb);
                        }
                        continue;
                    }
                }
                boundary_edges.push((ids[k], ids[(k + 1) % 3]));
            }
        }
        if !all_valid || visited_count != count || boundary_edges.len() < 3 {
            continue;
        }

        let axis_len = normal_sum.length();
        if axis_len <= 1e-12 {
            continue;
        }
        let axis = normal_sum / axis_len;
        let mut c0 = 1.0_f64;
        for &f in &order[start..end] {
            c0 = c0.min(face_normals[f].dot(axis));
        }
        if c0 <= 0.5 {
            continue;
        }

        // Verify a single simple boundary cycle (no pinch vertices, no holes).
        let mut pinch = false;
        for &(u, v) in &boundary_edges {
            if vert_stamp[u] == stamp {
                pinch = true;
                break;
            }
            vert_stamp[u] = stamp;
            next_vert[u] = v;
        }
        if pinch {
            continue;
        }
        loop_verts.clear();
        let start_v = boundary_edges[0].0;
        let mut cur = start_v;
        let mut closed = false;
        for _ in 0..boundary_edges.len() {
            loop_verts.push(cur);
            if vert_stamp[cur] != stamp {
                break;
            }
            cur = next_vert[cur];
            if cur == start_v {
                closed = true;
                break;
            }
        }
        if !closed || loop_verts.len() != boundary_edges.len() {
            continue;
        }

        // Orthonormal basis (u_axis, v_axis) in the plane perpendicular to axis,
        // oriented so u_axis x v_axis == axis (positive 2D area matches outward normal).
        let helper = if axis.x.abs() < 0.9 {
            DVec3::X
        } else {
            DVec3::Y
        };
        let u_axis = helper.cross(axis).normalize();
        let v_axis = axis.cross(u_axis);

        poly.clear();
        for &v in &loop_verts {
            let p = rest[v];
            let q = DVec2::new(p.dot(u_axis), p.dot(v_axis));
            if poly.last().is_none_or(|&prev: &DVec2| prev.distance_squared(q) > 1e-24) {
                poly.push(q);
            }
        }
        while poly.len() > 1 && poly.first().unwrap().distance_squared(*poly.last().unwrap()) <= 1e-24 {
            poly.pop();
        }
        if poly.len() < 3 {
            continue;
        }

        if let Some(detour_2d) = boundary_2d_detour(&poly, detection_margin) {
            let total = detour_2d / c0;
            if total.is_finite() && total >= 1.0 {
                detours[node] = total as f32;
            }
        }
    }
    detours
}

fn cross2(a: DVec2, b: DVec2) -> f64 {
    a.x * b.y - a.y * b.x
}

/// Certify a projected 2D boundary loop and return a sound upper bound on its
/// 2D geodesic-to-Euclidean detour ratio for pairs separated by at least `margin`.
fn boundary_2d_detour(poly: &[DVec2], margin: f64) -> Option<f64> {
    let n = poly.len();
    if n < 3 {
        return None;
    }
    let mut area2 = 0.0_f64;
    let mut turn_sum = 0.0_f64;
    let mut strictly_convex = true;
    for i in 0..n {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % n];
        let p2 = poly[(i + 2) % n];
        area2 += cross2(p0, p1);
        let e0 = p1 - p0;
        let e1 = p2 - p1;
        let l0 = e0.length();
        let l1 = e1.length();
        if l0 <= 1e-12 || l1 <= 1e-12 {
            return None;
        }
        let c = cross2(e0, e1);
        let d = e0.dot(e1);
        if c < -1e-9 * l0 * l1 {
            strictly_convex = false;
        }
        turn_sum += c.atan2(d);
    }
    if area2 <= 1e-18 || (turn_sum - std::f64::consts::TAU).abs() > 1e-3 {
        return None;
    }
    if strictly_convex {
        return Some(1.0);
    }
    if !(margin.is_finite() && margin > 0.0) {
        return None;
    }

    // Small monotone sawtooth check (handles interior BVH splits of triangulated sheets).
    let hull = convex_hull_indices(poly);
    let h_len = hull.len();
    if h_len < 3 {
        return None;
    }

    // Hull vertices must appear in strictly cyclic order along the boundary loop.
    let mut first_idx = 0usize;
    for j in 1..h_len {
        if hull[j] < hull[first_idx] {
            first_idx = j;
        }
    }
    let mut ordered_hull = Vec::with_capacity(h_len);
    for step in 0..h_len {
        ordered_hull.push(hull[(first_idx + step) % h_len]);
    }
    for j in 0..h_len - 1 {
        if ordered_hull[j] >= ordered_hull[j + 1] {
            return None;
        }
    }

    // Verify each pocket between consecutive hull vertices is monotone along the
    // hull chord and record its inward depth.
    let mut pocket_depths = vec![0.0_f64; h_len];
    let mut hull_normals = Vec::with_capacity(h_len);
    let mut nonzero_pockets = 0usize;
    let mut max_depth = 0.0_f64;
    for j in 0..h_len {
        let a_idx = ordered_hull[j];
        let b_idx = ordered_hull[(j + 1) % h_len];
        let pa = poly[a_idx];
        let pb = poly[b_idx];
        let chord = pb - pa;
        let chord_len = chord.length();
        if chord_len <= 1e-12 {
            return None;
        }
        let t_hat = chord / chord_len;
        let n_in = DVec2::new(-t_hat.y, t_hat.x);
        hull_normals.push(n_in);

        let mut prev_s = 0.0_f64;
        let mut depth = 0.0_f64;
        let mut cur = (a_idx + 1) % n;
        while cur != b_idx {
            let rel = poly[cur] - pa;
            let s = rel.dot(t_hat);
            let d = rel.dot(n_in);
            if s < prev_s - 1e-9 * chord_len || s > chord_len + 1e-9 * chord_len {
                return None;
            }
            if d < -1e-9 * chord_len {
                return None;
            }
            prev_s = prev_s.max(s);
            depth = depth.max(d);
            cur = (cur + 1) % n;
        }
        pocket_depths[j] = depth;
        if depth > 1e-9 * chord_len {
            nonzero_pockets += 1;
            max_depth = max_depth.max(depth);
        }
    }
    if nonzero_pockets == 0 {
        return Some(1.0);
    }
    let scale = if nonzero_pockets == 1 { 2.0 } else { 4.0 };
    if scale * max_depth > 0.4 * margin {
        return None;
    }

    // Clip the convex hull inward by each edge's own pocket depth to obtain an
    // inner convex polygon H_in contained inside poly.
    let mut inner: Vec<DVec2> = ordered_hull.iter().map(|&idx| poly[idx]).collect();
    for j in 0..h_len {
        let origin = poly[ordered_hull[j]] + hull_normals[j] * pocket_depths[j];
        inner = clip_halfplane(&inner, origin, hull_normals[j]);
        if inner.len() < 3 {
            return None;
        }
    }
    let mut inner_area2 = 0.0_f64;
    for i in 0..inner.len() {
        inner_area2 += cross2(inner[i], inner[(i + 1) % inner.len()]);
    }
    if inner_area2 <= 1e-18 {
        return None;
    }

    // Certify every pocket vertex projects straight along its hull edge's inward
    // normal into H_in (staying strictly on the interior side of every pocket).
    for j in 0..h_len {
        let depth = pocket_depths[j];
        if depth <= 0.0 {
            continue;
        }
        let a_idx = ordered_hull[j];
        let b_idx = ordered_hull[(j + 1) % h_len];
        let pa = poly[a_idx];
        let n_in = hull_normals[j];
        let mut cur = a_idx;
        loop {
            let q = poly[cur];
            let d = (q - pa).dot(n_in);
            let foot = q + n_in * (depth - d).max(0.0);
            for k in 0..h_len {
                let signed = (foot - poly[ordered_hull[k]]).dot(hull_normals[k]);
                if signed < pocket_depths[k] - 1e-7 {
                    return None;
                }
            }
            if cur == b_idx {
                break;
            }
            cur = (cur + 1) % n;
        }
    }

    Some(1.0 + scale * max_depth / margin)
}

fn convex_hull_indices(pts: &[DVec2]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..pts.len()).collect();
    idx.sort_by(|&a, &b| {
        pts[a]
            .x
            .total_cmp(&pts[b].x)
            .then_with(|| pts[a].y.total_cmp(&pts[b].y))
            .then_with(|| a.cmp(&b))
    });
    let mut lower: Vec<usize> = Vec::new();
    for &i in &idx {
        while lower.len() >= 2 {
            let a = pts[lower[lower.len() - 2]];
            let b = pts[lower[lower.len() - 1]];
            let c = pts[i];
            if cross2(b - a, c - b) <= 1e-12 * (b - a).length() * (c - b).length() {
                lower.pop();
            } else {
                break;
            }
        }
        lower.push(i);
    }
    let mut upper: Vec<usize> = Vec::new();
    for &i in idx.iter().rev() {
        while upper.len() >= 2 {
            let a = pts[upper[upper.len() - 2]];
            let b = pts[upper[upper.len() - 1]];
            let c = pts[i];
            if cross2(b - a, c - b) <= 1e-12 * (b - a).length() * (c - b).length() {
                upper.pop();
            } else {
                break;
            }
        }
        upper.push(i);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn clip_halfplane(poly: &[DVec2], origin: DVec2, normal: DVec2) -> Vec<DVec2> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 1);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let da = (a - origin).dot(normal);
        let db = (b - origin).dot(normal);
        let in_a = da >= -1e-12;
        let in_b = db >= -1e-12;
        if in_a {
            out.push(a);
        }
        if in_a != in_b {
            let denom = da - db;
            if denom.abs() > 1e-18 {
                let t = (da / denom).clamp(0.0, 1.0);
                out.push(a + (b - a) * t);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_mesh(nx: usize, ny: usize, width: f64, height: f64) -> (Vec<DVec3>, Vec<[usize; 3]>) {
        let mut rest = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                rest.push(DVec3::new(
                    width * i as f64 / (nx - 1) as f64,
                    0.0,
                    height * j as f64 / (ny - 1) as f64,
                ));
            }
        }
        let mut faces = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let a = j * nx + i;
                let b = a + 1;
                let c = a + nx;
                let d = c + 1;
                faces.push([a, c, b]);
                faces.push([b, c, d]);
            }
        }
        (rest, faces)
    }

    #[test]
    fn flat_grid_root_is_certified_unit_detour_and_lca_covers_incidents() {
        let (rest, faces) = grid_mesh(16, 16, 1.0, 1.0);
        let bvh = prepare(&rest, &faces, 0.018);
        assert_eq!(bvh.rest_lo.len(), 2 * bvh.leaves);
        assert_eq!(bvh.feature_mask.len(), faces.len());
        assert!((bvh.rest_detour[1] - 1.0).abs() < 1e-5, "root detour={}", bvh.rest_detour[1]);

        // Every vertex's incident face leaves must descend from its vertex_lca.
        for (pos, &face) in bvh.order.iter().enumerate() {
            let leaf_node = (bvh.leaves + pos / 4) as u32;
            for &v in &faces[face] {
                let lca = bvh.vertex_lca[v];
                assert!(lca >= 1 && lca <= leaf_node);
                let mut u = leaf_node;
                while u > lca {
                    u >>= 1;
                }
                assert_eq!(u, lca, "leaf {leaf_node} is not under lca {lca} for vertex {v}");
            }
        }
    }

    #[test]
    fn disconnected_sheets_refuse_root_certification() {
        let (mut rest, mut faces) = grid_mesh(4, 4, 0.5, 0.5);
        let offset = rest.len();
        let (rest2, faces2) = grid_mesh(4, 4, 0.5, 0.5);
        rest.extend(rest2.into_iter().map(|p| p + DVec3::new(0.0, 0.1, 0.0)));
        faces.extend(faces2.into_iter().map(|f| [f[0] + offset, f[1] + offset, f[2] + offset]));
        let bvh = prepare(&rest, &faces, 0.018);
        assert_eq!(bvh.rest_detour[1], 0.0, "disconnected root must be ineligible");
    }

    #[test]
    fn c_shaped_nonconvex_ribbon_refuses_root_certification() {
        // Build a 3x3 quad grid and remove the middle-right quad to make a deep C-shape.
        let (rest, all_faces) = grid_mesh(5, 5, 0.2, 0.2);
        let faces: Vec<[usize; 3]> = all_faces
            .into_iter()
            .filter(|&[a, b, c]| {
                let cx = (rest[a].x + rest[b].x + rest[c].x) / 3.0;
                let cz = (rest[a].z + rest[b].z + rest[c].z) / 3.0;
                !(cx > 0.05 && cz > 0.05 && cz < 0.15)
            })
            .collect();
        // Compact vertices used by kept faces
        let mut used = vec![None; rest.len()];
        let mut compact_rest = Vec::new();
        let mut compact_faces = Vec::new();
        for f in faces {
            let mut nf = [0; 3];
            for k in 0..3 {
                nf[k] = *used[f[k]].get_or_insert_with(|| {
                    let id = compact_rest.len();
                    compact_rest.push(rest[f[k]]);
                    id
                });
            }
            compact_faces.push(nf);
        }
        let bvh = prepare(&compact_rest, &compact_faces, 0.018);
        assert_eq!(bvh.rest_detour[1], 0.0, "deep C-shape root must be ineligible");
    }

    #[test]
    fn mesh_with_hole_refuses_root_certification() {
        let (rest, all_faces) = grid_mesh(5, 5, 0.2, 0.2);
        let faces: Vec<[usize; 3]> = all_faces
            .into_iter()
            .filter(|&[a, b, c]| {
                let cx = (rest[a].x + rest[b].x + rest[c].x) / 3.0;
                let cz = (rest[a].z + rest[b].z + rest[c].z) / 3.0;
                !(cx > 0.05 && cx < 0.15 && cz > 0.05 && cz < 0.15)
            })
            .collect();
        let bvh = prepare(&rest, &faces, 0.018);
        assert_eq!(bvh.rest_detour[1], 0.0, "mesh with hole must be ineligible");
    }
}
