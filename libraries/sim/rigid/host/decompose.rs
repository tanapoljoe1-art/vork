//! Deterministic volumetric convex decomposition for dynamic concave meshes
//! (V-HACD-style voxelization + hierarchical best-plane splitting + exact mesh clipping).
use super::hull;
use anyhow::{Context, Result, ensure};
use glam::DVec3;
use std::collections::VecDeque;

pub(super) struct DecomposeOptions {
    pub max_hulls: usize,
    pub concavity: f64,
    pub resolution: usize,
}

impl Default for DecomposeOptions {
    fn default() -> Self {
        Self {
            max_hulls: 16,
            concavity: 0.0025,
            resolution: 32,
        }
    }
}

/// Decompose a triangle mesh into at most `options.max_hulls` convex hulls.
/// Each returned `Vec<DVec3>` is a valid 3D convex hull point set ready for `hull::cook`.
pub(super) fn decompose(
    positions: &[DVec3],
    triangles: &[[usize; 3]],
    options: DecomposeOptions,
) -> Result<Vec<Vec<DVec3>>> {
    ensure!(
        !positions.is_empty() && !triangles.is_empty(),
        "convex_decomposition needs a nonempty triangle mesh"
    );
    ensure!(
        options.max_hulls >= 1 && options.max_hulls <= 64,
        "convex_decomposition max_hulls must be between 1 and 64"
    );
    ensure!(
        options.resolution >= 8 && options.resolution <= 64,
        "convex_decomposition resolution must be between 8 and 64"
    );
    ensure!(
        options.concavity.is_finite() && options.concavity >= 0.0,
        "convex_decomposition concavity must be finite and nonnegative"
    );

    let mut valid_tris = Vec::with_capacity(triangles.len());
    let mut mesh_min = DVec3::splat(f64::INFINITY);
    let mut mesh_max = DVec3::splat(f64::NEG_INFINITY);
    for &[ia, ib, ic] in triangles {
        ensure!(
            ia < positions.len() && ib < positions.len() && ic < positions.len(),
            "convex_decomposition triangle index out of range"
        );
        let a = positions[ia];
        let b = positions[ib];
        let c = positions[ic];
        ensure!(
            a.is_finite() && b.is_finite() && c.is_finite(),
            "convex_decomposition mesh contains non-finite vertex"
        );
        if (b - a).cross(c - a).length_squared() <= 1e-24 {
            continue;
        }
        mesh_min = mesh_min.min(a).min(b).min(c);
        mesh_max = mesh_max.max(a).max(b).max(c);
        valid_tris.push([a, b, c]);
    }
    ensure!(
        !valid_tris.is_empty(),
        "convex_decomposition mesh has no non-degenerate triangles"
    );

    if options.max_hulls == 1 {
        let pts: Vec<DVec3> = valid_tris.iter().flat_map(|t| *t).collect();
        let (verts, _, _) = hull::cook(pts)?;
        return Ok(vec![verts]);
    }

    let grid = VoxelGrid::build(&valid_tris, mesh_min, mesh_max, options.resolution);
    if grid.solid.is_empty() {
        let pts: Vec<DVec3> = valid_tris.iter().flat_map(|t| *t).collect();
        let (verts, _, _) = hull::cook(pts)?;
        return Ok(vec![verts]);
    }

    let voxel_vol = grid.pitch * grid.pitch * grid.pitch;
    let root_voxels: Vec<u32> = (0..grid.solid.len() as u32).collect();
    let root_hull_vol = grid.estimate_hull_volume(&root_voxels);
    let root_voxel_vol = root_voxels.len() as f64 * voxel_vol;
    let root_concavity = (root_hull_vol - root_voxel_vol).max(0.0);

    // Already convex within tolerance (e.g. a box or convex rock).
    if root_hull_vol <= 0.0 || root_concavity / root_hull_vol <= options.concavity {
        let pts: Vec<DVec3> = valid_tris.iter().flat_map(|t| *t).collect();
        let (verts, _, _) = hull::cook(pts)?;
        return Ok(vec![verts]);
    }

    struct Cluster {
        voxels: Vec<u32>,
        planes: Vec<(DVec3, f64)>, // half-spaces: dot(n, p) <= d
        hull_vol: f64,
        concavity: f64,
        splittable: bool,
    }

    let mut clusters = vec![Cluster {
        voxels: root_voxels,
        planes: Vec::new(),
        hull_vol: root_hull_vol,
        concavity: root_concavity,
        splittable: true,
    }];

    let split_dirs = candidate_split_directions();

    while clusters.len() < options.max_hulls {
        // Pick the splittable cluster with the largest absolute concavity.
        let Some((best_idx, _)) = clusters
            .iter()
            .enumerate()
            .filter(|(_, c)| c.splittable && c.concavity / root_hull_vol > options.concavity)
            .max_by(|(i, a), (j, b)| a.concavity.total_cmp(&b.concavity).then_with(|| j.cmp(i)))
        else {
            break;
        };

        let parent = &clusters[best_idx];
        let mut best_split: Option<(DVec3, f64, f64, f64, f64)> = None; // (n, d, score, vl, vr)
        let n_total = parent.voxels.len() as f64;
        let min_side = (parent.voxels.len() / 20).max(2);
        let mut proj = Vec::with_capacity(parent.voxels.len());
        let mut left_voxels = Vec::with_capacity(parent.voxels.len());
        let mut right_voxels = Vec::with_capacity(parent.voxels.len());

        for &dir in &split_dirs {
            proj.clear();
            let mut p_min = f64::INFINITY;
            let mut p_max = f64::NEG_INFINITY;
            for &vi in &parent.voxels {
                let c = grid.center(grid.solid[vi as usize]);
                let p = dir.dot(c);
                p_min = p_min.min(p);
                p_max = p_max.max(p);
                proj.push(p);
            }
            if p_max - p_min < 1.5 * grid.pitch {
                continue;
            }
            const STEPS: usize = 8;
            for step in 1..STEPS {
                let d = p_min + (p_max - p_min) * (step as f64 / STEPS as f64);
                left_voxels.clear();
                right_voxels.clear();
                for (&vi, &p) in parent.voxels.iter().zip(&proj) {
                    if p <= d {
                        left_voxels.push(vi);
                    } else {
                        right_voxels.push(vi);
                    }
                }
                if left_voxels.len() < min_side || right_voxels.len() < min_side {
                    continue;
                }
                let vl = grid.estimate_hull_volume(&left_voxels);
                let vr = grid.estimate_hull_volume(&right_voxels);
                let combined = vl + vr;
                // Score combines child hull volume with a gentle balance term
                // and preference for cutting across the cluster's widest axis.
                // Note: for symmetric cavities like a hemisphere/bowl, the very
                // first halving cut has vl + vr == parent.hull_vol before
                // subsequent cuts open the cavity, so we never reject neutral cuts.
                let balance = (left_voxels.len() as f64 - right_voxels.len() as f64).abs() / n_total;
                let span_bonus = (p_max - p_min) / (grid.max_extent.max(1e-9));
                let score = combined + 0.02 * parent.hull_vol * balance - 0.002 * parent.hull_vol * span_bonus;
                if best_split.is_none_or(|(_, _, best_score, _, _)| score < best_score) {
                    best_split = Some((dir, d, score, vl, vr));
                }
            }
        }

        let Some((dir, d, _, vl, vr)) = best_split else {
            clusters[best_idx].splittable = false;
            continue;
        };

        let parent = clusters.swap_remove(best_idx);
        let mut lv = Vec::new();
        let mut rv = Vec::new();
        for vi in parent.voxels {
            let p = dir.dot(grid.center(grid.solid[vi as usize]));
            if p <= d {
                lv.push(vi);
            } else {
                rv.push(vi);
            }
        }
        let mut l_planes = parent.planes.clone();
        l_planes.push((dir, d));
        let mut r_planes = parent.planes;
        r_planes.push((-dir, -d));

        let l_conc = (vl - lv.len() as f64 * voxel_vol).max(0.0);
        let r_conc = (vr - rv.len() as f64 * voxel_vol).max(0.0);
        clusters.push(Cluster {
            voxels: lv,
            planes: l_planes,
            hull_vol: vl,
            concavity: l_conc,
            splittable: true,
        });
        clusters.push(Cluster {
            voxels: rv,
            planes: r_planes,
            hull_vol: vr,
            concavity: r_conc,
            splittable: true,
        });
    }

    // Build exact clipped convex hulls for each cluster.
    let cluster_count = clusters.len();
    let mut hulls = Vec::with_capacity(cluster_count);
    for (cluster_idx, cluster) in clusters.iter().enumerate() {
        let mut clipped_pts = Vec::new();
        for &tri in &valid_tris {
            clip_triangle_to_planes(tri, &cluster.planes, &mut clipped_pts);
        }
        let min_vol = 0.01 * cluster.voxels.len() as f64 * voxel_vol;
        let cooked = if clipped_pts.len() >= 4 {
            cook_with_min_volume(clipped_pts, min_vol)
        } else {
            None
        };
        if let Some(verts) = cooked {
            hulls.push(verts);
        } else {
            // Open thin-shell fallback: use voxel corners when clipped geometry cannot cook.
            let vpts = grid.cluster_corner_points(&cluster.voxels);
            let (verts, _, _) = hull::cook(vpts).with_context(|| {
                format!(
                    "convex_decomposition cluster {cluster_idx} of {cluster_count}: fallback hull construction failed"
                )
            })?;
            hulls.push(verts);
        }
    }

    ensure!(
        !hulls.is_empty(),
        "convex_decomposition produced no valid convex hulls"
    );
    Ok(hulls)
}

fn cook_with_min_volume(points: Vec<DVec3>, min_vol: f64) -> Option<Vec<DVec3>> {
    let (verts, tris, _) = hull::cook(points).ok()?;
    let vol = hull_volume(&verts, &tris);
    if vol.is_finite() && vol >= min_vol && hull::features(&verts, &tris).is_ok() {
        Some(verts)
    } else {
        None
    }
}

fn hull_volume(verts: &[DVec3], tris: &[[usize; 3]]) -> f64 {
    if verts.is_empty() {
        return 0.0;
    }
    let origin = verts[0];
    let mut vol6 = 0.0;
    for &[a, b, c] in tris {
        vol6 += (verts[a] - origin).dot((verts[b] - origin).cross(verts[c] - origin)).abs();
    }
    vol6 / 6.0
}

fn clip_triangle_to_planes(tri: [DVec3; 3], planes: &[(DVec3, f64)], out: &mut Vec<DVec3>) {
    let mut poly = Vec::with_capacity(8);
    poly.extend_from_slice(&tri);
    let mut next = Vec::with_capacity(8);
    const EPS: f64 = 1e-9;
    for &(n, d) in planes {
        if poly.is_empty() {
            return;
        }
        next.clear();
        let mut prev = *poly.last().unwrap();
        let mut prev_dist = n.dot(prev) - d;
        for &curr in &poly {
            let curr_dist = n.dot(curr) - d;
            let prev_in = prev_dist <= EPS;
            let curr_in = curr_dist <= EPS;
            if prev_in != curr_in {
                let denom = prev_dist - curr_dist;
                if denom.abs() > 1e-18 {
                    let t = (prev_dist / denom).clamp(0.0, 1.0);
                    next.push(prev.lerp(curr, t));
                }
            }
            if curr_in {
                next.push(curr);
            }
            prev = curr;
            prev_dist = curr_dist;
        }
        std::mem::swap(&mut poly, &mut next);
    }
    if poly.len() >= 3 {
        out.extend(poly);
    }
}

fn candidate_split_directions() -> [DVec3; 9] {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    [
        DVec3::X,
        DVec3::Y,
        DVec3::Z,
        DVec3::new(s, s, 0.0),
        DVec3::new(s, -s, 0.0),
        DVec3::new(s, 0.0, s),
        DVec3::new(s, 0.0, -s),
        DVec3::new(0.0, s, s),
        DVec3::new(0.0, s, -s),
    ]
}

fn support_directions() -> Vec<DVec3> {
    let mut dirs = Vec::with_capacity(26);
    for ix in -1..=1 {
        for iy in -1..=1 {
            for iz in -1..=1 {
                if ix == 0 && iy == 0 && iz == 0 {
                    continue;
                }
                dirs.push(DVec3::new(ix as f64, iy as f64, iz as f64).normalize());
            }
        }
    }
    dirs
}

struct VoxelGrid {
    origin: DVec3,
    pitch: f64,
    max_extent: f64,
    solid: Vec<[u16; 3]>,
    boundary: Vec<bool>,
    dirs: Vec<DVec3>,
}

impl VoxelGrid {
    fn build(triangles: &[[DVec3; 3]], mesh_min: DVec3, mesh_max: DVec3, resolution: usize) -> Self {
        let extent = mesh_max - mesh_min;
        let max_axis = extent.max_element().max(1e-9);
        let pitch = max_axis / resolution as f64;
        // 1-voxel exterior padding on all 6 sides so BFS flood-fill reaches all exterior faces.
        let nx = ((extent.x / pitch).ceil() as usize).max(1) + 2;
        let ny = ((extent.y / pitch).ceil() as usize).max(1) + 2;
        let nz = ((extent.z / pitch).ceil() as usize).max(1) + 2;
        let origin = mesh_min - DVec3::splat(pitch);
        let total = nx * ny * nz;
        // 0 = empty, 1 = surface, 2 = exterior
        let mut cells = vec![0u8; total];
        let idx = |x: usize, y: usize, z: usize| (x * ny + y) * nz + z;
        let half = DVec3::splat(0.5 * pitch * (1.0 + 1e-6));

        for &[a, b, c] in triangles {
            let tmin = a.min(b).min(c);
            let tmax = a.max(b).max(c);
            let x0 = (((tmin.x - origin.x) / pitch).floor().max(1.0) as usize).min(nx - 2);
            let y0 = (((tmin.y - origin.y) / pitch).floor().max(1.0) as usize).min(ny - 2);
            let z0 = (((tmin.z - origin.z) / pitch).floor().max(1.0) as usize).min(nz - 2);
            let x1 = (((tmax.x - origin.x) / pitch).floor().max(1.0) as usize).min(nx - 2);
            let y1 = (((tmax.y - origin.y) / pitch).floor().max(1.0) as usize).min(ny - 2);
            let z1 = (((tmax.z - origin.z) / pitch).floor().max(1.0) as usize).min(nz - 2);
            for x in x0..=x1 {
                for y in y0..=y1 {
                    for z in z0..=z1 {
                        let cell = idx(x, y, z);
                        if cells[cell] == 1 {
                            continue;
                        }
                        let center = origin + DVec3::new(x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5) * pitch;
                        if triangle_intersects_aabb(a, b, c, center, half) {
                            cells[cell] = 1;
                        }
                    }
                }
            }
        }

        // BFS exterior flood fill from (0, 0, 0).
        let mut queue = VecDeque::new();
        cells[0] = 2;
        queue.push_back((0usize, 0usize, 0usize));
        while let Some((x, y, z)) = queue.pop_front() {
            for (dx, dy, dz) in [(-1isize, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                let nx_i = x as isize + dx;
                let ny_i = y as isize + dy;
                let nz_i = z as isize + dz;
                if nx_i < 0 || ny_i < 0 || nz_i < 0 {
                    continue;
                }
                let (ux, uy, uz) = (nx_i as usize, ny_i as usize, nz_i as usize);
                if ux >= nx || uy >= ny || uz >= nz {
                    continue;
                }
                let c = idx(ux, uy, uz);
                if cells[c] == 0 {
                    cells[c] = 2;
                    queue.push_back((ux, uy, uz));
                }
            }
        }

        let mut solid = Vec::new();
        let mut boundary = Vec::new();
        for x in 1..nx - 1 {
            for y in 1..ny - 1 {
                for z in 1..nz - 1 {
                    let c = cells[idx(x, y, z)];
                    if c != 2 {
                        let is_bound = cells[idx(x - 1, y, z)] == 2
                            || cells[idx(x + 1, y, z)] == 2
                            || cells[idx(x, y - 1, z)] == 2
                            || cells[idx(x, y + 1, z)] == 2
                            || cells[idx(x, y, z - 1)] == 2
                            || cells[idx(x, y, z + 1)] == 2;
                        solid.push([x as u16, y as u16, z as u16]);
                        boundary.push(is_bound);
                    }
                }
            }
        }

        Self {
            origin,
            pitch,
            max_extent: max_axis,
            solid,
            boundary,
            dirs: support_directions(),
        }
    }

    fn center(&self, coord: [u16; 3]) -> DVec3 {
        self.origin
            + DVec3::new(
                coord[0] as f64 + 0.5,
                coord[1] as f64 + 0.5,
                coord[2] as f64 + 0.5,
            ) * self.pitch
    }

    fn estimate_hull_volume(&self, voxels: &[u32]) -> f64 {
        let half = 0.5 * self.pitch;
        let voxel_vol = self.pitch * self.pitch * self.pitch;
        if voxels.len() <= 1 {
            return voxels.len() as f64 * voxel_vol;
        }
        // Gather extreme voxel corners along 26 well-spaced directions for fast O(N) convex hull volume.
        let mut best_val = [f64::NEG_INFINITY; 26];
        let mut best_pt = [DVec3::ZERO; 26];
        let mut any_boundary = false;
        for &vi in voxels {
            let idx = vi as usize;
            if !self.boundary[idx] {
                continue;
            }
            any_boundary = true;
            let c = self.center(self.solid[idx]);
            for (k, &dir) in self.dirs.iter().enumerate() {
                let corner = c + DVec3::new(
                    if dir.x >= 0.0 { half } else { -half },
                    if dir.y >= 0.0 { half } else { -half },
                    if dir.z >= 0.0 { half } else { -half },
                );
                let val = dir.dot(corner);
                if val > best_val[k] {
                    best_val[k] = val;
                    best_pt[k] = corner;
                }
            }
        }
        if !any_boundary {
            for &vi in voxels {
                let c = self.center(self.solid[vi as usize]);
                for (k, &dir) in self.dirs.iter().enumerate() {
                    let corner = c + DVec3::new(
                        if dir.x >= 0.0 { half } else { -half },
                        if dir.y >= 0.0 { half } else { -half },
                        if dir.z >= 0.0 { half } else { -half },
                    );
                    let val = dir.dot(corner);
                    if val > best_val[k] {
                        best_val[k] = val;
                        best_pt[k] = corner;
                    }
                }
            }
        }
        let mut pts = Vec::with_capacity(26);
        for p in best_pt {
            if !pts.iter().any(|q: &DVec3| (*q - p).length_squared() < 1e-18) {
                pts.push(p);
            }
        }
        if pts.len() < 4 {
            return voxels.len() as f64 * voxel_vol;
        }
        match hull::triangulate(&pts) {
            Ok(tris) => hull_volume(&pts, &tris).max(voxels.len() as f64 * voxel_vol),
            Err(_) => voxels.len() as f64 * voxel_vol,
        }
    }

    fn cluster_corner_points(&self, voxels: &[u32]) -> Vec<DVec3> {
        let half = 0.5 * self.pitch;
        let mut pts = Vec::new();
        for &vi in voxels {
            let idx = vi as usize;
            if self.boundary[idx] || voxels.len() <= 32 {
                let c = self.center(self.solid[idx]);
                for dx in [-half, half] {
                    for dy in [-half, half] {
                        for dz in [-half, half] {
                            pts.push(c + DVec3::new(dx, dy, dz));
                        }
                    }
                }
            }
        }
        if pts.is_empty() {
            for &vi in voxels {
                let c = self.center(self.solid[vi as usize]);
                for dx in [-half, half] {
                    for dy in [-half, half] {
                        for dz in [-half, half] {
                            pts.push(c + DVec3::new(dx, dy, dz));
                        }
                    }
                }
            }
        }
        pts
    }
}

/// Exact Akenine-Möller SAT triangle vs axis-aligned box intersection test.
fn triangle_intersects_aabb(a: DVec3, b: DVec3, c: DVec3, center: DVec3, half: DVec3) -> bool {
    let v0 = a - center;
    let v1 = b - center;
    let v2 = c - center;
    // 1. Box AABB axes.
    if v0.x.min(v1.x).min(v2.x) > half.x || v0.x.max(v1.x).max(v2.x) < -half.x {
        return false;
    }
    if v0.y.min(v1.y).min(v2.y) > half.y || v0.y.max(v1.y).max(v2.y) < -half.y {
        return false;
    }
    if v0.z.min(v1.z).min(v2.z) > half.z || v0.z.max(v1.z).max(v2.z) < -half.z {
        return false;
    }
    let e0 = v1 - v0;
    let e1 = v2 - v1;
    let e2 = v0 - v2;
    // 2. Triangle plane normal.
    let normal = e0.cross(e1);
    let r = half.x * normal.x.abs() + half.y * normal.y.abs() + half.z * normal.z.abs();
    if normal.dot(v0).abs() > r {
        return false;
    }
    // 3. Nine edge x box-axis cross products.
    let test_axis = |axis: DVec3| -> bool {
        let p0 = axis.dot(v0);
        let p1 = axis.dot(v1);
        let p2 = axis.dot(v2);
        let lo = p0.min(p1).min(p2);
        let hi = p0.max(p1).max(p2);
        let rad = half.x * axis.x.abs() + half.y * axis.y.abs() + half.z * axis.z.abs();
        !(lo > rad || hi < -rad)
    };
    for e in [e0, e1, e2] {
        if !test_axis(DVec3::new(0.0, -e.z, e.y))
            || !test_axis(DVec3::new(e.z, 0.0, -e.x))
            || !test_axis(DVec3::new(-e.y, e.x, 0.0))
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point_inside_hull(point: DVec3, verts: &[DVec3], tris: &[[usize; 3]]) -> bool {
        let feats = hull::features(verts, tris).unwrap();
        for face in &feats.faces {
            let n = hull::face_normal(verts, face).unwrap();
            if n.dot(point - verts[face[0]]) > 1e-6 {
                return false;
            }
        }
        true
    }

    fn make_thick_bowl(r_outer: f64, r_inner: f64, segs: usize, rings: usize) -> (Vec<DVec3>, Vec<[usize; 3]>) {
        // Thick hemispherical bowl centered at origin, bottom at y = -r_outer, open rim at y = 0.
        let mut pts = Vec::new();
        let mut tris = Vec::new();
        // Outer shell: rings 0..=rings (phi from -pi/2 to 0)
        for r_i in 0..=rings {
            let phi = -std::f64::consts::FRAC_PI_2 * (1.0 - r_i as f64 / rings as f64);
            let y = r_outer * phi.sin();
            let rad = r_outer * phi.cos();
            for s in 0..segs {
                let a = std::f64::consts::TAU * s as f64 / segs as f64;
                pts.push(DVec3::new(rad * a.cos(), y, rad * a.sin()));
            }
        }
        let inner_base = pts.len();
        for r_i in 0..=rings {
            let phi = -std::f64::consts::FRAC_PI_2 * (1.0 - r_i as f64 / rings as f64);
            let y = r_inner * phi.sin();
            let rad = r_inner * phi.cos();
            for s in 0..segs {
                let a = std::f64::consts::TAU * s as f64 / segs as f64;
                pts.push(DVec3::new(rad * a.cos(), y, rad * a.sin()));
            }
        }
        for r_i in 0..rings {
            for s in 0..segs {
                let sn = (s + 1) % segs;
                let a = r_i * segs + s;
                let b = r_i * segs + sn;
                let c = (r_i + 1) * segs + sn;
                let d = (r_i + 1) * segs + s;
                tris.push([a, b, c]);
                tris.push([a, c, d]);
                // Inner shell reversed winding
                let ia = inner_base + a;
                let ib = inner_base + b;
                let ic = inner_base + c;
                let id = inner_base + d;
                tris.push([ia, ic, ib]);
                tris.push([ia, id, ic]);
            }
        }
        // Top rim connecting outer ring `rings` to inner ring `rings`
        for s in 0..segs {
            let sn = (s + 1) % segs;
            let oa = rings * segs + s;
            let ob = rings * segs + sn;
            let ia = inner_base + rings * segs + s;
            let ib = inner_base + rings * segs + sn;
            tris.push([oa, ob, ib]);
            tris.push([oa, ib, ia]);
        }
        (pts, tris)
    }

    #[test]
    fn convex_box_stays_single_hull() {
        let pts: Vec<DVec3> = (0..8)
            .map(|i| DVec3::new((i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64))
            .collect();
        let tris = hull::triangulate(&pts).unwrap();
        let hulls = decompose(&pts, &tris, DecomposeOptions::default()).unwrap();
        assert_eq!(hulls.len(), 1);
    }

    #[test]
    fn thick_bowl_decomposes_with_open_cavity_and_is_deterministic() {
        let (pts, tris) = make_thick_bowl(0.12, 0.10, 24, 8);
        let opts = DecomposeOptions { max_hulls: 16, concavity: 0.0025, resolution: 32 };
        let hulls = decompose(&pts, &tris, opts).unwrap();
        assert!(hulls.len() >= 4 && hulls.len() <= 16, "got {} hulls", hulls.len());

        // Determinism check
        let hulls2 = decompose(
            &pts,
            &tris,
            DecomposeOptions { max_hulls: 16, concavity: 0.0025, resolution: 32 },
        ).unwrap();
        assert_eq!(hulls, hulls2);

        // Cavity points well inside the bowl must be OUTSIDE every single hull!
        let cooked: Vec<_> = hulls.iter().map(|h| {
            let (v, t, _) = hull::cook(h.clone()).unwrap();
            (v, t)
        }).collect();
        for p in [
            DVec3::new(0.0, -0.05, 0.0),
            DVec3::new(0.0, -0.02, 0.0),
            DVec3::new(0.04, -0.03, 0.0),
            DVec3::new(-0.04, -0.03, 0.04),
            DVec3::new(0.0, -0.08, 0.0),
        ] {
            for (hi, (v, t)) in cooked.iter().enumerate() {
                assert!(
                    !point_inside_hull(p, v, t),
                    "cavity point {p:?} was blocked by hull {hi}!"
                );
            }
        }
        // Bottom wall point (0, -0.11, 0) must be INSIDE at least one hull!
        let wall_pt = DVec3::new(0.0, -0.11, 0.0);
        assert!(
            cooked.iter().any(|(v, t)| point_inside_hull(wall_pt, v, t)),
            "bowl bottom wall not covered by any hull!"
        );
    }

    #[test]
    fn thin_open_bowl_shell_decomposes_with_open_cavity() {
        // Single-layer open hemisphere (no thickness)
        let mut pts = Vec::new();
        let mut tris = Vec::new();
        let segs = 24usize;
        let rings = 8usize;
        let r = 0.12;
        for r_i in 0..=rings {
            let phi = -std::f64::consts::FRAC_PI_2 * (1.0 - r_i as f64 / rings as f64);
            let y = r * phi.sin();
            let rad = r * phi.cos();
            for s in 0..segs {
                let a = std::f64::consts::TAU * s as f64 / segs as f64;
                pts.push(DVec3::new(rad * a.cos(), y, rad * a.sin()));
            }
        }
        for r_i in 0..rings {
            for s in 0..segs {
                let sn = (s + 1) % segs;
                let a = r_i * segs + s;
                let b = r_i * segs + sn;
                let c = (r_i + 1) * segs + sn;
                let d = (r_i + 1) * segs + s;
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        let hulls = decompose(&pts, &tris, DecomposeOptions::default()).unwrap();
        assert!(hulls.len() >= 4 && hulls.len() <= 16);
        let cooked: Vec<_> = hulls.iter().map(|h| {
            let (v, t, _) = hull::cook(h.clone()).unwrap();
            (v, t)
        }).collect();
        let center = DVec3::new(0.0, -0.04, 0.0);
        assert!(
            cooked.iter().all(|(v, t)| !point_inside_hull(center, v, t)),
            "open bowl shell cavity was blocked!"
        );
    }

    #[test]
    fn partial_fallback_cluster_failure_returns_contextual_error() {
        let make_open_l_bracket = |x0: f64| {
            let pts = vec![
                DVec3::new(x0, 0.0, 0.0),
                DVec3::new(x0, 1.0, 0.0),
                DVec3::new(x0, 1.0, 1.0),
                DVec3::new(x0, 0.0, 1.0),
                DVec3::new(x0 + 1.0, 0.0, 0.0),
                DVec3::new(x0 + 1.0, 1.0, 0.0),
            ];
            let tris = vec![
                [0, 1, 2],
                [0, 2, 3],
                [0, 4, 5],
                [0, 5, 1],
            ];
            (pts, tris)
        };
        let opts = || DecomposeOptions {
            max_hulls: 4,
            concavity: 0.0025,
            resolution: 16,
        };

        // At normal coordinates, the open thin-shell L-bracket succeeds via the voxel-corner
        // fallback and preserves both walls while keeping the concave pocket open.
        let (ok_pts, ok_tris) = make_open_l_bracket(0.0);
        let ok_hulls = decompose(&ok_pts, &ok_tris, opts()).unwrap();
        assert!(ok_hulls.len() >= 2, "expected multiple clusters, got {}", ok_hulls.len());
        let cooked: Vec<_> = ok_hulls
            .iter()
            .map(|h| {
                let (v, t, _) = hull::cook(h.clone()).unwrap();
                (v, t)
            })
            .collect();
        assert!(
            cooked.iter().any(|(v, t)| point_inside_hull(DVec3::new(0.0, 0.5, 0.8), v, t)),
            "YZ wall must be covered by thin-shell fallback"
        );
        assert!(
            cooked.iter().any(|(v, t)| point_inside_hull(DVec3::new(0.8, 0.5, 0.0), v, t)),
            "XY wall must be covered by thin-shell fallback"
        );
        assert!(
            cooked.iter().all(|(v, t)| !point_inside_hull(DVec3::new(0.6, 0.5, 0.6), v, t)),
            "concave pocket must stay open"
        );

        // Shifted to x = 2^50 (ULP = 0.25 > voxel pitch 0.0625), the XY wall cluster still
        // builds a valid hull while the YZ wall cluster's voxel corners collapse onto a single
        // X plane and fail hull::cook. Partial failure must propagate a contextual cluster error
        // instead of silently dropping the failed cluster.
        let (fail_pts, fail_tris) = make_open_l_bracket((1u64 << 50) as f64);
        let err = decompose(&fail_pts, &fail_tris, opts())
            .expect_err("partial fallback cluster failure must error instead of dropping geometry");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("convex_decomposition cluster")
                && msg.contains("fallback hull construction failed")
                && msg.contains("non-coplanar"),
            "expected contextual cluster fallback error, got: {msg}"
        );
    }
}
