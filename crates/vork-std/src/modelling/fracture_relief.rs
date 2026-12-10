//! Post-boolean shared per-seam interior fracture topography (D-028 Option A).
//!
//! Pure post-boolean pipeline on exact planar Voronoi cuts:
//! 1. Exact planar convex Voronoi boolean (fast, unconditionally manifold on any mesh/sites).
//! 2. Shared-seam boundary reconciliation and unification to one canonical mesh per seam `(i, j)`.
//! 3. Conforming boundary edge refinement + interior Delaunay subdivision & relaxation.
//! 4. Safe tangent-to-exterior boundary crack-line wave (verified per-triangle, coplanar on flat faces).
//! 5. Clearance-clamped high-frequency multi-octave fracture relief along canonical seam normals,
//!    crease-aware normals, and seam-aligned triplanar UVs.
use anyhow::{Result, ensure};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};
use vork_scene::libraries::geo::FractureNoise;

pub(super) fn key(p: DVec3) -> [u64; 3] {
    p.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() })
}

pub(super) fn canonical_mid(a: DVec3, b: DVec3) -> DVec3 {
    if key(a) < key(b) {
        (a + b) * 0.5
    } else {
        (b + a) * 0.5
    }
}

pub(super) fn edge_key(a: [u64; 3], b: [u64; 3]) -> ([u64; 3], [u64; 3]) {
    if a < b { (a, b) } else { (b, a) }
}

pub(super) struct NoiseParams {
    pub amplitude: f64,
    pub wavelength: f64,
    pub detail: f64,
    pub octaves: u32,
    pub seed: u64,
}

impl NoiseParams {
    pub(super) fn from_option(
        opt: Option<&FractureNoise>,
        seed: u64,
        span: f64,
    ) -> Result<Option<Self>> {
        let Some(cfg) = opt else {
            return Ok(None);
        };
        ensure!(
            cfg.amplitude.is_finite() && cfg.amplitude >= 0.,
            "fracture noise.amplitude must be finite and nonnegative"
        );
        if cfg.amplitude == 0. {
            return Ok(None);
        }
        ensure!(
            cfg.wavelength.is_finite() && cfg.wavelength > 0.,
            "fracture noise.wavelength must be positive and finite"
        );
        ensure!(
            (1..=6).contains(&cfg.octaves),
            "fracture noise.octaves must be between 1 and 6"
        );
        let raw_detail = cfg.detail.unwrap_or(cfg.wavelength * 0.16);
        ensure!(
            raw_detail.is_finite() && raw_detail > 0.,
            "fracture noise.detail must be positive and finite"
        );
        let detail = raw_detail.max(span * 0.0015);
        Ok(Some(Self {
            amplitude: cfg.amplitude,
            wavelength: cfg.wavelength,
            detail,
            octaves: cfg.octaves,
            seed,
        }))
    }

    fn mix64(mut h: u64) -> u64 {
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^ (h >> 31)
    }

    fn grad_dot(ix: i64, iy: i64, iz: i64, dx: f64, dy: f64, dz: f64, channel: u64, seed: u64) -> f64 {
        const GRADS: [[f64; 3]; 16] = [
            [1., 1., 0.],
            [-1., 1., 0.],
            [1., -1., 0.],
            [-1., -1., 0.],
            [1., 0., 1.],
            [-1., 0., 1.],
            [1., 0., -1.],
            [-1., 0., -1.],
            [0., 1., 1.],
            [0., -1., 1.],
            [0., 1., -1.],
            [0., -1., -1.],
            [1., 1., 0.],
            [-1., 1., 0.],
            [0., -1., 1.],
            [0., -1., -1.],
        ];
        let h = Self::mix64(
            seed ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ (iz as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
                ^ channel.wrapping_mul(0xD6E8_FEB8_6659_FD93),
        );
        let g = GRADS[(h & 15) as usize];
        g[0] * dx + g[1] * dy + g[2] * dz
    }

    /// Smooth 3D Perlin gradient noise, scaled to approximately [-1, 1].
    fn gnoise3(&self, p: DVec3, channel: u64) -> f64 {
        let fl = p.floor();
        let (ix, iy, iz) = (fl.x as i64, fl.y as i64, fl.z as i64);
        let f = p - fl;
        let s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
        let n000 = Self::grad_dot(ix, iy, iz, f.x, f.y, f.z, channel, self.seed);
        let n100 = Self::grad_dot(ix + 1, iy, iz, f.x - 1., f.y, f.z, channel, self.seed);
        let n010 = Self::grad_dot(ix, iy + 1, iz, f.x, f.y - 1., f.z, channel, self.seed);
        let n110 = Self::grad_dot(ix + 1, iy + 1, iz, f.x - 1., f.y - 1., f.z, channel, self.seed);
        let n001 = Self::grad_dot(ix, iy, iz + 1, f.x, f.y, f.z - 1., channel, self.seed);
        let n101 = Self::grad_dot(ix + 1, iy, iz + 1, f.x - 1., f.y, f.z - 1., channel, self.seed);
        let n011 = Self::grad_dot(ix, iy + 1, iz + 1, f.x, f.y - 1., f.z - 1., channel, self.seed);
        let n111 =
            Self::grad_dot(ix + 1, iy + 1, iz + 1, f.x - 1., f.y - 1., f.z - 1., channel, self.seed);
        let x00 = n000 + (n100 - n000) * s.x;
        let x10 = n010 + (n110 - n010) * s.x;
        let x01 = n001 + (n101 - n001) * s.x;
        let x11 = n011 + (n111 - n011) * s.x;
        let y0 = x00 + (x10 - x00) * s.y;
        let y1 = x01 + (x11 - x01) * s.y;
        ((y0 + (y1 - y0) * s.z) * 1.15).clamp(-1.0, 1.0)
    }

    /// Smooth low-frequency wave for safe tangent-to-exterior crack-line waviness.
    fn edge_wave(&self, world_pos: DVec3, i: usize, j: usize) -> f64 {
        let seam_hash = Self::mix64(
            self.seed ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((j as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
                ^ 0xA5A5_5A5A_1234_5678,
        );
        let phase = DVec3::new(
            ((seam_hash & 0xFFFF) as f64) * 0.001,
            (((seam_hash >> 16) & 0xFFFF) as f64) * 0.001,
            (((seam_hash >> 32) & 0xFFFF) as f64) * 0.001,
        );
        let base = world_pos / self.wavelength + phase;
        let g0 = self.gnoise3(base, 71);
        if self.octaves <= 1 {
            return g0;
        }
        let g1 = self.gnoise3(base * 2.07 + DVec3::new(7.1, 13.3, 21.9), 89);
        ((g0 + 0.42 * g1) / 1.42 * 1.15).clamp(-1.0, 1.0)
    }

    /// Stage 2: Nyquist-bandlimited, zero-mean multi-octave fracture relief (smooth conchoidal
    /// waves at low octaves transitioning to sculpted rock ledges and mineral crags at higher
    /// octaves without sub-triangle mesh aliasing).
    fn relief_value(&self, world_pos: DVec3, i: usize, j: usize) -> f64 {
        let seam_hash = Self::mix64(
            self.seed ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((j as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)),
        );
        let phase = DVec3::new(
            ((seam_hash & 0xFFFF) as f64) * 0.001,
            (((seam_hash >> 16) & 0xFFFF) as f64) * 0.001,
            (((seam_hash >> 32) & 0xFFFF) as f64) * 0.001,
        );
        let base = world_pos / self.wavelength + phase;
        // Organic domain warp so conchoidal ripples and rock ledges curve naturally.
        let warp = DVec3::new(
            self.gnoise3(base * 1.10 + DVec3::new(5.1, 9.7, 3.3), 311),
            self.gnoise3(base * 1.10 + DVec3::new(11.3, 2.9, 17.7), 353),
            self.gnoise3(base * 1.10 + DVec3::new(23.1, 14.3, 8.9), 397),
        );
        let mut q = base + warp * 0.30;
        let mut total = 0.0;
        let mut norm = 0.0;
        let mut amp = 1.0;
        let mut freq = 1.0_f64;
        for oct in 0..self.octaves {
            // Smooth Nyquist rolloff so octaves finer than ~2.5x mesh edge length never
            // alias into crumpled-paper single-vertex spikes.
            let oct_wl = self.wavelength / freq;
            let nyq = if oct == 0 {
                1.0
            } else {
                ((oct_wl / self.detail - 1.6) / 1.4).clamp(0.0, 1.0)
            };
            if nyq <= 1e-4 {
                break;
            }
            let w = amp * nyq;
            let ch = 500 + u64::from(oct) * 19;
            let g = self.gnoise3(q, ch);
            // Smoothly rounded ridge (`sqrt(g^2 + eps)`) gives sculpted rock ledges without
            // sharp single-vertex pinch creases.
            let smooth_abs = (g * g + 0.015).sqrt() - 0.1225;
            let ridge = ((0.34 - smooth_abs) * 2.15).clamp(-1.0, 1.0);
            let sample = match oct {
                0 => g,
                1 => 0.72 * g + 0.28 * ridge,
                _ => 0.45 * g + 0.55 * ridge,
            };
            total += w * sample;
            norm += w;
            amp *= 0.54;
            freq *= 2.03;
            q = q * 2.03 + DVec3::new(19.3, 37.1, 53.7);
        }
        if norm <= 1e-12 {
            return 0.0;
        }
        let scaled = (total / norm) * 1.32;
        scaled.clamp(-1.0, 1.0)
    }

    /// Smooth 3D macro deflection vector for interior triple-junction ridges & exterior junctions.
    fn junction_wave(&self, world_pos: DVec3) -> DVec3 {
        let base = world_pos / self.wavelength;
        let raw = DVec3::new(
            self.gnoise3(base, 131),
            self.gnoise3(base + DVec3::new(11.3, 5.7, 19.1), 173),
            self.gnoise3(base + DVec3::new(27.9, 17.3, 3.7), 229),
        );
        let len = raw.length();
        if len > 1.0 { raw / len } else { raw }
    }
}

/// Mutable per-cell representation right after exact boolean, before Stage 2.
pub(super) struct CellWork {
    pub ext_tris: Vec<ExtTri>,
    pub seam_tris: BTreeMap<usize, Vec<[DVec3; 3]>>,
}

#[derive(Clone)]
pub(super) struct ExtTri {
    pub pos: [DVec3; 3],
    pub slot: u32,
    /// Per-channel corner values, indexed matching `channel_names`.
    pub attrs: Vec<[[f32; 4]; 3]>,
}

/// Displaced interior triangle emitted back into a cell with crease-aware normals & triplanar UVs.
pub(super) struct InteriorTri {
    pub pos: [DVec3; 3],
    pub normals: [DVec3; 3],
    pub uvs: [[f32; 2]; 3],
    pub neighbour: usize,
    pub boundary_mask: [bool; 3],
}

fn interp_attrs(
    a: &[[f32; 4]; 3],
    idx0: usize,
    idx1: usize,
    t: f64,
    is_normal: bool,
) -> [f32; 4] {
    let tf = t as f32;
    let mut out = [0.0f32; 4];
    for k in 0..4 {
        out[k] = a[idx0][k] + (a[idx1][k] - a[idx0][k]) * tf;
    }
    if is_normal {
        let n = glam::Vec3::new(out[0], out[1], out[2]);
        if let Some(u) = n.try_normalize() {
            out = [u.x, u.y, u.z, 0.0];
        }
    }
    out
}

fn boundary_half_edges(tris: &[[DVec3; 3]]) -> BTreeSet<([u64; 3], [u64; 3])> {
    let mut directed = BTreeSet::new();
    for tri in tris {
        let k = tri.map(key);
        for e in 0..3 {
            directed.insert((k[e], k[(e + 1) % 3]));
        }
    }
    directed
        .iter()
        .copied()
        .filter(|&(a, b)| !directed.contains(&(b, a)))
        .collect()
}

fn boundary_vertices(
    tris: &[[DVec3; 3]],
    edges: &BTreeSet<([u64; 3], [u64; 3])>,
) -> BTreeMap<[u64; 3], DVec3> {
    let mut verts = BTreeMap::new();
    for tri in tris {
        for &p in tri {
            let k = key(p);
            if edges.iter().any(|&(a, b)| a == k || b == k) {
                verts.entry(k).or_insert(p);
            }
        }
    }
    verts
}

/// Replace all occurrences of vertex key `old_k` with `new_p` inside a cell.
fn snap_vertex_in_cell(cell: &mut CellWork, old_k: [u64; 3], new_p: DVec3) {
    for tri in &mut cell.ext_tris {
        for p in &mut tri.pos {
            if key(*p) == old_k {
                *p = new_p;
            }
        }
    }
    for tris in cell.seam_tris.values_mut() {
        for tri in tris {
            for p in tri {
                if key(*p) == old_k {
                    *p = new_p;
                }
            }
        }
    }
}

/// Split directed edge `(ku, kv)` at collinear interior point `w` (parameter `t`) across a cell.
fn split_directed_edge_in_cell(
    cell: &mut CellWork,
    ku: [u64; 3],
    kv: [u64; 3],
    w: DVec3,
    t: f64,
    normal_ch: Option<usize>,
) {
    // Split any exterior triangle containing (ku, kv) or (kv, ku).
    let mut new_ext = Vec::with_capacity(cell.ext_tris.len() + 2);
    for tri in std::mem::take(&mut cell.ext_tris) {
        let ks = tri.pos.map(key);
        let mut split_at = None;
        for e in 0..3 {
            let ne = (e + 1) % 3;
            if ks[e] == ku && ks[ne] == kv {
                split_at = Some((e, t));
                break;
            } else if ks[e] == kv && ks[ne] == ku {
                split_at = Some((e, 1.0 - t));
                break;
            }
        }
        if let Some((e, frac)) = split_at {
            let ne = (e + 1) % 3;
            let op = (e + 2) % 3;
            let mut attrs_a = Vec::with_capacity(tri.attrs.len());
            let mut attrs_b = Vec::with_capacity(tri.attrs.len());
            for (ci, ch) in tri.attrs.iter().enumerate() {
                let mid = interp_attrs(ch, e, ne, frac, normal_ch == Some(ci));
                attrs_a.push([ch[e], mid, ch[op]]);
                attrs_b.push([mid, ch[ne], ch[op]]);
            }
            new_ext.push(ExtTri {
                pos: [tri.pos[e], w, tri.pos[op]],
                slot: tri.slot,
                attrs: attrs_a,
            });
            new_ext.push(ExtTri {
                pos: [w, tri.pos[ne], tri.pos[op]],
                slot: tri.slot,
                attrs: attrs_b,
            });
        } else {
            new_ext.push(tri);
        }
    }
    cell.ext_tris = new_ext;

    // Split any seam triangle containing (ku, kv) or (kv, ku).
    for tris in cell.seam_tris.values_mut() {
        let mut next = Vec::with_capacity(tris.len() + 2);
        for tri in std::mem::take(tris) {
            let ks = tri.map(key);
            let mut found = None;
            for e in 0..3 {
                let ne = (e + 1) % 3;
                if (ks[e] == ku && ks[ne] == kv) || (ks[e] == kv && ks[ne] == ku) {
                    found = Some(e);
                    break;
                }
            }
            if let Some(e) = found {
                let ne = (e + 1) % 3;
                let op = (e + 2) % 3;
                next.push([tri[e], w, tri[op]]);
                next.push([w, tri[ne], tri[op]]);
            } else {
                next.push(tri);
            }
        }
        *tris = next;
    }
}

fn boundary_matches(
    bi: &BTreeSet<([u64; 3], [u64; 3])>,
    bj: &BTreeSet<([u64; 3], [u64; 3])>,
) -> bool {
    !bi.is_empty() && bi.len() == bj.len() && bi.iter().all(|&(a, b)| bj.contains(&(b, a)))
}

/// Reconcile any tiny rounding or collinear-Steiner boundary mismatches between side `i` and side `j`.
fn reconcile_seam_boundaries(
    cells: &mut [CellWork],
    i: usize,
    j: usize,
    span: f64,
    normal_ch: Option<usize>,
) -> bool {
    let Some(ti) = cells[i].seam_tris.get(&j) else {
        return false;
    };
    let Some(tj) = cells[j].seam_tris.get(&i) else {
        return false;
    };
    let mut bi = boundary_half_edges(ti);
    let mut bj = boundary_half_edges(tj);
    if boundary_matches(&bi, &bj) {
        return true;
    }

    // 1. Snap near-identical boundary vertices within 1e-9 * span from side j onto side i.
    let vi = boundary_vertices(ti, &bi);
    let vj = boundary_vertices(tj, &bj);
    let snap_tol2 = (span * 1e-9).powi(2);
    let mut snaps = Vec::new();
    for (&kj, &pj) in &vj {
        if vi.contains_key(&kj) {
            continue;
        }
        let mut best: Option<(f64, DVec3)> = None;
        for &pi in vi.values() {
            let d2 = pj.distance_squared(pi);
            if d2 <= snap_tol2 && best.is_none_or(|(bd, _)| d2 < bd) {
                best = Some((d2, pi));
            }
        }
        if let Some((_, target)) = best {
            snaps.push((kj, target));
        }
    }
    for (old_k, new_p) in snaps {
        snap_vertex_in_cell(&mut cells[j], old_k, new_p);
    }

    // 2. Insert any collinear Steiner boundary vertices present on one side into the opposite side.
    let col_tol2 = (span * 1e-7).powi(2);
    for _ in 0..8 {
        bi = boundary_half_edges(&cells[i].seam_tris[&j]);
        bj = boundary_half_edges(&cells[j].seam_tris[&i]);
        if boundary_matches(&bi, &bj) {
            return true;
        }
        let mut changed = false;
        for (src_cell, dst_cell, src_nb, dst_nb, b_src, b_dst) in [
            (i, j, j, i, &bi, &bj),
            (j, i, i, j, &bj, &bi),
        ] {
            let v_src = boundary_vertices(&cells[src_cell].seam_tris[&src_nb], b_src);
            let v_dst = boundary_vertices(&cells[dst_cell].seam_tris[&dst_nb], b_dst);
            let mut split_job = None;
            'outer: for (&kw, &w) in &v_src {
                if v_dst.contains_key(&kw) {
                    continue;
                }
                for &(ku, kv) in b_dst {
                    let (Some(&pu), Some(&pv)) = (v_dst.get(&ku), v_dst.get(&kv)) else {
                        continue;
                    };
                    let seg = pv - pu;
                    let len2 = seg.length_squared();
                    if len2 <= 1e-24 {
                        continue;
                    }
                    let t = (w - pu).dot(seg) / len2;
                    if t > 1e-6 && t < 1.0 - 1e-6 {
                        let proj = pu + seg * t;
                        if w.distance_squared(proj) <= col_tol2 {
                            split_job = Some((ku, kv, w, t));
                            break 'outer;
                        }
                    }
                }
            }
            if let Some((ku, kv, w, t)) = split_job {
                split_directed_edge_in_cell(&mut cells[dst_cell], ku, kv, w, t, normal_ch);
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
    bi = boundary_half_edges(&cells[i].seam_tris[&j]);
    bj = boundary_half_edges(&cells[j].seam_tris[&i]);
    boundary_matches(&bi, &bj)
}

struct SeamMesh {
    i: usize,
    j: usize,
    normal: DVec3,
    verts: Vec<DVec3>,
    vert_map: BTreeMap<[u64; 3], usize>,
    tris: Vec<[usize; 3]>,
}

impl SeamMesh {
    fn from_tris(i: usize, j: usize, normal: DVec3, raw_tris: &[[DVec3; 3]]) -> Self {
        let mut verts = Vec::new();
        let mut vert_map = BTreeMap::new();
        let mut tris = Vec::with_capacity(raw_tris.len());
        for tri in raw_tris {
            let mut ids = [0usize; 3];
            for k in 0..3 {
                let p = tri[k];
                let id = *vert_map.entry(key(p)).or_insert_with(|| {
                    let idx = verts.len();
                    verts.push(p);
                    idx
                });
                ids[k] = id;
            }
            tris.push(ids);
        }
        Self {
            i,
            j,
            normal,
            verts,
            vert_map,
            tris,
        }
    }

    fn intern(&mut self, p: DVec3) -> usize {
        *self.vert_map.entry(key(p)).or_insert_with(|| {
            let idx = self.verts.len();
            self.verts.push(p);
            idx
        })
    }

    fn boundary_directed_edges(&self) -> BTreeSet<(usize, usize)> {
        let mut directed = BTreeSet::new();
        for &[a, b, c] in &self.tris {
            directed.insert((a, b));
            directed.insert((b, c));
            directed.insert((c, a));
        }
        directed
            .iter()
            .copied()
            .filter(|&(u, v)| !directed.contains(&(v, u)))
            .collect()
    }

    fn split_marked_edges(&mut self, split_edges: &BTreeMap<([u64; 3], [u64; 3]), DVec3>) {
        let mut next = Vec::with_capacity(self.tris.len());
        let old = std::mem::take(&mut self.tris);
        for [a, b, c] in old {
            let (ka, kb, kc) = (key(self.verts[a]), key(self.verts[b]), key(self.verts[c]));
            let m01 = split_edges.get(&edge_key(ka, kb)).copied();
            let m12 = split_edges.get(&edge_key(kb, kc)).copied();
            let m20 = split_edges.get(&edge_key(kc, ka)).copied();
            let count = usize::from(m01.is_some())
                + usize::from(m12.is_some())
                + usize::from(m20.is_some());
            match count {
                0 => next.push([a, b, c]),
                3 => {
                    let ab = self.intern(m01.unwrap());
                    let bc = self.intern(m12.unwrap());
                    let ca = self.intern(m20.unwrap());
                    next.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
                }
                1 => {
                    let (va, vb, vc, mp) = if let Some(p) = m01 {
                        (a, b, c, p)
                    } else if let Some(p) = m12 {
                        (b, c, a, p)
                    } else {
                        (c, a, b, m20.unwrap())
                    };
                    let m = self.intern(mp);
                    next.extend([[va, m, vc], [m, vb, vc]]);
                }
                2 => {
                    let (va, vb, vc, p_ab, p_ca) = if m12.is_none() {
                        (a, b, c, m01.unwrap(), m20.unwrap())
                    } else if m20.is_none() {
                        (b, c, a, m12.unwrap(), m01.unwrap())
                    } else {
                        (c, a, b, m20.unwrap(), m12.unwrap())
                    };
                    let mab = self.intern(p_ab);
                    let mca = self.intern(p_ca);
                    let d1 = self.verts[vb].distance_squared(self.verts[mca]);
                    let d2 = self.verts[vc].distance_squared(self.verts[mab]);
                    let use_vb_mca = if (d1 - d2).abs() > 1e-18 {
                        d1 < d2
                    } else {
                        edge_key(key(self.verts[vb]), key(self.verts[mca]))
                            < edge_key(key(self.verts[vc]), key(self.verts[mab]))
                    };
                    if use_vb_mca {
                        next.extend([[va, mab, mca], [mab, vb, mca], [vb, vc, mca]]);
                    } else {
                        next.extend([[va, mab, mca], [mab, vb, vc], [mab, vc, mca]]);
                    }
                }
                _ => unreachable!(),
            }
        }
        self.tris = next;
    }

    fn proj_area(&self, a: usize, b: usize, c: usize) -> f64 {
        let (pa, pb, pc) = (self.verts[a], self.verts[b], self.verts[c]);
        (pb - pa).cross(pc - pa).dot(self.normal)
    }

    /// 2D minimum angle proxy (cos of max angle negated / min sin) in plane perpendicular to normal.
    fn min_angle_score(&self, a: usize, b: usize, c: usize) -> f64 {
        let proj = |p: DVec3| p - self.normal * p.dot(self.normal);
        let pts = [proj(self.verts[a]), proj(self.verts[b]), proj(self.verts[c])];
        let mut best_min = f64::INFINITY;
        for k in 0..3 {
            let u = pts[(k + 1) % 3] - pts[k];
            let v = pts[(k + 2) % 3] - pts[k];
            let denom = (u.length_squared() * v.length_squared()).sqrt();
            if denom <= 1e-24 {
                return -1.0;
            }
            // sin(angle) = |u x v| / (|u||v|), larger is better (up to 1 for 90 deg, 0.866 for 60 deg)
            // Use angle directly via atan2 for exact minimum angle comparison.
            let sin_val = u.cross(v).length();
            let cos_val = u.dot(v);
            let ang = sin_val.atan2(cos_val);
            best_min = best_min.min(ang);
        }
        best_min
    }

    fn refine_interior(&mut self, detail: f64, span: f64) {
        let boundary = self.boundary_directed_edges();
        let boundary_undir: BTreeSet<(usize, usize)> = boundary
            .iter()
            .map(|&(u, v)| (u.min(v), u.max(v)))
            .collect();
        let thresh2 = (detail * std::f64::consts::SQRT_2).powi(2);
        const MAX_SEAM_TRIS: usize = 4096;

        for _ in 0..6 {
            if self.tris.len() >= MAX_SEAM_TRIS {
                break;
            }
            let mut split_edges = BTreeMap::new();
            for &[a, b, c] in &self.tris {
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let e = (u.min(v), u.max(v));
                    if boundary_undir.contains(&e) {
                        continue;
                    }
                    if self.verts[u].distance_squared(self.verts[v]) > thresh2 {
                        let ku = key(self.verts[u]);
                        let kv = key(self.verts[v]);
                        split_edges
                            .entry(edge_key(ku, kv))
                            .or_insert_with(|| canonical_mid(self.verts[u], self.verts[v]));
                    }
                }
            }
            if split_edges.is_empty() {
                break;
            }
            self.split_marked_edges(&split_edges);
            self.relax_flips(&boundary_undir, span);
        }

        self.relax_flips(&boundary_undir, span);
        self.smooth_interior_verts(&boundary, span);
        self.relax_flips(&boundary_undir, span);
    }

    fn relax_flips(&mut self, boundary_undir: &BTreeSet<(usize, usize)>, span: f64) {
        let mut is_b = vec![false; self.verts.len()];
        for &(u, v) in boundary_undir {
            is_b[u] = true;
            is_b[v] = true;
        }
        let min_area = (span * span) * 1e-14;
        for _ in 0..4 {
            let mut edge_adj: BTreeMap<(usize, usize), Vec<(usize, usize, bool)>> = BTreeMap::new();
            let mut existing_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
            for (ti, &[a, b, c]) in self.tris.iter().enumerate() {
                for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                    let e = (u.min(v), u.max(v));
                    existing_edges.insert(e);
                    if !boundary_undir.contains(&e) {
                        edge_adj.entry(e).or_default().push((ti, opp, u < v));
                    }
                }
            }
            let mut touched = vec![false; self.tris.len()];
            let mut flipped_any = false;
            for ((u, v), adj) in edge_adj {
                if adj.len() != 2 {
                    continue;
                }
                let (t0, opp0, dir0) = adj[0];
                let (t1, opp1, dir1) = adj[1];
                if touched[t0] || touched[t1] || dir0 == dir1 || opp0 == opp1 {
                    continue;
                }
                // Never create a chord connecting two boundary vertices: on a curved seam
                // boundary lying on a flat exterior face, that can lay an ear triangle
                // coplanar with the exterior face and cross an exterior triangle.
                if is_b[opp0] && is_b[opp1] {
                    continue;
                }
                let new_e = (opp0.min(opp1), opp0.max(opp1));
                if existing_edges.contains(&new_e) {
                    continue;
                }
                // Identify consistent orientation: t_pos has directed edge (u -> v), opposite c;
                // t_neg has directed edge (v -> u), opposite d.
                let (t_pos, c, t_neg, d) = if dir0 {
                    (t0, opp0, t1, opp1)
                } else {
                    (t1, opp1, t0, opp0)
                };
                // New triangles: (c, u, d) and (d, v, c)
                let a1 = self.proj_area(c, u, d);
                let a2 = self.proj_area(d, v, c);
                if a1 <= min_area || a2 <= min_area {
                    continue;
                }
                let old_score = self
                    .min_angle_score(u, v, c)
                    .min(self.min_angle_score(v, u, d));
                let new_score = self
                    .min_angle_score(c, u, d)
                    .min(self.min_angle_score(d, v, c));
                if new_score > old_score + 1e-4 {
                    self.tris[t_pos] = [c, u, d];
                    self.tris[t_neg] = [d, v, c];
                    touched[t_pos] = true;
                    touched[t_neg] = true;
                    existing_edges.insert(new_e);
                    flipped_any = true;
                }
            }
            if !flipped_any {
                break;
            }
        }
    }

    fn smooth_interior_verts(&mut self, boundary: &BTreeSet<(usize, usize)>, span: f64) {
        let mut is_b = vec![false; self.verts.len()];
        for &(u, v) in boundary {
            is_b[u] = true;
            is_b[v] = true;
        }
        let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); self.verts.len()];
        let mut inc_tris: Vec<Vec<usize>> = vec![Vec::new(); self.verts.len()];
        for (ti, &[a, b, c]) in self.tris.iter().enumerate() {
            for &(v, n1, n2) in &[(a, b, c), (b, c, a), (c, a, b)] {
                inc_tris[v].push(ti);
                neighbors[v].push(n1);
                neighbors[v].push(n2);
            }
        }
        for nb in &mut neighbors {
            nb.sort_unstable();
            nb.dedup();
        }
        let min_area = (span * span) * 1e-14;
        for _ in 0..2 {
            for v in 0..self.verts.len() {
                if is_b[v] || neighbors[v].is_empty() {
                    continue;
                }
                let avg = neighbors[v].iter().map(|&n| self.verts[n]).sum::<DVec3>()
                    / neighbors[v].len() as f64;
                let old = self.verts[v];
                let cand = old.lerp(avg, 0.45);
                let mut ok = true;
                for &ti in &inc_tris[v] {
                    let [a, b, c] = self.tris[ti];
                    let old_a = self.proj_area(a, b, c);
                    self.verts[v] = cand;
                    let new_a = self.proj_area(a, b, c);
                    self.verts[v] = old;
                    if new_a <= min_area || new_a < old_a * 0.35 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    self.verts[v] = cand;
                }
            }
        }
    }
}

fn split_ext_tris(
    tris: Vec<ExtTri>,
    split_edges: &BTreeMap<([u64; 3], [u64; 3]), DVec3>,
    normal_ch: Option<usize>,
) -> Vec<ExtTri> {
    let mut out = Vec::with_capacity(tris.len());
    for tri in tris {
        let ks = tri.pos.map(key);
        let m01 = split_edges.get(&edge_key(ks[0], ks[1])).copied();
        let m12 = split_edges.get(&edge_key(ks[1], ks[2])).copied();
        let m20 = split_edges.get(&edge_key(ks[2], ks[0])).copied();
        let count =
            usize::from(m01.is_some()) + usize::from(m12.is_some()) + usize::from(m20.is_some());
        if count == 0 {
            out.push(tri);
            continue;
        }
        let mid_attr = |i0: usize, i1: usize| -> Vec<[f32; 4]> {
            tri.attrs
                .iter()
                .enumerate()
                .map(|(ci, ch)| interp_attrs(ch, i0, i1, 0.5, normal_ch == Some(ci)))
                .collect()
        };
        let corner_attr = |idx: usize| -> Vec<[f32; 4]> {
            tri.attrs.iter().map(|ch| ch[idx]).collect()
        };
        let make_tri = |p0: DVec3,
                        a0: &[ [f32; 4] ],
                        p1: DVec3,
                        a1: &[ [f32; 4] ],
                        p2: DVec3,
                        a2: &[ [f32; 4] ]|
         -> ExtTri {
            ExtTri {
                pos: [p0, p1, p2],
                slot: tri.slot,
                attrs: (0..a0.len()).map(|ci| [a0[ci], a1[ci], a2[ci]]).collect(),
            }
        };
        match count {
            3 => {
                let (c0, c1, c2) = (corner_attr(0), corner_attr(1), corner_attr(2));
                let (a01, a12, a20) = (mid_attr(0, 1), mid_attr(1, 2), mid_attr(2, 0));
                let (p01, p12, p20) = (m01.unwrap(), m12.unwrap(), m20.unwrap());
                out.push(make_tri(tri.pos[0], &c0, p01, &a01, p20, &a20));
                out.push(make_tri(p01, &a01, tri.pos[1], &c1, p12, &a12));
                out.push(make_tri(p20, &a20, p12, &a12, tri.pos[2], &c2));
                out.push(make_tri(p01, &a01, p12, &a12, p20, &a20));
            }
            1 => {
                let (i0, i1, i2, mp) = if let Some(p) = m01 {
                    (0, 1, 2, p)
                } else if let Some(p) = m12 {
                    (1, 2, 0, p)
                } else {
                    (2, 0, 1, m20.unwrap())
                };
                let (c0, c1, c2) = (corner_attr(i0), corner_attr(i1), corner_attr(i2));
                let am = mid_attr(i0, i1);
                out.push(make_tri(tri.pos[i0], &c0, mp, &am, tri.pos[i2], &c2));
                out.push(make_tri(mp, &am, tri.pos[i1], &c1, tri.pos[i2], &c2));
            }
            2 => {
                let (i0, i1, i2, p_ab, p_ca) = if m12.is_none() {
                    (0, 1, 2, m01.unwrap(), m20.unwrap())
                } else if m20.is_none() {
                    (1, 2, 0, m12.unwrap(), m01.unwrap())
                } else {
                    (2, 0, 1, m20.unwrap(), m12.unwrap())
                };
                let (c0, c1, c2) = (corner_attr(i0), corner_attr(i1), corner_attr(i2));
                let a_ab = mid_attr(i0, i1);
                let a_ca = mid_attr(i2, i0);
                let d1 = tri.pos[i1].distance_squared(p_ca);
                let d2 = tri.pos[i2].distance_squared(p_ab);
                let use_vb_mca = if (d1 - d2).abs() > 1e-18 {
                    d1 < d2
                } else {
                    edge_key(key(tri.pos[i1]), key(p_ca)) < edge_key(key(tri.pos[i2]), key(p_ab))
                };
                if use_vb_mca {
                    out.push(make_tri(tri.pos[i0], &c0, p_ab, &a_ab, p_ca, &a_ca));
                    out.push(make_tri(p_ab, &a_ab, tri.pos[i1], &c1, p_ca, &a_ca));
                    out.push(make_tri(tri.pos[i1], &c1, tri.pos[i2], &c2, p_ca, &a_ca));
                } else {
                    out.push(make_tri(tri.pos[i0], &c0, p_ab, &a_ab, p_ca, &a_ca));
                    out.push(make_tri(p_ab, &a_ab, tri.pos[i1], &c1, tri.pos[i2], &c2));
                    out.push(make_tri(p_ab, &a_ab, tri.pos[i2], &c2, p_ca, &a_ca));
                }
            }
            _ => unreachable!(),
        }
    }
    out
}

fn split_raw_tris(
    tris: Vec<[DVec3; 3]>,
    split_edges: &BTreeMap<([u64; 3], [u64; 3]), DVec3>,
) -> Vec<[DVec3; 3]> {
    let mut out = Vec::with_capacity(tris.len());
    for tri in tris {
        let ks = tri.map(key);
        let m01 = split_edges.get(&edge_key(ks[0], ks[1])).copied();
        let m12 = split_edges.get(&edge_key(ks[1], ks[2])).copied();
        let m20 = split_edges.get(&edge_key(ks[2], ks[0])).copied();
        let count =
            usize::from(m01.is_some()) + usize::from(m12.is_some()) + usize::from(m20.is_some());
        match count {
            0 => out.push(tri),
            3 => {
                let (p01, p12, p20) = (m01.unwrap(), m12.unwrap(), m20.unwrap());
                out.extend([
                    [tri[0], p01, p20],
                    [p01, tri[1], p12],
                    [p20, p12, tri[2]],
                    [p01, p12, p20],
                ]);
            }
            1 => {
                let (i0, i1, i2, mp) = if let Some(p) = m01 {
                    (0, 1, 2, p)
                } else if let Some(p) = m12 {
                    (1, 2, 0, p)
                } else {
                    (2, 0, 1, m20.unwrap())
                };
                out.extend([[tri[i0], mp, tri[i2]], [mp, tri[i1], tri[i2]]]);
            }
            2 => {
                let (i0, i1, i2, p_ab, p_ca) = if m12.is_none() {
                    (0, 1, 2, m01.unwrap(), m20.unwrap())
                } else if m20.is_none() {
                    (1, 2, 0, m12.unwrap(), m01.unwrap())
                } else {
                    (2, 0, 1, m20.unwrap(), m12.unwrap())
                };
                let d1 = tri[i1].distance_squared(p_ca);
                let d2 = tri[i2].distance_squared(p_ab);
                if d1 < d2 {
                    out.extend([
                        [tri[i0], p_ab, p_ca],
                        [p_ab, tri[i1], p_ca],
                        [tri[i1], tri[i2], p_ca],
                    ]);
                } else {
                    out.extend([
                        [tri[i0], p_ab, p_ca],
                        [p_ab, tri[i1], tri[i2]],
                        [p_ab, tri[i2], p_ca],
                    ]);
                }
            }
            _ => unreachable!(),
        }
    }
    out
}

fn point_segment_dist2(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 <= 1e-24 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

/// Exact squared distance from point `p` to 3D triangle `[a, b, c]` (Ericson, Real-Time Collision Detection).
fn point_triangle_dist2(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_squared();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}

#[derive(Clone)]
struct TriBox {
    lo: DVec3,
    hi: DVec3,
    tri: [DVec3; 3],
}

impl TriBox {
    fn new(tri: [DVec3; 3]) -> Self {
        let lo = tri[0].min(tri[1]).min(tri[2]);
        let hi = tri[0].max(tri[1]).max(tri[2]);
        Self { lo, hi, tri }
    }
}

fn min_dist_to_tris(p: DVec3, boxes: &[&TriBox], max_r: f64) -> f64 {
    let mut best2 = max_r * max_r;
    for b in boxes {
        let clamped = p.clamp(b.lo, b.hi);
        if p.distance_squared(clamped) >= best2 {
            continue;
        }
        let d2 = point_triangle_dist2(p, b.tri[0], b.tri[1], b.tri[2]);
        if d2 < best2 {
            best2 = d2;
        }
    }
    best2.sqrt()
}

/// Apply Stage 2 shared-seam refinement, high-frequency fracture relief displacement,
/// crease-aware normals, and seam-aligned triplanar UVs across all cells.
pub(super) fn apply_post_boolean_relief(
    cells: &mut [CellWork],
    sites: &[DVec3],
    origin: DVec3,
    span: f64,
    normal_ch: Option<usize>,
    noise: &NoiseParams,
) -> Vec<Vec<InteriorTri>> {
    let n_sites = cells.len();

    // Step A: Reconcile boundary vertices across ALL shared seams first while every seam
    // is still in `cells[*].seam_tris` so triple-junction splits propagate to all 3 incident seams.
    let mut pairs = Vec::new();
    for i in 0..n_sites {
        let nbs: Vec<usize> = cells[i].seam_tris.keys().copied().filter(|&j| j > i).collect();
        for j in nbs {
            if cells[j].seam_tris.contains_key(&i) {
                pairs.push((i, j));
            }
        }
    }
    for _ in 0..3 {
        let mut all_ok = true;
        for &(i, j) in &pairs {
            if !reconcile_seam_boundaries(cells, i, j, span, normal_ch) {
                all_ok = false;
            }
        }
        if all_ok {
            break;
        }
    }

    // Step B: Extract ONE canonical SeamMesh for each matched shared seam (i, j).
    let mut seams = Vec::with_capacity(pairs.len());
    let min_proj = (span * span) * 1e-18;
    for (i, j) in pairs {
        let bi = boundary_half_edges(&cells[i].seam_tris[&j]);
        let bj = boundary_half_edges(&cells[j].seam_tris[&i]);
        if !boundary_matches(&bi, &bj) {
            continue;
        }
        let normal = (sites[j] - sites[i]).normalize();
        let all_pos = cells[i].seam_tris[&j]
            .iter()
            .all(|t| (t[1] - t[0]).cross(t[2] - t[0]).dot(normal) > min_proj);
        if !all_pos {
            continue;
        }
        let ti = cells[i].seam_tris.remove(&j).unwrap();
        let _tj = cells[j].seam_tris.remove(&i).unwrap();
        seams.push(SeamMesh::from_tris(i, j, normal, &ti));
    }

    // Step C: Conforming seam-boundary edge refinement (down to `detail`).
    let b_thresh2 = (noise.detail * std::f64::consts::SQRT_2).powi(2);
    for _ in 0..6 {
        let mut split_edges = BTreeMap::new();
        for seam in &seams {
            for (u, v) in seam.boundary_directed_edges() {
                if seam.verts[u].distance_squared(seam.verts[v]) > b_thresh2 {
                    let ku = key(seam.verts[u]);
                    let kv = key(seam.verts[v]);
                    split_edges
                        .entry(edge_key(ku, kv))
                        .or_insert_with(|| canonical_mid(seam.verts[u], seam.verts[v]));
                }
            }
        }
        if split_edges.is_empty() {
            break;
        }
        for seam in &mut seams {
            seam.split_marked_edges(&split_edges);
        }
        for cell in cells.iter_mut() {
            cell.ext_tris = split_ext_tris(std::mem::take(&mut cell.ext_tris), &split_edges, normal_ch);
            for tris in cell.seam_tris.values_mut() {
                *tris = split_raw_tris(std::mem::take(tris), &split_edges);
            }
        }
    }

    // Step D: Refine every seam's interior triangles while everything is still strictly planar.
    for seam in &mut seams {
        seam.refine_interior(noise.detail, span);
    }

    // Step E1: Safe tangent-to-exterior crack-line wave on locally smooth/coplanar exterior seam
    // boundaries so broken shard silhouettes wave organically without distorting flat exteriors
    // or causing grazing slits on thin curved shells.
    let mut seam_vert_count: BTreeMap<[u64; 3], usize> = BTreeMap::new();
    for seam in &seams {
        let mut seen = BTreeSet::new();
        for &(u, v) in &seam.boundary_directed_edges() {
            seen.insert(key(seam.verts[u]));
            seen.insert(key(seam.verts[v]));
        }
        for k in seen {
            *seam_vert_count.entry(k).or_insert(0) += 1;
        }
    }
    let edge_amp = (noise.amplitude * 0.75).min(0.22 * noise.wavelength);
    let min_area_tol = (span * span) * 1e-13;
    for seam in &mut seams {
        let boundary = seam.boundary_directed_edges();
        let mut b_verts: Vec<usize> = boundary
            .iter()
            .flat_map(|&(u, v)| [u, v])
            .collect();
        b_verts.sort_unstable();
        b_verts.dedup();

        // Map each boundary vertex to its incident seam triangles.
        let mut v_seam_tris: Vec<Vec<usize>> = vec![Vec::new(); seam.verts.len()];
        for (ti, &[a, b, c]) in seam.tris.iter().enumerate() {
            v_seam_tris[a].push(ti);
            v_seam_tris[b].push(ti);
            v_seam_tris[c].push(ti);
        }

        // Index exterior triangles of cell_i and cell_j by vertex key for O(1) incident lookup.
        let mut ext_i_map: BTreeMap<[u64; 3], Vec<(usize, usize)>> = BTreeMap::new();
        for (ti, tri) in cells[seam.i].ext_tris.iter().enumerate() {
            for c in 0..3 {
                ext_i_map.entry(key(tri.pos[c])).or_default().push((ti, c));
            }
        }
        let mut ext_j_map: BTreeMap<[u64; 3], Vec<(usize, usize)>> = BTreeMap::new();
        for (ti, tri) in cells[seam.j].ext_tris.iter().enumerate() {
            for c in 0..3 {
                ext_j_map.entry(key(tri.pos[c])).or_default().push((ti, c));
            }
        }

        let mut moved_any = false;
        for v in b_verts {
            let p = seam.verts[v];
            let pk = key(p);
            // Single-seam exterior vertices handled here; multi-seam junctions handled below.
            if seam_vert_count.get(&pk).copied().unwrap_or(0) != 1 {
                continue;
            }
            let (Some(inc_i), Some(inc_j)) = (ext_i_map.get(&pk), ext_j_map.get(&pk)) else {
                continue;
            };
            // Verify all incident exterior triangles are locally coplanar/smooth (pins sharp box corners & rims).
            let mut ref_n: Option<DVec3> = None;
            let mut n_sum = DVec3::ZERO;
            let mut smooth_ok = true;
            for &(ti, _) in inc_i {
                let tp = cells[seam.i].ext_tris[ti].pos;
                let Some(gn) = (tp[1] - tp[0]).cross(tp[2] - tp[0]).try_normalize() else {
                    smooth_ok = false;
                    break;
                };
                if let Some(rn) = ref_n {
                    // Only slide on strictly coplanar exterior faces so curved glossy shells
                    // (e.g. glazed vases) keep exact surface curvature and undistorted reflections.
                    if rn.dot(gn) < 0.9999 {
                        smooth_ok = false;
                        break;
                    }
                } else {
                    ref_n = Some(gn);
                }
                n_sum += gn;
            }
            if smooth_ok {
                for &(ti, _) in inc_j {
                    let tp = cells[seam.j].ext_tris[ti].pos;
                    let Some(gn) = (tp[1] - tp[0]).cross(tp[2] - tp[0]).try_normalize() else {
                        smooth_ok = false;
                        break;
                    };
                    if let Some(rn) = ref_n {
                        if rn.dot(gn) < 0.9999 {
                            smooth_ok = false;
                            break;
                        }
                    } else {
                        ref_n = Some(gn);
                    }
                    n_sum += gn;
                }
            }
            if !smooth_ok {
                continue;
            }
            let Some(n_ext) = n_sum.try_normalize() else {
                continue;
            };
            // Slide strictly tangent to the exterior surface along the seam normal projection.
            let Some(slide_dir) = (seam.normal - n_ext * seam.normal.dot(n_ext)).try_normalize()
            else {
                continue;
            };
            // Compute local geometric clearance from opposite edges of incident exterior triangles.
            let mut min_alt = f64::INFINITY;
            for &(ti, corner) in inc_i {
                let tp = cells[seam.i].ext_tris[ti].pos;
                let (o1, o2) = (tp[(corner + 1) % 3], tp[(corner + 2) % 3]);
                min_alt = min_alt.min(point_segment_dist2(p, o1, o2).sqrt());
            }
            for &(ti, corner) in inc_j {
                let tp = cells[seam.j].ext_tris[ti].pos;
                let (o1, o2) = (tp[(corner + 1) % 3], tp[(corner + 2) % 3]);
                min_alt = min_alt.min(point_segment_dist2(p, o1, o2).sqrt());
            }
            if !min_alt.is_finite() || min_alt <= 1e-6 {
                continue;
            }
            let raw_s = noise.edge_wave(p + origin, seam.i, seam.j) * edge_amp;
            let mut s = raw_s.clamp(-0.42 * min_alt, 0.42 * min_alt);
            if s.abs() <= 1e-7 {
                continue;
            }
            // Sequential per-triangle orientation & area verification with backoff.
            let mut accepted = None;
            for _ in 0..4 {
                let cand = p + slide_dir * s;
                let mut ok = true;
                // Check all incident exterior triangles on both sides keep orientation & area.
                for (cell_idx, inc) in [(seam.i, inc_i), (seam.j, inc_j)] {
                    for &(ti, corner) in inc {
                        let old_tp = cells[cell_idx].ext_tris[ti].pos;
                        let old_cross = (old_tp[1] - old_tp[0]).cross(old_tp[2] - old_tp[0]);
                        let old_len = old_cross.length();
                        let mut new_tp = old_tp;
                        new_tp[corner] = cand;
                        let new_cross = (new_tp[1] - new_tp[0]).cross(new_tp[2] - new_tp[0]);
                        let new_len = new_cross.length();
                        if new_len <= min_area_tol
                            || new_len < old_len * 0.35
                            || old_cross.dot(new_cross) < old_len * new_len * 0.94
                        {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                // Check all incident seam triangles keep positive projected area onto seam.normal.
                if ok {
                    for &ti in &v_seam_tris[v] {
                        let [a, b, c] = seam.tris[ti];
                        let old_a = seam.proj_area(a, b, c);
                        let mut pts = [seam.verts[a], seam.verts[b], seam.verts[c]];
                        if a == v {
                            pts[0] = cand;
                        } else if b == v {
                            pts[1] = cand;
                        } else {
                            pts[2] = cand;
                        }
                        let new_a = (pts[1] - pts[0]).cross(pts[2] - pts[0]).dot(seam.normal);
                        if new_a <= min_area_tol || new_a < old_a * 0.35 {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    accepted = Some(cand);
                    break;
                }
                s *= 0.5;
            }
            if let Some(cand) = accepted {
                seam.verts[v] = cand;
                for &(ti, corner) in inc_i {
                    cells[seam.i].ext_tris[ti].pos[corner] = cand;
                }
                for &(ti, corner) in inc_j {
                    cells[seam.j].ext_tris[ti].pos[corner] = cand;
                }
                moved_any = true;
            }
        }
        if moved_any {
            seam.smooth_interior_verts(&boundary, span);
        }
    }

    // Step E1b: Safe wave on multi-seam junctions (both interior triple-junction ridges inside
    // solid concrete/stone AND flat-exterior junctions on glass panes/concrete faces) so Voronoi
    // ridges and polygon corners curve organically without ruler-straight creases.
    {
        // Map vertex key -> list of (seam_idx, vert_idx) for all multi-seam boundary vertices.
        let mut junc_seams: BTreeMap<[u64; 3], Vec<(usize, usize)>> = BTreeMap::new();
        for (si, seam) in seams.iter().enumerate() {
            let mut seen = BTreeSet::new();
            for &(u, v) in &seam.boundary_directed_edges() {
                for w in [u, v] {
                    if seen.insert(w) {
                        let pk = key(seam.verts[w]);
                        if seam_vert_count.get(&pk).copied().unwrap_or(0) >= 2 {
                            junc_seams.entry(pk).or_default().push((si, w));
                        }
                    }
                }
            }
        }
        // Index incident exterior triangles across ALL cells by vertex key.
        let mut all_ext_map: BTreeMap<[u64; 3], Vec<(usize, usize, usize)>> = BTreeMap::new();
        for (ci, cell) in cells.iter().enumerate() {
            for (ti, tri) in cell.ext_tris.iter().enumerate() {
                for corner in 0..3 {
                    let pk = key(tri.pos[corner]);
                    if junc_seams.contains_key(&pk) {
                        all_ext_map.entry(pk).or_default().push((ci, ti, corner));
                    }
                }
            }
        }
        // Precompute incident seam triangles per (seam_idx, vert_idx).
        let seam_v_tris: Vec<Vec<Vec<usize>>> = seams
            .iter()
            .map(|seam| {
                let mut vt = vec![Vec::new(); seam.verts.len()];
                for (ti, &[a, b, c]) in seam.tris.iter().enumerate() {
                    vt[a].push(ti);
                    vt[b].push(ti);
                    vt[c].push(ti);
                }
                vt
            })
            .collect();

        // Snapshot exterior boxes for interior triple-junction obstacle clearance.
        let pre_ext_boxes: Vec<Vec<TriBox>> = cells
            .iter()
            .map(|c| c.ext_tris.iter().map(|t| TriBox::new(t.pos)).collect())
            .collect();

        let junc_amp = (noise.amplitude * 0.60).min(0.18 * noise.wavelength);
        let mut seams_touched = vec![false; seams.len()];
        for (pk, entries) in junc_seams {
            let (s0, v0) = entries[0];
            let p = seams[s0].verts[v0];
            let ext_inc = all_ext_map.get(&pk);

            // Determine displacement vector: strictly in-plane on flat exterior faces,
            // or full 3D wave on strictly interior triple-junction vertices.
            let mut disp = noise.junction_wave(p + origin) * junc_amp;
            if let Some(inc) = ext_inc {
                // Only move exterior junctions lying on a strictly coplanar exterior face (flat box/pane).
                let mut ref_n: Option<DVec3> = None;
                let mut coplanar = true;
                for &(ci, ti, _) in inc {
                    let tp = cells[ci].ext_tris[ti].pos;
                    let Some(gn) = (tp[1] - tp[0]).cross(tp[2] - tp[0]).try_normalize() else {
                        coplanar = false;
                        break;
                    };
                    if let Some(rn) = ref_n {
                        if rn.dot(gn) < 0.9999 {
                            coplanar = false;
                            break;
                        }
                    } else {
                        ref_n = Some(gn);
                    }
                }
                let Some(n_ext) = ref_n.filter(|_| coplanar) else {
                    continue;
                };
                disp -= n_ext * disp.dot(n_ext);
            }

            // Compute local altitude clearance across all incident seam & exterior triangles.
            let mut min_alt = f64::INFINITY;
            for &(si, vi) in &entries {
                let seam = &seams[si];
                for &ti in &seam_v_tris[si][vi] {
                    let [a, b, c] = seam.tris[ti];
                    let (o1, o2) = if a == vi {
                        (seam.verts[b], seam.verts[c])
                    } else if b == vi {
                        (seam.verts[c], seam.verts[a])
                    } else {
                        (seam.verts[a], seam.verts[b])
                    };
                    min_alt = min_alt.min(point_segment_dist2(p, o1, o2).sqrt());
                }
            }
            if let Some(inc) = ext_inc {
                for &(ci, ti, corner) in inc {
                    let tp = cells[ci].ext_tris[ti].pos;
                    let (o1, o2) = (tp[(corner + 1) % 3], tp[(corner + 2) % 3]);
                    min_alt = min_alt.min(point_segment_dist2(p, o1, o2).sqrt());
                }
            } else {
                // Strictly interior junction: also stay strictly clear of exterior walls of touching cells.
                let mut touched_cells = BTreeSet::new();
                for &(si, _) in &entries {
                    touched_cells.insert(seams[si].i);
                    touched_cells.insert(seams[si].j);
                }
                for ci in touched_cells {
                    let boxes: Vec<&TriBox> = pre_ext_boxes[ci].iter().collect();
                    let d_ext = min_dist_to_tris(p, &boxes, junc_amp * 3.0);
                    min_alt = min_alt.min(d_ext);
                }
            }
            if !min_alt.is_finite() || min_alt <= 1e-6 {
                continue;
            }
            let dlen = disp.length();
            if dlen <= 1e-7 {
                continue;
            }
            let max_step = 0.32 * min_alt;
            if dlen > max_step {
                disp *= max_step / dlen;
            }

            let mut accepted = None;
            for _ in 0..4 {
                let cand = p + disp;
                let mut ok = true;
                for &(si, vi) in &entries {
                    let seam = &seams[si];
                    for &ti in &seam_v_tris[si][vi] {
                        let [a, b, c] = seam.tris[ti];
                        let old_a = seam.proj_area(a, b, c);
                        let mut pts = [seam.verts[a], seam.verts[b], seam.verts[c]];
                        if a == vi {
                            pts[0] = cand;
                        } else if b == vi {
                            pts[1] = cand;
                        } else {
                            pts[2] = cand;
                        }
                        let new_a = (pts[1] - pts[0]).cross(pts[2] - pts[0]).dot(seam.normal);
                        if new_a <= min_area_tol || new_a < old_a * 0.40 {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if ok && let Some(inc) = ext_inc {
                    for &(ci, ti, corner) in inc {
                        let old_tp = cells[ci].ext_tris[ti].pos;
                        let old_cross = (old_tp[1] - old_tp[0]).cross(old_tp[2] - old_tp[0]);
                        let old_len = old_cross.length();
                        let mut new_tp = old_tp;
                        new_tp[corner] = cand;
                        let new_cross = (new_tp[1] - new_tp[0]).cross(new_tp[2] - new_tp[0]);
                        let new_len = new_cross.length();
                        if new_len <= min_area_tol
                            || new_len < old_len * 0.40
                            || old_cross.dot(new_cross) < old_len * new_len * 0.96
                        {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    accepted = Some(cand);
                    break;
                }
                disp *= 0.5;
            }
            if let Some(cand) = accepted {
                for &(si, vi) in &entries {
                    seams[si].verts[vi] = cand;
                    seams_touched[si] = true;
                }
                if let Some(inc) = ext_inc {
                    for &(ci, ti, corner) in inc {
                        cells[ci].ext_tris[ti].pos[corner] = cand;
                    }
                }
            }
        }
        for (si, seam) in seams.iter_mut().enumerate() {
            if seams_touched[si] {
                let boundary = seam.boundary_directed_edges();
                seam.smooth_interior_verts(&boundary, span);
            }
        }
    }

    // Snapshot post-Step-E1 obstacle AABBs right before Step E2 interior displacement so
    // clearance queries see exact post-slide exterior and seam positions.
    let ext_obs: Vec<Vec<TriBox>> = cells
        .iter()
        .map(|c| c.ext_tris.iter().map(|t| TriBox::new(t.pos)).collect())
        .collect();
    let mut seam_obs: Vec<BTreeMap<usize, Vec<TriBox>>> =
        (0..n_sites).map(|_| BTreeMap::new()).collect();
    for seam in &seams {
        let boxes: Vec<TriBox> = seam
            .tris
            .iter()
            .map(|&[a, b, c]| TriBox::new([seam.verts[a], seam.verts[b], seam.verts[c]]))
            .collect();
        seam_obs[seam.i].insert(seam.j, boxes.clone());
        seam_obs[seam.j].insert(seam.i, boxes);
    }
    for (ci, cell) in cells.iter().enumerate() {
        for (&nb, tris) in &cell.seam_tris {
            seam_obs[ci].insert(nb, tris.iter().map(|&t| TriBox::new(t)).collect());
        }
    }

    // Step E2 & F: High-frequency interior relief with symmetric both-cell clearance guarantee,
    // crease-aware normals, and seam-aligned triplanar UVs.
    let mut emitted: Vec<Vec<InteriorTri>> = (0..n_sites).map(|_| Vec::new()).collect();
    let search_pad = DVec3::splat(noise.amplitude * 2.8 + noise.detail);
    let taper_w = (noise.amplitude * 1.15).max(noise.detail * 1.1);
    // Smooth interior normals across up to 60 deg (eliminates triangular origami faceting)
    // while keeping extreme >60 deg fractured overhangs crisp; seam boundaries stay hard-creased.
    let crease_cos = 0.50;

    for seam in &mut seams {

        let boundary = seam.boundary_directed_edges();
        let mut is_boundary = vec![false; seam.verts.len()];
        let mut bsegs = Vec::with_capacity(boundary.len());
        for &(u, v) in &boundary {
            is_boundary[u] = true;
            is_boundary[v] = true;
            bsegs.push((seam.verts[u], seam.verts[v]));
        }

        // Compute seam AABB to pre-filter obstacle triangles for fast clearance queries.
        let mut s_lo = DVec3::splat(f64::INFINITY);
        let mut s_hi = -s_lo;
        for &p in &seam.verts {
            s_lo = s_lo.min(p);
            s_hi = s_hi.max(p);
        }
        let q_lo = s_lo - search_pad;
        let q_hi = s_hi + search_pad;
        fn filter_boxes<'a>(src: &'a [TriBox], q_lo: DVec3, q_hi: DVec3) -> Vec<&'a TriBox> {
            src.iter()
                .filter(|b| {
                    b.hi.x >= q_lo.x
                        && b.lo.x <= q_hi.x
                        && b.hi.y >= q_lo.y
                        && b.lo.y <= q_hi.y
                        && b.hi.z >= q_lo.z
                        && b.lo.z <= q_hi.z
                })
                .collect()
        }
        let obs_i_ext = filter_boxes(&ext_obs[seam.i], q_lo, q_hi);
        let obs_j_ext = filter_boxes(&ext_obs[seam.j], q_lo, q_hi);
        let obs_i_seam: Vec<&TriBox> = seam_obs[seam.i]
            .iter()
            .filter(|&(&nb, _)| nb != seam.j)
            .flat_map(|(_, v)| filter_boxes(v, q_lo, q_hi))
            .collect();
        let obs_j_seam: Vec<&TriBox> = seam_obs[seam.j]
            .iter()
            .filter(|&(&nb, _)| nb != seam.i)
            .flat_map(|(_, v)| filter_boxes(v, q_lo, q_hi))
            .collect();

        // Step E: High-frequency relief displacement along constant canonical seam normal.
        for v in 0..seam.verts.len() {
            if is_boundary[v] {
                continue;
            }
            let p = seam.verts[v];
            let mut d_edge2 = f64::INFINITY;
            for &(a, b) in &bsegs {
                d_edge2 = d_edge2.min(point_segment_dist2(p, a, b));
            }
            let d_edge = d_edge2.sqrt();
            let u = (d_edge / taper_w).clamp(0.0, 1.0);
            let edge_mask = (u * std::f64::consts::FRAC_PI_2).sin();
            if edge_mask <= 1e-6 {
                continue;
            }
            let raw = noise.relief_value(p + origin, seam.i, seam.j);
            let mut h = raw * noise.amplitude * edge_mask;
            let abs_h = h.abs();
            if abs_h > 0.0 {
                // Vertex belongs to BOTH cell_i and cell_j, so clamp against non-this-seam
                // triangles of BOTH cells (handles acute/obtuse dihedral corners symmetrically).
                let max_ext = abs_h / 0.65;
                let max_oth = abs_h / 0.38;
                let d_ext = min_dist_to_tris(p, &obs_i_ext, max_ext)
                    .min(min_dist_to_tris(p, &obs_j_ext, max_ext));
                let d_oth = min_dist_to_tris(p, &obs_i_seam, max_oth)
                    .min(min_dist_to_tris(p, &obs_j_seam, max_oth));
                let cap = (0.65 * d_ext).min(0.38 * d_oth);
                h = h.clamp(-cap, cap);
            }
            seam.verts[v] = p + seam.normal * h;
        }

        // Step F: Crease-aware normals & seam-aligned triplanar UVs.
        let mut tri_n = Vec::with_capacity(seam.tris.len());
        let mut tri_area = Vec::with_capacity(seam.tris.len());
        let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); seam.verts.len()];
        for (ti, &[a, b, c]) in seam.tris.iter().enumerate() {
            let cross = (seam.verts[b] - seam.verts[a]).cross(seam.verts[c] - seam.verts[a]);
            let len = cross.length();
            let n = if len > 1e-20 { cross / len } else { seam.normal };
            tri_n.push(n);
            tri_area.push(len * 0.5);
            v_tris[a].push(ti);
            v_tris[b].push(ti);
            v_tris[c].push(ti);
        }

        let axis = seam.normal; // i < j, so canonical across both sides!
        let u_axis = axis.any_orthonormal_vector();
        let v_axis = axis.cross(u_axis);

        for (ti, &[a, b, c]) in seam.tris.iter().enumerate() {
            let gn = tri_n[ti];
            let corner_n = |v: usize| -> DVec3 {
                let mut acc = DVec3::ZERO;
                for &t2 in &v_tris[v] {
                    if tri_n[t2].dot(gn) >= crease_cos {
                        acc += tri_n[t2] * tri_area[t2];
                    }
                }
                acc.try_normalize().unwrap_or(gn)
            };
            let normals_i = [corner_n(a), corner_n(b), corner_n(c)];
            let normals_j = [-normals_i[0], -normals_i[2], -normals_i[1]];

            // Seam-aligned triplanar UV chart: single continuous chart up to 55° slope,
            // steep cliff chart above 55° so stretch is strictly <= sqrt(3) everywhere.
            let (bu, bv) = if gn.dot(axis).abs() >= 0.577 {
                (u_axis, v_axis)
            } else if gn.dot(u_axis).abs() >= gn.dot(v_axis).abs() {
                (v_axis, axis)
            } else {
                (u_axis, axis)
            };
            let uv_of = |p: DVec3| -> [f32; 2] {
                let w = p + origin;
                [w.dot(bu) as f32, w.dot(bv) as f32]
            };
            let pos_i = [seam.verts[a], seam.verts[b], seam.verts[c]];
            let uvs_i = [uv_of(pos_i[0]), uv_of(pos_i[1]), uv_of(pos_i[2])];
            let bmask_i = [is_boundary[a], is_boundary[b], is_boundary[c]];
            emitted[seam.i].push(InteriorTri {
                pos: pos_i,
                normals: normals_i,
                uvs: uvs_i,
                neighbour: seam.j,
                boundary_mask: bmask_i,
            });
            emitted[seam.j].push(InteriorTri {
                pos: [pos_i[0], pos_i[2], pos_i[1]],
                normals: normals_j,
                uvs: [uvs_i[0], uvs_i[2], uvs_i[1]],
                neighbour: seam.i,
                boundary_mask: [bmask_i[0], bmask_i[2], bmask_i[1]],
            });
        }
    }

    // Any unmatched seam triangles (should be rare/empty) still get emitted with local geometric normals.
    for i in 0..n_sites {
        for (nb, tris) in std::mem::take(&mut cells[i].seam_tris) {
            let plane_n = if nb < n_sites {
                (sites[nb] - sites[i]).normalize()
            } else {
                DVec3::Y
            };
            let axis = if nb < i { -plane_n } else { plane_n };
            let u_axis = axis.any_orthonormal_vector();
            let v_axis = axis.cross(u_axis);
            for tri in tris {
                let gn = (tri[1] - tri[0])
                    .cross(tri[2] - tri[0])
                    .try_normalize()
                    .unwrap_or(plane_n);
                let (bu, bv) = if gn.dot(axis).abs() >= 0.577 {
                    (u_axis, v_axis)
                } else if gn.dot(u_axis).abs() >= gn.dot(v_axis).abs() {
                    (v_axis, axis)
                } else {
                    (u_axis, axis)
                };
                let uv_of = |p: DVec3| -> [f32; 2] {
                    let w = p + origin;
                    [w.dot(bu) as f32, w.dot(bv) as f32]
                };
                emitted[i].push(InteriorTri {
                    pos: tri,
                    normals: [gn, gn, gn],
                    uvs: [uv_of(tri[0]), uv_of(tri[1]), uv_of(tri[2])],
                    neighbour: nb,
                    boundary_mask: [true, true, true],
                });
            }
        }
    }

    emitted
}
