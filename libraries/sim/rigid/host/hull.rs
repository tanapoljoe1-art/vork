//! Bake a point cloud into outward-facing triangles.
use anyhow::{Result, ensure};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

fn outward(points: &[DVec3], mut face: [usize; 3], inside: DVec3) -> [usize; 3] {
    let [a, b, c] = face.map(|i| points[i]);
    if (b - a).cross(c - a).dot(inside - a) > 0.0 {
        face.swap(1, 2);
    }
    face
}

struct Facet {
    vertices: [usize; 3],
    normal: DVec3,
    outside: Vec<usize>,
}

impl Facet {
    fn distance(&self, points: &[DVec3], vertex: usize) -> f64 {
        self.normal.dot(points[vertex] - points[self.vertices[0]])
    }

    fn edges(&self) -> [(usize, usize); 3] {
        let [a, b, c] = self.vertices;
        [(a, b), (b, c), (c, a)]
    }
}

const COLLISION_VERTICES: usize = 128;

/// Cook the exact boundary first so interior, coplanar, and collinear points
/// never enter the collision hull or consume its vertex budget. Canonical order
/// and relative coordinates make the cook independent of authored vertex order
/// and the location of the render pivot.
pub(super) fn cook(mut points: Vec<DVec3>) -> Result<(Vec<DVec3>, Vec<[usize; 3]>, bool)> {
    ensure_finite(&points)?;
    points.sort_unstable_by(|a, b| {
        a.x.partial_cmp(&b.x).unwrap()
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
            .then_with(|| a.z.partial_cmp(&b.z).unwrap())
    });
    points.dedup();
    let origin = points[0];
    let relative: Vec<_> = points.iter().map(|p| *p - origin).collect();
    let triangles = triangulate(&relative)?;
    let (vertices, triangles) = extreme_hull(&relative, &triangles)?;
    if vertices.len() <= COLLISION_VERTICES {
        return Ok((vertices.into_iter().map(|i| points[i]).collect(), triangles, false));
    }

    let boundary: Vec<_> = vertices.iter().map(|&i| relative[i]).collect();
    let selected = reduce_boundary(&boundary, &triangles)?;
    let retained: Vec<_> = selected.iter().map(|&i| boundary[i]).collect();
    let triangles = triangulate(&retained)?;
    let (kept, triangles) = extreme_hull(&retained, &triangles)?;
    Ok((kept.into_iter().map(|i| points[vertices[selected[i]]]).collect(), triangles, true))
}

/// Discard interior, face-coplanar, and edge-collinear points by extracting
/// merged convex faces and re-triangulating each face with positive-area ears.
fn extreme_hull(
    points: &[DVec3],
    triangles: &[[usize; 3]],
) -> Result<(Vec<usize>, Vec<[usize; 3]>)> {
    let cleaned = features(points, triangles)?;
    let mut kept = vec![false; points.len()];
    for &vertex in cleaned.faces.iter().flatten() {
        kept[vertex] = true;
    }
    let vertices: Vec<_> = (0..points.len()).filter(|&i| kept[i]).collect();
    let mut remap = vec![0; points.len()];
    for (new_index, &old_index) in vertices.iter().enumerate() {
        remap[old_index] = new_index;
    }
    let mut remapped = Vec::new();
    for face in &cleaned.faces {
        triangulate_polygon(points, face, &remap, &mut remapped)?;
    }
    Ok((vertices, remapped))
}

/// Triangulate a convex planar polygon into well-conditioned positive-area
/// triangles by repeatedly clipping the ear that maximizes the smaller of the
/// ear area and remaining polygon area. This avoids sliver diagonals across
/// nearly collinear boundary vertices.
fn triangulate_polygon(
    points: &[DVec3],
    face: &[usize],
    remap: &[usize],
    out: &mut Vec<[usize; 3]>,
) -> Result<()> {
    let normal = face_normal(points, face)?;
    let mut ring = face.to_vec();
    while ring.len() > 3 {
        let len = ring.len();
        let mut best: Option<(usize, f64)> = None;
        for i in 0..len {
            let prev = ring[(i + len - 1) % len];
            let curr = ring[i];
            let next = ring[(i + 1) % len];
            let cross = (points[curr] - points[prev]).cross(points[next] - points[prev]);
            let ear_area = cross.dot(normal);
            if !(ear_area > 0.0 && cross.normalize().is_finite()) {
                continue;
            }
            let mut rest = Vec::with_capacity(len - 1);
            rest.extend_from_slice(&ring[..i]);
            rest.extend_from_slice(&ring[i + 1..]);
            let rest_area = polygon_area_vector(points, &rest);
            let rest_proj = rest_area.dot(normal);
            if !(rest_proj > 0.0 && rest_area.normalize().is_finite()) {
                continue;
            }
            let score = ear_area.min(rest_proj);
            if best.is_none_or(|(_, best_score)| score > best_score) {
                best = Some((i, score));
            }
        }
        let (ear, _) = best.ok_or_else(|| anyhow::anyhow!("degenerate hull face"))?;
        let prev = ring[(ear + len - 1) % len];
        let curr = ring[ear];
        let next = ring[(ear + 1) % len];
        out.push([remap[prev], remap[curr], remap[next]]);
        ring.remove(ear);
    }
    let _ = face_normal(points, &ring)?;
    out.push([remap[ring[0]], remap[ring[1]], remap[ring[2]]]);
    Ok(())
}

/// Reduce a dense convex boundary to at most `COLLISION_VERTICES` while
/// preserving rotational and inversion symmetry.
///
/// 1. If the hull contains large planar polygon rings (cylinders, cones,
///    frustums, coins, circular plates), uniformly subsample each ring using an
///    exact divisor stride when possible and align parallel rings by azimuth so
///    circular chords stay identical around the circumference.
/// 2. Otherwise, normalize in a centroid-centered frame and apply farthest-point
///    sampling with antipodal pairing so symmetric 3D clouds stay symmetric.
fn reduce_boundary(points: &[DVec3], triangles: &[[usize; 3]]) -> Result<Vec<usize>> {
    if let Some(selected) = reduce_planar_rings(points, triangles)? {
        return Ok(selected);
    }
    let [a, b, c, d] = seed_tetrahedron(points)?;
    let x = (points[b] - points[a]).normalize();
    let z = x.cross(points[c] - points[a]).normalize();
    let y = z.cross(x);
    let mut selected = BTreeSet::new();
    let mut mins = [0.0; 3];
    let mut maxs = [0.0; 3];
    for (i, axis) in [x, y, z].into_iter().enumerate() {
        let low = extremum(points, |p| -p.dot(axis));
        let high = extremum(points, |p| p.dot(axis));
        selected.extend([low, high]);
        mins[i] = points[low].dot(axis);
        maxs[i] = points[high].dot(axis);
    }
    if selected.len() < 4 || seed_tetrahedron(
        &selected.iter().map(|&i| points[i]).collect::<Vec<_>>()
    ).is_err() {
        selected.extend([a, b, c, d]);
    }
    let center = DVec3::from_array(std::array::from_fn(|i| 0.5 * (mins[i] + maxs[i])));
    let extents = DVec3::from_array(std::array::from_fn(|i| (maxs[i] - mins[i]).max(1e-30)));
    let normalized: Vec<_> = points.iter()
        .map(|p| (DVec3::new(p.dot(x), p.dot(y), p.dot(z)) - center) / extents)
        .collect();
    let mut distances = vec![f64::INFINITY; points.len()];
    let update = |distances: &mut [f64], index: usize| {
        for (distance, p) in distances.iter_mut().zip(&normalized) {
            *distance = distance.min((*p - normalized[index]).length_squared());
        }
        distances[index] = -1.0;
    };
    for &i in &selected {
        update(&mut distances, i);
    }
    while selected.len() < COLLISION_VERTICES {
        let i = (0..points.len())
            .max_by(|&i, &j| distances[i].total_cmp(&distances[j]).then_with(|| j.cmp(&i)))
            .unwrap();
        selected.insert(i);
        update(&mut distances, i);
        if selected.len() < COLLISION_VERTICES {
            // Pair exact antipodal counterparts to preserve central symmetry.
            let target = -normalized[i];
            if let Some((partner, _)) = normalized.iter().enumerate()
                .filter(|&(j, _)| distances[j] >= 0.0)
                .map(|(j, p)| (j, (*p - target).length_squared()))
                .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
                .filter(|&(_, d2)| d2 < 1e-12)
            {
                selected.insert(partner);
                update(&mut distances, partner);
            }
        }
    }
    Ok(selected.into_iter().collect())
}

/// Uniformly subsample large planar polygon faces (such as cylinder/frustum
/// caps and circular plates) so rotational symmetry and equal chord lengths are
/// preserved under vertex reduction.
fn reduce_planar_rings(points: &[DVec3], triangles: &[[usize; 3]]) -> Result<Option<Vec<usize>>> {
    let Ok(hull_features) = features(points, triangles) else {
        return Ok(None);
    };
    const MIN_RING: usize = 12;
    let rings: Vec<&Vec<usize>> = hull_features.faces.iter()
        .filter(|face| face.len() >= MIN_RING)
        .collect();
    if rings.is_empty() {
        return Ok(None);
    }
    let mut in_ring = vec![false; points.len()];
    for ring in &rings {
        for &v in *ring {
            in_ring[v] = true;
        }
    }
    let others: Vec<usize> = (0..points.len()).filter(|&i| !in_ring[i]).collect();
    let ring_budget = COLLISION_VERTICES.saturating_sub(others.len());
    if ring_budget < 3 * rings.len() {
        return Ok(None);
    }
    let ring_total: usize = rings.iter().map(|r| r.len()).sum();
    if ring_total <= ring_budget {
        return Ok(None);
    }
    // Reference ring for aligning parallel rings (e.g., top & bottom cylinder caps)
    // so their vertices stay in exact phase around the shared symmetry axis.
    let mut ref_axis: Option<(DVec3, DVec3)> = None;
    let mut selected = BTreeSet::new();
    for &v in &others {
        selected.insert(v);
    }
    for ring in &rings {
        let m = ring.len();
        let share = ((m * ring_budget) / ring_total).max(3).min(m);
        let normal = match face_normal(points, ring) {
            Ok(n) => n,
            Err(_) => return Ok(None),
        };
        let centre = ring.iter().map(|&v| points[v]).sum::<DVec3>() / (m as f64);
        // Canonical start index: align with any previously seen parallel ring,
        // otherwise pick the lexicographically earliest vertex in the ring.
        let start = if let Some((axis, dir)) = ref_axis
            && axis.dot(normal).abs() > 1.0 - 1e-6
        {
            (0..m)
                .max_by(|&i, &j| {
                    let di = (points[ring[i]] - centre).normalize_or_zero().dot(dir);
                    let dj = (points[ring[j]] - centre).normalize_or_zero().dot(dir);
                    di.total_cmp(&dj).then_with(|| ring[j].cmp(&ring[i]))
                })
                .unwrap()
        } else {
            let best = (0..m).min_by_key(|&i| ring[i]).unwrap();
            let dir = (points[ring[best]] - centre).normalize_or_zero();
            if ref_axis.is_none() && dir.length_squared() > 0.5 {
                ref_axis = Some((normal, dir));
            }
            best
        };
        // Prefer an exact integer divisor stride so every kept chord is identical.
        let min_stride = m.div_ceil(share);
        let exact_stride = (min_stride..=m / 3).find(|&s| m % s == 0);
        if let Some(stride) = exact_stride {
            let count = m / stride;
            for k in 0..count {
                selected.insert(ring[(start + k * stride) % m]);
            }
        } else {
            for k in 0..share {
                selected.insert(ring[(start + (k * m) / share) % m]);
            }
        }
    }
    if selected.len() > COLLISION_VERTICES || selected.len() < 4 {
        return Ok(None);
    }
    let retained: Vec<DVec3> = selected.iter().map(|&i| points[i]).collect();
    if seed_tetrahedron(&retained).is_err() {
        return Ok(None);
    }
    Ok(Some(selected.into_iter().collect()))
}

fn ensure_finite(points: &[DVec3]) -> Result<()> {
    ensure!(
        points.len() >= 4 && points.iter().all(|p| p.is_finite()),
        "give the hull at least four finite points"
    );
    Ok(())
}

fn extremum(points: &[DVec3], score: impl Fn(DVec3) -> f64) -> usize {
    points.iter().copied().enumerate()
        .map(|(i, p)| (i, score(p)))
        .max_by(|(i, a), (j, b)| a.total_cmp(b).then_with(|| j.cmp(i)))
        .unwrap().0
}

fn seed_tetrahedron(points: &[DVec3]) -> Result<[usize; 4]> {
    let a = 0;
    let b = extremum(points, |p| (p - points[a]).length_squared());
    let line = points[b] - points[a];
    let c = extremum(points, |p| line.cross(p - points[a]).length_squared());
    let normal = line.cross(points[c] - points[a]).normalize_or_zero();
    let d = extremum(points, |p| normal.dot(p - points[a]).abs());
    ensure!(
        normal.dot(points[d] - points[a]).abs() > 64.0 * f64::EPSILON * line.length(),
        "give the hull non-coplanar points"
    );
    Ok([a, b, c, d])
}

pub(super) fn triangulate(points: &[DVec3]) -> Result<Vec<[usize; 3]>> {
    ensure_finite(points)?;
    let [a, b, c, d] = seed_tetrahedron(points)?;
    let line = points[b] - points[a];
    let tolerance = 64.0 * f64::EPSILON * line.length();
    let inside = points[a] + (line + (points[c] - points[a]) + (points[d] - points[a])) / 4.0;
    let mut faces = BTreeMap::<usize, Facet>::new();
    let mut adjacent = BTreeMap::new();
    let mut pending = Vec::new();
    let mut next_id = 0;
    let mut vertices = [[a, b, c], [a, c, d], [a, d, b], [b, d, c]]
        .map(|face| outward(points, face, inside))
        .to_vec();
    let mut candidates: Vec<_> = (0..points.len())
        .filter(|i| ![a, b, c, d].contains(i))
        .collect();
    loop {
        // Partition the conflict set. Interior points leave the cook here.
        for triangle in vertices.drain(..) {
            let [p, q, r] = triangle.map(|i| points[i]);
            let mut face = Facet {
                vertices: triangle,
                normal: (q - p).cross(r - p).normalize(),
                outside: Vec::new(),
            };
            ensure!(face.normal.is_finite(), "degenerate hull triangle");
            candidates.retain(|&i| {
                if face.distance(points, i) > tolerance {
                    face.outside.push(i);
                    false
                } else {
                    true
                }
            });
            if !face.outside.is_empty() {
                pending.push(next_id);
            }
            for edge in face.edges() {
                ensure!(
                    adjacent.insert(edge, next_id).is_none(),
                    "duplicate hull half-edge"
                );
            }
            faces.insert(next_id, face);
            next_id += 1;
        }
        candidates.clear();
        let seed = loop {
            let Some(id) = pending.pop() else {
                return Ok(faces.into_values().map(|f| f.vertices).collect());
            };
            if faces.contains_key(&id) {
                break id;
            }
        };
        let face = &faces[&seed];
        let eye = *face
            .outside
            .iter()
            .max_by(|&&i, &&j| {
                face.distance(points, i)
                    .total_cmp(&face.distance(points, j))
            })
            .unwrap();
        let mut visible = BTreeSet::from([seed]);
        let mut stack = vec![seed];
        while let Some(id) = stack.pop() {
            for (i, j) in faces[&id].edges() {
                let neighbour = adjacent[&(j, i)];
                if !visible.contains(&neighbour) {
                    let cross = (points[j] - points[i]).cross(points[eye] - points[i]);
                    if faces[&neighbour].distance(points, eye) > 0.0
                        || cross.dot(inside - points[i]) >= 0.0
                        || !cross.normalize().is_finite()
                    {
                        visible.insert(neighbour);
                        stack.push(neighbour);
                    }
                }
            }
        }
        for &id in &visible {
            for (i, j) in faces[&id].edges() {
                if !visible.contains(&adjacent[&(j, i)]) {
                    vertices.push([i, j, eye]);
                }
            }
        }
        for id in visible {
            let face = faces.remove(&id).unwrap();
            for edge in face.edges() {
                adjacent.remove(&edge);
            }
            candidates.extend(face.outside.into_iter().filter(|&i| i != eye));
        }
    }
}

/// Most edges of one collision hull. The convex-axis search counts a pair's
/// candidates, including every pair of edges, in 32 bits; with at most 2^15
/// edges per hull that count and its lane stride stay below 2^31.
pub(super) const EDGES: usize = 1 << 15;

fn coplanar(a: DVec3, b: DVec3) -> bool {
    (a - b).length() <= 1e-10
}

fn check_edge_count(count: usize) -> Result<()> {
    ensure!(
        count <= EDGES,
        "convex hull has {} edges; give at most {EDGES} (about {} points on a smooth hull) so collision search can count edge pairs",
        count,
        EDGES / 3 + 2
    );
    Ok(())
}

/// Outward polygon loops for clipping, and physical edges for SAT. Feature
/// numbers are positions in these arrays and survive every pose update.
pub(super) struct Features {
    pub faces: Vec<Vec<usize>>,
    pub edges: Vec<Edge>,
}

#[derive(Debug, PartialEq)]
pub(super) struct Edge {
    pub vertices: [usize; 2],
    pub faces: [usize; 2],
}

fn polygon_area_vector(points: &[DVec3], face: &[usize]) -> DVec3 {
    let a = points[face[0]];
    face.windows(2)
        .skip(1)
        .map(|edge| (points[edge[0]] - a).cross(points[edge[1]] - a))
        .fold(DVec3::ZERO, |sum, cross| sum + cross)
}

/// Area-weighted outward unit normal of a planar face polygon.
/// Summing fan cross products from `face[0]` stays well-conditioned even when
/// consecutive edges are collinear or meet at a shallow angle, and refuses
/// degenerate faces before they can enter GPU buffers.
pub(super) fn face_normal(points: &[DVec3], face: &[usize]) -> Result<DVec3> {
    ensure!(face.len() >= 3, "degenerate hull face");
    let area = polygon_area_vector(points, face);
    ensure!(area.is_finite() && area.length_squared() > 0.0, "degenerate hull face");
    let normal = area.normalize();
    ensure!(normal.is_finite(), "degenerate hull face");
    Ok(normal)
}

fn trace_boundary(
    id: usize,
    component: &[usize],
    triangles: &[[usize; 3]],
    adjacent: &BTreeMap<(usize, usize), usize>,
    face_of: &[usize],
) -> Result<Vec<(usize, usize)>> {
    let mut boundary = BTreeMap::new();
    for &face in component {
        let [a, b, c] = triangles[face];
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let neighbour = face_of[adjacent[&(to, from)]];
            if neighbour != id {
                ensure!(
                    boundary.insert(from, (to, neighbour)).is_none(),
                    "branched hull face"
                );
            }
        }
    }
    let mut vertex = *boundary
        .keys()
        .next()
        .ok_or_else(|| anyhow::anyhow!("empty hull face"))?;
    let mut loop_edges = Vec::with_capacity(boundary.len());
    while let Some((next, neighbour)) = boundary.remove(&vertex) {
        loop_edges.push((vertex, neighbour));
        vertex = next;
    }
    ensure!(
        boundary.is_empty() && vertex == loop_edges[0].0 && loop_edges.len() >= 3,
        "open hull face"
    );
    Ok(loop_edges)
}

pub(super) fn features(points: &[DVec3], triangles: &[[usize; 3]]) -> Result<Features> {
    let mut adjacent = BTreeMap::<(usize, usize), usize>::new();
    let mut normals = Vec::with_capacity(triangles.len());
    for (face, &[a, b, c]) in triangles.iter().enumerate() {
        let n = (points[b] - points[a]).cross(points[c] - points[a]);
        ensure!(n.length_squared() > 0., "degenerate hull triangle");
        let unit = n.normalize();
        ensure!(unit.is_finite(), "degenerate hull triangle");
        normals.push(unit);
        for edge in [(a, b), (b, c), (c, a)] {
            ensure!(
                adjacent.insert(edge, face).is_none(),
                "duplicate hull half-edge"
            );
        }
    }
    let mut face_of = vec![usize::MAX; triangles.len()];
    let mut components = Vec::new();
    for root in 0..triangles.len() {
        if face_of[root] != usize::MAX {
            continue;
        }
        let id = components.len();
        let mut stack = vec![root];
        let mut component = Vec::new();
        face_of[root] = id;
        while let Some(face) = stack.pop() {
            component.push(face);
            let [a, b, c] = triangles[face];
            for (from, to) in [(a, b), (b, c), (c, a)] {
                let other = *adjacent
                    .get(&(to, from))
                    .ok_or_else(|| anyhow::anyhow!("open hull edge"))?;
                if face_of[other] == usize::MAX && coplanar(normals[face], normals[other]) {
                    face_of[other] = id;
                    stack.push(other);
                }
            }
        }
        components.push(component);
    }
    // Absorb degenerate sliver faces that share consecutive edges with a single
    // neighbour and would collapse below three corners when those edges merge.
    loop {
        let active = components.iter().filter(|c| !c.is_empty()).count();
        if active <= 2 {
            break;
        }
        let mut merged = false;
        for id in 0..components.len() {
            if components[id].is_empty() {
                continue;
            }
            let Ok(loop_edges) = trace_boundary(id, &components[id], triangles, &adjacent, &face_of) else {
                continue;
            };
            let n = loop_edges.len();
            let corners = (0..n)
                .filter(|&i| loop_edges[(i + n - 1) % n].1 != loop_edges[i].1)
                .count();
            if corners < 3 {
                let target = (0..n)
                    .find(|&i| loop_edges[(i + n - 1) % n].1 == loop_edges[i].1)
                    .map(|i| loop_edges[i].1)
                    .unwrap_or(loop_edges[0].1);
                let absorbed = std::mem::take(&mut components[id]);
                for &t in &absorbed {
                    face_of[t] = target;
                }
                components[target].extend(absorbed);
                merged = true;
                break;
            }
        }
        if !merged {
            break;
        }
    }
    let active = components.iter().filter(|c| !c.is_empty()).count();
    let mut faces = Vec::with_capacity(active);
    for (id, component) in components.iter().enumerate() {
        if component.is_empty() {
            continue;
        }
        let loop_edges = trace_boundary(id, component, triangles, &adjacent, &face_of)?;
        // Drop collinear vertices along an edge shared with a single adjacent
        // face; on a closed 3D hull, two non-coplanar planes meet in one line.
        // Keep all three vertices of a two-sided mesh triangle (2 faces total).
        let mut polygon: Vec<usize> = if active > 2 {
            let n = loop_edges.len();
            (0..n)
                .filter(|&i| loop_edges[(i + n - 1) % n].1 != loop_edges[i].1)
                .map(|i| loop_edges[i].0)
                .collect()
        } else {
            loop_edges.into_iter().map(|(v, _)| v).collect()
        };
        ensure!(polygon.len() >= 3, "degenerate hull face");
        let min_pos = polygon
            .iter()
            .enumerate()
            .min_by_key(|&(_, v)| v)
            .unwrap()
            .0;
        polygon.rotate_left(min_pos);
        let _ = face_normal(points, &polygon)?;
        faces.push(polygon);
    }
    faces.sort();
    let mut incidence = BTreeMap::<[usize; 2], [Option<usize>; 2]>::new();
    for (id, face) in faces.iter().enumerate() {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            let incident = incidence.entry([a.min(b), a.max(b)]).or_default();
            ensure!(
                incident[usize::from(a > b)].replace(id).is_none(),
                "duplicate hull face edge"
            );
        }
    }
    let edges: Vec<_> = incidence
        .into_iter()
        .map(|(vertices, adjacent)| {
            let [Some(a), Some(b)] = adjacent else {
                anyhow::bail!("open hull face edge")
            };
            Ok(Edge {
                vertices,
                faces: [a, b],
            })
        })
        .collect::<Result<_>>()?;
    check_edge_count(edges.len())?;
    Ok(Features { faces, edges })
}

#[cfg(test)]
mod feature_tests {
    use super::*;

    #[test]
    fn cook_bounds_dense_collision_hulls_and_preserves_simple_ones() {
        let mut points = vec![DVec3::ZERO; 1_024];
        points.extend([DVec3::X, DVec3::Y, DVec3::Z]);
        let (vertices, triangles, reduced) = cook(points).unwrap();
        assert!(!reduced);
        assert_eq!(vertices, [DVec3::ZERO, DVec3::Z, DVec3::Y, DVec3::X]);
        assert_eq!(features(&vertices, &triangles).unwrap().edges.len(), 6);

        let points: Vec<_> = (0..1_024).map(|i| {
            let z = (i as f64 + 0.5) / 512. - 1.;
            let phase = i as f64 * 2.399963229728653;
            let r = (1. - z * z).sqrt();
            DVec3::new(r * phase.cos(), r * phase.sin(), z)
        }).collect();
        let (vertices, triangles, reduced) = cook(points.clone()).unwrap();
        assert!(reduced);
        assert_eq!(vertices.len(), COLLISION_VERTICES);
        assert_eq!(features(&vertices, &triangles).unwrap().edges.len(), 3 * COLLISION_VERTICES - 6);
        for [a, b, c] in triangles {
            let normal = (vertices[b] - vertices[a]).cross(vertices[c] - vertices[a]).normalize();
            assert!(vertices.iter().all(|p| normal.dot(*p - vertices[a]) < 1e-10));
            assert!(points.iter().all(|p| normal.dot(*p - vertices[a]) < 0.15));
        }
    }

    #[test]
    fn dense_hull_reduction_is_pivot_and_order_independent() {
        // Exact dyadic rationals keep `p - pivot` rounding-free so the test
        // checks exact bitwise invariance to translation and input order.
        let mut points: Vec<_> = (0..192).map(|i| {
            let x = f64::from(i - 96);
            DVec3::new(x / 64.0, (x * x) / 4096.0, 0.0)
        }).collect();
        points.extend([DVec3::Z, DVec3::new(0.25, 0.25, -0.5)]);
        let (reference, triangles, reduced) = cook(points.clone()).unwrap();
        assert!(reduced);
        let pivot = DVec3::new(2.0, -4.0, 8.0);
        points.rotate_left(23);
        points.reverse();
        let (shifted, shifted_triangles, reduced) =
            cook(points.into_iter().map(|p| p - pivot).collect()).unwrap();
        assert!(reduced);
        assert_eq!(reference, shifted.iter().map(|p| *p + pivot).collect::<Vec<_>>());
        assert_eq!(triangles, shifted_triangles);
        let original = super::super::MassProperties::hull(1.0, &reference, &triangles).unwrap();
        let shifted = super::super::MassProperties::hull(1.0, &shifted, &shifted_triangles).unwrap();
        assert!(original.centre.abs_diff_eq(shifted.centre + pivot, 1e-14));
        assert!(original.inertia.abs_diff_eq(shifted.inertia, 1e-14));
    }

    #[test]
    fn dense_thin_hulls_preserve_volume_and_tip() {
        let mut plate: Vec<_> = (0..136).map(|i| {
            let angle = std::f64::consts::TAU * f64::from(i) / 136.0;
            DVec3::new(2.0 + angle.cos(), angle.sin(), 0.0)
        }).collect();
        let apex = DVec3::new(2.999, 0.0, 0.001);
        plate.push(apex);
        let needle: Vec<_> = plate.iter().map(|p| DVec3::new(p.x, p.y * 0.001, p.z)).collect();
        for (points, tip) in [(plate, apex), (needle, apex)] {
            let volume = |vertices: &[DVec3], faces: &[[usize; 3]]| {
                faces.iter().map(|&face| {
                    let [a, b, c] = face.map(|i| vertices[i] - vertices[0]);
                    a.dot(b.cross(c)) / 6.0
                }).sum::<f64>()
            };
            let full = volume(&points, &triangulate(&points).unwrap());
            let (vertices, triangles, reduced) = cook(points).unwrap();
            assert!(reduced);
            assert!(vertices.contains(&tip));
            assert!(volume(&vertices, &triangles) >= 0.95 * full);
            super::super::MassProperties::hull(1.0, &vertices, &triangles).unwrap();
            features(&vertices, &triangles).unwrap();
        }
    }

    #[test]
    fn symmetric_cylinders_keep_exact_rotational_symmetry() {
        // 32-segment (64v) and 64-segment (128v) cylinders stay exact without decimation.
        for segs in [32usize, 64] {
            let mut pts = Vec::new();
            for y in [-0.06, 0.06] {
                for i in 0..segs {
                    let a = std::f64::consts::TAU * i as f64 / segs as f64;
                    pts.push(DVec3::new(0.05 * a.cos(), y, 0.05 * a.sin()));
                }
            }
            let (verts, _, reduced) = cook(pts).unwrap();
            assert!(!reduced, "segs={segs} should not reduce");
            assert_eq!(verts.len(), 2 * segs);
        }
        // 100-segment (200v) and 128-segment (256v) cylinders reduce symmetrically
        // into exact regular prisms with identical chords and aligned caps.
        for (segs, expected_ring) in [(100usize, 50usize), (128, 64)] {
            let mut pts = Vec::new();
            for y in [-0.06, 0.06] {
                for i in 0..segs {
                    let a = std::f64::consts::TAU * i as f64 / segs as f64;
                    pts.push(DVec3::new(0.05 * a.cos(), y, 0.05 * a.sin()));
                }
            }
            let (verts, tris, reduced) = cook(pts).unwrap();
            assert!(reduced);
            assert_eq!(verts.len(), 2 * expected_ring);
            let cooked = features(&verts, &tris).unwrap();
            let caps: Vec<_> = cooked.faces.iter().filter(|f| f.len() == expected_ring).collect();
            assert_eq!(caps.len(), 2, "expected two {expected_ring}-gon caps");
            for cap in &caps {
                let first_len = (verts[cap[1]] - verts[cap[0]]).length();
                for k in 0..cap.len() {
                    let edge_len = (verts[cap[(k + 1) % cap.len()]] - verts[cap[k]]).length();
                    assert!((edge_len - first_len).abs() < 1e-12, "asymmetric chord {edge_len} vs {first_len}");
                }
            }
            // Top and bottom caps are aligned in XZ (zero twist).
            let mut top_xz: Vec<_> = caps[0].iter().map(|&i| (verts[i].x, verts[i].z)).collect();
            let mut bot_xz: Vec<_> = caps[1].iter().map(|&i| (verts[i].x, verts[i].z)).collect();
            top_xz.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            bot_xz.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            for (t, b) in top_xz.iter().zip(&bot_xz) {
                assert!((t.0 - b.0).abs() < 1e-12 && (t.1 - b.1).abs() < 1e-12, "caps twisted: {t:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn cube_features_exclude_triangulation_diagonals() {
        let points: Vec<_> = (0..8)
            .map(|i| DVec3::new((i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64))
            .collect();
        let mut triangles = triangulate(&points).unwrap();
        let cube = features(&points, &triangles).unwrap();
        assert_eq!(cube.faces.len(), 6);
        assert!(cube.faces.iter().all(|face| face.len() == 4));
        assert_eq!(cube.edges.len(), 12);
        for edge in &cube.edges {
            let [i, j] = edge.vertices;
            assert_ne!(edge.faces[0], edge.faces[1]);
            for face in edge.faces {
                assert!(cube.faces[face].contains(&i) && cube.faces[face].contains(&j));
            }
            assert_eq!((points[i] - points[j]).length_squared(), 1.);
        }
        triangles.reverse();
        let reversed = features(&points, &triangles).unwrap();
        assert_eq!(cube.faces, reversed.faces);
        assert_eq!(cube.edges, reversed.edges);
    }

    #[test]
    fn fifty_thousand_points_with_interior_vertices_keep_their_hull() {
        // Unequal radii exercise the conflict graph and horizon updates.
        let mut points = Vec::new();
        for i in 0..500 {
            let z = (i as f64 + 0.5) / 250. - 1.;
            let phase = i as f64 * 2.399963229728653;
            let r = (1. - z * z).sqrt();
            let surface = DVec3::new(2. * r * phase.cos(), r * phase.sin(), 3. * z);
            for k in 1..=100 {
                points.push(surface * (k as f64 / 100.));
            }
        }
        let faces = triangulate(&points).unwrap();
        assert_eq!(faces.len(), 2 * 500 - 4);
        for face in &faces {
            assert!(face.iter().all(|i| i % 100 == 99));
            let [a, b, c] = face.map(|i| points[i]);
            let normal = (b - a).cross(c - a).normalize();
            assert!(
                points
                    .iter()
                    .skip(99)
                    .step_by(100)
                    .all(|&p| normal.dot(p - a) < 1e-10)
            );
        }
        assert_eq!(features(&points, &faces).unwrap().edges.len(), 3 * 500 - 6);
    }

    /// A bipyramid over an n-gon has 3n edges. Past the bound, two such hulls
    /// would overflow the 32-bit edge-pair count of the convex-axis search.
    #[test]
    fn hulls_past_the_edge_bound_are_refused() {
        let bipyramid = |n: usize| {
            let mut points = vec![DVec3::Z, -DVec3::Z];
            points.extend((0..n).map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / n as f64;
                DVec3::new(angle.cos(), angle.sin(), 0.)
            }));
            let triangles: Vec<_> = (0..n)
                .flat_map(|i| {
                    let [a, b] = [2 + i, 2 + (i + 1) % n];
                    [[0, a, b], [1, b, a]]
                })
                .collect();
            features(&points, &triangles)
        };
        assert_eq!(bipyramid(EDGES / 3).unwrap().edges.len(), EDGES / 3 * 3);
        let error = bipyramid(EDGES / 3 + 1)
            .err()
            .expect("hull past the edge bound")
            .to_string();
        assert!(error.contains("32769 edges; give at most 32768"), "{error}");
        // The search's count for two hulls at the bound, with every face.
        let total = 2 * (2 * EDGES / 3) as u64 + (EDGES * EDGES) as u64 + 64;
        assert!(total < 1 << 31);
    }

    #[test]
    fn cook_prunes_collinear_and_coplanar_vertices_and_keeps_finite_normals() {
        // Exact 11-vertex fracture piece from #6081 with collinear vertices
        // along two bisected box edges.
        let fracture_piece = vec![
            DVec3::new(0.004659063550783663, 0.022578282445840342, -0.024528083776826762),
            DVec3::new(0.005999999954505234, 0.006891189307145579, 0.029186064923410512),
            DVec3::new(0.005999999954505234, 0.022578282445840342, -0.024528083776826762),
            DVec3::new(0.005999999954505234, -0.01541491022688915, 0.029186064923410512),
            DVec3::new(0.005999999954505234, -0.01541491022688915, -0.024528083776826762),
            DVec3::new(-0.0036979651589408823, -0.01541491022688915, 0.029186064923410512),
            DVec3::new(-0.006000000149802894, 0.006891189307145579, 0.029186064923410512),
            DVec3::new(-0.006000000149802894, 0.015212161630563242, 0.0006942177063275351),
            DVec3::new(-0.006000000149802894, 0.022578282445840342, -0.024528083776826762),
            DVec3::new(-0.006000000149802894, -0.01541491022688915, 0.029186064923410512),
            DVec3::new(-0.006000000149802894, -0.01541491022688915, -0.024528083776826762),
        ];
        let (vertices, triangles, reduced) = cook(fracture_piece).unwrap();
        assert!(!reduced);
        assert_eq!(vertices.len(), 8);
        let cooked = features(&vertices, &triangles).unwrap();
        assert_eq!(cooked.faces.len(), 6);
        assert_eq!(cooked.edges.len(), 12);
        for face in &cooked.faces {
            let n = face_normal(&vertices, face).unwrap();
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-12);
            assert!(vertices.iter().all(|p| n.dot(*p - vertices[face[0]]) < 1e-10));
        }
        super::super::MassProperties::hull(0.1, &vertices, &triangles).unwrap();

        // A 6x6x6 subdivided box has 152 surface points (> COLLISION_VERTICES),
        // but only 8 extreme corners: pruning happens before budget reduction.
        let mut subdivided_box = Vec::new();
        for x in 0..=5 {
            for y in 0..=5 {
                for z in 0..=5 {
                    if x == 0 || x == 5 || y == 0 || y == 5 || z == 0 || z == 5 {
                        subdivided_box.push(DVec3::new(x as f64 / 5.0, y as f64 / 5.0, z as f64 / 5.0));
                    }
                }
            }
        }
        assert!(subdivided_box.len() > COLLISION_VERTICES);
        let (vertices, triangles, reduced) = cook(subdivided_box).unwrap();
        assert!(!reduced);
        assert_eq!(vertices.len(), 8);
        let box_features = features(&vertices, &triangles).unwrap();
        assert_eq!(box_features.faces.len(), 6);
        assert_eq!(box_features.edges.len(), 12);

        // Collinear vertex on a flat bottom face bordering two slightly
        // non-coplanar side faces stays in the polygon without producing a
        // zero-area triangle or non-finite normal.
        let slightly_twisted = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.5, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 1.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, 0.0, 1.0),
            DVec3::new(1.0, 1e-9, 1.0),
        ];
        let (vertices, triangles, _) = cook(slightly_twisted).unwrap();
        let twisted_features = features(&vertices, &triangles).unwrap();
        for face in &twisted_features.faces {
            let n = face_normal(&vertices, face).unwrap();
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-12);
        }
        super::super::MassProperties::hull(1.0, &vertices, &triangles).unwrap();
    }

    #[test]
    fn near_coplanar_jittered_plate_keeps_outward_finite_normals_and_degree_three() {
        let mut state = 0x5eed_6081_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        for eps in [1e-15, 1e-14, 1e-13, 1e-12, 1e-10, 1e-8] {
            for _ in 0..8 {
                let mut pts = Vec::new();
                for x in [-0.004_f64, 0.004] {
                    for y in [-0.17_f64, -0.05, 0.0, 0.09, 0.17] {
                        for z in [-0.14_f64, 0.0, 0.14] {
                            if y.abs() == 0.17 || z.abs() == 0.14 {
                                pts.push(DVec3::new(
                                    x + next() * eps,
                                    y + next() * eps,
                                    z + next() * eps,
                                ));
                            }
                        }
                    }
                }
                let (vertices, triangles, _) = cook(pts).unwrap();
                let cooked = features(&vertices, &triangles).unwrap();
                let mut degree = vec![0usize; vertices.len()];
                for edge in &cooked.edges {
                    degree[edge.vertices[0]] += 1;
                    degree[edge.vertices[1]] += 1;
                }
                assert!(degree.iter().all(|&d| d >= 3), "eps={eps}: degree={degree:?}");
                for face in &cooked.faces {
                    let n = face_normal(&vertices, face).unwrap();
                    assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-12);
                    let max_out = vertices
                        .iter()
                        .map(|p| n.dot(*p - vertices[face[0]]))
                        .fold(f64::NEG_INFINITY, f64::max);
                    assert!(
                        max_out < 1e-6,
                        "eps={eps}: face={face:?} normal={n} max_out={max_out} verts={:?}",
                        face.iter().map(|&i| vertices[i]).collect::<Vec<_>>()
                    );
                }
                super::super::MassProperties::hull(0.1, &vertices, &triangles).unwrap();
            }
        }
    }
}
