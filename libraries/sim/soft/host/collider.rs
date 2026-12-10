//! Solid/sheet classification, outward solid orientation and power-of-two BVH
//! ordering for surface collider meshes.
use anyhow::{Result, ensure};
use glam::DVec3;
use std::collections::{BTreeMap, HashSet};

pub(super) struct PreparedCollider {
    pub vertex_count: usize,
    /// Ordered triangles packed as `[i0, i1, i2, component]`, where component 0
    /// is a two-sided sheet and component >= 1 is an outward-oriented closed solid.
    pub triangles: Vec<[u32; 4]>,
    pub leaves: usize,
    pub component_count: u32,
}

fn canonical_point(p: DVec3) -> [u64; 3] {
    let clean = |v: f64| if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() };
    [clean(p.x), clean(p.y), clean(p.z)]
}

/// Label oriented watertight components, welding split render vertices by position.
/// Returns 0 for faces belonging to any open or inconsistently oriented component,
/// and 1..=K for closed, consistently oriented components.
pub(super) fn closed_components(points: &[DVec3], faces: &[[u32; 3]]) -> Vec<u32> {
    let mut parents: Vec<usize> = (0..faces.len()).collect();
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    let mut edges: BTreeMap<([u64; 3], [u64; 3]), Vec<(usize, bool)>> = BTreeMap::new();
    for (face, &indices) in faces.iter().enumerate() {
        let [a, b, c] = indices.map(|i| canonical_point(points[i as usize]));
        for (start, end) in [(a, b), (b, c), (c, a)] {
            let key = if start <= end { (start, end) } else { (end, start) };
            let uses = edges.entry(key).or_default();
            if let Some(&(other, _)) = uses.first() {
                let r_face = root(&mut parents, face);
                let r_other = root(&mut parents, other);
                parents[r_face] = r_other;
            }
            uses.push((face, start < end));
        }
    }
    let mut open_roots = HashSet::new();
    for uses in edges.values() {
        if uses.len() != 2 || uses[0].1 == uses[1].1 {
            open_roots.insert(root(&mut parents, uses[0].0));
        }
    }
    let mut labels = BTreeMap::<usize, u32>::new();
    let mut next_label = 1u32;
    (0..faces.len())
        .map(|f| {
            let r = root(&mut parents, f);
            if open_roots.contains(&r) {
                0
            } else {
                *labels.entry(r).or_insert_with(|| {
                    let label = next_label;
                    next_label += 1;
                    label
                })
            }
        })
        .collect()
}

/// Wind every closed component outward (positive signed volume).
/// Sheets (component 0) are two-sided and keep their winding.
pub(super) fn outward(points: &[DVec3], faces: &[[u32; 3]], components: &[u32]) -> Vec<[u32; 3]> {
    let mut volume = BTreeMap::<u32, f64>::new();
    for (&indices, &component) in faces.iter().zip(components) {
        if component != 0 {
            let [a, b, c] = indices.map(|i| points[i as usize]);
            *volume.entry(component).or_default() += a.dot(b.cross(c));
        }
    }
    faces
        .iter()
        .zip(components)
        .map(|(&indices, &component)| {
            if component != 0 && volume.get(&component).copied().unwrap_or(0.0) < 0.0 {
                [indices[0], indices[2], indices[1]]
            } else {
                indices
            }
        })
        .collect()
}

pub(super) fn prepare(points: &[DVec3], raw_faces: &[[u32; 3]]) -> Result<PreparedCollider> {
    ensure!(!raw_faces.is_empty(), "collider requires at least one triangle");
    ensure!(
        points.iter().all(|p| p.is_finite()),
        "collider POSITION needs finite xyz triples"
    );
    let vertex_count = points.len();
    for &tri in raw_faces {
        ensure!(
            tri.iter().all(|&i| (i as usize) < vertex_count),
            "collider triangle index out of range"
        );
    }
    let centres: Vec<DVec3> = raw_faces
        .iter()
        .map(|ids| (points[ids[0] as usize] + points[ids[1] as usize] + points[ids[2] as usize]) / 3.0)
        .collect();
    let mut order: Vec<usize> = (0..raw_faces.len()).collect();
    crate::sim::bvh::order_power_of_two(&mut order, |&i| centres[i], |&i| i);
    let ordered: Vec<[u32; 3]> = order.into_iter().map(|i| raw_faces[i]).collect();
    let components = closed_components(points, &ordered);
    let oriented = outward(points, &ordered, &components);
    let component_count = components.iter().copied().max().unwrap_or(0);
    let triangles = oriented
        .into_iter()
        .zip(components)
        .map(|([a, b, c], comp)| [a, b, c, comp])
        .collect();
    let leaves = raw_faces.len().next_power_of_two();
    Ok(PreparedCollider {
        vertex_count,
        triangles,
        leaves,
        component_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_closed_oriented_components_get_solid_labels() {
        // Split-vertex tetrahedron + two open triangles.
        let (a, b, c, d) = (
            DVec3::new(0., 0., 0.),
            DVec3::new(1., 0., 0.),
            DVec3::new(0., 1., 0.),
            DVec3::new(0., 0., 1.),
        );
        let points = vec![
            a, c, b, a, b, d, b, c, d, c, a, d,
            DVec3::new(4., 0., 0.), DVec3::new(4., 1., 0.), DVec3::new(4., 0., 1.),
            DVec3::new(5., 0., 0.), DVec3::new(5., 1., 0.), DVec3::new(5., 0., 1.),
        ];
        let mut faces: Vec<[u32; 3]> = (0..6).map(|f| [3 * f, 3 * f + 1, 3 * f + 2]).collect();
        let labels = closed_components(&points, &faces);
        assert!(labels[0] > 0);
        assert_eq!(labels, vec![labels[0], labels[0], labels[0], labels[0], 0, 0]);
        faces[0].reverse();
        assert_eq!(closed_components(&points, &faces), vec![0; 6]);
    }

    #[test]
    fn closed_components_are_wound_outward_and_sheets_kept() {
        // Inside-out split-vertex tetrahedron + one open triangle.
        let (a, b, c, d) = (
            DVec3::new(0., 0., 0.),
            DVec3::new(1., 0., 0.),
            DVec3::new(0., 1., 0.),
            DVec3::new(0., 0., 1.),
        );
        let points = vec![
            a, b, c, a, d, b, b, d, c, c, d, a,
            DVec3::new(5., 0., 0.), DVec3::new(6., 0., 0.), DVec3::new(5., 1., 0.),
        ];
        let faces: Vec<[u32; 3]> = (0..5).map(|f| [3 * f, 3 * f + 1, 3 * f + 2]).collect();
        let labels = closed_components(&points, &faces);
        assert_eq!(labels, vec![1, 1, 1, 1, 0]);
        let wound = outward(&points, &faces, &labels);
        let volume: f64 = wound[..4]
            .iter()
            .map(|ids| {
                let [p, q, r] = ids.map(|i| points[i as usize]);
                p.dot(q.cross(r))
            })
            .sum();
        assert!(volume > 0.0);
        for i in 0..4 {
            assert_eq!(wound[i], [faces[i][0], faces[i][2], faces[i][1]]);
        }
        assert_eq!(wound[4], faces[4]);
        assert_eq!(outward(&points, &wound, &labels), wound);
    }

    #[test]
    fn prepare_handles_more_than_4096_triangles_without_cap() -> Result<()> {
        let count = 5000u32;
        let mut points = Vec::with_capacity(count as usize * 3);
        let mut faces = Vec::with_capacity(count as usize);
        for i in 0..count {
            let x = i as f64;
            points.push(DVec3::new(x, 0.0, 0.0));
            points.push(DVec3::new(x + 0.5, 0.0, 0.0));
            points.push(DVec3::new(x, 0.0, 0.5));
            faces.push([3 * i, 3 * i + 1, 3 * i + 2]);
        }
        let prepared = prepare(&points, &faces)?;
        assert_eq!(prepared.triangles.len(), 5000);
        assert_eq!(prepared.leaves, 8192);
        assert_eq!(prepared.component_count, 0);
        Ok(())
    }
}
