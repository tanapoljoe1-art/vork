//! Add material points on long source triangles. Source vertex IDs stay in
//! their original slots. A shared source edge has a single midpoint, including
//! across material and UV seams in the eventual draw.
use super::super::VisualEdges;
use anyhow::{Result, ensure};
use glam::DVec3;
use vork_limits::soft::{CONTACT_SAMPLING_BYTES, contact_sampling_leaf_limit};

pub(super) fn refine(
    points: &mut Vec<DVec3>,
    faces: &[[usize; 3]],
    spacing: f64,
) -> Result<(Vec<[usize; 3]>, VisualEdges)> {
    let max_faces = contact_sampling_leaf_limit(points.len());
    let budget_mib = CONTACT_SAMPLING_BYTES >> 20;
    ensure!(
        faces.len() <= max_faces,
        "soft collision mesh exceeds the {budget_mib} MiB contact sampling budget before subdivision; simplify the collision mesh"
    );
    let max_area = 3.0_f64.sqrt() * 0.25 * spacing * spacing;
    let check_budget = |count: f64| -> Result<()> {
        ensure!(count <= max_faces as f64,
            "soft contact sampling exceeds the {budget_mib} MiB budget at spacing {spacing} m; increase the detection offset");
        Ok(())
    };
    let mut minimum = 0.0;
    for &[a, b, c] in faces {
        let area = 0.5 * (points[b] - points[a]).cross(points[c] - points[a]).length();
        minimum += (area / max_area).ceil().max(1.0);
        check_budget(minimum)?;
    }
    let mut leaves = faces.len();
    let mut edges = VisualEdges::default();
    let mut refined = Vec::new();
    for &face in faces {
        let mut stack = vec![face];
        while let Some(ids) = stack.pop() {
            let mut longest = None;
            for i in 0..3 {
                let (a, b) = (ids[i], ids[(i + 1) % 3]);
                let key = [a.min(b), a.max(b)];
                let length = points[a].distance_squared(points[b]);
                if length > spacing * spacing
                    && longest.is_none_or(|(l, k, _)| (length, key) > (l, k))
                {
                    longest = Some((length, key, i));
                }
            }
            if let Some((length, key, i)) = longest {
                leaves += 1;
                check_budget(leaves as f64)?;
                let [a, b, c] = [ids[i], ids[(i + 1) % 3], ids[(i + 2) % 3]];
                let middle = if let Some(&(id, _)) = edges.get(&key) {
                    id
                } else {
                    let id = points.len();
                    ensure!(
                        id < u32::MAX as usize,
                        "soft surface exceeds u32 vertex indexing"
                    );
                    points.push((points[a] + points[b]) * 0.5);
                    edges.insert(key, (id, length));
                    id
                };
                stack.push([middle, b, c]);
                stack.push([a, middle, c]);
            } else {
                refined.push(ids);
            }
        }
    }
    Ok((refined, edges))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unsplit_mesh_refusal_recommends_simplification() {
        let mut points = vec![DVec3::ZERO, DVec3::X, DVec3::Y];
        // Three source points at 48 bytes each and 384 bytes per leaf under
        // the 256 MiB budget permit 699,050 leaves.
        let faces = vec![[0, 1, 2]; 699_051];
        let error = refine(&mut points, &faces, 10.0).unwrap_err().to_string();
        assert!(error.contains("simplify the collision mesh"), "{error}");
    }

    #[test]
    fn soft_memory_four_face_body() {
        let mut points = vec![DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z];
        let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let (result, bytes) = crate::test_heap::peak(|| {
            refine(&mut points, &faces, 3.0_f64.sqrt() * 0.00001)
        });
        eprintln!("four-face refusal peak: {bytes} bytes");
        assert!(result.unwrap_err().to_string().contains("increase the detection offset"));
        assert_eq!(points.len(), 4);
        assert!(bytes < 4096);
    }

    #[test]
    fn long_faces_share_edge_samples_and_keep_source_ids() -> Result<()> {
        let original = [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::X + DVec3::Y];
        let mut points = original.to_vec();
        let (faces, _) = refine(&mut points, &[[0, 1, 2], [2, 1, 3]], 0.26)?;
        assert_eq!(points[..4], original);
        let mut incidence = std::collections::BTreeMap::new();
        for tri in faces {
            for i in 0..3 {
                let (a, b) = (tri[i], tri[(i + 1) % 3]);
                assert!(points[a].distance(points[b]) <= 0.26);
                *incidence.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
            }
        }
        for ([a, b], count) in incidence {
            let mid = (points[a] + points[b]) * 0.5;
            let outer = mid.x == 0. || mid.y == 0. || mid.x == 1. || mid.y == 1.;
            assert_eq!(count, if outer { 1 } else { 2 });
        }
        Ok(())
    }
}
