//! Deterministic spatial partitioning and preorder escape-index BVH construction,
//! shared by smoke colliders, rigid mesh hierarchies, rigid overlap checks, and soft self-collision ordering.
use glam::DVec3;

/// One node in a preorder BVH with escape index.
/// Internal nodes have `escape > index + 1` (left child at `index + 1`, right child at `nodes[index + 1].escape`);
/// leaf nodes have `escape == index + 1` and cover `items[first..first + count]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PreorderNode {
    pub first: usize,
    pub count: usize,
    pub escape: usize,
}

/// Choose the axis with maximum centroid extent over `items`.
pub(super) fn max_centre_extent_axis<T>(items: &[T], centre: impl Fn(&T) -> DVec3) -> usize {
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for item in items {
        let c = centre(item);
        lo = lo.min(c);
        hi = hi.max(c);
    }
    (hi - lo).max_position()
}

/// Partition `items` in place into a deterministic preorder BVH with escape indices.
/// `leaf_cap` is the maximum item count per leaf (must be >= 1).
/// `split_axis` selects the split axis (`0..3`) for a non-leaf slice.
/// `centre` and `tie_key` define the deterministic total order along the split axis.
pub(super) fn preorder_bvh<T>(
    items: &mut [T],
    leaf_cap: usize,
    mut split_axis: impl FnMut(&[T]) -> usize,
    centre: impl Fn(&T) -> DVec3,
    tie_key: impl Fn(&T) -> usize,
) -> Vec<PreorderNode> {
    assert!(leaf_cap >= 1, "BVH leaf capacity must be at least 1");
    if items.is_empty() {
        return Vec::new();
    }
    let mut nodes = Vec::with_capacity(2 * items.len().div_ceil(leaf_cap));
    fn recurse<T>(
        items: &mut [T],
        first: usize,
        leaf_cap: usize,
        split_axis: &mut impl FnMut(&[T]) -> usize,
        centre: &impl Fn(&T) -> DVec3,
        tie_key: &impl Fn(&T) -> usize,
        nodes: &mut Vec<PreorderNode>,
    ) {
        let index = nodes.len();
        nodes.push(PreorderNode {
            first,
            count: items.len(),
            escape: 0,
        });
        if items.len() > leaf_cap {
            let axis = split_axis(items);
            let mid = items.len() / 2;
            items.select_nth_unstable_by(mid, |a, b| {
                centre(a)[axis]
                    .total_cmp(&centre(b)[axis])
                    .then(tie_key(a).cmp(&tie_key(b)))
            });
            let (left, right) = items.split_at_mut(mid);
            recurse(left, first, leaf_cap, split_axis, centre, tie_key, nodes);
            recurse(right, first + mid, leaf_cap, split_axis, centre, tie_key, nodes);
        }
        nodes[index].escape = nodes.len();
    }
    recurse(items, 0, leaf_cap, &mut split_axis, &centre, &tie_key, &mut nodes);
    nodes
}

/// Order `items` in place into left-heavy power-of-two subtrees (`len.next_power_of_two() / 2`),
/// matching an implicit complete-binary-tree layout (used by soft-body self-collision BVH).
pub(super) fn order_power_of_two<T>(
    items: &mut [T],
    centre: impl Fn(&T) -> DVec3,
    tie_key: impl Fn(&T) -> usize,
) {
    fn recurse<T>(
        items: &mut [T],
        centre: &impl Fn(&T) -> DVec3,
        tie_key: &impl Fn(&T) -> usize,
    ) {
        if items.len() < 2 {
            return;
        }
        let axis = max_centre_extent_axis(items, centre);
        let middle = items.len().next_power_of_two() / 2;
        items.select_nth_unstable_by(middle, |a, b| {
            centre(a)[axis]
                .total_cmp(&centre(b)[axis])
                .then(tie_key(a).cmp(&tie_key(b)))
        });
        let (left, right) = items.split_at_mut(middle);
        recurse(left, centre, tie_key);
        recurse(right, centre, tie_key);
    }
    recurse(items, &centre, &tie_key);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preorder_bvh_covers_every_item_once_with_valid_escape_indices() {
        let mut items: Vec<(usize, DVec3)> = (0..37)
            .map(|i| (i, DVec3::new((i % 7) as f64, (i / 7) as f64, (i % 3) as f64)))
            .collect();
        for leaf_cap in [1, 4, 8] {
            let mut copy = items.clone();
            let nodes = preorder_bvh(
                &mut copy,
                leaf_cap,
                |slice| max_centre_extent_axis(slice, |&(_, c)| c),
                |&(_, c)| c,
                |&(id, _)| id,
            );
            assert_eq!(nodes[0].escape, nodes.len());
            let mut seen = vec![false; items.len()];
            for (i, node) in nodes.iter().enumerate() {
                if node.escape == i + 1 {
                    assert!(node.count >= 1 && node.count <= leaf_cap);
                    for &(id, _) in &copy[node.first..node.first + node.count] {
                        assert!(!std::mem::replace(&mut seen[id], true));
                    }
                } else {
                    let left = i + 1;
                    let right = nodes[left].escape;
                    assert!(right < node.escape && nodes[right].escape == node.escape);
                }
            }
            assert!(seen.into_iter().all(|v| v));
        }
        order_power_of_two(&mut items, |&(_, c)| c, |&(id, _)| id);
        let mut ids: Vec<_> = items.iter().map(|&(id, _)| id).collect();
        ids.sort();
        assert_eq!(ids, (0..37).collect::<Vec<_>>());
    }
}
