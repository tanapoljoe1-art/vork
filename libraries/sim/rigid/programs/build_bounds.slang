// Heap indices start at one. Empty padding has inverted bounds and cannot overlap.
// A subtree pass (top 0) refits each workgroup's own subtree of `subtree`
// leaves in workgroup storage, from its leaves up to its root. Higher passes
// reduce intermediate roots (top 2, multi-WG) and the final top levels (top 1, 1 WG).
struct Inputs { uint body_count; uint subtree; uint top; uint skip_if_unmodified = 0; };

static const uint SPAN = 256;
groupshared float3 lowerBound[SPAN];
groupshared float3 upperBound[SPAN];

void reduceSharedSubtree(uint lane, uint group, uint roots, uint span) {
    for (uint width = span / 2; width > 0; width /= 2) {
        uint second = lane + 64;
        float3 lower0 = min(lowerBound[2 * lane], lowerBound[2 * lane + 1]);
        float3 upper0 = max(upperBound[2 * lane], upperBound[2 * lane + 1]);
        float3 lower1 = lower0, upper1 = upper0;
        if (second < width) {
            lower1 = min(lowerBound[2 * second], lowerBound[2 * second + 1]);
            upper1 = max(upperBound[2 * second], upperBound[2 * second + 1]);
        }
        GroupMemoryBarrierWithGroupSync();
        uint node = roots * width + group * width;
        if (lane < width) {
            lowerBound[lane] = lower0;
            upperBound[lane] = upper0;
            tree_min_store(node + lane, lower0);
            tree_max_store(node + lane, upper0);
        }
        if (second < width) {
            lowerBound[second] = lower1;
            upperBound[second] = upper1;
            tree_min_store(node + second, lower1);
            tree_max_store(node + second, upper1);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    if (inputs.skip_if_unmodified != 0 && bounds_grew_load(0) == 0) return;
    uint leaves = heapLeaves(inputs.body_count, min(sorted_count, min(tree_min_count, tree_max_count) / 2));
    uint span = min(min(inputs.subtree, SPAN), leaves);
    if (span == 0) return;
    uint roots = leaves / span;
    uint lane = ctx.id.x % 64;
    if (inputs.top == 2) {
        // Multi-workgroup intermediate reduction over `roots` nodes when roots > SPAN.
        uint superSpan = min(SPAN, roots);
        uint superRoots = roots / superSpan;
        uint group = ctx.id.x / 64;
        if (group >= superRoots) return;
        for (uint slot = lane; slot < superSpan; slot += 64) {
            uint node = roots + group * superSpan + slot;
            lowerBound[slot] = tree_min_load(node);
            upperBound[slot] = tree_max_load(node);
        }
        GroupMemoryBarrierWithGroupSync();
        reduceSharedSubtree(lane, group, superRoots, superSpan);
        return;
    }
    if (inputs.top != 0) {
        if (ctx.id.x >= 64) return;
        uint startLevel = roots > SPAN ? (roots / SPAN) : roots;
        for (uint level = startLevel / 2; level > 0; level /= 2) {
            for (uint slot = lane; slot < level; slot += 64) {
                uint node = level + slot;
                tree_min_store(node, min(tree_min_load(2 * node), tree_min_load(2 * node + 1)));
                tree_max_store(node, max(tree_max_load(2 * node), tree_max_load(2 * node + 1)));
            }
            DeviceMemoryBarrierWithGroupSync();
        }
        return;
    }
    uint group = ctx.id.x / 64;
    if (group >= roots) return;
    for (uint slot = lane; slot < span; slot += 64) {
        uint body = sorted_load(group * span + slot);
        float3 lower = float3(3.4028234e38), upper = -lower;
        if (body != 0xffffffff) {
            lower = swept_min_load(body);
            upper = swept_max_load(body);
        }
        lowerBound[slot] = lower;
        upperBound[slot] = upper;
        tree_min_store(leaves + group * span + slot, lower);
        tree_max_store(leaves + group * span + slot, upper);
    }
    GroupMemoryBarrierWithGroupSync();
    reduceSharedSubtree(lane, group, roots, span);
}
