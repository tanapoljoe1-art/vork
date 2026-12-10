// Multi-workgroup exclusive saturating prefix sum in canonical body order.
// Each workgroup scans a 256-element tile (4 elements per lane).
struct Inputs { uint body_count; uint lanes; uint capacity; uint skip_if_unmodified = 0; uint phase = 0; };
static const uint TILE = 256;
groupshared uint laneSum[64];

uint addPairs(uint left, uint right) {
    return left + min(right, 0xffffffffu - left);
}

void publishTotal(uint frame, uint offset, Inputs inputs) {
    uint events = event_count_load(0);
    bool eventOverflow = events > event_words_count / 5;
    uint demand = eventOverflow ? max(events, offset) : offset;
    required_store(0, demand);
    // Stop before emission or any pair reader. A growable physical
    // shortfall rolls back this receipt with the rest of the tick.
    if (eventOverflow || offset > min(pair_a_count, min(inputs.capacity, capacities_load(0)))) {
        ccd_status_store(RIGID_FAIL_TICK, frame);
        ccd_status_store(RIGID_FAIL_BODY, 0xffffffff);
        ccd_status_store(RIGID_FAIL_CODE, 0);
        ccd_status_store(RIGID_FAIL_REQUIRED, demand);
        remaining_store(0, 0.);
    }
}

uint scanBlock64(uint lane, uint val) {
    laneSum[lane] = val;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 1; step < 64; step <<= 1) {
        uint prev = lane >= step ? laneSum[lane - step] : 0u;
        GroupMemoryBarrierWithGroupSync();
        laneSum[lane] = addPairs(laneSum[lane], prev);
        GroupMemoryBarrierWithGroupSync();
    }
    return lane == 0 ? 0u : laneSum[lane - 1];
}

void compute(ComputeContext ctx, Inputs inputs) {
    uint lane = ctx.id.x % 64;
    uint wg = ctx.id.x / 64;
    if (ccd_status_load(RIGID_FAIL_TICK) != 0xffffffff) {
        if (ctx.id.x == 0) remaining_store(0, 0.);
        return;
    }
    if (remaining_load(0) <= 0.) return;
    if (inputs.skip_if_unmodified != 0 && bounds_grew_load(0) == 0) {
        if (inputs.phase == 0 && ctx.id.x == 0) {
            uint events = event_count_load(0);
            bool eventOverflow = events > event_words_count / 5;
            if (eventOverflow) {
                uint demand = max(events, required_load(0));
                required_store(0, demand);
                ccd_status_store(RIGID_FAIL_TICK, ctx.frame);
                ccd_status_store(RIGID_FAIL_BODY, 0xffffffff);
                ccd_status_store(RIGID_FAIL_CODE, 0);
                ccd_status_store(RIGID_FAIL_REQUIRED, demand);
                remaining_store(0, 0.);
            }
        }
        return;
    }

    uint numBlocks = inputs.body_count == 0u ? 0u : (inputs.body_count - 1u) / TILE + 1u;
    if (inputs.phase == 0) {
        if (wg >= numBlocks) return;
        uint base = wg * TILE + lane * 4;
        uint c0 = base + 0 < inputs.body_count ? counts_load(base + 0) : 0u;
        uint c1 = base + 1 < inputs.body_count ? counts_load(base + 1) : 0u;
        uint c2 = base + 2 < inputs.body_count ? counts_load(base + 2) : 0u;
        uint c3 = base + 3 < inputs.body_count ? counts_load(base + 3) : 0u;
        uint s0 = c0;
        uint s1 = addPairs(s0, c1);
        uint s2 = addPairs(s1, c2);
        uint s3 = addPairs(s2, c3);
        uint off = scanBlock64(lane, s3);
        if (base + 0 < inputs.body_count) offsets_store(base + 0, off);
        if (base + 1 < inputs.body_count) offsets_store(base + 1, addPairs(off, s0));
        if (base + 2 < inputs.body_count) offsets_store(base + 2, addPairs(off, s1));
        if (base + 3 < inputs.body_count) offsets_store(base + 3, addPairs(off, s2));
        if (lane == 63) {
            uint total = laneSum[63];
            scan_blocks_store(wg, total);
            if (numBlocks == 1) publishTotal(ctx.frame, total, inputs);
        }
        return;
    }
    uint numSuper = numBlocks == 0u ? 0u : (numBlocks - 1u) / TILE + 1u;
    if (inputs.phase == 1) {
        if (wg >= numSuper) return;
        uint base = wg * TILE + lane * 4;
        uint c0 = base + 0 < numBlocks ? scan_blocks_load(base + 0) : 0u;
        uint c1 = base + 1 < numBlocks ? scan_blocks_load(base + 1) : 0u;
        uint c2 = base + 2 < numBlocks ? scan_blocks_load(base + 2) : 0u;
        uint c3 = base + 3 < numBlocks ? scan_blocks_load(base + 3) : 0u;
        uint s0 = c0;
        uint s1 = addPairs(s0, c1);
        uint s2 = addPairs(s1, c2);
        uint s3 = addPairs(s2, c3);
        uint off = scanBlock64(lane, s3);
        if (base + 0 < numBlocks) scan_blocks_store(base + 0, off);
        if (base + 1 < numBlocks) scan_blocks_store(base + 1, addPairs(off, s0));
        if (base + 2 < numBlocks) scan_blocks_store(base + 2, addPairs(off, s1));
        if (base + 3 < numBlocks) scan_blocks_store(base + 3, addPairs(off, s2));
        if (lane == 63) {
            uint total = laneSum[63];
            scan_super_store(wg, total);
            if (numSuper == 1) publishTotal(ctx.frame, total, inputs);
        }
        return;
    }
    // Phase 2: single-tile top-level scan (PairOffsetPlan enforces <= TILE^3 bodies, so numSuper <= TILE).
    if (inputs.phase == 2) {
        if (wg != 0) return;
        uint base = lane * 4;
        uint c0 = base + 0 < numSuper ? scan_super_load(base + 0) : 0u;
        uint c1 = base + 1 < numSuper ? scan_super_load(base + 1) : 0u;
        uint c2 = base + 2 < numSuper ? scan_super_load(base + 2) : 0u;
        uint c3 = base + 3 < numSuper ? scan_super_load(base + 3) : 0u;
        uint s0 = c0;
        uint s1 = addPairs(s0, c1);
        uint s2 = addPairs(s1, c2);
        uint s3 = addPairs(s2, c3);
        uint off = scanBlock64(lane, s3);
        if (base + 0 < numSuper) scan_super_store(base + 0, off);
        if (base + 1 < numSuper) scan_super_store(base + 1, addPairs(off, s0));
        if (base + 2 < numSuper) scan_super_store(base + 2, addPairs(off, s1));
        if (base + 3 < numSuper) scan_super_store(base + 3, addPairs(off, s2));
        if (lane == 63) publishTotal(ctx.frame, laneSum[63], inputs);
        return;
    }
    // Phase 3: add block (and optional super-block) prefix to every body offset.
    if (wg >= numBlocks) return;
    uint carry = scan_blocks_load(wg);
    if (numSuper > 1) carry = addPairs(carry, scan_super_load(wg / TILE));
    if (carry == 0) return;
    uint base = wg * TILE + lane * 4;
    for (uint k = 0; k < 4; ++k) {
        uint body = base + k;
        if (body < inputs.body_count) offsets_store(body, addPairs(offsets_load(body), carry));
    }
}
