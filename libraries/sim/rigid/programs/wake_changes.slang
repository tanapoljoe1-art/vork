// Compare the two canonical pair streams. A support can disappear without
// moving any surviving fixed collider. Mark both endpoints before building
// islands, so a connected pile also wakes when another support remains.
struct Inputs { uint pair_capacity; uint lanes; uint phase = 0; uint sleep_skip = 0; };
groupshared uint failed[64];
// The host allocates from analytic worst-case bounds. A violated bound is
// a solver failure: retain the last certified pose instead of solving a
// partial graph. The finish receipt carries the exact storage requirement.
void capacityFailure(uint tick, uint body, uint kind, uint needed) {
    ccd_status_store(RIGID_FAIL_TICK, tick);
    ccd_status_store(RIGID_FAIL_BODY, body);
    ccd_status_store(RIGID_FAIL_CODE, kind);
    ccd_status_store(RIGID_FAIL_REQUIRED, needed);
    remaining_store(0, 0.);
}

struct CurrentPairRows : IPairRows {
    PairKey loadPair(uint row) {
#ifdef RIGID_COMPOUND
        return uint4(pair_a_load(row), pair_b_load(row), shape_a_load(row), shape_b_load(row));
#else
        return uint2(pair_a_load(row), pair_b_load(row));
#endif
    }
}

bool containsContact(PairKey key, uint count, bool cached) {
    // The comparison already ruled out a match at the same row.
    uint row = cached ? findPair(CachedPairRows(), count, missingPair, key)
                      : findPair(CurrentPairRows(), count, missingPair, key);
    if (row == missingPair) return false;
    return cached ? cached_constraint_count_load(row) > 0 : contact_count_load(row) > 0;
}

void markChanged(uint a, uint b) {
    if (inverse_mass_load(a) > 0. && local_active_load(a)!=0) changed_atomic_max(a, 1);
    if (inverse_mass_load(b) > 0. && local_active_load(b)!=0) changed_atomic_max(b, 1);
}

bool dormantPair(uint a, uint b) {
    return (inverse_mass_load(a) == 0. || asleep_load(a) != 0u)
        && (inverse_mass_load(b) == 0. || asleep_load(b) != 0u);
}

void compute(ComputeContext tick, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    uint lane = tick.id.x, lanes = max(inputs.lanes, 1u);
    uint count = required_load(0), last = cached_count_load(0);
    if (inputs.phase == 1) {
        if (lane != 0) return;
        if (max(count, last) > inputs.pair_capacity) {
            capacityFailure(tick.frame, 0xffffffff, 0, max(count, last));
            return;
        }
        graph_cache_store(0, count == last ? graph_cache_load(1) : 0u);
        return;
    }
    if (inputs.phase == 2) {
        if (max(count, last) > inputs.pair_capacity) return;
        uint limit = max(count, last);
        bool sameRows = true;
        for (uint i = lane; i < limit; i += lanes) {
            if (i < count && witness_kind_load(i) <= 1 && clip_required_load(i) > 0) {
                ccd_status_atomic_min(RIGID_FAIL_BODY, pair_a_load(i));
                ccd_status_atomic_exchange(RIGID_FAIL_CODE, 1);
                ccd_status_atomic_max(RIGID_FAIL_REQUIRED, clip_required_load(i));
                ccd_status_atomic_compare_exchange(RIGID_FAIL_TICK, 0xffffffff, tick.frame);
                remaining_store(0, 0.);
                return;
            }
            bool current = i < count && contact_count_load(i) != 0;
            bool previous = i < last && cached_constraint_count_load(i) != 0;
            uint a = i < count ? pair_a_load(i) : 0xffffffff;
            uint b = i < count ? pair_b_load(i) : 0xffffffff;
            uint c = i < last ? cached_a_load(i) : 0xffffffff;
            uint d = i < last ? cached_b_load(i) : 0xffffffff;
#ifdef RIGID_COMPOUND
            uint sa = i < count ? shape_a_load(i) : 0xffffffff;
            uint sb = i < count ? shape_b_load(i) : 0xffffffff;
            uint csa = i < last ? cached_shape_a_load(i) : 0xffffffff;
            uint csb = i < last ? cached_shape_b_load(i) : 0xffffffff;
            PairKey curKey = uint4(a, b, sa, sb);
            PairKey prevKey = uint4(c, d, csa, csb);
            bool samePair = all(curKey == prevKey);
#else
            PairKey curKey = uint2(a, b);
            PairKey prevKey = uint2(c, d);
            bool samePair = a == c && b == d;
#endif
            if (current != previous || !samePair) sameRows = false;
            if (tick.frame == 0 && last == 0) continue;
            if (!current && !previous) continue;
            if (samePair) {
                if (current != previous && !(inputs.sleep_skip != 0u && !current && dormantPair(c, d)))
                    markChanged(a, b);
            } else {
                if (current && !containsContact(curKey, last, true)) markChanged(a, b);
                if (previous && !(inputs.sleep_skip != 0u && dormantPair(c, d))
                    && !containsContact(prevKey, count, false)) markChanged(c, d);
            }
        }
        if (!sameRows) graph_cache_store(0, 0u);
        return;
    }
    if (max(count, last) > inputs.pair_capacity) {
        if (lane == 0) capacityFailure(tick.frame, 0xffffffff, 0, max(count, last));
        return;
    }
    uint bad = 0xffffffff;
    for (uint i = lane; i < count; i += lanes) {
        if (witness_kind_load(i) <= 1 && clip_required_load(i) > 0) { bad = i; break; }
    }
    failed[lane] = bad;
    if (lanes > 1) GroupMemoryBarrierWithGroupSync();
    for (uint j = 0; j < lanes; ++j) bad = min(bad, failed[j]);
    if (bad != 0xffffffff) {
        if (lane == 0) capacityFailure(tick.frame, pair_a_load(bad), 1, clip_required_load(bad));
        return;
    }
    // The component partition includes swept pairs even when clipping left
    // them without a constraint. A row replacement can change that partition.
    bool sameRows = count == last;
    for (uint i = lane; i < max(count,last); i += lanes) {
        bool current = i < count && contact_count_load(i) != 0;
        bool previous = i < last && cached_constraint_count_load(i) != 0;
        uint a = i < count ? pair_a_load(i) : 0xffffffff;
        uint b = i < count ? pair_b_load(i) : 0xffffffff;
        uint c = i < last ? cached_a_load(i) : 0xffffffff;
        uint d = i < last ? cached_b_load(i) : 0xffffffff;
#ifdef RIGID_COMPOUND
        uint sa = i < count ? shape_a_load(i) : 0xffffffff;
        uint sb = i < count ? shape_b_load(i) : 0xffffffff;
        uint csa = i < last ? cached_shape_a_load(i) : 0xffffffff;
        uint csb = i < last ? cached_shape_b_load(i) : 0xffffffff;
        PairKey curKey = uint4(a, b, sa, sb);
        PairKey prevKey = uint4(c, d, csa, csb);
        bool samePair = all(curKey == prevKey);
#else
        PairKey curKey = uint2(a, b);
        PairKey prevKey = uint2(c, d);
        bool samePair = a == c && b == d;
#endif
        if (current != previous || !samePair) sameRows = false;
        // Initial contact discovery establishes the support graph. There is
        // no earlier contact configuration to wake. The island still checks
        // support, prescribed motion, changed forces and every member's rest.
        if (tick.frame==0 && last==0) continue;
        if (!current && !previous) continue;
        if (samePair) {
            if (current != previous && !(inputs.sleep_skip != 0u && !current && dormantPair(c, d)))
                markChanged(a,b);
        } else {
            if (current && !containsContact(curKey,last,true)) markChanged(a,b);
            if (previous && !(inputs.sleep_skip != 0u && dormantPair(c, d))
                && !containsContact(prevKey,count,false)) markChanged(c,d);
        }
    }
    // Colour spans store pair rows. Reuse them only when every live contact
    // still has both the same endpoints and the same row in the pair array.
    if (lanes > 1) GroupMemoryBarrierWithGroupSync();
    failed[lane] = sameRows ? 0u : 1u;
    if (lanes > 1) GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        uint changedRows = 0;
        for (uint j = 0; j < lanes; ++j) changedRows |= failed[j];
        graph_cache_store(0, changedRows == 0 ? graph_cache_load(1) : 0u);
    }
}
