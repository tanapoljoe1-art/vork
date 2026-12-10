// Per-component clock and merge reduction. Small scenes and single-stage tests
// use the single-WG operation 1 / single-thread operation 2 paths; large scenes
// run multi-WG phases (10..14 + 1[lanes=1] for choose_advance, 16..17 for finish).
struct Inputs {
    uint operation; uint pair_capacity; uint lanes; uint sweep_cap;
};
static const uint NONE = 0xffffffff;
static const uint CLOCK_MERGE_TIME = 0;
static const uint CLOCK_MERGE_ROW = 1;
static const uint CLOCK_PEAK_SWEEPS = 2;
static const uint CLOCK_MAX_LEFT = 3;
static const uint CLOCK_EXHAUSTED_COUNT = 4;
static const uint CLOCK_EXHAUSTED_MIN_ROOT = 5;
static const uint CLOCK_FAILED = 6;
groupshared uint words[64], rows[64], sgMergingA, sgMergingB;

void notice(uint word, uint tick, uint a, uint b, uint addCount) {
    if (ccd_status_load(word) == NONE) {
        ccd_status_store(word, tick); ccd_status_store(word + 1, a); ccd_status_store(word + 2, b);
    }
    ccd_status_store(word + 3, ccd_status_load(word + 3) + addCount);
}

// query_pairs accepted the padded swept slabs. Use their first common time
// as the merge key; ties use the stable, lexicographically sorted pair row.
float firstOverlap(uint a, uint b, float dt) {
    float3 va = tick_velocity_load(a), vb = tick_velocity_load(b);
    float3 loA = tube_lower_load(a), hiA = tube_upper_load(a);
    float3 loB = tube_lower_load(b), hiB = tube_upper_load(b);
    float3 pad = 16. * 1.1920929e-7 * max(1e-20, max(abs(loA), abs(hiA)) +
        max(abs(loB), abs(hiB)) + (abs(va) + abs(vb)) * dt);
    float3 lo = loA - hiB - pad, hi = hiA - loB + pad, v = vb - va;
    float first = 0.;
    for (uint axis = 0; axis < 3; ++axis) {
        if (v[axis] != 0.) first = max(first, min(lo[axis] / v[axis], hi[axis] / v[axis]));
    }
    return min(dt, first);
}

void begin(ComputeContext ctx, Inputs inputs) {
    uint lane = ctx.id.x;
    bool admitted = ccd_status_load(RIGID_FAIL_TICK) == NONE;
    if (lane == 0) {
        event_count_store(0, 0);
        clock_scratch_store(CLOCK_EXHAUSTED_COUNT, 0);
        clock_scratch_store(CLOCK_EXHAUSTED_MIN_ROOT, NONE);
    }
    for (uint id = lane; id < tube_lower_count; id += inputs.lanes) {
        event_epoch_store(id, 0);
        tick_velocity_store(id, motion_range_load(id).y != 0 ? float3(0.) : velocity_load(id));
        pin_horizon_store(id, asuint(ctx.dt));
        turn_store(id, float3(0));
        has_push_store(id, 0u);
        tick_changed_store(id, changed_load(id));
        parent_store(id, id);
        tube_lower_store(id, float3(3.4028234e38));
        tube_upper_store(id, float3(-3.4028234e38));
        local_left_store(id, admitted ? ctx.dt : 0.);
        local_step_store(id, 0.); local_sweeps_store(id, 0);
        local_active_store(id, admitted ? 1 : 0); local_reset_store(id, 0);
        local_uncertified_store(id, 0.); limit_a_store(id, NONE); limit_b_store(id, NONE);
    }
    if (lane != 0) return;
    remaining_store(0, admitted ? ctx.dt : 0.);
    advance_store(0, 0.);
    work_counts_store(RIGID_EXHAUSTED_SWEEPS, 0);
    if (admitted) {
        work_counts_store(RIGID_SWEEPS, 0); work_counts_store(RIGID_IMPACT_VISITS, 0);
        work_counts_store(RIGID_MERGES, 0); work_counts_store(RIGID_IMPACT_PAIRS, 0);
    }
}

void chooseSingleWG(ComputeContext ctx, Inputs inputs) {
    uint lane = ctx.id.x, lanes = inputs.lanes;
    float left = remaining_load(0);
    if (left <= 0.) { if (lane == 0) advance_store(0, 0.); return; }
    uint count = required_load(0);
    if (count > inputs.pair_capacity || ccd_status_load(RIGID_FAIL_TICK) != NONE) {
        if (lane == 0) {
            if (ccd_status_load(RIGID_FAIL_TICK) == NONE) {
                ccd_status_store(RIGID_FAIL_TICK, ctx.frame); ccd_status_store(RIGID_FAIL_BODY, NONE);
                ccd_status_store(RIGID_FAIL_CODE, 0); ccd_status_store(RIGID_FAIL_REQUIRED, count);
            }
            remaining_store(0, 0.); advance_store(0, 0.);
        }
        return;
    }
    for (uint id = lane; id < tube_lower_count; id += lanes) {
        if (local_active_load(id) == 0) local_step_store(id, 0.);
        local_bound_store(id, min(asuint(local_left_load(id)), pin_horizon_load(id)));
        pin_horizon_store(id, asuint(ctx.dt));
        local_witness_store(id, NONE);
    }
    DeviceMemoryBarrierWithGroupSync();

    uint mergeRow = NONE;
    float mergeTime = 3.4028234e38;
    for (uint pair = lane; pair < count; pair += lanes) {
        uint a = pair_a_load(pair), b = pair_b_load(pair);
        bool da = inverse_mass_load(a) > 0., db = inverse_mass_load(b) > 0.;
        uint ra = parent_load(a), rb = parent_load(b);
        if (da && db && ra != rb) {
            float time = firstOverlap(a, b, ctx.dt);
            if (time < mergeTime) { mergeTime = time; mergeRow = pair; }
        } else {
            uint root = da ? ra : rb;
            if (local_active_load(root) != 0) {
                float safe = safe_interval_load(pair);
                if (safe < asfloat(local_bound_load(root)))
                    local_bound_atomic_min(root, asuint(safe));
            }
        }
    }
    words[lane] = asuint(mergeTime); rows[lane] = mergeRow;
    AllMemoryBarrierWithGroupSync();
    if (lane == 0) {
        for (uint i = 1; i < lanes; ++i) {
            float time = asfloat(words[i]);
            if (time < mergeTime || (time == mergeTime && rows[i] < mergeRow)) {
                mergeTime = time; mergeRow = rows[i];
            }
        }
        sgMergingA = NONE; sgMergingB = NONE;
        if (mergeRow != NONE) {
            sgMergingA = parent_load(pair_a_load(mergeRow)); sgMergingB = parent_load(pair_b_load(mergeRow));
            graph_cache_store(1, 0);
            work_counts_store(RIGID_MERGES, work_counts_load(RIGID_MERGES) + 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint needWitness = 0u;
    for (uint id = lane; id < tube_lower_count; id += lanes) {
        if (parent_load(id) != id || inverse_mass_load(id) == 0. || local_active_load(id) == 0) continue;
        if (id == sgMergingA || id == sgMergingB) continue;
        float step = asfloat(local_bound_load(id));
        float horizon = local_left_load(id);
        float remainder = horizon - step;
        uint sweeps = local_sweeps_load(id) + 1;
        bool refined = local_reset_load(id) == 0 && sweeps > 1 && ctx.dt + local_step_load(id) == ctx.dt;
        if (remainder > 0. && (sweeps >= inputs.sweep_cap || (refined && remainder == horizon))) needWitness = 1u;
    }
    rows[lane] = needWitness;
    GroupMemoryBarrierWithGroupSync();
    for (uint i = 0; i < lanes && needWitness == 0u; ++i) needWitness |= rows[i];
    GroupMemoryBarrierWithGroupSync();
    if (needWitness != 0u) {
        for (uint pair = lane; pair < count; pair += lanes) {
            uint a = pair_a_load(pair), b = pair_b_load(pair);
            uint root = parent_load(inverse_mass_load(a) > 0. ? a : b);
            if (inverse_mass_load(a) > 0. && inverse_mass_load(b) > 0. && root != parent_load(b)) continue;
            float safe = safe_interval_load(pair);
            if (local_active_load(root) != 0 && asuint(safe) == local_bound_load(root) &&
                safe < local_left_load(root)) local_witness_atomic_min(root, pair);
        }
        DeviceMemoryBarrierWithGroupSync();
    }

    uint peak = 0;
    for (uint id = lane; id < tube_lower_count; id += lanes) {
        if (parent_load(id) != id || inverse_mass_load(id) == 0. || local_active_load(id) == 0) continue;
        if (id == sgMergingA || id == sgMergingB) continue;
        float step = asfloat(local_bound_load(id));
        float horizon = local_left_load(id);
        float remainder = horizon - step;
        uint sweeps = local_sweeps_load(id) + 1;
        local_sweeps_store(id, sweeps); peak = max(peak, sweeps);
        bool refined = local_reset_load(id) == 0 && sweeps > 1 && ctx.dt + local_step_load(id) == ctx.dt;
        if (remainder > 0. && (sweeps >= inputs.sweep_cap || (refined && remainder == horizon))) {
            local_uncertified_store(id, remainder);
            work_counts_atomic_add(RIGID_EXHAUSTED_SWEEPS, 1);
            uint pair = local_witness_load(id);
            limit_a_store(id, pair != NONE ? pair_a_load(pair) : id);
            limit_b_store(id, pair != NONE ? pair_b_load(pair) : NONE);
            step = local_left_load(id); remainder = 0.;
        }
        local_step_store(id, step);
        local_left_store(id, remainder);
    }
    rows[lane] = peak;
    AllMemoryBarrierWithGroupSync();
    if (lane == 0) {
        for (uint i = 1; i < lanes; ++i) peak = max(peak, rows[i]);
        uint sweeps = work_counts_load(RIGID_SWEEPS) + 1; work_counts_store(RIGID_SWEEPS, sweeps);
        work_counts_store(RIGID_MAX_SWEEPS, max(work_counts_load(RIGID_MAX_SWEEPS), sweeps));
        work_counts_store(RIGID_MAX_PAIRS, max(work_counts_load(RIGID_MAX_PAIRS), count));
        work_counts_store(RIGID_MAX_COLOURS, max(work_counts_load(RIGID_MAX_COLOURS), colour_count_load(0)));
        work_counts_store(RIGID_MAX_LOCAL_SWEEPS, max(work_counts_load(RIGID_MAX_LOCAL_SWEEPS), peak));
    }
    GroupMemoryBarrierWithGroupSync();

    float maxLeft = 0.;
    for (uint id = lane; id < tube_lower_count; id += lanes) {
        if (inverse_mass_load(id) == 0.) continue;
        uint root = parent_load(id);
        local_reset_store(id, 0);
        if (root == sgMergingA || root == sgMergingB) {
            event_epoch_store(id, event_epoch_load(id) + 1);
            parent_store(id, min(sgMergingA, sgMergingB)); local_left_store(id, ctx.dt);
            local_step_store(id, 0.); local_uncertified_store(id, 0.); local_sweeps_store(id, 0);
            limit_a_store(id, NONE); limit_b_store(id, NONE); local_reset_store(id, 1);
            maxLeft = ctx.dt;
        } else {
            float remainder = local_left_load(root);
            if (id != root) {
                local_left_store(id, remainder); local_step_store(id, local_step_load(root));
                local_uncertified_store(id, local_uncertified_load(root));
            }
            maxLeft = max(maxLeft, remainder);
        }
    }
    words[lane] = asuint(maxLeft);
    AllMemoryBarrierWithGroupSync();
    if (lane == 0) {
        for (uint i = 1; i < lanes; ++i) maxLeft = max(maxLeft, asfloat(words[i]));
        remaining_store(0, maxLeft);
        advance_store(0, 1.);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint id = lane; id < tube_lower_count; id += lanes) {
        float rem = local_left_load(id);
        local_active_store(id, rem > 0. ? 1 : 0);
    }
}

void compute(ComputeContext ctx, Inputs inputs) {
    uint gid = ctx.id.x, lane = gid % 64;
    if (inputs.operation == 0) { begin(ctx, inputs); return; }

    // Operation 1 with lanes > 1: single-WG choose_advance (small scenes / stage fixtures).
    if (inputs.operation == 1 && inputs.lanes > 1) { chooseSingleWG(ctx, inputs); return; }

    // Operation 2: single-thread finish_tick (small scenes / stage fixtures).
    if (inputs.operation == 2) {
        if (gid != 0) return;
        if (work_counts_load(RIGID_EXHAUSTED_SWEEPS) == 0) {
            remaining_store(0, 0.); advance_store(0, 0.);
            return;
        }
        uint exhausted = 0;
        for (uint id = 0; id < tube_lower_count; ++id) {
            if (local_uncertified_load(id) <= 0. || inverse_mass_load(id) == 0. || parent_load(id) != id) continue;
            ++exhausted;
            if (ccd_status_load(RIGID_EXHAUSTED) == NONE) {
                ccd_status_store(RIGID_EXHAUSTED_ROOT, id);
                ccd_status_store(RIGID_UNCERTIFIED_SECONDS, asuint(local_uncertified_load(id)));
            }
            notice(RIGID_EXHAUSTED, ctx.frame, limit_a_load(id), limit_b_load(id), 1);
        }
        work_counts_store(RIGID_EXHAUSTED_SWEEPS, exhausted);
        remaining_store(0, 0.); advance_store(0, 0.);
        return;
    }

    // Operation 16: multi-WG finish_tick scan (early-returns on non-exhausted ticks).
    if (inputs.operation == 16) {
        if (work_counts_load(RIGID_EXHAUSTED_SWEEPS) == 0) return;
        uint localCount = 0;
        uint minRoot = NONE;
        if (gid < tube_lower_count && local_uncertified_load(gid) > 0. && inverse_mass_load(gid) > 0. && parent_load(gid) == gid) {
            localCount = 1;
            minRoot = gid;
        }
        words[lane] = localCount;
        rows[lane] = minRoot;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 32; step > 0; step >>= 1) {
            if (lane < step) {
                words[lane] += words[lane + step];
                rows[lane] = min(rows[lane], rows[lane + step]);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0 && words[0] != 0) {
            clock_scratch_atomic_add(CLOCK_EXHAUSTED_COUNT, words[0]);
            clock_scratch_atomic_min(CLOCK_EXHAUSTED_MIN_ROOT, rows[0]);
        }
        return;
    }

    // Operation 17: finish_tick commit (1 thread, tagged with sim_receipt).
    if (inputs.operation == 17) {
        if (gid != 0) return;
        uint exhausted = clock_scratch_load(CLOCK_EXHAUSTED_COUNT);
        if (exhausted != 0) {
            uint root = clock_scratch_load(CLOCK_EXHAUSTED_MIN_ROOT);
            if (ccd_status_load(RIGID_EXHAUSTED) == NONE) {
                ccd_status_store(RIGID_EXHAUSTED_ROOT, root);
                ccd_status_store(RIGID_UNCERTIFIED_SECONDS, asuint(local_uncertified_load(root)));
            }
            notice(RIGID_EXHAUSTED, ctx.frame, limit_a_load(root), limit_b_load(root), exhausted);
        }
        work_counts_store(RIGID_EXHAUSTED_SWEEPS, exhausted);
        remaining_store(0, 0.);
        advance_store(0, 0.);
        return;
    }

    // Operation 10: choose_init (multi-WG over tube_lower_count).
    if (inputs.operation == 10) {
        float left = remaining_load(0);
        uint count = required_load(0);
        bool bad = left <= 0. || count > inputs.pair_capacity || ccd_status_load(RIGID_FAIL_TICK) != NONE;
        if (gid == 0) {
            clock_scratch_store(CLOCK_FAILED, bad ? 1u : 0u);
            if (left <= 0.) {
                advance_store(0, 0.);
            } else if (bad) {
                if (ccd_status_load(RIGID_FAIL_TICK) == NONE) {
                    ccd_status_store(RIGID_FAIL_TICK, ctx.frame);
                    ccd_status_store(RIGID_FAIL_BODY, NONE);
                    ccd_status_store(RIGID_FAIL_CODE, 0);
                    ccd_status_store(RIGID_FAIL_REQUIRED, count);
                }
                remaining_store(0, 0.);
                advance_store(0, 0.);
            } else {
                clock_scratch_store(CLOCK_MERGE_TIME, asuint(3.4028234e38));
                clock_scratch_store(CLOCK_MERGE_ROW, NONE);
                clock_scratch_store(CLOCK_PEAK_SWEEPS, 0u);
                clock_scratch_store(CLOCK_MAX_LEFT, 0u);
            }
        }
        if (!bad && gid < tube_lower_count) {
            if (local_active_load(gid) == 0) local_step_store(gid, 0.);
            local_bound_store(gid, min(asuint(local_left_load(gid)), pin_horizon_load(gid)));
            pin_horizon_store(gid, asuint(ctx.dt));
            local_witness_store(gid, NONE);
        }
        return;
    }

    if (clock_scratch_load(CLOCK_FAILED) != 0) return;
    uint count = required_load(0);

    // Operation 11: choose_bounds (multi-WG over pair_lanes).
    if (inputs.operation == 11) {
        float mergeTime = 3.4028234e38;
        uint stride = max(inputs.lanes, 1u);
        for (uint pair = gid; pair < count; pair += stride) {
            uint a = pair_a_load(pair), b = pair_b_load(pair);
            bool da = inverse_mass_load(a) > 0., db = inverse_mass_load(b) > 0.;
            uint ra = parent_load(a), rb = parent_load(b);
            if (da && db && ra != rb) {
                mergeTime = min(mergeTime, firstOverlap(a, b, ctx.dt));
            } else {
                uint root = da ? ra : rb;
                if (local_active_load(root) != 0) {
                    float safe = safe_interval_load(pair);
                    if (safe < asfloat(local_bound_load(root)))
                        local_bound_atomic_min(root, asuint(safe));
                }
            }
        }
        if (mergeTime <= 0.) mergeTime = 0.;
        words[lane] = asuint(mergeTime);
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 32; step > 0; step >>= 1) {
            if (lane < step) words[lane] = min(words[lane], words[lane + step]);
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0 && words[0] != asuint(3.4028234e38))
            clock_scratch_atomic_min(CLOCK_MERGE_TIME, words[0]);
        return;
    }

    // Operation 12: choose_witness (multi-WG over pair_lanes).
    if (inputs.operation == 12) {
        uint minTimeWord = clock_scratch_load(CLOCK_MERGE_TIME);
        bool hasMerge = minTimeWord != asuint(3.4028234e38);
        uint bestRow = NONE;
        uint stride = max(inputs.lanes, 1u);
        for (uint pair = gid; pair < count; pair += stride) {
            uint a = pair_a_load(pair), b = pair_b_load(pair);
            bool da = inverse_mass_load(a) > 0., db = inverse_mass_load(b) > 0.;
            uint ra = parent_load(a), rb = parent_load(b);
            if (da && db && ra != rb) {
                if (hasMerge) {
                    float t = firstOverlap(a, b, ctx.dt);
                    if (t <= 0.) t = 0.;
                    if (asuint(t) == minTimeWord) bestRow = min(bestRow, pair);
                }
            } else {
                uint root = da ? ra : rb;
                if (local_active_load(root) != 0) {
                    uint bound = local_bound_load(root);
                    if (bound < asuint(local_left_load(root)) && asuint(safe_interval_load(pair)) == bound)
                        local_witness_atomic_min(root, pair);
                }
            }
        }
        if (hasMerge) {
            rows[lane] = bestRow;
            GroupMemoryBarrierWithGroupSync();
            for (uint step = 32; step > 0; step >>= 1) {
                if (lane < step) rows[lane] = min(rows[lane], rows[lane + step]);
                GroupMemoryBarrierWithGroupSync();
            }
            if (lane == 0 && rows[0] != NONE)
                clock_scratch_atomic_min(CLOCK_MERGE_ROW, rows[0]);
        }
        return;
    }

    uint mergeRow = clock_scratch_load(CLOCK_MERGE_ROW);
    uint mergingA = NONE, mergingB = NONE;
    if (mergeRow != NONE) {
        mergingA = parent_load(pair_a_load(mergeRow));
        mergingB = parent_load(pair_b_load(mergeRow));
    }

    // Operation 13: choose_roots (multi-WG over tube_lower_count).
    if (inputs.operation == 13) {
        uint peak = 0;
        if (gid < tube_lower_count && parent_load(gid) == gid && inverse_mass_load(gid) > 0. && local_active_load(gid) != 0 && gid != mergingA && gid != mergingB) {
            float step = asfloat(local_bound_load(gid));
            float horizon = local_left_load(gid);
            float remainder = horizon - step;
            uint sweeps = local_sweeps_load(gid) + 1;
            local_sweeps_store(gid, sweeps);
            peak = sweeps;
            bool refined = local_reset_load(gid) == 0 && sweeps > 1 && ctx.dt + local_step_load(gid) == ctx.dt;
            if (remainder > 0. && (sweeps >= inputs.sweep_cap || (refined && remainder == horizon))) {
                local_uncertified_store(gid, remainder);
                work_counts_atomic_add(RIGID_EXHAUSTED_SWEEPS, 1);
                uint pair = local_witness_load(gid);
                limit_a_store(gid, pair != NONE ? pair_a_load(pair) : gid);
                limit_b_store(gid, pair != NONE ? pair_b_load(pair) : NONE);
                step = local_left_load(gid);
                remainder = 0.;
            }
            local_step_store(gid, step);
            local_left_store(gid, remainder);
        }
        rows[lane] = peak;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 32; step > 0; step >>= 1) {
            if (lane < step) rows[lane] = max(rows[lane], rows[lane + step]);
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0 && rows[0] != 0) clock_scratch_atomic_max(CLOCK_PEAK_SWEEPS, rows[0]);
        return;
    }

    // Operation 14: choose_broadcast (multi-WG over tube_lower_count).
    if (inputs.operation == 14) {
        float maxLeft = 0.;
        if (gid < tube_lower_count) {
            if (inverse_mass_load(gid) > 0.) {
                uint root = parent_load(gid);
                local_reset_store(gid, 0);
                if (root == mergingA || root == mergingB) {
                    event_epoch_store(gid, event_epoch_load(gid) + 1);
                    parent_store(gid, min(mergingA, mergingB));
                    local_left_store(gid, ctx.dt);
                    local_step_store(gid, 0.);
                    local_uncertified_store(gid, 0.);
                    local_sweeps_store(gid, 0);
                    limit_a_store(gid, NONE);
                    limit_b_store(gid, NONE);
                    local_reset_store(gid, 1);
                    maxLeft = ctx.dt;
                } else {
                    float remainder = local_left_load(root);
                    if (gid != root) {
                        local_left_store(gid, remainder);
                        local_step_store(gid, local_step_load(root));
                        local_uncertified_store(gid, local_uncertified_load(root));
                    }
                    maxLeft = remainder;
                }
            }
            float rem = local_left_load(gid);
            local_active_store(gid, rem > 0. ? 1 : 0);
        }
        if (maxLeft <= 0.) maxLeft = 0.;
        words[lane] = asuint(maxLeft);
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 32; step > 0; step >>= 1) {
            if (lane < step) words[lane] = max(words[lane], words[lane + step]);
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0 && words[0] != 0) clock_scratch_atomic_max(CLOCK_MAX_LEFT, words[0]);
        return;
    }

    // Operation 1 with lanes == 1: choose_advance publish (1 thread).
    if (gid != 0) return;
    if (mergeRow != NONE) {
        graph_cache_store(1, 0);
        work_counts_store(RIGID_MERGES, work_counts_load(RIGID_MERGES) + 1);
    }
    uint peak = clock_scratch_load(CLOCK_PEAK_SWEEPS);
    uint sweeps = work_counts_load(RIGID_SWEEPS) + 1;
    work_counts_store(RIGID_SWEEPS, sweeps);
    work_counts_store(RIGID_MAX_SWEEPS, max(work_counts_load(RIGID_MAX_SWEEPS), sweeps));
    work_counts_store(RIGID_MAX_PAIRS, max(work_counts_load(RIGID_MAX_PAIRS), count));
    work_counts_store(RIGID_MAX_COLOURS, max(work_counts_load(RIGID_MAX_COLOURS), colour_count_load(0)));
    work_counts_store(RIGID_MAX_LOCAL_SWEEPS, max(work_counts_load(RIGID_MAX_LOCAL_SWEEPS), peak));
    remaining_store(0, asfloat(clock_scratch_load(CLOCK_MAX_LEFT)));
    advance_store(0, 1.);
}
