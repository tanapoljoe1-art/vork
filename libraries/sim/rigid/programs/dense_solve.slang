// One dispatch boundary orders all writes of the preceding colour. The
// overflow colours run in order within each island after the parallel batches.
struct Inputs {
    uint pair_capacity; uint lanes; uint colour_index; uint warm_start;
    uint min_rows; uint physical; uint capture; uint indirect_slot;
    uint push = 0;
};
static const uint MAX_GROUPS = 65535;
static const uint DENSE_OVERFLOW = 32;
static const uint DENSE_OFFSETS = 33;
static const uint DENSE_FLAG_IMPACT = 1u;
static const uint DENSE_FLAG_PUSH = 2u;

bool isRefine(uint root, float dt) {
    return local_sweeps_load(root) > 0 && local_reset_load(root) == 0 && dt + local_step_load(root) == dt;
}

bool solving(uint root, Inputs inputs, float dt, out bool refine) {
    refine = isRefine(root, dt);
    return (inputs.physical == 0 || (dense_impact_load(root) & DENSE_FLAG_IMPACT) != 0u)
        && local_active_load(root) != 0 && asleep_load(root) == 0
        && !(refine && inputs.warm_start != 0);
}

bool solvingPush(uint root, float dt) {
    return !isRefine(root, dt)
        && (dense_impact_load(root) & DENSE_FLAG_PUSH) != 0u
        && local_active_load(root) != 0 && asleep_load(root) == 0;
}

void solveDensePair(float dt, uint pair, Inputs inputs, bool refine) {
    // Always solve dense contact velocities at pure physical targets (targets.x);
    // excess penetration beyond slop is recovered velocity-free in the push pass.
    solvePair(dt, pair, inputs.warm_start != 0, refine, true);
    if (inputs.capture != 0 && impact_onset_load(pair) != 0) {
        for (uint k = 0; k < contact_count_load(pair); ++k) {
            uint slot = 4 * pair + k;
            impact_impulse_store(slot, float4(tangent_impulse_load(slot), normal_impulse_load(slot)));
        }
    }
}

void compute(ComputeContext ctx, Inputs inputs) {
    uint count = required_load(0), c = inputs.colour_index;
    if (remaining_load(0) <= 0. || count > inputs.pair_capacity) return;
    if (inputs.push == 2u) {
        uint total = max(inputs.lanes, count);
        uint stride = min((total + 63u) / 64u, MAX_GROUPS) * 64u;
        if (stride == 0u) return;
        for (uint body = ctx.id.x; body < inputs.lanes; body += stride) {
            if (inverse_mass_load(body) <= 0.) continue;
            uint root = parent_load(body);
            if (island_size_load(root) <= inputs.min_rows || !solvingPush(root, ctx.dt)) continue;
            physical_velocity_store(body, velocity_load(body));
            physical_spin_store(body, angular_velocity_load(body));
            has_push_store(body, 1u);
        }
        for (uint pair = ctx.id.x; pair < count; pair += stride) {
            uint pts = contact_count_load(pair);
            if (pts == 0 || speculative_load(pair) != 0) continue;
            uint a = pair_a_load(pair), b = pair_b_load(pair);
            uint root = parent_load(inverse_mass_load(a) > 0 ? a : b);
            if (island_size_load(root) <= inputs.min_rows || !solvingPush(root, ctx.dt)) continue;
            for (uint k = 0; k < pts; ++k) {
                uint slot = 4u * pair + k;
                target_speed_store(slot, float2(0., target_speed_load(slot).y));
            }
        }
        return;
    }
    bool refine;
    if (c == 32) {
        uint ov = dense_counts_load(DENSE_OVERFLOW);
        uint lane = ctx.id.x % 64;
        for (uint wg = ctx.id.x / 64; wg < ov; wg += MAX_GROUPS) {
            uint root = dense_roots_load(inputs.lanes + wg);
            if (island_size_load(root) <= inputs.min_rows) continue;
            if (inputs.push != 0u) {
                if (!solvingPush(root, ctx.dt)) continue;
            } else if (!solving(root, inputs, ctx.dt, refine)) continue;
            uint first = island_first_load(root), n = colour_end_load(first);
            uint cursor = first, colour = 0;
            while (cursor < first + n) {
                uint end = colour_offsets_load(first + colour++);
                for (uint i = cursor + lane; i < end; i += 64) {
                    uint pair = island_pairs_load(i);
                    if (inputs.push != 0u) solvePushPair(ctx.dt, pair);
                    else solveDensePair(ctx.dt, pair, inputs, refine);
                }
                DeviceMemoryBarrierWithGroupSync();
                cursor = end;
            }
        }
        return;
    }
    uint n = dense_counts_load(c);
    if (n == 0) return;
    uint base = dense_counts_load(DENSE_OFFSETS + c);
    uint stride = min((n + 63u) / 64u, MAX_GROUPS) * 64u;
    for (uint idx = ctx.id.x; idx < n; idx += stride) {
        uint pair = dense_pairs_load(base + idx);
        uint a = pair_a_load(pair), b = pair_b_load(pair);
        uint root = parent_load(inverse_mass_load(a) > 0 ? a : b);
        if (inputs.push != 0u) {
            if (solvingPush(root, ctx.dt)) solvePushPair(ctx.dt, pair);
        } else if (solving(root, inputs, ctx.dt, refine)) {
            solveDensePair(ctx.dt, pair, inputs, refine);
        }
    }
}
