// Each contact proposes one free colour. Each writable endpoint votes for
// the lowest canonical pair in that colour. Two votes make a matching edge.
struct Inputs {
    uint phase; uint round_index; uint lanes; uint pair_capacity;
    uint min_rows; uint body_count; uint indirect_slot;
};
static const uint palette = 32;
static const uint pending = 0x80000000;
static const uint empty = 0xffffffff;
static const uint MAX_GROUPS = 65535;

// dense_counts layout (104 words):
//   0..32:  pair count per colour
//   32:     overflow root count
//   33..65: exclusive prefix offsets into dense_pairs per colour
//   65..97: atomic scatter cursors per colour
//   97:     dense root count
//   98:     unresolved dense pair count after the last accept pass
static const uint DENSE_OVERFLOW = 32;
static const uint DENSE_OFFSETS = 33;
static const uint DENSE_CURSORS = 65;
static const uint DENSE_ROOT_COUNT = 97;
static const uint DENSE_UNRESOLVED = 98;
static const uint DENSE_PLAN_MASK = 99;
static const uint DENSE_PLAN_FLAGS = 100;
static const uint DENSE_COUNTS_LEN = 104;

// dense_dispatch indirect slots (106 triples = 318 u32s):
//   0..32:   warm/iterate colour 0..31
//   32:      warm/iterate overflow colour 32
//   33..65:  physical/capture colour 0..31
//   65:      physical/capture overflow colour 32
//   66:      dense_colour clear (active * 32)
//   67:      dense_colour pair loop (propose, accept, pack)
//   68:      dense_colour residual (finishColouring)
//   69:      dense_colour extra-round pair loop
//   70:      dense_colour extra-round clear
//   71:      dense_colour impact/depth scan
//   72..104: split-impulse push colour 0..31
//   104:     split-impulse push overflow colour 32
//   105:     split-impulse push prep (save physical velocities & zero push impulses)
static const uint DENSE_FLAG_IMPACT = 1u;
static const uint DENSE_FLAG_PUSH = 2u;
static const uint SLOT_CLEAR = 66;
static const uint SLOT_PAIRS = 67;
static const uint SLOT_RESIDUAL = 68;
static const uint SLOT_EXTRA_PAIRS = 69;
static const uint SLOT_EXTRA_CLEAR = 70;
static const uint SLOT_IMPACT = 71;
static const uint SLOT_PUSH_BASE = 72;
static const uint SLOT_PUSH_PREP = 105;
static const uint DISPATCH_SLOTS = 106;

uint priorityHash(uint value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    return value ^ (value >> 15);
}

uint groupsFor(uint n) {
    return n == 0 ? 0u : min((n + 63u) / 64u, MAX_GROUPS);
}

void storeDispatch(uint slot, uint gx) {
    dense_dispatch_store(3 * slot + 0, gx);
    dense_dispatch_store(3 * slot + 1, 1u);
    dense_dispatch_store(3 * slot + 2, 1u);
}

groupshared uint remainingRows[64];
groupshared uint usedByTail;
groupshared uint flagA[64], flagB[64], flagC[64];

// A high-degree body may exhaust the device-wide palette. Recolour the
// remaining edges in canonical order and pack disjoint edges together so a
// workgroup can process a whole overflow colour concurrently.
void packOverflow(uint first, uint count) {
    uint batch = 1, colours = 0;
    for (uint i = 0; i < count; ++i) {
        uint pair = colour_end_load(first+i);
        uint a = pair_a_load(pair), b = pair_b_load(pair);
        bool wa = inverse_mass_load(a)>0, wb = inverse_mass_load(b)>0;
        uint ma = wa && batch_load(a)==batch ? mask_load(a) : 0;
        uint mb = wb && batch_load(b)==batch ? mask_load(b) : 0;
        uint c = chooseColour(batch,ma,mb) - 32;
        if (wa) { mask_store(a,ma); batch_store(a,batch); }
        if (wb) { mask_store(b,mb); batch_store(b,batch); }
        colour_store(pair,palette+c);
        while (colours<=c) colour_sizes_store(first+colours++,0);
        colour_sizes_store(first+c,colour_sizes_load(first+c)+1);
    }
    uint offset=first;
    for (uint c=0; c<colours; ++c) {
        colour_offsets_store(first+c,offset);
        offset+=colour_sizes_load(first+c);
    }
    for (uint i=0; i<count; ++i) {
        uint pair=colour_end_load(first+i), c=first+colour_load(pair)-palette;
        uint dest=colour_offsets_load(c);
        island_pairs_store(dest,pair);
        colour_offsets_store(c,dest+1);
    }
    colour_count_atomic_max(0,palette+colours);
}

// Compact unresolved votes in pair order. Each lane owns one contiguous
// slice. A prefix across the 64 slice counts preserves the original order.
void finishColouring(uint root, uint lane, uint minRows, uint bodyCount) {
    uint size = island_size_load(root);
    if (size <= minRows) return;
    uint first = island_first_load(root);
    uint span = (size + 63) / 64;
    uint begin = min(lane * span,size), end = min(begin + span,size);
    uint n = 0;
    for (uint i = begin; i < end; ++i)
        if (colour_load(colour_pairs_load(first+i)) == empty) ++n;
    remainingRows[lane] = n;
    GroupMemoryBarrierWithGroupSync();
    uint offset = 0;
    for (uint j = 0; j < lane; ++j) offset += remainingRows[j];
    for (uint i = begin; i < end; ++i) {
        uint pair = colour_pairs_load(first+i);
        if (colour_load(pair) == empty) island_pairs_store(first+offset++,pair);
    }
    AllMemoryBarrierWithGroupSync();
    if (lane == 0) {
        n = 0;
        for (uint j = 0; j < 64; ++j) n += remainingRows[j];
        uint residual = 0, used = 0;
        for (uint j = 0; j < n; ++j) {
            uint pair = island_pairs_load(first+j);
            uint a = pair_a_load(pair), b = pair_b_load(pair);
            bool wa = inverse_mass_load(a)>0, wb = inverse_mass_load(b)>0;
            uint ma = wa ? mask_load(a) : 0, mb = wb ? mask_load(b) : 0;
            uint free = ~(ma | mb);
            if (free == 0) {
                colour_end_store(first+residual++,pair);
            } else {
                uint c = firstbitlow(free), bit = 1u << c;
                if (wa) mask_store(a,ma | bit);
                if (wb) mask_store(b,mb | bit);
                colour_store(pair,c);
                dense_counts_atomic_add(c, 1);
                used |= bit;
            }
        }
        if (residual != 0) {
            packOverflow(first,residual);
            uint slot = dense_counts_atomic_add(DENSE_OVERFLOW, 1);
            dense_roots_store(bodyCount + slot, root);
        }
        colour_end_store(first,residual);
        usedByTail = used;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < palette && (usedByTail & (1u << lane)) != 0) {
        colour_count_atomic_max(0,lane+1);
    }
}

void compute(ComputeContext ctx, Inputs inputs) {
    uint i = ctx.id.x;
    uint count = required_load(0);
    bool valid = remaining_load(0) > 0. && count <= inputs.pair_capacity;

    // Direct setup phases (9..15): populate dense_roots, dense_counts and dense_dispatch.
    if (inputs.phase == 9) {
        uint lane = i;
        if (!valid) {
            for (uint s = lane; s < DISPATCH_SLOTS; s += 64) storeDispatch(s, 0);
            return;
        }
        if (graph_cache_load(0) == 0) {
            for (uint k = lane; k < DENSE_COUNTS_LEN; k += 64) dense_counts_store(k, 0);
        }
        return;
    }
    if (inputs.phase == 10) {
        if (!valid || graph_cache_load(0) != 0) return;
        if (i < inputs.body_count && island_size_load(i) > inputs.min_rows) {
            uint slot = dense_counts_atomic_add(DENSE_ROOT_COUNT, 1);
            dense_roots_store(slot, i);
        }
        return;
    }
    if (inputs.phase == 11) {
        uint lane = i;
        uint rootCount = valid ? dense_counts_load(DENSE_ROOT_COUNT) : 0;
        bool needColour = valid && graph_cache_load(0) == 0 && rootCount > 0;
        for (uint k = lane; k < rootCount; k += 64) dense_impact_store(dense_roots_load(k), 0);
        if (lane == 0) {
            storeDispatch(SLOT_CLEAR, needColour ? groupsFor(inputs.body_count * palette) : 0u);
            storeDispatch(SLOT_PAIRS, needColour ? groupsFor(count) : 0u);
            storeDispatch(SLOT_RESIDUAL, 0u);
            storeDispatch(SLOT_EXTRA_PAIRS, 0u);
            storeDispatch(SLOT_EXTRA_CLEAR, 0u);
            storeDispatch(SLOT_IMPACT, (valid && rootCount > 0) ? groupsFor(count) : 0u);
        }
        return;
    }
    if (inputs.phase == 12) {
        if (i != 0) return;
        uint rootCount = valid ? dense_counts_load(DENSE_ROOT_COUNT) : 0;
        bool extra = valid && graph_cache_load(0) == 0 && rootCount > 0 && dense_counts_load(DENSE_UNRESOLVED) > 0;
        storeDispatch(SLOT_EXTRA_CLEAR, extra ? groupsFor(inputs.body_count * palette) : 0u);
        storeDispatch(SLOT_EXTRA_PAIRS, extra ? groupsFor(count) : 0u);
        return;
    }
    if (inputs.phase == 13) {
        if (i != 0) return;
        uint rootCount = valid ? dense_counts_load(DENSE_ROOT_COUNT) : 0;
        bool needRes = valid && graph_cache_load(0) == 0 && rootCount > 0 && dense_counts_load(DENSE_UNRESOLVED) > 0;
        storeDispatch(SLOT_RESIDUAL, needRes ? min(rootCount, MAX_GROUPS) : 0u);
        return;
    }
    if (inputs.phase == 14) {
        if (i != 0 || !valid || graph_cache_load(0) != 0) return;
        if (dense_counts_load(DENSE_ROOT_COUNT) == 0) return;
        uint off = 0;
        for (uint c = 0; c < palette; ++c) {
            dense_counts_store(DENSE_OFFSETS + c, off);
            dense_counts_store(DENSE_CURSORS + c, off);
            off += dense_counts_load(c);
        }
        return;
    }
    if (inputs.phase == 15) {
        uint lane = i;
        uint rootCount = valid ? dense_counts_load(DENSE_ROOT_COUNT) : 0;
        uint awake = 0, impact = 0, push = 0;
        for (uint k = lane; k < rootCount; k += 64) {
            uint root = dense_roots_load(k);
            if (local_active_load(root) != 0 && asleep_load(root) == 0) {
                awake = 1;
                uint f = dense_impact_load(root);
                if ((f & DENSE_FLAG_IMPACT) != 0u) impact = 1;
                if ((f & DENSE_FLAG_PUSH) != 0u) push = 1;
            }
        }
        flagA[lane] = awake;
        flagB[lane] = impact;
        flagC[lane] = push;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 32; step > 0; step >>= 1) {
            if (lane < step) {
                flagA[lane] |= flagA[lane + step];
                flagB[lane] |= flagB[lane + step];
                flagC[lane] |= flagC[lane + step];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        uint anyAwake = flagA[0];
        uint anyImpact = flagB[0];
        uint anyPush = flagC[0];
        uint colourBit = 0;
        if (lane < palette) {
            uint cCount = anyAwake != 0 ? dense_counts_load(lane) : 0u;
            uint gx = groupsFor(cCount);
            if (cCount != 0) colourBit = 1u << lane;
            storeDispatch(lane, gx);
            storeDispatch(33 + lane, anyImpact != 0 ? gx : 0u);
            storeDispatch(SLOT_PUSH_BASE + lane, anyPush != 0 ? gx : 0u);
        } else if (lane == palette) {
            uint ov = anyAwake != 0 ? min(dense_counts_load(DENSE_OVERFLOW), MAX_GROUPS) : 0u;
            storeDispatch(palette, ov);
            storeDispatch(33 + palette, anyImpact != 0 ? ov : 0u);
            storeDispatch(SLOT_PUSH_BASE + palette, anyPush != 0 ? ov : 0u);
        } else if (lane == palette + 1) {
            storeDispatch(SLOT_PUSH_PREP, anyPush != 0 ? groupsFor(max(inputs.body_count, count)) : 0u);
        }
        flagA[lane] = colourBit;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 32; step > 0; step >>= 1) {
            if (lane < step) flagA[lane] |= flagA[lane + step];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0) {
            uint ov = anyAwake != 0 ? dense_counts_load(DENSE_OVERFLOW) : 0u;
            uint flags = (ov != 0 ? 1u : 0u) | (anyImpact != 0 ? 2u : 0u) | (anyPush != 0 ? 4u : 0u);
            dense_counts_store(DENSE_PLAN_MASK, flagA[0]);
            dense_counts_store(DENSE_PLAN_FLAGS, flags);
        }
        return;
    }

    if (!valid) return;

    // Phase 6: multi-workgroup impact & penetration scan over dense pairs (runs even when graph_cache != 0).
    if (inputs.phase == 6) {
        uint stride = groupsFor(count) * 64u;
        if (stride == 0) return;
        for (uint pair = i; pair < count; pair += stride) {
            uint pts = contact_count_load(pair);
            if (pts == 0 || speculative_load(pair) != 0) continue;
            uint a = pair_a_load(pair), b = pair_b_load(pair);
            uint root = parent_load(inverse_mass_load(a) > 0 ? a : b);
            if (island_size_load(root) <= inputs.min_rows) continue;
            uint flags = impact_onset_load(pair) != 0 ? DENSE_FLAG_IMPACT : 0u;
            for (uint k = 0; k < pts; ++k) {
                float2 ts = target_speed_load(4u * pair + k);
                if (ts.y > max(0., ts.x) + 1e-6) { flags |= DENSE_FLAG_PUSH; break; }
            }
            if (flags != 0u) dense_impact_atomic_or(root, flags);
        }
        return;
    }

    if (graph_cache_load(0) != 0) return;

    if (inputs.phase == 0) {
        uint total = inputs.body_count * palette;
        uint stride = groupsFor(total) * 64u;
        if (stride == 0) return;
        if (i == 0) dense_counts_store(DENSE_UNRESOLVED, 0);
        for (uint idx = i; idx < total; idx += stride) colour_claims_store(idx, empty);
        return;
    }
    if (inputs.phase == 3) {
        uint rootCount = dense_counts_load(DENSE_ROOT_COUNT);
        uint lane = i % 64;
        for (uint wg = i / 64; wg < rootCount; wg += MAX_GROUPS) {
            finishColouring(dense_roots_load(wg), lane, inputs.min_rows, inputs.body_count);
        }
        return;
    }

    uint stride = groupsFor(count) * 64u;
    if (stride == 0) return;
    for (uint pair = i; pair < count; pair += stride) {
        if (contact_count_load(pair) == 0) continue;
        uint a = pair_a_load(pair), b = pair_b_load(pair);
        bool wa = inverse_mass_load(a) > 0, wb = inverse_mass_load(b) > 0;
        uint root = parent_load(wa ? a : b);
        if (island_size_load(root) <= inputs.min_rows) continue;
        uint c = colour_load(pair);
        if (inputs.phase == 5) {
            // Compact pairs of each colour into dense_pairs[offsets[c] .. offsets[c] + counts[c]].
            // Pairs within one colour touch disjoint writable bodies, so order within a colour is invariant.
            if (c < palette) {
                uint dst = dense_counts_atomic_add(DENSE_CURSORS + c, 1);
                dense_pairs_store(dst, pair);
            }
        } else if (inputs.phase == 1) {
            if (inputs.round_index != 0 && c != empty) continue;
            uint used = (wa ? mask_load(a) : 0) | (wb ? mask_load(b) : 0);
            uint available = ~used;
            if (available == 0) { colour_store(pair, empty); continue; }
            if (inputs.round_index == 0) {
                uint start = priorityHash(pair) % 6u;
                uint tail = available & (0xffffffffu << start);
                c = firstbitlow(tail != 0 ? tail : available);
            } else {
                c = firstbitlow(available);
            }
            colour_store(pair, pending | c);
            if (wa) colour_claims_atomic_min(a * palette + c, pair);
            if (wb) colour_claims_atomic_min(b * palette + c, pair);
        } else if (c == empty) {
            dense_counts_atomic_add(DENSE_UNRESOLVED, 1);
        } else if ((c & pending) != 0) {
            c &= ~pending;
            if ((wa && colour_claims_load(a * palette + c) != pair) ||
                (wb && colour_claims_load(b * palette + c) != pair)) {
                colour_store(pair, empty);
                dense_counts_atomic_add(DENSE_UNRESOLVED, 1);
                continue;
            }
            if (wa) mask_atomic_or(a, 1u << c);
            if (wb) mask_atomic_or(b, 1u << c);
            colour_store(pair, c);
            dense_counts_atomic_add(c, 1);
            colour_count_atomic_max(0, c + 1);
        }
    }
}
