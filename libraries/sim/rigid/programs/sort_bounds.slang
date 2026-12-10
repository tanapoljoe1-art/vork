// Small scenes (<= BLOCK leaves) run a single-workgroup bitonic sort (phase 0).
// Larger scenes run an O(N) 30-bit 3D Morton code fixed-grid 4-bit GPU radix
// sort (phases 1..7) over 0..body_count, keeping body-ID order on ties and
// producing spatially compact 3D BVH subtrees in 8 coalesced passes.
struct Inputs {
    uint body_count; uint run; uint stride;
    uint phase = 0; uint shift = 0; uint groups = 1;
};

static const uint BLOCK = 1024;
// Four 1,024-word arrays fit the portable 16 KiB workgroup storage budget.
// Radix phases reuse these arrays as uint scratch without exceeding 16 KiB.
groupshared uint ids[BLOCK];
groupshared uint keyX[BLOCK];
groupshared uint keyZ[BLOCK];
groupshared uint keyY[BLOCK];

float3 centre(uint id) {
    if (id == 0xffffffff) return float3(0);
    return 0.5 * swept_min_load(id) + 0.5 * swept_max_load(id);
}

bool precedes(uint a, float3 ca, uint b, float3 cb) {
    if (a == 0xffffffff || b == 0xffffffff) return a < b;
    if (ca.x != cb.x) return ca.x < cb.x;
    if (ca.z != cb.z) return ca.z < cb.z;
    if (ca.y != cb.y) return ca.y < cb.y;
    return a < b;
}

uint floatToOrdered(float f) {
    uint u = asuint(f);
    return (u & 0x80000000u) != 0u ? ~u : (u ^ 0x80000000u);
}

float orderedToFloat(uint u) {
    return asfloat((u & 0x80000000u) != 0u ? (u ^ 0x80000000u) : ~u);
}

uint expandBits(uint v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

uint morton3D(float3 u) {
    uint3 q = min(uint3(clamp(u, float3(0.), float3(1.)) * 1023.0 + 0.5), uint3(1023u));
    return expandBits(q.x) | (expandBits(q.z) << 1) | (expandBits(q.y) << 2);
}

uint loadKey(uint idx, uint srcIsB) {
    return srcIsB != 0 ? offsets_load(idx) : counts_load(idx);
}

uint loadVal(uint idx, uint srcIsB) {
    return srcIsB != 0 ? support_order_load(idx) : sorted_load(idx);
}

void storeKV(uint idx, uint k, uint v, uint dstIsB) {
    if (dstIsB != 0) {
        offsets_store(idx, k);
        support_order_store(idx, v);
    } else {
        counts_store(idx, k);
        sorted_store(idx, v);
    }
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    // The query reports a heap that does not fit; sorting it would be wasted.
    uint leaves = heapLeaves(inputs.body_count, sorted_count);
    if (leaves == 0) return;

    uint gid = ctx.id.x;
    uint lane = gid % 64;
    uint wg = gid / 64;

    // Phase 0: small-scene single-workgroup bitonic sort (leaves <= BLOCK).
    if (inputs.phase == 0) {
        if (inputs.stride != 0) {
            if (gid >= leaves / 2) return;
            uint lower = 2 * gid - (gid % inputs.stride), upper = lower + inputs.stride;
            uint a = sorted_load(lower), b = sorted_load(upper);
            bool ascending = (lower & inputs.run) == 0;
            if (precedes(b, centre(b), a, centre(a)) == ascending) {
                sorted_store(lower, b);
                sorted_store(upper, a);
            }
            return;
        }
        uint size = min(leaves, BLOCK);
        uint first = wg * size;
        if (first >= leaves) return;
        for (uint i = lane; i < size; i += 64) {
            uint id = inputs.run != 0 ? sorted_load(first + i)
                    : first + i < inputs.body_count ? first + i : 0xffffffff;
            float3 c = centre(id);
            ids[i] = id;
            keyX[i] = asuint(c.x);
            keyZ[i] = asuint(c.z);
            keyY[i] = asuint(c.y);
        }
        GroupMemoryBarrierWithGroupSync();
        uint last = inputs.run != 0 ? inputs.run : size;
        for (uint run = inputs.run != 0 ? inputs.run : 2; run != 0 && run <= last; run <<= 1) {
            for (uint stride = min(run, size) / 2; stride > 0; stride /= 2) {
                for (uint pair = lane; pair < size / 2; pair += 64) {
                    uint lower = 2 * pair - (pair % stride), upper = lower + stride;
                    uint a = ids[lower], b = ids[upper];
                    float3 ca = float3(asfloat(keyX[lower]), asfloat(keyY[lower]), asfloat(keyZ[lower]));
                    float3 cb = float3(asfloat(keyX[upper]), asfloat(keyY[upper]), asfloat(keyZ[upper]));
                    bool ascending = ((first + lower) & run) == 0;
                    if (precedes(b, cb, a, ca) == ascending) {
                        ids[lower] = b; keyX[lower] = asuint(cb.x); keyY[lower] = asuint(cb.y); keyZ[lower] = asuint(cb.z);
                        ids[upper] = a; keyX[upper] = asuint(ca.x); keyY[upper] = asuint(ca.y); keyZ[upper] = asuint(ca.z);
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
        for (uint i = lane; i < size; i += 64) sorted_store(first + i, ids[i]);
        return;
    }

    // Phase 1: reset scene AABB scratch (1 thread).
    if (inputs.phase == 1) {
        if (gid == 0) {
            clock_scratch_store(0, 0xffffffffu);
            clock_scratch_store(1, 0xffffffffu);
            clock_scratch_store(2, 0xffffffffu);
            clock_scratch_store(3, 0u);
            clock_scratch_store(4, 0u);
            clock_scratch_store(5, 0u);
        }
        return;
    }

    // Phase 2: multi-WG scene AABB reduction over 0..body_count.
    if (inputs.phase == 2) {
        uint minX = 0xffffffffu, minY = 0xffffffffu, minZ = 0xffffffffu;
        uint maxX = 0u, maxY = 0u, maxZ = 0u;
        if (gid < inputs.body_count) {
            float3 c = centre(gid);
            if (all(isfinite(c))) {
                minX = maxX = floatToOrdered(c.x);
                minY = maxY = floatToOrdered(c.y);
                minZ = maxZ = floatToOrdered(c.z);
            }
        }
        keyX[lane] = minX; keyY[lane] = minY; keyZ[lane] = minZ;
        keyX[64 + lane] = maxX; keyY[64 + lane] = maxY; keyZ[64 + lane] = maxZ;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 32; step > 0; step >>= 1) {
            if (lane < step) {
                keyX[lane] = min(keyX[lane], keyX[lane + step]);
                keyY[lane] = min(keyY[lane], keyY[lane + step]);
                keyZ[lane] = min(keyZ[lane], keyZ[lane + step]);
                keyX[64 + lane] = max(keyX[64 + lane], keyX[64 + lane + step]);
                keyY[64 + lane] = max(keyY[64 + lane], keyY[64 + lane + step]);
                keyZ[64 + lane] = max(keyZ[64 + lane], keyZ[64 + lane + step]);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0 && keyX[0] != 0xffffffffu) {
            clock_scratch_atomic_min(0, keyX[0]);
            clock_scratch_atomic_min(1, keyY[0]);
            clock_scratch_atomic_min(2, keyZ[0]);
            clock_scratch_atomic_max(3, keyX[64]);
            clock_scratch_atomic_max(4, keyY[64]);
            clock_scratch_atomic_max(5, keyZ[64]);
        }
        return;
    }

    // Phase 3: quantize body centres to 30-bit Morton codes and pad trailing leaves.
    if (inputs.phase == 3) {
        if (gid >= leaves) return;
        if (gid >= inputs.body_count) {
            sorted_store(gid, 0xffffffffu);
            return;
        }
        uint hasBounds = clock_scratch_load(0) != 0xffffffffu ? 1u : 0u;
        float3 lo = hasBounds != 0u
            ? float3(orderedToFloat(clock_scratch_load(0)), orderedToFloat(clock_scratch_load(1)), orderedToFloat(clock_scratch_load(2)))
            : float3(0.);
        float3 hi = hasBounds != 0u
            ? float3(orderedToFloat(clock_scratch_load(3)), orderedToFloat(clock_scratch_load(4)), orderedToFloat(clock_scratch_load(5)))
            : float3(1.);
        float3 span = max(hi - lo, float3(1e-6));
        float3 c = centre(gid);
        uint code = all(isfinite(c)) ? morton3D((c - lo) / span) : 0x3fffffffu;
        counts_store(gid, code);
        sorted_store(gid, gid);
        return;
    }

    uint bitShift = inputs.shift & 31u;
    uint srcIsB = (inputs.shift >> 5) & 1u;
    uint n = inputs.body_count;
    uint G = max(1u, inputs.groups);

    // Phase 4: fixed-grid 4-bit register histogram per contiguous WG chunk.
    if (inputs.phase == 4) {
        if (wg >= G) return;
        uint chunk = (n + G - 1) / G;
        uint start = min(wg * chunk, n), end = min(start + chunk, n);
        uint h[16];
        for (uint b = 0; b < 16; ++b) h[b] = 0;
        for (uint i = start + lane; i < end; i += 64) {
            uint d = (loadKey(i, srcIsB) >> bitShift) & 15u;
            h[d] += 1;
        }
        for (uint b = 0; b < 16; ++b) ids[b * 64 + lane] = h[b];
        GroupMemoryBarrierWithGroupSync();
        if (lane < 16) {
            uint sum = 0;
            for (uint l = 0; l < 64; ++l) sum += ids[lane * 64 + l];
            radix_hist_store(lane * G + wg, sum);
        }
        return;
    }

    // Phase 5: scan each digit row (16 WGs, 1 WG per digit, G <= 256).
    if (inputs.phase == 5) {
        if (wg >= 16) return;
        uint base = lane * 4;
        uint c0 = base + 0 < G ? radix_hist_load(wg * G + base + 0) : 0u;
        uint c1 = base + 1 < G ? radix_hist_load(wg * G + base + 1) : 0u;
        uint c2 = base + 2 < G ? radix_hist_load(wg * G + base + 2) : 0u;
        uint c3 = base + 3 < G ? radix_hist_load(wg * G + base + 3) : 0u;
        uint s0 = c0, s1 = s0 + c1, s2 = s1 + c2, s3 = s2 + c3;
        keyZ[lane] = s3;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 1; step < 64; step <<= 1) {
            uint prev = lane >= step ? keyZ[lane - step] : 0u;
            GroupMemoryBarrierWithGroupSync();
            keyZ[lane] += prev;
            GroupMemoryBarrierWithGroupSync();
        }
        uint off = lane == 0 ? 0u : keyZ[lane - 1];
        if (base + 0 < G) radix_hist_store(wg * G + base + 0, off);
        if (base + 1 < G) radix_hist_store(wg * G + base + 1, off + s0);
        if (base + 2 < G) radix_hist_store(wg * G + base + 2, off + s1);
        if (base + 3 < G) radix_hist_store(wg * G + base + 3, off + s2);
        if (lane == 63) radix_hist_store(16 * G + wg, keyZ[63]);
        return;
    }

    // Phase 6: scan the 16 digit totals (1 WG).
    if (inputs.phase == 6) {
        if (wg != 0) return;
        if (lane == 0) {
            uint sum = 0;
            for (uint d = 0; d < 16; ++d) {
                uint v = radix_hist_load(16 * G + d);
                radix_hist_store(16 * G + d, sum);
                sum += v;
            }
        }
        return;
    }

    // Phase 7: stable 4-bit coalesced scatter over each WG's contiguous chunk.
    if (wg >= G) return;
    uint dstIsB = 1u - srcIsB;
    if (lane < 16) keyZ[64 + lane] = radix_hist_load(16 * G + lane) + radix_hist_load(lane * G + wg);
    GroupMemoryBarrierWithGroupSync();
    uint chunk = (n + G - 1) / G;
    uint start = min(wg * chunk, n), end = min(start + chunk, n);
    for (uint tileStart = start; tileStart < end; tileStart += 256) {
        uint tileN = min(256u, end - tileStart);
        uint base = lane * 4;
        uint k0 = 0, k1 = 0, k2 = 0, k3 = 0;
        uint v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        uint d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        uint r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        for (uint b = 0; b < 16; ++b) ids[b * 64 + lane] = 0;
        if (base + 0 < tileN) {
            k0 = loadKey(tileStart + base + 0, srcIsB);
            v0 = loadVal(tileStart + base + 0, srcIsB);
            d0 = (k0 >> bitShift) & 15u;
            r0 = ids[d0 * 64 + lane]++;
        }
        if (base + 1 < tileN) {
            k1 = loadKey(tileStart + base + 1, srcIsB);
            v1 = loadVal(tileStart + base + 1, srcIsB);
            d1 = (k1 >> bitShift) & 15u;
            r1 = ids[d1 * 64 + lane]++;
        }
        if (base + 2 < tileN) {
            k2 = loadKey(tileStart + base + 2, srcIsB);
            v2 = loadVal(tileStart + base + 2, srcIsB);
            d2 = (k2 >> bitShift) & 15u;
            r2 = ids[d2 * 64 + lane]++;
        }
        if (base + 3 < tileN) {
            k3 = loadKey(tileStart + base + 3, srcIsB);
            v3 = loadVal(tileStart + base + 3, srcIsB);
            d3 = (k3 >> bitShift) & 15u;
            r3 = ids[d3 * 64 + lane]++;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane < 16) {
            uint sum = 0;
            for (uint l = 0; l < 64; ++l) {
                uint c = ids[lane * 64 + l];
                ids[lane * 64 + l] = sum;
                sum += c;
            }
            keyZ[96 + lane] = sum;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0) {
            uint sum = 0;
            for (uint b = 0; b < 16; ++b) {
                uint c = keyZ[96 + b];
                keyZ[80 + b] = sum;
                sum += c;
                keyZ[96 + b] = sum;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (base + 0 < tileN) { uint dst = keyZ[80 + d0] + ids[d0 * 64 + lane] + r0; keyX[dst] = k0; keyY[dst] = v0; }
        if (base + 1 < tileN) { uint dst = keyZ[80 + d1] + ids[d1 * 64 + lane] + r1; keyX[dst] = k1; keyY[dst] = v1; }
        if (base + 2 < tileN) { uint dst = keyZ[80 + d2] + ids[d2 * 64 + lane] + r2; keyX[dst] = k2; keyY[dst] = v2; }
        if (base + 3 < tileN) { uint dst = keyZ[80 + d3] + ids[d3 * 64 + lane] + r3; keyX[dst] = k3; keyY[dst] = v3; }
        GroupMemoryBarrierWithGroupSync();
        for (uint j = 0; j < 4; ++j) {
            uint idx = base + j;
            if (idx < tileN) {
                uint k = keyX[idx];
                uint v = keyY[idx];
                uint d = (k >> bitShift) & 15u;
                uint gDst = keyZ[64 + d] + (idx - keyZ[80 + d]);
                storeKV(gDst, k, v, dstIsB);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane < 16) keyZ[64 + lane] += keyZ[96 + lane] - keyZ[80 + lane];
        GroupMemoryBarrierWithGroupSync();
    }
}
