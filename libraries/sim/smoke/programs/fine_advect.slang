// Forward pass of two-pass MC-MacCormack advection on the sparse 2x fine
// Wavelet-Turbulence band. Traces multi-substep RK2 characteristics in the
// pre-synthesized composite velocity fine_v (matching fine_advect_correct
// identically) and reconstructs (density, temperature, fuel) with 3D MC-limited
// monotone remap cached in 6 KB of groupshared SRAM.
struct Inputs {
    float3 cell = float3(1.);
    float3 origin = float3(0.);
};

#define SPARSE_GROUP_TRAVERSAL
groupshared float3 fineScalarHalo[512];
groupshared uint fineOldHaloPages[8];

struct FineAdvectDomain {
    int3 fineDims;
    int3 coarseDims;
    float3 fineCell;
    int3 haloOrigin;

    uint halo_index(int3 p) {
        uint3 local = uint3(p - haloOrigin);
        return local.x + 8u * (local.y + 8u * local.z);
    }
    bool in_halo(int3 p) { return all(uint3(p - haloOrigin) < 8u); }

    uint fine_new_index(int3 p) {
        if (any(p < 0) || any(p >= fineDims)) return 0xffffffffu;
        uint row = page_load(sparse_tile_key(uint3(p), page_dims));
        return row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(p));
    }

    uint fine_old_index(int3 p) {
        if (any(p < 0) || any(p >= fineDims)) return 0xffffffffu;
        uint row = old_page_load(sparse_tile_key(uint3(p), page_dims));
        return row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(p));
    }

    bool fine_is_solid(float3 qf) {
#ifdef SMOKE_COLLIDERS
        int3 pc = int3(floor((qf + 0.5) * 0.5));
        if (any(pc < 0) || any(pc >= coarseDims)) return false;
        uint crow = coarse_page_load(sparse_tile_key(uint3(pc), coarse_page_dims));
        if (crow == 0xffffffffu) return false;
        return (coarse_solid_load(crow * 512u + sparse_tile_offset(uint3(pc))) & 8u) != 0u;
#else
        return false;
#endif
    }

    float3 sample_fine_velocity(float3 qf) {
        int3 lo = int3(floor(qf));
        float3 f = qf - float3(lo);
        float3 val = float3(0.);
        for (int z = 0; z < 2; ++z)
            for (int y = 0; y < 2; ++y)
                for (int x = 0; x < 2; ++x) {
                    int3 b = int3(x, y, z);
                    float3 w = lerp(1. - f, f, float3(b));
                    uint j = fine_new_index(lo + b);
                    if (j != 0xffffffffu) val += (w.x * w.y * w.z) * fine_v_load(j);
                }
        return val;
    }

    float3 fine_donor<let sharedStencil:bool>(int3 p) {
        if (sharedStencil) return fineScalarHalo[halo_index(p)];
        if (any(p < 0) || any(p >= fineDims)) return float3(0.);
        uint j = fine_old_index(p);
        if (j == 0xffffffffu) return float3(0.);
        return float3(fine_d_load(j), fine_t_load(j), fine_fuel_load(j));
    }

    float3 limited_slope(float3 a, float3 b) {
        return .5 * (sign(a) + sign(b)) * min(.5 * abs(a + b), 2. * min(abs(a), abs(b)));
    }

    float3 remap_axis(float3 a, float3 b, float3 c, float3 d, float t) {
        float3 delta = c - b;
        float3 m0 = limited_slope(b - a, delta);
        float3 m1 = limited_slope(delta, d - c);
        return lerp(b, c, t) + .5 * t * (1. - t) * (m0 - m1);
    }

    float3 reconstruct<let sharedStencil:bool>(int3 lo, float3 f) {
        float3 planes[4];
        bool alignedY = f.y == 0.;
        bool alignedZ = f.z == 0.;
        for (int z = alignedZ ? 1 : 0; z < (alignedZ ? 2 : 4); ++z) {
            float3 rows[4];
            for (int y = alignedY ? 1 : 0; y < (alignedY ? 2 : 4); ++y) {
                int3 p = lo + int3(-1, y - 1, z - 1);
                if (f.x == 0.) {
                    rows[y] = fine_donor<sharedStencil>(p + int3(1, 0, 0));
                    continue;
                }
                rows[y] = remap_axis(
                    fine_donor<sharedStencil>(p),
                    fine_donor<sharedStencil>(p + int3(1, 0, 0)),
                    fine_donor<sharedStencil>(p + int3(2, 0, 0)),
                    fine_donor<sharedStencil>(p + int3(3, 0, 0)),
                    f.x
                );
            }
            planes[z] = alignedY ? rows[1] : remap_axis(rows[0], rows[1], rows[2], rows[3], f.y);
        }
        return alignedZ ? planes[1] : remap_axis(planes[0], planes[1], planes[2], planes[3], f.z);
    }

    float3 remap_fine(float3 q) {
        int3 lo = int3(floor(q));
        float3 f = q - float3(lo);
        if (all(f == 0.)) {
            if (in_halo(lo)) return fineScalarHalo[halo_index(lo)];
            return fine_donor<false>(lo);
        }
        if (in_halo(lo - 1) && in_halo(lo + 2)) return reconstruct<true>(lo, f);
        return reconstruct<false>(lo, f);
    }

    void run(ComputeContext ctx) {
        uint id = ctx.id.x;
        if (ctx.dt <= 0.) {
            fine_q_hat_store(id, float3(0.));
            return;
        }
        int3 pf = int3(sparse_cell_coord(keys_load(id >> 9), id & 511u, page_dims));
        float3 u0 = fine_v_load(id);

        if (all(u0 == 0.)) {
            float3 keep = in_halo(pf) ? fineScalarHalo[halo_index(pf)] : fine_donor<false>(pf);
            fine_q_hat_store(id, keep);
            return;
        }

        // Unconditionally stable multi-substep RK2 characteristic trace in fine_v.
        float disp = max(abs(u0.x), max(abs(u0.y), abs(u0.z))) * ctx.dt / fineCell.x;
        int n_sub = clamp(int(ceil(disp / 1.5)), 1, 16);
        float sub_dt = ctx.dt / float(n_sub);
        float3 pos = float3(pf);
        for (int s = 0; s < n_sub; ++s) {
            float3 u_s = (s == 0) ? u0 : sample_fine_velocity(pos);
            float3 mid = pos - 0.5 * sub_dt * u_s / fineCell;
            float3 u_mid = sample_fine_velocity(mid);
            float3 next_pos = pos - sub_dt * u_mid / fineCell;
#ifdef SMOKE_COLLIDERS
            if (fine_is_solid(next_pos)) break;
#endif
            pos = next_pos;
        }

        float3 val = max(remap_fine(pos), float3(0.));
        fine_q_hat_store(id, val);
    }
};

void compute(ComputeContext ctx, Inputs i) {
    uint lane = ctx.id.x & 63u;
    uint block = (ctx.id.x >> 6) & 7u;
    uint3 origin = 8u * sparse_tile_coord(keys_load(ctx.id.x >> 9), page_dims)
                 + 4u * (uint3(block, block >> 1, block >> 2) & 1u);
    int3 fdims = int3(shape_load(0));
    int3 haloOrigin = int3(origin) - 2;
    int3 loCell = clamp(haloOrigin, int3(0), fdims - 1);
    int3 baseTile = loCell >> 3;
    if (lane < 8u) {
        int3 t = min(baseTile + int3(uint3(lane, lane >> 1, lane >> 2) & 1u), int3(page_dims) - 1);
        uint key = uint(t.x) + page_dims.x * (uint(t.y) + page_dims.y * uint(t.z));
        fineOldHaloPages[lane] = old_page_load(key);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint index = lane; index < 512u; index += 64u) {
        int3 p = haloOrigin + int3(uint3(index, index >> 3, index >> 6) & 7u);
        float3 q = float3(0.);
        if (all(p >= 0) && all(p < fdims)) {
            int3 dt = (p >> 3) - baseTile;
            uint slot = uint(dt.x) + 2u * uint(dt.y) + 4u * uint(dt.z);
            uint orow = fineOldHaloPages[slot];
            if (orow != 0xffffffffu) {
                uint od = orow * 512u + sparse_tile_offset(uint3(p));
                q = float3(fine_d_load(od), fine_t_load(od), fine_fuel_load(od));
            }
        }
        fineScalarHalo[index] = q;
    }
    GroupMemoryBarrierWithGroupSync();
    uint3 site = origin + (uint3(lane, lane >> 2, lane >> 4) & 3u);
    if (all(site < uint3(fdims))) {
        FineAdvectDomain dom = {
            fdims,
            int3(coarse_shape_load(0)),
            0.5 * i.cell,
            haloOrigin
        };
        ctx.id.x = (ctx.id.x & ~511u) + sparse_tile_offset(site);
        dom.run(ctx);
    }
    GroupMemoryBarrierWithGroupSync();
}
