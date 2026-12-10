// Second-pass MC-MacCormack error correction with Selle et al. (2008) extrema revert
// on the sparse 2x fine Wavelet-Turbulence band. Reuses the composite fine_velocity
// stored by fine_advect (zero wavelet noise re-evaluation) and caches 8x8x8 halos of
// forward estimates (qHatHalo) and previous scalars (oldScalarHalo) in 12 KB SRAM.
struct Inputs {
    float3 cell = float3(1.);
    float3 origin = float3(0.);
};

#define SPARSE_GROUP_TRAVERSAL
groupshared float3 qHatHalo[512];
groupshared float3 oldScalarHalo[512];
groupshared uint newHaloPages[8];
groupshared uint oldHaloPages[8];

struct FineCorrectDomain {
    int3 fineDims;
    int3 coarseDims;
    float3 fineCell;
    int3 haloOrigin;
    int3 haloBaseTile;

    uint halo_index(int3 p) {
        uint3 local = uint3(p - haloOrigin);
        return local.x + 8u * (local.y + 8u * local.z);
    }
    bool in_halo(int3 p) { return all(uint3(p - haloOrigin) < 8u); }

    uint new_index(int3 p) {
        if (any(p < 0) || any(p >= fineDims)) return 0xffffffffu;
        uint row = page_load(sparse_tile_key(uint3(p), page_dims));
        return row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(p));
    }

    uint old_index(int3 p) {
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
                    uint j = new_index(lo + b);
                    if (j != 0xffffffffu) val += (w.x * w.y * w.z) * fine_v_load(j);
                }
        return val;
    }

    float3 trace_rk2(float3 q, float3 u0, float signed_dt, out bool hit_solid) {
        hit_solid = false;
        if (all(u0 == 0.)) return q;
        float disp = max(abs(u0.x), max(abs(u0.y), abs(u0.z))) * abs(signed_dt) / fineCell.x;
        int n_sub = clamp(int(ceil(disp / 1.5)), 1, 16);
        float sub_dt = signed_dt / float(n_sub);
        float3 pos = q;
        for (int s = 0; s < n_sub; ++s) {
            float3 u_s = (s == 0) ? u0 : sample_fine_velocity(pos);
            float3 mid = pos + 0.5 * sub_dt * u_s / fineCell;
            float3 u_mid = sample_fine_velocity(mid);
            float3 next_pos = pos + sub_dt * u_mid / fineCell;
#ifdef SMOKE_COLLIDERS
            if (fine_is_solid(next_pos)) {
                hit_solid = true;
                return pos;
            }
#endif
            pos = next_pos;
        }
        return pos;
    }

    bool stencil_new_active(int3 lo) {
        for (int dz = 0; dz < 2; ++dz)
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    int3 p = lo + int3(dx, dy, dz);
                    if (any(p < 0) || any(p >= fineDims)) return false;
                    if (in_halo(p)) {
                        int3 dt = (p >> 3) - haloBaseTile;
                        if (newHaloPages[uint(dt.x) + 2u * uint(dt.y) + 4u * uint(dt.z)] == 0xffffffffu) return false;
                    } else if (new_index(p) == 0xffffffffu) {
                        return false;
                    }
                }
        return true;
    }

    float3 old_scalar(int3 p) {
        if (in_halo(p)) return oldScalarHalo[halo_index(p)];
        uint j = old_index(p);
        if (j == 0xffffffffu) return float3(0.);
        return float3(fine_d_load(j), fine_t_load(j), fine_fuel_load(j));
    }

    float3 hat_donor(int3 p) {
        if (in_halo(p)) return qHatHalo[halo_index(p)];
        uint j = new_index(p);
        return j == 0xffffffffu ? float3(0.) : fine_q_hat_load(j);
    }

    // Trilinear reverse error estimate phi_bar (Selle et al. 2008) from cached qHatHalo.
    float3 remap_hat(float3 q) {
        int3 lo = int3(floor(q));
        float3 f = q - float3(lo);
        float3 val = float3(0.);
        for (int z = 0; z < 2; ++z)
            for (int y = 0; y < 2; ++y)
                for (int x = 0; x < 2; ++x) {
                    int3 b = int3(x, y, z);
                    float3 w = lerp(1. - f, f, float3(b));
                    val += (w.x * w.y * w.z) * hat_donor(lo + b);
                }
        return val;
    }

    void run(ComputeContext ctx) {
        uint id = ctx.id.x;
        float3 phi_hat = fine_q_hat_load(id);
        if (ctx.dt <= 0.) {
            fine_d1_store(id, phi_hat.x);
            fine_t1_store(id, phi_hat.y);
            fine_fuel1_store(id, phi_hat.z);
            return;
        }
        int3 pf = int3(sparse_cell_coord(keys_load(id >> 9), id & 511u, page_dims));
        int3 dt_self = (pf >> 3) - haloBaseTile;
        bool has_old = oldHaloPages[uint(dt_self.x) + 2u * uint(dt_self.y) + 4u * uint(dt_self.z)] != 0xffffffffu;
        float3 u0 = fine_v_load(id);

        float3 phi_out = phi_hat;
        if (has_old && !all(u0 == 0.)) {
            bool dep_hit = false, fwd_hit = false;
            float3 q_dep = trace_rk2(float3(pf), u0, -ctx.dt, dep_hit);
            float3 q_fwd = trace_rk2(float3(pf), u0, ctx.dt, fwd_hit);
            float3 max_inner = float3(fineDims - 2);
            if (!dep_hit && !fwd_hit
                && all(q_dep >= 0.) && all(q_dep <= float3(fineDims - 1))
                && all(q_fwd >= 0.) && all(q_fwd <= max_inner)
                && stencil_new_active(int3(floor(q_fwd))))
            {
                float3 phi_bar = remap_hat(q_fwd);
                float3 phi_old = old_scalar(pf);
                float3 phi_mc = phi_hat + 0.5 * (phi_old - phi_bar);
                int3 lo = int3(floor(q_dep));
                float3 phi_min = float3(3.402823e38);
                float3 phi_max = float3(-3.402823e38);
                for (int dz = 0; dz < 2; ++dz)
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx) {
                            float3 s = old_scalar(lo + int3(dx, dy, dz));
                            phi_min = min(phi_min, s);
                            phi_max = max(phi_max, s);
                        }
                for (int c = 0; c < 3; ++c) {
                    if (phi_mc[c] >= phi_min[c] && phi_mc[c] <= phi_max[c])
                        phi_out[c] = phi_mc[c];
                }
            }
        }
        phi_out = max(phi_out, float3(0.));
        fine_d1_store(id, phi_out.x);
        fine_t1_store(id, phi_out.y);
        fine_fuel1_store(id, phi_out.z);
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
        newHaloPages[lane] = page_load(key);
        oldHaloPages[lane] = old_page_load(key);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint index = lane; index < 512u; index += 64u) {
        int3 p = haloOrigin + int3(uint3(index, index >> 3, index >> 6) & 7u);
        float3 qh = float3(0.), oq = float3(0.);
        if (all(p >= 0) && all(p < fdims)) {
            int3 dt = (p >> 3) - baseTile;
            uint slot = uint(dt.x) + 2u * uint(dt.y) + 4u * uint(dt.z);
            uint cellOff = sparse_tile_offset(uint3(p));
            uint nrow = newHaloPages[slot];
            if (nrow != 0xffffffffu) qh = fine_q_hat_load(nrow * 512u + cellOff);
            uint orow = oldHaloPages[slot];
            if (orow != 0xffffffffu) {
                uint od = orow * 512u + cellOff;
                oq = float3(fine_d_load(od), fine_t_load(od), fine_fuel_load(od));
            }
        }
        qHatHalo[index] = qh;
        oldScalarHalo[index] = oq;
    }
    GroupMemoryBarrierWithGroupSync();
    uint3 site = origin + (uint3(lane, lane >> 2, lane >> 4) & 3u);
    if (all(site < uint3(fdims))) {
        FineCorrectDomain dom = {
            fdims,
            int3(coarse_shape_load(0)),
            0.5 * i.cell,
            haloOrigin,
            baseTile
        };
        ctx.id.x = (ctx.id.x & ~511u) + sparse_tile_offset(site);
        dom.run(ctx);
    }
    GroupMemoryBarrierWithGroupSync();
}
