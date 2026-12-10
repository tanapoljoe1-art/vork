// Second-pass MacCormack error correction with Selle et al. (2008) extrema revert.
// Cooperatively caches 8x8x8 halos of both forward estimates (new page) and committed
// state (old_page) in groupshared SRAM so traces, extrema, and remaps avoid global stalls.
#ifndef SMOKE_RESOLUTION
#define SMOKE_RESOLUTION(dims) dims
#endif
struct Inputs {
    float3 cell = float3(1.);
    float3 origin = float3(0.);
};
#ifdef SMOKE_SPARSE
#define SPARSE_GROUP_TRAVERSAL
groupshared float3 qHatHalo[512];
groupshared float3 vHatHalo[512];
groupshared float3 oldScalarHalo[512];
groupshared float3 oldVelHalo[512];
groupshared uint newHaloPages[8];
groupshared uint oldHaloPages[8];
#endif

struct SmokeCorrectDomain {
    int3 SMOKE_DIMS;
    float3 SMOKE_CELL;
    float3 SMOKE_ORIGIN;
#ifdef SMOKE_SPARSE
    int3 haloOrigin;
    int3 haloBaseTile;
    uint halo_index(int3 p) {
        uint3 local = uint3(p - haloOrigin);
        return local.x + 8u * (local.y + 8u * local.z);
    }
    bool in_halo(int3 p) { return all(uint3(p - haloOrigin) < 8u); }
#endif

    uint new_index(int3 p) {
        if (any(p < 0) || any(p >= SMOKE_DIMS)) return 0xffffffffu;
#ifdef SMOKE_SPARSE
        uint row = page_load(sparse_tile_key(uint3(p), page_dims));
        return row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(p));
#else
        return uint(p.x + SMOKE_DIMS.x * (p.y + SMOKE_DIMS.y * p.z));
#endif
    }

    uint old_index(int3 p) {
        p = clamp(p, int3(0), SMOKE_DIMS - 1);
#ifdef SMOKE_SPARSE
        uint row = old_page_load(sparse_tile_key(uint3(p), page_dims));
        return row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(p));
#else
        return uint(p.x + SMOKE_DIMS.x * (p.y + SMOKE_DIMS.y * p.z));
#endif
    }

    int3 cell_coord(uint id) {
#ifdef SMOKE_SPARSE
        return int3(sparse_cell_coord(keys_load(id >> 9), id & 511u, page_dims));
#else
        return int3(id % uint(SMOKE_DIMS.x), (id / uint(SMOKE_DIMS.x)) % uint(SMOKE_DIMS.y), id / uint(SMOKE_DIMS.x * SMOKE_DIMS.y));
#endif
    }

#ifdef SMOKE_OPEN
    uint high_slot(int3 p, int axis) {
        return sparse_exterior_slot(uint3(clamp(p, int3(0), SMOKE_DIMS - 1)), uint3(SMOKE_DIMS), axis);
    }
    bool ambient_cell(int3 p) {
#ifdef SMOKE_CLOSED_FACES
        for (int a = 0; a < 3; ++a) {
            uint flags = SMOKE_CLOSED_FACES >> (2u * uint(a));
            if ((p[a] < 0 && (flags & 1u) == 0u) || (p[a] >= SMOKE_DIMS[a] && (flags & 2u) == 0u)) return true;
        }
        return false;
#else
        return any(p < 0) || any(p >= SMOKE_DIMS);
#endif
    }
#endif

    uint solid_flags(int3 p) {
#ifdef SMOKE_COLLIDERS
        if (any(p < 0) || any(p >= SMOKE_DIMS)) return 0u;
        uint row = solid_page_load(sparse_tile_key(uint3(p), page_dims));
        if (row != 0xffffffffu) return solid_load(row * 512u + sparse_tile_offset(uint3(p)));
#endif
        return 0u;
    }

    bool wall_face(int3 p, int a) {
#ifdef SMOKE_CLOSED_FACES
        uint flags = SMOKE_CLOSED_FACES >> (2u * uint(a));
        if ((p[a] <= 0 && (flags & 1u) != 0u) || (p[a] >= SMOKE_DIMS[a] && (flags & 2u) != 0u)) return true;
#endif
#ifndef SMOKE_OPEN
        if (p[a] <= 0 || p[a] >= SMOKE_DIMS[a]) return true;
#endif
#if defined(SMOKE_SPARSE) && !defined(SMOKE_AMBIENT_EDGE)
        int3 e = int3(0); e[a] = 1;
        return new_index(p) == 0xffffffffu || new_index(p - e) == 0xffffffffu;
#else
        return false;
#endif
    }

    float old_face_global(int3 p, int a) {
#ifdef SMOKE_OPEN
        int3 last = SMOKE_DIMS - 1;
        last[a] += 1;
        if (any(p < 0) || any(p > last)) {
            int3 inside = clamp(p, int3(0), SMOKE_DIMS - 1);
            for (int normal = 0; normal < 3; ++normal) {
                if (normal == a) continue;
                if (p[normal] < 0) {
                    uint id = old_index(inside);
                    if (id != 0xffffffffu && v_load(id)[normal] > 0.) return 0.;
                }
                if (p[normal] > last[normal] && high_load(high_slot(inside, normal)) < 0.) return 0.;
            }
        }
        if (p[a] >= SMOKE_DIMS[a]) return high_load(high_slot(p, a));
#else
        if (p[a] <= 0 || p[a] >= SMOKE_DIMS[a]) return 0.;
#endif
        uint id = old_index(p);
#ifdef SMOKE_AMBIENT_EDGE
        if (id == 0xffffffffu && p[a] > 0 && (p[a] & 7) == 0 && all(p >= 0) && all(p < SMOKE_DIMS)) {
            int3 lower = p;
            lower[a]--;
            uint owner = old_index(lower);
            if (owner != 0xffffffffu) return edge_load(sparse_tile_face_slot(owner >> 9, uint3(lower), a));
        }
#endif
        return id == 0xffffffffu ? 0. : v_load(id)[a];
    }

    float old_face(int3 p, int a) {
#ifdef SMOKE_SPARSE
        if (in_halo(p)) return oldVelHalo[halo_index(p)][a];
#endif
        return old_face_global(p, a);
    }

    float3 old_scalar(int3 p) {
#ifdef SMOKE_SPARSE
        if (in_halo(p)) return oldScalarHalo[halo_index(p)];
#endif
#ifdef SMOKE_OPEN
        if (ambient_cell(p)) return float3(0.);
#endif
        uint j = old_index(p);
        if (j == 0xffffffffu) return float3(0.);
        return float3(d_load(j), t_load(j), fuel_load(j));
    }

    float old_sample_face(float3 q, int a) {
        q[a] += .5;
        int3 lo = int3(floor(q));
        float3 f = q - float3(lo);
        float value = 0.;
#ifdef SMOKE_SPARSE
        if (in_halo(lo) && in_halo(lo + 1)) {
            uint start = halo_index(lo);
            for (int z = 0; z < 2; ++z)
                for (int y = 0; y < 2; ++y)
                    for (int x = 0; x < 2; ++x) {
                        int3 b = int3(x, y, z);
                        float3 w = lerp(1. - f, f, float3(b));
                        value += (w.x * w.y * w.z) * oldVelHalo[start + uint(x) + 8u * uint(y) + 64u * uint(z)][a];
                    }
            return value;
        }
#endif
        for (int z = 0; z < 2; ++z)
            for (int y = 0; y < 2; ++y)
                for (int x = 0; x < 2; ++x) {
                    int3 b = int3(x, y, z);
                    float3 w = lerp(1. - f, f, float3(b));
                    value += (w.x * w.y * w.z) * old_face(lo + b, a);
                }
        return value;
    }

    float3 old_velocity(float3 q) {
        return float3(old_sample_face(q, 0), old_sample_face(q, 1), old_sample_face(q, 2));
    }

    struct Faces {
        float3 low;
        float3 high;
    };

    Faces load_old_faces(int3 p) {
        Faces faces;
        for (int axis = 0; axis < 3; ++axis) {
            int3 e = int3(0); e[axis] = 1;
            faces.low[axis] = old_face(p, axis);
            faces.high[axis] = old_face(p + e, axis);
        }
        return faces;
    }

    float3 lattice_velocity(int3 p, int face, Faces faces) {
        float3 sum = faces.low + faces.high;
        if (face < 0) return .5 * sum;
        float3 velocity = faces.low;
        int3 back = int3(0); back[face] = 1;
        for (int axis = 0; axis < 3; ++axis) {
            if (axis == face) continue;
            int3 e = int3(0); e[axis] = 1;
            velocity[axis] = .25 * (sum[axis] + old_face(p - back, axis) + old_face(p + e - back, axis));
        }
        return velocity;
    }

    float3 trace_rk2(int3 site, int face, float signed_dt, Faces faces, out bool hit_solid) {
        hit_solid = false;
        float3 q = float3(site);
        if (face >= 0) q[face] -= .5;
        float3 initial = lattice_velocity(site, face, faces);
        if (all(initial == 0.)) return q;
        float3 half_pos = q + .5 * signed_dt * initial / SMOKE_CELL;
        float3 delta = signed_dt * old_velocity(half_pos) / SMOKE_CELL;
#ifdef SMOKE_COLLIDERS
        int steps = int(ceil(min(1., max(max(abs(delta.x), abs(delta.y)), abs(delta.z))) * 2.));
        for (int i = 1; i <= steps; ++i) {
            float3 probe = q + (float(i) / float(steps)) * delta;
            if ((solid_flags(int3(floor(probe + .5))) & 8u) != 0u) {
                hit_solid = true;
                return q + (float(i - 1) / float(steps)) * delta;
            }
        }
#endif
        return q + delta;
    }

    bool stencil_new_active(int3 lo) {
        for (int dz = 0; dz < 2; ++dz)
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    int3 p = lo + int3(dx, dy, dz);
                    if (any(p < 0) || any(p >= SMOKE_DIMS)) return false;
#ifdef SMOKE_SPARSE
                    if (in_halo(p)) {
                        int3 dt = (p >> 3) - haloBaseTile;
                        if (newHaloPages[uint(dt.x) + 2u * uint(dt.y) + 4u * uint(dt.z)] == 0xffffffffu) return false;
                    } else if (new_index(p) == 0xffffffffu) {
                        return false;
                    }
#endif
                }
        return true;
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

    float3 hat_donor<let sharedStencil:bool>(int3 p, int axis) {
#ifdef SMOKE_SPARSE
        if (sharedStencil) {
            uint idx = halo_index(p);
            return axis >= 0 ? float3(vHatHalo[idx][max(axis, 0)]) : qHatHalo[idx];
        }
#endif
        if (any(p < 0) || any(p >= SMOKE_DIMS)) return float3(0.);
        uint j = new_index(p);
        if (j == 0xffffffffu) return float3(0.);
        return axis >= 0 ? float3(v_hat_load(j)[axis]) : q_hat_load(j);
    }

    float3 reconstruct_hat<let sharedStencil:bool>(int3 lo, float3 f, int axis) {
        float3 planes[4];
        bool alignedY = f.y == 0.;
        bool alignedZ = f.z == 0.;
        for (int z = alignedZ ? 1 : 0; z < (alignedZ ? 2 : 4); ++z) {
            float3 rows[4];
            for (int y = alignedY ? 1 : 0; y < (alignedY ? 2 : 4); ++y) {
                int3 p = lo + int3(-1, y - 1, z - 1);
                if (f.x == 0.) {
                    rows[y] = hat_donor<sharedStencil>(p + int3(1, 0, 0), axis);
                    continue;
                }
                rows[y] = remap_axis(
                    hat_donor<sharedStencil>(p, axis),
                    hat_donor<sharedStencil>(p + int3(1, 0, 0), axis),
                    hat_donor<sharedStencil>(p + int3(2, 0, 0), axis),
                    hat_donor<sharedStencil>(p + int3(3, 0, 0), axis),
                    f.x
                );
            }
            planes[z] = alignedY ? rows[1] : remap_axis(rows[0], rows[1], rows[2], rows[3], f.y);
        }
        return alignedZ ? planes[1] : remap_axis(planes[0], planes[1], planes[2], planes[3], f.z);
    }

    float3 remap_hat(float3 q, int axis) {
        if (axis >= 0) q[axis] += .5;
        int3 lo = int3(floor(q));
        float3 f = q - float3(lo);
        if (all(f == 0.)) return hat_donor<false>(lo, axis);
#ifdef SMOKE_SPARSE
        if (in_halo(lo - 1) && in_halo(lo + 2)) return reconstruct_hat<true>(lo, f, axis);
#endif
        return reconstruct_hat<false>(lo, f, axis);
    }

    void run(ComputeContext ctx) {
        uint id = ctx.id.x;
#ifdef SMOKE_DUAL_REST
        rest0_store(id, rest0_1_load(id));
        rest1_store(id, rest1_1_load(id));
#endif
        float3 phi_hat = q_hat_load(id);
        float3 v_hat = v_hat_load(id);
        if (ctx.dt <= 0.
#ifdef SMOKE_SUBSTEPS
            || substeps_load(0) != 0u
#endif
        ) {
            d1_store(id, phi_hat.x);
            t1_store(id, phi_hat.y);
            fuel1_store(id, phi_hat.z);
            v1_store(id, v_hat);
            return;
        }

        int3 p = cell_coord(id);
#ifdef SMOKE_SPARSE
        int3 dt_self = (p >> 3) - haloBaseTile;
        bool has_old_cell = oldHaloPages[uint(dt_self.x) + 2u * uint(dt_self.y) + 4u * uint(dt_self.z)] != 0xffffffffu;
#else
        bool has_old_cell = true;
#endif
        Faces faces = load_old_faces(p);

        // --- Scalars (d, t, fuel): MC-MacCormack with Selle et al. (2008) revert ---
        float3 phi_out = phi_hat;
        if (has_old_cell && !all(faces.low + faces.high == 0.)) {
            bool dep_hit = false, fwd_hit = false;
            float3 q_dep = trace_rk2(p, -1, -ctx.dt, faces, dep_hit);
            float3 q_fwd = trace_rk2(p, -1, ctx.dt, faces, fwd_hit);
            float3 max_inner = float3(SMOKE_DIMS - 2);
            if (!dep_hit && !fwd_hit
                && all(q_dep >= 0.) && all(q_dep <= float3(SMOKE_DIMS - 1))
                && all(q_fwd >= 0.) && all(q_fwd <= max_inner)
                && stencil_new_active(int3(floor(q_fwd))))
            {
                float3 phi_bar = remap_hat(q_fwd, -1);
                float3 phi_old = old_scalar(p);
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
        d1_store(id, phi_out.x);
        t1_store(id, phi_out.y);
        fuel1_store(id, phi_out.z);

        // --- Velocity (MAC faces): MC-MacCormack with Selle et al. (2008) revert ---
        float3 v_out = v_hat;
        if (has_old_cell) {
            float3 max_face = float3(SMOKE_DIMS - 2);
            for (int a = 0; a < 3; ++a) {
                if (wall_face(p, a)) {
                    v_out[a] = 0.;
                    continue;
                }
                if (all(lattice_velocity(p, a, faces) == 0.)) continue;
                bool dep_hit = false, fwd_hit = false;
                float3 q_dep = trace_rk2(p, a, -ctx.dt, faces, dep_hit);
                float3 q_fwd = trace_rk2(p, a, ctx.dt, faces, fwd_hit);
                float3 qd_s = q_dep; qd_s[a] += .5;
                float3 qf_s = q_fwd; qf_s[a] += .5;
                if (!dep_hit && !fwd_hit
                    && all(qd_s >= 1.) && all(qd_s <= max_face)
                    && all(qf_s >= 1.) && all(qf_s <= max_face)
                    && stencil_new_active(int3(floor(qf_s))))
                {
                    float v_bar = remap_hat(q_fwd, a).x;
                    float v_old = old_face(p, a);
                    float v_mc = v_hat[a] + 0.5 * (v_old - v_bar);
                    int3 lo = int3(floor(qd_s));
                    float v_min = 3.402823e38;
                    float v_max = -3.402823e38;
                    for (int dz = 0; dz < 2; ++dz)
                        for (int dy = 0; dy < 2; ++dy)
                            for (int dx = 0; dx < 2; ++dx) {
                                float fv = old_face(lo + int3(dx, dy, dz), a);
                                v_min = min(v_min, fv);
                                v_max = max(v_max, fv);
                            }
                    if (v_mc >= v_min && v_mc <= v_max)
                        v_out[a] = v_mc;
                }
            }
        }
        v1_store(id, v_out);
    }
};

void compute(ComputeContext ctx, Inputs i) {
#ifdef SMOKE_SPARSE
    uint lane = ctx.id.x & 63u;
    uint block = (ctx.id.x >> 6) & 7u;
    uint3 origin = 8u * sparse_tile_coord(keys_load(ctx.id.x >> 9), page_dims)
                 + 4u * (uint3(block, block >> 1, block >> 2) & 1u);
    int3 dims = int3(shape_load(0));
    int3 haloOrigin = int3(origin) - 2;
    int3 loCell = clamp(haloOrigin, int3(0), dims - 1);
    int3 baseTile = loCell >> 3;
    if (lane < 8u) {
        int3 t = min(baseTile + int3(uint3(lane, lane >> 1, lane >> 2) & 1u), int3(page_dims) - 1);
        uint key = uint(t.x) + page_dims.x * (uint(t.y) + page_dims.y * uint(t.z));
        newHaloPages[lane] = page_load(key);
        oldHaloPages[lane] = old_page_load(key);
    }
    GroupMemoryBarrierWithGroupSync();
    SmokeCorrectDomain loader = {dims, i.cell, i.origin, haloOrigin, baseTile};
    for (uint index = lane; index < 512u; index += 64u) {
        int3 p = haloOrigin + int3(uint3(index, index >> 3, index >> 6) & 7u);
        int3 pc = clamp(p, int3(0), dims - 1);
        int3 dt = (pc >> 3) - baseTile;
        uint slot = uint(dt.x) + 2u * uint(dt.y) + 4u * uint(dt.z);
        uint cellOff = sparse_tile_offset(uint3(pc));

        float3 qh = float3(0.), vh = float3(0.);
        if (all(p >= 0) && all(p < dims)) {
            uint nrow = newHaloPages[slot];
            if (nrow != 0xffffffffu) {
                uint nd = nrow * 512u + cellOff;
                qh = q_hat_load(nd);
                vh = v_hat_load(nd);
            }
        }
        qHatHalo[index] = qh;
        vHatHalo[index] = vh;

        uint orow = oldHaloPages[slot];
        uint od = orow == 0xffffffffu ? 0xffffffffu : orow * 512u + cellOff;
        float3 ov = float3(0.), oq = float3(0.);
        if (od != 0xffffffffu) {
            ov = v_load(od);
            oq = float3(d_load(od), t_load(od), fuel_load(od));
        }
        if (any(p <= 0) || any(p >= dims)
#ifdef SMOKE_AMBIENT_EDGE
            || od == 0xffffffffu
#endif
        ) {
            ov = float3(loader.old_face_global(p, 0), loader.old_face_global(p, 1), loader.old_face_global(p, 2));
#ifdef SMOKE_OPEN
            if (loader.ambient_cell(p)) oq = float3(0.);
#endif
        }
        oldVelHalo[index] = ov;
        oldScalarHalo[index] = oq;
    }
    GroupMemoryBarrierWithGroupSync();
    uint3 site = origin + (uint3(lane, lane >> 2, lane >> 4) & 3u);
    if (all(site < uint3(dims))) {
        ctx.id.x = (ctx.id.x & ~511u) + sparse_tile_offset(site);
        loader.run(ctx);
    }
    GroupMemoryBarrierWithGroupSync();
#else
    SmokeCorrectDomain domain = {int3(SMOKE_RESOLUTION(d1_dims)), i.cell, i.origin};
    domain.run(ctx);
#endif
}
