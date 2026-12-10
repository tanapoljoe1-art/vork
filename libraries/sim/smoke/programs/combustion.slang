#ifndef SMOKE_RESOLUTION
#define SMOKE_RESOLUTION(dims) dims
#endif
#ifdef SMOKE_FUEL_SOURCE
#define SMOKE_STOCK_LAWS
#include "sim/smoke/sources.slang"
#endif
#ifdef SMOKE_SPHERES
#include "sim/smoke/sphere.slang"
#endif

struct Inputs {
    float3 cell = float3(1.);
    float3 origin = float3(0.);
#ifdef SMOKE_SPHERES
    uint sphere_count = 0u;
#endif
    float cooling_rate = 1.6;
    float dissipation = 0.;
    float sharpening = 0.25;
#ifdef SMOKE_FUEL_SOURCE
    float burn_rate = 4.;
    float expansion = 0.;
    float soot_yield = 0.35;
#endif
};

bool comb_ambient(int3 p, int3 dims) {
#ifdef SMOKE_OPEN
#ifdef SMOKE_CLOSED_FACES
    for (int a = 0; a < 3; ++a) {
        uint flags = SMOKE_CLOSED_FACES >> (2u * uint(a));
        if ((p[a] < 0 && (flags & 1u) == 0u) || (p[a] >= dims[a] && (flags & 2u) == 0u)) return true;
    }
    return false;
#else
    return any(p < 0) || any(p >= dims);
#endif
#else
    return false;
#endif
}

float comb_neighbor_d(int3 p, int3 dims) {
    if (comb_ambient(p, dims)) return 0.;
    int3 pc = clamp(p, int3(0), dims - 1);
#ifdef SMOKE_SPARSE
    uint row = page_load(sparse_tile_key(uint3(pc), page_dims));
    if (row == 0xffffffffu) return 0.;
    uint j = row * 512u + sparse_tile_offset(uint3(pc));
#else
    uint j = uint(pc.x + dims.x * (pc.y + dims.y * pc.z));
#endif
    return d1_load(j);
}

void compute(ComputeContext ctx, Inputs i) {
    uint id = ctx.id.x;
    uint3 dims = SMOKE_RESOLUTION(d1_dims);
#ifdef SMOKE_SPARSE
    uint3 p = sparse_cell_coord(keys_load(id >> 9), id & 511u, page_dims);
#else
    uint3 p = uint3(id % dims.x, (id / dims.x) % dims.y, id / (dims.x * dims.y));
#endif
    float3 world = i.origin + (float3(p) + .5) * i.cell;
    float d0 = d1_load(id);
    float t0 = t1_load(id);
    // Houdini-style smoke sharpening (density only, smoothly attenuated in incandescent flame
    // t0 > 350 K so cool billowing smoke sharpens crisply without turning Planck blackbody
    // tongues into piecewise-constant Cartesian voxel steps). Uses a rotationally isotropic
    // 26-neighbor [1,2,1]^3 stencil (weights 4/2/1, sum 56) with strict extrema clamping.
    if (i.sharpening > 0. && ctx.dt > 0. && d0 > 0.) {
        float cool_w = 1. - smoothstep(350., 850., t0);
        float alpha = clamp(i.sharpening * cool_w * min(ctx.dt * 6.0, 0.35), 0., 0.22);
        if (alpha > 0.) {
            int3 pi = int3(p);
            int3 dims_i = int3(dims);
            float wsum = 0.;
            float lo = d0;
            float hi = d0;
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        int manhattan = abs(dx) + abs(dy) + abs(dz);
                        float w = manhattan == 1 ? 4. : (manhattan == 2 ? 2. : 1.);
                        float dn = comb_neighbor_d(pi + int3(dx, dy, dz), dims_i);
                        wsum += w * dn;
                        lo = min(lo, dn);
                        hi = max(hi, dn);
                    }
                }
            }
            float avg = wsum * (1. / 56.);
            d0 = clamp(d0 + alpha * (d0 - avg), lo, hi);
        }
    }
    float d_decayed = d0;
    if (i.dissipation > 0. && ctx.dt > 0.) {
        // Exponential density dissipation with gentle thin-tail evaporation so wispy
        // plumes clear cleanly instead of lingering as faint stagnant haze.
        d_decayed = max(0., d0 * exp(-ctx.dt * i.dissipation) - 0.05 * i.dissipation * ctx.dt);
    }
    float3 incoming = float3(d_decayed, t0 * exp(-ctx.dt * i.cooling_rate), 0.);
#ifdef SMOKE_FUEL_SOURCE
    incoming.z = fuel1_load(id);
#endif
#ifdef SMOKE_ACCUMULATED_RATES
    float3 rate_delta = ctx.dt * rates_load(id);
    incoming += rate_delta;
#ifdef SMOKE_FINE_CALLBACK_DELTA
    float3 prior_delta = substeps_load(1) != 0u ? callback_delta_load(id) : float3(0.);
    prior_delta.y *= exp(-ctx.dt * i.cooling_rate);
    callback_delta_store(id, prior_delta + rate_delta);
#endif
#endif
#ifdef SMOKE_SPHERES
    float density = sphere_value(incoming.x, world, 0u, 0u, ctx.dt, i.sphere_count, i.cell.x);
    float temperature = sphere_value(incoming.y, world, 1u, 0u, ctx.dt, i.sphere_count, i.cell.x);
#else
    float density = incoming.x;
    float temperature = incoming.y;
#endif
    float3 q = float3(max(density, 0.), max(temperature, 0.), 0.);
    float flame = 0.;
#ifdef SMOKE_FUEL_SOURCE
#ifdef SMOKE_SPHERES
    q.z = max(sphere_value(incoming.z, world, 3u, 0u, ctx.dt, i.sphere_count, i.cell.x), 0.);
#else
    q.z = max(incoming.z, 0.);
#endif
    float burned = smoke_burn(q, ctx.dt, i.burn_rate, i.soot_yield);
    flame = ctx.dt > 0. ? burned / ctx.dt : 0.;
    float dilution = exp(-i.expansion * flame * ctx.dt);
    q.x *= dilution;
    q.z *= dilution;
#endif
    d_store(id, max(q.x, 0.));
    t_store(id, max(q.y, 0.));
    fuel_store(id, max(q.z, 0.));
    flame_store(id, flame);
}
