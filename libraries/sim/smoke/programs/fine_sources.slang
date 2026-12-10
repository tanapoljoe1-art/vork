// Fine-band sources, combustion, collider clipping, and tile occupancy publication.
// Runs at 2x resolution (h/2) right after fine_advect so flame ignition sheets,
// fuel consumption, and soot production resolve cleanly at fine scale.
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
    float sharpening = 0.;
#ifdef SMOKE_FUEL_SOURCE
    float burn_rate = 4.;
    float expansion = 0.;
    float soot_yield = 0.35;
#endif
};

uint fine_src_coarse_index(int3 p, int3 cdims) {
    if (any(p < 0) || any(p >= cdims)) return 0xffffffffu;
    uint row = coarse_page_load(sparse_tile_key(uint3(p), coarse_page_dims));
    return row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(p));
}

uint fine_src_index(int3 p, int3 fdims) {
    if (any(p < 0) || any(p >= fdims)) return 0xffffffffu;
    uint row = page_load(sparse_tile_key(uint3(p), page_dims));
    return row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(p));
}

// Overshoot-free, rotationally isotropic 26-neighbor [1,2,1]^3 TVD anti-diffusion
// on fine density (h/2), attenuated in hot flame (t0 > 350 K), matching combustion.slang.
float fine_sharpen_density(int3 p, int3 fdims, float d0, float t0, float dt, float sharpening) {
    if (sharpening <= 0. || dt <= 0. || d0 <= 0.) return d0;
    float cool_w = 1. - smoothstep(350., 850., t0);
    float alpha = clamp(sharpening * cool_w * min(dt * 6.0, 0.35), 0., 0.22);
    if (alpha <= 0.) return d0;
    float d_min = d0, d_max = d0, d_sum = 0.;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int m = abs(dx) + abs(dy) + abs(dz);
                float w = (m == 1) ? 4. : ((m == 2) ? 2. : 1.);
                uint jn = fine_src_index(p + int3(dx, dy, dz), fdims);
                float dn = jn == 0xffffffffu ? 0. : fine_d1_load(jn);
                d_min = min(d_min, dn);
                d_max = max(d_max, dn);
                d_sum += w * dn;
            }
        }
    }
    float d_avg = d_sum * (1. / 56.);
    return clamp(d0 + alpha * (d0 - d_avg), d_min, d_max);
}

#ifdef SMOKE_FINE_CALLBACK_DELTA
float3 sample_coarse_delta(float3 qc, int3 cdims) {
    int3 lo = int3(floor(qc));
    float3 f = qc - float3(lo);
    float3 sum = float3(0.);
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x) {
                int3 b = int3(x, y, z);
                float3 w = lerp(1. - f, f, float3(b));
                uint j = fine_src_coarse_index(clamp(lo + b, int3(0), cdims - 1), cdims);
                if (j != 0xffffffffu) sum += (w.x * w.y * w.z) * coarse_callback_delta_load(j);
            }
    return sum;
}
#endif

void compute(ComputeContext ctx, Inputs i) {
    uint id = ctx.id.x;
    uint key = keys_load(id >> 9);
    uint3 pf = sparse_cell_coord(key, id & 511u, page_dims);
    int3 cdims = int3(coarse_shape_load(0));

#ifdef SMOKE_COLLIDERS
    uint cj = fine_src_coarse_index(int3(pf >> 1), cdims);
    if (cj != 0xffffffffu && (coarse_solid_load(cj) & 8u) != 0u) {
        fine_d_store(id, 0.);
        fine_t_store(id, 0.);
        fine_fuel_store(id, 0.);
        fine_flame_store(id, 0.);
        return;
    }
#endif

    float3 fine_cell = 0.5 * i.cell;
    float3 world = i.origin + (float3(pf) + 0.5) * fine_cell;
    float3 qc = (float3(pf) + 0.5) * 0.5 - 0.5;

#ifdef SMOKE_FINE_MODIFIER_DELTA
    float3 incoming = float3(fine_d1_load(id), fine_t1_load(id), fine_fuel1_load(id));
    float3 q = max(incoming + sample_coarse_delta(qc, cdims), float3(0.));
    float flame = 0.;
#else
    float d_in = fine_d1_load(id);
    float t_in = fine_t1_load(id);
    d_in = fine_sharpen_density(int3(pf), int3(shape_load(0)), d_in, t_in, ctx.dt, i.sharpening);
    if (i.dissipation > 0. && d_in > 0.) {
        d_in = max(0., d_in * exp(-ctx.dt * i.dissipation) - 0.05 * i.dissipation * ctx.dt);
    }
    float3 incoming = float3(
        d_in,
        t_in * exp(-ctx.dt * i.cooling_rate),
        fine_fuel1_load(id)
    );
#ifdef SMOKE_FINE_CALLBACK_DELTA
    incoming += sample_coarse_delta(qc, cdims);
#endif
#ifdef SMOKE_SPHERES
    // Use coarse cell width for surface-shell thickness so total injected mass matches coarse.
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
#endif

    q = max(q, float3(0.));
    fine_d_store(id, q.x);
    fine_t_store(id, q.y);
    fine_fuel_store(id, q.z);
    fine_flame_store(id, flame);

    if (q.x > 5e-4 || q.y > 120. || q.z > 1e-4 || flame > 1e-5) {
        fine_occupied_store(key, 1u);
    }
}
