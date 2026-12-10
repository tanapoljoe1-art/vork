// Mark active 8^3 fine tiles (each covering a 4x4x4 sub-octant of one coarse
// 8^3 tile) strictly around material and inlets — never allocating the clear-air
// coarse pressure halo.
#include "sim/sparse/grid.slang"

struct Inputs {
    float3 cell;
    float3 origin;
    uint sphere_count;
};

bool fine_inlet_live(uint3 ftile, Inputs i) {
    float3 fine_cell = 0.5 * i.cell;
    float3 low = float3(8u * ftile) * fine_cell;
    float3 high = float3(min(8u * (ftile + 1u), fine_shape_load(0))) * fine_cell;
    for (uint j = 0u; j < i.sphere_count; ++j) {
        float field = spheres_load(4u * j + 1u).y;
        if (field == 2.) continue; // velocity-only sphere creates no material
        float3 center = spheres_load(4u * j) - i.origin;
        float3 gap = max(max(low - center, center - high), 0.);
        float reach = spheres_load(4u * j + 1u).x + i.cell.x;
        if (length(gap) < reach) return true;
    }
    return false;
}

void mark_fine_halo(uint3 ftile, uint3 fdims, uint3 halo) {
    int3 lo = max(int3(ftile) - int3(halo), int3(0));
    int3 hi = min(int3(ftile) + int3(halo), int3(fdims) - 1);
    for (int z = lo.z; z <= hi.z; ++z)
        for (int y = lo.y; y <= hi.y; ++y)
            for (int x = lo.x; x <= hi.x; ++x)
                support_atomic_or(uint(x) + fdims.x * (uint(y) + fdims.y * uint(z)), 1u);
}

void compute(ComputeContext tick, Inputs i) {
    uint key = tick.id.x;
    uint3 fdims = support_dims;
    uint3 ftile = sparse_tile_coord(key, fdims);

    // Read previous tick's fine-tile occupancy and clear for this tick's fine_sources.
    bool live = tick.dt > 0. && fine_occupied_load(key) != 0u;
    fine_occupied_store(key, 0u);

    if (!live && i.sphere_count > 0u)
        live = fine_inlet_live(ftile, i);

    float3 max_speed = float3(0.);
    uint3 ctile = ftile >> 1;
    uint3 cdims = coarse_page_dims;
    if (all(ctile < cdims)) {
        uint ckey = ctile.x + cdims.x * (ctile.y + cdims.y * ctile.z);
        uint crow = coarse_page_load(ckey);
        if (crow != 0xffffffffu) {
            uint3 cshape = coarse_shape_load(0);
            uint3 sub = (ftile & 1u) * 4u;
            uint3 base_c = 8u * ctile + sub;
            for (uint dz = 0u; dz < 4u; ++dz)
                for (uint dy = 0u; dy < 4u; ++dy)
                    for (uint dx = 0u; dx < 4u; ++dx) {
                        uint3 c = base_c + uint3(dx, dy, dz);
                        if (any(c >= cshape)) continue;
                        uint off = (sub.x + dx) + 8u * ((sub.y + dy) + 8u * (sub.z + dz));
                        uint cid = crow * 512u + off;
                        float3 u = abs(coarse_u_load(cid));
                        float e = coarse_e_load(cid);
                        max_speed = max(max_speed, u + float3(e));
                        if (!live) {
                            // Keep fine band tight around visible smoke, fuel, and hot luminous gas (>120 K);
                            // warm invisible air (<120 K, d<5e-4) emits zero and needs no fine tiles.
                            live = coarse_d_load(cid) > 5e-4
                                || coarse_t_load(cid) > 120.
                                || coarse_fuel_load(cid) > 1e-4
                                || coarse_flame_load(cid) > 1e-5;
#ifdef SMOKE_FINE_CALLBACK_DELTA
                            if (!live) {
                                float3 cd = abs(coarse_callback_delta_load(cid));
                                live = cd.x > 5e-4 || cd.y > 120. || cd.z > 1e-4;
                            }
#endif
                        }
                    }
        }
    }

    if (!live) return;

    float3 fine_cell = 0.5 * i.cell;
    uint3 halo = tick.dt > 0.
        ? clamp(uint3(ceil((max_speed * tick.dt / fine_cell + 2.0) / 8.0)), uint3(1u), uint3(3u))
        : uint3(1u);
    mark_fine_halo(ftile, fdims, halo);
}
