#ifndef SMOKE_RESOLUTION
#define SMOKE_RESOLUTION(dims) dims
#endif
import sim;
import sim_callback;

#ifdef SMOKE_OPEN
#define SMOKE_CLOSED_FACES uint(domain_load(2).x)
#endif
struct SmokeDomain {
    int3 SMOKE_DIMS;
    float3 SMOKE_CELL;
    float3 SMOKE_ORIGIN;
#include "sim/smoke/grid.slang"
#include "sim/smoke/velocity.slang"

    uint logical_cell(int3 p) {
        uint3 cell = uint3(p), dims = uint3(SMOKE_DIMS);
        return cell.x + dims.x * (cell.y + dims.y * cell.z);
    }

    float3 quantities(int3 p) {
#ifdef SMOKE_OPEN
        if (smoke_ambient_cell(p)) return float3(0.);
#endif
        uint id = smoke_index(p);
        if (id == 0xffffffffu) return float3(0.);
        return float3(d_load(id), t_load(id), fuel_load(id));
    }

    float3 cell_velocity(int3 p) {
        return .5 * float3(
            smoke_face(p, 0) + smoke_face(p + int3(1, 0, 0), 0),
            smoke_face(p, 1) + smoke_face(p + int3(0, 1, 0), 1),
            smoke_face(p, 2) + smoke_face(p + int3(0, 0, 1), 2));
    }

    float3 face_velocity(int3 p, int axis, float incoming) {
        float3 v;
        v[axis] = incoming;
        int3 back = int3(0);
        back[axis] = 1;
        for (int a = 0; a < 3; ++a) {
            if (a == axis) continue;
            int3 ea = int3(0);
            ea[a] = 1;
            v[a] = .25 * (smoke_face(p - back, a) + smoke_face(p - back + ea, a)
                        + smoke_face(p, a) + smoke_face(p + ea, a));
        }
        return v;
    }

    Cell context(float3 p, float3 v, float3 q, ComputeContext tick) {
        return {smoke_position(p), v, tick.time, tick.dt,
                q.x, q.y, q.z, SMOKE_ORIGIN, SMOKE_CELL, uint3(SMOKE_DIMS)};
    }
};

SmokeDomain smoke_domain() {
    return {int3(SMOKE_RESOLUTION(d_dims)), domain_load(1), domain_load(0)};
}

bool3 smoke_finite(float3 x) {
    return (asuint(x) & 0x7f800000u) != 0x7f800000u;
}

void smoke_invalid(uint tick, uint element, bool3 invalid) {
    uint first = status_atomic_compare_exchange(0u, 0xffffffffu, tick);
    if (first != 0xffffffffu && first != tick) return;
    for (uint field = 0; field < 3; ++field)
        if (invalid[field]) status_atomic_min(1u + field, element);
}
