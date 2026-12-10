#ifndef SMOKE_RESOLUTION
#define SMOKE_RESOLUTION(dims) dims
#endif
#if defined(SMOKE_WARN_OPEN_FLOOR) && defined(SMOKE_SPHERES)
#include "sim/smoke/sphere.slang"
#endif
struct Inputs {
    float3 cell = float3(1.);
    float3 origin = float3(0.);
#if defined(SMOKE_WARN_OPEN_FLOOR) && defined(SMOKE_SPHERES)
    uint sphere_count = 0u;
#endif
};
struct SmokeDomain {
    int3 SMOKE_DIMS;
    float3 SMOKE_CELL;
    float3 SMOKE_ORIGIN;
#if defined(SMOKE_WARN_OPEN_FLOOR) && defined(SMOKE_SPHERES)
    uint sphere_count;
#endif
#include "sim/smoke/project.slang"
};
void compute(ComputeContext ctx, Inputs i) {
    SmokeDomain domain = {int3(SMOKE_RESOLUTION(v2_dims)), i.cell, i.origin
#if defined(SMOKE_WARN_OPEN_FLOOR) && defined(SMOKE_SPHERES)
        , i.sphere_count
#endif
    };
    domain.smoke_project(ctx);
}
