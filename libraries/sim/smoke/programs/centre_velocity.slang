#ifndef SMOKE_RESOLUTION
#define SMOKE_RESOLUTION(dims) dims
#endif
// Cell-centred velocity in domain axes, metres per second.
struct SmokeDomain {
    int3 SMOKE_DIMS;
    float3 SMOKE_CELL;
    float3 SMOKE_ORIGIN;
#include "sim/smoke/grid.slang"
};
struct Inputs {
#ifdef SMOKE_SUBSTEPS
    float3 cell;
    float outer_dt;
#endif
};

void compute(ComputeContext ctx, Inputs i) {
    let id = ctx.id.x;
    let dims = SMOKE_RESOLUTION(velocity_dims);
    SmokeDomain domain = {int3(dims), float3(0.), float3(0.)};
    let cell = uint3(domain.smoke_cell(id));
    let negative = velocity_load(id);
    float3 positive = 0.;
    for (uint axis = 0u; axis < 3u; ++axis) {
        if (cell[axis] + 1u < dims[axis]) {
            int3 upper = int3(cell);
            upper[axis] += 1;
            uint index = domain.smoke_index(upper);
            if (index != 0xffffffffu) positive[axis] = velocity_load(index)[axis];
#ifdef SMOKE_AMBIENT_EDGE
            else positive[axis] = edge_load(sparse_tile_face_slot(id>>9,cell,int(axis)));
#endif
        }
#ifdef SMOKE_OPEN
        else {
            positive[axis] = high_load(domain.smoke_high_slot(int3(cell),int(axis)));
        }
#endif
    }
#ifdef SMOKE_SUBSTEPS
#ifndef SMOKE_CFL
#define SMOKE_CFL 1.
#endif
    if (ctx.dt>0.) {
        float3 distance=max(abs(negative),abs(positive))*ctx.dt/i.cell;
        float demand=max(distance.x,max(distance.y,distance.z))/SMOKE_CFL;
        if (demand>1.) substeps_atomic_max(0,uint(ceil(min(demand,2147483648.))));
        flame_store(id,flame_prior_load(id)+flame_load(id)*(ctx.dt/i.outer_dt));
    }
#endif
    centred_store(id, negative * .5 + positive * .5);
}
