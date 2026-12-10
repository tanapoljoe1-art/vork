#ifndef SMOKE_RESOLUTION
#define SMOKE_RESOLUTION(dims) dims
#endif
struct Inputs {
    float3 cell = float3(1.);
    float3 origin = float3(0.);
#ifdef SMOKE_DUAL_REST
    float detail_period = 1.5;
#endif
};
#ifdef SMOKE_SPARSE
#define SMOKE_COMMITTED_VELOCITY
#define SPARSE_GROUP_TRAVERSAL
groupshared float3 velocityHalo[512];
groupshared float3 scalarHalo[512];
groupshared uint haloPages[8];
#endif
struct SmokeDomain {
    int3 SMOKE_DIMS;
    float3 SMOKE_CELL;
    float3 SMOKE_ORIGIN;
#ifdef SMOKE_DUAL_REST
    float SMOKE_DETAIL_PERIOD;
#endif
#ifdef SMOKE_COMMITTED_VELOCITY
    int3 haloOrigin;
    uint halo_index(int3 p) {
        uint3 local = uint3(p-haloOrigin);
        return local.x + 8u*(local.y+8u*local.z);
    }
    bool in_halo(int3 p) { return all(uint3(p-haloOrigin) < 8u); }
#endif
#include "sim/smoke/advect.slang"
};
void compute(ComputeContext ctx,Inputs i) {
#ifdef SMOKE_COMMITTED_VELOCITY
    // One workgroup advances a 4x4x4 block. Cooperatively load its two-cell
    // halo from the committed directory, including the physical ghost faces.
    uint lane = ctx.id.x & 63u;
    uint block = (ctx.id.x >> 6) & 7u;
    uint3 origin = 8u*sparse_tile_coord(keys_load(ctx.id.x >> 9),page_dims)
                 + 4u*(uint3(block,block>>1,block>>2)&1u);
    SmokeDomain domain = {int3(shape_load(0)),i.cell,i.origin,
#ifdef SMOKE_DUAL_REST
        i.detail_period,
#endif
        int3(origin)-2};
    int3 loCell = clamp(domain.haloOrigin, int3(0), domain.SMOKE_DIMS - 1);
    int3 baseTile = loCell >> 3;
    if (lane < 8u) {
        int3 t = min(baseTile + int3(uint3(lane, lane >> 1, lane >> 2) & 1u), int3(page_dims) - 1);
        uint key = uint(t.x) + page_dims.x * (uint(t.y) + page_dims.y * uint(t.z));
        haloPages[lane] = page_load(key);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint index = lane; index < 512u; index += 64u) {
        int3 p = domain.haloOrigin + int3(uint3(index,index>>3,index>>6)&7u);
        int3 pc = clamp(p, int3(0), domain.SMOKE_DIMS - 1);
        int3 dt = (pc >> 3) - baseTile;
        uint row = haloPages[uint(dt.x) + 2u * uint(dt.y) + 4u * uint(dt.z)];
        uint donor = row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(pc));
        float3 v = 0., q = 0.;
        if (donor != 0xffffffffu) {
            v = v_load(donor);
            q = float3(d_load(donor),t_load(donor),fuel_load(donor));
        }
        if (any(p <= 0) || any(p >= domain.SMOKE_DIMS)
#ifdef SMOKE_AMBIENT_EDGE
            || donor == 0xffffffffu
#endif
        ) {
            v = float3(domain.smoke_face_global(p,0),domain.smoke_face_global(p,1),domain.smoke_face_global(p,2));
#ifdef SMOKE_OPEN
            if (domain.smoke_ambient_cell(p)) q = 0.;
#endif
        }
        velocityHalo[index] = v;
        scalarHalo[index] = q;
    }
    GroupMemoryBarrierWithGroupSync();
    uint3 site = origin + (uint3(lane,lane>>2,lane>>4)&3u);
    if (all(site < uint3(domain.SMOKE_DIMS))) {
        ctx.id.x = (ctx.id.x & ~511u) + sparse_tile_offset(site);
        domain.smoke_advect(ctx);
    }
    GroupMemoryBarrierWithGroupSync();
#else
    SmokeDomain domain = {int3(SMOKE_RESOLUTION(d_dims)),i.cell,i.origin
#ifdef SMOKE_DUAL_REST
        ,i.detail_period
#endif
    };
    domain.smoke_advect(ctx);
#endif
}
