#include "sim/sparse/grid.slang"
struct Inputs {
    float3 cell;
    float3 origin;
    uint sphere_count;
    uint vent;
};
bool inlet_live(uint3 tile, Inputs i) {
    float3 low = float3(8u*tile)*i.cell;
    float3 high = float3(min(8u*(tile+1u),shape_load(0)))*i.cell;
    for (uint j=0;j<i.sphere_count;++j) {
        float3 center=spheres_load(4*j)-i.origin;
        float3 gap=max(max(low-center,center-high),0.);
        float reach=spheres_load(4*j+1).x;
#ifdef SMOKE_SURFACE_REGION
        if (spheres_load(4*j+3).y!=0.) reach+=i.cell.x;
#endif
        if (length(gap)<reach) return true;
    }
    return false;
}
void mark_tiles(uint3 tile, uint3 n, uint3 halo, uint vent) {
    int3 first = max(int3(tile)-int3(halo),0);
    int3 last = min(int3(tile)+int3(halo),int3(n)-1);
    // A component touching an unobstructed domain face already has a pressure
    // outlet. Keep the ceiling corridor for interior sources and collider rooms.
    if (vent == 2u || (vent == 1u && all(first > 0) && all(last < int3(n)-1)))
        last.y = int(n.y)-1;
    for (int z=first.z; z<=last.z; ++z)
        for (int y=first.y; y<=last.y; ++y)
            for (int x=first.x; x<=last.x; ++x)
                support_atomic_or(uint(x)+n.x*(uint(y)+n.y*uint(z)),1u);
}

void mark_halo(uint3 tile, uint3 n, float3 speed, float dt, Inputs i) {
    // Both traces, two reconstruction neighbours, and two tiles of pressure air.
    uint3 halo = uint3(min(ceil((speed*dt/i.cell + 2.)/8.) + 2.,float3(n)));
    mark_tiles(tile,n,halo,i.vent);
}

#ifdef SMOKE_INLET_SCAN
void compute(ComputeContext tick, Inputs i) {
    uint key = tick.id.x;
    if (old_page_load(key) != 0xffffffffu) return;
    uint3 tile = sparse_tile_coord(key,support_dims);
    bool live = inlet_live(tile,i);
    occupied_store(key,uint(live));
    if (live) mark_halo(tile,support_dims,0.,tick.dt,i);
}
#else
float4 sparse_row_signal(uint key,uint row,uint lane,ComputeContext tick,Inputs i) {
    uint3 n = support_dims;
    uint3 tile = sparse_tile_coord(key,n);
    bool live = inlet_live(tile,i);
    float3 speed = 0.;
    float threshold = occupied_load(key) != 0u ? .25 : 1.;
    for (uint offset = lane; offset < 512; offset += 64u) {
        uint3 cell = sparse_cell_coord(key,offset,n);
        uint3 shape = shape_load(0);
        if (any(cell >= shape)) continue;
        uint id = row*512u+offset;
        float3 v = abs(v_load(id));
#ifdef SMOKE_OPEN
        for (int axis=0;axis<3;++axis) {
#ifdef SMOKE_AMBIENT_EDGE
            uint3 upper = cell; upper[axis]++;
            if ((cell[axis]&7u)==7u && upper[axis]<shape[axis] &&
                old_page_load(sparse_tile_key(upper,n))==0xffffffffu)
                v[axis]=max(v[axis],abs(edge_load(sparse_tile_face_slot(row,cell,axis))));
#endif
            if (cell[axis]+1u == shape[axis])
                v[axis] = max(v[axis],abs(high_load(sparse_exterior_slot(cell,shape,axis))));
        }
#endif
        speed = max(speed,v);
        live = live || d_load(id)>1e-7*threshold || t_load(id)>1e-4*threshold || fuel_load(id)>1e-7*threshold;
    }
    // The reduction takes the maximum over all lanes. Material outranks
    // velocity alone, which outranks ambient air.
    return float4(speed,live ? 2. : any(speed > 1e-4*threshold) ? 1. : 0.);
}
void sparse_commit_signal(uint key,float4 result,ComputeContext tick,Inputs i) {
    occupied_store(key,uint(result.w > 0.));
#ifdef SMOKE_TRACER_DOMAIN
    // Pressure and transport still see the complete padded air around every
    // material tile. A velocity-only clear-air tile cannot independently grow it.
    if (result.w < 2.) return;
#else
    if (result.w == 0.) return;
#endif
    uint3 tile = sparse_tile_coord(key,support_dims);
#ifdef SMOKE_FREE_AIR
    if (result.w == 1.) {
        // Pressure induces small velocities throughout the padded air. Giving
        // each of these rows its own pressure halo expands it again every tick.
        // Retain the moving row. Grow only along axes where advection into an
        // ambient neighbour can carry a velocity above the entry threshold.
        float3 travel = result.xyz*tick.dt/i.cell;
        float3 transported = min(travel,1.)*max(result.x,max(result.y,result.z));
        uint3 reach = uint3(min(ceil((travel+2.)/8.),float3(support_dims)));
        reach = uint3(transported.x>1e-4 ? reach.x : 0u,
                      transported.y>1e-4 ? reach.y : 0u,
                      transported.z>1e-4 ? reach.z : 0u);
        mark_tiles(tile,support_dims,reach,0u);
        return;
    }
#endif
    mark_halo(tile,support_dims,result.xyz,tick.dt,i);
}
#endif
