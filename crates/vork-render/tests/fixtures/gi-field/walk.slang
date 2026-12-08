import gi_emitter_walk;
import implicit_grid;
import hit_geometry;

// Selected descriptor budget.
struct FixtureGeometry : IHitGeometry {
    uint selectedLimit;
    uint word(uint at) {
        if(at==3u || at==19u) return 1u;
        if(at==9u) return 32u;
        if(at==25u) return selectedLimit;
        return 0u;
    }
    uint load(uint buffer,uint index) { return 0u; }
};

// A negative layer between two positive layers gives two trilinear roots.
struct Slab : IImplicitGrid {
    uint3 dimensions() { return uint3(3); }
    uint cell_step(uint3 cell) { return 1u; }
    float value(uint3 vertex) { return vertex.z==1u ? -1. : 1.; }
};

[[vk::binding(0,0)]] RWStructuredBuffer<uint> result;
[shader("compute")][numthreads(1,1,1)]
void numerical_test() {
    FixtureGeometry geometry;geometry.selectedLimit=result[0];
    let rejectFirst=result[1]!=0u;
    let rejectLast=result[2]!=0u;
    var walk=GiEmitterWalk.begin(false,true,true);
    uint accepted=0u,continuations=0u;
    uint phase;
    while(walk.next(5u,true,phase)) {
        if(phase==0u) continue;
        if(phase==2u) {continuations++;continue;}
        let root=implicit_grid_hit(Slab(),0.,float3(0.,0.,-2.),float3(0.,0.,1.),walk.minimum,4.);
        let t=root.distance;
        if(!walk.visit_root(geometry,16u,root.found)) {walk.phase=2u;continue;}
        let rejected=t<2. ? rejectFirst : rejectLast;
        walk.shade_root(t,rejected);
        if(!rejected) accepted=t<2. ? 1u : 2u;
    }
    result[0]=walk.crossings;
    result[1]=walk.steps;
    result[2]=accepted;
    result[3]=continuations;
}
