#include "sim/smoke/grid.slang"
float smoke_forced_face(int3 p,int a) {
#ifdef SMOKE_OPEN
#ifdef SMOKE_CLOSED_FACES
    if (smoke_wall(p,a)) return 0.;
#endif
    if (p[a] >= SMOKE_DIMS[a]) return high2_load(smoke_high_slot(p,a));
#endif
#ifdef SMOKE_AMBIENT_EDGE
    if (smoke_index(p)==0xffffffffu) {
        int3 lower=p; lower[a]--;
        uint owner = smoke_index(lower);
        return owner==0xffffffffu ? 0. : edge2_load(sparse_tile_face_slot(owner>>9,uint3(lower),a));
    }
#endif
    return smoke_wall(p,a)?0.:v2_load(smoke_index(p))[a];}
void smoke_divergence(ComputeContext ctx) {
    uint id=ctx.id.x;int3 p=smoke_cell(id);float divergence=0.;
    for(int a=0;a<3;a++) {
        int3 e=int3(0);e[a]=1;
        divergence+=(smoke_forced_face(p+e,a)-smoke_forced_face(p,a))/SMOKE_CELL[a];
    }
#ifdef SMOKE_OPEN
    divergence -= expansion * flame_load(id);
#endif
    rhs_store(smoke_pressure_slot(id),divergence);
    float pressure = 0.;
#ifdef SMOKE_FIRST_RED
    if (((p.x+p.y+p.z)&1)==0) {
        float diagonal = 0.;
        for (int axis=0; axis<3; ++axis) {
            int3 e=int3(0); e[axis]=1;
            float w=1./(SMOKE_CELL[axis]*SMOKE_CELL[axis]);
            if (p[axis]==0 && !smoke_wall(p,axis)) diagonal+=2.*w;
            if (p[axis]+1==SMOKE_DIMS[axis] && !smoke_wall(p+e,axis)) diagonal+=2.*w;
            if (p[axis]>0) diagonal+=w;
            if (p[axis]+1<SMOKE_DIMS[axis]) diagonal+=w;
        }
        if (diagonal>0.) pressure=lerp(0.,(0.-divergence)/diagonal,SMOKE_FIRST_RED);
    }
#endif
    pressure_store(smoke_pressure_slot(id),pressure);
}
