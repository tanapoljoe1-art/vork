#include "sim/smoke/grid.slang"
float smoke_face_global(int3 p,int a) {
#ifdef SMOKE_OPEN
    // The pressure solve owns the normal face velocity. Incoming ambient
    // gas carries no tangential momentum. Extrapolating that momentum back
    // into the box feeds vortices at an open boundary on every substep.
    int3 last = SMOKE_DIMS - 1;
    last[a] += 1;
    if (any(p < 0) || any(p > last)) {
        int3 inside = clamp(p, int3(0), SMOKE_DIMS - 1);
        for (int normal = 0; normal < 3; ++normal) {
            if (normal == a) continue;
            if (p[normal] < 0) {
                uint id = smoke_index(inside);
                if (id != 0xffffffffu && v_load(id)[normal] > 0.) return 0.;
            }
            if (p[normal] > last[normal] && high_load(smoke_high_slot(inside,normal)) < 0.) return 0.;
        }
    }
    if (p[a] >= SMOKE_DIMS[a]) return high_load(smoke_high_slot(p, a));
#endif
#ifdef SMOKE_COMMITTED_VELOCITY
    // The previous projection already enforced zero normal flux at inactive
    // tile faces. Read the committed face once, including moving-wall values.
#ifndef SMOKE_OPEN
    if (p[a] <= 0 || p[a] >= SMOKE_DIMS[a]) return 0.;
#endif
    uint id = smoke_index(p);
#ifdef SMOKE_AMBIENT_EDGE
    if (id == 0xffffffffu && p[a] > 0 && (p[a] & 7) == 0 && all(p >= 0) && all(p < SMOKE_DIMS)) {
        int3 lower = p;
        lower[a]--;
        uint owner = smoke_index(lower);
        if (owner != 0xffffffffu) return edge_load(sparse_tile_face_slot(owner>>9,uint3(lower),a));
    }
#endif
    return id == 0xffffffffu ? 0. : v_load(id)[a];
#else
    return smoke_wall(p,a)?0.:v_load(smoke_index(p))[a];
#endif
}
float smoke_face(int3 p,int a) {
#ifdef SMOKE_COMMITTED_VELOCITY
    if (in_halo(p)) return velocityHalo[halo_index(p)][a];
#endif
    return smoke_face_global(p,a);
}
float smoke_trilinear_face<let sharedStencil:bool>(int3 lo,float3 f,int a) {
    float value=0.;
#ifdef SMOKE_COMMITTED_VELOCITY
    uint start=sharedStencil ? halo_index(lo) : 0u;
#endif
    for(int z=0;z<2;z++) for(int y=0;y<2;y++) for(int x=0;x<2;x++) {
        int3 b=int3(x,y,z);float3 w=lerp(1.-f,f,float3(b));
        float face;
#ifdef SMOKE_COMMITTED_VELOCITY
        if (sharedStencil) face=velocityHalo[start+uint(x)+8u*uint(y)+64u*uint(z)][a];
        else
#endif
            face=smoke_face(lo+b,a);
        value+=w.x*w.y*w.z*face;
    }
    return value;
}
float smoke_sample_face(float3 q,int a) {
    q[a]+=.5;
    int3 lo=int3(floor(q));float3 f=q-float3(lo);
#ifdef SMOKE_COMMITTED_VELOCITY
    if (in_halo(lo) && in_halo(lo+1)) return smoke_trilinear_face<true>(lo,f,a);
#endif
    return smoke_trilinear_face<false>(lo,f,a);
}
float3 smoke_velocity(float3 q) {
    return float3(smoke_sample_face(q,0),smoke_sample_face(q,1),smoke_sample_face(q,2));
}
