#include "sim/smoke/grid.slang"
// d,t,f: cell-centred scalar generations. v: negative MAC face velocities.
// d1,t1,f1,v1: distinct outputs. No in-place neighbour updates.
#include "sim/smoke/velocity.slang"
// The first RK sample starts exactly on a cell centre or a MAC face.
struct SmokeFaces {
    float3 low;
    float3 high;
};
SmokeFaces smoke_faces(int3 p) {
    SmokeFaces faces;
    for (int axis = 0; axis < 3; ++axis) {
        int3 e = int3(0); e[axis] = 1;
        faces.low[axis] = smoke_face(p,axis);
        faces.high[axis] = smoke_face(p+e,axis);
    }
    return faces;
}
float3 smoke_lattice_velocity(int3 p, int face, SmokeFaces faces) {
    float3 sum = faces.low + faces.high;
    if (face < 0) return .5 * sum;
    float3 velocity = faces.low;
    int3 back = int3(0); back[face] = 1;
    for (int axis = 0; axis < 3; ++axis) {
        if (axis == face) continue;
        int3 e = int3(0); e[axis] = 1;
        velocity[axis] = .25 * (sum[axis] + smoke_face(p-back,axis) + smoke_face(p+e-back,axis));
    }
    return velocity;
}
#ifdef SMOKE_SUBSTEPS
#ifndef SMOKE_CFL
#define SMOKE_CFL 1.
#endif
bool smoke_retry(float displacement) {
    if (displacement <= SMOKE_CFL) return false;
    substeps_atomic_max(0,uint(ceil(min(displacement/SMOKE_CFL,2147483648.))));
    return true;
}
#endif
float3 smoke_departure(int3 site, int face, float dt, SmokeFaces faces) {
    float3 q = float3(site);
    if (face >= 0) q[face] -= .5;
    float3 initial = smoke_lattice_velocity(site,face,faces);
    if (all(initial == 0.)) return q;
    #ifdef SMOKE_SUBSTEPS
    float3 firstDistance = abs(dt*initial/SMOKE_CELL);
    if (smoke_retry(max(firstDistance.x,max(firstDistance.y,firstDistance.z)))) return q;
#endif
    float3 half=q-.5*dt*initial/SMOKE_CELL;
    float3 delta = -dt*smoke_velocity(half)/SMOKE_CELL;
#ifdef SMOKE_SUBSTEPS
    float distance = max(abs(delta.x),max(abs(delta.y),abs(delta.z)));
    if (smoke_retry(distance)) return q;
#endif
    float3 departure=q+delta;
#ifdef SMOKE_COLLIDERS
    int steps=int(ceil(min(1.,max(max(abs(delta.x),abs(delta.y)),abs(delta.z)))*2.));
    for(int i=1;i<=steps;++i) {
        float3 probe=q+(float(i)/float(steps))*delta;
        if((smoke_flags(int3(floor(probe+.5)))&8u)!=0u) return q+(float(i-1)/float(steps))*delta;
    }
#endif
    return departure;
}
// Each MAC component has its own lattice. A negative axis selects the
// cell-centred density, temperature and fuel triplet.
float3 smoke_donor(int3 p, int axis) {
    if (axis >= 0) return float3(smoke_face(p, axis));
#ifdef SMOKE_COMMITTED_VELOCITY
    if (in_halo(p)) return scalarHalo[halo_index(p)];
#endif
#ifdef SMOKE_OPEN
    if (smoke_ambient_cell(p)) return float3(0.);
#endif
    uint j = smoke_index(p);
#ifdef SPARSE_FIELD_VIEW
    if (j == 0xffffffffu) return smoke_field(float3(.5)).background;
#else
    if (j == 0xffffffffu) return float3(0.);
#endif
    return float3(d_load(j), t_load(j), fuel_load(j));
}

float3 smoke_limited_slope(float3 a, float3 b) {
    // Monotonized central slope: retain the centred derivative wherever both
    // one-sided differences admit it without creating a new extremum.
    return .5 * (sign(a) + sign(b)) * min(.5 * abs(a + b), 2. * min(abs(a), abs(b)));
}
// Average two swept pieces of a unit cell. Each donor reconstructs a
// linear profile about its cell average with a monotonized central slope.
// The correction is a slope difference, so it telescopes for uniform flow.
float3 smoke_remap_axis(float3 a, float3 b, float3 c, float3 d, float t) {
    float3 delta = c - b;
    float3 m0 = smoke_limited_slope(b - a, delta);
    float3 m1 = smoke_limited_slope(delta, d - c);
    return lerp(b, c, t) + .5 * t * (1. - t) * (m0 - m1);
}
float3 smoke_stencil_donor<let sharedStencil:bool>(int3 p, int axis) {
#ifdef SMOKE_COMMITTED_VELOCITY
    if (sharedStencil) {
        uint index = halo_index(p);
        return axis >= 0 ? float3(velocityHalo[index][max(axis,0)]) : scalarHalo[index];
    }
#endif
    return smoke_donor(p,axis);
}
// Apply the bounded one-dimensional remap successively in x, y and z.
// Face components use the same reconstruction on their own staggered grids.
float3 smoke_reconstruct<let sharedStencil:bool>(int3 lo,float3 f,int axis) {
    float3 planes[4];
    bool alignedY = f.y == 0.;
    bool alignedZ = f.z == 0.;
    for (int z = alignedZ ? 1 : 0; z < (alignedZ ? 2 : 4); z++) {
        float3 rows[4];
        for (int y = alignedY ? 1 : 0; y < (alignedY ? 2 : 4); y++) {
            int3 p = lo + int3(-1, y - 1, z - 1);
            if (f.x == 0.) {
                rows[y] = smoke_stencil_donor<sharedStencil>(p+int3(1,0,0),axis);
                continue;
            }
            rows[y] = smoke_remap_axis(smoke_stencil_donor<sharedStencil>(p, axis), smoke_stencil_donor<sharedStencil>(p + int3(1,0,0), axis),
                                    smoke_stencil_donor<sharedStencil>(p + int3(2,0,0), axis), smoke_stencil_donor<sharedStencil>(p + int3(3,0,0), axis), f.x);
        }
        planes[z] = alignedY ? rows[1] : smoke_remap_axis(rows[0], rows[1], rows[2], rows[3], f.y);
    }
    return alignedZ ? planes[1] : smoke_remap_axis(planes[0], planes[1], planes[2], planes[3], f.z);
}

float3 smoke_remap(float3 q, int axis) {
    if (axis >= 0) q[axis] += .5;
    int3 lo = int3(floor(q));
    float3 f = q - float3(lo);
    // At an exact lattice site the limiter correction and every other donor
    // have zero weight. This occurs throughout quiescent ambient air.
    if (all(f == 0.)) return smoke_donor(lo,axis);
#ifdef SMOKE_COMMITTED_VELOCITY
    if (in_halo(lo-1) && in_halo(lo+2)) return smoke_reconstruct<true>(lo,f,axis);
#endif
    return smoke_reconstruct<false>(lo,f,axis);
}

#ifdef SMOKE_DUAL_REST
void smoke_rest_donors(int3 p, out float3 r0, out float3 r1) {
    if (any(p < 0) || any(p >= SMOKE_DIMS)) { r0 = float3(0.); r1 = float3(0.); return; }
    uint j = smoke_index(p);
    if (j == 0xffffffffu) { r0 = float3(0.); r1 = float3(0.); return; }
    r0 = rest0_load(j);
    r1 = rest1_load(j);
}

void smoke_trilinear_rest_pair(float3 q, out float3 out0, out float3 out1) {
    int3 lo = int3(floor(q));
    float3 f = q - float3(lo);
    if (all(f == 0.)) {
        smoke_rest_donors(lo, out0, out1);
        return;
    }
    out0 = float3(0.);
    out1 = float3(0.);
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x) {
                int3 b = int3(x, y, z);
                float3 w = lerp(1. - f, f, float3(b));
                float weight = w.x * w.y * w.z;
                float3 r0, r1;
                smoke_rest_donors(lo + b, r0, r1);
                out0 += weight * r0;
                out1 += weight * r1;
            }
}
#endif

void smoke_advect(ComputeContext ctx) {
    uint id = ctx.id.x;
    int3 p = smoke_cell(id);
    SmokeFaces faces = smoke_faces(p);
#ifdef SMOKE_SUBSTEPS
    uint donor = smoke_index(p);
    float prior = substeps_load(1)!=0u && donor!=0xffffffffu ? flame_load(donor) : 0.;
    flame_prior_store(id,prior);
    float3 distance = max(abs(faces.low),abs(faces.high))*ctx.dt/SMOKE_CELL;
    if (smoke_retry(max(distance.x,max(distance.y,distance.z)))) {
        // Overwrite every trial scratch output with the unmoved committed state so
        // aliased columns (d1/rhs, t1/curl_z, high1/high2, edge1/edge2) never leak
        // stale previous-tick values into sources, forces or centre_velocity.
        float3 keep = smoke_donor(p, -1);
#ifdef SMOKE_MACCORMACK
        q_hat_store(id, keep);
#else
        d1_store(id, keep.x);
        t1_store(id, keep.y);
        fuel1_store(id, keep.z);
#endif
#ifdef SMOKE_DUAL_REST
        float3 kr0, kr1;
        smoke_rest_donors(p, kr0, kr1);
        rest0_1_store(id, kr0);
        rest1_1_store(id, kr1);
#endif
        float3 keep_v = 0.;
        for (int a = 0; a < 3; a++) {
#ifdef SMOKE_OPEN
            if (p[a] + 1 == SMOKE_DIMS[a])
                high1_store(smoke_high_slot(p, a), faces.high[a]);
#endif
#ifdef SMOKE_AMBIENT_EDGE
            int3 next = p;
            next[a]++;
            if ((p[a]&7)==7 && next[a]<SMOKE_DIMS[a] &&
                edge_page_load(sparse_tile_key(uint3(next),page_dims))==0xffffffffu)
                edge1_store(sparse_tile_face_slot(id>>9,uint3(p),a), faces.high[a]);
#endif
            if (!smoke_wall(p, a)) keep_v[a] = faces.low[a];
        }
#ifdef SMOKE_MACCORMACK
        v_hat_store(id, keep_v);
#else
        v1_store(id, keep_v);
#endif
        return;
    }
#endif
    float3 q_dep = smoke_departure(p, -1, ctx.dt, faces);
    float3 value = smoke_remap(q_dep, -1);
#ifdef SMOKE_MACCORMACK
    q_hat_store(id, value);
#else
    d1_store(id, value.x);
    t1_store(id, value.y);
    fuel1_store(id, value.z);
#endif
#ifdef SMOKE_DUAL_REST
    if (ctx.dt <= 0. || (all(value == 0.) && all(faces.low == 0.) && all(faces.high == 0.))) {
        rest0_1_store(id, float3(0.));
        rest1_1_store(id, float3(0.));
    } else {
        float3 step_world = (q_dep - float3(p)) * SMOKE_CELL;
        float P = max(SMOKE_DETAIL_PERIOD, 1e-3);
        float prev_t = max(0., ctx.time - ctx.dt);
        bool reset0 = floor(ctx.time / P) != floor(prev_t / P);
        bool reset1 = floor(ctx.time / P + 0.5) != floor(prev_t / P + 0.5);
        float3 r0, r1;
        smoke_trilinear_rest_pair(q_dep, r0, r1);
        rest0_1_store(id, reset0 ? float3(0.) : (r0 + step_world));
        rest1_1_store(id, reset1 ? float3(0.) : (r1 + step_world));
    }
#endif
    float3 velocity = 0.;
    for (int a = 0; a < 3; a++) {
#ifdef SMOKE_OPEN
        if (p[a] + 1 == SMOKE_DIMS[a]) {
            int3 upper = p;
            upper[a] += 1;
            high1_store(smoke_high_slot(p,a), smoke_remap(smoke_departure(upper,a,ctx.dt,smoke_faces(upper)),a).x);
        }
#endif
#ifdef SMOKE_AMBIENT_EDGE
        int3 next = p;
        next[a]++;
        if ((p[a]&7)==7 && next[a]<SMOKE_DIMS[a] &&
            edge_page_load(sparse_tile_key(uint3(next),page_dims))==0xffffffffu)
            edge1_store(sparse_tile_face_slot(id>>9,uint3(p),a),smoke_remap(smoke_departure(next,a,ctx.dt,smoke_faces(next)),a).x);
#endif
        if (!smoke_wall(p, a))
            velocity[a] = smoke_remap(smoke_departure(p,a,ctx.dt,faces), a).x;
    }
#ifdef SMOKE_MACCORMACK
    v_hat_store(id, velocity);
#else
    v1_store(id, velocity);
#endif
}
