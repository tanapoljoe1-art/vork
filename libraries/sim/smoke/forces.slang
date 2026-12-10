#include "sim/smoke/grid.slang"
// Authored smoke_force(position, time, density/heat/fuel, inputs) returns m/s^2.
// Evaluate at each MAC face with the adjacent cell-centred scalars averaged.
float3 smoke_quantities(int3 p) {
#ifdef SMOKE_OPEN
    if (smoke_ambient_cell(p)) return float3(0.);
#endif
    uint j=smoke_index(p);
    if (j == 0xffffffffu) return float3(0.);
    return float3(d_load(j),t_load(j),fuel_load(j));
}
#ifdef SMOKE_SURFACE_REGION
#include "sim/smoke/surface_inflow.slang"
#endif
float smoke_apply_force(float v, int axis, int3 face_cell, float3 face, float3 fields, ComputeContext ctx, Inputs inputs) {
#if defined(SMOKE_SURFACE_REGION)
    v=smoke_inlet_velocity(v,axis,face_cell,face,ctx.dt,inputs);
#elif defined(SMOKE_SPHERES)
    v=sphere_value(v,face,2u,uint(axis),ctx.dt,inputs.sphere_count,inputs.cell.x);
#endif
    return v+ctx.dt*smoke_force(face,ctx.time,fields,inputs)[axis];
}
#ifdef SMOKE_VORTICITY
float3 smoke_curl(int3 p) {
    uint j = smoke_index(p);
    return j == 0xffffffffu ? float3(0.) : float3(curl_x_load(j), curl_y_load(j), curl_z_load(j));
}
float3 smoke_confinement(int3 p, Inputs inputs) {
    float3 w = smoke_curl(p);
    if (dot(w, w) < 1e-10) return float3(0.);
    float3 g;
    for (int axis = 0; axis < 3; ++axis) {
        int3 e = int3(0); e[axis] = 1;
        g[axis] = (length(smoke_curl(p + e)) - length(smoke_curl(p - e))) / (2. * SMOKE_CELL[axis]);
    }
    float gl = length(g);
    if (gl < 1e-6) return float3(0.);
    return (inputs.vorticity * SMOKE_CELL.x) * cross(g / gl, w);
}
#endif
#ifdef SMOKE_STOCK_SHAPING
float smoke_viscous_face(int3 p, int a, float v0, float dt, Inputs inputs) {
    if (inputs.viscosity <= 0. || dt <= 0.) return v0;
    float r = inputs.viscosity * dt / max(SMOKE_CELL[a] * SMOKE_CELL[a], 1e-8);
    // Padé-damped explicit weight w = r / (1 + 6r) < 1/6: unconditionally stable for all nu >= 0.
    float w = r / (1. + 6. * r);
    float sum_nb = 0.;
    float count_nb = 0.;
    for (int axis = 0; axis < 3; ++axis) {
        int3 s = int3(0); s[axis] = 1;
        for (int dir = -1; dir <= 1; dir += 2) {
            int3 nb = p + dir * s;
            if (any(nb < 0) || any(nb >= SMOKE_DIMS)) continue;
            if (smoke_wall(nb, a)) continue;
            uint jn = smoke_index(nb);
            float vn = jn == 0xffffffffu ? 0. : v1_load(jn)[a];
            sum_nb += vn;
            count_nb += 1.;
        }
    }
    return v0 + w * (sum_nb - count_nb * v0);
}

void smoke_face_shaping_fields(
    int3 p, int a, float3 qp, float3 qm,
    out float3 grad_T, out float grad_d_mag, out float omega_mag, out float u_speed
) {
    grad_T = float3(0.);
    grad_d_mag = 0.;
    omega_mag = 0.;
    u_speed = 0.;
    float3 q = 0.5 * (qp + qm);
    if (q.x <= 1e-3 && q.y <= 20.) return;
    int3 ea = int3(0); ea[a] = 1;
    float inv_ha = 1. / max(SMOKE_CELL[a], 1e-4);
    float3 gd = float3(0.);
    gd[a] = (qp.x - qm.x) * inv_ha;
    grad_T[a] = (qp.y - qm.y) * inv_ha;
    for (int b = 0; b < 3; ++b) {
        if (b == a) continue;
        int3 eb = int3(0); eb[b] = 1;
        float inv_2hb = 0.25 / max(SMOKE_CELL[b], 1e-4);
        float3 qp_hi = smoke_quantities(p + eb);
        float3 qp_lo = smoke_quantities(p - eb);
        float3 qm_hi = smoke_quantities(p - ea + eb);
        float3 qm_lo = smoke_quantities(p - ea - eb);
        gd[b] = ((qp_hi.x - qp_lo.x) + (qm_hi.x - qm_lo.x)) * inv_2hb;
        grad_T[b] = ((qp_hi.y - qp_lo.y) + (qm_hi.y - qm_lo.y)) * inv_2hb;
    }
    grad_d_mag = length(gd);
#ifdef SMOKE_VORTICITY
    omega_mag = 0.5 * (length(smoke_curl(p)) + length(smoke_curl(p - ea)));
#endif
    uint jp = smoke_index(p);
    uint jm = smoke_index(p - ea);
    float3 vp = jp == 0xffffffffu ? float3(0.) : v1_load(jp);
    float3 vm = jm == 0xffffffffu ? float3(0.) : v1_load(jm);
    float3 vf = 0.5 * (vp + vm);
    vf[a] = vp[a];
    u_speed = length(vf);
}
#endif
void smoke_forces(ComputeContext ctx,Inputs inputs) {
    uint id=ctx.id.x;int3 p=smoke_cell(id);float3 velocity=v1_load(id);
    float3 qp = smoke_quantities(p);
    for(int a=0;a<3;a++) {
        int3 e=int3(0);e[a]=1;float3 q=float3(p);q[a]-=.5;
        float3 qm = smoke_quantities(p-e);
        float3 fields=.5*(qp+qm);
#ifdef SMOKE_OPEN
        if (p[a] + 1 == SMOKE_DIMS[a]) {
            uint slot = smoke_high_slot(p,a);
            high2_store(slot, smoke_wall(p+e,a) ? 0. : smoke_apply_force(high1_load(slot),a,p+e,smoke_position(q+float3(e)),.5*qp,ctx,inputs));
        }
#endif
#ifdef SMOKE_AMBIENT_EDGE
        if ((p[a]&7)==7 && p[a]+1<SMOKE_DIMS[a] && smoke_index(p+e)==0xffffffffu) {
            uint slot = sparse_tile_face_slot(id>>9,uint3(p),a);
            edge2_store(slot,smoke_apply_force(edge1_load(slot),a,p+e,smoke_position(q+float3(e)),.5*qp,ctx,inputs));
        }
#endif
#ifdef SPARSE_FIELD_VIEW
        float3 face = smoke_field(.5-.5*float3(e)).position(float3(p));
#else
        float3 face = smoke_position(q);
#endif
        if (smoke_wall(p,a)) {
            velocity[a] = 0.;
        } else {
            float v_in = velocity[a];
#ifdef SMOKE_STOCK_SHAPING
            v_in = smoke_viscous_face(p, a, v_in, ctx.dt, inputs);
            float v_out = smoke_apply_force(v_in, a, p, face, fields, ctx, inputs);
            if (ctx.dt > 0. && (inputs.disturbance > 0. || inputs.shredding > 0.)) {
                float3 grad_T;
                float grad_d_mag, omega_mag, u_speed;
                smoke_face_shaping_fields(p, a, qp, qm, grad_T, grad_d_mag, omega_mag, u_speed);
                v_out += ctx.dt * smoke_shaping_force(
                    face, ctx.time, ctx.dt, fields, grad_T, grad_d_mag, omega_mag, u_speed, inputs
                )[a];
            }
            velocity[a] = v_out;
#else
            velocity[a] = smoke_apply_force(v_in, a, p, face, fields, ctx, inputs);
#endif
#ifdef SMOKE_COLLIDERS
            // Viscous boundary-layer tangential drag beside moving solid cells so
            // moving obstacles shed genuine trailing shear layers & Karman vortices.
            if ((smoke_flags(p) & 8u) == 0u && (smoke_flags(p - e) & 8u) == 0u) {
                float drag_w = 0.;
                float drag_v = 0.;
                for (int b = 0; b < 3; ++b) {
                    if (b == a) continue;
                    int3 eb = int3(0); eb[b] = 1;
                    for (int s = -1; s <= 1; s += 2) {
                        uint nj = smoke_index(p + s * eb);
                        if (nj != 0xffffffffu) {
                            float cov = covered_load(nj)[a];
                            if (cov > 0.25) {
                                float wv = wall_velocity_load(nj)[a] / cov;
                                if (abs(wv) > 1e-3) {
                                    drag_v += wv;
                                    drag_w += 1.;
                                }
                            }
                        }
                    }
                }
                if (drag_w > 0.) {
                    float blend = min(0.78, 22.0 * ctx.dt);
                    velocity[a] = lerp(velocity[a], drag_v / drag_w, blend);
                }
            }
#endif
        }
    }
#ifdef SMOKE_VORTICITY
    if (inputs.vorticity > 0.) {
        float3 vc0 = smoke_confinement(p, inputs);
        for (int a = 0; a < 3; ++a) {
            int3 e = int3(0); e[a] = 1;
            if (!smoke_wall(p, a))
                velocity[a] += ctx.dt * .5 * (vc0[a] + smoke_confinement(p - e, inputs)[a]);
        }
    }
#endif
    v2_store(id,velocity);
}
