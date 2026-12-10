#include "sim/smoke/grid.slang"
void smoke_project(ComputeContext ctx) {
    uint id=ctx.id.x;int3 p=smoke_cell(id);float3 velocity=v2_load(id);
    for(int a=0;a<3;a++) {
        int3 e=int3(0);e[a]=1;
#ifdef SMOKE_OPEN
        if (p[a] + 1 == SMOKE_DIMS[a]) {
            uint slot = smoke_high_slot(p,a);
            float wallCorrection = (smoke_flags(p)&(16u<<a))==0u ? smoke_aperture(p,a,true)*2.*pressure_load(smoke_pressure_slot(id))/SMOKE_CELL[a] : 0.;
            high_store(slot, smoke_wall(p+e,a) ? 0. : high2_load(slot) + wallCorrection);
        }
#ifdef SMOKE_CLOSED_FACES
        if (p[a]==0 && smoke_wall(p,a)) { velocity[a]=0.; continue; }
#endif
        if (p[a] == 0 && (smoke_flags(p)&(1u<<a))==0u) {
            velocity[a] -= smoke_aperture(p,a,false)*2.*pressure_load(smoke_pressure_slot(id))/SMOKE_CELL[a];
#ifdef SMOKE_WARN_OPEN_FLOOR
            if (a == 1) {
                float ambient_inflow = velocity.y;
#ifdef SMOKE_CUT_FACES
                ambient_inflow -= wall_velocity_load(id).y;
#endif
                // Use the sparse activity floors for motion and fuel. A
                // residual aperture on an otherwise covered face can carry
                // sub-threshold flow. Wall motion is excluded.
                if (ambient_inflow > 1e-4 && fuel_load(id) > 1e-7 && flame_load(id) == 0.) {
                    // Advected fuel alone cannot tell us where the inlet is.
                    float local_fuel_rate = 0.;
#ifdef SMOKE_ACCUMULATED_RATES
                    local_fuel_rate += rates_load(id).z;
#endif
#ifdef SMOKE_SPHERES
                    float3 world = SMOKE_ORIGIN + (float3(p) + .5) * SMOKE_CELL;
                    local_fuel_rate += sphere_value(0., world, 3u, 0u, 1., sphere_count, SMOKE_CELL.x);
#endif
                    if (local_fuel_rate > 0.)
                        open_floor_status_atomic_min(0, ctx.frame);
                }
            }
#endif
            continue;
        }
#endif
#ifdef SMOKE_AMBIENT_EDGE
        if ((p[a]&7)==7 && p[a]+1<SMOKE_DIMS[a] && smoke_index(p+e)==0xffffffffu) {
            uint slot=sparse_tile_face_slot(id>>9,uint3(p),a);
            edge_store(slot,edge2_load(slot)+smoke_aperture(p+e,a,false)*pressure_load(smoke_pressure_slot(id))/SMOKE_CELL[a]);
        }
        if (p[a]>0 && (p[a]&7)==0 && smoke_index(p-e)==0xffffffffu) {
            if ((smoke_flags(p)&(1u<<a))==0u)
                velocity[a]-=smoke_aperture(p,a,false)*pressure_load(smoke_pressure_slot(id))/SMOKE_CELL[a];
            continue;
        }
#endif
        if((smoke_flags(p)&(1u<<a))!=0u) continue;
        velocity[a]=smoke_wall(p,a)?0.:velocity[a]-smoke_aperture(p,a,false)*(pressure_load(smoke_pressure_slot(id))-pressure_load(smoke_pressure_slot(smoke_index(p-e))))/SMOKE_CELL[a];
    }
    v_store(id,velocity);
}
