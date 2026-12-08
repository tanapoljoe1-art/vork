#ifdef SMOKE_STOCK_LAWS
static const float smoke_inlet_swing = .2;

float3 smoke_inlet_centre(float3 extent, float radius) {
    return float3(.5 * extent.x, radius, .5 * extent.z);
}

// Saved passes pair this inlet with a support mask measured in cells.
float3 stock_smoke_inlet(float3 local, float3 extent, float cell_height, float time, float radius, float3 rate) {
    float2 offset = local.xz - .5 * extent.xz - float2(radius * smoke_inlet_swing * sin(time * 4.), 0.);
    float height = 1.5 * cell_height;
    return rate * exp(-dot(offset,offset)/(radius*radius)) * exp(-pow((local.y-height)/height,2.));
}

float3 stock_smoke_inlet_world(float3 local, float3 extent, float time, float radius, float3 rate) {
    float3 offset = (local - smoke_inlet_centre(extent, radius)) / radius;
    offset.x -= smoke_inlet_swing * sin(time * 4.);
    return rate * exp(-dot(offset,offset));
}

float4 stock_smoke_reaction(float3 q, float3 rate, float dt, float cooling_rate, float burn_rate, float soot_yield, float3 u) {
    q.y *= exp(-dt * cooling_rate);
#ifdef SMOKE_OPEN
    q.xz *= exp(-dt * float2(.08,.2));
#endif
    q += dt * rate;
    float burned = min(q.z,q.z*(1.-exp(-burn_rate*dt))*saturate((q.y-300.)/300.));
    q += burned * float3(soot_yield,1500.,-1.);
    float edge = min(min(min(u.x,1.-u.x),min(u.z,1.-u.z)),1.-u.y);
    float edge_factor = exp(-dt*30.*(1.-smoothstep(0.,.12,edge)));
    q.y *= edge_factor;
#ifdef SMOKE_OPEN
    q.xz *= edge_factor;
#endif
    float3 fields = max(q,float3(0.));
    return float4(fields, dt > 0. ? burned / dt : 0.);
}
#else
#include "sim/smoke/grid.slang"
// The author supplies smoke_source(position, time, dt, density/heat/fuel, inputs).
// It returns the updated scalars; rates and combustion are scene choices.
void smoke_sources(ComputeContext ctx, Inputs inputs) {
    uint id = ctx.id.x;
    float3 position = smoke_position(float3(smoke_cell(id)));
    float3 value = smoke_source(position, ctx.time, ctx.dt,
        float3(d1_load(id), t1_load(id), fuel1_load(id)), inputs);
    d_store(id, value.x);
    t_store(id, value.y);
    fuel_store(id, value.z);
}
#endif
