#ifdef SMOKE_STOCK_LAWS
float smoke_burn(inout float3 q, float dt, float burn_rate, float soot_yield) {
    float burned = min(q.z, q.z * (1. - exp(-burn_rate * dt)) * saturate((q.y - 300.) / 300.));
    q += burned * float3(soot_yield, 1500., -1.);
    return burned;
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
