void compute(ComputeContext tick, Inputs inputs) {
    let selected : functype(Cell, Inputs) -> SmokeRate = source;
    SmokeDomain grid = smoke_domain();
    uint id = tick.id.x;
    int3 p = grid.smoke_cell(id);
    float3 q = float3(d_load(id), t_load(id), fuel_load(id));
    SmokeRate contribution = source(grid.context(float3(p), grid.cell_velocity(p), q, tick), inputs);
    float3 rate = float3(contribution.density, contribution.temperature, contribution.fuel);
    float3 previous = rates_load(id);
    float3 sum = previous + rate;
    bool3 invalid = !smoke_finite(rate) | ((rate < 0.) & bool3(true,false,true)) | !smoke_finite(sum);
    if (any(invalid)) smoke_invalid(tick.frame, grid.logical_cell(p), invalid);
    rates_store(id, float3(invalid.x ? previous.x : sum.x,
                           invalid.y ? previous.y : sum.y,
                           invalid.z ? previous.z : sum.z));
}
