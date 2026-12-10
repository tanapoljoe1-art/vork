void compute(ComputeContext tick, Inputs inputs) {
    let selected : functype(Cell, SmokeRate, Inputs) -> SmokeValues = modifier;
    SmokeDomain grid = smoke_domain();
    uint id = tick.id.x;
    int3 p = grid.smoke_cell(id);
    float3 before = float3(d_load(id), t_load(id), fuel_load(id));
    float3 q = before;
    float3 sum = rates_load(id);
    SmokeRate rate = {sum.x, sum.y, sum.z};
    SmokeValues result = modifier(grid.context(float3(p), grid.cell_velocity(p), q, tick), rate, inputs);
    float3 next = float3(result.density, result.temperature, result.fuel);
    bool3 invalid = !smoke_finite(next) | (next < 0.);
    if (any(invalid)) smoke_invalid(tick.frame, grid.logical_cell(p), invalid);
    else
        q = next;
    density_store(id, q.x);
    temperature_store(id, q.y);
    out_fuel_store(id, q.z);
#ifdef SMOKE_FINE_CALLBACK_DELTA
    float3 prior_delta = substeps_load(1) != 0u ? callback_delta_load(id) : float3(0.);
    callback_delta_store(id, prior_delta + (q - before));
#endif
}
