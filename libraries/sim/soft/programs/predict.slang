struct Inputs { float damping; float3 gravity; };
void compute(ComputeContext ctx, Inputs inputs) {
    float h = ctx.dt * step_fraction_load(0);
    if (h == 0 || iteration_load(0) != 0) return;
    uint i = ctx.id.x;
    float3 x = p_load(i);
    split_shift_store(i, 0);
    old_store(i, x);
    if (mass_load(i) == 0.) return;
    float3 v = exp(-inputs.damping * h) * velocity_load(i) + inputs.gravity * h;
    p_store(i, x + h * v);
}
