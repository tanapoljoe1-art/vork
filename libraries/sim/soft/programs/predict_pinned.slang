struct Inputs {
    Geometry source;
    float3 origin;
    float3 originResidual;
    float damping;
    float3 gravity;
};
void compute(ComputeContext ctx, Inputs inputs) {
    if (iteration_load(0) != 0) return;
    uint i = ctx.id.x;
    float h = ctx.dt * step_fraction_load(0);
    float3 x = p_load(i);
    split_shift_store(i, 0);
    old_store(i, x);
    if (mass_load(i) == 0.) {
        float3 translation = geometry_relative_translation(inputs.source, inputs.origin, inputs.originResidual);
        float3 local = geometry_POSITION_load(inputs.source, i);
        p_store(i, translation + geometry_direction_to_world(inputs.source, local));
        return;
    }
    if (h == 0.) return;
    float3 v = exp(-inputs.damping * h) * velocity_load(i) + inputs.gravity * h;
    p_store(i, x + h * v);
}
