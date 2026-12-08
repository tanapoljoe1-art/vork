struct Inputs {};
void compute(ComputeContext ctx, Inputs inputs) {
    float h = ctx.dt * step_fraction_load(0);
    if (h == 0) return;
    uint i = ctx.id.x;
    if (attempt_error_load(0) != 0) {
        p_store(i, old_load(i));
    } else if (moving_load(0) == 0 || iteration_load(0) == last_iteration_load(0)) {
        velocity_store(i, (p_load(i)-old_load(i)-split_shift_load(i))/h);
    }
}
