struct Inputs {};
void compute(ComputeContext ctx, Inputs inputs) {
    if (step_fraction_load(0) == 0) return;
    uint4 clock = step_clock_load(0);
    uint error = attempt_error_load(0);
    uint iteration = iteration_load(0);
    uint moving = moving_load(0);
    moving_store(0,0);
    if (error == 0 && moving != 0 && iteration < last_iteration_load(0)) {
        iteration_store(0,iteration+1);
        return;
    }
    iteration_store(0,0);
    if (error != 0) {
        clock.z = error;
        clock.y >>= 1;
    } else {
        clock.x -= clock.y;
        clock.y = min(clock.x, clock.y*2);
    }
    uint attempts = attempts_load(0) + 1;
    attempts_store(0, attempts);
    if (attempts == 255) clock.y = 0;
    step_clock_store(0, clock);
    attempt_error_store(0, 0);
    step_fraction_store(0, float(clock.y) / float(clock.w));
    publish_stop(clock.y == 0 ? 1u : 0u);
}
