import sim;
import sim_callback;
void compute(ComputeContext tick, Inputs inputs) {
    uint slot = tick.id.x;
    if (alive_load(slot) == 0u || age_load(slot) != 0.) return;
    Point p = {position_load(slot), velocity_load(slot), id_load(slot), tick.time + tick.dt, tick.dt};
    ParticleBirth b = source(p, inputs);
    bool invalid = any(!isfinite(b.position)) || any(!isfinite(b.velocity)) ||
        any(!isfinite(b.color)) || !isfinite(b.size) || b.size <= 0. ||
        !isfinite(b.temperature) || !isfinite(b.emission);
    if (b.active && invalid) {
        uint first = status_atomic_compare_exchange(0u, 0xffffffffu, tick.frame);
        if (first == 0xffffffffu || first == tick.frame) status_atomic_min(1u, slot);
    }
    if (!b.active || invalid) { alive_store(slot, 0); size_store(slot, 0.); return; }
    position_store(slot,b.position);
    velocity_store(slot,b.velocity);
    size_store(slot,b.size);
    color_store(slot,b.color);
    temperature_store(slot,b.temperature);
    emission_store(slot,b.emission);
}
