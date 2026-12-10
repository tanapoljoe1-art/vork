import sim;
import sim_callback;

void compute(ComputeContext tick, Inputs inputs) {
    uint slot = tick.id.x;
    if (alive_load(slot) == 0u) return;
    uint birth = id_load(slot);
    Point p = {position_load(slot), velocity_load(slot), birth, tick.time, tick.dt};
    float3 a = force(p, inputs);
    bool3 invalid = (asuint(a) & 0x7f800000u) == 0x7f800000u;
    if (any(invalid)) {
        uint first = status_atomic_compare_exchange(0u, 0xffffffffu, tick.frame);
        if (first == 0xffffffffu || first == tick.frame) {
            for (uint axis = 0u; axis < 3u; ++axis)
                if (invalid[axis]) status_atomic_min(1u + axis, slot);
        }
        a = 0.;
    }
    acceleration_store(slot, a);
}
