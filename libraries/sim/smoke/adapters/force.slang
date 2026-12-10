float accelerated_face(SmokeDomain grid, int3 p, int axis, float incoming, float3 fields,
                       ComputeContext tick, Inputs inputs, uint element) {
    int3 e = int3(0);
    e[axis] = 1;
    float3 face = float3(p) - .5 * float3(e);
    Cell c = grid.context(face, grid.face_velocity(p, axis, incoming), fields, tick);
    float3 acceleration = force(c, inputs);
    // Check the product before computing it. A backend may saturate a
    // floating-point overflow to its largest finite value.
    float a = acceleration[axis];
    const float largest = asfloat(0x7f7fffffu);
    bool overflow = tick.dt > 1. && abs(a) > largest / tick.dt;
    // Compute programs compile only to WGSL, which cannot express `precise`:
    // Slang drops the qualifier there and warns (E56005) on every compile.
    float increment = overflow ? 0. : tick.dt * a;
    float previous = incoming;
    overflow = overflow || (previous > 0. && increment > largest - previous)
                        || (previous < 0. && increment < -largest - previous);
    float velocity = previous + increment;
    bool3 invalid = !smoke_finite(acceleration);
    if (overflow || !smoke_finite(float3(velocity)).x) invalid[axis] = true;
    if (any(invalid)) {
        smoke_invalid(tick.frame, element, invalid);
        return incoming;
    }
    return velocity;
}
void compute(ComputeContext tick, Inputs inputs) {
    let selected : functype(Cell, Inputs) -> float3 = force;
    SmokeDomain grid = smoke_domain();
    uint id = tick.id.x;
    int3 p = grid.smoke_cell(id);
    float3 incoming = v_load(id);
    float3 qHere = float3(d_load(id), t_load(id), fuel_load(id));
    float3 next = incoming;
    for (int axis = 0; axis < 3; ++axis) {
        int3 e = int3(0);
        e[axis] = 1;
        uint element = 3u * grid.logical_cell(p) + uint(axis);
        next[axis] = grid.smoke_wall(p,axis) ? 0. :
            accelerated_face(grid,p,axis,incoming[axis],.5*(qHere+grid.quantities(p-e)),tick,inputs,element);
#ifdef SMOKE_OPEN
        if (p[axis] + 1 == grid.SMOKE_DIMS[axis]) {
            uint slot = grid.smoke_high_slot(p,axis);
            int3 upper = p;
            upper[axis] += 1;
            high2_store(slot, grid.smoke_wall(upper,axis) ? 0. : accelerated_face(grid,upper,axis,high_load(slot),.5*qHere,tick,inputs,3u * uint(grid.SMOKE_DIMS.x) * uint(grid.SMOKE_DIMS.y) * uint(grid.SMOKE_DIMS.z) + slot));
        }
#endif
    }
    v2_store(id, next);
}
