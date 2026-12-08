// Advance only through the currently certified interval. Momentum stays
// fixed during free flight; the next interval uses the new world inertia.
struct Inputs {};

float3 rotate(float4 q, float3 v) {
    float3 t = 2 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

void compute(ComputeContext ctx, Inputs inputs) {
    uint body = ctx.id.x;
    // Report the remaining interval after the clock chose this sweep's advance.
    // Even a completed sweep still integrates its final positive advance.
    if (body == 0) publish_stop(asuint(remaining_load(0)));
    if (advance_load(0) <= 0.) return;
    if (local_reset_load(body) != 0) {
        posed_rotation_store(body,float4(0));
        // Endpoint callbacks and external acceleration have already run
        // once for this tick. Restore geometry and sleep from its admitted
        // generation, and velocity from just after that force evaluation.
        turn_store(body, float3(0));
        position_store(body, previous_position_load(body));
        rotation_store(body, previous_rotation_load(body));
        velocity_store(body, tick_velocity_load(body));
        angular_velocity_store(body, previous_angular_velocity_load(body));
        rest_store(body, previous_rest_load(body));
        asleep_store(body, previous_asleep_load(body));
        changed_store(body, tick_changed_load(body));
        return;
    }
    bool prescribed = inverse_mass_load(body)==0.;
    float dt = prescribed ? ctx.dt-remaining_load(0) : local_step_load(body);
    if (!prescribed && (dt <= 0. || asleep_load(body) != 0)) return;
    float4 q = prescribed ? start_rotation_load(body) : rotation_load(body);
    float3 w = angular_velocity_load(body);
    float3 local = rotate(float4(-q.xyz, q.w), w);
    float3 momentum = rotate(q, inertia_x_load(body) * local.x
                              + inertia_y_load(body) * local.y + inertia_z_load(body) * local.z);
    float speed = length(w);
    float halfAngle = 0.5 * dt * speed;
    float3 axis = w * (halfAngle > 1e-5 ? sin(halfAngle) / speed : 0.5 * dt);
    float cosine = cos(halfAngle);
    turn_store(body, prescribed ? w * dt : turn_load(body) + w * dt);
    float4 next = normalize(float4(cosine * q.xyz + q.w * axis + cross(axis, q.xyz),
                                   cosine * q.w - dot(axis, q.xyz)));
    local = rotate(float4(-next.xyz, next.w), momentum);
    if (inverse_mass_load(body) > 0) angular_velocity_store(body, rotate(next, local_inverse_x_load(body) * local.x
                                            + local_inverse_y_load(body) * local.y
                                            + local_inverse_z_load(body) * local.z));
    float3 start = prescribed ? start_position_load(body) : position_load(body);
    position_store(body, start + velocity_load(body) * dt);
    rotation_store(body, next);
}
