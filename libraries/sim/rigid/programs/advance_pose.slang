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
        has_push_store(body, 0u);
        return;
    }
    bool prescribed = inverse_mass_load(body)==0.;
    float dt = prescribed ? ctx.dt-remaining_load(0) : local_step_load(body);
    if (!prescribed && (dt <= 0. || asleep_load(body) != 0)) {
        if (has_push_load(body) != 0u) {
            if (asleep_load(body) == 0) {
                velocity_store(body, physical_velocity_load(body));
                angular_velocity_store(body, physical_spin_load(body));
            }
            has_push_store(body, 0u);
        }
        return;
    }
    float4 q = prescribed ? start_rotation_load(body) : rotation_load(body);
    float3 w = angular_velocity_load(body);
    float3 local = rotate(float4(-q.xyz, q.w), w);
    float3 momentum = rotate(q, inertia_x_load(body) * local.x
                              + inertia_y_load(body) * local.y + inertia_z_load(body) * local.z);
    float speed = length(w);
    bool finiteSpin = (asuint(speed) & 0x7f800000u) != 0x7f800000u;
    float halfAngle = finiteSpin ? 0.5 * dt * speed : 0.;
    float3 axis = finiteSpin ? w * (halfAngle > 1e-5 ? sin(halfAngle) / speed : 0.5 * dt) : float3(0.);
    float cosine = cos(halfAngle);
    float4 rawNext = float4(cosine * q.xyz + q.w * axis + cross(axis, q.xyz),
                            cosine * q.w - dot(axis, q.xyz));
    float nextLen = length(rawNext);
    float4 next = (nextLen > 0. && (asuint(nextLen) & 0x7f800000u) != 0x7f800000u) ? rawNext / nextLen : q;
    float3 prevTurn = turn_load(body);
    float3 accumTurn = prescribed ? w * dt : prevTurn + w * dt;
    float3 finalTurn = accumTurn;
    if (!prescribed && any(prevTurn != 0.) && !any((asuint(accumTurn) & 0x7f800000u) == 0x7f800000u)) {
        // Multi-sweep ticks may change spin axis at mid-tick impacts or precess.
        // Resolve the accumulated turn onto the exact SO(3) preimage of
        // next * conj(q0) so sub-tick shutter interpolation preserves winding
        // for fixed-axis spins while always landing on the committed pose.
        float4 q0 = previous_rotation_load(body);
        float4 dq = float4(
            next.w * (-q0.xyz) + q0.w * next.xyz + cross(next.xyz, -q0.xyz),
            next.w * q0.w - dot(next.xyz, -q0.xyz)
        );
        if (dq.w < 0.) dq = -dq;
        float sinHalf = length(dq.xyz);
        float3 resolved;
        if (sinHalf > 1e-4) {
            float3 axisDir = dq.xyz / sinHalf;
            float theta = 2. * atan2(sinHalf, dq.w);
            float angle = theta + 6.28318530718 * round((dot(accumTurn, axisDir) - theta) / 6.28318530718);
            resolved = axisDir * angle;
        } else {
            float accumLen = length(accumTurn);
            float turns = round(accumLen / 6.28318530718);
            resolved = (turns > 0. && accumLen > 0.) ? accumTurn * (turns * 6.28318530718 / accumLen) : 2. * dq.xyz;
        }
        if (!any((asuint(resolved) & 0x7f800000u) == 0x7f800000u)) finalTurn = resolved;
    }
    turn_store(body, finalTurn);
    float3 start = prescribed ? start_position_load(body) : position_load(body);
    position_store(body, start + velocity_load(body) * dt);
    rotation_store(body, next);
    if (!prescribed && has_push_load(body) != 0u) {
        // Discard velocity-free penetration recovery push after integrating pose;
        // retain true physical velocity and conserve angular momentum on next.
        float3 pv = physical_velocity_load(body);
        float3 pw = physical_spin_load(body);
        float3 pLocal = rotate(float4(-q.xyz, q.w), pw);
        float3 pMomentum = rotate(q, inertia_x_load(body) * pLocal.x
                                  + inertia_y_load(body) * pLocal.y
                                  + inertia_z_load(body) * pLocal.z);
        pLocal = rotate(float4(-next.xyz, next.w), pMomentum);
        velocity_store(body, pv);
        angular_velocity_store(body, rotate(next, local_inverse_x_load(body) * pLocal.x
                                          + local_inverse_y_load(body) * pLocal.y
                                          + local_inverse_z_load(body) * pLocal.z));
        has_push_store(body, 0u);
    } else if (inverse_mass_load(body) > 0) {
        local = rotate(float4(-next.xyz, next.w), momentum);
        angular_velocity_store(body, rotate(next, local_inverse_x_load(body) * local.x
                                          + local_inverse_y_load(body) * local.y
                                          + local_inverse_z_load(body) * local.z));
    }
}
