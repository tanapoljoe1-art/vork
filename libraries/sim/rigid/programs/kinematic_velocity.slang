// Both poses are world-space centres of mass and unit xyzw rotations,
// sampled at the endpoints of one positive fixed interval.
struct Inputs { uint body; float wake_distance; };

void compute(ComputeContext ctx, Inputs inputs) {
    if (ccd_status_load(RIGID_FAIL_TICK) != 0xffffffff) return;
    uint body = inputs.body + ctx.id.x;
    position_store(body, start_position_load(body));
    rotation_store(body, start_rotation_load(body));
    float3 finish = end_position_load(body);
    float4 end = end_rotation_load(body);
    float4 reference = support_rotation_load(body);
    float chord = min(length(end - reference), length(end + reference));
    float radius = max(bound_radius_load(body), sphere_radius_load(body));
    // Equal track keys can differ by a few ulps after interpolation. Compare
    // with the last wake pose so genuine slow motion accumulates across ticks.
    bool moved = length(finish - support_position_load(body)) + 2 * radius * chord > inputs.wake_distance;
    if (ctx.dt>0. && body<motion_range_count) {
        uint2 span=motion_range_load(body);
        for (uint i=span.x;!moved && i<span.x+span.y;++i) {
            float3 p=motion_keys_load(4*i).xyz;
            float4 r=motion_keys_load(4*i+2);
            moved=length(p-support_position_load(body))+2.*radius*min(length(r-reference),length(r+reference))>inputs.wake_distance;
        }
    }
    changed_store(body, ctx.dt > 0. && moved ? 1 : 0);
    if (ctx.dt == 0. || moved) {
        support_position_store(body, finish);
        support_rotation_store(body, end);
    }
    if (ctx.dt == 0.) {
        angular_velocity_store(body, float3(0));
        velocity_store(body, float3(0));
        return;
    }
    float4 start = start_rotation_load(body);
    // end * conjugate(start) gives the rotation about a world-space axis.
    float3 axis = start.w * end.xyz - end.w * start.xyz + cross(start.xyz, end.xyz);
    float cosine = dot(start, end);
    // Choose the shorter rotation. At exactly pi choose a canonical axis
    // so flipping either input quaternion leaves the result unchanged.
    float first = axis.x != 0 ? axis.x : (axis.y != 0 ? axis.y : axis.z);
    if (cosine < 0 || (cosine == 0 && first < 0)) axis = -axis;
    float sine = length(axis);
    float scale = sine > 1e-6 ? 2 * atan2(sine, abs(cosine)) / sine : 2;
    angular_velocity_store(body, axis * (scale / ctx.dt));
    velocity_store(body, (end_position_load(body) - start_position_load(body)) / ctx.dt);
}
