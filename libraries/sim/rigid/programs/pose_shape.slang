// Track pose stability for witness caching and refresh world-space inverse inertia.
// Collision vertices and normals stay in shared local-space shape tables.
struct Inputs { uint fixed_start = 0; };

float3 rotateVector(float4 q, float3 v) {
    float3 t = 2 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float3 inverseColumn(uint body, float4 q, float3 worldAxis) {
    float3 local = rotateVector(float4(-q.xyz, q.w), worldAxis);
    return rotateVector(q, local_inverse_x_load(body) * local.x
                         + local_inverse_y_load(body) * local.y
                         + local_inverse_z_load(body) * local.z);
}

void compute(ComputeContext ctx, Inputs inputs) {
    bool fixed = inputs.fixed_start != 0;
    if (!fixed && remaining_load(0) <= 0.) return;
    uint body = inputs.fixed_start + ctx.id.x;
    float4 q = rotation_load(body);
    float3 centre = position_load(body);
    bool unchanged = all(q == posed_rotation_load(body)) && all(centre == posed_position_load(body));
    // Fixed rows are posed during initialization, before the first pair cache exists.
    pose_unchanged_store(body, fixed || unchanged ? 1 : 0);
    if (unchanged) return;
    posed_position_store(body, centre);
    posed_rotation_store(body, q);
    inverse_inertia_x_store(body, inverseColumn(body, q, float3(1,0,0)));
    inverse_inertia_y_store(body, inverseColumn(body, q, float3(0,1,0)));
    inverse_inertia_z_store(body, inverseColumn(body, q, float3(0,0,1)));
}
