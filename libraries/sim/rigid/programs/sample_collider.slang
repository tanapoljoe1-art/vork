// Sample one rigid transform on the scene clock. Store the previous endpoint
// before replacing it. At initialization both endpoints are the initial pose.
struct Inputs { uint body; };

float4 orientation(float3 x, float3 y, float3 z) {
    // Select the largest quaternion component to avoid division by a small
    // number at half turns. Columns are the images of the local basis.
    float4 diagonal = float4(1 + x.x - y.y - z.z, 1 - x.x + y.y - z.z,
                             1 - x.x - y.y + z.z, 1 + x.x + y.y + z.z);
    float biggest = max(max(diagonal.x, diagonal.y), max(diagonal.z, diagonal.w));
    if (biggest == diagonal.w)
        return normalize(float4(y.z-z.y, z.x-x.z, x.y-y.x, biggest));
    if (biggest == diagonal.x)
        return normalize(float4(biggest, x.y+y.x, x.z+z.x, y.z-z.y));
    if (biggest == diagonal.y)
        return normalize(float4(x.y+y.x, biggest, y.z+z.y, z.x-x.z));
    return normalize(float4(x.z+z.x, y.z+z.y, biggest, x.y-y.x));
}

bool finite_vector(float3 value) {
    return !any((asuint(value) & 0x7f800000u) == 0x7f800000u);
}

float3 unit_axis(float3 axis) {
    if (!finite_vector(axis)) return float3(0.);
    float3 magnitude = abs(axis);
    float scale = max(max(magnitude.x, magnitude.y), magnitude.z);
    return scale > 0. ? normalize(axis / scale) : float3(0.);
}

// CCD receipt fields and numeric failure codes, shared with compute_sim_status.rs.
static const uint degenerate_collider = 2;
static const uint nonfinite_collider_centre = 3;

uint samplePose(Geometry collider, uint body, out float3 centre, out float4 q) {
    float3 x = unit_axis(geometry_direction_to_world(collider, float3(1, 0, 0)));
    float3 y = unit_axis(geometry_direction_to_world(collider, float3(0, 1, 0)));
    float3 cross_xy = cross(x, y);
    float3 third = unit_axis(geometry_direction_to_world(collider, float3(0, 0, 1)));
    centre = geometry_to_world(collider, local_centre_load(body));
    // Match the CPU triangle baker. Bound roundoff by the sum of the six
    // determinant term magnitudes, so a small volume without cancellation
    // remains valid. Zero or nonfinite columns give a zero determinant.
    float3 ax = abs(x), ay = abs(y), az = abs(third);
    float3 cofactor_bound = ax.yzx * ay.zxy + ax.zxy * ay.yzx;
    bool degenerate = abs(dot(cross_xy, third))
                   <= (8. * 1.1920928955078125e-7) * dot(cofactor_bound, az);
    if (degenerate || !finite_vector(centre)) {
        q = float4(0);
        return degenerate ? degenerate_collider : nonfinite_collider_centre;
    }
    float3 z = unit_axis(cross_xy);
    q = orientation(x, cross(z, x), z);
    return 0;
}

void compute(ComputeContext tick, Inputs inputs) {
    if (ccd_status_load(RIGID_FAIL_TICK) != 0xffffffff) return;
    uint lane = tick.id.x, body = inputs.body + lane;
    float3 centre;
    float4 q;
    uint failure = samplePose(colliders_at(lane), body, centre, q);
    if (failure != 0) {
        // Write the earliest failing collider just as in the ordered sampler.
        // Only the error path revisits earlier poses. Fixed triangles share a pose.
        if (lane != 0 && colliders_count() <= 1u) return;
        for (uint i = 0; i < lane; ++i) {
            float3 unusedCentre;
            float4 unusedRotation;
            if (samplePose(colliders_at(i), inputs.body+i, unusedCentre, unusedRotation) != 0) return;
        }
        ccd_status_store(RIGID_FAIL_BODY, body);
        ccd_status_store(RIGID_FAIL_CODE, failure);
        ccd_status_store(RIGID_FAIL_REQUIRED, 0);
        ccd_status_atomic_exchange(RIGID_FAIL_TICK, tick.frame);
        return;
    }
    start_rotation_store(body, tick.dt > 0 ? end_rotation_load(body) : q);
    start_position_store(body, tick.dt > 0 ? end_position_load(body) : centre);
    end_rotation_store(body, q);
    end_position_store(body, centre);
}
