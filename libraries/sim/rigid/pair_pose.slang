// Dynamic members already store their component-local pose. Override only
// the prescribed member when its shared world pose is at another time.
struct PairPose {
    uint collider;
    float3 centre;
    float4 rotation;
    float3 v; float3 w; float horizon;
};

PairPose samplePairPose(uint a, uint b, float tickDuration) {
    // Only a sampled trajectory segment shortens the component clock. An
    // initialization dispatch has dt=0 and may inspect a staged interval.
    PairPose pose=(PairPose)0; pose.collider=0xffffffff; pose.horizon=3.4028234e38;
#ifndef RIGID_WORLD_FEATURES_ONLY
    if (inverse_mass_load(b) != 0.) return pose;
    uint2 span=b<motion_range_count ? motion_range_load(b) : uint2(0);
    if (span.y!=0) {
        MotionSample sample=motionAt(span,tickDuration,local_left_load(a));
        pose.collider=b; pose.centre=sample.centre; pose.rotation=sample.rotation;
        pose.v=sample.velocity; pose.w=sample.spin; pose.horizon=sample.left;
        return pose;
    }
    if (local_left_load(a) == remaining_load(0)) return pose;
    float3 v = velocity_load(b), w = angular_velocity_load(b);
    if (!any(v != 0.) && !any(w != 0.)) return pose;
    pose.collider = b; pose.v=v; pose.w=w;
    float elapsed = tickDuration - local_left_load(a);
    pose.centre = start_position_load(b) + elapsed * v;
    float4 q = start_rotation_load(b);
    float speed = length(w), halfAngle = 0.5 * elapsed * speed;
    float3 axis = w * (halfAngle > 1e-5 ? sin(halfAngle) / speed : 0.5 * elapsed);
    float c = cos(halfAngle);
    pose.rotation = normalize(float4(c*q.xyz + q.w*axis + cross(axis,q.xyz),
                                     c*q.w - dot(axis,q.xyz)));
#endif
    return pose;
}

float3 pairCentre(PairPose pose, uint body) {
    return body == pose.collider ? pose.centre : position_load(body);
}
float4 pairRotation(PairPose pose, uint body) {
    return body == pose.collider ? pose.rotation : rotation_load(body);
}

float pairRemainingHorizon(PairPose pose, uint a, uint b, float dt) {
    float h = dt;
    bool da = inverse_mass_load(a) > 0., db = inverse_mass_load(b) > 0.;
    float rem = da ? (db ? max(local_left_load(a), local_left_load(b)) : local_left_load(a)) : local_left_load(b);
    if (rem > 0.) h = min(h, rem);
    return min(h, pose.horizon);
}

#define pairVelocity(pose,body) ((body)==(pose).collider ? (pose).v : velocity_load(body))
#define pairSpin(pose,body) ((body)==(pose).collider ? (pose).w : angular_velocity_load(body))

#ifdef RIGID_COMPOUND
#define pairShapeA(pair) shape_a_load(pair)
#define pairShapeB(pair) shape_b_load(pair)
#else
#define pairShapeA(pair) pair_a_load(pair)
#define pairShapeB(pair) pair_b_load(pair)
#endif
