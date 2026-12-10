// A crossed-edge SAT witness owns one contact. Closest points on the finite
// segments are the two surface anchors, including endpoint contacts.
struct Inputs { uint pair_capacity; uint pair_lanes; };

void closestEdges(float3 a, float3 u, float3 b, float3 v, out float3 pa, out float3 pb) {
    float3 r = a - b;
    float uu = dot(u, u);
    float vv = dot(v, v);
    float uv = dot(u, v);
    float ur = dot(u, r);
    float vr = dot(v, r);
    float3 perpendicular = cross(u, v);
    float denominator = dot(perpendicular, perpendicular);
    // Cross products retain the small angle between almost parallel edges.
    float s = denominator > 0 ? saturate(dot(cross(v, r), perpendicular) / denominator) : 0;
    float t = (uv * s + vr) / vv;
    if (t < 0) {
        t = 0;
        s = saturate(-ur / uu);
    } else if (t > 1) {
        t = 1;
        s = saturate((uv - ur) / uu);
    }
    pa = a + s * u;
    pb = b + t * v;
}

void processPair(float tickDuration, uint pair, Inputs inputs) {
    uint bodyA = pair_a_load(pair), bodyB = pair_b_load(pair);
    uint shapeA = pairShapeA(pair), shapeB = pairShapeB(pair);
    PairPose pose = samplePairPose(bodyA, bodyB, tickDuration);
    if (witness_kind_load(pair) != 2) return;
    uint ea = edge_start_load(shapeA) + feature_a_load(pair);
    uint eb = edge_start_load(shapeB) + feature_b_load(pair);
    float3 a = shapeVertex(pose, bodyA, shapeA, edge_begin_load(ea));
    float3 b = shapeVertex(pose, bodyB, shapeB, edge_begin_load(eb));
    float3 pa, pb;
    closestEdges(a, shapeVertex(pose, bodyA, shapeA, edge_end_load(ea)) - a,
                 b, shapeVertex(pose, bodyB, shapeB, edge_end_load(eb)) - b, pa, pb);
    // Four reserved manifold slots per canonical pair. Edge anchors use slot zero.
    anchor_a_store(4 * pair, pa);
    anchor_b_store(4 * pair, pb);
    feature_in_store(4 * pair, ea);
    feature_out_store(4 * pair, eb);
    contact_count_store(pair, 1);
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    for (uint pair = ctx.id.x; pair < count; pair += inputs.pair_lanes)
        processPair(ctx.dt, pair, inputs);
}
