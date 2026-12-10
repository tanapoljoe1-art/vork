// Shape bounds are relative to the centre of mass. Rotation is a unit xyzw
// quaternion. Supply velocities after external acceleration for this interval.
struct Inputs { float interval; float contact_distance; uint track_growth = 0; };

float3 rotateVector(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    uint body = ctx.id.x;
    float3 localMin = local_min_load(body);
    float3 localMax = local_max_load(body);
    uint2 span=motion_range_load(body);
    if (span.y!=0) {
        // Rotation stays inside the body's circumsphere. Each continuous
        // segment bounds the centre by its own endpoints, including both
        // occupied poses at a jump.
        float radius=length(max(abs(localMin),abs(localMax)))+inputs.contact_distance;
        float3 lo=float3(3.4028234e38),hi=-lo;
        for (uint i=span.x;i<span.x+span.y;++i) {
            float3 a=motion_keys_load(4*i).xyz,b=motion_keys_load(4*i+1).xyz;
            lo=min(lo,min(a,b)); hi=max(hi,max(a,b));
        }
        float3 pad=radius+16.*1.1920929e-7*(max(abs(lo),abs(hi))+radius);
        float3 newMin = lo - pad, newMax = hi + pad;
        if (inputs.track_growth != 0) {
            float3 oldMin = swept_min_load(body), oldMax = swept_max_load(body);
            if (any(newMin < oldMin) || any(newMax > oldMax)) bounds_grew_atomic_max(0, 1u);
        }
        tube_lower_store(body,newMin); tube_upper_store(body,newMax);
        swept_min_store(body,newMin); swept_max_store(body,newMax);
        return;
    }
    float3 halfSize = 0.5 * (localMax - localMin);
    float4 q = rotation_load(body);
    float3 centre = position_load(body) + rotateVector(q, 0.5 * (localMin + localMax));
    float3 extent = abs(rotateVector(q, float3(halfSize.x, 0, 0)))
                  + abs(rotateVector(q, float3(0, halfSize.y, 0)))
                  + abs(rotateVector(q, float3(0, 0, halfSize.z)));
    extent += inputs.contact_distance;
    // The chord travelled by any point is bounded by both r*angle and 2*r.
    float radius = length(max(abs(localMin), abs(localMax)));
    // Bound the entire piecewise path against one reference translation.
    // Its offset extrema enclose both endpoints of every proposed segment;
    // the angular pad covers points between them. Retaining the union lets
    // a later impulse find a component that has already finished this tick.
    float interval = local_left_load(body);
    if (inverse_mass_load(body) == 0.) interval = remaining_load(0);
    extent += radius * min(2.0, length(angular_velocity_load(body)) * interval);
    float3 reference = tick_velocity_load(body);
    float3 offset = centre - reference * (inputs.interval - interval);
    float3 travel = (velocity_load(body) - reference) * interval;
    float3 roundoff = 16. * 1.1920929e-7 * (abs(centre) + abs(reference) * inputs.interval + abs(travel) + extent);
    extent += roundoff;
    float3 lo = min(tube_lower_load(body), offset + min(travel, 0.) - extent);
    float3 hi = max(tube_upper_load(body), offset + max(travel, 0.) + extent);
    float3 newMin = lo + min(reference * inputs.interval, 0.);
    float3 newMax = hi + max(reference * inputs.interval, 0.);
    if (inputs.track_growth != 0) {
        float3 oldMin = swept_min_load(body), oldMax = swept_max_load(body);
        if (any(newMin < oldMin) || any(newMax > oldMax)) bounds_grew_atomic_max(0, 1u);
    }
    tube_lower_store(body, lo);
    tube_upper_store(body, hi);
    swept_min_store(body, newMin);
    swept_max_store(body, newMax);
}
