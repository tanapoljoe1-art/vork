struct Inputs { Geometry collider; float3 origin; float3 originResidual; };
void compute(ComputeContext ctx, Inputs inputs) {
    uint lane = ctx.id.x;
    bool initial = ctx.dt == 0.;
    uint vertices = collider_current_count;
    float3 translation = geometry_relative_translation(inputs.collider, inputs.origin, inputs.originResidual);
    for (uint v = lane; v < vertices; v += 64u) {
        float3 local = geometry_POSITION_load(inputs.collider, v);
        float3 p = translation + geometry_direction_to_world(inputs.collider, local);
        collider_previous_store(v, initial ? p : collider_current_load(v));
        collider_current_store(v, p);
    }
    DeviceMemoryBarrierWithGroupSync();
    float3 x = geometry_direction_to_world(inputs.collider, float3(1, 0, 0));
    float3 y = geometry_direction_to_world(inputs.collider, float3(0, 1, 0));
    float3 z = geometry_direction_to_world(inputs.collider, float3(0, 0, 1));
    bool reflected = dot(x, cross(y, z)) < 0.;
    uint triangles = collider_triangles_count;
    uint leaves = body_a_count;
    for (uint f = lane; f < leaves; f += 64u) {
        float3 a = float3(1e30), b = a, c = a, oa = a, ob = a, oc = a;
        if (f < triangles) {
            uint4 tri = collider_triangles_load(f);
            uint3 ids = tri.xyz;
            if (reflected && tri.w != 0u) ids = ids.xzy;
            a = collider_current_load(ids.x);
            b = collider_current_load(ids.y);
            c = collider_current_load(ids.z);
            oa = collider_previous_load(ids.x);
            ob = collider_previous_load(ids.y);
            oc = collider_previous_load(ids.z);
        }
        body_a_store(f, a); body_b_store(f, b); body_c_store(f, c);
        body_old_a_store(f, oa); body_old_b_store(f, ob); body_old_c_store(f, oc);
        body_lo_store(leaves + f, f < triangles ? min(min(a, min(b, c)), min(oa, min(ob, oc))) : float3(1e30));
        body_hi_store(leaves + f, f < triangles ? max(max(a, max(b, c)), max(oa, max(ob, oc))) : float3(-1e30));
    }
    DeviceMemoryBarrierWithGroupSync();
    for (uint first = leaves / 2u; first > 0u; first /= 2u) {
        for (uint node = first + lane; node < 2u * first; node += 64u) {
            body_lo_store(node, min(body_lo_load(2u * node), body_lo_load(2u * node + 1u)));
            body_hi_store(node, max(body_hi_load(2u * node), body_hi_load(2u * node + 1u)));
        }
        DeviceMemoryBarrierWithGroupSync();
    }
}
