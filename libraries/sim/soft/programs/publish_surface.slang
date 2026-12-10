struct Inputs {
    float4 row0;
    float4 row1;
    float4 row2;
    uint hasUv;
};
#include "sim/soft/closest.slang"
float3 soft_to_mesh_point(float3 p, Inputs inputs) {
    float4 q = float4(p, 1.0);
    return float3(dot(inputs.row0, q), dot(inputs.row1, q), dot(inputs.row2, q));
}
void compute(ComputeContext ctx, Inputs inputs) {
    uint i = ctx.id.x;
    float3 pi = soft_to_mesh_point(p_load(i), inputs);
    float3 n = float3(0), t = float3(0), b = float3(0);
    for (uint j = incident_offsets_load(i); j < incident_offsets_load(i + 1u); j++) {
        uint f = incidents_load(j);
        uint3 ids = uint3(triangles_load(3u * f), triangles_load(3u * f + 1u), triangles_load(3u * f + 2u));
        float3 a = soft_to_mesh_point(p_load(ids.x), inputs);
        float3 e1 = soft_to_mesh_point(p_load(ids.y), inputs) - a;
        float3 e2 = soft_to_mesh_point(p_load(ids.z), inputs) - a;
        n += cross(e1, e2);
        if (inputs.hasUv != 0u) {
            float2 u0 = uv_load(ids.x);
            float2 u = uv_load(ids.y) - u0;
            float2 v = uv_load(ids.z) - u0;
            float det = u.x * v.y - u.y * v.x;
            if (abs(det) > 1e-12) {
                t += (v.y * e1 - u.y * e2) / det;
                b += (-v.x * e1 + u.x * e2) / det;
            } else {
                t += e1;
            }
        } else {
            t += e1;
        }
    }
    n = cloth_unit(n);
    t = cloth_surface_tangent(n, t);
    visual_position_store(i, pi);
    visual_normal_store(i, n);
    visual_tangent_store(i, float4(cloth_unit(t), dot(cross(n, t), b) < 0. ? -1. : 1.));
}
