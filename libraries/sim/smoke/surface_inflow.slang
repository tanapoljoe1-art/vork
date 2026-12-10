// Reconstruct the incoming MAC velocity at the component's sample site from
// the immutable advection result so directional surface jets preserve transverse flow.
float3 inlet_advected(int3 p) {
    if (any(p < 0) || any(p >= SMOKE_DIMS)) return float3(0.);
    uint index = smoke_index(p);
    return index == 0xffffffffu ? float3(0.) : v1_load(index);
}
float3 inlet_face_velocity(float component, int axis, int3 p) {
    int3 along = int3(0); along[axis] = 1;
    float3 u = inlet_advected(p), back = inlet_advected(p - along);
    for (int b = 0; b < 3; ++b) {
        if (b == axis) continue;
        int3 step = int3(0); step[b] = 1;
        u[b] = .25 * (u[b] + back[b] + inlet_advected(p + step)[b] + inlet_advected(p - along + step)[b]);
    }
    u[axis] = component;
    return u;
}
float smoke_inlet_velocity(float component, int axis, int3 face_cell, float3 face, float dt, Inputs inputs) {
    float3 u = 0.;
    bool sampled = false;
    float pitch = inputs.cell.x;
    for (uint i = 0u; i < inputs.sphere_count; ++i) {
        uint row = 4u * i;
        float3 spec = spheres_load(row + 1u);
        if (uint(spec.y) != 2u) continue;
        float3 extra = spheres_load(row + 3u);
        bool surface = extra.y != 0.;
        float3 delta = face - spheres_load(row);
        float w;
        if (surface) {
            float distance = abs(length(delta) - spec.x);
            if (distance >= pitch) continue;
            w = saturate(1. - distance / pitch);
        } else {
            float r = length(delta / spec.x);
            if (r >= 1.) continue;
            w = 1. - smoothstep(0., 1., r);
        }
        if (!sampled) { u = inlet_face_velocity(component, axis, face_cell); sampled = true; }
        float3 target = spheres_load(row + 2u);
        if (spec.z == 0.) {
            u += dt * w * target;
        } else if (spec.z == 1.) {
            if (surface) {
                float scale = max(abs(target.x), max(abs(target.y), abs(target.z)));
                if (scale == 0.) continue;
                float3 scaled = target / scale;
                float norm = length(scaled);
                float speed = scale * norm;
                float3 direction = scaled / norm;
                // Weight by min(1, dt*|U|/(2h)) so injected momentum per second
                // does not depend on substeps or resolution, and supply only
                // missing speed along the jet so transverse eddies stay intact.
                float weight = w * min(1., dt * speed / (2. * pitch));
                u += weight * direction * max(0., speed - dot(u, direction));
            } else {
                u = max(u, w * target);
            }
        } else {
            u = lerp(u, target, 1. - exp(-extra.x * w * dt));
        }
    }
    return sampled ? u[axis] : component;
}
