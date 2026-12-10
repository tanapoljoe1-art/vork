import vork;
struct Inputs {
#ifdef PARTICLE_COLLIDER
    float restitution;
#endif
#ifdef PARTICLE_MESH
    Geometry mesh;
#endif
    uint capacity;
    float3 initial_velocity;
    float initial_size;
    float lifetime;
    float3 gravity;
    float drag;
};
uint scramble(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
bool spawn_position(Inputs inputs, uint seed, out float3 position) {
    float3 u = float3(scramble(seed),scramble(seed + 1u),scramble(seed + 2u)) / 4294967296.;
#ifdef PARTICLE_MESH
#ifdef PARTICLE_SURFACE
    float3 face_u = float3(
        scramble(seed) >> 8u,
        scramble(seed + 3u) >> 8u,
        scramble(seed + 4u) >> 8u
    ) / 16777216.;
    uint face;
    if (!_vork_geometry_sample_area_face(inputs.mesh, face_u, face)) { position = 0.; return false; }
    uint3 tri = geometry_triangle_load(inputs.mesh, face);
    float t = sqrt(u.y);
    float3 local = (1.-t)*geometry_POSITION_load(inputs.mesh,tri.x)
        + t*(1.-u.z)*geometry_POSITION_load(inputs.mesh,tri.y)
        + t*u.z*geometry_POSITION_load(inputs.mesh,tri.z);
#else
    float3 local = geometry_POSITION_load(inputs.mesh,scramble(seed)%max(1u,geometry_vertex_count(inputs.mesh)));
#endif
    position = geometry_to_world(inputs.mesh,local);
#else
    position = 0.;
#endif
    return true;
}
void compute(ComputeContext tick, Inputs inputs) {
    uint slot = tick.id.x;
    uint offset = (slot + inputs.capacity - emitter_load(3)) % inputs.capacity;
    bool born = offset < emitter_load(5);
    if (!born && alive_load(slot) == 0) return;
    float elapsed = born ? 0.0 : float(tick.frame - birth_tick_load(slot)) * tick.dt;
    age_store(slot, elapsed);
    if (elapsed >= inputs.lifetime) {
        alive_store(slot, 0);
        size_store(slot, 0.);
        return;
    }
    if (born) {
        birth_tick_store(slot, tick.frame);
        id_store(slot, emitter_load(4) + offset);
        alive_store(slot, 1);
#ifdef PARTICLE_COLLIDER
        stuck_store(slot, 0u);
#endif
        float3 position;
        if (!spawn_position(inputs, scramble((emitter_load(4) + offset) ^ tick.seed), position)) {
            alive_store(slot, 0u);
            size_store(slot, 0.);
            return;
        }
        position_store(slot, position);
        velocity_store(slot, inputs.initial_velocity);
        size_store(slot, inputs.initial_size);
        color_store(slot, float3(1.));
        temperature_store(slot, 0.);
        emission_store(slot, 0.);
    } else {
        float3 acceleration = inputs.gravity;
#ifdef PARTICLE_FORCE
        acceleration += acceleration_load(slot);
#endif
        float3 v = (velocity_load(slot) + tick.dt * acceleration) / (1. + tick.dt * inputs.drag);
        float3 p = position_load(slot);
        float remaining = tick.dt;
#ifdef PARTICLE_COLLIDER
        if (stuck_load(slot) != 0u) return;
        for (uint contact = 0; contact < 4; ++contact) {
            float speed = length(v);
            if (speed == 0. || remaining <= 0.) break;
            TraceHit hit = _vork_trace_collider(p, v / speed, 0., remaining * speed, PARTICLE_COLLIDER);
            if (!hit.hit) { p += v * remaining; break; }
            float3 n = dot(v, hit.geometric_normal) < 0. ? hit.geometric_normal : -hit.geometric_normal;
            p = hit.position + n * max(1e-6, size_load(slot) * .001);
#if PARTICLE_RESPONSE == 2
            alive_store(slot, 0u);
            size_store(slot, 0.);
            break;
#elif PARTICLE_RESPONSE == 1
            stuck_store(slot, 1u);
            v = 0.;
            break;
#else
            remaining -= hit.distance / speed;
            v -= (1. + inputs.restitution) * dot(v,n) * n;
#endif
        }
#else
        p += remaining * v;
#endif
        velocity_store(slot, v);
        position_store(slot, p);
    }
}
