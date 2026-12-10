struct Body {
    float3 centre;
    float3 v;
    float3 w;
    float inverseMass;
    float3 inertiaX;
    float3 inertiaY;
    float3 inertiaZ;
};

Body readBody(PairPose pose, uint id) {
    Body body;
    body.centre = pairCentre(pose, id);
    body.v = pairVelocity(pose,id);
    body.w = pairSpin(pose,id);
    body.inverseMass = inverse_mass_load(id);
    body.inertiaX = inverse_inertia_x_load(id);
    body.inertiaY = inverse_inertia_y_load(id);
    body.inertiaZ = inverse_inertia_z_load(id);
    return body;
}

float3 inverseInertia(Body body, float3 torque) {
    return body.inertiaX * torque.x + body.inertiaY * torque.y + body.inertiaZ * torque.z;
}

float3 response(Body body, float3 arm, float3 impulse) {
    return impulse * body.inverseMass + cross(inverseInertia(body, cross(arm, impulse)), arm);
}

void applyImpulse(inout Body body, float3 arm, float3 impulse) {
    body.v += impulse * body.inverseMass;
    body.w += inverseInertia(body, cross(arm, impulse));
}

void writeBody(uint id, Body body) {
    if (body.inverseMass > 0) {
        velocity_store(id, body.v);
        angular_velocity_store(id, body.w);
    }
}

// Integer exponent checks remain valid under Metal fast-math compilation,
// where isinf()/isnan() and negated comparisons may be optimized away.
bool finiteScalar(float x) {
    return (asuint(x) & 0x7f800000u) != 0x7f800000u;
}

bool finiteVec3(float3 v) {
    return !any((asuint(v) & 0x7f800000u) == 0x7f800000u);
}

float3 safeScaleToLimit(float3 v, float limit) {
    if (!finiteVec3(v) || !(limit > 0.) || !finiteScalar(limit)) return float3(0.);
    float peak = max(abs(v.x), max(abs(v.y), abs(v.z)));
    if (!(peak > 0.)) return float3(0.);
    float3 scaled = v / peak;
    float len = length(scaled);
    if (!(len > 0.) || !finiteScalar(len)) return float3(0.);
    return scaled * (limit / len);
}

// Coulomb friction at one point with maximal dissipation. Over the disc
// |l| <= limit, minimise the relative kinetic energy of the tangential
// slip: the impulse is l = (K + g I)^-1 K u for the unconstrained impulse
// u and the multiplier g >= 0 that puts it on the disc. The resulting slip
// velocity is then -g l: friction opposes the slip it leaves. A radial clamp
// of u instead turns the impulse away from the slip wherever K couples the
// two tangent directions (a box corner), weakening sliding friction.
float3 coneProject(float3 t, float3 s, float tt, float ts, float ss, float3 unconstrained, float limit) {
    float u1 = dot(t, unconstrained), u2 = dot(s, unconstrained);
    float2 b = float2(tt * u1 + ts * u2, ts * u1 + ss * u2);
    float reach = length(b);
    if (!(reach > 0.) || !finiteScalar(reach)) return safeScaleToLimit(unconstrained, limit);
    // |l(g)| <= |b| / g, so the multiplier lies in [0, |b| / limit]. A
    // slip far beyond the cone leaves l along b, which opposes the slip.
    float most = reach / limit;
    float2 l = b;
    if (finiteScalar(most) && most < 1e4 * (tt + ss)) {
        // Newton on 1/|l(g)| - 1/limit, which is concave and increasing in
        // g, converges monotonically from g = 0. Three fixed steps put the
        // direction within a fraction of a degree of the root; the rescale
        // below supplies the magnitude. A fixed count with no early exit
        // keeps the driver's compile of this kernel short.
        float gamma = 0.;
        for (uint i = 0; i < 4; ++i) {
            float a = tt + gamma, c = ss + gamma;
            float d = a * c - ts * ts;
            if (!(d > 1e-24) || !finiteScalar(d)) break;
            float2 cand = float2(c * b.x - ts * b.y, a * b.y - ts * b.x) / d;
            float size = length(cand);
            if (!(size > 0.) || !finiteScalar(size)) break;
            l = cand;
            if (i == 3) break;
            float2 e = l / size;
            // e^T (K + g I)^-1 e, positive for the positive definite K.
            float curvature = (c * e.x * e.x - 2. * ts * e.x * e.y + a * e.y * e.y) / d;
            if (!(curvature > 0.) || !finiteScalar(curvature)) break;
            float nextGamma = gamma + (size / limit - 1.) / curvature;
            if (!finiteScalar(nextGamma)) break;
            gamma = clamp(nextGamma, 0., most);
        }
    }
    float size = length(l);
    if (!(size > 0.) || !finiteScalar(size)) return safeScaleToLimit(unconstrained, limit);
    l *= limit / size;
    return t * l.x + s * l.y;
}

// Returns the largest velocity change this pass made at any of its points.
float solvePair(float tickDuration, uint pair, bool warmStart, bool refine, bool physical = false) {
    PairPose pose = samplePairPose(pair_a_load(pair), pair_b_load(pair), tickDuration);
    uint a = pair_a_load(pair), b = pair_b_load(pair);
    if ((inverse_mass_load(a) == 0 || asleep_load(a) != 0)
        && (inverse_mass_load(b) == 0 || asleep_load(b) != 0)) return 0.;
    Body first = readBody(pose, a), second = readBody(pose, b);
    float3 n = normal_load(pair);
    float friction = sqrt(friction_load(a)) * sqrt(friction_load(b));
    float3 t = normalize(cross(n, abs(n.x) < 0.8 ? float3(1,0,0) : float3(0,1,0)));
    float3 s = cross(n,t);
    uint points = contact_count_load(pair);
    float change = 0.;
    for (uint k = 0; k < points; ++k) {
        uint slot = pair * 4 + k;
        float3 ra = anchor_a_load(slot) - first.centre;
        float3 rb = anchor_b_load(slot) - second.centre;
        float accumulated = normal_impulse_load(slot);
        float3 tangent = tangent_impulse_load(slot);
        if (warmStart) {
            float3 impulse = n * accumulated + tangent;
            applyImpulse(first, ra, -impulse);
            applyImpulse(second, rb, impulse);
            continue;
        }
        float3 relative = second.v - first.v + cross(second.w,rb) - cross(first.w,ra);
        float kn = dot(n, response(first,ra,n) + response(second,rb,n));
        if (!(kn > 1e-30) || !finiteScalar(kn)) continue;
        float2 targets = target_speed_load(slot);
        float next = max(0., accumulated + ((physical ? targets.x : targets.y) - dot(n,relative)) / kn);
        if (!finiteScalar(next)) continue;
        float3 normalChange = n * (next - accumulated);
        applyImpulse(first, ra, -normalChange);
        applyImpulse(second, rb, normalChange);
        normal_impulse_store(slot, next);
        change = max(change, abs(next - accumulated) * kn);
        // A stalled interval has no additional sliding distance. Its existing
        // friction impulse is already in the velocities. Re-project only the
        // normal rows to find a mutually nonclosing velocity for the patch.
        if (refine || speculative_load(pair) != 0) continue;
        relative = second.v - first.v + cross(second.w,rb) - cross(first.w,ra);
        float3 kt = response(first,ra,t) + response(second,rb,t);
        float3 ks = response(first,ra,s) + response(second,rb,s);
        float tt = dot(t,kt), ss = dot(s,ks), ts = dot(t,ks);
        float trace = tt + ss;
        float determinant = tt * ss - ts * ts;
        bool wellConditioned = determinant > 1e-12 * trace * trace && determinant > 1e-24 && finiteScalar(determinant);
        float vt = dot(t,relative), vs = dot(s,relative);
        float3 projected = tangent;
        if (wellConditioned) {
            projected += (t * (ts * vs - ss * vt) + s * (ts * vt - tt * vs)) / determinant;
        } else if (trace > 1e-24 && finiteScalar(trace)) {
            projected -= (t * vt + s * vs) / trace;
        }
        float limit = friction * next;
        if (!(limit > 0.) || !finiteScalar(limit)) {
            projected = float3(0.);
        } else {
            float magnitude = length(projected);
            if (!finiteVec3(projected) || !finiteScalar(magnitude)) {
                projected = safeScaleToLimit(tangent - (t * vt + s * vs), limit);
            } else if (magnitude > limit) {
                projected = wellConditioned
                    ? coneProject(t, s, tt, ts, ss, projected, limit)
                    : safeScaleToLimit(projected, limit);
            }
        }
        if (!finiteVec3(projected)) projected = float3(0.);
        applyImpulse(first, ra, tangent - projected);
        applyImpulse(second, rb, projected - tangent);
        tangent_impulse_store(slot, projected);
        float d1 = dot(t, projected - tangent), d2 = dot(s, projected - tangent);
        float tChange = length(float2(tt * d1 + ts * d2, ts * d1 + ss * d2));
        if (finiteScalar(tChange)) change = max(change, tChange);
    }
    writeBody(a, first);
    writeBody(b, second);
    return change;
}

// Velocity-free penetration recovery pass (split impulse). Solves normal push
// targets into the current total velocity without modifying the warm-started
// physical impulses. Reuses target_speed.x (dead after the velocity solve) as
// the accumulated per-slot push impulse so resident islands of any size and
// multi-workgroup dense islands share one path with zero extra per-pair VRAM.
float solvePushPair(float tickDuration, uint pair) {
    if (speculative_load(pair) != 0) return 0.;
    uint a = pair_a_load(pair), b = pair_b_load(pair);
    if ((inverse_mass_load(a) == 0. || asleep_load(a) != 0)
        && (inverse_mass_load(b) == 0. || asleep_load(b) != 0)) return 0.;
    PairPose pose = samplePairPose(a, b, tickDuration);
    Body first = readBody(pose, a), second = readBody(pose, b);
    float3 n = normal_load(pair);
    uint points = contact_count_load(pair);
    float change = 0.;
    for (uint k = 0; k < points; ++k) {
        uint slot = pair * 4 + k;
        float3 ra = anchor_a_load(slot) - first.centre;
        float3 rb = anchor_b_load(slot) - second.centre;
        float3 relative = second.v - first.v + cross(second.w, rb) - cross(first.w, ra);
        float kn = dot(n, response(first, ra, n) + response(second, rb, n));
        if (!(kn > 1e-30) || !finiteScalar(kn)) continue;
        float2 ts = target_speed_load(slot);
        float prevPush = ts.x;
        float pushTarget = ts.y;
        float nextPush = max(0., prevPush + (pushTarget - dot(n, relative)) / kn);
        if (!finiteScalar(nextPush)) continue;
        float3 normalChange = n * (nextPush - prevPush);
        applyImpulse(first, ra, -normalChange);
        applyImpulse(second, rb, normalChange);
        target_speed_store(slot, float2(nextPush, pushTarget));
        change = max(change, abs(nextPush - prevPush) * kn);
    }
    writeBody(a, first);
    writeBody(b, second);
    return change;
}
