// A separating plane at the current pose is a certificate for a finite
// interval: translation closes its gap at a constant projected speed and
// rotation moves either supporting point at most radius * angular speed.
// Each active component certifies travel on its own time interval.
struct Inputs { uint pair_capacity; uint pair_lanes; float contact_distance; };

float childSupportLocal(uint shape, float3 localDir) {
    uint sk = shape_kind_load(shape);
    if (sk == 1u) {
        float2 sp = shape_params_load(shape);
        return sp.y * abs(localDir.y) + sp.x * sqrt(max(0., 1. - localDir.y * localDir.y));
    }
    if (sk == 2u) {
        float2 sp = shape_params_load(shape);
        return sp.y * abs(localDir.y) + sp.x;
    }
    // Spheres have isotropic support (+r cancels in after - before), and
    // localSupportDot returns 0 for shapes with no box extents or vertices.
    return localSupportDot(shape, localDir);
}

// Exact support of the rotated endpoint along one fixed separating axis.
// The rotating point's projected second derivative is bounded by
// radius * |omega| * |omega cross axis|. Linear interpolation therefore
// overestimates its clearance by at most curvature * interval^2 / 8.
float supportGrowth(PairPose pose, uint body, uint shape, float3 axis, float interval, out float curvature) {
    float3 w = pairSpin(pose,body);
    uint sk = shape_kind_load(shape);
    if (shape == body && (sk == 1u || sk == 2u)) {
        float3 ay = rotatePairFeature(pairRotation(pose, body), float3(0., 1., 0.));
        // Rotation around a cylinder or capsule's symmetry axis leaves its support invariant.
        float3 wPerp = w - dot(w, ay) * ay;
        float speed = length(wPerp);
        float2 sp = shape_params_load(shape);
        float rotRadius = sk == 2u ? sp.y : bound_radius_load(body);
        curvature = rotRadius * speed * length(cross(wPerp, axis));
        if (curvature == 0.) return 0.;
        float3 unit = wPerp / speed;
        float sine, cosine;
        sincos(speed * interval, sine, cosine);
        float3 rotatedAxis = cosine * axis - sine * cross(unit, axis) + (1. - cosine) * dot(unit, axis) * unit;
        float ca = dot(ay, axis);
        float cb = dot(ay, rotatedAxis);
        if (sk == 2u) return sp.y * (abs(cb) - abs(ca));
        return (sp.y * abs(cb) + sp.x * sqrt(max(0., 1. - cb * cb)))
             - (sp.y * abs(ca) + sp.x * sqrt(max(0., 1. - ca * ca)));
    }
    float speed = length(w);
    curvature = bound_radius_load(body) * speed * length(cross(w,axis));
    if (curvature == 0.) return 0.;
    float3 unit = w / speed;
    float sine, cosine;
    sincos(speed*interval, sine, cosine);
    float3 rotatedAxis = cosine*axis - sine*cross(unit,axis) + (1.-cosine)*dot(unit,axis)*unit;
    float4 q = pairRotation(pose, body);
    float3 localAxis = unrotatePairFeature(q, axis);
    float3 localRot = unrotatePairFeature(q, rotatedAxis);
#ifdef RIGID_COMPOUND
    float shift = 0.;
    if (shape != body) {
        float3 off = part_offset_load(shape);
        float4 qr = part_rotation_load(shape);
        shift = dot(off, localRot - localAxis);
        localAxis = unrotatePairFeature(qr, localAxis);
        localRot = unrotatePairFeature(qr, localRot);
    }
    return shift + childSupportLocal(shape, localRot) - childSupportLocal(shape, localAxis);
#else
    return localSupportDot(shape, localRot) - localSupportDot(shape, localAxis);
#endif
}

float bodyAngularClosing(PairPose pose, uint body, uint shape, float3 axis) {
    float3 w = pairSpin(pose, body);
    uint sk = shape_kind_load(shape);
    if (shape == body && (sk == 1u || sk == 2u)) {
        float3 ay = rotatePairFeature(pairRotation(pose, body), float3(0., 1., 0.));
        float3 wPerp = w - dot(w, ay) * ay;
        float rotRadius = sk == 2u ? shape_params_load(shape).y : bound_radius_load(body);
        return length(cross(wPerp, axis)) * rotRadius;
    }
    return length(cross(w, axis)) * bound_radius_load(body);
}

bool certified(PairPose pose, uint a, uint sa, uint b, uint sb, float3 axis, float distance, float linear, float interval) {
    float ca, cb;
    float growth = supportGrowth(pose, a, sa, axis, interval, ca) + supportGrowth(pose, b, sb, -axis, interval, cb);
    // At fraction u of the interval, clearance is bounded below by
    // distance + net*u - bend*u*(1-u). Minimize that quadratic including
    // both endpoints. A separating trajectory may start inside the shell
    // provided its clearance never falls below the initial clearance.
    float net = linear*interval - growth;
    float bend = 0.5*(ca+cb)*interval*interval;
    if (bend==0.) return distance + min(0.,net)>=0.;
    float u = clamp((bend-net)/(2.*bend),0.,1.);
    return distance + u*(net-bend*(1.-u)) >= 0.;
}

// The reference face can turn away while its instantaneous world-space
// normal fails to separate the shapes. Its support is constant along a
// body-fixed axis. Certify all opposite vertices against that rotating plane.
bool rotatingFaceCertified(PairPose pose, uint face, uint faceShape, uint other, uint otherShape, float3 axis, float distance, float dt) {
    if (faceShape != face || otherShape != other) return false;
    float3 wf = pairSpin(pose,face), wo = pairSpin(pose,other);
    float3 axisRate = cross(wf,axis);
    float turn = length(axisRate);
    uint count = vertex_count_load(otherShape);
    if (turn == 0. || count == 0) return false;
    float3 delta = pairCentre(pose, other) - pairCentre(pose, face);
    float3 travel = pairVelocity(pose,other) - pairVelocity(pose,face);
    float radius = bound_radius_load(other), spin = length(wo);
    // For d = n dot x, |d''| <= |n''| |x| + 2 |n'| |x'| + |x''|.
    // Integrating twice bounds each vertex from below by a concave
    // quadratic, whose minimum on the swept interval is at an endpoint.
    float curvature = length(wf)*turn*(length(delta)+length(travel)*dt+radius)
                    + 2.*turn*(length(travel)+spin*radius) + spin*spin*radius;
    float4 qOther = pairRotation(pose, other);
    float3 localAxis = unrotatePairFeature(qOther, axis);
    float3 localRate = unrotatePairFeature(qOther, cross(axis, wo) + axisRate);
    float baseRate = dot(axis, travel) + dot(axisRate, delta);
    float current = -localSupportDot(otherShape, -localAxis);
    float projected = baseRate * dt - localSupportDot(otherShape, -(localAxis + localRate * dt));
    return distance + (projected-current) >= 0.5*curvature*dt*dt;
}

bool canAdvance(PairPose pose, uint a, uint sa, uint b, uint sb, uint kind, float3 axis, float distance, float linear, float dt) {
    if (certified(pose, a,sa,b,sb,axis,distance,linear,dt)) return true;
    if (kind > 2) return false;
    // Any body-fixed projection is valid for a polyhedral SAT pair. Try
    // the witness owner's frame first and then the opposite frame.
    bool faceB = kind == 1;
    uint first = faceB ? b : a, second = faceB ? a : b;
    uint firstS = faceB ? sb : sa, secondS = faceB ? sa : sb;
    float3 n = faceB ? -axis : axis;
    return rotatingFaceCertified(pose, first,firstS,second,secondS,n,distance,dt)
        || rotatingFaceCertified(pose, second,secondS,first,firstS,-n,distance,dt);
}

// A manifold prefers a nearby face to an edge so that the contact patch
// stays stable. Its plane can be inside the certified shell even when an
// edge plane still has clearance. After a zero-time refinement, try a bounded
// tile of geometric axes. Every candidate must certify the full swept
// supports independently of the manifold, including its angular motion.
float alternateInterval(PairPose pose, uint a, uint sa, uint b, uint sb, uint sweep, float shell, float remaining) {
    uint facesA = face_count_load(sa), facesB = face_count_load(sb);
    if (facesA == 0 || facesB == 0) return 0.;
    uint edgesA = edge_count_load(sa), edgesB = edge_count_load(sb);
    uint faces = facesA + facesB;
    const uint tile = 8;
    float best = 0.;
    float3 centres = shapeCentre(pose, b, sb) - shapeCentre(pose, a, sa);
    float3 relative = pairVelocity(pose,b) - pairVelocity(pose,a);
    for (uint k = 0; k < tile; ++k) {
        uint i = (sweep - 1) * tile + k;
        // Form the product only when it is known to fit below this index.
        if (i >= faces && (edgesB == 0 || (i - faces) / max(edgesB,1u) >= edgesA))
            i %= faces + edgesA * edgesB;
        float3 axis;
        if (i < facesA) axis = shapeFaceNormal(pose, a, sa, face_start_load(sa) + i);
        else if (i < faces) axis = shapeFaceNormal(pose, b, sb, face_start_load(sb) + i - facesA);
        else {
            uint edge = i - faces;
            uint ea = edge_start_load(sa) + edge / edgesB, eb = edge_start_load(sb) + edge % edgesB;
            float3 da = shapeVertex(pose, a, sa, edge_end_load(ea)) - shapeVertex(pose, a, sa, edge_begin_load(ea));
            float3 db = shapeVertex(pose, b, sb, edge_end_load(eb)) - shapeVertex(pose, b, sb, edge_begin_load(eb));
            axis = cross(da,db);
            float length2 = dot(axis,axis);
            if (length2 <= 1e-14) continue;
            axis *= rsqrt(length2);
        }
        if (dot(axis,centres) < 0.) axis = -axis;
        float3 axisA = unrotatePairFeature(shapeRotation(pose, a, sa), axis);
        float3 axisB = unrotatePairFeature(shapeRotation(pose, b, sb), axis);
        float high = localSupportDot(sa, axisA);
        float low = -localSupportDot(sb, -axisB);
        float distance = dot(centres,axis) + low - high + shell;
        if (distance <= 0.) continue;
        float linear = dot(relative,axis);
        float closing = length(cross(pairSpin(pose,a),axis))*bound_radius_load(a)
                      + length(cross(pairSpin(pose,b),axis))*bound_radius_load(b) - linear;
        if (closing <= 0. || distance >= closing*remaining ||
            certified(pose, a,sa,b,sb,axis,distance,linear,remaining)) return remaining;
        best = max(best, distance / closing);
    }
    return min(best,remaining);
}

// The outgoing broad phase can reorder rows after the impulse solve.
// Only an actual solved manifold may use the resting-contact certificate.
bool solvedContact(uint pair, uint a, uint b, uint sa, uint sb) {
    uint old = cachedPairKey(pair, a, b, sa, sb);
    return old != missingPair && cached_contacts_load(old) != 0;
}

void processPair(float tickDuration, uint pair, Inputs inputs) {
    uint a = pair_a_load(pair), b = pair_b_load(pair);
    uint sa = pairShapeA(pair), sb = pairShapeB(pair);
    PairPose pose = samplePairPose(a, b, tickDuration);
    uint root = parent_load(inverse_mass_load(a)>0. ? a : b);
    float remaining = min(local_left_load(root),pose.horizon);
    if (local_active_load(root)==0 ||
        (inverse_mass_load(a)>0. && inverse_mass_load(b)>0. && parent_load(b)!=root)) {
        safe_interval_store(pair,remaining); return;
    }
    float gap = separation_load(pair);
    float limit = remaining;
    float3 relative = pairVelocity(pose,b) - pairVelocity(pose,a);
    float3 axis = normal_load(pair);
    float linear = dot(relative, axis);
    float angularClosing = bodyAngularClosing(pose, a, sa, axis)
                  + bodyAngularClosing(pose, b, sb, axis);
    float closing = angularClosing - linear;
    if (closing > 0) {
        // Once the contact solver has acted, certify a small shell inside
        // the surface. Its thickness stays below either active solid's
        // inscribed radius. Already accumulated penetration consumes it.
        float ra = inradius_load(a), rb = inradius_load(b);
        float radius = ra > 0 && rb > 0 ? min(ra,rb) : max(ra,rb);
        // Outside the contact shell only free flight to the separating
        // plane is certified. A speculative solve may already have reduced
        // closing speed enough for this certificate to span the whole tick.
        float distance = gap > inputs.contact_distance ? gap : gap + 0.05 * radius;
        limit = min(limit, max(0.,distance) / closing);
        distance = max(0.,distance);
        if (limit < remaining) {
            uint kind = witness_kind_load(pair);
            if (canAdvance(pose, a,sa,b,sb,kind,axis,distance,linear,remaining)) {
                limit = remaining;
            } else {
                float high = remaining;
                for (uint i = 0; i < 5; ++i) {
                    float mid = 0.5 * (limit+high);
                    if (canAdvance(pose, a,sa,b,sb,kind,axis,distance,linear,mid)) limit = mid;
                    else high = mid;
                }
            }
        }
    }
    uint sweep = local_sweeps_load(root);
    if (sweep > 0 && limit < remaining && gap <= inputs.contact_distance) {
        float ra = inradius_load(a), rb = inradius_load(b);
        float radius = ra > 0. && rb > 0. ? min(ra,rb) : max(ra,rb);
        // After the first solve, an interior contact need not cast against
        // its own surface again. Certify that the centres cannot pass the
        // opposite support planes, including rotation throughout the step.
        float clearance = gap + radius - inputs.contact_distance;
        if (clearance > 0. && solvedContact(pair,a,b,sa,sb) &&
            canAdvance(pose, a,sa,b,sb,witness_kind_load(pair),axis,clearance,linear,remaining))
            limit = remaining;
        else if (limit == 0. && local_step_load(root) == 0.)
            limit = alternateInterval(pose, a,sa,b,sb,sweep,0.05*radius,remaining);
    }
    safe_interval_store(pair, limit);
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    for (uint pair = ctx.id.x; pair < count; pair += inputs.pair_lanes)
        processPair(ctx.dt, pair, inputs);
}
