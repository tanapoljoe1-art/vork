// Produce the signed gap even for a separated pair so advancement can use
// the separating normal.
struct Inputs {
    uint pair_capacity;
    uint pair_lanes;
    uint same_pose;
    uint mesh_body_start;
};

uint cornerAt(uint triangle, float3 position) {
    uint start = vertex_start_load(triangle);
    for (uint k = 0; k < 3; ++k)
        if (all(vertex_load(start + k) == position)) return k;
    return 3;
}

// The lexicographically lower of two positions, so that every triangle
// sharing an edge measures it from the same end.
bool before(float3 a, float3 b) {
    return a.x != b.x ? a.x < b.x : (a.y != b.y ? a.y < b.y : a.z < b.z);
}

// Signed distance of x from the line of a triangle's edge, in the plane of
// the triangle, positive inside it: n is the triangle's face normal and the
// triangle winds from `from` to `to` along this edge. The inward direction
// is a cross product, exact to rounding for a sliver, where projecting the
// third corner off the edge would cancel. Every triangle measures an edge
// from its lexicographically lower end, so a neighbour's value computed
// here is bitwise the value that neighbour computes for itself.
float inside(float3 from, float3 to, float3 n, float3 x) {
    bool flip = before(to, from);
    float3 p = flip ? to : from;
    float3 inward = cross(n, flip ? from - to : to - from);
    float side = dot(x - p, inward) * rsqrt(dot(inward, inward));
    return flip ? -side : side;
}

// x minus the nearest point of a fixed triangle to x, and its feature:
// corners corner and far of an edge, corner == far for a vertex, 3 for the
// face, where the offset is plane * n. `side` is an edge's inside() value.
// Every test is first order in x and none subtracts large products, so a
// sliver keeps a point inside it on its face, and the vertex and edge tests
// are those shadowed() repeats for the triangles around the feature.
// Comparing squared distances would not hold: at a centre height h an
// in-plane offset d changes h^2 + d^2 below single precision once d is a
// thousandth of h. The offset is formed from differences of nearby points,
// so it keeps its precision far from the origin.
float3 closestOnTriangle(uint triangle, float3 x, float plane, float3 n,
                         out uint corner, out uint far, out float side) {
    uint start = vertex_start_load(triangle);
    float3 v[3] = { vertex_load(start), vertex_load(start + 1), vertex_load(start + 2) };
    side = 0;
    for (uint i = 0; i < 3; ++i) {
        float3 offset = x - v[i];
        if (dot(offset, v[(i + 1) % 3] - v[i]) <= 0 && dot(offset, v[(i + 2) % 3] - v[i]) <= 0) {
            corner = far = i;
            return offset;
        }
    }
    float sides[3];
    for (uint i = 0; i < 3; ++i) sides[i] = inside(v[i], v[(i + 1) % 3], n, x);
    if (!(sides[0] > 0 && sides[1] > 0 && sides[2] > 0)) {
        for (uint i = 0; i < 3; ++i) {
            uint j = (i + 1) % 3;
            float3 edge = v[j] - v[i], offset = x - v[i];
            float along = dot(offset, edge);
            if (sides[i] <= 0 && along >= 0 && dot(x - v[j], v[i] - v[j]) >= 0) {
                corner = i; far = j; side = sides[i];
                return offset - along / dot(edge, edge) * edge;
            }
        }
    }
    corner = far = 3;
    return plane * n;
}

// An edge or vertex contact is real only where that feature is the nearest
// point of the surface around it: where the sphere centre lies in the
// feature's Voronoi region. Otherwise a triangle sharing the feature has a
// nearer point beside it, and that triangle supplies the contact. This
// one's normal would lean against the motion, and a body rolling across
// seams, flat or curved, would lose energy at every one. The tests are
// first order in the centre's offset, so they hold for slivers around a
// vertex of high valence.
//
// An edge is this triangle's nearest feature only while the centre lies
// outside its own side of it (own <= 0). It keeps its contact while no
// triangle sharing the edge has the centre further to its side, the lowest
// index among equals, so exactly one does. A vertex keeps its contact while
// the centre lies in its polar cone, up to a relative margin for a fan
// within rounding of flat: no edge from it leads towards the centre. Every
// triangle at the vertex whose own corner test names it then has the same
// contact, so the lowest index among them supplies it. Each corner's ring
// row names the next corner at its position and the last names the first,
// so the search visits every triangle at the vertex; an edge is the ring
// of one end filtered by the other.
bool shadowed(uint triangle, uint corner, uint far, float own, float3 centre, uint meshBodyStart) {
    uint start = vertex_start_load(triangle);
    float3 at = vertex_load(start + corner);
    uint origin = triangle << 2 | corner;
    if (far == corner) {
        float3 offset = centre - at;
        float reach = 1e-4 * length(offset);
        bool earlier = false;
        uint link = origin;
        do {
            uint next = link >> 2, k = link & 3, first = vertex_start_load(next);
            bool names = true;
            for (uint j = 1; j < 3; ++j) {
                float3 edge = vertex_load(first + (k + j) % 3) - at;
                float lead = dot(offset, edge);
                if (lead > reach * length(edge)) return true;
                names = names && lead <= 0;
            }
            earlier = earlier || (names && next < triangle);
            link = corner_ring_load(3 * (next - meshBodyStart) + k);
        } while (link != origin);
        return earlier;
    }
    float3 other = vertex_load(start + far);
    for (uint link = corner_ring_load(3 * (triangle - meshBodyStart) + corner); link != origin;
         link = corner_ring_load(3 * ((link >> 2) - meshBodyStart) + (link & 3))) {
        uint next = link >> 2, k = link & 3, o = cornerAt(next, other);
        if (o == 3) continue;
        float3 n = face_normal_load(face_start_load(next));
        float side = (k + 1) % 3 == o ? inside(at, other, n, centre) : inside(other, at, n, centre);
        if (side > own || (side == own && next < triangle)) return true;
    }
    return false;
}

// The nearest boundary point of a shape to x: x minus that point, the
// outward normal there, the signed distance (negative inside a hull) and
// the feature. `turns` marks an edge or a vertex, whose normal turns as x
// moves; a face's does not.
struct Witness {
    float3 offset;
    float3 outward;
    float distance;
    uint feature, detail;
    bool turns;
};

// A fixed triangle has two opposite faces and no interior volume.
Witness triangleWitness(uint triangle, float3 x, out uint corner, out uint far, out float side) {
    Witness w;
    uint first = vertex_start_load(triangle);
    float3 n = face_normal_load(face_start_load(triangle));
    float plane = dot(x - vertex_load(first), n);
    w.offset = closestOnTriangle(triangle, x, plane, n, corner, far, side);
    w.outward = plane > 0 ? n : -n;
    w.turns = corner != 3;
    if (corner == 3) {
        w.distance = abs(plane);
        w.feature = plane > 0 ? 0 : 1; w.detail = 0xffffffff;
    } else {
        w.distance = length(w.offset);
        if (w.distance > 0) w.outward = w.offset / w.distance;
        w.feature = first + min(corner, far); w.detail = first + max(corner, far);
    }
    return w;
}

// Sphere/hull uses the closest point on the boundary, including a nearest
// exit face when x is inside the solid.
Witness hullWitness(PairPose pose, uint hull, float3 x) {
    Witness w;
    uint faces = face_count_load(hull);
    float best = 3.4028234e38, maxPlane = -3.4028234e38;
    float3 exit = float3(1,0,0);
    uint nearFace = 0;
    w.offset = float3(0); w.outward = exit; w.feature = 0; w.detail = 0xffffffff;
    for (uint i = 0; i < faces; ++i) {
        uint face = face_start_load(hull) + i;
        uint start = corner_start_load(face), size = corner_count_load(face);
        float3 n = pairFaceNormal(pose, face);
        float3 v = pairVertex(pose, corner_vertex_load(start));
        float plane = dot(x - v, n);
        if (plane > maxPlane) { maxPlane = plane; exit = n; nearFace = i; }
        if (plane < 0) continue;
        float3 projected = x - plane * n;
        bool inside = true;
        for (uint j = 0; j < size; ++j) {
            uint vi = corner_vertex_load(start + j);
            uint vj = corner_vertex_load(start + (j + 1) % size);
            float3 p = pairVertex(pose, vi);
            float3 edge = pairVertex(pose, vj) - p;
            if (dot(cross(n,edge), projected - p) < 0) inside = false;
            float t = saturate(dot(x - p, edge) / dot(edge,edge));
            float3 offset = (x - p) - t * edge;
            float squared = dot(offset, offset);
            if (squared < best) {
                best = squared; w.offset = offset;
                w.feature = t == 1 ? vj : (t == 0 ? vi : min(vi,vj));
                w.detail = t == 0 || t == 1 ? w.feature : max(vi,vj);
            }
        }
        if (inside && plane * plane < best) {
            best = plane * plane; w.offset = plane * n;
            w.feature = i; w.detail = 0xffffffff;
        }
    }
    if (maxPlane <= 0) {
        w.distance = maxPlane; w.offset = maxPlane * exit; w.outward = exit;
        w.feature = nearFace; w.detail = 0xffffffff;
    } else {
        w.distance = sqrt(best);
        w.outward = w.distance > 0 ? w.offset / w.distance : exit;
    }
    w.turns = w.distance > 0 && w.detail != 0xffffffff;
    return w;
}

Witness shapeWitness(PairPose pose, uint hull, bool triangle, float3 x) {
    uint corner, far;
    float side;
    return triangle ? triangleWitness(hull, x, corner, far, side) : hullWitness(pose, hull, x);
}

void processPair(float tickDuration, uint pair, Inputs inputs) {
    uint a = pair_a_load(pair), b = pair_b_load(pair);
    if (inputs.same_pose != 0 && pair < cached_count_load(0) &&
        cached_a_load(pair) == a && cached_b_load(pair) == b) return;
    float ra = sphere_radius_load(a), rb = sphere_radius_load(b);
    if (ra <= 0 && rb <= 0) return;
    PairPose pose = samplePairPose(a, b, tickDuration);
    float3 normal, pa, pb;
    float gap;
    bool covered = false;
    uint feature = 0, detail = 0;
    if (ra > 0 && rb > 0) {
        float3 delta = pairCentre(pose, b) - pairCentre(pose, a);
        float distance = length(delta);
        normal = distance > 0 ? delta / distance : float3(1,0,0);
        gap = distance - (ra + rb);
        pa = pairCentre(pose, a) + ra * normal;
        pb = pairCentre(pose, b) - rb * normal;
        witness_kind_store(pair, 3);
    } else {
        uint ball = ra > 0 ? a : b, hull = ra > 0 ? b : a;
        uint faces = face_count_load(hull);
        if (faces == 0) return; // The fixed mesh traversal owns this pair.
        float radius = max(ra, rb);
        float3 centre = pairCentre(pose, ball);
        bool triangle = faces == 2 && hull >= inputs.mesh_body_start;
        Witness w;
        if (triangle) {
            uint corner, far;
            float side;
            w = triangleWitness(hull, centre, corner, far, side);
            // Outside the feature's Voronoi region a triangle sharing it
            // supplies the contact. Keep this triangle's CCD distance and axis.
            if (w.turns) covered = shadowed(hull, corner, far, side, centre, inputs.mesh_body_start);
        } else {
            w = hullWitness(pose, hull, centre);
        }
        // The centre minus the contact point on the shape.
        float3 reach = w.offset;
        gap = w.distance - radius;
        // A separated sphere meets an edge or a vertex where its path first
        // touches it, not along the direction to its nearest point now. At a
        // gap g those directions differ by up to sqrt(2 g / radius) radians,
        // and a restitution impulse along the present one launched a fast
        // ball grazing an edge upwards. Follow the straight relative path to
        // its first touch by Newton's method on the distance, which is convex
        // along a line: each step stops short of the touch, so every
        // iterate's tangent plane still separates the shapes, by t times its
        // closing speed. Stop at the end of the tick or once the path turns
        // away (a miss). Newton converges quadratically to a touch at any
        // angle above tangency, so a few steps reach rounding.
        if (!covered && w.turns && gap > 0) {
            float3 point = centre - w.offset;
            float3 path = velocity_load(ball) - velocity_load(hull)
                        - cross(angular_velocity_load(hull), point - pairCentre(pose, hull));
            uint dynamic = inverse_mass_load(a) > 0. ? a : b;
            float horizon = local_left_load(parent_load(dynamic));
            float t = 0;
            Witness at = w;
            for (uint i = 0; i < 8; ++i) {
                float closing = -dot(at.outward, path);
                float next = t + (at.distance - radius) / closing;
                if (!(closing > 0) || !(next > t) || next > horizon) break;
                Witness ahead = shapeWitness(pose, hull, triangle, centre + path * next);
                // Rounding can land the last step a hair inside the touch.
                if (!(ahead.distance >= radius * (1 - 1e-5))) break;
                if (dot(ahead.outward, path) > 0.) {
                    // On an edge or vertex the offset to the nearest point
                    // varies linearly. Its dot with the path vanishes at
                    // closest approach, giving a plane parallel to the path.
                    // Across feature changes the interpolant is only a trial:
                    // accept its plane if it separates the whole segment.
                    float before = dot(at.offset, path);
                    float after = dot(ahead.offset, path);
                    float nearTime = lerp(t, next, -before / (after - before));
                    Witness near = shapeWitness(pose, hull, triangle, centre + path * nearTime);
                    float along = dot(near.outward, path);
                    float minGap = near.distance - radius
                                 + min(-nearTime * along, (horizon - nearTime) * along);
                    if (minGap > 0.) {
                        t = nearTime;
                        at = near;
                    }
                    break;
                }
                t = next;
                at = ahead;
            }
            if (t > 0) {
                w = at;
                reach = at.offset - path * t;
                gap = dot(at.outward, reach) - radius;
            }
        }
        float3 nearest = centre - reach;
        float3 sphere = centre - radius * w.outward;
        feature = w.feature; detail = w.detail;
        normal = ra > 0 ? -w.outward : w.outward;
        pa = ra > 0 ? sphere : nearest;
        pb = rb > 0 ? sphere : nearest;
        witness_kind_store(pair, 4);
    }
    normal_store(pair, normal);
    separation_store(pair, gap);
    if (covered) {
        contact_count_store(pair, 0);
        return;
    }
    contact_count_store(pair, 1);
    uint slot = 4 * pair;
    anchor_a_store(slot, pa);
    anchor_b_store(slot, pb);
    feature_in_store(slot, feature);
    feature_out_store(slot, detail);
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    for (uint pair = ctx.id.x; pair < count; pair += inputs.pair_lanes)
        processPair(ctx.dt, pair, inputs);
}
