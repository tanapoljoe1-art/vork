// Produce the signed gap even for a separated pair so advancement can use
// the separating normal.
struct Inputs {
    uint pair_capacity;
    uint pair_lanes;
    uint same_pose;
    uint mesh_body_start;
    float contact_distance = 0.001;
    uint skip_if_unmodified = 0;
};

uint cornerAt(uint triangle, float3 position) {
    uint start = vertex_start_load(triangle);
    for (uint k = 0; k < 3; ++k)
        if (all(local_vertex_load(start + k) == position)) return k;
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
    float3 v[3] = { local_vertex_load(start), local_vertex_load(start + 1), local_vertex_load(start + 2) };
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
    float3 at = local_vertex_load(start + corner);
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
                float3 edge = local_vertex_load(first + (k + j) % 3) - at;
                float lead = dot(offset, edge);
                if (lead > reach * length(edge)) return true;
                names = names && lead <= 0;
            }
            earlier = earlier || (names && next < triangle);
            link = corner_ring_load(3 * (next - meshBodyStart) + k);
        } while (link != origin);
        return earlier;
    }
    float3 other = local_vertex_load(start + far);
    for (uint link = corner_ring_load(3 * (triangle - meshBodyStart) + corner); link != origin;
         link = corner_ring_load(3 * ((link >> 2) - meshBodyStart) + (link & 3))) {
        uint next = link >> 2, k = link & 3, o = cornerAt(next, other);
        if (o == 3) continue;
        float3 n = local_normal_load(face_start_load(next));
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
Witness triangleWitness(uint triangle, float3 xWorld, out uint corner, out uint far, out float side) {
    float3 meshPos = position_load(triangle);
    float4 meshRot = rotation_load(triangle);
    float3 x = unrotatePairFeature(meshRot, xWorld - meshPos);
    Witness w;
    uint first = vertex_start_load(triangle);
    float3 n = local_normal_load(face_start_load(triangle));
    float plane = dot(x - local_vertex_load(first), n);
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
    w.offset = rotatePairFeature(meshRot, w.offset);
    w.outward = rotatePairFeature(meshRot, w.outward);
    return w;
}

// Analytic sphere-box witness in the box's local frame: O(1) clamp with exact
// Voronoi feature classification (face vs edge/corner) for Newton CCD grazing.
Witness boxWitness(PairPose pose, uint boxBody, uint boxShape, float3 xWorld) {
    float3 half = box_half_load(boxShape);
    float3 boxPos = shapeCentre(pose, boxBody, boxShape);
    float4 boxRot = shapeRotation(pose, boxBody, boxShape);
    float3 p = unrotatePairFeature(boxRot, xWorld - boxPos);
    float3 d = abs(p) - half;
    Witness w;
    if (d.x <= 0. && d.y <= 0. && d.z <= 0.) {
        uint axis = 0;
        float maxD = d.x;
        if (d.y > maxD) { maxD = d.y; axis = 1; }
        if (d.z > maxD) { maxD = d.z; axis = 2; }
        float s = p[axis] < 0. ? -1. : 1.;
        float3 nLocal = float3(axis == 0 ? s : 0., axis == 1 ? s : 0., axis == 2 ? s : 0.);
        w.distance = maxD;
        w.offset = rotatePairFeature(boxRot, maxD * nLocal);
        w.outward = rotatePairFeature(boxRot, nLocal);
        w.feature = 2u * axis + (s < 0. ? 1u : 0u);
        w.detail = 0xffffffff;
        w.turns = false;
        return w;
    }
    float3 clamped = clamp(p, -half, half);
    float3 offLocal = p - clamped;
    float dist = length(offLocal);
    uint ox = d.x > 0. ? 1u : 0u;
    uint oy = d.y > 0. ? 1u : 0u;
    uint oz = d.z > 0. ? 1u : 0u;
    uint outCount = ox + oy + oz;
    float3 nLocal = dist > 0. ? offLocal / dist : float3(0., 1., 0.);
    w.distance = dist;
    w.offset = rotatePairFeature(boxRot, offLocal);
    w.outward = rotatePairFeature(boxRot, nLocal);
    if (outCount == 1u) {
        uint axis = ox != 0u ? 0u : (oy != 0u ? 1u : 2u);
        w.feature = 2u * axis + (p[axis] < 0. ? 1u : 0u);
        w.detail = 0xffffffff;
        w.turns = false;
    } else {
        uint bits = (ox != 0u ? (p.x >= 0. ? 1u : 2u) : 0u)
                  | (oy != 0u ? (p.y >= 0. ? 4u : 8u) : 0u)
                  | (oz != 0u ? (p.z >= 0. ? 16u : 32u) : 0u);
        w.feature = 6u + bits;
        w.detail = outCount;
        w.turns = dist > 0.;
    }
    return w;
}

// Sphere/hull uses the closest point on the boundary, including a nearest
// exit face when x is inside the solid. Work in the hull's local frame, seed
// the upper bound with the support vertex toward x, and prune faces whose
// supporting plane already exceeds the best squared distance.
Witness hullWitness(PairPose pose, uint hullBody, uint hullShape, float3 xWorld) {
    float3 hullPos = shapeCentre(pose, hullBody, hullShape);
    float4 hullRot = shapeRotation(pose, hullBody, hullShape);
    float3 x = unrotatePairFeature(hullRot, xWorld - hullPos);
    Witness w;
    uint faces = face_count_load(hullShape);
    uint seedV = localSupportVertex(hullShape, x);
    float3 seedOff = x - local_vertex_load(seedV);
    float best = dot(seedOff, seedOff);
    float maxPlane = -3.4028234e38;
    float3 exit = float3(1,0,0);
    uint nearFace = 0;
    w.offset = seedOff; w.outward = exit; w.feature = seedV; w.detail = seedV;
    uint faceBase = face_start_load(hullShape);
    for (uint i = 0; i < faces; ++i) {
        uint face = faceBase + i;
        uint start = corner_start_load(face), size = corner_count_load(face);
        float3 n = local_normal_load(face);
        float3 v = local_vertex_load(corner_vertex_load(start));
        float plane = dot(x - v, n);
        if (plane > maxPlane) { maxPlane = plane; exit = n; nearFace = i; }
        // Back-facing faces cannot be closest exterior features; any exterior face
        // whose plane distance already exceeds the best known vertex/edge distance
        // cannot contain a closer point on its interior or boundary edges.
        if (plane <= 0. || plane * plane >= best) continue;
        float3 projected = x - plane * n;
        bool inside = true;
        for (uint j = 0; j < size; ++j) {
            uint vi = corner_vertex_load(start + j);
            uint vj = corner_vertex_load(start + (j + 1) % size);
            float3 p = local_vertex_load(vi);
            float3 edge = local_vertex_load(vj) - p;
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
        if (inside) {
            // Convexity guarantees an exterior face projection inside the face
            // is the unique global closest point on the entire polyhedron.
            w.distance = plane;
            w.offset = rotatePairFeature(hullRot, plane * n);
            w.outward = rotatePairFeature(hullRot, n);
            w.feature = i;
            w.detail = 0xffffffff;
            w.turns = false;
            return w;
        }
    }
    if (maxPlane <= 0.) {
        w.distance = maxPlane; w.offset = maxPlane * exit; w.outward = exit;
        w.feature = nearFace; w.detail = 0xffffffff;
    } else {
        w.distance = sqrt(best);
        w.outward = w.distance > 0. ? w.offset / w.distance : exit;
    }
    w.turns = w.distance > 0. && w.detail != 0xffffffff;
    w.offset = rotatePairFeature(hullRot, w.offset);
    w.outward = rotatePairFeature(hullRot, w.outward);
    return w;
}

Witness shapeWitness(PairPose pose, uint hullBody, uint hullShape, bool triangle, float3 x) {
    uint corner, far;
    float side;
    if (triangle) return triangleWitness(hullShape, x, corner, far, side);
    if (box_half_load(hullShape).x > 0.) return boxWitness(pose, hullBody, hullShape, x);
    return hullWitness(pose, hullBody, hullShape, x);
}

void processPair(float tickDuration, uint pair, Inputs inputs) {
    uint a = pair_a_load(pair), b = pair_b_load(pair);
    uint sa = pairShapeA(pair), sb = pairShapeB(pair);
    if (inputs.same_pose != 0 && sameCachedRow(pair, a, b, sa, sb)) return;
    float ra = sphere_radius_load(sa), rb = sphere_radius_load(sb);
    if (ra <= 0 && rb <= 0) return;
    PairPose pose = samplePairPose(a, b, tickDuration);
    if (inputs.same_pose != 0) {
        // Poses are identical to the cached sweep even when broad-phase rows shift.
        // Outgoing sphere_contact only supplies separation/normal/witness_kind for advance_limit.
        uint old = cachedPairKey(pair, a, b, sa, sb);
        if (old != missingPair) {
            uint oldKind = cached_kind_load(old);
            if (oldKind == 3u) {
                separation_store(pair, asfloat(cached_axes_load(old).x));
                normal_store(pair, cached_normal_load(old));
                witness_kind_store(pair, 3u);
                return;
            }
            if (oldKind == 4u) {
                float savedGap = asfloat(cached_axes_load(old).x);
                float3 savedNormal = cached_normal_load(old);
                uint dynamic = inverse_mass_load(a) > 0. ? a : b;
                float horizon = min(local_left_load(parent_load(dynamic)), pose.horizon);
                float closing = length(cross(pairSpin(pose, a), savedNormal)) * bound_radius_load(a)
                              + length(cross(pairSpin(pose, b), savedNormal)) * bound_radius_load(b)
                              - dot(pairVelocity(pose, b) - pairVelocity(pose, a), savedNormal);
                if (savedGap <= 0. || savedGap > max(0., closing) * horizon) {
                    separation_store(pair, savedGap);
                    normal_store(pair, savedNormal);
                    witness_kind_store(pair, 4u);
                    return;
                }
            }
        }
    }
    float3 normal, pa, pb;
    float gap;
    bool covered = false;
    uint feature = 0, detail = 0;
    if (ra > 0 && rb > 0) {
        float3 cA = shapeCentre(pose, a, sa), cB = shapeCentre(pose, b, sb);
        float3 delta = cB - cA;
        float distance = length(delta);
        normal = distance > 0 ? delta / distance : float3(1,0,0);
        gap = distance - (ra + rb);
        pa = cA + ra * normal;
        pb = cB - rb * normal;
        witness_kind_store(pair, 3);
    } else {
        uint ballBody = ra > 0 ? a : b, hullBody = ra > 0 ? b : a;
        uint ballShape = ra > 0 ? sa : sb, hullShape = ra > 0 ? sb : sa;
        uint faces = face_count_load(hullShape);
        if (faces == 0) return; // The fixed mesh traversal or analytic pass owns this pair.
        float radius = max(ra, rb);
        float3 centre = shapeCentre(pose, ballBody, ballShape);
        bool triangle = faces == 2 && hullBody >= inputs.mesh_body_start;
        uint dynBody = inverse_mass_load(a) > 0. ? a : b;
        float pairHorizon = min(local_left_load(parent_load(dynBody)), pose.horizon);
        if (!triangle && box_half_load(hullShape).x <= 0.) {
            // O(1) circumsphere early reject for well-separated sphere-hull pairs.
            float3 hullPos = shapeCentre(pose, hullBody, hullShape);
            float3 delta = centre - hullPos;
            float dist = length(delta);
            float boundGap = dist - (radius + bound_radius_load(hullShape));
            if (boundGap > inputs.contact_distance && dist > 0.) {
                float3 outDir = delta / dist;
                float3 n = ra > 0. ? -outDir : outDir;
                float closing = length(cross(pairSpin(pose, a), n)) * bound_radius_load(a)
                              + length(cross(pairSpin(pose, b), n)) * bound_radius_load(b)
                              - dot(pairVelocity(pose, b) - pairVelocity(pose, a), n);
                if (boundGap > inputs.contact_distance + max(0., closing) * pairHorizon) {
                    normal_store(pair, n);
                    separation_store(pair, boundGap);
                    witness_kind_store(pair, 4u);
                    if (inputs.same_pose == 0) contact_count_store(pair, 0u);
                    return;
                }
            }
            // Revalidate cached separating axis in O(log V) via support hill-climbing.
            if (inputs.same_pose == 0 && vertex_count_load(hullShape) > 0u) {
                uint old = cachedPairKey(pair, a, b, sa, sb);
                if (old != missingPair) {
                    float3 n = cached_normal_load(old);
                    if (dot(n, n) > 0.5) {
                        float3 hullDir = ra > 0. ? -n : n;
                        float3 localDir = unrotatePairFeature(shapeRotation(pose, hullBody, hullShape), hullDir);
                        float hullSupport = dot(local_vertex_load(localSupportVertex(hullShape, localDir)), localDir);
                        float cachedGap = dot(delta, hullDir) - hullSupport - radius;
                        if (cachedGap > inputs.contact_distance) {
                            float closing = length(cross(pairSpin(pose, a), n)) * bound_radius_load(a)
                                          + length(cross(pairSpin(pose, b), n)) * bound_radius_load(b)
                                          - dot(pairVelocity(pose, b) - pairVelocity(pose, a), n);
                            if (cachedGap > inputs.contact_distance + max(0., closing) * pairHorizon) {
                                normal_store(pair, n);
                                separation_store(pair, cachedGap);
                                witness_kind_store(pair, 4u);
                                contact_count_store(pair, 0u);
                                return;
                            }
                        }
                    }
                }
            }
        }
        Witness w;
        bool earlySeparated = false;
        if (triangle) {
            uint corner, far;
            float side;
            w = triangleWitness(hullShape, centre, corner, far, side);
            float triGap = w.distance - radius;
            if (triGap > inputs.contact_distance) {
                float3 nCand = ra > 0. ? -w.outward : w.outward;
                float closing = length(cross(pairSpin(pose, a), nCand)) * bound_radius_load(a)
                              - dot(pairVelocity(pose, b) - pairVelocity(pose, a), nCand);
                if (triGap > inputs.contact_distance + max(0., closing) * pairHorizon) {
                    earlySeparated = true;
                }
            }
            // Outside the feature's Voronoi region a triangle sharing it
            // supplies the contact. Keep this triangle's CCD distance and axis.
            if (!earlySeparated && w.turns) {
                float3 localCentre = unrotatePairFeature(rotation_load(hullShape), centre - position_load(hullShape));
                covered = shadowed(hullShape, corner, far, side, localCentre, inputs.mesh_body_start);
            }
        } else if (box_half_load(hullShape).x > 0.) {
            w = boxWitness(pose, hullBody, hullShape, centre);
        } else {
            w = hullWitness(pose, hullBody, hullShape, centre);
        }
        // The centre minus the contact point on the shape.
        float3 reach = w.offset;
        gap = w.distance - radius;
        if (!earlySeparated && !covered && w.turns && gap > 0) {
            float3 point = centre - w.offset;
            float3 ballVel = pairVelocity(pose, ballBody) + cross(pairSpin(pose, ballBody), centre - pairCentre(pose, ballBody));
            float3 path = ballVel - pairVelocity(pose, hullBody)
                        - cross(pairSpin(pose, hullBody), point - pairCentre(pose, hullBody));
            uint dynamic = inverse_mass_load(a) > 0. ? a : b;
            float horizon = local_left_load(parent_load(dynamic));
            float t = 0;
            Witness at = w;
            for (uint i = 0; i < 8; ++i) {
                float closing = -dot(at.outward, path);
                float next = t + (at.distance - radius) / closing;
                if (!(closing > 0) || !(next > t) || next > horizon) break;
                Witness ahead = shapeWitness(pose, hullBody, hullShape, triangle, centre + path * next);
                // Rounding can land the last step a hair inside the touch.
                if (!(ahead.distance >= radius * (1 - 1e-5))) break;
                if (dot(ahead.outward, path) > 0.) {
                    float before = dot(at.offset, path);
                    float after = dot(ahead.offset, path);
                    float nearTime = lerp(t, next, -before / (after - before));
                    Witness near = shapeWitness(pose, hullBody, hullShape, triangle, centre + path * nearTime);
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
    if (inputs.same_pose != 0) return;
    if (covered) {
        contact_count_store(pair, 0);
        return;
    }
    if (gap > inputs.contact_distance) {
        uint dynamic = inverse_mass_load(a) > 0. ? a : b;
        float horizon = min(local_left_load(parent_load(dynamic)), pose.horizon);
        float closing = length(cross(pairSpin(pose, a), normal)) * bound_radius_load(a)
                      + length(cross(pairSpin(pose, b), normal)) * bound_radius_load(b)
                      - dot(pairVelocity(pose, b) - pairVelocity(pose, a), normal);
        if (gap > inputs.contact_distance + max(0., closing) * horizon) {
            contact_count_store(pair, 0);
            return;
        }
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
    if (inputs.skip_if_unmodified != 0 && bounds_grew_load(0) == 0) return;
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    for (uint pair = ctx.id.x; pair < count; pair += inputs.pair_lanes)
        processPair(ctx.dt, pair, inputs);
}
