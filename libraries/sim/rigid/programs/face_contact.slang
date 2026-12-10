// One lane clips an incident face against the reference face side planes.
// Each input polygon edge contributes at most one additional vertex across
// the clipping of a convex polygon. Two scratch rows per lane allow a pass
// to read the previous polygon while writing the next.
struct Inputs { uint pair_capacity; uint pair_lanes; float contact_distance; };

uint corner(uint face, uint index) {
    return corner_vertex_load(corner_start_load(face) + index);
}

// Fast register-only Sutherland-Hodgman clipper for convex polygons whose
// clipped vertex count is bounded by 8 (covers all triangles, quads, and boxes).
bool clipFaceReg(PairPose pose, uint pair, uint refBody, uint refShape, uint incBody, uint incShape,
                 uint reference, uint incident, bool reversed, float3 n, float3 origin,
                 float reach, float contactDistance) {
    uint size = corner_count_load(incident);
    uint sides = corner_count_load(reference);
    float3 poly[8];
    float3 nextPoly[8];
    uint edges[8];
    uint nextEdges[8];
    uint incStart = corner_start_load(incident);
    uint refStart = corner_start_load(reference);
    for (uint j = 0; j < size; ++j) {
        poly[j] = shapeVertex(pose, incBody, incShape, corner_vertex_load(incStart + j));
        uint previous = (j + size - 1) % size;
        edges[j] = 2 * (incStart + previous);
    }
    for (uint side = 0; side < sides && size > 0; ++side) {
        float3 p = shapeVertex(pose, refBody, refShape, corner_vertex_load(refStart + side));
        float3 q = shapeVertex(pose, refBody, refShape, corner_vertex_load(refStart + (side + 1) % sides));
        float3 inward = cross(n, q - p);
        uint boundary = 2 * (refStart + side) + 1;
        uint written = 0;
        float3 a = poly[size - 1];
        float da = dot(inward, a - p);
        for (uint j = 0; j < size; ++j) {
            float3 b = poly[j];
            float db = dot(inward, b - p);
            uint edge = edges[j];
            if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
                if (written < 8) {
                    nextPoly[written] = lerp(a, b, da / (da - db));
                    nextEdges[written++] = da < 0 ? boundary : edge;
                }
            }
            if (db >= 0) {
                if (written < 8) {
                    nextPoly[written] = b;
                    nextEdges[written++] = da < 0 && db == 0 ? boundary : edge;
                }
            }
            a = b;
            da = db;
        }
        for (uint j = 0; j < written; ++j) {
            poly[j] = nextPoly[j];
            edges[j] = nextEdges[j];
        }
        size = written;
    }

    float3 chosen[4] = { origin, origin, origin, origin };
    uint live = 0;
    for (uint slot = 0; slot < 4; ++slot) {
        float best = -1;
        uint selected = 0;
        for (uint j = 0; j < size; ++j) {
            float3 p = poly[j];
            float depth = dot(n, origin - p);
            if (depth < -reach) continue;
            float score = depth + reach;
            if (slot > 0) {
                score = 3.4028234e38;
                for (uint k = 0; k < slot; ++k) {
                    float3 delta = cross(n, p - chosen[k]);
                    score = min(score, dot(delta, delta));
                }
                float mergeDistance = 0.25 * contactDistance;
                if (score <= mergeDistance * mergeDistance) continue;
            }
            if (score > best) { best = score; selected = j; }
        }
        if (best < 0) break;
        float3 inc = poly[selected];
        float3 ref = inc + n * dot(n, origin - inc);
        uint outIndex = 4 * pair + slot;
        anchor_a_store(outIndex, reversed ? inc : ref);
        anchor_b_store(outIndex, reversed ? ref : inc);
        uint first = edges[selected];
        uint second = edges[(selected + 1) % size];
        feature_in_store(outIndex, first);
        feature_out_store(outIndex, second);
        chosen[slot] = inc;
        ++live;
    }
    contact_count_store(pair, live);
    return live != 0;
}

// An overflow is handled by the arena retry. Otherwise success means at
// least one pair of surface anchors survived both clipping and the shell.
bool clipFace(PairPose pose, uint pair, uint lane, uint stride, uint refBody, uint refShape, uint incBody, uint incShape,
              uint reference, uint incident, bool reversed, float3 n, float3 origin,
              float reach, float contactDistance) {
    uint size = corner_count_load(incident);
    uint sides = corner_count_load(reference);
    if (size + sides <= 8u) {
        return clipFaceReg(pose, pair, refBody, refShape, incBody, incShape, reference, incident, reversed, n, origin, reach, contactDistance);
    }
    if (size + sides > stride) {
        clip_required_store(pair, size + sides);
        return true;
    }
    uint row = (2 * lane) * stride;
    uint next = row + stride;
    for (uint j = 0; j < size; ++j) {
        clip_point_store(row + j, shapeVertex(pose, incBody, incShape, corner(incident, j)));
        // Encode incident and reference half-edges in disjoint ranges.
        uint previous = (j + size - 1) % size;
        clip_edge_store(row + j, 2 * (corner_start_load(incident) + previous));
    }
    for (uint side = 0; side < sides && size > 0; ++side) {
        float3 p = shapeVertex(pose, refBody, refShape, corner(reference, side));
        float3 q = shapeVertex(pose, refBody, refShape, corner(reference, (side + 1) % sides));
        float3 inward = cross(n, q - p);
        uint written = 0;
        float3 a = clip_point_load(row + size - 1);
        float da = dot(inward, a - p);
        for (uint j = 0; j < size; ++j) {
            float3 b = clip_point_load(row + j);
            float db = dot(inward, b - p);
            uint edge = clip_edge_load(row + j);
            uint boundary = 2 * (corner_start_load(reference) + side) + 1;
            if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
                if (written == stride) { clip_required_store(pair, written + 1); return true; }
                clip_point_store(next + written, lerp(a, b, da / (da - db)));
                clip_edge_store(next + written++, da < 0 ? boundary : edge);
            }
            if (db >= 0) {
                if (written == stride) { clip_required_store(pair, written + 1); return true; }
                clip_point_store(next + written, b);
                clip_edge_store(next + written++, da < 0 && db == 0 ? boundary : edge);
            }
            a = b;
            da = db;
        }
        uint old = row; row = next; next = old;
        size = written;
    }

    // Keep the deepest point and spread the remaining anchors in the
    // tangent plane. Vertex order breaks equal-score ties.
    float3 chosen[4] = { origin, origin, origin, origin };
    uint live = 0;
    for (uint slot = 0; slot < 4; ++slot) {
        float best = -1;
        uint selected = 0;
        for (uint j = 0; j < size; ++j) {
            float3 p = clip_point_load(row + j);
            float depth = dot(n, origin - p);
            if (depth < -reach) continue;
            float score = depth + reach;
            if (slot > 0) {
                score = 3.4028234e38;
                for (uint k = 0; k < slot; ++k) {
                    float3 delta = cross(n, p - chosen[k]);
                    score = min(score, dot(delta, delta));
                }
                // A shared edge can clip to the same material point with a
                // few ulps of separation. It supplies one support constraint.
                float mergeDistance = 0.25 * contactDistance;
                if (score <= mergeDistance * mergeDistance) continue;
            }
            if (score > best) { best = score; selected = j; }
        }
        if (best < 0) break;
        float3 inc = clip_point_load(row + selected);
        float3 ref = inc + n * dot(n, origin - inc);
        uint outIndex = 4 * pair + slot;
        anchor_a_store(outIndex, reversed ? inc : ref);
        anchor_b_store(outIndex, reversed ? ref : inc);
        uint first = clip_edge_load(row + selected);
        uint second = clip_edge_load(row + (selected + 1) % size);
        feature_in_store(outIndex, first);
        feature_out_store(outIndex, second);
        chosen[slot] = inc;
        ++live;
    }
    contact_count_store(pair, live);
    return live != 0;
}

// Analytic box-box face clipping in the reference box's local frame (adapted
// from Bullet's btBoxBoxDetector / ODE dBoxBox2, zlib license). Clips the 4-vertex
// incident quad against the 4 axis-aligned reference rectangle bounds entirely in
// registers without touching global clip scratch buffers.
void clipBoxBox(PairPose pose, uint pair, uint refBody, uint refShape, uint incBody, uint incShape, uint refFace,
                bool reversed, float gap, float contactDistance) {
    float3 hRef = box_half_load(refShape), hInc = box_half_load(incShape);
    float3 refPos = shapeCentre(pose, refBody, refShape), incPos = shapeCentre(pose, incBody, incShape);
    Basis Rref = basisFromQuat(shapeRotation(pose, refBody, refShape));
    Basis Rinc = basisFromQuat(shapeRotation(pose, incBody, incShape));

    uint refAxis = refFace >> 1u;
    float refSign = (refFace & 1u) == 0u ? 1. : -1.;
    uint uAxis = (refAxis + 1u) % 3u;
    uint vAxis = (refAxis + 2u) % 3u;
    float uExt = hRef[uAxis], vExt = hRef[vAxis], wPlane = refSign * hRef[refAxis];

    // Express incident box centre and axes in reference box local frame.
    float3 tInc = basisMulT(Rref, incPos - refPos);
    float3 bCols[3] = {
        basisMulT(Rref, Rinc.x),
        basisMulT(Rref, Rinc.y),
        basisMulT(Rref, Rinc.z)
    };

    // Most anti-aligned incident face normal relative to refSign * e_{refAxis}.
    uint incAxis = 0u;
    float bestAbs = abs(bCols[0][refAxis]);
    if (abs(bCols[1][refAxis]) > bestAbs) { bestAbs = abs(bCols[1][refAxis]); incAxis = 1u; }
    if (abs(bCols[2][refAxis]) > bestAbs) { incAxis = 2u; }
    float incSign = (refSign * bCols[incAxis][refAxis]) > 0. ? -1. : 1.;
    uint incFace = 2u * incAxis + (incSign < 0. ? 1u : 0u);

    uint ia = (incAxis + 1u) % 3u, ib = (incAxis + 2u) % 3u;
    float3 fc = tInc + (incSign * hInc[incAxis]) * bCols[incAxis];
    float3 du = hInc[ia] * bCols[ia], dv = hInc[ib] * bCols[ib];

    float3 poly[8];
    float3 nextPoly[8];
    uint edges[8];
    uint nextEdges[8];
    poly[0] = fc - du - dv;
    poly[1] = fc + du - dv;
    poly[2] = fc + du + dv;
    poly[3] = fc - du + dv;
    for (uint j = 0u; j < 4u; ++j) edges[j] = 2u * (4u * incFace + j);
    uint size = 4u;

    // Sutherland-Hodgman against the 4 axis-aligned rectangle bounds in registers.
    for (uint side = 0u; side < 4u && size > 0u; ++side) {
        uint axis = side < 2u ? uAxis : vAxis;
        float sgn = (side & 1u) == 0u ? 1. : -1.;
        float ext = side < 2u ? uExt : vExt;
        uint boundary = 2u * (4u * refFace + side) + 1u;
        uint written = 0u;
        float3 a = poly[size - 1u];
        float da = sgn * a[axis] + ext;
        for (uint j = 0u; j < size; ++j) {
            float3 b = poly[j];
            float db = sgn * b[axis] + ext;
            uint edge = edges[j];
            if ((da < 0. && db > 0.) || (da > 0. && db < 0.)) {
                if (written < 8u) {
                    nextPoly[written] = lerp(a, b, da / (da - db));
                    nextEdges[written++] = da < 0. ? boundary : edge;
                }
            }
            if (db >= 0.) {
                if (written < 8u) {
                    nextPoly[written] = b;
                    nextEdges[written++] = da < 0. && db == 0. ? boundary : edge;
                }
            }
            a = b;
            da = db;
        }
        for (uint j = 0u; j < written; ++j) {
            poly[j] = nextPoly[j];
            edges[j] = nextEdges[j];
        }
        size = written;
    }

    float reach = contactDistance + max(0., gap);
    float3 chosen[4];
    uint live = 0u;
    for (uint slot = 0u; slot < 4u; ++slot) {
        float best = -1.;
        uint selected = 0u;
        for (uint j = 0u; j < size; ++j) {
            float3 p = poly[j];
            float depth = refSign * (wPlane - p[refAxis]);
            if (depth < -reach) continue;
            float score = depth + reach;
            if (slot > 0u) {
                score = 3.4028234e38;
                for (uint k = 0u; k < slot; ++k) {
                    float duP = p[uAxis] - chosen[k][uAxis];
                    float dvP = p[vAxis] - chosen[k][vAxis];
                    score = min(score, duP * duP + dvP * dvP);
                }
                float mergeDistance = 0.25 * contactDistance;
                if (score <= mergeDistance * mergeDistance) continue;
            }
            if (score > best) { best = score; selected = j; }
        }
        if (best < 0.) break;
        float3 incLocal = poly[selected];
        float3 refLocal = incLocal;
        refLocal[refAxis] = wPlane;
        float3 incWorld = refPos + basisMul(Rref, incLocal);
        float3 refWorld = refPos + basisMul(Rref, refLocal);
        uint outIndex = 4u * pair + slot;
        anchor_a_store(outIndex, reversed ? incWorld : refWorld);
        anchor_b_store(outIndex, reversed ? refWorld : incWorld);
        feature_in_store(outIndex, edges[selected]);
        feature_out_store(outIndex, edges[(selected + 1u) % size]);
        chosen[slot] = incLocal;
        ++live;
    }
    contact_count_store(pair, live);
}

void processPair(float tickDuration, uint pair, uint lane, Inputs inputs) {
    PairPose pose = samplePairPose(pair_a_load(pair), pair_b_load(pair), tickDuration);
    uint kind = witness_kind_load(pair);
    // A revalidated separating axis has no features to clip. Pair rows may
    // still contain the previous sweep's constraint count.
    if (kind == separatedAxis) contact_count_store(pair, 0);
    if (kind > 1) return;
    uint stride = capacities_load(1);
    contact_count_store(pair, 0);
    clip_required_store(pair, 0);
    float gap = separation_load(pair);
    bool reversed = kind == 1;
    uint refBody = reversed ? pair_b_load(pair) : pair_a_load(pair);
    uint incBody = reversed ? pair_a_load(pair) : pair_b_load(pair);
    uint refShape = reversed ? pairShapeB(pair) : pairShapeA(pair);
    uint incShape = reversed ? pairShapeA(pair) : pairShapeB(pair);
    if (box_half_load(refShape).x > 0. && box_half_load(incShape).x > 0.) {
        clipBoxBox(pose, pair, refBody, refShape, incBody, incShape, feature_a_load(pair), reversed, gap, inputs.contact_distance);
        return;
    }
    uint reference = face_start_load(refShape) + feature_a_load(pair);
    float3 n = shapeFaceNormal(pose, refBody, refShape, reference);
    uint incident = face_start_load(incShape);
    // An irregular hull's most opposed normal may belong to a face
    // behind its supporting vertex. Clip a face that contains the support.
    float alignment = 2.;
    float lowest = 3.4028234e38;
    float3 origin = shapeVertex(pose, refBody, refShape, corner(reference, 0));
    float3 incPos = shapeCentre(pose, incBody, incShape);
    float4 incRot = shapeRotation(pose, incBody, incShape);
    float3 nInInc = unrotatePairFeature(incRot, n);
    float originInInc = dot(n, origin - incPos);
    uint incFaces = face_count_load(incShape);
    uint incFaceBase = face_start_load(incShape);
    if (box_half_load(incShape).x > 0.) {
        // Canonical box faces 0..5 = +X,-X,+Y,-Y,+Z,-Z: pick most opposed face in O(1).
        uint incAxis = 0u;
        float bestAbs = abs(nInInc.x);
        if (abs(nInInc.y) > bestAbs) { bestAbs = abs(nInInc.y); incAxis = 1u; }
        if (abs(nInInc.z) > bestAbs) { incAxis = 2u; }
        incident = incFaceBase + 2u * incAxis + (nInInc[incAxis] > 0. ? 1u : 0u);
    } else {
        for (uint i = 0; i < incFaces; ++i) {
            uint f = incFaceBase + i;
            float score = dot(nInInc, local_normal_load(f));
            // On a closed convex hull (face_count > 2), only faces opposing n can be
            // the incident contact face; skip front-facing faces without scanning corners.
            if (incFaces > 2u && score >= 0.) continue;
            float height = 3.4028234e38;
            uint cStart = corner_start_load(f), cCount = corner_count_load(f);
            for (uint j = 0; j < cCount; ++j)
                height = min(height, dot(nInInc, local_vertex_load(corner_vertex_load(cStart + j))) - originInInc);
            if (height < lowest || (height == lowest && score < alignment)) {
                lowest = height;
                alignment = score;
                incident = f;
            }
        }
    }
    float reach = inputs.contact_distance + max(0.,gap);
    if (clipFace(pose, pair,lane,stride,refBody,refShape,incBody,incShape,reference,incident,reversed,n,origin,reach,inputs.contact_distance) ||
        gap > inputs.contact_distance) return;

    // The extreme vertex can project outside this finite reference polygon.
    // Near the contact shell, search incident-side faces that actually overlap
    // its prism. Canonical face order breaks ties for a replacement patch.
    for (uint i = 0; i < face_count_load(incShape); ++i) {
        uint f = face_start_load(incShape) + i;
        if (f == incident || dot(nInInc, local_normal_load(f)) >= 0.) continue;
        bool withinShell = false;
        uint cStart = corner_start_load(f), cCount = corner_count_load(f);
        for (uint j = 0; j < cCount; ++j)
            withinShell |= dot(nInInc, local_vertex_load(corner_vertex_load(cStart + j))) - originInInc <= reach;
        if (withinShell && clipFace(pose, pair,lane,stride,refBody,refShape,incBody,incShape,reference,f,reversed,n,origin,reach,inputs.contact_distance))
            return;
    }
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    for (uint pair = ctx.id.x; pair < count; pair += inputs.pair_lanes)
        processPair(ctx.dt, pair, ctx.id.x, inputs);
}
