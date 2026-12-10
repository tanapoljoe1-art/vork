// Phase 1 of convex narrow phase: 1 lane per pair, zero barriers and zero
// workgroup shared memory. Resolves cached separating/contact witnesses,
// analytic box-box SAT (adapted from Bullet's btBoxBoxDetector / ODE dBoxBox2,
// zlib license), and circumsphere + Distance-GJK for general polyhedra; queues
// only surviving contacting or triangle hull pairs to sat_queue for Phase 2
// (convex_axes_sat.slang, 64 lanes per queued pair).
struct Inputs { uint pair_capacity; uint pair_lanes; float contact_distance; uint same_pose; uint axis_lanes; uint skip_if_unmodified = 0; uint phase = 0; uint mesh_body_start = 0xffffffff; };

struct Witness {
    float gap;
    float3 axis; // canonical A toward B
    uint kind;   // 0: face A, 1: face B, 2: crossed edges
    uint first;
    uint second;
};

float support(PairPose pose, uint body, uint shape, float3 axis, float3 origin) {
    float3 centre = shapeCentre(pose, body, shape);
    float3 localAxis = unrotatePairFeature(shapeRotation(pose, body, shape), axis);
    return dot(centre - origin, axis) + localSupportDot(shape, localAxis);
}

// Analytic Box-Box SAT (adapted from Bullet's btBoxBoxDetector / ODE dBoxBox2,
// zlib license): 3 A faces + 3 B faces + 9 edge cross products in Box A's frame.
void boxBoxWitness(PairPose pose, uint pair, uint a, uint sa, uint b, uint sb, float dt, Inputs inputs) {
    float3 hA = box_half_load(sa), hB = box_half_load(sb);
    float3 cA = shapeCentre(pose, a, sa), cB = shapeCentre(pose, b, sb);
    Basis A = basisFromQuat(shapeRotation(pose, a, sa));
    Basis B = basisFromQuat(shapeRotation(pose, b, sb));
    float3 t = basisMulT(A, cB - cA);
    float3 r0 = basisMulT(A, B.x);
    float3 r1 = basisMulT(A, B.y);
    float3 r2 = basisMulT(A, B.z);
    float3 row0 = float3(r0.x, r1.x, r2.x);
    float3 row1 = float3(r0.y, r1.y, r2.y);
    float3 row2 = float3(r0.z, r1.z, r2.z);

    // 3 face axes of A.
    Witness firstFace;
    {
        float g0 = abs(t.x) - (hA.x + dot(abs(row0), hB));
        float g1 = abs(t.y) - (hA.y + dot(abs(row1), hB));
        float g2 = abs(t.z) - (hA.z + dot(abs(row2), hB));
        float s0 = t.x >= 0. ? 1. : -1.;
        firstFace.gap = g0; firstFace.axis = s0 * A.x; firstFace.kind = 0u;
        firstFace.first = s0 < 0. ? 1u : 0u; firstFace.second = 0u;
        if (g1 > firstFace.gap) {
            float s1 = t.y >= 0. ? 1. : -1.;
            firstFace.gap = g1; firstFace.axis = s1 * A.y; firstFace.first = s1 < 0. ? 3u : 2u;
        }
        if (g2 > firstFace.gap) {
            float s2 = t.z >= 0. ? 1. : -1.;
            firstFace.gap = g2; firstFace.axis = s2 * A.z; firstFace.first = s2 < 0. ? 5u : 4u;
        }
    }

    // 3 face axes of B.
    Witness secondFace;
    {
        float3 tB = float3(dot(t, r0), dot(t, r1), dot(t, r2));
        float g0 = abs(tB.x) - (dot(abs(r0), hA) + hB.x);
        float g1 = abs(tB.y) - (dot(abs(r1), hA) + hB.y);
        float g2 = abs(tB.z) - (dot(abs(r2), hA) + hB.z);
        float s0 = tB.x >= 0. ? 1. : -1.;
        secondFace.gap = g0; secondFace.axis = s0 * B.x; secondFace.kind = 1u;
        secondFace.first = s0 > 0. ? 1u : 0u; secondFace.second = 0u;
        if (g1 > secondFace.gap) {
            float s1 = tB.y >= 0. ? 1. : -1.;
            secondFace.gap = g1; secondFace.axis = s1 * B.y; secondFace.first = s1 > 0. ? 3u : 2u;
        }
        if (g2 > secondFace.gap) {
            float s2 = tB.z >= 0. ? 1. : -1.;
            secondFace.gap = g2; secondFace.axis = s2 * B.z; secondFace.first = s2 > 0. ? 5u : 4u;
        }
    }

    Witness bestFace = secondFace.gap > firstFace.gap ? secondFace : firstFace;

    // Fast CCD exit if a face axis already certifies the full remaining interval.
    if (bestFace.gap > inputs.contact_distance) {
        float horizon = pairRemainingHorizon(pose, a, b, dt);
        float closing = length(cross(pairSpin(pose, a), bestFace.axis)) * bound_radius_load(a)
                      + length(cross(pairSpin(pose, b), bestFace.axis)) * bound_radius_load(b)
                      - dot(pairVelocity(pose, b) - pairVelocity(pose, a), bestFace.axis);
        if (bestFace.gap > inputs.contact_distance + max(0., closing) * horizon) {
            separation_store(pair, bestFace.gap);
            normal_store(pair, bestFace.axis);
            witness_kind_store(pair, separatedAxis);
            feature_a_store(pair, 0u);
            feature_b_store(pair, 0u);
            return;
        }
    }

    // 9 edge-edge cross products A_i x B_j in Box A's local frame.
    float bestEdgeGap = -3.4028234e38;
    float3 bestEdgeLocal = float3(1., 0., 0.);
    float3 bestEdgeInB = float3(1., 0., 0.);
    uint bestI = 0u, bestJ = 0u;
    float3 rCols[3] = { r0, r1, r2 };
    for (uint i = 0u; i < 3u; ++i) {
        for (uint j = 0u; j < 3u; ++j) {
            float3 rj = rCols[j];
            float3 ax = i == 0u ? float3(0., -rj.z, rj.y)
                      : (i == 1u ? float3(rj.z, 0., -rj.x)
                                 : float3(-rj.y, rj.x, 0.));
            float len2 = dot(ax, ax);
            if (len2 <= 1e-10) continue;
            ax *= rsqrt(len2);
            float projT = dot(t, ax);
            if (projT < 0.) { ax = -ax; projT = -projT; }
            float rA = dot(hA, abs(ax));
            float3 axB = float3(dot(ax, r0), dot(ax, r1), dot(ax, r2));
            float rB = dot(hB, abs(axB));
            float gap = projT - (rA + rB);
            if (gap > bestEdgeGap) {
                bestEdgeGap = gap;
                bestEdgeLocal = ax;
                bestEdgeInB = axB;
                bestI = i;
                bestJ = j;
            }
        }
    }

    Witness best = bestFace;
    if (bestEdgeGap > best.gap) {
        best.gap = bestEdgeGap;
        best.axis = basisMul(A, bestEdgeLocal);
        best.kind = 2u;
        best.first = canonicalBoxEdge(bestI, bestEdgeLocal);
        best.second = canonicalBoxEdge(bestJ, -bestEdgeInB);
    }

    if (best.gap <= inputs.contact_distance) {
        float tolerance = 0.5 * inputs.contact_distance;
        if (best.gap - firstFace.gap < tolerance) best = firstFace;
        else if (best.gap - bestFace.gap < tolerance) best = bestFace;
    } else {
        float horizon = pairRemainingHorizon(pose, a, b, dt);
        float closing = length(cross(pairSpin(pose, a), best.axis)) * bound_radius_load(a)
                      + length(cross(pairSpin(pose, b), best.axis)) * bound_radius_load(b)
                      - dot(pairVelocity(pose, b) - pairVelocity(pose, a), best.axis);
        if (best.gap > inputs.contact_distance + max(0., closing) * horizon) {
            separation_store(pair, best.gap);
            normal_store(pair, best.axis);
            witness_kind_store(pair, separatedAxis);
            feature_a_store(pair, 0u);
            feature_b_store(pair, 0u);
            return;
        }
    }

    separation_store(pair, best.gap);
    normal_store(pair, best.axis);
    witness_kind_store(pair, best.kind);
    feature_a_store(pair, best.first);
    feature_b_store(pair, best.second);
}

// Direct 1-lane analytic Box vs Fixed Triangle SAT with Bullet-style Voronoi
// internal-edge normal clamping (adapted from Akenine-Moller / Bullet Physics
// btInternalEdgeUtility, zlib license). Resolves 100% of box-triangle pairs in
// Phase 1 with zero groupshared memory, zero barriers, and zero sat_queue traffic.
void boxTriangleWitness(PairPose pose, uint pair, uint a, uint sa, uint b, uint sb, float dt, Inputs inputs) {
    float3 hA = box_half_load(sa);
    Basis A = basisFromQuat(shapeRotation(pose, a, sa));
    Basis B = basisFromQuat(shapeRotation(pose, b, sb));
    float3 tAB = basisMulT(A, shapeCentre(pose, b, sb) - shapeCentre(pose, a, sa));
    Basis R_AB;
    R_AB.x = basisMulT(A, B.x);
    R_AB.y = basisMulT(A, B.y);
    R_AB.z = basisMulT(A, B.z);

    uint vStart = vertex_start_load(sb);
    float3 v0 = tAB + basisMul(R_AB, local_vertex_load(vStart));
    float3 v1 = tAB + basisMul(R_AB, local_vertex_load(vStart + 1u));
    float3 v2 = tAB + basisMul(R_AB, local_vertex_load(vStart + 2u));
    float3 nTri = basisMul(R_AB, local_normal_load(face_start_load(sb)));

    float horizon = pairRemainingHorizon(pose, a, b, dt);
    float3 velA = pairVelocity(pose, a);
    float3 spinA = pairSpin(pose, a);
    float radA = bound_radius_load(a);

    // 1. Triangle face plane (both sides +nTri and -nTri).
    float dPlane = dot(v0, nTri);
    float rBoxTri = dot(hA, abs(nTri));
    float gapPos = -dPlane - rBoxTri;
    float gapNeg = dPlane - rBoxTri;
    float side = gapPos >= gapNeg ? 1.0 : -1.0;
    Witness triFace;
    triFace.gap = max(gapPos, gapNeg);
    triFace.axis = basisMul(A, -side * nTri); // canonical A -> B
    triFace.kind = 1u;
    triFace.first = side > 0.0 ? 0u : 1u;
    triFace.second = 0u;

    if (triFace.gap > inputs.contact_distance) {
        float closing = length(cross(spinA, triFace.axis)) * radA + dot(velA, triFace.axis);
        if (triFace.gap > inputs.contact_distance + max(0., closing) * horizon) {
            separation_store(pair, triFace.gap);
            normal_store(pair, triFace.axis);
            witness_kind_store(pair, separatedAxis);
            feature_a_store(pair, 0u);
            feature_b_store(pair, 0u);
            return;
        }
    }

    // 2. Box A's 3 local axes X, Y, Z.
    float3 triMin = min(v0, min(v1, v2));
    float3 triMax = max(v0, max(v1, v2));
    Witness boxFace;
    {
        float g0p = triMin.x - hA.x, g0n = -triMax.x - hA.x;
        bool p0 = g0p >= g0n;
        boxFace.gap = p0 ? g0p : g0n;
        boxFace.axis = p0 ? A.x : -A.x;
        boxFace.kind = 0u;
        boxFace.first = p0 ? 0u : 1u;
        boxFace.second = 0u;

        float g1p = triMin.y - hA.y, g1n = -triMax.y - hA.y;
        bool p1 = g1p >= g1n;
        float g1 = p1 ? g1p : g1n;
        if (g1 > boxFace.gap) {
            boxFace.gap = g1;
            boxFace.axis = p1 ? A.y : -A.y;
            boxFace.first = p1 ? 2u : 3u;
        }

        float g2p = triMin.z - hA.z, g2n = -triMax.z - hA.z;
        bool p2 = g2p >= g2n;
        float g2 = p2 ? g2p : g2n;
        if (g2 > boxFace.gap) {
            boxFace.gap = g2;
            boxFace.axis = p2 ? A.z : -A.z;
            boxFace.first = p2 ? 4u : 5u;
        }
    }

    if (boxFace.gap > inputs.contact_distance) {
        float closing = length(cross(spinA, boxFace.axis)) * radA + dot(velA, boxFace.axis);
        if (boxFace.gap > inputs.contact_distance + max(0., closing) * horizon) {
            separation_store(pair, boxFace.gap);
            normal_store(pair, boxFace.axis);
            witness_kind_store(pair, separatedAxis);
            feature_a_store(pair, 0u);
            feature_b_store(pair, 0u);
            return;
        }
    }

    // 3. 9 crossed-edge axes A_i x e_j in Box A's local frame.
    float3 edges[3] = { v1 - v0, v2 - v1, v0 - v2 };
    float bestEdgeGap = -3.4028234e38;
    float3 bestEdgeLocal = float3(1., 0., 0.);
    uint bestEa = 0u, bestEb = 0u;
    for (uint j = 0u; j < 3u; ++j) {
        float3 e = edges[j];
        float eLen = length(e);
        if (eLen <= 1e-12) continue;
        float tolE = 1e-6 * eLen;
        // Map (v0->v1, v1->v2, v2->v0) to hull::features sorted edge indices (0:[0,1], 1:[0,2], 2:[1,2]).
        uint triEdgeIdx = j == 0u ? 0u : (j == 1u ? 2u : 1u);
        for (uint i = 0u; i < 3u; ++i) {
            float3 ax = i == 0u ? float3(0., -e.z, e.y)
                      : (i == 1u ? float3(e.z, 0., -e.x)
                                 : float3(-e.y, e.x, 0.));
            float len2 = dot(ax, ax);
            if (len2 <= 1e-14) continue;
            ax *= rsqrt(len2);
            float rBox = dot(hA, abs(ax));
            float p0 = dot(v0, ax), p1 = dot(v1, ax), p2 = dot(v2, ax);
            float pEdge = j == 0u ? p0 : (j == 1u ? p1 : p2);
            float pOpp = j == 0u ? p2 : (j == 1u ? p0 : p1);
            if (pEdge <= pOpp + tolE) {
                float gap = pEdge - rBox;
                if (gap > bestEdgeGap) {
                    bestEdgeGap = gap;
                    bestEdgeLocal = ax;
                    bestEa = canonicalBoxEdge(i, ax);
                    bestEb = triEdgeIdx;
                }
            } else if (pEdge >= pOpp - tolE) {
                float gap = -pEdge - rBox;
                if (gap > bestEdgeGap) {
                    bestEdgeGap = gap;
                    bestEdgeLocal = -ax;
                    bestEa = canonicalBoxEdge(i, -ax);
                    bestEb = triEdgeIdx;
                }
            }
        }
    }

    Witness bestFace = triFace.gap >= boxFace.gap ? triFace : boxFace;
    Witness best = bestFace;
    if (bestEdgeGap > best.gap) {
        best.gap = bestEdgeGap;
        best.axis = basisMul(A, bestEdgeLocal);
        best.kind = 2u;
        best.first = bestEa;
        best.second = bestEb;
    }

    if (best.gap > inputs.contact_distance) {
        float closing = length(cross(spinA, best.axis)) * radA + dot(velA, best.axis);
        if (best.gap > inputs.contact_distance + max(0., closing) * horizon) {
            separation_store(pair, best.gap);
            normal_store(pair, best.axis);
            witness_kind_store(pair, separatedAxis);
            feature_a_store(pair, 0u);
            feature_b_store(pair, 0u);
            return;
        }
    } else {
        float tol = 0.5 * inputs.contact_distance;
        if (best.gap - triFace.gap < tol) best = triFace;
        else if (best.gap - boxFace.gap < tol) best = boxFace;

        // Internal-edge Voronoi normal clamping against ghost seam/concave-edge normals.
        if (best.kind != 1u && b >= inputs.mesh_body_start) {
            uint triIdx = b - inputs.mesh_body_start;
            if (triIdx < mesh_edge_info_count) {
                float4 edgeInfo = mesh_edge_info_load(triIdx);
                float3 nOutLocal = -basisMulT(A, best.axis);
                if (violatesInternalEdge(v0, v1, v2, nTri, nOutLocal, side, edgeInfo)) {
                    float inrad = inradius_load(a);
                    if (triFace.gap >= best.gap - 0.04 * inrad
                        && triFace.gap > -0.04 * inrad
                        && triFace.gap <= inputs.contact_distance) {
                        best = triFace;
                    } else if (best.gap > 0.0) {
                        best.kind = separatedAxis;
                        best.first = 0u;
                        best.second = 0u;
                    }
                }
            }
        }
    }

    separation_store(pair, best.gap);
    normal_store(pair, best.axis);
    witness_kind_store(pair, best.kind);
    feature_a_store(pair, best.first);
    feature_b_store(pair, best.second);
}

// Exact Ericson closest point on triangle (a, b, c) to the origin.
void closestTriangleToOrigin(float3 a, float3 b, float3 c,
                             out float3 q, out float3 outS[3], out uint outCount) {
    outS[0] = a; outS[1] = b; outS[2] = c;
    float3 ab = b - a, ac = c - a;
    float d1 = -dot(ab, a), d2 = -dot(ac, a);
    if (d1 <= 0. && d2 <= 0.) { outS[0] = a; outCount = 1u; q = a; return; }
    float d3 = -dot(ab, b), d4 = -dot(ac, b);
    if (d3 >= 0. && d4 <= d3) { outS[0] = b; outCount = 1u; q = b; return; }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0. && d1 >= 0. && d3 <= 0.) {
        float u = d1 / (d1 - d3);
        outS[0] = a; outS[1] = b; outCount = 2u; q = a + u * ab; return;
    }
    float d5 = -dot(ab, c), d6 = -dot(ac, c);
    if (d6 >= 0. && d5 <= d6) { outS[0] = c; outCount = 1u; q = c; return; }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0. && d2 >= 0. && d6 <= 0.) {
        float w = d2 / (d2 - d6);
        outS[0] = a; outS[1] = c; outCount = 2u; q = a + w * ac; return;
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0. && (d4 - d3) >= 0. && (d5 - d6) >= 0.) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        outS[0] = b; outS[1] = c; outCount = 2u; q = b + w * (c - b); return;
    }
    float sum = va + vb + vc;
    if (sum <= 0.) { outS[0] = a; outCount = 1u; q = a; return; }
    float denom = 1. / sum;
    float u = vb * denom, w = vc * denom;
    outCount = 3u;
    q = a + ab * u + ac * w;
}

// Unified Distance-GJK in Body A's local frame on Minkowski difference D = A - B
// (supports both general convex polyhedra and fixed mesh triangles with tight
// triangle-centroid circumsphere and triangle-plane early rejects).
// Returns true if pair is certified separated outside contact_distance (and
// already stored its witness); otherwise returns false and writes upperGap.
bool gjkSearch(PairPose pose, uint pair, uint a, uint sa, uint b, uint sb, float dt, Inputs inputs,
               float3 warmAxisWorld, bool isTriB, out float upperGap) {
    upperGap = 3.4028234e38;
    float4 qA = shapeRotation(pose, a, sa), qB = shapeRotation(pose, b, sb);
    if (dot(qA, qA) == 0. || dot(qB, qB) == 0. ||
        vertex_count_load(sa) == 0u || vertex_count_load(sb) == 0u) return false;
    Basis A = basisFromQuat(qA);
    Basis B = basisFromQuat(qB);
    float3 tAB = basisMulT(A, shapeCentre(pose, b, sb) - shapeCentre(pose, a, sa));
    Basis R_AB;
    R_AB.x = basisMulT(A, B.x);
    R_AB.y = basisMulT(A, B.y);
    R_AB.z = basisMulT(A, B.z);

    float horizon = pairRemainingHorizon(pose, a, b, dt);
    float3 relVel = isTriB ? -pairVelocity(pose, a) : (pairVelocity(pose, b) - pairVelocity(pose, a));
    float3 spinA = pairSpin(pose, a);
    float3 spinB = isTriB ? float3(0.) : pairSpin(pose, b);
    float radA = bound_radius_load(sa);
    float spinRadA = bound_radius_load(a);
    float spinRadB = isTriB ? 0. : bound_radius_load(b);

    float3 tv0 = float3(0.), tv1 = float3(0.), tv2 = float3(0.);
    float3 centerB = tAB;
    float radB = bound_radius_load(sb);
    float bestCertGap = -3.4028234e38;
    float3 bestCertAxis = float3(1., 0., 0.);

    if (isTriB) {
        uint vStart = vertex_start_load(sb);
        tv0 = tAB + basisMul(R_AB, local_vertex_load(vStart));
        tv1 = tAB + basisMul(R_AB, local_vertex_load(vStart + 1u));
        tv2 = tAB + basisMul(R_AB, local_vertex_load(vStart + 2u));
        centerB = (tv0 + tv1 + tv2) * (1.0 / 3.0);
        float3 d0 = tv0 - centerB, d1 = tv1 - centerB, d2 = tv2 - centerB;
        radB = sqrt(max(dot(d0, d0), max(dot(d1, d1), dot(d2, d2))));
    }

    // O(1) circumsphere early reject before touching hull vertices.
    float cDist2 = dot(centerB, centerB);
    float sumRad = radA + radB;
    float thresh = sumRad + inputs.contact_distance;
    if (cDist2 > thresh * thresh) {
        float cDist = sqrt(cDist2);
        float boundGap = cDist - sumRad;
        float3 worldAxis = basisMul(A, centerB / cDist);
        float closing = length(cross(spinA, worldAxis)) * spinRadA
                      + length(cross(spinB, worldAxis)) * spinRadB
                      - dot(relVel, worldAxis);
        if (boundGap > inputs.contact_distance + max(0., closing) * horizon) {
            separation_store(pair, boundGap);
            normal_store(pair, worldAxis);
            witness_kind_store(pair, separatedAxis);
            feature_a_store(pair, 0u);
            feature_b_store(pair, 0u);
            return true;
        }
    }

    // For fixed mesh triangles, also test the triangle's own plane in O(1) before GJK.
    if (isTriB) {
        float3 nTri = basisMul(R_AB, local_normal_load(face_start_load(sb)));
        float gapPos = dot(tv0, -nTri) - localSupportDot(sa, -nTri);
        float gapNeg = dot(tv0,  nTri) - localSupportDot(sa,  nTri);
        float triGap = max(gapPos, gapNeg);
        float3 triAxis = gapPos >= gapNeg ? -nTri : nTri;
        bestCertGap = triGap;
        bestCertAxis = triAxis;
        if (triGap > inputs.contact_distance) {
            float3 worldAxis = basisMul(A, triAxis);
            float closing = length(cross(spinA, worldAxis)) * spinRadA - dot(relVel, worldAxis);
            if (triGap > inputs.contact_distance + max(0., closing) * horizon) {
                separation_store(pair, triGap);
                normal_store(pair, worldAxis);
                witness_kind_store(pair, separatedAxis);
                feature_a_store(pair, 0u);
                feature_b_store(pair, 0u);
                return true;
            }
        }
    }

    float3 v = dot(warmAxisWorld, warmAxisWorld) > 0.5 ? -basisMulT(A, warmAxisWorld) : -centerB;
    if (dot(v, v) <= 1e-12) v = float3(-1., 0., 0.);

    float3 S[4];
    uint size = 0u;
    bool overlap = false;
    bool exactConverged = false;

    for (uint iter = 0u; iter < 24u; ++iter) {
        float dist2 = dot(v, v);
        if (dist2 <= 1e-12) { overlap = true; break; }
        float invDist = rsqrt(dist2);
        float3 dir = -v * invDist; // canonical A -> B unit axis in A's frame
        float3 sA = localSupportPoint(sa, dir);
        float3 sB;
        if (isTriB) {
            float p0 = dot(tv0, dir), p1 = dot(tv1, dir), p2 = dot(tv2, dir);
            sB = (p0 <= p1 && p0 <= p2) ? tv0 : (p1 <= p2 ? tv1 : tv2);
        } else {
            sB = tAB + basisMul(R_AB, localSupportPoint(sb, basisMulT(R_AB, -dir)));
        }
        float3 w = sA - sB;
        // Exact signed separation gap along unit axis `dir`:
        // gap = min_{b} dot(b, dir) - max_{a} dot(a, dir) = -dot(w, dir) = dot(w, v) * invDist.
        float lbGap = -dot(w, dir);
        if (lbGap > bestCertGap) {
            bestCertGap = lbGap;
            bestCertAxis = dir;
        }
        // Early CCD certification exit: if this axis already clears the tick, stop!
        if (lbGap > inputs.contact_distance) {
            float3 worldAxis = basisMul(A, dir);
            float closing = length(cross(spinA, worldAxis)) * spinRadA
                          + length(cross(spinB, worldAxis)) * spinRadB
                          - dot(relVel, worldAxis);
            if (lbGap > inputs.contact_distance + max(0., closing) * horizon) {
                separation_store(pair, lbGap);
                normal_store(pair, worldAxis);
                witness_kind_store(pair, separatedAxis);
                bool exact = dot(v, v - w) <= 1e-5 * dist2;
                feature_a_store(pair, exact ? 1u : 0u);
                feature_b_store(pair, 0u);
                return true;
            }
        }
        // Frank-Wolfe convergence check.
        if (dot(v, v - w) <= 1e-6 * dist2) {
            exactConverged = true;
            break;
        }
        // Duplicate vertex check prevents cycling under fp32 rounding.
        bool dup = false;
        for (uint i = 0u; i < size; ++i) {
            float3 d = S[i] - w;
            if (dot(d, d) <= 1e-12 * max(1., dist2)) { dup = true; break; }
        }
        if (dup) { exactConverged = true; break; }

        S[size++] = w;
        float3 nextV = v;
        if (size == 1u) {
            nextV = S[0];
        } else if (size == 2u) {
            float3 ab = S[1] - S[0];
            float denom = dot(ab, ab);
            float u = denom > 0. ? saturate(-dot(S[0], ab) / denom) : 0.;
            if (u <= 0.) { size = 1u; nextV = S[0]; }
            else if (u >= 1.) { S[0] = S[1]; size = 1u; nextV = S[0]; }
            else { nextV = S[0] + u * ab; }
        } else if (size == 3u) {
            float3 sub[3];
            uint subN;
            closestTriangleToOrigin(S[0], S[1], S[2], nextV, sub, subN);
            for (uint i = 0u; i < subN; ++i) S[i] = sub[i];
            size = subN;
        } else {
            float3 p0 = S[0], p1 = S[1], p2 = S[2], p3 = S[3];
            float vol = dot(p3 - p0, cross(p1 - p0, p2 - p0));
            bool degenerate = abs(vol) <= 1e-12 * max(1., dist2);
            bool outsideAny = false;
            float bestD2 = 3.4028234e38;
            float3 bestQ = v;
            float3 bestSub[3] = { p0, p1, p2 };
            uint bestSubN = 1u;
            uint idx[4][4] = {
                {0u, 1u, 2u, 3u},
                {0u, 2u, 3u, 1u},
                {0u, 3u, 1u, 2u},
                {1u, 3u, 2u, 0u}
            };
            for (uint f = 0u; f < 4u; ++f) {
                float3 fa = S[idx[f][0]], fb = S[idx[f][1]], fc = S[idx[f][2]], opp = S[idx[f][3]];
                float3 fn = cross(fb - fa, fc - fa);
                float sOrig = dot(-fa, fn);
                float sOpp = dot(opp - fa, fn);
                if (degenerate || sOrig * sOpp < 0.) {
                    outsideAny = true;
                    float3 q; float3 sub[3]; uint subN;
                    closestTriangleToOrigin(fa, fb, fc, q, sub, subN);
                    float d2 = dot(q, q);
                    if (d2 < bestD2) {
                        bestD2 = d2; bestQ = q; bestSubN = subN;
                        for (uint k = 0u; k < subN; ++k) bestSub[k] = sub[k];
                    }
                }
            }
            if (!outsideAny || (degenerate && bestD2 <= 1e-12)) {
                overlap = true;
                break;
            }
            for (uint k = 0u; k < bestSubN; ++k) S[k] = bestSub[k];
            size = bestSubN;
            nextV = bestQ;
        }
        if (dot(nextV, nextV) >= dist2) {
            break;
        }
        v = nextV;
    }

    if (overlap) {
        upperGap = 0.;
        return false;
    }
    if (bestCertGap > inputs.contact_distance) {
        separation_store(pair, bestCertGap);
        normal_store(pair, basisMul(A, bestCertAxis));
        witness_kind_store(pair, separatedAxis);
        feature_a_store(pair, exactConverged ? 1u : 0u);
        feature_b_store(pair, 0u);
        return true;
    }
    upperGap = length(v);
    return false;
}

bool settled(PairPose pose, uint pair, uint a, uint sa, uint b, uint sb, float dt, Inputs inputs, out float3 warmAxis) {
    warmAxis = float3(0.);
    // Impulses change velocities only. The outgoing broad phase rewrites
    // pair IDs but leaves every narrow-phase field at its original row.
    if (inputs.same_pose != 0 && sameCachedRow(pair, a, b, sa, sb)) return true;
    if (face_count_load(sa) == 0 || face_count_load(sb) == 0) {
        witness_kind_store(pair, 0xffffffff);
        return true;
    }
    bool unchanged = pose_unchanged_load(a) != 0 && pose_unchanged_load(b) != 0;
#ifndef RIGID_WORLD_FEATURES_ONLY
    // Shared world rows cannot certify an unchanged component-local pose.
    unchanged = unchanged && pose.collider==0xffffffff && (inverse_mass_load(b) != 0. ||
        (!any(pairVelocity(pose,b) != 0.) && !any(pairSpin(pose,b) != 0.)));
#endif
    uint old = cachedPairKey(pair, a, b, sa, sb);
    if (old == missingPair) return false;
    uint kind = cached_kind_load(old);
    if (kind > 2 && kind != separatedAxis) return false;
    float3 axis = cached_normal_load(old);
    warmAxis = axis;
    if (kind <= 2 && (inputs.same_pose != 0 || unchanged)) {
        uint3 saved = cached_axes_load(old);
        separation_store(pair, asfloat(saved.x));
        feature_a_store(pair, saved.y);
        feature_b_store(pair, saved.z);
        normal_store(pair, axis);
        witness_kind_store(pair, kind);
        return true;
    }
    float horizon = pairRemainingHorizon(pose, a, b, dt);
    if (kind == separatedAxis && (inputs.same_pose != 0 || unchanged)) {
        uint3 saved = cached_axes_load(old);
        float savedGap = asfloat(saved.x);
        float closing = length(cross(pairSpin(pose,a), axis)) * bound_radius_load(a)
                      + length(cross(pairSpin(pose,b), axis)) * bound_radius_load(b)
                      - dot(pairVelocity(pose,b) - pairVelocity(pose,a), axis);
        // Same pose: if cached gap certifies the remaining horizon, OR came from
        // exact GJK (globally optimal over all unit axes), reuse without re-running SAT!
        if (savedGap > inputs.contact_distance + max(0., closing) * horizon ||
            (inputs.same_pose != 0 && saved.y == 1u && savedGap > inputs.contact_distance)) {
            separation_store(pair, savedGap);
            normal_store(pair, axis);
            witness_kind_store(pair, separatedAxis);
            feature_a_store(pair, saved.y);
            feature_b_store(pair, 0u);
            return true;
        }
    }
    if (kind <= 2 && asfloat(cached_axes_load(old).x) <= inputs.contact_distance) return false;
    float4 qA = shapeRotation(pose, a, sa), qB = shapeRotation(pose, b, sb);
    if (vertex_count_load(sa) == 0u || vertex_count_load(sb) == 0u || dot(qA, qA) == 0. || dot(qB, qB) == 0.) return false;
    float gap = dot(shapeCentre(pose, b, sb) - shapeCentre(pose, a, sa), axis)
              - localSupportDot(sa, unrotatePairFeature(qA, axis))
              - localSupportDot(sb, unrotatePairFeature(qB, -axis));
    float closing = length(cross(pairSpin(pose,a), axis)) * bound_radius_load(a)
                  + length(cross(pairSpin(pose,b), axis)) * bound_radius_load(b)
                  - dot(pairVelocity(pose,b) - pairVelocity(pose,a), axis);
    // Fresh projections must leave the pair outside the shell for the remaining interval.
    if (gap <= inputs.contact_distance + max(0., closing) * horizon) return false;
    separation_store(pair, gap);
    normal_store(pair, axis);
    witness_kind_store(pair, separatedAxis);
    feature_a_store(pair, 0u);
    feature_b_store(pair, 0u);
    return true;
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    if (inputs.skip_if_unmodified != 0u && bounds_grew_load(0) == 0u) return;
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    uint stride = max(inputs.pair_lanes, 1u);
    for (uint pair = ctx.id.x; pair < count; pair += stride) {
        uint a = pair_a_load(pair), b = pair_b_load(pair);
        uint sa = pairShapeA(pair), sb = pairShapeB(pair);
        PairPose pose = samplePairPose(a, b, ctx.dt);
        float3 warmAxis;
        if (settled(pose, pair, a, sa, b, sb, ctx.dt, inputs, warmAxis)) continue;
        bool boxA = box_half_load(sa).x > 0., boxB = box_half_load(sb).x > 0.;
        if (boxA && boxB) {
            boxBoxWitness(pose, pair, a, sa, b, sb, ctx.dt, inputs);
            continue;
        }
        bool triB = face_count_load(sb) == 2u && b >= inputs.mesh_body_start;
        if (boxA && triB) {
            boxTriangleWitness(pose, pair, a, sa, b, sb, ctx.dt, inputs);
            continue;
        }
        float upper = 3.4028234e38;
        bool hasNonMeshTriangle = !triB && (face_count_load(sa) == 2u || face_count_load(sb) == 2u);
        if (!hasNonMeshTriangle && gjkSearch(pose, pair, a, sa, b, sb, ctx.dt, inputs, warmAxis, triB, upper)) continue;
        separation_store(pair, upper);
        uint qIdx = sat_queue_count_atomic_add(0, 1u);
        sat_queue_store(qIdx, pair);
    }
}
