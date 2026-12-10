// Phase 2 of convex narrow phase: 64-lane workgroup SAT over surviving pairs
// queued by convex_axes.slang (contacting/triangle hull pairs not resolved by
// cache, analytic box-box, or Distance-GJK).
//
// Each 64-lane workgroup processes one queued pair:
//   1. Face SAT in Body A's local frame (64 lanes across A's + B's faces).
//      Exact edge-skip check: if bestFaceGap > upperGap - 0.5*contact_distance + 1e-5,
//      no crossed-edge axis can beat bestFace under the face-preference rule.
//      Also skips edges when bestFaceGap already certifies the remaining horizon.
//   2. Edge SAT in Body A's local frame (64 lanes, 3-axis reduction for box-hull,
//      hoisted edge-A broadcast + 3-sign Gauss-map antipodal culling for hull-hull).
struct Inputs { uint pair_capacity; uint pair_lanes; float contact_distance; uint skip_if_unmodified = 0; uint mesh_body_start = 0xffffffff; };

groupshared float bestGap[3 * 64];
groupshared uint bestIndex[3 * 64];
groupshared float3 bestAxis[3 * 64];
groupshared uint runEdgePhase;

struct Witness {
    float gap;
    float3 axis; // canonical A toward B
    uint kind;   // 0: face A, 1: face B, 2: crossed edges
    uint first;
    uint second;
};

struct Candidate {
    float gap;
    float3 axis;
    uint index; // order within its kind; none: 0xffffffff
};

void keep(inout Candidate best, float gap, float3 axis, uint index) {
    if (gap > best.gap) {
        best.gap = gap;
        best.axis = axis;
        best.index = index;
    }
}

struct EdgeNormals {
    float3 first;
    float3 second;
    float3 wedge;
};

EdgeNormals localEdgeNormals(uint edge) {
    float3 first = local_normal_load(edge_face_a_load(edge));
    float3 second = local_normal_load(edge_face_b_load(edge));
    return {first, second, cross(first, second)};
}

EdgeNormals rotatedEdgeNormals(Basis R, uint edge) {
    float3 first = basisMul(R, local_normal_load(edge_face_a_load(edge)));
    float3 second = basisMul(R, local_normal_load(edge_face_b_load(edge)));
    return {first, second, cross(first, second)};
}

bool sameHemisphere(float a, float b) {
    // Leave arcs near a boundary to the full edge test.
    return min(a, b) > 1e-6 || max(a, b) < -1e-6;
}

bool supportsAxisLocal(uint body, uint edge, EdgeNormals normals, bool triangle, float3 localAxis) {
    if (triangle) {
        float3 origin = local_vertex_load(edge_begin_load(edge));
        float3 endPt = local_vertex_load(edge_end_load(edge));
        return localSupportDot(body, localAxis) - dot(origin, localAxis) <= 1e-6 * length(endPt - origin);
    }
    return dot(localAxis, normals.first + normals.second) > 0. &&
           dot(cross(normals.first, localAxis), normals.wedge) >= 0. &&
           dot(cross(localAxis, normals.second), normals.wedge) >= 0.;
}

void searchFaces(PairPose pose, uint a, uint sa, uint b, uint sb, uint lane, out Candidate found[2]) {
    for (uint k = 0u; k < 2u; ++k) {
        found[k].gap = -3.4028234e38;
        found[k].axis = float3(1., 0., 0.);
        found[k].index = 0xffffffff;
    }
    Basis A = basisFromQuat(shapeRotation(pose, a, sa));
    Basis B = basisFromQuat(shapeRotation(pose, b, sb));
    float3 tAB = basisMulT(A, shapeCentre(pose, b, sb) - shapeCentre(pose, a, sa));
    Basis R_AB;
    R_AB.x = basisMulT(A, B.x);
    R_AB.y = basisMulT(A, B.y);
    R_AB.z = basisMulT(A, B.z);

    uint facesA = face_count_load(sa), facesB = face_count_load(sb);
    uint faceStartA = face_start_load(sa), faceStartB = face_start_load(sb);
    uint total = facesA + facesB;
    for (uint t = lane; t < total; t += 64u) {
        if (t < facesA) {
            uint face = faceStartA + t;
            float3 nLocal = local_normal_load(face);
            float3 pLocal = local_vertex_load(face_vertex_load(face));
            float3 nInB = basisMulT(R_AB, -nLocal);
            float bMin = dot(tAB, nLocal) - localSupportDot(sb, nInB);
            float gap = bMin - dot(pLocal, nLocal);
            keep(found[0], gap, basisMul(A, nLocal), t);
        } else {
            uint i = t - facesA, face = faceStartB + i;
            float3 nBLocal = local_normal_load(face);
            float3 pBLocal = local_vertex_load(face_vertex_load(face));
            float3 nInA = basisMul(R_AB, nBLocal);
            float3 originInA = tAB + basisMul(R_AB, pBLocal);
            float aMax = localSupportDot(sa, -nInA);
            float gap = dot(originInA, -nInA) - aMax;
            keep(found[1], gap, basisMul(A, -nInA), i);
        }
    }
}

void searchEdges(PairPose pose, uint a, uint sa, uint b, uint sb, uint lane, out Candidate foundEdge) {
    foundEdge.gap = -3.4028234e38;
    foundEdge.axis = float3(1., 0., 0.);
    foundEdge.index = 0xffffffff;

    Basis A = basisFromQuat(shapeRotation(pose, a, sa));
    Basis B = basisFromQuat(shapeRotation(pose, b, sb));
    float3 tAB = basisMulT(A, shapeCentre(pose, b, sb) - shapeCentre(pose, a, sa));
    Basis R_AB;
    R_AB.x = basisMulT(A, B.x);
    R_AB.y = basisMulT(A, B.y);
    R_AB.z = basisMulT(A, B.z);

    uint facesA = face_count_load(sa), facesB = face_count_load(sb);
    bool triangleA = facesA == 2u, triangleB = facesB == 2u;
    float3 hA = box_half_load(sa), hB = box_half_load(sb);
    bool isBoxA = hA.x > 0., isBoxB = hB.x > 0.;
    uint edgesA = edge_count_load(sa), edgesB = edge_count_load(sb);
    uint edgeStartA = edge_start_load(sa), edgeStartB = edge_start_load(sb);

    // Fast 3-axis Box-Hull path (4x fewer edge tests than 12 box edges).
    if (isBoxA && !isBoxB) {
        uint total = 3u * edgesB;
        for (uint e = lane; e < total; e += 64u) {
            uint i = e / edgesB, j = e % edgesB;
            uint eb = edgeStartB + j;
            EdgeNormals nB = rotatedEdgeNormals(R_AB, eb);
            if (!triangleB && dot(nB.wedge, nB.wedge) <= 1e-10) continue;
            float3 pbLocal = local_vertex_load(edge_begin_load(eb));
            float3 dbLocal = local_vertex_load(edge_end_load(eb)) - pbLocal;
            float dbLen2 = dot(dbLocal, dbLocal);
            if (dbLen2 <= 0.) continue;
            float3 db = basisMul(R_AB, dbLocal * rsqrt(dbLen2));
            if (!triangleB && dot(nB.wedge, db) <= 1e-5) continue;
            float3 axis = i == 0u ? float3(0., -db.z, db.y)
                        : (i == 1u ? float3(db.z, 0., -db.x)
                                   : float3(-db.y, db.x, 0.));
            float sq = dot(axis, axis);
            if (sq <= 1e-14) continue;
            axis *= rsqrt(sq);
            float3 pb = tAB + basisMul(R_AB, pbLocal);
            EdgeNormals nBLocal = localEdgeNormals(eb);
            float3 axInB = basisMulT(R_AB, axis);
            if (supportsAxisLocal(sb, eb, nBLocal, triangleB, -axInB)) {
                float gap = dot(pb, axis) - dot(hA, abs(axis));
                uint eaIdx = canonicalBoxEdge(i, axis);
                keep(foundEdge, gap, basisMul(A, axis), eaIdx * edgesB + j);
            } else if (supportsAxisLocal(sb, eb, nBLocal, triangleB, axInB)) {
                float gap = dot(pb, -axis) - dot(hA, abs(axis));
                uint eaIdx = canonicalBoxEdge(i, -axis);
                keep(foundEdge, gap, basisMul(A, -axis), eaIdx * edgesB + j);
            }
        }
        return;
    }
    if (!isBoxA && isBoxB) {
        uint total = edgesA * 3u;
        float3 bCols[3] = { R_AB.x, R_AB.y, R_AB.z };
        for (uint e = lane; e < total; e += 64u) {
            uint i = e / 3u, j = e % 3u;
            uint ea = edgeStartA + i;
            EdgeNormals nA = localEdgeNormals(ea);
            if (!triangleA && dot(nA.wedge, nA.wedge) <= 1e-10) continue;
            float3 pa = local_vertex_load(edge_begin_load(ea));
            float3 daRaw = local_vertex_load(edge_end_load(ea)) - pa;
            float daLen2 = dot(daRaw, daRaw);
            if (daLen2 <= 0.) continue;
            float3 da = daRaw * rsqrt(daLen2);
            if (!triangleA && dot(nA.wedge, da) <= 1e-5) continue;
            float3 axis = cross(da, bCols[j]);
            float sq = dot(axis, axis);
            if (sq <= 1e-14) continue;
            axis *= rsqrt(sq);
            float3 axInB = basisMulT(R_AB, axis);
            if (supportsAxisLocal(sa, ea, nA, triangleA, axis)) {
                float gap = dot(tAB - pa, axis) - dot(hB, abs(axInB));
                uint ebIdx = canonicalBoxEdge(j, -axInB);
                keep(foundEdge, gap, basisMul(A, axis), i * edgesB + ebIdx);
            } else if (supportsAxisLocal(sa, ea, nA, triangleA, -axis)) {
                float gap = dot(pa - tAB, axis) - dot(hB, abs(axInB));
                uint ebIdx = canonicalBoxEdge(j, axInB);
                keep(foundEdge, gap, basisMul(A, -axis), i * edgesB + ebIdx);
            }
        }
        return;
    }

    // General Hull-Hull (or Hull-Triangle) edge pairs in Body A's local frame.
    if (edgesB >= 64u) {
        for (uint i = 0u; i < edgesA; ++i) {
            uint ea = edgeStartA + i;
            EdgeNormals normalsA = localEdgeNormals(ea);
            if (!triangleA && dot(normalsA.wedge, normalsA.wedge) <= 1e-10) continue;
            float3 pa = local_vertex_load(edge_begin_load(ea));
            float3 daRaw = local_vertex_load(edge_end_load(ea)) - pa;
            float daLen2 = dot(daRaw, daRaw);
            if (daLen2 <= 0.) continue;
            float3 da = daRaw * rsqrt(daLen2);
            if (!triangleA && dot(normalsA.wedge, da) <= 1e-5) continue;
            for (uint j = lane; j < edgesB; j += 64u) {
                uint eb = edgeStartB + j;
                EdgeNormals normalsB = rotatedEdgeNormals(R_AB, eb);
                if (!triangleB && dot(normalsB.wedge, normalsB.wedge) <= 1e-10) continue;
                if (!triangleA && !triangleB) {
                    float a1b = dot(normalsA.first, normalsB.wedge);
                    float a2b = dot(normalsA.second, normalsB.wedge);
                    float b1a = dot(normalsB.first, normalsA.wedge);
                    float b2a = dot(normalsB.second, normalsA.wedge);
                    if (sameHemisphere(a1b, a2b) || sameHemisphere(b1a, b2a)) continue;
                    if (b1a * a2b > 1e-6 && b2a * a1b > 1e-6) continue;
                }
                float3 pbLocal = local_vertex_load(edge_begin_load(eb));
                float3 dbLocal = local_vertex_load(edge_end_load(eb)) - pbLocal;
                float dbLen2 = dot(dbLocal, dbLocal);
                if (dbLen2 <= 0.) continue;
                float3 db = basisMul(R_AB, dbLocal * rsqrt(dbLen2));
                if (!triangleB && dot(normalsB.wedge, db) <= 1e-5) continue;
                float3 axis = cross(da, db);
                float squared = dot(axis, axis);
                if (squared <= 1e-14) continue;
                axis *= rsqrt(squared);
                float3 pb = tAB + basisMul(R_AB, pbLocal);
                bool supApos = supportsAxisLocal(sa, ea, normalsA, triangleA, axis);
                if (supApos) {
                    bool supBneg = triangleB
                        ? supportsAxisLocal(sb, eb, localEdgeNormals(eb), true, -basisMulT(R_AB, axis))
                        : supportsAxisLocal(sb, eb, normalsB, false, -axis);
                    if (supBneg) {
                        keep(foundEdge, dot(pb - pa, axis), basisMul(A, axis), i * edgesB + j);
                        continue;
                    }
                }
                if (supportsAxisLocal(sa, ea, normalsA, triangleA, -axis)) {
                    bool supBpos = triangleB
                        ? supportsAxisLocal(sb, eb, localEdgeNormals(eb), true, basisMulT(R_AB, axis))
                        : supportsAxisLocal(sb, eb, normalsB, false, axis);
                    if (supBpos) {
                        keep(foundEdge, dot(pa - pb, axis), basisMul(A, -axis), i * edgesB + j);
                    }
                }
            }
        }
        return;
    }

    uint total = edgesA * edgesB;
    for (uint e = lane; e < total; e += 64u) {
        uint i = e / edgesB, j = e % edgesB;
        uint ea = edgeStartA + i, eb = edgeStartB + j;
        EdgeNormals normalsA = localEdgeNormals(ea);
        EdgeNormals normalsB = rotatedEdgeNormals(R_AB, eb);
        if ((!triangleA && dot(normalsA.wedge, normalsA.wedge) <= 1e-10) ||
            (!triangleB && dot(normalsB.wedge, normalsB.wedge) <= 1e-10)) continue;
        if (!triangleA && !triangleB) {
            float a1b = dot(normalsA.first, normalsB.wedge);
            float a2b = dot(normalsA.second, normalsB.wedge);
            float b1a = dot(normalsB.first, normalsA.wedge);
            float b2a = dot(normalsB.second, normalsA.wedge);
            if (sameHemisphere(a1b, a2b) || sameHemisphere(b1a, b2a)) continue;
            if (b1a * a2b > 1e-6 && b2a * a1b > 1e-6) continue;
        }
        float3 pa = local_vertex_load(edge_begin_load(ea));
        float3 daRaw = local_vertex_load(edge_end_load(ea)) - pa;
        float3 pbLocal = local_vertex_load(edge_begin_load(eb));
        float3 dbLocal = local_vertex_load(edge_end_load(eb)) - pbLocal;
        float daLen2 = dot(daRaw, daRaw), dbLen2 = dot(dbLocal, dbLocal);
        if (daLen2 <= 0. || dbLen2 <= 0.) continue;
        float3 da = daRaw * rsqrt(daLen2);
        float3 db = basisMul(R_AB, dbLocal * rsqrt(dbLen2));
        if ((!triangleA && dot(normalsA.wedge, da) <= 1e-5) ||
            (!triangleB && dot(normalsB.wedge, db) <= 1e-5)) continue;
        float3 axis = cross(da, db);
        float squared = dot(axis, axis);
        if (squared <= 1e-14) continue;
        axis *= rsqrt(squared);
        float3 pb = tAB + basisMul(R_AB, pbLocal);
        EdgeNormals nBLocal = localEdgeNormals(eb);
        float3 axInB = basisMulT(R_AB, axis);
        if (supportsAxisLocal(sa, ea, normalsA, triangleA, axis) &&
            supportsAxisLocal(sb, eb, nBLocal, triangleB, -axInB)) {
            keep(foundEdge, dot(pb - pa, axis), basisMul(A, axis), e);
        } else if (supportsAxisLocal(sa, ea, normalsA, triangleA, -axis) &&
                   supportsAxisLocal(sb, eb, nBLocal, triangleB, axInB)) {
            keep(foundEdge, dot(pa - pb, axis), basisMul(A, -axis), e);
        }
    }
}

Witness witness(uint kind, uint edgesB) {
    Witness w;
    w.gap = -3.4028234e38;
    w.axis = float3(1, 0, 0);
    w.kind = w.first = w.second = 0;
    uint slot = kind * 64u, index = bestIndex[slot];
    if (index == 0xffffffff) return w;
    w.gap = bestGap[slot];
    w.axis = bestAxis[slot];
    w.kind = kind;
    w.first = kind == 2u ? index / edgesB : index;
    w.second = kind == 2u ? index % edgesB : 0;
    return w;
}

// Apply Bullet-style Voronoi internal-edge clamping to a contacting hull vs
// fixed-triangle witness so internal seams and concave edges never generate
// sideways or backward ghost impulses.
void clampTriangleWitness(PairPose pose, uint a, uint b, uint sb, Witness triFace,
                          Inputs inputs, inout Witness best) {
    if (best.kind == 1u || best.gap > inputs.contact_distance) return;
    if (face_count_load(sb) != 2u || b < inputs.mesh_body_start) return;
    uint triIdx = b - inputs.mesh_body_start;
    if (triIdx >= mesh_edge_info_count) return;
    float4 edgeInfo = mesh_edge_info_load(triIdx);
    uint vStart = vertex_start_load(sb);
    float3 v0 = local_vertex_load(vStart);
    float3 v1 = local_vertex_load(vStart + 1u);
    float3 v2 = local_vertex_load(vStart + 2u);
    float3 nTri = local_normal_load(face_start_load(sb));
    float4 qB = shapeRotation(pose, b, sb);
    float3 nOutLocal = -unrotatePairFeature(qB, best.axis);
    float side = triFace.first == 0u ? 1.0 : -1.0;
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

void storeFaceWinner(PairPose pose, uint pair, uint a, uint b, uint sa, uint sb, Inputs inputs) {
    uint edgesB = edge_count_load(sb);
    Witness firstFace = witness(0u, edgesB);
    Witness secondFace = witness(1u, edgesB);
    Witness best = secondFace.gap > firstFace.gap ? secondFace : firstFace;
    if (best.gap <= inputs.contact_distance) {
        float tolerance = 0.5 * inputs.contact_distance;
        if (face_count_load(sb) == 2u && best.gap - secondFace.gap < tolerance) best = secondFace;
        else if (best.gap - firstFace.gap < tolerance) best = firstFace;
        clampTriangleWitness(pose, a, b, sb, secondFace, inputs, best);
    }
    separation_store(pair, best.gap);
    normal_store(pair, best.axis);
    witness_kind_store(pair, best.kind);
    feature_a_store(pair, best.first);
    feature_b_store(pair, best.second);
}

void finish(PairPose pose, uint pair, uint a, uint b, uint sa, uint sb, Inputs inputs) {
    uint edgesB = edge_count_load(sb);
    Witness firstFace = witness(0u, edgesB);
    Witness secondFace = witness(1u, edgesB);
    Witness best = secondFace.gap > firstFace.gap ? secondFace : firstFace;
    Witness bestFace = best;
    Witness edge = witness(2u, edgesB);
    if (edge.gap > best.gap) best = edge;
    if (best.gap <= inputs.contact_distance) {
        float tolerance = 0.5 * inputs.contact_distance;
        if (face_count_load(sb) == 2u && best.gap - secondFace.gap < tolerance) best = secondFace;
        else if (best.gap - firstFace.gap < tolerance) best = firstFace;
        else if (best.gap - bestFace.gap < tolerance) best = bestFace;
        clampTriangleWitness(pose, a, b, sb, secondFace, inputs, best);
    }
    separation_store(pair, best.gap);
    normal_store(pair, best.axis);
    witness_kind_store(pair, best.kind);
    feature_a_store(pair, best.first);
    feature_b_store(pair, best.second);
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    if (inputs.skip_if_unmodified != 0u && bounds_grew_load(0) == 0u) return;
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    uint queued = min(sat_queue_count_load(0), count);
    if (queued == 0u) return;

    uint group = ctx.id.x / 64u, lane = ctx.id.x % 64u;
    uint numGroups = max(inputs.pair_lanes, 1u);
    for (uint q = group; q < queued; q += numGroups) {
        uint pair = sat_queue_load(q);
        uint a = pair_a_load(pair), b = pair_b_load(pair);
        uint sa = pairShapeA(pair), sb = pairShapeB(pair);
        PairPose pose = samplePairPose(a, b, ctx.dt);
        float upper = separation_load(pair);

        Candidate faceFound[2];
        searchFaces(pose, a, sa, b, sb, lane, faceFound);
        for (uint k = 0u; k < 2u; ++k) {
            bestGap[k * 64u + lane] = faceFound[k].gap;
            bestAxis[k * 64u + lane] = faceFound[k].axis;
            bestIndex[k * 64u + lane] = faceFound[k].index;
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint width = 32u; width > 0u; width >>= 1u) {
            if (lane < width) {
                for (uint k = 0u; k < 2u; ++k) {
                    uint to = k * 64u + lane, from = to + width;
                    float gap = bestGap[from];
                    uint index = bestIndex[from];
                    if (gap > bestGap[to] || (gap == bestGap[to] && index < bestIndex[to])) {
                        bestGap[to] = gap;
                        bestAxis[to] = bestAxis[from];
                        bestIndex[to] = index;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (lane == 0u) {
            float bestFaceGap = max(bestGap[0], bestGap[64]);
            float tol = 0.5 * inputs.contact_distance;
            bool skipEdges = (upper < 1e30 && bestFaceGap > upper - tol + 1e-5)
                          || edge_count_load(sa) == 0u || edge_count_load(sb) == 0u;
            uint needEdges = 1u;
            if (!skipEdges && bestFaceGap > inputs.contact_distance) {
                float3 fAxis = bestGap[64] > bestGap[0] ? bestAxis[64] : bestAxis[0];
                float horizon = pairRemainingHorizon(pose, a, b, ctx.dt);
                float closing = length(cross(pairSpin(pose, a), fAxis)) * bound_radius_load(a)
                              + length(cross(pairSpin(pose, b), fAxis)) * bound_radius_load(b)
                              - dot(pairVelocity(pose, b) - pairVelocity(pose, a), fAxis);
                if (bestFaceGap > inputs.contact_distance + max(0., closing) * horizon) {
                    separation_store(pair, bestFaceGap);
                    normal_store(pair, fAxis);
                    witness_kind_store(pair, separatedAxis);
                    feature_a_store(pair, 0u);
                    feature_b_store(pair, 0u);
                    needEdges = 0u;
                    skipEdges = false;
                }
            }
            if (skipEdges) {
                storeFaceWinner(pose, pair, a, b, sa, sb, inputs);
                needEdges = 0u;
            }
            runEdgePhase = needEdges;
        }
        GroupMemoryBarrierWithGroupSync();
        uint runEdges = runEdgePhase;
        GroupMemoryBarrierWithGroupSync();
        if (runEdges == 0u) continue;

        Candidate edgeFound;
        searchEdges(pose, a, sa, b, sb, lane, edgeFound);
        bestGap[128u + lane] = edgeFound.gap;
        bestAxis[128u + lane] = edgeFound.axis;
        bestIndex[128u + lane] = edgeFound.index;
        GroupMemoryBarrierWithGroupSync();

        for (uint width = 32u; width > 0u; width >>= 1u) {
            if (lane < width) {
                uint to = 128u + lane, from = to + width;
                float gap = bestGap[from];
                uint index = bestIndex[from];
                if (gap > bestGap[to] || (gap == bestGap[to] && index < bestIndex[to])) {
                    bestGap[to] = gap;
                    bestAxis[to] = bestAxis[from];
                    bestIndex[to] = index;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u) finish(pose, pair, a, b, sa, sb, inputs);
        GroupMemoryBarrierWithGroupSync();
    }
}
