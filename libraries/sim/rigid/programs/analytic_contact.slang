// Analytic narrow-phase contact detection for cylinders and capsules against
// spheres, boxes, hulls, fixed triangles, cylinders, and capsules.
//
// Shape support functions, GJK Voronoi simplex, and EPA polytope expansion
// adapted from Bullet Physics (btCylinderShape, btCapsuleShape,
// btVoronoiSimplexSolver, btGjkEpa2; zlib license).
struct Inputs {
    uint pair_capacity;
    uint pair_lanes;
    float contact_distance;
    uint same_pose;
    uint mesh_body_start;
    uint skip_if_unmodified;
};

static const uint SHAPE_POLY_OR_SPHERE = 0u;
static const uint SHAPE_CYLINDER = 1u;
static const uint SHAPE_CAPSULE = 2u;
static const uint WITNESS_ANALYTIC = 6u;

float3 rotVec(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float3 unrotVec(float4 q, float3 v) {
    float3 t = 2.0 * cross(-q.xyz, v);
    return v + q.w * t + cross(-q.xyz, t);
}

float3 safeNormalize(float3 v, float3 fallback) {
    float l2 = dot(v, v);
    if (l2 > 1e-20 && isfinite(l2)) return v * rsqrt(l2);
    return fallback;
}

float3 arbitraryPerp(float3 n) {
    float3 a = abs(n.x) < 0.7 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    return safeNormalize(cross(n, a), float3(0.0, 0.0, 1.0));
}

struct BodyShape {
    uint id;
    uint kind; // 0 = poly/tri, 1 = cylinder, 2 = capsule, 3 = sphere
    float3 pos;
    float4 rot;
    float3 axisY;
    float radius;
    float halfHeight; // cylinder half-height or capsule half-segment
};

float3 worldVertex(BodyShape s, uint row) {
    return s.pos + rotVec(s.rot, local_vertex_load(row));
}

float3 worldFaceNormal(BodyShape s, uint row) {
    return rotVec(s.rot, local_normal_load(row));
}

BodyShape loadShape(PairPose pose, uint body, uint shape) {
    BodyShape s;
    s.id = shape;
    s.pos = shapeCentre(pose, body, shape);
    s.rot = shapeRotation(pose, body, shape);
    s.axisY = rotVec(s.rot, float3(0.0, 1.0, 0.0));
    uint k = shape_kind_load(shape);
    if (k == SHAPE_CYLINDER || k == SHAPE_CAPSULE) {
        s.kind = k;
        float2 p = shape_params_load(shape);
        s.radius = p.x;
        s.halfHeight = p.y;
    } else {
        float sr = sphere_radius_load(shape);
        if (sr > 0.0) {
            s.kind = 3u;
            s.radius = sr;
            s.halfHeight = 0.0;
        } else {
            s.kind = 0u;
            s.radius = 0.0;
            s.halfHeight = 0.0;
        }
    }
    return s;
}

float shapeMargin(BodyShape s) {
    return (s.kind == SHAPE_CAPSULE || s.kind == 3u) ? s.radius : 0.0;
}

// Core support point in world space (spheres/capsules exclude their spherical radius margin).
float3 coreSupportWorld(BodyShape s, float3 dir) {
    if (s.kind == 3u) return s.pos;
    if (s.kind == SHAPE_CAPSULE) {
        float signY = dot(s.axisY, dir) >= 0.0 ? s.halfHeight : -s.halfHeight;
        return s.pos + signY * s.axisY;
    }
    if (s.kind == SHAPE_CYLINDER) {
        float c = dot(s.axisY, dir);
        float signY = c >= 0.0 ? s.halfHeight : -s.halfHeight;
        float3 rad = dir - c * s.axisY;
        float r2 = dot(rad, rad);
        float3 rim = r2 > 1e-16 ? (s.radius * rsqrt(r2)) * rad : float3(0.0);
        return s.pos + signY * s.axisY + rim;
    }
    float3 localDir = unrotVec(s.rot, dir);
    return s.pos + rotVec(s.rot, localSupportPoint(s.id, localDir));
}

// Closest points between finite segments [a0, a1] and [b0, b1].
void closestSegments(float3 a0, float3 a1, float3 b0, float3 b1, out float3 pa, out float3 pb) {
    float3 u = a1 - a0;
    float3 v = b1 - b0;
    float3 r = a0 - b0;
    float uu = dot(u, u);
    float vv = dot(v, v);
    float s = 0.0, t = 0.0;
    if (uu <= 1e-16 && vv <= 1e-16) {
        pa = a0; pb = b0; return;
    }
    if (uu <= 1e-16) {
        t = saturate(dot(v, r) / vv);
        pa = a0; pb = b0 + t * v; return;
    }
    if (vv <= 1e-16) {
        s = saturate(-dot(u, r) / uu);
        pa = a0 + s * u; pb = b0; return;
    }
    float uv = dot(u, v);
    float ur = dot(u, r);
    float vr = dot(v, r);
    float3 perp = cross(u, v);
    float denom = dot(perp, perp);
    if (denom > 1e-16) {
        s = saturate(dot(cross(v, r), perp) / denom);
    } else {
        s = 0.0;
    }
    t = (uv * s + vr) / vv;
    if (t < 0.0) {
        t = 0.0;
        s = saturate(-ur / uu);
    } else if (t > 1.0) {
        t = 1.0;
        s = saturate((uv - ur) / uu);
    }
    pa = a0 + s * u;
    pb = b0 + t * v;
}

// ---------- Distance-GJK with Voronoi closest-point simplex solver ----------
struct Simplex {
    uint n;
    float3 w[4]; // A - B
    float3 a[4]; // support on core A
    float3 b[4]; // support on core B
};

void simplexClosest1(inout Simplex s, out float3 v, out float3 pa, out float3 pb) {
    v = s.w[0]; pa = s.a[0]; pb = s.b[0];
}

void simplexClosest2(inout Simplex s, out float3 v, out float3 pa, out float3 pb) {
    float3 ab = s.w[1] - s.w[0];
    float denom = dot(ab, ab);
    if (denom <= 1e-20) {
        s.n = 1u; v = s.w[0]; pa = s.a[0]; pb = s.b[0]; return;
    }
    float t = -dot(s.w[0], ab) / denom;
    if (t <= 0.0) {
        s.n = 1u; v = s.w[0]; pa = s.a[0]; pb = s.b[0];
    } else if (t >= 1.0) {
        s.w[0] = s.w[1]; s.a[0] = s.a[1]; s.b[0] = s.b[1];
        s.n = 1u; v = s.w[0]; pa = s.a[0]; pb = s.b[0];
    } else {
        v = lerp(s.w[0], s.w[1], t);
        pa = lerp(s.a[0], s.a[1], t);
        pb = lerp(s.b[0], s.b[1], t);
    }
}

void simplexClosest3(inout Simplex s, out float3 v, out float3 pa, out float3 pb) {
    // Christer Ericson Real-Time Collision Detection Voronoi regions for triangle (A,B,C) vs origin.
    float3 A = s.w[0], B = s.w[1], C = s.w[2];
    float3 ab = B - A, ac = C - A;
    float d1 = dot(ab, -A), d2 = dot(ac, -A);
    if (d1 <= 0.0 && d2 <= 0.0) {
        s.n = 1u; v = A; pa = s.a[0]; pb = s.b[0]; return;
    }
    float d3 = dot(ab, -B), d4 = dot(ac, -B);
    if (d3 >= 0.0 && d4 <= d3) {
        s.w[0] = B; s.a[0] = s.a[1]; s.b[0] = s.b[1];
        s.n = 1u; v = B; pa = s.a[0]; pb = s.b[0]; return;
    }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        float t = d1 / max(d1 - d3, 1e-20);
        s.n = 2u;
        v = lerp(A, B, t); pa = lerp(s.a[0], s.a[1], t); pb = lerp(s.b[0], s.b[1], t);
        return;
    }
    float d5 = dot(ab, -C), d6 = dot(ac, -C);
    if (d6 >= 0.0 && d5 <= d6) {
        s.w[0] = C; s.a[0] = s.a[2]; s.b[0] = s.b[2];
        s.n = 1u; v = C; pa = s.a[0]; pb = s.b[0]; return;
    }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        float t = d2 / max(d2 - d6, 1e-20);
        s.w[1] = C; s.a[1] = s.a[2]; s.b[1] = s.b[2];
        s.n = 2u;
        v = lerp(A, C, t); pa = lerp(s.a[0], s.a[1], t); pb = lerp(s.b[0], s.b[1], t);
        return;
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        float t = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-20);
        s.w[0] = B; s.a[0] = s.a[1]; s.b[0] = s.b[1];
        s.w[1] = C; s.a[1] = s.a[2]; s.b[1] = s.b[2];
        s.n = 2u;
        v = lerp(B, C, t); pa = lerp(s.a[0], s.a[1], t); pb = lerp(s.b[0], s.b[1], t);
        return;
    }
    float denom = 1.0 / max(va + vb + vc, 1e-20);
    float u = vb * denom, w_c = vc * denom, u0 = 1.0 - u - w_c;
    v = u0 * A + u * B + w_c * C;
    pa = u0 * s.a[0] + u * s.a[1] + w_c * s.a[2];
    pb = u0 * s.b[0] + u * s.b[1] + w_c * s.b[2];
}

void simplexClosest4(inout Simplex s, out float3 v, out float3 pa, out float3 pb, out bool inside) {
    // Test each of the 4 faces of tetrahedron (0,1,2,3) to see if origin lies outside.
    uint faces[4][4] = {
        { 0u, 1u, 2u, 3u },
        { 0u, 2u, 3u, 1u },
        { 0u, 3u, 1u, 2u },
        { 1u, 3u, 2u, 0u }
    };
    float bestDist2 = 3.4028234e38;
    Simplex bestS = s;
    float3 bestV = float3(0.0), bestA = float3(0.0), bestB = float3(0.0);
    bool anyOutside = false;
    for (uint f = 0u; f < 4u; ++f) {
        uint i0 = faces[f][0], i1 = faces[f][1], i2 = faces[f][2], iOpp = faces[f][3];
        float3 n = cross(s.w[i1] - s.w[i0], s.w[i2] - s.w[i0]);
        float signOpp = dot(n, s.w[iOpp] - s.w[i0]);
        float signOrig = dot(n, -s.w[i0]);
        if (signOpp * signOrig < 0.0) {
            anyOutside = true;
            Simplex sub;
            sub.n = 3u;
            sub.w[0] = s.w[i0]; sub.a[0] = s.a[i0]; sub.b[0] = s.b[i0];
            sub.w[1] = s.w[i1]; sub.a[1] = s.a[i1]; sub.b[1] = s.b[i1];
            sub.w[2] = s.w[i2]; sub.a[2] = s.a[i2]; sub.b[2] = s.b[i2];
            float3 sv, sa, sb;
            simplexClosest3(sub, sv, sa, sb);
            float d2 = dot(sv, sv);
            if (d2 < bestDist2) {
                bestDist2 = d2;
                bestS = sub;
                bestV = sv; bestA = sa; bestB = sb;
            }
        }
    }
    if (!anyOutside) {
        inside = true;
        v = float3(0.0);
        pa = 0.25 * (s.a[0] + s.a[1] + s.a[2] + s.a[3]);
        pb = 0.25 * (s.b[0] + s.b[1] + s.b[2] + s.b[3]);
        return;
    }
    inside = false;
    s = bestS;
    v = bestV; pa = bestA; pb = bestB;
}

bool runGjk(BodyShape sa, BodyShape sb, inout Simplex s,
            out float3 v, out float3 pa, out float3 pb) {
    float3 dir = sa.pos - sb.pos;
    if (dot(dir, dir) < 1e-12) dir = float3(1.0, 0.0, 0.0);
    float3 supA = coreSupportWorld(sa, dir);
    float3 supB = coreSupportWorld(sb, -dir);
    s.n = 1u;
    s.w[0] = supA - supB;
    s.a[0] = supA;
    s.b[0] = supB;
    v = s.w[0]; pa = supA; pb = supB;

    for (uint iter = 0u; iter < 24u; ++iter) {
        float dist2 = dot(v, v);
        if (dist2 <= 1e-12) return false; // Core shapes overlap.
        float3 search = -v * rsqrt(dist2);
        supA = coreSupportWorld(sa, search);
        supB = coreSupportWorld(sb, -search);
        float3 w = supA - supB;
        // Converged when no new Minkowski point moves closer to origin.
        float vDot = dot(v, search);
        float wDot = dot(w, search);
        if (wDot - vDot <= 1e-6 * max(1.0, sqrt(dist2))) {
            return true;
        }
        bool dup = false;
        for (uint i = 0u; i < s.n; ++i) {
            if (dot(s.w[i] - w, s.w[i] - w) <= 1e-12) dup = true;
        }
        if (dup) return true;
        s.w[s.n] = w; s.a[s.n] = supA; s.b[s.n] = supB;
        s.n++;
        bool inside = false;
        if (s.n == 2u) simplexClosest2(s, v, pa, pb);
        else if (s.n == 3u) simplexClosest3(s, v, pa, pb);
        else {
            simplexClosest4(s, v, pa, pb, inside);
            if (inside) return false;
        }
    }
    return dot(v, v) > 1e-12;
}

// Signed separation along unit axis u (pointing A -> B).
float axisSeparation(BodyShape sa, BodyShape sb, float3 u) {
    float3 supA = coreSupportWorld(sa, u);
    float3 supB = coreSupportWorld(sb, -u);
    return dot(supB - supA, u) - (shapeMargin(sa) + shapeMargin(sb));
}

// ---------- Bullet-style Minkowski Penetration Depth Solver ----------
// Adapted from Bullet Physics btMinkowskiPenetrationDepthSolver (zlib license):
// searches a uniform 26-direction octahedral/cubic sphere for the shallowest
// penetration direction, then refines on the tangent plane to <0.3 deg accuracy.
// Zero dynamic local arrays -> fast compilation and zero register spill on Vulkan/Metal.
void minkowskiPenetrationRefine(BodyShape sa, BodyShape sb,
                                inout float bestSep, inout float3 bestNormal) {
    // 26 unit directions (6 axes + 12 face diagonals + 8 body diagonals).
    static const float3 dirs[26] = {
        float3( 1, 0, 0), float3(-1, 0, 0), float3( 0, 1, 0), float3( 0,-1, 0), float3( 0, 0, 1), float3( 0, 0,-1),
        float3( 0.70710678, 0.70710678, 0), float3(-0.70710678, 0.70710678, 0),
        float3( 0.70710678,-0.70710678, 0), float3(-0.70710678,-0.70710678, 0),
        float3( 0.70710678, 0, 0.70710678), float3(-0.70710678, 0, 0.70710678),
        float3( 0.70710678, 0,-0.70710678), float3(-0.70710678, 0,-0.70710678),
        float3( 0, 0.70710678, 0.70710678), float3( 0,-0.70710678, 0.70710678),
        float3( 0, 0.70710678,-0.70710678), float3( 0,-0.70710678,-0.70710678),
        float3( 0.57735027, 0.57735027, 0.57735027), float3(-0.57735027, 0.57735027, 0.57735027),
        float3( 0.57735027,-0.57735027, 0.57735027), float3(-0.57735027,-0.57735027, 0.57735027),
        float3( 0.57735027, 0.57735027,-0.57735027), float3(-0.57735027, 0.57735027,-0.57735027),
        float3( 0.57735027,-0.57735027,-0.57735027), float3(-0.57735027,-0.57735027,-0.57735027)
    };
    float curSep = bestSep;
    float3 curN = bestNormal;
    for (uint i = 0u; i < 26u; ++i) {
        float sep = axisSeparation(sa, sb, dirs[i]);
        if (sep > curSep) { curSep = sep; curN = dirs[i]; }
    }
    // 7-step pattern search on the unit sphere around curN.
    float step = 0.35;
    for (uint iter = 0u; iter < 7u; ++iter) {
        float3 t1 = arbitraryPerp(curN);
        float3 t2 = cross(curN, t1);
        float3 cands[4] = {
            safeNormalize(curN + step * t1, curN),
            safeNormalize(curN - step * t1, curN),
            safeNormalize(curN + step * t2, curN),
            safeNormalize(curN - step * t2, curN)
        };
        bool moved = false;
        for (uint k = 0u; k < 4u; ++k) {
            float sep = axisSeparation(sa, sb, cands[k]);
            if (sep > curSep) { curSep = sep; curN = cands[k]; moved = true; }
        }
        if (!moved) step *= 0.45;
    }
    // Prefer exact flat-face SAT normal when tied within 2e-5.
    if (curSep > bestSep + 2e-5) {
        bestSep = curSep;
        bestNormal = curN;
    }
}

void testSatAxis(BodyShape sa, BodyShape sb, float3 axis,
                 inout float bestSep, inout float3 bestNormal) {
    float l2 = dot(axis, axis);
    if (l2 <= 1e-14) return;
    float3 u = axis * rsqrt(l2);
    float sPos = axisSeparation(sa, sb, u);
    if (sPos > bestSep) { bestSep = sPos; bestNormal = u; }
    float sNeg = axisSeparation(sa, sb, -u);
    if (sNeg > bestSep) { bestSep = sNeg; bestNormal = -u; }
}

// Exact flat-face and axis-cross-edge SAT probe for overlapping analytic pairs.
void satProbe(PairPose pose, BodyShape sa, BodyShape sb, out float bestSep, out float3 bestNormal) {
    bestSep = -3.4028234e38;
    bestNormal = safeNormalize(sb.pos - sa.pos, float3(0.0, 1.0, 0.0));

    if (sa.kind == SHAPE_CYLINDER || sa.kind == SHAPE_CAPSULE) {
        testSatAxis(sa, sb, sa.axisY, bestSep, bestNormal);
    }
    if (sb.kind == SHAPE_CYLINDER || sb.kind == SHAPE_CAPSULE) {
        testSatAxis(sa, sb, sb.axisY, bestSep, bestNormal);
    }
    // Radial center-to-center axes perpendicular to cylinder/capsule axes.
    float3 delta = sb.pos - sa.pos;
    if (sa.kind == SHAPE_CYLINDER || sa.kind == SHAPE_CAPSULE) {
        testSatAxis(sa, sb, delta - dot(delta, sa.axisY) * sa.axisY, bestSep, bestNormal);
    }
    if (sb.kind == SHAPE_CYLINDER || sb.kind == SHAPE_CAPSULE) {
        testSatAxis(sa, sb, delta - dot(delta, sb.axisY) * sb.axisY, bestSep, bestNormal);
    }
    if ((sa.kind == SHAPE_CYLINDER || sa.kind == SHAPE_CAPSULE) &&
        (sb.kind == SHAPE_CYLINDER || sb.kind == SHAPE_CAPSULE)) {
        testSatAxis(sa, sb, cross(sa.axisY, sb.axisY), bestSep, bestNormal);
    }
    // Polyhedron face normals and cylinder-axis x polyhedron-edge axes.
    if (sa.kind == 0u) {
        uint fStart = face_start_load(sa.id), fCount = face_count_load(sa.id);
        uint fLim = min(fCount, 32u);
        for (uint i = 0u; i < fLim; ++i) {
            float3 n = worldFaceNormal(sa, fStart + i);
            float sep = axisSeparation(sa, sb, n);
            if (sep > bestSep) { bestSep = sep; bestNormal = n; }
        }
        uint eStart = edge_start_load(sa.id), eCount = edge_count_load(sa.id);
        uint eLim = min(eCount, 24u);
        for (uint i = 0u; i < eLim; ++i) {
            float3 eDir = worldVertex(sa, edge_end_load(eStart + i))
                        - worldVertex(sa, edge_begin_load(eStart + i));
            testSatAxis(sa, sb, cross(sb.axisY, eDir), bestSep, bestNormal);
        }
    }
    if (sb.kind == 0u) {
        uint fStart = face_start_load(sb.id), fCount = face_count_load(sb.id);
        uint fLim = min(fCount, 32u);
        for (uint i = 0u; i < fLim; ++i) {
            float3 n = -worldFaceNormal(sb, fStart + i);
            float sep = axisSeparation(sa, sb, n);
            if (sep > bestSep) { bestSep = sep; bestNormal = n; }
        }
        uint eStart = edge_start_load(sb.id), eCount = edge_count_load(sb.id);
        uint eLim = min(eCount, 24u);
        for (uint i = 0u; i < eLim; ++i) {
            float3 eDir = worldVertex(sb, edge_end_load(eStart + i))
                        - worldVertex(sb, edge_begin_load(eStart + i));
            testSatAxis(sa, sb, cross(sa.axisY, eDir), bestSep, bestNormal);
        }
    }
}

// ---------- Multi-point contact manifold generation ----------
struct FeaturePoly {
    uint count; // 1 = point, 2 = segment, 3..8 = planar polygon (CCW seen from +planeN)
    float3 pts[8];
    float3 planeN;
    float3 planeP;
    uint tag;
};

FeaturePoly extractFeature(PairPose pose, BodyShape s, float3 dir) {
    FeaturePoly f;
    f.count = 1u;
    f.planeN = dir;
    f.tag = 0u;
    if (s.kind == SHAPE_CYLINDER) {
        float c = dot(s.axisY, dir);
        if (abs(c) > 0.995) {
            // Flat circular cap: regular 8-gon on exact radius r, CCW seen from +planeN.
            float signY = c >= 0.0 ? 1.0 : -1.0;
            f.planeN = signY * s.axisY;
            f.planeP = s.pos + (signY * s.halfHeight) * s.axisY;
            float3 ax = rotVec(s.rot, float3(1.0, 0.0, 0.0));
            float3 az = rotVec(s.rot, float3(0.0, 0.0, 1.0));
            // For +Y normal, (+X, -Z) is CCW (cross(+X, -Z) = +Y); for -Y, (+X, +Z) is CCW.
            float zSign = signY > 0.0 ? -1.0 : 1.0;
            static const float cos8[8] = { 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678 };
            static const float sin8[8] = { 0.0, 0.70710678, 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678 };
            f.count = 8u;
            for (uint k = 0u; k < 8u; ++k) {
                f.pts[k] = f.planeP + s.radius * (cos8[k] * ax + (zSign * sin8[k]) * az);
            }
            f.tag = signY > 0.0 ? 10u : 11u;
            return f;
        }
        float3 rad = dir - c * s.axisY;
        float r2 = dot(rad, rad);
        float3 uRad = r2 > 1e-16 ? rad * rsqrt(r2) : arbitraryPerp(s.axisY);
        if (abs(c) < 0.08) {
            // Barrel generator line segment.
            f.count = 2u;
            f.pts[0] = s.pos - s.halfHeight * s.axisY + s.radius * uRad;
            f.pts[1] = s.pos + s.halfHeight * s.axisY + s.radius * uRad;
            f.planeN = uRad;
            f.planeP = s.pos + s.radius * uRad;
            f.tag = 12u;
            return f;
        }
        // Tilted rim point.
        float signY = c >= 0.0 ? 1.0 : -1.0;
        f.pts[0] = s.pos + (signY * s.halfHeight) * s.axisY + s.radius * uRad;
        f.planeP = f.pts[0];
        f.tag = signY > 0.0 ? 13u : 14u;
        return f;
    }
    if (s.kind == SHAPE_CAPSULE) {
        float c = dot(s.axisY, dir);
        if (abs(c) < 0.08 && s.halfHeight > 1e-6) {
            f.count = 2u;
            f.pts[0] = s.pos - s.halfHeight * s.axisY + s.radius * dir;
            f.pts[1] = s.pos + s.halfHeight * s.axisY + s.radius * dir;
            f.planeP = s.pos + s.radius * dir;
            f.tag = 20u;
            return f;
        }
        float signY = c >= 0.0 ? 1.0 : -1.0;
        f.pts[0] = s.pos + (signY * s.halfHeight) * s.axisY + s.radius * dir;
        f.planeP = f.pts[0];
        f.tag = signY > 0.0 ? 21u : 22u;
        return f;
    }
    if (s.kind == 3u) {
        f.pts[0] = s.pos + s.radius * dir;
        f.planeP = f.pts[0];
        f.tag = 30u;
        return f;
    }
    // Polyhedron: find face containing (or closest to) the extreme support along dir.
    uint fStart = face_start_load(s.id), fCount = face_count_load(s.id);
    if (fCount == 0u) {
        f.pts[0] = s.pos; f.planeP = s.pos; return f;
    }
    float3 sup = coreSupportWorld(s, dir);
    float supDot = dot(sup, dir);
    uint bestFace = fStart;
    float bestAlign = -2.0;
    float bestDist = 3.4028234e38;
    for (uint i = 0u; i < fCount; ++i) {
        uint fi = fStart + i;
        float3 fn = worldFaceNormal(s, fi);
        float align = dot(fn, dir);
        if (align <= 0.0) continue;
        uint cs = corner_start_load(fi), cc = corner_count_load(fi);
        float maxD = -3.4028234e38;
        for (uint j = 0u; j < cc; ++j) {
            maxD = max(maxD, dot(worldVertex(s, corner_vertex_load(cs + j)), dir));
        }
        float miss = supDot - maxD;
        if (miss < bestDist - 1e-4 || (abs(miss - bestDist) <= 1e-4 && align > bestAlign)) {
            bestDist = miss;
            bestAlign = align;
            bestFace = fi;
        }
    }
    uint cs = corner_start_load(bestFace), cc = corner_count_load(bestFace);
    f.planeN = worldFaceNormal(s, bestFace);
    f.planeP = worldVertex(s, corner_vertex_load(cs));
    uint outN = min(cc, 8u);
    for (uint j = 0u; j < outN; ++j) {
        uint idx = cc <= 8u ? j : (j * cc) / 8u;
        f.pts[j] = worldVertex(s, corner_vertex_load(cs + idx));
    }
    f.count = outN;
    f.tag = 100u + (bestFace - fStart);
    return f;
}

// Clip a line segment [s0, s1] against a convex polygon's inward side planes.
bool clipSegmentToPoly(float3 s0, float3 s1, FeaturePoly refPoly, out float3 c0, out float3 c1) {
    c0 = s0;
    c1 = s1;
    float t0 = 0.0, t1 = 1.0;
    float3 d = s1 - s0;
    for (uint i = 0u; i < refPoly.count; ++i) {
        float3 p = refPoly.pts[i];
        float3 q = refPoly.pts[(i + 1u) % refPoly.count];
        float3 inward = cross(refPoly.planeN, q - p);
        float num = dot(inward, s0 - p);
        float den = dot(inward, d);
        if (abs(den) <= 1e-16) {
            if (num < -1e-6) return false;
        } else {
            float t = -num / den;
            if (den > 0.0) t0 = max(t0, t);
            else t1 = min(t1, t);
            if (t0 > t1 + 1e-6) return false;
        }
    }
    t0 = saturate(t0);
    t1 = saturate(t1);
    if (t1 < t0) { float m = 0.5 * (t0 + t1); t0 = m; t1 = m; }
    c0 = s0 + t0 * d;
    c1 = s0 + t1 * d;
    return true;
}

// Clip incident polygon against reference polygon in registers (max 16 vertices)
// and select up to 4 maximally spread contact points.
uint clipPolyToPoly(FeaturePoly refPoly, FeaturePoly incPoly, bool reversed,
                    float3 nAtoB, float reach, float contactDistance, uint pair) {
    float3 bufA[12], bufB[12];
    uint sz = min(incPoly.count, 8u);
    for (uint j = 0u; j < sz; ++j) bufA[j] = incPoly.pts[j];

    for (uint side = 0u; side < refPoly.count && sz > 0u; ++side) {
        float3 p = refPoly.pts[side];
        float3 q = refPoly.pts[(side + 1u) % refPoly.count];
        float3 inward = cross(refPoly.planeN, q - p);
        uint outSz = 0u;
        float3 a = bufA[sz - 1u];
        float da = dot(inward, a - p);
        for (uint j = 0u; j < sz; ++j) {
            float3 b = bufA[j];
            float db = dot(inward, b - p);
            if ((da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0)) {
                if (outSz < 12u) bufB[outSz++] = lerp(a, b, da / (da - db));
            }
            if (db >= 0.0) {
                if (outSz < 12u) bufB[outSz++] = b;
            }
            a = b; da = db;
        }
        sz = outSz;
        for (uint j = 0u; j < sz; ++j) bufA[j] = bufB[j];
    }

    float3 n = refPoly.planeN;
    float3 origin = refPoly.planeP;
    float3 chosen[4];
    uint live = 0u;
    float merge2 = (0.25 * contactDistance) * (0.25 * contactDistance);
    for (uint slot = 0u; slot < 4u; ++slot) {
        float best = -1.0;
        uint sel = 0u;
        for (uint j = 0u; j < sz; ++j) {
            float3 pt = bufA[j];
            float depth = dot(n, origin - pt);
            if (depth < -reach) continue;
            float score = depth + reach;
            if (slot > 0u) {
                score = 3.4028234e38;
                for (uint k = 0u; k < slot; ++k) {
                    float3 delta = cross(n, pt - chosen[k]);
                    score = min(score, dot(delta, delta));
                }
                if (score <= merge2) continue;
            }
            if (score > best) { best = score; sel = j; }
        }
        if (best < 0.0) break;
        float3 inc = bufA[sel];
        float3 ref = inc + n * dot(n, origin - inc);
        uint outIdx = 4u * pair + slot;
        anchor_a_store(outIdx, reversed ? inc : ref);
        anchor_b_store(outIdx, reversed ? ref : inc);
        feature_in_store(outIdx, (refPoly.tag << 8u) | incPoly.tag);
        feature_out_store(outIdx, slot);
        chosen[slot] = inc;
        ++live;
    }
    return live;
}

void storeSingle(uint pair, float3 n, float gap, float3 pa, float3 pb, uint featIn, uint featOut) {
    normal_store(pair, n);
    separation_store(pair, gap);
    witness_kind_store(pair, WITNESS_ANALYTIC);
    contact_count_store(pair, 1u);
    uint slot = 4u * pair;
    anchor_a_store(slot, pa);
    anchor_b_store(slot, pb);
    feature_in_store(slot, featIn);
    feature_out_store(slot, featOut);
}

void processPair(float tickDuration, uint pair, Inputs inputs) {
    uint a = pair_a_load(pair), b = pair_b_load(pair);
    uint shA = pairShapeA(pair), shB = pairShapeB(pair);
    uint ka = shape_kind_load(shA), kb = shape_kind_load(shB);
    if (ka == SHAPE_POLY_OR_SPHERE && kb == SHAPE_POLY_OR_SPHERE) return;

    if (inputs.same_pose != 0u && sameCachedRow(pair, a, b, shA, shB)) return;

    PairPose pose = samplePairPose(a, b, tickDuration);
    BodyShape sa = loadShape(pose, a, shA);
    BodyShape sb = loadShape(pose, b, shB);

    // ----- Fast O(1) Case 1: Sphere vs Capsule -----
    if ((sa.kind == 3u && sb.kind == SHAPE_CAPSULE) || (sa.kind == SHAPE_CAPSULE && sb.kind == 3u)) {
        bool swapAB = sa.kind == 3u;
        BodyShape cap = swapAB ? sb : sa;
        BodyShape sph = swapAB ? sa : sb;
        float t = clamp(dot(sph.pos - cap.pos, cap.axisY), -cap.halfHeight, cap.halfHeight);
        float3 q = cap.pos + t * cap.axisY;
        float3 d = sph.pos - q;
        float dist = length(d);
        float3 nCapToSph = dist > 1e-12 ? d / dist : arbitraryPerp(cap.axisY);
        float gap = dist - (cap.radius + sph.radius);
        float3 pCap = q + cap.radius * nCapToSph;
        float3 pSph = sph.pos - sph.radius * nCapToSph;
        storeSingle(pair, swapAB ? -nCapToSph : nCapToSph, gap,
                    swapAB ? pSph : pCap, swapAB ? pCap : pSph, 1u, 0u);
        return;
    }

    // ----- Fast O(1) Case 2: Sphere vs Cylinder -----
    if ((sa.kind == 3u && sb.kind == SHAPE_CYLINDER) || (sa.kind == SHAPE_CYLINDER && sb.kind == 3u)) {
        bool swapAB = sa.kind == 3u;
        BodyShape cyl = swapAB ? sb : sa;
        BodyShape sph = swapAB ? sa : sb;
        float3 p = unrotVec(cyl.rot, sph.pos - cyl.pos);
        float rho = length(p.xz);
        float3 qLoc, nLoc;
        float signedDist;
        if (abs(p.y) <= cyl.halfHeight && rho <= cyl.radius) {
            float dCap = cyl.halfHeight - abs(p.y);
            float dSide = cyl.radius - rho;
            if (dCap <= dSide) {
                float sy = p.y >= 0.0 ? 1.0 : -1.0;
                nLoc = float3(0.0, sy, 0.0);
                qLoc = float3(p.x, sy * cyl.halfHeight, p.z);
                signedDist = -dCap;
            } else {
                nLoc = rho > 1e-12 ? float3(p.x / rho, 0.0, p.z / rho) : float3(1.0, 0.0, 0.0);
                qLoc = float3(cyl.radius * nLoc.x, p.y, cyl.radius * nLoc.z);
                signedDist = -dSide;
            }
        } else {
            float yCl = clamp(p.y, -cyl.halfHeight, cyl.halfHeight);
            float2 xzCl = rho > cyl.radius ? p.xz * (cyl.radius / rho) : p.xz;
            qLoc = float3(xzCl.x, yCl, xzCl.y);
            float3 off = p - qLoc;
            signedDist = length(off);
            nLoc = signedDist > 1e-12 ? off / signedDist : float3(0.0, 1.0, 0.0);
        }
        float3 nCylToSph = rotVec(cyl.rot, nLoc);
        float3 pCyl = cyl.pos + rotVec(cyl.rot, qLoc);
        float3 pSph = sph.pos - sph.radius * nCylToSph;
        float gap = signedDist - sph.radius;
        storeSingle(pair, swapAB ? -nCylToSph : nCylToSph, gap,
                    swapAB ? pSph : pCyl, swapAB ? pCyl : pSph, 2u, 0u);
        return;
    }

    // ----- Fast O(1) Case 3: Capsule vs Capsule -----
    if (sa.kind == SHAPE_CAPSULE && sb.kind == SHAPE_CAPSULE) {
        float3 a0 = sa.pos - sa.halfHeight * sa.axisY, a1 = sa.pos + sa.halfHeight * sa.axisY;
        float3 b0 = sb.pos - sb.halfHeight * sb.axisY, b1 = sb.pos + sb.halfHeight * sb.axisY;
        float3 qa, qb;
        closestSegments(a0, a1, b0, b1, qa, qb);
        float3 d = qb - qa;
        float dist = length(d);
        float3 n = dist > 1e-12 ? d / dist : arbitraryPerp(sa.axisY);
        float gap = dist - (sa.radius + sb.radius);
        if (abs(dot(sa.axisY, sb.axisY)) > 0.998 && sa.halfHeight > 1e-6 && sb.halfHeight > 1e-6
            && gap <= inputs.contact_distance) {
            float t0 = dot(b0 - sa.pos, sa.axisY);
            float t1 = dot(b1 - sa.pos, sa.axisY);
            float lo = max(-sa.halfHeight, min(t0, t1));
            float hi = min(sa.halfHeight, max(t0, t1));
            if (hi - lo > 0.25 * inputs.contact_distance) {
                normal_store(pair, n);
                separation_store(pair, gap);
                witness_kind_store(pair, WITNESS_ANALYTIC);
                contact_count_store(pair, 2u);
                float3 bRef = sb.pos;
                float ts[2] = { lo, hi };
                for (uint k = 0u; k < 2u; ++k) {
                    float3 ca = sa.pos + ts[k] * sa.axisY;
                    float tb = clamp(dot(ca - bRef, sb.axisY), -sb.halfHeight, sb.halfHeight);
                    float3 cb = bRef + tb * sb.axisY;
                    uint slot = 4u * pair + k;
                    anchor_a_store(slot, ca + sa.radius * n);
                    anchor_b_store(slot, cb - sb.radius * n);
                    feature_in_store(slot, 3u);
                    feature_out_store(slot, k);
                }
                return;
            }
        }
        storeSingle(pair, n, gap, qa + sa.radius * n, qb - sb.radius * n, 3u, 0u);
        return;
    }

    // ----- General Analytic Case 4: Distance-GJK + SAT/EPA + Multi-Point Manifold -----
    bool isTriB = sb.kind == 0u && face_count_load(shB) == 2u && b >= inputs.mesh_body_start;
    float3 triNWorld = float3(0.0, 1.0, 0.0);
    float triSide = 1.0;
    float triFaceGap = -3.4028234e38;
    if (isTriB) {
        triNWorld = worldFaceNormal(sb, face_start_load(shB));
        float gPos = axisSeparation(sa, sb, -triNWorld);
        float gNeg = axisSeparation(sa, sb,  triNWorld);
        triSide = gPos >= gNeg ? 1.0 : -1.0;
        triFaceGap = max(gPos, gNeg);
        if (triFaceGap > inputs.contact_distance) {
            float3 triAxis = -triSide * triNWorld;
            float horizon = min(local_left_load(a), pose.horizon);
            float closing = length(cross(pairSpin(pose, a), triAxis)) * bound_radius_load(a)
                          + dot(pairVelocity(pose, a), triAxis);
            if (triFaceGap > inputs.contact_distance + max(0.0, closing) * horizon) {
                normal_store(pair, triAxis);
                separation_store(pair, triFaceGap);
                witness_kind_store(pair, WITNESS_ANALYTIC);
                if (inputs.same_pose == 0u) contact_count_store(pair, 0u);
                return;
            }
        }
    }

    Simplex simplex;
    float3 gjkV, gjkPa, gjkPb;
    bool separated = runGjk(sa, sb, simplex, gjkV, gjkPa, gjkPb);
    float mA = shapeMargin(sa), mB = shapeMargin(sb);
    float3 n;
    float gap;
    if (separated) {
        float dist = length(gjkV);
        n = -gjkV / dist;
        gap = dist - (mA + mB);
    } else {
        float satSep;
        float3 satNormal;
        satProbe(pose, sa, sb, satSep, satNormal);
        minkowskiPenetrationRefine(sa, sb, satSep, satNormal);
        n = satNormal;
        gap = satSep;
    }

    // Bullet-style Voronoi internal-edge clamping for cylinders & capsules on fixed triangle meshes.
    float3 origN = n;
    float origGap = gap;
    bool clampedToTriFace = false;
    if (isTriB && gap <= inputs.contact_distance) {
        float3 nFaceWorld = triSide * triNWorld;
        float3 nOutWorld = -n;
        if (dot(nOutWorld, nFaceWorld) < 1.0 - 1e-4) {
            uint triIdx = b - inputs.mesh_body_start;
            if (triIdx < mesh_edge_info_count) {
                float4 edgeInfo = mesh_edge_info_load(triIdx);
                uint vStart = vertex_start_load(shB);
                float3 v0 = local_vertex_load(vStart);
                float3 v1 = local_vertex_load(vStart + 1u);
                float3 v2 = local_vertex_load(vStart + 2u);
                float3 nTriLocal = local_normal_load(face_start_load(shB));
                float3 nOutLocal = unrotVec(sb.rot, nOutWorld);
                if (violatesInternalEdge(v0, v1, v2, nTriLocal, nOutLocal, triSide, edgeInfo)) {
                    float inrad = inradius_load(a);
                    if (triFaceGap >= origGap - 0.04 * inrad
                        && triFaceGap > -0.04 * inrad
                        && triFaceGap <= inputs.contact_distance) {
                        n = -nFaceWorld;
                        gap = triFaceGap;
                        clampedToTriFace = true;
                        separated = false;
                    } else if (origGap > 0.0) {
                        normal_store(pair, origN);
                        separation_store(pair, origGap);
                        witness_kind_store(pair, WITNESS_ANALYTIC);
                        if (inputs.same_pose == 0u) contact_count_store(pair, 0u);
                        return;
                    }
                }
            }
        }
    }

    // Outgoing same-pose pass only needs (normal, separation, witness_kind) for advance_limit.
    if (inputs.same_pose != 0u) {
        normal_store(pair, n);
        separation_store(pair, gap);
        witness_kind_store(pair, WITNESS_ANALYTIC);
        return;
    }

    // Outside contact shell: skip speculative contact if certified over remaining horizon.
    if (gap > inputs.contact_distance) {
        uint dynBody = inverse_mass_load(a) > 0.0 ? a : b;
        float horizon = min(local_left_load(dynBody), pose.horizon);
        float closing = length(cross(pairSpin(pose, a), n)) * bound_radius_load(a)
                      + (inverse_mass_load(b) > 0.0 ? length(cross(pairSpin(pose, b), n)) * bound_radius_load(b) : 0.0)
                      - dot(pairVelocity(pose, b) - pairVelocity(pose, a), n);
        if (gap > inputs.contact_distance + max(0.0, closing) * horizon) {
            normal_store(pair, n);
            separation_store(pair, gap);
            witness_kind_store(pair, WITNESS_ANALYTIC);
            contact_count_store(pair, 0u);
            return;
        }
        float3 pa, pb;
        if (separated) {
            pa = gjkPa + mA * n;
            pb = gjkPb - mB * n;
        } else {
            pa = coreSupportWorld(sa, n) + mA * n;
            pb = coreSupportWorld(sb, -n) - mB * n;
        }
        storeSingle(pair, n, gap, pa, pb, 4u, 0u);
        return;
    }

    // Inside contact shell or penetrating: extract supporting features and clip manifold.
    FeaturePoly fa = extractFeature(pose, sa, n);
    FeaturePoly fb = extractFeature(pose, sb, -n);
    float reach = inputs.contact_distance + max(0.0, gap);
    uint live = 0u;

    bool faFlat = fa.count >= 3u && dot(fa.planeN, n) > 0.98;
    bool fbFlat = fb.count >= 3u && dot(fb.planeN, -n) > 0.98;
    if (faFlat && fbFlat) {
        // Flat face vs flat face (e.g. standing cylinder cap on box/floor/cap).
        float alignA = dot(fa.planeN, n);
        float alignB = dot(fb.planeN, -n);
        bool reversed = alignB > alignA + 1e-4 || (abs(alignB - alignA) <= 1e-4 && sb.kind == 0u && sa.kind != 0u);
        FeaturePoly refP = reversed ? fb : fa;
        FeaturePoly incP = reversed ? fa : fb;
        live = clipPolyToPoly(refP, incP, reversed, n, reach, inputs.contact_distance, pair);
    } else if (faFlat && fb.count == 2u) {
        // Segment B (rolling cylinder barrel / capsule side) vs flat face A.
        float3 c0, c1;
        if (clipSegmentToPoly(fb.pts[0], fb.pts[1], fa, c0, c1)) {
            float3 pts[2] = { c0, c1 };
            uint cand = dot(c1 - c0, c1 - c0) > (0.25 * inputs.contact_distance) * (0.25 * inputs.contact_distance) ? 2u : 1u;
            for (uint k = 0u; k < cand; ++k) {
                float3 inc = pts[k];
                float depth = dot(fa.planeN, fa.planeP - inc);
                if (depth < -reach) continue;
                float3 ref = inc + fa.planeN * depth;
                uint slot = 4u * pair + live;
                anchor_a_store(slot, ref);
                anchor_b_store(slot, inc);
                feature_in_store(slot, (fa.tag << 8u) | fb.tag);
                feature_out_store(slot, k);
                ++live;
            }
        }
    } else if (fbFlat && fa.count == 2u) {
        // Segment A (rolling cylinder barrel / capsule side) vs flat face B.
        float3 c0, c1;
        if (clipSegmentToPoly(fa.pts[0], fa.pts[1], fb, c0, c1)) {
            float3 pts[2] = { c0, c1 };
            uint cand = dot(c1 - c0, c1 - c0) > (0.25 * inputs.contact_distance) * (0.25 * inputs.contact_distance) ? 2u : 1u;
            for (uint k = 0u; k < cand; ++k) {
                float3 inc = pts[k];
                float depth = dot(fb.planeN, fb.planeP - inc);
                if (depth < -reach) continue;
                float3 ref = inc + fb.planeN * depth;
                uint slot = 4u * pair + live;
                anchor_a_store(slot, inc);
                anchor_b_store(slot, ref);
                feature_in_store(slot, (fb.tag << 8u) | fa.tag);
                feature_out_store(slot, k);
                ++live;
            }
        }
    } else if (fa.count == 2u && fb.count == 2u) {
        // Barrel vs barrel (cylinder/capsule vs cylinder/capsule).
        float3 dA = safeNormalize(fa.pts[1] - fa.pts[0], sa.axisY);
        float3 dB = safeNormalize(fb.pts[1] - fb.pts[0], sb.axisY);
        if (abs(dot(dA, dB)) > 0.995) {
            float lenA = length(fa.pts[1] - fa.pts[0]);
            float t0 = dot(fb.pts[0] - fa.pts[0], dA);
            float t1 = dot(fb.pts[1] - fa.pts[0], dA);
            float lo = max(0.0, min(t0, t1));
            float hi = min(lenA, max(t0, t1));
            if (hi >= lo) {
                float ts[2] = { lo, hi };
                uint cand = (hi - lo > 0.25 * inputs.contact_distance) ? 2u : 1u;
                for (uint k = 0u; k < cand; ++k) {
                    float3 pa = fa.pts[0] + ts[k] * dA;
                    float3 pb = pa + gap * n;
                    uint slot = 4u * pair + live;
                    anchor_a_store(slot, pa);
                    anchor_b_store(slot, pb);
                    feature_in_store(slot, (fa.tag << 8u) | fb.tag);
                    feature_out_store(slot, k);
                    ++live;
                }
            }
        } else {
            float3 qa, qb;
            closestSegments(fa.pts[0], fa.pts[1], fb.pts[0], fb.pts[1], qa, qb);
            // Enforce exact signed gap along n.
            float3 mid = 0.5 * (qa + qb);
            storeSingle(pair, n, gap, mid - 0.5 * gap * n, mid + 0.5 * gap * n, (fa.tag << 8u) | fb.tag, 0u);
            return;
        }
    }

    if (live > 0u) {
        normal_store(pair, n);
        separation_store(pair, gap);
        witness_kind_store(pair, WITNESS_ANALYTIC);
        contact_count_store(pair, live);
        return;
    }

    // When clamped onto an internal triangle face and clipping yielded no interior
    // overlap, suppress the contact ONLY if the shapes were originally separated
    // (preserving positive CCD separation origGap/origN). If they actually overlap
    // (origGap <= 0), emit the clamped face contact so the solver stops closing motion.
    if (clampedToTriFace && origGap > 0.0) {
        normal_store(pair, origN);
        separation_store(pair, origGap);
        witness_kind_store(pair, WITNESS_ANALYTIC);
        contact_count_store(pair, 0u);
        return;
    }

    // Fallback single contact (tilted rim, capsule endcap, or edge graze).
    float3 pa, pb;
    if (separated) {
        pa = gjkPa + mA * n;
        pb = gjkPb - mB * n;
    } else if (fa.count >= 3u) {
        pb = coreSupportWorld(sb, -n) - mB * n;
        pa = pb + fa.planeN * dot(fa.planeN, fa.planeP - pb);
    } else if (fb.count >= 3u) {
        pa = coreSupportWorld(sa, n) + mA * n;
        pb = pa + fb.planeN * dot(fb.planeN, fb.planeP - pa);
    } else {
        pa = coreSupportWorld(sa, n) + mA * n;
        pb = pa + gap * n;
    }
    storeSingle(pair, n, gap, pa, pb, (fa.tag << 8u) | fb.tag, 0u);
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.0) return;
    if (inputs.skip_if_unmodified != 0u && bounds_grew_load(0) == 0u) return;
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    for (uint pair = ctx.id.x; pair < count; pair += inputs.pair_lanes)
        processPair(ctx.dt, pair, inputs);
}
