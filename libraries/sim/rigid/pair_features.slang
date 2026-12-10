// Valid CCD gap and axis without a manifold witness.
static const uint separatedAxis = 5;

float3 rotatePairFeature(float4 rotation, float3 local) {
    float3 t = 2. * cross(rotation.xyz, local);
    return local + rotation.w * t + cross(rotation.xyz, t);
}

float3 unrotatePairFeature(float4 rotation, float3 world) {
    float3 t = 2. * cross(-rotation.xyz, world);
    return world + rotation.w * t + cross(-rotation.xyz, t);
}

// Orthonormal world-space basis columns (images of local +X, +Y, +Z).
// Using explicit columns avoids matrix row/column layout ambiguity across backends.
struct Basis {
    float3 x, y, z;
};

Basis basisFromQuat(float4 q) {
    float x2 = q.x + q.x, y2 = q.y + q.y, z2 = q.z + q.z;
    float xx = q.x * x2, xy = q.x * y2, xz = q.x * z2;
    float yy = q.y * y2, yz = q.y * z2, zz = q.z * z2;
    float wx = q.w * x2, wy = q.w * y2, wz = q.w * z2;
    Basis b;
    b.x = float3(1. - (yy + zz), xy + wz,        xz - wy);
    b.y = float3(xy - wz,        1. - (xx + zz), yz + wx);
    b.z = float3(xz + wy,        yz - wx,        1. - (xx + yy));
    return b;
}

float3 basisMul(Basis b, float3 v) {
    return b.x * v.x + b.y * v.y + b.z * v.z;
}

float3 basisMulT(Basis b, float3 v) {
    return float3(dot(b.x, v), dot(b.y, v), dot(b.z, v));
}

// Instanced shape tables store immutable local vertices and outward normals
// once per unique shape. Transform to world space using the body's pose.
float3 bodyVertex(PairPose pose, uint body, uint row) {
    return pairCentre(pose, body) + rotatePairFeature(pairRotation(pose, body), local_vertex_load(row));
}

float3 bodyFaceNormal(PairPose pose, uint body, uint row) {
    return rotatePairFeature(pairRotation(pose, body), local_normal_load(row));
}

#ifdef RIGID_COMPOUND
float4 mulCompoundQuat(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
                  a.w * b.w - dot(a.xyz, b.xyz));
}
float3 shapeCentre(PairPose pose, uint body, uint shape) {
    if (shape == body) return pairCentre(pose, body);
    return pairCentre(pose, body) + rotatePairFeature(pairRotation(pose, body), part_offset_load(shape));
}
float4 shapeRotation(PairPose pose, uint body, uint shape) {
    if (shape == body) return pairRotation(pose, body);
    return normalize(mulCompoundQuat(pairRotation(pose, body), part_rotation_load(shape)));
}
#else
float3 shapeCentre(PairPose pose, uint body, uint shape) { return pairCentre(pose, body); }
float4 shapeRotation(PairPose pose, uint body, uint shape) { return pairRotation(pose, body); }
#endif

float3 shapeVertex(PairPose pose, uint body, uint shape, uint row) {
    return shapeCentre(pose, body, shape) + rotatePairFeature(shapeRotation(pose, body, shape), local_vertex_load(row));
}

float3 shapeFaceNormal(PairPose pose, uint body, uint shape, uint row) {
    return rotatePairFeature(shapeRotation(pose, body, shape), local_normal_load(row));
}

// Canonical box edge index (0..11) for axis i in {0,1,2} extreme along localDir.
uint canonicalBoxEdge(uint axis, float3 localDir) {
    if (axis == 0u) return (localDir.y > 0. ? 1u : 0u) + (localDir.z > 0. ? 2u : 0u);
    if (axis == 1u) return 4u + (localDir.x > 0. ? 1u : 0u) + (localDir.z > 0. ? 2u : 0u);
    return 8u + (localDir.x > 0. ? 1u : 0u) + (localDir.y > 0. ? 2u : 0u);
}

// Bullet-style Voronoi internal-edge normal cone test (adapted from Bullet
// Physics btInternalEdgeUtility, zlib license). `v0, v1, v2`, `nTri` (unit
// normal of (v1-v0)x(v2-v0)), and `nOut` (unit normal pointing from triangle
// toward the colliding body) must be in the same coordinate frame. `side` is
// +1 on the +nTri side or -1 on the -nTri side. `edgeInfo.xyz` holds the
// signed neighbor dihedral angles in [-pi, pi] (> 4.0 for open boundary edges)
// for edges (v0->v1), (v1->v2), (v2->v0).
bool violatesInternalEdge(float3 v0, float3 v1, float3 v2, float3 nTri,
                          float3 nOut, float side, float4 edgeInfo) {
    float3 nFace = side * nTri;
    float projFace = dot(nOut, nFace);
    float3 verts[3] = { v0, v1, v2 };
    float angles[3] = { edgeInfo.x, edgeInfo.y, edgeInfo.z };
    for (uint e = 0u; e < 3u; ++e) {
        float ea = angles[e];
        if (ea > 4.0) continue; // open boundary edge: unclamped
        float3 edgeVec = verts[(e + 1u) % 3u] - verts[e];
        float3 outRaw = cross(edgeVec, nTri);
        float len2 = dot(outRaw, outRaw);
        if (len2 <= 1e-20) continue;
        float projOut = dot(nOut, outRaw * rsqrt(len2));
        if (projOut <= 1e-4) continue;
        float convexAngle = max(0.0, -side * ea);
        float tilt = atan2(projOut, projFace);
        if (tilt > convexAngle + 1e-3) return true;
    }
    return false;
}
