// Shared local-space support queries for convex polyhedra and boxes.
// Requires box_half, vertex_start, vertex_count, neighbor_start, neighbor_vertex, local_vertex.

uint localSupportVertex(uint hull, float3 dir) {
    uint start = vertex_start_load(hull);
    uint count = vertex_count_load(hull);
    if (count <= 1u) return start;
    if (count > 8u && neighbor_start_load(start) != neighbor_start_load(start + 1u)) {
        uint vertex = start;
        float value = dot(local_vertex_load(vertex), dir);
        for (uint step = 1u; step < count; ++step) {
            uint next = vertex;
            uint end = neighbor_start_load(vertex + 1u);
            for (uint i = neighbor_start_load(vertex); i < end; ++i) {
                uint candidate = neighbor_vertex_load(i);
                float projection = dot(local_vertex_load(candidate), dir);
                if (projection > value) { value = projection; next = candidate; }
            }
            if (next == vertex) break;
            vertex = next;
        }
        return vertex;
    }
    uint bestIdx = start;
    float bestVal = dot(local_vertex_load(start), dir);
    for (uint i = 1u; i < count; ++i) {
        float val = dot(local_vertex_load(start + i), dir);
        if (val > bestVal) { bestVal = val; bestIdx = start + i; }
    }
    return bestIdx;
}

// Local-space support point of body along localDir.
float3 localSupportPoint(uint body, float3 localDir) {
    float3 half = box_half_load(body);
    if (half.x > 0.) {
        return float3(localDir.x >= 0. ? half.x : -half.x,
                      localDir.y >= 0. ? half.y : -half.y,
                      localDir.z >= 0. ? half.z : -half.z);
    }
    if (vertex_count_load(body) == 0u) return float3(0.);
    return local_vertex_load(localSupportVertex(body, localDir));
}

// Local-space scalar support value max_{v in body} dot(v, localDir).
float localSupportDot(uint body, float3 localDir) {
    float3 half = box_half_load(body);
    if (half.x > 0.) return dot(half, abs(localDir));
    if (vertex_count_load(body) == 0u) return 0.;
    return dot(local_vertex_load(localSupportVertex(body, localDir)), localDir);
}
