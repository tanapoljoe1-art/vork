// Density- and temperature-gated cell-centred vorticity for smoke plumes and fire.
// Gating smoothly to zero in clear ambient air prevents amplifying velocity jumps at
// sparse ambient tile boundaries while preserving vorticity inside both smoke and hot flame cores.
// Stores components into three scratch scalar columns (zero extra per-cell memory).
struct Inputs {
    float3 cell;
};

uint curl_index(int3 p, uint3 dims) {
    if (any(p < 0) || any(p >= int3(dims))) return 0xffffffffu;
    uint row = page_load(sparse_tile_key(uint3(p), page_dims));
    return row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(p));
}

float3 face_velocity(uint j) {
    if (j == 0xffffffffu) return float3(0.);
    float3 v = v1_load(j);
#ifdef SMOKE_COLLIDERS
    float3 cov = covered_load(j);
    if (any(cov > 0.))
        v = (1. - cov) * v + wall_velocity_load(j);
#endif
    return v;
}

float3 centred_advected(int3 p, uint3 dims) {
    uint j = curl_index(p, dims);
    float3 u = face_velocity(j);
    for (int axis = 0; axis < 3; ++axis) {
        int3 e = int3(0); e[axis] = 1;
        uint next = curl_index(p + e, dims);
        u[axis] = .5 * (u[axis] + face_velocity(next)[axis]);
    }
    return u;
}

void compute(ComputeContext ctx, Inputs inputs) {
    uint id = ctx.id.x;
    uint3 dims = shape_load(0);
    int3 p = int3(sparse_cell_coord(keys_load(id >> 9), id & 511u, page_dims));
    float gate = saturate(max(d_load(id) / 0.02, t_load(id) / 100.));
#ifdef SMOKE_COLLIDERS
    // Keep vorticity confinement active in moving-collider wakes right behind
    // freshly swept solid cells where solid_faces cleared local density to 0.
    if (gate < 1.) {
        float wmag = length(wall_velocity_load(id));
        for (int a = 0; a < 3; ++a) {
            int3 e = int3(0); e[a] = 1;
            uint jp = curl_index(p + e, dims);
            uint jm = curl_index(p - e, dims);
            if (jp != 0xffffffffu) {
                wmag = max(wmag, length(wall_velocity_load(jp)));
                gate = max(gate, saturate(d_load(jp) / 0.03));
            }
            if (jm != 0xffffffffu) {
                wmag = max(wmag, length(wall_velocity_load(jm)));
                gate = max(gate, saturate(d_load(jm) / 0.03));
            }
        }
        if (wmag > 0.02) gate = max(gate, saturate(wmag * 2.0));
    }
#endif
    if (gate <= 0.) {
        curl_x_store(id, 0.);
        curl_y_store(id, 0.);
        curl_z_store(id, 0.);
        return;
    }
    float3 ux = (centred_advected(p + int3(1, 0, 0), dims) - centred_advected(p - int3(1, 0, 0), dims)) / (2. * inputs.cell.x);
    float3 uy = (centred_advected(p + int3(0, 1, 0), dims) - centred_advected(p - int3(0, 1, 0), dims)) / (2. * inputs.cell.y);
    float3 uz = (centred_advected(p + int3(0, 0, 1), dims) - centred_advected(p - int3(0, 0, 1), dims)) / (2. * inputs.cell.z);
    float3 w = gate * float3(uy.z - uz.y, uz.x - ux.z, ux.y - uy.x);
    curl_x_store(id, w.x);
    curl_y_store(id, w.y);
    curl_z_store(id, w.z);
}
