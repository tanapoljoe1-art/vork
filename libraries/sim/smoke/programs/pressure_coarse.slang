#include "sim/sparse/grid.slang"

// Red/black SOR on the active 8^3-tile coarse grid (spacing H = 8 * cell).
// Closed faces impose Neumann dp/dn = 0; open domain faces impose ambient p = 0
// half a coarse cell outside; inactive sparse neighbours impose ambient p = 0 one
// coarse cell away, matching the fine open-air tile boundary condition.
struct Inputs {
    float3 cell;
    int colour = 0;
    float relaxation = 1.5;
};

float coarse_value(int3 q) {
    if (any(q < 0) || any(q >= int3(page_dims))) return 0.;
    uint key = uint(q.x) + page_dims.x * (uint(q.y) + page_dims.y * uint(q.z));
    return page_load(key) == 0xffffffffu ? 0. : coarse_p_load(key);
}

void compute(ComputeContext ctx, Inputs inputs) {
    uint count = min(required_load(0), keys_count);
    float h = 8. * inputs.cell.x;
    float h2 = h * h;
    for (uint row = ctx.id.x; row < count; row += MG_COARSE_LANES) {
        uint key = keys_load(row);
        int3 q = int3(sparse_tile_coord(key, page_dims));
        if (((q.x + q.y + q.z) & 1) != inputs.colour) continue;
        float sum = 0., diag = 6.;
        for (int axis = 0; axis < 3; ++axis) {
            int3 e = int3(0); e[axis] = 1;
            uint closed = (CLOSED_FACES >> (2u * uint(axis))) & 3u;
            if (q[axis] == 0) {
                diag += (closed & 1u) != 0u ? -1. : 1.;
            } else {
                sum += coarse_value(q - e);
            }
            if (q[axis] + 1 == int(page_dims[axis])) {
                diag += (closed & 2u) != 0u ? -1. : 1.;
            } else {
                sum += coarse_value(q + e);
            }
        }
        if (diag > 0.) {
            float target = (sum - coarse_rhs_load(key) * h2) / diag;
            coarse_p_store(key, lerp(coarse_p_load(key), target, inputs.relaxation));
        }
    }
}
