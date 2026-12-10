#include "sim/sparse/grid.slang"

// Trilinear prolongation from the 8^3-tile coarse grid into the fine pressure column.
// Writes directly to the packed red/black slot layout when SMOKE_PACKED_PRESSURE is set.
struct Inputs {};

float coarse_sample(int3 q) {
    for (int axis = 0; axis < 3; ++axis) {
        uint closed = (CLOSED_FACES >> (2u * uint(axis))) & 3u;
        if (q[axis] < 0) {
            if ((closed & 1u) != 0u) q[axis] = 0;
            else return 0.;
        } else if (q[axis] >= int(page_dims[axis])) {
            if ((closed & 2u) != 0u) q[axis] = int(page_dims[axis]) - 1;
            else return 0.;
        }
    }
    uint key = uint(q.x) + page_dims.x * (uint(q.y) + page_dims.y * uint(q.z));
    return page_load(key) == 0xffffffffu ? 0. : coarse_p_load(key);
}

void compute(ComputeContext ctx, Inputs inputs) {
    uint count = min(required_load(0), keys_count);
    uint offset = ctx.id.x & 511u;
    for (uint row = ctx.id.x >> 9; row < count; row += MG_PROLONG_TILES) {
        uint3 cell = sparse_cell_coord(keys_load(row), offset, page_dims);
        float3 q = (float3(cell) + .5) / 8. - .5;
        int3 base = int3(floor(q));
        float3 w = frac(q);
        float value = 0.;
        for (int z = 0; z < 2; ++z)
            for (int y = 0; y < 2; ++y)
                for (int x = 0; x < 2; ++x) {
                    float3 a = lerp(1. - w, w, float3(x, y, z));
                    value += a.x * a.y * a.z * coarse_sample(base + int3(x, y, z));
                }
        uint slot = 512u * row + offset;
#ifdef SMOKE_PACKED_PRESSURE
        slot = sparse_packed_colour_slot(slot);
#endif
        pressure_store(slot, value);
    }
}
