// The workgroup count is fixed at install. Each lane walks disjoint slots of
// the admitted compact rows after growth. Clipped edge cells never run a law.
#undef compute
void compute(ComputeContext ctx, Inputs inputs) {
#ifdef SPARSE_CELL_COLOUR
    uint rowStart = ctx.id.x >> 8;
    uint offset = (ctx.id.x & 255u) << 1;
    offset |= (uint(SPARSE_CELL_COLOUR) ^ (offset >> 3) ^ (offset >> 6)) & 1u;
#else
    uint rowStart = ctx.id.x >> 9;
    uint offset = ctx.id.x & 511u;
#endif
    uint count = required_load(0);
    if (ctx.dt > 0.) count = min(count, keys_count);
    for (uint row = rowStart; row < count; row += SPARSE_TILE_LANES) {
#if !defined(SPARSE_COMPLETE_TILES) && !defined(SPARSE_GROUP_TRAVERSAL)
        uint3 cell = sparse_cell_coord(keys_load(row),offset,page_dims);
        if (any(cell >= shape_load(0))) continue;
#endif
        ComputeContext local = ctx;
        local.id.x = row*512u + offset;
        sparse_cell_pass(local,inputs);
    }
}
