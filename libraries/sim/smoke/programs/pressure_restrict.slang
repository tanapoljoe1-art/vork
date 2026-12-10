// Restrict packed or unpacked fine pressure RHS to one coarse value per active 8^3 tile.
// Summing all 512 entries of a tile is invariant under intra-tile colour packing.
struct Inputs {};
groupshared float accum[64];

void compute(ComputeContext ctx, Inputs inputs) {
    uint lane = ctx.id.x & 63u;
    uint count = min(required_load(0), keys_count);
    for (uint row = ctx.id.x >> 6; row < count; row += MG_RESTRICT_GROUPS) {
        float sum = 0.;
        for (uint off = lane; off < 512u; off += 64u) {
            sum += fine_rhs_load(512u * row + off);
        }
        accum[lane] = sum;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 32u; step > 0u; step >>= 1) {
            if (lane < step) accum[lane] += accum[lane + step];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u) {
            uint key = keys_load(row);
            coarse_rhs_store(key, accum[0] / 512.);
            coarse_p_store(key, 0.);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
