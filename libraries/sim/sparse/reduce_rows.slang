// One workgroup owns a committed row. The caller reduces its lane's cells
// into four maxima and consumes the row result before the directory changes.
groupshared float4 tileSignal[64];
void compute(ComputeContext tick, Inputs i) {
    if (tick.dt <= 0.) return;
    uint lane = tick.id.x % 64u;
    uint count = min(required_load(0),keys_count);
    for (uint row = tick.id.x / 64u; row < count; row += SPARSE_ROW_GROUPS) {
        uint key = keys_load(row);
        tileSignal[lane] = sparse_row_signal(key,row,lane,tick,i);
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (lane < stride) tileSignal[lane] = max(tileSignal[lane],tileSignal[lane + stride]);
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u) sparse_commit_signal(key,tileSignal[0],tick,i);
        GroupMemoryBarrierWithGroupSync();
    }
}
