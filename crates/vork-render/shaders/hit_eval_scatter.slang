// Secondary hit wavefront scatter: partitions queued hit indices into
// per-material contiguous bins using the shared Group 0 wavefront layout.
[[vk::binding(0,0)]] ConstantBuffer<uint4> hit_eval_config : register(b0);
[[vk::binding(1,0)]] RWStructuredBuffer<float4> hit_eval_requests : register(u1);
[[vk::binding(2,0)]] RWStructuredBuffer<uint> hit_eval_bins : register(u2);
[[vk::binding(3,0)]] RWStructuredBuffer<float4> hit_eval_transfer : register(u3);
[[vk::binding(4,0)]] RWStructuredBuffer<float4> hit_eval_pending : register(u4);

[shader("compute")]
[numthreads(64,1,1)]
void scatter(uint3 gid : SV_DispatchThreadID) {
    let slot = gid.x;
    if (slot >= hit_eval_bins[0u]) { return; }
    let bins = hit_eval_config.z;
    let tag = asuint(hit_eval_requests[slot * 4u + 0u].w) & 0x00ffffffu;
    if (tag >= bins) { return; }
    uint pos;
    InterlockedAdd(hit_eval_bins[3u + 2u * bins + tag], 1u, pos);
    hit_eval_bins[3u + 3u * bins + pos] = slot;
}
