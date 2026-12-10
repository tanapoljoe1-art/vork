// Shipped secondary-hit wavefront reflection resolve: combines per-sample
// shaded hits from hit_eval_pending into reflection_accumulation or output
// without importing lighting, BSDFs, or ray traversal.
import loop_bound;
import vork_constants;

struct ReflectionDispatch { uint4 work; uint4 packet; };

[[vk::binding(0,0)]] [[vk::image_format("rgba32f")]] RWTexture2DArray<float4> output : register(u0);
[[vk::binding(1,0)]] ConstantBuffer<ReflectionDispatch> reflection_dispatch : register(b0);
[[vk::binding(2,0)]] RWStructuredBuffer<float4> reflection_accumulation : register(u1);
[[vk::binding(3,0)]] ConstantBuffer<uint4> hit_eval_config : register(b2);
[[vk::binding(4,0)]] StructuredBuffer<uint> hit_eval_bins : register(t3);
[[vk::binding(5,0)]] StructuredBuffer<float4> hit_eval_pending : register(t4);
[[vk::binding(6,0)]] ConstantBuffer<uint4> resolve_params : register(b5);

static const uint REFL_PEND_WORDS = 7u;

uint hit_wf_pixel_head_at(uint local_pixel) {
    return 3u + 3u * hit_eval_config.z + hit_eval_config.y + local_pixel;
}

[shader("compute")]
[numthreads(REG_COMPUTE_TILE * REG_COMPUTE_TILE, 1, 1)]
void reflections_resolve(uint3 gid : SV_DispatchThreadID) {
    let max_chunk_pixels = hit_eval_config.w / REG_REFLECTION_CLASSES;
    if (gid.x >= max_chunk_pixels) { return; }
    let local_thread = gid.x * REG_REFLECTION_CLASSES + gid.z;
    var node = hit_eval_bins[hit_wf_pixel_head_at(local_thread)];
    if (node == 0xffffffffu) { return; }
    uint w, h, layers;
    output.GetDimensions(w, h, layers);
    let size = uint2(w, h);
    let reflection_range = reflection_dispatch.work;
    let pixel = (reflection_range.w & ~REG_REFLECTION_MERGED_SLOTS) + gid.x;
    if (pixel >= size.x * size.y || pixel >= reflection_dispatch.packet.y) { return; }
    let pixel_xy = uint2(pixel % size.x, pixel / size.x);
    let partial = hit_eval_pending[hit_eval_config.y * REFL_PEND_WORDS + local_thread];
    var total = partial.rgb;
    let source_tag = partial.w;
    // Every node in this thread's acyclic list was allocated once from
    // hit_eval_pending[0..max_hits) by reflections_trace; continuation rounds
    // update orig_id in place without appending nodes.
    let max_hits = hit_eval_config.y;
    for (uint step = 0u; node != 0xffffffffu; step++) {
        if (loop_exhausted(node >= max_hits ? max_hits : step, max_hits, REG_LOOP_SITE_REFLECTION_RESOLVE)) return;
        let p0 = asuint(hit_eval_pending[node * REFL_PEND_WORDS + 0u]);
        let source = hit_eval_pending[node * REFL_PEND_WORDS + 1u].xyz;
        let scale = hit_eval_pending[node * REFL_PEND_WORDS + 3u].xyz;
        total += source * scale;
        node = p0.w;
    }
    let at = (pixel_xy.y * size.x + pixel_xy.x) * REG_REFLECTION_CLASSES + gid.z;
    if (reflection_range.x != 0u) { total += reflection_accumulation[at].rgb; }
    let frame_samples = resolve_params.x;
    if (reflection_range.y >= frame_samples) {
        output[uint3(pixel_xy, gid.z)] = float4(total / float(frame_samples), source_tag);
    } else {
        reflection_accumulation[at] = float4(total, 0.);
    }
}
