// Shipped secondary-hit wavefront GI resolve: combines per-ray shaded
// contributions from hit_eval_pending into gi_accumulation, output,
// incident_output, and gi_guide without importing lighting or BSDFs.
import vork_constants;
import vork_prelude;
import gi_guide;

struct GiSources { uint4 topology; uint4 batch; uint4 tile; };
struct GiQuery {
    float4 accumulation;
    float4 position_world;
    float4 normal_view;
    float4 geometric_active;
    float4 error;
    float4 moments;
};

[[vk::binding(0,0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> output : register(u0);
[[vk::binding(1,0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> incident_output : register(u1);
[[vk::binding(2,0)]] Texture2D<uint> demand_mask : register(t2);
[[vk::binding(3,0)]] ConstantBuffer<GiSources> gi_source_data : register(b0);
[[vk::binding(4,0)]] RWStructuredBuffer<GiQuery> gi_accumulation : register(u1);
[[vk::binding(5,0)]] RWStructuredBuffer<GiGuideRecord> gi_guide : register(u2);
[[vk::binding(6,0)]] ConstantBuffer<uint4> hit_eval_config : register(b3);
[[vk::binding(7,0)]] StructuredBuffer<float4> hit_eval_requests : register(t4);
[[vk::binding(8,0)]] StructuredBuffer<uint> hit_eval_bins : register(t5);
[[vk::binding(9,0)]] StructuredBuffer<float4> hit_eval_pending : register(t6);

static const uint GI_PEND_WORDS = 3u;
static const uint GI_PEND_FLAG_LIGHT_PILOT = 2u;
static const uint GI_PEND_FLAG_HAS_HIT = 8u;

uint hit_wf_pixel_head_at(uint local_pixel) {
    return 3u + 3u * hit_eval_config.z + hit_eval_config.y + local_pixel;
}

uint2 output_size() {
    uint w, h;
    output.GetDimensions(w, h);
    return uint2(w, h);
}

[shader("compute")]
[numthreads(REG_COMPUTE_TILE, REG_COMPUTE_TILE, 1)]
void gi_resolve(uint3 gid : SV_DispatchThreadID) {
    if (any(gid.xy >= gi_source_data.tile.zw)) return;
    let local_pixel = gid.y * gi_source_data.tile.z + gid.x;
    var node = hit_eval_bins[hit_wf_pixel_head_at(local_pixel)];
    if (node == 0xffffffffu) return;
    gid.xy += gi_source_data.tile.xy;
    if (gid.y >= gi_source_data.batch.z) return;
    let size = output_size();
    let at = gid.y * size.x + gid.x;
    gid.y += gi_source_data.batch.y;
    if (any(gid.xy >= size)) return;
    let begin = gi_source_data.batch.x;
    let pilot = gi_source_data.batch.w == 1u;
    let prepared = gi_accumulation[at];
    let n = prepared.normal_view.xyz;
    let view_depth = prepared.normal_view.w;
    let rays = uint(prepared.error.w);
    let end = pilot ? rays : min(begin + REG_GI_RAY_BATCH, rays);
    let full_world = prepared.geometric_active.w > 1.5;
    var incident = pilot ? float3(0.) : prepared.accumulation.xyz;
    let hits = pilot ? 0. : prepared.accumulation.w;
    var moments = pilot ? float4(0.) : prepared.moments;
    var learned = pilot ? prepared.accumulation : float4(0.);
    var budget = pilot ? prepared.moments : float4(0.);
    var pilot_stats = pilot ? gi_guide[gi_receiver_index(gid.xy, size.x)].point() : float4(0.);
    for (uint step = 0u; step < 64u; step++) {
        if (node == 0xffffffffu) break;
        let p0 = asuint(hit_eval_pending[node * GI_PEND_WORDS + 0u]);
        let p1 = hit_eval_pending[node * GI_PEND_WORDS + 1u];
        let p2 = hit_eval_pending[node * GI_PEND_WORDS + 2u];
        let k = p0.y;
        let flags = p0.z;
        var next = p0.w;
        var authored_rgb = p1.rgb;
        var base_delta = p2.rgb;
        var hit_w = p2.w;
        var covered_emission = p1.w;
        var light_pilot = (flags & GI_PEND_FLAG_LIGHT_PILOT) != 0u;
        var has_hit = (flags & GI_PEND_FLAG_HAS_HIT) != 0u;
        var hit_world = hit_eval_requests[node * 4u + 3u].xyz;
        if (next != 0xffffffffu) {
            let np0 = asuint(hit_eval_pending[next * GI_PEND_WORDS + 0u]);
            if (np0.y == k) {
                let np1 = hit_eval_pending[next * GI_PEND_WORDS + 1u];
                let np2 = hit_eval_pending[next * GI_PEND_WORDS + 2u];
                authored_rgb += np1.rgb;
                base_delta = np2.rgb;
                hit_w = np2.w;
                covered_emission = np1.w;
                light_pilot = (np0.z & GI_PEND_FLAG_LIGHT_PILOT) != 0u;
                has_hit = (np0.z & GI_PEND_FLAG_HAS_HIT) != 0u;
                hit_world = hit_eval_requests[next * 4u + 3u].xyz;
                next = np0.w;
            }
        }
        incident += authored_rgb;
        let delta = base_delta + authored_rgb;
        let value = dot(delta, REG_LUMINANCE);
        if (!pilot) moments += float4(delta * delta, hit_w * hit_w);
        if (pilot && !light_pilot) {
            let residual = max(value - covered_emission, 0.);
            pilot_stats += float4(value, 1., residual, residual * residual);
        }
        if (pilot && has_hit) gi_record_pilot(learned, budget, hit_world, value, covered_emission);
        node = next;
    }
    if (pilot) {
        let winner = gi_pilot_index(gid.xy, size);
        let samples = max(pilot_stats.y, 1.);
        gi_guide[gi_receiver_index(gid.xy, size.x)].x = max(pilot_stats.x / samples, 0.);
        gi_guide[gi_receiver_index(gid.xy, size.x)].w = gi_pilot_variance(pilot_stats.z, pilot_stats.w, pilot_stats.y);
        gi_guide[winner] = gi_guide_record(learned);
        gi_guide[winner + 1u] = gi_guide_record(budget);
    } else if (end < rays) {
        gi_accumulation[at].accumulation = float4(incident, hits);
        gi_accumulation[at].moments = moments;
    } else {
        let total = float(max(rays, 1u));
        let estimate = incident / total;
        output[gid.xy] = float4(full_world ? 0. : 1. - hits / total, view_depth, encode_octahedron(n));
        let variance = dot(max(float3(0.), moments.xyz / total - estimate * estimate), float3(1. / 3.)) / max(total - 1., 1.);
        incident_output[gid.xy] = float4(estimate, log2(1. + variance));
        let visibility_mean = hits / total;
        let receiver = gi_receiver_index(gid.xy, size.x);
        gi_guide[receiver].y = full_world ? 0. : max(0., moments.w / total - visibility_mean * visibility_mean) / max(total - 1., 1.);
        gi_guide[receiver].z = (demand_mask.Load(int3(gid.xy, 0)) & 2u) != 0u ? total : -total;
    }
}
