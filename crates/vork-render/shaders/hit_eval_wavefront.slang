// Shared Group 4 bindings and layout helpers for secondary-hit wavefront
// material evaluation (GI and reflections).
//
// hit_eval_config (uint4):
//   x = bin_id (1..bin_count-1 for hit_program_eval, 0 for trace/shade/resolve)
//   y = max_hits (capacity of hit_eval_requests and transfer SoA stride)
//   z = bin_count (1 + authored material tags: bin 0 = built-in, 1..=B = authored)
//   w = pixel_slots (count of per-tile/chunk pixel_head entries)
//
// hit_eval_bins (uint[]):
//   [0]                                         = total_hits (clamped to max_hits)
//   [1]                                         = continue_count (reflections null-connection)
//   [2 .. 2 + B)                                = bin_count[b]
//   [2 + B .. 2 + 2*B)                          = bin_offset[b]
//   [2 + 2*B .. 2 + 3*B)                        = bin_cursor[b]
//   [2 + 3*B .. 2 + 3*B + max_hits)             = sorted_hit_id[pos]
//   [2 + 3*B + max_hits .. + pixel_slots)       = pixel_head[local_pixel]
//   [2 + 3*B + max_hits + pixel_slots .. + max) = continue_ids[c]

#ifdef VORK_METAL
[[vk::binding(0,4)]] ConstantBuffer<uint4> hit_eval_config : register(VORK_WF_CONFIG_REGISTER);
[[vk::binding(1,4)]] RWStructuredBuffer<float4> hit_eval_requests : register(VORK_WF_REQUESTS_REGISTER);
[[vk::binding(2,4)]] RWStructuredBuffer<uint> hit_eval_bins : register(VORK_WF_BINS_REGISTER);
[[vk::binding(3,4)]] RWStructuredBuffer<float4> hit_eval_transfer : register(VORK_WF_TRANSFER_REGISTER);
[[vk::binding(4,4)]] RWStructuredBuffer<float4> hit_eval_pending : register(VORK_WF_PENDING_REGISTER);
#else
[[vk::binding(0,4)]] ConstantBuffer<uint4> hit_eval_config;
[[vk::binding(1,4)]] RWStructuredBuffer<float4> hit_eval_requests;
[[vk::binding(2,4)]] RWStructuredBuffer<uint> hit_eval_bins;
[[vk::binding(3,4)]] RWStructuredBuffer<float4> hit_eval_transfer;
[[vk::binding(4,4)]] RWStructuredBuffer<float4> hit_eval_pending;
#endif

static const uint HIT_REQ_FLAG_LOBE_PICK = 1u << 24u;
static const uint HIT_REQ_TAG_MASK = 0x00ffffffu;

static const uint HIT_TRANSFER_DISCARDED = 1u;
static const uint HIT_TRANSFER_IS_HAIR = 2u;
static const uint HIT_TRANSFER_HAS_EMISSION = 4u;
static const uint HIT_TRANSFER_CLOSURE_BASE = 2u;

static const uint GI_PEND_WORDS = 3u;
static const uint GI_PEND_FLAG_CONNECTION = 1u;
static const uint GI_PEND_FLAG_LIGHT_PILOT = 2u;
static const uint GI_PEND_FLAG_PILOT = 4u;
static const uint GI_PEND_FLAG_HAS_HIT = 8u;

static const uint REFL_PEND_WORDS = 7u;
static const uint REFL_PEND_FLAG_CONNECTION = 1u;
static const uint REFL_PEND_FLAG_WORLD_SPECULAR = 2u;
static const uint REFL_PEND_FLAG_TARGET = 4u;

uint hit_wf_bin_count_at(uint b) { return 3u + b; }
uint hit_wf_bin_offset_at(uint b) { return 3u + hit_eval_config.z + b; }
uint hit_wf_bin_cursor_at(uint b) { return 3u + 2u * hit_eval_config.z + b; }
uint hit_wf_sorted_at(uint pos) { return 3u + 3u * hit_eval_config.z + pos; }
uint hit_wf_pixel_head_at(uint local_pixel) { return 3u + 3u * hit_eval_config.z + hit_eval_config.y + local_pixel; }
uint hit_wf_continue_at(uint index) { return 3u + 3u * hit_eval_config.z + hit_eval_config.y + hit_eval_config.w + index; }

// Append one secondary hit request (bin 0 = built-in, 1..=B = authored).
// Returns the allocated request slot, or 0xffffffffu if capacity is reached.
uint hit_wf_enqueue(
    uint instance,
    uint primitive,
    uint object,
    uint tag,
    bool use_lobe_pick,
    float2 barycentrics,
    float2 footprint,
    float3 direction,
    float lobe_u,
    float3 hit_world,
    uint orig_hit_id_override,
    bool use_override
) {
    uint slot;
    InterlockedAdd(hit_eval_bins[0u], 1u, slot);
    if (slot >= hit_eval_config.y) { return 0xffffffffu; }
    uint dummy;
    InterlockedAdd(hit_eval_bins[hit_wf_bin_count_at(tag)], 1u, dummy);
    let tag_word = (tag & HIT_REQ_TAG_MASK) | (use_lobe_pick ? HIT_REQ_FLAG_LOBE_PICK : 0u);
    hit_eval_requests[slot * 4u + 0u] = asfloat(uint4(instance, primitive, object, tag_word));
    hit_eval_requests[slot * 4u + 1u] = float4(barycentrics, footprint);
    hit_eval_requests[slot * 4u + 2u] = float4(direction, lobe_u);
    let orig = use_override ? orig_hit_id_override : slot;
    hit_eval_requests[slot * 4u + 3u] = float4(hit_world, asfloat(orig));
    return slot;
}
