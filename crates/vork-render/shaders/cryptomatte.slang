import vork_prelude;

// Cryptomatte 1.2.0 unbounded per-pixel unique-ID aggregation and ranking.
// Each exposure sample appends its accepted first camera hit into a per-pixel
// linked list (one list per active Cryptomatte category), never truncating
// during sampling. The final sample ranks all observed IDs (including
// background ID 0), normalizes by total pixel sample weight, emits top
// `levels` ranks without renormalizing, and reports truncation / pool overflow.
struct CryptoParams {
    uint2 size;
    uint sample_plane;
    uint output_plane;
    uint type_count;
    uint levels;
    uint object_stride;
    uint pool_capacity;
    uint4 type_offsets;
};

[[vk::binding(0,0)]] ConstantBuffer<Frame> frame : register(b0);
[[vk::binding(1,0)]] RWStructuredBuffer<uint> pixels : register(u1);
[[vk::binding(2,0)]] StructuredBuffer<uint> id_tables : register(t2);
[[vk::binding(3,0)]] RWStructuredBuffer<uint> heads : register(u3);
[[vk::binding(4,0)]] RWStructuredBuffer<uint> nodes : register(u4);
[[vk::binding(5,0)]] RWStructuredBuffer<uint> stats : register(u5);
[[vk::binding(6,0)]] ConstantBuffer<CryptoParams> params : register(b6);

uint type_offset(uint t) {
    if (t == 0u) return params.type_offsets.x;
    if (t == 1u) return params.type_offsets.y;
    if (t == 2u) return params.type_offsets.z;
    return params.type_offsets.w;
}

[shader("compute")]
[numthreads(8,8,1)]
void crypto_accumulate(uint3 id : SV_DispatchThreadID) {
    let size = params.size;
    if (id.x >= size.x || id.y >= size.y) return;
    let pixel = id.y * size.x + id.x;
    let pixel_count = size.x * size.y;
    let raw_obj = pixels[params.sample_plane * pixel_count + pixel];
    let obj_idx = raw_obj < params.object_stride ? raw_obj : 0u;
    let cap = params.pool_capacity;
    let types = min(params.type_count, 3u);
    for (uint t = 0u; t < types; ++t) {
        let hash_bits = id_tables[type_offset(t) + obj_idx];
        let head_idx = t * pixel_count + pixel;
        uint cur = heads[head_idx];
        bool found = false;
        for (uint step = 0u; step < cap; ++step) {
            if (cur == 0u) break;
            let base = (cur - 1u) * 3u;
            if (nodes[base + 1u] == hash_bits) {
                nodes[base + 2u] = asuint(asfloat(nodes[base + 2u]) + 1.0);
                found = true;
                break;
            }
            cur = nodes[base];
        }
        if (!found) {
            uint alloc = 0u;
            InterlockedAdd(stats[0], 1u, alloc);
            if (alloc < cap) {
                let base = alloc * 3u;
                nodes[base + 0u] = heads[head_idx];
                nodes[base + 1u] = hash_bits;
                nodes[base + 2u] = asuint(1.0);
                heads[head_idx] = alloc + 1u;
            } else {
                InterlockedMax(stats[1], 1u);
            }
        }
    }
}

[shader("compute")]
[numthreads(8,8,1)]
void crypto_resolve(uint3 id : SV_DispatchThreadID) {
    let size = params.size;
    if (id.x >= size.x || id.y >= size.y) return;
    let pixel = id.y * size.x + id.x;
    let pixel_count = size.x * size.y;
    let cap = params.pool_capacity;
    let types = min(params.type_count, 3u);
    let levels = min(params.levels, 16u);
    bool pixel_truncated = false;
    float pixel_max_discarded = 0.0;
    for (uint t = 0u; t < types; ++t) {
        uint top_id[16];
        float top_w[16];
        for (uint r = 0u; r < 16u; ++r) {
            top_id[r] = 0u;
            top_w[r] = 0.0;
        }
        float total_w = 0.0;
        uint unique_count = 0u;
        uint cur = heads[t * pixel_count + pixel];
        for (uint step = 0u; step < cap; ++step) {
            if (cur == 0u) break;
            let base = (cur - 1u) * 3u;
            uint cur_id = nodes[base + 1u];
            float cur_w = asfloat(nodes[base + 2u]);
            total_w += cur_w;
            unique_count += 1u;
            for (uint r = 0u; r < levels; ++r) {
                if (cur_w > top_w[r] || (cur_w == top_w[r] && cur_w > 0.0 && cur_id > top_id[r])) {
                    let tmp_id = top_id[r];
                    let tmp_w = top_w[r];
                    top_id[r] = cur_id;
                    top_w[r] = cur_w;
                    cur_id = tmp_id;
                    cur_w = tmp_w;
                }
            }
            cur = nodes[base];
        }
        let inv_total = total_w > 0.0 ? (1.0 / total_w) : 0.0;
        float kept_w = 0.0;
        let type_plane_base = params.output_plane + t * (levels * 2u);
        for (uint r = 0u; r < levels; ++r) {
            let cov = top_w[r] * inv_total;
            kept_w += top_w[r];
            let out_id = top_w[r] > 0.0 ? top_id[r] : 0u;
            pixels[(type_plane_base + r * 2u) * pixel_count + pixel] = out_id;
            pixels[(type_plane_base + r * 2u + 1u) * pixel_count + pixel] = asuint(cov);
        }
        if (unique_count > levels) {
            let discarded = max(total_w - kept_w, 0.0) * inv_total;
            pixel_truncated = true;
            pixel_max_discarded = max(pixel_max_discarded, discarded);
        }
    }
    if (pixel_truncated) {
        InterlockedAdd(stats[2], 1u);
        InterlockedMax(stats[3], asuint(pixel_max_discarded));
    }
}
