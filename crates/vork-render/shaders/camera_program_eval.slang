// Lightweight camera material preparation: reconstructs a classified bin's
// triangle geometry and shading context without importing lighting, shadows,
// BSDFs, or ray queries. Each authored program links only this module and its
// own program_<tag>, writing raw packed closures into camera_surface_transfer.
import vork_constants;
import camera_config;
import frame;
import variant;
import stream;
import material;
import closure;
import surface;
import hit_geometry;
import hit;
import camera_ray;
import decoupled_slots;

#if defined(VORK_CAMERA_ATTRIBUTE_TABLE)
#define camera_hit_buffers staged_hit_buffers
#elif defined(VORK_METAL)
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> camera_hit_buffers : register(VORK_HIT_REGISTER);
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> camera_hit_buffers[REG_RAY_HIT_BUFFERS] : register(t19);
#endif
[[vk::binding(6,4)]] StructuredBuffer<uint4> camera_samples : register(t26);
[[vk::binding(9,4)]] Texture2DArray<uint2> visibility_keys : register(t13);

static uint2 eval_pixel_key;

uint2 eval_slot_key(uint at) {
    if (camera_config.direct != 0u) { return eval_pixel_key; }
    return uint2(slots[at], slots[at + 1u]);
}
uint eval_slot_object(uint at) { return eval_slot_key(at).x - 1u; }
uint eval_slot_draw(uint at) { return object_draws[eval_slot_object(at)] & 0x7fffffffu; }
bool eval_transparent_slot(uint at) { return object_draws[eval_slot_object(at)] >= 0x80000000u; }
float2 eval_visibility_lattice(uint index) { return .5 + asfloat(camera_samples[index * 2u + 3u].zw); }
float2 eval_sample_lens(uint sample) { return camera_sample_lens(camera_samples, sample); }

public struct PreparedEvalSite {
    public Varying v;
    public Surface s;
    public Coordinates k;
    public uint local_eval;
    public uint input_base;
};

public bool camera_eval_prepare(uint3 gid, out PreparedEvalSite site) {
    site = (PreparedEvalSite)0;
    if (evaluation_allocator[REG_CAMERA_EVALUATION_COUNT] > evaluation_allocator[REG_CAMERA_EVALUATION_CAPACITY]) { return false; }
    if ((shader_errors[3] | shader_errors[REG_CAMERA_VISIBILITY_OVERFLOW_WORD] | shader_errors[REG_CAMERA_FRAGMENT_OVERFLOW_WORD]) != 0u) { return false; }
    let material = camera_config.material;
    let group_width = REG_CAMERA_BIN_GROUP_WIDTH;
    let local_eval = gid.x + gid.y * REG_CAMERA_BIN_DISPATCH_LIMIT * group_width;
    let idx = (local_eval / group_width) * group_width * camera_config.evaluation_group_stride
        + (local_eval % group_width) + camera_config.evaluation_first;
    let limit = evaluation_bins[material * REG_CAMERA_BIN_WORDS + REG_CAMERA_BIN_COUNT];
    if (idx >= limit) { return false; }
    uint w, h, layers; visibility_keys.GetDimensions(w, h, layers);
    let size = uint2(w, h);
    let entry = camera_config.materials * REG_CAMERA_BIN_WORDS
        + (evaluation_bins[material * REG_CAMERA_BIN_WORDS + REG_CAMERA_BIN_BASE] + idx) * 4u;
    let index = evaluation_bins[entry];
    let pixel = uint2(index % w, index / w);
    let direct_keys = camera_config.direct != 0u;
    if (direct_keys) { eval_pixel_key = visibility_keys.Load(int4(pixel, 0, 0)); }
    let at = evaluation_bins[entry + 1u];
    if (camera_config.screen != 0u && camera_config.lit != 0u && !eval_transparent_slot(at)) { return false; }
    let sample = evaluation_bins[entry + 2u];
    let output = evaluation_bins[entry + 3u];
    if (output >= evaluation_allocator[REG_CAMERA_EVALUATION_CAPACITY]) { return false; }
    let samples = camera_config.samples == 1u ? 1u : frame.sampling.w;
    let meta_words = samples == 1u ? REG_CAMERA_SINGLE_METADATA_WORDS : REG_CAMERA_EVALUATION_METADATA_WORDS;
    let layout = SlotLayout(w * h, samples, camera_config.packet_pixels, camera_config.packet_first_pixel);
    let metadata = layout.record(at, direct_keys) * meta_words;
    let shading_count = evaluation_metadata[metadata + 2u];
    let centroid = samples == 1u ? eval_visibility_lattice(0u) - .5
        : asfloat(uint2(evaluation_metadata[metadata + 3u], evaluation_metadata[metadata + 4u]));
    let shading_mean_lens = samples == 1u ? eval_sample_lens(0u)
        : asfloat(uint2(evaluation_metadata[metadata + 5u], evaluation_metadata[metadata + 6u])) / float(shading_count);
    let shading_footprint = samples == 1u ? float3(0.)
        : asfloat(uint3(evaluation_metadata[metadata + 7u], evaluation_metadata[metadata + 8u], evaluation_metadata[metadata + 9u]));
    let shading_sample = camera_config.samples == 1u ? 0u : sample;
    let position = sample_position(pixel, sample == 0xffffffffu ? centroid / float(shading_count) : eval_visibility_lattice(sample) - .5);
    let lens = frame.post.w > 0. ? (shading_sample == 0xffffffffu ? shading_mean_lens : eval_sample_lens(shading_sample)) : float2(0.);
    float3 origin, direction;
    camera_ray(position, size, lens, origin, direction);
    let st = surface_triangle<RayGeometry>(RayGeometry(draw_table, camera_hit_buffers), eval_slot_draw(at), eval_slot_key(at).y, eval_slot_object(at));
    let b = triangle_barycentrics(origin, direction, st.p0, st.p1, st.p2);
    let footprint = shading_sample == 0xffffffffu ? shading_footprint : float3(0.);
    let record_idx = material_record(st.t.object);
    let record = material_records[record_idx];
    let grad = (record.tag.z & REG_FLAG_SURFACE_DIFFERENTIALS) != 0u;
    var hs = triangle_point(st.t, st.primitive, b, direction, float2(2.) / float2(size), grad);
    hs.k.material_filter = footprint;
    surface_material_context(hs.v, hs.k);
    let geometric = surface_geometric(hs.v, hs.entering);
    var s = (Surface)0;
    s.front_facing = hs.entering;
    s.closure = closure_defaults(geometric, hs.v.TANGENT.xyz);
    s.closure.geometry_opacity = authored_base_opacity(record_idx, hs.v.COLOR_0.a);
    s.geometric = geometric;
    s.view = -direction;
    s.discarded = !material_covers_side<Unspecialized>(hs.v, hs.entering);
    s.strand = hs.v.TANGENT.xyz;
    s.weight = 1.;
    s.lobes = 1u;
    s.normal = geometric;
    site.v = hs.v;
    site.s = s;
    site.k = hs.k;
    site.local_eval = local_eval;
    site.input_base = record.tag.w;
    return true;
}

public void camera_transfer_store(uint plane, uint local_eval, float4 value) {
    camera_surface_transfer[plane * camera_config.transfer_layout.w + local_eval] = value;
}
