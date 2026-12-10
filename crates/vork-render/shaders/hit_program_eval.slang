// Lightweight secondary-hit material preparation: reconstructs a queued ray
// hit's geometry and shading context without importing lighting, shadows,
// BSDFs, or ray queries. Each authored program links only this module and its
// own program_<tag>, writing sparse SoA closures into hit_eval_transfer.
import vork_constants;
import frame;
import variant;
import stream;
import material;
import closure;
import surface;
import hit_geometry;
import hit;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
#ifndef VORK_NO_PROCEDURAL_HITS
import gaussian_geometry;
#endif
import hit_eval_wavefront;

[[vk::binding(11,0)]] StructuredBuffer<uint> ray_alpha : register(t6);
#if (defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)) || defined(VORK_PACKED_SECONDARY_HITS)
#define hit_eval_buffers staged_hit_buffers
#elif defined(VORK_METAL)
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> hit_eval_buffers : register(VORK_HIT_REGISTER);
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> hit_eval_buffers[REG_RAY_HIT_BUFFERS];
#endif

public struct PreparedHitEvalSite {
    public Varying v;
    public Surface s;
    public Coordinates k;
    public Lobe lobe;
    public uint pos;
    public uint input_base;
    public uint record_flags;
};

public bool hit_eval_prepare(uint3 gid, out PreparedHitEvalSite site) {
    site = (PreparedHitEvalSite)0;
    let b = hit_eval_config.x;
    let count = hit_eval_bins[hit_wf_bin_count_at(b)];
    if (gid.x >= count) { return false; }
    let pos = hit_eval_bins[hit_wf_bin_offset_at(b)] + gid.x;
    let slot = hit_eval_bins[hit_wf_sorted_at(pos)];
    let ids = asuint(hit_eval_requests[slot * 4u + 0u]);
    let bary_foot = hit_eval_requests[slot * 4u + 1u];
    let dir_lobe = hit_eval_requests[slot * 4u + 2u];
    let world_orig = hit_eval_requests[slot * 4u + 3u];
    let instance = ids.x;
    let primitive = ids.y;
    let object = ids.z;
    let use_lobe_pick = (ids.w & HIT_REQ_FLAG_LOBE_PICK) != 0u;
    var bary = bary_foot.xy;
    let footprint = bary_foot.zw;
    let direction = dir_lobe.xyz;
    let lobe_u = dir_lobe.w;
    let hit_world = world_orig.xyz;
    let world_to_object = (float3x4)object_normal(object);
    let g = RayGeometry(ray_alpha, hit_eval_buffers);
    let record_idx = material_record(object);
    let record = material_records[record_idx];
    let grad = (record.tag.z & REG_FLAG_SURFACE_DIFFERENTIALS) != 0u;
    HitTriangle triangle;
#ifdef VORK_NATIVE_CURVES
    if (bary.x == -2.) {
        let local = mul(world_to_object, float4(hit_world, 1.));
        float2 weights;
        triangle = curve_surface_plane<RayGeometry>(g, instance, object, primitive, bary.y, local, direction, world_to_object, weights);
        bary = weights;
    } else
#endif
#ifndef VORK_NO_PROCEDURAL_HITS
#ifdef VORK_HIT_ATTRIBUTE_TABLE
    if (bary.x < 0.) {
#else
    if (gaussian_geometry<RayGeometry>(g, instance)) {
#endif
        triangle = gaussian_triangle<RayGeometry>(g, instance, primitive, object, world_to_object, hit_world);
        bary = float2(0.);
    } else
#endif
    {
        triangle = hit_triangle<RayGeometry>(g, instance, primitive, object, world_to_object);
    }
    var hs = triangle_point(triangle, primitive, bary, direction, footprint, grad);
    hs.k.material_filter = float3(0.);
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
    site.lobe = Lobe(use_lobe_pick ? LOBE_PICK : 0u, lobe_u);
    site.pos = pos;
    site.input_base = record.tag.w;
    site.record_flags = record.tag.z;
    return true;
}

public void hit_transfer_store(uint plane, uint pos, float4 value) {
    hit_eval_transfer[plane * hit_eval_config.y + pos] = value;
}
