import vork_constants;
import vork_material_table;
import vork_shadow_coverage;
__exported import hit_geometry;
// The consuming pass supplies its retained hit/alpha table. Keeping the resource
// explicit lets unused ray variants eliminate the binding on every backend.
import frame;
public uint2 ray_fields(StructuredBuffer<uint> words) {return frame.field_geometry.xy;}
// First TLAS slot word (rt.rs alpha table): opaque, scalar material coverage,
// evaluated hit geometry, or an offset to retained UV and alpha corners.
// Both corner sources use the raster caster rule at the textures' base level.
public float4 ray_corner(StructuredBuffer<uint> words, uint corner) {
    return float4(asfloat(words[corner]),asfloat(words[corner+1u]),asfloat(words[corner+2u]),asfloat(words[corner+3u]));
}
#ifdef VORK_EVALUATED_COVERAGE
float4 evaluated_uv(HitCorner corner) {
    let uv1=abs(corner.TANGENT.w)>=2. ? float2(0.) : corner.TEXCOORD_1;
    return float4(corner.TEXCOORD_0,uv1);
}
#endif
// Surface hits and shadows consume the same evaluated scalar coverage.
public float ray_candidate_opacity<G:IHitGeometry>(G g, StructuredBuffer<uint> words, RayIntersection hit, uint r) {
    let start=words[hit.instance_index*REG_RAY_SLOT_WORDS];
    if (start==REG_RAY_NO_ALPHA) {return 1.;}
    if (start==REG_RAY_MATERIAL_ALPHA) {
        return candidate_scalar_opacity(r,material_constant_alpha(r));
    }
    let b=float3(1.-hit.barycentrics.x-hit.barycentrics.y,hit.barycentrics);
    float4 uv;
    float alpha;
#ifdef VORK_EVALUATED_COVERAGE
    if (start==REG_RAY_EVALUATED_ALPHA) {
        float3x4 unused_inverse={};
        let t=hit_triangle<G>(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,unused_inverse);
        uv=evaluated_uv(t.c[0])*b.x+evaluated_uv(t.c[1])*b.y+evaluated_uv(t.c[2])*b.z;
        alpha=dot(b,float3(t.c[0].COLOR_0.a,t.c[1].COLOR_0.a,t.c[2].COLOR_0.a));
    } else
#endif
    {
        let corner=start+hit.primitive_index*15u;
        uv=ray_corner(words,corner)*b.x+ray_corner(words,corner+5u)*b.y+ray_corner(words,corner+10u)*b.z;
        alpha=dot(b,float3(asfloat(words[corner+4u]),asfloat(words[corner+9u]),asfloat(words[corner+14u])));
    }
    let m=MaterialUv(uv.xy,uv.zw,float2(0.),float2(0.),float2(0.),float2(0.),float3(0.));
    return candidate_scalar_opacity(r,material_alpha(r,m,alpha));
}
