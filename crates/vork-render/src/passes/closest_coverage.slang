import vork_prelude;
import frame;
import hit;
import hit_geometry;
import material;
import vork_constants;
import vork_material_table;
import vork_shadow_coverage;
import vork_ray_alpha;
[[vk::binding(12,0)]] StructuredBuffer<uint> path_words : register(t7);
#ifdef VORK_PROGRAM_TRACE
[[vk::binding(11,0)]] RaytracingAccelerationStructure path_scene : register(t6);
import geometric_trace;
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<RayGeometry>(RayGeometry(path_words,staged_hit_buffers),path_scene,origin,direction,minimum,maximum,mask,object);
}
#endif
// The native triangle callback supplies candidate inputs in this order.
[[vk::binding(29,0)]] RWStructuredBuffer<uint> coverage_io : register(u29);
[shader("compute")][numthreads(1,1,1)]
void path_coverage() {
    let hit=RayIntersection(coverage_io[0],coverage_io[1],coverage_io[2],float2(asfloat(coverage_io[3]),asfloat(coverage_io[4])));
    if (path_words[hit.instance_index*REG_RAY_SLOT_WORDS]==REG_RAY_NO_ALPHA) {
        coverage_io[0]=1u;
        return;
    }
    let r=objects[hit.instance_custom_data].material_index;
    if (material_blocks_connection(r)) {
        coverage_io[0]=1u;
        return;
    }
    let direction=float3(asfloat(coverage_io[5]),asfloat(coverage_io[6]),asfloat(coverage_io[7]));
    let pixel=float2(asfloat(coverage_io[8]),asfloat(coverage_io[9]));
    float3x4 inverse;
    [unroll] for(uint row=0;row<3;++row)
        [unroll] for(uint col=0;col<4;++col) inverse[row][col]=asfloat(coverage_io[10+4*row+col]);
    vork_path_wavelength=asfloat(coverage_io[22]);
    let g=RayGeometry(path_words,staged_hit_buffers);
    let record=material_records[r];
#ifdef VORK_ATTRIBUTE_COVERAGE
    if (record.extra.y>0. && ((ClosestCoverage.coverage && record.tag.x!=0u) || material_alpha_attribute(r))) {
#else
    if (ClosestCoverage.coverage && record.tag.x!=0u && record.extra.y>0.) {
#endif
        let texture_scale=material_texture_scale;
        material_texture_scale=0.;
        let tri=hit_triangle<RayGeometry>(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,inverse);
        let point=triangle_point<false>(tri,hit.primitive_index,hit.barycentrics,direction,pixel,ClosestCoverage.gradient_material(hit.instance_custom_data));
        float alpha;
        if (record.tag.x==0u) {
            alpha=table_hit_opacity(point.v,point.k);
        } else {
            alpha=ClosestCoverage.coverage_opacity(point.v,point.entering,point.k);
        }
        material_texture_scale=texture_scale;
        coverage_io[0]=uint(candidate_scalar_opacity(r,alpha)>0.);
        return;
    }
    coverage_io[0]=uint(ray_candidate_opacity<RayGeometry>(g,path_words,hit,r)>0.);
}
