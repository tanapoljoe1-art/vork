// Derived current-pose area/emission guides, using the existing hit geometry.
import frame;
import vork_constants;
import hit_geometry;
import emitter_mesh_proposal;
[[vk::binding(11,0)]] StructuredBuffer<uint> source_words : register(t6);
[[vk::binding(12,0)]] RWStructuredBuffer<float> source_weights : register(u7);
import material_layout;
[[vk::binding(14,0)]] StructuredBuffer<MaterialRecord> source_materials : register(t9);
struct AreaStep {uint4 value;uint4 emission;uint4 tree;uint4 support;}; // support base, first node, count, dispatch width
[[vk::binding(13,0)]] ConstantBuffer<AreaStep> area_step : register(b8);
// wgpu Metal binding arrays are one argument buffer of resource handles.
#ifdef VORK_METAL
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> source_hit_buffers : register(b11);

#else
[[vk::binding(0,3)]] StructuredBuffer<uint> source_hit_buffers[REG_RAY_HIT_BUFFERS] : register(t11);

#endif
typedef RayGeometry AreaGeometry;
uint area_index(uint3 group,uint lane) {return (group.y*area_step.value.w+group.x)*REG_EMITTER_WEIGHT_GROUP+lane;}
// Approximate sphere area under a nonuniform transform for row selection.
float sphere_selection_area(float radius, float4x4 model) {
    let stretch=(length(cross(model[0].xyz,model[1].xyz))+length(cross(model[0].xyz,model[2].xyz))+length(cross(model[1].xyz,model[2].xyz)))/3.;
    return 4.*REG_PI*radius*radius*stretch;
}
[shader("compute")][numthreads(REG_EMITTER_WEIGHT_GROUP,1,1)]
void areas(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    let i=area_index(group,lane);if(i>=area_step.value.z) {return;}
    let base=area_step.value.x;
    let geometry=AreaGeometry(source_words,source_hit_buffers);
    let local=area_step.tree.x!=0u;
    let count=local ? area_step.support.x : mesh_top_count<AreaGeometry>(geometry,base);
    var area=0.;var center=float3(0.);var flux=0.;var original=0.;
    if(i<count && local) {
        let corners=hit_positions<AreaGeometry>(geometry,area_step.tree.z,i,area_step.tree.w,(float3x4)object_normal(area_step.tree.w));
        area=.5*length(cross(corners[1]-corners[0],corners[2]-corners[0]));
        center=(corners[0]+corners[1]+corners[2])/3.;
        flux=area; original=area;
    } else if(i<count) {
        let p=mesh_top_placement<AreaGeometry>(geometry,base,i);
        let object=source_words[p.record+1u];
        if(p.point_row()) {
            let instance=source_words[p.record];
            let record=instance_hit_record<AreaGeometry>(geometry,instance);
            let pose=hit_vec4<AreaGeometry>(geometry,source_words[record],source_words[record+1u]);
            let attributes=source_words[record+5u];
            let normal=hit_vec3<AreaGeometry>(geometry,attributes,source_words[record+6u]+4u);
            let model=object_model(object);
            center=mul(float4(pose.xyz,1.),model).xyz;
            let radius=pose.w*.5;
            if(any(normal!=float3(0.))) {
                area=disc_emitter_area(radius,normal,(float3x3)model,(float3x3)object_normal(object));
            } else {
                // Mean axis area stretch is only the row's selection weight.
                // The conditional PDF always uses the selected triangle's area.
                area=sphere_selection_area(radius,model);
            }
        } else if(p.point_source()) {
            // Authored point placements already include the point's radius and frame.
            let model=object_model(object);
            center=model[3].xyz;
            area=p.point_disc() ? REG_PI*length(cross(model[0].xyz,model[1].xyz)) : sphere_selection_area(1.,model);
        } else if(p.shared_guide()) {
            let stride=2u*emitter_mesh_leaves(p.count);
            let root=p.subtree+1u;
            let localCenter=float3(source_weights[root+stride],source_weights[root+2u*stride],source_weights[root+3u*stride]);
            let model=object_model(object);
            center=mul(float4(localCenter,1.),model).xyz;
            // Mean area stretch of the three coordinate planes. Exact for
            // similarity transforms. Hit PDFs always use the actual world area.
            let stretch=(length(cross(model[0].xyz,model[1].xyz))+length(cross(model[1].xyz,model[2].xyz))+length(cross(model[2].xyz,model[0].xyz)))/3.;
            area=source_weights[root+4u*stride]*stretch;
        } else {
            let geom=hit_emitter<AreaGeometry>(geometry,source_words[p.record],i-p.topStart,object,(float3x4)object_normal(object),float2(1./3.));
            area=geom.area;center=geom.point;
        }
        if(objects[object].metadata.y==0u) area=0.;
        flux=area;
        let record=source_materials[objects[object].material_index];
        if(record.tag.x==0u || (record.tag.z&REG_FLAG_CONSTANT_PROGRAM_EMISSION)!=0u) {
            let c=area_step.emission.x;let l=area_step.emission.y;
            let color=float3(record.values[c/4u][c%4u],record.values[(c+1u)/4u][(c+1u)%4u],record.values[(c+2u)/4u][(c+2u)%4u]);
            flux=area*dot(max(color,float3(0.)),REG_LUMINANCE)*max(record.values[l/4u][l%4u],0.);
        } else {
            let guide=area_step.emission.z;
            let scale=record.values[guide/4u][guide%4u];
            // glTF unlit can supply emission outside the authored closure.
            flux=area*(scale>0. ? scale : 1.);
        }
        original=record.tag.x==0u && isfinite(flux) ? flux : area;
    }
    let stride=2u*area_step.tree.y;let node=area_step.value.y+i;
    for(uint k=0u;k<3u;k++) source_weights[area_step.tree.x+(1u+k)*stride+node]=center[k];
    source_weights[area_step.tree.x+4u*stride+node]=area;
    source_weights[area_step.tree.x+5u*stride+node]=isfinite(flux) ? flux : area;
    source_weights[area_step.tree.x+node]=original;
}
[shader("compute")][numthreads(REG_EMITTER_WEIGHT_GROUP,1,1)]
void reduce(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    let i=area_index(group,lane);if(i>=area_step.value.z) {return;}
    let node=area_step.value.y+i;
    // Every sibling covers the same padded leaf count. Store mean mass to
    // avoid overflowing the sum of individually finite source guides.
    let stride=2u*area_step.tree.y;
    let left=source_weights[area_step.tree.x+5u*stride+2u*node];let right=source_weights[area_step.tree.x+5u*stride+2u*node+1u];
    source_weights[area_step.tree.x+5u*stride+node]=.5*left+.5*right;
    let meanFlux=source_weights[area_step.tree.x+5u*stride+node];
    let mix=meanFlux>0. ? (.5*right)/meanFlux : .5;
    for(uint k=1u;k<=3u;k++) source_weights[area_step.tree.x+k*stride+node]=lerp(source_weights[area_step.tree.x+k*stride+node*2u],source_weights[area_step.tree.x+k*stride+node*2u+1u],mix);
    source_weights[area_step.tree.x+stride*4u+node]=source_weights[area_step.tree.x+stride*4u+node*2u]+source_weights[area_step.tree.x+stride*4u+node*2u+1u];
    source_weights[area_step.tree.x+node]=.5*source_weights[area_step.tree.x+2u*node]+.5*source_weights[area_step.tree.x+2u*node+1u];
}
