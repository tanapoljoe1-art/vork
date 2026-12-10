#ifndef VORK_FRAME_SET
#define VORK_FRAME_SET 0
#endif
import vork_constants;
#if defined(VORK_METAL) && defined(VORK_STAGED_CAMERA)
[[vk::binding(34,VORK_FRAME_SET)]] StructuredBuffer<uint> vork_table_args : register(t30);
T metal_path_call<T>(uint slot,T value,StructuredBuffer<uint> resources) { __intrinsic_asm "vork_metal_call($0,$1,$2)"; }
void metal_path_call_inout<T>(uint slot,inout T value,StructuredBuffer<uint> resources) { __intrinsic_asm "vork_metal_call($0,$1,$2)"; }
#endif
__exported import vork_prelude;
__exported import vork_visibility;
__exported import vork_sampling;
[[vk::binding(0,VORK_FRAME_SET)]] ConstantBuffer<Frame> frame : register(b0);
[[vk::binding(1,VORK_FRAME_SET)]] StructuredBuffer<Object> objects : register(t1);
// Candidates one inline ray query may hand its walk within a single submission
// (loop_bound.slang): starts at the per-submission watchdog floor and grows
// across submissions up to the explicit replay ceiling (Reservations::ray_query_candidates).
// Zero means a uniform that does not carry it: the floor applies.
uint ray_query_candidate_allowance() {return frame.integrator.y!=0u ? frame.integrator.y : REG_RAY_QUERY_CANDIDATE_ALLOWANCE;}
// Each AS candidate may leave one deferred far crossing of a round cone.
uint ray_query_crossing_allowance() {let c=ray_query_candidate_allowance(); return c+min(c,0xffffffffu-c);}
// Triangles supply a draw-local ordinal. Curves supply a strand.
uint authored_primitive_id(Object object, uint primitive, uint strand, StructuredBuffer<uint> words) {
    if (object.padding.x == REG_PRIMITIVE_ID_STRAND) return strand;
    if (object.padding.x == REG_PRIMITIVE_ID_LOCAL) return primitive;
    let row = object.reserved + REG_OBJECT_HEADER_WORDS;
    if (object.padding.x == REG_PRIMITIVE_ID_AFFINE) return words[row] + primitive;
    if (object.padding.x == REG_PRIMITIVE_ID_POINT) return primitive / max(words[row],1u);
    return words[row + primitive];
}
// Matrices in the WGSL convention (Slang row i = WGSL column i), so mul(v,m) = M*v.
float4x4 affine_matrix(float4 rows[3]) {return transpose(float4x4(rows[0],rows[1],rows[2],float4(0.,0.,0.,1.)));}
float4x4 object_model(uint object) {return affine_matrix(objects[object].model);}
bool collapsed_endpoint(float4 rows[3]) {
    let m=affine_matrix(rows);
    return dot(m[0].xyz,cross(m[1].xyz,m[2].xyz))==0.;
}
float4x4 visible_endpoint(uint object,float4 rows[3]) {
    let m=affine_matrix(rows);
    if (collapsed_endpoint(rows)) {return object_model(object);}
    return m;
}
float4x4 object_previous_model(uint object) {return visible_endpoint(object,objects[object].previous_model);}
float4x4 object_next_model(uint object) {return visible_endpoint(object,objects[object].next_model);}
float4x4 object_normal(uint object) {return object_normal_matrix(objects[object]);}
// Volume shadow closures share the surface BRDF/layer lookups. Other volume
// entries need only frame/object context.
#ifndef VORK_FRAME_LIGHTS_REGISTER
#define VORK_FRAME_LIGHTS_REGISTER t2
#endif
[[vk::binding(2,VORK_FRAME_SET)]] StructuredBuffer<Light> lights : register(VORK_FRAME_LIGHTS_REGISTER);
[[vk::binding(3,VORK_FRAME_SET)]] Texture2D env_specular : register(t0);
[[vk::binding(4,VORK_FRAME_SET)]] SamplerState env_sampler : register(s0);
[[vk::binding(5,VORK_FRAME_SET)]] Texture2D env_diffuse : register(t1);
[[vk::binding(6,VORK_FRAME_SET)]] Texture2D env_brdf : register(t2);
#ifndef VORK_FRAME_CLUSTERS_REGISTER
#define VORK_FRAME_CLUSTERS_REGISTER b3
#endif
[[vk::binding(7,VORK_FRAME_SET)]] ConstantBuffer<ClusterConfig> clusters : register(VORK_FRAME_CLUSTERS_REGISTER);
[[vk::binding(8,VORK_FRAME_SET)]] StructuredBuffer<uint> cluster_lights : register(t4);
[[vk::binding(9,VORK_FRAME_SET)]] Texture3D<float4> scattering_fits : register(t3);


// A 64 x 64 LTC plane precedes five nine-layer blocks of brushed GGX fits.
float3 scattering_fit_extent() {
    uint width,height,depth;
    scattering_fits.GetDimensions(width,height,depth);
    return float3(width,height,depth);
}
float4 ltc_fit(float2 uv) {
    return scattering_fits.SampleLevel(env_sampler,float3(uv*float(REG_LTC_SIZE),.5)/scattering_fit_extent(),0.);
}
float4 brdf_texel(float2 uv) {
    let size=float(REG_BRDF_SIZE);
    // Inverse of the bake's fourth-power cosine / logarithmic physical-alpha grid.
    uv.x=sqrt(sqrt(clamp(uv.x,0.,1.)));
    uv.y=log2(clamp(uv.y*uv.y,REG_GGX_ALPHA_MIN,1.)/REG_GGX_ALPHA_MIN)/log2(1./REG_GGX_ALPHA_MIN);
    uv=(uv*(size-1.)+.5)/size;
    uv.y*=size/float(REG_BRDF_ATLAS_HEIGHT);
    return env_brdf.SampleLevel(env_sampler,uv,0.);
}
float3 brdf_moments(float2 uv) {return brdf_texel(uv).rgb;}
float brdf_average_albedo(float roughness) {return brdf_texel(float2(0.,roughness)).a;}
#ifdef VORK_FRAME_ALBEDO_MODULE
__exported import VORK_FRAME_ALBEDO_MODULE;
#else
float4 dielectric_energy_texel(float nv, float roughness, float eta) {
    let at=eta/(1.+eta)*float(REG_BRDF_IOR_STEPS);
    let first=min(uint(at),REG_BRDF_IOR_STEPS-1u);
    let n=REG_BRDF_ALBEDO_SIZE;
    let local=.5+clamp(float2(nv,roughness),float2(0.),float2(1.))*float(n-1u);
    let extent=float2(REG_BRDF_SIZE,REG_BRDF_ATLAS_HEIGHT);
    let a=float2((first%2u)*n,REG_BRDF_SIZE+(first/2u)*n);
    let second=first+1u;
    let b=float2((second%2u)*n,REG_BRDF_SIZE+(second/2u)*n);
    return lerp(env_brdf.SampleLevel(env_sampler,(a+local)/extent,0.),
        env_brdf.SampleLevel(env_sampler,(b+local)/extent,0.),at-float(first));
}

float3 dielectric_directional_terms(float nv,float roughness,float eta) {
    return dielectric_energy_texel(nv,roughness,eta).xyz;
}
float dielectric_mean_deficit(float roughness,float eta,bool sheet) {
    let column=sheet ? 1./float(REG_BRDF_ALBEDO_SIZE-1u) : 0.;
    return dielectric_energy_texel(column,roughness,eta).w;
}

// Each optical-index slice has three cubic patches over a quarter turn.
float4 brushed_tile(uint index,uint sector,float column,float roughness,float anisotropy) {
    let tile=index*3u+sector;
    let origin=float3((tile%3u)*18u,((tile%21u)/3u)*9u,1u+(tile/21u)*9u);
    let texel=origin+float3(column,saturate(roughness)*8.,saturate(anisotropy)*8.)+.5;
    return scattering_fits.SampleLevel(env_sampler,texel/scattering_fit_extent(),0.);
}
float4 brushed_terms(float column,uint sector,float roughness,float anisotropy,float eta,bool sheet) {
    if (sheet) return brushed_tile(33u,sector,column,roughness,anisotropy);
    let at=32.*(eta/(1.+eta));
    let first=min(uint(at),31u);
    return lerp(brushed_tile(first,sector,column,roughness,anisotropy),
                brushed_tile(first+1u,sector,column,roughness,anisotropy),at-float(first));
}
float brushed_directional_deficit(float3 local,float roughness,float anisotropy,float eta,bool sheet) {
    let azimuth=any(local.xy!=float2(0.)) ? atan2(abs(local.y),abs(local.x)) : 0.;
    let at=azimuth*(6./REG_PI);
    let sector=min(uint(at),2u);
    let t=saturate(at-float(sector));let u=1.-t;
    let b=brushed_terms(16.*pow(saturate(abs(local.z)),2./3.),sector,roughness,anisotropy,eta,sheet);
    return dot(b,float4(u*u*u,3.*u*u*t,3.*u*t*t,t*t*t));
}
float2 brushed_mean_deficits(float roughness,float anisotropy,float eta,bool sheet) {
    return brushed_terms(17.,0u,roughness,anisotropy,eta,sheet).xy;
}

#endif

float dielectric_albedo(float nv,float roughness,float eta) {
    return eta==1. ? 0. : dielectric_directional_terms(nv,roughness,eta).x;
}
