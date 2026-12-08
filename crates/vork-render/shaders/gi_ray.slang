#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
// Preparation is retained with the incident accumulator for this exposure.
struct GiQuery {
    float4 accumulation;
    float4 position_world;
    float4 normal_view;
    float4 geometric_active;
    float4 error;
    float4 moments;
};
#ifdef VORK_METAL
[[vk::binding(1,3)]] RWStructuredBuffer<GiQuery> gi_accumulation : register(VORK_GI_QUERY_REGISTER);
#else
[[vk::binding(1,3)]] RWStructuredBuffer<GiQuery> gi_accumulation;
#endif
// Ray diffuse indirect shades off-screen hits through the raster surface
// evaluation (hit.slang) and the shared BSDF evaluator.
import vork_constants;
import openpbr_core;
import frame;
import vork_ray_sampling;
import loop_bound;
import gi_emitter_walk;
import vork_sampling;
import vork_ray_alpha;
import openpbr_inputs;
import bsdf_response;
import closure;
import variant;
import material;
import surface;
import hit;
import dielectric_scene;
import ray_coverage;
import hit_lighting;
import light_tree;
import emitter;
import gi_proposal;
import environment_proposal;
import gi_guide;
import emitter_mesh;
import emitter_implicit;
import implicit_scene;
import surface_lighting;
import subsurface_transport;
#ifdef VORK_PROBES
import probes;
#endif
// rt::gi_entries: the scene globals (frame.slang) occupy bindings 0-9.
[[vk::binding(11,0)]] Texture2D<float4> receivers : register(t4);
[[vk::binding(12,0)]] Texture2D<float4> normals : register(t5);
[[vk::binding(13,0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> output : register(u6);
[[vk::binding(14,0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> incident_output : register(u7);
[[vk::binding(15,0)]] RaytracingAccelerationStructure ray_scene : register(t6);
[[vk::binding(16,0)]] StructuredBuffer<uint> ray_alpha : register(t7);
[[vk::binding(17,0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> cell_receivers : register(u8);
struct GiSources {uint4 topology;uint4 batch;uint4 tile;};
[[vk::binding(18,0)]] ConstantBuffer<GiSources> gi_source_data : register(b8);
#define gi_sources gi_source_data.topology
[[vk::binding(23,0)]] Texture2DArray<uint4> gi_environment_source : register(t11);
[[vk::binding(24,0)]] StructuredBuffer<float2> gi_environment_distribution : register(t11);
[[vk::binding(19,0)]] StructuredBuffer<float> gi_emitter_weights : register(t9);

#ifdef VORK_METAL
[[vk::binding(2,3)]] RWStructuredBuffer<GiGuideRecord> gi_guide : register(VORK_GI_GUIDE_REGISTER);
#else
[[vk::binding(2,3)]] RWStructuredBuffer<GiGuideRecord> gi_guide;
#endif
#ifdef VORK_METAL
[[vk::binding(3,3)]] StructuredBuffer<LightTreeNode> gi_light_nodes : register(VORK_GI_LIGHT_REGISTER);
#else
[[vk::binding(3,3)]] StructuredBuffer<LightTreeNode> gi_light_nodes;
#endif
// Discovery already distinguishes bounded infinite-only source sets. Keep
// their cheap exact beauty lighting too: a discrete source lottery adds
// variance without spatial selection benefit. The static kind is a fast proof;
// conservative variants prove the same property from the current records.
bool gi_small_infinite_set<V:IVariant>(uint count) {
    if(count>REG_GI_PILOT_RAYS) return false;
    if(V.light_types==1u) return true;
    for(uint i=0u;i<analytic_light_count<V>(frame);i++) {if(any(lights[i].radiance.rgb!=float3(0.)) && lights[i].position.w>0.) return false;}
    return true;
}
float2 gi_hit_light<V:IVariant>(float3 world,uint2 pixel,uint index,uint count,bool pilot,bool lit_material) {
    if(!V.has_multiple_analytic_lights) return float2(-1.,1.);
    let lights_count=analytic_tree_sources<V>(gi_light_nodes[0].links.w);
    // Authored Shader-to-RGB can apply nonlinear functions to `lit`.
    // Preserve its complete input lighting; sampling before that function
    // would change authored semantics rather than merely estimator variance.
    if(lights_count<=1u || (!pilot && lit_material)) return float2(-1.,1.);
    if(!pilot && gi_small_infinite_set<V>(lights_count)) return float2(-1.,1.);
    // One spatial-tree connection, divided by its full selection probability
    // in shared hit lighting. Beauty stratifies over its actual ray budget;
    // the four-ray pilot sequence stays independent and unchanged.
    let u=sample_2d(pixel,index,pilot ? REG_GI_PILOT_RAYS : count,REG_SAMPLING_STREAM_MEDIUM_LIGHT);
    let pick=light_tree_pick(gi_light_nodes,2u*lights_count-1u,world,u);
    return float2(float(pick.identity),pick.probability);
}
// Independent pilots learn where reflected illumination is visible. The guide
// changes only the proposal: every beauty sample still traces and shades its hit.
// Respect render-call seed without changing the default-zero sequence.
uint2 gi_pixel_key(uint2 cell) {
    let seed=pixel_hash(asuint(frame.display.x));
    return cell^uint2(seed,pixel_hash(seed));
}
int2 gi_guide_cell(uint2 pixel,uint tap,int2 size) {
    let maximum=((size-1)/2)*2;
    return clamp(int2((pixel/2u)*2u)+(int2(int(tap%3u),int(tap/3u))-1)*4,int2(0),maximum);
}
GiProposal gi_proposal(uint2 pixel,float3 position,float3 normal) {
    GiProposal result={};uint w,h;output.GetDimensions(w,h);let size=int2(w,h);
    for(uint i=0u;i<9u;i++) {
        let q=gi_guide_cell(pixel,i,size);
        let guide=gi_guide[gi_pilot_index(uint2(q),uint2(size))].point();
        let delta=guide.xyz-position;let distance2=dot(delta,delta);
        result.axis[i]=distance2>0. ? delta*rsqrt(distance2) : normal;
        result.weight[i]=guide.w*max(dot(normal,result.axis[i]),0.)/max(distance2,0.01);
        result.total+=result.weight[i];
    }
    if(result.total>0.) {
        var mean=float3(0.);
        for(uint i=0u;i<9u;i++) mean+=result.axis[i]*(result.weight[i]/result.total);
        // A uniform cap of height h has mean cosine 1 - h/2.
        result.cap_height=2.*(1.-saturate(length(mean)));
    }
    return result;
}
// Compare the brightest measured continuation with the cosine pilot mean.
// Both observations precede beauty, so allocation cannot select beauty noise.
bool gi_needs_samples(uint2 pixel,float3 position,float3 normal,uint base_rays) {
    uint w,h;output.GetDimensions(w,h);let size=int2(w,h);
    var mean=0.;var second=0.;var peak=0.;
    for(uint i=0u;i<9u;i++) {
        let q=gi_guide_cell(pixel,i,size);
        let observation=gi_guide[gi_receiver_index(uint2(q),w)];
        mean+=observation.x;
        second+=observation.w;
        let budget=gi_guide[gi_pilot_index(uint2(q),uint2(w,h))+1u].point();
        peak=max(peak,gi_budget_score(budget,position,normal));
    }
    return gi_pilot_needs_samples(mean/9.,second/9.,peak,base_rays);
}
// Raster geometry buffers ray hits read in place (rt::hit_record, rt::hits_layout).
#if (defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)) || defined(VORK_PACKED_SECONDARY_HITS)
#define ray_hit_buffers staged_hit_buffers
#elif defined(VORK_METAL)
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> ray_hit_buffers : register(VORK_HIT_REGISTER);
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> ray_hit_buffers[REG_RAY_HIT_BUFFERS];
#endif

typedef RayGeometry GiGeometry;
#ifdef VORK_PROGRAM_TRACE
import geometric_trace;
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),ray_scene,origin,direction,minimum,maximum,mask,object);
}
#endif

uint2 image_size(Texture2D<float4> t) {uint w,h;t.GetDimensions(w,h);return uint2(w,h);}
uint2 image_size(RWTexture2D<float4> t) {uint w,h;t.GetDimensions(w,h);return uint2(w,h);}


float gi_emitter_pdf<P:IProgram>(RayIntersection hit,float3x4 inverse,float3 from) {
    let base=gi_sources.x;
    if(ray_alpha[base]==0u) {return 0.;}
    let probability=emitter_mesh_probability<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),base,hit.instance_index,hit.primitive_index,gi_emitter_weights);
    if(probability<=0.) {return 0.;}
    let geometry=hit_emitter<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),hit.instance_index,hit.primitive_index,hit.instance_custom_data,inverse,hit.barycentrics);
    return probability*emitter_mesh_pdf<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),base,hit.instance_index,geometry.area,from,geometry.point,geometry.face);
}
uint4 gi_fields() {return uint4(frame.field_geometry.xy,gi_sources.yz);}
// A physical source connection complements the cosine continuation. Only source
// emission receives MIS; reflected radiance retains the hemisphere estimator.
struct GiEmitterHit {
    DielectricHit hit;
    float3 direction;
    float3 point;
    float cosine;
    float pdf;
};

bool gi_mesh_emitter_hit<P:IProgram>(float3 from,float3 normal,float3 geometric,uint2 pixel,uint index,uint count,out GiEmitterHit pending) {
    pending={};
    let base=gi_sources.x;if(ray_alpha[base]==0u) {return false;}
    let uv=sample_2d(pixel,index,count,REG_SAMPLING_STREAM_PROBE_EMITTER);
    let extra=sample_2d(pixel,index,count,REG_SAMPLING_STREAM_PROBE_TRIANGLE);
    let primitiveBits=screen_ray_hash(pixel,index,REG_SAMPLING_STREAM_POINT_PRIMITIVE);
    let selected=emitter_mesh_sample<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),base,float3(extra.x,uv),primitiveBits,gi_emitter_weights);
    if((objects[selected.object].metadata.y&REG_RAY_DIFFUSE)==0u) {return false;}
    let inverse=(float3x4)object_normal(selected.object);
    let geometry=hit_emitter<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),selected.instance,selected.primitive,selected.object,inverse,selected.barycentrics);
    let delta=geometry.point-from;let distance=length(delta);if(distance<=0.) {return false;}
    let direction=delta/distance;let cosine=max(dot(normal,direction),0.);
    if(cosine<=0. || dot(geometric,direction)<0.) {return false;}
    let hit=RayIntersection(selected.instance,selected.object,selected.primitive,selected.barycentrics);
    let pdf=gi_emitter_pdf<P>(hit,inverse,from);if(pdf<=0.) {return false;}
    if(!diffuse_candidate_accepts<P,GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),ray_alpha,hit,dot(geometry.face,-direction)>0.,inverse,direction,float2(0.))) {return false;}
    pending.hit.instance=selected.instance;
    pending.hit.primitive=selected.primitive;
    pending.hit.object=selected.object;
    pending.hit.barycentrics=selected.barycentrics;
    pending.hit.world_to_object=inverse;
    pending.direction=direction;
    pending.point=geometry.point;
    pending.cosine=cosine;
    pending.pdf=pdf;
    return true;
}

// The domain cone proposes a direction; only the exact field root emits.
bool gi_field_emitter_hit(float3 from,float3 normal,float3 geometric,uint2 pixel,uint index,uint count,inout GiEmitterWalk walk,out GiEmitterHit pending) {
    pending={};
    let table=gi_fields();if(table.w==0u) return false;
    let uv=sample_2d(pixel,index,count,REG_SAMPLING_STREAM_PROBE_EMITTER);
    let extra=sample_2d(pixel,index,count,REG_SAMPLING_STREAM_PROBE_TRIANGLE);
    let selected=field_emitter<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),table,min(uint(extra.x*float(table.w)),table.w-1u));
    if((objects[selected.object].metadata.y&REG_RAY_DIFFUSE)==0u || collapsed_endpoint(objects[selected.object].model)) return false;
    float density;let direction=field_emitter_direction<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),selected,from,uv,density);
    let cosine=max(dot(normal,direction),0.);let pdf=density/float(table.w);
    if(pdf<=0. || cosine<=0. || dot(geometric,direction)<0.) return false;
    let root=field_intersection<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),selected.descriptor,selected.object,from,direction,walk.minimum,REG_FP32_MAX);
    if(!walk.visit_root(GiGeometry(ray_alpha,ray_hit_buffers),selected.descriptor,root.found)) return false;
    pending.hit.field=true;
    pending.hit.field_hit=root;
    pending.hit.object=selected.object;
    pending.direction=direction;
    pending.cosine=cosine;
    pending.pdf=pdf;
    return true;
}

uint2 gi_environment_size() {return uint2(gi_sources.w&65535u,gi_sources.w>>16u);}
float gi_direction_pdf(GiProposal guide,float3 normal,float3 direction,float environment_weight,uint sampled_cap=~0u) {
    let local_pdf=gi_proposal_pdf(guide,normal,direction,sampled_cap);
    if(environment_weight==0.) return local_pdf;
    let local=normalize(mul(float4(direction,0.),frame.environment_rotation).xyz);
    let environment_pdf=environment_proposal_pdf(gi_environment_distribution,gi_environment_size(),local);
    return lerp(local_pdf,environment_pdf,environment_weight);
}
bool gi_visible_endpoint<P:IProgram>(float3 from,float3 geometric,float3 error,float3 direction,float3 point,uint object,float3 face) {
    let start=ray_origin(from,geometric,direction,error);
    let end=surface_ray_origin(point,surface_position_error(object,point),face,-direction);
    let delta=end-start;let extent=length(delta);
    if(extent<=0.) return false;
    RayDesc ray;ray.Origin=start;ray.Direction=delta/extent;ray.TMin=0.;ray.TMax=extent;
    return !diffuse_ray_occluded<P,GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),ray_scene,ray_alpha,ray,REG_RAY_DIFFUSE,float2(0.));
}
float3 gi_connect_emitter<P:IProgram>(GiEmitterHit pending,HitSurface source,float3 from,float3 normal,float3 geometric,float3 error,GiProposal guide,float3 emitted,float environment_weight) {
    let point=pending.hit.field ? source.v.world : pending.point;
    if(!gi_visible_endpoint<P>(from,geometric,error,pending.direction,point,pending.hit.object,source.face)) return float3(0.);
    let cosine_pdf=pending.cosine/REG_PI;
    let balance=gi_mis(pending.pdf,gi_direction_pdf(guide,normal,pending.direction,environment_weight));
    return emitted*(cosine_pdf/pending.pdf)*balance*frame.radiance.w;
}

// Shared surface shadows at GI hits: one ray toward each light (hit_lighting).
uint secondary_sample_count() {return uint(frame.temporal.y)*max(frame.sampling.w,1u)*uint(frame.ao.z);}
#include "secondary_hit_lighting.slang"
// Secondary diffuse hits see the World only along directions that escape.
SecondaryHitWorld<P> gi_visible_world<P:IProgram>(uint2 pixel,uint index,uint count) {
    return SecondaryHitWorld<P>(sample_2d(pixel,index,count,REG_SAMPLING_STREAM_MEDIUM_ENVIRONMENT),float2(2.)/float2(image_size(receivers)));
}
// Absolute cell addressing: the mask contains the exact full-support OR.
[[vk::binding(22,0)]] Texture2D<uint> demand_mask : register(t10);
bool gi_consumed(uint2 cell) {return demand_mask.Load(int3(cell,0))!=0u;}
// Scenes with programs compile their own entry with their Programs (SlangForward::compute_program).
void gi_pixel<V:IVariant,P:IProgram>(uint3 gid) {
    if(any(gid.xy>=gi_source_data.tile.zw)) return;
    gid.xy+=gi_source_data.tile.xy;
    if(gid.y>=gi_source_data.batch.z) return;
    let at=gid.y*image_size(output).x+gid.x;
    gid.y+=gi_source_data.batch.y;
    if (any(gid.xy>=image_size(output))) {return;}
    let begin=gi_source_data.batch.x;
    // Dispatch mode: 0 = beauty, 1 = pilots.
    // Compare the uniform mode word directly rather than masking bits:
    // AMD proprietary LLPC 2.0.342 miscompiles `(batch.w & 1u) != 0u` when the
    // boolean stays live across gi_pixel, corrupting batch bounds on V710.
    let pilot=gi_source_data.batch.w==1u;
    // Four discovery rays per 2x2 query tile; beauty and reconstruction stay at
    // their original receiver resolution. Every guide record is initialized.
    if(pilot && ((gid.x|gid.y)&1u)!=0u) {
        GiGuideRecord empty={};
        gi_guide[gi_receiver_index(gid.xy,image_size(output).x)]=empty;
        return;
    }
    var rays=REG_GI_PILOT_RAYS;
    if(pilot) {
        let count=analytic_tree_sources<V>(gi_light_nodes[0].links.w);
        // A small infinite-only source set has no light origins to explore.
        // Keep the independent hemisphere pilots; omit the two unavailable
        // source-origin pilots instead of replacing them with redundant rays.
        if(gi_small_infinite_set<V>(count)) rays=REG_GI_PILOT_RAYS/2u;
    }
    if(!pilot) {
        rays=begin==0u ? uint(frame.ao.z)*max(frame.sampling.w,1u) : uint(gi_accumulation[at].error.w);
    }
    if(begin>=rays) return;
    GiQuery prepared;
    if(begin==0u) {
    let surface=ao_surface(receivers,normals,gid.xy,int(frame.ao.w),frame.view);
    if(!pilot && surface.depth<1.) {cell_receivers[gid.xy]=float4(surface.position,asfloat(surface.key));}
    let active=surface.depth<1. && gi_consumed(gid.xy);
    if(active && !pilot) {
        let maximum=uint(frame.ao.z);
        let base=max(maximum/REG_GI_ADAPTIVE_RATIO,1u);
        let concentrated=gi_needs_samples(gid.xy,surface.position,surface.normal,base*max(frame.sampling.w,1u));
        let budget=concentrated ? maximum : base;
        rays=budget*max(frame.sampling.w,1u);
    }
    let ng=active ? screen_geometric_normal(receivers,surface.pixel,surface.position,surface.normal) : surface.normal;
    let position_error=active ? surface_position_error(ao_receiver_object(surface.key),surface.position) : float3(0.);
    prepared.accumulation=float4(0.);
    let receives_world=ao_receiver_world(surface.key);
    var environment_weight=0.;
#ifndef VORK_PROBES
    if(active && !pilot && receives_world && gi_sources.w!=0u && frame.environment.x>0.) {
        // Compare cosine-weighted sky energy on the two sides of the receiver.
        // The local proposal retains at least half the draws for secondary hits.
        let front=env_diffuse.SampleLevel(env_sampler,environment_uv(surface.normal,frame.environment_rotation),0.).rgb;
        let back=env_diffuse.SampleLevel(env_sampler,environment_uv(-surface.normal,frame.environment_rotation),0.).rgb;
        environment_weight=diffuse_environment_probability(front,back,frame.environment_color.rgb);
    }
#endif
    prepared.position_world=float4(surface.position,environment_weight);
    prepared.normal_view=float4(surface.normal,surface.view_depth);
    prepared.geometric_active=float4(ng,active ? 1. : 0.);
    prepared.error=float4(position_error,float(rays));
    prepared.moments=float4(0.);
    if(pilot) {
        GiGuideRecord empty={};
        let size=image_size(output);
        let winner=gi_pilot_index(gid.xy,size);
        gi_guide[gi_receiver_index(gid.xy,size.x)]=empty;
        gi_guide[winner]=empty;
        gi_guide[winner+1u]=empty;
    }
    // Pilots publish only gi_guide; beauty initializes its own query and guides.
    if(!pilot) gi_accumulation[at]=prepared;
    if(!active) {
        if(pilot) return;
        output[gid.xy]=surface.depth>=1. ? float4(1.,0.,0.,0.) : float4(1.,surface.view_depth,encode_octahedron(surface.normal));
        incident_output[gid.xy]=float4(0.);return;
    }
    } else {prepared=gi_accumulation[at];}
    // Inactive cells skip every later batch before receiver reconstruction or
    // the support-aware demand scan. Their first batch published filter guides.
    if(prepared.geometric_active.w==0.) {return;}
    let position=prepared.position_world.xyz;let n=prepared.normal_view.xyz;
#ifdef VORK_PROBES
    let full_world=false;
#else
    // The prefiltered world has no per-direction visibility. With a retained
    // map, beauty estimates the complete visible diffuse world on escapes.
    let full_world=!pilot && gi_sources.w!=0u && frame.environment.x>0.;
#endif
    let environment_weight=full_world ? prepared.position_world.w : 0.;
    let world_proposal=environment_weight>0.;
    let view_depth=prepared.normal_view.w;
    let ng=prepared.geometric_active.xyz;let position_error=prepared.error.xyz;
    let count=rays*uint(max(frame.temporal.y,1.));let first=uint(frame.temporal.x)*rays;
    // Replacement and radiance estimate the same clipped cosine measure.
    // The signed residual may be negative at finite sample counts.
    var hits=0.;var incident=float3(0.);
    let end=pilot ? rays : min(begin+REG_GI_RAY_BATCH,rays);
    // Narrow caps help concentrated secondary patches. Broad illumination keeps
    // the cheaper cosine proposal and its full support. The independent pilot
    // work decision is retained in rays before any beauty values are observed.
    GiProposal guide={};
    if(!pilot && rays>max(uint(frame.ao.z)/REG_GI_ADAPTIVE_RATIO,1u)*max(frame.sampling.w,1u)) {
        guide=gi_proposal(gid.xy,position,n);
    }
    var learned=float4(0.);var budget=float4(0.);var moments=prepared.moments;var pilot_stats=float3(0.);
    // Pilot and beauty streams must be independent for conditional unbiasedness.
    let sample_pixel=pilot ? gi_pixel_key(gid.xy)^uint2(0x91e10da5u,0x6c8e9cf5u) : gi_pixel_key(gid.xy);
    incident=prepared.accumulation.xyz;hits=prepared.accumulation.w;
    // The installed field allowance covers the roots. Reserve a trip each
    // for the mesh connection, a field miss, and the continuation.
    let phase_limit=field_visit_limit(GiGeometry(ray_alpha,ray_hit_buffers),gi_fields().xy)+3u;
    for(var k=begin;k<end;k++) {
        let before=incident;let before_hits=hits;
        float covered_emission=0.;
        bool light_pilot=false;
        bool has_hit=false;
        float3 hit_world=float3(0.);
        // Mesh connection, field connection (possibly several roots), then
        // continuation. Keep one material site irrespective of the hit source.
#ifdef VORK_NO_IMPLICIT
        let field_emitters=false;
#else
        let field_emitters=true;
#endif
        var walk=GiEmitterWalk.begin(pilot,V.has_mesh_emitters,field_emitters);
        uint phase;
        [loop] while(walk.next(phase_limit,field_emitters,phase)) {
            GiEmitterHit emitter={};
            DielectricHit closest={};
            float3 shading_direction=float3(0.);
            float2 footprint=float2(0.);
            float weight=0.;
            float continuation_pdf=0.;
            Lobe lobe=Lobe(0u,0.);
            bool curve=false;
            let connection=(V.has_mesh_emitters || field_emitters) && phase<2u;
            if(connection) {
                if(V.has_mesh_emitters && phase==0u) {
                    if(!gi_mesh_emitter_hit<P>(position,n,ng,sample_pixel,first+k,count,emitter)) continue;
                } else {
                    if(!gi_field_emitter_hit(position,n,ng,sample_pixel,first+k,count,walk,emitter)) {
                        walk.phase=2u;continue;
                    }
                }
                closest=emitter.hit;
                shading_direction=emitter.direction;
            } else {
                footprint=float2(2.)/float2(image_size(receivers));
                let u=sample_2d(sample_pixel,first+k,count,REG_SAMPLING_STREAM_RAY_GI);
                let strategy=sample_2d(sample_pixel,first+k,count,REG_SAMPLING_STREAM_PROBE_TRIANGLE);
                uint sampled_cap=~0u;
                float3 direction;
                float density;
                if(strategy.x<environment_weight) {
                    float environment_pdf;
                    let local=environment_proposal_sample(gi_environment_distribution,gi_environment_size(),u,environment_pdf);
                    direction=normalize(mul(frame.environment_rotation,float4(local,0.)).xyz);
                    density=lerp(gi_proposal_pdf(guide,n,direction),environment_pdf,environment_weight);
                } else {
                    var local_strategy=world_proposal ? float2((strategy.x-environment_weight)/(1.-environment_weight),strategy.y) : strategy;
                    var local_u=u;
                    if(!world_proposal && guide.total>0. && rays%4u==0u) {
                        // Separate cosine and cap lattices cover each component's full domain.
                        let index=first+k;
                        let period=gi_guide_mix(guide)>.5 ? 4u : 2u;
                        let cosine=index%period==0u;
                        let group=index/period;
                        let component_index=cosine ? group : index-group-1u;
                        let component_count=cosine ? count/period : count-count/period;
                        local_u=sample_2d(sample_pixel,component_index,component_count,REG_SAMPLING_STREAM_RAY_GI);
                        local_strategy=float2(cosine ? 1. : 0.,
                            sample_2d(sample_pixel,component_index,component_count,REG_SAMPLING_STREAM_PROBE_TRIANGLE).y);
                    }
                    direction=gi_proposal_direction(guide,n,local_u,local_strategy,sampled_cap);
                    density=gi_direction_pdf(guide,n,direction,environment_weight,sampled_cap);
                }
                var direction_weight=density>0. ? max(dot(n,direction),0.)/(REG_PI*density) : 0.;
                var light_origin=float3(0.);
                if(pilot && k>=REG_GI_PILOT_RAYS/2u) {
                    let light_count=analytic_tree_sources<V>(gi_light_nodes[0].links.w);
                    if(light_count>0u) {
                        let identity=V.has_multiple_analytic_lights
                            ? light_tree_pick(gi_light_nodes,2u*light_count-1u,position,strategy).identity
                            : gi_light_nodes[0].source.y;
                        let source=specialized_light<V>(lights[identity]);
                        if(source.position.w>0.) {
                            light_pilot=true;light_origin=source.position.xyz;
                            let area=source.position.w==3.;
                            if(area) {
                                let aperture=source.emitter_u.w!=0. ? .5*polar_disk(u) : u-.5;
                                light_origin+=aperture.x*source.emitter_u.xyz+aperture.y*source.emitter_v.xyz;
                            }
                            let uv=sample_2d(sample_pixel,first+k,count,REG_SAMPLING_STREAM_SECONDARY_EMITTER);
#ifndef VORK_NO_AREA_SPREAD
                            if(area && source.emitter_v.w<0.) {
                                direction=normalize(source.direction.xyz);
                            } else if(area && source.emitter_v.w>0. && spread_cone_solid_angle(source)<REG_PI) {
                                // The light-origin pilots locate bright bounce patches.
                                // Their proposal is independent of the beauty MIS and
                                // must reach the lamp's actual illuminated footprint.
                                float unused_ratio;
                                direction=spread_cone_direction(source,uv,unused_ratio);
                            } else
#endif
                            if(source.position.w==2.) {
                                // Punctual spot lights illuminate only their authored cone.
                                direction=emitter_cone_direction(normalize(source.direction.xyz),1.-source.direction.w,uv.x,uv.y);
                            } else {
                                let z=area ? sqrt(uv.x) : 1.-2.*uv.x;
                                let radius=sqrt(max(0.,1.-z*z));let phi=2.*REG_PI*uv.y;
                                direction=float3(radius*cos(phi),radius*sin(phi),z);
                                if(area) direction=mul(direction,ray_basis(normalize(source.direction.xyz)));
                            }
                            light_origin+=direction*(REG_FP32_GAMMA7*max(1.,length(light_origin)));
                            direction_weight=1.;
                        }
                    }
                }
                // Directions below the geometric plane would hit the receiver itself: misses.
                // Tangent ones (the sample square's edge maps to the horizon) are traced.
                if (!light_pilot && (dot(direction,ng)<0. || direction_weight<=0.)) {
                    break;
                }
                let origin=light_pilot ? light_origin : ray_origin(position,ng,direction,position_error);
                RayDesc ray;ray.Origin=origin;ray.Direction=direction;ray.TMin=0.;ray.TMax=REG_FP32_MAX;
                // Explicit candidates avoid Metal's repeat drift in automatic opaque
                // closest-hit traversal. Keep one admission/commit path on every GPU;
                // hardware still culls single-sided back faces and selects the closest hit.
                RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> query;
                query.TraceRayInline(ray_scene,RAY_FLAG_CULL_BACK_FACING_TRIANGLES,light_pilot ? REG_RAY_SHADOW : REG_RAY_GI_OCCLUDER,ray);
                // Bounded walk (loop_bound.slang); an exhausted walk refuses the frame.
                for(uint candidates=0u;query.Proceed();candidates++) {
                    if(loop_exhausted(candidates,ray_query_candidate_allowance(),REG_LOOP_SITE_GI_CANDIDATES)) break;
                    if(query.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
                    let candidate=RayIntersection(query.CandidateInstanceIndex(),query.CandidateInstanceID(),query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics());
                    if (diffuse_candidate_accepts<P,GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),ray_alpha,candidate,query.CandidateTriangleFrontFace(),query.CandidateWorldToObject3x4(),direction,float2(2.)/float2(image_size(receivers)))) {query.CommitNonOpaqueTriangleHit();}
                }
                closest.t=-1.;
                if(query.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
                    closest.t=query.CommittedRayT();closest.instance=query.CommittedInstanceIndex();closest.object=query.CommittedInstanceID();
                    closest.primitive=query.CommittedPrimitiveIndex();closest.barycentrics=query.CommittedTriangleBarycentrics();closest.world_to_object=query.CommittedWorldToObject3x4();
                }
#ifdef VORK_NATIVE_CURVES
                closest=merge_curve_hits<V,P,GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),ray_scene,closest,ray,
                    light_pilot ? REG_RAY_SHADOW : REG_RAY_GI_OCCLUDER,~0u,footprint);
#endif
                closest=merge_field_hits<P,GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),closest,ray_fields(ray_alpha),origin,direction,ray.TMax,light_pilot ? REG_RAY_SHADOW : REG_RAY_DIFFUSE,~0u,!light_pilot);
                if (closest.t<0.) {
                    if(world_proposal) {
                        let uv=environment_uv(direction,frame.environment_rotation);
                        let rgb=environment_radiance(gi_environment_source,uv,uint(frame.environment_color.w));
                        incident+=rgb*frame.environment.x*frame.environment_color.rgb*frame.radiance.w*direction_weight;
                    }
#if defined(VORK_PROBES)
                    // Integrate the complete escaping segment, including medium sources.
                    hits+=direction_weight;var radiance=world_radiance(direction);
                    incident+=radiance*frame.radiance.w*direction_weight;
#endif
                    break;
                }
                hits+=direction_weight;
                hit_world=origin+direction*closest.t;
                has_hit=true;
#ifdef VORK_NATIVE_CURVES
                curve=closest.barycentrics.x==-2.;
#endif
                if(!closest.field && !curve && ray_alpha[closest.instance*REG_RAY_SLOT_WORDS+2u]==REG_RAY_NO_ALPHA) break;
                shading_direction=gi_receiver_direction(light_pilot,direction,hit_world,position);
                weight=direction_weight;
                // Light-origin discovery has unit weight. Forecast a cosine continuation from the receiver.
                continuation_pdf=gi_continuation_pdf(n,shading_direction,weight);
                if(!closest.field && !curve && P.lobes) {
                    let random=float(screen_ray_hash(sample_pixel,first+k,REG_SAMPLING_STREAM_RAY_GI_LOBE))*REG_RADICAL_INVERSE_SCALE;
                    lobe=Lobe(LOBE_PICK,random);
                }
            }

            HitSurface h;
            let gradient=P.gradient_material(closest.object);
            if(closest.field) {
                h=field_point(closest.object,closest.field_hit,shading_direction,footprint,gradient);
#ifdef VORK_NATIVE_CURVES
            } else if(curve) {
                float2 barycentrics;
                let triangle=dielectric_curve<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),closest,shading_direction,barycentrics);
                h=triangle_point(triangle,closest.primitive,barycentrics,shading_direction,footprint,gradient);
#endif
            } else {
                let triangle=hit_triangle<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),closest.instance,closest.primitive,closest.object,closest.world_to_object);
                h=triangle_point(triangle,closest.primitive,closest.barycentrics,shading_direction,footprint,gradient);
            }
            h.s=surface_at<V,P>(h.v,h.entering,-shading_direction,h.k,lobe);
            if(!h.entering) h.face=-h.face;
            if(connection && closest.field) {
                let rejected=h.s.discarded || h.s.closure.geometry_opacity<=0.;
                walk.shade_root(closest.field_hit.t,rejected);
                if(rejected) continue;
                if(!material_covers_side<V>(h.v,h.entering)) continue;
            }
            if(connection && h.s.discarded) continue;
            let emitted=h.s.discarded ? float3(0.) : emitter_mesh_radiance<V,P>(h);
            if(connection) {
                let radiance=closest.field ? emitted*h.s.closure.geometry_opacity : emitted;
                if(closest.field ? any(radiance>float3(0.)) : any(radiance!=float3(0.)))
                    incident+=gi_connect_emitter<P>(emitter,h,position,n,ng,position_error,guide,radiance,environment_weight);
                continue;
            }

            if(light_pilot && (dot(n,shading_direction)<=0. ||
                !gi_visible_endpoint<P>(position,ng,position_error,shading_direction,hit_world,closest.object,h.face))) break;
            let radiance=light_hit_radiance<V,SecondaryShadows<V,P>,P,SecondaryHitWorld<P>>(h,sample_pixel,first+k,REG_RAY_DIFFUSE,emitted,false,false,gi_hit_light<V>(h.v.world,sample_pixel,first+k,count,pilot,P.lit && P.lit_material(h.v)),gi_visible_world<P>(sample_pixel,first+k,count));
            float source_pdf=0.;
            if((V.has_mesh_emitters || field_emitters) && any(emitted!=float3(0.))) {
                if(field_emitters && closest.field) {
                    source_pdf=field_emitter_pdf<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),gi_fields(),closest.instance,position);
                } else if(V.has_mesh_emitters && !curve && !closest.field) {
                    let triangle=RayIntersection(closest.instance,closest.object,closest.primitive,closest.barycentrics);
                    source_pdf=gi_emitter_pdf<P>(triangle,closest.world_to_object,position);
                }
            }
            let covered=emitted*(1.-gi_mis(continuation_pdf,source_pdf));
            let scale=frame.radiance.w*weight;
            // Beauty also draws a source connection. Forecast its continuation
            // share separately from the full signal measured by the pilot.
            if(pilot) covered_emission=dot(covered,float3(.2126,.7152,.0722))*scale;
            incident+=(pilot ? radiance : radiance-covered)*scale;
        }
        let value=dot(incident-before,float3(.2126,.7152,.0722));
        if(!pilot) moments+=float4((incident-before)*(incident-before),(hits-before_hits)*(hits-before_hits));
        if(pilot && !light_pilot) pilot_stats+=float3(value,1.,value*value);
        if(pilot && has_hit) gi_record_pilot(learned,budget,hit_world,value,covered_emission);
    }
    if(pilot) {
        let size=image_size(output);
        let winner=gi_pilot_index(gid.xy,size);
        gi_guide[gi_receiver_index(gid.xy,size.x)].x=pilot_stats.x/max(pilot_stats.y,1.);
        gi_guide[gi_receiver_index(gid.xy,size.x)].w=pilot_stats.z/max(pilot_stats.y,1.);
        gi_guide[winner]=gi_guide_record(learned);
        gi_guide[winner+1u]=gi_guide_record(budget);
        return;
    }
    if(end<rays) {gi_accumulation[at].accumulation=float4(incident,hits);gi_accumulation[at].moments=moments;return;}
    let total=float(max(rays,1u));
    var estimate=incident/total;
    // Zero baseline retention replaces the unoccluded prefilter exactly once.
    output[gid.xy]=float4(full_world ? 0. : 1.-hits/total,view_depth,encode_octahedron(n));
    let variance=dot(max(float3(0.),moments.xyz/total-estimate*estimate),float3(1./3.))/max(total-1.,1.);
    incident_output[gid.xy]=float4(estimate,log2(1.+variance));
    let visibility_mean=hits/total;
    let receiver=gi_receiver_index(gid.xy,image_size(output).x);
    gi_guide[receiver].y=full_world ? 0. : max(0.,moments.w/total-visibility_mean*visibility_mean)/max(total-1.,1.);
    gi_guide[receiver].z=(demand_mask.Load(int3(gid.xy,0)) & 2u)!=0u ? total : -total;
}
[shader("compute")]
[numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void compute(uint3 gid : SV_DispatchThreadID) {gi_pixel<Unspecialized,NoPrograms>(gid);}
