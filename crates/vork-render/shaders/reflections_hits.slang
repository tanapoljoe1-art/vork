import loop_bound;
import curve_candidate;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
import catcher;
import vork_shadow_coverage;
#endif
// Ray-traced reflections whose unseen hits shade their full surface (hit.slang,
// hit_lighting) on the shared Vulkan/Metal globals layout.
import vork_constants;
import frame;
import vork_ray_sampling;
import vork_ray_alpha;
import surface;
import variant;
import hit;
import dielectric_scene;
import emitter_mesh;
import vork_material_table;
import hit_lighting;
import vork_prelude;
import vork_sampling;
import vork_visibility;
import reflection_environment;
import reflection_receiver;
import reflection_reconstruction;
import decoupled_slots;
import reflection_bsdf;
import bsdf;
import dielectric_interface;
import material;
import ray_coverage;
import surface_lighting;
import subsurface_transport;
#ifdef VORK_HIT_WAVEFRONT
import hit_eval_wavefront;
public static uint hit_eval_sorted_pos;
#endif
// rt::reflections_hits_entries: the scene globals (frame.slang) occupy bindings 0-9.
[[vk::binding(11,0)]] Texture2D<float4> color : register(t4);
[[vk::binding(12,0)]] Texture2D<float4> receivers : register(t5);
[[vk::binding(13,0)]] Texture2D<float4> normals : register(t6);
[[vk::binding(14,0)]] Texture2D<float4> ambient : register(t7);
[[vk::binding(15,0)]] [[vk::image_format("rgba32f")]] RWTexture2DArray<float4> output : register(u8);
[[vk::binding(16,0)]] RaytracingAccelerationStructure ray_scene : register(t6);
[[vk::binding(17,0)]] StructuredBuffer<uint> ray_alpha : register(t7);
[[vk::binding(18,0)]] StructuredBuffer<uint> sampling : register(t8);
[[vk::binding(19,0)]] StructuredBuffer<uint> reflection_slots : register(t9);
[[vk::binding(20,0)]] StructuredBuffer<uint> reflection_guides : register(t10);
#ifdef VORK_METAL
struct ReflectionFields {StructuredBuffer<uint> buffers[REG_VISIBILITY_REFLECTION_WORDS];};
[[vk::binding(1,3)]] ParameterBlock<ReflectionFields> reflection_fields : register(VORK_REFLECTION_FIELDS_REGISTER);
#define reflection_records reflection_fields.buffers
#else
[[vk::binding(1,3)]] StructuredBuffer<uint> reflection_fields[REG_VISIBILITY_REFLECTION_WORDS];
#define reflection_records reflection_fields
#endif
struct ReflectionDispatch {uint4 work;uint4 packet;};
[[vk::binding(21,0)]] ConstantBuffer<ReflectionDispatch> reflection_dispatch : register(b11);
#define reflection_range reflection_dispatch.work
[[vk::binding(22,0)]] RWStructuredBuffer<float4> reflection_accumulation : register(u12);
[[vk::binding(23,0)]] StructuredBuffer<float> reflection_emitter_weights : register(t13);
// Raster geometry buffers ray hits read in place (rt::hit_record, rt::hits_layout).
#if (defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)) || defined(VORK_PACKED_SECONDARY_HITS)
#define ray_hit_buffers staged_hit_buffers
#elif defined(VORK_METAL)
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> ray_hit_buffers : register(VORK_HIT_REGISTER);
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> ray_hit_buffers[REG_RAY_HIT_BUFFERS];
#endif

typedef RayGeometry ReflectionGeometry;
#ifdef VORK_PROGRAM_TRACE
import geometric_trace;
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<ReflectionGeometry>(ReflectionGeometry(ray_alpha,ray_hit_buffers),ray_scene,origin,direction,minimum,maximum,mask,object);
}
#endif

// Sample the physical emitter and its visibility together at reflection hits.
uint secondary_sample_count() {return uint(frame.temporal.y)*max(frame.sampling.w,1u);}
#include "secondary_hit_lighting.slang"
bool reflection_coverage_priority(uint object) {
    let record=material_records[objects[object].material_index];
    return record.tag.x!=0u || record.extra.y>0.;
}

// Both traversals call this only for candidates at the same ray distance.
bool reflection_tie_precedes(RayIntersection candidate,bool coverage,DielectricHit closest,bool closest_coverage) {
    if(coverage!=closest_coverage) return coverage;
    if(candidate.instance_custom_data!=closest.object) return candidate.instance_custom_data<closest.object;
    return candidate.primitive_index<closest.primitive;
}
// Decorrelate multi-lobe selection across straight-transmitting crossings while
// preserving crossing-0 stratification over index.
float reflection_lobe_sample(uint2 cell,uint index,uint crossing,DielectricHit closest) {
    let lobe_cell=crossing==0u
        ? cell
        : cell^uint2(pixel_hash(crossing),pixel_hash(closest.object^pixel_hash(closest.primitive)));
    return float(screen_ray_hash(lobe_cell,index,REG_SAMPLING_STREAM_RAY_GI_LOBE))*REG_RADICAL_INVERSE_SCALE;
}
#if defined(VORK_METAL) || defined(VORK_NATIVE_CURVES)
DielectricHit scan_reflection_candidates<V:IVariant,P:IProgram>(DielectricHit closest,RayDesc desc,
        uint flags,float2 footprint,uint2 cell,uint index) {
    var closest_coverage=false;
    if(closest.t>=0.) {
        closest_coverage=reflection_coverage_priority(closest.object);
        desc.TMax=min(desc.TMax,asfloat(asuint(closest.t)+1u));
    }
    {
#ifdef VORK_NATIVE_CURVES
        SurfaceQuery query;
#else
        RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> query;
#endif
        query.TraceRayInline(ray_scene,flags,REG_RAY_SPECULAR,desc);
        var pending=curve_crossing_state();
        RayIntersection candidate={};
        let crossing_limit=ray_query_crossing_allowance();
        var progress=ray_query_progress(crossing_limit);
        for(uint trips=0u;pending.pending>=0. || query.Proceed();trips++) {
            if(ray_query_exhausted(trips,crossing_limit,REG_LOOP_SITE_REFLECTION_CROSSING,progress)) return closest;
            ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
            let g=ReflectionGeometry(ray_alpha,ray_hit_buffers);
#ifdef VORK_NATIVE_CURVES
            float t;
            if(!next_surface_crossing(g,query,desc,pending,candidate,t)) continue;
#else
            if(query.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
            let t=query.CandidateTriangleRayT();
            candidate=RayIntersection(query.CandidateInstanceIndex(),query.CandidateInstanceID(),query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics());
#endif
            if(closest.t>=0. && t>closest.t) continue;
            let coverage=reflection_coverage_priority(candidate.instance_custom_data);
            if(t==closest.t && !reflection_tie_precedes(candidate,coverage,closest,closest_coverage)) continue;
            let inverse=query.CandidateWorldToObject3x4();
            DielectricHit h={};
            h.t=t;h.instance=candidate.instance_index;h.object=candidate.instance_custom_data;
            h.primitive=candidate.primitive_index;h.barycentrics=candidate.barycentrics;h.world_to_object=inverse;
#ifdef VORK_NATIVE_CURVES
            if(candidate.barycentrics.x == -2.) {
                if(!catcher_keeps(h.object)) continue;
                h.gaussian_point=desc.Origin+t*desc.Direction;
                let point=dielectric_surface<V,P,ReflectionGeometry>(g,h,desc.Direction,footprint,Lobe(0u,0.));
                if(point.s.discarded || !material_covers_side<V>(point.v,point.entering)) continue;
                let opacity=candidate_scalar_opacity(objects[h.object].material_index,point.s.closure.geometry_opacity);
                if(!reflection_coverage_accepts(opacity,candidate,cell,index,SecondaryShadows<V,P>.sample_count())) continue;
            } else
#endif
            if(!reflection_candidate_accepts<P,ReflectionGeometry>(g,ray_alpha,candidate,query.CandidateTriangleFrontFace(),inverse,desc.Direction,footprint,cell,index,SecondaryShadows<V,P>.sample_count())) continue;
            closest=h;
            closest_coverage=coverage;
        }
    }
    return closest;
}
#endif
// A negative tag marks a proposal without a single reusable endpoint.
static uint sampled_endpoint;
struct SurfaceHits<V:IVariant,P:IProgram,C:IProgram=P,S:IProgram=C> : IReflectionTrace {
    static float connection_probability() {return V.has_mesh_emitters && ray_alpha[reflection_range.z+1u]>0u ? .5 : 0.;}
    static float emitter_pdf(RayIntersection hit,float3x4 inverse,float3 from) {
        return mesh_emitter_hit_pdf<ReflectionGeometry>(ReflectionGeometry(ray_alpha,ray_hit_buffers),reflection_range.z,reflection_emitter_weights,hit.instance_index,hit.primitive_index,hit.instance_custom_data,hit.barycentrics,inverse,from,true);
    }
    static DielectricHit nearest(RayDesc desc,float2 footprint,uint2 cell,uint index) {
        let ray=desc.Direction;
        DielectricHit closest={};closest.t=-1.;
#ifdef VORK_METAL
        // Apple HW-RT can change the first hit when a second query runs in this
        // kernel (observed on M5, 0.5.0). Resolve both primitive kinds and ties
        // together. Drop the Metal-specific selection when a per-device HW-RT
        // gate is available or Apple fixes the two-query behavior.
        closest=scan_reflection_candidates<V,C>(closest,desc,RAY_FLAG_FORCE_NON_OPAQUE,footprint,cell,index);
#else
        // First allow closest-hit pruning, then resolve equal-distance ties.
        // Both passes process candidates at the same material site.
        bool closest_coverage=false;
        [loop] for(uint pass=0u;pass<2u;pass++) {
            let ties=pass==1u;
            if(ties && closest.t<0.) break;
            RayDesc interval=desc;
            if(ties) {
                interval.TMin=closest.t>0. ? asfloat(asuint(closest.t)-1u) : 0.;
                interval.TMax=min(asfloat(asuint(closest.t)+1u),REG_FP32_MAX);
            }
            RayQuery<RAY_FLAG_NONE> query;
            query.TraceRayInline(ray_scene,ties ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_CULL_BACK_FACING_TRIANGLES,REG_RAY_SPECULAR,interval);
            let candidate_limit=ray_query_candidate_allowance();
            var progress=ray_query_progress(candidate_limit);
            for(uint trips=0u;query.Proceed();trips++) {
                if(ray_query_exhausted(trips,candidate_limit,REG_LOOP_SITE_REFLECTION_TRIANGLE,progress)) return closest;
                ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
                if(query.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
                let candidate=RayIntersection(query.CandidateInstanceIndex(),query.CandidateInstanceID(),query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics());
                bool coverage=false;
                if(ties) {
                    if(query.CandidateTriangleRayT()!=closest.t) continue;
                    coverage=reflection_coverage_priority(candidate.instance_custom_data);
                    if(!reflection_tie_precedes(candidate,coverage,closest,closest_coverage)) continue;
                }
                let inverse=query.CandidateWorldToObject3x4();
                if(!reflection_candidate_accepts<C,ReflectionGeometry>(ReflectionGeometry(ray_alpha,ray_hit_buffers),ray_alpha,candidate,query.CandidateTriangleFrontFace(),inverse,ray,footprint,cell,index,SecondaryShadows<V,S>.sample_count())) continue;
                if(!ties) {query.CommitNonOpaqueTriangleHit();continue;}
                closest.instance=candidate.instance_index;closest.object=candidate.instance_custom_data;
                closest.primitive=candidate.primitive_index;closest.barycentrics=candidate.barycentrics;closest.world_to_object=inverse;
                closest_coverage=coverage;
            }
            if(!ties && query.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
                closest.t=query.CommittedRayT();closest.instance=query.CommittedInstanceIndex();closest.object=query.CommittedInstanceID();
                closest.primitive=query.CommittedPrimitiveIndex();closest.barycentrics=query.CommittedTriangleBarycentrics();closest.world_to_object=query.CommittedWorldToObject3x4();
                closest_coverage=reflection_coverage_priority(closest.object);
            }
        }
#ifdef VORK_NATIVE_CURVES
        closest=scan_reflection_candidates<V,C>(closest,desc,RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_SKIP_TRIANGLES,footprint,cell,index);
#endif
#endif
        closest=merge_field_hits<C,ReflectionGeometry>(ReflectionGeometry(ray_alpha,ray_hit_buffers),closest,ray_fields(ray_alpha),desc.Origin,ray,desc.TMax,REG_RAY_SPECULAR);
        return closest;
    }
    // A separate source connection competes only with emitted radiance. Reflected
    // surface lighting has no source proposal and retains its ordinary weight.
    static float3 direction(ReflectionSite site,uint2 cell,uint index,float3 incident,float3 ray,float pdf,bool connection,EmitterTriangle selected) {
        let size=vork_dimensions(receivers);let footprint=connection ? float2(0.) : float2(1.)/float2(size);let receiver=site.receiver;
        let n=site.normal;
        let position=site.position;
        let geometric=site.geometric;
        let error=site.error;
        let origin=ray_origin(position,geometric,ray,error);
        RayDesc desc;
        desc.Origin=origin;desc.Direction=ray;
        desc.TMin=0.;desc.TMax=REG_FP32_MAX;
        var transmission=float3(1.);var source=float3(0.);
        let world_specular=site.world_specular;
        for(uint crossing=0u;;crossing++) {
            if(loop_exhausted(crossing,REG_RAY_QUERY_CROSSING_ALLOWANCE,REG_LOOP_SITE_REFLECTION_CROSSING)) break;
            let closest=nearest(desc,footprint,cell,index);
            sampled_endpoint=closest.t<0. ? 0u : closest.object+1u;
            if (closest.t<0.) {
                // An escaped hardware ray sees the World rather than a local probe.
                return connection ? float3(0.) : (source+transmission*select(world_specular,directional_radiance(position,n,-incident,ray,0.,true,frame,env_specular,env_sampler),float3(0.)))*receiver.reflected*frame.radiance.w;
            }
            let hit=RayIntersection(closest.instance,closest.object,closest.primitive,closest.barycentrics);
            let target=connection && !closest.field && hit.instance_index==selected.instance && hit.primitive_index==selected.primitive;
            if (ray_alpha[hit.instance_index*REG_RAY_SLOT_WORDS+2u]==REG_RAY_NO_ALPHA) {return source*receiver.reflected*frame.radiance.w;}
            let inverse=closest.world_to_object;
            let u=select(P.lobes,reflection_lobe_sample(cell,index,crossing,closest),0.);
            var h=dielectric_surface<V,P,ReflectionGeometry>(ReflectionGeometry(ray_alpha,ray_hit_buffers),closest,ray,footprint,Lobe(select(P.lobes,LOBE_PICK,0u),u));
            if(connection && (h.s.discarded || !material_covers_side<V>(h.v,h.entering))) return float3(0.);
            let emitted=h.s.discarded ? float3(0.) : emitter_mesh_radiance<V,P>(h);
            if(target) return transmission*emitted*receiver.reflected*frame.radiance.w;
            if(!connection) {
                // Non-source instances have no competing proposal. Builtin black
                // emission also needs no MIS geometry; retain conservative program support.
                let builtin=material_records[objects[h.v.object].material_index].tag.x==0u;
                let light_pdf=(V.has_mesh_emitters && !closest.field && closest.barycentrics.x>=0. && (!builtin || any(h.s.closure.emission_color*h.s.closure.emission_luminance!=float3(0.)))) ? emitter_pdf(hit,inverse,position) : 0.;
                // The hit's diffuse World arrives only along directions that escape
                // the scene, exactly as at GI hits; its glossy World only if the
                // mirror direction escapes.
                let world=SecondaryHitWorld<C>(
                    sample_2d_installed(sampling,frame.sampling.x,cell,index,sampling[frame.sampling.x],REG_SAMPLING_STREAM_MEDIUM_ENVIRONMENT),footprint);
                let radiance=light_hit_radiance<V,SecondaryShadows<V,S>,P,SecondaryHitWorld<C>>(h,cell,index,REG_RAY_DIFFUSE|REG_RAY_SPECULAR,emitted,false,false,float2(-1.,1.),world);
                let mis=pdf/(pdf+light_pdf);
                source+=transmission*(radiance-emitted+emitted*mis);
            }
            if(!V.has_null_connection || h.s.discarded || h.s.is_hair) break;
            let material=objects[h.v.object].material_index;
            if((material_records[material].tag.z&REG_FLAG_NULL_CONNECTION)==0u) break;
            let air=DielectricSegment(float3(1.),0.,1.,1.,~0u);
            transmission*=transport_null_transmittance<V>(h.s.closure,-ray,air,h.s.geometric,h.face,material)*h.s.weight;
            if(!any(transmission>float3(0.))) break;
            desc.Origin=surface_ray_origin(h.v.world,surface_position_error(closest.object,h.v.world),h.face,ray);
        }
        return source*receiver.reflected*frame.radiance.w;
    }
    static bool sample_emitter(inout ReflectionSite site,uint2 cell,uint index,float3 incident,out EmitterTriangle selected,out float3 axis,out float mixture_pdf) {
        selected={};axis=float3(0.);mixture_pdf=0.;
        if(!V.has_mesh_emitters) return false;
        let base=reflection_range.z;let count=ray_alpha[base+1u];
        if(count==0u) {return false;}
        let selector=float(screen_ray_hash(cell,index,REG_SAMPLING_STREAM_SECONDARY_EMITTER))*REG_RADICAL_INVERSE_SCALE;
        let square=sample_2d_installed(sampling,frame.sampling.x,cell,index,sampling[frame.sampling.x],REG_SAMPLING_STREAM_REFLECTION_EMITTER);
        let primitiveBits=screen_ray_hash(cell,index,REG_SAMPLING_STREAM_POINT_PRIMITIVE);
        float2 area;
        selected=mesh_select<ReflectionGeometry>(ReflectionGeometry(ray_alpha,ray_hit_buffers),base,float3(selector,square),primitiveBits,reflection_emitter_weights,true,site.position,area);
        selected.barycentrics=emitter_area_barycentrics(area);
        if(selected.probability<=0.) return false;
        let inverse=(float3x4)object_normal(selected.object);
        let geometry=hit_emitter<ReflectionGeometry>(ReflectionGeometry(ray_alpha,ray_hit_buffers),selected.instance,selected.primitive,selected.object,inverse,selected.barycentrics);
        axis=normalize(geometry.point-site.position);
        if(dot(axis,site.geometric)<=0.) {return false;}
        let light_pdf=selected.probability*emitter_mesh_pdf<ReflectionGeometry>(ReflectionGeometry(ray_alpha,ray_hit_buffers),base,selected.instance,geometry.area,site.position,geometry.point,geometry.face);
        if(light_pdf<=0.) {return false;}
        float bsdf_pdf;let response=reflection_bsdf_evaluate(site.bsdf,-incident,axis,bsdf_pdf);
        mixture_pdf=bsdf_pdf;
        site.receiver.reflected=response/(light_pdf+mixture_pdf);
        return any(site.receiver.reflected!=float3(0.));
    }
};
// For the short opaque camera budget each slot fits in one trace dispatch.
// Keep the positive reflected estimate and remove only this receiver's own
// environment in the later gather. Both passes run before packet slot reuse.
// Both accumulation modes share a single call through the material tracer.
void trace_reflection_slots<V:IVariant,P:IProgram,C:IProgram=P,S:IProgram=C>(uint3 gid,uint2 size,bool spatial) {
    let packet=reflection_dispatch.packet;
    var source_tag=0.;
    if(!spatial) {
        let receiver=reflection_receiver(reflection_guides,size,gid.xy,gid.z);
        if(!receiver.eligible) {output[gid]=float4(0.);return;}
        source_tag=receiver.source_tag;
    }
    let merged=(reflection_range.w&REG_REFLECTION_MERGED_SLOTS)!=0u;
    var slots=ReflectionSlots(reflection_slots,size,int2(gid.xy),frame,gid.z,reflection_range.x,reflection_range.y,merged,packet.x,packet.z);
    ReflectionSite site;uint index;
    var previous=0xffffffffu;var total=float3(0.);var count=0u;var endpoint=0u;
    // Each dispatch handles at most one batch per slot. Count batches
    // separately to keep the trip limit representable for large pools.
    bool finished=false;
    for(uint batch=0u;batch<slots.slot_limit && !finished;batch++) {
        for(uint sample=0u;sample<REG_REFLECTION_BATCH_SAMPLES;sample++) {
            if(!slots.next(reflection_slots,reflection_records,sampling,frame,site,index)) {finished=true;break;}
            if(sample==0u && REG_LOOP_CENSUS_ENABLED!=0u) loop_exhausted(batch,slots.slot_limit,REG_LOOP_SITE_REFLECTION_TRACE_SAMPLES);
            if(spatial) {
                let record=slots.layout.record(slots.at);
                if(record!=previous) {
                    if(count>0u) {reflection_accumulation[previous]=float4(total/float(count),asfloat(endpoint));}
                    previous=record;total=float3(0.);count=0u;endpoint=0u;
                }
                sampled_endpoint=0u;
            } else if(slots.consume_baseline()) {total-=reflection_bsdf_environment(site.bsdf);}
            let incident=-camera_view(site.position,frame);
            let u=sample_2d_installed(sampling,frame.sampling.x,gid.xy,index,sampling[frame.sampling.x],REG_SAMPLING_STREAM_REFLECTION);
            let shaded=reflection_sample<SurfaceHits<V,P,C,S>>(site,gid.xy,index,incident,u,SurfaceHits<V,P,C,S>.connection_probability());
            if(spatial) {
                total+=shaded/reflection_reconstruction_response(site.receiver.reflected);
                if(endpoint==0u) {endpoint=sampled_endpoint;}
                else if(sampled_endpoint!=0u && sampled_endpoint!=endpoint) {endpoint=0xffffffffu;}
                count++;
            } else {total+=shaded;}
        }
    }
    if(!finished && slots.next(reflection_slots,reflection_records,sampling,frame,site,index)) {
        loop_exhausted(slots.slot_limit,slots.slot_limit,REG_LOOP_SITE_REFLECTION_TRACE_SAMPLES);
    }
    if(spatial) {
        if(count>0u) {reflection_accumulation[previous]=float4(total/float(count),asfloat(endpoint));}
    } else {
        let at=(gid.y*size.x+gid.x)*REG_REFLECTION_CLASSES+gid.z;
        if(reflection_range.x!=0u) {total+=reflection_accumulation[at].rgb;}
        if(reflection_range.y>=frame.sampling.w) {output[gid]=float4(total/float(frame.sampling.w),source_tag);}
        else {reflection_accumulation[at]=float4(total,0.);}
    }
}
void gather_reflection_slots(uint3 gid,uint2 size) {
    let packet=reflection_dispatch.packet;
    let pixel=gid.y*size.x+gid.x;
    let layout=SlotLayout(size.x*size.y,frame.sampling.w,packet.x,packet.z);
    var sum=float3(0.);
    // Decode each receiver's baseline from the very same BSDF as the trace.
    var slots=ReflectionSlots(reflection_slots,size,int2(gid.xy),frame,gid.z,0u,frame.sampling.w,true,packet.x,packet.z);
    ReflectionSite site;uint index;var previous=0xffffffffu;
    // Each dispatch handles at most one batch per slot. Count batches
    // separately to keep the trip limit representable for large pools.
    bool finished=false;
    for(uint batch=0u;batch<slots.slot_limit && !finished;batch++) {
        for(uint sample=0u;sample<REG_REFLECTION_BATCH_SAMPLES;sample++) {
            if(!slots.next(reflection_slots,reflection_records,sampling,frame,site,index)) {finished=true;break;}
            if(sample==0u && REG_LOOP_CENSUS_ENABLED!=0u) loop_exhausted(batch,slots.slot_limit,REG_LOOP_SITE_REFLECTION_GATHER_SAMPLES);
            let record=layout.record(slots.at);
            if(record==previous) {continue;}
            previous=record;
            let own=reflection_accumulation[record];
            let endpoint=asuint(own.w);
            // Spatial tracing fits in one batch, so the first mask contains every
            // sample that contributed to this slot's mean.
            let count=float(countbits(reflection_slots[slots.at+REG_VISIBILITY_KEY_WORDS]));
            let response=reflection_reconstruction_response(site.receiver.reflected);
            let mass=response*count;
            var light=own.rgb*mass;
            if(site.receiver.roughness>.12 && endpoint!=0xffffffffu) {
                let key=uint2(reflection_slots[slots.at],reflection_slots[slots.at+1u]);
                for(int stride=1;stride<=int(REG_REFLECTION_GATHER_RADIUS);stride*=2) {
                  for(int y=-1;y<=1;y++) {for(int x=-1;x<=1;x++) {
                    if(x==0 && y==0) {continue;}
                    let q=int2(gid.xy)+stride*int2(x,y);
                    if(any(q<0) || any(q>=int2(size))) {continue;}
                    let other=uint(q.y)*size.x+uint(q.x);
                    // Every in-frame tap of an owned row is resident in the packet halo.
                    // The merge gives each key at most one slot per pixel.
                    let pool=layout.pool_size(reflection_slots);
                    let limit=REG_VISIBILITY_SLOTS+pool;
                    for(uint at=layout.first(reflection_slots,other,pool),visits=0u;at!=0xffffffffu;at=layout.next(reflection_slots,other,at,pool),visits++) {
                        if(loop_exhausted(at==0xfffffffeu ? limit : visits,limit,REG_LOOP_SITE_REFLECTION_NEIGHBOR_SLOTS)) break;
                        if(any(uint2(reflection_slots[at],reflection_slots[at+1u])!=key)) {continue;}
                        let neighbor=layout.record(at);
                        let payload=unpackHalf2x16ToFloat(reflection_records[5u][neighbor]);
                        if(!surface_reflection_traceable(payload) || surface_world_specular(payload.x)!=site.world_specular) {continue;}
                        let lobe=reflection_response(payload);
                        let tap_response=reflection_reconstruction_response(lobe.reflected);
                        if(lobe.roughness<=.12 || abs(lobe.roughness-site.receiver.roughness)>.03
                            || any(abs(lobe.reflected-site.receiver.reflected)>.15*min(response,tap_response))) {continue;}
                        let tap_count=float(countbits(reflection_slots[at+REG_VISIBILITY_KEY_WORDS]));
                        if(tap_count==0.) {continue;}
                        let tap=reflection_accumulation[neighbor];
                        let tap_endpoint=asuint(tap.w);
                        if(tap_endpoint==0xffffffffu || (tap_endpoint!=0u && endpoint!=0u && tap_endpoint!=endpoint)) {continue;}
                        let normal=decode_octahedron(unpackHalf2x16ToFloat(reflection_records[4u][neighbor]));
                        let affinity=pow(saturate(dot(normal,site.normal)),32.);
                        light+=reflection_exchange(own.rgb,tap.rgb,mass,tap_response*tap_count,stride,affinity);
                    }
                  }}
                }
            }
            sum+=light-reflection_bsdf_environment(site.bsdf);
        }
    }
    if(!finished && slots.next(reflection_slots,reflection_records,sampling,frame,site,index)) {
        loop_exhausted(slots.slot_limit,slots.slot_limit,REG_LOOP_SITE_REFLECTION_GATHER_SAMPLES);
    }
    output[gid]=float4(sum/float(frame.sampling.w),1.);
}

// Scenes with programs compile their own entry with their Programs (SlangForward::compute_program).
public void reflections_pixel<V:IVariant,P:IProgram,C:IProgram=P,S:IProgram=C>(uint3 gid) {
    let size=vork_dimensions(receivers);
    if(gid.x>=REG_REFLECTION_DISPATCH_PIXELS) {return;}
    let pixel=(reflection_range.w&~REG_REFLECTION_MERGED_SLOTS)+gid.x;
    if(pixel>=size.x*size.y || pixel>=reflection_dispatch.packet.y) {return;}
    gid.xy=uint2(pixel%size.x,pixel/size.x);
#ifdef VORK_NO_SPATIAL_LIGHTING
    trace_reflection_slots<V,P,C,S>(gid,size,false);
#else
    if(reflection_dispatch.packet.w==2u) {gather_reflection_slots(gid,size);return;}
    trace_reflection_slots<V,P,C,S>(gid,size,reflection_dispatch.packet.w==1u);
#endif
}
#ifdef VORK_HIT_WAVEFRONT
float3 prepared_refl_emitted<V:IVariant>(HitSurface h, uint sorted_pos) {
    if (h.s.discarded) { return float3(0.); }
    let header = asuint(hit_eval_transfer[sorted_pos]);
    if ((header.y & HIT_TRANSFER_HAS_EMISSION) != 0u) {
        return hit_eval_transfer[hit_eval_config.y + sorted_pos].rgb;
    }
    return emitter_mesh_first_lobe<V>(h);
}

public void reflections_trace<V:IVariant, C:IProgram=NoPrograms>(uint3 gid) {
    let size = vork_dimensions(receivers);
    let max_chunk_pixels = hit_eval_config.w / REG_REFLECTION_CLASSES;
    if (gid.x >= max_chunk_pixels) { return; }
    let local_thread = gid.x * REG_REFLECTION_CLASSES + gid.z;
    hit_eval_bins[hit_wf_pixel_head_at(local_thread)] = 0xffffffffu;
    let pixel = (reflection_range.w & ~REG_REFLECTION_MERGED_SLOTS) + gid.x;
    if (pixel >= size.x * size.y || pixel >= reflection_dispatch.packet.y) { return; }
    let pixel_xy = uint2(pixel % size.x, pixel / size.x);
    let receiver = reflection_receiver(reflection_guides, size, pixel_xy, gid.z);
    if (!receiver.eligible) { output[uint3(pixel_xy, gid.z)] = float4(0.); return; }
    let source_tag = receiver.source_tag;
    let packet = reflection_dispatch.packet;
    let merged = (reflection_range.w & REG_REFLECTION_MERGED_SLOTS) != 0u;
    var slots = ReflectionSlots(reflection_slots, size, int2(pixel_xy), frame, gid.z, reflection_range.x, reflection_range.y, merged, packet.x, packet.z);
    ReflectionSite site;
    uint index;
    var total = float3(0.);
    var list_head = 0xffffffffu;
    var list_tail = 0xffffffffu;
    let pixel_packed = (pixel_xy.x & 0xffffu) | (pixel_xy.y << 16u);
    let probability = SurfaceHits<V, NoPrograms, C, NoPrograms>.connection_probability();
    bool finished = false;
    for (uint batch = 0u; batch < slots.slot_limit && !finished; batch++) {
        for (uint sample = 0u; sample < REG_REFLECTION_BATCH_SAMPLES; sample++) {
            if (!slots.next(reflection_slots, reflection_records, sampling, frame, site, index)) { finished = true; break; }
            if (sample == 0u && REG_LOOP_CENSUS_ENABLED != 0u) loop_exhausted(batch, slots.slot_limit, REG_LOOP_SITE_REFLECTION_TRACE_SAMPLES);
            if (slots.consume_baseline()) { total -= reflection_bsdf_environment(site.bsdf); }
            let incident = -camera_view(site.position, frame);
            var u = sample_2d_installed(sampling, frame.sampling.x, pixel_xy, index, sampling[frame.sampling.x], REG_SAMPLING_STREAM_REFLECTION);
            let connection = u.x < probability;
            EmitterTriangle selected = {};
            float3 ray;
            float pdf;
            bool ok = true;
            if (connection) {
                ok = SurfaceHits<V, NoPrograms, C, NoPrograms>.sample_emitter(site, pixel_xy, index, incident, selected, ray, pdf);
            } else {
                u.x = (u.x - probability) / (1. - probability);
                ray = reflection_bsdf_sample(site.bsdf, -incident, u);
                let response = reflection_bsdf_evaluate(site.bsdf, -incident, ray, pdf);
                let weight = pdf > 0. ? response / pdf : float3(0.);
                if (dot(ray, site.geometric) <= 0. || all(weight == float3(0.))) { ok = false; }
                else { site.receiver.reflected = weight / (1. - probability); }
            }
            if (!ok) { continue; }
            let scale = site.receiver.reflected * frame.radiance.w / (connection ? probability : 1.);
            let footprint = connection ? float2(0.) : float2(1.) / float2(size);
            RayDesc desc;
            desc.Origin = ray_origin(site.position, site.geometric, ray, site.error);
            desc.Direction = ray;
            desc.TMin = 0.;
            desc.TMax = REG_FP32_MAX;
            let closest = SurfaceHits<V, NoPrograms, C, NoPrograms>.nearest(desc, footprint, pixel_xy, index);
            if (closest.t < 0.) {
                if (!connection) {
                    let sky = select(site.world_specular, directional_radiance(site.position, site.normal, -incident, ray, 0., true, frame, env_specular, env_sampler), float3(0.));
                    total += sky * scale;
                }
                continue;
            }
            if (ray_alpha[closest.instance * REG_RAY_SLOT_WORDS + 2u] == REG_RAY_NO_ALPHA) { continue; }
            let target = connection && !closest.field && closest.instance == selected.instance && closest.primitive == selected.primitive;
            let tag = material_records[material_record(closest.object)].tag.x;
            let hit_world = desc.Origin + ray * closest.t;
            let use_pick = tag != 0u && V.has_lobes;
            let lobe_u = use_pick ? reflection_lobe_sample(pixel_xy, index, 0u, closest) : 0.;
            let slot = hit_wf_enqueue(closest.instance, closest.primitive, closest.object, tag, use_pick, closest.barycentrics, footprint, ray, lobe_u, hit_world, 0u, false);
            if (slot != 0xffffffffu) {
                if (list_head == 0xffffffffu) { list_head = slot; }
                else {
                    var prev = asuint(hit_eval_pending[list_tail * REFL_PEND_WORDS + 0u]);
                    prev.w = slot;
                    hit_eval_pending[list_tail * REFL_PEND_WORDS + 0u] = asfloat(prev);
                }
                list_tail = slot;
                let flags = (connection ? REFL_PEND_FLAG_CONNECTION : 0u)
                    | (site.world_specular ? REFL_PEND_FLAG_WORLD_SPECULAR : 0u)
                    | (target ? REFL_PEND_FLAG_TARGET : 0u)
                    | ((gid.z & 0xffffu) << 16u);
                hit_eval_pending[slot * REFL_PEND_WORDS + 0u] = asfloat(uint4(pixel_packed, index, flags, 0xffffffffu));
                hit_eval_pending[slot * REFL_PEND_WORDS + 1u] = float4(0., 0., 0., pdf);
                hit_eval_pending[slot * REFL_PEND_WORDS + 2u] = float4(1., 1., 1., asfloat(selected.instance));
                hit_eval_pending[slot * REFL_PEND_WORDS + 3u] = float4(scale, asfloat(selected.primitive));
                let oct_n = packHalf2x16(encode_octahedron(site.normal));
                hit_eval_pending[slot * REFL_PEND_WORDS + 4u] = float4(site.position, asfloat(oct_n));
                hit_eval_pending[slot * REFL_PEND_WORDS + 5u] = float4(ray, 0.);
                hit_eval_pending[slot * REFL_PEND_WORDS + 6u] = float4(0.);
            }
        }
    }
    if (!finished && slots.next(reflection_slots, reflection_records, sampling, frame, site, index)) {
        loop_exhausted(slots.slot_limit, slots.slot_limit, REG_LOOP_SITE_REFLECTION_TRACE_SAMPLES);
    }
    if (list_head == 0xffffffffu) {
        let at = (pixel_xy.y * size.x + pixel_xy.x) * REG_REFLECTION_CLASSES + gid.z;
        if (reflection_range.x != 0u) { total += reflection_accumulation[at].rgb; }
        if (reflection_range.y >= frame.sampling.w) { output[uint3(pixel_xy, gid.z)] = float4(total / float(frame.sampling.w), source_tag); }
        else { reflection_accumulation[at] = float4(total, 0.); }
        return;
    }
    hit_eval_bins[hit_wf_pixel_head_at(local_thread)] = list_head;
    hit_eval_pending[hit_eval_config.y * REFL_PEND_WORDS + local_thread] = float4(total, source_tag);
}

public void reflections_shade<V:IVariant, P:IProgram, C:IProgram=NoPrograms, S:IProgram=C>(uint3 gid) {
    let pos = gid.x;
    if (pos >= hit_eval_bins[0u]) return;
    let slot = hit_eval_bins[hit_wf_sorted_at(pos)];
    hit_eval_sorted_pos = pos;
    let ids = asuint(hit_eval_requests[slot * 4u + 0u]);
    let bary_foot = hit_eval_requests[slot * 4u + 1u];
    let dir_lobe = hit_eval_requests[slot * 4u + 2u];
    let world_orig = hit_eval_requests[slot * 4u + 3u];
    let orig_id = asuint(world_orig.w);
    let p0 = asuint(hit_eval_pending[orig_id * REFL_PEND_WORDS + 0u]);
    let p1 = hit_eval_pending[orig_id * REFL_PEND_WORDS + 1u];
    let p2 = hit_eval_pending[orig_id * REFL_PEND_WORDS + 2u];
    let p4 = hit_eval_pending[orig_id * REFL_PEND_WORDS + 4u];
    let cell = uint2(p0.x & 0xffffu, p0.x >> 16u);
    let index = p0.y;
    let flags = p0.z;
    let connection = (flags & REFL_PEND_FLAG_CONNECTION) != 0u;
    let target = (flags & REFL_PEND_FLAG_TARGET) != 0u;
    let crossing = (flags >> 8u) & 0xffu;
    var source = p1.xyz;
    let pdf = p1.w;
    var transmission = p2.xyz;
    let position = p4.xyz;
    let ray = dir_lobe.xyz;
    let footprint = bary_foot.zw;
    let tag = ids.w & HIT_REQ_TAG_MASK;
    let world_to_object = (float3x4)object_normal(ids.z);
    DielectricHit closest = {};
    closest.t = 1.;
    closest.instance = ids.x;
    closest.primitive = ids.y;
    closest.object = ids.z;
    closest.barycentrics = bary_foot.xy;
    closest.world_to_object = world_to_object;
#if !defined(VORK_NO_PROCEDURAL_HITS) || defined(VORK_NATIVE_CURVES)
    closest.gaussian_point = world_orig.xyz;
#endif
    let use_pick = (ids.w & HIT_REQ_FLAG_LOBE_PICK) != 0u;
    let h = dielectric_surface<V, P, ReflectionGeometry, true>(
        ReflectionGeometry(ray_alpha, ray_hit_buffers),
        closest,
        ray,
        tag == 0u ? footprint : float2(0.),
        Lobe(use_pick ? LOBE_PICK : 0u, dir_lobe.w)
    );
    if (connection && (h.s.discarded || !material_covers_side<V>(h.v, h.entering))) {
        hit_eval_pending[orig_id * REFL_PEND_WORDS + 1u] = float4(0., 0., 0., pdf);
        return;
    }
    let emitted = h.s.discarded
        ? float3(0.)
        : (tag == 0u ? emitter_mesh_radiance<V, NoPrograms>(h) : prepared_refl_emitted<V>(h, pos));
    if (target) {
        hit_eval_pending[orig_id * REFL_PEND_WORDS + 1u] = float4(transmission * emitted, pdf);
        return;
    }
    if (!connection) {
        let hit = RayIntersection(closest.instance, closest.object, closest.primitive, closest.barycentrics);
        let light_pdf = (V.has_mesh_emitters && closest.barycentrics.x >= 0. && any(emitted != float3(0.)))
            ? SurfaceHits<V, NoPrograms, C, S>.emitter_pdf(hit, world_to_object, position) : 0.;
        let world = SecondaryHitWorld<C>(
            sample_2d_installed(sampling, frame.sampling.x, cell, index, sampling[frame.sampling.x], REG_SAMPLING_STREAM_MEDIUM_ENVIRONMENT), footprint);
        let radiance = light_hit_radiance<V, SecondaryShadows<V, S>, P, SecondaryHitWorld<C>>(h, cell, index, REG_RAY_DIFFUSE | REG_RAY_SPECULAR, emitted, false, false, float2(-1., 1.), world);
        let mis = pdf / (pdf + light_pdf);
        source += transmission * (radiance - emitted + emitted * mis);
    }
    hit_eval_pending[orig_id * REFL_PEND_WORDS + 1u] = float4(source, pdf);
    if (!V.has_null_connection || h.s.discarded || h.s.is_hair) return;
    let material = objects[h.v.object].material_index;
    if ((material_records[material].tag.z & REG_FLAG_NULL_CONNECTION) == 0u) return;
    let air = DielectricSegment(float3(1.), 0., 1., 1., ~0u);
    transmission *= transport_null_transmittance<V>(h.s.closure, -ray, air, h.s.geometric, h.face, material) * h.s.weight;
    if (!any(transmission > float3(0.))) return;
    let next_crossing = crossing + 1u;
    if (next_crossing > REG_REFLECTION_WAVEFRONT_CONTINUE_ROUNDS) {
        InterlockedMax(shader_errors[REG_REFLECTION_CONTINUATION_OBJECT_WORD], closest.object + 1u);
        return;
    }
    let next_origin = surface_ray_origin(h.v.world, surface_position_error(closest.object, h.v.world), h.face, ray);
    let updated_flags = (flags & ~(0xffu << 8u)) | ((next_crossing & 0xffu) << 8u);
    hit_eval_pending[orig_id * REFL_PEND_WORDS + 0u] = asfloat(uint4(p0.x, p0.y, updated_flags, p0.w));
    hit_eval_pending[orig_id * REFL_PEND_WORDS + 2u] = float4(transmission, p2.w);
    hit_eval_pending[orig_id * REFL_PEND_WORDS + 6u] = float4(next_origin, 0.);
    uint c;
    InterlockedAdd(hit_eval_bins[1u], 1u, c);
    if (c < hit_eval_config.y) {
        hit_eval_bins[hit_wf_continue_at(c)] = orig_id;
    }
}

public void reflections_continue<V:IVariant, C:IProgram=NoPrograms>(uint3 gid) {
    if (gid.x >= hit_eval_bins[2u]) return;
    let orig_id = hit_eval_bins[hit_wf_continue_at(gid.x)];
    let p0 = asuint(hit_eval_pending[orig_id * REFL_PEND_WORDS + 0u]);
    let p1 = hit_eval_pending[orig_id * REFL_PEND_WORDS + 1u];
    let p2 = hit_eval_pending[orig_id * REFL_PEND_WORDS + 2u];
    let p3 = hit_eval_pending[orig_id * REFL_PEND_WORDS + 3u];
    let p4 = hit_eval_pending[orig_id * REFL_PEND_WORDS + 4u];
    let p5 = hit_eval_pending[orig_id * REFL_PEND_WORDS + 5u];
    let p6 = hit_eval_pending[orig_id * REFL_PEND_WORDS + 6u];
    let cell = uint2(p0.x & 0xffffu, p0.x >> 16u);
    let index = p0.y;
    let flags = p0.z;
    let connection = (flags & REFL_PEND_FLAG_CONNECTION) != 0u;
    let world_specular = (flags & REFL_PEND_FLAG_WORLD_SPECULAR) != 0u;
    var source = p1.xyz;
    let pdf = p1.w;
    let transmission = p2.xyz;
    let sel_instance = asuint(p2.w);
    let sel_primitive = asuint(p3.w);
    let position = p4.xyz;
    let normal = decode_octahedron(unpackHalf2x16ToFloat(asuint(p4.w)));
    let ray = p5.xyz;
    let incident = -camera_view(position, frame);
    let size = vork_dimensions(receivers);
    let footprint = connection ? float2(0.) : float2(1.) / float2(size);
    RayDesc desc;
    desc.Origin = p6.xyz;
    desc.Direction = ray;
    desc.TMin = 0.;
    desc.TMax = REG_FP32_MAX;
    let closest = SurfaceHits<V, NoPrograms, C, NoPrograms>.nearest(desc, footprint, cell, index);
    if (closest.t < 0.) {
        if (!connection) {
            let sky = select(world_specular, directional_radiance(position, normal, -incident, ray, 0., true, frame, env_specular, env_sampler), float3(0.));
            source += transmission * sky;
        } else {
            source = float3(0.);
        }
        hit_eval_pending[orig_id * REFL_PEND_WORDS + 1u] = float4(source, pdf);
        return;
    }
    if (ray_alpha[closest.instance * REG_RAY_SLOT_WORDS + 2u] == REG_RAY_NO_ALPHA) { return; }
    let target = connection && !closest.field && closest.instance == sel_instance && closest.primitive == sel_primitive;
    let tag = material_records[material_record(closest.object)].tag.x;
    let hit_world = desc.Origin + ray * closest.t;
    let use_pick = tag != 0u && V.has_lobes;
    let crossing = (flags >> 8u) & 0xffu;
    let lobe_u = use_pick ? reflection_lobe_sample(cell, index, crossing, closest) : 0.;
    let updated_flags = (flags & ~REFL_PEND_FLAG_TARGET) | (target ? REFL_PEND_FLAG_TARGET : 0u);
    hit_eval_pending[orig_id * REFL_PEND_WORDS + 0u] = asfloat(uint4(p0.x, p0.y, updated_flags, p0.w));
    hit_wf_enqueue(closest.instance, closest.primitive, closest.object, tag, use_pick, closest.barycentrics, footprint, ray, lobe_u, hit_world, orig_id, true);
}
#endif
[shader("compute")]
[numthreads(REG_COMPUTE_TILE*REG_COMPUTE_TILE,1,1)]
void compute(uint3 gid : SV_DispatchThreadID) {reflections_pixel<Unspecialized,NoPrograms>(gid);}
