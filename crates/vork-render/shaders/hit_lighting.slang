import loop_bound;
import curve_candidate;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
import material;
// Outgoing radiance at ray hits the camera cannot see (ray GI, ray reflections,
// probe rays) uses the same analytic surface radiance as forward shading.
import vork_constants;
import frame;
import closure;
import variant;
import openpbr_core;
import bsdf;
import vork_ray_alpha;
import vork_ray_visibility;
import vork_ray_sampling;
import surface;
import surface_lighting;
import vork_sampling;
import hit;
import ray_coverage;
import shadow_coverage;
import emitter_mesh;
import light_connection;
import emitter;
import vork_prelude;
import vork_visibility;
__exported import vork_shadow_ray;
import dielectric_scene;
import subsurface_transport;

interface IHitShadowScene {
    static RaytracingAccelerationStructure scene();
    static RayGeometry geometry();
    static uint sample_count();
    static const bool subsurface;
}
// Shared secondary/probe/refraction/indirect IShadows wrapper parameterized by
// scene bindings and per-pass capabilities (glossy visibility, retained camera
// footprint, probe rays).
struct HitShadows<V:IVariant,P:IProgram,S:IHitShadowScene,let GlossyVisibility:bool=false,let Retained:bool=false,let ProbeVisibility:bool=true> : IShadows {
#ifdef VORK_NATIVE_CURVES
    static float3 curve_origin(uint object,uint strand,float3 world,float3 error,float3 outward,float3 direction) {
        return curve_strand_origin(S.scene(),S.geometry(),object,strand,world,error,outward,direction);
    }
#endif
    override static float glossy_visibility(float3 world,float3 face,float3 error,float3 direction,float2 footprint) {
        if(!GlossyVisibility) return 1.;
        let g=S.geometry();
        return hit_glossy_visibility<P,RayGeometry>(g,S.scene(),g.words,world,face,error,direction,footprint);
    }
    static const bool probe_rays=true;
    static bool probe_visible(float3 world,float3 normal,float3 position_error,float3 probe) {
        if(!ProbeVisibility) return true;
        let g=S.geometry();
        return probe_connection_visible<P,RayGeometry>(g,S.scene(),g.words,world,normal,position_error,probe);
    }
    static uint integration_count(uint index,out float3 normalization) {let count=index==0xffffffffu ? sample_count() : 1u;normalization=float3(float(count));return count;}
    static float3 integration_sample(uint tap,inout uint index,inout float3 world) {if(index==0xffffffffu) {index=tap;}return float3(1.);}
    static uint sample_count() {return S.sample_count();}
    static float3 visibility_direction(float3 world,float3 normal,LightValues record,uint light,float3 direction,float distance,float3 position_error,uint index,uint count,bool fibre=false) {
        return visibility_by_lobe(world,normal,record,light,direction,distance,position_error,index,count,fibre).diffuse;
    }
    override static RasterShadowVisibility visibility_by_lobe(float3 world,float3 normal,LightValues record,uint light,float3 direction,float distance,float3 position_error,uint index,uint count,bool fibre=false) {
        let g=S.geometry();
        return shadow_light_transmittance<P,RayGeometry,V>(g,S.scene(),g.words,light,world,normal,position_error,direction,distance,index,count,select(Retained,float2(0.),frame.lens.zw));
    }
    override static bool rough_sheet_direct() {return true;}
    static const bool subsurface=S.subsurface;
    static float thickness(uint object,float3 world,float3 direction) {
        if(S.subsurface) {return subsurface_exit(S.scene(),object,world,direction);}
        return 0.;
    }
};

// Shared diffuse closest-hit trace over triangles, native curves and implicit fields.
DielectricHit trace_diffuse_hit<V:IVariant,P:IProgram,G:IHitGeometry>(
    G g,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,RayDesc ray,
    uint triangle_mask,uint field_mask,bool field_gi_occluders,float2 footprint,uint loop_site,out bool exhausted
) {
    exhausted=false;
    // Explicit candidates avoid Metal's repeat drift in automatic opaque
    // closest-hit traversal. Keep one admission/commit path on every GPU;
    // hardware still culls single-sided back faces and selects the closest hit.
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> query;
    query.TraceRayInline(scene,RAY_FLAG_CULL_BACK_FACING_TRIANGLES,triangle_mask,ray);
    // Bounded walk (loop_bound.slang); advancing budget exhaustion retries across submissions.
    let candidates_allowed=ray_query_candidate_allowance();
    var progress=ray_query_progress(candidates_allowed);
    for(uint candidates=0u;query.Proceed();candidates++) {
        if(ray_query_exhausted(candidates,candidates_allowed,loop_site,progress)) {exhausted=true;break;}
        ray_query_observe(progress,candidates,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
        if(query.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        let candidate=RayIntersection(query.CandidateInstanceIndex(),query.CandidateInstanceID(),query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics());
        if(diffuse_candidate_accepts<P,G>(g,words,candidate,query.CandidateTriangleFrontFace(),query.CandidateWorldToObject3x4(),ray.Direction,footprint)) {query.CommitNonOpaqueTriangleHit();}
    }
    DielectricHit closest={};closest.t=-1.;
    if(exhausted) return closest;
    if(query.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
        closest.t=query.CommittedRayT();closest.instance=query.CommittedInstanceIndex();closest.object=query.CommittedInstanceID();
        closest.primitive=query.CommittedPrimitiveIndex();closest.barycentrics=query.CommittedTriangleBarycentrics();closest.world_to_object=query.CommittedWorldToObject3x4();
    }
#ifdef VORK_NATIVE_CURVES
    closest=merge_curve_hits<V,P,G>(g,scene,closest,ray,triangle_mask,~0u,footprint);
#endif
    closest=merge_field_hits<P,G>(g,closest,ray_fields(words),ray.Origin,ray.Direction,ray.TMax,field_mask,~0u,field_gi_occluders);
    return closest;
}

// World radiance along a ray that escapes the scene, before exposure (diffuse rays).
float3 world_radiance(float3 direction) {
    if ((frame.environment_links.x&REG_RAY_DIFFUSE)==0u) {return float3(0.);}
    var radiance=frame.radiance.xyz;
    if (frame.environment.x>0.) {
        radiance+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*env_specular.SampleLevel(env_sampler,environment_uv(direction,frame.environment_rotation),0.).rgb;
    }
    return radiance;
}
float hit_glossy_visibility<P:IProgram,G:IHitGeometry>(G g,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,float3 world,float3 face,float3 error,float3 direction,float2 footprint) {
    RayDesc ray;
    ray.Origin=ray_origin(world,face,direction,error);
    ray.Direction=direction;ray.TMin=0.;ray.TMax=REG_FP32_MAX;
    return dot(face,direction)>0. && !diffuse_ray_occluded<P,G>(g,scene,words,ray,REG_RAY_SPECULAR,footprint) ? 1. : 0.;
}
interface IHitWorld {
    float2 glossy_footprint();
    float3 color(HitSurface hit,Response response,float exposure);
}
struct BaselineHitWorld : IHitWorld {
    float2 glossy_footprint() {return float2(-1.);}
    float3 color(HitSurface hit,Response response,float exposure) {return response.color;}
};
// The prefiltered World assumes an open hemisphere. At an unseen hit, one
// cosine direction tests whether diffuse World is reached (replacing the
// open-hemisphere diffuse baseline) and mirror directions test glossy base and
// coat World visibility. Share one loop and one occlusion query across all
// three rays so Metal does not inline three separate intersection_query loops
// into secondary hit kernels, which hangs Apple M2/M2 Pro AGX compilation.
// Probe kernels keep their captured irradiance, which is already occluded.
#if defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))
[noinline]
#endif
float3 traced_hit_world_color<P:IProgram,G:IHitGeometry>(G geometry,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,HitSurface hit,Response response,float exposure,float2 sample,float2 footprint) {
    var result=response.color;
    if(hit.s.is_hair) {return result;}
    // A diffuse continuation can still evaluate glossy World in its pre-hook response.
    // Locally captured glossy radiance already accounts for visibility.
#ifndef VORK_PROBES
    let trace_diffuse=(frame.environment_links.x&REG_RAY_DIFFUSE)!=0u &&
        light_receives(frame.environment_links.x,frame.environment_links.y,objects[hit.v.object].metadata.x) &&
        (frame.environment.x>0. || any(frame.radiance.xyz!=float3(0.)));
#else
    let trace_diffuse=false;
#endif
    let base=response.baseline.glossy_world_base;
    let coat=response.baseline.glossy_world_coat;
    let has_base=any(base!=float3(0.));
    let has_coat=any(coat!=float3(0.));
    let base_mirror=reflect(-hit.s.view,hit.s.closure.geometry_normal);
    let coat_mirror=reflect(-hit.s.view,hit.s.closure.geometry_coat_normal);
    let trace_coat=has_coat && (!has_base || any(base_mirror!=coat_mirror));
    if(!trace_diffuse && !has_base && !has_coat) {return result;}
    let error=surface_position_error(hit.v.object,hit.v.world);
    var base_visibility=1.;
    var coat_visibility=1.;
    [loop] for(uint pass=0u;pass<3u;pass++) {
        let active=pass==0u ? trace_diffuse : (pass==1u ? has_base : trace_coat);
        if(!active) {continue;}
        var direction=pass==1u ? base_mirror : coat_mirror;
        if(pass==0u) {
            let disk=ray_concentric_disk(sample);
            direction=mul(float3(disk,sqrt(max(0.,1.-dot(disk,disk)))),ray_basis(hit.s.closure.geometry_normal));
        }
        let mask=pass==0u ? REG_RAY_DIFFUSE : REG_RAY_SPECULAR;
        var occluded=!(dot(hit.face,direction)>0.);
        if(!occluded) {
            RayDesc ray;
            ray.Origin=ray_origin(hit.v.world,hit.face,direction,error);
            ray.Direction=direction;ray.TMin=0.;ray.TMax=REG_FP32_MAX;
            occluded=diffuse_ray_occluded<P,G>(geometry,scene,words,ray,mask,footprint);
        }
        if(pass==0u) {
            let radiance=occluded ? float3(0.) : world_radiance(direction);
            result+=response.diffuse*radiance*exposure-response.baseline.diffuse;
        } else if(pass==1u) {
            base_visibility=occluded ? 0. : 1.;
            result-=base*(1.-base_visibility);
        } else {
            coat_visibility=occluded ? 0. : 1.;
        }
    }
    if(has_coat) {
        if(!trace_coat) {coat_visibility=base_visibility;}
        result-=coat*(1.-coat_visibility);
    }
    return result;
}
// Final material semantics shared by GI, reflection and probe hits. Consumers
// supply the shadow policy and apply exposure after this scene-linear result.
#if defined(VORK_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
float3 finalized_hit_radiance<V:IVariant,S:IShadows,P:IProgram>(HitSurface h,uint2 pixel,uint index,uint lobes) {
    float3 emission;
    return finalized_hit_radiance<V,S,P>(h,pixel,index,lobes,emission);
}
float3 finalized_hit_radiance<V:IVariant,S:IShadows,P:IProgram>(HitSurface h,uint2 pixel,uint index,uint lobes,out float3 emission,bool indirect_only=false,bool capture_endpoint=false,float2 analytic_source=float2(-1.,1.)) {
    return finalized_hit_radiance<V,S,P,BaselineHitWorld>(h,pixel,index,lobes,emission,indirect_only,capture_endpoint,analytic_source,BaselineHitWorld());
}
#if defined(VORK_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
float3 finalized_hit_radiance<V:IVariant,S:IShadows,P:IProgram,W:IHitWorld>(HitSurface h,uint2 pixel,uint index,uint lobes,out float3 emission,bool indirect_only,bool capture_endpoint,float2 analytic_source,W world) {
    emission=float3(0.);
    if(!indirect_only && !h.s.discarded) {emission=emitter_mesh_radiance<V,P>(h);}
    return light_hit_radiance<V,S,P,W>(h,pixel,index,lobes,emission,indirect_only,capture_endpoint,analytic_source,world);
}
float3 light_hit_radiance<V:IVariant,S:IShadows,P:IProgram,W:IHitWorld>(HitSurface h,uint2 pixel,uint index,uint lobes,float3 emission,bool indirect_only,bool capture_endpoint,float2 analytic_source,W world) {
    // Lit may encode reflected response; keep physical source radiance separate.
    h.s.closure.emission_luminance=0.;
    let lit=P.lit && P.lit_material(h.v);
    var first=h.s;
    if (lit && P.lobes) {first=surface_at<V,P>(h.v,h.entering,h.s.view,h.k,Lobe(0u,0.));}
    first.closure.emission_luminance=0.;
    let pre_count=select(lit,max(first.lobes,1u),0u);
    var lighting=float3(0.);var direct=float3(0.);
#ifdef VORK_LIT_DIRECTION
    DominantLight best_light={};
    let choose_direction=lit && lit_direction_material<P>(h.v);
#endif
    var site=hit_site(h.v,h.k,h.face,pixel,index,true);
    // Shader-to-RGB first receives all original lobes, then its returned
    // closure is shaded. A retained loop shares the full lighting graph across
    // both phases without specializing away dynamic material dispatch.
    [loop] for(uint i=0u;i<=pre_count;i++) {
        let final=i==pre_count;
        var surface=first;
        if(final) {
#ifdef VORK_LIT_DIRECTION
            if(lit) {h.s=surface_response<V>(P.apply_lit(h.v,first,h.k,SurfaceLighting(lighting,first.closure.geometry_opacity,direct,P.lit_reads_direction ? dominant_light_direction(best_light,h.v.world) : float3(0.))));}
#else
            if(lit) {h.s=surface_response<V>(P.apply_lit(h.v,first,h.k,SurfaceLighting(lighting,first.closure.geometry_opacity,direct)));}
#endif
            surface=h.s;
        } else {
            if(i>0u) {surface=surface_at<V,P>(h.v,h.entering,h.s.view,h.k,Lobe(i,0.));}
            surface.closure.emission_luminance=0.;
        }
        float3 scattering;float3 indirect_scattering;
        let mask=select(final,select(surface.is_hair,REG_RAY_SPECULAR,lobes),REG_RAY_DIFFUSE|REG_RAY_SPECULAR);
        var policy=AnalyticRadiance(mask,!final,indirect_only && final,capture_endpoint);
        policy.glossy_footprint=world.glossy_footprint();policy.hit_face=h.face;
        policy.exact_sources=lit && !final;
        policy.selected_source=int(analytic_source.x);policy.source_probability=analytic_source.y;
#ifdef VORK_LIT_DIRECTION
        let response=analytic_radiance_at<V,S,P.lit_reads_direction>(h.v,surface,site,policy,scattering,indirect_scattering,false,true,best_light,choose_direction && !final && i==0u);
#else
        let response=analytic_radiance_at<V,S>(h.v,surface,site,policy,scattering,indirect_scattering);
#endif
        var shading_hit=h;
        shading_hit.s=surface;
        let color=world.color(shading_hit,response,select(policy.exposed,frame.radiance.w,1.));
        if(final) return color*(P.lobes ? surface.weight : 1.)+emission;
        let weighted=color*surface.weight;let source=response.direct*surface.weight;
        if(i==0u) {lighting=weighted;direct=source;}
        else {lighting+=weighted;direct+=source;}
    }
    return emission;

}
// Consumers without an installed capability union retain the full evaluator.
float3 finalized_hit_radiance<S:IShadows,P:IProgram>(HitSurface h,uint2 pixel,uint index,uint lobes,out float3 emission,bool indirect_only=false,bool capture_endpoint=false) {
    return finalized_hit_radiance<Unspecialized,S,P>(h,pixel,index,lobes,emission,indirect_only,capture_endpoint);
}
