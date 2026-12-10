import hit_geometry;
import loop_bound;
import point_sphere;
import orthonormal_basis;
import bsdf_microfacet;
// Same-object spatial BSSRDF sampling. Homogeneous coefficients are frozen at
// entry, following OpenPBR's MFP/albedo contract; no world-medium state is used.
// Entry refracts through a visible GGX facet. Exit redistributes directions diffusely.
// Albedo inversion: OpenPBR 1.1.1, subsurface, van de Hulst approximation.
import vork_constants;
import vork_prelude;
import vork_sampling;
import closure;
import path_sampler;
float subsurface_single_albedo(float color,float g) {
    if (color<=0.) {return 0.;}
    if (color>=1.) {return 1.;}
    // Solve .139*s^2-(1.139+1.17*C)*s+1-C=0 using its
    // cancellation-free small root rather than rounded inverse-fit constants.
    let b=1.139+1.17*color;
    let s=2.*(1.-color)/(b+sqrt(b*b-4.*.139*(1.-color)));
    let square=s*s;
    return clamp((1.-square)/(1.-g*square),0.,1.);
}
float3 subsurface_phase(float3 axis,float g,float2 u) {
    // Algebraically cancel g from the HG inverse. This retains the exact
    // isotropic limit without an arbitrary near-zero anisotropy threshold.
    let h=2.*u.x-1.;let square=g*g;let denominator=1.+g*h;
    let cosine=clamp((h*(1.+square)+.5*g*(3.-square+h*h*(1.+square)))
        /(denominator*denominator),-1.,1.);
    let sine=sqrt(max(1.-cosine*cosine,0.));let phi=REG_TAU*u.y;
    return basis_direction(axis,float3(sine*cos(phi),sine*sin(phi),cosine));
}
struct SubsurfaceBoundary {
    float t;float3 world;uint object;uint instance;uint primitive;float2 barycentrics;float3x4 world_to_object;
};
bool subsurface_sphere_exit<G:IHitGeometry>(G g,StructuredBuffer<uint> words,uint remap,uint slot,uint primitive,
    float3 origin,float3 direction,float limit,out float t) {
    t=-1.;
#ifdef VORK_NO_PROCEDURAL_HITS
    return false;
#else
    let instance=remap==0xffffffffu ? slot : words[remap+slot];
    let record=instance_hit_record<G>(g,instance);
    if(hit_geometry_kind<G>(g,record)!=REG_HIT_KIND_SPHERE) return false;
    let pose=point_pose<G>(g,record,primitive);
    t=point_sphere_exit(pose,origin,direction,limit);
    return t>=0.;
#endif
}
bool subsurface_side_ok(bool front_face,uint side_mode) {
    return side_mode==0u || (side_mode==1u ? !front_face : front_face);
}
bool subsurface_segment_hits_sphere(float3 p,float3 d,float limit,float4 sphere) {
    let m=p-sphere.xyz;
    let r2=sphere.w*sphere.w;
    if (dot(m,m)<=r2) return true;
    let b=dot(m,d);
    if (b>0.) return false;
    let q=m-b*d;
    let disc=r2-dot(q,q);
    if (disc<0.) return false;
    return -b-sqrt(disc)<=limit;
}
SubsurfaceBoundary subsurface_boundary<G:IHitGeometry>(G g,uint remap,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,uint offset,uint identity,float3 p,float3 d,float limit,bool propagated=false,uint mask=0xffu,uint side_mode=1u) {
    RayDesc ray;ray.Origin=p;ray.Direction=d;ray.TMin=0.;ray.TMax=limit;
    // Adjacent segments own their shared endpoint. Native triangle queries
    // may exclude TMax and reject a zero-distance hit in the following segment.
    if(propagated && limit<REG_FP32_MAX) ray.TMax=asfloat(asuint(limit)+1u);
    let cull=side_mode==0u ? RAY_FLAG_NONE
        : (side_mode==1u ? RAY_FLAG_CULL_FRONT_FACING_TRIANGLES : RAY_FLAG_CULL_BACK_FACING_TRIANGLES);
    // Most flights encounter their own boundary first. Let traversal find that
    // triangle without reporting every candidate to the shader. Overlapping
    // meshes and two-sided instances can require the identity-filtered search.
    RayQuery<RAY_FLAG_FORCE_OPAQUE> nearest;
    SubsurfaceBoundary result={};result.t=-1.;
    nearest.TraceRayInline(scene,cull,mask,ray);
    for (uint candidates=0u;nearest.Proceed();candidates++) {
        if(loop_exhausted(candidates,REG_RAY_QUERY_CANDIDATE_ALLOWANCE,REG_LOOP_SITE_SUBSURFACE_NEAREST)) return result;
        float t;
        if(nearest.CandidateType()==CANDIDATE_PROCEDURAL_PRIMITIVE
            && words[offset+nearest.CandidateInstanceIndex()]==identity
            && subsurface_sphere_exit(g,words,remap,nearest.CandidateInstanceIndex(),nearest.CandidatePrimitiveIndex(),
                nearest.CandidateObjectRayOrigin(),nearest.CandidateObjectRayDirection(),limit,t))
            nearest.CommitProceduralPrimitiveHit(t);
    }
    if(nearest.CommittedStatus()==COMMITTED_PROCEDURAL_PRIMITIVE_HIT) {
        result.t=nearest.CommittedRayT();result.world=p+d*result.t;
        result.instance=nearest.CommittedInstanceIndex();result.object=nearest.CommittedInstanceID();
        result.primitive=nearest.CommittedPrimitiveIndex();result.barycentrics=float2(-1.,0.);
        result.world_to_object=nearest.CommittedWorldToObject3x4();
        return result;
    }
    if (nearest.CommittedStatus()!=COMMITTED_TRIANGLE_HIT) return result;
    let nearest_t=nearest.CommittedRayT();
    if (nearest_t>limit) return result;
    if (subsurface_side_ok(nearest.CommittedTriangleFrontFace(),side_mode) && nearest_t>0.
        && words[offset+nearest.CommittedInstanceIndex()]==identity) {
        result.t=nearest_t;result.object=nearest.CommittedInstanceID();result.instance=nearest.CommittedInstanceIndex();
        result.primitive=nearest.CommittedPrimitiveIndex();result.barycentrics=nearest.CommittedTriangleBarycentrics();
        result.world_to_object=nearest.CommittedWorldToObject3x4();
        return result;
    }
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> query;
    query.TraceRayInline(scene,cull,mask,ray);
    for (uint candidates=0u;query.Proceed();candidates++) {
        if(loop_exhausted(candidates,REG_RAY_QUERY_CANDIDATE_ALLOWANCE,REG_LOOP_SITE_SUBSURFACE_QUERY)) return result;
        if(query.CandidateType()==CANDIDATE_PROCEDURAL_PRIMITIVE && words[offset+query.CandidateInstanceIndex()]==identity) {
            float t;
            if(subsurface_sphere_exit(g,words,remap,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex(),
                query.CandidateObjectRayOrigin(),query.CandidateObjectRayDirection(),limit,t)) query.CommitProceduralPrimitiveHit(t);
        } else if (query.CandidateType()==CANDIDATE_NON_OPAQUE_TRIANGLE
            && words[offset+query.CandidateInstanceIndex()]==identity
            && subsurface_side_ok(query.CandidateTriangleFrontFace(),side_mode)
            && query.CandidateTriangleRayT()>0. && query.CandidateTriangleRayT()<=limit) {query.CommitNonOpaqueTriangleHit();}
    }
    if (query.CommittedStatus()!=COMMITTED_NOTHING) {
        result.t=query.CommittedRayT();result.object=query.CommittedInstanceID();result.instance=query.CommittedInstanceIndex();
        result.primitive=query.CommittedPrimitiveIndex();if(query.CommittedStatus()==COMMITTED_TRIANGLE_HIT) result.barycentrics=query.CommittedTriangleBarycentrics();
        else {result.barycentrics=float2(-1.,0.);result.world=p+d*result.t;}
        result.world_to_object=query.CommittedWorldToObject3x4();
    }
    return result;
}
struct SubsurfaceWalk {SubsurfaceBoundary boundary;float3 direction;float3 weight;float3 spectral_weight;float length;bool local;bool consequential_cap;};
// A deferred walk carries its prospective spectral continuation alongside RGB.
// spectral_weight is zero for a walk without that continuation.
float3 subsurface_residual(float3 weight,float3 spectral_weight) {
    return max(weight,spectral_weight);
}
interface ISubsurfaceSegments {
    static const bool propagated;
    static bool segment(float3 p,inout float3 d,inout bool escaped,inout float previous_distance,out float limit,out float3 transfer);
};
SubsurfaceWalk subsurface_walk<S:ISubsurfaceSegments,G:IHitGeometry>(G geom,uint remap,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,uint offset,uint identity,float3 p,float3 normal,Closure c,float3 incident,float entry_ratio,bool arrival_sensor,float3 prefix_basis,PathSampler sampler,inout uint rng,uint mask,bool entry_front=true,float4 owner_sphere=float4(0.,0.,0.,REG_FP32_MAX)) {
    SubsurfaceWalk result={};result.boundary.t=-1.;
    let color=clamp(c.subsurface_color,float3(0.),float3(1.));
    let deferred=any(prefix_basis>float3(0.));
    let sampled_color=clamp(dot(prefix_basis,c.subsurface_color),0.,1.);
    let radius=c.subsurface_radius*c.subsurface_radius_scale;
    let active=select(radius>float3(0.),float3(1.),float3(0.));
    let count=active.x+active.y+active.z;
    // Exact zero-MFP limits form a local spectral component. Sample that
    // component separately; never replace tiny authored lengths by a floor.
    let local_probability=(3.-count)/3.;
    if (path_random(rng)<local_probability) {
        if(deferred) result.spectral_weight=(float3(1.)-active)*sampled_color/local_probability;
        result.local=true;result.weight=(float3(1.)-active)*color/local_probability;return result;
    }
    let safe_radius=select(radius>float3(0.),radius,float3(1.));
    var weight=active/(1.-local_probability);
    var spectral_weight=deferred ? weight : float3(0.);
    let log_radius=log(safe_radius);
    let g=clamp(c.subsurface_scatter_anisotropy,-1.+REG_FP32_EPSILON,1.-REG_FP32_EPSILON);
    let albedo=float3(subsurface_single_albedo(color.x,g),subsurface_single_albedo(color.y,g),subsurface_single_albedo(color.z,g));
    let spectral_albedo=deferred ? subsurface_single_albedo(sampled_color,g) : 0.;
    if (dot(-incident,c.geometry_normal)<=0.) return result;
    c.specular_roughness_anisotropy=0.;
    let u=path_random(rng);let v=path_random(rng);
    let facet=transport_visible_normal(c,-incident,float2(u,v));
    var direction=refract(incident,facet,1./entry_ratio);
    if (dot(direction,normal)>=0.) return result;
    let entry_p=p;
    var escaped=false;var previous_distance=0.;
    // Dwivedi's half-space proposal tilts both direction and distance toward the
    // entry interface. Only ordinary isotropic flights participate in this experiment.
    let alpha=max(albedo.x,max(albedo.y,albedo.z));
    let inv_length=sqrt(1.-pow(alpha,2.44294-.0215813*alpha+.578637/max(alpha,1e-8)));
    let guide=!S.propagated && g==0. && inv_length>1e-4 && inv_length<.99999;
    let phase_log=guide ? log((1.+inv_length)/(1.-inv_length)) : 0.;
    var guided_step=false;
    var stretch=1.;
    var sampled_stretch=1.;
    var angular_ratio=1.;
    let bounded_owner=!S.propagated && owner_sphere.w<REG_FP32_MAX;
    var max_r=owner_sphere.w;
    // Count segments as well as collisions, including steps that round back to p.
    for (uint step=0u;step<REG_SUBSURFACE_WALK_ALLOWANCE;++step) {
        float limit;float3 transfer;
        if(!S.segment(p,direction,escaped,previous_distance,limit,transfer)) return result;
        weight*=transfer;
        if(deferred) spectral_weight*=transfer;
        // A mixture of exponential free-flight laws has support for every
        // channel with current throughput. All RGB components follow the same geometric path, with
        // their exact spectral likelihood ratio instead of a hero-channel mask.
        let proposal=subsurface_residual(weight,spectral_weight);
        let total=proposal.x+proposal.y+proposal.z;
        if (total==0.) return result;
        let probabilities=proposal/total;
        // Every walk vertex gets independent groups within this camera-path vertex.
        // Stratify the early collisions across exposure samples, even when other
        // walks have already exited. The tail can use the variable-length stream.
        let stratified=step<8u;
        let group=0x40000000u+16u*sampler.vertex+2u*step;
        let flight=stratified ? path_sample_group(sampler,group) : float4(0.);
        let choice=stratified ? flight.x : path_random(rng);
        // Two normalized probabilities can round to slightly less than one.
        // The last interval must still choose a channel with positive weight.
        let channel=choice<probabilities.x ? 0u : (choice<probabilities.x+probabilities.y || proposal.z==0. ? 1u : 2u);
        let sampled=-log(stratified ? flight.y : path_random(rng))*(safe_radius[channel]/sampled_stretch);
        // Cull same-side faces while still at the entry point to prevent self-intersection;
        // once inside the medium, accept exits from either side so open single-sided sheets
        // scatter and exit cleanly just as closed solids do.
        let side_mode=result.length==0. ? (entry_front ? 1u : 2u) : 0u;
        let ray_limit=min(sampled,limit);
        SubsurfaceBoundary boundary={};boundary.t=-1.;
        if (!bounded_owner || subsurface_segment_hits_sphere(p,direction,ray_limit,owner_sphere)) {
            boundary=subsurface_boundary(geom,remap,scene,words,offset,identity,p,direction,ray_limit,S.propagated && limit<=sampled,mask,side_mode);
        }
        let exiting=boundary.t>=0. && boundary.t<=sampled;let distance=exiting ? boundary.t : ray_limit;
        let scattering=!exiting && sampled<limit;
        result.length+=distance;
        var log_density=-distance/safe_radius;
        if (scattering) {log_density-=log_radius;}
        // Log-sum-exp normalization preserves arbitrary positive authored MFPs
        // without overflow in 1/r or underflow in the sampled flight's PDF.
        let positive=proposal>float3(0.);
        let log_joint=select(positive,log_density+log(select(positive,proposal,float3(1.))),float3(-REG_FP32_MAX));
        var maximum=max(log_joint.x,max(log_joint.y,log_joint.z));
        var denominator_density=float3(0.);
        if(guided_step) {
            let guided_density=(-distance/safe_radius)*stretch
                + (scattering ? log(stretch)-log_radius : float3(0.));
            let guided_joint=select(positive,guided_density+log(select(positive,proposal,float3(1.)))
                +log(angular_ratio),float3(-REG_FP32_MAX));
            maximum=max(maximum,max(guided_joint.x,max(guided_joint.y,guided_joint.z)));
            denominator_density=.5*exp(guided_joint-float3(maximum))*select(positive,float3(1.),float3(0.));
        }
        let density=exp(log_joint-float3(maximum))*select(positive,float3(1.),float3(0.));
        denominator_density+=(guided_step ? .5 : 1.)*density;
        let weighted_density=density*(total/(denominator_density.x+denominator_density.y+denominator_density.z));
        if(deferred) {
            let denominator=select(positive,proposal,float3(1.));
            spectral_weight=(spectral_weight/denominator)*weighted_density;
            weight=(weight/denominator)*weighted_density;
        } else weight=weighted_density;
        if (exiting) {
            result.boundary=boundary;result.direction=direction;result.weight=weight;result.spectral_weight=spectral_weight;return result;
        }
        p+=direction*distance;
        if(!scattering) continue;
        escaped=false;previous_distance=0.;weight*=albedo;
        if(deferred) spectral_weight*=spectral_albedo;
        // Outside a finite mesh's bounding sphere, a 3D random walk returns to
        // the sphere with harmonic probability R_0 / r. Weight throughput
        // roulette by that potential and apply unbiased running-maximum
        // distance Russian roulette whenever the walk reaches a new farthest
        // excursion r_now > max_r. Closed solids remain inside owner_sphere
        // and never trigger this branch.
        let importance=bounded_owner ? (owner_sphere.w/max_r) : 1.;
        let energy=subsurface_residual(weight,spectral_weight)*importance;
        let survive=min(max(energy.x,max(energy.y,energy.z)),1.);
        if ((stratified ? flight.z : path_random(rng))>=survive) {return result;}
        weight/=survive;
        if(deferred) spectral_weight/=survive;
        if (bounded_owner) {
            let r_now=length(p-owner_sphere.xyz);
            if (!isfinite(r_now)) {return result;}
            if (r_now>max_r) {
                let keep=max_r/r_now;
                if (path_random(rng)>=keep) {return result;}
                weight/=keep;
                if (deferred) spectral_weight/=keep;
                max_r=r_now;
            }
        }
        let phase=stratified ? path_sample_group(sampler,group+1u).xy : float2(0.);
        let a=stratified ? phase.x : path_random(rng);
        let b=stratified ? phase.y : path_random(rng);
        guided_step=guide && dot(p-entry_p,normal)<0.;
        if(guided_step) {
            let guided=(stratified ? flight.w : path_random(rng))<.5;
            if(guided) {
                let cosine=clamp((1.-(1.+inv_length)*exp(-a*phase_log))/inv_length,-1.,1.);
                direction=basis_direction(normal,float3(sqrt(max(0.,1.-cosine*cosine))*
                    float2(cos(REG_TAU*b),sin(REG_TAU*b)),cosine));
            } else direction=subsurface_phase(direction,g,float2(a,b));
            stretch=1.-inv_length*dot(direction,normal);
            angular_ratio=2.*inv_length/(phase_log*stretch);
            sampled_stretch=guided ? stretch : 1.;
        } else {
            direction=subsurface_phase(direction,g,float2(a,b));
            stretch=1.;angular_ratio=1.;sampled_stretch=1.;
        }
    }
    // A straight segment either exits or scatters. Surviving the last
    // scattering roulette leaves at least one channel at unit weight.
    // An authored propagation segment can end without scattering.
    result.consequential_cap=!S.propagated || any(subsurface_residual(weight,spectral_weight)>float3(1e-4));
    // Lossless channels must eventually leave a closed homogeneous object.
    // At the work limit, project them onto a real exit along the final chord.
    // Barycentric endpoint probabilities preserve constant and linear boundary
    // radiance on that chord. The remaining spatial and path-length law is approximate.
#ifndef VORK_PROPAGATION
    let lossless=select(albedo==float3(1.),weight,float3(0.));
    let spectral_lossless=spectral_albedo==1. ? spectral_weight : float3(0.);
    let inside_bounds=!bounded_owner || length(p-owner_sphere.xyz)<=owner_sphere.w;
    if (!arrival_sensor && inside_bounds && any(max(lossless,spectral_lossless)>float3(0.))) {
        let forward=subsurface_boundary(geom,remap,scene,words,offset,identity,p,direction,REG_FP32_MAX,false,mask,0u);
        let back=subsurface_boundary(geom,remap,scene,words,offset,identity,p,-direction,REG_FP32_MAX,false,mask,0u);
        if (forward.t>0. || back.t>0.) {
            bool use_back=forward.t<=0.;
            if (forward.t>0. && back.t>0.) {
                let scale=max(forward.t,back.t);
                let f=forward.t/scale;let b=back.t/scale;
                use_back=path_random(rng)*(f+b)<f;
            }
            if (use_back) {result.boundary=back;result.direction=-direction;}
            else {result.boundary=forward;result.direction=direction;}
            result.spectral_weight=spectral_lossless;result.weight=lossless;result.length+=result.boundary.t;
        }
    }
#endif
    // Absorbing channels and transport needing authored segments or arrival
    // lengths have no lossless steady-state completion at this limit.
    return result;
}
