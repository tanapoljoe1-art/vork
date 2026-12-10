import loop_bound;
import curve_candidate;
#ifdef VORK_NATIVE_CURVES
import dielectric_scene;
import curve_geometry;
#endif
import ray_coverage;
import frame;
import surface;
import closure;
import material;
import vork_ray_alpha;
import vork_sampling;
import vork_prelude;
import bsdf;
import light_connection;

RasterShadowVisibility sheet_shadow_visibility(Closure c,float opacity,float3 transmitted) {
    let uncovered=1.-opacity;
    let diffuse=uncovered+opacity*transmitted;
    return RasterShadowVisibility(diffuse,transport_rough_transmission(c) ? float3(uncovered) : diffuse);
}
import hit;
import variant;
import vork_constants;
import vork_ray_sampling;
import openpbr_core;

// Decorrelate the two VNDF coordinates from alpha/lobe selection and from
// other sheets on the connection. Ray origin/direction distinguish connections
// even when they hit the same point; distance distinguishes repeated field roots.
float2 shadow_sheet_sample(RayDesc ray,float distance,uint object,uint primitive,uint sample_index) {
    var key=pixel_hash(asuint(frame.display.x)^asuint(ray.Origin.x)^pixel_hash(asuint(ray.Origin.y))^pixel_hash(asuint(ray.Origin.z)));
    key=pixel_hash(key^asuint(ray.Direction.x)^pixel_hash(asuint(ray.Direction.y))^pixel_hash(asuint(ray.Direction.z)));
    let site=uint2(key,pixel_hash(object^pixel_hash(primitive)^asuint(distance)));
    return float2(screen_ray_hash(site,sample_index,REG_SAMPLING_STREAM_SHADOW_SHEET_U)>>8u,
        screen_ray_hash(site,sample_index,REG_SAMPLING_STREAM_SHADOW_SHEET_V)>>8u)*(256.*REG_RADICAL_INVERSE_SCALE);
}

bool shadow_absorbing_solid(Closure c) {
    return !c.geometry_thin_walled && c.transmission_weight>0.
        && c.transmission_depth>0. && any(c.transmission_color<float3(1.));
}

float3 shadow_initial_attenuation(Closure c,RayDesc ray,float exit) {
    return transmission_attenuation(c.transmission_color,c.transmission_depth,max(min(exit,ray.TMax)-ray.TMin,0.));
}

// Final's transparent-shadow approximation: preserve the source connection,
// reserve interface reflection, and absorb over the actual straight chord.
// Candidate-walk edge deduplication runs in the caller's ray-query loop.
public RasterShadowVisibility shadow_candidate_transmittance<P:IProgram,G:IHitGeometry,let Initial:bool=false,V:IVariant=Unspecialized>(G g,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,RayIntersection hit,float3x4 inverse,RayDesc ray,float distance,float2 pixel,uint sample_index) {
    let beyond=distance>ray.TMax;
    let curve = hit.barycentrics.x == -2.;
    if (!curve && !Initial && !beyond && (material_records[objects[hit.instance_custom_data].material_index].tag.z & REG_FLAG_RASTER_OPAQUE_BLOCKER)!=0u) {
        return RasterShadowVisibility(float3(0.));
    }
    var opacity=curve ? 1. : candidate_coverage<P,G>(g,words,hit,inverse,ray.Direction,pixel);
    if (opacity<=0.) {return RasterShadowVisibility(float3(1.));}
    let world=ray.Origin+ray.Direction*distance;
    let spatial=pixel_hash(asuint(world.x)^asuint(world.y)^asuint(world.z)^hit.instance_custom_data^hit.primitive_index);
    let u=float(screen_ray_hash(uint2(spatial,hit.instance_custom_data),sample_index,REG_SAMPLING_STREAM_SHADOW_ALPHA)>>8u)*(256.*REG_RADICAL_INVERSE_SCALE);
    HitSurface h;
#ifdef VORK_NATIVE_CURVES
    if (curve) {
        DielectricHit boundary={};
        boundary.t=distance;boundary.object=hit.instance_custom_data;boundary.instance=hit.instance_index;
        boundary.primitive=hit.primitive_index;boundary.world_to_object=inverse;boundary.gaussian_point=world;
        boundary.barycentrics=hit.barycentrics;
        h=dielectric_surface<V,P,G>(g,boundary,ray.Direction,pixel,Lobe(select(P.lobes,LOBE_PICK,0u),u));
        if(h.s.discarded) return RasterShadowVisibility(float3(1.));
        opacity=saturate(h.s.closure.geometry_opacity);
    } else
#endif
    h=hit_surface<Unspecialized,P,G>(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,inverse,hit.barycentrics,ray.Direction,pixel,Lobe(select(P.lobes,LOBE_PICK,0u),u));
    let c=h.s.closure;
    if(Initial && (h.entering || h.s.is_hair || !shadow_absorbing_solid(c))) {return RasterShadowVisibility(float3(1.));}
    if (h.s.is_hair) {return RasterShadowVisibility(float3(beyond ? 1. : 1.-opacity));}
    if (c.geometry_thin_walled) {
        if (beyond) {return RasterShadowVisibility(float3(1.));}
        let transmitted=transport_shadow_transmittance<V>(c,-ray.Direction,h.s.geometric,h.face,shadow_sheet_sample(ray,distance,hit.instance_custom_data,hit.primitive_index,sample_index))*h.s.weight;
        return sheet_shadow_visibility(c,opacity,transmitted);
    }
    if (c.transmission_weight<=0.) {return RasterShadowVisibility(float3(beyond ? 1. : 1.-opacity));}
    // Both sides use the exterior angle: this reciprocal approximation does
    // not apply total internal reflection to an intentionally unbent ray.
    var transmission=beyond ? float3(1.) : transport_shadow_transmittance<V>(c,-ray.Direction,h.s.geometric,h.face,shadow_sheet_sample(ray,distance,hit.instance_custom_data,hit.primitive_index,sample_index))*h.s.weight;
    // The containment plan includes every triangle or curve that could absorb.
#ifndef VORK_NO_SHADOW_CONTAINMENT
    if (c.transmission_depth>0. && any(c.transmission_color<float3(1.))) {
        // A receiver initially inside this solid has one owner independent of
        // endpoint rounding: the nearest outward boundary found by occupancy.
        if(Initial) {
            transmission*=shadow_initial_attenuation(c,ray,distance);
            return RasterShadowVisibility((1.-opacity)+opacity*transmission);
        }
        RayDesc chord=ray;
        if(!h.entering) {chord.Origin=world;chord.Direction=-ray.Direction;chord.TMin=0.;chord.TMax=distance;}
        // Entry discovery keeps the finite walk's complete parameterization,
        // including TMin. Changing it can round an exit on the emitter to the
        // other side and make entry and exit both claim absorption.
        // Material draws are not solid identities. Pair every interval with
        // the same owning mesh used by initial occupancy.
        let table=g.word(REG_RAY_SHADOW_TABLE_WORD);
        let identities=table==0xffffffffu ? 0u : g.word(table+2u);
        let solid=table==0xffffffffu ? 0xffffffffu : g.word(identities+hit.instance_index);
        SurfaceQuery query;
        if(curve && h.entering) chord.TMin=asfloat(asuint(distance)+1u);
        query.TraceRayInline(scene,RAY_FLAG_FORCE_NON_OPAQUE,REG_RAY_SHADOW,chord);
        var exit_distance=REG_FP32_MAX;
        var pending=curve_crossing_state();
        RayIntersection other;
        let crossing_limit=ray_query_crossing_allowance();
        var progress=ray_query_progress(crossing_limit);
        for(uint trips=0u;pending.pending>=0. || query.Proceed();trips++) {
            if(ray_query_exhausted(trips,crossing_limit,REG_LOOP_SITE_SHADOW_CHORD,progress)) return RasterShadowVisibility(float3(0.));
            ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
            let instance=query.CandidateInstanceIndex();
            if(solid==0xffffffffu ? instance!=hit.instance_index : g.word(identities+instance)!=solid) continue;
            float t;
            if(!next_surface_crossing(g,query,chord,pending,other,t) || t<=(h.entering ? distance : 0.)) continue;
            bool front;
#ifdef VORK_NATIVE_CURVES
            if(other.barycentrics.x==-2.) {
                let transform=query.CandidateWorldToObject3x4();
                float2 weights;
                let plane=curve_surface_plane<G>(g,instance,other.instance_custom_data,other.primitive_index,other.barycentrics.y,
                    mul(transform,float4(chord.Origin+t*chord.Direction,1.)),chord.Direction,transform,weights);
                front=dot(hit_face(plane),chord.Direction)<0.;
            } else
#endif
            {
                front=query.CandidateTriangleFrontFace();
                // Only the nearest boundary matters. Committing it shortens the
                // traversal, so the chord stops at this solid instead of
                // visiting every primitive out to the light; nearer candidates
                // are still delivered, so the minimum is unchanged.
                if(!front && t<exit_distance) query.CommitNonOpaqueTriangleHit();
            }
            if(!front) exit_distance=min(exit_distance,t);
        }
        let found=exit_distance<REG_FP32_MAX;
        // Initial intervals (including their exit interface coverage) belong
        // wholly to occupancy, even when that exit lies on the finite endpoint.
        if(!h.entering && !found) {return RasterShadowVisibility(float3(1.));}
        let thickness=h.entering ? (found ? 0. : max(ray.TMax-distance,0.)) : exit_distance;
        transmission*=transmission_attenuation(c.transmission_color,c.transmission_depth,thickness);
    }
#endif
    return RasterShadowVisibility((1.-opacity)+opacity*transmission);
}


import implicit_scene;
#ifdef VORK_FIELD_OUTLINE
[noinline]
#endif
public RasterShadowVisibility field_shadow_transmittance<P:IProgram,G:IHitGeometry,V:IVariant=Unspecialized>(G g,StructuredBuffer<uint> words,RayDesc ray,uint groups,bool all_casters,uint sample_index) {
#ifdef VORK_NO_IMPLICIT
    return RasterShadowVisibility(float3(1.));
#else
    let fields=ray_fields(words);var result=RasterShadowVisibility(float3(1.));
    let origin=ray.Origin+ray.Direction*ray.TMin;
    for(uint i=0u;i<fields.y;i++) {
        let at=fields.x+i*3u;let object=g.word(at+1u);let descriptor=g.word(at+2u);
        if((objects[object].metadata.y&REG_RAY_SHADOW)==0u || collapsed_endpoint(objects[object].model)
            || (!all_casters && !links_intersect(objects[object].metadata.x,groups))) continue;
        let inverse=(float3x4)object_normal(object);
        let maximum=local_bounds_hold(inverse,float3(-1.),float3(1.),origin) ? REG_FP32_MAX : ray.TMax;
        var root=field_intersection<G>(g,descriptor,object,ray.Origin,ray.Direction,ray.TMin,maximum);
        var previous=ray.TMin;
        let limit=field_root_limit(g,descriptor);
        for(uint crossing=0u;root.found;crossing++) {
            if(loop_exhausted(crossing,limit,REG_LOOP_SITE_SHADOW_FIELD)) return RasterShadowVisibility(float3(0.));
            let distance=root.t;
            let beyond=distance>ray.TMax;
            if(beyond && dot(ray.Direction,root.normal)<=0.) break;
            let h=field_surface<Unspecialized,P>(object,root,ray.Direction,float2(0.),Lobe(0u,0.));
            let c=h.s.closure;let opacity=h.s.discarded ? 0. : c.geometry_opacity*objects[object].opacity.x;
            let absorbing=shadow_absorbing_solid(c);
            if(beyond && !absorbing) break;
            var transmission=float3(0.);
            if(c.geometry_thin_walled || c.transmission_weight>0.) {
                transmission=beyond ? float3(1.) : transport_shadow_transmittance<V>(c,-ray.Direction,h.s.geometric,h.face,shadow_sheet_sample(ray,distance,object,descriptor,sample_index))*h.s.weight;
            }
            if(absorbing && !h.entering) {
                transmission*=transmission_attenuation(c.transmission_color,c.transmission_depth,max(min(distance,ray.TMax)-previous,0.));
            }
            let incoming=result;
            let visibility=c.geometry_thin_walled
                ? sheet_shadow_visibility(c,opacity,transmission)
                : RasterShadowVisibility(1.-opacity+opacity*transmission);
            result.attenuate(visibility);
            if(!any(result.diffuse>float3(0.))) return RasterShadowVisibility(float3(0.));
            if(beyond) break;
            let minimum=distance+REG_FP32_GAMMA7*max(1.,abs(distance));
            root.found=false;
            if(minimum<ray.TMax) root=field_intersection<G>(g,descriptor,object,ray.Origin,ray.Direction,minimum,ray.TMax);
            // A closed chord is charged at its exit. An open final chord
            // extends from this entry to the finite or distant light.
            if(absorbing && h.entering && !root.found) {
                transmission*=transmission_attenuation(c.transmission_color,c.transmission_depth,max(ray.TMax-distance,0.));
                result=incoming;
                result.attenuate(RasterShadowVisibility((1.-opacity)+opacity*transmission));
            }
            previous=distance;
        }
    }
    return result;
#endif
}

// The same conservative overlap proof as camera occupancy sizes per-ray
// records. This is scene-derived storage, never a crossing budget.
#ifndef VORK_SHADOW_CAPACITY
#define VORK_SHADOW_CAPACITY 1
#endif
bool shadow_bounds_hold<G:IHitGeometry>(G g,uint solid,uint bounds,float3 origin) {
    let at=bounds+solid*REG_PATH_SOLID_WORDS;
    let inverse=(float3x4)object_normal(g.word(at+6u));
    let lo=asfloat(uint3(g.word(at),g.word(at+1u),g.word(at+2u)));
    let hi=asfloat(uint3(g.word(at+3u),g.word(at+4u),g.word(at+5u)));
    return local_bounds_hold(inverse,lo,hi,origin);
}

// Discover domains through placement-refitted bounds, then resolve all their
// nearest boundaries in ONE shared-AS traversal. Distant solids cost no linear
// discovery scan; overlapping/unbounded domains never repeat the shared walk.
public float3 shadow_contained_transmittance<P:IProgram,G:IHitGeometry,V:IVariant=Unspecialized>(G g,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,RayDesc ray,bool all_casters,uint groups,float2 pixel,uint sample_index) {
#ifdef VORK_NO_SHADOW_CONTAINMENT
    return float3(1.);
#else
    let table=g.word(REG_RAY_SHADOW_TABLE_WORD);
    if(table==0xffffffffu || VORK_SHADOW_CAPACITY==0) {return float3(1.);}
    let unbounded=g.word(table);let bounds=g.word(table+1u);let identities=g.word(table+2u);
    let buffer=g.word(table+3u);let end=g.word(table+4u)*REG_SHADOW_BOUND_NODE_WORDS;
    let visit_limit=g.word(table+5u);
    uint visits=0u;
    var node=0u;var unknown=0u;
    var result=float3(1.);
#ifdef VORK_BATCH_SHADOW_DOMAINS
    // Continue the bounds traversal at the first unprocessed node. Each batch
    // resolves the nearest exit for its own domains in one shared-AS traversal.
    for(uint batches=0u;unknown<unbounded || node<end;batches++) {
        if(loop_exhausted(batches,visit_limit,REG_LOOP_SITE_SHADOW_BATCH)) return float3(0.);
#endif
    uint selected[VORK_SHADOW_CAPACITY>0 ? VORK_SHADOW_CAPACITY : 1];
    float nearest[VORK_SHADOW_CAPACITY>0 ? VORK_SHADOW_CAPACITY : 1];
    RayIntersection hits[VORK_SHADOW_CAPACITY>0 ? VORK_SHADOW_CAPACITY : 1];
    float3x4 inverses[VORK_SHADOW_CAPACITY>0 ? VORK_SHADOW_CAPACITY : 1];
    var count=0u;var maximum=0.;
    for(;unknown<unbounded || node<end;visits++) {
#ifdef VORK_BATCH_SHADOW_DOMAINS
        if(count==VORK_SHADOW_CAPACITY) break;
#endif
        if(loop_exhausted(visits,visit_limit,REG_LOOP_SITE_SHADOW_DOMAIN)) return float3(0.);
        uint solid;var extent=REG_FP32_MAX;
        if(unknown<unbounded) {
            solid=g.word(table+REG_RAY_SHADOW_TABLE_HEADER_WORDS+unknown++);
        } else {
            let lo=asfloat(uint3(g.load(buffer,node),g.load(buffer,node+1u),g.load(buffer,node+2u)));
            let hi=asfloat(uint3(g.load(buffer,node+4u),g.load(buffer,node+5u),g.load(buffer,node+6u)));
            let escape=g.load(buffer,node+3u);
            if((escape<=node || escape>end || escape%REG_SHADOW_BOUND_NODE_WORDS!=0u)
                && loop_exhausted(visit_limit,visit_limit,REG_LOOP_SITE_SHADOW_DOMAIN)) return float3(0.);
            if(any(ray.Origin<lo) || any(ray.Origin>hi)) {node=escape;continue;}
            solid=g.load(buffer,node+7u);
            if(solid==0xffffffffu) {node+=REG_SHADOW_BOUND_NODE_WORDS;continue;}
            node=escape;
            for(uint axis=0u;axis<3u;axis++) {
                let d=ray.Direction[axis];if(d==0.) {continue;}
                let boundary=d>0. ? hi[axis] : lo[axis];
                let t=(boundary-ray.Origin[axis])/d;
                let error=REG_FP32_GAMMA7*(abs(boundary)+abs(ray.Origin[axis]))/abs(d);
                extent=min(extent,t*(1.+REG_FP32_GAMMA7)+error);
            }
        }
        if(!shadow_bounds_hold<G>(g,solid,bounds,ray.Origin)) {continue;}
        // A violated host overlap proof is a render error, never a silent
        // crossing cutoff or an out-of-bounds local-memory write.
        if(count>=VORK_SHADOW_CAPACITY) {
            InterlockedMax(shader_errors[0],REG_PATH_BOUNDARY_OVERFLOW);
            InterlockedMin(shader_errors[1],g.word(bounds+solid*REG_PATH_SOLID_WORDS+6u));
            return float3(0.);
        }
        selected[count]=solid;nearest[count]=REG_FP32_MAX;count++;
        maximum=max(maximum,extent);
    }
    if(count==0u) {return result;}
    RayDesc occupancy=ray;occupancy.TMin=0.;occupancy.TMax=maximum;
    SurfaceQuery query;
    query.TraceRayInline(scene,RAY_FLAG_FORCE_NON_OPAQUE,REG_RAY_SHADOW_SOLID,occupancy);
    let candidate_limit=ray_query_candidate_allowance();
    var progress=ray_query_progress(candidate_limit);
    for(uint trips=0u;query.Proceed();trips++) {
        if(ray_query_exhausted(trips,candidate_limit,REG_LOOP_SITE_SHADOW_CONTAINMENT,progress)) return float3(0.);
        ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
        let identity=g.word(identities+query.CandidateInstanceIndex());
        var slot=0u;while(slot<count && selected[slot]!=identity) {slot++;}
        if(slot==count || (!all_casters && !links_intersect(objects[query.CandidateInstanceID()].metadata.x,groups))) continue;
        RayIntersection candidate;
        float t;
        if(!decode_surface_candidate(g,query,occupancy,candidate,t) || t>=nearest[slot]) continue;
        nearest[slot]=t;
        hits[slot]=candidate;
        inverses[slot]=query.CandidateWorldToObject3x4();
    }
    for(uint slot=0u;slot<count;slot++) {
        if(nearest[slot]==REG_FP32_MAX) {continue;}
        result*=shadow_candidate_transmittance<P,G,true,V>(g,scene,words,hits[slot],inverses[slot],ray,nearest[slot],pixel,sample_index).diffuse;
        if(!any(result>float3(0.))) {return float3(0.);}
    }
#ifdef VORK_BATCH_SHADOW_DOMAINS
    }
#endif
    return result;
#endif
}
