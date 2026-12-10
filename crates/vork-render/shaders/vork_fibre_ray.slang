import loop_bound;
import curve_candidate;
#ifdef VORK_NATIVE_CURVES
import dielectric_scene;
#endif
import vork_visibility;
import hit_geometry;
import light_connection;
// Physical-fibre receiver visibility. Resolve the closest linked boundary before
// evaluating its closure, then resume after a transmitting boundary. Material
// evaluation runs after candidate traversal.
import vork_constants;
import frame;
import vork_prelude;
import vork_ray_alpha;
import surface;
import variant;
import hit;
import hair_lighting;
import shadow_coverage;

RasterShadowVisibility shadow_fibre_candidate<P:IProgram,G:IHitGeometry,V:IVariant=Unspecialized>(G geometry,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,RayIntersection hit,float3x4 inverse,RayDesc ray,float distance,float2 footprint,uint sample_index) {
    let direction=ray.Direction;
    HitSurface surface;
#ifdef VORK_NATIVE_CURVES
    if (hit.barycentrics.x==-2.) {
        DielectricHit boundary={};
        boundary.object=hit.instance_custom_data;boundary.instance=hit.instance_index;boundary.primitive=hit.primitive_index;
        boundary.barycentrics=hit.barycentrics;boundary.gaussian_point=ray.Origin+distance*direction;boundary.world_to_object=inverse;
        surface=dielectric_surface<V,P,G>(geometry,boundary,direction,footprint,Lobe(0u,0.));
        if(surface.s.discarded) return RasterShadowVisibility(float3(1.));
    } else
#endif
    surface=hit_surface<Unspecialized,P,G>(geometry,hit.instance_index,hit.primitive_index,hit.instance_custom_data,inverse,hit.barycentrics,direction,footprint);
    if (surface.s.is_hair) {
        if (distance>ray.TMax) {return RasterShadowVisibility(float3(1.));}
        return RasterShadowVisibility(surface.entering ? strand_forward_at(surface.s.hair0,surface.s.hair1,surface.s.strand,surface.s.geometric,-direction) : float3(1.));
    }
    return shadow_candidate_transmittance<P,G,false,V>(geometry,scene,words,hit,inverse,ray,distance,footprint,sample_index);
}

public RasterShadowVisibility fibre_ray_visibility<P:IProgram,G:IHitGeometry,V:IVariant=Unspecialized>(G geometry,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,RayDesc ray,bool all_casters,uint groups,float2 footprint,uint sample_index,uint sample_count) {
    var transmission=RasterShadowVisibility(float3(1.));
    // Every transmitting hit consumes at least one nonnegative float t.
    // Include a hit at the upper endpoint; the final miss consumes no trip.
    let distances=asuint(max(ray.TMax,0.))-min(asuint(max(ray.TMax,0.)),asuint(max(ray.TMin,0.)));
    let limit=1u+min(distances,REG_RAY_QUERY_CROSSING_ALLOWANCE-1u);
    for(uint crossings=0u;;crossings++) {
        RayIntersection hit;
        float3x4 inverse;
        float distance;
        {
            SurfaceQuery query;
            query.TraceRayInline(scene,RAY_FLAG_FORCE_NON_OPAQUE,REG_RAY_SHADOW,ray);
            let g=geometry;
            var best=ray.TMax;
            var curve_hit=RayIntersection(0u,0u,0u,float2(0.));
            var curves=curve_crossing_state();
            for(uint trips=0u;query.Proceed();trips++) {
                if(loop_exhausted(trips,REG_RAY_QUERY_CANDIDATE_ALLOWANCE,REG_LOOP_SITE_FIBRE_CANDIDATE)) return RasterShadowVisibility(float3(0.));
                if (!all_casters && !links_intersect(objects[query.CandidateInstanceID()].metadata.x,groups)) continue;
                if (query.CandidateType()==CANDIDATE_NON_OPAQUE_TRIANGLE) {
                    query.CommitNonOpaqueTriangleHit();
                    continue;
                }
#ifdef VORK_NATIVE_CURVES
                RayIntersection candidate;
                float candidate_distance;
                if (!decode_surface_candidate(g,query,ray,candidate,candidate_distance)) continue;
                if (candidate_distance < best) {
                    curve_hit=candidate;
                    best=candidate_distance;
                    commit_procedural_candidate(query,candidate.primitive_index,candidate.barycentrics.y,candidate_distance,curves);
                }
#endif
            }
            if (query.CommittedStatus()==COMMITTED_NOTHING) return transmission;
            if(loop_exhausted(crossings,limit,REG_LOOP_SITE_FIBRE_RETRACE)) return RasterShadowVisibility(float3(0.));
            if (query.CommittedStatus()==COMMITTED_TRIANGLE_HIT)
                hit=RayIntersection(query.CommittedInstanceIndex(),query.CommittedInstanceID(),query.CommittedPrimitiveIndex(),query.CommittedTriangleBarycentrics());
            else hit=curve_hit;
            inverse=query.CommittedWorldToObject3x4();
            distance=query.CommittedRayT();
        }
        transmission.attenuate(shadow_fibre_candidate<P,G,V>(geometry,scene,words,hit,inverse,ray,distance,footprint,sample_index));
        if (all(transmission.diffuse==float3(0.))) {return transmission;}
        // Ray t is nonnegative. The next representable value makes strict
        // progress without a world-space epsilon or skipping another boundary.
        ray.TMin=asfloat(asuint(distance)+1u);
        if (ray.TMin>=ray.TMax) {return transmission;}
    }
}
