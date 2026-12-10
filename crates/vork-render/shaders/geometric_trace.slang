// Closest geometric boundary; no material or coverage callbacks.
__exported import program_trace;
import hit;
import curve_candidate;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
import point_sphere;
import point_disc;
#ifdef VORK_COMPUTE_TRACE_TABLES
import compute_trace_tables;
#else
import material;
#endif
import frame;
import vork_constants;
import loop_bound;
import output_diagnostics;
TraceHit geometric_trace<G:IHitGeometry>(G g,RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    TraceHit h={};h.distance=-1.;h.object_id=0xffffffffu;h.instance_index=0xffffffffu;h.primitive_id=0xffffffffu;
    let scale=max(abs(direction.x),max(abs(direction.y),abs(direction.z)));
    let magnitude=length(direction/scale);
    if((mask&255u)==0u || !all(isfinite(origin)) || !all(isfinite(direction)) || !(scale>0.) || !isfinite(magnitude) || !isfinite(minimum) || !isfinite(maximum) || minimum<0. || maximum<minimum) {return h;}
    let axis=(direction/scale)/magnitude;
    add_counter64(shader_errors,REG_TRACE_RAYS_WORD,1u);
    RayDesc ray;ray.Origin=origin;ray.Direction=axis;ray.TMin=minimum;ray.TMax=maximum;
    SurfaceQuery query;
#ifdef VORK_NATIVE_CURVES
    var curves=curve_crossing_state();
#endif
#ifdef VORK_COMPUTE_HIDDEN_COLLIDERS
    let ray_flags=RAY_FLAG_FORCE_NON_OPAQUE;
#else
    let ray_flags=object==0xffffffffu ? RAY_FLAG_FORCE_OPAQUE : RAY_FLAG_FORCE_NON_OPAQUE;
#endif
    query.TraceRayInline(scene,ray_flags,mask&255u,ray);
    let candidates_allowed=ray_query_candidate_allowance();
    var progress=ray_query_progress(candidates_allowed);
    for(uint candidates=0u;query.Proceed();candidates++) {
        if(ray_query_exhausted(candidates,candidates_allowed,REG_LOOP_SITE_GEOMETRIC_TRACE,progress)) return h;
        ray_query_observe(progress,candidates,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
#ifdef VORK_COMPUTE_HIDDEN_COLLIDERS
        if((objects[query.CandidateInstanceID()].metadata.y&255u)==0u && (mask&0x100u)==0u) continue;
#endif
        if(object!=0xffffffffu && uint(objects[query.CandidateInstanceID()].opacity.y)!=object) continue;
        if(query.CandidateType()==CANDIDATE_NON_OPAQUE_TRIANGLE) {
            query.CommitNonOpaqueTriangleHit();
        } else if(query.CandidateType()==CANDIDATE_PROCEDURAL_PRIMITIVE) {
#ifdef VORK_NATIVE_CURVES
            uint curve_record;
            if(curve_geometry_record<G>(g,query.CandidateInstanceIndex(),curve_record)) {
                commit_nearest_curve(g,curve_record,query,ray,curves);
                continue;
            }
#endif
            let maximum_t=query.CommittedStatus()!=COMMITTED_NOTHING ? query.CommittedRayT() : maximum;
            let record=instance_hit_record<G>(g,query.CandidateInstanceIndex());
            let kind=hit_geometry_kind<G>(g,record);
            if(!point_surface_kind(kind)) continue;
            let pose=point_pose<G>(g,record,query.CandidatePrimitiveIndex());
            float t;
            let found=kind==REG_HIT_KIND_DISC
                ? point_disc_hit(pose.xyz,pose.w,point_disc_normal<G>(g,record,query.CandidatePrimitiveIndex()),
                    query.CandidateObjectRayOrigin(),query.CandidateObjectRayDirection(),minimum,maximum_t,t)
                : intersect_point_sphere(pose.xyz,pose.w,
                    query.CandidateObjectRayOrigin(),query.CandidateObjectRayDirection(),minimum,maximum_t,t);
            if(found) query.CommitProceduralPrimitiveHit(t);
        }
    }
    if(query.CommittedStatus()==COMMITTED_NOTHING) return h;
    h.hit=true;h.distance=query.CommittedRayT();h.position=origin+axis*h.distance;
    h.object_id=query.CommittedInstanceID();h.instance_index=query.CommittedInstanceIndex();h.primitive_id=query.CommittedPrimitiveIndex();
    uint primitive_offset;
#ifdef VORK_NATIVE_CURVES
    uint curve_record;
    if(query.CommittedStatus()==COMMITTED_PROCEDURAL_PRIMITIVE_HIT && curve_geometry_record<G>(g,h.instance_index,curve_record)) {
        float2 uv,curve_bary;
        committed_curve_hit(query,curves,h.primitive_id,curve_bary);
        let inverse=query.CommittedWorldToObject3x4();
        let triangle=curve_surface_plane<G>(g,h.instance_index,h.object_id,h.primitive_id,curve_bary.y,mul(inverse,float4(h.position,1.)),axis,inverse,uv);
        h.barycentrics=float3(1.-uv.x-uv.y,uv);
        h.geometric_normal=hit_face(triangle);
        let varying=hit_varying(triangle,h.barycentrics);
        h.shading_normal=dot(varying.NORMAL,varying.NORMAL)>0. ? normalize(varying.NORMAL) : h.geometric_normal;
        h.uv=varying.TEXCOORD_0;
        primitive_offset=triangle.primitive_offset;
    } else
#endif
    if(query.CommittedStatus()==COMMITTED_PROCEDURAL_PRIMITIVE_HIT) {
        let record=g.word(h.instance_index*REG_RAY_SLOT_WORDS+2u);
        let pose=point_pose<G>(g,record,h.primitive_id);
        let inverse=query.CommittedWorldToObject3x4();
        let offset=mul(inverse,float4(h.position,1.))-pose.xyz;
        if(hit_geometry_kind<G>(g,record)==REG_HIT_KIND_DISC) {
            // The disc's front, whichever side the ray met.
            let normal=point_disc_normal<G>(g,record,h.primitive_id);
            float3 u,v;
            point_disc_frame(normal,u,v);
            h.geometric_normal=normalize(mul(normal,(float3x3)inverse));
            h.uv=point_disc_uv(point_disc_local(offset,pose.w,u,v));
        } else {
            let normal=normalize(offset);
            h.geometric_normal=normalize(mul(normal,(float3x3)inverse));
            h.uv=point_sphere_uv(normal);
        }
        h.shading_normal=h.geometric_normal;
        h.barycentrics=float3(1.,0.,0.);
        primitive_offset=g.word(record+10u);
    } else {
        let uv=query.CommittedTriangleBarycentrics();h.barycentrics=finite_barycentrics(uv);
        let triangle=hit_triangle<G>(g,h.instance_index,h.primitive_id,h.object_id,query.CommittedWorldToObject3x4());
        h.geometric_normal=hit_face(triangle);
        let varying=hit_varying(triangle,h.barycentrics);
        h.shading_normal=dot(varying.NORMAL,varying.NORMAL)>0. ? normalize(varying.NORMAL) : h.geometric_normal;
        h.uv=varying.TEXCOORD_0;
        primitive_offset=triangle.primitive_offset;
    }
    h.front_facing=dot(axis,h.geometric_normal)<0.;
    let record=objects[h.object_id];h.object_id=uint(record.opacity.y);
    h.instance_index=record.padding.y;
    let primitive=h.primitive_id+primitive_offset;
    h.primitive_id=authored_primitive_id(record,primitive,primitive,material_words);
    return h;
}
