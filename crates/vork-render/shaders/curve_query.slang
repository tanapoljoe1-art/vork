// Metal's cubic curve parameter is available only with the curve_data query
// tag. Vork's triangle-only stages retain Slang's ordinary RayQuery.
__target_intrinsic(metal, VorkCurveQuery)
public struct MetalCurveQuery {
    [mutating]
    public void trace(RaytracingAccelerationStructure scene, uint flags, uint mask, RayDesc ray) {
        __requirePrelude(R"(
            using VorkCurveQuery = raytracing::intersection_query<
                raytracing::instancing, raytracing::triangle_data, raytracing::curve_data>;
            inline void vork_trace_curves(thread VorkCurveQuery& query,
                    raytracing::instance_acceleration_structure scene, uint flags, uint mask,
                    float3 origin, float3 direction, float lo, float hi) {
                raytracing::intersection_params p;
                p.assume_geometry_type(raytracing::geometry_type::all);
                p.assume_curve_basis(raytracing::curve_basis::bezier);
                p.assume_curve_type(raytracing::curve_type::flat);
                p.assume_curve_control_point_count(4);
                if (flags & 1u) p.force_opacity(raytracing::forced_opacity::opaque);
                if (flags & 2u) p.force_opacity(raytracing::forced_opacity::non_opaque);
                if (flags & 4u) p.accept_any_intersection(true);
                if (flags & 16u) p.set_triangle_cull_mode(raytracing::triangle_cull_mode::back);
                if (flags & 32u) p.set_triangle_cull_mode(raytracing::triangle_cull_mode::front);
                if (flags & 64u) p.set_opacity_cull_mode(raytracing::opacity_cull_mode::opaque);
                if (flags & 128u) p.set_opacity_cull_mode(raytracing::opacity_cull_mode::non_opaque);
                if (flags & 256u) p.set_geometry_cull_mode(raytracing::geometry_cull_mode::triangle);
                if (flags & 512u) p.set_geometry_cull_mode(raytracing::geometry_cull_mode::bounding_box);
                query.reset(raytracing::ray(origin, direction, lo, hi), scene, mask, p);
            }
        )");
        start(scene,flags,mask,ray.Origin,ray.Direction,ray.TMin,ray.TMax);
    }
    [mutating] void start(RaytracingAccelerationStructure scene,uint flags,uint mask,
                          float3 origin,float3 direction,float lo,float hi) {
        __intrinsic_asm "vork_trace_curves(*$0,$1,$2,$3,$4,$5,$6,$7)";
    }
    [mutating] public bool proceed() { __intrinsic_asm "$0->next()"; }
    [mutating] public bool candidate_curve() { __intrinsic_asm "($0->get_candidate_intersection_type()==raytracing::intersection_type::curve)"; }
    [mutating] public bool committed_curve() { __intrinsic_asm "($0->get_committed_intersection_type()==raytracing::intersection_type::curve)"; }
    [mutating] public bool hit() { __intrinsic_asm "($0->get_committed_intersection_type()!=raytracing::intersection_type::none)"; }
    [mutating] public float distance() { __intrinsic_asm "$0->get_committed_distance()"; }
    [mutating] public float parameter() { __intrinsic_asm "$0->get_committed_curve_parameter()"; }
    [mutating] public float2 triangle_coordinates() { __intrinsic_asm "$0->get_committed_triangle_barycentric_coord()"; }
    [mutating] public uint primitive() { __intrinsic_asm "$0->get_committed_primitive_id()"; }
    [mutating] public uint object() { __intrinsic_asm "$0->get_committed_user_instance_id()"; }
    [mutating] public uint instance() { __intrinsic_asm "$0->get_committed_instance_id()"; }
    [mutating] public float3x4 inverse_transform() { __intrinsic_asm "transpose($0->get_committed_world_to_object_transform())"; }
    [mutating] public uint candidate_primitive() { __intrinsic_asm "$0->get_candidate_primitive_id()"; }
    [mutating] public uint candidate_instance() { __intrinsic_asm "$0->get_candidate_instance_id()"; }
    [mutating] public float candidate_parameter() { __intrinsic_asm "$0->get_candidate_curve_parameter()"; }
    [mutating] public void commit_curve() { __intrinsic_asm "$0->commit_curve_intersection()"; }

    [mutating] public void TraceRayInline(RaytracingAccelerationStructure scene,uint flags,uint mask,RayDesc ray) {
        trace(scene,flags,mask,ray);
    }
    [mutating] public bool Proceed() { return proceed(); }
    [mutating] public uint CandidateType() {
        __intrinsic_asm "uint($0->get_candidate_intersection_type()!=raytracing::intersection_type::triangle)";
    }
    [mutating] public uint CommittedStatus() {
        __intrinsic_asm "($0->get_committed_intersection_type()==raytracing::intersection_type::none ? 0u : ($0->get_committed_intersection_type()==raytracing::intersection_type::triangle ? 1u : 2u))";
    }
    [mutating] public float CommittedRayT() { return distance(); }
    [mutating] public uint CommittedInstanceIndex() { return instance(); }
    [mutating] public uint CommittedInstanceID() { return object(); }
    [mutating] public uint CommittedPrimitiveIndex() { return primitive(); }
    [mutating] public float3x4 CommittedWorldToObject3x4() { return inverse_transform(); }
    [mutating] public float2 CommittedTriangleBarycentrics() { return triangle_coordinates(); }
    [mutating] public uint CandidateInstanceIndex() { return candidate_instance(); }
    [mutating] public uint CandidatePrimitiveIndex() { return candidate_primitive(); }
    [mutating] public uint CandidateInstanceID() { __intrinsic_asm "$0->get_candidate_user_instance_id()"; }
    [mutating] public float2 CandidateTriangleBarycentrics() { __intrinsic_asm "$0->get_candidate_triangle_barycentric_coord()"; }
    [mutating] public bool CandidateTriangleFrontFace() { __intrinsic_asm "$0->is_candidate_triangle_front_facing()"; }
    [mutating] public float3x4 CandidateWorldToObject3x4() { __intrinsic_asm "transpose($0->get_candidate_world_to_object_transform())"; }
    [mutating] public float3 CandidateObjectRayOrigin() { __intrinsic_asm "$0->get_candidate_ray_origin()"; }
    [mutating] public float3 CandidateObjectRayDirection() { __intrinsic_asm "$0->get_candidate_ray_direction()"; }
    [mutating] public void CommitNonOpaqueTriangleHit() { __intrinsic_asm "$0->commit_triangle_intersection()"; }
    [mutating] public void CommitProceduralPrimitiveHit(float t) { __intrinsic_asm "$0->commit_bounding_box_intersection($1)"; }
    [mutating] public float CandidateTriangleRayT() { __intrinsic_asm "$0->get_candidate_triangle_distance()"; }
}
