import loop_bound;
#ifndef VORK_ATTRIBUTES
#define VORK_ATTRIBUTES 0
#endif
// Geometry reconstruction shared by native cubic and round-cone hits. Local
// parameter zero and one refer to the source keys on every backend.
import hit_geometry;
import stream;
import curve_intersection;
import vork_constants;

public bool curve_geometry_record<G:IHitGeometry>(G g,uint instance,out uint record) {
    record=g.word(instance * REG_RAY_SLOT_WORDS + 2u);
    return hit_geometry_kind<G>(g,record)==REG_HIT_KIND_CURVE;
}

public struct CurveSpan {
    public float4 a, b, c, d;
    public uint key, strand, left;
    public float inverse_count;
};
public CurveSpan curve_span<G:IHitGeometry>(G g, uint record, uint primitive) {
    let buffer = g.word(record+REG_HIT_CURVE_CONTROLS);
    let map = g.word(record+REG_HIT_CURVE_SPANS);
    let row = primitive * 5u;
    let first = g.load(map, row) * 4u;
    CurveSpan span;
    span.a = hit_vec4<G>(g, buffer, first);
    span.b = hit_vec4<G>(g, buffer, first + 4u);
    span.c = hit_vec4<G>(g, buffer, first + 8u);
    span.d = hit_vec4<G>(g, buffer, first + 12u);
    span.key = g.load(map, row + 1u);
    span.strand = g.load(map, row + 2u);
    span.left = g.load(map, row + 3u);
    span.inverse_count = asfloat(g.load(map, row + 4u));
    return span;
}

public float4 curve_center(CurveSpan span, float t, out float3 derivative) {
    let q = lerp(span.b, span.c, t);
    let u = lerp(lerp(span.a, span.b, t), q, t);
    let v = lerp(q, lerp(span.c, span.d, t), t);
    derivative = 3. * (v.xyz - u.xyz);
    return lerp(u, v, t);
}

float3 curve_side(float3 tangent) {
    let sign_z = tangent.z >= 0. ? 1. : -1.;
    let k = -1. / (sign_z + tangent.z);
    return float3(tangent.x * tangent.y * k, sign_z + tangent.y * tangent.y * k, -tangent.y);
}

// Minimal endpoint tangent fetch for root/tip caps without loading the whole span.
void curve_cap_tangents<G:IHitGeometry>(G g, uint record, uint span_id, uint caps, out float3 root, out float3 tip) {
    let buffer = g.word(record + REG_HIT_CURVE_CONTROLS);
    let first = g.load(g.word(record + REG_HIT_CURVE_SPANS), span_id * 5u) * 4u;
    root = float3(0.);
    tip = float3(0.);
    if ((caps & 1u) != 0u) {
        root = hit_vec4<G>(g, buffer, first + 4u).xyz - hit_vec4<G>(g, buffer, first).xyz;
    }
    if ((caps & 2u) != 0u) {
        tip = hit_vec4<G>(g, buffer, first + 8u).xyz - hit_vec4<G>(g, buffer, first + 12u).xyz;
    }
}

void load_cone_endpoints<G:IHitGeometry>(G g, uint buffer, uint primitive, out float4 start, out float4 end, out uint caps) {
    let row = 4u + primitive * 4u;
    start = hit_vec4<G>(g, buffer, row);
    end = hit_vec4<G>(g, buffer, row + 4u);
    let sw = asuint(start.w);
    let ew = asuint(end.w);
    caps = ((sw >> 31u) & 1u) | (((ew >> 31u) & 1u) << 1u);
    start.w = asfloat(sw & 0x7fffffffu);
    end.w = asfloat(ew & 0x7fffffffu);
}

public CurveCrossings curve_procedural_crossings<G:IHitGeometry>(G g, uint record, uint primitive,
        float3 origin, float3 direction, float minimum, float maximum, out uint span_id) {
    CurveSegmentHit miss = {maximum, 0.};
    CurveCrossings empty = {miss, miss};
    span_id = 0u;
    let buffer = g.word(record + REG_HIT_CURVE_CONES);
    float4 start, end;
    uint caps;
    load_cone_endpoints<G>(g, buffer, primitive, start, end, caps);
    CurveConeSetup setup;
    if (!curve_cone_setup(origin, direction, minimum, maximum, start, end, setup)) return empty;
    uint meta_row = 0u;
    float3 root = float3(0.);
    float3 tip = float3(0.);
    if (caps != 0u) {
        meta_row = g.load(buffer, 0u) + primitive * 2u;
        span_id = g.load(buffer, meta_row);
        curve_cap_tangents<G>(g, record, span_id, caps, root, tip);
    }
    var hit = curve_cone_crossings_prepared(setup, maximum, start, end, caps, root, tip);
    if (!(hit.first.distance < maximum)) return empty;
    if (meta_row == 0u) {
        meta_row = g.load(buffer, 0u) + primitive * 2u;
        span_id = g.load(buffer, meta_row);
    }
    let packed = g.load(buffer, meta_row + 1u);
    let count = float(packed & 0xfu);
    let step = float(packed >> 4u);
    let lo = step / count;
    let hi = (step + 1.) / count;
    hit.first.parameter = lerp(lo, hi, hit.first.parameter);
    hit.last.parameter = lerp(lo, hi, hit.last.parameter);
    return hit;
}

public bool curve_procedural_any_hit<G:IHitGeometry>(G g, uint record, uint primitive,
        float3 origin, float3 direction, float minimum, float maximum) {
    let buffer = g.word(record + REG_HIT_CURVE_CONES);
    float4 start, end;
    uint caps;
    load_cone_endpoints<G>(g, buffer, primitive, start, end, caps);
    CurveConeSetup setup;
    if (!curve_cone_setup(origin, direction, minimum, maximum, start, end, setup)) return false;
    float3 root = float3(0.);
    float3 tip = float3(0.);
    if (caps != 0u) {
        let meta_row = g.load(buffer, 0u) + primitive * 2u;
        let span_id = g.load(buffer, meta_row);
        curve_cap_tangents<G>(g, record, span_id, caps, root, tip);
    }
    return curve_cone_any_hit_prepared(setup, maximum, start, end, caps, root, tip);
}

// Reconstruct a local tangent plane at the exact hit. Longitudinal edges carry
// the two authored attribute rows, so texture footprints and material-bound
// attributes use the same interpolation as raster.
public HitTriangle curve_surface_plane<G:IHitGeometry>(G g, uint instance, uint object, uint span_id,
        float t, float3 local, float3 direction, float3x4 inverse, out float2 weights) {
    let record = g.word(instance * REG_RAY_SLOT_WORDS + 2u);
    let span = curve_span<G>(g, record, span_id);
    float3 derivative;
    let center = curve_center(span, t, derivative);
    let tangent = finite_unit_normal(derivative, finite_unit_normal(span.d.xyz - span.a.xyz, float3(0.,1.,0.)));
    // Orthonormal frame around the centreline for circumference UV.
    let side = curve_side(tangent);
    let binormal = cross(tangent, side);
    let offset = local - center.xyz;
#ifdef VORK_METAL_CURVES
    // Lift the signed distance across the ray-facing strip onto a semicircle.
    let incoming = -mul((float3x3)inverse, direction);
    let facing = finite_unit_normal(incoming - tangent * dot(tangent, incoming), side);
    let across = cross(tangent, facing);
    let width = clamp(dot(offset, across) / max(center.w, 1e-30), -1., 1.);
    let radial = facing * sqrt(max(0., 1. - width * width)) + across * width;
    let normal = radial;
#else
    let radial = finite_unit_normal(offset - tangent * dot(offset, tangent), side);
    let normal = finite_unit_normal(offset, radial);
#endif
    let angular = frac(atan2(dot(radial, binormal), dot(radial, side)) / 6.28318530718 + 1.);
    let root = t == 0. && span.left == 0u;
    let tip = t == 1. && (float(span.left + 1u) * span.inverse_count >= 0.99999994);
    let on_disk = (root || tip) && abs(dot(offset, tangent)) <= 2e-5 * center.w;
    HitTriangle plane = {};
    plane.object = object;
    plane.normal_matrix = (float3x3)inverse;
    plane.face = on_disk ? (root ? -tangent : tangent) : normal;
    plane.primitive_offset = span.strand - span_id;
    let attrs = g.word(record+REG_HIT_CURVE_ATTRIBUTES);
    let stride = g.word(record+REG_HIT_CURVE_STRIDE);
    let sweep = cross(tangent, radial) * (6.28318530718 * center.w);
    var rest_position = local;
    var rest_derivative = derivative;
    var rest_sweep = sweep;
    if (g.word(record+REG_HIT_CURVE_COMPUTED) != 0u) {
        let first = g.load(g.word(record+REG_HIT_CURVE_SPANS), span_id * 5u) * 4u;
        let buffer = g.word(record+REG_HIT_CURVE_REST);
        var rest = span;
        rest.a = hit_vec4<G>(g, buffer, first);
        rest.b = hit_vec4<G>(g, buffer, first + 4u);
        rest.c = hit_vec4<G>(g, buffer, first + 8u);
        rest.d = hit_vec4<G>(g, buffer, first + 12u);
        let origin = curve_center(rest, t, rest_derivative);
        let axis = finite_unit_normal(rest_derivative, tangent);
        let x = curve_side(axis);
        let y = cross(axis, x);
        let radius_scale = center.w > 0. ? origin.w / center.w : 0.;
        rest_position = origin.xyz + radius_scale * (dot(offset, side) * x + dot(offset, binormal) * y);
        let rest_radial = dot(radial, side) * x + dot(radial, binormal) * y;
        rest_sweep = cross(axis, rest_radial) * (6.28318530718 * origin.w);
    }
    let edge = on_disk ? radial * center.w : derivative;
    // A flat end has one longitudinal coordinate over the complete disk.
    let end_key = span.key + uint(tip);
    for (uint i = 0; i < 3; ++i) {
        let right = i == 1u;
        let u = right ? 1. : 0.;
        let row = (on_disk ? end_key : span.key + uint(right)) * stride;
        HitCorner c = {};
        c.POSITION = local + (u - t) * edge + (i == 2u ? sweep : float3(0.));
        c.rest = rest_position + (u - t) * (on_disk ? edge : rest_derivative) + (i == 2u ? rest_sweep : float3(0.));
        c.NORMAL = plane.face;
        c.TANGENT = float4(tangent, 2.);
        c.TEXCOORD_0 = float2(angular + (i == 2u ? 1. : 0.), (float(span.left) + (on_disk ? t : u)) * span.inverse_count);
        c.TEXCOORD_1 = float2(float(span.strand), 0.);
        c.COLOR_0 = hit_vec4<G>(g, attrs, row);
#if defined(VORK_ATTRIBUTES) && VORK_ATTRIBUTES > 0
        [unroll] for(uint a = 0u; a < VORK_ATTRIBUTES; ++a) {
            c.attributes[a] = stride == 0u ? float4(0.) : hit_vec4<G>(g, attrs, row + 4u + a * 4u);
        }
#endif
        plane.c[i] = c;
    }
#ifdef VORK_HIT_ATTRIBUTE_TABLE
    plane.attribute_buffer = attrs;
    plane.attribute_count = stride == 0u ? 0u : stride / 4u - 1u;
    plane.attribute_corner = (on_disk ? uint3(end_key) : uint3(span.key, span.key + 1u, span.key)) * stride + 4u;
#endif
#ifdef VORK_MESH_SURFACE_CALLS
    // Material units reconstruct triangle, splat and curve hits independently.
    plane.instance = callable_instance(instance,REG_HIT_KIND_CURVE);
#endif
    weights = float2(t, 0.);
    return plane;
}

import vork_prelude;
#ifdef VORK_METAL_CURVES
import curve_query;
#endif
#ifdef VORK_NATIVE_CURVES
#ifdef VORK_METAL_CURVES
// A flat curve extends across the ray, so its interior and centreline have
// the same ray depth. Intersect the tangent plane for a disk-cap candidate.
public float ribbon_distance<G:IHitGeometry>(G g, uint record, inout MetalCurveQuery q,
        float parameter, RayDesc ray) {
    let span = curve_span<G>(g, record, q.CandidatePrimitiveIndex());
    float3 derivative;
    let point = curve_center(span, parameter, derivative);
    let direction = q.CandidateObjectRayDirection();
    let delta = point.xyz - q.CandidateObjectRayOrigin();
    if (parameter == 0. || parameter == 1.) {
        let denominator = dot(derivative, direction);
        if (denominator != 0.) {
            let depth = dot(derivative, delta) / denominator;
            let radial = depth * direction - delta;
            if (depth >= ray.TMin && depth <= ray.TMax && dot(radial, radial) <= point.w * point.w)
                return depth;
        }
    }
    let depth = dot(delta, direction) / dot(direction, direction);
    return clamp(depth, ray.TMin, ray.TMax);
}
#endif
#ifdef VORK_METAL_CURVES
float curve_point_segment_dist_sq(float3 point, float3 start, float3 dir, float length) {
    let s = clamp(dot(point - start, dir), 0., length);
    let d = point - (start + s * dir);
    return dot(d, d);
}

// Check whether a same-strand hit belongs to the local exit tube around
// `obj_world` rather than a distant folded-back portion of the strand.
// Descends locally along the finite candidate span from `hit_t` toward
// `obj_world`, verifies the centerline stays inside the ray tube, and follows
// contiguous interior joints only while the ray remains inside the strand tube.
public bool curve_span_local_self_hit<G:IHitGeometry>(
        G g, uint record, uint primitive, float hit_t, CurveSpan span,
        float3 obj_world, float3 ray_dir, float ray_len, float obj_eps) {
    var cur_prim = primitive;
    var cur_span = span;
    var t_start = hit_t;
    int walk_dir = 0;
    for (uint step = 0u; step < 8u; ++step) {
        var t = t_start;
        float3 deriv;
        var c = curve_center(cur_span, t, deriv);
        var best_d2 = dot(obj_world - c.xyz, obj_world - c.xyz);
        for (uint it = 0u; it < 6u; ++it) {
            let dd = dot(deriv, deriv);
            if (!(dd > 1e-24)) break;
            let step_t = dot(obj_world - c.xyz, deriv) / dd;
            var next_t = clamp(t + step_t, 0., 1.);
            if (abs(next_t - t) <= 1e-5) break;
            float3 next_deriv;
            var next_c = curve_center(cur_span, next_t, next_deriv);
            var next_d2 = dot(obj_world - next_c.xyz, obj_world - next_c.xyz);
            if (next_d2 >= best_d2) {
                next_t = 0.5 * (t + next_t);
                next_c = curve_center(cur_span, next_t, next_deriv);
                next_d2 = dot(obj_world - next_c.xyz, obj_world - next_c.xyz);
                if (next_d2 >= best_d2) break;
            }
            t = next_t;
            c = next_c;
            deriv = next_deriv;
            best_d2 = next_d2;
        }
        float3 mid_deriv;
        let mid = curve_center(cur_span, 0.5 * (t + t_start), mid_deriv);
        let mid_pad = mid.w * 1.05 + max(obj_eps, 1e-5 * mid.w);
        if (curve_point_segment_dist_sq(mid.xyz, obj_world, ray_dir, ray_len) > mid_pad * mid_pad)
            return false;

        let pad = c.w * 1.05 + max(obj_eps, 1e-5 * c.w);
        if (best_d2 <= pad * pad) {
            // At a free strand endpoint (flat disk cap), reject origins lying
            // axially outside the cap so tightly separated end-on caps occlude.
            let at_root = t <= 1e-5 && cur_span.left == 0u;
            let at_tip = t >= 1. - 1e-5 && (float(cur_span.left + 1u) * cur_span.inverse_count >= 0.99999994);
            if (at_root || at_tip) {
                let tangent = finite_unit_normal(deriv, finite_unit_normal(cur_span.d.xyz - cur_span.a.xyz, float3(0., 1., 0.)));
                let axial = dot(obj_world - c.xyz, tangent);
                let cap_eps = max(obj_eps * 2., 1e-3 * c.w);
                if ((at_root && axial < -cap_eps) || (at_tip && axial > cap_eps))
                    return false;
            }
            return true;
        }

        if (curve_point_segment_dist_sq(c.xyz, obj_world, ray_dir, ray_len) > pad * pad)
            return false;

        if (t <= 1e-5 && cur_span.left > 0u && walk_dir <= 0) {
            cur_prim -= 1u;
            cur_span = curve_span<G>(g, record, cur_prim);
            t_start = 1.;
            walk_dir = -1;
        } else if (t >= 1. - 1e-5 && (float(cur_span.left + 1u) * cur_span.inverse_count < 0.99999994) && walk_dir >= 0) {
            cur_prim += 1u;
            cur_span = curve_span<G>(g, record, cur_prim);
            t_start = 0.;
            walk_dir = 1;
        } else {
            return false;
        }
    }
    return false;
}
public bool curve_local_self_hit_world<G:IHitGeometry>(
        G g, uint record, uint primitive, float hit_t, CurveSpan span,
        float3x4 inverse, float3 origin_world, float3 origin_error,
        float3 hit_world, float3 world_dir) {
    let obj_world = mul(inverse, float4(origin_world, 1.));
    let obj_hit = mul(inverse, float4(hit_world, 1.));
    let obj_dir_raw = mul((float3x3)inverse, world_dir);
    let obj_dir_len = length(obj_dir_raw);
    let ray_dir = obj_dir_len > 0. ? obj_dir_raw / obj_dir_len : float3(0., 1., 0.);
    let ray_len = max(dot(obj_hit - obj_world, ray_dir), 0.);
    let obj_err = float3(
        dot(abs(inverse[0].xyz), origin_error),
        dot(abs(inverse[1].xyz), origin_error),
        dot(abs(inverse[2].xyz), origin_error));
    let obj_eps = max(max(obj_err.x, obj_err.y), obj_err.z);
    return curve_span_local_self_hit<G>(g, record, primitive, hit_t, span, obj_world, ray_dir, ray_len, obj_eps);
}
#endif
public float3 curve_strand_origin<G:IHitGeometry>(RaytracingAccelerationStructure scene,G g,uint object,uint strand,float3 world,float3 error,float3 outward,float3 direction) {
#ifdef VORK_METAL_CURVES
    // Metal flat ribbons rotate around the strand centreline to face each new
    // ray, so a ray launched from a ribbon hit can cross the rotated ribbon
    // and/or an end disk cap of the same strand before exiting it. Advance past
    // local crossings of this strand while keeping distant self-loops (both
    // side-by-side and end-on) and neighboring strands intact.
    var origin = surface_ray_origin(world, error, direction, direction);
    for (uint pass = 0u; pass < 4u; ++pass) {
        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = direction;
        ray.TMin = 0.;
        ray.TMax = REG_FP32_MAX;
        MetalCurveQuery q;
        q.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 255u, ray);
        for (uint trips = 0u; q.Proceed(); ++trips) {
            if (loop_exhausted(trips, REG_RAY_QUERY_CANDIDATE_ALLOWANCE, REG_LOOP_SITE_CURVE_ORIGIN)) return origin;
        }
        if (!q.committed_curve() || q.object() != object) break;
        uint record;
        if (!curve_geometry_record<G>(g, q.instance(), record)) break;
        let span = curve_span<G>(g, record, q.primitive());
        if (strand != ~0u && span.strand != strand) break;
        let hit_world = origin + q.distance() * direction;
        if (!curve_local_self_hit_world<G>(g, record, q.primitive(), q.parameter(), span,
                q.inverse_transform(), world, error, hit_world, direction))
            break;
        origin = surface_ray_origin(hit_world, error, direction, direction);
    }
    return origin;
#else
    let epsilon=max(max(error.x,error.y),error.z);
    if(dot(outward,direction)>=0.) return surface_ray_origin(world,error,outward,direction);
    RayDesc ray;
    ray.Origin=world; ray.Direction=direction; ray.TMin=max(epsilon,1e-9); ray.TMax=REG_FP32_MAX;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene,RAY_FLAG_FORCE_NON_OPAQUE,255u,ray);
    for(uint trips=0u;q.Proceed();trips++) {
        if(loop_exhausted(trips,REG_RAY_QUERY_CANDIDATE_ALLOWANCE,REG_LOOP_SITE_CURVE_ORIGIN)) return world+epsilon*direction;
        if(q.CandidateInstanceID()!=object || q.CandidateType()!=CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
        uint record;
        if(!curve_geometry_record<G>(g,q.CandidateInstanceIndex(),record)) continue;
        var span=q.CandidatePrimitiveIndex();
        let maximum=q.CommittedStatus()!=COMMITTED_NOTHING ? q.CommittedRayT() : ray.TMax;
        let shape=curve_procedural_crossings<G>(g,record,q.CandidatePrimitiveIndex(),q.CandidateObjectRayOrigin(),
            q.CandidateObjectRayDirection(),ray.TMin,maximum,span).first;
        if(shape.distance<maximum && g.load(g.word(record+REG_HIT_CURVE_SPANS),span*5u+2u)==strand)
            q.CommitProceduralPrimitiveHit(shape.distance);
    }
    let distance=q.CommittedStatus()!=COMMITTED_NOTHING ? q.CommittedRayT() : 0.;
    return world+(distance+epsilon)*direction;
#endif
}

#ifndef VORK_METAL_CURVES
bool curve_procedural_interval<G:IHitGeometry>(G g, uint record, uint primitive,
        float3 origin, float3 direction, out float t_enter, out float t_exit, out uint span_id) {
    t_enter = 0.;
    t_exit = -1.;
    span_id = 0u;
    let buffer = g.word(record + REG_HIT_CURVE_CONES);
    float4 start, end;
    uint caps;
    load_cone_endpoints<G>(g, buffer, primitive, start, end, caps);
    CurveConeSetup setup;
    if (!curve_cone_setup_full(origin, direction, start, end, setup)) return false;
    let meta_row = g.load(buffer, 0u) + primitive * 2u;
    span_id = g.load(buffer, meta_row);
    float3 root = float3(0.);
    float3 tip = float3(0.);
    if (caps != 0u) {
        curve_cap_tangents<G>(g, record, span_id, caps, root, tip);
    }
    let hit = curve_cone_crossings_prepared(setup, REG_FP32_MAX, start, end, caps, root, tip);
    if (!(hit.first.distance < REG_FP32_MAX)) return false;
    t_enter = hit.first.distance;
    t_exit = hit.last.distance < REG_FP32_MAX ? hit.last.distance : hit.first.distance;
    return true;
}
#endif

// Advance a ray origin launched from a rasterized curve face past any local
// procedural cone of the same strand that contains it. Camera rasterization
// builds an inscribed 8-sided prism (flat faces sit at R * cos(pi/8) inside
// the procedural round cone of radius R), so an outward ray can otherwise
// self-intersect its own cone's exit wall. Testing convex [t_enter, t_exit]
// with t_enter <= probe_t clears the containing local cone(s) while preserving
// distant folded-back arms of the same strand and all neighboring strands.
public float3 curve_raster_strand_origin<G:IHitGeometry>(RaytracingAccelerationStructure scene,G g,uint object,uint strand,float3 world,float3 error,float3 outward,float3 direction) {
#ifdef VORK_METAL_CURVES
    return curve_strand_origin(scene,g,object,strand,world,error,outward,direction);
#else
    let epsilon = max(max(error.x, error.y), error.z);
    var origin = dot(outward, direction) >= 0. ? surface_ray_origin(world, error, outward, direction) : world;
    let probe_t = max(epsilon, 1e-6);
    for (uint pass = 0u; pass < 4u; ++pass) {
        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = direction;
        ray.TMin = 0.;
        ray.TMax = probe_t;
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(scene, RAY_FLAG_FORCE_NON_OPAQUE, 255u, ray);
        var exit_t = -1.;
        for (uint trips = 0u; q.Proceed(); ++trips) {
            if (loop_exhausted(trips, REG_RAY_QUERY_CANDIDATE_ALLOWANCE, REG_LOOP_SITE_CURVE_ORIGIN)) {
                return origin;
            }
            if (q.CandidateInstanceID() != object || q.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
            uint record;
            if (!curve_geometry_record<G>(g, q.CandidateInstanceIndex(), record)) continue;
            float t_enter, t_exit;
            uint span;
            if (!curve_procedural_interval<G>(g, record, q.CandidatePrimitiveIndex(),
                    q.CandidateObjectRayOrigin(), q.CandidateObjectRayDirection(), t_enter, t_exit, span)) {
                continue;
            }
            if (t_enter <= probe_t && t_exit >= 0.
                && (strand == ~0u || g.load(g.word(record + REG_HIT_CURVE_SPANS), span * 5u + 2u) == strand)) {
                exit_t = max(exit_t, t_exit);
            }
        }
        if (!(exit_t >= 0.)) break;
        origin = surface_ray_origin(origin + exit_t * direction, error, direction, direction);
    }
    return origin;
#endif
}
#endif
