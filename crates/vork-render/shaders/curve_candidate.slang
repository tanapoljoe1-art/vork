// Single curve/procedural candidate-decoding primitive for RayQuery and MetalCurveQuery.
import hit_geometry;
import vork_constants;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
#ifdef VORK_METAL_CURVES
__exported import curve_query;
public typealias CandidateQuery<let flags:uint> = MetalCurveQuery;
#else
public typealias CandidateQuery<let flags:uint> = RayQuery<flags>;
#endif
public typealias SurfaceQuery = CandidateQuery<RAY_FLAG_NONE>;

// Procedural crossings in flight: pending far crossing distance (< 0 when none),
// software curve span cursor and far parameter, and the curve span and parameter
// of the last committed procedural hit.
public struct CurveCrossingState {
    public float pending;
    public uint span;
    public float far_parameter;
    public uint accepted_span;
    public float accepted_parameter;
};

public CurveCrossingState curve_crossing_state() {
    CurveCrossingState state = {-1., 0u, 0., 0u, 0.};
    return state;
}

// Commit a decoded procedural candidate (curve or point), consuming any pending
// far crossing and retaining the curve span and parameter for committed_curve_hit.
public void commit_procedural_candidate<let flags:uint = RAY_FLAG_NONE>(
        inout CandidateQuery<flags> query, uint primitive, float parameter, float distance, inout CurveCrossingState state) {
#ifdef VORK_METAL_CURVES
    if (query.candidate_curve()) query.commit_curve(); else
#endif
    query.CommitProceduralPrimitiveHit(distance);
    state.pending = -1.;
    state.accepted_span = primitive;
    state.accepted_parameter = parameter;
}

#ifdef VORK_NATIVE_CURVES
// Decode the next curve crossing for the current procedural candidate into
// `(primitive, barycentrics, distance)`. Returns false when no crossing lies
// strictly before `ray.TMax`. Reusing `state` across loop iterations walks both
// interfaces of a software round cone before advancing the hardware query;
// passing a fresh `CurveCrossingState` performs a single-nearest decode.
public bool decode_curve_candidate<G:IHitGeometry, let flags:uint = RAY_FLAG_NONE>(
        G g, uint record, inout CandidateQuery<flags> query, RayDesc ray,
        inout CurveCrossingState state, out uint primitive, out float2 barycentrics, out float distance) {
    primitive = query.CandidatePrimitiveIndex();
    barycentrics = float2(0.);
    distance = ray.TMax;
#ifdef VORK_METAL_CURVES
    let parameter = query.candidate_parameter();
    distance = ribbon_distance(g, record, query, parameter, ray);
#else
    float parameter;
    if (state.pending >= 0.) {
        distance = state.pending;
        parameter = state.far_parameter;
        primitive = state.span;
        state.pending = -1.;
    } else {
        uint span;
        let crossings = curve_procedural_crossings(g, record, primitive,
            query.CandidateObjectRayOrigin(), query.CandidateObjectRayDirection(), ray.TMin, ray.TMax, span);
        state.span = span;
        state.pending = crossings.last.distance < ray.TMax ? crossings.last.distance : -1.;
        state.far_parameter = crossings.last.parameter;
        distance = crossings.first.distance;
        parameter = crossings.first.parameter;
        primitive = span;
    }
#endif
    if (!(distance < ray.TMax)) return false;
    barycentrics = float2(-2., parameter);
    return true;
}

// Commit the nearest crossing of the current curve candidate without decoding
// material coverage. Metal commits the native ribbon directly; software curves
// clip against any committed hit before intersecting the round cone.
public void commit_nearest_curve<G:IHitGeometry, let flags:uint = RAY_FLAG_NONE>(
        G g, uint record, inout CandidateQuery<flags> query, RayDesc ray, inout CurveCrossingState state) {
#ifdef VORK_METAL_CURVES
    query.commit_curve();
#else
    var clipped = ray;
    if (query.CommittedStatus() != COMMITTED_NOTHING) clipped.TMax = query.CommittedRayT();
    uint primitive;
    float2 barycentrics;
    float distance;
    var local_state = curve_crossing_state();
    if (decode_curve_candidate(g, record, query, clipped, local_state, primitive, barycentrics, distance)) {
        commit_procedural_candidate(query, primitive, barycentrics.y, distance, state);
    }
#endif
}

// Resolve the committed curve's span and `(-2, parameter)` barycentrics.
public void committed_curve_hit<let flags:uint = RAY_FLAG_NONE>(
        inout CandidateQuery<flags> query, CurveCrossingState state, inout uint primitive, out float2 barycentrics) {
#ifdef VORK_METAL_CURVES
    barycentrics = float2(-2., query.parameter());
#else
    primitive = state.accepted_span;
    barycentrics = float2(-2., state.accepted_parameter);
#endif
}
#endif

// Finish a round cone's second interface before asking the AS for a new candidate.
public bool next_surface_crossing<G:IHitGeometry, let flags:uint = RAY_FLAG_NONE>(
        G g, inout CandidateQuery<flags> query, RayDesc ray, inout CurveCrossingState state,
        out RayIntersection candidate, out float distance) {
    candidate = RayIntersection(query.CandidateInstanceIndex(), query.CandidateInstanceID(), query.CandidatePrimitiveIndex(), float2(0.));
    distance = ray.TMax;
#ifdef VORK_NATIVE_CURVES
    if (query.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
        uint record;
        if (!curve_geometry_record(g, candidate.instance_index, record)) return false;
        return decode_curve_candidate(g, record, query, ray, state, candidate.primitive_index, candidate.barycentrics, distance);
    }
#endif
    if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) return false;
    candidate.barycentrics = query.CandidateTriangleBarycentrics();
    distance = query.CandidateTriangleRayT();
    return true;
}

public bool decode_surface_candidate<G:IHitGeometry, let flags:uint = RAY_FLAG_NONE>(
        G g, inout CandidateQuery<flags> query, RayDesc ray, out RayIntersection candidate, out float distance) {
    var state = curve_crossing_state();
    return next_surface_crossing(g, query, ray, state, candidate, distance);
}
