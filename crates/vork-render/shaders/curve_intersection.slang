// Intersect the convex hull of two balls. The ray direction is normalized in
// object space here, then ray distance is returned in the caller's units.
public struct CurveSegmentHit {
    public float distance;
    public float parameter;
};

public struct CurveCrossings {
    public CurveSegmentHit first;
    public CurveSegmentHit last;
};
void accept_curve_root(inout CurveCrossings hits,float t,float lo,float hi,float u) {
    if(t<lo || t>hi || !isfinite(t)) return;
    if(t<hits.first.distance) {hits.first.distance=t;hits.first.parameter=u;}
    if(t>hits.last.distance) {hits.last.distance=t;hits.last.parameter=u;}
}

// Intersect the strand end plane and clip the cone's valid ray interval.
// The inward normal is the actual endpoint tangent, including on bent spans.
void clip_curve_disk(float3 origin, float3 dir, float3 center, float radius, float3 inward,
                     float parameter, inout float lo, inout float hi, inout CurveSegmentHit disk) {
    let slope = dot(dir, inward);
    let offset = dot(origin - center, inward);
    if (slope == 0.) {
        if (offset < 0.) hi = lo - 1.;
        return;
    }
    let t = -offset / slope;
    let radial = mad(dir, t, origin - center);
    if (t>=lo && t<=hi && dot(radial,radial)<=radius*radius) {disk.distance=t;disk.parameter=parameter;}
    if (slope > 0.) lo = max(lo, t);
    else hi = min(hi, t);
}

// Shifted ray-cone setup and fast skew-line + interval rejection before sqrt/div or cap fetches.
public struct CurveConeSetup {
    public float speed;
    public float3 dir;
    public float3 chord;
    public float span2;
    public float shift;
    public float3 origin;
    public float lo;
    public float hi;
};

public bool curve_cone_setup(float3 eye, float3 direction, float minimum, float maximum,
        float4 a, float4 b, out CurveConeSetup s) {
    s = {};
    let speed = length(direction);
    let chord = b.xyz - a.xyz;
    let span2 = dot(chord, chord);
    if (!(speed > 0.) || !(span2 > 0.)) return false;
    let dir = direction / speed;
    // Translate before evaluating the discriminant to preserve thin fibres
    // when the camera distance greatly exceeds the radius.
    let relative = eye - a.xyz;
    let shift = dot(0.5 * chord - relative, dir);
    let origin = mad(dir, shift, relative);
    let lo = minimum * speed - shift;
    let hi = maximum * speed - shift;
    let r_pad = max(a.w, b.w) * 1.001 + 1e-6;
    let half_z = 0.5 * abs(dot(chord, dir)) + r_pad;
    if (lo > hi || hi < -half_z || lo > half_z) return false;
    let n = cross(dir, chord);
    let dn = dot(origin, n);
    if (dn * dn > r_pad * r_pad * dot(n, n)) return false;
    s.speed = speed;
    s.dir = dir;
    s.chord = chord;
    s.span2 = span2;
    s.shift = shift;
    s.origin = origin;
    s.lo = lo;
    s.hi = hi;
    return true;
}

// Unclipped ray-cone setup over the full finite span of the convex hull of
// balls (a, b), used to recover [t_enter, t_exit] even when `eye` lies inside.
public bool curve_cone_setup_full(float3 eye, float3 direction,
        float4 a, float4 b, out CurveConeSetup s) {
    s = {};
    let speed = length(direction);
    let chord = b.xyz - a.xyz;
    let span2 = dot(chord, chord);
    if (!(speed > 0.) || !(span2 > 0.)) return false;
    let dir = direction / speed;
    let relative = eye - a.xyz;
    let shift = dot(0.5 * chord - relative, dir);
    let origin = mad(dir, shift, relative);
    let r_pad = max(a.w, b.w) * 1.001 + 1e-6;
    let n = cross(dir, chord);
    let dn = dot(origin, n);
    if (dn * dn > r_pad * r_pad * dot(n, n)) return false;
    let bound = 0.5 * sqrt(span2) + r_pad;
    s.speed = speed;
    s.dir = dir;
    s.chord = chord;
    s.span2 = span2;
    s.shift = shift;
    s.origin = origin;
    s.lo = -bound;
    s.hi = bound;
    return true;
}

public CurveCrossings curve_cone_crossings_prepared(CurveConeSetup s, float maximum,
        float4 a, float4 b, uint caps, float3 root_inward, float3 tip_inward) {
    CurveSegmentHit none = {maximum, 0.};
    CurveCrossings miss = {none, none};
    var lo = s.lo;
    var hi = s.hi;
    CurveSegmentHit start_disk = {asfloat(0x7f800000u), 0.};
    CurveSegmentHit end_disk = start_disk;
    if ((caps & 1u) != 0u) clip_curve_disk(s.origin, s.dir, float3(0.), a.w, root_inward, 0., lo, hi, start_disk);
    if ((caps & 2u) != 0u) clip_curve_disk(s.origin, s.dir, s.chord, b.w, tip_inward, 1., lo, hi, end_disk);
    if (lo > hi) return miss;
    CurveSegmentHit first = {asfloat(0x7f800000u), 0.};
    CurveSegmentHit last = {-first.distance, 0.};
    CurveCrossings hit = {first, last};
    accept_curve_root(hit, start_disk.distance, lo, hi, start_disk.parameter);
    accept_curve_root(hit, end_disk.distance, lo, hi, end_disk.parameter);
    let span = sqrt(s.span2);
    let axis = s.chord / span;
    let slope = (b.w - a.w) / span;
    let side = abs(slope) < 1.;
    let z = dot(s.origin, axis);
    let dz = dot(s.dir, axis);
    if (side) {
        let h = 1. - slope * slope;
        let offset = s.origin - axis * z;
        let travel = s.dir - axis * dz;
        let radius = a.w + slope * z;
        let dr = slope * dz;
        let aa = h * dot(travel, travel) - dr * dr;
        let bb = h * dot(travel, offset) - dr * radius;
        let cc = h * dot(offset, offset) - radius * radius;
        let discriminant = bb * bb - aa * cc;
        if (discriminant >= 0.) {
            let q = -bb - (bb < 0. ? -1. : 1.) * sqrt(discriminant);
            float2 roots;
            if (aa == 0.) roots = float2(bb != 0. ? -cc / (2. * bb) : first.distance);
            else if (q == 0.) roots = float2(-bb / aa);
            else roots = float2(q / aa, cc / q);
            for (int i = 0; i < 2; ++i) {
                let t = roots[i];
                let u = (z + t * dz + a.w * slope) / (h * span);
                if (u >= 0. && u <= 1.) accept_curve_root(hit, t, lo, hi, u);
            }
        }
    }
    for (int end = 0; end < 2; ++end) {
        if (!side && (end != 0) != (b.w > a.w)) continue;
        let delta = end == 0 ? s.origin : s.origin - s.chord;
        let radius = end == 0 ? a.w : b.w;
        let along = dot(delta, s.dir);
        let discriminant = along * along - dot(delta, delta) + radius * radius;
        if (discriminant < 0.) continue;
        let roots = -along + float2(-1., 1.) * sqrt(discriminant);
        for (int i = 0; i < 2; ++i) {
            let t = roots[i];
            let axial = z + t * dz;
            if (!side || (end == 0 ? axial <= -a.w * slope : axial >= span - b.w * slope))
                accept_curve_root(hit, t, lo, hi, float(end));
        }
    }
    if (!isfinite(hit.first.distance)) return miss;
    hit.first.distance = (hit.first.distance + s.shift) / s.speed;
    hit.last.distance = (hit.last.distance + s.shift) / s.speed;
    if (hit.last.distance <= hit.first.distance) hit.last = none;
    return hit;
}

// Boolean any-hit test for opaque shadow rays: skips far crossings, parameter
// reconstruction, and sphere end-caps whenever the cone side already blocks.
public bool curve_cone_any_hit_prepared(CurveConeSetup s, float maximum,
        float4 a, float4 b, uint caps, float3 root_inward, float3 tip_inward) {
    var lo = s.lo;
    var hi = s.hi;
    if (caps != 0u) {
        CurveSegmentHit start_disk = {asfloat(0x7f800000u), 0.};
        CurveSegmentHit end_disk = start_disk;
        if ((caps & 1u) != 0u) clip_curve_disk(s.origin, s.dir, float3(0.), a.w, root_inward, 0., lo, hi, start_disk);
        if ((caps & 2u) != 0u) clip_curve_disk(s.origin, s.dir, s.chord, b.w, tip_inward, 1., lo, hi, end_disk);
        if (lo > hi) return false;
        if ((start_disk.distance >= lo && start_disk.distance <= hi && isfinite(start_disk.distance)
                && (start_disk.distance + s.shift) / s.speed < maximum)
            || (end_disk.distance >= lo && end_disk.distance <= hi && isfinite(end_disk.distance)
                && (end_disk.distance + s.shift) / s.speed < maximum)) return true;
    }
    let span = sqrt(s.span2);
    let axis = s.chord / span;
    let slope = (b.w - a.w) / span;
    let side = abs(slope) < 1.;
    let z = dot(s.origin, axis);
    let dz = dot(s.dir, axis);
    if (side) {
        let h = 1. - slope * slope;
        let offset = s.origin - axis * z;
        let travel = s.dir - axis * dz;
        let radius = a.w + slope * z;
        let dr = slope * dz;
        let aa = h * dot(travel, travel) - dr * dr;
        let bb = h * dot(travel, offset) - dr * radius;
        let cc = h * dot(offset, offset) - radius * radius;
        let discriminant = bb * bb - aa * cc;
        if (discriminant >= 0.) {
            let q = -bb - (bb < 0. ? -1. : 1.) * sqrt(discriminant);
            float2 roots;
            if (aa == 0.) roots = float2(bb != 0. ? -cc / (2. * bb) : asfloat(0x7f800000u));
            else if (q == 0.) roots = float2(-bb / aa);
            else roots = float2(q / aa, cc / q);
            let h_span = h * span;
            let a_slope = a.w * slope;
            [unroll] for (int i = 0; i < 2; ++i) {
                let t = roots[i];
                if (t >= lo && t <= hi && isfinite(t)) {
                    let s_num = z + t * dz + a_slope;
                    if (s_num >= 0. && s_num <= h_span && (t + s.shift) / s.speed < maximum) return true;
                }
            }
        }
    }
    [unroll] for (int end = 0; end < 2; ++end) {
        if (!side && (end != 0) != (b.w > a.w)) continue;
        let delta = end == 0 ? s.origin : s.origin - s.chord;
        let radius = end == 0 ? a.w : b.w;
        let along = dot(delta, s.dir);
        let discriminant = along * along - dot(delta, delta) + radius * radius;
        if (discriminant < 0.) continue;
        let roots = -along + float2(-1., 1.) * sqrt(discriminant);
        for (int i = 0; i < 2; ++i) {
            let t = roots[i];
            if (t >= lo && t <= hi && isfinite(t)) {
                let axial = z + t * dz;
                if ((!side || (end == 0 ? axial <= -a.w * slope : axial >= span - b.w * slope))
                    && (t + s.shift) / s.speed < maximum) return true;
            }
        }
    }
    return false;
}
