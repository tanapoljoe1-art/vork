// Sutherland-Hodgman frustum clipping for large photon caustic caster sheets.
public static const float photon_frustum_margin = 1.45;
public static const uint photon_frustum_max_verts = 10u;

public struct PhotonClipPoly {
    public float2 verts[photon_frustum_max_verts];
    public uint count;
};

// Signed distance from a sheet point (u, v) on plane a_min = yf to frustum plane `pl`:
//   0: w >= 1e-4, 1: x >= -margin*w, 2: x <= margin*w, 3: y >= -margin*w, 4: y <= margin*w.
public float photon_frustum_plane_distance(float4x4 vp, bool ortho, float margin,
    uint a0, uint a1, uint a_min, float yf, uint pl, float2 uv) {
    var p = float3(0.);
    p[a0] = uv.x;
    p[a1] = uv.y;
    p[a_min] = yf;
    let c = mul(float4(p, 1.), vp);
    let w = ortho ? 1. : c.w;
    if (pl == 0u) return w - 1e-4;
    if (pl == 1u) return c.x + margin * w;
    if (pl == 2u) return margin * w - c.x;
    if (pl == 3u) return c.y + margin * w;
    return margin * w - c.y;
}

// Compute the plane crossing on an edge (a -> b) with opposite-sign distances (da, db).
// Interpolates from the inside endpoint toward the outside endpoint so the denominator
// stays strictly positive on both exiting and entering edges and reversed edge traversal
// (b -> a) produces the identical intersection point.
public float2 photon_frustum_clip_crossing(float2 a, float2 b, float da, float db) {
    if (da >= 0.) {
        let t = da / (da - db);
        return lerp(a, b, t);
    }
    let t = db / (db - da);
    return lerp(b, a, t);
}

// Clip a convex 2D polygon on plane a_min = yf against one frustum plane `pl`.
public PhotonClipPoly photon_clip_poly_plane(float4x4 vp, bool ortho, float margin,
    uint a0, uint a1, uint a_min, float yf, uint pl, PhotonClipPoly poly) {
    PhotonClipPoly next_poly;
    next_poly.count = 0u;
    [ForceUnroll] for (uint k = 0u; k < photon_frustum_max_verts; ++k) {
        next_poly.verts[k] = float2(0.);
    }
    if (poly.count == 0u) return next_poly;
    for (uint k = 0u; k < photon_frustum_max_verts; ++k) {
        if (k >= poly.count) break;
        let a = poly.verts[k];
        let b = poly.verts[(k + 1u < poly.count) ? (k + 1u) : 0u];
        let da = photon_frustum_plane_distance(vp, ortho, margin, a0, a1, a_min, yf, pl, a);
        let db = photon_frustum_plane_distance(vp, ortho, margin, a0, a1, a_min, yf, pl, b);
        let in_a = da >= 0.;
        let in_b = db >= 0.;
        if (in_a && next_poly.count < photon_frustum_max_verts)
            next_poly.verts[next_poly.count++] = a;
        if (in_a != in_b && next_poly.count < photon_frustum_max_verts)
            next_poly.verts[next_poly.count++] = photon_frustum_clip_crossing(a, b, da, db);
    }
    return next_poly;
}

// Clip a convex 2D polygon on plane a_min = yf against all 5 padded frustum planes.
public PhotonClipPoly photon_clip_poly_to_frustum(float4x4 vp, bool ortho, float margin,
    uint a0, uint a1, uint a_min, float yf, PhotonClipPoly poly) {
    var cur = poly;
    [ForceUnroll] for (uint pl = 0u; pl < 5u; ++pl) {
        if (cur.count == 0u) break;
        cur = photon_clip_poly_plane(vp, ortho, margin, a0, a1, a_min, yf, pl, cur);
    }
    return cur;
}

// Clip a 2D caster sheet [lo, hi] (spanning axes a0, a1 at extremal faces along
// a_min) against the padded camera frustum using Sutherland-Hodgman polygon
// clipping. Returns true when the padded visible core is at least 3.5x smaller
// in area than the full sheet (e.g. ocean-scale water sheets).
public bool photon_clip_sheet_to_frustum(float4x4 vp, bool ortho,
    float3 lo, float3 hi, uint a0, uint a1, uint a_min,
    out float2 core_lo, out float2 core_hi) {
    var cmin = float2(1e30, 1e30);
    var cmax = float2(-1e30, -1e30);
    bool any_hit = false;
    [ForceUnroll] for (uint face = 0u; face < 2u; ++face) {
        let yf = face == 0u ? lo[a_min] : hi[a_min];
        PhotonClipPoly poly;
        [ForceUnroll] for (uint k = 0u; k < photon_frustum_max_verts; ++k) {
            poly.verts[k] = float2(0.);
        }
        poly.verts[0] = float2(lo[a0], lo[a1]);
        poly.verts[1] = float2(hi[a0], lo[a1]);
        poly.verts[2] = float2(hi[a0], hi[a1]);
        poly.verts[3] = float2(lo[a0], hi[a1]);
        poly.count = 4u;
        poly = photon_clip_poly_to_frustum(vp, ortho, photon_frustum_margin, a0, a1, a_min, yf, poly);
        for (uint k = 0u; k < photon_frustum_max_verts; ++k) {
            if (k >= poly.count) break;
            cmin = min(cmin, poly.verts[k]);
            cmax = max(cmax, poly.verts[k]);
            any_hit = true;
        }
    }
    core_lo = float2(lo[a0], lo[a1]);
    core_hi = float2(hi[a0], hi[a1]);
    if (!any_hit) return false;
    let ext_min = max(hi[a_min] - lo[a_min], 0.);
    let pad = max((cmax - cmin) * 0.20, float2(max(ext_min * 2., 0.5)));
    core_lo = clamp(cmin - pad, float2(lo[a0], lo[a1]), float2(hi[a0], hi[a1]));
    core_hi = clamp(cmax + pad, float2(lo[a0], lo[a1]), float2(hi[a0], hi[a1]));
    let full_area = max(hi[a0] - lo[a0], 0.) * max(hi[a1] - lo[a1], 0.);
    let core_area = max(core_hi.x - core_lo.x, 0.) * max(core_hi.y - core_lo.y, 0.);
    return core_hi.x > core_lo.x + 1e-4 && core_hi.y > core_lo.y + 1e-4
        && full_area >= 3.5 * max(core_area, 1e-12);
}
