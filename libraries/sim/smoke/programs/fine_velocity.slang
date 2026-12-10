// Synthesizes the analytically divergence-free composite velocity
// u_total = u_coarse + u_wavelet(x + rest0/1, e_coarse) once per active 2x fine
// cell (Kim et al. 2008). Computing fine_v in its own pass guarantees that both
// fine_advect and fine_advect_correct trace the identical discrete velocity field
// for exact MC-MacCormack error cancellation while avoiding redundant noise work.
#include "sim/smoke/noise.slang"

struct Inputs {
    float3 cell = float3(1.);
    float3 origin = float3(0.);
    float detail_period = 1.5;
};

// Three-octave Kolmogorov (-5/3) divergence-free wavelet band spanning ~2.5h,
// ~1.2h, and ~0.74h (5.0 hf, 2.4 hf, and 1.5 hf on the 2x fine grid) to carve
// rolling cauliflower billows, wispy tendrils, flame curls, and collider wakes.
float3 wt_band_curl(float3 x_over_h) {
    float3 c1 = smoke_curl_noise3(x_over_h * 0.80);
    float3 g2 = smoke_noise3_grad(x_over_h * 1.65 + float3(-13.7, 29.1, 7.3)).yzw;
    float3 c2 = cross(g2, float3(0.57735027, -0.57735027, 0.57735027));
    float3 g3 = smoke_noise3_grad(x_over_h * 2.70 + float3(41.3, -23.9, 19.7)).yzw;
    float3 c3 = cross(g3, float3(-0.57735027, 0.57735027, 0.57735027));
    return 0.62 * c1 + 0.48 * c2 + 0.34 * c3;
}

uint wt_coarse_index(int3 p, int3 coarseDims) {
    if (any(p < 0) || any(p >= coarseDims)) return 0xffffffffu;
    uint row = coarse_page_load(sparse_tile_key(uint3(p), coarse_page_dims));
    return row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(p));
}

#ifdef SMOKE_OPEN
uint wt_coarse_high_slot(int3 p, int a, int3 coarseDims) {
    return sparse_exterior_slot(uint3(clamp(p, int3(0), coarseDims - 1)), uint3(coarseDims), a);
}
#endif

float wt_coarse_face(int3 p, int a, int3 coarseDims) {
#ifdef SMOKE_OPEN
    int3 last = coarseDims - 1;
    last[a] += 1;
    if (any(p < 0) || any(p > last)) {
        int3 inside = clamp(p, int3(0), coarseDims - 1);
        for (int n = 0; n < 3; ++n) {
            if (n == a) continue;
            if (p[n] < 0) {
                uint id = wt_coarse_index(inside, coarseDims);
                if (id != 0xffffffffu && coarse_v_load(id)[n] > 0.) return 0.;
            }
            if (p[n] > last[n] && coarse_high_load(wt_coarse_high_slot(inside, n, coarseDims)) < 0.) return 0.;
        }
        p = clamp(p, int3(0), last);
    }
    if (p[a] >= coarseDims[a]) return coarse_high_load(wt_coarse_high_slot(p, a, coarseDims));
#else
    if (p[a] <= 0 || p[a] >= coarseDims[a]) return 0.;
    p = clamp(p, int3(0), coarseDims - 1);
#endif
    uint id = wt_coarse_index(p, coarseDims);
#ifdef SMOKE_AMBIENT_EDGE
    if (id == 0xffffffffu && p[a] > 0 && (p[a] & 7) == 0 && all(p >= 0) && all(p < coarseDims)) {
        int3 lower = p;
        lower[a]--;
        uint owner = wt_coarse_index(lower, coarseDims);
        if (owner != 0xffffffffu) return coarse_edge_load(sparse_tile_face_slot(owner >> 9, uint3(lower), a));
    }
#endif
    return id == 0xffffffffu ? 0. : coarse_v_load(id)[a];
}

float wt_sample_coarse_mac_axis(float3 qc, int a, int3 coarseDims) {
    qc[a] += 0.5;
    int3 lo = int3(floor(qc));
    float3 f = qc - float3(lo);
    float val = 0.;
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x) {
                int3 b = int3(x, y, z);
                float3 w = lerp(1. - f, f, float3(b));
                val += (w.x * w.y * w.z) * wt_coarse_face(lo + b, a, coarseDims);
            }
    return val;
}

void compute(ComputeContext ctx, Inputs i) {
    uint id = ctx.id.x;
    if (ctx.dt <= 0.) {
        fine_v_store(id, float3(0.));
        return;
    }
    int3 fineDims = int3(shape_load(0));
    int3 coarseDims = int3(coarse_shape_load(0));
    int3 pf = int3(sparse_cell_coord(keys_load(id >> 9), id & 511u, page_dims));
    float3 qf = float3(pf);
    float3 qc = (qf + 0.5) * 0.5 - 0.5;

    float3 u_c = float3(
        wt_sample_coarse_mac_axis(qc, 0, coarseDims),
        wt_sample_coarse_mac_axis(qc, 1, coarseDims),
        wt_sample_coarse_mac_axis(qc, 2, coarseDims)
    );

    int3 lo = int3(floor(qc));
    float3 f = qc - float3(lo);
    float energy = 0.;
    float solid_frac = 0.;
    float3 r0 = float3(0.);
    float3 r1 = float3(0.);
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x) {
                int3 b = int3(x, y, z);
                float3 w = lerp(1. - f, f, float3(b));
                float wt = w.x * w.y * w.z;
                uint j = wt_coarse_index(lo + b, coarseDims);
                if (j != 0xffffffffu) {
                    energy += wt * coarse_e_load(j);
                    r0 += wt * coarse_rest0_load(j);
                    r1 += wt * coarse_rest1_load(j);
#ifdef SMOKE_COLLIDERS
                    if ((coarse_solid_load(j) & 8u) != 0u) solid_frac += wt;
#endif
                }
            }
    float amp = energy * saturate(1. - solid_frac * 2.0);
    if (amp <= 1e-4) {
        fine_v_store(id, u_c);
        return;
    }

    // Smoothly damp wavelet velocity near closed domain walls so normal flux stays 0.
    float3 wall_dist = min(qf + 0.5, float3(fineDims) - 0.5 - qf);
    float domain_fade = 1.0;
#ifdef SMOKE_CLOSED_FACES
    for (int a = 0; a < 3; ++a) {
        uint flags = SMOKE_CLOSED_FACES >> (2u * uint(a));
        if ((flags & 1u) != 0u) domain_fade = min(domain_fade, saturate((qf[a] + 0.5) * 0.5));
        if ((flags & 2u) != 0u) domain_fade = min(domain_fade, saturate((float(fineDims[a]) - 0.5 - qf[a]) * 0.5));
    }
#elif !defined(SMOKE_OPEN)
    domain_fade = saturate(min(wall_dist.x, min(wall_dist.y, wall_dist.z)) * 0.5);
#endif
    amp *= domain_fade;
    if (amp <= 1e-4) {
        fine_v_store(id, u_c);
        return;
    }

    float3 fineCell = 0.5 * i.cell;
    float3 xw = i.origin + (qf + 0.5) * fineCell;
    float inv_h = 1. / i.cell.x;
    float P = max(i.detail_period, 1e-3);
    float phi0 = frac(ctx.time / P);
    // Variance-preserving dual-rest blend: a0^2 + a1^2 == 1, zero reset pop.
    float a0 = sin(3.14159265 * phi0);
    float a1 = abs(cos(3.14159265 * phi0));
    float3 curl_wt = float3(0.);
    if (a0 > 0.015) curl_wt += a0 * wt_band_curl((xw + r0) * inv_h);
    if (a1 > 0.015) curl_wt += a1 * wt_band_curl((xw + r1) * inv_h + float3(53.7, -37.1, 71.3));
    fine_v_store(id, u_c + (amp * 1.45) * curl_wt);
}
