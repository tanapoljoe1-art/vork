#ifndef SMOKE_RESOLUTION
#define SMOKE_RESOLUTION(dims) dims
#endif
#include "sim/smoke/noise.slang"
#ifdef SMOKE_SPHERES
#include "sim/smoke/sphere.slang"
#endif

struct Inputs {
    float3 cell = float3(1.);
    float3 origin = float3(0.);
#ifdef SMOKE_SPHERES
    uint sphere_count = 0u;
#endif
    float buoyancy = 0.003;
    float swirl_size = 1.;
    float amplitude = 0.;
    uint temperature_gate = 0u;
    float threshold = 0.;
    float disturbance = 1.0;
    float shredding = 0.;
    float viscosity = 0.;
#ifdef SMOKE_VORTICITY
    float vorticity = 3.4;
#endif
};

float3 smoke_force(float3 p, float time, float3 q, Inputs i) {
    // Boussinesq buoyancy: hot gas rises, dense smoke/ash pulls down.
    float3 f = float3(0., i.buoyancy * q.y - 0.5 * q.x, 0.);
    float gate_val = i.temperature_gate != 0u ? q.y : q.x;
    if (i.amplitude > 0. && gate_val > i.threshold) {
        float gate = saturate((gate_val - i.threshold) / max(i.threshold, 1e-4));
        // Multi-octave divergence-free 3D curl noise resolved down to 2.5*cell.
        float3 turb = float3(0.);
        float amp = 1.;
        float wl = i.swirl_size;
        float norm = 0.;
        float3 shift = float3(0.);
        for (int oct = 0; oct < 5; ++oct) {
            if (wl < 2.5 * i.cell.x) break;
            float inv_h = 2. / wl;
            // Froude scale-aware eddy turnover: smaller swirls evolve livelier than huge plumes.
            float freq_scale = clamp(rsqrt(max(wl, 0.02) * 0.25), 0.7, 5.0);
            float evolve = time * freq_scale * (0.45 + 0.35 * float(oct));
            float3 drift = float3(0.37, -0.82, 0.43) * evolve;
            turb += amp * smoke_curl_noise3(p * inv_h + drift + shift);
            norm += amp * amp;
            amp *= 0.52;
            wl *= 0.5;
            shift += float3(13.7, 29.3, -17.9);
        }
        if (norm > 0.)
            f += (gate * i.amplitude * 0.58 * rsqrt(norm)) * turb;
    }
    return f;
}

// Houdini-style small-scale disturbance (GasDisturb) and temperature-gradient flame
// shredding (GasShred), evaluated with symmetric face gradients and vorticity.
float3 smoke_shaping_force(
    float3 p, float time, float dt, float3 q,
    float3 grad_T, float grad_d_mag, float omega_mag, float u_speed, Inputs i
) {
    float3 f = float3(0.);
    float cell_h = max(i.cell.x, 1e-4);

    // 1. Disturbance: Houdini GasDisturb — boundary- and shear-layer-gated small-scale (~3*cell)
    // divergence-free curl breakup with dual-phase pulse_length cycling and upward convection
    // (w0^2 + w1^2 == 1) so disturbance blocks ride upward with the flow and never freeze into
    // stationary world-locked fingers. Uses dimensionless shear ratio and bounded O(sqrt(u))
    // scaling (independent of dt) so finite-time CFL blowup is impossible.
    if (i.disturbance > 0. && (q.x > 1e-3 || q.y > 20.)) {
        float block_size = 3.0 * cell_h;
        float inv_d = 2. / block_size;
        float d_shell = saturate(4. * q.x * (1. - min(q.x, 0.85)) + q.x * 0.35);
        float grad_w = saturate(grad_d_mag * cell_h / 0.18 + length(grad_T) * cell_h / 160.);
        float edge_gate = saturate(0.25 * d_shell + 0.85 * grad_w) * saturate(max(q.x / 0.02, q.y / 60.));
        if (edge_gate > 1e-4) {
            float a_buoy = abs(i.buoyancy * min(q.y, 1800.) - 0.5 * min(q.x, 4.));
            // Dimensionless shear ratio |omega|*h / u in [0, 1]: zero in uniform flow,
            // ~1 in shear layers and obstacle wakes, strictly bounded as u -> inf.
            float shear_gate = saturate(omega_mag * cell_h / max(0.25 * u_speed, 0.2));
            float a_shear = 1.55 * shear_gate * sqrt(min(u_speed, 25.));
            float a_mag = i.disturbance * edge_gate * (0.45 * a_buoy + a_shear);

            // Houdini pulse_length temporal cycling: two staggered phases with variance-preserving
            // sin/cos weights (w0^2 + w1^2 == 1) that convect upward over each pulse window.
            float pulse_len = clamp(1.15 * sqrt(block_size), 0.18, 0.55);
            float t_norm = time / pulse_len;
            float phase0 = floor(t_norm);
            float phi0 = t_norm - phase0;
            float phase1 = floor(t_norm + 0.5);
            float phi1 = (t_norm + 0.5) - phase1;
            float w0 = sin(3.14159265 * phi0);
            float w1 = abs(cos(3.14159265 * phi0));
            float rise = 2.2;
            float3 seed0 = float3(
                frac(phase0 * 0.3183099) * 37.3 - 17.3,
                frac(phase0 * 0.6180340) * 41.9 + 11.9,
                frac(phase0 * 0.4142136) * 29.7 + 23.7
            );
            float3 seed1 = float3(
                frac(phase1 * 0.5176381) * 43.1 + 31.1,
                frac(phase1 * 0.7320508) * 35.7 - 27.3,
                frac(phase1 * 0.2718282) * 39.3 - 13.1
            );
            float3 p0 = p * inv_d + float3(-0.35, -rise, 0.28) * phi0 + seed0;
            float3 p1 = p * inv_d + float3(0.31, -rise, -0.33) * phi1 + seed1;
            float3 c_blend = float3(0.);
            if (w0 > 0.01) {
                c_blend += w0 * (0.72 * smoke_curl_noise3(p0) + 0.28 * smoke_curl_noise3(p0 * 1.65 + float3(11.3, -7.9, 5.1)));
            }
            if (w1 > 0.01) {
                c_blend += w1 * (0.72 * smoke_curl_noise3(p1) + 0.28 * smoke_curl_noise3(p1 * 1.65 + float3(-9.7, 13.1, -6.3)));
            }
            f += (a_mag * 0.52) * c_blend;
        }
    }

    // 2. Shredding: organic baroclinic roll (grad_T x up), 3D curl flame folding,
    // and gradient-modulated buoyancy breakup along hot flame envelopes.
    // Weighted toward rotational/tangential curl & baroclinic roll so tongues curve and
    // separate organically without pinching into grid-aligned vertical needles.
    if (i.shredding > 0. && i.buoyancy > 0. && q.y > 80.) {
        float hot_gate = saturate((q.y - 80.) / 300.);
        float shred_scale = max(3.8 * cell_h, 1e-4);
        float inv_shred = 2. / shred_scale;
        float puff_rate = clamp(sqrt(i.buoyancy * 900. / shred_scale), 1.5, 16.0);
        float3 s_drift = float3(0.41, -1.25, -0.37) * (time * puff_rate * 0.30);
        float3 xp = p * float3(1.0, 0.72, 1.0) * inv_shred + s_drift;
        float4 n1 = smoke_noise3_grad(xp + float3(7.1, 19.3, -11.7));
        float4 n2 = smoke_noise3_grad(xp * 1.75 + s_drift * 0.55 + float3(-23.4, 5.9, 31.2));
        float shred_scalar = 0.65 * n1.x + 0.35 * n2.x;
        float3 s_curl1 = smoke_curl_noise3(p * inv_shred + s_drift + float3(13.3, -9.1, 21.7));
        float3 s_curl2 = smoke_curl_noise3(p * (inv_shred * 1.70) + s_drift * 1.55 + float3(-19.2, 7.4, 29.5));
        float gT_len = length(grad_T);
        float3 grad_dir = grad_T / (gT_len + 140. / cell_h);
        float grad_strength = length(grad_dir);
        // Baroclinic torque axis (grad_T x up): curls tilted flame lips into rolling eddies.
        float3 baroclinic = cross(grad_dir, float3(0., 1., 0.));
        float a_buoy = i.buoyancy * min(q.y, 1800.);
        float3 shred = 0.42 * (0.65 * s_curl1 + 0.35 * s_curl2) * float3(1.15, 0.65, 1.15)
                     + 0.36 * (0.55 + 0.45 * n2.x) * baroclinic
                     + 0.28 * grad_strength * float3(0., n1.x, 0.)
                     + 0.22 * shred_scalar * grad_dir;
        f += (hot_gate * a_buoy * i.shredding) * shred;
    }

    return f;
}
struct SmokeDomain {
    int3 SMOKE_DIMS;
    float3 SMOKE_CELL;
    float3 SMOKE_ORIGIN;
#include "sim/smoke/forces.slang"
};
void compute(ComputeContext ctx, Inputs i) {
    SmokeDomain domain = {int3(SMOKE_RESOLUTION(d_dims)), i.cell, i.origin};
    domain.smoke_forces(ctx, i);
}
