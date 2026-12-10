// Coarse sub-grid turbulent velocity amplitude (m/s) for the 2x sparse Wavelet
// Turbulence band (Kim et al. 2008). Combines high-pass velocity detail,
// coarse vorticity/shear, baroclinic flame buoyancy gradient, and moving-
// collider wake shear into a single scratch scalar column (zero extra persistent memory).
struct Inputs {
    float3 cell;
    float buoyancy = 0.003;
    float viscosity = 0.;
    float disturbance = 1.0;
    float shredding = 0.;
};

uint wt_index(int3 p, int3 dims) {
    if (any(p < 0) || any(p >= dims)) return 0xffffffffu;
    uint row = page_load(sparse_tile_key(uint3(p), page_dims));
    return row == 0xffffffffu ? 0xffffffffu : row * 512u + sparse_tile_offset(uint3(p));
}

float3 wt_vel(int3 p, int3 dims) {
    uint j = wt_index(p, dims);
    return j == 0xffffffffu ? float3(0.) : u_load(j);
}

float wt_temp(int3 p, int3 dims) {
    uint j = wt_index(p, dims);
    return j == 0xffffffffu ? 0. : t_load(j);
}

float wt_density(int3 p, int3 dims) {
    uint j = wt_index(p, dims);
    return j == 0xffffffffu ? 0. : max(d_load(j), 0.);
}

void compute(ComputeContext ctx, Inputs i) {
    uint id = ctx.id.x;
    int3 dims = int3(shape_load(0));
    int3 p = int3(sparse_cell_coord(keys_load(id >> 9), id & 511u, page_dims));

    float d = max(d_load(id), 0.);
    float t = max(t_load(id), 0.);
    float gate = saturate(max(d / 0.012, t / 50.));

    float wall_boost = 0.;
#ifdef SMOKE_COLLIDERS
    float w0 = length(wall_velocity_load(id));
    wall_boost = w0;
    for (int a = 0; a < 3; ++a) {
        int3 e = int3(0); e[a] = 1;
        uint jp = wt_index(p + e, dims);
        uint jm = wt_index(p - e, dims);
        if (jp != 0xffffffffu) {
            wall_boost = max(wall_boost, length(wall_velocity_load(jp)));
            gate = max(gate, saturate(d_load(jp) / 0.02));
        }
        if (jm != 0xffffffffu) {
            wall_boost = max(wall_boost, length(wall_velocity_load(jm)));
            gate = max(gate, saturate(d_load(jm) / 0.02));
        }
    }
    if (wall_boost > 0.05) gate = max(gate, saturate(wall_boost * 2.0));
#endif

    if (gate <= 0.) {
        wavelet_e_store(id, 0.);
        return;
    }

    float3 u0 = u_load(id);
    float3 uxp = wt_vel(p + int3(1, 0, 0), dims);
    float3 uxm = wt_vel(p - int3(1, 0, 0), dims);
    float3 uyp = wt_vel(p + int3(0, 1, 0), dims);
    float3 uym = wt_vel(p - int3(0, 1, 0), dims);
    float3 uzp = wt_vel(p + int3(0, 0, 1), dims);
    float3 uzm = wt_vel(p - int3(0, 0, 1), dims);

    // 7-tap isotropic low-pass filter -> high-pass wavelet detail band (m/s).
    float d_scale = clamp(i.disturbance, 0., 2.5);
    float s_scale = clamp(i.shredding, 0., 2.5);
    float3 u_low = (6. * u0 + uxp + uxm + uyp + uym + uzp + uzm) * (1. / 12.);
    float e_hp = (0.45 + 0.55 * d_scale) * 1.60 * length(u0 - u_low);

    // Coarse vorticity / shear velocity scale: |curl(u)| * h + moving-collider wake boost.
    float inv2h = 0.5 / i.cell.x;
    float3 ux = (uxp - uxm) * inv2h;
    float3 uy = (uyp - uym) * inv2h;
    float3 uz = (uzp - uzm) * inv2h;
    float3 curl = float3(uy.z - uz.y, uz.x - ux.z, ux.y - uy.x);
    float e_vort = (0.55 + 0.45 * d_scale) * 0.90 * length(curl) * i.cell.x + 1.15 * wall_boost;

    // Scale-invariant Kelvin-Helmholtz shear along moving smoke/plume density edges
    // controlled by shaping.disturbance (1.0 matches baseline; 0 disables; >1 sharpens billows).
    float3 grad_dh = 0.5 * float3(
        wt_density(p + int3(1, 0, 0), dims) - wt_density(p - int3(1, 0, 0), dims),
        wt_density(p + int3(0, 1, 0), dims) - wt_density(p - int3(0, 1, 0), dims),
        wt_density(p + int3(0, 0, 1), dims) - wt_density(p - int3(0, 0, 1), dims)
    );
    float speed0 = length(u0);
    float e_kh = d_scale * 0.45 * saturate(length(grad_dh) * 3.0) * speed0;

    // Baroclinic flame-edge torque scale controlled by shaping.shredding.
    float e_baro = 0.;
#ifdef SMOKE_FUEL_SOURCE
    if (i.buoyancy > 0. && t > 80. && s_scale > 0.) {
        float tx = (wt_temp(p + int3(1, 0, 0), dims) - wt_temp(p - int3(1, 0, 0), dims)) * inv2h;
        float tz = (wt_temp(p + int3(0, 0, 1), dims) - wt_temp(p - int3(0, 0, 1), dims)) * inv2h;
        float grad_xz = length(float2(tx, tz));
        e_baro = s_scale * 0.34 * sqrt(max(i.buoyancy * grad_xz * i.cell.x * i.cell.x, 0.));
    }
#endif

    float e_raw = sqrt(e_hp * e_hp + e_vort * e_vort + e_kh * e_kh + e_baro * e_baro);
    float char_speed = max(speed0, sqrt(max(i.buoyancy * t * i.cell.x * 8., 0.)));
    float cap_gain = max(1., 0.5 + 0.5 * max(d_scale, s_scale));
    float e_cap = cap_gain * (1.45 * char_speed + 0.65 * e_vort);
    float e_out = gate * min(e_raw, e_cap);
    if (i.viscosity > 0.) {
        // Viscous suppression below the Kolmogorov microscale: Re_h = char_speed * h / nu.
        // Smooths sub-grid fine detail for viscous plumes; exact identity when viscosity == 0.
        float re_inv = i.viscosity / max(char_speed * i.cell.x, 1e-3);
        e_out /= (1. + 6. * re_inv);
    }
    wavelet_e_store(id, e_out);
}
