struct Inputs {
    uint n; uint seed; float size; float speed; float direction;
    float depth; float chop; float time_offset;
};
uint mixBits(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    x *= 0x846ca68bu; return x ^ (x >> 16);
}
float uniformSample(uint bits) {
    return (float(bits >> 9)+0.5)/8388608.;
}
// JONSWAP/TMA finite-depth directional wave spectrum (Hasselmann 1973, Bouws 1985)
// with Pierson-Moskowitz fully-developed sea clamp at low wind speeds.
float2 amplitude(int2 mode, float2 k, float lengthK, float omega, float dOmegaDk, Inputs p) {
    if (p.speed < 1e-4 || omega < 1e-5) return float2(0., 0.);
    static const float g = 9.81;
    static const float pi = 3.14159265359;
    float fetch = 350000.;
    float u = max(p.speed, 1e-4);
    float dimFetch = min(g * fetch / (u * u), 22000.);
    float alpha = 0.076 * pow(dimFetch, -0.22);
    float wp = max(22. * (g / u) * pow(dimFetch, -1. / 3.), 0.877 * g / u);
    float developed = smoothstep(8000., 22000., dimFetch);
    float gamma = lerp(3.3, 1.4, developed);

    float sigmaPeak = omega <= wp ? 0.07 : 0.09;
    float peakArg = (omega - wp) / max(sigmaPeak * wp, 1e-5);
    float jonswapPeak = pow(gamma, exp(-0.5 * peakArg * peakArg));
    float wpRatio = wp / omega;
    float wpRatio2 = wpRatio * wpRatio;
    float sOm = alpha * g * g / (omega * omega * omega * omega * omega)
        * exp(-1.25 * wpRatio2 * wpRatio2) * jonswapPeak;

    // TMA finite-depth attenuation factor Phi(omega, depth).
    float omH = omega * sqrt(p.depth / g);
    float phiTma = omH <= 1. ? 0.5 * omH * omH
        : (omH < 2. ? 1. - 0.5 * (2. - omH) * (2. - omH) : 1.);
    sOm *= phiTma;

    // Frequency-dependent Longuet-Higgins directional spreading + small opposing chop.
    float2 dir = rotation(p.direction);
    float2 kn = k / lengthK;
    float cosTheta = clamp(dot(kn, dir), -1., 1.);
    float ratio = omega / max(wp, 1e-5);
    float sExp = ratio <= 1.
        ? clamp(6.97 * pow(max(ratio, 1e-4), 4.06), 1., 9.)
        : clamp(9.77 * pow(max(ratio, 1e-4), -2.33), 0.8, 9.);
    float cosHalf = sqrt(max(0.5 * (1. + cosTheta), 1e-6));
    float sinHalf = sqrt(max(0.5 * (1. - cosTheta), 1e-6));
    float dFwd = 0.5 * sqrt((sExp + 0.265) / pi) * pow(cosHalf, 2. * sExp);
    float dBack = 0.5 * sqrt(1.765 / pi) * (sinHalf * sinHalf * sinHalf);
    float spread = 0.96 * dFwd + 0.04 * dBack;

    // Short-wave roll-off below the vertex grid Nyquist scale to prevent mesh ringing.
    float lDamp = 0.22 * p.size / float(p.n);
    float sK = max(0., sOm * spread * (dOmegaDk / lengthK) * exp(-(lengthK * lDamp) * (lengthK * lDamp)));
    float scale = 0.5 * (tau / p.size) * sqrt(sK);
    // Hash by signed physical wavevector mode (independent of grid resolution p.n) so low-res
    // buoyancy passes and high-res render grids share identical swell amplitudes and phases.
    uint hMode = mixBits((uint(mode.x) * 0x9e3779b1u) ^ mixBits(uint(mode.y) * 0x85ebca6bu));
    uint bits = mixBits(hMode ^ p.seed);
    return scale * sqrt(-2. * log(uniformSample(bits))) * rotation(tau * uniformSample(mixBits(bits + 1u)));
}
// Channels: 0=dx, 1=dy, 2=dz, 3=sx, 4=sz, 5=jxx, 6=jzz, 7=jxz,
//           8..10 = upwind-advected historical horizontal divergence at ages 1.5s, 4.0s, 8.0s.
void compute(ComputeContext ctx, Inputs p) {
    uint lane = ctx.id.x % 64, line = ctx.id.x / 64, z = line % p.n, component = line / p.n;
    static const float g = 9.81;
    float2 windDir = rotation(p.direction);
    float driftSpeed = clamp(0.09 * p.speed, 0.4, 3.2);
    float2 driftVel = windDir * driftSpeed;
    float t = ctx.time + p.time_offset;
    for (uint x = lane; x < p.n; x += 64) {
        uint2 cell = uint2(x, z);
        int2 centered = int2(cell) - int2(cell >= p.n / 2) * int(p.n);
        float2 k = float2(centered) * (tau / p.size);
        float lengthK = length(k);
        float2 outVal = float2(0., 0.);
        if (lengthK > 0. && x != p.n / 2 && z != p.n / 2) {
            float kd = min(lengthK * p.depth, 50.);
            float th = tanh(kd);
            float omega = sqrt(g * lengthK * th);
            float dOmegaDk = 0.5 * g * (th + kd * (1. - th * th)) / max(omega, 1e-5);
            float phase = omega * t;
            float2 a = amplitude(centered, k, lengthK, omega, dOmegaDk, p);
            float2 b = amplitude(-centered, -k, lengthK, omega, dOmegaDk, p);
            float2 ea = multiply(a, rotation(-phase));
            float2 eb = multiply(b * float2(1., -1.), rotation(phase));
            if (component < 8u) {
                float2 h = ea + eb;
                float2 ih = float2(-h.y, h.x);
                if (component == 0u) outVal = ih * (p.chop * k.x / lengthK);
                else if (component == 1u) outVal = h;
                else if (component == 2u) outVal = ih * (p.chop * k.y / lengthK);
                else if (component == 3u) outVal = ih * k.x;
                else if (component == 4u) outVal = ih * k.y;
                else if (component == 5u) outVal = h * (-p.chop * k.x * k.x / lengthK);
                else if (component == 6u) outVal = h * (-p.chop * k.y * k.y / lengthK);
                else outVal = h * (-p.chop * k.x * k.y / lengthK);
            } else {
                float age = component == 8u ? 1.5 : (component == 9u ? 4.0 : 8.0);
                float kDotV = dot(k, driftVel);
                float2 hp = multiply(ea, rotation((omega - kDotV) * age))
                          + multiply(eb, rotation((-omega - kDotV) * age));
                // Smoothly focus historical trails on coherent breaking crests rather than Nyquist jitter.
                float divFilter = exp(-(lengthK * 0.30) * (lengthK * 0.30));
                outVal = hp * (-p.chop * lengthK * divFilter);
            }
        }
        row[reversed(x, p.n)] = outVal;
    }
    transform(lane, p.n);
    for (uint x = lane; x < p.n; x += 64) partial_store((component * p.n + x) * p.n + z, row[x]);
}
