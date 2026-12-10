struct Inputs { uint n; float size; float speed; };
float sampleChannel(uint idx, uint ch, uint stride) {
    return displacement_load(idx + ch * stride);
}
void compute(ComputeContext ctx, Inputs p) {
    uint i = ctx.id.x, x = i % (p.n + 1), z = i / (p.n + 1);
    float stepSize = p.size / float(p.n);
    float rx = float(x) * stepSize - 0.5 * p.size;
    float rz = float(z) * stepSize - 0.5 * p.size;
    uint idx = (x % p.n) * p.n + (z % p.n);
    uint stride = p.n * p.n;

    float3 disp = float3(
        sampleChannel(idx, 0u, stride),
        sampleChannel(idx, 1u, stride),
        sampleChannel(idx, 2u, stride)
    );
    float sx = sampleChannel(idx, 3u, stride);
    float sz = sampleChannel(idx, 4u, stride);
    float jxx = sampleChannel(idx, 5u, stride);
    float jzz = sampleChannel(idx, 6u, stride);
    float jxz = sampleChannel(idx, 7u, stride);
    float div1 = sampleChannel(idx, 8u, stride);
    float div2 = sampleChannel(idx, 9u, stride);
    float div3 = sampleChannel(idx, 10u, stride);

    position_store(i, float3(rx, 0., rz) + disp);
    uv_store(i, float2(rx, rz));

    // Exact chopped surface tangents; keep extreme foldover normals upward-facing.
    float3 tx = float3(1. + jxx, sx, jxz);
    float3 tz = float3(jxz, sz, 1. + jzz);
    float3 n = cross(tz, tx);
    if (n.y < 0.05) n = float3(-sx, 1., -sz);
    normal_store(i, normalize(n));

    // Exact Jacobian crest birth + upwind-advected decaying foam wakes.
    float jacobian = (1. + jxx) * (1. + jzz) - jxz * jxz;
    float birth = 1. - smoothstep(0.32, 0.84, jacobian);
    float wake1 = (1. - smoothstep(0.24, 0.82, 1. + div1)) * 0.84;
    float wake2 = (1. - smoothstep(0.20, 0.80, 1. + div2)) * 0.62;
    float wake3 = (1. - smoothstep(0.16, 0.78, 1. + div3)) * 0.42;
    float windGate = smoothstep(7.5, 14.5, p.speed);
    float foam = saturate(max(birth, max(wake1, max(wake2, wake3)))) * windGate;
    foam_store(i, foam);
}
