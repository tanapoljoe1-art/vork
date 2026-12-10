#ifndef SMOKE_NOISE_INCLUDED
#define SMOKE_NOISE_INCLUDED

// Deterministic 3D integer lattice hash returning [-1, 1] (bit-exact across Vulkan & Metal).
float smoke_hash31(int3 p) {
    uint3 q = asuint(p) * uint3(1597334677u, 3812015801u, 2798796415u);
    uint n = (q.x ^ q.y ^ q.z) * 1597334677u;
    n = (n ^ (n >> 16u)) * 2246822519u;
    n ^= n >> 13u;
    return float(n & 0x00ffffffu) * (2. / 16777215.) - 1.;
}

// Smooth C2 quintic 3D lattice noise returning (value, d/dx, d/dy, d/dz).
float4 smoke_noise3_grad(float3 x) {
    float3 i_f = floor(x);
    int3 p = int3(i_f);
    float3 f = x - i_f;
    float3 u = f * f * f * (f * (f * 6. - 15.) + 10.);
    float3 du = 30. * f * f * (f * (f - 2.) + 1.);

    float a = smoke_hash31(p + int3(0, 0, 0));
    float b = smoke_hash31(p + int3(1, 0, 0));
    float c = smoke_hash31(p + int3(0, 1, 0));
    float d = smoke_hash31(p + int3(1, 1, 0));
    float e = smoke_hash31(p + int3(0, 0, 1));
    float g = smoke_hash31(p + int3(1, 0, 1));
    float h = smoke_hash31(p + int3(0, 1, 1));
    float k = smoke_hash31(p + int3(1, 1, 1));

    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k3 = e - a;
    float k4 = a - b - c + d;
    float k5 = a - c - e + h;
    float k6 = a - b - e + g;
    float k7 = -a + b + c - d + e - g - h + k;

    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.z
              + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x
              + k7 * u.x * u.y * u.z;
    float3 grad = du * float3(
        k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
        k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
        k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y
    );
    return float4(val, grad);
}

// Analytically divergence-free 3D curl of a 3-component noise potential at unit lattice spacing.
float3 smoke_curl_noise3(float3 x) {
    float3 gx = smoke_noise3_grad(x).yzw;
    float3 gy = smoke_noise3_grad(x + float3(31.416, 17.321, 47.853)).yzw;
    float3 gz = smoke_noise3_grad(x + float3(-19.731, 53.179, -29.413)).yzw;
    return float3(gz.y - gy.z, gx.z - gz.x, gy.x - gx.y);
}

#endif
