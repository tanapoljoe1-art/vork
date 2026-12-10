struct Inputs { uint n; float size; float speed; };

float sampleBilinear(float2 pos, uint ch, uint n, float size) {
    float2 g = (pos / size + 0.5) * float(n);
    float2 fl = floor(g);
    float2 f = g - fl;
    int ni = int(n);
    int ix0 = ((int(fl.x) % ni) + ni) % ni;
    int iz0 = ((int(fl.y) % ni) + ni) % ni;
    uint x0 = uint(ix0), z0 = uint(iz0);
    uint x1 = (x0 + 1u) % n, z1 = (z0 + 1u) % n;
    uint base = ch * n * n;
    float v00 = displacement_load(base + x0 * n + z0);
    float v10 = displacement_load(base + x1 * n + z0);
    float v01 = displacement_load(base + x0 * n + z1);
    float v11 = displacement_load(base + x1 * n + z1);
    return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

void compute(ComputeContext ctx, Inputs p) {
    uint i = ctx.id.x;
    float3 rc = rest_load(i);
    float2 rest = rc.xy;
    float cellSize = rc.z;
    float rx = rest.x, rz = rest.y;
    float step0 = p.size / float(p.n);

    // Distance outside the inner [-size/2, +size/2] tile perimeter (exact 0 on Ring 0).
    float ax = abs(rx), az = abs(rz);
    float edgeDist = max(0., max(ax, az) - 0.5 * p.size);
    float2 gradEdge = float2(0., 0.);
    if (edgeDist > 0.) {
        if (ax > az) gradEdge.x = rx >= 0. ? 1. : -1.;
        else if (az > ax) gradEdge.y = rz >= 0. ? 1. : -1.;
        else gradEdge = float2(rx >= 0. ? 0.5 : -0.5, rz >= 0. ? 0.5 : -0.5);
    }

    // Fade geometric displacement cleanly before triangle spacing aliases dominant waves.
    float cellExcess = max(0., cellSize - step0);
    float nyquistFade = cellExcess > 0.
        ? exp(-pow(cellExcess / max(0.09 * p.size, 7.5), 1.55))
        : 1.;
    float distScale = max(p.size * 5.2, 720.0);
    float distFade = edgeDist > 0. ? exp(-pow(edgeDist / distScale, 1.35)) : 1.;
    float geomFade = nyquistFade * distFade;
    float horizFade = geomFade * geomFade;
    float sag = (edgeDist * edgeDist) / (2.0 * 6371000.0);
    float dSag = edgeDist / 6371000.0;

    if (geomFade < 1e-4) {
        position_store(i, float3(rx, -sag, rz));
        normal_store(i, normalize(float3(dSag * gradEdge.x, 1., dSag * gradEdge.y)));
        uv_store(i, rest);
        foam_store(i, 0.);
        return;
    }

    float dGeomFade = edgeDist > 0.
        ? geomFade * (-1.35 / distScale) * pow(edgeDist / distScale, 0.35)
        : 0.;
    float dHorizFade = 2. * geomFade * dGeomFade;

    // Primary periodic sample (exact match to surface.slang at Ring 0).
    float dx = sampleBilinear(rest, 0u, p.n, p.size);
    float dy = sampleBilinear(rest, 1u, p.n, p.size);
    float dz = sampleBilinear(rest, 2u, p.n, p.size);
    float sx = sampleBilinear(rest, 3u, p.n, p.size);
    float sz = sampleBilinear(rest, 4u, p.n, p.size);
    float jxx = sampleBilinear(rest, 5u, p.n, p.size);
    float jzz = sampleBilinear(rest, 6u, p.n, p.size);
    float jxz = sampleBilinear(rest, 7u, p.n, p.size);
    float div1 = sampleBilinear(rest, 8u, p.n, p.size);
    float div2 = sampleBilinear(rest, 9u, p.n, p.size);
    float div3 = sampleBilinear(rest, 10u, p.n, p.size);

    // Smoothly blend an incommensurate rotated sample in the mid-field to prevent tile repetition.
    float mixLen = p.size * 0.75;
    float mixT = saturate(edgeDist / mixLen);
    float mixW = mixT * mixT * (3. - 2. * mixT) * 0.48;
    float ddxBlend = 0., ddyBlend = 0., ddzBlend = 0.;
    if (mixW > 1e-4) {
        static const float cR = 0.78801075;
        static const float sR = 0.61566148;
        static const float sc = 0.43;
        float2 pos2 = float2(cR * rx - sR * rz, sR * rx + cR * rz) * sc + float2(37.1, 19.7);
        float dx2r = sampleBilinear(pos2, 0u, p.n, p.size);
        float dy2  = sampleBilinear(pos2, 1u, p.n, p.size);
        float dz2r = sampleBilinear(pos2, 2u, p.n, p.size);
        float sx2r = sampleBilinear(pos2, 3u, p.n, p.size);
        float sz2r = sampleBilinear(pos2, 4u, p.n, p.size);
        float jxx2r = sampleBilinear(pos2, 5u, p.n, p.size);
        float jzz2r = sampleBilinear(pos2, 6u, p.n, p.size);
        float jxz2r = sampleBilinear(pos2, 7u, p.n, p.size);
        float d1_2 = sampleBilinear(pos2, 8u, p.n, p.size);
        float d2_2 = sampleBilinear(pos2, 9u, p.n, p.size);
        float d3_2 = sampleBilinear(pos2, 10u, p.n, p.size);

        float dx2 = cR * dx2r + sR * dz2r;
        float dz2 = -sR * dx2r + cR * dz2r;
        float sx2 = (cR * sx2r + sR * sz2r) * sc;
        float sz2 = (-sR * sx2r + cR * sz2r) * sc;
        // pos2 = sc * R * r + offset and d2 = R^T * d2r(pos2), so d(d2)/dr = sc * R^T * J2r * R.
        float c2 = cR * cR, s2 = sR * sR, cs = cR * sR;
        float jxx2 = (c2 * jxx2r + 2. * cs * jxz2r + s2 * jzz2r) * sc;
        float jzz2 = (s2 * jxx2r - 2. * cs * jxz2r + c2 * jzz2r) * sc;
        float jxz2 = (cs * (jzz2r - jxx2r) + (c2 - s2) * jxz2r) * sc;

        float dx0 = dx, dy0 = dy, dz0 = dz;
        float w0 = 1. - mixW;
        float norm = rsqrt(w0 * w0 + mixW * mixW);
        dx = (w0 * dx0 + mixW * dx2) * norm;
        dy = (w0 * dy0 + mixW * dy2) * norm;
        dz = (w0 * dz0 + mixW * dz2) * norm;
        sx = (w0 * sx + mixW * sx2) * norm;
        sz = (w0 * sz + mixW * sz2) * norm;
        jxx = (w0 * jxx + mixW * jxx2) * norm;
        jzz = (w0 * jzz + mixW * jzz2) * norm;
        jxz = (w0 * jxz + mixW * jxz2) * norm;
        div1 = (w0 * div1 + mixW * d1_2) * norm;
        div2 = (w0 * div2 + mixW * d2_2) * norm;
        div3 = (w0 * div3 + mixW * d3_2) * norm;

        if (edgeDist < mixLen) {
            float dMixW = 6. * mixT * (1. - mixT) * (0.48 / mixLen);
            float norm3 = norm * norm * norm;
            float dA = -mixW * norm3 * dMixW;
            float dB = w0 * norm3 * dMixW;
            ddxBlend = dA * dx0 + dB * dx2;
            ddyBlend = dA * dy0 + dB * dy2;
            ddzBlend = dA * dz0 + dB * dz2;
        }
    }

    position_store(i, float3(rx + dx * horizFade, dy * geomFade - sag, rz + dz * horizFade));
    uv_store(i, rest);

    float jxxSurf = jxx + ddxBlend * gradEdge.x;
    float jxzSurf = jxz + ddxBlend * gradEdge.y;
    float jzxSurf = jxz + ddzBlend * gradEdge.x;
    float jzzSurf = jzz + ddzBlend * gradEdge.y;
    float sxSurf = sx + ddyBlend * gradEdge.x;
    float szSurf = sz + ddyBlend * gradEdge.y;

    float3 tx = float3(
        1. + jxxSurf * horizFade + dx * dHorizFade * gradEdge.x,
        sxSurf * geomFade + dy * dGeomFade * gradEdge.x - dSag * gradEdge.x,
        jzxSurf * horizFade + dz * dHorizFade * gradEdge.x
    );
    float3 tz = float3(
        jxzSurf * horizFade + dx * dHorizFade * gradEdge.y,
        szSurf * geomFade + dy * dGeomFade * gradEdge.y - dSag * gradEdge.y,
        1. + jzzSurf * horizFade + dz * dHorizFade * gradEdge.y
    );
    float3 n = cross(tz, tx);
    if (n.y < 0.05) n = float3(-tx.y, 1., -tz.y);
    normal_store(i, normalize(n));

    float jacobian = (1. + jxx) * (1. + jzz) - jxz * jxz;
    float birth = 1. - smoothstep(0.32, 0.84, jacobian);
    float wake1 = (1. - smoothstep(0.24, 0.82, 1. + div1)) * 0.84;
    float wake2 = (1. - smoothstep(0.20, 0.80, 1. + div2)) * 0.62;
    float wake3 = (1. - smoothstep(0.16, 0.78, 1. + div3)) * 0.42;
    float windGate = smoothstep(7.5, 14.5, p.speed);
    float foamFade = smoothstep(0.05, 0.55, geomFade);
    float foam = saturate(max(birth, max(wake1, max(wake2, wake3)))) * windGate * foamFade;
    foam_store(i, foam);
}
