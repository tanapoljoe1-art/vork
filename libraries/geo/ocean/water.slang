import vork;

public struct Inputs {
    public Attribute<float> foam;
    public float wind_speed = 12.0;
    public float wind_direction = 0.0;
    public float size = 128.0;
    public float depth = 200.0;
    public float time_offset = 0.0;
    public float3 deep_color = float3(-1.0, -1.0, -1.0);
    public float3 scatter_color = float3(-1.0, -1.0, -1.0);
    public float foam_scale = 1.0;
};

static const float OCEAN_PI = 3.14159265359;
static const float OCEAN_TAU = 6.28318530718;

float2 ocean_hash2(float2 p) {
    float3 q = frac(float3(p.x, p.y, p.x) * float3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return frac((q.xx + q.yz) * q.zy);
}

// Smooth 2D value noise returning (value in [0,1], d/dx, d/dy) analytically with quintic C2 curve.
float3 ocean_noised2(float2 p) {
    float2 cell = floor(p);
    float2 f = frac(p);
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    float a = ocean_hash2(cell).x;
    float b = ocean_hash2(cell + float2(1.0, 0.0)).x;
    float c = ocean_hash2(cell + float2(0.0, 1.0)).x;
    float d = ocean_hash2(cell + float2(1.0, 1.0)).x;
    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;
    return float3(
        k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y,
        du.x * (k1 + k3 * u.y),
        du.y * (k2 + k3 * u.x)
    );
}

float ocean_fbm2(float2 p) {
    // Rotate octave 0 by an irrational angle so integer lattice axes never align with wind/world.
    p = float2(p.x * 0.80 - p.y * 0.60, p.x * 0.60 + p.y * 0.80);
    float sum = 0.0;
    float amp = 0.5;
    float tot = 0.0;
    for (int o = 0; o < 4; ++o) {
        sum += amp * ocean_noised2(p).x;
        tot += amp;
        p = float2(p.x * 1.62 - p.y * 1.18, p.x * 1.18 + p.y * 1.62) + float2(13.7, 7.1);
        amp *= 0.5;
    }
    return sum / tot;
}

// 2D Voronoi cell-edge distance (F2 - F1) for organic warped foam lace.
float ocean_voronoi_edge(float2 p) {
    float2 cell = floor(p);
    float2 local = frac(p);
    float d1 = 8.0;
    float d2 = 8.0;
    for (int iy = -1; iy <= 1; ++iy) {
        for (int ix = -1; ix <= 1; ++ix) {
            float2 off = float2(float(ix), float(iy));
            float2 pt = off + 0.85 * ocean_hash2(cell + off) + 0.075;
            float dist = length(pt - local);
            if (dist < d1) {
                d2 = d1;
                d1 = dist;
            } else if (dist < d2) {
                d2 = dist;
            }
        }
    }
    return d2 - d1;
}

// Evaluate one phase-warped trochoidal capillary/swell octave with exact directional
// anisotropic pixel-footprint filtering (eliminates both waxy plateaus and far horizontal banding).
float2 ocean_wave_octave_aniso(
    float2 rest, float t, float angle, float freq, float aniso, float speed,
    float2 seedOff, float2 duvX, float2 duvY, float octVar, float filterBias,
    out float val, out float unresOut
) {
    float c = cos(angle), s = sin(angle);
    float2 dir = float2(c, s);
    float2 perp = float2(-s, c);
    float u = (dot(rest, dir) - speed * t) * freq;
    float v = dot(rest, perp) * (freq * aniso);
    float3 nd = ocean_noised2(float2(u, v) + seedOff);

    // Phase-warped trochoidal wave packet: non-periodic (zero grid/brick tiling) yet crisp-crested
    // with continuous curvature everywhere (no flat zero-gradient value-noise plateaus).
    float ph = u * OCEAN_PI + (nd.x - 0.5) * 4.1;
    float sPh = sin(ph);
    float cPh = cos(ph);
    float dphDu = OCEAN_PI + nd.y * 4.1;
    float dphDv = nd.z * 4.1;
    float env = 0.62 + 0.76 * nd.x;
    float sharp = 1.0 + 0.58 * sPh;
    val = saturate(0.5 + 0.35 * sPh + 0.30 * (nd.x - 0.5));

    // Analytic local gradients in wave frame, normalized to ~unit RMS slope per axis.
    float gu = (cPh * dphDu * sharp * 0.25 + nd.y * 1.15) * env;
    float gv = (cPh * dphDv * sharp * 0.25 + nd.z * 1.15) * aniso * env;

    // Exact directional wave-vector footprint projection along u (propagation) and v (crest).
    // Foreshortened waves running toward the camera filter cleanly into unresOut roughness instead
    // of aliasing into parallel horizontal bands, while cross-screen detail stays crisp.
    float spanU = length(float2(dot(duvX, dir), dot(duvY, dir))) * (OCEAN_TAU * freq);
    float spanV = length(float2(dot(duvX, perp), dot(duvY, perp))) * (OCEAN_TAU * freq * aniso);
    float filtU = exp(-0.5 * (spanU * filterBias) * (spanU * filterBias));
    float filtV = exp(-0.5 * (spanV * filterBias) * (spanV * filterBias));

    float amp = sqrt(octVar);
    unresOut = ((1.0 - filtU * filtU) * 0.65 + (1.0 - filtV * filtV) * 0.35) * octVar;
    return (dir * (gu * filtU) + perp * (gv * filtV)) * amp;
}

public Closure surface(ShadingContext ctx, Inputs i) {
    float2 rest = ctx.TEXCOORD_0;
    float t = ctx.time + i.time_offset;
    float2 wdir = float2(cos(i.wind_direction), sin(i.wind_direction));
    float2 wperp = float2(-wdir.y, wdir.x);
    float along = dot(rest, wdir);
    float across = dot(rest, wperp);

    float2 duvX = ctx.duv_dx[0];
    float2 duvY = ctx.duv_dy[0];
    float fpGeo = max(sqrt(max(length(duvX) * length(duvY), 1e-6)), 0.001);

    // Wind cat's-paws modulation for natural calm/rough surface patches across the sea.
    float gust = ocean_fbm2(float2(along * 0.014 - t * 0.055, across * 0.022));
    float gustMod = 0.62 + 0.76 * gust;

    // Cox-Munk (1954) physical sub-metre slope variance (zero when wind_speed == 0).
    // Keeps low-wind sunrise water crisp for sharp capillary sun glitter rather than over-roughening.
    float windActive = smoothstep(0.05, 1.4, i.wind_speed);
    float targetVar = windActive * (0.0055 + 0.0068 * i.wind_speed) * gustMod;

    // 6 octaves of phase-warped trochoidal wind chop & crisp capillary ripples (~3.3m down to ~1.6cm).
    static const float freqs[6]   = { 0.30, 0.85, 2.50, 7.20, 21.0, 62.0 };
    static const float anisos[6]  = { 0.68, 0.74, 0.80, 0.86, 0.92, 0.97 };
    static const float angles[6]  = { 0.14, -0.52, 0.62, -0.38, 0.86, -0.71 };
    static const float speeds[6]  = { 2.30, 1.38, 0.82, 0.48, 0.30, 0.23 };
    static const float weights[6] = { 0.10, 0.15, 0.22, 0.24, 0.17, 0.12 };
    static const float2 seeds[6]  = {
        float2(3.1, 7.4), float2(19.7, 4.2), float2(41.3, 27.9),
        float2(73.1, 11.6), float2(109.4, 63.8), float2(157.2, 91.5)
    };

    float2 microSlope = float2(0.0, 0.0);
    float unresVar = 0.0;
    float2 warpP = rest;
    for (int o = 0; o < 6; ++o) {
        float val = 0.5;
        float octUnres = 0.0;
        float2 octSlope = ocean_wave_octave_aniso(
            warpP, t, i.wind_direction + angles[o],
            freqs[o], anisos[o], speeds[o], seeds[o],
            duvX, duvY, targetVar * weights[o], 0.22, val, octUnres
        );
        warpP += octSlope * (0.050 / max(freqs[o], 0.25));
        microSlope += octSlope;
        unresVar += octUnres;
    }

    // Seamless far-field handoff matched to horizon.slang's actual nyquistFade * distFade curve
    // (eliminates the flat mid-field dead zone between ~120m and ~720m).
    float edgeDist = max(0.0, max(abs(rest.x), abs(rest.y)) - 0.5 * i.size);
    float approxCellExcess = max(0.0, 0.088 * edgeDist - 0.004 * i.size);
    float approxNyq = exp(-pow(approxCellExcess / max(0.09 * i.size, 7.5), 1.55));
    float approxDist = exp(-pow(edgeDist / max(i.size * 5.2, 720.0), 1.35));
    float farHandoff = 1.0 - approxNyq * approxDist;

    float farCrestMask = 0.0;
    if (farHandoff > 1e-3 && windActive > 1e-3) {
        // 4 crossed, near-isotropic, strongly domain-warped far-field swell & chop octaves spanning
        // wide irrational angles with tighter grazing filtering so perspective compression NEVER forms
        // parallel horizontal bars below the horizon.
        static const float mFreqs[4]   = { 0.024, 0.058, 0.140, 0.34 };
        static const float mAnisos[4]  = { 0.88,  0.92,  0.96,  1.00 };
        static const float mAngles[4]  = { 0.34, -0.88,  1.34, -1.44 };
        static const float mSpeeds[4]  = { 7.8,   4.9,   3.0,   1.9  };
        static const float mWeights[4] = { 0.26,  0.29,  0.27,  0.18 };
        static const float2 mSeeds[4]  = {
            float2(11.3, 5.7), float2(53.9, 29.1), float2(89.2, 47.6), float2(131.7, 19.4)
        };

        float macroVar = windActive * (0.015 + 0.0058 * i.wind_speed) * farHandoff * (0.72 + 0.56 * gust);
        float2 farWarpP = rest + float2(
            ocean_noised2(rest * 0.026 + float2(2.3, 8.7)).x - 0.5,
            ocean_noised2(rest * 0.026 + float2(17.9, 4.1)).x - 0.5
        ) * 24.0;
        for (int m = 0; m < 4; ++m) {
            float mVal = 0.5;
            float mUnres = 0.0;
            float2 mSlope = ocean_wave_octave_aniso(
                farWarpP, t, i.wind_direction + mAngles[m],
                mFreqs[m], mAnisos[m], mSpeeds[m], mSeeds[m],
                duvX, duvY, macroVar * mWeights[m], 0.34, mVal, mUnres
            );
            microSlope += mSlope;
            unresVar += mUnres;
            farCrestMask += smoothstep(0.58, 0.86, mVal) * mWeights[m];
        }
    }

    // Automatic general obstacle & shoreline contact probing via hardware ray queries.
    // Runs only in the near/mid field where waterline contact is visible (zero cost on far horizon).
    // 5 rays total (1 downward depth + 4 smoothly swirled compass rays) with smooth proximity blending
    // to eliminate radial corner-gap artifacts while keeping warm frame time lean.
    float minObsDist = 100.0;
    float obsProxSmooth = 0.0;
    float waterDepth = 100.0;
    float windwardHit = 0.0;
    float enclosed = 0.0;
    float2 obsDirAccum = float2(0.0, 0.0);
    float stormFactor = smoothstep(7.0, 20.0, i.wind_speed);
    float probeRadius = lerp(1.9, 4.8, stormFactor);
    if (edgeDist < max(i.size * 1.15, 145.0) && fpGeo < 0.48) {
        float3 P = ctx.POSITION;
        // 1. Vertical downward depth probe: catches shallow reefs, sloping beaches, and submerged hulls.
        TraceHit downHit = trace(P + float3(0.0, -0.03, 0.0), float3(0.0, -1.0, 0.0), 0.01, 6.0);
        if (downHit.hit && downHit.object_id != ctx.object_id) {
            waterDepth = downHit.distance;
        }
        // 2. 4-way smoothly swirled waterline probe: catches rocks, cliffs, breakwaters, hulls, buoys, barrels.
        float3 probeOrigin = P + float3(0.0, 0.08, 0.0);
        float swirl = ocean_noised2(P.xz * 0.42 + float2(4.7, 9.3)).x * (OCEAN_TAU * 0.25);
        float hitCount = 0.0;
        float proxWeightSum = 0.0;
        float windwardAccum = 0.0;
        for (int k = 0; k < 4; ++k) {
            float ang = i.wind_direction + swirl + float(k) * (OCEAN_TAU * 0.25);
            float ca = cos(ang), sa = sin(ang);
            float3 rayDir = normalize(float3(ca, 0.07, sa));
            TraceHit h = trace(probeOrigin, rayDir, 0.02, probeRadius);
            bool validObs = h.hit && h.object_id != ctx.object_id
                && !(h.geometric_normal.y > 0.88 && abs(h.position.y - P.y) < 0.30);
            if (validObs) {
                hitCount += 1.0;
                float rProx = 1.0 - smoothstep(0.0, probeRadius, h.distance);
                float w = rProx * rProx;
                proxWeightSum += w;
                obsDirAccum += float2(ca, sa) * w;
                if (h.distance < minObsDist) {
                    minObsDist = h.distance;
                }
                float2 nXZ = h.geometric_normal.xz;
                float nLen = length(nXZ);
                if (nLen > 1e-3) {
                    float2 outN = nXZ / nLen;
                    if (dot(outN, float2(ca, sa)) > 0.0) outN = -outN;
                    windwardAccum += saturate(dot(outN, -wdir)) * w;
                }
            }
        }
        enclosed = hitCount * 0.25;
        if (proxWeightSum > 1e-4) {
            obsProxSmooth = saturate(sqrt(proxWeightSum * 0.65));
            windwardHit = windwardAccum / proxWeightSum;
            float dLen = length(obsDirAccum);
            if (dLen > 1e-4) obsDirAccum /= dLen;
        }
    }

    // Contact meniscus & radiating reflected capillary ripples around piercing hulls, buoys, rocks.
    if (minObsDist < 2.0) {
        float rippleEnv = exp(-minObsDist * 1.45) * (1.0 - smoothstep(0.14, 0.55, fpGeo));
        float rippleFreq = lerp(12.0, 6.8, stormFactor);
        float ripplePhase = minObsDist * rippleFreq - t * lerp(3.4, 5.2, stormFactor);
        float rippleSlope = cos(ripplePhase) * rippleEnv * lerp(0.13, 0.19, stormFactor);
        microSlope += obsDirAccum * rippleSlope;
        if (stormFactor > 0.05) {
            float turbEnv = (1.0 - smoothstep(0.0, 2.0, minObsDist)) * stormFactor * (0.45 + 0.55 * windwardHit);
            float3 ch1 = ocean_noised2(ctx.POSITION.xz * 1.9 + float2(-t * 2.4, t * 2.1));
            float3 ch2 = ocean_noised2(ctx.POSITION.xz * 5.0 + float2(t * 3.1, -t * 2.8));
            microSlope += (ch1.yz * 0.24 + ch2.yz * 0.15) * turbEnv * (1.0 - smoothstep(0.14, 0.55, fpGeo));
        }
    }

    float3 n0 = normalize(ctx.NORMAL);
    float3 slope3 = float3(microSlope.x, 0.0, microSlope.y);
    float3 wNormal = normalize(n0 - (slope3 - n0 * dot(slope3, n0)));
    float waterRough = clamp(sqrt(0.0045 * 0.0045 + 0.46 * unresVar), 0.0045, 0.32);

    // Organic multi-layer foam: strongly domain-warped cellular lace + 3-scale frothy bubble erosion
    // + organically meandering Beaufort Langmuir windrows + automatic obstacle/shoreline surf collars.
    float rawFoam = saturate(read_attribute(i.foam, ctx).value) * i.foam_scale;
    float drift = clamp(0.075 * i.wind_speed, 0.35, 2.6);
    float2 advected = float2(along - t * drift * 0.35, across);

    // Obstacle-contact waterline foam collar + shallow-reef swash surf (general for ANY obstacle!).
    float contactFoam = 0.0;
    float contactChurn = 0.0;
    if (minObsDist < probeRadius || waterDepth < 1.6) {
        float2 cWarp = float2(
            ocean_fbm2(ctx.POSITION.xz * 0.55 + float2(7.1, 13.3) - wdir * (t * 0.32)) - 0.5,
            ocean_fbm2(ctx.POSITION.xz * 0.55 + float2(29.4, 5.8) - wdir * (t * 0.28)) - 0.5
        );
        float collarWidth = lerp(0.38, 3.2, stormFactor) * (0.72 + 0.65 * windwardHit);
        // Blend exact closest distance with smooth 4-ray proximity to eliminate jagged corner seams.
        float dEff = lerp(minObsDist, (1.0 - obsProxSmooth) * probeRadius, 0.35);
        float dWarped = max(0.0, dEff + cWarp.x * collarWidth * 0.65);
        float collarProx = 1.0 - smoothstep(0.03, collarWidth, dWarped);
        float waveWash = lerp(0.78, smoothstep(-0.85, 1.55, ctx.POSITION.y + collarProx * 0.70), stormFactor);
        float collarBreak = smoothstep(0.32, 0.72, ocean_fbm2(ctx.POSITION.xz * lerp(3.2, 0.85, stormFactor) - wdir * (t * 0.45)));
        // Keep calm harbour meniscus broken into patchy organic bubble wisps (never a uniform outline!),
        // stronger on active windward wave lap and dropping cleanly to zero in calm sheltered pockets.
        float calmPatch = smoothstep(0.38, 0.64, ocean_fbm2(ctx.POSITION.xz * 1.45 + float2(14.2, -8.7) - wdir * (t * 0.22)));
        float calmMeniscus = (1.0 - smoothstep(0.02, 0.34, max(0.0, minObsDist + cWarp.y * 0.24))) * collarBreak * (0.25 + 0.75 * calmPatch);
        // Keep storm surf ragged and frothy (not an opaque solid mat) so lacy foam breakup stays visible.
        float stormSurf = collarProx * waveWash * (0.28 + 0.72 * collarBreak) * lerp(0.55, 0.88, stormFactor);
        float shelfSwash = (1.0 - smoothstep(0.05, lerp(0.45, 1.55, stormFactor), waterDepth + cWarp.y * 0.38))
            * waveWash * (0.32 + 0.68 * collarBreak) * lerp(0.48, 0.84, stormFactor);
        contactFoam = saturate(max(max(calmMeniscus * 0.78, stormSurf), shelfSwash));
        contactChurn = saturate(max(collarProx * stormFactor * (0.50 + 0.50 * windwardHit), shelfSwash * 0.90));
    }

    // Organically meandering, broken Beaufort 7-10 Langmuir windrows (foamy wind-driven filaments
    // trailing off breaking crests rather than continuous painted ribbons across calm troughs).
    float galeFactor = smoothstep(13.0, 21.0, i.wind_speed);
    float farFoamFade = 1.0 - smoothstep(1.2, 6.0, fpGeo);
    float windrowDrive = 0.0;
    float farWhitecaps = 0.0;
    if (galeFactor > 1e-3 && farFoamFade > 1e-3) {
        float acrossWarp = across + (ocean_fbm2(advected * 0.052 + float2(7.3, 19.1)) - 0.5) * 6.4;
        float alongWarp = along + (ocean_fbm2(advected * 0.048 + float2(31.4, 5.8)) - 0.5) * 4.8;
        float windrowA = ocean_fbm2(float2(alongWarp * 0.068 - t * drift * 0.16, acrossWarp * 0.52));
        float windrowB = ocean_fbm2(float2(alongWarp * 0.18 - t * drift * 0.22, acrossWarp * 1.45 + 7.1));
        float alongBreak = smoothstep(0.37, 0.61, ocean_fbm2(float2(alongWarp * 0.22 - t * drift * 0.26, acrossWarp * 0.58 + 17.3)));
        float ribbon = smoothstep(0.47, 0.62, windrowA) * smoothstep(0.42, 0.60, windrowB) * alongBreak;
        float crestGate = saturate(0.14 + smoothstep(0.03, 0.28, rawFoam) * 0.86 + smoothstep(0.15, 1.75, ctx.POSITION.y) * 0.38 + farCrestMask * 0.45);
        windrowDrive = galeFactor * ribbon * crestGate * 0.58 * farFoamFade;
        if (farHandoff > 1e-3) {
            float farPatch = smoothstep(0.44, 0.67, ocean_fbm2(rest * 0.024 - wdir * (t * 0.16)));
            farWhitecaps = farHandoff * farFoamFade * galeFactor * smoothstep(0.22, 0.62, farCrestMask) * farPatch * 0.52;
        }
    }

    float totalDrive = saturate(max(max(rawFoam, max(windrowDrive, farWhitecaps) * i.foam_scale), contactFoam * i.foam_scale));

    // Only evaluate expensive multi-scale Voronoi foam lace and micro-relief where foam exists!
    float foamW = 0.0;
    float subChurn = 0.0;
    float bubbleGrain = 0.5;
    float thickCrest = 0.0;
    float3 foamNormal = wNormal;
    if (totalDrive > 0.02 || contactChurn > 0.02) {
        float2 warpMacro = float2(
            ocean_fbm2(advected * 0.22 + float2(3.1, 7.4)) - 0.5,
            ocean_fbm2(advected * 0.22 + float2(19.3, 11.2)) - 0.5
        ) * 2.4;
        float2 warpTurb = float2(
            ocean_fbm2(advected * 1.45 + float2(41.7, 13.5)) - 0.5,
            ocean_fbm2(advected * 1.45 + float2(7.9, 61.2)) - 0.5
        ) * 0.72;
        float2 foamCoord = advected + warpMacro + warpTurb;

        float frothMacro = ocean_fbm2(foamCoord * 0.45 + float2(11.3, 6.7));
        float frothMed = ocean_fbm2(foamCoord * 1.95 + float2(4.2, 9.8));
        float frothFine = ocean_fbm2(foamCoord * 6.8 + float2(23.1, 17.4));
        float frothMicro = ocean_noised2(foamCoord * 24.0 + float2(51.3, 83.7)).x;
        float wFine = 1.0 - smoothstep(0.18, 1.10, fpGeo);
        float wMicro = 1.0 - smoothstep(0.04, 0.28, fpGeo);
        bubbleGrain = lerp(0.5, frothMacro, 1.0 - smoothstep(6.0, 28.0, fpGeo)) * 0.22
                    + lerp(0.5, frothMed, 1.0 - smoothstep(1.4, 7.0, fpGeo)) * 0.34
                    + lerp(0.5, frothFine, wFine) * 0.28
                    + lerp(0.5, frothMicro, wMicro) * 0.16;

        float eCoarse = ocean_voronoi_edge(float2(foamCoord.x * 0.38, foamCoord.y * 0.80));
        float eFine = ocean_voronoi_edge(foamCoord * 1.55 + float2(11.7, 5.3));
        float webCoarse = lerp(0.42, exp(-eCoarse * 4.4), 1.0 - smoothstep(1.8, 9.5, fpGeo));
        float webFine = lerp(0.35, exp(-eFine * 4.0), wFine);
        float webOrganic = saturate(webCoarse * 0.65 + webFine * 0.52 + (frothFine - 0.5) * 0.58 * wFine) * (0.35 + 0.88 * bubbleGrain);

        // Keep both crest foam and obstacle contact foam frothy & lacy (never an opaque smooth blanket).
        float crestSignal = max(rawFoam, contactFoam * 0.72) * 1.12
                          + (frothMacro - 0.5) * 0.30
                          + (frothMed - 0.5) * 0.50
                          + (frothFine - 0.5) * 0.36 * wFine
                          + (frothMicro - 0.5) * 0.20 * wMicro;
        thickCrest = smoothstep(0.54, 0.74, crestSignal);
        float laceCutoff = lerp(0.86, 0.18, saturate(totalDrive * 1.22));
        float organicLace = smoothstep(laceCutoff - 0.09, laceCutoff + 0.09, webOrganic) * smoothstep(0.05, 0.22, totalDrive);
        float flecks = smoothstep(0.68, 0.84, frothFine * 0.52 + frothMicro * 0.48) * smoothstep(0.07, 0.36, totalDrive) * wFine;
        foamW = saturate(max(thickCrest, max(organicLace, flecks * 0.85)));

        subChurn = saturate(max(
            smoothstep(0.05, 0.46, totalDrive) * (0.45 + 0.55 * frothMed),
            contactChurn * (0.55 + 0.45 * frothMed)
        ) * (1.0 - foamW * 0.70));

        float fBumpFade = 1.0 - smoothstep(0.06, 0.95, fpGeo);
        if (fBumpFade > 1e-3 && foamW > 1e-3) {
            float3 fndM = ocean_noised2(foamCoord * 4.2 + float2(4.2, 9.8));
            float3 fndF = ocean_noised2(foamCoord * 16.0 + float2(29.4, 11.7));
            float2 fSlope = (fndM.yz * 0.20 + fndF.yz * 0.14) * (0.55 + 0.90 * thickCrest) * fBumpFade;
            float3 fGrad = float3(wdir.x, 0.0, wdir.y) * fSlope.x + float3(wperp.x, 0.0, wperp.y) * fSlope.y;
            foamNormal = normalize(wNormal - (fGrad - wNormal * dot(fGrad, wNormal)));
        }
    }

    // Depth-aware ocean optics: deep ink-navy open sea vs olive-emerald shallow coastal water.
    float localShallow = 1.0 - smoothstep(0.25, 4.8, waterDepth);
    float coastal = max(1.0 - smoothstep(12.0, 55.0, i.depth), localShallow * 0.85);
    float3 autoDeep = lerp(float3(0.0016, 0.0088, 0.0175), float3(0.0055, 0.0260, 0.0235), coastal);
    float3 autoScatter = lerp(float3(0.022, 0.150, 0.145), float3(0.062, 0.240, 0.118), coastal);
    float3 deepCol = i.deep_color.x >= 0.0 ? i.deep_color : autoDeep;
    float3 scatterCol = i.scatter_color.x >= 0.0 ? i.scatter_color : autoScatter;

    // Subtle waterline ambient darkening right underneath hulls/overhangs/quay walls.
    // Open single-sided ocean sheets cannot enclose random-walk SSS (walks escape downward and trip
    // subsurface_walk_cap), so fold volumetric wave-crest and aerated-churn in-scattering directly
    // into the dielectric diffuse body underneath the Fresnel mirror surface.
    float waterlineAO = 1.0 - 0.42 * enclosed * (1.0 - smoothstep(0.05, 1.4, minObsDist)) * (1.0 - foamW);
    float crestThin = smoothstep(0.20, 1.8, ctx.POSITION.y) * smoothstep(0.07, 0.38, length(n0.xz));
    float3 crestTint = lerp(deepCol, scatterCol * (0.68 + 0.24 * coastal), crestThin) * waterlineAO;
    float3 churnTint = lerp(float3(0.044, 0.168, 0.175), float3(0.072, 0.205, 0.155), coastal);

    Closure water = {};
    water.base_color = lerp(crestTint, churnTint, subChurn);
    water.base_weight = 1.0;
    water.base_metalness = 0.0;
    water.specular_ior = 1.333;
    water.specular_weight = 1.0;
    water.specular_roughness = clamp(waterRough + 0.035 * subChurn, 0.0045, 0.42);
    water.subsurface_weight = 0.0;
    water.geometry_normal = wNormal;

    // Energy-conserving crisp aerated white foam (never smoky, never self-lit, porous relief,
    // zero open-sheet subsurface walk-cap overhead).
    Closure foamC = {};
    float foamTone = saturate(0.28 + 0.44 * bubbleGrain + 0.28 * thickCrest);
    foamC.base_color = lerp(float3(0.72, 0.79, 0.82), float3(0.93, 0.95, 0.96), foamTone);
    foamC.base_weight = 1.0;
    foamC.specular_ior = 1.333;
    foamC.specular_weight = 0.09;
    foamC.specular_roughness = lerp(0.74, 0.90, foamTone);
    foamC.coat_weight = 0.06;
    foamC.coat_roughness = 0.22;
    foamC.coat_ior = 1.333;
    foamC.subsurface_weight = 0.0;
    foamC.geometry_normal = foamNormal;

    return mix_closure(water, foamC, foamW);
}
