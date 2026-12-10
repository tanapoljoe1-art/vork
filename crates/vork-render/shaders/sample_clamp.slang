import vork_constants;
import output_diagnostics;
// Path contribution clamp shared by every radiance accumulation site.
// Cycles film clamp: mean absolute RGB, with one scale to preserve hue.
// A non-finite contribution (an infinite light sample, or inf*0 = NaN) is
// dropped as zero: one bad sample must not make the pixel, and so the frame,
// non-finite. Finite contributions are unchanged.
// Aggregate clamp result shared with callers that distribute the same clamp
// across constituent source records (such as light groups). A scale alone
// cannot express a dropped non-finite vector because raw * 0 remains NaN when
// any component of raw is infinite or NaN.
public struct ClampedSample {
    public float3 value;
    public float scale;
    public bool valid;
};

public ClampedSample clamp_sample_result(float3 value, float limit, inout uint dropped) {
    float brightness = dot(abs(value), float3(1. / 3.));
    bool valid = isfinite(brightness);
    if (!valid) {
        dropped++;
        // Keep the final multiply outside the branch so finite contributions
        // can retain the accumulator's multiply-add contraction.
        value = float3(0.);
        brightness = 0.;
    }
    float scale = select(valid, select(limit > 0. && brightness > limit, limit / select(brightness > 0., brightness, 1.), 1.), 0.);
    ClampedSample result;
    result.value = value * scale;
    result.scale = scale;
    result.valid = valid;
    return result;
}

public float3 clamp_sample(float3 value, float limit, inout uint dropped) {
    return clamp_sample_result(value, limit, dropped).value;
}

// Flush one path's total only when it dropped a contribution. Keeping buffer
// atomics out of clamp_sample lets finite clamps remain ordinary arithmetic.
public void record_dropped_light_samples(RWStructuredBuffer<uint> diagnostics, uint dropped) {
    if(dropped!=0u) {add_counter64(diagnostics,REG_DROPPED_LIGHT_SAMPLES_WORD,dropped);}
}


// A BSDF or phase continuation reaches the emitter one vertex later than
// the competing direct-light sample from the same scattering event.
public float emitter_hit_limit(uint bounce, float2 limits) {
    return bounce <= 1u ? limits.x : limits.y;
}
