import vork_constants;

// One 16-byte record per receiver, then two per 2x2 receiver tile.
// The prefix stores pilot mean (negative when inactive), beauty visibility
// variance, signed beauty count (positive for direct consumers), and the
// within-receiver unbiased pilot sample variance.
// The tail stores full-radiance and continuation-residual winners as (point, score).
struct GiGuideRecord {
    // Scalar members let beauty update variance/count while its neighbors read
    // the pilot mean, without writing back the whole record.
    float x;
    float y;
    float z;
    float w;

    float4 point() { return float4(x, y, z, w); }
};

GiGuideRecord gi_guide_record(float4 value) {
    return {value.x, value.y, value.z, value.w};
}

uint gi_receiver_index(uint2 cell, uint width) {
    return cell.y * width + cell.x;
}

uint gi_pilot_index(uint2 cell, uint2 size) {
    let tile = cell / 2u;
    let tile_width = (size.x + 1u) / 2u;
    return size.x * size.y + 2u * (tile.y * tile_width + tile.x);
}

void gi_record_pilot(inout float4 learned, inout float4 budget, float3 hit, float value, float covered_emission) {
    if (value > learned.w) learned = float4(hit, value);
    let residual = value - covered_emission;
    if (residual > budget.w) budget = float4(hit, residual);
}

float gi_budget_score(float4 budget, float3 position, float3 normal) {
    let delta = budget.xyz - position;
    let distance2 = dot(delta, delta);
    return distance2 > 0. ? budget.w * max(dot(normal, delta * rsqrt(distance2)), 0.) : 0.;
}

float gi_pilot_variance(float sum, float sum_sq, float count) {
    if (count <= 1.) return 0.;
    let mean = sum / count;
    let second = sum_sq / count;
    return max(second - mean * mean, 0.) * (count / (count - 1.));
}

void gi_accumulate_pilot_cell(GiGuideRecord observation, inout float mean, inout float variance, inout float active_cells) {
    if (observation.x < 0.) return;
    mean += observation.x;
    variance += observation.w;
    active_cells += 1.;
}

bool gi_pilot_needs_samples(float mean, float variance, float peak, float baseline, uint base_rays) {
    // Forecast variance of the mean at the cheaper budget relative to total
    // receiver illumination. The residual discovery peak also catches bright
    // patches missed by the cosine pilot rays.
    let signal = mean + max(baseline, 0.);
    return max(variance, 0.) * REG_GI_CONCENTRATION > float(base_rays) * max(signal * signal, 1.e-24) ||
        peak > REG_GI_CONCENTRATION * max(signal, 1.e-12);
}

float3 gi_receiver_direction(bool light_pilot, float3 direction, float3 hit, float3 receiver) {
    return light_pilot ? normalize(hit - receiver) : direction;
}

float gi_continuation_pdf(float3 normal, float3 receiver_direction, float weight) {
    return weight > 0. ? max(dot(normal, receiver_direction), 0.) / (REG_PI * weight) : 0.;
}
