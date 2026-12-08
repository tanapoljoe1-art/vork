import vork_sampling;
public struct PathMoment {
    public float4 mean;
    // Weighted central moment. A negative sign records a late fluctuation.
    public float color_variance;
    public uint count;
    public float squared_weights;
    // Ordinary density is in [0,1]. Infinity protects a rare-event region;
    // -1 tags an always-traced monitor whose common pilot was constant.
    public float tail_fraction;
};
public uint path_pilot_count(uint cap) {return max(16u,uint(sqrt(float(cap))));}

public bool path_monitor(uint2 p) { return (p.x & 3u) == ((p.y >> 2u) & 1u) && (p.y & 3u) == 1u; }

// Squared RGB distance preserves chromatic fluctuations at constant luminance.
public float path_color_power(float3 rgb) { return dot(rgb, rgb); }

public float path_relative_variance(PathMoment m) {
    let mean_power = path_color_power(m.mean.xyz);
    let variance = abs(m.color_variance) / (1. - m.squared_weights);
    return variance == 0. ? 0. : variance / mean_power;
}

// At a checkpoint the completed blocks represent exactly prefix planes.
// A remaining plane drawn with probability f contributes 1/f fixed planes.
// Bounding the sum of squared final weights by 1/n gives this density.
public float path_tail_fraction(uint cap, uint prefix, float squared_weights, float required) {
    let remaining = float(cap - prefix);
    let available = float(cap) * (float(cap) / required) - float(prefix) * float(prefix) * squared_weights;
    return remaining / max(remaining, available);
}
struct TailSelection { bool selected; float weight; };
TailSelection path_tail_selection(uint2 xy, uint index, uint cap, float fraction, uint seed) {
    let pilot = path_pilot_count(cap);
    let checkpoint = pilot << firstbithigh(index / pilot);
    let span = min(checkpoint, cap - checkpoint);
    let offset = index - checkpoint;
    // Split a truncated checkpoint interval into power-of-two blocks.
    let block = 1u << firstbithigh(span ^ offset);
    let local = offset & (block - 1u);
    let start = index - local;
    // A quiet pilot can miss a rare event. In the full exposure, a later
    // observation must never outweigh one draw in the original pilot mean.
    let minimum = max((block * pilot + cap - 1u) / cap, uint(ceil(sqrt(float(block)))));
    let draws = clamp(uint(ceil(float(block) * fraction)), minimum, block);
    // Group draws into aligned Sobol prefixes. A fixed stride can alias the
    // film-position strata, especially for a narrow opening. Rotate whole
    // runs uniformly: every plane still has inclusion probability draws/block.
    let run = draws & (0u - draws);
    let shift = screen_ray_hash(xy, start, seed ^ 0x876fec95u) & (block - run);
    let wrapped = uint(max(int(shift + draws) - int(block), 0));
    let rank = min(local + 1u, wrapped) + uint(clamp(int(local + 1u) - int(shift), 0, int(draws)));
    TailSelection result;
    result.selected = ((local - shift) & (block - 1u)) < draws;
    // Each selected plane represents block/draws fixed-cap planes. At block
    // end their expected sum is the fixed sum even conditional on the pilot.
    result.weight = float(block) / float(start * draws + rank * block);
    return result;
}
public bool path_selected(uint2 xy, uint index, PathMoment m, uint cap, uint seed) {
    if (index < path_pilot_count(cap) || abs(m.tail_fraction) >= 1.) return true;
    return path_tail_selection(xy, index, cap, m.tail_fraction, seed).selected;
}
public float path_sample_weight(uint2 xy, uint index, PathMoment m, uint cap, uint seed) {
    if (index < path_pilot_count(cap) || abs(m.tail_fraction) >= 1.)
        return 1. / float(index + 1u);
    return path_tail_selection(xy, index, cap, m.tail_fraction, seed).weight;
}

public static const float quiet_peer_tolerance = 0.01;

// For independent draws the relative variance of their mean is v/n.
public float path_required_samples(float relative_variance, uint cap, float threshold) {
    if (relative_variance <= 0.) return float(path_pilot_count(cap));
    if (threshold == 0.) return float(cap);
    return clamp(relative_variance / (threshold * threshold), float(path_pilot_count(cap)), float(cap));
}
