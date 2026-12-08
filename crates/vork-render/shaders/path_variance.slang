import path_moment;
[[vk::binding(0,0)]] RWStructuredBuffer<PathMoment> moments : register(u0);
struct AdaptiveConfig {
    uint2 size;
    uint cap;
    float threshold;
    uint checkpoint;
};
[[vk::binding(1,0)]] ConstantBuffer<AdaptiveConfig> config : register(b1);

groupshared int quiet_balance[2];
groupshared uint sparse_phases;

// A binary silhouette has weighted central moment a*(1-a), even if both
// hits and misses return black. Use the same effective count as color.
float coverage_power(PathMoment m) {
    let a = saturate(m.mean.w);
    if (a == 0. || a == 1.) return 0.;
    return (1. - a) / (a * (1. - m.squared_weights));
}

// Within a 24x24 region, each checkerboard contributes up to 288 pilots.
// Check for quiet peers alongside a poorly observed tail before any peer can
// retire. Keep that decision through later checks, including after monitors
// accumulate enough samples that the original tail no longer stands out.
void test_support(uint2 xy, uint lane) {
    if (lane < 2u) quiet_balance[lane] = 0;
    if (lane == 0u) sparse_phases = 0u;
    GroupMemoryBarrierWithGroupSync();
    let phase = (xy.x + xy.y) & 1u;
    let threshold_sq = config.threshold * config.threshold;
    // Keep the quiet-peer classification stable when a profile asks for less error.
    let quiet_power = float(path_pilot_count(config.cap)) * (quiet_peer_tolerance * quiet_peer_tolerance);
    let cap_power = float(config.cap) * threshold_sq;
    int balance = 0;
    bool tail = false;
    for (int dy = -8; dy <= 8; dy += 8) {
        for (int dx = -8; dx <= 8; dx += 8) {
            let p = int2(xy) + int2(dx, dy);
            if (any(p < 0) || any(p >= int2(config.size))) continue;
            let peer = moments[uint(p.y) * config.size.x + uint(p.x)];
            let power = path_relative_variance(peer);
            let mean_power = path_color_power(peer.mean.xyz);
            let unsupported = peer.color_variance > (float(peer.count) / 4. - 1.) * mean_power;
            balance += power <= quiet_power ? 1 : -1;
            tail = tail || (unsupported && power > cap_power);
        }
    }
    InterlockedAdd(quiet_balance[phase], balance);
    if (tail) InterlockedOr(sparse_phases, 1u << phase);
    GroupMemoryBarrierWithGroupSync();
    if (any(xy >= config.size)) return;
    let opposite = 1u - phase;
    let pixel = xy.y * config.size.x + xy.x;
    let pilot = moments[pixel];
    // A black pilot gives no evidence about the rate of its first light hit.
    // Adjacent pilots can see that tail even when most of them are noisy.
    let unlit = pilot.color_variance == 0. && all(pilot.mean.xyz == 0.);
    let sparse = (sparse_phases & (1u << opposite)) != 0u && (unlit || quiet_balance[opposite] >= 0);
    if (path_monitor(xy)) {
        // A perfectly quiet pilot cannot estimate the rate of a later event.
        let quiet = pilot.color_variance == 0. && coverage_power(pilot) == 0.;
        // A finite sentinel keeps its moments updating for late color events.
        moments[pixel].tail_fraction = quiet ? -1. : 1.;
    } else {
        moments[pixel].tail_fraction = sparse ? asfloat(0x7f800000u) : 0.;
    }
}

// Monitors always trace, so their late evidence is independent of both
// checkerboards. Use the same surrounding tiles as the common support check.
groupshared uint late_support;
void recheck_monitors(uint2 xy, uint lane) {
    if (lane == 0u) late_support = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (path_monitor(xy)) {
        bool found = false;
        for (int y = -8; y <= 8; y += 8) {
            for (int x = -8; x <= 8; x += 8) {
                let p = int2(xy) + int2(x,y);
                if (any(p < 0) || any(p >= int2(config.size))) continue;
                let m = moments[uint(p.y) * config.size.x + uint(p.x)];
                found = found || m.color_variance < 0. || (m.tail_fraction < 0. && coverage_power(m) > 0.);
            }
        }
        if (found) InterlockedOr(late_support, 1u);
    }
    GroupMemoryBarrierWithGroupSync();
}
[shader("compute")][numthreads(8,8,1)]
void reduce(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    if (config.checkpoint == 0u) {
        test_support(tid.xy, lane);
        return;
    }
    recheck_monitors(tid.xy, lane);
    if (tid.x >= config.size.x || tid.y >= config.size.y) return;
    let pixel = tid.y * config.size.x + tid.x;
    let m = moments[pixel];
    if (path_monitor(tid.xy) || isinf(m.tail_fraction)) return;
    if (late_support != 0u || m.color_variance < 0.) {
        moments[pixel].tail_fraction = asfloat(0x7f800000u);
        return;
    }
    let budget = path_required_samples(max(path_relative_variance(m), coverage_power(m)), config.cap, config.threshold);
    moments[pixel].tail_fraction = path_tail_fraction(config.cap, config.checkpoint, m.squared_weights, budget);
}
