// Free-flight estimator over the shared point/domain service. Majorants and
// real/null-event weights are estimator state; all distances are world metres.
import vork_constants;
import vork_medium_point;
// Outward addition for nonnegative extinction bounds. Promote subnormals
// before arithmetic so optional GPU flush-to-zero cannot erase a bound.
float medium_majorant_normalize(float value) {
    let bits=asuint(value);
    return bits>0u && bits<0x00800000u ? asfloat(0x00800000u) : value;
}
float medium_majorant_add(float a,float b) {
    a=medium_majorant_normalize(a);b=medium_majorant_normalize(b);
    if(a==0.) {return b;}if(b==0.) {return a;}
    let sum=a+b;return isfinite(sum) ? asfloat(asuint(sum)+1u) : sum;
}
float medium_sample_majorant(float3 absorption,float3 scattering) {
    return max(medium_majorant_add(absorption.x,scattering.x),max(
        medium_majorant_add(absorption.y,scattering.y),
        medium_majorant_add(absorption.z,scattering.z)));
}
// Scale before adding when the sum of finite channels could overflow.
float medium_channel_mean(float3 density) {
    if(max(density.x,max(density.y,density.z)) > REG_FP32_MAX*.25) {
        let scaled=density*.25;
        return (scaled.x+scaled.y+scaled.z)*(4./3.);
    }
    return (density.x+density.y+density.z)/3.;
}
struct PathFreeFlight {
    float distance;
    float pdf;
    float3 weight; // RGB transmittance divided by the sampled distance measure, in log_scale units.
    float log_scale; // Shared logarithmic rate unit for collision pdf/weight (0 for ordinary units).
    float sampled_sigma;
    float optical;
    bool event;
};
PathFreeFlight medium_free_flight(float3 extinction,float limit,float2 u,bool infinite=false) {
    let channel=min(uint(u.x*3.),2u);
    let sigma=extinction[channel];
    let optical=-log(1.-u.y);
    let distance=sigma>0. ? optical/sigma : REG_FP32_MAX;
    PathFreeFlight result={};result.event=infinite ? sigma>0. : distance<limit;
    result.distance=result.event ? distance : limit;
    result.sampled_sigma=sigma;
    result.optical=optical;
    if(result.event && !isfinite(distance)) {result.weight=float3(0.);return result;}
    if(!result.event) {
        let transmission=infinite ? medium_infinite_transmittance(extinction) : exp(-extinction*limit);
        result.pdf=medium_channel_mean(transmission);
        result.weight=result.pdf>0. ? transmission/result.pdf : float3(0.);
        return result;
    }
    // Compute optical depth from ratios (extinction/sigma)*optical so subnormal
    // distances do not flush to zero before attenuation on FTZ GPUs.
    let tau=optical>0. ? (extinction/sigma)*optical : float3(0.);
    let transmission=exp(-tau);
    // Uniform spectral-channel mixture, including zero-extinction channels.
    // Collision density and boundary survival are different measures.
    let max_ext=max(extinction.x,max(extinction.y,extinction.z));
    if(max_ext<1e18 && sigma>1e-18) {
        let density=extinction*transmission;
        result.pdf=medium_channel_mean(density);
        result.weight=result.pdf>0. ? transmission/result.pdf : float3(0.);
        return result;
    }
    // Keep collision density in a shared logarithmic unit at either end of the
    // float range so neither density nor weight flushes to zero or overflows.
    let neg_inf=asfloat(0xff800000u);
    let positive=extinction>float3(0.);
    let safe_ext=select(positive,extinction,float3(1.));
    let log_density=select(positive,log(safe_ext)-tau,float3(neg_inf));
    let peak_log=max(log_density.x,max(log_density.y,log_density.z));
    if(abs(peak_log)<40.) {
        let density=select(positive,exp(log_density),float3(0.));
        result.pdf=medium_channel_mean(density);
        result.weight=result.pdf>0. ? transmission/result.pdf : float3(0.);
        return result;
    }
    // Keep medium_rescale(scattering, log_scale) finite for every channel.
    result.log_scale=max(peak_log,log(max_ext)-80.);
    let density=select(positive,exp(log_density-result.log_scale),float3(0.));
    result.pdf=medium_channel_mean(density);
    result.weight=result.pdf>0. ? transmission/result.pdf : float3(0.);
    return result;
}

// A collision rate and its point coefficients share a logarithmic unit.
float3 medium_rescale(float3 value, float log_scale) {
    if (log_scale == 0.) return value;
    let magnitude = abs(value);
    let nonzero = magnitude > float3(0.);
    let safe = select(nonzero, magnitude, float3(1.));
    return select(nonzero, sign(value)*exp(log(safe)-log_scale), float3(0.));
}
float3 medium_scaled_density(float3 amplitude, float log_density, float log_scale) {
    let positive = amplitude > float3(0.);
    let safe = select(positive, amplitude, float3(1.));
    return select(positive, exp(log(safe)+(log_density-log_scale)), float3(0.));
}
struct MediumRate {
    float scaled;
    float log_scale;
    [mutating] void add_log(float log_rate) {
        if (log_rate == asfloat(0xff800000u)) return;
        if (scaled == 0.) {
            scaled=1.;log_scale=log_rate;
        } else if (log_rate > log_scale) {
            scaled=1.+scaled*exp(log_scale-log_rate);log_scale=log_rate;
        } else {
            scaled+=exp(log_rate-log_scale);
        }
    }
};
float3 medium_collision_ratio(float3 extinction, MediumRate rate) {
    // A channel cannot exceed the proposal bound. Clamp arithmetic noise at 1.
    return min(extinction/rate.scaled,float3(1.));
}

// Inverse integrated exponential extinction, in world metres. The small-ratio
// expansion uses a precision-derived switch, not a transport distance cutoff.
// Negative means the process survives forever. Positive infinity is a real
// event outside the representable coordinate range.
float medium_log_distance(float log_sigma,float slope,float optical) {
    if(log_sigma==asfloat(0xff800000u)) {return -1.;}
    let log_distance=log(optical)-log_sigma;
    if(slope==0.) {return exp(log_distance);}
    let log_ratio=log(abs(slope))+log_distance;
    if(log_ratio<log(sqrt(REG_FP32_EPSILON))) {
        let ratio=exp(log_ratio);
        return exp(log_distance)*(1.-sign(slope)*ratio*.5);
    }
    if(slope<0.) {
        if(log_ratio>=0.) {return -1.;}
        return log(1.-exp(log_ratio))/slope;
    }
    return (max(log_ratio,0.)+log(1.+exp(-abs(log_ratio))))/slope;
}
