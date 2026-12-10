#ifdef VORK_PATH_SAMPLING_CONTEXT
bool begin_path_sample(bool adaptive,uint2 xy,uint width,uint height,uint index,uint seed,out PathMoment moment) {
    let pixel=xy.y*width+xy.x;
    moment = {};
    if (!adaptive) return true;
    if (index == 0u) return true;
    moment = path_moments[pixel];
    if (path_selected(xy, index, moment, uint(frame.temporal.y), seed)) return true;
    // Each skipped exposure plane contributes this pixel's own admitted mean.
    // Monitor values influence future allocation only, never another pixel's film.
    path_output[xy] = moment.mean;
    if (path_settings.environment.w != 0u) {
        let scale = float(index + 1u) / float(index);
        store_path_guide(pixel, 0u, load_path_guide(pixel, 0u) * scale);
        var normal = load_path_guide(pixel, 1u);
        normal.xyz *= scale;
        store_path_guide(pixel, 1u, normal);
    }
    return false;
}
float4 finish_path_sample(uint pixel, uint index, float4 value, PathMoment moment, uint seed) {
    let delta = value - moment.mean;
    let width = path_image_size().x;
    let xy = uint2(pixel % width, pixel / width);
    let weight = path_sample_weight(xy, index, moment, uint(frame.temporal.y), seed);
    moment.count++;
    moment.mean += delta * weight;
    path_moments[pixel].count = moment.count;
    let pilot = path_pilot_count(uint(frame.temporal.y));
    if (index < pilot || !isinf(moment.tail_fraction)) {
        let delta_power = path_color_power(delta.xyz);
        let variance = abs(moment.color_variance);
        // Weighted Welford update for the same observations and weights as the film.
        let next = max(0., (1. - weight) * (variance + weight * delta_power));
        let rest = 1. - weight;
        path_moments[pixel].squared_weights = rest * rest * moment.squared_weights + weight * weight;
        // Retain a newly discovered fluctuation from an exactly constant pilot
        // until the checkpoint, so every draw in the current block keeps its weight.
        let late = index >= pilot && (moment.color_variance < 0. || (variance == 0. && delta_power > 0.));
        path_moments[pixel].color_variance = late ? -next : next;
    }
    path_moments[pixel].mean = moment.mean;
    // The exposure already contains index copies of the preceding mean.
    // Publish the delta that changes the exposure to the new weighted mean.
    return value + delta * (float(index + 1u) * weight - 1.);
}

#ifdef VORK_TEST_POISON_PATH_SAMPLE
void poison_path_sample(uint pixel, uint index, inout float4 value) {
    if (VORK_TEST_POISON_PATH_SAMPLE == 2 || (pixel == 0u && index == 0u)) {
        value.x = asfloat(0x7fc00000u);
    }
}
#endif
#endif
