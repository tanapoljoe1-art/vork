import vork;
struct Inputs { Attribute<float3> tint; Attribute<float> radiance; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure result = {};
    result.base_weight = 1.;
    result.base_color = read_attribute(inputs.tint, ctx).value;
    result.emission_color = result.base_color;
    result.emission_luminance = read_attribute(inputs.radiance, ctx).value;
    return result;
}
