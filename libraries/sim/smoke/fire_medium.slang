import std.color;
import std.grid;
struct Inputs {
    FloatGrid density;
    FloatGrid temperature;
    float extinction = 1.6;
    FloatGrid flame;
    float ambient = 293.15;
};

MediumCoefficients medium(MediumContext ctx, Inputs i) {
    float d = max(sample_grid(i.density, ctx.position), 0.);
    float heat = max(sample_grid(i.temperature, ctx.position), 0.);
    float burning = max(sample_grid(i.flame, ctx.position), 0.);

    MediumCoefficients m = {};
    // Dark carbon soot: absorbs 54%, scatters 46% so rising smoke catches warm firelight from below
    // while preserving dark light-blocking soot density.
    float absorption = (i.extinction * .54) * d;
    m.absorption = absorption;
    m.scattering = (i.extinction * .46) * d;
    m.anisotropy = .32;

    float T_raw = i.ambient + heat;
    float T_planck = clamp(T_raw, 300., 1900.);
    // Spectral Planck ratio at 0.58 um normalized to 1500 K (Wien form agrees to <0.03%
    // over combustion temperatures and gives tight per-tile emission bounds with no cutoff).
    float planck = exp(24807. * (1. / 1500. - 1. / T_planck));
    // Kirchhoff soot emission plus reaction-front gas emission.
    float radiance = (absorption * 11. + burning * 17.) * planck;
    // Keep chromaticity warm golden-orange through creamy white-hot under both AgX and standard
    // views without dipping into AgX's peach/pink skew on deep-red high-luminance fringes.
    float T_color = clamp(T_raw + 240. * burning, 300., 3500.);
    // Subtle CH* chemiluminescence at soot-poor lean reaction rims (candle wick base, clean air intake).
    float lean_blue = saturate(burning * 0.45) * saturate(1. - d * 3.2) * saturate((T_raw - 750.) / 500.);
    float3 blue_emit = (lean_blue * 3.2 * planck) * float3(0.14, 0.42, 1.0);
    m.emission = radiance * blackbody(T_color) + blue_emit;
    return m;
}
