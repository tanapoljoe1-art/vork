#include "sky_stages.cpp"

extern "C" void vork_sky_sun_host(
    float sun_elevation, float sun_rotation, float altitude,
    float air_density, float aerosol_density, float ozone_density,
    float* out_six
) {
    Inputs_0 inputs{sun_elevation, sun_rotation, altitude, air_density, aerosol_density, ozone_density};
    GlobalParams_0 state{&inputs, {out_six, 6}};
    ComputeVaryingInput dispatch{{0, 0, 0}, {1, 1, 1}};
    sky_sun_host(&dispatch, nullptr, &state);
}
