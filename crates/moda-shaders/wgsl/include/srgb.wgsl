// Shared extended IEC 61966-2-1 sRGB transfer functions and Rec. 709 luminance weights,
// spliced by moda-shaders build.rs.
const REC709_LUMINANCE: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

fn iecSrgbToLinear(c: vec3<f32>) -> vec3<f32> {
  return select(pow(max((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

fn iecLinearToSrgb(c: vec3<f32>) -> vec3<f32> {
  return select(1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055), c * 12.92, c <= vec3<f32>(0.0031308));
}
