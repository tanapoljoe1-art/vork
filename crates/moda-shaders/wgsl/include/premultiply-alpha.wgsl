// #include "working-color.wgsl"

// Premultiply straight RGB by alpha when RGB is already in the engine's working encoding.
fn premultiplyAlpha(color: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(color.rgb * color.a, color.a);
}

// Convert authored straight sRGB to the engine's working encoding and premultiply by alpha.
fn premultiplyAuthoredAlpha(color: vec4<f32>) -> vec4<f32> {
  return premultiplyAlpha(vec4<f32>(workingRgb(color.rgb), color.a));
}
