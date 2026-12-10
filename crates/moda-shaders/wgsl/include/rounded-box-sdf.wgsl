// SDF for a rounded rectangle with per-corner radii [tl, tr, br, bl].
fn sdRoundedBoxNonUniform(p: vec2<f32>, halfSize: vec2<f32>, radii: vec4<f32>) -> f32 {
  // radii: x=top-left, y=top-right, z=bottom-right, w=bottom-left

  // Determine which quadrant we're in
  let signX = sign(p.x);
  let signY = sign(p.y);

  // Select the appropriate corner radius based on quadrant
  var radius: f32;
  if (signX < 0.0 && signY < 0.0) {
    radius = radii.x; // top-left
  } else if (signX > 0.0 && signY < 0.0) {
    radius = radii.y; // top-right
  } else if (signX > 0.0 && signY > 0.0) {
    radius = radii.z; // bottom-right
  } else {
    radius = radii.w; // bottom-left
  }

  // Calculate distance using the selected radius
  let q = abs(p) - halfSize + radius;
  return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}
