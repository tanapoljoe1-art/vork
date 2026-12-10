// Backdrop shape SDF evaluation, finite-difference normal estimation, and edge
// attenuation shared by backdrop-composite.wgsl and backdrop-refraction.wgsl.
// #include "rounded-box-sdf.wgsl"

// SDF for an ellipse.
// Guards against degenerate radii and a zero-length p (which would otherwise
// produce NaN from the k1 divide) so callers can safely sample every pixel
// inside the bounding box, including the exact ellipse center.
fn sdEllipse(p: vec2<f32>, radii: vec2<f32>) -> f32 {
  if (radii.x < 1e-4 || radii.y < 1e-4) { return 1.0; }
  let k0 = length(p / radii);
  let k1 = length(p / (radii * radii));
  if (k1 < 1e-4) { return -min(radii.x, radii.y); }
  return k0 * (k0 - 1.0) / k1;
}

// Shape-type dispatch. Keep the branch values in sync with moda-engine's
// shape-type constants; adding a new shape is one more branch here — the
// rest of the pipeline is shape-agnostic and reads the SDF through this entry point.
//   - shapeType = 0 -> rounded rectangle (uses cornerRadii)
//   - shapeType = 1 -> axis-aligned ellipse (cornerRadii ignored; halfSize is the ellipse radii)
//
// Rotation is handled here as an orthogonal transform on the sample point:
// callers pass the AABB-centered sample point plus the node local X-axis
// angle in radians; we rotate back into the shape's local (unrotated) frame
// and then apply a mirrored-frame Y sign so reflected orthogonal transforms
// are reconstructed correctly before per-shape dispatch.
// halfSize is the *local* (unrotated) half-extent of the shape, not the
// AABB half-extent. Future shapes slot in as another branch here.
//
// The rotation is inverted (R(-theta) in Y-down canvas space, which matches
// affineFromTRS): canvas-space rotation maps local to canvas, and we need
// the inverse to go the other way.
fn sdShape(
  shapeType: u32,
  centered: vec2<f32>,
  halfSize: vec2<f32>,
  cornerRadii: vec4<f32>,
  rotationRad: f32,
  localFrameYSign: f32
) -> f32 {
  let cosR = cos(rotationRad);
  let sinR = sin(rotationRad);
  let local = vec2<f32>(
    centered.x * cosR + centered.y * sinR,
    (-centered.x * sinR + centered.y * cosR) * localFrameYSign,
  );
  if (shapeType == 1u) {
    return sdEllipse(local, halfSize);
  }
  return sdRoundedBoxNonUniform(local, halfSize, cornerRadii);
}

// Finite-difference the SDF in the AABB-centered frame. Because sdShape
// internally rotates, the gradient we recover is naturally in the AABB
// frame — which is what downstream refraction/edge-lighting math wants
// (UVs and the light direction are both expressed in screen/AABB space).
fn estimateShapeNormal(
  shapeType: u32,
  centered: vec2<f32>,
  halfSize: vec2<f32>,
  cornerRadii: vec4<f32>,
  rotationRad: f32,
  localFrameYSign: f32
) -> vec2<f32> {
  let eps = 1.0;
  let dx =
    sdShape(shapeType, centered + vec2<f32>(eps, 0.0), halfSize, cornerRadii, rotationRad, localFrameYSign) -
    sdShape(shapeType, centered - vec2<f32>(eps, 0.0), halfSize, cornerRadii, rotationRad, localFrameYSign);
  let dy =
    sdShape(shapeType, centered + vec2<f32>(0.0, eps), halfSize, cornerRadii, rotationRad, localFrameYSign) -
    sdShape(shapeType, centered - vec2<f32>(0.0, eps), halfSize, cornerRadii, rotationRad, localFrameYSign);
  let gradient = vec2<f32>(dx, dy);
  let gradientLength = length(gradient);
  if (gradientLength > 1e-4) {
    return gradient / gradientLength;
  }
  let fallback = centered + vec2<f32>(1e-4, 0.0);
  return fallback / max(length(fallback), 1e-4);
}

fn edgeFactor(distance: f32, depthPx: f32, alpha: f32) -> f32 {
  if (depthPx <= 1e-4) {
    return 0.0;
  }
  let insideDistance = max(-distance, 0.0);
  return alpha * (1.0 - smoothstep(0.0, depthPx, insideDistance));
}
