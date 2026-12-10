// Unit quad [0, 1] x [0, 1] in two-triangle vertex order:
// (0,0), (1,0), (0,1), (0,1), (1,0), (1,1).
fn getUnitQuadPosition(vertexIndex: u32) -> vec2<f32> {
  switch (vertexIndex) {
    case 0u: { return vec2<f32>(0.0, 0.0); }
    case 1u: { return vec2<f32>(1.0, 0.0); }
    case 2u: { return vec2<f32>(0.0, 1.0); }
    case 3u: { return vec2<f32>(0.0, 1.0); }
    case 4u: { return vec2<f32>(1.0, 0.0); }
    default: { return vec2<f32>(1.0, 1.0); }
  }
}

// Normalized quad [-1, 1] x [-1, 1] with the same vertex order as getUnitQuadPosition.
fn getNormalizedQuadPosition(vertexIndex: u32) -> vec2<f32> {
  return getUnitQuadPosition(vertexIndex) * 2.0 - vec2<f32>(1.0);
}
