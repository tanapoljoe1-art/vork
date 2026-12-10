// Analytic shape SDF, edge width, stroke ring, coverage and inner shadow
// shared by shape-solid.wgsl and shape-gradient.wgsl.

// SDF for rounded rectangle with per-corner radii
// p: point in local space (centered at rectangle center)
// size: half-size of rectangle (width/2, height/2)
// radii: corner radii (tl, tr, br, bl)
fn sdRoundedBox(p: vec2<f32>, size: vec2<f32>, radii: vec4<f32>) -> f32 {
  // Select the appropriate corner radius based on which quadrant we're in
  // Top-left (x<0, y<0): radii.x
  // Top-right (x>0, y<0): radii.y
  // Bottom-right (x>0, y>0): radii.z
  // Bottom-left (x<0, y>0): radii.w
  let r = select(
    select(radii.w, radii.z, p.x > 0.0),  // bottom half
    select(radii.x, radii.y, p.x > 0.0),  // top half
    p.y < 0.0
  );

  // Standard rounded box SDF
  let q = abs(p) - size + r;
  return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0))) - r;
}

// Unit gradient of sdRoundedBox at p, in local units. The field is only piecewise smooth: inside the box it is
// max(q.x, q.y), whose gradient flips between the two axes along each corner's diagonal. fwidth(dist) over a
// 2x2 pixel quad that straddles that diagonal adds BOTH axes' differences, twice a pixel at a square corner, so
// a corner pixel whose quad reached outside the shape came out 3/4 covered (alpha 191).
fn sdRoundedBoxGradient(p: vec2<f32>, size: vec2<f32>, radii: vec4<f32>) -> vec2<f32> {
  let r = select(
    select(radii.w, radii.z, p.x > 0.0),
    select(radii.x, radii.y, p.x > 0.0),
    p.y < 0.0
  );
  let q = abs(p) - size + r;
  let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
  if (q.x > 0.0 || q.y > 0.0) {
    return s * normalize(max(q, vec2<f32>(0.0)));
  }
  return s * select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), q.x > q.y);
}

// One device pixel in the SDF's units, as fwidth(dist) measures it where the field is smooth
// (|d·dx| + |d·dy| for the gradient d), but from the analytic gradient for a rectangle, so the
// flip at its corners does not double it. Ellipses keep fwidth(dist) (their field is smooth).
fn sdfEdgeWidth(fw: f32, p: vec2<f32>, dpx: vec2<f32>, dpy: vec2<f32>, size: vec2<f32>, radii: vec4<f32>, shapeType: f32) -> f32 {
  let g = sdRoundedBoxGradient(p, size, radii);
  return select(fw, abs(dot(g, dpx)) + abs(dot(g, dpy)), shapeType < 0.5);
}

// SDF for ellipse
// p: point in local space (centered at ellipse center)
// r: radii (radiusX, radiusY)
fn sdEllipse(p: vec2<f32>, r: vec2<f32>) -> f32 {
  if (r.x < 0.0001 || r.y < 0.0001) { return 1.0; }
  let k0 = length(p / r);
  let k1 = length(p / (r * r));
  if (k1 < 0.0001) { return -min(r.x, r.y); }
  return k0 * (k0 - 1.0) / k1;
}

// Unified shape SDF
fn sdShape(p: vec2<f32>, size: vec2<f32>, radii: vec4<f32>, shapeType: f32) -> f32 {
  if (shapeType < 0.5) {
    // Rectangle with rounded corners
    return sdRoundedBox(p, size, radii);
  } else {
    // Ellipse (radii.x = radiusX, radii.y = radiusY)
    return sdEllipse(p, vec2<f32>(radii.x, radii.y));
  }
}

// How far the stroke band reaches OUTSIDE the shape geometry, so
// the vertex shader can grow the quad to contain it. center => width/2,
// outside => width, inside => 0; 0 when there is no stroke (strokeColor.a
// == 0), leaving the fill quad unchanged.
fn strokeOutsetExtent(strokeColor: vec4<f32>, strokeParams: vec4<f32>) -> f32 {
  if (strokeColor.a <= 0.0 || strokeParams.x <= 0.0) {
    return 0.0;
  }
  let alignCode = strokeParams.y;
  if (alignCode > 1.5) {
    return strokeParams.x;        // outside
  } else if (alignCode > 0.5) {
    return 0.0;                   // inside
  }
  return strokeParams.x * 0.5;    // center
}

// Signed distance to the stroke RING (negative inside the band).
// d = signed distance to the shape; h = strokeWidth/2. center => abs(d) - h,
// inside => abs(d + h) - h, outside => abs(d - h) - h. For ellipses the band
// rides sdEllipse's near-boundary approximation (same field the fill/inner
// shadow use), so a wide stroke on a very eccentric ellipse can vary slightly
// in width — acceptable per the golden gate.
fn strokeRingDistance(d: f32, strokeParams: vec4<f32>) -> f32 {
  let h = strokeParams.x * 0.5;
  let alignCode = strokeParams.y;
  var alignOffset = 0.0;          // center
  if (alignCode > 1.5) {
    alignOffset = -h;             // outside
  } else if (alignCode > 0.5) {
    alignOffset = h;              // inside
  }
  return abs(d + alignOffset) - h;
}

// Box-filter edge coverage in [0,1]: 1 at half a pixel inside the silhouette,
// 0.5 on the edge, 0 at half a pixel outside. edgeWidth is fwidth(dist) —
// one device pixel expressed in the SDF's units.
fn sdfCoverage(dist: f32, edgeWidth: f32) -> f32 {
  return clamp(0.5 - dist / max(edgeWidth, 1e-6), 0.0, 1.0);
}

// #include "shape-inset-shadow.wgsl"

// Composite the inner shadow over a straight-alpha fill rgb and return the new rgb.
// innerColor: rgb = shadow color, a = innerShadowOpacity (NOT multiplied by node
//             opacity — node opacity is applied once by the host via the body/final
//             alpha). When a <= 0 there is no inner shadow and the fill is returned unchanged.
// innerParams: (offsetX, offsetY, blur, spread) in shape-local pixels.
// pixelLocal: one device pixel in shape-local units (fwidth of the SDF), which widens sigma
//             so a hard (blur 0) inner shadow keeps an anti-aliased edge.
fn applyInnerShadow(
  fillRgb: vec3<f32>,
  innerColor: vec4<f32>,
  innerParams: vec4<f32>,
  localPos: vec2<f32>,
  size: vec2<f32>,
  radii: vec4<f32>,
  shapeType: f32,
  pixelLocal: f32
) -> vec3<f32> {
  if (innerColor.a <= 0.0) {
    return fillRgb;
  }
  let isEllipse = shapeType >= 0.5;
  let spread = innerParams.w;
  // The caster: the silhouette shrunk by the spread (a rounded corner r → max(0, r − spread),
  // a square corner stays square; ellipse radii − spread).
  var casterSize = size - vec2<f32>(spread);
  var casterRadii: vec4<f32>;
  if (isEllipse) {
    casterRadii = vec4<f32>(radii.xy - vec2<f32>(spread), 0.0, 0.0);
  } else {
    let shrunk = select(vec4<f32>(0.0), max(radii - vec4<f32>(spread), vec4<f32>(0.0)), radii > vec4<f32>(0.0));
    casterRadii = min(shrunk, vec4<f32>(max(min(casterSize.x, casterSize.y), 0.0)));
  }
  let sigma = sqrt(0.25 * innerParams.z * innerParams.z + 0.09 * pixelLocal * pixelLocal) + 1e-6;
  let caster = insetGaussianShape(localPos - innerParams.xy, casterSize, casterRadii, isEllipse, sigma);
  let strength = clamp(innerColor.a * (1.0 - caster), 0.0, 1.0);
  return mix(fillRgb, innerColor.rgb, strength);
}
