// #include "premultiply-alpha.wgsl"

@group(1) @binding(1) var<storage, read> gradientWords: array<f32>;

fn gradientWord(word: u32) -> f32 {
  return gradientWords[word];
}

// #include "gradient-stops.wgsl"
// #include "gradient-space.wgsl"
// #include "stroke-uv.wgsl"

// Main shader code

        // Frame-level uniforms
// #include "frame-uniform.wgsl"
// #include "rect-clip.wgsl"
        // Mask sampling (optional)
        struct MaskUniforms {
          maskActive: u32,
          maskOrigin: vec2<f32>,
          maskInvSize: vec2<f32>,
        }
        @group(2) @binding(0) var maskSampler: sampler;
        @group(2) @binding(1) var maskTexture: texture_2d<f32>;
        @group(2) @binding(2) var<uniform> maskUniforms: MaskUniforms;
        
        // Storage buffer for path gradient instances
        struct PathGradientData {
          model: mat4x4<f32>,      // 16 floats
          color: vec4<f32>,        // 4 floats (base color for gradient)
          pathInfo: vec4<f32>,     // vertexOffset, vertexCount, depth, fillType - 4 floats
          strokeColor: vec4<f32>,  // 4 floats (stroke color)
          gradientStart: vec2<f32>, // Linear gradient start point (percentage 0-100) OR radial gradient center
          gradientEnd: vec2<f32>,   // Linear gradient end point (percentage 0-100) OR radial gradient radiusX, radiusY
          bounds: vec4<f32>,       // minX, minY, width, height - 4 floats
          freeformCount: u32,
          strokeWidth: f32,
          gradientRotation: f32,   // Rotation angle in radians for elliptical gradients
          gradientFlags: f32,      // Fill interpolation space + 8 × dither (include/gradient-space.wgsl)
          fillStopRange: vec2<u32>,
          strokeStopRange: vec2<u32>,
          pageClipBounds: vec4<f32>, // x, y, width, height - 4 floats
          // Stroke gradient paint set (mirrors the fill gradient fields). When
          // strokeGradientMeta.x == 0 the stroke is solid and uses strokeColor.
          strokeGradientStart: vec2<f32>, // Linear stroke gradient start OR radial center
          strokeGradientEnd: vec2<f32>,   // Linear stroke gradient end OR radial radiusX, radiusY
          strokeGradientMeta: vec4<f32>,  // x=paintType(0=solid,1=linear,2=radial), y=unused, z=rotation, w=mode (0 within, 1 along, 2 across)
          // Freeform gradient fill (fillType 5, E8.18): per point [x%, y%, spread%, link]
          // (link 0 = lone point, 1 = joined to the next point, 2 = a line's last point)
          // and its straight RGBA. freeformCount counts the points.
          freeformPoints: array<vec4<f32>, 16>,
          freeformColors: array<vec4<f32>, 16>,
          // Each point's colour slope per box px: along x at 2i, along y at 2i + 1.
          freeformSlopes: array<vec4<f32>, 32>,
          // Each point's slope reach (box px), point i at [i / 4][i % 4].
          freeformReach: array<vec4<f32>, 4>,
        }
        
        @group(1) @binding(0) var<storage, read> paths: array<PathGradientData>;
        
        // Stroke depth offset constant
// #include "stroke-depth.wgsl"
        
        struct VertexInput {
          @location(0) position: vec2<f32>,
          @location(1) vertexType: f32, // 0 = fill, 1 = stroke
          // E8.18: a stroke vertex's (along, across) coordinates (tess::stroke_param); fill vertices carry zeros.
          @location(2) strokeUV: vec2<f32>,
        }
        
        struct VertexOutput {
          @builtin(position) position: vec4<f32>,
          @location(0) @interpolate(flat) instanceId: u32,
          @location(1) localPos: vec2<f32>, // Local position for gradient calculation
          @location(2) @interpolate(flat) isStroke: f32,
          @location(3) worldPos: vec2<f32>, // World position for mask sampling
          @location(4) @interpolate(flat) clip: vec4<f32>,
          @location(5) strokeUV: vec2<f32>,
          @location(6) @interpolate(flat) crossesSeam: u32,
        }
        
        @vertex
        fn vertexMain(
          vertex: VertexInput,
          @builtin(instance_index) instanceIndex: u32
        ) -> VertexOutput {
          var output: VertexOutput;
          let path = paths[instanceIndex];
          
          // Use the vertex position from the buffer
          let localPos = vertex.position;
          
          // Transform to world space
          let worldPos = path.model * vec4<f32>(localPos.x, localPos.y, 0.0, 1.0);
          output.position = frameUniforms.viewProjection * worldPos;
          output.worldPos = worldPos.xy;
          
          // Use pre-calculated depth value
          let depth = path.pathInfo.z;
          // For stroke vertices, add a small offset to render on top of fill
          let depthOffset = select(0.0, STROKE_DEPTH_OFFSET, vertex.vertexType > 0.5);
          output.position.z = depth + depthOffset;
          
          output.instanceId = instanceIndex;
          output.isStroke = vertex.vertexType;
          output.localPos = localPos;
          output.clip = projectRectClip(path.pageClipBounds);
          output.strokeUV = vertex.strokeUV;
          output.crossesSeam = u32(vertex.strokeUV.x < 0.0);
          
          return output;
        }
        
        
// #include "gradient-geometry.wgsl"
// #include "gradient-fill.wgsl"

    // Freeform gradient colour: a weighted mean of the primitives' values,
    // weight 1 / (e³ + ε) with e the distance past the spread radius r, softened
    // over r: e = (d − r + √((d − r)² + r²)) / 2; a lone
    // point's value is its colour plus its slope term (faded past its reach, starting at its spread's
    // edge), a segment's the ends' mix; clamped to the colours' range. `pos` is box-local (origin at
    // the box's top-left), `size` the box size.
    fn freeformWeight(d: f32, r: f32) -> f32 {
      let o = d - r;
      let e = 0.5 * (o + sqrt(o * o + r * r));
      return 1.0 / (e * e * e + 1e-9);
    }

    fn calculateFreeformColor(instanceId: u32, pos: vec2<f32>, size: vec2<f32>) -> vec4<f32> {
      let count = min(paths[instanceId].freeformCount, 16u);
      if (count == 0u) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
      }
      let spreadUnit = 0.005 * length(size);
      var sum = vec4<f32>(0.0);
      var total = 0.0;
      var lo = vec4<f32>(1.0);
      var hi = vec4<f32>(0.0);
      for (var i = 0u; i < count; i++) {
        let p = paths[instanceId].freeformPoints[i];
        let ca = paths[instanceId].freeformColors[i];
        lo = min(lo, ca);
        hi = max(hi, ca);
        let link = p.w;
        if (link > 1.5) {
          // A line's last point: drawn by the segment before it.
          continue;
        }
        let a = p.xy * 0.01 * size;
        if (link > 0.5 && i + 1u < count) {
          let q = paths[instanceId].freeformPoints[i + 1u];
          let b = q.xy * 0.01 * size;
          let ab = b - a;
          let len2 = dot(ab, ab);
          var t = 0.0;
          if (len2 > 0.0) {
            t = clamp(dot(pos - a, ab) / len2, 0.0, 1.0);
          }
          let w = freeformWeight(length(pos - (a + ab * t)), mix(p.z, q.z, t) * spreadUnit);
          sum += mix(ca, paths[instanceId].freeformColors[i + 1u], t) * w;
          total += w;
        } else {
          let r = p.z * spreadUnit;
          let delta = pos - a;
          let d2 = dot(delta, delta);
          let d = sqrt(d2);
          let reach = paths[instanceId].freeformReach[i / 4u][i % 4u];
          let reach2 = reach * reach;
          var fade = 0.0;
          if (d > 0.0 && reach2 > 0.0) {
            fade = reach2 / (reach2 + d2) * max(0.0, d - r) / d;
          }
          let slope = paths[instanceId].freeformSlopes[2u * i] * delta.x
            + paths[instanceId].freeformSlopes[2u * i + 1u] * delta.y;
          let w = freeformWeight(d, r);
          sum += (ca + fade * slope) * w;
          total += w;
        }
      }
      if (total <= 0.0) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
      }
      return clamp(sum / total, lo, hi);
    }
        @fragment
        fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
          let path = paths[input.instanceId];
          
          if (outsideRectClip(input.position.xy, input.clip)) {
            discard;
          }

          // Precompute mask alpha in uniform control flow
          var maskAlpha: f32 = 1.0;
          if (maskUniforms.maskActive == 1u) {
            let uvMask = (input.worldPos - maskUniforms.maskOrigin) * maskUniforms.maskInvSize;
            if (uvMask.x < 0.0 || uvMask.x > 1.0 || uvMask.y < 0.0 || uvMask.y > 1.0) { discard; }
            maskAlpha = textureSample(maskTexture, maskSampler, uvMask).r;
            if (maskAlpha <= 0.0) { discard; }
          }
          
          // Shared node-local bounds geometry (gradients are sampled in this space
          // for both fill and stroke, matching the existing fill-gradient behavior).
          let width = path.bounds.z;
          let height = path.bounds.w;
          let halfSize = vec2<f32>(width * 0.5, height * 0.5);
          let localPosForGradient = input.localPos - vec2<f32>(path.bounds.x, path.bounds.y) - halfSize;

          // Stroke branch
          if (input.isStroke > 0.5) {
            let strokePaintType = path.strokeGradientMeta.x;
            var scolor: vec4<f32>;
            // meta.w = mode (0 within, 1 along, 2 across) + 4 × the paint's flags (gradient-space.wgsl).
            let strokeMode = f32(u32(path.strokeGradientMeta.w + 0.5) % 4u);
            let strokeFlags = f32(u32(path.strokeGradientMeta.w + 0.5) / 4u);
            if ((strokePaintType == 1.0 || strokePaintType == 2.0 || strokePaintType == 4.0) && strokeMode > 0.5) {
              // Along (1): start to end. Across (2): left edge to right edge.
              var t = input.strokeUV.y;
              if (strokeMode < 1.5) {
                t = decodeStrokeAlong(input.strokeUV.x, input.crossesSeam != 0u);
              }
              scolor = gsDither(interpolateGradient(t, path.strokeStopRange, strokeFlags), input.position.xy, strokeFlags);
              scolor.a *= path.strokeColor.a;
            } else if (strokePaintType == 1.0 || strokePaintType == 2.0 || strokePaintType == 4.0) {
              scolor = applyGradient(
                localPosForGradient,
                halfSize,
                width,
                height,
                strokePaintType,
                path.strokeGradientStart,
                path.strokeGradientEnd,
                path.strokeGradientMeta.z,
                path.strokeStopRange,
                strokeFlags
              );
              scolor = gsDither(scolor, input.position.xy, strokeFlags);
              // strokeColor.a carries the node opacity multiplier for gradient strokes.
              scolor.a *= path.strokeColor.a;
            } else {
              scolor = path.strokeColor;
            }
            if (scolor.a <= 0.0) {
              // A parameterized stroke consumes the winning sample even
              // when its paint is clear. This preserves UV precedence.
              if (strokeMode < 0.5) { discard; }
              return vec4<f32>(0.0);
            }
            scolor.a *= maskAlpha;
            return premultiplyAuthoredAlpha(scolor);
          }

          // Fill branch
          let fillType = path.pathInfo.w;
          var color: vec4<f32>;
          // 1.0 = linear, 2.0 = radial, 3.0 = conic, 4.0 = diamond, 5.0 = freeform. Any
          // stop gradient runs the shared evaluator; applyGradient dispatches on the type.
          if (fillType == 5.0) {
            color = calculateFreeformColor(input.instanceId, localPosForGradient + halfSize, vec2<f32>(width, height));
            color.a *= path.color.a;
          } else if (fillType >= 1.0) {
            color = applyGradient(
              localPosForGradient,
              halfSize,
              width,
              height,
              fillType,
              path.gradientStart,
              path.gradientEnd,
              path.gradientRotation,
              path.fillStopRange,
              path.gradientFlags
            );
            color = gsDither(color, input.position.xy, path.gradientFlags);
            color.a *= path.color.a;
          } else {
            color = path.color;
          }
          if (color.a <= 0.0) { discard; }
          color.a *= maskAlpha;
          return premultiplyAuthoredAlpha(color);
        }

@fragment fn resetStroke() -> @location(0) vec4f { return vec4f(0.0); }
