// #include "quad-position.wgsl"
// #include "premultiply-alpha.wgsl"

@group(1) @binding(1) var<storage, read> gradientWords: array<f32>;

fn gradientWord(word: u32) -> f32 {
  return gradientWords[word];
}

// #include "gradient-stops.wgsl"
// #include "gradient-space.wgsl"

// Main shader code

// #include "frame-uniform.wgsl"
// #include "rect-clip.wgsl"

      struct GradientShapeData {
        model: mat4x4<f32>,
        color: vec4<f32>,         // r, g, b, opacity
        dimensions: vec4<f32>,    // width, height, depth, shapeType
        cornerRadii: vec4<f32>,   // tl,tr,br,bl (rect) or radiusX,radiusY,0,0 (ellipse)
        gradientStart: vec2<f32>,
        gradientEnd: vec2<f32>,
        gradientMeta: vec4<f32>,  // fillType, unused, gradientRotation, flags (space + 8 × dither: include/gradient-space.wgsl)
        stopRange: vec2<u32>,
        pageClipBounds: vec4<f32>,
        innerShadowColor: vec4<f32>,  // rgb + combined alpha (0 => no inner shadow)
        innerShadowParams: vec4<f32>, // offsetX, offsetY, blur, spread (shape-local px)
        strokeColor: vec4<f32>,       // rgb (straight) + combined alpha (0 => no stroke)
        strokeParams: vec4<f32>,      // width, alignCode (0=center,1=inside,2=outside), 0, 0
      }

      @group(1) @binding(0) var<storage, read> shapes: array<GradientShapeData>;

      struct VSOut {
        @builtin(position) position: vec4<f32>,
        @location(1) localPos: vec2<f32>,
        @location(2) @interpolate(flat) clip: vec4<f32>,
        @location(3) @interpolate(flat) size: vec2<f32>,
        @location(4) @interpolate(flat) radii: vec4<f32>,
        @location(5) @interpolate(flat) shapeType: f32,
        @location(6) @interpolate(flat) instanceId: u32,
      }

// #include "shape-coverage.wgsl"


      
// #include "gradient-geometry.wgsl"
// #include "gradient-fill.wgsl"

      @vertex
      fn vertexMain(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VSOut {
        var out: VSOut;
        let s = shapes[iid];

        let pos = getNormalizedQuadPosition(vid);

        let halfSize = 0.5 * s.dimensions.xy;
        // Grow the quad outward by the stroke's outset so an outer/
        // center stroke band is not clipped (inside-aligned and unstroked bodies
        // grow by 0, leaving the fill quad unchanged).
        let strokeExtend = strokeOutsetExtent(s.strokeColor, s.strokeParams);
        let grownHalf = halfSize + vec2<f32>(strokeExtend);
        let anchored = pos * grownHalf + halfSize;
        let localPos = anchored - halfSize;

        let local = vec4<f32>(anchored, 0.0, 1.0);
        let world = s.model * local;
        var clip = frameUniforms.viewProjection * world;
        clip.z = s.dimensions.z;
        out.position = clip;
        out.clip = projectRectClip(s.pageClipBounds);
        out.localPos = localPos;
        out.size = halfSize;
        out.radii = s.cornerRadii;
        out.shapeType = s.dimensions.w;
        out.instanceId = iid;

        return out;
      }

      fn sampleGradientColor(inp: VSOut) -> vec4<f32> {
        let s = shapes[inp.instanceId];

        if (outsideRectClip(inp.position.xy, inp.clip)) {
          discard;
        }

        let dist = sdShape(inp.localPos, inp.size, inp.radii, inp.shapeType);
        // fwidth() must run in uniform control flow; derive the edge width and
        // both coverages before the stroke composite (no data-dependent branch).
        let aa = sdfEdgeWidth(fwidth(dist), inp.localPos, dpdx(inp.localPos), dpdy(inp.localPos), inp.size, inp.radii, inp.shapeType);
        let sdfAlpha = sdfCoverage(dist, aa);

        let width = s.dimensions.x;
        let height = s.dimensions.y;
        let halfSize = 0.5 * vec2<f32>(width, height);
        let fillType = s.gradientMeta.x;
        let gradRotation = s.gradientMeta.z;

        let gradColorRaw = applyGradient(
          inp.localPos,
          halfSize,
          width,
          height,
          fillType,
          s.gradientStart,
          s.gradientEnd,
          gradRotation,
          s.stopRange,
          s.gradientMeta.w
        );
        let gradColor = gsDither(gradColorRaw, inp.position.xy, s.gradientMeta.w);

        // Composite the inner (inset) shadow over the gradient fill (rgb only).
        // No-op when the inner shadow color alpha is 0.
        let fillRgb = applyInnerShadow(
          workingRgb(gradColor.rgb), vec4<f32>(workingRgb(s.innerShadowColor.rgb), s.innerShadowColor.a), s.innerShadowParams,
          inp.localPos, inp.size, inp.radii, inp.shapeType, aa
        );
        // Straight fill alpha = gradient stop alpha × node opacity × SDF coverage.
        let fillAlpha = gradColor.a * s.color.a * sdfAlpha;

        // Solid stroke ring composited OVER the gradient fill. The
        // strokeAlpha == 0 select returns the fill rgb directly (no division), so
        // an unstroked gradient body is byte-identical to the pre-stroke path.
        let strokeDist = strokeRingDistance(dist, s.strokeParams);
        let strokeCoverage = sdfCoverage(strokeDist, aa);
        let strokeAlpha = s.strokeColor.a * strokeCoverage;
        let outAlpha = strokeAlpha + fillAlpha * (1.0 - strokeAlpha);

        if (outAlpha <= 0.001) {
          discard;
        }

        // Straight "stroke over fill"; the premul/A2C entries format from this.
        let outRgb = select(
          (workingRgb(s.strokeColor.rgb) * strokeAlpha + fillRgb * fillAlpha * (1.0 - strokeAlpha)) / outAlpha,
          fillRgb,
          strokeAlpha <= 0.0
        );
        return vec4<f32>(outRgb, outAlpha);
      }

      @fragment
      fn fragmentMainPremul(inp: VSOut) -> @location(0) vec4<f32> {
        return premultiplyAlpha(sampleGradientColor(inp));
      }

      @fragment
      fn fragmentMainA2C(inp: VSOut) -> @location(0) vec4<f32> {
        let color = sampleGradientColor(inp);
        return vec4<f32>(color.rgb, color.a);
      }
