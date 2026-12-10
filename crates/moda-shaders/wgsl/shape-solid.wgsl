// #include "working-color.wgsl"
// #include "quad-position.wgsl"

// Main shader code

// #include "frame-uniform.wgsl"
// #include "rect-clip.wgsl"

      struct RectData {
        model: mat4x4<f32>,     // 16 floats
        color: vec4<f32>,       // 4 floats
        dimensions: vec4<f32>,  // width, height, depth, shapeType
        cornerRadii: vec4<f32>, // tl, tr, br, bl (for rect) or radiusX, radiusY, 0, 0 (for ellipse)
        pageClipBounds: vec4<f32>, // x, y, width, height
        innerShadowColor: vec4<f32>,  // rgb + combined alpha (0 => no inner shadow)
        innerShadowParams: vec4<f32>, // offsetX, offsetY, blur, spread (shape-local px)
        strokeColor: vec4<f32>,       // rgb (straight) + combined alpha (0 => no stroke)
        strokeParams: vec4<f32>,      // width, alignCode (0=center,1=inside,2=outside), 0, 0
      }

      @group(1) @binding(0) var<storage, read> rects: array<RectData>;

      struct VSOut {
        @builtin(position) position: vec4<f32>,
        @location(0) color: vec4<f32>,
        @location(2) @interpolate(flat) clip: vec4<f32>,
        @location(3) localPos: vec2<f32>,
        @location(4) @interpolate(flat) size: vec2<f32>,
        @location(5) @interpolate(flat) radii: vec4<f32>,
        @location(6) @interpolate(flat) shapeType: f32,
        @location(7) @interpolate(flat) innerShadowColor: vec4<f32>,
        @location(8) @interpolate(flat) innerShadowParams: vec4<f32>,
        @location(9) @interpolate(flat) strokeColor: vec4<f32>,
        @location(10) @interpolate(flat) strokeParams: vec4<f32>,
      }

// #include "shape-coverage.wgsl"


      @vertex
      fn vertexMain(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VSOut {
        var out: VSOut;
        let r = rects[iid];

        let pos = getNormalizedQuadPosition(vid);

        let halfSize = 0.5 * r.dimensions.xy;
        let shapeType = r.dimensions.w;

        // Unified positioning: model matrix translation is top-left for BOTH rectangles and ellipses.
        // Grow the quad outward by the stroke's outset so an outer/
        // center stroke band is not clipped. Inside-aligned strokes and unstroked
        // bodies grow by 0, so the fill quad (and its rasterized fragments) is
        // unchanged. Map [-1,1] -> [-outset, width+outset] x [-outset, height+outset].
        let strokeExtend = strokeOutsetExtent(r.strokeColor, r.strokeParams);
        let grownHalf = halfSize + vec2<f32>(strokeExtend);
        let anchored = pos * grownHalf + halfSize;
        // Local position centered at shape center for SDF evaluation (rect + ellipse share this).
        let localPos = anchored - halfSize;

        let local = vec4<f32>(anchored, 0.0, 1.0);
        let world = r.model * local;
        var clip = frameUniforms.viewProjection * world;
        clip.z = r.dimensions.z; // use precomputed linear depth
        out.position = clip;
        out.color = r.color;
        out.clip = projectRectClip(r.pageClipBounds);

        // Pass local position for SDF calculation
        out.localPos = localPos;
        out.size = halfSize;
        out.radii = r.cornerRadii;
        out.shapeType = shapeType;
        out.innerShadowColor = r.innerShadowColor;
        out.innerShadowParams = r.innerShadowParams;
        out.strokeColor = r.strokeColor;
        out.strokeParams = r.strokeParams;

        return out;
      }

      // Fragment for premultiplied blending mode (transparent path + MSAA=1 fallback).
      //
      // inp.color carries STRAIGHT-alpha color: rgb = fill color, a = body alpha
      // (fill alpha × node opacity). The pipeline blend is ('one', 'one-minus-src-alpha'),
      // which expects PREMULTIPLIED output. We therefore combine body alpha with the
      // SDF coverage into a single combined alpha and premultiply rgb by it.
      @fragment
      fn fragmentMainPremul(inp: VSOut) -> @location(0) vec4<f32> {
        // Check page clip bounds first
        if (outsideRectClip(inp.position.xy, inp.clip)) {
          discard;
        }

        // Calculate signed distance to shape (rectangle or ellipse)
        let dist = sdShape(inp.localPos, inp.size, inp.radii, inp.shapeType);
        // fwidth() must run in uniform control flow, so derive the edge width and
        // both coverages before compositing (no per-fragment branch on them).
        let aa = sdfEdgeWidth(fwidth(dist), inp.localPos, dpdx(inp.localPos), dpdy(inp.localPos), inp.size, inp.radii, inp.shapeType);
        let coverage = sdfCoverage(dist, aa);

        // Composite the inner (inset) shadow over the fill. No-op when the inner
        // shadow color alpha is 0. Edge coverage below keeps it inside the shape.
        let shadedRgb = applyInnerShadow(
          workingRgb(inp.color.rgb), vec4<f32>(workingRgb(inp.innerShadowColor.rgb), inp.innerShadowColor.a), inp.innerShadowParams,
          inp.localPos, inp.size, inp.radii, inp.shapeType, aa
        );
        // Combined fill alpha = body alpha × SDF edge coverage.
        let fillAlpha = inp.color.a * coverage;

        // Solid stroke ring composited OVER the inner-shadowed fill.
        // strokeColor.a == 0 ⇒ no stroke ⇒ strokeAlpha 0, so the result reduces
        // EXACTLY to the pre-stroke premultiplied fill (+0 / ×1 only).
        let strokeDist = strokeRingDistance(dist, inp.strokeParams);
        let strokeCoverage = sdfCoverage(strokeDist, aa);
        let strokeAlpha = inp.strokeColor.a * strokeCoverage;
        let outAlpha = strokeAlpha + fillAlpha * (1.0 - strokeAlpha);

        // Discard pixels outside the shape AND the outer half of the AA edge band
        // (fill or stroke). Discarding on dist > 0 alone would throw away coverage
        // in (0, 0.5] where the edge feathers to zero — visibly aliasing the outer
        // edge, especially with MSAA disabled.
        if (outAlpha <= 0.001) {
          discard;
        }

        // Output premultiplied rgba so the ('one','one-minus-src-alpha') blend
        // produces src_rgb * outAlpha + dst * (1 - outAlpha). "Stroke over fill"
        // in premultiplied space; for the unstroked opaque case (strokeAlpha 0,
        // inp.color.a == 1) this reduces to the previous behaviour (rgb*cov, cov).
        let premulRgb = workingRgb(inp.strokeColor.rgb) * strokeAlpha + shadedRgb * fillAlpha * (1.0 - strokeAlpha);
        return vec4<f32>(premulRgb, outAlpha);
      }

      // Fragment for alpha-to-coverage mode (opaque path with MSAA>=2)
      @fragment
      fn fragmentMainA2C(inp: VSOut) -> @location(0) vec4<f32> {
        // Check page clip bounds first
        if (outsideRectClip(inp.position.xy, inp.clip)) {
          discard;
        }

        // Calculate signed distance to shape (rectangle or ellipse)
        let dist = sdShape(inp.localPos, inp.size, inp.radii, inp.shapeType);
        // fwidth() must run in uniform control flow (see fragmentMainPremul).
        let aa = sdfEdgeWidth(fwidth(dist), inp.localPos, dpdx(inp.localPos), dpdy(inp.localPos), inp.size, inp.radii, inp.shapeType);
        let coverage = sdfCoverage(dist, aa);

        // Composite the inner (inset) shadow over the fill (rgb only; coverage/alpha
        // unchanged). No-op when the inner shadow color alpha is 0.
        let shadedRgb = applyInnerShadow(
          workingRgb(inp.color.rgb), vec4<f32>(workingRgb(inp.innerShadowColor.rgb), inp.innerShadowColor.a), inp.innerShadowParams,
          inp.localPos, inp.size, inp.radii, inp.shapeType, aa
        );
        let fillAlpha = inp.color.a * coverage;

        // Stroke ring over the fill (see fragmentMainPremul). A2C outputs
        // STRAIGHT rgb (blend disabled, alpha => coverage), so un-premultiply the
        // composite. The strokeAlpha == 0 select returns the fill rgb directly (no
        // division), so an unstroked body is byte-identical to the pre-stroke path
        // -- A2C runs only in the opaque phase, where inp.color.a == 1, so outAlpha
        // there reduces to the SDF coverage exactly (matching the old alpha).
        let strokeDist = strokeRingDistance(dist, inp.strokeParams);
        let strokeCoverage = sdfCoverage(strokeDist, aa);
        let strokeAlpha = inp.strokeColor.a * strokeCoverage;
        let outAlpha = strokeAlpha + fillAlpha * (1.0 - strokeAlpha);

        // Discard pixels outside the shape AND the outer half of the AA edge band.
        if (outAlpha <= 0.001) {
          discard;
        }

        // IMPORTANT: In A2C mode, output UNPREMULTIPLIED color with alpha.
        // Blending is disabled; alpha is converted to coverage by the pipeline.
        let premulRgb = workingRgb(inp.strokeColor.rgb) * strokeAlpha + shadedRgb * fillAlpha * (1.0 - strokeAlpha);
        let outRgb = select(premulRgb / outAlpha, shadedRgb, strokeAlpha <= 0.0);
        return vec4<f32>(outRgb, outAlpha);
      }
      