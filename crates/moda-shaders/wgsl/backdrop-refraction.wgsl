
        struct VSOut {
          @builtin(position) position: vec4<f32>,
        };

        struct RefractionUniforms {
          nodeRect: vec4<f32>,
          cornerRadii: vec4<f32>,
          params: vec4<f32>, // x: refraction px, y: depth px, z: mode (0=barrel, 1=lens, 2=swirl), w: unused
          shapeParams: vec4<u32>, // x: shape type (0=rounded rect, 1=ellipse); y/z/w reserved
          // x: rotation radians (canvas-space, Y-down); y: local half-width px;
          // z: local half-height px; w: mirrored-frame Y sign (+1 or -1).
          // The local half-extents are
          // the shape's unrotated half-size in pixel space — distinct from
          // nodeRect.zw which is the rotated AABB extent in pixel space.
          shapeTransform: vec4<f32>,
        };

        @group(0) @binding(0) var<uniform> refraction: RefractionUniforms;
        @group(0) @binding(1) var uSampler: sampler;
        @group(0) @binding(2) var uTexture: texture_2d<f32>;
        // Arbitrary-shape coverage (shapeType == 2). 1x1 fallback for SDF shapes.
        @group(0) @binding(3) var sharpCoverageTex: texture_2d<f32>;
        @group(0) @binding(4) var fieldCoverageTex: texture_2d<f32>;

        @vertex
        fn vs(@builtin(vertex_index) vid: u32) -> VSOut {
          var pos = array<vec2<f32>, 3>(
            vec2<f32>(-1.0, -1.0),
            vec2<f32>( 3.0, -1.0),
            vec2<f32>(-1.0,  3.0)
          );
          var out: VSOut;
          out.position = vec4<f32>(pos[vid], 0.0, 1.0);
          return out;
        }

        
// #include "backdrop-shape.wgsl"
// #include "backdrop-shape-coverage.wgsl"


        @fragment
        fn fs(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
          let dims = vec2<f32>(textureDimensions(uTexture));
          let uv = clamp(fragCoord.xy / dims, vec2<f32>(0.0), vec2<f32>(1.0));
          // nodeRect is the rotated AABB in pixel space. The shape's rotation
          // center is the AABB center (rotation of a symmetric local rect about
          // its own center produces an AABB symmetric about that same center).
          let aabbHalf = refraction.nodeRect.zw * 0.5;
          let centered = fragCoord.xy - (refraction.nodeRect.xy + aabbHalf);
          // Use the *local* (unrotated) half-size for the SDF dispatch — the
          // rotation is applied inside sdShape, so the per-shape SDFs always
          // see canonical axis-aligned coordinates.
          let halfSize = refraction.shapeTransform.yz;
          let rotationRad = refraction.shapeTransform.x;
          let localFrameYSign = refraction.shapeTransform.w;
          let shapeType = refraction.shapeParams.x;
          let depthPx = refraction.params.y;

          // Shape coverage vs analytic SDF. The refraction pass only runs for
          // glass, so the coverage field (normal + inside distance) is always
          // needed here.
          var alpha: f32;
          var normal: vec2<f32>;
          var distance: f32;
          if (shapeType == 2u) {
            let s = sampleShapeCoverage(sharpCoverageTex, fieldCoverageTex, uSampler, uv, depthPx, true);
            alpha = s.alpha;
            normal = s.normal;
            distance = s.distance;
          } else {
            distance = sdShape(shapeType, centered, halfSize, refraction.cornerRadii, rotationRad, localFrameYSign);
            alpha = 1.0 - smoothstep(-0.5, 0.5, distance);
            normal = estimateShapeNormal(
              shapeType,
              centered,
              halfSize,
              refraction.cornerRadii,
              rotationRad,
              localFrameYSign
            );
          }
          let factor = edgeFactor(distance, refraction.params.y, alpha);
          let tangent = vec2<f32>(normal.y, -normal.x);
          let mode = refraction.params.z;

          // Swirl: tangential S-curve. Pixels slide sideways along the edge,
          // reversing direction at the midpoint of the depth band. Lines
          // perpendicular to the edge are unaffected (tangent is along the line);
          // angled lines get the characteristic S-distortion.
          let insideDist = max(-distance, 0.0);
          var swirlFactor = 0.0;
          if (depthPx > 1e-4) {
            let t = clamp(insideDist / depthPx, 0.0, 1.0);
            swirlFactor = sin(t * 6.28318) * alpha;
          }

          let swirlDisp = tangent * (refraction.params.x * swirlFactor) / dims;
          let lensDisp = normal * (refraction.params.x * factor) / dims;
          let barrelDisp = -normal * (refraction.params.x * factor) / dims;

          let displacement = select(select(barrelDisp, lensDisp, mode > 0.5), swirlDisp, mode > 1.5);
          let displacedUv = clamp(uv + displacement, vec2<f32>(0.0), vec2<f32>(1.0));
          return textureSample(uTexture, uSampler, displacedUv);
        }
      