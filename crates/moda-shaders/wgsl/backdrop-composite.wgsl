
        struct VSOut {
          @builtin(position) position: vec4<f32>,
        };

        struct CompositeUniforms {
          nodeRect: vec4<f32>,
          sampleRect: vec4<f32>,
          cornerRadii: vec4<f32>,
          effectParams: vec4<f32>, // x: is glass, y: depth px, z: light intensity, w: light angle radians
          glassParams: vec4<f32>,  // x: dispersion px, y: splay, z: rim width px, w: unused
          shapeParams: vec4<u32>,  // x: shape type (0=rounded rect, 1=ellipse); y/z/w reserved
          // x: rotation radians (canvas-space, Y-down); y: local half-width px;
          // z: local half-height px; w: mirrored-frame Y sign (+1 or -1).
          shapeTransform: vec4<f32>,
          // A clipping frame's rounded box in target px (x, y, w, h); w <= 0 = none.
          clipRect: vec4<f32>,
          // Its corner radii (tl, tr, br, bl), target px.
          clipRadii: vec4<f32>,
        };

        @group(0) @binding(0) var<uniform> composite: CompositeUniforms;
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


        fn screenBlend(base: vec3<f32>, highlight: vec3<f32>) -> vec3<f32> {
          return 1.0 - (1.0 - base) * (1.0 - highlight);
        }

        @fragment
        fn fs(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
          // nodeRect is the rotated AABB in pixel space; its center is the
          // shape's rotation center. Rotation is applied inside sdShape via
          // the angle in shapeTransform.x, so we feed AABB-centered coords
          // and the *local* half-size from shapeTransform.yz.
          let aabbHalf = composite.nodeRect.zw * 0.5;
          let centered = fragCoord.xy - (composite.nodeRect.xy + aabbHalf);
          let halfSize = composite.shapeTransform.yz;
          let rotationRad = composite.shapeTransform.x;
          let localFrameYSign = composite.shapeTransform.w;
          let shapeType = composite.shapeParams.x;
          let depthPx = composite.effectParams.y;

          let uv = clamp((fragCoord.xy - composite.sampleRect.xy) / composite.sampleRect.zw, vec2<f32>(0.0), vec2<f32>(1.0));

          let isGlass = composite.effectParams.x > 0.5;
          let lightIntensity = composite.effectParams.z;
          let dispersionPx = composite.glassParams.x;
          let needsNormal = isGlass && (dispersionPx > 1e-4 || lightIntensity > 1e-4);

          // Coverage shapes sample the silhouette mask for alpha (and the blurred
          // field for the glass normal / inside distance); SDF shapes use sdShape.
          var alpha: f32;
          var normal = vec2<f32>(0.0, 0.0);
          var distance: f32;
          if (shapeType == 2u) {
            let s = sampleShapeCoverage(sharpCoverageTex, fieldCoverageTex, uSampler, uv, depthPx, needsNormal);
            alpha = s.alpha;
            normal = s.normal;
            distance = s.distance;
          } else {
            distance = sdShape(shapeType, centered, halfSize, composite.cornerRadii, rotationRad, localFrameYSign);
            alpha = 1.0 - smoothstep(-0.5, 0.5, distance);
            if (needsNormal) {
              normal = estimateShapeNormal(
                shapeType,
                centered,
                halfSize,
                composite.cornerRadii,
                rotationRad,
                localFrameYSign
              );
            }
          }
          // Inside a clipping frame whose rounded corner the node reaches: clip to it.
          if (composite.clipRect.z > 0.0) {
            let clipHalf = composite.clipRect.zw * 0.5;
            let clipD = sdRoundedBoxNonUniform(
              fragCoord.xy - (composite.clipRect.xy + clipHalf),
              clipHalf,
              composite.clipRadii
            );
            alpha = alpha * (1.0 - smoothstep(-0.5, 0.5, clipD));
          }
          if (alpha <= 0.0) {
            discard;
          }

          var sampled = textureSample(uTexture, uSampler, uv);
          if (isGlass && dispersionPx > 1e-4) {
            let factor = edgeFactor(distance, composite.effectParams.y, alpha);
            let textureSize = vec2<f32>(textureDimensions(uTexture));
            let offset = (normal * dispersionPx * factor) / textureSize;
            let sampleR = textureSample(uTexture, uSampler, clamp(uv + offset, vec2<f32>(0.0), vec2<f32>(1.0)));
            let sampleB = textureSample(uTexture, uSampler, clamp(uv - offset, vec2<f32>(0.0), vec2<f32>(1.0)));
            // Keep the center sample's alpha for coverage, but scale borrowed
            // premultiplied channels down when their source pixels are more
            // opaque than the center sample. This avoids bright fringes on
            // translucent backdrop content while preserving the subtle split.
            let sampleRA = max(sampleR.a, 1e-4);
            let sampleBA = max(sampleB.a, 1e-4);
            let borrowedR = sampleR.r * min(1.0, sampled.a / sampleRA);
            let borrowedB = sampleB.b * min(1.0, sampled.a / sampleBA);
            sampled = vec4<f32>(borrowedR, sampled.g, borrowedB, sampled.a);
          }

          if (isGlass && lightIntensity > 1e-4) {
            // Edge rim glow: light enters one side of the glass and exits the other,
            // so both facing and opposite edges are lit (symmetric via abs).
            let angle = composite.effectParams.w;
            let lightDir = vec2<f32>(sin(angle), -cos(angle));
            let facing = abs(dot(normal, lightDir));

            // Splay blends from directional (facing-dependent) to omnidirectional (uniform rim)
            let splay = composite.glassParams.y;
            // Figma lights the whole rim, the edges facing the light most.
            let edgeBrightness = mix(0.4 + 0.6 * facing, 1.0, splay);

            // Rim factor: sharp edge glow stays independent of depth, but should
            // still scale with the current canvas zoom.
            let insideDist = max(-distance, 0.0);
            let rimWidthPx = max(composite.glassParams.z, 0.5);
            // A crisp line (full strength over the rim's first half, fading over the second) as Figma's
            // specular edge, over a faint glow that fades across the depth band.
            let rimLine = 1.0 - smoothstep(rimWidthPx * 0.5, rimWidthPx + 0.5, insideDist);
            let rimGlow = 0.18 * (1.0 - smoothstep(0.0, max(depthPx, rimWidthPx), insideDist));
            let rimFactor = alpha * max(rimLine, rimGlow);

            let highlightAmount = min(1.0, 1.5 * edgeBrightness * lightIntensity * rimFactor);
            sampled = vec4<f32>(screenBlend(sampled.rgb, vec3<f32>(highlightAmount)), sampled.a);
          }

          return sampled * alpha;
        }
      