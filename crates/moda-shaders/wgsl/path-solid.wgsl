// #include "premultiply-alpha.wgsl"

// Main shader code

        // Frame-level uniforms
// #include "path-frame.wgsl"
// #include "vector-text-bounds.wgsl"
// #include "path-placement.wgsl"
// #include "rect-clip.wgsl"
        // Mask sampling (optional). Group(2)=sampler+texture+uniforms
        struct MaskUniforms {
          maskActive: u32,
          maskOrigin: vec2<f32>,
          maskInvSize: vec2<f32>,
        }
        @group(2) @binding(0) var maskSampler: sampler;
        @group(2) @binding(1) var maskTexture: texture_2d<f32>;
        @group(2) @binding(2) var<uniform> maskUniforms: MaskUniforms;
        
        // Storage buffer for path instances
        struct PathData {
          fillColor: vec4<f32>,    // 4 floats
          strokeColor: vec4<f32>,  // 4 floats
          slot: u32,
          reserved0: u32,
          reserved1: u32,
          depth: f32,
          pageClipBounds: vec4<f32>, // x, y, width, height - 4 floats
        }
        
        @group(1) @binding(0) var<storage, read> paths: array<PathData>;
        @group(1) @binding(1) var<storage, read> models: array<mat4x4<f32>>;
        
        // Stroke depth offset constant
// #include "stroke-depth.wgsl"
        
        struct VertexInput {
          @location(0) position: vec2<f32>,
          @location(1) vertexType: f32, // 0 = fill, 1 = stroke
          @location(2) owner: u32, // phase-local packed instance, carried by every vertex
        }
        
        struct VertexOutput {
          @builtin(position) position: vec4<f32>,
          @location(0) @interpolate(flat) instanceId: u32,
          @location(1) color: vec4<f32>,
          @location(2) @interpolate(flat) isStroke: f32,
          @location(3) worldPos: vec2<f32>, // World position for mask sampling
          @location(4) @interpolate(flat) clip: vec4<f32>,
        }
        
// #include "path-solid-vertex.wgsl"

        @vertex
        fn vertexMain(
          vertex: VertexInput,
          @builtin(instance_index) instanceIndex: u32
        ) -> VertexOutput {
          let owner = select(vertex.owner, instanceIndex, vertex.owner == 0xffffffffu);
          return solidVertex(vertex, owner, pathPlacement(models[owner], paths[owner].slot),
                             frameUniforms.viewProjection, projectRectClip(paths[owner].pageClipBounds));
        }
        
        @fragment
        fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
          // Discard if color is fully transparent
          if (input.color.a <= 0.0) {
            discard;
          }
          
          if (outsideRectClip(input.position.xy, input.clip)) {
            discard;
          }
          
          // Optional mask sample
          if (maskUniforms.maskActive == 1u) {
            let uv = (input.worldPos - maskUniforms.maskOrigin) * maskUniforms.maskInvSize;
            if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
              discard;
            }
            let m = textureSample(maskTexture, maskSampler, uv).r;
            if (m <= 0.0) { discard; }
            var color = input.color;
            color.a *= m;
            return premultiplyAuthoredAlpha(color);
          }
          return premultiplyAuthoredAlpha(input.color);
        }

// #include "ordered-translation.wgsl"

// Native ordered path runs. A single placement row owns a sequence of differently
// tessellated, differently painted fills. The rasterizer sees authored instance order.
@group(3) @binding(0) var<storage, read> occurrences: array<vec4u>;
@group(3) @binding(1) var<storage, read> meshes: array<vec2u>;
@group(3) @binding(2) var<storage, read> positions: array<vec2f>;
@group(3) @binding(3) var<storage, read> colors: array<vec4f>;

@vertex
fn orderedVertex(@location(0) address: vec4u, @builtin(vertex_index) v: u32,
                 @builtin(instance_index) ordinal: u32) -> VertexOutput {
  let parent = address.x;
  let occurrence = occurrences[ordinal - address.y];
  let mesh = meshes[occurrence.z];
  // Complete shorter meshes with degenerate triangles.
  let p = positions[mesh.x + select(0u, v, v < mesh.y)];
  let path = paths[parent];
  var model = models[parent];
  let moved = path.slot >= frameUniforms.groupRange.x && path.slot < frameUniforms.groupRange.y;
  let x = select(path.fillColor.xyz, vec3f(frameUniforms.orderedLow.x, frameUniforms.orderedMiddle.x, frameUniforms.orderedExponent.x), moved);
  let y = select(path.strokeColor.xyz, vec3f(frameUniforms.orderedLow.y, frameUniforms.orderedMiddle.y, frameUniforms.orderedExponent.y), moved);
  model[3].x = orderedTranslation(occurrence.x, x);
  model[3].y = orderedTranslation(occurrence.y, y);
  let world = model * vec4f(p, 0., 1.);
  var out: VertexOutput;
  out.position = frameUniforms.viewProjection * world;
  out.position.z = f32(address.z - ordinal * address.w) * (1.0 / 16777216.0);
  out.worldPos = world.xy;
  out.color = colors[occurrence.w];
  out.instanceId = ordinal;
  out.isStroke = 0.;
  out.clip = projectRectClip(path.pageClipBounds);
  return out;
}

@fragment fn resetStroke() -> @location(0) vec4f { return vec4f(0.0); }
