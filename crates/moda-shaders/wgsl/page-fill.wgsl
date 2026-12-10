// #include "quad-position.wgsl"
// #include "premultiply-alpha.wgsl"

// Main shader code

        // Frame-level uniforms (constant for all shapes in a frame)
        @group(0) @binding(0) var<uniform> frameUniforms: mat4x4<f32>; // viewProjection
        
        // Page instance data
        struct PageInstance {
          model: mat4x4<f32>,     // Transform matrix
          color: vec4<f32>,       // Fill color
          dimensions: vec4<f32>,  // x, y, width, height
          strokeData: vec4<f32>,  // strokeWidth, padding...
        }
        
        @group(1) @binding(0) var<storage, read> pageInstances: array<PageInstance>;
        
        struct VertexOutput {
          @builtin(position) position: vec4<f32>,
          @location(0) color: vec4<f32>,
        }
        
        @vertex
        fn vertexMain(
          @builtin(vertex_index) vertexIndex: u32,
          @builtin(instance_index) instanceIndex: u32
        ) -> VertexOutput {
          var output: VertexOutput;
          let page = pageInstances[instanceIndex];
          let pos = getUnitQuadPosition(vertexIndex);
          let worldPos = page.model * vec4<f32>(pos, 0.0, 1.0);
          output.position = frameUniforms * worldPos;
          output.position.z = 0.99999; // Pages are at the back but must be less than clear depth (1.0)
          output.color = page.color;
          return output;
        }
        
        @fragment
        fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
          return premultiplyAuthoredAlpha(input.color);
        }
      