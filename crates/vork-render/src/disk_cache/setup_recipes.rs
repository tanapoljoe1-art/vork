//! Device handles and allocation order are process-local. Replace every resource
//! in a submitted descriptor with the digest of the inputs that created it.
use std::io::Write as _;
use std::{collections::{BTreeSet, HashMap}, sync::Mutex};
use blake3::Hash;

#[derive(Default, Debug)]
pub(crate) struct Recorder(Mutex<Recipes>);

#[derive(Default, Debug)]
struct Recipes {
    modules: HashMap<wgpu::ShaderModule, Hash>,
    groups: HashMap<wgpu::BindGroupLayout, Hash>,
    layouts: HashMap<wgpu::PipelineLayout, Hash>,
    pipelines: BTreeSet<[u8; 32]>,
    incomplete: bool,
}

/// Canonical, explicit little-endian binary encoder for wgpu pipeline descriptor
/// fields. Every struct destructures all fields and every enum matches
/// exhaustively so upgrades cannot silently drop or mis-encode a field.
pub(crate) struct DescriptorEncoder<'a>(&'a mut blake3::Hasher);

impl<'a> DescriptorEncoder<'a> {
    pub(crate) fn new(hasher: &'a mut blake3::Hasher) -> Self {
        Self(hasher)
    }

    pub(crate) fn tag(&mut self, tag: &[u8]) {
        self.0.update(tag);
    }

    pub(crate) fn bool(&mut self, value: bool) {
        self.0.update(&[u8::from(value)]);
    }

    pub(crate) fn u8(&mut self, value: u8) {
        self.0.update(&[value]);
    }

    pub(crate) fn u16(&mut self, value: u16) {
        self.0.update(&value.to_le_bytes());
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.0.update(&value.to_le_bytes());
    }

    pub(crate) fn i32(&mut self, value: i32) {
        self.0.update(&value.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.0.update(&value.to_le_bytes());
    }

    pub(crate) fn f32_bits(&mut self, value: f32) {
        self.u32(value.to_bits());
    }

    pub(crate) fn f64_bits(&mut self, value: f64) {
        self.u64(value.to_bits());
    }

    pub(crate) fn hash(&mut self, value: &Hash) {
        self.0.update(value.as_bytes());
    }

    pub(crate) fn bytes(&mut self, value: &[u8]) {
        self.u64(value.len() as u64);
        self.0.update(value);
    }

    pub(crate) fn str(&mut self, value: &str) {
        self.bytes(value.as_bytes());
    }

    pub(crate) fn option<T>(&mut self, value: Option<T>, encode: impl FnOnce(&mut Self, T)) {
        match value {
            None => self.u8(0),
            Some(inner) => {
                self.u8(1);
                encode(self, inner);
            }
        }
    }

    pub(crate) fn slice<T>(&mut self, values: &[T], mut encode: impl FnMut(&mut Self, &T)) {
        self.u64(values.len() as u64);
        for item in values {
            encode(self, item);
        }
    }

    pub(crate) fn shader_math_mode(&mut self, mode: wgpu::ShaderMathMode) {
        self.u8(match mode {
            wgpu::ShaderMathMode::Fast => 0,
            wgpu::ShaderMathMode::Safe => 1,
        });
    }

    pub(crate) fn shader_runtime_checks(&mut self, checks: wgpu::ShaderRuntimeChecks) {
        let wgpu::ShaderRuntimeChecks {
            bounds_checks,
            force_loop_bounding,
            ray_query_initialization_tracking,
            task_shader_dispatch_tracking,
            mesh_shader_primitive_indices_clamp,
        } = checks;
        self.bool(bounds_checks);
        self.bool(force_loop_bounding);
        self.bool(ray_query_initialization_tracking);
        self.bool(task_shader_dispatch_tracking);
        self.bool(mesh_shader_primitive_indices_clamp);
    }

    pub(crate) fn texture_format(&mut self, format: wgpu::TextureFormat) {
        use wgpu::{AstcBlock, AstcChannel, TextureFormat as F};
        let code: u16 = match format {
            F::R8Unorm => 1,
            F::R8Snorm => 2,
            F::R8Uint => 3,
            F::R8Sint => 4,
            F::R16Uint => 5,
            F::R16Sint => 6,
            F::R16Unorm => 7,
            F::R16Snorm => 8,
            F::R16Float => 9,
            F::Rg8Unorm => 10,
            F::Rg8Snorm => 11,
            F::Rg8Uint => 12,
            F::Rg8Sint => 13,
            F::R32Uint => 14,
            F::R32Sint => 15,
            F::R32Float => 16,
            F::Rg16Uint => 17,
            F::Rg16Sint => 18,
            F::Rg16Unorm => 19,
            F::Rg16Snorm => 20,
            F::Rg16Float => 21,
            F::Rgba8Unorm => 22,
            F::Rgba8UnormSrgb => 23,
            F::Rgba8Snorm => 24,
            F::Rgba8Uint => 25,
            F::Rgba8Sint => 26,
            F::Bgra8Unorm => 27,
            F::Bgra8UnormSrgb => 28,
            F::Rgb9e5Ufloat => 29,
            F::Rgb10a2Uint => 30,
            F::Rgb10a2Unorm => 31,
            F::Rg11b10Ufloat => 32,
            F::R64Uint => 33,
            F::Rg32Uint => 34,
            F::Rg32Sint => 35,
            F::Rg32Float => 36,
            F::Rgba16Uint => 37,
            F::Rgba16Sint => 38,
            F::Rgba16Unorm => 39,
            F::Rgba16Snorm => 40,
            F::Rgba16Float => 41,
            F::Rgba32Uint => 42,
            F::Rgba32Sint => 43,
            F::Rgba32Float => 44,
            F::Stencil8 => 45,
            F::Depth16Unorm => 46,
            F::Depth24Plus => 47,
            F::Depth24PlusStencil8 => 48,
            F::Depth32Float => 49,
            F::Depth32FloatStencil8 => 50,
            F::NV12 => 51,
            F::P010 => 52,
            F::Bc1RgbaUnorm => 53,
            F::Bc1RgbaUnormSrgb => 54,
            F::Bc2RgbaUnorm => 55,
            F::Bc2RgbaUnormSrgb => 56,
            F::Bc3RgbaUnorm => 57,
            F::Bc3RgbaUnormSrgb => 58,
            F::Bc4RUnorm => 59,
            F::Bc4RSnorm => 60,
            F::Bc5RgUnorm => 61,
            F::Bc5RgSnorm => 62,
            F::Bc6hRgbUfloat => 63,
            F::Bc6hRgbFloat => 64,
            F::Bc7RgbaUnorm => 65,
            F::Bc7RgbaUnormSrgb => 66,
            F::Etc2Rgb8Unorm => 67,
            F::Etc2Rgb8UnormSrgb => 68,
            F::Etc2Rgb8A1Unorm => 69,
            F::Etc2Rgb8A1UnormSrgb => 70,
            F::Etc2Rgba8Unorm => 71,
            F::Etc2Rgba8UnormSrgb => 72,
            F::EacR11Unorm => 73,
            F::EacR11Snorm => 74,
            F::EacRg11Unorm => 75,
            F::EacRg11Snorm => 76,
            F::Astc { block, channel } => {
                self.u16(77);
                self.u8(match block {
                    AstcBlock::B4x4 => 0,
                    AstcBlock::B5x4 => 1,
                    AstcBlock::B5x5 => 2,
                    AstcBlock::B6x5 => 3,
                    AstcBlock::B6x6 => 4,
                    AstcBlock::B8x5 => 5,
                    AstcBlock::B8x6 => 6,
                    AstcBlock::B8x8 => 7,
                    AstcBlock::B10x5 => 8,
                    AstcBlock::B10x6 => 9,
                    AstcBlock::B10x8 => 10,
                    AstcBlock::B10x10 => 11,
                    AstcBlock::B12x10 => 12,
                    AstcBlock::B12x12 => 13,
                });
                self.u8(match channel {
                    AstcChannel::Unorm => 0,
                    AstcChannel::UnormSrgb => 1,
                    AstcChannel::Hdr => 2,
                });
                return;
            }
        };
        self.u16(code);
    }

    pub(crate) fn texture_sample_type(&mut self, ty: wgpu::TextureSampleType) {
        match ty {
            wgpu::TextureSampleType::Float { filterable } => {
                self.u8(0);
                self.bool(filterable);
            }
            wgpu::TextureSampleType::Depth => self.u8(1),
            wgpu::TextureSampleType::Sint => self.u8(2),
            wgpu::TextureSampleType::Uint => self.u8(3),
        }
    }

    pub(crate) fn texture_view_dimension(&mut self, dim: wgpu::TextureViewDimension) {
        self.u8(match dim {
            wgpu::TextureViewDimension::D1 => 0,
            wgpu::TextureViewDimension::D2 => 1,
            wgpu::TextureViewDimension::D2Array => 2,
            wgpu::TextureViewDimension::Cube => 3,
            wgpu::TextureViewDimension::CubeArray => 4,
            wgpu::TextureViewDimension::D3 => 5,
        });
    }

    pub(crate) fn storage_texture_access(&mut self, access: wgpu::StorageTextureAccess) {
        self.u8(match access {
            wgpu::StorageTextureAccess::WriteOnly => 0,
            wgpu::StorageTextureAccess::ReadOnly => 1,
            wgpu::StorageTextureAccess::ReadWrite => 2,
            wgpu::StorageTextureAccess::Atomic => 3,
        });
    }

    pub(crate) fn buffer_binding_type(&mut self, ty: wgpu::BufferBindingType) {
        match ty {
            wgpu::BufferBindingType::Uniform => self.u8(0),
            wgpu::BufferBindingType::Storage { read_only } => {
                self.u8(1);
                self.bool(read_only);
            }
        }
    }

    pub(crate) fn sampler_binding_type(&mut self, ty: wgpu::SamplerBindingType) {
        self.u8(match ty {
            wgpu::SamplerBindingType::Filtering => 0,
            wgpu::SamplerBindingType::NonFiltering => 1,
            wgpu::SamplerBindingType::Comparison => 2,
        });
    }

    pub(crate) fn binding_type(&mut self, ty: wgpu::BindingType) {
        match ty {
            wgpu::BindingType::Buffer { ty, has_dynamic_offset, min_binding_size } => {
                self.u8(0);
                self.buffer_binding_type(ty);
                self.bool(has_dynamic_offset);
                self.option(min_binding_size, |enc, size| enc.u64(size.get()));
            }
            wgpu::BindingType::Sampler(ty) => {
                self.u8(1);
                self.sampler_binding_type(ty);
            }
            wgpu::BindingType::Texture { sample_type, view_dimension, multisampled } => {
                self.u8(2);
                self.texture_sample_type(sample_type);
                self.texture_view_dimension(view_dimension);
                self.bool(multisampled);
            }
            wgpu::BindingType::StorageTexture { access, format, view_dimension } => {
                self.u8(3);
                self.storage_texture_access(access);
                self.texture_format(format);
                self.texture_view_dimension(view_dimension);
            }
            wgpu::BindingType::AccelerationStructure { vertex_return } => {
                self.u8(4);
                self.bool(vertex_return);
            }
            wgpu::BindingType::ExternalTexture => self.u8(5),
        }
    }

    pub(crate) fn bind_group_layout_entry(&mut self, entry: &wgpu::BindGroupLayoutEntry) {
        let wgpu::BindGroupLayoutEntry { binding, visibility, ty, count } = *entry;
        self.u32(binding);
        self.u32(visibility.bits());
        self.binding_type(ty);
        self.option(count, |enc, n| enc.u32(n.get()));
    }

    pub(crate) fn compilation_options(&mut self, options: &wgpu::PipelineCompilationOptions<'_>) {
        let wgpu::PipelineCompilationOptions { constants, zero_initialize_workgroup_memory } = *options;
        self.bool(zero_initialize_workgroup_memory);
        self.slice(constants, |enc, (name, value)| {
            enc.str(name);
            enc.f64_bits(*value);
        });
    }

    pub(crate) fn vertex_step_mode(&mut self, mode: wgpu::VertexStepMode) {
        self.u8(match mode {
            wgpu::VertexStepMode::Vertex => 0,
            wgpu::VertexStepMode::Instance => 1,
        });
    }

    pub(crate) fn vertex_format(&mut self, format: wgpu::VertexFormat) {
        use wgpu::VertexFormat as V;
        self.u8(match format {
            V::Uint8 => 0,
            V::Uint8x2 => 1,
            V::Uint8x4 => 2,
            V::Sint8 => 3,
            V::Sint8x2 => 4,
            V::Sint8x4 => 5,
            V::Unorm8 => 6,
            V::Unorm8x2 => 7,
            V::Unorm8x4 => 8,
            V::Snorm8 => 9,
            V::Snorm8x2 => 10,
            V::Snorm8x4 => 11,
            V::Uint16 => 12,
            V::Uint16x2 => 13,
            V::Uint16x4 => 14,
            V::Sint16 => 15,
            V::Sint16x2 => 16,
            V::Sint16x4 => 17,
            V::Unorm16 => 18,
            V::Unorm16x2 => 19,
            V::Unorm16x4 => 20,
            V::Snorm16 => 21,
            V::Snorm16x2 => 22,
            V::Snorm16x4 => 23,
            V::Float16 => 24,
            V::Float16x2 => 25,
            V::Float16x4 => 26,
            V::Float32 => 27,
            V::Float32x2 => 28,
            V::Float32x3 => 29,
            V::Float32x4 => 30,
            V::Uint32 => 31,
            V::Uint32x2 => 32,
            V::Uint32x3 => 33,
            V::Uint32x4 => 34,
            V::Sint32 => 35,
            V::Sint32x2 => 36,
            V::Sint32x3 => 37,
            V::Sint32x4 => 38,
            V::Float64 => 39,
            V::Float64x2 => 40,
            V::Float64x3 => 41,
            V::Float64x4 => 42,
            V::Unorm10_10_10_2 => 43,
            V::Unorm8x4Bgra => 44,
        });
    }

    pub(crate) fn vertex_attribute(&mut self, attr: &wgpu::VertexAttribute) {
        let wgpu::VertexAttribute { format, offset, shader_location } = *attr;
        self.vertex_format(format);
        self.u64(offset);
        self.u32(shader_location);
    }

    pub(crate) fn vertex_buffer_layout(&mut self, layout: &wgpu::VertexBufferLayout<'_>) {
        let wgpu::VertexBufferLayout { array_stride, step_mode, attributes } = *layout;
        self.u64(array_stride);
        self.vertex_step_mode(step_mode);
        self.slice(attributes, Self::vertex_attribute);
    }

    pub(crate) fn blend_factor(&mut self, factor: wgpu::BlendFactor) {
        use wgpu::BlendFactor as B;
        self.u8(match factor {
            B::Zero => 0,
            B::One => 1,
            B::Src => 2,
            B::OneMinusSrc => 3,
            B::SrcAlpha => 4,
            B::OneMinusSrcAlpha => 5,
            B::Dst => 6,
            B::OneMinusDst => 7,
            B::DstAlpha => 8,
            B::OneMinusDstAlpha => 9,
            B::SrcAlphaSaturated => 10,
            B::Constant => 11,
            B::OneMinusConstant => 12,
            B::Src1 => 13,
            B::OneMinusSrc1 => 14,
            B::Src1Alpha => 15,
            B::OneMinusSrc1Alpha => 16,
        });
    }

    pub(crate) fn blend_operation(&mut self, op: wgpu::BlendOperation) {
        use wgpu::BlendOperation as O;
        self.u8(match op {
            O::Add => 0,
            O::Subtract => 1,
            O::ReverseSubtract => 2,
            O::Min => 3,
            O::Max => 4,
        });
    }

    pub(crate) fn blend_component(&mut self, component: &wgpu::BlendComponent) {
        let wgpu::BlendComponent { src_factor, dst_factor, operation } = *component;
        self.blend_factor(src_factor);
        self.blend_factor(dst_factor);
        self.blend_operation(operation);
    }

    pub(crate) fn blend_state(&mut self, blend: &wgpu::BlendState) {
        let wgpu::BlendState { color, alpha } = blend;
        self.blend_component(color);
        self.blend_component(alpha);
    }

    pub(crate) fn color_target_state(&mut self, target: &wgpu::ColorTargetState) {
        let wgpu::ColorTargetState { format, blend, write_mask } = target;
        self.texture_format(*format);
        self.option(blend.as_ref(), Self::blend_state);
        self.u32(write_mask.bits());
    }

    pub(crate) fn primitive_topology(&mut self, topology: wgpu::PrimitiveTopology) {
        use wgpu::PrimitiveTopology as T;
        self.u8(match topology {
            T::PointList => 0,
            T::LineList => 1,
            T::LineStrip => 2,
            T::TriangleList => 3,
            T::TriangleStrip => 4,
        });
    }

    pub(crate) fn index_format(&mut self, format: wgpu::IndexFormat) {
        self.u8(match format {
            wgpu::IndexFormat::Uint16 => 0,
            wgpu::IndexFormat::Uint32 => 1,
        });
    }

    pub(crate) fn front_face(&mut self, face: wgpu::FrontFace) {
        self.u8(match face {
            wgpu::FrontFace::Ccw => 0,
            wgpu::FrontFace::Cw => 1,
        });
    }

    pub(crate) fn face(&mut self, face: wgpu::Face) {
        self.u8(match face {
            wgpu::Face::Front => 0,
            wgpu::Face::Back => 1,
        });
    }

    pub(crate) fn polygon_mode(&mut self, mode: wgpu::PolygonMode) {
        self.u8(match mode {
            wgpu::PolygonMode::Fill => 0,
            wgpu::PolygonMode::Line => 1,
            wgpu::PolygonMode::Point => 2,
        });
    }

    pub(crate) fn primitive_state(&mut self, state: &wgpu::PrimitiveState) {
        let wgpu::PrimitiveState {
            topology,
            strip_index_format,
            front_face,
            cull_mode,
            unclipped_depth,
            polygon_mode,
            conservative,
        } = *state;
        self.primitive_topology(topology);
        self.option(strip_index_format, Self::index_format);
        self.front_face(front_face);
        self.option(cull_mode, Self::face);
        self.bool(unclipped_depth);
        self.polygon_mode(polygon_mode);
        self.bool(conservative);
    }

    pub(crate) fn compare_function(&mut self, func: wgpu::CompareFunction) {
        use wgpu::CompareFunction as C;
        self.u8(match func {
            C::Never => 0,
            C::Less => 1,
            C::Equal => 2,
            C::LessEqual => 3,
            C::Greater => 4,
            C::NotEqual => 5,
            C::GreaterEqual => 6,
            C::Always => 7,
        });
    }

    pub(crate) fn stencil_operation(&mut self, op: wgpu::StencilOperation) {
        use wgpu::StencilOperation as S;
        self.u8(match op {
            S::Keep => 0,
            S::Zero => 1,
            S::Replace => 2,
            S::Invert => 3,
            S::IncrementClamp => 4,
            S::DecrementClamp => 5,
            S::IncrementWrap => 6,
            S::DecrementWrap => 7,
        });
    }

    pub(crate) fn stencil_face_state(&mut self, state: &wgpu::StencilFaceState) {
        let wgpu::StencilFaceState { compare, fail_op, depth_fail_op, pass_op } = *state;
        self.compare_function(compare);
        self.stencil_operation(fail_op);
        self.stencil_operation(depth_fail_op);
        self.stencil_operation(pass_op);
    }

    pub(crate) fn stencil_state(&mut self, state: &wgpu::StencilState) {
        let wgpu::StencilState { front, back, read_mask, write_mask } = state;
        self.stencil_face_state(front);
        self.stencil_face_state(back);
        self.u32(*read_mask);
        self.u32(*write_mask);
    }

    pub(crate) fn depth_bias_state(&mut self, bias: &wgpu::DepthBiasState) {
        let wgpu::DepthBiasState { constant, slope_scale, clamp } = *bias;
        self.i32(constant);
        self.f32_bits(slope_scale);
        self.f32_bits(clamp);
    }

    pub(crate) fn depth_stencil_state(&mut self, state: &wgpu::DepthStencilState) {
        let wgpu::DepthStencilState { format, depth_write_enabled, depth_compare, stencil, bias } = state;
        self.texture_format(*format);
        self.option(*depth_write_enabled, Self::bool);
        self.option(*depth_compare, Self::compare_function);
        self.stencil_state(stencil);
        self.depth_bias_state(bias);
    }

    pub(crate) fn multisample_state(&mut self, state: &wgpu::MultisampleState) {
        let wgpu::MultisampleState { count, mask, alpha_to_coverage_enabled } = *state;
        self.u32(count);
        self.u64(mask);
        self.bool(alpha_to_coverage_enabled);
    }
}

fn digest(tag: &[u8], encode: impl FnOnce(&mut DescriptorEncoder<'_>)) -> Hash {
    let mut hash = blake3::Hasher::new();
    let mut enc = DescriptorEncoder::new(&mut hash);
    enc.tag(tag);
    encode(&mut enc);
    hash.finalize()
}

impl Recorder {
    pub(crate) fn catalogue(&self) -> anyhow::Result<Hash> {
        let recipes = self.0.lock().unwrap();
        anyhow::ensure!(!recipes.incomplete && !recipes.pipelines.is_empty(), "incomplete native pipeline catalogue");
        let mut hash = blake3::Hasher::new();
        hash.update(b"vork-setup-catalogue-v1\0");
        hash.update(&(recipes.pipelines.len() as u64).to_le_bytes());
        for pipeline in &recipes.pipelines { hash.update(pipeline); }
        Ok(hash.finalize())
    }

    #[cfg(test)]
    pub(crate) fn pipeline_count(&self) -> usize {
        self.0.lock().unwrap().pipelines.len()
    }
}

impl wgpu::PipelineObserver for Recorder {
    fn shader(&self, module: &wgpu::ShaderModule, desc: &wgpu::ShaderModuleDescriptor<'_>, checks: wgpu::ShaderRuntimeChecks) {
        let wgpu::ShaderModuleDescriptor { label: _, source } = desc;
        let wgpu::ShaderSource::Wgsl(wgsl) = source else {
            self.0.lock().unwrap().incomplete = true;
            return;
        };
        let id = digest(b"vork-setup-shader-v1\0", |enc| {
            enc.str(env!("VORK_NAGA_COMPILER"));
            enc.shader_runtime_checks(checks);
            enc.u8(1);
            enc.str(wgsl);
        });
        self.0.lock().unwrap().modules.insert(module.clone(), id);
    }

    fn passthrough(&self, module: &wgpu::ShaderModule, desc: &wgpu::ShaderModuleDescriptorPassthrough<'_>) {
        self.0.lock().unwrap().modules.insert(module.clone(), passthrough_digest(desc, cfg!(target_vendor = "apple")));
    }

    fn group(&self, layout: &wgpu::BindGroupLayout, desc: &wgpu::BindGroupLayoutDescriptor<'_>, variable: bool) {
        let wgpu::BindGroupLayoutDescriptor { label: _, entries } = desc;
        let id = digest(b"vork-setup-bgl-v1\0", |enc| {
            enc.bool(variable);
            enc.slice(entries, DescriptorEncoder::bind_group_layout_entry);
        });
        self.0.lock().unwrap().groups.insert(layout.clone(), id);
    }

    fn layout(&self, layout: &wgpu::PipelineLayout, desc: &wgpu::PipelineLayoutDescriptor<'_>) {
        let wgpu::PipelineLayoutDescriptor { label: _, bind_group_layouts, immediate_size } = desc;
        let mut recipes = self.0.lock().unwrap();
        let mut groups = Vec::with_capacity(bind_group_layouts.len());
        for group in *bind_group_layouts {
            groups.push(match group {
                None => None,
                Some(group) => {
                    let Some(id) = recipes.groups.get(group) else { recipes.incomplete = true; return };
                    Some(*id)
                }
            });
        }
        let id = digest(b"vork-setup-layout-v1\0", |enc| {
            enc.u32(*immediate_size);
            enc.slice(&groups, |enc, group| enc.option(*group, |enc, id| enc.hash(&id)));
        });
        recipes.layouts.insert(layout.clone(), id);
    }

    fn compute(&self, desc: &wgpu::ComputePipelineDescriptor<'_>) {
        let wgpu::ComputePipelineDescriptor { label: _, layout, module, entry_point, compilation_options, cache: _ } = desc;
        let mut recipes = self.0.lock().unwrap();
        let Some(shader) = recipes.modules.get(*module).copied() else { recipes.incomplete = true; return };
        let layout_id = match layout {
            None => None,
            Some(key) => {
                let Some(id) = recipes.layouts.get(*key).copied() else { recipes.incomplete = true; return };
                Some(id)
            }
        };
        let id = digest(b"vork-setup-compute-v1\0", |enc| {
            enc.hash(&shader);
            enc.option(layout_id, |enc, id| enc.hash(&id));
            enc.option(*entry_point, DescriptorEncoder::str);
            enc.compilation_options(compilation_options);
        });
        if crate::setup_audit::enabled() {
            let _ = writeln!(std::io::stderr(), "setup pipeline {:?} {id}", desc.label);
        }
        recipes.pipelines.insert(*id.as_bytes());
    }

    fn render(&self, desc: &wgpu::RenderPipelineDescriptor<'_>) {
        let wgpu::RenderPipelineDescriptor { label: _, layout, vertex, primitive, depth_stencil,
            multisample, fragment, multiview_mask, cache: _ } = desc;
        let wgpu::VertexState { module, entry_point, compilation_options, buffers } = vertex;
        let mut recipes = self.0.lock().unwrap();
        let layout_id = match layout {
            None => None,
            Some(key) => {
                let Some(id) = recipes.layouts.get(*key).copied() else { recipes.incomplete = true; return };
                Some(id)
            }
        };
        let Some(vertex_shader) = recipes.modules.get(*module).copied() else { recipes.incomplete = true; return };
        let fragment_shader = match fragment {
            None => None,
            Some(frag) => {
                let Some(id) = recipes.modules.get(frag.module).copied() else { recipes.incomplete = true; return };
                Some(id)
            }
        };
        let id = digest(b"vork-setup-render-v1\0", |enc| {
            enc.option(layout_id, |enc, id| enc.hash(&id));
            enc.hash(&vertex_shader);
            enc.option(*entry_point, DescriptorEncoder::str);
            enc.compilation_options(compilation_options);
            enc.slice(buffers, DescriptorEncoder::vertex_buffer_layout);
            enc.option(fragment.as_ref().zip(fragment_shader), |enc, (frag, shader)| {
                let wgpu::FragmentState { module: _, entry_point, compilation_options, targets } = frag;
                enc.hash(&shader);
                enc.option(*entry_point, DescriptorEncoder::str);
                enc.compilation_options(compilation_options);
                enc.slice(targets, |enc, target| enc.option(target.as_ref(), DescriptorEncoder::color_target_state));
            });
            enc.primitive_state(primitive);
            enc.option(depth_stencil.as_ref(), DescriptorEncoder::depth_stencil_state);
            enc.multisample_state(multisample);
            enc.option(*multiview_mask, |enc, mask| enc.u32(mask.get()));
        });
        if crate::setup_audit::enabled() {
            let _ = writeln!(std::io::stderr(), "setup pipeline {:?} {id}", desc.label);
        }
        recipes.pipelines.insert(*id.as_bytes());
    }

    fn mesh(&self, _: &wgpu::MeshPipelineDescriptor<'_>) {
        self.0.lock().unwrap().incomplete = true;
    }
}

fn passthrough_digest(desc: &wgpu::ShaderModuleDescriptorPassthrough<'_>, apple: bool) -> Hash {
    let wgpu::ShaderModuleDescriptorPassthrough {
        label: _,
        num_workgroups,
        math_mode,
        spirv,
        dxil,
        hlsl,
        metallib,
        msl,
        glsl,
        wgsl,
    } = desc;
    debug_assert!(dxil.is_none() && hlsl.is_none() && glsl.is_none() && wgsl.is_none());
    let code = if apple {
        [metallib.as_deref(), msl.as_deref().map(str::as_bytes)]
    } else {
        [spirv.as_deref().map(bytemuck::cast_slice), None]
    };
    digest(b"vork-setup-passthrough-v1\0", |enc| {
        enc.u32(num_workgroups.0);
        enc.u32(num_workgroups.1);
        enc.u32(num_workgroups.2);
        if apple {
            enc.shader_math_mode(*math_mode);
        }
        for input in code {
            enc.option(input, DescriptorEncoder::bytes);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_hash(encode: impl FnOnce(&mut DescriptorEncoder<'_>)) -> Hash {
        digest(b"test-v1\0", encode)
    }

    #[test]
    fn descriptor_encoding_distinguishes_semantic_fields_and_ignores_labels() {
        let base_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut writable = base_entry;
        writable.ty = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let mut sized = base_entry;
        sized.ty = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: std::num::NonZeroU64::new(16),
        };

        let h0 = encode_hash(|enc| enc.bind_group_layout_entry(&base_entry));
        let h1 = encode_hash(|enc| enc.bind_group_layout_entry(&writable));
        let h2 = encode_hash(|enc| enc.bind_group_layout_entry(&sized));
        assert_ne!(h0, h1);
        assert_ne!(h0, h2);
        assert_ne!(h1, h2);

        // Compilation options distinguish constant names, values and zero-init flag.
        let o0 = encode_hash(|enc| enc.compilation_options(&wgpu::PipelineCompilationOptions {
            constants: &[("a", 1.0)],
            zero_initialize_workgroup_memory: true,
        }));
        let o1 = encode_hash(|enc| enc.compilation_options(&wgpu::PipelineCompilationOptions {
            constants: &[("a", 2.0)],
            zero_initialize_workgroup_memory: true,
        }));
        let o2 = encode_hash(|enc| enc.compilation_options(&wgpu::PipelineCompilationOptions {
            constants: &[("a", 1.0)],
            zero_initialize_workgroup_memory: false,
        }));
        assert_ne!(o0, o1);
        assert_ne!(o0, o2);
        assert_ne!(o1, o2);

        // Two recorders observing equivalent descriptors with different labels produce identical catalogues.
        let make = |label: &'static str, samples: u32| -> anyhow::Result<Hash> {
            let (mut device, _) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let recorder = std::sync::Arc::new(Recorder::default());
            device.observe_pipeline_creation(recorder.clone());
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(
                    "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
                     @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }".into(),
                ),
            });
            let _pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState::from(wgpu::TextureFormat::Rgba8Unorm))],
                }),
                multiview_mask: None,
                cache: None,
            });
            recorder.catalogue()
        };
        assert_eq!(make("first", 1).unwrap(), make("second", 1).unwrap());
        assert_ne!(make("first", 1).unwrap(), make("first", 4).unwrap());
    }

    #[test]
    fn noop_recipes_records_moda_capture_pipelines_deterministically() -> anyhow::Result<()> {
        let base = pollster::block_on(crate::Renderer::create_device(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Recipes),
            Default::default(),
            None,
        ))?;
        let base_capture = base.recipe_capture.clone().expect("recipe recorder");
        assert!(base_capture.pipeline_count() > 0, "expected moda_engine capture pipeline to be recorded");
        let base_hash = base_capture.catalogue()?;

        let caps = crate::disk_cache::RasterCapabilities::capture(&base.adapter, &base.device);
        let replay = |caps: &crate::disk_cache::RasterCapabilities| -> anyhow::Result<Hash> {
            let renderer = pollster::block_on(crate::Renderer::create_device(
                crate::DeviceNeeds::ALL,
                crate::DeviceMode::Noop(crate::NoopWork::Recipes),
                Default::default(),
                Some((caps, false)),
            ))?;
            let capture = renderer.recipe_capture.clone().expect("recipe recorder");
            assert!(capture.pipeline_count() > 0);
            capture.catalogue()
        };

        let first = replay(&caps)?;
        let second = replay(&caps)?;
        assert_eq!(first, second, "capture pipeline recording must settle deterministically");
        assert_eq!(first, base_hash);

        let mut single_sample = caps;
        let rgba = single_sample.formats.get_mut("Rgba8Unorm").expect("Rgba8Unorm capabilities");
        let flags = wgpu::TextureFormatFeatureFlags::from_bits_truncate(*rgba)
            - wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4;
        *rgba = flags.bits();
        let single_hash = replay(&single_sample)?;
        assert_ne!(first, single_hash, "capture pipeline sample count must affect the setup catalogue digest");
        Ok(())
    }

    #[test]
    fn apple_passthrough_recipe_distinguishes_math_mode() {
        let msl = Some(std::borrow::Cow::Borrowed("kernel void k() {}"));
        let fast = wgpu::ShaderModuleDescriptorPassthrough {
            msl: msl.clone(),
            math_mode: wgpu::ShaderMathMode::Fast,
            ..Default::default()
        };
        let safe = wgpu::ShaderModuleDescriptorPassthrough {
            msl,
            math_mode: wgpu::ShaderMathMode::Safe,
            ..Default::default()
        };
        assert_ne!(passthrough_digest(&fast, true), passthrough_digest(&safe, true));
    }
}
