//! Shared Metal argument-buffer assignment and Naga-to-MSL lowering for the
//! native and diagnostic/preparation backends.

use alloc::{borrow::ToOwned as _, format, string::String, vec::Vec};

#[cfg(metal)]
pub(crate) const MAX_VERTEX_BUFFERS: u32 = if 31 < crate::MAX_VERTEX_BUFFERS as u32 {
    31
} else {
    crate::MAX_VERTEX_BUFFERS as u32
};

pub(crate) fn place_immediates(size: u32, buffers: &mut u32) -> Option<u32> {
    if size == 0 {
        return None;
    }
    let slot = *buffers;
    *buffers += 1;
    Some(slot)
}

#[cfg_attr(not(metal), allow(dead_code))]
pub(crate) struct BindingSlots {
    pub(crate) buffer: u32,
    pub(crate) slots: [u8; 3],
}

pub(crate) fn place_binding(
    entry: &wgt::BindGroupLayoutEntry,
    stage: wgt::ShaderStages,
    buffers: &mut u32,
    arrays: &mut Vec<(u32, u32)>,
) -> Option<BindingSlots> {
    if !entry.visibility.contains(stage) {
        return None;
    }
    let buffer = *buffers;
    if let Some(count) = entry.count {
        arrays.push((buffer, count.get()));
    }
    let slots = entry.ty.metal_resource_slots(entry.count);
    *buffers += u32::from(slots[0]);
    Some(BindingSlots { buffer, slots })
}

#[cfg(metal)]
pub(crate) fn bind_target_for_entry(
    entry: &wgt::BindGroupLayoutEntry,
    binding: &BindingSlots,
    textures: u32,
    samplers: u32,
    immutable_buffers: &mut usize,
) -> naga::back::msl::BindTarget {
    let mut target = naga::back::msl::BindTarget::default();
    if entry.count.is_some() {
        target.buffer = Some(binding.buffer as _);
        if (binding.buffer as usize) < usize::BITS as usize {
            *immutable_buffers |= 1usize << binding.buffer;
        }
        return target;
    }
    match entry.ty {
        wgt::BindingType::Buffer { ty, .. } => {
            target.buffer = Some(binding.buffer as _);
            match ty {
                wgt::BufferBindingType::Uniform
                | wgt::BufferBindingType::Storage { read_only: true } => {
                    if (binding.buffer as usize) < usize::BITS as usize {
                        *immutable_buffers |= 1usize << binding.buffer;
                    }
                }
                wgt::BufferBindingType::Storage { read_only: false } => {
                    target.mutable = true;
                }
            }
        }
        wgt::BindingType::Sampler { .. } => {
            target.sampler = Some(naga::back::msl::BindSamplerTarget::Resource(
                samplers as _,
            ));
        }
        wgt::BindingType::Texture { .. } => {
            target.texture = Some(textures as _);
        }
        wgt::BindingType::StorageTexture { access, .. } => {
            target.texture = Some(textures as _);
            target.mutable = match access {
                wgt::StorageTextureAccess::ReadOnly => false,
                wgt::StorageTextureAccess::WriteOnly
                | wgt::StorageTextureAccess::ReadWrite
                | wgt::StorageTextureAccess::Atomic => true,
            };
        }
        wgt::BindingType::AccelerationStructure { .. } => {
            target.buffer = Some(binding.buffer as _);
        }
        wgt::BindingType::ExternalTexture => {
            target.external_texture = Some(naga::back::msl::BindExternalTextureTarget {
                planes: [textures as _, (textures + 1) as _, (textures + 2) as _],
                params: binding.buffer as _,
            });
        }
    }
    target
}

#[cfg(metal)]
pub(crate) const fn convert_vertex_format_to_naga(
    format: wgt::VertexFormat,
) -> naga::back::msl::VertexFormat {
    match format {
        wgt::VertexFormat::Uint8 => naga::back::msl::VertexFormat::Uint8,
        wgt::VertexFormat::Uint8x2 => naga::back::msl::VertexFormat::Uint8x2,
        wgt::VertexFormat::Uint8x4 => naga::back::msl::VertexFormat::Uint8x4,
        wgt::VertexFormat::Sint8 => naga::back::msl::VertexFormat::Sint8,
        wgt::VertexFormat::Sint8x2 => naga::back::msl::VertexFormat::Sint8x2,
        wgt::VertexFormat::Sint8x4 => naga::back::msl::VertexFormat::Sint8x4,
        wgt::VertexFormat::Unorm8 => naga::back::msl::VertexFormat::Unorm8,
        wgt::VertexFormat::Unorm8x2 => naga::back::msl::VertexFormat::Unorm8x2,
        wgt::VertexFormat::Unorm8x4 => naga::back::msl::VertexFormat::Unorm8x4,
        wgt::VertexFormat::Snorm8 => naga::back::msl::VertexFormat::Snorm8,
        wgt::VertexFormat::Snorm8x2 => naga::back::msl::VertexFormat::Snorm8x2,
        wgt::VertexFormat::Snorm8x4 => naga::back::msl::VertexFormat::Snorm8x4,
        wgt::VertexFormat::Uint16 => naga::back::msl::VertexFormat::Uint16,
        wgt::VertexFormat::Uint16x2 => naga::back::msl::VertexFormat::Uint16x2,
        wgt::VertexFormat::Uint16x4 => naga::back::msl::VertexFormat::Uint16x4,
        wgt::VertexFormat::Sint16 => naga::back::msl::VertexFormat::Sint16,
        wgt::VertexFormat::Sint16x2 => naga::back::msl::VertexFormat::Sint16x2,
        wgt::VertexFormat::Sint16x4 => naga::back::msl::VertexFormat::Sint16x4,
        wgt::VertexFormat::Unorm16 => naga::back::msl::VertexFormat::Unorm16,
        wgt::VertexFormat::Unorm16x2 => naga::back::msl::VertexFormat::Unorm16x2,
        wgt::VertexFormat::Unorm16x4 => naga::back::msl::VertexFormat::Unorm16x4,
        wgt::VertexFormat::Snorm16 => naga::back::msl::VertexFormat::Snorm16,
        wgt::VertexFormat::Snorm16x2 => naga::back::msl::VertexFormat::Snorm16x2,
        wgt::VertexFormat::Snorm16x4 => naga::back::msl::VertexFormat::Snorm16x4,
        wgt::VertexFormat::Float16 => naga::back::msl::VertexFormat::Float16,
        wgt::VertexFormat::Float16x2 => naga::back::msl::VertexFormat::Float16x2,
        wgt::VertexFormat::Float16x4 => naga::back::msl::VertexFormat::Float16x4,
        wgt::VertexFormat::Float32 => naga::back::msl::VertexFormat::Float32,
        wgt::VertexFormat::Float32x2 => naga::back::msl::VertexFormat::Float32x2,
        wgt::VertexFormat::Float32x3 => naga::back::msl::VertexFormat::Float32x3,
        wgt::VertexFormat::Float32x4 => naga::back::msl::VertexFormat::Float32x4,
        wgt::VertexFormat::Uint32 => naga::back::msl::VertexFormat::Uint32,
        wgt::VertexFormat::Uint32x2 => naga::back::msl::VertexFormat::Uint32x2,
        wgt::VertexFormat::Uint32x3 => naga::back::msl::VertexFormat::Uint32x3,
        wgt::VertexFormat::Uint32x4 => naga::back::msl::VertexFormat::Uint32x4,
        wgt::VertexFormat::Sint32 => naga::back::msl::VertexFormat::Sint32,
        wgt::VertexFormat::Sint32x2 => naga::back::msl::VertexFormat::Sint32x2,
        wgt::VertexFormat::Sint32x3 => naga::back::msl::VertexFormat::Sint32x3,
        wgt::VertexFormat::Sint32x4 => naga::back::msl::VertexFormat::Sint32x4,
        wgt::VertexFormat::Unorm10_10_10_2 => naga::back::msl::VertexFormat::Unorm10_10_10_2,
        wgt::VertexFormat::Unorm8x4Bgra => naga::back::msl::VertexFormat::Unorm8x4Bgra,
        wgt::VertexFormat::Float64
        | wgt::VertexFormat::Float64x2
        | wgt::VertexFormat::Float64x3
        | wgt::VertexFormat::Float64x4 => {
            unimplemented!()
        }
    }
}

#[cfg(metal)]
pub(crate) fn build_vertex_buffer_mappings(
    vertex_buffers: &[crate::VertexBufferLayout<'_>],
    max_vertex_buffers: u32,
) -> Vec<naga::back::msl::VertexBufferMapping> {
    let mut mappings = Vec::with_capacity(vertex_buffers.len());
    for (i, vbl) in vertex_buffers.iter().enumerate() {
        let mut attributes = Vec::with_capacity(vbl.attributes.len());
        for attribute in vbl.attributes.iter() {
            attributes.push(naga::back::msl::AttributeMapping {
                shader_location: attribute.shader_location,
                offset: attribute.offset as u32,
                format: convert_vertex_format_to_naga(attribute.format),
            });
        }
        mappings.push(naga::back::msl::VertexBufferMapping {
            id: max_vertex_buffers - 1 - i as u32,
            stride: if vbl.array_stride > 0 {
                vbl.array_stride.try_into().unwrap()
            } else {
                vbl.attributes
                    .iter()
                    .map(|attribute| attribute.offset + attribute.format.size())
                    .max()
                    .unwrap_or(0)
                    .try_into()
                    .unwrap()
            },
            step_mode: match (vbl.array_stride == 0, vbl.step_mode) {
                (true, _) => naga::back::msl::VertexBufferStepMode::Constant,
                (false, wgt::VertexStepMode::Vertex) => {
                    naga::back::msl::VertexBufferStepMode::ByVertex
                }
                (false, wgt::VertexStepMode::Instance) => {
                    naga::back::msl::VertexBufferStepMode::ByInstance
                }
            },
            attributes,
        });
    }
    mappings
}

#[cfg(metal)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_naga_to_msl<'a>(
    naga_shader: &'a crate::NagaShader,
    bounds_checks: wgt::ShaderRuntimeChecks,
    entry_point: &str,
    constants: &naga::back::PipelineConstants,
    zero_initialize_workgroup_memory: bool,
    ep_resources: &naga::back::msl::EntryPointResources,
    vertex_buffer_mappings: &[naga::back::msl::VertexBufferMapping],
    allow_and_force_point_size: bool,
    naga_stage: naga::ShaderStage,
    lang_version: (u8, u8),
) -> Result<
    (
        alloc::borrow::Cow<'a, naga::Module>,
        alloc::borrow::Cow<'a, naga::valid::ModuleInfo>,
        String,
        naga::back::msl::TranslationInfo,
    ),
    crate::PipelineError,
> {
    let stage_bit = crate::auxil::map_naga_stage(naga_stage);
    let (module, module_info) = naga::back::pipeline_constants::process_overrides(
        &naga_shader.module,
        &naga_shader.info,
        Some((naga_stage, entry_point)),
        constants,
    )
    .map_err(|e| crate::PipelineError::PipelineConstants(stage_bit, format!("MSL: {e:?}")))?;

    let bounds_check_policy = if bounds_checks.bounds_checks {
        naga::proc::BoundsCheckPolicy::Restrict
    } else {
        naga::proc::BoundsCheckPolicy::Unchecked
    };

    let options = naga::back::msl::Options {
        lang_version,
        inline_samplers: Default::default(),
        spirv_cross_compatibility: false,
        fake_missing_bindings: false,
        per_entry_point_map: naga::back::msl::EntryPointResourceMap::from([(
            entry_point.to_owned(),
            ep_resources.clone(),
        )]),
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: bounds_check_policy,
            buffer: bounds_check_policy,
            image_load: bounds_check_policy,
            // TODO: support bounds checks on binding arrays
            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
        },
        zero_initialize_workgroup_memory,
        force_loop_bounding: bounds_checks.force_loop_bounding,
    };

    let pipeline_options = naga::back::msl::PipelineOptions {
        entry_point: Some((naga_stage, entry_point.to_owned())),
        allow_and_force_point_size,
        vertex_pulling_transform: true,
        vertex_buffer_mappings: vertex_buffer_mappings.to_vec(),
    };

    let (source, info) =
        naga::back::msl::write_string(&module, &module_info, &options, &pipeline_options)
            .map_err(|e| crate::PipelineError::Linkage(stage_bit, format!("MSL: {e:?}")))?;
    Ok((module, module_info, source, info))
}

/// Slang's single-field ParameterBlock tables have flexible resource tails.
/// Compile them at pipeline creation using the *declared* binding capacity,
/// never the device limit or the populated prefix. Fixed-size tables and data
/// buffers are not rewritten. Reject unfamiliar declarations rather than guess
/// an ABI. This accepts the pinned Slang form `Table constant* name [[buffer(N)]]`.
pub(crate) fn specialize_argument_arrays(source: &str, counts: &[(u32, u32)]) -> Result<String, String> {
    let mut edits = Vec::new();
    for (start, _) in source.match_indices("struct ") {
        let rest = &source[start + "struct ".len()..];
        let Some((head, rest)) = rest.split_once('{') else { continue };
        if head.contains(';') { continue; } // A forward declaration, not a definition.
        let Some((body, _)) = rest.split_once('}') else { continue };
        if !body.contains("[];") { continue; }
        let name = head.trim();
        let field = body.trim();
        if name.split_whitespace().count() != 1 || field.matches(';').count() != 1
            || !(field.starts_with("texture") || field.starts_with("depth")
                || field.starts_with("sampler ") || field.contains(" device*"))
        {
            return Err(format!("Unsupported flexible Metal argument table: {name}"));
        }
        let parameter = format!("{name} constant*");
        let mut capacity = None;
        for tail in source.split(&parameter).skip(1) {
            // A helper's table pointer has no buffer attribute. Only an entry
            // point's physical slot connects this declaration to the layout.
            let tail = tail.trim_start();
            let Some((_, after_name)) = tail.split_once(char::is_whitespace) else { continue };
            let Some(slot) = after_name.trim_start().strip_prefix("[[buffer(") else { continue };
            let slot: u32 = slot.split_once(")]]").ok_or("Malformed Metal buffer attribute")?.0
                .parse().map_err(|_| "Malformed Metal buffer slot")?;
            let count = counts.iter().find(|&&(index, _)| index == slot)
                .ok_or_else(|| format!("Flexible Metal table {name} at buffer {slot} has no binding-array capacity"))?.1;
            if count == 0 || capacity.is_some_and(|previous| previous != count) {
                return Err(format!("Conflicting Metal argument capacities for {name}"));
            }
            capacity = Some(count);
        }
        let count = capacity.ok_or_else(|| format!("Flexible Metal table {name} has no bound entry parameter"))?;
        let offset = source.len() - rest.len() + body.find("[];").unwrap();
        edits.push((offset, count));
    }
    let mut output = source.to_owned();
    for (offset, count) in edits.into_iter().rev() {
        output.replace_range(offset..offset + 2, &format!("[{count}]"));
    }
    if output.contains("[];") {
        return Err("Unresolved flexible Metal array declaration".into());
    }
    Ok(output)
}
