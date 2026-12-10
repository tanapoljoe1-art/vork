//! Opt-in capture of finalized MSL installed on the no-op backend, for both
//! `macci-capture` diagnostics and macOS package Metal library preparation.

use alloc::{
    format,
    string::{String, ToString as _},
    vec::Vec,
};
use core::sync::atomic::{AtomicUsize, Ordering};
use std::{io, path::PathBuf, sync::OnceLock};

use crate::metal_shader::{place_binding, place_immediates, specialize_argument_arrays};
#[cfg(metal)]
use crate::metal_shader::{
    bind_target_for_entry, build_vertex_buffer_mappings, lower_naga_to_msl, MAX_VERTEX_BUFFERS,
};
use wgt::ShaderStages;

/// A renderer may register a sink during release shader preparation to capture
/// every finalized MSL module (fixed passthrough, flexible argument arrays,
/// and Naga-lowered WGSL) with its explicit floating-point math policy.
pub static PREPARE_METAL_SOURCE: OnceLock<fn(&str, wgt::ShaderMathMode)> = OnceLock::new();

const STAGES: [ShaderStages; 5] = [
    ShaderStages::VERTEX,
    ShaderStages::FRAGMENT,
    ShaderStages::COMPUTE,
    ShaderStages::TASK,
    ShaderStages::MESH,
];

#[cfg(metal)]
const NAGA_STAGES: [naga::ShaderStage; 5] = [
    naga::ShaderStage::Vertex,
    naga::ShaderStage::Fragment,
    naga::ShaderStage::Compute,
    naga::ShaderStage::Task,
    naga::ShaderStage::Mesh,
];

#[derive(Debug)]
pub struct BindGroupLayout(Vec<wgt::BindGroupLayoutEntry>);

#[derive(Debug)]
pub struct PipelineLayout {
    argument_array_counts: [Vec<(u32, u32)>; STAGES.len()],
    #[cfg(metal)]
    per_stage_map: Option<[naga::back::msl::EntryPointResources; STAGES.len()]>,
}

#[derive(Debug)]
enum CapturedModule {
    None,
    FlexibleMsl {
        label: String,
        source: String,
        math_mode: wgt::ShaderMathMode,
    },
    #[cfg(metal)]
    Naga {
        shader: crate::NagaShader,
        bounds_checks: wgt::ShaderRuntimeChecks,
    },
}

#[derive(Debug)]
pub struct ShaderModule(CapturedModule);

crate::impl_dyn_resource!(BindGroupLayout, PipelineLayout, ShaderModule);
impl crate::DynBindGroupLayout for BindGroupLayout {}
impl crate::DynPipelineLayout for PipelineLayout {}
impl crate::DynShaderModule for ShaderModule {}

fn directory() -> Option<&'static PathBuf> {
    static DIRECTORY: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIRECTORY
        .get_or_init(|| std::env::var_os("VORK_MACCI_CAPTURE_DIR").map(PathBuf::from))
        .as_ref()
}

fn active() -> bool {
    directory().is_some() || PREPARE_METAL_SOURCE.get().is_some()
}

impl BindGroupLayout {
    pub(super) fn new(desc: &crate::BindGroupLayoutDescriptor) -> Self {
        Self(if active() {
            desc.entries.to_vec()
        } else {
            Vec::new()
        })
    }
}

impl PipelineLayout {
    pub(super) fn new(desc: &crate::PipelineLayoutDescriptor<BindGroupLayout>) -> Self {
        if !active() {
            return Self {
                argument_array_counts: [const { Vec::new() }; STAGES.len()],
                #[cfg(metal)]
                per_stage_map: None,
            };
        }

        let mut argument_array_counts = [const { Vec::new() }; STAGES.len()];
        #[cfg(metal)]
        let mut per_stage_map = PREPARE_METAL_SOURCE.get().map(|_| {
            core::array::from_fn(|_| naga::back::msl::EntryPointResources::default())
        });

        for (index, &stage) in STAGES.iter().enumerate() {
            let mut buffers = 0u32;
            let mut textures = 0u32;
            let mut samplers = 0u32;
            let mut arrays = Vec::new();
            let pc_buffer = place_immediates(desc.immediate_size, &mut buffers);
            let mut need_sizes_buffer = false;
            #[cfg(metal)]
            let mut resources = naga::back::msl::BindingMap::default();
            #[cfg(metal)]
            let mut immutable_buffers = 0usize;

            for (group_index, group) in desc.bind_group_layouts.iter().enumerate() {
                let Some(group) = group else {
                    continue;
                };
                for entry in &group.0 {
                    if let wgt::BindingType::Buffer {
                        ty: wgt::BufferBindingType::Storage { .. },
                        ..
                    } = entry.ty
                    {
                        if entry.visibility.contains(stage) {
                            need_sizes_buffer = true;
                        }
                    }
                    let Some(binding) = place_binding(entry, stage, &mut buffers, &mut arrays)
                    else {
                        continue;
                    };
                    #[cfg(metal)]
                    if per_stage_map.is_some() {
                        let target = bind_target_for_entry(
                            entry,
                            &binding,
                            textures,
                            samplers,
                            &mut immutable_buffers,
                        );
                        resources.insert(
                            naga::ResourceBinding {
                                group: group_index as u32,
                                binding: entry.binding,
                            },
                            target,
                        );
                    }
                    textures += u32::from(binding.slots[1]);
                    samplers += u32::from(binding.slots[2]);
                }
            }

            #[cfg(metal)]
            if let Some(maps) = per_stage_map.as_mut() {
                let sizes_buffer = if need_sizes_buffer || NAGA_STAGES[index] == naga::ShaderStage::Vertex {
                    let slot = buffers;
                    buffers += 1;
                    Some(slot)
                } else {
                    None
                };
                maps[index] = naga::back::msl::EntryPointResources {
                    immediates_buffer: pc_buffer.map(|slot| slot as naga::back::msl::Slot),
                    sizes_buffer: sizes_buffer.map(|slot| slot as naga::back::msl::Slot),
                    resources,
                };
            }
            let _ = (pc_buffer, need_sizes_buffer, textures, samplers, buffers);
            argument_array_counts[index] = arrays;
        }

        Self {
            argument_array_counts,
            #[cfg(metal)]
            per_stage_map,
        }
    }

    pub(super) fn capture(
        &self,
        stage: &crate::ProgrammableStage<ShaderModule>,
        visibility: ShaderStages,
        pipeline: crate::Label<'_>,
        vertex_buffers: &[crate::VertexBufferLayout<'_>],
        allow_and_force_point_size: bool,
    ) -> Result<(), crate::PipelineError> {
        match &stage.module.0 {
            CapturedModule::None => {}
            CapturedModule::FlexibleMsl {
                label,
                source,
                math_mode,
            } => {
                let index = STAGES.iter().position(|&stage| stage == visibility).unwrap();
                let source =
                    specialize_argument_arrays(source, &self.argument_array_counts[index])
                        .map_err(|error| {
                            crate::PipelineError::Linkage(visibility, format!("{label}: {error}"))
                        })?;
                if directory().is_some() {
                    write_source(
                        &source,
                        label,
                        pipeline.unwrap_or_default(),
                        stage.entry_point,
                    )
                    .map_err(|error| crate::PipelineError::Linkage(visibility, error.to_string()))?;
                }
                if let Some(prepare) = PREPARE_METAL_SOURCE.get() {
                    prepare(&source, *math_mode);
                }
            }
            #[cfg(metal)]
            CapturedModule::Naga {
                shader,
                bounds_checks,
            } => {
                if let (Some(prepare), Some(per_stage_map)) =
                    (PREPARE_METAL_SOURCE.get(), &self.per_stage_map)
                {
                    let index = STAGES.iter().position(|&stage| stage == visibility).unwrap();
                    let naga_stage = NAGA_STAGES[index];
                    let mappings = if naga_stage == naga::ShaderStage::Vertex {
                        build_vertex_buffer_mappings(vertex_buffers, MAX_VERTEX_BUFFERS)
                    } else {
                        Vec::new()
                    };
                    let (_, _, source, _) = lower_naga_to_msl(
                        shader,
                        *bounds_checks,
                        stage.entry_point,
                        stage.constants,
                        stage.zero_initialize_workgroup_memory,
                        &per_stage_map[index],
                        &mappings,
                        allow_and_force_point_size,
                        naga_stage,
                        (3, 2),
                    )?;
                    prepare(&source, wgt::ShaderMathMode::Safe);
                }
            }
        }
        let _ = (vertex_buffers, allow_and_force_point_size);
        Ok(())
    }
}

impl ShaderModule {
    pub(super) fn new(
        desc: &crate::ShaderModuleDescriptor,
        shader: crate::ShaderInput,
    ) -> Result<Self, crate::ShaderError> {
        if !active() {
            return Ok(Self(CapturedModule::None));
        }
        match shader {
            crate::ShaderInput::Msl {
                shader: source,
                math_mode,
                ..
            } => {
                let label = desc.label.unwrap_or_default();
                if directory().is_some() && source.trim().is_empty() {
                    return Err(crate::ShaderError::Compilation(format!(
                        "empty Metal module: {label}"
                    )));
                }
                if source.contains("[];") {
                    return Ok(Self(CapturedModule::FlexibleMsl {
                        label: label.into(),
                        source: source.into(),
                        math_mode,
                    }));
                }
                if directory().is_some() {
                    write_source(source, label, "", "")
                        .map_err(|error| crate::ShaderError::Compilation(error.to_string()))?;
                }
                if let Some(prepare) = PREPARE_METAL_SOURCE.get() {
                    if !source.trim().is_empty() {
                        prepare(source, math_mode);
                    }
                }
                Ok(Self(CapturedModule::None))
            }
            #[cfg(metal)]
            crate::ShaderInput::Naga(naga) if PREPARE_METAL_SOURCE.get().is_some() => {
                Ok(Self(CapturedModule::Naga {
                    shader: naga,
                    bounds_checks: desc.runtime_checks,
                }))
            }
            _ => Ok(Self(CapturedModule::None)),
        }
    }
}

fn write_source(source: &str, label: &str, pipeline: &str, entry: &str) -> io::Result<()> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = directory()
        .unwrap()
        .join(NEXT.fetch_add(1, Ordering::Relaxed).to_string());
    std::fs::write(path.with_extension("metal"), source)?;
    std::fs::write(
        path.with_extension("identity"),
        [label, pipeline, entry].join("\0"),
    )
}
