//! The path tracer runs on the frame encoder's Vulkan device. wgpu-core keeps
//! descriptor resources and this executable alive until the submission retires.
use crate::{
    disk_cache::Store,
    passes::path::StageCode,
    pipelines::{CacheLoad, Compiler},
};
use anyhow::{Context, Result, ensure};
use ash::{khr, vk};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct LayoutKey(pub blake3::Hash);
/// Driver-independent values used to construct a Vulkan pipeline library. The
/// handles are supplied separately, with their content identities in the ledger.
#[derive(Debug)]
struct LibraryState {
    kind: vk::ShaderStageFlags,
    name: &'static std::ffi::CStr,
    group: vk::RayTracingShaderGroupCreateInfoKHR<'static>,
    interface: vk::RayTracingPipelineInterfaceCreateInfoKHR<'static>,
    flags: vk::PipelineCreateFlags,
    recursion_depth: u32,
}

impl LibraryState {
    fn new(raygen: bool) -> Self {
        let (kind, name) = if raygen {
            (vk::ShaderStageFlags::RAYGEN_KHR, c"path_raygen")
        } else {
            (vk::ShaderStageFlags::CALLABLE_KHR, c"path_material")
        };
        Self {
            kind, name,
            group: vk::RayTracingShaderGroupCreateInfoKHR::default()
                .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL)
                .general_shader(0)
                .closest_hit_shader(vk::SHADER_UNUSED_KHR)
                .any_hit_shader(vk::SHADER_UNUSED_KHR)
                .intersection_shader(vk::SHADER_UNUSED_KHR),
            interface: vk::RayTracingPipelineInterfaceCreateInfoKHR::default()
                .max_pipeline_ray_hit_attribute_size(8),
            flags: vk::PipelineCreateFlags::LIBRARY_KHR,
            recursion_depth: 1,
        }
    }
}

#[derive(Debug)]
struct LinkState {
    interface: vk::RayTracingPipelineInterfaceCreateInfoKHR<'static>,
    dynamic: [vk::DynamicState; 1],
    recursion_depth: u32,
}

impl LinkState {
    fn new() -> Self {
        Self { interface: vk::RayTracingPipelineInterfaceCreateInfoKHR::default().max_pipeline_ray_hit_attribute_size(8),
            dynamic: [vk::DynamicState::RAY_TRACING_PIPELINE_STACK_SIZE_KHR], recursion_depth: 1 }
    }
}

pub(crate) fn setup_library_state(recipe: &mut blake3::Hasher, link: bool) {
    recipe.update(format!("{:?}/{:?}/{:?}", LibraryState::new(true), LibraryState::new(false), link.then(LinkState::new)).as_bytes());
    if link { recipe.update(EXECUTABLE_CACHE_RECIPE); }
}

const EXECUTABLE_CACHE_RECIPE: &[u8] = b"queued path executable v2";
const COMPUTE_ENTRY: &std::ffi::CStr = c"path_raygen";
const COMPUTE_KIND: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;

impl LayoutKey {
    pub(crate) fn compute_recipe(self, stage: blake3::Hash) -> blake3::Hash {
        blake3::Hasher::new()
            .update(b"vulkan-path-compute-v1")
            .update(&COMPUTE_KIND.as_raw().to_le_bytes())
            .update(COMPUTE_ENTRY.to_bytes_with_nul())
            .update(self.0.as_bytes())
            .update(stage.as_bytes())
            .finalize()
    }

    fn library_recipe(self, state: &LibraryState, stage: blake3::Hash) -> blake3::Hash {
        blake3::Hasher::new()
            .update(b"vulkan-path-library-v2")
            .update(format!("{state:?}").as_bytes())
            .update(self.0.as_bytes())
            .update(stage.as_bytes())
            .finalize()
    }
}
#[test]
fn ledger_matches_only_the_current_stage_and_layout() {
    let layout = LayoutKey(blake3::hash(b"storage buffer"));
    let stages = [blake3::hash(b"first module"), blake3::hash(b"second module")];
    let ledger = stages.map(|stage| layout.library_recipe(&LibraryState::new(true), stage));
    assert!(ledger.contains(&layout.library_recipe(&LibraryState::new(true), stages[1])));
    assert!(!ledger.contains(&layout.library_recipe(&LibraryState::new(true), blake3::hash(b"edited module"))));
    assert!(!ledger.contains(&layout.library_recipe(&LibraryState::new(false), stages[0])));
    assert!(!ledger.contains(&layout.compute_recipe(stages[0])));
    let mut changed_state = LibraryState::new(true);
    changed_state.recursion_depth += 1;
    assert!(!ledger.contains(&layout.library_recipe(&changed_state, stages[0])));
    let changed_layout = LayoutKey(blake3::hash(b"uniform buffer"));
    assert!(!ledger.contains(&changed_layout.library_recipe(&LibraryState::new(true), stages[0])));
}
type LibraryKey = (LayoutKey, bool, blake3::Hash);
type LibrarySlot = Arc<std::sync::Mutex<Option<Arc<Library>>>>;
type LinkedSlot = Arc<std::sync::OnceLock<(crate::graph::TraceVariant, u32)>>;
type StageLinks = std::collections::VecDeque<((LayoutKey, blake3::Hash), LinkedSlot)>;
#[derive(Default)]
pub(crate) struct LibraryCache {
    libraries: std::sync::Mutex<std::collections::HashMap<LibraryKey, LibrarySlot>>,
    links: std::sync::Mutex<std::collections::HashMap<u32, StageLinks>>,
    identity: Option<(Store, wgpu::AdapterInfo)>,
    native_enabled: bool,
    native: std::sync::OnceLock<CacheLoad<Option<Compiler>>>,
}

impl LibraryCache {
    pub(crate) fn new(store: Store, adapter: wgpu::AdapterInfo, native_enabled: bool) -> Self {
        Self { identity: Some((store, adapter)), native_enabled, ..Self::default() }
    }

    pub(crate) fn start_cache(&self, device: &wgpu::Device) {
        if !self.native_enabled { return; }
        let Some((store, adapter)) = &self.identity else { return; };
        self.native.get_or_init(|| {
            let (device, store, adapter) = (device.clone(), store.clone(), adapter.clone());
            CacheLoad::start("queued path", move || Compiler::queued_path(device, store, adapter))
        });
    }

    pub(crate) fn compiler(&self, device: &wgpu::Device) -> Option<&Compiler> {
        self.start_cache(device);
        self.native.get()?.get().as_ref()
    }

    pub(crate) fn opened_cache(&self) -> Option<&Compiler> {
        self.native.get()?.opened()?.as_ref()
    }

    pub(crate) fn link_slot(&self, mode: u32, layout: LayoutKey, code: &[StageCode]) -> LinkedSlot {
        let mut hash = blake3::Hasher::new();
        for stage in code {
            hash.update(stage.digest.as_bytes());
        }
        let key = (layout, hash.finalize());
        // Consecutive installs walk the stage list in order. Keep the current
        // and previous link per stage so unrelated stages cannot evict them.
        let mut cache = self.links.lock().unwrap();
        let links = cache.entry(mode).or_default();
        let slot = links
            .iter()
            .position(|(k, _)| *k == key)
            .and_then(|i| links.remove(i))
            .map(|(_, slot)| slot)
            .unwrap_or_default();
        links.push_front((key, slot.clone()));
        links.truncate(2);
        slot
    }
}
struct Library {
    device: ash::Device,
    _owner: wgpu::Device,
    handle: vk::Pipeline,
    recipe: blake3::Hash,
}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe { self.device.destroy_pipeline(self.handle, None) }
    }
}

/// All bindings in a trace layout are visible to both native stages. Vulkan
/// applies the ordinary limits to sets without binding arrays and the
/// update-after-bind limits to the sum over every set.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DescriptorLimits {
    ordinary: [u32; 6],
    ordinary_total: u32,
    indexed: [u32; 6],
    indexed_total: u32,
}

pub(crate) fn descriptor_limits(device: &wgpu::Device) -> Result<DescriptorLimits, String> {
    let Some(hal) = (unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return Err("a Vulkan device".into());
    };
    let instance = hal.shared_instance().raw_instance();
    let mut rt = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
    let mut indexing = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    let mut accel = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let properties = unsafe {
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut rt)
            .push_next(&mut indexing)
            .push_next(&mut accel);
        instance.get_physical_device_properties2(hal.raw_physical_device(), &mut props);
        props.properties
    };
    if rt.max_ray_dispatch_invocation_count < 1 { return Err("one ray per dispatch (maxRayDispatchInvocationCount)".into()); }
    if rt.max_ray_recursion_depth < 1 {
        return Err("one ray-tracing level (maxRayRecursionDepth)".into());
    }
    let stride = rt
        .shader_group_handle_size
        .next_multiple_of(rt.shader_group_handle_alignment)
        .next_multiple_of(rt.shader_group_base_alignment);
    if stride > rt.max_shader_group_stride {
        return Err(format!("a {stride}-byte shader group stride (maxShaderGroupStride)"));
    }
    let limits = properties.limits;
    let ordinary = [
        limits.max_per_stage_descriptor_uniform_buffers,
        limits.max_per_stage_descriptor_storage_buffers,
        limits.max_per_stage_descriptor_sampled_images,
        limits.max_per_stage_descriptor_storage_images,
        limits.max_per_stage_descriptor_samplers,
        accel.max_per_stage_descriptor_acceleration_structures,
    ];
    let indexed = [
        indexing.max_per_stage_descriptor_update_after_bind_uniform_buffers,
        indexing.max_per_stage_descriptor_update_after_bind_storage_buffers,
        indexing.max_per_stage_descriptor_update_after_bind_sampled_images,
        indexing.max_per_stage_descriptor_update_after_bind_storage_images,
        indexing.max_per_stage_descriptor_update_after_bind_samplers,
        accel.max_per_stage_descriptor_update_after_bind_acceleration_structures,
    ];
    Ok(DescriptorLimits {
        ordinary, indexed, ordinary_total: limits.max_per_stage_resources,
        indexed_total: indexing.max_per_stage_update_after_bind_resources,
    })
}

pub(crate) fn material_headroom(
    limits: &DescriptorLimits,
    groups: &[&[wgpu::BindGroupLayoutEntry]],
) -> Result<(u32, u32, u32), String> {
    let mut headroom = (0, 0, 0);
    for (include_indexed, maxima, total) in [
        (false, limits.ordinary, limits.ordinary_total),
        (
            true,
            limits.indexed,
            limits.indexed_total,
        ),
    ] {
        let mut counts = [0u64; 6];
        for entries in groups {
            if !include_indexed && entries.iter().any(|e| e.count.is_some()) {
                continue;
            }
            for entry in *entries {
                let index = match entry.ty {
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        ..
                    } => 0,
                    wgpu::BindingType::Buffer { .. } => 1,
                    wgpu::BindingType::Texture { .. } => 2,
                    wgpu::BindingType::StorageTexture { .. } => 3,
                    wgpu::BindingType::Sampler(_) => 4,
                    wgpu::BindingType::AccelerationStructure { .. } => 5,
                    _ => unreachable!("unexpected path layout binding"),
                };
                counts[index] += u64::from(entry.count.map_or(1, |n| n.get()));
            }
        }
        let kind = if include_indexed { "update-after-bind" } else { "ordinary" };
        let names = ["uniform buffers", "storage buffers", "sampled images", "storage images", "samplers", "acceleration structures"];
        for ((count, max), name) in counts.into_iter().zip(maxima).zip(names) {
            if count > u64::from(max) {
                return Err(format!("{count} {kind} {name} per shader stage (limit {max})"));
            }
        }
        let count: u64 = counts.iter().sum();
        if count > u64::from(total) {
            return Err(format!("{count} {kind} resources per shader stage (limit {total})"));
        }
        if include_indexed {
            headroom = (maxima[2] - counts[2] as u32, maxima[4] - counts[4] as u32, total - count as u32);
        }
    }
    Ok(headroom)
}

pub(crate) struct Executable {
    libraries: Vec<Arc<Library>>,
    _owner: wgpu::Device,
    device: ash::Device,
    trace: khr::ray_tracing_pipeline::Device,
    _layout: wgpu::PipelineLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    compute: bool,
    table: vk::Buffer,
    memory: vk::DeviceMemory,
    table_charge: Option<wgpu::hal::vulkan::ExternalMemoryCharge>,
    ray: vk::StridedDeviceAddressRegionKHR,
    calls: vk::StridedDeviceAddressRegionKHR,
    stack_size: u32,
    pub(crate) max_invocations: u32,
}
impl std::fmt::Debug for Executable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PathTrace").field(&self.pipeline).finish()
    }
}
impl Drop for Executable {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_buffer(self.table, None);
            self.device.free_memory(self.memory, None);
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Prepare {
    Library,
    Link,
    Executable,
}

impl Executable {
    pub(crate) fn new(
        d: &wgpu::Device,
        compiler: &crate::pipelines::Compiler,
        layout: wgpu::PipelineLayout,
        code: &[StageCode],
        mode: u32,
        libraries: (&LibraryCache, LayoutKey),
    ) -> Result<Arc<Self>> {
        Self::prepare(d,compiler,layout,code,mode,libraries,Prepare::Executable)?.context("missing linked path executable")
    }

    pub(crate) fn warm_stage(d:&wgpu::Device,compiler:&crate::pipelines::Compiler,
        layout:wgpu::PipelineLayout,code:&[StageCode],cache:&LibraryCache,key:LayoutKey, mode:u32, link:bool) -> Result<()> {
        // An engine stage can carry fixed engine callables (the medium leg).
        ensure!(!code.is_empty() && code[1..].iter().all(|stage| stage.fixed),"setup requires one engine stage and only fixed engine callables");
        let target = if link { Prepare::Link } else { Prepare::Library };
        Self::prepare(d,compiler,layout,code,mode,(cache,key),target)?;
        Ok(())
    }

    fn prepare(d:&wgpu::Device,compiler:&crate::pipelines::Compiler,layout:wgpu::PipelineLayout,
        code:&[StageCode],mode:u32,(cache,key): (&LibraryCache, LayoutKey),target: Prepare) -> Result<Option<Arc<Self>>> {
        let path_compiler = cache.compiler(d);
        let compiler = path_compiler.unwrap_or(compiler);
        type Vk = wgpu::hal::api::Vulkan;
        let hal = unsafe { d.as_hal::<Vk>() }.context("path trace requires Vulkan")?;
        let device = hal.raw_device();
        let instance = hal.shared_instance().raw_instance();
        let physical = hal.raw_physical_device();
        let mut props = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
        unsafe {
            instance.get_physical_device_properties2(
                physical,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props),
            );
        }
        let stride = u64::from(props.shader_group_handle_size)
            .next_multiple_of(u64::from(props.shader_group_handle_alignment))
            .next_multiple_of(u64::from(props.shader_group_base_alignment));
        ensure!(
            stride <= u64::from(props.max_shader_group_stride),
            crate::gpu_memory::device_limit("path shader binding table", format_args!("{stride} byte stride"),
                format_args!("maxShaderGroupStride={} bytes", props.max_shader_group_stride),
                "use a device with a larger shader group stride limit")
        );
        let raw_layout = layout
            .with_path_layout::<Vk, _>(|l| l.raw_handle())
            .context("Vulkan path pipeline layout unavailable")?;
        let mut result = Self {
            libraries: Vec::new(),
            _owner: d.clone(),
            device: device.clone(),
            trace: khr::ray_tracing_pipeline::Device::new(instance, device),
            _layout: layout,
            layout: raw_layout,
            pipeline: vk::Pipeline::null(),
            compute: code[0].builtin_compute,
            table: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            table_charge: None,
            ray: Default::default(),
            calls: Default::default(),
            stack_size: 0,
            max_invocations: props.max_ray_dispatch_invocation_count,
        };
        enum PipelineInfo<'a> {
            Compute(vk::ComputePipelineCreateInfo<'a>),
            Trace(vk::RayTracingPipelineCreateInfoKHR<'a>),
        }
        let create = |info: PipelineInfo, code_bytes: usize, entry: Option<&str>, label: &str, recipe: blake3::Hash| -> Result<_> {
            let _permit = vork_slang::compile_memory::driver(code_bytes, entry);
            let _driver = vork_slang::progress::driver_guard();
            let identity = cache.identity.as_ref();
            let failure = identity.map(|(store, _)| store.path("pipeline-failure", 1, recipe));
            if let Some(message) = failure.as_deref().and_then(crate::disk_cache::read)
                .and_then(|bytes| String::from_utf8(bytes).ok())
            {
                return Err(crate::failure::PipelineFailure::error(message));
            }
            let label = format!("path stage {mode} {label}");
            use wgpu::hal::vulkan::PipelineCacheLookup;
            // NVIDIA can link an executable from cached libraries under
            // FAIL_ON_PIPELINE_COMPILE_REQUIRED even when the link itself is
            // new. Give that first link a writable cache so it can be reused.
            let executable_link = matches!(&info, PipelineInfo::Trace(info)
                if info.stage_count == 0 && !info.p_library_info.is_null());
            let lookup = if executable_link && path_compiler.is_some_and(|compiler| !compiler.is_known(&recipe)) {
                PipelineCacheLookup::Capture
            } else {
                PipelineCacheLookup::Probe
            };
            compiler.path_pipeline(path_compiler.map(|_| recipe), |cache| {
                let _progress = vork_slang::progress::Job::pipeline(&label);
                let driver_start = std::time::Instant::now();
                let create = |cache: Option<&wgpu::hal::vulkan::PipelineCache>| {
                    let call = |raw, flags| unsafe {
                        match info {
                            PipelineInfo::Compute(info) => {
                                device.create_compute_pipelines(raw, &[info.flags(info.flags | flags)], None)
                            }
                            PipelineInfo::Trace(info) => result.trace.create_ray_tracing_pipelines(
                                Default::default(), raw, &[info.flags(info.flags | flags)], None),
                        }
                    };
                    // The compiler and the path stages use the same Vulkan device.
                    unsafe { hal.create_cached_pipeline(cache, lookup, call) }
                };
                let pipelines = cache.and_then(|cache| cache.with_hal_cache::<Vk, _>(|cache| create(Some(cache))))
                    .unwrap_or_else(|| create(None))
                .map_err(|(partial, error)| {
                    for pipeline in partial.into_iter().filter(|pipeline| *pipeline != vk::Pipeline::null()) {
                        unsafe { device.destroy_pipeline(pipeline, None) }
                    }
                    error
                }).map_err(|error| {
                    let adapter = identity.map(|(_, adapter)| crate::compile_adapter(adapter))
                        .unwrap_or_else(|| "unknown adapter (driver unavailable)".into());
                    let message = format!("Pipeline {label:?} failed on {adapter} ({error}). Completed cache entries are retained.");
                    // Allocation and device-loss failures can be transient.
                    if error == vk::Result::ERROR_INVALID_SHADER_NV && let Some(path) = &failure {
                        crate::record_pipeline_failure(path, &message);
                    }
                    crate::failure::PipelineFailure::error(message)
                })?;
                let driver_end = std::time::Instant::now();
                crate::timing::creation(d, &label, "pipeline", 0.,
                    (driver_end - driver_start).as_secs_f64() * 1000.);
                Ok((pipelines[0], driver_start..driver_end))
            })
        };
        let feedback_supported = hal.pipeline_creation_feedback_supported();
        let audit = |stage: &StageCode, feedback: vk::PipelineCreationFeedback| {
            if stage.fixed && crate::setup_audit::enabled() {
                let status = if !feedback_supported || !feedback.flags.contains(vk::PipelineCreationFeedbackFlags::VALID) {
                    "unsupported"
                } else if feedback.flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT) {
                    "hit"
                } else {
                    "miss"
                };
                let sensor = if stage.sensor_stage_53 { " with sensor" } else { "" };
                vork_slang::progress::line(format!("vork fixed stage {status}: path stage {mode}{sensor} ({})", stage.digest));
            }
        };
        if result.compute {
            ensure!(code.len()==1,"built-in compute Surface must have no callable units");
            let stage=&code[0];
            let words=ash::util::read_spv(&mut std::io::Cursor::new(stage.bytes.as_ref()))?;
            let module=unsafe {device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words),None)}?;
            let shader=vk::PipelineShaderStageCreateInfo::default().stage(COMPUTE_KIND)
                .module(module).name(COMPUTE_ENTRY);
            let info=vk::ComputePipelineCreateInfo::default().stage(shader).layout(raw_layout);
            let recipe=key.compute_recipe(stage.digest);
            let mut feedback = vk::PipelineCreationFeedback::default();
            let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut feedback);
            let info = if feedback_supported { info.push_next(&mut feedback_info) } else { info };
            let pipeline = create(PipelineInfo::Compute(info), stage.bytes.len(),
                COMPUTE_ENTRY.to_str().ok(), "built-in compute Surface", recipe);
            unsafe { device.destroy_shader_module(module, None); }
            result.pipeline = pipeline?.0;
            audit(stage, feedback);
            return Ok((target==Prepare::Executable).then(||Arc::new(result)));
        }
        let trace_libraries = std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some();
        let mut sbt_groups = Vec::with_capacity(code.len());
        let creation = (|| -> Result<Option<vk::Pipeline>> {
            let LinkState { interface, dynamic: dynamic_states, recursion_depth } = LinkState::new();
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let mut misses = 0;
            let mut engine_compiles = 0;
            let mut engine_feedback = false;
            let mut compile_time = [std::time::Duration::ZERO; 2];
            // Reserve slots before dispatch so equal units share a creation and the
            // ordered results retain the shader binding table's original indices.
            let slots: Vec<_> = {
                let mut entries = cache.libraries.lock().unwrap();
                if entries.len() >= 256 {
                    entries.retain(|_, slot| Arc::strong_count(slot) > 1 ||
                        slot.lock().unwrap().as_ref().is_some_and(|lib| Arc::strong_count(lib) > 1));
                }
                code.iter().enumerate().map(|(index, stage)| {
                    let slot = entries.entry((key, index == 0, stage.digest)).or_default().clone();
                    (index, stage, slot)
                }).collect()
            };
            let batch = std::time::Instant::now();
            let build = |(index, stage, slot): &(usize, &StageCode, LibrarySlot)| {
                let mut cached = slot.lock().unwrap();
                if let Some(library) = cached.as_ref() {
                    return Ok((library.clone(), None));
                }
                let words = ash::util::read_spv(&mut std::io::Cursor::new(stage.bytes.as_ref()))?;
                let module = unsafe {
                    device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                }?;
                let state = LibraryState::new(*index == 0);
                let shader = vk::PipelineShaderStageCreateInfo::default()
                    .stage(state.kind).module(module).name(state.name);
                let info = vk::RayTracingPipelineCreateInfoKHR::default()
                    .stages(std::slice::from_ref(&shader))
                    .groups(std::slice::from_ref(&state.group))
                    .library_interface(&state.interface)
                    .flags(state.flags)
                    .layout(raw_layout)
                    .max_pipeline_ray_recursion_depth(state.recursion_depth);
                let mut feedback = vk::PipelineCreationFeedback::default();
                let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
                let info = if feedback_supported { info.push_next(&mut feedback_info) } else { info };
                let started = std::time::Instant::now();
                let label = if *index == 0 { "path raygen library" } else { "path material library" };
                let recipe = key.library_recipe(&state, stage.digest);
                let handle = create(PipelineInfo::Trace(info), stage.bytes.len(), state.name.to_str().ok(), label, recipe);
                let elapsed = started.elapsed();
                unsafe { device.destroy_shader_module(module, None) };
                let (handle, driver) = handle?;
                if *index == 0 { audit(stage, feedback); }
                let library = Arc::new(Library { device: device.clone(), _owner: d.clone(), handle, recipe });
                *cached = Some(library.clone());
                if trace_libraries {
                    vork_slang::progress::line(format!("path library {index} {} bytes={} start={:.6} end={:.6} driver_start={:.6} driver_end={:.6} feedback={:?}",
                        stage.digest, stage.bytes.len(), started.duration_since(batch).as_secs_f64(),
                        (started.duration_since(batch) + elapsed).as_secs_f64(),
                        driver.start.duration_since(batch).as_secs_f64(), driver.end.duration_since(batch).as_secs_f64(),
                        feedback.flags));
                }
                Ok((library, Some((elapsed, feedback.flags))))
            };
            let independent_misses = slots.iter().filter(|(_, _, slot)| {
                slot.try_lock().is_ok_and(|cached| cached.is_none())
            }).take(2).count();
            let results = if independent_misses == 2 {
                crate::programs::parallel_map(&slots, build)?
            } else {
                slots.iter().map(build).collect::<Result<Vec<_>>>()?
            };
            // Lavapipe 25.2.8 executes a callable once per matching imported
            // group handle. Link each library once and reuse its group in the SBT.
            // Repeated imports are safe once lvp_execute_callable dispatches once.
            let mut linked_groups = std::collections::HashMap::new();
            for (index, (library, timing)) in results.into_iter().enumerate() {
                sbt_groups.push(*linked_groups.entry(library.handle).or_insert_with(|| {
                    let group = result.libraries.len();
                    result.libraries.push(library);
                    group
                }));
                if let Some((elapsed, flags)) = timing {
                    misses += 1;
                    compile_time[usize::from(index != 0)] += elapsed;
                    if index == 0 {
                        engine_feedback = flags.contains(vk::PipelineCreationFeedbackFlags::VALID);
                        engine_compiles = usize::from(!flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT));
                    }
                }
            }
            let handles: Vec<_> = result.libraries.iter().map(|lib| lib.handle).collect();
            let imports = vk::PipelineLibraryCreateInfoKHR::default().libraries(&handles);
            let info = vk::RayTracingPipelineCreateInfoKHR::default()
                .layout(raw_layout)
                .max_pipeline_ray_recursion_depth(recursion_depth)
                .library_interface(&interface)
                .library_info(&imports)
                .dynamic_state(&dynamic);
            if trace_libraries {
                vork_slang::progress::line(format!(
                    "path trace libraries: {} hits, {misses} misses; raygen {:.3}s, material units {:.3}s",
                    code.len() - misses,
                    compile_time[0].as_secs_f64(),
                    compile_time[1].as_secs_f64()
                ));
                vork_slang::progress::line(format!("path library batch wall: {:.3}s", batch.elapsed().as_secs_f64()));
                if engine_feedback {
                    vork_slang::progress::line(format!("path trace: {engine_compiles} engine compilations (Vulkan application-cache feedback)"));
                }
            }
            if target == Prepare::Library { return Ok(None); }
            let started = std::time::Instant::now();
            let mut feedback = vk::PipelineCreationFeedback::default();
            let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut feedback);
            let info = if trace_libraries && feedback_supported {
                info.push_next(&mut feedback_info)
            } else {
                info
            };
            let mut recipe = blake3::Hasher::new();
            recipe.update(EXECUTABLE_CACHE_RECIPE);
            recipe.update(&recursion_depth.to_le_bytes());
            recipe.update(format!("{interface:?}/{dynamic_states:?}").as_bytes());
            for library in &result.libraries {
                recipe.update(library.recipe.as_bytes());
            }
            let (pipeline, driver) = create(PipelineInfo::Trace(info), code.iter().map(|stage| stage.bytes.len()).sum(),
                None, "path library link", recipe.finalize())?;
            if trace_libraries {
                vork_slang::progress::line(format!(
                    "path trace library link: {:.3}s driver={:.6}s feedback={:?}",
                    started.elapsed().as_secs_f64(),
                    driver.end.duration_since(driver.start).as_secs_f64(),
                    feedback.flags
                ));
            }
            Ok(Some(pipeline))
        })();
        let Some(pipeline)=creation.context("preparing path raygen and surface stages")? else {return Ok(None)};
        result.pipeline=pipeline;
        if target == Prepare::Link { return Ok(None); }
        let count = u32::try_from(code.len())?;
        // Vulkan's default stack for one raygen calling callables at recursion
        // depth 1, set explicitly and never zero: Mesa RADV 25.x enables scratch
        // for a trace only when the stack is nonzero, so a raygen that spills
        // registers but calls nothing reads address 0 and loses the device.
        // Remove the 16-byte floor once the oldest supported Mesa sets scratch for
        // ray-tracing dispatches from the shaders' scratch size rather than the
        // pipeline stack size (radv_emit_rt_stack_size, reworked on Mesa main after 25.2).
        let group_stack = |group| unsafe {
            result.trace.get_ray_tracing_shader_group_stack_size(
                result.pipeline,
                group,
                vk::ShaderGroupShaderKHR::GENERAL,
            )
        };
        let group_count = result.libraries.len();
        let raygen_stack = group_stack(0);
        let callable_stack = (1..u32::try_from(group_count)?).map(group_stack).max().unwrap_or(0);
        result.stack_size = u32::try_from(raygen_stack + 2 * callable_stack)?.max(16);
        let size = stride * (u64::from(count) + 1);
        unsafe {
            result.table = device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(
                        vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let needs = device.get_buffer_memory_requirements(result.table);
            let memory_props = instance.get_physical_device_memory_properties(physical);
            let index = (0..memory_props.memory_type_count)
                .find(|&i| {
                    needs.memory_type_bits & (1 << i) != 0
                        && memory_props.memory_types[i as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                })
                .context("host-visible SBT memory")?;
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            result.table_charge = hal.reserve_external("path shader binding table", needs.size)?;
            result.memory = device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(index)
                    .push_next(&mut flags),
                None,
            )?;
            device.bind_buffer_memory(result.table, result.memory, 0)?;
            let address = device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(result.table),
            );
            ensure!(address != 0, "missing path SBT device address");
            let start = address.next_multiple_of(u64::from(props.shader_group_base_alignment));
            let h = props.shader_group_handle_size as usize;
            let handles = result.trace.get_ray_tracing_shader_group_handles(
                result.pipeline,
                0,
                u32::try_from(group_count)?,
                h * group_count,
            )?;
            if trace_libraries {
                vork_slang::progress::line(format!(
                    "path trace group stack bytes: raygen {raygen_stack}, largest callable {callable_stack}"
                ));
            }
            let mem = device
                .map_memory(result.memory, 0, vk::WHOLE_SIZE, Default::default())?
                .cast::<u8>();
            for (index, group) in sbt_groups.into_iter().enumerate() {
                let handle = &handles[group * h..][..h];
                mem.add((start - address) as usize + index * stride as usize)
                    .copy_from_nonoverlapping(handle.as_ptr(), h);
            }
            let flushed = device.flush_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                .memory(result.memory)
                .size(vk::WHOLE_SIZE)]);
            device.unmap_memory(result.memory);
            flushed?;
            result.ray = vk::StridedDeviceAddressRegionKHR {
                device_address: start,
                stride,
                size: stride,
            };
            if count > 1 {
                result.calls = vk::StridedDeviceAddressRegionKHR {
                    device_address: start + stride,
                    stride,
                    size: u64::from(count - 1) * stride,
                };
            }
        }
        Ok(Some(Arc::new(result)))
    }
}
impl wgpu::hal::PathTraceExecutable for Executable {
    unsafe fn record(
        &self,
        encoder: &mut dyn wgpu::hal::DynCommandEncoder,
        groups: [&dyn wgpu::hal::DynBindGroup; 3],
        offset: u32,
        [w, h, d]: [u32; 3],
    ) {
        let encoder = encoder
            .as_any()
            .downcast_ref::<wgpu::hal::vulkan::CommandEncoder>()
            .expect("Vulkan path encoder");
        let sets = groups.map(|g| {
            g.as_any()
                .downcast_ref::<wgpu::hal::vulkan::BindGroup>()
                .expect("Vulkan path group")
                .raw_descriptor_set()
        });
        unsafe {
            let cmd = encoder.raw_handle();
            let point = if self.compute {vk::PipelineBindPoint::COMPUTE} else {vk::PipelineBindPoint::RAY_TRACING_KHR};
            self.device.cmd_bind_pipeline(cmd, point, self.pipeline);
            if !self.compute { self.trace.cmd_set_ray_tracing_pipeline_stack_size(cmd, self.stack_size); }
            self.device
                .cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &sets[..2], &[offset]);
            self.device
                .cmd_bind_descriptor_sets(cmd, point, self.layout, 3, &sets[2..], &[]);
            let stage=vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR | vk::PipelineStageFlags::COMPUTE_SHADER;
            self.device.cmd_pipeline_barrier(cmd,stage | vk::PipelineStageFlags::DRAW_INDIRECT,stage | vk::PipelineStageFlags::DRAW_INDIRECT,vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::INDIRECT_COMMAND_READ)],&[],&[]);
            if self.compute {
                use ash::vk::Handle;
                let buffer=vk::Buffer::from_raw((u64::from(h)<<32)|u64::from(w));
                self.device.cmd_dispatch_indirect(cmd,buffer,u64::from(d));
                return;
            }
            if d==0 {
                self.trace.cmd_trace_rays_indirect(cmd,&self.ray,&Default::default(),&Default::default(),&self.calls,(u64::from(h)<<32)|u64::from(w));
                return;
            }
            self.trace.cmd_trace_rays(
                cmd,
                &self.ray,
                &Default::default(),
                &Default::default(),
                &self.calls,
                w,
                h,
                d,
            );
        }
    }
}
