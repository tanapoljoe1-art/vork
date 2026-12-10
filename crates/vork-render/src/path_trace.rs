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

fn encode_rt_interface(hash: &mut blake3::Hasher, interface: &vk::RayTracingPipelineInterfaceCreateInfoKHR<'_>) {
    let vk::RayTracingPipelineInterfaceCreateInfoKHR {
        s_type: _,
        p_next,
        max_pipeline_ray_payload_size,
        max_pipeline_ray_hit_attribute_size,
        _marker: _,
    } = *interface;
    debug_assert!(p_next.is_null());
    hash.update(&max_pipeline_ray_payload_size.to_le_bytes());
    hash.update(&max_pipeline_ray_hit_attribute_size.to_le_bytes());
}

fn encode_rt_group(hash: &mut blake3::Hasher, group: &vk::RayTracingShaderGroupCreateInfoKHR<'_>) {
    let vk::RayTracingShaderGroupCreateInfoKHR {
        s_type: _,
        p_next,
        ty,
        general_shader,
        closest_hit_shader,
        any_hit_shader,
        intersection_shader,
        p_shader_group_capture_replay_handle,
        _marker: _,
    } = *group;
    debug_assert!(p_next.is_null() && p_shader_group_capture_replay_handle.is_null());
    hash.update(&ty.as_raw().to_le_bytes());
    hash.update(&general_shader.to_le_bytes());
    hash.update(&closest_hit_shader.to_le_bytes());
    hash.update(&any_hit_shader.to_le_bytes());
    hash.update(&intersection_shader.to_le_bytes());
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

    fn encode(&self, hash: &mut blake3::Hasher) {
        let Self { kind, name, group, interface, flags, recursion_depth } = self;
        hash.update(b"vulkan-path-library-state-v1\0");
        hash.update(&kind.as_raw().to_le_bytes());
        let name = name.to_bytes();
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name);
        encode_rt_group(hash, group);
        encode_rt_interface(hash, interface);
        hash.update(&flags.as_raw().to_le_bytes());
        hash.update(&recursion_depth.to_le_bytes());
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

    fn encode(&self, hash: &mut blake3::Hasher) {
        let Self { interface, dynamic, recursion_depth } = self;
        hash.update(b"vulkan-path-link-state-v1\0");
        encode_rt_interface(hash, interface);
        hash.update(&(dynamic.len() as u64).to_le_bytes());
        for state in dynamic {
            hash.update(&state.as_raw().to_le_bytes());
        }
        hash.update(&recursion_depth.to_le_bytes());
    }

    fn executable_recipe(&self, library_recipes: impl ExactSizeIterator<Item = blake3::Hash>) -> blake3::Hash {
        let mut recipe = blake3::Hasher::new();
        recipe.update(EXECUTABLE_CACHE_RECIPE);
        self.encode(&mut recipe);
        recipe.update(&(library_recipes.len() as u64).to_le_bytes());
        for library in library_recipes {
            recipe.update(library.as_bytes());
        }
        recipe.finalize()
    }
}

pub(crate) fn setup_library_state(recipe: &mut blake3::Hasher, link: bool) {
    recipe.update(b"vulkan-path-setup-library-state-v1\0");
    LibraryState::new(true).encode(recipe);
    LibraryState::new(false).encode(recipe);
    recipe.update(&[u8::from(link)]);
    if link {
        LinkState::new().encode(recipe);
        recipe.update(EXECUTABLE_CACHE_RECIPE);
    }
}

const EXECUTABLE_CACHE_RECIPE: &[u8] = b"queued path executable v3\0";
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

    pub(crate) fn surface_recipe(self, stage: &StageCode) -> blake3::Hash {
        if stage.builtin_compute { self.compute_recipe(stage.digest) }
        else { self.library_recipe(&LibraryState::new(true), stage.digest) }
    }

    fn library_recipe(self, state: &LibraryState, stage: blake3::Hash) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        hash.update(b"vulkan-path-library-v3\0");
        state.encode(&mut hash);
        hash.update(self.0.as_bytes());
        hash.update(stage.as_bytes());
        hash.finalize()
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
    let mut changed_attr = LibraryState::new(true);
    changed_attr.interface = changed_attr.interface.max_pipeline_ray_hit_attribute_size(16);
    assert!(!ledger.contains(&layout.library_recipe(&changed_attr, stages[0])));
    let changed_layout = LayoutKey(blake3::hash(b"uniform buffer"));
    assert!(!ledger.contains(&changed_layout.library_recipe(&LibraryState::new(true), stages[0])));

    let mut setup_no_link = blake3::Hasher::new();
    setup_library_state(&mut setup_no_link, false);
    let mut setup_link = blake3::Hasher::new();
    setup_library_state(&mut setup_link, true);
    assert_ne!(setup_no_link.finalize(), setup_link.finalize());

    let link = LinkState::new();
    let exec_a = link.executable_recipe(ledger.into_iter());
    let mut changed_link = LinkState::new();
    changed_link.interface = changed_link.interface.max_pipeline_ray_payload_size(32);
    assert_ne!(exec_a, changed_link.executable_recipe(ledger.into_iter()));
    let mut changed_dynamic = LinkState::new();
    changed_dynamic.dynamic = [vk::DynamicState::VIEWPORT];
    assert_ne!(exec_a, changed_dynamic.executable_recipe(ledger.into_iter()));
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
    general: Option<Compiler>,
    native_enabled: bool,
    native: std::sync::OnceLock<CacheLoad<Option<Compiler>>>,
}

impl LibraryCache {
    pub(crate) fn new(store: Store, adapter: wgpu::AdapterInfo, general: Compiler, native_enabled: bool) -> Self {
        Self { identity: Some((store, adapter)), general: Some(general), native_enabled, ..Self::default() }
    }

    pub(crate) fn start_cache(&self, device: &wgpu::Device) {
        if !self.native_enabled { return; }
        let Some((store, adapter)) = &self.identity else { return; };
        self.native.get_or_init(|| {
            let (device, store, adapter, general) = (device.clone(), store.clone(), adapter.clone(), self.general.clone());
            CacheLoad::start("queued path", move || {
                if let Some(general) = general {
                    general.queued_path_archive(store, &adapter)
                } else {
                    Compiler::queued_path(device, store, adapter)
                }
            })
        });
    }

    pub(crate) fn compiler(&self, device: &wgpu::Device) -> Option<&Compiler> {
        self.start_cache(device);
        self.native.get()?.get().as_ref()
    }

    pub(crate) fn opened_cache(&self) -> Option<&Compiler> {
        self.native.get()?.opened()?.as_ref()
    }

    pub(crate) fn link_slot(
        &self,
        mode: u32,
        layout: LayoutKey,
        code: &[StageCode],
        active_callables: Option<&std::collections::BTreeSet<u32>>,
    ) -> LinkedSlot {
        let mut hash = blake3::Hasher::new();
        let mut active_count = 0u32;
        for (index, stage) in code.iter().enumerate() {
            if index == 0 || (!stage.is_unused() && active_callables.is_none_or(|active| active.contains(&(index as u32)))) {
                hash.update(&(index as u32).to_le_bytes());
                hash.update(stage.digest.as_bytes());
                active_count += 1;
            }
        }
        if active_count > 1 {
            hash.update(&(code.len() as u32).to_le_bytes());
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

    /// Evict a warmup-only library entry once no concurrent builder or live
    /// executable still references it, so intermediate `vk::Pipeline` handles
    /// are destroyed during setup instead of accumulating until the 256-entry cap.
    fn release_unreferenced(&self, key: LibraryKey) -> bool {
        release_unreferenced_slot(&mut self.libraries.lock().unwrap(), key)
    }
}

fn release_unreferenced_slot<T>(
    entries: &mut std::collections::HashMap<LibraryKey, Arc<std::sync::Mutex<Option<Arc<T>>>>>,
    key: LibraryKey,
) -> bool {
    let removable = entries.get(&key).is_some_and(|slot| {
        Arc::strong_count(slot) == 1
            && slot
                .lock()
                .unwrap()
                .as_ref()
                .is_none_or(|lib| Arc::strong_count(lib) == 1)
    });
    if removable {
        entries.remove(&key);
    }
    removable
}

#[test]
fn warmup_library_eviction_preserves_in_flight_and_executable_references() {
    let key = (LayoutKey(blake3::hash(b"layout")), true, blake3::hash(b"stage"));
    let mut entries: std::collections::HashMap<LibraryKey, Arc<std::sync::Mutex<Option<Arc<u32>>>>> =
        Default::default();
    let lib = Arc::new(42u32);
    let slot = Arc::new(std::sync::Mutex::new(Some(lib.clone())));
    entries.insert(key, slot.clone());

    // Held by both an in-flight slot clone and a live executable handle.
    assert!(!release_unreferenced_slot(&mut entries, key));
    assert!(entries.contains_key(&key));

    // Drop the in-flight slot clone; live executable reference still keeps it.
    drop(slot);
    assert!(!release_unreferenced_slot(&mut entries, key));
    assert!(entries.contains_key(&key));

    // Once no executable holds the library, warmup eviction drops it.
    drop(lib);
    assert!(release_unreferenced_slot(&mut entries, key));
    assert!(!entries.contains_key(&key));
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

#[derive(Clone)]
pub(crate) struct WarmedLibrary(#[allow(dead_code)] Arc<Library>);

enum PipelineInfo<'a> {
    Compute(vk::ComputePipelineCreateInfo<'a>),
    Trace(vk::RayTracingPipelineCreateInfoKHR<'a>),
}

fn create_vulkan_pipeline(
    d: &wgpu::Device,
    hal: &wgpu::hal::vulkan::Device,
    device: &ash::Device,
    trace: &khr::ray_tracing_pipeline::Device,
    compiler: &crate::pipelines::Compiler,
    path_compiler: Option<&crate::pipelines::Compiler>,
    cache: &LibraryCache,
    mode: u32,
    info: PipelineInfo<'_>,
    code_bytes: usize,
    label: &str,
    recipe: blake3::Hash,
) -> Result<(vk::Pipeline, std::ops::Range<std::time::Instant>)> {
    let identity = cache.identity.as_ref();
    let failure = identity.map(|(store, _)| store.path("pipeline-failure", 1, recipe));
    if let Some(message) = failure
        .as_deref()
        .and_then(crate::disk_cache::read)
        .and_then(|bytes| String::from_utf8(bytes).ok())
    {
        return Err(crate::failure::PipelineFailure::error(message));
    }
    let label = crate::slang_forward::vulkan_stage_pipeline_label(mode, label);
    use wgpu::hal::vulkan::PipelineCacheLookup;
    // NVIDIA can link an executable from cached libraries under
    // FAIL_ON_PIPELINE_COMPILE_REQUIRED even when the link itself is
    // absent from the probed cache. Probe only caches recorded as
    // holding this recipe, and otherwise capture into a writable cache.
    let executable_link = matches!(&info, PipelineInfo::Trace(info)
        if info.stage_count == 0 && !info.p_library_info.is_null());
    let lookup = if executable_link && path_compiler.is_some() {
        PipelineCacheLookup::ProbeRecorded
    } else {
        PipelineCacheLookup::Probe
    };
    compiler.path_pipeline(path_compiler.map(|_| recipe), |cache| {
        let _permit = vork_slang::compile_memory::driver(
            vork_slang::compile_memory::DriverWork::new(
                vork_slang::compile_memory::DriverTarget::Spirv,
                vork_slang::compile_memory::DriverStage::Path,
                code_bytes,
            ),
        );
        let _driver = vork_slang::progress::driver_guard();
        let _progress = vork_slang::progress::Job::pipeline(&label);
        let driver_start = std::time::Instant::now();
        let create = |cache: Option<&wgpu::hal::vulkan::PipelineCache>| {
            let call = |raw, flags| unsafe {
                match info {
                    PipelineInfo::Compute(info) => {
                        device.create_compute_pipelines(raw, &[info.flags(info.flags | flags)], None)
                    }
                    PipelineInfo::Trace(info) => trace.create_ray_tracing_pipelines(
                        Default::default(),
                        raw,
                        &[info.flags(info.flags | flags)],
                        None,
                    ),
                }
            };
            // The compiler and the path stages use the same Vulkan device.
            unsafe { hal.create_cached_pipeline(cache, lookup, call) }
        };
        let pipelines = cache
            .and_then(|cache| cache.with_hal_cache::<wgpu::hal::api::Vulkan, _>(|cache| create(Some(cache))))
            .unwrap_or_else(|| create(None))
            .map_err(|(partial, error)| {
                for pipeline in partial.into_iter().filter(|pipeline| *pipeline != vk::Pipeline::null()) {
                    unsafe { device.destroy_pipeline(pipeline, None) }
                }
                error
            })
            .map_err(|error| {
                let adapter = identity
                    .map(|(_, adapter)| crate::compile_adapter(adapter))
                    .unwrap_or_else(|| "unknown adapter (driver unavailable)".into());
                let message = format!(
                    "Pipeline {label:?} failed on {adapter} ({error}). Completed cache entries are retained."
                );
                // Allocation and device-loss failures can be transient.
                if error == vk::Result::ERROR_INVALID_SHADER_NV && let Some(path) = &failure {
                    crate::record_pipeline_failure(path, &message);
                }
                crate::failure::PipelineFailure::error(message)
            })?;
        let driver_end = std::time::Instant::now();
        unsafe { hal.set_object_name(pipelines[0], &label) };
        crate::timing::creation(
            d,
            &label,
            "pipeline",
            0.,
            (driver_end - driver_start).as_secs_f64() * 1000.,
        );
        Ok((pipelines[0], driver_start..driver_end))
    })
}

impl Executable {
    pub(crate) fn new(
        d: &wgpu::Device,
        compiler: &crate::pipelines::Compiler,
        layout: wgpu::PipelineLayout,
        code: &[StageCode],
        mode: u32,
        libraries: (&LibraryCache, LayoutKey),
        active_callables: Option<&std::collections::BTreeSet<u32>>,
    ) -> Result<Arc<Self>> {
        Self::prepare(d,compiler,layout,code,mode,libraries,Prepare::Executable,active_callables,None)?.context("missing linked path executable")
    }

    pub(crate) fn new_cancellable(
        d: &wgpu::Device,
        compiler: &crate::pipelines::Compiler,
        layout: wgpu::PipelineLayout,
        code: &[StageCode],
        mode: u32,
        libraries: (&LibraryCache, LayoutKey),
        active_callables: Option<&std::collections::BTreeSet<u32>>,
        cancel: &crate::pipelines::VariantCancel,
    ) -> Result<Arc<Self>> {
        Self::prepare(d,compiler,layout,code,mode,libraries,Prepare::Executable,active_callables,Some(cancel))?.context("missing linked path executable")
    }

    /// Pre-compile and cache one Vulkan callable material library as soon as its
    /// SPIR-V is ready so Slang codegen and NVIDIA driver compiles overlap.
    pub(crate) fn warm_callable_library(
        d: &wgpu::Device,
        compiler: &crate::pipelines::Compiler,
        layout: &wgpu::PipelineLayout,
        stage: &StageCode,
        mode: u32,
        (cache, key): (&LibraryCache, LayoutKey),
    ) -> Result<WarmedLibrary> {
        let path_compiler = cache.compiler(d);
        let active_compiler = path_compiler.unwrap_or(compiler);
        type Vk = wgpu::hal::api::Vulkan;
        let hal = unsafe { d.as_hal::<Vk>() }.context("path trace requires Vulkan")?;
        let device = hal.raw_device();
        let instance = hal.shared_instance().raw_instance();
        let trace = khr::ray_tracing_pipeline::Device::new(instance, device);
        let raw_layout = layout
            .with_path_layout::<Vk, _>(|l| l.raw_handle())
            .context("Vulkan path pipeline layout unavailable")?;
        let slot = {
            let mut entries = cache.libraries.lock().unwrap();
            if entries.len() >= 256 {
                entries.retain(|_, slot| {
                    Arc::strong_count(slot) > 1
                        || slot.lock().unwrap().as_ref().is_some_and(|lib| Arc::strong_count(lib) > 1)
                });
            }
            entries.entry((key, false, stage.digest)).or_default().clone()
        };
        let mut cached = slot.lock().unwrap();
        if let Some(library) = cached.as_ref() {
            return Ok(WarmedLibrary(library.clone()));
        }
        let words = ash::util::read_spv(&mut std::io::Cursor::new(stage.bytes.as_ref()))?;
        let module = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }?;
        let state = LibraryState::new(false);
        let shader = vk::PipelineShaderStageCreateInfo::default()
            .stage(state.kind)
            .module(module)
            .name(state.name);
        let info = vk::RayTracingPipelineCreateInfoKHR::default()
            .stages(std::slice::from_ref(&shader))
            .groups(std::slice::from_ref(&state.group))
            .library_interface(&state.interface)
            .flags(state.flags)
            .layout(raw_layout)
            .max_pipeline_ray_recursion_depth(state.recursion_depth);
        let recipe = key.library_recipe(&state, stage.digest);
        let handle = create_vulkan_pipeline(
            d,
            &hal,
            device,
            &trace,
            active_compiler,
            path_compiler,
            cache,
            mode,
            PipelineInfo::Trace(info),
            stage.bytes.len(),
            "path material library",
            recipe,
        );
        unsafe { device.destroy_shader_module(module, None) };
        let (handle, _) = handle?;
        let library = Arc::new(Library {
            device: device.clone(),
            _owner: d.clone(),
            handle,
            recipe,
        });
        *cached = Some(library.clone());
        Ok(WarmedLibrary(library))
    }

    pub(crate) fn warm_stage(d:&wgpu::Device,compiler:&crate::pipelines::Compiler,
        layout:wgpu::PipelineLayout,code:&[StageCode],cache:&LibraryCache,key:LayoutKey, mode:u32, link:bool) -> Result<()> {
        // An engine stage can carry fixed engine callables (the medium leg).
        ensure!(!code.is_empty() && code[1..].iter().all(|stage| stage.fixed),"setup requires one engine stage and only fixed engine callables");
        let target = if link { Prepare::Link } else { Prepare::Library };
        Self::prepare(d,compiler,layout,code,mode,(cache,key),target,None,None)?;
        Ok(())
    }

    fn prepare(d:&wgpu::Device,compiler:&crate::pipelines::Compiler,layout:wgpu::PipelineLayout,
        code:&[StageCode],mode:u32,(cache,key): (&LibraryCache, LayoutKey),target: Prepare,
        active_callables: Option<&std::collections::BTreeSet<u32>>,
        cancel: Option<&crate::pipelines::VariantCancel>) -> Result<Option<Arc<Self>>> {
        if let Some(cancel) = cancel { cancel.check()?; }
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
        let create = |info: PipelineInfo, code_bytes: usize, label: &str, recipe: blake3::Hash| -> Result<_> {
            create_vulkan_pipeline(
                d, &hal, device, &result.trace, compiler, path_compiler, cache, mode,
                info, code_bytes, label, recipe,
            )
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
            ensure!(code.len()==1,"built-in compute stage must have no callable units");
            result.max_invocations = result.max_invocations.min(
                d.limits().max_compute_workgroups_per_dimension
                    .saturating_mul(crate::passes::path::BUILTIN_SURFACE_WIDTH),
            );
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
            let trace_compute = std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some();
            let compute_start = std::time::Instant::now();
            if trace_compute {
                vork_slang::progress::line(format!("path compute stage {mode} start bytes={}", stage.bytes.len()));
            }
            let pipeline = create(PipelineInfo::Compute(info), stage.bytes.len(),
                crate::slang_forward::VULKAN_COMPUTE_STAGE_LABEL, recipe);
            if trace_compute {
                vork_slang::progress::line(format!("path compute stage {mode} done {:.3}s bytes={}", compute_start.elapsed().as_secs_f64(), stage.bytes.len()));
            }
            unsafe { device.destroy_shader_module(module, None); }
            result.pipeline = pipeline?.0;
            audit(stage, feedback);
            return Ok((target==Prepare::Executable).then(||Arc::new(result)));
        }
        let trace_libraries = std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some();
        let mut sbt_groups: Vec<Option<usize>> = vec![None; code.len()];
        let creation = (|| -> Result<Option<vk::Pipeline>> {
            let link_state = LinkState::new();
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&link_state.dynamic);
            let mut misses = 0;
            let mut engine_compiles = 0;
            let mut engine_feedback = false;
            let mut compile_time = [std::time::Duration::ZERO; 2];
            // Reserve slots before dispatch so equal units share a creation and the
            // ordered results retain the shader binding table's original indices.
            // Unused (unreachable) callable slots are skipped and left zeroed in the SBT.
            let slots: Vec<_> = {
                let mut entries = cache.libraries.lock().unwrap();
                if entries.len() >= 256 {
                    entries.retain(|_, slot| Arc::strong_count(slot) > 1 ||
                        slot.lock().unwrap().as_ref().is_some_and(|lib| Arc::strong_count(lib) > 1));
                }
                code.iter().enumerate()
                    .filter(|&(index, stage)| index == 0 || (!stage.is_unused() && active_callables.is_none_or(|active| active.contains(&(index as u32)))))
                    .map(|(index, stage)| {
                        let slot = entries.entry((key, index == 0, stage.digest)).or_default().clone();
                        (index, stage, slot)
                    }).collect()
            };
            let batch = std::time::Instant::now();
            let build = |(index, stage, slot): &(usize, &StageCode, LibrarySlot)| {
                if let Some(cancel) = cancel { cancel.check()?; }
                let mut cached = slot.lock().unwrap();
                if let Some(library) = cached.as_ref() {
                    return Ok((library.clone(), None));
                }
                if let Some(cancel) = cancel { cancel.check()?; }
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
                let label = if *index == 0 {
                    crate::slang_forward::VULKAN_RAYGEN_LIBRARY_LABEL
                } else {
                    "path material library"
                };
                let recipe = key.library_recipe(&state, stage.digest);
                let handle = create(PipelineInfo::Trace(info), stage.bytes.len(), label, recipe);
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
            for ((index, _, _), (library, timing)) in slots.iter().zip(results) {
                sbt_groups[*index] = Some(*linked_groups.entry(library.handle).or_insert_with(|| {
                    let group = result.libraries.len();
                    result.libraries.push(library);
                    group
                }));
                if let Some((elapsed, flags)) = timing {
                    misses += 1;
                    compile_time[usize::from(*index != 0)] += elapsed;
                    if *index == 0 {
                        engine_feedback = flags.contains(vk::PipelineCreationFeedbackFlags::VALID);
                        engine_compiles = usize::from(!flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT));
                    }
                }
            }
            let handles: Vec<_> = result.libraries.iter().map(|lib| lib.handle).collect();
            let imports = vk::PipelineLibraryCreateInfoKHR::default().libraries(&handles);
            let info = vk::RayTracingPipelineCreateInfoKHR::default()
                .layout(raw_layout)
                .max_pipeline_ray_recursion_depth(link_state.recursion_depth)
                .library_interface(&link_state.interface)
                .library_info(&imports)
                .dynamic_state(&dynamic);
            if trace_libraries {
                vork_slang::progress::line(format!(
                    "path trace libraries: {} hits, {misses} misses; raygen {:.3}s, material units {:.3}s",
                    slots.len() - misses,
                    compile_time[0].as_secs_f64(),
                    compile_time[1].as_secs_f64()
                ));
                vork_slang::progress::line(format!("path library batch wall: {:.3}s", batch.elapsed().as_secs_f64()));
                if engine_feedback {
                    vork_slang::progress::line(format!("path trace: {engine_compiles} engine compilations (Vulkan application-cache feedback)"));
                }
            }
            if target == Prepare::Library { return Ok(None); }
            if let Some(cancel) = cancel { cancel.check()?; }
            let started = std::time::Instant::now();
            let mut feedback = vk::PipelineCreationFeedback::default();
            let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut feedback);
            let info = if trace_libraries && feedback_supported {
                info.push_next(&mut feedback_info)
            } else {
                info
            };
            let recipe = link_state.executable_recipe(result.libraries.iter().map(|library| library.recipe));
            let (pipeline, driver) = create(PipelineInfo::Trace(info), slots.iter().map(|(_, stage, _)| stage.bytes.len()).sum(),
                "path library link", recipe)?;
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
        let pipeline = creation.context("preparing path raygen and surface stages");
        if target != Prepare::Executable {
            if let Ok(Some(pipeline)) = pipeline {
                result.pipeline = pipeline;
            }
            drop(result);
            cache.release_unreferenced((key, true, code[0].digest));
            pipeline?;
            return Ok(None);
        }
        let Some(pipeline) = pipeline? else { return Ok(None) };
        result.pipeline = pipeline;
        let has_calls = result.libraries.len() > 1;
        let count = if has_calls { u32::try_from(code.len())? } else { 1 };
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
                    "path trace stage {mode} group stack bytes: raygen {raygen_stack}, largest callable {callable_stack} (callables {})",
                    group_count.saturating_sub(1)
                ));
            }
            let mem = device
                .map_memory(result.memory, 0, vk::WHOLE_SIZE, Default::default())?
                .cast::<u8>();
            std::ptr::write_bytes(mem.add((start - address) as usize), 0, (count as usize) * stride as usize);
            for (index, group) in sbt_groups.into_iter().take(count as usize).enumerate() {
                if let Some(group) = group {
                    let handle = &handles[group * h..][..h];
                    mem.add((start - address) as usize + index * stride as usize)
                        .copy_from_nonoverlapping(handle.as_ptr(), h);
                }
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
