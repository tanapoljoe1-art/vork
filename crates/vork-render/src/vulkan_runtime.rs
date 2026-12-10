//! Discover container-mounted NVIDIA ICD entry points without mutating loader
//! environment variables or host manifests. The Vulkan loader still owns dispatch.
use anyhow::{Context, Result};
use ash::vk;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

pub(crate) fn instance(desc: wgpu::InstanceDescriptor, loss: &crate::failure::SessionLoss) -> Result<wgpu::Instance> {
    // GPU-free commands never call this. Report the loader separately from its ICDs.
    let entry = unsafe { ash::Entry::load() }.context(if cfg!(target_os = "windows") {
        "Vulkan loader unavailable (vulkan-1.dll). Install your GPU vendor graphics driver including its Vulkan runtime; do not download individual DLLs"
    } else {
        "Vulkan loader unavailable (libvulkan.so.1). Install libvulkan1 (Debian/Ubuntu), vulkan-loader (Fedora), or vulkan-icd-loader (Arch)"
    })?;
    #[cfg(target_os = "windows")]
    { drop(entry); let _ = loss; Ok(wgpu::Instance::new(desc)) }
    #[cfg(target_os = "linux")]
    nvidia_instance(desc, entry, loss)
}

/// Mesa lavapipe before 26.2 (upstream 63b89856, "gallivm: don't deref a NULL
/// buffer descriptor with an empty exec mask") can segfault in Gallivm when
/// pipelines are created with a `VkPipelineCache` (`sorted_glass_keeps_ray_boundary_identity`).
/// Lavapipe publishes Mesa's package version in `driverInfo` and encodes it in `driverVersion`.
pub(crate) fn lavapipe_gallivm_cache_bug(id: vk::DriverId, info: &str, packed: u32) -> bool {
    if id != vk::DriverId::MESA_LLVMPIPE {
        return false;
    }
    let version = mesa_release(info).unwrap_or_else(|| (
        vk::api_version_major(packed),
        vk::api_version_minor(packed),
        vk::api_version_patch(packed),
    ));
    version < (26, 2, 0)
}

fn mesa_release(info: &str) -> Option<(u32, u32, u32)> {
    let mut parts = info.trim().strip_prefix("Mesa ")?.splitn(3, '.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?;
    let end = patch.find(|c: char| !c.is_ascii_digit()).unwrap_or(patch.len());
    Some((major, minor, patch[..end].parse().ok()?))
}

fn physical_device_driver_properties(
    shared: &wgpu::hal::vulkan::InstanceShared,
    physical: vk::PhysicalDevice,
) -> Option<(vk::DriverId, String, u32)> {
    if shared.instance_api_version() < vk::API_VERSION_1_1 {
        return None;
    }
    let instance = shared.raw_instance();
    let base = unsafe { instance.get_physical_device_properties(physical) };
    let has_driver_properties = base.api_version >= vk::API_VERSION_1_2
        || unsafe { instance.enumerate_device_extension_properties(physical) }
            .ok()
            .is_some_and(|exts| exts.iter().any(|ext| {
                ext.extension_name_as_c_str()
                    .is_ok_and(|name| name == ash::khr::driver_properties::NAME)
            }));
    if !has_driver_properties {
        return None;
    }
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    let driver_version = properties.properties.driver_version;
    let info = driver
        .driver_info_as_c_str()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Some((driver.driver_id, info, driver_version))
}

pub(crate) fn device_has_lavapipe_cache_bug(device: &wgpu::Device) -> bool {
    let Some(hal) = (unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return false;
    };
    physical_device_driver_properties(hal.shared_instance(), hal.raw_physical_device())
        .is_some_and(|(id, info, packed)| lavapipe_gallivm_cache_bug(id, &info, packed))
}

pub(crate) fn adapter_has_lavapipe_cache_bug(adapter: &wgpu::Adapter) -> bool {
    let Some(hal) = (unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return false;
    };
    physical_device_driver_properties(hal.shared_instance(), hal.raw_physical_device())
        .is_some_and(|(id, info, packed)| lavapipe_gallivm_cache_bug(id, &info, packed))
}

#[cfg(test)]
#[test]
fn lavapipe_gallivm_cache_bug_gates_only_affected_mesa_releases() {
    let lavapipe = vk::DriverId::MESA_LLVMPIPE;
    let old = vk::make_api_version(0, 25, 2, 8);
    let fixed = vk::make_api_version(0, 26, 2, 0);
    for info in [
        "Mesa 24.3.10",
        "Mesa 25.2.8-0ubuntu0.24.04.4 (LLVM 20.1.2)",
        "Mesa 26.0.8",
        "Mesa 26.1.9",
    ] {
        assert!(lavapipe_gallivm_cache_bug(lavapipe, info, fixed), "{info}");
    }
    for info in [
        "Mesa 26.2.0",
        "Mesa 26.2.0-devel (git-abcdef)",
        "Mesa 26.2.1",
        "Mesa 27.0.0",
    ] {
        assert!(!lavapipe_gallivm_cache_bug(lavapipe, info, old), "{info}");
    }
    assert!(lavapipe_gallivm_cache_bug(lavapipe, "?", old));
    assert!(!lavapipe_gallivm_cache_bug(lavapipe, "?", fixed));
    assert!(lavapipe_gallivm_cache_bug(lavapipe, "", old));
    assert!(!lavapipe_gallivm_cache_bug(lavapipe, "", fixed));
    for id in [
        vk::DriverId::GOOGLE_SWIFTSHADER,
        vk::DriverId::MESA_RADV,
        vk::DriverId::NVIDIA_PROPRIETARY,
        vk::DriverId::AMD_PROPRIETARY,
        vk::DriverId::INTEL_OPEN_SOURCE_MESA,
    ] {
        assert!(!lavapipe_gallivm_cache_bug(id, "Mesa 25.2.8", old), "{id:?}");
    }
}

/// NVIDIA's Vulkan acceleration-structure runtime can fault inside libcuda
/// when the selected Vulkan device is hidden from CUDA.
#[cfg(target_os = "linux")]
pub(crate) fn nvidia_ray_driver(
    adapter: &wgpu::hal::vulkan::Adapter,
    name: &str,
    loss: &crate::failure::SessionLoss,
) -> Result<Option<libloading::Library>> {
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut ids = vk::PhysicalDeviceIDProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut driver).push_next(&mut ids);
    unsafe {
        adapter.shared_instance().raw_instance()
            .get_physical_device_properties2(adapter.raw_physical_device(), &mut properties);
    }
    if driver.driver_id != vk::DriverId::NVIDIA_PROPRIETARY {
        return Ok(None);
    }
    let library = unsafe { libloading::Library::new("libcuda.so.1") }.with_context(|| {
        format!("{name} Vulkan acceleration structures need libcuda.so.1 from the NVIDIA graphics driver; install or expose the matching driver library, or select another Vulkan adapter")
    })?;
    // Without a mask, leave CUDA initialization to the Vulkan driver.
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some() {
        anyhow::ensure!(
            cuda_exposes_uuid(&library, &ids.device_uuid, loss).context("query CUDA-visible GPUs")?,
            "{name} Vulkan acceleration structures need the rendering GPU visible to CUDA; adjust or unset CUDA_VISIBLE_DEVICES, or select another Vulkan adapter",
        );
    }
    Ok(Some(library))
}

#[cfg(target_os = "linux")]
fn cuda_exposes_uuid(library: &libloading::Library, uuid: &[u8; 16], loss: &crate::failure::SessionLoss) -> Result<bool> {
    // CUDA's driver ABI takes a CUdevice (int) and a CUuuid (16 bytes).
    unsafe {
        let init = library.get::<unsafe extern "C" fn(u32) -> i32>(b"cuInit\0")?;
        let count = library.get::<unsafe extern "C" fn(*mut i32) -> i32>(b"cuDeviceGetCount\0")?;
        let device = library.get::<unsafe extern "C" fn(*mut i32, i32) -> i32>(b"cuDeviceGet\0")?;
        let get_uuid = library.get::<unsafe extern "C" fn(*mut [u8; 16], i32) -> i32>(b"cuDeviceGetUuid\0")?;
        let mut visible = 0;
        let available = |status| -> Result<bool> {
            if status != 0 {
                loss.observe_native(vork_encode::gpu_memory::NativeStatus::Cuda(status));
                loss.check()?;
            }
            Ok(status == 0)
        };
        if !available(init(0))? || !available(count(&mut visible))? {
            return Ok(false);
        }
        for ordinal in 0..visible {
            let mut handle = 0;
            let mut candidate = [0; 16];
            if available(device(&mut handle, ordinal))?
                && available(get_uuid(&mut candidate, handle))?
                && candidate == *uuid
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(target_os = "linux")]
pub fn explicit_driver_selection() -> bool {
    ["VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES",
        "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE"]
        .iter().any(|name| std::env::var_os(name).is_some())
}

#[cfg(target_os = "linux")]
fn supports_direct_loading(entry: &ash::Entry) -> Result<bool> {
    let extensions = unsafe { entry.enumerate_instance_extension_properties(None) }
        .context("Vulkan loader could not enumerate instance extensions for direct driver loading")?;
    Ok(extensions.iter().any(|e| e.extension_name_as_c_str()
        .is_ok_and(|name| name == ash::lunarg::direct_driver_loading::NAME)))
}

/// The CLI can retry a legacy loader in a fresh process with an EGL manifest.
/// Return the failed default probe so the retry can report both attempts.
#[cfg(target_os = "linux")]
pub fn legacy_vulkan_failure() -> Option<anyhow::Error> {
    let entry = unsafe { ash::Entry::load() }.ok()?;
    if supports_direct_loading(&entry).ok()? { return None; }
    let desc = wgpu::InstanceDescriptor {
        flags: wgpu::InstanceFlags::default().with_env(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    };
    let (instance, preferred) = match initialized_instance(&desc, None) {
        Ok(opened) => opened,
        Err(error) => return Some(error),
    };
    let selected = match crate::selected_gpu() {
        Ok(selected) => selected,
        Err(error) => return Some(error),
    };
    legacy_adapter_failure(selected, |requirements| {
        let (adapter, _) = pollster::block_on(crate::default_render_adapter(
            &instance, wgpu::Backends::VULKAN, preferred, requirements, &Default::default(),
        ))?;
        Ok(adapter.get_info())
    })
}

#[cfg(target_os = "linux")]
fn legacy_adapter_failure(
    selected: Option<crate::GpuSelection>,
    probe: impl FnOnce(crate::AdapterRequirements) -> Result<wgpu::AdapterInfo>,
) -> Option<anyhow::Error> {
    // Discovery checks eligibility without starting the ray runtime.
    let requirements = crate::AdapterRequirements::new(wgpu::Features::empty(), selected);
    let info = match probe(requirements) {
        Ok(info) => info,
        Err(error) => return Some(error),
    };
    if info.device_type == wgpu::DeviceType::Cpu {
        return Some(anyhow::anyhow!("default Vulkan discovery selected software adapter {}", info.name));
    }
    None
}

#[cfg(target_os = "linux")]
fn nvidia_instance(desc: wgpu::InstanceDescriptor, entry: ash::Entry, loss: &crate::failure::SessionLoss) -> Result<wgpu::Instance> {
    discover(loss, explicit_driver_selection(), || supports_direct_loading(&entry), |name| {
        // Keep both libraries resident: an initialized instance can retain ICD
        // pointers even when adapter admission fails and we try the next path.
        static EGL: OnceLock<libloading::Library> = OnceLock::new();
        static GLX: OnceLock<libloading::Library> = OnceLock::new();
        let slot = if name == "libGLX_nvidia.so.0" { &GLX } else { &EGL };
        if slot.get().is_none() {
            let library = unsafe { libloading::Library::new(name) }
                .with_context(|| format!("could not load {name}"))?;
            let _ = slot.set(library);
        }
        let library = slot.get().unwrap();
        let get_proc = *unsafe { library.get::<vk::PFN_vkGetInstanceProcAddr>(b"vk_icdGetInstanceProcAddr\0") }
            .context("NVIDIA ICD does not export vk_icdGetInstanceProcAddr")?;
        nvidia_candidate(&desc, get_proc)
    }, || initialized_instance(&desc, None).map(|(instance, _)| instance))
}

#[cfg(target_os = "linux")]
fn nvidia_candidate(desc: &wgpu::InstanceDescriptor, get_proc: vk::PFN_vkGetInstanceProcAddr) -> Result<wgpu::Instance> {
    // ash's fallback for a missing required entry point panics. A malformed
    // optional ICD must instead fail discovery and allow the other paths.
    anyhow::ensure!(unsafe { get_proc(vk::Instance::null(), c"vkEnumerateInstanceExtensionProperties".as_ptr()) }.is_some(),
        "NVIDIA ICD is missing vkEnumerateInstanceExtensionProperties");
    // Loader discovery happens before the direct ICD is added. In an image
    // without any normal ICD, that initial extension list omits the driver's
    // properties2 extension, which wgpu needs to query descriptor-array features.
    let driver_entry = unsafe { ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: get_proc }) };
    let driver_extensions = unsafe { driver_entry.enumerate_instance_extension_properties(None) }
        .context("NVIDIA ICD could not enumerate its instance extensions")?;
    let properties2 = driver_extensions.iter().any(|e| e.extension_name_as_c_str()
        .is_ok_and(|name| name == ash::khr::get_physical_device_properties2::NAME));
    let drivers = [vk::DirectDriverLoadingInfoLUNARG::default()
        .pfn_get_instance_proc_addr(Some(get_proc))];
    let mut loading = vk::DirectDriverLoadingListLUNARG::default()
        .mode(vk::DirectDriverLoadingModeLUNARG::INCLUSIVE).drivers(&drivers);
    let loading = &mut loading;
    let callback: Box<wgpu::hal::vulkan::CreateInstanceCallback<'_>> = Box::new(move |args| {
        args.extensions.push(ash::lunarg::direct_driver_loading::NAME);
        if properties2 && !args.extensions.contains(&ash::khr::get_physical_device_properties2::NAME) {
            args.extensions.push(ash::khr::get_physical_device_properties2::NAME);
        }
        *args.create_info = (*args.create_info).push_next(loading);
    });
    initialized_instance(desc, Some(callback)).map(|(instance, _)| instance)
}

#[cfg(target_os = "linux")]
fn initialized_instance(
    desc: &wgpu::InstanceDescriptor,
    callback: Option<Box<wgpu::hal::vulkan::CreateInstanceCallback<'_>>>,
) -> Result<(wgpu::Instance, wgpu::Adapter)> {
    let hal_desc = wgpu::hal::InstanceDescriptor {
        name: "vork", flags: desc.flags, memory_budget_thresholds: desc.memory_budget_thresholds,
        backend_options: desc.backend_options.clone(), telemetry: None, display: None,
    };
    // Use the fallible HAL initializer for ordinary discovery too: Instance::new
    // discards the native backend initialization errors needed for diagnosis.
    let ordinary = callback.is_none();
    let hal = unsafe { wgpu::hal::vulkan::Instance::init_with_callback(&hal_desc, callback) }
        .map_err(|error| {
            // The HAL retains native initialization errors behind an Arc.
            let status = std::error::Error::source(&error).and_then(|cause| {
                let cause = cause
                    .downcast_ref::<std::sync::Arc<dyn std::error::Error + Send + Sync>>()
                    .map_or(cause, |source| source.as_ref());
                cause.downcast_ref::<vk::Result>()
            });
            let absent = ordinary && status == Some(&vk::Result::ERROR_INCOMPATIBLE_DRIVER);
            let message = "Vulkan loader could not initialize the driver";
            if absent {
                anyhow::Error::new(error).context(crate::NoEligibleAdapter(message.into()))
            } else {
                anyhow::Error::new(error).context(message)
            }
        })?;
    // from_hal resets core flags to defaults, which re-enables indirect-command
    // validation in release builds. Preserve the same policy as the native HAL.
    let mut core = unsafe { wgpu::wgc::instance::Instance::from_hal_instance::<wgpu::hal::api::Vulkan>("vork".into(), hal) };
    core.flags = desc.flags;
    let instance = unsafe { wgpu::Instance::from_core(core) };
    // Do not publish/cache an instance until the same adapter request used by
    // Renderer succeeds. An ICD can initialize yet expose no usable adapter.
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })).map_err(|error| {
        let diagnostic = adapter_failure(&instance, &error);
        match diagnostic {
            Ok((message, true)) => anyhow::Error::new(error).context(crate::NoEligibleAdapter(message)),
            Ok((message, false)) => anyhow::Error::new(error).context(message),
            Err(native) => native,
        }
    })?;
    Ok((instance, adapter))
}

pub(crate) fn adapter_failure(instance: &wgpu::Instance, error: &impl std::fmt::Display) -> anyhow::Result<(String, bool)> {
    let driver = if cfg!(target_os = "windows") {
        "Vulkan loader is available, but no usable driver/device was exposed. Install the vendor Vulkan graphics driver and check device access"
    } else {
        "Vulkan loader is available, but no usable driver/device was exposed. Install the vendor Vulkan ICD and check device access. NVIDIA containers need graphics driver libraries mounted by NVIDIA Container Toolkit, not only compute/utility access"
    };
    let Some(hal) = (unsafe { instance.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return Ok((format!("{driver}; native adapter error: {error}"), true));
    };
    let raw = hal.shared_instance().raw_instance();
    Ok(match unsafe { raw.enumerate_physical_devices() } {
        Ok(devices) if !devices.is_empty() => {
            let mut any_graphics = false;
            let details: Vec<_> = devices.into_iter().map(|device| {
                let properties = unsafe { raw.get_physical_device_properties(device) };
                let name = properties.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| "unnamed Vulkan device".into());
                let graphics = unsafe { raw.get_physical_device_queue_family_properties(device) }
                    .iter().any(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::GRAPHICS));
                any_graphics |= graphics;
                format!("{name} (graphics queue: {graphics})")
            }).collect();
            (format!("GPU driver enumerated {}, but none could be opened as a graphics adapter. Compute-only hardware cannot gain graphics/ray capabilities from container flags; use supported graphics hardware such as an NVIDIA L4. Native adapter error: {error}", details.join(", ")), !any_graphics)
        }
        Ok(_) => (format!("{driver}; native adapter error: {error}"), true),
        Err(native) => return Err(anyhow::Error::new(native).context(format!("Vulkan driver failed to enumerate physical devices; native adapter error: {error}. Check the vendor driver installation and device access"))),
    })
}

// Follow NVIDIA's desktop ICD choice: EGL is the fallback when X11 client
// libraries (and thus GLX) are unavailable. EGL can expose an adapter yet crash
// in Xlib surface queries, so adapter admission alone cannot prefer it to GLX.
// Discovery candidates must succeed through adapter admission, not just dlopen.
#[cfg(target_os = "linux")]
const NVIDIA_DRIVERS: [&str; 2] = ["libGLX_nvidia.so.0", "libEGL_nvidia.so.0"];

#[cfg(target_os = "linux")]
fn discover<T>(
    loss: &crate::failure::SessionLoss,
    selected: bool,
    probe: impl FnOnce() -> Result<bool>,
    mut candidate: impl FnMut(&'static str) -> Result<T>,
    ordinary: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let health = vork_encode::gpu_memory::DeviceHealth::new(loss.clone());
    if selected { return health.checked(ordinary()); }
    let mut failures = Vec::new();
    match health.checked(probe()) {
        Ok(true) => for name in NVIDIA_DRIVERS {
            match health.checked(candidate(name)) {
                Ok(value) => return Ok(value),
                Err(error) => { loss.check()?; failures.push((name, error)); }
            }
        },
        Ok(false) => failures.push(("direct driver loading discovery",
            anyhow::anyhow!("the Vulkan loader does not advertise VK_LUNARG_direct_driver_loading"))),
        Err(error) => failures.push(("direct driver loading discovery", error)),
    }
    loss.check()?;
    health.checked(ordinary()).map_err(|error| {
        if failures.is_empty() { return error; }
        let diagnostic = DiscoveryFailure { probes: failures, ordinary: format!("{error:#}") };
        error.context(diagnostic)
    })
}

// Context preserves ordinary discovery's native type for callers' downcasts,
// while retaining every optional native error and displaying all cause chains.
#[cfg(target_os = "linux")]
#[derive(Debug)]
struct DiscoveryFailure {
    probes: Vec<(&'static str, anyhow::Error)>,
    ordinary: String,
}

#[cfg(target_os = "linux")]
impl std::fmt::Display for DiscoveryFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "No usable Vulkan driver/device")?;
        for (name, error) in &self.probes { write!(f, "; {name}: {error:#}")?; }
        write!(f, "; ordinary Vulkan discovery: {}", self.ordinary)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn legacy_egl_retry_requires_ray_queries_without_starting_ray_runtime() {
        let info = wgpu::AdapterInfo {
            name: "Vulkan test adapter".into(), vendor: crate::constants::NVIDIA_VENDOR_ID, device: 0,
            device_type: wgpu::DeviceType::DiscreteGpu, device_pci_bus_id: String::new(),
            driver: "NVIDIA".into(), driver_info: String::new(), backend: wgpu::Backend::Vulkan,
            subgroup_min_size: 32, subgroup_max_size: 32, transient_saves_memory: false,
        };
        let probe = |features| legacy_adapter_failure(None, |requirements| {
            requirements.check_driver(&info, features, true, || -> Result<()> {
                panic!("legacy discovery must leave the ray runtime unrequested")
            })?;
            Ok(info.clone())
        });
        let full = wgpu::Features::all();
        let raster = full - wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        let error = probe(raster).unwrap();
        assert!(error.root_cause().to_string().contains("EXPERIMENTAL_RAY_QUERY"), "{error:#}");
        assert!(probe(full).is_none());
    }

    #[test]
    #[ignore = "requires Vulkan; set VORK_GPU_TESTS=1"]
    fn imported_instance_preserves_indirect_validation_policy() -> Result<()> {
        anyhow::ensure!(std::env::var("VORK_GPU_TESTS").as_deref() == Ok("1"),
            "GPU test requires VORK_GPU_TESTS=1 and a working Vulkan adapter");
        for enabled in [false, true] {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.flags = wgpu::InstanceFlags::DEBUG;
            desc.flags.set(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL, enabled);
            let (_, adapter) = initialized_instance(&desc, None)?;
            let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
            let report = device.generate_allocator_report().context("Vulkan allocation report")?;
            let validation = report.allocations.iter().any(|a|
                a.name.contains("Indirect dispatch validation destination buffer"));
            assert_eq!(validation, enabled, "HAL import must retain the requested validation policy");
        }
        Ok(())
    }

    #[test]
    fn broken_optional_driver_does_not_block_ordinary_driver() {
        for stage in ["library load", "symbol lookup", "extension enumeration", "instance initialization", "adapter request"] {
            let mut tried = Vec::new();
            let result = discover(&Default::default(), false, || Ok(true), |name| {
                tried.push(name);
                Err(anyhow::Error::new(vk::Result::ERROR_INITIALIZATION_FAILED).context(stage))
            }, || Ok("ordinary adapter"));
            assert_eq!(result.unwrap(), "ordinary adapter", "{stage}");
            assert_eq!(tried, NVIDIA_DRIVERS);
        }
    }

    #[test]
    fn egl_is_tried_after_glx_fails() {
        for stage in ["library load", "symbol lookup", "extension enumeration", "instance initialization", "adapter request"] {
            let mut tried = Vec::new();
            let result = discover(&Default::default(), false, || Ok(true), |name| {
                tried.push(name);
                if name == NVIDIA_DRIVERS[0] { anyhow::bail!(stage); }
                Ok("headless EGL adapter")
            }, || panic!("working EGL fallback must win"));
            assert_eq!(result.unwrap(), "headless EGL adapter");
            assert_eq!(tried, NVIDIA_DRIVERS);
        }
    }

    #[test]
    fn desktop_icd_is_preferred_even_when_egl_can_render() {
        let result = discover(&Default::default(), false, || Ok(true), |name| {
            assert_eq!(name, "libGLX_nvidia.so.0");
            Ok("GLX adapter")
        }, || panic!("working GLX must win"));
        assert_eq!(result.unwrap(), "GLX adapter");
    }

    #[test]
    fn all_failed_paths_keep_native_causes() {
        let error = discover::<()>(&Default::default(), false, || Ok(true), |name| {
            Err(anyhow::Error::new(vk::Result::ERROR_INITIALIZATION_FAILED).context(name))
        }, || Err(anyhow::Error::new(vk::Result::ERROR_INCOMPATIBLE_DRIVER).context("ordinary init"))).unwrap_err();
        let diagnostic = error.to_string();
        for text in NVIDIA_DRIVERS.into_iter().chain(["ordinary init", "Initialization of an object", "Unable to find a Vulkan driver"]) {
            assert!(diagnostic.contains(text), "missing {text}: {diagnostic}");
        }
        let failures = &error.downcast_ref::<DiscoveryFailure>().unwrap().probes;
        assert_eq!(failures.len(), 2);
        assert_eq!(failures[0].1.downcast_ref::<vk::Result>(), Some(&vk::Result::ERROR_INITIALIZATION_FAILED));
        assert_eq!(failures[1].1.downcast_ref::<vk::Result>(), Some(&vk::Result::ERROR_INITIALIZATION_FAILED));
        assert_eq!(error.downcast_ref::<vk::Result>(), Some(&vk::Result::ERROR_INCOMPATIBLE_DRIVER));
    }

    #[test]
    fn explicit_selection_never_probes_or_falls_back() {
        for works in [false, true] {
            let result = discover(&Default::default(), true, || panic!("explicit selection must bypass probe"),
                |_| panic!("explicit selection must bypass candidates"),
                || if works { Ok(()) } else { anyhow::bail!("selected driver failed") });
            assert_eq!(result.is_ok(), works);
            if let Err(error) = result { assert_eq!(error.to_string(), "selected driver failed"); }
        }
    }

    #[test]
    fn unavailable_direct_loading_uses_ordinary_discovery() {
        assert_eq!(discover(&Default::default(), false, || Ok(false), |_| panic!("unsupported extension"), || Ok(42)).unwrap(), 42);
        assert_eq!(discover(&Default::default(), false, || anyhow::bail!("extension enumeration failed"), |_| panic!("failed probe"), || Ok(42)).unwrap(), 42);
        let error = discover::<()>(&Default::default(), false, || anyhow::bail!("extension enumeration failed"),
            |_| panic!("failed probe"), || anyhow::bail!("ordinary failed")).unwrap_err();
        assert!(error.to_string().contains("extension enumeration failed"));
        assert!(error.to_string().contains("ordinary failed"));
    }

    #[test]
    fn native_icd_enumeration_failure_falls_back() {
        unsafe extern "system" fn enumerate(_: *const std::ffi::c_char, _: *mut u32, _: *mut vk::ExtensionProperties) -> vk::Result {
            vk::Result::ERROR_INITIALIZATION_FAILED
        }
        unsafe extern "system" fn get_proc(_: vk::Instance, name: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
            if unsafe { std::ffi::CStr::from_ptr(name) } == c"vkEnumerateInstanceExtensionProperties" {
                Some(unsafe { std::mem::transmute::<vk::PFN_vkEnumerateInstanceExtensionProperties, unsafe extern "system" fn()>(enumerate) })
            } else { None }
        }
        let desc = wgpu::InstanceDescriptor::new_without_display_handle();
        let mut attempts = 0;
        let result = discover(&Default::default(), false, || Ok(true), |_| {
            attempts += 1;
            let error = nvidia_candidate(&desc, get_proc).err().unwrap();
            assert_eq!(error.downcast_ref::<vk::Result>(), Some(&vk::Result::ERROR_INITIALIZATION_FAILED));
            Err(error)
        }, || Ok("ordinary adapter"));
        assert_eq!(result.unwrap(), "ordinary adapter");
        assert_eq!(attempts, 2);
    }

    #[test]
    fn missing_required_icd_entry_point_is_an_error() {
        unsafe extern "system" fn missing(_: vk::Instance, _: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction { None }
        let error = nvidia_candidate(&wgpu::InstanceDescriptor::new_without_display_handle(), missing).err().unwrap();
        assert!(error.to_string().contains("vkEnumerateInstanceExtensionProperties"));
    }
}
