//! Optional OIDN boundary. All synchronization, host staging and native calls
//! live here; a null denoiser installs none of these resources.
use crate::*;
use std::{
    ffi::{CStr, c_char, c_void},
    path::PathBuf,
    sync::Arc,
};
use vork_scene::v2::Denoiser;
type Handle = *mut c_void;
const OIDN_QUALITY_HIGH: i32 = 6;
pub(crate) mod gpu;
pub(crate) mod sequence;
pub(crate) mod spatial;

// Inputs are bytes; OIDN's maxMemoryMB uses MiB. Camera budget is headroom at
// renderer creation (including any lowering override), so charge only usage
// growth since that same snapshot. Current native headroom also bounds scratch.
fn memory_limit_mb(budget: u64, usage_at_creation: u64, usage: u64, headroom: u64) -> Result<i32> {
    let growth = usage.saturating_sub(usage_at_creation);
    let mb = budget.saturating_sub(growth).min(headroom) / (1024 * 1024);
    if mb == 0 {
        return Err(OutOfMemory("denoising needs more memory; reduce resolution or use --set denoise=false".into()).into());
    }
    Ok(mb.min(i32::MAX as u64) as i32)
}

// OIDN's HDR input processor clamps negative channels. Spectral Rec.709 has
// negative matching lobes, so filter in a white-preserving XYZ basis and invert
// after reconstruction. Alpha and normal vectors never enter this transform.
fn spectral_color(rgb: [f32; 3], inverse: bool) -> [f32; 3] {
    use vork_slang::registry::*;
    let rows = if inverse {
        [[DENOISE_FROM_XYZ_00,DENOISE_FROM_XYZ_01,DENOISE_FROM_XYZ_02],
         [DENOISE_FROM_XYZ_10,DENOISE_FROM_XYZ_11,DENOISE_FROM_XYZ_12],
         [DENOISE_FROM_XYZ_20,DENOISE_FROM_XYZ_21,DENOISE_FROM_XYZ_22]]
    } else {
        [[DENOISE_TO_XYZ_00,DENOISE_TO_XYZ_01,DENOISE_TO_XYZ_02],
         [DENOISE_TO_XYZ_10,DENOISE_TO_XYZ_11,DENOISE_TO_XYZ_12],
         [DENOISE_TO_XYZ_20,DENOISE_TO_XYZ_21,DENOISE_TO_XYZ_22]]
    };
    rows.map(|row| row[0]*rgb[0]+row[1]*rgb[1]+row[2]*rgb[2])
}

// ABI pinned to OIDN 2.5.1's public C header. Function pointers cannot outlive Library.
macro_rules! api {
    ($($(#[$meta:meta])* $name:ident: $symbol:literal ($($arg:ty),*) -> $ret:ty;)*) => {
        struct Api { $($(#[$meta])* $name: unsafe extern "C" fn($($arg),*) -> $ret,)* _library: libloading::Library }
        impl Api {
            unsafe fn load(path: &std::path::Path) -> Result<Self> {
                #[cfg(target_os="windows")]
                let loaded = unsafe { libloading::os::windows::Library::load_with_flags(path, 0x1100) }.map(Into::into);
                #[cfg(not(target_os="windows"))]
                let loaded = unsafe { libloading::Library::new(path) };
                let library: libloading::Library = loaded.with_context(|| format!("load OIDN runtime {}", path.display()))?;
                Ok(Self { $($(#[$meta])* $name: *unsafe { library.get::<unsafe extern "C" fn($($arg),*) -> $ret>(concat!($symbol, "\0").as_bytes()) }?,)* _library: library })
            }
        }
    }
}
api! {
    new_device: "oidnNewDevice" (i32) -> Handle;
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    physical_count: "oidnGetNumPhysicalDevices" () -> i32;
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    physical_int: "oidnGetPhysicalDeviceInt" (i32, *const c_char) -> i32;
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    physical_data: "oidnGetPhysicalDeviceData" (i32, *const c_char, *mut usize) -> *const c_void;
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    new_by_id: "oidnNewDeviceByID" (i32) -> Handle;
    #[cfg(target_os = "macos")]
    metal_supported: "oidnIsMetalDeviceSupported" (Handle) -> bool;
    #[cfg(target_os = "macos")]
    new_metal: "oidnNewMetalDevice" (*const Handle, i32) -> Handle;
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    device_int: "oidnGetDeviceInt" (Handle, *const c_char) -> i32;
    #[cfg(target_os = "linux")]
    shared_fd: "oidnNewSharedBufferFromFD" (Handle, u32, i32, usize) -> Handle;
    #[cfg(target_os = "windows")]
    shared_win32: "oidnNewSharedBufferFromWin32Handle" (Handle, u32, Handle, *const c_void, usize) -> Handle;
    #[cfg(target_os = "macos")]
    shared_metal: "oidnNewSharedBufferFromMetal" (Handle, Handle) -> Handle;
    commit_device: "oidnCommitDevice" (Handle) -> ();
    release_device: "oidnReleaseDevice" (Handle) -> ();
    error: "oidnGetDeviceError" (Handle, *mut *const c_char) -> i32;
    new_buffer: "oidnNewBuffer" (Handle, usize) -> Handle;
    new_buffer_with_storage: "oidnNewBufferWithStorage" (Handle, usize, i32) -> Handle;
    release_buffer: "oidnReleaseBuffer" (Handle) -> ();
    write: "oidnWriteBuffer" (Handle, usize, usize, *const c_void) -> ();
    read: "oidnReadBuffer" (Handle, usize, usize, *mut c_void) -> ();
    new_filter: "oidnNewFilter" (Handle, *const c_char) -> Handle;
    release_filter: "oidnReleaseFilter" (Handle) -> ();
    image: "oidnSetFilterImage" (Handle, *const c_char, Handle, i32, usize, usize, usize, usize, usize) -> ();
    boolean: "oidnSetFilterBool" (Handle, *const c_char, bool) -> ();
    float: "oidnSetFilterFloat" (Handle, *const c_char, f32) -> ();
    integer: "oidnSetFilterInt" (Handle, *const c_char, i32) -> ();
    filter_int: "oidnGetFilterInt" (Handle, *const c_char) -> i32;
    commit_filter: "oidnCommitFilter" (Handle) -> ();
    execute: "oidnExecuteFilter" (Handle) -> ();
}
/// The denoiser or its device could not allocate; residency eviction retries on it.
#[derive(Debug)]
pub(crate) struct OutOfMemory(String);
impl std::fmt::Display for OutOfMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for OutOfMemory {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Transfer {
    Host,
    Shared,
}

struct Device {
    api: Api,
    handle: usize,
    gpu: bool,
    transfer: Transfer,
}
impl Device {
    /// Failing to open OIDN is a setup failure; later OIDN errors are device failures.
    fn new() -> Result<Self> {
        Self::open().map_err(crate::failure::setup)
    }
    fn open() -> Result<Self> {
        Self::open_for(None)
    }
    fn load_api() -> Result<Api> {
        let filename = if cfg!(target_os = "windows") {
            "OpenImageDenoise.dll"
        } else if cfg!(target_os = "macos") {
            "libOpenImageDenoise.2.dylib"
        } else {
            "libOpenImageDenoise.so.2"
        };
        let path = std::env::var_os("VORK_OIDN")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                let root = std::env::current_exe()
                    .ok()
                    .and_then(|p| p.canonicalize().ok())
                    .and_then(|p| p.parent().map(ToOwned::to_owned))
                    .unwrap_or_default();
                root.join("oidn")
                    .join(if cfg!(target_os = "windows") {
                        "bin"
                    } else {
                        "lib"
                    })
                    .join(filename)
            });
        unsafe { Api::load(&path) }.with_context(|| {
            format!(
                "Install OIDN from the source checkout with `python3 scripts/install-oidn target/release/oidn` \
                 (use the oidn directory beside your vork executable for custom build paths), \
                 or set VORK_OIDN to the absolute path of {filename} in a complete OIDN runtime. \
                 For a packaged build, reinstall the complete archive"
            )
        })
    }
    fn open_for(renderer: Option<&Renderer>) -> Result<Self> {
        let api = Self::load_api()?;
        let selected = renderer.filter(|r| r.failed_gpu_denoiser.get().is_none()).and_then(|r| gpu::select(&api, r).ok());
        if let Some(renderer) = renderer { renderer.errors.check()?; }
        let (device, transfer) = selected.unwrap_or_else(|| (unsafe { (api.new_device)(1) }, Transfer::Host));
        Self::adopt(api, device, selected.is_some(), transfer)
    }
    fn adopt(api: Api, device: Handle, gpu: bool, transfer: Transfer) -> Result<Self> {
        let engine = Self {
            api,
            handle: device as usize,
            gpu,
            transfer,
        };
        engine.check_untagged()?;
        ensure!(!device.is_null(), "OIDN returned no supported device");
        // GPU selection commits while any caller-owned native queue is alive.
        if !engine.gpu { unsafe { (engine.api.commit_device)(device); } }
        engine.check_untagged()?;
        Ok(engine)
    }
    fn check(&self) -> Result<()> {
        self.check_untagged().context(crate::failure::FailureKind::Device)
    }
    fn check_untagged(&self) -> Result<()> {
        let mut message = std::ptr::null();
        let code = unsafe { (self.api.error)(self.handle as Handle, &mut message) };
        if code != 0 {
            let message = if message.is_null() {
                "unknown OIDN error".into()
            } else {
                unsafe { CStr::from_ptr(message) }.to_string_lossy()
            };
            if code == 4 { return Err(OutOfMemory(format!("OIDN ({code}): {message}")).into()); }
            return Err(anyhow::Error::new(vork_encode::gpu_memory::NativeStatus::Oidn(code)).context(message.into_owned()));
        }
        Ok(())
    }
    fn buffer(self: &Arc<Self>, bytes: usize, device_local: bool) -> Result<Buffer> {
        let handle = if device_local {
            // OIDN_STORAGE_DEVICE keeps the filter working set in VRAM even on
            // drivers whose default user buffer lives in host-visible memory.
            unsafe { (self.api.new_buffer_with_storage)(self.handle as Handle, bytes, 2) }
        } else {
            unsafe { (self.api.new_buffer)(self.handle as Handle, bytes) }
        };
        let buffer = Buffer {engine: self.clone(), handle: handle as usize, bytes};
        self.check()?;
        if handle.is_null() { return Err(anyhow::anyhow!("OIDN returned null buffer").context(crate::failure::FailureKind::Device)); }
        Ok(buffer)
    }
    fn filter(self: &Arc<Self>) -> Result<Filter> {
        let handle = unsafe { (self.api.new_filter)(self.handle as Handle, c"RT".as_ptr()) };
        let filter = Filter {
            engine: self.clone(),
            handle,
        };
        self.check()?;
        if handle.is_null() { return Err(anyhow::anyhow!("OIDN returned null RT filter").context(crate::failure::FailureKind::Device)); }
        Ok(filter)
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                (self.api.release_device)(self.handle as Handle);
            }
        }
    }
}
// One renderer owns the native workspace. Captures reuse it sequentially rather
// than retaining one full-size CUDA allocation set per image view.
pub(crate) struct Engine {
    gpu_workspace: Option<gpu::Workspace>,
    device: Arc<Device>,
    color: Option<Buffer>,
    output: Option<Buffer>,
    albedo: Option<Buffer>,
    normal: Option<Buffer>,
}
impl Engine {
    fn new() -> Result<Self> {
        Self::with_device(Device::new()?)
    }
    fn with_device(device: Device) -> Result<Self> {
        Ok(Self {gpu_workspace: None, device: Arc::new(device), color:None, output:None, albedo:None, normal:None})
    }
    fn reserve<'a>(device: &Arc<Device>, slot: &'a mut Option<Buffer>, bytes: usize) -> Result<&'a Buffer> {
        if slot.as_ref().is_none_or(|buffer| buffer.bytes < bytes) {
            *slot = Some(device.buffer(bytes, false)?);
        }
        Ok(slot.as_ref().unwrap())
    }
    /// Positive tristimulus channels are scalar signals, not RGB chroma.
    /// Replicate each into neutral RGB so the learned RGB colour prior cannot
    /// mix physically unrelated matching functions. Retain the network's local
    /// reconstruction in the caller's pre-exposed units; no energy gain follows.
    fn denoise_spectral(&mut self, settings: &Denoiser, size: [u32;2], color: &mut [[f32;3]],
        albedo: &[[f32;3]], normals: &[[f32;3]], use_guides: bool) -> Result<()> {
        let mut scalar=vec![[0.;3];color.len()];
        let mut guide=vec![[0.;3];albedo.len()];
        for channel in 0..3 {
            for (p,q) in scalar.iter_mut().zip(color.iter()) {*p=[q[channel];3];}
            for (p,q) in guide.iter_mut().zip(albedo) {*p=[q[channel];3];}
            self.denoise_channel(settings,size,&mut scalar,&guide,normals,use_guides,channel==0)?;
            for (p,q) in color.iter_mut().zip(&scalar) {p[channel]=(q[0]+q[1]+q[2])/3.;}
        }
        Ok(())
    }
    fn denoise(
        &mut self,
        _settings: &Denoiser,
        size: [u32; 2],
        color: &mut [[f32; 3]],
        albedo: &[[f32; 3]],
        normals: &[[f32; 3]],
        use_guides: bool,
    ) -> Result<()> {
        self.denoise_channel(_settings,size,color,albedo,normals,use_guides,true)
    }
    // Reuse only within one spectral image; every new image refreshes normals.
    fn denoise_channel(&mut self, _settings: &Denoiser, size: [u32;2],
        color: &mut [[f32;3]], albedo: &[[f32;3]], normals: &[[f32;3]],
        use_guides: bool, prepare_normals: bool) -> Result<()> {
        let bytes = std::mem::size_of_val(color);
        let color_buffer = Self::reserve(&self.device, &mut self.color, bytes)?;
        let output = Self::reserve(&self.device, &mut self.output, bytes)?;
        color_buffer.write(color)?;
        let mut guides = Vec::new();
        if use_guides {
            let buffer = Self::reserve(&self.device, &mut self.albedo, bytes)?;
            buffer.write(albedo)?;
            guides.push((c"albedo", buffer));
        }
        if use_guides {
            let buffer = Self::reserve(&self.device, &mut self.normal, bytes)?;
            if prepare_normals {buffer.write(normals)?;}
            guides.push((c"normal", buffer));
        }
        let quality = OIDN_QUALITY_HIGH;
        {
            for (name, buffer) in &guides {
                if *name==c"normal" && !prepare_normals {continue;}
                let filter = self.device.filter()?;
                filter.image(name, buffer, size);
                filter.image(c"output", buffer, size);
                unsafe { (self.device.api.integer)(filter.handle, c"quality".as_ptr(), quality); }
                filter.run()?;
            }
        }
        let filter = self.device.filter()?;
        filter.image(c"color", color_buffer, size);
        filter.image(c"output", output, size);
        for (name, buffer) in &guides {filter.image(name, buffer, size);}
        unsafe {
            (self.device.api.boolean)(filter.handle, c"hdr".as_ptr(), true);
            // Beauty uses the renderer’s scene-linear working units. Per-image HDR
            // autoexposure would couple pixels to unrelated sampling roundoff.
            (self.device.api.float)(filter.handle, c"inputScale".as_ptr(), 1.);
            (self.device.api.boolean)(filter.handle, c"cleanAux".as_ptr(), true);
            (self.device.api.integer)(filter.handle, c"quality".as_ptr(), quality);
        }
        filter.run()?;
        unsafe { (self.device.api.read)(output.handle as Handle, 0, bytes, color.as_mut_ptr().cast()); }
        self.device.check()
    }
}
struct Buffer {
    engine: Arc<Device>,
    handle: usize,
    bytes: usize,
}
impl Buffer {
    fn write(&self, data: &[[f32; 3]]) -> Result<()> {
        unsafe { (self.engine.api.write)(self.handle as Handle, 0, std::mem::size_of_val(data), data.as_ptr().cast()); }
        self.engine.check()
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                (self.engine.api.release_buffer)(self.handle as Handle);
            }
        }
    }
}
struct Filter {
    engine: Arc<Device>,
    handle: Handle,
}
// Filters are only used under the renderer's denoiser mutex. OIDN permits
// sequential calls from different threads; the device outlives every filter.
unsafe impl Send for Filter {}
impl Filter {
    fn image(&self, name: &CStr, buffer: &Buffer, [w, h]: [u32; 2]) {
        unsafe {
            (self.engine.api.image)(
                self.handle,
                name.as_ptr(),
                buffer.handle as Handle,
                3,
                w as usize,
                h as usize,
                0,
                0,
                0,
            );
        }
    }
    fn run(&self) -> Result<()> {
        self.engine.check()?;
        unsafe {
            (self.engine.api.commit_filter)(self.handle);
        }
        self.engine.check()?;
        unsafe {
            (self.engine.api.execute)(self.handle);
        }
        self.engine.check()
    }
}
impl Drop for Filter {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                (self.engine.api.release_filter)(self.handle);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Timing {
    pub finish_ms: f64,
    pub wait_ms: f64,
    pub pack_ms: f64,
    pub filter_ms: f64,
    pub upload_ms: f64,
}

/// Scene-linear beauty and unpacked guides captured after per-frame OIDN
/// for cross-frame sequence denoising.
pub(crate) struct DenoisedCapture {
    pub(crate) color: Vec<[f32; 4]>,
    pub(crate) albedo: Vec<[f32; 3]>,
    pub(crate) normal: Vec<[f32; 3]>,
    pub(crate) surface: Vec<bool>,
    pub(crate) sample_count: usize,
}

struct Inputs {
    associated: Vec<[f32; 4]>,
    color: Vec<[f32; 3]>,
    albedo: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    surface: Vec<bool>,
}

fn unpack_inputs(data: &[u8], samples: usize, count: usize, guide_alpha: bool) -> Inputs {
    let color_bytes = count * 16;
    let associated: Vec<[f32; 4]> = data[..color_bytes]
        .chunks_exact(16)
        .map(|p| std::array::from_fn(|c| {
            f32::from_ne_bytes(p[c * 4..c * 4 + 4].try_into().unwrap()) / samples as f32
        }))
        .collect();
    // The denoiser takes associated colour (shaders/denoise.slang pack).
    let color = associated.iter().map(|p| std::array::from_fn(|c| p[c])).collect();
    let guide = |plane: usize| -> Vec<[f32; 3]> {
        (0..count).map(|i| {
            let start = color_bytes + i * 32 + plane * 16;
            // Guides carry associated RGB. Unassociate only after the complete
            // lens/exposure sum, using albedo's coverage for both guide planes.
            let coverage = if guide_alpha {
                let at = color_bytes + i * 32 + 12;
                f32::from_ne_bytes(data[at..at + 4].try_into().unwrap())
            } else {
                samples as f32
            };
            std::array::from_fn(|c| if coverage > 0. {
                f32::from_ne_bytes(data[start + c * 4..start + c * 4 + 4].try_into().unwrap()) / coverage
            } else { 0. })
        }).collect()
    };
    let albedo = guide(0);
    // Length retains camera-sample coverage and normal dispersion.
    // Normalizing this average promotes a rare strand hit to a full guide.
    let normals = guide(1);
    let surface=(0..count).map(|i| {
        let at=color_bytes+i*32+12;
        f32::from_ne_bytes(data[at..at+4].try_into().unwrap())>0.
    }).collect();
    Inputs { associated, color, albedo, normals, surface }
}

pub(crate) struct Stage {
    raw: OnceLock<spatial::Stage>,
    gpu: Option<Arc<gpu::Stage>>,
    settings: Denoiser,
    size: [u32; 2],
    accumulation: wgpu::Buffer,
    output: wgpu::Buffer,
    staging: Option<wgpu::Buffer>,
    guides: wgpu::Buffer,
    guide_alpha: bool,
    pub(crate) use_guides: bool,
    pub(crate) spectral: bool,
    feedback: Option<Feedback>,
}
struct Feedback {
    sources: Vec<(wgpu::Buffer, std::ops::Range<u64>)>,
    staging: wgpu::Buffer,
}
impl Feedback {
    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut offset = 0;
        for (source, range) in &self.sources {
            let bytes = range.end - range.start;
            encoder.copy_buffer_to_buffer(source, range.start, &self.staging, offset, bytes);
            offset += bytes;
        }
    }
    fn rejected(&self) -> bool {
        let data = self.staging.get_mapped_range(..);
        let rejected = data.chunks_exact(4).any(|word| u32::from_ne_bytes(word.try_into().unwrap()) != 0);
        drop(data);
        self.staging.unmap();
        rejected
    }
}
/// Initialize once before building denoising pipelines, allowing callers to fall back.
pub(crate) fn ensure_runtime(r: &Renderer) -> Result<()> {
    if !r.noop() {
        let mut engine = r.denoiser.lock().map_err(|_| anyhow::anyhow!("OIDN engine lock poisoned"))?;
        if engine.is_none() {
            let start = std::time::Instant::now();
            let device = Device::open_for(Some(r)).map_err(crate::failure::setup)?;
            crate::timing::creation(&r.device, if device.gpu {"OIDN GPU"} else {"OIDN CPU"},
                "denoiser device", 0., start.elapsed().as_secs_f64()*1000.);
            *engine = Some(Engine::with_device(device)?);
        }
    }
    Ok(())
}

pub(crate) fn warn_unavailable(error: &anyhow::Error) {
    crate::warnings::dropped(
        "denoiser_unavailable",
        serde_json::json!({"denoise": true}),
        format!(
            "warning: OIDN unavailable; rendering without denoising: {error:#}. \
             Use --set denoise=false to render without this warning."
        ),
    );
}

/// Open this adapter's GPU denoiser, or say why it has none, without opening a
/// CPU device the caller may not want. Only one-time device creation costs time.
pub(crate) fn open_fast(r: &Renderer) -> std::result::Result<(), String> {
    if let Some(reason) = r.failed_gpu_denoiser.get() { return Err(reason.clone()); }
    let mut engine = r.denoiser.lock().map_err(|_| "OIDN engine lock poisoned".to_string())?;
    if let Some(engine) = engine.as_ref() {
        return if engine.device.gpu { Ok(()) } else { Err("OIDN opened on the CPU".into()) };
    }
    let start = std::time::Instant::now();
    let api = Device::load_api().map_err(|error| format!("{error:#}"))?;
    let (handle, transfer) = gpu::select(&api, r)?;
    let opened = Device::adopt(api, handle, true, transfer).and_then(Engine::with_device).map_err(|error| format!("{error:#}"))?;
    crate::timing::creation(&r.device, "OIDN GPU", "denoiser device", 0., start.elapsed().as_secs_f64()*1000.);
    *engine = Some(opened);
    Ok(())
}

/// Apply `fallback_with` to the settings an installation renders.
pub(crate) fn resolve_default(r: &Renderer, settings: &mut vork_scene::Settings) -> Result<()> {
    let Some(reason) = resolve_default_settings(r, settings)? else { return Ok(()) };
    if r.failed_gpu_denoiser.get().is_some() {
        let _ = writeln!(std::io::stderr(), "Render uses native reconstruction at {} samples after GPU OIDN failed: {reason}", settings.samples);
    } else {
        let _ = writeln!(std::io::stderr(), "No fast GPU denoiser for {} ({reason}): render uses {} samples with native reconstruction. --set denoise=true allows CPU OIDN where available. --set samples=N sets the budget.",
            r.adapter_info.name, settings.samples);
    }
    Ok(())
}

/// Resolve the device-dependent profile settings before creating pipelines.
/// The caller owns diagnostics; setup already reports OIDN availability.
pub(crate) fn resolve_default_settings(r: &Renderer, settings: &mut vork_scene::Settings) -> Result<Option<String>> {
    let reason = fall_back_with(settings, || open_fast(r));
    if reason.is_some() { r.errors.check()?; }
    Ok(reason)
}

/// The one denoise decision for a render that leaves denoising at its profile
/// default: `Some(reason)` when the device cannot denoise it quickly (`open` is
/// `open_fast`: no GPU OIDN, or GPU OIDN already failed on this renderer), so the
/// render runs without OIDN at `Settings::undenoised_samples`. Callers read this;
/// none re-derives it. Tests inject `open` to simulate devices without a GPU.
fn fallback_with(
    settings: &vork_scene::Settings,
    open: impl FnOnce() -> std::result::Result<(), String>,
) -> Option<String> {
    settings.fallback?;
    settings.integrator.denoiser()?;
    open().err()
}

/// `fallback_with` applied: the settings take the undenoised route.
fn fall_back_with(
    settings: &mut vork_scene::Settings,
    open: impl FnOnce() -> std::result::Result<(), String>,
) -> Option<String> {
    let reason = fallback_with(settings, open)?;
    settings.without_fast_denoiser();
    Some(reason)
}

#[cfg(test)]
mod capability_tests {
    use super::fall_back_with;
    use vork_scene::v2::{CallOverrides, Profile};

    #[test]
    fn unavailable_gpu_oidn_keeps_custom_profile_samples_and_call_precedence() {
        let profile = Profile::parse("budget.json", br#"{"version":1,"base":"std/final","sampling":{"samples":128}}"#).unwrap();
        for (call_samples, expected) in [(None, 128), (Some(16), 16)] {
            let call = CallOverrides::resolve(call_samples.map(|samples| ("samples".into(), serde_json::json!(samples)))).unwrap();
            let mut settings = profile.resolve(&call.settings).unwrap();
            assert!(fall_back_with(&mut settings, || Err("injected unavailable device".into())).is_some());
            assert!(settings.integrator.denoiser().is_none() && settings.reconstruct);
            assert_eq!(settings.samples, expected);
        }
    }

    #[test]
    fn injected_capability_results_preserve_default_and_explicit_budgets() {
        for name in ["std/draft", "std/final"] {
            let profile = Profile::load(name).unwrap();
            for explicit in [false, true] {
                let call = if explicit {
                    CallOverrides::resolve([("samples".into(), serde_json::json!(7))]).unwrap()
                } else { Default::default() };
                let settings = profile.resolve(&call.settings).unwrap();
                let mut available = settings.clone();
                assert!(fall_back_with(&mut available, || Ok(())).is_none());
                assert_eq!(available, settings);
                let mut unavailable = settings.clone();
                assert_eq!(fall_back_with(&mut unavailable, || Err("injected unavailable device".into())).as_deref(),
                    Some("injected unavailable device"));
                assert!(unavailable.integrator.denoiser().is_none());
                assert!(unavailable.reconstruct);
                assert_eq!(unavailable.samples, if explicit {7} else {32});
            }
            let call = CallOverrides::resolve([("denoise".into(), serde_json::json!(false))]).unwrap();
            let mut disabled = profile.resolve(&call.settings).unwrap();
            let original = disabled.clone();
            assert!(fall_back_with(&mut disabled, || panic!("explicit denoise=false must not probe capabilities")).is_none());
            assert_eq!(disabled, original);
        }
    }

    #[test]
    fn path_installation_keeps_the_resolved_sample_budget_without_probing() {
        let profile = Profile::load("std/path").unwrap();
        for samples in [None, Some(5)] {
            let call = CallOverrides::resolve(samples.map(|n| ("samples".into(), serde_json::json!(n)))).unwrap();
            let mut settings = profile.resolve(&call.settings).unwrap();
            let admitted = settings.samples;
            assert!(fall_back_with(&mut settings, || panic!("Path must not probe GPU OIDN")).is_none());
            assert_eq!(settings.samples, admitted);
        }
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn failed_gpu_denoiser_on_a_renderer_keeps_path_oidn() -> anyhow::Result<()> {
        let renderer = crate::test_renderer()?;
        renderer.failed_gpu_denoiser.get_or_init(|| "GPU OIDN failed: injected".into());
        for (name, samples, denoise) in [("std/final", 32, false), ("std/path", 64, true)] {
            let mut installed = Profile::load(name)?.resolve(&Default::default())?;
            super::resolve_default(&renderer, &mut installed)?;
            assert_eq!(installed.integrator.denoiser().is_some(), denoise, "{name}");
            assert_eq!(installed.samples, samples, "{name}");
        }
        Ok(())
    }

    /// Explicit `denoise=true` is not a default the decision may change: it keeps
    /// its denoiser and budget and never asks for the GPU denoiser.
    #[test]
    fn explicit_denoise_keeps_its_denoiser_without_probing() {
        for name in ["std/final", "std/path"] {
            let call = CallOverrides::resolve([("denoise".into(), serde_json::json!(true))]).unwrap();
            let settings = Profile::load(name).unwrap().resolve(&call.settings).unwrap();
            assert_eq!(settings.explicit_denoise, Some(true), "{name}");
            assert!(settings.integrator.denoiser().is_some(), "{name}");
            let mut kept = settings.clone();
            assert!(fall_back_with(&mut kept, || panic!("explicit denoise=true must not probe GPU OIDN")).is_none());
            assert_eq!(kept, settings, "{name}");
        }
    }

    /// Explicit `denoise=true` on a renderer whose GPU denoiser already failed:
    /// the render keeps its denoiser and budget, never opens GPU OIDN again on
    /// that renderer, and denoises on CPU OIDN.
    #[test]
    #[ignore = "requires supported GPU, pinned Slang and OIDN; set VORK_GPU_TESTS=1"]
    fn explicit_denoise_after_gpu_failure_uses_cpu_oidn() -> anyhow::Result<()> {
        let renderer = crate::test_renderer()?;
        renderer.failed_gpu_denoiser.get_or_init(|| "GPU OIDN failed: injected".into());
        let mut document: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/shadow-filter/near-blocker.json"
        ))?;
        document["render"]["resolution"] = serde_json::json!([64, 65]);
        let call = CallOverrides::resolve([("denoise".into(), serde_json::json!(true))])?;
        let settings = Profile::load("std/final")?.resolve(&call.settings)?;
        let mut installed_settings = settings.clone();
        super::resolve_default(&renderer, &mut installed_settings)?;
        assert_eq!(installed_settings, settings);
        assert_eq!(super::open_fast(&renderer), Err("GPU OIDN failed: injected".to_string()));

        let mut scene = crate::test_scene(document, std::path::Path::new("."))?;
        scene.render.settings = settings;
        let mut installed = renderer.install(scene, std::path::Path::new("."))?;
        let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        assert!(frame.view.post.denoiser.is_some());
        let output = installed.render_frame(&renderer, &mut frame, 0.)?;
        assert_eq!(super::device_kind(&renderer), Some("cpu"), "a failed GPU denoiser must not be reopened");
        let pixels = output.linear_rgba.expect("float readback");
        assert!(pixels.iter().flatten().all(|channel| channel.is_finite()));
        assert!(pixels.iter().any(|pixel| pixel[..3].iter().any(|channel| *channel > 0.)));
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn unavailable_gpu_denoiser_uses_film_reconstruction() -> anyhow::Result<()> {
        let renderer = crate::test_renderer()?;
        let profile = Profile::load("std/final")?;
        let mut document: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/shadow-filter/near-blocker.json"
        ))?;
        document["render"]["resolution"] = serde_json::json!([64, 65]);
        for sample_override in [None, Some(7), Some(1)] {
            let call = CallOverrides::resolve(sample_override.map(|samples| {
                ("samples".into(), serde_json::json!(samples))
            }))?;
            let mut settings = profile.resolve(&call.settings)?;
            assert_eq!(
                fall_back_with(&mut settings, || Err("injected unavailable device".into())).as_deref(),
                Some("injected unavailable device"),
            );
            assert_eq!(settings.samples, sample_override.unwrap_or(32));
            assert!(settings.reconstruct);

            let mut scene = crate::test_scene(document.clone(), std::path::Path::new("."))?;
            scene.render.settings = settings;
            let mut installed = renderer.install(scene, std::path::Path::new("."))?;
            let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
            let view = frame.view.decoupled.as_ref().expect("decoupled camera view");
            assert!(!view.spatial_lighting, "sample override {sample_override:?}");
            assert_eq!(
                crate::passes::decoupled::classified(view),
                sample_override != Some(1),
                "visibility classification for sample override {sample_override:?}",
            );
            assert!(frame.view.post.reconstruction.is_some());
            assert!(frame.view.post.denoiser.is_none());
            let output = installed.render_frame(&renderer, &mut frame, 0.)?;
            let pixels = output.linear_rgba.expect("float readback");
            assert_eq!(pixels.len(), 64 * 65);
            assert!(pixels.iter().flatten().all(|channel| channel.is_finite()));
            assert!(pixels.iter().any(|pixel| pixel[..3].iter().any(|channel| *channel > 0.)));
            if let Some(dir) = std::env::var_os("VORK_TEST_OUTPUT") {
                let path = std::path::Path::new(&dir).join(format!("fallback-film-{}.png", sample_override.unwrap_or(32)));
                image::save_buffer(path, &output.rgba, 64, 65, image::ColorType::Rgba8)?;
            }
        }
        Ok(())
    }
}

/// The device an open denoiser runs on, for output metadata.
pub(crate) fn device_kind(r: &Renderer) -> Option<&'static str> {
    r.denoiser.lock().ok()?.as_ref().map(|engine| if engine.device.gpu {"gpu"} else {"cpu"})
}

impl Stage {
    pub(crate) fn new(
        r: &Renderer,
        settings: &Denoiser,
        accumulation: &wgpu::Buffer,
        output: &wgpu::Buffer,
        guides: &wgpu::Buffer,
        guide_alpha: bool,
        use_guides: bool,
        size: [u32; 2],
    ) -> Result<Self> {
        ensure_runtime(r)?;
        // Asset preparation constructs our pack/unpack pipelines, but never
        // opens OIDN or runs a filter on the nonexecuting device.
        let shared_device = r.noop() || r.denoiser.lock()
            .map_err(|_| anyhow::anyhow!("OIDN engine lock poisoned"))?
            .as_ref().context("OIDN runtime not initialized")?.device.gpu;
        let gpu = shared_device.then(|| gpu::Stage::shared(r)).transpose()?;
        let bytes = u64::from(size[0]) * u64::from(size[1]) * 48;
        let host_staging = gpu.is_none() || settings.sequence || cfg!(test);
        Ok(Self {
            gpu,
            settings: settings.clone(),
            size,
            raw: OnceLock::new(),
            accumulation: accumulation.clone(),
            output: output.clone(),
            staging: host_staging.then(|| crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
                label: Some("OIDN host staging"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })),
            guides: guides.clone(),
            guide_alpha,
            use_guides,
            spectral: false,
            feedback: None,
        })
    }
    /// Read small rejection flags before filtering. Collection still owns the
    /// exact retry demand; GPU image data never enters this readback.
    pub(crate) fn set_rejection_feedback(&mut self, r: &Renderer, sources: Vec<(wgpu::Buffer, std::ops::Range<u64>)>) {
        let bytes = sources.iter().map(|(_, range)| range.end - range.start).sum::<u64>();
        self.feedback = Some(Feedback {
            sources,
            staging: crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
                label: Some("OIDN rejection feedback"), size: bytes.max(4),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
        });
    }
    pub(crate) fn raw_reconstruction(&self, r: &Renderer, samples: u32) -> &spatial::Stage {
        self.raw.get_or_init(|| spatial::Stage::new(r, &self.accumulation, &self.output, self.size, samples))
    }

    /// Denoising writes the filtered sum back for downstream compositors.
    /// Save the linear sum when another request may extend this exposure.
    pub(crate) fn save_sum(&self, r: &Renderer, encoder: &mut wgpu::CommandEncoder) -> (wgpu::Buffer, wgpu::Buffer) {
        let saved = crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some("undenoised exposure prefix"), size: self.accumulation.size(),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&self.accumulation, 0, &saved, 0, saved.size());
        (saved, self.accumulation.clone())
    }
    pub(crate) fn run(
        &self,
        r: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        samples: usize,
        input_scale: f32,
        timing: &mut Timing,
        segments: &mut crate::command_finish::Segments,
    ) -> Result<()> {
        // The pack and unpack pipelines are created by Stage::new. OIDN itself
        // consumes frame pixels and has no vork pipeline to record.
        if r.recipe_capture.is_some() { return Ok(()); }
        if let Some(gpu) = &self.gpu {
            if let Some(feedback) = &self.feedback {
                // Reject before allocating filters or releasing image ownership.
                // Only small capacity/error flags cross the host boundary.
                let start = std::time::Instant::now();
                feedback.encode(encoder);
                let (submission, finish) = segments.interop(r, encoder, "OIDN rejection feedback");
                timing.finish_ms += finish;
                let (tx, rx) = std::sync::mpsc::channel();
                feedback.staging.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
                r.wait(submission)?;
                rx.recv()??;
                timing.wait_ms += start.elapsed().as_secs_f64()*1000.;
                if feedback.rejected() { return Ok(()); }
            }
            let result = gpu.run(self, r, encoder, samples, input_scale, timing, segments);
            if let Err(error) = &result {
                let rejected = matches!(error.downcast_ref::<vork_encode::gpu_memory::NativeStatus>(),
                    Some(vork_encode::gpu_memory::NativeStatus::Oidn(1 | 2 | 3 | 5 | 6)));
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                let rejected = rejected || error.downcast_ref::<ash::vk::Result>() ==
                    Some(&ash::vk::Result::ERROR_INVALID_EXTERNAL_HANDLE);
                if rejected {
                    r.errors.check()?;
                    r.failed_gpu_denoiser.get_or_init(|| format!("{error:#}"));
                    r.denoiser.lock().unwrap().take();
                }
            }
            return result;
        }
        let staging = self.staging.as_ref().context("OIDN CPU staging missing")?;
        let start = std::time::Instant::now();
        let [w, h] = self.size;
        let count = w as usize * h as usize;
        let color_bytes = count as u64 * 16;
        encoder.copy_buffer_to_buffer(&self.accumulation, 0, staging, 0, color_bytes);
        encoder.copy_buffer_to_buffer(
            &self.guides,
            0,
            staging,
            color_bytes,
            count as u64 * 32,
        );
        if let Some(feedback) = &self.feedback { feedback.encode(encoder); }
        let (submission, finish_ms) = segments.interop(r, encoder, "after OIDN");
        timing.finish_ms += finish_ms;
        let (tx, rx) = std::sync::mpsc::channel();
        for buffer in std::iter::once(staging).chain(self.feedback.as_ref().map(|f| &f.staging)) {
            let tx = tx.clone();
            buffer.map_async(wgpu::MapMode::Read, .., move |result| {
                let _ = tx.send(result);
            });
        }
        r.wait(submission)?;
        for _ in 0..1 + usize::from(self.feedback.is_some()) { rx.recv()??; }
        let wait_ms = start.elapsed().as_secs_f64() * 1000.;
        timing.wait_ms += wait_ms;
        if self.feedback.as_ref().is_some_and(Feedback::rejected) {
            staging.unmap();
            return Ok(());
        }
        let pack_start = std::time::Instant::now();
        let data = staging.get_mapped_range(..);
        // Copy bytes rather than casting mapped pointers (their alignment is not an API guarantee).
        let Inputs { mut associated, mut color, mut albedo, normals, surface } =
            unpack_inputs(&data, samples, count, self.guide_alpha);
        drop(data);
        staging.unmap();
        if self.spectral {
            for rgb in color.iter_mut().chain(albedo.iter_mut()) { *rgb=spectral_color(*rgb,false); }
        }
        for rgb in &mut color { for c in rgb { *c *= input_scale; } }
        let pack_ms = pack_start.elapsed().as_secs_f64() * 1000.;
        let filter_start = std::time::Instant::now();
        let mut engine=r.denoiser.lock().map_err(|_| anyhow::anyhow!("OIDN engine lock poisoned"))?;
        let engine=engine.as_mut().context("OIDN runtime not initialized")?;
        if self.spectral {engine.denoise_spectral(&self.settings,self.size,&mut color,&albedo,&normals,self.use_guides)?;}
        else {engine.denoise(&self.settings,self.size,&mut color,&albedo,&normals,self.use_guides)?;}
        let filter_ms = filter_start.elapsed().as_secs_f64() * 1000.;
        for rgb in &mut color { for c in rgb.iter_mut() { *c /= input_scale; } }
        if self.spectral { for rgb in &mut color { *rgb=spectral_color(*rgb,true); } }
        let upload_start = std::time::Instant::now();
        for ((p, rgb), surface) in associated.iter_mut().zip(color).zip(surface) {
            // An empty guide has no surface transport to denoise. Keep the
            // sampled background rather than replacing it with the network's
            // reconstruction, which need not preserve even a constant World.
            if !surface { continue; }
            for c in 0..3 {
                p[c] = rgb[c];
            }
        }
        r.uploads
            .write_buffer(&self.output, 0, bytemuck::cast_slice(&associated));
        // Bloom and compositor consume the accumulated sum and divide by samples.
        for p in &mut associated {
            for value in p {
                *value *= samples as f32;
            }
        }
        r.uploads
            .write_buffer(&self.accumulation, 0, bytemuck::cast_slice(&associated));
        timing.pack_ms += pack_ms;
        timing.filter_ms += filter_ms;
        timing.upload_ms += upload_start.elapsed().as_secs_f64() * 1000.;
        Ok(())
    }

    /// Capture per-frame OIDN-denoised scene-linear beauty (`accumulation / samples`)
    /// and unpacked guides so the cross-frame temporal filter can align and blend
    /// across neighbouring frames before compositor and display transform.
    pub(crate) fn capture_denoised(
        &self,
        r: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        samples: usize,
        timing: &mut Timing,
        segments: &mut crate::command_finish::Segments,
    ) -> Result<Option<DenoisedCapture>> {
        if r.recipe_capture.is_some() {
            return Ok(None);
        }
        let staging = self.staging.as_ref().context("sequence denoise staging missing")?;
        let start = std::time::Instant::now();
        let [w, h] = self.size;
        let count = w as usize * h as usize;
        let color_bytes = count as u64 * 16;
        let guide_bytes = count as u64 * 32;
        encoder.copy_buffer_to_buffer(&self.accumulation, 0, staging, 0, color_bytes);
        encoder.copy_buffer_to_buffer(&self.guides, 0, staging, color_bytes, guide_bytes);
        if let Some(feedback) = &self.feedback {
            feedback.encode(encoder);
        }
        let (submission, finish_ms) = segments.interop(r, encoder, "sequence denoise capture");
        timing.finish_ms += finish_ms;
        let (tx, rx) = std::sync::mpsc::channel();
        for buffer in std::iter::once(staging).chain(self.feedback.as_ref().map(|f| &f.staging)) {
            let tx = tx.clone();
            buffer.map_async(wgpu::MapMode::Read, .., move |result| {
                let _ = tx.send(result);
            });
        }
        r.wait(submission)?;
        for _ in 0..1 + usize::from(self.feedback.is_some()) {
            rx.recv()??;
        }
        timing.wait_ms += start.elapsed().as_secs_f64() * 1000.;
        if self.feedback.as_ref().is_some_and(Feedback::rejected) {
            staging.unmap();
            return Ok(None);
        }
        let pack_start = std::time::Instant::now();
        let data = staging.get_mapped_range(..);
        let Inputs { associated, albedo, normals, surface, .. } =
            unpack_inputs(&data, samples, count, self.guide_alpha);
        drop(data);
        staging.unmap();
        timing.pack_ms += pack_start.elapsed().as_secs_f64() * 1000.;
        Ok(Some(DenoisedCapture {
            color: associated,
            albedo,
            normal: normals,
            surface,
            sample_count: samples,
        }))
    }

    /// Upload temporally filtered scene-linear beauty directly into `output`
    /// and scaled `accumulation` for downstream compositor and resolve passes.
    pub(crate) fn upload_denoised_output(
        &self,
        r: &Renderer,
        color: &[[f32; 4]],
        samples: usize,
        timing: &mut Timing,
    ) {
        let start = std::time::Instant::now();
        r.uploads.write_buffer(&self.output, 0, bytemuck::cast_slice(color));
        let scale = samples as f32;
        let scaled: Vec<[f32; 4]> = color
            .iter()
            .map(|p| [p[0] * scale, p[1] * scale, p[2] * scale, p[3] * scale])
            .collect();
        r.uploads.write_buffer(&self.accumulation, 0, bytemuck::cast_slice(&scaled));
        timing.upload_ms += start.elapsed().as_secs_f64() * 1000.;
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    #[test]
    fn usage_growth_spans_renderer_and_workspace_creation() -> Result<()> {
        // Existing renderers own 2 GiB before this renderer snapshots 6 GiB free.
        // Later allocations (including shared OIDN planes) bring total use to 6.
        assert_eq!(memory_limit_mb(6 * GIB, 2 * GIB, 6 * GIB, 2 * GIB)?, 2048);
        assert_eq!(memory_limit_mb(6 * GIB, 2 * GIB, 2 * GIB, 6 * GIB)?, 6144);
        // Releasing pre-existing allocations must not increase the stable quota.
        assert_eq!(memory_limit_mb(6 * GIB, 2 * GIB, GIB, 7 * GIB)?, 6144);
        Ok(())
    }

    #[test]
    fn shared_card_does_not_charge_unavailable_capacity_twice() -> Result<()> {
        let heap_budget = 76 * GIB / 10;
        let usage_at_creation = 37 * GIB / 10;
        let headroom = heap_budget - usage_at_creation;
        assert_eq!(memory_limit_mb(headroom, usage_at_creation, usage_at_creation, headroom)?, 3993);
        // Other applications lower the process's native budget, not its usage.
        let shared_heap_budget = heap_budget - 3700 * MIB;
        let camera_budget = shared_heap_budget - 50 * MIB;
        assert_eq!(memory_limit_mb(camera_budget, 50 * MIB, 300 * MIB,
            shared_heap_budget - 300 * MIB)?, 3782);
        Ok(())
    }

    #[test]
    fn exclusive_card_bounds_scratch_by_its_remaining_budget() -> Result<()> {
        let heap_budget = 76 * GIB / 10;
        let camera_budget = heap_budget - 50 * MIB;
        assert_eq!(memory_limit_mb(camera_budget, 50 * MIB, 300 * MIB,
            heap_budget - 300 * MIB)?, 7482);
        Ok(())
    }

    #[test]
    fn oidn_memory_target_uses_remaining_camera_budget() -> Result<()> {
        // Qualification lowers startup headroom; only subsequent growth spends it.
        assert_eq!(memory_limit_mb(5 * GIB, 2 * GIB, 6 * GIB, 2 * GIB)?, 1024);
        assert_eq!(memory_limit_mb(8192 * MIB, 2000 * MIB, 7000 * MIB, 17000 * MIB)?, 3192);
        // Native headroom can shrink after the camera budget was established.
        assert_eq!(memory_limit_mb(8192 * MIB, 2000 * MIB, 7000 * MIB, 600 * MIB)?, 600);
        assert_eq!(memory_limit_mb(24000 * MIB, 0, 8000 * MIB, 16000 * MIB)?, 16000);
        assert_eq!(memory_limit_mb(3 * MIB - 1, MIB, 2 * MIB, 2 * MIB)?, 1);
        assert_eq!(memory_limit_mb(u64::MAX, 0, 0, u64::MAX)?, i32::MAX);
        Ok(())
    }

    #[test]
    fn exhausted_oidn_budget_refuses_with_one_actionable_line() {
        for (budget, initial, usage, headroom) in [(0, 0, 0, 0),
            (6 * GIB, 2 * GIB, 8 * GIB, 0), (3 * GIB, 2 * GIB, 6 * GIB, 2 * GIB),
            (u64::MAX, 0, 0, 0), (MIB - 1, 0, 0, MIB), (8 * MIB, MIB, 8 * MIB + 1, 4 * MIB)] {
            let error = memory_limit_mb(budget, initial, usage, headroom).unwrap_err();
            assert!(error.is::<OutOfMemory>(), "budget pressure must use the existing eviction retry");
            let message = error.to_string();
            assert_eq!(message, "denoising needs more memory; reduce resolution or use --set denoise=false");
            assert_eq!(message.lines().count(), 1);
            // Whichever caller it reaches (a still beside a video, a world in a canvas), it is the device's.
            assert_eq!(crate::failure::exit_code(&crate::failure::scene(error.context("denoise"))), 4);
        }
    }
}

#[cfg(all(test, vork_private_tests))]
include!("denoise_tests_private.rs");

/// Initialize the actual runtime and device, rather than checking only a filename.
pub(crate) fn check_runtime() -> Result<()> {
    Engine::new().map(|_| ())
}
