//! Pinned constants for the texture pipeline.
//! Shader-side constants live in `moda-shaders`; these are the CPU-side ones.

/// Prefetch worker threads (local read + decode run in parallel).
pub const PREFETCH_CONCURRENCY: usize = 12;

/// Target maximum 2D texture dimension requested from wgpu (matched in
/// `moda_engine::device::GpuContext::new`). Sizing tracks the live device
/// grant in [`MAX_TEXTURE_DIMENSION_GRANTED`] so large photos upload at full
/// resolution up to the device limit and minify bilinearly at draw time.
pub const MAX_TEXTURE_DIMENSION: u32 = 16384;

/// The live granted `max_texture_dimension_2d` of the current GPU device,
/// published by `moda_engine::device::GpuContext` at device acquisition.
/// On a healthy device the grant equals [`MAX_TEXTURE_DIMENSION`]; when the
/// device retry ladder falls back to a lower tier (e.g. 8192), sizing tracks
/// the grant so uploads stay within device limits.
/// oversized rasters downscale at decode instead of failing texture creation
/// mid-render. Default = the constant, so every consumer with no live device
/// (tests, goldens, callers before device init) keeps the pinned behavior.
/// Process-global last-writer-wins like the engine's other device statics
/// (`DEVICE_LOST`): the wasm module owns exactly one device, and native fleet
/// processes acquire homogeneous devices.
static LIVE_MAX_TEXTURE_DIMENSION: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(MAX_TEXTURE_DIMENSION);

/// The sizing policy's effective per-axis texture cap — the pinned
/// [`MAX_TEXTURE_DIMENSION`] tightened by the live device grant (never above
/// the pin: the policy's 16384 ceiling is also a memory/quality decision, not
/// just a device bound).
pub fn live_max_texture_dimension() -> u32 {
    LIVE_MAX_TEXTURE_DIMENSION.load(std::sync::atomic::Ordering::Relaxed)
}

/// Record the granted `max_texture_dimension_2d` of a freshly acquired GPU
/// device. Values are clamped into `[1, MAX_TEXTURE_DIMENSION]` — a grant
/// above the pin does not raise the sizing ceiling (see
/// [`live_max_texture_dimension`]).
pub fn set_live_max_texture_dimension(granted: u32) {
    LIVE_MAX_TEXTURE_DIMENSION.store(
        granted.clamp(1, MAX_TEXTURE_DIMENSION),
        std::sync::atomic::Ordering::Relaxed,
    );
}
