//! image_source.rs — pattern-texture sourcing (`data:` URIs + `moda-assets`
//! delegation for preloaded/external bindings) with placeholder fallback.
//!
//! Placeholder semantics:
//! - loading  → 1×1 grey (0.9, 0.9, 0.9), force-tiled, filters/perspective off
//! - failed   → 1×1 rose (0.85, 0.74, 0.74), same flags
//! - no src   → 1×1 white fallback, not a placeholder (filters still apply)

use std::sync::{Arc, OnceLock};

/// `PATH_RENDERER_DEFAULTS.IMAGE_LOADING_FILL` (premultiplied bytes; a = 1).
pub const LOADING_RGBA: [u8; 4] = [230, 230, 230, 255]; // round(0.9·255) = 230
/// `PATH_RENDERER_DEFAULTS.IMAGE_FAILED_FILL` ("rose").
pub const FAILED_RGBA: [u8; 4] = [217, 189, 189, 255]; // round(.85/.74/.74·255)
/// 1×1 white fallback texture (`WebGPUTextureManager.createFallbackTexture`).
pub const FALLBACK_RGBA: [u8; 4] = [255, 255, 255, 255];

/// Presentation state (`ImageFillState` / `PatternTextureState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatternTextureState {
    Loaded,
    Loading,
    Failed,
    Fallback,
}

/// A decoded, premultiplied sRGB RGBA8 image ready for `write_texture`.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    /// Premultiplied RGBA8. EMPTY when `external` is `Some`: GPU-resident
    /// publications (`DeviceFrame` or `CaptureTexture`) stay on the device and
    /// never materialize bytes on the CPU heap.
    pub rgba_premultiplied: Arc<Vec<u8>>,
    /// Whether `rgba_premultiplied` holds straight (unassociated) colour instead
    /// (`moda_assets::PreparedImage::straight`): decoded texels kept for an engine that converts them to its
    /// working colour and associates them itself (`paint::draw`).
    pub straight: bool,
    /// A GPU image publication. Heap bytes are empty when this is present.
    pub external: Option<ExternalTextureRef>,
}

impl DecodedImage {
    pub(crate) fn same_pixels(&self, other: &Self) -> bool {
        match (&self.external, &other.external) {
            (Some(a), Some(b)) => a.identity() == b.identity(),
            (None, None) => Arc::ptr_eq(&self.rgba_premultiplied, &other.rgba_premultiplied),
            _ => false,
        }
    }
}

/// A GPU-resident pattern texture source and its pixel revision.
#[derive(Debug, Clone)]
pub enum ExternalTextureRef {
    /// Immutable device-local footage frame (`AssetEntry::DeviceFrame`).
    DeviceFrame { key: String, upload_id: u64, texture: Arc<wgpu::Texture> },
    /// Thread-local `CaptureTexture` publication borrowed directly by `key`.
    Capture { key: String, upload_id: u64 },
}

impl ExternalTextureRef {
    pub fn key(&self) -> &str {
        match self {
            Self::DeviceFrame { key, .. } | Self::Capture { key, .. } => key,
        }
    }

    pub(crate) fn key_capacity(&self) -> usize {
        match self {
            Self::DeviceFrame { key, .. } | Self::Capture { key, .. } => key.capacity(),
        }
    }

    pub fn upload_id(&self) -> u64 {
        match self {
            Self::DeviceFrame { upload_id, .. } | Self::Capture { upload_id, .. } => *upload_id,
        }
    }

    pub fn identity(&self) -> (bool, &str, u64) {
        match self {
            Self::DeviceFrame { key, upload_id, .. } => (true, key, *upload_id),
            Self::Capture { key, upload_id } => (false, key, *upload_id),
        }
    }

    pub fn device_frame(&self) -> Option<(u64, &Arc<wgpu::Texture>)> {
        match self {
            Self::DeviceFrame { upload_id, texture, .. } => Some((*upload_id, texture)),
            Self::Capture { .. } => None,
        }
    }

    pub fn texture(&self) -> Option<&Arc<wgpu::Texture>> {
        match self {
            Self::DeviceFrame { texture, .. } => Some(texture),
            Self::Capture { .. } => None,
        }
    }

    pub fn capture_key(&self) -> Option<&str> {
        match self {
            Self::Capture { key, .. } => Some(key),
            Self::DeviceFrame { .. } => None,
        }
    }
}

/// A resolved pattern texture: either real decoded bytes or a 1×1 placeholder.
#[derive(Debug, Clone)]
pub struct PatternTexture {
    pub state: PatternTextureState,
    /// Cache key for GPU texture/bind-group dedup (the src string, or a
    /// placeholder tag).
    pub key: String,
    pub image: DecodedImage,
    /// Uploaded / natural texel ratio per axis; `fill_pattern_scale` is divided
    /// by this at instance packing. `(1.0, 1.0)` for inline data-URI fallbacks
    /// and placeholders.
    pub scale_factor: (f64, f64),
}

fn shared_one_by_one_bytes(rgba: [u8; 4]) -> Arc<Vec<u8>> {
    match rgba {
        FALLBACK_RGBA => {
            static BYTES: OnceLock<Arc<Vec<u8>>> = OnceLock::new();
            Arc::clone(BYTES.get_or_init(|| Arc::new(FALLBACK_RGBA.to_vec())))
        }
        FAILED_RGBA => {
            static BYTES: OnceLock<Arc<Vec<u8>>> = OnceLock::new();
            Arc::clone(BYTES.get_or_init(|| Arc::new(FAILED_RGBA.to_vec())))
        }
        LOADING_RGBA => {
            static BYTES: OnceLock<Arc<Vec<u8>>> = OnceLock::new();
            Arc::clone(BYTES.get_or_init(|| Arc::new(LOADING_RGBA.to_vec())))
        }
        _ => Arc::new(rgba.to_vec()),
    }
}

fn one_by_one(state: PatternTextureState, key: &str, rgba: [u8; 4]) -> PatternTexture {
    PatternTexture {
        state,
        key: key.to_string(),
        image: DecodedImage {
            width: 1,
            height: 1,
            // Shared static Arc for the known placeholder RGBAs — no per-call
            // allocation (buffer-churn fix, main e85f7c1f).
            rgba_premultiplied: shared_one_by_one_bytes(rgba),
            straight: false,
            external: None,
        },
        scale_factor: (1.0, 1.0),
    }
}

/// Resolve a pattern fill's texture from its `fillPatternImageSrc`.
///
/// - `None` / empty → white fallback (state `Fallback`, filters apply),
/// - `data:image/...` → decode now; decode failure → `Failed` placeholder,
/// - any other scheme → `Loading` placeholder (what an un-arrived texture
///   bakes into a browser export on timeout). M3c replaces this arm.
pub fn resolve_pattern_source(src: Option<&str>) -> PatternTexture {
    let Some(src) = src.filter(|s| !s.is_empty()) else {
        return one_by_one(PatternTextureState::Fallback, "__fallback", FALLBACK_RGBA);
    };
    // M3c seam delegation: when the CLI has prefetched + installed an
    // `AssetStore` (`moda_assets::engine_seam::install_store`), EVERY source
    // resolves through the full asset pipeline — data URIs included, so the
    // production sizing-policy resize (small-image/SVG min-dimension
    // upscale + scale-factor compensation) and resvg SVG rasterization apply
    // exactly as in the goldens. Without a store (engine unit tests,
    // store-less embedding) the inline data-URI fallback below keeps M3b's
    // behavior.
    if let Some(resolved) = crate::external_texture::published_asset(src).or_else(|| moda_assets::engine_seam::resolve_pattern_binding(src)) {
        use moda_assets::ImageFillState;
        return match resolved.state {
            ImageFillState::Loaded => loaded_to_pattern_texture(src, resolved),
            ImageFillState::Failed => {
                one_by_one(PatternTextureState::Failed, "__failed", FAILED_RGBA)
            }
            ImageFillState::Loading => {
                one_by_one(PatternTextureState::Loading, "__loading", LOADING_RGBA)
            }
        };
    }
    if src.starts_with("data:") {
        match moda_assets::source::decode_data_uri(src)
            .map_err(|e| e.to_string())
            .and_then(|(_, bytes)| decode_image_bytes(&bytes))
        {
            Ok(img) => PatternTexture {
                state: PatternTextureState::Loaded,
                key: src.to_string(),
                image: img,
                scale_factor: (1.0, 1.0),
            },
            Err(_) => one_by_one(PatternTextureState::Failed, "__failed", FAILED_RGBA),
        }
    } else {
        // SEAM: store-less fallback — non-data URLs bake the loading
        // placeholder (what an un-arrived texture bakes into a browser
        // export on timeout).
        one_by_one(PatternTextureState::Loading, "__loading", LOADING_RGBA)
    }
}

/// Map a store- or capture-resolved `Loaded` asset to a `PatternTexture`. Heap
/// bytes carry decoded pixels; GPU-resident `DeviceFrame` and `Capture`
/// publications leave `rgba_premultiplied` empty and carry their GPU reference.
pub(crate) fn loaded_to_pattern_texture(
    key: &str,
    resolved: moda_assets::engine_seam::ResolvedAsset,
) -> PatternTexture {
    use moda_assets::engine_seam::ResolvedPixels;
    let (rgba_premultiplied, external) = match resolved.pixels {
        ResolvedPixels::Heap(bytes) => (bytes, None),
        ResolvedPixels::DeviceFrame { key, upload_id, texture } => (
            Arc::new(Vec::new()),
            Some(ExternalTextureRef::DeviceFrame { key, upload_id, texture }),
        ),
        ResolvedPixels::Capture { key, upload_id } => (
            Arc::new(Vec::new()),
            Some(ExternalTextureRef::Capture { key, upload_id }),
        ),
    };
    PatternTexture {
        state: PatternTextureState::Loaded,
        key: key.to_string(),
        image: DecodedImage {
            width: resolved.width,
            height: resolved.height,
            rgba_premultiplied,
            straight: resolved.straight,
            external,
        },
        scale_factor: resolved.scale_factor,
    }
}

/// Decode PNG/JPEG bytes to premultiplied RGBA8 (sRGB).
pub fn decode_image_bytes(bytes: &[u8]) -> Result<DecodedImage, String> {
    let img = image::load_from_memory(bytes).map_err(|e| e.to_string())?;
    let rgba = img.to_rgba8();
    let (width, height) = (rgba.width(), rgba.height());
    let mut data = rgba.into_raw();
    premultiply_in_place(&mut data);
    Ok(DecodedImage {
        width,
        height,
        rgba_premultiplied: Arc::new(data),
        straight: false,
        external: None,
    })
}

pub use moda_assets::decode::premultiply_in_place;

#[cfg(test)]
mod tests {
    use super::*;

    /// The 16×16 PNG data URI used by the patterns/basic-repeat fixtures.
    const FIXTURE_PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAARElEQVR42mO8Y2TEAANhGqvg7BN5PnC23iOEGiYGEgHtNTAaRd0h6O4tHTcGtR9+ndAg6G7k+BmEfmAhxt3I8TMI/QAA7mAX9A/NHxMAAAAASUVORK5CYII=";

    #[test]
    fn decodes_fixture_png_data_uri() {
        let tex = resolve_pattern_source(Some(FIXTURE_PNG));
        assert_eq!(tex.state, PatternTextureState::Loaded);
        assert_eq!(tex.image.width, 16);
        assert_eq!(tex.image.height, 16);
        assert_eq!(tex.image.rgba_premultiplied.len(), 16 * 16 * 4);
    }

    #[test]
    fn placeholder_mapping() {
        let none = resolve_pattern_source(None);
        let none_again = resolve_pattern_source(None);
        assert_eq!(none.state, PatternTextureState::Fallback);
        assert_eq!(&*none.image.rgba_premultiplied, &FALLBACK_RGBA);
        assert!(Arc::ptr_eq(
            &none.image.rgba_premultiplied,
            &none_again.image.rgba_premultiplied
        ));

        let bad = resolve_pattern_source(Some("data:image/png;base64,!!!!"));
        let bad_again = resolve_pattern_source(Some("data:image/png;base64,!!!!"));
        assert_eq!(bad.state, PatternTextureState::Failed);
        assert_eq!(&*bad.image.rgba_premultiplied, &FAILED_RGBA);
        assert!(Arc::ptr_eq(
            &bad.image.rgba_premultiplied,
            &bad_again.image.rgba_premultiplied
        ));

        let http = resolve_pattern_source(Some("https://example.com/a.png"));
        let http_again = resolve_pattern_source(Some("https://example.com/a.png"));
        assert_eq!(http.state, PatternTextureState::Loading);
        assert_eq!(&*http.image.rgba_premultiplied, &LOADING_RGBA);
        assert!(Arc::ptr_eq(
            &http.image.rgba_premultiplied,
            &http_again.image.rgba_premultiplied
        ));
    }

    #[test]
    fn resolves_pending_capture_publication_as_capture_ref() {
        let slot = format!("{}gpu/test-resolve", crate::effects::PIXEL_SINK_SRC_PREFIX);
        let capture = crate::external_texture::CaptureTexture::pending_as(&slot, [64, 32]);
        let tex = resolve_pattern_source(Some(&slot));
        assert_eq!(tex.state, PatternTextureState::Loaded);
        assert_eq!((tex.image.width, tex.image.height), (64, 32));
        assert!(tex.image.rgba_premultiplied.is_empty());
        match tex.image.external.as_ref().expect("capture external ref") {
            ExternalTextureRef::Capture { key, upload_id } => {
                assert_eq!(key, &slot);
                assert_eq!(*upload_id, capture.upload_id);
            }
            other => panic!("expected Capture ref, got {other:?}"),
        }
        drop(capture);
    }
}
