//! moda-assets — the 2D canvas asset layer.
//!
//! Pipeline: local source resolution (data URI / file; http(s) sources fail
//! per-asset so documents render offline) → bounded parallel prefetch → decode
//! (`image`) → ICC→sRGB (`moxcms`) → premultiply → sizing policy resize →
//! `rgba8unorm` upload, or resvg rasterization for SVG.
//!
//! Public surface consumed by `moda-engine`:
//! - [`AssetStore`] — post-prefetch lookup: `fill_state` / `dimensions` /
//!   `scale_factor` / `image` (heap-decoded) and `external` (device-local
//!   [`AssetEntry::DeviceFrame`] metadata).

pub mod constants;
pub mod decode;
pub mod engine_seam;
mod image_frame;
pub use image_frame::{ImageFrame, ImageSlot};
#[cfg(feature = "native-io")]
pub mod fetch;
pub mod source;

use std::collections::HashMap;
use std::sync::Arc;

pub use decode::PreparedImage;

/// Presentation state of an image fill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFillState {
    Loading,
    Loaded,
    Failed,
}

/// The store key of raster `src` prepared without the sizing policy and without 8-bit association: its decoded
/// texels, straight alpha, at their natural size. A request for this key
/// fetches `src` and prepares it so; the plain `src` keys the same source as a browser prepares a bitmap. The
/// two are different pixels of one file, so they are two entries.
pub fn natural_key(src: &str) -> String {
    format!("{NATURAL_KEY}{src}")
}

/// The source a [`natural_key`] names; `None` for any other key.
pub fn natural_source(key: &str) -> Option<&str> {
    key.strip_prefix(NATURAL_KEY)
}

const NATURAL_KEY: &str = "moda-natural:";

/// Terminal state of one prefetched asset.
#[derive(Debug, Clone)]
pub enum AssetEntry {
    /// Decoded, premultiplied (or straight) bytes resident on the heap.
    Loaded(Arc<PreparedImage>),
    /// Immutable device-local footage pixels. Snapshots retain the texture.
    DeviceFrame(ExternalImageMeta, Arc<wgpu::Texture>),
    /// Committed failure (remote URL, decode error, missing file) →
    /// rose placeholder.
    Failed,
}

/// Metadata for a GPU-resident [`AssetEntry::DeviceFrame`] texture — exactly
/// what the engine seam consumes to size the texture and pack the pattern
/// instance without moving decoded pixel bytes onto the CPU heap.
#[derive(Debug, Clone, PartialEq)]
pub struct ExternalImageMeta {
    /// Uploaded texel dimensions.
    pub width: u32,
    pub height: u32,
    /// uploaded / natural per axis (`CachedTexture.scaleFactor`) — the pattern
    /// instance divides `fillPatternScale` by this.
    pub scale_factor: (f64, f64),
    /// Monotonic per-install id — the retained-cache identity for the GPU
    /// frame. The heap lane keys the texture cache on the decoded-pixel
    /// `Arc` pointer; a device frame bumps this id on each new frame to
    /// self-invalidate retained caches.
    pub upload_id: u64,
}

/// Immutable post-prefetch asset lookup. The native analog of
/// `WebGPUTextureManager`'s cache+state surface, with the async machinery
/// stripped: by render time every source has settled. M4e adds the
/// shader-image side (`ShaderImageResourceManager` analog), keyed by the
/// production resource key (`createImageResourceKey`).
#[derive(Debug, Clone, Default)]
pub struct AssetStore {
    entries: HashMap<String, AssetEntry>,
}

impl AssetStore {
    pub(crate) fn same_layout(&self, other: &Self) -> bool {
        self.entries.len() == other.entries.len() && self.entries.iter().all(|(key, entry)| {
            match (entry, other.entries.get(key)) {
                (AssetEntry::Loaded(a), Some(AssetEntry::Loaded(b))) => Arc::ptr_eq(a, b) || a.same_layout(b),
                (AssetEntry::DeviceFrame(a, _), Some(AssetEntry::DeviceFrame(b, _))) =>
                    a.width == b.width && a.height == b.height && a.scale_factor == b.scale_factor,
                (AssetEntry::Failed, Some(AssetEntry::Failed)) => true,
                _ => false,
            }
        })
    }

    /// Whether every resource has the same identity. Cloning a store does not write its resources:
    /// decoded payloads are immutable Arcs, and device frames carry an explicit upload generation.
    pub(crate) fn same_resources(&self, other: &Self) -> bool {
        self.entries.len() == other.entries.len()
            && self.entries.iter().all(|(key, entry)| match (entry, other.entries.get(key)) {
                (AssetEntry::Loaded(a), Some(AssetEntry::Loaded(b))) => Arc::ptr_eq(a, b),
                (AssetEntry::DeviceFrame(a, _), Some(AssetEntry::DeviceFrame(b, _))) => {
                    a.width == b.width && a.height == b.height && a.upload_id == b.upload_id
                        && a.scale_factor.0.to_bits() == b.scale_factor.0.to_bits()
                        && a.scale_factor.1.to_bits() == b.scale_factor.1.to_bits()
                }
                (AssetEntry::Failed, Some(AssetEntry::Failed)) => true,
                _ => false,
            })
    }

    pub fn extend(&mut self, other: AssetStore) {
        self.entries.extend(other.entries);
    }

    pub fn insert(&mut self, src: String, entry: AssetEntry) {
        self.entries.insert(src, entry);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Never requested → Loading; committed failure → Failed. A GPU-resident
    /// device frame is `Loaded`.
    pub fn fill_state(&self, src: &str) -> ImageFillState {
        match self.entries.get(src) {
            Some(AssetEntry::Loaded(_)) | Some(AssetEntry::DeviceFrame(_, _)) => {
                ImageFillState::Loaded
            }
            Some(AssetEntry::Failed) => ImageFillState::Failed,
            None => ImageFillState::Loading,
        }
    }

    /// `getTextureDimensions` — uploaded texel dims (heap OR device frame).
    pub fn dimensions(&self, src: &str) -> Option<(u32, u32)> {
        match self.entries.get(src) {
            Some(AssetEntry::Loaded(i)) => Some((i.width, i.height)),
            Some(AssetEntry::DeviceFrame(m, _)) => Some((m.width, m.height)),
            _ => None,
        }
    }

    /// `getTextureScaleFactor` — uploaded / natural, per axis (heap OR device frame).
    pub fn scale_factor(&self, src: &str) -> Option<(f64, f64)> {
        match self.entries.get(src) {
            Some(AssetEntry::Loaded(i)) => Some(i.scale_factor),
            Some(AssetEntry::DeviceFrame(m, _)) => Some(m.scale_factor),
            _ => None,
        }
    }

    /// The decoded heap image, if this source settled as heap-resident. A
    /// device-local frame returns `None` here — use [`AssetStore::external`]
    /// for its metadata.
    pub fn image(&self, src: &str) -> Option<&PreparedImage> {
        match self.entries.get(src) {
            Some(AssetEntry::Loaded(img)) => Some(img),
            _ => None,
        }
    }

    /// The metadata for a GPU-resident [`AssetEntry::DeviceFrame`]. `None` for
    /// heap/failed/never-requested sources.
    pub fn external(&self, src: &str) -> Option<&ExternalImageMeta> {
        match self.entries.get(src) {
            Some(AssetEntry::DeviceFrame(m, _)) => Some(m),
            _ => None,
        }
    }

    /// Drop a SINGLE entry by key, returning whether one was present.
    pub fn remove(&mut self, src: &str) -> bool {
        self.entries.remove(src).is_some()
    }

    /// Drop every entry whose key starts with `prefix`, returning how many were
    /// removed.
    pub fn clear_prefixed(&mut self, prefix: &str) -> usize {
        // An empty prefix matches every key (`str::starts_with("")` is always
        // true) and would silently wipe the whole store. No caller passes one
        // today; the guard documents the invariant and trips a future misuse
        // (e.g. a computed prefix from the planned video-export path) in
        // debug/test builds without changing release behavior.
        debug_assert!(
            !prefix.is_empty(),
            "clear_prefixed called with an empty prefix (would wipe the store)"
        );
        if prefix.is_empty() {
            return 0;
        }
        let before = self.entries.len();
        self.entries.retain(|k, _| !k.starts_with(prefix));
        before - self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_image(width: u32, height: u32) -> AssetEntry {
        AssetEntry::Loaded(Arc::new(PreparedImage {
            width,
            height,
            natural_width: width,
            natural_height: height,
            scale_factor: (1.0, 1.0),
            rgba_premul: Arc::new(vec![0; (width * height * 4) as usize]),
            is_svg: false,
            icc_applied: false,
            coverage_permille: 1000,
            straight: false,
            blank_cause: "",
        }))
    }

    #[test]
    fn clear_prefixed_drops_matching_keys_only() {
        let mut store = AssetStore::default();
        store.insert("vork:canvas-media/n1".into(), test_image(4, 4));
        store.insert("vork:canvas-media/n2".into(), AssetEntry::Failed);
        store.insert("still.png".into(), test_image(2, 2));

        assert_eq!(store.clear_prefixed("vork:canvas-media/"), 2);
        assert_eq!(store.fill_state("vork:canvas-media/n1"), ImageFillState::Loading);
        assert_eq!(store.fill_state("vork:canvas-media/n2"), ImageFillState::Loading);
        assert!(store.image("still.png").is_some());
        assert_eq!(store.clear_prefixed("vork:canvas-media/"), 0); // idempotent
    }

    #[test]
    #[cfg(debug_assertions)] // release builds compile the debug_assert (and this test) out.
    #[should_panic(expected = "empty prefix")]
    fn clear_prefixed_rejects_an_empty_prefix() {
        // The guard stops a future caller from silently wiping the whole store
        // with `clear_prefixed("")`; release builds fall through to the no-op.
        let mut store = AssetStore::default();
        store.clear_prefixed("");
    }

}
