//! Engine integration seam (M3c → M3b's `paint::image_source`).
//!
//! M3b shipped the pattern pipeline with a declared seam
//! (`moda-engine/src/paint/image_source.rs` header): "`resolve_pattern_source`
//! should delegate non-data URLs to moda-assets and keep the placeholder
//! mapping". This module is the moda-assets half of that delegation:
//!
//! - the CLI prefetches every pattern source up front
//!   ([`crate::collect_pattern_requests`] + [`crate::prefetch_blocking`]) and
//!   installs the settled store process-wide via [`install_store`];
//! - the engine's `resolve_pattern_source` consults [`resolve`] first and
//!   keeps its inline data-URI decode as the no-store fallback (so engine
//!   unit tests and store-less callers keep working).
//!
//! The store is process-global because the seam function has no store
//! parameter and the M1-frozen `RenderOptions` should not grow one mid-M3;
//! a render process handles one scene (CLI) or can re-install per request.

use std::sync::{Arc, OnceLock, RwLock};

use crate::ImageFillState;
use crate::AssetStore;

mod reads;
pub use reads::{AssetReads, CaptureReads, Publication};

/// A store-resolved pattern texture in engine-seam shape.
#[derive(Debug, Clone)]
pub struct ResolvedAsset {
    pub state: ImageFillState,
    /// Uploaded texel dimensions.
    pub width: u32,
    pub height: u32,
    /// Uploaded / natural per axis — divide `fill_pattern_scale` by this.
    pub scale_factor: (f64, f64),
    /// Where the resolved pixels live (heap bytes vs an external GPU upload).
    pub pixels: ResolvedPixels,
    /// Whether heap pixels are straight (unassociated) colour (`PreparedImage::straight`).
    pub straight: bool,
}

/// Where a resolved pattern texture's pixels live.
#[derive(Debug, Clone)]
pub enum ResolvedPixels {
    /// Decoded, premultiplied (or straight) sRGB RGBA8 on the heap (and every placeholder).
    Heap(Arc<Vec<u8>>),
    /// An immutable device-local footage frame (`AssetEntry::DeviceFrame`).
    DeviceFrame { key: String, upload_id: u64, texture: Arc<wgpu::Texture> },
    /// A thread-local `CaptureTexture` publication resolved by `key` at bind time.
    Capture { key: String, upload_id: u64 },
}

fn slot() -> &'static RwLock<Option<Arc<AssetStore>>> {
    static SLOT: OnceLock<RwLock<Option<Arc<AssetStore>>>> = OnceLock::new();
    SLOT.get_or_init(|| RwLock::new(None))
}

fn transparent_rgba() -> Arc<Vec<u8>> {
    static BYTES: OnceLock<Arc<Vec<u8>>> = OnceLock::new();
    Arc::clone(BYTES.get_or_init(|| Arc::new(vec![0, 0, 0, 0])))
}

/// Install the prefetched store for the current process (CLI: once per run).
///
/// The generation names resource inputs, not the allocation holding the map. Reinstalling a store with
/// the same resources is a no-op, including an immutable snapshot cloned by a frame's capture installer.
/// Changed membership, payload identity, state or external upload metadata advances the generation.
pub fn install_store(store: Arc<AssetStore>) {
    let mut guard = slot().write().expect("asset store lock");
    let same = guard.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &store) || cur.same_resources(&store));
    if same { return; }
    if !guard.as_ref().is_some_and(|old| old.same_layout(&store)) {
        LAYOUT_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    *guard = Some(store);
    STORE_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Monotonic install counter (task #95): retained-mode caches key on this so
/// an asset settle (install_assets swap) self-invalidates page plans that
/// baked the previous store's pattern states. 0 = never installed.
static STORE_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static LAYOUT_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Advances when a plan can no longer reuse its pattern instances.
pub fn layout_generation() -> u64 {
    LAYOUT_GENERATION.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn store_generation() -> u64 {
    STORE_GENERATION.load(std::sync::atomic::Ordering::Relaxed)
}

/// The installed store, if any (the pixel graph adds its sink images to a copy and re-installs it).
pub fn installed() -> Option<Arc<AssetStore>> {
    reads::observe_store();
    slot().read().expect("asset store lock").clone()
}

/// Remove the installed store.
pub fn clear_store() {
    let mut guard = slot().write().expect("asset store lock");
    if guard.take().is_some() {
        LAYOUT_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        STORE_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Map a `Loaded` store entry (heap OR GPU-resident `DeviceFrame`) to a
/// `ResolvedAsset`. `None` when `key` is not present as a settled entry —
/// `fill_state == Loaded` guarantees the entry is either `Loaded` or `DeviceFrame`,
/// so a `None` here means the key is Failed/absent. Shared by [`resolve`] and
/// [`resolve_loaded`].
pub fn loaded_asset(store: &AssetStore, key: &str) -> Option<ResolvedAsset> {
    match store.entries.get(key) {
        Some(crate::AssetEntry::Loaded(img)) => Some(ResolvedAsset {
            state: ImageFillState::Loaded,
            width: img.width,
            height: img.height,
            scale_factor: img.scale_factor,
            // Share the decoded-pixel Arc rather than re-clone the Vec
            // (buffer-churn fix, main e85f7c1f).
            pixels: ResolvedPixels::Heap(Arc::clone(&img.rgba_premul)),
            straight: img.straight,
        }),
        Some(crate::AssetEntry::DeviceFrame(meta, texture)) => Some(ResolvedAsset {
            state: ImageFillState::Loaded,
            width: meta.width,
            height: meta.height,
            scale_factor: meta.scale_factor,
            straight: false,
            pixels: ResolvedPixels::DeviceFrame {
                key: key.to_string(),
                upload_id: meta.upload_id,
                texture: texture.clone(),
            },
        }),
        _ => None,
    }
}

/// Resolve a loaded entry from the installed store, returning `Some` only
/// when `key` is settled (`Loaded` or `DeviceFrame`) and
/// `None` otherwise (absent, `Failed`, or no store installed). Records a
/// pixel read so deferred capture caches invalidate when `key` changes.
pub fn resolve_loaded(key: &str) -> Option<ResolvedAsset> {
    reads::observe(key, reads::Read::Pixels);
    let guard = slot().read().expect("asset store lock");
    let store = guard.as_ref()?;
    loaded_asset(store, key)
}

pub fn resolve(src: &str) -> Option<ResolvedAsset> {
    resolve_with(src, reads::Read::Pixels)
}

/// Resolve the texture for an ordinary pattern draw. Its instance depends on
/// resource layout. The publication index can replace same-layout pixels.
pub fn resolve_pattern_binding(src: &str) -> Option<ResolvedAsset> {
    resolve_with(src, reads::Read::Binding)
}

fn resolve_with(src: &str, usage: reads::Read) -> Option<ResolvedAsset> {
    reads::observe(src, usage);
    let guard = slot().read().expect("asset store lock");
    let store = guard.as_ref()?;
    match store.fill_state(src) {
        ImageFillState::Loaded => {
            // `Loaded` covers both heap (`image`) and GPU-resident external
            // (`external`) settles; fill_state guarantees exactly one is present.
            Some(loaded_asset(store, src).unwrap_or_else(|| {
                // Unreachable by construction (fill_state==Loaded ⇒ one of the
                // above). Degrade to the Loading placeholder rather than panic.
                ResolvedAsset {
                    state: ImageFillState::Loading,
                    width: 1,
                    height: 1,
                    scale_factor: (1.0, 1.0),
                    straight: false,
                    pixels: ResolvedPixels::Heap(transparent_rgba()),
                }
            }))
        }
        state => Some(ResolvedAsset {
            state,
            width: 1,
            height: 1,
            scale_factor: (1.0, 1.0),
            // Shared static transparent Arc — no per-resolve allocation
            // for the placeholder (buffer-churn fix, main e85f7c1f).
            straight: false,
            pixels: ResolvedPixels::Heap(transparent_rgba()),
        }),
    }
}

#[cfg(test)]
pub(crate) fn serial_store() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod retained_native_regressions {
    use super::*;
    use crate::{AssetEntry, PreparedImage};

    #[test]
    fn resource_generations_follow_inputs_not_store_allocations() {
        let _store_lock = serial_store();
        clear_store();
        let make_image = |width: u32, height: u32, scale_factor: (f64, f64)| {
            AssetEntry::Loaded(Arc::new(PreparedImage {
                width,
                height,
                natural_width: width,
                natural_height: height,
                scale_factor,
                rgba_premul: Arc::new(vec![255; (width * height * 4) as usize]),
                is_svg: false,
                icc_applied: false,
                coverage_permille: 1000,
                straight: false,
                blank_cause: "",
            }))
        };
        let mut store = AssetStore::default();
        store.insert("still".into(), make_image(1, 1, (1., 1.)));
        store.insert("failed".into(), AssetEntry::Failed);
        install_store(Arc::new(store.clone()));
        let held = installed().unwrap();
        let at = store_generation();
        install_store(Arc::new(store.clone()));
        assert_eq!(store_generation(), at, "a cloned snapshot has no changed resource");
        assert!(Arc::ptr_eq(&held, &installed().unwrap()));

        let mut changes = Vec::new();
        for (width, height, scale) in [
            (2, 1, (1., 1.)),
            (1, 2, (1., 1.)),
            (1, 1, (2., 1.)),
        ] {
            let mut next = store.clone();
            next.insert("still".into(), make_image(width, height, scale));
            changes.push(next);
        }
        let mut next = store.clone();
        next.remove("failed");
        changes.push(next);
        let mut next = store.clone();
        next.insert("still".into(), make_image(1, 1, (1., 1.)));
        changes.push(next); // A new payload identity writes even when its layout and pixels match.
        let last = changes.len() - 1;
        for (i, next) in changes.into_iter().enumerate() {
            install_store(Arc::new(store.clone()));
            let at = store_generation();
            let layout = layout_generation();
            install_store(Arc::new(next.clone()));
            assert_eq!(layout_generation(), layout + u64::from(i != last));
            assert_eq!(store_generation(), at + 1, "a changed input advances the generation");
            install_store(Arc::new(next));
            assert_eq!(store_generation(), at + 1);
        }
        clear_store();
    }

    #[test]
    fn resolve_maps_store_states_and_none_without_store() {
        let _store_lock = serial_store();
        clear_store();
        assert!(resolve("data:x").is_none());

        let mut store = AssetStore::default();
        store.insert(
            "ok".into(),
            AssetEntry::Loaded(Arc::new(PreparedImage {
                width: 2,
                height: 2,
                natural_width: 1,
                natural_height: 1,
                scale_factor: (2.0, 2.0),
                rgba_premul: Arc::new(vec![1, 2, 3, 4].repeat(4)),
                is_svg: false,
                icc_applied: false,
                coverage_permille: 1000,
                straight: false,
                blank_cause: "",
            })),
        );
        store.insert("dead".into(), AssetEntry::Failed);
        install_store(Arc::new(store));

        let ok = resolve("ok").unwrap();
        assert_eq!(ok.state, ImageFillState::Loaded);
        assert_eq!((ok.width, ok.height), (2, 2));
        assert_eq!(ok.scale_factor, (2.0, 2.0));
        assert!(matches!(ok.pixels, ResolvedPixels::Heap(_)));

        // Churn guard (main e85f7c1f): the decoded-pixel Arc is shared across
        // resolves, not re-cloned — for both a heap entry and the shared
        // transparent placeholder.
        let ok_again = resolve("ok").unwrap();
        match (&ok.pixels, &ok_again.pixels) {
            (ResolvedPixels::Heap(a), ResolvedPixels::Heap(b)) => assert!(Arc::ptr_eq(a, b)),
            _ => panic!("heap raster must resolve to Heap pixels"),
        }

        let dead = resolve("dead").unwrap();
        let dead_again = resolve("dead").unwrap();
        match (&dead.pixels, &dead_again.pixels) {
            (ResolvedPixels::Heap(a), ResolvedPixels::Heap(b)) => assert!(Arc::ptr_eq(a, b)),
            _ => panic!("failed placeholder must resolve to Heap pixels"),
        }
        assert_eq!(resolve("dead").unwrap().state, ImageFillState::Failed);
        // never requested → Loading
        assert_eq!(resolve("unknown").unwrap().state, ImageFillState::Loading);

        clear_store();

        // resolve_loaded: returns a resolved asset ONLY for a settled (Loaded)
        // key, and None for no store, Failed, or absent keys.
        assert!(resolve_loaded("media:heap").is_none()); // no store installed

        let mut store = AssetStore::default();
        store.insert(
            "media:heap".into(),
            AssetEntry::Loaded(Arc::new(PreparedImage {
                width: 4,
                height: 4,
                natural_width: 4,
                natural_height: 4,
                scale_factor: (1.0, 1.0),
                rgba_premul: Arc::new(vec![1, 2, 3, 4].repeat(16)),
                is_svg: false,
                icc_applied: false,
                coverage_permille: 1000,
                straight: false,
                blank_cause: "",
            })),
        );
        store.insert("media:dead".into(), AssetEntry::Failed);
        install_store(Arc::new(store));

        assert!(matches!(
            resolve_loaded("media:heap").unwrap().pixels,
            ResolvedPixels::Heap(_)
        ));
        assert!(resolve_loaded("media:dead").is_none());
        assert!(resolve_loaded("media:never").is_none());
        clear_store();
    }
}
