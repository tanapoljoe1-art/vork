//! Thread-local registry of GPU capture textures published into Moda's 2D
//! planner and pattern draw pass (embedded 3D worlds, canvas groups, and pooled
//! pixel captures). Each registration lives on the render thread for as long as
//! its [`CaptureTexture`] handle lives, so pooled or published GPU textures
//! outlive the passes that sample them; nested captures have keys of their own.

thread_local! {
    static CAPTURES: std::cell::RefCell<std::collections::HashMap<String, CaptureBacking>> = Default::default();
}

enum CaptureBacking {
    Pending { size: [u32; 2], revision: u64 },
    Pooled(crate::pixel::pool::PoolTexture),
    Published { texture: wgpu::Texture, revision: u64 },
}

/// One immutable publication travelling with a frame's coverage plan.
pub struct SharedCapture {
    key: String,
    upload_id: u64,
    texture: wgpu::Texture,
}
impl SharedCapture {
    pub fn enter(&self) -> CaptureTexture {
        CAPTURES.with_borrow_mut(|c| c.insert(self.key.clone(), CaptureBacking::Published { texture: self.texture.clone(), revision: self.upload_id }));
        CaptureTexture { key: self.key.clone(), upload_id: self.upload_id }
    }
}

pub struct CaptureTexture {
    key: String,
    pub upload_id: u64,
}

impl CaptureTexture {
    pub fn new(texture: crate::pixel::pool::PoolTexture) -> Self {
        Self::register(|_| CaptureBacking::Pooled(texture))
    }

    /// Declare the grid for coverage planning. Each painter span binds its
    /// actual pixels under this key immediately before recording its reads.
    pub fn pending(size: [u32; 2]) -> Self {
        Self::register(|revision| CaptureBacking::Pending { size, revision })
    }

    /// Publish an already associated graph result directly to the parent picture draw.
    pub fn published(texture: wgpu::Texture) -> Self {
        Self::register(|revision| CaptureBacking::Published { texture, revision })
    }

    /// A worker uses the slot name recorded by the serial host. Declare its
    /// dimensions while compiling this frame, then bind the immutable pixels.
    pub fn pending_as(slot: &str, size: [u32; 2]) -> Self {
        Self::register_as(Some(slot), |revision| CaptureBacking::Pending { size, revision })
    }

    fn register(backing: impl FnOnce(u64) -> CaptureBacking) -> Self {
        Self::register_as(None, backing)
    }

    fn register_as(slot: Option<&str>, backing: impl FnOnce(u64) -> CaptureBacking) -> Self {
        static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let upload_id = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let key = slot.map_or_else(|| format!("{}gpu/{upload_id}", crate::effects::PIXEL_SINK_SRC_PREFIX), str::to_owned);
        CAPTURES.with(|c| c.borrow_mut().insert(key.clone(), backing(upload_id)));
        Self { key, upload_id }
    }

    pub fn share_as(&self, slot: &str) -> Option<SharedCapture> {
        CAPTURES.with_borrow(|c| match c.get(&self.key)? {
            CaptureBacking::Published { texture, .. } => Some(SharedCapture { key: slot.to_owned(), upload_id: self.upload_id, texture: texture.clone() }),
            _ => None,
        })
    }

    pub fn key(&self) -> &str {
        &self.key
    }
}

impl Drop for CaptureTexture {
    fn drop(&mut self) {
        // The registration may outlive the registry during thread teardown. Drop a
        // removed texture outside the registry borrow (it can release GPU resources).
        let removed = CAPTURES.try_with(|c| c.borrow_mut().remove(&self.key));
        drop(removed);
    }
}

/// A group publication carries its own dimensions and pixel revision. Its short-lived
/// name never enters the document asset store or invalidates an unrelated coverage plan.
pub(crate) fn published_asset(key: &str) -> Option<moda_assets::engine_seam::ResolvedAsset> {
    if !key.starts_with(crate::effects::PIXEL_SINK_SRC_PREFIX) { return None; }
    CAPTURES.with_borrow(|captures| {
        let (width, height, revision) = match captures.get(key)? {
            CaptureBacking::Published { texture, revision } => (texture.width(), texture.height(), revision),
            CaptureBacking::Pending { size, revision } => (size[0], size[1], revision),
            CaptureBacking::Pooled(_) => return None,
        };
        Some(moda_assets::engine_seam::ResolvedAsset {
            state: moda_assets::ImageFillState::Loaded, width, height,
            scale_factor: (1., 1.), straight: false, pixels: moda_assets::engine_seam::ResolvedPixels::Capture {
                key: key.to_owned(), upload_id: *revision,
            },
        })
    })
}

pub(crate) fn capture_texture(key: &str) -> Option<wgpu::Texture> {
    CAPTURES.with(|c| c.borrow().get(key).and_then(|t| match t { CaptureBacking::Pooled(t) => Some(t.texture().clone()), CaptureBacking::Published { texture, .. } => Some(texture.clone()), CaptureBacking::Pending { .. } => None }))
}

#[cfg(test)]
mod capture_teardown_tests {
    use super::*;
    thread_local! {
        static OWNER: std::cell::RefCell<Option<CaptureTexture>> = const { std::cell::RefCell::new(None) };
    }

    #[test]
    fn pending_capture_publishes_dimensions_and_unregisters_on_drop() {
        let slot = format!("{}gpu/test-pending", crate::effects::PIXEL_SINK_SRC_PREFIX);
        assert!(published_asset(&slot).is_none());
        let capture = CaptureTexture::pending_as(&slot, [320, 180]);
        let resolved = published_asset(&slot).expect("pending slot publishes its dimensions");
        assert_eq!(resolved.state, moda_assets::ImageFillState::Loaded);
        assert_eq!((resolved.width, resolved.height), (320, 180));
        match resolved.pixels {
            moda_assets::engine_seam::ResolvedPixels::Capture { key, upload_id } => {
                assert_eq!(key, slot);
                assert_eq!(upload_id, capture.upload_id);
            }
            other => panic!("expected Capture pixels, got {other:?}"),
        }
        drop(capture);
        assert!(published_asset(&slot).is_none());
    }

    #[test]
    fn registration_outlives_thread_registry() {
        std::thread::spawn(|| {
            OWNER.with(|owner| *owner.borrow_mut() = Some(CaptureTexture { key: "teardown".into(), upload_id: 0 }));
            CAPTURES.with(|_| ());
        }).join().unwrap();
    }
}
