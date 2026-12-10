//! Keep prepared Vulkan cache data out of the writable batch.
use alloc::vec::Vec;
use ash::vk;
use core::cell::Cell;
use hashbrown::{HashMap, HashSet};
use parking_lot::Mutex;

use super::{Device, PipelineCache};

std::thread_local! {
    static RECIPE: Cell<Option<[u8; 32]>> = const { Cell::new(None) };
}

/// Associate the next synchronous driver creation with its cache recipe.
pub fn with_pipeline_cache_recipe<T>(key: Option<[u8; 32]>, create: impl FnOnce() -> T) -> T {
    struct Restore(Option<[u8; 32]>);
    impl Drop for Restore {
        fn drop(&mut self) {
            RECIPE.set(self.0);
        }
    }
    let _restore = Restore(RECIPE.replace(key));
    create()
}

#[derive(Debug, Default)]
pub(super) struct IncrementalCache {
    completed: Mutex<Vec<CompletedPipelineCache>>,
    unkeyed_segments: Option<vk::PipelineCache>,
    keyed_segments: Vec<vk::PipelineCache>,
    prepared_recipes: HashSet<[u8; 32]>,
    segment_recipes: HashMap<[u8; 32], usize>,
}

impl IncrementalCache {
    fn unkeyed_merge_target(
        &mut self,
        prepared: vk::PipelineCache,
        seeded: bool,
        allocate: impl FnOnce() -> Result<vk::PipelineCache, vk::Result>,
    ) -> Result<vk::PipelineCache, vk::Result> {
        if !seeded {
            return Ok(prepared);
        }
        if let Some(target) = self.unkeyed_segments {
            return Ok(target);
        }
        let target = allocate()?;
        self.unkeyed_segments = Some(target);
        Ok(target)
    }

    fn record_keyed_segment(&mut self, segment: vk::PipelineCache, recipes: &[[u8; 32]]) {
        let index = self.keyed_segments.len();
        self.keyed_segments.push(segment);
        for &recipe in recipes {
            self.segment_recipes.insert(recipe, index);
        }
    }

    fn probe_sources(
        &self,
        prepared: vk::PipelineCache,
        recipe: Option<[u8; 32]>,
        lookup: PipelineCacheLookup,
    ) -> [Option<vk::PipelineCache>; 3] {
        match lookup {
            PipelineCacheLookup::Capture => [None, None, None],
            PipelineCacheLookup::ProbeRecorded => {
                let Some(key) = recipe else {
                    return [None, None, None];
                };
                let in_prepared = self.prepared_recipes.contains(&key).then_some(prepared);
                let in_segment = self.segment_recipes.get(&key).map(|&index| self.keyed_segments[index]);
                match (in_prepared, in_segment) {
                    (Some(prepared), segment) => [Some(prepared), segment, None],
                    (None, Some(segment)) => [Some(segment), None, None],
                    (None, None) => [None, None, None],
                }
            }
            PipelineCacheLookup::Probe => {
                let in_prepared = recipe.is_some_and(|key| self.prepared_recipes.contains(&key));
                let in_segment = recipe
                    .and_then(|key| self.segment_recipes.get(&key).copied())
                    .map(|index| self.keyed_segments[index]);
                if in_prepared {
                    [Some(prepared), in_segment, self.unkeyed_segments]
                } else if let Some(segment) = in_segment {
                    [Some(segment), Some(prepared), self.unkeyed_segments]
                } else {
                    [self.unkeyed_segments, Some(prepared), None]
                }
            }
        }
    }
}

type CompletedPipelineCache = (vk::PipelineCache, Option<[u8; 32]>);

struct TempPipelineCache<'a> {
    device: &'a ash::Device,
    raw: vk::PipelineCache,
}

impl<'a> TempPipelineCache<'a> {
    fn create(
        device: &'a ash::Device,
        info: &vk::PipelineCacheCreateInfo<'_>,
    ) -> Result<Self, vk::Result> {
        let raw = unsafe { device.create_pipeline_cache(info, None) }?;
        Ok(Self { device, raw })
    }

    fn raw(&self) -> vk::PipelineCache {
        self.raw
    }

    fn into_raw(mut self) -> vk::PipelineCache {
        core::mem::replace(&mut self.raw, vk::PipelineCache::null())
    }
}

impl Drop for TempPipelineCache<'_> {
    fn drop(&mut self) {
        if self.raw != vk::PipelineCache::null() {
            unsafe { self.device.destroy_pipeline_cache(self.raw, None) };
        }
    }
}

fn filter_non_empty_batch(
    finished: &[CompletedPipelineCache],
    empty: &[u8],
    mut read: impl FnMut(vk::PipelineCache) -> Result<Vec<u8>, vk::Result>,
) -> Result<Vec<(vk::PipelineCache, Option<[u8; 32]>, Vec<u8>)>, vk::Result> {
    let mut non_empty = Vec::with_capacity(finished.len());
    for &(source, key) in finished {
        let data = read(source)?;
        if data != empty {
            non_empty.push((source, key, data));
        }
    }
    Ok(non_empty)
}

fn finish_batch<T>(
    finished: Vec<CompletedPipelineCache>,
    capture: impl FnOnce(&[CompletedPipelineCache]) -> Result<T, vk::Result>,
    destroy: impl FnMut(vk::PipelineCache),
) -> Result<T, vk::Result> {
    struct Cleanup<F: FnMut(vk::PipelineCache)> {
        finished: Vec<CompletedPipelineCache>,
        destroy: F,
    }
    impl<F: FnMut(vk::PipelineCache)> Drop for Cleanup<F> {
        fn drop(&mut self) {
            // The pipelines are already live. Retrying a failed optional capture
            // would keep the allocations that contributed to the driver's failure.
            for (cache, _) in self.finished.drain(..) {
                (self.destroy)(cache);
            }
        }
    }
    let cleanup = Cleanup { finished, destroy };
    capture(&cleanup.finished)
}

pub struct PipelineCacheSegment {
    pub data: Vec<u8>,
    pub recipes: Vec<[u8; 32]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PipelineCacheLookup {
    Probe,
    /// Probe only caches recorded as holding the active thread-local recipe,
    /// skipping directly to a fresh writable cache otherwise. Used for Vulkan
    /// ray-tracing executable links where NVIDIA can silently re-link under
    /// `FAIL_ON_PIPELINE_COMPILE_REQUIRED` instead of reporting a miss.
    ProbeRecorded,
    Capture,
}

impl Device {
    /// Whether this device was opened with compile-required pipeline creation.
    pub fn supports_pipeline_cache_segments(&self) -> bool {
        self.shared.pipeline_creation_cache_control
    }

    /// Enable independent writable batches on this renderer-owned cache,
    /// recording the recipes already present in the prepared archive.
    pub fn enable_pipeline_cache_segments(
        &self,
        cache: &PipelineCache,
        prepared_recipes: impl IntoIterator<Item = [u8; 32]>,
    ) {
        assert!(self.supports_pipeline_cache_segments());
        let mut guard = cache.incremental.write();
        let state = guard.get_or_insert_with(Default::default);
        state.prepared_recipes.extend(prepared_recipes);
    }

    fn merge_unkeyed_locked(
        &self,
        cache: &PipelineCache,
        state: &mut Option<IncrementalCache>,
        sources: &[vk::PipelineCache],
    ) -> Result<(), vk::Result> {
        let target = match state.as_mut() {
            Some(state) => state.unkeyed_merge_target(cache.raw, cache.seeded, || unsafe {
                self.raw_device().create_pipeline_cache(&Default::default(), None)
            })?,
            None => cache.raw,
        };
        unsafe { self.raw_device().merge_pipeline_caches(target, sources) }
    }

    // A driver can accept a merge into a large prepared archive yet keep
    // reporting COMPILE_REQUIRED for entries from the incoming segment.
    // Keep unkeyed scene additions independently probeable for the life of the cache.
    fn merge_unkeyed_segments(
        &self,
        cache: &PipelineCache,
        sources: &[vk::PipelineCache],
    ) -> Result<(), vk::Result> {
        let mut state = cache.incremental.write();
        self.merge_unkeyed_locked(cache, &mut state, sources)
    }

    pub(super) fn export_pipeline_cache(&self, cache: &PipelineCache) -> Result<Vec<u8>, vk::Result> {
        let state = cache.incremental.write();
        let device = self.raw_device();
        let Some(state) = state.as_ref() else {
            return unsafe { device.get_pipeline_cache_data(cache.raw) };
        };
        if state.unkeyed_segments.is_none() && state.keyed_segments.is_empty() {
            return unsafe { device.get_pipeline_cache_data(cache.raw) };
        }
        // Setup exports one portable driver archive. Leave all lookup caches intact.
        let mut sources = Vec::with_capacity(state.keyed_segments.len() + 2);
        sources.extend_from_slice(&state.keyed_segments);
        if let Some(unkeyed) = state.unkeyed_segments {
            sources.push(unkeyed);
        }
        sources.push(cache.raw);
        let combined = TempPipelineCache::create(device, &Default::default())?;
        unsafe {
            device.merge_pipeline_caches(combined.raw(), &sources)?;
            device.get_pipeline_cache_data(combined.raw())
        }
    }

    /// Open a validated renderer-store segment for this device.
    ///
    /// On an ordinary cache (before `enable_pipeline_cache_segments`), the
    /// segment is merged directly into the raw cache under its write guard.
    /// When incremental mode is enabled, keyed segments stay in their own
    /// untouched `VkPipelineCache` handle so merging into a shared cache cannot
    /// drop NVIDIA RT executable link entries or overflow a single cache object.
    ///
    /// # Safety
    /// The renderer must check ownership and integrity before handing us bytes
    /// previously exported for this physical device and driver.
    pub unsafe fn import_pipeline_cache_segment(
        &self,
        cache: &PipelineCache,
        data: &[u8],
        recipes: &[[u8; 32]],
    ) -> bool {
        let device = self.raw_device();
        let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
        let Ok(segment) = TempPipelineCache::create(device, &info) else {
            return false;
        };
        let mut state = cache.incremental.write();
        if !recipes.is_empty() {
            if let Some(state) = state.as_mut() {
                // On an unseeded cache, also merge into `cache.raw` so unkeyed
                // probes (recipe == None) still hit entries saved during interrupted
                // setup; `segment` itself stays untouched as a read-only merge source.
                if !cache.seeded
                    && unsafe { device.merge_pipeline_caches(cache.raw, &[segment.raw()]) }.is_err()
                {
                    return false;
                }
                state.record_keyed_segment(segment.into_raw(), recipes);
                return true;
            }
        }
        self.merge_unkeyed_locked(cache, &mut state, &[segment.raw()]).is_ok()
    }

    /// Probe prepared entries or go directly to an independently owned cache.
    /// A missed probe and a direct capture both join the next export batch.
    ///
    /// # Safety
    /// The cache and any handles returned by the callback belong to this
    /// device. The callback attempts exactly one Vulkan pipeline creation.
    pub unsafe fn create_cached_pipeline(
        &self,
        cache: Option<&PipelineCache>,
        lookup: PipelineCacheLookup,
        mut create: impl FnMut(vk::PipelineCache, vk::PipelineCreateFlags)
            -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)>,
    ) -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)> {
        let Some(cache) = cache else {
            return create(vk::PipelineCache::null(), vk::PipelineCreateFlags::empty());
        };
        {
            let state = cache.incremental.read();
            let Some(state) = state.as_ref() else {
                return create(cache.raw, vk::PipelineCreateFlags::empty());
            };
            for source in state.probe_sources(cache.raw, RECIPE.get(), lookup).into_iter().flatten() {
                match create(source, vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED) {
                    Err((partial, vk::Result::PIPELINE_COMPILE_REQUIRED)) => {
                        for pipeline in partial.into_iter().filter(|pipeline| *pipeline != vk::Pipeline::null()) {
                            unsafe { self.raw_device().destroy_pipeline(pipeline, None) };
                        }
                    }
                    other => return other,
                }
            }
        }
        let device = self.raw_device();
        let Ok(writable) = TempPipelineCache::create(device, &vk::PipelineCacheCreateInfo::default()) else {
            return create(vk::PipelineCache::null(), vk::PipelineCreateFlags::empty());
        };
        let result = create(writable.raw(), vk::PipelineCreateFlags::empty());
        if result.is_ok() {
            let state = cache.incremental.read();
            if let Some(state) = state.as_ref() {
                state.completed.lock().push((writable.into_raw(), RECIPE.get()));
                return result;
            }
        }
        result
    }

    pub fn pipeline_cache_segment_pending(&self, cache: &PipelineCache) -> bool {
        cache.incremental.read().as_ref().is_some_and(|state| !state.completed.lock().is_empty())
    }

    /// Drain finished work into the live cache. If capture is requested, use an
    /// isolated batch so the size/read pair cannot race growth on NVIDIA.
    ///
    /// # Safety
    /// The cache was created on this device.
    pub unsafe fn take_pipeline_cache_segment(
        &self, cache: &PipelineCache, capture: bool,
    ) -> Result<Option<PipelineCacheSegment>, vk::Result> {
        let finished = {
            let state = cache.incremental.read();
            let Some(state) = state.as_ref() else { return Ok(None); };
            let mut completed = state.completed.lock();
            core::mem::take(&mut *completed)
        };
        if finished.is_empty() {
            return Ok(None);
        }
        let device = self.raw_device();
        if !capture {
            let mut keyed = Vec::new();
            let mut unkeyed = Vec::new();
            for (source, key) in finished {
                if let Some(key) = key {
                    keyed.push((source, key));
                } else {
                    unkeyed.push(source);
                }
            }
            let mut result = Ok(None);
            if !keyed.is_empty() {
                let mut state = cache.incremental.write();
                let state = state.as_mut().expect("segment publication requires an incremental cache");
                if !cache.seeded {
                    let sources: Vec<_> = keyed.iter().map(|(source, _)| *source).collect();
                    if let Err(err) = unsafe { device.merge_pipeline_caches(cache.raw, &sources) } {
                        result = Err(err);
                    }
                }
                for (source, key) in keyed {
                    state.record_keyed_segment(source, &[key]);
                }
            }
            if !unkeyed.is_empty() {
                if let Err(err) = self.merge_unkeyed_segments(cache, &unkeyed) {
                    result = result.and(Err(err));
                }
                for source in unkeyed {
                    unsafe { device.destroy_pipeline_cache(source, None) };
                }
            }
            return result;
        }
        let retained = Cell::new(vk::PipelineCache::null());
        finish_batch(finished, |finished| {
            let batch = TempPipelineCache::create(device, &vk::PipelineCacheCreateInfo::default())?;
            let empty = unsafe { device.get_pipeline_cache_data(batch.raw()) }?;
            let mut non_empty = filter_non_empty_batch(finished, &empty, |source| unsafe {
                device.get_pipeline_cache_data(source)
            })?;
            if non_empty.is_empty() {
                return Ok(None);
            }
            // Single non-empty source: avoid vkMergePipelineCaches completely
            // and keep the untouched handle directly for keyed lookups.
            if non_empty.len() == 1 {
                let (source, key, data) = non_empty.pop().unwrap();
                let recipes: Vec<_> = key.into_iter().collect();
                if recipes.is_empty() {
                    self.merge_unkeyed_segments(cache, &[source])?;
                } else {
                    if !cache.seeded {
                        self.merge_unkeyed_segments(cache, &[source])?;
                    }
                    let mut state = cache.incremental.write();
                    let state = state.as_mut().expect("segment publication requires an incremental cache");
                    state.record_keyed_segment(source, &recipes);
                    retained.set(source);
                }
                return Ok(Some(PipelineCacheSegment { data, recipes }));
            }
            let sources: Vec<_> = non_empty.iter().map(|(source, _, _)| *source).collect();
            unsafe { device.merge_pipeline_caches(batch.raw(), &sources) }?;
            let data = unsafe { device.get_pipeline_cache_data(batch.raw()) }?;
            if data == empty {
                return Ok(None);
            }
            let has_unkeyed = non_empty.iter().any(|(_, key, _)| key.is_none());
            let mut recipes: Vec<_> = non_empty.iter().filter_map(|(_, key, _)| *key).collect();
            recipes.sort_unstable();
            recipes.dedup();
            // Keep keyed batches as their own untouched handles so merging
            // into a shared segment cache cannot drop RT executable links.
            if recipes.is_empty() {
                self.merge_unkeyed_segments(cache, &[batch.raw()])?;
            } else {
                if has_unkeyed || !cache.seeded {
                    self.merge_unkeyed_segments(cache, &[batch.raw()])?;
                }
                let mut state = cache.incremental.write();
                let state = state.as_mut().expect("segment publication requires an incremental cache");
                state.record_keyed_segment(batch.into_raw(), &recipes);
            }
            Ok(Some(PipelineCacheSegment { data, recipes }))
        }, |source| {
            if source != retained.get() {
                unsafe { device.destroy_pipeline_cache(source, None) };
            }
        })
    }

    pub(super) fn destroy_pipeline_cache_segments(&self, cache: &mut PipelineCache) {
        if let Some(state) = cache.incremental.get_mut() {
            if let Some(unkeyed) = state.unkeyed_segments.take() {
                unsafe { self.raw_device().destroy_pipeline_cache(unkeyed, None) };
            }
            for segment in state.keyed_segments.drain(..) {
                unsafe { self.raw_device().destroy_pipeline_cache(segment, None) };
            }
            for (source, _) in state.completed.get_mut().drain(..) {
                unsafe { self.raw_device().destroy_pipeline_cache(source, None) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    #[test]
    fn scene_entries_remain_independently_probeable_after_opening_a_seed() {
        let prepared = vk::PipelineCache::from_raw(1);
        let unkeyed = vk::PipelineCache::from_raw(2);
        let mut state = IncrementalCache::default();
        let probe = |state: &IncrementalCache, recipe, lookup| {
            state.probe_sources(prepared, recipe, lookup).into_iter().flatten().collect::<Vec<_>>()
        };

        assert_eq!(state.unkeyed_merge_target(prepared, false, || unreachable!()), Ok(prepared));
        assert_eq!(probe(&state, None, PipelineCacheLookup::Probe), [prepared]);

        assert_eq!(state.unkeyed_merge_target(prepared, true, || Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)),
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert_eq!(probe(&state, None, PipelineCacheLookup::Probe), [prepared]);

        assert_eq!(state.unkeyed_merge_target(prepared, true, || Ok(unkeyed)), Ok(unkeyed));
        assert_eq!(state.unkeyed_merge_target(prepared, true, || unreachable!()), Ok(unkeyed));
        assert_eq!(probe(&state, None, PipelineCacheLookup::Probe), [unkeyed, prepared]);
    }

    #[test]
    fn recorded_probe_routes_each_recipe_to_its_own_segment_handle() {
        let prepared = vk::PipelineCache::from_raw(1);
        let unkeyed = vk::PipelineCache::from_raw(2);
        let seg_material = vk::PipelineCache::from_raw(3);
        let seg_link = vk::PipelineCache::from_raw(4);
        let seg_link_newer = vk::PipelineCache::from_raw(5);
        let in_prepared = [1u8; 32];
        let in_material = [2u8; 32];
        let in_link = [3u8; 32];
        let in_both = [4u8; 32];
        let unknown = [5u8; 32];

        let mut state = IncrementalCache::default();
        state.prepared_recipes.extend([in_prepared, in_both]);
        assert_eq!(state.unkeyed_merge_target(prepared, true, || Ok(unkeyed)), Ok(unkeyed));
        state.record_keyed_segment(seg_material, &[in_material, in_both]);
        state.record_keyed_segment(seg_link, &[in_link]);

        let probe = |state: &IncrementalCache, recipe, lookup| {
            state.probe_sources(prepared, recipe, lookup).into_iter().flatten().collect::<Vec<_>>()
        };

        // Each keyed segment routes directly to its own untouched handle without
        // merging into a shared segment cache. Prepared-only executable links
        // probe `prepared` directly and never hit any segment cache first.
        assert_eq!(probe(&state, Some(in_prepared), PipelineCacheLookup::ProbeRecorded), [prepared]);
        assert_eq!(probe(&state, Some(in_material), PipelineCacheLookup::ProbeRecorded), [seg_material]);
        assert_eq!(probe(&state, Some(in_link), PipelineCacheLookup::ProbeRecorded), [seg_link]);
        assert_eq!(probe(&state, Some(in_both), PipelineCacheLookup::ProbeRecorded), [prepared, seg_material]);
        assert_eq!(probe(&state, Some(unknown), PipelineCacheLookup::ProbeRecorded), []);
        assert_eq!(probe(&state, None, PipelineCacheLookup::ProbeRecorded), []);

        // General probes prefer the prepared archive when it holds the recipe,
        // otherwise the owning keyed segment, and fall back to unkeyed/prepared.
        assert_eq!(probe(&state, Some(in_prepared), PipelineCacheLookup::Probe), [prepared, unkeyed]);
        assert_eq!(probe(&state, Some(in_both), PipelineCacheLookup::Probe), [prepared, seg_material, unkeyed]);
        assert_eq!(probe(&state, Some(in_material), PipelineCacheLookup::Probe), [seg_material, prepared, unkeyed]);
        assert_eq!(probe(&state, Some(in_link), PipelineCacheLookup::Probe), [seg_link, prepared, unkeyed]);
        assert_eq!(probe(&state, Some(unknown), PipelineCacheLookup::Probe), [unkeyed, prepared]);
        assert_eq!(probe(&state, None, PipelineCacheLookup::Probe), [unkeyed, prepared]);
        assert_eq!(probe(&state, Some(in_prepared), PipelineCacheLookup::Capture), []);

        // Newer captures for an existing recipe replace the mapped handle while
        // keeping the old handle tracked for destruction.
        state.record_keyed_segment(seg_link_newer, &[in_link]);
        assert_eq!(probe(&state, Some(in_link), PipelineCacheLookup::ProbeRecorded), [seg_link_newer]);
        assert_eq!(state.keyed_segments, [seg_material, seg_link, seg_link_newer]);
    }

    #[test]
    fn failed_batch_releases_every_completed_cache() {
        let mut released = Vec::new();
        for first in (1..=64).step_by(2) {
            let pair = [first, first + 1];
            let result = finish_batch(
                pair.into_iter().map(|raw| (vk::PipelineCache::from_raw(raw), None)).collect(),
                |_| Err::<(), _>(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                |cache| released.push(cache.as_raw()),
            );
            assert_eq!(result, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
            assert_eq!(&released[released.len() - pair.len()..], &pair);
        }
        assert_eq!(released, (1..=64).collect::<Vec<_>>());
    }

    #[test]
    fn filter_non_empty_batch_drops_empty_sources_and_their_recipes() {
        let empty_cache = vk::PipelineCache::from_raw(10);
        let filled_cache = vk::PipelineCache::from_raw(11);
        let unkeyed_filled = vk::PipelineCache::from_raw(12);
        let empty_key = [1u8; 32];
        let filled_key = [2u8; 32];
        let empty_bytes = b"empty-header";
        let finished = [
            (empty_cache, Some(empty_key)),
            (filled_cache, Some(filled_key)),
            (unkeyed_filled, None),
        ];

        let kept = filter_non_empty_batch(&finished, empty_bytes, |cache| {
            if cache == empty_cache {
                Ok(empty_bytes.to_vec())
            } else {
                Ok(b"compiled-pipeline-bytes".to_vec())
            }
        }).unwrap();

        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].0, filled_cache);
        assert_eq!(kept[0].1, Some(filled_key));
        assert_eq!(kept[1].0, unkeyed_filled);
        assert_eq!(kept[1].1, None);
    }

    #[test]
    fn panicking_batch_releases_every_completed_cache() {
        let released = Mutex::new(Vec::new());
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = finish_batch(
                vec![
                    (vk::PipelineCache::from_raw(101), None),
                    (vk::PipelineCache::from_raw(102), Some([3u8; 32])),
                ],
                |_| -> Result<(), vk::Result> { panic!("capture panic") },
                |cache| released.lock().push(cache.as_raw()),
            );
        }));
        assert!(outcome.is_err());
        assert_eq!(*released.lock(), [101, 102]);
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn open_vulkan_device_for_test() -> Option<crate::OpenDevice<super::super::Api>> {
        use crate::{Adapter as _, Instance as _};

        let instance = unsafe {
            super::super::Instance::init(&crate::InstanceDescriptor {
                name: "wgpu-hal-pipeline-cache-test",
                flags: wgt::InstanceFlags::empty(),
                memory_budget_thresholds: Default::default(),
                backend_options: Default::default(),
                telemetry: None,
                display: None,
            })
        }
        .ok()?;
        let adapters = unsafe { instance.enumerate_adapters(None) };
        for exposed in adapters {
            if !exposed.features.contains(wgt::Features::PIPELINE_CACHE) {
                continue;
            }
            if let Ok(open) = unsafe {
                exposed.adapter.open(
                    wgt::Features::PIPELINE_CACHE,
                    &wgt::Limits::downlevel_defaults(),
                    &wgt::MemoryHints::Performance,
                )
            } {
                return Some(open);
            }
        }
        None
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn build_valid_segment_bytes(device: &Device) -> Vec<u8> {
        use crate::Device as _;

        let source = unsafe {
            device.create_pipeline_cache(&crate::PipelineCacheDescriptor {
                label: Some("segment source"),
                data: None,
            })
        }
        .expect("create source pipeline cache");

        let mut module = naga::Module::default();
        module.entry_points.push(naga::EntryPoint {
            name: alloc::string::String::from("main"),
            stage: naga::ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [1, 1, 1],
            workgroup_size_overrides: None,
            function: naga::Function::default(),
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("validate trivial compute shader");

        let shader = unsafe {
            device.create_shader_module(
                &crate::ShaderModuleDescriptor {
                    label: Some("trivial compute"),
                    runtime_checks: wgt::ShaderRuntimeChecks::unchecked(),
                },
                crate::ShaderInput::Naga(crate::NagaShader {
                    module: alloc::borrow::Cow::Owned(module),
                    info,
                    debug_source: None,
                }),
            )
        }
        .expect("create compute shader module");
        let layout = unsafe {
            device.create_pipeline_layout(&crate::PipelineLayoutDescriptor {
                label: Some("empty layout"),
                flags: crate::PipelineLayoutFlags::empty(),
                bind_group_layouts: &[],
                immediate_size: 0,
            })
        }
        .expect("create empty pipeline layout");
        let pipeline = unsafe {
            device.create_compute_pipeline(&crate::ComputePipelineDescriptor {
                label: Some("trivial compute pipeline"),
                layout: &layout,
                stage: crate::ProgrammableStage {
                    module: &shader,
                    entry_point: "main",
                    constants: &Default::default(),
                    zero_initialize_workgroup_memory: false,
                },
                cache: Some(&source),
            })
        }
        .expect("create compute pipeline");

        let bytes = unsafe { device.pipeline_cache_get_data(&source) }
            .expect("export source pipeline cache");
        assert!(!bytes.is_empty(), "exported pipeline cache must be non-empty");

        unsafe {
            device.destroy_compute_pipeline(pipeline);
            device.destroy_pipeline_layout(layout);
            device.destroy_shader_module(shader);
            device.destroy_pipeline_cache(source);
        }
        bytes
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn import_pipeline_cache_segment_merges_into_ordinary_cache() {
        use crate::Device as _;

        let open = open_vulkan_device_for_test()
            .expect("Vulkan device with PIPELINE_CACHE required");
        let device = &open.device;
        let segment = build_valid_segment_bytes(device);

        // Fresh unenabled ordinary cache: both unkeyed and keyed imports merge into `raw`.
        let ordinary = unsafe {
            device.create_pipeline_cache(&crate::PipelineCacheDescriptor {
                label: Some("ordinary fresh"),
                data: None,
            })
        }
        .expect("create ordinary cache");
        assert!(ordinary.incremental.read().is_none());
        assert!(unsafe { device.import_pipeline_cache_segment(&ordinary, &segment, &[]) });
        assert!(unsafe { device.import_pipeline_cache_segment(&ordinary, &segment, &[[7u8; 32]]) });
        assert!(ordinary.incremental.read().is_none());
        let exported = unsafe { device.pipeline_cache_get_data(&ordinary) }
            .expect("export ordinary cache");
        assert!(!exported.is_empty());

        // Reopening the exported ordinary cache bytes must succeed.
        let reopened = unsafe {
            device.create_pipeline_cache(&crate::PipelineCacheDescriptor {
                label: Some("ordinary reopened"),
                data: Some(&exported),
            })
        }
        .expect("reopen exported ordinary cache");
        assert!(unsafe { device.import_pipeline_cache_segment(&reopened, &segment, &[]) });
        assert!(unsafe { device.import_pipeline_cache_segment(&reopened, &segment, &[[8u8; 32]]) });
        let reopened_exported = unsafe { device.pipeline_cache_get_data(&reopened) }
            .expect("export seeded ordinary cache");
        assert!(!reopened_exported.is_empty());

        // Seeded incremental cache keeps its separate unkeyed and keyed lookup caches.
        if device.supports_pipeline_cache_segments() {
            let seeded_inc = unsafe {
                device.create_pipeline_cache(&crate::PipelineCacheDescriptor {
                    label: Some("seeded incremental"),
                    data: Some(&segment),
                })
            }
            .expect("create seeded incremental cache");
            device.enable_pipeline_cache_segments(&seeded_inc, core::iter::empty());
            assert!(unsafe { device.import_pipeline_cache_segment(&seeded_inc, &segment, &[]) });
            assert!(seeded_inc.incremental.read().as_ref().unwrap().unkeyed_segments.is_some());
            assert!(unsafe {
                device.import_pipeline_cache_segment(&seeded_inc, &segment, &[[9u8; 32]])
            });
            assert_eq!(seeded_inc.incremental.read().as_ref().unwrap().keyed_segments.len(), 1);
            let inc_exported = unsafe { device.pipeline_cache_get_data(&seeded_inc) }
                .expect("export seeded incremental cache");
            assert!(!inc_exported.is_empty());
            unsafe { device.destroy_pipeline_cache(seeded_inc) };
        }

        unsafe {
            device.destroy_pipeline_cache(reopened);
            device.destroy_pipeline_cache(ordinary);
        }
    }
}
