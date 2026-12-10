//! A snapshot serializes logical columns in declaration order. Device spans are
//! transfer segments only and do not participate in the file format.
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) struct StagingReservation {
    used: Arc<AtomicUsize>,
    slots: usize,
}

impl StagingReservation {
    fn acquire(used: &Arc<AtomicUsize>, size: u64, free: Option<u64>) -> Option<Self> {
        const CAPACITY: usize = PASSING_CHECKPOINTS + 1;
        if size == 0 || free.is_some_and(|free| size > free) {
            return None;
        }
        // Large copies occupy the whole budget until their owner drops them.
        // With no telemetry, allow one paged attempt at a time.
        let slots = if free.is_some_and(|free| size <= free / CAPACITY as u64) {
            1
        } else {
            CAPACITY
        };
        used.fetch_update(Ordering::AcqRel, Ordering::Acquire, |live| {
            (live <= CAPACITY - slots).then_some(live + slots)
        }).ok()?;
        Some(Self { used: Arc::clone(used), slots })
    }
}

impl Drop for StagingReservation {
    fn drop(&mut self) {
        self.used.fetch_sub(self.slots, Ordering::AcqRel);
    }
}

#[cfg(test)]
#[test]
fn disk_staging_admission_covers_all_live_checkpoints() {
    let used = Arc::new(AtomicUsize::new(0));
    let reserve = |size, free| StagingReservation::acquire(&used, size, free);
    assert!(reserve(101, Some(100)).is_none());
    let small = reserve(30, Some(90)).unwrap();
    assert!(reserve(31, Some(90)).is_none());
    let second = reserve(30, Some(90)).unwrap();
    let third = reserve(30, Some(90)).unwrap();
    assert!(reserve(1, Some(90)).is_none());
    drop((small, second, third));
    for free in [Some(90), None] {
        let exclusive = reserve(31, free).unwrap();
        assert!(reserve(1, Some(1000)).is_none());
        drop(exclusive);
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize, PartialEq)]
struct ColumnHeader {
    scope: Option<usize>,
    name: String,
    previous: bool,
    element: v2::BufferType,
    count: u32,
    dims: Option<[u32; 3]>,
}

pub(super) struct Column {
    header: ColumnHeader,
    spans: Vec<(usize, u64, u64)>,
}

impl Column {
    pub(super) fn new(
        scope: Option<usize>,
        name: &str,
        element: v2::BufferType,
        dims: Option<[u32; 3]>,
        binding: &AttributeBinding,
        pages: Option<&[usize]>,
        previous: bool,
    ) -> Self {
        Self {
            header: ColumnHeader {
                scope,
                name: name.into(),
                element,
                count: binding.count,
                dims,
                previous,
            },
            spans: binding
                .spans
                .iter()
                .map(|span| {
                    let page = span.page as usize;
                    (
                        pages.map_or(page, |ids| ids[page]),
                        u64::from(span.offset) * 4,
                        u64::from(span.count) * u64::from(binding.width) * 4,
                    )
                })
                .collect(),
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, PartialEq)]
struct Header {
    tick: u32,
    seed: u32,
    lineage: [u8; 32],
    arenas: BTreeMap<String, u32>,
    columns: Vec<ColumnHeader>,
}

impl Compute {
    /// Resolve a whole logical simulation column against the cursor's committed
    /// generation. All returned spans belong to the generation under its lock.
    pub(crate) fn committed_column<'a>(&'a self, cursor: &'a Cursor, name: &str)
        -> Result<Vec<(&'a wgpu::Buffer,u64,u64)>>
    {
        let column = self.snapshot_columns.iter().find(|c| c.header.scope.is_none()
            && !c.header.previous && c.header.name==name)
            .with_context(|| format!("missing published simulation column {name}"))?;
        Ok(column.spans.iter().map(|&range|cursor.contact_storage.range(&self.pages,range)).collect())
    }

    fn snapshot_header(&self, tick: u32, pages: &contacts::Extents) -> Option<Header> {
        let mut arenas = BTreeMap::new();
        for arena in &self.arenas {
            let rows = arena
                .pages()
                .next()
                .and_then(|p| pages.get(&p))
                .map_or(arena.seed_rows(), |e| e.rows);
            arenas.insert(arena.name.clone(), rows);
        }
        let columns = self
            .snapshot_columns
            .iter()
            .map(|column| {
                let mut header = column.header.clone();
                if let Some(extent) = column.spans.first().and_then(|span| pages.get(&span.0)) {
                    header.count = extent.length(u64::from(header.count))?.try_into().ok()?;
                    header.dims = Some([header.count, 1, 1]);
                }
                Some(header)
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Header {
            tick,
            seed: self.simulation.as_ref()?.seed,
            lineage: *self.identity.as_bytes(),
            arenas,
            columns,
        })
    }

    pub(super) fn snapshot_prefix(
        &self,
        tick: u32,
        storage: &contacts::Generation,
    ) -> Option<Vec<u8>> {
        let json = serde_json::to_vec(&self.snapshot_header(tick, &storage.pages)?).ok()?;
        let mut prefix = u32::try_from(json.len()).ok()?.to_le_bytes().to_vec();
        prefix.extend(json);
        Some(prefix)
    }

    pub(super) fn snapshot_payload<'a>(
        &self,
        tick: u32,
        blob: &'a [u8],
    ) -> Option<(contacts::Extents, &'a [u8])> {
        let (len, body) = blob.split_at_checked(4)?;
        let (json, data) =
            body.split_at_checked(u32::from_le_bytes(len.try_into().ok()?) as usize)?;
        let header: Header = serde_json::from_slice(json).ok()?;
        let capacities = self
            .arenas
            .iter()
            .map(|a| header.arenas.get(&a.name).copied())
            .collect::<Option<Vec<_>>>()?;
        let pages = contacts::Generation::extents(self, &capacities).ok()?;
        if self.snapshot_header(tick, &pages)? != header {
            return None;
        }
        let bytes = header.columns.iter().try_fold(0u64, |sum, c| {
            sum.checked_add(u64::from(c.count) * c.element.width() as u64 * 4)
        })?;
        (bytes == data.len() as u64).then_some((pages, data))
    }

    pub(super) fn snapshot_segments<'a>(
        &'a self,
        storage: &'a contacts::Generation,
    ) -> impl Iterator<Item = (&'a wgpu::Buffer, u64, u64)> + 'a {
        self.snapshot_columns.iter().flat_map(move |column| {
            column.spans.iter().map(move |&range| {
                if column.header.previous {
                    storage.history_range(self, range)
                } else {
                    storage.range(&self.pages, range)
                }
            })
        })
    }
}

/// One named state buffer, as `ask` reads it back.
pub(crate) struct StateBuffer {
    pub element: v2::BufferType,
    /// Visible elements in the committed generation.
    pub count: u64,
    pub recorded: bool,
    spans: Vec<(usize, u64, u64)>,
}

impl Compute {
    /// The named global state buffer, backed by a committed tick or playback.
    pub(crate) fn state_buffer(&self, cursor: &Cursor, name: &str) -> Option<StateBuffer> {
        if let Some(column) = self.recorded_state_columns.iter().find(|column| column.header.name == name) {
            return Some(StateBuffer { element: column.header.element, count: column.header.count.into(),
                recorded: true, spans: column.spans.clone() });
        }
        let column = self.snapshot_columns.iter()
            .find(|column| column.header.scope.is_none() && !column.header.previous && column.header.name == name)?;
        let header = self.snapshot_header(cursor.simulation.unwrap_or(0), &cursor.contact_storage.pages)?;
        let count = header.columns.iter()
            .find(|c| c.scope.is_none() && !c.previous && c.name == name)
            .map_or(column.header.count, |c| c.count);
        Some(StateBuffer { element: column.header.element, count: count.into(), recorded: false, spans: column.spans.clone() })
    }
    /// Record copies of state elements [first, first + count) to `staging` at byte `at`.
    pub(crate) fn copy_state(&self, cursor: &Cursor, encoder: &mut wgpu::CommandEncoder,
        state: &StateBuffer, [first, count]: [u64; 2], staging: &wgpu::Buffer, at: u64) {
        let stride = state.element.width() as u64 * 4;
        let mut start = 0;
        for &span in &state.spans {
            let (buffer, offset, bytes) = if state.recorded {
                let (page, offset, bytes) = span;
                (&self.pages[page], offset, bytes)
            } else {
                cursor.contact_storage.range(&self.pages, span)
            };
            let elements = bytes / stride;
            let (lo, hi) = (first.max(start), (first + count).min(start + elements));
            if lo < hi {
                encoder.copy_buffer_to_buffer(buffer, offset + (lo - start) * stride,
                    staging, at + (lo - first) * stride, (hi - lo) * stride);
            }
            start += elements;
        }
    }
    /// Fixed seed pages can still be shared with the committed generation.
    /// Save just the ranges the rewind will overwrite, before the first reset.
    pub(super) fn rewind_seed(
        &self,
        cursor: &mut Cursor,
        encoder: &mut wgpu::CommandEncoder,
        sim: &v2::Simulation,
        cut: &mut dyn FnMut(&mut wgpu::CommandEncoder),
    ) -> Result<()> {
        let mut touched = Vec::new();
        if !cursor.simulation_dirty {
            for &(page, offset, bytes) in &self.simulation_ranges {
                touched.push((&self.pages[page], offset, bytes));
            }
            for &(schedule, page, offset, bytes) in &self.previous_state.ranges {
                if schedule == ComputeSchedule::Simulation {
                    touched.push((&self.previous_state.pages[&page], offset, bytes));
                }
            }
            touched.push((&self.tick, 0, 16));
        }
        let clock = contacts::upload(
            &self.device,
            "seed simulation clock",
            bytemuck::cast_slice(&[0u32, (sim.t0.as_f64() as f32).to_bits(), 0, sim.seed]),
            wgpu::BufferUsages::COPY_SRC,
        )?;
        let backups = touched
            .iter()
            .map(|&(_, _, size)| {
                contacts::allocate(
                    &self.device,
                    "committed state during seed rewind",
                    size,
                    wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        for (&(buffer, start, bytes), backup) in touched.iter().zip(&backups) {
            encoder.copy_buffer_to_buffer(buffer, start, backup, 0, bytes);
        }
        let original = std::mem::take(&mut cursor.contact_storage);
        if !original.pages.is_empty()
            && let Some(group) = &mut cursor.executor
        {
            group.invalidate_generation();
        }
        let revisions = cursor.publications.clone();
        let placement = cursor.placement_revision;
        for &(page, offset, bytes) in &self.simulation_ranges {
            encoder.copy_buffer_to_buffer(
                &self.initial[page],
                offset,
                &self.pages[page],
                offset,
                bytes,
            );
        }
        for &(schedule, page, offset, bytes) in &self.previous_state.ranges {
            if schedule == ComputeSchedule::Simulation {
                encoder.clear_buffer(&self.previous_state.pages[&page], offset, Some(bytes));
            }
        }
        for name in &sim.state {
            cursor.publish_source(name);
        }
        if self
            .dispatches
            .iter()
            .any(|d| d.schedule == ComputeSchedule::Simulation && d.writes_placement)
        {
            cursor.publish_placement();
        }
        encoder.copy_buffer_to_buffer(&clock, 0, &self.tick, 0, 16);
        if let Err(error) = self.run_init(encoder, cursor, sim, cut) {
            cursor.contact_storage = original;
            cursor.publications = revisions;
            cursor.placement_revision = placement;
            for (&(buffer, start, bytes), backup) in touched.iter().zip(&backups) {
                encoder.copy_buffer_to_buffer(backup, 0, buffer, start, bytes);
            }
            let next = self.device.create_command_encoder(&Default::default());
            crate::command_finish::Segments::submit(&self.queue, std::mem::replace(encoder, next));
            return Err(error);
        }
        if !original.pages.is_empty() {
            cursor.retention_stride = None;
        }
        cursor.simulation = None;
        cursor.simulation_dirty = false;
        Ok(())
    }

    /// None when the device reports no driver build to key checkpoints by.
    pub(super) fn checkpoint_path(&self, tick: u32) -> Option<PathBuf> {
        let mut key = blake3::Hasher::new();
        key.update(self.identity.as_bytes());
        key.update(&tick.to_le_bytes());
        self.checkpoint_store.simulation_path(3, key.finalize())
    }
    pub(super) fn snapshot_bytes(&self, cursor: &Cursor) -> u64 {
        self.snapshot_segments(&cursor.contact_storage)
            .map(|(_, _, bytes)| bytes)
            .sum()
    }
    pub(super) fn seek_disk(
        &self,
        cursor: &mut Cursor,
        encoder: &mut wgpu::CommandEncoder,
        target: u32,
        minimum: u32,
    ) -> Option<u32> {
        if self.gpu_only_checkpoints
            || self.simulation_ranges.is_empty()
            || !self.checkpoint_store.supports_simulation_checkpoints()
        {
            return None;
        }
        for tick in (1..=target / CHECKPOINT_INTERVAL)
            .rev()
            .map(|n| n * CHECKPOINT_INTERVAL)
        {
            if tick <= minimum {
                break;
            }
            #[cfg(test)]
            {
                cursor.disk_checkpoint_candidates += 1;
            }
            let Some(bytes) = self.checkpoint_path(tick).and_then(|path| disk_cache::read_mapped(&path)) else {
                continue;
            };
            let Some((pages, state)) = self.snapshot_payload(tick, &bytes) else {
                continue;
            };
            let admitted = cursor
                .contact_storage
                .reserve_restore(self, &pages, |storage| {
                    let mut src = 0;
                    self.snapshot_segments(storage)
                        .map(|(_, _, count)| {
                            let end = src + count as usize;
                            let upload = contacts::upload(
                                &self.device,
                                "simulation checkpoint restore",
                                &state[src..end],
                                wgpu::BufferUsages::COPY_SRC,
                            )?;
                            src = end;
                            Ok(upload)
                        })
                        .collect::<Result<Vec<_>>>()
                });
            let Ok((replacement, uploads)) = admitted else {
                continue;
            };
            let storage = replacement.as_ref().unwrap_or(&cursor.contact_storage);
            for ((dst, offset, count), upload) in self.snapshot_segments(storage).zip(&uploads) {
                encoder.copy_buffer_to_buffer(upload, 0, dst, offset, count);
            }
            if let Some(storage) = replacement {
                if let Some(group) = &mut cursor.executor { group.invalidate_generation(); }
                cursor.contact_storage = storage;
                cursor.retention_stride = None;
            }
            cursor.contact_storage.demands_fit = false;
            return Some(tick);
        }
        None
    }
    pub(super) fn restore_resident(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor,
        target: u32,
        include_scrub: bool,
    ) -> Option<u32> {
        let minimum = cursor.simulation.filter(|&tick| tick <= target);
        let mut eligible: Vec<_> = cursor
            .resident
            .iter()
            .chain(cursor.scrub_cache.iter().filter(|_| include_scrub))
            .filter_map(|entry| {
                (minimum.is_none_or(|live| entry.tick > live) && entry.tick <= target)
                    .then(|| entry.payload.get().map(|buffer| (entry.tick, buffer, entry.arena_rows.clone())))
                    .flatten()
            })
            .collect();
        eligible.sort_by_key(|(tick, _, _)| std::cmp::Reverse(*tick));
        for (tick, buffer, arena_rows) in eligible {
            let pages = contacts::Generation::extents(self, &arena_rows).ok()?;
            let Ok((replacement, ())) =
                cursor
                    .contact_storage
                    .reserve_restore(self, &pages, |_| Ok(()))
            else {
                continue;
            };
            let destination = replacement.as_ref().unwrap_or(&cursor.contact_storage);
            let mut src = 0;
            for (dst, offset, bytes) in self.snapshot_segments(destination) {
                encoder.copy_buffer_to_buffer(&buffer, src, dst, offset, bytes);
                src += bytes;
            }
            if let Some(storage) = replacement {
                if let Some(group) = &mut cursor.executor { group.invalidate_generation(); }
                cursor.contact_storage = storage;
            }
            cursor.contact_storage.demands_fit = false;
            return Some(tick);
        }
        None
    }

    pub(super) fn scrub_stride(&self, cursor: &Cursor) -> u32 {
        let bytes = self.snapshot_bytes(cursor);
        if bytes > 0 && bytes <= SCRUB_CACHE_FINE_BYTES {
            SCRUB_CACHE_FINE_STRIDE
        } else {
            CHECKPOINT_INTERVAL
        }
    }

    pub(super) fn save_scrub_snapshot(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor,
        tick: u32,
    ) {
        if tick == 0 || self.snapshot_columns.is_empty() {
            return;
        }
        cursor.scrub_cache.retain(|entry| entry.payload.is_resident());
        if let Some(pos) = cursor.scrub_cache.iter().position(|entry| entry.tick == tick) {
            if let Some(entry) = cursor.scrub_cache.remove(pos) {
                cursor.scrub_cache.push_back(entry);
            }
            return;
        }
        let size = self.snapshot_bytes(cursor);
        if size == 0 || size > self.device.limits().max_buffer_size || size > SCRUB_CACHE_MAX_BYTES / 2 {
            return;
        }
        let headroom = crate::residency::gpu_headroom(&self.device);
        let budget = headroom
            .map_or(SCRUB_CACHE_MAX_BYTES, |free| (free / 4).min(SCRUB_CACHE_MAX_BYTES));
        if size > budget {
            return;
        }
        let mut held: u64 = cursor
            .scrub_cache
            .iter()
            .filter_map(|entry| entry.payload.get().map(|buffer| buffer.size()))
            .sum();
        let mut reusable = None;
        while cursor.scrub_cache.len() >= SCRUB_CACHE_MAX_ENTRIES || held + size > budget {
            let Some(evicted) = cursor.scrub_cache.pop_front() else { break };
            if let Some(buffer) = evicted.payload.take() {
                let evicted_size = buffer.size();
                held = held.saturating_sub(evicted_size);
                if reusable.is_none() && evicted_size == size {
                    reusable = std::sync::Arc::try_unwrap(buffer).ok();
                }
            }
        }
        let Some(buffer) = reusable.or_else(|| {
            if headroom.is_some_and(|free| free < size) {
                return None;
            }
            crate::gpu_memory::retention_buffer(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("scrub simulation checkpoint"),
                    size,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        }) else {
            return;
        };
        let cache = crate::residency::Cache::new(&crate::gpu_memory::ledger(&self.device));
        let mut dst = 0;
        for (source, offset, bytes) in self.snapshot_segments(&cursor.contact_storage) {
            encoder.copy_buffer_to_buffer(source, offset, &buffer, dst, bytes);
            dst += bytes;
        }
        cache.insert(buffer, size);
        cursor.scrub_cache.push_back(ResidentSnapshot {
            tick,
            payload: cache,
            arena_rows: cursor.contact_storage.capacities(self),
        });
    }

    fn frame_scrub_segments(&self) -> Vec<(&wgpu::Buffer, u64, u64)> {
        let mut segments = Vec::new();
        for range in &self.frame_ranges {
            segments.push((&self.pages[range.page], range.offset, range.bytes));
            if let Some(before) = &range.before_pose {
                segments.push((before, 0, range.bytes));
            }
        }
        for &(schedule, page, offset, bytes) in &self.previous_state.ranges {
            if schedule == ComputeSchedule::Frame {
                segments.push((&self.previous_state.pages[&page], offset, bytes));
            }
        }
        segments
    }

    pub(super) fn save_frame_scrub(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor,
        frame: u32,
    ) {
        if frame == 0 || self.frame_ranges.is_empty() {
            return;
        }
        cursor.frame_scrub_cache.retain(|entry| entry.payload.is_resident());
        if let Some(pos) = cursor.frame_scrub_cache.iter().position(|entry| entry.frame == frame) {
            if let Some(entry) = cursor.frame_scrub_cache.remove(pos) {
                cursor.frame_scrub_cache.push_back(entry);
            }
            return;
        }
        let segments = self.frame_scrub_segments();
        let size: u64 = segments.iter().map(|&(_, _, bytes)| bytes).sum();
        if size == 0 || size > self.device.limits().max_buffer_size || size > SCRUB_CACHE_MAX_BYTES / 2 {
            return;
        }
        let headroom = crate::residency::gpu_headroom(&self.device);
        let budget = headroom
            .map_or(SCRUB_CACHE_MAX_BYTES, |free| (free / 4).min(SCRUB_CACHE_MAX_BYTES));
        if size > budget {
            return;
        }
        let mut held: u64 = cursor.frame_scrub_cache.iter().map(|entry| entry.bytes).sum();
        let mut reusable = None;
        while cursor.frame_scrub_cache.len() >= FRAME_SCRUB_CACHE_MAX_ENTRIES || held + size > budget {
            let Some(evicted) = cursor.frame_scrub_cache.pop_front() else { break };
            held = held.saturating_sub(evicted.bytes);
            if let Some(buffer) = evicted.payload.take()
                && reusable.is_none()
                && buffer.size() == size
            {
                reusable = std::sync::Arc::try_unwrap(buffer).ok();
            }
        }
        let Some(buffer) = reusable.or_else(|| {
            if headroom.is_some_and(|free| free < size) {
                return None;
            }
            crate::gpu_memory::retention_buffer(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("scrub frame checkpoint"),
                    size,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        }) else {
            return;
        };
        let cache = crate::residency::Cache::new(&crate::gpu_memory::ledger(&self.device));
        let mut dst = 0;
        for (source, offset, bytes) in segments {
            encoder.copy_buffer_to_buffer(source, offset, &buffer, dst, bytes);
            dst += bytes;
        }
        cache.insert(buffer, size);
        cursor.frame_scrub_cache.push_back(FrameScrubSnapshot {
            frame,
            payload: cache,
            bytes: size,
        });
    }

    fn restore_frame_scrub_between(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor,
        minimum: Option<u32>,
        target: u32,
    ) -> Option<u32> {
        cursor.frame_scrub_cache.retain(|entry| entry.payload.is_resident());
        let best = cursor
            .frame_scrub_cache
            .iter()
            .filter(|entry| minimum.is_none_or(|live| entry.frame > live) && entry.frame <= target)
            .max_by_key(|entry| entry.frame)
            .and_then(|entry| entry.payload.get().map(|buffer| (entry.frame, buffer)))?;
        let mut src = 0;
        for (dst, offset, bytes) in self.frame_scrub_segments() {
            encoder.copy_buffer_to_buffer(&best.1, src, dst, offset, bytes);
            src += bytes;
        }
        Some(best.0)
    }

    pub(super) fn restore_frame_scrub(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor,
        target: u32,
    ) -> Option<u32> {
        self.restore_frame_scrub_between(encoder, cursor, None, target)
    }

    pub(super) fn restore_frame_scrub_ahead(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor,
        target: u32,
    ) -> Option<u32> {
        self.restore_frame_scrub_between(encoder, cursor, cursor.frame, target)
    }
    pub(super) fn retain_resident(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor,
        target: u32,
    ) {
        if let Some(buffer) = self.reserve_resident(cursor, target) {
            self.commit_resident(encoder, cursor, target, buffer);
        }
    }
    pub(super) fn reserve_resident(
        &self,
        cursor: &mut Cursor,
        target: u32,
    ) -> Option<wgpu::Buffer> {
        if !cursor.requested.contains_key(&target) {
            return None;
        }
        cursor.resident.retain(|entry| entry.payload.is_resident());
        if cursor.resident.iter().any(|entry| entry.tick == target) {
            return None;
        }
        let size = self.snapshot_bytes(cursor);
        if size == 0 || size > self.device.limits().max_buffer_size {
            return None;
        }
        let headroom = crate::residency::gpu_headroom(&self.device);
        if cursor.retention_stride.is_none() {
            if let Some(free) = headroom {
                let capacity = (free / size)
                    .saturating_add(cursor.resident.len() as u64)
                    .max(1);
                let first = *cursor.requested.first_key_value().unwrap().0;
                let last = *cursor.requested.last_key_value().unwrap().0;
                cursor.retention_stride = Some(if cursor.requested.len() as u64 <= capacity {
                    1
                } else {
                    (u64::from(last - first) + 1)
                        .div_ceil(capacity)
                        .clamp(1, u64::from(u32::MAX)) as u32
                });
            }
        }
        // Preserve prefixes across the exposure when every tick cannot fit.
        // The earliest request anchors the retained sequence.
        if target % cursor.retention_stride.unwrap_or(1) != 0
            && cursor
                .requested
                .first_key_value()
                .is_none_or(|(&first, _)| target != first)
        {
            return None;
        }
        // Copies and consumers use the same ordered queue. A retired request's
        // buffer can be overwritten after its previous restore, without a wait.
        let reusable = cursor
            .resident
            .iter()
            .position(|entry| !cursor.requested.contains_key(&entry.tick))
            .and_then(|index| cursor.resident.remove(index))
            .and_then(|entry| entry.payload.take())
            .and_then(|buffer| std::sync::Arc::try_unwrap(buffer).ok())
            .filter(|buffer| buffer.size() == size);
        let buffer = reusable.or_else(|| {
            // A successful virtual allocation does not guarantee that queued
            // copies can commit it. Check worker headroom first.
            if headroom.is_some_and(|free| free < size) {
                return None;
            }
            crate::gpu_memory::retention_buffer(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("resident simulation checkpoint"),
                    size,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        });
        buffer
    }
    pub(super) fn commit_resident(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor,
        target: u32,
        buffer: wgpu::Buffer,
    ) {
        let size = buffer.size();
        let cache = crate::residency::Cache::new(&crate::gpu_memory::ledger(&self.device));
        let mut dst = 0;
        for (source, offset, bytes) in self.snapshot_segments(&cursor.contact_storage) {
            encoder.copy_buffer_to_buffer(source, offset, &buffer, dst, bytes);
            dst += bytes;
        }
        cache.insert(buffer, size);
        cursor.resident.push_back(ResidentSnapshot {
            tick: target,
            payload: cache,
            arena_rows: cursor.contact_storage.capacities(self),
        });
    }
    /// Ticks between the checkpoints a replay keeps: CHECKPOINT_INTERVAL, or
    /// wider, so that one clip's checkpoints fit the simulation share of the
    /// disk cache. A look anywhere in the clip then replays at most a stride.
    pub(super) fn checkpoint_stride(&self, cursor: &Cursor, target: u32) -> u32 {
        let bytes = self.snapshot_bytes(cursor).max(1);
        let clip = self.simulation.as_ref()
            .and_then(|sim| simulation_tick(sim, vork_time::Request::Frame(self.frames, self.rate)).ok())
            .unwrap_or(0)
            .max(target);
        let affordable = (disk_cache::simulation_checkpoint_budget() / bytes).max(1);
        let stride = u64::from(clip).div_ceil(affordable)
            .next_multiple_of(u64::from(CHECKPOINT_INTERVAL))
            .max(u64::from(CHECKPOINT_INTERVAL));
        u32::try_from(stride).unwrap_or(u32::MAX)
    }
    /// Room for another passing checkpoint. Finished copies report only when
    /// the device is polled, so poll once, without waiting, before refusing.
    pub(super) fn checkpoint_writer_free(&self) -> bool {
        use std::sync::atomic::Ordering;
        if self.checkpoint_writing.load(Ordering::Acquire) < PASSING_CHECKPOINTS {
            return true;
        }
        let _ = self.device.poll(wgpu::PollType::Poll);
        self.checkpoint_writing.load(Ordering::Acquire) < PASSING_CHECKPOINTS
    }
    /// Publish a passing checkpoint once the submission holding its copy
    /// completes, off the replay thread; a failed device writes nothing.
    pub(super) fn write_on_submit(&self, encoder: &mut wgpu::CommandEncoder, saved: Checkpoint) {
        use std::sync::atomic::Ordering;
        let (send, receive) = std::sync::mpsc::channel();
        for buffer in &saved.buffers {
            let send = send.clone();
            encoder.map_buffer_on_submit(buffer, wgpu::MapMode::Read, .., move |result| {
                let _ = send.send(result.is_ok());
            });
        }
        drop(send);
        let count = saved.buffers.len();
        let writing = self.checkpoint_writing.clone();
        let errors = self.errors.clone();
        writing.fetch_add(1, Ordering::AcqRel);
        let spawned = std::thread::Builder::new().name("vork-checkpoint".into()).spawn(move || {
            // Every callback reports, or all senders drop with the encoder.
            let mapped = receive.iter().take(count).filter(|&ok| ok).count() == count;
            if mapped && errors.check().is_ok() {
                saved.publish();
            } else {
                drop(saved);
            }
            writing.fetch_sub(1, Ordering::AcqRel);
        });
        if spawned.is_err() {
            self.checkpoint_writing.fetch_sub(1, Ordering::AcqRel);
        }
    }
    pub(super) fn reserve_snapshot(&self, cursor: &Cursor, tick: u32) -> Option<Checkpoint> {
        if self.gpu_only_checkpoints {
            return None;
        }
        let path = self.checkpoint_path(tick)?;
        // Host-visible staging shares system memory on discrete GPUs. Only
        // combine native heap telemetry when the device budget is unambiguous.
        let free = crate::subdivision::host_headroom().into_iter()
            .chain(crate::residency::available(&self.device)).min();
        self.reserve_snapshot_pages(cursor, tick, path, free)
    }

    pub(super) fn reserve_snapshot_pages(
        &self, cursor: &Cursor, tick: u32, path: PathBuf, free: Option<u64>,
    ) -> Option<Checkpoint> {
        let size = self.snapshot_bytes(cursor);
        let acquire = || StagingReservation::acquire(&self.checkpoint_staging, size, free);
        let staging = acquire().or_else(|| {
            // One passing copy can own the whole budget even below the writer limit.
            if self.checkpoint_writing.load(Ordering::Acquire) == 0 {
                return None;
            }
            let _ = self.device.poll(wgpu::PollType::Poll);
            acquire()
        })?;
        let layout = self.snapshot_prefix(tick, &cursor.contact_storage)?;
        let segments: Vec<_> = self.snapshot_segments(&cursor.contact_storage).collect();
        let buffers = crate::gpu_memory::optional_pages(
            segments.len(),
            |index| {
                let count = segments[index].2;
                crate::gpu_memory::retention_buffer(
                    &self.device,
                    &wgpu::BufferDescriptor {
                        label: Some("simulation checkpoint staging"),
                        size: count,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    },
                )
            },
            |_, _| {},
        )?;
        Some(Checkpoint {
            buffers,
            path,
            layout,
            _staging: staging,
        })
    }
    pub(super) fn copy_snapshot(
        &self,
        cursor: &Cursor,
        encoder: &mut wgpu::CommandEncoder,
        saved: &Checkpoint,
    ) {
        for ((source, offset, size), dest) in self
            .snapshot_segments(&cursor.contact_storage)
            .zip(&saved.buffers)
        {
            encoder.copy_buffer_to_buffer(source, offset, dest, 0, size);
        }
    }
}
