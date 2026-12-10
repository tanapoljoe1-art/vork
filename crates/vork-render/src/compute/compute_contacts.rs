//! Storage declared by simulation repeats. Count passes reserve rows in place,
//! and overflow from other producers uses a transactional tick retry.
use super::*;
use crate::buffers_storage_planner::{self as planner, Column, Pass};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Extent {
    pub rows: u32,
    seed: u32,
}
impl Extent {
    fn identity() -> Self {
        Self { rows: 1, seed: 1 }
    }
    pub fn length(self, seed_length: u64) -> Option<u64> {
        if !seed_length.is_multiple_of(u64::from(self.seed)) {
            return None;
        }
        (seed_length / u64::from(self.seed)).checked_mul(u64::from(self.rows))
    }
}
pub(super) type Extents = BTreeMap<usize, Extent>;

pub(super) struct Arena {
    columns: Vec<(usize, u64, u64)>,
    classes: BTreeMap<(bool, bool), Vec<usize>>,
    limit: u64,
    pub required: (wgpu::Buffer, u64),
    pub(super) name: String,
    initial_rows: u32,
    max_rows: u32,
}
impl Arena {
    pub fn new(
        spec: &v2::GrowableBuffers,
        buffers: &ProgramBuffers,
        limit: u64,
        scene: &v2::Scene,
        floats: bool,
    ) -> Result<Self> {
        let word = |name: &str| -> Result<_> {
            let binding = buffers
                .bindings
                .get(name)
                .context("missing contact control buffer")?;
            let span = binding
                .spans
                .first()
                .context("empty contact control buffer")?;
            Ok((
                buffers.storage[span.page as usize].clone(),
                u64::from(span.offset) * 4,
            ))
        };
        let mut columns = Vec::new();
        let mut classes = BTreeMap::<_, Vec<_>>::new();
        let separate_state = scene.frame_reads_simulation();
        for name in &spec.buffers {
            let binding = buffers
                .bindings
                .get(name)
                .context("missing contact column")?;
            for span in &binding.spans {
                let class = (
                    separate_state && scene.is_simulation_state(name),
                    floats && scene.buffers[name].element_type == v2::BufferType::F32,
                );
                classes.entry(class).or_default().push(columns.len());
                columns.push((
                    span.page as usize,
                    u64::from(span.offset) * 4,
                    u64::from(span.count) * u64::from(binding.width) * 4,
                ));
            }
        }
        let initial_rows = spec
            .buffers
            .iter()
            .map(|name| buffers.bindings[name].count)
            .min()
            .filter(|rows| *rows > 0)
            .context("empty grow buffers")?;
        let largest_column = columns
            .iter()
            .map(|column| column.2)
            .max()
            .context("empty grow buffers")?;
        // The binding table addresses words with u32 offsets and lengths.
        let limit = limit.min(u64::from(u32::MAX) * 4);
        Ok(Self {
            columns,
            initial_rows,
            classes,
            limit,
            max_rows: (limit / (largest_column / u64::from(initial_rows))).min(u64::from(u32::MAX))
                as u32,
            name: spec.count.clone(),
            required: word(&spec.count)?,
        })
    }
    pub fn seed_rows(&self) -> u32 {
        self.initial_rows
    }
    pub fn used_classes(&self, pages: &BTreeSet<u32>) -> usize {
        self.classes
            .values()
            .filter(|indices| {
                indices
                    .iter()
                    .any(|&i| pages.contains(&(self.columns[i].0 as u32)))
            })
            .count()
    }
    pub fn pages(&self) -> impl Iterator<Item = usize> + '_ {
        self.columns.iter().map(|r| r.0)
    }
}

struct Placement {
    columns: BTreeMap<(usize, u64), (usize, u64)>,
    // Physical page size and whether it needs a previous-state buffer.
    lengths: BTreeMap<usize, (u64, bool)>,
    dispatches: Vec<(usize, DispatchPlacement)>,
}

impl Placement {
    fn reserve<T>(
        compute: &Compute,
        extents: &Extents,
        original: &Generation,
        alternatives: bool,
        mut admit: impl FnMut(Self) -> Result<T>,
    ) -> Result<T> {
        let empty = || Self {
            columns: BTreeMap::new(),
            lengths: BTreeMap::new(),
            dispatches: Vec::new(),
        };
        if extents.is_empty() {
            return admit(empty());
        }
        let history: BTreeSet<_> = compute
            .previous_state
            .ranges
            .iter()
            .map(|&(_, page, offset, _)| (page, offset))
            .collect();
        let build_columns = |split_history: bool| -> Result<(Vec<(usize, u64)>, Vec<Column>, BTreeMap<(usize, u64), usize>, usize, u64)> {
            let mut keys = Vec::new();
            let mut columns = Vec::new();
            let mut indices = BTreeMap::new();
            let mut classes = BTreeMap::new();
            let mut limit = u64::MAX;
            for arena in &compute.arenas {
                let Some(&extent) = extents.get(&arena.columns[0].0) else {
                    continue;
                };
                limit = limit.min(arena.limit);
                for (kind, members) in &arena.classes {
                    for &member in members {
                        let (page, offset, bytes) = arena.columns[member];
                        let has_history = split_history && history.contains(&(page, offset));
                        let next = classes.len();
                        let class = *classes.entry((*kind, has_history)).or_insert(next);
                        let size = extent
                            .length(bytes)
                            .context("simulation column size overflow")?;
                        indices.insert((page, offset), columns.len());
                        keys.push((page, offset));
                        columns.push(Column {
                            class,
                            size,
                            alignment: 4,
                            current: Vec::new(),
                            previous: Vec::new(),
                        });
                    }
                }
            }
            Ok((keys, columns, indices, classes.len(), limit))
        };
        let mut split_history = !history.is_empty();
        let (mut keys, mut columns, mut indices, mut class_count, mut limit) =
            build_columns(split_history)?;
        let attach_passes = |columns: &mut [Column], indices: &BTreeMap<(usize, u64), usize>| {
            let mut passes = Vec::new();
            let mut names = Vec::new();
            for dispatch in &compute.dispatches {
                let Some(recipe) = &dispatch.rebind else {
                    continue;
                };
                let mut fixed_current = BTreeSet::new();
                let mut fixed_previous = BTreeSet::new();
                for (i, (binding, _, _)) in recipe.columns.iter().enumerate() {
                    for span in &binding.spans {
                        let previous = recipe.reads_previous(i, span.page);
                        if let Some(&index) =
                            indices.get(&(span.page as usize, u64::from(span.offset) * 4))
                        {
                            columns[index].current.push(passes.len());
                            if previous {
                                columns[index].previous.push(passes.len());
                            }
                        } else {
                            fixed_current.insert(span.page);
                            if previous {
                                fixed_previous.insert(span.page);
                            }
                        }
                    }
                }
                let fixed = fixed_current.len()
                    + fixed_previous.len()
                    + recipe.fixed.iter().filter(|(_, ty)| ty.is_some()).count()
                    + query_storage_bindings(&recipe.program);
                names.push(&dispatch.name);
                passes.push(Pass {
                    fixed,
                    slots: recipe.limit,
                });
            }
            (passes, names)
        };
        let (mut passes, mut names) = attach_passes(&mut columns, &indices);
        let make_retained = |columns: &[Column], indices: &BTreeMap<(usize, u64), usize>| {
            if alternatives && !original.columns.is_empty() {
                let mut prior = BTreeMap::<usize, Vec<(usize, u64)>>::new();
                let mut changed = BTreeSet::new();
                for (&key, &(page, offset)) in &original.columns {
                    if let Some(&i) = indices.get(&key)
                        && original.pages.get(&key.0) == extents.get(&key.0)
                    {
                        prior.entry(page - compute.pages.len()).or_default().push((i, offset));
                    } else {
                        changed.insert(page - compute.pages.len());
                    }
                }
                prior.retain(|page, _| !changed.contains(page));
                Some(planner::RetainedPages::new(columns, prior))
            } else {
                None
            }
        };
        #[cfg(test)]
        if !alternatives && EXHAUST_PREFERRED_PLANNING.get() {
            return Err(PlanningExhausted { columns: columns.len() }.into());
        }
        let mut try_place = |keys: &[(usize, u64)], columns: &[Column], passes: &[Pass], retained: Option<planner::RetainedPages>, limit: u64| {
            let build = |placements: &[(usize, u64)]| -> Result<Self> {
                let matched;
                let placements = if let Some(retained) = &retained {
                    matched = retained.bind(placements);
                    matched.as_slice()
                } else { placements };
                let mut layout = empty();
                for ((key, column), (slot, offset)) in keys
                    .iter()
                    .copied()
                    .zip(columns)
                    .zip(placements.iter().copied())
                {
                    let physical = compute.pages.len() + slot;
                    layout.columns.insert(key, (physical, offset));
                    let (length, previous) = layout.lengths.entry(physical).or_default();
                    *length = (*length).max(offset + column.size);
                    *previous |= history.contains(&key);
                }
                for (index, dispatch) in compute.dispatches.iter().enumerate() {
                    if let Some(recipe) = &dispatch.rebind {
                        let plan = recipe.addresses(compute, &layout, extents);
                        layout.dispatches.push((index, plan));
                    }
                }
                Ok(layout)
            };
            planner::place_with_reservation(
                columns,
                passes,
                limit,
                planner::MAX_STORAGE_PLAN_BACKTRACK_ATTEMPTS,
                |placements| {
                    let result = build(placements).and_then(&mut admit);
                    if alternatives
                        && let Err(error) = &result
                        && let Some(verdict) = AllocationRefused::verdict(error, &compute.device)
                    {
                        return Err(verdict);
                    }
                    Ok(result)
                },
            )
        };
        let retained = make_retained(&columns, &indices);
        let placed = match try_place(&keys, &columns, &passes, retained, limit) {
            Err(planner::Failure::Slots { .. }) if split_history => {
                // Tight storage-binding budgets can fall back to sharing pages
                // between history and non-history columns.
                split_history = false;
                let rebuilt = build_columns(false)?;
                keys = rebuilt.0;
                columns = rebuilt.1;
                indices = rebuilt.2;
                class_count = rebuilt.3;
                limit = rebuilt.4;
                let rebuilt_passes = attach_passes(&mut columns, &indices);
                passes = rebuilt_passes.0;
                names = rebuilt_passes.1;
                let retained = make_retained(&columns, &indices);
                try_place(&keys, &columns, &passes, retained, limit)
            }
            other => other,
        };
        let _ = split_history;
        placed
        .map(|(_, result)| result)
        .map_err(|failure| match failure {
            planner::Failure::Slots {
                pass,
                requested,
                limit: slots,
            } => {
                let bytes = columns
                    .iter()
                    .filter(|column| column.current.contains(&pass))
                    .map(|column| column.size)
                    .sum();
                grow_stage_error(names[pass], requested, slots, bytes, limit, class_count)
            }
            planner::Failure::Reservation { role, requested } => AllocationRefused {
                role,
                size: requested,
            }
            .into(),
            planner::Failure::Page {
                column,
                requested,
                limit,
            } => crate::gpu_memory::device_limit(
                format_args!("simulation column {column}"),
                format_args!("{requested} bytes"),
                format_args!("{limit} bytes per page"),
                "reduce buffer sizes or use a device with a larger storage binding limit",
            )
            .into(),
            planner::Failure::PlanningBudget => PlanningExhausted { columns: columns.len() }.into(),
            other => anyhow::anyhow!("simulation storage placement: {other:?}"),
        })?
    }
}

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Init,
    Tick(u32),
    Restore,
}
impl Operation {
    fn writes(self, compute: &Compute) -> &[(usize, u64, u64)] {
        match self {
            Self::Init => &compute.init_ranges,
            Self::Tick(_) => &compute.transaction_ranges,
            Self::Restore => &[],
        }
    }
    fn tick(self) -> u32 {
        if let Self::Tick(tick) = self { tick } else { 0 }
    }
}

#[derive(Clone, Copy)]
enum Role {
    Current(usize),
    History(usize),
    Undo(usize, bool),
    Clock,
    Demand,
}
impl Role {
    fn label(self) -> &'static str {
        match self {
            Self::Current(_) => "grown simulation columns",
            Self::History(_) => "previous simulation columns",
            Self::Undo(_, false) => "uncommitted simulation tick",
            Self::Undo(_, true) => "uncommitted simulation history",
            Self::Clock => "uncommitted simulation clock",
            Self::Demand => "simulation growth demand",
        }
    }
    fn usage(self) -> wgpu::BufferUsages {
        use wgpu::BufferUsages as U;
        match self {
            Self::Current(_) | Self::History(_) => U::STORAGE | U::COPY_SRC | U::COPY_DST,
            Self::Undo(..) | Self::Clock => U::COPY_SRC | U::COPY_DST,
            Self::Demand => U::COPY_DST | U::MAP_READ,
        }
    }
}

// Only the committed generation captures into its undo workspace. Successive
// layouts may therefore retain complete backup pages even when every column
// moves. The short final page is the only one growth needs to replace.
fn undo_page_bytes(compute: &Compute) -> u64 {
    (constants::SCENE_BUFFER_PAGE_BYTES as u64).min(compute.device.limits().max_buffer_size) & !3
}

struct BufferSlot {
    role: Role,
    bytes: u64,
    retained: Option<wgpu::Buffer>,
}

struct Manifest {
    operation: Operation,
    slots: Vec<BufferSlot>,
    dispatches: Vec<(usize, DispatchPlacement)>,
    retained_bytes: u64,
    host_undo: bool,
}

impl Manifest {
    fn new(
        operation: Operation,
        compute: &Compute,
        original: &Generation,
        dispatches: Vec<(usize, DispatchPlacement)>,
    ) -> Result<Self> {
        let mut handles = std::collections::HashSet::new();
        let mut retained_bytes = 0u64;
        for buffer in compute
            .pages
            .iter()
            .chain(&compute.initial)
            .chain(&compute.previous)
            .chain(compute.previous_state.pages.values())
            .chain(original.buffers.values())
            .chain(original.previous.values())
            .chain(original.backup.values())
            .chain(original.clock_backup.iter())
            .chain(original.readback.iter())
            .chain(original.record_tables.iter())
        {
            if handles.insert(buffer) {
                retained_bytes = retained_bytes
                    .checked_add(buffer.size())
                    .context("retained storage size overflow")?;
            }
        }
        Ok(Self {
            operation,
            slots: Vec::new(),
            dispatches,
            retained_bytes,
            host_undo: original.backup.values().any(|buffer| buffer.usage().contains(wgpu::BufferUsages::MAP_READ)),
        })
    }

    fn slot(&mut self, role: Role, bytes: u64, retained: Option<&wgpu::Buffer>) {
        self.slots.push(BufferSlot {
            role,
            bytes,
            retained: retained.filter(|b| b.size() == bytes).cloned(),
        });
    }

    fn workspaces(
        &mut self,
        compute: &Compute,
        layout: &Generation,
        original: &Generation,
    ) -> Result<()> {
        if matches!(self.operation, Operation::Restore) {
            return Ok(());
        }
        self.slot(Role::Clock, 16, original.clock_backup.as_ref());
        let mut sizes = [0u64; 2];
        for (history, (page, _, bytes)) in
            write_ranges(compute, self.operation.writes(compute))
        {
            let size = layout
                .pages
                .get(&page)
                .copied()
                .unwrap_or_else(Extent::identity)
                .length(bytes)
                .context("undo range exceeds addressable extent")?;
            let total = &mut sizes[usize::from(history)];
            *total = total.checked_add(size).context("undo size overflow")?;
        }
        let page_bytes = undo_page_bytes(compute);
        for (history, total) in sizes.into_iter().enumerate() {
            for (index, start) in (0..total).step_by(usize::try_from(page_bytes)?).enumerate() {
                let key = (index, history != 0);
                self.slot(Role::Undo(key.0, key.1), page_bytes.min(total - start), original.backup.get(&key));
            }
        }
        if !compute.arenas.is_empty() {
            self.slot(
                Role::Demand,
                compute.arenas.len() as u64 * 4,
                original.readback.as_ref(),
            );
        }
        Ok(())
    }

    fn reserve(mut self, compute: &Compute, destination: &mut Generation) -> Result<()> {
        let table_bytes = self
            .dispatches
            .iter()
            .try_fold(0u64, |n, (i, _)| {
                let dispatch = &compute.dispatches[*i];
                let bytes = dispatch.rebind.as_ref()?.program.layout.len() as u64 * 16;
                let views = 1 + u64::from(
                    matches!(self.operation, Operation::Init)
                        && compute
                            .simulation
                            .as_ref()
                            .is_some_and(|sim| sim.init.contains(&dispatch.name)),
                );
                n.checked_add(bytes.checked_mul(views)?)
            })
            .context("simulation binding table size overflow")?;
        let retained = self
            .retained_bytes
            .checked_add(table_bytes)
            .context("simulation table size overflow")?;
        let mut peak = self
            .slots
            .iter()
            .filter(|slot| slot.retained.is_none())
            .try_fold(retained, |total, slot| total.checked_add(slot.bytes))
            .context("simulation reservation size overflow")?;
        let new_bytes = peak - self.retained_bytes;
        let undo = |role| matches!(role, Role::Undo(..));
        // Preserve room for a second live layout while growing. An undo image
        // is only a copy source/destination, so a discrete GPU can keep it in
        // host-visible memory when both solver layouts would crowd the heap.
        let live_bytes = self.slots.iter()
            .filter(|slot| matches!(slot.role, Role::Current(_) | Role::History(_)))
            .map(|slot| slot.bytes).sum::<u64>();
        let host_undo = compute.device.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
            && wgpu::hal::worker_memory::limit().is_none()
            && (self.host_undo || crate::residency::gpu_headroom(&compute.device)
                    .is_some_and(|room| room < new_bytes.saturating_add(live_bytes)));
        let mut device_bytes = new_bytes;
        if host_undo {
            for slot in self.slots.iter_mut().filter(|slot| undo(slot.role)) {
                match &slot.retained {
                    None => device_bytes -= slot.bytes,
                    // The committed generation still owns its original image.
                    Some(buffer) if !buffer.usage().contains(wgpu::BufferUsages::MAP_READ) => {
                        peak = peak.checked_add(slot.bytes).context("simulation reservation size overflow")?;
                        slot.retained = None;
                    }
                    Some(_) => {}
                }
            }
        }
        admit_simulation_memory(&compute.device, device_bytes,
            "simulation transaction", "reserve complete allocation manifest")?;
        for slot in self.slots {
            let handle = match slot.retained {
                Some(buffer) => buffer,
                None => allocate(
                    &compute.device,
                    slot.role.label(),
                    slot.bytes,
                    slot.role.usage() | if host_undo && undo(slot.role) {
                        wgpu::BufferUsages::MAP_READ
                    } else { wgpu::BufferUsages::empty() },
                )
                .with_context(|| format!("simulation manifest peak {peak} buffer bytes"))?,
            };
            match slot.role {
                Role::Current(p) => {
                    destination.buffers.insert(p, handle);
                }
                Role::History(p) => {
                    destination.previous.insert(p, handle);
                }
                Role::Undo(p, h) => {
                    destination.backup.insert((p, h), handle);
                }
                Role::Clock => destination.clock_backup = Some(handle),
                Role::Demand => destination.readback = Some(handle),
            }
        }
        destination.reserve_bindings(compute, self.dispatches, self.operation)
    }
}

fn write_ranges<'a>(
    compute: &'a Compute,
    ranges: &'a [(usize, u64, u64)],
) -> impl Iterator<Item = (bool, (usize, u64, u64))> + 'a {
    ranges.iter().copied().map(|range| (false, range)).chain(
        compute
            .previous_state
            .ranges
            .iter()
            .filter(|(schedule, ..)| *schedule == ComputeSchedule::Simulation)
            .map(|&(_, p, o, n)| (true, (p, o, n))),
    )
}

struct UndoCopy {
    live: wgpu::Buffer,
    saved: wgpu::Buffer,
    offset: u64,
    packed: u64,
    size: u64,
}

#[derive(Default)]
pub(super) struct Generation {
    /// The replay plan uses this generation’s bound tiles and the simulation’s fixed pass order.
    pub(super) tick_schedule: std::sync::OnceLock<std::sync::Arc<Vec<Vec<super::DispatchRun>>>>,
    pub(super) demands_fit: bool,
    pub pages: Extents,
    columns: BTreeMap<(usize, u64), (usize, u64)>,
    buffers: BTreeMap<usize, wgpu::Buffer>,
    pub pipelines: BTreeMap<usize, wgpu::ComputePipeline>,
    pub tiles: BTreeMap<usize, Vec<(wgpu::BindGroup, [u32; 3])>>,
    init_tiles: BTreeMap<usize, Vec<(wgpu::BindGroup, [u32; 3])>>,
    backup: BTreeMap<(usize, bool), wgpu::Buffer>,
    clock_backup: Option<wgpu::Buffer>,
    undo_copies: Vec<UndoCopy>,
    previous: BTreeMap<usize, wgpu::Buffer>,
    record_tables: Vec<wgpu::Buffer>,
    readback: Option<wgpu::Buffer>,
}
impl Generation {
    pub fn range<'a>(
        &'a self,
        pages: &'a [wgpu::Buffer],
        (page, offset, size): (usize, u64, u64),
    ) -> (&'a wgpu::Buffer, u64, u64) {
        match self.pages.get(&page) {
            Some(&extent) => {
                let &(physical, start) = &self.columns[&(page, offset)];
                (
                    &self.buffers[&physical],
                    start,
                    extent.length(size).expect("admitted extent"),
                )
            }
            None => (&pages[page], offset, size),
        }
    }
    pub fn history_range<'a>(
        &'a self,
        compute: &'a Compute,
        (page, offset, size): (usize, u64, u64),
    ) -> (&'a wgpu::Buffer, u64, u64) {
        if let Some(&(physical, start)) = self.columns.get(&(page, offset)) {
            (
                &self.previous[&physical],
                start,
                self.pages[&page].length(size).expect("admitted extent"),
            )
        } else {
            (&compute.previous_state.pages[&page], offset, size)
        }
    }

    // Resolve immutable handles and coalesce adjacent writes once per admitted
    // workspace. Every tick and rollback then encode the same copy commands.
    fn plan_undo_copies(&self, compute: &Compute, operation: Operation) -> Vec<UndoCopy> {
        let mut copies: Vec<UndoCopy> = Vec::new();
        let mut cursors = [0u64; 2];
        let page_bytes = undo_page_bytes(compute);
        for (history, range) in write_ranges(compute, operation.writes(compute)) {
            let (live, mut offset, mut remaining) = if history {
                self.history_range(compute, range)
            } else {
                self.range(&compute.pages, range)
            };
            let cursor = &mut cursors[usize::from(history)];
            while remaining > 0 {
                let index = (*cursor / page_bytes) as usize;
                let packed = *cursor % page_bytes;
                let saved = &self.backup[&(index, history)];
                let size = remaining.min(saved.size() - packed);
                if let Some(last) = copies.last_mut()
                    && last.live == *live && last.saved == *saved
                    && last.offset + last.size == offset && last.packed + last.size == packed
                {
                    last.size += size;
                } else {
                    copies.push(UndoCopy { live: live.clone(), saved: saved.clone(), offset, packed, size });
                }
                remaining -= size;
                offset += size;
                *cursor += size;
            }
        }
        copies
    }

    fn capture_undo(
        &mut self,
        compute: &Compute,
        encoder: &mut wgpu::CommandEncoder,
        operation: Operation,
    ) -> Result<()> {
        if (self.readback.is_none() && !compute.arenas.is_empty()) || self.clock_backup.is_none() {
            let mut manifest = Manifest::new(operation, compute, self, Vec::new())?;
            manifest.workspaces(compute, self, self)?;
            // Keep the committed workspace intact if a later role is refused.
            let mut reserved = Generation::default();
            manifest.reserve(compute, &mut reserved)?;
            self.clock_backup = reserved.clock_backup;
            self.backup = reserved.backup;
            self.readback = reserved.readback;
            self.undo_copies = self.plan_undo_copies(compute, operation);
        }
        encoder.copy_buffer_to_buffer(&compute.tick, 0, self.clock_backup.as_ref().unwrap(), 0, 16);
        for copy in &self.undo_copies {
            encoder.copy_buffer_to_buffer(&copy.live, copy.offset, &copy.saved, copy.packed, copy.size);
        }
        Ok(())
    }
    pub fn swap_init_bindings(&mut self) {
        for (index, tiles) in &mut self.init_tiles {
            std::mem::swap(self.tiles.get_mut(index).unwrap(), tiles);
        }
    }

    pub fn release_init_undo(&mut self) {
        self.undo_copies.clear();
        self.backup.clear();
        self.clock_backup = None;
    }

    pub fn capture_previous(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        compute: &Compute,
        schedule: ComputeSchedule,
    ) {
        for &(role, page, offset, bytes) in &compute.previous_state.ranges {
            if role == schedule {
                let range = (page, offset, bytes);
                let (src, from, size) = self.range(&compute.pages, range);
                let (dst, to, _) = self.history_range(compute, range);
                encoder.copy_buffer_to_buffer(src, from, dst, to, size);
            }
        }
    }

    // Geometry, placement and surface readers retain the originally declared
    // dimensions. Keep that prefix in their stable bindings after relocation.
    pub fn publish(&self, encoder: &mut wgpu::CommandEncoder, compute: &Compute) {
        for &(page, offset, bytes) in &compute.published_contact_ranges {
            if self.pages.contains_key(&page) {
                let (buffer, from, _) = self.range(&compute.pages, (page, offset, bytes));
                encoder.copy_buffer_to_buffer(buffer, from, &compute.pages[page], offset, bytes);
            }
        }
    }
    pub fn capacity(&self, a: &Arena) -> u32 {
        self.pages
            .get(&a.columns[0].0)
            .map_or(a.initial_rows, |extent| extent.rows)
    }
    pub fn requests(
        &mut self,
        compute: &Compute,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<Vec<(usize, u32)>> {
        let indices: Vec<_> = (0..compute.arenas.len()).collect();
        let overflow = self.read_requests(compute, encoder, &indices)?;
        self.demands_fit = overflow.is_empty();
        Ok(overflow)
    }

    fn read_requests(&mut self, compute: &Compute, encoder: &mut wgpu::CommandEncoder,
        indices: &[usize]) -> Result<Vec<(usize, u32)>> {
        if indices.is_empty() { return Ok(Vec::new()); }
        let bytes = indices.len() as u64 * 4;
        let readback = self
            .readback
            .as_ref()
            .context("growth demand readback missing from tick reservation")?;
        for (i, &index) in indices.iter().enumerate() {
            let arena = &compute.arenas[index];
            encoder.copy_buffer_to_buffer(
                &arena.required.0,
                arena.required.1,
                readback,
                4 * i as u64,
                4,
            );
        }
        let (tx, rx) = std::sync::mpsc::channel();
        encoder.map_buffer_on_submit(readback, wgpu::MapMode::Read, ..bytes, move |v| {
            let _ = tx.send(v);
        });
        let next = compute.device.create_command_encoder(&Default::default());
        let serial = crate::command_finish::Segments::submit(
            &compute.queue,
            std::mem::replace(encoder, next),
        );
        crate::gpu_memory::wait(
            &compute.device,
            &compute.queue,
            &compute.errors,
            Some(serial),
        )?;
        rx.recv()??;
        let words = readback.get_mapped_range(..bytes);
        let needs = bytemuck::cast_slice::<u8, u32>(&words).to_vec();
        drop(words);
        readback.unmap();
        #[cfg(test)]
        DEMAND_READS.set(DEMAND_READS.get() + 1);
        Ok(indices.iter().copied().zip(needs).filter(|&(i, rows)| rows > self.capacity(&compute.arenas[i])).collect())
    }

    pub(super) fn check_demands(&mut self, compute: &Compute, needs: &[u32]) -> Vec<(usize, u32)> {
        debug_assert_eq!(needs.len(), compute.arenas.len());
        #[cfg(test)]
        DEMAND_READS.set(DEMAND_READS.get() + 1);
        let overflow: Vec<_> = needs.iter().copied().enumerate()
            .filter(|&(i, rows)| rows > self.capacity(&compute.arenas[i]))
            .collect();
        self.demands_fit = overflow.is_empty();
        overflow
    }
    pub fn capacities(&self, compute: &Compute) -> Vec<u32> {
        compute
            .arenas
            .iter()
            .map(|arena| self.capacity(arena))
            .collect()
    }

    pub fn extents(compute: &Compute, capacities: &[u32]) -> Result<Extents> {
        ensure!(
            capacities.len() == compute.arenas.len(),
            "invalid simulation growth layout"
        );
        let mut pages = Extents::new();
        for (arena, &rows) in compute.arenas.iter().zip(capacities) {
            ensure!(
                (arena.initial_rows..=arena.max_rows).contains(&rows),
                "invalid capacity for {}",
                arena.name
            );
            if rows > arena.initial_rows {
                pages.extend(arena.pages().map(|p| {
                    (
                        p,
                        Extent {
                            rows,
                            seed: arena.initial_rows,
                        },
                    )
                }));
            }
        }
        Ok(pages)
    }

    pub fn reserve_restore<T>(
        &self,
        compute: &Compute,
        extents: &Extents,
        mut transfers: impl FnMut(&Self) -> Result<T>,
    ) -> Result<(Option<Self>, T)> {
        if &self.pages == extents {
            return Ok((None, transfers(self)?));
        }
        Placement::reserve(compute, extents, self, true, |layout| {
            let destination = self.admit_placement(compute, extents, layout, Operation::Restore)?;
            let workspace = transfers(&destination)?;
            Ok((Some(destination), workspace))
        })
    }

    fn admit_placement(
        &self,
        compute: &Compute,
        extents: &Extents,
        layout: Placement,
        operation: Operation,
    ) -> Result<Self> {
        let changed: BTreeSet<_> = layout
            .columns
            .iter()
            .filter(|&(&(seed, offset), placement)| {
                self.pages.get(&seed) != extents.get(&seed)
                    || self.columns.get(&(seed, offset)) != Some(placement)
            })
            .map(|(_, &(physical, _))| physical)
            .collect();
        let mut result = Self {
            pages: extents.clone(),
            columns: layout.columns,
            readback: self.readback.clone(),
            ..Default::default()
        };
        let mut manifest = Manifest::new(operation, compute, self, layout.dispatches)?;
        for (physical, (bytes, history)) in layout.lengths {
            let reusable = !changed.contains(&physical);
            manifest.slot(
                Role::Current(physical),
                bytes,
                self.buffers.get(&physical).filter(|_| reusable),
            );
            if history {
                manifest.slot(
                    Role::History(physical),
                    bytes,
                    self.previous.get(&physical).filter(|_| reusable),
                );
            }
        }
        manifest.workspaces(compute, &result, self)?;
        manifest.reserve(compute, &mut result)?;
        if !matches!(operation, Operation::Restore) {
            result.undo_copies = result.plan_undo_copies(compute, operation);
        }
        Ok(result)
    }

    fn reserve_bindings(
        &mut self,
        compute: &Compute,
        dispatches: Vec<(usize, DispatchPlacement)>,
        operation: Operation,
    ) -> Result<()> {
        for (index, plan) in dispatches {
            let dispatch = &compute.dispatches[index];
            let recipe = dispatch.rebind.as_ref().unwrap();
            if matches!(operation, Operation::Init)
                && compute
                    .simulation
                    .as_ref()
                    .is_some_and(|sim| sim.init.contains(&dispatch.name))
            {
                let (_, tiles, table) =
                    recipe.materialize(compute, dispatch, &self, plan.clone(), true)?;
                self.init_tiles.insert(index, tiles);
                self.record_tables.push(table);
            }
            let (pipeline, tiles, table) =
                recipe.materialize(compute, dispatch, &self, plan, false)?;
            self.tiles.insert(index, tiles);
            self.pipelines.insert(index, pipeline);
            self.record_tables.push(table);
        }
        Ok(())
    }

    fn reserve_growth(
        &self,
        compute: &Compute,
        operation: Operation,
        needs: &[(usize, u32)],
        previous_rows: &[u32],
    ) -> Result<Self> {
        let step = operation.tick();
        let mut minimum = self.capacities(compute);
        let mut preferred = minimum.clone();
        for &(index, needed) in needs {
            let arena = &compute.arenas[index];
            let required = needed;
            ensure!(
                required <= arena.max_rows,
                "tick {step}: {} requires {needed} rows ({} bytes in its largest column), exceeding the device storage binding limit of {} bytes and {} addressable rows",
                arena.name,
                u128::from(required)
                    * u128::from(
                        arena.columns.iter().map(|c| c.2).max().unwrap()
                            / u64::from(arena.initial_rows)
                    ),
                arena.limit,
                arena.max_rows
            );
            preferred[index] = if required > previous_rows[index] {
                // Both generations must fit during relocation. A large reserve
                // can repeatedly fail admission and force exact-sized replays.
                let rows = previous_rows[index];
                required.max(rows.saturating_add(rows.div_ceil(8)).min(arena.max_rows))
            } else {
                previous_rows[index]
            };
            minimum[index] = required;
        }
        let allocate = |scales: &[u32]| -> Result<_> {
            #[cfg(test)]
            let _probe = PreferredProbe::enter(scales != minimum);
            let pages = Self::extents(compute, scales)?;
            Placement::reserve(compute, &pages, self, scales == minimum, |layout| {
                self.admit_placement(compute, &pages, layout, operation)
            })
        };
        // A failed attempt drops its partial replacement before trying the
        // measured minimum. The live pages still hold the restored tick state.
        // The preferred layout is optional: a search that cannot settle it
        // in its budget says nothing about the exact demand, which gets its
        // own search and reports its own verdict.
        allocate(&preferred).or_else(|error| {
            let capacity_error = error.is::<AllocationRefused>()
                || error.is::<crate::gpu_memory::DeviceLimit>()
                || error.is::<PlanningExhausted>();
            if preferred == minimum
                || !capacity_error
                || crate::gpu_memory::is_lost(&compute.device)
            {
                Err(error)
            } else {
                allocate(&minimum)
            }
        })
    }

    fn restore_undo(
        &self,
        compute: &Compute,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        encoder.copy_buffer_to_buffer(self.clock_backup.as_ref().unwrap(), 0, &compute.tick, 0, 16);
        for copy in &self.undo_copies {
            encoder.copy_buffer_to_buffer(&copy.saved, copy.packed, &copy.live, copy.offset, copy.size);
        }
        // The failed tick was submitted to read its demand. Queue the rollback
        // even if allocating the replacement layout fails.
        let restored = compute.device.create_command_encoder(&Default::default());
        crate::command_finish::Segments::submit(
            &compute.queue,
            std::mem::replace(encoder, restored),
        );
    }

    fn relocate_into(&self, compute: &Compute, encoder: &mut wgpu::CommandEncoder, next: &Self) {
        // A different placement can move columns even in an arena whose
        // scale stayed the same.
        for arena in &compute.arenas {
            for &range in &arena.columns {
                let (src, from, size) = self.range(&compute.pages, range);
                let (dst, to, _) = next.range(&compute.pages, range);
                if src != dst || from != to {
                    #[cfg(test)]
                    RELOCATED_BYTES.set(RELOCATED_BYTES.get() + size);
                    encoder.copy_buffer_to_buffer(src, from, dst, to, size);
                }
            }
        }
        // Submit relocation before making the replacement the live tick state.
        let next_encoder = compute.device.create_command_encoder(&Default::default());
        crate::command_finish::Segments::submit(
            &compute.queue,
            std::mem::replace(encoder, next_encoder),
        );
    }
}

/// Owns the original generation through the receipt boundary, including cuts
/// and successive overflows. Speculative generations can always be discarded.
pub(super) struct Transaction<'a> {
    compute: &'a Compute,
    operation: Operation,
    original: Option<Generation>,
    required: BTreeMap<usize, u32>,
    revisions: Option<(BTreeMap<String, u64>, u64)>,
}

impl<'a> Transaction<'a> {
    pub fn begin_tick(
        compute: &'a Compute,
        cursor: &mut Cursor,
        encoder: &mut wgpu::CommandEncoder,
        tick: u32,
        needs_undo: bool,
    ) -> Result<Self> {
        let operation = Operation::Tick(tick);
        if needs_undo {
            return Self::begin(compute, cursor, encoder, operation);
        }
        Ok(Self { compute, operation, original: None, required: BTreeMap::new(), revisions: None })
    }

    pub fn begin(
        compute: &'a Compute,
        cursor: &mut Cursor,
        encoder: &mut wgpu::CommandEncoder,
        operation: Operation,
    ) -> Result<Self> {
        cursor
            .contact_storage
            .capture_undo(compute, encoder, operation)?;
        let revisions = Some((cursor.publications.clone(), cursor.placement_revision));
        Ok(Self {
            compute,
            operation,
            original: None,
            required: BTreeMap::new(),
            revisions,
        })
    }

    fn restore(&mut self, cursor: &mut Cursor, encoder: &mut wgpu::CommandEncoder) {
        if let Some((sources, placement)) = &self.revisions {
            cursor.publications.clone_from(sources);
            cursor.placement_revision = *placement;
            if let Some(original) = self.original.take() {
                cursor.contact_storage = original;
            }
            cursor.contact_storage.restore_undo(
                self.compute,
                encoder,
            );
        }
    }

    // A numerical retry has restored the committed generation, including its
    // original undo workspace. That image still precedes the whole tick.
    // The new clock can generate different growth demands on the next attempt.
    pub fn restart_subdivided_tick(&mut self) {
        debug_assert!(self.original.is_none() && self.revisions.is_some());
        self.required.clear();
    }

    // A count pass has finished and has not written the contact payload. Keep
    // the tick's original undo image until commit, relocate the live prefix,
    // and run the fill against the new binding table on the same timeline.
    pub fn reserve_counted(&mut self, cursor: &mut Cursor, encoder: &mut wgpu::CommandEncoder,
        arenas: &[usize]) -> Result<bool> {
        let needs = cursor.contact_storage.read_requests(self.compute, encoder, arenas)?;
        if needs.is_empty() { return Ok(false); }
        let current = &cursor.contact_storage;
        let next = current.reserve_growth(self.compute, self.operation, &needs, &current.capacities(self.compute))?;
        // Previous-frame inputs were captured before this pass. A relocation
        // in the middle of a tick must carry them along with live state.
        for &(_, page, offset, bytes) in &self.compute.previous_state.ranges {
            if next.pages.contains_key(&page) {
                let range = (page, offset, bytes);
                let (src, from, size) = current.history_range(self.compute, range);
                let (dst, to, _) = next.history_range(self.compute, range);
                if src != dst || from != to {
                    encoder.copy_buffer_to_buffer(src, from, dst, to, size);
                }
            }
        }
        current.relocate_into(self.compute, encoder, &next);
        let previous = std::mem::replace(&mut cursor.contact_storage, next);
        self.original.get_or_insert(previous);
        self.required.extend(needs);
        Ok(true)
    }

    pub fn attempt<T>(
        &mut self,
        cursor: &mut Cursor,
        encoder: &mut wgpu::CommandEncoder,
        run: impl FnOnce(&mut Self, &mut Cursor, &mut wgpu::CommandEncoder) -> Result<(Vec<(usize, u32)>, T)>,
    ) -> Result<Option<T>> {
        #[cfg(test)]
        let run = |transaction: &mut Self, cursor: &mut Cursor, encoder: &mut wgpu::CommandEncoder| {
            if ASSERT_NO_ATTEMPT_ALLOCATIONS.get() {
                let (result, allocations) = crate::gpu_memory::test_buffer_allocations(|| run(transaction, cursor, encoder));
                assert!(allocations.is_empty(), "device allocations after simulation admission: {allocations:?}");
                result
            } else {
                run(transaction, cursor, encoder)
            }
        };
        let (needs, outputs) = match run(self, cursor, encoder) {
            Ok(result) => result,
            Err(error) => {
                if self.revisions.is_some() {
                    self.restore(cursor, encoder);
                } else {
                    // Keep completed checkpoint copies ordered on the queue.
                    // Only the working generation can contain a partial tick.
                    self.compute.submit(encoder);
                    cursor.simulation = None;
                    cursor.simulation_dirty = true;
                }
                return Err(error);
            }
        };
        if needs.is_empty() {
            if let (Some(original), Some(receipts)) =
                (self.original.take(), crate::warnings::Collector::current())
            {
                for (&index, &required) in &self.required {
                    let arena = &self.compute.arenas[index];
                    receipts.record_simulation_growth(
                        &arena.name,
                        self.operation.tick(),
                        required,
                        original.capacity(arena),
                        cursor.contact_storage.capacity(arena),
                    );
                }
            }
            return Ok(Some(outputs));
        }
        drop(outputs);
        let previous_rows = cursor.contact_storage.capacities(self.compute);
        self.restore(cursor, encoder);
        for (index, rows) in needs {
            let required = self.required.entry(index).or_default();
            ensure!(
                rows > *required,
                "tick {} did not increase demand for {}",
                self.operation.tick(),
                self.compute.arenas[index].name
            );
            *required = rows;
        }
        let needs: Vec<_> = self.required.iter().map(|(&i, &rows)| (i, rows)).collect();
        let next = cursor
            .contact_storage
            .reserve_growth(self.compute, self.operation, &needs, &previous_rows)
            .with_context(|| {
                format!(
                    "cannot grow simulation storage at tick {} ({})",
                    self.operation.tick(),
                    needs
                        .iter()
                        .map(|&(i, n)| format!("{} requires {n} rows", self.compute.arenas[i].name))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
        cursor
            .contact_storage
            .relocate_into(self.compute, encoder, &next);
        self.original = Some(std::mem::replace(&mut cursor.contact_storage, next));
        Ok(None)
    }
}

#[derive(Debug)]
pub(super) struct AllocationRefused {
    role: String,
    size: u64,
}
impl AllocationRefused {
    pub(super) fn verdict(
        error: &anyhow::Error,
        device: &wgpu::Device,
    ) -> Option<planner::Failure> {
        let refused = error.downcast_ref::<Self>()?;
        (!crate::gpu_memory::is_lost(device)).then(|| planner::Failure::Reservation {
            role: refused.role.clone(),
            requested: refused.size,
        })
    }
}
impl std::fmt::Display for AllocationRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cannot allocate {} bytes for {}", self.size, self.role)
    }
}
impl std::error::Error for AllocationRefused {}

/// The placement search spent its backtracking budget without a witness or a proof
/// of infeasibility.
#[derive(Debug)]
pub(super) struct PlanningExhausted {
    pub columns: usize,
}
impl std::fmt::Display for PlanningExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "simulation storage placement of {} columns exhausted its backtracking budget of {} candidate slots; \
            reduce the number of growable buffers or the passes that bind them",
            self.columns, planner::MAX_STORAGE_PLAN_BACKTRACK_ATTEMPTS)
    }
}
impl std::error::Error for PlanningExhausted {}

pub(crate) fn upload(
    device: &wgpu::Device,
    label: &'static str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> Result<wgpu::Buffer> {
    let size = bytes.len() as u64;
    #[cfg(test)]
    check_reservation(label, size)?;
    crate::gpu_memory::optional_buffer_init(device, label, bytes, usage).context(
        AllocationRefused {
            role: label.into(),
            size,
        },
    )
}

pub(super) fn allocate(
    device: &wgpu::Device,
    label: &'static str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> Result<wgpu::Buffer> {
    #[cfg(test)]
    check_reservation(label, size)?;
    crate::gpu_memory::optional_buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        },
    )
    .context(AllocationRefused {
        role: label.into(),
        size,
    })
}

pub(super) struct DispatchBindings {
    program: std::sync::Arc<PreparedProgram>,
    columns: Vec<(AttributeBinding, bool, v2::BufferType)>,
    history: BTreeSet<u32>,
    fixed: Vec<(u32, Option<bool>)>,
    entries: Vec<Vec<(u32, wgpu::Buffer)>>,
    limit: usize,
}
#[derive(Clone)]
struct DispatchPlacement {
    current: BTreeMap<usize, (bool, bool, bool)>,
    previous: BTreeSet<usize>,
    mapped: Vec<Vec<(usize, u32, Extent)>>,
}

impl DispatchBindings {
    fn reads_previous(&self, column: usize, page: u32) -> bool {
        self.history.contains(&page)
            && self
                .program
                .artifact
                .previous_columns
                .contains(&(column as u32))
    }

    pub(super) fn new(
        r: &Renderer,
        prepared: &std::sync::Arc<PreparedProgram>,
        material: &v2::Material,
        source: &v2::Scene,
        attributes: &ProgramBuffers,
        contact_pages: &BTreeSet<usize>,
        types: &[(u32, Option<bool>)],
    ) -> Result<Option<Self>> {
        if !prepared
            .used
            .iter()
            .any(|p| contact_pages.contains(&(*p as usize)))
        {
            return Ok(None);
        }
        let columns = material
            .buffer_inputs()
            .map(|(_, name)| {
                (
                    attributes.bindings[name].clone(),
                    source.compute_binding_writable(&material.program, name),
                    source.buffers[name].element_type,
                )
            })
            .collect();
        let current = 4..4 + prepared.used.len() as u32;
        let fixed = types
            .iter()
            .copied()
            .filter(|(binding, _)| {
                !current.contains(binding)
                    && !prepared.implicit.iter().any(|b| {
                        b.binding == *binding && matches!(b.input, GeometryInput::Previous(_))
                    })
            })
            .collect();
        let history = prepared
            .implicit
            .iter()
            .filter_map(|b| match b.input {
                GeometryInput::Previous(page)
                    if types.iter().any(|(binding, _)| *binding == b.binding) =>
                {
                    Some(page)
                }
                _ => None,
            })
            .collect();
        Ok(Some(Self {
            history,
            program: prepared.clone(),
            columns,
            fixed,
            entries: Vec::new(),
            limit: storage_budget(r, prepared.uniform_layout) as usize,
        }))
    }
    pub(super) fn retain_tile(&mut self, entries: &[wgpu::BindGroupEntry<'_>]) {
        self.entries.push(
            entries
                .iter()
                .filter(|e| self.fixed.iter().any(|(n, _)| *n == e.binding))
                .map(|e| {
                    let wgpu::BindingResource::Buffer(b) = &e.resource else {
                        unreachable!("compute buffer")
                    };
                    (e.binding, b.buffer.clone())
                })
                .collect(),
        );
    }
    fn addresses(
        &self,
        compute: &Compute,
        layout: &Placement,
        extents: &Extents,
    ) -> DispatchPlacement {
        let mut current = BTreeMap::new();
        let mut previous = BTreeSet::new();
        let mut mapped = Vec::new();
        for (i, (column, writable, ty)) in self.columns.iter().enumerate() {
            let mut spans = Vec::new();
            for span in &column.spans {
                let seed = span.page as usize;
                let (page, offset) = layout
                    .columns
                    .get(&(seed, u64::from(span.offset) * 4))
                    .map_or((seed, span.offset), |&(p, bytes)| (p, (bytes / 4) as u32));
                let access = current.entry(page).or_insert((false, false, false));
                let is_atomic = self.program.column_is_atomic(i, *writable, *ty);
                access.0 |= *writable;
                access.1 |= is_atomic;
                access.2 |= is_atomic
                    && *ty == v2::BufferType::F32
                    && compute
                        .device
                        .features()
                        .contains(wgpu::Features::SHADER_FLOAT32_ATOMIC);
                if self.reads_previous(i, span.page) {
                    previous.insert(page);
                }
                spans.push((
                    page,
                    offset,
                    extents.get(&seed).copied().unwrap_or_else(Extent::identity),
                ));
            }
            mapped.push(spans);
        }
        DispatchPlacement {
            current,
            previous,
            mapped,
        }
    }

    fn materialize(
        &self,
        compute: &Compute,
        dispatch: &Dispatch,
        storage: &Generation,
        DispatchPlacement {
            current,
            previous,
            mapped,
        }: DispatchPlacement,
        seed_view: bool,
    ) -> Result<(
        wgpu::ComputePipeline,
        Vec<(wgpu::BindGroup, [u32; 3])>,
        wgpu::Buffer,
    )> {
        let program = &self.program;
        let mut records = program.layout.clone();
        let buffer = |page: usize| {
            storage
                .buffers
                .get(&page)
                .unwrap_or_else(|| &compute.pages[page])
        };
        // Keep the compiled program's numeric inputs, reference and diagnostic
        // bindings fixed. Only the physical page provider changes on a split.
        let mut available = (4u32..).filter(|b| {
            *b != program.input_binding
                && *b != program.input_binding + 1
                && !self.fixed.iter().any(|(n, _)| n == b)
        });
        let mut physical = ComputePages {
            pages: Vec::new(),
            error_binding: program.input_binding + 1,
            float_pages: BTreeSet::new(),
            uniform: program.uniform_layout,
            contiguous: program.contiguous,
        };
        // Integration reads animated pin targets through the
        // predecessor provider even when a different column triggers growth.
        physical.pages.extend(predecessor_pages(&program.implicit).filter(|page| {
            self.fixed.iter().any(|(binding, _)| *binding == page.binding)
        }));
        let mut types = self.fixed.clone();
        let mut slots = BTreeMap::new();
        let mut buffers = Vec::new();
        for (slot, (&page, &(writable, atomic, float))) in current.iter().enumerate() {
            let binding = available.next().unwrap();
            slots.insert(page, slot);
            physical.pages.push(ComputePage {
                binding,
                slot,
                reader: "vork_page_read",
                writable,
                atomic,
            });
            if float {
                physical.float_pages.insert(slot);
            }
            types.push((binding, Some(!writable)));
            buffers.push((binding, buffer(page)));
        }
        for &page in &previous {
            let binding = available.next().unwrap();
            physical.pages.push(ComputePage {
                binding,
                slot: slots[&page],
                reader: "vork_previous_read",
                writable: false,
                atomic: false,
            });
            types.push((binding, Some(true)));
            buffers.push((
                binding,
                storage
                    .previous
                    .get(&page)
                    .unwrap_or_else(|| &compute.previous_state.pages[&page]),
            ));
        }
        for (i, spans) in mapped.iter().enumerate() {
            let record = 2 * i + 1;
            if let &[(page, offset, extent)] = spans.as_slice() {
                let column = &self.columns[i].0;
                let count = u32::try_from(
                    extent
                        .length(u64::from(column.count))
                        .context("invalid row extent")?,
                )?;
                if count != column.count && !seed_view {
                    records[record - 1] = BindingTable::column_record(count, Some([count, 1, 1]));
                }
                records[record] =
                    BindingTable::address_record(offset, slots[&page] as u32, count, column.width)?;
            } else {
                let start = records[record][0] as usize;
                for (j, &(page, _, _)) in spans.iter().enumerate() {
                    records[start + j][3] = slots[&page] as u32;
                }
            }
        }
        let linked = physical.link_wgsl(&program.portable_wgsl, &records[..program.binding_records]);
        let pipeline = if program.artifact.wgsl == linked {
            dispatch.pipeline.clone()
        } else if dispatch.queries {
            #[cfg(test)]
            GROW_PIPELINE_REBUILDS.with(|count| count.set(count.get() + 1));
            let trace = compute.trace.as_ref().unwrap();
            let header = program.native_template.replacen(
                vork_slang::COMPUTE_PAGE_INTERFACE,
                &physical.slang(!trace.metal),
                1,
            );
            trace.pipeline(
                &compute.device,
                &compute.compiler,
                &compute.checkpoint_store,
                program,
                &header,
                &types,
                None, // Rebinding physical pages preserves the installed simulation lineage.
            )?
        } else {
            #[cfg(test)]
            GROW_PIPELINE_REBUILDS.with(|count| count.set(count.get() + 1));
            let mut shader = linked;
            program.add_input_binding(&mut shader)?;
            dispatch_pipeline(
                &compute.device,
                &compute.compiler,
                &shader,
                &dispatch.name,
                &types,
                "vork_entry",
            )
        };
        let bytes = bytemuck::cast_slice(&records);
        let layout = upload(
            &compute.device,
            "resized contact binding layout",
            bytes,
            if program.uniform_layout {
                wgpu::BufferUsages::UNIFORM
            } else {
                wgpu::BufferUsages::STORAGE
            },
        )?;
        let group = pipeline.get_bind_group_layout(u32::from(dispatch.queries));
        #[cfg(test)]
        for _ in self.entries.iter().zip(&dispatch.tiles) {
            check_reservation("resized simulation bind group", 0)?;
        }
        let scope = compute
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let tiles = self
            .entries
            .iter()
            .zip(&dispatch.tiles)
            .map(|(fixed, (_, groups))| {
                let mut entries: Vec<_> = fixed
                    .iter()
                    .map(|(binding, buf)| {
                        entry(
                            *binding,
                            if *binding == 2 { &layout } else { buf }.as_entire_binding(),
                        )
                    })
                    .collect();
                entries.extend(
                    buffers
                        .iter()
                        .map(|(binding, buf)| entry(*binding, buf.as_entire_binding())),
                );
                (
                    compute
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some(&dispatch.name),
                            layout: &group,
                            entries: &entries,
                        }),
                    *groups,
                )
            })
            .collect();
        if let Some(error) = pollster::block_on(scope.pop()) {
            crate::gpu_memory::device_health(&compute.device).observe_source(&error);
            return Err(AllocationRefused {
                role: format!("bind groups for {}", dispatch.name),
                size: 0,
            }
            .into());
        }
        Ok((pipeline, tiles, layout))
    }
}

#[cfg(test)]
include!("../compute_contacts_unit_tests.rs");
