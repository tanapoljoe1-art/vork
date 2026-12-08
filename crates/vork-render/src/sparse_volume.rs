//! Capture every channel under one compute cursor lock. Resolve physical
//! segments only after the requested tick, including growth and restore.
use crate::{
    Renderer,
    compute::{Compute, Cursor},
};
use anyhow::{Context, Result, ensure};
use vork_scene::v2::{BufferType, Geometry, Scene};

pub(crate) struct Channel {
    pub name: String,
    pub words: Vec<u32>,
    pub range: (f32, f32),
    // Only live scalar channels use the encoder's contiguous float leaf layout.
    pub live_scalar_dims: Option<[u32; 3]>,
    pub emission_ranges: std::sync::OnceLock<Vec<u32>>,
}

/// Whether a sparse carrier (live tiles or a recorded take) publishes the
/// buffer. Every material descriptor that reads it points at the frame
/// table's sparse region, never at cells packed with the material.
pub(crate) fn published(scene: &Scene, buffer: &str) -> bool {
    scene.geometry.values().any(|g| g.publishes_sparse_grids() && g.attributes.values().any(|name| name == buffer))
}

/// Live sparse carriers that hold any of the buffers `include` selects.
pub(crate) fn carriers<'a, F: Fn(&str) -> bool>(scene: &'a Scene, include: F) -> impl Iterator<Item = &'a Geometry> {
    scene.geometry.values().filter(move |g| g.tile_grid.is_some() && g.attributes.values().any(|name| include(name)))
}

/// Name a carrier's decoded channels by the buffers its attributes publish.
pub(crate) fn by_buffer(geometry: &Geometry, channels: Vec<Channel>) -> impl Iterator<Item = (String, Channel)> + '_ {
    channels.into_iter().map(|channel| (geometry.attributes[&channel.name].clone(), channel))
}

/// Read each carrier under the cursor that owns both its directory and fields.
pub(crate) fn capture_selected(
    r: &Renderer, compute: &Compute, cursor: &Cursor, scene: &Scene,
    include: impl Fn(&str) -> bool, encoder: &mut wgpu::CommandEncoder,
    segments: &mut crate::command_finish::Segments,
) -> Result<Vec<(String,Channel)>> {
    let mut channels = Vec::new();
    for geometry in carriers(scene, &include) {
        let selected = capture(r,compute,cursor,scene,geometry,&include,true,encoder,Some(segments))?;
        channels.extend(by_buffer(geometry, selected));
    }
    Ok(channels)
}

pub(crate) fn capture(
    r: &Renderer,
    compute: &Compute,
    cursor: &Cursor,
    scene: &Scene,
    geometry: &Geometry,
    include: impl Fn(&str) -> bool,
    pack: bool,
    encoder: &mut wgpu::CommandEncoder,
    segments: Option<&mut crate::command_finish::Segments>,
) -> Result<Vec<Channel>> {
    let staged = stage(r, compute, cursor, geometry, include, encoder)?;
    let submission = match segments {
        Some(s) => s.interop(r, encoder, "after sparse volume capture").0,
        None => {
            let pending = std::mem::replace(
                encoder,
                r.device.create_command_encoder(&Default::default()),
            );
            Some(r.queue.submit([pending.finish()]))
        }
    };
    r.wait(submission)?;
    staged.decode(scene, pack)
}

/// One carrier's committed columns, copied into a mapped staging buffer by
/// commands that are not yet submitted.
pub(crate) struct Staged<'a> {
    geometry: &'a Geometry,
    fields: Vec<(&'a String, &'a String)>,
    lengths: Vec<(usize, usize)>,
    staging: wgpu::Buffer,
    mapped: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// Record copies of the carrier's directory and selected channels as the
/// cursor holds them now. Decode after the recording submission completes.
pub(crate) fn stage<'a>(
    r: &Renderer,
    compute: &Compute,
    cursor: &Cursor,
    geometry: &'a Geometry,
    include: impl Fn(&str) -> bool,
    encoder: &mut wgpu::CommandEncoder,
) -> Result<Staged<'a>> {
    let grid = geometry
        .tile_grid
        .as_ref()
        .context("missing sparse volume topology")?;
    let fields: Vec<_> = geometry
        .attributes
        .iter()
        .filter(|(_, name)| include(name))
        .collect();
    let columns = std::iter::once(&grid.count)
        .chain(std::iter::once(&grid.keys))
        .chain(fields.iter().map(|&(_, buffer)| buffer))
        .chain(geometry.status.iter().map(|status| &status.buffer));
    let mut lengths = Vec::new();
    let mut spans = Vec::new();
    let mut bytes = 0u64;
    for name in columns {
        let start = bytes;
        for (page, offset, size) in compute.committed_column(cursor, name)? {
            spans.push((page, offset, bytes, size));
            bytes = bytes
                .checked_add(size)
                .context("sparse volume staging size")?;
        }
        lengths.push((usize::try_from(start / 4)?, usize::try_from(bytes / 4)?));
    }
    ensure!(
        bytes <= r.device.limits().max_buffer_size,
        "sparse volume capture exceeds staging buffer limit"
    );
    let staging = r.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("committed sparse volume channels"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    for (page, offset, dst, size) in spans {
        encoder.copy_buffer_to_buffer(page, offset, &staging, dst, size);
    }
    let (tx, mapped) = std::sync::mpsc::channel();
    encoder.map_buffer_on_submit(&staging, wgpu::MapMode::Read, .., move |result| {
        let _ = tx.send(result);
    });
    Ok(Staged { geometry, fields, lengths, staging, mapped })
}

impl Staged<'_> {
    pub(crate) fn decode(self, scene: &Scene, pack: bool) -> Result<Vec<Channel>> {
        let Self { geometry, fields, lengths, staging, mapped } = self;
        let grid = geometry.tile_grid.as_ref().context("missing sparse volume topology")?;
        mapped.recv()??;
        let mapped = staging.get_mapped_range(..);
        let words: &[u32] = bytemuck::try_cast_slice(&mapped)
            .map_err(|_| anyhow::anyhow!("unaligned sparse snapshot"))?;
        let column = |i: usize| &words[lengths[i].0..lengths[i].1];
        if let Some(status)=&geometry.status {
            let flag=column(2+fields.len())[0];
            ensure!(flag==0,"{} ({flag})",status.message);
        }
        let count = column(0).first().context("missing tile count")?;
        let keys = column(1)
            .get(..*count as usize)
            .context("incomplete committed tile directory")?;
        let coarse = crate::vdb::tiles::directory(grid.dimensions, keys)?;
        // Channels are independent: validate and encode them on the worker pool.
        // Errors keep channel order, so the first invalid attribute is reported.
        use rayon::prelude::*;
        let channels = fields.into_par_iter().enumerate().map(|(i, (name, buffer))| -> Result<Option<Channel>> {
            let kind = scene.buffers[buffer].element_type;
            ensure!(
                matches!(kind, BufferType::F32 | BufferType::Vec3),
                "unsupported sparse channel type"
            );
            let payload = column(i + 2);
            crate::vdb::tiles::validate_channel(name, grid.dimensions, kind.width(), keys, coarse, payload)?;
            if !pack { return Ok(None); }
            let packed = crate::vdb::tiles::encode(
                name,
                grid.dimensions,
                kind.width(),
                keys,
                payload,
                [-1.; 3],
                grid.dimensions.map(|n| 2. / f64::from(n)),
            )?;
            let range = crate::vdb::grid_range(&packed, kind.width() as u32)?;
            Ok(Some(Channel {
                name: name.clone(),
                live_scalar_dims: (kind.width() == 1).then_some(grid.dimensions),
                emission_ranges: Default::default(),
                words: packed,
                range,
            }))
        }).collect::<Vec<_>>().into_iter().collect::<Result<Vec<_>>>()?;
        Ok(channels.into_iter().flatten().collect())
    }
}
