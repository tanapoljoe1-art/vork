//! Install-time subdivision stencils and CPU evaluation after live deformation.
//! Static meshes finish here. Animated output uses the existing two-pose morph
//! stream, dirty uploads and deformation dispatch; no new pass or shader.
mod cache;
use crate::*;
use ::vork_scene::v2;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use vork_mesh::{Layout, Least, Plan};
use vork_limits::host::{Array, Budget, Entries, Entry, Phase, Reservation};
use crate::geometry_topology::{AttributeDomain, Connectivity, RowMap, Topology, Transition};

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Refinement {
    pub(crate) plan: Plan,
    pub(crate) positions: Vec<[f32; 3]>,
    input_indices: Vec<u32>,
    input_faces: Option<Vec<u32>>,
    /// Stable source identities stay separate from weighted output rows.
    input_vertex_ids: Vec<u64>,
    uv: Vec<[f32; 2]>,
    // UV-derived rows use NO_AUTHORED_FRAME. Authored rows reference an
    // incident triangle for frame transport, or use the normal as a fallback.
    tangent_faces: Vec<u32>,
}
// A face ordinal is at most u32::MAX / 3 because the plan limits index count.
const NO_AUTHORED_FRAME: u32 = u32::MAX;
const TRANSPORT_WITH_NORMAL: u32 = u32::MAX - 1;

impl Refinement {
    pub(crate) fn topology(&self) -> Transition<'_> {
        Transition {
            input: Topology { vertices: self.positions.len(), connectivity: self.input_faces.as_ref().map_or(
                Connectivity::Triangles(&self.input_indices), |counts| Connectivity::Polygons { indices: &self.input_indices, counts }) },
            output: Topology { vertices: self.plan.stencils.len(), connectivity: Connectivity::Triangles(&self.plan.indices) },
            vertices: RowMap::Stencils(&self.plan), primitives: RowMap::Indexed(&self.plan.primitive_ids), corners: None,
            source_vertex_ids: &self.input_vertex_ids,
        }
    }
    fn validate_topology(&self) -> Result<()> {
        self.topology().validate()
    }
    fn vertex_attribute<const N: usize>(&self, values: &[[f32;N]]) -> Vec<[f32;N]> {
        self.topology().remap(AttributeDomain::Vertex,values).expect("validated subdivision vertex domain").into_owned()
    }
    pub(crate) fn evaluate(&self, cage: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let positions = self.vertex_attribute(cage);
        let normals = self.plan.normals(&positions);
        (positions, normals)
    }
}
#[derive(Serialize, Deserialize)]
struct Baked {
    refinement: Refinement,
    geometry: crate::geometry::Geometry,
}

/// A control vertex as the seam search compares it: its source identity,
/// if any, and its position's bits.
type SeamKey = (Option<u64>, [u32; 3]);

// Without provenance, pair compatible, oppositely wound boundary edges by position.
// Source IDs, when available, distinguish overlapping independent boundaries.
fn seam_vertices<'a>(
    budget: &'a Budget,
    vertices: &[Vertex],
    source_ids: &[u64],
    indices: &[u32],
    sizes: Option<&[u32]>,
    same_attributes: impl Fn(usize, usize) -> bool,
) -> Result<Option<Array<'a, u32>>> {
    let key = |i: u32| -> SeamKey { (source_ids.get(i as usize).copied(), crate::geometry::weld_key(vertices[i as usize].POSITION)) };
    // Most cages have no duplicate control positions. Skip the larger edge tables.
    {
        let mut keys = budget.array("subdivision seam keys", vertices.len(), |i| key(i as u32)).map_err(host_error)?;
        keys.sort_unstable();
        if keys.windows(2).all(|pair| pair[0] != pair[1]) {
            return Ok(None);
        }
    }
    // Every polygon side by its vertex pair; a pair used once is a boundary side.
    let mut sides = budget.array("subdivision polygon sides", indices.len(), |_| (0u64, 0u32, 0u32)).map_err(host_error)?;
    let triangles = if sizes.is_none() { indices.len() / 3 } else { 0 };
    let mut offset = 0usize;
    for size in sizes.into_iter().flatten().map(|&n| n as usize).chain(std::iter::repeat_n(3, triangles)) {
        // Planning refuses faces that do not cover the indices.
        let face = offset.checked_add(size).and_then(|end| indices.get(offset..end)).context("invalid subdivision face sizes")?;
        ensure!(face.iter().all(|&i| (i as usize) < vertices.len()), "invalid subdivision vertex index");
        for (side, (&a, &b)) in sides[offset..offset + size].iter_mut().zip(face.iter().zip(face.iter().cycle().skip(1))) {
            *side = (u64::from(a.min(b)) << 32 | u64::from(a.max(b)), a, b);
        }
        offset += size;
    }
    ensure!(offset == indices.len(), "face sizes do not cover indices");
    sides.sort_unstable_by_key(|side| side.0);
    let boundary_sides = || sides.chunk_by(|x, y| x.0 == y.0)
        .filter_map(|run| match run {
            [(_, a, b)] if key(*a) != key(*b) => Some((*a, *b)),
            _ => None,
        });
    let count = boundary_sides().count();
    let mut iter = boundary_sides();
    let mut boundary = budget.array("subdivision boundary sides", count, |_| {
        let (a, b) = iter.next().expect("counted boundary side");
        let (p, q) = (key(a), key(b));
        ((p.min(q), p.max(q)), a, b)
    }).map_err(host_error)?;
    drop(sides);
    boundary.sort_unstable_by(|x, y| x.0.cmp(&y.0));
    fn root(parents: &mut [u32], mut i: u32) -> u32 {
        while parents[i as usize] != i {
            parents[i as usize] = parents[parents[i as usize] as usize];
            i = parents[i as usize];
        }
        i
    }
    let mut parents = budget.array("subdivision weld parents", vertices.len(), |i| i as u32).map_err(host_error)?;
    let mut joined = false;
    for run in boundary.chunk_by(|x, y| x.0 == y.0) {
        let [(_, a, b), (_, c, d)] = run else {
            continue;
        };
        if key(*a) != key(*d)
            || key(*b) != key(*c)
            || !same_attributes(*a as usize, *d as usize)
            || !same_attributes(*b as usize, *c as usize)
        {
            continue;
        }
        for (i, j) in [(*a, *d), (*b, *c)] {
            let i = root(&mut parents, i);
            let j = root(&mut parents, j);
            parents[i.max(j) as usize] = i.min(j);
        }
        joined = true;
    }
    Ok(joined.then(|| {
        for i in 0..vertices.len() as u32 {
            parents[i as usize] = root(&mut parents, i);
        }
        parents
    }))
}

type BuiltCage<'a> = (Plan, Vec<Vec<[f32; 2]>>, Option<Array<'a, bool>>);

trait CageOutput<'a>: Sized {
    fn make(room: &'a Budget, owner: &mut Reservation<'a>, layout: &Layout, indices: &[u32],
        sizes: Option<&[u32]>, creases: &[([u32; 2], f32)], uv: &[(&[u32], &[[f32; 2]])]) -> Result<Self>;
    fn remap(&mut self, representatives: &[u32], tangent_conflicts: Option<Array<'a, bool>>);
}

impl<'a> CageOutput<'a> for BuiltCage<'a> {
    fn make(room: &'a Budget, owner: &mut Reservation<'a>, layout: &Layout, indices: &[u32],
        sizes: Option<&[u32]>, creases: &[([u32; 2], f32)], uv: &[(&[u32], &[[f32; 2]])]) -> Result<Self> {
        let (plan, channels) = Plan::build_in(room, owner, layout, indices, sizes, creases, uv)?;
        Ok((plan, channels, None))
    }

    fn remap(&mut self, representatives: &[u32], tangent_conflicts: Option<Array<'a, bool>>) {
        self.2 = tangent_conflicts;
        for row in &mut self.0.stencils {
            for (index, _) in row { *index = representatives[*index as usize]; }
        }
    }
}

struct CountedCage<'a> {
    rows: usize, indices: usize, channels: usize,
    tangent_conflicts: Option<Array<'a, bool>>,
}

impl<'a> CageOutput<'a> for CountedCage<'a> {
    fn make(room: &'a Budget, owner: &mut Reservation<'a>, layout: &Layout, indices: &[u32],
        sizes: Option<&[u32]>, creases: &[([u32; 2], f32)], uv: &[(&[u32], &[[f32; 2]])]) -> Result<Self> {
        layout.count_in(room, indices, sizes, creases, uv)?.transfer(owner);
        Ok(Self { rows: usize::try_from(layout.vertices)?, indices: usize::try_from(layout.indices)?, channels: uv.len(), tangent_conflicts: None })
    }

    fn remap(&mut self, _: &[u32], tangent_conflicts: Option<Array<'a, bool>>) {
        self.tangent_conflicts = tangent_conflicts;
    }
}

fn cage_output<'a, T: CageOutput<'a>>(
    geometry: &crate::geometry::Geometry,
    indices: &[u32],
    sizes: Option<&[u32]>,
    creases: &[([u32; 2], f32)],
    levels: u32,
    simple: bool,
    limit: bool,
    same_attributes: impl Fn(usize, usize) -> bool,
    admit: &Admission<'a>,
    output: &mut Reservation<'a>,
) -> Result<T> {
    // Each phase is admitted, from the cage's sizes, before it allocates;
    // then the plan is counted, admitted, and built exactly.
    let (count, corners) = (geometry.vertices.len(), indices.len());

    let unwelded = |output: &mut Reservation<'a>| -> Result<T> {
        let layout = Layout::new_in(admit.room, count, indices, sizes, creases, levels, simple, limit, &[]).map_err(layout_error)?;
        T::make(admit.room, output, &layout, indices, sizes, creases, &[]).map_err(layout_error)
    };
    let parents = if can_weld(geometry) {
        seam_vertices(admit.room, &geometry.vertices, &geometry.vertex_ids, indices, sizes, same_attributes)?
    } else { None };
    let Some(parents) = parents else { return unwelded(output); };
    let room = admit.room;
    let mut next = 0;
    let mut dense = room.array("subdivision welded vertex indices", count, |_| 0u32).map_err(host_error)?;
    for (i, &p) in parents.iter().enumerate() {
        dense[i] = if p as usize == i {
            let index = next;
            next += 1;
            index
        } else { dense[p as usize] };
    }
    let mut roots = parents.iter().enumerate().filter_map(|(i, &p)| (p as usize == i).then_some(p));
    let representatives = room.array("subdivision welded representatives", next as usize,
        |_| roots.next().expect("counted representative")).map_err(host_error)?;
    let tangent_conflicts = if geometry.uv_sets & 1 != 0 {
        let mut conflicts = parents.iter().enumerate().filter_map(|(i, &p)| {
            let p = p as usize;
            (geometry.vertices[i].TANGENT != geometry.vertices[p].TANGENT).then_some(p)
        }).peekable();
        if conflicts.peek().is_some() {
            let mut affected = room.array("subdivision tangent conflicts", count, |_| false).map_err(host_error)?;
            for control in conflicts { affected[control] = true; }
            Some(affected)
        } else { None }
    } else { None };
    drop(parents);
    let welded = room.array("subdivision welded corners", corners, |i| dense[indices[i] as usize]).map_err(host_error)?;
    for &([a, b], _) in creases {
        ensure!((a as usize) < count && (b as usize) < count, "invalid crease edge");
    }
    let mut welded_creases = room.array("subdivision welded creases", creases.len(), |i| {
        let ([a, b], sharpness) = creases[i];
        let (a, b) = (dense[a as usize], dense[b as usize]);
        ([a.min(b), a.max(b)], sharpness)
    }).map_err(host_error)?;
    welded_creases.sort_unstable_by_key(|crease| crease.0);
    let mut kept = 0;
    for i in 0..welded_creases.len() {
        let edge = welded_creases[i];
        if kept != 0 && welded_creases[kept - 1].0 == edge.0 {
            ensure!(welded_creases[kept - 1].1 == edge.1, "conflicting crease sharpness across a subdivision UV seam");
        } else {
            welded_creases[kept] = edge;
            kept += 1;
        }
    }
    let crease_slice = &welded_creases[..kept];
    let mut channels = [None, None];
    let mut sets = 0;
    for set in (0..2).filter(|set| geometry.uv_sets & (1 << set) != 0) {
        let uv = |corner: usize| geometry.vertices[indices[corner] as usize].texcoord(set);
        let mut interned = room.array("subdivision UV corner keys", corners, |corner| {
            let bits = uv(corner).map(|x| if x == 0. { 0 } else { x.to_bits() });
            (welded[corner], bits, corner as u32)
        }).map_err(host_error)?;
        interned.sort_unstable();
        let mut first = room.array("subdivision UV corner indices", corners, |_| 0u32).map_err(host_error)?;
        let mut distinct = 0;
        for run in interned.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
            distinct += 1;
            for &(_, _, corner) in run {
                first[corner as usize] = run[0].2;
            }
        }
        drop(interned);
        let mut values = room.array("subdivision UV values", distinct, |_| [0.; 2]).map_err(host_error)?;
        let mut used = 0;
        for corner in 0..corners {
            let representative = first[corner] as usize;
            first[corner] = if representative == corner {
                values[used] = uv(corner);
                used += 1;
                (used - 1) as u32
            } else {
                first[representative]
            };
        }
        channels[sets] = Some((first, values));
        sets += 1;
    }
    drop(dense);
    let uv = channels.each_ref().map(|channel| channel.as_ref().map_or(
        (&[][..], &[][..]), |(corners, values)| (&corners[..], &values[..])));
    let uv = &uv[..sets];
    let welded_plan = Layout::new_in(admit.room, representatives.len(), &welded, sizes, crease_slice, levels, simple, limit, uv)
        .map_err(layout_error);
    // A matching boundary pair can also be an intentionally separate surface.
    let planned = match welded_plan {
        Ok(layout) => T::make(admit.room, output, &layout, &welded, sizes, crease_slice, uv)
            .map_err(layout_error),
        Err(error) => Err(error),
    };
    let mut product = match planned {
        Ok(result) => result,
        Err(error) if error.is::<Refused>() || error.is::<vork_limits::host::Error>() => return Err(error),
        Err(welded_error) => {
            drop((channels, welded, welded_creases, representatives, tangent_conflicts));
            return unwelded(output).map_err(|error| {
                if error.is::<Refused>() || error.is::<vork_limits::host::Error>() { error } else { welded_error }
            });
        }
    };
    product.remap(&representatives, tangent_conflicts);
    Ok(product)
}

pub(crate) fn control_plan(
    buffers: &crate::buffers::SceneBuffers,
    source: &v2::Geometry,
    geometry: &crate::geometry::Geometry,
    indices: &[u32],
    admit: &Admission,
) -> Result<(Plan, Vec<Vec<[f32; 2]>>)> {
    let mut output = Phase::default().reserve(admit.room, "subdivision control plan")?;
    let (plan, channels, _): BuiltCage = control_plan_into(
        buffers, source, geometry, indices, source.subdivision.as_ref().context("missing subdivision settings")?.render_levels, admit, &mut output,
    )?;
    Ok((plan, channels))
}

fn control_plan_into<'a, T: CageOutput<'a>>(
    buffers: &crate::buffers::SceneBuffers,
    source: &v2::Geometry,
    geometry: &crate::geometry::Geometry,
    indices: &[u32],
    levels: u32,
    admit: &Admission<'a>,
    output: &mut Reservation<'a>,
) -> Result<T> {
    let subdivision = source.subdivision.as_ref().context("missing subdivision settings")?;
    let simple = matches!(subdivision.subdivision_type, v2::SubdivisionType::Simple);
    let limit = subdivision.use_limit_surface;
    let faces = source.face_vertex_counts.as_ref().map_or(indices.len() / 3, Vec::len);
    admit.least(&Least::new(least_controls(geometry), indices.len(), faces, levels))?;
    // Subdivision rebuilds normals and derives tangent frames for welded UV
    // charts. Carried vertex streams and deformation must agree at a join.
    let non_uv = || {
        source
            .attributes
            .iter()
            .filter(|(name, _)| match name.as_str() {
                "POSITION" | "NORMAL" | "TEXCOORD_0" | "TEXCOORD_1" => false,
                "TANGENT" => geometry.uv_sets & 1 == 0,
                _ => true,
            })
            .map(|(_, buffer)| buffer)
            .chain(
                source
                    .morphs
                    .values()
                    .flat_map(|m| std::iter::once(&m.POSITION).chain(m.NORMAL.iter())),
            )
            .map(|name| (name, &buffers.data[name]))
    };
    for (name, data) in non_uv() {
        ensure!(
            data.count() == geometry.vertices.len(),
            "subdivision attribute {name:?} must match POSITION"
        );
    }
    // The planner reads creases as vertex pairs and sharpness; the copy is
    // admitted before it is made and held until planning returns.
    let creases = admit.room.array("subdivision crease declarations", source.crease_edge.len(), |i| {
        let e = &source.crease_edge[i];
        (e.vertices, e.crease)
    }).map_err(host_error)?;
    cage_output(
        geometry,
        indices,
        source.face_vertex_counts.as_deref(),
        &creases,
        levels,
        simple,
        limit,
        |a, b| non_uv().all(|(_, data)| {
            let (width, words) = (data.width, &data.words);
            words[a * width..(a + 1) * width] == words[b * width..(b + 1) * width]
        }),
        admit,
        output,
    ).map_err(|error| if error.is::<Refused>() || error.is::<vork_limits::host::Error>() { error } else { anyhow::anyhow!(
        "{error:#}. For a UV-split cage that cannot be joined into a manifold surface, subdivide the position triangles before splitting UVs."
    ) })
}

fn can_weld(geometry: &crate::geometry::Geometry) -> bool {
    geometry.vertex_ids.is_empty() || geometry.vertex_ids.len() == geometry.vertices.len()
}

/// Before welding, several render vertices may describe a single control.
fn least_controls(geometry: &crate::geometry::Geometry) -> usize {
    if can_weld(geometry) {
        0
    } else {
        geometry.vertices.len()
    }
}

/// A plan or bake refused before it allocates, for want of host memory.
#[derive(Debug)]
pub(crate) struct Refused(String);
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Refused {}

fn host_error(error: vork_limits::host::Error) -> anyhow::Error {
    match error {
        vork_limits::host::Error::Capacity { .. } => Refused(error.to_string()).into(),
        error => error.into(),
    }
}

fn layout_error(error: anyhow::Error) -> anyhow::Error {
    match error.downcast::<vork_limits::host::Error>() {
        Ok(error) => host_error(error),
        Err(error) => error,
    }
}

pub(crate) struct Admission<'a> {
    room: &'a Budget,
    headroom: usize,
    cage: Option<CageSizes>,
}

impl Admission<'_> {
    fn check(&self, needed: u64, what: impl FnOnce() -> String) -> Result<()> {
        let bytes = self.headroom as u64;
        if needed > bytes {
            return Err(Refused(format!("subdivision needs {}; {bytes} bytes are available; reduce subdivision level or source mesh size", what())).into());
        }
        Ok(())
    }

    fn least(&self, least: &Least) -> Result<()> {
        let needed = self.cage.map_or(least.plan_bytes, |cage| bake_floor(least, cage));
        self.check(needed, || format!("at least {needed} bytes of host memory for at least {} vertices and {} triangle indices", least.vertices, least.indices))
    }
}

pub(crate) fn plan_admission(room: &Budget) -> Admission<'_> {
    Admission { headroom: room.available(), room, cage: None }
}

pub(crate) fn prepare(
    r: &Renderer,
    buffers: &buffers::SceneBuffers,
    source: &v2::Geometry,
    geometry: crate::geometry::Geometry,
) -> Result<crate::geometry::Geometry> {
    prepare_within(Consumer::Device(&r.device.limits()), Some(&r.disk_cache), buffers, source, geometry)
}

/// Evaluate a static cage on the CPU for modelling and export, through the
/// same admission, stencils and channel transfer as renderer installation.
/// Nothing here is bound on a device: the bake is admitted against the host
/// memory it takes.
pub(crate) fn prepare_static<'a>(
    room: &'a Budget, buffers: &buffers::SceneBuffers, source: &v2::Geometry,
    geometry: crate::geometry::Geometry, mut cage_charge: Reservation<'a>,
) -> Result<(crate::geometry::Geometry, Reservation<'a>)> {
    if source.subdivision.as_ref().is_none_or(|s| s.render_levels == 0) {
        return Ok((geometry, cage_charge));
    }
    let mut output = Phase::default().reserve(room, "static subdivision geometry")?;
    let geometry = prepare_in(Consumer::Host(room.available() as u64), None, buffers, source, geometry,
        room, &mut output, Some(&mut cage_charge))?;
    Ok((geometry, output))
}

/// Who holds a refined cage, and so what limits it. Every consumer addresses
/// it with u32 indices.
#[derive(Clone, Copy)]
pub(crate) enum Consumer<'a> {
    /// Installation binds its positions and indices on this device.
    Device(&'a wgpu::Limits),
    /// Modelling and export bake it in host memory, within these bytes.
    Host(u64),
}

/// Where the OS gives no estimate of available memory, a bake may take this.
pub(crate) const UNMEASURED_HOST_BUDGET: u64 = 4 << 30;

/// Host memory a bake may take: what the OS reports available, less an
/// eighth for the rest of the process.
pub(crate) fn host_budget() -> u64 {
    host_headroom().unwrap_or(UNMEASURED_HOST_BUDGET)
}

pub(crate) fn host_headroom() -> Option<u64> {
    vork_slang::host_memory::Monitor::new()
        .and_then(|monitor| monitor.sample())
        .map(|sample| sample.available - sample.available / 8)
}

/// Admit `vertices` refined vertices and `indices` triangle indices on a
/// device: positions in one storage binding, indices in one buffer.
pub(crate) fn admit_device(limits: &wgpu::Limits, vertices: u64, indices: u64) -> Result<()> {
    // Every output vertex has a float3 position. Other retained streams
    // check their exact byte demands when packing; do not impose a
    // full-Vertex stride on a split position/attribute buffer.
    crate::gpu_memory::storage_binding(limits, "subdivision positions", vertices * 12, "reduce subdivision level or source mesh size")?;
    ensure!(indices*4 <= limits.max_buffer_size,
        crate::gpu_memory::device_limit("subdivision triangle indices", format_args!("{} bytes",indices*4), format_args!("max_buffer_size={} bytes",limits.max_buffer_size), "reduce subdivision level or source mesh size"));
    Ok(())
}

/// The sizes of a cage a bake's admission counts with.
#[derive(Clone, Copy)]
struct CageSizes {
    vertices: usize,
    explicit_faces: usize,
    owned_indices: bool,
    uv_sets: u8,
    corners: usize,
    faces: usize,
    attributes: usize,
    transport_tangents: bool,
}

impl CageSizes {
    fn of(buffers: &buffers::SceneBuffers, source: &v2::Geometry, geometry: &crate::geometry::Geometry) -> Self {
        let vertices = geometry.vertices.len();
        let corners = source.indices.as_ref().map_or(vertices, |n| buffers.data[n].words.len());
        Self {
            vertices,
            explicit_faces: source.face_vertex_counts.as_ref().map_or(0, Vec::len),
            owned_indices: source.indices.is_none(),
            uv_sets: geometry.uv_sets,
            corners,
            faces: source.face_vertex_counts.as_ref().map_or(corners / 3, Vec::len),
            attributes: geometry.attributes.len(),
            transport_tangents: source.attributes.contains_key("TANGENT")
                && (source.attributes.contains_key("JOINTS_0") || !source.morphs.is_empty()),
        }
    }
}

/// Admission for a bake on the host within `budget`. The refinement keeps
/// its own copy of the control indices; it is counted from the start.
fn bake_admission(room: &Budget, cage: CageSizes) -> Admission<'_> {
    Admission { cage: Some(cage), ..plan_admission(room) }
}

/// The fewest heap bytes a bake's result holds, from the cage's sizes alone:
/// the plan, the refinement's copies of the cage, and the refined vertices,
/// indices, primitive ids and attributes, all held when `bake` returns.
fn bake_floor(least: &Least, cage: CageSizes) -> u64 {
    let (v, i) = (least.vertices, least.indices);
    let refinement = cage.vertices as u64 * 12 + cage.corners as u64 * 4;
    let geometry = v.saturating_mul((size_of::<Vertex>() + 16 * cage.attributes + 4 * usize::from(cage.transport_tangents)) as u64)
        .saturating_add(i.saturating_mul(4)).saturating_add((i / 3).saturating_mul(4));
    least.plan_bytes.saturating_add(refinement).saturating_add(geometry)
}

/// Fixed destinations filled by the bake. The two vector workspaces first
/// accumulate normals and then tangent frames; the frame needs both.
struct BakeStreams {
    phase: Phase,
    positions: Entry<[f32; 3]>,
    faces: Entry<u32>,
    control_indices: Entry<u32>,
    vertices: Entry<Vertex>,
    indices: Entry<u32>,
    primitives: Entry<u32>,
    uv: Entry<[f32; 2]>,
    attributes: Entries<[f32; 4]>,
    tangent: Entry<Vec3>,
    bitangent: Entry<Vec3>,
    tangent_faces: Entry<u32>,
}

impl BakeStreams {
    fn new(cage: CageSizes, rows: usize, indices: usize, channels: usize) -> Result<Self> {
        let mut phase = Phase::default();
        let positions = phase.array(cage.vertices)?;
        let faces = phase.array(cage.explicit_faces)?;
        let control_indices = phase.array(if cage.owned_indices { 0 } else { cage.corners })?;
        let vertices = phase.array(rows)?;
        let indices_entry = phase.array(indices)?;
        let primitives = phase.array(indices / 3)?;
        let uv = phase.array(if channels > 0 && cage.uv_sets & 1 != 0 { 0 } else { rows })?;
        let attributes = phase.arrays(rows, cage.attributes)?;
        let tangent = phase.array(rows)?;
        let bitangent = phase.array(rows)?;
        let tangent_faces = phase.array(if cage.transport_tangents { rows } else { 0 })?;
        Ok(Self { phase, positions, faces, control_indices, vertices, indices: indices_entry,
            primitives, uv, attributes, tangent, bitangent, tangent_faces })
    }
}

/// Refine a cage once its refined size fits what `consumer` can hold.
fn prepare_within(
    consumer: Consumer<'_>,
    cache: Option<&disk_cache::Store>,
    buffers: &buffers::SceneBuffers,
    source: &v2::Geometry,
    geometry: crate::geometry::Geometry,
) -> Result<crate::geometry::Geometry> {
    let bytes = match consumer { Consumer::Device(_) => host_budget(), Consumer::Host(bytes) => bytes };
    let room = Budget::new(usize::try_from(bytes).unwrap_or(usize::MAX));
    let mut retained = Phase::default().reserve(&room, "subdivision")?;
    prepare_in(consumer, cache, buffers, source, geometry, &room, &mut retained, None)
}

fn prepare_in<'a>(
    consumer: Consumer<'_>, cache: Option<&disk_cache::Store>, buffers: &buffers::SceneBuffers,
    source: &v2::Geometry, geometry: crate::geometry::Geometry, room: &'a Budget,
    output: &mut Reservation<'a>, cage_charge: Option<&mut Reservation<'a>>,
) -> Result<crate::geometry::Geometry> {
    if source
        .subdivision
        .as_ref()
        .is_none_or(|s| s.render_levels == 0)
    {
        return Ok(geometry);
    }
    ensure!(
        source.material_ranges.is_empty(),
        "subdivision requires a single-material cage (no material_ranges)"
    );
    let levels = source.subdivision.as_ref().unwrap().render_levels;
    let sizes = CageSizes::of(buffers, source, &geometry);
    let CageSizes { vertices: count, corners, faces, .. } = sizes;
    let admission = bake_admission(room, sizes);
    let admit = &admission;
    let least = Least::new(least_controls(&geometry), corners, faces, levels);
    // Uniform refinement fixes the triangle index count even before welding.
    // Refuse an impossible draw before constructing any lower-level stencils.
    let draw_refused = |least: &Least| least.indices > u64::from(u32::MAX) || least.vertices > u64::from(u32::MAX);
    let early_refusal = if draw_refused(&least) {
        Some(Refused(format!("subdivision needs {} vertices and {} triangle indices; topology/draw u32 index limit is {}; reduce subdivision level or source mesh size",
            least.vertices, least.indices, u32::MAX)).into())
    } else {
        admit.least(&least).err()
    };
    if let Some(ref error) = early_refusal {
        // Draw and host floors grow monotonically for a nonempty valid cage.
        // If level one fails either, level zero is the only legal setting.
        let first = Least::new(least_controls(&geometry), corners, faces, 1);
        if draw_refused(&first) || bake_floor(&first, sizes) > admit.headroom as u64 {
            return Err(Refused(format!("{error}; requested subdivision level {levels}; use at most level 0")).into());
        }
    }
    let mut input_charge = Phase::default().reserve(admit.room, "subdivision control indices")?;
    let indices: std::borrow::Cow<'_, [u32]> = match &source.indices {
        Some(n) => std::borrow::Cow::Borrowed(&buffers.data[n].words),
        None => {
            u32::try_from(count).context("subdivision control vertex index limit")?;
            std::borrow::Cow::Owned(admit.room.array("subdivision control indices", count, |i| i as u32)
                .map_err(host_error)?.retain(&mut input_charge))
        }
    };
    if let Some(error) = early_refusal {
        return Err(suggested_level(error, buffers, source, &geometry, &indices, levels, admit, consumer));
    }
    if let Consumer::Device(limits) = consumer {
        Plan::refined_counts_in(admit.room, count, &indices, source.face_vertex_counts.as_deref(), levels)
            .map_err(layout_error)
            .and_then(|(vertices, indices_count)| admit_device(limits, vertices, indices_count)
                .map_err(|error| anyhow::Error::new(Refused(error.to_string()))))
            .map_err(|error| suggested_level(error, buffers, source, &geometry, &indices, levels, admit, consumer))?;
    }
    let Some(cache) = cache else {
        let static_output = cage_charge.is_some();
        let baked = bake(buffers, source, geometry, indices, admit, consumer, output, cage_charge)?;
        return Ok(if static_output {
            baked.geometry
        } else {
            input_charge.transfer(output);
            baked.into_geometry()
        });
    };
    let path = {
        let mut key = blake3::Hasher::new();
        source.serialize(&mut serde_json::Serializer::new(&mut key))?;
        for id in &geometry.vertex_ids { key.update(&id.to_le_bytes()); }
        for name in source
            .attributes
            .values()
            .chain(source.indices.iter())
            .chain(
                source
                    .morphs
                    .values()
                    .flat_map(|m| std::iter::once(&m.POSITION).chain(m.NORMAL.iter())),
            )
        {
            for word in buffers.data[name].words.iter() {
                key.update(&word.to_le_bytes());
            }
        }
        cache.path("subdivision", 11, key.finalize())
    };
    if let Some(bytes) = disk_cache::read_mapped(&path) {
        // A tight budget can still fit the live bake even if the cached
        // representation does not fit. Decode failure releases partial arrays.
        if let Ok(baked) = cache::decode(&bytes, room, output) {
            return Ok(baked.into_geometry());
        }
    }
    let baked = bake(buffers, source, geometry, indices, admit, consumer, output, cage_charge)?;
    input_charge.transfer(output);
    let _ = cache::write(&path, &baked, room);
    Ok(baked.into_geometry())
}

impl Baked {
    fn into_geometry(self) -> crate::geometry::Geometry {
        let mut geometry = self.geometry;
        geometry.refinement = Some(Arc::new(self.refinement));
        geometry
    }
}

struct BakePlan<'a> {
    plan: Plan,
    channels: Vec<Vec<[f32; 2]>>,
    plan_charge: Reservation<'a>,
    tangent_conflicts: Option<Array<'a, bool>>,
    streams: BakeStreams,
    reservation: Reservation<'a>,
}

fn plan_bake<'a>(
    buffers: &buffers::SceneBuffers, source: &v2::Geometry, geometry: &crate::geometry::Geometry,
    indices: &[u32], levels: u32, admit: &Admission<'a>,
) -> Result<BakePlan<'a>> {
    let sizes = CageSizes::of(buffers, source, geometry);
    let mut plan_charge = Phase::default().reserve(admit.room, "subdivision plan and UV channels")?;
    let (plan, channels, tangent_conflicts): BuiltCage = control_plan_into(buffers, source, geometry, indices, levels, admit, &mut plan_charge)?;
    let mut streams = BakeStreams::new(sizes, plan.stencils.len(), plan.indices.len(), channels.len())?;
    let reservation = std::mem::take(&mut streams.phase).reserve(admit.room, "subdivision bake").map_err(host_error)?;
    Ok(BakePlan { plan, channels, plan_charge, tangent_conflicts, streams, reservation })
}

/// Level zero returns the existing cage. Positive candidates traverse the
/// same planner as a build and stop with the bake destinations reserved.
fn suggested_level(
    error: anyhow::Error, buffers: &buffers::SceneBuffers, source: &v2::Geometry,
    geometry: &crate::geometry::Geometry, indices: &[u32], levels: u32, admit: &Admission,
    consumer: Consumer<'_>,
) -> anyhow::Error {
    if !error.is::<Refused>() { return error; }
    let fits = |level| -> Result<()> {
        if let Consumer::Device(limits) = consumer {
            let (v, i) = Plan::refined_counts_in(admit.room, geometry.vertices.len(), indices,
                source.face_vertex_counts.as_deref(), level)?;
            admit_device(limits, v, i)?;
        }
        let mut owner = Phase::default().reserve(admit.room, "subdivision candidate")?;
        let counts: CountedCage = control_plan_into(buffers, source, geometry, indices, level, admit, &mut owner)?;
        if let Consumer::Device(limits) = consumer {
            admit_device(limits, counts.rows as u64, counts.indices as u64)?;
        }
        BakeStreams::new(CageSizes::of(buffers, source, geometry), counts.rows, counts.indices, counts.channels)?
            .phase.reserve(admit.room, "subdivision bake")?;
        Ok(())
    };
    // Each nonempty face contributes at least four faces per subsequent
    // uniform refinement, so u32 index addressing rules out levels above 16.
    let lower = (1..=levels.saturating_sub(1).min(16)).rev().find(|&level| fits(level).is_ok()).unwrap_or(0);
    Refused(format!("{error}; requested subdivision level {levels}; use at most level {lower}")).into()
}

fn bake<'a>(
    buffers: &buffers::SceneBuffers,
    source: &v2::Geometry,
    geometry: crate::geometry::Geometry,
    indices: std::borrow::Cow<'_, [u32]>,
    admit: &Admission<'a>,
    consumer: Consumer<'_>,
    output: &mut Reservation<'a>,
    mut cage_charge: Option<&mut Reservation<'a>>,
) -> Result<Baked> {
    let levels = source.subdivision.as_ref().unwrap().render_levels;
    let BakePlan { plan, channels, mut plan_charge, tangent_conflicts, streams, mut reservation } =
        plan_bake(buffers, source, &geometry, &indices, levels, admit)
            .map_err(|error| suggested_level(error, buffers, source, &geometry, &indices, levels, admit, consumer))?;
    let positions = reservation.fill(streams.positions, |i| geometry.vertices[i].POSITION)?.retain(&mut plan_charge);
    let input_indices = match indices {
        std::borrow::Cow::Owned(v) => v,
        std::borrow::Cow::Borrowed(v) => reservation.fill(streams.control_indices, |i| v[i])?.retain(&mut plan_charge),
    };
    let input_faces = source.face_vertex_counts.as_ref().map(|faces| {
        reservation.fill(streams.faces, |i| faces[i]).map(|v| v.retain(&mut plan_charge))
    }).transpose()?;
    let mut channel_storage = plan_charge.take_vec(channels)?;
    let mut channels = channel_storage.drain();
    let [uv0, uv1] = [0, 1].map(|set| {
        if geometry.uv_sets & (1 << set) != 0 { channels.next() } else { None }
    });
    let uv1 = uv1.map(|values| plan_charge.take_vec(values)).transpose()?;
    let uv = match uv0 {
        Some(values) => values,
        None => reservation.fill(streams.uv, |row| plan.evaluate_row(row, |i| geometry.vertices[i].TEXCOORD_0))?.retain(&mut plan_charge),
    };
    let mut refinement = Refinement {
        plan, positions, input_indices, input_faces, input_vertex_ids: geometry.vertex_ids, uv,
        tangent_faces: Vec::new(),
    };
    refinement.validate_topology()?;
    let plan = &refinement.plan;
    let mut vertices = reservation.fill(streams.vertices, |row| Vertex {
        POSITION: plan.evaluate_row(row, |i| geometry.vertices[i].POSITION),
        NORMAL: [0.; 3],
        TEXCOORD_0: refinement.uv[row],
        TEXCOORD_1: uv1.as_ref().map_or_else(|| plan.evaluate_row(row, |i| geometry.vertices[i].TEXCOORD_1), |v| v[row]),
        COLOR_0: plan.evaluate_row(row, |i| geometry.vertices[i].COLOR_0),
        TANGENT: [0.; 4],
        pad: [0.; 2],
    })?.retain(output);
    ensure!(vertices.iter().all(|v| v.POSITION.iter().all(|x| x.is_finite())), "subdivision produced non-finite positions");
    let indices = reservation.fill(streams.indices, |i| plan.indices[i])?.retain(output);
    let primitive_ids = reservation.fill(streams.primitives, |i| plan.primitive_ids[i])?.retain(output);
    let mut attributes = geometry.attributes;
    for (values, entry) in attributes.values_mut().zip(streams.attributes) {
        let updated = reservation.fill(entry, |row| plan.evaluate_row(row, |i| values[i]))?.retain(output);
        let previous = std::mem::replace(values, updated);
        if let Some(owner) = cage_charge.as_deref_mut() { drop(owner.take_vec(previous)?); }

    }
    if let Some(owner) = cage_charge.as_deref_mut() {
        let mut entries = owner.take_vec(attributes.into_entries())?;
        for (name, _) in &mut entries[..] {
            let bytes = owner.take_vec(std::mem::take(name).into_bytes())?;
            *name = String::from_utf8(bytes.retain(output))?;
        }
        attributes = vork_std::modelling::Named::from_unique_entries(entries.retain(output));
    }
    let mut t = reservation.fill(streams.tangent, |_| Vec3::ZERO)?;
    let mut b = reservation.fill(streams.bitangent, |_| Vec3::ZERO)?;
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| Vec3::from(vertices[i as usize].POSITION));
        let normal = (b - a).cross(c - a);
        for &i in tri { t[plan.normal_vertex(i as usize)] += normal; }
    }
    let mut bounds = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for (i, vertex) in vertices.iter_mut().enumerate() {
        vertex.NORMAL = t[plan.normal_vertex(i)].normalize_or_zero().to_array();
        let position = Vec3::from(vertex.POSITION);
        bounds = (bounds.0.min(position), bounds.1.max(position));
    }
    t.fill(Vec3::ZERO);
    let mut result = crate::geometry::Geometry {
        vertices, indices, primitive_ids, bounds, attributes, uv_sets: geometry.uv_sets,
        refinement: None, vertex_ids: Vec::new(), point_centers: Vec::new(), point_widths: Vec::new(),
        point_normals: Vec::new(),
        shared_point_shape: false,
        adaptive_point_lod: false,
    };
    tangent_frames(&mut result, &mut t, &mut b);
    let mut tangent_faces = reservation.fill(streams.tangent_faces, |_| NO_AUTHORED_FRAME)?;
    if source.attributes.contains_key("TANGENT") {
        for (i, vertex) in result.vertices.iter_mut().enumerate() {
            // A welded control has no single authored frame. The refined UV
            // chart supplies the frame only where that control contributes.
            if tangent_conflicts.as_ref().is_some_and(|conflicts| {
                plan.stencils[i].iter().any(|&(control, weight)| weight != 0. && conflicts[control as usize])
            }) {
                continue;
            }
            let tangent = plan.evaluate_row(i, |j| geometry.vertices[j].TANGENT);
            let n = Vec3::from(vertex.NORMAL);
            let direction = Vec3::new(tangent[0], tangent[1], tangent[2]);
            let tangent_dir = (direction - n * n.dot(direction)).normalize_or_zero();
            if tangent_dir != Vec3::ZERO {
                vertex.TANGENT = tangent_dir.extend(if tangent[3] < 0. { -1. } else { 1. }).to_array();
                if let Some(face) = tangent_faces.get_mut(i) {
                    *face = TRANSPORT_WITH_NORMAL;
                }
            }
        }
    }
    if !tangent_faces.is_empty() {
        for (face_index, face) in result.indices.chunks_exact(3).enumerate() {
            for &row in face {
                let slot = &mut tangent_faces[row as usize];
                if *slot == TRANSPORT_WITH_NORMAL
                    && tangent_basis(&result.vertices, face, row as usize).is_some()
                {
                    *slot = face_index as u32;
                }
            }
        }
    }
    refinement.tangent_faces = tangent_faces.retain(&mut plan_charge);
    // Static geometry drops the refinement on return. Render geometry keeps
    // it live through cache publication and subsequent deformation.
    if cage_charge.is_none() {
        plan_charge.transfer(output);
    }
    Ok(Baked { refinement, geometry: result })
}

/// Use the same material triangle in both poses to map directions in the
/// smooth tangent plane. Two independent edges capture both twist and shear.
fn tangent_basis(vertices: &[Vertex], face: &[u32], row: usize) -> Option<[glam::DVec3; 3]> {
    let vertex = &vertices[row];
    let normal = Vec3::from(vertex.NORMAL).as_dvec3().normalize_or_zero();
    let k = face.iter().position(|&corner| corner as usize == row)?;
    let edge = |offset: usize| {
        let other: &Vertex = &vertices[face[(k + offset) % 3] as usize];
        let edge = Vec3::from(other.POSITION).as_dvec3() - Vec3::from(vertex.POSITION).as_dvec3();
        edge - normal * normal.dot(edge)
    };
    let (u, v) = (edge(1), edge(2));
    (normal.dot(u.cross(v)) != 0.).then_some([u, v, normal])
}

fn transport_tangent(base: &[Vertex], posed: &[Vertex], face: Option<&[u32]>, row: usize) -> [f32; 4] {
    let tangent = base[row].TANGENT;
    let authored = Vec3::from_slice(&tangent[..3]);
    if let Some(face) = face
        && let Some([u, v, n]) = tangent_basis(base, face, row)
        && let Some([posed_u, posed_v, _]) = tangent_basis(posed, face, row)
    {
        let direction = authored.as_dvec3();
        let area = n.dot(u.cross(v));
        let mapped = (posed_u * n.dot(direction.cross(v)) + posed_v * n.dot(u.cross(direction))) / area;
        return mapped.normalize_or_zero().as_vec3().extend(tangent[3]).to_array();
    }
    let from = Vec3::from(base[row].NORMAL).normalize_or_zero();
    let to = Vec3::from(posed[row].NORMAL).normalize_or_zero();
    let direction = if from == Vec3::ZERO || to == Vec3::ZERO {
        authored
    } else {
        glam::Quat::from_rotation_arc(from, to) * authored
    };
    direction.extend(tangent[3]).to_array()
}

fn tangents(geometry: &mut crate::geometry::Geometry) {
    let mut t = vec![Vec3::ZERO; geometry.vertices.len()];
    let mut b = t.clone();
    tangent_frames(geometry, &mut t, &mut b);
}
fn tangent_frames(geometry: &mut crate::geometry::Geometry, t: &mut [Vec3], b: &mut [Vec3]) {
    for face in geometry.indices.chunks_exact(3) {
        let a = &geometry.vertices[face[0] as usize];
        let x = &geometry.vertices[face[1] as usize];
        let y = &geometry.vertices[face[2] as usize];
        let e1 = Vec3::from(x.POSITION) - Vec3::from(a.POSITION);
        let e2 = Vec3::from(y.POSITION) - Vec3::from(a.POSITION);
        let u1 = glam::Vec2::from(x.TEXCOORD_0) - glam::Vec2::from(a.TEXCOORD_0);
        let u2 = glam::Vec2::from(y.TEXCOORD_0) - glam::Vec2::from(a.TEXCOORD_0);
        let det = u1.perp_dot(u2);
        if det.abs() > f32::EPSILON {
            for &i in face {
                t[i as usize] += (e1 * u2.y - e2 * u1.y) / det;
                b[i as usize] += (e2 * u1.x - e1 * u2.x) / det;
            }
        }
    }
    for (i, v) in geometry.vertices.iter_mut().enumerate() {
        let n = Vec3::from(v.NORMAL);
        let tangent = (t[i] - n * n.dot(t[i])).normalize_or_zero();
        v.TANGENT = tangent
            .extend(if n.cross(tangent).dot(b[i]) < 0. {
                -1.
            } else {
                1.
            })
            .to_array();
    }
}

pub(crate) struct CpuDeform {
    pub(crate) base: Vec<Vertex>,
    refinement: Arc<Refinement>,
    influences: Vec<Influence>,
    morphs: Vec<[f32; 3]>,
}
impl CpuDeform {
    pub(crate) fn new(
        refinement: Arc<Refinement>,
        mut influences: Vec<Influence>,
        morphs: Vec<[f32; 3]>,
        joints: usize,
    ) -> Result<Self> {
        crate::deformation::normalize(&mut influences, refinement.positions.len(), 1, joints)
            .map_err(|_| anyhow::anyhow!("invalid subdivision skin weights"))?;
        Ok(Self {
            base: Vec::new(),
            refinement,
            influences,
            morphs,
        })
    }
    pub(crate) fn vertices(&self, matrices: &[Mat4], weights: &[f32]) -> Vec<Vertex> {
        let (positions, normals) = self.evaluate(matrices, weights);
        if positions.iter().copied().eq(self.base.iter().map(|v| v.POSITION)) {
            return self.base.clone();
        }
        let mut geometry = crate::geometry::Geometry::new(self.base.clone(), self.refinement.plan.indices.clone(), 1);
        for ((v,p),n) in geometry.vertices.iter_mut().zip(positions).zip(normals) {v.POSITION=p;v.NORMAL=n;}
        tangents(&mut geometry);
        for (row, &face) in self.refinement.tangent_faces.iter().enumerate() {
            if face != NO_AUTHORED_FRAME {
                let face = (face != TRANSPORT_WITH_NORMAL).then(|| {
                    let corner = face as usize * 3;
                    &geometry.indices[corner..corner + 3]
                });
                geometry.vertices[row].TANGENT = transport_tangent(&self.base, &geometry.vertices, face, row);
            }
        }
        geometry.vertices
    }
    pub(crate) fn evaluate(
        &self,
        matrices: &[Mat4],
        weights: &[f32],
    ) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let cage = crate::deformation::positions(&self.refinement.positions,
            &self.influences, 1, &self.morphs, matrices, weights);
        self.refinement.evaluate(&cage)
    }
}

/// Each frame slot owns its two-pose CPU results. Alias draws share the leader.
pub(crate) fn frame_resources(
    s: &InstalledScene,
    r: &Renderer,
    frames: &mut [Option<FrameDeform>],
) -> Vec<Option<wgpu::Buffer>> {
    let mut buffers: Vec<Option<wgpu::Buffer>> = Vec::with_capacity(s.draws.len());
    for (i, draw) in s.draws.iter().enumerate() {
        let Some(deform) = draw.deform.as_ref().filter(|d| d.cpu.is_some()) else {
            buffers.push(None);
            continue;
        };
        if deform.leader < i {
            buffers.push(buffers[deform.leader].clone());
            continue;
        }
        let morphs = crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some("frame subdivision poses"),
            size: deform.count as u64 * 3 * constants::MORPH_FLOATS as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame = frames[i].as_mut().unwrap();
        let pipeline = s.pipelines.deform_pipeline.get().unwrap();
        frame.bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CPU subdivision through deformation"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, deform.source.as_entire_binding()),
                entry(1, deform.influences.as_entire_binding()),
                entry(2, morphs.as_entire_binding()),
                entry(3, frame.params.as_entire_binding()),
                entry(4, frame.output.binding()),
                entry(5, frame.previous_params.as_entire_binding()),
                entry(6, frame.previous_output.binding()),
            ],
        });
        buffers.push(Some(morphs));
    }
    buffers
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_heap;
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    #[cfg(vork_private_tests)] // Uses private subdivision scenes.
    fn subdivision_fixture_frames_preserve_repeated_requests() -> Result<()> {
        let r = crate::test_renderer()?;
        for (name,source) in [
            ("skin",include_str!("../../../examples/subdivision-skin.json")), // export-example-private: cfg(vork_private_tests) fixture
            ("morph",include_str!("../../../examples/subdivision-deform.json")), // export-example-private: cfg(vork_private_tests) fixture
            ("hero",include_str!("../../../scenes/subdivision-hero.json")), // export-fixture-private: cfg(vork_private_tests)
        ] {
            let mut scene:serde_json::Value=vork_scene::v2::from_test_str(source)?;
            let resolution=scene["render"]["resolution"].as_array().unwrap();
            let width=(resolution[0].as_u64().unwrap()/4).max(32) as u32;
            let height=(resolution[1].as_u64().unwrap()/4).max(32) as u32;
            scene["render"]["resolution"]=serde_json::json!([width,height]);
            v2::replace_integrator(&mut scene,serde_json::json!({"integrator":"raster","samples":4,"fast_gi":null,"reflections":"environment"}));
            let installed=r.install(v2::from_test_value(scene)?,std::path::Path::new("."))?;
            let mut slot=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
            let mut images:std::collections::BTreeMap<u32,Vec<[f32;4]>>=std::collections::BTreeMap::new();
            for (index,time) in [0f32,0.25,0.,0.25].into_iter().enumerate() {
                slot.submit(&installed,&r,time)?;
                let output=slot.collect(&r)?;
                ensure!(output.rgba.chunks_exact(4).any(|pixel|pixel[..3].iter().any(|&value|value>100)),"{name}: fixture has no visible lit geometry");
                if let Some(expected)=images.get(&time.to_bits()) {
                    crate::test_linear::assert_linear_eq(output.linear_rgba.as_ref().unwrap(),expected);
                } else {images.insert(time.to_bits(),output.linear_rgba.clone().unwrap());}
                if let Some(directory)=std::env::var_os("GEOCHAIN_OUT") {
                    image::save_buffer(std::path::PathBuf::from(directory).join(format!("subdivision-{name}-{index}.png")),&output.rgba,width,height,image::ColorType::Rgba8)?;
                }
            }
        }
        Ok(())
    }

    /// A decoded single-cage scene: its buffers, source and cage geometry.
    fn decode_cage(geometry: serde_json::Value, carried: &[String]) -> Result<(tempfile::TempDir, v2::Scene, buffers::SceneBuffers, crate::geometry::Geometry)> {
        let document = serde_json::json!({"version":2,"nodes":[],"geometry":{"cage":geometry}});
        let dir = tempfile::tempdir()?;
        let scene = crate::decode_scene_document(&serde_json::to_vec(&document)?, &dir.path().join("scene.json"))?;
        let buffers = buffers::SceneBuffers::decode(&scene, dir.path())?;
        let cage = buffers::geometry_v2(&scene, "cage", &buffers, carried, 0, None)?;
        Ok((dir, scene, buffers, cage))
    }

    #[test]
    fn conflicting_welded_tangents_only_affect_rows_using_those_controls() -> Result<()> {
        use serde_json::json;

        for connected in [false, true] {
            let mut positions = vec![
                [0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                [1., 0., 0.], [2., 0., 0.], [2., 1., 0.], [1., 1., 0.],
            ];
            let mut indices = vec![0, 1, 2, 3, 4, 5, 6, 7];
            if connected {
                positions.extend([[3., 0., 0.], [3., 1., 0.]]);
                indices.extend([5, 8, 9, 6]);
            } else {
                positions.extend([[4., 0., 0.], [5., 0., 0.], [5., 1., 0.], [4., 1., 0.]]);
                indices.extend([8, 9, 10, 11]);
            }
            let uv: Vec<_> = positions.iter().enumerate().map(|(i, &[x, y, _])| {
                [if i >= 4 { x + 1. } else { x }, y]
            }).collect();
            let authored = [0., 1., 0., -1.];
            let mut tangents = vec![authored; positions.len()];
            tangents[4] = [1., 0., 0., 1.];
            tangents[7] = tangents[4];
            let mut input = json!({
                "attributes": {
                    "POSITION": {"type":"vec3", "data":positions},
                    "TEXCOORD_0": {"type":"vec2", "data":uv},
                    "TANGENT": {"type":"vec4", "data":tangents}
                },
                "indices": {"type":"u32", "data":indices},
                "face_vertex_counts": [4, 4, 4],
                "subdivision": {"render_levels": 2}
            });
            let count = positions.len();
            let influences = vec![Influence { JOINTS_0: [0; 4], WEIGHTS_0: [1., 0., 0., 0.] }; count];
            let morphs: Vec<_> = if connected {
                input["attributes"]["JOINTS_0"] = json!({"type":"uvec4", "data":vec![[0; 4]; count]});
                input["attributes"]["WEIGHTS_0"] = json!({"type":"vec4", "data":vec![[1., 0., 0., 0.]; count]});
                Vec::new()
            } else {
                let deltas: Vec<_> = positions.iter().map(|&[_, y, _]| [0.5 * y, 0., 0.]).collect();
                input["morphs"] = json!({"shear":{"POSITION":{"type":"vec3", "data":deltas}}});
                deltas
            };
            let bake = |input| -> Result<_> {
                let (_dir, scene, buffers, cage) = decode_cage(input, &[])?;
                prepare_within(Consumer::Host(u64::MAX), None, &buffers, &scene.geometry["cage"], cage)
            };
            let baked = bake(input.clone())?;
            let source = Baked {
                refinement: (**baked.refinement.as_ref().context("refined cage")?).clone(),
                geometry: baked.clone(),
            };
            let mut bytes = Vec::new();
            cache::encode(&source, &mut bytes)?;
            let room = Budget::new(usize::MAX);
            let mut retained = Phase::default().reserve(&room, "test pose cache")?;
            let cached = cache::decode(&bytes, &room, &mut retained)?;
            assert_eq!(cached.refinement.tangent_faces, source.refinement.tangent_faces);
            let mut cpu = CpuDeform::new(Arc::new(cached.refinement), influences.clone(), morphs.clone(), 1)?;
            cpu.base = cached.geometry.vertices;
            let identity = [Mat4::IDENTITY];
            let weights: &[f32] = if connected { &[] } else { &[0.] };
            for (posed, base) in cpu.vertices(&identity, weights).iter().zip(&baked.vertices) {
                assert_eq!(posed.TANGENT, base.TANGENT, "identity pose, connected={connected}");
            }
            let pose = |deform: &CpuDeform| {
                if connected {
                    deform.vertices(&[Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2)], &[])
                } else {
                    deform.vertices(&identity, &[1.])
                }
            };
            let posed = pose(&cpu);
            input["attributes"].as_object_mut().unwrap().remove("TANGENT");
            let derived = bake(input)?;
            assert_eq!(baked.indices, derived.indices);
            let mut uv_cpu = CpuDeform::new(
                Arc::clone(derived.refinement.as_ref().context("UV reference cage")?), influences, morphs, 1,
            )?;
            uv_cpu.base = derived.vertices.clone();
            let posed_uv = pose(&uv_cpu);
            let plan = &baked.refinement.as_ref().context("refined cage")?.plan;
            let posed_authored = if connected {
                -Vec3::X
            } else {
                Vec3::new(0.5, 1., 0.).normalize()
            };
            let (mut affected, mut unaffected) = (0, 0);
            for (row, vertex) in baked.vertices.iter().enumerate() {
                let stencil = &plan.stencils[row];
                assert!(stencil.iter().all(|&(control, _)| control != 4 && control != 7), "seam failed to weld");
                if stencil.iter().any(|&(control, weight)| matches!(control, 1 | 2) && weight != 0.) {
                    assert_eq!(vertex.TANGENT, derived.vertices[row].TANGENT, "connected={connected}, row {row}");
                    assert!(vertex.TANGENT[0] > 0.9, "expected a UV-derived frame");
                    assert_eq!(posed[row].TANGENT, posed_uv[row].TANGENT, "connected={connected}, row {row}");
                    affected += 1;
                } else {
                    assert!(
                        Vec3::from_slice(&vertex.TANGENT).abs_diff_eq(Vec3::Y, 1e-6) && vertex.TANGENT[3] == -1.,
                        "connected={connected}, row {row}: {:?}", vertex.TANGENT
                    );
                    assert!(
                        Vec3::from_slice(&posed[row].TANGENT).abs_diff_eq(posed_authored, 1e-5),
                        "connected={connected}, row {row}: {:?}, expected {posed_authored:?}", posed[row].TANGENT,
                    );
                    assert_eq!(posed[row].TANGENT[3], -1.);
                    unaffected += 1;
                }
            }
            assert!(affected > 0 && unaffected > 0, "connected={connected}");
        }
        Ok(())
    }

    #[test]
    fn split_standard_solids_stay_closed_through_subdivision() -> Result<()> {
        use serde_json::json;

        for builder in ["box", "cylinder"] {
            let mut scene: serde_json::Value =
                serde_json::from_str(&vork_std::evaluate(builder, r#"{"name":"cage"}"#)?)?;
            scene["version"] = json!(2);
            scene["nodes"] = json!([]);
            scene["geometry"]["cage"]["subdivision"] = json!({"render_levels": 2});
            for with_uv in [true, false] {
                if !with_uv {
                    scene["geometry"]["cage"]["attributes"].as_object_mut().unwrap().remove("TEXCOORD_0");
                }
                let dir = tempfile::tempdir()?;
                let document = crate::decode_scene_document(&serde_json::to_vec(&scene)?, &dir.path().join("scene.json"))?;
                let buffers = buffers::SceneBuffers::decode(&document, dir.path())?;
                let cage = buffers::geometry_v2(&document, "cage", &buffers, &[], 0, None)?;
                let baked = prepare_within(Consumer::Host(u64::MAX), None, &buffers, &document.geometry["cage"], cage)?;
                let (edges, degenerate) = crate::geometry::edge_uses(&baked.indices, |i| {
                    crate::geometry::weld_key(baked.vertices[i as usize].POSITION)
                });
                assert!(!degenerate && edges.values().all(|&use_| use_ == (2, 0)), "{builder}, UV {with_uv}");

                let mut charts = std::collections::HashMap::new();
                let mut split = false;
                for vertex in &baked.vertices {
                    let key = crate::geometry::weld_key(vertex.POSITION);
                    if let Some((uv, normal)) = charts.insert(key, (vertex.TEXCOORD_0, vertex.NORMAL)) {
                        split |= uv != vertex.TEXCOORD_0;
                        assert_eq!(normal, vertex.NORMAL, "{builder}");
                    }
                }
                assert_eq!(split, with_uv, "{builder}");
            }
        }
        Ok(())
    }

    #[test]
    fn baked_normals_match_undeformed_pose() -> Result<()> {
        let (_dir, scene, buffers, cage) = decode_cage(serde_json::json!({
            "attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[2,0,0],[0,3,1],[1,0,4]]}},
            "indices":{"type":"u32","data":[0,1,2,0,3,1,0,2,3,1,3,2]},
            "subdivision":{"render_levels":1}
        }), &[])?;
        let baked = prepare_within(Consumer::Host(u64::MAX), None, &buffers, &scene.geometry["cage"], cage)?;
        let refinement = baked.refinement.as_ref().context("refined cage")?;
        let (_, normals) = refinement.evaluate(&refinement.positions);
        for (vertex, normal) in baked.vertices.iter().zip(normals) {
            assert_eq!(vertex.NORMAL, normal);
        }
        Ok(())
    }

    #[test]
    fn cache_publication_accounts_for_live_bake_refinement() -> Result<()> {
        let indices = [0,1,2,0,3,1,0,2,3,1,3,2];
        let (_, scene, buffers, cage) = decode_cage(serde_json::json!({
            "attributes":{"POSITION":{"type":"vec3","data":[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]}},
            "indices":{"type":"u32","data":indices},
            "subdivision":{"render_levels":2,"use_limit_surface":false}
        }), &[])?;
        let source = &scene.geometry["cage"];
        let limit = 1 << 20;
        let room = Budget::new(limit);
        let admit = bake_admission(&room, CageSizes::of(&buffers, source, &cage));
        let mut output = Phase::default().reserve(&room, "test output")?;
        let baked = bake(&buffers, source, cage, indices.as_slice().into(), &admit,
            Consumer::Host(limit as u64), &mut output, None)?;
        let geometry = &baked.geometry;
        let mesh_bytes = std::mem::size_of_val(&geometry.vertices[..])
            + std::mem::size_of_val(&geometry.indices[..])
            + std::mem::size_of_val(&geometry.primitive_ids[..]);
        let mut encoded = Vec::new();
        cache::encode(&baked, &mut encoded)?;
        let mut other = Phase::default().reserve(&room, "other live data")?;
        other.acquire_bytes("other live data", limit - mesh_bytes - encoded.len())?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("bake");
        let error = cache::write(&path, &baked, &room).expect_err("live refinement must consume headroom");
        assert!(matches!(error.downcast_ref::<vork_limits::host::Error>(),
            Some(vork_limits::host::Error::Capacity { .. })));
        drop(other);
        cache::write(&path, &baked, &room)?;
        Ok(())
    }

    /// Measure the normal bake with its input allocations already live.
    fn admitted(buffers: &buffers::SceneBuffers, source: &v2::Geometry, cage: &crate::geometry::Geometry) -> Result<u64> {
        let input = cage.clone();
        let (baked, peak) = test_heap::peak(|| prepare_within(Consumer::Host(u64::MAX), None, buffers, source, input));
        drop(baked?);
        Ok(peak)
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    mod process_heap {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../vork-mesh/tests/support/host-allocation/measure.rs"));
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn cached_subdivision_fits_its_measured_boundary() {
        process_heap::isolated(concat!(module_path!(), "::cached_subdivision_fits_its_measured_boundary")
            .split_once("::").unwrap().1, |heap| {
            let (_, scene, buffers, cage) = decode_cage(serde_json::json!({
                "attributes":{"POSITION":{"type":"vec3","data":[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]}},
                "indices":{"type":"u32","data":[0,1,2,0,3,1,0,2,3,1,3,2]},
                "subdivision":{"render_levels":2,"use_limit_surface":false}
            }), &[]).unwrap();
            let mut geometry = prepare_within(Consumer::Host(u64::MAX), None, &buffers, &scene.geometry["cage"], cage).unwrap();
            let refinement = Arc::try_unwrap(geometry.refinement.take().unwrap()).ok().unwrap();
            let source = Baked { geometry, refinement };
            let mut bytes = Vec::new();
            cache::encode(&source, &mut bytes).unwrap();
            let run = |limit| {
                let room = Budget::new(limit);
                let mut retained = Phase::default().reserve(&room, "test cache result")?;
                let result = cache::decode(&bytes, &room, &mut retained)?;
                assert_eq!(result.geometry.indices, source.geometry.indices);
                assert_eq!(result.refinement.plan.stencils, source.refinement.plan.stencils);
                Ok::<_, anyhow::Error>(retained.bytes())
            };
            let baseline = heap.baseline();
            let planned = run(usize::MAX).unwrap();
            let (live, peak) = heap.read();
            assert_eq!(live, baseline);
            assert_eq!(peak - baseline, planned);
            assert_eq!(run(planned).unwrap(), planned);
            assert!(run(planned - 1).is_err());
        });
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn spatial_control_plan_fits_its_measured_boundary() {
        process_heap::isolated(
            concat!(module_path!(), "::spatial_control_plan_fits_its_measured_boundary")
                .split_once("::").unwrap().1,
            |heap| {
                let tet = [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2];
                let (_dir, scene, buffers, cage) = decode_cage(serde_json::json!({
                    "attributes":{"POSITION":{"type":"vec3","data":[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]}},
                    "indices":{"type":"u32","data":tet},"subdivision":{"render_levels":2,"use_limit_surface":false}
                }), &[]).unwrap();
                let run = |bytes| control_plan(&buffers, &scene.geometry["cage"], &cage, &tet, &plan_admission(&Budget::new(usize::try_from(bytes).unwrap_or(usize::MAX))));
                let baseline = heap.baseline();
                let result = run(u64::MAX).unwrap();
                let (live, peak) = heap.read();
                assert!(peak >= live && live > baseline);
                drop(result);
                assert_eq!(heap.read().0, baseline);
                let bytes = (peak - baseline) as u64;
                drop(run(bytes).unwrap());
                let refused = run(bytes - 1).err().expect("one byte below the peak");
                assert!(refused.is::<Refused>(), "{refused:#}");
                drop(refused);
                assert_eq!(heap.read().0, baseline);
            },
        );
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn static_bake_fits_its_measured_boundary() {
        process_heap::isolated(
            concat!(module_path!(), "::static_bake_fits_its_measured_boundary")
                .split_once("::").unwrap().1,
            |heap| {
                let (n, m) = (8, 5);
                let (positions, uv, quads, _) = seamed_torus(n, m);
                let (_dir, mut scene, buffers, cage) = decode_cage(serde_json::json!({
                    "attributes":{"POSITION":{"type":"vec3","data":positions},"TEXCOORD_0":{"type":"vec2","data":uv}},
                    "indices":{"type":"u32","data":quads}, "face_vertex_counts":vec![4; (n*m) as usize],
                    "subdivision":{"render_levels":2,"use_limit_surface":false}
                }), &[]).unwrap();
                let run = |input, bytes| prepare_within(Consumer::Host(bytes), None, &buffers, &scene.geometry["cage"], input);
                let baseline = heap.baseline();
                let input = cage.clone();
                let entry = heap.baseline();
                let baked = run(input, u64::MAX).unwrap();
                let (_, high) = heap.read();
                assert!(baked.refinement.as_ref().unwrap().plan.stencils.len() > (n * m * 16) as usize);
                drop(baked);
                assert_eq!(heap.read().0, baseline);
                let bytes = (high - entry) as u64;
                drop(run(cage.clone(), bytes).unwrap());
                let refused = run(cage.clone(), bytes - 1).err().expect("one byte below peak");
                assert!(refused.is::<Refused>(), "{refused:#}");
                assert!(refused.to_string().contains("use at most level 1"), "{refused}");
                drop(refused);
                assert_eq!(heap.read().0, baseline);
                scene.geometry.get_mut("cage").unwrap().subdivision.as_mut().unwrap().render_levels = 1;
                // Mutating `scene` via DerefMut invalidates its pre-baseline cached solver admission.
                let baseline = heap.baseline();
                drop(prepare_within(Consumer::Host(bytes - 1), None, &buffers, &scene.geometry["cage"], cage.clone()).unwrap());
                assert_eq!(heap.read().0, baseline);
            },
        );
    }

    /// A torus of `n` by `m` quads over a vertex grid that repeats its
    /// first row and column with the same positions, so the UV seams split
    /// vertices that the plan welds back together.
    fn seamed_torus(n: u32, m: u32) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>, Vec<u32>) {
        let mut positions = Vec::new();
        let mut uv = Vec::new();
        for i in 0..=n {
            for j in 0..=m {
                let (u, v) = ((i % n) as f32 / n as f32 * std::f32::consts::TAU, (j % m) as f32 / m as f32 * std::f32::consts::TAU);
                let ring = 2. + v.cos();
                positions.push([ring * u.cos(), v.sin(), ring * u.sin()]);
                uv.push([i as f32 / n as f32, j as f32 / m as f32]);
            }
        }
        let grid = |i: u32, j: u32| i * (m + 1) + j;
        let (mut quads, mut triangles) = (Vec::new(), Vec::new());
        for i in 0..n {
            for j in 0..m {
                let q = [grid(i, j), grid(i, j + 1), grid(i + 1, j + 1), grid(i + 1, j)];
                quads.extend(q);
                triangles.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
            }
        }
        (positions, uv, quads, triangles)
    }

    /// A bake fits its measured peak. One byte below, earlier phases may
    /// run, but the entire refusal path must stay within that budget. A
    /// UV-seamed quad torus with an attribute and authored tangents, welded
    /// across both seams; a
    /// triangle torus refined to its limit surface; and a bilinear one.
    #[test]
    fn a_host_bake_takes_no_more_memory_than_its_admission() -> Result<()> {
        use serde_json::json;
        let (n, m) = (16u32, 8u32);
        let (positions, uv, quads, triangles) = seamed_torus(n, m);
        let temperature: Vec<f32> = (0..=n).flat_map(|i| (0..=m).map(move |_| (i % n) as f32)).collect();
        let cases = [
            ("seamed quads", json!({"attributes":{"POSITION":{"type":"vec3","data":positions},
                "TEXCOORD_0":{"type":"vec2","data":uv},"temperature":{"type":"f32","data":temperature},
                "TANGENT":{"type":"vec4","data":vec![[1., 0., 0., 1.]; positions.len()]}},
                "indices":{"type":"u32","data":quads},"face_vertex_counts":vec![4; (n * m) as usize],
                "subdivision":{"render_levels":4}})),
            ("limit triangles", json!({"attributes":{"POSITION":{"type":"vec3","data":positions}},
                "indices":{"type":"u32","data":triangles},
                "subdivision":{"render_levels":4,"use_limit_surface":true}})),
            ("bilinear quads", json!({"attributes":{"POSITION":{"type":"vec3","data":positions},
                "TEXCOORD_0":{"type":"vec2","data":uv}},
                "indices":{"type":"u32","data":quads},"face_vertex_counts":vec![4; (n * m) as usize],
                "subdivision":{"render_levels":4,"subdivision_type":"simple"}})),
        ];
        for (name, geometry) in cases {
            let seamed = geometry["attributes"].get("TEXCOORD_0").is_some();
            let carried: Vec<String> = geometry["attributes"].get("temperature").map(|_| "temperature".into()).into_iter().collect();
            let (_dir, scene, buffers, cage) = decode_cage(geometry, &carried)?;
            let source = &scene.geometry["cage"];
            assert_eq!(cage.attributes.len(), carried.len(), "{name}: carried attributes");
            let admitted = admitted(&buffers, source, &cage)?;
            let input = cage.clone();
            let (baked, peak) = test_heap::peak(|| prepare_within(Consumer::Host(admitted), None, &buffers, source, input));
            let baked = baked?;
            assert!(baked.vertices.len() > 30_000, "{name}: {} refined vertices", baked.vertices.len());
            eprintln!("{name}: {} refined vertices; the bake held {peak} bytes; admission counted {admitted}", baked.vertices.len());
            assert!(peak <= admitted, "{name}: the bake held {peak} bytes; admission counted {admitted}");
            if seamed {
                // Both seams were welded: no stencil reads the repeated last
                // row or column, and the split rows share their positions.
                let refinement = baked.refinement.as_ref().context("a refined cage")?;
                let repeated = |v: u32| v / (m + 1) == n || v % (m + 1) == m;
                assert!(refinement.plan.stencils.iter().flatten().all(|&(v, _)| !repeated(v)), "{name}: a seam was not welded");
                let mut rows: Vec<_> = baked.vertices.iter().map(|v| (crate::geometry::weld_key(v.POSITION), v.TEXCOORD_0.map(f32::to_bits))).collect();
                let all = rows.len();
                rows.sort_unstable();
                rows.dedup_by_key(|row| row.0);
                assert!(rows.len() < all, "{name}: no UV seam split a welded row");
            }
            let input = cage.clone();
            let (refused, held) = test_heap::peak(|| prepare_within(Consumer::Host(admitted - 1), None, &buffers, source, input));
            let refused = refused.err().context("a budget a byte short admitted the bake")?.to_string();
            assert!(refused.contains("bytes of host memory"), "{name}: {refused}");
            assert!(held < admitted, "{name}: refused after holding {held} of {admitted} bytes");
        }
        Ok(())
    }

    /// Deciding whether to refuse a bake never takes the memory it would
    /// refuse: at every budget below what a welded, seamed cage is admitted
    /// with, the refusal holds no more heap than the budget and its message.
    #[test]
    fn a_refusal_holds_no_more_than_its_budget() -> Result<()> {
        use serde_json::json;
        let (n, m) = (48u32, 32u32);
        let (positions, uv, quads, _) = seamed_torus(n, m);
        let (_dir, scene, buffers, cage) = decode_cage(json!({"attributes":{"POSITION":{"type":"vec3","data":positions},
            "TEXCOORD_0":{"type":"vec2","data":uv}},
            "indices":{"type":"u32","data":quads},"face_vertex_counts":vec![4; (n * m) as usize],
            "crease_edge":[{"vertices":[0, 1],"crease":2.0}],
            "subdivision":{"render_levels":1}}), &[])?;
        let source = &scene.geometry["cage"];
        let admitted = admitted(&buffers, source, &cage)?;
        let mut refusals = 0;
        for step in 0..64u32 {
            let budget = admitted * u64::from(step) / 64;
            let input = cage.clone();
            let (decision, held) = test_heap::peak(|| prepare_within(Consumer::Host(budget), None, &buffers, source, input));
            let refused = decision.err().with_context(|| format!("budget {budget} of {admitted} admitted the bake"))?;
            ensure!(refused.is::<Refused>(), "{refused:#}");
            // Beside the budget, only the refusal's own message.
            assert!(held <= budget + 4096, "refusing within {budget} bytes held {held}: {refused}");
            refusals += 1;
        }
        assert_eq!(refusals, 64);
        Ok(())
    }

    /// Control planning's own copies are admitted before they are made: a
    /// small seamed cage with a thousand vertex attributes and a long,
    /// repeated crease list holds no more than its budget and the refusal's
    /// message at any budget; with room enough it bakes, welding the
    /// repeated crease into one.
    #[test]
    fn planning_declarations_are_admitted_before_they_are_copied() -> Result<()> {
        use serde_json::json;
        let (n, m) = (8u32, 4u32);
        let (positions, uv, quads, _) = seamed_torus(n, m);
        let mut attributes = serde_json::Map::new();
        attributes.insert("POSITION".into(), json!({"type":"vec3","data":positions}));
        attributes.insert("TEXCOORD_0".into(), json!({"type":"vec2","data":uv}));
        for k in 0..1000 {
            let values: Vec<f32> = (0..=n).flat_map(|i| (0..=m).map(move |_| (i % n + k) as f32)).collect();
            attributes.insert(format!("a{k}"), json!({"type":"f32","data":values}));
        }
        let (_dir, mut scene, buffers, cage) = decode_cage(json!({"attributes":attributes,
            "indices":{"type":"u32","data":quads},"face_vertex_counts":vec![4; (n * m) as usize],
            "subdivision":{"render_levels":1}}), &[])?;
        let source = scene.geometry.get_mut("cage").context("cage")?;
        source.crease_edge = vec![v2::EdgeCrease { vertices: [0, 1], crease: 2. }; 100_000];
        let copied = 100_000 * size_of::<([u32; 2], f32)>() as u64;
        let mut refusals = 0;
        for step in 0..=64u64 {
            let budget = copied * 2 * step / 64;
            let input = cage.clone();
            let (decision, held) = test_heap::peak(|| prepare_within(Consumer::Host(budget), None, &buffers, source, input));
            let outcome = match decision {
                Ok(_) => "baked".to_string(),
                Err(error) if error.is::<Refused>() => {
                    refusals += 1;
                    error.to_string()
                }
                Err(error) => return Err(error),
            };
            assert!(held <= budget + 4096, "deciding within {budget} bytes held {held}: {outcome}");
        }
        assert!(refusals >= 32, "only {refusals} of 65 budgets refused");
        prepare_within(Consumer::Host(64 << 20), None, &buffers, source, cage)?;
        Ok(())
    }

    /// A large, shallow cage under a small budget is refused from its sizes
    /// alone, before any cage-sized table is built.
    #[test]
    fn a_large_shallow_cage_is_refused_before_it_is_read() -> Result<()> {
        use serde_json::json;
        let (n, m) = (400u32, 400u32);
        let id = |i: u32, j: u32| i * (m + 1) + j;
        let positions: Vec<[f32; 3]> = (0..=n).flat_map(|i| (0..=m).map(move |j| [i as f32, 0., j as f32])).collect();
        let uv: Vec<[f32; 2]> = positions.iter().map(|p| [p[0], p[2]]).collect();
        let quads: Vec<u32> = (0..n).flat_map(|i| (0..m).flat_map(move |j| [id(i, j), id(i, j + 1), id(i + 1, j + 1), id(i + 1, j)])).collect();
        let (_dir, scene, buffers, cage) = decode_cage(json!({"attributes":{"POSITION":{"type":"vec3","data":positions},
            "TEXCOORD_0":{"type":"vec2","data":uv}},
            "indices":{"type":"u32","data":quads},"face_vertex_counts":vec![4; (n * m) as usize],
            "subdivision":{"render_levels":1}}), &[])?;
        let budget = 16 << 20;
        let (refused, held) = test_heap::peak(|| prepare_within(Consumer::Host(budget), None, &buffers, &scene.geometry["cage"], cage));
        let refused = refused.err().context("a 16 MiB host admitted a 160,000-quad bake")?;
        assert!(refused.to_string().contains("needs at least"), "{refused:#}");
        assert!(refused.to_string().contains("use at most level 0"), "{refused:#}");
        assert!(held < budget / 64, "refused after holding {held} bytes of a {budget}-byte budget");
        // A draw overflow still has to consider the host budget when suggesting a level.
        let mut source = scene.geometry["cage"].clone();
        source.subdivision.as_mut().unwrap().render_levels = 16;
        let cage = buffers::geometry_v2(&scene, "cage", &buffers, &[], 0, None)?;
        let (refused, held) = test_heap::peak(|| prepare_within(Consumer::Host(budget), None, &buffers, &source, cage));
        let error = refused.err().context("admitted a draw exceeding u32")?.to_string();
        assert!(error.contains("topology/draw u32 index limit") && error.contains("use at most level 0"), "{error}");
        assert!(held < budget / 64, "draw refusal allocated {held} bytes");
        Ok(())
    }

    #[test]
    fn level_nine_quad_cube_checks_host_memory_before_refinement() -> Result<()> {
        let (_dir, scene, buffers, cage) = decode_cage(serde_json::json!({
            "attributes":{"POSITION":{"type":"vec3","data":[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]}},
            "indices":{"type":"u32","data":[0,3,2,1,4,5,6,7,0,1,5,4,2,3,7,6,1,2,6,5,0,4,7,3]},
            "face_vertex_counts":[4,4,4,4,4,4], "subdivision":{"render_levels":9}
        }), &[])?;
        let (decision,peak) = test_heap::peak(|| prepare_within(Consumer::Host(64<<20),None,&buffers,&scene.geometry["cage"],cage));
        let error = decision.err().context("level nine exceeded its host budget")?.to_string();
        assert!(error.contains("use at most level"), "{error}");
        assert!(peak < 64<<20);
        Ok(())
    }

    /// A CPU bake is bounded by the host memory it takes, not by what a device
    /// could bind: a level-11 tetrahedron's positions exceed every adapter's
    /// baseline binding, but its bake fits a host with the memory for it, and
    /// a smaller host refuses it before baking.
    #[test]
    fn cpu_subdivision_is_bounded_by_host_memory_not_device_limits() -> Result<()> {
        use serde_json::json;
        let tet = [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2];
        let (vertices, indices) = Plan::refined_counts(4, &tet, None, 11)?;
        let limits = wgpu::Limits::default();
        assert!(vertices * 12 > u64::from(limits.max_storage_buffer_binding_size));
        let device = admit_device(&limits, vertices, indices).expect_err("past the baseline binding");
        assert!(device.is::<crate::gpu_memory::DeviceLimit>(), "{device:#}");
        assert!(device.to_string().starts_with("subdivision positions "), "{device:#}");
        let (_dir, scene, buffers, cage) = decode_cage(json!({
            "attributes":{"POSITION":{"type":"vec3","data":[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]}},
            "indices":{"type":"u32","data":tet},"subdivision":{"render_levels":11}}), &[])?;
        let source = &scene.geometry["cage"];
        let start = std::time::Instant::now();
        let host = prepare_within(Consumer::Host(1 << 30), None, &buffers, source, cage.clone())
            .err().context("past a 1 GiB host")?;
        let host = format!("{host:#}");
        // Before the seam search the floor allows coincident control rows to join.
        let least = Least::new(0, tet.len(), 4, 11);
        assert!(host.contains(&format!("bytes of host memory for at least {} vertices and {indices} triangle indices; 1073741824 bytes are available", least.vertices)), "{host}");
        // The same cage at level ten passes all planning and bake reservations in 1 GiB.
        assert!(host.contains("use at most level 10"), "{host}");
        assert!(start.elapsed() < std::time::Duration::from_secs(1), "refused after {:?}", start.elapsed());
        // A 64 GiB host admits it: its least, and the plan it counts.
        let room = Budget::new(64 << 30);
        let admit = bake_admission(&room, CageSizes::of(&buffers, source, &cage));
        admit.least(&Least::new(4, tet.len(), 4, 11))?;
        let layout = Layout::new(4, &tet, None, &[], 11, false, false, &[])?;
        assert_eq!((layout.vertices, layout.indices), (vertices, indices));
        Ok(())
    }

    #[test]
    fn crease_validation_uses_the_decoded_file_length() -> Result<()> {
        use serde_json::json;
        let dir = tempfile::tempdir()?;
        let points = [[0f32,0.,0.], [1.,0.,0.], [1.,1.,0.], [0.,1.,0.],
                      [1.,0.,0.], [2.,0.,1.], [2.,1.,1.], [1.,1.,0.]];
        std::fs::write(dir.path().join("positions.bin"), points.iter().flatten()
            .flat_map(|p| p.to_le_bytes()).collect::<Vec<_>>())?;
        let document = json!({"version":2,"nodes":[],"geometry":{"cage":{
            "attributes":{"POSITION":{"type":"vec3","file":"positions.bin"},
                "TEXCOORD_0":{"type":"vec2","data":[[0,0],[1,0],[1,1],[0,1],[0,0],[1,0],[1,1],[0,1]]}},
            "face_vertex_counts":[4,4],"subdivision":{"render_levels":1}
        }}});
        let scene = crate::decode_scene_document(&serde_json::to_vec(&document)?, &dir.path().join("scene.json"))?;
        let buffers = buffers::SceneBuffers::decode(&scene, dir.path())?;
        let mut cage = buffers::geometry_v2(&scene, "cage", &buffers, &[], 0, None)?;
        cage.vertex_ids = vec![0, 1, 2, 3, 1, 4, 5, 2];
        let mut source = scene.geometry["cage"].clone();
        source.crease_edge.push(v2::EdgeCrease { vertices: [0, points.len() as u32], crease: 1. });
        let error = control_plan(&buffers, &source, &cage, &(0..8).collect::<Vec<_>>(), &plan_admission(&Budget::new(usize::MAX)))
            .err().expect("out-of-range crease");
        assert!(error.to_string().contains("invalid crease edge"), "{error:#}");
        Ok(())
    }

    #[test]
    fn query_bounds_match_the_render_cage_on_touching_patches() -> Result<()> {
        use serde_json::json;
        let document = json!({"version":2, "nodes":[
            {"type":"mesh","name":"patches","geometry":"cage"},
            {"type":"camera","name":"view"}
        ],"geometry":{"cage":{"attributes":{
            "POSITION":{"type":"vec3","data":[[-2,0,0],[0,0,2],[0,1,2],[-2,1,0],
                                              [0,0,2],[3,0,-1],[3,1,-1],[0,1,2]]},
            "TEXCOORD_0":{"type":"vec2","data":[[0,0],[1,0],[1,1],[0,1],
                                                 [1,0],[2,0],[2,1],[1,1]]}},
            "face_vertex_counts":[4,4],"subdivision":{"render_levels":2}
        }}});
        let dir = tempfile::tempdir()?;
        let scene = crate::decode_scene_document(&serde_json::to_vec(&document)?, &dir.path().join("scene.json"))?;
        let buffers = buffers::SceneBuffers::decode(&scene, dir.path())?;
        let cage = buffers::geometry_v2(&scene, "cage", &buffers, &[], 0, None)?;
        let (plan, _) = control_plan(&buffers, &scene.geometry["cage"], &cage, &(0..8).collect::<Vec<_>>(), &plan_admission(&Budget::new(usize::MAX)))?;
        let points = plan.evaluate(&cage.vertices.iter().map(|v| v.POSITION).collect::<Vec<_>>());
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &index in &plan.indices {
            let point = Vec3::from(points[index as usize]);
            lo = lo.min(point);
            hi = hi.max(point);
        }
        let answer = crate::ask::scene(scene, dir.path(), &json!([{"node":"patches","read":"bounds","at":0}]))?;
        assert_eq!(answer[0], json!([lo.to_array(), hi.to_array()]));
        Ok(())
    }

    #[test]
    fn authored_uv_seam_stays_joined() -> Result<()> {
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/audit110-seam.json");
        let scene = crate::load_scene_document(&file)?;
        let buffers = buffers::SceneBuffers::decode(&scene, file.parent().unwrap())?;
        let cage = buffers::geometry_v2(&scene, "strip", &buffers, &[], 0, None)?;
        assert!(cage.vertex_ids.is_empty());
        let (plan, uv) = control_plan(&buffers, &scene.geometry["strip"], &cage, &(0..8).collect::<Vec<_>>(), &plan_admission(&Budget::new(usize::MAX)))?;
        let positions: Vec<_> = cage.vertices.iter().map(|v| v.POSITION).collect();
        let points = plan.evaluate(&positions);
        let normals = plan.normals(&points);

        // The same folded strip authored with six points, shared indices and no UV channel.
        let shared = Plan::new(6, &[0, 1, 2, 3, 1, 4, 5, 2], Some(&[4, 4]), &[], 2, false, true)?;
        let expected = shared.evaluate(&[0, 1, 2, 3, 5, 6].map(|row| positions[row]));
        let expected_normals = shared.normals(&expected);
        let mut seam_points = 0;
        for (point, normal) in expected.iter().zip(expected_normals) {
            let rows: Vec<_> = points.iter().enumerate()
                .filter_map(|(row, p)| (p == point).then_some(row)).collect();
            assert!(!rows.is_empty(), "missing shared-strip point {point:?}");
            for &row in &rows {
                assert!((Vec3::from(normals[row]) - Vec3::from(normal)).length() < 1e-5);
            }
            if let [a, b] = rows[..] {
                let [u, v] = uv[0][a];
                let [other_u, other_v] = uv[0][b];
                assert!((u - other_u).abs() > 0.5 && (v - other_v).abs() < 1e-5);
                seam_points += 1;
            } else {
                assert_eq!(rows.len(), 1);
            }
        }
        assert_eq!(seam_points, 5);
        assert_eq!(points.len(), expected.len() + seam_points);
        Ok(())
    }

    #[test]
    fn uv_seams_share_refined_positions_and_normals() -> Result<()> {
        let positions = vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [1., 0., 0.],
            [2., 0., 1.],
            [2., 1., 1.],
            [1., 1., 0.],
        ];
        let indices: Vec<_> = (0..8).collect();
        let uv = positions
            .iter()
            .enumerate()
            .map(|(i, p)| [[p[0] + if i < 4 { 0. } else { 10. }, p[1]], [p[0], p[1]]])
            .collect();
        let mut geometry =
            crate::geometry::Geometry::channels(positions.clone(), vec![[0.; 3]; 8], uv, vec![], 3);
        // Explicitly distinct control points retain their boundary even with matching streams.
        geometry.vertex_ids = (0..8).collect();
        let room = Budget::new(usize::MAX);
        let admission = plan_admission(&room);
        let (disconnected, _, _) = cage_output::<BuiltCage>(&geometry, &indices, Some(&[4, 4]), &[],
            2, false, true, |_, _| true, &admission, &mut Phase::default().reserve(&admission.room, "test plan")?)?;
        let reference = Plan::new(8, &indices, Some(&[4, 4]), &[], 2, false, true)?;
        assert_eq!(disconnected.evaluate(&positions), reference.evaluate(&positions));
        // A split operation can identify the two rows derived from each original endpoint.
        geometry.vertex_ids = vec![0, 1, 2, 3, 1, 4, 5, 2];
        for (levels, simple, limit) in [(1, true, false), (2, false, false), (2, false, true)] {
            let (plan, uv, _) = cage_output::<BuiltCage>(
                &geometry,
                &indices,
                Some(&[4, 4]),
                &[],
                levels,
                simple,
                limit,
                |_, _| true,
                &admission, &mut Phase::default().reserve(&admission.room, "test plan")?,
            )?;
            let welded = Plan::new(
                6,
                &[0, 1, 2, 3, 1, 4, 5, 2],
                Some(&[4, 4]),
                &[],
                levels,
                simple,
                limit,
            )?;
            let expected = welded.evaluate(
                &positions
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &p)| (i != 4 && i != 7).then_some(p))
                    .collect::<Vec<_>>(),
            );
            let positions = plan.evaluate(&positions);
            let normals = plan.normals(&positions);
            let mut seam_pairs = 0;
            for (i, p) in positions.iter().enumerate() {
                assert!(expected.contains(p));
                for (j, _) in positions[..i].iter().enumerate().filter(|(_, q)| *q == p) {
                    assert_eq!(normals[i], normals[j]);
                    assert_eq!(uv[1][i], uv[1][j]);
                    assert!((uv[0][i][0] - uv[0][j][0]).abs() > 9.);
                    seam_pairs += 1;
                }
            }
            assert_eq!(seam_pairs, (1 << levels) + 1);
            assert_eq!(plan.primitive_ids, welded.primitive_ids);
        }
        let (unjoined, uv, _) = cage_output::<BuiltCage>(
            &geometry,
            &indices,
            Some(&[4, 4]),
            &[],
            1,
            true,
            false,
            |a, b| a == b,
            &admission, &mut Phase::default().reserve(&admission.room, "test plan")?,
        )?;
        assert_eq!(unjoined.stencils.len(), 18);
        assert!(uv.is_empty());
        Ok(())
    }

    #[test]
    fn subdivision_follows_skinning_and_morphs() -> Result<()> {
        let p = vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        let refinement = Arc::new(Refinement {
            plan: Plan::new(4, &[0, 1, 2, 3], Some(&[4]), &[], 1, true, false)?,
            positions: p,
            input_indices: vec![0,1,2,3],
            input_faces: Some(vec![4]),
            input_vertex_ids: Vec::new(),
            uv: vec![[0.; 2]; 9],
            tangent_faces: Vec::new(),
        });
        let influences = (0..4)
            .map(|i| Influence {
                JOINTS_0: [if i == 1 || i == 2 { 1 } else { 0 }; 4],
                WEIGHTS_0: [1., 0., 0., 0.],
            })
            .collect();
        let cpu = CpuDeform::new(
            refinement,
            influences,
            vec![[0., 0., 0.], [0., 0., 0.], [0., 0.4, 0.], [0., 0., 0.]],
            2,
        )?;
        let (positions, _) = cpu.evaluate(
            &[
                Mat4::IDENTITY,
                Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2),
            ],
            &[1.],
        );
        assert!(
            positions
                .iter()
                .any(|p| Vec3::from(*p).abs_diff_eq(Vec3::new(0., 0.6, -0.5), 1e-6)),
            "subdivide the deformed cage, rather than skinning interpolated bind vertices"
        );
        Ok(())
    }
}
