//! Unstable, internal: all Rust APIs in this crate are free to change.
//!
//! CPU Catmull–Clark stencils. Topology is planned once; positions may be deformed
//! before evaluation, matching a Subdivision Surface after an Armature modifier.
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use vork_limits::host::{Array, Budget, Phase, Reservation};
use serde::{Deserialize, Serialize};

mod support;

type Stencil = Vec<(u32, f32)>;
#[derive(Clone, Serialize, Deserialize)]
pub struct Plan {
    pub stencils: Vec<Stencil>,
    pub indices: Vec<u32>,
    /// Original control-face ordinal for each output triangle.
    pub primitive_ids: Vec<u32>,
    pub normal_vertices: Vec<u32>,
}
/// One normal row for each connected smooth fan, independent of UV splits.
pub struct CornerNormals {
    pub rows: Vec<usize>,
    count: usize,
    bilinear: bool,
}

impl CornerNormals {
    fn new<'a>(
        room: &'a Budget,
        retained: &mut Reservation<'a>,
        level: opensubdiv_rs::far::TopologyLevel<'_>,
        faces: &[u32],
        simple: bool,
    ) -> Result<Self> {
        // Uniform refinement emits quads, each triangulated as (0,1,2), (0,2,3).
        let mut parents = room.array("subdivision normal fan parents", 4 * level.num_faces(), |i| i)?;
        for edge in 0..level.num_edges() {
            let &[a, b] = level.edge_faces(edge) else {
                continue;
            };
            let (a, b) = (a as usize, b as usize);
            if (simple && faces[2 * a] != faces[2 * b])
                || (!simple && opensubdiv_rs::sdc::Crease::is_infinite(level.edge_sharpness(edge)))
            {
                continue;
            }
            for vertex in level.edge_vertices(edge) {
                let corner = |face| {
                    4 * face + level.face_vertices(face).iter().position(|&v| v == vertex).unwrap()
                };
                let a = fan_root(&mut parents, corner(a));
                let b = fan_root(&mut parents, corner(b));
                parents[a.max(b)] = a.min(b);
            }
        }
        for i in 0..parents.len() {
            // A parent always has a lower index, so it already names its root.
            parents[i] = parents[parents[i]];
        }
        let mut count = 0;
        for i in 0..parents.len() {
            parents[i] = if parents[i] == i {
                count += 1;
                count - 1
            } else {
                parents[parents[i]]
            };
        }
        let mut rows = room.buffer("subdivision triangle normal rows", 6 * level.num_faces())?;
        for q in parents.chunks_exact(4) {
            rows.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
        }
        Ok(Self { rows: rows.retain(retained), count, bilinear: simple })
    }

    pub fn evaluate(&self, positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
        let mut normals = vec![Vec3::ZERO; self.count];
        let position = |index| Vec3::from(positions[index as usize]);
        if self.bilinear {
            // The two patch edges at a corner give the bilinear derivatives.
            // The triangulation diagonal is irrelevant to that normal.
            for (indices, rows) in indices.chunks_exact(6).zip(self.rows.chunks_exact(6)) {
                let quad = [0, 1, 2, 5].map(|i| position(indices[i]));
                for (corner, row) in [0, 1, 2, 5].map(|i| rows[i]).into_iter().enumerate() {
                    let next = quad[(corner + 1) % 4] - quad[corner];
                    let previous = quad[(corner + 3) % 4] - quad[corner];
                    normals[row] += next.cross(previous);
                }
            }
        } else {
            for (indices, rows) in indices.chunks_exact(3).zip(self.rows.chunks_exact(3)) {
                let [a, b, c] = [indices[0], indices[1], indices[2]].map(position);
                let normal = (b - a).cross(c - a);
                for &row in rows {
                    normals[row] += normal;
                }
            }
        }
        normals.into_iter().map(|n| n.normalize_or_zero().to_array()).collect()
    }
}

fn fan_root(parents: &mut [usize], mut corner: usize) -> usize {
    while parents[corner] != corner {
        parents[corner] = parents[parents[corner]];
        corner = parents[corner];
    }
    corner
}

/// Scratch is reused across rows. A control occupies one slot regardless of
/// how many source rows contribute to it. The retained destination receives
/// exactly the distinct controls, in their first encounter order.
struct StencilRows<'a> {
    room: &'a Budget,
    sums: Array<'a, Option<f32>>,
    controls: Array<'a, u32>,
    owner: Reservation<'a>,
}

impl opensubdiv_rs::far::RowBuilder<Stencil> for StencilRows<'_> {
    type Error = vork_limits::host::Error;
    fn weighted(&mut self, _: &Stencil, terms: impl FnOnce(&mut dyn FnMut(&Stencil, f32))) -> Result<Stencil, Self::Error> {
        self.controls.clear();
        terms(&mut |row, weight| {
            for &(id, w) in row {
                match &mut self.sums[id as usize] {
                    Some(sum) => *sum += w * weight,
                    slot @ None => {
                        *slot = Some(w * weight);
                        self.controls.push(id);
                    }
                }
            }
        });
        let values = self.room.array("subdivision stencil weights", self.controls.len(), |i| {
            let id = self.controls[i];
            (id, self.sums[id as usize].take().expect("contributing control"))
        })?;
        Ok(values.retain(&mut self.owner))
    }

    fn copy(&mut self, source: &Stencil) -> Result<Stencil, Self::Error> {
        Ok(self.room.array("subdivision copied stencil weights", source.len(), |i| source[i])?.retain(&mut self.owner))
    }
}
fn stencil_workspace(count: usize) -> Result<(Phase, vork_limits::host::Entry<Option<f32>>, vork_limits::host::Entry<u32>)> {
    let mut phase = Phase::default();
    let sums = phase.array(count)?;
    let controls = phase.array(count)?;
    Ok((phase, sums, controls))
}

fn output_triangles(phase: &mut Phase, indices: usize) -> Result<[vork_limits::host::Entry<u32>; 2]> {
    Ok([phase.array(indices)?, phase.array(indices / 3)?])
}

struct Emission {
    scratch: Phase,
    retained: Phase,
    first: vork_limits::host::Entry<u32>,
    next: vork_limits::host::Entry<u32>,
    split_values: vork_limits::host::Entry<(u32, u32)>,
    normal_vertices: vork_limits::host::Entry<u32>,
    split_stencils: vork_limits::host::Entry<Stencil>,
    split_uv: vork_limits::host::Entry<Vec<[f32; 2]>>,
    channel_values: vork_limits::host::Entries<[f32; 2]>,
    triangles: vork_limits::host::Entry<u32>,
    primitive_ids: vork_limits::host::Entry<u32>,
}

impl Emission {
    fn new(layout: &Layout, geometry_vertices: usize) -> Result<Self> {
        let split = layout.channels > 0;
        let rows = if split { usize::try_from(layout.vertices)? } else { 0 };
        let mut scratch = Phase::default();
        let first = scratch.array(if split { geometry_vertices } else { 0 })?;
        let next = scratch.array(rows)?;
        let split_values = scratch.array(rows)?;
        let mut retained = Phase::default();
        let normal_vertices = retained.array(rows)?;
        let split_stencils = retained.array(rows)?;
        let split_uv = retained.array(layout.channels)?;
        let channel_values = retained.arrays(rows, layout.channels)?;
        let [triangles, primitive_ids] = output_triangles(&mut retained, usize::try_from(layout.indices)?)?;
        Ok(Self { scratch, retained, first, next, split_values, normal_vertices, split_stencils,
            split_uv, channel_values, triangles, primitive_ids })
    }
}

fn corner_values(channels: [&[u32]; 2], corner: usize) -> (u32, u32) {
    (channels[0][corner], channels[1].get(corner).copied().unwrap_or(0))
}

fn face_channels(level: opensubdiv_rs::far::TopologyLevel<'_>, face: usize) -> [&[u32]; 2] {
    [0, 1].map(|channel| if channel < level.num_fvar_channels() { level.face_fvar_values(face, channel) } else { &[] })
}

/// One polygon side shared by at most two faces, `a` to `b` in the first.
#[derive(Clone, Copy)]
struct Edge {
    a: u32,
    b: u32,
    /// The faces it borders, in face order; a boundary side has one.
    faces: [u32; 2],
    /// In each face, the corners at `a` and at `b`.
    corners: [[u32; 2]; 2],
    boundary: bool,
}
impl Edge {
    fn faces(&self) -> &[u32] {
        &self.faces[..if self.boundary { 1 } else { 2 }]
    }
}

/// One list per control vertex, all in one allocation of exactly their
/// items: vertex `v`'s are `items[offsets[v]..offsets[v + 1]]`.
struct Lists<'a> {
    offsets: Array<'a, u32>,
    items: Array<'a, u32>,
}
impl<'a> Lists<'a> {
    /// Lists of `count` vertices from `(vertex, item)` pairs, in pair order.
    /// `pairs` is walked twice: once to size the lists, once to fill them.
    fn of<I: Iterator<Item = (u32, u32)>>(room: &'a Budget, count: usize, entries: usize, pairs: impl Fn() -> I) -> Result<Self> {
        let entries_u32 = u32::try_from(entries).context("subdivision adjacency entries exceed the u32 offset limit")?;
        let mut phase = Phase::default();
        let offsets = phase.array(count.checked_add(1).context("adjacency size overflow")?)?;
        let items = phase.array(entries)?;
        let mut reservation = phase.reserve(room, "subdivision adjacency")?;
        let mut offsets = reservation.fill(offsets, |_| 0u32)?;
        for (v, _) in pairs() {
            offsets[v as usize] += 1;
        }
        let mut total = 0;
        for offset in &mut offsets[..count] {
            let n = *offset;
            *offset = total;
            total += n;
        }
        offsets[count] = total;
        debug_assert_eq!(total, entries_u32);
        let mut items = reservation.fill(items, |_| 0)?;
        for (v, item) in pairs() {
            let at = &mut offsets[v as usize];
            items[*at as usize] = item;
            *at += 1;
        }
        // Each offset now ends its list, which is where the next one starts.
        offsets.copy_within(0..count, 1);
        offsets[0] = 0;
        Ok(Self { offsets, items })
    }
    fn get(&self, v: usize) -> &[u32] {
        &self.items[self.offsets[v] as usize..self.offsets[v + 1] as usize]
    }
}

/// The most corners at any one vertex.
fn most_corners(vc: &Lists, count: usize) -> usize {
    (0..count).map(|v| vc.get(v).len()).max().unwrap_or(0)
}

fn find(parents: &mut [u32], mut i: u32) -> u32 {
    while parents[i as usize] != i {
        parents[i as usize] = parents[parents[i as usize] as usize];
        i = parents[i as usize];
    }
    i
}

/// Validate a cage's polygons and find its sides: every side borders one or
/// two faces wound oppositely, and every vertex has one connected fan with
/// no or two boundary sides. `faces` cover the corners in order. Returns the sides in vertex-pair order, each
/// vertex's sides and corners, and each corner's face. Every allocation
/// consumes a typed reservation before filling the destination.
fn topology<'a>(room: &'a Budget, faces: &[&[u32]], count: usize) -> Result<(Array<'a, Edge>, Lists<'a>)> {
    let corners: usize = faces.iter().map(|face| face.len()).sum();
    ensure!(
        corners < u32::MAX as usize && faces.len() < u32::MAX as usize,
        "subdivision face corners must fit the u32 topology index limit"
    );
    // A stamp per vertex finds one repeated within a polygon.
    let mut stamp = room.array("subdivision polygon validation", count, |_| u32::MAX)?;
    for (f, face) in faces.iter().enumerate() {
        ensure!(face.len() >= 3, "face requires at least three corners");
        for &v in face.iter() {
            ensure!((v as usize) < count, "invalid polygon edge");
            ensure!(std::mem::replace(&mut stamp[v as usize], f as u32) != f as u32, "repeated vertex in polygon");
        }
    }
    drop(stamp);
    let mut face_of = room.buffer("subdivision corner faces", corners)?;
    for (f, face) in faces.iter().enumerate() {
        face_of.extend(std::iter::repeat_n(f as u32, face.len()));
    }
    let vc = Lists::of(room, count, corners, || faces.iter().flat_map(|face| face.iter()).enumerate().map(|(c, &v)| (v, c as u32)))?;
    // Every polygon side, by its vertex pair and then its face, with the
    // corners it runs from and to.
    let mut sides = room.buffer("subdivision polygon sides", corners)?;
    let mut start = 0;
    for (f, face) in faces.iter().enumerate() {
        for (i, &a) in face.iter().enumerate() {
            let next = (i + 1) % face.len();
            let b = face[next];
            let key = u64::from(a.min(b)) << 32 | u64::from(a.max(b));
            sides.push((key, f as u32, a, (start + i) as u32, (start + next) as u32));
        }
        start += face.len();
    }
    sides.sort_unstable();
    let mut edges = room.buffer("subdivision edges", sides.chunk_by(|x, y| x.0 == y.0).count())?;
    for run in sides.chunk_by(|x, y| x.0 == y.0) {
        ensure!(run.len() <= 2, "non-manifold subdivision edge");
        let (key, first, a, at_a, at_b) = run[0];
        let pair = ((key >> 32) as u32, key as u32);
        let b = if a == pair.0 { pair.1 } else { pair.0 };
        // Manifold faces traverse a shared edge in opposite directions.
        let (second, other) = match run {
            [_, (_, face, from, at_b, at_a)] => {
                ensure!(*from != a, "inconsistent subdivision face winding");
                (*face, [*at_a, *at_b])
            }
            _ => (first, [at_a, at_b]),
        };
        edges.push(Edge { a, b, faces: [first, second], corners: [[at_a, at_b], other], boundary: run.len() == 1 });
    }
    drop(sides);
    let incidences = edges.len().checked_mul(2).context("subdivision edge incidence count overflow")?;
    let ve = Lists::of(room, count, incidences, || edges.iter().enumerate()
        .flat_map(|(i, e)| [(e.a, i as u32), (e.b, i as u32)]))?;
    // A closed vertex fan must be connected; reject bow-ties as well as
    // nonmanifold edges. A fan's faces join across its inner sides.
    let most = most_corners(&vc, count);
    let mut slot = room.array("subdivision vertex fan slots", faces.len(), |_| 0u32)?;
    let mut parents = room.buffer("subdivision vertex fan parents", most)?;
    for i in 0..count {
        let around = ve.get(i);
        let boundary = around.iter().filter(|&&e| edges[e as usize].boundary).count();
        ensure!(
            !around.is_empty() && (boundary == 0 || boundary == 2),
            "isolated or non-manifold subdivision vertex"
        );
        let fan = vc.get(i);
        parents.clear();
        parents.extend(0..fan.len() as u32);
        #[cfg(test)]
        FAN_CORNER_VISITS.with(|visits| visits.set(visits.get() + fan.len()));
        for (n, &c) in fan.iter().enumerate() {
            slot[face_of[c as usize] as usize] = n as u32;
        }
        let mut parts = fan.len();
        for &e in around {
            if let [f, g] = *edges[e as usize].faces() {
                let (x, y) = (find(&mut parents, slot[f as usize]), find(&mut parents, slot[g as usize]));
                if x != y {
                    parents[x.max(y) as usize] = x.min(y);
                    parts -= 1;
                }
            }
        }
        ensure!(parts == 1, "non-manifold subdivision vertex fan");
    }
    Ok((edges, vc))
}

/// Uniformly refined sizes from a base level with `triangles` indices,
/// within the u32 index limit the GPU and OpenSubdiv address them with.
fn refined_sizes(base: Counts, triangles: u64, levels: u32) -> Result<(u64, u64)> {
    let (mut n, mut triangles) = (base, triangles);
    for _ in 0..levels {
        n = n.child()?;
        triangles = n.f * 6;
        ensure!(n.v <= u64::from(u32::MAX) && triangles <= u64::from(u32::MAX),
            "subdivision needs {} vertices and {triangles} triangle indices; topology/draw u32 index limit is {}", n.v, u32::MAX);
    }
    Ok((n.v, triangles))
}

/// Each face's corner count: `sizes`, or triangles when there are none.
fn face_sizes<'a>(indices: &[u32], sizes: Option<&'a [u32]>) -> impl Iterator<Item = usize> + 'a {
    let triangles = if sizes.is_none() { indices.len() / 3 } else { 0 };
    sizes.into_iter().flatten().map(|&n| n as usize).chain(std::iter::repeat_n(3, triangles))
}

fn base_refiner(room: &Budget, storage: &mut opensubdiv_rs::Storage, layout: &Layout,
    indices: &[u32], sizes: Option<&[u32]>, creases: &[([u32; 2], f32)], uv: &[(&[u32], &[[f32; 2]])],
) -> Result<opensubdiv_rs::far::TopologyRefiner> {
    let Layout { count, simple, .. } = *layout;
    let mut declarations = Phase::default();
    let faces = declarations.array(sizes.map_or(indices.len() / 3, <[u32]>::len))?;
    let pairs = declarations.array(creases.len())?;
    let weights = declarations.array(creases.len())?;
    let channels = declarations.array(uv.len())?;
    let mut descriptors = declarations.reserve(room, "subdivision refiner descriptors")?;
    let mut counts = descriptors.buffer(faces)?;
    counts.extend(face_sizes(indices, sizes));
    let pairs = descriptors.fill(pairs, |i| creases[i].0)?;
    // OpenSubdiv consumes scene sharpness directly.
    let weights = descriptors.fill(weights, |i| creases[i].1)?;
    use opensubdiv_rs::{far, sdc};
    let mut channels = descriptors.buffer(channels)?;
    channels.extend(uv.iter().map(|&(indices, values)| far::FVarChannelDescriptor::new(values.len(), indices)));
    let descriptor = far::TopologyDescriptor::new(count, &counts, indices)
        .with_creases(&pairs, &weights)
        .with_fvar_channels(&channels);
    let options = sdc::Options {
        vtx_boundary_interpolation: sdc::VtxBoundaryInterpolation::EdgeOnly,
        ..Default::default()
    };
    far::TopologyRefinerFactory::create_in(
        storage, descriptor,
        if simple {
            sdc::SchemeType::Bilinear
        } else {
            sdc::SchemeType::Catmark
        },
        options,
    )
    .map_err(|e| match e {
        far::Error::Host(error) => anyhow::Error::new(error),
        error => anyhow::anyhow!("subdivision topology: {error}"),
    })
}

impl Plan {
    /// Exact uniform Catmull–Clark/Bilinear topology sizes, before expansion.
    /// The GPU and OpenSubdiv both address vertices/indices with u32 indices.
    pub fn refined_counts(count: usize, indices: &[u32], sizes: Option<&[u32]>, levels: u32) -> Result<(u64, u64)> {
        Self::refined_counts_in(&Budget::new(usize::MAX), count, indices, sizes, levels)
    }

    pub fn refined_counts_in(room: &Budget, count: usize, indices: &[u32], sizes: Option<&[u32]>, levels: u32) -> Result<(u64, u64)> {
        // Each side once, by its vertex pair: exactly one key per corner.
        let mut sides = room.buffer("subdivision device preflight edges", indices.len())?;
        let (mut at, mut faces, mut triangles) = (0usize, 0u64, 0u64);
        for size in face_sizes(indices, sizes) {
            ensure!(size >= 3 && at.checked_add(size).is_some_and(|end| end <= indices.len()), "invalid subdivision face sizes");
            let face = &indices[at..at + size];
            for i in 0..face.len() {
                let (a, b) = (face[i], face[(i + 1) % face.len()]);
                sides.push(u64::from(a.min(b)) << 32 | u64::from(a.max(b)));
            }
            at += size;
            faces += 1;
            triangles += (size as u64 - 2) * 3;
        }
        ensure!(at == indices.len(), "face sizes do not cover indices");
        sides.sort_unstable();
        sides.dedup();
        let base = Counts { v: count as u64, e: sides.len() as u64, f: faces, c: indices.len() as u64 };
        refined_sizes(base, triangles, levels)
    }
    /// `creases` are OpenSubdiv/USD sharpness values; 10 or greater is infinitely sharp.
    pub fn new(
        count: usize,
        indices: &[u32],
        sizes: Option<&[u32]>,
        creases: &[([u32; 2], f32)],
        levels: u32,
        simple: bool,
        limit: bool,
    ) -> Result<Self> {
        Self::build(count, indices, sizes, creases, levels, simple, limit, &[])
            .map(|(plan, _)| plan)
    }

    /// Each UV channel carries one index per control-face corner.
    pub fn build(
        count: usize,
        indices: &[u32],
        sizes: Option<&[u32]>,
        creases: &[([u32; 2], f32)],
        levels: u32,
        simple: bool,
        limit: bool,
        uv: &[(&[u32], &[[f32; 2]])],
    ) -> Result<(Self, Vec<Vec<[f32; 2]>>)> {
        let layout = Layout::new(count, indices, sizes, creases, levels, simple, limit, uv)?;
        Self::build_with(&layout, indices, sizes, creases, uv)
    }

    /// Build the plan `layout` was computed for, from the same arguments.
    /// `Layout::new` validated the cage; this allocates what it counted.
    /// Every vector built here is sized exactly before it is filled.
    pub fn build_with(
        layout: &Layout,
        indices: &[u32],
        sizes: Option<&[u32]>,
        creases: &[([u32; 2], f32)],
        uv: &[(&[u32], &[[f32; 2]])],
    ) -> Result<(Self, Vec<Vec<[f32; 2]>>)> {
        let room = Budget::new(usize::MAX);
        let mut output = Phase::default().reserve(&room, "subdivision output")?;
        Self::build_in(&room, &mut output, layout, indices, sizes, creases, uv)
    }

    pub fn build_in<'a>(
        room: &'a Budget,
        retained: &mut Reservation<'a>,
        layout: &Layout,
        indices: &[u32],
        sizes: Option<&[u32]>,
        creases: &[([u32; 2], f32)],
        uv: &[(&[u32], &[[f32; 2]])],
    ) -> Result<(Self, Vec<Vec<[f32; 2]>>)> {
        let (plan, uv, _) = Self::build_inner(room, retained, layout, indices, sizes, creases, uv, false)?;
        Ok((plan, uv))
    }

    /// Build an opt-in normal layout for the triangle corners of a refined mesh.
    pub fn build_in_with_corner_normals<'a>(
        room: &'a Budget,
        retained: &mut Reservation<'a>,
        layout: &Layout,
        indices: &[u32],
        sizes: Option<&[u32]>,
        creases: &[([u32; 2], f32)],
        uv: &[(&[u32], &[[f32; 2]])],
    ) -> Result<(Self, Vec<Vec<[f32; 2]>>, CornerNormals)> {
        ensure!(layout.levels > 0, "corner normals require refined quads");
        let (plan, uv, normals) = Self::build_inner(room, retained, layout, indices, sizes, creases, uv, true)?;
        Ok((plan, uv, normals.unwrap()))
    }

    fn build_inner<'a>(
        room: &'a Budget,
        retained: &mut Reservation<'a>,
        layout: &Layout,
        indices: &[u32],
        sizes: Option<&[u32]>,
        creases: &[([u32; 2], f32)],
        uv: &[(&[u32], &[[f32; 2]])],
        corner_normals: bool,
    ) -> Result<(Self, Vec<Vec<[f32; 2]>>, Option<CornerNormals>)> {
        let mut pending = Phase::default().reserve(room, "subdivision plan output")?;
        let output = &mut pending;
        let Layout { count, levels, simple, limit, .. } = *layout;
        use opensubdiv_rs::far;
        let mut refiner_storage = opensubdiv_rs::Storage::new(room);
        let mut refiner = base_refiner(room, &mut refiner_storage, layout, indices, sizes, creases, uv)?;
        if levels > 0 {
            // Layout validated the cage: every vertex participates in a face.
            // All geometric child levels therefore have known component counts
            // before constructing the first child. UVs and sharpness can add
            // work; each allocating phase still consumes its own reservation.
            let (minimum, _) = refiner.uniform_quad_storage(levels as usize).map_err(|e| match e {
                far::Error::Host(error) => anyhow::Error::new(error),
                error => anyhow::anyhow!("subdivision refinement: {error}"),
            })?;
            let available = room.available();
            if minimum > available {
                return Err(vork_limits::host::Error::Capacity {
                    phase: "uniform subdivision geometry levels", requested: minimum, available,
                }.into());
            }
            refiner.refine_uniform_in(&mut refiner_storage, far::UniformOptions::new(levels as usize)).map_err(|e| match e {
                far::Error::Host(error) => anyhow::Error::new(error),
                error => anyhow::anyhow!("subdivision refinement: {error}"),
            })?;
        }
        let last = refiner.level(levels as usize);
        ensure!(
            last.num_vertices() <= u32::MAX as usize,
            "subdivision vertices exceed the u32 topology index limit"
        );
        let primvars = far::PrimvarRefiner::new(&refiner);
        // Stencils over the control vertices, refined level by level as a
        // primvar (what `Far::StencilTableFactory` does), then sorted by
        // control index. Every row holds exactly its weights.
        let mut identity = Phase::default();
        let headers = identity.array(count)?;
        let weights = identity.arrays(1, count)?;
        let mut identity = identity.reserve(room, "subdivision control stencils")?;
        let mut previous = Phase::default().reserve(room, "subdivision retained control stencils")?;
        let mut stencils = identity.buffer(headers)?;
        for (i, weight) in weights.enumerate() {
            let row = identity.fill(weight, |_| (i as u32, 1.))?;
            stencils.push(row.retain(&mut previous));
        }
        let mut stencils = stencils.retain(&mut previous);
        if levels > 0 {
            let (scratch, sums, controls) = stencil_workspace(count)?;
            let mut scratch = scratch.reserve(room, "subdivision stencil workspace")?;
            let mut builder = StencilRows {
                room,
                sums: scratch.fill(sums, |_| None)?,
                controls: scratch.buffer(controls)?,
                owner: Phase::default().reserve(room, "subdivision level stencils")?,
            };
            for level in 1..=levels as usize + usize::from(limit && !simple) {
                let limiting = level > levels as usize;
                let count = if limiting { stencils.len() } else { refiner.level(level).num_vertices() };
                let mut next = room.array("subdivision stencil headers", count, |_| Vec::new())?;
                let filled = if limiting {
                    primvars.limit_with(&stencils, &mut next, &mut builder, room)
                } else {
                    primvars.interpolate_with(level, &stencils, &mut next, &mut builder, room)
                };
                if let Err(error) = filled {
                    // Drop the partially filled level before boxing the refusal.
                    drop(next);
                    return Err(error.into());
                }
                stencils = next.retain(&mut builder.owner);
                previous = std::mem::replace(&mut builder.owner, Phase::default().reserve(room, "subdivision level stencils")?);
            }
        }
        for row in &mut stencils { row.sort_unstable_by_key(|&(i, _)| i); }
        let mut refined_uv = room.buffer("subdivision UV channels", uv.len())?;
        for (channel, &(_, values)) in uv.iter().enumerate() {
            let mut values = room.array("subdivision UV control values", values.len(), |i| values[i])?;
            for level in 1..=levels as usize {
                let mut next = room.array("subdivision UV level values", refiner.level(level).num_fvar_values(channel), |_| [0.; 2])?;
                primvars.interpolate_face_varying_in(level, channel, &values, &mut next, room)?;
                values = next;
            }
            if limit && !simple {
                let mut next = room.array("subdivision UV limit values", values.len(), |_| [0.; 2])?;
                primvars.limit_face_varying_in(channel, &values, &mut next, room)?;
                values = next;
            }
            refined_uv.push(values);
        }
        // UV seams split a refined vertex into one row per distinct pair of
        // refined values at it: `first` row of each vertex, rows chained by
        // `next` through their `(uv0, uv1)` values.
        let split = !uv.is_empty();
        let Emission { scratch, retained: destinations, first, next, split_values, normal_vertices, split_stencils,
            split_uv, channel_values, triangles, primitive_ids } = Emission::new(layout, last.num_vertices())?;
        let mut emission = scratch.and(destinations)?.reserve(room, "subdivision output topology and channels")?;
        let mut first = emission.fill(first, |_| u32::MAX)?;
        let mut next = emission.buffer(next)?;
        let mut split_values = emission.buffer(split_values)?;
        let mut normal_vertices = emission.buffer(normal_vertices)?;
        let mut split_stencils = emission.buffer(split_stencils)?;
        let mut split_uv = emission.buffer(split_uv)?;
        for channel in channel_values {
            split_uv.push(emission.buffer(channel)?.retain(output));
        }
        let mut triangles = emission.buffer(triangles)?;
        let mut primitive_ids = emission.buffer(primitive_ids)?;
        for f in 0..last.num_faces() {
            let face = last.face_vertices(f);
            // With UVs there is a level, so every face is a quad.
            let mut split_face = [0u32; 4];
            let face = if uv.is_empty() {
                face
            } else {
                let face_uv = face_channels(last, f);
                for (corner, &vertex) in face.iter().enumerate() {
                    let values = corner_values(face_uv, corner);
                    let mut row = first[vertex as usize];
                    while row != u32::MAX && split_values[row as usize] != values {
                        row = next[row as usize];
                    }
                    if row == u32::MAX {
                        row = split_stencils.len() as u32;
                        let source = &stencils[vertex as usize];
                        let weights = match room.array("subdivision split stencil weights", source.len(), |i| source[i]) {
                            Ok(weights) => weights,
                            Err(error) => {
                                drop(split_stencils);
                                return Err(error.into());
                            }
                        };
                        split_stencils.push(weights.retain(output));
                        normal_vertices.push(vertex);
                        split_values.push(values);
                        next.push(std::mem::replace(&mut first[vertex as usize], row));
                        for (channel, values) in face_uv[..uv.len()].iter().enumerate() {
                            split_uv[channel].push(refined_uv[channel][values[corner] as usize]);
                        }
                    }
                    split_face[corner] = row;
                }
                &split_face[..face.len()]
            };
            let mut original = f;
            for level in (1..=levels as usize).rev() {
                original = refiner.refinement(level).child_face_parent_face(original) as usize;
            }
            for i in 1..face.len() - 1 {
                triangles.extend([face[0], face[i], face[i + 1]]);
                primitive_ids.push(original as u32);
            }
        }
        let corner_normals = if corner_normals {
            Some(CornerNormals::new(room, output, last, &primitive_ids, simple)?)
        } else {
            None
        };
        let stencils = if split {
            split_stencils.retain(output)
        } else {
            previous.transfer(output);
            stencils
        };
        let result = (
            Self {
                stencils,
                indices: triangles.retain(output),
                primitive_ids: primitive_ids.retain(output),
                normal_vertices: normal_vertices.retain(output),
            },
            split_uv.retain(output),
            corner_normals,
        );
        pending.transfer(retained);
        Ok(result)
    }
    pub fn evaluate_row<const N: usize>(&self, row: usize, mut value: impl FnMut(usize) -> [f32; N]) -> [f32; N] {
        let mut out = [0.; N];
        for &(i, weight) in &self.stencils[row] {
            let source = value(i as usize);
            for axis in 0..N { out[axis] += source[axis] * weight; }
        }
        out
    }

    pub fn evaluate<const N: usize>(&self, values: &[[f32; N]]) -> Vec<[f32; N]> {
        (0..self.stencils.len()).map(|row| self.evaluate_row(row, |i| values[i])).collect()
    }

    pub fn normal_vertex(&self, row: usize) -> usize {
        self.normal_vertices.get(row).map_or(row, |&id| id as usize)
    }

    pub fn normals(&self, positions: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let mut normals = vec![Vec3::ZERO; positions.len()];
        for t in self.indices.chunks_exact(3) {
            let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
            let n = (Vec3::from(positions[b]) - Vec3::from(positions[a]))
                .cross(Vec3::from(positions[c]) - Vec3::from(positions[a]));
            for i in [a, b, c] {
                normals[self.normal_vertex(i)] += n;
            }
        }
        let normals: Vec<_> = normals
            .into_iter()
            .map(|n| n.normalize_or_zero().to_array())
            .collect();
        if self.normal_vertices.is_empty() {
            normals
        } else {
            self.normal_vertices
                .iter()
                .map(|&i| normals[i as usize])
                .collect()
        }
    }
}

/// Exact output ranges and refinement settings. Intermediate storage is
/// reserved where each level, stencil row and channel is constructed.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    count: usize,
    levels: u32,
    simple: bool,
    limit: bool,
    /// Output rows: refined vertices, split where UV seams split them.
    pub vertices: u64,
    /// Output triangle indices.
    pub indices: u64,
    /// UV channels refined with the plan, one value per output row each.
    pub channels: usize,
}

/// Sizes of one uniformly refined level; every face of a child level is a quad.
#[derive(Clone, Copy)]
struct Counts {
    v: u64,
    e: u64,
    f: u64,
    c: u64,
}
impl Counts {
    fn child(self) -> Result<Self> {
        let overflow = || anyhow::anyhow!("subdivision topology size overflow");
        Ok(Self {
            v: self.v.checked_add(self.e).and_then(|v| v.checked_add(self.f)).ok_or_else(overflow)?,
            e: self.e.checked_mul(2).and_then(|v| v.checked_add(self.c)).ok_or_else(overflow)?,
            f: self.c,
            c: self.c.checked_mul(4).ok_or_else(overflow)?,
        })
    }
}
fn bytes<T>(n: u64) -> u64 {
    n.saturating_mul(size_of::<T>() as u64)
}
/// Stencil rows holding `weights` weights between them, each exactly sized.
fn rows(rows: u64, weights: u64) -> u64 {
    bytes::<Stencil>(rows).saturating_add(bytes::<(u32, f32)>(weights))
}
#[cfg(test)]
thread_local! {
    static FAN_CORNER_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Layout {
    /// Validate a cage and count what building its plan allocates, with the
    /// arguments `Plan::build` takes.
    pub fn new(
        count: usize,
        indices: &[u32],
        sizes: Option<&[u32]>,
        creases: &[([u32; 2], f32)],
        levels: u32,
        simple: bool,
        limit: bool,
        uv: &[(&[u32], &[[f32; 2]])],
    ) -> Result<Self> {
        Self::new_in(&Budget::new(usize::MAX), count, indices, sizes, creases, levels, simple, limit, uv)
    }

    pub fn new_in(
        room: &Budget,
        count: usize,
        indices: &[u32],
        sizes: Option<&[u32]>,
        creases: &[([u32; 2], f32)],
        levels: u32,
        simple: bool,
        limit: bool,
        uv: &[(&[u32], &[[f32; 2]])],
    ) -> Result<Self> {
        ensure!(
            count > 0 && count <= u32::MAX as usize,
            "subdivision control vertices must fit the u32 topology index limit"
        );
        let mut faces = room.buffer("subdivision faces", sizes.map_or(indices.len() / 3, <[u32]>::len))?;
        let mut offset = 0usize;
        for size in face_sizes(indices, sizes) {
            ensure!(size >= 3, "face requires at least three corners");
            let face = offset.checked_add(size).and_then(|end| indices.get(offset..end))
                .context("face sizes do not cover indices")?;
            faces.push(face);
            offset += size;
        }
        ensure!(offset == indices.len(), "face sizes do not cover indices");
        // Creases, by vertex pair; OpenSubdiv reads their sharpness itself.
        let mut sharp = room.buffer("subdivision sharp", creases.len())?;
        for &(vertices, crease) in creases {
            let [a, b] = vertices;
            ensure!(
                a != b
                    && (a as usize) < count
                    && (b as usize) < count
                    && crease.is_finite()
                    && crease >= 0.0,
                "invalid crease edge"
            );
            sharp.push((a.min(b), a.max(b)));
        }
        sharp.sort_unstable();
        ensure!(sharp.windows(2).all(|pair| pair[0] != pair[1]), "duplicate crease edge");
        let (edges, vc) = topology(room, &faces, count)?;
        let side = |e: &Edge| (e.a.min(e.b), e.a.max(e.b));
        ensure!(
            sharp.iter().all(|pair| edges.binary_search_by_key(pair, side).is_ok()),
            "crease is not a polygon edge"
        );
        ensure!(
            uv.len() <= 2 && (uv.is_empty() || levels > 0),
            "subdivision refines at most two UV channels, and only with a level"
        );
        for &(corners, values) in uv {
            ensure!(
                corners.len() == indices.len() && corners.iter().all(|&i| (i as usize) < values.len()),
                "a UV channel needs one value index per face corner"
            );
        }
        let base = Counts { v: count as u64, e: edges.len() as u64, f: faces.len() as u64, c: indices.len() as u64 };
        let base_triangles = faces.iter().map(|face| (face.len() as u64 - 2) * 3).sum();
        let (mut vertices, triangles) = refined_sizes(base, base_triangles, levels)?;
        if !uv.is_empty() {
            let mut split_channels = [None, None];
            for (channel, &(corners, values)) in uv.iter().enumerate() {
                let mut order = room.array("subdivision UV corner order", corners.len(), |_| 0u32)?;
                let mut split = room.array("subdivision split corners", corners.len(), |_| 0u32)?;
                opensubdiv_rs::far::split_corner_indices_into(indices, values.len(), corners, &mut order, &mut split)
                    .map_err(|e| anyhow::anyhow!("subdivision value topology: {e:?}"))?;
                split_channels[channel] = Some(split);
            }
            let key = |corner: u32| split_channels.each_ref().map(|ch| ch.as_ref().map_or(0, |v| v[corner as usize]));
            let mut distinct = room.buffer("subdivision UV values at a vertex", most_corners(&vc, count))?;
            for v in 0..count {
                distinct.clear();
                distinct.extend(vc.get(v).iter().map(|&corner| key(corner)));
                distinct.sort_unstable();
                distinct.dedup();
                vertices += distinct.len() as u64 - 1;
            }
            let interior = (1u64 << levels) - 1;
            for edge in &edges {
                if !edge.boundary && edge.corners[0].map(key) != edge.corners[1].map(key) {
                    vertices += interior;
                }
            }
            ensure!(u32::try_from(vertices).is_ok(), "subdivision UV splits exceed the u32 topology index limit");
        }
        Ok(Self { count, levels, simple, limit, vertices, indices: triangles, channels: uv.len() })
    }
}

/// What a cage's sizes alone guarantee about its plan, in O(1) and before
/// any of the cage is read. A valid cage's side borders at most two faces,
/// so it has at least half as many sides as corners: that gives the fewest
/// output rows. Its triangle indices are exact. Every row has a weight.
#[derive(Clone, Copy, Debug)]
pub struct Least {
    /// The fewest output rows.
    pub vertices: u64,
    /// Output triangle indices.
    pub indices: u64,
    /// The fewest heap bytes the plan holds.
    pub plan_bytes: u64,
}
impl Least {
    pub fn new(count: usize, corners: usize, faces: usize, levels: u32) -> Self {
        let (c, f) = (corners as u64, faces as u64);
        let mut n = Counts { v: count as u64, e: c.div_ceil(2), f, c };
        for _ in 0..levels.min(64) {
            n = Counts {
                v: n.v.saturating_add(n.e).saturating_add(n.f),
                e: n.e.saturating_mul(2).saturating_add(n.c),
                f: n.c,
                c: n.c.saturating_mul(4),
            };
        }
        let indices = if levels == 0 { c.saturating_sub(2 * f).saturating_mul(3) } else { n.f.saturating_mul(6) };
        Self {
            vertices: n.v,
            indices,
            plan_bytes: rows(n.v, n.v).saturating_add(bytes::<u32>(indices)).saturating_add(bytes::<u32>(indices / 3)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uniform_sizes_cross_old_scene_caps_and_guard_index_overflow() -> Result<()> {
        assert_eq!(Plan::refined_counts(4,&[0,1,2,3],Some(&[4]),10)?,(1_050_625,6_291_456));
        let plan=Plan::new(4,&[0,1,2,3],Some(&[4]),&[],7,true,false)?;
        assert_eq!(plan.stencils.len(),16_641);
        assert!(Plan::refined_counts(4,&[0,1,2,3],Some(&[4]),u32::MAX).unwrap_err().to_string().contains("u32 index limit"));
        Ok(())
    }

    #[test]
    fn cube_refinement_and_affine_invariance() -> Result<()> {
        let indices = [
            0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6, 6, 7, 1, 0, 1, 7, 5, 3, 6, 0, 2, 4,
        ];
        let p = [
            [-1., -1., 1.],
            [1., -1., 1.],
            [-1., 1., 1.],
            [1., 1., 1.],
            [-1., 1., -1.],
            [1., 1., -1.],
            [-1., -1., -1.],
            [1., -1., -1.],
        ];
        let plan = Plan::new(8, &indices, Some(&[4; 6]), &[], 1, false, false)?;
        assert_eq!(plan.stencils.len(), 26);
        assert_eq!(plan.indices.len(), 144);
        let refined = plan.evaluate(&p);
        // Corner vertex after one Catmull–Clark step: 5/9 of each cube axis.
        assert!(refined.iter().any(|v| (v[0].abs()-5./9.).abs()<1e-6 && (v[1].abs()-5./9.).abs()<1e-6));
        for s in &plan.stencils {
            assert!((s.iter().map(|x| x.1).sum::<f32>() - 1.).abs() < 1e-5);
        }
        // Ten is OpenSubdiv's infinite sharpness; larger authored values agree.
        let edges: Vec<_> = indices.chunks_exact(4).flat_map(|face|
            (0..4).map(move |i| { let a=face[i]; let b=face[(i+1)%4]; (a.min(b),a.max(b)) })
        ).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let sharp = |value| {
            let creases: Vec<_> = edges.iter().map(|&(a,b)| ([a,b],value)).collect();
            Plan::new(8, &indices, Some(&[4;6]), &creases, 2, false, false).unwrap().evaluate(&p)
        };
        assert_eq!(sharp(10.), sharp(20.));
        for corner in p { assert!(sharp(10.).contains(&corner)); }
        let shifted: Vec<_> = p
            .iter()
            .map(|v| [v[0] + 3., v[1] + 2., v[2] - 4.])
            .collect();
        for (a, b) in plan.evaluate(&shifted).iter().zip(&refined) {
            assert!((a[0] - b[0] - 3.).abs() < 1e-5);
        }
        assert!(Plan::new(8, &indices, Some(&[4; 6]), &[([0, 7], 0.5)], 1, false, true).is_err());
        Ok(())
    }

    #[test]
    fn inconsistent_face_winding_is_rejected() {
        let mut indices = [
            0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6, 6, 7, 1, 0, 1, 7, 5, 3, 6, 0, 2, 4,
        ];
        assert!(Plan::new(8, &indices, Some(&[4; 6]), &[], 2, false, true).is_ok());
        indices[..4].reverse();
        let error = Plan::new(8, &indices, Some(&[4; 6]), &[], 2, false, true)
            .err()
            .expect("reversed face accepted");
        assert!(error.to_string().contains("winding"));
    }
}

#[cfg(all(test, target_os = "linux", target_env = "gnu"))]
#[path = "../tests/support/host-allocation/measure.rs"]
mod process_heap;

#[cfg(test)]
mod layout_tests {
    use super::*;

    /// A torus of `n` by `m` quads (or triangles) over a vertex grid that
    /// repeats its first row and column, so the UV seams split vertices;
    /// returns positions' count, indices, face sizes and per-corner UV values.
    fn torus(n: u32, m: u32, triangles: bool) -> (usize, Vec<u32>, Option<Vec<u32>>, Vec<u32>, Vec<[f32; 2]>) {
        let id = |i: u32, j: u32| (i % n) * m + j % m;
        let value = |i: u32, j: u32| i * (m + 1) + j;
        let (mut indices, mut corners) = (Vec::new(), Vec::new());
        for i in 0..n {
            for j in 0..m {
                let q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
                let order: &[usize] = if triangles { &[0, 1, 2, 0, 2, 3] } else { &[0, 1, 2, 3] };
                for &k in order {
                    indices.push(id(q[k].0, q[k].1));
                    corners.push(value(q[k].0, q[k].1));
                }
            }
        }
        let values = (0..=n).flat_map(|i| (0..=m).map(move |j| [i as f32, j as f32])).collect();
        let sizes = (!triangles).then(|| vec![4; (n * m) as usize]);
        ((n * m) as usize, indices, sizes, corners, values)
    }

    /// Refining stencils as exactly sized rows gives Far's stencil tables.
    #[test]
    fn stencils_match_opensubdiv_stencil_tables() -> Result<()> {
        use opensubdiv_rs::{far, sdc};
        for (triangles, levels, simple, limit) in [(false, 1, false, false), (false, 3, false, false),
            (true, 3, false, true), (false, 2, true, false), (true, 2, false, false)] {
            let (count, indices, sizes, _, _) = torus(6, 4, triangles);
            let plan = Plan::new(count, &indices, sizes.as_deref(), &[([0, 1], 2.5)], levels, simple, limit)?;
            let counts: Vec<usize> = sizes.clone().unwrap_or_else(|| vec![3; indices.len() / 3]).iter().map(|&n| n as usize).collect();
            let descriptor = far::TopologyDescriptor::new(count, &counts, &indices).with_creases(&[[0, 1]], &[2.5]);
            let options = sdc::Options { vtx_boundary_interpolation: sdc::VtxBoundaryInterpolation::EdgeOnly, ..Default::default() };
            let scheme = if simple { sdc::SchemeType::Bilinear } else { sdc::SchemeType::Catmark };
            let mut refiner = far::TopologyRefinerFactory::create(descriptor, scheme, options).map_err(|e| anyhow::anyhow!("{e:?}"))?;
            refiner.refine_uniform(far::UniformOptions::new(levels as usize));
            let table = if limit && !simple {
                far::StencilTableFactory::create_limit(&refiner)
            } else {
                far::StencilTableFactory::create(&refiner, far::StencilTableOptions {
                    generate_intermediate_levels: false, generate_control_verts: false })
            };
            assert_eq!(table.num_stencils(), plan.stencils.len());
            for (i, row) in plan.stencils.iter().enumerate() {
                let stencil = table.stencil(i);
                let expected: Vec<(u32, f32)> = stencil.indices.iter().map(|&i| i as u32).zip(stencil.weights.iter().copied()).collect();
                assert_eq!(row, &expected, "triangles {triangles} level {levels} simple {simple} limit {limit} row {i}");
                assert_eq!(row.capacity(), row.len(), "a stencil row holds only its weights");
            }
        }
        Ok(())
    }

    /// A layout's output counts are what the plan holds, and its weight
    /// bound covers the plan's weights, with and without UV seams.
    #[test]
    fn a_layout_counts_the_plan_it_describes() -> Result<()> {
        for (triangles, levels, simple, limit, channels) in [(false, 1, false, false, 0), (false, 3, false, true, 1),
            (true, 3, false, false, 2), (false, 2, true, false, 1), (true, 1, false, true, 0)] {
            let (count, indices, sizes, corners, values) = torus(8, 5, triangles);
            let uv: Vec<(&[u32], &[[f32; 2]])> = (0..channels).map(|_| (corners.as_slice(), values.as_slice())).collect();
            let layout = Layout::new(count, &indices, sizes.as_deref(), &[], levels, simple, limit, &uv)?;
            let (plan, refined) = Plan::build_with(&layout, &indices, sizes.as_deref(), &[], &uv)?;
            let case = format!("triangles {triangles} level {levels} simple {simple} limit {limit} channels {channels}");
            assert_eq!(layout.vertices, plan.stencils.len() as u64, "{case}");
            assert_eq!(layout.indices, plan.indices.len() as u64, "{case}");
            assert_eq!(layout.channels, refined.len(), "{case}");
            assert!(refined.iter().all(|values| values.len() as u64 == layout.vertices), "{case}");
            let weights: u64 = plan.stencils.iter().map(|row| row.len() as u64).sum();
            assert_eq!(weights, plan.stencils.iter().map(|row| row.capacity() as u64).sum::<u64>(), "{case}");
        }
        Ok(())
    }

    /// An `n` by `m` grid of quads, open on all four sides, its corners'
    /// UV values the vertices' own.
    fn grid(n: u32, m: u32) -> (usize, Vec<u32>, Vec<u32>, Vec<[f32; 2]>) {
        let id = |i: u32, j: u32| i * (m + 1) + j;
        let mut indices = Vec::new();
        for i in 0..n {
            for j in 0..m {
                indices.extend([id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let values = (0..=n).flat_map(|i| (0..=m).map(move |j| [i as f32, j as f32])).collect();
        (((n + 1) * (m + 1)) as usize, indices.clone(), indices, values)
    }

    /// Boundaries bound their rows by the boundary curve, and the weight
    /// bound still covers every row: an open grid, with and without a UV
    /// channel, and one large polygon, whose admission work and weight bound
    /// are both linear in its corners.
    #[test]
    fn boundary_rows_are_bounded_by_the_boundary_curve() -> Result<()> {
        let (count, indices, corners, values) = grid(6, 5);
        let sizes = vec![4; indices.len() / 4];
        for (levels, simple, limit, channels) in [(1, false, false, 0), (3, false, true, 1), (2, false, false, 1), (2, true, false, 0)] {
            let uv: Vec<(&[u32], &[[f32; 2]])> = (0..channels).map(|_| (corners.as_slice(), values.as_slice())).collect();
            let layout = Layout::new(count, &indices, Some(&sizes), &[], levels, simple, limit, &uv)?;
            let (plan, _) = Plan::build_with(&layout, &indices, Some(&sizes), &[], &uv)?;
            let weights: u64 = plan.stencils.iter().map(|row| row.len() as u64).sum();
            assert_eq!(layout.vertices, plan.stencils.len() as u64);
            assert_eq!(weights, plan.stencils.iter().map(|row| row.capacity() as u64).sum::<u64>());
        }
        let n = 10_000u32;
        let ring: Vec<u32> = (0..n).collect();
        // (Level two's face rows each reach the whole polygon: quadratic,
        // and real.)
        for (levels, limit) in [(1, false), (1, true)] {
            let start = std::time::Instant::now();
            let layout = Layout::new(n as usize, &ring, Some(&[n]), &[], levels, false, limit, &[])?;
            let counted = start.elapsed();
            let (plan, _) = Plan::build_with(&layout, &ring, Some(&[n]), &[], &[])?;
            let weights: u64 = plan.stencils.iter().map(|row| row.len() as u64).sum();
            // Level one's rows are the face point (every corner), boundary
            // vertex points and edge points.
            assert!(weights <= 8 * u64::from(n), "{n}-gon level {levels}: {weights} weights");
            assert!(counted < std::time::Duration::from_millis(500), "{n}-gon level {levels}: counted in {counted:?}");
        }
        Ok(())
    }

    #[test]
    fn counting_boundary_ngon_support_visits_each_corner_once() -> Result<()> {
        for n in [32u32, 256, 2048, 16384] {
            let face: Vec<_> = (0..n).collect();
            FAN_CORNER_VISITS.set(0);
            let layout = Layout::new(n as usize, &face, Some(&[n]), &[], 1, false, false, &[])?;
            assert_eq!(FAN_CORNER_VISITS.get(), n as usize);
            assert_eq!(layout.vertices, 2 * u64::from(n) + 1);
        }
        Ok(())
    }

    /// Two triangles share the side A–B and reuse two UV values on it in
    /// opposite order: OpenSubdiv splits a reused value by vertex, so the
    /// side carries two value edges, and two midpoint rows.
    #[test]
    fn reversed_reused_uv_values_split_their_side() -> Result<()> {
        let indices = [0, 1, 2, 1, 0, 3];
        let corners = [0, 1, 2, 0, 1, 3];
        let values = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]];
        let uv: [(&[u32], &[[f32; 2]]); 1] = [(&corners, &values)];
        for (levels, limit) in [(1, false), (2, true)] {
            let layout = Layout::new(4, &indices, None, &[], levels, false, limit, &uv)?;
            let (plan, refined) = Plan::build_with(&layout, &indices, None, &[], &uv)?;
            assert_eq!(layout.vertices, plan.stencils.len() as u64, "level {levels}");
            assert_eq!(refined[0].len(), plan.stencils.len());
        }
        Ok(())
    }

    #[test]
    fn two_quads_have_seven_geometric_edges_and_eight_split_value_edges() -> Result<()> {
        let indices = [0, 1, 4, 3, 1, 2, 5, 4];
        let corners = [0, 1, 4, 3, 4, 2, 5, 1];
        let (split, total) = opensubdiv_rs::far::split_corner_indices(&indices, 6, &corners)?;
        let edge_count = |ids: &[u32]| {
            let mut edges = std::collections::BTreeSet::new();
            for face in ids.chunks_exact(4) {
                for i in 0..4 {
                    let (a, b) = (face[i], face[(i + 1) % 4]);
                    edges.insert((a.min(b), a.max(b)));
                }
            }
            edges.len()
        };
        assert_eq!((edge_count(&indices), edge_count(&split), total), (7, 8, 8));
        let values = [[0., 0.]; 6];
        let uv = [(corners.as_slice(), values.as_slice())];
        let (plan, channels) = Plan::build(6, &indices, Some(&[4, 4]), &[], 1, false, false, &uv)?;
        assert_eq!(plan.stencils.len(), 18);
        assert_eq!(channels[0].len(), 18);
        Ok(())
    }

    /// Layout discovery fits its measured scratch peak on every topology family.
    #[test]
    fn a_layout_allocates_within_its_scratch() -> Result<()> {
        let (gc, gi, gcorners, gvalues) = grid(40, 30);
        let gsizes = vec![4; gi.len() / 4];
        let ring: Vec<u32> = (0..5_000).collect();
        let (tc, ti, tsizes, tcorners, tvalues) = torus(48, 32, false);
        let (rc, ri, _, rcorners, rvalues) = torus(48, 32, true);
        let creases: Vec<([u32; 2], f32)> = (0..31).map(|j| ([j, j + 1], 2.)).collect();
        type Case<'a> = (&'a str, usize, &'a [u32], Option<&'a [u32]>, &'a [([u32; 2], f32)], Vec<(&'a [u32], &'a [[f32; 2]])>);
        let own = |indices: &[u32]| -> (Vec<u32>, Vec<[f32; 2]>) {
            ((0..indices.len() as u32).collect(), indices.iter().map(|&v| [v as f32, 0.]).collect())
        };
        let (gown, gownvalues) = own(&gi);
        let (rown, rownvalues) = own(&ri);
        let cases: [Case; 8] = [
            ("discontinuous grid", gc, &gi, Some(&gsizes), &[], vec![(&gown, &gownvalues)]),
            ("discontinuous triangle torus", rc, &ri, None, &creases, vec![(&rown, &rownvalues), (&rcorners, &rvalues)]),
            ("grid", gc, &gi, Some(&gsizes), &[], vec![(&gcorners, &gvalues)]),
            ("polygon", ring.len(), &ring, Some(&[5_000]), &[], vec![]),
            ("quad torus", tc, &ti, tsizes.as_deref(), &creases, vec![]),
            ("seamed quad torus", tc, &ti, tsizes.as_deref(), &[], vec![(&tcorners, &tvalues), (&tcorners, &tvalues)]),
            ("triangle torus", rc, &ri, None, &[], vec![]),
            ("seamed triangle torus", rc, &ri, None, &creases, vec![(&rcorners, &rvalues)]),
        ];
        for (name, count, indices, sizes, creases, uv) in cases {
            let (layout, peak) = heap::peak(|| Layout::new(count, indices, sizes, creases, 3, false, true, &uv));
            layout?;
            let peak = usize::try_from(peak)?;
            let exact = Budget::new(peak);
            Layout::new_in(&exact, count, indices, sizes, creases, 3, false, true, &uv)?;
            assert_eq!(exact.available(), peak);
            let short = Budget::new(peak - 1);
            let error = Layout::new_in(&short, count, indices, sizes, creases, 3, false, true, &uv).unwrap_err();
            assert!(error.is::<vork_limits::host::Error>(), "{name}: {error}");
            assert_eq!(short.available(), peak - 1);

        }
        Ok(())
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn device_edge_preflight_consumes_its_scratch_reservation() {
        process_heap::isolated("layout_tests::device_edge_preflight_consumes_its_scratch_reservation", |heap| {
            let indices = [0, 1, 2, 2, 1, 3];
            let bytes = indices.len() * size_of::<u64>();
            let count = |room: &Budget| Plan::refined_counts_in(room, 4, &indices, None, 1);
            let exact = Budget::new(bytes);
            let baseline = heap.baseline();
            assert_eq!(count(&exact).unwrap(), (11, 36));
            assert_eq!(heap.read(), (baseline, baseline + bytes));
            assert_eq!(exact.available(), bytes);

            let short = Budget::new(bytes - 1);
            let error = count(&short).unwrap_err();
            assert!(matches!(error.downcast_ref::<vork_limits::host::Error>(),
                Some(vork_limits::host::Error::Capacity { phase: "subdivision device preflight edges", .. })));
            drop(error);
            assert_eq!(short.available(), bytes - 1);
            assert_eq!(heap.read().0, baseline);
        });
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn measured_split_layout_fits_exactly_and_unwinds_on_refusal() {
        process_heap::isolated("layout_tests::measured_split_layout_fits_exactly_and_unwinds_on_refusal", |heap| {
            let (n, indices, _, _) = grid(40, 30);
            let sizes = vec![4; indices.len() / 4];
            let corners: Vec<_> = (0..indices.len() as u32).collect();
            let values = vec![[0.; 2]; corners.len()];
            let uv = [(corners.as_slice(), values.as_slice())];
            let run = |room: &Budget| Layout::new_in(room, n, &indices, Some(&sizes), &[], 1, false, false, &uv);
            let baseline = heap.baseline();
            let layout = run(&Budget::new(usize::MAX)).unwrap();
            let (live, peak) = heap.read();
            assert_eq!(baseline, live);
            assert_eq!(layout.vertices, 9 * sizes.len() as u64);
            let peak = peak - baseline;
            let exact = Budget::new(peak);
            run(&exact).unwrap();
            assert_eq!(exact.available(), peak);
            let short = Budget::new(peak - 1);
            let error = run(&short).unwrap_err();
            assert!(matches!(error.downcast_ref::<vork_limits::host::Error>(), Some(vork_limits::host::Error::Capacity { .. })));
            drop(error);
            assert_eq!(short.available(), peak - 1);
            assert_eq!(heap.read().0, baseline);
        });
    }

    #[test]
    fn adjacency_refuses_before_visiting_pairs() {
        let required = (3 + 2) * size_of::<u32>();
        let room = Budget::new(required - 1);
        let unvisited = || -> std::iter::Empty<(u32, u32)> { panic!("read pairs before admission") };
        let error = Lists::of(&room, 2, 2, unvisited).err().unwrap();
        assert!(matches!(error.downcast_ref::<vork_limits::host::Error>(),
            Some(vork_limits::host::Error::Capacity { requested, available, .. })
                if *requested == required && *available == required - 1));
        assert_eq!(room.available(), required - 1);
        if let Some(oversize) = (u32::MAX as usize).checked_add(1) {
            let error = Lists::of(&room, 2, oversize, unvisited).err().unwrap();
            assert!(error.to_string().contains("u32 offset limit"));
        }
    }

    #[test]
    fn short_refiner_descriptor_phase_refuses_before_copying_faces() -> Result<()> {
        let indices = [0, 1, 2];
        let uv = [(&indices[..], &[[0., 0.]; 3][..])];
        let creases = [([0, 1], 1.)];
        let layout = Layout::new(3, &indices, None, &creases, 1, false, false, &uv)?;
        let required = size_of::<usize>() + size_of::<[u32; 2]>() + size_of::<f32>()
            + size_of::<opensubdiv_rs::far::FVarChannelDescriptor>();
        let room = Budget::new(required - 1);
        let mut output = Phase::default().reserve(&room, "test output")?;
        let error = Plan::build_in(&room, &mut output, &layout, &indices, None, &creases, &uv)
            .err().context("short descriptor phase succeeded")?;
        assert!(matches!(error.downcast_ref::<vork_limits::host::Error>(),
            Some(vork_limits::host::Error::Capacity { phase: "subdivision refiner descriptors", requested, available })
                if *requested == required && *available == required - 1), "{error:#}");
        assert_eq!(room.available(), required - 1);
        Ok(())
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn refiner_and_stencil_reservations_match_allocator_boundaries() {
        process_heap::isolated("layout_tests::refiner_and_stencil_reservations_match_allocator_boundaries", |heap| {
            let (n, indices, corners, values) = grid(24, 16);
            let sizes = vec![4; indices.len() / 4];
            let discontinuous: Vec<_> = (0..indices.len() as u32).collect();
            let split_values: Vec<_> = indices.iter().map(|&v| [v as f32, 0.]).collect();
            let channels = [(discontinuous.as_slice(), split_values.as_slice()), (corners.as_slice(), values.as_slice())];
            for uv in [&channels[..0], &channels[1..], &channels[..1], &channels[..]] {
                for (level, limit) in [(1, false), (2, false), (2, true)] {
                    let layout = Layout::new(n, &indices, Some(&sizes), &[], level, false, limit, uv).unwrap();
                    fn build<'a>(room: &'a Budget, layout: &Layout, indices: &[u32], sizes: &[u32], uv: &[(&[u32], &[[f32; 2]])])
                        -> Result<((Plan, Vec<Vec<[f32; 2]>>), Reservation<'a>)> {
                        let mut retained = Phase::default().reserve(room, "test output")?;
                        let plan = Plan::build_in(room, &mut retained, layout, indices, Some(sizes), &[], uv)?;
                        Ok((plan, retained))
                    }
                    let unlimited = Budget::new(usize::MAX);
                    let baseline = heap.baseline();
                    let (plan, retained) = build(&unlimited, &layout, &indices, &sizes, uv).unwrap();
                    let (live, high) = heap.read();
                    if uv.first().is_some_and(|first| first.0 == discontinuous) {
                        let side = (1usize << level) + 1;
                        assert_eq!(plan.0.stencils.len(), sizes.len() * side * side);
                    }
                    assert_eq!(usize::MAX - unlimited.available(), live - baseline);
                    drop(plan);
                    drop(retained);
                    assert_eq!(heap.read().0, baseline);
                    let peak = high - baseline;
                    let exact = Budget::new(peak);
                    drop(build(&exact, &layout, &indices, &sizes, uv).unwrap());
                    let short = Budget::new(peak - 1);
                    assert!(build(&short, &layout, &indices, &sizes, uv).is_err(), "level {level} limit {limit} channels {}: peak {peak}", uv.len());
                    {
                        let counted = layout.count_in(&exact, &indices, Some(&sizes), &[], uv).unwrap();
                        assert_eq!(counted.bytes(), live - baseline);
                        drop(counted);
                        assert!(layout.count_in(&short, &indices, Some(&sizes), &[], uv).is_err());
                    }
                    assert_eq!(short.available(), peak - 1);
                }
            }
        });
    }

    /// The actual allocator peak is the acceptance boundary on every topology
    /// family, including limit masks, UV seams, creases and bilinear rows.
    #[test]
    fn a_plan_allocates_within_its_layout() -> Result<()> {
        let (gc, gi, gcorners, gvalues) = grid(40, 30);
        let gsizes = vec![4; gi.len() / 4];
        let ring: Vec<u32> = (0..2_000).collect();
        let (tc, ti, tsizes, tcorners, tvalues) = torus(48, 32, false);
        let (rc, ri, _, rcorners, rvalues) = torus(48, 32, true);
        let creases: Vec<([u32; 2], f32)> = (0..31).map(|j| ([j, j + 1], 2.)).collect();
        type Case<'a> = (&'a str, usize, &'a [u32], Option<&'a [u32]>, &'a [([u32; 2], f32)], Vec<(&'a [u32], &'a [[f32; 2]])>);
        let own = |indices: &[u32]| -> (Vec<u32>, Vec<[f32; 2]>) {
            ((0..indices.len() as u32).collect(), indices.iter().map(|&v| [v as f32, 0.]).collect())
        };
        let (gown, gownvalues) = own(&gi);
        let (rown, rownvalues) = own(&ri);
        let cases: [Case; 8] = [
            ("discontinuous grid", gc, &gi, Some(&gsizes), &[], vec![(&gown, &gownvalues)]),
            ("discontinuous triangle torus", rc, &ri, None, &creases, vec![(&rown, &rownvalues), (&rcorners, &rvalues)]),
            ("grid", gc, &gi, Some(&gsizes), &[], vec![(&gcorners, &gvalues)]),
            ("polygon", ring.len(), &ring, Some(&[2_000]), &[], vec![]),
            ("quad torus", tc, &ti, tsizes.as_deref(), &creases, vec![]),
            ("seamed quad torus", tc, &ti, tsizes.as_deref(), &[], vec![(&tcorners, &tvalues), (&tcorners, &tvalues)]),
            ("triangle torus", rc, &ri, None, &[], vec![]),
            ("seamed triangle torus", rc, &ri, None, &creases, vec![(&rcorners, &rvalues)]),
        ];
        for (name, count, indices, sizes, creases, uv) in cases {
            for (levels, simple, limit) in [(1, false, false), (3, false, true), (2, true, false), (2, false, false)] {
                if name == "polygon" && levels > 1 && !simple {
                    continue; // Its face rows each reach the whole polygon.
                }
                let layout = Layout::new(count, indices, sizes, creases, levels, simple, limit, &uv)?;
                let (plan, held) = heap::peak(|| Plan::build_with(&layout, indices, sizes, creases, &uv));
                plan?;
                let case = format!("{name} level {levels} simple {simple} limit {limit}");
                let exact = Budget::new(held as usize);
                let mut retained = Phase::default().reserve(&exact, "test result")?;
                drop(Plan::build_in(&exact, &mut retained, &layout, indices, sizes, creases, &uv)?);
                drop(retained);
                assert_eq!(exact.available(), held as usize, "{case}");
                let short = Budget::new(held as usize - 1);
                let mut retained = Phase::default().reserve(&short, "test result")?;
                let refusal = Plan::build_in(&short, &mut retained, &layout, indices, sizes, creases, &uv)
                    .err().expect("one byte below the observed peak");
                assert!(refusal.is::<vork_limits::host::Error>(), "{case}: {refusal}");
                drop(layout.count_in(&exact, indices, sizes, creases, &uv).with_context(|| case.clone())?);
                assert!(layout.count_in(&short, indices, sizes, creases, &uv).is_err(), "{case}");
                assert_eq!(short.available(), held as usize - 1, "{case}");
            }
        }
        Ok(())
    }

    /// The fewest rows, the exact indices and the fewest plan bytes, from
    /// sizes alone, never exceed the plan's.
    #[test]
    fn least_is_below_the_plan() -> Result<()> {
        let (count, indices, sizes, _, _) = torus(8, 5, false);
        let (gc, gi, _, _) = grid(6, 5);
        let gsizes = vec![4; gi.len() / 4];
        let ring: Vec<u32> = (0..64).collect();
        for (count, indices, sizes) in [(count, &indices[..], sizes.as_deref()), (gc, &gi[..], Some(&gsizes[..])), (64, &ring[..], Some(&[64][..]))] {
            for levels in 0..4 {
                let faces = sizes.map_or(indices.len() / 3, <[u32]>::len);
                let least = Least::new(count, indices.len(), faces, levels);
                let layout = Layout::new(count, indices, sizes, &[], levels, false, false, &[])?;
                let (plan, _) = Plan::build_with(&layout, indices, sizes, &[], &[])?;
                let bytes: u64 = plan.stencils.iter().map(|row| 24 + 8 * row.len() as u64).sum::<u64>()
                    + 4 * plan.indices.len() as u64 + 4 * plan.primitive_ids.len() as u64;
                assert!(least.vertices <= plan.stencils.len() as u64);
                assert_eq!(least.indices, plan.indices.len() as u64);
                assert!(least.plan_bytes <= bytes, "level {levels}: least {} of {bytes}", least.plan_bytes);
            }
        }
        Ok(())
    }

    use vork_limits::test_heap as heap;
    #[global_allocator]
    static COUNTING: vork_limits::test_heap::Counting = vork_limits::test_heap::Counting;
}

#[cfg(test)]
mod provenance_tests {
    use super::*;
    #[test]
    fn descendants_retain_their_original_polygon_ordinal() {
        let indices = [0, 1, 4, 3, 1, 2, 5, 4];
        let plan = Plan::new(6, &indices, Some(&[4, 4]), &[], 2, true, false).unwrap();
        assert_eq!(plan.primitive_ids.len(), plan.indices.len() / 3);
        assert_eq!(plan.primitive_ids.iter().filter(|&&i| i == 0).count(), 32);
        assert_eq!(plan.primitive_ids.iter().filter(|&&i| i == 1).count(), 32);
    }
}
