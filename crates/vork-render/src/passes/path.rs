//! Retained path dispatch. The kernel uses the raster material table, surface
//! evaluation and programs (hit.slang), and the same per-frame TLAS/light
//! buffer; no second geometry, material or lighting install.
use crate::pipelines::buffer_entry;
use crate::slang_forward::CLOSEST_STAGE;
use crate::*;
use vork_slang::renderer_registry::{
    REG_CAMERA_SOLID_BATCH,
    REG_PATH_ANALYTIC_TERMS, REG_PATH_FIELD_BASE, REG_PATH_MEDIUM_PHASE_TERM,
    REG_PATH_INTERFACE_WORDS, REG_PATH_LAMP_REPLAY_PLANES, REG_PATH_MESH_BASE, REG_PATH_SURFACE_TERMS,
};

#[allow(dead_code)]
mod path_queue_tail {
    include!(concat!(env!("OUT_DIR"), "/path_queue_tail.rs"));
}
use path_queue_tail as layout;
pub(crate) use path_queue_tail::{BUILTIN_SURFACE_WIDTH, FLAT_LAMP_CAPACITY, MARKER_RECORD_LIT};
mod pool;
pub(crate) mod stages;
use stages::{Launch, PathStage};

include!(concat!(env!("OUT_DIR"), "/path_uniform.rs"));
const _: () = assert!(std::mem::size_of::<PathUniform>() == if cfg!(target_os="macos") {256} else {240});

/// Open-lighting record before the variable-length visibility contributions.
/// The trailing direction exists only when an installed lit program reads it.
#[repr(C)]
pub(crate) struct LitReceiver {
    color: [u32; 3],
    direct: [u32; 3],
    visibility_count: u32,
    normal: [u32; 3],
    opacity: u32,
    front_facing: u32,
    world: [u32; 3],
    rest: [u32; 3],
    tangent: [u32; 3],
    direction: [u32; 3],
}

impl LitReceiver {
    fn words(direction: bool) -> u32 {
        let bytes = if direction {
            std::mem::size_of::<Self>()
        } else {
            std::mem::offset_of!(Self, direction)
        };
        (bytes / std::mem::size_of::<u32>()) as u32
    }

    pub(crate) fn shader_layout(direction: bool) -> String {
        use std::fmt::Write;
        let words = Self::words(direction);
        let mut source = format!("static const uint lit_receiver_words = {words}u;\n");
        macro_rules! offsets {
            ($($field:ident),+ $(,)?) => {$(
                writeln!(
                    source,
                    concat!("static const uint lit_receiver_", stringify!($field), " = {}u;"),
                    std::mem::offset_of!(Self, $field) / std::mem::size_of::<u32>(),
                ).unwrap();
            )+};
        }
        offsets!(color, direct, visibility_count, normal, opacity, front_facing, world, rest, tangent);
        if direction {
            source.push_str("#define VORK_PATH_LIT_DIRECTION 1\n");
            offsets!(direction);
        }
        source
    }
}

/// Renderer object rows are split by material primitives and reordered during
/// draw grouping. Recover the authored mesh-instance identity of every row,
/// across all its material groups (u32::MAX for rows no draw uses).
/// This must never use a material ID, output segmentation ID, or TLAS primitive.
pub(crate) fn mesh_identities(draws: &[install::Draw], roots: &[install::MeshRoot]) -> Result<Vec<u32>> {
    let mut identities=std::collections::HashMap::new();
    let mut objects=vec![u32::MAX;roots.len()];
    for draw in draws {
        for object in draw.instances.clone() {
            let root=&roots[object as usize];
            // Material primitives share the imported path and both placement indices.
            let subtree_row = root.subtree_placement.map(|(_, row)| row);
            let key = (root.node, draw.gltf_path.identity(), subtree_row, root.instance_index);
            let next=u32::try_from(identities.len()).context("too many mesh identities")?;
            objects[object as usize]=*identities.entry(key).or_insert(next);
        }
    }
    Ok(objects)
}

/// Dielectric solids: mesh instances with a solid-transmission material group.
#[derive(Default)]
pub(crate) struct Solids {
    /// Per object row: its solid if the row's material transmits, else u32::MAX.
    pub(crate) boundaries: Vec<u32>,
    /// Per object row: the solid owning the row's mesh instance, opaque groups included.
    pub(crate) owners: Vec<u32>,
    pub(crate) count: u32,
}
pub(crate) fn solids(draws: &[install::Draw], roots: &[install::MeshRoot], materials: &[Material]) -> Result<Solids> {
    solids_for(draws, roots, |material|materials[material].solid_transmission)
}
pub(crate) fn solids_for(draws: &[install::Draw], roots: &[install::MeshRoot], transmits:impl Fn(usize)->bool) -> Result<Solids> {
    solids_for_draws(draws, roots, |draw| transmits(draw.material))
}
pub(crate) fn solids_for_draws(draws: &[install::Draw], roots: &[install::MeshRoot], transmits: impl Fn(&install::Draw) -> bool) -> Result<Solids> {
    let mut transmitting = draws.iter().filter(|draw| transmits(draw)).peekable();
    if transmitting.peek().is_none() {return Ok(Solids::default());}
    let meshes = mesh_identities(draws, roots)?;
    // Mesh identities are dense from 0; u32::MAX marks rows no draw uses.
    let mut solid_of = vec![u32::MAX; meshes.iter().filter(|&&m| m != u32::MAX).map(|&m| m as usize + 1).max().unwrap_or(0)];
    let mut boundaries = vec![u32::MAX; roots.len()];
    let mut count = 0u32;
    for draw in transmitting {
        for object in draw.instances.clone() {
            let solid = &mut solid_of[meshes[object as usize] as usize];
            if *solid == u32::MAX {
                *solid = count;
                count = count.checked_add(1).context("too many path dielectric boundaries")?;
            }
            boundaries[object as usize] = *solid;
        }
    }
    let owners = meshes.iter().map(|&mesh| solid_of.get(mesh as usize).copied().unwrap_or(u32::MAX)).collect();
    Ok(Solids { boundaries, owners, count })
}

/// Check all material ranges together, so a range boundary can close against
/// another range and excess uses of an edge still invalidate the proof.
fn closed_edges<K: Ord + std::hash::Hash + Copy>(triangles: impl Iterator<Item = [K; 3]>) -> bool {
    let (edges, collapsed) = crate::geometry::triangle_edge_uses(triangles);
    !collapsed && edges.values().all(|&uses| uses == (2, 0))
}

fn triangles(indices: &[u32]) -> impl Iterator<Item = [u32; 3]> + '_ {
    indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]])
}

struct BoundaryRange<'a> {
    geometry: &'a crate::geometry::Geometry,
    start: usize,
    end: usize,
    deform: bool,
}

type BoundaryRangeKey = (usize, usize, usize, bool);

impl<'a> BoundaryRange<'a> {
    fn key(&self) -> BoundaryRangeKey {
        (std::ptr::from_ref(self.geometry).addr(), self.start, self.end, self.deform)
    }

    fn for_draw(draw: &'a install::Draw, deform: bool) -> Option<Self> {
        let geometry = draw.exit_geometry.as_deref()?;
        let start = draw.primitive_start as usize * 3;
        let end = start + draw.count as usize;
        geometry.indices.get(start..end)?;
        Some(BoundaryRange { geometry, start, end, deform })
    }

    fn triangles(&self) -> impl Iterator<Item = [u32; 3]> + use<'a> {
        triangles(&self.geometry.indices[self.start..self.end])
    }

    fn welded_triangles<'w>(&self, welds: &'w std::collections::HashMap<usize, Vec<[u32; 3]>>)
        -> impl Iterator<Item = [(usize, [u32; 3]); 3]> + use<'a, 'w>
    {
        let address = self.key().0;
        let deform = self.deform;
        self.triangles().map(move |triangle| triangle.map(|index| {
            // Deformation can open a split seam. Its indices remain local.
            if deform { (address, [index, 0, 0]) }
            else { (0, welds[&address][index as usize]) }
        }))
    }
}

#[derive(Clone)]
pub(crate) enum SolidClosure {
    Closed,
    Open(std::rc::Rc<[BoundaryRangeKey]>),
    Unproven,
}

impl SolidClosure {
    pub(crate) fn open_on(&self, draw: &install::Draw) -> bool {
        let Self::Open(ranges) = self else { return false; };
        BoundaryRange::for_draw(draw, false).is_some_and(|range| ranges.binary_search(&range.key()).is_ok())
    }
}

fn boundary_closure(ranges: &[BoundaryRange<'_>], welds: &mut std::collections::HashMap<usize, Vec<[u32; 3]>>) -> SolidClosure {
    // Authored indices are local to one geometry. Check them before looking
    // for attribute splits in static geometry.
    if ranges.chunk_by(|a, b| std::ptr::eq(a.geometry, b.geometry))
        .all(|group| closed_edges(group.iter().flat_map(BoundaryRange::triangles)))
    {
        return SolidClosure::Closed;
    }
    for range in ranges.iter().filter(|range| !range.deform) {
        welds.entry(range.key().0).or_insert_with(|| {
            // The proof describes the rendered boundary. A tolerance would
            // seal real gaps in the proof while leaving them in the geometry.
            range.geometry.vertices.iter().map(|v| crate::geometry::weld_key(v.POSITION)).collect()
        });
    }
    let welds = &*welds;
    let (edges, collapsed) = crate::geometry::triangle_edge_uses(ranges.iter().flat_map(|range| range.welded_triangles(welds)));
    if !collapsed && edges.values().all(|&uses| uses == (2, 0)) {
        SolidClosure::Closed
    } else if ranges.iter().all(|range| !range.deform) && edges.values().any(|&(count, _)| count == 1) {
        // A single incident face is evidence of an opening. An inconsistent
        // winding or a seam that may move independently only defeats the proof.
        if ranges.len() == 1 {
            return SolidClosure::Open([ranges[0].key()].into());
        }
        // Follow shared edges from each opening. A disconnected opaque part
        // (for example a key legend) cannot make a closed glass part open.
        let mut adjacent = std::collections::HashMap::<_, Vec<usize>>::new();
        let mut faces = Vec::new();
        let mut queue = Vec::new();
        for (range_id, range) in ranges.iter().enumerate() {
            for [a,b,c] in range.welded_triangles(welds).filter(|[a,b,c]| a != b && b != c && a != c) {
                let face_edges = [[a,b], [b,c], [c,a]].map(|mut edge| { edge.sort_unstable(); edge });
                let face = faces.len();
                if face_edges.iter().any(|edge| edges[edge].0 == 1) { queue.push(face); }
                for edge in face_edges { adjacent.entry(edge).or_default().push(face); }
                faces.push((range_id, face_edges));
            }
        }
        let mut open = vec![false; ranges.len()];
        let mut visited = vec![false; faces.len()];
        while let Some(face) = queue.pop() {
            if std::mem::replace(&mut visited[face], true) { continue; }
            let (range, face_edges) = faces[face];
            open[range] = true;
            for edge in face_edges {
                if let Some(neighbors) = adjacent.remove(&edge) { queue.extend(neighbors); }
            }
        }
        SolidClosure::Open(ranges.iter().zip(open).filter(|(_, open)| *open).map(|(range, _)| range.key()).collect())
    } else {
        SolidClosure::Unproven
    }
}

/// Closure belongs to the owning mesh instance regardless of which material
/// group caused it to be tracked. The proof follows the root as rows are regrouped.
pub(crate) fn prove_solid_closure(solids: &Solids, draws: &[install::Draw], roots: &[install::MeshRoot], moving_positions: impl Fn(&install::Draw, usize) -> Option<bool>) -> Vec<SolidClosure> {
    if solids.count == 0 { return Vec::new(); }
    let mut ranges: Vec<_> = (0..solids.count).map(|_| Vec::new()).collect();
    let mut unknown = vec![false; solids.count as usize];
    for draw in draws {
        let mut owners: Vec<_> = draw.instances.clone()
            .filter_map(|row| solids.owners.get(row as usize).copied().filter(|&id| id != u32::MAX))
            .collect();
        owners.sort_unstable();
        owners.dedup();
        for owner in owners {
            let id = owner as usize;
            if let Some(range) = moving_positions(draw, roots[draw.object as usize].node)
                .and_then(|deform| BoundaryRange::for_draw(draw, deform))
            {
                ranges[id].push(range);
            } else {
                unknown[id] = true;
            }
        }
    }
    let mut cache = std::collections::HashMap::new();
    let mut welds = std::collections::HashMap::new();
    ranges.iter_mut().zip(unknown).map(|(ranges, unknown)| {
        if unknown { return SolidClosure::Unproven; }
        ranges.sort_unstable_by_key(BoundaryRange::key);
        let key: Vec<_> = ranges.iter().map(BoundaryRange::key).collect();
        cache.entry(key).or_insert_with(|| boundary_closure(ranges, &mut welds)).clone()
    }).collect()
}

/// A path solid's bounds in its object space and the object row whose transform places them.
pub(crate) struct PathSolid {
    pub(crate) lo: Vec3, pub(crate) hi: Vec3, pub(crate) row: u32,
    /// Conservative world-space surface bounds; moving/unknown geometry is infinite.
    pub(crate) contact_bounds: (Vec3,Vec3),
    /// Rest bounds of a closed, consistently placed domain. Shadow discovery
    /// refits deforming domains from the existing evaluated geometry bounds.
    pub(crate) shadow_bounds: Option<(Vec3,Vec3)>,
    /// World bounds of a closed solid that never moves or changes shape: every
    /// point the kernel lets it hold lies within them (placed_bounds). None for
    /// open, deforming, compute-placed or animated solids, which may hold any point.
    pub(crate) rest_bounds: Option<(Vec3,Vec3)>,
}

#[derive(Default)]
pub(crate) struct Occupancy {
    pub(crate) solids: Vec<PathSolid>,
    pub(crate) overlap: u32,
    /// The most bounded solids (fixed, or moved rigidly with their group)
    /// whose bounds hold one point.
    pub(crate) bounded_overlap: u32,
    /// Solids that may hold any point: open, deforming or compute-placed.
    pub(crate) unbounded: u32,
}

/// Unbounded solids a staged interior row holds beyond the bounded overlap.
/// With no more unbounded solids than this the row is a proof. Otherwise
/// (127,500 open rain streaks in Neon Street) the proof would need a row per
/// solid; real paths hold a few at once, and a path that fills its row asks
/// collection for wider rows and fewer simultaneous paths.
pub(crate) const UNBOUNDED_INTERIOR_ALLOWANCE: u32 = 16;

impl Occupancy {
    pub(crate) fn kernel_capacity(&self) -> u32 {
        kernel_boundaries(self.overlap)
    }

    /// The most solids one staged path retains at once. Before each crossing
    /// the kernel drops every tracked solid whose bounds cannot hold the hit
    /// point (reconcile_occupancy). The crossing then adds only the hit solid
    /// and contacts whose bounds hold that point (boundary_event), provisional
    /// entries and absent exits included, and camera containment adds only
    /// solids whose bounds hold the origin. Each solid appears once. So a path
    /// never holds more than the solids whose bounds hold one point: at most
    /// the bounded overlap plus every unbounded solid (open, deforming and
    /// compute-placed solids hold every point; animated groups overlap
    /// anything outside their group). Separated instances need one.
    pub(crate) fn interior_bound(&self) -> u32 {
        let solids = u32::try_from(self.solids.len()).unwrap_or(u32::MAX);
        if solids == 0 { 0 } else { self.overlap.min(self.bounded_overlap.saturating_add(self.unbounded)).clamp(1, solids) }
    }

    /// Descriptors in each staged path's initial interior row: the bound,
    /// unless more than UNBOUNDED_INTERIOR_ALLOWANCE unbounded solids make it
    /// larger than the bounded overlap plus that allowance.
    pub(crate) fn interior_row(&self) -> u32 {
        let bound = self.interior_bound();
        bound.min(self.bounded_overlap.saturating_add(UNBOUNDED_INTERIOR_ALLOWANCE).max(1))
    }

    pub(crate) fn refraction_capacity(&self, enabled: bool) -> u32 {
        // Thin-only walks retain a slot to distinguish them from disabled transport.
        if enabled { self.kernel_capacity().max(1) } else { 0 }
    }

    pub(crate) fn camera_exterior(&self, origins: impl FnOnce() -> Result<Option<Vec<(Vec3, f32)>>>) -> Result<bool> {
        Ok(self.solids.is_empty() || camera_exterior(&self.solids, origins()?.as_deref()))
    }
}

/// Each solid's bounds in its object space (the union of its material groups'
/// draw bounds); ±inf for solids that deform, displace,
/// whose groups do not share one transform, or that are open (a water plane, a
/// single-surface pane): an open solid stays the half-space its faces bound.
///
/// Also returns the occupancy capacity: a bound on how many solids' bounds can
/// hold one point at one time. Solids that never move overlap as their world
/// bounds do. A solid moved by animation moves rigidly with the nearest node on
/// its chain that animates itself (a transform track, an aim, a glTF clip); the
/// solids sampling one such node at the same time offset keep their relative placement, so they overlap
/// as their bounds do in that node's frame, whatever it does over time, scale
/// 0 included. Each such group can overlap anything, so their capacities add.
/// Animated materials do not move geometry.
#[allow(clippy::too_many_arguments)]
pub(crate) fn occupancy(solids: &Solids, draws: &[install::Draw], roots: &[install::MeshRoot], nodes: &[install::EvalNode], objects: &[Object], compute: Option<&crate::compute::Compute>, animation: &crate::animation::Plan, targets: &crate::targets::Plan) -> Occupancy {
    const EMPTY: (Vec3, Vec3) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    let count = solids.count as usize;
    if count == 0 {return Occupancy::default();}
    let mut local = vec![EMPTY; count];
    let mut first = vec![None::<usize>; count];
    let mut unbounded = vec![false; count];
    let mut geometry_unbounded=vec![false;count];
    let mut moving_geometry = vec![false; count];
    let mut computed_placement = vec![false; count];
    for (index, draw) in draws.iter().enumerate() {
        let device_placed = compute.is_some_and(|c| c.computed_draw(index));
        for object in draw.instances.clone() {
            let object = object as usize;
            let Some(&id) = solids.owners.get(object).filter(|&&id| id != u32::MAX) else {continue};
            let id = id as usize;
            local[id] = (local[id].0.min(draw.bounds.0), local[id].1.max(draw.bounds.1));
            moving_geometry[id] |= draw.evaluated();
            computed_placement[id] |= device_placed;
            let placement_unbounded=first[id].is_some_and(|other| !roots[other].same_placement(&roots[object]));
            geometry_unbounded[id] |= placement_unbounded;
            unbounded[id] |= placement_unbounded;
            first[id].get_or_insert(object);
            unbounded[id] |= !roots[object].closed_solid;
        }
    }
    let placed = |id: usize, model: Mat4| placed_bounds(local[id], model);
    let moves_itself = |node: usize| animation.transforms_node(node) || targets.aims[node].is_some()
        || (nodes[node].embedded.is_some() && nodes[node].dynamic);
    let mut fixed = Vec::new();
    let mut contact_bounds=vec![UNBOUNDED;count];
    let mut rest_bounds=vec![None;count];
    let mut groups = std::collections::HashMap::<(usize, u32), Vec<(Vec3, Vec3)>>::new();
    for id in 0..count {
        let Some(object) = first[id] else {continue};
        let root = &roots[object];
        // Static nodes between the solid and the node that moves it.
        let mut chain = Vec::new();
        let mut node = Some(root.frame());
        let mover = loop {
            let Some(n) = node else {break None};
            if moves_itself(n) {break Some(n);}
            chain.push(n);
            node = nodes[n].parent;
        };
        if count<=8 && !computed_placement[id] && !geometry_unbounded[id] && !moving_geometry[id] && mover.is_none() {
            contact_bounds[id]=placed(id,objects[object].model);
        }
        // Device placement precludes a world-space overlap proof. Its rigid
        // transform still places the local bounds through the canonical object row.
        if computed_placement[id] || unbounded[id] || moving_geometry[id] {fixed.push(UNBOUNDED); continue;}
        match mover {
            None => {
                let bounds=placed(id, objects[object].model);
                rest_bounds[id]=(bounds.0.is_finite() && bounds.1.is_finite()).then_some(bounds);
                fixed.push(bounds);
            }
            // An embedded glTF node's world comes from its asset pose, not this chain.
            Some(_) if chain.iter().any(|&n| nodes[n].embedded.is_some()) => fixed.push(UNBOUNDED),
            Some(mover) => {
                let relative = chain.iter().rev().fold(Mat4::IDENTITY, |m, &n| m * nodes[n].node.transform.matrix()) * root.local;
                // Instance pose sampling shifts the entire ancestor chain.
                let offset = root.time_offset_key();
                // Relative placement: the kernel's margin also grows with the
                // node's world translation, which this does not bound.
                groups.entry((mover, offset)).or_default().push(placed(id, relative));
            }
        }
    }
    // Each solid set is swept once. An unbounded solid holds every point, so
    // it adds one to the bound of every point: the full bound is the bounded
    // overlap plus the unbounded count.
    let unbounded_solids = fixed.iter().filter(|&&bounds| bounds == UNBOUNDED).count();
    fixed.retain(|&bounds| bounds != UNBOUNDED);
    let bounded_overlap = groups.values().fold(overlap_capacity(&fixed), |sum, group| sum.saturating_add(overlap_capacity(group)));
    let unbounded_solids = u32::try_from(unbounded_solids).unwrap_or(u32::MAX);
    let capacity = bounded_overlap.saturating_add(unbounded_solids);
    // A solid without a row is in no draw, so never hit or tracked; its row is unused.
    let solids = local.into_iter().zip(unbounded).zip(moving_geometry).zip(first).zip(contact_bounds).zip(rest_bounds).map(|((((((lo, hi), unbounded), moving), first), contact_bounds), rest_bounds)| {
        let shadow_bounds=(!unbounded).then_some((lo,hi));
        let (lo, hi) = if unbounded || moving {UNBOUNDED} else {(lo, hi)};
        PathSolid { lo, hi, row: first.unwrap_or_default() as u32, shadow_bounds, contact_bounds, rest_bounds }
    }).collect();
    Occupancy { solids, overlap: capacity, bounded_overlap, unbounded: unbounded_solids }
}
/// Whether a node's world position is fixed for the life of the install: no
/// transform track, glTF clip or aim moves it or any ancestor. An aim on the
/// node itself only turns it about that position.
pub(crate) fn position_at_rest(node: usize, nodes: &[install::EvalNode], animation: &crate::animation::Plan, targets: &crate::targets::Plan) -> bool {
    let moved = |n: usize| animation.transforms_node(n) || (nodes[n].embedded.is_some() && nodes[n].dynamic);
    !moved(node) && std::iter::successors(nodes[node].parent, |&n| nodes[n].parent).all(|n| !moved(n) && targets.aims[n].is_none())
}
/// Whether no camera sample can start inside a solid, so camera containment
/// (dielectric_scene.slang camera_occupancy) is empty for every sample of every
/// frame. `origins` are balls holding every origin of every reachable camera
/// (camera_program::origin_balls); None is a camera whose origins are unknown.
/// Every solid must be closed and at rest, and every ball must miss every
/// solid's placed bounds, which hold each point the kernel's bounds test
/// admits: then no containment candidate passes that test. Without a solid
/// there is nothing to be inside, whatever the cameras are or do.
pub(crate) fn camera_exterior(solids: &[PathSolid], origins: Option<&[(Vec3, f32)]>) -> bool {
    if solids.is_empty() {return true;}
    let Some(origins) = origins else {return false};
    solids.iter().all(|solid| solid.rest_bounds.is_some_and(|(lo, hi)|
        origins.iter().all(|&(centre, radius)| (lo - centre).max(centre - hi).max(Vec3::ZERO).length() > radius)))
}
/// Small register-resident interior list. Actual deeper nesting spills to the
/// device-backed material arena; scene size never grows invocation-private state.
pub(crate) const INLINE_BOUNDARIES: u32 = vork_slang::renderer_registry::REG_PATH_REGISTER_BOUNDARIES;
pub(crate) const BOUNDED_BOUNDARIES: u32 = vork_slang::renderer_registry::REG_PATH_BOUNDED_BOUNDARIES;
pub(crate) fn kernel_boundaries(capacity: u32) -> u32 {capacity.min(BOUNDED_BOUNDARIES + 1)}
/// Equal priorities preserve ordinary last-entered ownership. Disjoint static
/// surface bounds exclude simultaneous crossings even for open/unbounded media.
/// Unknown or moving surfaces retain the general contact transaction.
pub(crate) fn prove_plain_boundaries(solids: &[PathSolid], mut priorities: impl Iterator<Item=i32>) -> (bool, u64) {
    if let Some(first) = priorities.next() && priorities.any(|priority| priority != first) {
        return (false, 0);
    }
    if solids.iter().any(|solid| !solid.contact_bounds.0.is_finite() || !solid.contact_bounds.1.is_finite()) {
        return (false, 0);
    }
    // The bounded sweep can decline to prove disjointness. In that case keep
    // contact transactions, just as for overlapping or unknown surfaces.
    let (bound, pairs) = overlap_bound(solids.iter().map(|solid| solid.contact_bounds), true);
    (bound <= 1, pairs)
}
/// Object-space bounds under `model`, padded twice:
/// - by the f32 error of transforming them (cancellation included),
///   γ7·(|L|·r+|t|), with L, t the model's linear part and translation and r
///   the bounds' reach max(|lo|,|hi|);
/// - by the margin staged_transport.slang's solid_bounds_hold grants a point in object
///   space, γ7·(|W|·|p|+|W_t|) with W = model⁻¹. That margin grows with the
///   points it lets in: an object-space padding e covers it when
///   e ≥ A·e + c, with A = γ7·|L⁻¹|·|L| and c = γ7·|L⁻¹|·(|L|·r+2|t|), which
///   holds for e = ‖c‖∞/(1-‖A‖∞) while ‖A‖∞ < 1/2. |L|·e is its world size.
///
/// Every point the kernel lets a solid hold under `model` lies within the
/// result. Placements too ill-conditioned for that bound (‖A‖∞ ≥ 1/2, which
/// leaves room for e's own rounding), and singular ones (the kernel's test
/// holds every point there), are UNBOUNDED.
fn placed_bounds(bounds: (Vec3, Vec3), model: Mat4) -> (Vec3, Vec3) {
    let gamma = vork_slang::registry::FP32_GAMMA7;
    let (lo, hi) = crate::shadow_envelope::transformed(model, bounds);
    if crate::collapsed(model) {return UNBOUNDED;}
    let linear = glam::Mat3::from_mat4(model);
    let (l_abs, l_inv_abs) = (linear.abs(), linear.inverse().abs());
    let translation = model.w_axis.truncate().abs();
    let reach = bounds.0.abs().max(bounds.1.abs());
    let a = l_inv_abs * l_abs * gamma;
    let c = l_inv_abs * (l_abs * reach + 2. * translation) * gamma;
    let a_norm = (0..3).map(|i| a.row(i).element_sum()).fold(0_f32, f32::max);
    if !(a_norm < 0.5) {return UNBOUNDED;}
    let e = Vec3::splat(c.max_element() / (1. - a_norm));
    let error = (l_abs * reach + translation) * gamma + l_abs * e;
    let (lo, hi) = (lo - error, hi + error);
    if !lo.is_finite() || !hi.is_finite() {return UNBOUNDED;}
    (lo, hi)
}
/// Bounds that hold every point.
const UNBOUNDED: (Vec3, Vec3) = (Vec3::splat(f32::NEG_INFINITY), Vec3::splat(f32::INFINITY));
/// At most this many boxes hold any one point. Boxes holding a common point
/// overlap on every axis, so this is at most the fewest boxes overlapping on
/// one axis, and at most one more than the most boxes any one box intersects
/// (staged_transport.slang's camera_occupancy relies on it).
///
/// The pairwise degrees come from a sweep along the axis with that fewest
/// overlap: every box open at another's start shares that axis coordinate with
/// it, so each box meets fewer than the axis bound of them, and the sweep costs
/// O(n log n + n·bound) whatever the arrangement. Once a degree reaches the
/// axis bound less one the pairwise bound can no longer tighten it, so the
/// sweep stops. A sweep that would pass PAIR_TEST_BUDGET tests is not run:
/// the grid bound (grid_capacity) tightens the axis bound instead.
fn overlap_capacity(bounds: &[(Vec3,Vec3)]) -> u32 {
    overlap_bound(bounds.iter().copied(), false).0
}
/// overlap_capacity, or with `disjoint_only` whether it is at most one
/// (stopping at the first meeting pair), and the box pairs it tested.
fn overlap_bound(bounds: impl Iterator<Item = (Vec3, Vec3)>, disjoint_only: bool) -> (u32, u64) {
    // An empty box (a degenerate transform, or no geometry) bounds nothing.
    let mut boxes:Vec<_>=bounds.filter(|(lo,hi)|lo.cmple(*hi).all()).collect();
    // A universal box touches every nonempty box. Its degree plus one is
    // already the population, so the pairwise bound cannot tighten the axis bound.
    let universal = boxes.contains(&UNBOUNDED);
    if universal && boxes.iter().all(|b| *b == UNBOUNDED) {
        return (boxes.len() as u32, 0);
    }
    // Each axis: its peak overlap, and its overlapping pairs (the boxes open
    // at each entry), which are the pair tests a sweep along it makes.
    let (axis,bound,pairs)=(0..3).map(|axis| {
        let mut events:Vec<_>=boxes.iter().flat_map(|&(lo,hi)|[(lo[axis],false),(hi[axis],true)]).collect();
        // Entries precede exits at touching endpoints; roundoff cannot remove a solid.
        // Numeric equality also puts -0 and +0 at the same coordinate.
        events.sort_by(|a,b|a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        let mut active=0u32;let mut peak=0;let mut pairs=0u64;
        for (_,exit) in events {if exit {active-=1;} else {pairs+=u64::from(active);active+=1;peak=peak.max(active);}}
        (axis,peak,pairs)
    }).min_by_key(|&(_,peak,_)|peak).unwrap_or((0,0,0));
    // The pairwise bound is at least one for any box.
    if universal || bound<=1 { return (bound, 0); }
    // A sweep past the budget (a large lattice: every axis crowded, no two
    // boxes meeting) is replaced by the grid bound.
    if pairs>PAIR_TEST_BUDGET { return (bound.min(grid_capacity(&boxes)), 0); }
    let (u,v)=((axis+1)%3,(axis+2)%3);
    boxes.sort_by(|a,b|a.0[axis].total_cmp(&b.0[axis]));
    let mut degree=if disjoint_only {Vec::new()} else {vec![0u32;boxes.len()]};
    let mut open:Vec<usize>=Vec::new();
    let mut tests=0u64;
    for i in 0..boxes.len() {
        let (lo,hi)=boxes[i];
        open.retain(|&j|boxes[j].1[axis]>=lo[axis]);
        tests+=open.len() as u64;
        for &j in &open {
            let (a,b)=boxes[j];
            if a[u]<=hi[u] && lo[u]<=b[u] && a[v]<=hi[v] && lo[v]<=b[v] {
                if disjoint_only {return (bound, tests);}
                degree[i]+=1;degree[j]+=1;
                if degree[i].max(degree[j])+1>=bound {return (bound, tests);}
            }
        }
        open.push(i);
    }
    (degree.iter().max().map_or(1,|d|d+1).min(bound), tests)
}
/// Pair tests overlap_capacity spends tightening its axis bound (well under a
/// second of install on one core).
const PAIR_TEST_BUDGET: u64 = 1<<26;
/// Cells one box may count in grid_capacity; larger boxes count everywhere.
const GRID_BOX_CELLS: i128 = 64;
/// At most this many nonempty, non-universal boxes hold any one point: the
/// most boxes meeting one cell of a uniform grid, plus the boxes spanning
/// more than GRID_BOX_CELLS cells. A point lies in one cell, and every box
/// holding it meets that cell (floor of a positive scaling is monotone). The
/// cell is the median box extent, so most boxes meet at most eight cells and
/// the cost is linear in the boxes.
fn grid_capacity(boxes: &[(Vec3,Vec3)]) -> u32 {
    let all = u32::try_from(boxes.len()).unwrap_or(u32::MAX);
    let mut extents:Vec<f32>=boxes.iter().map(|(lo,hi)|(*hi-*lo).max_element()).filter(|e|e.is_finite()).collect();
    if extents.is_empty() {return all;}
    let middle=extents.len()/2;
    let cell=f64::from(*extents.select_nth_unstable_by(middle,f32::total_cmp).1);
    if !(cell>0. && cell.is_finite()) {return all;}
    let index=|v:f32|(f64::from(v)/cell).floor() as i64;
    let mut cells=std::collections::HashMap::<[i64;3],u32>::new();
    let mut large=0u32;
    for (lo,hi) in boxes {
        let (a,b)=(lo.to_array().map(index),hi.to_array().map(index));
        // Each axis spans at most 2^64 cells (infinite or huge extents
        // saturate the casts), so stopping once the partial product passes the
        // limit keeps every product below 2^71.
        let small=(0..3).try_fold(1i128,|cells,k|Some(cells*(i128::from(b[k])-i128::from(a[k])+1)).filter(|&c|c<=GRID_BOX_CELLS));
        if small.is_none() {large+=1;continue;}
        for x in a[0]..=b[0] {for y in a[1]..=b[1] {for z in a[2]..=b[2] {*cells.entry([x,y,z]).or_default()+=1;}}}
    }
    cells.values().copied().max().unwrap_or(0).saturating_add(large).min(all)
}

pub(crate) fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    use wgpu::ShaderStages as Stages;
    let mut entries = crate::pipelines::global_entries();
    entries.extend([
        wgpu::BindGroupLayoutEntry {
            binding: 11,
            visibility: Stages::COMPUTE,
            ty: wgpu::BindingType::AccelerationStructure {
                vertex_return: false,
            },
            count: None,
        },
        buffer_entry(
            12,
            Stages::COMPUTE,
            wgpu::BufferBindingType::Storage { read_only: true },
        ),
        wgpu::BindGroupLayoutEntry {
            binding: 13, visibility: Stages::COMPUTE,
            ty: wgpu::BindingType::Buffer {ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true, min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<PathUniform>() as u64)},
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 14,
            visibility: Stages::COMPUTE,
            // Transport reads the camera environment pass's value from the
            // sample's output pixel before writing the sample there.
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::ReadWrite,
                format: wgpu::TextureFormat::Rgba32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        },
        buffer_entry(
            15,
            Stages::COMPUTE,
            wgpu::BufferBindingType::Storage { read_only: true },
        ),
        buffer_entry(27, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
        pipelines::environment_texture_entry(16),
        buffer_entry(17, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
        buffer_entry(18, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
        buffer_entry(19, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(20, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(24, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(25, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(26, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
    ]);
    entries.push(buffer_entry(28, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }));
    for (binding,format) in [(21,wgpu::TextureFormat::Rg32Float),(22,wgpu::TextureFormat::Rgba16Float),(23,wgpu::TextureFormat::R32Uint)] {
        entries.push(wgpu::BindGroupLayoutEntry {binding,visibility:Stages::COMPUTE,ty:wgpu::BindingType::StorageTexture {access:wgpu::StorageTextureAccess::WriteOnly,format,view_dimension:wgpu::TextureViewDimension::D2},count:None});
    }
    for e in &mut entries {
        e.visibility = Stages::COMPUTE;
    }
    entries
}

// Medium integration alone can publish a camera hit that needs a second
// coverage walk. All first-output shaders consume the same stage-30 queue.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum MediumFirstOutputs {
    Coverage = 55,
    Opaque = 56,
    TriangleGuides = 57,
}

pub(crate) const MEDIUM_FIRST_OUTPUTS: u32 = MediumFirstOutputs::Coverage as u32;

impl MediumFirstOutputs {
    pub(crate) const VARIANTS: [Self; 3] = [Self::Coverage, Self::Opaque, Self::TriangleGuides];

    pub(crate) fn from_stage(mode: u32) -> Option<Self> {
        Self::VARIANTS.into_iter().find(|&variant| variant as u32 == mode)
    }

    fn in_common_setup(self, backend: wgpu::Backend) -> bool {
        backend == wgpu::Backend::Metal || self != Self::Opaque
    }
}

#[cfg(any(target_os = "macos", test))]
fn metal_coverage_required(scene: &crate::slang_forward::SlangScene, mode: u32) -> bool {
    mode == CLOSEST_STAGE && scene.native_triangle_closest && !scene.closest_filter_programs.is_empty()
}

#[cfg(any(target_os = "macos", test))]
struct MetalCallerPlan {
    table: bool,
    warm_alternate: bool,
}

#[cfg(any(target_os = "macos", test))]
fn metal_caller_plan(mode: u32, has_material_units: bool) -> MetalCallerPlan {
    // Medium coverage always uses the linkable caller, including with an
    // empty table. The opaque variant only has a standalone caller.
    match MediumFirstOutputs::from_stage(mode) {
        Some(_) => MetalCallerPlan { table: PathStage::of(mode).material_table, warm_alternate: false },
        None => MetalCallerPlan { table: has_material_units, warm_alternate: true },
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn engine_library_modes(backend: wgpu::Backend, common: bool) -> Vec<(u32, bool)> {
    let mut entries: Vec<_> = PathStage::engines()
        .flat_map(|stage| stage.flight.implementations().iter().map(|&flight| (stage.mode, flight)))
        .collect();
    entries.extend(MediumFirstOutputs::VARIANTS.into_iter()
        .filter(|variant| !common || variant.in_common_setup(backend))
        .map(|variant| (variant as u32, false)));
    entries
}


/// Independent scene facts that specialize the fixed binding module and camera invocation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct StageVariant {
    pub repeated_binding: bool,
    pub medium_sensor: bool,
    pub flight_sensor: bool,
}

impl StageVariant {
    pub(crate) fn select(mode: u32, repeated: bool, sensor: bool) -> Self {
        Self {
            repeated_binding: repeated && PathStage::of(mode).straight_medium,
            medium_sensor: sensor && PathStage::of(mode).sensor == stages::Sensor::Medium,
            flight_sensor: sensor && PathStage::of(mode).sensor == stages::Sensor::Flight,
        }
    }
}

/// Both offline preparation and installation enumerate these same engine inputs.
#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn visit_engine_batches(
    backend: wgpu::Backend,
    supports_builtin_compute: bool,
    exhaustive: bool,
    selected: &[u32],
    mut visit: impl FnMut(&crate::slang_forward::SlangScene, &mut [(u32, bool)]) -> Result<()>,
) -> Result<()> {
    let mut scene = crate::slang_forward::SlangScene::queued_mesh();
    scene.setup_catalogue = true;
    scene.native_curves = false;
    // A Vulkan Surface with glTF dielectric-only specular factors has a distinct
    // Fresnel response. Keep both engines available for every Surface layout.
    let mut visit = |scene: &crate::slang_forward::SlangScene, jobs: &mut [(u32, bool)]| -> Result<()> {
        visit(scene, jobs)?;
        if backend == wgpu::Backend::Vulkan {
            let mut surface: Vec<_> = jobs.iter().copied()
                .filter(|&(mode, _)| mode == crate::slang_forward::SURFACE_STAGE).collect();
            if !surface.is_empty() {
                let mut gltf = scene.clone();
                gltf.gltf_dielectric_specular = true;
                visit(&gltf, &mut surface)?;
            }
        }
        Ok(())
    };
    let mut visit = |scene: &crate::slang_forward::SlangScene, jobs: &mut [(u32, bool)]| -> Result<()> {
        visit(scene, jobs)?;
        let mut receivers: Vec<_> = jobs.iter().copied()
            .filter(|&(mode, _)| PathStage::of(mode).lit_direction).collect();
        if !receivers.is_empty() {
            let mut direction = scene.clone();
            direction.setup_lit_direction = true;
            visit(&direction, &mut receivers)?;
        }
        if backend == wgpu::Backend::Vulkan && supports_builtin_compute && jobs.contains(&(0, false)) {
            let mut callable = scene.clone();
            callable.surface_calls = Some(true);
            visit(&callable, &mut [(0, false)])?;
        }
        Ok(())
    };
    let mut visit_lamps = |scene: &crate::slang_forward::SlangScene, jobs: &mut [(u32, bool)]| -> Result<()> {
        visit(scene, jobs)?;
        let mut lamp_jobs: Vec<_> = jobs.iter().copied()
            .filter(|&(mode, flight)| PathStage::of(mode).lamp_hits && !flight).collect();
        if !lamp_jobs.is_empty() {
            let mut lamps = scene.clone();
            lamps.shared_lamp_hits = true;
            visit(&lamps, &mut lamp_jobs)?;
        }
        // An environment-only scene drops the local proposals from Surface.
        // Lamp counts share one recipe and choose flat or tree at run time.
        if !scene.path_field_sources && jobs.contains(&(crate::slang_forward::SURFACE_STAGE, false)) {
            let mut environment = scene.clone();
            environment.no_local_surface_sources = true;
            visit(&environment, &mut [(crate::slang_forward::SURFACE_STAGE, false)])?;
        }
        Ok(())
    };
    let mut visit_surface = |scene: &crate::slang_forward::SlangScene, jobs: &mut [(u32, bool)]| -> Result<()> {
        visit_lamps(scene, jobs)?;
        if exhaustive {
            for prune in &crate::slang_forward::STAGE_PRUNES {
                let mut pruned: Vec<_> = jobs.iter().copied().filter(|&(mode, flight)| prune.applies(scene, mode, flight)).collect();
                if pruned.is_empty() { continue; }
                let mut kept = scene.clone();
                (prune.keep)(&mut kept);
                visit_lamps(&kept, &mut pruned)?;
            }
        }
        let mut surface: Vec<_> = jobs.iter().copied().filter(|&(mode, _)| mode == crate::slang_forward::SURFACE_STAGE).collect();
        if exhaustive && !surface.is_empty() {
            let mut curves = scene.clone();
            curves.native_curves = true;
            visit_lamps(&curves, &mut surface)?;
            if surface.contains(&(0, false)) {
                curves.path_field_sources = true;
                visit_lamps(&curves, &mut [(0, false)])?;
            }
        }
        if surface.contains(&(0, false)) {
            if scene.surface_response.no_film() {
                let mut base = scene.clone();
                base.surface_response = crate::slang_forward::SurfaceResponse::Base;
                visit_lamps(&base, &mut [(0, false)])?;
            }
        }
        // The pane Surface and visibility variants exceed the plain donor's warmup budget.
        if exhaustive {
            let mut pane_jobs: Vec<_> = jobs.iter().copied()
                .filter(|&(mode, flight)| !flight && matches!(mode, 0 | 9)).collect();
            if !pane_jobs.is_empty() {
                let mut pane = scene.clone();
                pane.pane_connection = true;
                pane.triangle_flight = true;
                pane.procedural_hits = false;
                pane.native_curves = false;
                visit_lamps(&pane, &mut pane_jobs)?;
            }
        }
        Ok(())
    };
    let mut jobs = engine_library_modes(backend, !exhaustive && selected.is_empty());
    for mode in selected {
        anyhow::ensure!(jobs.iter().any(|&(known, _)| known == *mode), "unknown path stage {mode}");
    }
    if !selected.is_empty() {
        jobs.retain(|(mode, _)| selected.contains(mode));
    } else if !exhaustive {
        scene.surface_response = crate::slang_forward::SurfaceResponse::NoFilm;
        jobs.retain(|&(mode, flight)| !flight || mode == 46);
    }
    visit_surface(&scene, &mut jobs)?;
    for (repeated, sensor) in [(true, false), (false, true), (true, true)] {
        if sensor && !exhaustive { continue; }
        let mut variants: Vec<_> = jobs.iter().copied().filter(|&(mode, _)| {
            let variant = StageVariant::select(mode, repeated, sensor);
            variant.repeated_binding == repeated && (variant.medium_sensor || variant.flight_sensor) == sensor
        }).collect();
        if variants.is_empty() { continue; }
        let mut local = scene.clone();
        if repeated {
            local.medium = Some(std::sync::Arc::new(crate::medium::Native {
                homogeneous: true, repeated_homogeneous_binding: true, ..Default::default()
            }));
        }
        if sensor {
            std::sync::Arc::make_mut(local.camera.as_mut().expect("standard camera")).sensor = true;
        }
        visit_surface(&local, &mut variants)?;
    }
    // Keep both fixed medium engines in the setup catalogue. Thin scenes
    // use the original interval layout. Only the thick engine carries cells.
    let mut spatial_jobs: Vec<_> = jobs.iter().copied().filter(|&(mode, _)|
        PathStage::of(mode).medium_calls).collect();
    if !spatial_jobs.is_empty() {
        let mut local = scene.clone();
        local.medium = Some(std::sync::Arc::new(crate::medium::Native {
            spatial_majorants: true, ..Default::default()
        }));
        visit_surface(&local, &mut spatial_jobs)?;
        if exhaustive {
            spatial_jobs.retain(|&(mode, _)| {
                let variant = StageVariant::select(mode, false, true);
                variant.medium_sensor || variant.flight_sensor
            });
            std::sync::Arc::make_mut(local.camera.as_mut().unwrap()).sensor = true;
            visit_surface(&local, &mut spatial_jobs)?;
        }
    }
    // Ship and warm the volume-source receiver engine.
    // Installed scenes only supply its coefficient callables.
    let mut source_jobs: Vec<_> = jobs.iter().copied().filter(|&(mode, _)| PathStage::of(mode).volume_sources).collect();
    if !source_jobs.is_empty() {
        let mut local = scene.clone();
        local.medium = Some(std::sync::Arc::new(crate::medium::Native {
            volume_emitters: true, ..Default::default()
        }));
        visit_surface(&local, &mut source_jobs)?;
        std::sync::Arc::make_mut(local.medium.as_mut().unwrap()).spatial_majorants = true;
        visit_surface(&local, &mut source_jobs)?;
    }
    if !selected.is_empty() { return Ok(()); }
    if backend == wgpu::Backend::Metal {
        let mut triangle = scene.clone();
        triangle.native_triangle_closest = true;
        visit_surface(&triangle, &mut [(2, false)])?;
        triangle.closest_filter_programs.insert(0);
        visit_surface(&triangle, &mut [(2, false)])?;
    }
    // Both film configurations occur in ordinary scenes. Only the two
    // film-sensitive stages have a second raygen to install.
    use crate::slang_forward::SurfaceResponse;
    scene.surface_response = if scene.surface_response.no_film() { SurfaceResponse::Full } else { SurfaceResponse::NoFilm };
    jobs.retain(|&(mode, _)| PathStage::of(mode).film);
    visit_surface(&scene, &mut jobs)?;
    Ok(())
}

/// Setup order for path stages: the longest compiler and driver work first.
/// Curved traversal is a startup probe: leaving its driver build until the
/// short stages finish idles the other workers. Keep ordinary stages warm if
/// setup hits its time limit; within the flight-only stages, start the longest
/// light builds first.
fn warm_priority(mode: u32) -> u8 {
    PathStage::of(mode).warm
}

// The film-enabled stages belong behind the opaque stages. Workers can
// start the next group while
// the last driver job of the previous group is still in progress.
fn common_group(scene: &crate::slang_forward::SlangScene, mode: u32) -> usize {
    let stage = PathStage::of(mode);
    if stage.film && !scene.surface_response.no_film() { return 5; }
    if mode == crate::slang_forward::SURFACE_STAGE && !scene.triangle_flight { return 0; }
    stage.group.into()
}

/// Path setup jobs in order: longest first.
#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn setup_jobs(backend: wgpu::Backend, supports_builtin_compute: bool, selected: &[u32], exhaustive: bool) -> Result<Vec<WarmJob>> {
    let mut jobs = Vec::new();
    visit_engine_batches(backend, supports_builtin_compute, exhaustive, selected, |scene, batch| {
        let scene = std::sync::Arc::new(scene.clone());
        jobs.extend(batch.iter().copied()
            .map(|(mode, flight)| (scene.clone(), mode, flight)));
        Ok(())
    })?;
    if !exhaustive && selected.is_empty() && backend == wgpu::Backend::Vulkan {
        jobs.sort_by_key(|(scene, mode, _)| {
            let group = common_group(scene, *mode);
            // Start both opaque Surface builds before their shorter stages.
            (group, group == 0 && *mode != 0)
        });
    } else {
        jobs.sort_by_key(|(_, mode, _)| warm_priority(*mode));
    }
    Ok(jobs)
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn prepare_engine(r: &Renderer) -> Result<()> {
    let empty = crate::programs::Programs::default();
    // The offline engine batches describe independent compiler inputs. Queue
    // them together so a slow surface stage cannot hold back sensor and film.
    let mut batches = Vec::new();
    visit_engine_batches(r.adapter_info.backend, crate::slang_forward::PathTarget::supports_builtin_compute(r), true, &[], |scene, jobs| {
        batches.push((scene.clone(), jobs.to_vec()));
        Ok(())
    })?;
    let jobs: Vec<_> = batches.iter().flat_map(|(scene, stages)| {
        stages.iter().map(move |&(mode, flight)| (scene, mode, flight))
    }).collect();
    #[cfg(target_os = "macos")]
    let metal_sources = crate::metal_libraries::source_dir();
    crate::programs::parallel_map_with_limit(&jobs, crate::programs::preparation_workers(), |&(scene, mode, flight)| {
        let mut target = crate::slang_forward::PathTarget::new(r);
        if r.adapter_info.backend == wgpu::Backend::Vulkan && PathStage::of(mode).medium_leg_unit {
            target.split_medium_leg = true;
            scene.path_stage_units(&target, &empty, mode, flight, None, false)?;
            target.split_medium_leg = false;
        }
        let units = scene.path_stage_units(&target, &empty, mode, flight, None, false)?;
        #[cfg(target_os = "macos")]
        if let Some(directory) = &metal_sources {
            let source = std::str::from_utf8(&units[0].bytes)?;
            // Filtered traversal gets a scene's coverage evaluator when its
            // caller is assembled. This fixed unit is only half that library.
            if metal_coverage_required(scene, mode) {
                return Ok(());
            }
            let plan = metal_caller_plan(mode, false);
            for table in [Some(plan.table), plan.warm_alternate.then_some(!plan.table)].into_iter().flatten() {
                let source = metal::caller(source, table)?;
                // These are the fixed Path layout's texture, sampler, and hit
                // buffer argument tables. Larger scene layouts have other keys.
                use vork_slang::registry::{MATERIAL_SAMPLER_CAPACITY, MATERIAL_TEXTURE_CAPACITY, RAY_HIT_BUFFERS};
                use crate::binding_abi::{PATH_MATERIAL_TEXTURES, PATH_MATERIAL_SAMPLERS, PATH_RAY_HITS};
                let counts = [(PATH_MATERIAL_TEXTURES, MATERIAL_TEXTURE_CAPACITY), (PATH_MATERIAL_SAMPLERS, MATERIAL_SAMPLER_CAPACITY), (PATH_RAY_HITS, RAY_HIT_BUFFERS)];
                let source = wgpu::hal::metal::specialize_argument_arrays(&source, &counts)
                    .map_err(anyhow::Error::msg)?;
                crate::metal_libraries::capture(directory, &source)?;
            }
        }
        drop(units);
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}

/// The target answers hardware queries. Replay runs the same layout constructor
/// and accepts a recorded answer only for the exact native descriptor query.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PathCapabilities {
    limits: TraceLimits,
    compute_width: u32,
    #[cfg(not(target_os="macos"))]
    variable_descriptor_count: bool,
    #[cfg(not(target_os="macos"))]
    features: wgpu::wgt::FeatureBits,
    #[cfg(not(target_os="macos"))]
    descriptor_queries: std::collections::BTreeMap<String, bool>,
    layouts: std::collections::BTreeSet<String>,
    #[cfg(target_os="macos")]
    metal_functions: std::collections::BTreeMap<String, Vec<String>>,
}

impl PathCapabilities {
    pub(crate) fn capture(device: &wgpu::Device, prepare: bool) -> Result<(Self, Vec<blake3::Hash>)> {
        let mut receipt = Self {
            limits: TraceLimits::query(device).map_err(anyhow::Error::msg)?,
            compute_width: crate::slang_forward::PathTarget::compute_width(device),
            #[cfg(not(target_os="macos"))]
            variable_descriptor_count: unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }
                .context("expected Vulkan device")?.variable_descriptor_count_enabled(),
            #[cfg(not(target_os="macos"))]
            features: device.features().bits(),
            #[cfg(not(target_os="macos"))]
            descriptor_queries: Default::default(),
            layouts: Default::default(),
            #[cfg(target_os="macos")]
            metal_functions: Default::default(),
        };
        let recipes = receipt.recipes(Some(device), prepare)?;
        Ok((receipt, recipes))
    }

    fn layout(&mut self, textures: u32, samplers: u32, capture: Option<&wgpu::Device>) -> Result<ResolvedTraceLayout> {
        let entries = TraceLayout::from_limits(&self.limits).map_err(anyhow::Error::msg)?;
        let layout = resolve_trace_layout(entries, textures, samplers,
            #[cfg(not(target_os="macos"))]
            (wgpu::Features::from_bits(self.features).context("invalid path capability features")?, self.variable_descriptor_count),
            #[cfg(not(target_os="macos"))]
            |desc| {
                let words = wgpu::hal::vulkan::Device::variable_descriptor_query_inputs(self.variable_descriptor_count, desc);
                let key = blake3::hash(bytemuck::cast_slice(&words)).to_hex().to_string();
                if let Some(device) = capture {
                    self.descriptor_queries.insert(key.clone(), variable_descriptor_support(device, desc));
                }
                self.descriptor_queries.get(&key).copied().context("target receipt lacks current descriptor query")
            },
        )?;
        let key = layout.identity().to_hex().to_string();
        if capture.is_some() { self.layouts.insert(key.clone()); }
        anyhow::ensure!(self.layouts.contains(&key), "target receipt lacks current resolved layout");
        Ok(layout)
    }

    pub(crate) fn recipes(&mut self, capture: Option<&wgpu::Device>, prepare: bool) -> Result<Vec<blake3::Hash>> {
        let metal = cfg!(target_os = "macos");
        let backend = if metal { wgpu::Backend::Metal } else { wgpu::Backend::Vulkan };
        let compute = self.compute_width >= BUILTIN_SURFACE_WIDTH;
        let mut target = crate::slang_forward::PathTarget::for_keys(metal, compute, crate::disk_cache::Store::host_paths());
        target.limit_group_row(self.limits.max_compute_workgroups_per_dimension);
        let programs = crate::programs::Programs::default();
        let mut recipes = Vec::new();
        let jobs = setup_jobs(backend, compute, &[], false)?;
        if let Some((first, _, _)) = jobs.first() {
            let layout = self.layout(first.textures, first.samplers, capture)?;
            let layout_id = layout.identity();
            for (scene, mode, flight) in jobs {
                let units = if prepare {
                    scene.path_stage_units(&target, &programs, mode, flight, None, false)?
                } else {
                    scene.installed_stage_units(&target, &programs, mode, flight)?
                };
                let mut recipe = blake3::Hasher::new();
                recipe.update(layout_id.as_bytes()).update(&mode.to_le_bytes());
                for unit in &units { recipe.update(unit.digest.as_bytes()); }
                #[cfg(target_os="macos")]
                {
                    let forms = metal::warm_construction(&scene, mode, &units, layout.installed_capacity)?;
                    let key = recipe.clone().finalize().to_hex().to_string();
                    if capture.is_some() { self.metal_functions.insert(key.clone(), forms.clone()); }
                    anyhow::ensure!(self.metal_functions.get(&key) == Some(&forms), "target receipt lacks current Metal caller or function table");
                    recipe.update(&serde_json::to_vec(&forms)?);
                }
                #[cfg(not(target_os="macos"))]
                if let Some(stage) = units.first().filter(|stage| stage.builtin_compute) {
                    recipe.update(crate::path_trace::LayoutKey(layout_id).compute_recipe(stage.digest).as_bytes());
                } else {
                    crate::path_trace::setup_library_state(&mut recipe, !PathStage::of(mode).material_table);
                }
                recipes.push(recipe.finalize());
            }
        }
        recipes.sort_unstable_by_key(|hash| *hash.as_bytes());
        recipes.dedup();
        Ok(recipes)
    }
}

/// Prepare the exhaustive catalogue's path inputs on one thread, longest first,
/// while the raster catalogue installs. Slang runs under a small admission
/// reservation; the native builds wait for `warm_engines`, whose 6 GiB driver
/// reservations would otherwise starve the raster catalogue on 32 GB hosts.
pub(crate) fn prepare_exhaustive_until(r: &Renderer, finished: &std::sync::atomic::AtomicBool) -> Result<()> {
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    if let Some(backend) = r.setup_path_backend() {
        let programs = crate::programs::Programs::default();
        for (scene, mode, flight) in setup_jobs(backend, crate::slang_forward::PathTarget::supports_builtin_compute(r), &[], true)? {
            if finished.load(std::sync::atomic::Ordering::Relaxed) { break; }
            scene.path_stage_code(r, &programs, mode, flight, None)?;
        }
    }
    Ok(())
}

/// One setup warmup job: the scene configuration that selects its shader
/// recipe, the stage and whether it uses the flight implementation.
pub(crate) type WarmJob = (std::sync::Arc<crate::slang_forward::SlangScene>, u32, bool);

/// The common catalogue includes recipes for optional transport and specialised
/// volume bindings. Keep those out of the first-picture worker pool, where a
/// long driver call can delay publication of ordinary stages at the setup cap.
#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn first_picture_job((scene, mode, flight): &WarmJob) -> bool {
    // Ordinary straight camera paths, including glass, film and authored
    // closures; every lamp plan shares these recipes. Medium bindings have
    // their own recipes and follow the first-picture checkpoint.
    let queues = StageQueues {
        camera_boundary: true, solid: true, shadow_shade: true, deferred_mesh_sources: true,
        lit_receivers: true, lit_visibility: true, opaque_endpoints: true,
        ..Default::default()
    };
    !flight && scene.medium.is_none()
        && queues.stages(false).any(|(_, shader, _)| shader == *mode)
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn common_vulkan_jobs(r: &Renderer) -> Result<(Vec<WarmJob>, Vec<WarmJob>)> {
    let batches = setup_jobs(wgpu::Backend::Vulkan,
        crate::slang_forward::PathTarget::supports_builtin_compute(r), &[], false)?;
    Ok(batches.into_iter().partition(first_picture_job))
}

/// Warm straight-ray engines and representative propagation pipelines.
/// Every configuration shares one worker pool, so a long stage
/// of one configuration overlaps the others instead
/// of running after them on otherwise idle workers.
pub(crate) fn warm_engines(r: &Renderer, exhaustive: bool, selected: &[u32]) -> Result<()> {
    warm_engine_catalogue(r, exhaustive, selected, false)
}

pub(crate) fn warm_engine_catalogue(r: &Renderer, exhaustive: bool, selected: &[u32], medium_prepared: bool) -> Result<()> {
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    if let Some(backend) = r.setup_path_backend() {
        let mut jobs = setup_jobs(backend, crate::slang_forward::PathTarget::supports_builtin_compute(r), selected, exhaustive)?;
        if medium_prepared { jobs.retain(|(_, mode, _)| *mode != MEDIUM_FIRST_OUTPUTS); }
        warm_engine_jobs(r, &jobs, false)?;
    }
    r.errors.check()
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn warm_engine_jobs(r: &Renderer, jobs: &[WarmJob], checkpoint: bool) -> Result<()> {
    let Some((first, _, _)) = jobs.first() else { return Ok(()) };
    // The pipeline layout depends only on the material table capacity,
    // which every setup configuration shares.
    anyhow::ensure!(jobs.iter().all(|(scene, _, _)| (scene.textures, scene.samplers) == (first.textures, first.samplers)),
        "setup path configurations need one material table capacity");
    trace(r, first, Some((jobs, checkpoint)), &crate::programs::Programs::default(),
        TraceLayout::for_device(&r.device).map_err(anyhow::Error::msg)?, None,
        StageQueues { propagation:false, medium:false, first_outputs:None, mesh_sources:true, deferred_mesh_sources:true, fields:true, field_emitters:true, volume_emitters:true, camera_boundary: true, solid: true, weight_arrivals:true, measure_optics:true, thickness: true, walk: true, shadow_shade: true, physical_hair:true, lit_receivers:true, lit_visibility:true, opaque_endpoints:true, authored_queries:true })?;
    r.errors.check()
}
#[cfg(any(target_os="macos", test))]
#[path="path_metal.rs"]
pub(crate) mod metal;

#[derive(Clone)]
pub(crate) struct StageCode {
    pub(crate) fixed: bool,
    pub(crate) sensor_stage_53: bool,
    pub(crate) builtin_compute: bool,
    pub(crate) bytes: std::sync::Arc<[u8]>,
    pub(crate) digest: blake3::Hash,
}

impl StageCode {
    pub(crate) fn new(bytes: Vec<u8>, fixed: bool) -> Self {
        Self { fixed, sensor_stage_53: false, builtin_compute: false, digest: blake3::hash(&bytes), bytes: bytes.into() }
    }
}

impl From<Vec<u8>> for StageCode {
    fn from(bytes: Vec<u8>) -> Self {
        Self::new(bytes, false)
    }
}

struct CallableBank {
    policy: PathSpecialization,
    scene: crate::slang_forward::SlangScene,
    programs: crate::programs::Programs,
    layout: wgpu::PipelineLayout,
    #[cfg(any(target_os="linux",target_os="windows"))]
    key: crate::path_trace::LayoutKey,
    #[cfg(target_os="macos")]
    material_capacity: (u32,u32),
    code: Vec<(u32, Vec<StageCode>)>,
}

pub(crate) struct SourceUpdate {
    executables: Vec<(u32, crate::graph::TraceVariant)>,
    programs: crate::programs::Programs,
    code: Vec<(u32, Vec<StageCode>)>,
}

pub(crate) const GROUP_WIDTH: u32 = 32;

/// Ordinary, propagated and propagated-with-medium traversal all start a round
/// by reading the closest queue. Later field and medium stages may reuse it.
pub(crate) fn starts_closest_queue(mode: u32) -> bool {
    PathStage::of(mode).starts_closest_queue
}

fn finish_tiled_group(stages: usize, end_of_round: bool, next_round: usize, rounds: usize) -> bool {
    // Each indirect stage launches both its argument conversion and its consumer.
    // Charge two launches per stage so the serial encoder stays within the same
    // pass-count budget even when many rounds share a timestamp interval.
    stages >= crate::command_finish::METAL_SEGMENT_PASSES as usize / 2
        || end_of_round && (next_round == rounds || next_round.is_power_of_two())
}

/// Tiles per path settings page. A tile's records (one per stage) stay on one
/// page: the graph records each tile's stages as one native sequence bound to
/// a single bind group. A page holds at least one tile and otherwise stays
/// within `page_bytes`; every record offset in it is a valid dynamic offset.
fn uniform_page_tiles(stride: u64, stages: u64, max_buffer_size: u64, page_bytes: u64) -> Result<usize> {
    let tile = stride.saturating_mul(stages);
    anyhow::ensure!(stride > 0 && stages > 0 && tile <= max_buffer_size && tile - stride <= u64::from(u32::MAX),
        crate::gpu_memory::DeviceLimit(format!("one tile's {stages} path settings records of {stride} bytes exceed the {max_buffer_size}-byte buffer or dynamic-offset limit")));
    let tiles = (page_bytes.min(max_buffer_size) / tile).min((u64::from(u32::MAX) + stride) / tile).max(1);
    Ok(usize::try_from(tiles)?)
}

const SETTINGS_PAGE_BYTES: u64 = 16 << 20;

/// A recording keeps one settings record and one dispatch per tile and stage
/// until it is replayed. Refuse before allocating when they exceed `budget`
/// bytes: fewer simultaneous paths add tiles, and past this point the frame
/// would exhaust memory while recording instead of failing cleanly.
fn recording_fits(tiles: u64, stages: usize, stride: usize, budget: u64) -> Result<()> {
    let records = tiles.saturating_mul(stages as u64);
    let bytes = records.saturating_mul((stride + std::mem::size_of::<crate::graph::Dispatch>()) as u64);
    anyhow::ensure!(bytes <= budget, crate::gpu_memory::device_limit("path recording",
        format_args!("{bytes} bytes of settings and dispatch records for {tiles} tiles of {stages} stages"),
        format_args!("the {budget}-byte recording budget (a sixteenth of planning memory)"),
        "reduce overlapping glass geometry, resolution or samples"));
    Ok(())
}

/// Install-time proofs about queue producers. A false field means no launch of
/// that queue can do work for any frame covered by this install.
#[derive(Clone, Copy, Default)]
pub(crate) struct StageQueues {
    pub(crate) propagation: bool,
    pub(crate) medium: bool,
    pub(crate) first_outputs: Option<MediumFirstOutputs>,
    pub(crate) fields: bool,
    pub(crate) field_emitters: bool,
    pub(crate) volume_emitters: bool,
    pub(crate) mesh_sources: bool,
    pub(crate) deferred_mesh_sources: bool,
    pub(crate) camera_boundary: bool,
    pub(crate) solid: bool,
    pub(crate) walk: bool,
    pub(crate) weight_arrivals: bool,
    pub(crate) measure_optics: bool,
    pub(crate) thickness: bool,
    pub(crate) shadow_shade: bool,
    pub(crate) physical_hair: bool,
    pub(crate) opaque_endpoints: bool,
    pub(crate) authored_queries: bool,
    pub(crate) lit_receivers: bool,
    pub(crate) lit_visibility: bool,
}

impl StageQueues {
    pub(crate) fn plan_first_outputs(&mut self, needs_medium_outputs: bool,
        triangle_guides: bool, opaque_surfaces: impl FnOnce() -> bool) {
        self.first_outputs = (self.medium && needs_medium_outputs).then(|| {
            if crate::proofs::Group::Coverage.disabled() || self.fields || self.propagation {
                MediumFirstOutputs::Coverage
            } else if !self.solid && !self.camera_boundary && opaque_surfaces() {
                MediumFirstOutputs::Opaque
            } else if triangle_guides {
                MediumFirstOutputs::TriangleGuides
            } else {
                MediumFirstOutputs::Coverage
            }
        });
    }

    // Both coverage walkers can retain a second interior row while the
    // transport slot is parked. The opaque output stage never walks.
    fn interior_copies(self, first_outputs: bool) -> u64 {
        1 + u64::from(first_outputs && matches!(self.first_outputs,
            Some(MediumFirstOutputs::Coverage | MediumFirstOutputs::TriangleGuides)))
    }

    fn first_output_stage(self) -> u32 {
        self.first_outputs.map_or(stages::FIRST_OUTPUTS_STAGE, |variant| variant as u32)
    }

    fn stages(self, has_medium: bool) -> impl Iterator<Item = (u32, u32, bool)> {
        PathStage::engines().filter(move |stage| self.installs(stage.mode, has_medium)).map(move |stage| {
            let shader = if stage.mode == stages::FIRST_OUTPUTS_STAGE { self.first_output_stage() } else { stage.mode };
            (stage.mode, shader, stage.flight.uses(self.propagation))
        })
    }

    fn installs(self, mode: u32, has_medium: bool) -> bool {
        self.reachable(mode) && (has_medium || !PathStage::of(mode).requires_medium)
    }

    fn reachable(self, mode: u32) -> bool {
        match mode {
            2 | 3 => !self.propagation,
            46 | 47 | 51 | 52 => self.propagation && !self.medium,
            49 | 50 | 53 | 54 => self.propagation && self.medium,
            32 | 34 => !self.propagation,
            22 => self.deferred_mesh_sources,
            37 | 39 => self.fields && !self.propagation,
            38 => self.field_emitters || self.volume_emitters,
            40 => (self.field_emitters || self.volume_emitters) && self.walk,
            42 | 43 => self.weight_arrivals,
            44 => self.measure_optics,
            45 => self.measure_optics && self.walk,
            41 => self.thickness,
            12 => self.shadow_shade,
            13 => self.camera_boundary,
            14..=16 => self.solid,
            17 => self.walk && !self.propagation,
            48 => self.walk && self.propagation,
            19 => self.walk,
            25 => self.physical_hair,
            27 => self.opaque_endpoints,
            26 | 8 => self.lit_receivers,
            _ => true,
        }
    }
}

pub(crate) struct Trace {
    /// Live paths can hold dielectric interiors in the spill arena (the install has solids that can overlap).
    pub(crate) interiors: bool,
    builtin_compute: bool,
    pane_connection: bool,
    shared_lamp_hits: bool,
    opaque_triangle_paths: bool,
    segment_light_terms: bool,
    writes_aovs: bool,
    procedural_hits: bool,
    camera_environment_slot: Option<u32>,
    propagation_slot: u32,
    /// Stage 49's medium-leg callable (`PathStage::medium_leg_unit`): after the
    /// propagation unit and the flight sensor's camera units.
    medium_leg_slot: u32,
    queues: StageQueues,
    #[cfg(target_os="macos")]
    metal_launch: metal::Indirect,
    bank: Option<CallableBank>,
    executable: crate::graph::TraceVariant,
    stages: Vec<(u32,crate::graph::TraceVariant)>,
    max_invocations: u32,
    reflecting_lit: bool,
    lit_lobes: u32,
    lit_receiver_words: u32,
    globals: wgpu::BindGroupLayout,
    material: wgpu::BindGroupLayout,
    hits: wgpu::BindGroupLayout,
}

/// Device-owned state is shared by successive installations. The submit guard
/// covers every command segment of an exposure using these buffers.
#[derive(Default)]
pub(crate) struct Pool {
    buffers: std::sync::Mutex<std::collections::HashMap<&'static str, wgpu::Buffer>>,
    pub(crate) submit: std::sync::Mutex<()>,
}

impl Pool {
    /// Forget pooled buffers, so a test's next allocation has exactly its own size.
    #[cfg(test)]
    pub(crate) fn clear(&self) {
        self.buffers.lock().unwrap().clear();
    }
    fn buffer(&self, device: &wgpu::Device, label: &'static str, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.initialized_buffer(device, label, bytes, usage, |_| {})
    }

    pub(crate) fn initialized_buffer(&self, device: &wgpu::Device, label: &'static str, bytes: u64,
        usage: wgpu::BufferUsages, initialize: impl FnOnce(&wgpu::Buffer)) -> wgpu::Buffer {
        let mut buffers = self.buffers.lock().unwrap();
        if let Some(buffer) = buffers.get(label).filter(|buffer| buffer.size() >= bytes) {
            return buffer.clone();
        }
        if std::env::var_os("VORK_TRACE_OPEN").is_some() {
            diagnostic!("path pool allocate {label}: {bytes} bytes");
        }
        let buffer = crate::gpu_memory::buffer(device, &wgpu::BufferDescriptor {
            label: Some(label), size: bytes, usage, mapped_at_creation: false,
        });
        initialize(&buffer);
        buffers.insert(label, buffer.clone());
        buffer
    }
}

/// The most path slots one staged recording keeps live.
const MAX_LIVE_SLOTS: u32 = 1 << 20;

/// What bounds a staged recording's live path slots before its frame slot
/// exists: the dispatch limit, and the most samples one launch can batch per
/// pixel. `record` admits its slots within this bound, then narrows it by the
/// facts only the recording has (per-slot state against device memory, its
/// outputs and guides, the measured tile budget). The interior arena is sized
/// from the same bound, so admission cannot outgrow its reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotBound {
    pub(crate) dispatch: u32,
    pub(crate) batch: u32,
}
impl SlotBound {
    /// Slots for an image of `pixels`: no more than one batch of the whole image.
    pub(crate) fn live(self, pixels: u64) -> u64 {
        u64::from(self.dispatch).min(pixels.saturating_mul(u64::from(self.batch)))
    }
}

/// The admission bound of `view`'s staged recording in this installation.
/// Samples batch only without photons, shutter time, image producers, media
/// or catchers (all fixed by the install), and never beyond the view's samples
/// or one launch dimension.
pub(crate) fn slot_bound(s: &InstalledScene, r: &Renderer, view: &crate::views::ViewDesc) -> Option<SlotBound> {
    let path = s.path.as_ref()?;
    let render = match &view.kind {crate::views::ViewKind::Image {render,..} => &render.settings, _ => &s.render};
    let batches = s.photon_bounds.is_none()
        && s.render.motion_blur.as_ref().is_none_or(|shutter| shutter.shutter == 0.)
        && !s.animation.has_shutter_animation() && s.graph.views.image_renders().next().is_none()
        && path.media.is_none() && !s.has_catchers;
    let batch = if batches { render.settings.samples.min(r.device.limits().max_compute_workgroups_per_dimension).max(1) } else { 1 };
    Some(SlotBound { dispatch: MAX_LIVE_SLOTS.min(path.trace.max_invocations), batch })
}

/// The spill arena that holds a full interior row for every slot the largest
/// path view admits. Each live path owns `staged_interior_row` descriptors
/// (twice while a camera coverage walk is parked), so this is the most a frame
/// can retain while its rows hold. Slots come from `slot_bound` over the
/// live view table, evaluated per frame slot so a retained resize or sample
/// change sizes its arena from the views it records. `record` divides the bound arena by the
/// same row, so a capped arena admits fewer paths at once instead of failing.
pub(crate) fn interior_reservation(s: &InstalledScene, r: &Renderer) -> Option<u64> {
    use crate::materials::boundary_arena;
    let row = u64::from(s.staged_interior_row()) * interior_copies(s)?;
    if row == 0 {return None;}
    let slots = s.graph.views.entries.iter().filter_map(|view| {
        let [width, height] = view.extent;
        slot_bound(s, r, view).map(|bound| bound.live(u64::from(width) * u64::from(height)))
    }).max()?;
    let limits = r.device.limits();
    // Leave the scene most of the device; a smaller arena only admits fewer paths.
    let budget = (r.planning_memory(r.device_memory) / 32)
        .min(u64::from(limits.max_storage_buffer_binding_size)).min(limits.max_buffer_size);
    let nodes = slots.saturating_mul(row).min(budget / boundary_arena::NODE_BYTES).max(row);
    Some(boundary_arena::bytes(nodes))
}

/// Rows each live path can hold at once: its own, plus one for a parked
/// camera coverage walk. None without staged interiors.
pub(crate) fn interior_copies(s: &InstalledScene) -> Option<u64> {
    let trace = &s.path.as_ref().filter(|path| path.trace.interiors)?.trace;
    Some(trace.queues.interior_copies(true))
}

#[cfg(test)]
thread_local! {
    /// Each installation's path stage inputs, when a test asks for them.
    static INSTALLED_STAGES: std::cell::RefCell<Option<Vec<(crate::slang_forward::SlangScene, crate::programs::Programs, StageQueues)>>>
        = const { std::cell::RefCell::new(None) };
}

pub(crate) fn install_trace(
    r: &Renderer, scene: &crate::slang_forward::SlangScene,
    programs: &crate::programs::Programs,
    options: &crate::InstallOptions, queues: StageQueues,
) -> Result<Option<Trace>> {
    #[cfg(test)]
    INSTALLED_STAGES.with_borrow_mut(|installed| if let Some(installed) = installed {
        installed.push((scene.clone(), programs.clone(), queues));
    });
    // The no-op adapter can compile the real scene's units without making a
    // native pipeline. Every material-table stage shares these same units.
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    if r.check_scene_shaders() {
        let target = crate::slang_forward::PathTarget::new(r);
        let stages: Vec<_> = queues.stages(scene.medium.is_some()).into_iter()
            .map(|(_, mode, flight)| (mode, flight)).collect();
        crate::programs::parallel_map_with_limit(&stages, crate::programs::preparation_workers(), |&(mode, flight)| {
            scene.check_path_stage(&target, programs, mode, flight)
        })?;
    }
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    if r.prepare_path_units() {
        for (_, shader, flight) in queues.stages(scene.medium.is_some()) {
            let units = scene.path_stage_code(r, programs, shader, flight, None)?;
            #[cfg(test)]
            if r.adapter_info.backend == wgpu::Backend::Metal
                && let Some(directory) = std::env::var_os("VORK_INSTALLED_METAL_DIR") {
                let capacity = (scene.textures.max(vork_slang::registry::MATERIAL_TEXTURE_CAPACITY),
                    scene.samplers.max(vork_slang::registry::MATERIAL_SAMPLER_CAPACITY));
                if metal_coverage_required(scene, shader) {
                    let source = metal::filtered_caller(std::str::from_utf8(&units[0].bytes)?,std::str::from_utf8(&units[1].bytes)?,capacity)?;
                    let name = blake3::hash(source.as_bytes()).to_hex();
                    std::fs::write(std::path::Path::new(&directory).join(format!("{name}.metal")), source)?;
                    continue;
                }
                for (slot, unit) in units.iter().enumerate() {
                    let source = std::str::from_utf8(&unit.bytes)?;
                    let source = if slot == 0 { metal::caller(source, metal_caller_plan(shader, units.len() > 1).table)? } else {
                        metal::material(source, &format!("material_{}", unit.digest.to_hex()))?
                    };
                    let name = blake3::hash(source.as_bytes()).to_hex();
                    std::fs::write(std::path::Path::new(&directory).join(format!("{name}.metal")), source)?;
                }
            }
            drop(units);
        }
    }
    let capture_native_stages = false;
    #[cfg(all(target_os = "macos", test, feature = "macci-capture"))]
    let capture_native_stages = capture_native_stages || crate::macci_capture::enabled();
    if r.noop() && !capture_native_stages {
        return Ok(None);
    }
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    {
        let layout = TraceLayout::for_device(&r.device).map_err(anyhow::Error::msg)?;
        layout.room.check(scene.textures, scene.samplers).map_err(anyhow::Error::msg)?;
        let stages = trace(r, scene, None, programs, layout, Some(options), queues)?;
        // Capture installs and records the Metal stages on the no-op device.
        // The rest of the scene still uses the release-preparation path.
        Ok(stages.filter(|_| !r.noop()))
    }
    #[cfg(not(any(target_os="linux",target_os="windows",target_os="macos")))]
    anyhow::bail!("no path engine for this platform")
}

/// Material descriptor room above the minimum table, per type and shared.
#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MaterialRoom {
    textures: u32,
    samplers: u32,
    shared: u32,
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
impl MaterialRoom {
    const BASE: (u32, u32) = (vork_slang::registry::MATERIAL_TEXTURE_CAPACITY, vork_slang::registry::MATERIAL_SAMPLER_CAPACITY);

    /// Type-specific capacities, clamped for diagnostics in test builds.
    fn limits(self) -> (u32, u32) {
        let limits = (Self::BASE.0 + self.textures.min(self.shared), Self::BASE.1 + self.samplers.min(self.shared));
        #[cfg(feature = "test-support")]
        let limits = {
            let clamp = |key, limit: u32| std::env::var(key).ok()
                .and_then(|value| value.parse::<u32>().ok()).map_or(limit, |v| limit.min(v));
            (clamp("VORK_DIAG_STAGED_TEXTURE_LIMIT", limits.0), clamp("VORK_DIAG_STAGED_SAMPLER_LIMIT", limits.1))
        };
        limits
    }

    /// Refuse only a texture/sampler pair the device cannot bind together.
    fn check(self, textures: u32, samplers: u32) -> Result<(), String> {
        let (texture_limit, sampler_limit) = self.limits();
        let mut exceeded: Vec<_> = [("textures", textures, texture_limit), ("samplers", samplers, sampler_limit)]
            .into_iter().filter(|(_, needed, capacity)| needed > capacity)
            .map(|(resource, needed, capacity)| format!("{needed} material {resource} exceed staged capacity {capacity}"))
            .collect();
        let (textures, samplers) = (textures.max(Self::BASE.0), samplers.max(Self::BASE.1));
        let shared = Self::BASE.0 + Self::BASE.1 + self.shared;
        if exceeded.is_empty() && u64::from(textures) + u64::from(samplers) > u64::from(shared) {
            exceeded.push(format!("{textures} material textures and {samplers} material samplers exceed shared staged capacity {shared}"));
        }
        if exceeded.is_empty() { Ok(()) } else { Err(exceeded.join(", ")) }
    }

    /// The device-wide table: samplers up to their distinct keys, textures take the rest.
    fn partition(self) -> (u32, u32) {
        let samplers = self.samplers.min(self.shared);
        (Self::BASE.0 + self.textures.min(self.shared - samplers), Self::BASE.1 + samplers)
    }

    /// The device-wide table when the scene fits it, else one sized to the
    /// scene's samplers with the remaining shared room left to textures.
    fn capacity_for(self, textures: u32, samplers: u32) -> (u32, u32) {
        let partition = self.partition();
        if textures <= partition.0 && samplers <= partition.1 { return partition; }
        let samplers = samplers.clamp(Self::BASE.1, Self::BASE.1 + self.samplers.min(self.shared));
        (Self::BASE.0 + self.textures.min(self.shared - (samplers - Self::BASE.1)), samplers)
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TraceLimits {
    max_binding_array_elements_per_shader_stage: u32,
    max_binding_array_sampler_elements_per_shader_stage: u32,
    max_compute_workgroups_per_dimension: u32,
    #[cfg(not(target_os="macos"))]
    descriptors: crate::path_trace::DescriptorLimits,
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
impl TraceLimits {
    fn query(device: &wgpu::Device) -> Result<Self, String> {
        let limits = device.limits();
        Ok(Self {
            max_binding_array_elements_per_shader_stage: limits.max_binding_array_elements_per_shader_stage,
            max_binding_array_sampler_elements_per_shader_stage: limits.max_binding_array_sampler_elements_per_shader_stage,
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            #[cfg(not(target_os="macos"))]
            descriptors: crate::path_trace::descriptor_limits(device)?,
        })
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) struct TraceLayout {
    room: MaterialRoom,
    globals: Vec<wgpu::BindGroupLayoutEntry>,
    hits: Vec<wgpu::BindGroupLayoutEntry>,
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
impl TraceLayout {
    const BLOCKERS: u32 = 29;
    const LIT_CLOSURES: u32 = 30;
    const FILM: u32 = 31;

    pub(crate) fn global_entries(visibility: wgpu::ShaderStages) -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut globals = layout_entries();
        for binding in [Self::BLOCKERS, Self::LIT_CLOSURES, Self::FILM] {
            globals.push(buffer_entry(binding, visibility, wgpu::BufferBindingType::Storage { read_only: false }));
        }
        for entry in &mut globals { entry.visibility = visibility; }
        globals
    }

    pub(crate) fn material_entries(
        (textures, samplers): (u32, u32), visibility: wgpu::ShaderStages,
        metal: bool,
    ) -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut entries = pipelines::material_entries_for(textures, samplers);
        for entry in &mut entries {
            if !metal {
                entry.binding = crate::binding_abi::staged_material_binding(entry.binding);
            }
            entry.visibility = visibility;
        }
        entries.sort_by_key(|entry| entry.binding);
        entries
    }

    fn for_device(device: &wgpu::Device) -> Result<Self, String> {
        Self::from_limits(&TraceLimits::query(device)?)
    }

    fn from_limits(limits: &TraceLimits) -> Result<Self, String> {
        let visibility = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::RAY_GENERATION | wgpu::ShaderStages::CALLABLE;
        let globals = Self::global_entries(visibility);
        let hits = vec![crate::rt::hit_buffers_entry(0, visibility), wgpu::BindGroupLayoutEntry {
            binding: 1, visibility, ty: wgpu::BindingType::AccelerationStructure {vertex_return: false}, count: None,
        }];
        let base_textures = vork_slang::registry::MATERIAL_TEXTURE_CAPACITY;
        let base_samplers = vork_slang::registry::MATERIAL_SAMPLER_CAPACITY;
        let minimum = pipelines::material_entries_for(base_textures, base_samplers);
        let reserved: u32 = globals.iter().chain(&hits).chain(&minimum)
            .filter_map(|entry| entry.count).map(|count| count.get()).sum();
        let available = limits.max_binding_array_elements_per_shader_stage.checked_sub(reserved).ok_or("minimum material binding array capacity")?;
        #[cfg(target_os="macos")]
        let (texture_room, sampler_room, total_room) = {
            if limits.max_compute_workgroups_per_dimension < 1 { return Err("one Metal compute workgroup".into()); }
            (available, available, available)
        };
        #[cfg(not(target_os="macos"))]
        let (texture_room, sampler_room, total_room) =
            crate::path_trace::material_headroom(&limits.descriptors, &[&globals, &minimum, &hits])?;
        // Each wrap axis has three modes. Authored images specify both filters.
        // Imported images can also omit either of the six min or two mag filters.
        let sampler_keys = crate::materials::MATERIAL_SAMPLER_KEY_COUNT;
        let samplers = limits.max_binding_array_sampler_elements_per_shader_stage
            .min(sampler_keys).checked_sub(base_samplers).ok_or("minimum material sampler capacity")?.min(sampler_room);
        let room = MaterialRoom { textures: texture_room, samplers, shared: available.min(total_room) };
        Ok(Self {globals, hits, room})
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn missing_layout_requirement(device: &wgpu::Device) -> Option<String> {
    TraceLayout::for_device(device).err()
}

fn stage_specialization_opted_in(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

#[derive(Clone)]
struct PathSpecialization {
    variants: crate::pipelines::VariantCompile,
    retained: bool,
    setting: Option<bool>,
}

impl PathSpecialization {
    fn specialize_in_background(&self, scene: &crate::slang_forward::SlangScene, mode: u32) -> bool {
        let surface = cfg!(not(target_os="macos")) && mode == 0 && !scene.direct_surface_slots.is_empty();
        self.variants.specialize_path_calls(self.retained)
            && self.setting.unwrap_or(surface || scene.single_density_stage(mode))
    }
}

#[cfg(target_os="macos")]
fn specializes_stage(mode: u32, callables: usize, limit: usize) -> bool {
    if !PathStage::of(mode).direct { return false; }
    // Direct dispatch embeds every callable arm in the stage. Bound that fan-out
    // before starting a worker: large material banks cost both compile and hit time.
    if std::env::var_os("VORK_TRACE_OPEN").is_some() {
        diagnostic!("path stage {mode} direct dispatch: {callables} callable slots (limit {limit})");
    }
    (1..=limit).contains(&callables)
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn callable_bytes(code: &[StageCode], slots: impl Iterator<Item=usize>) -> usize {
    slots.fold(0usize, |total, slot| total.saturating_add(code[slot].bytes.len()))
}

// L4 native path compilation scales with the size of the SPIR-V input.
// Summing the generic caller and selected callees conservatively charges
// their shared code again. Retain the ordinary worker allowance as a floor.
#[cfg(any(target_os="linux",target_os="windows"))]
fn direct_working_set(caller: usize, arms: usize) -> u64 {
    use vork_limits::compiler::{DRIVER_PATH_BYTES_PER_CODE_BYTE, PATH_DRIVER_WORKING_SET};
    (caller.saturating_add(arms) as u64).saturating_mul(DRIVER_PATH_BYTES_PER_CODE_BYTE)
        .max(PATH_DRIVER_WORKING_SET)
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn vulkan_stage(
    r: &Renderer, scene: &crate::slang_forward::SlangScene, programs: &crate::programs::Programs,
    layout: &wgpu::PipelineLayout, key: crate::path_trace::LayoutKey, mode: u32, shader_mode: u32,
    code: &[StageCode], flight: bool, specialize: bool,
) -> Result<(crate::graph::TraceVariant, u32)> {
    // Other stages and retained edits still need the full material bank. Only
    // this executable uses the single-unit Vulkan compute layout.
    let code = if code[0].builtin_compute { &code[..1] } else { code };
    let slot = r.path_libraries.link_slot(mode, key, code);
    if std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some() {
        vork_slang::progress::line(format!("path trace: {} raygen bytes, {} callable groups{}", code[0].bytes.len(), code.len()-1,
            if slot.get().is_some() {", linked executable reused"} else {""}));
    }
    let (generic, limit) = crate::pipelines::try_init(&slot, || {
        let executable = crate::path_trace::Executable::new(&r.device, &r.compiler, layout.clone(),
            code, shader_mode, (&r.path_libraries, key))?;
        let limit = executable.max_invocations;
        let handle: std::sync::Arc<dyn wgpu::hal::PathTraceExecutable> = executable;
        Ok((crate::pipelines::Drawn::inline(handle), limit))
    })?;
    if !specialize || code[0].builtin_compute || !PathStage::of(shader_mode).direct {
        return Ok((generic.clone(), *limit));
    }
    let direct_bytes = match shader_mode {
        slang_forward::SURFACE_STAGE => callable_bytes(code, scene.direct_surface_slots.iter().copied()),
        _ => {
            let count = scene.medium.as_ref().map_or(0, |medium| medium.point_entries.len());
            let first = programs.callable_count() as usize + 1;
            callable_bytes(code, first..first + count)
        }
    };
    if std::env::var_os("VORK_TRACE_OPEN").is_some() {
        diagnostic!("path stage {shader_mode} direct dispatch: {} caller bytes, {direct_bytes} selected callable bytes", code[0].bytes.len());
    }
    if direct_bytes == 0 {
        return Ok((generic.clone(), *limit));
    }
    let target = crate::slang_forward::PathTarget::new(r);
    let device = r.device.clone();
    let libraries = r.path_libraries.clone();
    let layout = layout.clone();
    let installed = code.to_vec();
    let programs = programs.callable_bank();
    let scene = scene.clone();
    let specialized = crate::pipelines::Drawn::after_first_submit(generic.current(true).clone(), &r.compiler, mode,
        direct_working_set(code[0].bytes.len(), direct_bytes),
        move |compiler, mut permit| {
            permit.use_per_call_admission();
            let code = scene.path_stage_units(&target, &programs, shader_mode, flight,
                Some((&installed, &[0])), true)?;
            let executable = crate::path_trace::Executable::new(&device, compiler, layout,
                &code, shader_mode, (&libraries, key))?;
            Ok(executable as std::sync::Arc<dyn wgpu::hal::PathTraceExecutable>)
        });
    Ok((specialized, *limit))
}

// Each link takes its own stage code and returns its own pipeline and invocation
// limit. The shared surface code is prepared before either link. Building the
// integrator first and returning it at its original index therefore preserves
// every mode-to-pipeline mapping on any Vulkan adapter. It does the same links,
// but removes the integrator from the parallel batch during installation.
// L4 595.91.07 and 620.70.06: linking n-heist's density integrator after
// surface links slowed warm frames (19% and 7% in paired launches). Retire
// this dependency when alternating link orders on supported drivers and the
// shipping integrator no longer separates the warm-frame distributions.
fn link_scene_stages<T, S>(
    mut stages: Vec<(u32, u32, bool)>,
    density_integrator_first: bool,
    link: impl Fn(&(u32, u32, bool)) -> Result<T>,
    link_surface: impl FnOnce() -> Result<S>,
    link_batch: impl FnOnce(&[(u32, u32, bool)]) -> Result<Vec<T>>,
) -> Result<(S, Vec<T>)> {
    let prerequisite = if density_integrator_first
        && let Some(index) = stages.iter().position(|stage| stage.0 == slang_forward::MEDIUM_INTEGRATION_STAGE)
    {
        Some((index, link(&stages.remove(index))?))
    } else {
        None
    };
    let surface = link_surface()?;
    let mut linked = link_batch(&stages)?;
    if let Some((index, integrator)) = prerequisite {
        linked.insert(index, integrator);
    }
    Ok((surface, linked))
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
struct ResolvedTraceLayout {
    groups: [Option<(Vec<wgpu::BindGroupLayoutEntry>, bool)>; 4],
    immediate_size: u32,
    installed_capacity: (u32, u32),
    #[cfg(not(target_os="macos"))]
    native_groups: Vec<Vec<u32>>,
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
impl ResolvedTraceLayout {
    fn identity(&self) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        hash.update(format!("{:?}/{}", self.groups, self.immediate_size).as_bytes());
        #[cfg(not(target_os="macos"))]
        for group in &self.native_groups {
            hash.update(&(group.len() as u64).to_le_bytes());
            for word in group { hash.update(&word.to_le_bytes()); }
        }
        hash.finalize()
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn resolve_trace_layout(entries: TraceLayout, textures: u32, samplers: u32,
    #[cfg(not(target_os="macos"))] capabilities: (wgpu::Features, bool),
    #[cfg(not(target_os="macos"))] mut supports: impl FnMut(&wgpu::hal::BindGroupLayoutDescriptor) -> anyhow::Result<bool>,
) -> Result<ResolvedTraceLayout> {
    let visibility=wgpu::ShaderStages::COMPUTE;
    #[cfg(not(target_os="macos"))]
    let visibility=visibility|wgpu::ShaderStages::RAY_GENERATION|wgpu::ShaderStages::CALLABLE;
    // Fixed-count backends allocate the entire declaration for each bind group.
    let installed_capacity = (
        textures.max(vork_slang::registry::MATERIAL_TEXTURE_CAPACITY),
        samplers.max(vork_slang::registry::MATERIAL_SAMPLER_CAPACITY),
    );
    #[cfg(not(target_os="macos"))]
    let materials = {
        let capacity = entries.room.capacity_for(textures, samplers);
        let candidate = TraceLayout::material_entries(capacity, visibility, false);
        let flags = wgpu::hal::BindGroupLayoutFlags::VARIABLE_TEXTURE_COUNT | wgpu::hal::BindGroupLayoutFlags::PARTIALLY_BOUND;
        let desc = wgpu::hal::BindGroupLayoutDescriptor { label: None, entries: &candidate, flags };
        if supports(&desc)? {
            candidate
        } else {
            TraceLayout::material_entries(installed_capacity, visibility, false)
        }
    };
    #[cfg(target_os="macos")]
    let materials = TraceLayout::material_entries(installed_capacity, visibility, true);
    let mut groups = [
        Some((entries.globals, false)),
        Some((materials, cfg!(not(target_os="macos")))),
        None,
        Some((entries.hits, false)),
    ];
    for (entries, _) in groups.iter_mut().flatten() {
        for entry in entries { entry.visibility = visibility; }
    }
    #[cfg(not(target_os="macos"))]
    let native_groups = groups.iter().flatten().map(|(entries, variable)| {
        let (entries, flags) = wgpu::wgc::device::native_layout_entries(entries, capabilities.0, *variable)?;
        let desc = wgpu::hal::BindGroupLayoutDescriptor { label: None, entries: &entries, flags };
        let supported = *variable && capabilities.1 && supports(&desc)?;
        Ok(wgpu::hal::vulkan::Device::resolved_descriptor_inputs(capabilities.1, &desc, supported))
    }).collect::<Result<Vec<_>>>()?;
    Ok(ResolvedTraceLayout { groups, immediate_size: 0, installed_capacity,
        #[cfg(not(target_os="macos"))] native_groups })
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn variable_descriptor_support(device: &wgpu::Device, desc: &wgpu::hal::BindGroupLayoutDescriptor) -> bool {
    device.features().contains(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY) &&
        unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }.is_some_and(|hal| hal.supports_variable_descriptor_count(desc))
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn trace(r:&Renderer, scene:&crate::slang_forward::SlangScene,
    warm_jobs:Option<(&[WarmJob], bool)>, programs:&crate::programs::Programs, entries:TraceLayout, options:Option<&crate::InstallOptions>, queues:StageQueues)->Result<Option<Trace>> {
    let keep_bank = options.is_some_and(|opts| opts.previous_resources.is_some());
    let resolved = resolve_trace_layout(entries, scene.textures, scene.samplers,
        #[cfg(not(target_os="macos"))]
        (r.device.features(), unsafe { r.device.as_hal::<wgpu::hal::api::Vulkan>() }
            .is_some_and(|hal| hal.variable_descriptor_count_enabled())),
        #[cfg(not(target_os="macos"))]
        |desc| Ok(variable_descriptor_support(&r.device, desc)),
    )?;
    #[cfg(not(target_os="macos"))]
    let key = crate::path_trace::LayoutKey(resolved.identity());
    let ResolvedTraceLayout { groups, immediate_size, installed_capacity: material_capacity, .. } = resolved;
    let layouts = groups.map(|group| group.map(|(entries, variable_textures)| {
        let desc = wgpu::BindGroupLayoutDescriptor { label: Some("path trace group"), entries: &entries };
        if variable_textures { r.device.create_variable_texture_bind_group_layout(&desc) }
        else { r.device.create_bind_group_layout(&desc) }
    }));
    let layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("path trace"), bind_group_layouts: &layouts.each_ref().map(Option::as_ref), immediate_size,
    });
    let [Some(globals), Some(material), None, Some(hits)] = layouts else { unreachable!() };

    let trace_open = std::env::var_os("VORK_TRACE_OPEN").is_some();

    if let Some((jobs, checkpoint)) = warm_jobs {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut remaining = [const { AtomicUsize::new(0) }; 7];
        if checkpoint {
            for (scene, mode, _) in jobs.iter() {
                *remaining[common_group(scene, *mode)].get_mut() += 1;
            }
        }
        let started = std::time::Instant::now();
        // Start the longest driver builds as soon as their own input is ready.
        // Waiting for every Slang job first puts unrelated cache misses on their
        // critical path. Budget live stage builds against host headroom.
        // `setup_jobs` orders the jobs: see `warm_priority`.
        crate::programs::parallel_map_with_limit(jobs, crate::programs::preparation_workers(), |(scene, mode, flight)| {
            let (scene, mode, flight) = (&**scene, *mode, *flight);
            let input_start = started.elapsed();
            let code = scene.path_stage_code(r,programs,mode,flight,None)?;
            let driver_start = started.elapsed();
            let _stage = vork_slang::progress::announce("path stage", &mode.to_string());
            #[cfg(target_os="macos")]
            metal::warm_pipeline(r,&layout,scene,mode,&code,material_capacity)
                .with_context(|| format!("warm path stage {mode}"))?;
            #[cfg(not(target_os="macos"))]
            {
                // The ordinary camera and stages without a material table have a
                // complete executable before any scene supplies its callables.
                let link = !PathStage::of(mode).material_table;
                crate::path_trace::Executable::warm_stage(&r.device,&r.compiler,layout.clone(),&code,&r.path_libraries,key,mode,link)
                    .with_context(|| format!("warm path stage {mode}"))?;
            }
            if checkpoint {
                let group = common_group(scene, mode);
                if remaining[group].fetch_sub(1, Ordering::AcqRel) == 1 {
                    #[cfg(any(target_os="linux",target_os="windows"))]
                    if let Some(cache) = r.path_libraries.opened_cache() {
                        cache.checkpoint_setup_cache()?;
                        if trace_open { diagnostic!("saved path setup group {group}"); }
                    }
                }
            }
            if trace_open {
                let finish = started.elapsed();
                diagnostic!("path stage {mode}: input {:.3}s, driver {:.3}s (input {:.3}..{:.3}, driver {:.3}..{:.3})",
                    (driver_start - input_start).as_secs_f64(), (finish - driver_start).as_secs_f64(),
                    input_start.as_secs_f64(), driver_start.as_secs_f64(), driver_start.as_secs_f64(), finish.as_secs_f64());
            }
            Ok(())
        })?;
        if trace_open {
            diagnostic!("path engine warmup {:.3}s", started.elapsed().as_secs_f64());
        }
        return Ok(None);
    }
    // Warmup returns above. All rendering installs carry the delivery intent.
    let policy = PathSpecialization {
        variants: options.expect("render install options").variants.clone(),
        retained: keep_bank,
        setting: std::env::var_os("VORK_PATH_STAGE_SPECIALIZATION")
            .map(|value| stage_specialization_opted_in(Some(&value))),
    };
    // Stage zero prepares the material table shared by the other surface stages.
    let stage_code = |(mode, shader_mode, flight), surface: Option<&[StageCode]>| {
        if trace_open { diagnostic!("queued stage {mode}"); }
        // A volume source stage appends its own density callables to the surface bank.
        let stage = PathStage::of(mode);
        let reuse = surface.filter(|_| stage.surface_bank
            && !(stage.volume_sources && scene.medium.as_ref().is_some_and(|m| m.volume_emitters)))
            .map(|code| (code, &[0usize][..]));
        // Keep authored medium source in its callable so edits reuse the installed stage.
        scene.path_stage_code(r,programs,shader_mode,
            flight,reuse)
    };
    let install_stage = |mode, shader_mode, code: &[StageCode]| -> Result<_> {
        let specialize = policy.specialize_in_background(scene, shader_mode);
        #[cfg(target_os="macos")]
        {
            Ok((metal::pipeline(r,&layout,scene,shader_mode,code,material_capacity, specialize)?, u32::MAX))
        }
        #[cfg(not(target_os="macos"))]
        {
            vulkan_stage(r, scene, programs, &layout, key, mode, shader_mode, code,
                PathStage::of(mode).flight.uses(queues.propagation), specialize)
        }
    };
    let propagation_slot = programs.callable_count()+if queues.medium {scene.medium.as_ref().map_or(0,|m|m.point_entries.len() as u32)} else {0};
    let medium_leg_slot = propagation_slot + 1 + scene.camera.as_ref().filter(|camera| camera.sensor).map_or(0, |camera| camera.units.len() as u32);
    let mut remaining: Vec<_> = queues.stages(scene.medium.is_some()).collect();
    let surface_index = remaining.iter().position(|stage| stage.0 == slang_forward::SURFACE_STAGE).expect("surface engine");
    let surface = remaining.remove(surface_index);
    let surface_mode = surface.0;
    let surface_code = stage_code(surface, None)?;
    let build = |&stage: &(u32, u32, bool)| -> Result<_> {
        let mode = stage.0;
        let code = if mode == surface_mode { surface_code.clone() } else { stage_code(stage, Some(&surface_code))? };
        #[cfg(not(target_os="macos"))]
        anyhow::ensure!(!r.radv_aco_scratch_wrap || !PathStage::of(stage.1).medium_leg_unit || code.len() == medium_leg_slot as usize + 2,
            "path stage {mode}: the medium leg is callable {} of {}, not {medium_leg_slot}", code.len().saturating_sub(2), code.len() - 1);
        let (pipeline, limit) = install_stage(mode, stage.1, &code)?;
        let saved = (keep_bank && mode != surface_mode && PathStage::of(mode).material_table
            && code.len() > 1).then_some((mode, code));
        Ok(((mode, pipeline), limit, saved))
    };
    let density_integrator_first = r.adapter_info.backend == wgpu::Backend::Vulkan
        && scene.medium.as_ref().is_some_and(|medium| !medium.point_entries.is_empty());
    let workers = crate::programs::preparation_workers();
    let link_surface = || install_stage(surface_mode, surface.1, &surface_code);
    let ((executable, mut max_invocations), built) = if density_integrator_first || r.native_catalogue_cache().is_none() {
        link_scene_stages(remaining, density_integrator_first, build, link_surface,
            |batch| if queues.medium || queues.propagation {
                crate::programs::parallel_map_with_limit(batch, workers, build)
            } else {
                batch.iter().map(build).collect()
            })?
    } else {
        // Only stage code depends on the shared surface bank. Its driver link
        // can run alongside the scene's other links in the same bounded pool.
        remaining.sort_by_key(|&(mode, _, _)| warm_priority(mode));
        remaining.insert(0, surface);
        let mut linked = crate::programs::parallel_map_with_limit(&remaining, workers, build)?.into_iter();
        let ((_, executable), limit, _) = linked.next().expect("surface stage");
        ((executable, limit), linked.collect())
    };
    let mut stages = Vec::with_capacity(built.len());
    let mut saved_code = Vec::new();
    let builtin_compute = surface_code[0].builtin_compute;
    if keep_bank && surface_code.len() > 1 { saved_code.push((surface_mode, surface_code)); }
    for (stage, limit, saved) in built {
        stages.push(stage);
        max_invocations = max_invocations.min(limit);
        saved_code.extend(saved);
    }
    let bank=keep_bank.then(|| CallableBank { policy, scene:scene.clone(), programs:programs.callable_bank(), layout, #[cfg(not(target_os="macos"))] key, #[cfg(target_os="macos")] material_capacity, code:saved_code });
    #[cfg(target_os="macos")]
    let metal_launch = metal::Indirect::new(r);
    let camera_environment_slot=scene.environment.as_ref().is_some_and(|env|env.constant_camera.is_none()).then(||scene.camera.as_ref().map_or(0,|camera|camera.units.len() as u32));
    // Only a light with a finite position can produce an equiangular segment
    // sample. Arrival sensors also use the segment term boundary to map lengths.
    let segment_light_terms = queues.medium && (queues.measure_optics
        || scene.medium.as_ref().is_none_or(|medium| medium.local_lights));
    // With only covered, non-transmitting triangles, every continuation
    // consumes a scatter bounce. Other transport routes keep the full budget.
    let opaque_triangle_paths = scene.opaque_transport_surfaces && !queues.solid
        && !queues.propagation && !queues.walk && !queues.lit_receivers;
    Ok(Some(Trace {interiors: false, builtin_compute, pane_connection: scene.pane_connection, shared_lamp_hits: scene.shared_lamp_hits, opaque_triangle_paths,#[cfg(target_os="macos")] metal_launch,segment_light_terms,writes_aovs: programs.writes_aovs(),camera_environment_slot,propagation_slot,medium_leg_slot,procedural_hits:scene.procedural_hits,queues,lit_lobes:programs.max_lit_lobes(),lit_receiver_words:LitReceiver::words(programs.has_lit_direction()),reflecting_lit:programs.has_reflecting_lit(),bank,max_invocations,executable,stages,globals,material,hits}))
}

impl Trace {
    fn validate_interface_record(&self) -> Result<()> {
        // The interface record has two exclusive owners: boundary queues keep a
        // segment pair there, and installs without them lend its first planes to
        // lamp replay (install.rs admits replay only then).
        const _: () = assert!(REG_PATH_LAMP_REPLAY_PLANES <= REG_PATH_INTERFACE_WORDS);
        anyhow::ensure!(!(self.shared_lamp_hits && (self.queues.solid || self.queues.camera_boundary)),
            "lamp replay and boundary queues both claim the path interface record");
        Ok(())
    }
}

pub(crate) struct Pipeline {
    request_ready: Option<bool>,
    volume_bounces: u32,
    trace: Trace,
    adaptive: bool,
    random_walk: bool,
    media: Option<u32>,
}
impl Pipeline {
    pub(crate) fn has_callable_bank(&self) -> bool {
        self.trace.bank.is_some()
    }

    /// Publication is asynchronous. All slots and re-recordings in one shot
    /// must see the same choice, including slots created after publication.
    pub(crate) fn begin_request(&mut self, allow_specialized: bool) {
        let ready = self.variants().all(|stage| stage.ready() && (allow_specialized || !stage.deferred()));
        self.request_ready = Some(ready);
    }

    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    pub(crate) fn replace_surface(&self, r: &Renderer, old: &std::sync::Arc<vork_slang::Program>,
        new: std::sync::Arc<vork_slang::Program>) -> Result<Option<SourceUpdate>> {
        let trace = &self.trace;
        let Some(bank) = &trace.bank else { return Ok(None) };
        let mut programs = bank.programs.clone();
        let Some(slots) = programs.replace_surface(old, new) else { return Ok(None) };
        let mut scene = bank.scene.clone();
        scene.installed_inputs = crate::programs::session_inputs::current();
        scene.revision_files = vork_slang::RevisionFiles::current();
        let mut codes: Vec<(u32, Vec<StageCode>)> = Vec::new();
        let mut executables=Vec::new();
        for (mode, prior) in &bank.code {
        let native_closest = cfg!(target_os="macos") && *mode == CLOSEST_STAGE && scene.native_triangle_closest;
        let code = if native_closest {
            if scene.closest_filter_programs.contains(&(slots[0] as u32)) {
                scene.path_stage_code(r, &programs, *mode, false, None)?
            } else { prior.clone() }
        } else if let Some((_, updated)) = codes.first() {
            // Only these entries came from the edited material. Keep the
            // installed raygen and the stage's own density or other units.
            let mut code = prior.clone();
            for &slot in &slots {
                code[slot] = updated[slot].clone();
            }
            code
        } else {
            scene.path_stage_code(r, &programs, *mode, PathStage::of(*mode).flight.uses(trace.queues.propagation), Some((prior, &slots)))?
        };
        let specialize = bank.policy.specialize_in_background(&scene, *mode);
        #[cfg(target_os="macos")]
        let executable=metal::pipeline(r,&bank.layout,&scene,*mode,&code,bank.material_capacity,specialize)?;
        #[cfg(not(target_os="macos"))]
        let executable = vulkan_stage(r, &scene, &programs, &bank.layout, bank.key, *mode, *mode, &code,
            PathStage::of(*mode).flight.uses(trace.queues.propagation), specialize)?.0;
        executables.push((*mode,executable));
        codes.push((*mode,code));
        }
        Ok(Some(SourceUpdate { executables, programs, code:codes }))
    }

    pub(crate) fn replace_medium(&self, r: &Renderer, mut medium: crate::medium::Native) -> Result<Option<Trace>> {
        let Some(bank) = &self.trace.bank else { return Ok(None) };
        let Some(old) = &bank.scene.medium else { return Ok(None) };
        if medium.scattering_free != old.scattering_free || medium.emission_free != old.emission_free
            || medium.time_dependent != old.time_dependent || medium.tracking != old.tracking
            || medium.homogeneous != old.homogeneous || medium.sampled_error.is_some() {
            return Ok(None);
        }
        medium.repeated_homogeneous_binding = old.repeated_homogeneous_binding;
        medium.convex = old.convex;
        medium.work_limit = old.work_limit;
        medium.mesh_sources = old.mesh_sources;
        medium.local_lights = old.local_lights;
        medium.punctual_lights = old.punctual_lights;
        let mut scene = bank.scene.clone();
        scene.medium = Some(std::sync::Arc::new(medium));
        scene.installed_inputs = crate::programs::session_inputs::current();
        scene.revision_files = vork_slang::RevisionFiles::current();
        let options = crate::InstallOptions { variants: bank.policy.variants.clone(), previous_resources: Some(Default::default()), ..Default::default() };
        install_trace(r, &scene, &bank.programs, &options, self.trace.queues)
    }

    pub(crate) fn publish_medium(&mut self, trace: Trace) {
        self.trace = trace;
    }

    pub(crate) fn publish_surface(&mut self, update: SourceUpdate) {
        let trace = &mut self.trace;
        let bank = trace.bank.as_mut().unwrap();
        trace.writes_aovs = update.programs.writes_aovs();
        trace.lit_lobes = update.programs.max_lit_lobes();
        bank.programs = update.programs;
        bank.code = update.code;
        for (mode, executable) in update.executables {
            if mode == 0 {trace.executable = executable;} else {trace.stages.iter_mut().find(|(id,_)| *id == mode).unwrap().1 = executable;}
        }
    }

    pub(crate) fn adaptive(&self)->bool {self.adaptive}
    fn variants(&self) -> impl Iterator<Item = &crate::graph::TraceVariant> {
        std::iter::once(&self.trace.executable).chain(self.trace.stages.iter().map(|(_, stage)| stage))
    }
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn published_distinct_surface(&self) -> bool {
        let surface = &self.trace.executable;
        !std::sync::Arc::ptr_eq(surface.current(false), surface.current(true))
    }
    pub(crate) fn submitted(&self) {
        for stage in self.variants() { stage.submitted(); }
    }
    pub(crate) fn variants_ready(&self) -> bool {
        self.request_ready.unwrap_or_else(|| self.variants().all(|stage| stage.ready()))
    }
    pub(crate) fn deferred_variants(&self) -> usize {
        self.variants().filter(|stage| stage.deferred()).count()
    }
    pub(crate) fn new(r: &Renderer, trace: Trace, adaptive: bool, random_walk: bool,
        media: Option<u32>, volume_bounces: u32, options: &crate::InstallOptions) -> Self {
        #[cfg(any(test, feature = "test-support"))]
        let adaptive = adaptive && r.reference_transport_bounces.is_none();
        #[cfg(any(test, feature = "test-support"))]
        let volume_bounces = if options.test_participating_media {options.test_volume_bounces} else {volume_bounces};
        let _ = (r, options);
        Self { request_ready: None, volume_bounces, trace, adaptive, random_walk, media }
    }
}

/// First opportunity to stop, if the exposure has samples left after its pilot.
/// Use the full exposure budget, including when a session renders it in windows.
pub(crate) fn adaptive_pilot(budget: usize) -> Option<usize> {
    let pilot = ((budget as f32).sqrt() as usize).max(16);
    (pilot < budget).then_some(pilot)
}

pub(crate) fn variance_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
    let compute = wgpu::ShaderStages::COMPUTE;
    [buffer_entry(0, compute, wgpu::BufferBindingType::Storage {read_only: false}),
     buffer_entry(1, compute, wgpu::BufferBindingType::Uniform)]
}

pub(crate) fn variance_pipeline(r: &Renderer) -> &wgpu::ComputePipeline {
    let label = Some("adaptive pilot variance");
    r.pipelines.path_variance.get_or_init(|| {
        let group = r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label, entries: &variance_entries(),
        });
        let layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label, bind_group_layouts: &[Some(&group)], immediate_size: 0,
        });
        let shader = &native::PATH_VARIANCE_REDUCE;
        r.compiler.compute_entry(&layout, &native::shader_module(&r.device, shader), shader.entry, "adaptive pilot variance")
    })
}

fn variance_dispatch(r: &Renderer, moments: &wgpu::Buffer, width: u32, height: u32, samples: u32, threshold: f32) -> crate::graph::AdaptiveCheckpoints {
    let label = Some("adaptive pilot variance");
    let pipeline = variance_pipeline(r);
    let dispatch = |checkpoint: u32| {
        let config = [width, height, samples, threshold.to_bits(), checkpoint, 0, 0, 0];
        let size = init(&r.device, "adaptive pilot configuration", bytemuck::cast_slice(&config), wgpu::BufferUsages::UNIFORM);
        let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label, layout: &pipeline.get_bind_group_layout(0),
            entries: &[entry(0, moments.as_entire_binding()), entry(1, size.as_entire_binding())],
        });
        crate::graph::Dispatch::new(pipeline, bind, [width.div_ceil(8), height.div_ceil(8), 1])
    };
    let first = adaptive_pilot(samples as usize).expect("active adaptive budget") as u32;
    let reductions = std::iter::successors(Some(first), |n| n.checked_mul(2))
        .take_while(|&n| n < samples).map(dispatch).collect();
    crate::graph::AdaptiveCheckpoints { support: dispatch(0), reductions }
}

/// One transport launch: columns `x..end_x` of every `stride`-th row from
/// `row`, `rows` rows in all, over a range of sample planes. With `skip`, the
/// launch passes over every `skip`-th of those rows, starting with the first.
/// `leaves` is the range of leaf tiles it covers, in recording order.
#[derive(Clone)]
pub(crate) struct Chunk {
    columns: [u32; 2],
    row: u32,
    stride: u32,
    skip: u32,
    rows: u32,
    first_plane: u32,
    planes: u32,
    leaves: std::ops::Range<u32>,
}

impl Chunk {
    /// Pixels of one sample plane.
    fn pixels(&self) -> u32 { (self.columns[1] - self.columns[0]) * self.rows }
    pub fn rays(&self, remaining_planes: u32) -> u32 {
        self.pixels() * self.planes.min(remaining_planes.saturating_sub(self.first_plane))
    }
    /// The shader's tile: first column, first row, skipped period, row stride.
    fn tile(&self) -> [u32; 4] { [self.columns[0], self.row, self.skip, self.stride] }
    /// The image row of the launch's `k`-th row.
    #[cfg(test)]
    fn image_row(&self, k: u32) -> u32 {
        let step = if self.skip > 1 { k + k / (self.skip - 1) + 1 } else { k };
        self.row + step * self.stride
    }
    /// Leaves always run in order. A larger block runs only when it starts
    /// at the next uncovered leaf and the measured cost fits it in the budget.
    pub fn is_leaf(&self) -> bool { self.leaves.len() == 1 }
    pub fn starts_at(&self, leaf: u32) -> bool { self.leaves.start == leaf }
    pub fn end(&self) -> u32 { self.leaves.end }
}

/// One view's measured cost is shared by all slots. The leaf capacity belongs
/// to this recording; its chunks are the launches it may choose between.
pub(crate) struct TileBudget {
    pub cost: crate::raster_budget::Budget,
    pub host_timed: bool,
    limit: u32,
    recorded: u32,
    leaf: u32,
    pub chunks: Vec<Chunk>,
    /// Leaves per plane group: one whole image.
    pub leaves: u32,
    /// A cold recording also holds blocks of leaves and of plane groups.
    pub grows: bool,
    /// Every leaf interleaves rows across the whole image, so each timed
    /// launch samples the image's mix of pixels and may size the next block.
    /// Otherwise a block waits until the frame has timed one whole image.
    pub interleaved: bool,
}

pub(crate) const COLD_RAY_MS: f64 = 0.025;

impl TileBudget {
    #[cfg(test)]
    pub(crate) fn cold_interleaved_for_tests() -> Self {
        Self { cost: Default::default(), host_timed: false, limit: u32::MAX, recorded: u32::MAX, leaf: 1, chunks: Vec::new(),
               leaves: 1, grows: true, interleaved: true }
    }

    /// Contiguous 32-pixel leaves over two rows of `columns` leaves, whose
    /// whole image may run as one block.
    #[cfg(test)]
    pub(crate) fn cold_narrow_for_tests(columns: u32) -> Self {
        let (chunks, leaves, interleaved) = tile_chunks([32 * columns, 2], [32, 1], 1, 1, 2, true, 64 * u64::from(columns));
        Self { chunks, leaves, interleaved, ..Self::cold_interleaved_for_tests() }
    }

    /// The last narrow leaf of the first plane group closes the image whose
    /// timings will admit a subsequent whole-image block.
    pub(crate) fn closes_contiguous_image(&self, index: usize) -> bool {
        self.grows && !self.interleaved && self.chunks[index].is_leaf()
            && self.chunks[index].end() == self.leaves
    }

    fn capacity(cost: &crate::raster_budget::Budget, limit: u32) -> u32 {
        // A cold ray is charged 25 microseconds, including its continuations.
        cost.groups(COLD_RAY_MS).min(limit)
    }

    pub fn needs_resize(&self) -> bool {
        let next = Self::capacity(&self.cost, self.limit);
        next < self.leaf || (next > self.recorded &&
            (next == self.limit || next >= self.recorded.saturating_mul(2)))
    }

    /// The worst cost per ray of any interval timed so far: this frame's live
    /// readbacks, and the accepted history when there is one.
    pub fn ray_ms(&self, live_ms: f64) -> f64 {
        if self.cost.measured() { self.cost.unit_ms(COLD_RAY_MS).max(live_ms) }
        else if live_ms > 0. { live_ms } else { COLD_RAY_MS }
    }

}

/// Reverse the low `bits` bits of `value`.
fn reverse_bits(value: u32, bits: u32) -> u32 {
    if bits == 0 { 0 } else { value.reverse_bits() >> (32 - bits) }
}

/// A lower bound on `tile_chunks`: it emits at least one chunk per
/// contiguous leaf tile in each plane group.
fn leaf_tiles(extent: [u32; 2], tile: [u32; 2], planes_per_tile: u32, sample_batch: u32) -> u64 {
    u64::from(extent[0].div_ceil(tile[0])) * u64::from(extent[1].div_ceil(tile[1]))
        * u64::from(sample_batch.div_ceil(planes_per_tile))
}

/// Leaf tiles cover the image, then the next plane group. A measured
/// recording holds only contiguous leaves of the measured size.
///
/// A cold recording of whole-row leaves rounds the leaf count up to a power
/// of two and interleaves rows: leaf `j` holds the rows congruent to the
/// bit-reversed `j` modulo the leaf count. An aligned block of `2^k` leaves is
/// then one row residue modulo `leaves / 2^k`, again a strided launch over the
/// whole image. The recording offers every aligned block, largest first,
/// ahead of each leaf, and ahead of those at each power-of-two leaf the rest
/// of every aligned block holding it (the block's rows the leaves before it do
/// not hold), so a few timed launches can be followed by one as large as the
/// pool allows. Before each plane group come the blocks of whole-image
/// plane groups: the rest of the batch, then aligned powers of two. The first
/// group gets group blocks only when a frame transports more than one batch.
/// No block exceeds the pool limit, and none repeats a leaf.
fn tile_chunks(extent: [u32; 2], tile: [u32; 2], planes_per_tile: u32, sample_batch: u32,
               samples: u32, cold: bool, limit: u64) -> (Vec<Chunk>, u32, bool) {
    let [width, height] = extent;
    let [tile_width, rows] = tile;
    let columns = width.div_ceil(tile_width);
    let interleaved = cold && columns == 1;
    let contiguous = columns * height.div_ceil(rows);
    let leaves = if interleaved { contiguous.next_power_of_two() } else { contiguous };
    let bits = leaves.trailing_zeros();
    let groups = sample_batch.div_ceil(planes_per_tile);
    let pixels = u64::from(width) * u64::from(height);
    let fits = |chunk: &Chunk| u64::from(chunk.rays(sample_batch)) <= limit;
    // Rows of the aligned block of `size` leaves starting at leaf `first`.
    let strided = |first: u32, size: u32| {
        let stride = leaves / size;
        let row = reverse_bits(first, bits);
        (row, stride, height.saturating_sub(row).div_ceil(stride))
    };
    let mut chunks = Vec::new();
    for group in 0..groups {
        let first_plane = group * planes_per_tile;
        let planes = planes_per_tile.min(sample_batch - first_plane);
        if cold && (group > 0 || samples > sample_batch) {
            let rest = groups - group;
            let largest = if group == 0 { groups.next_power_of_two() } else { 1u32 << group.trailing_zeros() };
            let mut sizes = vec![rest];
            sizes.extend((0..=largest.ilog2()).rev().map(|k| 1u32 << k).filter(|&size| size < rest));
            for size in sizes.into_iter().filter(|&size| size > 1 || leaves > 1) {
                let end = group + size;
                let chunk = Chunk { columns: [0, width], row: 0, stride: 1, skip: 0, rows: height, first_plane,
                    planes: sample_batch.min(end * planes_per_tile) - first_plane,
                    leaves: group * leaves..end * leaves };
                if u64::from(chunk.planes) * pixels <= limit { chunks.push(chunk); }
            }
        }
        for leaf in 0..leaves {
            let base = group * leaves + leaf;
            if interleaved {
                if leaf.is_power_of_two() {
                    // The leaves before this one hold the rows congruent to 0
                    // modulo leaves / leaf. The rest of the aligned block of
                    // 2^m leaves is every (leaves / 2^m)-th row but those.
                    for m in (leaf.ilog2() + 2..=bits).rev() {
                        let stride = leaves >> m;
                        let skip = 1 << (m - leaf.ilog2());
                        let chunk = Chunk { columns: [0, width], row: 0, stride, skip,
                            rows: height.div_ceil(stride) - height.div_ceil(leaves / leaf), first_plane, planes,
                            leaves: base..group * leaves + (1 << m) };
                        if fits(&chunk) { chunks.push(chunk); }
                    }
                }
                // Every aligned block that starts here, largest first. A
                // whole-image block is already offered with the group blocks.
                let largest = if leaf == 0 { leaves } else { 1 << leaf.trailing_zeros() };
                for k in (0..=largest.ilog2()).rev() {
                    let size = 1u32 << k;
                    let (row, stride, count) = strided(leaf, size);
                    let chunk = Chunk { columns: [0, width], row, stride, skip: 0, rows: count, first_plane, planes,
                        leaves: base..base + size };
                    let offered = chunks.last().is_some_and(|c: &Chunk| c.leaves == chunk.leaves);
                    if !offered && (size == 1 || fits(&chunk)) { chunks.push(chunk); }
                }
            } else {
                let x = leaf % columns * tile_width;
                let y = leaf / columns * rows;
                chunks.push(Chunk {
                    columns: [x, x.saturating_add(tile_width).min(width)], row: y, stride: 1, skip: 0,
                    rows: rows.min(height - y), first_plane, planes, leaves: base..base + 1,
                });
            }
        }
    }
    (chunks, leaves, interleaved)
}

pub(crate) fn record(
    s: &InstalledScene,
    r: &Renderer,
    uniform: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    light_tree: &wgpu::Buffer,
    cluster_config: &wgpu::Buffer,
    cluster_lights: &wgpu::Buffer,
    objects: &wgpu::Buffer,
    rays: Option<&crate::rt::FrameRays>,
    path_material: &crate::materials::FrameMaterials,
    target: &wgpu::TextureView,
    aovs: &wgpu::Buffer,
    controls: &crate::view::Targets,
    catcher: &wgpu::Buffer,
    pixels: &wgpu::Buffer,
    catcher_base: u32,
    invalid_bitmap_word: u32,
    recorder: &mut crate::graph::Recorder,
    view: &crate::views::ViewDesc,
    outputs: crate::compositor::Dependencies,
) -> Result<()> {
    if !s.graph.runs(crate::graph::Pass::Path) {return Ok(());}
    let guides=controls.denoising_guides.as_ref();
    let render=match &view.kind {crate::views::ViewKind::Image {render,..}=>&render.settings,_=>&s.render};
    let quality = if let Some(path) = render.settings.integrator.path() {
        &path.quality
    } else {
        return Ok(());
    };
    let d = &r.device;
    let rays = rays.context("path integrator requires the installed frame TLAS")?;
    let table = &s
        .rays
        .as_ref()
        .context("path integrator requires hit attributes")?
        .alpha;
    let retained = s.path.as_ref().context("path pipeline installed")?;
    let samples = match &view.kind {
        crate::views::ViewKind::Image { render, .. } => render.exposure_samples,
        _ => crate::plan::sampling_counts(render, true).0,
    };
    let adaptive = retained.adaptive && adaptive_pilot(samples as usize).is_some();
    let random_walk = retained.random_walk;
    let flags = (u32::from(quality.animated_seed) * layout::ANIMATED_SEED) | (u32::from(quality.specular_antialiasing) * layout::SPECULAR_AA);
    let rays_table = s.rays.as_ref().context("path ray table")?;
    let mut params = PathUniform {
        // Propagation table offset and the camera-exterior proof.
        propagation: [s.propagation_base,0,0,0],
        pool: [1,1,0,1],
        tile: [0;4],
        queue_layout: [0;4],
        authored_flight: [s.propagation_base,retained.trace.propagation_slot,0,retained.trace.medium_leg_slot],
        #[cfg(target_os="macos")]
        metal_dispatch: [0;4],
        interiors: [s.staged_interior_row(), 0, 0, 0],
        implicit: rays_table.implicit,
        bounces: [quality.bounces.total, quality.bounces.diffuse, quality.bounces.glossy, quality.bounces.transmission],
        limits: [retained.volume_bounces, rays_table.film_filter, quality.bounces.transparent,
            u32::from(quality.caustics.reflective) * layout::REFLECTIVE_CAUSTICS
                | u32::from(quality.caustics.refractive) * layout::REFRACTIVE_CAUSTICS],
        clamp: [quality.sample_clamp.direct.to_bits(), quality.sample_clamp.indirect.to_bits(), 0, 0],
        sampling: [1, s.render.settings.seed, flags | (u32::from(s.camera_exterior) * layout::CAMERA_EXTERIOR), 0],
        adaptive: [quality.adaptive.noise_threshold.to_bits(), s.rays.as_ref().context("path emitter topology")?.emitters,
            quality.light_sampling_threshold.to_bits(), u32::from(adaptive) * layout::ADAPTIVE | u32::from(random_walk) * layout::RANDOM_WALK],
        boundaries: [rays_table.boundaries, rays_table.subsurface, 0, rays_table.occupancy_solids],
        environment: [s.environment.distribution_size[0], s.environment.distribution_size[1], s.render.aovs.len() as u32,
            u32::from(guides.is_some())],
        matte: [if s.has_catchers {catcher_base} else {0},invalid_bitmap_word,
            if s.environment.primary.as_ref().is_some_and(|p|p.constant_camera.is_some()) {
                layout::CAMERA_ENVIRONMENT_CONSTANT
            } else {
                layout::CAMERA_ENVIRONMENT_LIGHTING
            },u32::from(s.shared_connection_visibility)],
    };
    // Previs keeps required ray camera visibility (IES, hair, custom cameras,
    // catchers and propagation) but spends no diffuse or glossy continuation.
    // Existing direct-light MIS handles a zero continuation budget.
    if render.settings.direct_only {
        params.bounces[1] = 0;
        params.bounces[2] = 0;
    }
    #[cfg(any(test, feature = "test-support"))]
    if let Some(limit)=r.reference_transport_bounces {
        ensure!(limit <= u32::from(u16::MAX), "reference transport depth exceeds 65535");
        params.bounces=[limit;4];
        params.limits[2]=r.reference_transparent_bounces.unwrap_or(limit);
        params.clamp[0]=0f32.to_bits();
        params.clamp[1]=0f32.to_bits();
    }
    #[cfg(any(test, feature = "test-support"))]
    if let Some(limit)=r.reference_transparent_bounces {params.limits[2]=limit;}
    let [width,height] = [target.texture().width(),target.texture().height()];
    let moments = if adaptive {
        let bytes = u64::from(width) * u64::from(height) * constants::PATH_MOMENT_BYTES;
        ensure!(
            bytes <= d.limits().max_buffer_size
                && bytes <= u64::from(d.limits().max_storage_buffer_binding_size),
            crate::gpu_memory::device_limit("path adaptive moments", format_args!("{bytes} bytes"), format_args!("storage binding={} bytes, buffer={} bytes",d.limits().max_storage_buffer_binding_size,d.limits().max_buffer_size), "reduce resolution")
        );
        // Interleaved captures retain their own convergence
        // history, just as their resolve keeps a separate exposure sum.
        let owned;
        let label = if let crate::views::ViewKind::Image {name,..} = &view.kind {
            owned = format!("image {name}: path adaptive moments"); owned.as_str()
        } else { "path adaptive moments" };
        let usage = wgpu::BufferUsages::STORAGE;
        #[cfg(test)]
        let usage = usage | wgpu::BufferUsages::COPY_SRC;
        Some(s.transients.buffer(d,label,bytes,usage))
    } else {
        None
    };
    // Per-sample camera environments live in the output texture; only a
    // proven-constant one has storage of its own (its one installed value).
    let environment_constant=s.environment.primary.as_ref().and_then(|p|p.constant_camera.clone())
        .unwrap_or_else(||s.transients.buffer(d,"unused path environment constant",16,wgpu::BufferUsages::STORAGE));
    let trace=&retained.trace;
    let camera_environment_slot=trace.camera_environment_slot;
    if camera_environment_slot.is_some() { params.matte[2]=layout::CAMERA_ENVIRONMENT_SAMPLE; }
    if s.scene.propagation.is_some() && s.environment.primary.as_ref().is_some_and(|env|env.constant_camera.is_none()) {
        params.matte[2]=layout::CAMERA_ENVIRONMENT_PROPAGATED;
    }
    let medium=retained.media.is_some();
    let rare_planes = s.camera_programs.iter().map(|camera| {
        let spectral=u32::from(s.spectral || camera.spectral);
        let optics=if camera.sensor { layout::SENSOR_CAMERA_PLANES }
            else if !camera.standard_camera { layout::AUTHORED_CAMERA_PLANES } else { spectral };
        optics+7*spectral+3*u32::from(!camera.unit_weight)
    }).max().unwrap_or(8*u32::from(s.spectral));
    let physical_hair = trace.queues.physical_hair;
    {
        if !outputs.aovs { params.environment[2]=0; }
        // Only ray-owned controls use the sampled hit.
        let ray_controls = s.plan.effects.implicit || s.scene.propagation.is_some();
        // Resolve uses depth and object identity to distinguish a surface normal
        // from background, even when only the normal channel is exported.
        let ids = outputs.ids || outputs.normals;
        params.sampling[3]=u32::from(ray_controls && (outputs.depth || ids)) * layout::OUTPUT_DEPTH | u32::from(ray_controls && ids) * layout::OUTPUT_IDS
            | u32::from(ray_controls && outputs.normals) * layout::OUTPUT_NORMALS | u32::from(crate::catcher::has_mattes(&s.scene)) * layout::OUTPUT_HOLDOUT
            | u32::from(s.spectral) * layout::OUTPUT_SPECTRAL;
    }
    let catcher_film=s.has_catchers;
    if catcher_film { params.sampling[3]|=layout::CATCHER_FILM; }
    let procedural_hits=trace.procedural_hits;
    if procedural_hits { params.sampling[3]|=layout::PROCEDURAL_HITS; }
    // Each lobe can request ordinary and subsurface visibility per analytic source.
    let receiver_terms = if trace.queues.lit_visibility {
        let sources = lights.size() / std::mem::size_of::<crate::lights::Light>() as u64;
        u32::try_from(sources * u64::from(trace.lit_lobes) * 2)?.max(1).checked_next_power_of_two()
            .context("lit receiver connection storage exceeds address space")?
    } else { 0 };
    // Surface and receiver terms have disjoint lifetimes. The medium segment
    // survives both and reserves its own analytic pair at the end.
    let surface_terms = if params.implicit[3] != 0 || trace.queues.volume_emitters {
        REG_PATH_SURFACE_TERMS
    } else if trace.queues.mesh_sources {
        REG_PATH_FIELD_BASE
    } else {
        REG_PATH_MESH_BASE
    };
    let scratch_terms = (REG_PATH_MEDIUM_PHASE_TERM + 1) * u32::from(medium);
    let receiver_capacity =
        receiver_terms.max(surface_terms).max(scratch_terms) + REG_PATH_ANALYTIC_TERMS * u32::from(trace.segment_light_terms);
    // Every lit receiver stores its point and lighting for the hook resolve;
    // visibility adds one contribution per connection term.
    let open_lighting_planes = if trace.queues.lit_receivers {
        let contributions = if trace.queues.lit_visibility { receiver_capacity } else { 0 };
        trace.lit_receiver_words.checked_add(contributions.checked_mul(3).context("lit contribution storage exceeds address space")?)
            .context("lit receiver storage exceeds address space")?
    } else { 0 };
    // Each slot reserves this many result terms, interleaved in groups of 32 slots.
    params.propagation[3]=receiver_capacity;
    let output_flags=params.sampling[3];
    let authored_outputs = params.environment[2] != 0 && (trace.writes_aovs);
    let first_outputs = authored_outputs || params.environment[3] != 0 || params.sampling[3] & layout::OUTPUT_CONTROLS_AND_HOLDOUT != 0;
    params.sampling[2] |= u32::from(first_outputs) * layout::FIRST_OUTPUTS;
    // No boundary producer can create optical state in an install without solids.
    params.sampling[2] |= u32::from(trace.queues.solid || trace.queues.camera_boundary) * layout::TRACK_OPTICS;
    let ray_planes=if trace.pane_connection { u64::from(layout::PANE_WORDS) } else if s.scene.propagation.is_some() {
        u64::from(if medium { layout::MEDIUM_FLIGHT_PLANES } else { layout::FLIGHT_PLANES })
    } else { 0 };
    // Event visibility is an install fact. In the staged route matte.w holds the round.
    let shared_events = s.shared_connection_visibility && s.scene.propagation.is_none() && !procedural_hits && !medium
        && (!trace.queues.fields && !trace.queues.authored_queries);
    params.sampling[2] |= u32::from(shared_events) * layout::SHARED_EVENTS;
    params.sampling[2] |= u32::from(trace.queues.shadow_shade) * layout::SHADE_BLOCKERS;
    // Each simultaneous connection owns its overflow membership words. Small
    // intervals keep their entire mask in raygen locals.
    let bounded_media = retained.media.unwrap_or(0);
    let membership_words = bounded_media.div_ceil(32);
    // Source evaluation caches RGB scattering and anisotropy for each carrier
    // beyond the one local component used by the staged medium shaders.
    let phase_planes = 4 * u64::from(bounded_media.saturating_sub(1));
    let overflow_planes = u64::from(membership_words.saturating_sub(1)) * u64::from(receiver_capacity)
        + 3 * u64::from(membership_words) + phase_planes;
    let optional_tail_planes = path_queue_tail::FIRST_OUTPUT_PLANES * u32::from(first_outputs)
        + path_queue_tail::CATCHER_PLANES * u32::from(catcher_film)
        + path_queue_tail::MEDIUM_PLANES * u32::from(medium)
        + u32::from(s.has_interior_media);
    let tail_planes = open_lighting_planes.checked_add(optional_tail_planes)
        .context("path queue tail exceeds address space")?;
    trace.validate_interface_record()?;
    let interface_record = u64::from(REG_PATH_INTERFACE_WORDS) + 2 * u64::from(s.has_interior_media);
    let planes = {
        // Through FinishSlots, then each term's RGB result, connection record
        // and a queue index. Regional counters are sized in StateLayout.
        let path_and_terms = u64::from(layout::FIXED_PATH_PLANES)
            + u64::from(layout::RESULT_WORDS + layout::CONNECTION_WORDS + 1) * u64::from(receiver_capacity);
        // Interface record, walk record and sampled source.
        let side_records = interface_record + u64::from(layout::WALK_WORDS + layout::SAMPLED_SOURCE_WORDS);
        1 + ray_planes + path_and_terms + side_records + u64::from(layout::FIELD_HIT_WORDS) * u64::from(params.implicit[1] != 0)
            + u64::from(layout::FIELD_SOURCE_WORDS) * u64::from(params.implicit[3] != 0 || trace.queues.volume_emitters) + u64::from(layout::PROCEDURAL_PLANES) * u64::from(procedural_hits)
            + u64::from(layout::FIBRE_WORDS) * u64::from(physical_hair)
            + u64::from(layout::GUIDE_PLANES) * u64::from(params.environment[3] != 0) + u64::from(rare_planes)
            + overflow_planes + u64::from(tail_planes)
    };

    // Each round owns its indirect arguments and regional scatter counter.
    let bucket_count = s.surface_bucket_count;
    let rounds=(params.bounces[0]+params.limits[2]+2) as usize;
    let scheduled_rounds = if trace.opaque_triangle_paths && s.photon_bounds.is_none() {
        // Without media or authored closures, a covered non-transmitting
        // triangle can continue only with a diffuse or glossy event. Allow
        // the final hit after the last permitted scatter.
        let mut depth = params.bounces[0];
        if !medium && s.first_program_material.is_none() {
            depth = depth.min(params.bounces[1].saturating_add(params.bounces[2]));
        }
        depth as usize + 1
    } else { rounds };
    let reflecting_lit=trace.reflecting_lit;
    let phases=if reflecting_lit {2u64} else {1};
    let round_words=u64::from(if medium { layout::MEDIUM_ROUND_WORDS } else { layout::BASE_ROUND_WORDS })
        + u64::from(layout::COMPUTE_ROUND_WORDS) * u64::from(trace.builtin_compute);
    let header_words = (rounds as u64 * phases + 1) * round_words;
    let layout = pool::StateLayout { planes, buckets: bucket_count, header_words };
    let storage=d.limits().max_storage_buffer_binding_size.min(d.limits().max_buffer_size);
    // queue_connection and the shadow stages use blocker nodes for ordered
    // shadow hits, field hits, propagation and segments with a solid owner.
    let needs_blockers = trace.queues.shadow_shade || trace.queues.fields || trace.queues.propagation
        || trace.queues.solid || trace.queues.camera_boundary;
    let shadow_blocker_words = if needs_blockers { u64::from(layout::BLOCKER_WORDS) * u64::from(receiver_capacity) } else { 0 };
    // Camera boundary initialization precedes all light connections and can
    // reuse their blocker prefix. The photon map still has its own suffix.
    let initial_boundary = !s.camera_exterior;
    let camera_words = layout::CAMERA_CROSSING_WORDS * rays_table.occupancy_solid_count.min(REG_CAMERA_SOLID_BATCH)
        * u32::from(initial_boundary || s.photon_bounds.is_some());
    let blocker_words = shadow_blocker_words.max(u64::from(camera_words));
    // Bucket heads and one linked record per emitted path share the blocker binding.
    let photon_words = |slots: u32| {
        use vork_slang::registry::{PHOTON_BUCKETS, PHOTON_IDS, PHOTON_RECORD_WORDS};
        if s.photon_bounds.is_some() {
            s.light_plan.capacity() as u64 + 1 + u64::from(PHOTON_BUCKETS + slots.min(PHOTON_IDS) * PHOTON_RECORD_WORDS)
        } else { 0 }
    };
    let output_words = 4 * (1 + u64::from(params.environment[2])) + u64::from(adaptive);
    // Budget all simultaneously live bindings, including a deferred film row
    // per slot when samples can batch. Each binding also has its device limit.
    let working_set = pool::StateLayout {
        planes: planes + blocker_words + 128 * u64::from(reflecting_lit) + output_words,
        header_words: header_words + 1 + 128 * u64::from(!reflecting_lit),
        buckets: bucket_count,
    };
    let state_budget = (storage / 4).min(u64::from(u32::MAX));
    let pixel_count = u64::from(width) * u64::from(height);
    let bound = slot_bound(s, r, view).context("path pipeline installed")?;
    // The interior arena is sized from the view extent (interior_reservation).
    debug_assert!(view.extent == [width, height], "path target differs from its view extent");
    // A sixteenth of device memory lets inexpensive transport fill the GPU,
    // while expensive connection layouts admit proportionately fewer paths.
    let limit = bound.dispatch.min(trace.max_invocations / receiver_capacity);
    // Each live path owns one row of params.interiors[0] descriptors. The
    // pending camera coverage walk keeps an independent row while transport
    // is parked. Admit only the slots whose rows fit the bound buffer: wider
    // rows from collection admit fewer simultaneous paths.
    let limit = if params.interiors[0] > 0 {
        let copies = trace.queues.interior_copies(first_outputs);
        let bytes = path_material.spill_bytes();
        path_material.admit_interior_copies(copies);
        let row = u64::from(params.interiors[0]) * copies;
        let slots = crate::materials::boundary_arena::nodes(bytes) / row;
        let limits = d.limits();
        anyhow::ensure!(slots > 0, crate::gpu_memory::device_limit("one path's dielectric interiors",
            format_args!("{row} descriptors of {} bytes", crate::materials::boundary_arena::NODE_BYTES),
            format_args!("the {bytes}-byte interior arena (max_storage_buffer_binding_size={} bytes, max_buffer_size={} bytes)",
                limits.max_storage_buffer_binding_size, limits.max_buffer_size),
            "reduce overlapping glass geometry"));
        limit.min(slots.min(u64::from(u32::MAX)) as u32)
    } else { limit };
    let slot_limit = pool::capacity_while(limit, |slots| {
        let photons = photon_words(slots);
        working_set.output_start(slots) + photons <= r.planning_memory(r.device_memory) / 16 / 4
            && 1 + blocker_words * u64::from(slots) + photons <= storage / 4
            && (!reflecting_lit || u64::from(slots) <= storage / 512)
    });
    // Nested worlds use installation-local transients under their own submission lock.
    // Reserve only slots their picture can occupy, including all batched samples.
    let slot_limit = if s.nested_world { u64::from(slot_limit).min(bound.live(pixel_count)) as u32 } else { slot_limit };
    let capacity = layout.capacity(slot_limit,state_budget);
    anyhow::ensure!(capacity > 0, "lit receiver connections exceed the GPU pool or dispatch limit");
    let sample_batch = if bound.batch > 1 && pixel_count <= u64::from(capacity)
        && output_flags & layout::OUTPUT_CONTROLS_AND_HOLDOUT == 0 && guides.is_none() {
        layout.batch_size(capacity, pixel_count, output_words, state_budget, bound.batch)
    } else { 1 };
    // Keep the original sample planes and their frame uniforms. Only the
    // spatial extent of each transport launch follows the measured time.
    let capacity_limit = capacity.min(pixel_count.saturating_mul(u64::from(sample_batch)).min(u64::from(u32::MAX)) as u32);
    debug_assert!(u64::from(capacity_limit) <= bound.live(pixel_count), "admission exceeds its slot bound");
    let recorded_limit = TileBudget::capacity(&view.path_budget, capacity_limit);
    // Cover the image before adding another plane. Each full-image tile then
    // measures the same mix of pixels, even for a locally expensive camera.
    let plane_limit = (u64::from(recorded_limit) / pixel_count).max(1) as u32;
    let planes_per_tile = sample_batch.div_ceil(sample_batch.div_ceil(plane_limit));
    let pixels_per_tile = recorded_limit / planes_per_tile;
    let tile_width = width.div_ceil(width.div_ceil(pixels_per_tile));
    let rows = height.div_ceil(height.div_ceil(pixels_per_tile / tile_width));
    let mut stages=Vec::new();
    {
        let queues = trace.queues;
        for reference in 0..=usize::from(catcher_film) {
            let start=reference*rounds;
            stages.push((start,6));
            if adaptive && sample_batch == 1 && reference==0 { stages.push((start,23)); }
            stages.push((start,if reference==0 {1} else {31}));
            if initial_boundary { stages.push((start,13)); }
            for round in 0..scheduled_rounds {
                let step=start+round;
                for mode in stages::ROUND {
                    if mode==stages::FIRST_OUTPUTS_STAGE && (!first_outputs || reference!=0) { continue; }
                    if queues.installs(mode, medium) { stages.push((step,mode)); }
                }
                if catcher_film { stages.push((step,18)); }
                if catcher_film && adaptive && sample_batch == 1 && reference==0 { stages.push((step,24)); }
                if reflecting_lit {
                    for mode in stages::ROUND {
                        if PathStage::of(mode).lit_marker.is_some() && queues.installs(mode, medium) { stages.push((step,64+mode)); }
                    }
                    if catcher_film { stages.push((step,64+18)); }
                    if catcher_film && adaptive && sample_batch == 1 && reference==0 { stages.push((step,64+24)); }
                }
            }
        }
    }
    let photon_stages=if s.photon_bounds.is_some() {
        let light=stages::light_pass(&stages, s.camera_exterior);
        let count=light.len();
        stages.splice(..0,light);
        count
    } else {0};
    if sample_batch > 1 { stages.push((0,7)); }
    let alignment = d.limits().min_uniform_buffer_offset_alignment as usize;
    let settings_bytes = std::mem::size_of::<PathUniform>()
        + s.photon_bounds.as_ref().map_or(0, std::mem::size_of_val);
    let stride = settings_bytes.next_multiple_of(alignment);
    // tile_chunks emits at least one chunk per leaf tile and plane group.
    // Refuse before materializing them when even that many records overflow.
    let recording_budget = r.planning_memory(r.device_memory) / 16;
    recording_fits(leaf_tiles([width, height], [tile_width, rows], planes_per_tile, sample_batch),
        stages.len(), stride, recording_budget)?;
    // Before any measurement, the first plane group runs in cold leaves and
    // times the whole image. Later groups may then run as larger blocks.
    let (tile_chunks, leaves, interleaved) = tile_chunks([width, height], [tile_width, rows], planes_per_tile,
        sample_batch, render.settings.samples, !view.path_budget.measured(), u64::from(capacity_limit));
    let grows = tile_chunks.iter().any(|chunk| !chunk.is_leaf());
    // Admission chooses the tiles and sample batch. Only their live slots
    // need backing, without padding the tile to the device limit. A growing
    // recording reserves the whole admitted batch instead: a fast device's
    // measured recording then reuses this pool rather than allocating a second
    // one while the other frame slots still hold their cold recordings.
    let capacity = if grows { capacity_limit }
        else { tile_chunks.iter().map(|chunk| chunk.rays(sample_batch)).max().unwrap_or(1) };
    let header_offset = layout.header_offset(capacity);
    let output_start = header_offset + header_words;
    // Reset covers the region counters and round headers with a strided loop.
    let reset_width = layout.region_count(capacity).saturating_mul(bucket_count)
        .max(rounds as u32 * phases as u32 + 1)
        .min(trace.max_invocations);
    #[cfg(target_os="macos")]
    let reset_width = {
        let width = reset_width.min(d.limits().max_compute_workgroups_per_dimension.saturating_mul(GROUP_WIDTH));
        params.metal_dispatch[1] = width;
        width
    };
    params.pool = [tile_width*rows, sample_batch, 0, (rounds as u64 * phases) as u32];
    let stage_buffer = |label, bytes, usage| {
        if s.nested_world { s.transients.buffer(d, label, bytes, usage) }
        else { r.path_pool.buffer(d, label, bytes, usage) }
    };
    let state_words = output_start + if sample_batch > 1 {
        u64::from(sample_batch) * pixel_count * output_words
    } else { 0 };
    {
        let header = header_offset as u32 - capacity * ray_planes as u32;
        if s.scene.propagation.is_some() { params.authored_flight[2]=header; }
        let overflow_start = header - u32::try_from(u64::from(capacity) * overflow_planes)?;
        params.queue_layout = [capacity * receiver_capacity, 0, overflow_start - capacity * tail_planes, overflow_start];
    }

    let chunks = tile_chunks.len();
    let first_plane = |index: usize| tile_chunks[index].first_plane;
    let tile = |index: usize| tile_chunks[index].tile();
    // Every tile has one record per stage, stored tile-major. Pages of whole
    // tiles keep each buffer and dynamic offset bounded, so a smaller
    // admission only adds pages: no single allocation grows with the tiles.
    let page_bytes = SETTINGS_PAGE_BYTES;
    #[cfg(test)]
    let page_bytes = r.path_settings_page_bytes.unwrap_or(page_bytes);
    recording_fits(chunks as u64, stages.len(), stride, recording_budget)?;
    let page_tiles = uniform_page_tiles(stride as u64, stages.len() as u64, d.limits().max_buffer_size, page_bytes)?;
    let record_of = |chunk: usize| (chunk % chunks / page_tiles, (chunk % chunks % page_tiles) * stages.len() + chunk / chunks);
    let mut pages = Vec::with_capacity(chunks.div_ceil(page_tiles));
    for first in (0..chunks).step_by(page_tiles) {
        let tiles = first..chunks.min(first + page_tiles);
        let mut uniforms = vec![0u8; tiles.len() * stages.len() * stride];
        for chunk in tiles.flat_map(|tile| (0..stages.len()).map(move |stage| stage * chunks + tile)) {
            let record = record_of(chunk).1;
            let (round,mode)=stages[chunk/chunks];
            let light_pass=chunk/chunks<photon_stages;
            params.sampling[3]=output_flags | (camera_environment_slot.unwrap_or(0) << layout::CAMERA_ENVIRONMENT_SLOT_SHIFT)
                | u32::from(round>=rounds) * layout::CATCHER_PASS;
            let round=round%rounds;
            params.matte[3]=round as u32; params.queue_layout[1]=round as u32 * receiver_capacity;
            if mode == 6 {
                // Reset does not consume the per-round RNG offset. Supply the exact
                // requested extent even when the retained binding is larger.
                params.queue_layout[1] = u32::try_from(state_words)?;
                params.sampling[2] |= (rare_planes << layout::CAMERA_PLANES_SHIFT) | u32::from(physical_hair) * layout::PHYSICAL_HAIR
                    | u32::from(trace.pane_connection) * layout::PANE_RECORDS
                    | u32::from(open_lighting_planes != 0) * layout::OPEN_LIGHTING
                    | u32::from(trace.queues.lit_visibility) * layout::LIT_TERMS;
            }
            params.propagation[1]=capacity;
            let stage = PathStage::of(mode%64);
            params.propagation[2]=if mode>=64 {stage.lit_marker.expect("scheduled in the reflecting-lit phase")} else {stage.marker};
            params.adaptive[3]=u32::from(adaptive && !light_pass) * layout::ADAPTIVE | u32::from(random_walk) * layout::RANDOM_WALK
                | u32::from(reflecting_lit) * layout::REFLECTING_LIT | u32::from(mode>=64) * layout::LIT_PHASE
                | u32::from(trace.builtin_compute) * layout::BUILTIN_GRID;
            params.propagation[0]=u32::from(light_pass || initial_boundary) * layout::CAMERA_CONTAINMENT
                | u32::from(medium) * layout::HAS_MEDIA | u32::from(trace.queues.volume_emitters) * layout::VOLUME_SOURCES;
            params.clamp[2]=(bucket_count as f32).to_bits();
            params.pool[2]=output_start as u32; params.clamp[3]=(header_offset+round_words*(round as u64*phases+u64::from(mode>=64))) as u32;
            #[cfg(target_os="macos")]
            if let Some(word) = stage.queue_word() {
                params.metal_dispatch[0] = params.clamp[3] + word;
            }
            #[cfg(target_os="macos")]
            {
                let [first, end] = tile_chunks[chunk % chunks].columns;
                params.metal_dispatch[2] = end - first;
            }
            params.tile = tile(chunk % chunks);
            params.pool[0] = tile_chunks[chunk % chunks].pixels();
            params.propagation[0] |= u32::from(stage.walk && rays.walk_tlas.is_some()) * layout::LOCAL_WALK_QUERY;
            params.boundaries[2] = first_plane(chunk % chunks);
            // The camera launch initializes only these planes' slots. The pool
            // may be larger: a cold growing recording reserves the whole batch.
            params.sampling[0] = tile_chunks[chunk % chunks].planes;
            if let Some(aperture) = s.photon_bounds.as_ref() {
                let start = record * stride + std::mem::size_of::<PathUniform>();
                uniforms[start..record * stride + settings_bytes].copy_from_slice(bytemuck::bytes_of(aperture));
                params.sampling[2]=(params.sampling[2] & !layout::CAMERA_EXTERIOR) | u32::from(!light_pass && s.camera_exterior) * layout::CAMERA_EXTERIOR;
                params.sampling[2]=(params.sampling[2] & !layout::PHOTON_PASS) | u32::from(light_pass) * layout::PHOTON_PASS;
            }
            uniforms[record * stride..record * stride + std::mem::size_of::<PathUniform>()]
                .copy_from_slice(bytemuck::bytes_of(&params));
        }
        pages.push(init(d, "path settings", &uniforms, wgpu::BufferUsages::UNIFORM));
    }
    let mut entries = vec![
        entry(10, light_tree.as_entire_binding()),
        entry(0, uniform.as_entire_binding()),
        entry(1, objects.as_entire_binding()),
        entry(2, lights.as_entire_binding()),
        entry(
            3,
            wgpu::BindingResource::TextureView(&s.environment.specular),
        ),
        entry(4, wgpu::BindingResource::Sampler(&s.environment.sampler)),
        entry(
            5,
            wgpu::BindingResource::TextureView(&s.environment.diffuse),
        ),
        entry(7, cluster_config.as_entire_binding()),
        entry(8, cluster_lights.as_entire_binding()),
        entry(6, wgpu::BindingResource::TextureView(&s.environment.brdf)),
        entry(
            9,
            wgpu::BindingResource::TextureView(&s.scattering_fits),
        ),
        entry(15, light_tree.as_entire_binding()),
        entry(11, rays.tlas.as_binding()),
        entry(12, table.as_entire_binding()),
        entry(13, wgpu::BindingResource::Buffer(wgpu::BufferBinding {buffer: &pages[0], offset: 0,
            size: std::num::NonZeroU64::new(settings_bytes as u64)})),
        entry(14, wgpu::BindingResource::TextureView(target)),
        entry(27,s.environment.primary.as_ref().and_then(|p|p.image_data.as_ref()).unwrap_or(table).as_entire_binding()),
        entry(16, wgpu::BindingResource::TextureView(&s.environment.source)),
        entry(17, s.environment.distribution.as_ref().unwrap_or(table).as_entire_binding()),
        entry(18, rays.emitter_weights_binding(rays_table)?.as_entire_binding()),
    ];
    entries.push(entry(19, aovs.as_entire_binding()));
    let unused_guides = guides.is_none().then(|| s.transients.buffer(d,"unused path guides",32,wgpu::BufferUsages::STORAGE));
    entries.push(entry(20,guides.or(unused_guides.as_ref()).unwrap().as_entire_binding()));
    entries.extend([entry(21,wgpu::BindingResource::TextureView(&controls.post_depth)),entry(22,wgpu::BindingResource::TextureView(&controls.post_normals)),entry(23,wgpu::BindingResource::TextureView(&controls.post_ids))]);
    entries.push(entry(24, catcher.as_entire_binding()));
    entries.push(entry(25, pixels.as_entire_binding()));
    entries.push(entry(26, environment_constant.as_entire_binding()));
    if let Some(moments) = &moments {
        entries.push(entry(28, moments.as_entire_binding()));
    }
    // Transport also writes the control targets here, so it runs in samples that
    // produce no colour. The camera environment pass runs in exactly the samples
    // transport does: transport reads what that pass left in the output.
    let targets = |dispatch: crate::graph::Dispatch| {
        if (params.sampling[3] & layout::OUTPUT_CONTROLS!=0) || rays_table.implicit[1]>0 || s.scene.propagation.is_some() || s.plan.effects.implicit {dispatch.all_targets()} else {dispatch}
    };
    let unused_moments=(!adaptive).then(||s.transients.buffer(d,"unused path moments",constants::PATH_MOMENT_BYTES,wgpu::BufferUsages::STORAGE));
    let (groups,address,state,header) = {
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_SRC;
        let state=stage_buffer("queued path fields", 4 * state_words, usage);
        // A cold recording can reserve more pool slots than its largest tile.
        let map_words = if s.photon_bounds.is_some() {
            photon_words(tile_chunks.iter().map(Chunk::pixels).max().unwrap_or(0))
        } else { 0 };
        let blockers=stage_buffer("queued shadow blocker nodes",(1 + blocker_words * u64::from(capacity) + map_words) * 4,wgpu::BufferUsages::STORAGE);
        let slots=if reflecting_lit {capacity} else {1};
        let lit_results=stage_buffer("returned lit closures",u64::from(slots)*512,wgpu::BufferUsages::STORAGE);
        entries.push(entry(TraceLayout::LIT_CLOSURES,lit_results.as_entire_binding()));
        entries.push(entry(TraceLayout::BLOCKERS,blockers.as_entire_binding()));
        entries.push(entry(TraceLayout::FILM,pixels.as_entire_binding()));
        if let Some(dummy)=&unused_moments {entries.push(entry(28,dummy.as_entire_binding()));}
        entries.iter_mut().find(|e|e.binding==25).unwrap().resource=state.as_entire_binding();
        #[cfg(any(target_os="linux",target_os="windows"))]
        let address=unsafe {
            type Vk=wgpu::hal::api::Vulkan;
            let device=d.as_hal::<Vk>().unwrap();
            let buffer=state.as_hal::<Vk>().unwrap();
            device.raw_device().get_buffer_device_address(&ash::vk::BufferDeviceAddressInfo::default().buffer(buffer.raw_buffer()))
        };
        #[cfg(not(any(target_os="linux",target_os="windows")))]
        let address=0u64;
        let groups:Vec<_>=pages.iter().map(|page| {
            entries.iter_mut().find(|e|e.binding==13).unwrap().resource=wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: page, offset: 0, size: std::num::NonZeroU64::new(settings_bytes as u64)});
            d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("path trace scene"),layout:&trace.globals,entries:&entries})
        }).collect();
        (groups,address,state,4*header_offset)
    };
    let material=path_material.trace_bind(d,&trace.material);
    let geometry=rays.hit_bindings();
    let hits=d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("path trace geometry"),layout:&trace.hits,
        entries:&[entry(0,wgpu::BindingResource::BufferArray(&geometry)),
                  entry(1,rays.walk_tlas.as_ref().map_or(&rays.tlas,|(local,_)|local).as_binding())]});
    #[cfg(target_os="macos")]
    let metal_args: Vec<_> = pages.iter().map(|page| trace.metal_launch.bind(d,&state,page)).collect();
    // Rounds and tiles reuse the same stage programs. Resolve each scheduled
    // mode once before recording dispatches.
    let mut executables = [None; 64];
    {
        for &(_, mode) in &stages {
            let mode = mode % 64;
            let executable = &mut executables[mode as usize];
            if executable.is_some() {
                continue;
            }
            let program = PathStage::of(mode).program();
            *executable = Some(if program == 0 {
                &trace.executable
            } else {
                trace.stages.iter().find(|(id, _)| *id == program).map(|(_, exe)| exe)
                    .with_context(|| format!("internal error: missing executable for path stage mode {mode} (program {program})"))?
            });
        }
    }
    let dispatches: Vec<_> = (0..chunks*stages.len()).map(|chunk| {
        let [x, end_x] = tile_chunks[chunk % chunks].columns;
        let (rows, planes) = (tile_chunks[chunk % chunks].rows, tile_chunks[chunk % chunks].planes);
        let (round,mode)=stages[chunk/chunks];
        let round=round%rounds;
        let phase=u64::from(mode>=64);
        let mode=mode%64;
        let argument_address = |offset: u64| {
            let size = state.size();
            assert!(offset + 12 <= size, "path launch dimensions exceed state binding");
            address + offset
        };
        let exe = executables[mode as usize].expect("validated path stage");
        let stage = PathStage::of(mode);
        let dims={
            assert!(state_words <= state_budget && 4 * state_words <= state.size(),
                "path state columns, headers or sample outputs exceed binding");
            match stage.launch {
                Launch::Reset => [reset_width,1,1],
                Launch::CatcherCamera if cfg!(target_os="macos") => [end_x-x,rows,1],
                Launch::Camera if cfg!(target_os="macos") => [end_x-x,rows,planes],
                Launch::CatcherCamera => { let args=argument_address(u64::from(layout::CATCHER_DISPATCH)*4); [args as u32,(args>>32) as u32,0] },
                Launch::Admission => [end_x-x,rows,1],
                Launch::Camera if chunk/chunks>=photon_stages && adaptive && sample_batch == 1 => {
                    let args = argument_address(header + (rounds as u64 * phases * round_words + u64::from(layout::QUEUE_SURFACE)) * 4);
                    [args as u32,(args>>32) as u32,0]
                }
                Launch::Camera => [end_x-x,rows,planes],
                Launch::Image => [width,height,1],
                Launch::Queue(word) => {
                    let word = u64::from(word);
                    assert!(word + u64::from(layout::DISPATCH_WORDS) <= round_words);
                    let args = argument_address(header + ((round as u64*phases+phase)*round_words + word)*4);
                    [args as u32,(args>>32) as u32,0]
                }
            }
        };
        let (page, record) = record_of(chunk);
        #[allow(unused_mut)]
        let mut dispatch = crate::graph::Dispatch::path_trace(exe.clone(), groups[page].clone(),
            material.clone(), hits.clone(), u32::try_from(record * stride).expect("paged uniform offset"), dims);
        #[cfg(any(target_os="linux",target_os="windows"))]
        if trace.builtin_compute && matches!(mode, 0 | 19) {
            use ash::vk::Handle;
            let buffer = unsafe { state.as_hal::<wgpu::hal::api::Vulkan>() }.unwrap();
            let handle = buffer.raw_buffer().as_raw();
            let word = round_words - u64::from(if mode == 0 { layout::COMPUTE_SURFACE_BACK } else { layout::COMPUTE_WALK_EXIT_BACK });
            let offset = header + ((round as u64 * phases + phase) * round_words + word) * 4;
            dispatch.native_dispatch = Some([handle as u32, (handle >> 32) as u32,
                u32::try_from(offset).expect("path state binding limit")]);
        }
        #[cfg(target_os="macos")]
        if stage.queue_word().is_some() {
            dispatch.metal_args = Some(metal_args[page].clone());
        }
        // The initial reset admits the tile. The eye pass after photons and
        // the catcher reference reset queues within that same admitted tile.
        let starts_tile = chunk < chunks;
        let dispatch=dispatch.at_path_stage(round,mode,chunk%chunks,starts_tile);
        if stage.controls {targets(dispatch)} else {dispatch}
    }).collect();
    let pilot_dispatch = |moments: &wgpu::Buffer| {
        variance_dispatch(r, moments, width, height, samples, quality.adaptive.noise_threshold)
    };
    {
        // Timings have one timestamp pair per name per sample. A profile run
        // isolates one stage in every round. The ordinary frame uses one pair
        // per round, including all of its upkeep.
        let bands = vec![(state, header)];
        // Before Apple9, software curve traversal can run outside the reported
        // dispatch timestamp interval. Queue completion includes that work.
        #[cfg(target_os = "macos")]
        let host_timed = s.draws.iter().any(|draw| draw.curves.is_some()) && {
            use objc2_metal::{MTLDevice, MTLGPUFamily};
            unsafe { d.as_hal::<wgpu::hal::api::Metal>() }
                .is_some_and(|metal| !metal.raw_device().supportsFamily(MTLGPUFamily::Apple9))
        };
        #[cfg(not(target_os = "macos"))]
        let host_timed = false;
        let tiles = TileBudget {
            cost: view.path_budget.clone(), host_timed, limit: capacity_limit, recorded: recorded_limit,
            leaf: tile_width * rows * planes_per_tile, chunks: tile_chunks, leaves, grows, interleaved,
        };
        let feedback = std::sync::Arc::new(crate::graph::PathFeedback::new(
            d, bands, address, sample_batch as usize, tiles,
        ));
        let selected = std::env::var("VORK_STAGE_PROFILE").ok().and_then(|s| s.parse::<u32>().ok());
        // Reference renders can schedule more rounds than the per-round query
        // budget. Their tail shares a timing interval while keeping feedback
        // and command recording at round boundaries.
        const TIMED_ROUNDS: usize = 22;
        let group_tiled = cfg!(target_os="macos") && chunks > 1 && selected.is_none();
        // A round ends at its step's last stage in the light pass or the eye pass.
        let ends_round = |index: usize| stages.get(index + 1)
            .is_none_or(|&(step, mode)| step != stages[index].0 || index + 1 == photon_stages || mode == 7);
        let mut pending=Vec::new();
        for tile in 0..chunks {
            for (index,stage) in dispatches.chunks(chunks).enumerate() {
                let band=&stage[tile..tile+1];
                let (round,mode)=stages[index];

                let reference = round >= rounds;
                let round = round % rounds;
                if mode == 7 {
                    if tile + 1 != chunks { continue; }
                    let name = crate::constants::GPU_SPANS[75];
                    recorder.compute(crate::graph::Pass::Path,name,name,false,band.to_vec());
                    recorder.feedback_last(r,Some(feedback.clone()));
                    continue;
                }
                if round < TIMED_ROUNDS && !reference && selected==Some(mode) {
                    if !pending.is_empty() {
                        let name=crate::constants::GPU_SPANS[32+round];
                        recorder.compute(crate::graph::Pass::Path,name,name,false,std::mem::take(&mut pending));
                        recorder.feedback_last(r,Some(feedback.clone()));
                    }
                    let name=crate::constants::GPU_SPANS[76+round];
                    recorder.compute(crate::graph::Pass::Path,name,name,false,band.to_vec());
                    recorder.feedback_last(r,Some(feedback.clone()));
                } else { pending.extend_from_slice(band); }
                let end_of_round = ends_round(index);
                let flush = if group_tiled {
                    finish_tiled_group(pending.len(), end_of_round, round + 1, scheduled_rounds)
                } else { end_of_round };
                if flush && !pending.is_empty() {
                    let name=if chunks>1 {crate::constants::GPU_SPANS[32]} else if round>=TIMED_ROUNDS {"queue tail"} else {crate::constants::GPU_SPANS[if reference {54+round} else if selected.is_some(){98+round}else{32+round}]};
                    recorder.compute(crate::graph::Pass::Path,name,name,false,std::mem::take(&mut pending));
                    recorder.feedback_last(r,Some(feedback.clone()));
                }
            }
            if host_timed || feedback.tiles.closes_contiguous_image(tile) { recorder.time_completed_path_tile(); }
        }
        if adaptive {
            let pilot = pilot_dispatch(moments.as_ref().unwrap());
            if sample_batch > 1 { recorder.path_pilot(pilot); }
            else { recorder.staged_path_pilot(pilot); }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn builtin_surface_with_an_installed_bank_keeps_other_stages_callables() -> anyhow::Result<()> {
        use crate::slang_forward::{PathTarget, SURFACE_STAGE};
        use serde_json::json;
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false })))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let mut keys = Vec::new();
        // The triangle uses slot zero. Both bindings install a bank containing
        // the same authored program, including when only slot one names it.
        for (slots, compute) in [(["white", "red"], true), (["red", "white"], false)] {
            let mut doc: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
                "version": 2,
                "geometry": {"tri": {"topology": "triangles", "attributes": {"POSITION": {
                    "type": "vec3", "data": [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]}}}},
                "programs": {"red": {"source": "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = float3(1.,0.,0.); c.geometry_opacity=1.; return c; }"}},
                "materials": {"white": {"program": "std/openpbr"}, "red": {"program": "red"}},
                "nodes": [{"type":"camera", "translation":[0,0,3]}, {"type":"light", "shape":"environment", "energy":1},
                    {"type":"mesh", "geometry":"tri", "materials":slots}]
            }))?;
            doc.render.settings = settings.clone();
            super::INSTALLED_STAGES.set(Some(Vec::new()));
            let result = renderer.install(doc, std::path::Path::new("."));
            let installed = super::INSTALLED_STAGES.take().unwrap();
            result?;
            assert!(!installed.is_empty());
            for (scene, programs, _) in installed {
                assert!(programs.callable_count() > 0);
                // Even the reachable authored record is cached at ordinary
                // positions. Its callable handles hits outside the proof domain.
                assert!(scene.direct_surface_slots.is_empty());
                let bank = scene.path_stage_key_units(&target, &programs, SURFACE_STAGE, false)?;
                let caller = bank[0].as_ref().expect("fixed Surface stage");
                assert_eq!(caller.builtin_compute, compute);
                assert_eq!(bank.len() - 1, programs.callable_count() as usize);
                assert!(bank[1..].iter().all(Option::is_none));
                keys.push((compute, caller.bytes.clone()));
            }
        }
        let compute_key = keys.iter().find(|(c, _)| *c).map(|(_, k)| k);
        let raygen_key = keys.iter().find(|(c, _)| !*c).map(|(_, k)| k);
        assert_ne!(compute_key, raygen_key);
        assert!(std::fs::read_dir(store.path())?.next().is_none(),
            "key inspection must not compile into the test cache");
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn vulkan_setup_covers_both_surface_specular_responses() -> anyhow::Result<()> {
        use crate::slang_forward::{PathTarget, SURFACE_STAGE};
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let programs = crate::programs::Programs::default();
        let jobs = super::setup_jobs(wgpu::Backend::Vulkan, true, &[], false)?;
        for callable in [false, true] {
            let surface = jobs.iter().filter(|(scene, mode, flight)|
                *mode == SURFACE_STAGE && !flight && scene.surface_calls.unwrap_or(false) == callable);
            let ordinary = surface.clone().find(|(scene, _, _)| !scene.gltf_dielectric_specular)
                .expect("setup covers ordinary surface shading");
            let key = |scene: &crate::slang_forward::SlangScene| scene.path_stage_engine_key(&target, &programs, SURFACE_STAGE, false);
            let mut tagged = ordinary.0.as_ref().clone();
            tagged.gltf_dielectric_specular = true;
            let tagged_key = key(&tagged)?.expect("fixed glTF Surface");
            assert_ne!(key(&ordinary.0)?, Some(tagged_key.clone()));
            let mut prepared = false;
            for (scene, _, _) in surface.filter(|(scene, _, _)| scene.gltf_dielectric_specular) {
                if key(scene)?.as_ref() == Some(&tagged_key) { prepared = true; break; }
            }
            assert!(prepared, "glTF specular Surface was missing at setup, callable={callable}");
        }
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn direct_compile_budget_charges_only_embedded_code() {
        use super::{StageCode, callable_bytes, direct_working_set};
        let caller = StageCode::new(vec![0; 1024], false);
        let cheap = StageCode::new(vec![0; 256], false);
        let expensive = StageCode::new(vec![0; 8 << 20], false);
        let mut code = vec![caller, expensive];
        code.extend(std::iter::repeat_n(cheap, 100));
        let cheap = direct_working_set(code[0].bytes.len(), callable_bytes(&code, 2..102));
        let expensive = direct_working_set(code[0].bytes.len(), callable_bytes(&code, [1].into_iter()));
        assert!(cheap < expensive);
    }

    #[test]
    #[ignore = "requires a ray-tracing device and pinned Slang"]
    fn one_shot_path_rejects_conflicting_interface_owners() -> anyhow::Result<()> {
        let renderer = crate::test_renderer()?;
        use serde_json::json;
        let lamp = |x: f32| json!({"type":"light", "shape":"rectangle", "size":1,
            "translation":[x,0,2], "target":[0,0,0], "energy":1});
        let scene = vork_scene::v2::from_test_value(json!({
            "version":2,
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[0,1,0]]}},
            "geometry":{"triangle":{"attributes":{"POSITION":"p"}}},
            "materials":{"mirror":{"inputs":{"base_metalness":1}}},
            "nodes":[{"type":"camera","translation":[0,0,3]},
                {"type":"mesh","geometry":"triangle","materials":["mirror"]}, lamp(-1.), lamp(1.)],
            "render":{"resolution":[8,8],"settings":{"integrator":"path","samples":1}}
        }))?;
        let mut installed = renderer.install(scene, std::path::Path::new("."))?;
        let trace = &mut installed.path.as_mut().expect("path pipeline").trace;
        assert!(trace.bank.is_none() && trace.shared_lamp_hits);
        trace.validate_interface_record()?;
        // Inject each conflicting boundary owner after ordinary scene admission.
        for (solid, camera_boundary) in [(true, false), (false, true)] {
            trace.queues.solid = solid;
            trace.queues.camera_boundary = camera_boundary;
            let error = trace.validate_interface_record().err()
                .expect("conflicting interface owners must stop the frame");
            assert!(format!("{error:#}").contains("both claim the path interface record"), "{error:#}");
        }
        Ok(())
    }

    #[test]
    fn subtree_mesh_instances_get_distinct_dielectric_solids() -> anyhow::Result<()> {
        use serde_json::json;
        let (positions, indices) = crate::modelling::box_columns([2.; 3]);
        let scene = vork_scene::v2::from_test_value(json!({
            "version":2,
            "buffers":{
                "p":{"type":"vec3","data":positions}, "i":{"type":"u32","data":indices},
                "outer":{"type":"vec3","data":[[0,0,0],[0,0,3]]},
                "inner":{"type":"vec3","data":[[0,0,0],[0,0,1]]}
            },
            "geometry":{"box":{"attributes":{"POSITION":"p"},"indices":"i","material_ranges":[
                {"start":0,"count":18,"material_index":0},{"start":18,"count":18,"material_index":1}
            ]}},
            "materials":{
                "glass":{"inputs":{"transmission_weight":1,"specular_ior":1.5}},
                "second":{"inputs":{"transmission_weight":1,"specular_ior":1.5}}
            },
            "nodes":[
                {"name":"group","instances":{"attributes":{"TRANSLATION":"outer"}},"children":[
                    {"name":"boxes","type":"mesh","geometry":"box","materials":["glass","second"],
                     "instances":{"attributes":{"TRANSLATION":"inner"}}}
                ]},
                {"name":"camera","type":"camera","translation":[0,0,8]}
            ],
            "render":{"camera":"camera","resolution":[16,16]}
        }))?;
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        let installed = renderer.install(scene, std::path::Path::new("."))?;
        let solids = super::solids(&installed.draws, &installed.roots, &installed.materials)?;
        assert_eq!(solids.count, 4);
        let mut by_depth = std::collections::BTreeMap::<u32, Vec<u32>>::new();
        for row in installed.draws.iter().flat_map(|draw| draw.instances.clone()) {
            let row = row as usize;
            let depth = installed.roots[row].local.w_axis.z as u32;
            by_depth.entry(depth).or_default().push(solids.boundaries[row]);
        }
        assert_eq!(by_depth.keys().copied().collect::<Vec<_>>(), [0, 1, 3, 4]);
        let mut distinct = std::collections::BTreeSet::new();
        for boundaries in by_depth.values() {
            assert_eq!(boundaries.as_slice(), [boundaries[0]; 2]);
            assert!(distinct.insert(boundaries[0]));
        }
        assert_eq!(distinct.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3]);
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn receipt_requires_exact_vulkan_query_and_resolved_layout() -> anyhow::Result<()> {
        use super::*;
        let mut receipt: PathCapabilities = serde_json::from_value(serde_json::json!({
            "limits": {
                "max_binding_array_elements_per_shader_stage": 65536,
                "max_binding_array_sampler_elements_per_shader_stage": 4096,
                "max_compute_workgroups_per_dimension": 65535,
                "descriptors": {"ordinary": vec![65536; 6], "ordinary_total": 65536,
                    "indexed": vec![65536; 6], "indexed_total": 65536}
            },
            "compute_width": 256,
            "features": wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY.bits(),
            "variable_descriptor_count": true, "descriptor_queries": {}, "layouts": []
        }))?;
        let entries = TraceLayout::from_limits(&receipt.limits).map_err(anyhow::Error::msg)?;
        let layout = resolve_trace_layout(entries, 0, 0, (wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY, true), |desc| {
            let words = wgpu::hal::vulkan::Device::variable_descriptor_query_inputs(true, desc);
            receipt.descriptor_queries.insert(blake3::hash(bytemuck::cast_slice(&words)).to_hex().to_string(), true);
            Ok(true)
        })?;
        let fallback = |installed_supported| -> anyhow::Result<_> {
            let entries = TraceLayout::from_limits(&receipt.limits).map_err(anyhow::Error::msg)?;
            let mut queries = 0;
            let result = resolve_trace_layout(entries, 0, 0,
                (wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY, true), |_| {
                    queries += 1;
                    Ok(queries == 2 && installed_supported)
                })?;
            assert_eq!(queries, 2);
            Ok(result.identity())
        };
        assert_ne!(fallback(false)?, fallback(true)?);
        receipt.layouts.insert(layout.identity().to_hex().to_string());
        assert_eq!(receipt.layout(0, 0, None)?.identity(), layout.identity());
        *receipt.descriptor_queries.values_mut().next().unwrap() = false;
        assert!(receipt.layout(0, 0, None).is_err());
        receipt.descriptor_queries.clear();
        assert!(receipt.layout(0, 0, None).err().unwrap().to_string().contains("current descriptor query"));
        Ok(())
    }

    #[test]
    fn density_integrator_links_before_surface_and_parallel_batch() -> anyhow::Result<()> {
        for order in [[32, 34, 2], [2, 32, 34], [34, 2, 32]] {
            for first in [true, false] {
                let visited = std::cell::RefCell::new(Vec::new());
                let stages = order.map(|mode| (mode, mode, false)).to_vec();
                let record = |stage: &(u32, u32, bool)| {
                    visited.borrow_mut().push(stage.0);
                    Ok(stage.0)
                };
                let (_, linked) = super::link_scene_stages(stages, first, record,
                    || { visited.borrow_mut().push(0); Ok(()) },
                    |batch| batch.iter().map(record).collect())?;
                assert_eq!(linked, order);
                let mut expected = if first { vec![32, 0] } else { vec![0] };
                expected.extend(order.into_iter().filter(|&mode| !first || mode != 32));
                assert_eq!(visited.into_inner(), expected);
            }
        }
        Ok(())
    }

    // The embedded registry in native.rs does not include these generated engines.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn installed_path_catalogue_loops_have_progress_on_every_back_edge() -> anyhow::Result<()> {
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        // The induction proof also covers stages above release admission's callable limit.
        let target = crate::slang_forward::PathTarget::for_loop_proof(&renderer);
        let programs = crate::programs::Programs::default();
        let mut jobs = super::setup_jobs(wgpu::Backend::Vulkan, true, &[], true)?;
        // Reset builds the source prefix, camera admission searches it, and Surface gathers photons.
        let mut photons = crate::slang_forward::SlangScene::queued_mesh();
        photons.photon_bounds = Some([0., 0., 0., 1.]);
        let photons = std::sync::Arc::new(photons);
        for mode in [6, super::layout::MARKER_ADMIT_CAMERA, crate::slang_forward::SURFACE_STAGE] {
            jobs.push((photons.clone(), mode, false));
        }
        let results = crate::programs::parallel_map_with_limit(
            &jobs,
            crate::programs::preparation_workers(),
            |(scene, mode, flight)| {
                let label = format!("path stage {mode}, flight={flight}, photons={}", scene.photon_bounds.is_some());
                let mut count = 0;
                let mut failures = Vec::new();
                match scene.path_stage_units(&target, &programs, *mode, *flight, None, false) {
                    Ok(units) => {
                        for unit in units {
                            match vork_slang::spirv::check_engine_loop_bounds(&unit.bytes) {
                                Ok(loops) => count += loops,
                                Err(error) => failures.push(format!(
                                    "{label}, module {}: {error}",
                                    unit.digest
                                )),
                            }
                        }
                    }
                    Err(error) => failures.push(format!("{label}: {error:#}")),
                }
                Ok((count, failures))
            },
        )?;
        let count: usize = results.iter().map(|(count, _)| count).sum();
        let failures: Vec<_> = results.into_iter().flat_map(|(_, failures)| failures).collect();
        anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
        assert!(count > 0, "the installed path catalogue did not contain any loops");
        eprintln!("Proved {count} loops across {} path catalogue jobs", jobs.len());
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn exhaustive_setup_prioritizes_long_stages_across_film_variants() -> anyhow::Result<()> {
        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            let jobs = super::setup_jobs(backend, true, &[], true)?;
            for no_film in [true, false] {
                assert!(jobs.iter().any(|(scene, mode, _)| {
                    *mode == crate::slang_forward::SURFACE_STAGE && scene.surface_response.no_film() == no_film
                }));
            }
            assert!(jobs.iter().map(|(_, mode, _)| super::warm_priority(*mode)).is_sorted());
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn pane_stages_are_reserved_for_exhaustive_warmup() -> anyhow::Result<()> {
        for exhaustive in [false, true] {
            let jobs = super::setup_jobs(wgpu::Backend::Vulkan, true, &[], exhaustive)?;
            let modes: std::collections::BTreeSet<_> = jobs.iter()
                .filter(|(scene, _, _)| scene.pane_connection)
                .map(|(_, mode, flight)| (*mode, *flight))
                .collect();
            let expected = if exhaustive { vec![(0, false), (9, false)] } else { vec![] };
            assert_eq!(modes.into_iter().collect::<Vec<_>>(), expected);
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn setup_catalogues_cover_straight_base_lamp_variants() -> anyhow::Result<()> {
        use crate::slang_forward::SurfaceResponse;

        for (backend, compute) in [(wgpu::Backend::Vulkan, true), (wgpu::Backend::Vulkan, false), (wgpu::Backend::Metal, false)] {
            for exhaustive in [false, true] {
                let jobs = super::setup_jobs(backend, compute, &[], exhaustive)?;
                let base: Vec<_> = jobs.iter()
                    .filter(|(scene, _, _)| scene.surface_response == SurfaceResponse::Base)
                    .collect();
                let mut lamp_variants = Vec::new();
                for (scene, mode, flight) in base {
                    assert_eq!(*mode, 0);
                    assert!(!flight && !scene.native_curves && !scene.pane_connection && !scene.dispersion_only);
                    lamp_variants.push((scene.surface_calls.unwrap_or(false), scene.no_local_surface_sources, scene.shared_lamp_hits));
                }
                lamp_variants.sort_unstable();
                // Flat or tree is a runtime choice. Lamp-hit replay and the
                // environment-only class separate the Surface recipes.
                let mut expected = Vec::new();
                for &callable in if compute { &[false, true][..] } else { &[false][..] } {
                    expected.extend([(callable, false, false), (callable, false, true), (callable, true, false)]);
                }
                assert_eq!(lamp_variants, expected, "{backend:?}, exhaustive={exhaustive}");
                for response in [SurfaceResponse::Full, SurfaceResponse::NoFilm] {
                    for curves in [false, true] {
                        let count = jobs.iter().filter(|(s, mode, flight)| *mode == 0
                            && !flight && s.surface_response == response && s.path_field_sources
                            && s.native_curves == curves && !s.shared_lamp_hits).count();
                        assert_eq!(count, usize::from(exhaustive) * (1 + usize::from(compute)));
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn common_setup_keeps_optional_medium_recipes_after_first_pictures() -> anyhow::Result<()> {
        use crate::slang_forward::SURFACE_STAGE;
        for compute in [false, true] {
            let jobs = super::setup_jobs(wgpu::Backend::Vulkan, compute, &[], false)?;
            for callable in [false, true].into_iter().take(1 + usize::from(compute)) {
                // Every lamp class shares the first picture's Surface recipes.
                assert!(jobs.iter().filter(|(scene, mode, _)| *mode == SURFACE_STAGE
                    && scene.surface_calls.unwrap_or(false) == callable && scene.medium.is_none())
                    .all(super::first_picture_job));
            }
            let spatial = jobs.iter().find(|(scene, _, _)|
                scene.medium.as_ref().is_some_and(|medium| medium.spatial_majorants)).unwrap();
            assert!(!super::first_picture_job(spatial));
            let medium_outputs: Vec<_> = jobs.iter().filter(|(_, mode, _)|
                super::MediumFirstOutputs::from_stage(*mode).is_some()).collect();
            assert!(!medium_outputs.is_empty());
            assert!(medium_outputs.into_iter().all(|job| !super::first_picture_job(job)));
        }
        Ok(())
    }

    /// Path stages that installing small scenes of each kind asks for: plain
    /// triangles, curves, a world medium, glass implicit fields, thin film and
    /// glass dispersion. Installation runs on the no-op device and compiles nothing.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    fn representative_installed_stages(backend: wgpu::Backend)
        -> anyhow::Result<Vec<(&'static str, Vec<(crate::slang_forward::SlangScene, crate::programs::Programs, super::StageQueues)>)>> {
        use serde_json::json;
        let quad = json!({
            "p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]},
            "n":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1],[0,0,1]]},
            "i":{"type":"u32","data":[0,1,2,0,2,3]}});
        let scene = |extra_buffers: serde_json::Value, geometry: serde_json::Value, materials: serde_json::Value,
            nodes: serde_json::Value| {
            let mut buffers = quad.clone();
            buffers.as_object_mut().unwrap().extend(extra_buffers.as_object().unwrap().clone());
            let mut all_geometry = json!({"quad":{"attributes":{"POSITION":"p","NORMAL":"n"},"indices":"i"}});
            all_geometry.as_object_mut().unwrap().extend(geometry.as_object().unwrap().clone());
            let mut all_nodes = vec![
                json!({"type":"mesh","geometry":"quad","materials":["floor"],"translation":[0,0,-1],"scale":[4,4,1]}),
                json!({"type":"light","shape":"sun","energy":2}),
                json!({"type":"camera","name":"camera","translation":[0,0,6],"target":[0,0,0]})];
            all_nodes.extend(nodes.as_array().unwrap().iter().cloned());
            let mut all_materials = json!({"floor":{"inputs":{"base_color":[0.6,0.6,0.6]}}});
            all_materials.as_object_mut().unwrap().extend(materials.as_object().unwrap().clone());
            json!({"version":2, "buffers":buffers, "geometry":all_geometry, "materials":all_materials, "nodes":all_nodes,
                "render":{"camera":"camera","resolution":[16,16],"background":[0.1,0.1,0.1]}})
        };
        let mut field = Vec::new();
        for z in 0..8 { for y in 0..8 { for x in 0..8 {
            let p = [x, y, z].map(|v| 2. * v as f32 / 7. - 1.);
            field.push(p.iter().map(|v| v * v).sum::<f32>().sqrt() - 0.7);
        }}}
        let medium = "import vork;\nstruct Inputs {};\nMediumCoefficients medium(MediumContext ctx, Inputs inputs) {\
            MediumCoefficients m; m.absorption = float3(0.02); m.scattering = float3(0.05); m.emission = float3(0.); m.anisotropy = 0.; return m;}";
        let (positions, indices) = crate::modelling::box_columns([2.; 3]);
        let mut sensor_carrier = scene(
            json!({"positions":{"type":"vec3","data":positions},"indices":{"type":"u32","data":indices}}),
            json!({"carrier":{"attributes":{"POSITION":"positions"},"indices":"indices"}}),
            json!({"fog":{"program":{"source":medium.replace("float3(0.02)", "float3(200. * (1. + ctx.position.z))")}}}),
            json!([{"type":"mesh","geometry":"carrier","materials":["fog"]}]));
        sensor_carrier["nodes"][2]["material"] = json!({"program":{"source":"struct Inputs {};
            CameraRay camera(CameraContext c, Inputs i) { CameraRay r = {}; r.origin=c.origin;
                r.direction=c.forward; r.t_min=.001; r.t_max=100.; return r; }
            float3 sensor(SensorContext c, Inputs i) { return float3(c.path_length); }"}});
        let documents = [
            ("spatial sensor", sensor_carrier),
            ("plain triangles", scene(json!({}), json!({}), json!({}), json!([]))),
            ("multiple lamps", scene(json!({}), json!({}), json!({}),
                json!([{"type":"light","shape":"rectangle","energy":3,"translation":[0,0,2]}]))),
            ("curves", scene(
                json!({"cp":{"type":"vec3","data":[[0,-1,0],[0,1,0]]},"cw":{"type":"f32","data":[0.1,0.1]},"cn":{"type":"u32","data":[2]}}),
                json!({"strand":{"topology":"curves","widths":"cw","curve_vertex_counts":"cn","attributes":{"POSITION":"cp"}}}),
                json!({}), json!([{"type":"mesh","geometry":"strand","materials":["floor"]}]))),
            ("medium", scene(json!({}), json!({}),
                json!({"fog":{"program":{"source":medium}}}),
                json!([{"type":"light","shape":"environment","color":[0.2,0.2,0.2],"energy":1,"medium":"fog"}]))),
            ("implicit fields", scene(
                json!({"field":{"type":"f32","dims":[8,8,8],"data":field}}),
                json!({"field":{"topology":"implicit","attributes":{"field":"field"}}}),
                json!({"glass":{"inputs":{"base_weight":0,"transmission_weight":1,"specular_ior":1.333}}}),
                json!([{"type":"mesh","geometry":"field","materials":["glass"]}]))),
            ("film", scene(json!({}), json!({}),
                json!({"film":{"inputs":{"base_color":[0.8,0.8,0.8],"specular_roughness":0.2,
                    "thin_film_weight":1,"thin_film_thickness":0.42,"thin_film_ior":1.33}}}),
                json!([{"type":"mesh","geometry":"quad","materials":["film"]}]))),
            ("dispersion", scene(json!({}), json!({}),
                json!({"prism":{"inputs":{"base_weight":0,"transmission_weight":1,"specular_ior":1.5,"transmission_dispersion_scale":1}}}),
                json!([{"type":"mesh","geometry":"quad","materials":["prism"]}]))),
        ];
        let mut renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        renderer.adapter_info.backend = backend;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let mut installed = Vec::new();
        for (name, document) in documents {
            let mut scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(document)?;
            scene.render.settings = settings.clone();
            super::INSTALLED_STAGES.set(Some(Vec::new()));
            let result = renderer.install(scene, std::path::Path::new("."));
            let stages = super::INSTALLED_STAGES.take().unwrap_or_default();
            result.map_err(|error| error.context(format!("install {name}")))?;
            anyhow::ensure!(!stages.is_empty(), "{name}: installation did not reach the path stages");
            installed.push((name, stages));
        }
        Ok(installed)
    }

    /// Every fixed path engine a representative scene installs must be one
    /// that exhaustive setup prepares, compared by the engine's cache inputs:
    /// stage, compiler arguments, modules and transforms. A specialization
    /// that installation selects but setup does not prepare is a compile at
    /// the first picture. Plain setup must cover the plain-triangle scene.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn setup_catalogues_cover_representative_installed_stages() -> anyhow::Result<()> {
        use std::collections::BTreeSet;
        let store = tempfile::tempdir()?;
        let empty = crate::programs::Programs::default();
        let dump = std::env::var_os("VORK_TEST_STAGE_CATALOGUE_DUMP");
        let mut lines = Vec::new();
        let mut misses = Vec::new();
        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            let target = crate::slang_forward::PathTarget::for_keys(backend == wgpu::Backend::Metal, true,
                crate::disk_cache::Store::for_test(store.path().into()));
            let mut catalogues = Vec::new();
            let mut first_picture_keys = BTreeSet::new();
            for exhaustive in [false, true] {
                let mut keys = BTreeSet::new();
                let jobs = super::setup_jobs(backend, true, &[], exhaustive)?;
                for job @ (scene, mode, flight) in &jobs {
                    let key = scene.path_stage_engine_key(&target, &empty, *mode, *flight)?
                        .ok_or_else(|| anyhow::anyhow!("setup stage {mode} is not a fixed engine"))?;
                    lines.push(format!("{backend:?} exhaustive={exhaustive} stage={mode} flight={flight} {key}"));
                    if !exhaustive && super::first_picture_job(job) {
                        first_picture_keys.insert(key.clone());
                    }
                    keys.insert(key);
                }
                catalogues.push(keys);
            }
            let [plain, all] = &catalogues[..] else { unreachable!() };
            let mut sensor_fog = crate::slang_forward::SlangScene::queued_mesh();
            std::sync::Arc::make_mut(sensor_fog.camera.as_mut().unwrap()).sensor = true;
            sensor_fog.medium = Some(std::sync::Arc::new(crate::medium::Native {
                homogeneous: true, repeated_homogeneous_binding: true, ..Default::default()
            }));
            let key = sensor_fog.path_stage_engine_key(&target, &empty, 32, false)?.unwrap();
            anyhow::ensure!(all.contains(&key), "{backend:?}: missing fixed stage 32 for sensor and repeated binding");
            for (name, installs) in representative_installed_stages(backend)? {
                // Each scene must keep the fact it stands for and reach the stage it specializes.
                use crate::slang_forward::{SHADOW_SHADING_STAGE, SURFACE_STAGE, SurfaceResponse};
                let (represents, stage): (fn(&crate::slang_forward::SlangScene) -> bool, u32) = match name {
                    "spatial sensor" => (|scene| scene.medium.as_ref().is_some_and(|m| m.spatial_majorants)
                        && scene.camera.as_ref().is_some_and(|c| c.sensor), 32),
                    "multiple lamps" => (|scene| scene.shared_lamp_hits, SURFACE_STAGE),
                    "curves" => (|scene| scene.native_curves, SURFACE_STAGE),
                    "medium" => (|scene| scene.medium.is_some(), SURFACE_STAGE),
                    "implicit fields" => (|scene| scene.path_fields, SHADOW_SHADING_STAGE),
                    "film" => (|scene| scene.surface_response == SurfaceResponse::Full, SURFACE_STAGE),
                    "dispersion" => (|scene| scene.dispersion_only, SURFACE_STAGE),
                    _ => (|_| true, SURFACE_STAGE),
                };
                anyhow::ensure!(installs.iter().any(|(scene, _, queues)| represents(scene)
                    && queues.stages(scene.medium.is_some()).any(|(_, mode, _)| mode == stage)),
                    "{backend:?} {name}: the installed scene lacks its fact or does not reach stage {stage}");
                let mut fixed = 0;
                for (scene, programs, queues) in installs {
                    for (_, mode, flight) in queues.stages(scene.medium.is_some()) {
                        let Some(key) = scene.path_stage_engine_key(&target, &programs, mode, flight)? else { continue };
                        fixed += 1;
                        lines.push(format!("{backend:?} scene={name:?} stage={mode} flight={flight} plain={} {key}", plain.contains(&key)));
                        if backend == wgpu::Backend::Vulkan && matches!(name, "plain triangles" | "multiple lamps" | "film") && plain.contains(&key) {
                            anyhow::ensure!(first_picture_keys.contains(&key),
                                "{name}: plain setup defers first-picture stage {mode}");
                        }
                        if !all.contains(&key) || name == "plain triangles" && !plain.contains(&key) {
                            misses.push(format!("{backend:?} {name}: stage {mode} (flight {flight}) installs an engine \
                                {} setup does not prepare: {key}", if all.contains(&key) { "plain" } else { "exhaustive" }));
                        }
                    }
                }
                anyhow::ensure!(fixed > 0, "{backend:?} {name}: no fixed path engines installed");
            }
        }
        if let Some(dump) = dump { std::fs::write(dump, lines.join("\n") + "\n")?; }
        anyhow::ensure!(misses.is_empty(), "{}", misses.join("\n"));
        Ok(())
    }

    #[cfg(vork_private_tests)]
    #[test]
    fn warm_surface_suites_cover_every_variant() -> anyhow::Result<()> {
        use crate::slang_forward::{PathTarget, SURFACE_STAGE, SURFACE_VARIANTS};
        use std::collections::{BTreeMap, BTreeSet};

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let fixtures: BTreeMap<String, serde_json::Value> = serde_json::from_str(include_str!(
            "../../../../internal/quickpair/surface-scenes.json"
        ))?;
        assert_eq!(fixtures.keys().map(String::as_str).collect::<BTreeSet<_>>(),
            SURFACE_VARIANTS.iter().map(|(variant, _, _)| *variant).collect(),
            "every Surface variant needs a default benchmark scene");

        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let store = tempfile::tempdir()?;
        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            let target = PathTarget::for_keys(backend == wgpu::Backend::Metal, true,
                crate::disk_cache::Store::for_test(store.path().into()));
            let mut renderer = pollster::block_on(crate::Renderer::create(
                crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
            ))?;
            renderer.adapter_info.backend = backend;
            for (expected, row) in &fixtures {
                let path = root.join(row["scene"].as_str().expect("benchmark scene path"));
                let mut scene = crate::load_scene_document(&path)?;
                scene.render.settings = settings.clone();
                super::INSTALLED_STAGES.set(Some(Vec::new()));
                let result = renderer.install(scene, path.parent().unwrap());
                let installed = super::INSTALLED_STAGES.take().unwrap_or_default();
                result.map_err(|error| error.context(format!("install {}", path.display())))?;
                let mut seen = BTreeSet::new();
                for (scene, programs, queues) in installed {
                    for (_, mode, flight) in queues.stages(scene.medium.is_some()) {
                        if mode == SURFACE_STAGE {
                            let key = scene.path_stage_engine_key(&target, &programs, mode, flight)?
                                .expect("benchmark fixture needs a fixed Surface stage");
                            let &(selected, _, _) = SURFACE_VARIANTS.iter()
                                .find(|(_, _, bound)| bound.is_none_or(|flag| key.split_whitespace().any(|arg| arg == flag)))
                                .expect("Surface variants need a fallback");
                            // Installation selected the key. The setup catalogue
                            // owns compilation of fixed Surface variants.
                            seen.insert(selected);
                            println!("{backend:?} surface-{expected}: {selected} ({key})");
                        }
                    }
                }
                assert_eq!(seen, BTreeSet::from([expected.as_str()]), "{backend:?} {}", path.display());
            }
        }
        Ok(())
    }

    #[test]
    fn medium_first_outputs_respect_the_coverage_diagnostic() -> anyhow::Result<()> {
        const EXPECTED: &str = "VORK_TEST_MEDIUM_FIRST_OUTPUT_STAGE";
        if let Ok(stage) = std::env::var(EXPECTED) {
            let mut queues = super::StageQueues { medium: true, ..Default::default() };
            queues.plan_first_outputs(true, false, || true);
            assert_eq!(queues.first_output_stage(), stage.parse::<u32>()?);
            queues.plan_first_outputs(true, false, || false);
            assert_eq!(queues.first_output_stage(), 55);
            queues.plan_first_outputs(true, true, || false);
            assert_eq!(queues.first_output_stage(), if stage=="56" {57} else {55});
            queues.solid=true;
            queues.plan_first_outputs(true, true, || true);
            assert_eq!(queues.first_output_stage(), if stage=="56" {57} else {55});
            queues.plan_first_outputs(true, false, || false);
            assert_eq!(queues.first_output_stage(), 55);
            return Ok(());
        }

        // The proof policy is read once per process. Start the same test with
        // each diagnostic policy so tests cannot change another test's policy.
        for (selection, expected) in [("", "56"), ("coverage", "55"), ("all", "55"), ("constant", "56")] {
            let result = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env("VORK_NO_PROOFS", selection)
                .env(EXPECTED, expected)
                .output()?;
            assert!(result.status.success(), "proof selection {selection:?}: {}{}",
                String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn medium_first_outputs_warm_the_callers_used_by_installation() -> anyhow::Result<()> {
        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            for exhaustive in [false, true] {
                let jobs = super::setup_jobs(backend, true, &[], exhaustive)?;
                let mut modes: Vec<_> = jobs.iter()
                    .filter_map(|(_, mode, flight)| matches!(*mode, 55..=57).then_some((*mode, *flight)))
                    .collect();
                modes.sort_unstable();
                let expected: &[(u32, bool)] = if exhaustive || backend == wgpu::Backend::Metal {
                    &[(55, false), (56, false), (57, false)]
                } else {
                    &[(55, false), (57, false)]
                };
                assert_eq!(modes, expected, "{backend:?}, exhaustive={exhaustive}");
            }
        }
        for mode in [55, 56, 57] {
            let diagnostic = super::setup_jobs(wgpu::Backend::Vulkan, true, &[mode], false)?;
            assert_eq!(diagnostic.iter().map(|(_, mode, _)| *mode).collect::<Vec<_>>(), [mode]);
        }

        let coverage = super::metal_caller_plan(55, false);
        assert!(coverage.table);
        assert!(!coverage.warm_alternate);
        let opaque = super::metal_caller_plan(56, false);
        assert!(!opaque.table);
        assert!(!opaque.warm_alternate);
        Ok(())
    }

    #[test]
    fn medium_camera_walks_reserve_an_independent_interior_row() {
        use super::{MediumFirstOutputs, StageQueues};

        for (first_outputs, copies) in [
            (None, 1),
            (Some(MediumFirstOutputs::Opaque), 1),
            (Some(MediumFirstOutputs::Coverage), 2),
            (Some(MediumFirstOutputs::TriangleGuides), 2),
        ] {
            let queues = StageQueues { medium: true, first_outputs, ..Default::default() };
            assert_eq!(queues.interior_copies(true), copies);
            assert_eq!(queues.interior_copies(false), 1);
        }
    }

    /// Only the affected RADV target needs a separate medium-leg callable.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn medium_leg_callable_is_built_with_the_raygen_arguments() -> anyhow::Result<()> {
        let store = tempfile::tempdir()?;
        let empty = crate::programs::Programs::default();
        assert_eq!(super::stages::STAGES.iter().filter(|stage| stage.medium_leg_unit).map(|stage| stage.mode).collect::<Vec<_>>(), [49]);
        for (backend, split) in [(wgpu::Backend::Vulkan, true), (wgpu::Backend::Vulkan, false), (wgpu::Backend::Metal, false)] {
            let mut target = crate::slang_forward::PathTarget::for_keys(backend == wgpu::Backend::Metal, true,
                crate::disk_cache::Store::for_test(store.path().into()));
            target.split_medium_leg = split;
            let jobs = super::setup_jobs(backend, true, &[], true)?;
            let (scene, _, flight) = jobs.iter().find(|(_, mode, _)| *mode == 49)
                .ok_or_else(|| anyhow::anyhow!("{backend:?}: exhaustive setup lacks stage 49"))?;
            let keys = scene.path_stage_unit_keys(&target, &empty, 49, *flight)?;
            let args = |key: &Option<String>| key.as_deref().and_then(|key| key.split_once(' '))
                .map(|(_, args)| args.split(' ').map(str::to_owned).collect::<Vec<_>>());
            let raygen = args(&keys[0]).expect("fixed stage 49 raygen");
            if !split {
                assert_eq!(keys.len(), 1);
                assert!(!raygen.iter().any(|arg| arg == "-DVORK_MEDIUM_LEG_CALLABLE"));
                continue;
            }
            assert!(raygen.iter().any(|arg| arg == "-DVORK_MEDIUM_LEG_CALLABLE"), "{raygen:?}");
            let leg = args(keys.last().unwrap()).expect("fixed medium leg callable");
            assert_eq!(leg, raygen.into_iter().filter(|arg| arg != "-DVORK_MEDIUM_LEG_CALLABLE").collect::<Vec<_>>());
        }
        Ok(())
    }

    #[test]
    fn adaptive_state_requires_samples_after_the_pilot() {
        for budget in 1..=16 {
            assert_eq!(super::adaptive_pilot(budget), None);
        }
        assert_eq!(super::adaptive_pilot(17), Some(16));
        assert_eq!(super::adaptive_pilot(1024), Some(32));
    }

    #[test]
    fn path_stage_specialization_is_off_by_default() {
        use std::ffi::OsStr;

        assert!(!super::stage_specialization_opted_in(None));
        for value in ["", "0", "false"] {
            assert!(!super::stage_specialization_opted_in(Some(OsStr::new(value))));
        }
    }

    #[test]
    fn path_stage_specialization_can_be_enabled_for_measurement() {
        assert!(super::stage_specialization_opted_in(Some(std::ffi::OsStr::new("1"))));
    }

    #[test]
    fn closest_queue_probes_start_bounded_tiled_groups() {
        for mode in [super::CLOSEST_STAGE, 46, 49] {
            assert!(starts_closest_queue(mode));
            assert_eq!(PathStage::of(mode).queue_word(), Some(0));
        }
        for mode in [6, 32, 37] { assert!(!starts_closest_queue(mode)); }
        let rounds = 65;
        for stages_per_round in [1, 17, 64] {
            let mut pending = 0;
            for round in 0usize..rounds {
                if round.is_power_of_two() {
                    assert_eq!(pending, 0, "probe for round {round} must precede its group");
                }
                for stage in 1..=stages_per_round {
                    pending += 1;
                    assert!(pending * 2 <= crate::command_finish::METAL_SEGMENT_PASSES as usize);
                    if finish_tiled_group(pending, stage == stages_per_round, round + 1, rounds) {
                        pending = 0;
                    }
                }
            }
            assert_eq!(pending, 0, "tile must finish its last round");
        }
    }

    /// Walk the chunks as the frame does: a chunk runs when it starts at the
    /// next uncovered leaf and is a leaf, or once a launch has been timed, a
    /// block `fits` allows. Empty interleaved leaves cover without a launch.
    fn walk(chunks: &[super::Chunk], fits: impl Fn(&super::Chunk) -> bool) -> Vec<usize> {
        let mut covered = 0;
        let mut ran = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            if chunk.starts_at(covered) && (chunk.is_leaf() || (!ran.is_empty() && fits(chunk))) {
                covered = chunk.end();
                if chunk.rows > 0 { ran.push(index); }
            }
        }
        ran
    }

    /// Every (plane, row) the walk launches, each exactly once.
    fn covers_each_row_once(chunks: &[super::Chunk], ran: &[usize], height: u32, planes: u32) {
        let mut seen = std::collections::HashSet::new();
        for &i in ran {
            let c = &chunks[i];
            for plane in c.first_plane..c.first_plane + c.planes {
                for k in 0..c.rows {
                    let row = c.image_row(k);
                    assert!(row < height && seen.insert((plane, row)), "chunk {i} repeats a row");
                }
            }
        }
        assert_eq!(seen.len() as u32, height * planes);
    }

    #[test]
    fn cold_tiles_interleave_rows_and_grow_after_one_timed_leaf() {
        // Black hole, cold: 320x180, 16 planes, leaves of at most 320x50.
        // Four interleaved leaves hold rows 0, 2, 1 and 3 modulo four.
        let (chunks, leaves, interleaved) = super::tile_chunks([320, 180], [320, 50], 1, 16, 16, true, 320 * 180 * 16);
        assert!(interleaved && leaves == 4);
        let rows: Vec<_> = chunks.iter().filter(|c| c.is_leaf()).take(4).map(|c| (c.row, c.stride, c.rows)).collect();
        assert_eq!(rows, [(0, 4, 45), (2, 4, 45), (1, 4, 45), (3, 4, 45)]);
        assert_eq!(chunks.iter().filter(|c| c.is_leaf()).count(), 64);
        // Unlimited budget: one timed leaf sizes the rest of the first image
        // (every row not 0 mod 4), then the other fifteen planes at once.
        let ran = walk(&chunks, |_| true);
        let shape: Vec<_> = ran.iter().map(|&i| (chunks[i].first_plane, chunks[i].planes, chunks[i].leaves.len())).collect();
        assert_eq!(shape, [(0, 1, 1), (0, 1, 3), (1, 15, 60)]);
        let rest = &chunks[ran[1]];
        assert_eq!((rest.tile(), rest.rows), ([0, 0, 4, 1], 135));
        assert_eq!((0..5).map(|k| rest.image_row(k)).collect::<Vec<_>>(), [1, 2, 3, 5, 6]);
        covers_each_row_once(&chunks, &ran, 180, 16);
        // The rest does not fit: leaf, leaf, then the aligned pair of leaves.
        let ran = walk(&chunks, |c| c.leaves.len() <= 2);
        let shape: Vec<_> = ran.iter().take(3).map(|&i| (chunks[i].first_plane, chunks[i].leaves.len())).collect();
        assert_eq!(shape, [(0, 1), (0, 1), (0, 2)]);
        assert_eq!((chunks[ran[2]].row, chunks[ran[2]].stride), (1, 2));
        // No block fits: every leaf runs.
        assert_eq!(walk(&chunks, |_| false).len(), 64);
        // Every walk covers each row of each plane once, whatever the budget allows.
        for most in [2, 3, 4, 8, 16, 32, 64] {
            let ran = walk(&chunks, |c| c.leaves.len() <= most);
            covers_each_row_once(&chunks, &ran, 180, 16);
            assert!(ran.windows(2).all(|w| chunks[w[0]].end() <= chunks[w[1]].leaves.start));
        }
        // The pool needs the largest block: fifteen of the sixteen planes.
        assert_eq!(chunks.iter().map(|c| c.rays(16)).max(), Some(320 * 180 * 15));
        // A measured recording is contiguous leaves only.
        let (measured, leaves, interleaved) = super::tile_chunks([320, 180], [320, 50], 1, 16, 16, false, u64::MAX);
        assert!(!interleaved && leaves == 4 && measured.len() == 64);
        assert!(measured.iter().all(|c| c.is_leaf() && c.stride == 1));
        // Leaves narrower than a row stay contiguous and get no block within the image.
        let (narrow, _, interleaved) = super::tile_chunks([640, 360], [320, 1], 1, 1, 1, true, u64::MAX);
        assert!(!interleaved && narrow.iter().all(|c| c.is_leaf()));
    }

    #[test]
    fn cold_full_hd_first_image_takes_two_launches() {
        // 1920x1080, one plane per batch, eight samples: 135 leaves of eight
        // rows round up to 256 interleaved leaves of at most five rows.
        let (chunks, leaves, _) = super::tile_chunks([1920, 1080], [1920, 8], 1, 1, 8, true, 1920 * 1080);
        assert_eq!(leaves, 256);
        assert!(chunks.iter().filter(|c| c.is_leaf()).all(|c| c.rows <= 5 && c.rows >= 4));
        // One timed leaf, then the rest of the image.
        let first = walk(&chunks, |_| true);
        assert_eq!(first.len(), 2);
        covers_each_row_once(&chunks, &first, 1080, 1);
        // A pool of half the image: after two leaves, the rest of the first
        // half (even rows not 0 mod 128), then the other half (odd rows).
        let (half, _, _) = super::tile_chunks([1920, 1080], [1920, 8], 1, 1, 8, true, 1920 * 540);
        let ramp = walk(&half, |c| c.leaves.start >= 2);
        let sizes: Vec<_> = ramp.iter().map(|&i| half[i].leaves.len()).collect();
        assert_eq!(sizes, [1, 1, 126, 128]);
        assert_eq!(half[ramp[2]].tile(), [0, 0, 64, 2]);
        covers_each_row_once(&half, &ramp, 1080, 1);
        // Two equal leaves give no secant; a pair then does, and the rest of
        // the image follows from leaf 4 (every row not 0 mod 64).
        let ramp = walk(&chunks, |c| c.leaves.len() <= 2 || c.leaves.start == 4);
        let sizes: Vec<_> = ramp.iter().map(|&i| chunks[i].leaves.len()).collect();
        assert_eq!(sizes, [1, 1, 2, 252]);
        assert_eq!(chunks[ramp[3]].tile(), [0, 0, 64, 1]);
        covers_each_row_once(&chunks, &ramp, 1080, 1);
        // A later sample, once timed, may run the whole image in one launch.
        assert_eq!(chunks[0].leaves, 0..256);
        // At most half the image per launch: a leaf, the rest of the first half, the other half.
        let half = walk(&chunks, |c| c.leaves.len() <= 128);
        assert_eq!(half.iter().map(|&i| chunks[i].leaves.len()).collect::<Vec<_>>(), [1, 127, 128]);
        covers_each_row_once(&chunks, &half, 1080, 1);
    }

    #[test]
    fn interleaved_leaves_past_the_last_row_are_empty() {
        // Three rows, one row per leaf: four leaves, the one for row 3 is empty.
        let (chunks, leaves, interleaved) = super::tile_chunks([64, 3], [64, 1], 1, 1, 1, true, u64::MAX);
        assert!(interleaved && leaves == 4);
        assert_eq!(chunks.iter().filter(|c| c.is_leaf() && c.rows == 0).count(), 1);
        for most in [1, 2, 3, 4] {
            covers_each_row_once(&chunks, &walk(&chunks, |c| c.leaves.len() <= most), 3, 1);
        }
    }

    #[test]
    fn path_layout_fits_every_backend_per_stage() {
        let globals = layout_entries();
        let materials = crate::pipelines::material_entries_for(
            vork_slang::registry::MATERIAL_TEXTURE_CAPACITY,
            vork_slang::registry::MATERIAL_SAMPLER_CAPACITY);
        let hits = [crate::rt::hit_buffers_entry(0, wgpu::ShaderStages::COMPUTE)];
        let groups: [&[wgpu::BindGroupLayoutEntry]; 3] = [&globals, &materials, &hits];
        crate::pipelines::check_stage_limits("path layout", &groups, wgpu::ShaderStages::COMPUTE).unwrap();
    }

    use super::*;

    #[test]
    fn material_room_refuses_only_pairs_the_device_cannot_bind() {
        let (t, s) = MaterialRoom::BASE;
        // 32 shared slots above the minimum and at least 32 of each type.
        let room = MaterialRoom { textures: 40, samplers: 32, shared: 32 };
        assert_eq!(room.partition(), (t, s + 32));
        // One extra image and no extra sampler fits, though not the default table.
        room.check(t + 1, s).unwrap();
        assert_eq!(room.capacity_for(t + 1, s), (t + 32, s));
        room.check(t + 32, 0).unwrap();
        assert_eq!(room.capacity_for(t + 32, 0), (t + 32, s));
        room.check(t + 12, s + 20).unwrap();
        assert_eq!(room.capacity_for(t + 12, s + 20), (t + 12, s + 20));
        // Scenes inside the device-wide table keep its shared layout.
        assert_eq!(room.capacity_for(t, s + 32), (t, s + 32));
        assert_eq!(room.capacity_for(0, 0), room.partition());
        // The pair must fit the shared room as well as each type's room.
        let shared = room.check(t + 13, s + 20).unwrap_err();
        assert!(shared.contains("shared staged capacity"), "{shared}");
        let textures = room.check(t + 33, 0).unwrap_err();
        assert!(textures.contains(&format!("{} material textures exceed staged capacity {}", t + 33, t + 32)), "{textures}");
        let samplers = MaterialRoom { textures: 64, samplers: 8, shared: 64 }.check(0, s + 9).unwrap_err();
        assert!(samplers.contains(&format!("exceed staged capacity {}", s + 8)), "{samplers}");
        // A type limit below the shared room leaves the rest to the other type.
        let narrow = MaterialRoom { textures: 10, samplers: 100, shared: 50 };
        assert_eq!(narrow.partition(), (t, s + 50));
        assert_eq!(narrow.capacity_for(t + 10, s + 40), (t + 10, s + 40));
        narrow.check(t + 10, s + 40).unwrap();
        assert!(narrow.check(t + 10, s + 41).is_err());
    }

    /// A copy of staged_transport.slang's solid_bounds_hold (its object-space margin
    /// γ7·(|W|·|p|+|W_t|)), in f32 as the kernel evaluates it.
    fn kernel_holds(bounds: (Vec3, Vec3), model: Mat4, p: Vec3) -> bool {
        let w = model.inverse();
        let local = w.transform_point3(p);
        let error = Vec3::from_array([0, 1, 2].map(|i| w.row(i).abs().dot(p.abs().extend(1.)))) * vork_slang::registry::FP32_GAMMA7;
        !(local + error).cmplt(bounds.0).any() && !(local - error).cmpgt(bounds.1).any()
    }
    #[test]
    fn placed_bounds_hold_every_point_the_kernel_holds() {
        let unit = (Vec3::splat(-0.5), Vec3::splat(0.5));
        for model in [
            Mat4::from_translation(Vec3::new(1000., 0., 0.)),
            Mat4::from_translation(Vec3::new(-4000., 250., 9000.)),
            Mat4::from_scale_rotation_translation(Vec3::new(0.01, 3., 100.), glam::Quat::from_rotation_y(0.7), Vec3::new(1000., -20., 5.)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1e-3), glam::Quat::from_rotation_x(1.1), Vec3::new(0., 0., 2000.)),
            // A sheared placement (condition number about 100) at the origin.
            Mat4::from_cols(glam::Vec4::new(0.5, 0.49, 0., 0.), glam::Vec4::new(0.49, 0.5, 0., 0.), glam::Vec4::Z, glam::Vec4::W),
        ] {
            let (lo, hi) = placed_bounds(unit, model);
            assert!(lo.is_finite() && hi.is_finite(), "{model:?}");
            // Along each axis from the solid's centre, find the farthest point the
            // kernel holds (the held set is convex, so bisect).
            let centre = model.transform_point3(Vec3::ZERO);
            for axis in 0..3 {
                for side in [-1_f32, 1.] {
                    let at = |d: f32| {let mut q = centre; q[axis] += side * d; q};
                    let (mut held, mut out) = (0_f32, 2. * (hi[axis] - lo[axis]));
                    assert!(!kernel_holds(unit, model, at(out)));
                    loop {
                        let mid = 0.5 * (held + out);
                        if mid == held || mid == out {break;}
                        if kernel_holds(unit, model, at(mid)) {held = mid} else {out = mid}
                    }
                    let p = at(held);
                    assert!(p[axis] >= lo[axis] && p[axis] <= hi[axis], "{model:?} axis {axis} side {side}: kernel holds {p:?} outside {lo:?}..{hi:?}");
                }
            }
        }
        // Too ill-conditioned to bound (eigenvalues 1 and 2^-22): unbounded.
        let (a, b) = (0.5 + 2_f32.powi(-23), 0.5 - 2_f32.powi(-23));
        let ill = Mat4::from_cols(glam::Vec4::new(a, b, 0., 0.), glam::Vec4::new(b, a, 0., 0.), glam::Vec4::Z, glam::Vec4::W);
        assert_eq!(placed_bounds(unit, ill), UNBOUNDED);
    }

    #[test]
    fn open_solids_are_found_across_groups() {
        // A unit cube: 12 triangles over 8 corners, outward winding.
        let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let quads = |faces: &[[u32; 4]]| -> Vec<u32> {faces.iter().flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]]).collect()};
        let closed = |indices: &[u32]| closed_edges(triangles(indices));
        let cube = quads(&faces);
        assert!(closed(&cube));
        // Material groups are checked together, including winding and duplicate faces.
        assert!(!closed(&quads(&faces[..5])));
        assert!(!closed(&[quads(&faces[..5]), quads(&[[1, 5, 7, 3]])].concat()));
        assert!(!closed(&[cube.clone(), quads(&faces[5..])].concat()));
        assert!(!closed(&[cube.clone(), vec![0, 0, 1]].concat()));
    }

    fn check_boundary_ranges(positions: Vec<[f32; 3]>, indices: Vec<u32>, split: usize, deform: bool) -> (bool, bool) {
        let geometry = crate::geometry::Geometry {
            vertices: positions.into_iter().map(|position| Vertex {
                POSITION: position, ..bytemuck::Zeroable::zeroed()
            }).collect(),
            indices,
            point_centers: Vec::new(),
            point_widths: Vec::new(),
            point_normals: Vec::new(),
            shared_point_shape: false,
            refinement: None,
            vertex_ids: Vec::new(),
            primitive_ids: Vec::new(),
            bounds: (Vec3::ZERO, Vec3::ZERO),
            uv_sets: 0,
            attributes: Default::default(),
        };
        let ranges = [
            BoundaryRange { geometry: &geometry, start: 0, end: split, deform },
            BoundaryRange { geometry: &geometry, start: split, end: geometry.indices.len(), deform },
        ];
        let mut welds = Default::default();
        (matches!(boundary_closure(&ranges, &mut welds), SolidClosure::Closed), !welds.is_empty())
    }

    #[test]
    fn split_seam_preserves_centimetre_triangle_with_distant_vertex() {
        let corners: [[f32; 3]; 4] = [[0., 0., 0.], [0.01, 0., 0.], [0., 0.01, 0.], [0., 0., 20_000.]];
        let tetrahedron = vec![0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];
        assert_eq!(check_boundary_ranges(corners.to_vec(), tetrahedron.clone(), 3, false), (true, false));

        // Duplicate the near face's positions as a separate attribute chart.
        let mut positions = corners.to_vec();
        positions.extend([[-0., 0., 0.], corners[1], corners[2]]);
        let mut split = tetrahedron;
        for index in &mut split[..3] {
            *index += 4;
        }
        assert_eq!(check_boundary_ranges(positions.clone(), split.clone(), 3, false), (true, true));
        assert_eq!(check_boundary_ranges(positions.clone(), split.clone(), 3, true), (false, false));

        // Even a one-ULP mismatch at the seam leaves the boundary open.
        positions[5][0] = positions[5][0].next_up();
        assert_eq!(check_boundary_ranges(positions, split, 3, false), (false, true));
    }

    #[test]
    fn projected_ocean_grid_requires_a_closed_skirt() {
        // Project screen rays from one metre above the surface. The near
        // grid has centimetre edges while the horizon row reaches 20 km.
        let mut positions = Vec::new();
        for down in [1., 0.25, 1. / 20_000.] {
            for across in [-0.01, 0., 0.01] {
                positions.push([across / down, 0., 1. / down]);
            }
        }
        let mut top = Vec::new();
        for i in [0, 1, 3, 4] {
            top.extend([i, i + 3, i + 1, i + 1, i + 3, i + 4]);
        }
        let perimeter = [0, 3, 6, 7, 8, 5, 2, 1];
        positions.extend(perimeter.map(|i| {
            let [x, _, z] = positions[i];
            [x, -120., z]
        }));
        positions.push([0., -120., 10_000.]);
        let mut closed = top.clone();
        for i in 0..perimeter.len() {
            let j = (i + 1) % perimeter.len();
            let (a, b) = (perimeter[i] as u32, perimeter[j] as u32);
            let (ab, bb) = (9 + i as u32, 9 + j as u32);
            closed.extend([b, a, ab, b, ab, bb, 17, bb, ab]);
        }
        assert_eq!(check_boundary_ranges(positions.clone(), closed.clone(), top.len(), false), (true, false));
        assert_eq!(check_boundary_ranges(positions.clone(), top.clone(), top.len(), false), (false, true));

        // Give the skirt a separate chart, then open its seam at the horizon.
        positions.extend_from_within(..9);
        for index in &mut closed[top.len()..] {
            if *index < 9 {
                *index += 18;
            }
        }
        assert_eq!(check_boundary_ranges(positions.clone(), closed.clone(), top.len(), false), (true, true));
        let horizon_z = &mut positions[18 + 7][2];
        *horizon_z = horizon_z.next_up();
        assert_eq!(check_boundary_ranges(positions, closed, top.len(), false), (false, true));
    }

    #[test]
    fn camera_exterior_requires_resting_solids_and_missing_origin_balls() {
        let solid=|rest_bounds|PathSolid {lo:Vec3::splat(-1.),hi:Vec3::splat(1.),row:0,
            contact_bounds:(Vec3::splat(f32::NEG_INFINITY),Vec3::splat(f32::INFINITY)),shadow_bounds:None,rest_bounds};
        let unit=Some((Vec3::splat(-1.),Vec3::splat(1.)));
        let far=Some((Vec3::new(9.,-1.,-1.),Vec3::new(11.,1.,1.)));
        let ball=|x:f32,radius:f32|(Vec3::new(x,0.,0.),radius);
        // Without a solid no camera can be inside one: a tracked, programmed or
        // otherwise unknown camera holds the proof as a known one does.
        assert!(camera_exterior(&[],None));
        assert!(camera_exterior(&[],Some(&[ball(0.,1.)])));
        // With a solid, unknown origins prove nothing.
        assert!(!camera_exterior(&[solid(unit)],None));
        assert!(!camera_exterior(&[solid(far)],None));
        assert!(camera_exterior(&[solid(unit),solid(far)],Some(&[ball(4.,2.5)])));
        // Inside, touching, and a ball reaching the box all keep the query.
        assert!(!camera_exterior(&[solid(unit)],Some(&[ball(0.,0.)])));
        assert!(!camera_exterior(&[solid(unit)],Some(&[ball(3.,2.)])));
        assert!(!camera_exterior(&[solid(unit),solid(far)],Some(&[ball(4.,5.5)])));
        // Every camera and every solid must pass.
        assert!(!camera_exterior(&[solid(unit)],Some(&[ball(4.,1.),ball(1.5,1.)])));
        assert!(!camera_exterior(&[solid(unit),solid(None)],Some(&[ball(4.,1.)])));
    }
    /// The all-pairs definition overlap_capacity must equal: the fewest boxes
    /// overlapping on one axis, or one more than the most boxes one box meets.
    fn overlap_capacity_by_all_pairs(bounds: &[(Vec3,Vec3)]) -> u32 {
        let boxes:Vec<_>=bounds.iter().copied().filter(|(lo,hi)|lo.cmple(*hi).all()).collect();
        let axis=(0..3).map(|k|boxes.iter().map(|a|boxes.iter().filter(|b|b.0[k]<=a.0[k] && a.0[k]<=b.1[k]).count() as u32).max().unwrap_or(0)).min().unwrap();
        let degree=boxes.iter().enumerate().map(|(i,a)|boxes.iter().enumerate()
            .filter(|&(j,b)|i!=j && a.0.cmple(b.1).all() && b.0.cmple(a.1).all()).count() as u32).max();
        degree.map_or(0,|d|axis.min(d+1))
    }
    #[test]
    fn overlap_capacity_agrees_with_all_pairs() {
        let mut seed=0x9e3779b9u32;
        let mut next=|scale:f32|{seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;(seed>>8) as f32/(1u32<<24) as f32*scale};
        for case in 0..400 {
            let count=1+case%37;
            let spread=[2.,6.,20.][case%3];
            let bounds:Vec<_>=(0..count).map(|_|{
                // Integer corners make touching boxes common.
                let lo=Vec3::new(next(spread).floor(),next(spread).floor(),next(spread).floor());
                (lo,lo+Vec3::new(next(4.).floor(),next(4.).floor(),next(4.).floor()))
            }).collect();
            assert_eq!(overlap_capacity(&bounds),overlap_capacity_by_all_pairs(&bounds),"{bounds:?}");
        }
    }
    /// Path area audit p-3: 100,000 separated unit cubes in a row along y share
    /// their x and z intervals. All-pairs sweeping along x tested 5·10⁹ pairs;
    /// the axis bound (one) settles it. A 30³ lattice of separated cubes has
    /// 900 boxes open on every axis yet no two meet: sweeping it tests each
    /// box against fewer than the axis bound.
    #[test]
    fn overlap_capacity_of_separated_rows_and_lattices_is_one() {
        let cube=|c:Vec3|(c-0.5,c+0.5);
        let row:Vec<_>=(0..100_000).map(|i|cube(Vec3::new(0.,3.*i as f32,0.))).collect();
        let solids: Vec<_> = row.iter().map(|&(lo, hi)| PathSolid {
            lo, hi, row: 0, shadow_bounds: Some((lo, hi)),
            contact_bounds: (lo, hi), rest_bounds: Some((lo, hi)),
        }).collect();
        assert_eq!(overlap_capacity(&row),1);
        assert_eq!(prove_plain_boundaries(&solids, solids.iter().map(|_| 0)), (true, 0));
        let lattice:Vec<_>=(0..30*30*30).map(|i|cube(2.*Vec3::new((i%30) as f32,(i/30%30) as f32,(i/900) as f32))).collect();
        assert_eq!(overlap_capacity(&lattice),1);
        // A 50x50x40 lattice puts 2,000 boxes on every axis: about 10^8 pair
        // tests, past the budget. The grid bound settles it without one.
        let lattice:Vec<_>=(0..100_000u32).map(|i|cube(3.*Vec3::new((i%50) as f32,(i/50%50) as f32,(i/2500) as f32))).collect();
        assert_eq!(overlap_bound(lattice.iter().copied(), false),(1,0));
        // Touching cubes share a cell; a large box meets every cell.
        assert_eq!(grid_capacity(&[cube(Vec3::ZERO),cube(Vec3::X)]),2);
        assert_eq!(grid_capacity(&[cube(Vec3::ZERO),cube(Vec3::X*3.),(Vec3::splat(-100.),Vec3::splat(100.))]),2);
        // Nested shells: every shell holds the centre.
        let shells:Vec<_>=(0..50).map(|i|(Vec3::splat(-1.-i as f32),Vec3::splat(1.+i as f32))).collect();
        assert_eq!(grid_capacity(&shells),50);
        // 12,000 coincident unit boxes pass the pair budget on every axis, so
        // admission takes the grid. A finite box at +-1e20 spans 2^64 cells
        // per axis; one with infinite or near-f32::MAX extents saturates the
        // same casts. Each counts as large, and the bound is the full overlap.
        let mut crowd:Vec<_>=(0..12_000).map(|_|cube(Vec3::ZERO)).collect();
        crowd.push((Vec3::splat(-1e20),Vec3::splat(1e20)));
        assert_eq!(overlap_capacity(&crowd),12_001);
        crowd.push((Vec3::new(f32::NEG_INFINITY,-f32::MAX,-1.),Vec3::new(f32::INFINITY,f32::MAX,1.)));
        crowd.push((Vec3::splat(-f32::MAX),Vec3::splat(f32::MAX)));
        assert_eq!(overlap_capacity(&crowd),12_003);
    }
    #[test]
    fn dielectric_storage_bounds_disjoint_nested_and_touching_solids() {
        let b=|lo:f32,hi:f32|(Vec3::new(lo,-1.,-1.),Vec3::new(hi,1.,1.));
        assert_eq!(overlap_capacity(&[]),0);
        assert_eq!(overlap_capacity(&[b(0.,1.),b(2.,3.),b(4.,5.)]),1);
        assert_eq!(overlap_capacity(&[b(0.,5.),b(1.,4.),b(2.,3.)]),3);
        assert_eq!(overlap_capacity(&[b(0.,1.),b(1.,2.)]),2);
        assert_eq!(overlap_capacity(&[b(-1.,-0.),b(0.,1.)]),2);
        assert_eq!(overlap_capacity(&[b(0.,1.),b(2.,3.),(Vec3::splat(f32::NEG_INFINITY),Vec3::splat(f32::INFINITY))]),2);
        // Choose a separating axis rather than summing mutually disjoint solids.
        let y=|lo:f32,hi:f32|(Vec3::new(-1.,lo,-1.),Vec3::new(1.,hi,1.));
        assert_eq!(overlap_capacity(&[y(0.,1.),y(2.,3.)]),1);
        // Empty boxes (degenerate transforms) bound nothing and never underflow.
        let empty=(Vec3::splat(f32::INFINITY),Vec3::splat(f32::NEG_INFINITY));
        assert_eq!(overlap_capacity(&[empty]),0);
        assert_eq!(overlap_capacity(&[empty,empty,b(0.,1.)]),1);
        assert_eq!(overlap_capacity(&[b(0.,5.),empty,b(1.,4.),empty]),2);
        // Every axis has two boxes overlapping, but no two boxes meet.
        let xy=|x:f32,y:f32|(Vec3::new(x,y,0.),Vec3::new(x+1.,y+1.,1.));
        assert_eq!(overlap_capacity(&[xy(0.,0.),xy(0.,2.),xy(2.,0.)]),1);
        assert_eq!(overlap_capacity(&[xy(0.,0.),xy(0.5,0.5),xy(2.,0.)]),2);
        // One open mesh and 10,000 boxes sharing one x interval, separated
        // along y: the bound is two and the sweep is linear, not quadratic.
        let n=10_000usize;
        let mut mixed:Vec<_>=(0..n).map(|i|y(3.*i as f32,3.*i as f32+1.)).collect();
        assert_eq!(overlap_bound(mixed.iter().copied(), false),(1,0));
        mixed.push(UNBOUNDED);
        let (bound,tests)=overlap_bound(mixed.iter().copied(), false);
        assert_eq!(bound,2);
        assert!(tests<=n as u64,"{tests} pair tests for {n} boxes");
        // Nested shells still meet every open shell: the bound is the depth.
        let shells:Vec<_>=(0..100).map(|i|(Vec3::splat(-1.-i as f32),Vec3::splat(1.+i as f32))).collect();
        assert_eq!(overlap_bound(shells.iter().copied(), false).0,100);
    }
    #[test]
    fn uniform_pages_bound_buffers_and_dynamic_offsets() -> anyhow::Result<()> {
        // 16 MiB of 256-byte records: 65536 records, whole tiles only.
        assert_eq!(uniform_page_tiles(256, 1, 1 << 40, SETTINGS_PAGE_BYTES)?, 65536);
        assert_eq!(uniform_page_tiles(256, 300, 1 << 40, SETTINGS_PAGE_BYTES)?, 218);
        assert_eq!(uniform_page_tiles(256, 300, 1 << 20, SETTINGS_PAGE_BYTES)?, 13);
        // Ninety thousand tiles of three hundred stages: every offset is valid.
        let per_page = uniform_page_tiles(256, 300, 1 << 32, SETTINGS_PAGE_BYTES)?;
        assert!(((per_page * 300 - 1) * 256) as u64 <= u64::from(u32::MAX));
        assert!(90_000usize.div_ceil(per_page) * per_page >= 90_000);
        // A tile larger than a page still gets a page of its own.
        assert_eq!(uniform_page_tiles(256, 100_000, 1 << 40, SETTINGS_PAGE_BYTES)?, 1);
        assert!(uniform_page_tiles(256, 300, 1 << 16, SETTINGS_PAGE_BYTES).is_err());
        assert!(uniform_page_tiles(256, 0, 1 << 40, SETTINGS_PAGE_BYTES).is_err());
        // Paging bounds each buffer, not the recording: those 90,000 tiles
        // would retain about 6.4 GiB of settings alone, so they refuse with a
        // capacity error before allocating. An ordinary recording (hundreds of
        // tiles of depth-64 stages) stays far inside a 24 GiB card's budget.
        let budget = (24u64 << 30) / 16;
        let refusal = format!("{:#}", recording_fits(90_000, 300, 256, budget).unwrap_err());
        assert!(refusal.contains("path recording exceeds"), "{refusal}");
        recording_fits(512, 640, 256, budget)?;
        assert!(recording_fits(u64::MAX, usize::MAX, 256, u64::MAX - 1).is_err());
        // The preflight before tile_chunks allocates counts leaf tiles, which
        // never exceed the chunks it emits: it refuses nothing the exact
        // check would accept. One path per tile gives one leaf per pixel.
        for (extent, tile, planes, batch, cold) in [([320, 180], [320, 50], 1, 16, true), ([320, 180], [320, 50], 4, 16, false),
            ([640, 360], [320, 1], 1, 1, true), ([640, 360], [1, 1], 1, 1, false), ([1920, 1080], [1920, 8], 1, 8, true)] {
            let (chunks, _, _) = tile_chunks(extent, tile, planes, batch, 8, cold, u64::MAX);
            assert!(leaf_tiles(extent, tile, planes, batch) <= chunks.len() as u64, "{extent:?} {tile:?}");
        }
        assert_eq!(leaf_tiles([1920, 1080], [1, 1], 1, 1), 1920 * 1080);
        assert!(recording_fits(leaf_tiles([7680, 4320], [1, 1], 1, 4), 300, 256, budget).is_err());
        Ok(())
    }
    #[test]
    fn interior_rows_follow_overlap_not_solid_count() {
        // (initial row, proven bound), split as occupancy() splits fixed solids.
        let rows=|bounds:&[(Vec3,Vec3)]| {
            let bounded:Vec<_>=bounds.iter().copied().filter(|&b|b!=UNBOUNDED).collect();
            let occupancy=Occupancy {
                solids:bounds.iter().map(|&(lo,hi)|PathSolid {lo,hi,row:0,contact_bounds:(lo,hi),shadow_bounds:None,rest_bounds:Some((lo,hi))}).collect(),
                overlap:overlap_capacity(bounds),
                bounded_overlap:overlap_capacity(&bounded),
                unbounded:(bounds.len()-bounded.len()) as u32,
            };
            (occupancy.interior_row(),occupancy.interior_bound())
        };
        // 100,000 separated instances on a 3D lattice: one interior at a time.
        let lattice:Vec<_>=(0..100_000u32).map(|i| {
            let p=Vec3::new((i%50) as f32,(i/50%50) as f32,(i/2500) as f32)*3.;
            (p,p+Vec3::ONE)
        }).collect();
        assert_eq!(rows(&lattice),(1,1));
        // Touching neighbours can both hold a shared face point.
        let touching:Vec<_>=(0..1000).map(|i|(Vec3::new(i as f32,0.,0.),Vec3::new(i as f32+1.,1.,1.))).collect();
        assert_eq!(rows(&touching),(2,2));
        // Nested shells keep a proven descriptor for every shell, however deep.
        let shells:Vec<_>=(0..300).map(|i|(Vec3::splat(-1.-i as f32),Vec3::splat(1.+i as f32))).collect();
        assert_eq!(rows(&shells[..33]),(33,33));
        assert_eq!(rows(&shells),(300,300));
        // Unbounded solids (open, deforming, compute-placed) can each hold any point.
        let mut open=lattice[..10].to_vec();
        open.extend([UNBOUNDED;3]);
        assert_eq!(rows(&open),(4,4));
        let allowance=UNBOUNDED_INTERIOR_ALLOWANCE as usize;
        assert_eq!(rows(&vec![UNBOUNDED;allowance]),(allowance as u32,allowance as u32));
        // Beyond the allowance the bound stays, but the row does not grow with
        // the scene: Neon Street's 127,500 open rain streaks inside 33 shells.
        let mut rain=vec![UNBOUNDED;127_500];
        assert_eq!(rows(&rain),(allowance as u32,127_500));
        rain.extend_from_slice(&shells[..33]);
        assert_eq!(rows(&rain),(33+allowance as u32,127_533));
        // A solid in no draw still keeps a valid row; no solid needs none.
        let empty=(Vec3::splat(f32::INFINITY),Vec3::splat(f32::NEG_INFINITY));
        assert_eq!(rows(&[empty]),(1,1));
        assert_eq!(rows(&[]),(0,0));
    }

}
