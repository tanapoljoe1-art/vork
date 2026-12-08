use super::*;
use glam::DVec2;
use vork_limits::host::{Array, Budget, Entry, Growth, Phase, Reservation};

pub(super) mod outline;
pub(super) mod overlay;

type SplitPoint = (f64, DVec3, Option<usize>);

struct OutlineCut<'a> {
    edge: (usize, usize),
    plan: usize,
    splits: Array<'a, SplitPoint>,
    inset_length: f64,
    shared: bool,
}

/// Give both half-edges the same cuts, even for non-transitive chains.
fn share_outline_cuts<'a>(
    cuts: &mut [OutlineCut<'a>],
    tolerance: impl Fn(usize) -> f64,
    budget: &'a Budget,
) -> Result<()> {
    for i in 0..cuts.len() {
        let own = &cuts[i];
        let (a, b) = own.edge;
        if a >= b || !own.shared {
            continue;
        }
        let Ok(j) = cuts.binary_search_by_key(&(b, a), |cut| cut.edge) else {
            continue;
        };
        let other = &cuts[j];
        let eps = tolerance(own.plan).max(tolerance(other.plan));
        let merged = merge_splits(
            &own.splits,
            &other.splits,
            own.plan < other.plan,
            own.inset_length,
            eps,
            budget,
        )?;
        cuts[j].splits = budget.array("bevel opposite splits", merged.len(), |k| {
            let (t, point, source) = merged[merged.len() - 1 - k];
            (1. - t, point, source)
        })?;
        cuts[i].splits = merged;
    }
    Ok(())
}

fn merge_splits<'a>(
    own: &[SplitPoint],
    opposing: &[SplitPoint],
    prefer_own: bool,
    length: f64,
    eps: f64,
    budget: &'a Budget,
) -> Result<Array<'a, SplitPoint>> {
    let count = own
        .len()
        .checked_add(opposing.len())
        .context("too many shared splits")?;
    let mut merged = budget.buffer::<SplitPoint>("bevel merged outline splits", count)?;
    let mut forward = own.iter().copied().peekable();
    let mut backward = opposing
        .iter()
        .rev()
        .map(|&(t, p, g)| (1. - t, p, g))
        .peekable();
    let mut last_preferred = false;
    while forward.peek().is_some() || backward.peek().is_some() {
        let take_own = forward
            .peek()
            .is_some_and(|a| backward.peek().is_none_or(|b| a.0 <= b.0));
        let split = if take_own {
            forward.next()
        } else {
            backward.next()
        }
        .unwrap();
        let preferred = take_own == prefer_own;
        if let Some(last) = merged.last_mut()
            && (split.0 - last.0) * length <= eps
        {
            if preferred && !last_preferred {
                *last = split;
                last_preferred = true;
            }
        } else {
            merged.push(split);
            last_preferred = preferred;
        }
    }
    Ok(merged)
}

#[cfg(test)]
mod split_tests {
    use super::*;

    #[test]
    fn unequal_faces_share_close_cuts_along_the_inset_segment() {
        let budget = Budget::new(usize::MAX);
        let half_edge = |edge, plan, positions: &[f64]| OutlineCut {
            edge,
            plan,
            inset_length: 0.25,
            shared: true,
            splits: budget
                .array("test splits", positions.len(), |i| {
                    let x = positions[i];
                    let t = if plan == 0 { x } else { 1. - x };
                    (t, DVec3::X * (0.25 * x), Some(i))
                })
                .unwrap(),
        };
        let mut cuts = [
            half_edge((0, 1), 0, &[0.25, 0.375, 0.5]),
            half_edge((1, 0), 1, &[0.75]),
        ];
        // The first three cuts form a chain at the larger face tolerance.
        share_outline_cuts(&mut cuts, |p| [0.001, 0.04][p], &budget).unwrap();
        let positions = |i: usize| cuts[i].splits.iter().map(|p| p.1.x).collect::<Vec<_>>();
        assert_eq!(positions(0), [0.0625, 0.125, 0.1875]);
        assert_eq!(positions(1), [0.1875, 0.125, 0.0625]);
    }
}

#[derive(Clone, Copy)]
struct Corner {
    p: DVec3,
    n: DVec3,
    uv: DVec2,
    /// The input render vertex whose values a generated corner copies.
    src: usize,
    /// The input triangle a source corner interpolates its values in.
    from: usize,
}

/// What made an output triangle, to locate a collision.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    /// The face that holds this input triangle.
    Face(usize),
    /// The strip along the edge between these input points.
    Strip(usize, usize),
    /// The cap at this input point.
    Cap(usize),
}

struct Builder<'a> {
    input: &'a Mesh,
    mesh: Mesh,
    /// The most vertices the output may hold.
    limit: u128,
    /// What made each triangle, and what makes the next.
    parts: Vec<Part>,
    part: Part,
}

impl Builder<'_> {
    fn plan_streams(&self, phase: &mut Phase, vertices: usize) -> Result<()> {
        phase.include(Growth::to(&self.parts, vertices / 3)?)?;
        phase.include(Growth::to(&self.mesh.positions, vertices)?)?;
        phase.include(Growth::to(&self.mesh.faces, vertices / 3)?)?;
        phase.include(Growth::to(&self.mesh.slots, vertices / 3)?)?;
        for channel in self.mesh.channels.values() {
            phase.include(Growth::to(&channel.values, vertices)?)?;
        }
        Ok(())
    }

    fn grow_streams<'a>(
        &mut self,
        vertices: usize,
        reservation: &mut Reservation<'a>,
        owner: &mut Reservation<'a>,
    ) -> Result<()> {
        fn grow<'a, T>(
            v: &mut Vec<T>,
            n: usize,
            reservation: &mut Reservation<'a>,
            owner: &mut Reservation<'a>,
        ) -> Result<()> {
            let growth = Growth::to(v, n)?;
            Ok(reservation.grow(v, growth, owner)?)
        }
        grow(&mut self.mesh.positions, vertices, reservation, owner)?;
        grow(&mut self.mesh.faces, vertices / 3, reservation, owner)?;
        grow(&mut self.mesh.slots, vertices / 3, reservation, owner)?;
        for channel in self.mesh.channels.values_mut() {
            grow(&mut channel.values, vertices, reservation, owner)?;
        }
        Ok(())
    }

    fn triangle(&mut self, corners: [Corner; 3], face: usize, generated: bool) -> Result<()> {
        let first = u32::try_from(self.mesh.positions.len())?;
        ensure!(
            first as u128 + 3 <= self.limit,
            "bevel exceeds mesh index limits; reduce segments"
        );
        for c in corners {
            let original = self.input.faces[c.from];
            let [a, b, d] = original
                .map(|idx| DVec3::from_array(self.input.positions[idx as usize].map(f64::from)));
            let n = (b - a).cross(d - a);
            let weights = [
                (b - c.p).cross(d - c.p).dot(n),
                (d - c.p).cross(a - c.p).dot(n),
                (a - c.p).cross(b - c.p).dot(n),
            ]
            .map(|w| w / n.length_squared());
            self.mesh.positions.push(c.p.as_vec3().to_array());
            for (name, ch) in self.mesh.channels.0.iter_mut() {
                let value = match (name.as_str(), generated) {
                    ("NORMAL", true) => [c.n.x as f32, c.n.y as f32, c.n.z as f32, 0.],
                    ("TEXCOORD_0", true) => [c.uv.x as f32, c.uv.y as f32, 0., 0.],
                    ("TANGENT", true) => [0.; 4],
                    (_, false) if self.input.channels.contains_key(name) => {
                        let source = self.input.channels.get(name).unwrap();
                        std::array::from_fn(|k| {
                            (0..3)
                                .map(|j| weights[j] * source.values[original[j] as usize][k] as f64)
                                .sum::<f64>() as f32
                        })
                    }
                    _ => self
                        .input
                        .channels
                        .get(name)
                        .map_or([0.; 4], |source| source.values[c.src]),
                };
                ch.values.push(value);
            }
        }
        self.mesh.faces.push([first, first + 1, first + 2]);
        self.mesh.slots.push(self.input.slots[face]);
        self.parts.push(self.part);
        Ok(())
    }
}

/// A polygon triangulation can clip ears of no width where outline vertices
/// are collinear, as along the T-vertices a boolean leaves on a straight
/// edge: a triangle `x, y, v` whose `v` lies on its long edge `x -> y` to
/// within `flat`. Each is replaced by splitting the neighbour across that
/// edge at `v`, taking first the ears whose neighbour reaches off the line,
/// so every step removes one. Positions are as packed, as the solid check
/// sees them.
fn mend(
    faces: &mut [[i32; 3]],
    at: impl Fn(i32) -> DVec3,
    flat: f64,
    budget: &Budget,
) -> Result<()> {
    let off = |x: DVec3, y: DVec3, w: DVec3| {
        let edge = y - x;
        edge.cross(w - x).length() > flat * edge.length()
    };
    // The long edge and the vertex on it, if the triangle has no width.
    let thin = |t: [i32; 3]| {
        let p = t.map(&at);
        let long = (0..3)
            .max_by(|&i, &j| {
                let length = |k: usize| (p[(k + 1) % 3] - p[k]).length_squared();
                length(i).total_cmp(&length(j))
            })
            .unwrap();
        let (x, y, v) = (long, (long + 1) % 3, (long + 2) % 3);
        (!off(p[x], p[y], p[v])).then_some((t[x], t[y], t[v]))
    };
    // Each split must leave fewer thin triangles than it removes, so the
    // repair ends.
    if !faces.iter().any(|&tri| thin(tri).is_some()) {
        return Ok(());
    }
    let count = faces
        .len()
        .checked_mul(3)
        .context("too many inset triangle edges")?;
    let mut edges = budget.buffer("bevel inset triangle repair", count)?;
    for _ in 0..faces.len() {
        edges.clear();
        for (s, n) in faces.iter().enumerate() {
            for k in 0..3 {
                edges.push(((n[k], n[(k + 1) % 3]), 3 * s + k));
            }
        }
        edges.sort_unstable();
        let Some((t, s, [x, y, v, w])) = faces.iter().enumerate().find_map(|(t, &tri)| {
            let (x, y, v) = thin(tri)?;
            let i = edges.partition_point(|e| e.0 <= (y, x)).checked_sub(1)?;
            let (endpoints, side) = edges[i];
            if endpoints != (y, x) {
                return None;
            }
            let s = side / 3;
            let w = faces[s][(side % 3 + 2) % 3];
            let before = 1 + thin(faces[s]).is_some() as usize;
            let after = [[y, v, w], [v, x, w]]
                .iter()
                .filter(|&&n| thin(n).is_some())
                .count();
            (after < before).then_some((t, s, [x, y, v, w]))
        }) else {
            return Ok(());
        };
        faces[t] = [y, v, w];
        faces[s] = [v, x, w];
    }
    Ok(())
}

fn triangulate_cell<'a>(
    rings: &[Vec<[f64; 2]>],
    budget: &'a Budget,
    location: impl FnOnce() -> String,
) -> Result<Array<'a, [i32; 3]>> {
    vork_manifold::triangulate(rings, budget).map_err(|e| {
        if e.is::<vork_limits::host::Error>() {
            return e;
        }
        anyhow::anyhow!(
            "bevel could not triangulate a cell of the face at {}: {e}; report the input",
            location()
        )
    })
}

#[test]
fn triangulating_a_cell_preserves_host_budget_errors() {
    let rings = [vec![[0., 0.], [1., 0.], [0., 1.]]];
    let budget = Budget::new(0);
    let error = triangulate_cell(&rings, &budget, || "origin".into()).unwrap_err();
    assert!(error.is::<vork_limits::host::Error>(), "{error:#}");
}

/// A length in millimetres for a refusal, to three significant digits.
fn millimetres(x: f64) -> String {
    let mm = x * 1e3;
    let digits = (2 - mm.abs().max(1e-12).log10().floor() as i32).max(0);
    format!("{mm:.*}", digits as usize)
}

/// A width in metres for a refusal, rounded down to three significant digits
/// so that a width below it is safe.
fn metres(x: f64) -> String {
    if !(x.is_finite() && x > 0.) {
        return "0".into();
    }
    let digits = (3 - x.log10().ceil() as i32).max(0);
    let scale = 10f64.powi(digits);
    format!("{:.*}", digits as usize, (x * scale).floor() / scale)
}

/// The most vertices a mesh can index. One below the u32 range: the largest
/// index is never emitted.
pub(crate) const INDEX_LIMIT: u128 = u32::MAX as u128;

/// What a bevel may emit: vertices the mesh can index, and host bytes, the
/// budget subdivision admits its phases against.
#[derive(Clone, Copy)]
pub(crate) struct Room<'a> {
    pub(crate) index: u128,
    pub(crate) host: &'a Budget,
}

pub fn run<'a>(
    mesh: &Mesh,
    operand: &GeometryOperand,
    width: f64,
    segments: u32,
    angle: f64,
    host: &'a Budget,
) -> Result<(Mesh, Reservation<'a>)> {
    vork_limits::check_bevel_segments(segments).map_err(anyhow::Error::msg)?;
    let room = Room {
        index: INDEX_LIMIT,
        host,
    };
    let built = within(mesh, operand, width, segments, angle, room, Stop::Build)?;
    match built {
        Bevelled::Built(output, charge) => Ok((output, charge)),
        Bevelled::Counted(_) => unreachable!("a build returns its mesh"),
    }
}

/// How far `within` goes: count the output's vertices, or build it.
pub(crate) enum Stop {
    #[cfg_attr(not(test), allow(dead_code))]
    Count,
    Build,
}

pub(crate) enum Bevelled<'a> {
    #[cfg_attr(not(test), allow(dead_code))]
    Counted(u128),
    Built(Mesh, Reservation<'a>),
}

pub(crate) fn within<'a>(
    mesh: &Mesh,
    operand: &GeometryOperand,
    width: f64,
    segments: u32,
    angle: f64,
    room: Room<'a>,
    stop: Stop,
) -> Result<Bevelled<'a>> {
    validate_settings(width, segments, angle)?;
    let budget = room.host;
    let mut owner = Phase::default().reserve(budget, "bevel operand")?;
    if mesh.faces.is_empty() || matches!(operand, GeometryOperand::Placed { .. }) {
        let mut phase = Phase::default();
        let positions = phase.array(mesh.positions.len())?;
        let faces = phase.array(mesh.faces.len())?;
        let ids = phase.array(mesh.vertex_ids.len())?;
        let slots = phase.array(mesh.slots.len())?;
        let mut channels =
            budget.buffer("placed bevel operand channel layouts", mesh.channels.len())?;
        for channel in mesh.channels.values() {
            channels.push(phase.array(channel.values.len())?);
        }
        let mut storage = phase.reserve(budget, "placed bevel operand")?;
        let positions = storage
            .fill(positions, |i| mesh.positions[i])?
            .retain(&mut owner);
        let faces = storage.fill(faces, |i| mesh.faces[i])?.retain(&mut owner);
        let vertex_ids = storage
            .fill(ids, |i| mesh.vertex_ids[i])?
            .retain(&mut owner);
        let slots = storage.fill(slots, |i| mesh.slots[i])?.retain(&mut owner);
        let mut values = budget.buffer("placed bevel channel descriptors", mesh.channels.len())?;
        for ((name, channel), entry) in mesh.channels.iter().zip(channels.drain()) {
            let rows = storage
                .fill(entry, |i| channel.values[i])?
                .retain(&mut owner);
            let bytes = budget.array("placed bevel channel name", name.len(), |i| {
                name.as_bytes()[i]
            })?;
            values.push((
                String::from_utf8(bytes.retain(&mut owner))?,
                Channel {
                    width: channel.width,
                    values: rows,
                },
            ));
        }
        let values = channels::Named(values.retain(&mut owner));
        drop(channels);
        let mut placed = Mesh {
            positions,
            vertex_ids,
            faces,
            slots,
            slot_count: mesh.slot_count,
            channels: values,
            missing: mesh.missing.copy_in(None, budget, &mut owner)?,
        };
        let offset = placed.place(operand)?;
        if placed.faces.is_empty() {
            placed.solid_in(budget)?;
            translate(&mut placed.positions, offset);
            return Ok(match stop {
                Stop::Count => Bevelled::Counted(0),
                Stop::Build => Bevelled::Built(placed, owner),
            });
        }
        return emit(&placed, offset, operand, width, segments, angle, room, stop);
    }
    emit(
        mesh,
        DVec3::ZERO,
        operand,
        width,
        segments,
        angle,
        room,
        stop,
    )
}

/// A point of the operand's frame, placed, for a message.
fn place(p: DVec3) -> String {
    format!("({:.6}, {:.6}, {:.6})", p.x, p.y, p.z)
}

/// Event counts bound the number of distinct diagnostic keys. A half-full
/// table keeps deduplication linear on average and its allocation explicit.
struct EventSet<'a, T> {
    slots: Array<'a, Option<T>>,
    len: usize,
}

impl<'a, T: Copy + Eq + std::hash::Hash> EventSet<'a, T> {
    fn new(budget: &'a Budget, phase: &'static str, count: usize) -> Result<Self> {
        let slots = count.checked_mul(2).ok_or(vork_limits::host::Error::Layout)?;
        Ok(Self { slots: budget.array(phase, slots, |_| None)?, len: 0 })
    }

    fn insert(&mut self, key: T) -> bool {
        use std::hash::{DefaultHasher, Hasher};
        let mut hash = DefaultHasher::new();
        key.hash(&mut hash);
        let mut index = hash.finish() as usize % self.slots.len();
        loop {
            match self.slots[index] {
                Some(existing) if existing == key => return false,
                None => {
                    self.slots[index] = Some(key);
                    self.len += 1;
                    return true;
                }
                _ => index = (index + 1) % self.slots.len(),
            }
        }
    }
}

fn validate_settings(width: f64, segments: u32, angle: f64) -> Result<()> {
    ensure!(
        width.is_finite() && width > 0.,
        "bevel width must be positive and finite"
    );
    ensure!(segments > 0, "bevel segments must be positive");
    ensure!(
        angle.is_finite() && (0. ..=std::f64::consts::PI).contains(&angle),
        "bevel angle must be in [0, pi] radians"
    );
    Ok(())
}

// Widths only decrease. Once an edge is rejected, every later search can
// resume immediately after the last full-width edge.
struct FullWidthWitness {
    remaining: std::ops::Range<usize>,
    endpoints: Option<(usize, usize)>,
}

impl FullWidthWitness {
    fn survives(
        &mut self,
        full: impl Fn(usize) -> bool,
        edge_at: impl Fn(usize) -> (usize, usize),
        selected: impl Fn(usize) -> bool,
    ) -> bool {
        if self.endpoints.is_none_or(|(a, b)| !full(a) || !full(b)) {
            self.endpoints = self.remaining.find_map(|i| {
                let (a, b) = edge_at(i);
                (a < b && full(a) && full(b) && selected(i)).then_some((a, b))
            });
        }
        self.endpoints.is_some()
    }
}

#[test]
fn successive_witness_replacements_visit_each_directed_edge_once() {
    for prefix in [16, 1024] {
        let count = prefix + 8;
        let visits = std::cell::Cell::new(0);
        let mut witness = FullWidthWitness { remaining: 0..count, endpoints: None };
        // Four selected edges and their reverse sides follow an unselected shell.
        for narrowed in (prefix..=count).step_by(2) {
            let survives = witness.survives(
                |v| v < prefix || v >= narrowed,
                |i| {
                    visits.set(visits.get() + 1);
                    (i, i ^ 1)
                },
                |i| i >= prefix,
            );
            assert_eq!(survives, narrowed < count);
        }
        assert_eq!(visits.get(), count);
    }
}

fn emit<'a>(
    mesh: &Mesh,
    offset: DVec3,
    operand: &GeometryOperand,
    width: f64,
    segments: u32,
    angle: f64,
    room: Room<'a>,
    stop: Stop,
) -> Result<Bevelled<'a>> {
    let budget = room.host;
    let entry_headroom = budget.available();
    let (points, tris) = connectivity::topology_in(mesh, budget)?;
    Mesh::import_topology(budget, &points, &tris)?;
    let side_count = tris.len().checked_mul(3).context("too many bevel sides")?;
    let mut edges = budget.array("bevel directed sides", side_count, |i| {
        let (f, k) = (i / 3, i % 3);
        ((tris[f][k], tris[f][(k + 1) % 3]), (f, k))
    })?;
    edges.sort_unstable();
    let opposite = |a, b| {
        edges[edges
            .binary_search_by_key(&(b, a), |e| e.0)
            .expect("validated solid has an opposite side")]
        .1
    };
    // Bevel works on faces, not on the triangles a boolean or an ear clipper
    // cut them into, nor the patches of slots, seams and painted values
    // inside them. A face is a maximal edge-connected region of triangles in
    // one plane. Membership is judged against the seed's plane, through its
    // anchor, with the packing error of each coordinate projected on the
    // normal (so it depends on the point's own coordinates per axis, not on
    // the part's extent) and the seed normal's own uncertainty, from the
    // packing error over its height; a candidate's normal must also agree
    // within both triangles' uncertainty.
    let step = |p: DVec3| p.abs() * f32::EPSILON as f64;
    let area = |f: usize| {
        let [a, b, c] = tris[f].map(|v| points[v]);
        (b - a).cross(c - a)
    };
    let tilt = |f: usize| {
        let [a, b, c] = tris[f].map(|v| points[v]);
        let perimeter = (b - a).length() + (c - b).length() + (a - c).length();
        let error = [a, b, c]
            .map(|p| step(p).length())
            .into_iter()
            .fold(0., f64::max);
        2. * error * perimeter / area(f).length().max(f64::MIN_POSITIVE)
    };
    let mut order = budget.array("bevel face order", tris.len(), |f| f)?;
    order.sort_unstable_by(|&a, &b| {
        area(b)
            .length_squared()
            .total_cmp(&area(a).length_squared())
            .then(a.cmp(&b))
    });
    let mut face = budget.array("bevel face labels", tris.len(), |_| usize::MAX)?;
    let mut normals = budget.array("bevel face normals", tris.len(), |_| DVec3::ZERO)?;
    let mut members = budget.buffer("bevel face members", tris.len())?;
    let mut region_count = 0;
    for &seed in &order {
        if face[seed] != usize::MAX {
            continue;
        }
        let r = region_count;
        region_count += 1;
        let n = area(seed).normalize();
        let anchor = points[tris[seed][0]];
        let seed_tilt = tilt(seed);
        let fits = |g: usize| {
            let normal = area(g).normalize_or_zero();
            normal.cross(n).length() <= seed_tilt + tilt(g)
                && normal.dot(n) > 0.
                && tris[g].iter().all(|&v| {
                    let p = points[v];
                    n.dot(p - anchor).abs()
                        <= 2. * n.abs().dot(step(p) + step(anchor))
                            + seed_tilt * (p - anchor).length()
                })
        };
        face[seed] = r;
        let start = members.len();
        let mut cursor = start;
        members.push(seed);
        while cursor < members.len() {
            let f = members[cursor];
            cursor += 1;
            normals[f] = n;
            for k in 0..3 {
                let (g, _) = opposite(tris[f][k], tris[f][(k + 1) % 3]);
                if face[g] == usize::MAX && fits(g) {
                    face[g] = r;
                    members.push(g);
                }
            }
        }
        members[start..].sort_unstable();
        // The face's plane: its triangles' areas weighted together.
        let normal = members[start..]
            .iter()
            .map(|&f| area(f))
            .sum::<DVec3>()
            .try_normalize()
            .unwrap_or(n);
        for &f in &members[start..] {
            normals[f] = normal;
        }
    }
    drop(order);
    let regions = || members.chunk_by(|a, b| face[*a] == face[*b]);
    let mut moved = budget.array("bevel inset corners", tris.len(), |f| {
        tris[f].map(|v| points[v])
    })?;
    let dihedral = |a: usize, b: usize| {
        normals[a]
            .cross(normals[b])
            .length()
            .atan2(normals[a].dot(normals[b]))
    };
    // Faces meet a vertex in one fan (the input is a validated solid). The
    // bevelled edges at the vertex cut the fan into sectors; every face corner
    // in a sector moves to one shared point, so faces that met at the vertex
    // still meet, bit for bit, whatever their planes. The point is where the
    // two offset lines meet: each runs inside the sector's end face, parallel
    // to that face's bevelled edge at the setback. In one plane this is the
    // mitre point; across a smooth fold (a cone, a revolve, a bored wall) it is
    // the point both setbacks reach along the fold, taken as the midpoint of
    // the closest points of the two lines. Every such point moves on a
    // straight line as the width grows.
    let bevelled = |f: usize, g: usize| {
        let turn = dihedral(f, g);
        turn > angle && turn > 1e-12
    };
    let at = |v: usize| place(points[v] + offset);
    let outside = |normal: DVec3, anchor: DVec3, p: DVec3| {
        let error = 2. * normal.abs().dot(step(anchor) + step(p))
            + f64::EPSILON * 16. * (p - anchor).length();
        normal.dot(p - anchor) > error
    };
    let mut support = budget.empty();
    let mut terminating = budget.array("bevel terminating vertices", points.len(), |_| false)?;
    for corners in edges.chunk_by(|a, b| a.0.0 == b.0.0) {
        let v = corners[0].0.0;
        let first = corners.iter().map(|edge| edge.1).min().unwrap();
        let mut fan = budget.buffer("bevel incident face fan", corners.len())?;
        fan.push(first);
        loop {
            let (f, k) = *fan.last().unwrap();
            let (g, l) = opposite(v, tris[f][(k + 1) % 3]);
            if g == first.0 {
                break;
            }
            fan.push((g, (l + 1) % 3));
        }
        ensure!(
            fan.len() == corners.len(),
            "bevel input has more than one face fan at {}; separate the touching shells",
            at(v)
        );
        let m = fan.len();
        // cut[i]: the edge from fan[i] to fan[i + 1] is bevelled.
        let cut = budget.array("bevel fan cuts", m, |i| {
            bevelled(fan[i].0, fan[(i + 1) % m].0)
        })?;
        // A lone selected edge tapers to its input vertex. The uncut fan
        // remains connected there, and all rows share this strip end.
        let mut cuts = (0..m).filter(|&i| cut[i]);
        let Some(first_cut) = cuts.next() else { continue };
        if cuts.next().is_none() {
            let (f, k) = fan[first_cut];
            let other = tris[f][(k + 1) % 3];
            ensure!(
                !terminating[other],
                "selected edge from {} to {} terminates at both ends; lower the angle to continue its bevel",
                at(other),
                at(v)
            );
            terminating[v] = true;
            continue;
        }
        let anchor = points[v];
        support.clear();
        let mut support_checked = false;
        let start = (0..m).find(|&i| cut[(i + m - 1) % m]).unwrap();
        let mut i = start;
        loop {
            let first_corner = i;
            while !cut[i] {
                i = (i + 1) % m;
            }
            let (fs, ks) = fan[first_corner];
            let (ft, kt) = fan[i];
            // The first face's bevelled edge enters v; the last face's leaves it.
            let da = (points[v] - points[tris[fs][(ks + 2) % 3]]).normalize();
            let db = (points[tris[ft][(kt + 1) % 3]] - points[v]).normalize();
            let pa = points[v] + normals[fs].cross(da) * width;
            let pb = points[v] + normals[ft].cross(db) * width;
            let cosine = da.dot(db);
            let denom = 1. - cosine * cosine;
            let mut point = if denom > 1e-14 {
                let r = pa - pb;
                let s = (cosine * db.dot(r) - da.dot(r)) / denom;
                let t = db.dot(r) + s * cosine;
                (pa + da * s + pb + db * t) / 2.
            } else {
                // Straight continuation: both setbacks are the same line.
                ensure!(
                    cosine > 0.,
                    "bevel corner at {} folds back on itself; a width of {width} cannot be set back from both of its edges; remove the spike or reduce width",
                    at(v)
                );
                (pa + pb) / 2.
            };
            // Skew offset lines can put their midpoint outside the local solid.
            // An incident plane supports the corner if every ray of its fan
            // lies in the inward half-space. Each outgoing edge occurs once.
            if !support_checked && fan.iter().any(|&(f, _)| outside(normals[f], anchor, point)) {
                for &(f, _) in &fan {
                    let normal = normals[f];
                    if !support.contains(&normal) && fan.iter().all(|&(g, k)| {
                        !outside(normal, anchor, points[tris[g][(k + 1) % 3]])
                    }) {
                        support.try_push("bevel corner support planes", normal)?;
                    }
                }
                support_checked = true;
            }
            if support.iter().any(|&normal| outside(normal, anchor, point)) {
                point = anchor + inside_support(point - anchor, &support);
                ensure!(
                    point != anchor,
                    "bevel input '{}' has an unsupported corner at {}: its setback crosses a supporting face plane and cannot continue inside it; omit the bevel or change the input geometry",
                    operand.name(),
                    at(v)
                );
            }
            for step in 0..=(i + m - first_corner) % m {
                let (f, c) = fan[(first_corner + step) % m];
                moved[f][c] = point;
            }
            i = (i + 1) % m;
            if i == start {
                break;
            }
        }
    }
    drop((support, terminating));
    let mut output_charge = Phase::default().reserve(budget, "bevel output")?;
    let defaults = [("NORMAL", 3), ("TEXCOORD_0", 2), ("TANGENT", 4)];
    let descriptors = || {
        mesh.channels
            .iter()
            .map(|(name, ch)| (name.as_str(), ch.width))
            .chain(
                defaults
                    .into_iter()
                    .filter(|(name, _)| !mesh.channels.contains_key(name)),
            )
    };
    let mut headers = budget.buffer("bevel channel descriptors", descriptors().count())?;
    for (name, width) in descriptors() {
        let bytes = budget.array("bevel channel name", name.len(), |i| name.as_bytes()[i])?;
        let name = String::from_utf8(bytes.retain(&mut output_charge))?;
        headers.push((
            name,
            Channel {
                width,
                values: Vec::new(),
            },
        ));
    }
    headers.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let channels = channels::Named(headers.retain(&mut output_charge));
    let mut out = Builder {
        input: mesh,
        mesh: Mesh {
            positions: vec![],
            vertex_ids: vec![],
            faces: vec![],
            slots: vec![],
            slot_count: mesh.slot_count,
            missing: mesh.missing.copy_in(
                (!mesh.channels.contains_key("TEXCOORD_0")).then_some(mesh.slots.as_slice()),
                budget,
                &mut output_charge,
            )?,
            channels,
        },
        limit: room.index,
        parts: vec![],
        part: Part::Face(0),
    };
    // Every face with a moved corner keeps what its source triangles still
    // cover: its inset outline is laid over them, and every cell of that
    // overlay lies in one source triangle and takes its values there.
    let moves = |region: &[usize]| {
        region
            .iter()
            .any(|&f| (0..3).any(|k| moved[f][k] != points[tris[f][k]]))
    };
    /// A moved face in its plane frame.
    struct Plan<'a> {
        region: usize,
        origin: DVec3,
        u: DVec3,
        v: DVec3,
        /// Points closer than this are one point when packed.
        eps: f64,
        /// The face's source points (indices into `points`, sorted), and
        /// its triangles over them.
        local: Vec<usize>,
        triangles: Vec<[usize; 3]>,
        /// The patch of each triangle, and the triangle each patch takes its
        /// values from.
        patch: Vec<usize>,
        representative: Vec<usize>,
        /// Outline rings: each corner's input point and the triangle and
        /// corner that start its outgoing edge.
        rings: Vec<Vec<(usize, usize, usize)>>,
        _storage: Reservation<'a>,
    }
    // Inside a face, a patch is a region of triangles with one slot whose
    // every channel is one affine function of position: values agree at the
    // shared corners, and one triangle's values, continued across the edge,
    // give the other's far corner. Its inner diagonals carry nothing, so the
    // overlay may drop them; every other source edge (a seam, a slot
    // boundary, a change of gradient) bounds cells.
    let flat_in = |origin: DVec3, u: DVec3, v: DVec3, p: DVec3| {
        DVec2::new((p - origin).dot(u), (p - origin).dot(v))
    };
    let same = |a: f32, b: f32| (a - b).abs() <= 8. * f32::EPSILON * a.abs().max(b.abs()).max(1.);
    let affine =
        |origin: DVec3, u: DVec3, v: DVec3, f: usize, k: usize, g: usize, l: usize| -> bool {
            if mesh.slots[f] != mesh.slots[g] {
                return false;
            }
            let q = tris[f].map(|p| flat_in(origin, u, v, points[p]));
            let far = flat_in(origin, u, v, points[tris[g][(l + 2) % 3]]);
            let whole = (q[1] - q[0]).perp_dot(q[2] - q[0]);
            if whole == 0. {
                return false;
            }
            let w = [
                (q[1] - far).perp_dot(q[2] - far) / whole,
                (q[2] - far).perp_dot(q[0] - far) / whole,
                (q[0] - far).perp_dot(q[1] - far) / whole,
            ];
            let reach = w.iter().map(|x| x.abs()).sum::<f64>();
            mesh.channels
                .iter()
                .filter(|(name, _)| name.as_str() != "TANGENT")
                .all(|(_, ch)| {
                    let value = |t: usize, c: usize| ch.values[mesh.faces[t][c] as usize];
                    (0..ch.width).all(|h| {
                        let ends = same(value(f, k)[h], value(g, (l + 1) % 3)[h])
                            && same(value(f, (k + 1) % 3)[h], value(g, l)[h]);
                        let predicted: f64 = (0..3).map(|c| w[c] * value(f, c)[h] as f64).sum();
                        let actual = value(g, (l + 2) % 3)[h] as f64;
                        let scale = (0..3)
                            .map(|c| (value(f, c)[h] as f64).abs())
                            .fold(actual.abs(), f64::max)
                            .max(1.);
                        ends && (predicted - actual).abs()
                            <= 8. * f32::EPSILON as f64 * scale * reach.max(1.)
                    })
                })
        };
    // Include the existing relative rounding allowance on every outline search.
    const OUTLINE_HORIZON: f64 = 1. + 1e-6;
    impl Plan<'_> {
        fn map_rings<'a, T>(
            &self,
            budget: &'a Budget,
            name: &'static str,
            mut f: impl FnMut(usize, usize, usize) -> T,
        ) -> Result<(Array<'a, Vec<T>>, Reservation<'a>)> {
            let mut storage = Phase::default().reserve(budget, name)?;
            let mut rings = budget.buffer(name, self.rings.len())?;
            for ring in &self.rings {
                let rows = budget.array(name, ring.len(), |i| {
                    let (v, fid, k) = ring[i];
                    f(v, fid, k)
                })?;
                rings.push(rows.retain(&mut storage));
            }
            Ok((rings, storage))
        }

        fn flat(&self, point: DVec3) -> DVec2 {
            let delta = point - self.origin;
            DVec2::new(delta.dot(self.u), delta.dot(self.v))
        }

        /// Keep a vertex's entire setback fan clear of the other feature.
        /// The distance bound still holds after either fan shrinks again.
        fn constraint(
            &self,
            event: outline::Event,
            points: &[DVec3],
            reach: &[f64],
        ) -> ([usize; 3], f64) {
            let corner = |r: usize, i: usize| {
                let ring = &self.rings[r];
                let (v, _, _) = ring[i % ring.len()];
                let o = self.flat(points[v]);
                (v, o)
            };
            let (r, i) = match event {
                outline::Event::Collapse(r, i) | outline::Event::Contact(_, _, r, i) => (r, i),
            };
            let (a, x) = corner(r, i);
            let (b, y) = corner(r, i + 1);
            let line = y - x;
            // Bound what the participating corners can consume even if another
            // constraint subsequently reduces just one of their setbacks.
            let (third, distance, travel) = match event {
                outline::Event::Collapse(..) => (a, line.length(), reach[a] + reach[b]),
                outline::Event::Contact(r, k, ..) => {
                    let (c, z) = corner(r, k);
                    let t = ((z - x).dot(line) / line.length_squared()).clamp(0., 1.);
                    (
                        c,
                        z.distance(x + line * t),
                        reach[c] + reach[a].max(reach[b]),
                    )
                }
            };
            let clearance = (2. * self.eps).min(distance / 2.);
            let scale = ((distance - clearance) / (travel * OUTLINE_HORIZON)).clamp(0., 1.);
            ([a, b, third], scale)
        }

        /// The local index of an input point of the face.
        fn at(&self, point: usize) -> Option<usize> {
            self.local.binary_search(&point).ok()
        }
    }
    let mut plans = budget.buffer("bevel face plans", regions().filter(|r| moves(r)).count())?;
    for (r, region) in regions().enumerate() {
        if !moves(region) {
            continue;
        }
        let n = normals[region[0]];
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        let origin = points[tris[region[0]][0]];
        let mut storage = Phase::default().reserve(budget, "bevel face plan")?;
        let sides = region
            .len()
            .checked_mul(3)
            .context("too many bevel sides")?;
        let mut local =
            budget.array("bevel face vertices", sides, |i| tris[region[i / 3]][i % 3])?;
        local.sort_unstable();
        local.dedup();
        let triangles = budget.array("bevel face triangles", region.len(), |i| {
            tris[region[i]].map(|p| local.binary_search(&p).unwrap())
        })?;
        let rim_edges = || {
            region
                .iter()
                .flat_map(|&f| (0..3).map(move |k| (f, k)))
                .filter_map(|(f, k)| {
                    let (a, b) = (tris[f][k], tris[f][(k + 1) % 3]);
                    (face[opposite(a, b).0] != r).then_some((a, b, f, k))
                })
        };
        let mut rim = budget.buffer("bevel face rim", rim_edges().count())?;
        rim.extend(rim_edges());
        rim.sort_unstable();
        if let Some(pair) = rim.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            anyhow::bail!(
                "the face at {} touches itself at that point; bevel cannot inset an outline that meets itself, so separate the two parts of the face there",
                at(pair[0].0)
            );
        }
        let mut visited = budget.array("bevel visited rim sides", rim.len(), |_| false)?;
        let mut rings = budget.buffer("bevel face rings", 0)?;
        for first in 0..rim.len() {
            if visited[first] {
                continue;
            }
            let mut ring = budget.buffer("bevel face ring", 0)?;
            let mut edge = first;
            loop {
                ensure!(!visited[edge], "bevel face boundary does not close");
                visited[edge] = true;
                let (a, b, f, k) = rim[edge];
                ring.try_push("bevel face ring", (a, f, k))?;
                edge = rim
                    .binary_search_by_key(&b, |side| side.0)
                    .ok()
                    .context("bevel face boundary does not close")?;
                if edge == first {
                    break;
                }
            }
            rings.try_push("bevel face rings", ring.retain(&mut storage))?;
        }
        drop((visited, rim));
        let extent = local
            .iter()
            .map(|&p| points[p])
            .chain(rings.iter().flatten().map(|&(_, f, k)| moved[f][k]))
            .fold(0f64, |m, p| m.max(p.abs().max_element()));
        // Union-find over the region's triangles; the compact patch
        // numbers go to their own vector, as writing them here would turn
        // the parent chains later triangles still follow into numbers.
        let mut parent = budget.array("bevel face patch parents", region.len(), |i| i)?;
        fn root(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for (i, &f) in region.iter().enumerate() {
            for k in 0..3 {
                let (g, l) = opposite(tris[f][k], tris[f][(k + 1) % 3]);
                if let Ok(j) = region.binary_search(&g)
                    && i < j
                    && affine(origin, u, v, f, k, g, l)
                {
                    let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
        let mut numbering =
            budget.array("bevel face patch numbers", region.len(), |_| usize::MAX)?;
        let mut representative = budget.buffer("bevel patch representatives", 0)?;
        let mut patch = budget.buffer("bevel face patch labels", region.len())?;
        for i in 0..region.len() {
            let top = root(&mut parent, i);
            if numbering[top] == usize::MAX {
                numbering[top] = representative.len();
                representative.try_push("bevel patch representatives", region[i])?;
            }
            let id = numbering[top];
            patch.push(id);
            // Values come from the patch's largest triangle.
            let best = representative[id];
            if area(region[i]).length_squared() > area(best).length_squared() {
                representative[id] = region[i];
            }
        }
        plans.push(Plan {
            region: r,
            origin,
            u,
            v,
            eps: 4. * f32::EPSILON as f64 * extent,
            local: local.retain(&mut storage),
            triangles: triangles.retain(&mut storage),
            patch: patch.retain(&mut storage),
            representative: representative.retain(&mut storage),
            rings: rings.retain(&mut storage),
            _storage: storage,
        });
    }
    // Preserve the original exclusive uniform limit if a local solution fails.
    let uniform_limit = |events: &mut [(f64, usize, outline::Event)],
                         detail: Option<String>|
     -> Result<anyhow::Error> {
        events.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
        });
        let limit = events[0].0;
        let key = |p: usize, r: usize, i: usize| plans[p].rings[r][i % plans[p].rings[r].len()].0;
        // Name what sets the limit first, then every other edge that
        // vanishes, shortest first, then every other corner that meets an
        // edge (the outline search lists those only at a face's first
        // event, and not where a corner is at the point an edge vanishes
        // to, as it does: that is the collapse). Each is
        // counted once; only the first three are written.
        let edge = |p: usize, r: usize, i: usize| {
            let (a, b) = (key(p, r, i), key(p, r, i + 1));
            (a.min(b), a.max(b))
        };
        let consumes = |(a, b): (usize, usize)| {
            let length = (points[b] - points[a]).length();
            format!(
                "consumes the {} mm edge from {} to {}",
                millimetres(length),
                at(a),
                at(b)
            )
        };
        let brings = |(c, a, b): (usize, usize, usize)| {
            format!(
                "brings the corner at {} against the edge from {} to {}",
                at(c),
                at(a),
                at(b)
            )
        };
        let (_, p0, first) = events[0];
        let collapses = events
            .iter()
            .filter(|e| matches!(e.2, outline::Event::Collapse(..)))
            .count();
        let mut collapsing = EventSet::new(budget, "bevel collapsing edges", collapses)?;
        let mut met = EventSet::new(budget, "bevel outline contacts", events.len() - collapses)?;
        let mut named = vec![match first {
            outline::Event::Collapse(r, i) => consumes(edge(p0, r, i)),
            outline::Event::Contact(r, k, s, i) => {
                brings((key(p0, r, k), key(p0, s, i), key(p0, s, i + 1)))
            }
        }];
        // The three shortest, the earliest event first among equal lengths.
        let mut shortest: Vec<(f64, (usize, usize))> = Vec::with_capacity(4);
        let mut contacts = vec![];
        for (n, &(_, p, event)) in events.iter().enumerate() {
            match event {
                outline::Event::Collapse(r, i) => {
                    let (a, b) = edge(p, r, i);
                    if collapsing.insert((a, b)) && n > 0 {
                        let length = (points[b] - points[a]).length();
                        let at = shortest.partition_point(|x| x.0 <= length);
                        if at < 2 {
                            shortest.insert(at, (length, (a, b)));
                            shortest.truncate(2);
                        }
                    }
                }
                outline::Event::Contact(r, k, s, i) => {
                    let feature = (key(p, r, k), key(p, s, i), key(p, s, i + 1));
                    if met.insert(feature) && n > 0 && contacts.len() < 2 {
                        contacts.push(feature);
                    }
                }
            }
        }
        named.extend(shortest.into_iter().map(|(_, e)| consumes(e)));
        named.extend(contacts.into_iter().map(brings));
        named.truncate(3);
        let more = match collapsing.len + met.len {
            0..=3 => String::new(),
            n => format!(", and {} more", n - 3),
        };
        // The limit is exclusive; the width offered is below it.
        let detail = detail.map_or_else(String::new, |s| format!("; {s}"));
        Ok(anyhow::anyhow!(
            "bevel width {width} {}{more}{detail}: face outlines stay valid only below the outline limit there, so use a width of at most {}",
            named.join(", "),
            metres(limit * (1. - 1e-5))
        ))
    };
    // Keep one width per input vertex so every incident face and strip
    // uses the same physical endpoint. Allocate only on a local reduction.
    let mut local_width: Option<Array<'_, f64>> = None;
    let mut events = budget.empty();
    let mut uniform_events: Option<Array<'_, (f64, usize, outline::Event)>> = None;
    let mut pending = budget.array("bevel pending outlines", plans.len(), |p| p)?;
    let mut scratch = None;
    let mut witness = FullWidthWitness { remaining: 0..edges.len(), endpoints: None };
    loop {
        events.clear();
        for &p in &pending {
            let plan = &plans[p];
            #[cfg(test)]
            if let Some(observe) = OBSERVE_SEARCH.get() {
                let right = plan.local.iter().map(|&v| points[v].x).fold(f64::NEG_INFINITY, f64::max);
                observe(p, right);
            }
            let (paths, _storage) =
                plan.map_rings(budget, "bevel outline paths", |key, f, k| {
                    let o = plan.flat(points[key]);
                    outline::Path {
                        o,
                        d: (plan.flat(moved[f][k]) - o) / width,
                    }
                })?;
            // The face's own triangles, over its corners numbered ring after
            // ring and then the points inside it.
            let mut number =
                budget.array("outline corner numbering", plan.local.len(), |_| usize::MAX)?;
            let mut corners = 0;
            for ring in &plan.rings {
                for &(key, _, _) in ring {
                    number[plan.at(key).unwrap()] = corners;
                    corners += 1;
                }
            }
            let mut inside = budget.buffer(
                "outline interior points",
                number.iter().filter(|&&n| n == usize::MAX).count(),
            )?;
            for (l, n) in number.iter_mut().enumerate() {
                if *n == usize::MAX {
                    *n = corners + inside.len();
                    inside.push(plan.flat(points[plan.local[l]]));
                }
            }
            let triangles = budget.array("outline face triangles", plan.triangles.len(), |i| {
                plan.triangles[i].map(|l| number[l])
            })?;
            // An event a hair past the width (rounding of a limit the width was
            // meant to meet exactly) counts: the outline would have no width there.
            let found = outline::admitted_events(
                &paths,
                Some((&inside, &triangles)),
                width * OUTLINE_HORIZON,
                budget,
            )
            .map_err(|e| {
                if e.is::<vork_limits::host::Error>() {
                    return e;
                }
                e.context(format!(
                    "bevel could not follow the outline of the face at {}; report the input",
                    at(plan.local[0])
                ))
            })?;
            for &(w, event) in found.iter() {
                events.try_push("bevel face outline events", (w, p, event))?;
            }
        }
        if events.is_empty() {
            break;
        }
        // A constraint is shared by the entire incident fan. Bound every
        // setback at a vertex by its radius about the original vertex.
        if scratch.is_none() {
            let mut reach = budget.array("bevel setback radii", points.len(), |_| 0_f64)?;
            for (f, positions) in moved.iter().enumerate() {
                for (k, position) in positions.iter().enumerate() {
                    let v = tris[f][k];
                    reach[v] = reach[v].max(position.distance(points[v]));
                }
            }
            scratch = Some((
                reach,
                budget.array("bevel local setback constraints", points.len(), |_| 1_f64)?,
                budget.empty(),
                budget.array("bevel queued outlines", plans.len(), |_| false)?,
            ));
        }
        let (reach, fraction, touched, queued) = scratch.as_mut().unwrap();
        for &(_, p, event) in &events {
            let (vertices, scale) = plans[p].constraint(event, &points, reach);
            for v in vertices {
                if scale < fraction[v] {
                    if fraction[v] == 1. {
                        touched.try_push("bevel constrained vertices", v)?;
                    }
                    fraction[v] = scale;
                }
            }
        }
        // A previously full edge survives until one of its endpoints is constrained.
        let full = |v: usize| {
            reach[v] > 0. && fraction[v] == 1. && local_width.as_ref().is_none_or(|w| w[v] == width)
        };
        let survives = witness.survives(full, |i| edges[i].0, |i| {
            let ((a, b), (f, _)) = edges[i];
            bevelled(f, opposite(a, b).0)
        });
        if touched.is_empty() || !survives {
            return Err(uniform_limit(
                uniform_events.as_deref_mut().unwrap_or(&mut events),
                None,
            )?);
        }
        if local_width.is_none() {
            uniform_events = Some(std::mem::replace(&mut events, budget.empty()));
            local_width = Some(budget.array("bevel local widths", points.len(), |_| width)?);
        }
        let widths = local_width.as_mut().unwrap();
        let mut changed = false;
        pending.clear();
        #[cfg(test)]
        let mut visits = 0;
        for &v in touched.iter() {
            let scale = std::mem::replace(&mut fraction[v], 1.);
            let smaller = widths[v] * scale;
            changed |= smaller < widths[v];
            widths[v] = smaller;
            reach[v] = 0.;
            let start = edges.partition_point(|&((a, _), _)| a < v);
            for &(_, (f, k)) in edges[start..].iter().take_while(|e| e.0.0 == v) {
                #[cfg(test)]
                { visits += 1; }
                let position = &mut moved[f][k];
                if *position == points[v] {
                    continue;
                }
                *position = points[v].lerp(*position, scale);
                reach[v] = reach[v].max(position.distance(points[v]));
                let p = plans.binary_search_by_key(&face[f], |plan| plan.region).unwrap();
                if !queued[p] {
                    pending.push(p);
                    queued[p] = true;
                }
            }
        }
        #[cfg(test)]
        if let Some(observe) = OBSERVE_REDUCTION.get() { observe(visits); }
        if !changed {
            return Err(uniform_limit(uniform_events.as_deref_mut().unwrap(), None)?);
        }
        touched.clear();
        pending.sort_unstable();
        for &p in &pending {
            queued[p] = false;
        }
    }
    drop((events, pending, scratch));
    // Splits of each outline edge where source edges cross it, by directed
    // edge: the parameter from its start, the point, and the input point
    // when a source vertex lies on it.
    // Each directed outline edge of a moved face: the face (its plan) and
    // its splits.
    let edge_count = plans
        .iter()
        .flat_map(|p| &p.rings)
        .try_fold(0usize, |n, r| n.checked_add(r.len()))
        .context("too many bevel outline edges")?;
    let mut cuts = budget.buffer("bevel outline cuts", edge_count)?;
    for (p, plan) in plans.iter().enumerate() {
        let source2 = budget.array("bevel planar source positions", plan.local.len(), |i| {
            plan.flat(points[plan.local[i]])
        })?;
        let (rings2, _storage) =
            plan.map_rings(budget, "bevel split ring positions", |key, f, k| {
                overlay::RingVertex {
                    at: plan.flat(moved[f][k]),
                    source: (moved[f][k] == points[key]).then(|| plan.at(key).unwrap()),
                }
            })?;
        let splits = overlay::splits(
            &source2,
            &plan.triangles,
            &plan.patch,
            &rings2,
            plan.eps,
            budget,
        )?;
        for (r, ring) in plan.rings.iter().enumerate() {
            for (i, &(a, f, k)) in ring.iter().enumerate() {
                let (b, g, l) = ring[(i + 1) % ring.len()];
                let (from, to) = (moved[f][k], moved[g][l]);
                let split =
                    budget.array("bevel outline cut positions", splits[r][i].len(), |j| {
                        let (t, split) = splits[r][i][j];
                        match split {
                            overlay::Split::Source(s) => {
                                (t, points[plan.local[s]], Some(plan.local[s]))
                            }
                            overlay::Split::Crossing => (t, from.lerp(to, t), None),
                        }
                    })?;
                cuts.push(OutlineCut {
                    edge: (a, b),
                    plan: p,
                    splits: split,
                    inset_length: from.distance(to),
                    shared: !bevelled(f, opposite(a, b).0),
                });
            }
        }
    }
    cuts.sort_unstable_by_key(|cut| cut.edge);
    share_outline_cuts(&mut cuts, |p| plans[p].eps, budget)?;
    let cut = |a, b| {
        cuts.binary_search_by_key(&(a, b), |cut| cut.edge)
            .ok()
            .map(|i| &cuts[i])
    };
    // The cells of every moved face, triangulated: for each face, its cell
    // corners and triangles over them, with the source triangle of each.
    let mut remeshed = budget.array("bevel remeshed regions", region_count, |_| false)?;
    // Cell corners and triangles of every moved face, in one buffer each;
    // triangles index the corners.
    let mut cell_corners = budget.empty();
    let mut cell_triangles = budget.empty();
    for plan in &plans {
        remeshed[plan.region] = true;
        let source2 = budget.array("bevel overlay source positions", plan.local.len(), |i| {
            plan.flat(points[plan.local[i]])
        })?;
        let mut ring_storage = Phase::default().reserve(budget, "bevel split ring storage")?;
        let mut rings2 = budget.buffer("bevel split rings", plan.rings.len())?;
        let mut rings3 = budget.buffer("bevel source split rings", plan.rings.len())?;
        for ring in &plan.rings {
            let mut ring2 = budget.empty();
            let mut ring3 = budget.empty();
            for (i, &(a, f, k)) in ring.iter().enumerate() {
                let (b, ..) = ring[(i + 1) % ring.len()];
                let p = moved[f][k];
                ring2.try_push(
                    "bevel split ring corners",
                    overlay::RingVertex {
                        at: plan.flat(p),
                        source: (p == points[a]).then(|| plan.at(a).unwrap()),
                    },
                )?;
                ring3.try_push("bevel split source corners", (p, mesh.faces[f][k] as usize))?;
                let boundary = cut(a, b).expect("planned face has an outline");
                for &(_, q, g) in &boundary.splits {
                    ring2.try_push(
                        "bevel split ring corners",
                        overlay::RingVertex {
                            at: plan.flat(q),
                            source: g.and_then(|g| plan.at(g)),
                        },
                    )?;
                    ring3.try_push("bevel split source corners", (q, mesh.faces[f][k] as usize))?;
                }
            }
            rings2.push(ring2.retain(&mut ring_storage));
            rings3.push(ring3);
        }
        let cells = overlay::cells(&source2, &plan.triangles, &plan.patch, &rings2, plan.eps, budget).map_err(|e| {
            if e.is::<vork_limits::host::Error>() { return e; }
            if let Some(events) = uniform_events.as_deref_mut() {
                let detail = format!("locally reduced setbacks at {} could not be overlaid: {e}", at(plan.local[0]));
                return uniform_limit(events, Some(detail)).unwrap_or_else(|error| error);
            }
            anyhow::anyhow!(
                "bevel could not lay the face at {} over its triangles: {e}; this is a bevel defect for this shape, not a width problem; report the input",
                at(plan.local[0])
            )
        })?;
        let corners = &mut cell_corners;
        let triangles = &mut cell_triangles;
        for cell in &cells {
            let first = corners.len();
            let mut flat_owner = Phase::default().reserve(budget, "bevel planar contours")?;
            let mut flat_rings = budget.buffer("bevel planar contours", cell.rings.len())?;
            for ring in &cell.rings {
                let mut flat_ring = budget.buffer("bevel planar contour", ring.len())?;
                for &vertex in ring {
                    let (p, src) = match vertex {
                        overlay::Vertex::Source(l) => {
                            let g = plan.local[l];
                            let t = plan.representative[cell.patch];
                            let corner = (0..3).find(|&c| tris[t][c] == g).unwrap_or(0);
                            (points[g], mesh.faces[t][corner] as usize)
                        }
                        overlay::Vertex::Ring(r, j) => rings3[r][j],
                    };
                    flat_ring.push(plan.flat(p).to_array());
                    corners.try_push("bevel overlay output corners", (p, src))?;
                }
                flat_rings.push(flat_ring.retain(&mut flat_owner));
            }
            let mut faces = triangulate_cell(&flat_rings, budget, || at(plan.local[0]))?;
            mend(
                &mut faces,
                |i| corners[first + i as usize].0.as_vec3().as_dvec3(),
                plan.eps,
                budget,
            )?;
            for &t in faces.iter() {
                let [a, b, c] = t.map(|i| plan.flat(corners[first + i as usize].0));
                let long = (b - a).length().max((c - b).length()).max((a - c).length());
                ensure!(
                    (b - a).perp_dot(c - a) >= -plan.eps * long,
                    "bevel turned a cell of the face at {} over; report the input",
                    at(plan.local[0])
                );
                let base = u32::try_from(first)?;
                let indices = t.map(|i| base.checked_add(i as u32));
                let [Some(a), Some(b), Some(c)] = indices else {
                    anyhow::bail!("bevel overlay exceeds mesh index limits")
                };
                triangles.try_push(
                    "bevel overlay output triangles",
                    ([a, b, c], plan.representative[cell.patch], plan.region),
                )?;
            }
        }
    }
    drop(uniform_events);
    // Each bevelled edge sweeps a profile at both ends, from the setback point
    // on one face to the setback point on the other. Profile `j` sits at
    // `ends[j]` and runs from `moved[f][(k + j) % 3]` to
    // `moved[g][(l + 1 - j) % 3]`. Its first row lies along the first face's
    // inset edge and its last along the second's, split where those faces'
    // overlays split them.
    struct Strip<'a> {
        ends: [usize; 2],
        /// The face that starts the edge and the corner it starts it at.
        first: (usize, usize),
        /// The face across the edge and its corner.
        second: (usize, usize),
        turn: f64,
        mixed: [bool; 2],
        tip: [bool; 2],
        /// Split points of the first and last rows, from end 0 to end 1,
        /// with their fractions along their rows.
        rows: [Array<'a, (f64, DVec3)>; 2],
        /// The fractions the rows between carry: both rows' splits, so
        /// every band is a ladder of short quads, never a long fan.
        middle: Array<'a, f64>,
    }
    let selected = || {
        edges.iter().filter_map(|&((a, b), (f, k))| {
            if a > b {
                return None;
            }
            let (g, l) = opposite(a, b);
            let turn = dihedral(f, g);
            (turn > angle && turn > 1e-12).then_some((a, b, f, k, g, l, turn))
        })
    };
    let mut strips = budget.buffer("bevel selected strips", selected().count())?;
    for (a, b, f, k, g, l, turn) in selected() {
        // A split's fraction along its row: the row runs between the two
        // setback points on its face, end 0 to end 1.
        let row = |x, y, from: DVec3, to: DVec3| -> Result<Array<'_, (f64, DVec3)>> {
            let line = to - from;
            let split = cut(x, y).map_or(&[][..], |c| &c.splits[..]);
            let mut row = budget.array("bevel strip row", split.len(), |i| {
                let p = split[i].1;
                (
                    (p - from).dot(line) / line.length_squared().max(f64::MIN_POSITIVE),
                    p,
                )
            })?;
            row.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
            Ok(row)
        };
        let rows = [
            row(a, b, moved[f][k], moved[f][(k + 1) % 3])?,
            row(b, a, moved[g][(l + 1) % 3], moved[g][l])?,
        ];
        // Splits closer along the rows than the packing precision are one.
        let length = (moved[f][(k + 1) % 3] - moved[f][k])
            .length()
            .max(f64::MIN_POSITIVE);
        let close = 4.
            * f32::EPSILON as f64
            * moved[f][k]
                .abs()
                .max_element()
                .max(moved[g][l].abs().max_element())
            / length;
        let mut middle = budget.buffer(
            "bevel strip interior fractions",
            rows[0]
                .len()
                .checked_add(rows[1].len())
                .context("too many bevel splits")?,
        )?;
        middle.extend(rows.iter().flatten().map(|&(t, _)| t));
        middle.sort_unstable_by(f64::total_cmp);
        middle.dedup_by(|x, y| *x - *y <= close);
        // A local width reduction can also collapse a strip end to a point.
        let tip = [0, 1].map(|j| moved[f][(k + j) % 3] == moved[g][(l + 1 - j) % 3]);
        ensure!(
            tip != [true; 2],
            "selected edge from {} to {} has no remaining bevel span at either end; reduce the width",
            at(a),
            at(b)
        );
        strips.push(Strip {
            ends: [a, b],
            first: (f, k),
            second: (g, l),
            turn,
            mixed: [false; 2],
            tip,
            rows,
            middle,
        });
    }
    let span = |strip: &Strip, j: usize| {
        let ((f, k), (g, l)) = (strip.first, strip.second);
        (moved[f][(k + j) % 3], moved[g][(l + 1 - j) % 3])
    };
    // Where a bevelled edge continues through a vertex into exactly one other
    // and both strips end on the same two setback points, they share one
    // profile there (the mean of the two) and close without a corner patch.
    let end_count = strips
        .len()
        .checked_mul(2)
        .context("too many bevel strip ends")?;
    let mut ends = budget.array("bevel strip ends", end_count, |end| {
        let (i, j) = (end / 2, end % 2);
        (strips[i].ends[j], i, j)
    })?;
    ends.sort_unstable();
    let groups = || ends.chunk_by(|a, b| a.0 == b.0);
    for group in groups() {
        let convex = |i: usize| {
            let strip = &strips[i];
            let [a, b] = strip.ends;
            normals[strip.first.0]
                .cross(normals[strip.second.0])
                .dot(points[b] - points[a])
                > 0.
        };
        if group
            .iter()
            .any(|&(_, i, _)| convex(i) != convex(group[0].1))
        {
            for &(_, i, j) in group {
                strips[i].mixed[j] = true;
            }
        }
    }
    let shared_pair = |ends: &[(usize, usize, usize)]| {
        let &[(_, i, j), (_, x, y)] = ends else {
            return None;
        };
        let (p0, pn) = span(&strips[i], j);
        let (q0, qn) = span(&strips[x], y);
        let reversed = q0 == pn && qn == p0;
        (reversed || (q0 == p0 && qn == pn)).then_some(((i, j), (x, y), reversed))
    };
    let mut shared = budget.buffer(
        "bevel shared ends",
        groups().filter_map(shared_pair).count(),
    )?;
    shared.extend(groups().filter_map(shared_pair));
    // A point of the profile of `strip` at end `j`, sample `s` of `of`: an
    // arc of radius `radius` about the edge from one setback point to the
    // other, drifting along the edge where the two points differ along it.
    let setback = |strip: &Strip, j: usize| {
        if strip.tip[j] {
            0.
        } else {
            local_width.as_ref().map_or(width, |w| w[strip.ends[j]])
        }
    };
    let profile = |strip: &Strip, j: usize, s: u32, of: u32| {
        let ((f, _), (g, _)) = (strip.first, strip.second);
        let [a, b] = strip.ends;
        let axis = (points[b] - points[a]).normalize();
        let (u, v) = span(strip, j);
        let vertex = points[strip.ends[j]];
        let (du, dv) = (axis.dot(u - vertex), axis.dot(v - vertex));
        // On a single-turn fan, trim the tangent intersection to the axial
        // interval of the two ends. Equal axial setbacks give a plane circle.
        let along = if strip.mixed[j] {
            0.
        } else {
            0_f64.clamp(du.min(dv), du.max(dv))
        };
        let control = vertex + axis * along;
        let (from, to) = (u - control, v - control);
        let t = s as f64 / of as f64;
        // A circular cross section has its tangent intersection on the
        // input edge. Its conic coordinates also interpolate both achieved
        // setbacks when a sector across an unselected fold is oblique.
        let half = strip.turn * 0.5;
        let denom = half.sin().powi(2);
        let weight = |t: f64| (half * t).sin().powi(2) / denom;
        let slope = |t: f64| half * (strip.turn * t).sin() / denom;
        let offset = from * weight(1. - t) + to * weight(t);
        let tangent = to * slope(t) - from * slope(1. - t);
        let (p, n) = if s == 0 {
            (u, normals[f])
        } else if s == of {
            (v, normals[g])
        } else {
            (control + offset, tangent.cross(axis).normalize_or_zero())
        };
        (p, n, tangent)
    };
    // A corner that is not shared is capped. When all its end profiles lie on
    // one tangent sphere, the cap is a spherical join sampled as finely as
    // the strips; otherwise it is ruled, one layer. Whether they share a
    // sphere is a property of the shape, not of the sampling, so it is
    // decided on a fixed number of samples per profile, and every count
    // below is exact for any segment count.
    const SAMPLES: u32 = 8;
    let cap_count = groups().filter(|e| e.len() > 1).count() - shared.len();
    let mut corners = budget.buffer("bevel cap classifications", cap_count)?;
    for e in groups().filter(|e| e.len() > 1 && shared_pair(e).is_none()) {
        let v = e[0].0;
        let sample_count = e
            .len()
            .checked_mul(SAMPLES as usize + 1)
            .context("too many bevel cap samples")?;
        let samples = budget.array("bevel cap classification samples", sample_count, |sample| {
            let (end, step) = (
                sample / (SAMPLES as usize + 1),
                sample % (SAMPLES as usize + 1),
            );
            let (_, i, j) = e[end];
            let (p, n, _) = profile(&strips[i], j, step as u32, SAMPLES);
            (p, n)
        })?;
        let count = samples.len() as f64;
        let center = samples.iter().map(|(p, _)| *p).sum::<DVec3>() / count;
        let mean_n = samples.iter().map(|(_, n)| *n).sum::<DVec3>() / count;
        let r = samples
            .iter()
            .map(|(p, n)| (*p - center).dot(*n - mean_n))
            .sum::<f64>()
            / samples
                .iter()
                .map(|(_, n)| (*n - mean_n).length_squared())
                .sum::<f64>();
        let sphere = center - mean_n * r;
        let corner_width = local_width.as_ref().map_or(width, |w| w[v]);
        let spherical = r.is_finite()
            && samples
                .iter()
                .all(|(p, n)| (*p - sphere - *n * r).length() < corner_width * 1e-6);
        corners.push((v, e.len() as u128, spherical.then_some((sphere, r))));
    }
    drop(ends);
    // Every vertex the output holds, from counts alone: three per face
    // triangle; six per segment of a strip, and three more for each split
    // of its first and last rows; at a capped corner, one arc per segment of
    // each strip ending there, with three vertices in the first layer and six
    // in each further one. A shared corner emits nothing. Construction emits
    // exactly this many, so a bevel refuses here, before any of its output is
    // allocated, exactly when its output would not fit.
    let unmoved = face.iter().filter(|&&r| !remeshed[r]).count();
    let held = 3 * (unmoved + cell_triangles.len()) as u128;
    // A strip's band between rows of p and q points holds p + q - 2
    // triangles: its first and last rows carry their faces' splits, the rows
    // between carry both.
    let ladders = |segments: u32| -> u128 {
        let s = segments as u128;
        strips
            .iter()
            .map(|strip| {
                let (k0, k1, k) = (
                    strip.rows[0].len() as u128,
                    strip.rows[1].len() as u128,
                    strip.middle.len() as u128,
                );
                3 * (k0 + k1 + 2 + 2 * (k + 1) * (s - 1)
                    - s * strip.tip.iter().filter(|&&t| t).count() as u128)
            })
            .sum()
    };
    let emitted = |segments: u32| -> u128 {
        let s = segments as u128;
        let caps: u128 = corners
            .iter()
            .map(|&(_, arcs, sphere)| {
                let layers = if sphere.is_some() && segments > 1 {
                    s.div_ceil(2)
                } else {
                    1
                };
                arcs * s * (6 * layers - 3)
            })
            .sum();
        held + ladders(segments) + caps
    };
    if let Stop::Count = stop {
        return Ok(Bevelled::Counted(emitted(segments)));
    }
    let available = budget.available();
    type CapArc = (Corner, Corner, usize);
    let plan = |segments: u32| -> Result<(Phase, Entry<(DVec3, DVec3)>, Entry<Vec<CapArc>>)> {
        let vertices = usize::try_from(emitted(segments))?;
        let samples = (segments as usize)
            .checked_add(1)
            .context("too many bevel samples")?;
        let count = strips
            .len()
            .checked_mul(2)
            .and_then(|ends| ends.checked_mul(samples))
            .context("too many bevel samples")?;
        let mut phase = Phase::default();
        let profiles = phase.array(count)?;
        let caps = phase.array(points.len())?;
        out.plan_streams(&mut phase, vertices)?;
        for &(_, arcs, _) in &corners {
            phase.include(Growth::to(
                &Vec::<CapArc>::new(),
                usize::try_from(arcs * u128::from(segments))?,
            )?)?;
        }
        Ok((phase, profiles, caps))
    };
    // A closed triangulated boundary has E=3F/2. Setbacks, strips and
    // caps preserve its Euler characteristic, including cavities and separate
    // shells, so the welded output point count follows from the face count.
    // The contact phase holds both indexed topology and validation streams.
    let validation = |segments| -> Result<usize> {
        let vertices = usize::try_from(emitted(segments))?;
        let faces = vertices / 3;
        let output_points =
            usize::try_from(points.len() as i128 + (faces as i128 - tris.len() as i128) / 2)?;
        let mut phase = Phase::default();
        out.plan_streams(&mut phase, vertices)?;
        connectivity::destinations(&mut phase, points.len(), tris.len())?;
        if offset != DVec3::ZERO {
            phase.array::<[f32; 3]>(vertices)?;
        }
        connectivity::destinations(&mut phase, output_points, faces)?;
        Mesh::validation_streams(&mut phase, output_points, faces)?;
        vork_manifold::plan_packed_contact(&mut phase, faces)?;
        phase
            .bytes()
            .checked_add(output_charge.bytes())
            .context("bevel validation layout overflow")
    };
    let fits = |s| {
        emitted(s) <= room.index
            && plan(s).is_ok_and(|(phase, _, _)| phase.bytes() <= available)
            && validation(s).is_ok_and(|required| required <= entry_headroom)
    };
    if !fits(segments) {
        // Each surviving strip and cap grows monotonically with segments.
        let (mut fits_count, mut over) = (0, segments);
        while over - fits_count > 1 {
            let mid = fits_count + (over - fits_count) / 2;
            if fits(mid) {
                fits_count = mid;
            } else {
                over = mid;
            }
        }
        let most = if fits_count == 0 {
            "the input is too large to bevel".to_string()
        } else {
            format!("use at most {fits_count} segments")
        };
        if emitted(segments) > room.index {
            anyhow::bail!(
                "bevel of {} edges at {segments} segments needs {} vertices, past the mesh index limit of {}; {most}",
                strips.len(),
                emitted(segments),
                room.index
            );
        }
        let (phase, _, _) = plan(segments)?;
        if phase.bytes() <= available {
            anyhow::bail!(
                "bevel of {} at {segments} segments needs {} bytes of host memory for output validation with {entry_headroom} available; {most}",
                operand.name(),
                validation(segments)?
            );
        }
        anyhow::bail!(
            "bevel of {} at {segments} segments needs {} new bytes of host memory for profiles, caps and output streams with {available} available; {most}",
            operand.name(),
            phase.bytes()
        );
    }
    let (phase, entries, cap_headers) = plan(segments)?;
    #[cfg(all(test, target_os = "linux", target_env = "gnu"))]
    super::bevel_count_tests::observe_emission(Some(phase.bytes()));
    let mut reservation = phase.reserve(budget, "bevel emission")?;
    let mut cap_charge = Phase::default().reserve(budget, "bevel caps")?;
    let mut caps = reservation.fill(cap_headers, |_| Vec::new())?;
    let vertices = usize::try_from(emitted(segments))?;
    macro_rules! grow {
        ($values:expr, $capacity:expr, $owner:expr) => {{
            let growth = Growth::to(&$values, $capacity)?;
            reservation.grow(&mut $values, growth, &mut $owner)?;
        }};
    }
    let mut parts_charge = Phase::default().reserve(budget, "bevel triangle sources")?;
    grow!(out.parts, vertices / 3, parts_charge);
    out.grow_streams(vertices, &mut reservation, &mut output_charge)?;
    for &(v, arcs, _) in &corners {
        grow!(
            caps[v],
            usize::try_from(arcs * u128::from(segments))?,
            cap_charge
        );
    }
    let samples = segments as usize + 1;
    let mut profiles = reservation.fill(entries, |index| {
        let end = index / samples;
        let (p, _, tangent) = profile(
            &strips[end / 2],
            end % 2,
            (index % samples) as u32,
            segments,
        );
        (p, tangent)
    })?;
    #[cfg(all(test, target_os = "linux", target_env = "gnu"))]
    super::bevel_count_tests::observe_emission(None);
    for &(t, from, _) in &cell_triangles {
        let n = normals[from];
        {
            out.part = Part::Face(from);
            out.triangle(
                t.map(|i| {
                    let (p, src) = cell_corners[i as usize];
                    Corner {
                        p,
                        n,
                        uv: DVec2::ZERO,
                        src,
                        from,
                    }
                }),
                from,
                false,
            )?;
        }
    }
    drop(cell_corners);
    drop(cell_triangles);
    for (i, t) in moved.iter().enumerate() {
        if remeshed[face[i]] {
            continue;
        }
        out.part = Part::Face(i);
        out.triangle(
            std::array::from_fn(|k| Corner {
                p: t[k],
                n: normals[i],
                uv: DVec2::ZERO,
                src: mesh.faces[i][k] as usize,
                from: i,
            }),
            i,
            false,
        )?;
    }

    drop(plans);

    let profile_offset = |strip: usize, end: usize| (2 * strip + end) * samples;
    for &((i, j), (x, y), reversed) in &shared {
        let n = segments as usize;
        for s in 0..=n {
            let t = if reversed { n - s } else { s };
            let p = profiles[profile_offset(i, j) + s];
            let q = profiles[profile_offset(x, y) + t];
            let position = if s == 0 || s == n {
                p.0
            } else {
                (p.0 + q.0) / 2.
            };
            let direction = if reversed { -1. } else { 1. };
            let tangent = (p.1 + direction * q.1) / 2.;
            profiles[profile_offset(i, j) + s] = (position, tangent);
            profiles[profile_offset(x, y) + t] = (position, direction * tangent);
        }
    }
    // A shared corner's two strips end on one profile and close without a
    // cap; every other corner keeps every arc of the strips ending there.
    for (i, strip) in strips.iter().enumerate() {
        let &Strip {
            ends: [a, b],
            first: (f, k),
            second: (g, _),
            turn,
            ref rows,
            ref middle,
            ..
        } = strip;
        let axis = (points[b] - points[a]).normalize();
        let setback = [0, 1].map(|j| setback(strip, j));
        let arc = |j: usize, s: u32| {
            let t = s as f64 / segments as f64;
            let (p, tangent) = profiles[profile_offset(i, j) + s as usize];
            let n = if s == 0 {
                normals[f]
            } else if s == segments {
                normals[g]
            } else {
                tangent.cross(axis).normalize_or_zero()
            };
            let radius = setback[j] / (turn / 2.).tan();
            Corner {
                p,
                n,
                uv: DVec2::new((p - points[a]).dot(axis), t * turn * radius),
                src: mesh.faces[f][(k + j) % 3] as usize,
                from: f,
            }
        };
        // Row `s` from end 0 to end 1, with its splits, each at its fraction
        // of the row.
        let row = |s: u32| {
            let mut ends = [arc(0, s), arc(1, s)];
            let ruling = ends[1].p - ends[0].p;
            let row_normals = [0, 1].map(|j| {
                let end = if strip.tip[j] { 1 - j } else { j };
                let sample = |step: u32| profiles[profile_offset(i, end) + step as usize];
                // At the open boundary of a tapered ribbon only one band
                // supports the corner. Take its chord at that endpoint.
                let tangent = if setback[0] != setback[1] && (s == 0 || s == segments) {
                    sample((s + 1).min(segments)).0 - sample(s.saturating_sub(1)).0
                } else {
                    sample(s).1
                };
                tangent.cross(ruling)
            });
            for (corner, n) in ends.iter_mut().zip(row_normals) {
                corner.n = n.try_normalize().unwrap_or(corner.n);
            }
            let [start, end] = ends;
            let origin = points[a];
            let boundary = if s == 0 {
                Some(&rows[0])
            } else if s == segments {
                Some(&rows[1])
            } else {
                None
            };
            let count = boundary.map_or(middle.len(), |splits| splits.len());
            let inner = (0..count).map(move |index| {
                let (t, p) = match boundary {
                    Some(splits) => splits[index],
                    None => (middle[index], start.p.lerp(end.p, middle[index])),
                };
                Corner {
                    p,
                    n: row_normals[0]
                        .lerp(row_normals[1], t)
                        .try_normalize()
                        .unwrap_or(start.n),
                    uv: DVec2::new(
                        (p - origin).dot(axis),
                        start.uv.y + t * (end.uv.y - start.uv.y),
                    ),
                    ..if t < 0.5 { start } else { end }
                }
            });
            std::iter::once(start)
                .chain(inner)
                .chain(std::iter::once(end))
        };
        out.part = Part::Strip(a, b);
        let (cap_a, cap_b) = (caps[a].capacity() != 0, caps[b].capacity() != 0);
        for s in 0..segments {
            let (mut lower, mut upper) = (row(s).peekable(), row(s + 1).peekable());
            // Zip the two rows by the shorter new diagonal, so a long edge
            // only ever joins points far apart and every point near a split
            // shares its short edges: packing moves a split off its row by
            // part of a step, which a long diagonal from a point beside it
            // would cross. A plain quad gives (b0, a0, a1) then (b0, a1, b1)
            // when its diagonals tie.
            let mut bottom = lower.next().unwrap();
            let mut top = upper.next().unwrap();
            while lower.peek().is_some() || upper.peek().is_some() {
                let bottom_distance = lower
                    .peek()
                    .map_or(f64::INFINITY, |next| (next.p - top.p).length_squared());
                let top_distance = upper
                    .peek()
                    .map_or(f64::INFINITY, |next| (next.p - bottom.p).length_squared());
                // On a twisted band, the shorter diagonal can cut through
                // the tangent planes of its four profile samples. Prefer
                // the triangulation consistent with all four normals.
                let forward = |a: Corner, b: Corner, c: Corner| {
                    let plane = (b.p - a.p).cross(c.p - a.p);
                    [a.n, b.n, c.n].into_iter().all(|n| plane.dot(n) >= 0.)
                };
                let lower_first = match (lower.peek(), upper.peek()) {
                    (Some(&c), Some(&d)) => {
                        let lower_ok = forward(c, bottom, top) && forward(c, top, d);
                        let upper_ok = forward(bottom, top, d) && forward(c, bottom, d);
                        if lower_ok == upper_ok {
                            bottom_distance <= top_distance
                        } else {
                            lower_ok
                        }
                    }
                    (Some(_), None) => true,
                    _ => false,
                };
                if lower_first {
                    let next = lower.next().unwrap();
                    if !(strip.tip[0] && bottom.p == top.p) && !(strip.tip[1] && next.p == top.p) {
                        out.triangle([next, bottom, top], f.min(g), true)?;
                    }
                    bottom = next;
                } else {
                    let next = upper.next().unwrap();
                    if !(strip.tip[1] && bottom.p == next.p) && !(strip.tip[0] && bottom.p == top.p)
                    {
                        out.triangle([bottom, top, next], f.min(g), true)?;
                    }
                    top = next;
                }
            }
            // The spherical cap is parameterised by its own radial normal.
            // Its shared boundary position is also the strip's, while a
            // taper gives the strip a different tangent plane.
            let [a0, b0, a1, b1] = [arc(0, s), arc(1, s), arc(0, s + 1), arc(1, s + 1)];
            if cap_a {
                caps[a].push((a1, a0, f.min(g)));
            }
            if cap_b {
                caps[b].push((b0, b1, f.min(g)));
            }
        }
    }
    drop(profiles);
    // The arcs at a capped corner form a ring with opposite winding from the
    // strip boundary.
    for &(v, _, sphere) in &corners {
        let mut arcs = cap_charge.take_vec(std::mem::take(&mut caps[v]))?;
        let count = arcs.len() as f64;
        let center = arcs.iter().map(|(a, _, _)| a.p).sum::<DVec3>() / count;
        let normal = arcs
            .iter()
            .map(|(a, b, _)| (a.p - center).cross(b.p - center))
            .sum::<DVec3>()
            .try_normalize()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "bevel width {width} collapses the corner at {}: its strips end on one point; reduce width",
                    at(v)
                )
            })?;
        let u = normal.any_orthonormal_vector();
        let w = normal.cross(u);
        let chart = |mut c: Corner| {
            c.uv = DVec2::new((c.p - center).dot(u), (c.p - center).dot(w));
            c
        };
        let f = arcs.iter().map(|(_, _, f)| *f).min().unwrap();
        // A spherical join is sampled as finely as its strips; a mixed
        // convex/concave corner uses the ruled cap bounded by its arcs.
        let ruled = sphere.is_none();
        let sphere = sphere.filter(|_| segments > 1);
        let layers = if sphere.is_some() {
            segments.div_ceil(2)
        } else {
            1
        };
        out.part = Part::Cap(v);
        for (a, b, _) in arcs.drain() {
            let cap = |c: Corner, j: u32| {
                if j == layers {
                    return chart(c);
                }
                let t = j as f64 / layers as f64;
                let n = normal.lerp(c.n, t).normalize();
                let p = sphere.map_or(center, |(sphere, r)| sphere + n * r);
                chart(Corner {
                    p,
                    n,
                    src: c.src,
                    from: c.from,
                    uv: DVec2::ZERO,
                })
            };
            for j in 0..layers {
                let [a0, b0, a1, b1] = [cap(a, j), cap(b, j), cap(a, j + 1), cap(b, j + 1)];
                let mut fan = [a1, b1, a0];
                if ruled {
                    // Each ruled facet has its own tangent plane. Adjacent strip
                    // normals describe the cylinder, even where it folds away
                    // from this facet at a sharp join.
                    let n = (b1.p - a1.p).cross(a0.p - a1.p).normalize();
                    for c in &mut fan {
                        c.n = n;
                    }
                }
                out.triangle(fan, f, true)?;
                if j > 0 {
                    out.triangle([b1, b0, a0], f, true)?;
                }
            }
        }
    }
    drop((
        caps,
        cap_charge,
        strips,
        corners,
        shared,
        remeshed,
        members,
        face,
        normals,
        moved,
        edges,
        cuts,
        local_width,
    ));
    // Construction closes the result by shared points; what can still fail
    // is the shape: a strip, cap or face running into another surface. The
    // output is placed and packed, then validated once; a refusal names the
    // parts that meet. Where the placed result fails and the same result at
    // the operand's own origin does not, packing at the placement is the
    // cause, and that is said instead.
    let mut local = (offset != DVec3::ZERO)
        .then(|| {
            budget.array("bevel local positions", out.mesh.positions.len(), |i| {
                out.mesh.positions[i]
            })
        })
        .transpose()?;
    translate(&mut out.mesh.positions, offset);
    if let Err(error) = out.mesh.validate_in(budget) {
        let Some(invalid) = error.downcast_ref::<vork_manifold::Invalid>() else {
            return Err(error);
        };
        if let Some(local) = &mut local {
            out.mesh.positions.swap_with_slice(local);
            let unplaced = out.mesh.validate_in(budget);
            out.mesh.positions.swap_with_slice(local);
            let unplaced = match unplaced {
                Ok(()) => true,
                Err(e) if e.is::<vork_manifold::Invalid>() => false,
                Err(e) => return Err(e),
            };
            if unplaced {
                let step = offset.abs().max_element() * f32::EPSILON as f64;
                anyhow::bail!(
                    "placed at {}, where positions step by about {:.2e} m, the bevelled part packs into an invalid solid: {}; place the part nearer the origin, or bevel it before placing it and place the result",
                    place(offset),
                    step,
                    invalid.what
                );
            }
        }
        let describe = |part: Part| match part {
            Part::Face(t) => {
                let centre = tris[t].iter().map(|&v| points[v]).sum::<DVec3>() / 3.;
                format!("the face at {}", place(centre + offset))
            }
            Part::Strip(a, b) => format!("the strip along the edge from {} to {}", at(a), at(b)),
            Part::Cap(v) => format!("the corner cap at {}", at(v)),
        };
        let mut parts: Vec<Part> = vec![];
        for &t in &invalid.triangles {
            if let Some(&part) = out.parts.get(t)
                && !parts.contains(&part)
            {
                parts.push(part);
            }
        }
        let parts: Vec<String> = parts.into_iter().take(2).map(describe).collect();
        return Err(match invalid.defect {
            vork_manifold::Defect::Crossing => anyhow::anyhow!(
                "at width {width} {} {}: {}; reduce width",
                parts.first().map_or("the bevelled surface", String::as_str),
                parts
                    .get(1)
                    .map_or("runs into itself".to_string(), |other| format!(
                        "runs into {other}"
                    )),
                invalid.what
            ),
            vork_manifold::Defect::Degenerate => anyhow::anyhow!(
                "at width {width} {} leaves a triangle with no representable area: {}; setbacks there meet, or come closer than the packing precision, so change width",
                parts.first().map_or("the bevel", String::as_str),
                invalid.what
            ),
            _ => anyhow::anyhow!(
                "bevel could not close its result at {}: {}; this is a bevel defect for this shape, not a width problem; bevel the operands before combining them as a workaround and report the input",
                if parts.is_empty() {
                    "the bevelled surface".to_string()
                } else {
                    parts.join(" and ")
                },
                invalid.what
            ),
        });
    }
    drop(local);
    let normals = &mut out.mesh.channels.get_mut("NORMAL").unwrap().values;
    for (tri, part) in out.mesh.faces.iter().zip(&out.parts) {
        if matches!(part, Part::Strip(..)) {
            repair_strip_normals(*tri, &out.mesh.positions, normals);
        }
    }
    out.mesh.finish()?;
    Ok(Bevelled::Built(out.mesh, output_charge))
}

/// All planes pass through the original vertex. The nearest feasible
/// displacement is on one plane, on the intersection line of two planes,
/// or at the vertex itself.
fn inside_support(displacement: DVec3, normals: &[DVec3]) -> DVec3 {
    let mut best = DVec3::ZERO;
    let mut distance = displacement.length_squared();
    let mut consider = |p: DVec3| {
        let d = p.distance_squared(displacement);
        let roundoff = 16. * f64::EPSILON * p.length();
        if d < distance && normals.iter().all(|&n| n.dot(p) <= roundoff) {
            best = p;
            distance = d;
        }
    };
    for (i, &n) in normals.iter().enumerate() {
        consider(displacement - n * displacement.dot(n));
        for &other in &normals[..i] {
            if let Some(axis) = n.cross(other).try_normalize() {
                consider(axis * displacement.dot(axis));
            }
        }
    }
    best
}

/// Add `offset` to packed positions in f64, packing once more.
fn translate(positions: &mut [[f32; 3]], offset: DVec3) {
    if offset == DVec3::ZERO {
        return;
    }
    for p in positions {
        *p = (DVec3::from_array(p.map(f64::from)) + offset)
            .as_vec3()
            .to_array();
    }
}


// A twisted band may have no diagonal compatible with all profile normals.
fn repair_strip_normals(tri: [u32; 3], positions: &[[f32; 3]], normals: &mut [[f32; 4]]) {
    let [a, b, c] = tri.map(|v| DVec3::from(positions[v as usize].map(f64::from)));
    let plane = (b - a).cross(c - a);
    for v in tri {
        let normal = &mut normals[v as usize];
        let [x, y, z, _] = *normal;
        if plane.dot(DVec3::from([x, y, z].map(f64::from))) < 0. {
            *normal = plane.normalize().as_vec3().extend(0.).to_array();
        }
    }
}

#[test]
fn twisted_band_repairs_only_backward_corners_on_either_diagonal() {
    let positions = [[0., 0., 0.], [2., 0., 0.], [2., 1., 1.], [0., 1., 0.]];
    let smooth = [0., 0., 1., 0.];
    // The rising edge tips one facet of either triangulation behind this sample.
    let oblique = [0., 0.8, 0.6, 0.];
    for triangles in [[[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]] {
        let mut repaired = 0;
        for tri in triangles {
            let mut normals = [smooth; 4];
            normals[2] = oblique;
            repair_strip_normals(tri, &positions, &mut normals);
            if normals[2] != oblique {
                let [a, b, c] = tri.map(|v| DVec3::from(positions[v as usize].map(f64::from)));
                let geometric = (b - a).cross(c - a).normalize().as_vec3();
                assert_eq!(normals[2], geometric.extend(0.).to_array());
                repaired += 1;
            }
            assert_eq!([normals[0], normals[1], normals[3]], [smooth; 3]);
        }
        assert_eq!(repaired, 1);
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static OBSERVE_REDUCTION: std::cell::Cell<Option<fn(usize)>> = const { std::cell::Cell::new(None) };
    pub(super) static OBSERVE_SEARCH: std::cell::Cell<Option<fn(usize, f64)>> = const { std::cell::Cell::new(None) };
}
