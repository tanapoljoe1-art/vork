//! When an inset outline stops being a polygon.
//!
//! Every corner of a bevelled face moves on a straight path as the width
//! grows, `o + w d`. The outline stays a valid polygon until its first
//! event: an edge's remaining length along its original direction reaches
//! zero, or a corner meets an edge it does not belong to (which covers a
//! reflex corner reaching a far edge and an outer and a hole front
//! touching).
//!
//! Collapses are found edge by edge. Contacts are found from the outline's
//! own structure, not from where its features sweep: up to its first event
//! the outline is a simple polygon, so a triangulation of it stays valid
//! while no triangle's area reaches zero, and a corner can only meet an
//! edge across a triangle that does. The search follows the triangles
//! (kinetic triangulation, as straight-skeleton builds do): the first
//! triangle to flatten either puts a corner on an outline edge, which is the
//! contact, or puts it on an inner diagonal, which is flipped. A search by
//! swept regions cannot do this in less than quadratic time where an outline
//! converges on a point (a regular cap inset to its centre, any polygon
//! whose sides touch one circle): every path there really does reach every
//! other at the end, and nothing local tells the pairs apart. Triangles of
//! such an outline shrink together and none flattens early, so the search
//! does one step per triangle.
//!
//! Only the outline's region shrinking matters for this: the face insets,
//! so no two parts of the outline approach each other from outside it.
//!
//! Where an edge vanishes to a point, the triangles at that point flatten
//! with it, and a corner can arrive at the point and so lie on the edges
//! meeting there: that is the collapse, not a contact. Which flattenings are
//! a collapse is decided by identity and place, not by how near in width
//! they are: two corners of the flattened triangle are at one point, and an
//! outline edge at one of them vanishes to it at that width. Any other
//! flattening is ordered against every collapse by width alone. For this the
//! widths are found to full precision: a triangle on an edge that vanishes
//! to a point flattens when it does, and its other flattening is found from
//! that one, not from the quadratic whose roots it shares. Only where three
//! corners pass through the point is a flattening a double root, found to
//! about the square root of the precision; the corners are then tested at
//! the width the edge vanishes, which is exact.
use anyhow::Context;
use glam::DVec2;
use std::cmp::Ordering;
use vork_limits::host::{Array, Budget, Phase};

/// A corner of an outline at width `w`: `o + w d`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Path {
    pub o: DVec2,
    pub d: DVec2,
}

impl Path {
    fn at(self, w: f64) -> DVec2 {
        self.o + self.d * w
    }
}

/// What happens first to an outline, and at what width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Event {
    /// The edge from corner `.1` of ring `.0` to the next one vanishes.
    Collapse(usize, usize),
    /// Corner `.1` of ring `.0` meets the edge from corner `.3` of ring `.2`.
    Contact(usize, usize, usize, usize),
}

/// The events at a width in `(0, limit]`, earliest first: every collapse,
/// and the contacts at the outline's first contact if that comes no later
/// than every collapse. The first is the outline limit. After its first
/// event the outline is no longer a polygon, and what its corners would
/// meet past that is not a property of the face. Events at one width keep
/// a fixed order: collapses, ring after ring, then contacts.
///
/// Rings are the face's outer and hole outlines, the face on the left of
/// each, all simple and apart at width zero. `face` is the face's own
/// triangulation at width zero, if there is one: points inside it, and
/// triangles over the corners (numbered ring after ring) and then those
/// points. Fails only if the outline cannot be triangulated or followed,
/// which a valid face never causes.
pub(super) fn admitted_events<'b>(
    rings: &[Vec<Path>],
    face: Option<(&[DVec2], &[[usize; 3]])>,
    limit: f64,
    budget: &'b Budget,
) -> anyhow::Result<Array<'b, (f64, Event)>> {
    let mut found = budget.empty();
    let next = |r: usize, i: usize| (i + 1) % rings[r].len();
    // The width at which the edge from each corner (numbered ring after
    // ring) vanishes to a point, its two corners meeting; infinite if it
    // never does, or turns across its first direction without vanishing.
    let corners = rings
        .iter()
        .try_fold(0usize, |n, r| n.checked_add(r.len()))
        .context("too many outline corners")?;
    let mut vanish = budget.array("outline vanishing widths", corners, |_| f64::INFINITY)?;
    let mut start = 0;
    for (r, ring) in rings.iter().enumerate() {
        for i in 0..ring.len() {
            let (a, b) = (ring[i], ring[next(r, i)]);
            let edge = b.o - a.o;
            let slide = b.d - a.d;
            // (edge + w slide) . edge reaches zero.
            let along = slide.dot(edge);
            if along < 0. {
                let w = edge.length_squared() / -along;
                if w <= limit {
                    found.try_push("outline collapses", (w, Event::Collapse(r, i)))?;
                }
                // What is left of the edge there lies across it.
                let left = edge.perp_dot(slide).abs() * w;
                if left <= AT_ONCE * edge.length() * (edge.length() + w * slide.length()) {
                    vanish[start + i] = w;
                }
            }
        }
        start += ring.len();
    }
    let first = found.iter().map(|e| e.0).fold(f64::INFINITY, f64::min);
    // Up to the first collapse the outline is a polygon: follow every
    // triangle that far, and no farther.
    let end = limit.min(first);
    if end > 0. {
        Kinetic::new(rings, face, &vanish, end, budget)?.first_contacts(limit, &mut found)?;
    }
    found.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    #[cfg(test)]
    work::EVENTS.with(|c| c.set(c.get() + found.len() as u64));
    Ok(found)
}

#[cfg(test)]
fn events(
    rings: &[Vec<Path>],
    face: Option<(&[DVec2], &[[usize; 3]])>,
    limit: f64,
) -> anyhow::Result<Vec<(f64, Event)>> {
    Ok(admitted_events(rings, face, limit, &Budget::new(usize::MAX))?.to_vec())
}

/// Widths within this relative amount of each other are one, and so are
/// points within it of how far apart they started and moved: the precision
/// of widths and places computed from corner paths, which are themselves
/// rounded. It decides only whether a flattening is a collapse (two corners
/// at the point an edge vanishes to, as it does) and which flattenings
/// happen at once; events are ordered by their widths as computed.
const AT_ONCE: f64 = 1e-9;

/// Whether corners on paths `c` and `e` are at one point at width `w`:
/// apart by no more than `AT_ONCE` of how far apart they started and
/// moved. It depends on the two corners alone, not on the size of anything
/// around them.
fn together(c: Path, e: Path, w: f64) -> bool {
    let scale = (c.o - e.o).length() + w * (c.d - e.d).length();
    (c.at(w) - e.at(w)).length() <= AT_ONCE * scale
}

/// Work counters for tests: steps (a triangle scheduled, a point inside
/// cut down by one neighbour or removed), and events found.
#[cfg(test)]
pub(in crate::modelling) mod work {
    use std::cell::Cell;
    thread_local! {
        pub(in crate::modelling) static STEPS: Cell<u64> = const { Cell::new(0) };
        pub(in crate::modelling) static EVENTS: Cell<u64> = const { Cell::new(0) };
        /// Outlines triangulated afresh, not from their face's triangles.
        pub(in crate::modelling) static AFRESH: Cell<u64> = const { Cell::new(0) };
    }
    /// Run `f`; the steps it took and the events it found.
    pub(in crate::modelling) fn count<T>(f: impl FnOnce() -> T) -> (T, u64, u64) {
        STEPS.with(|c| c.set(0));
        EVENTS.with(|c| c.set(0));
        AFRESH.with(|c| c.set(0));
        let value = f();
        (value, STEPS.with(Cell::get), EVENTS.with(Cell::get))
    }
}

/// No triangle across a side: the side is an outline edge.
const OUTLINE: usize = usize::MAX;

/// A triangle's next flattening, earliest first in a heap.
#[derive(Clone, Copy, Debug)]
struct Due {
    w: f64,
    triangle: usize,
    version: u32,
}

impl PartialEq for Due {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Due {}
impl PartialOrd for Due {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Due {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed: the heap pops the earliest.
        other
            .w
            .total_cmp(&self.w)
            .then(other.triangle.cmp(&self.triangle))
    }
}

/// What a flattened triangle means.
enum Flat {
    /// Corner `.0` lies on the outline edge from corner `.1`.
    Contact(usize, usize),
    /// Corner on the inner diagonal opposite side `.0`: flip it.
    Flip(usize),
}

/// Only geometric failures can be retried with a fresh triangulation.
#[derive(Debug)]
struct Unsuited(&'static str);
impl std::fmt::Display for Unsuited {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for Unsuited {}

/// A triangulation of the outline, followed as the width grows.
struct Kinetic<'a, 'b> {
    rings: &'a [Vec<Path>],
    budget: &'b Budget,
    /// Corners numbered ring after ring: the ring and index of each, and
    /// where each ring starts. Points inside the face follow them while
    /// they are removed.
    owner: Array<'b, (usize, usize)>,
    start: Array<'b, usize>,
    paths: Array<'b, Path>,
    /// Counterclockwise corners; side `k` runs from corner `k` to `k + 1`.
    triangles: Array<'b, [usize; 3]>,
    /// The triangle across each side, or `OUTLINE`.
    across: Array<'b, [usize; 3]>,
    /// Slots of triangles merged away.
    gone: Array<'b, bool>,
    version: Array<'b, u32>,
    due: Array<'b, Due>,
    /// The width at which the edge from each corner vanishes to a point.
    vanish: &'a [f64],
    end: f64,
}

impl<'a, 'b> Kinetic<'a, 'b> {
    /// The outline's triangulation: the face's own triangles (over its
    /// corners, numbered ring after ring, then `inside`), with the points
    /// inside removed; or, if those are not a triangulation of the outline
    /// in its plane, the outline triangulated afresh.
    fn new(
        rings: &'a [Vec<Path>],
        face: Option<(&[DVec2], &[[usize; 3]])>,
        vanish: &'a [f64],
        end: f64,
        budget: &'b Budget,
    ) -> anyhow::Result<Self> {
        let mut unsuited = None;
        if let Some((inside, triangles)) = face {
            let triangles = budget.array("outline face triangulation", triangles.len(), |i| {
                triangles[i]
            })?;
            match Self::build(rings, inside, triangles, vanish, end, budget) {
                Ok(result) => return Ok(result),
                Err(error) if error.is::<vork_limits::host::Error>() => return Err(error),
                Err(error) if error.is::<Unsuited>() => {
                    unsuited = error.downcast::<Unsuited>().ok()
                }
                Err(error) => return Err(error.context("following the face's own triangles")),
            }
        }
        let also = |e: anyhow::Error| match &unsuited {
            Some(first) if !e.is::<vork_limits::host::Error>() => {
                anyhow::anyhow!("{e} (and the face's own triangles: {first})")
            }
            _ => e,
        };
        #[cfg(test)]
        work::AFRESH.with(|c| c.set(c.get() + 1));
        let corners: usize = rings.iter().map(Vec::len).sum();
        let triangles = if corners == 3 {
            budget.array("outline triangle", 1, |_| [0, 1, 2])?
        } else {
            let mut storage = Phase::default().reserve(budget, "outline fallback coordinates")?;
            let mut flat = budget.buffer("outline fallback rings", rings.len())?;
            for ring in rings {
                flat.push(
                    budget
                        .array("outline fallback coordinates", ring.len(), |i| {
                            ring[i].o.to_array()
                        })?
                        .retain(&mut storage),
                );
            }
            let native = vork_manifold::triangulate(&flat, budget).map_err(also)?;
            budget.array("outline fallback triangles", native.len(), |i| {
                native[i].map(|v| v as usize)
            })?
        };
        Self::build(rings, &[], triangles, vanish, end, budget).map_err(also)
    }

    fn build(
        rings: &'a [Vec<Path>],
        inside: &[DVec2],
        triangles: Array<'b, [usize; 3]>,
        vanish: &'a [f64],
        end: f64,
        budget: &'b Budget,
    ) -> anyhow::Result<Self> {
        let corners = rings
            .iter()
            .try_fold(0usize, |n, r| n.checked_add(r.len()))
            .context("too many outline corners")?;
        let mut phase = Phase::default();
        let owners = phase.array(corners)?;
        let starts = phase.array(rings.len())?;
        let points = phase.array(
            corners
                .checked_add(inside.len())
                .context("too many outline points")?,
        )?;
        let across = phase.array(triangles.len())?;
        let gone = phase.array(triangles.len())?;
        let version = phase.array(triangles.len())?;
        let sides = phase.array(
            triangles
                .len()
                .checked_mul(3)
                .context("too many triangle sides")?,
        )?;
        let mut storage = phase.reserve(budget, "kinetic outline triangulation")?;
        let mut owner = storage.buffer(owners)?;
        let mut start = storage.buffer(starts)?;
        let mut paths = storage.buffer(points)?;
        for (r, ring) in rings.iter().enumerate() {
            start.push(paths.len());
            for (i, &p) in ring.iter().enumerate() {
                owner.push((r, i));
                paths.push(p);
            }
        }
        let corners = paths.len();
        paths.extend(inside.iter().map(|&o| Path { o, d: DVec2::ZERO }));
        if triangles.iter().flatten().any(|&g| g >= paths.len()) {
            return Err(
                Unsuited("the outline triangulation names a point it does not have").into(),
            );
        }
        for t in &triangles {
            let [a, b, c] = t.map(|g| paths[g].o);
            let (u, v) = (b - a, c - a);
            if u.perp_dot(v) < -1e-9 * u.length() * v.length() {
                return Err(Unsuited("the outline triangulation turns a triangle over").into());
            }
        }
        let mut kinetic = Kinetic {
            rings,
            budget,
            owner,
            start,
            paths,
            across: storage.fill(across, |_| [OUTLINE; 3])?,
            gone: storage.fill(gone, |_| false)?,
            version: storage.fill(version, |_| 0)?,
            triangles,
            due: budget.empty(),
            vanish,
            end,
        };
        // Each outline edge on one triangle, the face to its left; each
        // other side shared by two.
        let mut side = storage.buffer(sides)?;
        for (t, v) in kinetic.triangles.iter().enumerate() {
            for k in 0..3 {
                side.push(((v[k], v[(k + 1) % 3]), t));
            }
        }
        side.sort_unstable();
        if side.windows(2).any(|p| p[0].0 == p[1].0) {
            return Err(Unsuited("the outline triangulation repeats a side").into());
        }
        let lookup = |edge| {
            side.binary_search_by_key(&edge, |s| s.0)
                .ok()
                .map(|i| side[i].1)
        };
        for t in 0..kinetic.triangles.len() {
            let v = kinetic.triangles[t];
            for k in 0..3 {
                let (a, b) = (v[k], v[(k + 1) % 3]);
                if kinetic.next(a) == b {
                    continue;
                }
                match lookup((b, a)) {
                    Some(u) if kinetic.next(b) != a => kinetic.across[t][k] = u,
                    _ => {
                        return Err(Unsuited("the outline triangulation leaves a side open").into());
                    }
                }
            }
        }
        if (0..corners).any(|g| lookup((g, kinetic.next(g))).is_none()) {
            return Err(Unsuited("the outline triangulation misses an outline edge").into());
        }
        // A triangle at each point inside, to start its removal from.
        drop(side);
        let mut home = budget.array("outline point homes", kinetic.paths.len(), |_| OUTLINE)?;
        for (t, v) in kinetic.triangles.iter().enumerate() {
            for &g in v {
                home[g] = t;
            }
        }
        for s in corners..kinetic.paths.len() {
            if home[s] != OUTLINE {
                kinetic.remove(s, home[s], &mut home)?;
            }
        }
        for t in 0..kinetic.triangles.len() {
            if !kinetic.gone[t] {
                kinetic.schedule(t, 0.)?;
            }
        }
        Ok(kinetic)
    }

    /// Remove point `s` inside the face, on triangle `t`, from the
    /// triangulation: its ring of neighbours is star-shaped about it, so a
    /// neighbour that is convex there, with `s` on its inner side, can be cut
    /// off by flipping its side to `s`. With three neighbours left, their
    /// three triangles become one. Each flip leaves only the two neighbours
    /// beside the one cut off to test again: time in proportion to the
    /// neighbours.
    fn remove(&mut self, s: usize, t: usize, home: &mut [usize]) -> anyhow::Result<()> {
        // Neighbours counterclockwise: neighbour[k], and the triangle
        // (s, neighbour[k], neighbour[k + 1]).
        let (mut neighbour, mut triangle) = (self.budget.empty(), self.budget.empty());
        let mut u = t;
        loop {
            let v = self.triangles[u];
            let i = (0..3)
                .find(|&i| v[i] == s)
                .context("a point leaves its triangle")?;
            neighbour.try_push("outline neighbours", v[(i + 1) % 3])?;
            triangle.try_push("outline incident triangles", u)?;
            u = self.across[u][(i + 2) % 3];
            if u == OUTLINE {
                return Err(Unsuited("a point inside the face lies on its outline").into());
            }
            if u == t {
                break;
            }
            if triangle.len() > self.triangles.len() {
                return Err(anyhow::anyhow!("the triangles about a point do not close"));
            }
        }
        let n = neighbour.len();
        let place = self.budget.array("outline neighbour positions", n, |i| {
            self.paths[neighbour[i]].o
        })?;
        let mut before = self
            .budget
            .array("outline previous neighbour", n, |k| (k + n - 1) % n)?;
        let mut after = self
            .budget
            .array("outline next neighbour", n, |k| (k + 1) % n)?;
        let mut cut = self.budget.array("outline neighbour cuts", n, |_| false)?;
        let mut left = n;
        let mut queue = self.budget.array("outline cut queue", n, |i| i)?;
        let p = self.paths[s].o;
        while left > 3 {
            let k = queue
                .pop()
                .ok_or(Unsuited("no neighbour of a point inside can be cut off"))?;
            if cut[k] {
                continue;
            }
            let (b, a) = (before[k], after[k]);
            let (x, y, z) = (place[b], place[k], place[a]);
            let chord = z - x;
            if (y - x).perp_dot(z - x) <= 0.
                || chord.perp_dot(p - x) < -1e-12 * chord.length() * (p - x).length()
            {
                continue;
            }
            // Flip the side (s, neighbour[k]) of triangle k: it becomes
            // (s, neighbour[b], neighbour[a]), and triangle b the cut corner.
            let u = triangle[k];
            let j = (0..3)
                .find(|&j| self.triangles[u][j] == s)
                .context("a point leaves its triangle")?;
            self.turn(u, j);
            #[cfg(test)]
            work::STEPS.with(|c| c.set(c.get() + 1));
            let o = triangle[b];
            for g in [s, neighbour[b], neighbour[a]] {
                home[g] = u;
            }
            home[neighbour[k]] = o;
            triangle[b] = u;
            cut[k] = true;
            after[b] = a;
            before[a] = b;
            left -= 1;
            for next in [b, a] {
                queue.try_push("outline cut queue", next)?;
            }
        }
        // The last three triangles about `s` become one.
        let k0 = (0..n).find(|&k| !cut[k]).unwrap();
        let ks = [k0, after[k0], after[after[k0]]];
        let corners = ks.map(|k| neighbour[k]);
        let slots = ks.map(|k| triangle[k]);
        let [x, y, z] = ks.map(|k| place[k]);
        if (y - x).perp_dot(z - x) < -1e-9 * (y - x).length() * (z - x).length() {
            return Err(Unsuited("removing a point inside turns a triangle over").into());
        }
        // The outer side of triangle (s, c[i], c[i + 1]) runs from c[i].
        let outer: [usize; 3] = std::array::from_fn(|i| {
            let v = self.triangles[slots[i]];
            let j = (0..3).find(|&j| v[j] == corners[i]).unwrap();
            self.across[slots[i]][j]
        });
        let keep = slots[0];
        self.triangles[keep] = corners;
        self.across[keep] = outer;
        for i in 0..3 {
            home[corners[i]] = keep;
            if i > 0 {
                self.gone[slots[i]] = true;
            }
            let beyond = outer[i];
            if beyond != OUTLINE {
                let w = self.triangles[beyond];
                let (from, to) = (corners[i], corners[(i + 1) % 3]);
                let side = (0..3)
                    .find(|&q| w[q] == to && w[(q + 1) % 3] == from)
                    .unwrap();
                self.across[beyond][side] = keep;
            }
        }
        home[s] = OUTLINE;
        #[cfg(test)]
        work::STEPS.with(|c| c.set(c.get() + 1));
        Ok(())
    }

    /// The corner after `g` on its ring.
    fn next(&self, g: usize) -> usize {
        match self.owner.get(g) {
            Some(&(r, i)) => self.start[r] + (i + 1) % self.rings[r].len(),
            None => OUTLINE,
        }
    }

    /// The corner before `g` on its ring.
    fn before(&self, g: usize) -> usize {
        match self.owner.get(g) {
            Some(&(r, i)) => self.start[r] + (i + self.rings[r].len() - 1) % self.rings[r].len(),
            None => OUTLINE,
        }
    }


    /// Queue the width at which triangle `t` next flattens, after `now`.
    fn schedule(&mut self, t: usize, now: f64) -> anyhow::Result<()> {
        #[cfg(test)]
        work::STEPS.with(|c| c.set(c.get() + 1));
        self.version[t] += 1;
        let v = self.triangles[t];
        let p = v.map(|g| self.paths[g]);
        // The outline sides that vanish to a point: the triangle is flat
        // when they vanish.
        let (mut vanishing, mut sides) = ([0.; 3], 0);
        for (&across, &g) in self.across[t].iter().zip(&v) {
            if across == OUTLINE && self.vanish[g].is_finite() {
                vanishing[sides] = self.vanish[g];
                sides += 1;
            }
        }
        if let Some(w) = flattens(p, &vanishing[..sides], now, self.end) {
            self.due.try_push(
                "outline event heap",
                Due {
                    w,
                    triangle: t,
                    version: self.version[t],
                },
            )?;
            let mut i = self.due.len() - 1;
            while i > 0 {
                let parent = (i - 1) / 2;
                if self.due[parent] >= self.due[i] {
                    break;
                }
                self.due.swap(i, parent);
                i = parent;
            }
        }
        Ok(())
    }

    fn pop_heap(&mut self) -> Option<Due> {
        let last = self.due.pop()?;
        if self.due.is_empty() {
            return Some(last);
        }
        let result = std::mem::replace(&mut self.due[0], last);
        let mut i = 0;
        while i < self.due.len() / 2 {
            let mut child = 2 * i + 1;
            if child + 1 < self.due.len() && self.due[child + 1] > self.due[child] {
                child += 1
            }
            if self.due[i] >= self.due[child] {
                break;
            }
            self.due.swap(i, child);
            i = child;
        }
        Some(result)
    }

    /// The next queued flattening of a triangle that is still as queued.
    fn pop(&mut self) -> Option<Due> {
        while let Some(due) = self.pop_heap() {
            if self.version[due.triangle] == due.version {
                return Some(due);
            }
        }
        None
    }

    /// What triangle `t`, flat at `w`, means. Its three corners are in a
    /// line there; one lies between the other two.
    fn classify(&self, t: usize, w: f64) -> Flat {
        let v = self.triangles[t];
        let p = v.map(|g| self.paths[g].at(w));
        let long = (0..3)
            .max_by(|&i, &j| {
                let (a, b) = (
                    (p[(i + 1) % 3] - p[i]).length_squared(),
                    (p[(j + 1) % 3] - p[j]).length_squared(),
                );
                a.total_cmp(&b)
            })
            .unwrap();
        if self.across[t][long] == OUTLINE {
            return Flat::Contact(v[(long + 2) % 3], v[long]);
        }
        // A corner arriving on another that is not its neighbour meets that
        // one's edge.
        let m = (long + 2) % 3;
        for x in [long, (long + 1) % 3] {
            let (c, e) = (v[m], v[x]);
            if together(self.paths[c], self.paths[e], w) && self.next(c) != e && self.next(e) != c {
                return Flat::Contact(c, e);
            }
        }
        Flat::Flip(long)
    }

    /// Flip the diagonal opposite corner `k + 2` of triangle `t`, which
    /// lies on it at `now`.
    fn flip(&mut self, t: usize, k: usize, now: f64) -> anyhow::Result<()> {
        let o = self.turn(t, k);
        self.schedule(t, now)?;
        self.schedule(o, now)
    }

    /// Replace side `k` of triangle `t`, `(a, b)`, shared with the
    /// triangle `(b, a, u)`, by the other diagonal: `t` becomes `(a, u, m)`
    /// and the other `(u, b, m)`, which is returned.
    fn turn(&mut self, t: usize, k: usize) -> usize {
        let v = self.triangles[t];
        let (a, b, m) = (v[k], v[(k + 1) % 3], v[(k + 2) % 3]);
        let o = self.across[t][k];
        let j = (0..3)
            .find(|&j| self.triangles[o][j] == b && self.triangles[o][(j + 1) % 3] == a)
            .unwrap();
        let u = self.triangles[o][(j + 2) % 3];
        let (bm, ma) = (self.across[t][(k + 1) % 3], self.across[t][(k + 2) % 3]);
        let (au, ub) = (self.across[o][(j + 1) % 3], self.across[o][(j + 2) % 3]);
        self.triangles[t] = [a, u, m];
        self.across[t] = [au, o, ma];
        self.triangles[o] = [u, b, m];
        self.across[o] = [ub, bm, t];
        // The triangles beyond the moved sides now face the other one.
        for (beyond, from, to, x, y) in [(au, o, t, u, a), (bm, t, o, m, b)] {
            if beyond == OUTLINE {
                continue;
            }
            let w = self.triangles[beyond];
            let s = (0..3).find(|&s| w[s] == x && w[(s + 1) % 3] == y).unwrap();
            debug_assert_eq!(self.across[beyond][s], from);
            self.across[beyond][s] = to;
        }
        o
    }

    /// Whether triangle `t`, flat at `w`, is flat because an outline edge
    /// at one of its corners vanishes there: two of its corners, one of them
    /// that edge's, are at the point it vanishes to at the width it does,
    /// and `w` is that width; or all three corners are, and `w` is within
    /// about the square root of the precision of it, as a flattening where
    /// three corners pass through one point is a double root. The corners
    /// are tested at the width the edge vanishes, as computed from the two corner paths.
    fn explained(&self, t: usize, w: f64) -> bool {
        let v = self.triangles[t];
        let p = v.map(|g| self.paths[g]);
        let together = |i: usize, x: f64| together(p[i], p[(i + 1) % 3], x);
        // The widths at which the outline edges at corner `g` vanish.
        let vanishing = |g: usize| {
            [g, self.before(g)]
                .into_iter()
                .filter_map(|h| self.vanish.get(h).copied())
                .filter(|x| x.is_finite())
        };
        (0..3).any(|i| {
            [v[i], v[(i + 1) % 3]]
                .into_iter()
                .flat_map(vanishing)
                .any(|x| (x - w).abs() <= AT_ONCE * x && together(i, x))
        }) || v
            .into_iter()
            .flat_map(vanishing)
            .any(|x| (x - w).abs() <= 8. * f64::EPSILON.sqrt() * x && (0..3).all(|i| together(i, x)))
    }

    /// The contacts at the first width in `(0, end]` where a corner meets an
    /// edge, if there is one. A triangle flat because an outline edge
    /// vanishes there is that collapse, and is neither a contact nor
    /// flipped (the outline ends there; it is not followed past it).
    fn first_contacts(mut self, limit: f64, found: &mut Array<'b, (f64, Event)>) -> anyhow::Result<()> {
        let start = found.len();
        // Flattenings within this of each other happen at once.
        let instant = AT_ONCE * self.end;
        let (mut at, mut repeats) = (f64::NEG_INFINITY, 0);
        while let Some(due) = self.pop() {
            if due.w > self.end {
                break;
            }
            let mut batch = self.budget.empty();
            batch.try_push("outline simultaneous events", due)?;
            while let Some(more) = self.due.first().copied()
                && more.w <= due.w + instant
            {
                self.pop_heap();
                if self.version[more.triangle] == more.version {
                    batch.try_push("outline simultaneous events", more)?;
                }
            }
            // Contacts at once with a flip come first: a corner already on an
            // outline edge is the event, whatever the inner sides do.
            let flats = self
                .budget
                .array("outline simultaneous contacts", batch.len(), |i| {
                    let d = batch[i];
                    (!self.explained(d.triangle, d.w)).then(|| self.classify(d.triangle, d.w))
                })?;
            for (d, flat) in batch.iter().zip(flats.iter()) {
                if let Some(Flat::Contact(c, e)) = *flat
                    && d.w > 1e-12 * limit
                {
                    let ((r, k), (s, i)) = (self.owner[c], self.owner[e]);
                    found.try_push("outline contacts", (d.w, Event::Contact(r, k, s, i)))?;
                }
            }
            if found.len() > start {
                break;
            }
            // Flips at one width that keep making flat triangles go round:
            // the outline cannot be followed past this width.
            if due.w <= at + instant {
                repeats += 1;
                if repeats > 4 * self.triangles.len() + 64 {
                    return Err(anyhow::anyhow!(
                        "the outline cannot be followed past width {}",
                        due.w
                    ));
                }
            } else {
                (at, repeats) = (due.w, 0);
            }
            for (d, flat) in batch.iter().zip(flats.iter()) {
                if let Some(Flat::Flip(k)) = flat
                    && self.version[d.triangle] == d.version
                {
                    self.flip(d.triangle, *k, d.w)?;
                }
            }
        }
        found[start..].sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)));
        found.dedup_by(|a, b| a.1 == b.1);
        Ok(())
    }
}

/// The first width in `[now, end]` at which triangle `p` (counterclockwise
/// at `now`, or flat there) has no area: `now` if it is flat and closing,
/// none if it stays flat throughout or keeps its area. `vanishing` are the
/// widths at which sides of it vanish to a point, which are flattenings of
/// it: with one known, the other is found from it to full precision, where
/// the quadratic gives both only to about the square root of it when they
/// are close (a corner arriving where an edge vanishes).
fn flattens(p: [Path; 3], vanishing: &[f64], now: f64, end: f64) -> Option<f64> {
    // cross(p1 - p0, p2 - p0) = c0 + c1 w + c2 w^2.
    let (a, a1) = (p[1].o - p[0].o, p[1].d - p[0].d);
    let (b, b1) = (p[2].o - p[0].o, p[2].d - p[0].d);
    let c0 = a.perp_dot(b);
    let c1 = a.perp_dot(b1) + a1.perp_dot(b);
    let c2 = a1.perp_dot(b1);
    let scale = (a.length() + a1.length() * end) * (b.length() + b1.length() * end);
    let tiny = 1e-12 * scale;
    if c0.abs() <= tiny && c1.abs() * end <= tiny && c2.abs() * end * end <= tiny {
        // Three corners on one line throughout: a straight continuation.
        return None;
    }
    // The same polynomial about width `at`, from where the corners are
    // there: near an event the triangle is small beside what it was at
    // width zero, and the polynomial about zero has lost the digits that
    // place it.
    let about = |at: f64| {
        let q = p.map(|c| c.at(at));
        let (a, b) = (q[1] - q[0], q[2] - q[0]);
        ([a.perp_dot(b), a.perp_dot(b1) + a1.perp_dot(b), c2], a, b)
    };
    let ([area, slope, _], an, bn) = about(now);
    let flat = 1e-12 * an.length() * bn.length();
    // Flat and closing, or already over (a rounding of the last step).
    if area < -flat || (area <= flat && (slope < 0. || (slope == 0. && c2 < 0.))) {
        return Some(now);
    }
    // An admitted disappearance may miss the edge transversely. Only
    // deflate a genuinely quadratic polynomial at a root whose residual
    // is within rounding error. Otherwise solve in both coordinate frames.
    let mut found = [(f64::NAN, false); 4];
    let known = vanishing.iter().copied().find(|&w| {
        let magnitude = c0.abs() + w * (c1.abs() + w * c2.abs());
        w > 0. && about(w).0[0].abs() <= 4. * f64::EPSILON * magnitude
    });
    if let Some(w) = known
        && !near_linear(c1, c2, end)
    {
        // About the known root the other factor is slope + c2 * delta.
        let slope = about(w).0[1];
        found[..2].copy_from_slice(&[(w, false), (w - slope / c2, true)]);
    } else {
        let ([e0, e1, e2], ..) = about(end);
        let near = roots(e0, e1, e2, end).map(|t| end + t);
        for (slot, w) in found.iter_mut().zip(roots(c0, c1, c2, end).chain(near)) {
            *slot = (w, true);
        }
    }
    found
        .into_iter()
        .filter(|f| !f.0.is_nan())
        .filter_map(|(mut w, polish)| {
            // The nearest root of the polynomial about it, twice; none if
            // there it has no root, the candidate being one only by rounding.
            for _ in 0..2 * polish as usize {
                let ([c0, c1, c2], ..) = about(w);
                w += roots(c0, c1, c2, end).min_by(|x, y| x.abs().total_cmp(&y.abs()))?;
            }
            Some(w)
        })
        .filter(|&w| w > now + 1e-12 * end && w <= end)
        .min_by(f64::total_cmp)
}

fn near_linear(c1: f64, c2: f64, span: f64) -> bool {
    c2.abs() * span <= 1e-12 * c1.abs().max(f64::MIN_POSITIVE)
}

/// The real roots of `c0 + c1 w + c2 w^2`, ascending, for widths up to
/// `span`.
fn roots(c0: f64, c1: f64, c2: f64, span: f64) -> impl Iterator<Item = f64> {
    let mut roots = [None; 2];
    if near_linear(c1, c2, span) {
        if c1 != 0. {
            roots[0] = Some(-c0 / c1);
        }
    } else {
        let disc = c1 * c1 - 4. * c2 * c0;
        if disc >= 0. {
            let q = -0.5 * (c1 + c1.signum() * disc.sqrt());
            if q != 0. {
                let (x, y) = (q / c2, c0 / q);
                roots = if x <= y { [Some(x), Some(y)] } else { [Some(y), Some(x)] };
            } else {
                roots[0] = Some(0.);
            }
        }
    }
    roots.into_iter().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn square(inset: [bool; 4]) -> Vec<Path> {
        // Unit square, counterclockwise; edge e runs from corner e to e+1.
        // An inset edge's line moves inward by w; a corner moves to where
        // its two lines meet.
        let o = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]].map(DVec2::from_array);
        let normal = [[0., 1.], [-1., 0.], [0., -1.], [1., 0.]].map(DVec2::from_array);
        (0..4)
            .map(|c| {
                let (before, after) = ((c + 3) % 4, c);
                let n_in = if inset[before] {
                    normal[before]
                } else {
                    DVec2::ZERO
                };
                let n_out = if inset[after] {
                    normal[after]
                } else {
                    DVec2::ZERO
                };
                Path {
                    o: o[c],
                    d: n_in + n_out,
                }
            })
            .collect()
    }

    #[test]
    fn flattening_past_outline_endpoint_flips_diagonal() {
        let mut ring = square([false; 4]);
        ring[2].d = DVec2::new(5e-7, -1.);
        let rings = [ring];
        let budget = Budget::new(usize::MAX);
        let outline = Kinetic::new(
            &rings,
            Some((&[], &[[0, 1, 2], [0, 2, 3]])),
            &[f64::INFINITY; 4],
            1.,
            &budget,
        )
        .unwrap();
        assert!(matches!(outline.classify(0, 1.), Flat::Flip(2)));
    }

    #[test]
    fn approximate_disappearance_does_not_replace_area_root() {
        // At width one the moving corner has zero displacement along
        // the original edge, but misses its endpoint transversely.
        let residual = 1e-10;
        for speed in [0., 1e-14, 1.] {
            let p = [
                Path {
                    o: DVec2::ZERO,
                    d: DVec2::ZERO,
                },
                Path {
                    o: DVec2::X,
                    d: DVec2::new(-1., residual),
                },
                Path {
                    o: DVec2::ONE,
                    d: DVec2::Y * speed,
                },
            ];
            let w = flattens(p, &[1.], 0., 1.).unwrap();
            // Area is (1-w)(1+speed*w) - residual*w.
            assert!(((1. - w) * (1. + speed * w) - residual * w).abs() < f64::EPSILON);
        }
    }

    #[test]
    fn earlier_flattening_is_distinct_from_double_root() {
        let rings = [square([true; 4])];
        let budget = Budget::new(usize::MAX);
        let outline = Kinetic::new(&rings, None, &[0.5; 4], 0.5, &budget).unwrap();
        assert!(outline.explained(0, 0.5));
        assert!(!outline.explained(0, 0.5 - 1e-6));
    }

    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn kinetic_outline_fits_its_measured_boundary() {
        crate::modelling::bevel_count_tests::process_heap::isolated(
            "modelling::bevel::outline::tests::kinetic_outline_fits_its_measured_boundary",
            |heap| {
                let rings = [square([true; 4])];
                let inside = [DVec2::splat(0.5)];
                let triangles = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
                for face in [Some((&inside[..], &triangles[..])), None] {
                    let baseline = heap.baseline();
                    let unlimited = Budget::new(usize::MAX);
                    let found = admitted_events(&rings, face, 1., &unlimited).unwrap();
                    assert_eq!(found.len(), 4);
                    let (live, peak) = heap.read();
                    assert_eq!(live - baseline, usize::MAX - unlimited.available());
                    drop(found);
                    let bytes = peak - baseline;
                    let exact = Budget::new(bytes);
                    drop(admitted_events(&rings, face, 1., &exact).unwrap());
                    let short = Budget::new(bytes - 1);
                    let refusal = admitted_events(&rings, face, 1., &short).err().unwrap();
                    assert!(refusal.is::<vork_limits::host::Error>(), "{refusal:#}");
                    drop(refusal);
                    assert_eq!(short.available(), bytes - 1);
                    assert_eq!(heap.read().0, baseline);
                }
            },
        );
    }

    /// The corner paths of a ring whose sides' lines move inward (to the
    /// left of each side) by `speed[e]` per unit width; none if two
    /// neighbouring sides are nearly parallel.
    fn inset(o: &[DVec2], speed: &[f64]) -> Option<Vec<Path>> {
        let n = o.len();
        let inward = |e: usize| {
            let d = (o[(e + 1) % n] - o[e]).normalize();
            DVec2::new(-d.y, d.x)
        };
        (0..n)
            .map(|c| {
                let e = (c + n - 1) % n;
                let (a, b) = (inward(e), inward(c));
                // a . d = speed[e], b . d = speed[c].
                let det = a.perp_dot(b);
                if det.abs() < 1e-3 {
                    return None;
                }
                let d = DVec2::new(
                    speed[e] * b.y - speed[c] * a.y,
                    a.x * speed[c] - b.x * speed[e],
                ) / det;
                Some(Path { o: o[c], d })
            })
            .collect()
    }

    /// A number held as an unevaluated sum of two doubles: the brute force
    /// works out where corners are, and the polynomials that place them on
    /// edges, to about twice the precision the search has.
    #[derive(Clone, Copy, Debug)]
    struct Twice(f64, f64);

    impl Twice {
        fn of(a: f64) -> Self {
            Twice(a, 0.)
        }
        /// `a + b` exactly.
        fn sum(a: f64, b: f64) -> Self {
            let s = a + b;
            let v = s - a;
            Twice(s, (a - (s - v)) + (b - v))
        }
        /// `a + b` exactly, where `|a| >= |b|`.
        fn tidy(a: f64, b: f64) -> Self {
            let s = a + b;
            Twice(s, b - (s - a))
        }
        fn add(self, o: Self) -> Self {
            let s = Twice::sum(self.0, o.0);
            Twice::tidy(s.0, s.1 + self.1 + o.1)
        }
        fn sub(self, o: Self) -> Self {
            self.add(Twice(-o.0, -o.1))
        }
        fn mul(self, o: Self) -> Self {
            let p = self.0 * o.0;
            let e = self.0.mul_add(o.0, -p);
            Twice::tidy(p, e + self.0 * o.1 + self.1 * o.0)
        }
        fn value(self) -> f64 {
            self.0 + self.1
        }
    }

    /// Where a corner is at width `w`, to twice the precision.
    fn place(p: Path, w: f64) -> [Twice; 2] {
        [0, 1].map(|c| Twice::of(w).mul(Twice::of(p.d[c])).add(Twice::of(p.o[c])))
    }

    /// The widths in `(0, hi]` at which `f`, a polynomial of degree two at
    /// most turning at `turn`, changes sign or is zero, ascending: by
    /// bisection on each side of the turning point. A zero it only touches
    /// is not found.
    fn zeros(f: impl Fn(f64) -> f64, turn: f64, hi: f64) -> Vec<f64> {
        let mut cuts = vec![0.];
        if turn.is_finite() && turn > 0. && turn < hi {
            cuts.push(turn);
        }
        cuts.push(hi);
        let mut found = vec![];
        for piece in cuts.windows(2) {
            let (mut lo, mut up) = (piece[0], piece[1]);
            let (below, above) = (f(lo), f(up));
            if above == 0. {
                found.push(up);
                continue;
            }
            if below == 0. || below.signum() == above.signum() {
                continue;
            }
            loop {
                let mid = 0.5 * (lo + up);
                if mid <= lo || mid >= up {
                    break;
                }
                if f(mid).signum() == below.signum() {
                    lo = mid;
                } else {
                    up = mid;
                }
            }
            found.push(up);
        }
        found
    }

    /// The coefficients of `w -> (a(w) - b(w)) x (c(w) - b(w))`, with `x`
    /// the cross product, or the dot product if `dot`: polynomials of degree
    /// two in the width, to twice the precision.
    fn coefficients(a: Path, b: Path, c: Path, dot: bool) -> [Twice; 3] {
        let d = |x: f64, y: f64| Twice::sum(x, -y);
        let (u, u1) = ([d(a.o.x, b.o.x), d(a.o.y, b.o.y)], [d(a.d.x, b.d.x), d(a.d.y, b.d.y)]);
        let (v, v1) = ([d(c.o.x, b.o.x), d(c.o.y, b.o.y)], [d(c.d.x, b.d.x), d(c.d.y, b.d.y)]);
        let pair = |x: [Twice; 2], y: [Twice; 2]| {
            if dot {
                x[0].mul(y[0]).add(x[1].mul(y[1]))
            } else {
                x[0].mul(y[1]).sub(x[1].mul(y[0]))
            }
        };
        [pair(u, v), pair(u, v1).add(pair(u1, v)), pair(u1, v1)]
    }

    /// The widths in `(0, hi]` at which that polynomial changes sign or is
    /// zero, evaluated at each width from the corners' places.
    fn sign_changes(a: Path, b: Path, c: Path, dot: bool, hi: f64) -> Vec<f64> {
        let [_, c1, c2] = coefficients(a, b, c, dot);
        let f = |w: f64| {
            let ([ax, ay], [bx, by], [cx, cy]) = (place(a, w), place(b, w), place(c, w));
            let (u, v) = ([ax.sub(bx), ay.sub(by)], [cx.sub(bx), cy.sub(by)]);
            let value = if dot {
                u[0].mul(v[0]).add(u[1].mul(v[1]))
            } else {
                u[0].mul(v[1]).sub(u[1].mul(v[0]))
            };
            value.value()
        };
        zeros(f, -c1.value() / (2. * c2.value()), hi)
    }

    /// The first events by brute force, worked out on their own for the
    /// search to be checked against: every edge that vanishes, and the first
    /// width at which each corner lies on each edge it does not belong to.
    /// A corner on an edge is not a contact where it is at the point that
    /// edge vanishes to, or that an edge at the end of it vanishes to, at the
    /// width it does: the corner is part of that collapse. The corner's place
    /// at the collapse's width decides; the width the corner was found on the
    /// edge at only says which passage it was (a corner passing through a
    /// point is a double zero, found to about 1e-8). Every collapse, and the
    /// first contact of each corner with each edge, earliest first.
    fn by_pairs(rings: &[Vec<Path>], limit: f64) -> Vec<(f64, Event)> {
        let corner = |r: usize, i: usize| rings[r][i % rings[r].len()];
        let mut events = vec![];
        // Each edge that vanishes to a point, by ring and first corner: the
        // width, the point, and its first corner.
        let mut point: HashMap<(usize, usize), (f64, DVec2, Path)> = HashMap::new();
        for (r, ring) in rings.iter().enumerate() {
            for i in 0..ring.len() {
                let (a, b) = (corner(r, i), corner(r, i + 1));
                let first = b.o - a.o;
                // Its length along its first direction, times that length.
                let (left, loses) = (first.length_squared(), -(b.d - a.d).dot(first));
                if loses <= 0. {
                    continue;
                }
                let w = left / loses;
                if w <= limit {
                    events.push((w, Event::Collapse(r, i)));
                }
                let (x, y) = (a.at(w), b.at(w));
                if (x - y).length() <= 1e-9 * (first.length() + w * (b.d - a.d).length()) {
                    point.insert((r, i), (w, 0.5 * (x + y), a));
                }
            }
        }
        for (r, ring) in rings.iter().enumerate() {
            for (k, &m) in ring.iter().enumerate() {
                for (s, edges) in rings.iter().enumerate() {
                    let n = edges.len();
                    for i in 0..n {
                        if r == s && (k == i || k == (i + 1) % n) {
                            continue;
                        }
                        let (p, q) = (corner(s, i), corner(s, i + 1));
                        // Widths at which `m` is at a point the edge, the
                        // one before it or the one after it vanishes to.
                        let passes: Vec<f64> = [i, (i + n - 1) % n, (i + 1) % n]
                            .into_iter()
                            .filter_map(|e| point.get(&(s, e)))
                            .filter(|&&(w, x, c)| {
                                let scale = (m.o - c.o).length() + w * (m.d - c.d).length();
                                (m.at(w) - x).length() <= 1e-9 * scale
                            })
                            .map(|&(w, ..)| w)
                            .collect();
                        // Where m is on the line through p and q: twice the
                        // area of p, q, m is zero. If it is on that line
                        // throughout, where it reaches p or q.
                        let c = coefficients(q, p, m, false).map(Twice::value);
                        let size = ((q.o - p.o).length() + limit * (q.d - p.d).length())
                            * ((m.o - p.o).length() + limit * (m.d - p.d).length());
                        let straight = c[0].abs() + limit * c[1].abs() + limit * limit * c[2].abs() <= 1e-12 * size;
                        let mut widths = if straight {
                            let mut ends = sign_changes(m, p, q, true, limit);
                            ends.extend(sign_changes(m, q, p, true, limit));
                            ends
                        } else {
                            sign_changes(q, p, m, false, limit)
                        };
                        widths.sort_by(f64::total_cmp);
                        let on = widths.into_iter().find(|&w| {
                            if w <= 1e-12 * limit || passes.iter().any(|&x| (w - x).abs() <= 1e-6 * x) {
                                return false;
                            }
                            let (x, y, z) = (p.at(w), q.at(w), m.at(w));
                            let t = (z - x).dot(y - x) / (y - x).length_squared();
                            (-1e-9..=1. + 1e-9).contains(&t)
                        });
                        if let Some(w) = on {
                            events.push((w, Event::Contact(r, k, s, i)));
                        }
                    }
                }
            }
        }
        events.sort_by(|a, b| a.0.total_cmp(&b.0));
        events
    }

    /// The brute force's first events: all within a relative 1e-9 of the
    /// earliest.
    fn first_by_pairs(rings: &[Vec<Path>], limit: f64) -> Vec<(f64, Event)> {
        let mut events = by_pairs(rings, limit);
        if let Some(&(first, _)) = events.first() {
            events.retain(|e| e.0 <= first * (1. + 1e-9));
        }
        events
    }

    /// Whether the search agrees with the brute force (every event it
    /// finds, `slow`): its first event is one of the brute force's first,
    /// at the same width to a relative 1e-9, and every other contact it
    /// lists (those at once with its first, within a relative `AT_ONCE`)
    /// is one the brute force finds, to twice that. A contact is the same
    /// if it is the same corner on the same edge, or on the edge before it:
    /// a corner arriving at the corner between two edges meets both, and
    /// the two searches may tell which apart differently that near. A
    /// listed contact may also be a corner at the edge's first corner, by
    /// 1e-9 of how far the two travelled: the search's corner meeting a
    /// corner, which a corner passing that close outside the edge's end is
    /// to that precision.
    fn agrees(rings: &[Vec<Path>], fast: &[(f64, Event)], slow: &[(f64, Event)]) -> Result<(), String> {
        let same = |(w, e): (f64, Event), among: &[(f64, Event)], within: f64| {
            among.iter().any(|&(x, f)| {
                (w - x).abs() <= within * x
                    && match (e, f) {
                        (Event::Contact(r, k, s, i), Event::Contact(a, b, c, j)) => {
                            (a, b, c) == (r, k, s) && (j == i || (j + 1) % rings[s].len() == i)
                        }
                        _ => e == f,
                    }
            })
        };
        let meets = |w: f64, e: Event| match e {
            Event::Contact(r, k, s, i) => {
                let (c, e) = (rings[r][k], rings[s][i]);
                let travel = (c.o - e.o).length() + w * (c.d - e.d).length();
                (c.at(w) - e.at(w)).length() <= 1e-9 * travel
            }
            Event::Collapse(..) => false,
        };
        let first: Vec<_> = slow
            .iter()
            .take_while(|e| e.0 <= slow[0].0 * (1. + 1e-9))
            .copied()
            .collect();
        match fast.first() {
            None if slow.is_empty() => return Ok(()),
            None => return Err(format!("no event; brute force has {first:?}")),
            Some(&e) if !same(e, &first, 1e-9) => {
                return Err(format!("first event {e:?}; brute force has {first:?}"));
            }
            _ => {}
        }
        for &(w, e) in fast {
            if matches!(e, Event::Contact(..)) && !same((w, e), slow, 2e-9) && !meets(w, e) {
                return Err(format!("contact {:?}; brute force has {first:?}", (w, e)));
            }
        }
        Ok(())
    }

    /// A regular `n`-gon of unit circumradius, or with `star` > 0 a
    /// regular star of `n` points whose inner corners lie at that radius,
    /// inset on every side. Every side's line touches one circle, so the
    /// outline shrinks to its centre, every path meeting every other there.
    fn tangential(n: usize, star: f64) -> Vec<Path> {
        let corners = if star > 0. { 2 * n } else { n };
        let o: Vec<DVec2> = (0..corners)
            .map(|c| {
                let a = std::f64::consts::TAU * c as f64 / corners as f64;
                let r = if star > 0. && c % 2 == 1 { star } else { 1. };
                DVec2::new(a.cos(), a.sin()) * r
            })
            .collect();
        inset(&o, &vec![1.; corners]).unwrap()
    }

    /// A fan over a ring of `n` corners from one point inside, numbered
    /// after them: the triangulation a cap about its centre has.
    fn fan(n: usize) -> Vec<[usize; 3]> {
        (0..n).map(|i| [n, i, (i + 1) % n]).collect()
    }

    /// A unit square inset on every side collapses at half its width, all
    /// four edges at once.
    #[test]
    fn a_square_collapses_at_half_width() {
        let events = events(&[square([true; 4])], None, 1.).unwrap();
        // All four edges collapse at once; the corners meet there too, in
        // those collapses.
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e.1, Event::Collapse(..)))
                .count(),
            4,
            "{events:?}"
        );
        for (w, _) in events {
            assert!((w - 0.5).abs() < 1e-12);
        }
        assert!(
            super::events(&[square([true; 4])], None, 0.49)
                .unwrap()
                .is_empty()
        );
    }

    /// Inset on the bottom only, the bottom edge's corners slide up the
    /// sides: the bottom edge meets the top edge at width one.
    #[test]
    fn a_front_meets_the_far_edge() {
        let events = events(&[square([true, false, false, false])], None, 2.).unwrap();
        assert!(!events.is_empty());
        assert!((events[0].0 - 1.).abs() < 1e-12, "{events:?}");
        assert!(
            super::events(&[square([true, false, false, false])], None, 0.99)
                .unwrap()
                .is_empty()
        );
    }

    /// Audit 374. A regular polygon and a regular star, each a cap fanned
    /// about its centre, inset far past their middles: every edge collapses
    /// at once at the centre, and nothing meets anything before. The search
    /// takes one step per corner to remove the centre and one per triangle
    /// left, with no flip as the outline shrinks. The box sweep it replaces
    /// examined about twice the square of the sides here, as every corner's
    /// path crosses every other's box near the centre.
    #[test]
    fn an_outline_converging_on_its_centre_takes_steps_in_proportion() {
        for star in [0., 0.5] {
            for n in [64, 1024, 4096] {
                let ring = tangential(n, star);
                let corners = ring.len();
                // The distance from the centre to every side's line.
                let reach = {
                    let (a, b) = (ring[0].o, ring[1].o);
                    a.perp_dot(b - a).abs() / (b - a).length()
                };
                let triangles = fan(corners);
                let ((events, afresh), steps, _) = work::count(|| {
                    let found = events(&[ring], Some((&[DVec2::ZERO], &triangles)), 3.).unwrap();
                    (found, work::AFRESH.with(std::cell::Cell::get))
                });
                assert_eq!(afresh, 0, "{n} points, star {star}");
                assert_eq!(events.len(), corners, "{n} points, star {star}");
                for (w, event) in events {
                    assert!(matches!(event, Event::Collapse(..)), "{event:?}");
                    assert!((w - reach).abs() < 1e-9 * reach, "{w} against {reach}");
                }
                // Removing the fan and scheduling its triangles takes about two
                // steps per corner. Rounded paths can also flip diagonals
                // shortly before they converge.
                assert!(
                    steps <= 3 * corners as u64,
                    "{steps} steps for {n} points, star {star}"
                );
            }
        }
    }

    /// A reflex corner of an L reaches the far edge of the L's short arm.
    #[test]
    fn a_reflex_corner_meets_a_far_edge() {
        // L: (0,0) (3,0) (3,1) (1,1) (1,3) (0,3); inset every side.
        let o = [[0., 0.], [3., 0.], [3., 1.], [1., 1.], [1., 3.], [0., 3.]].map(DVec2::from_array);
        let ring = inset(&o, &[1.; 6]).unwrap();
        let events = events(&[ring], None, 1.).unwrap();
        // Each arm is one unit thick: its two long edges meet at width 0.5.
        assert!((events[0].0 - 0.5).abs() < 1e-9, "{events:?}");
    }

    /// Two squares joined by a thin bar, inset only along the bar: the
    /// bar's sides close on each other before any edge collapses, so the
    /// first event is a contact, found across the bar's triangles.
    #[test]
    fn a_closing_bar_is_a_contact() {
        // Bar from x = 1 to 3, y in [0.9, 1.1]; squares [0,1]^2 and [3,4]x[0,2].
        let o = [
            [0., 0.],
            [1., 0.],
            [1., 0.9],
            [3., 0.9],
            [3., 0.],
            [4., 0.],
            [4., 2.],
            [3., 2.],
            [3., 1.1],
            [1., 1.1],
            [1., 2.],
            [0., 2.],
        ]
        .map(DVec2::from_array);
        let mut speed = [0.; 12];
        speed[2] = 1.;
        speed[8] = 1.;
        let ring = inset(&o, &speed).unwrap();
        let events = events(std::slice::from_ref(&ring), None, 1.).unwrap();
        assert!((events[0].0 - 0.1).abs() < 1e-9, "{events:?}");
        assert!(matches!(events[0].1, Event::Contact(..)), "{events:?}");
        let rings = [ring];
        agrees(&rings, &events, &by_pairs(&rings, 1.)).unwrap();
        let slow = first_by_pairs(&rings, 1.);
        // The same first width as the brute force, exactly, though the two
        // find it by different arithmetic: the search polishes its root on
        // the corners' places there, the brute force brackets it to the
        // last place at twice the precision.
        assert_eq!(slow.first().map(|e| e.0), Some(events[0].0), "{slow:?}");
    }

    /// A square face around a square hole, both inset: the outer and the
    /// hole fronts meet at once along all four sides, and the contacts
    /// there are the events, not the corners crossing each other after.
    #[test]
    fn outer_and_hole_fronts_meet() {
        let outer = [[-2., -2.], [2., -2.], [2., 2.], [-2., 2.]].map(DVec2::from_array);
        // The hole runs clockwise, the face on its left.
        let hole = [[-1., -1.], [-1., 1.], [1., 1.], [1., -1.]].map(DVec2::from_array);
        let rings = [
            inset(&outer, &[1.; 4]).unwrap(),
            inset(&hole, &[1.; 4]).unwrap(),
        ];
        let events = events(&rings, None, 1.).unwrap();
        assert!(!events.is_empty());
        for (w, event) in &events {
            assert!((w - 0.5).abs() < 1e-9, "{events:?}");
            assert!(matches!(event, Event::Contact(..)), "{events:?}");
        }
        assert!(super::events(&rings, None, 0.499).unwrap().is_empty());
    }

    /// Audit 382. A contact and an unrelated collapse within a millionth of
    /// each other, or a millionth of a millionth, are ordered by width: the
    /// earlier is the first event, whichever it is. The search used to stop
    /// a millionth short of the first collapse anywhere on the face, so a
    /// contact just before it went unseen and the collapse was named. `rings` gives the outline
    /// with its collapse at `collapse` times the contact's width.
    fn close_call(rings: impl Fn(f64) -> Vec<Vec<Path>>, contact: f64, name: &str) {
        for gap in [5e-7, -5e-7, 3e-9, -3e-9, 1e-12, -1e-12] {
            let rings = rings(1. + gap);
            let found = events(&rings, None, 2. * contact).unwrap();
            let (w, event) = found[0];
            if gap > 0. {
                assert!(matches!(event, Event::Contact(..)), "{name} {gap}: {found:?}");
                assert!((w - contact).abs() <= 1e-14 * contact, "{name} {gap}: {found:?}");
                // Every contact listed is at that width (or within the
                // relative 1e-9 at which flattenings happen at once); the
                // collapse after it is still listed.
                assert!(
                    found.iter().all(|e| matches!(e.1, Event::Collapse(..)) || e.0 - w <= 1e-9 * w),
                    "{name} {gap}: {found:?}"
                );
                assert!(
                    found.iter().any(|e| matches!(e.1, Event::Collapse(..))),
                    "{name} {gap}: {found:?}"
                );
            } else {
                assert!(
                    (w - contact * (1. + gap)).abs() <= 1e-14 * contact,
                    "{name} {gap}: {found:?}"
                );
                assert!(
                    found.iter().any(|e| matches!(e.1, Event::Collapse(..)) && e.0 == w),
                    "{name} {gap}: {found:?}"
                );
                // The contact after it is not listed, unless at once with
                // it. (Where the vanishing edge's neighbours are parallel
                // they meet as it vanishes, and those contacts are listed
                // with it, at its width.)
                assert!(
                    found.iter().all(|e| matches!(e.1, Event::Collapse(..)) || e.0 - w <= 1e-9 * w),
                    "{name} {gap}: {found:?}"
                );
            }
            agrees(&rings, &found, &by_pairs(&rings, 2. * contact)).unwrap_or_else(|e| panic!("{name} {gap}: {e}"));
        }
    }

    /// The closing bar, its sides meeting at width 0.1, with the bottom of
    /// the left square shrinking from both ends to vanish at `scale` times
    /// that: a short edge two corners from the bar, sharing none of its
    /// corners.
    #[test]
    fn a_closing_bar_beside_a_vanishing_edge() {
        close_call(
            |scale| {
                let o = [
                    [0., 0.],
                    [1., 0.],
                    [1., 0.9],
                    [3., 0.9],
                    [3., 0.],
                    [4., 0.],
                    [4., 2.],
                    [3., 2.],
                    [3., 1.1],
                    [1., 1.1],
                    [1., 2.],
                    [0., 2.],
                ]
                .map(DVec2::from_array);
                let mut speed = [0.; 12];
                // The bottom edge, length 1, loses 10 / scale per width.
                speed[11] = 5. / scale;
                speed[1] = 5. / scale;
                speed[2] = 1.;
                speed[8] = 1.;
                vec![inset(&o, &speed).unwrap()]
            },
            0.1,
            "bar",
        );
    }

    /// A hole front reaching the outer front at width 0.5, with a chamfer
    /// across the far corner of the outer vanishing at `scale` times that:
    /// two rings, the collapse on the other side of the face.
    #[test]
    fn a_hole_front_and_a_remote_chamfer() {
        close_call(
            |scale| {
                // Every side insets at one: a chamfer at 45 degrees between
                // two right-angle sides loses 2 tan(22.5 degrees) of its
                // length per width.
                let shrink = 2. * (std::f64::consts::PI / 8.).tan();
                let c = 0.5 * scale * shrink / std::f64::consts::SQRT_2;
                let outer = [
                    [-2., -2.],
                    [2., -2.],
                    [2., 2.],
                    [-2. + c, 2.],
                    [-2., 2. - c],
                ]
                .map(DVec2::from_array);
                // Clockwise; its right side, at x = 1, meets the outer's at
                // x = 2 at width 0.5; every other gap is wider.
                let hole = [[0., -0.5], [0., 0.5], [1., 0.5], [1., -0.5]].map(DVec2::from_array);
                vec![inset(&outer, &[1.; 5]).unwrap(), inset(&hole, &[1.; 4]).unwrap()]
            },
            0.5,
            "hole",
        );
    }

    /// A regular `n`-gon, its sides' lines touching the unit circle and all
    /// inset at one, shrinking to its centre at width 1, every edge
    /// vanishing there; around a still regular `n`-gon hole, its corners
    /// facing the middles of the outer sides at `reach` from the centre,
    /// all moved `shift` further towards side 0. The hole's corner facing
    /// side 0 (its last, as it runs clockwise) meets it at width
    /// 1 - reach - shift, before any other contact (the hole's other
    /// corners at 1 - reach - shift cos(2 pi j / n), the outer corners on
    /// the hole's sides later still) and before the collapse at 1.
    fn hole_at_a_vanishing_point(n: usize, reach: f64, shift: f64) -> Vec<Vec<Path>> {
        let turn = |a: f64| DVec2::new(a.cos(), a.sin());
        let step = std::f64::consts::TAU / n as f64;
        let outer: Vec<DVec2> = (0..n)
            .map(|c| turn(step * c as f64) / (step / 2.).cos())
            .collect();
        let towards = turn(step / 2.) * shift;
        let hole: Vec<DVec2> = (0..n)
            .rev()
            .map(|j| turn(step * (j as f64 + 0.5)) * reach + towards)
            .collect();
        vec![inset(&outer, &vec![1.; n]).unwrap(), inset(&hole, &vec![0.; n]).unwrap()]
    }

    /// Audit 390. An outline shrinking to a point around a small hole: the
    /// hole's corner meets the inside of an outer edge a little before that
    /// edge vanishes. Every triangle that sees the contact has an outer
    /// corner, whose edges all vanish at width 1, so the search used to
    /// take each for the collapse and named the collapse. The contact is
    /// named, at its width, for gaps from half a millionth down to a fiftieth
    /// of one, on three shapes.
    #[test]
    fn a_hole_reaching_an_edge_as_the_outline_vanishes() {
        for n in [3, 4, 6] {
            for gap in [5e-7, 1e-7, 2e-8] {
                let rings = hole_at_a_vanishing_point(n, 0.75 * gap, 0.25 * gap);
                let found = events(&rings, None, 2.).unwrap();
                let (w, event) = found[0];
                assert_eq!(event, Event::Contact(1, n - 1, 0, 0), "{n} {gap}: {found:?}");
                assert!((w - (1. - gap)).abs() <= 1e-14, "{n} {gap}: {found:?}");
                // The collapses after it are still listed, every one.
                let collapses: Vec<f64> = found
                    .iter()
                    .filter(|e| matches!(e.1, Event::Collapse(..)))
                    .map(|e| e.0)
                    .collect();
                assert_eq!(collapses.len(), n, "{n} {gap}: {found:?}");
                assert!(collapses.iter().all(|c| (c - 1.).abs() <= 1e-14), "{found:?}");
                agrees(&rings, &found, &by_pairs(&rings, 2.)).unwrap_or_else(|e| panic!("{n} {gap}: {e}"));
            }
        }
    }

    /// Audit 400. The hole hits the interior at 1 - gap. At this separation
    /// the diagnostic treats the shrinking edge as already collapsed.
    #[test]
    fn triangle_hole_within_collapse_resolution() {
        let gap = 5e-10;
        let rings = hole_at_a_vanishing_point(3, 0.75 * gap, 0.25 * gap);
        let (width, event) = events(&rings, None, 2.).unwrap()[0];
        assert_eq!(event, Event::Collapse(0, 0));
        assert!((width - 1.).abs() <= 1e-14, "{width}");
    }

    /// The same class at random, against the brute force: a regular
    /// outline of random turn shrinking to its centre, around a random
    /// star-shaped hole near the centre, from a ten millionth to a
    /// hundredth of the outline's size (features much nearer than that to
    /// each other at random come within `AT_ONCE` of one point, where the
    /// two searches may differ on which feature they name), its sides held
    /// or moving slowly;
    /// and some with no hole, which collapse at the centre. Every contact
    /// the search lists is checked, not only the first event.
    #[test]
    fn the_first_event_matches_near_a_vanishing_point() {
        let mut state = 0x6a09_e667_f3bc_c909u64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let turn = |a: f64| DVec2::new(a.cos(), a.sin());
        let (mut cases, mut contacts, mut collapses) = (0, 0, 0);
        while cases < 3000 {
            let n = 3 + (random() * 8.) as usize;
            let step = std::f64::consts::TAU / n as f64;
            let spin = random() * step;
            let outer: Vec<DVec2> = (0..n)
                .map(|c| turn(spin + step * c as f64) / (step / 2.).cos())
                .collect();
            let mut rings = vec![inset(&outer, &vec![1.; n]).unwrap()];
            if random() < 0.8 {
                let m = 3 + (random() * 6.) as usize;
                // Half the holes, from a ten millionth to a millionth of the
                // outline, at about their own size from the centre: the
                // outline meets them within a millionth of vanishing. The
                // others up to a hundredth, anywhere near the centre.
                let close = random() < 0.5;
                let size = if close {
                    10f64.powf(-7. + random())
                } else {
                    10f64.powf(-6. + 4. * random())
                };
                let off = if close { 2. * size } else { 0.3 };
                let centre = turn(random() * std::f64::consts::TAU) * (off * random());
                let mut angles: Vec<f64> = (0..m)
                    .map(|c| (c as f64 + 0.4 * random()) * std::f64::consts::TAU / m as f64)
                    .collect();
                angles.reverse();
                let hole: Vec<DVec2> = angles
                    .into_iter()
                    .map(|a| centre + turn(a) * size * (0.5 + 0.5 * random()))
                    .collect();
                // Moving sides as fast as the hole is wide: its own edges
                // vanish at widths about one.
                let speed: Vec<f64> = (0..m)
                    .map(|_| if random() < 0.5 { 0. } else { size * random() })
                    .collect();
                match inset(&hole, &speed) {
                    Some(ring) => rings.push(ring),
                    None => continue,
                }
            }
            cases += 1;
            let limit = 0.9 + 0.6 * random();
            let all = events(&rings, None, limit).unwrap_or_else(|e| panic!("case {cases}: {e}: {rings:?}"));
            match all.first() {
                Some((_, Event::Contact(..))) => contacts += 1,
                Some((_, Event::Collapse(..))) => collapses += 1,
                None => {}
            }
            if let Err(e) = agrees(&rings, &all, &by_pairs(&rings, limit)) {
                panic!("case {cases}: {e}, limit {limit}: {rings:?}");
            }
        }
        assert!(contacts > 1000 && collapses > 200, "{contacts} contacts, {collapses} collapses");
    }

    /// The triangulation finds the first event the exhaustive search finds,
    /// on random star-shaped faces with and without a hole, each side inset
    /// or held.
    #[test]
    fn the_first_event_matches_the_exhaustive_search() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        // Star-shaped about the origin: corners at jittered even angles, so
        // no gap reaches half a turn, at radii in [low, high].
        let star =
            |random: &mut dyn FnMut() -> f64, n: usize, low: f64, high: f64, clockwise: bool| {
                let mut angles: Vec<f64> = (0..n)
                    .map(|c| (c as f64 + 0.4 * random()) * std::f64::consts::TAU / n as f64)
                    .collect();
                if clockwise {
                    angles.reverse();
                }
                angles
                    .into_iter()
                    .map(|a| DVec2::new(a.cos(), a.sin()) * (low + (high - low) * random()))
                    .collect::<Vec<DVec2>>()
            };
        let (mut cases, mut contacts) = (0, 0);
        while cases < 4000 {
            // With five corners or more, the outer stays 0.19 from the
            // origin, clear of a hole within 0.15 of it.
            let n = 3 + (random() * 30.) as usize;
            let mut rings_o = vec![star(&mut random, n, 0.3, 1., false)];
            if n >= 5 && random() < 0.4 {
                let m = 3 + (random() * 8.) as usize;
                rings_o.push(star(&mut random, m, 0.05, 0.15, true));
            }
            let mut rings = vec![];
            for o in &rings_o {
                let speed: Vec<f64> = (0..o.len())
                    .map(|_| if random() < 0.75 { 1. } else { 0. })
                    .collect();
                match inset(o, &speed) {
                    Some(ring) => rings.push(ring),
                    None => break,
                }
            }
            if rings.len() != rings_o.len() {
                continue;
            }
            cases += 1;
            let limit = 0.02 + random();
            let all = events(&rings, None, limit).unwrap_or_else(|e| panic!("{e}: {rings:?}"));
            let fast = all.first().copied();
            // Without a hole the origin is inside, and every corner sees it:
            // the fan from it is the face's own triangulation.
            if rings.len() == 1 {
                let triangles = fan(rings[0].len());
                let (own, afresh) = work::count(|| {
                    let found = events(&rings, Some((&[DVec2::ZERO], &triangles)), limit).unwrap();
                    (found, work::AFRESH.with(std::cell::Cell::get))
                })
                .0;
                assert_eq!(afresh, 0, "case {cases}: {rings:?}");
                let same = match (own.first(), fast) {
                    (None, None) => true,
                    (Some(a), Some(b)) => (a.0 - b.0).abs() <= 1e-9 * b.0,
                    _ => false,
                };
                assert!(
                    same,
                    "case {cases}: {:?} from the fan, {fast:?} afresh: {rings:?}",
                    own.first()
                );
            }
            if let Some((_, Event::Contact(..))) = fast {
                contacts += 1;
            }
            if let Err(e) = agrees(&rings, &all, &by_pairs(&rings, limit)) {
                panic!("case {cases}: {e}, limit {limit}: {rings:?}");
            }
        }
        // Enough of the cases end on a contact to test the flips.
        assert!(contacts > 200, "{contacts} contacts");
    }

    /// The same on step outlines of whole units, where many corners meet
    /// many edges at one width and triangles flatten at once.
    #[test]
    fn the_first_event_matches_on_square_steps() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut random = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut contacts = 0;
        for case in 0..3000 {
            // Columns of whole widths and heights, no two neighbours level.
            let columns = 2 + random(8) as usize;
            let mut heights: Vec<f64> = vec![];
            while heights.len() < columns {
                let h = 1. + random(4) as f64;
                if heights.last() != Some(&h) {
                    heights.push(h);
                }
            }
            let mut o = vec![DVec2::ZERO, DVec2::new(columns as f64, 0.)];
            for c in (0..columns).rev() {
                o.push(DVec2::new(c as f64 + 1., heights[c]));
                o.push(DVec2::new(c as f64, heights[c]));
            }
            let speed: Vec<f64> = (0..o.len()).map(|_| (random(4) > 0) as u8 as f64).collect();
            let ring = inset(&o, &speed).unwrap();
            let limit = 0.1 * (1 + random(20)) as f64;
            let all = events(std::slice::from_ref(&ring), None, limit)
                .unwrap_or_else(|e| panic!("{e}: {o:?} {speed:?}"));
            let fast = all.first().copied();
            if let Some((_, Event::Contact(..))) = fast {
                contacts += 1;
            }
            let rings = std::slice::from_ref(&ring);
            if let Err(e) = agrees(rings, &all, &by_pairs(rings, limit)) {
                panic!("case {case}: {e}, limit {limit}: {o:?} {speed:?}");
            }
        }
        assert!(contacts > 40, "{contacts} contacts");
    }
}
