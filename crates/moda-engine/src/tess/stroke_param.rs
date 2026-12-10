//! Stroke gradient coordinates (E8.18): Illustrator's "Apply gradient along
//! stroke" and "Apply gradient across stroke".
//!
//! Every stroke vertex of a body's tessellation gets `(along, across)`:
//!
//! - `along` — the arc length of the vertex's closest point on the path's
//!   centreline, as a fraction of its sub-path's length (each sub-path runs
//!   0 → 1 from its start, as Illustrator's compound paths do). On a closed
//!   sub-path, a triangle straddling the start/end seam has its low values
//!   lifted by 1 so it interpolates through the seam. All three values are
//!   then negated to mark the seam triangle. Paint decodes the sign before
//!   wrapping the seam, whose hard edge lies at the closed path's start.
//! - `across` — 0 on the stroke's left edge (walking the path's direction),
//!   1 on its right, measured against the stroke's own extent at that arc
//!   length: the signed perpendicular offsets of the tessellation's vertices,
//!   binned along the path. So an inside / outside aligned stroke spans its
//!   one side, and a variable-width stroke (width profile, taper, brush
//!   outline) stretches the ramp over its local width, as Illustrator does.
//!
//! The coordinates ride a third vertex stream (`TessellatedGeometry::
//! stroke_uv`), consumed by along/across gradients and programmed paints.
//! Fill vertices carry zeros.

use super::moda_engine_path_types::PathCmd;
use super::{Contour, PathClosure, PathContours};
use crate::seams::TessellatedGeometry;

/// One flattened sub-path of the centreline.
#[derive(Debug, Clone)]
struct Sub {
    pts: Vec<[f64; 2]>,
    /// Arc length at each point.
    cum: Vec<f64>,
    closed: bool,
}

impl Sub {
    fn len(&self) -> f64 {
        *self.cum.last().unwrap_or(&0.0)
    }
}

/// The path's centreline, flattened.
#[derive(Debug, Clone, Default)]
pub struct Centerline {
    subs: Vec<Sub>,
}

fn cubic(
    p0: [f64; 2],
    c1: [f64; 2],
    c2: [f64; 2],
    p1: [f64; 2],
    tol: f64,
    out: &mut Vec<[f64; 2]>,
) {
    // Enough pieces that the chord error (≈ control-polygon deviation / 8·n²) stays under `tol`.
    let dev = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        let x = a[0] - 2.0 * b[0] + c[0];
        let y = a[1] - 2.0 * b[1] + c[1];
        x.hypot(y)
    };
    let d = dev(p0, c1, c2).max(dev(c1, c2, p1));
    let n = ((d * 0.75 / tol.max(1e-6)).sqrt().ceil() as usize).clamp(1, 512);
    for i in 1..=n {
        let t = i as f64 / n as f64;
        let u = 1.0 - t;
        let (a, b, c, e) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
        out.push([
            a * p0[0] + b * c1[0] + c * c2[0] + e * p1[0],
            a * p0[1] + b * c1[1] + c * c2[1] + e * p1[1],
        ]);
    }
}

/// Flatten each contour of the drawn outline (in node-local pixels) to within
/// `tol`, retaining its own length and seam for the stroke gradient.
pub fn centerline<'a>(cmds: &'a [PathCmd], closure: impl Into<PathClosure<'a>>, tol: f64) -> Centerline {
    let subs = PathContours::new(cmds, closure).iter()
        .filter_map(|contour| flatten_contour(contour, tol))
        .collect();
    Centerline { subs }
}

fn flatten_contour(Contour { points, closed }: Contour<'_>, tol: f64) -> Option<Sub> {
    let mut pts: Vec<[f64; 2]> = Vec::new();
    for cmd in points {
        let last = pts.last().copied();
        match *cmd {
            PathCmd::Move { x, y } | PathCmd::Line { x, y } => pts.push([x, y]),
            PathCmd::Curve { x, y, cp1, cp2 } => match last {
                Some(p0) => cubic(p0, [cp1.0, cp1.1], [cp2.0, cp2.1], [x, y], tol, &mut pts),
                None => pts.push([x, y]),
            },
            PathCmd::Quadratic { x, y, cp } => match last {
                Some(p0) => {
                    let c1 = [
                        p0[0] + 2.0 / 3.0 * (cp.0 - p0[0]),
                        p0[1] + 2.0 / 3.0 * (cp.1 - p0[1]),
                    ];
                    let c2 = [x + 2.0 / 3.0 * (cp.0 - x), y + 2.0 / 3.0 * (cp.1 - y)];
                    cubic(p0, c1, c2, [x, y], tol, &mut pts);
                }
                None => pts.push([x, y]),
            },
            PathCmd::Arc {
                x,
                y,
                rx,
                ry,
                x_axis_rotation,
                large_arc,
                sweep,
            } => match last {
                Some(p0) => {
                    let arc = super::arc::ArcParams {
                        x,
                        y,
                        rx,
                        ry,
                        x_axis_rotation,
                        large_arc,
                        sweep,
                    };
                    let beziers = super::arc::arc_to_beziers(p0[0], p0[1], &arc);
                    if beziers.is_empty() {
                        pts.push([x, y]);
                    }
                    let mut from = p0;
                    for b in beziers {
                        cubic(from, b.cp1, b.cp2, b.end, tol, &mut pts);
                        from = b.end;
                    }
                }
                None => pts.push([x, y]),
            },
        }
    }
    if pts.len() < 2 {
        return None;
    }
    if closed && pts.first() != pts.last() {
        pts.push(pts[0]);
    }
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0);
    let mut acc = 0.0;
    for pair in pts.windows(2) {
        acc += (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]);
        cum.push(acc);
    }
    Some(Sub { pts, cum, closed })
}

/// One centreline segment, for the nearest-point search.
#[derive(Debug, Clone, Copy)]
struct Seg {
    a: [f64; 2],
    b: [f64; 2],
    sub: usize,
    /// Arc length at `a`.
    s0: f64,
}

/// A vertex's closest centreline point: sub-path, arc length, signed
/// perpendicular offset (> 0 on the right of the path's direction, y down).
#[derive(Debug, Clone, Copy)]
struct Foot {
    sub: usize,
    s: f64,
    d: f64,
}

/// Bounding-volume hierarchy with one leaf entry per segment.
struct SegmentIndex {
    segs: Vec<Seg>,
    nodes: Vec<SegmentNode>,
}

struct SegmentNode {
    bounds: [f64; 4],
    span: std::ops::Range<usize>,
    children: Option<[usize; 2]>,
}

impl SegmentIndex {
    fn new(line: &Centerline) -> Option<Self> {
        let mut segs = Vec::new();
        for (sub, path) in line.subs.iter().enumerate() {
            for (points, &s0) in path.pts.windows(2).zip(&path.cum) {
                segs.push(Seg { a: points[0], b: points[1], sub, s0 });
            }
        }
        if segs.is_empty() {
            return None;
        }
        let mut nodes = Vec::new();
        Self::build(&mut segs, &mut nodes, 0);
        Some(Self { segs, nodes })
    }

    fn build(segs: &mut [Seg], nodes: &mut Vec<SegmentNode>, start: usize) -> usize {
        let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        let mut centers = bounds;
        for seg in segs.iter() {
            for p in [seg.a, seg.b] {
                for axis in 0..2 {
                    bounds[axis] = bounds[axis].min(p[axis]);
                    bounds[axis + 2] = bounds[axis + 2].max(p[axis]);
                }
            }
            for axis in 0..2 {
                let middle = seg.a[axis].midpoint(seg.b[axis]);
                centers[axis] = centers[axis].min(middle);
                centers[axis + 2] = centers[axis + 2].max(middle);
            }
        }
        let index = nodes.len();
        nodes.push(SegmentNode { bounds, span: start..start + segs.len(), children: None });
        if segs.len() > 8 {
            let axis = usize::from(centers[3] - centers[1] > centers[2] - centers[0]);
            let middle = |s: &Seg| s.a[axis].midpoint(s.b[axis]);
            let mid = segs.len() / 2;
            segs.select_nth_unstable_by(mid, |a, b| middle(a).total_cmp(&middle(b)));
            let (left, right) = segs.split_at_mut(mid);
            let left = Self::build(left, nodes, start);
            let right = Self::build(right, nodes, start + mid);
            nodes[index].children = Some([left, right]);
        }
        index
    }

    fn box_distance(&self, index: usize, [x, y]: [f64; 2]) -> f64 {
        let [x0, y0, x1, y1] = self.nodes[index].bounds;
        (x0 - x).max(x - x1).max(0.0).hypot((y0 - y).max(y - y1).max(0.0))
    }

    fn visit(
        &self,
        index: usize,
        p: [f64; 2],
        limit: &mut f64,
        emit: &mut impl FnMut(f64, Foot, &mut f64),
    ) {
        if self.box_distance(index, p) > *limit {
            return;
        }
        if let Some([a, b]) = self.nodes[index].children {
            let (near, far) = if self.box_distance(a, p) <= self.box_distance(b, p) {
                (a, b)
            } else {
                (b, a)
            };
            self.visit(near, p, limit, emit);
            self.visit(far, p, limit, emit);
        } else {
            for i in self.nodes[index].span.clone() {
                let (distance, foot) = self.foot_on(i, p);
                if distance <= *limit {
                    emit(distance, foot, limit);
                }
            }
        }
    }

    fn foot_on(&self, i: usize, p: [f64; 2]) -> (f64, Foot) {
        let s = &self.segs[i];
        let (dx, dy) = (s.b[0] - s.a[0], s.b[1] - s.a[1]);
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 0.0 {
            (((p[0] - s.a[0]) * dx + (p[1] - s.a[1]) * dy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (qx, qy) = (s.a[0] + dx * t, s.a[1] + dy * t);
        let dist = (p[0] - qx).hypot(p[1] - qy);
        let len = len2.sqrt();
        // Perpendicular offset against the segment's direction (cross product), so a cap vertex past an
        // end measures across the stroke, not along it.
        let d = if len > 0.0 {
            (dx * (p[1] - s.a[1]) - dy * (p[0] - s.a[0])) / len
        } else {
            dist
        };
        (
            dist,
            Foot {
                sub: s.sub,
                s: s.s0 + len * t,
                d,
            },
        )
    }

    fn closest(&self, p: [f64; 2]) -> (f64, Foot) {
        let mut best = f64::INFINITY;
        let mut answer = Foot { sub: 0, s: 0.0, d: 0.0 };
        self.visit(0, p, &mut best, &mut |distance, foot, best| {
            if distance < *best || foot_order(foot, answer).is_lt() {
                *best = distance;
                answer = foot;
            }
        });
        (best, answer)
    }

    fn nearest(&self, p: [f64; 2]) -> Foot {
        self.closest(p).1
    }

    /// Among vertices within TIE of the nearest foot, prefer the incident
    /// leg of the triangle. The second traversal needs no candidate array.
    fn nearest_near(&self, p: [f64; 2], near: Option<Foot>) -> Foot {
        let (best, mut answer) = self.closest(p);
        let Some(near) = near else { return answer; };
        let gap = |f: Foot| if near.sub == f.sub { (f.s - near.s).abs() } else { f64::INFINITY };
        let mut answer_distance = best;
        self.visit(0, p, &mut (best + TIE), &mut |distance, foot, _| {
            if gap(foot).total_cmp(&gap(answer))
                .then(distance.total_cmp(&answer_distance))
                .then(foot_order(foot, answer))
                .is_lt()
            {
                answer = foot;
                answer_distance = distance;
            }
        });
        answer
    }
}

fn foot_order(a: Foot, b: Foot) -> std::cmp::Ordering {
    a.sub.cmp(&b.sub).then(a.s.total_cmp(&b.s))
}

/// Distances (px) closer than this to the nearest count as ties.
const TIE: f64 = 0.05;

/// Bins of arc length per sub-path holding the stroke's extent (min and max
/// perpendicular offset) there; empty (or degenerate) bins take their
/// populated neighbours' extents, interpolated (around the seam on a closed
/// sub-path).
struct Extents {
    bins: Vec<Vec<(f64, f64)>>,
    bin_len: Vec<f64>,
}

impl Extents {
    /// One extent everywhere: the stroke's least and greatest offset. A
    /// uniform-width band (centred, inside or outside, its joins and caps
    /// included) spans exactly that at every arc length.
    fn uniform(line: &Centerline, feet: &[Foot]) -> Extents {
        let lo = feet.iter().map(|f| f.d).fold(f64::INFINITY, f64::min);
        let hi = feet.iter().map(|f| f.d).fold(f64::NEG_INFINITY, f64::max);
        let e = if lo <= hi { (lo, hi) } else { (0.0, 0.0) };
        Extents {
            bins: line.subs.iter().map(|_| vec![e]).collect(),
            bin_len: line.subs.iter().map(|s| s.len().max(1e-9)).collect(),
        }
    }

    fn new(line: &Centerline, feet: &[Foot]) -> Extents {
        let mut bins: Vec<Vec<Option<(f64, f64)>>> = Vec::new();
        let mut bin_len = Vec::new();
        for sub in &line.subs {
            let n = ((sub.len() / 2.0).ceil() as usize).clamp(1, 4096);
            bins.push(vec![None; n]);
            bin_len.push(sub.len().max(1e-9) / n as f64);
        }
        for f in feet {
            let Some(b) = bins.get_mut(f.sub) else {
                continue;
            };
            let i = ((f.s / bin_len[f.sub]) as usize).min(b.len() - 1);
            b[i] = Some(match b[i] {
                Some((lo, hi)) => (lo.min(f.d), hi.max(f.d)),
                None => (f.d, f.d),
            });
        }
        let filled = bins
            .into_iter()
            .zip(&line.subs)
            .map(|(b, sub)| {
                let n = b.len();
                // A bin whose vertices all sit at one offset (a join's pivot on the path, a lone cap vertex)
                // says nothing about the stroke's width there: its neighbours decide.
                let b: Vec<Option<(f64, f64)>> = b
                    .into_iter()
                    .map(|v| v.filter(|(lo, hi)| hi - lo > 1e-3))
                    .collect();
                let known: Vec<usize> = (0..n).filter(|&i| b[i].is_some()).collect();
                if known.is_empty() {
                    return vec![(0.0, 0.0); n];
                }
                (0..n)
                    .map(|i| {
                        if let Some(v) = b[i] {
                            return v;
                        }
                        // The populated bins before and after (wrapping on a closed sub-path).
                        let after = known.iter().copied().find(|&k| k > i);
                        let before = known.iter().copied().rev().find(|&k| k < i);
                        let (a, z) = match (before, after, sub.closed) {
                            (Some(a), Some(z), _) => (a as f64, z as f64),
                            (Some(a), None, true) => (a as f64, (known[0] + n) as f64),
                            (None, Some(z), true) => {
                                (*known.last().unwrap() as f64 - n as f64, z as f64)
                            }
                            (Some(a), None, false) => return b[a].unwrap(),
                            (None, Some(z), false) => return b[z].unwrap(),
                            (None, None, _) => unreachable!(),
                        };
                        let va = b[(a.rem_euclid(n as f64)) as usize].unwrap();
                        let vz = b[(z.rem_euclid(n as f64)) as usize].unwrap();
                        let t = (i as f64 - a) / (z - a);
                        (va.0 + (vz.0 - va.0) * t, va.1 + (vz.1 - va.1) * t)
                    })
                    .collect()
            })
            .collect();
        Extents {
            bins: filled,
            bin_len,
        }
    }

    fn at(&self, f: &Foot) -> (f64, f64) {
        let b = &self.bins[f.sub];
        b[((f.s / self.bin_len[f.sub]) as usize).min(b.len() - 1)]
    }
}

/// Subdivision limits for triangles over which the stroke's width changes.
const MAX_DEPTH: u32 = 6;
const MIN_EDGE: f64 = 1.5;
const WIDTH_RATIO: f64 = 1.02;

struct Emit<'a> {
    index: &'a SegmentIndex,
    line: &'a Centerline,
    extents: &'a Extents,
    positions: Vec<f32>,
    types: Vec<f32>,
    uv: Vec<f32>,
    /// Vertices left for subdivision before it stops (a memory bound).
    budget: usize,
}

impl Emit<'_> {
    fn width(&self, f: &Foot) -> f64 {
        let (lo, hi) = self.extents.at(f);
        hi - lo
    }

    /// One triangle, split along its longest edge while the stroke's width
    /// changes over it (across is not affine there).
    fn triangle(&mut self, v: [([f64; 2], Foot); 3], near: Foot, depth: u32) {
        let w = v.map(|(_, f)| self.width(&f));
        let (wmin, wmax) = (
            w.iter().copied().fold(f64::INFINITY, f64::min),
            w.iter().copied().fold(0.0, f64::max),
        );
        let len = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
        let edges = [
            len(v[0].0, v[1].0),
            len(v[1].0, v[2].0),
            len(v[2].0, v[0].0),
        ];
        let (k, longest) = edges
            .iter()
            .copied()
            .enumerate()
            .fold((0, 0.0), |b, (i, e)| if e > b.1 { (i, e) } else { b });
        if depth < MAX_DEPTH
            && self.budget >= 3
            && longest > MIN_EDGE
            && wmax > wmin * WIDTH_RATIO + 1e-6
        {
            self.budget -= 3;
            let (a, b, c) = (v[k], v[(k + 1) % 3], v[(k + 2) % 3]);
            let m = [(a.0[0] + b.0[0]) / 2.0, (a.0[1] + b.0[1]) / 2.0];
            let mf = self.index.nearest_near(m, Some(near));
            self.triangle([a, (m, mf), c], near, depth + 1);
            self.triangle([(m, mf), b, c], near, depth + 1);
            return;
        }
        let start = self.uv.len();
        for (p, f) in v {
            let sub = &self.line.subs[f.sub];
            let along = if sub.len() > 0.0 {
                (f.s / sub.len()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let (lo, hi) = self.extents.at(&f);
            let across = if hi - lo > 1e-6 {
                ((f.d - lo) / (hi - lo)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            self.positions.extend([p[0] as f32, p[1] as f32]);
            self.types.push(1.0);
            self.uv.extend([along as f32, across as f32]);
        }
        // A closed seam triangle interpolates over a short unwrapped interval
        // around 1. Negate the whole interval to distinguish it from ordinary
        // UVs, which can overshoot 1 slightly during raster interpolation.
        if v.iter().all(|(_, f)| f.sub == v[0].1.sub) && self.line.subs[v[0].1.sub].closed {
            let a = [self.uv[start], self.uv[start + 2], self.uv[start + 4]];
            let (lo, hi) = (a[0].min(a[1]).min(a[2]), a[0].max(a[1]).max(a[2]));
            if hi - lo > 0.5 {
                for (j, along) in a.into_iter().enumerate() {
                    let unwrapped = if along < 0.5 { along + 1.0 } else { along };
                    self.uv[start + 2 * j] = -unwrapped;
                }
            }
        }
    }
}

/// `geometry` with its stroke triangles carrying `(along, across)`
/// coordinates in `stroke_uv` (fill vertices `(0, 0)`), measured against
/// `line`. `uniform`: the stroke has one width along its length (no width
/// profile, taper, wave or brush outline), so across spans the band's whole
/// offset range; otherwise it spans the local extent. Each triangle resolves an inner join's tied vertices toward its
/// own arc position, and one over which the stroke's width changes (a width
/// profile, taper or brush outline) is split until across is close to
/// affine over each piece. `None` when there are no stroke vertices (or no
/// centreline).
pub fn stroke_uv(
    geometry: &TessellatedGeometry,
    line: &Centerline,
    uniform: bool,
) -> Option<TessellatedGeometry> {
    let n = geometry.vertex_types.len();
    let first = geometry.vertex_types.iter().position(|t| *t > 0.5)?;
    let index = SegmentIndex::new(line)?;
    let at = |v: usize| {
        [
            geometry.positions[2 * v] as f64,
            geometry.positions[2 * v + 1] as f64,
        ]
    };
    let feet: Vec<Foot> = (first..n).map(|v| index.nearest(at(v))).collect();
    let extents = if uniform {
        Extents::uniform(line, &feet)
    } else {
        Extents::new(line, &feet)
    };
    let mut emit = Emit {
        index: &index,
        line,
        extents: &extents,
        positions: geometry.positions[..2 * first].to_vec(),
        types: geometry.vertex_types[..first].to_vec(),
        uv: vec![0.0; 2 * first],
        budget: (n - first) * 8 + 30_000,
    };
    let mut v = first;
    while v + 3 <= n {
        let p = [at(v), at(v + 1), at(v + 2)];
        let centroid = [
            (p[0][0] + p[1][0] + p[2][0]) / 3.0,
            (p[0][1] + p[1][1] + p[2][1]) / 3.0,
        ];
        let near = index.nearest(centroid);
        let tri = p.map(|q| (q, index.nearest_near(q, Some(near))));
        emit.triangle(tri, near, 0);
        v += 3;
    }
    let vertex_count = emit.types.len() as u32;
    Some(TessellatedGeometry {
        positions: emit.positions,
        vertex_types: emit.types,
        vertex_count,
        bounds: geometry.bounds,
        fill_dropped: geometry.fill_dropped.clone(),
        stroke_dropped: geometry.stroke_dropped.clone(),
        stroke_uv: emit.uv,
    })
}

/// Flattening tolerance of the centreline (node-local px): well under a
/// device pixel at 1×, and the coordinates interpolate linearly between
/// vertices anyway.
pub const CENTERLINE_TOLERANCE: f64 = 0.1;

/// Whether `node`'s top stroke reads along/across coordinates.
pub fn needs_stroke_uv(node: &moda_scene::types::RawNode) -> bool {
    if moda_scene::paint::with_top_stroke(node, |s| s.is_some_and(|s|
        matches!(s.paint, moda_scene::paint::Paint::Program(p) if p.stroke_uv))) {
        return true;
    }
    crate::paint::has_visible_gradient_stroke(node)
        && crate::paint::gradient::top_stroke(node)
            .is_some_and(|s| s.gradient_mode() != moda_scene::paint::StrokeGradientMode::Within)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(stroke: &[[f32; 2]]) -> TessellatedGeometry {
        TessellatedGeometry {
            positions: stroke.iter().flat_map(|p| [p[0], p[1]]).collect(),
            vertex_types: vec![1.0; stroke.len()],
            vertex_count: stroke.len() as u32,
            ..Default::default()
        }
    }

    #[test]
    fn along_and_across_on_a_straight_band() {
        let line = centerline(
            &[
                PathCmd::Move { x: 0.0, y: 0.0 },
                PathCmd::Line { x: 100.0, y: 0.0 },
            ],
            false,
            CENTERLINE_TOLERANCE,
        );
        // A 10-wide band as two triangles: left edge y = -5, right edge y = +5 (y down).
        let g = geometry(&[
            [0.0, -5.0],
            [100.0, -5.0],
            [0.0, 5.0],
            [0.0, 5.0],
            [100.0, -5.0],
            [100.0, 5.0],
        ]);
        let uv = stroke_uv(&g, &line, true).unwrap().stroke_uv;
        let pairs: Vec<(f32, f32)> = uv.chunks(2).map(|c| (c[0], c[1])).collect();
        assert_eq!(
            pairs,
            vec![
                (0.0, 0.0),
                (1.0, 0.0),
                (0.0, 1.0),
                (0.0, 1.0),
                (1.0, 0.0),
                (1.0, 1.0)
            ]
        );
    }

    #[test]
    fn a_cap_past_the_end_measures_across_and_stays_at_the_end() {
        let line = centerline(
            &[
                PathCmd::Move { x: 0.0, y: 0.0 },
                PathCmd::Line { x: 100.0, y: 0.0 },
            ],
            false,
            CENTERLINE_TOLERANCE,
        );
        let g = geometry(&[
            [100.0, -5.0],
            [105.0, -5.0],
            [105.0, 5.0],
            [100.0, 5.0],
            [0.0, 0.0],
            [50.0, 0.0],
        ]);
        let uv = stroke_uv(&g, &line, true).unwrap().stroke_uv;
        assert_eq!((uv[2], uv[3]), (1.0, 0.0), "square cap corner, left side");
        assert_eq!((uv[4], uv[5]), (1.0, 1.0), "square cap corner, right side");
        assert_eq!((uv[10], uv[11]), (0.5, 0.5), "on the centreline, halfway");
    }

    #[test]
    fn cap_style_and_dashes_keep_the_subpath_coordinate() {
        use crate::tess::moda_engine_path_types::{FillRule, LineCap, LineJoin, StrokeAlign};
        use crate::tess::{sampled_dash::DashPattern, tessellator::tessellate_with_pattern_cached};

        let points = [
            PathCmd::Move { x: 0.0, y: 0.0 },
            PathCmd::Line { x: 100.0, y: 0.0 },
        ];
        // Native dash units are scaled by stroke width / 2.
        let dashes = [5.0, 5.0];
        for cap in [LineCap::Butt, LineCap::Round, LineCap::Square] {
            for dash in [None, Some(DashPattern::Static(&dashes))] {
                let band = tessellate_with_pattern_cached(
                    &points, 8.0, false, None, dash, 0.0, cap, LineJoin::Miter,
                    FillRule::NonZero, StrokeAlign::Center, true,
                );
                let mut first = 1.0f32;
                let mut last = 0.0f32;
                for (p, uv) in band.positions.chunks_exact(2).zip(band.stroke_uv.chunks_exact(2)) {
                    let expected = (p[0] / 100.0).clamp(0.0, 1.0);
                    assert!((uv[0] - expected).abs() < 1e-6, "{cap:?}, {p:?}: {uv:?}");
                    first = first.min(uv[0]);
                    last = last.max(uv[0]);
                }
                assert_eq!((first, last), (0.0, 1.0), "{cap:?}");
                for endpoint in [0.0, 100.0] {
                    assert!(
                        band.positions.chunks_exact(2).any(|p| p[0] == endpoint),
                        "{cap:?} must retain the cap/body boundary at {endpoint}",
                    );
                }
            }
        }
    }

    #[test]
    fn zero_length_segment_parameterizes_its_cap() {
        let line = centerline(
            &[PathCmd::Move { x: 4.0, y: 3.0 }, PathCmd::Line { x: 4.0, y: 3.0 }],
            false, CENTERLINE_TOLERANCE,
        );
        let cap = geometry(&[[4.0, 3.0], [-5.0, 3.0], [4.0, 12.0]]);
        assert_eq!(stroke_uv(&cap, &line, true).unwrap().stroke_uv, [0., 0., 0., 1., 0., 1.]);
    }

    #[test]
    fn a_closed_path_wraps_at_its_seam() {
        // A 100-square, closed; one triangle straddles the start (0, 0).
        let cmds = [
            PathCmd::Move { x: 0.0, y: 0.0 },
            PathCmd::Line { x: 100.0, y: 0.0 },
            PathCmd::Line { x: 100.0, y: 100.0 },
            PathCmd::Line { x: 0.0, y: 100.0 },
        ];
        let line = centerline(&cmds, true, CENTERLINE_TOLERANCE);
        let g = geometry(&[[2.0, -2.0], [-2.0, 2.0], [-2.0, 10.0]]);
        let uv = stroke_uv(&g, &line, true).unwrap().stroke_uv;
        // (2, -2) unwraps from 0.005 to 1.005. (-2, 10) stays at 0.975.
        // The full interval is negated to distinguish it from open endpoints.
        assert!((uv[0] + 1.005).abs() < 1e-4, "{uv:?}");
        assert!((uv[4] + 0.975).abs() < 1e-4, "{uv:?}");
    }

    #[test]
    fn an_inside_stroke_spans_its_one_side() {
        let line = centerline(
            &[
                PathCmd::Move { x: 0.0, y: 0.0 },
                PathCmd::Line { x: 100.0, y: 0.0 },
            ],
            false,
            CENTERLINE_TOLERANCE,
        );
        // Offsets 0 (on the path) and +8 (right) at both ends: across runs 0 → 1 over them. A vertex halfway,
        // alone at its arc length, measures against its neighbours' extent.
        let g = geometry(&[
            [0.0, 0.0],
            [0.0, 8.0],
            [100.0, 0.0],
            [100.0, 8.0],
            [50.0, 4.0],
            [50.0, 2.0],
        ]);
        let uv = stroke_uv(&g, &line, true).unwrap().stroke_uv;
        assert_eq!((uv[1], uv[3]), (0.0, 1.0));
        assert!((uv[9] - 0.5).abs() < 1e-6, "{uv:?}");
        assert!((uv[11] - 0.25).abs() < 1e-6, "{uv:?}");
    }
}
