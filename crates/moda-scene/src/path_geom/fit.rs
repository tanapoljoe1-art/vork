//! Curve fitting: sampled polylines → cubic Bézier paths.
//!
//! Schneider's algorithm ("An Algorithm for Automatically Fitting Digitized
//! Curves", Graphics Gems, 1990): chord-length parameterisation, least-squares
//! handle lengths along fixed end tangents, Newton–Raphson reparameterisation,
//! and splitting at the worst point with a shared (G1) tangent.
//!
//! [`fit_polyline`] fits dense polylines back to cubics between forced breaks
//! (used by the boolean polygon lane in `path_bool/overlay.rs`).
//!
//! Everything here is total: non-finite input is dropped, degenerate runs fall
//! back to lines, recursion is an explicit stack with a hard budget.

use super::vec2::{v2, Cubic, V2};

/// Hard cap on emitted segments per fit (a runaway split can never allocate
/// more than this; runs past it are emitted as lines).
const MAX_SEGMENTS: usize = 50_000;
const REPARAM_ITERATIONS: usize = 4;

/// One fitted segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FitSeg {
    Line(V2, V2),
    Cubic(Cubic),
}

#[cfg(test)]
impl FitSeg {
    pub(crate) fn start(&self) -> V2 {
        match self {
            FitSeg::Line(a, _) => *a,
            FitSeg::Cubic(c) => c.0[0],
        }
    }
    pub(crate) fn end(&self) -> V2 {
        match self {
            FitSeg::Line(_, b) => *b,
            FitSeg::Cubic(c) => c.0[3],
        }
    }
}

// ---------------------------------------------------------------------------
// Core Schneider fit of one run between two fixed end tangents
// ---------------------------------------------------------------------------

fn chord_params(pts: &[V2]) -> Vec<f64> {
    let mut u = Vec::with_capacity(pts.len());
    u.push(0.0);
    let mut acc = 0.0;
    for w in pts.windows(2) {
        acc += w[0].dist(w[1]);
        u.push(acc);
    }
    if acc > 0.0 {
        for x in u.iter_mut() {
            *x /= acc;
        }
    } else {
        let n = (pts.len() - 1).max(1) as f64;
        for (i, x) in u.iter_mut().enumerate() {
            *x = i as f64 / n;
        }
    }
    u
}

/// Least-squares handle lengths along `t1` (out of p0) and `t2` (back into p3).
fn generate(pts: &[V2], u: &[f64], t1: V2, t2: V2, max_alpha: f64) -> Cubic {
    let p0 = pts[0];
    let p3 = pts[pts.len() - 1];
    let (mut c00, mut c01, mut c11, mut x0, mut x1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (p, &t) in pts.iter().zip(u) {
        let mt = 1.0 - t;
        let b0 = mt * mt * mt;
        let b1 = 3.0 * mt * mt * t;
        let b2 = 3.0 * mt * t * t;
        let b3 = t * t * t;
        let a0 = t1 * b1;
        let a1 = t2 * b2;
        c00 += a0.dot(a0);
        c01 += a0.dot(a1);
        c11 += a1.dot(a1);
        let tmp = *p - (p0 * (b0 + b1) + p3 * (b2 + b3));
        x0 += a0.dot(tmp);
        x1 += a1.dot(tmp);
    }
    let det = c00 * c11 - c01 * c01;
    let seg_len = p0.dist(p3);
    let eps = 1e-6 * seg_len.max(1e-9);
    let (mut al, mut ar) = if det.abs() > 1e-12 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (0.0, 0.0)
    };
    if !(al.is_finite() && ar.is_finite()) || al < eps || ar < eps {
        // Wu/Barsky heuristic: fall back to a third of the chord.
        al = seg_len / 3.0;
        ar = seg_len / 3.0;
    }
    al = al.min(max_alpha);
    ar = ar.min(max_alpha);
    Cubic([p0, p0 + t1 * al, p3 + t2 * ar, p3])
}

fn max_error(c: &Cubic, pts: &[V2], u: &[f64]) -> (f64, usize) {
    let mut worst = 0.0;
    let mut at = pts.len() / 2;
    for i in 1..pts.len().saturating_sub(1) {
        let d = (c.eval(u[i]) - pts[i]).len2();
        if d >= worst {
            worst = d;
            at = i;
        }
    }
    (worst, at)
}

fn reparameterize(c: &Cubic, pts: &[V2], u: &mut [f64]) {
    for (p, t) in pts.iter().zip(u.iter_mut()) {
        let q = c.eval(*t) - *p;
        let d1 = c.d1(*t);
        let d2 = c.d2(*t);
        let den = d1.dot(d1) + q.dot(d2);
        if den.abs() > 1e-12 {
            let next = *t - q.dot(d1) / den;
            if next.is_finite() {
                *t = next.clamp(0.0, 1.0);
            }
        }
    }
}

/// Fit `pts` (≥ 2 points, first/last fixed) with end tangents `t1`, `t2`
/// (`t2` points from the last point back into the curve). Appends to `out`.
fn fit_run(pts: &[V2], t1: V2, t2: V2, tol2: f64, out: &mut Vec<FitSeg>) {
    // Explicit stack of (first, last, t1, t2); pushed right-then-left so runs
    // are emitted in order.
    let mut stack: Vec<(usize, usize, V2, V2)> = vec![(0, pts.len() - 1, t1, t2)];
    while let Some((a, b, ta, tb)) = stack.pop() {
        let run = &pts[a..=b];
        if out.len() >= MAX_SEGMENTS {
            out.push(FitSeg::Line(run[0], run[run.len() - 1]));
            continue;
        }
        let chord = run[0].dist(run[run.len() - 1]);
        if run.len() == 2 {
            let d = run[1] - run[0];
            let straight = chord < 1e-12
                || (d.cross(ta).abs() <= 1e-9 * chord && d.cross(tb).abs() <= 1e-9 * chord);
            if straight {
                out.push(FitSeg::Line(run[0], run[run.len() - 1]));
            } else {
                let al = chord / 3.0;
                out.push(FitSeg::Cubic(Cubic([
                    run[0],
                    run[0] + ta * al,
                    run[1] + tb * al,
                    run[1],
                ])));
            }
            continue;
        }
        let poly_len: f64 = run.windows(2).map(|w| w[0].dist(w[1])).sum();
        if poly_len < 1e-12 {
            out.push(FitSeg::Line(run[0], run[run.len() - 1]));
            continue;
        }
        let mut u = chord_params(run);
        let mut c = generate(run, &u, ta, tb, poly_len);
        let (mut err, mut split) = max_error(&c, run, &u);
        if err > tol2 && err < 64.0 * tol2 {
            for _ in 0..REPARAM_ITERATIONS {
                reparameterize(&c, run, &mut u);
                c = generate(run, &u, ta, tb, poly_len);
                let (e, s) = max_error(&c, run, &u);
                err = e;
                split = s;
                if err <= tol2 {
                    break;
                }
            }
        }
        if err <= tol2 {
            out.push(FitSeg::Cubic(c));
            continue;
        }
        let split = split.clamp(1, run.len() - 2);
        let center = (run[split - 1] - run[split + 1])
            .unit()
            .or((run[split] - run[split + 1]).unit())
            .or((run[split - 1] - run[split]).unit())
            .unwrap_or(-ta);
        let s = a + split;
        stack.push((s, b, -center, tb));
        stack.push((a, s, ta, center));
    }
}

/// Direction from `pts[i]` towards the point `reach` away along the run in
/// direction `step` (±1), falling back to the adjacent point.
fn end_tangent(pts: &[V2], i: usize, forward: bool, reach: f64) -> Option<V2> {
    let n = pts.len();
    let mut best = None;
    let mut j = i;
    loop {
        j = if forward {
            if j + 1 >= n {
                break;
            }
            j + 1
        } else {
            if j == 0 {
                break;
            }
            j - 1
        };
        let d = pts[j] - pts[i];
        if let Some(u) = d.unit() {
            best = Some(u);
            if d.len() >= reach {
                break;
            }
        }
    }
    best
}

/// Fit a run of points between two breaks, choosing end tangents from the data.
fn fit_open_run(pts: &[V2], reach: f64, tol2: f64, out: &mut Vec<FitSeg>) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let chord_dir = (pts[n - 1] - pts[0]).unit().unwrap_or(v2(1.0, 0.0));
    let t1 = end_tangent(pts, 0, true, reach).unwrap_or(chord_dir);
    let t2 = end_tangent(pts, n - 1, false, reach).unwrap_or(-chord_dir);
    fit_run(pts, t1, t2, tol2, out);
}

// ---------------------------------------------------------------------------
// fit_polyline — the outliner's entry point
// ---------------------------------------------------------------------------

/// Fit a polyline back to cubics. `breaks[i]` forces a corner at point `i`
/// (the curve passes through it with independent tangents on each side).
/// `closed` treats the polyline as a loop (the last point connects back to
/// the first; do not repeat it). `tolerance <= 0` returns the polyline as
/// lines. Consecutive duplicate points are ignored.
pub fn fit_polyline(points: &[V2], breaks: &[bool], closed: bool, tolerance: f64) -> Vec<FitSeg> {
    let mut pts: Vec<V2> = Vec::with_capacity(points.len() + 1);
    let mut brk: Vec<bool> = Vec::with_capacity(points.len() + 1);
    for (i, p) in points.iter().enumerate() {
        if !p.is_finite() {
            continue;
        }
        let b = breaks.get(i).copied().unwrap_or(false);
        if let Some(last) = pts.last() {
            if last.dist(*p) <= 1e-9 {
                let k = brk.len() - 1;
                brk[k] |= b;
                continue;
            }
        }
        pts.push(*p);
        brk.push(b);
    }
    if closed && pts.len() > 1 && pts[0].dist(pts[pts.len() - 1]) <= 1e-9 {
        let b = brk.pop().unwrap_or(false);
        pts.pop();
        brk[0] |= b;
    }
    let mut out = Vec::new();
    if pts.len() < 2 {
        return out;
    }
    if tolerance <= 0.0 || !tolerance.is_finite() {
        for w in pts.windows(2) {
            out.push(FitSeg::Line(w[0], w[1]));
        }
        if closed {
            out.push(FitSeg::Line(pts[pts.len() - 1], pts[0]));
        }
        return out;
    }
    // A long chord between much shorter ones is a straight run of the path (the outliner samples curves densely
    // and lines only at their ends): it stays a line, its own segment, instead of a cubic that bows off it to take
    // in the curve beside it (the outlined bell's flat bottom bowed 0.04 px).
    let n = pts.len();
    let chord = |i: usize| pts[i].dist(pts[(i + 1) % n]);
    let chords = if closed { n } else { n - 1 };
    for i in 0..chords {
        let len = chord(i);
        let before = if i > 0 {
            chord(i - 1)
        } else if closed {
            chord(n - 1)
        } else {
            0.0
        };
        let after = if i + 1 < chords {
            chord(i + 1)
        } else if closed {
            chord(0)
        } else {
            0.0
        };
        if len > 8.0 * tolerance && len >= 4.0 * before.max(after) {
            brk[i] = true;
            brk[(i + 1) % n] = true;
        }
    }
    // Likewise a run of collinear chords (a line sampled along its length). A ring is scanned from a chord that
    // turns from the one before it, so no run straddles the seam.
    let dir = |i: usize| (pts[(i + 1) % n] - pts[i]).unit();
    let same = |a: Option<V2>, b: Option<V2>| match (a, b) {
        (Some(a), Some(b)) => a.dot(b) > 0.0 && a.cross(b).abs() < 1e-6,
        _ => false,
    };
    let first = if closed {
        (0..n)
            .find(|&i| !same(dir((i + n - 1) % n), dir(i)))
            .unwrap_or(0)
    } else {
        0
    };
    // A run one chord short of a forced break takes that chord in when the break sits a hair off its line (a closed
    // stroke's seam is offset along its own, very slightly kinked, bisector): else the chord is a line of its own
    // (the lucide heart's seam was two anchors 0.25 apart). Only at a break: absorbing any near-collinear chord
    // moves where a line meets the curve after it (the bell gained a point).
    let forced = brk.clone();
    let near_line = |a: V2, b: V2, q: V2| match (b - a).unit() {
        Some(u) => (q - a).cross(u).abs() <= 0.01 * tolerance,
        None => false,
    };
    // Chords `i` and `i + 1` (scan order) are collinear: the absorbed chord must belong to no run of its own.
    let paired = |i: usize| i + 1 < chords && same(dir((first + i) % n), dir((first + i + 1) % n));
    let mut j = 0;
    while j < chords {
        let s = (first + j) % n;
        let d0 = dir(s);
        let mut k = j + 1;
        while k < chords && same(d0, dir((first + k) % n)) {
            k += 1;
        }
        let e = (first + k) % n;
        if k - j >= 2 && pts[s].dist(pts[e]) > 8.0 * tolerance {
            let (mut a, mut b) = (s, e);
            if k < chords && !forced[e] && !paired(k) {
                let e2 = (first + k + 1) % n;
                if forced[e2] && near_line(pts[s], pts[e2], pts[e]) {
                    b = e2;
                }
            }
            if j > 0 && !forced[s] && (j < 2 || !paired(j - 2)) {
                let s2 = (first + j - 1) % n;
                if forced[s2] && near_line(pts[s2], pts[b], pts[s]) {
                    a = s2;
                }
            }
            brk[a] = true;
            brk[b] = true;
        }
        j = k;
    }
    // The greedy fit spends the whole tolerance at the samples; keep a margin for the curve between them.
    let tol2 = (0.9 * tolerance) * (0.9 * tolerance);
    if closed {
        // Rotate so the loop starts at a break; a loop with none is split at
        // point 0 with a shared tangent.
        let n = pts.len();
        let start = brk.iter().position(|&b| b);
        let mut ring: Vec<V2> = Vec::with_capacity(n + 1);
        let mut ring_brk: Vec<bool> = Vec::with_capacity(n + 1);
        let s = start.unwrap_or(0);
        for k in 0..=n {
            ring.push(pts[(s + k) % n]);
            ring_brk.push(brk[(s + k) % n]);
        }
        if start.is_none() {
            let t = (pts[1] - pts[n - 1]).unit().unwrap_or(v2(1.0, 0.0));
            fit_run_greedy(&ring, t, -t, tol2, &mut out);
            return out;
        }
        fit_runs_between_breaks(&ring, &ring_brk, tol2, &mut out);
        return out;
    }
    brk[0] = true;
    let last = brk.len() - 1;
    brk[last] = true;
    fit_runs_between_breaks(&pts, &brk, tol2, &mut out);
    out
}

/// One cubic through `run` (≥ 3 points) with end tangents `ta`, `tb`, if one lands within `tol2` (squared) of every
/// point: least squares plus Newton reparameterisation, as [`fit_run`] tries before it splits.
fn fit_one(run: &[V2], ta: V2, tb: V2, tol2: f64) -> Option<Cubic> {
    let poly_len: f64 = run.windows(2).map(|w| w[0].dist(w[1])).sum();
    if poly_len < 1e-12 {
        return None;
    }
    let mut u = chord_params(run);
    let mut c = generate(run, &u, ta, tb, poly_len);
    let (mut err, _) = max_error(&c, run, &u);
    // Worth reparameterising when the miss is small against the tolerance, or against the run itself: on a long run
    // chord-length parameters alone put a good cubic's points a few px off where they belong (a stroked r400
    // circle's quarter measured 2.1 px off before Newton, 0.09 after), which is no sign the shape doesn't fit.
    if err > tol2 && (err < 64.0 * tol2 || err < 1e-4 * poly_len * poly_len) {
        for _ in 0..REPARAM_ITERATIONS {
            reparameterize(&c, run, &mut u);
            c = generate(run, &u, ta, tb, poly_len);
            err = max_error(&c, run, &u).0;
            if err <= tol2 {
                break;
            }
        }
    }
    if err > tol2 {
        return None;
    }
    // Between samples too: a long cubic can bulge off a long straight chord (samples are sparse there) that the
    // sample points alone don't see.
    let bulge = run.windows(2).zip(u.windows(2)).any(|(p, t)| {
        p[0].dist(p[1]) > 4.0 * tol2.sqrt()
            && (c.eval(0.5 * (t[0] + t[1])) - p[0].lerp(p[1], 0.5)).len2() > tol2
    });
    (!bulge).then_some(c)
}

/// The curve's forward direction at interior point `i`: the central difference, else a one-sided one.
fn through_tangent(pts: &[V2], i: usize) -> V2 {
    (pts[i + 1] - pts[i - 1])
        .unit()
        .or((pts[i + 1] - pts[i]).unit())
        .or((pts[i] - pts[i - 1]).unit())
        .unwrap_or(v2(1.0, 0.0))
}

/// Most a stroke outline's cubic turns: a quarter circle and a little. A cubic can span a half circle within a
/// loose tolerance, but its apex then sits off the true extreme (a blob's round cap came out 0.2 short of its
/// end); Illustrator's outlines place an anchor every quarter turn.
const MAX_PIECE_TURN: f64 = 100.0 * std::f64::consts::PI / 180.0;

/// [`fit_run`] for the stroke outliner: as few cubics as fit. Where Schneider's split at the worst point halves a
/// run unevenly (a stroked circle's half became arcs of 22°, 21°, 113° and 24°), this takes the longest prefix one
/// cubic fits (galloping then binary search on its end; at most [`MAX_PIECE_TURN`]), carries on from there with a
/// G1 tangent, and then, when the same number of pieces of equal length fit too, uses those instead (a circle's
/// quarters, a round cap's two halves meeting at its apex).
fn fit_run_greedy(pts: &[V2], t1: V2, t2: V2, tol2: f64, out: &mut Vec<FitSeg>) {
    let last = pts.len() - 1;
    if last < 2 {
        fit_run(pts, t1, t2, tol2, out);
        return;
    }
    // Net turning so far (radians, signed: jitter where a side collapses cancels out) at each point, and arc length.
    let mut turn = vec![0.0; pts.len()];
    let mut arc = vec![0.0; pts.len()];
    // Chords shorter than half the tolerance don't steer (a side collapsing onto its evolute jitters there).
    let min_chord = 0.5 * tol2.sqrt();
    let mut dir: Option<V2> = None;
    for i in 1..=last {
        let d = pts[i] - pts[i - 1];
        arc[i] = arc[i - 1] + d.len();
        turn[i] = turn[i - 1];
        if d.len() >= min_chord {
            let d1 = d.unit().unwrap_or(v2(1.0, 0.0));
            if let Some(d0) = dir {
                // The turn into chord i happens at point i - 1.
                turn[i - 1] += d0.cross(d1).atan2(d0.dot(d1));
                turn[i] = turn[i - 1];
            }
            dir = Some(d1);
        }
    }
    let start_tangent = |a: usize| if a == 0 { t1 } else { through_tangent(pts, a) };
    let forward = |b: usize| {
        if b == last {
            -t2
        } else {
            through_tangent(pts, b)
        }
    };
    let piece = |a: usize, b: usize| -> Option<Cubic> {
        let (ta, t) = (start_tangent(a), forward(b));
        if b - a < 2 {
            let chord = pts[a].dist(pts[b]);
            return Some(Cubic([
                pts[a],
                pts[a] + ta * (chord / 3.0),
                pts[b] - t * (chord / 3.0),
                pts[b],
            ]));
        }
        if (turn[b] - turn[a]).abs() > MAX_PIECE_TURN {
            return None;
        }
        fit_one(&pts[a..=b], ta, -t, tol2)
    };
    let mut ends: Vec<usize> = Vec::new();
    let mut a = 0;
    while a < last {
        if ends.len() + out.len() >= MAX_SEGMENTS {
            ends.push(last);
            break;
        }
        // Gallop out from `a` (each probe costs its length, so a long path of short pieces stays near-linear),
        // then bisect between the last end that fits (`lo`) and the first that doesn't (`hi`).
        let mut lo = a + 1;
        let mut hi = None;
        let mut step = 2;
        loop {
            let b = (a + step).min(last);
            if piece(a, b).is_some() {
                lo = b;
                if b == last {
                    break;
                }
                step *= 2;
            } else {
                hi = Some(b);
                break;
            }
        }
        if let Some(mut hi) = hi {
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if piece(a, mid).is_some() {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
        }
        ends.push(lo);
        a = lo;
    }
    // The same count at equal arc lengths, when every piece still fits.
    let k = ends.len();
    if k > 1 && k < 64 {
        let mut even: Vec<usize> = (1..k)
            .map(|j| {
                let target = arc[last] * j as f64 / k as f64;
                let i = arc.partition_point(|&s| s < target).clamp(1, last - 1);
                // A near tie (a symmetric cap puts the target midway) goes to the earlier sample, so rounding noise
                // (native vs WASM maths) can't pick differently.
                if (arc[i - 1] - target).abs() <= (arc[i] - target).abs() + 1e-9 * arc[last] {
                    i - 1
                } else {
                    i
                }
            })
            .collect();
        even.push(last);
        even.dedup();
        let mut prev = 0;
        let ok = even.len() == k
            && even.iter().all(|&e| {
                let fits = e > prev && piece(prev, e).is_some();
                prev = e;
                fits
            });
        if ok {
            ends = even;
        }
    }
    let mut prev = 0;
    for e in ends {
        match piece(prev, e) {
            Some(c) => out.push(straightened(c, 0.01 * tol2.sqrt())),
            None => {
                fit_run(&pts[prev..=e], start_tangent(prev), -forward(e), tol2, out);
            }
        }
        prev = e;
    }
}

/// A cubic whose handles lie on its chord (within `eps`: a straight run) as the line it draws.
fn straightened(c: Cubic, eps: f64) -> FitSeg {
    let [p0, p1, p2, p3] = c.0;
    let d = p3 - p0;
    let len = d.len();
    let on = |q: V2| {
        let t = (q - p0).dot(d) / (len * len);
        (q - p0).cross(d).abs() <= eps * len && (-1e-9..=1.0 + 1e-9).contains(&t)
    };
    if len > 0.0 && on(p1) && on(p2) {
        FitSeg::Line(p0, p3)
    } else {
        FitSeg::Cubic(c)
    }
}

/// The tangent at `p0` of the parabola through `p0`, `p1`, `p2` (chord-length parameters), pointing towards `p1`:
/// on a sampled arc it is off by O(θ²) where the chord `p0 → p1` is off by half the sample turn, which kept a
/// run's cubic from meeting a tight tolerance (a stroked circle's quarter split in two).
fn parabola_tangent(p0: V2, p1: V2, p2: V2) -> Option<V2> {
    let chord = (p1 - p0).unit()?;
    let (s1, s2) = (p0.dist(p1), p1.dist(p2));
    if s2 <= 1e-12 {
        return Some(chord);
    }
    let d = (p1 - p0) * ((s1 + s2) / (s1 * s2)) - (p2 - p0) * (s1 / (s2 * (s1 + s2)));
    // The estimate only refines the chord: a turn past ~30° between samples is a corner the run shouldn't bend
    // through, so the chord stands.
    d.unit().filter(|t| t.dot(chord) > 0.87).or(Some(chord))
}

fn fit_runs_between_breaks(pts: &[V2], brk: &[bool], tol2: f64, out: &mut Vec<FitSeg>) {
    let mut a = 0;
    for i in 1..pts.len() {
        if brk[i] || i == pts.len() - 1 {
            let run = &pts[a..=i];
            let n = run.len();
            if n >= 3 {
                let chord = (run[n - 1] - run[0]).unit().unwrap_or(v2(1.0, 0.0));
                let t1 = parabola_tangent(run[0], run[1], run[2]).unwrap_or(chord);
                let t2 = parabola_tangent(run[n - 1], run[n - 2], run[n - 3]).unwrap_or(-chord);
                fit_run_greedy(run, t1, t2, tol2, out);
            } else {
                fit_open_run(run, 0.0, tol2, out);
            }
            a = i;
        }
    }
}

#[cfg(test)]
#[path = "fit_tests.rs"]
pub(crate) mod tests;
