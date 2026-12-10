use super::*;

#[path = "../fixture_rng.rs"]
mod fixture_rng;

/// xorshift64*; deterministic.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        fixture_rng::next_u64(&mut self.0)
    }
    fn f(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + u * (hi - lo)
    }
}

#[test]
fn fit_polyline_honours_breaks_and_tolerance_zero() {
    let pts: Vec<V2> = (0..=20)
        .map(|i| {
            let a = i as f64 / 20.0 * std::f64::consts::PI;
            v2(a.cos() * 10.0, a.sin() * 10.0)
        })
        .collect();
    let mut breaks = vec![false; pts.len()];
    breaks[10] = true;
    let segs = fit_polyline(&pts, &breaks, false, 0.05);
    assert!(
        segs.iter().any(|s| s.end().dist(pts[10]) < 1e-12),
        "break point is an anchor"
    );
    let lines = fit_polyline(&pts, &breaks, false, 0.0);
    assert_eq!(lines.len(), 20);
    let ring = fit_polyline(&pts[..20], &[], true, 0.0);
    assert_eq!(ring.len(), 20);
    assert!(ring.last().unwrap().end().dist(pts[0]) < 1e-12);
}

/// No panics and finite output on hostile input.
#[test]
fn fit_polyline_fuzz_no_panic() {
    let mut rng = Rng::new(0xF17);
    for case in 0..3000 {
        let n = (rng.next_u64() % 60) as usize;
        let scale = [1e-9, 1e-3, 1.0, 1e3, 1e8][case % 5];
        let mut input: Vec<V2> = (0..n)
            .map(|_| match rng.next_u64() % 12 {
                0 => v2(f64::NAN, 1.0),
                1 => v2(0.0, 0.0),
                2 => v2(1e300, -1e300),
                _ => v2(rng.f(-1.0, 1.0) * scale, rng.f(-1.0, 1.0) * scale),
            })
            .collect();
        if case % 7 == 0 && n > 2 {
            // repeated points and back-tracking
            let p = input[1];
            input.insert(2, p);
            input.push(input[0]);
        }
        let tolerance = [0.0, 1e-6, 0.5, 5.0, f64::NAN, 1e9][case % 6];
        let breaks: Vec<bool> = (0..input.len()).map(|_| rng.next_u64() % 5 == 0).collect();
        for s in fit_polyline(&input, &breaks, case % 2 == 0, tolerance) {
            assert!(s.start().is_finite() && s.end().is_finite(), "case {case}");
        }
    }
}

#[test]
fn a_straight_run_takes_in_a_break_a_hair_off_its_line() {
    // A line sampled every 0.25, then a forced break a hair off it (a closed stroke's seam, offset along its own
    // slightly kinked bisector), then a quarter circle bending away.
    let run = |off: f64| {
        let mut pts: Vec<V2> = (0..=40).map(|i| v2(0.25 * i as f64, 0.0)).collect();
        pts.push(v2(10.25, off));
        let c = v2(10.25, 5.0 + off);
        pts.extend((1..=32).map(|i| {
            let a = -std::f64::consts::FRAC_PI_2 + std::f64::consts::FRAC_PI_2 * i as f64 / 32.0;
            c + v2(a.cos(), a.sin()) * 5.0
        }));
        let mut breaks = vec![false; pts.len()];
        breaks[41] = true;
        fit_polyline(&pts, &breaks, false, 0.05)
    };
    // 2e-5 off: one line to the break, not a 0.25 line of its own after it.
    let segs = run(2e-5);
    assert!(
        matches!(segs[0], FitSeg::Line(a, b) if a == v2(0.0, 0.0) && b == v2(10.25, 2e-5)),
        "{segs:?}"
    );
    assert!(matches!(segs[1], FitSeg::Cubic(_)), "{segs:?}");
    // Visibly off (0.01, a fifth of the tolerance): the break keeps its own short line.
    let segs = run(0.01);
    assert!(
        matches!(segs[0], FitSeg::Line(_, b) if b == v2(10.0, 0.0)),
        "{segs:?}"
    );
    assert!(
        matches!(segs[1], FitSeg::Line(_, b) if b == v2(10.25, 0.01)),
        "{segs:?}"
    );
}
