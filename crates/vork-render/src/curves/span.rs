//! A span between two authored keys. The adjacent keys belong to the same strand.
//! Duplicate the endpoint for a missing neighbour. A repeated authored key then
//! gives its incoming and outgoing spans independent one-sided tangents.

/// Cubic Bézier controls of a centripetal Catmull-Rom span. The fourth lane
/// is radius and varies linearly even when the two adjoining widths differ.
pub(super) fn bezier_controls(keys: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let [a, b, c, d] = keys.map(|key| key.map(f64::from));
    let interval = |p: [f64; 4], q: [f64; 4]| {
        (0..3)
            .map(|i| (q[i] - p[i]).powi(2))
            .sum::<f64>()
            .sqrt()
            .sqrt()
    };
    let before = interval(a, b);
    let span = interval(b, c);
    let after = interval(c, d);
    // Convert derivatives with respect to knot time to derivatives with
    // respect to the span's local parameter, which runs from zero to one.
    let tangent = |outer_delta: f64, delta: f64, outer: f64| {
        if outer == 0.0 || span == 0.0 {
            delta
        } else {
            (outer_delta * (span / outer) * span + delta * outer) / (span + outer)
        }
    };
    let mut controls = [b, b, c, c];
    for i in 0..4 {
        let delta = c[i] - b[i];
        let (start, end) = if i == 3 {
            (delta, delta)
        } else {
            (
                tangent(b[i] - a[i], delta, before),
                tangent(d[i] - c[i], delta, after),
            )
        };
        controls[1][i] += start / 3.0;
        controls[2][i] -= end / 3.0;
    }
    controls.map(|key| key.map(|v| v as f32))
}

/// Number of equal-parameter chords used for the procedural round cones.
/// The linear interpolant on an interval of length h deviates by at most
/// h² max |P″| / 8. A cubic's second derivative interpolates between six
/// times its endpoint second differences. Use the narrower radius so a
/// tapered tip gets the same tolerance of 1/16 radius up to the subdivision cap.
pub(super) const MAX_CONES_PER_SEGMENT: u32 = 12;
pub(super) fn cone_count(controls: &[[f32; 4]; 4]) -> u32 {
    let mut bend = 0.0_f64;
    for three in controls.windows(3) {
        let squared = (0..3)
            .map(|i| {
                let delta =
                    f64::from(three[0][i]) - 2.0 * f64::from(three[1][i]) + f64::from(three[2][i]);
                delta * delta
            })
            .sum::<f64>();
        bend = bend.max(squared.sqrt());
    }
    if bend == 0.0 {
        return 1;
    }
    let radius = f64::from(controls[0][3].min(controls[3][3]));
    (12.0 * bend / radius).sqrt().ceil().clamp(1.0, f64::from(MAX_CONES_PER_SEGMENT)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subdivision_tracks_bend_and_tip_radius() {
        let mut controls = [
            [0., 0., 0., 1.],
            [1., 0., 0., 1.],
            [2., 0., 0., 1.],
            [3., 0., 0., 1.],
        ];
        assert_eq!(cone_count(&controls), 1);
        controls[1][1] = 2.;
        assert_eq!(cone_count(&controls), 7);
        controls[3][3] = 0.;
        assert_eq!(cone_count(&controls), 12);
    }

    #[test]
    fn uneven_knots_and_linear_radius() {
        let controls = bezier_controls([
            [-4., 0., 0., 9.],
            [0., 0., 0., 0.],
            [0., 1., 0., 3.],
            [0., 1., 0., 7.],
        ]);
        assert_eq!(controls[0], [0.; 4]);
        assert_eq!(controls[1], [2. / 9., 2. / 9., 0., 1.]);
        assert_eq!(controls[2], [0., 2. / 3., 0., 2.]);
        assert_eq!(controls[3], [0., 1., 0., 3.]);
    }

    #[test]
    fn linear_basis_keeps_corners() {
        let keys = [
            [0., 0., 0., 1.],
            [3., 0., 0., 1.],
            [3., 0., 0., 1.],
            [3., 3., 0., 1.],
        ];
        let geometry = BezierGeometry::new(&keys, &[4], true).unwrap();
        assert_eq!(geometry.controls[2], [2., 0., 0., 1.]);
        assert_eq!(geometry.controls[3..7], [keys[1]; 4]);
    }

    #[test]
    fn repeated_key_breaks_tangent_and_collapses_empty_span() {
        let a = [0.; 4];
        let b = [3., 0., 0., 0.];
        let c = [3., 3., 0., 0.];
        assert_eq!(bezier_controls([a, a, b, b])[2], [2., 0., 0., 0.]);
        assert_eq!(bezier_controls([a, b, b, c]), [b; 4]);
        assert_eq!(bezier_controls([b, b, c, c])[1], [3., 1., 0., 0.]);
    }
}

/// Geometry input for a cubic Bézier BLAS. Consecutive spans share their
/// endpoint index so Metal can identify connected segments and cap the strand.
pub(crate) struct BezierGeometry {
    pub linear: bool,
    pub controls: Vec<[f32; 4]>,
    pub segments: Vec<u32>,
    /// Maps a hardware primitive ID back to the left authored key and strand.
    pub source: Vec<[u32; 2]>,
}

impl BezierGeometry {
    /// The convex hull of centre +/- radius controls encloses the swept cubic,
    /// including overshoot between authored keys and linearly tapered ends.
    pub fn span_bounds(&self) -> impl Iterator<Item = ([f32; 3], [f32; 3])> + '_ {
        self.segments.iter().map(|&first| {
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for p in &self.controls[first as usize..first as usize + 4] {
                for axis in 0..3 {
                    lo[axis] = lo[axis].min(p[axis] - p[3]);
                    hi[axis] = hi[axis].max(p[axis] + p[3]);
                }
            }
            (lo, hi)
        })
    }

    pub fn new(points: &[[f32; 4]], counts: &[u32], linear: bool) -> Result<Self, &'static str> {
        let mut total = 0usize;
        for &count in counts {
            if count < 2 {
                return Err("each curve requires at least two points");
            }
            total = total
                .checked_add(count as usize)
                .ok_or("curve point count overflow")?;
        }
        if counts.is_empty() || total != points.len() {
            return Err("curve vertex counts must cover all authored points");
        }
        if points
            .iter()
            .any(|p| !p.iter().all(|v| v.is_finite()) || p[3] < 0.)
        {
            return Err("curve centres must be finite and radii finite and nonnegative");
        }
        let spans = total - counts.len();
        let size = spans
            .checked_mul(3)
            .and_then(|n| n.checked_add(counts.len()))
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or("curve control count exceeds u32")?;
        let mut geometry = Self {
            linear,
            controls: Vec::with_capacity(size),
            segments: Vec::with_capacity(spans),
            source: Vec::with_capacity(spans),
        };
        let mut offset = 0;
        for (strand, &count) in counts.iter().enumerate() {
            let keys = &points[offset..offset + count as usize];
            let last = keys.len() - 1;
            // Keep a segment slot for every authored span. Coincident keys can
            // separate on a later frame without renumbering shading or motion hits.
            for i in 0..last {
                let [a, b, c, d] = bezier_controls([
                    keys[if linear { i } else { i.saturating_sub(1) }],
                    keys[i],
                    keys[i + 1],
                    keys[if linear { i + 1 } else { (i + 2).min(last) }],
                ]);
                if i == 0 {
                    geometry.controls.push(a);
                }
                geometry.segments.push((geometry.controls.len() - 1) as u32);
                geometry.source.push([(offset + i) as u32, strand as u32]);
                geometry.controls.extend_from_slice(&[b, c, d]);
            }
            offset += keys.len();
        }
        Ok(geometry)
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::*;

    #[test]
    fn coincident_keys_preserve_distinct_authored_radii() {
        let keys = [
            [0., 0., 0., 1.],
            [1., 0., 0., 1.],
            [1., 0., 0., 2.],
            [1., 1., 0., 2.],
        ];
        let geometry = BezierGeometry::new(&keys, &[4], false).unwrap();
        assert_eq!(geometry.segments, [0, 3, 6]);
        assert_eq!(geometry.source, [[0, 0], [1, 0], [2, 0]]);
        assert_eq!(geometry.controls[3], keys[1]);
        assert_eq!(geometry.controls[6], keys[2]);
    }

    #[test]
    fn caps_and_source_keys_survive_breaks_and_empty_strands() {
        let p = |x| [x, 0., 0., 1.];
        let keys = [p(1.), p(1.), p(0.), p(1.), p(2.), p(2.), p(3.), p(4.)];
        let geometry = BezierGeometry::new(&keys, &[2, 6], false).unwrap();
        assert_eq!(geometry.segments, [0, 4, 7, 10, 13, 16]);
        assert_eq!(
            geometry.source,
            [[0, 0], [2, 1], [3, 1], [4, 1], [5, 1], [6, 1]]
        );
        for (&first, &[key, _]) in geometry.segments.iter().zip(&geometry.source) {
            assert_eq!(geometry.controls[first as usize], keys[key as usize]);
            assert_eq!(
                geometry.controls[first as usize + 3],
                keys[key as usize + 1]
            );
        }
    }
}
