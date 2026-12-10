//! Tiny 2D vector + cubic helpers shared by curve fitting (`fit.rs`) and the
//! path geometry operations. Plain `f64` math, no allocation.

use std::ops::{Add, Mul, Neg, Sub};

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct V2 {
    pub x: f64,
    pub y: f64,
}

pub const fn v2(x: f64, y: f64) -> V2 {
    V2 { x, y }
}

impl V2 {
    pub fn dot(self, o: V2) -> f64 {
        self.x * o.x + self.y * o.y
    }
    /// z of the 3D cross product.
    pub fn cross(self, o: V2) -> f64 {
        self.x * o.y - self.y * o.x
    }
    pub fn len(self) -> f64 {
        self.x.hypot(self.y)
    }
    pub fn len2(self) -> f64 {
        self.x * self.x + self.y * self.y
    }
    pub fn dist(self, o: V2) -> f64 {
        (self - o).len()
    }
    /// Unit vector, or `None` for a (near-)zero vector.
    pub fn unit(self) -> Option<V2> {
        let l = self.len();
        (l > 1e-12 && l.is_finite()).then(|| v2(self.x / l, self.y / l))
    }
    pub fn lerp(self, o: V2, t: f64) -> V2 {
        v2(self.x + (o.x - self.x) * t, self.y + (o.y - self.y) * t)
    }
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

impl Add for V2 {
    type Output = V2;
    fn add(self, o: V2) -> V2 {
        v2(self.x + o.x, self.y + o.y)
    }
}
impl Sub for V2 {
    type Output = V2;
    fn sub(self, o: V2) -> V2 {
        v2(self.x - o.x, self.y - o.y)
    }
}
impl Mul<f64> for V2 {
    type Output = V2;
    fn mul(self, k: f64) -> V2 {
        v2(self.x * k, self.y * k)
    }
}
impl Neg for V2 {
    type Output = V2;
    fn neg(self) -> V2 {
        v2(-self.x, -self.y)
    }
}

/// A cubic Bézier `[p0, c1, c2, p3]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cubic(pub [V2; 4]);

impl Cubic {
    /// Conservative finite-chord test, shared by conversion and flattening.
    pub fn is_chord(&self, distance_epsilon: f64, parameter_epsilon: f64) -> bool {
        let [p0, p1, p2, p3] = self.0;
        let d = p3 - p0;
        let length = d.len();
        if length <= 1e-12 {
            return p1.dist(p0) <= distance_epsilon && p2.dist(p0) <= distance_epsilon;
        }
        [p1, p2].into_iter().all(|p| {
            let v = p - p0;
            let t = v.dot(d) / (length * length);
            v.cross(d).abs() / length <= distance_epsilon
                && (-parameter_epsilon..=1.0 + parameter_epsilon).contains(&t)
        })
    }

    pub fn eval(&self, t: f64) -> V2 {
        let [p0, p1, p2, p3] = self.0;
        let mt = 1.0 - t;
        p0 * (mt * mt * mt) + p1 * (3.0 * mt * mt * t) + p2 * (3.0 * mt * t * t) + p3 * (t * t * t)
    }

    /// First derivative.
    pub fn d1(&self, t: f64) -> V2 {
        let [p0, p1, p2, p3] = self.0;
        let mt = 1.0 - t;
        (p1 - p0) * (3.0 * mt * mt) + (p2 - p1) * (6.0 * mt * t) + (p3 - p2) * (3.0 * t * t)
    }

    /// Second derivative.
    pub fn d2(&self, t: f64) -> V2 {
        let [p0, p1, p2, p3] = self.0;
        (p2 - p1 * 2.0 + p0) * (6.0 * (1.0 - t)) + (p3 - p2 * 2.0 + p1) * (6.0 * t)
    }
}
