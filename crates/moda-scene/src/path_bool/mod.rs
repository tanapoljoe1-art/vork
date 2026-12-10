//! Boolean path operations (union / subtract / intersect / exclude) over the
//! `PathPoint` shape, backed by `flo_curves`' curve-exact bezier arithmetic.
//!
//! Every answer is checked against a second, polygon lane (`overlay.rs`:
//! `i_overlay`'s integer booleans on flattened operands). flo_curves loses or
//! doubles pieces on some inputs (Blob Brush outlines, near-duplicate shapes,
//! arrangements of self-intersecting paths), and when its answer and the
//! polygon lane's are not the same region, the polygon answer, refitted to
//! curves, is what ships. `quality_tests.rs` measures both lanes against a
//! raster.
//!
//! Semantics: `subtract` is `operands[0] − union(rest)`; union / intersect /
//! exclude fold left→right. All operands must already share one coordinate
//! space — the caller rebases.
//!
//! Each operand is read under its own fill rule, matching what the renderers
//! paint: `nonzero` fills where the **signed winding number is non-zero** (so
//! an inner loop wound against its outer is a hole, as lyon's
//! `FillRule::NonZero` draws it, and as Figma paste and SVG import both
//! encode holes), and `evenodd` fills by **parity**. The result is always
//! emitted as `evenodd`, which both renderers draw correctly for compound
//! paths.
//!
//! Degenerate-input scrubbing (`convert::points_to_subpaths`), the pre-solve
//! caps in `solve.rs` and the no-panic fuzz tests guard against solver panics,
//! and native builds additionally wrap the solve in `catch_unwind`, converting
//! any panic into a `solver_failed` error. flo_curves is vendored with its one
//! known panic removed: its ray-collision sort used a comparator that is not a
//! total order, which Rust 1.81+ sort panics on (`panic_fuzz_tests.rs`).

mod bucket;
mod convert;
mod overlay;
mod solve;

#[cfg(test)]
mod large_tests;
#[cfg(test)]
mod panic_fuzz_tests;
#[cfg(test)]
mod prop_tests;
#[cfg(test)]
mod quality_tests;
#[cfg(test)]
mod tests;

/// The `PathPoint` shape. Reuses the blend module's representation rather than
/// defining a second one.
pub use crate::blend::BlendPathPoint as PathPoint;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanOp {
    Union,
    Subtract,
    Intersect,
    Exclude,
}

impl BooleanOp {
    pub fn from_token(s: &str) -> Option<BooleanOp> {
        Some(match s {
            "union" => BooleanOp::Union,
            "subtract" => BooleanOp::Subtract,
            "intersect" => BooleanOp::Intersect,
            "exclude" => BooleanOp::Exclude,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillRule {
    NonZero,
    EvenOdd,
}

#[derive(Debug, Clone)]
pub struct BooleanOperand {
    pub points: Vec<PathPoint>,
    pub fill_rule: FillRule,
}

#[derive(Debug, Clone)]
pub struct BooleanRequest {
    pub op: BooleanOp,
    pub operands: Vec<BooleanOperand>,
    /// Absolute snapping tolerance in path units; clamped to [1e-4, 1].
    pub accuracy: Option<f64>,
}

pub use crate::path_geom::bounds::Bounds;

#[derive(Debug, Clone)]
pub enum BooleanOutcome {
    Shape {
        points: Vec<PathPoint>,
        subpath_count: usize,
        bounds: Bounds,
    },
    Empty,
}

/// A typed failure. `code` is the stable contract token the TS client switches
/// on; `message` is developer-facing only.
#[derive(Debug, Clone)]
pub struct BooleanError {
    pub code: String,
    pub message: String,
    pub operand_index: Option<usize>,
}

/// Solve a boolean request. Pure; never panics on native (the solver runs under
/// `catch_unwind`, surfacing a `solver_failed` error instead).
pub fn boolean_paths(request: &BooleanRequest) -> Result<BooleanOutcome, BooleanError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| solve::solve(request))) {
            Ok(result) => result,
            Err(_) => Err(BooleanError {
                code: "solver_failed".to_string(),
                message: "the boolean solver panicked on this input".to_string(),
                operand_index: None,
            }),
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        solve::solve(request)
    }
}
