//! moda-color: deterministic colour lookup tables, maths for adjustment passes in `moda-engine`,
//! and the shared forgiving CSS color parser used by `moda-text` and `moda-scene`.
//!
//! Determinism: no platform transcendentals (they differ between targets), no hash maps, clock or
//! concurrency. `tests/lint.rs` checks the source.

pub mod css;
pub mod fmath;
pub mod tables;
