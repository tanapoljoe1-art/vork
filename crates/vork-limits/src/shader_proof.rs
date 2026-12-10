//! Work limits for optional shader interval proof refinements.

/// Most weights one quotient decomposition may use.
pub const MAX_QUOTIENT_WEIGHTS: usize = 8;
/// Stop walking for further quotient atoms once the collected count exceeds this.
pub const MAX_QUOTIENT_ATOMS_BEFORE_WALK: usize = 16;
/// Most alternative quotient decompositions of an expression node.
pub const MAX_QUOTIENT_DECOMPOSITIONS: usize = 256;
/// Charged graph work per quotient, including projection and load hops.
pub const MAX_QUOTIENT_WORK_VISITS: usize = 1 << 15;
/// Deepest admitted recursive quotient walk step, with the root at depth zero.
pub const MAX_QUOTIENT_WALK_DEPTH: usize = 32;

/// Maximum slabs for refining a carrier-wide absorption + scattering bound.
pub const MAX_CARRIER_SLABS: usize = 16;
