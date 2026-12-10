//! A ranking function for a natural loop in the final driver module. Every
//! incoming back edge must advance the same phi, and every trip around the
//! loop must cross a branch that keeps that advancement from wrapping.
use super::{Function, Graph};
use spirv::Op;
use std::collections::{HashMap, HashSet};

pub(super) struct Induction<'a> {
    definitions: HashMap<u32, (Op, &'a [u32])>,
    phis: HashMap<u32, Vec<u32>>,
    scalar_widths: HashMap<u32, u32>,
    phi_blocks: HashMap<u32, u32>,
    constant_loads: HashMap<u32, (u32, u32)>,
    graph: &'a Graph,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Add(i64),
    Multiply(u32),
    // Strictly smaller unsigned value whenever the old value is nonzero.
    Shrink,
}

impl<'a> Induction<'a> {
    pub(super) fn new(graph: &'a Graph, function: &'a Function) -> Self {
        let mut definitions = HashMap::new();
        let mut scalar_widths = HashMap::new();
        let mut phi_blocks = HashMap::new();
        let mut constant_loads = HashMap::new();
        let mut phis: HashMap<u32, Vec<u32>> = HashMap::new();
        for (&label, block) in &function.blocks {
            // Slang materializes a literal lookup table on the stack just before
            // indexing it. Track only an adjacent store/access/load, so another
            // write or a call through an alias cannot invalidate the bound.
            let mut store = None;
            let mut access = None;
            let mut words = block.instructions.as_slice();
            while let Some(&head) = words.first() {
                let (inst, rest) = words.split_at((head >> 16) as usize);
                words = rest;
                let Some(op) = Op::from_u32(head & 0xffff) else {
                    continue;
                };
                if let (Op::Load, [_, _, value, ptr, ..], Some((address, range))) =
                    (op, inst, access)
                    && *ptr == address
                {
                    constant_loads.insert(*value, range);
                }
                access = match (op, inst, store) {
                    (
                        Op::AccessChain | Op::InBoundsAccessChain,
                        [_, _, result, ptr, ..],
                        Some((address, range)),
                    ) if *ptr == address => Some((*result, range)),
                    _ => None,
                };
                store = match (op, inst) {
                    (Op::Store, [_, ptr, value, ..]) => graph
                        .composite_ranges
                        .as_ref()
                        .and_then(|ranges| ranges.get(value))
                        .map(|&range| (*ptr, range)),
                    _ => None,
                };
                if inst.len() < 3 || !graph.types.contains(&inst[1]) {
                    continue;
                }
                if let Some(&width) = graph.integer_widths.get(&inst[1]) {
                    scalar_widths.insert(inst[2], width);
                }
                if op == Op::Phi {
                    phi_blocks.insert(inst[2], label);
                }
                if op == Op::Phi && graph.integer_widths.get(&inst[1]) == Some(&32) {
                    phis.entry(label).or_default().push(inst[2]);
                }
                definitions.insert(inst[2], (op, &inst[3..]));
            }
        }
        Self {
            definitions,
            scalar_widths,
            phi_blocks,
            constant_loads,
            phis,
            graph,
        }
    }

    fn step(&self, counter: u32, value: u32) -> Option<Step> {
        let &(op, &[left, right]) = self.definitions.get(&value)? else {
            return None;
        };
        let constant = |id| self.graph.constants.get(&id).copied();
        let other = if left == counter {
            right
        } else if right == counter {
            left
        } else {
            return None;
        };
        match op {
            Op::IMul if constant(other)? > 1 => Some(Step::Multiply(constant(other)?)),
            Op::IAdd => Some(Step::Add(i64::from(constant(other)? as i32))),
            Op::ISub if left == counter => Some(Step::Add(-i64::from(constant(right)? as i32))),
            Op::ShiftRightLogical if left == counter && (1..32).contains(&constant(right)?) => {
                Some(Step::Shrink)
            }
            Op::UDiv if left == counter && constant(right)? > 1 => Some(Step::Shrink),
            Op::UMod if right == counter => Some(Step::Shrink),
            Op::BitwiseAnd => match self.step(counter, other) {
                Some(Step::Add(-1)) => Some(Step::Shrink),
                _ => None,
            },
            _ => None,
        }
    }

    /// Bounds in unsigned bit-pattern order. Truncating an unknown or cyclic
    /// expression to the full range is conservative. Leave signed interpretation
    /// to the comparison, since OpBitcast often follows a packed mask.
    fn range(&self, value: u32, fuel: u32) -> (u32, u32) {
        if let Some(&n) = self.graph.constants.get(&value) {
            return (n, n);
        }
        if let Some(&range) = self.constant_loads.get(&value) {
            return range;
        }
        if fuel == 0 {
            return (0, u32::MAX);
        }
        let range = |v| self.range(v, fuel - 1);
        match self.definitions.get(&value) {
            Some(&(Op::ExtInst, &[set, operation, a, b])) if self.graph.glsl_std == Some(set) => {
                let (la, ha) = range(a);
                let (lb, hb) = range(b);
                if operation == spirv::GlslStd450Op::UMin as u32 {
                    (la.min(lb), ha.min(hb))
                } else if operation == spirv::GlslStd450Op::UMax as u32 {
                    (la.max(lb), ha.max(hb))
                } else {
                    (0, u32::MAX)
                }
            }
            Some(&(Op::Bitcast, &[v])) if self.scalar_widths.get(&value).is_some_and(|width| self.scalar_widths.get(&v) == Some(width)) => range(v),
            Some(&(Op::CompositeExtract, &[v, ..])) if self.constant_loads.contains_key(&v) => {
                range(v)
            }
            Some(&(Op::BitwiseAnd, &[a, b])) => (0, range(a).1.min(range(b).1)),
            Some(&(Op::Select, &[_, a, b])) => {
                let (la, ha) = range(a);
                let (lb, hb) = range(b);
                (la.min(lb), ha.max(hb))
            }
            Some(&(Op::Phi, pairs)) => pairs
                .chunks_exact(2)
                .map(|pair| range(pair[0]))
                .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
                .unwrap_or((0, u32::MAX)),
            _ => (0, u32::MAX),
        }
    }

    fn guarded(
        &self,
        condition: u32,
        truth: bool,
        counter: u32,
        step: Step,
        signed_rank: bool,
    ) -> bool {
        let Some(&(op, operands)) = self.definitions.get(&condition) else {
            return false;
        };
        if let (Op::LogicalNot, [value]) = (op, operands) {
            return self.guarded(*value, !truth, counter, step, signed_rank);
        }
        if (op == Op::LogicalAnd && truth) || (op == Op::LogicalOr && !truth) {
            return operands
                .iter()
                .any(|&value| self.guarded(value, truth, counter, step, signed_rank));
        }
        // If one arm cannot produce the observed branch value, the selector
        // must have chosen the other arm (e.g. select(counter < n, live, false)).
        if let (Op::Select, &[selector, yes, no]) = (op, operands) {
            for (excluded, selected_true) in [(no, true), (yes, false)] {
                if self.graph.bool_literals.get(&excluded) == Some(&!truth)
                    && self.guarded(selector, selected_true, counter, step, signed_rank)
                {
                    return true;
                }
            }
        }
        let &[left, right] = operands else {
            return false;
        };
        let selects_counter_or = |value, bound| {
            matches!(self.definitions.get(&value),
            Some(&(Op::Select, &[_, a, b])) if (a == bound && b == counter) || (b == bound && a == counter))
        };
        let on_left = left == counter || selects_counter_or(left, right);
        let on_right = right == counter || selects_counter_or(right, left);
        if !on_left && !on_right {
            return false;
        }
        let selected = left != counter && right != counter;
        let bound = if on_left { right } else { left };
        let literal = self.graph.constants.get(&bound).copied();
        if (op == Op::INotEqual && truth) || (op == Op::IEqual && !truth) {
            return !signed_rank
                && literal == Some(0)
                && (step == Step::Shrink || step == Step::Add(-1));
        }
        let (less, inclusive, signed) = match op {
            Op::ULessThan => (true, false, false),
            Op::SLessThan => (true, false, true),
            Op::ULessThanEqual => (true, true, false),
            Op::SLessThanEqual => (true, true, true),
            Op::UGreaterThan => (false, false, false),
            Op::SGreaterThan => (false, false, true),
            Op::UGreaterThanEqual => (false, true, false),
            Op::SGreaterThanEqual => (false, true, true),
            _ => return false,
        };
        if signed != signed_rank {
            return false;
        }
        let less = less ^ !on_left ^ !truth;
        let inclusive = inclusive ^ !truth;
        if selected && inclusive {
            return false;
        }
        // Map signed values into unsigned rank order. For a descending step
        // reverse that order too, then apply the common unsigned stride proof.
        let rank = |n| if signed { n ^ (1 << 31) } else { n };
        let (low, high) = if inclusive || !matches!(step, Step::Add(1 | -1) | Step::Shrink) {
            self.range(bound, 8)
        } else {
            (0, u32::MAX)
        };
        let (low, high) = if signed && (low ^ high) >> 31 != 0 {
            (0, u32::MAX)
        } else {
            (rank(low), rank(high))
        };
        let maximum = if less { high } else { u32::MAX - low };
        if let Step::Multiply(k) = step {
            let max_value = if signed { i32::MAX as u32 } else { u32::MAX };
            return less
                && maximum
                    .checked_sub(u32::from(!inclusive))
                    .is_some_and(|last| {
                        (last ^ if signed { 1 << 31 } else { 0 }) <= max_value / k
                    });
        }
        let Some(end) = maximum.checked_add(u32::from(inclusive)) else {
            return false;
        };
        match step {
            Step::Add(delta) if delta != 0 && (delta > 0) == less => {
                crate::counted_loop::strict_unsigned_steps(end, delta.unsigned_abs() as u32)
                    .is_some()
            }
            Step::Shrink => !signed && !less,
            _ => false,
        }
    }

    // Slang lowers short-circuit conjunction to branches joining at a boolean
    // phi. On each incoming edge only its own alternative can reach the latch.
    fn incoming_condition(&self, test: u32, block: u32, previous: Option<u32>) -> u32 {
        if self.phi_blocks.get(&test) == Some(&block)
            && let Some(previous) = previous
            && let Some(pair) = self.definitions[&test]
                .1
                .chunks_exact(2)
                .find(|p| p[1] == previous)
        {
            return pair[0];
        }
        test
    }

    pub(super) fn proves(&self, function: &Function, header: u32, body: &HashSet<u32>) -> bool {
        self.phis
            .get(&header)
            .into_iter()
            .flatten()
            .any(|&counter| {
                let incoming = self.definitions[&counter].1;
                let mut back = incoming
                    .chunks_exact(2)
                    .filter(|pair| body.contains(&pair[1]));
                let Some(first) = back.next() else {
                    return false;
                };
                let Some(step) = self.step(counter, first[0]) else {
                    return false;
                };
                if back.any(|pair| self.step(counter, pair[0]) != Some(step)) {
                    return false;
                }
                [false, true].into_iter().any(|signed_rank| {
                    if matches!(step, Step::Multiply(_))
                        && !incoming
                            .chunks_exact(2)
                            .filter(|pair| !body.contains(&pair[1]))
                            .all(|pair| {
                                let (lo, hi) = self.range(pair[0], 8);
                                lo > 0 && (!signed_rank || hi <= i32::MAX as u32)
                            })
                    {
                        return false;
                    }
                    let mut pending = vec![(None, header)];
                    let mut seen = HashSet::new();
                    while let Some((previous, label)) = pending.pop() {
                        if !body.contains(&label) || !seen.insert((previous, label)) {
                            continue;
                        }
                        let block = &function.blocks[&label];
                        for (index, &target) in block.edges.iter().enumerate() {
                            if block.condition.is_some_and(|test| {
                                let test = self.incoming_condition(test, label, previous);
                                self.graph
                                    .bool_literals
                                    .get(&test)
                                    .is_some_and(|&value| value != (index == 0))
                                    || self.guarded(test, index == 0, counter, step, signed_rank)
                            }) {
                                continue;
                            }
                            if target == header {
                                return false;
                            }
                            pending.push((Some(label), target));
                        }
                    }
                    true
                })
            })
    }
}
