//! Quotients whose numerator terms are each weighted by a non-negative part
//! of the denominator, such as `x*c/max(x, eps)`, `c*c/(c + k)` or
//! `(a*u + b*v)/max(a + b, eps)`. Bounding such a ratio by the numerator's
//! maximum over the denominator's minimum is sound but can be loose by the
//! inverse epsilon.
//!
//! The numerator is decomposed in its own evaluation order as
//! `sum_j w_j*c_j + E`: each weight `w_j` is a denominator addend with a
//! non-negative enclosure, used only where the numerator evaluates that same
//! value (never a regrouped or equal-valued product: binary32 underflow
//! depends on grouping), each cofactor `c_j` encloses the other operands
//! multiplied in after the weight, including every rounding, and `E` bounds
//! the absolute error of flushed or subnormal results, amplified by every
//! later multiplication. When the denominator is provably at least the sum of
//! the weights, the quotient is a combination of the `c_j` with non-negative
//! coefficients summing to at most one (less the denominator's rounding),
//! plus `E` over the denominator's minimum.
//!
//! Two operands are the same value only when they are the same expression,
//! the same load within one emit, or loads of a local that is stored once,
//! at the top level of the function, before the load. Such a load is
//! replaced by the stored expression.
//!
//! # Termination
//!
//! Expressions form a graph, not a tree: one subexpression can be an operand
//! of many nodes (`s = s + s` repeated twenty times names 2^20 paths through
//! 21 nodes), and an identity test can follow a projection chain as long as
//! the function. Depth and distinct-leaf limits bound neither, so every unit
//! of graph work charges one visit to a single budget of `MAX_QUOTIENT_WORK_VISITS` per
//! quotient before it is done: each call of a walk (`atoms`, `decompose`,
//! `contains`, `covers`), each edge followed (a broadcast or single-store
//! load in `canonical`, a projection or load in `same_operand`) and each
//! numerator form combined in `decompose`. Between two charges the work is
//! constant: a few hash lookups, at most `MAX_QUOTIENT_ATOMS_BEFORE_WALK + 1` identity tests that
//! follow no edge, or at most `MAX_QUOTIENT_WEIGHTS` interval operations over at most
//! four lanes (nested values fail `lanes` and end the proof). Loops that do
//! not charge themselves (the `2^MAX_QUOTIENT_WEIGHTS` splits in `covers`, the forms
//! tried in `enclose`) make a charged call on every iteration. Once the
//! budget is spent every charge fails, the asking walk answers "not proved"
//! or "not the same", and `enclose` returns `None`: the ordinary interval
//! enclosure applies, which is sound and only looser. After that, each frame
//! within the walk depth limit finishes in at most `2^MAX_QUOTIENT_WEIGHTS` cheap
//! iterations. Which locals are stored once and where each expression is
//! evaluated are facts of the function, not of a quotient: `Places` reads
//! them in one pass, which the interpreter caches per function. No subtree
//! result is cached, so a weight reached twice through a sum is counted twice
//! in the rounding allowance, as it is evaluated twice.
use super::*;
use std::collections::HashMap;
use vork_limits::shader_proof::{
    MAX_QUOTIENT_ATOMS_BEFORE_WALK, MAX_QUOTIENT_DECOMPOSITIONS, MAX_QUOTIENT_WALK_DEPTH,
    MAX_QUOTIENT_WORK_VISITS, MAX_QUOTIENT_WEIGHTS,
};

/// The relative error of one rounded operation, allowing a one-ULP result.
const ROUNDING: f64 = 1. / 8_388_608.;

struct Relation<'a> {
    function: &'a naga::Function,
    emit: &'a std::ops::Range<u32>,
    read: &'a dyn Fn() -> std::rc::Rc<Places>,
    /// Denominator maxima and sums between the weights and the quotient.
    operations: std::cell::Cell<usize>,
    /// Calls charged by every walk; see Termination in the module doc.
    visits: std::cell::Cell<usize>,
    places: std::cell::OnceCell<std::rc::Rc<Places>>,
}

/// A function's local stores and evaluation positions.
pub(in crate::effects) struct Places {
    locals: HashMap<naga::Handle<naga::LocalVariable>, Local>,
    /// The top-level statement whose emits evaluate each expression index.
    positions: HashMap<u32, usize>,
    /// Every store was attributed to its local; otherwise no load is replaced.
    attributed: bool,
}

#[derive(Default)]
struct Local {
    stores: usize,
    /// Passed by pointer to a call.
    escaped: bool,
    /// The first whole-variable store in the top-level block, and its value.
    top: Option<(usize, naga::Handle<E>)>,
}

/// A numerator node as `sum(weight*cofactor) + error`, `|error| <= error`.
#[derive(Clone)]
struct Form {
    terms: Vec<(naga::Handle<E>, Value)>,
    error: f64,
}

/// The enclosure of `left / right`, or `None` when no term relation is provable.
pub(super) fn enclose(
    function: &naga::Function, emit: &std::ops::Range<u32>, places: &dyn Fn() -> std::rc::Rc<Places>,
    left: naga::Handle<E>, right: naga::Handle<E>, get: &impl Fn(naga::Handle<E>) -> Value,
) -> Option<Value> {
    let relation = Relation {
        function, emit, read: places, operations: std::cell::Cell::new(0), visits: std::cell::Cell::new(0),
        places: std::cell::OnceCell::new(),
    };
    let minimum = f64::from(f32::MIN_POSITIVE);
    let numerator = get(left);
    let nan = lanes(&numerator)?.into_iter().any(|(_, _, nan)| nan);
    let denominator = lanes(&get(right))?;
    let smallest = denominator.iter().map(|&(lo, _, _)| lo).fold(f64::INFINITY, f64::min);
    if denominator.iter().any(|&(_, hi, nan)| nan || !hi.is_finite()) || smallest < minimum {
        return None;
    }
    // Candidate weights are the denominator's addends with a non-negative,
    // finite, non-NaN enclosure.
    let mut atoms = Vec::new();
    relation.atoms(right, &mut atoms, 0)?;
    atoms.retain(|&atom| lanes(&get(atom)).is_some_and(|l| l.iter().all(|&(lo, hi, nan)| !nan && lo >= 0. && hi.is_finite())));
    if atoms.is_empty() { return None; }
    let forms = relation.decompose(left, &atoms, get, 0)?;
    let form = forms.into_iter().find(|form| {
        let weights = form.terms.iter().map(|&(weight, _)| weight).collect::<Vec<_>>();
        relation.covers(right, &weights, get, 0)
    })?;
    // A spent budget may have cut any walk short; prove nothing then.
    if relation.spent() { return None; }
    // The quotient lies in the hull of zero and every term's cofactor.
    let mut hull: Vec<(f64, f64)> = Vec::new();
    for (_, cofactor) in &form.terms {
        let rest = lanes(cofactor)?;
        if hull.len() > 1 && rest.len() > 1 && hull.len() != rest.len() { return None; }
        let width = hull.len().max(rest.len());
        hull = (0..width).map(|i| {
            let (lo, hi) = hull.get(if hull.len() == 1 { 0 } else { i }).copied().unwrap_or((0., 0.));
            let (a, b, _) = rest[if rest.len() == 1 { 0 } else { i }];
            (lo.min(a), hi.max(b))
        }).collect();
    }
    if denominator.len() > 1 && hull.len() > 1 && denominator.len() != hull.len() { return None; }
    let width = hull.len().max(denominator.len());
    // Each denominator maximum or sum of non-negative addends loses at most
    // one relative rounding and three flushed subnormals (two operands and
    // the result), so the weights' coefficients sum to at most `scale`.
    let operations = relation.operations.get() as f64;
    let scale = (1. + 3. * operations * minimum / smallest) / (1. - ROUNDING).powf(operations);
    let error = form.error / smallest;
    // The division rounds within 2.5 ULP and may flush its result; two more
    // ULP cover this f64 endpoint arithmetic.
    let parts = (0..width).map(|i| {
        let (lo, hi) = hull[if hull.len() == 1 { 0 } else { i }];
        enclosure_ulps(lo * scale - error - minimum, hi * scale + error + minimum, 6)
    }).collect::<Vec<_>>();
    let value = if matches!(numerator, Value::Parts(_)) || matches!(get(right), Value::Parts(_)) {
        Value::parts(parts)
    } else {
        parts.into_iter().next()?
    };
    lanes(&value)?;
    Some(if nan { possibly_nan(value) } else { value })
}

/// Each lane stepped outward by `ulps`, keeping NaN flags.
fn widen(value: Value, ulps: usize) -> Option<Value> {
    Some(match value {
        Value::Parts(parts) => Value::Parts(parts.into_iter().map(|p| widen(p, ulps)).collect::<Option<_>>()?),
        Value::PossiblyNaN(value) => possibly_nan(widen(*value, ulps)?),
        value => {
            let (lo, hi) = bounds(&value)?;
            let value = enclosure_ulps(lo, hi, ulps);
            bounds(&value)?;
            value
        }
    })
}

/// The largest finite magnitude over every lane.
fn magnitude(value: &Value) -> Option<f64> {
    let largest = lanes(value)?.into_iter().map(|(lo, hi, _)| lo.abs().max(hi.abs())).fold(0., f64::max);
    largest.is_finite().then_some(largest)
}

/// Per-lane bounds and NaN flags of a scalar or flat vector.
fn lanes(value: &Value) -> Option<Vec<(f64, f64, bool)>> {
    let lane = |v: &Value| bounds(v).map(|(lo, hi)| (lo, hi, matches!(v, Value::PossiblyNaN(_))));
    match value {
        Value::Parts(parts) => parts.iter().map(lane).collect(),
        value => lane(value).map(|l| vec![l]),
    }
}

/// The narrower of two sound enclosures of one value, lane by lane; `b` is
/// the ordinary interval result.
pub(super) fn intersect(a: Value, b: Value) -> Value {
    match (a, b) {
        (Value::Parts(a), Value::Parts(b)) if a.len() == b.len() =>
            Value::Parts(a.into_iter().zip(b).map(|(a, b)| intersect(a, b)).collect()),
        (Value::Parts(a), b) => Value::Parts(a.into_iter().map(|a| intersect(a, b.clone())).collect()),
        (a, Value::Parts(b)) => Value::Parts(b.into_iter().map(|b| intersect(a.clone(), b)).collect()),
        (a, b) => {
            let (Some((p, q)), Some((r, s))) = (bounds(&a), bounds(&b)) else {
                return if bounds(&a).is_some() { a } else { b };
            };
            let (lo, hi) = (p.max(r), q.min(s));
            // Disjoint enclosures mean one proof is wrong; keep the ordinary one.
            if lo > hi { return b; }
            // Either proof that the value cannot be NaN suffices.
            let nan = matches!(a, Value::PossiblyNaN(_)) && matches!(b, Value::PossiblyNaN(_));
            let value = if lo.to_bits() == hi.to_bits() { Value::Number(lo) } else { Value::NumberRange(lo, hi) };
            if nan { possibly_nan(value) } else { value }
        }
    }
}

impl Relation<'_> {
    fn expressions(&self) -> &naga::Arena<E> { &self.function.expressions }

    /// Follow single-store locals and lane broadcasts to the defining
    /// expression, at most 64 edges, each charged.
    fn canonical(&self, mut handle: naga::Handle<E>) -> naga::Handle<E> {
        for _ in 0..64 {
            let next = match self.expressions()[handle] {
                E::Splat { value, .. } => value,
                E::Load { pointer } => match self.definition(handle, pointer) {
                    Some(value) => value,
                    None => return handle,
                },
                _ => return handle,
            };
            // A spent budget discards the whole proof; stopping here is safe.
            if !self.charge() { return handle; }
            handle = next;
        }
        handle
    }

    /// The value a load reads when its local is stored exactly once, at the
    /// top level and before the load, and never passed by pointer.
    fn definition(&self, load: naga::Handle<E>, pointer: naga::Handle<E>) -> Option<naga::Handle<E>> {
        self.places().single_store(self.function, load, pointer)
    }

    fn places(&self) -> &Places { self.places.get_or_init(|| (self.read)()) }

    fn same(&self, a: naga::Handle<E>, b: naga::Handle<E>) -> bool {
        let (a, b) = (self.canonical(a), self.canonical(b));
        a == b || same_operand(self.expressions(), self.emit, a, b, &mut || self.charge())
    }

    /// Charge one visit before a walk's call does any work; false once the
    /// budget is spent.
    fn charge(&self) -> bool {
        self.visits.set(self.visits.get().saturating_add(1));
        !self.spent()
    }

    fn spent(&self) -> bool { self.visits.get() > MAX_QUOTIENT_WORK_VISITS }

    /// The numerator node as weighted terms in its own evaluation order, one
    /// form per choice of which product operand carries the weights.
    fn decompose(&self, handle: naga::Handle<E>, atoms: &[naga::Handle<E>],
        get: &impl Fn(naga::Handle<E>) -> Value, depth: usize) -> Option<Vec<Form>> {
        use naga::BinaryOperator as B;
        let minimum = f64::from(f32::MIN_POSITIVE);
        if depth > MAX_QUOTIENT_WALK_DEPTH || !self.charge() { return None; }
        let handle = self.canonical(handle);
        // A finite enclosure in program order rules out overflow here.
        magnitude(&get(handle))?;
        if let Some(&weight) = atoms.iter().find(|&&atom| self.same(atom, handle)) {
            return Some(vec![Form { terms: vec![(weight, Value::Number(1.))], error: 0. }]);
        }
        let forms = match self.expressions()[handle] {
            E::Binary { op: B::Multiply, left, right } => {
                // Either operand may carry the weights; the other is only
                // enclosed. A flushed weighted operand, the product's rounding
                // and its flushed result all scale with that operand.
                let sides: &[_] = if self.same(left, right) { &[(left, right)] } else { &[(left, right), (right, left)] };
                let mut forms = Vec::new();
                for &(weighted, other) in sides {
                    let Some(inner) = self.decompose(weighted, atoms, get, depth + 1) else { continue };
                    let factor = get(other);
                    let Some(size) = magnitude(&factor) else { continue };
                    for form in inner {
                        if !self.charge() { return None; }
                        let terms = form.terms.into_iter().map(|(weight, cofactor)|
                            Some((weight, widen(binary(B::Multiply, cofactor, factor.clone()), 2)?)))
                            .collect::<Option<Vec<_>>>();
                        let Some(terms) = terms else { continue };
                        forms.push(Form { terms, error: (form.error + minimum) * size * (1. + ROUNDING) + minimum });
                        if forms.len() > MAX_QUOTIENT_DECOMPOSITIONS { return None; }
                    }
                }
                forms
            }
            E::Binary { op: op @ (B::Add | B::Subtract), left, right } => {
                let (left, right) = (self.decompose(left, atoms, get, depth + 1)?, self.decompose(right, atoms, get, depth + 1)?);
                if left.len().checked_mul(right.len()).is_none_or(|n| n > MAX_QUOTIENT_DECOMPOSITIONS) { return None; }
                let mut forms = Vec::new();
                for a in &left {
                    for b in &right {
                        if !self.charge() { return None; }
                        if a.terms.len() + b.terms.len() > MAX_QUOTIENT_WEIGHTS { continue; }
                        let signed = b.terms.iter().map(|(w, c)| (*w, if op == B::Add { c.clone() } else { negate(c.clone()) }));
                        let terms = a.terms.iter().cloned().chain(signed)
                            .map(|(weight, cofactor)| Some((weight, widen(cofactor, 2)?)))
                            .collect::<Option<Vec<_>>>();
                        let Some(terms) = terms else { continue };
                        forms.push(Form { terms, error: (a.error + b.error + 2. * minimum) * (1. + ROUNDING) + minimum });
                    }
                }
                forms
            }
            E::Unary { op: naga::UnaryOperator::Negate, expr } => self.decompose(expr, atoms, get, depth + 1)?
                .into_iter().map(|form| Form { terms: form.terms.into_iter().map(|(w, c)| (w, negate(c))).collect(), ..form }).collect(),
            _ => return None,
        };
        (!forms.is_empty()).then_some(forms)
    }

    /// The denominator's addends, through maxima and sums.
    fn atoms(&self, handle: naga::Handle<E>, atoms: &mut Vec<naga::Handle<E>>, depth: usize) -> Option<()> {
        if depth > MAX_QUOTIENT_WALK_DEPTH || atoms.len() > MAX_QUOTIENT_ATOMS_BEFORE_WALK || !self.charge() { return None; }
        let handle = self.canonical(handle);
        match self.expressions()[handle] {
            E::Math { fun: naga::MathFunction::Max, arg, arg1: Some(other), .. }
            | E::Binary { op: naga::BinaryOperator::Add, left: arg, right: other } => {
                self.operations.set(self.operations.get() + 1);
                self.atoms(arg, atoms, depth + 1)?;
                self.atoms(other, atoms, depth + 1)
            }
            _ => {
                if !atoms.iter().any(|&a| self.same(a, handle)) { atoms.push(handle); }
                Some(())
            }
        }
    }

    /// Whether the denominator's maxima and sums reach an addend that is `need`.
    fn contains(&self, handle: naga::Handle<E>, need: naga::Handle<E>, depth: usize) -> bool {
        if depth > MAX_QUOTIENT_WALK_DEPTH || !self.charge() { return false; }
        let handle = self.canonical(handle);
        if self.same(handle, need) { return true; }
        match self.expressions()[handle] {
            E::Math { fun: naga::MathFunction::Max, arg, arg1: Some(other), .. }
            | E::Binary { op: naga::BinaryOperator::Add, left: arg, right: other } =>
                self.contains(arg, need, depth + 1) || self.contains(other, need, depth + 1),
            _ => false,
        }
    }

    /// Whether `denominator >= sum(needs)` for non-negative `needs`, lane by lane.
    fn covers(&self, denominator: naga::Handle<E>, needs: &[naga::Handle<E>],
        get: &impl Fn(naga::Handle<E>) -> Value, depth: usize) -> bool {
        use naga::BinaryOperator as B;
        if depth > MAX_QUOTIENT_WALK_DEPTH || needs.len() > MAX_QUOTIENT_WEIGHTS || !self.charge() { return false; }
        let denominator = self.canonical(denominator);
        if needs.is_empty() {
            return lanes(&get(denominator)).is_some_and(|l| l.iter().all(|&(lo, _, nan)| !nan && lo >= 0.));
        }
        if let [need] = needs {
            if self.same(denominator, *need) { return true; }
        }
        match self.expressions()[denominator] {
            // A non-NaN maximum is at least each operand.
            E::Math { fun: naga::MathFunction::Max, arg, arg1: Some(other), .. } => [arg, other].into_iter().any(|side|
                needs.iter().all(|&need| self.contains(side, need, 0)) && self.covers(side, needs, get, depth + 1)),
            // A rounded sum of non-negative addends is at least their exact
            // sum less one ULP per addition, or a flushed subnormal. A weight
            // goes to the side that has it; only one both sides have is split.
            E::Binary { op: B::Add, left, right } => {
                let mut forced = (Vec::new(), Vec::new());
                let mut free = Vec::new();
                for &need in needs {
                    match (self.contains(left, need, 0), self.contains(right, need, 0)) {
                        (true, true) => free.push(need),
                        (true, false) => forced.0.push(need),
                        (false, true) => forced.1.push(need),
                        (false, false) => return false,
                    }
                }
                (0u32..1 << free.len()).any(|mask| {
                    let (mut a, mut b) = forced.clone();
                    for (i, &need) in free.iter().enumerate() {
                        if mask & (1 << i) != 0 { a.push(need) } else { b.push(need) }
                    }
                    self.covers(left, &a, get, depth + 1) && self.covers(right, &b, get, depth + 1)
                })
            }
            _ => false,
        }
    }
}

impl Places {
    /// Every local's stores and every expression's top-level position, in
    /// one pass over the expressions and one over the body.
    pub(in crate::effects) fn new(function: &naga::Function) -> Places {
        // Each pointer's local: a projection's base precedes it in the arena,
        // so one forward pass finds every root. Without that order no store
        // can be attributed, so no load is replaced.
        let mut roots = Vec::with_capacity(function.expressions.len());
        for (handle, expression) in function.expressions.iter() {
            roots.push(match *expression {
                E::LocalVariable(variable) => Some(variable),
                E::Access { base, .. } | E::AccessIndex { base, .. } if base.index() < handle.index() => roots[base.index()],
                E::Access { .. } | E::AccessIndex { .. } =>
                    return Places { locals: HashMap::new(), positions: HashMap::new(), attributed: false },
                _ => None,
            });
        }
        let root = |pointer: naga::Handle<E>| roots[pointer.index()];
        let mut locals = HashMap::<_, Local>::new();
        let mut positions = HashMap::new();
        for (index, statement) in function.body.iter().enumerate() {
            if let S::Store { pointer, value } = statement {
                if let E::LocalVariable(variable) = function.expressions[*pointer] {
                    locals.entry(variable).or_default().top.get_or_insert((index, *value));
                }
            }
            visit_statement(statement, 0, &mut |s, _| match s {
                S::Store { pointer, .. } => if let Some(variable) = root(*pointer) {
                    locals.entry(variable).or_default().stores += 1;
                },
                S::Call { arguments, .. } => for &argument in arguments {
                    if let Some(variable) = root(argument) { locals.entry(variable).or_default().escaped = true; }
                },
                S::Emit(range) => for i in range.index_range() { positions.entry(i).or_insert(index); },
                _ => {}
            });
        }
        Places { locals, positions, attributed: true }
    }

    /// The value a load reads when its local is stored exactly once, at the
    /// top level and before the load, and never passed by pointer.
    pub(super) fn single_store(
        &self, function: &naga::Function, load: naga::Handle<E>, pointer: naga::Handle<E>,
    ) -> Option<naga::Handle<E>> {
        let E::LocalVariable(variable) = function.expressions[pointer] else { return None };
        if !self.attributed { return None; }
        let local = self.locals.get(&variable);
        if local.is_some_and(|local| local.escaped) { return None; }
        match (local.map_or(0, |local| local.stores), function.local_variables[variable].init) {
            (0, Some(init)) => Some(init),
            (1, _) => {
                // The one store must be a whole-variable store in the top-level block.
                let (stored, value) = local?.top?;
                (*self.positions.get(&(load.index() as u32))? > stored).then_some(value)
            }
            _ => None,
        }
    }
}

fn visit_statement(statement: &S, depth: usize, f: &mut impl FnMut(&S, usize)) {
    f(statement, depth);
    let mut nested = |block: &naga::Block| for s in block.iter() { visit_statement(s, depth + 1, f); };
    match statement {
        S::Block(block) => nested(block),
        S::If { accept, reject, .. } => { nested(accept); nested(reject); }
        S::Switch { cases, .. } => for case in cases { nested(&case.body); },
        S::Loop { body, continuing, .. } => { nested(body); nested(continuing); }
        _ => {}
    }
}
