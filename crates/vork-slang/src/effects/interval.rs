//! Finite f32 enclosures for medium certification, using the effect interpreter's
//! resolved calls, stores, immutable words, branch joins and fixed-loop execution.
//! Unsupported operations stay unknown; resource validation stubs are never proofs.
use super::*;
mod quotient;
pub(super) use quotient::Places;

pub(super) fn bounds(v: &Value) -> Option<(f64, f64)> {
    let (mut a,mut b)=match *v {
        Value::PossiblyNaN(ref value) => return bounds(value),
        Value::Integer(n) => (n as f64,n as f64),
        Value::IntegerRange(a,b) if a<=b => (a as f64,b as f64),
        Value::Number(n) if n.is_finite() => (n,n),
        Value::NumberRange(a,b) if a<f64::INFINITY && b>f64::NEG_INFINITY && a<=b => (a,b),
        _ => return None,
    };
    // Shader inputs and literal operands can flush too, before an operation.
    if a>0. && a<f64::from(f32::MIN_POSITIVE) {a=0.;}
    if b<0. && b> -f64::from(f32::MIN_POSITIVE) {b=-0.;}
    Some((a,b))
}

// A bounded operation can still propagate NaN from an unknown operand.
// Its numeric range is usable for extinction, but cannot select a branch.
pub(super) fn possibly_nan(value: Value) -> Value {
    match value {
        Value::Number(_) | Value::NumberRange(..) => Value::PossiblyNaN(Box::new(value)),
        Value::PossiblyNaN(_) => value,
        Value::Parts(parts) => Value::Parts(parts.into_iter().map(possibly_nan).collect()),
        _ => Value::Unknown,
    }
}

fn may_be_nan(value: &Value) -> bool {
    matches!(value, Value::PossiblyNaN(_)) || bounds(value).is_none()
}

fn enclosure(lo:f64,hi:f64)->Value {enclosure_ulps(lo,hi,1)}
fn enclosure_ulps(lo: f64, hi: f64, ulps:usize) -> Value {
    if lo.is_nan() || hi.is_nan() || lo>hi || lo==f64::INFINITY || hi==f64::NEG_INFINITY {return Value::Unknown;}
    // Round outward at every operation, including possible flush-to-zero. The
    // additional representable neighbour also covers f64 endpoint rounding.
    let mut a=lo as f32;let mut b=hi as f32;
    for _ in 0..ulps {a=a.next_down();b=b.next_up();}
    if lo.is_finite() && !a.is_finite() || hi.is_finite() && !b.is_finite() {return Value::Unknown;}
    let lo=f64::from(a);let hi=f64::from(b);
    Value::NumberRange(if lo>0. && lo<f64::from(f32::MIN_POSITIVE) {0.}else{lo},
        if hi<0. && hi> -f64::from(f32::MIN_POSITIVE) {0.}else{hi})
}
pub(super) fn binary(op:naga::BinaryOperator,a:Value,b:Value) -> Value {
    use naga::BinaryOperator as B;
    match (a,b) {
        (Value::Parts(a),Value::Parts(b)) if a.len()==b.len()=>Value::Parts(a.into_iter().zip(b).map(|(a,b)|binary(op,a,b)).collect()),
        (Value::Parts(a),b)=>Value::Parts(a.into_iter().map(|a|binary(op,a,b.clone())).collect()),
        (a,Value::Parts(b))=>Value::Parts(b.into_iter().map(|b|binary(op,a.clone(),b)).collect()),
        (Value::PossiblyNaN(a), b) => possibly_nan(binary(op, *a, b)),
        (a, Value::PossiblyNaN(b)) => possibly_nan(binary(op, a, *b)),
        (a,b)=> {
            let (Some((a,b)),Some((c,d)))=(bounds(&a),bounds(&b)) else {return Value::Unknown;};
            if a.to_bits()==b.to_bits() && c.to_bits()==d.to_bits() {
                if let value @ Value::Number(_)=exact_f32(op,a,c) {return value;}
            }
            if a==b && c==d && matches!(op, B::Add | B::Subtract) {
                // A numerically constant operand can still include both
                // zeros. Exact sums and differences need no outward padding,
                // but the extrema must account for both signed endpoints.
                let (lo, hi) = if op == B::Add {(c, d)} else {(d, c)};
                if let (Value::Number(lower), Value::Number(upper)) =
                    (exact_f32(op, a, lo), exact_f32(op, b, hi)) {
                    return if lower.to_bits()==upper.to_bits() {Value::Number(lower)}
                        else {Value::NumberRange(lower,upper)};
                }
            }
            if op==B::Multiply && ((a==0. && b==0.) || (c==0. && d==0.)) {
                let negative = a.is_sign_negative() ^ c.is_sign_negative();
                if a.is_sign_negative() == b.is_sign_negative() && c.is_sign_negative() == d.is_sign_negative() {
                    return Value::Number(if negative {-0.} else {0.});
                }
                return Value::NumberRange(-0.,0.);
            }
            match op {
                B::Add => {
                    let sum = enclosure(a+c,b+d);
                    // IEEE addition cannot cross zero when both terms have the same sign.
                    match sum {
                        Value::NumberRange(lo,hi) if a>=0. && c>=0. => Value::NumberRange(lo.max(0.),hi),
                        Value::NumberRange(lo,hi) if b<=0. && d<=0. => Value::NumberRange(lo,hi.min(0.)),
                        _ => sum,
                    }
                }
                B::Subtract => {
                    let diff = enclosure(a - d, b - c);
                    // IEEE subtraction cannot cross zero when the operands are ordered.
                    match diff {
                        Value::NumberRange(lo, hi) if a >= d => Value::NumberRange(lo.max(0.), hi),
                        Value::NumberRange(lo, hi) if b <= c => Value::NumberRange(lo, hi.min(0.)),
                        _ => diff,
                    }
                }
                B::Multiply | B::Divide=> {
                    if op==B::Divide && (c<=0. && d>=0. || c.abs().min(d.abs())<f64::from(f32::MIN_POSITIVE) || c.abs().max(d.abs())>2f64.powi(126)) {return Value::Unknown;}
                    let evaluate = |x: f64, y: f64| {
                        match op {
                            // Infinite interval endpoints stand for limits.
                            B::Multiply if x == 0. || y == 0. => 0.,
                            B::Multiply => x * y,
                            _ => x / y,
                        }
                    };
                    let values = [evaluate(a,c), evaluate(a,d), evaluate(b,c), evaluate(b,d)];
                    // Vulkan OpFDiv permits 2.5 ULP, not correctly rounded division.
                    let range = enclosure_ulps(
                        values.into_iter().fold(f64::INFINITY, f64::min),
                        values.into_iter().fold(f64::NEG_INFINITY, f64::max),
                        if op == B::Divide { 4 } else { 1 },
                    );
                    match range {
                        Value::NumberRange(lo, hi) if (a >= 0. && c >= 0.) || (b <= 0. && d <= 0.) =>
                            Value::NumberRange(lo.max(0.), hi),
                        Value::NumberRange(lo, hi) if (a >= 0. && d <= 0.) || (b <= 0. && c >= 0.) =>
                            Value::NumberRange(lo, hi.min(0.)),
                        _ => range,
                    }
                },
                B::Equal if a==b && c==d && a==c=>Value::Bool(true),
                B::Equal if b<c || d<a=>Value::Bool(false),
                B::NotEqual if a==b && c==d && a==c=>Value::Bool(false),
                B::NotEqual if b<c || d<a=>Value::Bool(true),
                B::LessEqual if b<=c=>Value::Bool(true), B::LessEqual if a>d=>Value::Bool(false),
                B::GreaterEqual if a>=d=>Value::Bool(true), B::GreaterEqual if b<c=>Value::Bool(false),
                B::Less if b<c=>Value::Bool(true), B::Less if a>=d=>Value::Bool(false),
                B::Greater if a>d=>Value::Bool(true),B::Greater if b<=c=>Value::Bool(false),
                _=>Value::Unknown,
            }
        }
    }
}
fn extrema(a:Value,b:Value,maximum:bool)->Value {
    match (a,b) {
        (Value::Parts(a),Value::Parts(b)) if a.len()==b.len()=>Value::Parts(a.into_iter().zip(b).map(|(a,b)|extrema(a,b,maximum)).collect()),
        (Value::Parts(a),b)=>Value::Parts(a.into_iter().map(|a|extrema(a,b.clone(),maximum)).collect()),
        (a,Value::Parts(b))=>Value::Parts(b.into_iter().map(|b|extrema(a.clone(),b,maximum)).collect()),
        (a,b)=> {
            let is_integer = |v: &Value| matches!(v, Value::Integer(_) | Value::IntegerRange(..));
            if is_integer(&a) || is_integer(&b) {
                // WGSL min/max operands share a type. An unknown integer
                // still lies in the union of the signed/unsigned word domains.
                let full = (f64::from(i32::MIN), f64::from(u32::MAX));
                let (c, d) = bounds(&b).unwrap_or(full);
                let (a, b) = bounds(&a).unwrap_or(full);
                let (lo, hi) = if maximum { (a.max(c), b.max(d)) } else { (a.min(c), b.min(d)) };
                return if lo == hi { Value::Integer(lo as i64) } else { Value::IntegerRange(lo as i64, hi as i64) };
            }
            let a_nan = may_be_nan(&a);
            let b_nan = may_be_nan(&b);
            let (c,d)=bounds(&b).unwrap_or((f64::NEG_INFINITY,f64::INFINITY));
            let (a,b)=bounds(&a).unwrap_or((f64::NEG_INFINITY,f64::INFINITY));
            let (mut lo,mut hi)=if maximum {(a.max(c),b.max(d))}else{(a.min(c),b.min(d))};
            // Either floating operand can be selected when the other is NaN.
            if a_nan { lo = lo.min(c); hi = hi.max(d); }
            if b_nan { lo = lo.min(a); hi = hi.max(b); }
            if lo==f64::NEG_INFINITY && hi==f64::INFINITY {Value::Unknown}
            else {
                // A tie between zeros can select either operand. Even
                // without a tie, the selected interval can contain both signs.
                let can_select_zero = |other_lo, other_hi, other_nan|
                    other_nan || if maximum {other_lo <= 0.} else {other_hi >= 0.};
                let select_a = can_select_zero(c,d,b_nan);
                let select_b = can_select_zero(a,b,a_nan);
                let negative_zero = select_a && a.is_sign_negative() && b>=0.
                    || select_b && c.is_sign_negative() && d>=0.;
                let positive_zero = select_a && a<=0. && b.is_sign_positive()
                    || select_b && c<=0. && d.is_sign_positive();
                if lo==0. {lo=if negative_zero {-0.} else {0.};}
                if hi==0. {hi=if positive_zero {0.} else {-0.};}
                let value = if lo.to_bits()==hi.to_bits() {Value::Number(lo)}else{Value::NumberRange(lo,hi)};
                if a_nan || b_nan { possibly_nan(value) } else { value }
            }
        }
    }
}
fn clamp(value:Value,lo:Value,hi:Value)->Value {
    match (&lo,&hi) {
        (Value::Parts(a),Value::Parts(b)) if a.len()==b.len()=> {
            let v=match value {
                Value::Parts(v) if v.len()==a.len()=>v,
                Value::Parts(_)=>return Value::Unknown,
                v=>Parts::new(vec![v;a.len()]),
            };
            Value::Parts(v.into_iter().zip(a.iter().zip(b)).map(|(v,(a,b))|clamp(v,a.clone(),b.clone())).collect())
        },
        _=> {
            if may_be_nan(&lo) || may_be_nan(&hi) ||
                !matches!((bounds(&lo),bounds(&hi)),(Some((_,a)),Some((b,_))) if a<=b) {
                return Value::Unknown;
            }
            extrema(extrema(value,lo,true),hi,false)
        }
    }
}
fn square(v: Value) -> Value {
    match v {
        Value::PossiblyNaN(v) => possibly_nan(square(*v)),
        Value::Parts(parts) => Value::Parts(parts.into_iter().map(square).collect()),
        // Keep the integer interpreter's overflow and wrapping rules.
        v if floating(v.clone()) => {
            let Some((lo, hi)) = bounds(&absolute(v)) else { return Value::Unknown; };
            if lo == hi {
                if let value @ Value::Number(_) = exact_f32(naga::BinaryOperator::Multiply, lo, hi) {
                    return value;
                }
            }
            match enclosure(lo * lo, hi * hi) {
                Value::NumberRange(lo, hi) => Value::NumberRange(lo.max(0.), hi),
                value => value,
            }
        }
        _ => Value::Unknown,
    }
}

// Equal intervals do not imply equal values. Two loads of the same
// place agree within a single Naga Emit, which cannot contain a store.
// Iterative: `hop` is asked before each projection or load followed, and a
// refused hop answers "not the same", which only loses precision.
fn same_operand(
    expressions: &naga::Arena<E>, emit: &std::ops::Range<u32>,
    mut a: naga::Handle<E>, mut b: naga::Handle<E>, hop: &mut impl FnMut() -> bool,
) -> bool {
    loop {
        if a == b { return true; }
        (a, b) = match (&expressions[a], &expressions[b]) {
            (E::AccessIndex {base: x, index: i}, E::AccessIndex {base: y, index: j}) if i == j => (*x, *y),
            (E::Load { pointer: x }, E::Load { pointer: y })
                if emit.contains(&(a.index() as u32)) && emit.contains(&(b.index() as u32)) => (*x, *y),
            (E::LocalVariable(x), E::LocalVariable(y)) => return x == y,
            (E::FunctionArgument(x), E::FunctionArgument(y)) => return x == y,
            _ => return false,
        };
        if !hop() { return false; }
    }
}
/// An identity test's own allowance outside a quotient: `count` hops.
fn hops(mut count: usize) -> impl FnMut() -> bool {
    move || { let allowed = count > 0; count = count.saturating_sub(1); allowed }
}

// Squared lanes are nonnegative. The largest possible intermediate sets an
// ULP bound for every rounding, including reassociated or fused products.
fn squared_length(vector: Value) -> Value {
    if let Value::ShellPosition { squared:[lo,hi], .. } = vector { return Value::NumberRange(lo,hi); }
    let Value::Parts(parts) = vector else { return Value::Unknown; };
    let nan = parts.iter().any(may_be_nan);
    let (mut lo, mut hi) = (0., 0.);
    for part in &parts {
        let Some((a,b)) = bounds(&square(part.clone())) else { return Value::Unknown; };
        lo += a;
        hi += b;
    }
    let ceiling = (hi as f32).next_up();
    if !ceiling.next_up().is_finite() { return Value::Unknown; }
    let error = parts.len() as f64 * (f64::from(ceiling.next_up()) - f64::from(ceiling) + f64::from(f32::MIN_POSITIVE));
    let value = match enclosure(lo-error, hi+error) {
        Value::NumberRange(a,b) => Value::NumberRange(a.max(0.),b),
        other => other,
    };
    if nan { possibly_nan(value) } else { value }
}

// A general dot product encloses each lane product, exact or fused, then
// every accumulation order: no partial sum exceeds the summed lane
// magnitudes, so each of the n roundings moves it by at most one ULP of
// that sum, or by a flushed subnormal.
fn dot(a: Value, b: Value) -> Value {
    let (Value::Parts(a), Value::Parts(b)) = (a, b) else { return Value::Unknown; };
    if a.len() != b.len() || !a.iter().chain(&b).all(|v| matches!(v,
        Value::Number(_) | Value::NumberRange(..) | Value::PossiblyNaN(_))) {
        return Value::Unknown;
    }
    let nan = a.iter().chain(&b).any(may_be_nan);
    let lanes = a.len() as f64;
    let (mut lo, mut hi, mut magnitude) = (0f64, 0f64, 0f64);
    for (x, y) in a.into_iter().zip(b) {
        let Some((p, q)) = bounds(&binary(naga::BinaryOperator::Multiply, x, y)) else { return Value::Unknown; };
        lo += p; hi += q; magnitude += p.abs().max(q.abs());
    }
    let ceiling = (magnitude as f32).next_up();
    if !ceiling.next_up().is_finite() { return Value::Unknown; }
    let error = lanes * (f64::from(ceiling.next_up()) - f64::from(ceiling) + f64::from(f32::MIN_POSITIVE));
    let sum = enclosure(lo - error, hi + error);
    if nan { possibly_nan(sum) } else { sum }
}

fn smooth_step(low: Value, high: Value, input: Value) -> Value {
    use naga::BinaryOperator as B;
    if let (Value::Parts(a), Value::Parts(b), Value::Parts(x)) = (&low, &high, &input) {
        return Value::Parts(a.iter().zip(b).zip(x).map(|((a,b),x)|
            smooth_step(a.clone(), b.clone(), x.clone())).collect());
    }
    if may_be_nan(&low) || may_be_nan(&high)
        || !matches!((bounds(&low), bounds(&high)), (Some((_, a)), Some((b, _))) if a < b) {
        return Value::Unknown;
    }
    let t = clamp(binary(B::Divide, binary(B::Subtract, input, low.clone()),
        binary(B::Subtract, high, low)), Value::Number(0.), Value::Number(1.));
    let nan = may_be_nan(&t);
    let Some((t_lo, t_hi)) = bounds(&t) else { return Value::Unknown; };
    // s(t) = t^2 * (3 - 2*t) is monotone increasing on [0, 1].
    // Under round-to-nearest-even and round-toward-zero (with or without FMA),
    // f32 evaluation stays within [-3, +2] ULP of exact s(t) and within [0, 1];
    // t^2 < MIN_POSITIVE can flush to zero before multiplying by (3 - 2*t).
    let value = if t_hi <= 0. {
        Value::Number(0.)
    } else if t_lo >= 1. {
        Value::Number(1.)
    } else {
        let eval = |x: f64| x * x * (3. - 2. * x);
        let s_lo = if t_lo * t_lo < f64::from(f32::MIN_POSITIVE) { 0. } else { eval(t_lo) };
        let s_hi = eval(t_hi);
        match enclosure_ulps(s_lo, s_hi, 4) {
            Value::NumberRange(lo, hi) => Value::NumberRange(lo.max(0.), hi.min(1.)),
            other => other,
        }
    };
    if nan { possibly_nan(value) } else { value }
}

fn trigonometric(v: Value, cosine: bool) -> Value {
    use std::f64::consts::{FRAC_PI_2, PI};
    match v {
        Value::PossiblyNaN(v) => possibly_nan(trigonometric(*v, cosine)),
        Value::Parts(parts) => Value::Parts(parts.into_iter().map(|v| trigonometric(v, cosine)).collect()),
        v => {
            let (lo, hi) = bounds(&v).unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
            // Vulkan permits absolute error 2^-11 within [-pi, pi], which
            // also covers Metal. Only use endpoint precision in that range.
            const ERROR: f64 = 1. / 2048.;
            if lo < -PI || hi > PI { return Value::Unknown; }
            let f = if cosine { f64::cos } else { f64::sin };
            let mut min = f(lo).min(f(hi));
            let mut max = f(lo).max(f(hi));
            let includes = |x| lo <= x && x <= hi;
            if if cosine { includes(0.) } else { includes(FRAC_PI_2) } { max = 1.; }
            if if cosine { includes(-PI) || includes(PI) } else { includes(-FRAC_PI_2) } { min = -1.; }
            enclosure(min - ERROR, max + ERROR)
        }
    }
}

fn fract(v:Value)->Value {
    match v {
        Value::PossiblyNaN(v) => possibly_nan(fract(*v)),
        Value::Parts(v)=>Value::Parts(v.into_iter().map(fract).collect()),
        v=> {
            let Some((lo,hi))=bounds(&v) else {return Value::Unknown;};
            if !lo.is_finite() || !hi.is_finite() {return Value::Unknown;}
            let (klo,khi)=(lo.floor(),hi.floor());
            if klo==khi {
                let diff=clamp(binary(naga::BinaryOperator::Subtract,v,Value::Number(klo)),Value::Number(0.),Value::Number(1.));
                // Metal fract clamps x - floor(x) to next_down(1.0) when negative tiny x rounds to 1.0.
                return match diff {
                    Value::Number(n) if n==1. => Value::NumberRange(f64::from(1.0_f32.next_down()),1.),
                    Value::NumberRange(a,b) if b==1. => Value::NumberRange(a.min(f64::from(1.0_f32.next_down())),1.),
                    other => other,
                };
            }
            Value::NumberRange(0.,1.)
        }
    }
}
fn mix(x:Value,y:Value,a:Value)->Value {
    use naga::BinaryOperator as B;
    match (x,y,a) {
        (Value::Parts(x),Value::Parts(y),Value::Parts(a)) if x.len()==y.len() && x.len()==a.len() =>
            Value::Parts(x.into_iter().zip(y).zip(a).map(|((x,y),a)|mix(x,y,a)).collect()),
        (Value::Parts(x),Value::Parts(y),a) if x.len()==y.len() =>
            Value::Parts(x.into_iter().zip(y).map(|(x,y)|mix(x,y,a.clone())).collect()),
        (x,y,a) => {
            // Backends may compute mix(x, y, a) as x + a*(y - x) or x*(1 - a) + y*a,
            // with or without FMA contraction; enclosing both covers every implementation.
            let linear=binary(B::Add,x.clone(),binary(B::Multiply,binary(B::Subtract,y.clone(),x.clone()),a.clone()));
            let weighted=binary(B::Add,
                binary(B::Multiply,x.clone(),binary(B::Subtract,Value::Number(1.),a.clone())),
                binary(B::Multiply,y.clone(),a.clone()));
            let ordinary=linear.merge(&weighted);
            // Tighten only when both backend forms are proved finite (no intermediate overflow).
            let (Some((x_lo,x_hi)),Some((y_lo,y_hi)),Some((a_lo,a_hi)),Some(_)) =
                (bounds(&x),bounds(&y),bounds(&a),bounds(&ordinary)) else { return ordinary; };
            // Exact (1 - a)*x + a*y is multilinear, so its extrema lie at the eight corners.
            let (mut lo,mut hi) = (f64::INFINITY,f64::NEG_INFINITY);
            for xv in [x_lo,x_hi] {
                for yv in [y_lo,y_hi] {
                    for av in [a_lo,a_hi] {
                        let v = (1. - av) * xv + av * yv;
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
            }
            let mag = x_lo.abs().max(x_hi.abs()).max(y_lo.abs()).max(y_hi.abs());
            let weight = a_lo.abs().max(a_hi.abs()).max((1. - a_lo).abs()).max((1. - a_hi).abs());
            let scale = mag * (1. + 2. * weight);
            let ceiling = (scale as f32).next_up();
            if !ceiling.next_up().is_finite() { return ordinary; }
            let ulp = f64::from(ceiling.next_up()) - f64::from(ceiling);
            let error = 6. * ulp + (3. + weight + mag) * f64::from(f32::MIN_POSITIVE);
            let tightened = match enclosure(lo - error, hi + error) {
                Value::NumberRange(l, h) if x_lo >= 0. && y_lo >= 0. && a_lo >= 0. && a_hi <= 1. =>
                    Value::NumberRange(l.max(0.), h),
                other => other,
            };
            let tightened = if may_be_nan(&x) || may_be_nan(&y) || may_be_nan(&a) {
                possibly_nan(tightened)
            } else {
                tightened
            };
            quotient::intersect(tightened, ordinary)
        }
    }
}
/// Match the two evaluation-order-preserving products of a weighted blend.
fn weighted_blend(
    function: &naga::Function, emit: &std::ops::Range<u32>,
    left: naga::Handle<E>, right: naga::Handle<E>, get: &impl Fn(naga::Handle<E>) -> Value,
) -> Option<Value> {
    use naga::BinaryOperator as B;
    let expr = &function.expressions;
    let unsplat = |h| match expr[h] { E::Splat {value, ..} => value, _ => h };
    let factors = |h| match expr[h] {
        E::Binary {op: B::Multiply, left, right} => Some([(left, right), (right, left)]),
        _ => None,
    };
    let left = factors(left)?;
    let right = factors(right)?;
    for (first, second) in [(left, right), (right, left)] {
        for (x, complement) in first {
            let E::Binary {op: B::Subtract, left: one, right: t} = expr[unsplat(complement)] else { continue };
            let one = get(one);
            let is_one = |v: &Value| matches!(v, Value::Number(n) if *n == 1.);
            if !(is_one(&one) || matches!(one, Value::Parts(ref v) if v.iter().all(is_one))) { continue; }
            for (y, weight) in second {
                if same_operand(expr, emit, unsplat(t), unsplat(weight), &mut hops(64)) {
                    return Some(mix(get(x), get(y), get(weight)));
                }
            }
        }
    }
    None
}

fn floor(v:Value)->Value {
    match v {
        Value::PossiblyNaN(v) => possibly_nan(floor(*v)),
        Value::Parts(v)=>Value::Parts(v.into_iter().map(floor).collect()),
        v=>bounds(&v).map_or(Value::Unknown,|(a,b)| {
            let (a,b)=(a.floor(),b.floor());
            if a.to_bits()==b.to_bits() {Value::Number(a)}else{Value::NumberRange(a,b)}
        }),
    }
}
fn negate(v:Value)->Value {
    match v {
        Value::PossiblyNaN(v) => possibly_nan(negate(*v)),
        Value::Parts(v)=>Value::Parts(v.into_iter().map(negate).collect()),
        v=>bounds(&v).map_or(Value::Unknown,|(a,b)| {
            if a.to_bits() == b.to_bits() {Value::Number(-a)} else {Value::NumberRange(-b,-a)}
        }),
    }
}
// Vulkan GLSL.std.450 sqrt inherits 1/inversesqrt: inverse sqrt has
// 2 ULP error, division 2.5 ULP. Enclose both operations, rather than
// adding an empirical percentage. This also encloses Metal fast sqrt's
// x*rsqrt(x) implementation (rsqrt <=2 ULP; multiplication rounded).
// https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#spirvenv-precision-operation
fn square_root(v:Value)->Value {
    match v {
        Value::PossiblyNaN(v) => possibly_nan(square_root(*v)),
        Value::Parts(v)=>Value::Parts(v.into_iter().map(square_root).collect()),
        v=> {
            let Some((a,b))=bounds(&v) else {return Value::Unknown;};
            if a<0. {return Value::Unknown;}
            if b==0. {return Value::NumberRange(0.,f64::from(f32::MIN_POSITIVE));}
            let endpoint=|x:f64| {
                let inverse=1./x.sqrt();
                let inv=enclosure_ulps(inverse,inverse,3);
                binary(naga::BinaryOperator::Divide,Value::Number(1.),inv)
            };
            let Some((_,hi))=bounds(&endpoint(b)) else {return Value::Unknown;};
            let lo=if a==0. {0.}else {
                let Some((lo,_))=bounds(&endpoint(a)) else {return Value::Unknown;};lo
            };
            Value::NumberRange(lo.max(0.),hi)
        }
    }
}
// Vulkan exp/exp2 permit (3 + 2*abs(x)) ULP; precise Metal permits
// 4 ULP. One absolute error covers the entire operand interval, including
// changes in output ULP size at powers of two. Endpoint-only ULP stepping
// would not establish that property for the lower endpoint.
// https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#spirvenv-precision-operation
// https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
fn exponential(v:Value)->Value {exponential_base(v,false)}
fn exponential_base(v:Value,base_two:bool)->Value {
    match v {
        Value::PossiblyNaN(v) => possibly_nan(exponential_base(*v, base_two)),
        Value::Parts(v)=>Value::Parts(v.into_iter().map(|v|exponential_base(v,base_two)).collect()),
        v=> {
            let Some((a,b))=bounds(&v) else {return Value::Unknown;};
            let minimum=if base_two {-126.}else{f64::from(f32::MIN_POSITIVE).ln()};
            let maximum=if base_two {f64::from(f32::MAX).log2()}else{f64::from(f32::MAX).ln()};
            if !a.is_finite() || b>maximum {return Value::Unknown;}
            if a<minimum {
                // Below the normal threshold every exact result is at most
                // MIN_POSITIVE and its ULP is one subnormal. Include flushing
                // and the largest permitted absolute error anywhere in the tail.
                let ulp = f64::from(f32::from_bits(1));
                let error = ((3. + 2.*a.abs()).ceil().max(4.) + 1.) * ulp;
                let tail = enclosure(-error, f64::from(f32::MIN_POSITIVE) + error);
                if b <= minimum { return tail; }
                let normal = exponential_base(Value::NumberRange(minimum,b),base_two);
                let (Some((l,h)),Some((m,n)))=(bounds(&tail),bounds(&normal)) else {return Value::Unknown;};
                return Value::NumberRange(l.min(m),h.max(n));
            }
            let lo=if base_two {a.exp2()}else{a.exp()};
            let hi=if base_two {b.exp2()}else{b.exp()};
            let rounded=hi as f32;
            if !rounded.is_finite() {return Value::Unknown;}
            let ulp=f64::from(rounded.next_up())-f64::from(rounded);
            let error=((3.+2.*a.abs().max(b.abs())).ceil().max(4.)+1.)*ulp;
            enclosure(lo-error,hi+error)
        }
    }
}
fn absolute(v:Value)->Value {
    match v {
        Value::PossiblyNaN(v) => possibly_nan(absolute(*v)),
        Value::Integer(n)=>integer_result(n.checked_abs()),
        Value::IntegerRange(a,b)=> {
            let (Some(a_abs),Some(b_abs))=(a.checked_abs(),b.checked_abs()) else {return Value::Unknown;};
            let lo=if a<=0 && b>=0 {0}else{a_abs.min(b_abs)};
            let hi=a_abs.max(b_abs);
            if hi<=i32::MAX as i64 {Value::IntegerRange(lo,hi)}else{Value::Unknown}
        },
        Value::Parts(v)=>Value::Parts(v.into_iter().map(absolute).collect()),
        v=>bounds(&v).map_or(Value::Unknown,|(a,b)|Value::NumberRange(if a<=0. && b>=0. {0.}else{a.abs().min(b.abs())},a.abs().max(b.abs()))),
    }
}
// Vulkan GLSL.std.450 Pow(x, y) is defined for x > 0, or x == 0 with y > 0,
// with accuracy inherited from exp2(y * log2(x)) (log2: 2^-21 in [0.5, 2],
// 3 ULP elsewhere; exp2: (3 + 2*|z|) ULP). Metal safe pow permits 16 ULP.
fn power(base: Value, exponent: Value) -> Value {
    match (base, exponent) {
        (Value::Parts(a), Value::Parts(b)) if a.len() == b.len() =>
            Value::Parts(a.into_iter().zip(b).map(|(a, b)| power(a, b)).collect()),
        (Value::Parts(a), b) =>
            Value::Parts(a.into_iter().map(|a| power(a, b.clone())).collect()),
        (a, Value::Parts(b)) =>
            Value::Parts(b.into_iter().map(|b| power(a.clone(), b)).collect()),
        (Value::PossiblyNaN(a), b) => possibly_nan(power(*a, b)),
        (a, Value::PossiblyNaN(b)) => possibly_nan(power(a, *b)),
        (base, exponent) => {
            let (Some((a, b)), Some((c, d))) = (bounds(&base), bounds(&exponent)) else {
                return Value::Unknown;
            };
            if !a.is_finite() || !b.is_finite() || !c.is_finite() || !d.is_finite() {
                return Value::Unknown;
            }
            if a < 0. || (a == 0. && c <= 0.) {
                return Value::Unknown;
            }
            if b == 0. {
                return Value::Number(0.);
            }
            let pow_positive = |lo: f64, hi: f64, y_lo: f64, y_hi: f64| -> Value {
                let (l0, l1) = (lo.log2(), hi.log2());
                let mag = l0.abs().max(l1.abs());
                let rounded = (mag as f32).next_up();
                if !rounded.next_up().is_finite() { return Value::Unknown; }
                let ulp = f64::from(rounded.next_up()) - f64::from(rounded);
                let log_err = (1f64 / 2_097_152.).max(3. * ulp) + ulp;
                let log_x = enclosure(l0 - log_err, l1 + log_err);
                let prod = binary(naga::BinaryOperator::Multiply, Value::NumberRange(y_lo, y_hi), log_x);
                let vulkan = exponential_base(prod, true);
                let corners = [lo.powf(y_lo), lo.powf(y_hi), hi.powf(y_lo), hi.powf(y_hi)];
                if corners.iter().any(|v| !v.is_finite()) { return Value::Unknown; }
                let exact_lo = corners.into_iter().fold(f64::INFINITY, f64::min);
                let exact_hi = corners.into_iter().fold(f64::NEG_INFINITY, f64::max);
                let metal = enclosure_ulps(exact_lo, exact_hi, 17);
                if bounds(&vulkan).is_none() || bounds(&metal).is_none() { return Value::Unknown; }
                match vulkan.merge(&metal) {
                    Value::NumberRange(p, q) => Value::NumberRange(p.max(0.), q),
                    other => other,
                }
            };
            let min_pos = f64::from(f32::MIN_POSITIVE);
            if a >= min_pos {
                pow_positive(a, b, c, d)
            } else {
                // a == 0 and c > 0: x^y is increasing in x on [0, b], zero at x = 0.
                let top = b.max(min_pos);
                let Some((_, hi)) = bounds(&pow_positive(top, top, c, d)) else { return Value::Unknown; };
                Value::NumberRange(0., hi)
            }
        }
    }
}
fn int_bounds(v: &Value) -> Option<(i64, i64)> {
    match *v {
        Value::Integer(n) => Some((n, n)),
        Value::IntegerRange(a, b) if a <= b => Some((a, b)),
        _ => None,
    }
}
fn bit_and(a: Value, b: Value) -> Option<Value> {
    match (a, b) {
        (Value::Parts(a), Value::Parts(b)) if a.len() == b.len() => {
            let parts: Vec<_> = a.into_iter().zip(b).map(|(a, b)| bit_and(a, b).unwrap_or(Value::Unknown)).collect();
            parts.iter().any(|p| !matches!(p, Value::Unknown)).then_some(Value::parts(parts))
        }
        (Value::Parts(a), b) => {
            let parts: Vec<_> = a.into_iter().map(|a| bit_and(a, b.clone()).unwrap_or(Value::Unknown)).collect();
            parts.iter().any(|p| !matches!(p, Value::Unknown)).then_some(Value::parts(parts))
        }
        (a, Value::Parts(b)) => {
            let parts: Vec<_> = b.into_iter().map(|b| bit_and(a.clone(), b).unwrap_or(Value::Unknown)).collect();
            parts.iter().any(|p| !matches!(p, Value::Unknown)).then_some(Value::parts(parts))
        }
        (Value::Integer(a), Value::Integer(b)) =>
            Some(if a >= 0 && b >= 0 { Value::Integer(a & b) } else { integer_result(Some(a & b)) }),
        (a, b) => {
            let a_hi = int_bounds(&a).filter(|(lo, _)| *lo >= 0).map(|(_, hi)| hi);
            let b_hi = int_bounds(&b).filter(|(lo, _)| *lo >= 0).map(|(_, hi)| hi);
            let hi = match (a_hi, b_hi) {
                (Some(x), Some(y)) => x.min(y),
                (Some(x), None) | (None, Some(x)) => x,
                (None, None) => return None,
            };
            Some(if hi == 0 { Value::Integer(0) } else { Value::IntegerRange(0, hi) })
        }
    }
}
fn shift_right(a: Value, b: Value, signed: bool) -> Option<Value> {
    match (a, b) {
        (Value::Parts(a), Value::Parts(b)) if a.len() == b.len() => {
            let parts: Vec<_> = a.into_iter().zip(b).map(|(a, b)| shift_right(a, b, signed).unwrap_or(Value::Unknown)).collect();
            parts.iter().any(|p| !matches!(p, Value::Unknown)).then_some(Value::parts(parts))
        }
        (a, b) => {
            let (k_lo, k_hi) = int_bounds(&b)?;
            if k_lo < 0 || k_hi >= 32 { return None; }
            let (k_lo, k_hi) = (k_lo as u32, k_hi as u32);
            if signed {
                let (lo, hi) = int_bounds(&a).unwrap_or((i64::from(i32::MIN), i64::from(i32::MAX)));
                let (lo, hi) = (i32::try_from(lo).ok()?, i32::try_from(hi).ok()?);
                let out_lo = i64::from((lo >> k_lo).min(lo >> k_hi));
                let out_hi = i64::from((hi >> k_lo).max(hi >> k_hi));
                Some(if out_lo == out_hi { Value::Integer(out_lo) } else { Value::IntegerRange(out_lo, out_hi) })
            } else {
                let (lo, hi) = int_bounds(&a).unwrap_or((0, i64::from(u32::MAX)));
                let (lo, hi) = (u32::try_from(lo).ok()?, u32::try_from(hi).ok()?);
                let out_lo = i64::from(lo >> k_hi);
                let out_hi = i64::from(hi >> k_lo);
                Some(if out_lo == out_hi { Value::Integer(out_lo) } else { Value::IntegerRange(out_lo, out_hi) })
            }
        }
    }
}
fn uint_modulo(a: Value, b: Value) -> Option<Value> {
    match (a, b) {
        (Value::Parts(a), Value::Parts(b)) if a.len() == b.len() => {
            let parts: Vec<_> = a.into_iter().zip(b).map(|(a, b)| uint_modulo(a, b).unwrap_or(Value::Unknown)).collect();
            parts.iter().any(|p| !matches!(p, Value::Unknown)).then_some(Value::parts(parts))
        }
        (Value::Parts(a), b) => {
            let parts: Vec<_> = a.into_iter().map(|a| uint_modulo(a, b.clone()).unwrap_or(Value::Unknown)).collect();
            parts.iter().any(|p| !matches!(p, Value::Unknown)).then_some(Value::parts(parts))
        }
        (a, Value::Parts(b)) => {
            let parts: Vec<_> = b.into_iter().map(|b| uint_modulo(a.clone(), b).unwrap_or(Value::Unknown)).collect();
            parts.iter().any(|p| !matches!(p, Value::Unknown)).then_some(Value::parts(parts))
        }
        (Value::Integer(a), Value::Integer(b)) if a >= 0 && b > 0 => Some(Value::Integer(a % b)),
        (_, b) => {
            let (m_lo, m_hi) = int_bounds(&b)?;
            if m_lo <= 0 || m_hi > i64::from(u32::MAX) { return None; }
            Some(if m_hi == 1 { Value::Integer(0) } else { Value::IntegerRange(0, m_hi - 1) })
        }
    }
}
fn scalar_type(module: &naga::Module, function: &naga::Function, expr: naga::Handle<E>) -> Option<(naga::Scalar, Option<usize>)> {
    let ctx = naga::proc::ResolveContext::with_locals(module, &function.local_variables, &function.arguments);
    let mut types = naga::front::Typifier::new();
    types.grow(expr, &function.expressions, &ctx).ok()?;
    match *types[expr].inner_with(&module.types) {
        naga::TypeInner::Scalar(scalar) => Some((scalar, None)),
        naga::TypeInner::Vector { size, scalar } => Some((scalar, Some(size as usize))),
        _ => None,
    }
}
fn int_to_float(value: Value, default: Option<(i64, i64)>, lanes: Option<usize>) -> Option<Value> {
    match value {
        Value::Integer(n) => Some(integer_float(n, n)),
        Value::IntegerRange(a, b) => Some(integer_float(a, b)),
        Value::Parts(parts) => parts.into_iter().map(|p| int_to_float(p, default, None)).collect::<Option<Vec<_>>>().map(Value::parts),
        _ => {
            let (lo, hi) = default?;
            let lane = integer_float(lo, hi);
            Some(match lanes {
                Some(n) => Value::parts(vec![lane; n]),
                None => lane,
            })
        }
    }
}
fn canonical_operand(
    function: &naga::Function, places: &dyn Fn() -> std::rc::Rc<Places>, mut handle: naga::Handle<E>,
) -> naga::Handle<E> {
    let mut cached = None;
    for _ in 0..16 {
        let next = match function.expressions[handle] {
            E::Load { pointer } => {
                let p = cached.get_or_insert_with(places);
                match p.single_store(function, handle, pointer) {
                    Some(value) => value,
                    None => return handle,
                }
            }
            _ => return handle,
        };
        handle = next;
    }
    handle
}
// Integer-to-float conversions have implementation-defined rounding unless a
// rounding execution mode is declared. Exact conversions stay exact; otherwise
// enclose both adjacent f32 values rather than selecting the host's rounding.
fn integer_float(lo:i64,hi:i64)->Value {
    let a=lo as f32;let b=hi as f32;
    if f64::from(a)==lo as f64 && f64::from(b)==hi as f64 {
        if lo==hi {Value::Number(f64::from(a))}else{Value::NumberRange(f64::from(a),f64::from(b))}
    }else{enclosure(lo as f64,hi as f64)}
}
fn floating(v:Value)->bool {match v {Value::Number(_)|Value::NumberRange(..)|Value::PossiblyNaN(_)=>true,Value::Parts(v)=>v.into_iter().any(floating),_=>false}}
// Proposal estimates have no bearing on the proofs below. In particular an
// unknown normal need only give a useful scale for a facing-dependent light.
pub(super) fn guide_upper(v: &Value) -> Option<f32> {
    let hi = bounds(v)?.1 as f32;
    hi.is_finite().then_some(hi.max(0.))
}
pub(super) fn guide_operator(e: &E, get: &impl Fn(naga::Handle<E>) -> Value) -> Option<Value> {
    use naga::MathFunction as M;
    use naga::BinaryOperator as B;
    let E::Math { fun, arg, arg1, arg2, .. } = *e else { return None };
    Some(match fun {
        M::Normalize => Value::UnitDirection,
        M::Dot if matches!((get(arg),get(arg1?)), (Value::UnitDirection,Value::UnitDirection)) =>
            Value::NumberRange(-1., 1.),
        M::Length => Value::NumberRange(0., f64::INFINITY),
        M::Exp | M::Exp2 => {
            let (lo, hi) = bounds(&get(arg))?;
            if hi > 0. { return None; }
            let exp = |v: f64| if fun == M::Exp { v.exp() } else { v.exp2() };
            Value::NumberRange(exp(lo), exp(hi))
        }
        M::Mix => {
            let a = get(arg);
            let delta = binary(B::Subtract, get(arg1?), a.clone());
            binary(B::Add, a, binary(B::Multiply, delta, get(arg2?)))
        }
        _ => return None,
    })
}
pub(super) fn operator(module:&naga::Module,function:&naga::Function,handle:naga::Handle<E>,emit:&std::ops::Range<u32>,places:&dyn Fn()->std::rc::Rc<Places>,get:&impl Fn(naga::Handle<E>)->Value)->Option<Value> {
    use naga::MathFunction as M;
    let expressions = &function.expressions;
    Some(match expressions[handle] {
        E::As {expr,kind:naga::ScalarKind::Float,convert:Some(4)}=>{
            let value = get(expr);
            if let Some(converted) = int_to_float(value.clone(), None, None) {
                converted
            } else {
                // Even an opaque hash is a word of its resolved integer type.
                let (scalar, lanes) = scalar_type(module, function, expr)?;
                let default = match scalar {
                    naga::Scalar { kind: naga::ScalarKind::Uint, width: 4 } => (0, u32::MAX.into()),
                    naga::Scalar { kind: naga::ScalarKind::Sint, width: 4 } => (i32::MIN.into(), i32::MAX.into()),
                    _ => return None,
                };
                int_to_float(value, Some(default), lanes)?
            }
        },
        E::Binary {op:naga::BinaryOperator::And,left,right} => bit_and(get(left), get(right))?,
        E::Binary {op:naga::BinaryOperator::ShiftRight,left,right} => {
            let (scalar, _) = scalar_type(module, function, left)?;
            if scalar.width != 4 || !matches!(scalar.kind, naga::ScalarKind::Uint | naga::ScalarKind::Sint) {
                return None;
            }
            shift_right(get(left), get(right), scalar.kind == naga::ScalarKind::Sint)?
        }
        E::Binary {op:naga::BinaryOperator::Modulo,left,right} if !floating(get(left)) && !floating(get(right)) => {
            let (scalar, _) = scalar_type(module, function, left)?;
            if scalar != (naga::Scalar { kind: naga::ScalarKind::Uint, width: 4 }) { return None; }
            uint_modulo(get(left), get(right))?
        }
        E::Binary {op:naga::BinaryOperator::Multiply,left,right} if same_operand(expressions,emit,left,right,&mut hops(64)) && floating(get(left)) => square(get(left)),
        E::Binary {op:naga::BinaryOperator::Subtract,left,right} if floating(get(left)) || floating(get(right)) => {
            let fallback = binary(naga::BinaryOperator::Subtract, get(left), get(right));
            let right_def = canonical_operand(function, places, right);
            if let E::Math { fun: M::Floor, arg, .. } = expressions[right_def] {
                let left_def = canonical_operand(function, places, left);
                let arg_def = canonical_operand(function, places, arg);
                if same_operand(expressions, emit, left_def, arg_def, &mut hops(64)) {
                    return Some(quotient::intersect(fract(get(left)), fallback));
                }
            }
            fallback
        }
        // The denominator's lower bound is the fallback; a provable term
        // relation between numerator and denominator gives the tighter bound.
        E::Binary {op:naga::BinaryOperator::Divide,left,right} if floating(get(left)) || floating(get(right)) => {
            let fallback=binary(naga::BinaryOperator::Divide,get(left),get(right));
            match quotient::enclose(function,emit,places,left,right,get) {
                Some(related) => quotient::intersect(related,fallback),
                None => fallback,
            }
        }
        E::Binary {op:naga::BinaryOperator::Add,left,right} if floating(get(left)) || floating(get(right)) => {
            let ordinary = binary(naga::BinaryOperator::Add, get(left), get(right));
            match weighted_blend(function, emit, left, right, get) {
                Some(blend) => quotient::intersect(blend, ordinary),
                None => ordinary,
            }
        }
        E::Binary {op,left,right} if floating(get(left)) || floating(get(right))=>binary(op,get(left),get(right)),
        E::Unary {op:naga::UnaryOperator::Negate,expr} if floating(get(expr))=>negate(get(expr)),
        E::Swizzle {size,vector,pattern}=>Value::Parts(pattern[..size as usize].iter().map(|c|get(vector).part(*c as usize)).collect()),
        E::Math {fun:M::Dot,arg,arg1:Some(b),..} if same_operand(expressions,emit,arg,b,&mut hops(64)) => squared_length(get(arg)),
        E::Math {fun:M::Dot,arg,arg1:Some(b),..} => dot(get(arg),get(b)),
        E::Math {fun:M::SmoothStep,arg,arg1:Some(b),arg2:Some(x),..} => smooth_step(get(arg),get(b),get(x)),
        E::Math {fun:M::Sin,arg,..}=>trigonometric(get(arg),false),
        E::Math {fun:M::Cos,arg,..}=>trigonometric(get(arg),true),
        E::Math {fun:M::Saturate,arg,..}=>clamp(get(arg),Value::Number(0.),Value::Number(1.)),
        E::Math {fun:M::Fract,arg,..}=>fract(get(arg)),
        E::Math {fun:M::Mix,arg,arg1:Some(b),arg2:Some(t),..}=>mix(get(arg),get(b),get(t)),
        E::Math {fun:M::Floor,arg,..}=>floor(get(arg)),
        E::Math {fun:M::Abs,arg,..}=>absolute(get(arg)),
        E::Math {fun:M::Sqrt,arg,..}=>square_root(get(arg)),
        E::Math {fun:M::Exp,arg,..}=>exponential(get(arg)),
        E::Math {fun:M::Exp2,arg,..}=>exponential_base(get(arg),true),
        E::Math {fun:M::Pow,arg,arg1:Some(y),..}=>power(get(arg),get(y)),
        E::Math {fun:M::Min,arg,arg1:Some(b),..}=>extrema(get(arg),get(b),false),
        E::Math {fun:M::Max,arg,arg1:Some(b),..}=>extrema(get(arg),get(b),true),
        E::Math {fun:M::Clamp,arg,arg1:Some(lo),arg2:Some(hi),..}=>clamp(get(arg),get(lo),get(hi)),
        // No guessed error margin for transcendental or resource operations.
        E::Math {..}=>Value::Unknown,
        _=>return None,
    })
}

pub(super) fn failure(e:&E,v:&Value,get:&impl Fn(naga::Handle<E>)->Value)->Option<String> {
    fn unknown(v:&Value)->bool {match v {Value::Unknown|Value::Position|Value::Time|Value::Independent=>true,Value::Parts(p)=>p.iter().any(unknown),_=>false}}
    if !unknown(v) {return None;}
    Some(match e {
        E::Math {fun,..}=>format!("math operation {fun:?} has no finite enclosure for these operands"),
        // An unbounded operand is reported where it arose; it says nothing about the denominator.
        E::Binary {op:naga::BinaryOperator::Divide,left,right} if !unknown(&get(*left)) && !unknown(&get(*right))=>
            "division denominator crosses zero or leaves the certified normal range, or its quotient overflows".into(),
        E::Binary {op,..}=>format!("arithmetic {op:?} has an unbounded/unsupported operand or overflows f32"),
        _=>"unsupported shader expression".into(),
    })
}

pub(super) fn majorant(module:&naga::Module,entry:&str,words:&[Option<u32>],ranges:&BTreeMap<usize, MediumInputRange>,position:[[f32;2];3],world:Option<[[f32;2];3]>,times:[f32;2])->Result<f32> {
    coefficient_bound(module,entry,words,ranges,position,world,times,MediumBound::Extinction)
}

pub(super) enum MediumBound {
    Extinction, ShellExtinction([f64;2]),
    Emission, EmissionGuide,
}

pub(super) fn coefficient_bound(module:&naga::Module,entry:&str,words:&[Option<u32>],ranges:&BTreeMap<usize, MediumInputRange>,position:[[f32;2];3],world:Option<[[f32;2];3]>,times:[f32;2],coefficient:MediumBound)->Result<f32> {
    Ok(coefficient_range(module,entry,words,ranges,position,world,times,coefficient)?.0)
}

// A carrier-wide certificate can lose the dependence between absorption and
// scattering even when each coefficient has a tight interval. Search for a
// domain axis whose two half-boxes actually reduce that sum, then refine the
// worst remaining slab. Every accepted bound covers the complete carrier.
pub(crate) fn carrier_majorant(module:&naga::Module,entry:&str,words:&[Option<u32>],ranges:&BTreeMap<usize, MediumInputRange>,position:[[f32;2];3],world:Option<[[f32;2];3]>,times:[f32;2])->Result<f32> {
    let (whole, varying_pair) = coefficient_range(module,entry,words,ranges,position,world,times,MediumBound::Extinction)?;
    if !varying_pair { return Ok(whole); }
    let mut axes = [[0.; 2]; 7];
    axes[..3].copy_from_slice(&position);
    if let Some(world) = world { axes[3..6].copy_from_slice(&world); }
    axes[6] = times;

    let split = |axis: usize, [lo, hi]: [f32; 2], parent: f32| {
        let mid = lo.midpoint(hi);
        if mid <= lo || mid >= hi { return None; }
        let halves = [[lo, mid], [mid, hi]].map(|interval| {
            let mut domain = axes;
            domain[axis] = interval;
            let local = [domain[0], domain[1], domain[2]];
            let world = world.map(|_| [domain[3], domain[4], domain[5]]);
            // The parent proof remains valid even if a child loses precision.
            let upper = coefficient_bound(module,entry,words,ranges,local,world,domain[6],MediumBound::Extinction)
                .unwrap_or(parent).min(parent);
            (interval, upper)
        });
        Some(halves)
    };
    let best = axes.iter().enumerate().filter_map(|(axis, &domain)| {
        let halves = split(axis, domain, whole)?;
        let upper = halves[0].1.max(halves[1].1);
        (upper < whole).then_some((axis, halves, upper))
    }).min_by(|a, b| a.2.total_cmp(&b.2));
    let Some((axis, halves, _)) = best else { return Ok(whole); };
    let mut slabs = halves.to_vec();
    // Limit proof work at scene preparation independently of shader behavior.
    while slabs.len() < vork_limits::shader_proof::MAX_CARRIER_SLABS {
        let (index, _) = slabs.iter().enumerate()
            .max_by(|(_, (_, a)), (_, (_, b))| a.total_cmp(b))
            .expect("a split creates two slabs");
        let (domain, parent) = slabs[index];
        let Some(children) = split(axis, domain, parent) else { break; };
        if children.iter().all(|c| c.1 == parent) { break; }
        slabs[index] = children[0];
        slabs.push(children[1]);
    }
    Ok(slabs.iter().map(|s| s.1).fold(0., f32::max))
}

fn coefficient_range(module:&naga::Module,entry:&str,words:&[Option<u32>],ranges:&BTreeMap<usize, MediumInputRange>,position:[[f32;2];3],world:Option<[[f32;2];3]>,times:[f32;2],coefficient:MediumBound)->Result<(f32, bool)> {
    let (_,function)=module.functions.iter().find(|(_,f)|f.name.as_deref()==Some(entry)).context("medium coefficient bridge missing")?;
    ensure!(position.iter().chain(world.iter().flatten()).chain(std::iter::once(&times)).all(|[a,b]|a.is_finite() && b.is_finite() && a<=b),"invalid certification domain");
    let coordinates=|position:[[f32;2];3]| Value::parts(position.map(|[a,b]|Value::NumberRange(f64::from(a),f64::from(b))).to_vec());
    let time=Value::NumberRange(f64::from(times[0]),f64::from(times[1]));
    let words=words.iter().copied().collect();
    let ranges = (!ranges.is_empty()).then(|| std::sync::Arc::new(ranges.clone()));
    let local=if let MediumBound::ShellExtinction([inner,outer])=coefficient {
        ensure!(inner>=0. && outer.is_finite() && inner<=outer, "invalid shell");
        let top = ((outer*outer) as f32).next_up();
        let error=6.*(f64::from(top.next_up())-f64::from(top)+f64::from(f32::MIN_POSITIVE));
        let (lo,hi)=bounds(&enclosure(inner*inner-error,outer*outer+error)).context("unrepresentable shell")?;
        Value::ShellPosition {axes:position,squared:[lo.max(0.),hi]}
    } else {coordinates(position)};
    let guide = matches!(coefficient, MediumBound::EmissionGuide).then_some(Live {
        volume_guide:true, emission_guide:false, unit_alpha_words:None, texels:false, wavelength:true, query_bounds:true,
    });
    let (value,state)=evaluate_mode(module,function,&[local,time,Value::Integer(0),world.map_or(Value::Position,coordinates)],0,false,Some(words),guide,true,false,None,None,None,false,ranges);
    let mut maximum=0f32;
    let mut varying_pair=false;
    for channel in 0..3 {
        let (sigma,name)=match coefficient {
            MediumBound::Extinction | MediumBound::ShellExtinction(_) => (binary(naga::BinaryOperator::Add,value.part(0).part(channel),value.part(1).part(channel)), "extinction"),
            MediumBound::Emission | MediumBound::EmissionGuide => (value.part(2).part(channel), "emission"),
        };
        let (_,upper)=bounds(&sigma).filter(|(_,hi)|hi.is_finite()).with_context(|| {
            let failures=state.proof_failures.lock().unwrap().iter().cloned().collect::<Vec<_>>();
            let reason=if failures.is_empty() {"unbounded dependency, resource read or unsupported shader expression".to_owned()}else{failures.join("; ")};
            format!("cannot prove finite {name} in channel {channel}: {reason}")
        })?;
        if upper as f32 > maximum {
            maximum = upper as f32;
            varying_pair = matches!(coefficient, MediumBound::Extinction) && [0,1].into_iter().all(|part|
                bounds(&value.part(part).part(channel)).is_some_and(|(lo,hi)| lo < hi && hi > 0.));
        }
    }
    ensure!(maximum.is_finite(),"medium coefficient enclosure overflows f32");
    Ok((if maximum>0. {maximum.max(f32::MIN_POSITIVE)}else{maximum}, varying_pair))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shell_position_loses_its_radius_after_component_writes() {
        let mut local = Value::ShellPosition {axes:[[-10.,10.];3], squared:[81.,100.]};
        assert_eq!(bounds(&squared_length(local.clone())), Some((81.,100.)));
        for axis in 0..3 { assign(&mut local, &[axis], Value::Number(0.)); }
        let (lo,hi) = bounds(&squared_length(local)).unwrap();
        assert!(lo <= 0. && hi < 1.);
    }

    #[test]
    fn negate_keeps_flush_and_signed_zero_uncertainty() {
        let tiny = f64::from(f32::from_bits(1));
        assert_eq!(negate(Value::Number(tiny)), Value::NumberRange(-tiny, -0.));
        let Value::NumberRange(lo, hi) = negate(Value::NumberRange(-0., 0.)) else {
            panic!("opposite zero signs cannot be packed as one word");
        };
        assert!(lo.is_sign_negative() && hi.is_sign_positive());
    }

    #[test]
    fn discrete_bounds_and_float_branches() {
        use naga::BinaryOperator as B;
        assert_eq!(clamp(Value::Integer(7),Value::Integer(1),Value::Integer(4)),Value::Integer(4));
        assert_eq!(clamp(Value::IntegerRange(-2,3),Value::Integer(1),Value::Integer(4)),Value::IntegerRange(1,3));
        assert_eq!(absolute(Value::Integer(-3)),Value::Integer(3));
        assert_eq!(absolute(Value::Integer(i32::MIN as i64)),Value::Unknown);
        assert_eq!(floor(Value::Number(2.75)),Value::Number(2.));
        assert_eq!(floor(Value::NumberRange(-0.5,2.75)),Value::NumberRange(-1.,2.));
        assert_eq!(fract(Value::Number(2.75)),Value::Number(0.75));
        let (flo,fhi)=bounds(&fract(Value::NumberRange(0.25,0.75))).unwrap();
        assert!(flo<=0.25 && fhi>=0.75 && fhi-flo<0.51);
        assert_eq!(fract(Value::NumberRange(0.75,1.25)),Value::NumberRange(0.,1.));
        let (mlo,mhi)=bounds(&mix(Value::Number(1.),Value::Number(3.),Value::Number(0.25))).unwrap();
        assert!((mlo-1.5).abs()<1e-6 && (mhi-1.5).abs()<1e-6);
        for (op,a,b,expected) in [
            (B::Equal,Value::Number(0.),Value::Number(0.),Value::Bool(true)),
            (B::NotEqual,Value::Number(0.),Value::Number(0.),Value::Bool(false)),
            (B::NotEqual,Value::NumberRange(1.,2.),Value::Number(0.),Value::Bool(true)),
            (B::Equal,Value::NumberRange(1.,2.),Value::Number(0.),Value::Bool(false)),
            (B::Equal,Value::NumberRange(0.,2.),Value::Number(0.),Value::Unknown),
            (B::LessEqual,Value::NumberRange(0.,2.),Value::Number(2.),Value::Bool(true)),
            (B::GreaterEqual,Value::NumberRange(0.,2.),Value::Number(0.),Value::Bool(true)),
            (B::NotEqual,Value::Number(f64::NAN),Value::Number(0.),Value::Unknown),
        ] {assert_eq!(binary(op,a,b),expected);}
    }
    fn prove(body:&str)->Result<f32> {
        prove_coefficient(body, MediumBound::Extinction)
    }
    fn prove_coefficient(body:&str, coefficient:MediumBound)->Result<f32> {
        prove_in(body, None, coefficient)
    }
    fn prove_in(body:&str, world:Option<[[f32;2];3]>, coefficient:MediumBound)->Result<f32> {
        prove_declared("", body, world, coefficient)
    }
    fn prove_declared(declarations:&str, body:&str, world:Option<[[f32;2];3]>, coefficient:MediumBound)->Result<f32> {
        let source=format!("{declarations}\nstruct Coefficients {{absorption:vec3<f32>,scattering:vec3<f32>,emission:vec3<f32>,phase:f32}}\nfn point(p:vec3<f32>,time:f32,base:u32,world:vec3<f32>)->Coefficients {{var m:Coefficients;{body} return m;}}");
        let module=naga::front::wgsl::parse_str(&source)?;
        coefficient_bound(&module,"point",&[],&BTreeMap::new(),[[-1.,1.];3],world,[0.,2.],coefficient)
    }
    fn prove_world(body:&str, world:[[f32;2];3])->Result<f32> {
        prove_in(body, Some(world), MediumBound::Extinction)
    }
    const DIRECTION: &str = "vec3(-0.877,-0.408,-0.252)";
    #[test]
    fn weighted_blend_recognizes_only_a_shared_weight() -> Result<()> {
        let bound = |weight: &str| prove(&format!("let t=saturate(p.x); let u=saturate(p.y);
            m.absorption=vec3(2.)*vec3(1.-t)+vec3({weight})*vec3(3.);"));
        let shared = bound("t")?;
        assert!((3.0..3.001).contains(&shared), "{shared}");
        assert!(bound("u")? >= 5.);
        Ok(())
    }

    #[test]
    fn dot_of_distinct_vectors_encloses_every_lane_product() -> Result<()> {
        // |dot(p, d)| over the unit cube peaks at the sum of |d| lanes.
        let reach = 0.877f32 + 0.408 + 0.252;
        let bound = prove(&format!("m.absorption=vec3(dot(p,{DIRECTION})+2.);"))?;
        assert!(bound >= 2. + reach && bound < 2. + reach + 1e-5, "{bound}");
        let bound = prove(&format!("m.absorption=vec3(2.-dot(p,{DIRECTION}));"))?;
        assert!(bound >= 2. + reach && bound < 2. + reach + 1e-5, "{bound}");
        // The enclosure holds f32 results in every lane order, fused or not.
        let Value::NumberRange(lo, hi) = dot(
            Value::parts(vec![Value::Number(1e8), Value::Number(1.), Value::Number(-1e8)]),
            Value::parts(vec![Value::Number(1.), Value::NumberRange(0.5, 3.), Value::Number(1.)]),
        ) else { panic!("missing enclosure"); };
        for (a, b, c) in [(1e8f32, 3f32, -1e8f32), (1e8, -1e8, 3.), (3., 1e8, -1e8), (1e8, 0.5, -1e8)] {
            let sequential = f64::from((a + b) + c);
            let fused = f64::from(a.mul_add(1., b) + c);
            assert!(lo <= sequential.min(fused) && sequential.max(fused) <= hi, "[{lo}, {hi}] misses {sequential} {fused}");
        }
        assert_eq!(dot(Value::parts(vec![Value::Unknown, Value::Number(0.)]), Value::parts(vec![Value::Number(1.); 2])), Value::Unknown);
        Ok(())
    }
    #[test]
    fn self_dot_is_nonnegative_under_negation() -> Result<()> {
        // A self-dot's lower end is zero, so its negation never exceeds zero.
        let bound = prove("m.absorption=vec3(1.+min(-dot(p-vec3(.5),p-vec3(.5)),0.)+max(-dot(p,p),-10.)+10.);")?;
        assert!(bound >= 11. && bound < 11.0001, "{bound}");
        Ok(())
    }
    #[test]
    fn division_by_a_positive_constant_square_keeps_the_sign() -> Result<()> {
        let bound = prove("let r=.35; m.absorption=vec3(dot(p,p)/(r*r));")?;
        let expected = 3. / (0.35f32 * 0.35);
        assert!(bound >= expected && bound < expected * 1.0001, "{bound} vs {expected}");
        let bound = prove("let r=.35; m.absorption=vec3(1.+min(-dot(p,p)/(r*r),0.));")?;
        assert!((1. .. 1.00001).contains(&bound), "{bound}");
        Ok(())
    }
    #[test]
    fn exponential_of_a_nonpositive_operand_is_at_most_one() -> Result<()> {
        let bound = prove("let r=.35; m.absorption=vec3(.2*exp(-dot(p,p)/(r*r)));")?;
        assert!(bound >= 0.2 && bound < 0.2 * 1.0001, "{bound}");
        Ok(())
    }
    #[test]
    fn axis_falloff_certifies_over_world_carrier_bounds() -> Result<()> {
        // Sizzle n-robot's sun-shaft dust in a box carrier, read in world space.
        let body = format!("let d={DIRECTION}; let q=world-vec3(2.2,.96,0.); let a=dot(q,d); let perp=q-vec3(a)*d;
            let r=.35; let k=.2*exp(-dot(perp,perp)/(r*r)); m.scattering=vec3(k)*vec3(1.,.97,.92);
            m.absorption=vec3(k)*vec3(.04,.05,.07);");
        let bound = prove_world(&body, [[0.,4.],[0.,3.],[-2.,2.]])?;
        let peak = 0.2f32 * 1.04;
        assert!(bound >= peak && bound < peak * 1.0001, "{bound} vs {peak}");
        // Without carrier bounds world space stays unbounded.
        assert!(prove(&body).is_err());
        Ok(())
    }
    #[test]
    fn unprovable_falloffs_still_refuse() {
        for body in [
            // The radius crosses zero inside the carrier.
            "let r=p.y; m.absorption=vec3(exp(-dot(p,p)/(r*r)));",
            // A growing exponential overflows somewhere in the carrier.
            "m.absorption=vec3(exp(1000.*dot(p,vec3(1.,0.,0.))));",
            "m.absorption=vec3(1./dot(p,p));",
        ] {
            let error = prove(body).unwrap_err().to_string();
            assert!(error.contains("cannot prove finite extinction"), "{body}: {error}");
        }
        // An unbounded numerator is reported as such, not as a singular denominator.
        let error = prove("m.absorption=vec3(world.x/2.);").unwrap_err().to_string();
        assert!(error.contains("arithmetic Divide has an unbounded") && !error.contains("denominator"), "{error}");
    }
    #[test]
    fn quotient_by_a_floor_of_its_own_weight_is_at_most_the_other_factor() -> Result<()> {
        // x*7/max(x, eps): the denominator's floor alone gives 7e6.
        let bound = prove("let x=saturate(p.x); m.absorption=vec3(x)*vec3(7.)/vec3(max(x,1e-6));")?;
        assert!(bound >= 7. && bound < 7.0001, "{bound}");
        Ok(())
    }
    #[test]
    fn weighted_mix_over_its_stored_total_lies_in_the_hull_of_the_weights() -> Result<()> {
        // Single-store locals, as Slang emits them; channel 2 mixes 3 and -1.
        let bound = prove("var a:f32=saturate(p.x); var b:f32=saturate(p.y); var total:f32=a+b;
            var u:vec3<f32>=vec3(a); var den:vec3<f32>=vec3(max(total,1e-6));
            m.absorption=(u*vec3(.1,.2,3.)+vec3(b)*vec3(2.,.5,-1.))/den;")?;
        assert!(bound >= 3. && bound < 3.001, "{bound}");
        Ok(())
    }
    #[test]
    fn ratio_of_a_square_to_its_shifted_base_is_at_most_the_base() -> Result<()> {
        // c*c/(c+knee) <= c; the floor alone gives 25/0.04.
        let bound = prove("let c=saturate(p.x)*5.; m.absorption=vec3(c*c/(c+.04));")?;
        assert!(bound >= 5. && bound < 5.001, "{bound}");
        Ok(())
    }
    #[test]
    fn unprovable_quotient_relations_keep_the_denominator_floor() -> Result<()> {
        // Each case reaches its fallback value (at least 1e6) somewhere in
        // the unit cube, so a tighter bound would be a picture bug.
        for body in [
            // One weight counted twice: (u+v) at a = 1e-6.
            "let a=saturate(p.x); m.absorption=vec3(a*.5+a*.5)/vec3(max(a*.5,1e-6));",
            // A term whose weight is not in the denominator.
            "let a=saturate(p.x); let b=saturate(p.y); m.absorption=vec3((a+b)/max(a,1e-6));",
            // A weight that can be negative: max picks the floor.
            "let x=p.x; m.absorption=vec3(abs(x/max(x,1e-6)));",
            // The weight is stored again after the total was taken.
            "var a:f32=saturate(p.x)*1e-9; var t:f32=max(a,1e-6); a=saturate(p.y); m.absorption=vec3(a/t);",
            // The total is read before its only store, so it is still zero there.
            "var a:f32=saturate(p.x); var t:f32; let early=max(t,1e-6); t=a; m.absorption=vec3(a/early);",
            // A weight from a branch is not a single top-level store.
            "var a:f32=0.; if p.z>0. {a=saturate(p.x);} let t=max(a,1e-6); a=1.; m.absorption=vec3(a/t);",
        ] {
            let bound = prove(body)?;
            assert!(bound >= 1e6 * 0.999, "{body}: {bound}");
        }
        Ok(())
    }
    /// The largest binary32 result over a grid of the unit cube, evaluated
    /// in the shader's own operation order (gradual underflow).
    fn runtime_peak(f: impl Fn(f32, f32, f32) -> f32) -> f32 {
        let grid = [-1f32, -0.5, 0., 0.25, 0.5, 0.75, 1.];
        let mut peak = 0f32;
        for x in grid { for y in grid { for z in grid { peak = peak.max(f(x, y, z)); } } }
        peak
    }
    #[test]
    fn regrouped_products_are_not_cancelled() -> Result<()> {
        // Audit 336-1: (x*z)*y over max((x*y)*z, eps) at x = y = 1e-25,
        // z = 1e30. The denominator's x*y underflows to zero; the numerator
        // stays normal, so the runtime ratio is 1e10, not about one.
        let operands = "let x=1e-25*saturate(p.x); let y=1e-25*saturate(p.y); let z=1e30*saturate(p.z);";
        let saturate = |v: f32| v.clamp(0., 1.);
        let operands_at = |a: f32, b: f32, c: f32| (1e-25f32 * saturate(a), 1e-25f32 * saturate(b), 1e30f32 * saturate(c));
        let regrouped = prove(&format!("{operands} m.absorption=vec3(((x*z)*y)/max((x*y)*z,1e-30));"))?;
        let peak = runtime_peak(|a, b, c| { let (x, y, z) = operands_at(a, b, c); ((x * z) * y) / ((x * y) * z).max(1e-30) });
        assert!(peak >= 1e10 && regrouped >= peak, "{regrouped} vs runtime {peak}");
        // The same grouping, written twice, is two evaluations: still the floor.
        let twice = prove(&format!("{operands} m.absorption=vec3((((x*y)*z)*7.)/max((x*y)*z,1e-30));"))?;
        let peak = runtime_peak(|a, b, c| { let (x, y, z) = operands_at(a, b, c); (((x * y) * z) * 7.) / ((x * y) * z).max(1e-30) });
        assert!(peak <= 7. && twice >= 1e6, "{twice} vs runtime {peak}");
        // One shared evaluation of the weight is the relation.
        let shared = prove(&format!("{operands} let w=(x*y)*z; m.absorption=vec3((w*7.)/max(w,1e-30));"))?;
        assert!(shared >= peak && shared < 7.0001, "{shared} vs runtime {peak}");
        Ok(())
    }
    #[test]
    fn flushed_results_are_amplified_by_later_factors() -> Result<()> {
        // w*a rounds up to the smallest subnormal (67% high) and b scales
        // that error by 1e30: 1.40e15 at runtime, above the 8.41e14 the
        // cofactor a*b allows.
        let a = 8.407791e-16f32;
        let bound = prove(&format!("let w=1e-30*saturate(p.x); let a={a:e}*saturate(p.y); let b=1e30*saturate(p.z);
            m.absorption=vec3(((w*a)*b)/max(w,1e-30));"))?;
        let peak = runtime_peak(|x, y, z| {
            let (w, a, b) = (1e-30f32 * x.clamp(0., 1.), a * y.clamp(0., 1.), 1e30f32 * z.clamp(0., 1.));
            ((w * a) * b) / w.max(1e-30)
        });
        assert!(peak > 1.4e15 && bound >= peak, "{bound} vs runtime {peak}");
        Ok(())
    }
    #[test]
    fn disjoint_enclosures_keep_the_ordinary_result() {
        let ordinary = Value::NumberRange(5., 6.);
        assert_eq!(quotient::intersect(Value::NumberRange(1., 2.), ordinary.clone()), ordinary);
        assert_eq!(quotient::intersect(Value::NumberRange(1., 5.5), ordinary), Value::NumberRange(5., 5.5));
    }
    #[test]
    fn certificate_search_stops_at_its_budget() -> Result<()> {
        // Audit 336-4: sixteen terms, each the product of the same sixteen
        // denominator addends, used to multiply 16^16 choices in a machine
        // word (zero in release, a panic with overflow checks).
        let factors = (0..16).map(|i| format!("let f{i}=saturate(p.x+{i}.);")).collect::<String>();
        let product = (0..16).map(|i| format!("f{i}")).collect::<Vec<_>>().join("*");
        let numerator = vec![format!("({product})"); 16].join("+");
        let total = (0..16).map(|i| format!("f{i}")).collect::<Vec<_>>().join("+");
        let bound = prove(&format!("{factors} m.absorption=vec3(({numerator})/({total}));"))?;
        // Every factor is one at p.x = 1, so the ratio reaches one there.
        assert!(bound >= 1., "{bound}");
        // Eight weights is the limit the relation uses; a ninth term is not proved.
        let weights = |n: usize| {
            let terms = (0..n).map(|i| format!("a{i}*{}.", i + 1)).collect::<Vec<_>>().join("+");
            let total = (0..n).map(|i| format!("a{i}")).collect::<Vec<_>>().join("+");
            let operands = (0..n).map(|i| format!("let a{i}=saturate(p.x+{i}.*.1);")).collect::<String>();
            prove(&format!("{operands} m.absorption=vec3(({terms})/max({total},1e-6));"))
        };
        let eight = weights(8)?;
        assert!(eight >= 8. && eight < 8.001, "{eight}");
        assert!(weights(9)? >= 1e6);
        Ok(())
    }
    #[test]
    fn shared_subexpressions_spend_one_visit_budget() -> Result<()> {
        // Audit 341-3: thirty doublings `s = s + s` are 31 nodes but 2^30
        // paths; collecting the denominator's addends used to follow every
        // path. The shared budget ends the search and the ordinary enclosure
        // applies: 7 over the floor 2^30 * 1e-20.
        let chain = |name: &str, first: &str| {
            let mut lets = format!("let {name}0={first};");
            for i in 1..=30 { lets += &format!("let {name}{i}={name}{p}+{name}{p};", p = i - 1); }
            lets
        };
        let started = std::time::Instant::now();
        let x = "let x=saturate(p.x);";
        let bound = prove(&format!("{x} {} m.absorption=vec3(x*7./s30);", chain("s", "max(x,1e-20)")))?;
        assert!(started.elapsed() < std::time::Duration::from_secs(10), "{:?}", started.elapsed());
        let ordinary = (7. / (2f64.powi(30) * f64::from(1e-20f32))) as f32;
        assert!(bound >= ordinary && bound <= ordinary * 1.001, "{bound} vs {ordinary}");
        // A short chain stays within the budget and keeps the relation:
        // x*7 over 2^4 * max(x, eps) is at most 7/16 (proved at most 7).
        let short = chain("s", "max(x,1e-20)");
        let short = short.split("let s5").next().unwrap();
        let bound = prove(&format!("{x} {short} m.absorption=vec3(x*7./s4);"))?;
        assert!(bound >= 7. / 16. && bound < 7.001, "{bound}");
        Ok(())
    }
    /// Structs nested `depth` deep around one f32, a value of that type
    /// holding `inner`, and a read of its field.
    fn nested(depth: usize) -> String {
        (1..=depth).fold("struct N0 {v:f32}\n".to_owned(), |text, i| text + &format!("struct N{i} {{n:N{}}}\n", i - 1))
    }
    fn nest(depth: usize, inner: &str) -> String {
        (0..=depth).fold(inner.to_owned(), |text, i| format!("N{i}({text})"))
    }
    fn field(value: &str, depth: usize) -> String { format!("{value}{}.v", ".n".repeat(depth)) }
    #[test]
    fn deep_projections_are_compared_hop_by_hop() -> Result<()> {
        // e-qualrev on #4786: two separately emitted reads of one nested
        // field are compared one projection at a time, each hop charged to
        // the quotient's budget. Within it they are still the same value.
        let depth = 60;
        let read = field("t", depth);
        let bound = prove_declared(&nested(depth), &format!("let t={}; m.absorption=vec3({read}*7./max({read},1e-6));",
            nest(depth, "saturate(p.x)")), None, MediumBound::Extinction)?;
        assert!(bound >= 7. && bound < 7.0001, "{bound}");
        // A different innermost value is not the same, even with every projection equal.
        let bound = prove_declared(&nested(depth), &format!("let t={}; let u={}; m.absorption=vec3({}*7./max({},1e-6));",
            nest(depth, "saturate(p.x)"), nest(depth, "saturate(p.x)"), field("t", depth), field("u", depth)), None, MediumBound::Extinction)?;
        assert!(bound >= 7e6 * 0.999, "{bound}");
        Ok(())
    }
    #[test]
    fn deep_projections_under_shared_sums_spend_the_budget() -> Result<()> {
        // Fifteen independently built values, each read through sixty
        // projections and summed: every addend is compared with the others
        // hop by hop, and within the budget the relation holds.
        let depth = 60;
        let values = (0..15).map(|i| format!("let t{i}={};", nest(depth, &format!("saturate(p.x-{i}.*.1)")))).collect::<String>();
        let total = (0..15).map(|i| field(&format!("t{i}"), depth)).collect::<Vec<_>>().join("+");
        let numerator = format!("{}*7.", field("t0", depth));
        let prove_over = |chain: &str, denominator: &str| prove_declared(&nested(depth),
            &format!("{values} let s0=max({total},1e-20); {chain} m.absorption=vec3({numerator}/{denominator});"), None, MediumBound::Extinction);
        let bound = prove_over("", "s0")?;
        assert!(bound >= 7. && bound < 7.001, "{bound}");
        // Doubled four times, every path repeats those comparisons: about
        // 500 walk calls, far inside the budget, but sixteen passes of
        // roughly 6,000 charged projection hops each. The shared budget ends
        // the search and the ordinary enclosure applies: 7 over 2^4 * 1e-20.
        let chain = (1..=4).map(|i| format!("let s{i}=s{p}+s{p};", p = i - 1)).collect::<String>();
        let started = std::time::Instant::now();
        let bound = prove_over(&chain, "s4")?;
        let elapsed = started.elapsed();
        assert!(elapsed < std::time::Duration::from_secs(10), "{elapsed:?}");
        let ordinary = (7. / (2f64.powi(4) * f64::from(1e-20f32))) as f32;
        assert!(bound >= ordinary && bound <= ordinary * 1.001, "{bound} vs {ordinary}");
        Ok(())
    }
    #[test]
    fn emission_bound_uses_brightest_channel_and_ignores_extinction() -> Result<()> {
        let bound=prove_coefficient("m.absorption=vec3(100.);m.emission=vec3(0.,3.*max(p.x,0.),1.);",MediumBound::Emission)?;
        assert!((3.0..3.00001).contains(&bound));
        assert_eq!(prove_coefficient("m.scattering=vec3(100.);",MediumBound::Emission)?,0.);
        Ok(())
    }
    #[test]
    fn integer_conversion_encloses_backend_rounding() -> Result<()> {
        // Nearest rounds -16777219 down; toward zero rounds it up. The old
        // singleton conversion certified zero while a permitted result was two.
        let bound=prove("let n=select(-16777219i,-16777219i,p.x>0.);m.absorption=vec3(f32(n)+16777220.);")?;
        assert!(bound>=2. && bound<2.00001,"{bound}");
        assert_eq!(prove("m.absorption=vec3(f32(0i));")?,0.);
        Ok(())
    }
    #[test]
    fn positive_subnormal_bound_survives_gpu_flush() -> Result<()> {
        assert_eq!(prove("m.absorption=vec3(1e-40);")?,f32::MIN_POSITIVE);
        assert_eq!(prove("m.absorption=vec3(0.);")?,0.);
        Ok(())
    }
    #[test]
    fn complete_expression_and_narrow_peak_are_enclosed() -> Result<()> {
        let bound=prove("m.absorption=vec3(2.+p.x+time);m.scattering=vec3(3.*p.y*p.y);")?;
        assert!(bound>=8. && bound<8.00002,"{bound}");
        // All 9^3 spatial probes can miss this entire nonzero branch.
        let bound=prove("if p.x>0.01 && p.x<0.02 {m.scattering=vec3(1000.);}")?;
        assert!(bound>=1000. && bound<1000.01,"{bound}");
        Ok(())
    }
    #[test]
    fn nonlinear_extinction_is_not_a_substituted_input_maximum() -> Result<()> {
        let bound=prove("let density=clamp(p.x,0.,1.);m.absorption=vec3(density*(1.-density));")?;
        assert!(bound>=0.25 && bound<1.00001,"{bound}");
        Ok(())
    }
    #[test]
    fn zero_extinction_retains_uniform_emission_estimator() -> Result<()> {
        assert_eq!(prove("m.emission=vec3(1.+p.x);m.absorption=vec3(0.);m.scattering=vec3(0.);")?,0.);
        Ok(())
    }
    #[test]
    fn flushed_operands_and_division_accuracy_are_enclosed() {
        let division=binary(naga::BinaryOperator::Divide,Value::Number(1e-40),Value::Number(1e-30));
        let (lo,hi)=bounds(&division).unwrap();
        assert!(lo<=0. && hi>=1e-10);
        let root=square_root(Value::Number(1e-40));
        let (lo,hi)=bounds(&root).unwrap();
        assert!(lo==0. && hi>=1e-20);
    }
    #[test]
    fn bounded_factors_compose_with_gaussian() -> Result<()> {
        let bound = prove("m.absorption=vec3(exp(-dot(p,p))*smoothstep(-1.,1.,p.x));")?;
        assert!(bound >= 1. && bound < 1.001, "{bound}");
        Ok(())
    }
    #[test]
    fn smoothstep_is_monotone_and_bounded_on_unit_interval() -> Result<()> {
        // Forge pattern: d * smoothstep(0.010, 0.12, d) must not inflate by 3x.
        let bound = prove("let d=max(p.x,0.); m.absorption=vec3(16.4*d*smoothstep(0.010,0.12,d));").context("forge")?;
        assert!(bound >= 16.4 && bound < 16.401, "{bound}");
        // Narrow subinterval stays near [s(0.25), s(0.5)] = [0.15625, 0.5].
        let bound = prove("let x=0.375+0.125*p.x; m.absorption=vec3(smoothstep(0.,1.,x));").context("narrow")?;
        assert!(bound >= 0.5 && bound < 0.5001, "{bound}");
        // Vacuum at zero and complement under sqrt remain sound and tight.
        assert_eq!(prove("let z=max(p.x-2.,0.); m.absorption=vec3(smoothstep(0.010,0.12,z));").context("vacuum")?, 0.);
        let bound = prove("let d=max(p.x,0.); m.absorption=vec3(sqrt(1.-smoothstep(0.010,0.12,d)));").context("complement")?;
        assert!(bound >= 1. && bound < 1.001, "{bound}");
        // Unknown input stays bounded in [0, 1] while keeping NaN uncertainty for branches.
        let bound = prove("m.absorption=vec3(smoothstep(0.,1.,world.x));").context("unknown")?;
        assert!(bound >= 1. && bound < 1.0001, "{bound}");
        let bound = prove("m.absorption=vec3(select(10., 1., smoothstep(0.,1.,world.x) >= 0.));").context("select")?;
        assert!((10. .. 10.0001).contains(&bound), "{bound}");
        // Unordered edges still refuse.
        assert!(prove("m.absorption=vec3(smoothstep(1.,0.,p.x));").is_err());
        Ok(())
    }
    #[test]
    fn mix_encloses_multilinear_corners_without_trilinear_blowup() -> Result<()> {
        let (lo, hi) = bounds(&mix(
            Value::NumberRange(-1., 1.),
            Value::NumberRange(-1., 1.),
            Value::NumberRange(0., 1.),
        )).unwrap();
        assert!(lo <= -1. && lo > -1.0001 && hi >= 1. && hi < 1.0001, "[{lo}, {hi}]");
        // Three nested lerps stay near 1 instead of blowing up to 27.
        let bound = prove("let u=saturate(p);
            let a=p.x; let b=p.y; let c=p.z; let d=-p.x;
            let x0=mix(a,b,u.x); let x1=mix(c,d,u.x);
            let x2=mix(b,c,u.x); let x3=mix(d,a,u.x);
            let y0=mix(x0,x1,u.y); let y1=mix(x2,x3,u.y);
            m.absorption=vec3(abs(mix(y0,y1,u.z)));")?;
        assert!(bound >= 1. && bound < 1.001, "{bound}");
        // Nonnegative endpoints blended with t in [0, 1] stay nonnegative under sqrt.
        let bound = prove("let t=saturate(p.x); m.absorption=vec3(sqrt(mix(max(p.y,0.),max(p.z,0.),t)));")?;
        assert!(bound >= 1. && bound < 1.001, "{bound}");
        // Overflowing mix intermediates still refuse.
        assert!(prove("m.absorption=vec3(mix(3e38*p.x,-3e38*p.y,0.5));").is_err());
        Ok(())
    }
    #[test]
    fn integer_bitmasks_shifts_and_floor_diff_stay_tight() -> Result<()> {
        // Masked and shifted opaque hashes do not inflate to full u32::MAX (256x).
        let bound = prove("let n=bitcast<u32>(p.x)*2246822519u;
            m.absorption=vec3(f32(n & 0x00ffffffu) / 16777215.);")?;
        assert!(bound >= 1. && bound < 1.0001, "{bound}");
        let bound = prove("let n=bitcast<u32>(p.x)*2246822519u;
            m.absorption=vec3(f32(n >> 8u) / 16777215.);")?;
        assert!(bound >= 1. && bound < 1.0001, "{bound}");
        let bound = prove("let n=bitcast<u32>(p.x)*2246822519u;
            m.absorption=vec3(f32(n % 256u) / 255.);")?;
        assert!(bound >= 1. && bound < 1.0001, "{bound}");
        // Signed mask with sign bit clear is nonnegative; negative mask stays signed.
        let bound = prove("let n=bitcast<i32>(p.x);
            m.absorption=vec3(f32(n & 0x00ffffff) / 16777215.);")?;
        assert!(bound >= 1. && bound < 1.0001, "{bound}");
        assert!(prove("let n=bitcast<i32>(p.x); m.absorption=vec3(sqrt(f32(n & -1)));").is_err());
        // Vector int-to-float conversion propagates per-lane masks.
        let bound = prove("let q=bitcast<vec3<u32>>(p)*vec3(1597334677u);
            m.absorption=vec3<f32>(q & vec3(0x00ffffffu)) / 16777215.;")?;
        assert!(bound >= 1. && bound < 1.0001, "{bound}");
        // Single-store floor subtraction x - floor(x) encloses [0, 1] rather than [-2X, 2X].
        let bound = prove("let x=p.x*10.; let fl=floor(x); m.absorption=vec3(x-fl);")?;
        assert!(bound >= 1. && bound < 1.0001, "{bound}");
        // Reassigned local is not misidentified as floor(x).
        let bound = prove("var fl=floor(p.x*10.); fl=p.y*10.; m.absorption=vec3(abs(p.x*10.-fl));")?;
        assert!(bound >= 20., "{bound}");
        Ok(())
    }
    #[test]
    fn power_encloses_nonnegative_bases_and_refuses_undefined_domains() -> Result<()> {
        // Forge density shaping: pow(max(d - 0.012, 0.0), 1.12).
        let bound = prove("let d=max(p.x-0.012,0.); m.absorption=vec3(16.4*pow(d,1.12));")?;
        let expected = 16.4f32 * (1.0f32 - 0.012).powf(1.12);
        assert!(bound >= expected && bound < expected * 1.001, "{bound} vs {expected}");
        // Vacuum at zero base with positive exponent.
        assert_eq!(prove("m.absorption=vec3(pow(0.,1.12));")?, 0.);
        // Strictly positive base with negative exponent.
        let bound = prove("let x=0.25+0.75*saturate(p.x); m.absorption=vec3(pow(x,-0.5));")?;
        assert!(bound >= 2. && bound < 2.001, "{bound}");
        // Undefined or overflowing domains still refuse.
        for expr in ["pow(p.x,1.12)", "pow(max(p.x,0.),0.)", "pow(max(p.x,0.),-1.)", "pow(2.,200.)"] {
            assert!(prove(&format!("m.absorption=vec3({expr});")).is_err(), "{expr} should refuse");
        }
        Ok(())
    }
    #[test]
    fn exponential_extinction_encloses_the_complete_expression() -> Result<()> {
        let bound=prove("m.absorption=vec3(.75*exp(-5.*p.x));m.scattering=vec3(.25*exp(-5.*p.x));")?;
        let maximum=5f32.exp();
        assert!(bound>=maximum && bound<maximum*1.00001,"{bound} vs {maximum}");
        for x in [-80.,-5.,0.,5.,80.] {
            let Value::NumberRange(lo,hi)=exponential(Value::Number(x)) else {panic!("missing enclosure at {x}");};
            let exact=x.exp();
            assert!(lo<exact && hi>exact,"{lo} <= exp({x}) <= {hi}");
            let radius=(3.+2.*x.abs()).max(4.).ceil() as usize;
            let mut low=exact as f32;let mut high=low;
            for _ in 0..radius {low=low.next_down();high=high.next_up();}
            assert!(lo<=f64::from(low) && hi>=f64::from(high));
        }
        assert!(bounds(&exponential(Value::Number(-100.))).is_some_and(|(a,b)| a <= 0. && b >= (-100f64).exp()));
        assert!(bounds(&exponential_base(Value::Number(-127.), true))
            .is_some_and(|(lo, hi)| lo <= 0. && hi >= (-127f64).exp2()));
        assert!(matches!(exponential(Value::Number(100.)),Value::Unknown));
        Ok(())
    }
    #[test]
    fn exponential_extinction_encloses_complete_expression() -> Result<()> {
        for (expr,expected) in [("exp(-p.y)",1f64.exp()),("exp2(-p.y)",2.),
            ("exp(clamp(-1000.*p.y,-80.,80.))",80f64.exp())] {
            let bound=prove(&format!("m.absorption=vec3({expr});"))?;
            assert!(f64::from(bound)>=expected && f64::from(bound)<expected*1.0001,"{expr}: {bound}");
        }
        // exp(f32(ln(2))) lies just above 2. Its permitted result error
        // uses the larger ULP above 2, even when stepping down crosses 2.
        let x=f64::from(std::f32::consts::LN_2);
        let Value::NumberRange(lo,_)=exponential(Value::Number(x)) else {panic!("missing enclosure");};
        let ulp=f64::from(2f32.next_up()-2.);
        let permitted=x.exp()-(3.+2.*x.abs()).max(4.)*ulp;
        assert!(lo<=permitted,"{lo} excludes permitted result {permitted}");
        for x in [128.,256.] {
            assert!(matches!(exponential_base(Value::Number(x),true),Value::Unknown));
        }
        Ok(())
    }
    #[test]
    fn bounded_operations_recover_from_unknown_inputs() -> Result<()> {
        for (expression, expected) in [
            ("clamp(world.x, 0.1, 2.)", 2.),
            ("clamp(world, vec3(0.1), vec3(2.)).z", 2.),
            ("min(world.x, 2.)", 2.),
            ("0.5 * min(world.x, 2.)", 1.),
            ("min(max(world.x, 0.1), 2.)", 2.),
            ("saturate(world.x)", 1.),
        ] {
            let bound = prove(&format!("m.absorption=vec3({expression});"))?;
            assert!(bound >= expected && bound < expected + 0.00001, "{expression}: {bound}");
        }
        let bound = prove("m.absorption=vec3(f32(clamp(i32(world.x),1,2)));")?;
        assert!((2. .. 2.00001).contains(&bound));
        let bound = prove("m.absorption=vec3(select(10., 1., clamp(world.x,0.,1.) >= 0.));")?;
        assert!((10. .. 10.00001).contains(&bound));
        let bound = prove("m.absorption=vec3(min(clamp(world.x,0.,1.),10.));")?;
        assert!(bound >= 10.);
        assert!(prove("m.absorption=vec3(max(world.x, 2.));").is_err());
        Ok(())
    }
    #[test]
    fn trig_encloses_interior_extrema_and_tightens_narrow_inputs() -> Result<()> {
        for (expr, expected) in [
            ("sin(p.x * .25)", 0.25f32.sin()),
            ("cos(1. + p.x * .25)", 0.75f32.cos()),
            ("sin(1.5 + p.x * .25)", 1.),
            ("-sin(-1.5 + p.x * .25)", 1.),
            ("cos(p.x * .25)", 1.),
        ] {
            let bound = prove(&format!("m.absorption=vec3({expr});"))?;
            assert!(bound >= expected && bound < expected + 0.0005, "{expr}: {bound}");
        }
        Ok(())
    }
    #[test]
    fn squares_preserve_dependence_without_identifying_independent_operands() -> Result<()> {
        let bound = prove("m.absorption=vec3(sqrt(p.x*p.x + p.y*p.y));")?;
        assert!(bound >= 2f32.sqrt() && bound < 1.41422, "{bound}");
        let bound = prove("let v=p*p; m.absorption=vec3(sqrt(v.x*v.x));")?;
        assert!(bound >= 1. && bound < 1.00001, "{bound}");
        assert!(prove("var x=p.x; let before=x; x=p.y; m.absorption=vec3(sqrt(before*x));").is_err());
        assert!(prove("m.absorption=vec3(sqrt(p.x*p.y));").is_err());
        Ok(())
    }
    #[test]
    fn singular_and_unsupported_operations_refuse() {
        for expression in ["1./p.x","exp(1000.*p.x)","exp2(1000.*p.x)","world.x","clamp(p.x,1.,0.)"] {
            let error=prove(&format!("m.absorption=vec3({expression});")).unwrap_err().to_string();
            assert!(error.contains("cannot prove finite extinction"),"{error}");
        }
    }
}
