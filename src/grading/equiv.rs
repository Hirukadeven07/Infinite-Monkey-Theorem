//! Deciding whether a predicted answer means the same as the gold one.
//!
//! Follows math-verify's rules where they matter for MATH-500: equations are unwrapped
//! (`x = 3` matches `3`), sets ignore order, tuples and intervals don't, a written decimal
//! matches anything equal to it at 6 decimal places, and expressions with variables are
//! compared by evaluating both at several points.

use std::collections::BTreeSet;

use super::latex::{normalize, parse_answer, Answer, Expr, RelOp, MAX_LEN};
use super::num::Num;
use crate::schema::round_to;

/// Whether `pred` is a correct answer for `gold`.
pub fn equivalent(pred: &str, gold: &str) -> bool {
    let (p, g) = (normalize(pred), normalize(gold));
    if p.is_empty() || g.is_empty() {
        return false;
    }
    if compact(&p) == compact(&g) {
        return true;
    }
    if p.len() > MAX_LEN || g.len() > MAX_LEN {
        return false;
    }
    if is_words(&p) && is_words(&g) {
        return p.eq_ignore_ascii_case(&g);
    }
    match (parse_answer(&g), parse_answer(&p)) {
        (Some(ga), Some(pa)) => answers_eq(unwrap(ga, &pa), unwrap_pred(pa, &g)),
        _ => false,
    }
}

fn compact(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn is_words(s: &str) -> bool {
    s.chars().filter(|c| c.is_alphabetic()).count() > 1 && s.chars().all(|c| c.is_alphabetic() || c == ' ')
}

/// The gold side follows the prediction's form: `x = 1` matches a bare `1` (an assignment).
fn unwrap(gold: Answer, pred: &Answer) -> Answer {
    let pred_is_eq = matches!(pred, Answer::Rel { op: RelOp::Eq, .. } | Answer::Assign { .. });
    match gold {
        Answer::Rel { op: RelOp::Eq, lhs: Expr::Var(_), rhs } if !pred_is_eq => Answer::Scalar(rhs),
        Answer::Assign { rhs, .. } if !pred_is_eq => *rhs,
        g => g,
    }
}

/// A predicted equation is unwrapped when the gold answer isn't one: `9 = 1` vs `1` -> `1`.
fn unwrap_pred(pred: Answer, gold_text: &str) -> Answer {
    let gold_is_eq = matches!(parse_answer(gold_text), Some(Answer::Rel { op: RelOp::Eq, .. } | Answer::Assign { .. }));
    match pred {
        Answer::Rel { op: RelOp::Eq, rhs, .. } if !gold_is_eq => Answer::Scalar(rhs),
        Answer::Assign { rhs, .. } if !gold_is_eq => *rhs,
        p => p,
    }
}

fn answers_eq(g: Answer, p: Answer) -> bool {
    match (g, p) {
        (Answer::Scalar(a), Answer::Scalar(b)) => scalar_eq(&a, &b),
        (Answer::Seq { open: o1, close: c1, items: a }, Answer::Seq { open: o2, close: c2, items: b }) => {
            o1 == o2 && c1 == c2 && a.len() == b.len() && a.into_iter().zip(b).all(|(x, y)| answers_eq(x, y))
        }
        (Answer::Set(a), Answer::Set(b)) | (Answer::Union(a), Answer::Union(b)) => unordered_eq(a, b),
        (Answer::Set(a), Answer::Seq { items: b, .. }) | (Answer::Seq { items: a, .. }, Answer::Set(b)) => {
            unordered_eq(a, b)
        }
        (Answer::Matrix(a), Answer::Matrix(b)) => {
            a.len() == b.len()
                && a.iter().zip(&b).all(|(r, s)| r.len() == s.len() && r.iter().zip(s).all(|(x, y)| scalar_eq(x, y)))
        }
        (Answer::Rel { op: o1, lhs: l1, rhs: r1 }, Answer::Rel { op: o2, lhs: l2, rhs: r2 }) => {
            let d1 = Expr::Sub(Box::new(l1), Box::new(r1));
            let d2 = Expr::Sub(Box::new(l2.clone()), Box::new(r2.clone()));
            let flipped = Expr::Sub(Box::new(r2), Box::new(l2));
            match (o1, o2) {
                (a, b) if a == b && matches!(a, RelOp::Eq | RelOp::Ne) => {
                    scalar_eq(&d1, &d2) || scalar_eq(&d1, &flipped)
                }
                (a, b) if a == b => scalar_eq(&d1, &d2),
                (RelOp::Lt, RelOp::Gt) | (RelOp::Gt, RelOp::Lt) | (RelOp::Le, RelOp::Ge) | (RelOp::Ge, RelOp::Le) => {
                    scalar_eq(&d1, &flipped)
                }
                _ => false,
            }
        }
        (Answer::Assign { var: a, rhs: x }, Answer::Assign { var: b, rhs: y }) => a == b && answers_eq(*x, *y),
        // A one-element set is its element.
        (Answer::Set(mut a), b @ Answer::Scalar(_)) if a.len() == 1 => answers_eq(a.remove(0), b),
        (a @ Answer::Scalar(_), Answer::Set(mut b)) if b.len() == 1 => answers_eq(a, b.remove(0)),
        _ => false,
    }
}

/// Every element matched by a distinct element of the other side.
fn unordered_eq(a: Vec<Answer>, b: Vec<Answer>) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut used = vec![false; b.len()];
    'outer: for x in &a {
        for (j, y) in b.iter().enumerate() {
            if !used[j] && answers_eq(x.clone(), y.clone()) {
                used[j] = true;
                continue 'outer;
            }
        }
        return false;
    }
    true
}

// -- scalars ------------------------------------------------------------------------------

fn free_vars(e: &Expr, out: &mut BTreeSet<String>) {
    match e {
        Expr::Var(v) => {
            out.insert(v.clone());
        }
        Expr::Num { .. } | Expr::Pi | Expr::E | Expr::Infinity => {}
        Expr::Neg(a) | Expr::Func(_, a) | Expr::Factorial(a) | Expr::Percent(a) => free_vars(a, out),
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Pow(a, b)
        | Expr::Log(a, b)
        | Expr::Binom(a, b) => {
            free_vars(a, out);
            free_vars(b, out);
        }
    }
}

/// A single written number (possibly negated) and its count of written decimal places.
fn atomic(e: &Expr) -> Option<(Num, u32)> {
    match e {
        Expr::Num { value, decimals } => Some((*value, *decimals)),
        Expr::Neg(a) => atomic(a).map(|(v, d)| (v.neg(), d)),
        _ => None,
    }
}

/// A single written number, or a percentage of one: (inner value, decimal places).
fn atomic_or_pct(e: &Expr) -> Option<(Num, u32)> {
    match e {
        Expr::Percent(a) => atomic(a),
        _ => atomic(e),
    }
}

fn scalar_eq(g: &Expr, p: &Expr) -> bool {
    let mut vars = BTreeSet::new();
    free_vars(g, &mut vars);
    free_vars(p, &mut vars);
    if vars.is_empty() {
        let (ga, pa) = (atomic_or_pct(g), atomic_or_pct(p));
        let decimals = ga.map_or(0, |a| a.1).max(pa.map_or(0, |a| a.1));
        if let (Some((gv, _)), Some((pv, _))) = (ga, pa) {
            // 9% and 9 are the same answer when both are whole numbers.
            if decimals == 0 && gv.is_integer() && pv.is_integer() {
                return gv == pv;
            }
        }
        let (Some(gv), Some(pv)) = (eval(g, &|_| None), eval(p, &|_| None)) else { return false };
        if decimals > 0 {
            // A written decimal matches what rounds to it: 0.333333 is 1/3. Precision is at
            // least 6 places, more when the decimal itself is written more precisely (up to 12,
            // past which a float's own noise shows).
            return rounded_eq(gv, pv, decimals.clamp(6, 12) as usize);
        }
        return num_eq(gv, pv);
    }
    // With variables: compare at several points.
    let names: Vec<&String> = vars.iter().collect();
    let mut checked = 0;
    for trial in 0..4u32 {
        let value = |name: &str| -> Option<Num> {
            let i = names.iter().position(|n| *n == name)? as u32;
            // Distinct, irrational-looking values per variable and trial.
            Some(Num::Float(0.5 + 0.731 * (i + 1) as f64 + 0.377 * trial as f64 + 0.0613 * (i * trial) as f64))
        };
        let (Some(gv), Some(pv)) = (eval(g, &value), eval(p, &value)) else { return false };
        let (a, b) = (gv.f64(), pv.f64());
        if a.is_nan() && b.is_nan() {
            continue;
        }
        if !close(a, b, 1e-9) {
            return false;
        }
        checked += 1;
    }
    checked > 0
}

fn rounded_eq(a: Num, b: Num, digits: usize) -> bool {
    let (a, b) = (a.f64(), b.f64());
    if !a.is_finite() || !b.is_finite() {
        return a == b;
    }
    round_to(a, digits) == round_to(b, digits)
}

fn num_eq(a: Num, b: Num) -> bool {
    match (a, b) {
        (Num::Rat(..), Num::Rat(..)) => a == b,
        _ => close(a.f64(), b.f64(), 1e-12),
    }
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    if a.is_infinite() || b.is_infinite() {
        return a == b;
    }
    if a.is_nan() || b.is_nan() {
        return false;
    }
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

fn factorial(n: Num) -> Option<Num> {
    match n {
        Num::Rat(k, 1) if (0..=170).contains(&k) => {
            let mut acc = Num::ONE;
            for i in 2..=k {
                acc = acc.mul(Num::int(i));
            }
            Some(acc)
        }
        _ => None,
    }
}

fn binom(n: Num, k: Num) -> Option<Num> {
    match (n, k) {
        (Num::Rat(n, 1), Num::Rat(k, 1)) if k >= 0 && (0..=10_000).contains(&n) => {
            if k > n {
                return Some(Num::ZERO);
            }
            let mut acc = Num::ONE;
            for i in 0..k.min(n - k) {
                acc = acc.mul(Num::int(n - i)).div(Num::int(i + 1));
            }
            Some(acc)
        }
        _ => None,
    }
}

fn eval(e: &Expr, var: &dyn Fn(&str) -> Option<Num>) -> Option<Num> {
    let f = |x: f64| Some(Num::Float(x));
    Some(match e {
        Expr::Num { value, .. } => *value,
        Expr::Var(v) => var(v)?,
        Expr::Pi => Num::Float(std::f64::consts::PI),
        Expr::E => Num::Float(std::f64::consts::E),
        Expr::Infinity => Num::Float(f64::INFINITY),
        Expr::Neg(a) => eval(a, var)?.neg(),
        Expr::Add(a, b) => eval(a, var)?.add(eval(b, var)?),
        Expr::Sub(a, b) => eval(a, var)?.sub(eval(b, var)?),
        Expr::Mul(a, b) => eval(a, var)?.mul(eval(b, var)?),
        Expr::Div(a, b) => eval(a, var)?.div(eval(b, var)?),
        Expr::Pow(a, b) => eval(a, var)?.pow(eval(b, var)?),
        Expr::Percent(a) => eval(a, var)?.div(Num::int(100)),
        Expr::Factorial(a) => factorial(eval(a, var)?)?,
        Expr::Binom(a, b) => binom(eval(a, var)?, eval(b, var)?)?,
        Expr::Log(x, base) => {
            let (x, b) = (eval(x, var)?.f64(), eval(base, var)?.f64());
            return f(x.ln() / b.ln());
        }
        Expr::Func(name, a) => {
            let v = eval(a, var)?;
            if name == "sqrt" {
                return Some(v.pow(Num::rat(1, 2)));
            }
            if name == "abs" {
                return Some(if v.f64() < 0.0 { v.neg() } else { v });
            }
            let x = v.f64();
            return f(match name.as_str() {
                "sin" => x.sin(),
                "cos" => x.cos(),
                "tan" => x.tan(),
                "sec" => 1.0 / x.cos(),
                "csc" => 1.0 / x.sin(),
                "cot" => 1.0 / x.tan(),
                "arcsin" => x.asin(),
                "arccos" => x.acos(),
                "arctan" => x.atan(),
                "sinh" => x.sinh(),
                "cosh" => x.cosh(),
                "tanh" => x.tanh(),
                "ln" => x.ln(),
                "exp" => x.exp(),
                "floor" => return Some(floor_ceil(v, f64::floor)),
                "ceil" => return Some(floor_ceil(v, f64::ceil)),
                _ => return None,
            });
        }
    })
}

fn floor_ceil(v: Num, op: fn(f64) -> f64) -> Num {
    match v {
        Num::Rat(n, d) => {
            let q = n.div_euclid(d);
            if op(0.5) == 0.0 || n.rem_euclid(d) == 0 {
                Num::int(q)
            } else {
                Num::int(q + 1)
            }
        }
        Num::Float(x) => Num::Float(op(x)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_and_ceil_are_exact() {
        assert_eq!(floor_ceil(Num::rat(7, 2), f64::floor), Num::int(3));
        assert_eq!(floor_ceil(Num::rat(7, 2), f64::ceil), Num::int(4));
        assert_eq!(floor_ceil(Num::rat(-7, 2), f64::floor), Num::int(-4));
        assert_eq!(floor_ceil(Num::int(3), f64::ceil), Num::int(3));
    }
}
