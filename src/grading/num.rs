//! Numbers for the equivalence checker: exact rationals while they fit, floats after.

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Num {
    /// Reduced fraction with a positive denominator.
    Rat(i128, i128),
    Float(f64),
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Num {
    pub const ZERO: Num = Num::Rat(0, 1);
    pub const ONE: Num = Num::Rat(1, 1);

    pub fn int(n: i128) -> Num {
        Num::Rat(n, 1)
    }

    pub fn rat(n: i128, d: i128) -> Num {
        if d == 0 {
            return Num::Float(if n == 0 { f64::NAN } else { f64::INFINITY * n.signum() as f64 });
        }
        let g = gcd(n, d).max(1);
        let s = if d < 0 { -1 } else { 1 };
        Num::Rat(s * n / g, s * d / g)
    }

    /// Parse a decimal literal such as `12`, `0.75` or `.5` exactly.
    pub fn parse_decimal(s: &str) -> Option<Num> {
        let (int_part, frac_part) = s.split_once('.').unwrap_or((s, ""));
        if int_part.is_empty() && frac_part.is_empty() {
            return None;
        }
        if !int_part.bytes().chain(frac_part.bytes()).all(|b| b.is_ascii_digit()) {
            return None;
        }
        let digits = format!("{int_part}{frac_part}");
        let digits = digits.trim_start_matches('0');
        if digits.len() > 30 || frac_part.len() > 30 {
            return s.parse::<f64>().ok().map(Num::Float);
        }
        let n: i128 = if digits.is_empty() { 0 } else { digits.parse().ok()? };
        Some(Num::rat(n, 10i128.pow(frac_part.len() as u32)))
    }

    pub fn f64(self) -> f64 {
        match self {
            Num::Rat(n, d) => n as f64 / d as f64,
            Num::Float(x) => x,
        }
    }

    pub fn is_integer(self) -> bool {
        matches!(self, Num::Rat(_, 1))
    }

    fn checked(n: Option<i128>, d: Option<i128>, fallback: impl FnOnce() -> f64) -> Num {
        match (n, d) {
            (Some(n), Some(d)) => Num::rat(n, d),
            _ => Num::Float(fallback()),
        }
    }

    pub fn add(self, o: Num) -> Num {
        match (self, o) {
            (Num::Rat(a, b), Num::Rat(c, d)) => Num::checked(
                a.checked_mul(d).and_then(|x| c.checked_mul(b).and_then(|y| x.checked_add(y))),
                b.checked_mul(d),
                || self.f64() + o.f64(),
            ),
            _ => Num::Float(self.f64() + o.f64()),
        }
    }

    pub fn neg(self) -> Num {
        match self {
            Num::Rat(a, b) => Num::Rat(-a, b),
            Num::Float(x) => Num::Float(-x),
        }
    }

    pub fn sub(self, o: Num) -> Num {
        self.add(o.neg())
    }

    pub fn mul(self, o: Num) -> Num {
        match (self, o) {
            (Num::Rat(a, b), Num::Rat(c, d)) => {
                Num::checked(a.checked_mul(c), b.checked_mul(d), || self.f64() * o.f64())
            }
            _ => Num::Float(self.f64() * o.f64()),
        }
    }

    pub fn div(self, o: Num) -> Num {
        match (self, o) {
            (Num::Rat(a, b), Num::Rat(c, d)) => {
                Num::checked(a.checked_mul(d), b.checked_mul(c), || self.f64() / o.f64())
            }
            _ => Num::Float(self.f64() / o.f64()),
        }
    }

    pub fn pow(self, e: Num) -> Num {
        if let (Num::Rat(a, b), Num::Rat(k, 1)) = (self, e) {
            if k.abs() <= 256 {
                let k32 = k.unsigned_abs() as u32;
                let exact = a.checked_pow(k32).zip(b.checked_pow(k32));
                if let Some((n, d)) = exact {
                    return if k >= 0 { Num::rat(n, d) } else { Num::rat(d, n) };
                }
            }
        }
        // Exact rational roots, e.g. 8^(1/3) or (4/9)^(1/2).
        if let (Num::Rat(a, b), Num::Rat(p, q)) = (self, e) {
            if a >= 0 && q > 1 && q <= 16 && p.abs() <= 64 {
                if let (Some(ra), Some(rb)) = (int_root(a, q as u32), int_root(b, q as u32)) {
                    return Num::rat(ra, rb).pow(Num::int(p));
                }
            }
        }
        Num::Float(self.f64().powf(e.f64()))
    }
}

/// The exact integer k-th root of n, if there is one.
fn int_root(n: i128, k: u32) -> Option<i128> {
    if n < 0 {
        return None;
    }
    let guess = (n as f64).powf(1.0 / k as f64).round() as i128;
    (guess.saturating_sub(1)..=guess + 1).find(|r| *r >= 0 && r.checked_pow(k) == Some(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rationals_stay_exact() {
        assert_eq!(Num::rat(2, 4), Num::Rat(1, 2));
        assert_eq!(Num::int(1).div(Num::int(3)).mul(Num::int(3)), Num::ONE);
        assert_eq!(Num::parse_decimal("0.75"), Some(Num::Rat(3, 4)));
        assert_eq!(Num::parse_decimal(".5"), Some(Num::Rat(1, 2)));
        assert_eq!(Num::int(8).pow(Num::rat(1, 3)), Num::int(2));
        assert_eq!(Num::int(2).pow(Num::int(-2)), Num::Rat(1, 4));
    }

    #[test]
    fn overflow_falls_back_to_float() {
        let big = Num::int(10).pow(Num::int(30));
        assert!(matches!(big.mul(big), Num::Float(_)));
        assert!(Num::int(10).pow(Num::int(10_000_000_000)).f64().is_infinite());
    }
}
