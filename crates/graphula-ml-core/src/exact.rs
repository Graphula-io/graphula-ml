//! Zero-dependency exact arbitrary-precision unsigned integers (`ExactUint`),
//! reduced rationals (`ExactRat`), and exact binomial upper-tail p-values.
//! Eliminates `i128` denominator overflow when summing 2D polygon area fractions
//! and computes exact paired live-trial sign-test combinatorics with zero floats.

use std::cmp::Ordering;
use std::fmt;

/// Upper bound on paired discordant trial count for exact binomial tail computation.
pub const MAX_BINOMIAL_TRIALS: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactUint {
    /// Little-endian base-2^32 limbs, normalized with no trailing zero limbs.
    limbs: Vec<u32>,
}

impl ExactUint {
    pub fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    pub fn one() -> Self {
        Self { limbs: vec![1] }
    }

    pub fn from_u64(v: u64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        if hi == 0 {
            Self { limbs: vec![lo] }
        } else {
            Self {
                limbs: vec![lo, hi],
            }
        }
    }

    pub fn from_u128(mut v: u128) -> Self {
        let mut limbs = Vec::new();
        while v != 0 {
            limbs.push((v & 0xFFFF_FFFF) as u32);
            v >>= 32;
        }
        Self { limbs }
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    pub fn is_one(&self) -> bool {
        self.limbs.len() == 1 && self.limbs[0] == 1
    }

    pub fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
        }
    }

    fn get_bit(&self, bit: usize) -> bool {
        let idx = bit / 32;
        if idx >= self.limbs.len() {
            return false;
        }
        ((self.limbs[idx] >> (bit % 32)) & 1) != 0
    }

    fn set_bit(&mut self, bit: usize) {
        let idx = bit / 32;
        if idx >= self.limbs.len() {
            self.limbs.resize(idx + 1, 0);
        }
        self.limbs[idx] |= 1u32 << (bit % 32);
    }

    fn shl1(&mut self) {
        let mut carry = 0u32;
        for limb in &mut self.limbs {
            let next = *limb >> 31;
            *limb = (*limb << 1) | carry;
            carry = next;
        }
        if carry != 0 {
            self.limbs.push(carry);
        }
    }

    pub fn trailing_zeros(&self) -> usize {
        for (idx, &limb) in self.limbs.iter().enumerate() {
            if limb != 0 {
                return idx * 32 + limb.trailing_zeros() as usize;
            }
        }
        0
    }

    pub fn shr(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 32;
        let bit_shift = bits % 32;
        if word_shift >= self.limbs.len() {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(self.limbs.len() - word_shift);
        for i in word_shift..self.limbs.len() {
            let mut v = self.limbs[i] >> bit_shift;
            if bit_shift != 0 && i + 1 < self.limbs.len() {
                v |= self.limbs[i + 1] << (32 - bit_shift);
            }
            out.push(v);
        }
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    pub fn shl(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 32;
        let bit_shift = bits % 32;
        let mut out = vec![0u32; word_shift + self.limbs.len() + 1];
        let mut carry = 0u32;
        for (i, &limb) in self.limbs.iter().enumerate() {
            if bit_shift == 0 {
                out[word_shift + i] = limb;
            } else {
                out[word_shift + i] = (limb << bit_shift) | carry;
                carry = limb >> (32 - bit_shift);
            }
        }
        if carry != 0 {
            out[word_shift + self.limbs.len()] = carry;
        }
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    pub fn to_u128(&self) -> Option<u128> {
        if self.limbs.len() > 4 {
            return None;
        }
        let mut v = 0u128;
        for (i, &limb) in self.limbs.iter().enumerate() {
            v |= (limb as u128) << (i * 32);
        }
        Some(v)
    }

    pub fn pow2(exp: usize) -> Self {
        let mut out = Self::zero();
        out.set_bit(exp);
        out
    }

    pub fn pow10(exp: usize) -> Self {
        let mut out = Self::one();
        for _ in 0..exp {
            out = out.mul_u32(10);
        }
        out
    }

    pub fn add(&self, other: &Self) -> Self {
        let n = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let a = *self.limbs.get(i).unwrap_or(&0) as u64;
            let b = *other.limbs.get(i).unwrap_or(&0) as u64;
            let s = a + b + carry;
            out.push(s as u32);
            carry = s >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    /// Subtracts `other` from `self`; panics if `self < other`.
    pub fn sub(&self, other: &Self) -> Self {
        assert!(self >= other, "ExactUint subtraction underflow");
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for i in 0..self.limbs.len() {
            let a = self.limbs[i] as i64;
            let b = *other.limbs.get(i).unwrap_or(&0) as i64;
            let mut diff = a - b - borrow;
            if diff < 0 {
                diff += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(diff as u32);
        }
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    pub fn mul_u32(&self, factor: u32) -> Self {
        if self.is_zero() || factor == 0 {
            return Self::zero();
        }
        let f = factor as u64;
        let mut out = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry = 0u64;
        for &limb in &self.limbs {
            let p = (limb as u64) * f + carry;
            out.push(p as u32);
            carry = p >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    pub fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u32; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = (a as u64) * (b as u64) + (out[i + j] as u64) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            let mut k = i + other.limbs.len();
            while carry != 0 {
                let sum = (out[k] as u64) + carry;
                out[k] = sum as u32;
                carry = sum >> 32;
                k += 1;
            }
        }
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    pub fn div_rem_u32(&self, divisor: u32) -> (Self, u32) {
        assert!(divisor != 0, "division by zero");
        if self.is_zero() {
            return (Self::zero(), 0);
        }
        let d = divisor as u64;
        let mut q = vec![0u32; self.limbs.len()];
        let mut rem = 0u64;
        for i in (0..self.limbs.len()).rev() {
            let cur = (rem << 32) | (self.limbs[i] as u64);
            q[i] = (cur / d) as u32;
            rem = cur % d;
        }
        let mut quot = Self { limbs: q };
        quot.normalize();
        (quot, rem as u32)
    }

    pub fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        assert!(!divisor.is_zero(), "division by zero");
        if self < divisor {
            return (Self::zero(), self.clone());
        }
        if divisor.limbs.len() == 1 {
            let (q, r) = self.div_rem_u32(divisor.limbs[0]);
            return (q, Self::from_u64(r as u64));
        }
        let mut q = Self::zero();
        let mut r = Self::zero();
        for bit in (0..self.bit_len()).rev() {
            r.shl1();
            if self.get_bit(bit) {
                if r.limbs.is_empty() {
                    r.limbs.push(1);
                } else {
                    r.limbs[0] |= 1;
                }
            }
            if &r >= divisor {
                r = r.sub(divisor);
                q.set_bit(bit);
            }
        }
        q.normalize();
        r.normalize();
        (q, r)
    }

    pub fn gcd(mut a: Self, mut b: Self) -> Self {
        while !b.is_zero() {
            let (_, r) = a.div_rem(&b);
            a = b;
            b = r;
        }
        if a.is_zero() {
            Self::one()
        } else {
            a
        }
    }

    pub fn from_decimal_str(s: &str) -> Result<Self, String> {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("invalid unsigned decimal integer '{}'", s));
        }
        let mut out = Self::zero();
        for chunk in s.as_bytes().chunks(9) {
            let mut val = 0u32;
            let mut scale = 1u32;
            for &b in chunk {
                val = val * 10 + (b - b'0') as u32;
                scale *= 10;
            }
            out = out.mul_u32(scale).add(&Self::from_u64(val as u64));
        }
        Ok(out)
    }

    pub fn to_decimal_string(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let mut cur = self.clone();
        let mut chunks = Vec::new();
        while !cur.is_zero() {
            let (q, r) = cur.div_rem_u32(1_000_000_000);
            chunks.push(r);
            cur = q;
        }
        let mut out = String::new();
        if let Some(&top) = chunks.last() {
            out.push_str(&top.to_string());
        }
        for &c in chunks.iter().rev().skip(1) {
            out.push_str(&format!("{:09}", c));
        }
        out
    }
}

impl Ord for ExactUint {
    fn cmp(&self, other: &Self) -> Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }
}

impl PartialOrd for ExactUint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactRat {
    neg: bool,
    num: ExactUint,
    den: ExactUint,
}

impl ExactRat {
    pub fn zero() -> Self {
        Self {
            neg: false,
            num: ExactUint::zero(),
            den: ExactUint::one(),
        }
    }

    pub fn one() -> Self {
        Self {
            neg: false,
            num: ExactUint::one(),
            den: ExactUint::one(),
        }
    }

    pub fn from_int(v: i128) -> Self {
        Self {
            neg: v < 0,
            num: ExactUint::from_u128(v.unsigned_abs()),
            den: ExactUint::one(),
        }
    }

    pub fn from_parts(neg: bool, num: ExactUint, den: ExactUint) -> Result<Self, String> {
        if den.is_zero() {
            return Err("rational denominator must be > 0".to_string());
        }
        if num.is_zero() {
            return Ok(Self::zero());
        }
        let g = ExactUint::gcd(num.clone(), den.clone());
        let (rn, _) = num.div_rem(&g);
        let (rd, _) = den.div_rem(&g);
        Ok(Self {
            neg,
            num: rn,
            den: rd,
        })
    }

    /// Parses an exact rational (`"3/4"`, `"-15/8"`), decimal (`"12.5"`), or integer (`"-42"`).
    pub fn parse_exact(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        if s.is_empty() {
            return Err("empty exact scalar".to_string());
        }
        let (neg, body) = if let Some(b) = s.strip_prefix('-') {
            (true, b)
        } else if let Some(b) = s.strip_prefix('+') {
            (false, b)
        } else {
            (false, s)
        };
        if let Some((num_s, den_s)) = body.split_once('/') {
            let num = ExactUint::from_decimal_str(num_s)?;
            let den = ExactUint::from_decimal_str(den_s)?;
            return Self::from_parts(neg, num, den);
        }
        if let Some((whole, frac)) = body.split_once('.') {
            if whole.is_empty() || frac.is_empty() {
                return Err(format!("invalid exact decimal '{}'", raw));
            }
            let trimmed_frac = frac.trim_end_matches('0');
            let combined = format!("{}{}", whole, trimmed_frac);
            let num = ExactUint::from_decimal_str(&combined)?;
            let den = ExactUint::pow10(trimmed_frac.len());
            return Self::from_parts(neg, num, den);
        }
        let num = ExactUint::from_decimal_str(body)?;
        Self::from_parts(neg, num, ExactUint::one())
    }

    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    pub fn is_negative(&self) -> bool {
        self.neg && !self.num.is_zero()
    }

    pub fn is_positive(&self) -> bool {
        !self.neg && !self.num.is_zero()
    }

    pub fn negate(&self) -> Self {
        if self.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: !self.neg,
                num: self.num.clone(),
                den: self.den.clone(),
            }
        }
    }

    pub fn abs(&self) -> Self {
        Self {
            neg: false,
            num: self.num.clone(),
            den: self.den.clone(),
        }
    }

    pub fn from_u128_ratio(num: u128, den: u128) -> Result<Self, String> {
        Self::from_parts(false, ExactUint::from_u128(num), ExactUint::from_u128(den))
    }

    /// Computes exact `ceil(self)` for a non-negative rational into `usize`.
    pub fn ceil_usize(&self) -> Result<usize, String> {
        if self.is_negative() {
            return Err(format!(
                "ceil_usize requires non-negative rational, got {}",
                self
            ));
        }
        if self.is_zero() {
            return Ok(0);
        }
        let (q, r) = self.num.div_rem(&self.den);
        let ceiled = if r.is_zero() {
            q
        } else {
            q.add(&ExactUint::one())
        };
        ceiled
            .to_decimal_string()
            .parse::<usize>()
            .map_err(|_| format!("ceil_usize overflow for {}", self))
    }

    pub fn add(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let lhs = self.num.mul(&other.den);
        let rhs = other.num.mul(&self.den);
        let den = self.den.mul(&other.den);
        if self.neg == other.neg {
            Self::from_parts(self.neg, lhs.add(&rhs), den).unwrap()
        } else {
            match lhs.cmp(&rhs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self::from_parts(self.neg, lhs.sub(&rhs), den).unwrap(),
                Ordering::Less => Self::from_parts(other.neg, rhs.sub(&lhs), den).unwrap(),
            }
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.negate())
    }

    pub fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        Self::from_parts(
            self.neg ^ other.neg,
            self.num.mul(&other.num),
            self.den.mul(&other.den),
        )
        .unwrap()
    }

    pub fn div(&self, other: &Self) -> Result<Self, String> {
        if other.is_zero() {
            return Err("division by zero".to_string());
        }
        if self.is_zero() {
            return Ok(Self::zero());
        }
        Self::from_parts(
            self.neg ^ other.neg,
            self.num.mul(&other.den),
            self.den.mul(&other.num),
        )
    }

    pub fn to_exact_string(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let sign = if self.neg { "-" } else { "" };
        if self.den.is_one() {
            format!("{}{}", sign, self.num.to_decimal_string())
        } else {
            format!(
                "{}{}/{}",
                sign,
                self.num.to_decimal_string(),
                self.den.to_decimal_string()
            )
        }
    }

    /// Formats a rounded fixed-point decimal representation (for human-readable display alongside exact ratios).
    pub fn to_decimal_approx(&self, places: usize) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let scale = ExactUint::pow10(places);
        let scaled = self.num.mul(&scale);
        let (mut q, r) = scaled.div_rem(&self.den);
        // Round half up
        let mut twice_r = r;
        twice_r.shl1();
        if twice_r >= self.den {
            q = q.add(&ExactUint::one());
        }
        if q.is_zero() {
            return "0".to_string();
        }
        let sign = if self.neg { "-" } else { "" };
        if places == 0 {
            return format!("{}{}", sign, q.to_decimal_string());
        }
        let digits = q.to_decimal_string();
        let (whole, frac) = if digits.len() <= places {
            let pad = "0".repeat(places - digits.len());
            ("0".to_string(), format!("{}{}", pad, digits))
        } else {
            let split = digits.len() - places;
            (digits[..split].to_string(), digits[split..].to_string())
        };
        let trimmed = frac.trim_end_matches('0');
        if trimmed.is_empty() {
            format!("{}{}", sign, whole)
        } else {
            format!("{}{}.{}", sign, whole, trimmed)
        }
    }
}

impl Ord for ExactRat {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.is_negative(), other.is_negative()) {
            (true, false) => return Ordering::Less,
            (false, true) => return Ordering::Greater,
            _ => {}
        }
        let lhs = self.num.mul(&other.den);
        let rhs = other.num.mul(&self.den);
        if self.is_negative() {
            rhs.cmp(&lhs)
        } else {
            lhs.cmp(&rhs)
        }
    }
}

impl PartialOrd for ExactRat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for ExactRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_exact_string())
    }
}

/// Computes the exact one-sided binomial upper-tail p-value:
/// `P(X >= k | X ~ Binomial(n, 1/2)) = (1 / 2^n) * sum_{j=k..=n} C(n, j)`.
/// Used for exact McNemar / paired sign-test evidence on discordant live trials.
pub fn exact_binomial_upper_tail(k: usize, n: usize) -> Result<ExactRat, String> {
    if n > MAX_BINOMIAL_TRIALS {
        return Err(format!(
            "discordant trial count {} exceeds maximum supported exact binomial size {}",
            n, MAX_BINOMIAL_TRIALS
        ));
    }
    if k == 0 {
        return Ok(ExactRat::one());
    }
    if k > n {
        return Ok(ExactRat::zero());
    }
    // Compute C(n, j) iteratively from j = 0..=n-k (using symmetry C(n, j) == C(n, n - j))
    let upper_j = n - k;
    let mut coeff = ExactUint::one();
    let mut sum = coeff.clone();
    for j in 0..upper_j {
        let num_factor = (n - j) as u32;
        let den_factor = (j + 1) as u32;
        coeff = coeff.mul_u32(num_factor);
        let (next, rem) = coeff.div_rem_u32(den_factor);
        debug_assert_eq!(rem, 0);
        coeff = next;
        sum = sum.add(&coeff);
    }
    // Reduce sum / 2^n directly via trailing zero bits in O(n) instead of generic Euclidean GCD.
    let tz = sum.trailing_zeros().min(n);
    let reduced_num = sum.shr(tz);
    let reduced_den = ExactUint::pow2(n - tz);
    Ok(ExactRat {
        neg: false,
        num: reduced_num,
        den: reduced_den,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_rat_arithmetic_and_ordering() {
        let a = ExactRat::parse_exact("961/1089").unwrap();
        let b = ExactRat::parse_exact("128/1089").unwrap();
        assert_eq!(a.add(&b), ExactRat::one());
        assert_eq!(
            ExactRat::parse_exact("-3/4").unwrap().to_decimal_approx(4),
            "-0.75"
        );
        assert!(ExactRat::parse_exact("-1/2").unwrap() < ExactRat::parse_exact("-1/3").unwrap());
        assert!(ExactRat::parse_exact("1/3").unwrap() < ExactRat::parse_exact("1/2").unwrap());
    }

    #[test]
    fn exact_uint_multi_limb_mul_div_gcd_and_shift() {
        // Exercise > 2^128 multi-limb mul, bitwise div_rem, and Euclidean gcd
        let a = ExactUint::from_decimal_str("340282366920938463463374607431768211457").unwrap(); // 2^128 + 1
        let b = ExactUint::from_decimal_str("18446744073709551617").unwrap(); // 2^64 + 1
        let prod = a.mul(&b);
        let (q, r) = prod.div_rem(&b);
        assert_eq!(q, a);
        assert!(r.is_zero());

        let factor = ExactUint::from_decimal_str("1000000000000000000000003").unwrap();
        let x = factor.mul(&ExactUint::from_u64(17));
        let y = factor.mul(&ExactUint::from_u64(23));
        assert_eq!(ExactUint::gcd(x, y), factor);

        let p = ExactUint::pow2(130).mul_u32(7);
        assert_eq!(p.trailing_zeros(), 130);
        assert_eq!(p.shr(130), ExactUint::from_u64(7));
    }

    #[test]
    fn exact_binomial_tail_matches_known_values_and_scales_to_max() {
        assert_eq!(exact_binomial_upper_tail(0, 0).unwrap(), ExactRat::one());
        assert_eq!(
            exact_binomial_upper_tail(1, 1).unwrap(),
            ExactRat::parse_exact("1/2").unwrap()
        );
        assert_eq!(
            exact_binomial_upper_tail(5, 5).unwrap(),
            ExactRat::parse_exact("1/32").unwrap()
        );
        // C(10,8)+C(10,9)+C(10,10) = 45 + 10 + 1 = 56; 56/1024 = 7/128
        assert_eq!(
            exact_binomial_upper_tail(8, 10).unwrap(),
            ExactRat::parse_exact("7/128").unwrap()
        );
        // C(10,9)+C(10,10) = 11/1024
        assert_eq!(
            exact_binomial_upper_tail(9, 10).unwrap(),
            ExactRat::parse_exact("11/1024").unwrap()
        );
        // Multi-limb exact binomial at n=100 (> 2^64) and n=4096 (MAX_BINOMIAL_TRIALS)
        let p_100 = exact_binomial_upper_tail(60, 100).unwrap();
        assert_eq!(p_100.to_decimal_approx(6), "0.028444");
        let p_half_4096 = exact_binomial_upper_tail(2049, 4096).unwrap();
        assert!(p_half_4096 < ExactRat::parse_exact("1/2").unwrap());
        // Exceeding MAX_BINOMIAL_TRIALS fails closed
        assert!(exact_binomial_upper_tail(1, MAX_BINOMIAL_TRIALS + 1).is_err());
    }
}
