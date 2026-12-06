//! Zero-dependency canonical JSON parser, validator, and exact-scalar serializer.
//! Rejects raw IEEE-754 floating-point literals where exact rational/decimal strings
//! or integers are required so threshold drift cannot enter compiled `graphula/v1` graphs.
//! Enforces bounded recursion (`MAX_JSON_DEPTH = 128`) and linear-time UTF-8 string parsing.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;

pub const MAX_JSON_DEPTH: usize = 128;
pub const MAX_FRAC_DIGITS: usize = 38;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError(pub String);

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for JsonError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i128),
    RawFloat(String),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_obj(&self) -> Result<&BTreeMap<String, JsonValue>, JsonError> {
        match self {
            JsonValue::Object(m) => Ok(m),
            _ => Err(JsonError("expected JSON object".to_string())),
        }
    }

    pub fn as_arr(&self) -> Result<&Vec<JsonValue>, JsonError> {
        match self {
            JsonValue::Array(a) => Ok(a),
            _ => Err(JsonError("expected JSON array".to_string())),
        }
    }

    pub fn as_str(&self) -> Result<&str, JsonError> {
        match self {
            JsonValue::Str(s) => Ok(s.as_str()),
            _ => Err(JsonError("expected JSON string".to_string())),
        }
    }

    pub fn as_bool(&self) -> Result<bool, JsonError> {
        match self {
            JsonValue::Bool(b) => Ok(*b),
            _ => Err(JsonError("expected JSON boolean".to_string())),
        }
    }

    pub fn as_i128(&self) -> Result<i128, JsonError> {
        match self {
            JsonValue::Int(n) => Ok(*n),
            JsonValue::RawFloat(s) => Err(JsonError(format!(
                "raw IEEE-754 float '{}' rejected; use an integer",
                s
            ))),
            _ => Err(JsonError("expected integer".to_string())),
        }
    }

    /// Parses an exact rational scalar representation (`"3/4"`, `"-12.5"`, `"100"`, or integer).
    /// Fails closed on raw JSON floats (`1.5`, `1e-3`) so IEEE-754 rounding cannot enter graphs.
    pub fn as_exact_scalar_str(&self) -> Result<String, JsonError> {
        match self {
            JsonValue::Int(n) => Ok(n.to_string()),
            JsonValue::Str(s) => {
                validate_exact_scalar(s)?;
                Ok(s.trim().to_string())
            }
            JsonValue::RawFloat(s) => Err(JsonError(format!(
                "raw IEEE-754 float '{}' rejected; encode exact numbers as strings (e.g. \"{}\") or integer ratios (e.g. \"3/4\")",
                s, s
            ))),
            _ => Err(JsonError(
                "expected exact scalar string or integer".to_string(),
            )),
        }
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Int(n) => out.push_str(&n.to_string()),
            JsonValue::RawFloat(s) => out.push_str(s),
            JsonValue::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => {
                            out.push_str(&format!("\\u{:04x}", c as u32));
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            JsonValue::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    JsonValue::Str(k.clone()).write_json(out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// Parses an exact scalar string into a reduced `(numerator, denominator)` pair over checked `i128`.
/// Matches `[-+]?[0-9]+(/[1-9][0-9]*)?` or `[-+]?[0-9]+(\.[0-9]+)?` with zero internal spaces.
pub fn parse_exact_rational(raw: &str) -> Result<(i128, i128), JsonError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(JsonError("empty scalar string".to_string()));
    }
    if let Some((num_s, den_s)) = s.split_once('/') {
        let num_body = num_s
            .strip_prefix('-')
            .or_else(|| num_s.strip_prefix('+'))
            .unwrap_or(num_s);
        if num_body.is_empty()
            || !num_body.chars().all(|c| c.is_ascii_digit())
            || den_s.is_empty()
            || !den_s.chars().all(|c| c.is_ascii_digit())
        {
            return Err(JsonError(format!("invalid rational '{}'", raw)));
        }
        let num = num_s
            .parse::<i128>()
            .map_err(|_| JsonError(format!("rational numerator overflow in '{}'", raw)))?;
        let den = den_s
            .parse::<i128>()
            .map_err(|_| JsonError(format!("rational denominator overflow in '{}'", raw)))?;
        if den <= 0 {
            return Err(JsonError(format!(
                "rational denominator must be > 0 in '{}'",
                raw
            )));
        }
        return reduce_i128(num, den);
    }

    let (neg, body) = if let Some(b) = s.strip_prefix('-') {
        (true, b)
    } else if let Some(b) = s.strip_prefix('+') {
        (false, b)
    } else {
        (false, s)
    };

    if let Some((whole, frac)) = body.split_once('.') {
        if whole.is_empty()
            || frac.is_empty()
            || !whole.chars().all(|c| c.is_ascii_digit())
            || !frac.chars().all(|c| c.is_ascii_digit())
        {
            return Err(JsonError(format!("invalid exact decimal '{}'", raw)));
        }
        let trimmed_frac = frac.trim_end_matches('0');
        if trimmed_frac.len() > MAX_FRAC_DIGITS {
            return Err(JsonError(format!(
                "exact decimal '{}' exceeds {} fractional digits",
                raw, MAX_FRAC_DIGITS
            )));
        }
        let mut den: i128 = 1;
        for _ in 0..trimmed_frac.len() {
            den = den
                .checked_mul(10)
                .ok_or_else(|| JsonError(format!("decimal scale overflow in '{}'", raw)))?;
        }
        let combined = format!("{}{}", whole, trimmed_frac);
        let signed = if neg {
            format!("-{}", combined)
        } else {
            combined
        };
        let num = signed
            .parse::<i128>()
            .map_err(|_| JsonError(format!("exact decimal overflow in '{}'", raw)))?;
        return reduce_i128(num, den);
    }

    if body.is_empty() || !body.chars().all(|c| c.is_ascii_digit()) {
        return Err(JsonError(format!("invalid exact integer '{}'", raw)));
    }
    let num = s
        .parse::<i128>()
        .map_err(|_| JsonError(format!("exact integer overflow in '{}'", raw)))?;
    reduce_i128(num, 1)
}

fn reduce_i128(num: i128, den: i128) -> Result<(i128, i128), JsonError> {
    if num == i128::MIN {
        return Err(JsonError(
            "scalar magnitude overflows signed i128".to_string(),
        ));
    }
    let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs()) as i128;
    Ok((num / g, den / g))
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    if a == 0 {
        1
    } else {
        a
    }
}

/// Validates exact rational/decimal/integer string form and checked `i128` representability.
pub fn validate_exact_scalar(raw: &str) -> Result<(), JsonError> {
    let _ = parse_exact_rational(raw)?;
    Ok(())
}

/// Compares two exact scalar strings without overflow using exact cross-multiplication (or Euclid fallback).
pub fn compare_exact_scalars(a: &str, b: &str) -> Result<Ordering, JsonError> {
    let (na, da) = parse_exact_rational(a)?;
    let (nb, db) = parse_exact_rational(b)?;
    // Fast sign check
    match (na.signum(), nb.signum()) {
        (sa, sb) if sa != sb => return Ok(sa.cmp(&sb)),
        (0, 0) => return Ok(Ordering::Equal),
        _ => {}
    }
    if let (Some(lhs), Some(rhs)) = (na.checked_mul(db), nb.checked_mul(da)) {
        return Ok(lhs.cmp(&rhs));
    }
    // Overflow-safe exact comparison via continued-fraction / quotient-remainder step
    let neg = na < 0;
    let ord = cmp_pos_ratios(
        na.unsigned_abs(),
        da.unsigned_abs(),
        nb.unsigned_abs(),
        db.unsigned_abs(),
    );
    Ok(if neg { ord.reverse() } else { ord })
}

fn cmp_pos_ratios(mut n1: u128, mut d1: u128, mut n2: u128, mut d2: u128) -> Ordering {
    let mut flip = false;
    loop {
        let q1 = n1 / d1;
        let q2 = n2 / d2;
        if q1 != q2 {
            let ord = q1.cmp(&q2);
            return if flip { ord.reverse() } else { ord };
        }
        let r1 = n1 % d1;
        let r2 = n2 % d2;
        if r1 == 0 && r2 == 0 {
            return Ordering::Equal;
        }
        if r1 == 0 {
            return if flip {
                Ordering::Greater
            } else {
                Ordering::Less
            };
        }
        if r2 == 0 {
            return if flip {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        n1 = d1;
        d1 = r1;
        n2 = d2;
        d2 = r2;
        flip = !flip;
    }
}

pub fn obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    JsonValue::Object(m)
}

pub fn jstr(s: impl Into<String>) -> JsonValue {
    JsonValue::Str(s.into())
}

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            input: s,
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_JSON_DEPTH {
            return Err(JsonError(format!(
                "JSON nesting exceeds maximum depth {}",
                MAX_JSON_DEPTH
            )));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => self.parse_lit(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_lit(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.parse_lit(b"null", JsonValue::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(JsonError(format!(
                "unexpected char '{}' at byte {}",
                c as char, self.pos
            ))),
            None => Err(JsonError("unexpected end of JSON".to_string())),
        }
    }

    fn parse_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, JsonError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(JsonError(format!("invalid literal at byte {}", self.pos)))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(JsonError("incomplete \\u escape".to_string()));
        }
        let slice = &self.bytes[self.pos..self.pos + 4];
        if !slice.iter().all(|b| b.is_ascii_hexdigit()) {
            return Err(JsonError(format!(
                "invalid \\u escape at byte {}",
                self.pos
            )));
        }
        let hex =
            std::str::from_utf8(slice).map_err(|_| JsonError("invalid utf8 in \\u".to_string()))?;
        let code =
            u16::from_str_radix(hex, 16).map_err(|_| JsonError(format!("invalid \\u{}", hex)))?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        if self.peek() != Some(b'"') {
            return Err(JsonError(format!("expected '\"' at byte {}", self.pos)));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(JsonError(format!(
                    "unescaped control character 0x{:02x} at byte {}",
                    b, self.pos
                )));
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err(JsonError("unterminated escape".to_string()));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err(JsonError(
                                    "unpaired high UTF-16 surrogate".to_string(),
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(JsonError("invalid low UTF-16 surrogate".to_string()));
                            }
                            let cp =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| JsonError("invalid unicode scalar".to_string()))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(JsonError("unpaired low UTF-16 surrogate".to_string()));
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| JsonError("invalid unicode scalar".to_string()))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(JsonError(format!("invalid escape \\{}", esc as char))),
                }
            } else {
                // O(1) UTF-8 slice: `self.input` is already validated UTF-8 and `self.pos` is on a char boundary.
                let chunk_start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                out.push_str(&self.input[chunk_start..self.pos]);
            }
        }
        Err(JsonError("unterminated JSON string".to_string()))
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        let digits_start = self.pos;
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(JsonError(format!(
                        "leading zero in JSON number at byte {}",
                        start
                    )));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(JsonError(format!("invalid number at byte {}", start)));
            }
        }
        if self.pos == digits_start {
            return Err(JsonError(format!("invalid number at byte {}", start)));
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(JsonError(format!("invalid decimal at byte {}", start)));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(JsonError(format!("invalid exponent at byte {}", start)));
            }
        }
        let slice = &self.input[start..self.pos];
        if is_float {
            Ok(JsonValue::RawFloat(slice.to_string()))
        } else {
            let n = slice
                .parse::<i128>()
                .map_err(|_| JsonError(format!("integer overflow: '{}'", slice)))?;
            Ok(JsonValue::Int(n))
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1;
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => {
                    return Err(JsonError(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(JsonError(format!("expected ':' at byte {}", self.pos)));
            }
            self.pos += 1;
            let v = self.parse_value(depth)?;
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(JsonError(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }
}

pub fn parse_json(s: &str) -> Result<JsonValue, JsonError> {
    let mut p = Parser::new(s);
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(JsonError(format!(
            "trailing characters after JSON at byte {}",
            p.pos
        )));
    }
    Ok(val)
}
