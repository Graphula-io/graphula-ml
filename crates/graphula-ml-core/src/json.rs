//! Zero-dependency canonical JSON parser, validator, and exact-scalar serializer.
//! Rejects raw IEEE-754 floating-point literals where exact rational/decimal strings
//! or integers are required so threshold drift cannot enter compiled `graphula/v1` graphs.

use std::collections::BTreeMap;
use std::fmt;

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

/// Validates exact rational/decimal/integer string form (`[-+]?[0-9]+(/[0-9]+)?` or `[-+]?[0-9]+(\.[0-9]+)?`).
/// Rejects zero denominators, empty strings, and scientific notation.
pub fn validate_exact_scalar(raw: &str) -> Result<(), JsonError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(JsonError("empty scalar string".to_string()));
    }
    if let Some((num_s, den_s)) = s.split_once('/') {
        let num_t = num_s.trim();
        let den_t = den_s.trim();
        if num_t.is_empty() || den_t.is_empty() {
            return Err(JsonError(format!("invalid rational '{}'", raw)));
        }
        num_t
            .parse::<i128>()
            .map_err(|_| JsonError(format!("invalid rational numerator in '{}'", raw)))?;
        let den = den_t
            .parse::<i128>()
            .map_err(|_| JsonError(format!("invalid rational denominator in '{}'", raw)))?;
        if den <= 0 {
            return Err(JsonError(format!(
                "rational denominator must be > 0 in '{}'",
                raw
            )));
        }
        return Ok(());
    }
    let body = s
        .strip_prefix('-')
        .or_else(|| s.strip_prefix('+'))
        .unwrap_or(s);
    if let Some((whole, frac)) = body.split_once('.') {
        if whole.is_empty()
            || frac.is_empty()
            || !whole.chars().all(|c| c.is_ascii_digit())
            || !frac.chars().all(|c| c.is_ascii_digit())
        {
            return Err(JsonError(format!("invalid exact decimal '{}'", raw)));
        }
        return Ok(());
    }
    if body.is_empty() || !body.chars().all(|c| c.is_ascii_digit()) {
        return Err(JsonError(format!("invalid exact integer '{}'", raw)));
    }
    Ok(())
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
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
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

    fn parse_value(&mut self) -> Result<JsonValue, JsonError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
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
                        if self.pos + 4 > self.bytes.len() {
                            return Err(JsonError("incomplete \\u escape".to_string()));
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|_| JsonError("invalid utf8 in \\u".to_string()))?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| JsonError(format!("invalid \\u{}", hex)))?;
                        self.pos += 4;
                        let ch = char::from_u32(code)
                            .ok_or_else(|| JsonError("invalid unicode scalar".to_string()))?;
                        out.push(ch);
                    }
                    _ => return Err(JsonError(format!("invalid escape \\{}", esc as char))),
                }
            } else {
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| JsonError("invalid UTF-8 in JSON string".to_string()))?;
                let ch = rest.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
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
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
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
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| JsonError("invalid utf8 in number".to_string()))?;
        if is_float {
            Ok(JsonValue::RawFloat(slice.to_string()))
        } else {
            let n = slice
                .parse::<i128>()
                .map_err(|_| JsonError(format!("integer overflow: '{}'", slice)))?;
            Ok(JsonValue::Int(n))
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, JsonError> {
        self.pos += 1;
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_value()?);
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

    fn parse_object(&mut self) -> Result<JsonValue, JsonError> {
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
            let v = self.parse_value()?;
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
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(JsonError(format!(
            "trailing characters after JSON at byte {}",
            p.pos
        )));
    }
    Ok(val)
}
