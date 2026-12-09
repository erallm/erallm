//! Zero-dependency strict RFC 8259 JSON parser for [`super::round_cost::RoundCostTable`].

pub(super) type ParsedCell = (usize, usize, f64, f64, u32);

const JSON_SCHEMA_VERSION: u32 = 1;

fn skip_ws(s: &str) -> &str {
    s.trim_start_matches([' ', '\t', '\r', '\n'])
}

fn parse_hex4(s: &str) -> Option<(u16, &str)> {
    let hex = s.get(..4)?;
    hex.bytes()
        .all(|b| b.is_ascii_hexdigit())
        .then(|| u16::from_str_radix(hex, 16).ok())
        .flatten()
        .map(|v| (v, &s[4..]))
}

fn take_json_str(s: &str) -> Option<(String, &str)> {
    let mut rest = skip_ws(s).strip_prefix('"')?;
    let mut out = String::new();
    while let Some(ch) = rest.chars().next() {
        rest = &rest[ch.len_utf8()..];
        match ch {
            '"' => return Some((out, rest)),
            c if (c as u32) < 0x20 => return None,
            '\\' => {
                let esc = rest.chars().next()?;
                rest = &rest[esc.len_utf8()..];
                match esc {
                    '"' | '\\' | '/' => out.push(esc),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let (hi, r1) = parse_hex4(rest)?;
                        rest = r1;
                        if (0xD800..=0xDBFF).contains(&hi) {
                            let (lo, r2) = parse_hex4(rest.strip_prefix("\\u")?)?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return None;
                            }
                            rest = r2;
                            let cp =
                                0x10000 + (u32::from(hi - 0xD800) << 10) + u32::from(lo - 0xDC00);
                            out.push(char::from_u32(cp)?);
                        } else if (0xDC00..=0xDFFF).contains(&hi) {
                            return None;
                        } else {
                            out.push(char::from_u32(u32::from(hi))?);
                        }
                    }
                    _ => return None,
                }
            }
            _ => out.push(ch),
        }
    }
    None
}

fn take_json_num(s: &str, allow_float: bool) -> Option<(&str, &str)> {
    let s = skip_ws(s);
    let b = s.as_bytes();
    let mut i = 0usize;
    if b.get(i) == Some(&b'-') {
        if !allow_float {
            return None;
        }
        i += 1;
    }
    match b.get(i).copied()? {
        b'0' => {
            i += 1;
            if b.get(i).is_some_and(u8::is_ascii_digit) {
                return None;
            }
        }
        b'1'..=b'9' => {
            while b.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
        }
        _ => return None,
    }
    if b.get(i) == Some(&b'.') {
        if !allow_float {
            return None;
        }
        i += 1;
        let frac0 = i;
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if i == frac0 {
            return None;
        }
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        if !allow_float {
            return None;
        }
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let exp0 = i;
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if i == exp0 {
            return None;
        }
    }
    Some((&s[..i], &s[i..]))
}

fn take_uint<T: std::str::FromStr>(s: &str) -> Option<(T, &str)> {
    let (tok, rest) = take_json_num(s, false)?;
    Some((tok.parse().ok()?, rest))
}

fn take_f64(s: &str) -> Option<(f64, &str)> {
    let (tok, rest) = take_json_num(s, true)?;
    let val: f64 = tok.parse().ok()?;
    val.is_finite().then_some((val, rest))
}

fn take_f64_6(s: &str) -> Option<([f64; 6], &str)> {
    let (mut s, mut out) = (skip_ws(s.strip_prefix('[')?), [0.0; 6]);
    for (i, slot) in out.iter_mut().enumerate() {
        if i > 0 {
            s = skip_ws(s).strip_prefix(',')?;
        }
        (*slot, s) = take_f64(s)?;
    }
    Some((out, skip_ws(s).strip_prefix(']')?))
}

fn take_cells(s: &str) -> Option<(Vec<ParsedCell>, &str)> {
    let (mut s, mut out) = (skip_ws(s.strip_prefix('[')?), Vec::new());
    if let Some(rest) = s.strip_prefix(']') {
        return Some((out, rest));
    }
    loop {
        let (w, r) = take_uint::<usize>(skip_ws(s).strip_prefix('[')?)?;
        let (b, r) = take_uint::<usize>(skip_ws(r).strip_prefix(',')?)?;
        let (ms, r) = take_f64(skip_ws(r).strip_prefix(',')?)?;
        let (tok, r) = take_f64(skip_ws(r).strip_prefix(',')?)?;
        let (n, r) = take_uint::<u32>(skip_ws(r).strip_prefix(',')?)?;
        s = skip_ws(skip_ws(r).strip_prefix(']')?);
        out.push((w, b, ms, tok, n));
        match s.strip_prefix(',') {
            Some(rest) => s = skip_ws(rest),
            None => return Some((out, s.strip_prefix(']')?)),
        }
    }
}

pub(super) fn parse_json_payload(text: &str) -> Option<([f64; 6], Vec<ParsedCell>)> {
    let mut s = skip_ws(skip_ws(text).strip_prefix('{')?);
    let (mut ver, mut prior, mut cells, mut has_cells) = (None, None, Vec::new(), false);
    if !s.starts_with('}') {
        loop {
            let (key, r0) = take_json_str(s)?;
            let rest = skip_ws(skip_ws(r0).strip_prefix(':')?);
            match key.as_str() {
                "version" if ver.is_none() => {
                    let (v, r) = take_uint::<u32>(rest)?;
                    (ver, s) = (Some(v), r);
                }
                "prior" if prior.is_none() => {
                    let (a, r) = take_f64_6(rest)?;
                    (prior, s) = (Some(a), r);
                }
                "cells" if !has_cells => {
                    let (c, r) = take_cells(rest)?;
                    (cells, has_cells, s) = (c, true, r);
                }
                _ => return None,
            }
            s = skip_ws(s);
            if let Some(r) = s.strip_prefix(',') {
                s = skip_ws(r);
            } else {
                break;
            }
        }
    }
    let rest = skip_ws(s.strip_prefix('}')?);
    let ok = rest.is_empty() && ver == Some(JSON_SCHEMA_VERSION) && has_cells;
    let arr = ok.then_some(prior?)?;
    arr.iter()
        .all(|v| v.is_finite() && *v > 0.0)
        .then_some((arr, cells))
}
