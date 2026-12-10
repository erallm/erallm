//! Strict RFC 8259 JSON parser for [`super::round_cost::RoundCostTable`].

use serde::Deserialize;

pub(super) type ParsedCell = (usize, usize, f64, f64, u32);

const JSON_SCHEMA_VERSION: u32 = 1;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRoundCostPayload {
    version: u32,
    prior: [f64; 6],
    cells: Vec<ParsedCell>,
}

pub(super) fn parse_json_payload(text: &str) -> Option<([f64; 6], Vec<ParsedCell>)> {
    let raw: RawRoundCostPayload = serde_json::from_str(text).ok()?;
    if raw.version != JSON_SCHEMA_VERSION {
        return None;
    }
    if !raw.prior.iter().all(|v| v.is_finite() && *v > 0.0) {
        return None;
    }
    if !raw
        .cells
        .iter()
        .all(|&(_, _, ms, tok, _)| ms.is_finite() && tok.is_finite())
    {
        return None;
    }
    Some((raw.prior, raw.cells))
}
