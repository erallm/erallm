//! Shared speculative decoding environment configuration, width policy, cost CSV parser,
//! and input validation helpers (`#![forbid(unsafe_code)]`).

use std::env;
use std::path::PathBuf;

use crate::error::{Result, RuntimeError};
use crate::speculative::DinkelbachDepthSelector;

/// Default prefix-cache host-RAM cap (`1024 MiB`).
pub const DEFAULT_PREFIX_CACHE_MIB: usize = 1024;
/// Default minimum prompt length eligible for prefix snapshots (`64` tokens).
pub const DEFAULT_MIN_PREFIX_LEN: usize = 64;
/// Default Qwen BPE newline token IDs (`\n`, `\n\n`, `.\n\n`, `.\n`, `;\n`) for `crosses_line`.
pub const QWEN_NEWLINE_TOKENS: [u32; 5] = [198, 271, 382, 624, 1339];

/// Fixed or adaptive speculative verify width policy (`1..=6` or `Auto`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecWidthPolicy {
    /// Adaptive `SpecCostGate` + `RoundCostTable` + `DinkelbachDepthSelector` over `1..=6`.
    Auto,
    /// Fixed verify width (`1` disables speculative decoding cleanly; `2..=6` caps at `w`).
    Fixed(usize),
}

/// Environment variable names and defaults for one hardware adapter (`Metal` or `CUDA`).
#[derive(Clone, Copy, Debug)]
pub struct SpecEnvNames {
    /// Env var selecting the verify-width policy.
    pub spec_m: &'static str,
    /// Deprecated alias env var for `spec_m`.
    pub spec_m_legacy: Option<&'static str>,
    /// Reject unsupported fixed widths instead of clamping.
    pub strict_width: bool,
    /// Trim whitespace in env values before parsing.
    pub trim_values: bool,
    /// Env var enabling speculative sampling at `temperature > 0`.
    pub spec_sampling: &'static str,
    /// Env var enabling prompt-lookup drafting.
    pub pld: &'static str,
    /// Env var enabling SOTA prompt-lookup guards.
    pub pld_sota: Option<&'static str>,
    /// Default for SOTA prompt-lookup guards when unset.
    pub default_pld_sota: bool,
    /// Reject malformed SOTA prompt-lookup values instead of defaulting.
    pub strict_pld_sota: bool,
    /// Try prompt lookup before the MTP head when SOTA guards are on.
    pub pld_first_when_sota: bool,
    /// Env var enabling the speculative cost gate.
    pub spec_gate: Option<&'static str>,
    /// Env var enabling the prefix cache.
    pub prefix_cache: &'static str,
    /// Env var bounding prefix cache size in MiB.
    pub prefix_cache_mib: &'static str,
    /// Env var capping the context length that still runs MTP drafts.
    pub max_mtp_ctx: Option<&'static str>,
    /// Env var naming the persisted `RoundCostTable` JSON path.
    pub round_cost_path: Option<&'static str>,
}

/// Canonical environment variable descriptors for `erallm-metal`.
pub const METAL_SPEC_ENV_NAMES: SpecEnvNames = SpecEnvNames {
    spec_m: "ERALLM_METAL_SPEC_M",
    spec_m_legacy: Some("Q38_MTP_M"),
    strict_width: true,
    trim_values: true,
    spec_sampling: "ERALLM_METAL_SPEC_SAMPLING",
    pld: "ERALLM_METAL_PLD",
    pld_sota: Some("ERALLM_METAL_PLD_SOTA"),
    default_pld_sota: false,
    strict_pld_sota: true,
    pld_first_when_sota: true,
    spec_gate: Some("ERALLM_METAL_SPEC_GATE"),
    prefix_cache: "ERALLM_METAL_PREFIX_CACHE",
    prefix_cache_mib: "ERALLM_METAL_PREFIX_CACHE_MIB",
    max_mtp_ctx: None,
    round_cost_path: None,
};

/// Canonical environment variable descriptors for `erallm-cuda`.
pub const CUDA_SPEC_ENV_NAMES: SpecEnvNames = SpecEnvNames {
    spec_m: "ERALLM_CUDA_SPEC_M",
    spec_m_legacy: None,
    strict_width: false,
    trim_values: false,
    spec_sampling: "ERALLM_CUDA_SPEC_SAMPLING",
    pld: "ERALLM_CUDA_PLD",
    pld_sota: Some("ERALLM_CUDA_PLD_SOTA"),
    default_pld_sota: true,
    strict_pld_sota: false,
    pld_first_when_sota: false,
    spec_gate: None,
    prefix_cache: "ERALLM_CUDA_PREFIX_CACHE",
    prefix_cache_mib: "ERALLM_CUDA_PREFIX_CACHE_MIB",
    max_mtp_ctx: Some("ERALLM_CUDA_MAX_MTP_CTX"),
    round_cost_path: Some("ERALLM_CUDA_ROUND_COST_PATH"),
};

/// Shared runtime knobs for speculative verify, SOTA PLD, online `RoundCostTable`, and prefix cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecEnvConfig {
    /// Verify-width policy.
    pub width_policy: SpecWidthPolicy,
    /// Enable speculative sampling at `temperature > 0`.
    pub enable_spec_sampling: bool,
    /// Enable prompt-lookup drafting.
    pub enable_pld: bool,
    /// Enable SOTA prompt-lookup guards.
    pub enable_pld_sota: bool,
    /// Try prompt lookup before the MTP head.
    pub enable_pld_first: bool,
    /// Enable the speculative cost gate.
    pub enable_gate: bool,
    /// Enable the prefix cache.
    pub enable_prefix_cache: bool,
    /// Prefix cache byte budget.
    pub prefix_cache_max_bytes: usize,
    /// Minimum prompt length eligible for prefix caching.
    pub min_prefix_len: usize,
    /// Context length above which MTP drafting is disabled.
    pub max_mtp_ctx: Option<usize>,
    /// Persisted `RoundCostTable` JSON path.
    pub round_cost_path: Option<PathBuf>,
}

impl SpecEnvConfig {
    /// Parse environment knobs for `names` from `std::env::var`.
    pub fn from_env(names: &SpecEnvNames) -> Result<Self> {
        if names.strict_pld_sota {
            if let Some(k) = names.pld_sota {
                if let Err(env::VarError::NotUnicode(_)) = env::var(k) {
                    return Err(RuntimeError::Config(format!(
                        "invalid {k}: non-UTF-8 value (expected unset, empty, '0', or '1')"
                    )));
                }
            }
        }
        Self::from_lookup(names, |k| env::var(k).ok())
    }

    /// Parse environment knobs from an injectable lookup closure (0-GPU deterministic testing).
    pub fn from_lookup<F>(names: &SpecEnvNames, get: F) -> Result<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        let trim = names.trim_values;
        let width_policy = parse_width_policy(
            names,
            get(names.spec_m).as_deref(),
            names.spec_m_legacy.and_then(&get).as_deref(),
        )?;
        let enable_spec_sampling = parse_bool(get(names.spec_sampling).as_deref(), true, trim);
        let enable_pld = parse_bool(get(names.pld).as_deref(), true, trim);
        let enable_pld_sota = match names.pld_sota {
            Some(k) if names.strict_pld_sota => parse_strict_toggle(k, get(k).as_deref())?,
            Some(k) => parse_bool(get(k).as_deref(), names.default_pld_sota, trim),
            None => names.default_pld_sota,
        };
        let enable_pld_first = enable_pld_sota && names.pld_first_when_sota;
        let enable_gate = names
            .spec_gate
            .is_none_or(|k| parse_bool(get(k).as_deref(), true, trim));
        let enable_prefix_cache = parse_bool(get(names.prefix_cache).as_deref(), true, trim);
        let cache_mib = get(names.prefix_cache_mib)
            .and_then(|s| parse_usize(&s, trim))
            .unwrap_or(DEFAULT_PREFIX_CACHE_MIB);
        let max_mtp_ctx = names
            .max_mtp_ctx
            .and_then(&get)
            .and_then(|s| parse_usize(&s, trim))
            .filter(|&v| v > 0);
        let round_cost_path = names
            .round_cost_path
            .and_then(&get)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Ok(Self {
            width_policy,
            enable_spec_sampling,
            enable_pld,
            enable_pld_sota,
            enable_pld_first,
            enable_gate,
            enable_prefix_cache,
            prefix_cache_max_bytes: cache_mib.saturating_mul(1024 * 1024),
            min_prefix_len: DEFAULT_MIN_PREFIX_LEN,
            max_mtp_ctx,
            round_cost_path,
        })
    }

    /// True iff prefix caching is enabled and has a non-zero byte cap.
    pub fn prefix_cache_enabled(&self) -> bool {
        self.enable_prefix_cache && self.prefix_cache_max_bytes > 0
    }
}

fn parse_usize(raw: &str, trim: bool) -> Option<usize> {
    let s = if trim { raw.trim() } else { raw };
    s.parse::<usize>().ok()
}

fn parse_width_value(
    var_name: &str,
    raw: &str,
    strict: bool,
    trim: bool,
) -> Result<SpecWidthPolicy> {
    if !strict {
        return Ok(match raw {
            "1" => SpecWidthPolicy::Fixed(1),
            "2" => SpecWidthPolicy::Fixed(2),
            "3" => SpecWidthPolicy::Fixed(3),
            "4" => SpecWidthPolicy::Fixed(4),
            "5" => SpecWidthPolicy::Fixed(5),
            "6" => SpecWidthPolicy::Fixed(6),
            _ => SpecWidthPolicy::Auto,
        });
    }
    let val = if trim { raw.trim() } else { raw };
    if val.eq_ignore_ascii_case("auto") {
        return Ok(SpecWidthPolicy::Auto);
    }
    match val.parse::<usize>() {
        Ok(v) if (1..=6).contains(&v) => Ok(SpecWidthPolicy::Fixed(v)),
        _ => Err(RuntimeError::Config(format!(
            "invalid {var_name}='{val}': expected 'auto' or integer in 1..=6"
        ))),
    }
}

fn parse_width_policy(
    names: &SpecEnvNames,
    primary: Option<&str>,
    legacy: Option<&str>,
) -> Result<SpecWidthPolicy> {
    // Explicitly present blank values ("", "   ") error under strict_width instead of falling back.
    if let Some(raw) = primary {
        return parse_width_value(names.spec_m, raw, names.strict_width, names.trim_values);
    }
    if let (Some(leg_name), Some(raw)) = (names.spec_m_legacy, legacy) {
        return parse_width_value(leg_name, raw, names.strict_width, names.trim_values);
    }
    Ok(SpecWidthPolicy::Auto)
}

fn parse_strict_toggle(var_name: &str, raw: Option<&str>) -> Result<bool> {
    match raw {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(RuntimeError::Config(format!(
            "invalid {var_name}={other:?} (expected unset, empty, '0', or '1')"
        ))),
    }
}

fn parse_bool(raw: Option<&str>, default_val: bool, trim: bool) -> bool {
    let normalized = if trim { raw.map(str::trim) } else { raw };
    match normalized {
        Some("0" | "false" | "FALSE" | "off" | "OFF") => false,
        Some("1" | "true" | "TRUE" | "on" | "ON") => true,
        _ => default_val,
    }
}

/// Parse a 6-element CSV step-cost table (`w = 1..=6`, ms) into a [`DinkelbachDepthSelector`].
pub fn dinkelbach_from_csv(
    csv: &str,
    fallback_costs: [f64; 6],
    pld_q: f64,
) -> DinkelbachDepthSelector {
    let parsed: Vec<f64> = csv
        .split(',')
        .filter_map(|part| part.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    let step_costs = if parsed.len() == 6 {
        [
            parsed[0], parsed[1], parsed[2], parsed[3], parsed[4], parsed[5],
        ]
    } else {
        fallback_costs
    };
    DinkelbachDepthSelector {
        step_costs,
        confidence_alpha: 1.0,
        pld_q,
    }
}

/// Validate `(temperature, top_p)` before any speculative rejection sampling step.
pub fn validate_sampling_params(temperature: f32, top_p: f32) -> Result<()> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(RuntimeError::InvalidInput(format!(
            "temperature must be finite and >= 0.0, got {temperature}"
        )));
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(RuntimeError::InvalidInput(format!(
            "top_p must be finite in (0.0, 1.0], got {top_p}"
        )));
    }
    Ok(())
}

/// Validate a single token ID against `vocab_size`.
pub fn validate_token_id(token: u32, vocab_size: usize, ctx: &str) -> Result<()> {
    if (token as usize) >= vocab_size {
        return Err(RuntimeError::InvalidInput(format!(
            "{ctx}: token id {token} out of range for vocab_size {vocab_size}"
        )));
    }
    Ok(())
}

/// Validate every token ID in `tokens` against `vocab_size`.
pub fn validate_token_ids(tokens: &[u32], vocab_size: usize, ctx: &str) -> Result<()> {
    for (idx, &tok) in tokens.iter().enumerate() {
        if (tok as usize) >= vocab_size {
            return Err(RuntimeError::InvalidInput(format!(
                "{ctx}: token[{idx}]={tok} out of range for vocab_size {vocab_size}"
            )));
        }
    }
    Ok(())
}
