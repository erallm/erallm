//! Shared host option parsing, depth-ramp expansion, store-gate presence checks, telemetry
//! formatting, and `f32` reference math for opt-in calibrated probit MoE routing.
//!
//! Used by both `erallm-cuda` and `erallm-metal` (default OFF). `BackendLoadSpec::extra` keys
//! [`EXTRA_KEYS`] override `ERALLM_PROBIT_*` environment variables all-or-nothing per call
//! (never cached). Backend-local capability limits, weight rounding contracts, and device
//! writers remain in their respective backend crates.

use std::collections::BTreeMap;

/// `extra` key: max `sigma` of the linear depth ramp.
pub const KEY_SIGMA: &str = "probit_sigma";
/// `extra` key: comma-separated per-layer `sigma_l`.
pub const KEY_SIGMAS: &str = "probit_sigmas";
/// `extra` key: soft-boundary half-width `tau` (units of `sigma_l`).
pub const KEY_TAU: &str = "probit_tau";
/// `extra` key: blending mode (`"ref"` default or `"cheap"` single-denominator split).
pub const KEY_MODE: &str = "probit_mode";
/// `extra` key: optional `C^1` cubic Hermite cutoff taper lower bound `tau_0 in [0, tau)`.
pub const KEY_TAPER_LO: &str = "probit_taper_lo";
/// `BackendLoadSpec::extra` keys owned by probit routing.
pub const EXTRA_KEYS: [&str; 5] = [KEY_SIGMA, KEY_SIGMAS, KEY_TAU, KEY_MODE, KEY_TAPER_LO];
/// Env fallback of [`KEY_SIGMA`].
pub const ENV_SIGMA: &str = "ERALLM_PROBIT_SIGMA";
/// Env fallback of [`KEY_SIGMAS`].
pub const ENV_SIGMAS: &str = "ERALLM_PROBIT_SIGMAS";
/// Env fallback of [`KEY_TAU`].
pub const ENV_TAU: &str = "ERALLM_PROBIT_TAU";
/// Env fallback of [`KEY_MODE`].
pub const ENV_MODE: &str = "ERALLM_PROBIT_MODE";
/// Env fallback of [`KEY_TAPER_LO`].
pub const ENV_TAPER_LO: &str = "ERALLM_PROBIT_TAPER_LO";
/// Env opt-in (`"1"`) to print exact native 9th-expert dispatch telemetry on reset/destroy.
pub const ENV_STATS: &str = "ERALLM_PROBIT_STATS";
/// Default soft-boundary half-width in units of `sigma_l`.
pub const DEFAULT_TAU: f32 = 1.5;
/// Base (hard) top-K supported by the probit router; runtime top-K is `BASE_TOPK + 1`.
pub const BASE_TOPK: usize = 8;
/// Default trunk decoder layer tensor prefix (`{TRUNK_LAYER_PREFIX}{l}.`).
pub const TRUNK_LAYER_PREFIX: &str = "language_model.model.layers.";
/// Default MTP layer-0 tensor prefix.
pub const MTP_LAYER_PREFIX: &str = "language_model.mtp.layers.0.";
/// Relative suffix of the MoE router weight tensor within a layer prefix.
pub const ROUTER_GATE_WEIGHT_SUFFIX: &str = "mlp.gate.weight";
/// Relative suffixes identifying STQ routed MoE gate experts (grouped `.g0` or bare) within a layer prefix.
pub const STQ_MOE_GATE_TRELLIS_SUFFIXES: [&str; 2] = [
    "mlp.switch_mlp.gate_proj.g0.trellis",
    "mlp.switch_mlp.gate_proj.trellis",
];
/// Relative suffixes within an MTP layer prefix that require the probit STQ / BF16-router gate to run.
///
/// Covers the router weight plus both bare (`.trellis`) and grouped (`.g0.trellis`) routed-expert
/// gate layouts so CUDA and Metal apply identical MTP presence detection.
pub const MTP_PRESENCE_SUFFIXES: [&str; 3] = [
    ROUTER_GATE_WEIGHT_SUFFIX,
    STQ_MOE_GATE_TRELLIS_SUFFIXES[1],
    STQ_MOE_GATE_TRELLIS_SUFFIXES[0],
];
/// Canonical Abramowitz-Stegun 7.1.26 decimal literals shared by CUDA and Metal `stq_probit_erf_pos`,
/// paired with their shortest exact `f32` values.
pub const ERF_POS_AS_LITERALS: [(&str, f32); 6] = [
    ("0.3275911f", 0.327_591_1f32),
    ("1.061405429f", 1.061_405_4f32),
    ("1.453152027f", 1.453_152_1f32),
    ("1.421413741f", 1.421_413_8f32),
    ("0.284496736f", 0.284_496_72f32),
    ("0.254829592f", 0.254_829_6f32),
];

/// In-band probit weight blending rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProbitMode {
    /// Exact normalized two-event mixture using both top-K and shifted denominators (`Z_a`, `Z_b`).
    #[default]
    Ref,
    /// Single-denominator mass-preserving split: leaves baseline top-`(K-1)` weights untouched and
    /// splits only `w_K^(0)` into `q * w_K^(0)` and `(1 - q) * w_K^(0)`.
    Cheap,
}

impl ProbitMode {
    /// Canonical lowercase option value (`"ref"` or `"cheap"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ref => "ref",
            Self::Cheap => "cheap",
        }
    }

    /// Compact integer tag for profiles and FFI flags (`0` = `Ref`, `1` = `Cheap`).
    #[inline]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Ref => 0,
            Self::Cheap => 1,
        }
    }

    /// Strictly parse `"ref"` or `"cheap"` (whitespace trimmed).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "ref" => Ok(Self::Ref),
            "cheap" => Ok(Self::Cheap),
            _ => Err(format!(
                "{KEY_MODE}: unknown mode '{}' (expected 'ref' or 'cheap')",
                raw.trim()
            )),
        }
    }
}

/// Exact native 9th-expert dispatch telemetry accumulated across routed trunk token-layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProbitDispatchStats {
    /// Number of routed trunk token-layers where slot `K` carried a live 9th expert (`w9 > 0`).
    pub extra_dispatches: u64,
    /// Total routed trunk token-layers evaluated by the probit router.
    pub total_token_layers: u64,
}

impl ProbitDispatchStats {
    /// Fraction of routed trunk token-layers that dispatched a 9th expert (`0.0` when total is 0).
    #[inline]
    pub fn extra_rate(&self) -> f64 {
        if self.total_token_layers > 0 {
            self.extra_dispatches as f64 / self.total_token_layers as f64
        } else {
            0.0
        }
    }

    /// Effective average routed experts per trunk token-layer (`BASE_TOPK + extra_rate()`).
    #[inline]
    pub fn k_eff(&self) -> f64 {
        BASE_TOPK as f64 + self.extra_rate()
    }

    /// Format a compact, machine-parseable stderr telemetry line.
    pub fn format_stderr_line(&self, backend: &str, phase: &str) -> String {
        format!(
            "erallm probit stats ({backend}/{phase}): {{\"extra_dispatches\":{},\"total_token_layers\":{},\"k_eff\":{:.6}}}",
            self.extra_dispatches,
            self.total_token_layers,
            self.k_eff()
        )
    }

    /// Populate probit mode, taper, and exact dispatch counters in `MemoryStats::metadata`.
    pub fn insert_metadata(&self, cfg: &ProbitCfg, meta: &mut BTreeMap<String, String>) {
        meta.insert("probit_mode".into(), cfg.mode.as_str().into());
        meta.insert(
            "probit_taper_lo".into(),
            cfg.taper_lo
                .map_or_else(|| "none".into(), |v| format!("{v}")),
        );
        meta.insert(
            "probit_extra_dispatches".into(),
            self.extra_dispatches.to_string(),
        );
        meta.insert(
            "probit_total_token_layers".into(),
            self.total_token_layers.to_string(),
        );
        meta.insert("probit_k_eff".into(), format!("{:.6}", self.k_eff()));
    }
}

/// Strictly parse [`ENV_STATS`] (`unset` / `""` / `"0"` => `false`, `"1"` => `true`).
pub fn parse_stats_env(raw: Option<&str>) -> Result<bool, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "{ENV_STATS} must be unset, empty, \"0\", or \"1\" (got '{other}')"
        )),
    }
}

/// Resolved per-layer probit routing (`sigmas.len() == nl`, every entry finite and `>= 0`, at least one `> 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct ProbitCfg {
    /// Soft-boundary half-width in units of `sigma_l`.
    pub tau: f32,
    /// One `sigma_l` per trunk layer.
    pub sigmas: Vec<f32>,
    /// In-band weight blending mode (`Ref` default or `Cheap` single-denominator split).
    pub mode: ProbitMode,
    /// Optional `C^1` cubic Hermite cutoff taper start `tau_0 in [0, tau)` (`None` = hard cutoff at `tau`).
    pub taper_lo: Option<f32>,
}

impl ProbitCfg {
    /// `sigma_l` of trunk layer `layer_idx`; `0` (hard top-K + sentinel) outside the trunk (e.g. the MTP layer).
    #[inline]
    pub fn sigma(&self, layer_idx: usize) -> f32 {
        self.sigmas.get(layer_idx).copied().unwrap_or(0.0)
    }

    /// Raw `f32` bits of `sigma_l` for kernel uniforms; `0` outside the trunk (e.g. the MTP layer).
    #[inline]
    pub fn sigma_bits(&self, layer_idx: usize) -> u32 {
        self.sigma(layer_idx).to_bits()
    }
}

/// How `sigma_l` was requested.
#[derive(Clone, Debug, PartialEq)]
pub enum ProbitSigma {
    /// `probit_sigma`: linear depth ramp `max * (0.25 + 0.75 * l / max(1, nl - 1))`.
    Ramp(f32),
    /// `probit_sigmas`: explicit per-layer vector (length checked against `nl` in [`ProbitRequest::resolve`]).
    PerLayer(Vec<f32>),
}

/// Validated but not yet depth-resolved opt-in request.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbitRequest {
    /// Requested `sigma_l` source.
    pub sigma: ProbitSigma,
    /// Soft-boundary half-width in units of `sigma_l`.
    pub tau: f32,
    /// In-band blending mode (`Ref` default or `Cheap` single-denominator split).
    pub mode: ProbitMode,
    /// Optional `C^1` cubic Hermite cutoff taper lower bound `tau_0 in [0, tau)`.
    pub taper_lo: Option<f32>,
}

fn parse_f32(key: &str, raw: &str) -> Result<f32, String> {
    let v: f32 = raw
        .trim()
        .parse()
        .map_err(|_| format!("{key}: '{raw}' is not a number"))?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{key}: '{raw}' is not finite"))
    }
}

impl ProbitRequest {
    /// Parse the opt-in from `extra` ([`EXTRA_KEYS`]). If `extra` holds no probit key the
    /// `ERALLM_PROBIT_*` variables are read through `env` (per call, never cached; an empty variable counts as unset).
    /// `Ok(None)` = probit off. Any malformed or inconsistent combination is an error.
    pub fn parse(
        extra: &BTreeMap<String, String>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>, String> {
        let from_extra = EXTRA_KEYS.iter().any(|k| extra.contains_key(*k));
        let get = |key: &str, var: &str| -> Option<String> {
            if from_extra {
                extra.get(key).cloned()
            } else {
                env(var).filter(|v| !v.trim().is_empty())
            }
        };
        let (sigma, sigmas, tau, mode_raw, taper_lo_raw) = (
            get(KEY_SIGMA, ENV_SIGMA),
            get(KEY_SIGMAS, ENV_SIGMAS),
            get(KEY_TAU, ENV_TAU),
            get(KEY_MODE, ENV_MODE),
            get(KEY_TAPER_LO, ENV_TAPER_LO),
        );
        let sigma = match (sigma, sigmas) {
            (None, None) => {
                for (key, val) in [
                    (KEY_TAU, &tau),
                    (KEY_MODE, &mode_raw),
                    (KEY_TAPER_LO, &taper_lo_raw),
                ] {
                    if val.is_some() {
                        return Err(format!(
                            "{key} requires {KEY_SIGMA} or {KEY_SIGMAS} (probit routing is off without a sigma)"
                        ));
                    }
                }
                return Ok(None);
            }
            (Some(_), Some(_)) => {
                return Err(format!(
                    "{KEY_SIGMA} and {KEY_SIGMAS} are mutually exclusive"
                ))
            }
            (Some(s), None) => {
                let v = parse_f32(KEY_SIGMA, &s)?;
                if v <= 0.0 {
                    return Err(format!("{KEY_SIGMA} must be > 0, got '{s}'"));
                }
                ProbitSigma::Ramp(v)
            }
            (None, Some(list)) => {
                let mut v = Vec::new();
                for item in list.split(',') {
                    let x = parse_f32(KEY_SIGMAS, item)?;
                    if x < 0.0 {
                        return Err(format!("{KEY_SIGMAS}: negative sigma '{}'", item.trim()));
                    }
                    v.push(x + 0.0); // -0.0 -> +0.0
                }
                if !v.iter().any(|x| *x > 0.0) {
                    return Err(format!("{KEY_SIGMAS} needs at least one sigma > 0"));
                }
                ProbitSigma::PerLayer(v)
            }
        };
        let tau = match tau {
            None => DEFAULT_TAU,
            Some(t) => {
                let v = parse_f32(KEY_TAU, &t)?;
                if v <= 0.0 {
                    return Err(format!("{KEY_TAU} must be > 0, got '{t}'"));
                }
                v
            }
        };
        let mode = match mode_raw {
            None => ProbitMode::Ref,
            Some(m) => ProbitMode::parse(&m)?,
        };
        let taper_lo = match taper_lo_raw {
            None => None,
            Some(tl) => {
                let v = parse_f32(KEY_TAPER_LO, &tl)?;
                if v < 0.0 {
                    return Err(format!("{KEY_TAPER_LO} must be >= 0, got '{tl}'"));
                }
                let v = v + 0.0; // -0.0 -> +0.0
                if v >= tau {
                    return Err(format!("{KEY_TAPER_LO} ({v}) must be < {KEY_TAU} ({tau})"));
                }
                Some(v)
            }
        };
        Ok(Some(Self {
            sigma,
            tau,
            mode,
            taper_lo,
        }))
    }

    /// Expand to one `sigma_l` per layer (`nl` = trunk depth).
    pub fn resolve(&self, nl: usize) -> Result<ProbitCfg, String> {
        let sigmas = match &self.sigma {
            ProbitSigma::Ramp(max) => {
                let den = nl.saturating_sub(1).max(1) as f32;
                (0..nl)
                    .map(|l| *max * (0.25 + 0.75 * (l as f32 / den)))
                    .collect()
            }
            ProbitSigma::PerLayer(v) => {
                if v.len() != nl {
                    return Err(format!(
                        "{KEY_SIGMAS} has {} entries, expected one per layer ({nl})",
                        v.len()
                    ));
                }
                v.clone()
            }
        };
        Ok(ProbitCfg {
            tau: self.tau,
            sigmas,
            mode: self.mode,
            taper_lo: self.taper_lo,
        })
    }
}

/// Returns `true` when `layer_prefix` contains STQ routed MoE gate experts (grouped `.g0` or bare).
pub fn has_stq_moe_experts(layer_prefix: &str, has_tensor: impl Fn(&str) -> bool) -> bool {
    STQ_MOE_GATE_TRELLIS_SUFFIXES
        .iter()
        .any(|suffix| has_tensor(&format!("{layer_prefix}{suffix}")))
}

/// Returns `true` when the optional MTP layer at `mtp_layer_prefix` must be checked by the probit store gate.
///
/// Triggers on the router weight (`mlp.gate.weight`) or either STQ routed-expert gate layout
/// (bare `.trellis` or grouped `.g0.trellis`), keeping grouped and bare MTP layouts consistent.
pub fn has_mtp_probit_layer(mtp_layer_prefix: &str, has_tensor: impl Fn(&str) -> bool) -> bool {
    MTP_PRESENCE_SUFFIXES
        .iter()
        .any(|suffix| has_tensor(&format!("{mtp_layer_prefix}{suffix}")))
}

/// Validate that every trunk layer `0..nl` and the optional MTP layer (when [`has_mtp_probit_layer`]
/// is `true`) have STQ routed MoE experts (grouped `.g0` or bare) and a raw `BF16` router weight.
pub fn check_stq_moe_store(
    has_tensor: impl Fn(&str) -> bool,
    tensor_dtype: impl Fn(&str) -> Option<String>,
    trunk_prefix: &str,
    mtp_layer_prefix: &str,
    nl: usize,
) -> Result<(), String> {
    let check_layer = |p: &str| -> Result<(), String> {
        if !has_stq_moe_experts(p, &has_tensor) {
            return Err(format!("probit routing: {p}mlp experts are not STQ"));
        }
        let gate = format!("{p}{ROUTER_GATE_WEIGHT_SUFFIX}");
        if tensor_dtype(&gate).as_deref() != Some("BF16") {
            return Err(format!("probit routing: {gate} is not a BF16 router"));
        }
        Ok(())
    };
    for l in 0..nl {
        check_layer(&format!("{trunk_prefix}{l}."))?;
    }
    if has_mtp_probit_layer(mtp_layer_prefix, &has_tensor) {
        check_layer(mtp_layer_prefix)?;
    }
    Ok(())
}

/// Returns `true` when router-logit gap `delta` falls strictly inside the soft-boundary probit band.
#[inline]
pub fn is_in_band(delta: f32, sigma_l: f32, tau: f32) -> bool {
    sigma_l > 0.0 && delta < tau * sigma_l
}

/// Host reference of the device `stq_probit_erf_pos` (Abramowitz-Stegun 7.1.26, `x >= 0`), same `f32` op order.
#[inline]
pub fn erf_pos_as(x: f32) -> f32 {
    let t = 1.0f32 / (1.0f32 + 0.327_591_1f32 * x);
    let poly = (((((1.061_405_4f32 * t - 1.453_152_1f32) * t) + 1.421_413_8f32) * t
        - 0.284_496_72f32)
        * t
        + 0.254_829_6f32)
        * t;
    1.0f32 - poly * (-x * x).exp()
}

/// Host reference of `probit_q`: `q = 0.5 * (1 + erf(delta / (2 * sigma_l)))` for `sigma_l > 0`, `delta >= 0`.
#[inline]
pub fn probit_q(delta: f32, sigma_l: f32) -> f32 {
    0.5f32 * (1.0f32 + erf_pos_as(delta / (2.0f32 * sigma_l)))
}

/// Host reference of `probit_q` with optional `C^1` cubic Hermite cutoff taper over `u = delta / sigma_l in (tau_0, tau)`.
///
/// For `sigma_l > 0`, `delta >= 0`, `tau > 0`, and `taper_lo` in `None` or `Some(tau_0)` with `0 <= tau_0 < tau`:
/// - `delta >= tau * sigma_l`: returns `1.0` (exact cutoff).
/// - `taper_lo = Some(tau_0)` and `u > tau_0`: `t = min(1, (u - tau_0) / (tau - tau_0))`,
///   `h = t^2 * (3 - 2*t)`, returns `min(1, q_raw + h * (1 - q_raw))`.
/// - Otherwise: returns `q_raw = probit_q(delta, sigma_l)` bit-identically.
#[inline]
pub fn probit_q_tapered(delta: f32, sigma_l: f32, tau: f32, taper_lo: Option<f32>) -> f32 {
    if delta >= tau * sigma_l {
        return 1.0f32;
    }
    let q_raw = probit_q(delta, sigma_l);
    if let Some(lo) = taper_lo {
        let u = delta / sigma_l;
        if u > lo {
            let t = ((u - lo) / (tau - lo)).min(1.0f32);
            let h = t * t * (3.0f32 - 2.0f32 * t);
            return (q_raw + h * (1.0f32 - q_raw)).min(1.0f32);
        }
    }
    q_raw
}

/// Unrounded `f32` in-band probit blend weights for `BASE_TOPK + 1` selected slots, matching the
/// shared op order of CUDA `probit::probit_write` and Metal `stq_probit_write` prior to backend rounding.
///
/// Caller guarantees [`is_in_band`] is `true` and `smk == pk[..BASE_TOPK].iter().copied().sum::<f32>()`.
pub fn blend_in_band_with_f32(
    pk: &[f32; BASE_TOPK + 1],
    smk: f32,
    delta: f32,
    sigma_l: f32,
    tau: f32,
    mode: ProbitMode,
    taper_lo: Option<f32>,
) -> [f32; BASE_TOPK + 1] {
    let k = BASE_TOPK;
    let q = probit_q_tapered(delta, sigma_l, tau, taper_lo);
    let mut out = [0.0f32; BASE_TOPK + 1];
    match mode {
        ProbitMode::Ref => {
            let sm1 = smk - pk[k - 1] + pk[k];
            let c_sh = (if smk > 0.0 { q / smk } else { 0.0 })
                + (if sm1 > 0.0 { (1.0 - q) / sm1 } else { 0.0 });
            for i in 0..(k - 1) {
                out[i] = pk[i] * c_sh;
            }
            out[k - 1] = if smk > 0.0 { q * pk[k - 1] / smk } else { 0.0 };
            out[k] = if sm1 > 0.0 {
                (1.0 - q) * pk[k] / sm1
            } else {
                0.0
            };
        }
        ProbitMode::Cheap => {
            let inv_smk = if smk > 0.0 { 1.0f32 / smk } else { 0.0f32 };
            for i in 0..(k - 1) {
                out[i] = pk[i] * inv_smk;
            }
            let wk = pk[k - 1] * inv_smk;
            out[k - 1] = q * wk;
            out[k] = (1.0f32 - q) * wk;
        }
    }
    out
}

/// Default `v0.1.5` (`ProbitMode::Ref`, hard cutoff) in-band blend weights.
pub fn blend_in_band_f32(
    pk: &[f32; BASE_TOPK + 1],
    smk: f32,
    delta: f32,
    sigma_l: f32,
) -> [f32; BASE_TOPK + 1] {
    blend_in_band_with_f32(
        pk,
        smk,
        delta,
        sigma_l,
        f32::INFINITY,
        ProbitMode::Ref,
        None,
    )
}

#[cfg(test)]
#[path = "probit_tests.rs"]
mod tests;
