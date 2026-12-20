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
/// `extra` key: blending mode (`"ref"` default, `"cheap"` single-denominator split, or `"k10"` multi-boundary `K+2`).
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
/// Base (hard) top-K supported by the probit router; runtime top-K is `BASE_TOPK + mode.extra_slots()`.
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

/// Canonical ZCA-whitened antithetic 32-point Halton normal half-table (`16 x 4` `f32`;
/// rows `16..32` are exact negations `-u[i]`), shared verbatim by Rust, CUDA, and Metal.
#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
#[rustfmt::skip]
pub const PROBIT_K10_U_QMC4_HALF: [[f32; 4]; 16] = [
    [-0.232906401f32, -0.712804854f32, -1.100437403f32, -1.278355479f32],
    [-0.748881221f32,  0.386901706f32, -0.388793945f32, -0.622937977f32],
    [ 0.581886351f32, -1.477847576f32,  0.291923821f32, -0.287849098f32],
    [-1.182724714f32, -0.261540025f32,  0.883507788f32,  0.165167317f32],
    [ 0.300042003f32,  0.986863375f32, -1.965705276f32,  0.598059714f32],
    [-0.476831436f32, -0.936134219f32, -0.841788888f32,  0.982689679f32],
    [ 1.138751626f32,  0.091369152f32, -0.193347573f32, -2.134204388f32],
    [-1.538500905f32,  1.271099687f32,  0.262566328f32, -0.981409311f32],
    [-0.009501562f32, -2.263042450f32,  1.063658714f32, -0.692525804f32],
    [-0.761382222f32, -0.573919296f32, -1.750908256f32, -0.323454112f32],
    [ 1.007992029f32,  0.791809142f32, -0.552478254f32,  0.335286796f32],
    [-1.099966884f32, -1.380220890f32, -0.168532684f32,  0.481663793f32],
    [ 0.665305197f32,  0.157291681f32,  0.687599778f32,  1.323871851f32],
    [-0.020299850f32,  0.992438495f32,  1.308547139f32, -1.691880226f32],
    [ 1.403579593f32, -0.789222300f32, -1.334086299f32, -1.048858166f32],
    [-2.108914614f32, -0.015090885f32, -0.773033559f32, -0.618417919f32],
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
    /// Multi-boundary Top-`(K+2)` isotropic probit routing: exact `Ref` on single-boundary,
    /// 6-pair 32-point antithetic Halton QMC on double-boundary (`runtime_topk = BASE_TOPK + 2`).
    K10,
}

impl ProbitMode {
    /// Canonical lowercase option value (`"ref"`, `"cheap"`, or `"k10"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ref => "ref",
            Self::Cheap => "cheap",
            Self::K10 => "k10",
        }
    }

    /// Compact integer tag for profiles and FFI flags (`0` = `Ref`, `1` = `Cheap`, `2` = `K10`).
    #[inline]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Ref => 0,
            Self::Cheap => 1,
            Self::K10 => 2,
        }
    }

    /// Extra routed expert slots added on top of [`BASE_TOPK`] (`1` for `Ref`/`Cheap`, `2` for `K10`).
    #[inline]
    pub const fn extra_slots(self) -> usize {
        match self {
            Self::Ref | Self::Cheap => 1,
            Self::K10 => 2,
        }
    }

    /// Strictly parse `"ref"`, `"cheap"`, or `"k10"` (whitespace trimmed).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "ref" => Ok(Self::Ref),
            "cheap" => Ok(Self::Cheap),
            "k10" => Ok(Self::K10),
            _ => Err(format!(
                "{KEY_MODE}: unknown mode '{}' (expected 'ref', 'cheap', or 'k10')",
                raw.trim()
            )),
        }
    }
}

/// Exact native extra-expert dispatch telemetry accumulated across routed trunk token-layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProbitDispatchStats {
    /// Total live extra routed expert dispatches beyond `BASE_TOPK` across trunk token-layers
    /// (`0` or `1` per token-layer in `ref`/`cheap`, `0`, `1`, or `2` per token-layer in `k10`).
    pub extra_dispatches: u64,
    /// Total routed trunk token-layers evaluated by the probit router.
    pub total_token_layers: u64,
}

impl ProbitDispatchStats {
    /// Mean live extra routed experts per trunk token-layer (`0.0` when total is 0; up to `1.0` in
    /// `ref`/`cheap` and up to `2.0` in `k10`).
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

    /// Extra routed expert slots added on top of [`BASE_TOPK`] (`1` for `Ref`/`Cheap`, `2` for `K10`).
    #[inline]
    pub const fn extra_slots(&self) -> usize {
        self.mode.extra_slots()
    }

    /// Runtime routed expert slot count (`BASE_TOPK + self.extra_slots()`).
    #[inline]
    pub const fn runtime_topk(&self) -> usize {
        BASE_TOPK + self.extra_slots()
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
        ProbitMode::Ref | ProbitMode::K10 => {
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

/// Map the top-2 indices of a 4-element boundary vector (strict `>` tie-break favoring lowest index)
/// to unordered pair index `0..6`: `(0,1)->0, (0,2)->1, (0,3)->2, (1,2)->3, (1,3)->4, (2,3)->5`.
#[inline]
fn k10_top2_pair(v: [f32; 4]) -> usize {
    let mut i1 = 0usize;
    let mut m1 = v[0];
    for (j, &vj) in v.iter().enumerate().skip(1) {
        if vj > m1 {
            m1 = vj;
            i1 = j;
        }
    }
    let mut i2 = usize::from(i1 == 0);
    let mut m2 = v[i2];
    for (j, &vj) in v.iter().enumerate() {
        if j != i1 && vj > m2 {
            m2 = vj;
            i2 = j;
        }
    }
    let (a, b) = if i1 < i2 { (i1, i2) } else { (i2, i1) };
    if a == 0 {
        b - 1
    } else if a == 1 {
        b + 1
    } else {
        5
    }
}

/// Unrounded `f32` multi-boundary Top-`(K+2)` probit blend weights for `BASE_TOPK + 2` selected slots,
/// matching the shared op order of CUDA `probit::probit_write_k10` and Metal `stq_probit_write_k10`
/// prior to backend rounding and sentinel emission.
///
/// `lg_b = [z_6, z_7, z_8, z_9]` are the router logits of selections `K-2, K-1, K, K+1`, and
/// `smk == pk[..BASE_TOPK].iter().copied().sum::<f32>()`.
pub fn blend_k10_f32(
    pk: &[f32; BASE_TOPK + 2],
    smk: f32,
    lg_b: [f32; 4],
    sigma_l: f32,
    tau: f32,
    taper_lo: Option<f32>,
) -> [f32; BASE_TOPK + 2] {
    let d9 = (lg_b[1] - lg_b[2]).max(0.0f32);
    let d10 = (lg_b[1] - lg_b[3]).max(0.0f32);
    let mut out = [0.0f32; BASE_TOPK + 2];
    if !is_in_band(d9, sigma_l, tau) {
        if smk > 0.0 {
            for k in 0..BASE_TOPK {
                out[k] = pk[k] / smk;
            }
        }
        return out;
    }
    let pk9: [f32; BASE_TOPK + 1] = std::array::from_fn(|k| pk[k]);
    if d10 >= tau * sigma_l {
        let w9 = blend_in_band_with_f32(&pk9, smk, d9, sigma_l, tau, ProbitMode::Ref, taper_lo);
        out[..BASE_TOPK + 1].copy_from_slice(&w9);
        return out;
    }
    let mut cnt = [0u32; 6];
    for u in &PROBIT_K10_U_QMC4_HALF {
        let du = [
            sigma_l * u[0],
            sigma_l * u[1],
            sigma_l * u[2],
            sigma_l * u[3],
        ];
        let vp = [
            lg_b[0] + du[0],
            lg_b[1] + du[1],
            lg_b[2] + du[2],
            lg_b[3] + du[3],
        ];
        let vm = [
            lg_b[0] - du[0],
            lg_b[1] - du[1],
            lg_b[2] - du[2],
            lg_b[3] - du[3],
        ];
        cnt[k10_top2_pair(vp)] += 1;
        cnt[k10_top2_pair(vm)] += 1;
    }
    let s_safe = pk[0] + pk[1] + pk[2] + pk[3] + pk[4] + pk[5];
    let (p0, p1, p2, p3) = (pk[6], pk[7], pk[8], pk[9]);
    let pair_c = |n: u32, pa: f32, pb: f32| -> f32 {
        let z = s_safe + pa + pb;
        if n > 0 && z > 0.0 {
            (n as f32) * (1.0f32 / 32.0f32) / z
        } else {
            0.0f32
        }
    };
    let c01 = pair_c(cnt[0], p0, p1);
    let c02 = pair_c(cnt[1], p0, p2);
    let c03 = pair_c(cnt[2], p0, p3);
    let c12 = pair_c(cnt[3], p1, p2);
    let c13 = pair_c(cnt[4], p1, p3);
    let c23 = pair_c(cnt[5], p2, p3);
    let c_safe = c01 + c02 + c03 + c12 + c13 + c23;
    let mut w_k10 = [0.0f32; BASE_TOPK + 2];
    for k in 0..(BASE_TOPK - 2) {
        w_k10[k] = pk[k] * c_safe;
    }
    w_k10[6] = p0 * (c01 + c02 + c03);
    w_k10[7] = p1 * (c01 + c12 + c13);
    w_k10[8] = p2 * (c02 + c12 + c23);
    w_k10[9] = p3 * (c03 + c13 + c23);
    if let Some(lo) = taper_lo {
        let u10 = d10 / sigma_l;
        if u10 > lo {
            let t10 = ((u10 - lo) / (tau - lo)).min(1.0f32);
            let h10 = t10 * t10 * (3.0f32 - 2.0f32 * t10);
            let w_k9 =
                blend_in_band_with_f32(&pk9, smk, d9, sigma_l, tau, ProbitMode::Ref, Some(lo));
            let one_m = 1.0f32 - h10;
            for k in 0..(BASE_TOPK + 1) {
                out[k] = one_m * w_k10[k] + h10 * w_k9[k];
            }
            out[BASE_TOPK + 1] = one_m * w_k10[BASE_TOPK + 1];
            return out;
        }
    }
    w_k10
}

#[cfg(test)]
#[path = "probit_tests.rs"]
mod tests;
