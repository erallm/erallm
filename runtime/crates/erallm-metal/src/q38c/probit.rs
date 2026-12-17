//! Opt-in calibrated probit soft-boundary MoE routing (STQ MoE only, default OFF).
//!
//! With probit routing the router selects `K + 1` experts (`ModelCfg::topk = base_topk + 1`). Slots `0..K-1` always run.
//! Slot `K - 1` / slot `K` blend by `q = Phi(delta / (sqrt(2) * sigma_l)) = 0.5 * (1 + erf(delta / (2 * sigma_l)))`,
//! where `delta` is the router-logit gap between the K-th and (K+1)-th expert and `sigma_l` is the per-layer per-logit
//! calibrated noise scale (so the difference of two perturbed logits has std `sqrt(2) * sigma_l`). Once
//! `delta >= tau * sigma_l` (or `sigma_l == 0`) the (K+1)-th slot has exactly zero weight: the router writes the invalid-expert sentinel [`SENTINEL_EID`] into it so every planner,
//! ragged GEMV and combine skips that expert (`eid >= NE` is already the project-wide "no expert" contract).
//!
//! Configuration is per `open()` call: [`ProbitRequest::parse`] reads `BackendLoadSpec::extra` (env vars are consulted
//! only when `extra` carries no probit key), [`ProbitRequest::resolve`] expands it against the checkpoint depth, and the
//! result lives in [`crate::model_cfg::ModelCfg::probit`]. When it is `None` no MSL byte differs from the baseline.

use std::collections::BTreeMap;

use crate::model_cfg::ModelCfg;

pub const KEY_SIGMA: &str = "probit_sigma";
pub const KEY_SIGMAS: &str = "probit_sigmas";
pub const KEY_TAU: &str = "probit_tau";
/// `BackendLoadSpec::extra` keys owned by this module.
pub const EXTRA_KEYS: [&str; 3] = [KEY_SIGMA, KEY_SIGMAS, KEY_TAU];
pub const ENV_SIGMA: &str = "ERALLM_PROBIT_SIGMA";
pub const ENV_SIGMAS: &str = "ERALLM_PROBIT_SIGMAS";
pub const ENV_TAU: &str = "ERALLM_PROBIT_TAU";
/// Default soft-boundary half-width in units of `sigma_l`.
pub const DEFAULT_TAU: f32 = 1.5;
/// Expert id written into a zero-weight slot.
pub const SENTINEL_EID: u32 = 0xFFFF_FFFF;
/// Base (hard) top-K supported by the probit router (`Qwen4-35B-A3B`: 8, runtime top-K 9).
pub const BASE_TOPK: usize = 8;

/// Resolved per-layer probit routing (`sigmas.len() == nl`, every entry finite and `>= 0`, at least one `> 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct ProbitCfg {
    pub tau: f32,
    pub sigmas: Vec<f32>,
}

impl ProbitCfg {
    /// Raw `f32` bits of `sigma_l` for kernel `cfg.w`; `0` (hard top-K + sentinel) outside the trunk (e.g. the MTP layer).
    #[inline]
    pub fn sigma_bits(&self, layer_idx: usize) -> u32 {
        self.sigmas.get(layer_idx).copied().unwrap_or(0.0).to_bits()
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
    pub sigma: ProbitSigma,
    pub tau: f32,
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
    /// Parse the opt-in from `extra` (`probit_sigma`, `probit_sigmas`, `probit_tau`). If `extra` holds no probit key the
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
        let (sigma, sigmas, tau) = (
            get(KEY_SIGMA, ENV_SIGMA),
            get(KEY_SIGMAS, ENV_SIGMAS),
            get(KEY_TAU, ENV_TAU),
        );
        let sigma = match (sigma, sigmas) {
            (None, None) => {
                return match tau {
                    None => Ok(None),
                    Some(_) => Err(format!(
                        "{KEY_TAU} requires {KEY_SIGMA} or {KEY_SIGMAS} (probit routing is off without a sigma)"
                    )),
                }
            }
            (Some(_), Some(_)) => {
                return Err(format!("{KEY_SIGMA} and {KEY_SIGMAS} are mutually exclusive"))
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
        Ok(Some(Self { sigma, tau }))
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
        })
    }
}

impl ModelCfg {
    /// Enable probit routing on a validated STQ MoE architecture (`Qwen4-35B-A3B` geometry, hard top-8).
    /// Raises the runtime `topk` to `base_topk + 1`. Rejects every geometry the probit kernels do not cover.
    pub fn with_probit(mut self, req: &ProbitRequest) -> Result<Self, String> {
        if self.probit.is_some() {
            return Err("probit routing already enabled".into());
        }
        if !self.is_35b() || self.model_type != "qwen4_moe" {
            return Err(format!(
                "probit routing supports only the qwen4_moe 35B STQ MoE geometry (model_type={}, d={}, ne={}, top-k={})",
                self.model_type, self.d, self.ne, self.topk
            ));
        }
        self.probit = Some(req.resolve(self.nl)?);
        self.topk = BASE_TOPK + 1;
        Ok(self)
    }
}

/// Store-level gate: every trunk layer and the MTP layer (when present) must be an STQ MoE layer with a BF16 router, so
/// the affine / `Q38_MEGA` / Track-10 / MMA8 top-K writers (`hcmoe`, `mega`, `t10`, `mma8`) can never run under probit.
pub fn check_store(
    has_tensor: impl Fn(&str) -> bool,
    tensor_dtype: impl Fn(&str) -> Option<String>,
    nl: usize,
    stq_store: bool,
    mega_on: bool,
    rtr_bf16_disabled: bool,
) -> Result<(), String> {
    if !stq_store {
        return Err("probit routing requires an STQ (trellis) checkpoint".into());
    }
    if mega_on {
        return Err("probit routing conflicts with Q38_MEGA (affine megakernel router)".into());
    }
    if rtr_bf16_disabled {
        return Err("probit routing conflicts with Q38_RTR_BF16=0 (requires BF16 router)".into());
    }
    let mut prefixes: Vec<String> = (0..nl)
        .map(|l| format!("{}{l}.", crate::eng::PFX))
        .collect();
    let mtp = format!("{}layers.0.", crate::mtp::P);
    if has_tensor(&format!("{mtp}mlp.gate.weight"))
        || has_tensor(&format!("{mtp}mlp.switch_mlp.gate_proj.trellis"))
    {
        prefixes.push(mtp);
    }
    for p in prefixes {
        let sw = format!("{p}mlp.switch_mlp.gate_proj");
        if !(has_tensor(&format!("{sw}.g0.trellis")) || has_tensor(&format!("{sw}.trellis"))) {
            return Err(format!("probit routing: {p}mlp experts are not STQ"));
        }
        let gate = format!("{p}mlp.gate.weight");
        if tensor_dtype(&gate).as_deref() != Some("BF16") {
            return Err(format!("probit routing: {gate} is not a BF16 router"));
        }
    }
    Ok(())
}

/// MSL constants spliced directly after the `STQ_TOPK` line: each constant line starts with `\n`, nothing is appended
/// (empty string) when probit is off, so legacy MSL stays byte-identical.
pub fn consts_msl(cfg: &ModelCfg) -> String {
    match &cfg.probit {
        None => String::new(),
        Some(p) => format!(
            "\nconstant constexpr uint STQ_PROBIT_ON = 1u;\nconstant constexpr float STQ_PROBIT_TAU = {:?}f;",
            p.tau
        ),
    }
}

/// The one shared MSL writer (decode, `m32` prefill, `k_rtr_topk_pf`, `k_rtr_topk_w6h` all call it).
/// `sk` / `pk`: the `K + 1` selected experts (value-descending) and their softmax probabilities; `delta` = router-logit gap
/// between selection `K - 1` and `K`. Slot `K` becomes `SENTINEL_EID` with weight 0 whenever its blend weight is exactly 0.
const HELPER_MSL: &str = r#"// Calibrated probit soft-boundary router writer (opt-in; STQ_TOPK = K + 1).
static inline float stq_probit_erf_pos(float x) {
  const float t = 1.0f / (1.0f + 0.3275911f * x);
  const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  return 1.0f - poly * exp(-x * x);
}

static inline void stq_probit_write(
    thread const uint* sk, thread const float* pk, float delta, float sigma_l,
    device uint* eid_out, device float* ew_out) {
  constexpr uint K = STQ_TOPK - 1u;
  float smk = 0.0f;
  for (uint k = 0u; k < K; k++) smk += pk[k];
  if (sigma_l > 0.0f && delta < STQ_PROBIT_TAU * sigma_l) {
    // q = Phi(delta / (sqrt(2) * sigma_l)) = 0.5 * (1 + erf(delta / (2 * sigma_l))).
    const float q = 0.5f * (1.0f + stq_probit_erf_pos(delta / (2.0f * sigma_l)));
    const float sm1 = smk - pk[K - 1u] + pk[K];
    const float c_sh = (smk > 0.0f ? (q / smk) : 0.0f) + (sm1 > 0.0f ? ((1.0f - q) / sm1) : 0.0f);
    for (uint k = 0u; k + 1u < K; k++) {
      eid_out[k] = sk[k];
      ew_out[k] = pk[k] * c_sh;
    }
    eid_out[K - 1u] = sk[K - 1u];
    ew_out[K - 1u] = (smk > 0.0f) ? (q * pk[K - 1u] / smk) : 0.0f;
    const float w9 = (sm1 > 0.0f) ? ((1.0f - q) * pk[K] / sm1) : 0.0f;
    eid_out[K] = (w9 > 0.0f) ? sk[K] : 0xFFFFFFFFu;
    ew_out[K] = w9;
  } else {
    for (uint k = 0u; k < K; k++) {
      eid_out[k] = sk[k];
      ew_out[k] = (smk > 0.0f) ? (pk[k] / smk) : (1.0f / float(K));
    }
    eid_out[K] = 0xFFFFFFFFu;
    ew_out[K] = 0.0f;
  }
}

// Gathers (sk, pk, delta) from a threadgroup softmax `p`, selection `sel` and the device logit row `g`.
static inline void stq_probit_write_rows(
    device const float* g, threadgroup const float* p, threadgroup const uint* sel,
    device uint* eid_out, device float* ew_out, float sigma_l) {
  uint sk[STQ_TOPK];
  float pk[STQ_TOPK];
  for (uint k = 0u; k < STQ_TOPK; k++) {
    sk[k] = sel[k];
    pk[k] = p[sel[k]];
  }
  const float delta = max(0.0f, g[sk[STQ_TOPK - 2u]] - g[sk[STQ_TOPK - 1u]]);
  stq_probit_write(sk, pk, delta, sigma_l, eid_out, ew_out);
}

"#;

/// Shared helper MSL, or empty when probit is off.
pub fn helper_msl(cfg: &ModelCfg) -> &'static str {
    if cfg.probit.is_some() {
        HELPER_MSL
    } else {
        ""
    }
}

/// Router write block of the `p` / `sel` / `g` kernels (decode `m1..m6`, `m32`, `k_rtr_topk_pf`) at `indent` spaces,
/// each line `\n`-terminated. Probit off: the exact legacy hard top-K block.
pub fn rtr_write_block(cfg: &ModelCfg, indent: usize) -> String {
    let i = " ".repeat(indent);
    if cfg.probit.is_some() {
        format!(
            "{i}stq_probit_write_rows(g, p, sel, eid + t * STQ_TOPK, ew + t * STQ_TOPK, as_type<float>(cfg.w));\n"
        )
    } else {
        format!(
            "{i}float sm = 0.0f;\n\
             {i}for (uint k = 0u; k < STQ_TOPK; k++) sm += p[sel[k]];\n\
             {i}for (uint k = 0u; k < STQ_TOPK; k++) {{\n\
             {i}  eid[t * STQ_TOPK + k] = sel[k];\n\
             {i}  ew[t * STQ_TOPK + k] = p[sel[k]] / sm;\n\
             {i}}}\n"
        )
    }
}

#[cfg(test)]
#[path = "probit_tests.rs"]
mod tests;
