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

use erallm_assets::probit::check_stq_moe_store;
#[cfg(test)]
use erallm_assets::probit::{blend_in_band_f32, is_in_band};
pub use erallm_assets::probit::{
    ProbitCfg, ProbitRequest, ProbitSigma, BASE_TOPK, DEFAULT_TAU, ENV_SIGMA, ENV_SIGMAS, ENV_TAU,
    EXTRA_KEYS, KEY_SIGMA, KEY_SIGMAS, KEY_TAU,
};

use crate::model_cfg::ModelCfg;

/// Expert id written into a zero-weight slot.
pub const SENTINEL_EID: u32 = 0xFFFF_FFFF;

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
    let mtp = format!("{}layers.0.", crate::mtp::P);
    check_stq_moe_store(has_tensor, tensor_dtype, crate::eng::PFX, &mtp, nl)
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

/// Host reference of the Metal MSL `stq_probit_write`, preserving unrounded `f32` weights,
/// `pk[k] / smk` out-of-band division (with `1.0 / BASE_TOPK` fallback when `smk == 0`), and
/// [`SENTINEL_EID`] when out-of-band or when `w9` is not `> 0.0`.
#[cfg(test)]
pub fn probit_write_ref(
    sk: &[u32; BASE_TOPK + 1],
    pk: &[f32; BASE_TOPK + 1],
    delta: f32,
    sigma_l: f32,
    tau: f32,
) -> ([u32; BASE_TOPK + 1], [f32; BASE_TOPK + 1]) {
    let smk: f32 = pk[..BASE_TOPK].iter().copied().sum();
    let mut ids = [SENTINEL_EID; BASE_TOPK + 1];
    let mut wts = [0.0f32; BASE_TOPK + 1];
    if is_in_band(delta, sigma_l, tau) {
        let raw = blend_in_band_f32(pk, smk, delta, sigma_l);
        ids[..BASE_TOPK].copy_from_slice(&sk[..BASE_TOPK]);
        wts[..BASE_TOPK].copy_from_slice(&raw[..BASE_TOPK]);
        let w9 = raw[BASE_TOPK];
        if w9 > 0.0 {
            ids[BASE_TOPK] = sk[BASE_TOPK];
        }
        wts[BASE_TOPK] = w9;
    } else {
        for k in 0..BASE_TOPK {
            ids[k] = sk[k];
            wts[k] = if smk > 0.0 {
                pk[k] / smk
            } else {
                1.0f32 / BASE_TOPK as f32
            };
        }
    }
    (ids, wts)
}

#[cfg(test)]
#[path = "probit_tests.rs"]
mod tests;
