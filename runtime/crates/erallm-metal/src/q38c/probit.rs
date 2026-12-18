//! Opt-in calibrated probit soft-boundary MoE routing (STQ MoE only, default OFF).
//!
//! With probit routing the router selects `K + 1` experts (`ModelCfg::topk = base_topk + 1`). Slots `0..K-1` always run.
//! Slot `K - 1` / slot `K` blend by `q = Phi(delta / (sqrt(2) * sigma_l)) = 0.5 * (1 + erf(delta / (2 * sigma_l)))`
//! (with optional `C^1` cubic Hermite cutoff taper over `(taper_lo, tau)` and optional single-denominator `cheap` split),
//! where `delta` is the router-logit gap between the K-th and (K+1)-th expert and `sigma_l` is the per-layer per-logit
//! calibrated noise scale (so the difference of two perturbed logits has std `sqrt(2) * sigma_l`). Once
//! `delta >= tau * sigma_l` (or `sigma_l == 0`) the (K+1)-th slot has exactly zero weight: the router writes the
//! invalid-expert sentinel [`SENTINEL_EID`] into it so every planner, ragged GEMV and combine skips that expert
//! (`eid >= NE` is already the project-wide "no expert" contract).
//!
//! Configuration is per `open()` call: [`ProbitRequest::parse`] reads `BackendLoadSpec::extra` (env vars are consulted
//! only when `extra` carries no probit key), [`ProbitRequest::resolve`] expands it against the checkpoint depth, and the
//! result lives in [`crate::model_cfg::ModelCfg::probit`]. When it is `None` no MSL byte differs from the baseline.

use erallm_assets::probit::check_stq_moe_store;
#[cfg(test)]
use erallm_assets::probit::{blend_in_band_f32, blend_in_band_with_f32, is_in_band};
pub use erallm_assets::probit::{
    parse_stats_env, probit_q_tapered, ProbitCfg, ProbitDispatchStats, ProbitMode, ProbitRequest,
    ProbitSigma, BASE_TOPK, DEFAULT_TAU, ENV_MODE, ENV_SIGMA, ENV_SIGMAS, ENV_STATS, ENV_TAPER_LO,
    ENV_TAU, EXTRA_KEYS, KEY_MODE, KEY_SIGMA, KEY_SIGMAS, KEY_TAPER_LO, KEY_TAU,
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

/// Byte offset inside the 32-byte `Scr::probit_stats` shared buffer: trunk layers accumulate at offset `0`,
/// while the optional MTP layer (`layer_idx >= nl`) accumulates separately at offset `16`.
#[cfg(target_os = "macos")]
#[inline]
pub fn stats_buf_offset(layer_idx: usize, nl: usize) -> u64 {
    if layer_idx < nl {
        0
    } else {
        16
    }
}

/// Read exact accumulated trunk 9th-expert dispatch telemetry from `Scr::probit_stats` (caller guarantees GPU idle).
#[cfg(target_os = "macos")]
pub fn read_stats_buf(buf: &metal::BufferRef) -> ProbitDispatchStats {
    // SAFETY: `probit_stats` is a 32-byte `StorageModeShared` buffer; words `[0..4]` store
    // `[extra_lo, total_lo, extra_hi, total_hi]` for trunk layers.
    let w = unsafe { std::slice::from_raw_parts(buf.contents() as *const u32, 4) };
    ProbitDispatchStats {
        extra_dispatches: u64::from(w[0]) | (u64::from(w[2]) << 32),
        total_token_layers: u64::from(w[1]) | (u64::from(w[3]) << 32),
    }
}

/// Zero the 32-byte `Scr::probit_stats` shared buffer (caller guarantees GPU idle).
#[cfg(target_os = "macos")]
pub fn reset_stats_buf(buf: &metal::BufferRef) {
    // SAFETY: `probit_stats` is a 32-byte writable `StorageModeShared` buffer.
    unsafe {
        std::ptr::write_bytes(buf.contents() as *mut u8, 0, 32);
    }
}

/// Print exact probit dispatch stats to stderr when `print == true` and at least one trunk token-layer ran.
#[cfg(target_os = "macos")]
pub fn report_stats_buf(buf: &metal::BufferRef, print: bool, phase: &str) {
    if !print {
        return;
    }
    let st = read_stats_buf(buf);
    if st.total_token_layers > 0 {
        eprintln!("{}", st.format_stderr_line("metal", phase));
    }
}

/// Reset hook for `Scr::probit_stats`: emit stderr report (if enabled and non-empty), then zero both slots.
#[cfg(target_os = "macos")]
pub fn on_reset_stats(buf: &metal::BufferRef, print: bool) {
    report_stats_buf(buf, print, "reset");
    reset_stats_buf(buf);
}

/// MSL constants spliced directly after the `STQ_TOPK` line: each constant line starts with `\n`, nothing is appended
/// (empty string) when probit is off, so legacy MSL stays byte-identical.
pub fn consts_msl(cfg: &ModelCfg) -> String {
    match &cfg.probit {
        None => String::new(),
        Some(p) => {
            let cheap = u32::from(p.mode == ProbitMode::Cheap);
            let (taper_on, taper_lo) = match p.taper_lo {
                Some(v) => (1u32, v),
                None => (0u32, 0.0f32),
            };
            format!(
                "\nconstant constexpr uint STQ_PROBIT_ON = 1u;\n\
                 constant constexpr float STQ_PROBIT_TAU = {:?}f;\n\
                 constant constexpr uint STQ_PROBIT_CHEAP = {cheap}u;\n\
                 constant constexpr uint STQ_PROBIT_TAPER_ON = {taper_on}u;\n\
                 constant constexpr float STQ_PROBIT_TAPER_LO = {taper_lo:?}f;",
                p.tau
            )
        }
    }
}

/// The one shared MSL writer (decode, `m32` prefill, `k_rtr_topk_pf`, `k_rtr_topk_w6h` all call it).
/// `sk` / `pk`: the `K + 1` selected experts (value-descending) and their softmax probabilities; `delta` = router-logit gap
/// between selection `K - 1` and `K`. Slot `K` becomes `SENTINEL_EID` with weight 0 whenever its blend weight is exactly 0.
/// `stats` holds 4 x `atomic_uint`: `[extra_lo, total_lo, extra_hi, total_hi]` for overflow-free 64-bit exact counting.
const HELPER_MSL: &str = r#"// Calibrated probit soft-boundary router writer (opt-in; STQ_TOPK = K + 1).
static inline float stq_probit_erf_pos(float x) {
  const float t = 1.0f / (1.0f + 0.3275911f * x);
  const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  return 1.0f - poly * exp(-x * x);
}

static inline float stq_probit_q(float delta, float sigma_l) {
  // q = Phi(delta / (sqrt(2) * sigma_l)) = 0.5 * (1 + erf(delta / (2 * sigma_l))).
  const float q_raw = 0.5f * (1.0f + stq_probit_erf_pos(delta / (2.0f * sigma_l)));
  if (STQ_PROBIT_TAPER_ON != 0u) {
    const float u = delta / sigma_l;
    if (u > STQ_PROBIT_TAPER_LO) {
      const float t = min(1.0f, (u - STQ_PROBIT_TAPER_LO) / (STQ_PROBIT_TAU - STQ_PROBIT_TAPER_LO));
      const float h = t * t * (3.0f - 2.0f * t);
      return min(1.0f, q_raw + h * (1.0f - q_raw));
    }
  }
  return q_raw;
}

static inline void stq_probit_stats_add(device atomic_uint* stats, bool live9) {
  const uint old_tot = atomic_fetch_add_explicit(stats + 1u, 1u, memory_order_relaxed);
  if (old_tot == 0xFFFFFFFFu) {
    atomic_fetch_add_explicit(stats + 3u, 1u, memory_order_relaxed);
  }
  if (live9) {
    const uint old_ext = atomic_fetch_add_explicit(stats + 0u, 1u, memory_order_relaxed);
    if (old_ext == 0xFFFFFFFFu) {
      atomic_fetch_add_explicit(stats + 2u, 1u, memory_order_relaxed);
    }
  }
}

static inline void stq_probit_write(
    thread const uint* sk, thread const float* pk, float delta, float sigma_l,
    device uint* eid_out, device float* ew_out, device atomic_uint* stats) {
  (void)STQ_PROBIT_ON;
  constexpr uint K = STQ_TOPK - 1u;
  float smk = 0.0f;
  for (uint k = 0u; k < K; k++) smk += pk[k];
  bool live9 = false;
  if (sigma_l > 0.0f && delta < STQ_PROBIT_TAU * sigma_l) {
    const float q = stq_probit_q(delta, sigma_l);
    float w9 = 0.0f;
    if (STQ_PROBIT_CHEAP != 0u) {
      for (uint k = 0u; k + 1u < K; k++) {
        eid_out[k] = sk[k];
        ew_out[k] = (smk > 0.0f) ? (pk[k] / smk) : (1.0f / float(K));
      }
      const float wk = (smk > 0.0f) ? (pk[K - 1u] / smk) : (1.0f / float(K));
      eid_out[K - 1u] = sk[K - 1u];
      ew_out[K - 1u] = q * wk;
      w9 = (1.0f - q) * wk;
    } else {
      const float sm1 = smk - pk[K - 1u] + pk[K];
      const float c_sh = (smk > 0.0f ? (q / smk) : 0.0f) + (sm1 > 0.0f ? ((1.0f - q) / sm1) : 0.0f);
      for (uint k = 0u; k + 1u < K; k++) {
        eid_out[k] = sk[k];
        ew_out[k] = pk[k] * c_sh;
      }
      eid_out[K - 1u] = sk[K - 1u];
      ew_out[K - 1u] = (smk > 0.0f) ? (q * pk[K - 1u] / smk) : 0.0f;
      w9 = (sm1 > 0.0f) ? ((1.0f - q) * pk[K] / sm1) : 0.0f;
    }
    eid_out[K] = (w9 > 0.0f) ? sk[K] : 0xFFFFFFFFu;
    ew_out[K] = w9;
    live9 = (w9 > 0.0f);
  } else {
    for (uint k = 0u; k < K; k++) {
      eid_out[k] = sk[k];
      ew_out[k] = (smk > 0.0f) ? (pk[k] / smk) : (1.0f / float(K));
    }
    eid_out[K] = 0xFFFFFFFFu;
    ew_out[K] = 0.0f;
  }
  stq_probit_stats_add(stats, live9);
}

// Gathers (sk, pk, delta) from a threadgroup softmax `p`, selection `sel` and the device logit row `g`.
static inline __attribute__((unused)) void stq_probit_write_rows(
    device const float* g, threadgroup const float* p, threadgroup const uint* sel,
    device uint* eid_out, device float* ew_out, float sigma_l, device atomic_uint* stats) {
  uint sk[STQ_TOPK];
  float pk[STQ_TOPK];
  for (uint k = 0u; k < STQ_TOPK; k++) {
    sk[k] = sel[k];
    pk[k] = p[sel[k]];
  }
  const float delta = max(0.0f, g[sk[STQ_TOPK - 2u]] - g[sk[STQ_TOPK - 1u]]);
  stq_probit_write(sk, pk, delta, sigma_l, eid_out, ew_out, stats);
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
            "{i}stq_probit_write_rows(g, p, sel, eid + t * STQ_TOPK, ew + t * STQ_TOPK, as_type<float>(cfg.w), pstats);\n"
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

/// Host reference of the Metal MSL `stq_probit_write` for arbitrary `(mode, taper_lo)`, preserving
/// unrounded `f32` weights, `pk[k] / smk` out-of-band division (with `1.0 / BASE_TOPK` fallback when
/// `smk == 0`), and [`SENTINEL_EID`] when out-of-band or when `w9` is not `> 0.0`.
#[cfg(test)]
pub fn probit_write_ref_with(
    sk: &[u32; BASE_TOPK + 1],
    pk: &[f32; BASE_TOPK + 1],
    delta: f32,
    sigma_l: f32,
    tau: f32,
    mode: ProbitMode,
    taper_lo: Option<f32>,
) -> ([u32; BASE_TOPK + 1], [f32; BASE_TOPK + 1]) {
    let smk: f32 = pk[..BASE_TOPK].iter().copied().sum();
    let mut ids = [SENTINEL_EID; BASE_TOPK + 1];
    let mut wts = [0.0f32; BASE_TOPK + 1];
    if is_in_band(delta, sigma_l, tau) {
        ids[..BASE_TOPK].copy_from_slice(&sk[..BASE_TOPK]);
        let w9 = if mode == ProbitMode::Cheap {
            let q = probit_q_tapered(delta, sigma_l, tau, taper_lo);
            let hard_div = |p: f32| {
                if smk > 0.0 {
                    p / smk
                } else {
                    1.0f32 / BASE_TOPK as f32
                }
            };
            for k in 0..(BASE_TOPK - 1) {
                wts[k] = hard_div(pk[k]);
            }
            let wk = hard_div(pk[BASE_TOPK - 1]);
            wts[BASE_TOPK - 1] = q * wk;
            (1.0f32 - q) * wk
        } else {
            let raw = blend_in_band_with_f32(pk, smk, delta, sigma_l, tau, mode, taper_lo);
            wts[..BASE_TOPK].copy_from_slice(&raw[..BASE_TOPK]);
            raw[BASE_TOPK]
        };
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

/// Default `v0.1.5` (`ProbitMode::Ref`, hard cutoff) host reference of Metal `stq_probit_write`.
#[cfg(test)]
pub fn probit_write_ref(
    sk: &[u32; BASE_TOPK + 1],
    pk: &[f32; BASE_TOPK + 1],
    delta: f32,
    sigma_l: f32,
    tau: f32,
) -> ([u32; BASE_TOPK + 1], [f32; BASE_TOPK + 1]) {
    probit_write_ref_with(sk, pk, delta, sigma_l, tau, ProbitMode::Ref, None)
}

#[cfg(test)]
#[path = "probit_tests.rs"]
mod tests;
