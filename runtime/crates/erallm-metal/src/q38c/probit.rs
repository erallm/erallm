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
use erallm_assets::probit::{
    blend_in_band_f32, blend_in_band_with_f32, blend_k10_f32, is_in_band, PROBIT_K10_U_QMC4_HALF,
};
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
    /// Raises the runtime `topk` to `cfg.runtime_topk()` (`9` for `Ref`/`Cheap`, `10` for `K10`).
    /// Rejects every geometry the probit kernels do not cover.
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
        let cfg = req.resolve(self.nl)?;
        self.topk = cfg.runtime_topk();
        self.probit = Some(cfg);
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
            let k10_line = if p.mode == ProbitMode::K10 {
                "\nconstant constexpr uint STQ_PROBIT_K10 = 1u;"
            } else {
                ""
            };
            format!(
                "\nconstant constexpr uint STQ_PROBIT_ON = 1u;\n\
                 constant constexpr float STQ_PROBIT_TAU = {:?}f;\n\
                 constant constexpr uint STQ_PROBIT_CHEAP = {cheap}u;\n\
                 constant constexpr uint STQ_PROBIT_TAPER_ON = {taper_on}u;\n\
                 constant constexpr float STQ_PROBIT_TAPER_LO = {taper_lo:?}f;{k10_line}",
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

/// Multi-boundary Top-(K+2) probit helper MSL (`probit_mode=k10`, `STQ_TOPK = K + 2 = 10`).
/// Emitted only for `ProbitMode::K10` so `Ref`/`Cheap` shaders stay lean and manifest-identical.
const HELPER_K10_MSL: &str = r#"// Calibrated multi-boundary Top-(K+2) probit router writer (opt-in; STQ_TOPK = K + 2).
static inline float stq_probit_erf_pos(float x) {
  const float t = 1.0f / (1.0f + 0.3275911f * x);
  const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  return 1.0f - poly * exp(-x * x);
}

static inline float stq_probit_q(float delta, float sigma_l) {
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

static inline void stq_probit_stats_add(device atomic_uint* stats, uint extra_count) {
  const uint old_tot = atomic_fetch_add_explicit(stats + 1u, 1u, memory_order_relaxed);
  if (old_tot == 0xFFFFFFFFu) {
    atomic_fetch_add_explicit(stats + 3u, 1u, memory_order_relaxed);
  }
  if (extra_count > 0u) {
    const uint old_ext = atomic_fetch_add_explicit(stats + 0u, extra_count, memory_order_relaxed);
    if (old_ext > 0xFFFFFFFFu - extra_count) {
      atomic_fetch_add_explicit(stats + 2u, 1u, memory_order_relaxed);
    }
  }
}

constant float PROBIT_K10_U_QMC4_HALF[16][4] = {
    {-0.232906401f, -0.712804854f, -1.100437403f, -1.278355479f},
    {-0.748881221f,  0.386901706f, -0.388793945f, -0.622937977f},
    { 0.581886351f, -1.477847576f,  0.291923821f, -0.287849098f},
    {-1.182724714f, -0.261540025f,  0.883507788f,  0.165167317f},
    { 0.300042003f,  0.986863375f, -1.965705276f,  0.598059714f},
    {-0.476831436f, -0.936134219f, -0.841788888f,  0.982689679f},
    { 1.138751626f,  0.091369152f, -0.193347573f, -2.134204388f},
    {-1.538500905f,  1.271099687f,  0.262566328f, -0.981409311f},
    {-0.009501562f, -2.263042450f,  1.063658714f, -0.692525804f},
    {-0.761382222f, -0.573919296f, -1.750908256f, -0.323454112f},
    { 1.007992029f,  0.791809142f, -0.552478254f,  0.335286796f},
    {-1.099966884f, -1.380220890f, -0.168532684f,  0.481663793f},
    { 0.665305197f,  0.157291681f,  0.687599778f,  1.323871851f},
    {-0.020299850f,  0.992438495f,  1.308547139f, -1.691880226f},
    { 1.403579593f, -0.789222300f, -1.334086299f, -1.048858166f},
    {-2.108914614f, -0.015090885f, -0.773033559f, -0.618417919f},
};

static inline uint stq_probit_k10_pair_idx(float v0, float v1, float v2, float v3) {
  uint i1 = 0u;
  float m1 = v0;
  if (v1 > m1) { m1 = v1; i1 = 1u; }
  if (v2 > m1) { m1 = v2; i1 = 2u; }
  if (v3 > m1) { m1 = v3; i1 = 3u; }
  uint i2 = (i1 == 0u) ? 1u : 0u;
  float m2 = (i1 == 0u) ? v1 : v0;
  if (i1 != 1u && v1 > m2) { m2 = v1; i2 = 1u; }
  if (i1 != 2u && v2 > m2) { m2 = v2; i2 = 2u; }
  if (i1 != 3u && v3 > m2) { m2 = v3; i2 = 3u; }
  const uint a = (i1 < i2) ? i1 : i2;
  const uint b = (i1 < i2) ? i2 : i1;
  return (a == 0u) ? (b - 1u) : ((a == 1u) ? (b + 1u) : 5u);
}

static inline void stq_probit_k10_emit_counts(
    thread const uint* sk, thread const float* pk, float smk, float d9, float d10, float sigma_l,
    uint cnt0, uint cnt1, uint cnt2, uint cnt3, uint cnt4, uint cnt5,
    device uint* eid_out, device float* ew_out, device atomic_uint* stats) {
  constexpr uint K = STQ_TOPK - 2u;
  const float s_safe = pk[0] + pk[1] + pk[2] + pk[3] + pk[4] + pk[5];
  const float p0 = pk[6], p1 = pk[7], p2 = pk[8], p3 = pk[9];
  const float z01 = s_safe + p0 + p1;
  const float z02 = s_safe + p0 + p2;
  const float z03 = s_safe + p0 + p3;
  const float z12 = s_safe + p1 + p2;
  const float z13 = s_safe + p1 + p3;
  const float z23 = s_safe + p2 + p3;
  constexpr float kInv32 = 1.0f / 32.0f;
  const float c01 = (cnt0 > 0u && z01 > 0.0f) ? (float(cnt0) * kInv32 / z01) : 0.0f;
  const float c02 = (cnt1 > 0u && z02 > 0.0f) ? (float(cnt1) * kInv32 / z02) : 0.0f;
  const float c03 = (cnt2 > 0u && z03 > 0.0f) ? (float(cnt2) * kInv32 / z03) : 0.0f;
  const float c12 = (cnt3 > 0u && z12 > 0.0f) ? (float(cnt3) * kInv32 / z12) : 0.0f;
  const float c13 = (cnt4 > 0u && z13 > 0.0f) ? (float(cnt4) * kInv32 / z13) : 0.0f;
  const float c23 = (cnt5 > 0u && z23 > 0.0f) ? (float(cnt5) * kInv32 / z23) : 0.0f;
  const float c_safe = c01 + c02 + c03 + c12 + c13 + c23;
  float w[10];
  for (uint k = 0u; k < 6u; k++) w[k] = pk[k] * c_safe;
  w[6] = p0 * (c01 + c02 + c03);
  w[7] = p1 * (c01 + c12 + c13);
  w[8] = p2 * (c02 + c12 + c23);
  w[9] = p3 * (c03 + c13 + c23);
  if (STQ_PROBIT_TAPER_ON != 0u) {
    const float u10 = d10 / sigma_l;
    if (u10 > STQ_PROBIT_TAPER_LO) {
      const float t10 = min(1.0f, (u10 - STQ_PROBIT_TAPER_LO) / (STQ_PROBIT_TAU - STQ_PROBIT_TAPER_LO));
      const float h10 = t10 * t10 * (3.0f - 2.0f * t10);
      const float one_m = 1.0f - h10;
      const float q9 = stq_probit_q(d9, sigma_l);
      const float sm1 = smk - pk[7] + pk[8];
      const float c_sh = (smk > 0.0f ? (q9 / smk) : 0.0f) + (sm1 > 0.0f ? ((1.0f - q9) / sm1) : 0.0f);
      for (uint k = 0u; k < 7u; k++) w[k] = one_m * w[k] + h10 * (pk[k] * c_sh);
      w[7] = one_m * w[7] + h10 * ((smk > 0.0f) ? (q9 * pk[7] / smk) : 0.0f);
      w[8] = one_m * w[8] + h10 * ((sm1 > 0.0f) ? ((1.0f - q9) * pk[8] / sm1) : 0.0f);
      w[9] = one_m * w[9];
    }
  }
  for (uint k = 0u; k < K; k++) {
    eid_out[k] = sk[k];
    ew_out[k] = w[k];
  }
  const bool live9 = (w[K] > 0.0f);
  const bool live10 = (w[K + 1u] > 0.0f);
  eid_out[K] = live9 ? sk[K] : 0xFFFFFFFFu;
  ew_out[K] = live9 ? w[K] : 0.0f;
  eid_out[K + 1u] = live10 ? sk[K + 1u] : 0xFFFFFFFFu;
  ew_out[K + 1u] = live10 ? w[K + 1u] : 0.0f;
  stq_probit_stats_add(stats, (live9 ? 1u : 0u) + (live10 ? 1u : 0u));
}

static inline float stq_probit_k10_perturb(float base, float sigma_l, float u, bool pos) {
#pragma clang fp contract(off)
  const float du = sigma_l * u;
  return pos ? (base + du) : (base - du);
}

static inline void stq_probit_write_k10(
    thread const uint* sk, thread const float* pk, thread const float* lg_b, float sigma_l,
    device uint* eid_out, device float* ew_out, device atomic_uint* stats) {
  (void)STQ_PROBIT_ON;
  (void)STQ_PROBIT_CHEAP;
  (void)STQ_PROBIT_K10;
  constexpr uint K = STQ_TOPK - 2u;
  float smk = 0.0f;
  for (uint k = 0u; k < K; k++) smk += pk[k];
  const float d9 = max(0.0f, lg_b[1] - lg_b[2]);
  const float d10 = max(0.0f, lg_b[1] - lg_b[3]);
  if (!(sigma_l > 0.0f && d9 < STQ_PROBIT_TAU * sigma_l)) {
    for (uint k = 0u; k < K; k++) {
      eid_out[k] = sk[k];
      ew_out[k] = (smk > 0.0f) ? (pk[k] / smk) : (1.0f / float(K));
    }
    eid_out[K] = 0xFFFFFFFFu;
    ew_out[K] = 0.0f;
    eid_out[K + 1u] = 0xFFFFFFFFu;
    ew_out[K + 1u] = 0.0f;
    stq_probit_stats_add(stats, 0u);
  } else if (d10 >= STQ_PROBIT_TAU * sigma_l) {
    const float q = stq_probit_q(d9, sigma_l);
    const float sm1 = smk - pk[K - 1u] + pk[K];
    const float c_sh = (smk > 0.0f ? (q / smk) : 0.0f) + (sm1 > 0.0f ? ((1.0f - q) / sm1) : 0.0f);
    for (uint k = 0u; k + 1u < K; k++) {
      eid_out[k] = sk[k];
      ew_out[k] = pk[k] * c_sh;
    }
    eid_out[K - 1u] = sk[K - 1u];
    ew_out[K - 1u] = (smk > 0.0f) ? (q * pk[K - 1u] / smk) : 0.0f;
    const float w8 = (sm1 > 0.0f) ? ((1.0f - q) * pk[K] / sm1) : 0.0f;
    const bool live9 = (w8 > 0.0f);
    eid_out[K] = live9 ? sk[K] : 0xFFFFFFFFu;
    ew_out[K] = live9 ? w8 : 0.0f;
    eid_out[K + 1u] = 0xFFFFFFFFu;
    ew_out[K + 1u] = 0.0f;
    stq_probit_stats_add(stats, live9 ? 1u : 0u);
  } else {
    uint cnt[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    for (uint m = 0u; m < 16u; m++) {
      cnt[stq_probit_k10_pair_idx(
          stq_probit_k10_perturb(lg_b[0], sigma_l, PROBIT_K10_U_QMC4_HALF[m][0], true),
          stq_probit_k10_perturb(lg_b[1], sigma_l, PROBIT_K10_U_QMC4_HALF[m][1], true),
          stq_probit_k10_perturb(lg_b[2], sigma_l, PROBIT_K10_U_QMC4_HALF[m][2], true),
          stq_probit_k10_perturb(lg_b[3], sigma_l, PROBIT_K10_U_QMC4_HALF[m][3], true))]++;
      cnt[stq_probit_k10_pair_idx(
          stq_probit_k10_perturb(lg_b[0], sigma_l, PROBIT_K10_U_QMC4_HALF[m][0], false),
          stq_probit_k10_perturb(lg_b[1], sigma_l, PROBIT_K10_U_QMC4_HALF[m][1], false),
          stq_probit_k10_perturb(lg_b[2], sigma_l, PROBIT_K10_U_QMC4_HALF[m][2], false),
          stq_probit_k10_perturb(lg_b[3], sigma_l, PROBIT_K10_U_QMC4_HALF[m][3], false))]++;
    }
    stq_probit_k10_emit_counts(sk, pk, smk, d9, d10, sigma_l, cnt[0], cnt[1], cnt[2], cnt[3], cnt[4], cnt[5],
                               eid_out, ew_out, stats);
  }
}

// SIMD-32 ballot-parallel K10 writer: all 32 lanes of a simdgroup call uniformly; each lane evaluates 1 QMC draw.
static inline __attribute__((unused)) void stq_probit_write_k10_simd(
    thread const uint* sk, thread const float* pk, thread const float* lg_b, float sigma_l, uint lane,
    device uint* eid_out, device float* ew_out, device atomic_uint* stats) {
  (void)STQ_PROBIT_ON;
  (void)STQ_PROBIT_CHEAP;
  (void)STQ_PROBIT_K10;
  const float d9 = max(0.0f, lg_b[1] - lg_b[2]);
  const float d10 = max(0.0f, lg_b[1] - lg_b[3]);
  // Require BOTH `d9` and `d10` gates so softmax-tie non-monotone logits (`d10 < tau*sigma <= d9`)
  // match scalar `stq_probit_write_k10` (Branch 0 hard top-8) identically.
  if (!(sigma_l > 0.0f && d9 < STQ_PROBIT_TAU * sigma_l && d10 < STQ_PROBIT_TAU * sigma_l)) {
    if (lane == 0u) stq_probit_write_k10(sk, pk, lg_b, sigma_l, eid_out, ew_out, stats);
    return;
  }
  const uint row = lane & 15u;
  const bool pos = (lane < 16u);
  const uint p = stq_probit_k10_pair_idx(
      stq_probit_k10_perturb(lg_b[0], sigma_l, PROBIT_K10_U_QMC4_HALF[row][0], pos),
      stq_probit_k10_perturb(lg_b[1], sigma_l, PROBIT_K10_U_QMC4_HALF[row][1], pos),
      stq_probit_k10_perturb(lg_b[2], sigma_l, PROBIT_K10_U_QMC4_HALF[row][2], pos),
      stq_probit_k10_perturb(lg_b[3], sigma_l, PROBIT_K10_U_QMC4_HALF[row][3], pos));
  const uint cnt0 = popcount(uint(static_cast<simd_vote::vote_t>(simd_ballot(p == 0u))));
  const uint cnt1 = popcount(uint(static_cast<simd_vote::vote_t>(simd_ballot(p == 1u))));
  const uint cnt2 = popcount(uint(static_cast<simd_vote::vote_t>(simd_ballot(p == 2u))));
  const uint cnt3 = popcount(uint(static_cast<simd_vote::vote_t>(simd_ballot(p == 3u))));
  const uint cnt4 = popcount(uint(static_cast<simd_vote::vote_t>(simd_ballot(p == 4u))));
  if (lane != 0u) return;
  constexpr uint K = STQ_TOPK - 2u;
  float smk = 0.0f;
  for (uint k = 0u; k < K; k++) smk += pk[k];
  const uint cnt5 = 32u - cnt0 - cnt1 - cnt2 - cnt3 - cnt4;
  stq_probit_k10_emit_counts(sk, pk, smk, d9, d10, sigma_l, cnt0, cnt1, cnt2, cnt3, cnt4, cnt5,
                             eid_out, ew_out, stats);
}

// Gathers (sk, pk, lg_b) from a threadgroup softmax `p`, selection `sel` and the device logit row `g`.
static inline __attribute__((unused)) void stq_probit_write_rows(
    device const float* g, threadgroup const float* p, threadgroup const uint* sel,
    device uint* eid_out, device float* ew_out, float sigma_l, device atomic_uint* stats) {
  uint sk[STQ_TOPK];
  float pk[STQ_TOPK];
  for (uint k = 0u; k < STQ_TOPK; k++) {
    sk[k] = sel[k];
    pk[k] = p[sel[k]];
  }
  const float lg_b[4] = {
    g[sk[STQ_TOPK - 4u]],
    g[sk[STQ_TOPK - 3u]],
    g[sk[STQ_TOPK - 2u]],
    g[sk[STQ_TOPK - 1u]],
  };
  stq_probit_write_k10(sk, pk, lg_b, sigma_l, eid_out, ew_out, stats);
}

"#;

/// Shared helper MSL, or empty when probit is off.
pub fn helper_msl(cfg: &ModelCfg) -> &'static str {
    match &cfg.probit {
        None => "",
        Some(p) if p.mode == ProbitMode::K10 => HELPER_K10_MSL,
        Some(_) => HELPER_MSL,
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

/// Host reference of the Metal MSL `stq_probit_write_k10`, preserving unrounded `f32` weights,
/// `pk[k] / smk` (else `1.0 / BASE_TOPK`) out-of-band division, and independent [`SENTINEL_EID`]
/// guards on slots `8` and `9`.
#[cfg(test)]
pub fn probit_write_k10_ref(
    sk: &[u32; BASE_TOPK + 2],
    pk: &[f32; BASE_TOPK + 2],
    lg_b: [f32; 4],
    sigma_l: f32,
    tau: f32,
    taper_lo: Option<f32>,
) -> ([u32; BASE_TOPK + 2], [f32; BASE_TOPK + 2]) {
    let smk: f32 = pk[..BASE_TOPK].iter().copied().sum();
    let d9 = (lg_b[1] - lg_b[2]).max(0.0f32);
    let mut ids = [SENTINEL_EID; BASE_TOPK + 2];
    let mut wts = [0.0f32; BASE_TOPK + 2];
    if !is_in_band(d9, sigma_l, tau) {
        for k in 0..BASE_TOPK {
            ids[k] = sk[k];
            wts[k] = if smk > 0.0 {
                pk[k] / smk
            } else {
                1.0f32 / BASE_TOPK as f32
            };
        }
        return (ids, wts);
    }
    let raw = blend_k10_f32(pk, smk, lg_b, sigma_l, tau, taper_lo);
    ids[..BASE_TOPK].copy_from_slice(&sk[..BASE_TOPK]);
    wts[..BASE_TOPK].copy_from_slice(&raw[..BASE_TOPK]);
    for slot in [BASE_TOPK, BASE_TOPK + 1] {
        if raw[slot] > 0.0 {
            ids[slot] = sk[slot];
            wts[slot] = raw[slot];
        }
    }
    (ids, wts)
}

#[cfg(test)]
#[path = "probit_tests.rs"]
mod tests;
