//! Metal-specific speculative decoding helpers (`MtpSeedState`, `Mtp2GreedyAction`, Metal
//! step-cost priors) delegating all control & state-machine logic to Layer-1
//! [`erallm_runtime::engine::SpecController`] (ADR-0004).

use std::sync::{Arc, OnceLock};

#[cfg(target_os = "macos")]
pub(crate) use erallm_runtime::engine::SpecWidthPolicy;
pub(crate) use erallm_runtime::engine::{
    dinkelbach_from_csv, AutoWidthStrategy, ContentionRegistry, ContentionTracker,
    HybridPrefixCache, SpecController, SpecControllerConfig, SpecEnvConfig as MetalSpecEnvConfig,
    METAL_SPEC_ENV_NAMES,
};
use erallm_runtime::Result;

use super::prefix::MetalPrefixSnapshot;

/// Default Metal step cost table for Qwen4-35B-A3B (`w = 1..=6`, ms; mirrors `ModelCfg::default_dyn_c()`).
pub(crate) const METAL_DYN_C_35B: [f64; 6] = [10.10, 12.10, 14.20, 17.20, 19.10, 20.40];
/// Wave 6H/6K/6L-2 Metal step cost priors for Qwen4-35B-A3B (`w = 1..=6`, ms; used when
/// `ERALLM_METAL_WAVE6_DECODE=1` and `Q38_DYN_C` is unset). Wave 6K-2 M4 Max costs `[8.90, 11.60, 14.30, 16.70,
/// 18.80, 20.80]` scaled by the Wave 6L-2 step ratios `[0.963, 0.944, 0.932, 0.920, 0.915, 0.900]` (ABBA kprof at
/// ctx 4096 vs 77569bf, QSA + PLE kernels, normalized by the unchanged-kernel time; host load1 30-50, ~630 MHz).
#[allow(dead_code)]
pub(crate) const METAL_DYN_C_35B_W6H: [f64; 6] = [8.57, 10.95, 13.32, 15.37, 17.21, 18.71];
pub(crate) const METAL_DYN_C_35B_W6H_CSV: &str = "8.57,10.95,13.32,15.37,17.21,18.71";
/// Default per-token PLD continuation probability for Metal Dinkelbach selection.
pub(crate) const METAL_PLD_Q: f64 = 0.85;

/// Strictly parse an explicit `Q38_DYN_C` override: exactly 6 comma-separated positive finite numbers.
pub(crate) fn parse_strict_dyn_c_csv(raw: &str) -> Result<String> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 6 {
        return Err(erallm_runtime::RuntimeError::Config(format!(
            "invalid Q38_DYN_C={raw:?}: expected 6 comma-separated positive finite numbers"
        )));
    }
    let mut vals = Vec::with_capacity(6);
    for p in parts {
        let v = p.trim().parse::<f64>().map_err(|_| {
            erallm_runtime::RuntimeError::Config(format!(
                "invalid Q38_DYN_C={raw:?}: non-numeric entry {p:?}"
            ))
        })?;
        if !v.is_finite() || v <= 0.0 {
            return Err(erallm_runtime::RuntimeError::Config(format!(
                "invalid Q38_DYN_C={raw:?}: entry {p:?} must be finite and > 0"
            )));
        }
        vals.push(p.trim());
    }
    Ok(vals.join(","))
}

/// Resolve effective Metal Dinkelbach step-cost CSV: when `ERALLM_METAL_WAVE6_DECODE=0`, always keep
/// `default_csv` unchanged; when `ERALLM_METAL_WAVE6_DECODE=1`, explicit `Q38_DYN_C` is validated
/// strictly (6 positive finite floats), else 35B uses Wave 6H/6K priors and 125B keeps `default_csv`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn resolve_metal_dyn_c_csv(
    is_35b: bool,
    wave6_decode: bool,
    default_csv: &str,
    q38_dyn_c: std::result::Result<String, std::env::VarError>,
) -> Result<String> {
    if !wave6_decode {
        return Ok(default_csv.to_string());
    }
    match q38_dyn_c {
        Err(std::env::VarError::NotPresent) => Ok(if is_35b {
            METAL_DYN_C_35B_W6H_CSV.to_string()
        } else {
            default_csv.to_string()
        }),
        Err(std::env::VarError::NotUnicode(_)) => Err(erallm_runtime::RuntimeError::Config(
            "invalid Q38_DYN_C: non-UTF-8 value".into(),
        )),
        Ok(ref raw) => parse_strict_dyn_c_csv(raw),
    }
}

fn metal_contention_registry() -> &'static ContentionRegistry<u32> {
    static REGISTRY: OnceLock<ContentionRegistry<u32>> = OnceLock::new();
    REGISTRY.get_or_init(ContentionRegistry::new)
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn metal_contention_tracker() -> Arc<ContentionTracker> {
    metal_contention_registry().for_key(0)
}

/// Metal Wave 6B opt-in: `V2AllWidths` MTP floor (`mtp_count >= 1 => w >= 2`), see [`AutoWidthStrategy::V2FusedMtpFloor`].
pub(crate) const ENV_V2_FUSED_FLOOR: &str = "ERALLM_METAL_V2_FUSED_FLOOR";
/// ADR-0003 Metal Wave 6C: HC4 prefill FP16 MMA + fused residual write / RMSNorm (strict `0|1`, default off).
pub(crate) const ENV_WAVE6_HC_PF: &str = "ERALLM_METAL_WAVE6_HC_PF";
/// ADR-0003 Metal Wave 6E-1: block-masked QSA FlashAttention-2 prefill (strict `0|1`, default off).
#[cfg(not(target_os = "macos"))]
pub(crate) const ENV_WAVE6_QSA_MASKED: &str = "ERALLM_METAL_WAVE6_QSA_MASKED";
/// ADR-0003 Metal Wave 6G-1: chunked WY FP32 GDN prefill (strict `0|1`, default off).
#[cfg(not(target_os = "macos"))]
pub(crate) const ENV_WAVE6_GDN_WY: &str = "ERALLM_METAL_WAVE6_GDN_WY";
/// ADR-0003 Metal Wave 6I-1: opt-in `MPSMatrixMultiplication` K6 + HC2 prefill (strict `0|1`, default off).
#[cfg(not(target_os = "macos"))]
pub(crate) const ENV_WAVE6_MPS_PF: &str = "ERALLM_METAL_WAVE6_MPS_PF";

pub(crate) type EnvGet<'a> = &'a dyn Fn(&str) -> std::result::Result<String, std::env::VarError>;

/// Strict opt-in toggle parse shared by the Wave 6B switches: unset / `""` / `"0"` = off, `"1"` = on; any other value
/// (including whitespace-padded or non-UTF-8 values) is an explicit error, never warn-and-ignore.
pub(crate) fn parse_strict_flag(
    name: &str,
    r: std::result::Result<String, std::env::VarError>,
) -> std::result::Result<bool, String> {
    match r {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(raw)) => {
            Err(format!("{name}={raw:?} is not valid UTF-8"))
        }
        Ok(v) => match v.as_str() {
            "" | "0" => Ok(false),
            "1" => Ok(true),
            _ => Err(format!("{name}={v:?} must be unset, \"\", \"0\" or \"1\"")),
        },
    }
}

/// Strict `ERALLM_METAL_V2_FUSED_FLOOR` parse (see [`parse_strict_flag`]).
pub(crate) fn parse_v2_fused_floor(get: EnvGet<'_>) -> Result<bool> {
    parse_strict_flag(ENV_V2_FUSED_FLOOR, get(ENV_V2_FUSED_FLOOR))
        .map_err(erallm_runtime::RuntimeError::Config)
}

/// Validated Wave 6B opt-in switches captured once at preflight (no post-load env re-read).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wave6bEnvCfg {
    pub v2_fused_floor: bool,
    pub lm_argmax: bool,
    /// Wave 6C `ERALLM_METAL_WAVE6_HC_PF=1` (model / env prerequisites checked at open by `w6c_open_check`).
    pub hc_pf: bool,
    /// Wave 6E-1 `ERALLM_METAL_WAVE6_QSA_MASKED=1` (env conflicts rejected here; shape / bounds at open).
    pub qsa_masked: bool,
    /// Wave 6G-1 `ERALLM_METAL_WAVE6_GDN_WY=1` (env conflicts rejected here; shape / bounds at open).
    pub gdn_wy: bool,
    /// Wave 6H `ERALLM_METAL_WAVE6_DECODE=1` (env conflicts rejected here; shape / bounds at open).
    pub decode: bool,
    /// Wave 6L-2 `ERALLM_METAL_WAVE6_DECODE_MMA=1` (only with `decode`; selects the MMA8 K6 kernels at open).
    pub decode_mma: bool,
    /// Wave 6I-1 `ERALLM_METAL_WAVE6_MPS_PF=1` (env conflicts rejected here; shape / bounds at open).
    pub mps_pf: bool,
}

/// Load-time validation of the Wave 6B toggles owned outside `SpecEnvConfig` (`ERALLM_METAL_V2_FUSED_FLOOR`, and on
/// macOS `ERALLM_METAL_WAVE6_LM_ARGMAX`), plus the Wave 6C `ERALLM_METAL_WAVE6_HC_PF`: rejects malformed values and
/// `Q38_LMH=dense|frt1` conflicts before files/locks.
pub(crate) fn preflight_wave6b_env(get: EnvGet<'_>) -> Result<Wave6bEnvCfg> {
    let v2_fused_floor = parse_v2_fused_floor(get)?;
    #[cfg(target_os = "macos")]
    let lm_argmax = {
        let on =
            crate::lmf1::lm_argmax_from_env(get).map_err(erallm_runtime::RuntimeError::Config)?;
        if on {
            if let Ok(lmh) = get("Q38_LMH") {
                if lmh == "dense" || lmh == "frt1" {
                    return Err(erallm_runtime::RuntimeError::Config(format!(
                        "{}=1 conflicts with Q38_LMH={lmh:?}: fused STQ-K6 lm_head is required",
                        crate::lmf1::ENV_WAVE6_LM_ARGMAX
                    )));
                }
            }
        }
        on
    };
    #[cfg(not(target_os = "macos"))]
    let lm_argmax = false;
    let hc_pf = parse_strict_flag(ENV_WAVE6_HC_PF, get(ENV_WAVE6_HC_PF))
        .map_err(erallm_runtime::RuntimeError::Config)?;
    #[cfg(target_os = "macos")]
    let qsa_masked = crate::qsa::wave6e::preflight_env(get, crate::prefill::prefill_pf_latched())
        .map_err(erallm_runtime::RuntimeError::Config)?;
    #[cfg(not(target_os = "macos"))]
    let qsa_masked = parse_strict_flag(ENV_WAVE6_QSA_MASKED, get(ENV_WAVE6_QSA_MASKED))
        .map_err(erallm_runtime::RuntimeError::Config)?;
    #[cfg(target_os = "macos")]
    let gdn_wy = crate::gdn_wy::preflight_env(get, crate::prefill::prefill_pf_latched())
        .map_err(erallm_runtime::RuntimeError::Config)?;
    #[cfg(not(target_os = "macos"))]
    let gdn_wy = parse_strict_flag(ENV_WAVE6_GDN_WY, get(ENV_WAVE6_GDN_WY))
        .map_err(erallm_runtime::RuntimeError::Config)?;
    #[cfg(target_os = "macos")]
    let (decode, decode_mma) = {
        let w6h = crate::stq_kern::wave6h_cfg::preflight(get)?;
        (w6h.decode, w6h.mma)
    };
    #[cfg(not(target_os = "macos"))]
    let (decode, decode_mma) = {
        let flag =
            |k: &str| parse_strict_flag(k, get(k)).map_err(erallm_runtime::RuntimeError::Config);
        (
            flag("ERALLM_METAL_WAVE6_DECODE")?,
            flag("ERALLM_METAL_WAVE6_DECODE_MMA")?,
        )
    };
    if decode_mma && !decode {
        return Err(erallm_runtime::RuntimeError::Config(
            "ERALLM_METAL_WAVE6_DECODE_MMA=1 requires ERALLM_METAL_WAVE6_DECODE=1".into(),
        ));
    }
    if decode {
        let _ = resolve_metal_dyn_c_csv(true, true, METAL_DYN_C_35B_W6H_CSV, get("Q38_DYN_C"))?;
    }
    #[cfg(target_os = "macos")]
    let mps_pf = crate::mps_pf::preflight_env(get, hc_pf, crate::prefill::prefill_pf_latched())
        .map_err(erallm_runtime::RuntimeError::Config)?;
    #[cfg(not(target_os = "macos"))]
    let mps_pf = parse_strict_flag(ENV_WAVE6_MPS_PF, get(ENV_WAVE6_MPS_PF))
        .map_err(erallm_runtime::RuntimeError::Config)?;
    Ok(Wave6bEnvCfg {
        decode,
        decode_mma,
        v2_fused_floor,
        lm_argmax,
        hc_pf,
        qsa_masked,
        gdn_wy,
        mps_pf,
    })
}

#[cfg(target_os = "macos")]
impl Wave6bEnvCfg {
    /// The validated Wave 6H toggles of this open (threaded explicitly; never latched process-wide).
    pub(crate) fn w6h(&self) -> crate::stq_kern::wave6h_cfg::Wave6hCfg {
        crate::stq_kern::wave6h_cfg::Wave6hCfg {
            decode: self.decode,
            mma: self.decode_mma,
        }
    }
}

/// Rejects an inactive `ERALLM_METAL_WAVE6_LM_ARGMAX=1` when head selection could not run fused STQ-K6.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_wave6b_lm_head(lm_argmax: bool, stq_lm_argmax_active: bool) -> Result<()> {
    if lm_argmax && !stq_lm_argmax_active {
        return Err(erallm_runtime::RuntimeError::Config(
            "ERALLM_METAL_WAVE6_LM_ARGMAX=1 requires an active STQ-K6 lm_head (incompatible with dense/non-STQ head)"
                .into(),
        ));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub(crate) fn check_wave6b_lm_head(lm_argmax: bool, lmh: Option<&crate::lmf1::Lm>) -> Result<()> {
    validate_wave6b_lm_head(
        lm_argmax,
        matches!(lmh, Some(crate::lmf1::Lm::Stq(h)) if h.has_lm_argmax()),
    )
}

/// Validates checkpoint STQ-K6 `lm_head` rate and geometry from metadata BEFORE GPU load or locks, so non-K6 or
/// oversized checkpoints return `RuntimeError::Config` instead of panicking into `RuntimeError::Runtime`.
#[cfg(target_os = "macos")]
pub(crate) fn preflight_wave6b_lm_head_metadata<'a, M>(
    lm_argmax: bool,
    base: &'a M,
    d: usize,
    v: usize,
    get: impl Fn(&'a M, &str) -> Option<super::open_guards::TensorShapeDesc<'a>>,
) -> Result<()> {
    if !lm_argmax {
        return Ok(());
    }
    let Some(ti) = get(base, "language_model.lm_head.trellis") else {
        return Err(erallm_runtime::RuntimeError::Config(format!(
            "{}=1 requires an STQ-K6 lm_head (missing 'language_model.lm_head.trellis')",
            crate::lmf1::ENV_WAVE6_LM_ARGMAX
        )));
    };
    let (Some(ui), Some(vi)) = (
        get(base, "language_model.lm_head.suh"),
        get(base, "language_model.lm_head.svh"),
    ) else {
        return Err(erallm_runtime::RuntimeError::Config(format!(
            "{}=1 requires STQ-K6 lm_head suh/svh tensors",
            crate::lmf1::ENV_WAVE6_LM_ARGMAX
        )));
    };
    let (_, _, k, n, rate_n) = crate::stq::validate_dense_stq_tensor(
        "language_model.lm_head",
        ti.dtype,
        ti.shape,
        ti.byte_len as u64,
        ui.dtype,
        ui.shape,
        ui.byte_len as u64,
        vi.dtype,
        vi.shape,
        vi.byte_len as u64,
        Some((d, v)),
        true,
    )
    .map_err(erallm_runtime::RuntimeError::Config)?;
    crate::lmf1::validate_lm_argmax_shape(k, n, rate_n)
        .map_err(erallm_runtime::RuntimeError::Config)
}

#[cfg(target_os = "macos")]
pub(crate) fn query_gdn_prefill_pipeline(model: &crate::run::Model) -> bool {
    let gdn_pf_name = if crate::prefill::prefill_pf_on() {
        "k_gdn_prefill_pf_fp32_r4"
    } else {
        "k_gdn_prefill_m32_fp32_r4"
    };
    metal::objc::rc::autoreleasepool(|| {
        let cb = model.q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        let ok = crate::eng::Enc::new(e, &model.k).has_kernel(gdn_pf_name);
        e.end_encoding();
        ok
    })
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn metal_env_from_env() -> Result<(MetalSpecEnvConfig, Wave6bEnvCfg)> {
    let w6b = preflight_wave6b_env(&|k| std::env::var(k))?;
    Ok((MetalSpecEnvConfig::from_env(&METAL_SPEC_ENV_NAMES)?, w6b))
}

/// Metal `Auto` width strategy for `mtp_max_drafts` (`ERALLM_METAL_MTP_MAX_DRAFTS`): `<= 2` or heads without
/// `p_hat` confidence output (e.g. `L38`, R1-M2) keep [`AutoWidthStrategy::MetalBaselineMtpFloor`]
/// (`w >= 1 + mtp_count`); `> 2` with `p_hat` selects [`AutoWidthStrategy::V2AllWidths`] so Dinkelbach picks
/// `w in 1..=6` from `p_hat[..5]`, or [`AutoWidthStrategy::V2FusedMtpFloor`] (`w >= 2` while MTP drafts exist) when
/// `fused_floor` (`ERALLM_METAL_V2_FUSED_FLOOR=1`).
pub(crate) fn metal_width_strategy(
    mtp_max_drafts: usize,
    has_phat: bool,
    fused_floor: bool,
) -> AutoWidthStrategy {
    if mtp_max_drafts > 2 && has_phat {
        if fused_floor {
            AutoWidthStrategy::V2FusedMtpFloor
        } else {
            AutoWidthStrategy::V2AllWidths
        }
    } else {
        AutoWidthStrategy::MetalBaselineMtpFloor
    }
}

/// Construct shared Layer-1 [`SpecController`] and [`HybridPrefixCache`] with Metal cost priors.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_metal_session_parts(
    env_cfg: MetalSpecEnvConfig,
    has_mtp: bool,
    can_mx_dc: bool,
    max_seq: usize,
    dyn_c_csv: &str,
    mtp_max_drafts: usize,
    has_phat: bool,
    fused_floor: bool,
) -> (SpecController, HybridPrefixCache<MetalPrefixSnapshot>) {
    let prior = dinkelbach_from_csv(dyn_c_csv, METAL_DYN_C_35B, METAL_PLD_Q);
    let prefix_cache = HybridPrefixCache::new(
        env_cfg.prefix_cache_enabled(),
        env_cfg.prefix_cache_max_bytes,
        env_cfg.min_prefix_len,
    );
    let ctrl = SpecController::new(
        SpecControllerConfig {
            env_cfg,
            has_mtp,
            can_spec_verify: can_mx_dc,
            max_seq,
            prior_costs: prior.step_costs,
            default_pld_q: METAL_PLD_Q,
            width_strategy: metal_width_strategy(mtp_max_drafts, has_phat, fused_floor),
        },
        metal_contention_tracker(),
    );
    (ctrl, prefix_cache)
}

/// Synchronization state between `mt.layer` KV cache, `s.h[0]`, and `pending_drafts`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MtpSeedState {
    /// MTP KV covers `[0..pos)` and `pending_drafts` is ready (or MTP is absent).
    Ready,
    /// MTP KV covers `[0..pos-1)` and `s.h[0]` holds trunk `h_{pos-1}` (after prefill or `Logits` step).
    NeedsLayerAndDraft,
    /// MTP KV covers `[0..pos)` and `s.h[0]` holds MTP output for `(h_{pos-1}, t_pos)` (after serial `w=1` step).
    NeedsDraftOnly,
}

/// Planned action for an `Mtp2Only` greedy step (M4b).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mtp2GreedyAction {
    /// Reuse already-cached `d1` directly without calling `seed_mtp_if_needed`.
    ReuseCached(u32),
    /// Seed MTP (`NeedsLayerAndDraft` / `NeedsDraftOnly`) to compute `d1` before running `w = 2`.
    SeedThenRun,
    /// `Ready` with no valid cached draft: fall back cleanly to serial `w = 1`.
    SerialFallback,
}

/// Decide whether `Mtp2Only` greedy decode reuses a cached draft from the previous `run_mtp2_spec`
/// round (both accept and reject leave `Ready` + `[next_d1]`) or must seed MTP first (M4b).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn plan_mtp2_greedy_action(
    seed_state: MtpSeedState,
    pending_drafts: &[u32],
) -> Mtp2GreedyAction {
    match seed_state {
        MtpSeedState::Ready => match pending_drafts.first().copied() {
            Some(d1) => Mtp2GreedyAction::ReuseCached(d1),
            None => Mtp2GreedyAction::SerialFallback,
        },
        MtpSeedState::NeedsLayerAndDraft | MtpSeedState::NeedsDraftOnly => {
            Mtp2GreedyAction::SeedThenRun
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "spec_runtime_kprof.rs"]
mod kprof;

#[cfg(all(test, target_os = "macos"))]
#[path = "spec_runtime_pfprof.rs"]
mod pfprof;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m4b_mtp2_reuses_ready_draft_across_accept_reject_and_logits_transition() {
        let mut seed_state = MtpSeedState::NeedsLayerAndDraft;
        let mut pending: Vec<u32> = Vec::new();
        assert_eq!(
            plan_mtp2_greedy_action(seed_state, &pending),
            Mtp2GreedyAction::SeedThenRun
        );
        seed_state = MtpSeedState::Ready;
        pending = vec![202];
        assert_eq!(
            plan_mtp2_greedy_action(seed_state, &pending),
            Mtp2GreedyAction::ReuseCached(202)
        );
        pending = vec![303];
        assert_eq!(
            plan_mtp2_greedy_action(seed_state, &pending),
            Mtp2GreedyAction::ReuseCached(303)
        );
        seed_state = MtpSeedState::NeedsLayerAndDraft;
        pending.clear();
        assert_eq!(
            plan_mtp2_greedy_action(seed_state, &pending),
            Mtp2GreedyAction::SeedThenRun
        );
        seed_state = MtpSeedState::Ready;
        pending = vec![404];
        assert_eq!(
            plan_mtp2_greedy_action(seed_state, &pending),
            Mtp2GreedyAction::ReuseCached(404)
        );
        pending.clear();
        assert_eq!(
            plan_mtp2_greedy_action(seed_state, &pending),
            Mtp2GreedyAction::SerialFallback
        );
    }

    #[test]
    fn m2_context_limit_error_does_not_mutate_anchor_or_mtp_state() {
        use super::super::guards::check_decode_context_fits;

        let cfg = MetalSpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |_| None).unwrap();
        let (mut rt, _) = build_metal_session_parts(
            cfg,
            true,
            true,
            128,
            "10.10,12.10,14.20,17.20,19.10,20.40",
            2,
            true,
            false,
        );
        rt.pld.observe(&[10, 20, 30, 40, 50, 99, 10, 20]);
        rt.pld_needs_anchor = true;
        let mut seed_state = MtpSeedState::NeedsLayerAndDraft;

        let mut attempt_decode = |c_val: usize, pos_val: usize, tok: u32| -> Result<()> {
            check_decode_context_fits(c_val, pos_val, 4096, 4160)?;
            rt.observe_anchor_if_needed(tok);
            seed_state = MtpSeedState::Ready;
            Ok(())
        };
        assert!(attempt_decode(4096, 4096, 30).is_err());
        assert!(rt.pld_needs_anchor);
        assert_eq!(seed_state, MtpSeedState::NeedsLayerAndDraft);
        assert_eq!(rt.pld.extend(&[30], 3), Vec::<u32>::new());
        assert_eq!(
            metal_width_strategy(2, true, false),
            AutoWidthStrategy::MetalBaselineMtpFloor
        );
        assert_eq!(
            metal_width_strategy(5, true, false),
            AutoWidthStrategy::V2AllWidths
        );
        // R1-M2: heads without `p_hat` (e.g. L38) keep MetalBaselineMtpFloor so pending drafts are not discarded.
        assert_eq!(
            metal_width_strategy(5, false, false),
            AutoWidthStrategy::MetalBaselineMtpFloor
        );
    }

    #[test]
    fn wave6b_v2_fused_floor_env_is_strict_and_selects_floor_strategy() {
        let env = |v: Option<&'static str>| {
            move |k: &str| match (k, v) {
                (ENV_V2_FUSED_FLOOR, Some(s)) => Ok(s.to_string()),
                _ => Err(std::env::VarError::NotPresent),
            }
        };
        assert!(!parse_v2_fused_floor(&env(None)).unwrap());
        assert!(!parse_v2_fused_floor(&env(Some(""))).unwrap());
        assert!(!parse_v2_fused_floor(&env(Some("0"))).unwrap());
        assert!(parse_v2_fused_floor(&env(Some("1"))).unwrap());
        for bad in ["2", "true", "on", "yes", "01", "-1", "1x", " 1", "0 "] {
            let e = parse_v2_fused_floor(&env(Some(bad)))
                .unwrap_err()
                .to_string();
            assert!(e.contains(ENV_V2_FUSED_FLOOR), "{bad}: {e}");
            assert!(preflight_wave6b_env(&env(Some(bad))).is_err());
        }
        assert!(preflight_wave6b_env(&env(Some("1"))).is_ok());
        assert!(preflight_wave6b_env(&env(None)).is_ok());
        // Off: the V2AllWidths / MetalBaselineMtpFloor selection is byte-for-byte the pre-Wave-6B mapping.
        for (drafts, phat) in [(1, true), (2, true), (5, false), (3, true), (5, true)] {
            let off = metal_width_strategy(drafts, phat, false);
            let on = metal_width_strategy(drafts, phat, true);
            if drafts > 2 && phat {
                assert_eq!(off, AutoWidthStrategy::V2AllWidths);
                assert_eq!(on, AutoWidthStrategy::V2FusedMtpFloor);
            } else {
                assert_eq!(off, AutoWidthStrategy::MetalBaselineMtpFloor);
                assert_eq!(on, AutoWidthStrategy::MetalBaselineMtpFloor);
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn wave6b_lm_argmax_env_is_validated_at_preflight_and_rejects_non_stq_heads() {
        let env = |lm: &'static str, q38_lmh: Option<&'static str>| {
            move |k: &str| match (k, q38_lmh) {
                (crate::lmf1::ENV_WAVE6_LM_ARGMAX, _) => Ok(lm.to_string()),
                ("Q38_LMH", Some(v)) => Ok(v.to_string()),
                _ => Err(std::env::VarError::NotPresent),
            }
        };
        assert!(!preflight_wave6b_env(&env("", None)).unwrap().lm_argmax);
        assert!(
            !preflight_wave6b_env(&env("0", Some("dense")))
                .unwrap()
                .lm_argmax
        );
        assert!(preflight_wave6b_env(&env("1", None)).unwrap().lm_argmax);
        for conflict in ["dense", "frt1"] {
            let e = preflight_wave6b_env(&env("1", Some(conflict)))
                .unwrap_err()
                .to_string();
            assert!(
                e.contains(crate::lmf1::ENV_WAVE6_LM_ARGMAX) && e.contains(conflict),
                "{conflict}: {e}"
            );
        }
        for bad in ["2", "true", "on"] {
            let e = preflight_wave6b_env(&env(bad, None))
                .unwrap_err()
                .to_string();
            assert!(e.contains(crate::lmf1::ENV_WAVE6_LM_ARGMAX), "{bad}: {e}");
        }
        assert!(validate_wave6b_lm_head(false, false).is_ok());
        assert!(validate_wave6b_lm_head(true, true).is_ok());
        assert!(validate_wave6b_lm_head(true, false).is_err());
        // Pre-validated fused_floor flows directly into session parts without re-reading env.
        let cfg = MetalSpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |_| None).unwrap();
        let (mut rt_on, _) = build_metal_session_parts(
            cfg.clone(),
            true,
            true,
            128,
            "10.10,12.10,14.20,17.20,19.10,20.40",
            5,
            true,
            true,
        );
        let (mut rt_off, _) = build_metal_session_parts(
            cfg,
            true,
            true,
            128,
            "10.10,12.10,14.20,17.20,19.10,20.40",
            5,
            true,
            false,
        );
        rt_on.pending_drafts = vec![42];
        rt_on.pending_probs = vec![0.01];
        rt_off.pending_drafts = vec![42];
        rt_off.pending_probs = vec![0.01];
        assert_eq!(rt_on.build_candidates(10, 1000, 6), vec![10, 42]);
        assert_eq!(rt_off.build_candidates(10, 1000, 6), vec![10]);
        // Metadata preflight: rejects missing STQ trellis, non-K6 rate (K4=64), and oversized K6 trellis as Config.
        use super::super::open_guards::TensorShapeDesc;
        let check_meta = |lm_on: bool, d: usize, v: usize, rate_n: Option<usize>| {
            let t_shape = [d / 16, v / 16, rate_n.unwrap_or(0)];
            let u_shape = [d];
            let v_shape = [v];
            let t_bytes = rate_n.map(|r| (d / 16) * (v / 16) * r * 2).unwrap_or(0);
            preflight_wave6b_lm_head_metadata(lm_on, &(), d, v, |_, k| match k {
                "language_model.lm_head.trellis" if rate_n.is_some() => Some(TensorShapeDesc {
                    dtype: "U16",
                    shape: &t_shape,
                    byte_len: t_bytes,
                }),
                "language_model.lm_head.suh" if rate_n.is_some() => Some(TensorShapeDesc {
                    dtype: "F16",
                    shape: &u_shape,
                    byte_len: d * 2,
                }),
                "language_model.lm_head.svh" if rate_n.is_some() => Some(TensorShapeDesc {
                    dtype: "F16",
                    shape: &v_shape,
                    byte_len: v * 2,
                }),
                _ => None,
            })
        };
        assert!(check_meta(false, 2048, 248_320, None).is_ok());
        assert!(check_meta(true, 2048, 248_320, Some(96)).is_ok());
        assert!(matches!(
            check_meta(true, 2048, 248_320, None),
            Err(erallm_runtime::RuntimeError::Config(_))
        ));
        assert!(matches!(
            check_meta(true, 2048, 248_320, Some(64)),
            Err(erallm_runtime::RuntimeError::Config(_))
        ));
        assert!(matches!(
            check_meta(true, 32_768, 1_048_576, Some(96)),
            Err(erallm_runtime::RuntimeError::Config(_))
        ));
    }

    #[test]
    fn wave6k2_metal_dyn_c_priors_select_w6h_35b_only_when_unset() {
        let base = "10.10,12.10,14.20,17.20,19.10,20.40";
        let miss = || Err(std::env::VarError::NotPresent);
        assert_eq!(
            resolve_metal_dyn_c_csv(true, false, base, miss()).unwrap(),
            base
        );
        assert_eq!(
            resolve_metal_dyn_c_csv(true, false, base, Ok("bad".into())).unwrap(),
            base
        );
        assert_eq!(
            resolve_metal_dyn_c_csv(true, true, base, miss()).unwrap(),
            METAL_DYN_C_35B_W6H_CSV
        );
        assert_eq!(
            dinkelbach_from_csv(
                &resolve_metal_dyn_c_csv(true, true, base, miss()).unwrap(),
                METAL_DYN_C_35B,
                METAL_PLD_Q
            )
            .step_costs,
            METAL_DYN_C_35B_W6H
        );
        assert_eq!(
            resolve_metal_dyn_c_csv(false, true, "18.91,21.77,24.44,30.19,33.47,34.89", miss())
                .unwrap(),
            "18.91,21.77,24.44,30.19,33.47,34.89"
        );
        assert_eq!(
            resolve_metal_dyn_c_csv(true, true, base, Ok("9,10,11,12,13,14".into())).unwrap(),
            "9,10,11,12,13,14"
        );
        for bad in [
            "",
            "bad",
            "   ",
            "1,2,3,4,5",
            "1,2,3,4,5,6,bad",
            "1,2,3,4,5,6,7",
            "1,2,3,4,5,0",
            "1,2,3,4,5,-1",
            "1,2,3,4,5,inf",
            "1,2,3,4,5,NaN",
        ] {
            assert!(
                matches!(
                    resolve_metal_dyn_c_csv(true, true, base, Ok(bad.into())),
                    Err(erallm_runtime::RuntimeError::Config(_))
                ),
                "expected Config error for Q38_DYN_C={bad:?}"
            );
            assert!(
                matches!(
                    resolve_metal_dyn_c_csv(false, true, base, Ok(bad.into())),
                    Err(erallm_runtime::RuntimeError::Config(_))
                ),
                "125B must also reject Q38_DYN_C={bad:?}"
            );
        }
        for bad_pf in ["", "bad"] {
            assert!(matches!(
                preflight_wave6b_env(&|k| match k {
                    "ERALLM_METAL_WAVE6_DECODE" => Ok("1".into()),
                    "Q38_DYN_C" => Ok(bad_pf.into()),
                    _ => Err(std::env::VarError::NotPresent),
                }),
                Err(erallm_runtime::RuntimeError::Config(_))
            ));
        }
    }

    #[test]
    fn wave6l2_decode_mma_without_decode_is_a_config_error_on_every_target() {
        let env = |decode: Option<&'static str>| {
            move |k: &str| match (k, decode) {
                ("ERALLM_METAL_WAVE6_DECODE_MMA", _) => Ok("1".to_string()),
                ("ERALLM_METAL_WAVE6_DECODE", Some(v)) => Ok(v.to_string()),
                _ => Err(std::env::VarError::NotPresent),
            }
        };
        for decode in [None, Some(""), Some("0")] {
            let r = preflight_wave6b_env(&env(decode));
            assert!(
                matches!(&r, Err(erallm_runtime::RuntimeError::Config(m))
                    if m.contains("ERALLM_METAL_WAVE6_DECODE_MMA=1 requires")),
                "DECODE={decode:?}: {r:?}"
            );
        }
        let on = preflight_wave6b_env(&env(Some("1"))).unwrap();
        assert!(on.decode && on.decode_mma);
    }
}
