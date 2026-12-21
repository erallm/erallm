//! Metal-specific speculative decoding helpers (`MtpSeedState`, `Mtp2GreedyAction`, Metal
//! step-cost priors) delegating all control & state-machine logic to Layer-1
//! [`erallm_runtime::engine::SpecController`] (ADR-0004).

use std::sync::{Arc, OnceLock};

#[cfg(target_os = "macos")]
pub(crate) use erallm_runtime::engine::SpecWidthPolicy;
#[cfg(any(target_os = "macos", test))]
pub(crate) use erallm_runtime::engine::METAL_SPEC_ENV_NAMES;
pub(crate) use erallm_runtime::engine::{
    dinkelbach_from_csv, AutoWidthStrategy, ContentionRegistry, ContentionTracker,
    HybridPrefixCache, SpecController, SpecControllerConfig, SpecEnvConfig as MetalSpecEnvConfig,
};
use erallm_runtime::Result;

use super::prefix::MetalPrefixSnapshot;

/// Default Metal step cost table for Qwen4-35B-A3B (`w = 1..=6`, ms; mirrors `ModelCfg::default_dyn_c()`).
pub(crate) const METAL_DYN_C_35B: [f64; 6] = [10.10, 12.10, 14.20, 17.20, 19.10, 20.40];
/// Wave 6H/6K/6L-2 Metal step cost priors for Qwen4-35B-A3B (`w = 1..=6`, ms; used when
/// `ERALLM_METAL_WAVE6_DECODE=1` and `Q38_DYN_C` is unset). Wave 6K-2 M4 Max costs `[8.90, 11.60, 14.30, 16.70,
/// 18.80, 20.80]` scaled by the Wave 6L-2 step ratios `[0.963, 0.944, 0.932, 0.920, 0.915, 0.900]` (ABBA kprof at
/// ctx 4096 vs 77569bf, QSA + PLE kernels, normalized by the unchanged-kernel time; host load1 30-50, ~630 MHz).
#[cfg(test)]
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

/// Tri-state toggle for promoted Wave 6 Metal optimizations:
/// unset / `""` -> `Auto` (enable when checkpoint and env prerequisites are met, else fall back cleanly);
/// `"0"` -> `Off` (forced off);
/// `"1"` -> `On` (forced on; fail closed with `RuntimeError::Config` if any prerequisite is unmet).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Tri {
    #[default]
    Auto,
    Off,
    On,
}

/// Strict tri-state toggle parse: unset / `""` = `Auto`, `"0"` = `Off`, `"1"` = `On`; any other value
/// (including whitespace-padded or non-UTF-8 values) is an explicit error, never warn-and-ignore.
pub(crate) fn parse_tri_flag(
    name: &str,
    r: std::result::Result<String, std::env::VarError>,
) -> std::result::Result<Tri, String> {
    match r {
        Err(std::env::VarError::NotPresent) => Ok(Tri::Auto),
        Err(std::env::VarError::NotUnicode(raw)) => {
            Err(format!("{name}={raw:?} is not valid UTF-8"))
        }
        Ok(v) => match v.as_str() {
            "" => Ok(Tri::Auto),
            "0" => Ok(Tri::Off),
            "1" => Ok(Tri::On),
            _ => Err(format!("{name}={v:?} must be unset, \"\", \"0\" or \"1\"")),
        },
    }
}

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

/// Validated Wave 6B / prefill switches captured once at preflight (no post-load env re-read).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wave6bEnvCfg {
    pub v2_fused_floor: bool,
    /// Wave 6B `ERALLM_METAL_WAVE6_LM_ARGMAX` (`Auto` default on eligible STQ-K6 `lm_head`, `Off`, `On`).
    pub lm_argmax: Tri,
    /// Wave 2 `ERALLM_METAL_PREFILL_MOE_HALF` (`Auto` default on eligible STQ, `Off`, `On`).
    pub moe_half: Tri,
    /// Wave 6A `ERALLM_METAL_WAVE6_PF_MOE2048` (`Auto` default on eligible STQ, `Off`, `On`).
    pub pf_moe2048: Tri,
    /// Wave 6D `ERALLM_METAL_WAVE6_MOE_SMAT` (`Auto` default on eligible STQ, `Off`, `On`).
    pub moe_smat: Tri,
    /// Wave 6C `ERALLM_METAL_WAVE6_HC_PF` (`Auto` default on eligible STQ, `Off`, `On`).
    pub hc_pf: Tri,
    /// Wave 6E-1 `ERALLM_METAL_WAVE6_QSA_MASKED` (`Auto` default on eligible STQ, `Off`, `On`).
    pub qsa_masked: Tri,
    /// Wave 6G-1 `ERALLM_METAL_WAVE6_GDN_WY` (`Auto` default on eligible STQ, `Off`, `On`).
    pub gdn_wy: Tri,
    /// Wave 6H `ERALLM_METAL_WAVE6_DECODE` (`Auto` default on eligible STQ, `Off`, `On`).
    pub decode: Tri,
    /// Wave 6L-2 `ERALLM_METAL_WAVE6_DECODE_MMA=1` (only with explicit `decode == Tri::On`; selects MMA8 K6 kernels).
    pub decode_mma: bool,
    /// Wave 6I-1 `ERALLM_METAL_WAVE6_MPS_PF` (`Auto` default on eligible STQ, `Off`, `On`).
    pub mps_pf: Tri,
}

impl Wave6bEnvCfg {
    /// Synchronize the 7 tri-state prefill fields from a resolved [`super::prefill_auto::PrefillTri`].
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn sync_prefill(&mut self, tri: super::prefill_auto::PrefillTri) {
        self.moe_half = tri.moe_half;
        self.pf_moe2048 = tri.pf_moe2048;
        self.moe_smat = tri.moe_smat;
        self.hc_pf = tri.hc_pf;
        self.mps_pf = tri.mps_pf;
        self.gdn_wy = tri.gdn_wy;
        self.qsa_masked = tri.qsa_masked;
    }
}

/// Load-time validation of Wave 6B/6H/prefill toggles using an already-validated `PrefillTri`
/// (zero duplicate reads of the 7 prefill env vars).
pub(crate) fn preflight_wave6b_env_with_prefill(
    get: EnvGet<'_>,
    pf: super::prefill_auto::PrefillTri,
) -> Result<Wave6bEnvCfg> {
    let v2_fused_floor = parse_v2_fused_floor(get)?;
    #[cfg(target_os = "macos")]
    let lm_argmax = {
        let mode =
            crate::lmf1::lm_argmax_from_env(get).map_err(erallm_runtime::RuntimeError::Config)?;
        let lmh_conflict = get("Q38_LMH")
            .ok()
            .filter(|lmh| lmh == "dense" || lmh == "frt1");
        match (mode, lmh_conflict) {
            (Tri::On, Some(lmh)) => {
                return Err(erallm_runtime::RuntimeError::Config(format!(
                    "{}=1 conflicts with Q38_LMH={lmh:?}: fused STQ-K6 lm_head is required",
                    crate::lmf1::ENV_WAVE6_LM_ARGMAX
                )));
            }
            (Tri::Auto, Some(_)) => Tri::Off,
            (m, _) => m,
        }
    };
    #[cfg(not(target_os = "macos"))]
    let lm_argmax = Tri::Off;
    #[cfg(target_os = "macos")]
    let (decode, decode_mma) = {
        let w6h = crate::stq_kern::wave6h_cfg::preflight(get)?;
        (w6h.decode, w6h.mma)
    };
    #[cfg(not(target_os = "macos"))]
    let (decode, decode_mma) = {
        let decode = parse_tri_flag(
            "ERALLM_METAL_WAVE6_DECODE",
            get("ERALLM_METAL_WAVE6_DECODE"),
        )
        .map_err(erallm_runtime::RuntimeError::Config)?;
        let decode_mma = parse_strict_flag(
            "ERALLM_METAL_WAVE6_DECODE_MMA",
            get("ERALLM_METAL_WAVE6_DECODE_MMA"),
        )
        .map_err(erallm_runtime::RuntimeError::Config)?;
        (decode, decode_mma)
    };
    if decode_mma && decode != Tri::On {
        return Err(erallm_runtime::RuntimeError::Config(
            "ERALLM_METAL_WAVE6_DECODE_MMA=1 requires ERALLM_METAL_WAVE6_DECODE=1".into(),
        ));
    }
    let decode = match decode {
        Tri::Off => Tri::Off,
        Tri::On => {
            let _ = resolve_metal_dyn_c_csv(true, true, METAL_DYN_C_35B_W6H_CSV, get("Q38_DYN_C"))?;
            Tri::On
        }
        Tri::Auto => {
            if resolve_metal_dyn_c_csv(true, true, METAL_DYN_C_35B_W6H_CSV, get("Q38_DYN_C"))
                .is_ok()
            {
                Tri::Auto
            } else {
                Tri::Off
            }
        }
    };
    Ok(Wave6bEnvCfg {
        decode,
        decode_mma,
        v2_fused_floor,
        lm_argmax,
        moe_half: pf.moe_half,
        pf_moe2048: pf.pf_moe2048,
        moe_smat: pf.moe_smat,
        hc_pf: pf.hc_pf,
        qsa_masked: pf.qsa_masked,
        gdn_wy: pf.gdn_wy,
        mps_pf: pf.mps_pf,
    })
}

/// Load-time validation of the Wave 6B toggles owned outside `SpecEnvConfig` plus the 7 tri-state
/// Metal batched prefill switches: rejects malformed values and explicit `=1` conflicts before
/// files/locks, while `Tri::Auto` demotes cleanly to `Tri::Off` on incompatible env overrides.
#[cfg(test)]
pub(crate) fn preflight_wave6b_env(get: EnvGet<'_>) -> Result<Wave6bEnvCfg> {
    #[cfg(target_os = "macos")]
    let (latched_pf, mps_ok) = (
        crate::prefill::prefill_pf_latched(),
        crate::mps_pf::ffi::mps_classes_available(),
    );
    #[cfg(not(target_os = "macos"))]
    let (latched_pf, mps_ok) = (None, true);
    let pf = super::prefill_auto::preflight_tri_from_env(get, latched_pf, mps_ok)?;
    preflight_wave6b_env_with_prefill(get, pf)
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

/// Resolves tri-state `ERALLM_METAL_WAVE6_LM_ARGMAX` against checkpoint STQ-K6 `lm_head` metadata before GPU load:
/// `Off` -> `Ok(Tri::Off)`; `On` -> fail-closed `RuntimeError::Config` if ineligible; `Auto` -> `Ok(Tri::Auto)` iff
/// eligible else `Ok(Tri::Off)`. Preserving `Tri::Auto` lets pipeline build fall back gracefully on unsupported GPUs.
#[cfg(target_os = "macos")]
pub(crate) fn resolve_wave6b_lm_head_metadata<'a, M>(
    mode: Tri,
    base: &'a M,
    d: usize,
    v: usize,
    get: impl Fn(&'a M, &str) -> Option<super::open_guards::TensorShapeDesc<'a>>,
) -> Result<Tri> {
    match mode {
        Tri::Off => Ok(Tri::Off),
        Tri::On => preflight_wave6b_lm_head_metadata(true, base, d, v, get).map(|()| Tri::On),
        Tri::Auto => Ok(
            if preflight_wave6b_lm_head_metadata(true, base, d, v, get).is_ok() {
                Tri::Auto
            } else {
                Tri::Off
            },
        ),
    }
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
#[path = "spec_runtime_tests.rs"]
mod tests;
