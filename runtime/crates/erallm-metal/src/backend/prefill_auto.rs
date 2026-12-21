//! Tri-state `Auto`/`Off`/`On` resolution, bind/gate reconciliation, and adaptive default chunk
//! width (`1024`) for the Metal batched prefill stack (`MOE_HALF`, `PF_MOE2048`, `MOE_SMAT`,
//! `HC_PF`, `MPS_PF`, `GDN_WY`, `QSA_MASKED`). Captures all relevant env vars ONCE into an
//! immutable snapshot before any validation (zero TOCTOU). Under `Tri::Auto`, missing
//! prerequisites, incompatible overrides, or GPU compile/gate failures cascade cleanly to
//! `Tri::Off`; under `Tri::On`, every unmet prerequisite fails closed with `RuntimeError::Config`.

use std::env::VarError;

use erallm_runtime::{Result, RuntimeError};

use super::spec_runtime::{parse_strict_flag, parse_tri_flag, EnvGet, Tri, ENV_WAVE6_HC_PF};

/// Adaptive default Metal prefill chunk width when the batched prefill stack is active and no
/// explicit `ERALLM_METAL_PREFILL_M` / `--prefill-m` override was requested.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) const METAL_AUTO_PREFILL_M: usize = 1024;

pub(crate) const ENV_MOE_HALF: &str = "ERALLM_METAL_PREFILL_MOE_HALF";
pub(crate) const ENV_W6_PF_MOE2048: &str = "ERALLM_METAL_WAVE6_PF_MOE2048";
pub(crate) const ENV_W6D_MOE_SMAT: &str = "ERALLM_METAL_WAVE6_MOE_SMAT";
pub(crate) const ENV_WAVE6_MPS_PF: &str = "ERALLM_METAL_WAVE6_MPS_PF";
pub(crate) const ENV_W6G_GDN_WY: &str = "ERALLM_METAL_WAVE6_GDN_WY";
pub(crate) const ENV_W6E_QSA_MASKED: &str = "ERALLM_METAL_WAVE6_QSA_MASKED";

pub(super) const ENV_PREFILL_M: &str = "ERALLM_METAL_PREFILL_M";
pub(super) const ENV_TAIL_MERGE_MAX: &str = "ERALLM_METAL_TAIL_MERGE_MAX";
pub(super) const ENV_UNPACK_K6: &str = "ERALLM_METAL_PREFILL_UNPACK_K6";
pub(super) const ENV_W6_DENSE_SMEM: &str = "ERALLM_METAL_WAVE6_DENSE_SMEM";
pub(super) const ENV_W6D_K6_SMAT: &str = "ERALLM_METAL_WAVE6_K6_SMAT";

pub(super) const ENV_PREFILL_PF: &str = "Q38_PREFILL_PF";
pub(super) const ENV_FUSE: &str = "Q38_FUSE";
pub(super) const ENV_MEGA: &str = "Q38_MEGA";
pub(super) const ENV_GDN: &str = "Q38_GDN";
pub(super) const ENV_HC2: &str = "Q38_HC2";
pub(super) const ENV_HC2MMA: &str = "Q38_HC2MMA";
pub(super) const ENV_BMAX: &str = "Q38_BMAX";
pub(super) const ENV_QSA_TOPK: &str = "Q38_QSA_TOPK";
pub(super) const ENV_QSA_G: &str = "Q38_QSA_G";
pub(super) const ENV_KPROF_QSAG: &str = "Q38_KPROF_QSAG";
pub(super) const ENV_QSA_PF_UNION: &str = "ERALLM_METAL_QSA_PF_UNION";
pub(super) const ENV_QSA_DECODE_SPLIT: &str = "ERALLM_METAL_QSA_DECODE_SPLIT";
pub(super) const ENV_RTR_BF16: &str = "Q38_RTR_BF16";

/// Parsed `Q38_BMAX` captured once at preflight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ParsedBmax {
    Unset,
    Valid(usize),
    Invalid,
}

impl ParsedBmax {
    pub(crate) fn parse(raw: &std::result::Result<String, VarError>) -> Self {
        match raw {
            Err(VarError::NotPresent) => Self::Unset,
            Err(VarError::NotUnicode(_)) => Self::Invalid,
            Ok(s) if s.is_empty() => Self::Unset,
            Ok(s) => match s.parse::<usize>() {
                Ok(v) => Self::Valid(v),
                Err(_) => Self::Invalid,
            },
        }
    }

    pub(crate) fn is_invalid(self) -> bool {
        matches!(self, Self::Invalid)
    }

    pub(crate) fn raw_or_zero(self) -> usize {
        match self {
            Self::Unset | Self::Invalid => 0,
            Self::Valid(v) => v,
        }
    }
}

/// Validated tri-state modes for the 7 Metal batched prefill toggles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefillTri {
    pub moe_half: Tri,
    pub pf_moe2048: Tri,
    pub moe_smat: Tri,
    pub hc_pf: Tri,
    pub mps_pf: Tri,
    pub gdn_wy: Tri,
    pub qsa_masked: Tri,
}

impl PrefillTri {
    #[cfg(target_os = "macos")]
    pub(super) const fn all_off() -> Self {
        Self {
            moe_half: Tri::Off,
            pf_moe2048: Tri::Off,
            moe_smat: Tri::Off,
            hc_pf: Tri::Off,
            mps_pf: Tri::Off,
            gdn_wy: Tri::Off,
            qsa_masked: Tri::Off,
        }
    }

    /// Whether the 4 core batched-prefill stack switches needed for adaptive `1024` promotion are active.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn is_auto_stack_active(&self) -> bool {
        self.pf_moe2048 != Tri::Off
            && self.moe_smat != Tri::Off
            && self.hc_pf != Tri::Off
            && self.mps_pf != Tri::Off
    }

    /// Propagate `Off` ancestors down to `Auto` descendants while leaving explicit `On` intact.
    pub(crate) fn cascade_auto(&mut self) {
        if self.moe_half == Tri::Off && self.pf_moe2048 == Tri::Auto {
            self.pf_moe2048 = Tri::Off;
        }
        if self.pf_moe2048 == Tri::Off && self.moe_smat == Tri::Auto {
            self.moe_smat = Tri::Off;
        }
        if self.hc_pf == Tri::Off && self.mps_pf == Tri::Auto {
            self.mps_pf = Tri::Off;
        }
    }

    /// Demote all `Auto` prefill switches to `Off` (leaves explicit `On` untouched).
    pub(crate) fn demote_all_auto(&mut self) {
        for f in [
            &mut self.moe_half,
            &mut self.pf_moe2048,
            &mut self.moe_smat,
            &mut self.hc_pf,
            &mut self.mps_pf,
            &mut self.gdn_wy,
            &mut self.qsa_masked,
        ] {
            if *f == Tri::Auto {
                *f = Tri::Off;
            }
        }
    }

    /// On Recipe B (`zero_centred || raw_dense`), demote every `Auto` toggle cleanly to `Off`;
    /// explicit `Tri::On` stays intact for `recipe_b_guards` to reject.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn apply_recipe_b(&mut self, zero_centred: bool, raw_dense: bool) {
        if zero_centred || raw_dense {
            self.demote_all_auto();
        }
    }
}

fn env_is_zero(r: &std::result::Result<String, VarError>) -> bool {
    r.as_deref() == Ok("0")
}

fn env_mega_on(r: &std::result::Result<String, VarError>) -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::run::mega_flag(r.clone())
    }
    #[cfg(not(target_os = "macos"))]
    {
        r.as_deref().is_ok_and(|v| v != "0")
    }
}

fn env_gdn_non_fp32(r: &std::result::Result<String, VarError>) -> bool {
    matches!(r, Err(VarError::NotUnicode(_)))
        || r.as_deref().is_ok_and(|v| v != "f32r4" && v != "f32r8")
}

pub(super) fn parse_unpack_k6_flag(
    r: std::result::Result<String, VarError>,
) -> std::result::Result<bool, String> {
    #[cfg(target_os = "macos")]
    {
        let raw = crate::wave2::env_value(ENV_UNPACK_K6, r)?;
        crate::wave2::parse_flag(ENV_UNPACK_K6, raw.as_deref())
    }
    #[cfg(not(target_os = "macos"))]
    {
        parse_strict_flag(ENV_UNPACK_K6, r)
    }
}

struct EnvConflictFlags {
    pf_raw: std::result::Result<String, VarError>,
    bmax_raw: std::result::Result<String, VarError>,
    pf_disabled: bool,
    pf_latched_off: bool,
    fuse_off: bool,
    mega_on: bool,
    gdn_bad: bool,
    hc2mma_disabled: bool,
    bmax: ParsedBmax,
    rtr_bf16_off: bool,
}

impl EnvConflictFlags {
    fn read(get: EnvGet<'_>, latched_pf: Option<bool>) -> Self {
        let pf_raw = get(ENV_PREFILL_PF);
        let fuse_raw = get(ENV_FUSE);
        let mega_raw = get(ENV_MEGA);
        let gdn_raw = get(ENV_GDN);
        let hc2_raw = get(ENV_HC2);
        let hc2mma_raw = get(ENV_HC2MMA);
        let bmax_raw = get(ENV_BMAX);
        let rtr_raw = get(ENV_RTR_BF16);
        let pf_latched_off = latched_pf == Some(false);
        Self {
            pf_disabled: pf_latched_off || env_is_zero(&pf_raw),
            pf_latched_off,
            fuse_off: env_is_zero(&fuse_raw),
            mega_on: env_mega_on(&mega_raw),
            gdn_bad: env_gdn_non_fp32(&gdn_raw),
            hc2mma_disabled: env_is_zero(&hc2_raw)
                || matches!(hc2mma_raw.as_deref(), Ok("0" | "2")),
            bmax: ParsedBmax::parse(&bmax_raw),
            rtr_bf16_off: env_is_zero(&rtr_raw),
            pf_raw,
            bmax_raw,
        }
    }

    fn first_common_conflict(&self, name: &str) -> Option<String> {
        if self.pf_latched_off {
            return Some(format!(
                "{name}=1 requires batched prefill: this process already latched {ENV_PREFILL_PF}=0"
            ));
        }
        if self.pf_disabled {
            return Some(format!(
                "{name}=1 requires batched prefill ({ENV_PREFILL_PF}=0 disables it)"
            ));
        }
        if self.fuse_off {
            return Some(format!("{name}=1 requires fused kernels ({ENV_FUSE}=0)"));
        }
        if self.mega_on {
            return Some(format!("{name}=1 conflicts with {ENV_MEGA}"));
        }
        if self.gdn_bad {
            return Some(format!(
                "{name}=1 requires FP32 GDN state ({ENV_GDN} non-FP32)"
            ));
        }
        if self.bmax.is_invalid() {
            return Some(format!(
                "{name}=1 rejected malformed {ENV_BMAX}={:?}",
                self.bmax_raw
            ));
        }
        None
    }
}

fn check_explicit_ancestors(tri: &PrefillTri) -> Result<()> {
    if tri.pf_moe2048 == Tri::On && tri.moe_half == Tri::Off {
        return Err(RuntimeError::Config(format!(
            "{ENV_W6_PF_MOE2048}=1 requires {ENV_MOE_HALF}=1 (the Wave 6A MoE path is the FP16 MoE MMA)"
        )));
    }
    if tri.moe_smat == Tri::On && (tri.pf_moe2048 == Tri::Off || tri.moe_half == Tri::Off) {
        return Err(RuntimeError::Config(format!(
            "{ENV_W6D_MOE_SMAT}=1 requires {ENV_W6_PF_MOE2048}=1 and {ENV_MOE_HALF}=1 (it replaces the Wave 6A MoE MMA)"
        )));
    }
    if tri.mps_pf == Tri::On && tri.hc_pf == Tri::Off {
        return Err(RuntimeError::Config(format!(
            "{ENV_WAVE6_MPS_PF}=1 requires {ENV_WAVE6_HC_PF}=1 (HC2 MPS prefill shares k_hc_w6_wr_norm and tail < 64 path)"
        )));
    }
    Ok(())
}

/// Centralized pre-validation of live-or-latched `Q38_PREFILL_PF`, `Q38_FUSE`, `Q38_MEGA`,
/// `Q38_GDN`, malformed `Q38_BMAX`, and `Q38_HC2` / `Q38_HC2MMA=0|2` across all 7 toggles.
fn check_centralized_explicit_conflicts(tri: &PrefillTri, f: &EnvConflictFlags) -> Result<()> {
    for (mode, name) in [
        (tri.moe_half, ENV_MOE_HALF),
        (tri.pf_moe2048, ENV_W6_PF_MOE2048),
        (tri.moe_smat, ENV_W6D_MOE_SMAT),
        (tri.hc_pf, ENV_WAVE6_HC_PF),
        (tri.mps_pf, ENV_WAVE6_MPS_PF),
        (tri.gdn_wy, ENV_W6G_GDN_WY),
        (tri.qsa_masked, ENV_W6E_QSA_MASKED),
    ] {
        if mode == Tri::On {
            if let Some(msg) = f.first_common_conflict(name) {
                return Err(RuntimeError::Config(msg));
            }
        }
    }
    for (mode, name) in [(tri.hc_pf, ENV_WAVE6_HC_PF), (tri.mps_pf, ENV_WAVE6_MPS_PF)] {
        if mode == Tri::On && f.hc2mma_disabled {
            return Err(RuntimeError::Config(format!(
                "{name}=1 requires MMA8 HC2 weights ({ENV_HC2} != 0 and {ENV_HC2MMA} != 0/2)"
            )));
        }
    }
    Ok(())
}

fn gate_qsa_gdn_env(
    tri: &mut PrefillTri,
    get: EnvGet<'_>,
    latched_pf: Option<bool>,
    f: &EnvConflictFlags,
) -> Result<()> {
    let common_bad = f.pf_disabled || f.fuse_off || f.mega_on || f.gdn_bad || f.bmax.is_invalid();
    match tri.qsa_masked {
        Tri::Off => {}
        Tri::On => {
            #[cfg(target_os = "macos")]
            let _ = crate::qsa::wave6e::preflight_env(
                |k| {
                    if k == ENV_W6E_QSA_MASKED {
                        Ok("1".into())
                    } else {
                        get(k)
                    }
                },
                latched_pf,
            )
            .map_err(RuntimeError::Config)?;
        }
        Tri::Auto => {
            #[cfg(target_os = "macos")]
            let ok = !common_bad
                && !f.rtr_bf16_off
                && crate::qsa::wave6e::preflight_env(
                    |k| {
                        if k == ENV_W6E_QSA_MASKED {
                            Ok("1".into())
                        } else {
                            get(k)
                        }
                    },
                    latched_pf,
                )
                .is_ok();
            #[cfg(not(target_os = "macos"))]
            let ok = !(common_bad || f.rtr_bf16_off || get(ENV_QSA_PF_UNION).as_deref() == Ok("1"));
            if !ok {
                tri.qsa_masked = Tri::Off;
            }
        }
    }
    match tri.gdn_wy {
        Tri::Off => {}
        Tri::On => {
            #[cfg(target_os = "macos")]
            let _ = crate::gdn_wy::preflight_env(
                |k| {
                    if k == ENV_W6G_GDN_WY {
                        Ok("1".into())
                    } else {
                        get(k)
                    }
                },
                latched_pf,
            )
            .map_err(RuntimeError::Config)?;
        }
        Tri::Auto => {
            #[cfg(target_os = "macos")]
            let ok = !common_bad
                && !f.rtr_bf16_off
                && crate::gdn_wy::preflight_env(
                    |k| {
                        if k == ENV_W6G_GDN_WY {
                            Ok("1".into())
                        } else {
                            get(k)
                        }
                    },
                    latched_pf,
                )
                .is_ok();
            #[cfg(not(target_os = "macos"))]
            let ok = !(common_bad || f.rtr_bf16_off);
            if !ok {
                tri.gdn_wy = Tri::Off;
            }
        }
    }
    Ok(())
}

fn gate_hc_mps_moe_env(
    tri: &mut PrefillTri,
    get: EnvGet<'_>,
    latched_pf: Option<bool>,
    mps_classes_ok: bool,
    f: EnvConflictFlags,
) -> Result<()> {
    let common_bad = f.pf_disabled || f.fuse_off || f.mega_on || f.gdn_bad || f.bmax.is_invalid();
    let hc_bad = common_bad || f.hc2mma_disabled || f.rtr_bf16_off;
    #[cfg(target_os = "macos")]
    if tri.hc_pf == Tri::On {
        crate::hc2m16::wave6_hc_cfg::open_check_at(
            true,
            (2048, 256, 4),
            (64, 0),
            |k| get(k),
            latched_pf,
        )
        .map_err(RuntimeError::Config)?;
    }
    if tri.hc_pf == Tri::Auto && hc_bad && tri.mps_pf != Tri::On {
        tri.hc_pf = Tri::Off;
    }
    let k6_conflict = || {
        parse_strict_flag(ENV_W6D_K6_SMAT, get(ENV_W6D_K6_SMAT)).unwrap_or(true)
            || parse_unpack_k6_flag(get(ENV_UNPACK_K6)).unwrap_or(true)
            || parse_strict_flag(ENV_W6_DENSE_SMEM, get(ENV_W6_DENSE_SMEM)).unwrap_or(true)
    };
    match tri.mps_pf {
        Tri::Off => {}
        Tri::On => {
            if !mps_classes_ok {
                return Err(RuntimeError::Config(format!(
                    "{ENV_WAVE6_MPS_PF}=1 requires MetalPerformanceShaders framework (MPSMatrix* classes unavailable)"
                )));
            }
            #[cfg(target_os = "macos")]
            let _ = crate::mps_pf::preflight_env(
                |k| {
                    if k == ENV_WAVE6_MPS_PF {
                        Ok("1".into())
                    } else {
                        get(k)
                    }
                },
                tri.hc_pf != Tri::Off,
                latched_pf,
            )
            .map_err(RuntimeError::Config)?;
        }
        Tri::Auto => {
            let ok = if tri.hc_pf == Tri::Off || !mps_classes_ok || hc_bad || k6_conflict() {
                false
            } else {
                #[cfg(target_os = "macos")]
                {
                    crate::mps_pf::preflight_env(
                        |k| {
                            if k == ENV_WAVE6_MPS_PF {
                                Ok("1".into())
                            } else {
                                get(k)
                            }
                        },
                        true,
                        latched_pf,
                    )
                    .is_ok()
                }
                #[cfg(not(target_os = "macos"))]
                {
                    true
                }
            };
            if !ok {
                tri.mps_pf = Tri::Off;
            }
        }
    }
    #[cfg(target_os = "macos")]
    if tri.pf_moe2048 == Tri::On || tri.moe_smat == Tri::On {
        let w6 = crate::wave2::Wave6aCfg {
            pf_moe2048: tri.pf_moe2048 != Tri::Off,
            dense_smem: false,
            w6d: crate::stq_kern::wave6d_cfg::Wave6dCfg {
                k6_smat: false,
                moe_smat: tri.moe_smat == Tri::On,
            },
            bmax_raw: None,
        };
        let _ = crate::wave2::w6_validate_pf(&w6, f.pf_raw, latched_pf)
            .map_err(RuntimeError::Config)?;
        crate::wave2::w6_validate_batch_env(&w6, 2, |k| get(k)).map_err(RuntimeError::Config)?;
        crate::wave2::parse_bmax(f.bmax_raw).map_err(RuntimeError::Config)?;
    }
    if tri.pf_moe2048 == Tri::Auto
        && (tri.moe_half == Tri::Off || common_bad || f.rtr_bf16_off)
        && tri.moe_smat != Tri::On
    {
        tri.pf_moe2048 = Tri::Off;
    }
    if tri.moe_smat == Tri::Auto
        && (tri.pf_moe2048 == Tri::Off || tri.moe_half == Tri::Off || common_bad || f.rtr_bf16_off)
    {
        tri.moe_smat = Tri::Off;
    }
    if tri.moe_half == Tri::Auto
        && tri.pf_moe2048 != Tri::On
        && tri.moe_smat != Tri::On
        && (common_bad || f.rtr_bf16_off)
    {
        tri.moe_half = Tri::Off;
    }
    Ok(())
}

/// Pure env preflight for the 7 tri-state Metal prefill toggles: rejects malformed/non-UTF-8
/// values and explicit `=1` ancestor/env conflicts before locks/files; demotes `Auto` cleanly.
pub(crate) fn preflight_tri_from_env(
    get: EnvGet<'_>,
    latched_pf: Option<bool>,
    mps_classes_ok: bool,
) -> Result<PrefillTri> {
    let parse = |name: &str| parse_tri_flag(name, get(name)).map_err(RuntimeError::Config);
    let mut tri = PrefillTri {
        moe_half: parse(ENV_MOE_HALF)?,
        pf_moe2048: parse(ENV_W6_PF_MOE2048)?,
        moe_smat: parse(ENV_W6D_MOE_SMAT)?,
        hc_pf: parse(ENV_WAVE6_HC_PF)?,
        mps_pf: parse(ENV_WAVE6_MPS_PF)?,
        gdn_wy: parse(ENV_W6G_GDN_WY)?,
        qsa_masked: parse(ENV_W6E_QSA_MASKED)?,
    };
    check_explicit_ancestors(&tri)?;
    let flags = EnvConflictFlags::read(get, latched_pf);
    check_centralized_explicit_conflicts(&tri, &flags)?;
    gate_qsa_gdn_env(&mut tri, get, latched_pf, &flags)?;
    gate_hc_mps_moe_env(&mut tri, get, latched_pf, mps_classes_ok, flags)?;
    tri.cascade_auto();
    Ok(tri)
}

/// Pure late-bind gate for `mps_pf::bind`: `Off` -> `Ok(None)`, `Auto` -> `Ok(Some)` / `Ok(None)`,
/// `On` -> fail closed with `RuntimeError::Config`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn resolve_mps_bind<T>(
    mode: Tri,
    built: std::result::Result<T, String>,
) -> Result<Option<T>> {
    match (mode, built) {
        (Tri::Off, _) => Ok(None),
        (Tri::Auto, Ok(v)) | (Tri::On, Ok(v)) => Ok(Some(v)),
        (Tri::Auto, Err(_)) => Ok(None),
        (Tri::On, Err(msg)) => Err(RuntimeError::Config(msg)),
    }
}

/// Pure GPU-bind fallback gate for `wave6a` (`pf_moe2048`/`dense_smem`) and `wave6d`
/// (`k6_smat`/`moe_smat`): under `Auto`, compile/TG failures cleanly clear the feature and cascade
/// `Auto` `moe_smat` off; under `On` (or opt-in `dense_smem`/`k6_smat`), fails closed with `Config`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_w6a_6d_bind<A, D>(
    tri: &mut PrefillTri,
    dense_smem: bool,
    k6_smat: bool,
    pf_moe2048: &mut bool,
    moe_smat: &mut bool,
    try_w6a: impl FnOnce(bool, bool) -> std::result::Result<A, String>,
    try_w6d: impl FnOnce(bool, bool) -> std::result::Result<D, String>,
) -> Result<(Option<A>, Option<D>)> {
    let w6a = if *pf_moe2048 || dense_smem {
        match try_w6a(*pf_moe2048, dense_smem) {
            Ok(v) => Some(v),
            Err(msg) => {
                if dense_smem || tri.pf_moe2048 == Tri::On || tri.moe_smat == Tri::On {
                    return Err(RuntimeError::Config(msg));
                }
                *pf_moe2048 = false;
                tri.pf_moe2048 = Tri::Off;
                *moe_smat = false;
                if tri.moe_smat == Tri::Auto {
                    tri.moe_smat = Tri::Off;
                }
                None
            }
        }
    } else {
        None
    };
    let w6d = if *moe_smat || k6_smat {
        match try_w6d(k6_smat, *moe_smat) {
            Ok(v) => Some(v),
            Err(msg) => {
                if k6_smat || tri.moe_smat == Tri::On {
                    return Err(RuntimeError::Config(msg));
                }
                *moe_smat = false;
                tri.moe_smat = Tri::Off;
                None
            }
        }
    } else {
        None
    };
    Ok((w6a, w6d))
}

/// Pure GPU-bind fallback gate for `hc_pf` (with dependent `mps_pf`), `qsa_masked`, and `gdn_wy`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn resolve_single_bind(
    mode: &mut Tri,
    dependent: Option<&mut Tri>,
    res: std::result::Result<(), String>,
) -> Result<bool> {
    if *mode == Tri::Off {
        return Ok(false);
    }
    match res {
        Ok(()) => Ok(true),
        Err(msg) => {
            let dep_on = dependent.as_deref().is_some_and(|d| *d == Tri::On);
            if *mode == Tri::On || dep_on {
                return Err(RuntimeError::Config(msg));
            }
            *mode = Tri::Off;
            if let Some(dep) = dependent {
                if *dep == Tri::Auto {
                    *dep = Tri::Off;
                }
            }
            Ok(false)
        }
    }
}

/// Loaded-model MoE scratch/pipeline availability checked inside `apply_loaded_gates_tri`.
/// Note: `Scr::with_wave2_w6` deliberately omits `w2.moe` (`None`) when `pf_moe2048` is enabled
/// because Wave 6A replaces the Wave 2 MoE input buffers with `w6.moe`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeLoadedScratch {
    pub moe_half: bool,
    pub pf_moe2048: bool,
    pub moe_smat: bool,
    pub stq_on: bool,
    pub has_w2_moe: bool,
    pub has_w6_moe: bool,
    pub has_w6d_moe_smat: bool,
}

/// Validate the active MoE implementation's scratch/pipelines: when `pf_moe2048` is active, require
/// `w6.moe` (and `w6d.moe_smat` when `moe_smat` is active); require `w2.moe` only when `moe_half`
/// runs standalone (`!pf_moe2048`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn check_moe_loaded_scratch(
    s: MoeLoadedScratch,
    unmet: Option<&str>,
) -> std::result::Result<(), String> {
    if !s.moe_half {
        return Ok(());
    }
    if let Some(why) = unmet {
        return Err(format!("{ENV_MOE_HALF}=1 requires batched prefill: {why}"));
    }
    if !s.stq_on {
        return Err(format!("{ENV_MOE_HALF}=1 requires an STQ session"));
    }
    if s.pf_moe2048 {
        if !s.has_w6_moe {
            return Err(format!("{ENV_W6_PF_MOE2048}=1: W6Scr MoE scratch missing"));
        }
        if s.moe_smat && !s.has_w6d_moe_smat {
            return Err(format!(
                "{ENV_W6D_MOE_SMAT}=1: W6dScr MoE simdgroup_matrix pipeline missing"
            ));
        }
    } else if !s.has_w2_moe {
        return Err(format!("{ENV_MOE_HALF}=1: W2Scr MoE half scratch missing"));
    }
    Ok(())
}

/// Outcomes of loaded-model prefill gates evaluated inside `verify_loaded_model_and_ple`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Debug)]
pub(crate) struct LoadedGateChecks {
    pub w6_batch: std::result::Result<(), String>,
    pub hc_pf: std::result::Result<(), String>,
    pub qsa_masked: std::result::Result<(), String>,
    pub gdn_wy: std::result::Result<(), String>,
    pub moe_half: std::result::Result<(), String>,
}

impl Default for LoadedGateChecks {
    fn default() -> Self {
        Self {
            w6_batch: Ok(()),
            hc_pf: Ok(()),
            qsa_masked: Ok(()),
            gdn_wy: Ok(()),
            moe_half: Ok(()),
        }
    }
}

/// Runtime fields that `apply_loaded_gates_tri` must clear after `Tri::Auto` gate demotion.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClearedRuntimeFlags {
    pub clear_pf_moe2048: bool,
    pub clear_moe_smat: bool,
    pub clear_moe_half: bool,
    pub clear_hc_pf: bool,
    pub clear_mps_pf: bool,
    pub clear_qsa_masked: bool,
    pub clear_gdn_wy: bool,
}

/// Pure loaded-model gate reconciliation: explicit `Tri::On` (or opt-in `dense_smem`/`k6_smat`)
/// failures return `Err(RuntimeError::Config)`; `Tri::Auto` failures clear the feature and cascade
/// `Auto` dependents cleanly.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn reconcile_loaded_gates_tri(
    tri: &mut PrefillTri,
    (dense_smem, k6_smat): (bool, bool),
    checks: LoadedGateChecks,
) -> Result<ClearedRuntimeFlags> {
    let mut cleared = ClearedRuntimeFlags::default();
    let demote = |t: &mut Tri, f: &mut bool| {
        if *t == Tri::Auto {
            *t = Tri::Off;
            *f = true;
        }
    };
    if let Err(msg) = checks.w6_batch {
        if dense_smem || k6_smat || tri.pf_moe2048 == Tri::On || tri.moe_smat == Tri::On {
            return Err(RuntimeError::Config(msg));
        }
        demote(&mut tri.pf_moe2048, &mut cleared.clear_pf_moe2048);
        demote(&mut tri.moe_smat, &mut cleared.clear_moe_smat);
    }
    if let Err(msg) = checks.hc_pf {
        if tri.hc_pf == Tri::On || tri.mps_pf == Tri::On {
            return Err(RuntimeError::Config(msg));
        }
        demote(&mut tri.hc_pf, &mut cleared.clear_hc_pf);
        demote(&mut tri.mps_pf, &mut cleared.clear_mps_pf);
    }
    if let Err(msg) = checks.qsa_masked {
        if tri.qsa_masked == Tri::On {
            return Err(RuntimeError::Config(msg));
        }
        demote(&mut tri.qsa_masked, &mut cleared.clear_qsa_masked);
    }
    if let Err(msg) = checks.gdn_wy {
        if tri.gdn_wy == Tri::On {
            return Err(RuntimeError::Config(msg));
        }
        demote(&mut tri.gdn_wy, &mut cleared.clear_gdn_wy);
    }
    if let Err(msg) = checks.moe_half {
        if tri.moe_half == Tri::On || tri.pf_moe2048 == Tri::On || tri.moe_smat == Tri::On {
            return Err(RuntimeError::Config(msg));
        }
        demote(&mut tri.moe_half, &mut cleared.clear_moe_half);
        demote(&mut tri.pf_moe2048, &mut cleared.clear_pf_moe2048);
        demote(&mut tri.moe_smat, &mut cleared.clear_moe_smat);
    }
    tri.cascade_auto();
    Ok(cleared)
}

#[cfg(target_os = "macos")]
#[path = "prefill_auto_open.rs"]
mod macos;

#[cfg(target_os = "macos")]
pub(crate) use macos::{
    apply_loaded_gates_tri, apply_store_gate, inspect_store_prefill_facts, preflight_metal_open,
    resolve_prefill_open, PrefillEnvSnapshot,
};
#[cfg(all(test, target_os = "macos"))]
pub(crate) use macos::{preflight_snapshot_from, StorePrefillFacts};

#[cfg(test)]
#[path = "prefill_auto_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "prefill_auto_tests_r2.rs"]
mod tests_r2;
