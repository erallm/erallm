//! macOS Metal open-time single-pass snapshot capture (zero TOCTOU), store-metadata gating,
//! `Q38_BMAX` overflow/multi-slot bounds, and adaptive chunk-width (`1024` vs `256`) resolution.

use std::env::VarError;

use erallm_runtime::{Result, RuntimeError};

use super::{
    parse_unpack_k6_flag, preflight_tri_from_env, ParsedBmax, PrefillTri, ENV_BMAX, ENV_FUSE,
    ENV_GDN, ENV_HC2, ENV_HC2MMA, ENV_KPROF_QSAG, ENV_MEGA, ENV_MOE_HALF, ENV_PREFILL_M,
    ENV_PREFILL_PF, ENV_QSA_DECODE_SPLIT, ENV_QSA_G, ENV_QSA_PF_UNION, ENV_QSA_TOPK, ENV_RTR_BF16,
    ENV_TAIL_MERGE_MAX, ENV_UNPACK_K6, ENV_W6D_K6_SMAT, ENV_W6D_MOE_SMAT, ENV_W6E_QSA_MASKED,
    ENV_W6G_GDN_WY, ENV_W6_DENSE_SMEM, ENV_W6_PF_MOE2048, ENV_WAVE6_MPS_PF, METAL_AUTO_PREFILL_M,
};
use crate::backend::spec_runtime::{
    preflight_wave6b_env_with_prefill, EnvGet, MetalSpecEnvConfig, Tri, Wave6bEnvCfg,
    ENV_V2_FUSED_FLOOR, ENV_WAVE6_HC_PF, METAL_SPEC_ENV_NAMES,
};
use crate::lmf1::ENV_WAVE6_LM_ARGMAX;
use crate::stq_kern::wave6h_cfg::{ENV_W6H_DECODE, ENV_W6H_DECODE_MMA};

/// Every env var read by prefill, QSA, Wave 6B/6H, and Recipe B validation during one open.
/// Captured ONCE before any validation so later env mutations cannot cause TOCTOU drift.
const ALL_SNAPSHOT_KEYS: [&str; 29] = [
    ENV_MOE_HALF,
    ENV_W6_PF_MOE2048,
    ENV_W6D_MOE_SMAT,
    ENV_WAVE6_HC_PF,
    ENV_WAVE6_MPS_PF,
    ENV_W6G_GDN_WY,
    ENV_W6E_QSA_MASKED,
    ENV_PREFILL_M,
    ENV_TAIL_MERGE_MAX,
    ENV_UNPACK_K6,
    ENV_W6_DENSE_SMEM,
    ENV_W6D_K6_SMAT,
    ENV_PREFILL_PF,
    ENV_FUSE,
    ENV_MEGA,
    ENV_GDN,
    ENV_HC2,
    ENV_HC2MMA,
    ENV_BMAX,
    ENV_QSA_TOPK,
    ENV_QSA_G,
    ENV_KPROF_QSAG,
    ENV_QSA_PF_UNION,
    ENV_QSA_DECODE_SPLIT,
    ENV_RTR_BF16,
    ENV_WAVE6_LM_ARGMAX,
    ENV_W6H_DECODE,
    ENV_W6H_DECODE_MMA,
    ENV_V2_FUSED_FLOOR,
];

fn lookup_captured(
    captured: &[(&'static str, std::result::Result<String, VarError>)],
    k: &str,
) -> std::result::Result<String, VarError> {
    captured
        .iter()
        .find(|(name, _)| *name == k)
        .map(|(_, v)| v.clone())
        .unwrap_or(Err(VarError::NotPresent))
}

/// Immutable single-pass preflight capture of every prefill toggle, sizing override, opt-in flag,
/// `Q38_BMAX`, QSA, Wave 6B, and conflict env var for one open (zero post-preflight env re-reads).
#[derive(Clone, Debug)]
pub(crate) struct PrefillEnvSnapshot {
    pub tri: PrefillTri,
    pub prefill_m: Option<usize>,
    pub tail_merge_max: usize,
    pub unpack_k6: bool,
    pub dense_smem: bool,
    pub k6_smat: bool,
    pub bmax: ParsedBmax,
    pub latched_pf: Option<bool>,
    captured: Vec<(&'static str, std::result::Result<String, VarError>)>,
}

impl PrefillEnvSnapshot {
    /// Read a raw captured value from the immutable preflight snapshot (never calls `std::env`).
    pub(crate) fn raw_get(&self, k: &str) -> std::result::Result<String, VarError> {
        lookup_captured(&self.captured, k)
    }

    /// Raw captured env lookup closure for downstream validators (`wave3`, `preflight_qsa_env`, etc.).
    pub(crate) fn raw_lookup(&self) -> impl Fn(&str) -> std::result::Result<String, VarError> + '_ {
        move |k: &str| self.raw_get(k)
    }

    pub(crate) fn lookup_for(
        &self,
        tri: PrefillTri,
        include_opt_ins: bool,
    ) -> impl Fn(&str) -> std::result::Result<String, VarError> + '_ {
        let b = |on: bool| Ok(if on { "1" } else { "0" }.to_string());
        move |k: &str| match k {
            ENV_MOE_HALF => b(tri.moe_half != Tri::Off),
            ENV_W6_PF_MOE2048 => b(tri.pf_moe2048 != Tri::Off),
            ENV_W6D_MOE_SMAT => b(tri.moe_smat != Tri::Off),
            ENV_WAVE6_HC_PF => b(tri.hc_pf != Tri::Off),
            ENV_WAVE6_MPS_PF => b(tri.mps_pf != Tri::Off),
            ENV_W6G_GDN_WY => b(tri.gdn_wy != Tri::Off),
            ENV_W6E_QSA_MASKED => b(tri.qsa_masked != Tri::Off),
            ENV_UNPACK_K6 => b(include_opt_ins && self.unpack_k6),
            ENV_W6_DENSE_SMEM => b(include_opt_ins && self.dense_smem),
            ENV_W6D_K6_SMAT => b(include_opt_ins && self.k6_smat),
            ENV_PREFILL_M => self
                .prefill_m
                .map(|m| m.to_string())
                .ok_or(VarError::NotPresent),
            ENV_TAIL_MERGE_MAX => Ok(self.tail_merge_max.to_string()),
            _ => self.raw_get(k),
        }
    }

    pub(crate) fn pinned_lookup(
        &self,
    ) -> impl Fn(&str) -> std::result::Result<String, VarError> + '_ {
        self.lookup_for(self.tri, true)
    }

    fn explicit_only_tri(&self) -> PrefillTri {
        let on = |t: Tri| if t == Tri::On { Tri::On } else { Tri::Off };
        let (pf, smat) = (on(self.tri.pf_moe2048), on(self.tri.moe_smat));
        let moe_half = if self.tri.moe_half == Tri::On
            || ((pf == Tri::On || smat == Tri::On) && self.tri.moe_half != Tri::Off)
        {
            Tri::On
        } else {
            Tri::Off
        };
        let pf_eff = if pf == Tri::On || (smat == Tri::On && self.tri.pf_moe2048 != Tri::Off) {
            Tri::On
        } else {
            Tri::Off
        };
        PrefillTri {
            moe_half,
            pf_moe2048: pf_eff,
            moe_smat: smat,
            hc_pf: on(self.tri.hc_pf),
            mps_pf: on(self.tri.mps_pf),
            gdn_wy: on(self.tri.gdn_wy),
            qsa_masked: on(self.tri.qsa_masked),
        }
    }
}

/// Pure preflight capturing EVERY env var ONCE into `captured` BEFORE running any validator.
pub(crate) fn preflight_snapshot_from(
    get: EnvGet<'_>,
    spec_prefill_m: usize,
    latched_pf: Option<bool>,
    mps_classes_ok: bool,
) -> Result<PrefillEnvSnapshot> {
    let captured: Vec<(&'static str, std::result::Result<String, VarError>)> =
        ALL_SNAPSHOT_KEYS.iter().map(|&k| (k, get(k))).collect();
    let snap_get = |k: &str| lookup_captured(&captured, k);
    let bmax = ParsedBmax::parse(&snap_get(ENV_BMAX));
    let tri = preflight_tri_from_env(&snap_get, latched_pf, mps_classes_ok)?;
    let pm_raw = crate::wave2::env_value(ENV_PREFILL_M, snap_get(ENV_PREFILL_M))
        .map_err(RuntimeError::Config)?;
    let prefill_m =
        crate::wave2::parse_prefill_m(pm_raw.as_deref()).map_err(RuntimeError::Config)?;
    let tm_raw = crate::wave2::env_value(ENV_TAIL_MERGE_MAX, snap_get(ENV_TAIL_MERGE_MAX))
        .map_err(RuntimeError::Config)?;
    let tail_merge_max =
        crate::wave2::parse_tail_merge(tm_raw.as_deref()).map_err(RuntimeError::Config)?;
    let unpack_k6 = parse_unpack_k6_flag(snap_get(ENV_UNPACK_K6)).map_err(RuntimeError::Config)?;
    let dense_smem =
        crate::wave2::parse_flag_strict(ENV_W6_DENSE_SMEM, snap_get(ENV_W6_DENSE_SMEM))
            .map_err(RuntimeError::Config)?;
    let k6_smat = crate::wave2::parse_flag_strict(ENV_W6D_K6_SMAT, snap_get(ENV_W6D_K6_SMAT))
        .map_err(RuntimeError::Config)?;
    let snap = PrefillEnvSnapshot {
        tri,
        prefill_m,
        tail_merge_max,
        unpack_k6,
        dense_smem,
        k6_smat,
        bmax,
        latched_pf,
        captured,
    };
    let exp = snap.explicit_only_tri();
    if snap.k6_smat || snap.dense_smem || exp.pf_moe2048 == Tri::On || exp.moe_smat == Tri::On {
        crate::wave2::open_cfg_w6(
            snap.lookup_for(exp, true),
            spec_prefill_m,
            usize::MAX,
            usize::MAX,
            latched_pf,
        )
        .map_err(RuntimeError::Config)?;
    }
    Ok(snap)
}

/// Live Metal open preflight before files, quarantine reap, and `METAL_OPEN_LOCK`.
pub(crate) fn preflight_metal_open(
    spec_prefill_m: usize,
) -> Result<(MetalSpecEnvConfig, Wave6bEnvCfg, PrefillEnvSnapshot)> {
    let get = |k: &str| std::env::var(k);
    let snap = preflight_snapshot_from(
        &get,
        spec_prefill_m,
        crate::prefill::prefill_pf_latched(),
        crate::mps_pf::ffi::mps_classes_available(),
    )?;
    let w6b = preflight_wave6b_env_with_prefill(&|k| snap.raw_get(k), snap.tri)?;
    let env_cfg = MetalSpecEnvConfig::from_env(&METAL_SPEC_ENV_NAMES)?;
    Ok((env_cfg, w6b, snap))
}

/// Store-level metadata facts inspected before GPU load to gate `Auto` vs `On` prefill modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StorePrefillFacts {
    pub is_stq: bool,
    pub has_gdn: bool,
    pub has_qsa: bool,
    pub all_layers_stq_batch: bool,
    pub all_hc_a8: bool,
}

fn store_has_stq_moe(store: &crate::st::Store, pfx: &str) -> bool {
    store
        .t
        .contains_key(&format!("{pfx}mlp.switch_mlp.gate_proj.g0.trellis"))
        || store
            .t
            .contains_key(&format!("{pfx}mlp.switch_mlp.gate_proj.trellis"))
}

fn store_has_stq_mixer(store: &crate::st::Store, pfx: &str, linear: bool) -> bool {
    if linear {
        [
            "linear_attn.in_proj_qkv.trellis",
            "linear_attn.in_proj_z.trellis",
            "linear_attn.out_proj.trellis",
        ]
        .into_iter()
        .all(|s| store.t.contains_key(&format!("{pfx}{s}")))
    } else {
        [
            "self_attn.q_proj.trellis",
            "self_attn.k_proj.trellis",
            "self_attn.v_proj.trellis",
            "self_attn.o_proj.trellis",
        ]
        .into_iter()
        .all(|s| store.t.contains_key(&format!("{pfx}{s}")))
    }
}

fn store_has_bf16_router(store: &crate::st::Store, pfx: &str) -> bool {
    store
        .t
        .get(&format!("{pfx}mlp.gate.weight"))
        .is_some_and(|i| i.dtype == "BF16")
}

fn store_has_hc_a8_mat(store: &crate::st::Store, base: &str, expected_k: usize) -> bool {
    store
        .t
        .get(&format!("{base}.weight"))
        .is_some_and(|i| i.dtype == "U32" && i.shape.len() == 2 && i.shape[1] * 4 == expected_k)
        && store.t.contains_key(&format!("{base}.scales"))
        && store.t.contains_key(&format!("{base}.biases"))
}

fn store_layer_hc_a8(
    store: &crate::st::Store,
    pfx: &str,
    cfg: &crate::model_cfg::ModelCfg,
) -> bool {
    let h = cfg.h();
    ["attn_hyper_connection", "mlp_hyper_connection"]
        .into_iter()
        .all(|w| {
            store_has_hc_a8_mat(store, &format!("{pfx}{w}.input_mix_weight_down"), h)
                && store_has_hc_a8_mat(store, &format!("{pfx}{w}.input_mix_weight_up"), cfg.hc_lr)
        })
}

/// Inspect checkpoint store metadata for STQ batched prefill, GDN/QSA presence, and 8-bit HC.
pub(crate) fn inspect_store_prefill_facts(
    store: &crate::st::Store,
    cfg: &crate::model_cfg::ModelCfg,
    layer_is_linear: &[bool],
    check_mtp: bool,
) -> StorePrefillFacts {
    let is_stq = crate::eng::is_stq_store(store);
    let has_gdn = layer_is_linear.iter().any(|&b| b);
    let has_qsa = layer_is_linear.iter().any(|&b| !b);
    let mut all_layers_stq_batch = cfg.nl > 0 && layer_is_linear.len() == cfg.nl;
    let mut all_hc_a8 = all_layers_stq_batch;
    for (i, &linear) in layer_is_linear.iter().enumerate().take(cfg.nl) {
        let pfx = format!("language_model.model.layers.{i}.");
        if !(store_has_stq_moe(store, &pfx)
            && store_has_stq_mixer(store, &pfx, linear)
            && store_has_bf16_router(store, &pfx))
        {
            all_layers_stq_batch = false;
        }
        if !store_layer_hc_a8(store, &pfx, cfg) {
            all_hc_a8 = false;
        }
    }
    if check_mtp {
        let mp = "language_model.mtp.layers.0.";
        let mtp_is_stq = store_has_stq_moe(store, mp)
            && store_has_stq_mixer(store, mp, false)
            && store_has_bf16_router(store, mp);
        if mtp_is_stq && !store_layer_hc_a8(store, mp, cfg) {
            all_hc_a8 = false;
        }
    }
    StorePrefillFacts {
        is_stq,
        has_gdn,
        has_qsa,
        all_layers_stq_batch,
        all_hc_a8,
    }
}

/// Apply store-metadata gating: explicit `On` / opt-in switches fail closed on non-STQ stores,
/// while `Auto` switches demote cleanly whenever the checkpoint lacks STQ/GDN/QSA/a8-HC support.
pub(crate) fn apply_store_gate(
    snap: &mut PrefillEnvSnapshot,
    facts: StorePrefillFacts,
) -> Result<()> {
    if !facts.is_stq {
        let exp = snap.explicit_only_tri();
        crate::wave2::w6_preflight_stq(snap.lookup_for(exp, true), false)
            .map_err(RuntimeError::Config)?;
        crate::hc2m16::w6c_preflight_stq(snap.tri.hc_pf == Tri::On, false)
            .map_err(RuntimeError::Config)?;
        if snap.tri.moe_half == Tri::On {
            return Err(RuntimeError::Config(format!(
                "{ENV_MOE_HALF}=1 requires a trellis-w15 STQ checkpoint"
            )));
        }
        if snap.tri.mps_pf == Tri::On {
            return Err(RuntimeError::Config(format!(
                "{ENV_WAVE6_MPS_PF}=1 requires a trellis-w15 STQ checkpoint"
            )));
        }
        snap.tri.demote_all_auto();
        return Ok(());
    }
    if !facts.all_layers_stq_batch {
        snap.tri.demote_all_auto();
        return Ok(());
    }
    if !facts.has_gdn && snap.tri.gdn_wy == Tri::Auto {
        snap.tri.gdn_wy = Tri::Off;
    }
    if !facts.has_qsa && snap.tri.qsa_masked == Tri::Auto {
        snap.tri.qsa_masked = Tri::Off;
    }
    if !facts.all_hc_a8 {
        if snap.tri.hc_pf == Tri::Auto {
            snap.tri.hc_pf = Tri::Off;
        }
        if snap.tri.mps_pf == Tri::Auto {
            snap.tri.mps_pf = Tri::Off;
        }
    }
    snap.tri.cascade_auto();
    Ok(())
}

/// Shared scratch row & overflow check for `Q38_BMAX` across `Scr` buffers and `gdn_wy`.
fn check_bmax_scr_bounds(
    cfg: &crate::model_cfg::ModelCfg,
    alloc_m: usize,
    bmax: ParsedBmax,
) -> std::result::Result<usize, String> {
    let raw = match bmax {
        ParsedBmax::Invalid => return Err(format!("malformed {ENV_BMAX} value")),
        ParsedBmax::Unset => 0,
        ParsedBmax::Valid(v) => v,
    };
    if raw > u32::MAX as usize {
        return Err(format!(
            "{ENV_BMAX}={raw} exceeds u32::MAX scratch row bound"
        ));
    }
    let bmax_rows = crate::eng::MMAX.max(raw);
    let mm = bmax_rows.max(alloc_m);
    let mo = crate::wave2::w6_moe_alloc_rows(alloc_m, bmax_rows);
    for (label, factors) in [
        ("h", vec![mm, cfg.h()]),
        ("proj", vec![mm, cfg.mix_proj_max()]),
        ("gu", vec![mo, cfg.topk, 2, cfg.inter]),
        ("pd", vec![mo, cfg.pd_slots(), cfg.d]),
    ] {
        let elems = crate::eng::checked_scr_elems(label, &factors)?;
        let _ = crate::eng::checked_scr_f32_bytes(label, elems)?;
    }
    crate::gdn_wy::index_bounds(cfg, mm)?;
    Ok(raw)
}

#[derive(Clone, Debug)]
pub(crate) struct ResolvedPrefillOpen {
    pub w2: crate::wave2::Wave2Cfg,
    pub w6: crate::wave2::Wave6aCfg,
    pub chunk_m: usize,
    pub tri: PrefillTri,
}

#[allow(clippy::too_many_arguments)]
fn eval_all_open_checks(
    snap: &PrefillEnvSnapshot,
    tri: PrefillTri,
    base_m: usize,
    tmax: usize,
    nslot: usize,
    topk: usize,
    cfg: &crate::model_cfg::ModelCfg,
) -> std::result::Result<(crate::wave2::Wave2Cfg, crate::wave2::Wave6aCfg, usize), String> {
    let get = snap.lookup_for(tri, true);
    let (w2, mut w6, chunk_m) =
        crate::wave2::open_cfg_w6_model_at(&get, base_m, tmax, nslot, cfg, snap.latched_pf)?;
    let alloc_m = crate::wave2::alloc_rows(chunk_m, w2.tail_merge_max);
    let any_active = tri.moe_half != Tri::Off
        || tri.pf_moe2048 != Tri::Off
        || tri.moe_smat != Tri::Off
        || tri.hc_pf != Tri::Off
        || tri.mps_pf != Tri::Off
        || tri.gdn_wy != Tri::Off
        || tri.qsa_masked != Tri::Off
        || snap.k6_smat
        || snap.dense_smem;
    if tri.moe_half == Tri::On && alloc_m <= 1 {
        return Err(format!(
            "{ENV_MOE_HALF}=1 requires batched prefill (alloc_m > 1, got {alloc_m})"
        ));
    }
    let validated_bmax = if any_active {
        Some(check_bmax_scr_bounds(cfg, alloc_m, snap.bmax)?)
    } else {
        None
    };
    let rows = (chunk_m, w2.tail_merge_max);
    let hc_on = tri.hc_pf != Tri::Off;
    let hc_bmax = crate::hc2m16::wave6_hc_cfg::open_check_cfg_bmax(
        hc_on,
        cfg,
        rows,
        &get,
        snap.latched_pf,
        w6.bmax_raw,
    )
    .map_err(|e| e.to_string())?;
    let pre_e = w6.bmax_raw.or(hc_bmax).or(validated_bmax);
    let e_bmax = crate::qsa::wave6e::open_check_at(
        tri.qsa_masked != Tri::Off,
        cfg,
        rows,
        (tmax, topk),
        &get,
        snap.latched_pf,
        pre_e,
    )?;
    let pre_g = pre_e.or(e_bmax);
    let g_bmax = crate::gdn_wy::open_check_at(
        tri.gdn_wy != Tri::Off,
        cfg,
        rows,
        &get,
        snap.latched_pf,
        pre_g,
    )?;
    let pre_i = pre_g.or(g_bmax);
    let i_bmax = crate::mps_pf::open_check_at(
        tri.mps_pf != Tri::Off,
        hc_on,
        cfg,
        rows,
        &w2,
        &w6,
        &get,
        snap.latched_pf,
        pre_i,
    )?;
    let safe_fallback = check_bmax_scr_bounds(cfg, alloc_m, snap.bmax).unwrap_or(0);
    w6.bmax_raw = Some(pre_i.or(i_bmax).unwrap_or(safe_fallback));
    Ok((w2, w6, chunk_m))
}

fn probe_moe_auto(
    snap: &PrefillEnvSnapshot,
    tri: &mut PrefillTri,
    m: usize,
    tmax: usize,
    nslot: usize,
    cfg: &crate::model_cfg::ModelCfg,
) {
    let alloc_m = crate::wave2::alloc_rows(m, snap.tail_merge_max);
    if check_bmax_scr_bounds(cfg, alloc_m, snap.bmax).is_err() {
        tri.demote_all_auto();
        return;
    }
    if tri.pf_moe2048 == Tri::Auto {
        let p = PrefillTri {
            moe_half: tri.moe_half,
            pf_moe2048: Tri::On,
            ..PrefillTri::all_off()
        };
        if crate::wave2::open_cfg_w6_model_at(
            snap.lookup_for(p, false),
            m,
            tmax,
            nslot,
            cfg,
            snap.latched_pf,
        )
        .is_err()
        {
            tri.pf_moe2048 = Tri::Off;
            if tri.moe_smat == Tri::Auto {
                tri.moe_smat = Tri::Off;
            }
        }
    }
    if tri.moe_smat == Tri::Auto {
        let p = PrefillTri {
            moe_half: tri.moe_half,
            pf_moe2048: tri.pf_moe2048,
            moe_smat: Tri::On,
            ..PrefillTri::all_off()
        };
        if tri.pf_moe2048 == Tri::Off
            || crate::wave2::open_cfg_w6_model_at(
                snap.lookup_for(p, false),
                m,
                tmax,
                nslot,
                cfg,
                snap.latched_pf,
            )
            .is_err()
        {
            tri.moe_smat = Tri::Off;
        }
    }
    if tri.moe_half == Tri::Auto
        && tri.pf_moe2048 == Tri::Off
        && tri.moe_smat == Tri::Off
        && alloc_m <= 1
    {
        tri.moe_half = Tri::Off;
    }
}

fn probe_hc_mps_attn_auto(
    snap: &PrefillEnvSnapshot,
    tri: &mut PrefillTri,
    m: usize,
    tmax: usize,
    topk: usize,
    mps_dev_ok: bool,
    cfg: &crate::model_cfg::ModelCfg,
) {
    let rows = (m, snap.tail_merge_max);
    if !mps_dev_ok && tri.mps_pf == Tri::Auto {
        tri.mps_pf = Tri::Off;
    }
    if tri.hc_pf == Tri::Auto {
        let get = snap.lookup_for(*tri, false);
        if crate::hc2m16::wave6_hc_cfg::open_check_cfg_bmax(
            true,
            cfg,
            rows,
            &get,
            snap.latched_pf,
            None,
        )
        .is_err()
        {
            tri.hc_pf = Tri::Off;
            if tri.mps_pf == Tri::Auto {
                tri.mps_pf = Tri::Off;
            }
        }
    }
    if tri.mps_pf == Tri::Auto {
        let get = snap.lookup_for(*tri, true);
        let w2_p = crate::wave2::Wave2Cfg {
            prefill_m: snap.prefill_m,
            moe_half: tri.moe_half != Tri::Off,
            unpack_k6: snap.unpack_k6,
            tail_merge_max: snap.tail_merge_max,
        };
        let w6_p = crate::wave2::Wave6aCfg {
            pf_moe2048: tri.pf_moe2048 != Tri::Off,
            dense_smem: snap.dense_smem,
            w6d: crate::stq_kern::wave6d_cfg::Wave6dCfg {
                k6_smat: snap.k6_smat,
                moe_smat: tri.moe_smat != Tri::Off,
            },
            bmax_raw: None,
        };
        if tri.hc_pf == Tri::Off
            || crate::mps_pf::open_check_at(
                true,
                true,
                cfg,
                rows,
                &w2_p,
                &w6_p,
                &get,
                snap.latched_pf,
                None,
            )
            .is_err()
        {
            tri.mps_pf = Tri::Off;
        }
    }
    if tri.qsa_masked == Tri::Auto {
        let get = snap.lookup_for(*tri, false);
        if crate::qsa::wave6e::open_check_at(
            true,
            cfg,
            rows,
            (tmax, topk),
            &get,
            snap.latched_pf,
            None,
        )
        .is_err()
        {
            tri.qsa_masked = Tri::Off;
        }
    }
    if tri.gdn_wy == Tri::Auto {
        let get = snap.lookup_for(*tri, false);
        if crate::gdn_wy::open_check_at(true, cfg, rows, &get, snap.latched_pf, None).is_err() {
            tri.gdn_wy = Tri::Off;
        }
    }
}

/// Resolve all Metal prefill toggles and adaptive default chunk width (`1024`) inside
/// `METAL_OPEN_LOCK` before any `q38c` global mutation.
pub(crate) fn resolve_prefill_open(
    snap: &PrefillEnvSnapshot,
    (spec_prefill_m, spec_prefill_m_explicit): (usize, bool),
    (tmax, nslot, topk): (usize, usize, usize),
    mps_dev_ok: bool,
    cfg: &crate::model_cfg::ModelCfg,
) -> Result<ResolvedPrefillOpen> {
    let base_m = snap.prefill_m.unwrap_or(spec_prefill_m);
    let mut tri_base = snap.tri;
    if !mps_dev_ok && tri_base.mps_pf == Tri::On {
        return Err(RuntimeError::Config(format!(
            "{ENV_WAVE6_MPS_PF}=1: Metal device does not support MPS (MPSSupportsMTLDevice == NO)"
        )));
    }
    probe_moe_auto(snap, &mut tri_base, base_m, tmax, nslot, cfg);
    probe_hc_mps_attn_auto(snap, &mut tri_base, base_m, tmax, topk, mps_dev_ok, cfg);
    tri_base.cascade_auto();

    let can_promote = snap.prefill_m.is_none()
        && !spec_prefill_m_explicit
        && spec_prefill_m == erallm_runtime::DEFAULT_PREFILL_M
        && snap.bmax.raw_or_zero() <= 1
        && !snap.bmax.is_invalid()
        && mps_dev_ok
        && tri_base.is_auto_stack_active()
        && crate::wave2::validate_chunk_rows(
            crate::wave2::alloc_rows(METAL_AUTO_PREFILL_M, snap.tail_merge_max),
            tmax,
            nslot,
        )
        .is_ok();
    if can_promote {
        if let Ok((w2, w6, chunk_m)) =
            eval_all_open_checks(snap, tri_base, METAL_AUTO_PREFILL_M, tmax, nslot, topk, cfg)
        {
            return Ok(ResolvedPrefillOpen {
                w2,
                w6,
                chunk_m,
                tri: tri_base,
            });
        }
    }
    let (w2, w6, chunk_m) = eval_all_open_checks(snap, tri_base, base_m, tmax, nslot, topk, cfg)
        .map_err(RuntimeError::Config)?;
    Ok(ResolvedPrefillOpen {
        w2,
        w6,
        chunk_m,
        tri: tri_base,
    })
}

/// Apply loaded-model gates to `model`, reconciling `Tri::Auto` failures cleanly (clearing runtime
/// state + cascading `Auto` dependents) while failing closed with `RuntimeError::Config` on `On`.
pub(crate) fn apply_loaded_gates_tri(
    model: &mut crate::run::Model,
    unmet: Option<&'static str>,
    tri: &mut PrefillTri,
) -> Result<()> {
    let run_m = model.s.prefill_rows.max(crate::prefill::prefill_m());
    let moe_half_check = super::check_moe_loaded_scratch(
        super::MoeLoadedScratch {
            moe_half: model.s.w2cfg.moe_half,
            pf_moe2048: model.s.w6cfg.pf_moe2048,
            moe_smat: model.s.w6cfg.w6d.moe_smat,
            stq_on: crate::eng::stq_on(),
            has_w2_moe: model.s.w2.moe.is_some(),
            has_w6_moe: model.s.w6.moe.is_some(),
            has_w6d_moe_smat: model.s.w6d.moe_smat,
        },
        unmet,
    );
    let checks = super::LoadedGateChecks {
        w6_batch: crate::wave2::w6_require_batch(&model.s.w6cfg, run_m, unmet),
        hc_pf: crate::hc2m16::w6c_open_gate(model, unmet),
        qsa_masked: crate::qsa::wave6e::w6e_open_gate(model, unmet),
        gdn_wy: crate::gdn_wy::w6g_open_gate(model, unmet),
        moe_half: moe_half_check,
    };
    let opt_ins = (model.s.w6cfg.dense_smem, model.s.w6cfg.w6d.k6_smat);
    let cl = super::reconcile_loaded_gates_tri(tri, opt_ins, checks)?;
    if cl.clear_pf_moe2048 {
        model.s.w6cfg.pf_moe2048 = false;
        model.s.w6.moe = None;
    }
    if cl.clear_moe_smat {
        model.s.w6cfg.w6d.moe_smat = false;
        model.s.w6d.moe_smat = false;
    }
    if cl.clear_moe_half
        || (cl.clear_pf_moe2048
            && model.s.w2cfg.moe_half
            && model.s.w2.moe.is_none()
            && tri.moe_half == Tri::Auto)
    {
        model.s.w2cfg.moe_half = false;
        model.s.w2.moe = None;
        if tri.moe_half == Tri::Auto {
            tri.moe_half = Tri::Off;
        }
    }
    if cl.clear_hc_pf {
        model.s.w6c_hc_pf = false;
    }
    if cl.clear_mps_pf {
        model.s.mps_pf_on = false;
        model.s.mps_pf = None;
    }
    if cl.clear_qsa_masked {
        model.s.w6e = crate::eng::W6eScr::default();
    }
    if cl.clear_gdn_wy {
        model.s.w6g_gdn = crate::eng::W6gGdnScr::default();
    }
    Ok(())
}
