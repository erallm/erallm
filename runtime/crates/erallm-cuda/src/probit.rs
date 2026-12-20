//! Opt-in calibrated probit soft-boundary MoE routing for the CUDA backend (STQ MoE only, default OFF).
//!
//! The option contract is shared with Metal via [`erallm_assets::probit`]: `BackendLoadSpec::extra` keys
//! `probit_sigma=<f>` (linear depth ramp `sigma * (0.25 + 0.75 * l / max(1, nl - 1))`), `probit_sigmas=<csv>` (one
//! `sigma_l` per trunk layer), `probit_tau=<f>` (default [`DEFAULT_TAU`]), `probit_mode=ref|cheap|k10`, and
//! `probit_taper_lo=<f>` (`C^1` cubic Hermite cutoff taper); `ERALLM_PROBIT_*` env vars are read only when `extra`
//! carries no probit key. With probit routing the engine routes `K + 1 = 9` (or `K + 2 = 10` for `k10`) experts per
//! token and blends boundary slots while inside `tau * sigma_l`. Otherwise (and always for the MTP layer,
//! `sigma_l = 0`) the router emits hard top-K weights and dead-slot sentinels [`SENTINEL_EID`] with weight 0 in extra
//! slots.
//!
//! Probit OFF: [`ProbitRequest::parse`] returns `Ok(None)`, the `_v5` view carries null / 0 probit fields and
//! the engine launches exactly the hard-router kernels with their original arguments.

use std::collections::BTreeMap;

pub use erallm_assets::probit::{
    blend_in_band_f32, blend_k10_f32, erf_pos_as, is_in_band, parse_stats_env, probit_q,
    probit_q_tapered, ProbitCfg, ProbitDispatchStats, ProbitMode, ProbitRequest, ProbitSigma,
    BASE_TOPK, DEFAULT_TAU, ENV_MODE, ENV_SIGMA, ENV_SIGMAS, ENV_STATS, ENV_TAPER_LO, ENV_TAU,
    EXTRA_KEYS, KEY_MODE, KEY_SIGMA, KEY_SIGMAS, KEY_TAPER_LO, KEY_TAU, PROBIT_K10_U_QMC4_HALF,
};
use erallm_assets::probit::{
    blend_in_band_with_f32, check_stq_moe_store, MTP_LAYER_PREFIX, TRUNK_LAYER_PREFIX,
};
use erallm_runtime::{Result, RuntimeError};

use crate::CheckpointBundle;

/// Expert id the CUDA router writes into a zero-weight slot (never `num_experts`, the decode shared-expert id).
pub const SENTINEL_EID: i32 = -1;
/// Single-GPU CUDA router expert limit.
pub const MAX_EXPERTS: usize = crate::MAX_CUDA_EXPERTS;

const TRUNK_PREFIX: &str = TRUNK_LAYER_PREFIX;

/// Mode-aware geometry gate: hard top-8 with normalized top-K probabilities over
/// `(BASE_TOPK + mode.extra_slots())..=256` experts (`9..=256` for `Ref`/`Cheap`, `10..=256` for `K10`).
pub fn check_geometry_for_mode(
    base_topk: usize,
    norm_topk_prob: bool,
    num_experts: usize,
    mode: ProbitMode,
) -> std::result::Result<(), String> {
    if base_topk != BASE_TOPK {
        return Err(format!(
            "probit routing supports only top-k {BASE_TOPK} checkpoints (got top-k {base_topk})"
        ));
    }
    if !norm_topk_prob {
        return Err("probit routing requires norm_topk_prob = true".into());
    }
    let min_experts = BASE_TOPK + mode.extra_slots();
    if num_experts < min_experts || num_experts > MAX_EXPERTS {
        return Err(format!(
            "probit routing requires {min_experts}..={MAX_EXPERTS} experts (got {num_experts})"
        ));
    }
    Ok(())
}

/// Geometry gate for single-boundary (`Ref`/`Cheap`) probit routing (`9..=256` experts).
pub fn check_geometry(
    base_topk: usize,
    norm_topk_prob: bool,
    num_experts: usize,
) -> std::result::Result<(), String> {
    check_geometry_for_mode(base_topk, norm_topk_prob, num_experts, ProbitMode::Ref)
}

/// Store gate: every trunk layer and the MTP layer (when present) must be an STQ MoE layer with a raw BF16 router.
pub fn check_store(
    has_tensor: impl Fn(&str) -> bool,
    tensor_dtype: impl Fn(&str) -> Option<String>,
    nl: usize,
) -> std::result::Result<(), String> {
    check_stq_moe_store(has_tensor, tensor_dtype, TRUNK_PREFIX, MTP_LAYER_PREFIX, nl)
}

/// Parse probit routing options plus `ERALLM_PROBIT_STATS` at device open, before any IO or CUDA call.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn parse_open_options(
    extra: &BTreeMap<String, String>,
) -> Result<(Option<ProbitRequest>, bool)> {
    let req = ProbitRequest::parse(extra, |k| std::env::var(k).ok())
        .map_err(RuntimeError::InvalidInput)?;
    let stats_print = parse_stats_env(std::env::var(ENV_STATS).ok().as_deref())
        .map_err(RuntimeError::InvalidInput)?;
    Ok((req, stats_print))
}

/// Resolve a parsed request against an opened checkpoint: geometry + store gates, then per-layer sigmas.
/// Runs on host metadata only, before any CUDA call or GPU allocation.
pub fn resolve_for_bundle(req: &ProbitRequest, bundle: &CheckpointBundle) -> Result<ProbitCfg> {
    let cfg = bundle.config();
    let store = bundle.store();
    check_geometry_for_mode(
        cfg.top_k,
        bundle.norm_topk_prob(),
        cfg.num_experts,
        req.mode,
    )
    .and_then(|()| {
        check_store(
            |k| store.descriptor(k).is_some(),
            |k| store.descriptor(k).map(|d| d.dtype_name.clone()),
            cfg.num_layers,
        )
    })
    .and_then(|()| req.resolve(cfg.num_layers))
    .map_err(RuntimeError::Config)
}

/// Optional wrapper over [`resolve_for_bundle`] for `CudaStepDevice::open`.
#[cfg(feature = "cuda")]
pub(crate) fn resolve_opt(
    req: Option<&ProbitRequest>,
    bundle: &CheckpointBundle,
) -> Result<Option<ProbitCfg>> {
    req.map(|r| resolve_for_bundle(r, bundle)).transpose()
}

/// Query exact native 9th-expert dispatch stats from the CUDA engine and append them to `MemoryStats::metadata`.
#[cfg(feature = "cuda")]
pub(crate) fn append_probit_metadata(
    eng: *mut crate::ffi::ErallmCudaEngine,
    cfg: Option<&ProbitCfg>,
    meta: &mut BTreeMap<String, String>,
) -> Result<()> {
    let Some(cfg) = cfg else {
        return Ok(());
    };
    let mut raw = crate::ffi::ErallmCudaProbitStats::default();
    let mut err_buf = [0 as std::ffi::c_char; 512];
    // SAFETY: `eng` is a live `ErallmCudaEngine*` and `raw` / `err_buf` are valid writable buffers.
    let rc = unsafe {
        crate::ffi::erallm_cuda_probit_stats(eng, &mut raw, 0, err_buf.as_mut_ptr(), err_buf.len())
    };
    if rc != 0 {
        return Err(RuntimeError::Ffi(crate::ffi::decode_c_err_buf(&err_buf)));
    }
    let stats = ProbitDispatchStats {
        extra_dispatches: raw.extra_dispatches,
        total_token_layers: raw.total_token_layers,
    };
    stats.insert_metadata(cfg, meta);
    Ok(())
}

#[inline]
fn bf16_round_f32(x: f32) -> f32 {
    erallm_assets::bf16_to_f32(erallm_assets::f32_to_bf16_u16(x))
}

/// Host reference of the CUDA device `probit::probit_write` (`csrc/src/probit_router.cuh`) for
/// arbitrary `(mode, taper_lo)`, preserving `bf16_round_f32` weight rounding, out-of-band
/// `inv_w = 1.0 / smk`, and [`SENTINEL_EID`] whenever out-of-band or the BF16-rounded ninth weight is not `> 0.0`.
pub fn probit_write_ref_with(
    sk: &[u32; BASE_TOPK + 1],
    pk: &[f32; BASE_TOPK + 1],
    delta: f32,
    sigma_l: f32,
    tau: f32,
    mode: ProbitMode,
    taper_lo: Option<f32>,
) -> ([i32; BASE_TOPK + 1], [f32; BASE_TOPK + 1]) {
    let smk: f32 = pk[..BASE_TOPK].iter().copied().sum();
    let mut ids = [SENTINEL_EID; BASE_TOPK + 1];
    let mut wts = [0.0f32; BASE_TOPK + 1];
    if is_in_band(delta, sigma_l, tau) {
        let raw = blend_in_band_with_f32(pk, smk, delta, sigma_l, tau, mode, taper_lo);
        for k in 0..BASE_TOPK {
            ids[k] = sk[k] as i32;
            wts[k] = bf16_round_f32(raw[k]);
        }
        let w9 = bf16_round_f32(raw[BASE_TOPK]);
        if w9 > 0.0 {
            ids[BASE_TOPK] = sk[BASE_TOPK] as i32;
            wts[BASE_TOPK] = w9;
        }
    } else {
        let inv_w = if smk > 0.0 { 1.0f32 / smk } else { 1.0f32 };
        for k in 0..BASE_TOPK {
            ids[k] = sk[k] as i32;
            wts[k] = bf16_round_f32(pk[k] * inv_w);
        }
    }
    (ids, wts)
}

/// Default `v0.1.5` (`ProbitMode::Ref`, hard cutoff) host reference of CUDA `probit::probit_write`.
pub fn probit_write_ref(
    sk: &[u32; BASE_TOPK + 1],
    pk: &[f32; BASE_TOPK + 1],
    delta: f32,
    sigma_l: f32,
    tau: f32,
) -> ([i32; BASE_TOPK + 1], [f32; BASE_TOPK + 1]) {
    probit_write_ref_with(sk, pk, delta, sigma_l, tau, ProbitMode::Ref, None)
}

/// Host reference of the CUDA device `probit::probit_write_k10` (`csrc/src/probit_router.cuh`),
/// preserving `bf16_round_f32` weight rounding, out-of-band `inv_w = 1.0 / smk`, and independent
/// [`SENTINEL_EID`] guards on both extra slots `8` and `9`.
pub fn probit_write_k10_ref(
    sk: &[u32; BASE_TOPK + 2],
    pk: &[f32; BASE_TOPK + 2],
    lg_b: [f32; 4],
    sigma_l: f32,
    tau: f32,
    taper_lo: Option<f32>,
) -> ([i32; BASE_TOPK + 2], [f32; BASE_TOPK + 2]) {
    let smk: f32 = pk[..BASE_TOPK].iter().copied().sum();
    let d9 = (lg_b[1] - lg_b[2]).max(0.0f32);
    let mut ids = [SENTINEL_EID; BASE_TOPK + 2];
    let mut wts = [0.0f32; BASE_TOPK + 2];
    if !is_in_band(d9, sigma_l, tau) {
        let inv_w = if smk > 0.0 { 1.0f32 / smk } else { 1.0f32 };
        for k in 0..BASE_TOPK {
            ids[k] = sk[k] as i32;
            wts[k] = bf16_round_f32(pk[k] * inv_w);
        }
        return (ids, wts);
    }
    let raw = blend_k10_f32(pk, smk, lg_b, sigma_l, tau, taper_lo);
    for k in 0..BASE_TOPK {
        ids[k] = sk[k] as i32;
        wts[k] = bf16_round_f32(raw[k]);
    }
    for slot in [BASE_TOPK, BASE_TOPK + 1] {
        let ws = bf16_round_f32(raw[slot]);
        if ws > 0.0 {
            ids[slot] = sk[slot] as i32;
            wts[slot] = ws;
        }
    }
    (ids, wts)
}

#[cfg(test)]
#[path = "probit_tests.rs"]
mod tests;
