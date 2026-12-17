//! Opt-in calibrated probit soft-boundary MoE routing for the CUDA backend (STQ MoE only, default OFF).
//!
//! The option contract is shared with Metal via [`erallm_assets::probit`]: `BackendLoadSpec::extra` keys
//! `probit_sigma=<f>` (linear depth ramp `sigma * (0.25 + 0.75 * l / max(1, nl - 1))`), `probit_sigmas=<csv>` (one
//! `sigma_l` per trunk layer) and `probit_tau=<f>` (default [`DEFAULT_TAU`]); `ERALLM_PROBIT_{SIGMA,SIGMAS,TAU}` are
//! read only when `extra` carries no probit key. With probit routing the engine routes `K + 1 = 9` experts per token
//! and blends slots `K - 1` / `K` by `q = Phi(delta / (sqrt(2) * sigma_l)) = 0.5 * (1 + erf(delta / (2 * sigma_l)))`
//! (`delta` = router-logit gap of the K-th and (K+1)-th selection) while `delta < tau * sigma_l`. Otherwise (and
//! always for the MTP layer, `sigma_l = 0`) the router emits the hard top-K weights and the dead-slot sentinel
//! [`SENTINEL_EID`] with weight 0 in slot `K`.
//!
//! Probit OFF: [`ProbitRequest::parse`] returns `Ok(None)`, the `_v4` view carries null / 0 / 0 probit fields and
//! the engine launches exactly the hard-router kernels with their original arguments.

use erallm_assets::probit::{
    blend_in_band_f32, check_stq_moe_store, MTP_LAYER_PREFIX, TRUNK_LAYER_PREFIX,
};
pub use erallm_assets::probit::{
    erf_pos_as, is_in_band, probit_q, ProbitCfg, ProbitRequest, ProbitSigma, BASE_TOPK,
    DEFAULT_TAU, ENV_SIGMA, ENV_SIGMAS, ENV_TAU, EXTRA_KEYS, KEY_SIGMA, KEY_SIGMAS, KEY_TAU,
};
use erallm_runtime::{Result, RuntimeError};

use crate::CheckpointBundle;

/// Expert id the CUDA router writes into a zero-weight slot (never `num_experts`, the decode shared-expert id).
pub const SENTINEL_EID: i32 = -1;
/// Single-GPU CUDA router expert limit.
pub const MAX_EXPERTS: usize = crate::MAX_CUDA_EXPERTS;

const TRUNK_PREFIX: &str = TRUNK_LAYER_PREFIX;

/// Geometry gate: the CUDA probit router covers exactly hard top-8 with normalized top-K probabilities over
/// `9..=256` experts (runtime top-9 plus a selectable 9th expert).
pub fn check_geometry(
    base_topk: usize,
    norm_topk_prob: bool,
    num_experts: usize,
) -> std::result::Result<(), String> {
    if base_topk != BASE_TOPK {
        return Err(format!(
            "probit routing supports only top-k {BASE_TOPK} checkpoints (got top-k {base_topk})"
        ));
    }
    if !norm_topk_prob {
        return Err("probit routing requires norm_topk_prob = true".into());
    }
    if num_experts <= BASE_TOPK || num_experts > MAX_EXPERTS {
        return Err(format!(
            "probit routing requires {}..={MAX_EXPERTS} experts (got {num_experts})",
            BASE_TOPK + 1
        ));
    }
    Ok(())
}

/// Store gate: every trunk layer and the MTP layer (when present) must be an STQ MoE layer with a raw BF16 router.
pub fn check_store(
    has_tensor: impl Fn(&str) -> bool,
    tensor_dtype: impl Fn(&str) -> Option<String>,
    nl: usize,
) -> std::result::Result<(), String> {
    check_stq_moe_store(has_tensor, tensor_dtype, TRUNK_PREFIX, MTP_LAYER_PREFIX, nl)
}

/// Resolve a parsed request against an opened checkpoint: geometry + store gates, then per-layer sigmas.
/// Runs on host metadata only, before any CUDA call or GPU allocation.
pub fn resolve_for_bundle(req: &ProbitRequest, bundle: &CheckpointBundle) -> Result<ProbitCfg> {
    let cfg = bundle.config();
    let store = bundle.store();
    check_geometry(cfg.top_k, bundle.norm_topk_prob(), cfg.num_experts)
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

#[inline]
fn bf16_round_f32(x: f32) -> f32 {
    erallm_assets::bf16_to_f32(erallm_assets::f32_to_bf16_u16(x))
}

/// Host reference of the CUDA device `probit::probit_write` (`csrc/src/probit_router.cuh`),
/// preserving `bf16_round_f32` weight rounding, out-of-band `inv_w = 1.0 / smk` multiplication,
/// and [`SENTINEL_EID`] whenever out-of-band or the BF16-rounded ninth weight is not `> 0.0`.
pub fn probit_write_ref(
    sk: &[u32; BASE_TOPK + 1],
    pk: &[f32; BASE_TOPK + 1],
    delta: f32,
    sigma_l: f32,
    tau: f32,
) -> ([i32; BASE_TOPK + 1], [f32; BASE_TOPK + 1]) {
    let smk: f32 = pk[..BASE_TOPK].iter().copied().sum();
    let mut ids = [SENTINEL_EID; BASE_TOPK + 1];
    let mut wts = [0.0f32; BASE_TOPK + 1];
    if is_in_band(delta, sigma_l, tau) {
        let raw = blend_in_band_f32(pk, smk, delta, sigma_l);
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

#[cfg(test)]
#[path = "probit_tests.rs"]
mod tests;
