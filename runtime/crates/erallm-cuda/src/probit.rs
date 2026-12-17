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

pub use erallm_assets::probit::{
    ProbitCfg, ProbitRequest, ProbitSigma, DEFAULT_TAU, ENV_SIGMA, ENV_SIGMAS, ENV_TAU, EXTRA_KEYS,
    KEY_SIGMA, KEY_SIGMAS, KEY_TAU,
};
use erallm_runtime::{Result, RuntimeError};

use crate::CheckpointBundle;

/// Expert id the CUDA router writes into a zero-weight slot (never `num_experts`, the decode shared-expert id).
pub const SENTINEL_EID: i32 = -1;
/// Base (hard) top-K supported by the probit router; the runtime top-K is `BASE_TOPK + 1`.
pub const BASE_TOPK: usize = 8;
/// Single-GPU CUDA router expert limit.
pub const MAX_EXPERTS: usize = crate::MAX_CUDA_EXPERTS;

const TRUNK_PREFIX: &str = "language_model.model.layers.";
const MTP_LAYER_PREFIX: &str = "language_model.mtp.layers.0.";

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
    let mut prefixes: Vec<String> = (0..nl).map(|l| format!("{TRUNK_PREFIX}{l}.")).collect();
    let mtp = MTP_LAYER_PREFIX.to_string();
    if has_tensor(&format!("{mtp}mlp.gate.weight"))
        || has_tensor(&format!("{mtp}mlp.switch_mlp.gate_proj.trellis"))
        || has_tensor(&format!("{mtp}mlp.switch_mlp.gate_proj.g0.trellis"))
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

/// Host reference of the device `stq_probit_erf_pos` (Abramowitz-Stegun 7.1.26, `x >= 0`), same `f32` op order.
pub fn erf_pos_as(x: f32) -> f32 {
    let t = 1.0f32 / (1.0f32 + 0.327_591_1f32 * x);
    let poly = (((((1.061_405_4f32 * t - 1.453_152_1f32) * t) + 1.421_413_8f32) * t
        - 0.284_496_72f32)
        * t
        + 0.254_829_6f32)
        * t;
    1.0f32 - poly * (-x * x).exp()
}

/// Host reference of the device `probit_q`: `q = 0.5 * (1 + erf(delta / (2 * sigma_l)))`.
pub fn probit_q(delta: f32, sigma_l: f32) -> f32 {
    0.5f32 * (1.0f32 + erf_pos_as(delta / (2.0f32 * sigma_l)))
}

#[cfg(test)]
#[path = "probit_tests.rs"]
mod tests;
