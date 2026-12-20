//! Pure-CPU Metal Shading Language (MSL 3.2) codegen for trellis-w15 STQ inference in `q38c`.
//! Strictly 0-GPU: generates MSL strings and validates codebook/mask/clamp invariants on CPU.
//!
//! All STQ decode helpers strictly use `TRELLIS_W15` (`WINDOW = 15`, `0x7FFF` mask, digest `"37f72431"`).
//! R87 `TRELLIS_W16` constants/unmasked paths are forbidden and asserted absent by unit tests.
#![allow(dead_code)]

use crate::model_cfg::ModelCfg;
use crate::stq::{
    assert_trellis_w15_digest, trellis_w15_pair, TRELLIS_W15, TRELLIS_W15_DIGEST, TRELLIS_W15_N_LO,
    WINDOW_MASK,
};
use std::fmt::Write;

/// Supported STQ rate tiers (u16 halfwords per 16x16 tile):
/// 2.75bpw (`{32, 42, 52, 64}`) and 4bpw (`{48, 56, 64, 72, 80, 96}`).
pub const STQ_RATES: [usize; 9] = [32, 42, 48, 52, 56, 64, 72, 80, 96];

/// Compile-time MMA token tile variants for K6 (`n=96`) dense trunk, `lm_head`, and M=32 batch prefill.
pub const STQ_K6_MS: [usize; 4] = [1, 3, 6, 32];

/// Maximum tasks emitted by `k_stq_moe_plan` (`M <= 6`, `TOPK <= 10` -> at most 60 slots; clamped to 64).
pub const STQ_MOE_MAX_TASKS: usize = 64;

/// Maximum tasks emitted by `k_stq_moe_plan_m32` (`M <= 32`, `TOPK <= 10` -> at most 320 slots; clamped to 320).
pub const STQ_MOE_PREFILL_MAX_TASKS: usize = 320;

/// Row cap of the baseline M2 GDN / MoE-plan prefill kernels (`256`); wider Wave 2 chunks (`PREFILL_M_MAX = 4096`)
/// run those stages in 256-row sub-batches (`crate::wave2::PF_SUB_M`).
pub const STQ_PF_MAX_M: usize = 256;

/// Expert-grouped MMA token tile width for M2 prefill (`k_stq_moe_plan_pf` / `k_stq_{egu,edn}_mma_pf`).
pub const STQ_MOE_PF_MTILE: usize = 16;

/// Exact worst-case tile count for `M <= 256`, `TOPK <= 10` (`nslots <= 2560`), `NE <= 512`, `MTILE = 16`:
/// `sum_e ceil(c_e / 16) <= NE + floor((nslots - NE) / 16) = 512 + 128 = 640`.
pub const STQ_MOE_PF_MAX_TILES: usize = 640;

/// Maximum routed slots in an M2 prefill chunk (`256 * 10 = 2560`, 35B uses `256 * 8 = 2048`).
pub const STQ_PF_MAX_SLOTS_CAP: usize = STQ_PF_MAX_M * 10;

/// K-splits of `k_stq_egu_rag` (4 tile pairs x `STQ_EGU_NKS` simdgroups per 128-col block; legacy single-pass A/B).
pub const STQ_EGU_NKS: usize = 4;

/// Threads per TG of `k_stq_egu_rag` (indirect dispatch grid from `k_stq_moe_plan*` at `ia_egu` offset 16).
pub const STQ_EGU_THREADS: u64 = (4 * STQ_EGU_NKS * 32) as u64;

/// Multi-TG Split-K factor for `k_stq_egu_gu` / `k_stq_egu_gu_m1` (grid `(I_H128, n_tasks, 2 * STQ_EGU_GU_SK)`).
/// Both 125B (`D_H128 = 20`) and 35B (`D_H128 = 16`) divide evenly by 4 (`5` and `4` H128 blocks/TG, zero chunk loop).
pub const STQ_EGU_GU_SK: usize = 4;

/// Intra-TG K-splits of `k_stq_egu_gu` / `k_stq_egu_gu_m1` (4 tile pairs x `STQ_EGU_GU_NKS` SGs).
pub const STQ_EGU_GU_NKS: usize = 2;

/// Threads per TG of `k_stq_egu_gu` / `k_stq_egu_gu_m1` (`4 * STQ_EGU_GU_NKS * 32`).
pub const STQ_EGU_GU_THREADS: u64 = (4 * STQ_EGU_GU_NKS * 32) as u64;

/// Threads per TG of `k_stq_egu_act` (2 SGs: `sg 0` reduces+H128+SwiGLU `slot0`, `sg 1` handles `slot1` if `count == 2`).
pub const STQ_EGU_ACT_THREADS: u64 = 64;

/// Intra-TG K-splits of `k_stq_edn_rag` / `k_stq_edn_rag_m1` (4 tile pairs x `STQ_EDN_NKS` SGs).
pub const STQ_EDN_NKS: usize = 2;

/// Threads per TG of `k_stq_edn_rag` / `k_stq_edn_rag_m1` (`4 * STQ_EDN_NKS * 32`).
pub const STQ_EDN_THREADS: u64 = (4 * STQ_EDN_NKS * 32) as u64;

/// Maximum deduplicated 128-row blocks rescored by `k_stq_lm_draft_rescore` for top-128 FRT1 candidates.
pub const STQ_LM_DRAFT_MAX_BLKS: usize = 128;

/// All kernel entry-point names emitted by `stq_msl()` / `stq_msl_for(cfg)`.
pub fn kernel_names() -> Vec<String> {
    let mut v = Vec::with_capacity(49);
    for n in STQ_RATES {
        v.push(format!("k_decall_w15_n{n}"));
    }
    v.extend(
        [
            "k_stq_h128_pre",
            "k_stq_h128_post",
            "k_stq_hc_write",
            "k_stq_sact",
            "k_stq_argmax_m",
            "k_stq_moe_plan",
            "k_stq_moe_plan_m32",
            "k_stq_egu_rag",
            "k_stq_egu_gu",
            "k_stq_egu_gu_m1",
            "k_stq_egu_act",
            "k_stq_edn_rag",
            "k_stq_edn_rag_m1",
            "k_stq_lm_dedup_blocks",
            "k_stq_lm_draft_rescore",
            "k_stq_lm_argmax_blocks",
            "k_stq_lm_phat_blocks",
            "k_stq_lm_phat_dense",
            "k_a8_g128",
            "k_a8_g128_m",
            "k_ple_emb_bf16",
            "k_ple_spec1_unif",
            "k_rtr_bf16_topk_m32",
            "k_stq_k6_red_h128",
            "k_stq_h128_pre_pf",
            "k_stq_k6_mma_pf",
            "k_stq_moe_plan_pf",
            "k_stq_egu_mma_pf",
            "k_stq_egu_act_pf",
            "k_stq_edn_mma_pf",
            "k_rtr_bf16_mma_pf",
            "k_rtr_topk_pf",
            "k_a8_mma_pf",
        ]
        .into_iter()
        .map(String::from),
    );
    for m in STQ_K6_MS {
        v.push(format!("k_stq_k6_mma_m{m}"));
    }
    for &(m, _, _) in &K6_GEMV_CFGS {
        v.push(k6_gemv_name(m));
    }
    for &(m, _, _) in &K6_SK_CFGS {
        v.push(k6_sk_name(m));
    }
    for w in 1..=6usize {
        v.push(format!("k_rtr_bf16_topk_m{w}"));
    }
    v.extend(WAVE2_KERNELS.iter().map(|n| n.to_string()));
    v
}

/// Generate the standalone MSL 3.2 library for `Qwen3.8-Flash-Next` (125B default). Never creates a Metal device.
pub fn stq_msl() -> String {
    stq_msl_for(&ModelCfg::qwen38_125b())
}

/// Generate the complete, standalone MSL 3.2 library parameterized for `cfg` (`Qwen3.8-Flash-Next` 125B or `Qwen4-35B-A3B`).
/// Never creates a Metal device.
pub fn stq_msl_for(cfg: &ModelCfg) -> String {
    assert_trellis_w15_digest();
    cfg.validate()
        .unwrap_or_else(|e| panic!("stq_msl_for invalid ModelCfg: {e}"));
    let mut s = String::with_capacity(104 * 1024);
    emit_header(&mut s, cfg);
    emit_decall_probes(&mut s);
    emit_h128_and_aux(&mut s, cfg);
    emit_k6_mma_kernels(&mut s);
    emit_k6_gemv_kernels(&mut s);
    emit_ragged_moe_kernels(&mut s, cfg);
    emit_lm_draft_rescore(&mut s, cfg);
    emit_a8_g128_kernels(&mut s);
    emit_ple_emb_bf16(&mut s);
    emit_q4ples1_unif(&mut s, cfg);
    emit_rtr_bf16_topk(&mut s, cfg);
    msl_prefill_k6::emit_m2_prefill_k6(&mut s);
    msl_prefill_moe::emit_m2_prefill_moe(&mut s, cfg);
    msl_prefill_wave2::emit_prefill_wave2(&mut s);
    s
}

mod msl_aux;
mod msl_core;
mod msl_k6_gemv;
mod msl_moe_rag;
mod msl_moe_split;
mod msl_prefill_k6;
mod msl_prefill_moe;
mod msl_prefill_wave2;
pub mod msl_prefill_wave6;
mod msl_router;
pub mod msl_wave6d_smat;
pub mod msl_wave6e;
#[cfg(test)]
mod tests_arch;
#[cfg(test)]
mod tests_core;
#[cfg(test)]
mod tests_gemv;
#[cfg(test)]
mod tests_wave4;
#[cfg(test)]
mod tests_wave6a;
#[cfg(test)]
mod tests_wave6a_cfg;
#[cfg(test)]
mod tests_wave6a_mma;
#[cfg(test)]
mod tests_wave6a_r2;
#[cfg(test)]
mod tests_wave6d;
#[cfg(test)]
mod tests_wave6d_mma;
#[cfg(test)]
mod tests_wave6e;
#[cfg(test)]
mod tests_wave6g2;
pub mod wave6d_cfg;

pub use msl_k6_gemv::{
    k6_gemv_msl, k6_gemv_name, k6_gemv_threads, k6_repack_tg_major, k6_sk_msl, k6_sk_name,
    k6_sk_threads, k6_split_k, wave4_k6_kernel_names, wave4_k6_library_src, K6_GEMV_CFGS,
    K6_SK_CFGS, WAVE4_K6_GEMV_CFGS, WAVE4_K6_SK_CFGS,
};
pub use msl_moe_split::{edn_rag_msl, egu_gu_m1_msl, egu_gu_msl};
pub use msl_prefill_wave2::WAVE2_KERNELS;
pub use msl_prefill_wave6::{wave6a_library_src, WAVE6A_KERNELS};
pub use msl_wave6d_smat::{wave6d_smat_library_src, WAVE6D_KERNELS};

use msl_aux::{emit_a8_g128_kernels, emit_lm_draft_rescore, emit_ple_emb_bf16, emit_q4ples1_unif};
use msl_core::{emit_decall_probes, emit_h128_and_aux, emit_header, emit_k6_mma_kernels};
use msl_k6_gemv::emit_k6_gemv_kernels;
use msl_moe_rag::emit_ragged_moe_kernels;
use msl_router::emit_rtr_bf16_topk;

mod msl_wave6h_hc2;
mod msl_wave6h_k6;
mod msl_wave6h_moe;
#[cfg(all(test, target_os = "macos"))]
mod tests_probit_cheap_taper_gpu;
#[cfg(all(test, target_os = "macos"))]
mod tests_probit_gpu;
#[cfg(all(test, target_os = "macos"))]
mod tests_probit_k10_gpu;
#[cfg(test)]
mod tests_wave6h;
#[cfg(all(test, target_os = "macos"))]
mod tests_wave6h_gpu;
pub mod wave6h_cfg;
