//! q38-8qd: Had128 + FRT1-g128 (89.4 MB) -> GPU Top-2048 -> Exact aff8 Rescore for 248k lm_head
//! Reference: big/research_radar/RADAR_R8.md & big/lmh38/src/lib.rs.
//!
//! Pipeline (fixed grids, ZERO CPU sync, handles BOTH greedy argmax AND Top-p/Top-K sampling via top_logits[2048]):
//!   1. k_had128      (20 TGs x 64 thr):    x_had = blkdiag(H_128)(sgn * x)
//!   2. k_frt1_scan   (970 TGs x 256 thr):  1-plane FRT1-g128 scan of all V=248,320 rows (89.4 MB coalesced!)
//!                                          5 K-blocks x 4 groups (8 KB float T[128][16] -> 4 TGs/core, zero K-split!)
//!                                          -> scores[V] (0.99 MB, SLC-hot) + tg_minmax[970]
//!      (Also provides k_frt1_scan_obc: 2 K-blocks x 10 groups using OBC halved half T[320][8] = 5 KB!)
//!   3. k_stats       (1 TG x 256 thr):     global [g_min, g_max, inv_scale] + zeroes hist[2048] & cnt[2]
//!   4. k_hist        (243 TGs x 256 thr):  2048-bin linear histogram of SLC-hot scores[V] (8 KB TG local hist)
//!   5. k_cutoff      (1 TG x 256 thr):     finds exact bucket b_cut, n_strict, n_tie for TOPK=2048
//!   6. k_compact     (243 TGs x 256 thr):  emits exact 2048 unique candidate row IDs into cand[2048]
//!   7. k_aff8_rescore(256 TGs x 256 thr):  8 simdgroups/TG, exact lmh38 `affrow` on 2048 rows (5.57 MB)
//!                                          -> top_logits[2048] + tg_best[256]
//!   8. k_argmax_final(1 TG x 256 thr):     final argmax over 256 TGs (ties -> lowest row)
//!
//! Also provides dense reference (`k_aff8_dense` + `k_argmax_dense`) using identical `affrow` arithmetic.
use crate::lmh38;
use std::fmt::Write;

pub const V: usize = 248320;
pub const D: usize = 2560;
pub const G128: usize = D / 128; // 20
pub const NG64: usize = D / 64; // 40
pub const TOPK: usize = 2048;
/// rows always rescored (largest FRT1 reconstruction error), after the TOPK candidates
pub const NF: usize = 256;
pub const NTG_SCAN: usize = V / 256; // 970
pub const NTG_HIST: usize = (V + 1023) / 1024; // 243
pub const NTG_RESCORE: usize = TOPK / 8; // 256
pub const NTG_DENSE: usize = 640;

mod frt1;
mod msl;
mod msl_argmax;
mod stq_head;
#[cfg(test)]
mod tests_argmax;
#[cfg(all(test, target_os = "macos"))]
mod tests_frt1_gpu;

pub use frt1::Frt1;
use frt1::{fwht128, sign128};
use metal::*;
use msl::scan_m;
pub use msl::{lmh_frt1_msl, lmh_frt1_msl_for, mmax_lm, MMAX_LM};
pub use msl_argmax::{
    k6_lm_argmax_msl, lm_argmax_batch_out_offs, lm_argmax_from_env, lm_argmax_kernel_name,
    lm_argmax_kernel_names, lm_argmax_partial_bytes, lm_argmax_uniform_x_stride,
    lmh_argmax_msl_for, validate_lm_argmax_shape, ENV_WAVE6_LM_ARGMAX, LM_ARGMAX_M_MAX,
    LM_ARGMAX_REDUCE, LM_ARGMAX_REDUCE_THREADS, LM_ARGMAX_THREADS, PART_BAD, PART_BYTES,
    PART_NO_FINITE,
};
pub use stq_head::StqLmHead;

/// the greedy lm_head of the drivers: lmh38 (certified exact pruning), FRT1 top-K + exact aff8 (Q38_LMH=frt1), or STQ-K6
pub enum Lm {
    L38(lmh38::Lmh38),
    F1(Frt1),
    Stq(StqLmHead),
}
impl Lm {
    pub fn encode(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        match self {
            Lm::L38(l) => l.encode(e, x, x_off, out, out_off),
            Lm::F1(f) => f.encode(e, x, x_off, out, out_off),
            Lm::Stq(s) => s.encode(e, x, x_off, out, out_off),
        }
    }
    /// M = 1 MTP draft lm_head: STQ uses FRT1-g128 top-128 + exact STQ-K6 block rescore; aff8 delegates to `encode`.
    pub fn encode_draft(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        match self {
            Lm::Stq(s) => s.encode_draft(e, x, x_off, out, out_off),
            _ => self.encode(e, x, x_off, out, out_off),
        }
    }
    /// M tokens (x + xo[t] -> out + oo[t]): FRT1 shares one scan pass; STQ runs exact k_stq_k6_mma; lmh38 runs per token
    pub fn encode_m(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        xo: &[u64],
        out: &BufferRef,
        oo: &[u64],
    ) {
        match self {
            Lm::F1(f) if xo.len() >= 2 && !f.obc => f.encode_m(e, x, xo, out, oo),
            Lm::Stq(s) => s.encode_mg(e, x, xo, out, oo, None),
            _ => {
                for t in 0..xo.len() {
                    self.encode(e, x, xo[t], out, oo[t])
                }
            }
        }
    }
    pub fn encode_phat(&self, e: &ComputeCommandEncoderRef, out: &BufferRef, off: u64) {
        match self {
            Lm::F1(f) => f.encode_phat(e, out, off),
            Lm::Stq(s) => s.encode_phat(e, out, off),
            Lm::L38(_) => panic!("Q38_MTP_DYN needs Q38_LMH=frt1 or STQ lm_head"),
        }
    }
    /// encode_m with the R51 S2 gate (FRT1 and STQ; lmh38 runs unmasked)
    pub fn encode_mg(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        xo: &[u64],
        out: &BufferRef,
        oo: &[u64],
        gate: Option<(&BufferRef, &dyn Fn(usize, usize) -> Option<u64>)>,
    ) {
        match self {
            Lm::F1(f) if xo.len() >= 2 && !f.obc => f.encode_mg(e, x, xo, out, oo, gate),
            Lm::Stq(s) => s.encode_mg(e, x, xo, out, oo, gate),
            _ => self.encode_m(e, x, xo, out, oo),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frt1_supports_cfg_guards_hidden_dim_and_vocab() {
        assert!(Frt1::supports_cfg(
            &crate::model_cfg::ModelCfg::qwen38_125b()
        ));
        assert!(!Frt1::supports_cfg(&crate::model_cfg::ModelCfg::qwen4_35b()));
    }
}
