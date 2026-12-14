//! Exact dense affine-8 g64 `lm_head` greedy head for any `(d, vocab)` (Recipe B: `[248320, 2048]`).
//!
//! `encode` = the engine's own `k_lm` (one affine-8 row dot per vocab row into a private FP32 logits scratch) followed by
//! `k_argmax` (ties -> lowest row, non-finite -> `0xFFFFFFFF` sentinel) writing the token at `out + out_off`. It is the
//! [`super::Lm`] used when no pruned / FRT1 / STQ head supports the checkpoint geometry, so MTP drafting, the fused
//! MTP verify, and host-commit verify all keep a greedy head instead of dropping to an empty-draft path.
use metal::*;

/// `k_lm` grid of the dense engine path (`Enc::logits_t`): 640 threadgroups x 256 threads.
const LM_TGS: u64 = 640;

pub struct DenseLmHead {
    p_lm: ComputePipelineState,
    p_argmax: ComputePipelineState,
    lm_q: Buffer,
    lm_sb: Buffer,
    /// FP32 logits scratch `[vocab]` (reused serially by every `encode`, ordered by `eng::bar`).
    lg: Buffer,
    d: usize,
    vocab: usize,
}

impl DenseLmHead {
    /// `p_lm` / `p_argmax`: the `k_lm` / `k_argmax` pipelines (compiled for this `(d, vocab)`); `lm_q` u8 `[vocab][d]`,
    /// `lm_sb` packed `scale | bias << 16` `[vocab][d / 64]`.
    pub fn new(
        dev: &Device,
        p_lm: ComputePipelineState,
        p_argmax: ComputePipelineState,
        lm_q: Buffer,
        lm_sb: Buffer,
        d: usize,
        vocab: usize,
    ) -> Self {
        assert!(
            d > 0 && d % 64 == 0 && vocab > 0 && vocab <= u32::MAX as usize,
            "dense lm_head: d={d} vocab={vocab}"
        );
        assert!(
            lm_q.length() as usize >= vocab * d && lm_sb.length() as usize >= vocab * (d / 64) * 4,
            "dense lm_head: weight buffers ({} B, {} B) smaller than [{vocab}, {d}] affine-8 g64",
            lm_q.length(),
            lm_sb.length()
        );
        let lg = dev.new_buffer((vocab * 4) as u64, MTLResourceOptions::StorageModePrivate);
        Self {
            p_lm,
            p_argmax,
            lm_q,
            lm_sb,
            lg,
            d,
            vocab,
        }
    }

    /// Greedy token of the `d`-float row at `x + x_off` -> `u32` at `out + out_off`.
    pub fn encode(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        assert!(
            x_off + (self.d * 4) as u64 <= x.length() && out_off + 4 <= out.length(),
            "dense lm_head: x {x_off}+{} / out {out_off}+4 exceed buffers ({} B, {} B)",
            self.d * 4,
            x.length(),
            out.length()
        );
        crate::eng::bar(e); // Q38_CONC: order after the producer of x (no-op on serial encoders)
        e.set_compute_pipeline_state(&self.p_lm);
        e.set_buffer(0, Some(&self.lm_q), 0);
        e.set_buffer(1, Some(&self.lm_sb), 0);
        e.set_buffer(2, Some(x), x_off);
        e.set_buffer(3, Some(&self.lg), 0);
        e.dispatch_thread_groups(MTLSize::new(LM_TGS, 1, 1), MTLSize::new(256, 1, 1));
        crate::eng::bar(e);
        e.set_compute_pipeline_state(&self.p_argmax);
        e.set_buffer(0, Some(&self.lg), 0);
        e.set_buffer(1, Some(out), out_off);
        let (n, oi) = (self.vocab as u32, 0u32);
        e.set_bytes(2, 4, &n as *const u32 as *const _);
        e.set_bytes(3, 4, &oi as *const u32 as *const _);
        e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1024, 1, 1));
    }
}
