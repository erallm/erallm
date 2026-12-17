//! PLE staging unpack (`ple_emb`) and the PLE key | value projection (`ple_kv`), split from `enc_ops.rs`.
use super::*;

impl<'a> Enc<'a> {
    /// PLE staging unpack: dispatches PR-B `k_ple_spec1_unif` (Q4PLES1 RAM-resident O(1)), `k_ple_emb_bf16`, or legacy 4-bit `k_ple_emb`.
    pub(super) fn ple_emb(
        &self,
        stage: (&BufferRef, u64),
        emb: (&BufferRef, u64),
        ctl: (&BufferRef, u64),
        mt: usize,
    ) {
        let cfg = crate::model_cfg::global_cfg();
        if q4ples1() {
            assert!(
                self.k.q4ples1.is_some(),
                "ple_emb: q4ples1 is active but Kern::bind_q4ples1 was not called before dispatch"
            );
        }
        if let Some(sp) = &self.k.q4ples1 {
            let use_8s = sp.num_shards > 4;
            let kname = if use_8s {
                super::bf16d::K_PLE_SPEC1_UNIF_8S
            } else {
                "k_ple_spec1_unif"
            };
            let e = self.b(kname);
            e.set_compute_pipeline_state(&self.k.ps[kname]);
            for (i, (sb, delta)) in sp.code_shards[..4].iter().enumerate() {
                e.set_buffer(i as u64, Some(sb), *delta);
            }
            e.set_buffer(4, Some(&sp.scales_buf), 0);
            e.set_buffer(5, Some(stage.0), stage.1);
            e.set_buffer(6, Some(&sp.mult_mask), 0);
            e.set_buffer(7, Some(&sp.scale_lo_step), 0);
            e.set_buffer(8, Some(&sp.mu_fp8), 0);
            e.set_buffer(9, Some(&sp.mu_scale), 0);
            e.set_buffer(10, Some(emb.0), emb.1);
            e.set_buffer(11, Some(ctl.0), ctl.1);
            let cfg0 = [
                sp.code_bytes,
                sp.shard_rows,
                nslot() as u32,
                sp.scales_delta,
            ];
            let cfg1 = [
                sp.flags,
                sp.total_rows,
                sp.weight_scale.to_bits(),
                if use_8s {
                    cfg.ple_head_dim as u32
                } else {
                    0u32
                },
            ];
            e.set_bytes(12, 16, cfg0.as_ptr() as *const _);
            e.set_bytes(13, 16, cfg1.as_ptr() as *const _);
            if use_8s {
                for (i, (sb, delta)) in sp.code_shards[4..].iter().enumerate() {
                    e.set_buffer((14 + i) as u64, Some(sb), *delta);
                }
            }
            e.dispatch_thread_groups(
                MTLSize::new(cfg.ple_heads as u64, mt as u64, 1),
                MTLSize::new(32, 1, 1),
            );
        } else if ple_bf16() {
            let e = self.b("k_ple_emb_bf16");
            e.set_compute_pipeline_state(&self.k.ps["k_ple_emb_bf16"]);
            e.set_buffer(0, Some(stage.0), stage.1);
            e.set_buffer(1, Some(emb.0), emb.1);
            e.set_buffer(2, Some(ctl.0), ctl.1);
            let ns = nslot() as u32;
            let ws = ple_weight_scale();
            e.set_bytes(3, 4, &ns as *const u32 as *const _);
            e.set_bytes(4, 4, &ws as *const f32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((cfg.d / 256) as u64, mt as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        } else {
            self.run2("k_ple_emb", &[stage, emb, ctl], cfg.d / 256, mt, 256);
        }
    }
    /// PLE key|value projection for arbitrary `mt` (`stq_dense`, `a8_mma_pf`, `a8_g128`, or chunked `k_plekv`).
    pub(crate) fn ple_kv(
        &self,
        s: &Scr,
        a: &BufferRef,
        p: &PleW,
        ctl: (&BufferRef, u64),
        mt: usize,
    ) {
        let cfg = crate::model_cfg::global_cfg();
        let (d, h, ple_kv_n) = (cfg.d, cfg.h(), (cfg.hc + 1) * cfg.d);
        if let Some((sk, sv)) = p.stq_kv {
            self.stq_dense(
                s,
                a,
                &sk,
                (&s.emb, 0),
                d,
                false,
                (&s.proj, 0),
                ple_kv_n,
                0,
                mt,
            );
            self.stq_dense(
                s,
                a,
                &sv,
                (&s.emb, 0),
                d,
                false,
                (&s.proj, 0),
                ple_kv_n,
                h,
                mt,
            );
        } else if p.kv.is_bf16() {
            self.a8_g128(a, &p.kv, (&s.emb, 0), d, (&s.proj, 0), ple_kv_n, 0, ctl, mt);
        } else if self.use_pf(mt)
            && !p.kv.fr
            && p.kv.bits == 8
            && (p.kv.gs == 64 || p.kv.gs == 128)
            && mma8_cfg("k_plekv", &p.kv, mt).is_none()
            && self.k.ps.contains_key("k_a8_mma_pf")
        {
            if let Some(mps) = crate::mps_pf::require_scr(s.mps_pf_on, s.mps_pf.as_ref(), "PLE kv")
                .filter(|_| mt >= crate::mps_pf::MPS_PF_MIN_M)
            {
                self.w6i_a8_h16_pf(mps, a, &p.kv, (&s.emb, 0), d, (&s.proj, 0), ple_kv_n, 0, mt);
            } else {
                self.a8_mma_pf(a, &p.kv, (&s.emb, 0), d, (&s.proj, 0), ple_kv_n, 0, mt);
            }
        } else if !p.kv.fr && p.kv.bits == 8 && p.kv.gs == 128 {
            self.a8_g128(a, &p.kv, (&s.emb, 0), d, (&s.proj, 0), ple_kv_n, 0, ctl, mt);
        } else if !self.w6h_ple_kv(s, a, &p.kv, ctl, mt) {
            self.dense(s, "k_plekv", mt, a, &p.kv, &s.emb, &s.proj);
        }
    }
}
