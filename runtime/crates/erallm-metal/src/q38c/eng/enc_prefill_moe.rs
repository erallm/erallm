use super::*;

/// Bind `bufs` at buffer slots `0..bufs.len()`.
fn bind(e: &ComputeCommandEncoderRef, bufs: &[(&BufferRef, u64)]) {
    for (i, (b, o)) in bufs.iter().enumerate() {
        e.set_buffer(i as u64, Some(b), *o);
    }
}

impl<'a> Enc<'a> {
    /// Residual write + MLP HC for all `mt` rows, then router / shared expert / routed MoE / write-back in
    /// `<= 256`-row sub-batches (`k_stq_moe_plan_pf` caps a plan at 256 rows; one sub-batch when `mt <= 256`).
    pub(super) fn prefill_moe(&self, s: &Scr, ly: &Layer, pos: usize, mt: usize, pf_on: bool) {
        let mcfg = crate::model_cfg::global_cfg();
        let a: &BufferRef = &ly.a;
        // 4. Residual branch write + MLP HC.
        let stq_wr = ly.stq_gdn.is_some() || ly.stq_attn.is_some();
        if stq_wr && self.w6c_hc_on(s, mt) {
            // ADR-0003 Wave 6C: `k_stq_hc_write` fused into the HC RMSNorm kernel (`h += br * prev_inj`).
            self.hc_w6_pf(s, a, &ly.hm, mt, Some((&s.stq_br, &s.inj)));
        } else {
            if stq_wr {
                self.run2(
                    "k_stq_hc_write",
                    &[(&s.h, 0), (&s.stq_br, 0), (&s.inj, 0)],
                    mcfg.h_tgs256(),
                    mt,
                    256,
                );
            } else {
                self.run2(
                    "k_sum_write",
                    &[(&s.part, 0), (&s.inj, 0), (&s.h, 0)],
                    mcfg.h_tgs256(),
                    mt,
                    256,
                );
            }
            self.hc(s, a, &ly.hm, true, mt);
        }
        // ADR-0003 Wave 6A (`ERALLM_METAL_WAVE6_PF_MOE2048=1`): the whole chunk (`M <= 4096`) in ONE MoE pass.
        if self.w6_moe_on(s, mt, pf_on) {
            self.prefill_moe_rows(s, ly, pos, 0, mt, pf_on, true);
            return;
        }
        let sub = if pf_on {
            crate::wave2::PF_SUB_M
        } else {
            mt.max(1)
        };
        for (r0, rows) in crate::wave2::sub_batches(mt, sub) {
            self.prefill_moe_rows(s, ly, pos, r0, rows, pf_on, false);
        }
    }

    /// 5. Batched Router + Shared Expert + Grouped-Expert STQ MoE for rows `[r0, r0 + mt)` (M2 MMA `*_pf` for
    /// mt > 6, legacy M<=32 otherwise). MoE-local scratch (`rs`, `eid`, `ew`, `gu`, `act`, `sact`, `pd`) is row-0 based.
    /// `w6`: the Wave 6A whole-chunk routed path (`w6_moe_on` already validated it).
    #[allow(clippy::too_many_arguments)]
    fn prefill_moe_rows(
        &self,
        s: &Scr,
        ly: &Layer,
        pos: usize,
        r0: usize,
        mt: usize,
        pf_on: bool,
        w6: bool,
    ) {
        let mcfg = crate::model_cfg::global_cfg();
        let a: &BufferRef = &ly.a;
        let x = (&*s.mixed, (4 * mcfg.d * r0) as u64);
        let ctl = (&*s.ctl, (4 * CTLW * (pos + r0)) as u64);
        let r = ly
            .rtr
            .as_ref()
            .expect("prefill_layer: STQ layer requires BF16 router");
        assert_eq!(r.bits, 16, "prefill_layer: expected BF16 router");
        let use_moe_pf = w6 || (pf_on && mt > 6 && self.k.ps.contains_key("k_stq_egu_mma_pf"));
        self.prefill_router(s, a, r, x, mt, use_moe_pf, w6, ly.idx);
        self.prefill_shared_gu(s, ly, x, ctl, mt);
        let sp = ly
            .stq_pe
            .expect("prefill_layer: requires STQ routed MoE pool");
        if w6 {
            self.w6_moe_routed(s, a, &sp, x, mt);
        } else if use_moe_pf {
            self.prefill_moe_plan_pf(s, mt);
            if self.w2_moe_ready(s) {
                self.w2_moe_routed(s, a, &sp, x, mt);
            } else {
                self.prefill_routed_pf(s, a, &sp, x, mt);
            }
        } else {
            self.prefill_routed_legacy(s, a, &sp, x, mt);
        }
        self.prefill_shared_dn_write(s, ly, r0, ctl, mt, w6);
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_router(
        &self,
        s: &Scr,
        a: &BufferRef,
        r: &M,
        x: (&BufferRef, u64),
        mt: usize,
        use_moe_pf: bool,
        w6: bool,
        layer_idx: usize,
    ) {
        let mcfg = crate::model_cfg::global_cfg();
        // `cfg.w` = bits of the layer's probit `sigma_l` (0 = hard top-K; probit-off kernels never read it).
        let sigma_bits = mcfg.probit_sigma_bits(layer_idx);
        if use_moe_pf {
            if w6 {
                let n = "k_rtr_bf16_h16_w6";
                let e = self.b(n);
                e.set_compute_pipeline_state(s.w6.pipe(n));
                bind(e, &[(a, r.q), x, (&s.rs, 0)]);
                let cfg_r = [rsh() as u32, mt as u32, 0u32, 0u32];
                e.set_bytes(3, 16, cfg_r.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(mcfg.ne.div_ceil(128) as u64, mt.div_ceil(64) as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
            } else {
                let e = self.b("k_rtr_bf16_mma_pf");
                e.set_compute_pipeline_state(&self.k.ps["k_rtr_bf16_mma_pf"]);
                bind(e, &[(a, r.q), x, (&s.rs, 0)]);
                let cfg_r = [rsh() as u32, mt as u32, 0u32, 0u32];
                e.set_bytes(3, 16, cfg_r.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((mcfg.ne / 32) as u64, mt.div_ceil(32) as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
            }
            let e = self.b("k_rtr_topk_pf");
            e.set_compute_pipeline_state(&self.k.ps["k_rtr_topk_pf"]);
            bind(e, &[(&s.rs, 0), (&s.eid, 0), (&s.ew, 0)]);
            let cfg_t = [rsh() as u32, mt as u32, 0u32, sigma_bits];
            e.set_bytes(3, 16, cfg_t.as_ptr() as *const _);
            if mcfg.probit.is_some() {
                e.set_buffer(
                    4,
                    Some(&s.probit_stats),
                    crate::probit::stats_buf_offset(layer_idx, mcfg.nl),
                );
            }
            e.dispatch_thread_groups(g1(mt), MTLSize::new(256, 1, 1));
        } else {
            let e = self.b("k_rtr_bf16_topk_m32");
            e.set_compute_pipeline_state(&self.k.ps["k_rtr_bf16_topk_m32"]);
            bind(
                e,
                &[
                    (a, r.q),
                    x,
                    (&s.rs, 0),
                    (&s.eid, 0),
                    (&s.ew, 0),
                    (&s.ctr, 0),
                ],
            );
            let cfg_rtr = [rsh() as u32, mt as u32, 0u32, sigma_bits];
            e.set_bytes(6, 16, cfg_rtr.as_ptr() as *const _);
            if mcfg.probit.is_some() {
                e.set_buffer(
                    7,
                    Some(&s.probit_stats),
                    crate::probit::stats_buf_offset(layer_idx, mcfg.nl),
                );
            }
            e.dispatch_thread_groups(g1(mcfg.rtr_tgs()), MTLSize::new(256, 1, 1));
        }
    }

    fn prefill_shared_gu(
        &self,
        s: &Scr,
        ly: &Layer,
        x: (&BufferRef, u64),
        ctl: (&BufferRef, u64),
        mt: usize,
    ) {
        let mcfg = crate::model_cfg::global_cfg();
        let (d, sh_i) = (mcfg.d, mcfg.sh_inter);
        let a: &BufferRef = &ly.a;
        if let Some(sh) = ly.stq_shx {
            self.stq_dense(s, a, &sh.gate, x, d, false, (&s.rs, 0), rsh(), ne(), mt);
            self.stq_dense(
                s,
                a,
                &sh.up,
                x,
                d,
                false,
                (&s.rs, 0),
                rsh(),
                ne() + sh_i,
                mt,
            );
        } else if ly.rsh.gs == 128 {
            self.a8_g128(a, &ly.rsh, x, d, (&s.rs, 0), rsh(), ne(), ctl, mt);
        } else {
            for t in 0..mt as u64 {
                self.gemv_o(
                    "k_rsh",
                    a,
                    &ly.rsh,
                    (x.0, x.1 + 4 * d as u64 * t),
                    (&s.rs, 4 * (rsh() as u64 * t + ne() as u64)),
                );
            }
        }
    }

    fn prefill_moe_plan_pf(&self, s: &Scr, mt: usize) {
        let mcfg = crate::model_cfg::global_cfg();
        let e = self.b("k_stq_moe_plan_pf");
        e.set_compute_pipeline_state(&self.k.ps["k_stq_moe_plan_pf"]);
        bind(
            e,
            &[
                (&s.eid, 0),
                (&s.stq_slots, 0),
                (&s.stq_tasks, 0),
                (&s.stq_ia_egu, 0),
                (&s.stq_ia_edn, 0),
                (&s.stq_ntasks, 0),
            ],
        );
        let cfg_p = [mt as u32, ne() as u32, 0u32, 0u32];
        e.set_bytes(6, 16, cfg_p.as_ptr() as *const _);
        e.dispatch_thread_groups(g1(1), MTLSize::new(mcfg.ne as u64, 1, 1));
    }

    /// Baseline M2 grouped-expert MMA (`k_stq_egu_mma_pf` -> `k_stq_egu_act_pf` -> `k_stq_edn_mma_pf`).
    fn prefill_routed_pf(
        &self,
        s: &Scr,
        a: &BufferRef,
        sp: &StqPe,
        x: (&BufferRef, u64),
        mt: usize,
    ) {
        let mcfg = crate::model_cfg::global_cfg();
        let plan: [(&BufferRef, u64); 3] =
            [(&s.stq_tasks, 0), (&s.stq_slots, 0), (&s.stq_ntasks, 0)];
        {
            let e = self.b("k_stq_egu_mma_pf");
            e.set_compute_pipeline_state(&self.k.ps["k_stq_egu_mma_pf"]);
            let b = [
                (a, sp.tr_gu),
                (a, sp.su_gu),
                (a, sp.sv_gu),
                (a, sp.em_g),
                x,
                (&s.gu, 0),
            ];
            bind(e, &[&b[..], &plan[..]].concat());
            e.dispatch_thread_groups_indirect(&s.stq_ia_egu, 0, MTLSize::new(256, 1, 1));
        }
        {
            let nslots = mt * mcfg.topk;
            let nslots_u32 = nslots as u32;
            let e = self.b("k_stq_egu_act_pf");
            e.set_compute_pipeline_state(&self.k.ps["k_stq_egu_act_pf"]);
            e.set_buffer(0, Some(&s.gu), 0);
            e.set_buffer(1, Some(&s.act), 0);
            e.set_bytes(2, 4, &nslots_u32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(mcfg.inter.div_ceil(256) as u64, nslots as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        let e = self.b("k_stq_edn_mma_pf");
        e.set_compute_pipeline_state(&self.k.ps["k_stq_edn_mma_pf"]);
        let b = [
            (a, sp.tr_dn),
            (a, sp.su_dn),
            (a, sp.sv_dn),
            (a, sp.em_d),
            (&s.act, 0),
            (&s.pd, 0),
        ];
        bind(e, &[&b[..], &plan[..]].concat());
        e.dispatch_thread_groups_indirect(&s.stq_ia_edn, 0, MTLSize::new(256, 1, 1));
    }

    /// Legacy M<=32 ragged MoE (`k_stq_moe_plan_m32` -> split / single-pass gate-up -> `k_stq_edn_rag`).
    fn prefill_routed_legacy(
        &self,
        s: &Scr,
        a: &BufferRef,
        sp: &StqPe,
        x: (&BufferRef, u64),
        mt: usize,
    ) {
        let mcfg = crate::model_cfg::global_cfg();
        let tn: [(&BufferRef, u64); 2] = [(&s.stq_tasks, 0), (&s.stq_ntasks, 0)];
        {
            let e = self.b("k_stq_moe_plan_m32");
            e.set_compute_pipeline_state(&self.k.ps["k_stq_moe_plan_m32"]);
            bind(
                e,
                &[
                    (&s.eid, 0),
                    (&s.stq_tasks, 0),
                    (&s.stq_ia_egu, 0),
                    (&s.stq_ia_edn, 0),
                    (&s.stq_ntasks, 0),
                ],
            );
            let cfg_p = [mt as u32, ne() as u32, 0u32, 0u32];
            e.set_bytes(5, 16, cfg_p.as_ptr() as *const _);
            e.dispatch_thread_groups(g1(1), MTLSize::new(mcfg.ne as u64, 1, 1));
        }
        let run_ia = |name: &str, bufs: &[(&BufferRef, u64)], ia: &BufferRef, off: u64, th: u64| {
            let e = self.b(name);
            e.set_compute_pipeline_state(&self.k.ps[name]);
            bind(e, bufs);
            e.dispatch_thread_groups_indirect(ia, off, MTLSize::new(th, 1, 1));
        };
        if egu_split_on() {
            let b = [(a, sp.tr_gu), (a, sp.su_gu), (a, sp.em_g), x, (&s.gu, 0)];
            let th = crate::stq_kern::STQ_EGU_GU_THREADS;
            run_ia(
                "k_stq_egu_gu",
                &[&b[..], &tn[..]].concat(),
                &s.stq_ia_egu,
                0,
                th,
            );
            let b = [(a, sp.sv_gu), (a, sp.em_g), (&s.gu, 0), (&s.act, 0)];
            let th = crate::stq_kern::STQ_EGU_ACT_THREADS;
            run_ia(
                "k_stq_egu_act",
                &[&b[..], &tn[..]].concat(),
                &s.stq_ia_egu,
                16,
                th,
            );
        } else {
            let b = [
                (a, sp.tr_gu),
                (a, sp.su_gu),
                (a, sp.sv_gu),
                (a, sp.em_g),
                x,
                (&s.act, 0),
            ];
            let th = crate::stq_kern::STQ_EGU_THREADS;
            run_ia(
                "k_stq_egu_rag",
                &[&b[..], &tn[..]].concat(),
                &s.stq_ia_egu,
                16,
                th,
            );
        }
        let b = [
            (a, sp.tr_dn),
            (a, sp.su_dn),
            (a, sp.sv_dn),
            (a, sp.em_d),
            (&s.act, 0),
            (&s.pd, 0),
        ];
        let th = crate::stq_kern::STQ_EDN_THREADS;
        run_ia(
            "k_stq_edn_rag",
            &[&b[..], &tn[..]].concat(),
            &s.stq_ia_edn,
            0,
            th,
        );
    }

    /// Shared-expert SwiGLU + down projection, then `k_moe_write` (`k_moe_write_w6` when `w6`) into rows
    /// `[r0, r0 + mt)` of `h`.
    fn prefill_shared_dn_write(
        &self,
        s: &Scr,
        ly: &Layer,
        r0: usize,
        ctl: (&BufferRef, u64),
        mt: usize,
        w6: bool,
    ) {
        let mcfg = crate::model_cfg::global_cfg();
        let (d, h, hc) = (mcfg.d, mcfg.h(), mcfg.hc);
        let (topk, sh_i, pds) = (mcfg.topk, mcfg.sh_inter, mcfg.pd_slots());
        let a: &BufferRef = &ly.a;
        if w6 {
            assert!(
                ne() % 4 == 0 && sh_i % 4 == 0 && rsh() % 4 == 0,
                "k_stq_sact_w6 requires 4-aligned ne/sh_i/rsh (got ne={}, sh_i={sh_i}, rsh={})",
                ne(),
                rsh()
            );
            let n = "k_stq_sact_w6";
            let e = self.b(n);
            e.set_compute_pipeline_state(s.w6.pipe(n));
            e.set_buffer(0, Some(&s.rs), (4 * ne()) as u64);
            e.set_buffer(1, Some(&s.sact), 0);
            let cfg_s = [rsh() as u32, mt as u32, 0u32, 0u32];
            e.set_bytes(2, 16, cfg_s.as_ptr() as *const _);
            let n4 = mt * (sh_i / 4);
            e.dispatch_thread_groups(
                MTLSize::new(n4.div_ceil(256) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
        } else {
            let e = self.b("k_stq_sact");
            e.set_compute_pipeline_state(&self.k.ps["k_stq_sact"]);
            e.set_buffer(0, Some(&s.rs), (4 * ne()) as u64);
            e.set_buffer(1, Some(&s.sact), 0);
            let rs_st = rsh() as u32;
            e.set_bytes(2, 4, &rs_st as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(mcfg.sact_tgs() as u64, mt as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        if let Some(sh) = ly.stq_shx {
            let y = (&*s.pd, 0u64);
            self.stq_dense(
                s,
                a,
                &sh.down,
                (&s.sact, 0),
                sh_i,
                false,
                y,
                pds * d,
                topk * d,
                mt,
            );
        } else if ly.sdn.gs == 128 {
            let y = (&*s.pd, 0u64);
            self.a8_g128(
                a,
                &ly.sdn,
                (&s.sact, 0),
                sh_i,
                y,
                pds * d,
                topk * d,
                ctl,
                mt,
            );
        } else {
            for t in 0..mt as u64 {
                self.gemv_o(
                    "k_sdn",
                    a,
                    &ly.sdn,
                    (&s.sact, 4 * sh_i as u64 * t),
                    (&s.pd, 4 * (pds * d) as u64 * t + 4 * (topk * d) as u64),
                );
            }
        }
        // Wave 6A: `k_moe_write_w6` skips `eid >= NE` slots (their `pd` rows were never written by the planner path).
        if w6 {
            self.w6_moe_write(s, ly, mt);
            return;
        }
        self.run2(
            "k_moe_write",
            &[
                (&s.pd, 0),
                (&s.ew, 0),
                (a, ly.sgw),
                (&s.mixed, (4 * d * r0) as u64),
                (&s.inj, (4 * hc * r0) as u64),
                (&s.h, (4 * h * r0) as u64),
            ],
            mcfg.h_tgs256(),
            mt,
            256,
        );
    }
}
