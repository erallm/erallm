use super::*;

impl<'a> Enc<'a> {
    pub(super) fn step_x_moe_fast(
        &self,
        s: &Scr,
        ly: &Layer,
        st: St,
        bx: Option<(&Bat, &[usize])>,
        bmx: Option<&BatM>,
        w6h_sact_done: bool,
    ) -> bool {
        let mcfg = crate::model_cfg::global_cfg();
        let (d, h) = (mcfg.d, mcfg.h());
        let (topk, inter, sh_i, pds) = (mcfg.topk, mcfg.inter, mcfg.sh_inter, mcfg.pd_slots());
        let mt = st.m;
        let ctl = (&*s.ctl, (4 * CTLW * st.c) as u64);
        let a: &BufferRef = &ly.a;
        if let Some(sp) = ly.stq_pe {
            if s.w6h.is_some() && mt <= MMAX && bx.is_none() && bmx.is_none() {
                self.w6h_moe_routed(s, ly, sp, ctl, self.ian.get() != 0, mt, w6h_sact_done);
                return true;
            }
            // trellis-w15 single indirect-dispatch ragged STQ MoE (pair-grouped c in {1, 2})
            let use_ctl = (self.ian.get() != 0 && mt <= MMAX) as u32;
            for c0 in (0..mt).step_by(MMAX) {
                let mc = (mt - c0).min(MMAX);
                {
                    let e = self.b("k_stq_moe_plan");
                    e.set_compute_pipeline_state(&self.k.ps["k_stq_moe_plan"]);
                    for (i, (b, o)) in [
                        (&*s.eid, (4 * topk * c0) as u64),
                        ctl,
                        (&*s.stq_tasks, 0),
                        (&*s.stq_ia_egu, 0),
                        (&*s.stq_ia_edn, 0),
                        (&*s.stq_ntasks, 0),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    let cfg = [
                        mc as u32,
                        if c0 == 0 { use_ctl } else { 0u32 },
                        ne() as u32,
                        0u32,
                    ];
                    e.set_bytes(6, 16, cfg.as_ptr() as *const _);
                    e.dispatch_thread_groups(g1(1), MTLSize::new(mcfg.ne as u64, 1, 1));
                }
                if egu_split_on() {
                    {
                        let kn = if mc == 1 {
                            "k_stq_egu_gu_m1"
                        } else {
                            "k_stq_egu_gu"
                        };
                        let e = self.b(kn);
                        e.set_compute_pipeline_state(&self.k.ps[kn]);
                        for (i, (b, o)) in [
                            (a, sp.tr_gu),
                            (a, sp.su_gu),
                            (a, sp.em_g),
                            (&*s.mixed, (4 * d * c0) as u64),
                            (&*s.gu, 0),
                            (&*s.stq_tasks, 0),
                            (&*s.stq_ntasks, 0),
                        ]
                        .iter()
                        .enumerate()
                        {
                            e.set_buffer(i as u64, Some(b), *o);
                        }
                        e.dispatch_thread_groups_indirect(
                            &s.stq_ia_egu,
                            0,
                            MTLSize::new(crate::stq_kern::STQ_EGU_GU_THREADS, 1, 1),
                        );
                    }
                    {
                        let e = self.b("k_stq_egu_act");
                        e.set_compute_pipeline_state(&self.k.ps["k_stq_egu_act"]);
                        for (i, (b, o)) in [
                            (a, sp.sv_gu),
                            (a, sp.em_g),
                            (&*s.gu, 0),
                            (&*s.act, (4 * topk * inter * c0) as u64),
                            (&*s.stq_tasks, 0),
                            (&*s.stq_ntasks, 0),
                        ]
                        .iter()
                        .enumerate()
                        {
                            e.set_buffer(i as u64, Some(b), *o);
                        }
                        e.dispatch_thread_groups_indirect(
                            &s.stq_ia_egu,
                            16,
                            MTLSize::new(crate::stq_kern::STQ_EGU_ACT_THREADS, 1, 1),
                        );
                    }
                } else {
                    let e = self.b("k_stq_egu_rag");
                    e.set_compute_pipeline_state(&self.k.ps["k_stq_egu_rag"]);
                    for (i, (b, o)) in [
                        (a, sp.tr_gu),
                        (a, sp.su_gu),
                        (a, sp.sv_gu),
                        (a, sp.em_g),
                        (&*s.mixed, (4 * d * c0) as u64),
                        (&*s.act, (4 * topk * inter * c0) as u64),
                        (&*s.stq_tasks, 0),
                        (&*s.stq_ntasks, 0),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    e.dispatch_thread_groups_indirect(
                        &s.stq_ia_egu,
                        16,
                        MTLSize::new(crate::stq_kern::STQ_EGU_THREADS, 1, 1),
                    );
                }
                {
                    let kn = if mc == 1 {
                        "k_stq_edn_rag_m1"
                    } else {
                        "k_stq_edn_rag"
                    };
                    let e = self.b(kn);
                    e.set_compute_pipeline_state(&self.k.ps[kn]);
                    for (i, (b, o)) in [
                        (a, sp.tr_dn),
                        (a, sp.su_dn),
                        (a, sp.sv_dn),
                        (a, sp.em_d),
                        (&*s.act, (4 * topk * inter * c0) as u64),
                        (&*s.pd, (4 * pds * d * c0) as u64),
                        (&*s.stq_tasks, 0),
                        (&*s.stq_ntasks, 0),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    e.dispatch_thread_groups_indirect(
                        &s.stq_ia_edn,
                        0,
                        MTLSize::new(crate::stq_kern::STQ_EDN_THREADS, 1, 1),
                    );
                }
            }
            {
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
                self.stq_dense(
                    s,
                    a,
                    &sh.down,
                    (&s.sact, 0),
                    sh_i,
                    false,
                    (&s.pd, 0),
                    pds * d,
                    topk * d,
                    mt,
                );
            } else if ly.sdn.gs == 128 {
                self.a8_g128(
                    a,
                    &ly.sdn,
                    (&s.sact, 0),
                    sh_i,
                    (&s.pd, 0),
                    pds * d,
                    topk * d,
                    ctl,
                    mt,
                );
            } else if let Some(c) = mma8_cfg("k_sdn", &ly.sdn, mt) {
                self.mma8(&c, a, &ly.sdn, (&s.sact, 0), (&s.pd, (4 * topk * d) as u64));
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
            self.run2(
                "k_moe_write",
                &[
                    (&s.pd, 0),
                    (&s.ew, 0),
                    (a, ly.sgw),
                    (&s.mixed, 0),
                    (&s.inj, 0),
                    (&s.h, 0),
                ],
                mcfg.h_tgs256(),
                mt,
                256,
            );
            return true;
        }
        if ly.sep && mcfg.is_125b_legacy() && moe_mma4_on() {
            // Q38_MOE_MMA4: plan (experts of the mt x 10 pairs) -> fused egu + silu(gate) * up into act (indirect) -> shared
            // sact -> edn into pd[0..10] (indirect) -> shared down -> moe_write. Same kernels for every M (column = token)
            assert!(
                self.k.pcnt.is_none() && mt <= 16,
                "Q38_MOE_MMA4: no Q38_MOE_PLANES, M <= 16"
            );
            let mp = &s.mp4;
            let e = self.b("k_moe_mma4_plan");
            e.set_compute_pipeline_state(&self.k.ps["k_moe_mma4_plan"]);
            for (i, b) in [&*s.eid, &mp[0], &mp[1], &mp[2], &mp[3], &mp[4], &mp[5]]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            let bb = mt as u32;
            e.set_bytes(7, 4, &bb as *const u32 as *const _);
            e.dispatch_thread_groups(g1(1), MTLSize::new(288, 1, 1));
            let e = self.b("k_moe_mma4_egu_act_b16");
            e.set_compute_pipeline_state(&self.k.ps["k_moe_mma4_egu_act_b16"]);
            for (i, (b, o)) in [
                (a, ly.egu.q),
                (a, ly.egu.sb),
                (&*s.mixed, 0),
                (&*s.act, 0),
                (&*mp[0], 0),
                (&*mp[1], 0),
                (&*mp[2], 0),
                (&*mp[3], 0),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.dispatch_thread_groups_indirect(&mp[4], 0, MTLSize::new(128, 1, 1));
            self.par_next();
            let e = self.b("k_moe_mma4_sact_m");
            e.set_compute_pipeline_state(&self.k.ps["k_moe_mma4_sact_m"]);
            e.set_buffer(0, Some(&s.rs), 0);
            e.set_buffer(1, Some(&s.sact), 0);
            e.dispatch_thread_groups(MTLSize::new(3, mt as u64, 1), MTLSize::new(256, 1, 1));
            let e = self.b("k_moe_mma4_edn_b16");
            e.set_compute_pipeline_state(&self.k.ps["k_moe_mma4_edn_b16"]);
            for (i, (b, o)) in [
                (a, ly.ed.q),
                (a, ly.ed.sb),
                (&*s.act, 0),
                (&*s.pd, 0),
                (&*mp[0], 0),
                (&*mp[1], 0),
                (&*mp[2], 0),
                (&*mp[3], 0),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.dispatch_thread_groups_indirect(&mp[5], 0, MTLSize::new(128, 1, 1));
            self.par_next();
            if let Some(c) = mma8_cfg("k_sdn", &ly.sdn, mt) {
                self.mma8(&c, a, &ly.sdn, (&s.sact, 0), (&s.pd, 4 * 10 * 2560));
            } else {
                for t in 0..mt as u64 {
                    let (so, po) = (4 * 640 * t, 4 * 11 * 2560 * t);
                    if ly.sdn.fr {
                        self.frt(
                            s,
                            a,
                            &ly.sdn,
                            (&s.sact, so),
                            (&s.pd, po + 4 * 10 * 2560),
                            false,
                        );
                    } else {
                        assert_eq!(ly.sdn.bits, 8);
                        self.gemv_o(
                            "k_sdn",
                            a,
                            &ly.sdn,
                            (&s.sact, so),
                            (&s.pd, po + 4 * 10 * 2560),
                        );
                    }
                }
            }
            self.run2(
                "k_moe_write",
                &[
                    (&s.pd, 0),
                    (&s.ew, 0),
                    (a, ly.sgw),
                    (&s.mixed, 0),
                    (&s.inj, 0),
                    (&s.h, 0),
                ],
                40,
                mt,
                256,
            );
            return true;
        }
        if let (true, Some((bt, _))) = (ly.sep && mcfg.is_125b_legacy() && bmoe_on(), bx) {
            // Q38_BMOE (bgen): Radar R35 expert-grouped SEP MoE: GPU plan of the B x 10 (token, slot) pairs by expert, then one
            // indirect egu / edn dispatch over the active experts (each read once per <= 4 tokens; per-token arithmetic = moe_bpu M = 1)
            // Q38_BMOE=2: R44 bw450 kernels (same buffers; FRT arithmetic, egu / edn TGs of 128 threads)
            let mp = &bt.mp;
            let (pl, ge, gd, te) = if bmoe_bw() {
                (
                    "k_moe_bw450_plan",
                    "k_moe_bw450_egu_b16",
                    "k_moe_bw450_edn_b16",
                    128,
                )
            } else {
                (
                    "k_moe_q38c_group_plan",
                    "k_moe_q38c_egu_b16",
                    "k_moe_q38c_edn_b16",
                    256,
                )
            };
            let e = self.b(pl);
            e.set_compute_pipeline_state(&self.k.ps[pl]);
            for (i, b) in [&*s.eid, &mp[0], &mp[1], &mp[2], &mp[3], &mp[4], &mp[5]]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            let bb = mt as u32;
            e.set_bytes(7, 4, &bb as *const u32 as *const _);
            e.dispatch_thread_groups(g1(1), MTLSize::new(256, 1, 1));
            let e = self.b(ge);
            e.set_compute_pipeline_state(&self.k.ps[ge]);
            for (i, (b, o)) in [
                (a, ly.egu.q),
                (a, ly.egu.sb),
                (&*s.mixed, 0),
                (&*s.fp, 0),
                (&*mp[0], 0),
                (&*mp[1], 0),
                (&*mp[2], 0),
                (&*mp[3], 0),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.dispatch_thread_groups_indirect(&mp[4], 0, MTLSize::new(te, 1, 1));
            self.run2(
                "k_frsum_act_m",
                &[
                    (&s.fp, 0),
                    (&s.act, 0),
                    (&s.rs, 4 * ne() as u64),
                    (&s.sact, 0),
                ],
                7040usize.div_ceil(256),
                mt,
                256,
            );
            let e = self.b(gd);
            e.set_compute_pipeline_state(&self.k.ps[gd]);
            for (i, (b, o)) in [
                (a, ly.ed.q),
                (a, ly.ed.sb),
                (&*s.act, 0),
                (&*s.pd, 0),
                (&*mp[0], 0),
                (&*mp[1], 0),
                (&*mp[2], 0),
                (&*mp[3], 0),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.dispatch_thread_groups_indirect(&mp[5], 0, MTLSize::new(te, 1, 1));
            if let Some(c) = mma8_cfg("k_sdn", &ly.sdn, mt) {
                self.mma8(&c, a, &ly.sdn, (&s.sact, 0), (&s.pd, 4 * 10 * 2560));
            } else {
                for t in 0..mt as u64 {
                    assert_eq!(ly.sdn.bits, 8);
                    self.gemv_o(
                        "k_sdn",
                        a,
                        &ly.sdn,
                        (&s.sact, 4 * 640 * t),
                        (&s.pd, 4 * 11 * 2560 * t + 4 * 10 * 2560),
                    );
                }
            }
            self.run2(
                "k_moe_write",
                &[
                    (&s.pd, 0),
                    (&s.ew, 0),
                    (a, ly.sgw),
                    (&s.mixed, 0),
                    (&s.inj, 0),
                    (&s.h, 0),
                ],
                40,
                mt,
                256,
            );
            return true;
        }
        false
    }
}
