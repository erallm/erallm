use super::*;

impl<'a> Enc<'a> {
    pub(super) fn step_x_moe_legacy(&self, s: &Scr, ly: &Layer, st: St) {
        let mcfg = crate::model_cfg::global_cfg();
        assert!(
            mcfg.probit.is_none(),
            "probit routing reached the legacy (non-STQ) MoE path"
        );
        let (d, h) = (mcfg.d, mcfg.h());
        let (topk, inter, sh_i, pds) = (mcfg.topk, mcfg.inter, mcfg.sh_inter, mcfg.pd_slots());
        let mt = st.m;
        assert!(
            (4 * crate::moe_bpu::EGU_PART * mt) as u64 <= s.fp.length(),
            "legacy MoE at M = {mt}: expert partial scratch holds fewer rows"
        );
        let a: &BufferRef = &ly.a;
        if ly.sep && mcfg.is_125b_legacy() {
            // Track 9 lossless FRT4a experts on SEP: egu partials -> sum + act -> edn into pd[0..10], shared down into pd[10]
            // M > 1 (MTP verify): the M = 1 kernels once per token (s.fp reused in order)
            assert!(self.k.fuse, "SEP experts: fused path only");
            if crate::moe_bpu::bpu_on() && self.k.pcnt.is_none() {
                // Q38_BPU: one expert-union dispatch per matrix for the M tokens (each distinct expert read once)
                let (gc, dc) = (crate::moe_bpu::egu_cfg(mt), crate::moe_bpu::edn_cfg(mt));
                self.run(
                    &gc.egu_name(),
                    &[
                        (a, ly.egu.q),
                        (a, ly.egu.sb),
                        (&s.mixed, 0),
                        (&s.fp, 0),
                        (&s.eid, 0),
                    ],
                    gc.egu_tgs(),
                    gc.threads() as u64,
                );
                for t in 0..mt as u64 {
                    self.run(
                        "k_frsum_act",
                        &[
                            (&s.fp, 4 * crate::moe_bpu::EGU_PART as u64 * t),
                            (&s.act, 4 * 6400 * t),
                            (&s.rs, 4 * (rsh() as u64 * t + ne() as u64)),
                            (&s.sact, 4 * 640 * t),
                        ],
                        7040usize.div_ceil(256),
                        256,
                    );
                }
                self.run(
                    &dc.edn_name(),
                    &[
                        (a, ly.ed.q),
                        (a, ly.ed.sb),
                        (&s.act, 0),
                        (&s.pd, 0),
                        (&s.eid, 0),
                    ],
                    dc.edn_tgs(),
                    dc.threads() as u64,
                );
                if ly.sdn.fr && mt > 1 && crate::bpm::use_bpm(ly.sdn.k, ly.sdn.n, ly.sdn.bits, mt) {
                    self.bpm(
                        a,
                        &ly.sdn,
                        (&s.sact, 0),
                        (&s.pd, 4 * 10 * 2560),
                        [640, 0, 11 * 2560, 0],
                        mt,
                    );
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
                return;
            }
            // Step 2: FRT3 experts (egu.bits 3): same grid / partials, D3 at sb, the rotation sign at buffer 5
            let f3 = ly.egu.bits == 3;
            let (ec, dc) = if f3 {
                (crate::moe_frt::egu_f3_cfg(), crate::moe_frt::edn_f3_cfg())
            } else {
                (crate::moe_frt::egu_cfg(), crate::moe_frt::edn_cfg())
            };
            let (en, dn) = match (f3, ly.f3f) {
                (true, Some((fg, fd))) => (
                    crate::moe_frt::egu_f3_name_as(&ec, fg),
                    crate::moe_frt::edn_f3_name_as(&dc, fd),
                ),
                (true, None) => (
                    crate::moe_frt::egu_f3_name(&ec),
                    crate::moe_frt::edn_f3_name(&dc),
                ),
                _ => (ec.name(), dc.name()),
            };
            // R78 Q38_MOE_PE layer: the fused per-expert kernels, EM at buffer 6
            let (en, dn) = match ly.pe {
                Some(pl) => (
                    crate::moe_pe::egu_pe_name(&ec, pl.sc8),
                    crate::moe_pe::edn_pe_name(&dc, pl.sc8),
                ),
                None => (en, dn),
            };
            // M > 1 (unless Q38_SPLIT_M): egu of every token into its own fp slot, one k_frsum_act_m, then the edns (same
            // per-token arithmetic, M - 1 fewer dispatches)
            let batch = mt > 1 && !self.k.split_m;
            // R76 S4D: the LUT at buffer 6 (Loader::moe3: right after the sign vector, sg + 4 K)
            let (s4g, s4e) = match ly.f3f {
                Some((fg, fd)) => (fg.is_s4d(), fd.is_s4d()),
                None => {
                    let s = f3 && crate::moe_frt::f3_fmt().is_s4d();
                    (s, s)
                }
            };
            // Q38_MOE_F3D (moe_f3d.rs): c >= 2 experts in one register-dequant pass, the LUT kernels skip their slots
            let f3d = f3
                && batch
                && crate::moe_frt::moe_mix().is_none()
                && crate::moe_frt::f3_fmt() == crate::moe_frt::F3::Frt3
                && crate::moe_f3d::on(mt)
                && self.k.pcnt.is_none()
                && self.ian.get() == 0
                && !EID_SAME.load(std::sync::atomic::Ordering::Relaxed);
            let f3all = f3d && crate::moe_f3d::cmin() <= 1;
            let (en, dn) = if f3d {
                (crate::moe_f3d::egu_sk_name(), crate::moe_f3d::edn_sk_name())
            } else {
                (en, dn)
            };
            if f3d {
                let e = self.b("k_f3d_plan");
                e.set_compute_pipeline_state(&self.k.ps["k_f3d_plan"]);
                e.set_buffer(0, Some(&s.eid), 0);
                e.set_buffer(1, Some(&s.fd), 0);
                self.u32(2, mt as u32);
                e.dispatch_thread_groups(g1(1), g1(64));
            }
            if batch {
                for t in 0..mt as u64 {
                    if f3all {
                        break;
                    }
                    if t > 0 {
                        self.par_next();
                    }
                    let e = self.b(&en);
                    e.set_compute_pipeline_state(&self.k.ps[&en]);
                    for (i, (b, o)) in [
                        (a, ly.egu.q),
                        (a, ly.egu.sb),
                        (&*s.mixed, 4 * D as u64 * t),
                        (&*s.fp, 4 * crate::moe_bpu::EGU_PART as u64 * t),
                        (&*s.eid, eid_off(t)),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    if let Some(pc) = &self.k.pcnt {
                        e.set_buffer(5, Some(pc), 0);
                    } else if f3 {
                        e.set_buffer(5, Some(a), ly.egu.sg);
                    }
                    if s4g {
                        e.set_buffer(6, Some(a), ly.egu.sg + 4 * 2560);
                    }
                    if let Some(pl) = ly.pe {
                        e.set_buffer(6, Some(a), pl.em_g);
                    }
                    if f3d {
                        e.set_buffer(6, Some(&s.fd), 4 * (crate::moe_f3d::SK as u64 + 10 * t));
                    }
                    self.disp_t(
                        e,
                        t as usize,
                        g1(ec.tgs()),
                        MTLSize::new(ec.threads() as u64, 1, 1),
                    );
                }
                if f3d {
                    if !f3all {
                        self.par_next();
                    }
                    self.f3d_disp(
                        &crate::moe_f3d::egu_name(mt),
                        &[
                            (a, ly.egu.q),
                            (a, ly.egu.sb),
                            (&s.mixed, 0),
                            (&s.fp, 0),
                            (&s.fd, 0),
                            (a, ly.egu.sg),
                        ],
                        &s.fd,
                        0,
                        ec.threads(),
                    );
                }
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
            }
            for t in 0..mt as u64 {
                let (xo, ao, so, po, eo) = (
                    4 * D as u64 * t,
                    4 * 6400 * t,
                    4 * 640 * t,
                    4 * 11 * 2560 * t,
                    eid_off(t),
                );
                if !batch {
                    let e = self.b(&en);
                    e.set_compute_pipeline_state(&self.k.ps[&en]);
                    for (i, (b, o)) in [
                        (a, ly.egu.q),
                        (a, ly.egu.sb),
                        (&*s.mixed, xo),
                        (&*s.fp, 0),
                        (&*s.eid, eo),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    if let Some(pc) = &self.k.pcnt {
                        e.set_buffer(5, Some(pc), 0);
                    } else if f3 {
                        e.set_buffer(5, Some(a), ly.egu.sg);
                    }
                    if s4g {
                        e.set_buffer(6, Some(a), ly.egu.sg + 4 * 2560);
                    }
                    if let Some(pl) = ly.pe {
                        e.set_buffer(6, Some(a), pl.em_g);
                    }
                    self.disp_t(
                        e,
                        t as usize,
                        g1(ec.tgs()),
                        MTLSize::new(ec.threads() as u64, 1, 1),
                    );
                    self.run(
                        "k_frsum_act",
                        &[
                            (&s.fp, 0),
                            (&s.act, ao),
                            (&s.rs, 4 * (rsh() as u64 * t + ne() as u64)),
                            (&s.sact, so),
                        ],
                        7040usize.div_ceil(256),
                        256,
                    );
                }
                if !f3all {
                    if batch && t > 0 {
                        self.par_next();
                    }
                    let e = self.b(&dn);
                    e.set_compute_pipeline_state(&self.k.ps[&dn]);
                    for (i, (b, o)) in [
                        (a, ly.ed.q),
                        (a, ly.ed.sb),
                        (&*s.act, ao),
                        (&*s.pd, po),
                        (&*s.eid, eo),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    if let Some(pc) = &self.k.pcnt {
                        e.set_buffer(5, Some(pc), 0);
                    } else if f3 {
                        e.set_buffer(5, Some(a), ly.ed.sg);
                    }
                    if s4e {
                        e.set_buffer(6, Some(a), ly.ed.sg + 4 * 640);
                    }
                    if let Some(pl) = ly.pe {
                        e.set_buffer(6, Some(a), pl.em_d);
                    }
                    if f3d {
                        e.set_buffer(6, Some(&s.fd), 4 * (crate::moe_f3d::SK as u64 + 10 * t));
                    }
                    self.disp_t(
                        e,
                        t as usize,
                        g1(dc.tgs()),
                        MTLSize::new(dc.threads() as u64, 1, 1),
                    );
                }
                if f3d && t == 0 {
                    if !f3all {
                        self.par_next();
                    }
                    self.f3d_disp(
                        &crate::moe_f3d::edn_name(mt),
                        &[
                            (a, ly.ed.q),
                            (a, ly.ed.sb),
                            (&s.act, 0),
                            (&s.pd, 0),
                            (&s.fd, 0),
                            (a, ly.ed.sg),
                        ],
                        &s.fd,
                        12,
                        dc.threads(),
                    );
                }
                if ly.sdn.fr && mt > 1 && crate::bpm::use_bpm(ly.sdn.k, ly.sdn.n, ly.sdn.bits, mt) {
                    if t + 1 == mt as u64 {
                        self.par_next();
                        self.bpm(
                            a,
                            &ly.sdn,
                            (&s.sact, 0),
                            (&s.pd, 4 * 10 * 2560),
                            [640, 0, 11 * 2560, 0],
                            mt,
                        );
                    }
                }
                // Q38_SDNPAR (R50 B4): the shared down (s.sact -> pd[10]) is disjoint from the edn just issued (s.act -> pd[0..10]);
                // s.sact was written by k_frsum_act before the edn, so t == 0 needs no barrier; t > 0 MUST keep the barrier so the
                // previous row's k_frsum finishes reading s.fp[0] before self.frt overwrites s.fp[0].
                else if ly.sdn.fr {
                    if t == 0 && sdnpar_on() {
                        self.par_next();
                    }
                    self.frt(
                        s,
                        a,
                        &ly.sdn,
                        (&s.sact, so),
                        (&s.pd, po + 4 * 10 * 2560),
                        false,
                    );
                } else if let Some(c) = mma8_cfg("k_sdn", &ly.sdn, mt) {
                    if t + 1 == mt as u64 {
                        if sdnpar_on() {
                            self.par_next();
                        }
                        self.mma8(&c, a, &ly.sdn, (&s.sact, 0), (&s.pd, 4 * 10 * 2560));
                    }
                }
                // Q38_A8_MMA: one M-token dispatch
                else {
                    assert_eq!(ly.sdn.bits, 8);
                    if sdnpar_on() {
                        self.par_next();
                    }
                    self.gemv_o(
                        "k_sdn",
                        a,
                        &ly.sdn,
                        (&s.sact, so),
                        (&s.pd, po + 4 * 10 * 2560),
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
            return;
        }
        // default (Q38_EGU_ACT=0 to disable; M = 1, fused path): Track 10 k_egu_act_fused replaces k_egu + k_exp_act (125B legacy)
        let egu_act = mcfg.is_125b_legacy() && mt == 1 && self.k.fuse && self.k.egu_act;
        if egu_act {
            self.run(
                "k_egu_act_fused",
                &[
                    (a, ly.egu.q),
                    (a, ly.egu.sb),
                    (&s.mixed, 0),
                    (&s.eid, 0),
                    (&s.rs, 4 * ne() as u64),
                    (&s.act, 0),
                    (&s.sact, 0),
                ],
                80,
                256,
            );
        }
        // experts: one gathered dispatch per token (B1; the M = 2 expert union comes later)
        for t in 0..mt as u64 {
            if egu_act {
                break;
            }
            if dbg_off("egu") {
                self.run(
                    "k_egu",
                    &[
                        (a, ly.egu.q),
                        (a, ly.egu.sb),
                        (&s.mixed, 4 * d as u64 * t),
                        (&s.gu, 4 * (topk * 2 * inter) as u64 * t),
                        (&s.eid, 4 * topk as u64 * t),
                    ],
                    80,
                    256,
                );
                continue;
            }
            self.run2_t(
                t as usize,
                "k_egu",
                &[
                    (a, ly.egu.q),
                    (a, ly.egu.sb),
                    (&s.mixed, 4 * d as u64 * t),
                    (&s.gu, 4 * (topk * 2 * inter) as u64 * t),
                    (&s.eid, 4 * topk as u64 * t),
                ],
                80,
                1,
                256,
            );
        }
        let exp_act_tgs = (topk * inter + sh_i).div_ceil(256);
        if self.k.fuse {
            if !egu_act {
                self.run2(
                    "k_exp_act",
                    &[
                        (&s.gu, 0),
                        (&s.act, 0),
                        (&s.rs, 4 * ne() as u64),
                        (&s.sact, 0),
                    ],
                    exp_act_tgs,
                    mt,
                    256,
                );
            }
            if ly.sdn.fr {
                // route A: the expert down slices alone, the shared down through FRT into pd slot topk
                assert_eq!(mt, 1);
                self.run(
                    "k_edn",
                    &[
                        (a, ly.ed.q),
                        (a, ly.ed.sb),
                        (&s.act, 0),
                        (&s.pd, 0),
                        (&s.eid, 0),
                    ],
                    80,
                    256,
                );
                self.frt(
                    s,
                    a,
                    &ly.sdn,
                    (&s.sact, 0),
                    (&s.pd, (4 * topk * d) as u64),
                    false,
                );
            }
            for t in 0..mt as u64 {
                if ly.sdn.fr {
                    break;
                }
                let kn = if ly.sdn.bits == 4 {
                    "k_edn_sdn_a4"
                } else {
                    "k_edn_sdn"
                };
                let e = self.b(kn);
                e.set_compute_pipeline_state(&self.k.ps[kn]);
                for (i, b, o) in [
                    (0u64, a, ly.ed.q),
                    (1, a, ly.ed.sb),
                    (2, &*s.act, 4 * (topk * inter) as u64 * t),
                    (3, &*s.pd, 4 * (pds * d) as u64 * t),
                    (4, &*s.eid, 4 * topk as u64 * t),
                    (7, a, ly.sdn.q),
                    (8, a, ly.sdn.sb),
                    (9, &*s.sact, 4 * sh_i as u64 * t),
                ] {
                    e.set_buffer(i, Some(b), o);
                }
                let edn_sdn_tgs = (topk + 2) * 8;
                if dbg_off("egu") {
                    e.dispatch_thread_groups(g1(edn_sdn_tgs), MTLSize::new(256, 1, 1));
                } else {
                    self.disp_t(e, t as usize, g1(edn_sdn_tgs), MTLSize::new(256, 1, 1));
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
            return;
        }
        self.bfdot(a, ly.sgw, &s.mixed, &s.sg, d, 1);
        self.run(
            "k_exp_act",
            &[
                (&s.gu, 0),
                (&s.act, 0),
                (&s.rs, 4 * ne() as u64),
                (&s.sact, 0),
            ],
            exp_act_tgs,
            256,
        );
        self.run(
            "k_edn",
            &[
                (a, ly.ed.q),
                (a, ly.ed.sb),
                (&s.act, 0),
                (&s.pd, 0),
                (&s.eid, 0),
            ],
            80,
            256,
        );
        self.gemv("k_sdn", a, &ly.sdn, &s.sact, &s.sd);
        self.run(
            "k_moe_out",
            &[(&s.pd, 0), (&s.ew, 0), (&s.sd, 0), (&s.sg, 0), (&s.br, 0)],
            d / 256,
            256,
        );
        self.run(
            "k_hc_write",
            &[(&s.h, 0), (&s.br, 0), (&s.inj, 0)],
            mcfg.h_tgs256(),
            256,
        );
    }
}
