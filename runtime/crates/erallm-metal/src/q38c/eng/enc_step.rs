use super::*;

impl<'a> Enc<'a> {
    pub(super) fn step_x(
        &self,
        s: &Scr,
        ly: &Layer,
        st: St,
        pos: usize,
        bx: Option<(&Bat, &[usize])>,
        bmx: Option<&BatM>,
    ) {
        // Guarantee decode, batched decode (`step_b` B=8), and batched MTP (`step_m` B*M=8) never select M2 `*_pf` kernels.
        let _no_pf = self.enter_prefill(false);
        let mcfg = crate::model_cfg::global_cfg();
        let (d, h, hc) = (mcfg.d, mcfg.h(), mcfg.hc);
        let (gproj, gch, gvd, gvh, gvd_h) = (
            mcfg.gdn_proj(),
            mcfg.gdn_ch(),
            mcfg.gdn_vd(),
            mcfg.gdn_vh,
            mcfg.gdn_vd_head,
        );
        let (qastr, qq, qkv, qqh, qkvh, qout) = (
            mcfg.qsa_astr(),
            mcfg.qsa_qrows(),
            mcfg.qsa_kvrows(),
            mcfg.qsa_qh,
            mcfg.qsa_kvh,
            mcfg.qsa_out_dim(),
        );
        let (ixd, ixq) = (mcfg.idx_qk_out(), mcfg.idx_q_dim());
        let (topk, inter, sh_i, pds) = (mcfg.topk, mcfg.inter, mcfg.sh_inter, mcfg.pd_slots());
        let ple_kv_n = (hc + 1) * d;
        assert!(pos + st.m <= tmax(), "context limit {}", tmax());
        if !crate::qsa::qsa_on()
            && pos + st.m > QSA_KEYS
            && matches!(ly.mix, Mix::Attn { .. })
            && !QSA_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            eprintln!("warning: position {} beyond {QSA_KEYS} keys: dense attention (the model's QSA top-{QSA_KEYS} indexer is not implemented)", pos + st.m - 1);
        }
        assert!(
            st.m >= 1
                && st.m
                    <= if bx.is_some() || bmx.is_some() {
                        mscr()
                    } else {
                        MMAX
                    }
                && (st.m == 1 || self.k.fuse)
        );
        let coff = (4 * CTLW * st.c) as u64; // bmtp: control block c of every request's own ctl
        let mt = st.m;
        let ctl = (&*s.ctl, (4 * CTLW * st.c) as u64);
        if !self.lock.get() {
            self.tag.set(match (&ly.mix, ly.ple.is_some()) {
                (Mix::Attn { .. }, _) => "A:",
                (_, true) => "P:",
                _ => "G:",
            });
        }
        if let Some(m) = &self.k.mega {
            if m.handles(ly) {
                assert!(mt == 1 && st.c == pos);
                m.encode(self.b("k_mgdn"), s, ly, pos, pos % nslot());
                return;
            }
        }
        let a: &BufferRef = &ly.a;
        if let Some(p) = &ly.ple {
            if let Some(bm) = bmx {
                for (r, q) in bm.req.iter().enumerate() {
                    if r > 0 {
                        self.par_next();
                    }
                    self.ple_emb(
                        (&q.stage, 0),
                        (&s.emb, (4 * d * r * bm.m) as u64),
                        (&q.ctl, coff),
                        bm.m,
                    );
                }
                self.ple_kv(s, a, p, ctl, mt);
                for (r, q) in bm.req.iter().enumerate() {
                    if r > 0 {
                        self.par_next();
                    }
                    let o = r * bm.m;
                    self.run2(
                        "k_ple",
                        &[
                            (&s.h, (4 * h * o) as u64),
                            (&s.proj, (4 * ple_kv_n * o) as u64),
                            (a, p.nk),
                            (a, p.nq),
                            (a, p.nc),
                            (a, p.cw),
                            (&q.ring, 0),
                            (&q.ctl, coff),
                        ],
                        hc,
                        bm.m,
                        1024,
                    );
                }
            } else if let Some((bt, ps)) = bx {
                for (t, &pt) in ps.iter().enumerate() {
                    if t > 0 {
                        self.par_next();
                    }
                    self.ple_emb(
                        (&bt.stage, bt.stage_off(t)),
                        (&s.emb, (4 * d * t) as u64),
                        (&s.ctl, (4 * CTLW * pt) as u64),
                        1,
                    );
                }
                self.ple_kv(s, a, p, ctl, mt);
                for (t, &pt) in ps.iter().enumerate() {
                    if t > 0 {
                        self.par_next();
                    }
                    self.run2(
                        "k_ple",
                        &[
                            (&s.h, (4 * h * t) as u64),
                            (&s.proj, (4 * ple_kv_n * t) as u64),
                            (a, p.nk),
                            (a, p.nq),
                            (a, p.nc),
                            (a, p.cw),
                            (&bt.ring, bt.ring_off(t)),
                            (&s.ctl, (4 * CTLW * pt) as u64),
                        ],
                        hc,
                        1,
                        1024,
                    );
                }
            } else {
                self.ple_emb((&s.stage, 0), (&s.emb, 0), ctl, mt);
                self.ple_kv(s, a, p, ctl, mt);
                self.run2(
                    "k_ple",
                    &[
                        (&s.h, 0),
                        (&s.proj, 0),
                        (a, p.nk),
                        (a, p.nq),
                        (a, p.nc),
                        (a, p.cw),
                        (&s.ring, 0),
                        ctl,
                    ],
                    hc,
                    mt.min(3),
                    1024,
                );
                if mt > 3 {
                    self.run2_t(
                        3,
                        "k_ple_w2",
                        &[
                            (&s.h, (4 * h * 3) as u64),
                            (&s.proj, (4 * ple_kv_n * 3) as u64),
                            (a, p.nk),
                            (a, p.nq),
                            (a, p.nc),
                            (a, p.cw),
                            (&s.ring, 0),
                            ctl,
                        ],
                        hc,
                        mt - 3,
                        1024,
                    );
                }
            }
        }
        let w6h_on = s.w6h.is_some() && mt <= MMAX && bx.is_none() && bmx.is_none();
        let w6h_masked = self.ian.get() != 0;
        if w6h_on {
            self.w6h_hc(s, a, &ly.ha, ctl, w6h_masked, mt);
        } else {
            self.hc(s, a, &ly.ha, true, mt);
        }
        let hc_write_done = match &ly.mix {
            Mix::Gdn { .. } => self.step_x_gdn(s, ly, st, pos, bx, bmx),
            Mix::Attn { .. } => self.step_x_attn(s, ly, st, pos, bx, bmx),
        };
        if !hc_write_done {
            if ly.stq_gdn.is_some() || ly.stq_attn.is_some() {
                if w6h_on {
                    self.w6h_hc_write(s, ctl, w6h_masked, mt);
                } else {
                    self.run2(
                        "k_stq_hc_write",
                        &[(&s.h, 0), (&s.stq_br, 0), (&s.inj, 0)],
                        mcfg.h_tgs256(),
                        mt,
                        256,
                    );
                }
            } else if self.k.fuse {
                self.run2(
                    "k_sum_write",
                    &[(&s.part, 0), (&s.inj, 0), (&s.h, 0)],
                    mcfg.h_tgs256(),
                    mt,
                    256,
                );
            } else {
                self.run("k_sum6", &[(&s.part, 0), (&s.br, 0)], d / 256, 256);
                self.run(
                    "k_hc_write",
                    &[(&s.h, 0), (&s.br, 0), (&s.inj, 0)],
                    mcfg.h_tgs256(),
                    256,
                );
            }
        }
        if w6h_on {
            self.w6h_hc(s, a, &ly.hm, ctl, w6h_masked, mt);
        } else {
            self.hc(s, a, &ly.hm, true, mt);
        }
        let mut tk_done = false;
        let mut w6h_sact_done = false;
        if let Some(r) = ly
            .rtr
            .as_ref()
            .filter(|r| w6h_on && r.bits == 16 && stq_on() && ne() == mcfg.ne)
        {
            w6h_sact_done = self.w6h_rtr_shgu(s, a, r, ly.stq_shx, ctl, w6h_masked, mt);
            tk_done = true;
            if !w6h_sact_done {
                if ly.rsh.gs == 128 {
                    self.a8_g128(
                        a,
                        &ly.rsh,
                        (&s.mixed, 0),
                        d,
                        (&s.rs, 0),
                        rsh(),
                        ne(),
                        ctl,
                        mt,
                    );
                } else {
                    for (t0, mc) in shgu_chunks(mt) {
                        self.run(
                            &shgu_name(mc),
                            &[
                                (a, ly.rsh.q),
                                (a, ly.rsh.sb),
                                (&s.mixed, (4 * d * t0) as u64),
                                (&s.rs, 4 * (rsh() * t0 + ne()) as u64),
                            ],
                            if mc == 1 {
                                (2 * sh_i) / 16
                            } else {
                                self.k.m2grid
                            },
                            256,
                        );
                    }
                }
            }
        } else if let Some(r) = ly
            .rtr
            .as_ref()
            .filter(|r| r.bits == 16 && stq_on() && ne() == mcfg.ne && mt <= MMAX)
        {
            // STQ fused BF16 router + softmax + top-K (masked by ctl[3] when k_mact is active; supports NE=256 and NE=512)
            let kn = format!("k_rtr_bf16_topk_m{mt}");
            let e = self.b(&kn);
            e.set_compute_pipeline_state(&self.k.ps[&kn]);
            for (i, (b, o)) in [
                (a, r.q),
                (&*s.mixed, 0u64),
                (&*s.rs, 0),
                (&*s.eid, 0),
                (&*s.ew, 0),
                (&*s.ctr, 0),
                ctl,
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            let cfg = [rsh() as u32, (self.ian.get() != 0) as u32, 0u32, 0u32];
            e.set_bytes(7, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(g1(mcfg.rtr_tgs()), MTLSize::new(256, 1, 1));
            tk_done = true;
            if let Some(sh) = ly.stq_shx {
                self.stq_dense(
                    s,
                    a,
                    &sh.gate,
                    (&s.mixed, 0),
                    d,
                    false,
                    (&s.rs, 0),
                    rsh(),
                    ne(),
                    mt,
                );
                self.stq_dense(
                    s,
                    a,
                    &sh.up,
                    (&s.mixed, 0),
                    d,
                    false,
                    (&s.rs, 0),
                    rsh(),
                    ne() + sh_i,
                    mt,
                );
            } else if ly.rsh.gs == 128 {
                self.a8_g128(
                    a,
                    &ly.rsh,
                    (&s.mixed, 0),
                    d,
                    (&s.rs, 0),
                    rsh(),
                    ne(),
                    ctl,
                    mt,
                );
            } else {
                for (t0, mc) in shgu_chunks(mt) {
                    self.run(
                        &shgu_name(mc),
                        &[
                            (a, ly.rsh.q),
                            (a, ly.rsh.sb),
                            (&s.mixed, (4 * d * t0) as u64),
                            (&s.rs, 4 * (rsh() * t0 + ne()) as u64),
                        ],
                        if mc == 1 {
                            (2 * sh_i) / 16
                        } else {
                            self.k.m2grid
                        },
                        256,
                    );
                }
            }
        } else if let Some(r) = ly
            .rtr
            .as_ref()
            .filter(|r| r.bits == 16 && (ly.stq_shx.is_some() || ly.rsh.gs == 128))
        {
            for t in 0..mt as u64 {
                self.run(
                    "k_rtr_bf16",
                    &[
                        (a, r.q),
                        (&s.mixed, 4 * d as u64 * t),
                        (&s.rs, 4 * rsh() as u64 * t),
                    ],
                    ne() / 8,
                    256,
                );
            }
            if let Some(sh) = ly.stq_shx {
                self.stq_dense(
                    s,
                    a,
                    &sh.gate,
                    (&s.mixed, 0),
                    d,
                    false,
                    (&s.rs, 0),
                    rsh(),
                    ne(),
                    mt,
                );
                self.stq_dense(
                    s,
                    a,
                    &sh.up,
                    (&s.mixed, 0),
                    d,
                    false,
                    (&s.rs, 0),
                    rsh(),
                    ne() + sh_i,
                    mt,
                );
            } else {
                self.a8_g128(
                    a,
                    &ly.rsh,
                    (&s.mixed, 0),
                    d,
                    (&s.rs, 0),
                    rsh(),
                    ne(),
                    ctl,
                    mt,
                );
            }
        } else if let Some(r) = ly.rtr.as_ref().filter(|r| {
            r.bits == 16
                && bf16_mtok()
                && !ly.rsh.fr
                && ly.rsh.bits == 8
                && ly.rsh.gs == 64
                && ly.rsh.n == 2 * sh_i
                && ly.rsh.k == d
                && mt <= MMAX
        }) {
            // R77: BF16 router + 8-bit shared gate|up for all mt tokens, one dispatch each (per token bitwise the R71 loop below)
            if mt == 1 {
                self.run(
                    "k_rtr_bf16",
                    &[(a, r.q), (&s.mixed, 0), (&s.rs, 0)],
                    ne() / 8,
                    256,
                );
            } else {
                self.run(
                    &format!("k_rtr_bf16_m{mt}"),
                    &[(a, r.q), (&s.mixed, 0), (&s.rs, 0)],
                    ne() / 8,
                    256,
                );
            }
            for (t0, mc) in shgu_chunks(mt) {
                self.run(
                    &shgu_name(mc),
                    &[
                        (a, ly.rsh.q),
                        (a, ly.rsh.sb),
                        (&s.mixed, (4 * d * t0) as u64),
                        (&s.rs, 4 * (rsh() * t0 + ne()) as u64),
                    ],
                    if mc == 1 {
                        (2 * sh_i) / 16
                    } else {
                        self.k.m2grid
                    },
                    256,
                );
            }
        } else if let Some(r) = &ly.rtr {
            // 8-bit router + 4-bit shared gate|up into s.rs [t][NE | 2*SH_I] (per token)
            for t in 0..mt as u64 {
                if r.bits == 16 {
                    // R71 BF16 router (k_topk below)
                    self.run(
                        "k_rtr_bf16",
                        &[
                            (a, r.q),
                            (&s.mixed, 4 * d as u64 * t),
                            (&s.rs, 4 * rsh() as u64 * t),
                        ],
                        ne() / 8,
                        256,
                    );
                } else if self.k.rtr_topk && mcfg.is_125b_legacy() && mt > 1 {
                    // M > 1: one M-token router + top-k dispatch (per token bit-identical to M = 1)
                    if t == 0 {
                        self.run(
                            &format!("k_rtr_topk_36tg_m{mt}"),
                            &[
                                (a, r.q),
                                (a, r.sb),
                                (&s.mixed, 0),
                                (&s.rs, 0),
                                (&s.eid, 0),
                                (&s.ew, 0),
                                (&s.ctr, 0),
                            ],
                            ne() / 8,
                            crate::t10::rtr_m_threads(mt),
                        );
                    }
                } else if self.k.rtr_topk && mcfg.is_125b_legacy() {
                    // Track 10 B2: router + top-k fused (the k_topk below is skipped)
                    self.run(
                        "k_rtr_topk_36tg",
                        &[
                            (a, r.q),
                            (a, r.sb),
                            (&s.mixed, 4 * d as u64 * t),
                            (&s.rs, 4 * rsh() as u64 * t),
                            (&s.eid, 4 * topk as u64 * t),
                            (&s.ew, 4 * topk as u64 * t),
                            (&s.ctr, 0),
                        ],
                        ne() / 8,
                        256,
                    );
                } else {
                    self.gemv_o(
                        "k_rtr",
                        a,
                        r,
                        (&s.mixed, 4 * d as u64 * t),
                        (&s.rs, 4 * rsh() as u64 * t),
                    );
                }
                if ly.rsh.fr && mt > 1 && crate::bpm::use_bpm(ly.rsh.k, ly.rsh.n, ly.rsh.bits, mt) {
                    continue;
                } // once for all tokens below
                if ly.rsh.fr {
                    self.frt(
                        s,
                        a,
                        &ly.rsh,
                        (&s.mixed, 4 * d as u64 * t),
                        (&s.rs, 4 * (rsh() as u64 * t + ne() as u64)),
                        false,
                    );
                    continue;
                }
                self.gemv_o(
                    "k_rsh",
                    a,
                    &ly.rsh,
                    (&s.mixed, 4 * d as u64 * t),
                    (&s.rs, 4 * (rsh() as u64 * t + ne() as u64)),
                );
            }
            if ly.rsh.fr && mt > 1 && crate::bpm::use_bpm(ly.rsh.k, ly.rsh.n, ly.rsh.bits, mt) {
                self.par_next();
                self.bpm(
                    a,
                    &ly.rsh,
                    (&s.mixed, 0),
                    (&s.rs, 4 * ne() as u64),
                    [d as u32, 0, rsh() as u32, 0],
                    mt,
                );
            }
        } else if let Some(c) = mma8_cfg("k_rsh", &ly.rsh, mt)
            .filter(|c| rshtk_on() && crate::mma8::tk_tgs(c).is_some())
        {
            // R50 B1: router|shared gate-up GEMV with k_topk in the epilogue (bitwise k_topk)
            let b = [
                (a, ly.rsh.q),
                (a, ly.rsh.sb),
                (&*s.mixed, 0),
                (&*s.rs, 0),
                (&*s.eid, 0),
                (&*s.ew, 0),
                (&*s.ctr, 0),
            ];
            let tk = |c: &crate::mma8::M8, g: Option<u64>| {
                let kn = crate::mma8::tk_name(c);
                let e = self.b(&kn);
                e.set_compute_pipeline_state(&self.k.ps[&kn]);
                for (i, (bb, o)) in b.iter().enumerate() {
                    e.set_buffer(i as u64, Some(bb), *o);
                }
                self.disp_g(e, g, g1(c.tgs()), MTLSize::new(c.threads() as u64, 1, 1));
            };
            // (the k_topk epilogue counts finished TGs in s.ctr: the two variants stay serialized)
            if self.dual_on(mt) {
                let c3 = mma8_lo(&c);
                tk(&c3, self.gate_lo(c3.tgs(), 1));
                tk(&c, self.ia_gate(3, c.tgs(), 1));
            } else {
                tk(&c, None);
            }
            tk_done = true;
        } else {
            self.gemv_m("k_rsh", mt, a, &ly.rsh, &s.mixed, &s.rs);
        }
        if !(self.k.rtr_topk
            && mcfg.is_125b_legacy()
            && ly.rtr.as_ref().is_some_and(|r| r.bits != 16))
            && !tk_done
        {
            self.run2("k_topk", &[(&s.rs, 0), (&s.eid, 0), (&s.ew, 0)], 1, mt, 512);
        }
        if let Some((bt, _)) = bx {
            if let Some(lg) = &bt.eidlog {
                let n = (mt * topk) as u32;
                self.run_u32(
                    "k_cp32",
                    &[(&s.eid, 0), (lg, (ly.idx * mt * 4 * topk) as u64)],
                    (2, n),
                    &[],
                    1,
                    256,
                );
            }
        }
        if self.step_x_moe_fast(s, ly, st, bx, bmx, w6h_sact_done) {
            return;
        }
        self.step_x_moe_legacy(s, ly, st);
    }
}
