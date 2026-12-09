use super::*;

/// One attention layer's step context, shared by the `step_x_attn` helpers (the former `tok` / `tctl` closures).
pub(super) struct AttnCx<'b> {
    pub(super) s: &'b Scr,
    pub(super) ly: &'b Layer,
    pub(super) st: St,
    pub(super) pos: usize,
    pub(super) bx: Option<(&'b Bat, &'b [usize])>,
    pub(super) bmx: Option<&'b BatM>,
    pub(super) a: &'b BufferRef,
    pub(super) qn: u64,
    pub(super) kn: u64,
    pub(super) kc: &'b Buffer,
    pub(super) vc: &'b Buffer,
    pub(super) ik: &'b Buffer,
    pub(super) ixr: &'b Buffer,
    pub(super) ixw: Option<&'b IxW>,
}

/// token t's (position, ctl byte offset, position offset tt, kc, vc, IK, key ring)
pub(super) type AttnTok<'b> = (
    usize,
    u64,
    u32,
    &'b Buffer,
    &'b Buffer,
    &'b Buffer,
    &'b Buffer,
);

impl<'b> AttnCx<'b> {
    /// QSA: token t's (position, ctl byte offset, position offset tt, kc, vc, IK, key ring)
    pub(super) fn tok(&self, t: usize) -> AttnTok<'b> {
        let (pos, ly, st) = (self.pos, self.ly, self.st);
        if let Some(bm) = self.bmx {
            // bmtp: request t / M, its token j = t % M at position ctl_r[c].pos + j (pos + j = the host upper bound)
            let (r, j) = (t / bm.m, t % bm.m);
            let q = &bm.req[r];
            let RSm::Attn { kc, vc, ik, ixr } = &q.lay[ly.idx] else {
                panic!("bmtp: layer {} state kind", ly.idx)
            };
            return (pos + j, (4 * CTLW * st.c) as u64, j as u32, kc, vc, ik, ixr);
        }
        match self.bx {
            Some((bt, ps)) => {
                let RLay::Attn { kc, vc, ik, ixr } = &bt.st[t][ly.idx] else {
                    panic!("bgen: layer {} state kind", ly.idx)
                };
                (ps[t], (4 * CTLW * ps[t]) as u64, 0, kc, vc, ik, ixr)
            }
            None => (
                pos + t,
                (4 * CTLW * st.c) as u64,
                t as u32,
                self.kc,
                self.vc,
                self.ik,
                self.ixr,
            ),
        }
    }
    pub(super) fn tctl(&self, t: usize) -> &'b Buffer {
        match self.bmx {
            Some(bm) => &bm.req[t / bm.m].ctl,
            None => &self.s.ctl,
        }
    }
    /// the step's control block (ctl buffer, byte offset of block st.c)
    pub(super) fn ctl(&self) -> (&'b BufferRef, u64) {
        (&*self.s.ctl, (4 * CTLW * self.st.c) as u64)
    }
}

impl<'a> Enc<'a> {
    pub(super) fn step_x_attn(
        &self,
        s: &Scr,
        ly: &Layer,
        st: St,
        pos: usize,
        bx: Option<(&Bat, &[usize])>,
        bmx: Option<&BatM>,
    ) -> bool {
        let mcfg = crate::model_cfg::global_cfg();
        let Mix::Attn {
            inp,
            out,
            qn,
            kn,
            kc,
            vc,
            ix,
            ik,
            ixr,
        } = &ly.mix
        else {
            unreachable!()
        };
        let ixw = ix.as_ref().filter(|_| crate::qsa::qsa_on());
        let ix_proj_done = if s.w6h.is_some()
            && st.m <= MMAX
            && bx.is_none()
            && bmx.is_none()
            && ly.stq_attn.is_some()
        {
            let sa = ly.stq_attn.unwrap();
            let ix_stq = ixw.and_then(|w| w.stq);
            let ctl = (&*s.ctl, (4 * CTLW * st.c) as u64);
            self.w6h_attn_qkvix(s, &ly.a, &sa, ix_stq, ctl, self.ian.get() != 0, st.m);
            ix_stq.is_some()
        } else {
            self.attn_in_proj(s, ly, inp, st);
            false
        };
        assert!(
            !(ly.idx == mcfg.nl && kvb_mtp() && (bx.is_some() || bmx.is_some())),
            "Q38_KV_MTP=bf16: single stream only (bgen / bmtp: Q38_KV_MTP=q)"
        );
        let cx = AttnCx {
            s,
            ly,
            st,
            pos,
            bx,
            bmx,
            a: &ly.a,
            qn: *qn,
            kn: *kn,
            kc,
            vc,
            ik,
            ixr,
            ixw,
        };
        if let Some(w) = cx.ixw {
            self.attn_ix(&cx, w, ix_proj_done);
        }
        if let Some(bm) =
            bmx.filter(|bm| bmk_on() && !(cx.ixw.is_some() && crate::qsa::sparse(pos + bm.m - 1)))
        {
            self.attn_bmk(&cx, bm);
        } else if bmx.is_some()
            || (cx.ixw.is_some() && (0..st.m).any(|t| crate::qsa::sparse(cx.tok(t).0)))
        {
            self.attn_qsa(&cx);
        } else if let Some((bt, ps)) = bx.filter(|_| battn_on()) {
            self.attn_bb(&cx, bt, ps);
        } else if let Some((bt, ps)) = bx {
            self.attn_b(&cx, bt, ps);
        } else {
            self.attn_plain(&cx);
        }
        if let Some(sa) = ly.stq_attn {
            if s.w6h.is_some()
                && st.m <= MMAX
                && bx.is_none()
                && bmx.is_none()
                && self.w6h_mix_out_hc_write(
                    s,
                    &ly.a,
                    &sa.out,
                    mcfg.qsa_out_dim(),
                    cx.ctl(),
                    self.ian.get() != 0,
                    st.m,
                )
            {
                return true;
            }
            self.stq_dense(
                s,
                &ly.a,
                &sa.out,
                (&s.xo, 0),
                mcfg.qsa_out_dim(),
                true,
                (&s.stq_br, 0),
                mcfg.d,
                0,
                st.m,
            );
        } else {
            self.dense(s, "k_out6", st.m, &ly.a, out, &s.xo, &s.part);
        }
        false
    }

    /// q / k / v projections of the step's tokens into s.proj
    fn attn_in_proj(&self, s: &Scr, ly: &Layer, inp: &M, st: St) {
        let mcfg = crate::model_cfg::global_cfg();
        let (d, qastr, qq, qkv) = (mcfg.d, mcfg.qsa_astr(), mcfg.qsa_qrows(), mcfg.qsa_kvrows());
        let mt = st.m;
        let ctl = (&*s.ctl, (4 * CTLW * st.c) as u64);
        let a: &BufferRef = &ly.a;
        if let Some(sa) = ly.stq_attn {
            self.stq_dense(
                s,
                a,
                &sa.q,
                (&s.mixed, 0),
                d,
                false,
                (&s.proj, 0),
                qastr,
                0,
                mt,
            );
            self.stq_dense(
                s,
                a,
                &sa.k,
                (&s.mixed, 0),
                d,
                false,
                (&s.proj, 0),
                qastr,
                qq,
                mt,
            );
            self.stq_dense(
                s,
                a,
                &sa.v,
                (&s.mixed, 0),
                d,
                false,
                (&s.proj, 0),
                qastr,
                qq + qkv,
                mt,
            );
        } else if inp.gs == 128 {
            self.a8_g128(a, inp, (&s.mixed, 0), d, (&s.proj, 0), qastr, 0, ctl, mt);
        } else {
            self.dense(s, "k_ain", mt, a, inp, &s.mixed, &s.proj);
        }
    }

    /// indexer projections of the mt tokens, then per token: query heads, key ring, pooled block key
    fn attn_ix(&self, cx: &AttnCx, w: &IxW, proj_done: bool) {
        let mcfg = crate::model_cfg::global_cfg();
        let (d, ixd, ixq) = (mcfg.d, mcfg.idx_qk_out(), mcfg.idx_q_dim());
        let (s, ly, a, mt) = (cx.s, cx.ly, cx.a, cx.st.m);
        let ctl = cx.ctl();
        // Q38_IXPAR (R50 B2, 0-ULP form): k_ix_proj reads s.mixed (ready before k_ain) and writes s.ixo, disjoint from
        // k_ain's s.proj / s.fp, so it overlaps the k_ain dispatch (k_ix_post below waits on both)
        if !proj_done {
            if let Some(sm) = w.stq {
                self.stq_dense(s, a, &sm, (&s.mixed, 0), d, false, (&s.ixo, 0), ixd, 0, mt);
            } else if w.gs == 128 {
                let im = M {
                    q: w.w,
                    sb: w.sb,
                    n: ixd,
                    k: d,
                    bits: 8,
                    gs: 128,
                    sg: 0,
                    fr: false,
                };
                self.a8_g128(a, &im, (&s.mixed, 0), d, (&s.ixo, 0), ixd, 0, ctl, mt);
            } else {
                if ixpar_on() {
                    self.par_next();
                }
                self.run2(
                    "k_ix_proj",
                    &[(a, w.w), (a, w.s), (a, w.b), (&s.mixed, 0), (&s.ixo, 0)],
                    ixd / 8,
                    mt,
                    256,
                );
            }
        }
        if let Some(bm) = cx.bmx.filter(|_| bmk_on()) {
            // Q38_BMK: token j of every request in one k_ix_post_bm2 dispatch (j in order: token 1 reads token 0's ring row)
            for j in 0..bm.m {
                let e = self.b("k_ix_post_bm2");
                e.set_compute_pipeline_state(&self.k.ps["k_ix_post_bm2"]);
                for (i, (b, o)) in [
                    (&*s.ixo, 0u64),
                    (a, w.qn),
                    (a, w.kn),
                    (&*s.iq, 0),
                    (&bm.tab, (1024 * ly.idx) as u64),
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                let bq = [j as u32, mt as u32, j as u32, cx.st.c as u32];
                e.set_bytes(7, 16, bq.as_ptr() as *const _);
                e.use_resources(
                    &self.bm_res(bm, ly, false),
                    MTLResourceUsage::Read | MTLResourceUsage::Write,
                );
                e.dispatch_thread_groups(MTLSize::new(bm.b as u64, 1, 1), MTLSize::new(128, 1, 1));
            }
        } else {
            for t in 0..mt {
                let (_, co, tt, _, _, tik, tr) = cx.tok(t);
                if t > 0 && cx.bx.is_some() {
                    self.par_next();
                } // requests are independent; M > 1 tokens share the ring (in order)
                let e = self.b("k_ix_post");
                e.set_compute_pipeline_state(&self.k.ps["k_ix_post"]);
                for (i, (b, o)) in [
                    (&*s.ixo, (4 * ixd * t) as u64),
                    (a, w.qn),
                    (a, w.kn),
                    (&*s.iq, (4 * ixq * t) as u64),
                    (tr, 0),
                    (tik, 0),
                    (cx.tctl(t), co),
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                e.set_bytes(7, 4, &tt as *const u32 as *const _);
                if dbg_off("ix") {
                    e.dispatch_thread_groups(g1(1), MTLSize::new(128, 1, 1));
                } else {
                    self.disp_t(e, t, g1(1), MTLSize::new(128, 1, 1));
                }
            }
        }
    }

    /// Q38_BMK, every token dense: token j of every request in one k_attn_step_qsa_bm2 dispatch (grid (NQ, B)), j in order
    fn attn_bmk(&self, cx: &AttnCx, bm: &BatM) {
        let qqh = crate::model_cfg::global_cfg().qsa_qh;
        let (s, ly, a) = (cx.s, cx.ly, cx.a);
        for j in 0..bm.m {
            let e = self.b("k_attn_step_qsa_bm2");
            e.set_compute_pipeline_state(&self.k.ps["k_attn_step_qsa_bm2"]);
            for (i, (b, o)) in [
                (&*s.proj, 0u64),
                (a, cx.qn),
                (a, cx.kn),
                (&bm.tab, (1024 * ly.idx) as u64),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_buffer(5, Some(&s.xo), 0);
            let bq = [j as u32, cx.st.m as u32, j as u32, cx.st.c as u32];
            e.set_bytes(7, 16, bq.as_ptr() as *const _);
            e.set_buffer(8, Some(&s.isel), 0);
            e.use_resources(
                &self.bm_res(bm, ly, true),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
            e.dispatch_thread_groups(
                MTLSize::new(qqh as u64, bm.b as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
    }

    /// bgen (Q38_BATTN): every request's token in one k_attn_step_bb dispatch (grid (NQ, B))
    fn attn_bb(&self, cx: &AttnCx, bt: &Bat, ps: &[usize]) {
        let qqh = crate::model_cfg::global_cfg().qsa_qh;
        let (s, ly, a, mt) = (cx.s, cx.ly, cx.a, cx.st.m);
        assert!(ps.len() == mt && mt <= 16);
        let e = self.b("k_attn_step_bb");
        e.set_compute_pipeline_state(&self.k.ps["k_attn_step_bb"]);
        for (i, (b, o)) in [
            (&*s.proj, 0u64),
            (a, cx.qn),
            (a, cx.kn),
            (&bt.kva, (256 * ly.idx) as u64),
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *o);
        }
        e.set_buffer(5, Some(&s.xo), 0);
        e.set_buffer(6, Some(&s.ctl), 0);
        let mut bq = [0u32; 17];
        bq[0] = mt as u32;
        for (t, &pt) in ps.iter().enumerate() {
            bq[1 + t] = pt as u32;
        }
        e.set_bytes(7, 68, bq.as_ptr() as *const _);
        let res: Vec<&ResourceRef> = (0..mt)
            .flat_map(|t| match &bt.st[t][ly.idx] {
                RLay::Attn { kc, vc, .. } => [kc as &ResourceRef, vc as &ResourceRef],
                _ => panic!("bgen: layer {} state kind", ly.idx),
            })
            .collect();
        e.use_resources(&res, MTLResourceUsage::Read | MTLResourceUsage::Write);
        e.dispatch_thread_groups(
            MTLSize::new(qqh as u64, mt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// bgen: one k_attn_step_b dispatch per request (independent requests run concurrently)
    fn attn_b(&self, cx: &AttnCx, bt: &Bat, ps: &[usize]) {
        let mcfg = crate::model_cfg::global_cfg();
        let (qastr, qqh) = (mcfg.qsa_astr(), mcfg.qsa_qh);
        let (s, ly, a, mt) = (cx.s, cx.ly, cx.a, cx.st.m);
        for (t, &pt) in ps.iter().enumerate() {
            let RLay::Attn {
                kc: bkc, vc: bvc, ..
            } = &bt.st[t][ly.idx]
            else {
                panic!("bgen: layer {} state kind", ly.idx)
            };
            if t > 0 {
                self.par_next();
            }
            let e = self.b("k_attn_step_b");
            e.set_compute_pipeline_state(&self.k.ps["k_attn_step_b"]);
            for (i, (b, o)) in [
                (&*s.proj, (4 * qastr * t) as u64),
                (a, cx.qn),
                (a, cx.kn),
                (bkc, 0),
                (bvc, 0),
                (&*s.xo, 0),
                (&*s.ctl, (4 * CTLW * pt) as u64),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            let tb = [t as u32, mt as u32];
            e.set_bytes(7, 8, tb.as_ptr() as *const _);
            e.dispatch_thread_groups(g1(qqh), MTLSize::new(256, 1, 1));
        }
    }

    /// single stream, every token dense: the M-token k_attn_step kernel (Wave 3 decode split when opted in)
    fn attn_plain(&self, cx: &AttnCx) {
        if self.w3_decode_dense_on(cx) {
            self.w3_decode_attn(cx);
            return;
        }
        let qqh = crate::model_cfg::global_cfg().qsa_qh;
        let (s, ly, a, mt) = (cx.s, cx.ly, cx.a, cx.st.m);
        let ab = [
            (&*s.proj, 0),
            (a, cx.qn),
            (a, cx.kn),
            (cx.kc, 0),
            (cx.vc, 0),
            (&*s.xo, 0),
            cx.ctl(),
        ];
        if self.dual_on(mt) && !dbg_off("attn") {
            // Q38_DYN_DUAL: the M = 3 kernel (gate_lo) / the M kernel (ia_gate 3); a w <= 3 step leaves positions >= 3 unwritten
            for (i, (kn, g)) in [
                (
                    akn(ly.idx, &format!("k_attn_step_m3o{mt}")),
                    self.gate_lo(qqh, 1),
                ),
                (
                    akn(ly.idx, &mname("k_attn_step", mt)),
                    self.ia_gate(3, qqh, 1),
                ),
            ]
            .into_iter()
            .enumerate()
            {
                if i > 0 {
                    self.par_next();
                }
                let e = self.b(&kn);
                e.set_compute_pipeline_state(&self.k.ps[&kn]);
                for (i, (b, o)) in ab.iter().enumerate() {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                self.disp_g(e, g, g1(qqh), MTLSize::new(256, 1, 1));
            }
        } else {
            self.run(&akn(ly.idx, &mname("k_attn_step", mt)), &ab, qqh, 256);
        }
    }
}
