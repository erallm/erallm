use super::*;

impl<'a> Enc<'a> {
    /// HC: grouped norm -> mix down (K-slices) -> mid -> up -> mixed (+ inject gates when `inj`), for `mt` tokens
    pub(super) fn hc(&self, s: &Scr, a: &BufferRef, w: &HcW, inj: bool, mt: usize) {
        // ADR-0003 Wave 6H (`ERALLM_METAL_WAVE6_DECODE=1`): unified scalar M = 1..6 HC2 (bit-exact across M = 1..6).
        if inj && s.w6h.is_some() && mt <= MMAX && w.cm && !self.use_pf(mt) {
            return self.w6h_hc(s, a, w, (&*s.ctl, 0), false, mt);
        }
        // ADR-0003 Wave 6C (`ERALLM_METAL_WAVE6_HC_PF=1`): HC4 prefill FP16 MMA; panics instead of falling back.
        if inj && self.w6c_hc_on(s, mt) {
            return self.hc_w6_pf(s, a, w, mt, None);
        }
        assert!(
            !(inj && s.mps_pf_on && mt >= crate::mps_pf::MPS_PF_MIN_M),
            "{}=1 requires Wave 6C hc_pf active for HC2 prefill (M={mt}); refusing silent fallback",
            crate::mps_pf::ENV_WAVE6_MPS_PF
        );
        let cfg = crate::model_cfg::global_cfg();
        let (d, h, hc_lr) = (cfg.d, cfg.h(), cfg.hc_lr);
        let (nd_tgs, mo_tgs, part_el) =
            (cfg.hc_nd_tgs(), cfg.hc_mo_tgs(), cfg.hc_part_elems() as u64);
        // Track 10 HC 5->2: norm+inject+down, mid+up+mix (one token at a time for M > 1)
        let f = if w.cm {
            Some("a8")
        } else if w.down.fr
            && w.up.fr
            && w.down.bits == w.up.bits
            && w.down.n == hc_lr
            && w.up.n == h
        {
            Some(if w.down.bits == 4 { "f4" } else { "f3" })
        } else {
            None
        };
        assert!(
            !w.cm || (inj && self.k.fuse && self.k.hc2),
            "HC weights are chunk-major (Q38_HC2 at load): 2-dispatch path only"
        );
        if let (Some(f), true) = (f, inj && self.k.fuse && self.k.hc2) {
            let (nd, mo) = (format!("k_hc2_nd_{f}"), format!("k_hc2_mo_{f}"));
            if f != "a8" && cfg.is_125b_legacy() && crate::hc2m::hc2m_on() {
                // Q38_HC2M: one nd + one mo dispatch for the mt tokens (token strides inside the kernels)
                let np = if f == "f3" { 3 } else { 4 };
                let mut b: Vec<(&BufferRef, u64)> = vec![
                    (&s.h, 0),
                    (a, w.norm),
                    (a, w.inj),
                    (a, w.down.q),
                    (a, w.down.sb),
                ];
                if f == "f3" {
                    b.push((a, w.down.sg));
                }
                b.extend([(&*s.n, 0), (&*s.blk, 0), (&*s.part, 0)]);
                self.run(&crate::hc2m::nd_name(np, mt), &b, nd_tgs, 256);
                let mut b: Vec<(&BufferRef, u64)> = vec![(&s.part, 0), (a, w.up.q), (a, w.up.sb)];
                if f == "f3" {
                    b.push((a, w.up.sg));
                }
                b.extend([(&*s.n, 0), (&*s.blk, 0), (&*s.mixed, 0), (&*s.inj, 0)]);
                self.run(
                    &crate::hc2m::mo_name(np, mt),
                    &b,
                    mo_tgs,
                    crate::hc2m::mo_threads(np),
                );
                return;
            }
            if f == "a8" && hc2mma_on() {
                // Q38_HC2MMA: parameterized k_mma8-layout a8 HC2 pair, <= 8 tokens per weight pass (columns independent: M = 1 == M = 8)
                // Q38_HC2MMA=2: R44 v2 (125B legacy only: nd 160 x 160 threads, mo 160 x 128)
                // Q38_HC2MMA16: 8 < M <= 16 in one weight pass (hc2m16.rs, bitwise == the 8-token chunks)
                let use_v2 = cfg.is_125b_legacy() && hc2mma_v2();
                if mt == 1
                    && !use_v2
                    && hc2mma_m1_on()
                    && !self.dual_on(1)
                    && self.k.ps.contains_key(crate::hc2m16::ND1)
                {
                    let e = self.b(crate::hc2m16::ND1);
                    e.set_compute_pipeline_state(&self.k.ps[crate::hc2m16::ND1]);
                    for (i, (b, o)) in [
                        (&*s.h, 0u64),
                        (a, w.norm),
                        (a, w.inj),
                        (a, w.down.q),
                        (a, w.down.sb),
                        (&*s.n, 0),
                        (&*s.blk, 0),
                        (&*s.part, 0),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    e.dispatch_thread_groups(g1(nd_tgs), MTLSize::new(256, 1, 1));
                    let e = self.b(crate::hc2m16::MO1);
                    e.set_compute_pipeline_state(&self.k.ps[crate::hc2m16::MO1]);
                    for (i, (b, o)) in [
                        (&*s.part, 0u64),
                        (a, w.up.q),
                        (a, w.up.sb),
                        (&*s.n, 0),
                        (&*s.blk, 0),
                        (&*s.mixed, 0),
                        (&*s.inj, 0),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    e.dispatch_thread_groups(g1(mo_tgs), MTLSize::new(256, 1, 1));
                    return;
                }
                if self.use_pf(mt)
                    && !use_v2
                    && !self.dual_on(mt)
                    && self.k.ps.contains_key(crate::hc2m16::ND_PF)
                {
                    let mv = mt as u32;
                    let gy = mt.div_ceil(16) as u64;
                    let e = self.b(crate::hc2m16::ND_PF);
                    e.set_compute_pipeline_state(&self.k.ps[crate::hc2m16::ND_PF]);
                    for (i, (b, o)) in [
                        (&*s.h, 0u64),
                        (a, w.norm),
                        (a, w.inj),
                        (a, w.down.q),
                        (a, w.down.sb),
                        (&*s.n, 0),
                        (&*s.blk, 0),
                        (&*s.part, 0),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    e.set_bytes(8, 4, &mv as *const u32 as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new(nd_tgs as u64, gy, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    let e = self.b(crate::hc2m16::MO_PF);
                    e.set_compute_pipeline_state(&self.k.ps[crate::hc2m16::MO_PF]);
                    for (i, (b, o)) in [
                        (&*s.part, 0u64),
                        (a, w.up.q),
                        (a, w.up.sb),
                        (&*s.n, 0),
                        (&*s.blk, 0),
                        (&*s.mixed, 0),
                        (&*s.inj, 0),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    e.set_bytes(7, 4, &mv as *const u32 as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new(mo_tgs as u64, gy, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    return;
                }
                let m16 = !use_v2
                    && mt > 8
                    && crate::hc2m16::on()
                    && self.k.ps.contains_key(crate::hc2m16::ND);
                let (nd, mo, gn, tn, gm, tm) = if m16 {
                    (
                        crate::hc2m16::ND,
                        crate::hc2m16::MO,
                        nd_tgs,
                        256,
                        mo_tgs,
                        256,
                    )
                } else if use_v2 {
                    (
                        "k_hc2_nd_a8_mma8_v2",
                        "k_hc2_mo_a8_mma8_v2",
                        160,
                        160,
                        160,
                        128,
                    )
                } else {
                    (
                        crate::hc2m16::ND8,
                        crate::hc2m16::MO8,
                        nd_tgs,
                        256,
                        mo_tgs,
                        256,
                    )
                };
                let ck = if m16 { 16 } else { 8 };
                for c0 in (0..mt).step_by(ck) {
                    let mm = (mt - c0).min(ck) as u32;
                    let c = c0 as u64;
                    // Q38_DYN_DUAL: mm = 3 (gate_lo) and mm (ia_gate 3) passes of the same kernels on masked M > 3 steps
                    let dual = c0 == 0 && self.dual_on(mm as usize);
                    let vs: Vec<(u32, Option<u64>, Option<u64>)> = if dual {
                        vec![
                            (3, self.gate_lo(gn, 1), self.gate_lo(gm, 1)),
                            (mm, self.ia_gate(3, gn, 1), self.ia_gate(3, gm, 1)),
                        ]
                    } else {
                        vec![(mm, None, None)]
                    };
                    for (i, &(mv, gd, _)) in vs.iter().enumerate() {
                        if i > 0 {
                            self.par_next();
                        }
                        let e = self.b(nd);
                        e.set_compute_pipeline_state(&self.k.ps[nd]);
                        for (i, (b, o)) in [
                            (&*s.h, 4 * h as u64 * c),
                            (a, w.norm),
                            (a, w.inj),
                            (a, w.down.q),
                            (a, w.down.sb),
                            (&*s.n, 4 * h as u64 * c),
                            (&*s.blk, 4 * 64 * c),
                            (&*s.part, 4 * part_el * c),
                        ]
                        .iter()
                        .enumerate()
                        {
                            e.set_buffer(i as u64, Some(b), *o);
                        }
                        e.set_bytes(8, 4, &mv as *const u32 as *const _);
                        self.disp_g(e, gd, g1(gn), MTLSize::new(tn, 1, 1));
                    }
                    for (i, &(mv, _, gm_)) in vs.iter().enumerate() {
                        if i > 0 {
                            self.par_next();
                        }
                        let e = self.b(mo);
                        e.set_compute_pipeline_state(&self.k.ps[mo]);
                        for (i, (b, o)) in [
                            (&*s.part, 4 * part_el * c),
                            (a, w.up.q),
                            (a, w.up.sb),
                            (&*s.n, 4 * h as u64 * c),
                            (&*s.blk, 4 * 64 * c),
                            (&*s.mixed, 4 * d as u64 * c),
                            (&*s.inj, 16 * c),
                        ]
                        .iter()
                        .enumerate()
                        {
                            e.set_buffer(i as u64, Some(b), *o);
                        }
                        e.set_bytes(7, 4, &mv as *const u32 as *const _);
                        self.disp_g(e, gm_, g1(gm), MTLSize::new(tm, 1, 1));
                    }
                }
                return;
            }
            if f == "a8" && mt > 1 && cfg.is_125b_legacy() && hc2a8m_on() {
                // M > 4: chunks of <= 4 tokens through the m4 pair (bkprof 15:43: b8 pair 76 + 70 us vs m4 27 + 25 us per call);
                // Q38_HC2B8=1: the R34 b8 pair for all M tokens at once
                // Q38_HC2LEAN=1: Radar R38 lean single-pass B <= 8 pair (TG 9.4 / 10.4 KB) for M > 4
                let (nd, mo, ck) = if hc2b8_on() {
                    ("k_hc2_nd_a8_b8", "k_hc2_mo_a8_b8", mt.min(8))
                } else if mt > 4 && hc2lean_on() {
                    ("k_hc2_nd_a8_b8_lean", "k_hc2_mo_a8_b8_lean", mt.min(8))
                } else {
                    ("k_hc2_nd_a8_m4", "k_hc2_mo_a8_m4", 4)
                };
                assert!(ck <= 8, "HC2 b8 / lean: M <= 8 (the kernels clamp M)");
                for c0 in (0..mt).step_by(ck) {
                    let mm = (mt - c0).min(ck) as u32;
                    let c = c0 as u64;
                    let e = self.b(nd);
                    e.set_compute_pipeline_state(&self.k.ps[nd]);
                    for (i, (b, o)) in [
                        (&*s.h, 4 * h as u64 * c),
                        (a, w.norm),
                        (a, w.inj),
                        (a, w.down.q),
                        (a, w.down.sb),
                        (&*s.n, 4 * h as u64 * c),
                        (&*s.blk, 4 * 64 * c),
                        (&*s.part, 4 * part_el * c),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    e.set_bytes(8, 4, &mm as *const u32 as *const _);
                    e.dispatch_thread_groups(g1(nd_tgs), MTLSize::new(256, 1, 1));
                    let e = self.b(mo);
                    e.set_compute_pipeline_state(&self.k.ps[mo]);
                    for (i, (b, o)) in [
                        (&*s.part, 4 * part_el * c),
                        (a, w.up.q),
                        (a, w.up.sb),
                        (&*s.n, 4 * h as u64 * c),
                        (&*s.blk, 4 * 64 * c),
                        (&*s.mixed, 4 * d as u64 * c),
                        (&*s.inj, 16 * c),
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    e.set_bytes(7, 4, &mm as *const u32 as *const _);
                    e.dispatch_thread_groups(g1(mo_tgs), MTLSize::new(512, 1, 1));
                }
                return;
            }
            for t in 0..mt as u64 {
                let (ho, xo, io) = (4 * h as u64 * t, 4 * d as u64 * t, 16 * t);
                let mut b: Vec<(&BufferRef, u64)> = vec![
                    (&s.h, ho),
                    (a, w.norm),
                    (a, w.inj),
                    (a, w.down.q),
                    (a, w.down.sb),
                ];
                if f == "f3" {
                    b.push((a, w.down.sg));
                }
                b.extend([(&*s.n, ho), (&*s.blk, 0), (&*s.part, 0)]);
                self.run(&nd, &b, nd_tgs, 256);
                let mut b: Vec<(&BufferRef, u64)> = vec![(&s.part, 0), (a, w.up.q), (a, w.up.sb)];
                if f == "f3" {
                    b.push((a, w.up.sg));
                }
                b.extend([(&*s.n, ho), (&*s.blk, 0), (&*s.mixed, xo), (&*s.inj, io)]);
                self.run(&mo, &b, mo_tgs, if f == "f3" { 256 } else { 512 });
            }
            return;
        }
        if inj && self.k.fuse {
            self.run2(
                "k_hc_norm_inj",
                &[(&s.h, 0), (a, w.norm), (&s.n, 0), (a, w.inj), (&s.blk, 0)],
                cfg.h_tgs256(),
                mt,
                256,
            );
            self.dense(s, "k_hcdown", mt, a, &w.down, &s.n, &s.part);
            self.run2(
                "k_hc_mid",
                &[(&s.part, 0), (&s.m, 0)],
                hc_lr.div_ceil(256),
                mt,
                256,
            );
            self.dense(s, "k_hcup", mt, a, &w.up, &s.m, &s.up);
            self.run2(
                "k_hc_out2",
                &[
                    (&s.up, 0),
                    (&s.n, 0),
                    (&s.blk, 0),
                    (&s.mixed, 0),
                    (&s.inj, 0),
                ],
                d / 256,
                mt,
                256,
            );
            return;
        }
        assert!(mt == 1 || !inj, "unfused HC path: M = 1 only");
        self.run2(
            "k_hc_norm",
            &[(&s.h, 0), (a, w.norm), (&s.n, 0)],
            cfg.hc,
            mt,
            256,
        );
        self.dense(s, "k_hcdown", mt, a, &w.down, &s.n, &s.part);
        if inj {
            self.bfdot(a, w.inj, &s.n, &s.blk, h, cfg.hc);
        }
        self.run2(
            "k_hc_mid",
            &[(&s.part, 0), (&s.m, 0)],
            hc_lr.div_ceil(256),
            mt,
            256,
        );
        self.dense(s, "k_hcup", mt, a, &w.up, &s.m, &s.up);
        self.run2(
            "k_hc_out",
            &[
                (&s.up, 0),
                (&s.n, 0),
                (&s.blk, 0),
                (&s.mixed, 0),
                (&s.inj, 0),
            ],
            d / 256,
            mt,
            256,
        );
    }

    /// embedding of toks[i] (M = 1, step i)
    pub fn embed(&self, s: &Scr, hd: &Head, i: usize) {
        self.embed_st(s, hd, St { m: 1, c: i })
    }
    /// embeddings of toks[ctl.pos + t], t < st.m -> h + t * H
    pub fn embed_st(&self, s: &Scr, hd: &Head, st: St) {
        let cfg = crate::model_cfg::global_cfg();
        self.run2(
            "k_embed",
            &[
                (&hd.a, hd.emb_w),
                (&hd.a, hd.emb_s),
                (&hd.a, hd.emb_b),
                (&s.toks, 0),
                (&s.h, 0),
                (&s.ctl, (4 * CTLW * st.c) as u64),
            ],
            cfg.d / 256,
            st.m,
            256,
        );
    }

    /// one M = 1 decode step of layer `ly` at position `pos` (control block `pos`: the identity ctl of M = 1 decoding;
    /// the PLE staging slot is pos % nslot())
    pub fn layer(&self, s: &Scr, ly: &Layer, pos: usize, slot: usize) {
        debug_assert_eq!(slot, pos % nslot());
        self.step(s, ly, St { m: 1, c: pos }, pos)
    }
    /// one step of layer `ly`: st.m tokens at positions ctl[st.c].pos + t (`pos` = that position, host-known in the
    /// M = 1 drivers; used only for the context-limit check and the megakernel)
    pub fn step(&self, s: &Scr, ly: &Layer, st: St, pos: usize) {
        self.step_x(s, ly, st, pos, None, None)
    }
    /// q38c bmtp: one batched MTP verify step of layer `ly`: request r's M tokens = rows r M .. r M + M - 1, its control block
    /// c of its own ctl (pos = the common upper bound of the requests' positions)
    pub fn step_m(&self, s: &Scr, ly: &Layer, bm: &BatM, c: usize, pos: usize) {
        self.step_x(s, ly, St { m: bm.b * bm.m, c }, pos, None, Some(bm))
    }
    /// embeddings of the B x M tokens toks_r[ctl_r[c].pos + j] -> h rows r M + j
    pub fn embed_m(&self, s: &Scr, hd: &Head, bm: &BatM, c: usize) {
        let cfg = crate::model_cfg::global_cfg();
        let h = cfg.h();
        for (r, q) in bm.req.iter().enumerate() {
            if r > 0 {
                self.par_next();
            }
            self.run2(
                "k_embed",
                &[
                    (&hd.a, hd.emb_w),
                    (&hd.a, hd.emb_s),
                    (&hd.a, hd.emb_b),
                    (&q.toks, 0),
                    (&s.h, (4 * h * r * bm.m) as u64),
                    (&q.ctl, (4 * CTLW * c) as u64),
                ],
                cfg.d / 256,
                bm.m,
                256,
            );
        }
    }
    /// q38c bgen: one batched step of layer `ly`: token t = request t's M = 1 token at position ps[t] (st.c unused;
    /// `pos` = max ps). Stateless kernels run once for the B tokens; embed / PLE / GDN step / attention per token with
    /// request t's state (bit-identical per token to its single-stream M = 1 step)
    pub fn step_b(&self, s: &Scr, ly: &Layer, bt: &Bat, ps: &[usize]) {
        self.step_x(
            s,
            ly,
            St { m: ps.len(), c: 0 },
            *ps.iter().max().unwrap(),
            Some((bt, ps)),
            None,
        )
    }
    /// embeddings of the B requests' current tokens -> h + t * H
    pub fn embed_b(&self, s: &Scr, hd: &Head, bt: &Bat, ps: &[usize]) {
        let cfg = crate::model_cfg::global_cfg();
        let h = cfg.h();
        for (t, &p) in ps.iter().enumerate() {
            if t > 0 {
                self.par_next();
            }
            self.run2(
                "k_embed",
                &[
                    (&hd.a, hd.emb_w),
                    (&hd.a, hd.emb_s),
                    (&hd.a, hd.emb_b),
                    (&bt.toks, bt.tok_off(t)),
                    (&s.h, (4 * h * t) as u64),
                    (&s.ctl, (4 * CTLW * p) as u64),
                ],
                cfg.d / 256,
                1,
                256,
            );
        }
    }
    /// Wave 6I-1 / 6J-1 HC2 prefill tail (`mt >= 64`, runs immediately after `k_hc_w6_wr_norm`):
    /// fused zero-switch A8 SMAT `k_hc_down_smat_w6i` (NB=2, MB=4, FP32 -> SiLU -> `m_h16`) ->
    /// `k_hc_up_mix_inj_w6i` (Q=4, MB=4, FP32 -> sigmoid * nh * 0.25 -> `mixed` + `inj`).
    pub(super) fn hc_w6i_mps_pf(
        &self,
        s: &Scr,
        mps: &crate::mps_pf::MpsPfScr,
        a: &BufferRef,
        w: &HcW,
        mt: usize,
    ) {
        use crate::mps_pf::{ENV_WAVE6_MPS_PF, K_HC_DOWN_SMAT, K_HC_UP_MIX, MPS_PF_MIN_M};
        let cfg = crate::model_cfg::global_cfg();
        let (d, fh, low) = (cfg.d, cfg.h(), cfg.hc_lr);
        let fail = |why: String| -> ! {
            panic!("ADR-0003 Wave 6I-1 HC2 prefill ({ENV_WAVE6_MPS_PF}=1, d={d}, low={low}, M={mt}): {why}; refusing silent fallback")
        };
        if mt < MPS_PF_MIN_M || mt > mps.alloc_m {
            fail(format!(
                "mt={mt} out of range {MPS_PF_MIN_M}..={}",
                mps.alloc_m
            ));
        }
        if cfg.hc != 4 || d == 0 || d % 256 != 0 || low == 0 || low % 64 != 0 || fh % 64 != 0 {
            fail(format!(
                "unsupported HC2 shape hc={} d={d} low={low}",
                cfg.hc
            ));
        }
        let m32 = mt as u32;
        let m_tiles = mt.div_ceil(32) as u64;
        // Per-(token, group) FP32 m_sc[mt, low / 64] written by DOWN and consumed by UP.
        let need_msc = mt
            .checked_mul(low / 64)
            .and_then(|n| n.checked_mul(4))
            .unwrap_or_else(|| fail("HC2 m_sc bytes overflow".into()));
        if (mps.xsc_f32.length() as usize) < need_msc {
            fail(format!(
                "mps.xsc_f32 {} B < {need_msc} B needed for HC2 per-(token, group) m_sc",
                mps.xsc_f32.length()
            ));
        }
        // 1. Fused HC2 down A8 SMAT + SiLU: s.n[mt, FH] * Wd[FLOW, FH]^T -> s.part (m_h16) + mps.xsc_f32 (m_sc)
        // Swizzled grid `(FLOW / 64, m_tiles, 1)` shares `s.n` across all N-tiles in L2.
        {
            let e = self.b(K_HC_DOWN_SMAT);
            e.set_compute_pipeline_state(mps.pipe(K_HC_DOWN_SMAT));
            e.set_buffer(0, Some(&s.n), 0);
            e.set_buffer(1, Some(a), w.down.q);
            e.set_buffer(2, Some(a), w.down.sb);
            e.set_buffer(3, Some(&s.part), 0);
            e.set_buffer(4, Some(&mps.xsc_f32), 0);
            e.set_bytes(5, 4, &m32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((low / 64) as u64, m_tiles, 1),
                MTLSize::new(128, 1, 1),
            );
        }
        // 2. Fused HC2 up Q4 A8 SMAT + sigmoid * nh * 0.25 + inject gate -> s.mixed[mt, FD] + s.inj[mt, 4]
        {
            let e = self.b(K_HC_UP_MIX);
            e.set_compute_pipeline_state(mps.pipe(K_HC_UP_MIX));
            e.set_buffer(0, Some(&s.part), 0);
            e.set_buffer(1, Some(a), w.up.q);
            e.set_buffer(2, Some(a), w.up.sb);
            e.set_buffer(3, Some(&s.n), 0);
            e.set_buffer(4, Some(&s.blk), 0);
            e.set_buffer(5, Some(&s.mixed), 0);
            e.set_buffer(6, Some(&s.inj), 0);
            e.set_buffer(7, Some(&mps.xsc_f32), 0);
            e.set_bytes(8, 4, &m32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((d / 32) as u64, m_tiles, 1),
                MTLSize::new(128, 1, 1),
            );
        }
    }
    /// Q38_BMK: the B requests' attention-layer state buffers read / written through bm.tab (kv: + K / V caches)
    pub(super) fn bm_res<'b>(&self, bm: &'b BatM, ly: &Layer, kv: bool) -> Vec<&'b ResourceRef> {
        bm.req
            .iter()
            .flat_map(|q| {
                let RSm::Attn { kc, vc, ik, ixr } = &q.lay[ly.idx] else {
                    panic!("bmtp: layer {} state kind", ly.idx)
                };
                let mut v: Vec<&ResourceRef> = vec![&q.ctl, ixr, ik];
                if kv {
                    v.push(kc);
                    v.push(vc);
                }
                v
            })
            .collect()
    }
}
