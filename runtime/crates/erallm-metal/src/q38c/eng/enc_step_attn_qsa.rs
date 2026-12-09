//! `step_x_attn`'s sparse-QSA branch (bmtp, or some token beyond 2048 keys), split into <= 120-line helpers.

use super::enc_step_attn::AttnCx;
use super::*;

impl<'a> Enc<'a> {
    /// (bmtp: always this path; k_attn_step_qsa is the M = 1 arithmetic at position ctl.pos + tt, dense when
    /// the token is not sparse, = the single-stream M-token kernel bit for bit)
    /// some token beyond 2048 keys: per token score + top-512, sparse attention (Q38_IXSCM, single stream M > 1:
    /// one fused score dispatch for the M tokens first, rows t of isc / isel per token)
    pub(super) fn attn_qsa(&self, cx: &AttnCx) {
        let mcfg = crate::model_cfg::global_cfg();
        let (qqh, qkvh) = (mcfg.qsa_qh, mcfg.qsa_kvh);
        let mt = cx.st.m;
        let (fused, grid3) = self.attn_qsa_select_m(cx);
        // R73-2 Q38_QSA_G: the fused single-stream step's attention as k_qsa_kvput (grid (NKV, M)) + k_attn_step_qsa_g{G}
        // (grid (NQ / G, M)), bit-identical to the per-token k_attn_step_qsa loop below (qsa.rs attn_kernel_qsa_g_for)
        let gq = crate::qsa::qsa_g_for(qqh, qkvh);
        // ADR-0003 Wave 3 (ERALLM_METAL_QSA_DECODE_SPLIT=1): the per-token selections below, then one split-K GQA decode
        let w3 = self.w3_decode_sparse_on(cx);
        let gpath = !w3 && gq > 0 && grid3 && crate::qsa::qsa_split() == 0;
        if gpath {
            self.attn_qsa_gpath(cx, gq);
        }
        for t in 0..if gpath { 0 } else { mt } {
            let p = cx.tok(t).0;
            // scratch rows: token t's own under the fused score, else score row 0 (tokens in order) with select row t
            // under Wave 3 (its one attention dispatch reads every token's row) and row 0 otherwise
            let sel_t = (4 * t * crate::qsa::topk()) as u64;
            let (sco, slo) = if fused {
                ((4 * t * (tmax() / 4)) as u64, sel_t)
            } else if w3 {
                (0, sel_t)
            } else {
                (0, 0)
            };
            if cx.ixw.is_some() && crate::qsa::sparse(p) && !grid3 {
                self.attn_qsa_tok_select(cx, t, fused, (sco, slo));
            }
            if !w3 {
                self.attn_qsa_tok_attn(cx, t, slo);
            }
        }
        if w3 {
            self.w3_decode_attn(cx);
        }
    }

    /// Q38_IXSCM fused score of the M tokens and the R72 Q38_IXTOPK3 grid select; returns (fused, grid3)
    fn attn_qsa_select_m(&self, cx: &AttnCx) -> (bool, bool) {
        let (s, mt) = (cx.s, cx.st.m);
        let fused =
            cx.bx.is_none() && cx.bmx.is_none() && mt > 1 && mt <= MMAX && crate::qsa::scm_on();
        if fused {
            let (_, co, _, _, _, tik, _) = cx.tok(0);
            let cnt = (cx.tok(mt - 1).0 + 1) / 4;
            let e = self.b("k_ix_score_m");
            e.set_compute_pipeline_state(&self.k.ps["k_ix_score_m"]);
            for (i, (b, o)) in [(&*s.iq, 0u64), (tik, 0), (&*s.isc, 0), (cx.tctl(0), co)]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            let m32 = mt as u32;
            e.set_bytes(4, 4, &m32 as *const u32 as *const _);
            e.dispatch_thread_groups(g1(cnt.div_ceil(8)), MTLSize::new(256, 1, 1));
        }
        // R72 Q38_IXTOPK3 grid (Q38_IXTOPK3G, default on): the sparse tokens t0 .. mt - 1 of a fused step select in one
        // k_ix_topk3 dispatch, grid (mt - t0): threadgroup g = token t0 + g on score row t0 + g (ungated, like the score)
        let grid3 = fused && crate::qsa::topk3_on() && crate::qsa::topk3g_on();
        if grid3 {
            let t0 = (0..mt).find(|&t| crate::qsa::sparse(cx.tok(t).0)).unwrap();
            let (_, co, tt0, ..) = cx.tok(t0);
            let e = self.b("k_ix_topk3");
            e.set_compute_pipeline_state(&self.k.ps["k_ix_topk3"]);
            for (i, (b, o)) in [
                (&*s.isc, (4 * t0 * (tmax() / 4)) as u64),
                (&*s.isel, (4 * t0 * crate::qsa::topk()) as u64),
                (cx.tctl(t0), co),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            let rs = (tmax() / 4) as u32;
            e.set_bytes(3, 4, &tt0 as *const u32 as *const _);
            e.set_bytes(4, 4, &rs as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((mt - t0) as u64, 1, 1),
                MTLSize::new(1024, 1, 1),
            );
        }
        (fused, grid3)
    }

    /// R73-2 Q38_QSA_G: k_qsa_kvput (grid (NKV, M)) + k_attn_step_qsa_g{gq} (grid (NQ / gq, M))
    fn attn_qsa_gpath(&self, cx: &AttnCx, gq: usize) {
        let mcfg = crate::model_cfg::global_cfg();
        let (qqh, qkvh) = (mcfg.qsa_qh, mcfg.qsa_kvh);
        let (s, a, mt) = (cx.s, cx.a, cx.st.m);
        let (_, co, tt0, tkc, tvc, _, _) = cx.tok(0);
        let tb = [
            0u32,
            mt as u32,
            tt0,
            if self.ian.get() != 0 {
                mask_lo() as u32
            } else {
                64
            },
        ];
        for (kn0, gx) in [
            ("k_qsa_kvput".to_string(), qkvh),
            (format!("k_attn_step_qsa_g{gq}"), qqh / gq),
        ] {
            let kq = akn(cx.ly.idx, &kn0);
            let e = self.b(&format!("{kq}@g{gq}"));
            e.set_compute_pipeline_state(&self.k.ps[&kq]);
            for (i, (b, o)) in [
                (&*s.proj, 0u64),
                (a, cx.qn),
                (a, cx.kn),
                (tkc, 0),
                (tvc, 0),
                (&*s.xo, 0),
                (cx.tctl(0), co),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_bytes(7, 16, tb.as_ptr() as *const _);
            e.set_buffer(8, Some(&s.isel), 0);
            e.dispatch_thread_groups(
                MTLSize::new(gx as u64, mt as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
    }

    /// token t's score (unless fused) + top-k select into isel row slo (`rows` = (score byte offset, select byte offset))
    fn attn_qsa_tok_select(&self, cx: &AttnCx, t: usize, fused: bool, rows: (u64, u64)) {
        let ixq = crate::model_cfg::global_cfg().idx_q_dim();
        let s = cx.s;
        let (sco, slo) = rows;
        let (p, co, tt, _, _, tik, _) = cx.tok(t);
        let cnt = (p + 1) / 4;
        if !fused {
            let e = self.b("k_ix_score");
            e.set_compute_pipeline_state(&self.k.ps["k_ix_score"]);
            for (i, (b, o)) in [
                (&*s.iq, (4 * ixq * t) as u64),
                (tik, 0),
                (&*s.isc, 0),
                (cx.tctl(t), co),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_bytes(4, 4, &tt as *const u32 as *const _);
            e.dispatch_thread_groups(g1(cnt.div_ceil(8)), MTLSize::new(256, 1, 1));
        }
        let tkn = if crate::qsa::topk3_on() {
            "k_ix_topk3"
        } else if crate::qsa::topk2_on() {
            "k_ix_topk2"
        } else {
            "k_ix_topk"
        };
        let e = self.b(tkn);
        e.set_compute_pipeline_state(&self.k.ps[tkn]);
        for (i, (b, o)) in [(&*s.isc, sco), (&*s.isel, slo), (cx.tctl(t), co)]
            .iter()
            .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *o);
        }
        e.set_bytes(3, 4, &tt as *const u32 as *const _);
        let rs0 = 0u32;
        e.set_bytes(4, 4, &rs0 as *const u32 as *const _);
        self.disp_t(
            e,
            t,
            g1(1),
            MTLSize::new(if tkn == "k_ix_topk3" { 1024 } else { 256 }, 1, 1),
        );
    }

    /// token t's k_attn_step_qsa (R71 Q38_QSA_SPLIT: k_attn_step_qsa_sk + k_qsa_comb for single-stream sparse tokens)
    fn attn_qsa_tok_attn(&self, cx: &AttnCx, t: usize, slo: u64) {
        let mcfg = crate::model_cfg::global_cfg();
        let (qastr, qqh) = (mcfg.qsa_astr(), mcfg.qsa_qh);
        let (s, a, mt) = (cx.s, cx.a, cx.st.m);
        let (p, co, tt, tkc, tvc, _, _) = cx.tok(t);
        // R71 Q38_QSA_SPLIT: single-stream sparse tokens split their keys over S threadgroups per head + k_qsa_comb
        let sk = crate::qsa::qsa_split();
        let skon = sk > 0 && cx.bx.is_none() && cx.bmx.is_none() && crate::qsa::sparse(p);
        let kq = akn(
            cx.ly.idx,
            if skon {
                "k_attn_step_qsa_sk"
            } else {
                "k_attn_step_qsa"
            },
        );
        let e = self.b(&kq);
        e.set_compute_pipeline_state(&self.k.ps[&kq]);
        for (i, (b, o)) in [
            (&*s.proj, (4 * qastr * t) as u64),
            (a, cx.qn),
            (a, cx.kn),
            (tkc, 0),
            (tvc, 0),
            (&*s.xo, 0),
            (cx.tctl(t), co),
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *o);
        }
        let tb = [t as u32, mt as u32, tt, 0];
        e.set_bytes(7, 16, tb.as_ptr() as *const _);
        e.set_buffer(8, Some(&s.isel), slo);
        if skon {
            e.set_buffer(9, Some(&s.qsp), 0);
            self.disp_t(
                e,
                t,
                MTLSize::new(qqh as u64, sk as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            let e = self.b("k_qsa_comb");
            e.set_compute_pipeline_state(&self.k.ps["k_qsa_comb"]);
            for (i, (b, o)) in [
                (&*s.proj, (4 * qastr * t) as u64),
                (&*s.qsp, 0),
                (&*s.xo, 0),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_bytes(3, 16, tb.as_ptr() as *const _);
            self.disp_t(e, t, g1(qqh), MTLSize::new(256, 1, 1));
        } else {
            self.disp_t(e, t, g1(qqh), MTLSize::new(256, 1, 1));
        }
    }
}
