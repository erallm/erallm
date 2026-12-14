use super::*;

impl<'a> Enc<'a> {
    pub fn prefill_layer(
        &self,
        s: &Scr,
        ly: &Layer,
        pos: usize,
        mt: usize,
        gdn_in_cs: usize,
        gdn_out_cs: usize,
    ) {
        let pf_on = crate::prefill::prefill_pf_on();
        let _pf_guard = self.enter_prefill(true);
        assert!(
            mt >= 1 && mt <= crate::prefill::PREFILL_M_MAX,
            "prefill_layer: mt={mt}"
        );
        assert!(
            pos + mt <= tmax(),
            "prefill_layer: context limit {}",
            tmax()
        );
        let a: &BufferRef = &ly.a;

        // 1. PLE layer 1: unpack all `mt` embeddings -> key/val proj -> causal dilation-3 waves of <= 3 tokens.
        self.prefill_ple(s, ly, pos, mt);

        // 2. Attention/GDN HC (dispatches `hc2m16` in <= 16-token tiles when enabled, or parameterized HC2 fallback).
        self.hc(s, a, &ly.ha, true, mt);

        // 3. Sequence mixer (GDN M<=32 single-dispatch FP32 state OR causal QSA attention + indexer).
        match &ly.mix {
            Mix::Gdn { .. } => self.prefill_gdn(s, ly, pos, mt, (gdn_in_cs, gdn_out_cs), pf_on),
            Mix::Attn { .. } => self.prefill_attn(s, ly, pos, mt, pf_on),
        }

        self.prefill_moe(s, ly, pos, mt, pf_on);
    }

    /// Prefill step 1: PLE layer-1 embedding unpack, key/val projection, and causal dilation-3 waves.
    fn prefill_ple(&self, s: &Scr, ly: &Layer, pos: usize, mt: usize) {
        let Some(p) = &ly.ple else {
            return;
        };
        let mcfg = crate::model_cfg::global_cfg();
        let (d, h, hc) = (mcfg.d, mcfg.h(), mcfg.hc);
        let ple_kv_n = (hc + 1) * d;
        let a: &BufferRef = &ly.a;
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
        self.ple_emb((&s.stage, 0), (&s.emb, 0), ctl, mt);
        self.ple_kv(s, a, p, ctl, mt);
        for (c0, wpos, wmc) in crate::prefill::ple_wave_ranges(pos, mt) {
            self.run2(
                "k_ple",
                &[
                    (&s.h, (4 * h * c0) as u64),
                    (&s.proj, (4 * ple_kv_n * c0) as u64),
                    (a, p.nk),
                    (a, p.nq),
                    (a, p.nc),
                    (a, p.cw),
                    (&s.ring, 0),
                    (&s.ctl, (4 * CTLW * wpos) as u64),
                ],
                hc,
                wmc,
                1024,
            );
        }
    }

    /// Prefill GDN mixer: input projections, chained FP32 recurrence, gated norm, and output projection.
    fn prefill_gdn(
        &self,
        s: &Scr,
        ly: &Layer,
        pos: usize,
        mt: usize,
        (gdn_in_cs, gdn_out_cs): (usize, usize),
        pf_on: bool,
    ) {
        let Mix::Gdn {
            out,
            cw,
            al,
            dt,
            nw,
            sf,
            cs,
            ..
        } = &ly.mix
        else {
            unreachable!("prefill_gdn: not a GDN layer")
        };
        let mcfg = crate::model_cfg::global_cfg();
        let (d, gvd, gvh) = (mcfg.d, mcfg.gdn_vd(), mcfg.gdn_vh);
        let a: &BufferRef = &ly.a;
        self.prefill_gdn_proj(s, ly, pos, mt);
        // Register-resident FP32 GDN prefill: Wave 6L-1 pipelined WY MMA recurrence for all mt >= 1.
        let gdn_c = (*cw, *al, *dt);
        if s.w6g_gdn.on {
            self.w6g_gdn_pipe(s, a, gdn_c, sf, cs, (gdn_in_cs, gdn_out_cs), mt, pf_on);
        } else {
            self.prefill_gdn_rec(s, a, gdn_c, sf, cs, (gdn_in_cs, gdn_out_cs), mt, pf_on);
        }
        self.run2(
            "k_gdn_norm",
            &[(&s.y, 0), (&s.proj, 0), (a, *nw), (&s.xo, 0)],
            gvh,
            mt,
            128,
        );
        if let Some(sg) = ly.stq_gdn {
            self.stq_dense(
                s,
                a,
                &sg.out,
                (&s.xo, 0),
                gvd,
                true,
                (&s.stq_br, 0),
                d,
                0,
                mt,
            );
        } else {
            self.dense(s, "k_out6", mt, a, out, &s.xo, &s.part);
        }
    }

    /// Wave 6J-1 single-pass software-pipelined GDN prefill (`k_gdn_conv_prep_w6g` -> `k_gdn_pipe_recur_w6g`,
    /// grid `(DV / 16, HV, 1) x 128`). Panics on any unmet contract (zero silent fallback).
    #[allow(clippy::too_many_arguments)]
    fn w6g_gdn_pipe(
        &self,
        s: &Scr,
        a: &BufferRef,
        gdn_c: (u64, u64, u64),
        sf: &BufferRef,
        cs: &[Buffer; 6],
        cs_idx: (usize, usize),
        mt: usize,
        pf_on: bool,
    ) {
        let pipes = (
            self.k.ps.get(crate::gdn_wy::W6G_PREP_KERNEL),
            self.k.ps.get(crate::gdn_wy::W6G_RECUR_KERNEL),
        );
        crate::gdn_wy::encode_pipe_gdn(
            |n| self.b(n),
            pipes,
            &s.w6g_gdn,
            (&s.proj, &s.y),
            a,
            gdn_c,
            sf,
            cs,
            cs_idx,
            mt,
            pf_on,
        );
    }

    /// Prefill GDN input projections (`qkv`, `z`, and `a/b` gates) into `s.proj`.
    fn prefill_gdn_proj(&self, s: &Scr, ly: &Layer, pos: usize, mt: usize) {
        let Mix::Gdn { inp, ab, .. } = &ly.mix else {
            unreachable!("prefill_gdn_proj: not a GDN layer")
        };
        let mcfg = crate::model_cfg::global_cfg();
        let (d, gproj, gch, gvd, gvh) = (
            mcfg.d,
            mcfg.gdn_proj(),
            mcfg.gdn_ch(),
            mcfg.gdn_vd(),
            mcfg.gdn_vh,
        );
        let a: &BufferRef = &ly.a;
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
        let gqkvz = gch + gvd;
        if let Some(sg) = ly.stq_gdn {
            self.stq_dense(
                s,
                a,
                &sg.qkv,
                (&s.mixed, 0),
                d,
                false,
                (&s.proj, 0),
                gproj,
                0,
                mt,
            );
            self.stq_dense(
                s,
                a,
                &sg.z,
                (&s.mixed, 0),
                d,
                false,
                (&s.proj, 0),
                gproj,
                gch,
                mt,
            );
            let abm = ab.as_ref().expect("STQ GDN prefill missing in_proj_{a,b}");
            if abm.is_bf16() {
                self.a8_g128(
                    a,
                    abm,
                    (&s.mixed, 0),
                    d,
                    (&s.proj, 0),
                    gproj,
                    gqkvz,
                    ctl,
                    mt,
                );
            } else if abm.gs == 128 {
                if self.use_pf(mt) && mt >= crate::mps_pf::MPS_PF_MIN_M {
                    if let Some(mps) =
                        crate::mps_pf::require_scr(s.mps_pf_on, s.mps_pf.as_ref(), "GDN ab")
                    {
                        self.w6i_a8_h16_pf(
                            mps,
                            a,
                            abm,
                            (&s.mixed, 0),
                            d,
                            (&s.proj, 0),
                            gproj,
                            gqkvz,
                            mt,
                        );
                    } else {
                        self.a8_g128(
                            a,
                            abm,
                            (&s.mixed, 0),
                            d,
                            (&s.proj, 0),
                            gproj,
                            gqkvz,
                            ctl,
                            mt,
                        );
                    }
                } else {
                    self.a8_g128(
                        a,
                        abm,
                        (&s.mixed, 0),
                        d,
                        (&s.proj, 0),
                        gproj,
                        gqkvz,
                        ctl,
                        mt,
                    );
                }
            } else {
                let gab_tgs = (2 * gvh) / 8;
                for t in 0..mt as u64 {
                    self.run(
                        "k_gab",
                        &[
                            (a, abm.q),
                            (a, abm.sb),
                            (&s.mixed, 4 * d as u64 * t),
                            (&s.proj, 4 * (gproj as u64 * t + gqkvz as u64)),
                        ],
                        gab_tgs,
                        256,
                    );
                }
            }
        } else {
            self.dense(s, "k_gin", mt, a, inp, &s.mixed, &s.proj);
            if let Some(abm) = ab {
                if abm.gs == 128 || abm.is_bf16() {
                    self.a8_g128(
                        a,
                        abm,
                        (&s.mixed, 0),
                        d,
                        (&s.proj, 0),
                        gproj,
                        inp.n,
                        ctl,
                        mt,
                    );
                } else {
                    let gab_tgs = (2 * gvh) / 8;
                    for t in 0..mt as u64 {
                        self.run(
                            "k_gab",
                            &[
                                (a, abm.q),
                                (a, abm.sb),
                                (&s.mixed, 4 * d as u64 * t),
                                (&s.proj, 4 * (gproj as u64 * t + inp.n as u64)),
                            ],
                            gab_tgs,
                            256,
                        );
                    }
                }
            }
        }
    }

    /// Prefill QSA attention mixer: QKV projections, indexer, causal attention, and output projection.
    fn prefill_attn(&self, s: &Scr, ly: &Layer, pos: usize, mt: usize, pf_on: bool) {
        let Mix::Attn { out, ix, .. } = &ly.mix else {
            unreachable!("prefill_attn: not an attention layer")
        };
        let mcfg = crate::model_cfg::global_cfg();
        let (d, qout) = (mcfg.d, mcfg.qsa_out_dim());
        let a: &BufferRef = &ly.a;
        self.prefill_attn_proj(s, ly, pos, mt);
        let ixw = ix.as_ref().filter(|_| crate::qsa::qsa_on());
        if let Some(w) = ixw {
            self.prefill_ix(s, ly, w, pos, mt, pf_on);
        }
        // Causal attention: M2 FlashAttention-2 dense (`k_attn_pf_dense`) + GQA-grouped sparse (`k_attn_pf_qsa_g`)
        // when `pf_on && mt > 1`, else exact legacy per-token `k_attn_step_b` / `k_attn_step_qsa`.
        if pf_on && mt > 1 {
            self.prefill_attn_pf(s, ly, ixw.is_some(), pos, mt);
        } else {
            self.prefill_attn_legacy(s, ly, ixw.is_some(), pos, mt);
        }
        if let Some(sa) = ly.stq_attn {
            self.stq_dense(
                s,
                a,
                &sa.out,
                (&s.xo, 0),
                qout,
                true,
                (&s.stq_br, 0),
                d,
                0,
                mt,
            );
        } else {
            self.dense(s, "k_out6", mt, a, out, &s.xo, &s.part);
        }
    }

    /// Prefill QSA Q/K/V projections into `s.proj`.
    fn prefill_attn_proj(&self, s: &Scr, ly: &Layer, pos: usize, mt: usize) {
        let Mix::Attn { inp, .. } = &ly.mix else {
            unreachable!("prefill_attn_proj: not an attention layer")
        };
        let mcfg = crate::model_cfg::global_cfg();
        let (d, qastr, qq, qkv) = (mcfg.d, mcfg.qsa_astr(), mcfg.qsa_qrows(), mcfg.qsa_kvrows());
        let a: &BufferRef = &ly.a;
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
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

    /// Prefill QSA indexer: projection, then batched (`*_pf`) or per-token post-processing + key ring update.
    fn prefill_ix(&self, s: &Scr, ly: &Layer, w: &IxW, pos: usize, mt: usize, pf_on: bool) {
        let Mix::Attn { ik, ixr, .. } = &ly.mix else {
            unreachable!("prefill_ix: not an attention layer")
        };
        let mcfg = crate::model_cfg::global_cfg();
        let (d, ixd, ixq) = (mcfg.d, mcfg.idx_qk_out(), mcfg.idx_q_dim());
        let a: &BufferRef = &ly.a;
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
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
            self.run2(
                "k_ix_proj",
                &[(a, w.w), (a, w.s), (a, w.b), (&s.mixed, 0), (&s.ixo, 0)],
                ixd / 8,
                mt,
                256,
            );
        }
        if pf_on && mt > 1 {
            let b_start = pos / 4;
            let n_blocks = (pos + mt) / 4 - b_start;
            {
                let e = self.b("k_ix_post_pf");
                e.set_compute_pipeline_state(&self.k.ps["k_ix_post_pf"]);
                for (i, (b, o)) in [
                    (&*s.ixo, 0u64),
                    (a, w.qn),
                    (a, w.kn),
                    (&*s.iq, 0),
                    (ixr, 0),
                    (ik, 0),
                    ctl,
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                let cfg_ix = [mt as u32, b_start as u32, n_blocks as u32, 0u32];
                e.set_bytes(7, 16, cfg_ix.as_ptr() as *const _);
                e.dispatch_thread_groups(g1(mt + n_blocks), MTLSize::new(128, 1, 1));
            }
            {
                let e = self.b("k_ix_ring_pf");
                e.set_compute_pipeline_state(&self.k.ps["k_ix_ring_pf"]);
                for (i, (b, o)) in [(&*s.ixo, 0u64), (ixr, 0), ctl].iter().enumerate() {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                let mt_u32 = mt as u32;
                e.set_bytes(3, 4, &mt_u32 as *const u32 as *const _);
                e.dispatch_thread_groups(g1(1), MTLSize::new(128, 1, 1));
            }
        } else {
            for t in 0..mt {
                let tt = t as u32;
                let e = self.b("k_ix_post");
                e.set_compute_pipeline_state(&self.k.ps["k_ix_post"]);
                for (i, (b, o)) in [
                    (&*s.ixo, (4 * ixd * t) as u64),
                    (a, w.qn),
                    (a, w.kn),
                    (&*s.iq, (4 * ixq * t) as u64),
                    (ixr, 0),
                    (ik, 0),
                    ctl,
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                e.set_bytes(7, 4, &tt as *const u32 as *const _);
                e.dispatch_thread_groups(g1(1), MTLSize::new(128, 1, 1));
            }
        }
    }

    /// Batched causal attention (`pf_on && mt > 1`): KV put, then dense FlashAttention or sparse QSA sub-batches.
    fn prefill_attn_pf(&self, s: &Scr, ly: &Layer, has_ix: bool, pos: usize, mt: usize) {
        let Mix::Attn { qn, kn, kc, vc, .. } = &ly.mix else {
            unreachable!("prefill_attn_pf: not an attention layer")
        };
        let mcfg = crate::model_cfg::global_cfg();
        let (qqh, qkvh) = (mcfg.qsa_qh, mcfg.qsa_kvh);
        let a: &BufferRef = &ly.a;
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
        {
            let kvp = akn(ly.idx, "k_qsa_kvput_pf");
            let e = self.b(&kvp);
            e.set_compute_pipeline_state(&self.k.ps[&kvp]);
            e.set_buffer(0, Some(&s.proj), 0);
            e.set_buffer(2, Some(a), *kn);
            e.set_buffer(3, Some(kc), 0);
            e.set_buffer(4, Some(vc), 0);
            e.set_buffer(6, Some(ctl.0), ctl.1);
            let cfg_kv = [mt as u32, 0u32, 0u32, 0u32];
            e.set_bytes(7, 16, cfg_kv.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(qkvh as u64, mt as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        if !has_ix || !crate::qsa::sparse(pos + mt - 1) {
            // ADR-0003 Wave 6E-1 (ERALLM_METAL_WAVE6_QSA_MASKED=1): causal masked FA2 while pos + mt <= 8192.
            if self.w6e_attn(s, ly, pos, mt) {
                return;
            }
            let kd = akn(ly.idx, "k_attn_pf_dense");
            let e = self.b(&kd);
            e.set_compute_pipeline_state(&self.k.ps[&kd]);
            e.set_buffer(0, Some(&s.proj), 0);
            e.set_buffer(1, Some(a), *qn);
            e.set_buffer(3, Some(kc), 0);
            e.set_buffer(4, Some(vc), 0);
            e.set_buffer(5, Some(&s.xo), 0);
            e.set_buffer(6, Some(ctl.0), ctl.1);
            let cfg_d = [mt as u32, mt as u32, 0u32, 0u32];
            e.set_bytes(7, 16, cfg_d.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(mt.div_ceil(16) as u64, qqh as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        } else {
            self.prefill_attn_pf_qsa(s, ly, pos, mt);
        }
    }

    /// Sparse QSA batched attention in `QSA_PF_SUB`-row sub-batches: indexer score + top-k, then `k_attn_pf_qsa_g`
    /// (Wave 6E/6F masked: per-sub-batch qmask / skip, then one whole-chunk masked dispatch over the eligible prefix).
    fn prefill_attn_pf_qsa(&self, s: &Scr, ly: &Layer, pos: usize, mt: usize) {
        let Mix::Attn { ik, .. } = &ly.mix else {
            unreachable!("prefill_attn_pf_qsa: not an attention layer")
        };
        let ixq = crate::model_cfg::global_cfg().idx_q_dim();
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
        let rs = tmax() / 4;
        let ix_topk = crate::qsa::topk();
        let kqg = akn(ly.idx, "k_attn_pf_qsa_g");
        // ADR-0003 Wave 6F-1 / 6J-1: rows [0, n_elig) (pos + n_elig <= 8192) take the masked kernel; leading
        // 64-aligned 100%-dense prefix [0, n_dense) skips indexer/mask and dispatches directly with is_sparse = 0.
        let n_elig = if s.w6e.on {
            crate::qsa::wave6e::sparse_eligible_prefix(pos, mt)
        } else {
            0
        };
        let n_dense = if n_elig > 0 {
            crate::qsa::wave6e::dense_prefix_for(pos, n_elig, ix_topk)
        } else {
            0
        };
        // Wave 6L-1: fused exact dot(float4)+simd_sum score + radix topk->qmask + skip over [n_dense, n_elig).
        if n_elig > n_dense {
            let pipes = (
                self.k.ps.get(crate::qsa::wave6e::W6E_IX_SCORE_KERNEL),
                self.k.ps.get(crate::qsa::wave6e::W6E_IX_TOPK_MASK_KERNEL),
                self.k.ps.get(crate::qsa::wave6e::W6E_IX_SKIP_KERNEL),
            );
            crate::qsa::wave6e::encode_fused_ix(
                |n| self.b(n),
                pipes,
                &s.w6e,
                (&s.iq, ik, &s.isc, ctl),
                pos,
                (n_dense, n_elig),
            );
        }
        for sub_off in (0..mt).step_by(crate::prefill::QSA_PF_SUB) {
            if sub_off < n_elig {
                continue;
            }
            let sub_m = (mt - sub_off).min(crate::prefill::QSA_PF_SUB);
            let t0s = (0..sub_m).find(|&t| crate::qsa::sparse(pos + sub_off + t));
            if let Some(t0) = t0s {
                let cnt_max = (pos + sub_off + sub_m) / 4;
                {
                    let e = self.b("k_ix_score_pf");
                    e.set_compute_pipeline_state(&self.k.ps["k_ix_score_pf"]);
                    e.set_buffer(0, Some(&s.iq), (4 * ixq * sub_off) as u64);
                    e.set_buffer(1, Some(ik), 0);
                    e.set_buffer(2, Some(&s.isc), 0);
                    e.set_buffer(3, Some(ctl.0), ctl.1);
                    let cfg_s = [sub_off as u32, sub_m as u32, 0u32, 0u32];
                    e.set_bytes(4, 16, cfg_s.as_ptr() as *const _);
                    e.dispatch_thread_groups(
                        MTLSize::new(cnt_max.div_ceil(8) as u64, sub_m.div_ceil(8) as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                {
                    let use_k3 = crate::qsa::topk3_on();
                    let tkn = if use_k3 { "k_ix_topk3" } else { "k_ix_topk2_g" };
                    let e = self.b(tkn);
                    e.set_compute_pipeline_state(&self.k.ps[tkn]);
                    e.set_buffer(0, Some(&s.isc), (4 * t0 * rs) as u64);
                    e.set_buffer(1, Some(&s.isel), (4 * t0 * ix_topk) as u64);
                    e.set_buffer(2, Some(ctl.0), ctl.1);
                    let tt0 = (sub_off + t0) as u32;
                    let rs_u32 = rs as u32;
                    e.set_bytes(3, 4, &tt0 as *const u32 as *const _);
                    e.set_bytes(4, 4, &rs_u32 as *const u32 as *const _);
                    e.dispatch_thread_groups(
                        g1(sub_m - t0),
                        MTLSize::new(if use_k3 { 1024 } else { 256 }, 1, 1),
                    );
                }
            }
            // ADR-0003 Wave 3 (ERALLM_METAL_QSA_PF_UNION=1): sparse rows in 4-query tile unions, else the baseline
            if !self.w3_pf_attn(s, ly, pos, mt, (sub_off, sub_m, t0s), &kqg) {
                self.pf_qsa_g_rows(s, ly, pos, mt, (sub_off, sub_m), &kqg);
            }
        }
        // ADR-0003 Wave 6F-1 / 6J-1: when chunk spans both dense prefix [0, n_dense) and sparse suffix
        // [n_dense, n_elig), launch ONE reverse-scheduled mixed dispatch (zero drain between dense & sparse).
        if n_dense > 0 && n_elig > n_dense {
            self.w6e_attn_mixed(s, ly, pos, mt, (n_elig, n_dense));
        } else if n_dense > 0 {
            self.w6e_attn_dispatch(s, ly, pos, mt, (0, n_dense), false);
        } else if n_elig > 0 {
            self.w6e_attn_dispatch(s, ly, pos, mt, (0, n_elig), true);
        }
    }

    /// Wave 6J-1 single-dispatch mixed dense+sparse `k_attn_pf_qsa_masked_w6e` over `[0, rows)`.
    fn w6e_attn_mixed(&self, s: &Scr, ly: &Layer, pos: usize, mt: usize, split: (usize, usize)) {
        let ka = akn(ly.idx, crate::qsa::wave6e::W6E_ATTN_KERNEL);
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
        crate::qsa::wave6e::encode_mixed_attn(
            |n| self.b(n),
            (&ka, self.k.ps.get(&ka)),
            &s.w6e,
            (&s.proj, &s.xo, ctl),
            ly,
            pos,
            mt,
            split,
        );
    }

    /// `k_attn_pf_qsa_g` over the rows `[sub_off, sub_off + n)` of a QSA sub-batch (`rows = (sub_off, n)`; isel row
    /// `t_sub` belongs to sub-batch row `t_sub`), grid `(NQ / G_PF, n)` x 128 threads.
    pub(super) fn pf_qsa_g_rows(
        &self,
        s: &Scr,
        ly: &Layer,
        pos: usize,
        mt: usize,
        rows: (usize, usize),
        kqg: &str,
    ) {
        let Mix::Attn { qn, kc, vc, .. } = &ly.mix else {
            unreachable!("pf_qsa_g_rows: not an attention layer")
        };
        let mcfg = crate::model_cfg::global_cfg();
        let (qqh, qkvh) = (mcfg.qsa_qh, mcfg.qsa_kvh);
        let (sub_off, sub_m) = rows;
        let a: &BufferRef = &ly.a;
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
        let g_pf = crate::qsa::attn_pf_qsa_g_for(qqh, qkvh);
        let e = self.b(kqg);
        e.set_compute_pipeline_state(&self.k.ps[kqg]);
        e.set_buffer(0, Some(&s.proj), 0);
        e.set_buffer(1, Some(a), *qn);
        e.set_buffer(3, Some(kc), 0);
        e.set_buffer(4, Some(vc), 0);
        e.set_buffer(5, Some(&s.xo), 0);
        e.set_buffer(6, Some(ctl.0), ctl.1);
        let cfg_g = [sub_off as u32, mt as u32, sub_m as u32, 0u32];
        e.set_bytes(7, 16, cfg_g.as_ptr() as *const _);
        e.set_buffer(8, Some(&s.isel), 0);
        e.dispatch_thread_groups(
            MTLSize::new((qqh / g_pf) as u64, sub_m as u64, 1),
            MTLSize::new(128, 1, 1),
        );
    }

    /// Exact legacy per-token causal attention (`k_attn_step_b`, or `k_attn_step_qsa` with the indexer).
    fn prefill_attn_legacy(&self, s: &Scr, ly: &Layer, has_ix: bool, pos: usize, mt: usize) {
        let Mix::Attn {
            qn, kn, kc, vc, ik, ..
        } = &ly.mix
        else {
            unreachable!("prefill_attn_legacy: not an attention layer")
        };
        let mcfg = crate::model_cfg::global_cfg();
        let (qastr, qqh, ixq) = (mcfg.qsa_astr(), mcfg.qsa_qh, mcfg.idx_q_dim());
        let a: &BufferRef = &ly.a;
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
        if !has_ix {
            let kb = akn(ly.idx, "k_attn_step_b");
            for t in 0..mt {
                let e = self.b(&kb);
                e.set_compute_pipeline_state(&self.k.ps[&kb]);
                for (i, (b, o)) in [
                    (&*s.proj, (4 * qastr * t) as u64),
                    (a, *qn),
                    (a, *kn),
                    (kc, 0),
                    (vc, 0),
                    (&*s.xo, 0),
                    (&*s.ctl, (4 * CTLW * (pos + t)) as u64),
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
        } else {
            let kq = akn(ly.idx, "k_attn_step_qsa");
            for t in 0..mt {
                let p_abs = pos + t;
                let tt = t as u32;
                if crate::qsa::sparse(p_abs) {
                    let cnt = (p_abs + 1) / 4;
                    let e = self.b("k_ix_score");
                    e.set_compute_pipeline_state(&self.k.ps["k_ix_score"]);
                    for (i, (b, o)) in [(&*s.iq, (4 * ixq * t) as u64), (ik, 0), (&*s.isc, 0), ctl]
                        .iter()
                        .enumerate()
                    {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    e.set_bytes(4, 4, &tt as *const u32 as *const _);
                    e.dispatch_thread_groups(g1(cnt.div_ceil(8)), MTLSize::new(256, 1, 1));

                    let tkn = if crate::qsa::topk3_on() {
                        "k_ix_topk3"
                    } else if crate::qsa::topk2_on() {
                        "k_ix_topk2"
                    } else {
                        "k_ix_topk"
                    };
                    let e = self.b(tkn);
                    e.set_compute_pipeline_state(&self.k.ps[tkn]);
                    for (i, (b, o)) in [(&*s.isc, 0u64), (&*s.isel, 0), ctl].iter().enumerate() {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    e.set_bytes(3, 4, &tt as *const u32 as *const _);
                    let rs0 = 0u32;
                    e.set_bytes(4, 4, &rs0 as *const u32 as *const _);
                    e.dispatch_thread_groups(
                        g1(1),
                        MTLSize::new(if tkn == "k_ix_topk3" { 1024 } else { 256 }, 1, 1),
                    );
                }
                let e = self.b(&kq);
                e.set_compute_pipeline_state(&self.k.ps[&kq]);
                for (i, (b, o)) in [
                    (&*s.proj, (4 * qastr * t) as u64),
                    (a, *qn),
                    (a, *kn),
                    (kc, 0),
                    (vc, 0),
                    (&*s.xo, 0),
                    ctl,
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                let tb = [t as u32, mt as u32, tt, 0u32];
                e.set_bytes(7, 16, tb.as_ptr() as *const _);
                e.set_buffer(8, Some(&s.isel), 0);
                e.dispatch_thread_groups(g1(qqh), MTLSize::new(256, 1, 1));
            }
        }
    }
}
