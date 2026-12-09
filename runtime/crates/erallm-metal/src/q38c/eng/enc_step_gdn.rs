use super::*;

impl<'a> Enc<'a> {
    pub(super) fn step_x_gdn(
        &self,
        s: &Scr,
        ly: &Layer,
        st: St,
        pos: usize,
        bx: Option<(&Bat, &[usize])>,
        bmx: Option<&BatM>,
    ) -> bool {
        let mcfg = crate::model_cfg::global_cfg();
        let d = mcfg.d;
        let (gproj, gch, gvd, gvh, gvd_h) = (
            mcfg.gdn_proj(),
            mcfg.gdn_ch(),
            mcfg.gdn_vd(),
            mcfg.gdn_vh,
            mcfg.gdn_vd_head,
        );
        let coff = (4 * CTLW * st.c) as u64;
        let mt = st.m;
        let ctl = (&*s.ctl, (4 * CTLW * st.c) as u64);
        let a: &BufferRef = &ly.a;
        match &ly.mix {
            Mix::Gdn {
                inp,
                ab,
                out,
                cw,
                al,
                dt,
                nw,
                sc,
                sc2,
                sf,
                cs,
                fb,
            } => {
                let p = st.c % 2;
                let gab_tgs = (2 * gvh) / 8;
                let gqkvz = gch + gvd;
                if let Some(sg) = ly.stq_gdn {
                    let abm = ab
                        .as_ref()
                        .expect("STQ GDN layer missing aff8 in_proj_{a,b}");
                    assert!(
                        abm.n == 2 * gvh && abm.k == d,
                        "STQ GDN in_proj_{{a,b}} shape mismatch: got {}x{}, expected {}x{d}",
                        abm.n,
                        abm.k,
                        2 * gvh
                    );
                    let ab_done = if s.w6h.is_some() && mt <= MMAX && bx.is_none() && bmx.is_none()
                    {
                        self.w6h_gdn_qkvz(s, a, &sg, Some(abm), ctl, self.ian.get() != 0, mt)
                    } else {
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
                        false
                    };
                    if ab_done {
                    } else if abm.gs == 128 {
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
                    } else if mt > 1 && !self.k.split_m {
                        self.par_next();
                        self.run(
                            &format!("k_gab_m{mt}"),
                            &[
                                (a, abm.q),
                                (a, abm.sb),
                                (&s.mixed, 0),
                                (&s.proj, (4 * gqkvz) as u64),
                            ],
                            gab_tgs,
                            256,
                        );
                    } else {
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
                    if let Some(ab) = ab {
                        if ab.gs == 128 {
                            self.a8_g128(
                                a,
                                ab,
                                (&s.mixed, 0),
                                d,
                                (&s.proj, 0),
                                gproj,
                                inp.n,
                                ctl,
                                mt,
                            );
                        } else if mt > 1 && !self.k.split_m {
                            self.par_next();
                            self.run(
                                &format!("k_gab_m{mt}"),
                                &[
                                    (a, ab.q),
                                    (a, ab.sb),
                                    (&s.mixed, 0),
                                    (&s.proj, 4 * inp.n as u64),
                                ],
                                gab_tgs,
                                256,
                            );
                        } else {
                            for t in 0..mt as u64 {
                                self.run(
                                    "k_gab",
                                    &[
                                        (a, ab.q),
                                        (a, ab.sb),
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
                let gb: [(&BufferRef, u64); 12] = [
                    (&s.proj, 0),
                    (a, *cw),
                    (a, *al),
                    (a, *dt),
                    (&cs[2 * (1 - p)], 0),
                    (&cs[2 * (1 - p) + 1], 0),
                    (&cs[2 * p], 0),
                    (&cs[2 * p + 1], 0),
                    (sc, 0),
                    (sf, 0),
                    (&s.y, 0),
                    ctl,
                ];
                if let Some(bm) = bmx {
                    // bmtp: per request the single-stream M = 2 verify step on its own S checkpoint / final and conv windows
                    let (v, _, r2) = self.k.gdn.as_ref().expect("bmtp: Q38_GDN f32r4 | f32r8");
                    if bmk_on() {
                        // Q38_BMK: k_gdn_step_m2bz (grid z = request, its state from bm.tab), = the per-request dispatches bit for bit
                        assert!(v == "fp32", "Q38_BMK: fp32 GDN state");
                        let kn = format!("k_gdn_step_m2bz_fp32_r{r2}");
                        let e = self.b(&kn);
                        e.set_compute_pipeline_state(&self.k.ps[&kn]);
                        for (i, (b, o)) in [
                            (&*s.proj, 0u64),
                            (a, *cw),
                            (a, *al),
                            (a, *dt),
                            (&bm.tab, (1024 * ly.idx) as u64),
                        ]
                        .iter()
                        .enumerate()
                        {
                            e.set_buffer(i as u64, Some(b), *o);
                        }
                        e.set_buffer(10, Some(&s.y), 0);
                        let ls = [ly.idx as u32, pos as u32, p as u32, st.c as u32];
                        e.set_bytes(12, 16, ls.as_ptr() as *const _);
                        let res: Vec<&ResourceRef> = bm
                            .req
                            .iter()
                            .flat_map(|q| match &q.lay[ly.idx] {
                                RSm::Gdn { sc, sf, cs } => [
                                    sc as &ResourceRef,
                                    sf,
                                    &cs[0],
                                    &cs[1],
                                    &cs[2],
                                    &cs[3],
                                    &q.ctl,
                                ],
                                _ => panic!("bmtp: layer {} state kind", ly.idx),
                            })
                            .collect();
                        e.use_resources(&res, MTLResourceUsage::Read | MTLResourceUsage::Write);
                        e.dispatch_thread_groups(
                            MTLSize::new((gvh * gvd_h / (4 * r2)) as u64, 1, bm.b as u64),
                            MTLSize::new(128, 1, 1),
                        );
                    } else {
                        let kn = format!("k_gdn_step_m2_{v}_r{r2}");
                        for (r, q) in bm.req.iter().enumerate() {
                            let RSm::Gdn {
                                sc: qsc,
                                sf: qsf,
                                cs: qcs,
                            } = &q.lay[ly.idx]
                            else {
                                panic!("bmtp: layer {} state kind", ly.idx)
                            };
                            let o = r * bm.m;
                            let gb: [(&BufferRef, u64); 12] = [
                                (&s.proj, (4 * gproj * o) as u64),
                                (a, *cw),
                                (a, *al),
                                (a, *dt),
                                (&qcs[2 * (1 - p)], 0),
                                (&qcs[2 * (1 - p) + 1], 0),
                                (&qcs[2 * p], 0),
                                (&qcs[2 * p + 1], 0),
                                (qsc, 0),
                                (qsf, 0),
                                (&s.y, (4 * gvd * o) as u64),
                                (&q.ctl, coff),
                            ];
                            if r > 0 {
                                self.par_next();
                            }
                            let e = self.b(&kn);
                            e.set_compute_pipeline_state(&self.k.ps[&kn]);
                            for (i, (b, o)) in gb.iter().enumerate() {
                                e.set_buffer(i as u64, Some(b), *o);
                            }
                            let ls = [ly.idx as u32, pos as u32];
                            e.set_bytes(12, 8, ls.as_ptr() as *const _);
                            e.dispatch_thread_groups(
                                g1(gvh * gvd_h / (4 * r2)),
                                MTLSize::new(128, 1, 1),
                            );
                        }
                    }
                } else if let Some((bt, ps)) = bx {
                    // per request: the M = 1 step (acc = 1: S_fin / cs_fin in place) on its own state, token t's proj / y rows
                    let (v, r1, _) = self.k.gdn.as_ref().expect("bgen: Q38_GDN f32r4 | f32r8");
                    assert!(v == "fp32", "bgen: fp32 GDN state");
                    let g = bt.gdn[ly.idx].as_ref().expect("bgen: GDN pool");
                    let q = bt.step.get() % 2;
                    let (ci, co) = (&g.cs[q], &g.cs[1 - q]);
                    if mcfg.is_125b_legacy() && bgdn_on() {
                        // Q38_BGDN: Radar R34 k_gdn_step_b8_fp32_r4, grid z = request (slot_ids identity), one dispatch for the B tokens
                        let kn = "k_gdn_step_b8_fp32_r4";
                        let e = self.b(kn);
                        e.set_compute_pipeline_state(&self.k.ps[kn]);
                        for (i, (b, o)) in [
                            (&*s.proj, 0),
                            (a, *cw),
                            (a, *al),
                            (a, *dt),
                            (ci, 0),
                            (co, 0),
                            (&g.s, 0),
                            (&*s.y, 0),
                            (&bt.slots, 0),
                        ]
                        .iter()
                        .enumerate()
                        {
                            e.set_buffer(i as u64, Some(b), *o);
                        }
                        let pr = [mt as u32, ly.idx as u32, 0, 0];
                        e.set_bytes(9, 16, pr.as_ptr() as *const _);
                        e.dispatch_thread_groups(
                            MTLSize::new(384, 1, mt as u64),
                            MTLSize::new(128, 1, 1),
                        );
                    } else {
                        let kn = format!("k_gdn_step_{v}_r{r1}");
                        let (gs_b, gcs_b) = (gs_bytes(), gcs_bytes());
                        for (t, &pt) in ps.iter().enumerate() {
                            let (so, co_) = ((t * gs_b) as u64, (t * gcs_b) as u64);
                            let gb: [(&BufferRef, u64); 12] = [
                                (&s.proj, (4 * gproj * t) as u64),
                                (a, *cw),
                                (a, *al),
                                (a, *dt),
                                (ci, co_),
                                (ci, co_),
                                (co, co_),
                                (co, co_),
                                (&g.s, so),
                                (&g.s, so),
                                (&s.y, (4 * gvd * t) as u64),
                                (&s.ctl, (4 * CTLW * pt) as u64),
                            ];
                            if t > 0 {
                                self.par_next();
                            }
                            let e = self.b(&kn);
                            e.set_compute_pipeline_state(&self.k.ps[&kn]);
                            for (i, (b, o)) in gb.iter().enumerate() {
                                e.set_buffer(i as u64, Some(b), *o);
                            }
                            let ls = [ly.idx as u32, pt as u32];
                            e.set_bytes(12, 8, ls.as_ptr() as *const _);
                            e.dispatch_thread_groups(
                                g1(gvh * gvd_h / (4 * r1)),
                                MTLSize::new(128, 1, 1),
                            );
                        }
                    }
                } else if let Some((v, r1, r2)) = &self.k.gdn {
                    // layer_step = (layer, position): the Weyl dither phase (unused by fp32)
                    let mt = if self.gmx.get() > mt {
                        self.gmx.get()
                    } else {
                        mt
                    }; // R72-3 Q38_DYN_EXACT
                    let m1dc =
                        mt == 1 && v == "fp32" && crate::gdnw::dc_on() && crate::gdnw::adapt_on(); // Q38_ADAPT: M = 1 steps may follow M = 3 steps
                    let (kn, rpw) = match mt {
                        1 if m1dc => (format!("k_gdn_step_m1dc_fp32_r{r1}"), *r1),
                        1 => (format!("k_gdn_step_{v}_r{r1}"), *r1),
                        2 => (format!("k_gdn_step_m2_{v}_r{r2}"), *r2),
                        4..=MMAX => {
                            assert!(
                                v == "fp32" && crate::gdnw::dc_on(),
                                "GDN M = 4 .. 6: fp32 + Q38_GDN_DC"
                            );
                            (
                                format!("k_gdn_step_mx{}dc_fp32_r{r2}", crate::gdnw::mx_mc(mt)),
                                *r2,
                            )
                        }
                        _ => {
                            assert!(mt == 3 && v == "fp32", "GDN M = 3: fp32 state only");
                            (
                                format!(
                                    "k_gdn_step_m3{}_fp32_r{r2}",
                                    if crate::gdnw::dc_on() { "dc" } else { "" }
                                ),
                                *r2,
                            )
                        }
                    };
                    let e = self.b(&kn);
                    e.set_compute_pipeline_state(&self.k.ps[&kn]);
                    for (i, (b, o)) in gb.iter().enumerate() {
                        e.set_buffer(i as u64, Some(b), *o);
                    }
                    let ls = [ly.idx as u32, pos as u32];
                    e.set_bytes(12, 8, ls.as_ptr() as *const _);
                    if m1dc {
                        e.set_buffer(13, Some(&fb[1 - p]), 0);
                        e.set_buffer(14, Some(&cs[4 + (1 - p)]), 0);
                    }
                    if mt >= 3 {
                        e.set_buffer(
                            13,
                            Some(if crate::gdnw::dc_on() {
                                &fb[1 - p]
                            } else {
                                sc2
                            }),
                            0,
                        );
                        e.set_buffer(14, Some(&cs[4 + (1 - p)]), 0);
                        e.set_buffer(15, Some(&cs[4 + p]), 0);
                        e.set_buffer(16, Some(&fb[p]), 0);
                    }
                    e.dispatch_thread_groups(g1(gvh * gvd_h / (4 * rpw)), MTLSize::new(128, 1, 1));
                } else {
                    self.run(&mname("k_gdn_step", mt), &gb, gvh * (gvd_h / 4), 128);
                }
                self.run2(
                    "k_gdn_norm",
                    &[(&s.y, 0), (&s.proj, 0), (a, *nw), (&s.xo, 0)],
                    gvh,
                    mt,
                    128,
                );
                if let Some(sg) = ly.stq_gdn {
                    if s.w6h.is_some()
                        && mt <= MMAX
                        && bx.is_none()
                        && bmx.is_none()
                        && self.w6h_mix_out_hc_write(
                            s,
                            a,
                            &sg.out,
                            gvd,
                            ctl,
                            self.ian.get() != 0,
                            mt,
                        )
                    {
                        return true;
                    }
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
                false
            }
            Mix::Attn { .. } => unreachable!(),
        }
    }
}
