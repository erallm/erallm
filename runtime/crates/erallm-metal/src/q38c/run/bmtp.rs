use super::*;

impl Model {
    /// q38c bmtp (batched MTP Phase 1): B requests (equal prompt length p) each prefilled by gen_mtp's prompt steps and copied
    /// into its BatM slot, then `steps` lockstep batched verify steps c = p.. of M = 2 tokens per request: stateless
    /// dispatches once for the B x 2 rows, stateful ones per request with the single-stream M = 2 kernels on its own state,
    /// k_accept per request on its own ctl / toks (GPU-driven, zero host sync: the host thread only gathers the n-gram
    /// rows of every request's two positions). Returns (per request tokens 0..=final verified position, kept tokens per
    /// step, host time at which step j's inputs were ready)
    pub fn bmtp(
        &self,
        mt: &crate::mtp::Mtp,
        bm: &eng::BatM,
        prompts: &[Vec<u32>],
        steps: usize,
        chunk: usize,
    ) -> (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<f64>) {
        let mcfg = crate::model_cfg::global_cfg();
        let (d, h_dim, v, h_tgs) = (mcfg.d, mcfg.h(), mcfg.vocab, mcfg.h_tgs256());
        let lmh = self
            .lmh
            .as_ref()
            .expect("bmtp: needs lmh38 (Q38_LMH != dense)");
        let (b, m) = (bm.b, bm.m);
        assert_eq!(prompts.len(), b);
        let p = prompts[0].len();
        assert!(
            prompts.iter().all(|q| q.len() == p),
            "bmtp: equal prompt lengths (lockstep conv-window parity)"
        );
        assert!(p + m * steps + 2 <= eng::tmax() && p + m * steps + 2 < nslot());
        let lays: Vec<&eng::Layer> = self
            .layers
            .iter()
            .chain(std::iter::once(&mt.layer))
            .collect();
        for (r, q) in prompts.iter().enumerate() {
            let _ = self.gen_mtp_x(mt, q, 0, chunk, 0, 2);
            bm.load(r, &self.s, &lays);
        }
        let n = b * m;
        let ev = self.dev.new_shared_event();
        let _evg = eng::EvGuard::new(&ev); // abort paths release its GPU waits
        ev.set_signaled_value(0);
        let t0 = Instant::now();
        let mut times = vec![0f64; steps + 1];
        let ptrs: Vec<(usize, usize, usize)> = bm
            .req
            .iter()
            .map(|q| {
                (
                    q.toks.contents() as usize,
                    q.ctl.contents() as usize,
                    q.stage.contents() as usize,
                )
            })
            .collect();
        std::thread::scope(|sc| {
            let evr: &SharedEventRef = &ev;
            let times = &mut times;
            let ng = &self.ng;
            let ptrs = &ptrs;
            let h = sc.spawn(move || {
                for j in 0..=steps {
                    let tw = Instant::now();
                    while evr.signaled_value() < 2 * j as u64 + 1 {
                        std::hint::spin_loop();
                        if tw.elapsed().as_secs_f64() > eng::ev_timeout() { let sv = evr.signaled_value(); evr.set_signaled_value(eng::EV_RELEASE); eprintln!("bmtp: GPU did not reach step {j} within {:.0} s (event {}), aborting", eng::ev_timeout(), sv); std::process::abort(); }
                    }
                    times[j] = t0.elapsed().as_secs_f64();
                    if j == steps { break }
                    let c = p + j;
                    for r in 0..b {
                        let (tp, cp, _) = ptrs[r];
                        let hist = unsafe { std::slice::from_raw_parts(tp as *const u32, nslot() + 1) };
                        let pos = unsafe { *(cp as *const u32).add(c * eng::CTLW) } as usize;
                        if pos + m > hist.len() {
                            evr.set_signaled_value(eng::EV_RELEASE);
                            panic!("bmtp: req {r} ctl pos {pos} + m {m} exceeds toks buffer len {}", hist.len());
                        }
                        if let Err(e) = crate::ple::validate_tokens(&hist[pos..pos + m], v, "bmtp step") {
                            evr.set_signaled_value(eng::EV_RELEASE);
                            panic!("{e}");
                        }
                        eng::gather_m_into(ng, &bm.req[r].stage, hist, pos, m);
                    }
                    evr.set_signaled_value(2 * j as u64 + 2);
                }
            });
            metal::objc::rc::autoreleasepool(|| {
                let (s, hd) = (&self.s, &self.hd);
                let mut sq = eng::CbSeq::new(&self.q, &ev);
                let mut j = 0;
                let xo: Vec<u64> = (0..n).map(|t| (4 * d * t) as u64).collect();
                let oo: Vec<u64> = (0..n)
                    .map(|t| bm.sp_off(t / m) + 4 * (t % m) as u64)
                    .collect();
                let xs: Vec<u64> = (0..b).map(|r| (4 * d * r * m) as u64).collect();
                let os: Vec<u64> = (0..b).map(|r| bm.sp_off(r) + 4 * m as u64).collect();
                while j < steps {
                    if j == 0 {
                        sq.cb().encode_signal_event(&ev, 1);
                    }
                    for _ in 0..chunk.min(steps - j) {
                        let c = p + j;
                        let pb = p + m * j; // upper bound of every request's position at step j
                        {
                            let cb = sq.cb();
                            let e = eng::step_encoder(&cb);
                            {
                                let en = Enc::new(e, &self.k);
                                en.embed_m(s, hd, bm, c);
                                en.step_m(s, &self.layers[0], bm, c, pb);
                            }
                            e.end_encoding();
                        }
                        sq.wait(2 * j as u64 + 2);
                        let cb = sq.cb();
                        let e = eng::step_encoder(&cb);
                        {
                            let en = Enc::new(e, &self.k);
                            for ly in &self.layers[1..] {
                                en.step_m(s, ly, bm, c, pb);
                            }
                            // main greedy g_j of every request's M rows -> sp_r[j]
                            en.mixer_m(s, hd, n);
                            for c0 in (0..n).step_by(crate::lmf1::mmax_lm()) {
                                let c1 = (c0 + crate::lmf1::mmax_lm()).min(n);
                                lmh.encode_m(e, &s.mixed, &xo[c0..c1], &bm.sp, &oo[c0..c1]);
                            }
                            // MTP drafts after both tokens (rows (h_pos, g0), (h_pos+1, g1)), the accepted row -> row r M, next draft -> sp_r[M]
                            mt.encode_bm(&en, s, hd, bm, c, pb);
                            for (r, q) in bm.req.iter().enumerate() {
                                if r > 0 {
                                    en.par_next();
                                }
                                en.run(
                                    "k_mtp_sel",
                                    &[
                                        (&q.ctl, (4 * eng::CTLW * c) as u64),
                                        (&q.toks, 0),
                                        (&bm.sp, bm.sp_off(r)),
                                        (&s.h, (4 * h_dim * r * m) as u64),
                                    ],
                                    h_tgs,
                                    256,
                                );
                            }
                            mt.mixer(&en, s, n);
                            for c0 in (0..b).step_by(crate::lmf1::mmax_lm()) {
                                let c1 = (c0 + crate::lmf1::mmax_lm()).min(b);
                                lmh.encode_m(e, &s.mixed, &xs[c0..c1], &bm.sp, &os[c0..c1]);
                            }
                            for (r, q) in bm.req.iter().enumerate() {
                                if r > 0 {
                                    en.par_next();
                                }
                                en.run(
                                    "k_accept",
                                    &[
                                        (&q.ctl, (4 * eng::CTLW * c) as u64),
                                        (&q.toks, 0),
                                        (&bm.sp, bm.sp_off(r)),
                                        (&q.lg, 4 * j as u64),
                                    ],
                                    1,
                                    32,
                                );
                            }
                        }
                        e.end_encoding();
                        cb.encode_signal_event(&ev, 2 * j as u64 + 3);
                        j += 1;
                    }
                    sq.chunk_end();
                }
                let cbs = sq.finish();
                eng::cb_wait_all(&cbs);
            });
            h.join().unwrap();
        });
        let toks: Vec<Vec<u32>> = (0..b)
            .map(|r| {
                let fin = slice::<u32>(&bm.req[r].ctl, (p + steps + 1) * eng::CTLW)
                    [(p + steps) * eng::CTLW] as usize;
                bm.toks_of(r, fin + 1)
            })
            .collect();
        let kept: Vec<Vec<u32>> = (0..b).map(|r| slice::<u32>(&bm.req[r].lg, steps)).collect();
        (toks, kept, times)
    }
}
