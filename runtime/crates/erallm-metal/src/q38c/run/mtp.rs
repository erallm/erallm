use super::*;

impl Model {
    /// B2: MTP self-speculative greedy decode, GPU-driven (no host sync per step). Prompt token by token (M = 1 steps
    /// c = 0..p; the MTP layer fills its KV cache at every prompt position; the last one yields toks[p] and the first
    /// draft toks[p+1]), then `steps` verify steps c = p.. of M = 2 [toks[pos], toks[pos+1] = draft]: main greedy
    /// g0, g1 (lmh38), MTP drafts after both, k_accept advances ctl[c+1] / toks on the GPU. The host thread only does
    /// the n-gram gathers (positions pos, pos+1 of each step, read from ctl/toks in shared memory).
    /// Returns (tokens 0..=final verified position, tokens emitted per step, host time at which step c's inputs were ready).
    pub fn gen_mtp(
        &self,
        mt: &crate::mtp::Mtp,
        prompt: &[u32],
        steps: usize,
        chunk: usize,
    ) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        // Q38_MTP_M=3: chained verify (input token + 2 drafts: the MTP layer run again on its own hidden for the 2nd draft)
        let mm: usize = std::env::var("Q38_MTP_M")
            .map(|v| v.parse().unwrap())
            .unwrap_or(2);
        self.gen_mtp_x(mt, prompt, steps, chunk, 0, mm)
    }
    /// gen_mtp from a loaded state (skip = state length, see gen_x). The q38state has no MTP-layer KV: the MTP layer starts
    /// with zero K / V / indexer keys for positions < skip (drafts only; the verified output is exact regardless)
    pub fn gen_mtp_x(
        &self,
        mt: &crate::mtp::Mtp,
        prompt: &[u32],
        steps: usize,
        chunk: usize,
        skip: usize,
        mm: usize,
    ) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        self.gen_mtp_x_stream(mt, prompt, steps, chunk, skip, mm, None)
    }

    pub(super) fn gen_mtp_x_stream<'cb>(
        &self,
        mt: &crate::mtp::Mtp,
        prompt: &[u32],
        steps: usize,
        chunk: usize,
        skip: usize,
        mm: usize,
        mut stream_cb: Option<(&'cb mut (dyn FnMut(u32) -> bool + Send), usize)>,
    ) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        let mcfg = crate::model_cfg::global_cfg();
        let (d, v, h_tgs) = (mcfg.d, mcfg.vocab, mcfg.h_tgs256());
        crate::mtp::validate_token_ids(prompt, "gen_mtp_x prompt");
        let lmh = self
            .lmh
            .as_ref()
            .expect("gen_mtp: needs lmh38 (Q38_LMH != dense)");
        assert!(self.k.mega.is_none(), "gen_mtp: megakernel is M = 1 only");
        let p = prompt.len();
        let nc = p + steps;
        assert!(mm == 2 || (mm >= 3 && mm <= eng::MMAX));
        assert!(skip < p && p + mm * steps + 2 <= eng::tmax() && nc + 1 <= nslot());
        assert!(mm <= 3 || !crate::gdnw::adapt_on(), "gen_mtp M = 4 .. 6: no Q38_ADAPT (the M = 6 GDN conv window is not M = 1 / 3 compatible)");
        if skip == 0 {
            eng::reset(&self.s, &self.layers);
            eng::reset(&self.s, std::slice::from_ref(&mt.layer));
        } else {
            eng::zero_layers(std::slice::from_ref(&mt.layer));
            eng::ctl_identity_from(&self.s, skip);
        }
        put(&self.s.toks, 0, prompt);
        // positions past the prompt = 0: an earlier run's tokens there (e.g. mtpgen's plain greedy run) would be oracle drafts
        // for the M > 3 steps' undrafted slots (R51: inflated S1 tok/step)
        {
            let n = self.s.toks.length() as usize / 4;
            let q = self.s.toks.contents() as *mut u32;
            unsafe {
                std::ptr::write_bytes(q.add(prompt.len()), 0, n - prompt.len());
            }
        }
        let sh = MTLResourceOptions::StorageModeShared;
        let sp = self.dev.new_buffer(64, sh);
        let lg = self.dev.new_buffer(4 * (steps as u64 + 1), sh);
        self.s.set_ctl(p, p, true);
        // M = 4 .. 6 (Extend-Only MTP + PLD): ctl[c][3] = the step's M (k_acceptx carries it on; GDN mx / k_acceptx read it)
        {
            let q = self.s.ctl.contents() as *mut u32;
            for c in 0..nslot() {
                unsafe {
                    *q.add(c * eng::CTLW + 3) = if mm > 3 && c >= p { mm as u32 } else { 0 };
                }
            }
        }
        // PLD drafter (M > 3): 3-gram hash ring of the prompt (host, in order; k_pldx extends it on the GPU), cfg = (n_min, M,
        // dynamic ctl[3] (Q38_PLD_DYN, S2), match counter); hcur[65536] counts matched steps
        let pld = (mm > 3).then(|| {
            let ht = self.dev.new_buffer(4 * 65536 * 4, sh);
            let hc = self.dev.new_buffer(4 * (65540 + 4096), sh);
            let (h, q) = unsafe {
                (
                    std::slice::from_raw_parts_mut(ht.contents() as *mut u32, 65536 * 4),
                    std::slice::from_raw_parts_mut(hc.contents() as *mut u32, 65540 + 4096),
                )
            };
            h.fill(0);
            q.fill(0);
            let hash3 = |a: u32, b: u32, c: u32| {
                let mut x = a.wrapping_mul(2654435761);
                x ^= b.wrapping_mul(2246822519);
                x = (x ^ (x >> 13)).wrapping_mul(3266489917);
                x ^= c.wrapping_mul(668265263);
                ((x ^ (x >> 16)) & 65535) as usize
            };
            for i in 2..p {
                let b = hash3(prompt[i - 2], prompt[i - 1], prompt[i]);
                h[b * 4 + (q[b] & 3) as usize] = i as u32 + 1;
                q[b] = q[b].wrapping_add(1);
            }
            let nmin: u32 = std::env::var("Q38_PLD_NMIN")
                .map(|v| v.parse().unwrap())
                .unwrap_or(3);
            let dynm = (std::env::var("Q38_PLD_DYN")
                .map(|v| v != "0")
                .unwrap_or(false)
                || mtpdyn_on()) as u32;
            // Q38_PLD_CHAIN (default on): a step without a fresh match continues the previous copy (back distance hcur[65537])
            // while the newest verified token still equals its aligned source token; hcur[65538] counts those steps
            let chain = std::env::var("Q38_PLD_CHAIN")
                .map(|v| v != "0")
                .unwrap_or(true) as u32;
            let cfg = [nmin, mm as u32, dynm, 1u32 | chain << 1];
            (
                ht,
                hc,
                self.dev
                    .new_buffer_with_data(cfg.as_ptr() as *const _, 16, sh),
            )
        });
        // R51 S2 (Q38_PLD_DYN=1, M > 3): steps without a PLD match run at M = 3 cost: the token t >= 3 dispatches of MoE egu / edn,
        // QSA top-k / attention, PLE wave 2, MTP fce / fch and lm_head chunk 2 take their counts from k_mact (Q38_PLD_MASK=0: off)
        let dmask = mm > 3
            && (std::env::var("Q38_PLD_DYN")
                .map(|v| v != "0")
                .unwrap_or(false)
                || mtpdyn_on())
            && std::env::var("Q38_PLD_MASK")
                .map(|v| v != "0")
                .unwrap_or(true);
        // Q38_MTP_DYN=1 (M > 3): Dinkelbach next-step M (mtp.rs k_mtpdyn); Q38_DYN_C = C(1..6) ms (default since R71: R70 v3-57G kprof,
        // M = 6 build, masked w = 1..6 via Q38_KPROF_W + Q38_MASK_LO=1; R56 table was 16.15,20.79,24.41,28.42,30.83,33.53), Q38_DYN_Q (PLD token accept),
        // Q38_DYN_A (p calibration exponent), Q38_DYN_FIX=w (forced w: the masked cost table)
        let dynb = (mm > 3 && mtpdyn_on()).then(|| {
            let c: Vec<f32> = std::env::var("Q38_DYN_C").unwrap_or_else(|_| mcfg.default_dyn_c().into()).split(',').map(|x| x.parse().unwrap()).collect();
            assert_eq!(c.len(), 6, "Q38_DYN_C: 6 costs");
            let ev = |k: &str, d: f32| std::env::var(k).map(|v| v.parse().unwrap()).unwrap_or(d);
            let mut df = vec![0f32; 32];
            df[2] = ev("Q38_DYN_Q", 0.85); df[3] = ev("Q38_DYN_A", 1.0); df[4..10].copy_from_slice(&c);
            df[10] = f32::from_bits(std::env::var("Q38_DYN_FIX").map(|v| v.parse::<u32>().unwrap()).unwrap_or(0));
            // R70 Q38_DYN_CUMQ / VECQ / ALLOW_M1 (k_mtpdyn: MTP draft depth gates; w = 1 / 2 steps need eng::mask_lo() = 1)
            if let Some(q) = eng::dyn_cumq() {
                assert_eq!(eng::mask_lo(), 1, "Q38_DYN_CUMQ / VECQ need Q38_MASK_LO=1");
                df[11] = f32::from_bits(1); df[12] = f32::from_bits(eng::dyn_allow_m1() as u32);
                df[24..24 + q.len()].copy_from_slice(&q);
                println!("gen_mtp DYN: R70 cumulative gates q = {q:?}, allow_m1 {}, mask_lo {}, phat_dedup {}", eng::dyn_allow_m1(), eng::mask_lo(), eng::phat_dedup());
            }
            if eng::dyn_low() {
                assert_eq!(eng::mask_lo(), 1, "Q38_DYN_LOW needs Q38_MASK_LO=1");
                df[11] = f32::from_bits(2);
                println!("gen_mtp DYN: R70 Dinkelbach over w in [1, am], mask_lo {}, phat_dedup {}", eng::mask_lo(), eng::phat_dedup());
            }
            self.dev.new_buffer_with_data(df.as_ptr() as *const _, 128, sh)
        });
        // R72-3 Q38_DYN_EXACT=<w,..> (M > 3, DYN masking): before a decode step the host commits, waits for the previous step
        // and reads this step's w = ctl[3] (k_mtpdyn / k_pldx, shared memory); a listed w encodes embed + layers at M = w with
        // direct dispatches (GDN on the k_gdn_step_mx{M}dc deferred commit), the M-row head stays the masked M step (k_mact)
        let dexact: u32 = if dmask {
            std::env::var("Q38_DYN_EXACT")
                .map(|v| {
                    v.split(',')
                        .filter(|x| !x.trim().is_empty())
                        .map(|x| {
                            let w: usize = x.trim().parse().unwrap();
                            assert!(w >= 1 && w <= mm, "Q38_DYN_EXACT: w in 1..=M");
                            1u32 << w
                        })
                        .fold(0, |a, b| a | b)
                })
                .unwrap_or(0)
        } else {
            0
        };
        let (mut dx_n, mut dx_t) = ([0usize; 8], 0f64);
        let ev = self.dev.new_shared_event();
        let _evg = eng::EvGuard::new(&ev); // abort paths release its GPU waits
        ev.set_signaled_value(0);
        let t0 = Instant::now();
        let mut times = vec![0f64; nc + 1];
        let mut gts = vec![0f64; nc + 1];
        // PR-C: batch-prefill [skip .. p - 1) for both main + MTP layers in M <= Q38_PREFILL_M chunks.
        let loop_start = if self.can_batch_prefill() && p - skip > 1 {
            self.prefill_prompt_range(prompt, skip, p - 1, Some(mt));
            let t_pf = t0.elapsed().as_secs_f64();
            for ti in skip..p - 1 {
                times[ti] = t_pf;
            }
            p - 1
        } else {
            skip
        };
        let ngseq = std::env::var_os("Q38_NG_SEQ").is_some(); // A/B: per-position read-ahead (old)   // host n-gram gather time per step (Q38_MTP_TIME)
        let (toks_ptr, ctl_ptr) = (
            self.s.toks.contents() as usize,
            self.s.ctl.contents() as usize,
        );
        // Q38_ADAPT=1 (M = 3): per chunk M = 1 steps while the EMA of the M = 3 steps' kept tokens is below Q38_ADAPT_THR
        // (default 2.2 ~ the M = 3 / M = 1 step-cost ratio); every Q38_ADAPT_PROBE M = 1 chunks one M = 3 chunk re-measures
        let adapt = crate::gdnw::adapt_on() && mm == 3;
        let athr: f64 = std::env::var("Q38_ADAPT_THR")
            .map(|v| v.parse().unwrap())
            .unwrap_or(2.2);
        let aprobe: usize = std::env::var("Q38_ADAPT_PROBE")
            .map(|v| v.parse().unwrap())
            .unwrap_or(4);
        let aalpha: f64 = std::env::var("Q38_ADAPT_ALPHA")
            .map(|v| v.parse().unwrap())
            .unwrap_or(0.2);
        let modes: Vec<std::sync::atomic::AtomicU8> = (0..=nc)
            .map(|c| std::sync::atomic::AtomicU8::new(if c < p { 1 } else { mm as u8 }))
            .collect();
        let mut nm1 = 0usize;
        // R81 EOS stop (see gen_x): the reader scans only the verified tokens toks[..= ctl[c].pos] of each step's inputs
        // (eng::eos_scan_verified), so drafts never stop it and the cut index equals plain greedy's
        let eos_vec = eng::eos_ids();
        let eos: &[u32] = &eos_vec;
        let es = eng::EosStop::default();
        let mut c_last = nc; // the last step whose inputs were read (EOS stop: the step that saw the EOS)
        let streaming = stream_cb.is_some();
        std::thread::scope(|sc| {
            let evr: &SharedEventRef = &ev;
            let times = &mut times;
            let gts = &mut gts;
            let ng = &self.ng;
            let s = &self.s;
            let modes = &modes;
            let es = &es;
            let c_last = &mut c_last;
            let h = sc.spawn(move || {
                let hist = unsafe { std::slice::from_raw_parts(toks_ptr as *const u32, nslot() + 1) };
                let mut scanned = p;
                let mut emitted = 0usize;
                'step: for c in loop_start..=nc {
                    let j = (c - loop_start) as u64;
                    let tw = Instant::now();
                    while evr.signaled_value() < 2 * j + 1 {
                        if es.never(c) { break 'step }   // EOS stop: step c - 1 was never encoded
                        std::hint::spin_loop();
                        if tw.elapsed().as_secs_f64() > eng::ev_timeout() { let sv = evr.signaled_value(); evr.set_signaled_value(eng::EV_RELEASE); eprintln!("gen_mtp: GPU did not reach step {c} within {:.0} s (event {}), aborting", eng::ev_timeout(), sv); std::process::abort(); }
                    }
                    times[c] = t0.elapsed().as_secs_f64();
                    if !es.stopped() {
                        *c_last = c;
                        if c >= p {
                            let pos = unsafe { *(ctl_ptr as *const u32).add(c * eng::CTLW) } as usize;
                            if let Some((cb, max_emit)) = stream_cb.as_mut() {
                                // Emit each newly verified token immediately for true prefill TTFT and early-stop at `max_emit`.
                                while scanned <= pos && emitted < *max_emit {
                                    let tok = hist[scanned];
                                    scanned += 1;
                                    if !cb(tok) {
                                        es.raise();
                                        break;
                                    }
                                    emitted += 1;
                                    if emitted >= *max_emit {
                                        es.raise();
                                        break;
                                    }
                                }
                            } else if !eos.is_empty() {
                                if eng::eos_scan_verified(hist, &mut scanned, pos, eos).is_some() { es.raise(); }
                            }
                        }
                    }
                    if c == nc { break }
                    let tg = Instant::now();
                    if c < p {
                        if let Err(e) = crate::ple::validate_token(hist[c], v, "gen_mtp_x prompt") {
                            evr.set_signaled_value(eng::EV_RELEASE);
                            panic!("{e}");
                        }
                        eng::gather(ng, s, hist, c);
                    } else {
                        let pos = unsafe { *(ctl_ptr as *const u32).add(c * eng::CTLW) } as usize;
                        let mc = modes[c].load(std::sync::atomic::Ordering::Relaxed) as usize;
                        if pos + mc > hist.len() {
                            evr.set_signaled_value(eng::EV_RELEASE);
                            panic!("gen_mtp_x: ctl pos {pos} + mc {mc} exceeds toks buffer len {}", hist.len());
                        }
                        if let Err(e) = crate::ple::validate_tokens(&hist[pos..pos + mc], v, "gen_mtp_x step") {
                            evr.set_signaled_value(eng::EV_RELEASE);
                            panic!("{e}");
                        }
                        if ngseq { for j in 0..mc { eng::gather(ng, s, hist, pos + j); } } else { eng::gather_m(ng, s, hist, pos, mc); }
                    }
                    gts[c] = tg.elapsed().as_secs_f64();
                    evr.set_signaled_value(2 * j + 2);
                }
            });
            metal::objc::rc::autoreleasepool(|| {
                let (s, hd) = (&self.s, &self.hd);
                let mut sq = eng::CbSeq::new(&self.q, &ev);
                let mut c = loop_start;
                let (mut pbc, mut next_mode, mut ema, mut seen, mut m1run) =
                    (p, mm, 2.6f64, p, 0usize);
                let lgp = lg.contents() as *const u32;
                'enc: while c < nc {
                    if es.stopped() {
                        break;
                    }
                    let cur = next_mode;
                    if adapt && c >= p {
                        // keep <= 2 chunks in flight so the decision sees the kept-token counts of steps < c - chunk
                        let need = c.saturating_sub(chunk);
                        if need > p {
                            eng::host_wait(
                                &ev,
                                2 * (need - 1 - loop_start) as u64 + 3,
                                "gen_mtp adapt: GPU stalled",
                            );
                        }
                        for cc in seen..need.max(seen) {
                            if modes[cc].load(std::sync::atomic::Ordering::Relaxed) == 3 {
                                let a = unsafe { *lgp.add(cc - p) } as f64;
                                ema = aalpha * a + (1.0 - aalpha) * ema;
                            }
                        }
                        seen = need.max(seen);
                        next_mode = if cur == 1 {
                            m1run += 1;
                            if m1run >= aprobe {
                                m1run = 0;
                                3
                            } else {
                                1
                            }
                        } else if ema < athr {
                            1
                        } else {
                            3
                        };
                    }
                    let cend = c + chunk.min(nc - c);
                    if c == loop_start {
                        sq.cb().encode_signal_event(&ev, 1);
                    }
                    for _ in 0..chunk.min(nc - c) {
                        if es.stopped() {
                            sq.chunk_end();
                            break 'enc;
                        }
                        let jj = (c - loop_start) as u64;
                        let m = if c < p { 1 } else { cur };
                        modes[c].store(m as u8, std::sync::atomic::Ordering::Relaxed);
                        if c >= p && m == 1 {
                            nm1 += 1;
                        }
                        let nmode = if c + 1 < cend { cur } else { next_mode }; // the next step's M (its drafts are made here)
                        let st = eng::St { m, c };
                        let pb = if c < p { c } else { pbc }; // upper bound of the step's position (context check)
                        if c >= p {
                            pbc += m;
                        }
                        // R72-3 Q38_DYN_EXACT: this step's layers at M = w (st_l) when w is listed
                        let tdx = Instant::now();
                        let (wl, ex) = if dexact != 0 && c >= p && m > 3 {
                            sq.flush();
                            eng::host_wait(
                                &ev,
                                2 * jj + 1,
                                "gen_mtp Q38_DYN_EXACT: GPU did not finish the previous step",
                            );
                            let v =
                                unsafe { *(ctl_ptr as *const u32).add(c * eng::CTLW + 3) } as usize;
                            let w = if v == 0 { m } else { v.min(m) };
                            if dexact >> w & 1 != 0 {
                                dx_n[w] += 1;
                                (w, true)
                            } else {
                                (m, false)
                            }
                        } else {
                            (m, false)
                        };
                        let st_l = eng::St { m: wl, c };
                        let ms = {
                            let cb = sq.cb();
                            let e = eng::step_encoder(&cb);
                            let ms = {
                                let en = Enc::new(e, &self.k);
                                if dmask && c >= p && m > 3 {
                                    en.mact((&s.ctl, (4 * eng::CTLW * c) as u64));
                                }
                                let ms = en.mact_state();
                                if ex {
                                    en.mact_off();
                                    en.gdn_mx_set(m);
                                }
                                en.embed_st(s, hd, st_l);
                                en.step(s, &self.layers[0], st_l, pb);
                                if ex {
                                    ms
                                } else {
                                    en.mact_state()
                                }
                            };
                            e.end_encoding();
                            ms
                        };
                        sq.wait(2 * jj + 2);
                        if ex {
                            dx_t += tdx.elapsed().as_secs_f64();
                        }
                        let cb = sq.cb();
                        let e = eng::step_encoder(&cb);
                        let en = Enc::new(e, &self.k);
                        if ex {
                            en.gdn_mx_set(m);
                        } else {
                            en.mact_set(ms);
                        }
                        for ly in &self.layers[1..] {
                            en.step(s, ly, st_l, pb);
                        }
                        if ex {
                            en.gdn_mx_set(0);
                            en.mact_set(ms);
                        }
                        if c + 1 < p {
                            mt.encode_st(&en, s, hd, (&s.toks, 4 * (c as u64 + 1)), st, pb);
                        } else if c + 1 == p {
                            en.mixer(s, hd);
                            lmh.encode(e, &s.mixed, 0, &s.toks, 4 * p as u64);
                            mt.encode_st(&en, s, hd, (&s.toks, 4 * p as u64), st, pb);
                            mt.mixer(&en, s, 1);
                            lmh.encode_draft(e, &s.mixed, 0, &s.toks, 4 * (p as u64 + 1));
                            if mm >= 3 {
                                // 2nd draft: the MTP layer at position p on its own hidden (s.h row 0) and the 1st draft
                                mt.encode_st(
                                    &en,
                                    s,
                                    hd,
                                    (&s.toks, 4 * (p as u64 + 1)),
                                    eng::St { m: 1, c: p },
                                    pb + 1,
                                );
                                mt.mixer(&en, s, 1);
                                lmh.encode_draft(e, &s.mixed, 0, &s.toks, 4 * (p as u64 + 2));
                                if let Some((ht, hc, cf)) = &pld {
                                    let cp = (4 * eng::CTLW * p) as u64;
                                    en.run(
                                        "k_pldx",
                                        &[
                                            (&s.toks, 0),
                                            (&s.ctl, cp),
                                            (&s.ctl, cp),
                                            (ht, 0),
                                            (hc, 0),
                                            (cf, 0),
                                        ],
                                        1,
                                        256,
                                    );
                                }
                            }
                        } else if m == 1 {
                            // Q38_ADAPT M = 1 step: greedy token -> toks[pos + 1] (k_accept1), the MTP layer at pos (its KV), and
                            // when the next step is M = 3 its two chained drafts (as at the prompt end, positions from ctl)
                            en.mixer(s, hd);
                            lmh.encode(e, &s.mixed, 0, &sp, 0);
                            en.run(
                                "k_accept1",
                                &[
                                    (&s.ctl, (4 * eng::CTLW * c) as u64),
                                    (&s.toks, 0),
                                    (&sp, 0),
                                    (&lg, 4 * (c - p) as u64),
                                ],
                                1,
                                32,
                            );
                            mt.encode_st(&en, s, hd, (&sp, 0), st, pb);
                            if nmode == 3 && c + 1 < nc {
                                mt.mixer(&en, s, 1);
                                lmh.encode_draft(e, &s.mixed, 0, &sp, 4);
                                mt.encode_st(
                                    &en,
                                    s,
                                    hd,
                                    (&sp, 4),
                                    eng::St { m: 1, c: c + 1 },
                                    pb + 1,
                                );
                                mt.mixer(&en, s, 1);
                                lmh.encode_draft(e, &s.mixed, 0, &sp, 8);
                                en.run(
                                    "k_draft_m1",
                                    &[
                                        (&s.ctl, (4 * eng::CTLW * (c + 1)) as u64),
                                        (&s.toks, 0),
                                        (&sp, 0),
                                    ],
                                    1,
                                    32,
                                );
                            }
                        } else if mm > 3 {
                            // Extend-Only M = 4 .. 6: greedy g0 .. g_{M-1} (lm_head scan in chunks of <= MMAX_LM), MTP layer on the
                            // M rows, row A - 1 -> d1' (sp[MMAX]), k_acceptx, chained d2' (sp[MMAX + 1]) at the next step's block
                            en.mixer_m(s, hd, mm);
                            let xo: Vec<u64> = (0..mm).map(|t| (4 * d * t) as u64).collect();
                            let oo: Vec<u64> = (0..mm).map(|t| (4 * t) as u64).collect();
                            for c0 in (0..mm).step_by(crate::lmf1::mmax_lm()) {
                                let c1 = (c0 + crate::lmf1::mmax_lm()).min(mm);
                                let gf = |t: usize, x: usize| {
                                    if t == usize::MAX {
                                        if c0 == 0 && en.dual_on(mm) {
                                            en.gate_lo(x, 1)
                                        } else {
                                            None
                                        }
                                    } else {
                                        en.ia_gate(c0 + t, x, 1)
                                    }
                                };
                                lmh.encode_mg(
                                    e,
                                    &s.mixed,
                                    &xo[c0..c1],
                                    &sp,
                                    &oo[c0..c1],
                                    Some((&en.kern().ia, &gf)),
                                );
                            }
                            mt.encode_st(&en, s, hd, (&sp, 0), st, pb);
                            en.mact_off();
                            en.run(
                                "k_mtp_selx",
                                &[
                                    (&s.ctl, (4 * eng::CTLW * c) as u64),
                                    (&s.toks, 0),
                                    (&sp, 0),
                                    (&s.h, 0),
                                ],
                                h_tgs,
                                256,
                            );
                            mt.mixer(&en, s, 1);
                            lmh.encode_draft(e, &s.mixed, 0, &sp, 4 * eng::MMAX as u64);
                            if let Some(db) = &dynb {
                                lmh.encode_phat(e, db, 0);
                            }
                            en.run(
                                "k_acceptx",
                                &[
                                    (&s.ctl, (4 * eng::CTLW * c) as u64),
                                    (&s.toks, 0),
                                    (&sp, 0),
                                    (&lg, 4 * (c - p) as u64),
                                ],
                                1,
                                32,
                            );
                            mt.encode_st(
                                &en,
                                s,
                                hd,
                                (&sp, 4 * eng::MMAX as u64),
                                eng::St { m: 1, c: c + 1 },
                                pb + mm,
                            );
                            mt.mixer(&en, s, 1);
                            lmh.encode_draft(e, &s.mixed, 0, &sp, 4 * (eng::MMAX as u64 + 1));
                            if let Some(db) = &dynb {
                                lmh.encode_phat(e, db, 4);
                            }
                            en.run(
                                "k_draft2x",
                                &[
                                    (&s.ctl, (4 * eng::CTLW * (c + 1)) as u64),
                                    (&s.toks, 0),
                                    (&sp, 0),
                                ],
                                1,
                                32,
                            );
                            if let Some((ht, hc, cf)) = &pld {
                                en.run(
                                    "k_pldx",
                                    &[
                                        (&s.toks, 0),
                                        (&s.ctl, (4 * eng::CTLW * c) as u64),
                                        (&s.ctl, (4 * eng::CTLW * (c + 1)) as u64),
                                        (ht, 0),
                                        (hc, 0),
                                        (cf, 0),
                                    ],
                                    1,
                                    256,
                                );
                            }
                            if let Some(db) = &dynb {
                                en.run(
                                    "k_mtpdyn",
                                    &[(&s.ctl, (4 * eng::CTLW * (c + 1)) as u64), (db, 0)],
                                    1,
                                    32,
                                );
                            }
                        } else if mm == 3 {
                            en.mixer_m(s, hd, 3);
                            lmh.encode_m(
                                e,
                                &s.mixed,
                                &[0, 4 * d as u64, 8 * d as u64],
                                &sp,
                                &[0, 4, 8],
                            );
                            mt.encode_st(&en, s, hd, (&sp, 0), st, pb);
                            en.run(
                                "k_mtp_sel3",
                                &[
                                    (&s.ctl, (4 * eng::CTLW * c) as u64),
                                    (&s.toks, 0),
                                    (&sp, 0),
                                    (&s.h, 0),
                                ],
                                h_tgs,
                                256,
                            );
                            mt.mixer(&en, s, 1);
                            lmh.encode_draft(e, &s.mixed, 0, &sp, 12);
                            en.run(
                                "k_accept3",
                                &[
                                    (&s.ctl, (4 * eng::CTLW * c) as u64),
                                    (&s.toks, 0),
                                    (&sp, 0),
                                    (&lg, 4 * (c - p) as u64),
                                ],
                                1,
                                32,
                            );
                            // chained 2nd draft at the next step's position (its control block, written by k_accept3)
                            mt.encode_st(&en, s, hd, (&sp, 12), eng::St { m: 1, c: c + 1 }, pb + 3);
                            mt.mixer(&en, s, 1);
                            lmh.encode_draft(e, &s.mixed, 0, &sp, 16);
                            en.run(
                                "k_draft2",
                                &[
                                    (&s.ctl, (4 * eng::CTLW * (c + 1)) as u64),
                                    (&s.toks, 0),
                                    (&sp, 0),
                                ],
                                1,
                                32,
                            );
                        } else {
                            en.mixer_m(s, hd, 2);
                            lmh.encode_m(e, &s.mixed, &[0, 4 * d as u64], &sp, &[0, 4]);
                            mt.encode_st(&en, s, hd, (&sp, 0), st, pb);
                            en.run(
                                "k_mtp_sel",
                                &[
                                    (&s.ctl, (4 * eng::CTLW * c) as u64),
                                    (&s.toks, 0),
                                    (&sp, 0),
                                    (&s.h, 0),
                                ],
                                h_tgs,
                                256,
                            );
                            mt.mixer(&en, s, 1);
                            lmh.encode_draft(e, &s.mixed, 0, &sp, 8);
                            en.run(
                                "k_accept",
                                &[
                                    (&s.ctl, (4 * eng::CTLW * c) as u64),
                                    (&s.toks, 0),
                                    (&sp, 0),
                                    (&lg, 4 * (c - p) as u64),
                                ],
                                1,
                                32,
                            );
                        }
                        e.end_encoding();
                        cb.encode_signal_event(&ev, 2 * jj + 3);
                        // Commit the first token's step (c = p - 1) immediately in streaming mode so the GPU starts
                        // before CPU finishes encoding the rest of the 16-step chunk (true prefill TTFT).
                        if streaming && c + 1 == p {
                            sq.flush();
                        }
                        c += 1;
                    }
                    sq.chunk_end();
                }
                es.finish(c);
                let cbs = sq.finish();
                eng::cb_wait_all(&cbs);
            });
            h.join().unwrap();
        });
        if let Some((_, hc, _)) = &pld {
            let h = slice::<u32>(hc, 65540 + 4096);
            eprintln!("gen_mtp M={mm} PLD: {} of {steps} steps extended by a suffix match, {} by the copy chain", h[65536], h[65538]);
            if std::env::var_os("Q38_PLD_LOG").is_some() {
                // per k_pldx call (call 0 = prompt end): match / chain flag, next active M, position; with the step's kept count
                let n = (h[65539] as usize).min(4096);
                let em = slice::<u32>(&lg, steps); // call i set step i's M (call 0 at the prompt end)
                let v: Vec<String> = (0..n)
                    .map(|i| {
                        let x = h[65540 + i];
                        format!(
                            "{}{}{}",
                            if x & 1 != 0 {
                                "P"
                            } else if x & 2 != 0 {
                                "C"
                            } else {
                                "-"
                            },
                            (x >> 4) & 15,
                            if i < em.len() {
                                format!(":{}", em[i])
                            } else {
                                String::new()
                            }
                        )
                    })
                    .collect();
                eprintln!(
                    "PLD log (flag, step i's M : step i's kept): {}",
                    v.join(" ")
                );
            }
        }
        if let Some(db) = &dynb {
            let f = slice::<f32>(db, 32);
            let h = slice::<u32>(db, 32);
            let n: u32 = h[16..23].iter().sum();
            let aw = (0..7).map(|w| w as f64 * h[16 + w] as f64).sum::<f64>() / n.max(1) as f64;
            eprintln!("gen_mtp M={mm} DYN: w hist (0..6) {:?}, avg_w {aw:.2}, last p1 {:.3} p2 {:.3} (q {} a {}, C {:?})", &h[16..23], f[0], f[1], f[2], f[3], &f[4..10]);
        }
        if dexact != 0 {
            let n: usize = dx_n.iter().sum();
            eprintln!("gen_mtp M={mm} DYN_EXACT {:?}: exact-w steps by w (0..7) {:?}, host wait + commit of the first encoder {:.3} ms mean per exact step", std::env::var("Q38_DYN_EXACT").unwrap_or_default(), dx_n, dx_t * 1e3 / n.max(1) as f64);
        }
        if adapt {
            eprintln!("gen_mtp adapt: {nm1} of {steps} steps at M = 1 (thr {athr}, probe every {aprobe} chunks, alpha {aalpha}, chunk {chunk})");
        }
        // EOS stop: the useful steps are p .. ce - 1 (ce = the step whose inputs showed the EOS)
        let ce = if es.stopped() { c_last } else { nc };
        if std::env::var("Q38_MTP_TIME").is_ok() && ce > p + 4 {
            let d = (p + 2..ce).map(|c| times[c + 1] - times[c]).sum::<f64>() / (ce - p - 2) as f64;
            let g = (p + 2..ce).map(|c| gts[c]).collect::<Vec<_>>();
            let gm = g.iter().sum::<f64>() / g.len() as f64;
            let gx = g.iter().cloned().fold(0f64, f64::max);
            eprintln!("gen_mtp M={mm}: step wall {:.2} ms, host n-gram gather {:.2} ms mean ({:.2} max) per step ({mm} positions)", d * 1e3, gm * 1e3, gx * 1e3);
        }
        let fin = slice::<u32>(&self.s.ctl, (ce + 1) * eng::CTLW)[ce * eng::CTLW] as usize;
        let mut toks = slice(&self.s.toks, fin + 1);
        if let Some(e) = eng::first_eos(&toks, p, eos) {
            toks.truncate(e + 1);
        }
        times.truncate(ce + 1);
        (toks, slice(&lg, ce - p), times)
    }
}
