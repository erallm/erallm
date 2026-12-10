use super::*;

impl Model {
    /// Whether batched `M <= 32` prompt prefill is active for this model.
    pub fn can_batch_prefill(&self) -> bool {
        crate::prefill::prefill_m() > 1
            && self.k.mega.is_none()
            && self.layers.iter().all(|l| {
                l.stq_pe.is_some()
                    && (l.stq_gdn.is_some() || l.stq_attn.is_some())
                    && l.rtr.as_ref().is_some_and(|r| r.bits == 16)
            })
    }

    /// Prefill prompt tokens `prompt[start..end]` in `M <= Q38_PREFILL_M` chunks (bit/numerical parity with `M = 1`).
    /// Assumes `s.toks` already holds `prompt[0..]` and `s.ctl` holds identity blocks for `start..end`.
    /// When `mt` is `Some`, also populates the MTP layer KV/QSA caches (`end < prompt.len()` required).
    /// When `mt` is `None`, copies the final chunk's last `s.h` row into row 0 so `mixer`/`logits` can read row 0 directly.
    pub(crate) fn prefill_prompt_range(
        &self,
        prompt: &[u32],
        start: usize,
        end: usize,
        mt: Option<&crate::mtp::Mtp>,
    ) {
        if start >= end {
            return;
        }
        if mt.is_some() {
            assert!(
                end < prompt.len(),
                "prefill_prompt_range: MTP prefill requires end < prompt.len()"
            );
        }
        let chunk_m = crate::prefill::prefill_m();
        let (chunks, sched, gdn_sync) = self.s.plan_prefill(start, end, chunk_m);
        let mut last_mc = 1usize;
        for (&(pos, mc), &(in_cs, out_cs)) in chunks.iter().zip(&sched) {
            last_mc = mc;
            eng::gather_m(&self.ng, &self.s, prompt, pos, mc);
            metal::objc::rc::autoreleasepool(|| {
                let cb = self.q.new_command_buffer();
                let en = Enc::new_cb(cb, &self.k);
                en.embed_st(&self.s, &self.hd, eng::St { m: mc, c: pos });
                for ly in &self.layers {
                    en.prefill_layer(&self.s, ly, pos, mc, in_cs, out_cs);
                }
                if let Some(m) = mt {
                    m.encode_prefill(
                        &en,
                        &self.s,
                        &self.hd,
                        (&self.s.toks, 4 * (pos as u64 + 1)),
                        pos,
                        mc,
                    );
                }
                en.finish();
                cb.commit();
                eng::cb_wait(cb);
            });
        }
        let need_copy_h = mt.is_none() && last_mc > 1;
        if gdn_sync.is_some() || need_copy_h {
            metal::objc::rc::autoreleasepool(|| {
                let cb = self.q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                let en = Enc::new(e, &self.k);
                if let Some((src_cs, dst_cs)) = gdn_sync {
                    for ly in &self.layers {
                        en.sync_gdn_conv(ly, src_cs, dst_cs);
                    }
                }
                if need_copy_h {
                    en.copy_h_row_to_0(&self.s, last_mc - 1);
                }
                e.end_encoding();
                cb.commit();
                eng::cb_wait(cb);
            });
        }
    }

    /// Prefill a full prompt into KV, GDN (`sf` + exact parity `cs`), PLE ring, and QSA indexer caches,
    /// leaving `s.h` row 0 equal to the final pre-mixer hidden state of `prompt[prompt.len() - 1]`.
    /// Uses `M <= Q38_PREFILL_M` batched chunks when active (`Q38_PREFILL_M=1` exact `M = 1` fallback).
    pub fn prefill_prompt(&self, prompt: &[u32]) {
        assert!(
            !prompt.is_empty(),
            "prefill_prompt: prompt must be non-empty"
        );
        let v = crate::model_cfg::global_cfg().vocab;
        crate::ple::validate_tokens(prompt, v, "prefill_prompt").unwrap_or_else(|e| panic!("{e}"));
        let p = prompt.len();
        assert!(
            p < nslot() && p <= eng::tmax(),
            "prefill_prompt: len {p} exceeds nslot/tmax"
        );
        eng::reset(&self.s, &self.layers);
        put(&self.s.toks, 0, prompt);
        if self.can_batch_prefill() && p > 1 {
            self.prefill_prompt_range(prompt, 0, p, None);
        } else {
            for i in 0..p {
                eng::gather(&self.ng, &self.s, prompt, i);
                metal::objc::rc::autoreleasepool(|| {
                    let cb = self.q.new_command_buffer();
                    let e = cb.new_compute_command_encoder();
                    self.enc_a(e, i);
                    self.enc_b(e, i, false, false);
                    e.end_encoding();
                    cb.commit();
                    eng::cb_wait(cb);
                });
            }
        }
    }

    /// Streaming generation helper for `q38c serve` (uses `prefill_prompt`, greedy or temperature sampling, optional MTP).
    /// Calls `on_token(tok)` for each generated token; stops early when `on_token` returns `false`, a stop ID hits, or `max_tokens` is reached.
    /// Returns `(generated_tokens, hit_stop_id)`.
    pub fn generate_stream<F>(
        &self,
        mt: Option<&crate::mtp::Mtp>,
        prompt: &[u32],
        max_tokens: usize,
        temperature: f32,
        stop_ids: &[u32],
        mut on_token: F,
    ) -> Result<(Vec<u32>, bool), String>
    where
        F: FnMut(u32) -> bool + Send,
    {
        if prompt.is_empty() {
            return Err("prompt must contain at least one token".into());
        }
        let mcfg = crate::model_cfg::global_cfg();
        let v = mcfg.vocab;
        crate::ple::validate_tokens(prompt, v, "generate_stream prompt")?;
        if max_tokens == 0 {
            return Ok((Vec::new(), false));
        }
        let p = prompt.len();
        if p + max_tokens + 2 > nslot() || p + max_tokens + 2 > eng::tmax() {
            return Err(format!(
                "prompt ({p}) + max_tokens ({max_tokens}) exceeds engine context limit (tmax={}, nslot={})",
                eng::tmax(),
                nslot()
            ));
        }
        // Greedy MTP fast path when `--mtp` is enabled, temperature == 0, and `p + mm * max_tokens + 2 <= tmax`.
        if let Some(m) = mt {
            // M >= 3 GDN steps need the fp32 state kernels (eng.rs k_gdn_step_m3* / mx*: asserted there).
            let m3_ok = self.k.gdn.as_ref().is_some_and(|g| g.0 == "fp32");
            let fits = |mm: usize| {
                (mm == 2 || (3..=eng::MMAX).contains(&mm))
                    && p + mm * max_tokens + 2 <= eng::tmax()
                    && p + max_tokens + 1 <= nslot()
                    && self.k.mega.is_none()
                    && !(mm > 3 && crate::gdnw::adapt_on())
                    && (mm < 3 || m3_ok)
                    && (mm <= 3 || crate::gdnw::dc_on())
            };
            // Q38_MTP_M set: used as given. Unset: eng::mtp_m_default() (3 for serve --mtp), degraded to M = 2 when the
            // default does not fit this request (context budget p + M * max_tokens, or a non-fp32 GDN state).
            let mm = mtp_width(
                std::env::var("Q38_MTP_M").ok().and_then(|v| v.parse().ok()),
                eng::mtp_m_default(),
                &fits,
            );
            let mtp_fits = fits(mm);
            if temperature <= 0.0 && self.lmh.is_some() && mtp_fits {
                struct EosGuard(Vec<u32>);
                impl Drop for EosGuard {
                    fn drop(&mut self) {
                        eng::set_eos(std::mem::take(&mut self.0));
                    }
                }
                let _eos_guard = EosGuard(eng::eos_ids());
                eng::set_eos(stop_ids.to_vec());
                let mut gen = Vec::with_capacity(max_tokens);
                let mut hit_stop = false;
                let mut cb = |tok: u32| -> bool {
                    if stop_ids.contains(&tok) {
                        hit_stop = true;
                        return false;
                    }
                    gen.push(tok);
                    on_token(tok)
                };
                let _ = self.gen_mtp_x_stream(
                    m,
                    prompt,
                    max_tokens,
                    16,
                    0,
                    mm,
                    Some((&mut cb, max_tokens)),
                );
                drop(_eos_guard);
                return Ok((gen, hit_stop));
            }
        }
        // Standard path: M<=32 batched prefill + token-by-token streaming decode (greedy or temperature).
        self.prefill_prompt(prompt);
        let mut hist = prompt.to_vec();
        let mut gen = Vec::with_capacity(max_tokens);
        let mut hit_stop = false;
        let mut rng_state: u64 =
            0x9E37_79B9_7F4A_7C15u64 ^ ((p as u64) << 17) ^ (prompt[p - 1] as u64);

        let greedy = temperature <= 0.0;
        let read_tok = |out_pos: usize, rng: &mut u64| -> Result<u32, String> {
            let tok = if greedy {
                unsafe { *(self.s.toks.contents() as *const u32).add(out_pos) }
            } else {
                let lg =
                    unsafe { std::slice::from_raw_parts(self.s.lg.contents() as *const f32, v) };
                let picked = sample_logits_temp(lg, temperature, rng);
                put(&self.s.toks, out_pos, &[picked]);
                picked
            };
            crate::ple::validate_token(tok, v, "generate_stream")?;
            Ok(tok)
        };

        // Token 0 from prefill's final hidden state (s.h row 0).
        metal::objc::rc::autoreleasepool(|| {
            let cb = self.q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            let en = Enc::new(e, &self.k);
            en.mixer(&self.s, &self.hd);
            if greedy {
                if let Some(l) = &self.lmh {
                    l.encode(e, &self.s.mixed, 0, &self.s.toks, 4 * p as u64);
                } else {
                    en.logits(&self.s, &self.hd);
                    en.argmax(&self.s, p);
                }
            } else {
                en.logits(&self.s, &self.hd);
            }
            e.end_encoding();
            cb.commit();
            eng::cb_wait(cb);
        });
        let tok0 = read_tok(p, &mut rng_state)?;
        if stop_ids.contains(&tok0) {
            hit_stop = true;
            return Ok((gen, hit_stop));
        }
        gen.push(tok0);
        hist.push(tok0);
        if !on_token(tok0) || max_tokens == 1 {
            return Ok((gen, hit_stop));
        }

        // Subsequent tokens: overlap host PLE n-gram gather with embed + layer 0 (cb_a), and fuse
        // layers 1.. + mixer + lm_head into a single command buffer (cb_b) per token.
        assert!(
            self.layers[0].ple.is_none(),
            "generate_stream: cb_a / eng::gather overlap requires layer 0 without PLE"
        );
        for step in 1..max_tokens {
            let consume_pos = p + step - 1;
            let next_pos = p + step;
            metal::objc::rc::autoreleasepool(|| {
                let cb_a = self.q.new_command_buffer();
                let ea = cb_a.new_compute_command_encoder();
                self.enc_a(ea, consume_pos);
                ea.end_encoding();
                cb_a.commit();

                eng::gather(&self.ng, &self.s, &hist, consume_pos);

                let cb_b = self.q.new_command_buffer();
                let eb = cb_b.new_compute_command_encoder();
                self.enc_b(eb, consume_pos, greedy, !greedy);
                eb.end_encoding();
                cb_b.commit();
                eng::cb_wait(cb_a);
                eng::cb_wait(cb_b);
            });
            let tok = read_tok(next_pos, &mut rng_state)?;
            if stop_ids.contains(&tok) {
                hit_stop = true;
                break;
            }
            gen.push(tok);
            hist.push(tok);
            if !on_token(tok) {
                break;
            }
        }
        Ok((gen, hit_stop))
    }

    /// gen from a loaded state (loadstate): positions < skip are already in the KV / GDN / PLE / QSA state; steps skip.. only
    /// (prompt = the state's tokens + the rest of the prompt; event j = step loop_start + j)
    pub fn gen_x(
        &self,
        prompt: &[u32],
        g: usize,
        chunk: usize,
        skip: usize,
    ) -> (Vec<u32>, Vec<f64>) {
        let v = crate::model_cfg::global_cfg().vocab;
        crate::ple::validate_tokens(prompt, v, "gen_x prompt").unwrap_or_else(|e| panic!("{e}"));
        let p = prompt.len();
        let n = p + g - 1; // steps; step i consumes toks[i]
        assert!(n + 1 <= nslot() && n <= eng::tmax() && skip < p);
        if skip == 0 {
            eng::reset(&self.s, &self.layers);
        } else {
            eng::ctl_identity_from(&self.s, skip);
        }
        put(&self.s.toks, 0, prompt);
        let t0 = Instant::now();
        let mut times = vec![0f64; n + 1];
        // PR-C: batch-prefill [skip .. p - 1) in M <= Q38_PREFILL_M chunks; step p - 1 enters zero-sync decode.
        let loop_start = if self.can_batch_prefill() && p - skip > 1 {
            self.prefill_prompt_range(prompt, skip, p - 1, None);
            let t_pf = t0.elapsed().as_secs_f64();
            for ti in skip..p - 1 {
                times[ti] = t_pf;
            }
            p - 1
        } else {
            skip
        };
        // Q38_NOWAIT=1: timing probe only (layer 1 reads a stale n-gram slot -> wrong tokens): GPU never waits for the host
        let nowait = std::env::var("Q38_NOWAIT").is_ok();
        let ev = self.dev.new_shared_event();
        let _evg = eng::EvGuard::new(&ev); // abort paths release its GPU waits
        ev.set_signaled_value(0);
        let toks_ptr = self.s.toks.contents() as usize;
        // R81 EOS stop (eng::eos_ids non-empty: gen CLI default): the reader raises es at the first generated EOS, the encoder
        // stops encoding, the reader serves every encoded step; the result is cut after the first EOS (eng::first_eos)
        let eos_vec = eng::eos_ids();
        let eos: &[u32] = &eos_vec;
        let es = eng::EosStop::default();
        std::thread::scope(|sc| {
            let evr: &SharedEventRef = &ev;
            let times = &mut times;
            let ng = &self.ng;
            let s = &self.s;
            let es = &es;
            // host PLE thread: token i ready (event 2j+1) -> hash + gather slot i -> signal 2j+2
            let h = sc.spawn(move || {
                let mut hist: Vec<u32> = Vec::with_capacity(n + 1);
                let mut gt: Vec<f64> = Vec::with_capacity(n);
                for i in 0..loop_start { hist.push(unsafe { *(toks_ptr as *const u32).add(i) }); }
                'tok: for i in loop_start..=n {
                    let j = i - loop_start;
                    // bounded wait: if the GPU never reaches token i (fault / hang) abort instead of spinning forever
                    // (the GPU side waits on 2j+2, which only this thread signals; process exit releases it)
                    let tw = Instant::now();
                    while evr.signaled_value() < 2 * j as u64 + 1 {
                        if es.never(i) { break 'tok }   // EOS stop: step i - 1 was never encoded
                        std::hint::spin_loop();
                        if tw.elapsed().as_secs_f64() > eng::ev_timeout() { let sv = evr.signaled_value(); evr.set_signaled_value(eng::EV_RELEASE); eprintln!("gen: GPU did not produce token {i} within {:.0} s (event {}), aborting", eng::ev_timeout(), sv); std::process::abort(); }
                    }
                    times[i] = t0.elapsed().as_secs_f64();
                    let tok = unsafe { *(toks_ptr as *const u32).add(i) };
                    if let Err(e) = crate::ple::validate_token(tok, v, "gen_x") {
                        evr.set_signaled_value(eng::EV_RELEASE);
                        panic!("{e}");
                    }
                    hist.push(tok);
                    if i >= p && !es.stopped() && eos.contains(&hist[i]) { es.raise(); }
                    if i < n { let tg = Instant::now(); eng::gather(ng, s, &hist, i); gt.push(tg.elapsed().as_secs_f64()); evr.set_signaled_value(2 * j as u64 + 2); }
                }
                let dec = &gt[(p - loop_start).min(gt.len())..];
                if !dec.is_empty() {
                    let mut v = dec.to_vec(); v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    eprintln!("host n-gram gather (decode tokens): mean {:.0} us, median {:.0} us, max {:.0} us",
                        1e6 * v.iter().sum::<f64>() / v.len() as f64, 1e6 * v[v.len() / 2], 1e6 * v[v.len() - 1]);
                }
            });
            metal::objc::rc::autoreleasepool(|| {
                let mut sq = eng::CbSeq::new(&self.q, &ev);
                let mut i = loop_start;
                'enc: while i < n {
                    if i == loop_start {
                        sq.cb().encode_signal_event(&ev, 1);
                    }
                    for _ in 0..chunk.min(n - i) {
                        if es.stopped() {
                            sq.chunk_end();
                            break 'enc;
                        }
                        let j = (i - loop_start) as u64;
                        {
                            let cb = sq.cb();
                            let e = eng::step_encoder(&cb);
                            self.enc_a(e, i);
                            e.end_encoding();
                        }
                        if !nowait {
                            sq.wait(2 * j + 2);
                        }
                        let cb = sq.cb();
                        let e = eng::step_encoder(&cb);
                        self.enc_b(e, i, i + 1 >= p, false);
                        e.end_encoding();
                        cb.encode_signal_event(&ev, 2 * j + 3);
                        i += 1;
                    }
                    sq.chunk_end();
                }
                es.finish(i);
                let cbs = sq.finish();
                eng::cb_wait_all(&cbs);
                if let Some(m) = &self.k.mega {
                    m.check();
                }
            });
            h.join().unwrap();
        });
        let mut toks = slice(&self.s.toks, n + 1);
        if let Some(e) = eng::first_eos(&toks, p, eos) {
            toks.truncate(e + 1);
            times.truncate(e + 1);
        }
        (toks, times)
    }
}
