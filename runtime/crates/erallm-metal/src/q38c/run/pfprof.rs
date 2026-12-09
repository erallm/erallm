use super::*;

/// Host-only operator category classifier for `q38c pfprof` (zero Metal kernel edits).
pub(crate) fn pfprof_category(tagged_name: &str) -> &'static str {
    let (tag, name) = match tagged_name.split_once(':') {
        Some((t, n)) => (t, n),
        None => ("", tagged_name),
    };
    if name.starts_with("k_ple") || (name == "k_a8_mma_pf" && tag == "P") {
        "5_PLE"
    } else if name.starts_with("k_attn") || name.starts_with("k_ix_") || name.starts_with("k_qsa_")
    {
        "4_QSA_Attn_Indexer"
    } else if name.starts_with("k_gdn")
        || (name.starts_with("k_a8_g128") && (tag == "G" || tag == "P"))
        || (name == "k_a8_mma_pf" && tag == "G")
        || name == "k_gab"
    {
        "3_GDN_Prefill"
    } else if name.starts_with("k_stq_egu")
        || name.starts_with("k_stq_edn")
        || name.starts_with("k_stq_moe_plan")
        || name.starts_with("k_stq_moe_h128_pre")
        || name.starts_with("k_rtr_")
        || name == "k_stq_sact"
        || name == "k_moe_write"
    {
        "2_STQ_MoE"
    } else if name.starts_with("k_stq_k6") || name.starts_with("k_stq_h128") {
        "1_STQ_K6_Dense"
    } else {
        "6_HC2_MTP_Embed_Other"
    }
}

/// Classify a prefill chunk `[pos, pos + mc)` against actual QSA sparse boundary `(p + 1) / 4 > topk`.
pub(crate) fn pfprof_chunk_kind_with_topk(
    pos: usize,
    mc: usize,
    qsa_enabled: bool,
    topk: usize,
) -> &'static str {
    if !qsa_enabled || mc == 0 {
        return "dense";
    }
    let first_sparse = (pos + 1) / 4 > topk;
    let last_sparse = (pos + mc) / 4 > topk;
    match (first_sparse, last_sparse) {
        (false, false) => "dense",
        (false, true) => "mixed",
        (true, true) => "sparse",
        (true, false) => unreachable!(),
    }
}

pub(crate) fn pfprof_chunk_kind(pos: usize, mc: usize, qsa_enabled: bool) -> &'static str {
    pfprof_chunk_kind_with_topk(pos, mc, qsa_enabled, crate::qsa::topk())
}

/// MTP-layer rows of chunk `[pos, pos + mc)` for a `p`-token prompt (`prefill_batched_range`'s
/// `(p - 1).saturating_sub(pos).min(mc)`: the MTP layer never consumes the last prompt row); `0` for `p = 0`.
pub(crate) fn mtp_rows(p: usize, pos: usize, mc: usize) -> usize {
    p.saturating_sub(1).saturating_sub(pos).min(mc)
}

/// Per-chunk raw GPU timestamps: `(chunk_kind, dispatch_names, timestamp_pairs)`.
type PfRaw = Vec<(&'static str, Vec<String>, Vec<u64>)>;

/// Production batched-prefill tail inputs `(gdn_sync, last_mc)` (see `crate::prefill::prefill_tail_needed`).
type PfTail = (Option<(usize, usize)>, usize);

/// The tail command buffer `pfprof_prod` must encode, exactly when production `prefill_batched_range` does.
fn needed_tail(tail: Option<PfTail>) -> Option<PfTail> {
    tail.filter(|&(g, l)| crate::prefill::prefill_tail_needed(g, l))
}

impl Model {
    /// Host-only prefill profiler (`q38c pfprof`): measures exact production `generate_stream` TTFT/TPOT,
    /// uninstrumented per-chunk `gather_m` vs GPU wall clock (classified as `dense` / `mixed` / `sparse` by
    /// `qsa::qsa_on()` and completed-block boundary `(p + 1) / 4 > topk`), and exact per-dispatch Metal GPU
    /// timestamp breakdown across all prefill chunks.
    pub fn pfprof(&self, prompt: &[u32], mt: Option<&crate::mtp::Mtp>, decode_toks: usize) {
        let p = prompt.len();
        assert!(
            p >= 2 && p + decode_toks * 4 + 4 <= eng::tmax(),
            "pfprof: p={p} decode={decode_toks} exceeds tmax={}",
            eng::tmax()
        );
        let end = if mt.is_some() { p - 1 } else { p };
        let chunk_m = crate::prefill::prefill_m();
        let (chunks, sched, _gdn_sync) = self.s.plan_prefill(0, end, chunk_m);
        self.pfprof_e2e(prompt, mt, decode_toks, chunk_m);
        // Legacy `prefill_prompt_range` shape: tail CB (MTP-dependent copy rule) not modeled here.
        let p2_wall_ms = self.pfprof_wall(prompt, mt, &chunks, &sched, None).0;
        if std::env::var("Q38_PFPROF_NO_GPU_TS")
            .map(|v| v == "1")
            .unwrap_or(false)
        {
            return;
        }

        let (raw_chunks, tick_to_ms) = self.pfprof_capture(prompt, mt, &chunks, &sched, None);
        pfprof_report(&raw_chunks, chunks.len(), tick_to_ms, p2_wall_ms);
    }

    /// Production-shaped prefill profile (Wave 6M): plans `[0, p)` exactly like
    /// `backend::spec_exec::prefill_batched_range` (main layers over all `p` rows, MTP layer over
    /// `p - 1` rows, then the same tail command buffer: GDN conv sync + final hidden-row copy), runs `walls`
    /// uninstrumented GPU wall passes (the first is warm-up), then one per-dispatch timestamp capture with the
    /// `H:/G:/A:/P:/X:` tags (`F:` for the tail).
    pub fn pfprof_prod(
        &self,
        prompt: &[u32],
        mt: Option<&crate::mtp::Mtp>,
        chunk_m: usize,
        walls: usize,
    ) {
        let p = prompt.len();
        assert!(p >= 2 && p <= eng::tmax(), "pfprof_prod: p={p}");
        let (chunks, sched, gdn_sync) = self.s.plan_prefill(0, p, chunk_m);
        let tail = Some((gdn_sync, chunks.last().map_or(1, |c| c.1)));
        println!(
            "pfprof_prod: p={p} mtp={} prefill_m={chunk_m} chunks={} tail_cb={} qsa={}",
            mt.is_some(),
            chunks.len(),
            needed_tail(tail).is_some(),
            crate::qsa::qsa_on()
        );
        let (mut wall, mut gpu) = (Vec::new(), Vec::new());
        for _ in 0..walls.max(1) {
            let (w, g) = self.pfprof_wall(prompt, mt, &chunks, &sched, tail);
            wall.push(w);
            gpu.push(g);
        }
        let warm = &wall[usize::from(wall.len() > 1)..];
        let best = warm.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "pfprof_prod_wall: walls_ms={wall:.1?} cb_gpu_ms={gpu:.1?} best_warm={best:.1} ms ({:.1} tok/s)",
            p as f64 / (best / 1e3)
        );
        let (raw_chunks, tick_to_ms) = self.pfprof_capture(prompt, mt, &chunks, &sched, tail);
        pfprof_report(&raw_chunks, chunks.len(), tick_to_ms, best);
    }

    /// `pfprof` pass 1: production `generate_stream` end-to-end TTFT + decode TPOT.
    fn pfprof_e2e(
        &self,
        prompt: &[u32],
        mt: Option<&crate::mtp::Mtp>,
        decode_toks: usize,
        chunk_m: usize,
    ) {
        let p = prompt.len();
        // Pass 1: Production `generate_stream` end-to-end TTFT + decode TPOT (exact `q38c serve` path).
        let t_req = Instant::now();
        let mut t_first: Option<f64> = None;
        let mut t_last: f64 = 0.0;
        let mut n_emit = 0usize;
        let (gen, _) = self
            .generate_stream(mt, prompt, decode_toks.max(1), 0.0, &[], |_tok| {
                let now = t_req.elapsed().as_secs_f64() * 1e3;
                if t_first.is_none() {
                    t_first = Some(now);
                }
                t_last = now;
                n_emit += 1;
                true
            })
            .expect("pfprof generate_stream");
        let ttft_ms = t_first.unwrap_or(0.0);
        let tpot_ms = if n_emit > 1 {
            (t_last - ttft_ms) / (n_emit - 1) as f64
        } else {
            0.0
        };
        let dec_tps = if tpot_ms > 0.0 { 1e3 / tpot_ms } else { 0.0 };
        println!(
            "pfprof_e2e: p={p} mtp={} prefill_m={chunk_m} qsa={} decode_toks={} | TTFT={ttft_ms:.2} ms ({:.1} tok/s) | TPOT={tpot_ms:.2} ms ({dec_tps:.2} tok/s) | gen_len={}",
            mt.is_some(),
            crate::qsa::qsa_on(),
            n_emit,
            p as f64 / (ttft_ms / 1e3).max(1e-9),
            gen.len()
        );
    }

    /// `pfprof` pass 2: uninstrumented per-chunk host gather vs GPU CB wall time (plus the production tail CB when
    /// `tail` needs one); returns the total wall ms and the summed command-buffer GPU span ms
    /// (`GPUEndTime - GPUStartTime`).
    fn pfprof_wall(
        &self,
        prompt: &[u32],
        mt: Option<&crate::mtp::Mtp>,
        chunks: &[(usize, usize)],
        sched: &[(usize, usize)],
        tail: Option<PfTail>,
    ) -> (f64, f64) {
        use metal::objc::{msg_send, sel, sel_impl};
        let mut gpu_span_ms = 0.0f64;
        // Pass 2: Uninstrumented per-chunk host gather vs GPU CB wall time (dense / mixed / sparse by actual QSA boundary).
        eng::reset(&self.s, &self.layers);
        if let Some(m) = mt {
            eng::reset(&self.s, std::slice::from_ref(&m.layer));
        }
        put(&self.s.toks, 0, prompt);
        let qsa_enabled = crate::qsa::qsa_on();
        let (mut host_gather_ms, mut gpu_cb_ms) = (0.0f64, 0.0f64);
        let (mut dense_cb_ms, mut dense_chunks) = (0.0f64, 0usize);
        let (mut mixed_cb_ms, mut mixed_chunks) = (0.0f64, 0usize);
        let (mut sparse_cb_ms, mut sparse_chunks) = (0.0f64, 0usize);
        let t_p2 = Instant::now();
        for (&(pos, mc), &(in_cs, out_cs)) in chunks.iter().zip(sched) {
            let tg = Instant::now();
            eng::gather_m(&self.ng, &self.s, prompt, pos, mc);
            host_gather_ms += tg.elapsed().as_secs_f64() * 1e3;
            let tc = Instant::now();
            metal::objc::rc::autoreleasepool(|| {
                let cb = self.q.new_command_buffer();
                let en = Enc::new_cb(cb, &self.k);
                en.embed_st(&self.s, &self.hd, eng::St { m: mc, c: pos });
                for ly in &self.layers {
                    en.prefill_layer(&self.s, ly, pos, mc, in_cs, out_cs);
                }
                if let Some(m) = mt.filter(|_| mtp_rows(prompt.len(), pos, mc) > 0) {
                    m.encode_prefill(
                        &en,
                        &self.s,
                        &self.hd,
                        (&self.s.toks, 4 * (pos as u64 + 1)),
                        pos,
                        mtp_rows(prompt.len(), pos, mc),
                    );
                }
                en.finish();
                cb.commit();
                eng::cb_wait(cb);
                let (t0, t1): (f64, f64) =
                    unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
                gpu_span_ms += (t1 - t0) * 1e3;
            });
            let c_ms = tc.elapsed().as_secs_f64() * 1e3;
            gpu_cb_ms += c_ms;
            match pfprof_chunk_kind(pos, mc, qsa_enabled) {
                "dense" => {
                    dense_cb_ms += c_ms;
                    dense_chunks += 1;
                }
                "mixed" => {
                    mixed_cb_ms += c_ms;
                    mixed_chunks += 1;
                }
                _ => {
                    sparse_cb_ms += c_ms;
                    sparse_chunks += 1;
                }
            }
        }
        let mut tail_ms = 0.0f64;
        if let Some((gdn_sync, last_mc)) = needed_tail(tail) {
            let tc = Instant::now();
            metal::objc::rc::autoreleasepool(|| {
                let cb = self.q.new_command_buffer();
                let e = eng::step_encoder(cb);
                let en = Enc::new(e, &self.k);
                en.prefill_tail(&self.s, &self.layers, gdn_sync, last_mc);
                e.end_encoding();
                cb.commit();
                eng::cb_wait(cb);
                let (t0, t1): (f64, f64) =
                    unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
                gpu_span_ms += (t1 - t0) * 1e3;
            });
            tail_ms = tc.elapsed().as_secs_f64() * 1e3;
            gpu_cb_ms += tail_ms;
        }
        let p2_wall_ms = t_p2.elapsed().as_secs_f64() * 1e3;
        println!(
            "pfprof_wall: chunks={} (dense={dense_chunks} avg {:.2} ms/chunk tot {dense_cb_ms:.1} ms | mixed={mixed_chunks} avg {:.2} ms/chunk tot {mixed_cb_ms:.1} ms | sparse={sparse_chunks} avg {:.2} ms/chunk tot {sparse_cb_ms:.1} ms) | host_gather={host_gather_ms:.2} ms ({:.2}%) | tail_cb={tail_ms:.2} ms | gpu_cb={gpu_cb_ms:.1} ms | total_wall={p2_wall_ms:.1} ms",
            chunks.len(),
            if dense_chunks > 0 { dense_cb_ms / dense_chunks as f64 } else { 0.0 },
            if mixed_chunks > 0 { mixed_cb_ms / mixed_chunks as f64 } else { 0.0 },
            if sparse_chunks > 0 { sparse_cb_ms / sparse_chunks as f64 } else { 0.0 },
            100.0 * host_gather_ms / p2_wall_ms.max(1e-9),
        );
        (p2_wall_ms, gpu_span_ms)
    }

    /// `pfprof` pass 3: exact per-dispatch Metal GPU timestamps across all prefill chunks (+ tick-to-ms factor);
    /// a needed production tail CB is captured as one more entry (`F:` tag, last chunk's kind).
    fn pfprof_capture(
        &self,
        prompt: &[u32],
        mt: Option<&crate::mtp::Mtp>,
        chunks: &[(usize, usize)],
        sched: &[(usize, usize)],
        tail: Option<PfTail>,
    ) -> (PfRaw, f64) {
        let qsa_enabled = crate::qsa::qsa_on();
        eng::reset(&self.s, &self.layers);
        if let Some(m) = mt {
            eng::reset(&self.s, std::slice::from_ref(&m.layer));
        }
        put(&self.s.toks, 0, prompt);
        let cap: usize = std::env::var("Q38_PFPROF_CAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16384);
        let (mut c0, mut g0, mut c1, mut g1) = (0u64, 0u64, 0u64, 0u64);
        self.dev.sample_timestamps(&mut c0, &mut g0);
        // (chunk_kind: "dense" | "mixed" | "sparse", dispatch_names, timestamp_pairs)
        let mut raw_chunks: PfRaw = Vec::with_capacity(chunks.len());
        for (&(pos, mc), &(in_cs, out_cs)) in chunks.iter().zip(sched) {
            eng::gather_m(&self.ng, &self.s, prompt, pos, mc);
            let kind = pfprof_chunk_kind(pos, mc, qsa_enabled);
            metal::objc::rc::autoreleasepool(|| {
                let cb = self.q.new_command_buffer();
                let pf = eng::Prof::new(&self.dev, cb, cap);
                let en = Enc::new_prof(&self.k, &pf);
                en.tag_set(Some("H:"));
                en.embed_st(&self.s, &self.hd, eng::St { m: mc, c: pos });
                for ly in &self.layers {
                    let tag = match (&ly.mix, ly.ple.is_some()) {
                        (eng::Mix::Attn { .. }, _) => "A:",
                        (_, true) => "P:",
                        _ => "G:",
                    };
                    en.tag_set(Some(tag));
                    en.prefill_layer(&self.s, ly, pos, mc, in_cs, out_cs);
                }
                if let Some(m) = mt.filter(|_| mtp_rows(prompt.len(), pos, mc) > 0) {
                    en.tag_set(Some("X:"));
                    m.encode_prefill(
                        &en,
                        &self.s,
                        &self.hd,
                        (&self.s.toks, 4 * (pos as u64 + 1)),
                        pos,
                        mtp_rows(prompt.len(), pos, mc),
                    );
                }
                en.tag_set(None);
                en.finish();
                let (names, ts) = self.pfprof_resolve(cb, &pf);
                raw_chunks.push((kind, names, ts));
            });
        }
        if let Some((gdn_sync, last_mc)) = needed_tail(tail) {
            let kind = raw_chunks.last().map_or("dense", |c| c.0);
            metal::objc::rc::autoreleasepool(|| {
                let cb = self.q.new_command_buffer();
                let pf = eng::Prof::new(&self.dev, cb, cap);
                let en = Enc::new_prof(&self.k, &pf);
                en.tag_set(Some("F:"));
                en.prefill_tail(&self.s, &self.layers, gdn_sync, last_mc);
                en.tag_set(None);
                en.finish();
                let (names, ts) = self.pfprof_resolve(cb, &pf);
                raw_chunks.push((kind, names, ts));
            });
        }
        self.dev.sample_timestamps(&mut c1, &mut g1);
        let tick_to_ms = (c1 - c0) as f64 / (g1 - g0) as f64 / 1e6;
        (raw_chunks, tick_to_ms)
    }

    /// Commit `cb` (encoded through `pf`), resolve its timestamps, and return `(dispatch_names, timestamp_pairs)`.
    fn pfprof_resolve(
        &self,
        cb: &metal::CommandBufferRef,
        pf: &eng::Prof,
    ) -> (Vec<String>, Vec<u64>) {
        let n = pf.count();
        let dst = self
            .dev
            .new_buffer((16 * n) as u64, MTLResourceOptions::StorageModeShared);
        if pf.has_mps_gaps() {
            cb.commit();
            eng::cb_wait(cb);
            let rcb = self.q.new_command_buffer();
            pf.resolve(rcb, n, &dst);
            rcb.commit();
            eng::cb_wait(rcb);
        } else {
            pf.resolve(cb, n, &dst);
            cb.commit();
            eng::cb_wait(cb);
        }
        let mut names = pf.names.borrow().clone();
        let mut ts = slice::<u64>(&dst, 2 * n);
        pf.append_mps_gaps(&mut names, &mut ts);
        (names, ts)
    }
}

/// `pfprof` pass 3 report: per-category and top-40 per-kernel GPU busy time (dense / mixed / sparse split).
/// `n_chunks` is the planned chunk count; `raw_chunks` may carry one extra `F:` tail entry, which still counts in
/// `gpu_busy` / `gpu_span` / tags / kernel table but not in `chunks=`.
fn pfprof_report(raw_chunks: &PfRaw, n_chunks: usize, tick_to_ms: f64, p2_wall_ms: f64) {
    use std::collections::HashMap;
    // (total_ms, calls, dense_ms, mixed_ms, sparse_ms)
    let mut agg: HashMap<String, (f64, usize, f64, f64, f64)> = HashMap::new();
    let mut cat_agg: HashMap<&'static str, (f64, usize, f64, f64, f64)> = HashMap::new();
    let (mut busy_ms, mut mps_gap_est_ms, mut span_ms) = (0.0f64, 0.0f64, 0.0f64);
    let (mut dense_busy_ms, mut mixed_busy_ms, mut sparse_busy_ms) = (0.0f64, 0.0f64, 0.0f64);
    let (mut tot_disp, mut mps_gap_cnt, mut nbad) = (0usize, 0usize, 0usize);
    for (kind, names, ts) in raw_chunks {
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        for (j, nm) in names.iter().enumerate() {
            let is_gap_est = nm.ends_with("[gap_est]");
            if is_gap_est {
                mps_gap_cnt += 1;
            } else {
                tot_disp += 1;
            }
            let (t0, t1) = (ts[2 * j], ts[2 * j + 1]);
            if t0 == 0 || t0 == u64::MAX || t1 == u64::MAX || t1 < t0 {
                nbad += 1;
                continue;
            }
            lo = lo.min(t0);
            hi = hi.max(t1);
            let d_ms = (t1 - t0) as f64 * tick_to_ms;
            if is_gap_est {
                mps_gap_est_ms += d_ms;
            } else {
                busy_ms += d_ms;
            }
            let e = agg.entry(nm.clone()).or_default();
            e.0 += d_ms;
            e.1 += 1;
            let c = cat_agg.entry(pfprof_category(nm)).or_default();
            c.0 += d_ms;
            c.1 += 1;
            match *kind {
                "dense" => {
                    if !is_gap_est {
                        dense_busy_ms += d_ms;
                    }
                    e.2 += d_ms;
                    c.2 += d_ms;
                }
                "mixed" => {
                    if !is_gap_est {
                        mixed_busy_ms += d_ms;
                    }
                    e.3 += d_ms;
                    c.3 += d_ms;
                }
                _ => {
                    if !is_gap_est {
                        sparse_busy_ms += d_ms;
                    }
                    e.4 += d_ms;
                    c.4 += d_ms;
                }
            }
        }
        if hi > lo {
            span_ms += (hi - lo) as f64 * tick_to_ms;
        }
    }
    let total_reported_ms = busy_ms + mps_gap_est_ms;
    if mps_gap_cnt > 0 {
        println!(
            "pfprof_gpu: chunks={} compute_dispatches={tot_disp} bad_samples={nbad} | gpu_busy={busy_ms:.1} ms (compute only: dense={dense_busy_ms:.1} ms mixed={mixed_busy_ms:.1} ms sparse={sparse_busy_ms:.1} ms) | mps_gap_est={mps_gap_est_ms:.1} ms ({mps_gap_cnt} passes, interval est. incl. encoder/schedule gaps) | gpu_span={span_ms:.1} ms | uninstrumented_wall={p2_wall_ms:.1} ms",
            n_chunks
        );
    } else {
        println!(
            "pfprof_gpu: chunks={} total_dispatches={tot_disp} bad_samples={nbad} | gpu_busy={busy_ms:.1} ms (dense={dense_busy_ms:.1} ms mixed={mixed_busy_ms:.1} ms sparse={sparse_busy_ms:.1} ms) | gpu_span={span_ms:.1} ms | uninstrumented_wall={p2_wall_ms:.1} ms",
            n_chunks
        );
    }
    let share_denom = total_reported_ms.max(1e-30);
    if mps_gap_cnt > 0 {
        println!(
            "  note: `[gap_est]` rows are inter-dispatch interval estimates excluded from gpu_busy; share = pct of (gpu_busy + mps_gap_est)"
        );
    }
    let mut cats: Vec<_> = cat_agg.into_iter().collect();
    cats.sort_by(|a, b| a.0.cmp(b.0));
    println!(
        "  {:<24} {:>10} {:>10} {:>7} {:>10} {:>10} {:>10}",
        "category", "dispatches", "gpu_ms", "share", "dense_ms", "mixed_ms", "sparse_ms"
    );
    for (cat, (ms, calls, d_ms, m_ms, s_ms)) in cats {
        println!(
            "  {:<24} {:>10} {:>10.1} {:>6.1}% {:>10.1} {:>10.1} {:>10.1}",
            cat,
            calls,
            ms,
            100.0 * ms / share_denom,
            d_ms,
            m_ms,
            s_ms
        );
    }
    // Wave 6M: per-layer-tag totals (`H:` embed, `G:` GDN, `A:` attention, `P:` PLE, `X:` MTP layer).
    let mut tags: Vec<(String, (f64, usize))> = Vec::new();
    for (nm, (ms, calls, ..)) in &agg {
        let tag = nm.split_once(':').map_or("-", |(t, _)| t).to_string();
        match tags.iter_mut().find(|(t, _)| *t == tag) {
            Some((_, v)) => *v = (v.0 + ms, v.1 + calls),
            None => tags.push((tag, (*ms, *calls))),
        }
    }
    tags.sort_by(|a, b| a.0.cmp(&b.0));
    let tag_line: Vec<String> = tags
        .iter()
        .map(|(t, (ms, n))| format!("{t}={ms:.1}ms/{n}"))
        .collect();
    println!("  tags: {}", tag_line.join(" "));
    let mut ks: Vec<_> = agg.into_iter().collect();
    ks.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
    println!(
        "  {:<32} {:>9} {:>10} {:>10} {:>7} {:>10} {:>10} {:>10}",
        "kernel", "calls", "us/call", "total_ms", "share", "dense_ms", "mixed_ms", "sparse_ms"
    );
    for (nm, (ms, calls, d_ms, m_ms, s_ms)) in ks.into_iter().take(64) {
        println!(
            "  {:<32} {:>9} {:>10.2} {:>10.1} {:>6.1}% {:>10.1} {:>10.1} {:>10.1}",
            nm,
            calls,
            ms * 1e3 / calls as f64,
            ms,
            100.0 * ms / share_denom,
            d_ms,
            m_ms,
            s_ms
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{mtp_rows, needed_tail};

    #[test]
    fn mtp_rows_covers_empty_singleton_normal_and_final_chunk() {
        // Empty prompt: no MTP rows, no underflow.
        assert_eq!(mtp_rows(0, 0, 1), 0);
        assert_eq!(mtp_rows(0, 0, 0), 0);
        assert_eq!(mtp_rows(0, 5, 64), 0);
        // Singleton: the only row is the last prompt row, never consumed by the MTP layer.
        assert_eq!(mtp_rows(1, 0, 1), 0);
        // Normal interior chunks of a 300-token prompt with 128-row chunks.
        assert_eq!(mtp_rows(300, 0, 128), 128);
        assert_eq!(mtp_rows(300, 128, 128), 128);
        // Final chunk `[256, 300)`: 44 rows, MTP takes 43 (drops row 299).
        assert_eq!(mtp_rows(300, 256, 44), 43);
        // Final single-row chunk `[299, 300)`: none.
        assert_eq!(mtp_rows(300, 299, 1), 0);
        // Chunk past the end.
        assert_eq!(mtp_rows(300, 400, 8), 0);
    }

    #[test]
    fn pfprof_tail_matches_production_condition() {
        assert_eq!(needed_tail(None), None);
        assert_eq!(needed_tail(Some((None, 1))), None);
        assert_eq!(needed_tail(Some((None, 0))), None);
        assert_eq!(needed_tail(Some((None, 2))), Some((None, 2)));
        assert_eq!(
            needed_tail(Some((Some((1, 3)), 1))),
            Some((Some((1, 3)), 1))
        );
    }
}
