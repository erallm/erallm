//! A/B replay of the SOTA prompt-lookup index: suffix automaton (shipped) vs the previous 4-gram
//! hash chain (newest 8 candidates, test-only reference), under identical guards + backoff.
//!
//! - `sam_beats_4gram_on_high_frequency_gram_truncation`: synthetic adversarial trace (runs in CI).
//! - `sam_bench_real_traces` (`--ignored`): real tokenized traces from
//!   `target/ref_audit/sam_bench/tok_<category>.bin` (built outside the repo; skipped if absent).
//! - `sam_bench_observe_scaling` (`--ignored`): `observe()` latency and heap at 8K / 32K tokens.

use std::path::PathBuf;
use std::time::Instant;

use super::pld_ngram_ref::NgramRefDrafter;
use super::{PldMatch, PromptLookupDrafter};
use crate::engine::QWEN_NEWLINE_TOKENS;

const MAX_EXTRA: usize = 5;

trait Drafter {
    fn reset(&mut self);
    fn observe(&mut self, toks: &[u32]);
    fn extend(&mut self, anchor: u32) -> Vec<u32>;
    fn raw(&self, anchor: u32) -> Option<PldMatch>;
    fn outcome(&mut self, drafted: usize, accepted: usize);
    fn heap(&self) -> usize;
}

impl Drafter for PromptLookupDrafter {
    fn reset(&mut self) {
        PromptLookupDrafter::reset(self);
    }
    fn observe(&mut self, toks: &[u32]) {
        PromptLookupDrafter::observe(self, toks);
    }
    fn extend(&mut self, anchor: u32) -> Vec<u32> {
        PromptLookupDrafter::extend(self, &[anchor], MAX_EXTRA)
    }
    fn raw(&self, anchor: u32) -> Option<PldMatch> {
        self.match_best_sota(&[anchor], MAX_EXTRA)
    }
    fn outcome(&mut self, drafted: usize, accepted: usize) {
        self.observe_pld_outcome(drafted, accepted);
    }
    fn heap(&self) -> usize {
        self.sota_heap_bytes()
    }
}

impl Drafter for NgramRefDrafter {
    fn reset(&mut self) {
        NgramRefDrafter::reset(self);
    }
    fn observe(&mut self, toks: &[u32]) {
        NgramRefDrafter::observe(self, toks);
    }
    fn extend(&mut self, anchor: u32) -> Vec<u32> {
        NgramRefDrafter::extend(self, &[anchor], MAX_EXTRA)
    }
    fn raw(&self, _anchor: u32) -> Option<PldMatch> {
        self.match_best(&[], MAX_EXTRA)
    }
    fn outcome(&mut self, drafted: usize, accepted: usize) {
        self.observe_pld_outcome(drafted, accepted);
    }
    fn heap(&self) -> usize {
        self.heap_bytes()
    }
}

fn sam() -> PromptLookupDrafter {
    PromptLookupDrafter::new(3).with_sota_guards(&QWEN_NEWLINE_TOKENS, 8, 32)
}
fn ngram() -> NgramRefDrafter {
    NgramRefDrafter::new(&QWEN_NEWLINE_TOKENS, 8, 32)
}

#[derive(Debug, Default)]
struct Stats {
    resp_tokens: usize,
    rounds: usize,
    hit_rounds: usize,
    drafted: usize,
    accepted: usize,
    suffix_sum_capped: usize,
    raw_rounds: usize,
    raw_top1: usize,
    observe_prompt_ns: u128,
    prompt_tokens: usize,
    match_ns: Vec<u64>,
    peak_heap: usize,
}

impl Stats {
    fn pct(&self, q: f64) -> u64 {
        let mut v = self.match_ns.clone();
        v.sort_unstable();
        v.get(((v.len() as f64 - 1.0) * q).round() as usize)
            .copied()
            .unwrap_or(0)
    }
}

/// Greedy replay: each round drafts from the history, accepts the matching prefix of the true
/// continuation, then commits `1 + accepted` true tokens (one target forward per round).
fn replay(d: &mut impl Drafter, prompt: &[u32], response: &[u32], st: &mut Stats) {
    d.reset();
    let t0 = Instant::now();
    d.observe(prompt);
    st.observe_prompt_ns += t0.elapsed().as_nanos();
    st.prompt_tokens += prompt.len();
    st.resp_tokens += response.len();
    let mut anchor = *prompt.last().expect("non-empty prompt");
    let mut idx = 0usize;
    while idx < response.len() {
        let t1 = Instant::now();
        let raw = d.raw(anchor);
        st.match_ns.push(t1.elapsed().as_nanos() as u64);
        if let Some(m) = &raw {
            st.raw_rounds += 1;
            st.raw_top1 += usize::from(m.draft.first() == response.get(idx));
        }
        let ext = d.extend(anchor);
        let accepted = ext
            .iter()
            .zip(&response[idx..])
            .take_while(|(a, b)| a == b)
            .count();
        st.rounds += 1;
        if !ext.is_empty() {
            st.hit_rounds += 1;
            st.drafted += ext.len();
            st.accepted += accepted;
            st.suffix_sum_capped += raw.map_or(0, |m| m.suffix.min(64));
            d.outcome(ext.len(), accepted);
        }
        let step = (1 + accepted).min(response.len() - idx);
        d.observe(&response[idx..idx + step]);
        anchor = response[idx + step - 1];
        idx += step;
    }
    st.peak_heap = st.peak_heap.max(d.heap());
}

/// Lines that each open with one of a few high-frequency 4-grams, followed later by a filler that
/// repeats every 4-gram >= 9 times with unrelated continuations, then the response re-emits the
/// block. The 4-gram index only sees the newest 8 (filler) sites at each line opening.
fn adversarial_trace() -> (Vec<u32>, Vec<u32>) {
    const NL: u32 = 198;
    let grams: [[u32; 4]; 4] = [
        [500, 501, 502, 503],
        [510, 511, 512, 513],
        [520, 521, 522, 523],
        [530, 531, 532, 533],
    ];
    let mut block = Vec::new();
    for line in 0..120u32 {
        block.extend_from_slice(&grams[(line % 4) as usize]);
        block.extend_from_slice(&[10_000 + line * 3, 10_001 + line * 3, NL]);
    }
    let mut prompt = vec![NL];
    prompt.extend_from_slice(&block);
    for rep in 0..10u32 {
        for (g, gram) in grams.iter().enumerate() {
            prompt.push(20_000 + rep * 8 + g as u32);
            prompt.extend_from_slice(gram);
            prompt.extend_from_slice(&[30_000 + rep * 8 + g as u32, NL]);
        }
    }
    prompt.push(NL);
    (prompt, block)
}

#[test]
fn sam_beats_4gram_on_high_frequency_gram_truncation() {
    let (prompt, response) = adversarial_trace();
    let (mut s, mut n) = (Stats::default(), Stats::default());
    replay(&mut sam(), &prompt, &response, &mut s);
    replay(&mut ngram(), &prompt, &response, &mut n);
    println!(
        "adversarial: sam rounds={} accepted={} | 4gram rounds={} accepted={}",
        s.rounds, s.accepted, n.rounds, n.accepted
    );
    assert!(
        s.rounds * 10 <= n.rounds * 8,
        "SAM must cut target rounds >= 20%: sam={} 4gram={}",
        s.rounds,
        n.rounds
    );
    assert!(s.accepted > n.accepted);
}

/// Full-span `suffix` / `crosses_line` (the old index stopped its scan at 64 tokens): verdicts
/// match the old index at the shipped threshold (32) and intentionally differ above 64.
#[test]
fn full_span_suffix_and_crosses_line_beyond_64() {
    const NL: u32 = 198;
    let line: Vec<u32> = (1_000..1_080).collect();
    let mut hist = vec![7, NL];
    hist.extend_from_slice(&line);
    hist.extend_from_slice(&[5_000, 5_001, 8, 9, NL]);
    hist.extend_from_slice(&line);
    let anchor = *hist.last().unwrap();
    let mut new32 = PromptLookupDrafter::new(3).with_sota_guards(&[NL], 8, 32);
    let mut old32 = NgramRefDrafter::new(&[NL], 8, 32);
    let mut new100 = PromptLookupDrafter::new(3).with_sota_guards(&[NL], 8, 100);
    let mut old100 = NgramRefDrafter::new(&[NL], 8, 100);
    for d in [&mut new32, &mut new100] {
        d.observe(&hist);
    }
    for d in [&mut old32, &mut old100] {
        d.observe(&hist);
    }
    let m_new = new32.match_best_sota(&[anchor], 2).expect("sam match");
    let m_old = old32.match_best(&[], 2).expect("4-gram match");
    assert_eq!((m_new.suffix, m_new.crosses_line), (81, true));
    assert_eq!((m_old.suffix, m_old.crosses_line), (64, false));
    assert_eq!(m_new.draft, m_old.draft);
    assert_eq!(new32.extend(&[anchor], 2), vec![5_000, 5_001]);
    assert_eq!(old32.extend(&[anchor], 2), vec![5_000, 5_001]);
    // Threshold above 64: the newline 81 tokens back now counts (intended change).
    assert_eq!(new100.extend(&[anchor], 2), vec![5_000, 5_001]);
    assert!(old100.extend(&[anchor], 2).is_empty());
}

fn bench_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/ref_audit/sam_bench")
}

fn read_pairs(path: &std::path::Path) -> Vec<(Vec<u32>, Vec<u32>)> {
    let bytes = std::fs::read(path).expect("read trace");
    let w: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let (mut i, mut out) = (1usize, Vec::new());
    for _ in 0..w[0] {
        let (pl, rl) = (w[i] as usize, w[i + 1] as usize);
        i += 2;
        out.push((w[i..i + pl].to_vec(), w[i + pl..i + pl + rl].to_vec()));
        i += pl + rl;
    }
    out
}

fn row(name: &str, idx: &str, st: &Stats) {
    let r = st.rounds.max(1) as f64;
    println!(
        "| {name} | {idx} | {} | {:.4} | {:.1}% | {:.1}% | {} | {:.1}% | {:.2} | {:.1}% | {:.1} | {:.2} | {} | {} | {:.1} |",
        st.resp_tokens,
        st.resp_tokens as f64 / r,
        100.0 * st.hit_rounds as f64 / r,
        100.0 * st.raw_rounds as f64 / r,
        st.accepted,
        100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
        st.suffix_sum_capped as f64 / st.hit_rounds.max(1) as f64,
        100.0 * st.raw_top1 as f64 / r,
        st.observe_prompt_ns as f64 / st.prompt_tokens.max(1) as f64,
        st.observe_prompt_ns as f64 / 1e6,
        st.pct(0.5),
        st.pct(0.99),
        st.peak_heap as f64 / 1024.0,
    );
}

#[test]
#[ignore = "benchmark: needs target/ref_audit/sam_bench traces; run with --release --ignored"]
fn sam_bench_real_traces() {
    let mut files: Vec<_> = std::fs::read_dir(bench_dir())
        .map(|it| it.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    files.retain(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("tok_") && n.ends_with(".bin"))
    });
    files.sort();
    println!("| category | index | resp tok | tok/round | guarded hit | raw hit | accepted | accept rate | mean suffix (cap 64) | raw top-1 | observe ns/tok | observe total ms | match p50 ns | match p99 ns | peak heap KiB |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let (mut sum_s, mut sum_n) = (Stats::default(), Stats::default());
    let (mut d_s, mut d_n) = (sam(), ngram());
    for path in files {
        let name = path.file_stem().and_then(|n| n.to_str()).unwrap_or("?")[4..].to_string();
        let (mut s, mut n) = (Stats::default(), Stats::default());
        let mut sign = [0usize; 3];
        for (p, r) in read_pairs(&path) {
            if p.is_empty() || r.is_empty() {
                continue;
            }
            let (rs, rn) = (s.rounds, n.rounds);
            replay(&mut d_s, &p, &r, &mut s);
            replay(&mut d_n, &p, &r, &mut n);
            let (ds, dn) = (s.rounds - rs, n.rounds - rn);
            sign[usize::from(ds >= dn) + usize::from(ds > dn)] += 1;
        }
        row(&name, "4gram", &n);
        row(&name, "sam", &s);
        println!(
            "| {name} | pairs: sam fewer rounds {} / equal {} / more {} |",
            sign[0], sign[1], sign[2]
        );
        for (acc, st) in [(&mut sum_s, s), (&mut sum_n, n)] {
            acc.resp_tokens += st.resp_tokens;
            acc.rounds += st.rounds;
            acc.hit_rounds += st.hit_rounds;
            acc.raw_rounds += st.raw_rounds;
            acc.drafted += st.drafted;
            acc.accepted += st.accepted;
            acc.suffix_sum_capped += st.suffix_sum_capped;
            acc.raw_top1 += st.raw_top1;
            acc.observe_prompt_ns += st.observe_prompt_ns;
            acc.prompt_tokens += st.prompt_tokens;
            acc.match_ns.extend(st.match_ns);
            acc.peak_heap = acc.peak_heap.max(st.peak_heap);
        }
    }
    row("ALL", "4gram", &sum_n);
    row("ALL", "sam", &sum_s);
}

/// Teacher-forced index quality at every response position (independent of replay trajectory
/// and of the guards): raw match coverage, first-token accuracy, and draft-prefix length.
#[test]
#[ignore = "benchmark: needs target/ref_audit/sam_bench traces; run with --release --ignored"]
fn sam_bench_teacher_forced() {
    let mut files: Vec<_> = std::fs::read_dir(bench_dir())
        .map(|it| it.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    files.retain(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("tok_") && n.ends_with(".bin"))
    });
    files.sort();
    println!("| category | positions | raw cov 4gram | raw cov sam | top-1 4gram | top-1 sam | draft-prefix/pos 4gram | sam | sam longer | first token differs | sam right & 4gram wrong | 4gram right & sam wrong | states/tok | edges/tok |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for path in files {
        let name = path.file_stem().and_then(|n| n.to_str()).unwrap_or("?")[4..].to_string();
        let mut c = [0usize; 11];
        let (mut max_hops, mut exhausted, mut ext_queries) = (0usize, 0usize, 0usize);
        let (mut lost_any, mut lost_guarded, mut deepest) = (0usize, 0usize, 0usize);
        let (mut d_s, mut d_n) = (sam(), ngram());
        let (mut st_sum, mut ed_sum, mut tok_sum) = (0usize, 0usize, 0usize);
        for (p, r) in read_pairs(&path) {
            if p.is_empty() || r.is_empty() {
                continue;
            }
            Drafter::reset(&mut d_s);
            Drafter::reset(&mut d_n);
            Drafter::observe(&mut d_s, &p);
            Drafter::observe(&mut d_n, &p);
            for (t, &truth) in r.iter().enumerate() {
                let (ms, mn) = (d_s.raw(0), d_n.raw(0));
                let pre = |m: &Option<PldMatch>| {
                    m.as_ref().map_or(0, |m| {
                        m.draft
                            .iter()
                            .zip(&r[t..])
                            .take_while(|(a, b)| a == b)
                            .count()
                    })
                };
                let first =
                    |m: &Option<PldMatch>| m.as_ref().and_then(|m| m.draft.first().copied());
                let (fs, fnn) = (first(&ms), first(&mn));
                c[0] += 1;
                c[1] += usize::from(mn.is_some());
                c[2] += usize::from(ms.is_some());
                c[3] += usize::from(fnn == Some(truth));
                c[4] += usize::from(fs == Some(truth));
                c[5] += pre(&mn);
                c[6] += pre(&ms);
                c[7] += usize::from(
                    ms.as_ref().map_or(0, |m| m.suffix.min(64))
                        > mn.as_ref().map_or(0, |m| m.suffix),
                );
                c[8] += usize::from(fs.is_some() && fnn.is_some() && fs != fnn);
                c[9] += usize::from(fs == Some(truth) && fnn != Some(truth));
                c[10] += usize::from(fnn == Some(truth) && fs != Some(truth));
                // Engine-shaped queries with drafted `ext`: a right and a wrong first draft.
                let wrong = p[t % p.len()];
                for ext in [&r[t..(t + 2).min(r.len())], &[wrong][..]] {
                    if let Some((_, hops)) = d_s.sota_match_hops(ext) {
                        ext_queries += 1;
                        max_hops = max_hops.max(hops);
                        if hops > super::sam::SuffixAutomaton::MAX_LINK_HOPS {
                            exhausted += 1;
                            let (suffix, deep) = d_s.sota_match_suffix_budget(ext, usize::MAX);
                            deepest = deepest.max(deep);
                            lost_any += usize::from(suffix > 0);
                            lost_guarded += usize::from(suffix >= 8);
                        }
                    }
                }
                Drafter::observe(&mut d_s, &[truth]);
                Drafter::observe(&mut d_n, &[truth]);
            }
            let (st, ed, _) = d_s.sota_counts();
            st_sum += st;
            ed_sum += ed;
            tok_sum += p.len() + r.len();
        }
        let n = c[0].max(1) as f64;
        let pc = |x: usize| 100.0 * x as f64 / n;
        println!(
            "| {name} | {} | {:.2}% | {:.2}% | {:.2}% | {:.2}% | {:.3} | {:.3} | {:.2}% | {:.2}% | {:.2}% | {:.2}% | {:.2} | {:.2} |",
            c[0], pc(c[1]), pc(c[2]), pc(c[3]), pc(c[4]), c[5] as f64 / n, c[6] as f64 / n,
            pc(c[7]), pc(c[8]), pc(c[9]), pc(c[10]),
            st_sum as f64 / tok_sum.max(1) as f64, ed_sum as f64 / tok_sum.max(1) as f64,
        );
        println!(
            "| {name} | ext queries {ext_queries}: max hops {max_hops}, budget exhausted {exhausted}, of which unbounded would hit {lost_any} (suffix >= 8: {lost_guarded}), deepest unbounded walk {deepest} |"
        );
    }
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn sam_bench_observe_scaling() {
    // Real tokens when available (concatenated traces), else a deterministic LCG stream.
    let mut toks: Vec<u32> = Vec::new();
    for cat in ["tok_code_edit.bin", "tok_long_ctx.bin", "tok_real_en.bin"] {
        if let Ok(meta) = std::fs::metadata(bench_dir().join(cat)) {
            if meta.len() > 0 {
                for (p, r) in read_pairs(&bench_dir().join(cat)) {
                    toks.extend(p);
                    toks.extend(r);
                }
            }
        }
    }
    let mut seed = 1u64;
    while toks.len() < 32_768 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        toks.push(((seed >> 33) % 50_000) as u32);
    }
    // Every row includes the shared token history + legacy 3-gram ring; `legacy` is that shared
    // cost alone, so index-only cost = row - legacy. Heap counts index structures only.
    println!("| drafter | tokens | observe ms (median of 7) | ns/token | index heap KiB |");
    println!("|---|---|---|---|---|");
    for n in [8_192usize, 32_768] {
        let slice = &toks[..n];
        let (mut t_s, mut t_n, mut t_l) = (Vec::new(), Vec::new(), Vec::new());
        let (mut d_s, mut d_n) = (sam(), ngram());
        let mut d_l = PromptLookupDrafter::new(3);
        for _ in 0..7 {
            d_l.reset();
            let t0 = Instant::now();
            d_l.observe(slice);
            t_l.push(t0.elapsed().as_secs_f64() * 1e3);
            d_s.reset();
            let t0 = Instant::now();
            d_s.observe(slice);
            t_s.push(t0.elapsed().as_secs_f64() * 1e3);
            d_n.reset();
            let t0 = Instant::now();
            d_n.observe(slice);
            t_n.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        // Fresh drafters give allocation-inclusive cold numbers as the first sample.
        for (name, t, heap) in [
            ("legacy", &mut t_l, 0),
            ("4gram", &mut t_n, Drafter::heap(&d_n)),
            ("sam", &mut t_s, Drafter::heap(&d_s)),
        ] {
            let cold = t[0];
            t.sort_by(f64::total_cmp);
            println!(
                "| {name} | {n} | {:.3} (cold {:.3}) | {:.1} | {:.1} |",
                t[3],
                cold,
                t[3] * 1e6 / n as f64,
                heap as f64 / 1024.0
            );
        }
    }
}
