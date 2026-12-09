//! Real Apple M4 Max Metal silicon falsification tests (`#[ignore]`, macOS only).
//!
//! Enforces non-vacuous per-call prefix hit deltas, non-zero speculative round assertions,
//! both rejection and full-acceptance coverage before `w = 1` serial fallback (M6),
//! NaN-safe logit diffs (m4), and first-occurrence stop-token boundaries (m5).

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use erallm_runtime::{
    sample_logits, BackendLoadSpec, FinishReason, GenerateRequest, GenerationDriver,
    SamplingParams, SplitMix64, StepDevice, StepMode, StepOutput,
};

use super::checked_max_abs_diff;
use crate::backend::spec_runtime::{MetalSpecEnvConfig, SpecWidthPolicy};
use crate::MetalStepDevice;

const PROSE_TEXT: &str = "Explain how a CPU translation lookaside buffer works and why multi-level page tables save memory. Keep it clear and technical.";
const CODE_REPEAT_TEXT: &str = "Copy the following Rust code verbatim, changing only `alpha_limit` to `beta_limit`:\n```rust\npub struct CachePolicy {\n    pub alpha_limit: usize,\n    pub min_prefix_len: usize,\n    pub evict_oldest: bool,\n}\nimpl CachePolicy {\n    pub fn allows(&self, len: usize, bytes: usize) -> bool {\n        len >= self.min_prefix_len && bytes <= self.alpha_limit\n    }\n    pub fn capacity(&self) -> usize {\n        self.alpha_limit\n    }\n}\n```\nOutput only the updated code block.";

fn ckpt_dir() -> PathBuf {
    std::env::var("ERALLM_TEST_METAL_CKPT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(crate::test_assets::qwen4_35b_tier_b()))
}

fn load_vocab(dir: &std::path::Path) -> HashMap<String, u32> {
    let raw = std::fs::read_to_string(dir.join("tokenizer.json")).expect("read tokenizer.json");
    let val: serde_json::Value = serde_json::from_str(&raw).expect("parse tokenizer.json");
    let obj = val["model"]["vocab"].as_object().expect("vocab map");
    obj.iter()
        .filter_map(|(k, v)| v.as_u64().map(|id| (k.clone(), id as u32)))
        .collect()
}

fn encode_bpe_greedy(vocab: &HashMap<String, u32>, text: &str) -> Vec<u32> {
    let mapped: String = text
        .chars()
        .map(|c| match c {
            ' ' => '\u{0120}',
            '\n' => '\u{010A}',
            other => other,
        })
        .collect();
    let chars: Vec<char> = mapped.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let max_end = (i + 24).min(chars.len());
        let mut matched = None;
        for end in (i + 1..=max_end).rev() {
            let piece: String = chars[i..end].iter().collect();
            if let Some(&id) = vocab.get(&piece) {
                matched = Some((end, id));
                break;
            }
        }
        if let Some((end, id)) = matched {
            out.push(id);
            i = end;
        } else {
            out.push(vocab.get("?").copied().unwrap_or(30));
            i += 1;
        }
    }
    out
}

fn build_chat_prompt(vocab: &HashMap<String, u32>, user_text: &str) -> Vec<u32> {
    let mut ids = vec![248045]; // <|im_start|>
    ids.extend(encode_bpe_greedy(vocab, "user\n"));
    ids.extend(encode_bpe_greedy(vocab, user_text));
    ids.push(248046); // <|im_end|>
    ids.extend(encode_bpe_greedy(vocab, "\n"));
    ids.push(248045); // <|im_start|>
    ids.extend(encode_bpe_greedy(vocab, "assistant\n"));
    ids
}

fn make_long_tokens(vocab: &HashMap<String, u32>, min_len: usize) -> Vec<u32> {
    let base = "Modern Apple Silicon unifies CPU and GPU physical memory with high bandwidth. \
                Virtual memory translates page addresses through multi-level radix tables cached \
                in the TLB. Hybrid linear attention models combine recurrent Gated DeltaNet state \
                matrices with periodic full attention layers and sparse token routing.\n";
    let mut text = String::new();
    let mut ids = Vec::new();
    while ids.len() < min_len {
        text.push_str(base);
        ids = encode_bpe_greedy(vocab, &text);
    }
    ids
}

fn open_dev(mtp: bool) -> MetalStepDevice {
    let mut spec = BackendLoadSpec::new(ckpt_dir());
    spec.speculative = if mtp {
        erallm_runtime::SpeculativeMode::Mtp
    } else {
        erallm_runtime::SpeculativeMode::Off
    };
    MetalStepDevice::open(&spec).expect("open MetalStepDevice")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    checked_max_abs_diff(a, b).unwrap_or_else(|e| panic!("max_abs_diff failed: {e}"))
}

fn run_greedy_seq(
    dev: &mut MetalStepDevice,
    prompt: &[u32],
    n_tokens: usize,
) -> (Vec<u32>, f64, f64) {
    dev.reset().unwrap();
    let t_pf = Instant::now();
    let StepOutput::Tokens(first) = dev.prefill_step(prompt, StepMode::Greedy).unwrap() else {
        panic!("expected greedy token");
    };
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    let mut out = first;
    let t_dec = Instant::now();
    while out.len() < n_tokens {
        let last = *out.last().unwrap();
        let StepOutput::Tokens(batch) = dev.decode_step(last, StepMode::Greedy).unwrap() else {
            panic!("expected greedy tokens");
        };
        out.extend_from_slice(&batch);
    }
    out.truncate(n_tokens);
    let dec_secs = t_dec.elapsed().as_secs_f64();
    let dec_toks = n_tokens.saturating_sub(1) as f64;
    (out, pf_ms, dec_toks / dec_secs.max(1e-9))
}

fn meta_u64(dev: &MetalStepDevice, key: &str) -> u64 {
    dev.memory_stats()
        .unwrap()
        .metadata
        .get(key)
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

fn spec_cfg(
    width: SpecWidthPolicy,
    pld: bool,
    gate: bool,
    sampled: bool,
    cache: bool,
) -> MetalSpecEnvConfig {
    MetalSpecEnvConfig {
        width_policy: width,
        enable_pld: pld,
        enable_pld_sota: false,
        enable_pld_first: false,
        enable_gate: gate,
        enable_spec_sampling: sampled,
        enable_prefix_cache: cache,
        prefix_cache_max_bytes: if cache { 512 * 1024 * 1024 } else { 0 },
        min_prefix_len: 16,
        max_mtp_ctx: None,
        round_cost_path: None,
    }
}

fn cfg_m1(cache: bool) -> MetalSpecEnvConfig {
    spec_cfg(SpecWidthPolicy::Fixed(1), false, false, false, cache)
}

fn prefill_logits(dev: &mut MetalStepDevice, ids: &[u32]) -> Vec<f32> {
    dev.reset().unwrap();
    let StepOutput::Logits(lg) = dev.prefill_step(ids, StepMode::Logits).unwrap() else {
        panic!("expected logits");
    };
    lg
}

fn verify_prefix_case(
    dev: &mut MetalStepDevice,
    base: &[u32],
    prefix_len: usize,
    suffix_len: usize,
) {
    let p_short = &base[..prefix_len];
    let p_long = &base[..prefix_len + suffix_len];

    dev.set_spec_env_for_test(cfg_m1(false)).unwrap();
    let (cold_short_toks, cold_short_ms, _) = run_greedy_seq(dev, p_short, 16);
    let cold_short_lg = prefill_logits(dev, p_short);
    let (cold_long_toks, cold_long_ms, _) = run_greedy_seq(dev, p_long, 16);
    let cold_long_lg = prefill_logits(dev, p_long);

    dev.set_spec_env_for_test(cfg_m1(true)).unwrap();
    let (m0, e0, pa0) = (
        meta_u64(dev, "metal_prefix_cache_misses"),
        meta_u64(dev, "metal_prefix_cache_hits_exact"),
        meta_u64(dev, "metal_prefix_cache_hits_partial"),
    );
    let (pop_toks, _, _) = run_greedy_seq(dev, p_short, 16);
    assert_eq!(pop_toks, cold_short_toks, "L={prefix_len} populate parity");
    assert_eq!(meta_u64(dev, "metal_prefix_cache_misses") - m0, 1);

    let (warm_exact_toks, warm_exact_ms, _) = run_greedy_seq(dev, p_short, 16);
    assert_eq!(warm_exact_toks, cold_short_toks);
    assert_eq!(meta_u64(dev, "metal_prefix_cache_hits_exact") - e0, 1);

    let warm_exact_lg = prefill_logits(dev, p_short);
    assert_eq!(meta_u64(dev, "metal_prefix_cache_hits_exact") - e0, 2);
    let exact_dlogits = max_abs_diff(&cold_short_lg, &warm_exact_lg);

    let (warm_part_toks, warm_part_ms, _) = run_greedy_seq(dev, p_long, 16);
    assert_eq!(warm_part_toks, cold_long_toks);
    assert_eq!(meta_u64(dev, "metal_prefix_cache_hits_partial") - pa0, 1);

    let warm_part_lg = prefill_logits(dev, p_long);
    assert_eq!(meta_u64(dev, "metal_prefix_cache_hits_exact") - e0, 3);
    let part_dlogits = max_abs_diff(&cold_long_lg, &warm_part_lg);

    println!(
        "[PREFIX L={prefix_len} suffix={suffix_len}] exact: cold={cold_short_ms:.2}ms warm={warm_exact_ms:.2}ms ({:.2}x) max|dlogits|={exact_dlogits:.3e} | partial: cold={cold_long_ms:.2}ms warm={warm_part_ms:.2}ms ({:.2}x) max|dlogits|={part_dlogits:.3e}",
        cold_short_ms / warm_exact_ms.max(1e-3),
        cold_long_ms / warm_part_ms.max(1e-3),
    );
    assert!(
        exact_dlogits <= 1e-4,
        "exact hit max|dlogits|={exact_dlogits}"
    );
    let same_pf = suffix_len > 6 && (prefix_len.is_multiple_of(256) || prefix_len % 256 > 6);
    let part_tol = if same_pf {
        1e-4
    } else if suffix_len > 6 {
        0.05
    } else {
        0.5
    };
    assert!(
        part_dlogits <= part_tol,
        "partial hit max|dlogits|={part_dlogits} > {part_tol}"
    );
}

fn verify_greedy_or_mma_tie(
    dev: &mut MetalStepDevice,
    prompt: &[u32],
    toks: &[u32],
    ref_toks: &[u32],
    label: &str,
) {
    let Some(idx) = toks.iter().zip(ref_toks).position(|(a, b)| a != b) else {
        return;
    };
    let mut prefix = prompt.to_vec();
    prefix.extend_from_slice(&ref_toks[..idx]);
    let lg = prefill_logits(dev, &prefix);
    let pf_top = lg
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap();
    let margin = (lg[toks[idx] as usize] - lg[ref_toks[idx] as usize]).abs();
    println!(
        "[MMA_TIE {label}] idx={idx} m1={} spec={} prefill_mma={} |dlogit|={margin:.4}",
        ref_toks[idx], toks[idx], pf_top
    );
    assert_eq!(toks[idx], pf_top, "{label} idx={idx} state drift");
    assert!(margin < 0.25, "{label} idx={idx} margin={margin}");
}

#[test]
#[ignore = "Requires local Apple M4 Max Metal silicon and Qwen4-35B checkpoint"]
fn m4_falsify_prefix_cache_parity_and_ttft() {
    let vocab = load_vocab(&ckpt_dir());
    let long_ids = make_long_tokens(&vocab, 600);
    let mut dev = open_dev(true);
    verify_prefix_case(&mut dev, &long_ids, 129, 32);
    verify_prefix_case(&mut dev, &long_ids, 129, 7);
    verify_prefix_case(&mut dev, &long_ids, 129, 4);
    verify_prefix_case(&mut dev, &long_ids, 513, 32);
}

fn run_abba_greedy(
    dev: &mut MetalStepDevice,
    label: &str,
    prompt: &[u32],
    n_tokens: usize,
    ref_toks: &[u32],
) {
    let cfg_a = spec_cfg(SpecWidthPolicy::Fixed(3), false, false, false, false);
    let cfg_b = spec_cfg(SpecWidthPolicy::Auto, true, true, false, false);
    let (mut a_tps, mut b_tps) = (Vec::new(), Vec::new());
    let (mut a_acc, mut b_acc) = (0.0f64, 0.0f64);
    for (tag, cfg) in [
        ("A1", cfg_a.clone()),
        ("B1", cfg_b.clone()),
        ("B2", cfg_b),
        ("A2", cfg_a),
    ] {
        dev.set_spec_env_for_test(cfg).unwrap();
        if tag.starts_with('B') {
            let _ = run_greedy_seq(dev, prompt, 24);
        }
        let s0 = meta_u64(dev, "metal_spec_steps");
        let a0 = meta_u64(dev, "metal_spec_accepted_tokens");
        let ser0 = meta_u64(dev, "metal_serial_steps");
        let (toks, _, tps) = run_greedy_seq(dev, prompt, n_tokens);
        let steps = meta_u64(dev, "metal_spec_steps").saturating_sub(s0);
        assert!(steps >= 1, "expected >=1 spec round on {label} {tag}");
        let acc =
            meta_u64(dev, "metal_spec_accepted_tokens").saturating_sub(a0) as f64 / steps as f64;
        let ser = meta_u64(dev, "metal_serial_steps").saturating_sub(ser0);
        println!(
            "[GREEDY {label} {tag}] tok/s={tps:.2} avg_acc={acc:.2} steps={steps} serial={ser}"
        );
        if tag.starts_with('A') {
            assert_eq!(toks, ref_toks, "greedy parity failed on {label} {tag}");
            a_tps.push(tps);
            a_acc += acc * 0.5;
        } else {
            verify_greedy_or_mma_tie(dev, prompt, &toks, ref_toks, &format!("{label} {tag}"));
            b_tps.push(tps);
            b_acc += acc * 0.5;
        }
    }
    let (ma, mb) = (0.5 * (a_tps[0] + a_tps[1]), 0.5 * (b_tps[0] + b_tps[1]));
    println!(
        "[ABBA {label}] baseline_M3={ma:.2} (acc={a_acc:.2}) | unified_MxDc={mb:.2} (acc={b_acc:.2}) | ratio={:.3}x",
        mb / ma.max(1e-9)
    );
}

#[test]
#[ignore = "Requires local Apple M4 Max Metal silicon and Qwen4-35B checkpoint"]
fn m4_falsify_greedy_spec_parity_and_abba() {
    let vocab = load_vocab(&ckpt_dir());
    let prose = build_chat_prompt(&vocab, PROSE_TEXT);
    let code_repeat = build_chat_prompt(&vocab, CODE_REPEAT_TEXT);
    let n_toks = 64;

    let mut dev = open_dev(true);
    dev.set_spec_env_for_test(cfg_m1(false)).unwrap();
    let (prose_ref, _, prose_m1) = run_greedy_seq(&mut dev, &prose, n_toks);
    let (code_ref, _, code_m1) = run_greedy_seq(&mut dev, &code_repeat, n_toks);
    println!("[M1 BASELINE] prose={prose_m1:.2} tok/s | code_repeat={code_m1:.2} tok/s");
    run_abba_greedy(&mut dev, "prose", &prose, n_toks, &prose_ref);
    run_abba_greedy(&mut dev, "code_repeat", &code_repeat, n_toks, &code_ref);
    drop(dev);

    let mut pld_dev = open_dev(false);
    pld_dev
        .set_spec_env_for_test(spec_cfg(SpecWidthPolicy::Auto, true, false, false, false))
        .unwrap();
    let (pld_toks, _, pld_tps) = run_greedy_seq(&mut pld_dev, &code_repeat, n_toks);
    let pld_steps = meta_u64(&pld_dev, "metal_spec_steps");
    assert!(
        pld_steps >= 1,
        "pure PLD must execute >=1 spec step on code_repeat"
    );
    let pld_acc = meta_u64(&pld_dev, "metal_spec_accepted_tokens") as f64 / pld_steps as f64;
    println!("[PURE_PLD code_repeat] tok/s={pld_tps:.2} steps={pld_steps} avg_acc={pld_acc:.2}");
    verify_greedy_or_mma_tie(&mut pld_dev, &code_repeat, &pld_toks, &code_ref, "pure_pld");
}

struct SampledRunStats {
    tokens: Vec<u32>,
    tok_s: f64,
    /// Per-round `(verify_width, emitted_len)` pairs with empty `stop_ids` (M6).
    rounds: Vec<(usize, usize)>,
}

fn run_sampled_direct(
    dev: &mut MetalStepDevice,
    prompt: &[u32],
    temp: f32,
    top_p: f32,
    seed: u64,
    n_tokens: usize,
) -> SampledRunStats {
    let mut rng = SplitMix64::from_seed(seed);
    let lg0 = prefill_logits(dev, prompt);
    let t0 = sample_logits(&lg0, temp, top_p, &mut rng).unwrap();
    let mut out = vec![t0];
    let mut rounds = Vec::new();
    let t_dec = Instant::now();
    while out.len() < n_tokens {
        let last = *out.last().unwrap();
        let rem = n_tokens - out.len();
        if rem > 1 {
            if let Some(batch) = dev
                .decode_spec_sampled_step(last, temp, top_p, rem, &[], &mut rng)
                .unwrap()
            {
                let verify_w = meta_u64(dev, "metal_last_sampled_verify_width") as usize;
                assert!(
                    verify_w >= 2 && (1..=verify_w).contains(&batch.len()),
                    "invalid sampled verify round (verify_w={verify_w}, emitted={})",
                    batch.len()
                );
                rounds.push((verify_w, batch.len()));
                out.extend_from_slice(&batch);
                continue;
            }
        }
        let StepOutput::Logits(lg) = dev.decode_step(last, StepMode::Logits).unwrap() else {
            panic!("expected logits");
        };
        out.push(sample_logits(&lg, temp, top_p, &mut rng).unwrap());
    }
    out.truncate(n_tokens);
    let tok_s = (n_tokens.saturating_sub(1) as f64) / t_dec.elapsed().as_secs_f64().max(1e-9);
    SampledRunStats {
        tokens: out,
        tok_s,
        rounds,
    }
}

fn check_sampled_temp(
    dev: &mut MetalStepDevice,
    prompt: &[u32],
    temp: f32,
    top_p: f32,
    seed: u64,
    n_tokens: usize,
) -> SampledRunStats {
    dev.set_spec_env_for_test(spec_cfg(SpecWidthPolicy::Auto, true, false, true, false))
        .unwrap();
    let s0 = meta_u64(dev, "metal_sampled_spec_steps");
    let t0 = meta_u64(dev, "metal_sampled_spec_tokens");
    let r1 = run_sampled_direct(dev, prompt, temp, top_p, seed, n_tokens);
    let steps = meta_u64(dev, "metal_sampled_spec_steps").saturating_sub(s0);
    assert!(
        steps >= 1,
        "sampled spec must execute >=1 multi-row round at T={temp}"
    );
    let acc = meta_u64(dev, "metal_sampled_spec_tokens").saturating_sub(t0) as f64 / steps as f64;
    let r2 = run_sampled_direct(dev, prompt, temp, top_p, seed, n_tokens);
    assert_eq!(
        r1.tokens, r2.tokens,
        "sampled determinism failed at T={temp}"
    );

    dev.set_spec_env_for_test(spec_cfg(SpecWidthPolicy::Auto, true, false, false, false))
        .unwrap();
    let ser1 = run_sampled_direct(dev, prompt, temp, top_p, seed, n_tokens);
    let ser2 = run_sampled_direct(dev, prompt, temp, top_p, seed, n_tokens);
    let spec_mean = 0.5 * (r1.tok_s + r2.tok_s);
    let ser_mean = 0.5 * (ser1.tok_s + ser2.tok_s);
    println!(
        "[SAMPLED T={temp} top_p={top_p}] det=PASS spec={spec_mean:.2} (acc={acc:.2}, steps={steps}) | serial={ser_mean:.2} | speedup={:.2}x",
        spec_mean / ser_mean.max(1e-9)
    );
    r1
}

fn verify_sampled_fallback_and_driver(dev: MetalStepDevice, prompt: &[u32]) {
    let mut dev = dev;
    dev.set_spec_env_for_test(spec_cfg(SpecWidthPolicy::Auto, true, false, true, false))
        .unwrap();
    let s0 = meta_u64(&dev, "metal_sampled_spec_steps");
    let mut rng = SplitMix64::from_seed(77);
    let lg0 = prefill_logits(&mut dev, prompt);
    let mut emitted = vec![sample_logits(&lg0, 0.7, 0.9, &mut rng).unwrap()];
    // Execute pure multi-row sampled rounds until >= 15 tokens so the w=1 fallback below
    // IMMEDIATELY follows a real multi-row speculative sampled round (M6).
    while emitted.len() < 15 {
        let last = *emitted.last().unwrap();
        let b = dev
            .decode_spec_sampled_step(last, 0.7, 0.9, 6, &[], &mut rng)
            .unwrap()
            .expect("multi-row sampled step must execute");
        emitted.extend_from_slice(&b);
    }
    let spec_rounds = meta_u64(&dev, "metal_sampled_spec_steps").saturating_sub(s0);
    assert!(
        spec_rounds >= 1,
        "expected >=1 real sampled spec round before w=1 fallback"
    );
    let StepOutput::Logits(lg_serial) = dev
        .decode_step(*emitted.last().unwrap(), StepMode::Logits)
        .unwrap()
    else {
        panic!("logits");
    };
    let mut full_seq = prompt.to_vec();
    full_seq.extend_from_slice(&emitted);
    let lg_fresh = prefill_logits(&mut dev, &full_seq);
    let fallback_d = max_abs_diff(&lg_serial, &lg_fresh);
    println!("[SAMPLED FALLBACK] rounds={spec_rounds} max|dlogits|={fallback_d:.3e}");
    assert!(fallback_d < 0.05, "GDN drift on w=1 fallback: {fallback_d}");

    // End-to-end GenerationDriver: determinism, max_emit=17, and first-occurrence stop_ids (m5).
    let driver = GenerationDriver::new(Box::new(dev));
    let mut sampling = SamplingParams::default();
    sampling.max_tokens = 17;
    sampling.temperature = 0.7;
    sampling.top_p = 0.9;
    sampling.rng_seed = 2026;
    sampling.ignore_eos = true;
    let req1 = GenerateRequest::new(prompt.to_vec(), sampling);
    let out1 = driver.generate_stream(&req1, &mut |_| true).unwrap();
    let out2 = driver.generate_stream(&req1, &mut |_| true).unwrap();
    assert_eq!(out1.generated_ids, out2.generated_ids);
    assert_eq!(out1.generated_ids.len(), 17);
    assert_eq!(out1.finish_reason, FinishReason::Length);

    let stop_tok = out1.generated_ids[10];
    let first_stop_idx = out1
        .generated_ids
        .iter()
        .position(|&t| t == stop_tok)
        .expect("stop token must exist");
    let mut req_stop = req1;
    req_stop.sampling.ignore_eos = false;
    req_stop.sampling.stop_ids = vec![stop_tok];
    let out_stop = driver.generate_stream(&req_stop, &mut |_| true).unwrap();
    assert_eq!(out_stop.finish_reason, FinishReason::Stop);
    assert_eq!(out_stop.generated_ids, out1.generated_ids[..first_stop_idx]);
    println!("[DRIVER] max_emit=17 det=PASS stop_first_idx={first_stop_idx} PASS");
}

#[test]
#[ignore = "Requires local Apple M4 Max Metal silicon and Qwen4-35B checkpoint"]
fn m4_falsify_sampled_spec_determinism_and_throughput() {
    let vocab = load_vocab(&ckpt_dir());
    let prose = build_chat_prompt(&vocab, PROSE_TEXT);
    let mut dev = open_dev(true);

    let r07 = check_sampled_temp(&mut dev, &prose, 0.7, 0.9, 42, 64);
    let r12 = check_sampled_temp(&mut dev, &prose, 1.2, 0.95, 1337, 64);
    // M6: With empty stop_ids, assert BOTH true full-acceptance bonus (`emitted_len == verify_width`)
    // AND true rejection (`emitted_len < verify_width`) across the multi-row sampled rounds.
    let all_rounds: Vec<(usize, usize)> = r07.rounds.iter().chain(&r12.rounds).copied().collect();
    let saw_reject = all_rounds.iter().any(|&(w, emitted)| emitted < w);
    let saw_full = all_rounds.iter().any(|&(w, emitted)| emitted == w);
    assert!(
        saw_reject && saw_full,
        "expected both rejection (emitted < w) and full-acceptance bonus (emitted == w): rounds={all_rounds:?}"
    );

    dev.set_spec_env_for_test(cfg_m1(false)).unwrap();
    let (greedy_ref, _, _) = run_greedy_seq(&mut dev, &prose, 32);
    dev.set_spec_env_for_test(spec_cfg(SpecWidthPolicy::Auto, true, false, true, false))
        .unwrap();
    let t0_run = run_sampled_direct(&mut dev, &prose, 0.0, 1.0, 99, 32);
    assert_eq!(
        t0_run.tokens, greedy_ref,
        "T=0.0 sampled spec must match greedy"
    );

    verify_sampled_fallback_and_driver(dev, &prose);
}

fn check_clean_partial(dev: &mut MetalStepDevice, ids: &[u32], plen: usize, slen: usize) {
    dev.set_spec_env_for_test(cfg_m1(false)).unwrap();
    let cold_lg = prefill_logits(dev, &ids[..plen + slen]);
    let (cold_toks, _, _) = run_greedy_seq(dev, &ids[..plen + slen], 8);
    dev.set_spec_env_for_test(cfg_m1(true)).unwrap();
    let _ = prefill_logits(dev, &ids[..plen]);
    let p0 = meta_u64(dev, "metal_prefix_cache_hits_partial");
    let warm_lg = prefill_logits(dev, &ids[..plen + slen]);
    assert_eq!(meta_u64(dev, "metal_prefix_cache_hits_partial") - p0, 1);
    let d = max_abs_diff(&cold_lg, &warm_lg);
    let (warm_toks, _, _) = run_greedy_seq(dev, &ids[..plen + slen], 8);
    println!(
        "[MIN_PREFIX L={plen} suffix={slen}] max|dlogits|={d:.3e} greedy8={}",
        warm_toks == cold_toks
    );
    assert_eq!(warm_toks, cold_toks);
    let same_pf = slen > 6 && (plen.is_multiple_of(256) || plen % 256 > 6);
    let tol = if same_pf {
        1e-4
    } else if slen > 6 {
        0.05
    } else {
        0.5
    };
    assert!(d <= tol, "L={plen} suffix={slen} max|dlogits|={d} > {tol}");
}

#[test]
#[ignore = "Minimal M4 Max parity check for prefix cache and MxDc width fixes"]
fn m4_parity_repro_minimal() {
    let vocab = load_vocab(&ckpt_dir());
    let long_ids = make_long_tokens(&vocab, 600);
    let prose = build_chat_prompt(&vocab, PROSE_TEXT);
    let code_repeat = build_chat_prompt(&vocab, CODE_REPEAT_TEXT);
    let mut dev = open_dev(true);

    for (plen, slen) in [(129usize, 7usize), (129, 4), (513, 8), (519, 8)] {
        check_clean_partial(&mut dev, &long_ids, plen, slen);
    }

    dev.set_spec_env_for_test(cfg_m1(false)).unwrap();
    let (p_m1, _, _) = run_greedy_seq(&mut dev, &prose, 32);
    dev.set_spec_env_for_test(spec_cfg(
        SpecWidthPolicy::Fixed(3),
        false,
        false,
        false,
        false,
    ))
    .unwrap();
    let (p_f3, _, _) = run_greedy_seq(&mut dev, &prose, 32);
    let (f3_steps, f3_acc) = (
        meta_u64(&dev, "metal_spec_steps"),
        meta_u64(&dev, "metal_spec_accepted_tokens"),
    );
    dev.set_spec_env_for_test(spec_cfg(SpecWidthPolicy::Auto, true, false, false, false))
        .unwrap();
    let (p_auto, _, _) = run_greedy_seq(&mut dev, &prose, 32);
    let (au_steps, au_acc, au_ser) = (
        meta_u64(&dev, "metal_spec_steps"),
        meta_u64(&dev, "metal_spec_accepted_tokens"),
        meta_u64(&dev, "metal_serial_steps"),
    );
    assert!(f3_steps >= 1 && au_steps >= 1);
    assert_eq!(p_f3, p_m1);
    assert_eq!(p_auto, p_m1);
    assert_eq!(au_ser, 0);
    assert!(au_acc * f3_steps >= f3_acc * au_steps);

    dev.set_spec_env_for_test(cfg_m1(false)).unwrap();
    let (c_m1, _, _) = run_greedy_seq(&mut dev, &code_repeat, 32);
    dev.set_spec_env_for_test(spec_cfg(
        SpecWidthPolicy::Fixed(3),
        false,
        false,
        false,
        false,
    ))
    .unwrap();
    let (c_f3, _, _) = run_greedy_seq(&mut dev, &code_repeat, 32);
    assert_eq!(c_f3, c_m1);
    dev.set_spec_env_for_test(spec_cfg(SpecWidthPolicy::Auto, true, false, false, false))
        .unwrap();
    let (c_auto, _, _) = run_greedy_seq(&mut dev, &code_repeat, 32);
    assert!(meta_u64(&dev, "metal_spec_steps") >= 1);
    verify_greedy_or_mma_tie(&mut dev, &code_repeat, &c_auto, &c_m1, "min_code_auto");
}
