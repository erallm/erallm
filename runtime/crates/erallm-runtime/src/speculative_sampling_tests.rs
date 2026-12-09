use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::*;

fn analytical_point_mass_marginal(target_p: &[f64], draft: u32) -> Vec<f64> {
    let (alpha, residual) =
        exact_acceptance_and_residual(target_p, DraftProposal::PointMass { token: draft })
            .expect("exact_acceptance_and_residual point mass");
    let mut out = vec![0.0f64; target_p.len()];
    out[draft as usize] += alpha;
    if !residual.is_empty() {
        let rej = 1.0 - alpha;
        for (slot, &r) in out.iter_mut().zip(residual.iter()) {
            *slot += rej * r;
        }
    }
    out
}

fn analytical_general_proposal_marginal(target_p: &[f64], q: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; target_p.len()];
    for (d, &q_d) in q.iter().enumerate() {
        if q_d <= 0.0 {
            continue;
        }
        let (alpha, residual) = exact_acceptance_and_residual(
            target_p,
            DraftProposal::Distribution {
                token: d as u32,
                probs: q,
            },
        )
        .expect("exact_acceptance_and_residual distribution");
        out[d] += q_d * alpha;
        if !residual.is_empty() {
            let rej = q_d * (1.0 - alpha);
            for (slot, &r) in out.iter_mut().zip(residual.iter()) {
                *slot += rej * r;
            }
        }
    }
    out
}

fn assert_probs_close(got: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(got.len(), expected.len(), "{ctx}: len mismatch");
    let sum_got: f64 = got.iter().sum();
    assert!(
        (sum_got - 1.0).abs() <= tol,
        "{ctx}: got sum {sum_got} != 1.0"
    );
    for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (g - e).abs() <= tol,
            "{ctx}: token {idx} got={g:.12} expected={e:.12} diff={:.3e} > tol={tol:.1e}",
            (g - e).abs()
        );
    }
}

#[test]
fn target_probs_matches_sampler_ties_top_p_and_non_finite_edges() {
    // Tied logits: top_p=0.55 must pick lowest token IDs in deterministic ascending order.
    let tied = [1.0f32, 2.0, 2.0, 2.0, -5.0];
    let p_tied = target_probs(&tied, 1.0, 0.55).expect("tied top_p");
    assert!(p_tied[1] > 0.0 && p_tied[2] > 0.0);
    assert_eq!(p_tied[3], 0.0);
    assert_eq!(p_tied[0], 0.0);
    assert_eq!(p_tied[4], 0.0);
    assert!((p_tied[1] - 0.5).abs() < 1e-12 && (p_tied[2] - 0.5).abs() < 1e-12);

    // Cross-check against sampler::sample_logits support on 500 draws.
    let mut rng = SplitMix64::from_seed(12345);
    for _ in 0..500 {
        let tok = sample_logits(&tied, 1.0, 0.55, &mut rng).expect("sample_logits");
        assert!(
            tok == 1 || tok == 2,
            "unexpected token {tok} outside nucleus"
        );
    }

    // Non-finite logits: +Inf, -Inf, NaN ignored; finite values keep exact softmax.
    let mixed = [f32::NAN, f32::INFINITY, 1.0, 1.0, f32::NEG_INFINITY];
    let p_mixed = target_probs(&mixed, 1.0, 1.0).expect("mixed non-finite");
    assert_probs_close(&p_mixed, &[0.0, 0.0, 0.5, 0.5, 0.0], 1e-12, "mixed");

    // All non-finite -> deterministic point mass on token 0 (matches sampler.rs).
    let all_bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let p_bad = target_probs(&all_bad, 0.8, 0.9).expect("all non-finite");
    assert_probs_close(&p_bad, &[1.0, 0.0, 0.0], 1e-12, "all_non_finite");

    // temperature <= 1e-6 -> exact point mass at argmax (lowest-ID tie-break).
    let p_greedy = target_probs(&tied, 0.0, 0.5).expect("greedy");
    assert_probs_close(&p_greedy, &[0.0, 1.0, 0.0, 0.0, 0.0], 1e-12, "greedy");
}

#[test]
fn analytical_exactness_point_mass_and_general_proposals_across_all_regimes() {
    let logit_cases: &[(&str, Vec<f32>)] = &[
        ("skewed", vec![2.4, 1.1, 0.2, -0.7, -2.0, -5.0]),
        ("tied", vec![1.5, 1.5, 1.5, 0.0, -3.0, -3.0]),
        ("peaked", vec![-80.0, 40.0, -80.0, -80.0, -80.0, -80.0]),
        (
            "non_finite",
            vec![f32::NAN, 1.2, f32::INFINITY, 0.4, f32::NEG_INFINITY, -0.3],
        ),
        ("all_nan", vec![f32::NAN; 6]),
    ];
    let temps = [0.0f32, 1e-5, 0.05, 0.7, 1.0, 2.5];
    let top_ps = [0.01f32, 0.5, 0.85, 1.0];

    let proposal_qs: &[(&str, [f64; 6])] = &[
        ("uniform", [1.0 / 6.0; 6]),
        ("front_heavy", [0.7, 0.2, 0.05, 0.03, 0.01, 0.01]),
        ("sparse_tail", [0.0, 0.0, 0.0, 0.0, 0.4, 0.6]),
        ("two_point", [0.0, 0.5, 0.5, 0.0, 0.0, 0.0]),
    ];

    for (name, logits) in logit_cases {
        for &temp in &temps {
            for &top_p in &top_ps {
                let p = target_probs(logits, temp, top_p).expect("target_probs");
                // 1. Point-mass draft for EVERY possible draft token (covers p(d)=0, p(d)=1, 0<p(d)<1).
                for d in 0..logits.len() as u32 {
                    let got = analytical_point_mass_marginal(&p, d);
                    assert_probs_close(
                        &got,
                        &p,
                        1e-12,
                        &format!("point_mass {name} T={temp} top_p={top_p} d={d}"),
                    );
                }
                // 2. General proposal distributions q (including q == p!).
                let got_same = analytical_general_proposal_marginal(&p, &p);
                assert_probs_close(
                    &got_same,
                    &p,
                    1e-12,
                    &format!("q==p {name} T={temp} top_p={top_p}"),
                );
                for (q_name, q) in proposal_qs {
                    let got = analytical_general_proposal_marginal(&p, q);
                    assert_probs_close(
                        &got,
                        &p,
                        1e-12,
                        &format!("q={q_name} {name} T={temp} top_p={top_p}"),
                    );
                }
            }
        }
    }
}

/// Exact prefix-dependent target logits for a 3-token autoregressive model.
fn synthetic_ar_logits(prefix: &[u32]) -> [f32; 3] {
    let mut h = 0x517c_c1b7u32;
    for &t in prefix {
        h = h.wrapping_mul(31).wrapping_add(t + 7);
    }
    [
        ((h & 15) as f32) * 0.18 - 0.8,
        (((h >> 4) & 15) as f32) * 0.18 - 0.8,
        (((h >> 8) & 15) as f32) * 0.18 - 0.8,
    ]
}

/// Deterministic prefix-measurable drafter (not necessarily argmax).
fn synthetic_drafter(prefix: &[u32]) -> u32 {
    let sum: u32 = prefix.iter().copied().sum();
    (sum + prefix.len() as u32) % 3
}

/// Exact analytical joint probability distribution of generating `horizon` tokens using
/// `k`-draft point-mass speculative rejection sampling rounds (accept prefix + correction/bonus).
fn analytical_multistep_joint(
    k: usize,
    horizon: usize,
    temperature: f32,
    top_p: f32,
) -> Vec<(Vec<u32>, f64)> {
    fn recurse(
        prefix: &mut Vec<u32>,
        prob: f64,
        k: usize,
        horizon: usize,
        temperature: f32,
        top_p: f32,
        out: &mut Vec<(Vec<u32>, f64)>,
    ) {
        if prefix.len() >= horizon {
            out.push((prefix[..horizon].to_vec(), prob));
            return;
        }
        // Build deterministic k-step draft chain conditioned ONLY on current committed `prefix`.
        let mut drafts = Vec::with_capacity(k);
        let mut virt = prefix.clone();
        for _ in 0..k {
            let d = synthetic_drafter(&virt);
            drafts.push(d);
            virt.push(d);
        }

        // Branch across accept-j-then-reject (j in 0..k) and accept-all-k-then-bonus.
        let mut accept_chain_prob = prob;
        let base_len = prefix.len();
        for (j, &d) in drafts.iter().enumerate() {
            let logits = synthetic_ar_logits(prefix);
            let p = target_probs(&logits, temperature, top_p).expect("ar target_probs");
            let (alpha, residual) =
                exact_acceptance_and_residual(&p, DraftProposal::PointMass { token: d })
                    .expect("ar accept/residual");

            // Rejection branch at step j: emit residual token `x != d` and start next round.
            if !residual.is_empty() && (1.0 - alpha) > 0.0 {
                let rej_prob = accept_chain_prob * (1.0 - alpha);
                for (x, &rx) in residual.iter().enumerate() {
                    if rx > 0.0 {
                        prefix.push(x as u32);
                        recurse(prefix, rej_prob * rx, k, horizon, temperature, top_p, out);
                        prefix.pop();
                    }
                }
            }

            // Accept branch at step j: append draft `d` and continue within this round.
            accept_chain_prob *= alpha;
            if accept_chain_prob == 0.0 {
                prefix.truncate(base_len);
                return;
            }
            prefix.push(d);
            if j + 1 == k {
                // Bonus token from row k.
                let bonus_logits = synthetic_ar_logits(prefix);
                let pb = target_probs(&bonus_logits, temperature, top_p).expect("bonus probs");
                for (x, &px) in pb.iter().enumerate() {
                    if px > 0.0 {
                        prefix.push(x as u32);
                        recurse(
                            prefix,
                            accept_chain_prob * px,
                            k,
                            horizon,
                            temperature,
                            top_p,
                            out,
                        );
                        prefix.pop();
                    }
                }
            }
        }
        prefix.truncate(base_len);
    }

    let mut raw = Vec::new();
    let mut prefix = Vec::new();
    recurse(&mut prefix, 1.0, k, horizon, temperature, top_p, &mut raw);
    // Aggregate probabilities per unique sequence of length `horizon`.
    let mut merged: std::collections::BTreeMap<Vec<u32>, f64> = std::collections::BTreeMap::new();
    for (seq, p) in raw {
        *merged.entry(seq).or_insert(0.0) += p;
    }
    merged.into_iter().collect()
}

#[test]
fn analytical_multistep_joint_distribution_exact_for_k_1_to_5() {
    let horizon = 3usize;
    let temp = 0.85f32;
    let top_p = 0.9f32;

    // Ground-truth autoregressive joint probability of all 3^3 = 27 sequences.
    let mut exact_joint: std::collections::BTreeMap<Vec<u32>, f64> =
        std::collections::BTreeMap::new();
    for a in 0..3u32 {
        let p0 = target_probs(&synthetic_ar_logits(&[]), temp, top_p).unwrap();
        for b in 0..3u32 {
            let p1 = target_probs(&synthetic_ar_logits(&[a]), temp, top_p).unwrap();
            for c in 0..3u32 {
                let p2 = target_probs(&synthetic_ar_logits(&[a, b]), temp, top_p).unwrap();
                exact_joint.insert(
                    vec![a, b, c],
                    p0[a as usize] * p1[b as usize] * p2[c as usize],
                );
            }
        }
    }

    for k in 1..=5 {
        let spec_joint = analytical_multistep_joint(k, horizon, temp, top_p);
        let mut total_prob = 0.0;
        for (seq, &expected_p) in &exact_joint {
            let got_p = spec_joint
                .iter()
                .find_map(|(s, p)| (s == seq).then_some(*p))
                .unwrap_or(0.0);
            total_prob += got_p;
            assert!(
                (got_p - expected_p).abs() < 1e-12,
                "k={k} seq={seq:?}: got={got_p:.12} expected={expected_p:.12}"
            );
        }
        assert!((total_prob - 1.0).abs() < 1e-12);
    }
}

#[test]
fn deterministic_draft_with_ungrounded_scalar_q_breaks_exactness_regression() {
    // Regression proof: for a deterministic draft `d`, only `q(d) = 1.0` (`PointMass`) preserves `p`.
    // Using an approximate scalar `p_hat = 0.5` as `q(d)` inflates `P(X = d)` from 0.4 to 0.8!
    let p = [0.4f64, 0.35, 0.25];
    let exact = analytical_point_mass_marginal(&p, 0);
    assert_probs_close(&exact, &p, 1e-12, "point_mass_exact");

    let wrong_alpha = (p[0] / 0.5f64).min(1.0);
    assert!((wrong_alpha - 0.8).abs() < 1e-12);
    assert!((wrong_alpha - p[0]).abs() > 0.39);
}

#[test]
fn live_speculative_rejection_sample_edges_determinism_and_validation() {
    // 1. p(d) == 0 is NEVER accepted; p(d) == 1 is ALWAYS accepted across k=1..=5.
    let logits_p0 = [f32::NEG_INFINITY, 2.0, 1.0, 0.0];
    let mut rng = SplitMix64::from_seed(77);
    for _ in 0..2_000 {
        let flat = [logits_p0, logits_p0].concat();
        let out = speculative_rejection_sample_point_mass(&[0], &flat, 4, 1.0, 1.0, &mut rng)
            .expect("p(d)=0");
        assert_eq!(out.accepted_drafts, 0);
        assert_eq!(out.tokens.len(), 1);
        assert_ne!(out.tokens[0], 0);
    }

    let logits_p1 = [-100.0f32, 100.0, -100.0, -100.0];
    let logits_bonus = [-100.0f32, -100.0, 100.0, -100.0];
    for k in 1..=5 {
        let drafts = vec![1u32; k];
        let mut flat = Vec::with_capacity((k + 1) * 4);
        for _ in 0..k {
            flat.extend_from_slice(&logits_p1);
        }
        flat.extend_from_slice(&logits_bonus);
        let out = speculative_rejection_sample_point_mass(&drafts, &flat, 4, 0.8, 0.9, &mut rng)
            .expect("p(d)=1");
        assert_eq!(out.accepted_drafts, k);
        let mut expected = vec![1u32; k];
        expected.push(2u32);
        assert_eq!(out.tokens, expected);
    }

    // 2. Deterministic SplitMix64 reproducibility (same seed -> bit-exact sequence).
    let row = [1.2f32, 0.8, 0.1, -0.6];
    let flat = [row, row, row, row].concat();
    let mut rng_a = SplitMix64::from_seed(9001);
    let mut rng_b = SplitMix64::from_seed(9001);
    let out_a = speculative_rejection_sample_point_mass(&[0, 1, 2], &flat, 4, 0.9, 0.9, &mut rng_a)
        .expect("run a");
    let out_b = speculative_rejection_sample_point_mass(&[0, 1, 2], &flat, 4, 0.9, 0.9, &mut rng_b)
        .expect("run b");
    assert_eq!(out_a, out_b);

    // 3. Validation error paths.
    let mut rng_v = SplitMix64::from_seed(1);
    assert!(speculative_rejection_sample_point_mass(&[0], &row, 4, 1.0, 1.0, &mut rng_v).is_err());
    assert!(
        speculative_rejection_sample_point_mass(&[4], &flat[..8], 4, 1.0, 1.0, &mut rng_v).is_err()
    );
    assert!(speculative_rejection_sample_point_mass(&[], &row, 4, -0.1, 1.0, &mut rng_v).is_err());
    assert!(speculative_rejection_sample_point_mass(&[], &row, 4, 1.0, 0.0, &mut rng_v).is_err());
    let bad_q = [0.0f64, 0.5, 0.5, 0.0];
    let bad_prop = [DraftProposal::Distribution {
        token: 0,
        probs: &bad_q,
    }];
    assert!(speculative_rejection_sample(&bad_prop, &flat[..8], 4, 1.0, 1.0, &mut rng_v).is_err());
    let neg_q = [-0.1f64, 0.6, 0.5, 0.0];
    let neg_prop = [DraftProposal::Distribution {
        token: 1,
        probs: &neg_q,
    }];
    assert!(speculative_rejection_sample(&neg_prop, &flat[..8], 4, 1.0, 1.0, &mut rng_v).is_err());
}

#[test]
fn live_general_proposal_rejection_sample_matches_target_distribution() {
    let logits = [1.5f32, 0.8, -0.1, -1.2];
    let q = [0.15f64, 0.45, 0.30, 0.10];
    let expected = target_probs(&logits, 0.9, 0.95).expect("target");
    let flat = [logits, logits].concat();

    let mut rng = SplitMix64::from_seed(0xC0DE_2026);
    let mut counts = [0u64; 4];
    let n = 60_000u64;
    for _ in 0..n {
        // Draw draft token d ~ q using independent uniform from SplitMix64.
        let u = rng.next_f64_unit();
        let mut cdf = 0.0;
        let mut d = 3u32;
        for (i, &qi) in q.iter().enumerate() {
            cdf += qi;
            if cdf > u {
                d = i as u32;
                break;
            }
        }
        let prop = [DraftProposal::Distribution {
            token: d,
            probs: &q,
        }];
        let out = speculative_rejection_sample(&prop, &flat, 4, 0.9, 0.95, &mut rng)
            .expect("general spec sample");
        counts[out.tokens[0] as usize] += 1;
    }

    for (i, &exp_p) in expected.iter().enumerate() {
        let emp = (counts[i] as f64) / (n as f64);
        assert!(
            (emp - exp_p).abs() < 0.01,
            "token {i}: empirical={emp:.5} expected={exp_p:.5}"
        );
    }
}

#[test]
fn generation_driver_spec_sampling_respects_max_tokens_stops_and_cancel() {
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 6;
    let peaked = |tok: usize| {
        let mut v = vec![-60.0f32; 6];
        v[tok] = 60.0;
        v
    };

    let scripted = vec![
        peaked(1),
        peaked(2),
        peaked(5), // EOS = 5
        peaked(3),
        peaked(4),
        peaked(0),
    ];
    let dev = MockStepDevice::new("mock-spec", cfg, vec![5], vec![])
        .with_scripted_logits(scripted)
        .with_spec_sampling_width(3);
    let counters = dev.counters();
    let driver = GenerationDriver::new(Box::new(dev));

    let mk_req = |max_tokens: usize, ignore_eos: bool| {
        GenerateRequest::new(
            vec![0, 1],
            SamplingParams {
                temperature: 0.7,
                top_p: 0.9,
                rng_seed: 42,
                max_tokens,
                ignore_eos,
                ..Default::default()
            },
        )
    };

    let out_stop = driver
        .generate_stream(&mk_req(10, false), &mut |_| true)
        .expect("spec stop");
    assert_eq!(out_stop.generated_ids, vec![1, 2]);
    assert_eq!(out_stop.finish_reason, FinishReason::Stop);
    assert_eq!(counters.spec_sampled_step_count(), 1);
    assert_eq!(counters.decode_count(), 1);
    // Prompt(2) + committed rows through stop token [2, 5] (=2) -> exact device_pos == 4 (not 6!).
    assert_eq!(counters.device_pos(), 4);

    let out_len = driver
        .generate_stream(&mk_req(4, true), &mut |_| true)
        .expect("spec max_tokens");
    assert_eq!(out_len.generated_ids, vec![1, 2, 5, 3]);
    assert_eq!(out_len.finish_reason, FinishReason::Length);
    // Prompt(2) + 3 remaining tokens committed -> exact device_pos == 5 (never overshoots!).
    assert_eq!(counters.device_pos(), 5);

    // Remaining == 1 after prefill must bypass speculative verify and advance exactly 1 position.
    let before_spec = counters.spec_sampled_step_count();
    let out_rem1 = driver
        .generate_stream(&mk_req(2, true), &mut |_| true)
        .expect("spec max_tokens=2");
    assert_eq!(out_rem1.generated_ids, vec![1, 2]);
    assert_eq!(out_rem1.finish_reason, FinishReason::Length);
    assert_eq!(counters.spec_sampled_step_count(), before_spec);
    assert_eq!(counters.device_pos(), 3);

    let out_cb_cancel = driver
        .generate_stream(&mk_req(6, true), &mut |ev| ev.step < 2)
        .expect("spec cb cancel");
    assert_eq!(out_cb_cancel.generated_ids, vec![1, 2, 5]);
    assert_eq!(out_cb_cancel.finish_reason, FinishReason::Cancelled);

    let flag = Arc::new(AtomicBool::new(false));
    let flag_cb = Arc::clone(&flag);
    let out_ext_cancel = driver
        .generate_stream_with_cancel(
            &mk_req(6, true),
            &move || flag.load(Ordering::Acquire),
            &mut |ev| {
                if ev.step == 1 {
                    flag_cb.store(true, Ordering::Release);
                }
                true
            },
        )
        .expect("spec ext cancel");
    assert_eq!(out_ext_cancel.generated_ids, vec![1, 2]);
    assert_eq!(out_ext_cancel.finish_reason, FinishReason::Cancelled);
}

#[test]
fn generation_driver_spec_sampling_matches_exact_target_probs_and_seed_determinism() {
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 6;
    let dist = vec![1.4f32, 0.9, 0.2, -0.5, -1.2, -4.0];
    let expected_p = target_probs(&dist, 0.85, 0.9).expect("expected target");
    assert_eq!(expected_p[5], 0.0); // token 5 truncated by top_p=0.9!

    let dev_dist = MockStepDevice::new("mock-spec-dist", cfg, vec![], vec![])
        .with_scripted_logits(vec![dist])
        .with_repeating(true)
        .with_spec_sampling_drafts(4, vec![0, 1, 5, 2]);
    let dist_counters = dev_dist.counters();
    let dist_driver = GenerationDriver::new(Box::new(dev_dist));

    let req = GenerateRequest::new(
        vec![0, 1],
        SamplingParams {
            temperature: 0.85,
            top_p: 0.9,
            rng_seed: 2026,
            max_tokens: 40_000,
            ignore_eos: true,
            ..Default::default()
        },
    );
    let run1 = dist_driver
        .generate_stream(&req, &mut |_| true)
        .expect("dist run1");
    assert_eq!(run1.generated_ids.len(), 40_000);
    assert_eq!(run1.finish_reason, FinishReason::Length);
    assert!(dist_counters.spec_sampled_step_count() > 0);
    assert!(
        dist_counters.decode_count() < 35_000,
        "expected multi-token speculative acceptance, got {} decode steps for 40k tokens",
        dist_counters.decode_count()
    );

    let mut counts = [0u64; 6];
    for &t in &run1.generated_ids {
        counts[t as usize] += 1;
    }
    assert_eq!(
        counts[5], 0,
        "top_p-truncated token 5 must never be emitted"
    );
    for (i, &ep) in expected_p.iter().enumerate() {
        let emp = (counts[i] as f64) / 40_000.0;
        assert!(
            (emp - ep).abs() < 0.01,
            "E2E token {i}: empirical={emp:.5} expected={ep:.5}"
        );
    }

    let short_req = GenerateRequest::new(
        vec![0, 1],
        SamplingParams {
            temperature: 0.85,
            top_p: 0.9,
            rng_seed: 777,
            max_tokens: 256,
            ignore_eos: true,
            ..Default::default()
        },
    );
    let a = dist_driver
        .generate_stream(&short_req, &mut |_| true)
        .expect("repro a");
    let b = dist_driver
        .generate_stream(&short_req, &mut |_| true)
        .expect("repro b");
    assert_eq!(a.generated_ids, b.generated_ids);
}

#[test]
fn generation_driver_rejects_out_of_range_spec_sampled_token() {
    struct BadSpecDevice {
        cfg: ModelConfig,
    }
    impl StepDevice for BadSpecDevice {
        fn backend_id(&self) -> &str {
            "bad-spec"
        }
        fn served_name(&self) -> &str {
            "bad-spec"
        }
        fn model_config(&self) -> &ModelConfig {
            &self.cfg
        }
        fn default_stop_ids(&self) -> &[u32] {
            &[]
        }
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn memory_stats(&self) -> Result<MemoryStats> {
            Ok(MemoryStats::default())
        }
        fn prefill_step(&mut self, _: &[u32], _: StepMode) -> Result<StepOutput> {
            Ok(StepOutput::Logits(vec![0.0; self.cfg.vocab]))
        }
        fn decode_step(&mut self, _: u32, _: StepMode) -> Result<StepOutput> {
            Ok(StepOutput::Logits(vec![0.0; self.cfg.vocab]))
        }
        fn decode_spec_sampled_step(
            &mut self,
            _: u32,
            _: f32,
            _: f32,
            _: usize,
            _: &[u32],
            _: &mut SplitMix64,
        ) -> Result<Option<Vec<u32>>> {
            Ok(Some(vec![self.cfg.vocab as u32]))
        }
    }

    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 4;
    let driver = GenerationDriver::new(Box::new(BadSpecDevice { cfg }));
    let err = driver
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 0.8,
                    max_tokens: 4,
                    ..Default::default()
                },
            ),
            &mut |_| true,
        )
        .unwrap_err();
    assert_eq!(err.code(), "runtime_error");
}

#[test]
fn astra_r1_nucleus_boundary_zero_draft_rng_and_identical_proposal_regressions() {
    // 1. BLOCKER #1: logits [0, -2^-53, ..., -2^-53] at temperature=1, top_p=0.5 must keep token 3!
    let x = -2.0f32.powi(-53);
    let boundary_logits = [0.0f32, x, x, x, x, x];
    let p = target_probs(&boundary_logits, 1.0, 0.5).expect("boundary probs");
    assert!(p[3] > 0.24, "token 3 must remain in nucleus, got {}", p[3]);
    assert_eq!(p[4], 0.0);
    let mut serial_hits_tok3 = 0usize;
    let mut rng_s = SplitMix64::from_seed(123);
    for _ in 0..2000 {
        if sample_logits(&boundary_logits, 1.0, 0.5, &mut rng_s).expect("serial") == 3 {
            serial_hits_tok3 += 1;
        }
    }
    assert!(serial_hits_tok3 > 350);

    // 2. MINOR #4: k=0 speculative_rejection_sample must match sample_logits on BOTH token & RNG state!
    let cases: &[(&[f32], f32, f32)] = &[
        (&[1.2, 0.8, 0.5, -0.3], 0.8, 0.85),
        (&[f32::NAN, f32::NEG_INFINITY, f32::INFINITY], 1.0, 0.9),
        (&[0.2, 1.5, 0.9], 0.0, 1.0),
    ];
    for &(logits, temp, top_p) in cases {
        for seed in 1u64..=32 {
            let mut rng_ref = SplitMix64::from_seed(seed);
            let mut rng_spec = SplitMix64::from_seed(seed);
            let tok_ref = sample_logits(logits, temp, top_p, &mut rng_ref).expect("ref");
            let out_spec =
                speculative_rejection_sample(&[], logits, logits.len(), temp, top_p, &mut rng_spec)
                    .expect("spec k=0");
            assert_eq!(out_spec.tokens, vec![tok_ref]);
            assert_eq!(out_spec.accepted_drafts, 0);
            assert_eq!(rng_spec, rng_ref);
        }
    }

    // 3. MINOR #5: 6 equal logits with q == target_probs must have accept_prob == 1.0 exactly!
    let eq6 = [0.0f32; 6];
    let q6 = target_probs(&eq6, 1.0, 1.0).expect("eq6");
    let p_eq = DraftProposal::Distribution {
        token: 2,
        probs: &q6,
    };
    let (alpha, residual) = exact_acceptance_and_residual(&q6, p_eq).expect("identical p==q");
    assert_eq!((alpha, residual.is_empty()), (1.0, true));
    let flat6 = [eq6, eq6].concat();
    let mut rng_eq = SplitMix64::from_seed(42);
    for _ in 0..2000 {
        let out = speculative_rejection_sample(&[p_eq], &flat6, 6, 1.0, 1.0, &mut rng_eq)
            .expect("identical live");
        assert_eq!((out.accepted_drafts, out.tokens[0]), (1, 2));
    }

    // 4. R2/R3 MINORs: zero target_p rejected; near-1 target normalized; repeating mock wraps & bounds usize::MAX.
    assert!(
        exact_acceptance_and_residual(&[0.0; 4], DraftProposal::PointMass { token: 0 }).is_err()
    );
    let (a_norm, res_norm) =
        exact_acceptance_and_residual(&[0.99995, 0.0], DraftProposal::PointMass { token: 0 })
            .expect("near-1 target");
    assert_eq!((a_norm, res_norm.is_empty()), (1.0, true));
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 4;
    let rows3 = vec![
        vec![100.0, -100.0, -100.0, -100.0],
        vec![-100.0, 100.0, -100.0, -100.0],
        vec![-100.0, -100.0, 100.0, -100.0],
    ];
    let req5 = GenerateRequest::new(
        vec![0],
        SamplingParams {
            temperature: 0.7,
            max_tokens: 5,
            ignore_eos: true,
            ..Default::default()
        },
    );
    for width in [2usize, usize::MAX] {
        let dev = MockStepDevice::new("mock-wrap", cfg.clone(), vec![], vec![])
            .with_scripted_logits(rows3.clone())
            .with_repeating(true)
            .with_spec_sampling_drafts(width, vec![]);
        let out = GenerationDriver::new(Box::new(dev))
            .generate_stream(&req5, &mut |_| true)
            .expect("wrap/max");
        assert_eq!(out.generated_ids, vec![0, 1, 2, 0, 1]);
    }
    let dev_unbounded = MockStepDevice::new("mock-max-both", cfg, vec![], vec![])
        .with_scripted_logits(rows3)
        .with_repeating(true)
        .with_spec_sampling_drafts(usize::MAX, vec![]);
    let out_unb = GenerationDriver::new(Box::new(dev_unbounded))
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 0.7,
                    max_tokens: usize::MAX,
                    ignore_eos: true,
                    ..Default::default()
                },
            ),
            &mut |ev| ev.step < 4,
        )
        .expect("max_tokens=usize::MAX + width=usize::MAX");
    assert_eq!(out_unb.generated_ids, vec![0, 1, 2, 0, 1]);
}
