use std::sync::{Arc, Mutex};

use crate::{
    apply_penalties_in_place, compute_token_logprob, GenerateRequest, GenerationDriver, LogitMask,
    MockStepDevice, ModelConfig, PenaltyTracker, SamplingParams, TokenEvent, MAX_TOP_LOGPROBS,
};

fn tiny_cfg(vocab: usize) -> ModelConfig {
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = vocab;
    cfg
}

#[test]
fn sampling_params_validation_and_serde_defaults() {
    let legacy_json = r#"{
        "temperature": 0.5,
        "top_p": 0.9,
        "rng_seed": 7,
        "max_tokens": 32,
        "stop_ids": [],
        "ignore_eos": false
    }"#;
    let parsed: SamplingParams = serde_json::from_str(legacy_json).expect("legacy json");
    assert_eq!(parsed.repetition_penalty, 1.0);
    assert_eq!(parsed.presence_penalty, 0.0);
    assert_eq!(parsed.frequency_penalty, 0.0);
    assert!(!parsed.logprobs);
    assert_eq!(parsed.top_logprobs, 0);
    assert!(!parsed.has_penalties());
    assert!(parsed.validate().is_ok());

    for bad in [
        SamplingParams {
            repetition_penalty: 0.0,
            ..Default::default()
        },
        SamplingParams {
            repetition_penalty: -1.0,
            ..Default::default()
        },
        SamplingParams {
            repetition_penalty: f32::NAN,
            ..Default::default()
        },
        SamplingParams {
            repetition_penalty: f32::INFINITY,
            ..Default::default()
        },
        SamplingParams {
            presence_penalty: 2.01,
            ..Default::default()
        },
        SamplingParams {
            presence_penalty: -2.01,
            ..Default::default()
        },
        SamplingParams {
            presence_penalty: f32::NAN,
            ..Default::default()
        },
        SamplingParams {
            frequency_penalty: 2.5,
            ..Default::default()
        },
        SamplingParams {
            frequency_penalty: f32::NEG_INFINITY,
            ..Default::default()
        },
        SamplingParams {
            logprobs: true,
            top_logprobs: MAX_TOP_LOGPROBS + 1,
            ..Default::default()
        },
        SamplingParams {
            logprobs: false,
            top_logprobs: 1,
            ..Default::default()
        },
    ] {
        assert!(bad.validate().is_err(), "expected invalid: {bad:?}");
    }

    assert!(size_of::<TokenEvent>() <= 32);
}

#[test]
fn penalty_math_scopes_order_nan_and_clamp_safety() {
    // Prompt has tokens 0 and 1; generated has token 1 (twice) and token 2 (once).
    // Token 3 is unseen; tokens 4/5/6 hold NaN / +Inf / -Inf.
    let mut tracker = PenaltyTracker::new(&[0, 1], true);
    tracker.record_generated(1);
    tracker.record_generated(1);
    tracker.record_generated(2);
    tracker.record_generated(4);
    tracker.record_generated(5);
    tracker.record_generated(6);

    let sampling = SamplingParams {
        repetition_penalty: 2.0,
        presence_penalty: 0.5,
        frequency_penalty: 0.25,
        ..Default::default()
    };
    let mut logits = vec![
        4.0,               // tok 0: prompt only -> +4.0 / 2.0 = 2.0 (NO pres/freq!)
        -3.0,              // tok 1: prompt+gen(2) -> (-3.0 * 2.0) - 0.25*2 - 0.5 = -7.0
        6.0,               // tok 2: gen(1) -> (6.0 / 2.0) - 0.25*1 - 0.5 = 2.25
        5.0,               // tok 3: unseen -> 5.0
        f32::NAN,          // tok 4: stays NaN
        f32::INFINITY,     // tok 5: stays +Inf
        f32::NEG_INFINITY, // tok 6: stays -Inf
    ];
    apply_penalties_in_place(&mut logits, &tracker, &sampling);

    assert!((logits[0] - 2.0).abs() < 1e-6);
    assert!((logits[1] - (-7.0)).abs() < 1e-6);
    assert!((logits[2] - 2.25).abs() < 1e-6);
    assert!((logits[3] - 5.0).abs() < 1e-6);
    assert!(logits[4].is_nan());
    assert!(logits[5].is_infinite() && logits[5].is_sign_positive());
    assert!(logits[6].is_infinite() && logits[6].is_sign_negative());

    // Extreme repetition penalty clamps finite values rather than overflowing to +-Inf.
    let mut extreme = vec![f32::MAX * 0.5, -f32::MAX * 0.5];
    let extreme_tracker = PenaltyTracker::new(&[0, 1], true);
    let extreme_params = SamplingParams {
        repetition_penalty: 1e-30,
        ..Default::default()
    };
    apply_penalties_in_place(&mut extreme, &extreme_tracker, &extreme_params);
    assert!(extreme[0].is_finite() && extreme[0] == f32::MAX);
    assert!(extreme[1].is_finite());

    // Inactive tracker performs zero changes.
    let inactive = PenaltyTracker::new(&[0, 1], false);
    assert!(!inactive.is_active());
    let mut untouched = vec![1.0, 2.0];
    apply_penalties_in_place(&mut untouched, &inactive, &sampling);
    assert_eq!(untouched, vec![1.0, 2.0]);
}

#[test]
fn compute_token_logprob_exact_fp64_tie_breaks_and_non_finite_exclusion() {
    // Tokens 0 and 2 tie at logit 2.0; token 1 is 3.0; token 3 is -Inf; token 4 is NaN; token 5 is 2.0.
    let logits = vec![2.0, 3.0, 2.0, f32::NEG_INFINITY, f32::NAN, 2.0];
    let lp = compute_token_logprob(&logits, 1, 3).expect("logprob");
    assert_eq!(lp.token_id, 1);

    let max_l = 3.0f64;
    let lse = max_l + (0.0f64.exp() + 3.0 * (-1.0f64).exp()).ln();
    let expected_1 = (3.0 - lse) as f32;
    let expected_2 = (2.0 - lse) as f32;
    assert!((lp.logprob - expected_1).abs() < 1e-6);
    assert!(lp.logprob <= 0.0);

    // Top-3 must pick token 1, then lowest IDs among tied 2.0 tokens: 0 then 2 (never 5, 3, or 4).
    assert_eq!(lp.top_logprobs.len(), 3);
    assert_eq!(lp.top_logprobs[0].0, 1);
    assert_eq!(lp.top_logprobs[1].0, 0);
    assert_eq!(lp.top_logprobs[2].0, 2);
    assert!((lp.top_logprobs[0].1 - expected_1).abs() < 1e-6);
    assert!((lp.top_logprobs[1].1 - expected_2).abs() < 1e-6);
    assert!((lp.top_logprobs[2].1 - expected_2).abs() < 1e-6);

    // Extreme dominant logit must still produce logprob <= 0.0.
    let lp_dom = compute_token_logprob(&[1000.0, -1000.0], 0, 1).expect("dominant");
    assert!(lp_dom.logprob <= 0.0 && lp_dom.logprob >= -1e-6);
    assert_eq!(lp_dom.top_logprobs.len(), 1);

    // Two equal f32::MAX logits must yield -ln(2) (not 0.0 from precision loss in max + ln(2)).
    let lp_max = compute_token_logprob(&[f32::MAX, f32::MAX], 0, 2).expect("two f32::MAX");
    let neg_ln2 = -(2.0f64.ln() as f32);
    assert!((lp_max.logprob - neg_ln2).abs() < 1e-6);
    assert!((lp_max.top_logprobs[0].1 - neg_ln2).abs() < 1e-6);
    assert!((lp_max.top_logprobs[1].1 - neg_ln2).abs() < 1e-6);

    // Opposite extreme finite logits must keep every top_logprobs entry finite.
    let lp_span = compute_token_logprob(&[f32::MAX, -f32::MAX], 0, 2).expect("extreme span");
    assert!(lp_span.logprob.is_finite() && lp_span.logprob <= 0.0);
    assert!(lp_span
        .top_logprobs
        .iter()
        .all(|&(_, v)| v.is_finite() && v <= 0.0));

    // All-nonfinite row or non-finite chosen token must return Err before wire serialization.
    assert!(compute_token_logprob(&[f32::NAN, f32::NEG_INFINITY], 0, 2).is_err());
    assert!(compute_token_logprob(&[1.0, f32::NEG_INFINITY], 1, 1).is_err());

    // top_k == 0 returns empty top_logprobs.
    let lp_zero = compute_token_logprob(&[1.0, 2.0], 1, 0).expect("top_k=0");
    assert!(lp_zero.top_logprobs.is_empty());
}

struct RecordingAllowListMask {
    allowed: Vec<u32>,
    resets: Arc<Mutex<usize>>,
    accepted: Arc<Mutex<Vec<u32>>>,
}

impl LogitMask for RecordingAllowListMask {
    fn reset(&mut self) {
        *self.resets.lock().unwrap() += 1;
        self.accepted.lock().unwrap().clear();
    }

    fn mask_logits(&mut self, logits: &mut [f32]) {
        for (idx, slot) in logits.iter_mut().enumerate() {
            if !self.allowed.contains(&(idx as u32)) {
                *slot = f32::NEG_INFINITY;
            }
        }
    }

    fn accept_token(&mut self, token_id: u32) {
        self.accepted.lock().unwrap().push(token_id);
    }
}

#[test]
fn driver_greedy_zero_regression_penalty_switch_and_spec_bypass() {
    let row = vec![1.0, 5.0, 4.0, 2.0, -5.0, -5.0, -5.0, -5.0];
    let scripted_logits = vec![row.clone(), row.clone(), row.clone(), row];

    // 1. Default greedy preserves StepMode::Greedy and multi-token batching (zero regression).
    let mock_greedy = MockStepDevice::new("m", tiny_cfg(8), vec![7], vec![1, 2, 3, 7])
        .with_batch_size(3)
        .with_scripted_logits(scripted_logits.clone());
    let counters_greedy = mock_greedy.counters();
    let drv_greedy = GenerationDriver::new(Box::new(mock_greedy));
    let out_greedy = drv_greedy
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    max_tokens: 4,
                    ..Default::default()
                },
            ),
            &mut |ev| {
                assert!(ev.logprob.is_none());
                true
            },
        )
        .expect("greedy");
    assert_eq!(out_greedy.generated_ids, vec![1, 2, 3]);
    assert_eq!(counters_greedy.greedy_step_count(), 2);
    assert_eq!(counters_greedy.logits_step_count(), 0);

    // 2. Greedy temperature=0 + presence_penalty forces StepMode::Logits and switches token 1 -> 2.
    let mock_pen = MockStepDevice::new("m", tiny_cfg(8), vec![7], vec![])
        .with_scripted_logits(scripted_logits);
    let counters_pen = mock_pen.counters();
    let drv_pen = GenerationDriver::new(Box::new(mock_pen));
    let out_pen = drv_pen
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 0.0,
                    presence_penalty: 2.0,
                    max_tokens: 2,
                    ..Default::default()
                },
            ),
            &mut |_| true,
        )
        .expect("penalized");
    // Step 0 picks 1 (logit 5.0); step 1 penalizes 1 to 3.0 so token 2 (logit 4.0) wins.
    assert_eq!(out_pen.generated_ids, vec![1, 2]);
    assert_eq!(counters_pen.greedy_step_count(), 0);
    assert_eq!(counters_pen.logits_step_count(), 2);
}

#[test]
fn driver_spec_bypass_and_logit_mask_lifecycle_and_fallback() {
    let row = vec![1.0, 5.0, 4.0, 2.0, -5.0, -5.0, -5.0, -5.0];
    let scripted_logits = vec![row.clone(), row.clone(), row.clone(), row];

    // Speculative rejection witness: active by default at T=0.8, bypassed on penalty/logprobs/mask.
    let make_spec_drv = || {
        let mock = MockStepDevice::new("m", tiny_cfg(8), vec![7], vec![])
            .with_scripted_logits(scripted_logits.clone())
            .with_spec_sampling_width(2)
            .with_repeating(true);
        let c = mock.counters();
        (GenerationDriver::new(Box::new(mock)), c)
    };

    let (drv_spec, c_spec) = make_spec_drv();
    drv_spec
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 0.8,
                    rng_seed: 42,
                    max_tokens: 4,
                    ..Default::default()
                },
            ),
            &mut |_| true,
        )
        .expect("spec default");
    assert!(c_spec.spec_sampled_step_count() > 0);

    let (drv_bypass_pen, c_bypass_pen) = make_spec_drv();
    drv_bypass_pen
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 0.8,
                    rng_seed: 42,
                    frequency_penalty: 0.5,
                    max_tokens: 4,
                    ..Default::default()
                },
            ),
            &mut |_| true,
        )
        .expect("bypass pen");
    assert_eq!(c_bypass_pen.spec_sampled_step_count(), 0);
    assert_eq!(c_bypass_pen.logits_step_count(), 4);

    let (drv_bypass_lp, c_bypass_lp) = make_spec_drv();
    let mut events = Vec::new();
    drv_bypass_lp
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 0.8,
                    rng_seed: 42,
                    logprobs: true,
                    top_logprobs: 3,
                    max_tokens: 3,
                    ..Default::default()
                },
            ),
            &mut |ev| {
                events.push(ev);
                true
            },
        )
        .expect("bypass lp");
    assert_eq!(c_bypass_lp.spec_sampled_step_count(), 0);
    assert_eq!(events.len(), 3);
    for ev in &events {
        let lp = ev.logprob.as_ref().expect("logprob present");
        assert_eq!(lp.token_id, ev.token_id);
        assert!(lp.logprob <= 0.0);
        assert_eq!(lp.top_logprobs.len(), 3);
    }

    let (drv_bypass_mask, c_bypass_mask) = make_spec_drv();
    let resets = Arc::new(Mutex::new(0usize));
    let accepted = Arc::new(Mutex::new(Vec::new()));
    let mask = RecordingAllowListMask {
        allowed: vec![3],
        resets: Arc::clone(&resets),
        accepted: Arc::clone(&accepted),
    };
    let out_mask = drv_bypass_mask
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 0.8,
                    rng_seed: 42,
                    logprobs: true,
                    top_logprobs: 2,
                    max_tokens: 3,
                    ..Default::default()
                },
            )
            .with_logit_mask(Box::new(mask)),
            &mut |ev| {
                // Only token 3 is allowed by the mask so its post-mask logprob must be 0.0.
                let lp = ev.logprob.as_ref().expect("masked logprob");
                assert_eq!(lp.token_id, 3);
                assert!(lp.logprob.abs() < 1e-6);
                assert_eq!(lp.top_logprobs, vec![(3, 0.0)]);
                true
            },
        )
        .expect("bypass mask");
    assert_eq!(c_bypass_mask.spec_sampled_step_count(), 0);
    assert_eq!(out_mask.generated_ids, vec![3, 3, 3]);
    assert_eq!(*resets.lock().unwrap(), 1);
    assert_eq!(*accepted.lock().unwrap(), vec![3, 3, 3]);
}

#[test]
fn driver_logit_mask_empty_fallback_restores_pre_mask_argmax() {
    let row = vec![1.0, 5.0, 4.0, 2.0, -5.0, -5.0, -5.0, -5.0];
    let mock = MockStepDevice::new("m", tiny_cfg(8), vec![7], vec![])
        .with_scripted_logits(vec![row])
        .with_repeating(true);
    let drv_fallback = GenerationDriver::new(Box::new(mock));
    let empty_mask = RecordingAllowListMask {
        allowed: vec![],
        resets: Arc::new(Mutex::new(0)),
        accepted: Arc::new(Mutex::new(Vec::new())),
    };
    let out_fb = drv_fallback
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 0.0,
                    max_tokens: 1,
                    ..Default::default()
                },
            )
            .with_logit_mask(Box::new(empty_mask)),
            &mut |_| true,
        )
        .expect("mask fallback");
    // Pre-mask argmax of `row` is token 1 (logit 5.0), NOT arbitrary token 0.
    assert_eq!(out_fb.generated_ids, vec![1]);
}

struct StrictEmptyMask;

impl LogitMask for StrictEmptyMask {
    fn allow_empty_fallback(&self) -> bool {
        false
    }

    fn is_complete(&self) -> bool {
        false
    }

    fn mask_logits(&mut self, logits: &mut [f32]) {
        logits.fill(f32::NEG_INFINITY);
    }

    fn accept_token(&mut self, _token_id: u32) {}
}

struct StrictIncompleteAfterOneMask {
    done: bool,
}

impl LogitMask for StrictIncompleteAfterOneMask {
    fn reset(&mut self) {
        self.done = false;
    }

    fn allow_empty_fallback(&self) -> bool {
        false
    }

    fn is_complete(&self) -> bool {
        self.done
    }

    fn mask_logits(&mut self, _logits: &mut [f32]) {}

    fn accept_token(&mut self, token_id: u32) {
        if token_id == 2 {
            self.done = true;
        }
    }
}

#[test]
fn driver_strict_logit_mask_fails_closed_on_empty_logits_and_premature_eof() {
    let mut row = vec![f32::NEG_INFINITY; 8];
    row[7] = 5.0; // Only EOS is finite before masking.
    let mock = MockStepDevice::new("m", tiny_cfg(8), vec![7], vec![])
        .with_scripted_logits(vec![row])
        .with_repeating(true);
    let drv = GenerationDriver::new(Box::new(mock));
    let err = drv
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 0.0,
                    max_tokens: 4,
                    ..Default::default()
                },
            )
            .with_logit_mask(Box::new(StrictEmptyMask)),
            &mut |_| true,
        )
        .expect_err("strict mask must fail closed rather than restoring EOS");
    assert!(err.to_string().contains("zero finite logits"));

    // Backend returning Tokens([]) (exhausted scripted logits) before strict mask completes
    // must fail closed instead of succeeding with FinishReason::Stop.
    let mut open_row = vec![-10.0f32; 8];
    open_row[1] = 5.0; // emits token 1 ("{"), then backend returns Tokens([]) EOF!
    let mock_eof = MockStepDevice::new("m-eof", tiny_cfg(8), vec![7], vec![])
        .with_scripted_logits(vec![open_row]);
    let drv_eof = GenerationDriver::new(Box::new(mock_eof));
    let eof_err = drv_eof
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 0.0,
                    max_tokens: 4,
                    ..Default::default()
                },
            )
            .with_logit_mask(Box::new(StrictIncompleteAfterOneMask { done: false })),
            &mut |_| true,
        )
        .expect_err("empty backend batch before strict mask completes must fail closed");
    assert!(eof_err.to_string().contains("complete state"));
}

struct BlockTokenMask(usize);

impl LogitMask for BlockTokenMask {
    fn mask_logits(&mut self, logits: &mut [f32]) {
        if self.0 < logits.len() {
            logits[self.0] = f32::NEG_INFINITY;
        }
    }

    fn accept_token(&mut self, _token_id: u32) {}
}

#[test]
fn logprobs_computed_post_mask_and_pre_top_k_min_p_filters() {
    let logits = vec![2.0f32, 1.0, 0.5, 0.0];
    let expected_unmasked = compute_token_logprob(&logits, 0, 4).unwrap();

    // 1. Both top_k=1 and min_p=0.9 filter out tokens 1..3 before sampling, but logprobs must
    // still reflect the full unmasked distribution (not logprob=0.0 or truncated top_logprobs).
    for (top_k, min_p) in [(1usize, 0.0f32), (0usize, 0.9f32)] {
        let mock = MockStepDevice::new("m-lp", tiny_cfg(4), vec![], vec![])
            .with_scripted_logits(vec![logits.clone()]);
        let drv = GenerationDriver::new(Box::new(mock));
        let mut events = Vec::new();
        drv.generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 1.0,
                    top_p: 1.0,
                    top_k,
                    min_p,
                    rng_seed: 42,
                    max_tokens: 1,
                    logprobs: true,
                    top_logprobs: 4,
                    ..Default::default()
                },
            ),
            &mut |ev| {
                events.push(ev);
                true
            },
        )
        .unwrap();
        let lp = events[0].logprob.as_ref().expect("logprob emitted");
        assert_eq!(lp.token_id, 0);
        assert!(
            (lp.logprob - expected_unmasked.logprob).abs() < 1e-6,
            "top_k={top_k} min_p={min_p}: got {} expected {}",
            lp.logprob,
            expected_unmasked.logprob
        );
        assert_eq!(lp.top_logprobs, expected_unmasked.top_logprobs);
    }

    // 2. With a LogitMask blocking token 1 AND top_k=1, logprobs must stay post-mask (excluding
    // token 1) while remaining pre-filter (keeping tokens 0, 2, 3 in normalization and top_logprobs).
    let mut masked_logits = logits.clone();
    masked_logits[1] = f32::NEG_INFINITY;
    let expected_masked = compute_token_logprob(&masked_logits, 0, 4).unwrap();

    let mock_m = MockStepDevice::new("m-lp-mask", tiny_cfg(4), vec![], vec![])
        .with_scripted_logits(vec![logits]);
    let drv_m = GenerationDriver::new(Box::new(mock_m));
    let mut masked_events = Vec::new();
    drv_m
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 1.0,
                    top_p: 1.0,
                    top_k: 1,
                    rng_seed: 7,
                    max_tokens: 1,
                    logprobs: true,
                    top_logprobs: 4,
                    ..Default::default()
                },
            )
            .with_logit_mask(Box::new(BlockTokenMask(1))),
            &mut |ev| {
                masked_events.push(ev);
                true
            },
        )
        .unwrap();
    let lp_m = masked_events[0].logprob.as_ref().expect("logprob emitted");
    assert_eq!(lp_m.token_id, 0);
    assert!((lp_m.logprob - expected_masked.logprob).abs() < 1e-6);
    assert_eq!(lp_m.top_logprobs.len(), 3);
    assert!(lp_m.top_logprobs.iter().all(|&(id, _)| id != 1));
    assert_eq!(lp_m.top_logprobs, expected_masked.top_logprobs);
}

#[test]
fn precomputed_logprobs_parity_across_top_k_min_p_top_p_greedy_and_all_nonfinite() {
    let logits = vec![
        2.5f32,
        1.75,
        1.75,
        0.25,
        -1.0,
        f32::NEG_INFINITY,
        f32::NAN,
        0.0,
    ];
    let cases = [
        ("top_k_and_top_p", 1.0f32, 0.9f32, 3usize, 0.0f32),
        ("min_p_and_top_p", 0.8, 0.95, 0, 0.2),
        ("top_k_min_p_top_p", 1.2, 0.85, 4, 0.1),
        ("greedy_with_filters", 0.0, 0.9, 2, 0.5),
    ];
    for (tag, temperature, top_p, top_k, min_p) in cases {
        let mock = MockStepDevice::new(tag, tiny_cfg(logits.len()), vec![], vec![])
            .with_scripted_logits(vec![logits.clone()]);
        let drv = GenerationDriver::new(Box::new(mock));
        let mut events = Vec::new();
        drv.generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature,
                    top_p,
                    top_k,
                    min_p,
                    rng_seed: 123,
                    max_tokens: 1,
                    logprobs: true,
                    top_logprobs: 5,
                    ..Default::default()
                },
            ),
            &mut |ev| {
                events.push(ev);
                true
            },
        )
        .unwrap();
        let lp = events[0].logprob.as_ref().expect("logprob emitted");
        let expected = compute_token_logprob(&logits, lp.token_id, 5).unwrap();
        assert_eq!(lp.token_id, expected.token_id, "{tag}");
        assert_eq!(lp.logprob.to_bits(), expected.logprob.to_bits(), "{tag}");
        assert_eq!(lp.top_logprobs, expected.top_logprobs, "{tag}");
    }

    // All-nonfinite logits row with logprobs + active logit filter must preserve exact error.
    let mock_nf =
        MockStepDevice::new("all-nf", tiny_cfg(4), vec![], vec![]).with_scripted_logits(vec![
            vec![f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY, f32::NAN],
        ]);
    let drv_nf = GenerationDriver::new(Box::new(mock_nf));
    let err = drv_nf
        .generate_stream(
            &GenerateRequest::new(
                vec![0],
                SamplingParams {
                    temperature: 1.0,
                    top_p: 0.95,
                    top_k: 2,
                    min_p: 0.1,
                    rng_seed: 7,
                    max_tokens: 1,
                    logprobs: true,
                    top_logprobs: 2,
                    ..Default::default()
                },
            ),
            &mut |_| true,
        )
        .expect_err("all-nonfinite logits row must fail closed");
    assert!(
        err.to_string().contains("all-nonfinite logits row"),
        "{err}"
    );
}
