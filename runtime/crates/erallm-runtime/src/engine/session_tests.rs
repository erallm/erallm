//! Session-level 0-GPU `SpecSessionEngine<FakeSpecHardware>` tests covering prefix caching,
//! `Greedy <-> Logits` decode transitions, verify widths `1..=6`, sampled early rejection +
//! full acceptance with bonus token, stop-ID truncation, failure invalidation, quarantine,
//! recoverable snapshot OOM, and backend gate-persistence parity.

use std::sync::Arc;

use crate::backend::{StepDevice, StepMode, StepOutput};
use crate::sampler::SplitMix64;
use crate::speculative::{SpecGateMode, QWEN4_CUDA_PRIOR};

use super::config::{SpecEnvConfig, SpecWidthPolicy, CUDA_SPEC_ENV_NAMES};
use super::controller::{AutoWidthStrategy, SpecController, SpecControllerConfig};
use super::health::ContentionTracker;
use super::prefix::HybridPrefixCache;
use super::session::SpecSessionEngine;
use super::tests::{make_cuda_ctrl, make_metal_ctrl, FakeSpecHardware};

#[test]
fn session_engine_prefix_exact_partial_oversized_and_sampled_stop_truncation() {
    let hw = FakeSpecHardware::new(32, 64, true);
    let mut ctrl = make_metal_ctrl(true, true, 64);
    ctrl.env_cfg.min_prefix_len = 4;
    let cache = HybridPrefixCache::new(true, 512, 4); // fits 8 tokens (512 B), skips 9 tokens (576 B)
    let mut eng = SpecSessionEngine::new(hw, ctrl, cache);

    // 1. Cold miss on 4 tokens -> stores snapshot (256 B <= 512 B).
    let out1 = eng.prefill_step(&[1, 2, 3, 4], StepMode::Greedy).unwrap();
    assert_eq!(out1, StepOutput::Tokens(vec![5]));
    assert_eq!(
        (eng.prefix_cache().misses(), eng.prefix_cache().stores()),
        (1, 1)
    );

    // 2. Exact hit (Greedy and Logits) reuses snapshot without re-capturing.
    let out2 = eng.prefill_step(&[1, 2, 3, 4], StepMode::Greedy).unwrap();
    assert_eq!(out2, StepOutput::Tokens(vec![5]));
    assert_eq!(eng.prefix_cache().hits_exact(), 1);
    let out3 = eng.prefill_step(&[1, 2, 3, 4], StepMode::Logits).unwrap();
    assert!(matches!(out3, StepOutput::Logits(ref lg) if lg.len() == 32));
    assert_eq!(eng.prefix_cache().hits_exact(), 2);

    // 3. Partial hit on 6 tokens restores len=4 and stores len=6 (384 B <= 512 B).
    let out4 = eng
        .prefill_step(&[1, 2, 3, 4, 5, 6], StepMode::Greedy)
        .unwrap();
    assert_eq!(out4, StepOutput::Tokens(vec![7]));
    assert_eq!(eng.prefix_cache().hits_partial(), 1);
    assert_eq!(eng.adapter().restored_prefixes.last(), Some(&4));

    // 4. Oversized prompt (9 tokens = 576 B > 512 B) skips capture BEFORE allocating.
    let captures_before = eng.adapter().captured_prefixes.len();
    let _ = eng
        .prefill_step(&[1, 2, 3, 4, 5, 6, 7, 8, 9], StepMode::Greedy)
        .unwrap();
    assert_eq!(eng.adapter().captured_prefixes.len(), captures_before);

    // 5. Sampled spec with stop_ids truncates at first stop token and sets allow_next_drafts=false.
    eng.reset().unwrap();
    let _ = eng.prefill_step(&[1, 2, 3, 4], StepMode::Logits).unwrap();
    eng.adapter_mut().next_drafts = vec![14, 15];
    eng.adapter_mut().next_probs = vec![0.95, 0.95];
    let mut rng = SplitMix64::from_seed(77);
    let sampled = eng
        .decode_spec_sampled_step(13, 0.7, 0.9, 6, &[15], &mut rng)
        .unwrap()
        .expect("sampled spec batch");
    assert_eq!(sampled, vec![14, 15]);
    assert_eq!(eng.adapter().last_allow_next_drafts, Some(false));
    assert_eq!(eng.controller().telemetry.last_sampled_verify_width, 3);
}

#[test]
fn session_engine_failure_invalidates_until_reset_and_quarantine_is_permanent() {
    let hw = FakeSpecHardware::new(32, 64, false);
    let ctrl = make_cuda_ctrl(true, 64);
    let cache = HybridPrefixCache::new(true, 4096, 4);
    let mut eng = SpecSessionEngine::new(hw, ctrl, cache);

    assert!(eng.decode_step(1, StepMode::Greedy).is_err());

    // Pre-mutation check_decode_ready_hw error does NOT invalidate session or observe anchor.
    let _ = eng.prefill_step(&[1, 2, 3, 4], StepMode::Logits).unwrap();
    eng.adapter_mut().fail_decode_ready = true;
    assert!(eng.decode_step(5, StepMode::Greedy).is_err());
    assert!(!eng.health().is_session_invalid());
    assert!(eng.controller().pld_needs_anchor);
    eng.adapter_mut().fail_decode_ready = false;

    // Live GPU verify error invalidates session & marks prefix cache corrupted until reset().
    eng.adapter_mut().fail_next_verify = Some("transient GPU fault".into());
    assert!(eng.decode_step(2, StepMode::Greedy).is_err());
    assert!(eng.health().is_session_invalid());
    assert!(eng.prefix_cache().is_corrupted());
    assert!(eng.decode_step(2, StepMode::Greedy).is_err());
    eng.reset().unwrap();
    assert!(!eng.health().is_session_invalid());
    assert!(!eng.prefix_cache().is_corrupted());

    // Timeout quarantine is permanent even across reset().
    let _ = eng.prefill_step(&[1, 2, 3, 4], StepMode::Greedy).unwrap();
    eng.adapter_mut().quarantine_next_verify = true;
    assert!(eng.decode_step(2, StepMode::Greedy).is_err());
    assert!(eng.health().is_quarantined());
    assert!(eng.reset().is_err());
    assert!(eng.prefill_step(&[1, 2, 3, 4], StepMode::Greedy).is_err());
}

#[test]
fn r1_regressions_cold_miss_reset_capture_err_capacity_unwind_and_gate_off() {
    // 1. BLOCKER-1: Back-to-back prefill A -> unrelated B without reset must reset native state.
    let mut hw = FakeSpecHardware::new(32, 64, false);
    hw.hash_native_history = true;
    let mut ctrl = make_cuda_ctrl(true, 64);
    ctrl.env_cfg.min_prefix_len = 4;
    let mut eng = SpecSessionEngine::new(hw, ctrl, HybridPrefixCache::new(true, 4096, 4));
    let prompt_a = [1, 2, 3, 4];
    let prompt_b = [9, 8, 7, 6];
    let clean_b = eng.prefill_step(&prompt_b, StepMode::Greedy).unwrap();
    eng.reset().unwrap();

    let mut hw2 = FakeSpecHardware::new(32, 64, false);
    hw2.hash_native_history = true;
    let mut ctrl2 = make_cuda_ctrl(true, 64);
    ctrl2.env_cfg.min_prefix_len = 4;
    let mut eng2 = SpecSessionEngine::new(hw2, ctrl2, HybridPrefixCache::new(true, 4096, 4));
    let _ = eng2.prefill_step(&prompt_a, StepMode::Greedy).unwrap();
    let back_to_back_b = eng2.prefill_step(&prompt_b, StepMode::Greedy).unwrap();
    assert_eq!(back_to_back_b, clean_b);
    eng2.reset().unwrap();
    let cached_b = eng2.prefill_step(&prompt_b, StepMode::Greedy).unwrap();
    assert_eq!(cached_b, clean_b);
    assert_eq!(eng2.prefix_cache().hits_exact(), 1);

    // 2. MAJOR-3: Oversized prefill and decode at cur_pos == max_seq reject before mutating state.
    let hw3 = FakeSpecHardware::new(32, 4, false);
    let ctrl3 = make_cuda_ctrl(true, 4);
    let mut eng3 = SpecSessionEngine::new(hw3, ctrl3, HybridPrefixCache::new(true, 4096, 4));
    let _ = eng3.prefill_step(&[1, 2, 3, 4], StepMode::Logits).unwrap();
    assert!(eng3
        .prefill_step(&[1, 2, 3, 4, 5], StepMode::Greedy)
        .is_err());
    assert!(!eng3.health().is_session_invalid());
    assert!(eng3.controller().pld_needs_anchor);
    let seeds_before = eng3.adapter().seeded_calls;
    assert!(eng3.decode_step(5, StepMode::Greedy).is_err());
    assert!(!eng3.health().is_session_invalid());
    assert!(eng3.controller().pld_needs_anchor);
    assert_eq!(eng3.adapter().seeded_calls, seeds_before);

    // 3. MAJOR-4: Snapshot capture GPU error propagates, invalidates session, blocks decode.
    let mut hw4 = FakeSpecHardware::new(32, 64, false);
    hw4.fail_next_capture = Some("cudaStreamSynchronize failed during capture".into());
    let mut ctrl4 = make_cuda_ctrl(true, 64);
    ctrl4.env_cfg.min_prefix_len = 4;
    let mut eng4 = SpecSessionEngine::new(hw4, ctrl4, HybridPrefixCache::new(true, 4096, 4));
    assert!(eng4.prefill_step(&[1, 2, 3, 4], StepMode::Greedy).is_err());
    assert!(eng4.health().is_session_invalid());
    assert!(eng4.prefix_cache().is_corrupted());
    assert!(eng4.decode_step(5, StepMode::Greedy).is_err());
    eng4.reset().unwrap();
    assert!(!eng4.health().is_session_invalid());

    // 4. MAJOR-6: Failed reset (Err AND panic) after failed decode MUST NOT reopen invalid session.
    let _ = eng4.prefill_step(&[1, 2, 3, 4], StepMode::Greedy).unwrap();
    eng4.adapter_mut().fail_next_verify = Some("decode fault".into());
    assert!(eng4.decode_step(5, StepMode::Greedy).is_err());
    eng4.adapter_mut().fail_next_reset = Some("reset io error".into());
    assert!(eng4.reset().is_err());
    assert!(eng4.health().is_session_invalid());
    assert!(eng4.prefix_cache().is_corrupted());
    assert!(eng4.decode_step(5, StepMode::Greedy).is_err());

    eng4.reset().unwrap();
    let _ = eng4.prefill_step(&[1, 2, 3, 4], StepMode::Greedy).unwrap();
    eng4.adapter_mut().fail_next_verify = Some("decode fault 2".into());
    assert!(eng4.decode_step(5, StepMode::Greedy).is_err());
    eng4.adapter_mut().panic_next_reset = true;
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = eng4.reset();
    }));
    assert!(panicked.is_err());
    assert!(eng4.health().is_session_invalid());
    assert!(eng4.prefix_cache().is_corrupted());
    assert!(eng4.decode_step(5, StepMode::Greedy).is_err());
    eng4.reset().unwrap();
    assert!(!eng4.health().is_session_invalid());

    // 5. MINOR-7: enable_gate=false + enable_pld_sota=true prevents slow copy rounds from suppressing PLD.
    let mut env_off = SpecEnvConfig::from_lookup(&CUDA_SPEC_ENV_NAMES, |_| None).unwrap();
    env_off.enable_gate = false;
    let mut rt_off = SpecController::new(
        SpecControllerConfig {
            env_cfg: env_off,
            has_mtp: false,
            can_spec_verify: true,
            max_seq: 4096,
            prior_costs: QWEN4_CUDA_PRIOR,
            default_pld_q: 0.72,
            width_strategy: AutoWidthStrategy::V2AllWidths,
        },
        Arc::new(ContentionTracker::new()),
    );
    rt_off.cur_pos = 128;
    rt_off.pld.observe(&[
        10, 11, 12, 198, 20, 21, 22, 30, 40, 50, 60, 70, 99, 10, 11, 12, 198, 20, 21, 22, 30,
    ]);
    rt_off.last_pld_drafted = 4;
    rt_off.record_spec_outcome(5, 1, 99.0, false, true);
    assert_eq!(rt_off.pld.copy_backoff().unwrap().owed(), 0);
    assert!(rt_off.build_candidates(30, 1000, 6).len() >= 4);
}

fn make_profile(
    is_metal: bool,
    vocab: usize,
    max_seq: usize,
) -> (FakeSpecHardware, SpecController) {
    let hw = FakeSpecHardware::new(vocab, max_seq, is_metal);
    let ctrl = if is_metal {
        make_metal_ctrl(true, true, max_seq)
    } else {
        make_cuda_ctrl(true, max_seq)
    };
    (hw, ctrl)
}

#[test]
fn session_engine_greedy_logits_transitions_and_widths_1_to_6() {
    // Parameterized across BOTH Metal and CUDA controller/capability profiles (ADR-0004).
    let pld_prompt = [
        10, 11, 12, 13, 198, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99, 10, 11, 12, 13, 198, 1, 2,
    ];
    for is_metal in [true, false] {
        // 1. Greedy <-> Logits decode transitions update pld_needs_anchor & pending_drafts cleanly.
        let (mut hw, ctrl) = make_profile(is_metal, 256, 64);
        hw.next_drafts = vec![6, 7];
        hw.next_probs = vec![0.95, 0.95];
        let mut eng = SpecSessionEngine::new(hw, ctrl, HybridPrefixCache::new(false, 0, 4));
        let _ = eng.prefill_step(&[1, 2, 3, 4], StepMode::Greedy).unwrap();
        assert!(!eng.controller().pld_needs_anchor);

        let lg1 = eng.decode_step(5, StepMode::Logits).unwrap();
        assert!(matches!(lg1, StepOutput::Logits(ref v) if v.len() == 256));
        assert_eq!(eng.adapter().serial_logits_calls, 1);
        assert!(eng.controller().pld_needs_anchor);
        assert!(eng.controller().pending_drafts.is_empty());
        assert_eq!(eng.controller().telemetry.serial_steps, 1);

        let gr = eng.decode_step(5, StepMode::Greedy).unwrap();
        assert_eq!(gr, StepOutput::Tokens(vec![6, 7, 8]));
        assert!(!eng.controller().pld_needs_anchor);
        assert_eq!(eng.adapter().last_verify_width, Some(3));

        let lg2 = eng.decode_step(8, StepMode::Logits).unwrap();
        assert!(matches!(lg2, StepOutput::Logits(ref v) if v.len() == 256));
        assert_eq!(eng.adapter().serial_logits_calls, 2);
        assert!(eng.controller().pld_needs_anchor);

        // 2. Verify all widths 1..=6 under Fixed(w): w=1 runs serial, w=2..=6 verify exact width.
        for w in 1..=6usize {
            let (mut w_hw, mut w_ctrl) = make_profile(is_metal, 256, 64);
            w_hw.next_drafts = vec![4, 5];
            w_hw.next_probs = vec![0.99, 0.99];
            w_ctrl.env_cfg.width_policy = SpecWidthPolicy::Fixed(w);
            let mut w_eng =
                SpecSessionEngine::new(w_hw, w_ctrl, HybridPrefixCache::new(false, 0, 64));
            let pre = w_eng.prefill_step(&pld_prompt, StepMode::Greedy).unwrap();
            assert_eq!(pre, StepOutput::Tokens(vec![3]));
            let out = w_eng.decode_step(3, StepMode::Greedy).unwrap();
            if w == 1 {
                assert_eq!(out, StepOutput::Tokens(vec![4]));
                assert_eq!(w_eng.adapter().serial_greedy_calls, 1);
                assert_eq!(w_eng.adapter().last_verify_width, None);
                assert_eq!(w_eng.controller().telemetry.spec_steps, 0);
            } else {
                let expected: Vec<u32> = (4..=(3 + w as u32)).collect();
                assert_eq!(out, StepOutput::Tokens(expected));
                assert_eq!(w_eng.adapter().last_verify_width, Some(w));
                assert_eq!(w_eng.controller().telemetry.spec_steps, 1);
            }
        }
    }
}

#[test]
fn session_engine_sampled_early_reject_and_full_accept_with_bonus() {
    // Parameterized across BOTH Metal and CUDA controller/capability profiles (ADR-0004).
    let pld_prompt = [
        10, 11, 12, 13, 198, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99, 10, 11, 12, 13, 198, 1,
    ];
    for is_metal in [true, false] {
        // 1. Early rejection at draft 0 emits single sampled correction token & keeps next drafts.
        let (mut hw, ctrl) = make_profile(is_metal, 256, 64);
        hw.next_drafts = vec![20, 21];
        hw.next_probs = vec![0.95, 0.95];
        let mut eng = SpecSessionEngine::new(hw, ctrl, HybridPrefixCache::new(false, 0, 64));
        let _ = eng.prefill_step(&[1, 2, 3, 4], StepMode::Logits).unwrap();
        eng.adapter_mut().sampled_logits_targets = Some(vec![7, 8, 9]);
        let mut rng = SplitMix64::from_seed(101);
        let rej = eng
            .decode_spec_sampled_step(10, 0.7, 0.9, 6, &[15], &mut rng)
            .unwrap()
            .expect("sampled early-reject batch");
        assert_eq!(rej, vec![7]);
        assert_eq!(eng.adapter().last_verify_width, Some(3));
        assert_eq!(eng.adapter().last_allow_next_drafts, Some(true));
        assert_eq!(eng.controller().cur_pos, 5);
        assert_eq!(eng.controller().telemetry.sampled_spec_tokens, 1);

        // 2. Full acceptance + bonus token at w=4 (allow_next=true) and w=6 (allow_next=false).
        for (w, expect_allow_next) in [(4usize, true), (6usize, false)] {
            let (mut f_hw, mut f_ctrl) = make_profile(is_metal, 256, 64);
            f_hw.next_drafts = vec![3, 4];
            f_hw.next_probs = vec![0.99, 0.99];
            f_ctrl.env_cfg.width_policy = SpecWidthPolicy::Fixed(w);
            let mut f_eng =
                SpecSessionEngine::new(f_hw, f_ctrl, HybridPrefixCache::new(false, 0, 64));
            let _ = f_eng.prefill_step(&pld_prompt, StepMode::Logits).unwrap();
            let mut rng2 = SplitMix64::from_seed(202);
            let batch = f_eng
                .decode_spec_sampled_step(2, 0.7, 0.9, 6, &[15], &mut rng2)
                .unwrap()
                .expect("full-accept sampled batch");
            let expected: Vec<u32> = (3..=(2 + w as u32)).collect();
            assert_eq!(batch, expected);
            assert_eq!(f_eng.adapter().last_verify_width, Some(w));
            assert_eq!(
                f_eng.adapter().last_allow_next_drafts,
                Some(expect_allow_next)
            );
            assert_eq!(f_eng.controller().cur_pos, pld_prompt.len() + w);
            assert_eq!(f_eng.controller().telemetry.last_sampled_verify_width, w);
        }
    }
}

#[test]
fn r4_regressions_optional_snapshot_oom_and_cuda_gate_preserved_across_prefill() {
    // 1. R4-M1: Recoverable host allocation failure (`Ok(None)` from capture) skips cache store
    //    without failing prefill or invalidating the live session.
    let mut hw = FakeSpecHardware::new(32, 64, false);
    hw.skip_next_capture = true;
    let mut ctrl = make_cuda_ctrl(true, 64);
    ctrl.env_cfg.min_prefix_len = 4;
    let mut eng = SpecSessionEngine::new(hw, ctrl, HybridPrefixCache::new(true, 4096, 4));
    let out = eng.prefill_step(&[1, 2, 3, 4], StepMode::Greedy).unwrap();
    assert_eq!(out, StepOutput::Tokens(vec![5]));
    assert_eq!(eng.prefix_cache().stores(), 0);
    assert!(!eng.health().is_session_invalid());
    assert!(!eng.prefix_cache().is_corrupted());
    assert!(eng.decode_step(5, StepMode::Greedy).is_ok());

    // 2. R4-M2: Back-to-back CUDA prefill preserves SpecCostGate SerialProbe state; explicit
    //    reset() clears it back to Spec.
    let hw_cuda = FakeSpecHardware::new(32, 64, false); // reset_gate_on_prefill == false
    let mut ctrl_cuda = make_cuda_ctrl(true, 64);
    ctrl_cuda.env_cfg.min_prefix_len = 4;
    let mut eng_cuda =
        SpecSessionEngine::new(hw_cuda, ctrl_cuda, HybridPrefixCache::new(true, 4096, 4));
    let _ = eng_cuda
        .prefill_step(&[1, 2, 3, 4], StepMode::Greedy)
        .unwrap();
    assert_eq!(eng_cuda.prefix_cache().stores(), 1);
    for _ in 0..8 {
        eng_cuda.ctrl.gate.record_spec_round(6.0, 2);
    }
    assert_eq!(eng_cuda.controller().gate.mode(), SpecGateMode::SerialProbe);
    assert!(!eng_cuda.controller().gate.should_speculate());

    // Exact-prefix back-to-back prefill WITHOUT reset() retains SerialProbe & runs serial w=1.
    let _ = eng_cuda
        .prefill_step(&[1, 2, 3, 4], StepMode::Greedy)
        .unwrap();
    assert_eq!(eng_cuda.prefix_cache().hits_exact(), 1);
    assert_eq!(eng_cuda.controller().gate.mode(), SpecGateMode::SerialProbe);
    assert!(!eng_cuda.controller().gate.should_speculate());
    let serial = eng_cuda.decode_step(5, StepMode::Greedy).unwrap();
    assert_eq!(serial, StepOutput::Tokens(vec![6]));
    assert_eq!(eng_cuda.adapter().serial_greedy_calls, 1);
    assert_eq!(eng_cuda.adapter().last_verify_width, None);

    // Explicit reset() restores gate to Spec.
    eng_cuda.reset().unwrap();
    assert_eq!(eng_cuda.controller().gate.mode(), SpecGateMode::Spec);
    assert!(eng_cuda.controller().gate.should_speculate());

    // Metal (`reset_gate_on_prefill == true`) continues resetting gate on prefill_step.
    let hw_metal = FakeSpecHardware::new(32, 64, true);
    let mut eng_metal = SpecSessionEngine::new(
        hw_metal,
        make_metal_ctrl(true, true, 64),
        HybridPrefixCache::new(true, 4096, 4),
    );
    for _ in 0..8 {
        eng_metal.ctrl.gate.record_spec_round(6.0, 2);
    }
    assert_eq!(
        eng_metal.controller().gate.mode(),
        SpecGateMode::SerialProbe
    );
    let _ = eng_metal
        .prefill_step(&[1, 2, 3, 4], StepMode::Greedy)
        .unwrap();
    assert_eq!(eng_metal.controller().gate.mode(), SpecGateMode::Spec);
    assert!(eng_metal.controller().gate.should_speculate());
}
