use super::*;
use serde_json::json;
use std::sync::{Arc, Mutex};

struct RecordingMetrics {
    prefills: Mutex<Vec<(usize, f64)>>,
    tokens: Mutex<Vec<TokenEvent>>,
    outcomes: Mutex<Vec<GenerateOutcome>>,
}

impl RecordingMetrics {
    fn new() -> Self {
        Self {
            prefills: Mutex::new(Vec::new()),
            tokens: Mutex::new(Vec::new()),
            outcomes: Mutex::new(Vec::new()),
        }
    }
}

impl MetricsSink for RecordingMetrics {
    fn on_prefill(&self, prompt_tokens: usize, elapsed_secs: f64) {
        self.prefills
            .lock()
            .unwrap()
            .push((prompt_tokens, elapsed_secs));
    }

    fn on_token(&self, event: &TokenEvent) {
        self.tokens.lock().unwrap().push(event.clone());
    }

    fn on_complete(&self, outcome: &GenerateOutcome) {
        self.outcomes.lock().unwrap().push(outcome.clone());
    }
}

struct BadLogitsDevice {
    cfg: ModelConfig,
}

impl StepDevice for BadLogitsDevice {
    fn backend_id(&self) -> &str {
        "bad-logits"
    }
    fn served_name(&self) -> &str {
        "bad"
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
    fn prefill_step(&mut self, _prompt_ids: &[u32], _mode: StepMode) -> Result<StepOutput> {
        Ok(StepOutput::Tokens(vec![1]))
    }
    fn decode_step(&mut self, _last_token: u32, _mode: StepMode) -> Result<StepOutput> {
        Ok(StepOutput::Tokens(vec![1]))
    }
}

#[test]
fn model_config_presets_and_json_validation() {
    let q4 = ModelConfig::qwen4_35b();
    assert!(q4.validate().is_ok());
    assert!(q4.is_qwen4_35b());
    assert!(!q4.is_qwen38_125b());
    assert_eq!(q4.hc_dim(), 8192);
    assert!(q4.is_full_attn_layer(3));
    assert!(!q4.is_full_attn_layer(0));

    let q38 = ModelConfig::qwen38_125b();
    assert!(q38.validate().is_ok());
    assert!(q38.is_qwen38_125b());
    assert_eq!(q38.hc_dim(), 10_240);

    let parsed = ModelConfig::from_topology_json(&json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "vocab_size": 248320
        }
    }))
    .expect("parse qwen4_moe");
    assert_eq!(parsed, q4);

    assert!(ModelConfig::from_arch_flag("qwen4-35b").is_ok());
    assert!(ModelConfig::from_arch_flag("qwen3.8").is_ok());
    assert!(ModelConfig::from_arch_flag("llama-3").is_err());

    let mut bad = q4;
    bad.hidden_size = 2100;
    assert!(bad.validate().is_err());
}

#[test]
fn rope_yarn_and_default_inv_freq() {
    let def = RopeConfig::default_qwen4();
    assert!(!def.is_yarn());
    assert_eq!(def.mscale(), 1.0);
    assert_eq!(def.inv_freq().len(), 32);

    let yarn = RopeConfig::from_topology_json(&json!({
        "text_config": {
            "head_dim": 256,
            "max_position_embeddings": 1048576,
            "rope_parameters": {
                "rope_type": "yarn",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "original_max_position_embeddings": 262144,
                "factor": 4.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0
            }
        }
    }));
    assert!(yarn.is_yarn());
    assert_eq!(yarn.ramp_bounds(), Some((14, 22)));
    assert!((yarn.mscale() - 1.138_629_436_111_989).abs() < 1e-12);
}

#[test]
fn generation_driver_greedy_stops_ignores_eos_cancels_and_records_metrics() {
    let dev = MockStepDevice::new(
        "mock-q4",
        ModelConfig::qwen4_35b(),
        vec![99],
        vec![10, 20, 99, 30, 40],
    );
    let counters = dev.counters();
    let metrics = Arc::new(RecordingMetrics::new());
    let driver = GenerationDriver::new(Box::new(dev)).with_metrics(metrics.clone());
    assert_eq!(driver.backend_id(), "mock");

    // 1. Stops cleanly at default EOS 99.
    let req = GenerateRequest::new(
        vec![1, 2],
        SamplingParams {
            max_tokens: 10,
            ..Default::default()
        },
    );
    let mut seen = Vec::new();
    let out = driver
        .generate_stream(&req, &mut |ev| {
            seen.push(ev.token_id);
            true
        })
        .expect("generate");
    assert_eq!(seen, vec![10, 20]);
    assert_eq!(out.generated_ids, vec![10, 20]);
    assert_eq!(out.finish_reason, FinishReason::Stop);
    assert!(out.prefill_secs >= 0.0 && out.decode_secs >= 0.0);

    // 2. ignore_eos skips stop ID 99 and hits max_tokens Length.
    let req_ign = GenerateRequest::new(
        vec![1, 2],
        SamplingParams {
            max_tokens: 4,
            ignore_eos: true,
            ..Default::default()
        },
    );
    let out_ign = driver
        .generate_stream(&req_ign, &mut |_| true)
        .expect("ignore_eos");
    assert_eq!(out_ign.generated_ids, vec![10, 20, 99, 30]);
    assert_eq!(out_ign.finish_reason, FinishReason::Length);

    // 3. Callback returning false cancels immediately.
    let out_cancel = driver
        .generate_stream(&req, &mut |ev| ev.step < 1)
        .expect("cancel");
    assert_eq!(out_cancel.generated_ids, vec![10, 20]);
    assert_eq!(out_cancel.finish_reason, FinishReason::Cancelled);

    // 4. max_tokens == 0 short-circuits without calling prefill.
    let zero_req = GenerateRequest::new(
        vec![1, 2],
        SamplingParams {
            max_tokens: 0,
            ..Default::default()
        },
    );
    let out_zero = driver
        .generate_stream(&zero_req, &mut |_| panic!("must not emit tokens"))
        .expect("max_tokens=0");
    assert!(out_zero.generated_ids.is_empty());
    assert_eq!(out_zero.finish_reason, FinishReason::Length);

    // 5. Out-of-range prompt token rejected before execution.
    let bad_req = GenerateRequest::new(vec![u32::MAX], SamplingParams::default());
    assert_eq!(
        driver
            .generate_stream(&bad_req, &mut |_| true)
            .unwrap_err()
            .code(),
        "invalid_input"
    );

    assert_eq!(counters.prefill_count(), 3);
    assert_eq!(counters.reset_count(), 3);
    assert_eq!(counters.greedy_step_count(), 9);
    assert_eq!(counters.logits_step_count(), 0);
    assert_eq!(metrics.prefills.lock().unwrap().len(), 3);
    assert_eq!(metrics.tokens.lock().unwrap().len(), 8);
    assert_eq!(metrics.outcomes.lock().unwrap().len(), 4);
}

#[test]
fn generation_driver_handles_mtp_multi_token_batches() {
    // Simulate Metal M=3 MTP: prefill emits 1 token [10], then decode emits batches of 3:
    // [20, 30, 99] (EOS inside batch), [40, 50, 60].
    let dev = MockStepDevice::new(
        "mock-mtp",
        ModelConfig::qwen4_35b(),
        vec![99],
        vec![10, 20, 30, 99, 40, 50, 60],
    )
    .with_batch_size(3);
    let counters = dev.counters();
    let driver = GenerationDriver::new(Box::new(dev));

    // Mid-batch EOS stop.
    let out_eos = driver
        .generate_stream(
            &GenerateRequest::new(
                vec![1, 2, 3],
                SamplingParams {
                    max_tokens: 10,
                    ..Default::default()
                },
            ),
            &mut |_| true,
        )
        .expect("mtp eos");
    assert_eq!(out_eos.generated_ids, vec![10, 20, 30]);
    assert_eq!(out_eos.finish_reason, FinishReason::Stop);
    assert_eq!(counters.decode_count(), 1);

    // Mid-batch max_tokens truncation (with ignore_eos).
    let out_len = driver
        .generate_stream(
            &GenerateRequest::new(
                vec![1, 2, 3],
                SamplingParams {
                    max_tokens: 5,
                    ignore_eos: true,
                    ..Default::default()
                },
            ),
            &mut |_| true,
        )
        .expect("mtp len");
    assert_eq!(out_len.generated_ids, vec![10, 20, 30, 99, 40]);
    assert_eq!(out_len.finish_reason, FinishReason::Length);

    // Mid-batch cancel at step 2 (3rd token = 30).
    let out_cancel = driver
        .generate_stream(
            &GenerateRequest::new(
                vec![1, 2, 3],
                SamplingParams {
                    max_tokens: 10,
                    ignore_eos: true,
                    ..Default::default()
                },
            ),
            &mut |ev| ev.step < 2,
        )
        .expect("mtp cancel");
    assert_eq!(out_cancel.generated_ids, vec![10, 20, 30]);
    assert_eq!(out_cancel.finish_reason, FinishReason::Cancelled);
}

#[test]
fn generation_driver_logits_lane_supports_temperature_top_p_and_seed_determinism() {
    let mut cfg = ModelConfig::qwen4_35b();
    cfg.vocab = 8;
    // Token 1 (logit 2.0) and token 2 (logit 1.9) carry > 88% of probability mass at temp=0.5;
    // token 7 (logit -10.0) must be excluded by top_p=0.8.
    let dist = vec![-10.0, 2.0, 1.9, 0.5, -5.0, -5.0, -5.0, -10.0];
    let scripted_logits = vec![dist; 24];

    let dev = MockStepDevice::new("mock-logits", cfg.clone(), vec![], vec![])
        .with_scripted_logits(scripted_logits);
    let counters = dev.counters();
    let driver = GenerationDriver::new(Box::new(dev));

    let req_seed42 = GenerateRequest::new(
        vec![0, 1],
        SamplingParams {
            temperature: 0.7,
            top_p: 0.8,
            rng_seed: 42,
            max_tokens: 20,
            ignore_eos: true,
            ..Default::default()
        },
    );
    let run_a = driver
        .generate_stream(&req_seed42, &mut |_| true)
        .expect("run a");
    let run_b = driver
        .generate_stream(&req_seed42, &mut |_| true)
        .expect("run b");
    assert_eq!(run_a.generated_ids, run_b.generated_ids);
    assert_eq!(run_a.generated_ids.len(), 20);
    // Nucleus top_p=0.8 only retains tokens {1, 2} (together ~80%+ mass; token 3 is outside).
    assert!(run_a
        .generated_ids
        .iter()
        .all(|&t| t == 1 || t == 2 || t == 3));
    assert!(run_a.generated_ids.iter().all(|&t| t != 0 && t != 7));

    // Different seed produces a different draw over 20 steps.
    let mut req_seed99 = req_seed42;
    req_seed99.sampling.rng_seed = 99;
    let run_c = driver
        .generate_stream(&req_seed99, &mut |_| true)
        .expect("run c");
    assert_ne!(run_a.generated_ids, run_c.generated_ids);
    assert!(counters.logits_step_count() >= 60);
    assert_eq!(counters.greedy_step_count(), 0);

    // Device returning tokens on Logits mode is rejected so backends cannot silently drop top_p.
    let bad_driver = GenerationDriver::new(Box::new(BadLogitsDevice { cfg }));
    let err = bad_driver
        .generate_stream(&req_seed99, &mut |_| true)
        .unwrap_err();
    assert_eq!(err.code(), "runtime_error");
}

#[test]
fn backend_catalog_resolution_extensibility_and_dtype_parsing() {
    struct StubFactory {
        id: &'static str,
        priority: u8,
        available: bool,
    }
    impl BackendFactory for StubFactory {
        fn id(&self) -> &'static str {
            self.id
        }
        fn priority(&self) -> u8 {
            self.priority
        }
        fn is_available(&self) -> bool {
            self.available
        }
        fn open(&self, spec: &BackendLoadSpec) -> Result<Box<dyn StepDevice>> {
            if !self.available {
                return Err(RuntimeError::BackendUnavailable {
                    backend: self.id.into(),
                    reason: "disabled in test".into(),
                });
            }
            Ok(Box::new(MockStepDevice::new(
                spec.effective_model_name(self.id),
                ModelConfig::qwen4_35b(),
                vec![99],
                vec![7, 99],
            )))
        }
    }

    let mut catalog = BackendCatalog::new();
    catalog
        .register(Box::new(StubFactory {
            id: "cuda",
            priority: 100,
            available: false,
        }))
        .register(Box::new(StubFactory {
            id: "vulkan",
            priority: 80,
            available: true,
        }))
        .register(mock::factory());

    let listed = catalog.list();
    assert_eq!(listed.len(), 3);
    assert_eq!(listed[0].id, "cuda");
    assert_eq!(listed[1].id, "vulkan");
    assert_eq!(listed[2].id, "mock");

    // "auto" skips unavailable "cuda" and resolves to available "vulkan".
    assert_eq!(catalog.resolve("auto").unwrap().id(), "vulkan");
    assert_eq!(catalog.resolve("VULKAN").unwrap().id(), "vulkan");
    assert_eq!(
        catalog.resolve("cuda").err().unwrap().code(),
        "backend_unavailable"
    );
    assert_eq!(
        catalog.resolve("rocm").err().unwrap().code(),
        "invalid_input"
    );

    let mut spec = BackendLoadSpec::new("/models/qwen4-35b");
    spec.extra
        .insert("scripted_tokens".into(), "42,248046".into());
    let driver = catalog.open("mock", &spec).expect("open mock via catalog");
    assert_eq!(driver.backend_id(), "mock");
    assert_eq!(driver.served_name(), "qwen4-35b");
    let out = driver
        .generate_stream(
            &GenerateRequest::new(vec![1], SamplingParams::default()),
            &mut |_| true,
        )
        .expect("generate via catalog");
    assert_eq!(out.generated_ids, vec![42]);

    let mut ms = MemoryStats {
        rss_gib: 1.5,
        ..Default::default()
    };
    ms.metadata.insert("cuda_graph".into(), "true".into());
    let encoded = serde_json::to_string(&ms).unwrap();
    assert!(encoded.contains("\"cuda_graph\":\"true\""));

    assert_eq!(DType::from_safetensors_str("BF16").unwrap(), DType::Bf16);
    assert_eq!(DType::Bf16.elem_bytes(), Some(2));
    assert_eq!(DType::TrellisW15.elem_bytes(), None);
    assert_eq!(DType::from_safetensors_str("I64").unwrap(), DType::I64);
    assert_eq!(DType::I64.elem_bytes(), Some(8));
    assert!(DType::from_safetensors_str("COMPLEX128").is_err());

    // Unknown --backend-opt rejected cleanly by MockBackendFactory.
    let mut bad_spec = BackendLoadSpec::new(".");
    bad_spec.extra.insert("bogus_opt".into(), "1".into());
    assert_eq!(
        catalog.open("mock", &bad_spec).err().unwrap().code(),
        "invalid_input"
    );
    let diags = catalog.diagnose_all();
    assert_eq!(diags.len(), 3);
    assert_eq!(
        diags[2].1.details.get("mode").map(String::as_str),
        Some("0-gpu-deterministic")
    );
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TraceEvent {
    Reset,
    Prefill(u32),
    Decode(u32, usize),
}

struct TracingDevice {
    cfg: ModelConfig,
    active_tag: Option<u32>,
    step: usize,
    log: Arc<Mutex<Vec<TraceEvent>>>,
}

impl StepDevice for TracingDevice {
    fn backend_id(&self) -> &str {
        "trace"
    }
    fn served_name(&self) -> &str {
        "trace-model"
    }
    fn model_config(&self) -> &ModelConfig {
        &self.cfg
    }
    fn default_stop_ids(&self) -> &[u32] {
        &[999]
    }
    fn reset(&mut self) -> Result<()> {
        self.active_tag = None;
        self.step = 0;
        self.log.lock().unwrap().push(TraceEvent::Reset);
        Ok(())
    }
    fn memory_stats(&self) -> Result<MemoryStats> {
        Ok(MemoryStats::default())
    }
    fn prefill_step(&mut self, prompt_ids: &[u32], _mode: StepMode) -> Result<StepOutput> {
        let tag = prompt_ids[0];
        self.active_tag = Some(tag);
        self.step = 0;
        self.log.lock().unwrap().push(TraceEvent::Prefill(tag));
        std::thread::sleep(std::time::Duration::from_millis(2));
        Ok(StepOutput::Tokens(vec![tag * 100]))
    }
    fn decode_step(&mut self, _last_token: u32, _mode: StepMode) -> Result<StepOutput> {
        let tag = self.active_tag.expect("decode without active session");
        self.step += 1;
        self.log
            .lock()
            .unwrap()
            .push(TraceEvent::Decode(tag, self.step));
        std::thread::sleep(std::time::Duration::from_millis(1));
        if self.step >= 4 {
            Ok(StepOutput::Tokens(vec![999]))
        } else {
            Ok(StepOutput::Tokens(vec![tag * 100 + self.step as u32]))
        }
    }
}

#[test]
fn concurrent_sessions_never_interleave_and_huge_max_tokens_is_bounded() {
    use std::sync::Barrier;

    let log = Arc::new(Mutex::new(Vec::new()));
    let driver = Arc::new(GenerationDriver::new(Box::new(TracingDevice {
        cfg: ModelConfig::qwen4_35b(),
        active_tag: None,
        step: 0,
        log: Arc::clone(&log),
    })));

    // Concurrent Request A (tag=1) and Request B (tag=2) must serialize whole sessions.
    let barrier = Arc::new(Barrier::new(2));
    let d_a = Arc::clone(&driver);
    let b_a = Arc::clone(&barrier);
    let th_a = std::thread::spawn(move || {
        b_a.wait();
        let req = GenerateRequest::new(
            vec![1],
            SamplingParams {
                max_tokens: 16,
                ..Default::default()
            },
        );
        d_a.generate_stream(&req, &mut |_| true).expect("req A")
    });
    let d_b = Arc::clone(&driver);
    let b_b = Arc::clone(&barrier);
    let th_b = std::thread::spawn(move || {
        b_b.wait();
        let req = GenerateRequest::new(
            vec![2],
            SamplingParams {
                max_tokens: 16,
                ..Default::default()
            },
        );
        d_b.generate_stream(&req, &mut |_| true).expect("req B")
    });

    let out_a = th_a.join().unwrap();
    let out_b = th_b.join().unwrap();
    assert_eq!(out_a.generated_ids, vec![100, 101, 102, 103]);
    assert_eq!(out_b.generated_ids, vec![200, 201, 202, 203]);

    // Verify the trace is two strictly contiguous sessions with zero interleaving.
    {
        let events = log.lock().unwrap();
        assert_eq!(events.len(), 12);
        for chunk in events.as_chunks::<6>().0 {
            assert_eq!(chunk[0], TraceEvent::Reset);
            let TraceEvent::Prefill(tag) = chunk[1] else {
                panic!("expected Prefill after Reset, got {:?}", chunk[1]);
            };
            for s in 1..=4 {
                assert_eq!(chunk[1 + s], TraceEvent::Decode(tag, s));
            }
        }
    }

    // Huge max_tokens must not OOM on upfront allocation (bounded at 4096).
    let huge_req = GenerateRequest::new(
        vec![3],
        SamplingParams {
            max_tokens: usize::MAX,
            ..Default::default()
        },
    );
    let out_huge = driver
        .generate_stream(&huge_req, &mut |_| true)
        .expect("bounded huge max_tokens");
    assert_eq!(out_huge.generated_ids, vec![300, 301, 302, 303]);
    assert_eq!(out_huge.finish_reason, FinishReason::Stop);
}

#[test]
fn argmax_logits_excludes_infinities_and_nans() {
    assert_eq!(argmax_logits(&[1.0f32, f32::INFINITY]).unwrap(), 0);
    assert_eq!(
        argmax_logits(&[f32::INFINITY, f32::NEG_INFINITY, f32::NAN]).unwrap(),
        0
    );
    assert_eq!(argmax_logits(&[f32::INFINITY, 2.5, 2.5, 1.0]).unwrap(), 1);
}

#[test]
fn reentrant_memory_stats_and_mutating_calls_never_deadlock_and_cancel_skips_prefill() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let log = Arc::new(Mutex::new(Vec::new()));
    let driver = Arc::new(GenerationDriver::new(Box::new(TracingDevice {
        cfg: ModelConfig::qwen4_35b(),
        active_tag: None,
        step: 0,
        log: Arc::clone(&log),
    })));

    // Reentrant `memory_stats()` succeeds via cache; reentrant `reset()` returns Err instead of deadlocking.
    let saw_stats = Arc::new(AtomicUsize::new(0));
    let saw_reentrant_err = Arc::new(AtomicBool::new(false));
    let drv_cb = Arc::clone(&driver);
    let stats_cb = Arc::clone(&saw_stats);
    let err_cb = Arc::clone(&saw_reentrant_err);
    let req = GenerateRequest::new(
        vec![1],
        SamplingParams {
            max_tokens: 4,
            ..Default::default()
        },
    );
    let out = driver
        .generate_stream(&req, &mut |_| {
            assert!(drv_cb.memory_stats().is_ok());
            stats_cb.fetch_add(1, Ordering::Relaxed);
            if drv_cb.reset().is_err() {
                err_cb.store(true, Ordering::Relaxed);
            }
            true
        })
        .expect("reentrant callback must not deadlock");
    assert_eq!(out.generated_ids, vec![100, 101, 102, 103]);
    assert_eq!(saw_stats.load(Ordering::Relaxed), 4);
    assert!(saw_reentrant_err.load(Ordering::Relaxed));

    // Pre-prefill cancellation skips device reset/prefill completely.
    let before = log.lock().unwrap().len();
    let cancelled = driver
        .generate_stream_with_cancel(&req, &|| true, &mut |_| true)
        .expect("pre-cancelled generation");
    assert_eq!(cancelled.finish_reason, FinishReason::Cancelled);
    assert!(cancelled.generated_ids.is_empty());
    assert_eq!(log.lock().unwrap().len(), before);
}

struct CancelHookDevice {
    cfg: ModelConfig,
    cancel_on_reset: Arc<std::sync::atomic::AtomicBool>,
    flip_in_reset: bool,
    prefills: Arc<std::sync::atomic::AtomicUsize>,
    entered_prefill: Option<std::sync::mpsc::Sender<()>>,
    release_prefill: Option<std::sync::mpsc::Receiver<()>>,
}

impl StepDevice for CancelHookDevice {
    fn backend_id(&self) -> &str {
        "hook"
    }
    fn served_name(&self) -> &str {
        "hook-model"
    }
    fn model_config(&self) -> &ModelConfig {
        &self.cfg
    }
    fn default_stop_ids(&self) -> &[u32] {
        &[999]
    }
    fn reset(&mut self) -> Result<()> {
        if self.flip_in_reset {
            self.cancel_on_reset
                .store(true, std::sync::atomic::Ordering::Release);
        }
        Ok(())
    }
    fn prefill_step(&mut self, _: &[u32], _: StepMode) -> Result<StepOutput> {
        self.prefills
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(tx) = self.entered_prefill.take() {
            let _ = tx.send(());
        }
        if let Some(rx) = self.release_prefill.take() {
            rx.recv_timeout(std::time::Duration::from_secs(5))
                .expect("holder timed out before explicit test release");
        }
        Ok(StepOutput::Tokens(vec![999]))
    }
    fn decode_step(&mut self, _: u32, _: StepMode) -> Result<StepOutput> {
        Ok(StepOutput::Tokens(vec![999]))
    }
    fn memory_stats(&self) -> Result<MemoryStats> {
        Ok(MemoryStats::default())
    }
}

#[test]
fn cancellation_wakes_queued_waiter_and_skips_prefill_after_reset() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    // 1. Cancellation during `reset()` must skip `prefill_step()`.
    let cancel_reset = Arc::new(AtomicBool::new(false));
    let prefills = Arc::new(AtomicUsize::new(0));
    let drv1 = GenerationDriver::new(Box::new(CancelHookDevice {
        cfg: ModelConfig::qwen4_35b(),
        cancel_on_reset: Arc::clone(&cancel_reset),
        flip_in_reset: true,
        prefills: Arc::clone(&prefills),
        entered_prefill: None,
        release_prefill: None,
    }));
    let req = GenerateRequest::new(vec![1], SamplingParams::default());
    let out = drv1
        .generate_stream_with_cancel(&req, &|| cancel_reset.load(Ordering::Acquire), &mut |_| {
            true
        })
        .unwrap();
    assert_eq!(out.finish_reason, FinishReason::Cancelled);
    assert_eq!(prefills.load(Ordering::Relaxed), 0);

    // 2. Deterministic queued-waiter cancellation: holder blocks on `release_rx` until AFTER the
    //    waiter exits; waiter's predicate returns false on pre-check (#1) and initial acquire (#2),
    //    forcing a condvar wait, and returns true on retry (#3+) while calling `memory_stats()`.
    let prefills2 = Arc::new(AtomicUsize::new(0));
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let drv2 = Arc::new(GenerationDriver::new(Box::new(CancelHookDevice {
        cfg: ModelConfig::qwen4_35b(),
        cancel_on_reset: Arc::new(AtomicBool::new(false)),
        flip_in_reset: false,
        prefills: Arc::clone(&prefills2),
        entered_prefill: Some(entered_tx),
        release_prefill: Some(release_rx),
    })));
    let (holder_done_tx, holder_done_rx) = std::sync::mpsc::channel();
    let d_hold = Arc::clone(&drv2);
    let r_hold = req.clone();
    let holder = std::thread::spawn(move || {
        let res = d_hold.generate_stream(&r_hold, &mut |_| true);
        let _ = holder_done_tx.send(res);
    });
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("holder entered prefill_step");

    let polls = Arc::new(AtomicUsize::new(0));
    let (waiter_tx, waiter_rx) = std::sync::mpsc::channel();
    let d_wait = Arc::clone(&drv2);
    let p_wait = Arc::clone(&polls);
    let r_wait = req;
    let waiter = std::thread::spawn(move || {
        let res = d_wait.generate_stream_with_cancel(
            &r_wait,
            &|| {
                assert!(d_wait.memory_stats().is_ok());
                p_wait.fetch_add(1, Ordering::AcqRel) + 1 >= 3
            },
            &mut |_| true,
        );
        let _ = waiter_tx.send(res);
    });
    let waited = waiter_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("queued waiter deadlocked or hung while holder still held lease")
        .unwrap();
    assert_eq!(waited.finish_reason, FinishReason::Cancelled);
    assert!(polls.load(Ordering::Acquire) >= 3);
    assert_eq!(prefills2.load(Ordering::Relaxed), 1);

    release_tx
        .send(())
        .expect("holder still blocked on release");
    holder_done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("holder hung after explicit release")
        .unwrap();
    waiter.join().unwrap();
    holder.join().unwrap();
}

#[test]
fn from_topology_json_rejects_ngram_overflow_and_unifies_rotary_parsing() {
    let bad_ng = json!({"model_type": "qwen4_moe", "text_config": {"ngram_size": u64::MAX, "heads_per_ngram": 8}});
    assert!(ModelConfig::from_topology_json(&bad_ng).is_err());
    let bad_prf =
        json!({"model_type": "qwen4_moe", "text_config": {"partial_rotary_factor": "0.5"}});
    assert!(ModelConfig::from_topology_json(&bad_prf).is_err());
    let dual_prf = json!({"model_type": "qwen4_moe", "text_config": {"head_dim": 256, "partial_rotary_factor": 0.25, "rope_parameters": {"partial_rotary_factor": 0.5}}});
    let cfg = ModelConfig::from_topology_json(&dual_prf).unwrap();
    assert_eq!(cfg.qsa_rot_dim, 128);
    assert_eq!(cfg.rope.rot_dim(), 128);
}
