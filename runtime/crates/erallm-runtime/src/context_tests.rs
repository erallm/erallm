//! Unit tests for P0-2 (`auto` skips `mock`) and P0-1/P1-12 (`max_context` & `ContextLengthExceeded`).

use super::*;

struct UnavailableHwFactory {
    id: &'static str,
}

impl BackendFactory for UnavailableHwFactory {
    fn id(&self) -> &'static str {
        self.id
    }

    fn priority(&self) -> u8 {
        100
    }

    fn is_available(&self) -> bool {
        false
    }

    fn open(&self, _spec: &BackendLoadSpec) -> Result<Box<dyn StepDevice>> {
        Err(RuntimeError::BackendUnavailable {
            backend: self.id.into(),
            reason: "unavailable in test".into(),
        })
    }
}

#[test]
fn auto_skips_mock_with_actionable_error_while_explicit_mock_works() {
    let mock_factory = mock::factory();
    assert!(mock_factory.is_available());
    assert!(!mock_factory.auto_selectable());

    let mut catalog = BackendCatalog::new();
    catalog
        .register(Box::new(UnavailableHwFactory { id: "metal" }))
        .register(Box::new(UnavailableHwFactory { id: "cuda" }))
        .register(mock_factory);

    // Neither `"auto"` nor `""` may silently select `mock`.
    for req in ["auto", "AUTO", ""] {
        let err = catalog
            .resolve(req)
            .err()
            .expect("auto must not silently select mock");
        assert_eq!(err.code(), "backend_unavailable");
        let msg = err.to_string();
        assert!(msg.contains("--backend mock"), "{msg}");
        assert!(
            msg.contains("cargo install --locked erallm --features cuda"),
            "{msg}"
        );
    }

    // Explicit `--backend mock` continues to resolve and open identically.
    assert_eq!(catalog.resolve("mock").unwrap().id(), "mock");
    assert_eq!(catalog.resolve("MOCK").unwrap().id(), "mock");
    let spec = BackendLoadSpec::new(".");
    assert!(!spec.max_seq_explicit);
    let driver = catalog.open("mock", &spec).expect("explicit mock opens");
    assert_eq!(driver.backend_id(), "mock");
    assert_eq!(driver.max_context(), None);
}

#[test]
fn context_length_exceeded_error_display_and_code() {
    let err = RuntimeError::ContextLengthExceeded {
        prompt_tokens: 9000,
        max_context: 8192,
    };
    assert_eq!(err.code(), "context_length_exceeded");
    assert_eq!(
        err.to_string(),
        "This model's maximum context length is 8192 tokens. However, your request has 9000 input tokens."
    );
}

#[test]
fn mock_and_driver_max_context_and_overflow_enforcement() {
    let mut catalog = BackendCatalog::new();
    catalog.register(mock::factory());

    // Default spec (`max_seq_explicit == false`): mock reports `None` and stays unbounded.
    let default_spec = BackendLoadSpec::new(".");
    let unbounded = catalog.open("mock", &default_spec).unwrap();
    assert_eq!(unbounded.max_context(), None);

    // Explicit non-positive `max_seq` on mock also stays `None`.
    let mut non_pos = BackendLoadSpec::new(".");
    non_pos.max_seq_explicit = true;
    non_pos.max_seq = 0;
    assert_eq!(catalog.open("mock", &non_pos).unwrap().max_context(), None);

    // Explicit positive `max_seq` sets `max_context` and enforces overflow on prefill & decode.
    let mut bounded_spec = BackendLoadSpec::new(".");
    bounded_spec.max_seq_explicit = true;
    bounded_spec.max_seq = 4;
    bounded_spec
        .extra
        .insert("scripted_tokens".into(), "10,11,12,13".into());
    let bounded = catalog.open("mock", &bounded_spec).unwrap();
    assert_eq!(bounded.max_context(), Some(4));

    // Prompt length 5 > 4 fails with ContextLengthExceeded.
    let over_prompt = GenerateRequest::new(
        vec![1, 2, 3, 4, 5],
        SamplingParams {
            max_tokens: 1,
            ..Default::default()
        },
    );
    let err = bounded
        .generate_stream(&over_prompt, &mut |_| true)
        .unwrap_err();
    assert_eq!(err.code(), "context_length_exceeded");
    assert!(matches!(
        err,
        RuntimeError::ContextLengthExceeded {
            prompt_tokens: 5,
            max_context: 4
        }
    ));

    // Prompt length 4 == 4 succeeds for 1 emitted token (prefill only), fails on decode step 2.
    let exact_one = GenerateRequest::new(
        vec![1, 2, 3, 4],
        SamplingParams {
            max_tokens: 1,
            ..Default::default()
        },
    );
    let out1 = bounded.generate_stream(&exact_one, &mut |_| true).unwrap();
    assert_eq!(out1.generated_ids, vec![10]);

    let exact_two = GenerateRequest::new(
        vec![1, 2, 3, 4],
        SamplingParams {
            max_tokens: 2,
            ..Default::default()
        },
    );
    let err2 = bounded
        .generate_stream(&exact_two, &mut |_| true)
        .unwrap_err();
    assert_eq!(err2.code(), "context_length_exceeded");
    assert!(matches!(
        err2,
        RuntimeError::ContextLengthExceeded {
            prompt_tokens: 5,
            max_context: 4
        }
    ));

    // Direct StepDevice test: prefill 3 -> decode 1 (pos 4) succeeds -> next decode overflows.
    let mut dev = MockStepDevice::new("m", ModelConfig::qwen4_35b(), vec![], vec![10, 11, 12])
        .with_max_context(4);
    assert_eq!(dev.max_context(), Some(4));
    assert!(matches!(
        dev.prefill_step(&[1, 2, 3, 4, 5], StepMode::Greedy),
        Err(RuntimeError::ContextLengthExceeded {
            prompt_tokens: 5,
            max_context: 4
        })
    ));
    assert!(dev.prefill_step(&[1, 2, 3], StepMode::Greedy).is_ok());
    assert!(dev.decode_step(10, StepMode::Greedy).is_ok());
    assert!(matches!(
        dev.decode_step(11, StepMode::Greedy),
        Err(RuntimeError::ContextLengthExceeded {
            prompt_tokens: 5,
            max_context: 4
        })
    ));

    // Multi-token greedy batch clamps width to remaining context rather than overshooting.
    let mut batch_dev = MockStepDevice::new(
        "m-batch",
        ModelConfig::qwen4_35b(),
        vec![],
        vec![10, 11, 12, 13, 14],
    )
    .with_batch_size(3)
    .with_max_context(5);
    let _ = batch_dev
        .prefill_step(&[1, 2, 3], StepMode::Greedy)
        .unwrap();
    let step = batch_dev.decode_step(10, StepMode::Greedy).unwrap();
    assert_eq!(step, StepOutput::Tokens(vec![11, 12]));
    assert!(matches!(
        batch_dev.decode_step(12, StepMode::Greedy),
        Err(RuntimeError::ContextLengthExceeded {
            prompt_tokens: 6,
            max_context: 5
        })
    ));
}

#[test]
fn driver_check_prompt_capacity_guards_before_allocation() {
    let bounded_dev = MockStepDevice::new("m-cap", ModelConfig::qwen4_35b(), vec![], vec![1])
        .with_max_context(16);
    let bounded = GenerationDriver::new(Box::new(bounded_dev));
    assert!(bounded.check_prompt_capacity(1).is_ok());
    assert!(bounded.check_prompt_capacity(16).is_ok());
    for huge in [17usize, 1 << 30, usize::MAX] {
        let err = bounded.check_prompt_capacity(huge).unwrap_err();
        assert!(
            matches!(
                err,
                RuntimeError::ContextLengthExceeded {
                    prompt_tokens,
                    max_context: 16
                } if prompt_tokens == huge
            ),
            "{huge}: {err}"
        );
    }

    let unbounded = GenerationDriver::new(Box::new(MockStepDevice::new(
        "m-unbounded",
        ModelConfig::qwen4_35b(),
        vec![],
        vec![1],
    )));
    assert!(unbounded.check_prompt_capacity(16).is_ok());
}
