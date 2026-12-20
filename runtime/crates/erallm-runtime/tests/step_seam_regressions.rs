//! Step-seam invariant regressions (F17 & F18):
//! - F17: `MockStepDevice` rejects OOV prompt and decode token IDs matching `GenerationDriver`.
//! - F18: `GenerationDriver` rejects `StepOutput::Logits` when `StepMode::Greedy` was requested.

use erallm_runtime::{
    GenerateRequest, GenerationDriver, MemoryStats, MockStepDevice, ModelConfig, Result,
    SamplingParams, StepDevice, StepMode, StepOutput,
};

#[test]
fn f17_mock_step_device_rejects_oov_prompt_and_decode_tokens() {
    let cfg = ModelConfig::qwen4_35b();
    let vocab = cfg.vocab as u32;
    let mut device = MockStepDevice::new("test", cfg, vec![], vec![1]).with_max_context(4);

    assert!(device.prefill_step(&[], StepMode::Greedy).is_err());
    assert!(device
        .prefill_step(&[1, 1, 1, 1, 1], StepMode::Greedy)
        .is_err());
    let oov_err = device
        .prefill_step(&[u32::MAX], StepMode::Greedy)
        .expect_err("OOV prompt token must fail closed");
    assert!(oov_err.to_string().contains("vocab_size"), "{oov_err}");
    assert!(device.prefill_step(&[vocab], StepMode::Greedy).is_err());

    assert!(device.prefill_step(&[1], StepMode::Greedy).is_ok());
    let dec_err = device
        .decode_step(vocab, StepMode::Greedy)
        .expect_err("OOV decode token must fail closed");
    assert!(dec_err.to_string().contains("vocab_size"), "{dec_err}");
}

struct InvertedLaneDevice(ModelConfig);

impl StepDevice for InvertedLaneDevice {
    fn backend_id(&self) -> &str {
        "inverted"
    }
    fn served_name(&self) -> &str {
        "test"
    }
    fn model_config(&self) -> &ModelConfig {
        &self.0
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
    fn prefill_step(&mut self, _: &[u32], mode: StepMode) -> Result<StepOutput> {
        if mode == StepMode::Greedy {
            let mut logits = vec![0.0; self.vocab_size()];
            logits[7] = 1.0;
            Ok(StepOutput::Logits(logits))
        } else {
            Ok(StepOutput::Tokens(vec![7]))
        }
    }
    fn decode_step(&mut self, _: u32, _: StepMode) -> Result<StepOutput> {
        unreachable!("max_tokens == 1")
    }
}

#[test]
fn f18_driver_enforces_step_mode_reciprocally() {
    let driver = GenerationDriver::new(Box::new(InvertedLaneDevice(ModelConfig::qwen4_35b())));

    let mut greedy_params = SamplingParams::default();
    greedy_params.temperature = 0.0;
    greedy_params.max_tokens = 1;
    let greedy_err = driver
        .generate_stream(&GenerateRequest::new(vec![1], greedy_params), &mut |_| true)
        .expect_err("Logits output under Greedy mode must fail closed");
    assert!(
        greedy_err.to_string().contains("StepMode::Greedy"),
        "{greedy_err}"
    );

    let mut sampled_params = SamplingParams::default();
    sampled_params.temperature = 1.0;
    sampled_params.max_tokens = 1;
    let logits_err = driver
        .generate_stream(&GenerateRequest::new(vec![1], sampled_params), &mut |_| {
            true
        })
        .expect_err("Tokens output under Logits mode must fail closed");
    assert!(
        logits_err.to_string().contains("StepMode::Logits"),
        "{logits_err}"
    );
}
