//! Narrow dual-lane hardware execution seam ([`StepDevice`]) and telemetry observer ([`MetricsSink`]).

use crate::config::ModelConfig;
use crate::error::Result;
use crate::sampler::SplitMix64;
use crate::types::{GenerateOutcome, MemoryStats, TokenEvent};

/// Execution lane selected by [`crate::GenerationDriver`] per request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StepMode {
    /// Fast greedy lane: hardware emits verified token IDs directly without full-vocab logits D2H
    /// (e.g., CUDA Graph 8-byte GPU argmax or Metal native `M=3` MTP speculative draft-verify).
    Greedy,
    /// Full-vocabulary FP32 logits lane: hardware returns logits so [`crate::GenerationDriver`]
    /// applies one shared deterministic Rust sampler (`temperature`, `top_p`, `rng_seed`).
    Logits,
}

/// Output produced by one [`StepDevice::prefill_step`] or [`StepDevice::decode_step`] call.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum StepOutput {
    /// Verified greedy/speculative token batch (`1` token for single-step, `1..=M` for Metal MTP,
    /// or empty slice when a finite test/mock script reaches end-of-stream).
    Tokens(Vec<u32>),
    /// Full-vocabulary FP32 logits for the next token position (length `vocab_size`).
    Logits(Vec<f32>),
}

/// Narrow hardware execution seam implemented by every accelerator adapter (`MetalStepDevice`,
/// `CudaStepDevice`, `MockStepDevice`, and future discrete-VRAM/CPU adapters).
///
/// Adapters own ONLY device state, prefill/decode kernel execution, and memory telemetry.
/// All validation, session serialization, stopping, cancellation, timing, sampling, and metrics
/// dispatch live in [`crate::GenerationDriver`].
///
/// Implementations need only be `Send` (never `Sync`): [`crate::GenerationDriver`] owns an
/// exclusive session mutex around `Box<dyn StepDevice>`, so mutating step methods take `&mut self`
/// and adapters never need redundant inner locks.
pub trait StepDevice: Send {
    /// Stable lowercase backend identifier (e.g. `"metal"`, `"cuda"`, `"mock"`).
    fn backend_id(&self) -> &str;

    /// Logical model identifier served over `/v1/models` and completions.
    fn served_name(&self) -> &str;

    /// Validated model architecture configuration.
    fn model_config(&self) -> &ModelConfig;

    /// Default EOS/stop token IDs used unless `SamplingParams::ignore_eos` is set.
    fn default_stop_ids(&self) -> &[u32];

    /// Vocabulary size (`model_config().vocab` by default).
    fn vocab_size(&self) -> usize {
        self.model_config().vocab
    }

    /// Active context capacity in tokens, if bounded by this backend (`None` if unbounded).
    fn max_context(&self) -> Option<usize> {
        None
    }

    /// Reset mutable KV/GDN/PLE recurrent sequence state between independent sessions.
    fn reset(&mut self) -> Result<()>;

    /// Query current device and host memory telemetry.
    fn memory_stats(&self) -> Result<MemoryStats>;

    /// Prefill `prompt_ids` and return either the first verified token batch (`StepMode::Greedy`)
    /// or full-vocabulary FP32 logits (`StepMode::Logits`).
    fn prefill_step(&mut self, prompt_ids: &[u32], mode: StepMode) -> Result<StepOutput>;

    /// Advance decode state by `last_token` and return either the next verified token batch
    /// (`StepMode::Greedy`) or full-vocabulary FP32 logits (`StepMode::Logits`).
    fn decode_step(&mut self, last_token: u32, mode: StepMode) -> Result<StepOutput>;

    /// Optional hardware-accelerated speculative rejection sampling step for `temperature > 1e-6`.
    ///
    /// Adapters MUST respect request boundaries before committing device state:
    /// - Return `Ok(None)` when `max_emit <= 1` so the caller uses single-token `decode_step`.
    /// - Cap speculative candidate width to `<= max_emit` so committed tokens never exceed remaining budget.
    /// - If any emitted token matches `stop_ids`, commit and return only through that first stop token.
    ///
    /// Returns:
    /// - `Ok(Some(tokens))`: adapter verified `M in 2..=max_emit` candidates, ran exact rejection
    ///   sampling using `(temperature, top_p, rng)`, committed the bounded accepted prefix atomically,
    ///   and emitted `1..=M` verified tokens (or `vec![]` at end-of-stream).
    /// - `Ok(None)`: adapter does not perform speculative sampling on this step (default for all
    ///   backends including `MetalStepDevice`, or when `max_emit <= 1` / no drafts are available).
    ///   [`crate::GenerationDriver`] then invokes [`StepDevice::decode_step`] with `StepMode::Logits`.
    fn decode_spec_sampled_step(
        &mut self,
        last_token: u32,
        temperature: f32,
        top_p: f32,
        max_emit: usize,
        stop_ids: &[u32],
        rng: &mut SplitMix64,
    ) -> Result<Option<Vec<u32>>> {
        let _ = (last_token, temperature, top_p, max_emit, stop_ids, rng);
        Ok(None)
    }
}

/// Optional observer trait (inversion seam for telemetry/metrics adapters).
pub trait MetricsSink: Send + Sync {
    /// Record prompt prefill completion.
    fn on_prefill(&self, prompt_tokens: usize, elapsed_secs: f64);

    /// Record a generated token event.
    fn on_token(&self, event: &TokenEvent);

    /// Record request completion summary.
    fn on_complete(&self, outcome: &GenerateOutcome);
}

/// Zero-overhead no-op implementation of [`MetricsSink`].
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopMetricsSink;

impl MetricsSink for NoopMetricsSink {
    fn on_prefill(&self, _prompt_tokens: usize, _elapsed_secs: f64) {}
    fn on_token(&self, _event: &TokenEvent) {}
    fn on_complete(&self, _outcome: &GenerateOutcome) {}
}
