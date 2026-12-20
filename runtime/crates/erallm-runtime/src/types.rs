//! Core platform-agnostic request, sampling, outcome, and telemetry data types.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::error::{Result, RuntimeError};

/// Maximum supported `top_logprobs` count matching OpenAI `/v1/chat/completions`.
pub const MAX_TOP_LOGPROBS: usize = 20;

fn default_repetition_penalty() -> f32 {
    1.0
}

/// Token sampling and stopping parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SamplingParams {
    /// Sampling temperature (`0.0` = deterministic greedy argmax).
    pub temperature: f32,
    /// Nucleus sampling cumulative probability threshold `(0.0, 1.0]`.
    pub top_p: f32,
    /// Keep only the `top_k` highest logits before sampling (`0` = disabled).
    #[serde(default)]
    pub top_k: usize,
    /// Drop tokens whose probability is below `min_p * p_max` (`0.0` = disabled, `[0.0, 1.0]`).
    #[serde(default)]
    pub min_p: f32,
    /// Deterministic RNG seed when `temperature > 0.0`.
    pub rng_seed: u64,
    /// Maximum number of new tokens to generate.
    pub max_tokens: usize,
    /// Stop token IDs (empty when `ignore_eos` is enabled).
    pub stop_ids: Vec<u32>,
    /// Ignore model EOS stop tokens (used by fixed-length throughput benchmarks).
    pub ignore_eos: bool,
    /// Multiplicative repetition penalty across prompt and generated tokens (`1.0` = disabled, `> 0.0`).
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
    /// Additive presence penalty subtracted once per distinct generated token (`[-2.0, 2.0]`).
    #[serde(default)]
    pub presence_penalty: f32,
    /// Additive frequency penalty subtracted per occurrence in generated tokens (`[-2.0, 2.0]`).
    #[serde(default)]
    pub frequency_penalty: f32,
    /// Emit per-token FP64 log-probability summaries on [`TokenEvent::logprob`].
    #[serde(default)]
    pub logprobs: bool,
    /// Number of top alternative token log-probabilities (`0..=20`, requires `logprobs == true`).
    #[serde(default)]
    pub top_logprobs: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            rng_seed: 0,
            max_tokens: 256,
            stop_ids: Vec::new(),
            ignore_eos: false,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logprobs: false,
            top_logprobs: 0,
        }
    }
}

impl SamplingParams {
    /// Return `true` when any repetition, presence, or frequency penalty is non-default.
    pub fn has_penalties(&self) -> bool {
        self.repetition_penalty != 1.0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
    }

    /// Return `true` when a `top_k` / `min_p` logit filter changes the sampled distribution
    /// (never at greedy temperature, where both filters keep the argmax).
    pub fn has_logit_filters(&self) -> bool {
        self.temperature > 1e-6 && (self.top_k > 0 || self.min_p > 0.0)
    }

    /// Return `true` when these sampling parameters require full-vocabulary [`crate::StepMode::Logits`].
    pub fn requires_logits_lane(&self) -> bool {
        self.temperature > 1e-6 || self.has_penalties() || self.logprobs
    }

    /// Validate finite bounds on temperature, top_p, penalties, and logprob settings.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(RuntimeError::InvalidInput(format!(
                "temperature must be finite and >= 0.0, got {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(RuntimeError::InvalidInput(format!(
                "top_p must be finite in (0.0, 1.0], got {}",
                self.top_p
            )));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(RuntimeError::InvalidInput(format!(
                "min_p must be finite in [0.0, 1.0], got {}",
                self.min_p
            )));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(RuntimeError::InvalidInput(format!(
                "repetition_penalty must be finite and > 0.0, got {}",
                self.repetition_penalty
            )));
        }
        if !self.presence_penalty.is_finite() || !(-2.0..=2.0).contains(&self.presence_penalty) {
            return Err(RuntimeError::InvalidInput(format!(
                "presence_penalty must be finite in [-2.0, 2.0], got {}",
                self.presence_penalty
            )));
        }
        if !self.frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&self.frequency_penalty) {
            return Err(RuntimeError::InvalidInput(format!(
                "frequency_penalty must be finite in [-2.0, 2.0], got {}",
                self.frequency_penalty
            )));
        }
        if self.top_logprobs > MAX_TOP_LOGPROBS {
            return Err(RuntimeError::InvalidInput(format!(
                "top_logprobs must be in 0..={MAX_TOP_LOGPROBS}, got {}",
                self.top_logprobs
            )));
        }
        if self.top_logprobs > 0 && !self.logprobs {
            return Err(RuntimeError::InvalidInput(
                "top_logprobs > 0 requires logprobs = true".into(),
            ));
        }
        Ok(())
    }
}

/// Stateful per-step logit constraint hook applied before sampling in [`crate::StepMode::Logits`].
pub trait LogitMask: Send {
    /// Reset automaton state before starting a generation request.
    fn reset(&mut self) {}

    /// Whether the driver may fall back to the pre-mask finite argmax if masking leaves zero
    /// finite logits. Permissive masks default to `true`; strict grammar masks (e.g. JSON mode)
    /// override this to `false` so they fail closed rather than emitting invalid syntax or early EOS.
    fn allow_empty_fallback(&self) -> bool {
        true
    }

    /// Return `true` when the mask permits a clean stop/EOF at the current state.
    /// Strict grammar masks (`allow_empty_fallback() == false`) override this so empty backend
    /// batches or stop IDs cannot terminate with `FinishReason::Stop` before completion.
    fn is_complete(&self) -> bool {
        true
    }

    /// Constrain `logits` in place (disallowed tokens set to `f32::NEG_INFINITY`).
    fn mask_logits(&mut self, logits: &mut [f32]);

    /// Advance mask state after `token_id` is chosen and committed.
    fn accept_token(&mut self, token_id: u32);
}

/// Token-ID generation request passed across the [`crate::GenerationDriver`] interface.
#[derive(Clone)]
#[non_exhaustive]
pub struct GenerateRequest {
    /// Encoded prompt token IDs (must be non-empty).
    pub prompt_ids: Vec<u32>,
    /// Sampling and stop controls.
    pub sampling: SamplingParams,
    /// Optional per-step logit constraint hook (forces [`crate::StepMode::Logits`]).
    pub logit_mask: Option<Arc<Mutex<dyn LogitMask>>>,
}

impl fmt::Debug for GenerateRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GenerateRequest")
            .field("prompt_ids", &self.prompt_ids)
            .field("sampling", &self.sampling)
            .field("has_logit_mask", &self.logit_mask.is_some())
            .finish()
    }
}

impl PartialEq for GenerateRequest {
    fn eq(&self, other: &Self) -> bool {
        let mask_eq = match (&self.logit_mask, &other.logit_mask) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        self.prompt_ids == other.prompt_ids && self.sampling == other.sampling && mask_eq
    }
}

impl GenerateRequest {
    /// Construct a new generation request without a logit constraint mask.
    pub fn new(prompt_ids: Vec<u32>, sampling: SamplingParams) -> Self {
        Self {
            prompt_ids,
            sampling,
            logit_mask: None,
        }
    }

    /// Attach a stateful [`LogitMask`] constraint hook to this request.
    pub fn with_logit_mask(mut self, mask: Box<dyn LogitMask>) -> Self {
        self.logit_mask = Some(Arc::new(Mutex::new(BoxedLogitMask(mask))));
        self
    }

    /// Return `true` if a [`LogitMask`] hook is attached.
    pub fn has_logit_mask(&self) -> bool {
        self.logit_mask.is_some()
    }

    /// Validate request invariants against the model vocabulary size.
    pub fn validate(&self, vocab_size: usize) -> Result<()> {
        validate_prompt_ids(&self.prompt_ids, vocab_size)?;
        self.sampling.validate()
    }
}

/// Shared single-owner prompt token validation (non-empty and strictly `< vocab_size`).
pub(crate) fn validate_prompt_ids(prompt_ids: &[u32], vocab_size: usize) -> Result<()> {
    if prompt_ids.is_empty() {
        return Err(RuntimeError::InvalidInput(
            "prompt_ids must contain at least one token".into(),
        ));
    }
    for (idx, &tok) in prompt_ids.iter().enumerate() {
        if (tok as usize) >= vocab_size {
            return Err(RuntimeError::InvalidInput(format!(
                "prompt_ids[{idx}]={tok} >= vocab_size {vocab_size}"
            )));
        }
    }
    Ok(())
}

struct BoxedLogitMask(Box<dyn LogitMask>);

impl LogitMask for BoxedLogitMask {
    fn reset(&mut self) {
        self.0.reset();
    }

    fn allow_empty_fallback(&self) -> bool {
        self.0.allow_empty_fallback()
    }

    fn is_complete(&self) -> bool {
        self.0.is_complete()
    }

    fn mask_logits(&mut self, logits: &mut [f32]) {
        self.0.mask_logits(logits);
    }

    fn accept_token(&mut self, token_id: u32) {
        self.0.accept_token(token_id);
    }
}

/// Reason why token generation terminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FinishReason {
    /// Stopped on an EOS/stop token or stop sequence.
    Stop,
    /// Reached `max_tokens`.
    Length,
    /// Stopped early by the streaming consumer callback.
    Cancelled,
}

impl FinishReason {
    /// OpenAI wire representation (`"stop"` or `"length"`).
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop | Self::Cancelled => "stop",
            Self::Length => "length",
        }
    }
}

/// Per-step token log-probability summary computed in FP64 from post-penalty, post-mask,
/// unscaled (`T = 1.0`) logits.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct TokenLogprob {
    /// Selected token ID.
    pub token_id: u32,
    /// Natural log-probability of `token_id` (finite, `<= 0.0`).
    pub logprob: f32,
    /// Top-`k` `(token_id, logprob)` pairs ordered descending by log-probability, ascending by ID.
    pub top_logprobs: Vec<(u32, f32)>,
}

/// Per-step streamed token event emitted by [`crate::GenerationDriver::generate_stream`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct TokenEvent {
    /// Generated token ID.
    pub token_id: u32,
    /// Zero-based completion step index.
    pub step: usize,
    /// Whether this token matched a configured stop/EOS ID.
    pub is_eos: bool,
    /// Optional FP64 log-probability payload when [`SamplingParams::logprobs`] is enabled.
    pub logprob: Option<Box<TokenLogprob>>,
}

/// Summary returned after a streaming generation completes.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct GenerateOutcome {
    /// Generated token IDs (excluding any stop token that terminated generation).
    pub generated_ids: Vec<u32>,
    /// Terminal stop condition.
    pub finish_reason: FinishReason,
    /// Number of input prompt tokens processed.
    pub prompt_tokens: usize,
    /// Number of completion tokens produced.
    pub completion_tokens: usize,
    /// Prompt prefill duration in seconds (0.0 if unmeasured).
    pub prefill_secs: f64,
    /// Decode duration in seconds (0.0 if unmeasured).
    pub decode_secs: f64,
}

/// Platform-agnostic device and host memory telemetry reported by any [`crate::StepDevice`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MemoryStats {
    /// Device memory occupied by resident model weights (GiB).
    pub vram_weights_gib: f64,
    /// Current device memory allocated (GiB).
    pub vram_allocated_gib: f64,
    /// Peak device memory allocated (GiB).
    pub vram_peak_gib: f64,
    /// Host RAM occupied by RAM-resident `Q4PLES1\0` PLE & embeddings (GiB).
    pub host_ram_ple_embed_gib: f64,
    /// Peak host RAM footprint (GiB).
    pub host_ram_peak_gib: f64,
    /// Current or peak process RSS (GiB).
    pub rss_gib: f64,
    /// Open backend-specific telemetry attributes (e.g. `("cuda_graph", "true")`, `("mtp", "true")`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}
