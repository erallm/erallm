//! L1 **Runtime** core for EraLLM: native `erallm-checkpoint` v1 configuration
//! ([`checkpoint`]), architecture configs, error hierarchy, narrow dual-lane [`StepDevice`]
//! seam, deep [`GenerationDriver`], deterministic sampler, **Speculative Decoding** policy,
//! telemetry [`MetricsSink`], and 0-GPU [`MockStepDevice`].
#![forbid(unsafe_code)]
#![warn(clippy::exhaustive_structs, clippy::exhaustive_enums)]

// The Backend seam modules below are implemented, constructed, and matched by the sibling
// Backend crates (`erallm-metal`, `erallm-cuda`) in lockstep with this crate, so their types stay
// exhaustive. The user-facing API (`catalog`, `types`, `generation`, `speculative_mode`, `error`)
// is `#[non_exhaustive]`, enforced by the crate-level lints above.
#[allow(clippy::exhaustive_structs, clippy::exhaustive_enums)]
pub mod backend;
pub mod catalog;
#[allow(clippy::exhaustive_structs, clippy::exhaustive_enums)]
pub mod checkpoint;
/// Model configuration parsed from the **Checkpoint** topology.
#[allow(clippy::exhaustive_structs, clippy::exhaustive_enums)]
pub mod config;
pub mod driver;
#[allow(clippy::exhaustive_structs, clippy::exhaustive_enums)]
pub mod engine;
pub mod error;
#[cfg(any(test, feature = "test-support"))]
pub mod fixtures;
pub mod generation;
pub mod mock;
/// Rotary position embedding configuration.
#[allow(clippy::exhaustive_structs, clippy::exhaustive_enums)]
pub mod rope;
pub mod rope_table;
pub mod sampler;
#[allow(clippy::exhaustive_structs, clippy::exhaustive_enums)]
pub mod speculative;
pub mod speculative_mode;
#[allow(clippy::exhaustive_structs, clippy::exhaustive_enums)]
pub mod speculative_sampling;
pub mod types;

pub use backend::{MetricsSink, NoopMetricsSink, StepDevice, StepMode, StepOutput};
pub use catalog::{
    BackendCatalog, BackendDescriptor, BackendDiagnostics, BackendFactory, BackendLoadSpec,
    DEFAULT_PREFILL_M,
};
pub use checkpoint::{CheckpointConfig, CheckpointMeta, QuantHint};
pub use config::{DType, ModelConfig, RopeConfig, MAX_MODEL_LAYERS};
pub use driver::GenerationDriver;
pub use error::{Result, RuntimeError};
pub use generation::GenerationDefaults;
pub use mock::{MockCounters, MockStepDevice};
pub use rope_table::RopeTable;
pub use sampler::{
    apply_logit_filters_in_place, apply_penalties_in_place, argmax_logits, compute_token_logprob,
    sample_logits, PenaltyTracker, SplitMix64, DEFAULT_RNG_SEED,
};
pub use speculative::{
    CopyBackoff, DinkelbachDepthSelector, PldGuardConfig, PldMatch, PrefixCacheIndex,
    PromptLookupDrafter, RoundCostCell, RoundCostTable, RoundCostVerdict, SpecCostGate,
    SpecGateConfig, SpecGateMode, QWEN4_CUDA_PRIOR, QWEN4_METAL_NAX_PRIOR, QWEN4_METAL_SIMD_PRIOR,
};
pub use speculative_mode::{
    parse_num_speculative_tokens, resolve_speculative, MtpAvailability, ResolvedSpeculativeConfig,
    SpeculativeMode, MAX_SPECULATIVE_TOKENS, MTP_TENSOR_PREFIX,
};
pub use speculative_sampling::{
    exact_acceptance_and_residual, speculative_rejection_sample,
    speculative_rejection_sample_point_mass, target_probs, target_probs_into, DraftProposal,
    SpecSampleOutcome,
};
pub use types::{
    FinishReason, GenerateOutcome, GenerateRequest, LogitMask, MemoryStats, SamplingParams,
    TokenEvent, TokenLogprob, MAX_TOP_LOGPROBS,
};

#[cfg(test)]
mod api_parity_tests;
#[cfg(test)]
mod checkpoint_review_tests;
#[cfg(test)]
mod checkpoint_tests;
#[cfg(test)]
mod context_tests;
#[cfg(test)]
mod speculative_replay_tests;
#[cfg(test)]
mod speculative_sampling_tests;
#[cfg(test)]
mod tests;
