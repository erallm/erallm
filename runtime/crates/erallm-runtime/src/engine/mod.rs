//! Shared Layer-1 session & speculative execution engine (`#![forbid(unsafe_code)]`, ADR-0004).
//!
//! Unifies environment parsing, device health & contention tracking, host-RAM LRU hybrid prefix
//! caching, adaptive speculative width/PLD/Dinkelbach control, and `StepDevice` orchestration
//! behind one narrow [`SpecHardwareAdapter`] seam implemented by `erallm-metal` and `erallm-cuda`.

pub mod adapter;
mod candidates;
pub mod config;
pub mod controller;
pub mod health;
pub mod prefix;
pub mod session;

pub use adapter::{
    HardwareCapabilities, SnapshotSizeEstimate, SpecHardwareAdapter, SpecStepOutcome,
};
pub use config::{
    dinkelbach_from_csv, validate_sampling_params, validate_token_id, validate_token_ids,
    SpecEnvConfig, SpecEnvNames, SpecWidthPolicy, CUDA_SPEC_ENV_NAMES, DEFAULT_MIN_PREFIX_LEN,
    DEFAULT_PREFIX_CACHE_MIB, METAL_SPEC_ENV_NAMES, QWEN_NEWLINE_TOKENS,
};
pub use controller::{AutoWidthStrategy, SpecController, SpecControllerConfig, SpecTelemetry};
pub use health::{ContentionGuard, ContentionRegistry, ContentionTracker, DeviceHealthState};
pub use prefix::{HybridPrefixCache, StampedPrefixSnapshot};
pub use session::SpecSessionEngine;

#[cfg(test)]
mod session_tests;
#[cfg(test)]
mod tests;
