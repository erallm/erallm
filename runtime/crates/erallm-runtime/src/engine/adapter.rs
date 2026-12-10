//! Narrow Layer-3 hardware adapter seam ([`SpecHardwareAdapter`]) consumed by
//! [`super::session::SpecSessionEngine`] (`#![forbid(unsafe_code)]`).

use crate::backend::{StepMode, StepOutput};
use crate::config::ModelConfig;
use crate::error::{Result, RuntimeError};
use crate::types::MemoryStats;

use super::controller::SpecController;
use super::health::DeviceHealthState;
use super::prefix::{HybridPrefixCache, StampedPrefixSnapshot};

/// Verified token batch and next-step MTP draft proposals returned by a hardware verify step.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecStepOutcome {
    /// Tokens committed this step.
    pub emitted: Vec<u32>,
    /// Draft tokens proposed for the next verify step.
    pub drafts: Vec<u32>,
    /// Per-draft acceptance probabilities aligned with `drafts`.
    pub probs: Vec<f32>,
}

/// Static capabilities advertised by a [`SpecHardwareAdapter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareCapabilities {
    /// Lowercase backend ID (`"metal"`, `"cuda"`, `"fake"`).
    pub backend_id: &'static str,
    /// True when the adapter supports the unified `w in 1..=6` speculative loop (`MxDc` / CUDA).
    /// When false (e.g. Metal `Mtp2Only` or `Standard`), `decode_step` routes to `decode_custom_hw`.
    pub supports_unified_spec: bool,
    /// True when an exact prefix hit can also serve `StepMode::Logits` directly without a suffix token.
    pub supports_exact_logits_prefix_hit: bool,
    /// True when `prefill_step` resets `SpecCostGate` state (Metal baseline); false when gate probe
    /// state persists across back-to-back prefills and resets only on explicit `reset()` (CUDA baseline).
    pub reset_gate_on_prefill: bool,
}

/// Pre-allocation byte-size estimate for a host-RAM prefix snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotSizeEstimate {
    /// Adapter cannot predict exact payload size before capture (budget checked on `insert`).
    Unknown,
    /// Exact checked byte size computed before any host allocation or device copy.
    Exact(usize),
    /// Estimation overflowed or snapshot cannot be captured: skip immediately.
    Skip,
}

/// Narrow Layer-3 hardware seam implemented by `MetalHardwareAdapter`, `CudaHardwareAdapter`,
/// and 0-GPU `FakeSpecHardware` test doubles.
///
/// Adapters own ONLY GPU/FFI execution, device buffers, and snapshot payload codecs.
/// Session health, prefix-cache LRU orchestration, speculative width/gate/PLD/Dinkelbach control,
/// and exact `T > 0` rejection sampling live once in [`super::session::SpecSessionEngine`].
pub trait SpecHardwareAdapter: Send {
    /// Backend-specific prefix snapshot payload stored inside [`HybridPrefixCache`].
    type PrefixPayload: Send;

    /// Hardware capabilities that bound speculative widths and prefill shapes.
    fn capabilities(&self) -> HardwareCapabilities;
    /// Identifier advertised to clients (for example on `/v1/models`).
    fn served_name(&self) -> &str;
    /// Parsed **Checkpoint** model configuration.
    fn model_config(&self) -> &ModelConfig;
    /// Default stop token ids from the **Manifest**.
    fn default_stop_ids(&self) -> &[u32];

    /// Vocabulary size of the loaded **Checkpoint**.
    fn vocab_size(&self) -> usize {
        self.model_config().vocab
    }

    /// Active context capacity in tokens, if bounded by the adapter (`None` if unbounded).
    fn max_context(&self) -> Option<usize> {
        None
    }

    /// Reset all mutable device KV/GDN/PLE recurrent states between requests.
    fn reset_hw(&mut self, health: &mut DeviceHealthState) -> Result<()>;

    /// Validate that `prompt_len` fits within hardware context/scratch limits before mutating state.
    fn check_prefill_capacity(&self, prompt_len: usize) -> Result<()>;

    /// Structural validation of a cached prefix payload prior to restore.
    fn validate_prefix_payload(&self, snap: &StampedPrefixSnapshot<Self::PrefixPayload>) -> bool;

    /// Restore a validated prefix snapshot into live device buffers.
    fn restore_prefix_hw(
        &mut self,
        snap: &StampedPrefixSnapshot<Self::PrefixPayload>,
        health: &mut DeviceHealthState,
    ) -> Result<()>;

    /// Produce the first output token or logits immediately after restoring an exact prefix hit.
    fn finish_exact_prefix_hit_hw(
        &mut self,
        prompt_ids: &[u32],
        cached_tok0: Option<u32>,
        mode: StepMode,
        health: &mut DeviceHealthState,
    ) -> Result<(StepOutput, Option<u32>)>;

    /// Prefill `prompt_ids[start..]` after a cold miss (`start == 0`) or partial prefix hit.
    /// Returns `(step_output, optional_greedy_tok0)`.
    fn prefill_hw(
        &mut self,
        prompt_ids: &[u32],
        start: usize,
        mode: StepMode,
        health: &mut DeviceHealthState,
    ) -> Result<(StepOutput, Option<u32>)>;

    /// Optional checked pre-allocation byte estimate before copying device state to host RAM.
    fn estimate_prefix_snapshot_bytes(&self, _prefix_len: usize) -> SnapshotSizeEstimate {
        SnapshotSizeEstimate::Unknown
    }

    /// Capture a stamped prefix snapshot of current device state at `prefix_len`.
    fn capture_prefix_snapshot_hw(
        &mut self,
        engine_id: u64,
        prefix_len: usize,
        greedy_tok0: Option<u32>,
        max_bytes: usize,
        health: &mut DeviceHealthState,
    ) -> Result<Option<StampedPrefixSnapshot<Self::PrefixPayload>>>;

    /// Finalize hardware session cursors right after `prefill_step` completes.
    fn after_prefill_hw(&mut self, prompt_ids: &[u32]) -> Result<()>;

    /// Pre-mutation hardware readiness check (context ceiling, layer-0 PLE overlap guard) run
    /// BEFORE observing PLD anchors or seeding MTP.
    fn check_decode_ready_hw(&self) -> Result<()>;

    /// Largest speculative verify width (`1..=6`) currently fitting within hardware scratch/context.
    fn max_spec_width_hw(&self) -> usize;

    /// Seed MTP KV and optionally compute initial draft tokens/confidences.
    ///
    /// Returns `Ok(Some((drafts, probs)))` when fresh drafts were produced, or `Ok(None)` when
    /// drafts were not requested (`want_drafts == false`) or already cached (`MtpSeedState::Ready`).
    fn seed_mtp_hw(
        &mut self,
        anchor: u32,
        want_drafts: bool,
        health: &mut DeviceHealthState,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>>;

    /// Notify hardware adapter of exact draft provenance `(mtp_drafted, pld_drafted)` immediately
    /// before [`Self::verify_greedy_hw`] (default no-op).
    fn note_verify_draft_source_hw(&mut self, _mtp_drafted: usize, _pld_drafted: usize) {}

    /// Execute one greedy speculative verify + atomic commit + next-draft step (`cand.len() in 2..=6`).
    fn verify_greedy_hw(
        &mut self,
        cand: &[u32],
        health: &mut DeviceHealthState,
    ) -> Result<SpecStepOutcome>;

    /// Execute one multi-row logits verify (`cand.len() in 2..=6`), pass the flat FP32 logits slice
    /// (`cand.len() * vocab`) zero-copy to `sample`, and atomically commit the returned
    /// `(emitted_tokens, allow_next_drafts)` (rolling back hardware cursors on error).
    fn verify_sampled_hw<F>(
        &mut self,
        cand: &[u32],
        health: &mut DeviceHealthState,
        sample: F,
    ) -> Result<SpecStepOutcome>
    where
        F: FnOnce(&[f32]) -> Result<(Vec<u32>, bool)>;

    /// Execute one serial `w = 1` greedy decode step, optionally keeping MTP KV contiguous.
    fn decode_serial_greedy_hw(
        &mut self,
        last_token: u32,
        keep_mtp_kv: bool,
        health: &mut DeviceHealthState,
    ) -> Result<u32>;

    /// Execute one serial `w = 1` full-logits decode step.
    fn decode_serial_logits_hw(
        &mut self,
        last_token: u32,
        health: &mut DeviceHealthState,
    ) -> Result<Vec<f32>>;

    /// Optional backend-specific decode fallback when `capabilities().supports_unified_spec == false`
    /// (e.g. Metal legacy `Mtp2Only` or `Standard` modes).
    fn decode_custom_hw(
        &mut self,
        _last_token: u32,
        _mode: StepMode,
        _ctrl: &mut SpecController,
        _health: &mut DeviceHealthState,
    ) -> Result<StepOutput> {
        Err(RuntimeError::Runtime(
            "custom decode path is not supported by this hardware adapter".into(),
        ))
    }

    /// Collect backend-specific memory & telemetry metadata.
    fn memory_stats_hw(
        &self,
        health: &DeviceHealthState,
        ctrl: &SpecController,
        prefix_cache: &HybridPrefixCache<Self::PrefixPayload>,
    ) -> Result<MemoryStats>;
}
