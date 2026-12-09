//! Shared Layer-1 speculative decoding controller ([`SpecController`]) unifying
//! `SpecCostGate`, online `RoundCostTable`, `PromptLookupDrafter` (optional SOTA guards),
//! `DinkelbachDepthSelector`, `ContentionTracker`, and telemetry across Metal and CUDA
//! (`#![forbid(unsafe_code)]`).

use std::sync::Arc;

use crate::speculative::{
    DinkelbachDepthSelector, PromptLookupDrafter, RoundCostTable, SpecCostGate, SpecGateConfig,
};

use super::config::{SpecEnvConfig, SpecWidthPolicy, QWEN_NEWLINE_TOKENS};
use super::health::{ContentionGuard, ContentionTracker};

/// Per-device speculative decoding telemetry counters reported via [`crate::MemoryStats::metadata`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecTelemetry {
    /// Speculative verify steps executed.
    pub spec_steps: u64,
    /// Tokens accepted across speculative steps.
    pub spec_accepted_tokens: u64,
    /// Serial (non-speculative) decode steps.
    pub serial_steps: u64,
    /// Speculative steps run with sampling.
    pub sampled_spec_steps: u64,
    /// Tokens accepted across sampled speculative steps.
    pub sampled_spec_tokens: u64,
    /// Verify width of the last sampled step.
    pub last_sampled_verify_width: usize,
}

/// Backend width-selection strategy used in [`SpecWidthPolicy::Auto`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoWidthStrategy {
    /// CUDA SOTA policy: routes all widths `1..=6` (including `w = 5` and pure PLD) through
    /// [`DinkelbachDepthSelector::choose_width_v2`] + live [`RoundCostTable`].
    V2AllWidths,
    /// Baseline Metal `MxDc` policy: preserves already-computed MTP drafts (`w >= 1 + mtp_count`)
    /// and gates PLD widening via [`DinkelbachDepthSelector::select_width`] (`{1, 2, 3, 4, 6}`),
    /// preserving identical seeded greedy and sampled verify-width schedules across ADR-0004.
    MetalBaselineMtpFloor,
    /// Metal Wave 6B (`ERALLM_METAL_V2_FUSED_FLOOR=1`): [`AutoWidthStrategy::V2AllWidths`] with an MTP floor.
    /// With `mtp_count >= 1` already-computed drafts, Dinkelbach chooses freely over `w in 2..=cap` (never `w = 1`,
    /// which would discard the drafts and force a synchronous MTP re-seed); with `mtp_count == 0`, `w = 1` stays legal.
    V2FusedMtpFloor,
}

impl AutoWidthStrategy {
    /// Whether this strategy routes through `choose_width_v2` and learns the live `RoundCostTable` / `pld_q`.
    pub fn is_v2(self) -> bool {
        matches!(self, Self::V2AllWidths | Self::V2FusedMtpFloor)
    }
}

/// Initialization parameters for [`SpecController`].
#[derive(Clone, Debug)]
pub struct SpecControllerConfig {
    /// Resolved speculative environment configuration.
    pub env_cfg: SpecEnvConfig,
    /// Whether the **Checkpoint** carries an MTP head.
    pub has_mtp: bool,
    /// Whether the backend supports speculative verify.
    pub can_spec_verify: bool,
    /// Maximum sequence length.
    pub max_seq: usize,
    /// Prior per-width round costs (width `1..=6`).
    pub prior_costs: [f64; 6],
    /// Default prompt-lookup acceptance prior.
    pub default_pld_q: f64,
    /// Automatic width selection strategy.
    pub width_strategy: AutoWidthStrategy,
}

/// Shared per-device speculative decoding controller owned by [`super::session::SpecSessionEngine`].
pub struct SpecController {
    /// Resolved speculative environment configuration.
    pub env_cfg: SpecEnvConfig,
    /// Whether the **Checkpoint** carries an MTP head.
    pub has_mtp: bool,
    /// Whether the backend supports speculative verify.
    pub can_spec_verify: bool,
    /// Maximum sequence length.
    pub max_seq: usize,
    /// Current sequence position.
    pub cur_pos: usize,
    /// Speculative cost gate.
    pub gate: SpecCostGate,
    /// Online per-width round cost table.
    pub round_cost: RoundCostTable,
    /// Prompt-lookup drafter.
    pub pld: PromptLookupDrafter,
    /// Dinkelbach draft-depth selector.
    pub depth: DinkelbachDepthSelector,
    prior_costs: [f64; 6],
    default_pld_q: f64,
    width_strategy: AutoWidthStrategy,
    /// Drafts pending verification.
    pub pending_drafts: Vec<u32>,
    /// Acceptance probabilities of pending drafts.
    pub pending_probs: Vec<f32>,
    /// MTP drafts proposed in the last round.
    pub last_mtp_drafted: usize,
    /// Prompt-lookup drafts proposed in the last round.
    pub last_pld_drafted: usize,
    /// Verify width used in the last round.
    pub last_verify_width: usize,
    /// Whether prompt lookup must re-anchor on the next round.
    pub pld_needs_anchor: bool,
    /// Speculative telemetry counters.
    pub telemetry: SpecTelemetry,
    /// Shared device contention tracker.
    pub contention: Arc<ContentionTracker>,
}

impl Drop for SpecController {
    fn drop(&mut self) {
        if self.round_cost.folded_count() > 0 {
            if let Some(path) = self.env_cfg.round_cost_path.as_deref() {
                let _ = self.round_cost.save_to_path(path);
            }
        }
    }
}

impl SpecController {
    /// Construct a controller bound to `cfg` and physical-device `contention` tracker.
    pub fn new(cfg: SpecControllerConfig, contention: Arc<ContentionTracker>) -> Self {
        let pld = if cfg.env_cfg.enable_pld_sota {
            PromptLookupDrafter::new(3).with_sota_guards(&QWEN_NEWLINE_TOKENS, 8, 32)
        } else {
            PromptLookupDrafter::new(3)
        };
        let round_cost = cfg
            .env_cfg
            .round_cost_path
            .as_deref()
            .and_then(RoundCostTable::load_from_path)
            .unwrap_or_else(|| RoundCostTable::new(cfg.prior_costs));
        let depth = DinkelbachDepthSelector {
            step_costs: cfg.prior_costs,
            confidence_alpha: 1.0,
            pld_q: cfg.default_pld_q,
        };
        Self {
            env_cfg: cfg.env_cfg,
            has_mtp: cfg.has_mtp,
            can_spec_verify: cfg.can_spec_verify,
            max_seq: cfg.max_seq,
            cur_pos: 0,
            gate: SpecCostGate::new(SpecGateConfig::default()),
            round_cost,
            pld,
            depth,
            prior_costs: cfg.prior_costs,
            default_pld_q: cfg.default_pld_q,
            width_strategy: cfg.width_strategy,
            pending_drafts: Vec::with_capacity(2),
            pending_probs: Vec::with_capacity(2),
            last_mtp_drafted: 0,
            last_pld_drafted: 0,
            last_verify_width: 0,
            pld_needs_anchor: false,
            telemetry: SpecTelemetry::default(),
            contention,
        }
    }

    pub(super) fn prior_costs(&self) -> [f64; 6] {
        self.prior_costs
    }

    pub(super) fn default_pld_q(&self) -> f64 {
        self.default_pld_q
    }

    pub(super) fn width_strategy(&self) -> AutoWidthStrategy {
        self.width_strategy
    }

    /// Enter a tracked GPU operation scope detecting overlapping work or external contention bumps.
    pub fn begin_gpu_op(&self) -> ContentionGuard {
        self.contention.begin_op()
    }

    /// Signal a heavy GPU state change (prefill / reset) to concurrent calibrators.
    pub fn notify_gpu_contention(&self) {
        let _ = self.contention.bump();
    }

    /// Reset per-request transient sequence state before `prefill_step`, optionally resetting
    /// `SpecCostGate` (`true` on Metal, `false` on CUDA where gate probe state persists across
    /// back-to-back prefills until explicit `reset()`).
    pub fn prepare_prefill_sequence(&mut self, reset_gate: bool) {
        self.cur_pos = 0;
        if reset_gate {
            self.gate.reset();
        }
        self.pld.reset();
        self.pending_drafts.clear();
        self.pending_probs.clear();
        self.last_mtp_drafted = 0;
        self.last_pld_drafted = 0;
        self.last_verify_width = 0;
        self.pld_needs_anchor = false;
        self.telemetry.last_sampled_verify_width = 0;
    }

    /// Reset per-request transient state including `SpecCostGate`, while keeping cross-request
    /// `RoundCostTable` calibration.
    pub fn reset_sequence(&mut self) {
        self.prepare_prefill_sequence(true);
    }

    /// Synchronize PLD and draft state immediately after prefill completes.
    pub fn finish_prefill(&mut self, prompt_ids: &[u32], greedy_next: Option<u32>) {
        self.cur_pos = prompt_ids.len();
        self.pld.reset();
        self.pld.observe(prompt_ids);
        if let Some(tok) = greedy_next {
            self.pld.observe(&[tok]);
            self.pld_needs_anchor = false;
        } else {
            self.pld_needs_anchor = true;
        }
        self.pending_drafts.clear();
        self.pending_probs.clear();
        self.last_mtp_drafted = 0;
        self.last_pld_drafted = 0;
        self.last_verify_width = 0;
    }

    /// Replace pending MTP drafts and confidences (e.g. after initial seeding).
    pub fn set_pending_drafts(&mut self, drafts: Vec<u32>, probs: Vec<f32>) {
        self.pending_drafts = drafts;
        self.pending_probs = probs;
    }

    /// Whether current KV position exceeds `max_mtp_ctx`.
    pub fn mtp_ctx_exceeded(&self) -> bool {
        self.env_cfg
            .max_mtp_ctx
            .is_some_and(|limit| self.cur_pos > limit)
    }

    /// Whether multi-row speculative verify is enabled on this device.
    pub fn spec_enabled(&self) -> bool {
        if !self.can_spec_verify {
            return false;
        }
        match self.env_cfg.width_policy {
            SpecWidthPolicy::Fixed(1) => false,
            SpecWidthPolicy::Fixed(_) | SpecWidthPolicy::Auto => {
                self.has_mtp || self.env_cfg.enable_pld
            }
        }
    }

    /// Whether `temperature > 0` speculative rejection sampling is enabled.
    pub fn spec_sampling_enabled(&self) -> bool {
        self.env_cfg.enable_spec_sampling && self.spec_enabled()
    }

    /// Whether wall-clock `SpecCostGate` currently allows speculation.
    pub fn gate_allows_spec(&self) -> bool {
        !self.env_cfg.enable_gate || self.gate.should_speculate()
    }

    /// Whether greedy decode should seed initial MTP drafts.
    pub fn should_seed_greedy_mtp(&self) -> bool {
        if !self.has_mtp || !self.pending_drafts.is_empty() || !self.spec_enabled() {
            return false;
        }
        match self.env_cfg.width_policy {
            SpecWidthPolicy::Fixed(w) => w >= 2,
            SpecWidthPolicy::Auto => !self.mtp_ctx_exceeded() && self.gate_allows_spec(),
        }
    }

    /// Whether `temperature > 0` sampled decode should seed initial MTP drafts (gate-immune).
    pub fn should_seed_sampled_mtp(&self) -> bool {
        if !self.has_mtp || !self.pending_drafts.is_empty() || !self.spec_sampling_enabled() {
            return false;
        }
        !matches!(self.env_cfg.width_policy, SpecWidthPolicy::Auto) || !self.mtp_ctx_exceeded()
    }

    /// Observe the caller-sampled anchor token into PLD history after a `Logits` step.
    pub fn observe_anchor_if_needed(&mut self, anchor: u32) {
        if self.pld_needs_anchor {
            self.pld.observe(&[anchor]);
            self.pld_needs_anchor = false;
        }
    }

    /// Record wall-clock cost of a serial `w = 1` greedy step across `SpecCostGate` (and, under
    /// [`AutoWidthStrategy::V2AllWidths`], `RoundCostTable` and `CopyBackoff`).
    pub fn record_serial_outcome(&mut self, wall_ms: f64, epoch_moved: bool) {
        let transition = self.last_verify_width != 1;
        if self.env_cfg.enable_gate {
            self.gate.record_serial_tick(wall_ms);
            if self.width_strategy.is_v2() {
                self.round_cost
                    .observe(1, self.cur_pos, wall_ms, 1, epoch_moved, transition);
            }
            if self.width_strategy.is_v2() || self.env_cfg.enable_pld_sota {
                self.pld.observe_stage_round(1, wall_ms);
            }
        }
        self.last_verify_width = 1;
        self.last_mtp_drafted = 0;
        self.last_pld_drafted = 0;
    }

    /// Record speculative verify outcome across `SpecCostGate` (and, under
    /// [`AutoWidthStrategy::V2AllWidths`], `RoundCostTable`, online `pld_q`, and `CopyBackoff`).
    /// Unobserved trailing PLD tokens are never penalized on early MTP reject; all timing updates
    /// are skipped when `enable_gate == false`.
    pub fn record_spec_outcome(
        &mut self,
        verify_width: usize,
        accepted: usize,
        wall_ms: f64,
        epoch_moved: bool,
        record_gate: bool,
    ) {
        if record_gate && self.env_cfg.enable_gate {
            let transition = self.last_verify_width != verify_width;
            self.gate.record_spec_round(wall_ms, accepted);
            if self.width_strategy.is_v2() {
                self.round_cost.observe(
                    verify_width,
                    self.cur_pos,
                    wall_ms,
                    accepted,
                    epoch_moved,
                    transition,
                );
            }
            if self.width_strategy.is_v2() || self.env_cfg.enable_pld_sota {
                let drafts_accepted = accepted.saturating_sub(1);
                if self.last_pld_drafted > 0 && drafts_accepted >= self.last_mtp_drafted {
                    let pld_accepted =
                        (drafts_accepted - self.last_mtp_drafted).min(self.last_pld_drafted);
                    let pld_observed = if pld_accepted < self.last_pld_drafted {
                        pld_accepted + 1
                    } else {
                        self.last_pld_drafted
                    };
                    if self.width_strategy.is_v2() {
                        self.depth.observe_pld_outcome(pld_observed, pld_accepted);
                    }
                    if self.last_mtp_drafted == 0 {
                        self.pld
                            .observe_copy_round(pld_observed, pld_accepted, wall_ms, 2);
                    } else {
                        self.pld.observe_stage_round(accepted, wall_ms);
                        self.pld.observe_pld_outcome(pld_observed, pld_accepted);
                    }
                } else {
                    self.pld.observe_stage_round(accepted, wall_ms);
                }
            }
            self.last_verify_width = verify_width;
        }
        self.last_mtp_drafted = 0;
        self.last_pld_drafted = 0;
    }

    /// Finalize one completed greedy speculative round (`MxDc` / CUDA / `Mtp2Only`).
    pub fn finish_greedy_spec(
        &mut self,
        verify_width: usize,
        emitted: &[u32],
        drafts: Vec<u32>,
        probs: Vec<f32>,
        wall_ms: Option<f64>,
        epoch_moved: bool,
    ) {
        let accepted = emitted.len();
        if let Some(ms) = wall_ms {
            self.record_spec_outcome(verify_width, accepted, ms, epoch_moved, true);
        } else {
            self.last_mtp_drafted = 0;
            self.last_pld_drafted = 0;
        }
        self.cur_pos += accepted;
        self.pending_drafts = drafts;
        self.pending_probs = probs;
        self.pld.observe(emitted);
        self.pld_needs_anchor = false;
        self.telemetry.spec_steps += 1;
        self.telemetry.spec_accepted_tokens += accepted as u64;
    }

    /// Finalize one completed serial (`w = 1`) greedy or logits decode step.
    pub fn finish_serial(
        &mut self,
        emitted_tok: Option<u32>,
        is_logits: bool,
        wall_ms: Option<f64>,
        epoch_moved: bool,
    ) {
        if let Some(ms) = wall_ms {
            self.record_serial_outcome(ms, epoch_moved);
        } else {
            self.last_mtp_drafted = 0;
            self.last_pld_drafted = 0;
        }
        self.cur_pos += 1;
        self.pending_drafts.clear();
        self.pending_probs.clear();
        if let Some(tok) = emitted_tok {
            self.pld.observe(&[tok]);
        }
        self.pld_needs_anchor = is_logits;
        self.telemetry.serial_steps += 1;
    }

    /// Finalize one completed `temperature > 0` speculative rejection sampling round.
    pub fn finish_sampled_spec(
        &mut self,
        emitted: &[u32],
        drafts: Vec<u32>,
        probs: Vec<f32>,
        verify_width: usize,
    ) {
        let accepted = emitted.len();
        self.last_mtp_drafted = 0;
        self.last_pld_drafted = 0;
        self.cur_pos += accepted;
        self.pending_drafts = drafts;
        self.pending_probs = probs;
        self.pld.observe(emitted);
        self.pld_needs_anchor = false;
        self.telemetry.sampled_spec_steps += 1;
        self.telemetry.sampled_spec_tokens += accepted as u64;
        self.telemetry.last_sampled_verify_width = verify_width;
    }
}
