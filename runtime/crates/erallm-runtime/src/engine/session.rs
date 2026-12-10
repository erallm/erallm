//! Shared Layer-1 [`SpecSessionEngine<B>`] implementing [`StepDevice`] once for both
//! `erallm-metal` and `erallm-cuda` (`#![forbid(unsafe_code)]`).

use std::time::Instant;

use crate::backend::{StepDevice, StepMode, StepOutput};
use crate::config::ModelConfig;
use crate::error::{Result, RuntimeError};
use crate::sampler::SplitMix64;
use crate::types::MemoryStats;

use super::adapter::{SnapshotSizeEstimate, SpecHardwareAdapter};
use super::candidates::sample_and_truncate_spec_tokens;
use super::config::{validate_sampling_params, validate_token_id, validate_token_ids};
use super::controller::SpecController;
use super::health::DeviceHealthState;
use super::prefix::HybridPrefixCache;

/// Deep Layer-1 session orchestration engine generic over a thin Layer-3 [`SpecHardwareAdapter`].
///
/// Owns fail-closed [`DeviceHealthState`], [`SpecController`], and [`HybridPrefixCache`],
/// guaranteeing identical session invalidation, prefix-cache LRU accounting, speculative width
/// selection, and exact `T > 0` rejection sampling across Apple Silicon Metal and NVIDIA CUDA.
pub struct SpecSessionEngine<B: SpecHardwareAdapter> {
    hw: B,
    pub(super) ctrl: SpecController,
    prefix_cache: HybridPrefixCache<B::PrefixPayload>,
    health: DeviceHealthState,
    session_active: bool,
}

impl<B: SpecHardwareAdapter> SpecSessionEngine<B> {
    /// Construct a new session engine around a live hardware adapter `hw`.
    pub fn new(
        hw: B,
        ctrl: SpecController,
        prefix_cache: HybridPrefixCache<B::PrefixPayload>,
    ) -> Self {
        Self {
            hw,
            ctrl,
            prefix_cache,
            health: DeviceHealthState::default(),
            session_active: false,
        }
    }

    /// Borrow the underlying hardware adapter (read-only).
    pub fn adapter(&self) -> &B {
        &self.hw
    }

    /// Borrow the underlying hardware adapter mutably (for backend test reconfiguration).
    pub fn adapter_mut(&mut self) -> &mut B {
        &mut self.hw
    }

    /// Borrow the speculative controller (diagnostics / tests).
    pub fn controller(&self) -> &SpecController {
        &self.ctrl
    }

    /// Borrow the prefix cache (diagnostics / tests).
    pub fn prefix_cache(&self) -> &HybridPrefixCache<B::PrefixPayload> {
        &self.prefix_cache
    }

    /// Borrow the device health state (diagnostics / tests).
    pub fn health(&self) -> &DeviceHealthState {
        &self.health
    }

    /// Reconfigure speculative controller and prefix cache after updating hardware adapter state,
    /// enforcing operational health and cleanly resetting the session.
    pub fn reconfigure(
        &mut self,
        ctrl: SpecController,
        prefix_cache: HybridPrefixCache<B::PrefixPayload>,
    ) -> Result<()> {
        self.health.ensure_operational()?;
        self.ctrl = ctrl;
        self.prefix_cache = prefix_cache;
        self.reset()
    }

    fn record_hw_err<T>(&mut self, res: Result<T>) -> Result<T> {
        if let Err(ref err) = res {
            self.prefix_cache.mark_corrupted();
            self.health.invalidate_session(err.to_string());
        }
        res
    }

    fn maybe_store_prefix(&mut self, prompt_ids: &[u32], greedy_tok0: Option<u32>) -> Result<()> {
        if !self.prefix_cache.is_active() || prompt_ids.len() < self.prefix_cache.min_prefix_len() {
            return Ok(());
        }
        match self.hw.estimate_prefix_snapshot_bytes(prompt_ids.len()) {
            SnapshotSizeEstimate::Skip => return Ok(()),
            SnapshotSizeEstimate::Exact(est) if !self.prefix_cache.fits_budget(est) => {
                return Ok(());
            }
            SnapshotSizeEstimate::Exact(_) | SnapshotSizeEstimate::Unknown => {}
        }
        let eid = self.prefix_cache.engine_id();
        let max_bytes = self.prefix_cache.max_bytes();
        let captured = self.hw.capture_prefix_snapshot_hw(
            eid,
            prompt_ids.len(),
            greedy_tok0,
            max_bytes,
            &mut self.health,
        );
        if let Some(snap) = self.record_hw_err(captured)? {
            let _ = self.prefix_cache.insert(prompt_ids.to_vec(), snap);
        }
        Ok(())
    }

    fn seed_mtp_guarded(&mut self, anchor: u32, want_drafts: bool) -> Result<()> {
        let _cg = self.ctrl.begin_gpu_op();
        let seeded = self.hw.seed_mtp_hw(anchor, want_drafts, &mut self.health);
        drop(_cg);
        if let Some((drafts, probs)) = self.record_hw_err(seeded)? {
            if want_drafts {
                self.ctrl.set_pending_drafts(drafts, probs);
            }
        }
        Ok(())
    }

    fn decode_unified_greedy(&mut self, last_token: u32, vocab: usize) -> Result<StepOutput> {
        self.hw.check_decode_ready_hw()?;
        self.ctrl.observe_anchor_if_needed(last_token);
        if self.ctrl.should_seed_greedy_mtp() {
            self.seed_mtp_guarded(last_token, true)?;
        }
        let max_cap = self.hw.max_spec_width_hw();
        let cand = self.ctrl.build_candidates(last_token, vocab, max_cap);
        if cand.len() >= 2 {
            self.hw.note_verify_draft_source_hw(
                self.ctrl.last_mtp_drafted,
                self.ctrl.last_pld_drafted,
            );
            let cg = self.ctrl.begin_gpu_op();
            let t0 = Instant::now();
            let res = self.hw.verify_greedy_hw(&cand, &mut self.health);
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let epoch_moved = cg.epoch_moved();
            drop(cg);
            let out = self.record_hw_err(res)?;
            self.ctrl.finish_greedy_spec(
                cand.len(),
                &out.emitted,
                out.drafts,
                out.probs,
                Some(wall_ms),
                epoch_moved,
            );
            return Ok(StepOutput::Tokens(out.emitted));
        }

        let keep_mtp = self.ctrl.has_mtp && self.ctrl.spec_enabled();
        if keep_mtp {
            self.seed_mtp_guarded(last_token, false)?;
        }
        let cg = self.ctrl.begin_gpu_op();
        let t0 = Instant::now();
        let res = self
            .hw
            .decode_serial_greedy_hw(last_token, keep_mtp, &mut self.health);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let epoch_moved = cg.epoch_moved();
        drop(cg);
        let tok = self.record_hw_err(res)?;
        self.ctrl
            .finish_serial(Some(tok), false, Some(wall_ms), epoch_moved);
        Ok(StepOutput::Tokens(vec![tok]))
    }

    fn decode_unified_logits(&mut self, last_token: u32) -> Result<StepOutput> {
        self.hw.check_decode_ready_hw()?;
        self.ctrl.observe_anchor_if_needed(last_token);
        if self.ctrl.has_mtp {
            self.seed_mtp_guarded(last_token, false)?;
        }
        let _cg = self.ctrl.begin_gpu_op();
        let res = self
            .hw
            .decode_serial_logits_hw(last_token, &mut self.health);
        drop(_cg);
        let logits = self.record_hw_err(res)?;
        self.ctrl.finish_serial(None, true, None, false);
        Ok(StepOutput::Logits(logits))
    }
}

impl<B: SpecHardwareAdapter> StepDevice for SpecSessionEngine<B> {
    fn backend_id(&self) -> &str {
        self.hw.capabilities().backend_id
    }

    fn served_name(&self) -> &str {
        self.hw.served_name()
    }

    fn model_config(&self) -> &ModelConfig {
        self.hw.model_config()
    }

    fn default_stop_ids(&self) -> &[u32] {
        self.hw.default_stop_ids()
    }

    fn vocab_size(&self) -> usize {
        self.hw.vocab_size()
    }

    fn max_context(&self) -> Option<usize> {
        self.hw.max_context()
    }

    fn reset(&mut self) -> Result<()> {
        self.health.ensure_operational()?;
        self.session_active = false;
        self.prefix_cache.mark_corrupted();
        self.health.invalidate_session("reset in progress");
        self.ctrl.notify_gpu_contention();
        let _cg = self.ctrl.begin_gpu_op();
        let res = self.hw.reset_hw(&mut self.health);
        drop(_cg);
        self.record_hw_err(res)?;
        self.health.clear_session_on_reset()?;
        self.prefix_cache.clear_corrupted();
        self.ctrl.reset_sequence();
        Ok(())
    }

    fn prefill_step(&mut self, prompt_ids: &[u32], mode: StepMode) -> Result<StepOutput> {
        self.health.ensure_session_valid()?;
        if prompt_ids.is_empty() {
            return Err(RuntimeError::InvalidInput(
                "prefill_step requires non-empty prompt_ids".into(),
            ));
        }
        let caps = self.hw.capabilities();
        let vocab = self.vocab_size();
        validate_token_ids(prompt_ids, vocab, caps.backend_id)?;
        self.hw.check_prefill_capacity(prompt_ids.len())?;

        let was_active = self.session_active;
        self.session_active = false;
        self.ctrl
            .prepare_prefill_sequence(caps.reset_gate_on_prefill);
        self.ctrl.notify_gpu_contention();
        let _cg = self.ctrl.begin_gpu_op();

        let allow_exact = mode == StepMode::Greedy || caps.supports_exact_logits_prefix_hit;
        let hit = {
            let lookup = self
                .prefix_cache
                .lookup_longest(prompt_ids, allow_exact, |snap| {
                    self.hw.validate_prefix_payload(snap)
                });
            if let Some((plen, snap)) = lookup {
                let tok0 = snap.greedy_tok0;
                let res = self.hw.restore_prefix_hw(snap, &mut self.health);
                Some((plen, tok0, res))
            } else {
                None
            }
        };

        let (out, greedy_tok0, exact_hit) = match hit {
            Some((plen, cached_tok0, restore_res)) => {
                self.record_hw_err(restore_res)?;
                if plen == prompt_ids.len() {
                    self.prefix_cache.record_hit_exact();
                    let res = self.hw.finish_exact_prefix_hit_hw(
                        prompt_ids,
                        cached_tok0,
                        mode,
                        &mut self.health,
                    );
                    let (o, t) = self.record_hw_err(res)?;
                    (o, t, true)
                } else {
                    self.prefix_cache.record_hit_partial();
                    let res = self.hw.prefill_hw(prompt_ids, plen, mode, &mut self.health);
                    let (o, t) = self.record_hw_err(res)?;
                    (o, t, false)
                }
            }
            None => {
                self.prefix_cache.record_miss();
                if was_active {
                    let reset_res = self.hw.reset_hw(&mut self.health);
                    self.record_hw_err(reset_res)?;
                }
                let res = self.hw.prefill_hw(prompt_ids, 0, mode, &mut self.health);
                let (o, t) = self.record_hw_err(res)?;
                (o, t, false)
            }
        };

        if !exact_hit {
            self.maybe_store_prefix(prompt_ids, greedy_tok0)?;
        }
        let after_res = self.hw.after_prefill_hw(prompt_ids);
        self.record_hw_err(after_res)?;
        self.ctrl.finish_prefill(prompt_ids, greedy_tok0);
        self.session_active = true;
        Ok(out)
    }

    fn decode_step(&mut self, last_token: u32, mode: StepMode) -> Result<StepOutput> {
        self.health.ensure_session_valid()?;
        let caps = self.hw.capabilities();
        let vocab = self.vocab_size();
        validate_token_id(last_token, vocab, caps.backend_id)?;
        if !self.session_active {
            return Err(RuntimeError::Runtime(
                "decode_step called before prefill_step".into(),
            ));
        }
        if !caps.supports_unified_spec {
            self.hw.check_decode_ready_hw()?;
            let _cg = self.ctrl.begin_gpu_op();
            let res = self
                .hw
                .decode_custom_hw(last_token, mode, &mut self.ctrl, &mut self.health);
            drop(_cg);
            return self.record_hw_err(res);
        }
        match mode {
            StepMode::Greedy => self.decode_unified_greedy(last_token, vocab),
            StepMode::Logits => self.decode_unified_logits(last_token),
        }
    }

    fn decode_spec_sampled_step(
        &mut self,
        last_token: u32,
        temperature: f32,
        top_p: f32,
        max_emit: usize,
        stop_ids: &[u32],
        rng: &mut SplitMix64,
    ) -> Result<Option<Vec<u32>>> {
        self.health.ensure_session_valid()?;
        let caps = self.hw.capabilities();
        let vocab = self.vocab_size();
        validate_token_id(last_token, vocab, caps.backend_id)?;
        validate_sampling_params(temperature, top_p)?;
        if !self.session_active || !caps.supports_unified_spec {
            return Ok(None);
        }
        if max_emit <= 1 || !self.ctrl.spec_sampling_enabled() {
            return Ok(None);
        }
        self.hw.check_decode_ready_hw()?;
        let max_cap = self.hw.max_spec_width_hw().min(max_emit);
        if max_cap <= 1 {
            return Ok(None);
        }
        self.ctrl.observe_anchor_if_needed(last_token);
        if self.ctrl.should_seed_sampled_mtp() {
            self.seed_mtp_guarded(last_token, true)?;
        }
        let cand = self
            .ctrl
            .build_sampled_candidates(last_token, vocab, max_cap, max_emit);
        if cand.len() < 2 {
            return Ok(None);
        }
        let w = cand.len();
        let total_logits = w.checked_mul(vocab).ok_or_else(|| {
            RuntimeError::Runtime("speculative verify logits buffer size overflow".into())
        })?;
        let _cg = self.ctrl.begin_gpu_op();
        let res = self
            .hw
            .verify_sampled_hw(&cand, &mut self.health, |flat_logits| {
                sample_and_truncate_spec_tokens(
                    &cand,
                    flat_logits,
                    total_logits,
                    vocab,
                    temperature,
                    top_p,
                    max_emit,
                    stop_ids,
                    rng,
                )
            });
        drop(_cg);
        let out = self.record_hw_err(res)?;
        self.ctrl
            .finish_sampled_spec(&out.emitted, out.drafts, out.probs, w);
        Ok(Some(out.emitted))
    }

    fn memory_stats(&self) -> Result<MemoryStats> {
        self.hw
            .memory_stats_hw(&self.health, &self.ctrl, &self.prefix_cache)
    }
}
