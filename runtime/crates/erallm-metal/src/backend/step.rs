//! macOS Apple Silicon Layer-3 hardware adapter ([`MetalStepDevice`]) built over shared Layer-1
//! [`erallm_runtime::engine::SpecSessionEngine`] (ADR-0004).

use erallm_runtime::engine::{
    DeviceHealthState, HardwareCapabilities, HybridPrefixCache, SnapshotSizeEstimate,
    SpecController, SpecHardwareAdapter, SpecSessionEngine, SpecStepOutcome, StampedPrefixSnapshot,
};
use erallm_runtime::{
    BackendLoadSpec, MemoryStats, ModelConfig, Result, RuntimeError, SplitMix64, StepDevice,
    StepMode, StepOutput,
};

#[cfg(test)]
use super::guards::resolve_spec_mode;
use super::guards::{check_decode_context_fits, check_prefill_context_fits, MetalSpecMode};
use super::prefix::{MetalPrefixSnapshot, MetalSnapshotFingerprint};
use super::prefix_io::{build_fingerprint, capture_snapshot, restore_snapshot};
use super::spec_exec::{
    ensure_mtp_seeded, eval_head_from_h0, zero_toks_from, CbSink, MetalSpecBuffers, MtpSeedState,
    MxDcState,
};
use super::spec_runtime::{
    build_metal_session_parts, plan_mtp2_greedy_action, Mtp2GreedyAction, SpecWidthPolicy,
};
#[cfg(test)]
use super::spec_runtime::{resolve_metal_dyn_c_csv, MetalSpecEnvConfig};
use super::spec_verify::{
    check_layer0_no_ple, run_mtp2_spec, run_mx_greedy_serial, run_mx_greedy_spec,
    run_mx_logits_serial, run_mx_sampled_spec,
};
use super::step_support::{
    collect_memory_stats, load_metal_bundle_locked, park_quarantined_resources, run_mtp2_serial,
    run_prefill_miss_or_partial_gpu, run_standard_decode, MetalGpuResources,
};
use super::{max_spec_width, mtp_step_fits};

enum MetalSession {
    Idle,
    Standard { hist: Vec<u32>, next_pos: usize },
    Mtp2(MxDcState),
    MxDc(MxDcState),
}

struct MetalHardwareAdapter {
    served_name: String,
    config: ModelConfig,
    default_stop_ids: Vec<u32>,
    mtp_enabled: bool,
    allocated_prefill_m: usize,
    effective_max_context: usize,
    has_gdn_prefill_pipeline: bool,
    spec_mode: MetalSpecMode,
    pld_sota: bool,
    #[cfg(test)]
    v2_fused_floor: bool,
    owned: Option<MetalGpuResources>,
    engine_id: u64,
    fingerprint: MetalSnapshotFingerprint,
    native_dirty: bool,
    quarantined: bool,
    timed_out_cbs: Vec<metal::CommandBuffer>,
    session: MetalSession,
}

// SAFETY: Metal command queues, buffers, and scratch states inside `MetalHardwareAdapter` are
// exclusively owned and mutated through `&mut self` under `GenerationDriver`'s session mutex.
unsafe impl Send for MetalHardwareAdapter {}

impl Drop for MetalHardwareAdapter {
    fn drop(&mut self) {
        // B1: If quarantined after an unconfirmed CB timeout, keep BOTH timed-out CBs and ALL
        // backing GPU/no-copy mmap owners alive in `QUARANTINE_REAPER` until every CB completes.
        if self.quarantined || !self.timed_out_cbs.is_empty() {
            if let Some(res) = self.owned.take() {
                let cbs = std::mem::take(&mut self.timed_out_cbs);
                park_quarantined_resources(cbs, res);
            }
        }
    }
}

fn mk_sink<'a>(
    health: &'a mut DeviceHealthState,
    timed_out_cbs: &'a mut Vec<metal::CommandBuffer>,
) -> CbSink<'a> {
    CbSink {
        health,
        timed_out_cbs,
    }
}

impl MetalHardwareAdapter {
    fn sync_quarantine(&mut self, health: &DeviceHealthState) {
        if health.is_quarantined() {
            self.quarantined = true;
        }
    }

    fn seed_mtp_internal(
        &mut self,
        anchor: u32,
        want_drafts: bool,
        want_d2: bool,
        health: &mut DeviceHealthState,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        let vocab = self.config.vocab;
        let res = {
            let owned = self.owned.as_ref().expect("resources live until Drop");
            let Some(mt) = (self.spec_mode != MetalSpecMode::Standard)
                .then_some(owned.mtp.as_ref())
                .flatten()
            else {
                return Ok(None);
            };
            let state = match &mut self.session {
                MetalSession::MxDc(st) | MetalSession::Mtp2(st) => st,
                _ => return Err(RuntimeError::Runtime("expected MTP-capable session".into())),
            };
            // M4b: Never call `ensure_mtp_seeded` or overwrite cached `pending_drafts` when Ready.
            if state.mtp_seed == MtpSeedState::Ready {
                return Ok(None);
            }
            if !want_drafts && state.mtp_seed != MtpSeedState::NeedsLayerAndDraft {
                return Ok(None);
            }
            let mut sink = mk_sink(health, &mut self.timed_out_cbs);
            ensure_mtp_seeded(
                &owned.model,
                mt,
                &owned.spec_bufs,
                state,
                anchor,
                vocab,
                want_drafts,
                want_d2,
                &mut sink,
            )
        };
        self.sync_quarantine(health);
        let (drafts, probs) = res?;
        Ok(want_drafts.then_some((drafts, probs)))
    }

    fn decode_mtp2_custom(
        &mut self,
        last_token: u32,
        mode: StepMode,
        ctrl: &mut SpecController,
        health: &mut DeviceHealthState,
    ) -> Result<StepOutput> {
        let vocab = self.config.vocab;
        let (c_val, pos_val, seed_state) = match &self.session {
            MetalSession::Mtp2(st) => (st.c, st.pos, st.mtp_seed),
            _ => return Err(RuntimeError::Runtime("expected Mtp2 session".into())),
        };
        ctrl.observe_anchor_if_needed(last_token);
        let owned = self.owned.as_ref().expect("live");
        let (has_mtp, has_lmh) = (owned.mtp.is_some(), owned.model.lmh.is_some());
        let allow_w2 = mode == StepMode::Greedy
            && has_mtp
            && has_lmh
            && !matches!(ctrl.env_cfg.width_policy, SpecWidthPolicy::Fixed(1))
            && mtp_step_fits(
                c_val,
                pos_val,
                pos_val,
                2,
                self.effective_max_context,
                crate::eng::nslot(),
            );

        if allow_w2 {
            let draft1_opt = match plan_mtp2_greedy_action(seed_state, &ctrl.pending_drafts) {
                Mtp2GreedyAction::ReuseCached(d1) => Some(d1),
                Mtp2GreedyAction::SeedThenRun => {
                    if let Some((drafts, probs)) =
                        self.seed_mtp_internal(last_token, true, false, health)?
                    {
                        ctrl.set_pending_drafts(drafts, probs);
                    }
                    ctrl.pending_drafts.first().copied()
                }
                Mtp2GreedyAction::SerialFallback => None,
            };
            if let Some(draft1) = draft1_opt {
                let res = {
                    let owned = self.owned.as_ref().expect("resources live until Drop");
                    let mt = owned.mtp.as_ref().expect("has_mtp checked");
                    let lmh = owned.model.lmh.as_ref().expect("has_lmh checked");
                    let mut sink = mk_sink(health, &mut self.timed_out_cbs);
                    let MetalSession::Mtp2(state) = &mut self.session else {
                        return Err(RuntimeError::Runtime("expected Mtp2 session".into()));
                    };
                    run_mtp2_spec(
                        &owned.model,
                        mt,
                        lmh,
                        &owned.spec_bufs,
                        state,
                        last_token,
                        draft1,
                        vocab,
                        &mut sink,
                    )
                };
                self.sync_quarantine(health);
                let out = res?;
                ctrl.finish_greedy_spec(2, &out.emitted, out.drafts, Vec::new(), None, false);
                return Ok(StepOutput::Tokens(out.emitted));
            }
        }

        if has_mtp {
            let _ = self.seed_mtp_internal(last_token, false, false, health)?;
        }
        let res = {
            let owned = self.owned.as_ref().expect("resources live until Drop");
            let mut sink = mk_sink(health, &mut self.timed_out_cbs);
            let MetalSession::Mtp2(state) = &mut self.session else {
                return Err(RuntimeError::Runtime("expected Mtp2 session".into()));
            };
            run_mtp2_serial(
                &owned.model,
                &owned.spec_bufs,
                state,
                last_token,
                mode,
                vocab,
                self.effective_max_context,
                &mut sink,
            )
        };
        self.sync_quarantine(health);
        let out = res?;
        let tok = match out {
            StepOutput::Tokens(ref ts) => ts.first().copied(),
            _ => None,
        };
        ctrl.finish_serial(tok, mode != StepMode::Greedy, None, false);
        Ok(out)
    }
}

impl SpecHardwareAdapter for MetalHardwareAdapter {
    type PrefixPayload = MetalPrefixSnapshot;

    fn capabilities(&self) -> HardwareCapabilities {
        HardwareCapabilities {
            backend_id: "metal",
            supports_unified_spec: self.spec_mode == MetalSpecMode::MxDc,
            supports_exact_logits_prefix_hit: true,
            reset_gate_on_prefill: true,
        }
    }

    fn served_name(&self) -> &str {
        &self.served_name
    }

    fn model_config(&self) -> &ModelConfig {
        &self.config
    }

    fn default_stop_ids(&self) -> &[u32] {
        &self.default_stop_ids
    }

    fn max_context(&self) -> Option<usize> {
        Some(self.effective_max_context)
    }

    fn reset_hw(&mut self, _health: &mut DeviceHealthState) -> Result<()> {
        let owned = self.owned.as_ref().expect("resources live until Drop");
        crate::eng::reset(&owned.model.s, &owned.model.layers);
        if let Some(mt) = &owned.mtp {
            crate::eng::reset(&owned.model.s, std::slice::from_ref(&mt.layer));
        }
        self.native_dirty = false;
        self.session = MetalSession::Idle;
        Ok(())
    }

    fn check_prefill_capacity(&self, p: usize) -> Result<()> {
        check_prefill_context_fits(p, self.effective_max_context, crate::eng::nslot())
    }

    fn validate_prefix_payload(&self, snap: &StampedPrefixSnapshot<Self::PrefixPayload>) -> bool {
        snap.payload
            .validate_for_restore(snap.prefix_len, &self.fingerprint, crate::eng::tmax())
            .is_ok()
    }

    fn restore_prefix_hw(
        &mut self,
        snap: &StampedPrefixSnapshot<Self::PrefixPayload>,
        _health: &mut DeviceHealthState,
    ) -> Result<()> {
        self.session = MetalSession::Idle;
        self.native_dirty = true;
        let owned = self.owned.as_ref().expect("resources live until Drop");
        let active_mtp = (self.spec_mode != MetalSpecMode::Standard)
            .then_some(owned.mtp.as_ref())
            .flatten();
        restore_snapshot(
            snap,
            self.engine_id,
            &self.fingerprint,
            &owned.model,
            active_mtp,
        )
    }

    fn finish_exact_prefix_hit_hw(
        &mut self,
        prompt_ids: &[u32],
        cached_tok0: Option<u32>,
        mode: StepMode,
        health: &mut DeviceHealthState,
    ) -> Result<(StepOutput, Option<u32>)> {
        let p = prompt_ids.len();
        let vocab = self.config.vocab;
        {
            let owned = self.owned.as_ref().expect("resources live until Drop");
            crate::run::put(&owned.model.s.toks, 0, prompt_ids);
            zero_toks_from(&owned.model.s, p);
        }
        if mode == StepMode::Greedy {
            if let Some(t) = cached_tok0.filter(|&t| (t as usize) < vocab) {
                return Ok((StepOutput::Tokens(vec![t]), Some(t)));
            }
        }
        let res = {
            let owned = self.owned.as_ref().expect("resources live until Drop");
            let mut sink = mk_sink(health, &mut self.timed_out_cbs);
            eval_head_from_h0(&owned.model, p, mode, vocab, &mut sink)
        };
        self.sync_quarantine(health);
        let (tok_opt, lg_opt) = res?;
        if mode == StepMode::Greedy {
            let tok0 = tok_opt.expect("greedy tok0");
            Ok((StepOutput::Tokens(vec![tok0]), Some(tok0)))
        } else {
            Ok((StepOutput::Logits(lg_opt.expect("logits")), None))
        }
    }

    fn prefill_hw(
        &mut self,
        prompt_ids: &[u32],
        start: usize,
        mode: StepMode,
        health: &mut DeviceHealthState,
    ) -> Result<(StepOutput, Option<u32>)> {
        self.session = MetalSession::Idle;
        let need_reset = start == 0 && self.native_dirty;
        let vocab = self.config.vocab;
        let res = {
            let owned = self.owned.as_ref().expect("resources live until Drop");
            let active_mtp = (self.spec_mode != MetalSpecMode::Standard)
                .then_some(owned.mtp.as_ref())
                .flatten();
            let mut sink = mk_sink(health, &mut self.timed_out_cbs);
            run_prefill_miss_or_partial_gpu(
                &owned.model,
                active_mtp,
                prompt_ids,
                start,
                need_reset,
                mode,
                vocab,
                self.allocated_prefill_m,
                self.has_gdn_prefill_pipeline,
                &mut sink,
            )
        };
        self.native_dirty = true;
        self.sync_quarantine(health);
        res
    }

    fn estimate_prefix_snapshot_bytes(&self, prefix_len: usize) -> SnapshotSizeEstimate {
        match self.fingerprint.estimate_snapshot_bytes(prefix_len) {
            Ok(bytes) => SnapshotSizeEstimate::Exact(bytes),
            Err(_) => SnapshotSizeEstimate::Skip,
        }
    }

    fn capture_prefix_snapshot_hw(
        &mut self,
        engine_id: u64,
        prefix_len: usize,
        greedy_tok0: Option<u32>,
        max_bytes: usize,
        _health: &mut DeviceHealthState,
    ) -> Result<Option<StampedPrefixSnapshot<Self::PrefixPayload>>> {
        let owned = self.owned.as_ref().expect("resources live until Drop");
        let active_mtp = (self.spec_mode != MetalSpecMode::Standard)
            .then_some(owned.mtp.as_ref())
            .flatten();
        capture_snapshot(
            engine_id,
            &self.fingerprint,
            &owned.model,
            active_mtp,
            prefix_len,
            greedy_tok0,
            max_bytes,
        )
    }

    fn after_prefill_hw(&mut self, prompt_ids: &[u32]) -> Result<()> {
        let p = prompt_ids.len();
        let owned = self.owned.as_ref().expect("live");
        let (has_mtp, w4) = (owned.mtp.is_some(), owned.model.s.w4cfg);
        match self.spec_mode {
            MetalSpecMode::MxDc => {
                owned.model.s.set_ctl(p, p, true);
                let mut st = MxDcState::after_prefill(prompt_ids, has_mtp, w4);
                st.pld_sota = self.pld_sota;
                self.session = MetalSession::MxDc(st);
            }
            MetalSpecMode::Mtp2Only => {
                owned.model.s.set_ctl(p, p, true);
                self.session =
                    MetalSession::Mtp2(MxDcState::after_prefill(prompt_ids, has_mtp, w4));
            }
            MetalSpecMode::Standard => {
                self.session = MetalSession::Standard {
                    hist: prompt_ids.to_vec(),
                    next_pos: p,
                };
            }
        }
        Ok(())
    }

    fn check_decode_ready_hw(&self) -> Result<()> {
        let (c_val, pos_val) = match &self.session {
            MetalSession::MxDc(st) | MetalSession::Mtp2(st) => (st.c, st.pos),
            MetalSession::Standard { next_pos, .. } => (*next_pos, *next_pos),
            MetalSession::Idle => {
                return Err(RuntimeError::Runtime(
                    "decode_step called before prefill_step".into(),
                ));
            }
        };
        check_decode_context_fits(
            c_val,
            pos_val,
            self.effective_max_context,
            crate::eng::nslot(),
        )?;
        check_layer0_no_ple(&self.owned.as_ref().expect("live").model)
    }

    fn max_spec_width_hw(&self) -> usize {
        match &self.session {
            MetalSession::MxDc(st) => max_spec_width(
                st.c,
                st.pos,
                self.effective_max_context,
                crate::eng::nslot(),
            ),
            _ => 1,
        }
    }

    fn seed_mtp_hw(
        &mut self,
        anchor: u32,
        want_drafts: bool,
        health: &mut DeviceHealthState,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        self.seed_mtp_internal(anchor, want_drafts, want_drafts, health)
    }

    fn note_verify_draft_source_hw(&mut self, mtp_drafted: usize, pld_drafted: usize) {
        if let MetalSession::MxDc(state) = &mut self.session {
            state.next_verify_pure_pld = state.pld_sota && mtp_drafted == 0 && pld_drafted > 0;
        }
    }

    fn verify_greedy_hw(
        &mut self,
        cand: &[u32],
        health: &mut DeviceHealthState,
    ) -> Result<SpecStepOutcome> {
        let vocab = self.config.vocab;
        let res = {
            let owned = self.owned.as_mut().expect("resources live until Drop");
            let mut sink = mk_sink(health, &mut self.timed_out_cbs);
            let MetalSession::MxDc(state) = &mut self.session else {
                return Err(RuntimeError::Runtime("expected MxDc session".into()));
            };
            run_mx_greedy_spec(
                &owned.model,
                owned.mtp.as_ref(),
                &mut owned.spec_bufs,
                state,
                cand,
                vocab,
                &mut sink,
            )
        };
        self.sync_quarantine(health);
        res
    }

    fn verify_sampled_hw<F>(
        &mut self,
        cand: &[u32],
        health: &mut DeviceHealthState,
        sample: F,
    ) -> Result<SpecStepOutcome>
    where
        F: FnOnce(&[f32]) -> Result<(Vec<u32>, bool)>,
    {
        let vocab = self.config.vocab;
        let res = {
            let owned = self.owned.as_mut().expect("resources live until Drop");
            let mut sink = mk_sink(health, &mut self.timed_out_cbs);
            let MetalSession::MxDc(state) = &mut self.session else {
                return Err(RuntimeError::Runtime("expected MxDc session".into()));
            };
            run_mx_sampled_spec(
                &owned.model,
                owned.mtp.as_ref(),
                &mut owned.spec_bufs,
                state,
                cand,
                vocab,
                &mut sink,
                sample,
            )
        };
        self.sync_quarantine(health);
        res
    }

    fn decode_serial_greedy_hw(
        &mut self,
        last_token: u32,
        keep_mtp_kv: bool,
        health: &mut DeviceHealthState,
    ) -> Result<u32> {
        let vocab = self.config.vocab;
        let res = {
            let owned = self.owned.as_ref().expect("resources live until Drop");
            let mut sink = mk_sink(health, &mut self.timed_out_cbs);
            let MetalSession::MxDc(state) = &mut self.session else {
                return Err(RuntimeError::Runtime("expected MxDc session".into()));
            };
            run_mx_greedy_serial(
                &owned.model,
                owned.mtp.as_ref(),
                &owned.spec_bufs,
                state,
                last_token,
                vocab,
                keep_mtp_kv,
                &mut sink,
            )
        };
        self.sync_quarantine(health);
        res
    }

    fn decode_serial_logits_hw(
        &mut self,
        last_token: u32,
        health: &mut DeviceHealthState,
    ) -> Result<Vec<f32>> {
        let vocab = self.config.vocab;
        let res = {
            let owned = self.owned.as_ref().expect("resources live until Drop");
            let has_mtp = owned.mtp.is_some();
            let mut sink = mk_sink(health, &mut self.timed_out_cbs);
            let MetalSession::MxDc(state) = &mut self.session else {
                return Err(RuntimeError::Runtime("expected MxDc session".into()));
            };
            run_mx_logits_serial(&owned.model, state, last_token, vocab, has_mtp, &mut sink)
        };
        self.sync_quarantine(health);
        res
    }

    fn decode_custom_hw(
        &mut self,
        last_token: u32,
        mode: StepMode,
        ctrl: &mut SpecController,
        health: &mut DeviceHealthState,
    ) -> Result<StepOutput> {
        match self.session {
            MetalSession::Mtp2(_) => self.decode_mtp2_custom(last_token, mode, ctrl, health),
            MetalSession::Standard { .. } => {
                let vocab = self.config.vocab;
                let res = {
                    let owned = self.owned.as_ref().expect("resources live until Drop");
                    let mut sink = mk_sink(health, &mut self.timed_out_cbs);
                    let MetalSession::Standard { hist, next_pos } = &mut self.session else {
                        unreachable!()
                    };
                    run_standard_decode(
                        &owned.model,
                        hist,
                        next_pos,
                        last_token,
                        mode,
                        vocab,
                        self.effective_max_context,
                        &mut sink,
                    )
                };
                self.sync_quarantine(health);
                let out = res?;
                ctrl.cur_pos += 1;
                ctrl.telemetry.serial_steps += 1;
                Ok(out)
            }
            _ => Err(RuntimeError::Runtime(
                "decode_custom_hw invoked for non-custom Metal session".into(),
            )),
        }
    }

    fn memory_stats_hw(
        &self,
        health: &DeviceHealthState,
        ctrl: &SpecController,
        prefix_cache: &HybridPrefixCache<Self::PrefixPayload>,
    ) -> Result<MemoryStats> {
        collect_memory_stats(
            self.mtp_enabled,
            self.allocated_prefill_m,
            self.spec_mode,
            health,
            ctrl,
            prefix_cache,
            self.owned.as_ref().map(|o| &*o.model.s.probit_stats),
        )
    }
}

/// Apple Silicon Metal adapter implementing the narrow [`StepDevice`] seam (`Send`, not `Sync`).
pub struct MetalStepDevice(SpecSessionEngine<MetalHardwareAdapter>);

impl MetalStepDevice {
    /// Load a Qwen4 / Qwen3.8 checkpoint onto Apple Silicon Metal.
    pub fn open(spec: &BackendLoadSpec) -> Result<Self> {
        let loaded = load_metal_bundle_locked(spec)?;
        let (max_drafts, mtp_enabled, pld_sota) = (
            loaded.model.s.w4cfg.mtp_max_drafts,
            loaded.mtp.is_some(),
            loaded.env_cfg.enable_pld_sota,
        );
        let has_phat = loaded
            .model
            .lmh
            .as_ref()
            .is_some_and(super::spec_exec::supports_phat);
        let (ctrl, prefix_cache) = build_metal_session_parts(
            loaded.env_cfg,
            mtp_enabled,
            loaded.spec_mode == MetalSpecMode::MxDc,
            loaded.effective_max_context,
            &loaded.dyn_c_csv,
            max_drafts,
            has_phat,
            loaded.v2_fused_floor,
        );
        let engine_id = prefix_cache.engine_id();
        let fingerprint = build_fingerprint(&loaded.model, mtp_enabled);
        let spec_bufs = MetalSpecBuffers::new(&loaded.model.dev, max_drafts);

        let hw = MetalHardwareAdapter {
            served_name: spec.effective_model_name("erallm-metal"),
            config: loaded.config,
            default_stop_ids: loaded.default_stop_ids,
            mtp_enabled,
            allocated_prefill_m: loaded.allocated_prefill_m,
            effective_max_context: loaded.effective_max_context,
            has_gdn_prefill_pipeline: loaded.has_gdn_prefill_pipeline,
            spec_mode: loaded.spec_mode,
            pld_sota,
            #[cfg(test)]
            v2_fused_floor: loaded.v2_fused_floor,
            owned: Some(MetalGpuResources {
                model: loaded.model,
                mtp: loaded.mtp,
                spec_bufs,
                _device_lease: loaded.device_lease,
            }),
            engine_id,
            fingerprint,
            native_dirty: false,
            quarantined: false,
            timed_out_cbs: Vec::new(),
            session: MetalSession::Idle,
        };
        Ok(Self(SpecSessionEngine::new(hw, ctrl, prefix_cache)))
    }

    #[cfg(test)]
    pub(crate) fn set_spec_env_for_test(&mut self, cfg: MetalSpecEnvConfig) -> Result<()> {
        self.0.health().ensure_operational()?;
        let (spec_mode, active_mtp, fingerprint, max_drafts, has_phat, w6h_on) = {
            let res = self.0.adapter().owned.as_ref().expect("live");
            let can_mx_dc = res.model.k.mega.is_none()
                && res.model.k.fuse
                && res.model.k.gdn.as_ref().is_some_and(|g| g.0 == "fp32")
                && crate::gdnw::dc_on();
            let mode = resolve_spec_mode(
                res.mtp.is_some(),
                res.model.lmh.is_some(),
                can_mx_dc,
                res.model.k.mega.is_some(),
                res.model.k.fuse,
                cfg.width_policy,
            )?;
            let active_mtp = mode != MetalSpecMode::Standard && res.mtp.is_some();
            (
                mode,
                active_mtp,
                build_fingerprint(&res.model, active_mtp),
                res.model.s.w4cfg.mtp_max_drafts,
                res.model
                    .lmh
                    .as_ref()
                    .is_some_and(super::spec_exec::supports_phat),
                res.model.s.w6h.is_some(),
            )
        };
        let hw = self.0.adapter_mut();
        (hw.spec_mode, hw.mtp_enabled, hw.pld_sota, hw.fingerprint) =
            (spec_mode, active_mtp, cfg.enable_pld_sota, fingerprint);
        let mcfg = crate::model_cfg::global_cfg();
        let dyn_c_csv = resolve_metal_dyn_c_csv(
            mcfg.is_35b(),
            w6h_on,
            mcfg.default_dyn_c(),
            std::env::var("Q38_DYN_C"),
        )?;
        let (ctrl, prefix_cache) = build_metal_session_parts(
            cfg,
            active_mtp,
            spec_mode == MetalSpecMode::MxDc,
            self.0.adapter().effective_max_context,
            &dyn_c_csv,
            max_drafts,
            has_phat,
            self.0.adapter().v2_fused_floor,
        );
        self.0.adapter_mut().engine_id = prefix_cache.engine_id();
        self.0.reconfigure(ctrl, prefix_cache)
    }
}

impl StepDevice for MetalStepDevice {
    fn backend_id(&self) -> &str {
        self.0.backend_id()
    }
    fn served_name(&self) -> &str {
        self.0.served_name()
    }
    fn model_config(&self) -> &ModelConfig {
        self.0.model_config()
    }
    fn default_stop_ids(&self) -> &[u32] {
        self.0.default_stop_ids()
    }
    fn max_context(&self) -> Option<usize> {
        self.0.max_context()
    }
    fn reset(&mut self) -> Result<()> {
        self.0.reset()
    }
    fn prefill_step(&mut self, prompt_ids: &[u32], mode: StepMode) -> Result<StepOutput> {
        self.0.prefill_step(prompt_ids, mode)
    }
    fn decode_step(&mut self, last_token: u32, mode: StepMode) -> Result<StepOutput> {
        self.0.decode_step(last_token, mode)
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
        self.0
            .decode_spec_sampled_step(last_token, temperature, top_p, max_emit, stop_ids, rng)
    }
    fn memory_stats(&self) -> Result<MemoryStats> {
        self.0.memory_stats()
    }
}
