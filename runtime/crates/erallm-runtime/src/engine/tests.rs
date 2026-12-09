//! Exhaustive 0-GPU tests for `erallm-runtime::engine` (`SpecSessionEngine<FakeSpecHardware>`,
//! `SpecController`, `HybridPrefixCache`, `DeviceHealthState`, `ContentionRegistry`, `SpecEnvConfig`).

use std::collections::HashMap;
use std::sync::Arc;

use crate::backend::{StepMode, StepOutput};
use crate::config::ModelConfig;
use crate::error::{Result, RuntimeError};
use crate::speculative::QWEN4_CUDA_PRIOR;
use crate::types::MemoryStats;

use super::adapter::{
    HardwareCapabilities, SnapshotSizeEstimate, SpecHardwareAdapter, SpecStepOutcome,
};
use super::config::{
    dinkelbach_from_csv, validate_sampling_params, SpecEnvConfig, SpecWidthPolicy,
    CUDA_SPEC_ENV_NAMES, METAL_SPEC_ENV_NAMES,
};
use super::controller::{AutoWidthStrategy, SpecController, SpecControllerConfig};
use super::health::{ContentionRegistry, ContentionTracker, DeviceHealthState};
use super::prefix::{HybridPrefixCache, StampedPrefixSnapshot};

const METAL_PRIOR_35B: [f64; 6] = [10.10, 12.10, 14.20, 17.20, 19.10, 20.40];

pub(super) fn cross_line_history() -> Vec<u32> {
    vec![
        11, 12, 13, 14, 198, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99, 11, 12, 13, 14, 198, 1, 2,
    ]
}

pub(super) fn make_cuda_ctrl(has_mtp: bool, max_seq: usize) -> SpecController {
    let env_cfg = SpecEnvConfig::from_lookup(&CUDA_SPEC_ENV_NAMES, |_| None).unwrap();
    SpecController::new(
        SpecControllerConfig {
            env_cfg,
            has_mtp,
            can_spec_verify: true,
            max_seq,
            prior_costs: QWEN4_CUDA_PRIOR,
            default_pld_q: 0.72,
            width_strategy: AutoWidthStrategy::V2AllWidths,
        },
        Arc::new(ContentionTracker::new()),
    )
}

pub(super) fn make_metal_ctrl(
    has_mtp: bool,
    can_spec_verify: bool,
    max_seq: usize,
) -> SpecController {
    let env_cfg = SpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |_| None).unwrap();
    SpecController::new(
        SpecControllerConfig {
            env_cfg,
            has_mtp,
            can_spec_verify,
            max_seq,
            prior_costs: METAL_PRIOR_35B,
            default_pld_q: 0.85,
            width_strategy: AutoWidthStrategy::MetalBaselineMtpFloor,
        },
        Arc::new(ContentionTracker::new()),
    )
}

pub(super) struct FakeSpecHardware {
    pub(super) cfg: ModelConfig,
    pub(super) caps: HardwareCapabilities,
    pub(super) vocab: usize,
    pub(super) max_seq: usize,
    pub(super) cur_pos: usize,
    pub(super) snap_bytes_per_tok: usize,
    pub(super) hash_native_history: bool,
    pub(super) native_tokens: Vec<u32>,
    pub(super) fail_next_verify: Option<String>,
    pub(super) fail_next_capture: Option<String>,
    pub(super) skip_next_capture: bool,
    pub(super) fail_next_reset: Option<String>,
    pub(super) panic_next_reset: bool,
    pub(super) quarantine_next_verify: bool,
    pub(super) fail_decode_ready: bool,
    pub(super) greedy_delta: u32,
    pub(super) seeded_calls: usize,
    pub(super) serial_greedy_calls: usize,
    pub(super) serial_logits_calls: usize,
    pub(super) last_verify_width: Option<usize>,
    pub(super) sampled_logits_targets: Option<Vec<u32>>,
    pub(super) last_allow_next_drafts: Option<bool>,
    pub(super) last_committed: Vec<u32>,
    pub(super) restored_prefixes: Vec<usize>,
    pub(super) captured_prefixes: Vec<usize>,
    pub(super) next_drafts: Vec<u32>,
    pub(super) next_probs: Vec<f32>,
}

impl FakeSpecHardware {
    pub(super) fn new(vocab: usize, max_seq: usize, exact_logits_hit: bool) -> Self {
        let mut cfg = ModelConfig::qwen4_35b();
        cfg.vocab = vocab;
        Self {
            cfg,
            caps: HardwareCapabilities {
                backend_id: "fake",
                supports_unified_spec: true,
                supports_exact_logits_prefix_hit: exact_logits_hit,
                reset_gate_on_prefill: exact_logits_hit,
            },
            vocab,
            max_seq,
            cur_pos: 0,
            snap_bytes_per_tok: 64,
            hash_native_history: false,
            native_tokens: Vec::new(),
            fail_next_verify: None,
            fail_next_capture: None,
            skip_next_capture: false,
            fail_next_reset: None,
            panic_next_reset: false,
            quarantine_next_verify: false,
            fail_decode_ready: false,
            greedy_delta: 1,
            seeded_calls: 0,
            serial_greedy_calls: 0,
            serial_logits_calls: 0,
            last_verify_width: None,
            sampled_logits_targets: None,
            last_allow_next_drafts: None,
            last_committed: Vec::new(),
            restored_prefixes: Vec::new(),
            captured_prefixes: Vec::new(),
            next_drafts: vec![3, 4],
            next_probs: vec![0.95, 0.92],
        }
    }

    fn native_next_tok(&self, prompt_ids: &[u32]) -> u32 {
        if self.hash_native_history {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &t in &self.native_tokens {
                h = (h ^ t as u64).wrapping_mul(0x100_0000_01b3);
            }
            (h as usize % self.vocab) as u32
        } else {
            (prompt_ids[prompt_ids.len() - 1] + 1) % self.vocab as u32
        }
    }

    fn peaked_logits(&self, target: u32) -> Vec<f32> {
        let mut lg = vec![-20.0f32; self.vocab];
        lg[(target as usize) % self.vocab] = 20.0;
        lg
    }
}

impl SpecHardwareAdapter for FakeSpecHardware {
    type PrefixPayload = Vec<u8>;

    fn capabilities(&self) -> HardwareCapabilities {
        self.caps
    }
    fn served_name(&self) -> &str {
        "fake-qwen4"
    }
    fn model_config(&self) -> &ModelConfig {
        &self.cfg
    }
    fn default_stop_ids(&self) -> &[u32] {
        &[15]
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn reset_hw(&mut self, _health: &mut DeviceHealthState) -> Result<()> {
        if self.panic_next_reset {
            self.panic_next_reset = false;
            panic!("simulated panic during reset_hw");
        }
        if let Some(msg) = self.fail_next_reset.take() {
            return Err(RuntimeError::Runtime(msg));
        }
        self.cur_pos = 0;
        self.native_tokens.clear();
        Ok(())
    }
    fn check_prefill_capacity(&self, prompt_len: usize) -> Result<()> {
        if prompt_len > self.max_seq {
            return Err(RuntimeError::Runtime("prompt exceeds max_seq".into()));
        }
        Ok(())
    }
    fn validate_prefix_payload(&self, snap: &StampedPrefixSnapshot<Self::PrefixPayload>) -> bool {
        snap.payload.len() == snap.prefix_len * self.snap_bytes_per_tok
    }
    fn restore_prefix_hw(
        &mut self,
        snap: &StampedPrefixSnapshot<Self::PrefixPayload>,
        _health: &mut DeviceHealthState,
    ) -> Result<()> {
        self.restored_prefixes.push(snap.prefix_len);
        self.cur_pos = snap.prefix_len;
        self.native_tokens.truncate(snap.prefix_len);
        Ok(())
    }
    fn finish_exact_prefix_hit_hw(
        &mut self,
        prompt_ids: &[u32],
        cached_tok0: Option<u32>,
        mode: StepMode,
        _health: &mut DeviceHealthState,
    ) -> Result<(StepOutput, Option<u32>)> {
        let tok0 = cached_tok0.unwrap_or_else(|| self.native_next_tok(prompt_ids));
        match mode {
            StepMode::Greedy => Ok((StepOutput::Tokens(vec![tok0]), Some(tok0))),
            StepMode::Logits => Ok((StepOutput::Logits(self.peaked_logits(tok0)), None)),
        }
    }
    fn prefill_hw(
        &mut self,
        prompt_ids: &[u32],
        start: usize,
        mode: StepMode,
        _health: &mut DeviceHealthState,
    ) -> Result<(StepOutput, Option<u32>)> {
        assert!(start < prompt_ids.len());
        // Mirror CUDA append-at-cursor behavior (does NOT auto-reset inside prefill_hw).
        self.native_tokens.extend_from_slice(&prompt_ids[start..]);
        self.cur_pos = self.native_tokens.len();
        let tok0 = self.native_next_tok(prompt_ids);
        match mode {
            StepMode::Greedy => Ok((StepOutput::Tokens(vec![tok0]), Some(tok0))),
            StepMode::Logits => Ok((StepOutput::Logits(self.peaked_logits(tok0)), None)),
        }
    }
    fn estimate_prefix_snapshot_bytes(&self, prefix_len: usize) -> SnapshotSizeEstimate {
        match prefix_len.checked_mul(self.snap_bytes_per_tok) {
            Some(b) => SnapshotSizeEstimate::Exact(b),
            None => SnapshotSizeEstimate::Skip,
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
        if let Some(msg) = self.fail_next_capture.take() {
            return Err(RuntimeError::Runtime(msg));
        }
        if self.skip_next_capture {
            self.skip_next_capture = false;
            return Ok(None);
        }
        let bytes = prefix_len * self.snap_bytes_per_tok;
        if bytes > max_bytes {
            return Ok(None);
        }
        self.captured_prefixes.push(prefix_len);
        Ok(Some(StampedPrefixSnapshot::new(
            engine_id,
            prefix_len,
            bytes,
            greedy_tok0,
            vec![0xAB; bytes],
        )))
    }
    fn after_prefill_hw(&mut self, prompt_ids: &[u32]) -> Result<()> {
        self.cur_pos = prompt_ids.len();
        Ok(())
    }
    fn check_decode_ready_hw(&self) -> Result<()> {
        if self.fail_decode_ready || self.cur_pos >= self.max_seq {
            return Err(RuntimeError::Runtime("context limit reached".into()));
        }
        Ok(())
    }
    fn max_spec_width_hw(&self) -> usize {
        self.max_seq.saturating_sub(self.cur_pos).clamp(1, 6)
    }
    fn seed_mtp_hw(
        &mut self,
        _anchor: u32,
        want_drafts: bool,
        _health: &mut DeviceHealthState,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        self.seeded_calls += 1;
        if want_drafts {
            Ok(Some((self.next_drafts.clone(), self.next_probs.clone())))
        } else {
            Ok(None)
        }
    }
    fn verify_greedy_hw(
        &mut self,
        cand: &[u32],
        health: &mut DeviceHealthState,
    ) -> Result<SpecStepOutcome> {
        if self.quarantine_next_verify {
            self.quarantine_next_verify = false;
            health.latch_quarantine("simulated GPU timeout");
            return Err(RuntimeError::Runtime("simulated GPU timeout".into()));
        }
        if let Some(msg) = self.fail_next_verify.take() {
            return Err(RuntimeError::Runtime(msg));
        }
        let greedy: Vec<u32> = cand
            .iter()
            .map(|&t| (t + self.greedy_delta) % self.vocab as u32)
            .collect();
        let accepted = SpecController::count_accepted(cand, &greedy);
        let emitted = greedy[..accepted].to_vec();
        self.cur_pos += accepted;
        self.last_verify_width = Some(cand.len());
        self.last_committed = emitted.clone();
        Ok(SpecStepOutcome {
            emitted,
            drafts: self.next_drafts.clone(),
            probs: self.next_probs.clone(),
        })
    }
    fn verify_sampled_hw<F>(
        &mut self,
        cand: &[u32],
        _health: &mut DeviceHealthState,
        sample: F,
    ) -> Result<SpecStepOutcome>
    where
        F: FnOnce(&[f32]) -> Result<(Vec<u32>, bool)>,
    {
        let mut flat = Vec::with_capacity(cand.len() * self.vocab);
        let custom = self.sampled_logits_targets.take();
        for (idx, &tok) in cand.iter().enumerate() {
            let target = custom
                .as_ref()
                .and_then(|v| v.get(idx).copied())
                .unwrap_or((tok + 1) % self.vocab as u32);
            flat.extend(self.peaked_logits(target));
        }
        let (tokens, allow_next) = sample(&flat)?;
        self.cur_pos += tokens.len();
        self.last_verify_width = Some(cand.len());
        self.last_allow_next_drafts = Some(allow_next);
        self.last_committed = tokens.clone();
        Ok(SpecStepOutcome {
            emitted: tokens,
            drafts: if allow_next {
                self.next_drafts.clone()
            } else {
                Vec::new()
            },
            probs: if allow_next {
                self.next_probs.clone()
            } else {
                Vec::new()
            },
        })
    }
    fn decode_serial_greedy_hw(
        &mut self,
        last_token: u32,
        _keep_mtp_kv: bool,
        _health: &mut DeviceHealthState,
    ) -> Result<u32> {
        self.cur_pos += 1;
        self.serial_greedy_calls += 1;
        Ok((last_token + self.greedy_delta) % self.vocab as u32)
    }
    fn decode_serial_logits_hw(
        &mut self,
        last_token: u32,
        _health: &mut DeviceHealthState,
    ) -> Result<Vec<f32>> {
        self.cur_pos += 1;
        self.serial_logits_calls += 1;
        Ok(self.peaked_logits((last_token + 1) % self.vocab as u32))
    }
    fn memory_stats_hw(
        &self,
        health: &DeviceHealthState,
        ctrl: &SpecController,
        prefix_cache: &HybridPrefixCache<Self::PrefixPayload>,
    ) -> Result<MemoryStats> {
        let mut stats = MemoryStats::default();
        stats
            .metadata
            .insert("quarantined".into(), health.is_quarantined().to_string());
        stats.metadata.insert(
            "session_invalid".into(),
            health.is_session_invalid().to_string(),
        );
        stats
            .metadata
            .insert("spec_steps".into(), ctrl.telemetry.spec_steps.to_string());
        stats
            .metadata
            .insert("prefix_entries".into(), prefix_cache.len().to_string());
        Ok(stats)
    }
}

#[test]
fn env_config_parses_metal_strict_and_cuda_knobs() {
    let def = SpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |_| None).unwrap();
    assert_eq!(def.width_policy, SpecWidthPolicy::Auto);
    assert!(def.enable_spec_sampling);
    assert!(def.enable_pld);
    assert!(!def.enable_pld_sota);
    assert!(!def.enable_pld_first);
    assert!(def.enable_gate);
    assert!(def.prefix_cache_enabled());
    assert_eq!(def.prefix_cache_max_bytes, 1024 * 1024 * 1024);

    let mut legacy = HashMap::new();
    legacy.insert("Q38_MTP_M", "3".to_string());
    let cfg_leg =
        SpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |k| legacy.get(k).cloned()).unwrap();
    assert_eq!(cfg_leg.width_policy, SpecWidthPolicy::Fixed(3));

    for bad in ["", "   ", "0", "7", "-1", "bogus"] {
        let err = SpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |k| match k {
            "ERALLM_METAL_SPEC_M" => Some(bad.to_string()),
            "Q38_MTP_M" => Some("3".to_string()),
            _ => None,
        })
        .expect_err("strict metal width must reject blank/invalid");
        assert_eq!(err.code(), "config_error");
    }

    // Metal enables opt-in `ERALLM_METAL_PLD_SOTA` (default OFF) and ignores CUDA-only `MAX_MTP_CTX` / `ROUND_COST_PATH`.
    let metal_extra = SpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |k| match k {
        "ERALLM_METAL_PLD_SOTA" => Some("1".into()),
        "ERALLM_METAL_MAX_MTP_CTX" => Some("64".into()),
        "ERALLM_METAL_ROUND_COST_PATH" => Some("round_cost.json".into()),
        "ERALLM_METAL_PREFIX_CACHE_MIB" => Some(" 0 ".into()),
        _ => None,
    })
    .unwrap();
    assert!(metal_extra.enable_pld_sota);
    assert!(metal_extra.enable_pld_first);
    assert_eq!(metal_extra.max_mtp_ctx, None);
    assert_eq!(metal_extra.round_cost_path, None);
    assert_eq!(metal_extra.prefix_cache_max_bytes, 0);

    for ok_off in ["", "0"] {
        let cfg = SpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |k| {
            (k == "ERALLM_METAL_PLD_SOTA").then(|| ok_off.into())
        })
        .unwrap();
        assert!(!cfg.enable_pld_sota && !cfg.enable_pld_first);
    }
    for bad in [" 1 ", "1 ", " 1", "0 ", "2", "true", "false", "on", "yes"] {
        let err = SpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |k| {
            (k == "ERALLM_METAL_PLD_SOTA").then(|| bad.into())
        })
        .expect_err("strict ERALLM_METAL_PLD_SOTA must reject padded/non-binary values");
        assert_eq!(err.code(), "config_error", "bad={bad:?}");
    }

    let cuda_def = SpecEnvConfig::from_lookup(&CUDA_SPEC_ENV_NAMES, |_| None).unwrap();
    assert!(cuda_def.enable_pld_sota);
    assert!(!cuda_def.enable_pld_first);
    // CUDA preserves untrimmed literal rules: `" 1 "` / `"01"` -> Auto, `" 0 "` -> default budget/bool.
    for non_lit in [" 1 ", "01", "bogus"] {
        let cfg = SpecEnvConfig::from_lookup(&CUDA_SPEC_ENV_NAMES, |k| match k {
            "ERALLM_CUDA_SPEC_M" => Some(non_lit.into()),
            "ERALLM_CUDA_PREFIX_CACHE_MIB" => Some(" 0 ".into()),
            "ERALLM_CUDA_PLD" => Some(" 0 ".into()),
            "ERALLM_CUDA_MAX_MTP_CTX" => Some(" 64 ".into()),
            "ERALLM_CUDA_ROUND_COST_PATH" => Some(" costs.json".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(cfg.width_policy, SpecWidthPolicy::Auto);
        assert_eq!(cfg.prefix_cache_max_bytes, 1024 * 1024 * 1024);
        assert!(cfg.enable_pld);
        assert_eq!(cfg.max_mtp_ctx, None);
        assert_eq!(
            cfg.round_cost_path.as_deref(),
            Some(std::path::Path::new(" costs.json"))
        );
    }
    let cuda_exact = SpecEnvConfig::from_lookup(&CUDA_SPEC_ENV_NAMES, |k| match k {
        "ERALLM_CUDA_SPEC_M" => Some("1".into()),
        "ERALLM_CUDA_PREFIX_CACHE_MIB" => Some("0".into()),
        "ERALLM_CUDA_MAX_MTP_CTX" => Some("64".into()),
        _ => None,
    })
    .unwrap();
    assert_eq!(cuda_exact.width_policy, SpecWidthPolicy::Fixed(1));
    assert_eq!(cuda_exact.prefix_cache_max_bytes, 0);
    assert_eq!(cuda_exact.max_mtp_ctx, Some(64));

    let sel = dinkelbach_from_csv("10.10,12.10,14.20,17.20,19.10,20.40", METAL_PRIOR_35B, 0.85);
    assert_eq!(sel.select_width(6, &[0.65, 0.50]), 3);
    assert!(validate_sampling_params(0.7, 0.9).is_ok());
    assert!(validate_sampling_params(-0.1, 0.9).is_err());
    assert!(validate_sampling_params(0.7, 0.0).is_err());
}

#[test]
fn hybrid_prefix_cache_enforces_origin_corruption_prealloc_and_1_evicts_2() {
    let mut cache = HybridPrefixCache::<Vec<u8>>::new(true, 1024, 4);
    let other = HybridPrefixCache::<Vec<u8>>::new(true, 1024, 4);
    assert_ne!(cache.engine_id(), 0);
    assert!(other.engine_id() > cache.engine_id());

    let foreign = StampedPrefixSnapshot::new(other.engine_id(), 4, 128, Some(1), vec![0; 128]);
    assert!(!cache.insert(vec![1, 2, 3, 4], foreign));

    let s1 = StampedPrefixSnapshot::new(cache.engine_id(), 4, 300, Some(9), vec![1; 300]);
    let s2 = StampedPrefixSnapshot::new(cache.engine_id(), 4, 300, Some(8), vec![2; 300]);
    assert!(cache.insert(vec![1, 1, 1, 1], s1));
    assert!(cache.insert(vec![2, 2, 2, 2], s2));
    assert_eq!((cache.len(), cache.stores()), (2, 2));

    // One large entry (800 B) evicts both 300 B entries under 1024 B budget and still counts as stored.
    let big = StampedPrefixSnapshot::new(cache.engine_id(), 5, 800, Some(7), vec![3; 800]);
    assert!(cache.insert(vec![3, 3, 3, 3, 3], big));
    assert_eq!((cache.len(), cache.stores()), (1, 3));
    assert!(cache
        .lookup_longest(&[3, 3, 3, 3, 3], true, |_| true)
        .is_some());
    assert!(cache
        .lookup_longest(&[3, 3, 3, 3, 3], false, |_| true)
        .is_none());

    cache.mark_corrupted();
    assert!(!cache.is_active());
    assert!(cache
        .lookup_longest(&[3, 3, 3, 3, 3], true, |_| true)
        .is_none());
    cache.clear_corrupted();
    assert!(cache
        .lookup_longest(&[3, 3, 3, 3, 3], true, |_| true)
        .is_some());
}

#[test]
fn controller_m7_m8_m9_and_sampled_gate_immunity() {
    // M7: PLD-only Auto routes through choose_width_v2 and shrinks when pld_q degrades.
    let mut rt = make_cuda_ctrl(false, 4096);
    rt.cur_pos = 128;
    rt.pld.observe(&[
        10, 11, 12, 198, 20, 21, 22, 30, 40, 50, 60, 70, 80, 99, 10, 11, 12, 198, 20, 21, 22, 30,
    ]);
    assert!(rt.build_candidates(30, 1000, 6).len() >= 4);
    rt.depth.pld_q = 0.12;
    assert_eq!(rt.build_candidates(30, 1000, 6), vec![30]);
    assert!(rt.build_sampled_candidates(30, 1000, 6, 6).len() >= 4);

    // M8: early MTP reject never trains pld_q; partial PLD counts only observed slots.
    let mut rt_m8 = make_cuda_ctrl(true, 4096);
    rt_m8.cur_pos = 128;
    let q0 = rt_m8.depth.pld_q;
    rt_m8.last_mtp_drafted = 2;
    rt_m8.last_pld_drafted = 3;
    rt_m8.record_spec_outcome(6, 2, 18.0, false, true);
    assert_eq!(rt_m8.depth.pld_q, q0);
    rt_m8.last_mtp_drafted = 2;
    rt_m8.last_pld_drafted = 3;
    rt_m8.record_spec_outcome(6, 4, 14.0, false, true);
    assert!((rt_m8.depth.pld_q - (0.8 * q0 + 0.2 * 0.5)).abs() < 1e-9);

    // M9 + ContentionRegistry weak cleanup and isolation.
    let reg = ContentionRegistry::<i32>::new();
    let t0 = reg.for_key(1);
    let t1 = reg.for_key(2);
    let g0 = t0.begin_op();
    let _g1 = t1.begin_op();
    assert_eq!(reg.notify_epoch(2), 1);
    assert!(!g0.epoch_moved());
    assert_eq!(reg.notify_epoch(1), 1);
    assert!(g0.epoch_moved());
    drop(g0);
    drop(t0);
    assert_eq!(reg.notify_epoch(1), 0);
    assert!(!reg.contains_key(1));

    // Metal MetalBaselineMtpFloor preserves exact baseline width selection ({1,2,3,4,6}, never w=5):
    // with 35B prior, probs=[0.99, 0.99], 2 PLD tokens, and max_emit=5, MUST pick w=4 (NOT 5!).
    let mut mrt = make_metal_ctrl(true, true, 128);
    mrt.cur_pos = 12;
    mrt.pld.observe(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2]);
    mrt.set_pending_drafts(vec![3, 4], vec![0.50, 0.40]);
    assert_eq!(mrt.build_candidates(2, 1000, 6), vec![2, 3, 4]);
    mrt.set_pending_drafts(vec![3, 4], vec![0.99, 0.99]);
    assert_eq!(mrt.build_candidates(2, 1000, 5), vec![2, 3, 4, 5]);
    assert_eq!(
        mrt.build_sampled_candidates(2, 1000, 6, 5),
        vec![2, 3, 4, 5]
    );
    assert_eq!(mrt.build_candidates(2, 1000, 6), vec![2, 3, 4, 5, 6, 7]);
    // R3-M1: Metal greedy width stays fixed across requests (never mutating pld_q or round_cost).
    mrt.set_pending_drafts(vec![3, 4], vec![0.90, 0.90]);
    assert_eq!(mrt.build_candidates(2, 1000, 6), vec![2, 3, 4, 5, 6, 7]);
    mrt.record_spec_outcome(6, 3, 18.0, false, true);
    assert_eq!(mrt.depth.pld_q, 0.85);
    assert_eq!(mrt.round_cost.folded_count(), 0);
    mrt.reset_sequence();
    mrt.cur_pos = 12;
    mrt.pld.observe(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2]);
    mrt.set_pending_drafts(vec![3, 4], vec![0.90, 0.90]);
    assert_eq!(mrt.build_candidates(2, 1000, 6), vec![2, 3, 4, 5, 6, 7]);
}

#[test]
fn controller_sota_guards_round_cost_w5_and_max_ctx() {
    let mut rt = make_cuda_ctrl(true, 32_768);
    rt.cur_pos = 128;
    rt.pld.observe(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2]);
    rt.set_pending_drafts(vec![3, 4], vec![0.95, 0.92]);
    assert_eq!(rt.build_candidates(2, 1000, 6), vec![2, 3, 4]);
    assert_eq!(rt.last_pld_drafted, 0);

    rt.pld.reset();
    rt.pld.observe(&cross_line_history());
    let step_ms = [10.0, 11.2, 12.4, 13.5, 14.5, 21.0];
    for (idx, &ms) in step_ms.iter().enumerate() {
        let w = idx + 1;
        rt.last_verify_width = w;
        for _ in 0..4 {
            if w == 1 {
                rt.record_serial_outcome(ms, false);
            } else {
                rt.record_spec_outcome(w, w, ms, false, true);
            }
        }
    }
    rt.gate.reset();
    assert_eq!(rt.build_candidates(2, 1000, 6), vec![2, 3, 4, 5, 6]);
    assert_eq!(rt.last_pld_drafted, 2);

    rt.env_cfg.max_mtp_ctx = Some(4096);
    rt.cur_pos = 4097;
    assert_eq!(rt.build_candidates(2, 1000, 6), vec![2]);
}
