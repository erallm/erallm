//! Deterministic 0-GPU [`StepDevice`] adapter for testing both greedy/MTP and logits sampling lanes.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::backend::{StepDevice, StepMode, StepOutput};
use crate::catalog::{BackendDiagnostics, BackendFactory, BackendLoadSpec};
use crate::config::ModelConfig;
use crate::error::{Result, RuntimeError};
use crate::sampler::{argmax_logits, SplitMix64};
use crate::speculative_sampling::speculative_rejection_sample_point_mass;
use crate::types::MemoryStats;

/// Shared lock-free call counters exposed by [`MockStepDevice::counters`] for unit tests.
#[derive(Debug, Default)]
pub struct MockCounters {
    reset_count: AtomicU64,
    prefill_count: AtomicU64,
    decode_count: AtomicU64,
    greedy_step_count: AtomicU64,
    logits_step_count: AtomicU64,
    spec_sampled_step_count: AtomicU64,
    device_pos: AtomicU64,
}

impl MockCounters {
    /// Number of [`StepDevice::reset`] calls observed.
    pub fn reset_count(&self) -> u64 {
        self.reset_count.load(Ordering::Relaxed)
    }

    /// Number of [`StepDevice::prefill_step`] calls observed.
    pub fn prefill_count(&self) -> u64 {
        self.prefill_count.load(Ordering::Relaxed)
    }

    /// Number of [`StepDevice::decode_step`] calls observed.
    pub fn decode_count(&self) -> u64 {
        self.decode_count.load(Ordering::Relaxed)
    }

    /// Number of steps executed on [`StepMode::Greedy`].
    pub fn greedy_step_count(&self) -> u64 {
        self.greedy_step_count.load(Ordering::Relaxed)
    }

    /// Number of steps executed on [`StepMode::Logits`].
    pub fn logits_step_count(&self) -> u64 {
        self.logits_step_count.load(Ordering::Relaxed)
    }

    /// Number of decode steps executed via [`StepDevice::decode_spec_sampled_step`].
    pub fn spec_sampled_step_count(&self) -> u64 {
        self.spec_sampled_step_count.load(Ordering::Relaxed)
    }

    /// Current committed sequence position on the mock device (reset to 0 on `reset()`).
    pub fn device_pos(&self) -> u64 {
        self.device_pos.load(Ordering::Relaxed)
    }
}

/// Deterministic 0-GPU [`StepDevice`] for cross-platform tests, CI checks, and CLI `--backend mock`.
#[derive(Debug)]
pub struct MockStepDevice {
    served_name: String,
    config: ModelConfig,
    default_stop_ids: Vec<u32>,
    scripted_tokens: Vec<u32>,
    scripted_logits: Vec<Vec<f32>>,
    batch_size: usize,
    spec_draft_width: usize,
    spec_draft_tokens: Vec<u32>,
    repeating: bool,
    max_context: Option<usize>,
    memory_stats: MemoryStats,
    cursor: usize,
    counters: Arc<MockCounters>,
}

impl MockStepDevice {
    /// Construct a new `MockStepDevice` that emits `scripted_tokens` (one per step by default).
    pub fn new(
        served_name: impl Into<String>,
        config: ModelConfig,
        default_stop_ids: Vec<u32>,
        scripted_tokens: Vec<u32>,
    ) -> Self {
        Self {
            served_name: served_name.into(),
            config,
            default_stop_ids,
            scripted_tokens,
            scripted_logits: Vec::new(),
            batch_size: 1,
            spec_draft_width: 0,
            spec_draft_tokens: Vec::new(),
            repeating: false,
            max_context: None,
            memory_stats: MemoryStats::default(),
            cursor: 0,
            counters: Arc::new(MockCounters::default()),
        }
    }

    /// Clone a handle to this mock's shared [`MockCounters`] before moving it into a [`crate::GenerationDriver`].
    pub fn counters(&self) -> Arc<MockCounters> {
        Arc::clone(&self.counters)
    }

    /// Configure multi-token greedy batch width (e.g. `3` to simulate Metal `M=3` MTP decode steps).
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// Supply explicit full-vocab FP32 logit vectors emitted when [`StepMode::Logits`] is requested.
    pub fn with_scripted_logits(mut self, scripted_logits: Vec<Vec<f32>>) -> Self {
        self.scripted_logits = scripted_logits;
        self
    }

    /// Enable multi-token speculative rejection sampling (`k = draft_width` argmax point-mass drafts
    /// per decode step) on `temperature > 1e-6` requests.
    pub fn with_spec_sampling_width(mut self, draft_width: usize) -> Self {
        self.spec_draft_width = draft_width;
        self
    }

    /// Enable multi-token speculative rejection sampling with explicit point-mass `draft_tokens`
    /// (indexed cyclically by sequence cursor; empty falls back to argmax of each target row).
    pub fn with_spec_sampling_drafts(mut self, draft_width: usize, draft_tokens: Vec<u32>) -> Self {
        self.spec_draft_width = draft_width;
        self.spec_draft_tokens = draft_tokens;
        self
    }

    /// Loop over `scripted_tokens` indefinitely (useful for fixed-length throughput benchmarks).
    pub fn with_repeating(mut self, repeating: bool) -> Self {
        self.repeating = repeating;
        self
    }

    /// Enforce a maximum context length on `prefill_step` and `decode_step` calls.
    pub fn with_max_context(mut self, max_context: usize) -> Self {
        self.max_context = Some(max_context);
        self
    }

    /// Override reported [`MemoryStats`].
    pub fn with_memory_stats(mut self, stats: MemoryStats) -> Self {
        self.memory_stats = stats;
        self
    }

    /// Number of [`StepDevice::reset`] calls observed.
    pub fn reset_count(&self) -> u64 {
        self.counters.reset_count()
    }

    /// Number of [`StepDevice::prefill_step`] calls observed.
    pub fn prefill_count(&self) -> u64 {
        self.counters.prefill_count()
    }

    /// Number of [`StepDevice::decode_step`] calls observed.
    pub fn decode_count(&self) -> u64 {
        self.counters.decode_count()
    }

    /// Number of steps executed on [`StepMode::Greedy`].
    pub fn greedy_step_count(&self) -> u64 {
        self.counters.greedy_step_count()
    }

    /// Number of steps executed on [`StepMode::Logits`].
    pub fn logits_step_count(&self) -> u64 {
        self.counters.logits_step_count()
    }

    /// Number of decode steps executed via [`StepDevice::decode_spec_sampled_step`].
    pub fn spec_sampled_step_count(&self) -> u64 {
        self.counters.spec_sampled_step_count()
    }

    fn emit_step(&mut self, is_prefill: bool, mode: StepMode) -> Result<StepOutput> {
        if is_prefill {
            self.cursor = 0;
        }

        match mode {
            StepMode::Greedy => {
                self.counters
                    .greedy_step_count
                    .fetch_add(1, Ordering::Relaxed);
                if self.scripted_tokens.is_empty() {
                    return Ok(StepOutput::Tokens(Vec::new()));
                }
                let mut width = if is_prefill { 1 } else { self.batch_size };
                if !is_prefill {
                    if let Some(limit) = self.max_context {
                        let cur_pos = self.counters.device_pos.load(Ordering::Relaxed) as usize;
                        width = width.min(limit.saturating_sub(cur_pos)).max(1);
                    }
                }
                let mut out = Vec::with_capacity(width);
                for _ in 0..width {
                    if self.cursor >= self.scripted_tokens.len() {
                        if self.repeating {
                            self.cursor = 0;
                        } else {
                            break;
                        }
                    }
                    out.push(self.scripted_tokens[self.cursor]);
                    self.cursor += 1;
                }
                Ok(StepOutput::Tokens(out))
            }
            StepMode::Logits => {
                self.counters
                    .logits_step_count
                    .fetch_add(1, Ordering::Relaxed);
                let vocab = self.vocab_size();
                if !self.scripted_logits.is_empty() {
                    if self.cursor >= self.scripted_logits.len() {
                        if self.repeating {
                            self.cursor = 0;
                        } else {
                            return Ok(StepOutput::Tokens(Vec::new()));
                        }
                    }
                    let logits = self.scripted_logits[self.cursor].clone();
                    self.cursor += 1;
                    return Ok(StepOutput::Logits(logits));
                }
                if self.scripted_tokens.is_empty() {
                    return Ok(StepOutput::Tokens(Vec::new()));
                }
                if self.cursor >= self.scripted_tokens.len() {
                    if self.repeating {
                        self.cursor = 0;
                    } else {
                        return Ok(StepOutput::Tokens(Vec::new()));
                    }
                }
                let tok = self.scripted_tokens[self.cursor] as usize;
                self.cursor += 1;
                let mut logits = vec![-100.0f32; vocab];
                if tok < vocab {
                    logits[tok] = 100.0;
                }
                Ok(StepOutput::Logits(logits))
            }
        }
    }
}

impl StepDevice for MockStepDevice {
    fn backend_id(&self) -> &str {
        "mock"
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
        self.max_context
    }

    fn reset(&mut self) -> Result<()> {
        self.counters.reset_count.fetch_add(1, Ordering::Relaxed);
        self.counters.device_pos.store(0, Ordering::Relaxed);
        self.cursor = 0;
        Ok(())
    }

    fn memory_stats(&self) -> Result<MemoryStats> {
        Ok(self.memory_stats.clone())
    }

    fn prefill_step(&mut self, prompt_ids: &[u32], mode: StepMode) -> Result<StepOutput> {
        crate::types::validate_prompt_ids(prompt_ids, self.config.vocab)?;
        if let Some(limit) = self.max_context {
            if prompt_ids.len() > limit {
                return Err(RuntimeError::ContextLengthExceeded {
                    prompt_tokens: prompt_ids.len(),
                    max_context: limit,
                });
            }
        }
        self.counters.prefill_count.fetch_add(1, Ordering::Relaxed);
        self.counters
            .device_pos
            .store(prompt_ids.len() as u64, Ordering::Relaxed);
        self.emit_step(true, mode)
    }

    fn decode_step(&mut self, last_token: u32, mode: StepMode) -> Result<StepOutput> {
        let vocab_size = self.config.vocab;
        if (last_token as usize) >= vocab_size {
            return Err(RuntimeError::InvalidInput(format!(
                "decode_step last_token={last_token} >= vocab_size {vocab_size}"
            )));
        }
        if let Some(limit) = self.max_context {
            let cur_pos = self.counters.device_pos.load(Ordering::Relaxed) as usize;
            if cur_pos >= limit {
                return Err(RuntimeError::ContextLengthExceeded {
                    prompt_tokens: cur_pos.saturating_add(1),
                    max_context: limit,
                });
            }
        }
        self.counters.decode_count.fetch_add(1, Ordering::Relaxed);
        let out = self.emit_step(false, mode)?;
        let adv = match &out {
            StepOutput::Tokens(t) => t.len() as u64,
            StepOutput::Logits(_) => 1,
        };
        self.counters.device_pos.fetch_add(adv, Ordering::Relaxed);
        Ok(out)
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
        let vocab_size = self.config.vocab;
        if (last_token as usize) >= vocab_size {
            return Err(RuntimeError::InvalidInput(format!(
                "decode_spec_sampled_step last_token={last_token} >= vocab_size {vocab_size}"
            )));
        }
        if self.spec_draft_width == 0 || self.scripted_logits.is_empty() || max_emit <= 1 {
            return Ok(None);
        }
        let ctx_cap = if let Some(limit) = self.max_context {
            let cur_pos = self.counters.device_pos.load(Ordering::Relaxed) as usize;
            if cur_pos >= limit {
                return Err(RuntimeError::ContextLengthExceeded {
                    prompt_tokens: cur_pos.saturating_add(1),
                    max_context: limit,
                });
            }
            let rem = limit - cur_pos;
            if rem <= 1 {
                return Ok(None);
            }
            rem
        } else {
            usize::MAX
        };
        let n_rows = self.scripted_logits.len();
        if !self.repeating && self.cursor >= n_rows {
            return Ok(Some(Vec::new()));
        }
        // Bound speculative mock batch width so `width = usize::MAX` & `max_emit = usize::MAX`
        // can never overflow or OOM `flat_logits` allocation.
        const MAX_MOCK_SPEC_M: usize = 64;
        let max_m = self
            .spec_draft_width
            .saturating_add(1)
            .min(max_emit)
            .min(ctx_cap)
            .min(MAX_MOCK_SPEC_M);
        let m = if self.repeating {
            max_m
        } else {
            let avail = n_rows - self.cursor;
            if avail < 2 {
                return Ok(None);
            }
            max_m.min(avail)
        };
        let vocab = self.vocab_size();
        let mut flat_logits = Vec::with_capacity(m * vocab);
        let mut drafts = Vec::with_capacity(m - 1);
        for j in 0..m {
            let pos_idx = self.cursor + j;
            let row = &self.scripted_logits[pos_idx % n_rows];
            if row.len() != vocab {
                return Err(RuntimeError::Runtime(format!(
                    "MockStepDevice scripted logits len {} != vocab_size {vocab}",
                    row.len()
                )));
            }
            flat_logits.extend_from_slice(row);
            if j + 1 < m {
                let d = if !self.spec_draft_tokens.is_empty() {
                    self.spec_draft_tokens[pos_idx % self.spec_draft_tokens.len()]
                } else {
                    argmax_logits(row)?
                };
                drafts.push(d);
            }
        }

        let mut outcome = speculative_rejection_sample_point_mass(
            &drafts,
            &flat_logits,
            vocab,
            temperature,
            top_p,
            rng,
        )?;
        if let Some(stop_idx) = outcome.tokens.iter().position(|t| stop_ids.contains(t)) {
            outcome.tokens.truncate(stop_idx + 1);
        }
        let committed = outcome.tokens.len();
        self.cursor = if self.repeating {
            (self.cursor + committed) % n_rows
        } else {
            (self.cursor + committed).min(n_rows)
        };
        self.counters
            .device_pos
            .fetch_add(committed as u64, Ordering::Relaxed);
        self.counters.decode_count.fetch_add(1, Ordering::Relaxed);
        self.counters
            .spec_sampled_step_count
            .fetch_add(1, Ordering::Relaxed);
        Ok(Some(outcome.tokens))
    }
}

fn parse_u32_csv(raw: &str) -> Result<Vec<u32>> {
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    raw.split(',')
        .map(|tok| {
            tok.trim()
                .parse::<u32>()
                .map_err(|_| RuntimeError::InvalidInput(format!("invalid u32 token id '{tok}'")))
        })
        .collect()
}

/// Built-in [`BackendFactory`] for deterministic 0-GPU [`MockStepDevice`].
struct MockBackendFactory;

impl BackendFactory for MockBackendFactory {
    fn id(&self) -> &'static str {
        "mock"
    }

    fn priority(&self) -> u8 {
        10
    }

    fn is_available(&self) -> bool {
        true
    }

    fn auto_selectable(&self) -> bool {
        false
    }

    fn open(&self, spec: &BackendLoadSpec) -> Result<Box<dyn StepDevice>> {
        spec.reject_unknown_extra(
            "mock",
            &["default_stop_ids", "scripted_tokens", "repeating"],
        )?;
        let served_name = spec.effective_model_name("erallm-mock");
        let default_stop_ids = match spec.extra.get("default_stop_ids") {
            Some(csv) => parse_u32_csv(csv)?,
            None => vec![248_046, 248_044],
        };
        let scripted_tokens = match spec.extra.get("scripted_tokens") {
            Some(csv) => parse_u32_csv(csv)?,
            None => vec![72, 105, 248_046],
        };
        let repeating = spec
            .extra
            .get("repeating")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let mut dev = MockStepDevice::new(
            served_name,
            ModelConfig::qwen4_35b(),
            default_stop_ids,
            scripted_tokens,
        )
        .with_repeating(repeating);
        if spec.max_seq_explicit && spec.max_seq > 0 {
            dev = dev.with_max_context(spec.max_seq as usize);
        }
        Ok(Box::new(dev))
    }

    fn diagnose(&self) -> BackendDiagnostics {
        let mut diag = BackendDiagnostics::default();
        diag.details
            .insert("mode".into(), "0-gpu-deterministic".into());
        diag
    }
}

/// Construct a pluggable [`BackendFactory`] for the deterministic 0-GPU mock adapter.
pub fn factory() -> Box<dyn BackendFactory> {
    Box::new(MockBackendFactory)
}
