//! Deep generation driver consolidating validation, exclusive session locking, stopping, timing,
//! sampling, and metrics above the narrow [`StepDevice`] hardware seam.

use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use crate::backend::{MetricsSink, NoopMetricsSink, StepDevice, StepMode, StepOutput};
use crate::config::ModelConfig;
use crate::error::{Result, RuntimeError};
use crate::sampler::{
    apply_logit_filters_in_place, apply_penalties_in_place, compute_token_logprob, sample_logits,
    PenaltyTracker, PrecomputedLogprobStats, SplitMix64,
};
use crate::types::{
    FinishReason, GenerateOutcome, GenerateRequest, LogitMask, MemoryStats, SamplingParams,
    TokenEvent, TokenLogprob,
};

/// Upper bound for upfront token-output vector allocation so huge `max_tokens` requests cannot OOM.
const MAX_PREALLOC_TOKENS: usize = 4096;
/// Poll quantum while waiting on the session condvar so cancelled queued waiters exit promptly.
const LEASE_CANCEL_POLL: Duration = Duration::from_millis(10);

struct SessionState {
    device: Option<Box<dyn StepDevice>>,
    owner: Option<ThreadId>,
}

struct SessionLease<'a> {
    driver: &'a GenerationDriver,
    device: Option<Box<dyn StepDevice>>,
}

impl SessionLease<'_> {
    fn device(&self) -> &dyn StepDevice {
        self.device
            .as_deref()
            .expect("SessionLease holds device until drop")
    }

    fn device_mut(&mut self) -> &mut dyn StepDevice {
        self.device
            .as_deref_mut()
            .expect("SessionLease holds device until drop")
    }
}

impl Drop for SessionLease<'_> {
    fn drop(&mut self) {
        if let Some(dev) = self.device.take() {
            if let Ok(mut st) = self.driver.session.lock() {
                st.device = Some(dev);
                st.owner = None;
                self.driver.session_cv.notify_one();
            }
        }
    }
}

/// Deep generation orchestrator consumed by `erallm-server` and `erallm`.
///
/// Wraps any [`StepDevice`] adapter behind ONE exclusive cancellation-aware session lease and an
/// optional [`MetricsSink`], owning all cross-platform request invariants:
/// - Input & vocabulary validation (`req.validate(vocab_size)`) before waiting on the lease
/// - Exclusive session serialization spanning `reset -> prefill_step -> decode_step loop -> finish`
/// - Reentrancy protection: `memory_stats()` never deadlocks when called from a token callback or
///   metrics sink (returns cached telemetry or a busy error), and reentrant mutating calls fail fast
/// - Cancellation-aware lease acquisition, post-`reset()` recheck, and inter-step cancellation
/// - `max_tokens == 0` handling and bounded upfront output preallocation
/// - Authoritative `effective_stops` resolution (`ignore_eos` -> `req.stop_ids` -> device defaults)
/// - Exact separate `prefill_secs` and `decode_secs` measurements
/// - Dual-lane dispatch (`StepMode::Greedy` fast lane including multi-token MTP batches vs
///   `StepMode::Logits` unified deterministic Rust sampling for `temperature`/`top_p`/`rng_seed`)
/// - Streaming cancellation, `FinishReason` classification, and `MetricsSink` emission
pub struct GenerationDriver {
    backend_id: String,
    served_name: String,
    config: ModelConfig,
    default_stop_ids: Vec<u32>,
    vocab_size: usize,
    max_context: Option<usize>,
    session: Mutex<SessionState>,
    session_cv: Condvar,
    cached_memory_stats: RwLock<Option<MemoryStats>>,
    metrics: Arc<dyn MetricsSink>,
}

impl GenerationDriver {
    /// Construct a [`GenerationDriver`] owning a boxed [`StepDevice`] with a no-op metrics sink.
    pub fn new(device: Box<dyn StepDevice>) -> Self {
        let backend_id = device.backend_id().to_string();
        let served_name = device.served_name().to_string();
        let config = device.model_config().clone();
        let default_stop_ids = device.default_stop_ids().to_vec();
        let vocab_size = device.vocab_size();
        let max_context = device.max_context();
        let initial_stats = device.memory_stats().ok();
        Self {
            backend_id,
            served_name,
            config,
            default_stop_ids,
            vocab_size,
            max_context,
            session: Mutex::new(SessionState {
                device: Some(device),
                owner: None,
            }),
            session_cv: Condvar::new(),
            cached_memory_stats: RwLock::new(initial_stats),
            metrics: Arc::new(NoopMetricsSink),
        }
    }

    /// Attach a custom [`MetricsSink`] observer.
    pub fn with_metrics(mut self, metrics: Arc<dyn MetricsSink>) -> Self {
        self.metrics = metrics;
        self
    }

    fn acquire_device_cancellable(
        &self,
        is_cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<Option<SessionLease<'_>>> {
        let me = std::thread::current().id();
        loop {
            // Evaluate caller predicate strictly OUTSIDE `self.session` mutex so a callback that
            // queries `driver.memory_stats()` can never self-deadlock.
            if is_cancelled() {
                return Ok(None);
            }
            let mut st = self
                .session
                .lock()
                .map_err(|_| RuntimeError::Runtime("generation session mutex poisoned".into()))?;
            if st.owner == Some(me) {
                return Err(RuntimeError::Runtime(
                    "reentrant call into GenerationDriver while session lease is held on current thread"
                        .into(),
                ));
            }
            if let Some(dev) = st.device.take() {
                st.owner = Some(me);
                return Ok(Some(SessionLease {
                    driver: self,
                    device: Some(dev),
                }));
            }
            let _ = self
                .session_cv
                .wait_timeout(st, LEASE_CANCEL_POLL)
                .map_err(|_| RuntimeError::Runtime("generation session mutex poisoned".into()))?;
        }
    }

    fn store_cached_memory_stats(&self, stats: &MemoryStats) {
        if let Ok(mut slot) = self.cached_memory_stats.write() {
            *slot = Some(stats.clone());
        }
    }

    fn load_cached_memory_stats(&self) -> Option<MemoryStats> {
        self.cached_memory_stats
            .read()
            .ok()
            .and_then(|slot| slot.clone())
    }

    fn refresh_cached_memory_stats(&self, dev: &dyn StepDevice) {
        if let Ok(stats) = dev.memory_stats() {
            self.store_cached_memory_stats(&stats);
        }
    }

    /// Active backend identifier (`"metal"`, `"cuda"`, `"mock"`, ...).
    pub fn backend_id(&self) -> &str {
        &self.backend_id
    }

    /// Logical model identifier served over `/v1/models` and completions.
    pub fn served_name(&self) -> &str {
        &self.served_name
    }

    /// Validated model architecture configuration.
    pub fn model_config(&self) -> &ModelConfig {
        &self.config
    }

    /// Default EOS/stop token IDs reported by the adapter.
    pub fn default_stop_ids(&self) -> &[u32] {
        &self.default_stop_ids
    }

    /// Model vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Active context capacity in tokens reported by the underlying [`StepDevice`].
    pub fn max_context(&self) -> Option<usize> {
        self.max_context
    }

    /// Check whether `prompt_tokens` fits within this driver's active context capacity
    /// before allocating a full prompt buffer or acquiring the session lease.
    pub fn check_prompt_capacity(&self, prompt_tokens: usize) -> Result<()> {
        if let Some(max_context) = self.max_context {
            if prompt_tokens > max_context {
                return Err(RuntimeError::ContextLengthExceeded {
                    prompt_tokens,
                    max_context,
                });
            }
        }
        Ok(())
    }

    /// Reset mutable KV/GDN/PLE recurrent sequence state on the underlying device.
    pub fn reset(&self) -> Result<()> {
        let Some(mut lease) = self.acquire_device_cancellable(&|| false)? else {
            return Err(RuntimeError::Runtime("reset cancelled".into()));
        };
        lease.device_mut().reset()?;
        self.refresh_cached_memory_stats(lease.device());
        Ok(())
    }

    /// Query current device and host memory telemetry.
    ///
    /// Never blocks on an active generation session: if the exclusive device lease is currently
    /// held (for example by a token callback or [`MetricsSink`] on the same thread), returns the
    /// latest cached telemetry snapshot or a busy error instead of deadlocking.
    pub fn memory_stats(&self) -> Result<MemoryStats> {
        let st = self
            .session
            .lock()
            .map_err(|_| RuntimeError::Runtime("generation session mutex poisoned".into()))?;
        if let Some(dev) = st.device.as_deref() {
            let stats = dev.memory_stats()?;
            self.store_cached_memory_stats(&stats);
            return Ok(stats);
        }
        drop(st);
        self.load_cached_memory_stats().ok_or_else(|| {
            RuntimeError::Runtime(
                "device busy: memory_stats unavailable while generation session is active".into(),
            )
        })
    }

    /// Prefill `req.prompt_ids` and stream generated tokens through `on_event`.
    /// Returning `false` from `on_event` cancels generation immediately.
    ///
    /// Holds the exclusive session lock across `reset -> prefill_step -> decode_step*` so
    /// concurrent HTTP requests never corrupt shared device KV/GDN/PLE state.
    pub fn generate_stream(
        &self,
        req: &GenerateRequest,
        on_event: &mut (dyn FnMut(TokenEvent) -> bool + Send),
    ) -> Result<GenerateOutcome> {
        self.generate_stream_with_cancel(req, &|| false, on_event)
    }

    /// Same as [`Self::generate_stream`], with an external cancellation predicate checked before
    /// and during lease acquisition, immediately after `reset()` (before `prefill_step`), and
    /// between every decode step.
    pub fn generate_stream_with_cancel(
        &self,
        req: &GenerateRequest,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        on_event: &mut (dyn FnMut(TokenEvent) -> bool + Send),
    ) -> Result<GenerateOutcome> {
        let vocab_size = self.vocab_size();
        req.validate(vocab_size)?;
        self.check_prompt_capacity(req.prompt_ids.len())?;

        if is_cancelled() {
            return Ok(cancelled_outcome(req.prompt_ids.len()));
        }
        if req.sampling.max_tokens == 0 {
            let outcome = GenerateOutcome {
                generated_ids: Vec::new(),
                finish_reason: FinishReason::Length,
                prompt_tokens: req.prompt_ids.len(),
                completion_tokens: 0,
                prefill_secs: 0.0,
                decode_secs: 0.0,
            };
            self.metrics.on_complete(&outcome);
            return Ok(outcome);
        }

        let Some(mut lease) = self.acquire_device_cancellable(is_cancelled)? else {
            let outcome = cancelled_outcome(req.prompt_ids.len());
            self.metrics.on_complete(&outcome);
            return Ok(outcome);
        };
        lease.device_mut().reset()?;
        if is_cancelled() {
            self.refresh_cached_memory_stats(lease.device());
            drop(lease);
            let outcome = cancelled_outcome(req.prompt_ids.len());
            self.metrics.on_complete(&outcome);
            return Ok(outcome);
        }

        let effective_stops: &[u32] = if req.sampling.ignore_eos {
            &[]
        } else if !req.sampling.stop_ids.is_empty() {
            &req.sampling.stop_ids
        } else {
            &self.default_stop_ids
        };

        let mode = if req.sampling.requires_logits_lane() || req.has_logit_mask() {
            StepMode::Logits
        } else {
            StepMode::Greedy
        };
        let mut rng = SplitMix64::from_seed(req.sampling.rng_seed);
        let mut penalties = PenaltyTracker::new(&req.prompt_ids, req.sampling.has_penalties());
        if let Some(mask_mu) = &req.logit_mask {
            let mut guard = mask_mu
                .lock()
                .map_err(|_| RuntimeError::Runtime("logit mask mutex poisoned".into()))?;
            guard.reset();
        }

        let t_pre = Instant::now();
        let first_out = lease.device_mut().prefill_step(&req.prompt_ids, mode)?;
        let prefill_secs = t_pre.elapsed().as_secs_f64();
        self.refresh_cached_memory_stats(lease.device());
        self.metrics.on_prefill(req.prompt_ids.len(), prefill_secs);

        let mut generated = Vec::with_capacity(req.sampling.max_tokens.min(MAX_PREALLOC_TOKENS));
        let t_dec = Instant::now();
        let mut ctx = DecodeCtx {
            mode,
            sampling: &req.sampling,
            effective_stops,
            vocab_size,
            rng: &mut rng,
            penalties: &mut penalties,
            logit_mask: req.logit_mask.as_deref(),
        };
        let first_batch = resolve_step_tokens(first_out, &mut ctx)?;
        let finish_reason = self.run_decode_loop(
            lease.device_mut(),
            first_batch,
            &mut ctx,
            is_cancelled,
            on_event,
            &mut generated,
        )?;

        self.refresh_cached_memory_stats(lease.device());
        drop(lease);
        let decode_secs = t_dec.elapsed().as_secs_f64();
        let outcome = GenerateOutcome {
            completion_tokens: generated.len(),
            generated_ids: generated,
            finish_reason,
            prompt_tokens: req.prompt_ids.len(),
            prefill_secs,
            decode_secs,
        };
        self.metrics.on_complete(&outcome);
        Ok(outcome)
    }

    fn run_decode_loop(
        &self,
        dev: &mut dyn StepDevice,
        mut batch: Vec<ResolvedToken>,
        ctx: &mut DecodeCtx<'_>,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        on_event: &mut (dyn FnMut(TokenEvent) -> bool + Send),
        generated: &mut Vec<u32>,
    ) -> Result<FinishReason> {
        loop {
            if is_cancelled() {
                return Ok(FinishReason::Cancelled);
            }
            if batch.is_empty() {
                ensure_strict_mask_complete(ctx.logit_mask)?;
                return Ok(FinishReason::Stop);
            }
            for item in batch {
                if is_cancelled() {
                    return Ok(FinishReason::Cancelled);
                }
                if ctx.effective_stops.contains(&item.id) {
                    ensure_strict_mask_complete(ctx.logit_mask)?;
                    return Ok(FinishReason::Stop);
                }
                let step = generated.len();
                generated.push(item.id);
                ctx.penalties.record_generated(item.id);
                if let Some(mask_mu) = ctx.logit_mask {
                    let mut guard = mask_mu
                        .lock()
                        .map_err(|_| RuntimeError::Runtime("logit mask mutex poisoned".into()))?;
                    guard.accept_token(item.id);
                }
                let ev = TokenEvent {
                    token_id: item.id,
                    step,
                    is_eos: false,
                    logprob: item.logprob,
                };
                self.metrics.on_token(&ev);
                if !on_event(ev) {
                    return Ok(FinishReason::Cancelled);
                }
                if generated.len() >= ctx.sampling.max_tokens {
                    return Ok(FinishReason::Length);
                }
            }
            if is_cancelled() {
                return Ok(FinishReason::Cancelled);
            }
            let Some(&last_tok) = generated.last() else {
                ensure_strict_mask_complete(ctx.logit_mask)?;
                return Ok(FinishReason::Stop);
            };
            let remaining = ctx.sampling.max_tokens.saturating_sub(generated.len());
            batch = next_decode_batch(dev, last_tok, remaining, ctx)?;
        }
    }
}

struct ResolvedToken {
    id: u32,
    logprob: Option<Box<TokenLogprob>>,
}

struct DecodeCtx<'a> {
    mode: StepMode,
    sampling: &'a SamplingParams,
    effective_stops: &'a [u32],
    vocab_size: usize,
    rng: &'a mut SplitMix64,
    penalties: &'a mut PenaltyTracker,
    logit_mask: Option<&'a Mutex<dyn LogitMask>>,
}

fn cancelled_outcome(prompt_tokens: usize) -> GenerateOutcome {
    GenerateOutcome {
        generated_ids: Vec::new(),
        finish_reason: FinishReason::Cancelled,
        prompt_tokens,
        completion_tokens: 0,
        prefill_secs: 0.0,
        decode_secs: 0.0,
    }
}

fn validate_token_batch(toks: &[u32], vocab_size: usize) -> Result<()> {
    for &tok in toks {
        if (tok as usize) >= vocab_size {
            return Err(RuntimeError::Runtime(format!(
                "StepDevice produced out-of-range token {tok} >= vocab_size {vocab_size}"
            )));
        }
    }
    Ok(())
}

fn ensure_strict_mask_complete(mask_mu: Option<&Mutex<dyn LogitMask>>) -> Result<()> {
    let Some(mu) = mask_mu else {
        return Ok(());
    };
    let guard = mu
        .lock()
        .map_err(|_| RuntimeError::Runtime("logit mask mutex poisoned".into()))?;
    if !guard.allow_empty_fallback() && !guard.is_complete() {
        return Err(RuntimeError::Runtime(
            "generation stopped before strict logit mask reached a complete state".into(),
        ));
    }
    Ok(())
}

fn apply_logit_mask_safe(logits: &mut [f32], mask_mu: &Mutex<dyn LogitMask>) -> Result<()> {
    let mut guard = mask_mu
        .lock()
        .map_err(|_| RuntimeError::Runtime("logit mask mutex poisoned".into()))?;
    let allow_fallback = guard.allow_empty_fallback();
    let fallback = if allow_fallback {
        let mut best: Option<(usize, f32)> = None;
        for (idx, &val) in logits.iter().enumerate() {
            if val.is_finite() && best.is_none_or(|(_, b)| val > b) {
                best = Some((idx, val));
            }
        }
        best
    } else {
        None
    };
    guard.mask_logits(logits);
    drop(guard);
    if !logits.iter().any(|x| x.is_finite()) {
        if allow_fallback {
            if let Some((best_idx, best_val)) = fallback {
                logits[best_idx] = best_val;
            }
        } else {
            return Err(RuntimeError::Runtime(
                "strict logit mask left zero finite logits".into(),
            ));
        }
    }
    Ok(())
}

fn next_decode_batch(
    dev: &mut dyn StepDevice,
    last_tok: u32,
    remaining: usize,
    ctx: &mut DecodeCtx<'_>,
) -> Result<Vec<ResolvedToken>> {
    // Hard-bypass speculative rejection sampling whenever penalties, logprobs, or a logit mask
    // are active because `decode_spec_sampled_step` cannot update intra-batch counts or masks.
    if ctx.mode == StepMode::Logits
        && remaining > 1
        && !ctx.sampling.has_penalties()
        && !ctx.sampling.has_logit_filters()
        && !ctx.sampling.logprobs
        && ctx.logit_mask.is_none()
    {
        if let Some(toks) = dev.decode_spec_sampled_step(
            last_tok,
            ctx.sampling.temperature,
            ctx.sampling.top_p,
            remaining,
            ctx.effective_stops,
            ctx.rng,
        )? {
            validate_token_batch(&toks, ctx.vocab_size)?;
            return Ok(toks
                .into_iter()
                .map(|id| ResolvedToken { id, logprob: None })
                .collect());
        }
    }
    let next_out = dev.decode_step(last_tok, ctx.mode)?;
    resolve_step_tokens(next_out, ctx)
}

fn resolve_step_tokens(output: StepOutput, ctx: &mut DecodeCtx<'_>) -> Result<Vec<ResolvedToken>> {
    match output {
        StepOutput::Tokens(toks) => {
            if toks.is_empty() {
                return Ok(Vec::new());
            }
            if ctx.mode == StepMode::Logits {
                return Err(RuntimeError::Runtime(
                    "StepDevice returned token IDs when StepMode::Logits was requested".into(),
                ));
            }
            validate_token_batch(&toks, ctx.vocab_size)?;
            Ok(toks
                .into_iter()
                .map(|id| ResolvedToken { id, logprob: None })
                .collect())
        }
        StepOutput::Logits(mut logits) => {
            if ctx.mode == StepMode::Greedy {
                return Err(RuntimeError::Runtime(
                    "StepDevice returned logits when StepMode::Greedy was requested".into(),
                ));
            }
            if logits.len() != ctx.vocab_size {
                return Err(RuntimeError::Runtime(format!(
                    "StepDevice logits len {} != vocab_size {}",
                    logits.len(),
                    ctx.vocab_size
                )));
            }
            apply_penalties_in_place(&mut logits, ctx.penalties, ctx.sampling);
            if let Some(mask_mu) = ctx.logit_mask {
                apply_logit_mask_safe(&mut logits, mask_mu)?;
            }
            let pre_filter_logprob = (ctx.sampling.logprobs && ctx.sampling.has_logit_filters())
                .then(|| PrecomputedLogprobStats::compute(&logits, ctx.sampling.top_logprobs));
            apply_logit_filters_in_place(&mut logits, ctx.sampling);
            let tok = sample_logits(
                &logits,
                ctx.sampling.temperature,
                ctx.sampling.top_p,
                ctx.rng,
            )?;
            if (tok as usize) >= ctx.vocab_size {
                return Err(RuntimeError::Runtime(format!(
                    "sampled out-of-range token {tok} >= vocab_size {}",
                    ctx.vocab_size
                )));
            }
            let logprob = if ctx.sampling.logprobs {
                let lp = match pre_filter_logprob {
                    Some(stats) => stats?.finish(tok, logits[tok as usize])?,
                    None => compute_token_logprob(&logits, tok, ctx.sampling.top_logprobs)?,
                };
                Some(Box::new(lp))
            } else {
                None
            };
            Ok(vec![ResolvedToken { id: tok, logprob }])
        }
    }
}
