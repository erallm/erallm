//! Native CUDA Layer-3 hardware adapter ([`CudaStepDevice`]) built over shared Layer-1
//! [`erallm_runtime::engine::SpecSessionEngine`] (`--features cuda`, ADR-0004).

use std::ffi::{c_char, c_void};
use std::ptr::NonNull;
use std::sync::Arc;

use erallm_assets::{PleHostEngine, PleSequenceHasher};
use erallm_runtime::engine::{
    ContentionTracker, DeviceHealthState, HardwareCapabilities, HybridPrefixCache,
    SnapshotSizeEstimate, SpecController, SpecEnvConfig, SpecHardwareAdapter, SpecSessionEngine,
    SpecStepOutcome, StampedPrefixSnapshot, CUDA_SPEC_ENV_NAMES,
};
use erallm_runtime::{
    resolve_speculative, BackendLoadSpec, MemoryStats, ModelConfig, MtpAvailability, Result,
    RuntimeError, SplitMix64, StepDevice, StepMode, StepOutput,
};

use crate::bundle::CheckpointBundle;

use crate::ffi::{
    decode_c_err_buf, erallm_cuda_decode_step, erallm_cuda_decode_step_logits,
    erallm_cuda_engine_create_v5, erallm_cuda_engine_destroy, erallm_cuda_engine_reset,
    erallm_cuda_has_mtp, erallm_cuda_memory_stats, erallm_cuda_mtp_draft_initial,
    erallm_cuda_mtp_max_drafts, erallm_cuda_prefill, erallm_cuda_prefill_logits,
    erallm_cuda_prefix_snapshot_bytes, erallm_cuda_prefix_snapshot_create,
    erallm_cuda_prefix_snapshot_restore, erallm_cuda_spec_commit_and_draft,
    erallm_cuda_verify_step, erallm_cuda_verify_step_logits, erallm_cuda_vocab_size,
    ErallmCudaEngine, ErallmCudaMemStats,
};
use crate::spec_runtime::{
    build_cuda_session_parts, check_cuda_decode_ready, check_cuda_prefill_capacity,
    clamp_draft_count, contention_for_device, estimate_cuda_prefix_snapshot_bytes,
    has_mtp_from_native, mtp_max_drafts_from_native, vocab_size_from_native, CachedPrefixEntry,
    CUDA_MTP_MAX_DRAFTS_CAP,
};
use crate::{build_cuda_model_config, probit, HostCallbackState, OwnedBundleViewBuffers};

const ERR_BUF_CAP: usize = 1024;

struct RawEngineHandle(NonNull<ErallmCudaEngine>, Arc<ContentionTracker>);

// SAFETY: Native CUDA engine access is strictly serialized via `&mut self` under
// `GenerationDriver`'s exclusive session mutex.
unsafe impl Send for RawEngineHandle {}

impl Drop for RawEngineHandle {
    fn drop(&mut self) {
        self.1.bump();
        let _cg = self.1.begin_op();
        // SAFETY: `self.0` was created by `erallm_cuda_engine_create_v5` and is destroyed once here.
        unsafe { erallm_cuda_engine_destroy(self.0.as_ptr()) };
    }
}

/// Heap-allocated [`HostCallbackState`] owned via `NonNull` rather than `Box` so moving
/// [`CudaHardwareAdapter`] into [`SpecSessionEngine`] never retags or invalidates the raw
/// `host_ctx` pointer stored in C++ `ErallmCudaEngine`.
struct OwnedHostState(NonNull<HostCallbackState>);

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<HostCallbackState>();
};

// SAFETY: `HostCallbackState: Send` (asserted above) and `OwnedHostState` owns the allocation
// exclusively; C++ callbacks only read `&HostCallbackState` while `engine` is live, and
// `CudaHardwareAdapter` drops `engine` strictly before `host_state`.
unsafe impl Send for OwnedHostState {}

impl OwnedHostState {
    fn new(state: HostCallbackState) -> Self {
        let ptr = Box::into_raw(Box::new(state));
        Self(NonNull::new(ptr).expect("Box::into_raw returns non-null"))
    }

    fn as_ctx_ptr(&self) -> *mut c_void {
        self.0.as_ptr().cast::<c_void>()
    }
}

impl std::ops::Deref for OwnedHostState {
    type Target = HostCallbackState;

    fn deref(&self) -> &Self::Target {
        // SAFETY: Allocation stays live and shared-readable until `Drop` (after `engine` drops).
        unsafe { self.0.as_ref() }
    }
}

impl Drop for OwnedHostState {
    fn drop(&mut self) {
        // SAFETY: Pointer came from `Box::into_raw` in `Self::new` and is reclaimed once here,
        // strictly after `RawEngineHandle::drop` destroys `ErallmCudaEngine`.
        unsafe {
            drop(Box::from_raw(self.0.as_ptr()));
        }
    }
}

struct CudaHardwareAdapter {
    served_name: String,
    config: ModelConfig,
    layer_is_linear: Vec<bool>,
    ple_dilation: usize,
    default_stop_ids: Vec<u32>,
    vocab_size: usize,
    has_mtp: bool,
    /// This engine's validated `ERALLM_CUDA_MTP_MAX_DRAFTS` (1..=4), read from the native handle
    /// (`erallm_cuda_mtp_max_drafts`), requested on every seed / commit draft call.
    mtp_max_drafts: usize,
    max_seq: usize,
    cur_pos: usize,
    native_dirty: bool,
    last_restored_tok0: Option<u32>,
    verify_logits_buf: Vec<f32>,
    probit_cfg: Option<probit::ProbitCfg>,
    // DROP-ORDER INVARIANT: `engine` MUST be declared before `host_state` so Rust drops
    // `RawEngineHandle` (`erallm_cuda_engine_destroy`) while `HostCallbackState` is still live.
    engine: RawEngineHandle,
    host_state: OwnedHostState,
}

impl CudaHardwareAdapter {
    fn commit_spec_hw(
        &mut self,
        cand: &[u32],
        emitted: &[u32],
        saved_ple: PleSequenceHasher,
        allow_next_drafts: bool,
    ) -> Result<SpecStepOutcome> {
        let accepted = emitted.len();
        // Stage accepted PLE hasher BEFORE native commit so no fallible work occurs after C++ commits.
        let mut next_ple = saved_ple.clone();
        for &tok in &cand[..accepted] {
            if let Err(err) = next_ple.step_token(tok) {
                let _ = self.host_state.restore_ple_hasher(saved_ple);
                return Err(err.into());
            }
        }
        let want_drafts = if allow_next_drafts && self.has_mtp {
            self.mtp_max_drafts
        } else {
            0
        };
        let mut drafts = [0u32; CUDA_MTP_MAX_DRAFTS_CAP];
        let mut probs = [0.0f32; CUDA_MTP_MAX_DRAFTS_CAP];
        let mut dlen: usize = 0;
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        // SAFETY: `accepted in 1..=cand.len()`; draft buffers hold `CUDA_MTP_MAX_DRAFTS_CAP >= want_drafts`.
        let rc = unsafe {
            erallm_cuda_spec_commit_and_draft(
                self.engine.0.as_ptr(),
                accepted,
                emitted.as_ptr(),
                want_drafts,
                drafts.as_mut_ptr(),
                probs.as_mut_ptr(),
                &mut dlen,
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        if rc != 0 {
            let _ = self.host_state.restore_ple_hasher(saved_ple);
            return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
        }
        self.host_state.restore_ple_hasher(next_ple)?;
        self.cur_pos += accepted;
        self.native_dirty = true;
        let n_dr = clamp_draft_count(dlen, want_drafts);
        Ok(SpecStepOutcome {
            emitted: emitted.to_vec(),
            drafts: drafts[..n_dr].to_vec(),
            probs: probs[..n_dr].to_vec(),
        })
    }
}

impl SpecHardwareAdapter for CudaHardwareAdapter {
    type PrefixPayload = CachedPrefixEntry;

    fn capabilities(&self) -> HardwareCapabilities {
        HardwareCapabilities {
            backend_id: "cuda",
            supports_unified_spec: true,
            supports_exact_logits_prefix_hit: false,
            reset_gate_on_prefill: false,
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

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn max_context(&self) -> Option<usize> {
        Some(self.max_seq)
    }

    fn reset_hw(&mut self, _health: &mut DeviceHealthState) -> Result<()> {
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        // SAFETY: `self.engine.0` is exclusively borrowed via `&mut self`.
        let rc = unsafe {
            erallm_cuda_engine_reset(self.engine.0.as_ptr(), err_buf.as_mut_ptr(), ERR_BUF_CAP)
        };
        if rc != 0 {
            return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
        }
        self.cur_pos = 0;
        self.native_dirty = false;
        self.last_restored_tok0 = None;
        Ok(())
    }

    fn check_prefill_capacity(&self, prompt_len: usize) -> Result<()> {
        check_cuda_prefill_capacity(prompt_len, self.max_seq)
    }

    fn validate_prefix_payload(&self, _snap: &StampedPrefixSnapshot<Self::PrefixPayload>) -> bool {
        true
    }

    fn restore_prefix_hw(
        &mut self,
        snap: &StampedPrefixSnapshot<Self::PrefixPayload>,
        _health: &mut DeviceHealthState,
    ) -> Result<()> {
        let mut cached_next_tok: u32 = 0;
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        // SAFETY: `self.engine.0` and `snap.payload.as_ptr()` are valid under `&mut self`.
        let rc = unsafe {
            erallm_cuda_prefix_snapshot_restore(
                self.engine.0.as_ptr(),
                snap.payload.as_ptr(),
                &mut cached_next_tok,
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        if rc != 0 {
            return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
        }
        self.host_state
            .restore_ple_hasher(snap.payload.ple_hasher.clone())?;
        self.cur_pos = snap.prefix_len;
        self.native_dirty = true;
        self.last_restored_tok0 = Some(cached_next_tok);
        Ok(())
    }

    fn finish_exact_prefix_hit_hw(
        &mut self,
        _prompt_ids: &[u32],
        cached_tok0: Option<u32>,
        mode: StepMode,
        _health: &mut DeviceHealthState,
    ) -> Result<(StepOutput, Option<u32>)> {
        debug_assert_eq!(mode, StepMode::Greedy);
        let tok0 = self
            .last_restored_tok0
            .take()
            .or(cached_tok0)
            .filter(|&t| (t as usize) < self.vocab_size)
            .ok_or_else(|| {
                RuntimeError::Runtime("CUDA exact prefix hit missing valid cached_next_tok".into())
            })?;
        Ok((StepOutput::Tokens(vec![tok0]), Some(tok0)))
    }

    fn prefill_hw(
        &mut self,
        prompt_ids: &[u32],
        start: usize,
        mode: StepMode,
        health: &mut DeviceHealthState,
    ) -> Result<(StepOutput, Option<u32>)> {
        if start == 0 && self.native_dirty {
            self.reset_hw(health)?;
        }
        self.last_restored_tok0 = None;
        let suffix = &prompt_ids[start..];
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        match mode {
            StepMode::Greedy => {
                let mut next_tok: u32 = 0;
                // SAFETY: `suffix` is non-empty and stack destinations are valid under `&mut self`.
                let rc = unsafe {
                    erallm_cuda_prefill(
                        self.engine.0.as_ptr(),
                        suffix.as_ptr(),
                        suffix.len(),
                        &mut next_tok,
                        err_buf.as_mut_ptr(),
                        ERR_BUF_CAP,
                    )
                };
                if rc != 0 {
                    return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
                }
                self.native_dirty = true;
                Ok((StepOutput::Tokens(vec![next_tok]), Some(next_tok)))
            }
            StepMode::Logits => {
                let mut logits = vec![0.0f32; self.vocab_size];
                // SAFETY: live slices and valid handle exclusively borrowed via `&mut self`.
                let rc = unsafe {
                    erallm_cuda_prefill_logits(
                        self.engine.0.as_ptr(),
                        suffix.as_ptr(),
                        suffix.len(),
                        logits.as_mut_ptr(),
                        logits.len(),
                        err_buf.as_mut_ptr(),
                        ERR_BUF_CAP,
                    )
                };
                if rc != 0 {
                    return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
                }
                self.native_dirty = true;
                Ok((StepOutput::Logits(logits), None))
            }
            _ => Err(RuntimeError::Config(format!(
                "unsupported step mode {mode:?}"
            ))),
        }
    }

    fn estimate_prefix_snapshot_bytes(&self, prefix_len: usize) -> SnapshotSizeEstimate {
        match estimate_cuda_prefix_snapshot_bytes(
            &self.config,
            &self.layer_is_linear,
            self.ple_dilation,
            self.has_mtp,
            prefix_len,
        ) {
            Some(bytes) => SnapshotSizeEstimate::Exact(bytes),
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
        let Some(next_tok) = greedy_tok0 else {
            return Ok(None);
        };
        let ple_snap = self.host_state.snapshot_ple_hasher()?;
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        // SAFETY: valid handle under `&mut self`.
        let raw = unsafe {
            erallm_cuda_prefix_snapshot_create(
                self.engine.0.as_ptr(),
                next_tok,
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        let Some(ptr) = NonNull::new(raw) else {
            let msg = decode_c_err_buf(&err_buf);
            crate::spec_runtime::classify_cuda_snapshot_null_err(&msg)?;
            return Ok(None);
        };
        // SAFETY: `ptr` is valid immediately after creation.
        let bytes = unsafe { erallm_cuda_prefix_snapshot_bytes(ptr.as_ptr()) };
        let entry = CachedPrefixEntry::new(ptr, ple_snap);
        if bytes > max_bytes {
            return Ok(None);
        }
        Ok(Some(StampedPrefixSnapshot::new(
            engine_id,
            prefix_len,
            bytes,
            Some(next_tok),
            entry,
        )))
    }

    fn after_prefill_hw(&mut self, prompt_ids: &[u32]) -> Result<()> {
        self.cur_pos = prompt_ids.len();
        self.native_dirty = true;
        Ok(())
    }

    fn check_decode_ready_hw(&self) -> Result<()> {
        check_cuda_decode_ready(self.cur_pos, self.max_seq)
    }

    fn max_spec_width_hw(&self) -> usize {
        self.max_seq.saturating_sub(self.cur_pos).clamp(1, 6)
    }

    fn seed_mtp_hw(
        &mut self,
        anchor: u32,
        want_drafts: bool,
        _health: &mut DeviceHealthState,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        if !want_drafts {
            return Ok(None);
        }
        let want = self.mtp_max_drafts;
        let mut drafts = [0u32; CUDA_MTP_MAX_DRAFTS_CAP];
        let mut probs = [0.0f32; CUDA_MTP_MAX_DRAFTS_CAP];
        let mut dlen: usize = 0;
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        // SAFETY: valid handle and writable stack buffers (`want <= CUDA_MTP_MAX_DRAFTS_CAP`) under `&mut self`.
        let rc = unsafe {
            erallm_cuda_mtp_draft_initial(
                self.engine.0.as_ptr(),
                anchor,
                want,
                drafts.as_mut_ptr(),
                probs.as_mut_ptr(),
                &mut dlen,
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        if rc != 0 {
            return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
        }
        let n = clamp_draft_count(dlen, want);
        Ok(Some((drafts[..n].to_vec(), probs[..n].to_vec())))
    }

    fn verify_greedy_hw(
        &mut self,
        cand: &[u32],
        _health: &mut DeviceHealthState,
    ) -> Result<SpecStepOutcome> {
        let m = cand.len();
        let saved_ple = self.host_state.snapshot_ple_hasher()?;
        let mut greedy = [0u32; 6];
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        // SAFETY: `cand` has length `m in 2..=6` and `greedy` has 6 writable slots.
        let rc = unsafe {
            erallm_cuda_verify_step(
                self.engine.0.as_ptr(),
                cand.as_ptr(),
                m,
                greedy.as_mut_ptr(),
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        if rc != 0 {
            let _ = self.host_state.restore_ple_hasher(saved_ple);
            return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
        }
        let accepted = SpecController::count_accepted(cand, &greedy[..m]);
        self.commit_spec_hw(cand, &greedy[..accepted], saved_ple, true)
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
        let m = cand.len();
        let total_logits = m.checked_mul(self.vocab_size).ok_or_else(|| {
            RuntimeError::Runtime("speculative verify logits buffer size overflow".into())
        })?;
        if self.verify_logits_buf.len() < total_logits {
            self.verify_logits_buf.resize(total_logits, 0.0f32);
        }
        let saved_ple = self.host_state.snapshot_ple_hasher()?;
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        // SAFETY: `cand` has length `m in 2..=6` and `verify_logits_buf[..total_logits]` is writable.
        let rc = unsafe {
            erallm_cuda_verify_step_logits(
                self.engine.0.as_ptr(),
                cand.as_ptr(),
                m,
                self.verify_logits_buf.as_mut_ptr(),
                total_logits,
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        if rc != 0 {
            let _ = self.host_state.restore_ple_hasher(saved_ple);
            return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
        }
        let (tokens, allow_next_drafts) = match sample(&self.verify_logits_buf[..total_logits]) {
            Ok(v) => v,
            Err(err) => {
                let _ = self.host_state.restore_ple_hasher(saved_ple);
                return Err(err);
            }
        };
        self.commit_spec_hw(cand, &tokens, saved_ple, allow_next_drafts)
    }

    fn decode_serial_greedy_hw(
        &mut self,
        last_token: u32,
        _keep_mtp_kv: bool,
        _health: &mut DeviceHealthState,
    ) -> Result<u32> {
        let mut next_tok: u32 = 0;
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        // SAFETY: valid handle and writable stack destinations under `&mut self`.
        let rc = unsafe {
            erallm_cuda_decode_step(
                self.engine.0.as_ptr(),
                last_token,
                &mut next_tok,
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        if rc != 0 {
            return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
        }
        self.cur_pos += 1;
        self.native_dirty = true;
        Ok(next_tok)
    }

    fn decode_serial_logits_hw(
        &mut self,
        last_token: u32,
        _health: &mut DeviceHealthState,
    ) -> Result<Vec<f32>> {
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let mut logits = vec![0.0f32; self.vocab_size];
        // SAFETY: valid handle and writable slice under `&mut self`.
        let rc = unsafe {
            erallm_cuda_decode_step_logits(
                self.engine.0.as_ptr(),
                last_token,
                logits.as_mut_ptr(),
                logits.len(),
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        if rc != 0 {
            return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
        }
        self.cur_pos += 1;
        self.native_dirty = true;
        Ok(logits)
    }

    fn memory_stats_hw(
        &self,
        _health: &DeviceHealthState,
        ctrl: &SpecController,
        prefix_cache: &HybridPrefixCache<Self::PrefixPayload>,
    ) -> Result<MemoryStats> {
        let mut raw = ErallmCudaMemStats::default();
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        // SAFETY: valid handle and writable stack `ErallmCudaMemStats`.
        let rc = unsafe {
            erallm_cuda_memory_stats(
                self.engine.0.as_ptr(),
                &mut raw,
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        if rc != 0 {
            return Err(RuntimeError::Ffi(decode_c_err_buf(&err_buf)));
        }
        let mut stats = MemoryStats::from(raw);
        for (k, v) in [
            ("mtp", ctrl.has_mtp.to_string()),
            ("spec_sampling", ctrl.spec_sampling_enabled().to_string()),
            ("prefix_cache_entries", prefix_cache.len().to_string()),
            ("pld_sota", ctrl.pld.has_sota_guards().to_string()),
            (
                "round_cost_folded",
                ctrl.round_cost.folded_count().to_string(),
            ),
        ] {
            stats.metadata.insert(k.into(), v);
        }
        let eng = self.engine.0.as_ptr();
        probit::append_probit_metadata(eng, self.probit_cfg.as_ref(), &mut stats.metadata)?;
        Ok(stats)
    }
}

/// Safe Rust wrapper around `ErallmCudaEngine*` implementing ONLY [`StepDevice`] (`Send`, not `Sync`).
pub struct CudaStepDevice(SpecSessionEngine<CudaHardwareAdapter>);

impl CudaStepDevice {
    /// Construct a live native CUDA engine directly from Rust L1 [`CheckpointBundle`],
    /// enforcing strict memory ordering: upload GPU weights -> `POSIX_FADV_DONTNEED` + drop
    /// safetensors mmaps -> synchronously prefault `Q4PLES1\0` host pages.
    pub fn open(spec: &BackendLoadSpec) -> Result<Self> {
        spec.reject_unknown_extra("cuda", &probit::EXTRA_KEYS)?;
        // Opt-in probit routing: validate options before any IO and checkpoint metadata before any CUDA call.
        let (probit_req, probit_stats_print) = probit::parse_open_options(&spec.extra)?;
        let bundle = CheckpointBundle::open_with_meta_gate(&spec.checkpoint_dir, |meta| {
            crate::validate_cuda_bundle_meta_limits(meta, spec.max_seq, spec.device_id)
        })?;
        let probit_cfg = probit::resolve_opt(probit_req.as_ref(), &bundle)?;
        let config = bundle.config().clone();
        let layer_is_linear = bundle.layer_is_linear().to_vec();
        let ple_dilation = bundle.ngram_size();
        let default_stop_ids = bundle.eos_token_ids().to_vec();
        let has_ple = bundle.layer_has_ple().iter().any(|&b| b);

        let embed = bundle.open_embed_table()?;
        let ple_engine = bundle.open_ple_engine_lazy()?;
        if has_ple && ple_engine.is_none() {
            return Err(RuntimeError::Format(
                "checkpoint enables PLE layers but ple_table.bin was not found".into(),
            ));
        }
        let (ple_hasher, ple_weight_scale) = bundle.open_ple_hasher_and_scale()?;
        let host_ram_bytes =
            (embed.nbytes() + ple_engine.as_ref().map_or(0, PleHostEngine::file_bytes)) as u64;

        let cuda_cfg = build_cuda_model_config(
            &bundle,
            spec.max_seq,
            spec.device_id,
            ple_weight_scale,
            host_ram_bytes,
        )?;
        let rope = bundle.build_rope_table(spec.max_seq as usize)?;

        let host_state = OwnedHostState::new(HostCallbackState::new(
            embed,
            ple_engine,
            ple_hasher,
            config.vocab,
            config.hidden_size,
            config.ple_dim,
        )?);
        let host_ctx = host_state.as_ctx_ptr();

        let frt1_cache_path = spec.checkpoint_dir.join("stq_lmh_frt1_v2.bin");
        let view_bufs = OwnedBundleViewBuffers::build(
            &bundle,
            cuda_cfg,
            Some(&frt1_cache_path),
            probit_cfg.clone(),
            probit_stats_print,
        )?;
        let mut spec_env = SpecEnvConfig::from_env(&CUDA_SPEC_ENV_NAMES)
            .expect("CUDA_SPEC_ENV_NAMES uses non-strict width parsing");
        if !spec.prefix_cache {
            spec_env.enable_prefix_cache = false;
        }
        let spec_cfg = resolve_speculative(
            spec.speculative,
            spec.num_speculative_tokens,
            &MtpAvailability::from_checkpoint(bundle.checkpoint()),
            spec_env,
        )?;
        let borrowed_view = view_bufs.as_view(&rope, host_ctx, has_ple, spec_cfg.load_mtp);
        let view = borrowed_view.as_raw();

        let dev_contention = contention_for_device(spec.device_id);
        dev_contention.bump();
        let _create_cg = dev_contention.begin_op();
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        // SAFETY: `view` borrows `borrowed_view`, `view_bufs`, `rope`, `bundle` mmaps, and
        // `host_state` for the duration of `erallm_cuda_engine_create_v5`; `host_state` outlives `engine`.
        let raw = unsafe { erallm_cuda_engine_create_v5(&view, err_buf.as_mut_ptr(), ERR_BUF_CAP) };
        drop(_create_cg);

        drop(borrowed_view);
        drop(view_bufs);
        drop(rope);
        let _ = bundle.advise_dontneed_all();
        drop(bundle);

        let Some(ptr) = NonNull::new(raw) else {
            let msg = decode_c_err_buf(&err_buf);
            return Err(RuntimeError::Ffi(if msg.is_empty() {
                "erallm_cuda_engine_create_v5 returned null".into()
            } else {
                msg
            }));
        };

        // Owned before any fallible query, so an error below destroys the engine (before `host_state`).
        let engine = RawEngineHandle(ptr, Arc::clone(&dev_contention));
        host_state.warm_ple_pages();

        // SAFETY: `ptr` is valid and non-null immediately after successful creation. Each getter returns
        // its documented failure value for a latched engine, which the checked conversions reject.
        let (raw_vocab, raw_has_mtp, raw_max_drafts) = unsafe {
            (
                erallm_cuda_vocab_size(ptr.as_ptr()),
                erallm_cuda_has_mtp(ptr.as_ptr()),
                erallm_cuda_mtp_max_drafts(ptr.as_ptr()),
            )
        };
        let vocab_size = vocab_size_from_native(raw_vocab)?;
        let has_mtp = has_mtp_from_native(raw_has_mtp)?;
        let mtp_max_drafts = mtp_max_drafts_from_native(raw_max_drafts)?;

        let spec_cfg = spec_cfg.reconcile_mtp_loaded(
            has_mtp,
            "the CUDA engine did not load the MTP head (ERALLM_CUDA_MTP=0 or unsupported head)",
        )?;
        eprintln!("{}", spec_cfg.log_line("cuda"));
        let (ctrl, prefix_cache) = build_cuda_session_parts(
            spec_cfg.env_cfg,
            has_mtp,
            spec.max_seq as usize,
            dev_contention,
        );
        let hw = CudaHardwareAdapter {
            served_name: spec.effective_model_name("erallm-cuda"),
            config,
            layer_is_linear,
            ple_dilation,
            default_stop_ids,
            vocab_size,
            has_mtp,
            mtp_max_drafts,
            max_seq: spec.max_seq as usize,
            cur_pos: 0,
            native_dirty: false,
            last_restored_tok0: None,
            verify_logits_buf: Vec::new(),
            probit_cfg,
            engine,
            host_state,
        };
        Ok(Self(SpecSessionEngine::new(hw, ctrl, prefix_cache)))
    }
}

impl StepDevice for CudaStepDevice {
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
    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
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
