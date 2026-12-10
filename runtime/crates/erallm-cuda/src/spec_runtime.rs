//! CUDA-specific physical-device contention registry, checked prefill/decode/snapshot-size
//! guards, RAII prefix snapshot handle, and [`SpecController`] / [`HybridPrefixCache`]
//! constructor delegating all state-machine logic to Layer-1 [`erallm_runtime::engine`].

#[cfg(any(feature = "cuda", test))]
use std::sync::Arc;
use std::sync::OnceLock;

use erallm_runtime::engine::ContentionRegistry;
#[cfg(any(feature = "cuda", test))]
use erallm_runtime::engine::ContentionTracker;
#[cfg(any(feature = "cuda", test))]
use erallm_runtime::{ModelConfig, Result, RuntimeError};

#[cfg(feature = "cuda")]
use std::ptr::NonNull;

#[cfg(feature = "cuda")]
use erallm_assets::PleSequenceHasher;
#[cfg(feature = "cuda")]
use erallm_runtime::engine::{
    AutoWidthStrategy, HybridPrefixCache, SpecController, SpecControllerConfig, SpecEnvConfig,
};
#[cfg(feature = "cuda")]
use erallm_runtime::QWEN4_CUDA_PRIOR;

#[cfg(feature = "cuda")]
use crate::ffi::{erallm_cuda_prefix_snapshot_destroy, ErallmCudaPrefixSnapshot};

fn device_contention_registry() -> &'static ContentionRegistry<i32> {
    static REGISTRY: OnceLock<ContentionRegistry<i32>> = OnceLock::new();
    REGISTRY.get_or_init(ContentionRegistry::new)
}

/// Look up or create the weak-registered contention tracker bound to one CUDA `device_id`.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn contention_for_device(device_id: i32) -> Arc<ContentionTracker> {
    device_contention_registry().for_key(device_id)
}

/// Signal external GPU contention on a specific physical CUDA `device_id` if an active tracker
/// exists (never allocates/inserts for unused device IDs; returns `0` when inactive).
pub fn notify_cuda_contention_epoch(device_id: i32) -> u64 {
    device_contention_registry().notify_epoch(device_id)
}

#[cfg(test)]
pub(crate) fn contention_registry_contains_key(device_id: i32) -> bool {
    device_contention_registry().contains_key(device_id)
}

/// Pre-mutation CUDA prefill capacity check (`prompt_len <= max_seq`) before resetting active state.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn check_cuda_prefill_capacity(prompt_len: usize, max_seq: usize) -> Result<()> {
    if prompt_len > max_seq {
        return Err(RuntimeError::ContextLengthExceeded {
            prompt_tokens: prompt_len,
            max_context: max_seq,
        });
    }
    Ok(())
}

/// Pre-mutation CUDA decode capacity check (`cur_pos < max_seq`) before mutating PLD anchor or MTP.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn check_cuda_decode_ready(cur_pos: usize, max_seq: usize) -> Result<()> {
    if cur_pos >= max_seq {
        return Err(RuntimeError::ContextLengthExceeded {
            prompt_tokens: cur_pos.saturating_add(1),
            max_context: max_seq,
        });
    }
    Ok(())
}

/// Hard upper bound of `ERALLM_CUDA_MTP_MAX_DRAFTS` (mirrors `mtpc::MAX_DRAFTS_CAP` in
/// `csrc/src/mtp_chain_plan.h`); sizes the adapter's draft output buffers.
#[cfg(any(feature = "cuda", test))]
pub(crate) const CUDA_MTP_MAX_DRAFTS_CAP: usize = 4;

/// Per-engine MTP draft cap from the initialized native handle (`erallm_cuda_mtp_max_drafts`). The
/// native engine parsed and validated `ERALLM_CUDA_MTP_MAX_DRAFTS` once at init, so the adapter never
/// re-reads the environment and both sides share one value. `0` (null or latched engine) and any
/// value outside `1..=CUDA_MTP_MAX_DRAFTS_CAP` is an error, never a default.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn mtp_max_drafts_from_native(raw: i32) -> Result<usize> {
    match usize::try_from(raw) {
        Ok(v) if (1..=CUDA_MTP_MAX_DRAFTS_CAP).contains(&v) => Ok(v),
        _ => Err(RuntimeError::Ffi(format!(
            "erallm_cuda_mtp_max_drafts returned {raw} (expected 1..={CUDA_MTP_MAX_DRAFTS_CAP}; \
             0 = null or corrupted engine)"
        ))),
    }
}

/// `erallm_cuda_vocab_size`: positive vocab size; `0` (null or latched engine) is an error.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn vocab_size_from_native(raw: i32) -> Result<usize> {
    match usize::try_from(raw) {
        Ok(v) if v > 0 => Ok(v),
        _ => Err(RuntimeError::Ffi(format!(
            "erallm_cuda_vocab_size returned {raw} (null or corrupted engine)"
        ))),
    }
}

/// `erallm_cuda_has_mtp`: `1` / `0`; `-1` (null or latched engine) or anything else is an error.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn has_mtp_from_native(raw: i32) -> Result<bool> {
    match raw {
        1 => Ok(true),
        0 => Ok(false),
        _ => Err(RuntimeError::Ffi(format!(
            "erallm_cuda_has_mtp returned {raw} (null or corrupted engine)"
        ))),
    }
}

/// Number of valid drafts in a native draft response: never more than requested or the buffer cap.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn clamp_draft_count(dlen: usize, want: usize) -> usize {
    dlen.min(want).min(CUDA_MTP_MAX_DRAFTS_CAP)
}

/// Checked byte-exact host-RAM size estimator for `ErallmCudaPrefixSnapshot` at `prefix_len`,
/// mirroring `csrc/src/cuda_engine_prefix.cu` so oversized snapshots are skipped BEFORE allocating
/// host vectors or issuing D2H DMA transfers.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn estimate_cuda_prefix_snapshot_bytes(
    cfg: &ModelConfig,
    layer_is_linear: &[bool],
    ple_dilation: usize,
    has_mtp: bool,
    prefix_len: usize,
) -> Option<usize> {
    if prefix_len == 0
        || cfg.idx_compress_ratio == 0
        || ple_dilation == 0
        || layer_is_linear.len() != cfg.num_layers
    {
        return None;
    }
    let h_dim = cfg.hc_count.checked_mul(cfg.hidden_size)?;
    let gdn_key_dim = cfg.gdn_key_heads.checked_mul(cfg.gdn_key_head_dim)?;
    let gdn_val_dim = cfg.gdn_value_heads.checked_mul(cfg.gdn_value_head_dim)?;
    let gdn_conv_dim = gdn_key_dim.checked_mul(2)?.checked_add(gdn_val_dim)?;
    let gdn_state_b = cfg
        .gdn_value_heads
        .checked_mul(cfg.gdn_key_head_dim)?
        .checked_mul(cfg.gdn_value_head_dim)?
        .checked_mul(4)?;
    let gdn_conv_b = gdn_conv_dim
        .checked_mul(cfg.gdn_conv_kernel.checked_sub(1)?)?
        .checked_mul(4)?;
    let gdn_layer_b = gdn_state_b.checked_add(gdn_conv_b)?;

    let qsa_layer_bytes = |len: usize| -> Option<usize> {
        let pools = len / cfg.idx_compress_ratio;
        let kv_b = len
            .checked_mul(cfg.qsa_kv_heads)?
            .checked_mul(cfg.qsa_head_dim)?
            .checked_mul(4)?;
        let idx_b = len
            .checked_add(pools)?
            .checked_mul(cfg.idx_head_dim)?
            .checked_mul(4)?;
        kv_b.checked_add(idx_b)
    };
    let qsa_layer_b = qsa_layer_bytes(prefix_len)?;

    let mut total = 0usize;
    for &is_linear in layer_is_linear {
        total = total.checked_add(if is_linear { gdn_layer_b } else { qsa_layer_b })?;
    }
    let ple_hist_len = cfg
        .ple_conv_kernel
        .checked_sub(1)?
        .checked_mul(ple_dilation)?;
    let ple_b = h_dim.checked_mul(ple_hist_len)?.checked_mul(4)?;
    let h_buf_b = h_dim.checked_mul(4)?;
    total = total.checked_add(ple_b)?.checked_add(h_buf_b)?;

    if has_mtp {
        // After prefill, `mtp_has_last_h` is true (`h_buf_b`) and `mtp_kv_len == prefix_len - 1`.
        total = total.checked_add(h_buf_b)?;
        if prefix_len > 1 {
            total = total.checked_add(qsa_layer_bytes(prefix_len - 1)?)?;
        }
    }
    Some(total)
}

/// Prefix written by `erallm_cuda_prefix_snapshot_create` when optional host buffer allocation
/// throws `std::bad_alloc` before any D2H DMA is queued (live GPU session remains intact).
#[cfg(any(feature = "cuda", test))]
pub(crate) const CUDA_SNAPSHOT_HOST_ALLOC_PREFIX: &str = "HOST_ALLOC_FAILED:";

/// Classify a null return from `erallm_cuda_prefix_snapshot_create`:
/// - Explicit Phase-1 recoverable host allocation failure (`HOST_ALLOC_FAILED:`) -> `Ok(())`
///   so the caller skips caching without failing or invalidating the live prefill session.
/// - Any device, synchronization, corruption, bare `std::bad_alloc` (e.g. during a CUDA error path),
///   or unknown failure -> `Err(RuntimeError::Ffi(..))`.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn classify_cuda_snapshot_null_err(msg: &str) -> Result<()> {
    if msg.starts_with(CUDA_SNAPSHOT_HOST_ALLOC_PREFIX) {
        return Ok(());
    }
    Err(RuntimeError::Ffi(if msg.is_empty() {
        "erallm_cuda_prefix_snapshot_create returned null".into()
    } else {
        msg.to_string()
    }))
}

/// Owned RAII handle around a host-RAM hybrid prefix snapshot (`ErallmCudaPrefixSnapshot*`).
#[cfg(feature = "cuda")]
pub(crate) struct CachedPrefixEntry {
    snap: NonNull<ErallmCudaPrefixSnapshot>,
    pub ple_hasher: PleSequenceHasher,
}

// SAFETY: `ErallmCudaPrefixSnapshot` holds plain host `std::vector` buffers only and is accessed
// exclusively under `CudaStepDevice`'s `&mut self` session lease.
#[cfg(feature = "cuda")]
unsafe impl Send for CachedPrefixEntry {}

#[cfg(feature = "cuda")]
impl CachedPrefixEntry {
    pub(crate) fn new(
        snap: NonNull<ErallmCudaPrefixSnapshot>,
        ple_hasher: PleSequenceHasher,
    ) -> Self {
        Self { snap, ple_hasher }
    }

    pub(crate) fn as_ptr(&self) -> *const ErallmCudaPrefixSnapshot {
        self.snap.as_ptr()
    }
}

#[cfg(feature = "cuda")]
impl Drop for CachedPrefixEntry {
    fn drop(&mut self) {
        // SAFETY: `self.snap` was allocated by `erallm_cuda_prefix_snapshot_create` and freed once here.
        unsafe { erallm_cuda_prefix_snapshot_destroy(self.snap.as_ptr()) };
    }
}

/// Construct the shared Layer-1 [`SpecController`] and [`HybridPrefixCache`] for a CUDA device.
#[cfg(feature = "cuda")]
pub(crate) fn build_cuda_session_parts(
    env_cfg: SpecEnvConfig,
    has_mtp: bool,
    max_seq: usize,
    contention: Arc<ContentionTracker>,
) -> (SpecController, HybridPrefixCache<CachedPrefixEntry>) {
    let prefix_cache = HybridPrefixCache::new(
        env_cfg.prefix_cache_enabled(),
        env_cfg.prefix_cache_max_bytes,
        env_cfg.min_prefix_len,
    );
    let ctrl = SpecController::new(
        SpecControllerConfig {
            env_cfg,
            has_mtp,
            can_spec_verify: true,
            max_seq,
            prior_costs: QWEN4_CUDA_PRIOR,
            default_pld_q: 0.72,
            width_strategy: AutoWidthStrategy::V2AllWidths,
        },
        contention,
    );
    (ctrl, prefix_cache)
}
