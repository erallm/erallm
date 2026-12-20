//! Panic-safe Rust host callbacks (embed lookup + PLE decode) and owned C-ABI bundle view buffers.

use std::ffi::{c_void, CString};
use std::num::NonZeroUsize;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::Mutex;

use erallm_runtime::RopeTable;
use erallm_runtime::{Result, RuntimeError};

use crate::bundle::CheckpointBundle;
use erallm_assets::{EmbedHostTable, PleHostEngine, PleSequenceHasher};

use crate::ffi::{
    dtype_name_to_cuda, ErallmCudaBundleView, ErallmCudaModelConfig, ErallmCudaQuantHint,
    ErallmCudaTensorView, ERALLM_CUDA_DTYPE_U8, ERALLM_CUDA_PROBIT_FLAG_CHEAP,
    ERALLM_CUDA_PROBIT_FLAG_K10, ERALLM_CUDA_PROBIT_FLAG_STATS, ERALLM_CUDA_PROBIT_FLAG_TAPER,
};
use crate::probit::{ProbitCfg, ProbitMode};
use crate::to_i32;

/// Reserved internal tensor-name prefix strictly owned by host runtime metadata (never checkpoint data).
pub(crate) const RESERVED_INTERNAL_TENSOR_PREFIX: &str = "__erallm.";
/// Host-controlled synthetic descriptor carrying `checkpoint_dir/stq_lmh_frt1_v2.bin` across the 272B C-ABI.
pub(crate) const RESERVED_FRT1_CACHE_PATH_KEY: &str = "__erallm.frt1_cache_path";

/// Reject any checkpoint tensor name colliding with host-controlled internal metadata keys (B1).
pub(crate) fn validate_checkpoint_tensor_name(name: &str) -> Result<()> {
    if name == RESERVED_FRT1_CACHE_PATH_KEY || name.starts_with(RESERVED_INTERNAL_TENSOR_PREFIX) {
        return Err(RuntimeError::Format(format!(
            "checkpoint tensor '{name}' collides with reserved internal namespace '{RESERVED_INTERNAL_TENSOR_PREFIX}'"
        )));
    }
    Ok(())
}

/// Rust-owned host-RAM embedding & PLE state referenced by C++ `ErallmCudaEngine` via `host_ctx`.
///
/// # Lifetime & Drop-Order Invariant
/// In [`crate::CudaStepDevice`], the native `engine` handle MUST be declared before `_host_state`
/// so `erallm_cuda_engine_destroy` completes before this struct is dropped.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct HostCallbackState {
    embed: EmbedHostTable,
    ple_engine: Option<PleHostEngine>,
    ple_hasher: Mutex<PleSequenceHasher>,
    hidden_size: usize,
    ple_dim: usize,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl HostCallbackState {
    pub(crate) fn new(
        embed: EmbedHostTable,
        ple_engine: Option<PleHostEngine>,
        ple_hasher: PleSequenceHasher,
        vocab_size: usize,
        hidden_size: usize,
        ple_dim: usize,
    ) -> Result<Self> {
        if embed.hidden_size() != hidden_size || embed.vocab_size() != vocab_size {
            return Err(RuntimeError::Format(format!(
                "HostCallbackState embed shape {}x{} mismatches config {}x{}",
                embed.vocab_size(),
                embed.hidden_size(),
                vocab_size,
                hidden_size
            )));
        }
        if let Some(ple) = &ple_engine {
            if ple.embed_dim() != ple_dim {
                return Err(RuntimeError::Format(format!(
                    "HostCallbackState PLE embed_dim {} mismatches config {}",
                    ple.embed_dim(),
                    ple_dim
                )));
            }
        }
        Ok(Self {
            embed,
            ple_engine,
            ple_hasher: Mutex::new(ple_hasher),
            hidden_size,
            ple_dim,
        })
    }

    pub(crate) fn warm_ple_pages(&self) {
        if let Some(ple) = &self.ple_engine {
            ple.warm_pages();
        }
    }

    pub(crate) fn snapshot_ple_hasher(&self) -> Result<PleSequenceHasher> {
        self.ple_hasher
            .lock()
            .map(|guard| guard.clone())
            .map_err(|_| RuntimeError::Runtime("PLE hasher mutex poisoned".into()))
    }

    pub(crate) fn restore_ple_hasher(&self, saved: PleSequenceHasher) -> Result<()> {
        let mut guard = self
            .ple_hasher
            .lock()
            .map_err(|_| RuntimeError::Runtime("PLE hasher mutex poisoned".into()))?;
        *guard = saved;
        Ok(())
    }
}

/// Panic-safe C-ABI host callback: look up `n` token IDs into `[n, hidden_size]` BF16.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) unsafe extern "C" fn rust_embed_lookup_bf16(
    ctx: *mut c_void,
    token_ids: *const u32,
    n: usize,
    dst_bf16: *mut u16,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0 {
            return 0;
        }
        if ctx.is_null() || token_ids.is_null() || dst_bf16.is_null() {
            return -1;
        }
        // SAFETY: `ctx` points to a live `Box<HostCallbackState>` outliving `ErallmCudaEngine*`.
        let state = unsafe { &*(ctx as *const HostCallbackState) };
        let Some(out_len) = n.checked_mul(state.hidden_size) else {
            return -1;
        };
        // SAFETY: Caller passes valid buffers of `n` token IDs and `n * hidden_size` writable u16
        // slots. Zero-init `dst_bf16` before forming `&mut [u16]` so even fresh uninitialized C
        // allocations (e.g. raw `cudaHostAlloc` / `malloc`) cannot trigger Rust validity UB.
        let ids = unsafe { std::slice::from_raw_parts(token_ids, n) };
        let dst = unsafe {
            std::ptr::write_bytes(dst_bf16, 0, out_len);
            std::slice::from_raw_parts_mut(dst_bf16, out_len)
        };
        if lookup_bf16_rows(&state.embed, ids, dst, state.hidden_size) {
            0
        } else {
            -1
        }
    }))
    .unwrap_or(-1)
}

/// Minimum rows per worker before `lookup_bf16_rows` splits a lookup (decode and short prompts stay inline).
const EMBED_ROWS_PER_WORKER_MIN: usize = 128;
/// Worker cap for the prefill embed lookup (host dequant is memory-bound well before this).
const EMBED_WORKERS_MAX: usize = 8;

/// Row-parallel `EmbedHostTable::lookup_bf16`: every output row depends only on its token, so contiguous
/// `ids` / `dst` spans looked up on scoped threads are byte-identical to one serial call (the serial call
/// left the GPU idle for ~6 ms per 2048-token prefill chunk). `false` on any span error, worker panic, or
/// `available_parallelism()` error (no silent serial fallback).
fn lookup_bf16_rows(embed: &EmbedHostTable, ids: &[u32], dst: &mut [u16], hidden: usize) -> bool {
    split_lookup_rows(
        ids,
        dst,
        hidden,
        std::thread::available_parallelism,
        |ic, dc| embed.lookup_bf16(ic, dc).is_ok(),
    )
}

/// Span planner behind `lookup_bf16_rows`, with the parallelism query and per-span lookup injected so every
/// branch is unit-tested. Batches below `2 * EMBED_ROWS_PER_WORKER_MIN` rows (or `hidden == 0`) run one
/// serial lookup without calling `avail`; otherwise an `avail` error fails the lookup (`false`).
fn split_lookup_rows<A, L>(ids: &[u32], dst: &mut [u16], hidden: usize, avail: A, lookup: L) -> bool
where
    A: FnOnce() -> std::io::Result<NonZeroUsize>,
    L: Fn(&[u32], &mut [u16]) -> bool + Sync,
{
    // Serial before the parallelism query: M = 1 decode must not pay a per-token syscall.
    if ids.len() < 2 * EMBED_ROWS_PER_WORKER_MIN || hidden == 0 {
        return lookup(ids, dst);
    }
    let Ok(avail) = avail() else {
        return false;
    };
    let workers = avail
        .get()
        .min(EMBED_WORKERS_MAX)
        .min(ids.len() / EMBED_ROWS_PER_WORKER_MIN);
    if workers <= 1 {
        return lookup(ids, dst);
    }
    let rows_per = ids.len().div_ceil(workers);
    let lookup = &lookup;
    std::thread::scope(|s| {
        let handles: Vec<_> = ids
            .chunks(rows_per)
            .zip(dst.chunks_mut(rows_per * hidden))
            .map(|(ic, dc)| s.spawn(move || lookup(ic, dc)))
            .collect();
        // Join every worker before deciding (no short-circuit past an unjoined span).
        let joined: Vec<bool> = handles
            .into_iter()
            .map(|h| h.join().unwrap_or(false))
            .collect();
        joined.into_iter().all(|ok| ok)
    })
}

/// Panic-safe C-ABI host callback: optionally reset PLE hasher and step/decode `n` tokens into BF16.
///
/// Uses a zero-allocation fast path when `n == 1` (single-token decode overlap behind Layer 0)
/// and `rayon` parallel batch decoding when `n > 1` (prefill).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) unsafe extern "C" fn rust_ple_step_batch_bf16(
    ctx: *mut c_void,
    token_ids: *const u32,
    n: usize,
    reset_hasher: u32,
    dst_bf16: *mut u16,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return -1;
        }
        // SAFETY: `ctx` points to a live `Box<HostCallbackState>` outliving `ErallmCudaEngine*`.
        let state = unsafe { &*(ctx as *const HostCallbackState) };
        let Ok(mut hasher) = state.ple_hasher.lock() else {
            return -1;
        };
        if reset_hasher != 0 {
            hasher.reset();
        }
        if n == 0 {
            return 0;
        }
        if token_ids.is_null() || dst_bf16.is_null() {
            return -1;
        }
        let Some(ple_engine) = state.ple_engine.as_ref() else {
            return -1;
        };
        let Some(out_len) = n.checked_mul(state.ple_dim) else {
            return -1;
        };
        // SAFETY: Caller passes valid buffers of `n` token IDs and `n * ple_dim` writable u16
        // slots. Zero-init `dst_bf16` before forming `&mut [u16]` to eliminate uninit-slice UB.
        let ids = unsafe { std::slice::from_raw_parts(token_ids, n) };
        let dst = unsafe {
            std::ptr::write_bytes(dst_bf16, 0, out_len);
            std::slice::from_raw_parts_mut(dst_bf16, out_len)
        };

        if n == 1 {
            let Ok(rows16) = hasher.step_token(ids[0]) else {
                return -1;
            };
            return match ple_engine.decode_token_bf16_into(&rows16, dst) {
                Ok(()) => 0,
                Err(_) => -1,
            };
        }

        let Ok(rows_batch) = hasher.step_sequence(ids) else {
            return -1;
        };
        match ple_engine.decode_batch_bf16_into(&rows_batch, dst) {
            Ok(()) => 0,
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct OwnedTensorEntry {
    name: CString,
    data: *const u8,
    nbytes: usize,
    dtype: i32,
    ndim: i32,
    shape: [i64; 4],
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct OwnedQuantEntry {
    name: CString,
    bits: i32,
    group_size: i32,
}

/// Owned C-ABI backing storage that keeps all `CString` / metadata buffers alive during
/// `erallm_cuda_engine_create_v5` without pre-storing raw pointers into movable `Box`/`CString`s.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct OwnedBundleViewBuffers {
    config: ErallmCudaModelConfig,
    layer_is_linear: Vec<u8>,
    layer_has_ple: Vec<u8>,
    tensors: Vec<OwnedTensorEntry>,
    frt1_cache: Option<(CString, Box<[u8]>)>,
    quant_overrides: Vec<OwnedQuantEntry>,
    /// Opt-in probit routing (`None` = off: null / 0 view fields).
    probit: Option<ProbitCfg>,
    /// Print exact probit dispatch telemetry on reset/destroy (`ERALLM_PROBIT_STATS=1`).
    probit_stats_print: bool,
}

/// Non-moving view guard whose raw pointers are derived strictly from `&'a OwnedBundleViewBuffers`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct BorrowedBundleView<'a> {
    config: ErallmCudaModelConfig,
    layer_is_linear: &'a [u8],
    layer_has_ple: &'a [u8],
    rope_cos: &'a [f32],
    rope_sin: &'a [f32],
    tensors: Vec<ErallmCudaTensorView>,
    quant_overrides: Vec<ErallmCudaQuantHint>,
    host_ctx: *mut c_void,
    has_ple: bool,
    load_mtp: bool,
    probit: Option<&'a ProbitCfg>,
    probit_stats_print: bool,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl BorrowedBundleView<'_> {
    pub(crate) fn as_raw(&self) -> ErallmCudaBundleView {
        let (probit_flags, probit_taper_lo) = match self.probit {
            None => (0u32, 0.0f32),
            Some(p) => {
                let mut f = 0u32;
                match p.mode {
                    ProbitMode::Ref => {}
                    ProbitMode::Cheap => f |= ERALLM_CUDA_PROBIT_FLAG_CHEAP,
                    ProbitMode::K10 => f |= ERALLM_CUDA_PROBIT_FLAG_K10,
                }
                let tl = match p.taper_lo {
                    Some(v) => {
                        f |= ERALLM_CUDA_PROBIT_FLAG_TAPER;
                        v
                    }
                    None => 0.0f32,
                };
                if self.probit_stats_print {
                    f |= ERALLM_CUDA_PROBIT_FLAG_STATS;
                }
                (f, tl)
            }
        };
        ErallmCudaBundleView {
            config: self.config,
            layer_is_linear: self.layer_is_linear.as_ptr(),
            layer_has_ple: self.layer_has_ple.as_ptr(),
            rope_cos: self.rope_cos.as_ptr(),
            rope_sin: self.rope_sin.as_ptr(),
            rope_len: self.rope_cos.len(),
            tensors: self.tensors.as_ptr(),
            num_tensors: self.tensors.len(),
            quant_overrides: if self.quant_overrides.is_empty() {
                std::ptr::null()
            } else {
                self.quant_overrides.as_ptr()
            },
            num_quant_overrides: self.quant_overrides.len(),
            host_ctx: self.host_ctx,
            embed_lookup_bf16: Some(rust_embed_lookup_bf16),
            ple_step_batch_bf16: self.has_ple.then_some(rust_ple_step_batch_bf16),
            mtp_enabled: i32::from(self.load_mtp),
            reserved_flags: 0,
            probit_sigmas: self.probit.map_or(std::ptr::null(), |p| p.sigmas.as_ptr()),
            probit_num_sigmas: self.probit.map_or(0, |p| p.sigmas.len()),
            probit_tau: self.probit.map_or(0.0, |p| p.tau),
            probit_flags,
            probit_taper_lo,
            reserved_probit: 0,
        }
    }
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl OwnedBundleViewBuffers {
    pub(crate) fn build(
        bundle: &CheckpointBundle,
        config: ErallmCudaModelConfig,
        frt1_cache_path: Option<&Path>,
        probit: Option<ProbitCfg>,
        probit_stats_print: bool,
    ) -> Result<Self> {
        let layer_is_linear: Vec<u8> = bundle
            .layer_is_linear()
            .iter()
            .map(|&b| u8::from(b))
            .collect();
        let layer_has_ple: Vec<u8> = bundle
            .layer_has_ple()
            .iter()
            .map(|&b| u8::from(b))
            .collect();

        let mut tensors = Vec::with_capacity(bundle.store().len());
        for (name, desc, bytes) in bundle.store().iter_tensors() {
            validate_checkpoint_tensor_name(name)?;
            let Some(cuda_dtype) = dtype_name_to_cuda(&desc.dtype_name) else {
                continue;
            };
            if desc.shape.len() > 4 {
                continue;
            }
            let c_name = CString::new(name).map_err(|_| {
                RuntimeError::Format(format!("tensor name '{name}' contains interior NUL byte"))
            })?;
            let mut shape = [0i64; 4];
            for (i, &dim) in desc.shape.iter().enumerate() {
                shape[i] = i64::try_from(dim).map_err(|_| {
                    RuntimeError::Format(format!("tensor '{name}' dim {dim} overflows i64"))
                })?;
            }
            tensors.push(OwnedTensorEntry {
                name: c_name,
                data: bytes.as_ptr(),
                nbytes: bytes.len(),
                dtype: cuda_dtype,
                ndim: desc.shape.len() as i32,
                shape,
            });
        }

        let frt1_cache_bytes: Box<[u8]> = frt1_cache_path
            .and_then(Path::to_str)
            .filter(|s| !s.is_empty() && !s.as_bytes().contains(&0))
            .map(|s| s.as_bytes().to_vec().into_boxed_slice())
            .unwrap_or_default();
        let frt1_cache = if !frt1_cache_bytes.is_empty() {
            i64::try_from(frt1_cache_bytes.len())
                .map_err(|_| RuntimeError::Config("FRT1 cache path length overflows i64".into()))?;
            let c_name = CString::new(RESERVED_FRT1_CACHE_PATH_KEY).expect("static key has no NUL");
            Some((c_name, frt1_cache_bytes))
        } else {
            None
        };

        let mut quant_overrides = Vec::with_capacity(bundle.quant_overrides().len());
        for (name, hint) in bundle.quant_overrides() {
            let c_name = CString::new(name.as_str()).map_err(|_| {
                RuntimeError::Config(format!(
                    "quant override '{name}' contains interior NUL byte"
                ))
            })?;
            quant_overrides.push(OwnedQuantEntry {
                name: c_name,
                bits: to_i32(hint.bits, "quant_override.bits")?,
                group_size: to_i32(hint.group_size, "quant_override.group_size")?,
            });
        }

        Ok(Self {
            config,
            layer_is_linear,
            layer_has_ple,
            tensors,
            frt1_cache,
            quant_overrides,
            probit,
            probit_stats_print,
        })
    }

    pub(crate) fn as_view<'a>(
        &'a self,
        rope: &'a RopeTable,
        host_ctx: *mut c_void,
        has_ple: bool,
        load_mtp: bool,
    ) -> BorrowedBundleView<'a> {
        let mut tensors =
            Vec::with_capacity(self.tensors.len() + usize::from(self.frt1_cache.is_some()));
        for entry in &self.tensors {
            tensors.push(ErallmCudaTensorView {
                name: entry.name.as_ptr(),
                data: entry.data,
                nbytes: entry.nbytes,
                dtype: entry.dtype,
                ndim: entry.ndim,
                shape: entry.shape,
            });
        }
        if let Some((c_name, bytes)) = &self.frt1_cache {
            tensors.push(ErallmCudaTensorView {
                name: c_name.as_ptr(),
                data: bytes.as_ptr(),
                nbytes: bytes.len(),
                dtype: ERALLM_CUDA_DTYPE_U8,
                ndim: 1,
                shape: [bytes.len() as i64, 0, 0, 0],
            });
        }
        let quant_overrides = self
            .quant_overrides
            .iter()
            .map(|entry| ErallmCudaQuantHint {
                name: entry.name.as_ptr(),
                bits: entry.bits,
                group_size: entry.group_size,
            })
            .collect();
        BorrowedBundleView {
            config: self.config,
            layer_is_linear: &self.layer_is_linear,
            layer_has_ple: &self.layer_has_ple,
            rope_cos: rope.cos(),
            rope_sin: rope.sin(),
            tensors,
            quant_overrides,
            host_ctx,
            has_ple,
            load_mtp,
            probit: self.probit.as_ref(),
            probit_stats_print: self.probit_stats_print,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const HIDDEN: usize = 3;

    fn make_ids(n: usize) -> Vec<u32> {
        (0..n as u32)
            .map(|i| i.wrapping_mul(2_654_435_761))
            .collect()
    }

    /// Fake per-span lookup: row value = f(token, col); counts calls.
    fn fake(calls: &AtomicUsize) -> impl Fn(&[u32], &mut [u16]) -> bool + Sync + '_ {
        move |ic, dc| {
            calls.fetch_add(1, Ordering::SeqCst);
            if dc.len() != ic.len() * HIDDEN {
                return false;
            }
            for (row, &t) in dc.chunks_mut(HIDDEN).zip(ic) {
                for (c, v) in row.iter_mut().enumerate() {
                    *v = (t as u16) ^ (c as u16);
                }
            }
            true
        }
    }

    fn expected(ids: &[u32]) -> Vec<u16> {
        let calls = AtomicUsize::new(0);
        let mut want = vec![0u16; ids.len() * HIDDEN];
        assert!(fake(&calls)(ids, &mut want));
        want
    }

    fn nz(n: usize) -> io::Result<NonZeroUsize> {
        Ok(NonZeroUsize::new(n).expect("nonzero"))
    }

    #[test]
    fn small_batch_skips_parallelism_query() {
        for n in [0, 1, 2 * EMBED_ROWS_PER_WORKER_MIN - 1] {
            let ids = make_ids(n);
            let calls = AtomicUsize::new(0);
            let mut dst = vec![0u16; n * HIDDEN];
            let avail = || -> io::Result<NonZeroUsize> {
                panic!("available_parallelism queried for {n} rows")
            };
            assert!(split_lookup_rows(
                &ids,
                &mut dst,
                HIDDEN,
                avail,
                fake(&calls)
            ));
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            assert_eq!(dst, expected(&ids));
        }
    }

    #[test]
    fn parallelism_error_fails_lookup() {
        for n in [2 * EMBED_ROWS_PER_WORKER_MIN, 4096] {
            let ids = make_ids(n);
            let calls = AtomicUsize::new(0);
            let mut dst = vec![0u16; n * HIDDEN];
            let avail = || Err(io::Error::other("cgroup query failed"));
            assert!(!split_lookup_rows(
                &ids,
                &mut dst,
                HIDDEN,
                avail,
                fake(&calls)
            ));
            assert_eq!(
                calls.load(Ordering::SeqCst),
                0,
                "no serial fallback after an Err"
            );
        }
    }

    #[test]
    fn serial_and_parallel_ok_are_identical() {
        let n = 2048 + 77;
        let ids = make_ids(n);
        let want = expected(&ids);
        // (available cores, expected span count): 1 core stays serial; caps at EMBED_WORKERS_MAX.
        for (cores, spans) in [(1, 1), (2, 2), (4, 4), (64, EMBED_WORKERS_MAX)] {
            let calls = AtomicUsize::new(0);
            let mut dst = vec![0u16; n * HIDDEN];
            assert!(split_lookup_rows(
                &ids,
                &mut dst,
                HIDDEN,
                || nz(cores),
                fake(&calls)
            ));
            assert_eq!(calls.load(Ordering::SeqCst), spans, "cores = {cores}");
            assert_eq!(dst, want, "cores = {cores}");
        }
        // Worker count is also capped by rows / EMBED_ROWS_PER_WORKER_MIN (256 rows -> 2 spans).
        let ids = make_ids(2 * EMBED_ROWS_PER_WORKER_MIN);
        let calls = AtomicUsize::new(0);
        let mut dst = vec![0u16; ids.len() * HIDDEN];
        assert!(split_lookup_rows(
            &ids,
            &mut dst,
            HIDDEN,
            || nz(64),
            fake(&calls)
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(dst, expected(&ids));
    }

    #[test]
    fn span_failure_fails_lookup() {
        let ids = make_ids(1024);
        let mut dst = vec![0u16; ids.len() * HIDDEN];
        let fail_first = |ic: &[u32], _dc: &mut [u16]| ic.first() != Some(&ids[0]);
        assert!(!split_lookup_rows(
            &ids,
            &mut dst,
            HIDDEN,
            || nz(4),
            fail_first
        ));
    }

    #[test]
    fn borrowed_bundle_view_derives_pointers_after_move() {
        let payload = [0x11u8, 0x22, 0x33, 0x44];
        let build_and_move = || OwnedBundleViewBuffers {
            // SAFETY: `ErallmCudaModelConfig` is a `#[repr(C)]` POD struct of numeric scalars.
            config: unsafe { std::mem::zeroed() },
            layer_is_linear: vec![1],
            layer_has_ple: vec![0],
            tensors: vec![OwnedTensorEntry {
                name: CString::new("layer.0.w").unwrap(),
                data: payload.as_ptr(),
                nbytes: payload.len(),
                dtype: ERALLM_CUDA_DTYPE_U8,
                ndim: 1,
                shape: [payload.len() as i64, 0, 0, 0],
            }],
            frt1_cache: Some((
                CString::new(RESERVED_FRT1_CACHE_PATH_KEY).unwrap(),
                b"/cache/frt1.bin".to_vec().into_boxed_slice(),
            )),
            quant_overrides: vec![OwnedQuantEntry {
                name: CString::new("layer.0.q").unwrap(),
                bits: 8,
                group_size: 64,
            }],
            probit: None,
            probit_stats_print: false,
        };

        let moved = build_and_move();
        let rope = RopeTable::build(
            &erallm_runtime::RopeConfig::Default {
                theta: 10000.0,
                rot_dim: 16,
            },
            4,
        )
        .unwrap();
        let borrowed = moved.as_view(&rope, std::ptr::null_mut(), false, true);
        let raw = borrowed.as_raw();
        assert_eq!(raw.num_tensors, 2);
        assert_eq!(raw.num_quant_overrides, 1);
        assert_eq!(raw.mtp_enabled, 1);
        assert!(raw.probit_sigmas.is_null());
        assert_eq!(
            (
                raw.probit_num_sigmas,
                raw.probit_tau,
                raw.probit_flags,
                raw.probit_taper_lo,
                raw.reserved_probit
            ),
            (0, 0.0, 0, 0.0, 0)
        );
        let mut with_probit = build_and_move();
        with_probit.probit = Some(ProbitCfg {
            tau: 2.0,
            sigmas: vec![0.25, 0.0],
            mode: ProbitMode::Cheap,
            taper_lo: Some(1.0),
        });
        with_probit.probit_stats_print = true;
        let pv = with_probit.as_view(&rope, std::ptr::null_mut(), false, false);
        let praw = pv.as_raw();
        assert_eq!(
            (
                praw.probit_num_sigmas,
                praw.probit_tau,
                praw.probit_flags,
                praw.probit_taper_lo,
                praw.reserved_probit
            ),
            (
                2,
                2.0,
                ERALLM_CUDA_PROBIT_FLAG_CHEAP
                    | ERALLM_CUDA_PROBIT_FLAG_TAPER
                    | ERALLM_CUDA_PROBIT_FLAG_STATS,
                1.0,
                0
            )
        );
        // SAFETY: `praw.probit_sigmas` borrows `with_probit`, stationary for this statement.
        let s = unsafe { std::slice::from_raw_parts(praw.probit_sigmas, praw.probit_num_sigmas) };
        assert_eq!(s, &[0.25, 0.0]);
        let mut with_k10 = build_and_move();
        with_k10.probit = Some(ProbitCfg {
            tau: 2.0,
            sigmas: vec![0.25, 0.5],
            mode: ProbitMode::K10,
            taper_lo: Some(1.0),
        });
        let k10_raw = with_k10
            .as_view(&rope, std::ptr::null_mut(), false, false)
            .as_raw();
        assert_eq!(
            k10_raw.probit_flags,
            ERALLM_CUDA_PROBIT_FLAG_K10 | ERALLM_CUDA_PROBIT_FLAG_TAPER
        );
        // SAFETY: `raw` borrows `borrowed` and `moved`, both stationary for this block.
        unsafe {
            let tviews = std::slice::from_raw_parts(raw.tensors, raw.num_tensors);
            assert_eq!(
                std::ffi::CStr::from_ptr(tviews[0].name).to_str().unwrap(),
                "layer.0.w"
            );
            assert_eq!(
                std::slice::from_raw_parts(tviews[0].data, tviews[0].nbytes),
                &payload
            );
            assert_eq!(
                std::ffi::CStr::from_ptr(tviews[1].name).to_str().unwrap(),
                RESERVED_FRT1_CACHE_PATH_KEY
            );
            assert_eq!(
                std::slice::from_raw_parts(tviews[1].data, tviews[1].nbytes),
                b"/cache/frt1.bin"
            );
            let qviews = std::slice::from_raw_parts(raw.quant_overrides, raw.num_quant_overrides);
            assert_eq!(
                std::ffi::CStr::from_ptr(qviews[0].name).to_str().unwrap(),
                "layer.0.q"
            );
            assert_eq!((qviews[0].bits, qviews[0].group_size), (8, 64));
        }
    }
}
