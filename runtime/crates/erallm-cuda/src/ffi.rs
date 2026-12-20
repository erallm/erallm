//! Exact `#[repr(C)]` FFI layout definitions matching `csrc/include/erallm_cuda.h`.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_void, CStr};

use erallm_runtime::MemoryStats;

/// Probit kernel flag: single-denominator cheap mass split (`ERALLM_CUDA_PROBIT_FLAG_CHEAP`).
pub const ERALLM_CUDA_PROBIT_FLAG_CHEAP: u32 = 1 << 0;
/// Probit kernel flag: C1 cubic Hermite cutoff taper (`ERALLM_CUDA_PROBIT_FLAG_TAPER`).
pub const ERALLM_CUDA_PROBIT_FLAG_TAPER: u32 = 1 << 1;
/// Probit telemetry flag: print exact extra-expert stats on reset/destroy (`ERALLM_CUDA_PROBIT_FLAG_STATS`).
pub const ERALLM_CUDA_PROBIT_FLAG_STATS: u32 = 1 << 2;
/// Probit kernel flag: multi-boundary Top-(K+2) isotropic QMC routing (`ERALLM_CUDA_PROBIT_FLAG_K10`).
/// Mutually exclusive with [`ERALLM_CUDA_PROBIT_FLAG_CHEAP`]; raises runtime `num_experts_per_tok` from 8 to 10
/// and requires `10..=256` experts.
pub const ERALLM_CUDA_PROBIT_FLAG_K10: u32 = 1 << 3;

/// Tensor dtype tag: IEEE-754 binary32 (`ERALLM_CUDA_DTYPE_F32`).
pub const ERALLM_CUDA_DTYPE_F32: i32 = 0;
/// Tensor dtype tag: IEEE-754 binary16 (`ERALLM_CUDA_DTYPE_F16`).
pub const ERALLM_CUDA_DTYPE_F16: i32 = 1;
/// Tensor dtype tag: Brain floating-point 16-bit (`ERALLM_CUDA_DTYPE_BF16`).
pub const ERALLM_CUDA_DTYPE_BF16: i32 = 2;
/// Tensor dtype tag: Unsigned 16-bit integer (`ERALLM_CUDA_DTYPE_U16`).
pub const ERALLM_CUDA_DTYPE_U16: i32 = 3;
/// Tensor dtype tag: Signed 32-bit integer (`ERALLM_CUDA_DTYPE_I32`).
pub const ERALLM_CUDA_DTYPE_I32: i32 = 4;
/// Tensor dtype tag: Unsigned 32-bit integer (`ERALLM_CUDA_DTYPE_U32`).
pub const ERALLM_CUDA_DTYPE_U32: i32 = 5;
/// Tensor dtype tag: Signed 64-bit integer (`ERALLM_CUDA_DTYPE_I64`).
pub const ERALLM_CUDA_DTYPE_I64: i32 = 6;
/// Tensor dtype tag: Unsigned 8-bit integer (`ERALLM_CUDA_DTYPE_U8`).
pub const ERALLM_CUDA_DTYPE_U8: i32 = 7;

/// Map a Safetensors `dtype` string onto the matching `ERALLM_CUDA_DTYPE_*` tag.
pub fn dtype_name_to_cuda(name: &str) -> Option<i32> {
    match name {
        "F32" => Some(ERALLM_CUDA_DTYPE_F32),
        "F16" => Some(ERALLM_CUDA_DTYPE_F16),
        "BF16" => Some(ERALLM_CUDA_DTYPE_BF16),
        "U16" => Some(ERALLM_CUDA_DTYPE_U16),
        "I32" => Some(ERALLM_CUDA_DTYPE_I32),
        "U32" => Some(ERALLM_CUDA_DTYPE_U32),
        "I64" => Some(ERALLM_CUDA_DTYPE_I64),
        "U8" => Some(ERALLM_CUDA_DTYPE_U8),
        _ => None,
    }
}

/// Opaque native CUDA engine handle defined in `erallm_cuda.h`.
#[repr(C)]
pub struct ErallmCudaEngine {
    _private: [u8; 0],
}

/// Opaque hybrid prefix-cache snapshot handle defined in `erallm_cuda.h`.
#[repr(C)]
pub struct ErallmCudaPrefixSnapshot {
    _private: [u8; 0],
}

/// Zero-copy tensor descriptor borrowed from Rust `SafetensorsStore` (`struct ErallmCudaTensorView`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErallmCudaTensorView {
    /// NUL-terminated logical tensor name.
    pub name: *const c_char,
    /// Pointer to raw tensor bytes in the memory-mapped shard.
    pub data: *const u8,
    /// Exact tensor payload length in bytes.
    pub nbytes: usize,
    /// `ERALLM_CUDA_DTYPE_*` tag.
    pub dtype: i32,
    /// Number of valid dimensions in `shape` (`0..=4`).
    pub ndim: i32,
    /// Tensor dimensions (`shape[..ndim]`).
    pub shape: [i64; 4],
}

/// Per-tensor affine quantization override matching `struct ErallmCudaQuantHint`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErallmCudaQuantHint {
    /// NUL-terminated logical tensor base name.
    pub name: *const c_char,
    /// Affine bit width (`4` or `8`).
    pub bits: i32,
    /// Affine group size (`32`, `64`, or `128`).
    pub group_size: i32,
}

/// Authoritative model geometry passed from Rust `CheckpointBundle` (`struct ErallmCudaModelConfig`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ErallmCudaModelConfig {
    /// Transformer layer count.
    pub num_hidden_layers: i32,
    /// Model hidden width.
    pub hidden_size: i32,
    /// Hyper-connection stream count (`4`).
    pub hc_count: i32,
    /// Hyper-connection low-rank projection dimension.
    pub hc_lowrank: i32,
    /// MoE expert intermediate width.
    pub moe_intermediate_size: i32,
    /// Number of routed MoE experts (`<= 256` on single-GPU CUDA router).
    pub num_experts: i32,
    /// Active routed experts per token.
    pub num_experts_per_tok: i32,
    /// Non-zero when top-K router probabilities are normalized.
    pub norm_topk_prob: i32,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// PLE embedding weight multiplier.
    pub ple_weight_scale: f32,

    /// GDN key head count.
    pub linear_num_key_heads: i32,
    /// GDN value head count.
    pub linear_num_value_heads: i32,
    /// GDN key head dimension.
    pub linear_key_head_dim: i32,
    /// GDN value head dimension.
    pub linear_value_head_dim: i32,
    /// GDN depthwise conv kernel width.
    pub linear_conv_kernel_dim: i32,

    /// QSA query head count.
    pub num_attention_heads: i32,
    /// QSA KV head count.
    pub num_key_value_heads: i32,
    /// QSA per-head dimension (`<= 256`).
    pub head_dim: i32,
    /// Rotary embedding dimension (`<= head_dim`, even).
    pub rot_dim: i32,
    /// QSA sparse indexer query head count.
    pub indexer_n_heads: i32,
    /// QSA sparse indexer KV head count (`1`).
    pub indexer_kv_heads: i32,
    /// QSA sparse indexer head dimension (`<= 256`, even).
    pub indexer_head_dim: i32,
    /// QSA indexer pool compression ratio.
    pub indexer_compress_ratio: i32,
    /// QSA sparse token budget.
    pub indexer_budget: i32,

    /// PLE causal depthwise conv kernel width.
    pub ple_conv_kernel_size: i32,
    /// PLE n-gram conv dilation.
    pub ple_dilation: i32,
    /// Total PLE embedding dimension (`16 * ple_head_dim`).
    pub ple_embed_dim: i32,
    /// Vocabulary size.
    pub vocab_size: i32,
    /// Maximum supported sequence length.
    pub max_seq: i32,
    /// Target CUDA device ordinal.
    pub device_id: i32,
    /// Default affine quantization bits (`4` or `8`).
    pub default_quant_bits: i32,
    /// Default affine quantization group size.
    pub default_quant_group_size: i32,
    /// Resident host RAM bytes occupied by Rust `EmbedHostTable` + `PleHostEngine`.
    pub host_ram_ple_embed_bytes: u64,
    /// `1` when the plus-one RMSNorm weights are stored zero-centred (`norm_convention =
    /// "zero_centred"`): the loader adds `1.0` in FP32. `0` = folded `bf16(1 + w)`.
    pub norm_zero_centred: i32,
    /// Reserved (must be 0).
    pub reserved_cfg: i32,
}

/// Host callback: look up `n` token IDs into `[n, hidden_size]` BF16 (`0` = ok, non-zero = error).
pub type ErallmEmbedLookupBf16Fn = unsafe extern "C" fn(
    ctx: *mut c_void,
    token_ids: *const u32,
    n: usize,
    dst_bf16: *mut u16,
) -> i32;

/// Host callback: optionally reset PLE hasher and step/decode `n` tokens into `[n, ple_embed_dim]` BF16.
pub type ErallmPleStepBatchBf16Fn = unsafe extern "C" fn(
    ctx: *mut c_void,
    token_ids: *const u32,
    n: usize,
    reset_hasher: u32,
    dst_bf16: *mut u16,
) -> i32;

/// Complete zero-copy checkpoint bundle passed to `erallm_cuda_engine_create_v5`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErallmCudaBundleView {
    /// Model architecture and runtime config.
    pub config: ErallmCudaModelConfig,
    /// Per-layer GDN mask (`len == config.num_hidden_layers`, `1` = GDN, `0` = QSA).
    pub layer_is_linear: *const u8,
    /// Per-layer PLE mask (`len == config.num_hidden_layers`, `1` = has PLE).
    pub layer_has_ple: *const u8,
    /// Precomputed FP32 RoPE cosine table (`[max_seq * (rot_dim / 2)]`).
    pub rope_cos: *const f32,
    /// Precomputed FP32 RoPE sine table (`[max_seq * (rot_dim / 2)]`).
    pub rope_sin: *const f32,
    /// Element count of both `rope_cos` and `rope_sin`.
    pub rope_len: usize,
    /// Zero-copy Safetensors descriptors.
    pub tensors: *const ErallmCudaTensorView,
    /// Number of entries in `tensors`.
    pub num_tensors: usize,
    /// Per-tensor affine quantization overrides.
    pub quant_overrides: *const ErallmCudaQuantHint,
    /// Number of entries in `quant_overrides`.
    pub num_quant_overrides: usize,
    /// Opaque Rust host callback state pointer (must outlive `ErallmCudaEngine*`).
    pub host_ctx: *mut c_void,
    /// Host embedding lookup callback.
    pub embed_lookup_bf16: Option<ErallmEmbedLookupBf16Fn>,
    /// Host PLE hasher/decode callback (`None` only when no layer has PLE).
    pub ple_step_batch_bf16: Option<ErallmPleStepBatchBf16Fn>,
    /// `1` = load and draft with the MTP head when present, `0` = never load it.
    pub mtp_enabled: i32,
    /// Reserved (must be 0).
    pub reserved_flags: i32,
    /// Opt-in probit routing: per-layer `sigma_l` (`len == num_hidden_layers`), or null when off.
    pub probit_sigmas: *const f32,
    /// Entries in `probit_sigmas` (`0` when off).
    pub probit_num_sigmas: usize,
    /// Probit soft-boundary half-width in units of `sigma_l` (`0` when off).
    pub probit_tau: f32,
    /// Bitmask of `ERALLM_CUDA_PROBIT_FLAG_*` (`0` when off).
    pub probit_flags: u32,
    /// C1 cubic Hermite cutoff taper lower bound in `[0, probit_tau)` when `FLAG_TAPER` set, else `0`.
    pub probit_taper_lo: f32,
    /// Reserved (must be 0).
    pub reserved_probit: u32,
}

/// C-ABI probit extra-expert dispatch telemetry matching `struct ErallmCudaProbitStats`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ErallmCudaProbitStats {
    /// Live extra routed expert dispatches beyond `BASE_TOPK` across trunk token-layers
    /// (`0/1` per token-layer in `ref`/`cheap`, `0/1/2` in `k10`).
    pub extra_dispatches: u64,
    /// Total routed trunk token-layers evaluated by the probit router.
    pub total_token_layers: u64,
}

/// C-ABI memory telemetry matching `struct ErallmCudaMemStats`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ErallmCudaMemStats {
    /// Device memory occupied by resident weights (GiB).
    pub vram_weights_gib: f64,
    /// Device memory currently allocated (GiB).
    pub vram_allocated_gib: f64,
    /// Peak device memory allocated (GiB).
    pub vram_peak_gib: f64,
    /// Host RAM occupied by `Q4PLES1\0` PLE and embeddings (GiB).
    pub host_ram_ple_embed_gib: f64,
    /// Peak host RAM usage (GiB).
    pub host_ram_peak_gib: f64,
    /// Non-zero when CUDA Graph decode capture is active.
    pub cuda_graph_enabled: i32,
    /// Reserved alignment field (must be 0).
    pub reserved: i32,
}

impl From<ErallmCudaMemStats> for MemoryStats {
    fn from(s: ErallmCudaMemStats) -> Self {
        let mut metadata = BTreeMap::new();
        metadata.insert("cuda_graph".into(), (s.cuda_graph_enabled != 0).to_string());
        let mut v = Self::default();
        v.vram_weights_gib = s.vram_weights_gib;
        v.vram_allocated_gib = s.vram_allocated_gib;
        v.vram_peak_gib = s.vram_peak_gib;
        v.host_ram_ple_embed_gib = s.host_ram_ple_embed_gib;
        v.host_ram_peak_gib = s.host_ram_peak_gib;
        v.rss_gib = s.host_ram_peak_gib;
        v.metadata = metadata;
        v
    }
}

/// Decode a NUL-terminated error buffer written by the C-ABI library without reading out of bounds.
pub fn decode_c_err_buf(buf: &[c_char]) -> String {
    let nul_pos = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    if nul_pos == 0 {
        return String::new();
    }
    if nul_pos < buf.len() {
        // SAFETY: `buf[..=nul_pos]` contains a NUL terminator at `nul_pos` within the valid slice.
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr()) };
        return cstr.to_string_lossy().into_owned();
    }
    let bytes: Vec<u8> = buf.iter().map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

// Raw C ABI of `liberallm_cuda.a`; each symbol's contract is documented in
// `csrc/include/erallm_cuda.h`, which is the single source of truth for this block.
#[cfg(feature = "cuda")]
#[allow(missing_docs)]
extern "C" {
    pub fn erallm_cuda_engine_create_v5(
        view: *const ErallmCudaBundleView,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut ErallmCudaEngine;

    pub fn erallm_cuda_engine_destroy(eng: *mut ErallmCudaEngine);

    pub fn erallm_cuda_engine_reset(
        eng: *mut ErallmCudaEngine,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_prefill(
        eng: *mut ErallmCudaEngine,
        token_ids: *const u32,
        n_tokens: usize,
        out_next_token: *mut u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_decode_step(
        eng: *mut ErallmCudaEngine,
        token_id: u32,
        out_next_token: *mut u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_prefill_logits(
        eng: *mut ErallmCudaEngine,
        token_ids: *const u32,
        n_tokens: usize,
        out_logits: *mut f32,
        logits_len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_decode_step_logits(
        eng: *mut ErallmCudaEngine,
        token_id: u32,
        out_logits: *mut f32,
        logits_len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_memory_stats(
        eng: *const ErallmCudaEngine,
        out_stats: *mut ErallmCudaMemStats,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_probit_stats(
        eng: *mut ErallmCudaEngine,
        out_stats: *mut ErallmCudaProbitStats,
        reset: i32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_vocab_size(eng: *const ErallmCudaEngine) -> i32;

    pub fn erallm_cuda_has_mtp(eng: *const ErallmCudaEngine) -> i32;

    pub fn erallm_cuda_mtp_max_drafts(eng: *const ErallmCudaEngine) -> i32;

    pub fn erallm_cuda_verify_step(
        eng: *mut ErallmCudaEngine,
        cand_tokens: *const u32,
        n_cand: usize,
        out_greedy_tokens: *mut u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_verify_step_logits(
        eng: *mut ErallmCudaEngine,
        cand_tokens: *const u32,
        n_cand: usize,
        out_logits: *mut f32,
        logits_len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_spec_commit_and_draft(
        eng: *mut ErallmCudaEngine,
        accepted_count: usize,
        accepted_greedy: *const u32,
        want_drafts: usize,
        out_drafts: *mut u32,
        out_probs: *mut f32,
        out_drafts_len: *mut usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_mtp_draft_initial(
        eng: *mut ErallmCudaEngine,
        anchor_token: u32,
        want_drafts: usize,
        out_drafts: *mut u32,
        out_probs: *mut f32,
        out_drafts_len: *mut usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_flush_spec(
        eng: *mut ErallmCudaEngine,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_prefix_snapshot_create(
        eng: *mut ErallmCudaEngine,
        last_next_token: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut ErallmCudaPrefixSnapshot;

    pub fn erallm_cuda_prefix_snapshot_restore(
        eng: *mut ErallmCudaEngine,
        snap: *const ErallmCudaPrefixSnapshot,
        out_last_next_token: *mut u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn erallm_cuda_prefix_snapshot_bytes(snap: *const ErallmCudaPrefixSnapshot) -> usize;

    pub fn erallm_cuda_prefix_snapshot_destroy(snap: *mut ErallmCudaPrefixSnapshot);
}
