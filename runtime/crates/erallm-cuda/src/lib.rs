//! L2 CUDA adapter wrapping the native C-ABI contract in `csrc/include/erallm_cuda.h`
//! behind the narrow [`erallm_runtime::StepDevice`] and [`erallm_runtime::BackendFactory`] seams.
//!
//! All checkpoint parsing, safetensors bounds validation, YaRN RoPE generation, embedding lookup,
//! and `Q4PLES1\0` PLE decoding are unified in Rust L1 [`erallm_assets`] and passed into
//! `liberallm_cuda.a` via zero-copy [`ErallmCudaBundleView`] + panic-safe host callbacks.
//!
//! When built without `--features cuda` (default on macOS and CPU-only CI), compiles cleanly
//! with `factory().is_available() == false` and returns [`erallm_runtime::RuntimeError::BackendUnavailable`].

pub mod bundle;
#[cfg(test)]
mod bundle_tests;
mod callbacks;
#[cfg(feature = "cuda")]
mod device;
pub mod ffi;
mod moe_layout;
#[cfg(test)]
mod moe_layout_tests;
pub mod probit;
mod spec_runtime;
#[cfg(test)]
mod tests;

pub use bundle::CheckpointBundle;
use erallm_assets::ple::{PLE_HEADS_PER_NGRAM, PLE_NGRAM_SIZE, PLE_NUM_HEADS};
use erallm_runtime::{
    BackendDiagnostics, BackendFactory, BackendLoadSpec, ModelConfig, Result, RuntimeError,
    StepDevice,
};
use erallm_runtime::{CheckpointMeta, QuantHint};

#[cfg(feature = "cuda")]
pub use device::CudaStepDevice;
pub use ffi::{
    decode_c_err_buf, dtype_name_to_cuda, ErallmCudaBundleView, ErallmCudaEngine,
    ErallmCudaMemStats, ErallmCudaModelConfig, ErallmCudaQuantHint, ErallmCudaTensorView,
    ErallmEmbedLookupBf16Fn, ErallmPleStepBatchBf16Fn, ERALLM_CUDA_DTYPE_BF16,
    ERALLM_CUDA_DTYPE_F16, ERALLM_CUDA_DTYPE_F32, ERALLM_CUDA_DTYPE_I32, ERALLM_CUDA_DTYPE_I64,
    ERALLM_CUDA_DTYPE_U16, ERALLM_CUDA_DTYPE_U32, ERALLM_CUDA_DTYPE_U8,
};

#[cfg(any(feature = "cuda", test))]
pub(crate) use callbacks::HostCallbackState;
#[cfg(feature = "cuda")]
pub(crate) use callbacks::OwnedBundleViewBuffers;
#[cfg(test)]
pub(crate) use callbacks::{
    rust_embed_lookup_bf16, rust_ple_step_batch_bf16, validate_checkpoint_tensor_name,
};
pub use spec_runtime::notify_cuda_contention_epoch;

/// Single-GPU CUDA router shared-memory limit (`k_router_gemv_topk_shared` `s_logits[256]`).
pub const MAX_CUDA_EXPERTS: usize = 256;
/// Single-GPU CUDA QSA/indexer shared-memory head-dim limit (`<= 256`).
pub const MAX_CUDA_HEAD_DIM: usize = 256;

/// Whether this build was compiled with `--features cuda`.
pub const fn cuda_feature_enabled() -> bool {
    cfg!(feature = "cuda")
}

pub(crate) fn to_i32(val: usize, field: &str) -> Result<i32> {
    i32::try_from(val)
        .map_err(|_| RuntimeError::Config(format!("CUDA config {field}={val} overflows i32")))
}

/// Maximum tokens processed per batched CUDA prefill chunk (mirrors `erallm::MAX_PREFILL_CHUNK`).
const MAX_PREFILL_CHUNK: usize = 2048;
/// Maximum bucketed MoE token-expert assignments per prefill launch (`erallm::MAX_MOE_BM_TOKENS`).
const MAX_MOE_BM_TOKENS: usize = 8192;
/// CUDA hardware `grid.y`/`grid.z` upper bound (`erallm::MAX_CUDA_GRID_YZ`).
const MAX_CUDA_GRID_YZ: usize = 65_535;
/// Maximum `hidden_size` / `moe_intermediate_size` fitting inside default 48 KiB block shared mem.
const MAX_CUDA_MOE_SMEM_DIM: usize = 12_160;
/// Maximum `hc_lowrank` fitting inside `k_hc_up_mix_a8` static `s_mix[1024]`.
const MAX_CUDA_HC_LOWRANK: usize = 1024;

fn checked_pos_i32_mul(a: usize, b: usize, field: &str) -> Result<usize> {
    let prod = (a as u128).saturating_mul(b as u128);
    if prod == 0 || prod > i32::MAX as u128 {
        return Err(RuntimeError::Config(format!(
            "CUDA derived dimension overflow in {field} ({a} * {b})"
        )));
    }
    Ok(prod as usize)
}

fn checked_pos_i32_add(a: usize, b: usize, field: &str) -> Result<usize> {
    let sum = (a as u128).saturating_add(b as u128);
    if sum > i32::MAX as u128 {
        return Err(RuntimeError::Config(format!(
            "CUDA derived dimension overflow in {field} ({a} + {b})"
        )));
    }
    Ok(sum as usize)
}

fn checked_alloc_elems_bytes(a: usize, b: usize, elem_bytes: usize, field: &str) -> Result<usize> {
    let elems = a.checked_mul(b).ok_or_else(|| {
        RuntimeError::Config(format!("CUDA derived element count overflow in {field}"))
    })?;
    let _ = elems.checked_mul(elem_bytes).ok_or_else(|| {
        RuntimeError::Config(format!("CUDA derived byte size overflow in {field}"))
    })?;
    Ok(elems)
}

fn require_mult_128(val: usize, field: &str) -> Result<()> {
    if val == 0 || !val.is_multiple_of(128) {
        return Err(RuntimeError::Config(format!(
            "CUDA STQ GEMV requires {field}={val} to be a positive multiple of 128"
        )));
    }
    Ok(())
}

fn validate_cuda_quant_hints(
    default_quant: QuantHint,
    quant_overrides: Option<&std::collections::HashMap<String, QuantHint>>,
) -> Result<()> {
    let check_hint = |hint: QuantHint, label: &str| -> Result<()> {
        if (hint.bits != 4 && hint.bits != 8) || hint.group_size == 0 {
            return Err(RuntimeError::Config(format!(
                "invalid CUDA affine quantization hint for {label}: bits={} group_size={}",
                hint.bits, hint.group_size
            )));
        }
        if i32::try_from(hint.bits).is_err() {
            return Err(RuntimeError::Config(format!(
                "CUDA config {label}.bits={} overflows i32",
                hint.bits
            )));
        }
        if i32::try_from(hint.group_size).is_err() {
            return Err(RuntimeError::Config(format!(
                "CUDA config {label}.group_size={} overflows i32",
                hint.group_size
            )));
        }
        Ok(())
    };
    check_hint(default_quant, "default_quant")?;
    if let Some(overrides) = quant_overrides {
        for (name, &hint) in overrides {
            if name.is_empty() || name.as_bytes().contains(&0) {
                return Err(RuntimeError::Config(format!(
                    "invalid CUDA quant_override key '{name}'"
                )));
            }
            check_hint(hint, name)?;
        }
    }
    Ok(())
}

fn validate_cuda_single_ple(cfg: &ModelConfig) -> Result<bool> {
    // Constant-space scan: reject any second distinct in-range PLE layer without allocating O(num_layers)
    // and report only the first two conflicting IDs so diagnostic space is O(1).
    let mut first_ple: Option<usize> = None;
    for &pid in &cfg.ple_layer_ids {
        if pid >= 1 && pid <= cfg.num_layers {
            match first_ple {
                None => first_ple = Some(pid),
                Some(prev) if prev == pid => {}
                Some(prev) => {
                    return Err(RuntimeError::Config(format!(
                        "CUDA engine supports at most 1 PLE layer, got conflicting layers {prev} and {pid}"
                    )));
                }
            }
        }
    }
    Ok(first_ple.is_some())
}

pub(crate) fn validate_cuda_ple_hash_geometry(cfg: &ModelConfig, ngram_size: usize) -> Result<()> {
    // `ModelConfig::from_topology_json` derives `ple_heads = (ngram_size - 1) * heads_per_ngram`,
    // so requiring `ngram_size == 3` and `ple_heads == 16` uniquely enforces `3 x 8` hashing.
    if ngram_size != PLE_NGRAM_SIZE || cfg.ple_heads != PLE_NUM_HEADS {
        return Err(RuntimeError::Config(format!(
            "CUDA PLE requires ngram_size={PLE_NGRAM_SIZE} and heads_per_ngram={PLE_HEADS_PER_NGRAM} (ple_heads={PLE_NUM_HEADS}), got ngram_size={ngram_size}, ple_heads={}",
            cfg.ple_heads
        )));
    }
    Ok(())
}

fn validate_cuda_i32_fields_and_derived_dims(
    cfg: &ModelConfig,
    ngram_size: usize,
    max_seq: i32,
) -> Result<()> {
    let rot_dim = cfg.rope.rot_dim();
    for (val, name) in [
        (cfg.num_layers, "num_layers"),
        (cfg.hidden_size, "hidden_size"),
        (cfg.hc_count, "hc_count"),
        (cfg.hc_lowrank, "hc_lowrank"),
        (cfg.moe_intermediate_size, "moe_intermediate_size"),
        (cfg.num_experts, "num_experts"),
        (cfg.top_k, "top_k"),
        (cfg.gdn_key_heads, "gdn_key_heads"),
        (cfg.gdn_value_heads, "gdn_value_heads"),
        (cfg.gdn_key_head_dim, "gdn_key_head_dim"),
        (cfg.gdn_value_head_dim, "gdn_value_head_dim"),
        (cfg.gdn_conv_kernel, "gdn_conv_kernel"),
        (cfg.qsa_q_heads, "qsa_q_heads"),
        (cfg.qsa_kv_heads, "qsa_kv_heads"),
        (cfg.qsa_head_dim, "qsa_head_dim"),
        (rot_dim, "rot_dim"),
        (cfg.idx_num_heads, "idx_num_heads"),
        (cfg.idx_kv_heads, "idx_kv_heads"),
        (cfg.idx_head_dim, "idx_head_dim"),
        (cfg.idx_compress_ratio, "idx_compress_ratio"),
        (cfg.idx_budget, "idx_budget"),
        (cfg.ple_conv_kernel, "ple_conv_kernel"),
        (ngram_size, "ngram_size"),
        (cfg.ple_dim, "ple_dim"),
        (cfg.vocab, "vocab"),
    ] {
        let _ = to_i32(val, name)?;
    }

    let h_dim = checked_pos_i32_mul(cfg.hc_count, cfg.hidden_size, "h_dim")?;
    let gdn_key_dim = checked_pos_i32_mul(cfg.gdn_key_heads, cfg.gdn_key_head_dim, "gdn_key_dim")?;
    let gdn_val_dim =
        checked_pos_i32_mul(cfg.gdn_value_heads, cfg.gdn_value_head_dim, "gdn_val_dim")?;
    let gdn_conv_dim = checked_pos_i32_add(
        checked_pos_i32_mul(2, gdn_key_dim, "2*gdn_key_dim")?,
        gdn_val_dim,
        "gdn_conv_dim",
    )?;
    let _gdn_in_n = checked_pos_i32_add(gdn_conv_dim, gdn_val_dim, "gdn_in_n")?;
    let qsa_o_dim = checked_pos_i32_mul(cfg.qsa_q_heads, cfg.qsa_head_dim, "qsa_o_dim")?;
    let qsa_q_dim = checked_pos_i32_mul(2, qsa_o_dim, "qsa_q_dim")?;
    let qsa_kv_dim = checked_pos_i32_mul(cfg.qsa_kv_heads, cfg.qsa_head_dim, "qsa_kv_dim")?;
    let _idx_q_dim = checked_pos_i32_mul(cfg.idx_num_heads, cfg.idx_head_dim, "idx_q_dim")?;
    let idx_tot_h = checked_pos_i32_add(cfg.idx_num_heads, cfg.idx_kv_heads, "idx_nh+idx_nkv")?;
    let idx_qk_dim = checked_pos_i32_mul(idx_tot_h, cfg.idx_head_dim, "idx_qk_dim")?;
    let _qsa_in_n = checked_pos_i32_add(
        checked_pos_i32_add(
            qsa_q_dim,
            checked_pos_i32_mul(2, qsa_kv_dim, "2*qsa_kv_dim")?,
            "qsa_q+2kv",
        )?,
        idx_qk_dim,
        "qsa_in_n",
    )?;
    let ple_hist_len = checked_pos_i32_mul(cfg.ple_conv_kernel - 1, ngram_size, "ple_hist_len")?;

    for (val, name) in [
        (cfg.hidden_size, "hidden_size"),
        (cfg.moe_intermediate_size, "moe_intermediate_size"),
        (cfg.vocab, "vocab"),
        (gdn_conv_dim, "gdn_conv_dim"),
        (gdn_val_dim, "gdn_val_dim"),
        (qsa_q_dim, "qsa_q_dim"),
        (qsa_kv_dim, "qsa_kv_dim"),
        (qsa_o_dim, "qsa_o_dim"),
        (idx_qk_dim, "idx_qk_dim"),
    ] {
        require_mult_128(val, name)?;
    }

    validate_cuda_prefill_and_alloc_extents(
        cfg,
        max_seq,
        h_dim,
        gdn_conv_dim,
        gdn_val_dim,
        qsa_q_dim,
        qsa_kv_dim,
        qsa_o_dim,
        idx_qk_dim,
        ple_hist_len,
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_cuda_prefill_and_alloc_extents(
    cfg: &ModelConfig,
    max_seq: i32,
    h_dim: usize,
    gdn_conv_dim: usize,
    gdn_val_dim: usize,
    qsa_q_dim: usize,
    qsa_kv_dim: usize,
    qsa_o_dim: usize,
    idx_qk_dim: usize,
    ple_hist_len: usize,
) -> Result<()> {
    // CUDA hardware grid.y/grid.z (<= 65535) and default 48 KiB block shared-memory bounds.
    if cfg.hidden_size > MAX_CUDA_MOE_SMEM_DIM {
        return Err(RuntimeError::Config(format!(
            "CUDA hidden_size={} exceeds 48 KiB MoE shared-memory bound (<= {MAX_CUDA_MOE_SMEM_DIM})",
            cfg.hidden_size
        )));
    }
    if cfg.moe_intermediate_size > MAX_CUDA_MOE_SMEM_DIM {
        return Err(RuntimeError::Config(format!(
            "CUDA moe_intermediate_size={} exceeds 48 KiB MoE shared-memory bound (<= {MAX_CUDA_MOE_SMEM_DIM})",
            cfg.moe_intermediate_size
        )));
    }
    if cfg.hc_lowrank > MAX_CUDA_HC_LOWRANK {
        return Err(RuntimeError::Config(format!(
            "CUDA hc_lowrank={} exceeds HC shared-memory bound (<= {MAX_CUDA_HC_LOWRANK})",
            cfg.hc_lowrank
        )));
    }
    if cfg.gdn_value_head_dim.div_ceil(16) > MAX_CUDA_GRID_YZ {
        return Err(RuntimeError::Config(format!(
            "CUDA gdn_value_head_dim={} exceeds GDN grid.y limit (ceil(dv/16) <= {MAX_CUDA_GRID_YZ})",
            cfg.gdn_value_head_dim
        )));
    }
    if (cfg.qsa_q_heads as u128) + (cfg.qsa_kv_heads as u128) + 1 > MAX_CUDA_GRID_YZ as u128 {
        return Err(RuntimeError::Config(format!(
            "CUDA QSA heads nq={} nkv={} exceed prefill grid.y limit (nq+nkv+1 <= {MAX_CUDA_GRID_YZ})",
            cfg.qsa_q_heads, cfg.qsa_kv_heads
        )));
    }
    if cfg.idx_num_heads > MAX_CUDA_GRID_YZ {
        return Err(RuntimeError::Config(format!(
            "CUDA idx_num_heads={} exceeds prefill grid.y limit (<= {MAX_CUDA_GRID_YZ})",
            cfg.idx_num_heads
        )));
    }

    // Prefill launch counts (every 32-bit `T * dim` / tile / HC launch must fit in i32) & bytes.
    let max_t = (max_seq as usize).min(MAX_PREFILL_CHUNK);
    let moe_bmm_bucket = cfg.num_experts.clamp(1, 64);
    let _ = checked_pos_i32_mul(max_t, cfg.hc_lowrank, "prefill T*hc_lr")?;
    let _ = checked_pos_i32_mul(max_t, cfg.hc_count, "prefill T*hc")?;
    let _ = checked_pos_i32_mul(max_t, cfg.ple_dim, "prefill T*ple_dim")?;
    let _ = checked_pos_i32_mul(max_t, cfg.moe_intermediate_size, "prefill T*moe_i")?;
    let _ = checked_pos_i32_mul(max_t, h_dim, "prefill T*h_dim")?;
    let _ = checked_pos_i32_mul(max_t, cfg.num_experts, "prefill T*ne")?;
    let max_t_topk = checked_pos_i32_mul(max_t, cfg.top_k, "prefill T*topk")?;
    let _ = checked_pos_i32_mul(max_t, gdn_conv_dim, "prefill T*gdn_conv_dim")?;
    let _ = checked_pos_i32_mul(max_t, qsa_q_dim, "prefill T*qsa_q_dim")?;
    let _ = checked_pos_i32_mul(max_t, idx_qk_dim, "prefill T*idx_qk_dim")?;
    let _ = checked_pos_i32_mul(max_t, cfg.vocab >> 7, "prefill T*(vocab>>7)")?;
    let _ = checked_pos_i32_mul(h_dim, cfg.hc_lowrank, "hc_dequant h_dim*hc_lr")?;
    let _ = checked_pos_i32_mul(cfg.hidden_size >> 4, gdn_conv_dim >> 4, "unpack d*gdn_conv")?;
    let _ = checked_pos_i32_mul(cfg.hidden_size >> 4, qsa_q_dim >> 4, "unpack d*qsa_q")?;
    let _ = checked_pos_i32_mul(cfg.hidden_size >> 4, idx_qk_dim >> 4, "unpack d*idx_qk")?;
    let _ = checked_pos_i32_mul(cfg.hidden_size >> 4, cfg.vocab >> 4, "unpack d*vocab")?;
    let moe_tiles = checked_pos_i32_mul(
        cfg.hidden_size >> 4,
        cfg.moe_intermediate_size >> 4,
        "unpack d*moe_i",
    )?;
    let _ = checked_pos_i32_mul(moe_bmm_bucket, moe_tiles, "unpack moe_bucket")?;

    let _ = checked_alloc_elems_bytes(h_dim, ple_hist_len, 4, "ple_conv_state")?;
    let _ = checked_alloc_elems_bytes(max_seq as usize, qsa_kv_dim, 2, "qsa_kv_cache")?;
    let _ = checked_alloc_elems_bytes(gdn_val_dim, cfg.gdn_key_head_dim, 4, "gdn_state")?;
    let _ = checked_alloc_elems_bytes(gdn_conv_dim, cfg.gdn_conv_kernel - 1, 4, "gdn_conv_state")?;
    let _ = checked_alloc_elems_bytes(qsa_o_dim, 32, 4, "qsa_part_out")?;
    let _ = checked_alloc_elems_bytes(h_dim, cfg.hc_lowrank, 2, "hc_dequant_scratch")?;
    let _ = checked_alloc_elems_bytes(cfg.hidden_size, cfg.vocab, 2, "lm_head")?;
    let _ = checked_alloc_elems_bytes(max_t, gdn_conv_dim, 4, "prefill_gdn_qkv")?;
    let _ = checked_alloc_elems_bytes(max_t, qsa_q_dim, 4, "prefill_qsa_q")?;
    let _ = checked_alloc_elems_bytes(max_t, idx_qk_dim, 4, "prefill_idx_qk")?;
    let _ = checked_alloc_elems_bytes(max_t_topk, cfg.hidden_size, 4, "prefill_moe_slots")?;
    let _ = checked_alloc_elems_bytes(MAX_MOE_BM_TOKENS, cfg.hidden_size, 2, "prefill_moe_bm_d")?;
    let _ = checked_alloc_elems_bytes(
        MAX_MOE_BM_TOKENS,
        cfg.moe_intermediate_size,
        2,
        "prefill_moe_bm_i",
    )?;
    let _ = checked_alloc_elems_bytes(cfg.hidden_size, gdn_conv_dim, 2, "prefill_v_gdn_in")?;
    let _ = checked_alloc_elems_bytes(gdn_val_dim, cfg.hidden_size, 2, "prefill_v_gdn_out")?;
    let _ = checked_alloc_elems_bytes(cfg.hidden_size, qsa_q_dim, 2, "prefill_v_qsa_q")?;
    let d_moe_i =
        checked_alloc_elems_bytes(cfg.hidden_size, cfg.moe_intermediate_size, 2, "d*moe_i")?;
    let _ = checked_alloc_elems_bytes(moe_bmm_bucket, d_moe_i, 2, "prefill_v_moe")?;
    Ok(())
}

fn validate_cuda_limits_borrowed(
    cfg: &ModelConfig,
    ngram_size: usize,
    default_quant: QuantHint,
    quant_overrides: Option<&std::collections::HashMap<String, QuantHint>>,
    max_seq: i32,
    device_id: i32,
) -> Result<()> {
    if max_seq <= 0 {
        return Err(RuntimeError::InvalidInput(format!(
            "CUDA max_seq must be > 0, got {max_seq}"
        )));
    }
    if device_id < 0 {
        return Err(RuntimeError::InvalidInput(format!(
            "CUDA device_id must be >= 0, got {device_id}"
        )));
    }
    if cfg.num_layers == 0
        || cfg.hc_count != 4
        || cfg.hc_lowrank == 0
        || !cfg.hc_lowrank.is_multiple_of(64)
    {
        return Err(RuntimeError::Config(format!(
            "CUDA requires num_layers > 0, hc_count == 4, hc_lowrank positive mult of 64 (got {}/{}/{})",
            cfg.num_layers, cfg.hc_count, cfg.hc_lowrank
        )));
    }
    if cfg.num_experts == 0 || cfg.num_experts > MAX_CUDA_EXPERTS {
        return Err(RuntimeError::Config(format!(
            "CUDA single-GPU router supports 1..={MAX_CUDA_EXPERTS} experts, got num_experts={} (model_type={})",
            cfg.num_experts, cfg.model_type
        )));
    }
    // The CUDA loader sizes the shared expert with `moe_intermediate_size`.
    if cfg.shared_intermediate_size != cfg.moe_intermediate_size {
        return Err(RuntimeError::Config(format!(
            "CUDA requires shared_expert_intermediate_size == moe_intermediate_size (got {} vs {})",
            cfg.shared_intermediate_size, cfg.moe_intermediate_size
        )));
    }
    if cfg.top_k == 0 || cfg.top_k > cfg.num_experts || cfg.top_k > 16 {
        return Err(RuntimeError::Config(format!(
            "CUDA router top_k={} out of range 1..=min(16, num_experts={})",
            cfg.top_k, cfg.num_experts
        )));
    }
    if cfg.gdn_key_heads == 0
        || cfg.gdn_value_heads == 0
        || !cfg.gdn_value_heads.is_multiple_of(cfg.gdn_key_heads)
        || (cfg.gdn_key_head_dim != 64 && cfg.gdn_key_head_dim != 128)
        || cfg.gdn_value_head_dim == 0
        || !cfg.gdn_value_head_dim.is_multiple_of(32)
        || cfg.gdn_conv_kernel < 2
    {
        return Err(RuntimeError::Config(format!(
            "CUDA GDN config unsupported: nk={} nv={} dk={} dv={} ck={}",
            cfg.gdn_key_heads,
            cfg.gdn_value_heads,
            cfg.gdn_key_head_dim,
            cfg.gdn_value_head_dim,
            cfg.gdn_conv_kernel
        )));
    }
    if cfg.qsa_q_heads == 0
        || cfg.qsa_kv_heads == 0
        || !cfg.qsa_q_heads.is_multiple_of(cfg.qsa_kv_heads)
        || cfg.qsa_head_dim == 0
        || cfg.qsa_head_dim > MAX_CUDA_HEAD_DIM
    {
        return Err(RuntimeError::Config(format!(
            "CUDA QSA config unsupported: nq={} nkv={} head_dim={} (max {MAX_CUDA_HEAD_DIM})",
            cfg.qsa_q_heads, cfg.qsa_kv_heads, cfg.qsa_head_dim
        )));
    }
    let rot_dim = cfg.rope.rot_dim();
    if rot_dim == 0 || !rot_dim.is_multiple_of(2) || rot_dim > cfg.qsa_head_dim {
        return Err(RuntimeError::Config(format!(
            "CUDA QSA rot_dim={rot_dim} must be positive even and <= head_dim={}",
            cfg.qsa_head_dim
        )));
    }
    if cfg.idx_head_dim == 0
        || cfg.idx_head_dim > MAX_CUDA_HEAD_DIM
        || !cfg.idx_head_dim.is_multiple_of(2)
    {
        return Err(RuntimeError::Config(format!(
            "CUDA indexer head_dim={} out of shared-memory bounds (positive even <= {MAX_CUDA_HEAD_DIM})",
            cfg.idx_head_dim
        )));
    }
    if cfg.idx_kv_heads != 1 || cfg.idx_num_heads == 0 {
        return Err(RuntimeError::Config(format!(
            "CUDA indexer requires idx_num_heads > 0 and idx_kv_heads == 1, got {}/{}",
            cfg.idx_num_heads, cfg.idx_kv_heads
        )));
    }
    if cfg.idx_compress_ratio == 0
        || cfg.idx_budget == 0
        || !cfg.idx_budget.is_multiple_of(cfg.idx_compress_ratio)
    {
        return Err(RuntimeError::Config(format!(
            "invalid QSA indexer budget={} / compress_ratio={}",
            cfg.idx_budget, cfg.idx_compress_ratio
        )));
    }
    if cfg.ple_conv_kernel < 2 || ngram_size == 0 || cfg.ple_dim == 0 || cfg.vocab == 0 {
        return Err(RuntimeError::Config(
            "invalid PLE geometry or zero vocab_size for CUDA".into(),
        ));
    }
    if validate_cuda_single_ple(cfg)? {
        validate_cuda_ple_hash_geometry(cfg, ngram_size)?;
    }
    if !cfg.rms_norm_eps.is_finite() || cfg.rms_norm_eps < 0.0 {
        return Err(RuntimeError::Config(
            "rms_norm_eps must be finite and >= 0".into(),
        ));
    }
    validate_cuda_quant_hints(default_quant, quant_overrides)?;
    validate_cuda_i32_fields_and_derived_dims(cfg, ngram_size, max_seq)
}

/// Eagerly validate ALL config-only CUDA kernel limits (model geometry, PLE dilation, quantization
/// hints, and prefill/buffer representability) on ONE parsed [`CheckpointMeta`] snapshot before
/// opening shards, copying host weights, or touching any CUDA device.
pub fn validate_cuda_bundle_meta_limits(
    meta: &CheckpointMeta,
    max_seq: i32,
    device_id: i32,
) -> Result<()> {
    validate_cuda_limits_borrowed(
        &meta.config,
        meta.ngram_size,
        meta.default_quant,
        Some(&meta.quant_overrides),
        max_seq,
        device_id,
    )
}

/// Eagerly validate CUDA kernel limits against a standalone [`ModelConfig`] (using default
/// `ngram_size = 3` and default quantization hint) with zero auxiliary allocations.
pub fn validate_cuda_model_limits(cfg: &ModelConfig, max_seq: i32, device_id: i32) -> Result<()> {
    validate_cuda_limits_borrowed(cfg, 3, QuantHint::default(), None, max_seq, device_id)
}

/// Build an [`ErallmCudaModelConfig`] from a validated [`CheckpointBundle`].
pub fn build_cuda_model_config(
    bundle: &CheckpointBundle,
    max_seq: i32,
    device_id: i32,
    ple_weight_scale: f32,
    host_ram_ple_embed_bytes: u64,
) -> Result<ErallmCudaModelConfig> {
    let cfg = bundle.config();
    let dq = bundle.default_quant();
    validate_cuda_limits_borrowed(
        cfg,
        bundle.ngram_size(),
        dq,
        Some(bundle.quant_overrides()),
        max_seq,
        device_id,
    )?;
    Ok(ErallmCudaModelConfig {
        num_hidden_layers: to_i32(cfg.num_layers, "num_layers")?,
        hidden_size: to_i32(cfg.hidden_size, "hidden_size")?,
        hc_count: to_i32(cfg.hc_count, "hc_count")?,
        hc_lowrank: to_i32(cfg.hc_lowrank, "hc_lowrank")?,
        moe_intermediate_size: to_i32(cfg.moe_intermediate_size, "moe_intermediate_size")?,
        num_experts: to_i32(cfg.num_experts, "num_experts")?,
        num_experts_per_tok: to_i32(cfg.top_k, "top_k")?,
        norm_topk_prob: i32::from(bundle.norm_topk_prob()),
        rms_norm_eps: cfg.rms_norm_eps,
        ple_weight_scale,
        linear_num_key_heads: to_i32(cfg.gdn_key_heads, "gdn_key_heads")?,
        linear_num_value_heads: to_i32(cfg.gdn_value_heads, "gdn_value_heads")?,
        linear_key_head_dim: to_i32(cfg.gdn_key_head_dim, "gdn_key_head_dim")?,
        linear_value_head_dim: to_i32(cfg.gdn_value_head_dim, "gdn_value_head_dim")?,
        linear_conv_kernel_dim: to_i32(cfg.gdn_conv_kernel, "gdn_conv_kernel")?,
        num_attention_heads: to_i32(cfg.qsa_q_heads, "qsa_q_heads")?,
        num_key_value_heads: to_i32(cfg.qsa_kv_heads, "qsa_kv_heads")?,
        head_dim: to_i32(cfg.qsa_head_dim, "qsa_head_dim")?,
        rot_dim: to_i32(cfg.rope.rot_dim(), "rot_dim")?,
        indexer_n_heads: to_i32(cfg.idx_num_heads, "idx_num_heads")?,
        indexer_kv_heads: to_i32(cfg.idx_kv_heads, "idx_kv_heads")?,
        indexer_head_dim: to_i32(cfg.idx_head_dim, "idx_head_dim")?,
        indexer_compress_ratio: to_i32(cfg.idx_compress_ratio, "idx_compress_ratio")?,
        indexer_budget: to_i32(cfg.idx_budget, "idx_budget")?,
        ple_conv_kernel_size: to_i32(cfg.ple_conv_kernel, "ple_conv_kernel")?,
        ple_dilation: to_i32(bundle.ngram_size(), "ngram_size")?,
        ple_embed_dim: to_i32(cfg.ple_dim, "ple_dim")?,
        vocab_size: to_i32(cfg.vocab, "vocab")?,
        max_seq,
        device_id,
        default_quant_bits: to_i32(dq.bits, "default_quant_bits")?,
        default_quant_group_size: to_i32(dq.group_size, "default_quant_group_size")?,
        host_ram_ple_embed_bytes,
        norm_zero_centred: i32::from(bundle.norm_zero_centred()),
        reserved_cfg: 0,
    })
}

struct CudaBackendFactory;

impl BackendFactory for CudaBackendFactory {
    fn id(&self) -> &'static str {
        "cuda"
    }

    fn priority(&self) -> u8 {
        100
    }

    fn is_available(&self) -> bool {
        cuda_feature_enabled()
    }

    fn open(&self, spec: &BackendLoadSpec) -> Result<Box<dyn StepDevice>> {
        #[cfg(feature = "cuda")]
        {
            Ok(Box::new(CudaStepDevice::open(spec)?))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = spec;
            Err(RuntimeError::BackendUnavailable {
                backend: "cuda".into(),
                reason: "erallm-cuda compiled without `--features cuda` (install with `cargo install --locked erallm --features cuda`, or build from source with `cargo build --locked --release -p erallm --features cuda`; set `CUDA_ARCH=sm_XX` for non-RTX-4090 GPUs)".into(),
            })
        }
    }

    fn diagnose(&self) -> BackendDiagnostics {
        let mut diag = BackendDiagnostics::default();
        diag.details
            .insert("cuda_feature".into(), cuda_feature_enabled().to_string());
        diag
    }
}

/// Construct the pluggable [`BackendFactory`] for `erallm-cuda`.
pub fn factory() -> Box<dyn BackendFactory> {
    Box::new(CudaBackendFactory)
}
