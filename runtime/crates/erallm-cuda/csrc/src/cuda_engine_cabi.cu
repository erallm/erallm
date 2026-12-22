// C-ABI Error Formatter, 0-GPU Input Validators, Engine Destroy (device-verified, deferred teardown), & Exported C
// Entrypoints (create: `cuda_engine_load.cu`; reset / step: `cuda_engine_cabi_step.cu`).
// clang-format off
#include "cuda_engine_state.h"
#include "cuda_engine_spec.h"
#include "verify_moe_contract.h"
#include "wave6_teardown.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif
// clang-format on

namespace erallm {

void clear_c_err(char* err_buf, size_t err_cap) noexcept {
  if (err_buf != nullptr && err_cap > 0u) {
    err_buf[0] = '\0';
  }
}

// Consumes the thread-local device-restore-failure flag on EVERY call (also with a null / zero-capacity buffer).
void write_c_err(char* err_buf, size_t err_cap, const char* msg) noexcept {
  w6guard::format_c_err(err_buf, err_cap, msg);
}

void validate_cuda_bundle_view(const ErallmCudaBundleView* view) {
  if (view == nullptr) {
    throw std::runtime_error("ErallmCudaBundleView is null");
  }
  if (view->mtp_enabled != 0 && view->mtp_enabled != 1) {
    throw std::runtime_error("mtp_enabled must be 0 or 1");
  }
  if (view->reserved_flags != 0) {
    throw std::runtime_error("reserved_flags must be 0");
  }
  const ErallmCudaModelConfig& c = view->config;
  if (c.norm_zero_centred != 0 && c.norm_zero_centred != 1) {
    throw std::runtime_error("norm_zero_centred must be 0 or 1");
  }
  if (c.reserved_cfg != 0) {
    throw std::runtime_error("ErallmCudaModelConfig.reserved_cfg must be 0");
  }
  if (c.max_seq <= 0) {
    throw std::runtime_error("max_seq must be > 0");
  }
  if (c.device_id < 0) {
    throw std::runtime_error("device_id must be >= 0");
  }
  if (c.num_hidden_layers <= 0) {
    throw std::runtime_error("num_hidden_layers must be > 0");
  }
  if (c.hidden_size <= 0 || (c.hidden_size % 128) != 0) {
    throw std::runtime_error("hidden_size must be a positive multiple of 128");
  }
  if (c.hc_count != 4) {
    throw std::runtime_error("hc_count must be 4");
  }
  if (c.hc_lowrank <= 0 || (c.hc_lowrank % 64) != 0) {
    throw std::runtime_error("hc_lowrank must be a positive multiple of 64");
  }
  if (c.moe_intermediate_size <= 0 || (c.moe_intermediate_size % 128) != 0) {
    throw std::runtime_error("moe_intermediate_size must be a positive multiple of 128");
  }
  if (c.num_experts <= 0 || static_cast<uint32_t>(c.num_experts) > MAX_CUDA_EXPERTS) {
    throw std::runtime_error("num_experts=" + std::to_string(c.num_experts) +
                             " unsupported on single-GPU CUDA router (requires 1..=256)");
  }
  if (c.num_experts_per_tok <= 0 || c.num_experts_per_tok > c.num_experts ||
      c.num_experts_per_tok > static_cast<int32_t>(vx::VX_MAX_ROUTED_TOPK)) {
    throw std::runtime_error("num_experts_per_tok out of range 1..=min(16, num_experts)");
  }
  if (c.linear_num_key_heads <= 0 || c.linear_num_value_heads <= 0 ||
      (c.linear_num_value_heads % c.linear_num_key_heads) != 0) {
    throw std::runtime_error("invalid GDN linear head counts");
  }
  if (c.linear_key_head_dim != 64 && c.linear_key_head_dim != 128) {
    throw std::runtime_error("linear_key_head_dim must be 64 or 128");
  }
  if (c.linear_value_head_dim <= 0 || (c.linear_value_head_dim % 32) != 0) {
    throw std::runtime_error("linear_value_head_dim must be a positive multiple of 32");
  }
  if (c.linear_conv_kernel_dim < 2) {
    throw std::runtime_error("linear_conv_kernel_dim must be >= 2");
  }
  if (c.num_attention_heads <= 0 || c.num_key_value_heads <= 0 ||
      (c.num_attention_heads % c.num_key_value_heads) != 0) {
    throw std::runtime_error("invalid QSA attention head counts");
  }
  if (c.head_dim <= 0 || static_cast<uint32_t>(c.head_dim) > MAX_CUDA_HEAD_DIM) {
    throw std::runtime_error("head_dim=" + std::to_string(c.head_dim) +
                             " out of CUDA smem bounds 1..=256");
  }
  if (c.rot_dim <= 0 || (c.rot_dim % 2) != 0 || c.rot_dim > c.head_dim) {
    throw std::runtime_error(
        "rot_dim=" + std::to_string(c.rot_dim) +
        " must be positive even and <= head_dim=" + std::to_string(c.head_dim));
  }
  if (c.indexer_n_heads <= 0 || c.indexer_kv_heads != 1) {
    throw std::runtime_error(
        "invalid QSA indexer head counts (requires indexer_n_heads > 0, indexer_kv_heads == 1)");
  }
  if (c.indexer_head_dim <= 0 || static_cast<uint32_t>(c.indexer_head_dim) > MAX_CUDA_HEAD_DIM ||
      (c.indexer_head_dim % 2) != 0) {
    throw std::runtime_error("indexer_head_dim=" + std::to_string(c.indexer_head_dim) +
                             " out of CUDA smem bounds (requires positive even <= 256)");
  }
  if (c.indexer_compress_ratio <= 0 || c.indexer_budget <= 0 ||
      (c.indexer_budget % c.indexer_compress_ratio) != 0) {
    throw std::runtime_error("invalid QSA indexer compress ratio / budget");
  }
  if (c.ple_conv_kernel_size < 2 || c.ple_dilation <= 0 || c.ple_embed_dim <= 0) {
    throw std::runtime_error("invalid PLE geometry in ErallmCudaModelConfig");
  }
  if (c.vocab_size <= 0) {
    throw std::runtime_error("vocab_size must be > 0");
  }
  (void)compute_checked_cuda_dims(c);
  if ((c.default_quant_bits != 4 && c.default_quant_bits != 8) || c.default_quant_group_size <= 0) {
    throw std::runtime_error("invalid default affine quantization parameters");
  }
  if (!std::isfinite(c.rms_norm_eps) || c.rms_norm_eps < 0.0f) {
    throw std::runtime_error("rms_norm_eps must be finite and >= 0");
  }
  if (!std::isfinite(c.ple_weight_scale) || c.ple_weight_scale <= 0.0f) {
    throw std::runtime_error("ple_weight_scale must be finite and > 0");
  }
  if (view->layer_is_linear == nullptr || view->layer_has_ple == nullptr) {
    throw std::runtime_error("layer_is_linear / layer_has_ple pointers must be non-null");
  }
  size_t expected_rope_len = 0u;
  if (!checked_mul_size(static_cast<size_t>(c.max_seq), static_cast<size_t>(c.rot_dim / 2),
                        expected_rope_len) ||
      view->rope_cos == nullptr || view->rope_sin == nullptr ||
      view->rope_len != expected_rope_len) {
    throw std::runtime_error("RoPE cos/sin table pointer or length mismatch");
  }
  if (view->tensors == nullptr || view->num_tensors == 0u) {
    throw std::runtime_error("ErallmCudaBundleView tensors array is null or empty");
  }
  if (view->num_quant_overrides > 0u && view->quant_overrides == nullptr) {
    throw std::runtime_error("ErallmCudaBundleView quant_overrides pointer is null");
  }
  if (view->embed_lookup_bf16 == nullptr) {
    throw std::runtime_error("ErallmCudaBundleView embed_lookup_bf16 callback is null");
  }
  uint32_t ple_layer_count = 0u;
  for (int32_t l = 0; l < c.num_hidden_layers; ++l) {
    if (view->layer_has_ple[l] != 0u) ++ple_layer_count;
  }
  if (ple_layer_count > 1u) {
    throw std::runtime_error("CUDA engine supports at most 1 PLE layer, got " +
                             std::to_string(ple_layer_count));
  }
  if (ple_layer_count > 0u && view->ple_step_batch_bf16 == nullptr) {
    throw std::runtime_error(
        "ErallmCudaBundleView ple_step_batch_bf16 callback is null for PLE model");
  }
  validate_probit_view(view);
}

void validate_probit_view(const ErallmCudaBundleView* view) {
  if (view->reserved_probit != 0u) throw std::runtime_error("reserved_probit must be 0");
  if (view->probit_sigmas == nullptr) {
    if (view->probit_num_sigmas != 0u || view->probit_tau != 0.0f || view->probit_flags != 0u ||
        view->probit_taper_lo != 0.0f) {
      throw std::runtime_error(
          "probit routing off requires probit_num_sigmas == 0, tau == 0, flags == 0, taper_lo == "
          "0");
    }
    return;
  }
  constexpr uint32_t kValidFlags =
      static_cast<uint32_t>(ERALLM_CUDA_PROBIT_FLAG_CHEAP | ERALLM_CUDA_PROBIT_FLAG_TAPER |
                            ERALLM_CUDA_PROBIT_FLAG_STATS | ERALLM_CUDA_PROBIT_FLAG_K10);
  if ((view->probit_flags & ~kValidFlags) != 0u) {
    throw std::runtime_error("probit_flags has unknown flag bits");
  }
  const bool k10 = (view->probit_flags & ERALLM_CUDA_PROBIT_FLAG_K10) != 0u;
  if (k10 && (view->probit_flags & ERALLM_CUDA_PROBIT_FLAG_CHEAP) != 0u) {
    throw std::runtime_error(
        "ERALLM_CUDA_PROBIT_FLAG_CHEAP and ERALLM_CUDA_PROBIT_FLAG_K10 are mutually exclusive");
  }
  const ErallmCudaModelConfig& c = view->config;
  if (view->probit_num_sigmas != static_cast<size_t>(c.num_hidden_layers)) {
    throw std::runtime_error("probit_sigmas has " + std::to_string(view->probit_num_sigmas) +
                             " entries, expected one per layer (" +
                             std::to_string(c.num_hidden_layers) + ")");
  }
  bool any_pos = false;
  for (size_t l = 0u; l < view->probit_num_sigmas; ++l) {
    const float s = view->probit_sigmas[l];
    if (!std::isfinite(s) || s < 0.0f) {
      throw std::runtime_error("probit_sigmas[" + std::to_string(l) + "] must be finite and >= 0");
    }
    any_pos = any_pos || s > 0.0f;
  }
  if (!any_pos) throw std::runtime_error("probit_sigmas needs at least one sigma > 0");
  if (!std::isfinite(view->probit_tau) || view->probit_tau <= 0.0f) {
    throw std::runtime_error("probit_tau must be finite and > 0");
  }
  if ((view->probit_flags & ERALLM_CUDA_PROBIT_FLAG_TAPER) != 0u) {
    if (!std::isfinite(view->probit_taper_lo) || view->probit_taper_lo < 0.0f ||
        !(view->probit_taper_lo < view->probit_tau)) {
      throw std::runtime_error("probit_taper_lo must be finite and in [0, probit_tau)");
    }
  } else if (view->probit_taper_lo != 0.0f) {
    throw std::runtime_error(
        "probit_taper_lo must be 0 when ERALLM_CUDA_PROBIT_FLAG_TAPER is clear");
  }
  const int32_t min_experts = k10 ? 10 : 9;
  if (c.num_experts_per_tok != 8 || c.norm_topk_prob != 1 || c.num_experts < min_experts ||
      static_cast<uint32_t>(c.num_experts) > MAX_CUDA_EXPERTS) {
    throw std::runtime_error(
        "probit routing requires top-k 8, norm_topk_prob, and " + std::to_string(min_experts) +
        "..=256 experts (got top-k " + std::to_string(c.num_experts_per_tok) + ", norm " +
        std::to_string(c.norm_topk_prob) + ", experts " + std::to_string(c.num_experts) + ")");
  }
}

ErallmCudaModelConfig runtime_model_config(const ErallmCudaBundleView* view) {
  ErallmCudaModelConfig c = view->config;
  if (view->probit_sigmas != nullptr) {
    c.num_experts_per_tok += ((view->probit_flags & ERALLM_CUDA_PROBIT_FLAG_K10) != 0u) ? 2 : 1;
  }
  return c;
}

void validate_bf16_tensor_1d(const ErallmCudaTensorView& tv, const char* key,
                             uint32_t expected_len) {
  if (tv.dtype != ERALLM_CUDA_DTYPE_BF16) {
    throw std::runtime_error(std::string(key) + ": expected BF16 tensor");
  }
  if (tv.ndim != 1 || tv.shape[0] != static_cast<int64_t>(expected_len)) {
    throw std::runtime_error(std::string(key) + ": expected 1D shape [" +
                             std::to_string(expected_len) + "]");
  }
  size_t expected_bytes = 0u;
  if (!checked_mul_size(static_cast<size_t>(expected_len), sizeof(uint16_t), expected_bytes) ||
      tv.nbytes != expected_bytes || (expected_bytes > 0u && tv.data == nullptr)) {
    throw std::runtime_error(std::string(key) + ": BF16 1D data/nbytes mismatch");
  }
}

void validate_bf16_tensor_2d(const ErallmCudaTensorView& tv, const char* key,
                             uint32_t expected_rows, uint32_t expected_cols) {
  if (tv.dtype != ERALLM_CUDA_DTYPE_BF16) {
    throw std::runtime_error(std::string(key) + ": expected BF16 tensor");
  }
  if (tv.ndim != 2 || tv.shape[0] != static_cast<int64_t>(expected_rows) ||
      tv.shape[1] != static_cast<int64_t>(expected_cols)) {
    throw std::runtime_error(std::string(key) + ": expected 2D shape [" +
                             std::to_string(expected_rows) + ", " + std::to_string(expected_cols) +
                             "]");
  }
  size_t elems = 0u, expected_bytes = 0u;
  if (!checked_mul_size(static_cast<size_t>(expected_rows), static_cast<size_t>(expected_cols),
                        elems) ||
      !checked_mul_size(elems, sizeof(uint16_t), expected_bytes) || tv.nbytes != expected_bytes ||
      (expected_bytes > 0u && tv.data == nullptr)) {
    throw std::runtime_error(std::string(key) + ": BF16 2D data/nbytes mismatch");
  }
}

void validate_bf16_conv1d_tensor(const ErallmCudaTensorView& tv, const char* key,
                                 uint32_t expected_channels, uint32_t expected_klen) {
  if (tv.dtype != ERALLM_CUDA_DTYPE_BF16) {
    throw std::runtime_error(std::string(key) + ": expected BF16 conv1d tensor");
  }
  const int64_t c = static_cast<int64_t>(expected_channels);
  const int64_t k = static_cast<int64_t>(expected_klen);
  const bool shape_ok =
      (tv.ndim == 2 && tv.shape[0] == c && tv.shape[1] == k) ||
      (tv.ndim == 3 && tv.shape[0] == c &&
       ((tv.shape[1] == k && tv.shape[2] == 1) || (tv.shape[1] == 1 && tv.shape[2] == k)));
  if (!shape_ok) {
    throw std::runtime_error(std::string(key) + ": expected conv1d shape [" +
                             std::to_string(expected_channels) + ", " +
                             std::to_string(expected_klen) + "(, 1)]");
  }
  size_t elems = 0u, expected_bytes = 0u;
  if (!checked_mul_size(static_cast<size_t>(expected_channels), static_cast<size_t>(expected_klen),
                        elems) ||
      !checked_mul_size(elems, sizeof(uint16_t), expected_bytes) || tv.nbytes != expected_bytes ||
      (expected_bytes > 0u && tv.data == nullptr)) {
    throw std::runtime_error(std::string(key) + ": conv1d data/nbytes mismatch");
  }
}

void validate_affine_tensor_shape(const ErallmCudaTensorView& w, const ErallmCudaTensorView& sc,
                                  const ErallmCudaTensorView& bi, int32_t bits, int32_t group_size,
                                  const char* base, uint32_t expected_rows, uint32_t expected_cols,
                                  size_t& out_rows, size_t& out_k_words, size_t& out_k_cols,
                                  size_t& out_n_groups) {
  validate_affine_tensor_triple(w, sc, bi, bits, group_size, out_rows, out_k_words, out_k_cols,
                                out_n_groups);
  if (out_rows != static_cast<size_t>(expected_rows) ||
      out_k_cols != static_cast<size_t>(expected_cols)) {
    throw std::runtime_error(std::string(base) + ": affine shape [" + std::to_string(out_rows) +
                             ", " + std::to_string(out_k_cols) + "] mismatches expected [" +
                             std::to_string(expected_rows) + ", " + std::to_string(expected_cols) +
                             "]");
  }
}

void validate_stq_tensor_shape(const ErallmCudaTensorView& tr, const ErallmCudaTensorView& su,
                               const ErallmCudaTensorView& sv, const char* base,
                               uint32_t expected_K, uint32_t expected_N, int32_t& out_rate_n) {
  if (expected_K == 0u || (expected_K % 128u) != 0u || expected_N == 0u ||
      (expected_N % 128u) != 0u) {
    throw std::runtime_error(std::string(base) +
                             ": STQ dense GEMV requires K and N to be positive multiples of 128");
  }
  if (tr.dtype != ERALLM_CUDA_DTYPE_U16 || su.dtype != ERALLM_CUDA_DTYPE_F16 ||
      sv.dtype != ERALLM_CUDA_DTYPE_F16) {
    throw std::runtime_error(std::string(base) +
                             ": STQ dtype mismatch (expected U16 trellis, F16 suh/svh)");
  }
  if (tr.ndim != 3 || tr.shape[0] <= 0 || tr.shape[1] <= 0 || tr.shape[2] <= 0) {
    throw std::runtime_error(std::string(base) + ".trellis: expected positive 3D shape");
  }
  const uint32_t tk = static_cast<uint32_t>(tr.shape[0]);
  const uint32_t tn = static_cast<uint32_t>(tr.shape[1]);
  const int32_t rn = static_cast<int32_t>(tr.shape[2]);
  if (!is_supported_stq_rate(rn)) {
    throw std::runtime_error(std::string(base) + ": unsupported STQ rate_n=" + std::to_string(rn));
  }
  if (static_cast<size_t>(tk) * STQ_TILE != static_cast<size_t>(expected_K) ||
      static_cast<size_t>(tn) * STQ_TILE != static_cast<size_t>(expected_N)) {
    throw std::runtime_error(
        std::string(base) + ": STQ shape [" + std::to_string(static_cast<size_t>(tk) * STQ_TILE) +
        ", " + std::to_string(static_cast<size_t>(tn) * STQ_TILE) + "] mismatches expected [" +
        std::to_string(expected_K) + ", " + std::to_string(expected_N) + "]");
  }
  size_t tr_u16_cnt = 0u, tr_bytes = 0u;
  if (!checked_mul_size(tk, tn, tr_u16_cnt) ||
      !checked_mul_size(tr_u16_cnt, static_cast<size_t>(rn), tr_u16_cnt) ||
      (tr_u16_cnt & 1u) != 0u || !checked_mul_size(tr_u16_cnt, sizeof(uint16_t), tr_bytes) ||
      tr.data == nullptr || tr.nbytes != tr_bytes) {
    throw std::runtime_error(std::string(base) + ".trellis: invalid byte length or odd u16 count");
  }
  size_t su_bytes = 0u, sv_bytes = 0u;
  if (su.ndim != 1 || su.shape[0] != static_cast<int64_t>(expected_K) ||
      !checked_mul_size(static_cast<size_t>(expected_K), sizeof(uint16_t), su_bytes) ||
      su.data == nullptr || su.nbytes != su_bytes || sv.ndim != 1 ||
      sv.shape[0] != static_cast<int64_t>(expected_N) ||
      !checked_mul_size(static_cast<size_t>(expected_N), sizeof(uint16_t), sv_bytes) ||
      sv.data == nullptr || sv.nbytes != sv_bytes) {
    throw std::runtime_error(std::string(base) + ": suh/svh shape or byte length mismatch");
  }
  out_rate_n = rn;
}

void validate_hc_dequant_capacity(uint32_t R, uint32_t K, size_t scratch_elems) {
  size_t need = 0u;
  if (!checked_mul_size(static_cast<size_t>(R), static_cast<size_t>(K), need) || need == 0u ||
      need > scratch_elems) {
    throw std::runtime_error("HC affine8 dequant extent " + std::to_string(R) + "x" +
                             std::to_string(K) + " exceeds hc_dequant_scratch capacity " +
                             std::to_string(scratch_elems));
  }
}

void validate_affine_tensor_triple(const ErallmCudaTensorView& w, const ErallmCudaTensorView& sc,
                                   const ErallmCudaTensorView& bi, int32_t bits, int32_t group_size,
                                   size_t& out_rows, size_t& out_k_words, size_t& out_k_cols,
                                   size_t& out_n_groups) {
  if (bits != 4 && bits != 8) {
    throw std::runtime_error("affine tensor validation: unsupported bits=" + std::to_string(bits));
  }
  if (group_size <= 0) {
    throw std::runtime_error("affine tensor validation: group_size must be > 0");
  }
  if (w.dtype != ERALLM_CUDA_DTYPE_U32 || sc.dtype != ERALLM_CUDA_DTYPE_BF16 ||
      bi.dtype != ERALLM_CUDA_DTYPE_BF16) {
    throw std::runtime_error(
        "affine tensor validation: dtype mismatch (expected U32 weight, BF16 scales/biases)");
  }
  if (w.ndim != 2 || sc.ndim != 2 || bi.ndim != 2) {
    throw std::runtime_error("affine tensor validation: weight/scales/biases must all be 2D");
  }
  if (w.shape[0] <= 0 || w.shape[1] <= 0) {
    throw std::runtime_error("affine tensor validation: non-positive weight dimensions");
  }
  const size_t n_rows = static_cast<size_t>(w.shape[0]);
  const size_t k_words = static_cast<size_t>(w.shape[1]);
  const size_t vpu = static_cast<size_t>(32 / bits);
  size_t k_cols = 0u;
  if (!checked_mul_size(k_words, vpu, k_cols) || k_cols == 0u) {
    throw std::runtime_error("affine tensor validation: in_features overflow");
  }
  const size_t gs = static_cast<size_t>(group_size);
  if ((k_cols % gs) != 0u) {
    throw std::runtime_error("affine tensor validation: in_features not divisible by group_size");
  }
  const size_t n_groups = k_cols / gs;
  if (sc.shape[0] != static_cast<int64_t>(n_rows) ||
      sc.shape[1] != static_cast<int64_t>(n_groups)) {
    throw std::runtime_error("affine tensor validation: scales shape mismatch");
  }
  if (bi.shape[0] != static_cast<int64_t>(n_rows) ||
      bi.shape[1] != static_cast<int64_t>(n_groups)) {
    throw std::runtime_error("affine tensor validation: biases shape mismatch");
  }

  size_t w_elems = 0u, w_bytes = 0u;
  size_t sb_elems = 0u, sb_bytes = 0u;
  if (!checked_mul_size(n_rows, k_words, w_elems) ||
      !checked_mul_size(w_elems, sizeof(uint32_t), w_bytes)) {
    throw std::runtime_error("affine tensor validation: weight byte length overflow");
  }
  if (!checked_mul_size(n_rows, n_groups, sb_elems) ||
      !checked_mul_size(sb_elems, sizeof(uint16_t), sb_bytes)) {
    throw std::runtime_error("affine tensor validation: scales/biases byte length overflow");
  }
  if (w.data == nullptr || w.nbytes != w_bytes) {
    throw std::runtime_error("affine tensor validation: weight data/nbytes mismatch");
  }
  if (sc.data == nullptr || sc.nbytes != sb_bytes) {
    throw std::runtime_error("affine tensor validation: scales data/nbytes mismatch");
  }
  if (bi.data == nullptr || bi.nbytes != sb_bytes) {
    throw std::runtime_error("affine tensor validation: biases data/nbytes mismatch");
  }

  out_rows = n_rows;
  out_k_words = k_words;
  out_k_cols = k_cols;
  out_n_groups = n_groups;
}

void dequant_affine_rows_f32_checked(const uint32_t* w_u32, const uint16_t* sc_bf16,
                                     const uint16_t* bi_bf16, size_t n_rows, size_t k_words,
                                     int32_t bits, int32_t group_size, size_t sc_len, size_t bi_len,
                                     float* out_f32) {
  if (bits != 4 && bits != 8) {
    throw std::runtime_error("dequant_affine_rows_f32_checked: unsupported bits");
  }
  if (group_size <= 0) {
    throw std::runtime_error("dequant_affine_rows_f32_checked: group_size must be > 0");
  }
  if (w_u32 == nullptr || sc_bf16 == nullptr || bi_bf16 == nullptr || out_f32 == nullptr) {
    throw std::runtime_error("dequant_affine_rows_f32_checked: null pointer argument");
  }
  const size_t vpu = static_cast<size_t>(32 / bits);
  size_t k_cols = 0u;
  if (!checked_mul_size(k_words, vpu, k_cols) || (k_cols % static_cast<size_t>(group_size)) != 0u) {
    throw std::runtime_error("dequant_affine_rows_f32_checked: k_cols / group_size mismatch");
  }
  const size_t n_groups = k_cols / static_cast<size_t>(group_size);
  size_t expected_sb = 0u;
  if (!checked_mul_size(n_rows, n_groups, expected_sb) || sc_len < expected_sb ||
      bi_len < expected_sb) {
    throw std::runtime_error("dequant_affine_rows_f32_checked: scales/biases buffer too small");
  }
  const uint32_t mask = (1u << static_cast<uint32_t>(bits)) - 1u;
  const size_t gs = static_cast<size_t>(group_size);
  for (size_t r = 0u; r < n_rows; ++r) {
    const uint32_t* wr = w_u32 + r * k_words;
    const uint16_t* sr = sc_bf16 + r * n_groups;
    const uint16_t* br = bi_bf16 + r * n_groups;
    float* dst = out_f32 + r * k_cols;
    for (size_t wi = 0u; wi < k_words; ++wi) {
      const uint32_t packed = wr[wi];
      const size_t col0 = wi * vpu;
      for (size_t j = 0u; j < vpu; ++j) {
        const size_t col = col0 + j;
        const size_t g = col / gs;
        const uint32_t q = (packed >> (j * static_cast<size_t>(bits))) & mask;
        // Unfused RN product then RN sum on every host compiler (volatile: no FMA contraction), the
        // contract the device affine-8 PLE kernels reproduce bit for bit (overflow included).
        volatile float prod = static_cast<float>(q) * bf16_u16_to_f32(sr[g]);
        dst[col] = prod + bf16_u16_to_f32(br[g]);
      }
    }
  }
}

static uint32_t validate_one_moe_proj_group(const ErallmCudaTensorView& tr,
                                            const ErallmCudaTensorView& su,
                                            const ErallmCudaTensorView& sv, uint32_t expected_K,
                                            uint32_t expected_N, const char* label) {
  if (expected_K == 0u || (expected_K % 128u) != 0u || expected_N == 0u ||
      (expected_N % 128u) != 0u) {
    throw std::runtime_error(std::string(label) +
                             ": STQ MoE GEMV requires K and N to be positive multiples of 128");
  }
  if (tr.dtype != ERALLM_CUDA_DTYPE_U16 || su.dtype != ERALLM_CUDA_DTYPE_F16 ||
      sv.dtype != ERALLM_CUDA_DTYPE_F16) {
    throw std::runtime_error(std::string(label) +
                             ": dtype mismatch (expected U16 trellis, F16 suh/svh)");
  }
  if (tr.ndim != 4) {
    throw std::runtime_error(std::string(label) + ": trellis expected 4D [E, K/16, N/16, rate_n]");
  }
  if (tr.shape[0] <= 0 || tr.shape[1] <= 0 || tr.shape[2] <= 0 || tr.shape[3] <= 0) {
    throw std::runtime_error(std::string(label) + ": non-positive trellis dimensions");
  }
  const uint32_t eg = static_cast<uint32_t>(tr.shape[0]);
  const uint32_t tk = static_cast<uint32_t>(tr.shape[1]);
  const uint32_t tn = static_cast<uint32_t>(tr.shape[2]);
  const int32_t rn = static_cast<int32_t>(tr.shape[3]);
  if (!is_supported_stq_rate(rn)) {
    throw std::runtime_error(std::string(label) + ": unsupported STQ rate_n=" + std::to_string(rn));
  }
  if (static_cast<size_t>(tk) * STQ_TILE != static_cast<size_t>(expected_K) ||
      static_cast<size_t>(tn) * STQ_TILE != static_cast<size_t>(expected_N)) {
    throw std::runtime_error(std::string(label) + ": trellis tile shape mismatches layer D/moe_i");
  }
  size_t tr_u16_per_e = 0u, tr_u16_tot = 0u, tr_bytes = 0u;
  if (!checked_mul_size(tk, tn, tr_u16_per_e) ||
      !checked_mul_size(tr_u16_per_e, static_cast<size_t>(rn), tr_u16_per_e) ||
      (tr_u16_per_e & 1u) != 0u || !checked_mul_size(tr_u16_per_e, eg, tr_u16_tot) ||
      !checked_mul_size(tr_u16_tot, sizeof(uint16_t), tr_bytes)) {
    throw std::runtime_error(std::string(label) +
                             ": trellis byte extent overflow or odd u16 per expert");
  }
  size_t su_tot = 0u, su_bytes = 0u, sv_tot = 0u, sv_bytes = 0u;
  if (!checked_mul_size(eg, expected_K, su_tot) ||
      !checked_mul_size(su_tot, sizeof(uint16_t), su_bytes) ||
      !checked_mul_size(eg, expected_N, sv_tot) ||
      !checked_mul_size(sv_tot, sizeof(uint16_t), sv_bytes)) {
    throw std::runtime_error(std::string(label) + ": suh/svh byte extent overflow");
  }
  if (su.ndim != 2 || su.shape[0] != static_cast<int64_t>(eg) ||
      su.shape[1] != static_cast<int64_t>(expected_K)) {
    throw std::runtime_error(std::string(label) + ": suh expected 2D shape [E, K]");
  }
  if (sv.ndim != 2 || sv.shape[0] != static_cast<int64_t>(eg) ||
      sv.shape[1] != static_cast<int64_t>(expected_N)) {
    throw std::runtime_error(std::string(label) + ": svh expected 2D shape [E, N]");
  }
  if (tr.data == nullptr || tr.nbytes != tr_bytes) {
    throw std::runtime_error(std::string(label) + ": trellis data/nbytes mismatch");
  }
  if (su.data == nullptr || su.nbytes != su_bytes) {
    throw std::runtime_error(std::string(label) + ": suh data/nbytes mismatch");
  }
  if (sv.data == nullptr || sv.nbytes != sv_bytes) {
    throw std::runtime_error(std::string(label) + ": svh data/nbytes mismatch");
  }
  return eg;
}

void validate_moe_group_triple(const ErallmCudaTensorView& g_tr, const ErallmCudaTensorView& g_su,
                               const ErallmCudaTensorView& g_sv, const ErallmCudaTensorView& u_tr,
                               const ErallmCudaTensorView& u_su, const ErallmCudaTensorView& u_sv,
                               const ErallmCudaTensorView& d_tr, const ErallmCudaTensorView& d_su,
                               const ErallmCudaTensorView& d_sv, uint32_t D, uint32_t moe_i,
                               uint32_t& out_eg) {
  const uint32_t eg_g = validate_one_moe_proj_group(g_tr, g_su, g_sv, D, moe_i, "MoE gate_proj");
  const uint32_t eg_u = validate_one_moe_proj_group(u_tr, u_su, u_sv, D, moe_i, "MoE up_proj");
  const uint32_t eg_d = validate_one_moe_proj_group(d_tr, d_su, d_sv, moe_i, D, "MoE down_proj");
  if (eg_g != eg_u || eg_g != eg_d) {
    throw std::runtime_error("MoE group expert count mismatch across gate/up/down (" +
                             std::to_string(eg_g) + "/" + std::to_string(eg_u) + "/" +
                             std::to_string(eg_d) + ")");
  }
  out_eg = eg_g;
}

ErallmCudaEngine* create_uninit_engine_for_0gpu_test(int32_t vocab_size, int32_t initial_pos) {
  auto eng = std::make_unique<ErallmCudaEngine>();
  eng->cuda_initialized = false;
  eng->vocab_size = (vocab_size > 0) ? static_cast<uint32_t>(vocab_size) : 0u;
  eng->pos = initial_pos;
  eng->max_seq = (initial_pos > 0) ? (initial_pos + 16) : 64;
  return eng.release();
}

int32_t get_engine_pos_for_0gpu_test(const ErallmCudaEngine* eng) noexcept {
  return (eng != nullptr) ? eng->pos : -1;
}

void set_engine_corrupted_for_0gpu_test(ErallmCudaEngine* eng, bool corrupted) noexcept {
  if (eng != nullptr) eng->engine_corrupted = corrupted;
}

}  // namespace erallm

namespace {

static double host_peak_rss_gib() {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  pmc.cb = sizeof(pmc);
  if (!::GetProcessMemoryInfo(::GetCurrentProcess(), &pmc, sizeof(pmc))) return 0.0;
  return static_cast<double>(pmc.PeakWorkingSetSize) / erallm::GIB_1024;
#else
  struct rusage ru{};
  if (::getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
#if defined(__APPLE__)
  return static_cast<double>(ru.ru_maxrss) / erallm::GIB_1024;
#else
  return (static_cast<double>(ru.ru_maxrss) * 1024.0) / erallm::GIB_1024;
#endif
#endif
}

void report_destroy(const char* what) noexcept {
  std::fprintf(stderr, "erallm-cuda: erallm_cuda_engine_destroy: %s\n", what);
}

using DeferredEngines =
    w6teardown::DeferredTeardown<ErallmCudaEngine, &ErallmCudaEngine::deferred_next>;
DeferredEngines& deferred_engines() {
  static DeferredEngines
      q;  // engines still blocked at process exit stay owned here (never freed off-device)
  return q;
}

// Deletes `eng` with its owning device selected (its profiler bound for the final report). `deleted == false`: that
// device could not be selected and NOTHING was destroyed; `restore_err != 0`: deleted, caller's device not restored.
w6teardown::DrainStep teardown_engine(ErallmCudaEngine* eng) noexcept {
  w6prof::EngineBind prof_bind(eng->profiler.get());
  return w6teardown::delete_on_device<erallm::CudaDeviceApi>(
      eng, eng->device_id, eng->cuda_initialized, "erallm_cuda_engine_destroy", report_destroy);
}

std::atomic<uint64_t> g_deferred_drains{
    0u};  // drain attempts (create + destroy), observed by the 0-GPU tests

// Destroy-path drain: never throws; a stopped drain (failed caller-device restore) or an unavailable queue is
// reported on stderr, still-blocked engines stay queued.
void drain_deferred_engines_for_destroy() noexcept {
  g_deferred_drains.fetch_add(1u, std::memory_order_relaxed);
  try {
    const w6teardown::DrainResult r = deferred_engines().drain(teardown_engine);
    if (r.restore_err != 0) {
      std::fprintf(
          stderr,
          "erallm-cuda: erallm_cuda_engine_destroy: deferred teardown stopped: verifying / "
          "restoring the caller's CUDA device failed: %s\n",
          cudaGetErrorString(static_cast<cudaError_t>(r.restore_err)));
    }
  } catch (...) {
    report_destroy("deferred-teardown queue unavailable; deferred engines stay retained");
  }
}

}  // namespace

namespace erallm {

void drain_deferred_engines_for_create() {
  g_deferred_drains.fetch_add(1u, std::memory_order_relaxed);
  (void)w6teardown::drain_or_throw<CudaDeviceApi>(deferred_engines(), teardown_engine,
                                                  "erallm_cuda_engine_create_v5");
}

void dispose_engine_on_unwind(ErallmCudaEngine* eng) noexcept {
  auto report = [](const char* what) noexcept {
    std::fprintf(stderr, "erallm-cuda: erallm_cuda_engine_create_v5 (failed create): %s\n", what);
  };
  auto teardown = [report](ErallmCudaEngine* e) noexcept {
    w6prof::EngineBind prof_bind(e->profiler.get());
    return w6teardown::delete_on_device<CudaDeviceApi>(
        e, e->device_id, e->cuda_initialized, "erallm_cuda_engine_create_v5(unwind)", report);
  };
  w6teardown::dispose_on_unwind(eng, deferred_engines(), teardown, report);
}

uint64_t deferred_drains_for_0gpu_test() noexcept {
  return g_deferred_drains.load(std::memory_order_relaxed);
}
size_t deferred_pending_for_0gpu_test() noexcept {
  try {
    return deferred_engines().pending();
  } catch (...) {
    return static_cast<size_t>(-1);
  }
}
void retain_deferred_for_0gpu_test(ErallmCudaEngine* eng) {
  deferred_engines().retain(eng);
}
uint64_t device_api_calls_for_0gpu_test() noexcept {
  return CudaDeviceApi::calls().load(std::memory_order_relaxed);
}

}  // namespace erallm

extern "C" {

// `void` ABI without an error buffer: every failure is reported on stderr (never silent). When the engine's device
// cannot be selected, NO destructor runs (graphs, events, streams and buffers would be torn down on the wrong GPU):
// the engine is retained in the deferred-teardown queue and freed by a later destroy / create once it can be.
void erallm_cuda_engine_destroy(ErallmCudaEngine* eng) {
  drain_deferred_engines_for_destroy();
  if (eng == nullptr || teardown_engine(eng).deleted)
    return;  // a failed restore was reported by the teardown
  try {
    deferred_engines().retain(eng);
    report_destroy(
        "engine device unavailable; teardown deferred (engine retained, nothing freed off-device)");
  } catch (...) {
    report_destroy(
        "engine device unavailable and the deferred-teardown queue failed; engine left allocated");
  }
}

int32_t erallm_cuda_memory_stats(const ErallmCudaEngine* eng, ErallmCudaMemStats* out_stats,
                                 char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {
    if (eng == nullptr || out_stats == nullptr) {
      erallm::write_c_err(err_buf, err_cap, "erallm_cuda_memory_stats: null pointer argument");
      return -1;
    }
    if (eng->engine_corrupted) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_memory_stats: engine state corrupted; reset() required");
      return -1;
    }
    out_stats->vram_weights_gib = static_cast<double>(eng->vram.weight_bytes) / erallm::GIB_1024;
    out_stats->vram_allocated_gib = static_cast<double>(eng->vram.alloc_bytes) / erallm::GIB_1024;
    out_stats->vram_peak_gib = static_cast<double>(eng->vram.peak_bytes) / erallm::GIB_1024;
    out_stats->host_ram_ple_embed_gib =
        static_cast<double>(eng->host_ram_ple_embed_bytes) / erallm::GIB_1024;
    out_stats->host_ram_peak_gib = host_peak_rss_gib();
    out_stats->cuda_graph_enabled = eng->cuda_graph_enabled ? 1 : 0;
    out_stats->reserved = 0;
    return 0;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return -1;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_memory_stats: unknown C++ exception");
    return -1;
  }
}

int32_t erallm_cuda_vocab_size(const ErallmCudaEngine* eng) {  // 0 for a null or latched engine
  if (eng == nullptr || eng->engine_corrupted) return 0;
  return static_cast<int32_t>(eng->vocab_size);
}

}  // extern "C"
