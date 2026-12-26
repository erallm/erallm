// Internal CUDA engine state, RAII GPU/pinned buffers, and member declarations shared across `cuda_engine_*.cu`.
#pragma once

// clang-format off
#include "erallm_cuda.h"
#include "erallm_internal.h"
#include "cuda_engine_arena.h"
#include "moe_slab_plan.h"
#include "verify_exact.h"
#include "wave6_cuda_check.h"
#include "wave6_env.h"
#include "wave6c_side_stream.h"
#include "cuda_engine_entry.h"  // wave6_guard.h + wave6_profile.h + per-entry device / profiler scope

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
// clang-format on

namespace erallm {

inline bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
  if (a != 0u && b != 0u && a > (std::numeric_limits<size_t>::max() / b)) return false;
  out = a * b;
  return true;
}

inline uint32_t checked_pos_i32_mul(uint64_t a, uint64_t b, const char* label) {
  constexpr uint64_t kMax = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  if (a == 0u || b == 0u || a > (kMax / b)) {
    throw std::runtime_error(std::string("CUDA dimension overflow in ") + label);
  }
  return static_cast<uint32_t>(a * b);
}

inline uint32_t checked_pos_i32_add(uint64_t a, uint64_t b, const char* label) {
  constexpr uint64_t kMax = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  if (a > kMax || b > (kMax - a)) {
    throw std::runtime_error(std::string("CUDA dimension overflow in ") + label);
  }
  return static_cast<uint32_t>(a + b);
}

static constexpr uint32_t MAX_PREFILL_CHUNK = 2048u;
static constexpr size_t MAX_MOE_BM_TOKENS = 8192u;
static constexpr uint32_t MAX_CUDA_GRID_YZ = 65535u;
static constexpr uint32_t MAX_CUDA_MOE_SMEM_DIM =
    12160u;  // 12160*4 + static smem <= 48 KiB default limit
static constexpr uint32_t MAX_CUDA_HC_LOWRANK = 1024u;  // k_hc_up_mix_a8 static s_mix[1024]

struct CheckedCudaDims {
  uint32_t d = 0, hc = 0, h_dim = 0, hc_lr = 0;
  uint32_t moe_i = 0, ne = 0, topk = 0, topk_total = 0, moe_bmm_bucket = 1;
  uint32_t gdn_nk = 0, gdn_nv = 0, gdn_dk = 0, gdn_dv = 0, gdn_ck = 0;
  uint32_t gdn_key_dim = 0, gdn_val_dim = 0, gdn_conv_dim = 0, gdn_in_n = 0;
  uint32_t qsa_nq = 0, qsa_nkv = 0, qsa_hd = 0, rot_dim = 0;
  uint32_t qsa_q_dim = 0, qsa_kv_dim = 0, qsa_o_dim = 0;
  uint32_t idx_nh = 0, idx_nkv = 0, idx_hd = 0, idx_q_dim = 0, idx_qk_dim = 0, qsa_in_n = 0;
  uint32_t ple_ck = 0, ple_dil = 0, ple_hist_len = 0, ple_dim = 0;
  uint32_t vocab_size = 0;
  size_t max_prefill_v_elems = 1u;
};

inline size_t checked_alloc_elems_bytes(size_t a, size_t b, size_t elem_bytes, const char* label) {
  size_t elems = 0u, bytes = 0u;
  if (!checked_mul_size(a, b, elems) || !checked_mul_size(elems, elem_bytes, bytes)) {
    throw std::runtime_error(std::string("CUDA buffer size overflow in ") + label);
  }
  return elems;
}

inline CheckedCudaDims compute_checked_cuda_dims(const ErallmCudaModelConfig& c) {
  CheckedCudaDims out{};
  out.d = static_cast<uint32_t>(c.hidden_size);
  out.hc = static_cast<uint32_t>(c.hc_count);
  out.h_dim = checked_pos_i32_mul(out.hc, out.d, "h_dim");
  out.hc_lr = static_cast<uint32_t>(c.hc_lowrank);
  out.moe_i = static_cast<uint32_t>(c.moe_intermediate_size);
  out.ne = static_cast<uint32_t>(c.num_experts);
  out.topk = static_cast<uint32_t>(c.num_experts_per_tok);
  out.topk_total = checked_pos_i32_add(out.topk, 1u, "topk_total");
  out.moe_bmm_bucket = (out.ne < 64u) ? (out.ne > 1u ? out.ne : 1u) : 64u;

  out.gdn_nk = static_cast<uint32_t>(c.linear_num_key_heads);
  out.gdn_nv = static_cast<uint32_t>(c.linear_num_value_heads);
  out.gdn_dk = static_cast<uint32_t>(c.linear_key_head_dim);
  out.gdn_dv = static_cast<uint32_t>(c.linear_value_head_dim);
  out.gdn_ck = static_cast<uint32_t>(c.linear_conv_kernel_dim);
  out.gdn_key_dim = checked_pos_i32_mul(out.gdn_nk, out.gdn_dk, "gdn_key_dim");
  out.gdn_val_dim = checked_pos_i32_mul(out.gdn_nv, out.gdn_dv, "gdn_val_dim");
  out.gdn_conv_dim = checked_pos_i32_add(checked_pos_i32_mul(2u, out.gdn_key_dim, "2*gdn_key_dim"),
                                         out.gdn_val_dim, "gdn_conv_dim");
  out.gdn_in_n = checked_pos_i32_add(out.gdn_conv_dim, out.gdn_val_dim, "gdn_in_n");

  out.qsa_nq = static_cast<uint32_t>(c.num_attention_heads);
  out.qsa_nkv = static_cast<uint32_t>(c.num_key_value_heads);
  out.qsa_hd = static_cast<uint32_t>(c.head_dim);
  out.rot_dim = static_cast<uint32_t>(c.rot_dim);
  out.qsa_o_dim = checked_pos_i32_mul(out.qsa_nq, out.qsa_hd, "qsa_o_dim");
  out.qsa_q_dim = checked_pos_i32_mul(2u, out.qsa_o_dim, "qsa_q_dim");
  out.qsa_kv_dim = checked_pos_i32_mul(out.qsa_nkv, out.qsa_hd, "qsa_kv_dim");

  out.idx_nh = static_cast<uint32_t>(c.indexer_n_heads);
  out.idx_nkv = static_cast<uint32_t>(c.indexer_kv_heads);
  out.idx_hd = static_cast<uint32_t>(c.indexer_head_dim);
  out.idx_q_dim = checked_pos_i32_mul(out.idx_nh, out.idx_hd, "idx_q_dim");
  const uint32_t idx_tot_h = checked_pos_i32_add(out.idx_nh, out.idx_nkv, "idx_nh+idx_nkv");
  out.idx_qk_dim = checked_pos_i32_mul(idx_tot_h, out.idx_hd, "idx_qk_dim");
  out.qsa_in_n = checked_pos_i32_add(
      checked_pos_i32_add(out.qsa_q_dim, checked_pos_i32_mul(2u, out.qsa_kv_dim, "2*qsa_kv_dim"),
                          "qsa_q+2kv"),
      out.idx_qk_dim, "qsa_in_n");

  out.ple_ck = static_cast<uint32_t>(c.ple_conv_kernel_size);
  out.ple_dil = static_cast<uint32_t>(c.ple_dilation);
  out.ple_hist_len = checked_pos_i32_mul(out.ple_ck - 1u, out.ple_dil, "ple_hist_len");
  out.ple_dim = static_cast<uint32_t>(c.ple_embed_dim);
  out.vocab_size = static_cast<uint32_t>(c.vocab_size);

  auto req128 = [](uint32_t v, const char* name) {
    if (v == 0u || (v % 128u) != 0u) {
      throw std::runtime_error(std::string(name) + "=" + std::to_string(v) +
                               " must be a positive multiple of 128");
    }
  };
  req128(out.d, "hidden_size");
  req128(out.moe_i, "moe_intermediate_size");
  req128(out.vocab_size, "vocab_size");
  req128(out.gdn_conv_dim, "gdn_conv_dim");
  req128(out.gdn_val_dim, "gdn_val_dim");
  req128(out.qsa_q_dim, "qsa_q_dim");
  req128(out.qsa_kv_dim, "qsa_kv_dim");
  req128(out.qsa_o_dim, "qsa_o_dim");
  req128(out.idx_qk_dim, "idx_qk_dim");

  // CUDA hardware grid.y/grid.z (<= 65535) and default 48 KiB block shared-memory bounds
  if (out.d > MAX_CUDA_MOE_SMEM_DIM) {
    throw std::runtime_error("hidden_size=" + std::to_string(out.d) +
                             " exceeds 48 KiB MoE shared-memory bound (<= 12160)");
  }
  if (out.moe_i > MAX_CUDA_MOE_SMEM_DIM) {
    throw std::runtime_error("moe_intermediate_size=" + std::to_string(out.moe_i) +
                             " exceeds 48 KiB MoE shared-memory bound (<= 12160)");
  }
  if (out.hc_lr > MAX_CUDA_HC_LOWRANK) {
    throw std::runtime_error("hc_lowrank=" + std::to_string(out.hc_lr) +
                             " exceeds HC shared-memory bound (<= 1024)");
  }
  if (((out.gdn_dv + 15u) / 16u) > MAX_CUDA_GRID_YZ) {
    throw std::runtime_error("linear_value_head_dim=" + std::to_string(out.gdn_dv) +
                             " exceeds CUDA GDN grid.y limit (ceil(dv/16) <= 65535)");
  }
  if (static_cast<uint64_t>(out.qsa_nq) + out.qsa_nkv + 1u > MAX_CUDA_GRID_YZ) {
    throw std::runtime_error(
        "QSA attention heads exceed CUDA prefill grid.y limit (nq+nkv+1 <= 65535)");
  }
  if (out.idx_nh > MAX_CUDA_GRID_YZ) {
    throw std::runtime_error("indexer_n_heads=" + std::to_string(out.idx_nh) +
                             " exceeds CUDA prefill grid.y limit (<= 65535)");
  }

  // Checked prefill chunk launch counts (every 32-bit `T * dim` / tile / HC kernel launch must fit in i32)
  const uint32_t max_t = (static_cast<uint32_t>(c.max_seq) < MAX_PREFILL_CHUNK)
                             ? static_cast<uint32_t>(c.max_seq)
                             : MAX_PREFILL_CHUNK;
  (void)checked_pos_i32_mul(max_t, out.hc_lr, "prefill T*hc_lr");
  (void)checked_pos_i32_mul(max_t, out.hc, "prefill T*hc");
  (void)checked_pos_i32_mul(max_t, out.ple_dim, "prefill T*ple_dim");
  (void)checked_pos_i32_mul(max_t, out.moe_i, "prefill T*moe_i");
  (void)checked_pos_i32_mul(max_t, out.h_dim, "prefill T*h_dim");
  (void)checked_pos_i32_mul(max_t, out.ne, "prefill T*ne");
  (void)checked_pos_i32_mul(max_t, out.topk, "prefill T*topk");
  (void)checked_pos_i32_mul(max_t, out.gdn_conv_dim, "prefill T*gdn_conv_dim");
  (void)checked_pos_i32_mul(max_t, out.qsa_q_dim, "prefill T*qsa_q_dim");
  (void)checked_pos_i32_mul(max_t, out.idx_qk_dim, "prefill T*idx_qk_dim");
  (void)checked_pos_i32_mul(max_t, out.vocab_size >> 7u, "prefill T*(vocab>>7)");
  (void)checked_pos_i32_mul(out.h_dim, out.hc_lr, "hc_dequant h_dim*hc_lr");
  (void)checked_pos_i32_mul(out.d >> 4u, out.gdn_conv_dim >> 4u, "unpack_tiles d*gdn_conv");
  (void)checked_pos_i32_mul(out.d >> 4u, out.qsa_q_dim >> 4u, "unpack_tiles d*qsa_q");
  (void)checked_pos_i32_mul(out.d >> 4u, out.idx_qk_dim >> 4u, "unpack_tiles d*idx_qk");
  (void)checked_pos_i32_mul(out.d >> 4u, out.vocab_size >> 4u, "unpack_tiles d*vocab");
  const uint32_t moe_tiles_one =
      checked_pos_i32_mul(out.d >> 4u, out.moe_i >> 4u, "unpack_tiles d*moe_i");
  (void)checked_pos_i32_mul(out.moe_bmm_bucket, moe_tiles_one, "unpack_tiles moe_bucket");

  // Checked persistent & prefill scratch element + byte extents
  (void)checked_alloc_elems_bytes(out.h_dim, out.ple_hist_len, sizeof(float), "ple_conv_state");
  (void)checked_alloc_elems_bytes(static_cast<size_t>(c.max_seq), out.qsa_kv_dim, sizeof(uint16_t),
                                  "qsa_kv_cache");
  (void)checked_alloc_elems_bytes(out.gdn_val_dim, out.gdn_dk, sizeof(float), "gdn_state");
  (void)checked_alloc_elems_bytes(out.gdn_conv_dim, out.gdn_ck - 1u, sizeof(float),
                                  "gdn_conv_state");
  (void)checked_alloc_elems_bytes(out.qsa_o_dim, 32u, sizeof(float), "qsa_part_out");
  (void)checked_alloc_elems_bytes(out.h_dim, out.hc_lr, sizeof(uint16_t), "hc_dequant_scratch");
  (void)checked_alloc_elems_bytes(out.d, out.vocab_size, sizeof(uint16_t), "lm_head");
  (void)checked_alloc_elems_bytes(max_t, out.gdn_conv_dim, sizeof(float), "prefill_gdn_qkv");
  (void)checked_alloc_elems_bytes(max_t, out.qsa_q_dim, sizeof(float), "prefill_qsa_q");
  (void)checked_alloc_elems_bytes(max_t, out.idx_qk_dim, sizeof(float), "prefill_idx_qk");
  (void)checked_alloc_elems_bytes(static_cast<size_t>(max_t) * out.topk, out.d, sizeof(float),
                                  "prefill_moe_slots");
  (void)checked_alloc_elems_bytes(MAX_MOE_BM_TOKENS, out.d, sizeof(uint16_t), "prefill_moe_bm_d");
  (void)checked_alloc_elems_bytes(MAX_MOE_BM_TOKENS, out.moe_i, sizeof(uint16_t),
                                  "prefill_moe_bm_i");

  const size_t pv_gdn_in =
      checked_alloc_elems_bytes(out.d, out.gdn_conv_dim, sizeof(uint16_t), "prefill_v_gdn_in");
  const size_t pv_gdn_out =
      checked_alloc_elems_bytes(out.gdn_val_dim, out.d, sizeof(uint16_t), "prefill_v_gdn_out");
  const size_t pv_qsa_q =
      checked_alloc_elems_bytes(out.d, out.qsa_q_dim, sizeof(uint16_t), "prefill_v_qsa_q");
  const size_t d_moe_i = checked_alloc_elems_bytes(out.d, out.moe_i, sizeof(uint16_t), "d*moe_i");
  const size_t pv_moe =
      checked_alloc_elems_bytes(out.moe_bmm_bucket, d_moe_i, sizeof(uint16_t), "prefill_v_moe");
  size_t max_pv = (pv_gdn_in > pv_gdn_out) ? pv_gdn_in : pv_gdn_out;
  if (pv_qsa_q > max_pv) max_pv = pv_qsa_q;
  if (pv_moe > max_pv) max_pv = pv_moe;
  out.max_prefill_v_elems = (max_pv > 1u) ? max_pv : 1u;
  return out;
}

inline size_t dtype_elem_bytes(int32_t dtype) noexcept {
  switch (dtype) {
    case ERALLM_CUDA_DTYPE_F32:
    case ERALLM_CUDA_DTYPE_I32:
    case ERALLM_CUDA_DTYPE_U32:
      return 4u;
    case ERALLM_CUDA_DTYPE_F16:
    case ERALLM_CUDA_DTYPE_BF16:
    case ERALLM_CUDA_DTYPE_U16:
      return 2u;
    case ERALLM_CUDA_DTYPE_I64:
      return 8u;
    case ERALLM_CUDA_DTYPE_U8:
      return 1u;
    default:
      return 0u;
  }
}

// CUDA failure that keeps the runtime error code; non-allocating "<where>: <cudaGetErrorString>" message.
struct CudaCallError : w6chk::CallError<cudaError_t> {
  using CallError::CallError;
};

// The runtime behind `chk_cuda` / `DeviceBuf` (the 0-GPU tests drive the same `w6chk` code with a fake `Api`).
struct CudaRtApi {
  static constexpr cudaError_t kOk = cudaSuccess;
  cudaError_t clear_last_error() const noexcept { return cudaGetLastError(); }
  cudaError_t peek_last_error() const noexcept { return cudaPeekAtLastError(); }
  [[noreturn]] void fail(cudaError_t e, const char* w) const {
    throw CudaCallError(w, cudaGetErrorString(e), e);
  }
  cudaError_t dev_malloc(void** p, size_t n) const noexcept { return cudaMalloc(p, n); }
  cudaError_t dev_upload(void* d, const void* s, size_t n) const noexcept {
    return cudaMemcpy(d, s, n, cudaMemcpyHostToDevice);
  }
  cudaError_t dev_zero(void* d, size_t n) const noexcept { return cudaMemset(d, 0, n); }
};

// Clear (default, R14-M1): a failure consumes the non-sticky last error before the throw. Preserve: it stays set.
inline void chk_cuda(cudaError_t err, const char* where,
                     w6chk::ErrPolicy policy = w6chk::ErrPolicy::Clear) {
  w6chk::check(CudaRtApi{}, err, where, policy);
}

inline void chk_cublas(cublasStatus_t st, const char* where) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    std::ostringstream oss;
    oss << where << ": cuBLAS error " << static_cast<int>(st);
    throw std::runtime_error(oss.str());
  }
}

struct QuantEntry {
  int32_t bits = 8;
  int32_t group_size = 64;
};

struct BundleTensorIndex {
  std::unordered_map<std::string, const ErallmCudaTensorView*> tensors;
  QuantEntry default_quant;
  std::unordered_map<std::string, QuantEntry> quant_overrides;

  explicit BundleTensorIndex(const ErallmCudaBundleView* view);
  bool has(const std::string& key) const;
  bool has_prefix(const std::string& prefix) const;  // any tensor key starting with `prefix`
  const ErallmCudaTensorView& get(const std::string& key) const;
  QuantEntry quant_for(const std::string& base) const;
};

struct VramTracker {
  size_t weight_bytes = 0;
  size_t alloc_bytes = 0;
  size_t peak_bytes = 0;

  void on_alloc(size_t nbytes, bool is_weight) {
    alloc_bytes += nbytes;
    if (is_weight) weight_bytes += nbytes;
    if (alloc_bytes > peak_bytes) peak_bytes = alloc_bytes;
  }

  void on_free(size_t nbytes, bool is_weight) {
    if (alloc_bytes >= nbytes)
      alloc_bytes -= nbytes;
    else
      alloc_bytes = 0;
    if (is_weight) {
      if (weight_bytes >= nbytes)
        weight_bytes -= nbytes;
      else
        weight_bytes = 0;
    }
  }
};

template <typename T>
class DeviceBuf {
 public:
  using ErrPolicy = w6chk::ErrPolicy;
  DeviceBuf() = default;
  ~DeviceBuf() { reset(); }

  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;

  DeviceBuf(DeviceBuf&& o) noexcept
      : ptr_(o.ptr_), count_(o.count_), is_weight_(o.is_weight_), tracker_(o.tracker_) {
    o.ptr_ = nullptr;
    o.count_ = 0;
    o.tracker_ = nullptr;
  }

  DeviceBuf& operator=(DeviceBuf&& o) noexcept {
    if (this != &o) {
      reset();
      ptr_ = o.ptr_;
      count_ = o.count_;
      is_weight_ = o.is_weight_;
      tracker_ = o.tracker_;
      o.ptr_ = nullptr;
      o.count_ = 0;
      o.tracker_ = nullptr;
    }
    return *this;
  }

  // `policy` (default Clear) applies to every CUDA check of the call; see `chk_cuda`.
  void alloc(VramTracker* tracker, size_t count, bool is_weight = false,
             ErrPolicy policy = ErrPolicy::Clear) {
    reset();
    if (count == 0u) return;
    size_t nbytes = 0u;
    if (!checked_mul_size(count, sizeof(T), nbytes)) {
      throw std::runtime_error("DeviceBuf::alloc byte size overflow");
    }
    ptr_ = static_cast<T*>(w6chk::device_alloc(CudaRtApi{}, nbytes, policy));
    count_ = count;
    is_weight_ = is_weight;
    tracker_ = tracker;
    if (tracker_ != nullptr) tracker_->on_alloc(nbytes, is_weight_);
  }

  void alloc_zero(VramTracker* tracker, size_t count, bool is_weight = false,
                  ErrPolicy policy = ErrPolicy::Clear) {
    alloc(tracker, count, is_weight, policy);
    if (count > 0u) w6chk::device_zero(CudaRtApi{}, ptr_, count * sizeof(T), policy);
  }

  void upload(VramTracker* tracker, const T* host_src, size_t count, bool is_weight = true,
              ErrPolicy policy = ErrPolicy::Clear) {
    upload_bytes(tracker, host_src, count, is_weight, policy);
  }

  void upload_bytes(VramTracker* tracker, const void* host_src, size_t count, bool is_weight = true,
                    ErrPolicy policy = ErrPolicy::Clear) {
    alloc(tracker, count, is_weight, policy);
    if (count > 0u) w6chk::device_upload(CudaRtApi{}, ptr_, host_src, count * sizeof(T), policy);
  }

  void zero_async(cudaStream_t stream) {
    if (ptr_ != nullptr && count_ > 0u) {
      chk_cuda(cudaMemsetAsync(ptr_, 0, count_ * sizeof(T), stream), "cudaMemsetAsync");
    }
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      (void)cudaFree(ptr_);
      if (tracker_ != nullptr) tracker_->on_free(count_ * sizeof(T), is_weight_);
      ptr_ = nullptr;
      count_ = 0;
      tracker_ = nullptr;
    }
  }

  T* ptr() { return ptr_; }
  const T* ptr() const { return ptr_; }
  size_t count() const { return count_; }
  size_t nbytes() const { return count_ * sizeof(T); }
  bool empty() const { return ptr_ == nullptr || count_ == 0u; }

 private:
  T* ptr_ = nullptr;
  size_t count_ = 0;
  bool is_weight_ = false;
  VramTracker* tracker_ = nullptr;
};
#include "cuda_engine_state_part2.h"
