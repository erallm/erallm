// CUDA Engine Weight Upload, Buffer Allocation, Bundle Initialization, & Lifecycle C-ABI.
// clang-format off
#include "cuda_engine_state.h"
#include "cuda_engine_spec.h"
#include "mtp_chain_plan.h"
#include "qsa_v2_kernels.cuh"
#include "trellis_smallm_mma_v2.cuh"
#include "wave5_hc_prefill.cuh"
#include "wave5_decode.cuh"
#include "wave6_preflight.h"
#include <atomic>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
// clang-format on

namespace erallm {

BundleTensorIndex::BundleTensorIndex(const ErallmCudaBundleView* view) {
  default_quant.bits = view->config.default_quant_bits;
  default_quant.group_size = view->config.default_quant_group_size;
  tensors.reserve(view->num_tensors);
  for (size_t i = 0u; i < view->num_tensors; ++i) {
    const ErallmCudaTensorView& tv = view->tensors[i];
    if (tv.name == nullptr || tv.name[0] == '\0') {
      throw std::runtime_error("ErallmCudaBundleView: tensor entry has null or empty name");
    }
    if (tv.ndim < 0 || tv.ndim > 4) {
      throw std::runtime_error(std::string("tensor ") + tv.name + ": ndim out of range 0..=4");
    }
    const size_t elem_bytes = erallm::dtype_elem_bytes(tv.dtype);
    if (elem_bytes == 0u) {
      throw std::runtime_error(std::string("tensor ") + tv.name + ": unsupported dtype");
    }
    size_t numel = 1u;
    for (int32_t d_i = 0; d_i < tv.ndim; ++d_i) {
      if (tv.shape[d_i] < 0) {
        throw std::runtime_error(std::string("tensor ") + tv.name + ": negative shape dimension");
      }
      if (!erallm::checked_mul_size(numel, static_cast<size_t>(tv.shape[d_i]), numel)) {
        throw std::runtime_error(std::string("tensor ") + tv.name +
                                 ": shape element count overflow");
      }
    }
    size_t expected_bytes = 0u;
    if (!erallm::checked_mul_size(numel, elem_bytes, expected_bytes) ||
        tv.nbytes != expected_bytes) {
      throw std::runtime_error(std::string("tensor ") + tv.name +
                               ": nbytes mismatches dtype/shape");
    }
    if (tv.nbytes > 0u && tv.data == nullptr) {
      throw std::runtime_error(std::string("tensor ") + tv.name + ": data is null with nbytes > 0");
    }
    if (!tensors.emplace(std::string(tv.name), &tv).second) {
      throw std::runtime_error(std::string("ErallmCudaBundleView: duplicate tensor name '") +
                               tv.name + "'");
    }
  }
  quant_overrides.reserve(view->num_quant_overrides);
  for (size_t i = 0u; i < view->num_quant_overrides; ++i) {
    const ErallmCudaQuantHint& qh = view->quant_overrides[i];
    if (qh.name == nullptr || qh.name[0] == '\0') {
      throw std::runtime_error("ErallmCudaBundleView: quant override has null or empty name");
    }
    if ((qh.bits != 4 && qh.bits != 8) || qh.group_size <= 0) {
      throw std::runtime_error(std::string("ErallmCudaBundleView: invalid quant override for ") +
                               qh.name);
    }
    if (!quant_overrides.emplace(std::string(qh.name), QuantEntry{qh.bits, qh.group_size}).second) {
      throw std::runtime_error(
          std::string("ErallmCudaBundleView: duplicate quant override name '") + qh.name + "'");
    }
  }
}

bool BundleTensorIndex::has(const std::string& key) const {
  return tensors.find(key) != tensors.end();
}

bool BundleTensorIndex::has_prefix(const std::string& prefix) const {
  for (const auto& kv : tensors) {
    if (kv.first.compare(0u, prefix.size(), prefix) == 0) return true;
  }
  return false;
}

const ErallmCudaTensorView& BundleTensorIndex::get(const std::string& key) const {
  auto it = tensors.find(key);
  if (it == tensors.end()) {
    throw std::runtime_error("missing tensor in bundle view: '" + key + "'");
  }
  return *it->second;
}

QuantEntry BundleTensorIndex::quant_for(const std::string& base) const {
  auto it = quant_overrides.find(base);
  if (it != quant_overrides.end()) return it->second;
  return default_quant;
}

}  // namespace erallm

using erallm::BundleTensorIndex;
using erallm::chk_cublas;
using erallm::chk_cuda;
using erallm::DeviceBuf;
using erallm::HcLinearGpu;
using erallm::LayerWeightsGpu;
using erallm::QuantEntry;
using erallm::StqMatrixGpu;

// Runs only inside the create (failure path) or destroy entry, which hold this engine's device scope.
ErallmCudaEngine::~ErallmCudaEngine() {
  if (!cuda_initialized) return;
  if (probit_on && probit_stats_print && !engine_corrupted) {
    try {
      print_probit_stats("final");
    } catch (...) {
    }
  }
  if (profiler) {
    try {
      profiler->report("final");
    } catch (...) {
    }
    profiler.reset();
  }
  destroy_graphs();
  destroy_spec_state();
  ple_streamer.destroy();
  if (prefill_emb_dma_ev != nullptr) {
    (void)cudaEventDestroy(prefill_emb_dma_ev);
    prefill_emb_dma_ev = nullptr;
  }
  if (prefill_ple_dma_ev != nullptr) {
    (void)cudaEventDestroy(prefill_ple_dma_ev);
    prefill_ple_dma_ev = nullptr;
  }
  if (tok_ready_ev != nullptr) {
    (void)cudaEventDestroy(tok_ready_ev);
    tok_ready_ev = nullptr;
  }
  if (cublas != nullptr) {
    (void)cublasDestroy(cublas);
    cublas = nullptr;
  }
  side.destroy();  // drains `side.s` first; still inside the engine device scope, before `compute_stream` goes
  if (compute_stream != nullptr) {
    (void)cudaStreamDestroy(compute_stream);
    compute_stream = nullptr;
  }
}

erallm::DeviceBuf<uint16_t> ErallmCudaEngine::upload_bf16_2d(const BundleTensorIndex& idx,
                                                             const std::string& key,
                                                             uint32_t expected_rows,
                                                             uint32_t expected_cols) {
  const ErallmCudaTensorView& tv = idx.get(key);
  erallm::validate_bf16_tensor_2d(tv, key.c_str(), expected_rows, expected_cols);
  const size_t count = tv.nbytes / sizeof(uint16_t);
  DeviceBuf<uint16_t> d_buf;
  d_buf.upload_bytes(&vram, tv.data, count, true);
  return d_buf;
}

static erallm::DeviceBuf<float> upload_validated_bf16_as_f32(erallm::VramTracker* vram,
                                                             const ErallmCudaTensorView& tv) {
  const size_t count = tv.nbytes / sizeof(uint16_t);
  std::vector<float> f32(count);
  for (size_t i = 0u; i < count; ++i) {
    uint16_t raw = 0u;
    std::memcpy(&raw, tv.data + i * sizeof(uint16_t), sizeof(uint16_t));
    f32[i] = erallm::bf16_u16_to_f32(raw);
  }
  DeviceBuf<float> d_buf;
  d_buf.upload(vram, f32.data(), f32.size(), true);
  return d_buf;
}

erallm::DeviceBuf<float> ErallmCudaEngine::upload_bf16_1d_as_f32(const BundleTensorIndex& idx,
                                                                 const std::string& key,
                                                                 uint32_t expected_len) {
  const ErallmCudaTensorView& tv = idx.get(key);
  erallm::validate_bf16_tensor_1d(tv, key.c_str(), expected_len);
  return upload_validated_bf16_as_f32(&vram, tv);
}

erallm::DeviceBuf<float> ErallmCudaEngine::upload_norm_plus_one_f32(const BundleTensorIndex& idx,
                                                                    const std::string& key,
                                                                    uint32_t expected_len) {
  const ErallmCudaTensorView& tv = idx.get(key);
  erallm::validate_bf16_tensor_1d(tv, key.c_str(), expected_len);
  if (cfg.norm_zero_centred == 0) return upload_validated_bf16_as_f32(&vram, tv);
  // Recipe B `norm_convention = "zero_centred"`: exact HF `w`, the plus-one is applied here in FP32.
  const size_t count = tv.nbytes / sizeof(uint16_t);
  std::vector<float> f32(count);
  for (size_t i = 0u; i < count; ++i) {
    uint16_t raw = 0u;
    std::memcpy(&raw, tv.data + i * sizeof(uint16_t), sizeof(uint16_t));
    f32[i] = 1.0f + erallm::bf16_u16_to_f32(raw);
  }
  DeviceBuf<float> d_buf;
  d_buf.upload(&vram, f32.data(), f32.size(), true);
  return d_buf;
}

erallm::DeviceBuf<float> ErallmCudaEngine::upload_bf16_conv1d_as_f32(const BundleTensorIndex& idx,
                                                                     const std::string& key,
                                                                     uint32_t expected_channels,
                                                                     uint32_t expected_klen) {
  const ErallmCudaTensorView& tv = idx.get(key);
  erallm::validate_bf16_conv1d_tensor(tv, key.c_str(), expected_channels, expected_klen);
  return upload_validated_bf16_as_f32(&vram, tv);
}

erallm::DeviceBuf<uint16_t> ErallmCudaEngine::load_affine_as_bf16(const BundleTensorIndex& idx,
                                                                  const std::string& base,
                                                                  uint32_t expected_rows,
                                                                  uint32_t expected_cols) {
  if (w6pre::affine_site_is_raw_bf16(idx, base)) {  // Recipe B `CODEC_RAW` BF16 `{base}.weight`
    return upload_bf16_2d(idx, base + ".weight", expected_rows, expected_cols);
  }
  const QuantEntry q = idx.quant_for(base);
  const ErallmCudaTensorView& w_tv = idx.get(base + ".weight");
  const ErallmCudaTensorView& s_tv = idx.get(base + ".scales");
  const ErallmCudaTensorView& b_tv = idx.get(base + ".biases");
  size_t n_rows = 0u, k_words = 0u, k_cols = 0u, n_groups = 0u;
  erallm::validate_affine_tensor_shape(w_tv, s_tv, b_tv, q.bits, q.group_size, base.c_str(),
                                       expected_rows, expected_cols, n_rows, k_words, k_cols,
                                       n_groups);

  std::vector<uint32_t> w_u32(n_rows * k_words);
  std::vector<uint16_t> sc(n_rows * n_groups);
  std::vector<uint16_t> bi(n_rows * n_groups);
  std::memcpy(w_u32.data(), w_tv.data, w_tv.nbytes);
  std::memcpy(sc.data(), s_tv.data, s_tv.nbytes);
  std::memcpy(bi.data(), b_tv.data, b_tv.nbytes);

  std::vector<float> f32(n_rows * k_cols);
  erallm::dequant_affine_rows_f32_checked(w_u32.data(), sc.data(), bi.data(), n_rows, k_words,
                                          q.bits, q.group_size, sc.size(), bi.size(), f32.data());
  std::vector<uint16_t> u16(f32.size());
  for (size_t i = 0u; i < f32.size(); ++i) {
    u16[i] = erallm::f32_to_bf16_u16_rne(f32[i]);
  }
  DeviceBuf<uint16_t> d_buf;
  d_buf.upload(&vram, u16.data(), u16.size(), true);
  return d_buf;
}

erallm::HcLinearGpu ErallmCudaEngine::load_affine_hc(const BundleTensorIndex& idx,
                                                     const std::string& base,
                                                     uint32_t expected_rows,
                                                     uint32_t expected_cols) {
  if (w6pre::affine_site_is_raw_bf16(
          idx, base)) {  // Recipe B `CODEC_RAW`: the BF16 (non-a8) HC / PLE path
    HcLinearGpu raw;
    raw.R = expected_rows;
    raw.K = expected_cols;
    raw.is_a8 = false;
    raw.weight_bf16 = upload_bf16_2d(idx, base + ".weight", expected_rows, expected_cols);
    return raw;
  }
  const QuantEntry q = idx.quant_for(base);
  const ErallmCudaTensorView& w_tv = idx.get(base + ".weight");
  const ErallmCudaTensorView& s_tv = idx.get(base + ".scales");
  const ErallmCudaTensorView& b_tv = idx.get(base + ".biases");
  size_t n_rows = 0u, k_words = 0u, k_cols = 0u, n_groups = 0u;
  erallm::validate_affine_tensor_shape(w_tv, s_tv, b_tv, q.bits, q.group_size, base.c_str(),
                                       expected_rows, expected_cols, n_rows, k_words, k_cols,
                                       n_groups);

  HcLinearGpu out;
  out.R = static_cast<uint32_t>(n_rows);
  out.K = static_cast<uint32_t>(k_cols);
  if (q.bits == 8 && q.group_size == 64 && (out.K % 64u) == 0u) {
    out.is_a8 = true;
    out.weight_u32.upload_bytes(&vram, w_tv.data, n_rows * k_words, true);
    out.scales_bf16.upload_bytes(&vram, s_tv.data, n_rows * n_groups, true);
    out.biases_bf16.upload_bytes(&vram, b_tv.data, n_rows * n_groups, true);
  } else {
    out.is_a8 = false;
    out.weight_bf16 = load_affine_as_bf16(idx, base, expected_rows, expected_cols);
  }
  return out;
}

erallm::StqMatrixGpu ErallmCudaEngine::load_stq(const BundleTensorIndex& idx,
                                                const std::string& base, uint32_t expected_K,
                                                uint32_t expected_N) {
  switch (w6pre::dense_codec(idx, base)) {
    case w6pre::LinearCodec::RawBf16: {  // Recipe B dense trunk: `{base}.weight` BF16 [N, K]
      StqMatrixGpu m;
      m.K = expected_K;
      m.N = expected_N;
      m.rate_n = w6pre::kNonStqRate;
      m.kind = erallm::DenseKind::Bf16;
      m.weight_bf16 = upload_bf16_2d(idx, base + ".weight", expected_N, expected_K);
      return m;
    }
    case w6pre::LinearCodec::Affine: {  // Recipe B lm_head: affine-8b/g64 kept packed
      const QuantEntry q = idx.quant_for(base);
      const ErallmCudaTensorView& w_tv = idx.get(base + ".weight");
      const ErallmCudaTensorView& s_tv = idx.get(base + ".scales");
      const ErallmCudaTensorView& b_tv = idx.get(base + ".biases");
      size_t n_rows = 0u, k_words = 0u, k_cols = 0u, n_groups = 0u;
      erallm::validate_affine_tensor_shape(w_tv, s_tv, b_tv, q.bits, q.group_size, base.c_str(),
                                           expected_N, expected_K, n_rows, k_words, k_cols,
                                           n_groups);
      if (!w6pre::dense_affine_supported(q.bits, q.group_size, static_cast<uint32_t>(k_cols))) {
        throw std::runtime_error(base +
                                 ": affine dense linear needs bits=8, group_size=64, K % 64 == 0");
      }
      StqMatrixGpu m;
      m.K = expected_K;
      m.N = expected_N;
      m.rate_n = w6pre::kNonStqRate;
      m.kind = erallm::DenseKind::Affine8;
      m.a8_u32.upload_bytes(&vram, w_tv.data, n_rows * k_words, true);
      m.a8_scales.upload_bytes(&vram, s_tv.data, n_rows * n_groups, true);
      m.a8_biases.upload_bytes(&vram, b_tv.data, n_rows * n_groups, true);
      return m;
    }
    case w6pre::LinearCodec::Stq:
      break;
  }
  const ErallmCudaTensorView& tm = idx.get(base + ".trellis");
  const ErallmCudaTensorView& sm = idx.get(base + ".suh");
  const ErallmCudaTensorView& vm = idx.get(base + ".svh");
  int32_t rn = 0;
  erallm::validate_stq_tensor_shape(tm, sm, vm, base.c_str(), expected_K, expected_N, rn);

  const size_t tr_u32_cnt = tm.nbytes / sizeof(uint32_t);
  StqMatrixGpu m;
  m.K = expected_K;
  m.N = expected_N;
  m.rate_n = rn;
  m.trellis_u32.upload_bytes(&vram, tm.data, tr_u32_cnt, true);
  m.suh_f16.upload_bytes(&vram, sm.data, expected_K, true);
  m.svh_f16.upload_bytes(&vram, vm.data, expected_N, true);
  return m;
}

namespace {

// Production validators of the host-only preflight (`w6pre::BundlePreflight`): the same checks the uploads run.
struct HostTensorValidators {
  using Tv = ErallmCudaTensorView;
  static void bf16_1d(const Tv& t, const char* k, uint32_t n) {
    erallm::validate_bf16_tensor_1d(t, k, n);
  }
  static void bf16_2d(const Tv& t, const char* k, uint32_t r, uint32_t c) {
    erallm::validate_bf16_tensor_2d(t, k, r, c);
  }
  static void conv1d(const Tv& t, const char* k, uint32_t ch, uint32_t kl) {
    erallm::validate_bf16_conv1d_tensor(t, k, ch, kl);
  }
  static uint32_t affine(const Tv& w, const Tv& s, const Tv& b, int32_t bits, int32_t gs,
                         const char* base, uint32_t rows, uint32_t cols) {
    size_t n_rows = 0u, k_words = 0u, k_cols = 0u, n_groups = 0u;
    erallm::validate_affine_tensor_shape(w, s, b, bits, gs, base, rows, cols, n_rows, k_words,
                                         k_cols, n_groups);
    return static_cast<uint32_t>(k_cols);
  }
  static int32_t stq(const Tv& tr, const Tv& su, const Tv& sv, const char* base, uint32_t K,
                     uint32_t N) {
    int32_t rn = 0;
    erallm::validate_stq_tensor_shape(tr, su, sv, base, K, N, rn);
    return rn;
  }
  static uint32_t moe(const Tv& gt, const Tv& gs, const Tv& gv, const Tv& ut, const Tv& us,
                      const Tv& uv, const Tv& dt, const Tv& ds, const Tv& dv, uint32_t D,
                      uint32_t moe_i) {
    uint32_t eg = 0u;
    erallm::validate_moe_group_triple(gt, gs, gv, ut, us, uv, dt, ds, dv, D, moe_i, eg);
    return eg;
  }
};

}  // namespace
#include "cuda_engine_load_part2.cuh"
