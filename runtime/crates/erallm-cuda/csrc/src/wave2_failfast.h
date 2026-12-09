// Wave 2A (`ERALLM_CUDA_GDN_CHUNK_PF=1`) and Wave 2B (`ERALLM_CUDA_TRELLIS_PREFILL_V2=1|2`,
// `ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T=1`) fail-fast decisions. Plain C++ (no CUDA types), so the CPU unit
// tests exercise the exact predicates the host launchers use. An explicit opt-in never silently falls back:
// an SM75 device, an sm_75 SASS image or sm_75 PTX JIT-compiled onto a newer GPU returns
// cudaErrorUnsupportedPtxVersion (222); bad arguments for an opted-in launch return cudaErrorInvalidValue (1).
#pragma once

// clang-format off
#include "trellis_smallm_check.h"

#include <atomic>
#include <cstdint>
// clang-format on

namespace wave2ff {

constexpr int kCudaErrorInvalidValue = 1;             // cudaErrorInvalidValue
constexpr int kCudaErrorUnsupportedPtxVersion = 222;  // cudaErrorUnsupportedPtxVersion

// Host capability probe with per-device cache. cc_major >= 8 is checked first (`get_func_vers` is never
// called on a pre-SM80 device), then ptxVersion >= 80 AND binaryVersion >= 80 of the loaded image.
// Query errors propagate unchanged without touching the cache; only completed verdicts are cached
// (1 = supported, 2 = unsupported).
template <typename GetMajorFn, typename GetFuncVersFn>
inline int probe_sm80_mma_impl(int dev, std::atomic<int> (&cache)[64], GetMajorFn get_major,
                               GetFuncVersFn get_func_vers, bool* out_ok) {
  if (dev >= 0 && dev < 64) {
    const int cached = cache[dev].load(std::memory_order_acquire);
    if (cached != 0) {
      *out_ok = (cached == 1);
      return 0;
    }
  }
  int major = 0;
  const int e1 = get_major(dev, &major);
  if (e1 != 0) return e1;
  bool ok = (major >= 8);
  if (ok) {
    int ptx_ver = 0, bin_ver = 0;
    const int e2 = get_func_vers(&ptx_ver, &bin_ver);
    if (e2 != 0) return e2;
    ok = (ptx_ver >= 80 && bin_ver >= 80);
  }
  if (dev >= 0 && dev < 64) {
    cache[dev].store(ok ? 1 : 2, std::memory_order_release);
  }
  *out_ok = ok;
  return 0;
}

// Explicit opt-in SM80+ gate. Not opted in: 0, `*out_on = false`, `probe` is never called (0 CUDA calls).
// Opted in: a probe (query) error is returned unchanged and never reported as unsupported; a completed
// "unsupported" verdict returns 222 with `*out_log_unsupported = true` (one stderr line by the caller).
template <typename ProbeFn>
inline int require_sm80_opt_in(bool opted_in, ProbeFn probe, bool* out_on,
                               bool* out_log_unsupported) {
  *out_on = false;
  *out_log_unsupported = false;
  if (!opted_in) return 0;
  bool ok = false;
  const int err = probe(&ok);  // sequenced before `ok` is read
  if (err != 0) return err;
  if (!ok) {
    *out_log_unsupported = true;
    return kCudaErrorUnsupportedPtxVersion;
  }
  *out_on = true;
  return 0;
}

// ---------------------------------------------------------------------------------------------
// Wave 2A: `launch_gdn_prefill_dispatch` routing.
// ---------------------------------------------------------------------------------------------
constexpr int GDN_ROUTE_FP32 = 0;
constexpr int GDN_ROUTE_CHUNK = 1;

inline bool aligned16_nonnull(const void* p) {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// Every pointer non-null and aligned to its element type.
template <typename... Ts>
inline bool all_elem_ok(const Ts*... p) {
  return (trellis::smallm_check::elem_ptr_ok(p) && ...);
}

// Chunk-WY operand contract: Q / K / V / Y 16B aligned (non-null), G / B / state float-aligned
// (non-null), and FP32 row strides a multiple of 4.
inline bool gdn_chunk_args_aligned(const float* q, const float* k, const float* v, const float* g,
                                   const float* b, const float* state, const float* y,
                                   uint32_t q_stride_t, uint32_t k_stride_t, uint32_t v_stride_t) {
  return aligned16_nonnull(q) && aligned16_nonnull(k) && aligned16_nonnull(v) &&
         aligned16_nonnull(y) && all_elem_ok(g, b, state) &&
         ((q_stride_t | k_stride_t | v_stride_t) & 3u) == 0u;
}

// Every scratch sub-slab present, properly aligned (`uv`, `w_h`, `sc_h` use 16B vector loads; `gcum`,
// `norms`, `flag`, `done` use element-aligned loads), and sized for T (`GdnChunkScratch` or test mirror).
template <class Scratch>
inline bool gdn_chunk_scratch_ok(const Scratch& s, uint32_t T) {
  return aligned16_nonnull(s.uv) && aligned16_nonnull(s.w_h) && aligned16_nonnull(s.sc_h) &&
         all_elem_ok(s.gcum, s.norms, s.flag, s.done) && T <= s.cap_t;
}

// Deterministic routing: opt-in off or an ineligible shape (`erallm::gdn_chunk_shape_eligible`, e.g. T < 64)
// routes to exact FP32 without calling `ready`. Opted in with an eligible shape: `ready` (the SM80+ gate)
// errors pass through, then misaligned operands or missing / undersized scratch return
// cudaErrorInvalidValue with `*out_bad_args = true`; never a silent FP32 fallback.
template <typename ReadyFn>
inline int gdn_dispatch_route(bool env_on, bool shape_eligible, bool aligned, bool scratch_ok,
                              ReadyFn ready, int* out_route, bool* out_bad_args) {
  *out_route = GDN_ROUTE_FP32;
  *out_bad_args = false;
  if (!env_on || !shape_eligible) return 0;
  bool is_ready = false;
  const int err = ready(&is_ready);  // sequenced before `is_ready` is read
  if (err != 0) return err;
  if (!is_ready) return kCudaErrorUnsupportedPtxVersion;
  if (!aligned || !scratch_ok) {
    *out_bad_args = true;
    return kCudaErrorInvalidValue;
  }
  *out_route = GDN_ROUTE_CHUNK;
  return 0;
}

// ---------------------------------------------------------------------------------------------
// Wave 2B: v2 launcher argument contract (`launch_trellis_{dense,moe}_mma_prefill_v2`).
// mode 0 forwards to v1 unchanged; mode 1 | 2 requires valid arguments; any other mode is rejected.
// ---------------------------------------------------------------------------------------------
constexpr int PV2_ROUTE_V1 = 0;
constexpr int PV2_ROUTE_V2 = 1;
// Largest 128-aligned dim where `for (uint32_t i = tid; i < dim; i += 256u)` cannot wrap uint32_t
// (max index 0xFFFFFEFFu + 256u == UINT32_MAX).
constexpr uint32_t kMaxPrepDim = 0xFFFFFF00u;

inline int pv2_launch_route(int mode, bool args_ok, int* out_route) {
  *out_route = PV2_ROUTE_V1;
  if (mode == 0) return 0;
  if ((mode != 1 && mode != 2) || !args_ok) return kCudaErrorInvalidValue;
  *out_route = PV2_ROUTE_V2;
  return 0;
}

// Dense v2: cp.async sources (x_prep FP16, trellis) 16B aligned; row scales, svh, y element-aligned;
// 1 <= T <= 65535 * 64 (no T + 63 wrap), K and N positive 128-multiples <= kMaxPrepDim.
inline bool pv2_dense_args_ok(const uint16_t* x_prep_f16, const float* row_scales,
                              const uint32_t* trellis_u32, const uint16_t* svh_f16,
                              const float* y_out, uint32_t T, uint32_t K, uint32_t N) {
  return T > 0u && T <= 65535u * 64u && K > 0u && K <= kMaxPrepDim && (K & 127u) == 0u && N > 0u &&
         N <= kMaxPrepDim && (N & 127u) == 0u && aligned16_nonnull(x_prep_f16) &&
         aligned16_nonnull(trellis_u32) && all_elem_ok(row_scales, svh_f16, y_out);
}

// MoE v2 shape + the three FP16 activation planes the v2 kernels read with cp.async (16B aligned); the
// launcher also requires every other operand pointer to pass `all_elem_ok`.
inline bool pv2_moe_args_ok(const uint16_t* a_gate_f16, const uint16_t* a_up_f16,
                            const uint16_t* a_dn_f16, uint32_t max_tiles, uint32_t D, uint32_t I,
                            uint32_t topk) {
  return max_tiles > 0u && max_tiles <= 65535u && D > 0u && D <= kMaxPrepDim && (D & 127u) == 0u &&
         I > 0u && I <= kMaxPrepDim && (I & 127u) == 0u && topk > 0u &&
         aligned16_nonnull(a_gate_f16) && aligned16_nonnull(a_up_f16) &&
         aligned16_nonnull(a_dn_f16);
}

}  // namespace wave2ff

namespace trellis {
// 0-GPU linked self-test (`trellis_mma_prefill_v2.cu`): writes the three opt-in probe results
// (`trellis_prefill_v2_mode`, `trellis_dense_fused_all_t`, `q4pre::gdn_chunk_runtime_ready`) and returns how many
// bad-argument v2 launches did NOT return cudaErrorInvalidValue.
int wave2_failfast_selftest_0gpu(int pv2_mode, bool fused_on, bool gdn_on, int out_probe_rc[3]);
}  // namespace trellis
