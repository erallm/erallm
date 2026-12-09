// CUDA Wave 5B decode: L2-streaming STQ GEMV (`ERALLM_CUDA_WAVE5_L2_STREAM`) and zero-extra-launch
// Split-K HC4 decode/verify (`ERALLM_CUDA_WAVE5_HC_SPLITK`). Portable host helpers (env parsing, SM80
// capability probe core, argument contracts, cp.async ring indexing, Split-K fold order) are CPU-tested
// in `tests/test_wave5b_decode_ref.h`; device pipelines and launcher declarations follow below.
#pragma once

// clang-format off
#include "trellis_gemv_core.cuh"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
// clang-format on

#if defined(__CUDACC__) || defined(ERALLM_HAS_CUDA)
// clang-format off
#include <cuda_runtime.h>
// clang-format on
#endif

#if defined(__CUDACC__)
#define W5B_HD __host__ __device__ __forceinline__
#else
#define W5B_HD inline
#endif

namespace w5 {

// ---- Error codes as plain ints so the CPU suite needs no CUDA headers (0 = cudaSuccess) ----
constexpr int kErrInvalidValue = 1;
constexpr int kErrUnsupportedPtx = 222;
#if defined(__CUDACC__) || defined(ERALLM_HAS_CUDA)
static_assert(kErrInvalidValue == static_cast<int>(cudaErrorInvalidValue), "cuda enum");
static_assert(kErrUnsupportedPtx == static_cast<int>(cudaErrorUnsupportedPtxVersion), "cuda enum");
#endif

constexpr const char* kEnvL2Stream = "ERALLM_CUDA_WAVE5_L2_STREAM";
constexpr const char* kEnvHcSplitK = "ERALLM_CUDA_WAVE5_HC_SPLITK";

// unset / "" / "0" -> OFF, "1" -> ON, anything else throws (engine init calls this before cudaSetDevice).
inline bool parse_wave5_env(const char* name, const char* v) {
  if (v == nullptr || v[0] == '\0') return false;
  if (v[0] == '0' && v[1] == '\0') return false;
  if (v[0] == '1' && v[1] == '\0') return true;
  throw std::runtime_error(std::string(name) + " must be unset, empty, \"0\" or \"1\" (got \"" + v +
                           "\")");
}

// ---- SM80+ capability probe core (fake-query testable) ----
// Per-device cached determination: 0 = unknown, 1 = supported, 2 = device < sm_80, 3 = image < sm_80.
enum : int { kCapUnknown = 0, kCapSupported = 1, kCapNoDevice = 2, kCapNoImage = 3 };
constexpr const char* kCapQueryFailed = "CUDA capability query failed";

inline const char* cap_unsupported_reason(int code) {
  if (code == kCapNoDevice) return "CUDA device compute capability < sm_80";
  if (code == kCapNoImage)
    return "Wave 5B kernel PTX or SASS < sm_80 (sm_75 build or sm_75 PTX JIT)";
  return nullptr;
}

// Returns 0 iff every query succeeded (`*out_supported` is the completed verdict, `*out_reason` is
// nullptr when supported). A failing query returns its raw error (any value, including 222) uncached
// with `*out_supported = false`. `major < 8` completes (and caches) BEFORE any `get_vers` call; each
// query's out-param is read only after that query returned.
template <typename GetMajorFn, typename GetVersFn>
inline int probe_sm80_impl(int dev, std::atomic<int> (&cache)[64], int n_kernels,
                           GetMajorFn get_major, GetVersFn get_vers, bool* out_supported,
                           const char** out_reason) {
  *out_supported = false;
  *out_reason = kCapQueryFailed;
  const bool cacheable = dev >= 0 && dev < 64;
  int code = cacheable ? cache[dev].load(std::memory_order_acquire) : kCapUnknown;
  if (code == kCapUnknown) {
    int major = 0;
    const int e_major = get_major(dev, &major);
    if (e_major != 0) return e_major;
    if (major < 8) {
      code = kCapNoDevice;
    } else {
      bool image_ok = true;
      for (int k = 0; k < n_kernels; ++k) {
        int ptx = 0, bin = 0;
        const int e_vers = get_vers(k, &ptx, &bin);
        if (e_vers != 0) return e_vers;
        image_ok = image_ok && ptx >= 80 && bin >= 80;
      }
      code = image_ok ? kCapSupported : kCapNoImage;
    }
    if (cacheable) cache[dev].store(code, std::memory_order_release);
  }
  *out_supported = (code == kCapSupported);
  *out_reason = cap_unsupported_reason(code);
  return 0;
}

// Query errors pass through unchanged (no log); a completed "unsupported" returns 222 + a log reason.
inline int require_verdict(int probe_err, bool supported, const char* reason,
                           const char** out_log_reason) {
  *out_log_reason = nullptr;
  if (probe_err != 0) return probe_err;
  if (supported) return 0;
  *out_log_reason = (reason != nullptr) ? reason : "SM80+ required";
  return kErrUnsupportedPtx;
}

// ---- Argument contracts (checked before any launch) ----
inline bool aligned_to(const void* p, uintptr_t a) {
  return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
}
inline bool ptr_aligned(const void* p, uintptr_t a) {
  return p != nullptr && aligned_to(p, a);
}
inline bool opt_ptr_aligned(const void* p, uintptr_t a) {
  return p == nullptr || aligned_to(p, a);
}

// RATE_N == 96 streams 12 x 16B cp.async chunks per tile (16B base); other rates load uint32_t (4B).
inline bool dense_l2_trellis_ok(int rate_n, const void* trellis) {
  return ptr_aligned(trellis, rate_n == 96 ? 16u : 4u);
}

// Guard `(dim >> 7) * (sk + 1)` against 32-bit wrap when `sk = split_k - 1` (and CUDA grid.y <= 65535).
inline bool split_k_bounds_ok(uint32_t dim, uint32_t split_k) {
  if (dim == 0u || (dim & 127u) != 0u || split_k == 0u || split_k > (dim >> 7u) ||
      split_k > 65535u) {
    return false;
  }
  return static_cast<uint64_t>(dim >> 7u) * static_cast<uint64_t>(split_k) <= 0xFFFFFFFFull;
}

// Wave 5B ragged MoE shape bounds: split-K partition bounds + 32-bit slot-counter non-aliasing.
inline bool ragged_moe_w5_shape_ok(uint32_t D, uint32_t I, uint32_t num_experts, uint32_t topk,
                                   uint32_t split_k_gu, uint32_t split_k_dn) {
  if (num_experts == 0u || topk == 0u || topk > 65535u || 2u * split_k_gu > 65535u) return false;
  if (!split_k_bounds_ok(D, split_k_gu) || !split_k_bounds_ok(I, split_k_dn)) return false;
  const uint64_t max_ctr_gu = static_cast<uint64_t>(topk) * static_cast<uint64_t>(I >> 7u) - 1ull;
  const uint64_t max_ctr_dn = static_cast<uint64_t>(topk) * static_cast<uint64_t>(D >> 7u) - 1ull;
  return max_ctr_gu <= 0xFFFFFFFFull && max_ctr_dn <= 0xFFFFFFFFull;
}

constexpr uint32_t kHcSplitK = 4u;    // S_k: K = h_dim split into 4 column chunks
constexpr uint32_t kHcSkBlock = 64u;  // 2 warps per (row, split, token) CTA
constexpr uint32_t kHcMaxM = 6u;      // == erallm::SPEC_M_MAX
constexpr uint32_t kHcWriteMaxD =
    8u * 256u;  // k_hc_write_and_rms_norm_w5 caches 8 values per thread

// Shared HC4 shape predicate used by engine load and both Wave 5B HC launchers.
inline bool hc_splitk_base_dims_ok(uint32_t D, uint32_t hc) {
  if (hc != 4u || D == 0u || D > kHcWriteMaxD) return false;
  return ((static_cast<uint64_t>(hc) * static_cast<uint64_t>(D)) & 255u) == 0u;
}
inline bool hc_splitk_dims_ok(uint32_t D, uint32_t hc_lr, uint32_t hc) {
  return hc_splitk_base_dims_ok(D, hc) && hc_lr != 0u && hc_lr <= 1024u && (hc_lr & 63u) == 0u;
}

W5B_HD uint32_t hc_sk_n_rows(uint32_t hc_lr, uint32_t hc) {
  return hc_lr + hc;
}
W5B_HD size_t hc_partials_floats(uint32_t max_m, uint32_t hc_lr, uint32_t hc) {
  return static_cast<size_t>(max_m) * hc_sk_n_rows(hc_lr, hc) * kHcSplitK;
}
// `hc_dn_partials[((t * n_rows) + row) * 4 + split]`, rows [0, hc_lr) = down, [hc_lr, hc_lr + hc) = inject.
W5B_HD size_t hc_partial_index(uint32_t t, uint32_t n_rows, uint32_t row, uint32_t split) {
  return (static_cast<size_t>(t) * n_rows + row) * kHcSplitK + split;
}
// Fixed deterministic fold of the 4 split partials.
W5B_HD float hc_sk_fold4(float p0, float p1, float p2, float p3) {
  return (p0 + p1) + (p2 + p3);
}

// Down-kernel block -> logical row: the heavier BF16 inject rows take blockIdx.x < hc (wave 1).
struct HcSkRow {
  bool inj;
  uint32_t row;
};
W5B_HD HcSkRow hc_sk_map_block(uint32_t bid, bool has_inj, uint32_t hc_lr, uint32_t hc) {
  if (has_inj && bid < hc) return {true, hc_lr + bid};
  return {false, bid - (has_inj ? hc : 0u)};
}

// Split-K down + up pair: shared HC4 dims (`hc == 4`, `D <= 2048`, `hc*D % 256 == 0`, `hc_lr in [64..1024]`),
// `M in [1..6]`, natural/vector alignments on every dereferenced pointer, and w_inj/inj_out paired.
inline bool hc_splitk_args_ok(const void* normed, const void* w_dn, const void* sc_dn,
                              const void* bi_dn, const void* w_up, const void* sc_up,
                              const void* bi_up, const void* w_inj, const void* inj_out,
                              const void* partials, const void* xa_f32, const void* xa_bf16,
                              uint32_t M, uint32_t D, uint32_t hc_lr, uint32_t hc) {
  if (M == 0u || M > kHcMaxM || !hc_splitk_dims_ok(D, hc_lr, hc)) return false;
  if (!ptr_aligned(normed, 16u) || !ptr_aligned(w_dn, 16u) || !ptr_aligned(sc_dn, 2u) ||
      !ptr_aligned(bi_dn, 2u) || !ptr_aligned(w_up, 8u) || !ptr_aligned(sc_up, 2u) ||
      !ptr_aligned(bi_up, 2u) || !ptr_aligned(partials, 16u) || !ptr_aligned(xa_f32, 4u) ||
      !opt_ptr_aligned(xa_bf16, 2u)) {
    return false;
  }
  if ((w_inj == nullptr) != (inj_out == nullptr)) return false;
  return w_inj == nullptr || (aligned_to(w_inj, 16u) && aligned_to(inj_out, 2u));
}

// Fused write + RMSNorm: shared HC4 dims, `M in [1..6]`, natural scalar alignments, paired next-norm args.
inline bool hc_write_w5_args_ok(const void* h_in, const void* branch, const void* inj,
                                const void* w_norm, const void* h_out, const void* normed,
                                uint32_t M, uint32_t D, uint32_t hc) {
  if (M == 0u || M > kHcMaxM || !hc_splitk_base_dims_ok(D, hc)) return false;
  if (!ptr_aligned(h_in, 4u) || !ptr_aligned(branch, 4u) || !ptr_aligned(inj, 2u) ||
      !ptr_aligned(h_out, 4u)) {
    return false;
  }
  if ((w_norm == nullptr) != (normed == nullptr)) return false;
  return w_norm == nullptr || (aligned_to(w_norm, 4u) && aligned_to(normed, 2u));
}

// ---- RATE_N == 96 warp-private cp.async ring (D_PIPE = 3 tiles of 48 u32 = 12 x 16B chunks) ----
constexpr uint32_t kD96Pipe = 3u;
constexpr uint32_t kD96Words = 48u;
constexpr uint32_t kD96Chunks = 12u;
constexpr uint32_t kD96RingWords = kD96Pipe * kD96Words;  // 576 B per warp, 4.5 KiB per 8-warp CTA

W5B_HD uint32_t d96_next_slot(uint32_t slot) {
  return (slot + 1u == kD96Pipe) ? 0u : (slot + 1u);
}

// Same window as `stq_lane_read_hoisted<96>` but from a 48-word shared-memory tile copy.
W5B_HD trellis::U32Pair d96_read_tile(const uint32_t* tile, const trellis::StqLaneAddr<96>& a) {
  const uint32_t w0 = tile[a.off0];
  const uint32_t w1 = tile[a.off1];
  if (a.odd) return {w0, w1};
  const uint32_t w2 = tile[a.off2];
  return {trellis::stq_funnel32(w0, w1, 16u), trellis::stq_funnel32(w1, w2, 16u)};
}
#undef W5B_HD

#if defined(__CUDACC__)
// Pure-streaming (`ld.global.cs`) 2-tile K loop: same accumulation order as `dense_gemv_kloop_2tile`.
template <uint32_t RATE_N>
__device__ __forceinline__ void dense_kloop_cs(const uint32_t* __restrict__ wp, size_t row_stride_w,
                                               const trellis::StqLaneAddr<RATE_N>& addr,
                                               const float* __restrict__ s_xprep, uint32_t tk_cnt,
                                               uint32_t prow, float& a0, float& a1, float& a2,
                                               float& a3) {
  const size_t stride2 = row_stride_w * 2u;
  for (uint32_t tkl = 0u; tkl < tk_cnt; tkl += 2u) {
    const uint32_t sb0 = tkl * 16u + prow;
    const uint32_t sb1 = sb0 + 16u;
    trellis::stq_accum_2tile_lane_hoisted_cs<RATE_N>(
        wp, row_stride_w, addr, s_xprep[sb0], s_xprep[sb0 + 1u], s_xprep[sb0 + 8u],
        s_xprep[sb0 + 9u], s_xprep[sb1], s_xprep[sb1 + 1u], s_xprep[sb1 + 8u], s_xprep[sb1 + 9u],
        a0, a1, a2, a3);
    wp += stride2;
  }
}

// RATE_N == 96: warp-private 3-stage `cp.async.cg ... L2::cache_hint` (evict_first) ring. Lanes 0..11
// copy one 16B chunk each per tile (12 global loads instead of 80); only __syncwarp() orders the ring.
// Tile-by-tile `stq_accum_1tile_bits` == the baseline 2-tile order (bits0 then bits1): 0-ULP identical.
__device__ __forceinline__ void dense_kloop_d96(const uint32_t* __restrict__ wp,
                                                size_t row_stride_w,
                                                const trellis::StqLaneAddr<96>& addr,
                                                const float* __restrict__ s_xprep, uint32_t tk_cnt,
                                                uint32_t prow, uint32_t warp_id, uint32_t lane,
                                                float& a0, float& a1, float& a2, float& a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) uint32_t s_ring[8u * kD96RingWords];
  uint32_t* ring = s_ring + warp_id * kD96RingWords;
  const uint32_t ring_sa = static_cast<uint32_t>(__cvta_generic_to_shared(ring)) + lane * 16u;
  uint64_t pol = 0u;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  const uint32_t* src = wp + lane * 4u;
  uint32_t wr_slot = 0u, rd_slot = 0u;
  auto issue = [&](uint32_t t) {
    if (t < tk_cnt && lane < kD96Chunks) {
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(
                       ring_sa + wr_slot * (kD96Words * 4u)),
                   "l"(src + static_cast<size_t>(t) * row_stride_w), "l"(pol)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    wr_slot = d96_next_slot(wr_slot);
  };
  issue(0u);
  issue(1u);
  for (uint32_t t = 0u; t < tk_cnt; ++t) {
    issue(t + 2u);
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    __syncwarp();
    const uint32_t sb = t * 16u + prow;
    const trellis::U32Pair bits = d96_read_tile(ring + rd_slot * kD96Words, addr);
    trellis::stq_accum_1tile_bits<96u>(bits, s_xprep[sb], s_xprep[sb + 1u], s_xprep[sb + 8u],
                                       s_xprep[sb + 9u], a0, a1, a2, a3);
    rd_slot = d96_next_slot(rd_slot);
    __syncwarp();
  }
#else
  // Unreachable: every Wave 5B launcher requires SM80+ kernels and device before launching.
  (void)wp;
  (void)row_stride_w;
  (void)addr;
  (void)s_xprep;
  (void)tk_cnt;
  (void)prow;
  (void)warp_id;
  (void)lane;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  __trap();
#endif
}
#endif  // __CUDACC__

}  // namespace w5

#if defined(__CUDACC__) || defined(ERALLM_HAS_CUDA)
namespace trellis {
struct BatchedDenseDesc;
}

namespace w5 {
// SM80+ verdicts for the Wave 5B kernels (cached per device; query errors uncached). `require_*` returns
// cudaErrorUnsupportedPtxVersion with ONE stderr line on sm < 80 / sm_75 SASS / sm_75 PTX JIT.
cudaError_t probe_l2_stream(bool* out_supported, const char** out_reason);
cudaError_t require_l2_stream(const char* caller);
void moe_w5_kernel_ptrs(const void* out[2]);
cudaError_t probe_hc_splitk(bool* out_supported, const char** out_reason);
cudaError_t require_hc_splitk(const char* caller);

// Part A: L2-streaming dense / fused GDN-out / batched GEMV (same shapes and outputs as the baseline).
cudaError_t launch_trellis_dense_gemv_w5(int rate_n, const float* x, const uint32_t* trellis_u32,
                                         const uint16_t* suh_f16, const uint16_t* svh_f16,
                                         float* workspace, uint32_t* counters, float* y_out,
                                         uint32_t K, uint32_t N, uint32_t split_k,
                                         cudaStream_t stream);
cudaError_t launch_trellis_gdn_out_fused_gemv_w5(int rate_n, const float* y_raw, const float* z_in,
                                                 const float* norm_w, const uint32_t* trellis_u32,
                                                 const uint16_t* suh_f16, const uint16_t* svh_f16,
                                                 float* workspace, uint32_t* counters, float* y_out,
                                                 uint32_t K, uint32_t N, uint32_t split_k,
                                                 float eps, cudaStream_t stream);
cudaError_t launch_trellis_batched_dense_gemv_w5(int rate_n, const float* x,
                                                 const trellis::BatchedDenseDesc& desc,
                                                 float* workspace, uint32_t* counters, uint32_t K,
                                                 uint32_t split_k, cudaStream_t stream);
cudaError_t launch_trellis_ragged_moe_w5(
    const float* x, const int32_t* topk_ids, const float* topk_weights, const int32_t* gate_rates,
    const int64_t* gate_trellis_p, const int64_t* gate_suh_p, const int64_t* gate_svh_p,
    const int32_t* up_rates, const int64_t* up_trellis_p, const int64_t* up_suh_p,
    const int64_t* up_svh_p, const int32_t* down_rates, const int64_t* down_trellis_p,
    const int64_t* down_suh_p, const int64_t* down_svh_p, float* partials_gu, uint32_t* counters_gu,
    float* down_x_prep, float* partials_dn, uint32_t* counters_dn, float* y_out, uint32_t D,
    uint32_t I, uint32_t num_experts, uint32_t topk, uint32_t split_k_gu, uint32_t split_k_dn,
    cudaStream_t stream);

// Engine routing: `on == false` calls the untouched baseline launcher with identical arguments.
cudaError_t ragged_moe_sel(
    bool on, const float* x, const int32_t* topk_ids, const float* topk_weights,
    const int32_t* gate_rates, const int64_t* gate_trellis_p, const int64_t* gate_suh_p,
    const int64_t* gate_svh_p, const int32_t* up_rates, const int64_t* up_trellis_p,
    const int64_t* up_suh_p, const int64_t* up_svh_p, const int32_t* down_rates,
    const int64_t* down_trellis_p, const int64_t* down_suh_p, const int64_t* down_svh_p,
    float* partials_gu, uint32_t* counters_gu, float* down_x_prep, float* partials_dn,
    uint32_t* counters_dn, float* y_out, uint32_t D, uint32_t I, uint32_t num_experts,
    uint32_t topk, uint32_t split_k_gu, uint32_t split_k_dn, cudaStream_t stream);
cudaError_t dense_gemv_sel(bool on, int rate_n, const float* x, const uint32_t* trellis_u32,
                           const uint16_t* suh_f16, const uint16_t* svh_f16, float* workspace,
                           uint32_t* counters, float* y_out, uint32_t K, uint32_t N,
                           uint32_t split_k, cudaStream_t stream);
cudaError_t gdn_out_fused_gemv_sel(bool on, int rate_n, const float* y_raw, const float* z_in,
                                   const float* norm_w, const uint32_t* trellis_u32,
                                   const uint16_t* suh_f16, const uint16_t* svh_f16,
                                   float* workspace, uint32_t* counters, float* y_out, uint32_t K,
                                   uint32_t N, uint32_t split_k, float eps, cudaStream_t stream);
cudaError_t batched_dense_gemv_sel(bool on, int rate_n, const float* x,
                                   const trellis::BatchedDenseDesc& desc, float* workspace,
                                   uint32_t* counters, uint32_t K, uint32_t split_k,
                                   cudaStream_t stream);

// Part B: Split-K HC4 down/inject + up/mix (exactly 2 launches per site) for M = 1 decode and M <= 6
// verify. `normed_m [M, hc*D]`, `xa_f32_m [M, D]`, optional `xa_bf16_m [M, D]`, `inj_m [M, hc]`.
cudaError_t launch_hc_down_up_a8_sk(const uint16_t* normed_m, const uint32_t* w_dn_u32,
                                    const uint16_t* sc_dn_bf16, const uint16_t* bi_dn_bf16,
                                    const uint32_t* w_up_u32, const uint16_t* sc_up_bf16,
                                    const uint16_t* bi_up_bf16, const uint16_t* w_inj_bf16,
                                    uint16_t* inj_m, float* partials, float* xa_f32_m,
                                    uint16_t* xa_bf16_m, uint32_t M, uint32_t D, uint32_t hc_lr,
                                    uint32_t hc, cudaStream_t stream);
// Fused HC write + optional Group-D next RMSNorm, grid (hc, M); `h_in` may alias `h_out` (verify).
cudaError_t launch_hc_write_and_rms_norm_w5(const float* h_in, const float* branch_m,
                                            const uint16_t* inj_m, const float* w_norm_next,
                                            float* h_out, uint16_t* normed_next_m, uint32_t M,
                                            uint32_t D, uint32_t hc, float eps,
                                            cudaStream_t stream);
cudaError_t hc_write_rms_decode_sel(bool on, const float* h_in, const float* branch,
                                    const uint16_t* inj_bf16, const float* w_norm_next,
                                    float* h_out, uint16_t* normed_next_bf16, uint32_t D,
                                    uint32_t hc, float eps, cudaStream_t stream);
cudaError_t hc_write_rms_verify_sel(bool on, float* h_m, const float* branch_out_m,
                                    const uint16_t* inj_m, const float* next_w_norm,
                                    uint16_t* next_normed_m, uint32_t M, uint32_t D, uint32_t hc,
                                    float eps, cudaStream_t stream);
}  // namespace w5
#endif
