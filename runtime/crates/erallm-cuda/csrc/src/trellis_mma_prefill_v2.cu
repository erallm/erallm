// TRELLIS STQ-MMA Prefill v2 (Wave 2B, Auto on SM80+ via ERALLM_CUDA_TRELLIS_PREFILL_V2):
// 3-stage cp.async ring (A FP16 + trellis u32), XOR-swizzled ldmatrix.x4 A fragments,
// TILE_K=32 (one __syncthreads per 32 K), adaptive M-tiles for short MoE tiles, and an optional
// FP16-accumulate MMA (folded into FP32 every K=32 stage). Reuses v1 route/prep/SwiGLU kernels.
// clang-format off
#include "wave6_profile.h"
#include "erallm_internal.h"
#include "trellis_gemv_core.cuh"
#include "trellis_mma_prefill_v2.cuh"
#include "prefill_fusion_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
// clang-format on

namespace trellis {
namespace {

using namespace pv2;

struct alignas(16) Pv2Pipe {
  uint16_t a[STAGES][A_STAGE_HALVES];
  uint32_t b[STAGES][B_STAGE_WORDS_MAX];
};

union alignas(16) Pv2Smem {
  Pv2Pipe pipe;
  float out[16][TILE_N];
};
static_assert(sizeof(Pv2Smem) == PIPE_BYTES, "v2 static smem must be exactly 21 KiB");

// =============================================================================
// 1. Shared core: 64 x 128 fused STQ-MMA K-loop with 3-stage cp.async pipeline.
// =============================================================================
template <uint32_t RATE_N, bool FP16_ACC>
__device__ __forceinline__ void pv2_kloop(const uint16_t* __restrict__ A_f16,
                                          const uint32_t* __restrict__ trellis_u32, Pv2Smem& sm,
                                          uint32_t tile_start, uint32_t tile_len, uint32_t K,
                                          uint32_t N, uint32_t n_blk, uint32_t tid,
                                          uint32_t warp_id, uint32_t lane, float (&acc)[4][8]) {
  constexpr uint32_t W = RATE_N >> 1u;
  constexpr uint32_t B_CHUNKS = b_stage_chunks<RATE_N>();
  constexpr uint32_t B_WORDS = b_stage_words<RATE_N>();
  static_assert(B_CHUNKS <= THREADS && B_WORDS <= B_STAGE_WORDS_MAX, "trellis stage overflow");

  const uint32_t k_stages = K >> 5u;
  const uint32_t ot_total = N >> 4u;
  const uint32_t m_tiles = (tile_len + 15u) >> 4u;  // 1..4 (warp-uniform)

#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[m][c] = 0.0f;
  }

  // A loader: one 16B chunk per thread per stage, zero-filled for rows >= tile_len.
  const uint32_t a_r = a_load_row(tid);
  const uint32_t a_c = a_load_chunk(tid);
  const bool a_valid = a_r < tile_len;
  const uint16_t* a_src =
      A_f16 + static_cast<size_t>(tile_start + (a_valid ? a_r : 0u)) * static_cast<size_t>(K) +
      a_c * 8u;
  const uint32_t a_dst = a_smem_off_halves(a_r, a_c);

  // B loader: 16B chunks when the trellis base is 16B aligned, else 4B cp.async words.
  const bool b_vec = (reinterpret_cast<uintptr_t>(trellis_u32) & 15u) == 0u;
  const size_t b_src0 = (tid < B_CHUNKS) ? b_chunk_src_word<RATE_N>(0u, tid, ot_total, n_blk) : 0u;
  const size_t b_ks_stride = static_cast<size_t>(2u * ot_total) * W;

  auto issue_stage = [&](uint32_t slot, uint32_t ks) {
    cp_async_16_zfill(&sm.pipe.a[slot][a_dst], a_src + ks * TILE_K, a_valid);
    if (b_vec) {
      if (tid < B_CHUNKS) {
        cp_async_16_zfill(&sm.pipe.b[slot][tid * 4u], trellis_u32 + b_src0 + ks * b_ks_stride,
                          true);
      }
    } else {
      for (uint32_t w = tid; w < B_WORDS; w += THREADS) {
        cp_async_4(&sm.pipe.b[slot][w], trellis_u32 + b_word_src<RATE_N>(ks, w, ot_total, n_blk));
      }
    }
  };

  // ldmatrix per-lane row offsets (swizzle term is independent of m since m*16 >> 1 is 0 mod 4).
  const uint32_t l_off0 = a_smem_off_halves(ldm_row(0u, lane), ldm_chunk(0u, lane));
  const uint32_t l_off1 = a_smem_off_halves(ldm_row(0u, lane), ldm_chunk(1u, lane));
  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);

#pragma unroll
  for (uint32_t s = 0u; s < STAGES - 1u; ++s) {
    if (s < k_stages) issue_stage(s, s);
    cp_async_commit();
  }

  uint32_t rd = 0u;
  uint32_t wr = STAGES - 1u;
  for (uint32_t ks = 0u; ks < k_stages; ++ks) {
    cp_async_wait<static_cast<int>(STAGES) - 2>();
    __syncthreads();
    if (ks + STAGES - 1u < k_stages) issue_stage(wr, ks + STAGES - 1u);
    cp_async_commit();
    wr = (wr + 1u == STAGES) ? 0u : (wr + 1u);

    const uint16_t* sa = sm.pipe.a[rd];
    const uint32_t* sb = sm.pipe.b[rd];
    uint32_t acc_h[4][4];
    if constexpr (FP16_ACC) {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int c = 0; c < 4; ++c) acc_h[m][c] = 0u;
      }
    }

#pragma unroll
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
      uint32_t b01, b23, b45, b67;
      stq_decode_tile_h2_smem<RATE_N>(sb + b_tile_word_off<RATE_N>(kk, warp_id), addr, b01, b23,
                                      b45, b67);
      const uint32_t l_off = (kk == 0u) ? l_off0 : l_off1;
#pragma unroll
      for (uint32_t m = 0u; m < 4u; ++m) {
        if (m < m_tiles) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, sa + l_off + m * 16u * TILE_K);
          if constexpr (FP16_ACC) {
            mma_m16n8k16_f16acc(acc_h[m][0], acc_h[m][1], a0, a1, a2, a3, b01, b23);
            mma_m16n8k16_f16acc(acc_h[m][2], acc_h[m][3], a0, a1, a2, a3, b45, b67);
          } else {
            mma_m16n8k16_f32acc(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a0, a1, a2, a3, b01,
                                b23);
            mma_m16n8k16_f32acc(acc[m][4], acc[m][5], acc[m][6], acc[m][7], a0, a1, a2, a3, b45,
                                b67);
          }
        }
      }
    }

    if constexpr (FP16_ACC) {
// f16 D layout: reg0 = row gid cols (2tg, 2tg+1), reg1 = row gid+8 (matches f32 d0..d3).
#pragma unroll
      for (uint32_t m = 0u; m < 4u; ++m) {
        if (m < m_tiles) {
          fold_h2_into_f32(acc_h[m][0], acc[m][0], acc[m][1]);
          fold_h2_into_f32(acc_h[m][1], acc[m][2], acc[m][3]);
          fold_h2_into_f32(acc_h[m][2], acc[m][4], acc[m][5]);
          fold_h2_into_f32(acc_h[m][3], acc[m][6], acc[m][7]);
        }
      }
    }
    rd = (rd + 1u == STAGES) ? 0u : (rd + 1u);
  }
  cp_async_wait<0>();
  __syncthreads();  // all warps done with s_A/s_B before the s_out overlay is written
}

template <bool FP16_ACC>
__device__ __forceinline__ void pv2_dispatch_rate(
    int32_t rate_n, const uint16_t* __restrict__ A_f16, const uint32_t* __restrict__ trellis_u32,
    Pv2Smem& sm, uint32_t tile_start, uint32_t tile_len, uint32_t K, uint32_t N, uint32_t n_blk,
    uint32_t tid, uint32_t warp_id, uint32_t lane, float (&acc)[4][8]) {
#define PV2_CASE(R)                                                                           \
  case R:                                                                                     \
    pv2_kloop<R##u, FP16_ACC>(A_f16, trellis_u32, sm, tile_start, tile_len, K, N, n_blk, tid, \
                              warp_id, lane, acc);                                            \
    break;
  switch (rate_n) {
    PV2_CASE(32)
    PV2_CASE(42)
    PV2_CASE(48)
    PV2_CASE(52)
    PV2_CASE(56) PV2_CASE(64) PV2_CASE(72) PV2_CASE(80) PV2_CASE(96) default : __trap();
    break;
  }
#undef PV2_CASE
}

// =============================================================================
// 2. H128 + svh + row_scale epilogue (contiguous or MoE-scattered), adaptive M-tiles.
// =============================================================================
template <bool SCATTER>
__device__ __forceinline__ void pv2_epilogue(
    const float (&acc)[4][8], float (&s_out)[16][TILE_N], const uint16_t* __restrict__ svh,
    const float* __restrict__ row_scales, const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ perm_slot, const float* __restrict__ perm_wt,
    float* __restrict__ y_out, uint32_t t_start, uint32_t t_len, uint32_t N, uint32_t topk,
    uint32_t col0, uint32_t warp_id, uint32_t lane) {
  const float sv0 = ld_f16_ro(svh + col0 + lane);
  const float sv1 = ld_f16_ro(svh + col0 + lane + 32u);
  const float sv2 = ld_f16_ro(svh + col0 + lane + 64u);
  const float sv3 = ld_f16_ro(svh + col0 + lane + 96u);
  const uint32_t gid = lane >> 2u;
  const uint32_t c0 = warp_id * 16u + (lane & 3u) * 2u;

#pragma unroll
  for (uint32_t m = 0u; m < 4u; ++m) {
    const uint32_t r_base = m * 16u;
    if (r_base < t_len) {
      s_out[gid][c0] = acc[m][0];
      s_out[gid][c0 + 1u] = acc[m][1];
      s_out[gid + 8u][c0] = acc[m][2];
      s_out[gid + 8u][c0 + 1u] = acc[m][3];
      s_out[gid][c0 + 8u] = acc[m][4];
      s_out[gid][c0 + 9u] = acc[m][5];
      s_out[gid + 8u][c0 + 8u] = acc[m][6];
      s_out[gid + 8u][c0 + 9u] = acc[m][7];
      __syncthreads();
#pragma unroll
      for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t lr = warp_id + p * 8u;
        if (r_base + lr < t_len) {
          const uint32_t row_idx = t_start + r_base + lr;
          const float fac = SCATTER ? (row_scales[row_idx] * perm_wt[row_idx] * 4096.0f)
                                    : (row_scales[row_idx] * 4096.0f);
          const F32x4 v = {s_out[lr][lane], s_out[lr][lane + 32u], s_out[lr][lane + 64u],
                           s_out[lr][lane + 96u]};
          const F32x4 h = stq_h128_warp(v, lane);
          const size_t ob = SCATTER
                                ? ((static_cast<size_t>(perm_tok[row_idx]) * topk +
                                    static_cast<size_t>(perm_slot[row_idx])) *
                                       static_cast<size_t>(N) +
                                   col0)
                                : (static_cast<size_t>(row_idx) * static_cast<size_t>(N) + col0);
          y_out[ob + lane] = h.x * sv0 * fac;
          y_out[ob + lane + 32u] = h.y * sv1 * fac;
          y_out[ob + lane + 64u] = h.z * sv2 * fac;
          y_out[ob + lane + 96u] = h.w * sv3 * fac;
        }
      }
      __syncthreads();
    }
  }
}

}  // namespace

// =============================================================================
// 3. Kernels (external linkage only for the capability probe; launched via wrappers below).
// =============================================================================
template <bool FP16_ACC>
__global__ __launch_bounds__(256, 2) void k_trellis_moe_mma_gate_up_v2(
    const uint16_t* __restrict__ a_gate_f16, const uint16_t* __restrict__ a_up_f16,
    const float* __restrict__ sc_gate, const float* __restrict__ sc_up,
    const uint32_t* __restrict__ d_num_tiles, const int32_t* __restrict__ tile_e,
    const uint32_t* __restrict__ tile_start, const uint32_t* __restrict__ tile_len,
    const int32_t* __restrict__ gate_rates, const int64_t* __restrict__ gate_trellis_p,
    const int64_t* __restrict__ gate_svh_p, const int32_t* __restrict__ up_rates,
    const int64_t* __restrict__ up_trellis_p, const int64_t* __restrict__ up_svh_p,
    float* __restrict__ y_gate_f32, float* __restrict__ y_up_f32, uint32_t D, uint32_t I) {
  const uint32_t tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t proj = blockIdx.z;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  const int32_t eid = tile_e[tile_id];
  const uint32_t t_start = tile_start[tile_id];
  const uint32_t t_len = tile_len[tile_id];
  const uint16_t* A_f16 = (proj == 0u) ? a_gate_f16 : a_up_f16;
  const float* sc_row = (proj == 0u) ? sc_gate : sc_up;
  const int32_t rate_n = (proj == 0u) ? gate_rates[eid] : up_rates[eid];
  const uint32_t* trellis =
      reinterpret_cast<const uint32_t*>((proj == 0u) ? gate_trellis_p[eid] : up_trellis_p[eid]);
  const uint16_t* svh =
      reinterpret_cast<const uint16_t*>((proj == 0u) ? gate_svh_p[eid] : up_svh_p[eid]);
  float* y_out = (proj == 0u) ? y_gate_f32 : y_up_f32;

  __shared__ Pv2Smem sm;
  float acc[4][8];
  pv2_dispatch_rate<FP16_ACC>(rate_n, A_f16, trellis, sm, t_start, t_len, D, I, n_blk, tid, warp_id,
                              lane, acc);
  pv2_epilogue<false>(acc, sm.out, svh, sc_row, nullptr, nullptr, nullptr, y_out, t_start, t_len, I,
                      1u, n_blk * TILE_N, warp_id, lane);
}

template <bool FP16_ACC>
__global__ __launch_bounds__(256, 2) void k_trellis_moe_mma_down_scatter_v2(
    const uint16_t* __restrict__ a_dn_f16, const float* __restrict__ sc_dn,
    const uint32_t* __restrict__ d_num_tiles, const int32_t* __restrict__ tile_e,
    const uint32_t* __restrict__ tile_start, const uint32_t* __restrict__ tile_len,
    const int32_t* __restrict__ perm_tok, const int32_t* __restrict__ perm_slot,
    const float* __restrict__ perm_wt, const int32_t* __restrict__ down_rates,
    const int64_t* __restrict__ down_trellis_p, const int64_t* __restrict__ down_svh_p,
    float* __restrict__ y_moe_slots, uint32_t I, uint32_t D, uint32_t topk) {
  const uint32_t tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  const int32_t eid = tile_e[tile_id];
  const uint32_t t_start = tile_start[tile_id];
  const uint32_t t_len = tile_len[tile_id];
  const uint32_t* trellis = reinterpret_cast<const uint32_t*>(down_trellis_p[eid]);
  const uint16_t* svh = reinterpret_cast<const uint16_t*>(down_svh_p[eid]);

  __shared__ Pv2Smem sm;
  float acc[4][8];
  pv2_dispatch_rate<FP16_ACC>(down_rates[eid], a_dn_f16, trellis, sm, t_start, t_len, I, D, n_blk,
                              tid, warp_id, lane, acc);
  pv2_epilogue<true>(acc, sm.out, svh, sc_dn, perm_tok, perm_slot, perm_wt, y_moe_slots, t_start,
                     t_len, D, topk, n_blk * TILE_N, warp_id, lane);
}

template <uint32_t RATE_N, bool FP16_ACC>
__global__ __launch_bounds__(256, 2) void k_trellis_dense_mma_prefill_v2(
    const uint16_t* __restrict__ x_prep_f16, const float* __restrict__ row_scales,
    const uint32_t* __restrict__ trellis_u32, const uint16_t* __restrict__ svh_f16,
    float* __restrict__ y_out, uint32_t T, uint32_t K, uint32_t N) {
  const uint32_t n_blk = blockIdx.x;
  const uint32_t t_start = blockIdx.y * TILE_M;
  if (t_start >= T) return;
  const uint32_t t_len = (t_start + TILE_M <= T) ? TILE_M : (T - t_start);
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ Pv2Smem sm;
  float acc[4][8];
  pv2_kloop<RATE_N, FP16_ACC>(x_prep_f16, trellis_u32, sm, t_start, t_len, K, N, n_blk, tid,
                              warp_id, lane, acc);
  pv2_epilogue<false>(acc, sm.out, svh_f16, row_scales, nullptr, nullptr, nullptr, y_out, t_start,
                      t_len, N, 1u, n_blk * TILE_N, warp_id, lane);
}

// =============================================================================
// 4. Host: per-device SM80+ capability probe/gate (shared caches) + launch wrappers.
// =============================================================================
namespace {

// Per-device SM80+ hardware/image capability verdicts (0 = uncached, 1 = supported, 2 = unsupported);
// shared between silent Auto probes (`probe_*`) and explicit fail-closed gates (`require_*`).
// Never holds env state.
std::atomic<int> v2_cache[64];
std::atomic<int> v1_cache[64];

// cc_major >= 8 AND the loaded kernel image was built for >= sm_80 (guards `-arch=sm_75` PTX JIT
// onto newer GPUs, where v1 omits MMA and v2 emits `__trap()`). Propagates any CUDA query failure
// without clearing errors or poisoning the cache; caches only successful determinations.
cudaError_t probe_sm80_mma(int dev, const void* kernel_ptr, std::atomic<int> (&cache)[64],
                           bool* out_ok) {
  const int err = pv2::probe_sm80_mma_impl(
      dev, cache,
      [](int d, int* major) -> int {
        return static_cast<int>(
            cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, d));
      },
      [kernel_ptr](int* ptx_ver, int* bin_ver) -> int {
        cudaFuncAttributes fa{};
        const cudaError_t e = cudaFuncGetAttributes(&fa, kernel_ptr);
        if (e != cudaSuccess) return static_cast<int>(e);
        *ptx_ver = fa.ptxVersion;
        *bin_ver = fa.binaryVersion;
        return 0;
      },
      out_ok);
  return static_cast<cudaError_t>(err);
}

// Silent SM80+ probe for the current CUDA device: validates `out_ok`, zeroes `*out_ok` before
// querying, and propagates `cudaGetDevice` / `probe_sm80_mma` errors uncached.
cudaError_t probe_current_dev_sm80(const void* kernel_ptr, std::atomic<int> (&cache)[64],
                                   bool* out_ok) {
  if (out_ok == nullptr) return cudaErrorInvalidValue;
  *out_ok = false;
  int dev = 0;
  const cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  return probe_sm80_mma(dev, kernel_ptr, cache, out_ok);
}

// Explicit opt-in gate shared by both toggles: 0 CUDA calls when off; query errors pass through uncached
// and silent; a completed "unsupported" verdict prints one stderr line and returns
// cudaErrorUnsupportedPtxVersion (no silent fallback to v1 / cuBLAS).
cudaError_t require_sm80_image(bool opted_in, const char* what, const void* kernel_ptr,
                               std::atomic<int> (&cache)[64], bool* out_on) {
  bool log_unsupported = false;
  const int rc = wave2ff::require_sm80_opt_in(
      opted_in,
      [kernel_ptr, &cache](bool* ok) -> int {
        return static_cast<int>(probe_current_dev_sm80(kernel_ptr, cache, ok));
      },
      out_on, &log_unsupported);
  if (log_unsupported) {
    std::fprintf(
        stderr, "[erallm-cuda] %s requires SM80+ GPU and kernel image; no silent fallback\n", what);
  }
  return static_cast<cudaError_t>(rc);
}

}  // namespace

cudaError_t probe_trellis_prefill_v2_sm80(bool* out_ok) {
  return probe_current_dev_sm80(
      reinterpret_cast<const void*>(k_trellis_dense_mma_prefill_v2<64u, false>), v2_cache, out_ok);
}

cudaError_t probe_trellis_dense_fused_sm80(bool* out_ok) {
  return probe_current_dev_sm80(trellis_dense_v1_kernel_ptr(), v1_cache, out_ok);
}

// `env_mode` / `env_on` come from the calling engine's resolved/explicit request: no env read here.
cudaError_t trellis_prefill_v2_mode(int env_mode, int* out_mode) {
  if (out_mode == nullptr || env_mode < 0 || env_mode > 2) return cudaErrorInvalidValue;
  *out_mode = 0;
  static const char* const what[3] = {"", "ERALLM_CUDA_TRELLIS_PREFILL_V2=1",
                                      "ERALLM_CUDA_TRELLIS_PREFILL_V2=2"};
  bool on = false;
  const cudaError_t err = require_sm80_image(
      env_mode != 0, what[env_mode],
      reinterpret_cast<const void*>(k_trellis_dense_mma_prefill_v2<64u, false>), v2_cache, &on);
  if (err != cudaSuccess) return err;
  *out_mode = on ? env_mode : 0;
  return cudaSuccess;
}

cudaError_t trellis_dense_fused_all_t(bool env_on, bool* out_on) {
  if (out_on == nullptr) return cudaErrorInvalidValue;
  *out_on = false;
  return require_sm80_image(env_on, "ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T=1",
                            trellis_dense_v1_kernel_ptr(), v1_cache, out_on);
}

cudaError_t launch_trellis_moe_mma_prefill_v2(
    int mode, const float* xm_f, const uint32_t* d_num_tiles, const int32_t* tile_e,
    const uint32_t* tile_start, const uint32_t* tile_len, const int32_t* perm_tok,
    const int32_t* perm_slot, const float* perm_wt, const int32_t* gate_rates,
    const int64_t* gate_trellis_p, const int64_t* gate_suh_p, const int64_t* gate_svh_p,
    const int32_t* up_rates, const int64_t* up_trellis_p, const int64_t* up_suh_p,
    const int64_t* up_svh_p, const int32_t* down_rates, const int64_t* down_trellis_p,
    const int64_t* down_suh_p, const int64_t* down_svh_p, uint16_t* a_gate_f16, uint16_t* a_up_f16,
    float* sc_gate, float* sc_up, float* y_gate_f32, float* y_up_f32, uint16_t* a_dn_f16,
    float* sc_dn, float* y_moe_slots, uint32_t max_tiles, uint32_t D, uint32_t I, uint32_t topk,
    cudaStream_t stream) {
  // mode 0: v1 unchanged. mode 1 | 2: invalid shape / pointer -> cudaErrorInvalidValue (never v1).
  const bool args_ok =
      wave2ff::pv2_moe_args_ok(a_gate_f16, a_up_f16, a_dn_f16, max_tiles, D, I, topk) &&
      wave2ff::all_elem_ok(xm_f, d_num_tiles, tile_e, tile_start, tile_len, perm_tok, perm_slot,
                           perm_wt) &&
      wave2ff::all_elem_ok(gate_rates, gate_trellis_p, gate_suh_p, gate_svh_p, up_rates,
                           up_trellis_p, up_suh_p, up_svh_p, down_rates, down_trellis_p, down_suh_p,
                           down_svh_p) &&
      wave2ff::all_elem_ok(sc_gate, sc_up, y_gate_f32, y_up_f32, sc_dn, y_moe_slots);
  int route = wave2ff::PV2_ROUTE_V1;
  const int rc = wave2ff::pv2_launch_route(mode, args_ok, &route);
  if (rc != 0) return static_cast<cudaError_t>(rc);
  if (route == wave2ff::PV2_ROUTE_V1) {
    return launch_trellis_moe_mma_prefill(
        xm_f, d_num_tiles, tile_e, tile_start, tile_len, perm_tok, perm_slot, perm_wt, gate_rates,
        gate_trellis_p, gate_suh_p, gate_svh_p, up_rates, up_trellis_p, up_suh_p, up_svh_p,
        down_rates, down_trellis_p, down_suh_p, down_svh_p, a_gate_f16, a_up_f16, sc_gate, sc_up,
        y_gate_f32, y_up_f32, a_dn_f16, sc_dn, y_moe_slots, max_tiles, D, I, topk, stream);
  }
  // Mode 1 (FP32 accumulate): the multi-N-block kernels (the same y bits as pv2) when their plans accept every
  // projection, decided before the prep launch; otherwise (e.g. D or I > 65536) the former pv2 FP32 kernels.
  const pfuse::MoeNbTiles nb_tl{d_num_tiles, tile_e, tile_start, tile_len};
  const bool use_nb =
      mode != MODE_V2_F16ACC &&
      pfuse::moe_nb_route_ok(
          nb_tl, {a_gate_f16, sc_gate, gate_rates, gate_trellis_p, gate_svh_p, y_gate_f32},
          {a_up_f16, sc_up, up_rates, up_trellis_p, up_svh_p, y_up_f32},
          {a_dn_f16, sc_dn, down_rates, down_trellis_p, down_svh_p, y_moe_slots},
          {perm_tok, perm_slot, perm_wt}, max_tiles, D, I, topk);
  cudaError_t err = launch_trellis_moe_prep_h128_in(xm_f, d_num_tiles, tile_e, tile_start, tile_len,
                                                    perm_tok, gate_suh_p, up_suh_p, a_gate_f16,
                                                    a_up_f16, sc_gate, sc_up, max_tiles, D, stream);
  if (err != cudaSuccess) return err;
  W6M("moe_prep", stream);

  const dim3 g_gu(I >> 7u, max_tiles, 2u);
  if (mode == MODE_V2_F16ACC) {
    k_trellis_moe_mma_gate_up_v2<true><<<g_gu, dim3(THREADS), 0, stream>>>(
        a_gate_f16, a_up_f16, sc_gate, sc_up, d_num_tiles, tile_e, tile_start, tile_len, gate_rates,
        gate_trellis_p, gate_svh_p, up_rates, up_trellis_p, up_svh_p, y_gate_f32, y_up_f32, D, I);
    err = cudaGetLastError();
  } else if (!use_nb) {
    k_trellis_moe_mma_gate_up_v2<false><<<g_gu, dim3(THREADS), 0, stream>>>(
        a_gate_f16, a_up_f16, sc_gate, sc_up, d_num_tiles, tile_e, tile_start, tile_len, gate_rates,
        gate_trellis_p, gate_svh_p, up_rates, up_trellis_p, up_svh_p, y_gate_f32, y_up_f32, D, I);
    err = cudaGetLastError();
  } else {
    err = pfuse::launch_moe_gu_nb(a_gate_f16, a_up_f16, sc_gate, sc_up, d_num_tiles, tile_e,
                                  tile_start, tile_len, gate_rates, gate_trellis_p, gate_svh_p,
                                  up_rates, up_trellis_p, up_svh_p, y_gate_f32, y_up_f32, max_tiles,
                                  D, I, stream);
  }
  if (err != cudaSuccess) return err;
  W6M("moe_gu", stream);

  err = launch_trellis_moe_swiglu_h128_in(y_gate_f32, y_up_f32, d_num_tiles, tile_e, tile_start,
                                          tile_len, down_suh_p, a_dn_f16, sc_dn, max_tiles, I,
                                          stream);
  if (err != cudaSuccess) return err;
  W6M("moe_act", stream);

  const dim3 g_dn(D >> 7u, max_tiles, 1u);
  if (mode == MODE_V2_F16ACC) {
    k_trellis_moe_mma_down_scatter_v2<true><<<g_dn, dim3(THREADS), 0, stream>>>(
        a_dn_f16, sc_dn, d_num_tiles, tile_e, tile_start, tile_len, perm_tok, perm_slot, perm_wt,
        down_rates, down_trellis_p, down_svh_p, y_moe_slots, I, D, topk);
    return cudaGetLastError();
  }
  if (!use_nb) {
    k_trellis_moe_mma_down_scatter_v2<false><<<g_dn, dim3(THREADS), 0, stream>>>(
        a_dn_f16, sc_dn, d_num_tiles, tile_e, tile_start, tile_len, perm_tok, perm_slot, perm_wt,
        down_rates, down_trellis_p, down_svh_p, y_moe_slots, I, D, topk);
    return cudaGetLastError();
  }
  return pfuse::launch_moe_dn_nb(a_dn_f16, sc_dn, d_num_tiles, tile_e, tile_start, tile_len,
                                 perm_tok, perm_slot, perm_wt, down_rates, down_trellis_p,
                                 down_svh_p, y_moe_slots, max_tiles, I, D, topk, stream);
}

namespace {

template <bool FP16_ACC>
cudaError_t launch_dense_v2_acc(int rate_n, const uint16_t* x_prep_f16, const float* row_scales,
                                const uint32_t* trellis_u32, const uint16_t* svh_f16, float* y_out,
                                uint32_t T, uint32_t K, uint32_t N, dim3 grd, cudaStream_t stream) {
  const dim3 blk(THREADS, 1u, 1u);
#define PV2_DENSE_CASE(R)                                                                        \
  case R:                                                                                        \
    k_trellis_dense_mma_prefill_v2<R##u, FP16_ACC>                                               \
        <<<grd, blk, 0, stream>>>(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N); \
    break;
  // clang-format off
  switch (rate_n) {
    PV2_DENSE_CASE(32)
    PV2_DENSE_CASE(42)
    PV2_DENSE_CASE(48)
    PV2_DENSE_CASE(52)
    PV2_DENSE_CASE(56)
    PV2_DENSE_CASE(64)
    PV2_DENSE_CASE(72)
    PV2_DENSE_CASE(80)
    PV2_DENSE_CASE(96)
    default: return cudaErrorInvalidValue;
  }
    // clang-format on
#undef PV2_DENSE_CASE
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_trellis_dense_mma_prefill_v2(int mode, int rate_n, const uint16_t* x_prep_f16,
                                                const float* row_scales,
                                                const uint32_t* trellis_u32,
                                                const uint16_t* svh_f16, float* y_out, uint32_t T,
                                                uint32_t K, uint32_t N, cudaStream_t stream) {
  // mode 0: v1 unchanged. mode 1 | 2: invalid shape / pointer -> cudaErrorInvalidValue (never v1).
  int route = wave2ff::PV2_ROUTE_V1;
  const int rc = wave2ff::pv2_launch_route(
      mode,
      wave2ff::pv2_dense_args_ok(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N),
      &route);
  if (rc != 0) return static_cast<cudaError_t>(rc);
  if (route == wave2ff::PV2_ROUTE_V1) {
    return launch_trellis_dense_mma_prefill(rate_n, x_prep_f16, row_scales, trellis_u32, svh_f16,
                                            y_out, T, K, N, stream);
  }
  const uint32_t n_tiles = (T + TILE_M - 1u) / TILE_M;
  const dim3 grd(N >> 7u, n_tiles, 1u);
  return (mode == MODE_V2_F16ACC)
             ? launch_dense_v2_acc<true>(rate_n, x_prep_f16, row_scales, trellis_u32, svh_f16,
                                         y_out, T, K, N, grd, stream)
             : launch_dense_v2_acc<false>(rate_n, x_prep_f16, row_scales, trellis_u32, svh_f16,
                                          y_out, T, K, N, grd, stream);
}

int wave2_failfast_selftest_0gpu(int pv2_mode, bool fused_on, bool gdn_on, int out_probe_rc[3]) {
  // Opt-in probes: 0 CUDA calls and cudaSuccess when not opted in; otherwise the raw verdict.
  bool on = false;
  int mode = 0;
  out_probe_rc[0] = static_cast<int>(trellis_prefill_v2_mode(pv2_mode, &mode));
  out_probe_rc[1] = static_cast<int>(trellis_dense_fused_all_t(fused_on, &on));
  out_probe_rc[2] = static_cast<int>(q4pre::gdn_chunk_runtime_ready(gdn_on, &on));
  // v2 launchers, mode 1 | 2 | invalid: every case fails validation before any CUDA call or launch.
  alignas(16) static uint16_t h[64];
  alignas(16) static uint32_t tr[64];
  alignas(16) static float f[64];
  alignas(16) static int32_t ids[64];
  alignas(16) static int64_t p[64];
  uint16_t* h_bad = h + 1;
  float* f_bad = reinterpret_cast<float*>(reinterpret_cast<char*>(f) + 2);
  int missed = 0;
  auto expect = [&missed](cudaError_t e) { missed += (e == cudaErrorInvalidValue) ? 0 : 1; };
  expect(launch_trellis_dense_mma_prefill_v2(1, 64, h_bad, f, tr, h, f, 64u, 128u, 128u, nullptr));
  expect(launch_trellis_dense_mma_prefill_v2(2, 64, h, f, nullptr, h, f, 64u, 128u, 128u, nullptr));
  expect(launch_trellis_dense_mma_prefill_v2(1, 64, h, f_bad, tr, h, f, 64u, 128u, 128u, nullptr));
  expect(launch_trellis_dense_mma_prefill_v2(1, 64, h, f, tr, h, f, 64u, 100u, 128u, nullptr));
  expect(launch_trellis_dense_mma_prefill_v2(2, 64, h, f, tr, h, f, 0u, 128u, 128u, nullptr));
  expect(launch_trellis_dense_mma_prefill_v2(1, 64, h, f, tr, h, f, 65535u * 64u + 1u, 128u, 128u,
                                             nullptr));
  expect(
      launch_trellis_dense_mma_prefill_v2(1, 64, h, f, tr, h, f, 0xFFFFFFFFu, 128u, 128u, nullptr));
  expect(launch_trellis_dense_mma_prefill_v2(3, 64, h, f, tr, h, f, 64u, 128u, 128u, nullptr));
  expect(launch_trellis_dense_mma_prefill_v2(-1, 64, h, f, tr, h, f, 64u, 128u, 128u, nullptr));
  const auto* cu = reinterpret_cast<const uint32_t*>(ids);
  auto moe = [&](int m, const float* xm, uint16_t* a_dn, float* wt, uint32_t tiles, uint32_t D) {
    return launch_trellis_moe_mma_prefill_v2(m, xm, cu, ids, cu, cu, ids, ids, wt, ids, p, p, p,
                                             ids, p, p, p, ids, p, p, p, h, h, f, f, f, f, a_dn, f,
                                             f, tiles, D, 128u, 1u, nullptr);
  };
  expect(moe(1, f, h_bad, f, 1u, 128u));
  expect(moe(2, nullptr, h, f, 1u, 128u));
  expect(moe(1, f, h, f_bad, 1u, 128u));
  expect(moe(2, f, h, f, 0u, 128u));
  expect(moe(1, f, h, f, 1u, 100u));
  expect(moe(1, f, h, f, 1u, 0xFFFFFF80u));
  expect(moe(3, f, h, f, 1u, 128u));
  return missed;
}

}  // namespace trellis
