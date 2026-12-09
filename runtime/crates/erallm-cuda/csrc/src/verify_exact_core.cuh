// Device core shared by the M=1-exact multi-row verify GEMV and MoE kernels (`verify_exact_*.cu`).
// The FMA chain in `vx_fma_tile` and the tile order in `vx_kloop` are verbatim copies of
// `trellis::stq_accum_1tile_bits` / `stq_accum_2tile_lane_hoisted`; any edit there must be mirrored here.
#pragma once

// clang-format off
#include "trellis_gemv_core.cuh"
#include "verify_exact.h"

#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace vx {
using trellis::F32x2;
using trellis::F32x4;
using trellis::StqLaneAddr;
using trellis::U32Pair;

static constexpr uint32_t VX_CH_HBLK =
    4u;  // H128 blocks staged per smem chunk (sum order unaffected)
static constexpr uint32_t VX_CH_K = VX_CH_HBLK * 128u;  // 512 floats per row per chunk

// Occupancy per row-count instantiation: keeps every instantiation spill-free under `__launch_bounds__`.
__host__ __device__ constexpr uint32_t vx_min_blocks(uint32_t mr) {
  return (mr <= 2u) ? 4u : ((mr <= 4u) ? 3u : 2u);
}

struct VxTileW {
  F32x2 w01, w23, w45, w67;
};

template <uint32_t N>
__device__ __forceinline__ VxTileW vx_decode_tile(U32Pair bits) {
  using trellis::stq_decode2_unscaled_f32;
  using trellis::stq_lane_sh;
  using trellis::stq_word_at;
  VxTileW t;
  t.w01 = stq_decode2_unscaled_f32<N>(stq_word_at<stq_lane_sh(N, 0u)>(bits),
                                      stq_word_at<stq_lane_sh(N, 1u)>(bits));
  t.w23 = stq_decode2_unscaled_f32<N>(stq_word_at<stq_lane_sh(N, 2u)>(bits),
                                      stq_word_at<stq_lane_sh(N, 3u)>(bits));
  t.w45 = stq_decode2_unscaled_f32<N>(stq_word_at<stq_lane_sh(N, 4u)>(bits),
                                      stq_word_at<stq_lane_sh(N, 5u)>(bits));
  t.w67 = stq_decode2_unscaled_f32<N>(stq_word_at<stq_lane_sh(N, 6u)>(bits),
                                      stq_word_at<stq_lane_sh(N, 7u)>(bits));
  return t;
}

__device__ __forceinline__ void vx_fma_tile(const VxTileW& t, float x0, float x1, float x2,
                                            float x3, float (&a)[4]) {
  a[0] = fmaf(x0, t.w01.x, fmaf(x2, t.w23.x, a[0]));
  a[1] = fmaf(x1, t.w01.y, fmaf(x3, t.w23.y, a[1]));
  a[2] = fmaf(x0, t.w45.x, fmaf(x2, t.w67.x, a[2]));
  a[3] = fmaf(x1, t.w45.y, fmaf(x3, t.w67.y, a[3]));
}

// 2-k-tile loop over `tk_cnt` (even) tiles: decode once, accumulate every active row (`m < m_cnt`).
// `s_x` rows are `VX_CH_K` floats apart; `wp` points at k-tile 0 of this chunk for this warp's output tile.
template <uint32_t N, uint32_t MR>
__device__ __forceinline__ void vx_kloop(const uint32_t* __restrict__ wp, size_t row_stride_w,
                                         const StqLaneAddr<N>& addr, const float* __restrict__ s_x,
                                         uint32_t tk_cnt, uint32_t prow, uint32_t m_cnt,
                                         float (&acc)[MR][4]) {
  const size_t stride2 = row_stride_w * 2u;
  for (uint32_t tkl = 0u; tkl < tk_cnt; tkl += 2u) {
    const U32Pair b0 = trellis::stq_lane_read_hoisted<N>(wp, addr);
    const U32Pair b1 = trellis::stq_lane_read_hoisted<N>(wp + row_stride_w, addr);
    const VxTileW t0 = vx_decode_tile<N>(b0);
    const VxTileW t1 = vx_decode_tile<N>(b1);
    const uint32_t sb0 = tkl * 16u + prow;
    const uint32_t sb1 = sb0 + 16u;
#pragma unroll
    for (uint32_t m = 0u; m < MR; ++m) {
      if (m < m_cnt) {
        const float* xs = s_x + m * VX_CH_K;
        vx_fma_tile(t0, xs[sb0], xs[sb0 + 1u], xs[sb0 + 8u], xs[sb0 + 9u], acc[m]);
        vx_fma_tile(t1, xs[sb1], xs[sb1 + 1u], xs[sb1 + 8u], xs[sb1 + 9u], acc[m]);
      }
    }
    wp += stride2;
  }
}

// One warp transforms one 128-wide H128 block of one row (`x[kb..kb+127] * suh`) into `dst[0..127]`.
__device__ __forceinline__ void vx_h128_block(const float* __restrict__ x,
                                              const uint16_t* __restrict__ suh_f16, uint32_t kb,
                                              float* __restrict__ dst, uint32_t lane) {
  F32x4 xv;
  xv.x = x[kb + lane] * trellis::ld_f16_ro(suh_f16 + kb + lane);
  xv.y = x[kb + lane + 32u] * trellis::ld_f16_ro(suh_f16 + kb + lane + 32u);
  xv.z = x[kb + lane + 64u] * trellis::ld_f16_ro(suh_f16 + kb + lane + 64u);
  xv.w = x[kb + lane + 96u] * trellis::ld_f16_ro(suh_f16 + kb + lane + 96u);
  const F32x4 r = trellis::stq_h128_warp(xv, lane);
  dst[lane] = r.x;
  dst[lane + 32u] = r.y;
  dst[lane + 64u] = r.z;
  dst[lane + 96u] = r.w;
}

// Final 128-column epilogue for one row: `H128(v) * svh` (bit-identical to the M = 1 kernels).
__device__ __forceinline__ void vx_store_h128_svh(F32x4 v, const uint16_t* __restrict__ svh_col0,
                                                  float* __restrict__ y_col0, uint32_t lane) {
  const F32x4 h = trellis::stq_h128_warp(v, lane);
  y_col0[lane] = h.x * trellis::ld_f16_ro(svh_col0 + lane);
  y_col0[lane + 32u] = h.y * trellis::ld_f16_ro(svh_col0 + lane + 32u);
  y_col0[lane + 64u] = h.z * trellis::ld_f16_ro(svh_col0 + lane + 64u);
  y_col0[lane + 96u] = h.w * trellis::ld_f16_ro(svh_col0 + lane + 96u);
}

// Ordered split-K sum `0 + p_0 + p_1 + ...` (identical order to the M = 1 last-CTA reduction).
__device__ __forceinline__ F32x4 vx_ordered_sum(const float* __restrict__ base, size_t s_stride,
                                                uint32_t split_k, uint32_t lane) {
  F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t s = 0u; s < split_k; ++s) {
    const float* p = base + static_cast<size_t>(s) * s_stride;
    acc.x += __ldcg(p + lane);
    acc.y += __ldcg(p + lane + 32u);
    acc.z += __ldcg(p + lane + 64u);
    acc.w += __ldcg(p + lane + 96u);
  }
  return acc;
}

}  // namespace vx
