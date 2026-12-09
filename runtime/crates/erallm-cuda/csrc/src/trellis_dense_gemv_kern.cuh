// trellis-w15 Dense, Batched-Dense, & Fused GDN-Out RMS-Gated GEMV kernel templates, shared by the baseline
// (`LD = 0`, `__ldg` trellis, trellis_dense_gemv.cu) and Wave 5B L2-streaming (`LD = 1`, trellis_dense_gemv_w5.cu)
// instantiations. `LD = 1` only swaps the trellis K loop (`ld.global.cs`, or the RATE_N == 96 cp.async
// ring); every reduction, H128 transform, and split-K epilogue is the same source: 0-ULP identical outputs.
#pragma once

// clang-format off
#include "erallm_internal.h"
#include "trellis_gemv_core.cuh"
#include "wave5_decode.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
// clang-format on

namespace trellis {

// Shared helper: transform up to CHUNK_HBLK (16) H128 blocks into `s_xprep` using 8 warps (2 passes max).
__device__ __forceinline__ void load_xprep_chunk_h128(const float* __restrict__ x,
                                                      const uint16_t* __restrict__ suh_f16,
                                                      float* __restrict__ s_xprep, uint32_t hb0,
                                                      uint32_t hb_cnt, uint32_t warp_id,
                                                      uint32_t lane) {
#pragma unroll
  for (uint32_t p = 0u; p < (CHUNK_HBLK / 8u); ++p) {
    const uint32_t hbi = warp_id + p * 8u;
    if (hbi < hb_cnt) {
      const uint32_t kb = (hb0 + hbi) * 128u;
      F32x4 xv;
      xv.x = x[kb + lane] * ld_f16_ro(suh_f16 + kb + lane);
      xv.y = x[kb + lane + 32u] * ld_f16_ro(suh_f16 + kb + lane + 32u);
      xv.z = x[kb + lane + 64u] * ld_f16_ro(suh_f16 + kb + lane + 64u);
      xv.w = x[kb + lane + 96u] * ld_f16_ro(suh_f16 + kb + lane + 96u);
      const F32x4 r = stq_h128_warp(xv, lane);
      const uint32_t sb = hbi * 128u;
      s_xprep[sb + lane] = r.x;
      s_xprep[sb + lane + 32u] = r.y;
      s_xprep[sb + lane + 64u] = r.z;
      s_xprep[sb + lane + 96u] = r.w;
    }
  }
}

// Shared 2-k-tile prefetched hoisted K-tile inner loop (`tk_cnt = hb_cnt * 8` is always even).
template <uint32_t RATE_N>
__device__ __forceinline__ void dense_gemv_kloop_2tile(const uint32_t* __restrict__ wp,
                                                       size_t row_stride_w,
                                                       const StqLaneAddr<RATE_N>& addr,
                                                       const float* __restrict__ s_xprep,
                                                       uint32_t tk_cnt, uint32_t prow, float& a0,
                                                       float& a1, float& a2, float& a3) {
  const size_t stride2 = row_stride_w * 2u;
  for (uint32_t tkl = 0u; tkl < tk_cnt; tkl += 2u) {
    const uint32_t sb0 = tkl * 16u + prow;
    const uint32_t sb1 = sb0 + 16u;
    stq_accum_2tile_lane_hoisted<RATE_N>(wp, row_stride_w, addr, s_xprep[sb0], s_xprep[sb0 + 1u],
                                         s_xprep[sb0 + 8u], s_xprep[sb0 + 9u], s_xprep[sb1],
                                         s_xprep[sb1 + 1u], s_xprep[sb1 + 8u], s_xprep[sb1 + 9u],
                                         a0, a1, a2, a3);
    wp += stride2;
  }
}

// Trellis K-loop policy: LD = 0 baseline `__ldg`; LD = 1 Wave 5B (`ld.global.cs`, RATE_N == 96 cp.async ring).
template <uint32_t RATE_N, uint32_t LD>
__device__ __forceinline__ void dense_kloop_sel(const uint32_t* __restrict__ wp,
                                                size_t row_stride_w,
                                                const StqLaneAddr<RATE_N>& addr,
                                                const float* __restrict__ s_xprep, uint32_t tk_cnt,
                                                uint32_t prow, uint32_t warp_id, uint32_t lane,
                                                float& a0, float& a1, float& a2, float& a3) {
  static_assert(LD <= 1u, "trellis load policy");
  if constexpr (LD == 0u) {
    (void)warp_id;
    (void)lane;
    dense_gemv_kloop_2tile<RATE_N>(wp, row_stride_w, addr, s_xprep, tk_cnt, prow, a0, a1, a2, a3);
  } else if constexpr (RATE_N == 96u) {
    w5::dense_kloop_d96(wp, row_stride_w, addr, s_xprep, tk_cnt, prow, warp_id, lane, a0, a1, a2,
                        a3);
  } else {
    (void)warp_id;
    (void)lane;
    w5::dense_kloop_cs<RATE_N>(wp, row_stride_w, addr, s_xprep, tk_cnt, prow, a0, a1, a2, a3);
  }
}

// =============================================================================
// 2. Dense trellis-w15 Fused GEMV v3 (1-pass K=2048 s_xprep, hoisted lane addrs, 2-k-tile prefetch)
//    Grid: (N / 128, split_k, 1), Block: 256 threads
// =============================================================================
template <uint32_t RATE_N, uint32_t LD>
__global__ __launch_bounds__(256, 4) void k_trellis_dense_gemv(
    const float* __restrict__ x, const uint32_t* __restrict__ trellis_u32,
    const uint16_t* __restrict__ suh_f16, const uint16_t* __restrict__ svh_f16,
    float* __restrict__ workspace,    // [split_k, N] (unused if split_k == 1)
    uint32_t* __restrict__ counters,  // [N / 128], zero-initialized, self-resetting
    float* __restrict__ y_out,        // [N]
    uint32_t K, uint32_t N, uint32_t split_k) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t sk = blockIdx.y;
  const uint32_t col0 = n_blk * 128u;
  if (col0 >= N || sk >= split_k) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  const uint32_t hblk_total = K >> 7u;
  const uint32_t hblk_start = (hblk_total * sk) / split_k;
  const uint32_t hblk_end = (hblk_total * (sk + 1u)) / split_k;

  __shared__ float s_xprep[CHUNK_K];
  __shared__ float s_out[128];

  const uint32_t ot_total = N >> 4u;
  const size_t row_stride_w = static_cast<size_t>(ot_total) * static_cast<size_t>(W);
  const uint32_t ot = n_blk * 8u + warp_id;
  const uint32_t prow = (lane & 3u) * 2u;
  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (uint32_t hb0 = hblk_start; hb0 < hblk_end; hb0 += CHUNK_HBLK) {
    const uint32_t hb_cnt = (hb0 + CHUNK_HBLK <= hblk_end) ? CHUNK_HBLK : (hblk_end - hb0);
    load_xprep_chunk_h128(x, suh_f16, s_xprep, hb0, hb_cnt, warp_id, lane);
    __syncthreads();

    const uint32_t* wp = trellis_u32 + static_cast<size_t>(hb0 * 8u) * row_stride_w +
                         static_cast<size_t>(ot) * static_cast<size_t>(W);
    dense_kloop_sel<RATE_N, LD>(wp, row_stride_w, addr, s_xprep, hb_cnt * 8u, prow, warp_id, lane,
                                a0, a1, a2, a3);
    if (hb0 + CHUNK_HBLK < hblk_end) __syncthreads();
  }

  warp_reduce_1tile_to_smem(a0, a1, a2, a3, warp_id, lane, s_out);
  __syncthreads();

  if (warp_id == 0u) {
    const F32x4 v = {s_out[lane], s_out[lane + 32u], s_out[lane + 64u], s_out[lane + 96u]};
    if (split_k == 1u) {
      const F32x4 h = stq_h128_warp(v, lane);
      y_out[col0 + lane] = h.x * ld_f16_ro(svh_f16 + col0 + lane);
      y_out[col0 + lane + 32u] = h.y * ld_f16_ro(svh_f16 + col0 + lane + 32u);
      y_out[col0 + lane + 64u] = h.z * ld_f16_ro(svh_f16 + col0 + lane + 64u);
      y_out[col0 + lane + 96u] = h.w * ld_f16_ro(svh_f16 + col0 + lane + 96u);
    } else {
      const size_t base = static_cast<size_t>(sk) * static_cast<size_t>(N) + col0;
      workspace[base + lane] = v.x;
      workspace[base + lane + 32u] = v.y;
      workspace[base + lane + 64u] = v.z;
      workspace[base + lane + 96u] = v.w;
      __threadfence();
      __syncwarp();
      uint32_t done = 0u;
      if (lane == 0u) done = atomicAdd(counters + n_blk, 1u) + 1u;
      done = __shfl_sync(0xFFFFFFFFu, done, 0);
      if (done == split_k) {
        __threadfence();
        F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t s = 0u; s < split_k; ++s) {
          const size_t sb = static_cast<size_t>(s) * static_cast<size_t>(N) + col0;
          acc.x += __ldcg(workspace + sb + lane);
          acc.y += __ldcg(workspace + sb + lane + 32u);
          acc.z += __ldcg(workspace + sb + lane + 64u);
          acc.w += __ldcg(workspace + sb + lane + 96u);
        }
        const F32x4 h = stq_h128_warp(acc, lane);
        y_out[col0 + lane] = h.x * ld_f16_ro(svh_f16 + col0 + lane);
        y_out[col0 + lane + 32u] = h.y * ld_f16_ro(svh_f16 + col0 + lane + 32u);
        y_out[col0 + lane + 64u] = h.z * ld_f16_ro(svh_f16 + col0 + lane + 64u);
        y_out[col0 + lane + 96u] = h.w * ld_f16_ro(svh_f16 + col0 + lane + 96u);
        __syncwarp();
        if (lane == 0u) atomicExch(counters + n_blk, 0u);
      }
    }
  }
}

// =============================================================================
// 2b. Fused GDN RMS-Gated Sigmoid + STQ Dense GEMV for `gdn_out_proj` (`dv == 128` == 1 H128 block!)
//     Eliminates 30 `k_rms_gated_sigmoid` launches + 30 `gdn_out_in` DRAM round-trips per token!
//     Bit-identical to `k_rms_gated_sigmoid(dv=128)` + `k_trellis_dense_gemv`.
// =============================================================================
template <uint32_t RATE_N, uint32_t LD>
__global__ __launch_bounds__(256, 4) void k_trellis_gdn_out_fused_gemv(
    const float* __restrict__ y_raw,   // [nv, 128]
    const float* __restrict__ z_in,    // [nv, 128]
    const float* __restrict__ norm_w,  // [128]
    const uint32_t* __restrict__ trellis_u32,
    const uint16_t* __restrict__ suh_f16,  // [K = nv * 128]
    const uint16_t* __restrict__ svh_f16,  // [N = D]
    float* __restrict__ workspace,         // [split_k, N]
    uint32_t* __restrict__ counters,       // [N / 128]
    float* __restrict__ y_out,             // [N]
    uint32_t K, uint32_t N, uint32_t split_k, float eps) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t sk = blockIdx.y;
  const uint32_t col0 = n_blk * 128u;
  if (col0 >= N || sk >= split_k) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  const uint32_t hblk_total = K >> 7u;
  const uint32_t hblk_start = (hblk_total * sk) / split_k;
  const uint32_t hblk_end = (hblk_total * (sk + 1u)) / split_k;

  __shared__ float s_xprep[CHUNK_K];
  __shared__ float s_out[128];

  const uint32_t ot_total = N >> 4u;
  const size_t row_stride_w = static_cast<size_t>(ot_total) * static_cast<size_t>(W);
  const uint32_t ot = n_blk * 8u + warp_id;
  const uint32_t prow = (lane & 3u) * 2u;
  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);

  const float nw0 = __ldg(norm_w + lane);
  const float nw1 = __ldg(norm_w + lane + 32u);
  const float nw2 = __ldg(norm_w + lane + 64u);
  const float nw3 = __ldg(norm_w + lane + 96u);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (uint32_t hb0 = hblk_start; hb0 < hblk_end; hb0 += CHUNK_HBLK) {
    const uint32_t hb_cnt = (hb0 + CHUNK_HBLK <= hblk_end) ? CHUNK_HBLK : (hblk_end - hb0);
#pragma unroll
    for (uint32_t p = 0u; p < (CHUNK_HBLK / 8u); ++p) {
      const uint32_t hbi = warp_id + p * 8u;
      if (hbi < hb_cnt) {
        const uint32_t kb = (hb0 + hbi) * 128u;
        const float y0 = y_raw[kb + lane];
        const float y1 = y_raw[kb + lane + 32u];
        const float y2 = y_raw[kb + lane + 64u];
        const float y3 = y_raw[kb + lane + 96u];
        float sq = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3)));
        sq = warp_sum_trellis(sq);
        const float r_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
        const float z0 = z_in[kb + lane];
        const float z1 = z_in[kb + lane + 32u];
        const float z2 = z_in[kb + lane + 64u];
        const float z3 = z_in[kb + lane + 96u];
        F32x4 xv;
        xv.x = bf16_round_f32_trellis(y0 * r_rms * nw0 * (1.0f / (1.0f + expf(-z0)))) *
               ld_f16_ro(suh_f16 + kb + lane);
        xv.y = bf16_round_f32_trellis(y1 * r_rms * nw1 * (1.0f / (1.0f + expf(-z1)))) *
               ld_f16_ro(suh_f16 + kb + lane + 32u);
        xv.z = bf16_round_f32_trellis(y2 * r_rms * nw2 * (1.0f / (1.0f + expf(-z2)))) *
               ld_f16_ro(suh_f16 + kb + lane + 64u);
        xv.w = bf16_round_f32_trellis(y3 * r_rms * nw3 * (1.0f / (1.0f + expf(-z3)))) *
               ld_f16_ro(suh_f16 + kb + lane + 96u);
        const F32x4 r = stq_h128_warp(xv, lane);
        const uint32_t sb = hbi * 128u;
        s_xprep[sb + lane] = r.x;
        s_xprep[sb + lane + 32u] = r.y;
        s_xprep[sb + lane + 64u] = r.z;
        s_xprep[sb + lane + 96u] = r.w;
      }
    }
    __syncthreads();

    const uint32_t* wp = trellis_u32 + static_cast<size_t>(hb0 * 8u) * row_stride_w +
                         static_cast<size_t>(ot) * static_cast<size_t>(W);
    dense_kloop_sel<RATE_N, LD>(wp, row_stride_w, addr, s_xprep, hb_cnt * 8u, prow, warp_id, lane,
                                a0, a1, a2, a3);
    if (hb0 + CHUNK_HBLK < hblk_end) __syncthreads();
  }

  warp_reduce_1tile_to_smem(a0, a1, a2, a3, warp_id, lane, s_out);
  __syncthreads();

  if (warp_id == 0u) {
    const F32x4 v = {s_out[lane], s_out[lane + 32u], s_out[lane + 64u], s_out[lane + 96u]};
    if (split_k == 1u) {
      const F32x4 h = stq_h128_warp(v, lane);
      y_out[col0 + lane] = h.x * ld_f16_ro(svh_f16 + col0 + lane);
      y_out[col0 + lane + 32u] = h.y * ld_f16_ro(svh_f16 + col0 + lane + 32u);
      y_out[col0 + lane + 64u] = h.z * ld_f16_ro(svh_f16 + col0 + lane + 64u);
      y_out[col0 + lane + 96u] = h.w * ld_f16_ro(svh_f16 + col0 + lane + 96u);
    } else {
      const size_t base = static_cast<size_t>(sk) * static_cast<size_t>(N) + col0;
      workspace[base + lane] = v.x;
      workspace[base + lane + 32u] = v.y;
      workspace[base + lane + 64u] = v.z;
      workspace[base + lane + 96u] = v.w;
      __threadfence();
      __syncwarp();
      uint32_t done = 0u;
      if (lane == 0u) done = atomicAdd(counters + n_blk, 1u) + 1u;
      done = __shfl_sync(0xFFFFFFFFu, done, 0);
      if (done == split_k) {
        __threadfence();
        F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t s = 0u; s < split_k; ++s) {
          const size_t sb = static_cast<size_t>(s) * static_cast<size_t>(N) + col0;
          acc.x += __ldcg(workspace + sb + lane);
          acc.y += __ldcg(workspace + sb + lane + 32u);
          acc.z += __ldcg(workspace + sb + lane + 64u);
          acc.w += __ldcg(workspace + sb + lane + 96u);
        }
        const F32x4 h = stq_h128_warp(acc, lane);
        y_out[col0 + lane] = h.x * ld_f16_ro(svh_f16 + col0 + lane);
        y_out[col0 + lane + 32u] = h.y * ld_f16_ro(svh_f16 + col0 + lane + 32u);
        y_out[col0 + lane + 64u] = h.z * ld_f16_ro(svh_f16 + col0 + lane + 64u);
        y_out[col0 + lane + 96u] = h.w * ld_f16_ro(svh_f16 + col0 + lane + 96u);
        __syncwarp();
        if (lane == 0u) atomicExch(counters + n_blk, 0u);
      }
    }
  }
}

// =============================================================================
// 3. Batched Shared-Input Dense trellis-w15 GEMV (up to 4 projections in ONE kernel!)
//    Grid: (total_n_blks, split_k, 1), Block: 256 threads.
// =============================================================================
template <uint32_t RATE_N, uint32_t LD>
__global__ __launch_bounds__(256, 4) void k_trellis_batched_dense_gemv(
    const float* __restrict__ x, BatchedDenseDesc desc,
    float* __restrict__ workspace,    // [split_k, total_n_blks * 128]
    uint32_t* __restrict__ counters,  // [total_n_blks], zero-initialized, self-resetting
    uint32_t K, uint32_t split_k) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t g_blk = blockIdx.x;
  const uint32_t sk = blockIdx.y;
  const uint32_t total_blks = desc.blk_offsets[desc.n_projs];
  if (g_blk >= total_blks || sk >= split_k) return;

  uint32_t pid = 0u;
#pragma unroll
  for (uint32_t p = 0u; p < MAX_BATCH_PROJS; ++p) {
    if (p + 1u < desc.n_projs && g_blk >= desc.blk_offsets[p + 1u]) pid = p + 1u;
  }
  const uint32_t n_blk = g_blk - desc.blk_offsets[pid];
  const uint32_t N = desc.n_cols[pid];
  const uint32_t col0 = n_blk * 128u;
  const uint32_t* trellis_u32 = desc.trellis_p[pid];
  const uint16_t* suh_f16 = desc.suh_p[pid];
  const uint16_t* svh_f16 = desc.svh_p[pid];
  float* y_out = desc.y_out_p[pid];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  const uint32_t hblk_total = K >> 7u;
  const uint32_t hblk_start = (hblk_total * sk) / split_k;
  const uint32_t hblk_end = (hblk_total * (sk + 1u)) / split_k;

  __shared__ float s_xprep[CHUNK_K];
  __shared__ float s_out[128];

  const uint32_t ot_total = N >> 4u;
  const size_t row_stride_w = static_cast<size_t>(ot_total) * static_cast<size_t>(W);
  const uint32_t ot = n_blk * 8u + warp_id;
  const uint32_t prow = (lane & 3u) * 2u;
  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (uint32_t hb0 = hblk_start; hb0 < hblk_end; hb0 += CHUNK_HBLK) {
    const uint32_t hb_cnt = (hb0 + CHUNK_HBLK <= hblk_end) ? CHUNK_HBLK : (hblk_end - hb0);
    load_xprep_chunk_h128(x, suh_f16, s_xprep, hb0, hb_cnt, warp_id, lane);
    __syncthreads();

    const uint32_t* wp = trellis_u32 + static_cast<size_t>(hb0 * 8u) * row_stride_w +
                         static_cast<size_t>(ot) * static_cast<size_t>(W);
    dense_kloop_sel<RATE_N, LD>(wp, row_stride_w, addr, s_xprep, hb_cnt * 8u, prow, warp_id, lane,
                                a0, a1, a2, a3);
    if (hb0 + CHUNK_HBLK < hblk_end) __syncthreads();
  }

  warp_reduce_1tile_to_smem(a0, a1, a2, a3, warp_id, lane, s_out);
  __syncthreads();

  if (warp_id == 0u) {
    const F32x4 v = {s_out[lane], s_out[lane + 32u], s_out[lane + 64u], s_out[lane + 96u]};
    if (split_k == 1u) {
      const F32x4 h = stq_h128_warp(v, lane);
      y_out[col0 + lane] = h.x * ld_f16_ro(svh_f16 + col0 + lane);
      y_out[col0 + lane + 32u] = h.y * ld_f16_ro(svh_f16 + col0 + lane + 32u);
      y_out[col0 + lane + 64u] = h.z * ld_f16_ro(svh_f16 + col0 + lane + 64u);
      y_out[col0 + lane + 96u] = h.w * ld_f16_ro(svh_f16 + col0 + lane + 96u);
    } else {
      const size_t total_n = static_cast<size_t>(total_blks) * 128u;
      const size_t base = static_cast<size_t>(sk) * total_n + static_cast<size_t>(g_blk) * 128u;
      workspace[base + lane] = v.x;
      workspace[base + lane + 32u] = v.y;
      workspace[base + lane + 64u] = v.z;
      workspace[base + lane + 96u] = v.w;
      __threadfence();
      __syncwarp();
      uint32_t done = 0u;
      if (lane == 0u) done = atomicAdd(counters + g_blk, 1u) + 1u;
      done = __shfl_sync(0xFFFFFFFFu, done, 0);
      if (done == split_k) {
        __threadfence();
        F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t s = 0u; s < split_k; ++s) {
          const size_t sb = static_cast<size_t>(s) * total_n + static_cast<size_t>(g_blk) * 128u;
          acc.x += __ldcg(workspace + sb + lane);
          acc.y += __ldcg(workspace + sb + lane + 32u);
          acc.z += __ldcg(workspace + sb + lane + 64u);
          acc.w += __ldcg(workspace + sb + lane + 96u);
        }
        const F32x4 h = stq_h128_warp(acc, lane);
        y_out[col0 + lane] = h.x * ld_f16_ro(svh_f16 + col0 + lane);
        y_out[col0 + lane + 32u] = h.y * ld_f16_ro(svh_f16 + col0 + lane + 32u);
        y_out[col0 + lane + 64u] = h.z * ld_f16_ro(svh_f16 + col0 + lane + 64u);
        y_out[col0 + lane + 96u] = h.w * ld_f16_ro(svh_f16 + col0 + lane + 96u);
        __syncwarp();
        if (lane == 0u) atomicExch(counters + g_blk, 0u);
      }
    }
  }
}

}  // namespace trellis
