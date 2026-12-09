// 1-bit Hadamard FRT1-g128 Coarse Draft `lm_head` + Exact Top-128 trellis-w15 K6 Block Rescore
// (`sm_89`, fixed-grid CUDA Graph safe, 100% deterministic ascending-row & ascending-block order,
// exact Metal 32-nibble FP32 scan order, 0 bytes stack frame / 0 spills).
// Target verify ALWAYS stays on exact full K6; FRT1-g128 runs ONLY for `M = 1` MTP draft + `p_hat`.
// clang-format off
#include "cuda_engine_spec.h"
#include "frt1_draft_core.h"
#include "q4_device_math.cuh"
#include "trellis_gemv_core.cuh"
#include "trellis_smallm_mma_v2.cuh"
#include "wave6_frt1_policy.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
// clang-format on

namespace q4spec {

using trellis::CHUNK_HBLK;
using trellis::CHUNK_K;
using trellis::F32x4;
using trellis::ld_f16_ro;
using trellis::make_stq_lane_addr;
using trellis::stq_accum_2tile_lane_hoisted;
using trellis::stq_h128_warp;
using trellis::StqLaneAddr;
using trellis::warp_reduce_1tile_to_smem;

__device__ __forceinline__ float warp_min_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  return v;
}

__device__ __forceinline__ uint32_t warp_min_u32(uint32_t v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (o < v) v = o;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  return v;
}

__device__ __forceinline__ uint32_t warp_scan_incl_u32(uint32_t v, uint32_t lane) {
#pragma unroll
  for (uint32_t off = 1u; off < 32u; off <<= 1u) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= off) v += n;
  }
  return v;
}

// 1. k_frt1_had128: Grid (g128), Block 32 (1 warp/block, zero smem, exact H128(sgn * x)).
__global__ __launch_bounds__(32, 8) void k_frt1_had128(const float* __restrict__ x,
                                                       const float* __restrict__ sgn,
                                                       float* __restrict__ x_had) {
  const uint32_t lane = threadIdx.x;
  const uint32_t base = blockIdx.x * 128u;
  F32x4 xv;
  xv.x = x[base + lane] * __ldg(sgn + base + lane);
  xv.y = x[base + lane + 32u] * __ldg(sgn + base + lane + 32u);
  xv.z = x[base + lane + 64u] * __ldg(sgn + base + lane + 64u);
  xv.w = x[base + lane + 96u] * __ldg(sgn + base + lane + 96u);
  const F32x4 r = stq_h128_warp(xv, lane);
  x_had[base + lane] = r.x;
  x_had[base + lane + 32u] = r.y;
  x_had[base + lane + 64u] = r.z;
  x_had[base + lane + 96u] = r.w;
}

// 2. k_frt1_scan: Grid (ceil(V / 256)), Block 256, exact Metal sequential 32-nibble FP32 sum.
__global__ __launch_bounds__(256, 4) void k_frt1_scan(const uint4* __restrict__ p4,
                                                      const uint16_t* __restrict__ s_f16,
                                                      const float* __restrict__ x_had,
                                                      float* __restrict__ scores,
                                                      float2* __restrict__ tg_minmax, uint32_t g128,
                                                      uint32_t V) {
  __shared__ float s_T[2048];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t row = blockIdx.x * 256u + tid;
  const bool active = row < V;

  float acc = 0.0f;
  for (uint32_t g0 = 0u; g0 < g128; g0 += 4u) {
    const uint32_t ng = (g0 + 4u <= g128) ? 4u : (g128 - g0);
    const uint32_t total_e = ng * 512u;
    for (uint32_t e = tid; e < total_e; e += 256u) {
      const uint32_t g4 = e >> 4u;
      const uint32_t m = e & 15u;
      const float* xp = x_had + g0 * 128u + g4 * 4u;
      const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      s_T[e] = (((m & 1u) ? x0 : -x0) + ((m & 2u) ? x1 : -x1)) +
               (((m & 4u) ? x2 : -x2) + ((m & 8u) ? x3 : -x3));
    }
    __syncthreads();
    if (active) {
      for (uint32_t lg = 0u; lg < ng; ++lg) {
        const size_t idx = static_cast<size_t>(g0 + lg) * V + row;
        const uint4 w = __ldg(p4 + idx);
        const float sc = ld_f16_ro(s_f16 + idx);
        const float* t = s_T + lg * 512u;
        float d = 0.0f;
        d = frt1::frt1_word_accum(d, t, w.x);
        d = frt1::frt1_word_accum(d, t + 128u, w.y);
        d = frt1::frt1_word_accum(d, t + 256u, w.z);
        d = frt1::frt1_word_accum(d, t + 384u, w.w);
        acc = fmaf(sc, d, acc);
      }
    }
    __syncthreads();
  }

  if (active) scores[row] = acc;
  const bool fin = active && isfinite(acc);
  float mn = warp_min_f32(fin ? acc : INFINITY);
  float mx = warp_max_f32(fin ? acc : -INFINITY);
  if (lane == 0u) {
    s_T[warp_id] = mn;
    s_T[8u + warp_id] = mx;
  }
  __syncthreads();
  if (warp_id == 0u) {
    const float tmn = warp_min_f32((lane < 8u) ? s_T[lane] : INFINITY);
    const float tmx = warp_max_f32((lane < 8u) ? s_T[8u + lane] : -INFINITY);
    if (lane == 0u) tg_minmax[blockIdx.x] = make_float2(tmn, tmx);
  }
}

// 3. k_frt1_stats: Grid 1, Block 256 -> global (gmin, gmax, inv_scale) + zero hist[2048].
__global__ __launch_bounds__(256, 4) void k_frt1_stats(const float2* __restrict__ tg_minmax,
                                                       float* __restrict__ meta,
                                                       uint32_t* __restrict__ hist,
                                                       uint32_t ntg_scan) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  for (uint32_t i = tid; i < frt1::HIST_BINS; i += 256u) hist[i] = 0u;

  float mn = INFINITY, mx = -INFINITY;
  for (uint32_t i = tid; i < ntg_scan; i += 256u) {
    const float2 v = tg_minmax[i];
    if (isfinite(v.x)) mn = fminf(mn, v.x);
    if (isfinite(v.y)) mx = fmaxf(mx, v.y);
  }
  mn = warp_min_f32(mn);
  mx = warp_max_f32(mx);
  __shared__ float s_mn[8], s_mx[8];
  if (lane == 0u) {
    s_mn[warp_id] = mn;
    s_mx[warp_id] = mx;
  }
  __syncthreads();
  if (warp_id == 0u) {
    const float tmn = warp_min_f32((lane < 8u) ? s_mn[lane] : INFINITY);
    const float tmx = warp_max_f32((lane < 8u) ? s_mx[lane] : -INFINITY);
    if (lane == 0u) {
      const bool ok = isfinite(tmn) && isfinite(tmx);
      const float span = ok ? (tmx - tmn) : 0.0f;
      meta[0] = ok ? tmn : 0.0f;
      meta[1] = ok ? tmx : 0.0f;
      meta[2] = (span > 1e-12f) ? (2047.999f / span) : 0.0f;
      meta[3] = 0.0f;
    }
  }
}

// 4. k_frt1_hist: Grid (ceil(V / 1024)), Block 256 -> 2048-bin histogram of scores[V].
__global__ __launch_bounds__(256, 4) void k_frt1_hist(const float* __restrict__ scores,
                                                      const float* __restrict__ meta,
                                                      uint32_t* __restrict__ hist, uint32_t V) {
  __shared__ uint32_t lhist[frt1::HIST_BINS];
  const uint32_t tid = threadIdx.x;
  for (uint32_t i = tid; i < frt1::HIST_BINS; i += 256u) lhist[i] = 0u;
  __syncthreads();
  const float gmin = meta[0], inv = meta[2];
  const uint32_t base = blockIdx.x * 1024u;
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    const uint32_t row = base + j * 256u + tid;
    if (row < V) atomicAdd(&lhist[frt1::score_to_bin(scores[row], gmin, inv)], 1u);
  }
  __syncthreads();
  for (uint32_t i = tid; i < frt1::HIST_BINS; i += 256u) {
    const uint32_t c = lhist[i];
    if (c != 0u) atomicAdd(&hist[i], c);
  }
}

// 5. k_frt1_cutoff_128: Grid 1, Block 256 -> (b_cut, n_strict, n_tie) for top-min(128, V).
__global__ __launch_bounds__(256, 4) void k_frt1_cutoff_128(const uint32_t* __restrict__ hist,
                                                            uint32_t* __restrict__ cut_meta,
                                                            uint32_t topk) {
  __shared__ uint32_t bsum[256];
  const uint32_t tid = threadIdx.x;
  uint32_t s = 0u;
  const uint32_t base = tid * 8u;
#pragma unroll
  for (uint32_t j = 0u; j < 8u; ++j) s += hist[base + j];
  bsum[tid] = s;
  __syncthreads();
  if (tid == 0u) {
    uint32_t acc = 0u;
    int blk = 255;
    for (; blk >= 0; --blk) {
      if (acc + bsum[blk] >= topk) break;
      acc += bsum[blk];
    }
    if (blk < 0) blk = 0;
    uint32_t b_cut = 0u;
    for (int j = 7; j >= 0; --j) {
      const uint32_t idx = static_cast<uint32_t>(blk) * 8u + static_cast<uint32_t>(j);
      const uint32_t c = hist[idx];
      if (acc + c >= topk) {
        b_cut = idx;
        break;
      }
      acc += c;
    }
    cut_meta[0] = b_cut;
    cut_meta[1] = acc;
    cut_meta[2] = topk - acc;
    cut_meta[3] = 0u;
  }
}

// 6a. k_frt1_count_chunks_128: Grid (ceil(V / 1024)), Block 256 -> per-chunk strict & tie counts.
__global__ __launch_bounds__(256, 4) void k_frt1_count_chunks_128(
    const float* __restrict__ scores, const float* __restrict__ meta,
    const uint32_t* __restrict__ cut_meta, uint32_t* __restrict__ chunk_strict,
    uint32_t* __restrict__ chunk_tie, uint32_t V) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const float gmin = meta[0], inv = meta[2];
  const uint32_t b_cut = cut_meta[0];
  const uint32_t r0 = blockIdx.x * 1024u + tid * 4u;
  uint32_t ls = 0u, lt = 0u;
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    const uint32_t row = r0 + j;
    if (row < V) {
      const uint32_t b = frt1::score_to_bin(scores[row], gmin, inv);
      if (b > b_cut)
        ++ls;
      else if (b == b_cut)
        ++lt;
    }
  }
  ls = warp_sum_u32(ls);
  lt = warp_sum_u32(lt);
  __shared__ uint32_t sw_s[8], sw_t[8];
  if (lane == 0u) {
    sw_s[warp_id] = ls;
    sw_t[warp_id] = lt;
  }
  __syncthreads();
  if (warp_id == 0u) {
    const uint32_t ts = warp_sum_u32((lane < 8u) ? sw_s[lane] : 0u);
    const uint32_t tt = warp_sum_u32((lane < 8u) ? sw_t[lane] : 0u);
    if (lane == 0u) {
      chunk_strict[blockIdx.x] = ts;
      chunk_tie[blockIdx.x] = tt;
    }
  }
}

// 6b. k_frt1_scan_chunks_128: Grid 1, Block 256 -> deterministic exclusive prefix over <= 1024 chunks.
__global__ __launch_bounds__(256, 4) void k_frt1_scan_chunks_128(
    const uint32_t* __restrict__ chunk_strict, const uint32_t* __restrict__ chunk_tie,
    uint32_t* __restrict__ chunk_strict_off, uint32_t* __restrict__ chunk_tie_off,
    uint32_t n_chunks) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t c0 = tid * 4u;
  const uint32_t s0 = (c0 + 0u < n_chunks) ? chunk_strict[c0 + 0u] : 0u;
  const uint32_t s1 = (c0 + 1u < n_chunks) ? chunk_strict[c0 + 1u] : 0u;
  const uint32_t s2 = (c0 + 2u < n_chunks) ? chunk_strict[c0 + 2u] : 0u;
  const uint32_t s3 = (c0 + 3u < n_chunks) ? chunk_strict[c0 + 3u] : 0u;
  const uint32_t t0 = (c0 + 0u < n_chunks) ? chunk_tie[c0 + 0u] : 0u;
  const uint32_t t1 = (c0 + 1u < n_chunks) ? chunk_tie[c0 + 1u] : 0u;
  const uint32_t t2 = (c0 + 2u < n_chunks) ? chunk_tie[c0 + 2u] : 0u;
  const uint32_t t3 = (c0 + 3u < n_chunks) ? chunk_tie[c0 + 3u] : 0u;

  const uint32_t sum_s = s0 + s1 + s2 + s3;
  const uint32_t sum_t = t0 + t1 + t2 + t3;
  const uint32_t inc_s = warp_scan_incl_u32(sum_s, lane);
  const uint32_t inc_t = warp_scan_incl_u32(sum_t, lane);
  __shared__ uint32_t sw_s[8], sw_t[8];
  if (lane == 31u) {
    sw_s[warp_id] = inc_s;
    sw_t[warp_id] = inc_t;
  }
  __syncthreads();
  if (warp_id == 0u) {
    const uint32_t vs = (lane < 8u) ? sw_s[lane] : 0u;
    const uint32_t vt = (lane < 8u) ? sw_t[lane] : 0u;
    const uint32_t ps = warp_scan_incl_u32(vs, lane) - vs;
    const uint32_t pt = warp_scan_incl_u32(vt, lane) - vt;
    if (lane < 8u) {
      sw_s[lane] = ps;
      sw_t[lane] = pt;
    }
  }
  __syncthreads();
  const uint32_t bs = sw_s[warp_id] + (inc_s - sum_s);
  const uint32_t bt = sw_t[warp_id] + (inc_t - sum_t);
  if (c0 + 0u < n_chunks) {
    chunk_strict_off[c0 + 0u] = bs;
    chunk_tie_off[c0 + 0u] = bt;
  }
  if (c0 + 1u < n_chunks) {
    chunk_strict_off[c0 + 1u] = bs + s0;
    chunk_tie_off[c0 + 1u] = bt + t0;
  }
  if (c0 + 2u < n_chunks) {
    chunk_strict_off[c0 + 2u] = bs + s0 + s1;
    chunk_tie_off[c0 + 2u] = bt + t0 + t1;
  }
  if (c0 + 3u < n_chunks) {
    chunk_strict_off[c0 + 3u] = bs + s0 + s1 + s2;
    chunk_tie_off[c0 + 3u] = bt + t0 + t1 + t2;
  }
}

// 6c. k_frt1_scatter_128: Grid (ceil(V / 1024)), Block 256 -> deterministic ascending-row scatter.
__global__ __launch_bounds__(256, 4) void k_frt1_scatter_128(
    const float* __restrict__ scores, const float* __restrict__ meta,
    const uint32_t* __restrict__ cut_meta, const uint32_t* __restrict__ chunk_strict_off,
    const uint32_t* __restrict__ chunk_tie_off, uint32_t* __restrict__ cand, uint32_t V,
    uint32_t topk) {
  const uint32_t g_s = chunk_strict_off[blockIdx.x];
  const uint32_t g_t = chunk_tie_off[blockIdx.x];
  const uint32_t n_strict = cut_meta[1];
  const uint32_t n_tie = cut_meta[2];
  if (g_s >= topk && g_t >= n_tie) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const float gmin = meta[0], inv = meta[2];
  const uint32_t b_cut = cut_meta[0];
  const uint32_t r0 = blockIdx.x * 1024u + tid * 4u;

  uint32_t smask = 0u, tmask = 0u;
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    const uint32_t row = r0 + j;
    if (row < V) {
      const uint32_t b = frt1::score_to_bin(scores[row], gmin, inv);
      if (b > b_cut)
        smask |= (1u << j);
      else if (b == b_cut)
        tmask |= (1u << j);
    }
  }
  const uint32_t ls = __popc(smask);
  const uint32_t lt = __popc(tmask);
  const uint32_t inc_s = warp_scan_incl_u32(ls, lane);
  const uint32_t inc_t = warp_scan_incl_u32(lt, lane);
  __shared__ uint32_t sw_s[8], sw_t[8];
  if (lane == 31u) {
    sw_s[warp_id] = inc_s;
    sw_t[warp_id] = inc_t;
  }
  __syncthreads();
  if (warp_id == 0u) {
    const uint32_t vs = (lane < 8u) ? sw_s[lane] : 0u;
    const uint32_t vt = (lane < 8u) ? sw_t[lane] : 0u;
    const uint32_t ps = warp_scan_incl_u32(vs, lane) - vs;
    const uint32_t pt = warp_scan_incl_u32(vt, lane) - vt;
    if (lane < 8u) {
      sw_s[lane] = ps;
      sw_t[lane] = pt;
    }
  }
  __syncthreads();

  uint32_t ps = g_s + sw_s[warp_id] + (inc_s - ls);
  uint32_t pt = g_t + sw_t[warp_id] + (inc_t - lt);
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    if ((smask & (1u << j)) != 0u) {
      if (ps < topk) cand[ps] = r0 + j;
      ++ps;
    } else if ((tmask & (1u << j)) != 0u) {
      if (pt < n_tie) cand[n_strict + pt] = r0 + j;
      ++pt;
    }
  }
}
#include "decode_frt1_draft_part2.cuh"
