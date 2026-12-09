// Unified Small-M (M=1..8) Orientation-A STQ-MMA Dense & Zero-Atomic MoE Kernels (sm_89, 0 spills).
// Weights are decoded directly into `mma.m16n8k16` operand A (`a=(r01,r45,r23,r67)`), reading every
// quantized STQ trellis tile ONCE across all M <= 8 candidate tokens (1x DRAM traffic vs M=1!).
// Activations use dynamic per-chunk `max|x|/1024` row-scale + FP16 hi/lo split for full FP32 precision
// with zero overflow even for |x| > 32768 (Opus Trap #2). MoE kernels run at `split_k = 1` (zero atomics!).
// MMA needs an sm80 image on an sm80+ device; `trellis_smallm_path` probes this kernel image and fails
// fast (cudaErrorUnsupportedPtxVersion) on SM75 / sm_75 PTX JIT. Unsupported launches trap.
// clang-format off
#include "erallm_internal.h"
#include "trellis_gemv_core.cuh"
#include "trellis_smallm_check.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
// clang-format on

namespace trellis {

static constexpr uint32_t SM_CHUNK_HBLK = 4u;
static constexpr uint32_t SM_CHUNK_K = SM_CHUNK_HBLK * 128u;  // 512
static constexpr uint32_t SM_STRIDE_U16 = SM_CHUNK_K + 8u;  // 520: row = 260 words = 4 banks apart

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

// Transform up to 4 H128 blocks (512 cols) for up to 8 tokens into bank-conflict-free
// `s_x_hi[8][520]` and `s_x_lo[8][520]` with per-token dynamic `row_scale = max_abs / 1024.0f`.
// Warp `w < m_cnt` owns token `w`; unused warps zero their column cleanly.
__device__ __forceinline__ void load_xprep_smallm_chunk(
    const float* __restrict__ x_m,         // [M, K] (when tok_idx == nullptr) or [M_all, K]
    const uint32_t* __restrict__ tok_idx,  // optional [m_cnt] gather map; nullptr => identity
    const uint16_t* __restrict__ suh_f16,  // [K]
    uint16_t (*s_x_hi)[SM_STRIDE_U16], uint16_t (*s_x_lo)[SM_STRIDE_U16],
    float* __restrict__ s_chunk_sc,  // [8]
    uint32_t m_cnt, uint32_t K, uint32_t hb0, uint32_t hb_cnt, uint32_t warp_id, uint32_t lane) {
  if (warp_id < m_cnt) {
    const uint32_t src_t = (tok_idx != nullptr) ? tok_idx[warp_id] : warp_id;
    const float* x_row = x_m + static_cast<size_t>(src_t) * K;
    float r0[SM_CHUNK_HBLK], r1[SM_CHUNK_HBLK], r2[SM_CHUNK_HBLK], r3[SM_CHUNK_HBLK];
    float max_a = 0.0f;
#pragma unroll
    for (uint32_t hbi = 0u; hbi < SM_CHUNK_HBLK; ++hbi) {
      if (hbi < hb_cnt) {
        const uint32_t kb = (hb0 + hbi) * 128u;
        F32x4 xv;
        xv.x = x_row[kb + lane] * ld_f16_ro(suh_f16 + kb + lane);
        xv.y = x_row[kb + lane + 32u] * ld_f16_ro(suh_f16 + kb + lane + 32u);
        xv.z = x_row[kb + lane + 64u] * ld_f16_ro(suh_f16 + kb + lane + 64u);
        xv.w = x_row[kb + lane + 96u] * ld_f16_ro(suh_f16 + kb + lane + 96u);
        const F32x4 r = stq_h128_warp(xv, lane);
        r0[hbi] = r.x;
        r1[hbi] = r.y;
        r2[hbi] = r.z;
        r3[hbi] = r.w;
        max_a = fmaxf(max_a, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
      } else {
        r0[hbi] = 0.0f;
        r1[hbi] = 0.0f;
        r2[hbi] = 0.0f;
        r3[hbi] = 0.0f;
      }
    }
    max_a = warp_max_f32(max_a);
    const bool nz = (max_a > 0.0f) && isfinite(max_a);
    const float sc = nz ? (max_a * (1.0f / 1024.0f)) : 0.0f;
    const float inv_sc = nz ? (1024.0f / max_a) : 0.0f;
    if (lane == 0u) s_chunk_sc[warp_id] = sc;

    uint16_t* hi_row = s_x_hi[warp_id];
    uint16_t* lo_row = s_x_lo[warp_id];
#pragma unroll
    for (uint32_t hbi = 0u; hbi < SM_CHUNK_HBLK; ++hbi) {
      if (hbi < hb_cnt) {
        const uint32_t sb = hbi * 128u;
        f32_split_f16_hilo(r0[hbi] * inv_sc, hi_row[sb + lane], lo_row[sb + lane]);
        f32_split_f16_hilo(r1[hbi] * inv_sc, hi_row[sb + lane + 32u], lo_row[sb + lane + 32u]);
        f32_split_f16_hilo(r2[hbi] * inv_sc, hi_row[sb + lane + 64u], lo_row[sb + lane + 64u]);
        f32_split_f16_hilo(r3[hbi] * inv_sc, hi_row[sb + lane + 96u], lo_row[sb + lane + 96u]);
      }
    }
  } else {
    if (lane == 0u) s_chunk_sc[warp_id] = 0.0f;
    uint16_t* hi_row = s_x_hi[warp_id];
    uint16_t* lo_row = s_x_lo[warp_id];
#pragma unroll
    for (uint32_t hbi = 0u; hbi < SM_CHUNK_HBLK; ++hbi) {
      if (hbi < hb_cnt) {
        const uint32_t sb = hbi * 128u;
        hi_row[sb + lane] = 0u;
        lo_row[sb + lane] = 0u;
        hi_row[sb + lane + 32u] = 0u;
        lo_row[sb + lane + 32u] = 0u;
        hi_row[sb + lane + 64u] = 0u;
        lo_row[sb + lane + 64u] = 0u;
        hi_row[sb + lane + 96u] = 0u;
        lo_row[sb + lane + 96u] = 0u;
      }
    }
  }
}

// Inner Orientation-A MMA loop over `tk_cnt = hb_cnt * 8` tiles (weights as A, M<=8 tokens as B hi+lo).
template <uint32_t RATE_N>
__device__ __forceinline__ void stq_smallm_mma_chunk_accum(
    const uint32_t* __restrict__ wp, size_t row_stride_w, const StqLaneAddr<RATE_N>& addr,
    const uint16_t (*s_x_hi)[SM_STRIDE_U16], const uint16_t (*s_x_lo)[SM_STRIDE_U16],
    const float* __restrict__ s_chunk_sc, uint32_t tk_cnt, uint32_t lane, float& tot0, float& tot1,
    float& tot2, float& tot3) {
  const uint32_t gid = lane >> 2u;       // 0..7 -> token col in B
  const uint32_t k0 = (lane & 3u) * 2u;  // 0, 2, 4, 6 -> k pair in B
  float cc0 = 0.0f, cc1 = 0.0f, cc2 = 0.0f, cc3 = 0.0f;
  for (uint32_t tkl = 0u; tkl < tk_cnt; ++tkl) {
    uint32_t r01, r23, r45, r67;
    stq_decode_tile_h2<RATE_N>(wp, addr, r01, r23, r45, r67);
    wp += row_stride_w;

    const uint32_t kb = tkl * 16u + k0;
    const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_x_hi[gid][kb]);
    const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_x_hi[gid][kb + 8u]);
    const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_x_lo[gid][kb]);
    const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_x_lo[gid][kb + 8u]);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    mma_m16n8k16_f32_f16(cc0, cc1, cc2, cc3, r01, r45, r23, r67, b0_hi, b1_hi, cc0, cc1, cc2, cc3);
    mma_m16n8k16_f32_f16(cc0, cc1, cc2, cc3, r01, r45, r23, r67, b0_lo, b1_lo, cc0, cc1, cc2, cc3);
#else
    (void)r01;
    (void)r23;
    (void)r45;
    (void)r67;
    (void)b0_hi;
    (void)b1_hi;
    (void)b0_lo;
    (void)b1_lo;
#if defined(__CUDA_ARCH__)
    __trap();  // never silent zeros: hosts gate on `trellis_smallm_path` (fails fast below sm80 MMA)
#endif
#endif
  }
  const uint32_t c_col0 = (lane & 3u) * 2u;
  const float sc0 = s_chunk_sc[c_col0];
  const float sc1 = s_chunk_sc[c_col0 + 1u];
  tot0 = fmaf(cc0, sc0, tot0);
  tot1 = fmaf(cc1, sc1, tot1);
  tot2 = fmaf(cc2, sc0, tot2);
  tot3 = fmaf(cc3, sc1, tot3);
}

// Scatter warp's 16x8 Orientation-A accumulators into `s_out[8][128]` (applying STQ 4096.0f scale).
__device__ __forceinline__ void scatter_smallm_acc_to_smem(float tot0, float tot1, float tot2,
                                                           float tot3, uint32_t warp_id,
                                                           uint32_t lane, float (*s_out)[128]) {
  const uint32_t gid = lane >> 2u;
  const uint32_t t0 = (lane & 3u) * 2u;
  const uint32_t n0 = warp_id * 16u + gid;
  s_out[t0][n0] = tot0 * 4096.0f;
  s_out[t0 + 1u][n0] = tot1 * 4096.0f;
  s_out[t0][n0 + 8u] = tot2 * 4096.0f;
  s_out[t0 + 1u][n0 + 8u] = tot3 * 4096.0f;
}

// Apply output H128 + svh for `m_cnt <= 8` tokens (warp `w < m_cnt` owns token `w`!).
__device__ __forceinline__ void apply_h128_svh_smallm_write(
    const float (*s_out)[128], const uint16_t* __restrict__ svh_f16, float* __restrict__ y_out,
    uint32_t m_cnt, uint32_t col0, uint32_t N, uint32_t warp_id, uint32_t lane) {
  if (warp_id < m_cnt) {
    F32x4 ov;
    ov.x = s_out[warp_id][lane];
    ov.y = s_out[warp_id][lane + 32u];
    ov.z = s_out[warp_id][lane + 64u];
    ov.w = s_out[warp_id][lane + 96u];
    const F32x4 r = stq_h128_warp(ov, lane);
    float* dst = y_out + static_cast<size_t>(warp_id) * N + col0;
    dst[lane] = r.x * ld_f16_ro(svh_f16 + col0 + lane);
    dst[lane + 32u] = r.y * ld_f16_ro(svh_f16 + col0 + lane + 32u);
    dst[lane + 64u] = r.z * ld_f16_ro(svh_f16 + col0 + lane + 64u);
    dst[lane + 96u] = r.w * ld_f16_ro(svh_f16 + col0 + lane + 96u);
  }
}

// =============================================================================
// 1. Dense Small-M (M=1..8) STQ-MMA Projection
//    Grid: (N / 128, split_k, 1), Block: 256 threads (8 warps)
//    Note: At M >= 2, split_k = 1 is preferred whenever N >= 2048; supports split_k > 1 cleanly.
// =============================================================================
template <uint32_t RATE_N>
__global__ __launch_bounds__(256, 4) void k_trellis_dense_smallm(
    const float* __restrict__ x_m,  // [M, K]
    const uint32_t* __restrict__ trellis_u32, const uint16_t* __restrict__ suh_f16,
    const uint16_t* __restrict__ svh_f16,
    float* __restrict__ y_out_m,  // [M, N]
    uint32_t M, uint32_t K, uint32_t N) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t col0 = n_blk * 128u;
  if (col0 >= N || M == 0u || M > 8u) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ union {
    struct {
      uint16_t hi[8][SM_STRIDE_U16];
      uint16_t lo[8][SM_STRIDE_U16];
    } x;
    float out[8][128];
  } smem;
  __shared__ float s_chunk_sc[8];

  const uint32_t n_tiles_n = N >> 4u;
  const uint32_t t_n = n_blk * 8u + warp_id;
  const size_t row_stride_w = static_cast<size_t>(n_tiles_n) * W;
  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);
  const uint32_t hblk_total = K >> 7u;

  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
  for (uint32_t hb0 = 0u; hb0 < hblk_total; hb0 += SM_CHUNK_HBLK) {
    const uint32_t hb_cnt =
        (hb0 + SM_CHUNK_HBLK <= hblk_total) ? SM_CHUNK_HBLK : (hblk_total - hb0);
    load_xprep_smallm_chunk(x_m, nullptr, suh_f16, smem.x.hi, smem.x.lo, s_chunk_sc, M, K, hb0,
                            hb_cnt, warp_id, lane);
    __syncthreads();

    const uint32_t* wp = trellis_u32 + (static_cast<size_t>(hb0 * 8u) * n_tiles_n + t_n) * W;
    stq_smallm_mma_chunk_accum<RATE_N>(wp, row_stride_w, addr, smem.x.hi, smem.x.lo, s_chunk_sc,
                                       hb_cnt * 8u, lane, tot0, tot1, tot2, tot3);
    __syncthreads();
  }

  scatter_smallm_acc_to_smem(tot0, tot1, tot2, tot3, warp_id, lane, smem.out);
  __syncthreads();
  apply_h128_svh_smallm_write(smem.out, svh_f16, y_out_m, M, col0, N, warp_id, lane);
}

// =============================================================================
// 2. Batched Dense Small-M (P <= 4 projections sharing input `x_m [M, K]`, e.g. GDN qkv+z / QSA q+k+v+idx)
//    Grid: (total_n_blks), Block: 256 threads
// =============================================================================
template <uint32_t RATE_N>
__global__ __launch_bounds__(256,
                             4) void k_trellis_batched_dense_smallm(const float* __restrict__ x_m,
                                                                    BatchedDenseDesc desc,
                                                                    uint32_t M, uint32_t K) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t g_blk = blockIdx.x;
  if (M == 0u || M > 8u) return;

  uint32_t p = 0u;
  uint32_t local_blk = g_blk;
  if (desc.n_projs > 1u && g_blk >= desc.blk_offsets[1]) {
    p = 1u;
    local_blk = g_blk - desc.blk_offsets[1];
  }
  if (desc.n_projs > 2u && g_blk >= desc.blk_offsets[2]) {
    p = 2u;
    local_blk = g_blk - desc.blk_offsets[2];
  }
  if (desc.n_projs > 3u && g_blk >= desc.blk_offsets[3]) {
    p = 3u;
    local_blk = g_blk - desc.blk_offsets[3];
  }

  const uint32_t N = desc.n_cols[p];
  const uint32_t col0 = local_blk * 128u;
  if (col0 >= N) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ union {
    struct {
      uint16_t hi[8][SM_STRIDE_U16];
      uint16_t lo[8][SM_STRIDE_U16];
    } x;
    float out[8][128];
  } smem;
  __shared__ float s_chunk_sc[8];

  const uint32_t n_tiles_n = N >> 4u;
  const uint32_t t_n = local_blk * 8u + warp_id;
  const size_t row_stride_w = static_cast<size_t>(n_tiles_n) * W;
  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);
  const uint32_t hblk_total = K >> 7u;

  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
  for (uint32_t hb0 = 0u; hb0 < hblk_total; hb0 += SM_CHUNK_HBLK) {
    const uint32_t hb_cnt =
        (hb0 + SM_CHUNK_HBLK <= hblk_total) ? SM_CHUNK_HBLK : (hblk_total - hb0);
    load_xprep_smallm_chunk(x_m, nullptr, desc.suh_p[p], smem.x.hi, smem.x.lo, s_chunk_sc, M, K,
                            hb0, hb_cnt, warp_id, lane);
    __syncthreads();

    const uint32_t* wp = desc.trellis_p[p] + (static_cast<size_t>(hb0 * 8u) * n_tiles_n + t_n) * W;
    stq_smallm_mma_chunk_accum<RATE_N>(wp, row_stride_w, addr, smem.x.hi, smem.x.lo, s_chunk_sc,
                                       hb_cnt * 8u, lane, tot0, tot1, tot2, tot3);
    __syncthreads();
  }

  scatter_smallm_acc_to_smem(tot0, tot1, tot2, tot3, warp_id, lane, smem.out);
  __syncthreads();
  apply_h128_svh_smallm_write(smem.out, desc.svh_p[p], desc.y_out_p[p], M, col0, N, warp_id, lane);
}

// =============================================================================
// 3. Deterministic Small-M MoE Expert Deduplicator (1 CTA, 256 threads, zero host sync!)
//    Inputs: topk_ids_m [M, topk_total] (slots 0..topk-1 routed, slot topk = shared expert `ne`),
//            topk_wts_m [M, topk_total].
//    Outputs: d_u_count [1], u_eids [max_u], u_tok_mask [max_u], u_tok_wt [max_u * M_MAX],
//             u_tok_slot [max_u * M_MAX].
// =============================================================================
__global__ __launch_bounds__(256, 1) void k_moe_dedup_smallm(
    const int32_t* __restrict__ topk_ids_m,  // [M, topk_total]
    const float* __restrict__ topk_wts_m,    // [M, topk_total]
    uint32_t* __restrict__ d_u_count, int32_t* __restrict__ u_eids,
    uint32_t* __restrict__ u_tok_mask,
    float* __restrict__ u_tok_wt,      // [max_u, M_STRIDE]
    int32_t* __restrict__ u_tok_slot,  // [max_u, M_STRIDE]
    uint32_t M, uint32_t ne, uint32_t topk_total, uint32_t m_stride, uint32_t max_u) {
  const uint32_t tid = threadIdx.x;
  const uint32_t total_e = ne + 1u;  // 0..ne-1 routed, ne = shared

  __shared__ uint32_t s_mask[257];
  __shared__ float s_wt[257][8];
  __shared__ int32_t s_slot[257][8];

  for (uint32_t e = tid; e < total_e && e < 257u; e += 256u) {
    s_mask[e] = 0u;
    for (uint32_t t = 0u; t < 8u; ++t) {
      s_wt[e][t] = 0.0f;
      s_slot[e][t] = -1;
    }
  }
  __syncthreads();

  if (tid == 0u) {
    // Sequential over <= 54 routed slots (6 * 9 = 54) -> < 1 us, 100% deterministic, zero race!
    for (uint32_t t = 0u; t < M; ++t) {
      for (uint32_t s = 0u; s < topk_total; ++s) {
        const int32_t eid = topk_ids_m[t * topk_total + s];
        if (eid >= 0 && static_cast<uint32_t>(eid) < total_e && eid < 257) {
          const uint32_t ue = static_cast<uint32_t>(eid);
          s_mask[ue] |= (1u << t);
          s_wt[ue][t] = topk_wts_m[t * topk_total + s];
          s_slot[ue][t] = static_cast<int32_t>(s);
        }
      }
    }
    uint32_t u = 0u;
    for (uint32_t e = 0u; e < total_e && e < 257u; ++e) {
      if (s_mask[e] != 0u && u < max_u) {
        u_eids[u] = static_cast<int32_t>(e);
        u_tok_mask[u] = s_mask[e];
        for (uint32_t t = 0u; t < m_stride; ++t) {
          u_tok_wt[u * m_stride + t] = s_wt[e][t];
          u_tok_slot[u * m_stride + t] = s_slot[e][t];
        }
        ++u;
      }
    }
    d_u_count[0] = u;
  }
}

// =============================================================================
// 4. Zero-Atomic Small-M MoE Gate/Up STQ-MMA (`split_k = 1`, early-exit CTAs touch NO atomics!)
//    Grid: (I / 128, max_u, 2), Block: 256 threads
//    Dynamic rate dispatch across the canonical 9 trellis-w15 rates (`TRELLIS_FOR_EACH_STQ_RATE`) per expert `u`.
// =============================================================================
template <uint32_t RATE_N>
__device__ __forceinline__ void moe_smallm_kloop_rate(
    const uint32_t* __restrict__ trellis_u32, const float* __restrict__ x_src,
    const uint32_t* __restrict__ s_toks, const uint16_t* __restrict__ suh_f16,
    uint16_t (*s_x_hi)[SM_STRIDE_U16], uint16_t (*s_x_lo)[SM_STRIDE_U16],
    float* __restrict__ s_chunk_sc, uint32_t m_cnt, uint32_t K, uint32_t N, uint32_t n_blk,
    uint32_t warp_id, uint32_t lane, float& tot0, float& tot1, float& tot2, float& tot3) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t n_tiles_n = N >> 4u;
  const uint32_t t_n = n_blk * 8u + warp_id;
  const size_t row_stride_w = static_cast<size_t>(n_tiles_n) * W;
  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);
  const uint32_t hblk_total = K >> 7u;

  for (uint32_t hb0 = 0u; hb0 < hblk_total; hb0 += SM_CHUNK_HBLK) {
    const uint32_t hb_cnt =
        (hb0 + SM_CHUNK_HBLK <= hblk_total) ? SM_CHUNK_HBLK : (hblk_total - hb0);
    load_xprep_smallm_chunk(x_src, s_toks, suh_f16, s_x_hi, s_x_lo, s_chunk_sc, m_cnt, K, hb0,
                            hb_cnt, warp_id, lane);
    __syncthreads();

    const uint32_t* wp = trellis_u32 + (static_cast<size_t>(hb0 * 8u) * n_tiles_n + t_n) * W;
    stq_smallm_mma_chunk_accum<RATE_N>(wp, row_stride_w, addr, s_x_hi, s_x_lo, s_chunk_sc,
                                       hb_cnt * 8u, lane, tot0, tot1, tot2, tot3);
    __syncthreads();
  }
}

__device__ __forceinline__ void moe_smallm_kloop_dispatch(
    int32_t rate_n, const uint32_t* __restrict__ trellis_u32, const float* __restrict__ x_src,
    const uint32_t* __restrict__ s_toks, const uint16_t* __restrict__ suh_f16,
    uint16_t (*s_x_hi)[SM_STRIDE_U16], uint16_t (*s_x_lo)[SM_STRIDE_U16],
    float* __restrict__ s_chunk_sc, uint32_t m_cnt, uint32_t K, uint32_t N, uint32_t n_blk,
    uint32_t warp_id, uint32_t lane, float& tot0, float& tot1, float& tot2, float& tot3) {
  switch (rate_n) {
#define SM_MOE_CASE(R)                                                                           \
  case R:                                                                                        \
    moe_smallm_kloop_rate<R##u>(trellis_u32, x_src, s_toks, suh_f16, s_x_hi, s_x_lo, s_chunk_sc, \
                                m_cnt, K, N, n_blk, warp_id, lane, tot0, tot1, tot2, tot3);      \
    break;
    TRELLIS_FOR_EACH_STQ_RATE(SM_MOE_CASE)
#undef SM_MOE_CASE
    default:
      break;
  }
}

__global__ __launch_bounds__(256, 4) void k_trellis_moe_smallm_gate_up(
    const float* __restrict__ xm_f,  // [M, D]
    const uint32_t* __restrict__ d_u_count, const int32_t* __restrict__ u_eids,
    const uint32_t* __restrict__ u_tok_mask, const int32_t* __restrict__ gate_rates,
    const int64_t* __restrict__ gate_tr_p, const int64_t* __restrict__ gate_suh_p,
    const int64_t* __restrict__ gate_svh_p, const int32_t* __restrict__ up_rates,
    const int64_t* __restrict__ up_tr_p, const int64_t* __restrict__ up_suh_p,
    const int64_t* __restrict__ up_svh_p,
    float* __restrict__ y_gate_u,  // [max_u, m_stride, I]
    float* __restrict__ y_up_u,    // [max_u, m_stride, I]
    uint32_t D, uint32_t I, uint32_t m_stride) {
  const uint32_t u = blockIdx.y;
  if (u >= d_u_count[0]) return;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t col0 = n_blk * 128u;
  if (col0 >= I) return;
  const bool is_up = (blockIdx.z != 0u);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ uint32_t s_toks[8];
  __shared__ uint32_t s_mcnt;
  if (tid == 0u) {
    uint32_t mask = u_tok_mask[u];
    uint32_t cnt = 0u;
    for (uint32_t t = 0u; t < m_stride; ++t) {
      if ((mask & (1u << t)) != 0u) s_toks[cnt++] = t;
    }
    s_mcnt = cnt;
  }
  __syncthreads();
  const uint32_t m_cnt = s_mcnt;
  if (m_cnt == 0u) return;

  const int32_t eid = u_eids[u];
  const int32_t rate_n = is_up ? up_rates[eid] : gate_rates[eid];
  const uint32_t* tr = reinterpret_cast<const uint32_t*>(is_up ? up_tr_p[eid] : gate_tr_p[eid]);
  const uint16_t* suh = reinterpret_cast<const uint16_t*>(is_up ? up_suh_p[eid] : gate_suh_p[eid]);
  const uint16_t* svh = reinterpret_cast<const uint16_t*>(is_up ? up_svh_p[eid] : gate_svh_p[eid]);

  __shared__ union {
    struct {
      uint16_t hi[8][SM_STRIDE_U16];
      uint16_t lo[8][SM_STRIDE_U16];
    } x;
    float out[8][128];
  } smem;
  __shared__ float s_chunk_sc[8];

  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
  moe_smallm_kloop_dispatch(rate_n, tr, xm_f, s_toks, suh, smem.x.hi, smem.x.lo, s_chunk_sc, m_cnt,
                            D, I, n_blk, warp_id, lane, tot0, tot1, tot2, tot3);

  scatter_smallm_acc_to_smem(tot0, tot1, tot2, tot3, warp_id, lane, smem.out);
  __syncthreads();

  float* y_base = (is_up ? y_up_u : y_gate_u) + static_cast<size_t>(u) * m_stride * I;
  apply_h128_svh_smallm_write(smem.out, svh, y_base, m_cnt, col0, I, warp_id, lane);
}

// SwiGLU + BF16 round on `[max_u, m_stride, I]` -> `down_x_u [max_u, m_stride, I]`
// Grid: (max_u, m_stride), Block: 256
__global__ __launch_bounds__(256, 4) void k_moe_smallm_swiglu(
    const uint32_t* __restrict__ d_u_count, const uint32_t* __restrict__ u_tok_mask,
    const float* __restrict__ y_gate_u, const float* __restrict__ y_up_u,
    float* __restrict__ down_x_u, uint32_t I, uint32_t m_stride) {
  const uint32_t u = blockIdx.x;
  const uint32_t local_m = blockIdx.y;
  if (u >= d_u_count[0]) return;
  const uint32_t m_cnt = __popc(u_tok_mask[u]);
  if (local_m >= m_cnt) return;

  const size_t off = (static_cast<size_t>(u) * m_stride + local_m) * I;
  const float* g = y_gate_u + off;
  const float* up = y_up_u + off;
  float* dst = down_x_u + off;
  for (uint32_t i = threadIdx.x; i < I; i += 256u) {
    const float gv = g[i];
    const float silu = gv / (1.0f + expf(-gv));
    dst[i] = bf16_round_f32_trellis(silu * up[i]);
  }
}

// =============================================================================
// 5. Zero-Atomic Small-M MoE Down STQ-MMA (`split_k = 1`) -> `y_dn_slots[t, slot, D]`
//    Grid: (D / 128, max_u, 1), Block: 256 threads
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_trellis_moe_smallm_down(
    const float* __restrict__ down_x_u,  // [max_u, m_stride, I]
    const uint32_t* __restrict__ d_u_count, const int32_t* __restrict__ u_eids,
    const uint32_t* __restrict__ u_tok_mask,
    const float* __restrict__ u_tok_wt,      // [max_u, m_stride]
    const int32_t* __restrict__ u_tok_slot,  // [max_u, m_stride]
    const int32_t* __restrict__ down_rates, const int64_t* __restrict__ down_tr_p,
    const int64_t* __restrict__ down_suh_p, const int64_t* __restrict__ down_svh_p,
    float* __restrict__ y_dn_slots,  // [M_MAX, topk_total, D]
    uint32_t D, uint32_t I, uint32_t topk_total, uint32_t m_stride) {
  const uint32_t u = blockIdx.y;
  if (u >= d_u_count[0]) return;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t col0 = n_blk * 128u;
  if (col0 >= D) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ uint32_t s_dst_tok[8];
  __shared__ uint32_t s_dst_slot[8];
  __shared__ float s_dst_wt[8];
  __shared__ uint32_t s_mcnt;
  if (tid == 0u) {
    uint32_t mask = u_tok_mask[u];
    uint32_t cnt = 0u;
    for (uint32_t t = 0u; t < m_stride; ++t) {
      if ((mask & (1u << t)) != 0u) {
        s_dst_tok[cnt] = t;
        s_dst_slot[cnt] = static_cast<uint32_t>(u_tok_slot[u * m_stride + t]);
        s_dst_wt[cnt] = u_tok_wt[u * m_stride + t];
        ++cnt;
      }
    }
    s_mcnt = cnt;
  }
  __syncthreads();
  const uint32_t m_cnt = s_mcnt;
  if (m_cnt == 0u) return;

  const int32_t eid = u_eids[u];
  const int32_t rate_n = down_rates[eid];
  const uint32_t* tr = reinterpret_cast<const uint32_t*>(down_tr_p[eid]);
  const uint16_t* suh = reinterpret_cast<const uint16_t*>(down_suh_p[eid]);
  const uint16_t* svh = reinterpret_cast<const uint16_t*>(down_svh_p[eid]);

  __shared__ union {
    struct {
      uint16_t hi[8][SM_STRIDE_U16];
      uint16_t lo[8][SM_STRIDE_U16];
    } x;
    float out[8][128];
  } smem;
  __shared__ float s_chunk_sc[8];

  const float* x_u = down_x_u + static_cast<size_t>(u) * m_stride * I;
  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
  moe_smallm_kloop_dispatch(rate_n, tr, x_u, nullptr, suh, smem.x.hi, smem.x.lo, s_chunk_sc, m_cnt,
                            I, D, n_blk, warp_id, lane, tot0, tot1, tot2, tot3);

  scatter_smallm_acc_to_smem(tot0, tot1, tot2, tot3, warp_id, lane, smem.out);
  __syncthreads();

  if (warp_id < m_cnt) {
    F32x4 ov;
    ov.x = smem.out[warp_id][lane];
    ov.y = smem.out[warp_id][lane + 32u];
    ov.z = smem.out[warp_id][lane + 64u];
    ov.w = smem.out[warp_id][lane + 96u];
    const F32x4 r = stq_h128_warp(ov, lane);
    const float wt = s_dst_wt[warp_id];
    const size_t dst_off =
        (static_cast<size_t>(s_dst_tok[warp_id]) * topk_total + s_dst_slot[warp_id]) * D + col0;
    y_dn_slots[dst_off + lane] = r.x * ld_f16_ro(svh + col0 + lane) * wt;
    y_dn_slots[dst_off + lane + 32u] = r.y * ld_f16_ro(svh + col0 + lane + 32u) * wt;
    y_dn_slots[dst_off + lane + 64u] = r.z * ld_f16_ro(svh + col0 + lane + 64u) * wt;
    y_dn_slots[dst_off + lane + 96u] = r.w * ld_f16_ro(svh + col0 + lane + 96u) * wt;
  }
}

// Deterministic slot-ordered reduction `y_dn_slots [M, topk_total, D]` -> `moe_out_m [M, D]`
// Grid: ((D + 255) / 256, M), Block: 256
__global__ __launch_bounds__(256, 4) void k_moe_smallm_reduce(const float* __restrict__ y_dn_slots,
                                                              float* __restrict__ moe_out_m,
                                                              uint32_t M, uint32_t topk_total,
                                                              uint32_t D) {
  const uint32_t d = blockIdx.x * 256u + threadIdx.x;
  const uint32_t t = blockIdx.y;
  if (d >= D || t >= M) return;
  float acc = 0.0f;
  const size_t base = static_cast<size_t>(t) * topk_total * D + d;
  for (uint32_t s = 0u; s < topk_total; ++s) {
    acc += y_dn_slots[base + static_cast<size_t>(s) * D];
  }
  moe_out_m[static_cast<size_t>(t) * D + d] = acc;
}

// =============================================================================
// Launch Wrappers (+ v1 image pointer for the `trellis_smallm_path` sm80 capability probe)
// =============================================================================
const void* trellis_smallm_v1_kernel_ptr() {
  return reinterpret_cast<const void*>(k_trellis_dense_smallm<64u>);
}

cudaError_t launch_trellis_dense_smallm(int rate_n, const float* x_m, const uint32_t* trellis_u32,
                                        const uint16_t* suh_f16, const uint16_t* svh_f16,
                                        float* y_out_m, uint32_t M, uint32_t K, uint32_t N,
                                        cudaStream_t stream) {
  if (!smallm_check::dense_shape_ok(x_m, M, K) ||
      !smallm_check::proj_ok(N, trellis_u32, suh_f16, svh_f16, y_out_m)) {
    return cudaErrorInvalidValue;
  }
  const dim3 grd(N >> 7u, 1u, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
#define SM_DENSE_CASE(R)                                                                 \
  case R:                                                                                \
    k_trellis_dense_smallm<R##u>                                                         \
        <<<grd, blk, 0, stream>>>(x_m, trellis_u32, suh_f16, svh_f16, y_out_m, M, K, N); \
    break;
    TRELLIS_FOR_EACH_STQ_RATE(SM_DENSE_CASE)
#undef SM_DENSE_CASE
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t launch_trellis_batched_dense_smallm(int rate_n, const float* x_m,
                                                const BatchedDenseDesc& desc, uint32_t M,
                                                uint32_t K, cudaStream_t stream) {
  if (!smallm_check::batched_desc_ok(x_m, desc, M, K)) return cudaErrorInvalidValue;
  const dim3 grd(desc.blk_offsets[desc.n_projs], 1u, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
#define SM_BATCH_CASE(R)                                                            \
  case R:                                                                           \
    k_trellis_batched_dense_smallm<R##u><<<grd, blk, 0, stream>>>(x_m, desc, M, K); \
    break;
    TRELLIS_FOR_EACH_STQ_RATE(SM_BATCH_CASE)
#undef SM_BATCH_CASE
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t launch_trellis_moe_smallm(
    const float* xm_f, const int32_t* topk_ids_m, const float* topk_wts_m,
    const int32_t* gate_rates, const int64_t* gate_tr_p, const int64_t* gate_suh_p,
    const int64_t* gate_svh_p, const int32_t* up_rates, const int64_t* up_tr_p,
    const int64_t* up_suh_p, const int64_t* up_svh_p, const int32_t* down_rates,
    const int64_t* down_tr_p, const int64_t* down_suh_p, const int64_t* down_svh_p,
    uint32_t* d_u_count, int32_t* u_eids, uint32_t* u_tok_mask, float* u_tok_wt,
    int32_t* u_tok_slot, float* y_gate_u, float* y_up_u, float* down_x_u, float* y_dn_slots,
    float* moe_out_m, uint32_t M, uint32_t D, uint32_t I, uint32_t ne, uint32_t topk_total,
    uint32_t m_stride, uint32_t max_u, cudaStream_t stream) {
  if (!smallm_check::moe_args_ok(xm_f, topk_ids_m, topk_wts_m, gate_rates, gate_tr_p, gate_suh_p,
                                 gate_svh_p, up_rates, up_tr_p, up_suh_p, up_svh_p, down_rates,
                                 down_tr_p, down_suh_p, down_svh_p, d_u_count, u_eids, u_tok_mask,
                                 u_tok_wt, u_tok_slot, y_gate_u, y_up_u, down_x_u, y_dn_slots,
                                 moe_out_m, M, D, I, ne, topk_total, m_stride, max_u)) {
    return cudaErrorInvalidValue;
  }
  cudaError_t err = launch_trellis_moe_smallm_dedup(topk_ids_m, topk_wts_m, d_u_count, u_eids,
                                                    u_tok_mask, u_tok_wt, u_tok_slot, M, ne,
                                                    topk_total, m_stride, max_u, stream);
  if (err != cudaSuccess) return err;

  k_trellis_moe_smallm_gate_up<<<dim3(I >> 7u, max_u, 2u), dim3(256u), 0, stream>>>(
      xm_f, d_u_count, u_eids, u_tok_mask, gate_rates, gate_tr_p, gate_suh_p, gate_svh_p, up_rates,
      up_tr_p, up_suh_p, up_svh_p, y_gate_u, y_up_u, D, I, m_stride);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  err = launch_trellis_moe_smallm_swiglu(d_u_count, u_tok_mask, y_gate_u, y_up_u, down_x_u, I,
                                         m_stride, max_u, stream);
  if (err != cudaSuccess) return err;

  k_trellis_moe_smallm_down<<<dim3(D >> 7u, max_u, 1u), dim3(256u), 0, stream>>>(
      down_x_u, d_u_count, u_eids, u_tok_mask, u_tok_wt, u_tok_slot, down_rates, down_tr_p,
      down_suh_p, down_svh_p, y_dn_slots, D, I, topk_total, m_stride);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  return launch_trellis_moe_smallm_reduce(y_dn_slots, moe_out_m, M, topk_total, D, stream);
}

// Stage launchers shared verbatim by the opt-in v2 small-M MoE path (`trellis_smallm_mma_v2.cu`).
cudaError_t launch_trellis_moe_smallm_dedup(const int32_t* topk_ids_m, const float* topk_wts_m,
                                            uint32_t* d_u_count, int32_t* u_eids,
                                            uint32_t* u_tok_mask, float* u_tok_wt,
                                            int32_t* u_tok_slot, uint32_t M, uint32_t ne,
                                            uint32_t topk_total, uint32_t m_stride, uint32_t max_u,
                                            cudaStream_t stream) {
  if (!smallm_check::moe_dedup_args_ok(topk_ids_m, topk_wts_m, d_u_count, u_eids, u_tok_mask,
                                       u_tok_wt, u_tok_slot, M, ne, topk_total, m_stride, max_u))
    return cudaErrorInvalidValue;
  k_moe_dedup_smallm<<<dim3(1u), dim3(256u), 0, stream>>>(topk_ids_m, topk_wts_m, d_u_count, u_eids,
                                                          u_tok_mask, u_tok_wt, u_tok_slot, M, ne,
                                                          topk_total, m_stride, max_u);
  return cudaGetLastError();
}

cudaError_t launch_trellis_moe_smallm_swiglu(const uint32_t* d_u_count, const uint32_t* u_tok_mask,
                                             const float* y_gate_u, const float* y_up_u,
                                             float* down_x_u, uint32_t I, uint32_t m_stride,
                                             uint32_t max_u, cudaStream_t stream) {
  k_moe_smallm_swiglu<<<dim3(max_u, m_stride, 1u), dim3(256u), 0, stream>>>(
      d_u_count, u_tok_mask, y_gate_u, y_up_u, down_x_u, I, m_stride);
  return cudaGetLastError();
}

cudaError_t launch_trellis_moe_smallm_reduce(const float* y_dn_slots, float* moe_out_m, uint32_t M,
                                             uint32_t topk_total, uint32_t D, cudaStream_t stream) {
  k_moe_smallm_reduce<<<dim3((D + 255u) / 256u, M, 1u), dim3(256u), 0, stream>>>(
      y_dn_slots, moe_out_m, M, topk_total, D);
  return cudaGetLastError();
}

}  // namespace trellis
