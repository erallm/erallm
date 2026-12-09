// trellis-w15 Ragged Decode MoE CUDA Kernels v3 (sm_89, 0 spills, 1-pass K=2048 s_xprep,
// hoisted lane offsets, 2-k-tile prefetch, N=64 warp-shuffle neighbor reads).
// clang-format off
#include "erallm_internal.h"
#include "trellis_gemv_core.cuh"
#include "wave5_decode.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace trellis {

template <uint32_t RATE_N, bool CS>
__device__ __forceinline__ void moe_gemv_2tile_kloop(const uint32_t* __restrict__ trellis_u32,
                                                     const float* __restrict__ s_xprep,
                                                     uint32_t tk_base, uint32_t tk_cnt,
                                                     uint32_t ot_total, uint32_t ot, uint32_t lane,
                                                     float& a0, float& a1, float& a2, float& a3) {
  constexpr uint32_t W = RATE_N >> 1u;
  const size_t row_stride_w = static_cast<size_t>(ot_total) * static_cast<size_t>(W);
  const size_t stride2 = row_stride_w * 2u;
  const uint32_t prow = (lane & 3u) * 2u;
  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);
  const uint32_t* wp = trellis_u32 + static_cast<size_t>(tk_base) * row_stride_w +
                       static_cast<size_t>(ot) * static_cast<size_t>(W);
  for (uint32_t tkl = 0u; tkl < tk_cnt; tkl += 2u) {
    const uint32_t sb0 = tkl * 16u + prow;
    const uint32_t sb1 = sb0 + 16u;
    if constexpr (CS) {  // Wave 5B: `ld.global.cs` trellis words, identical arithmetic
      stq_accum_2tile_lane_hoisted_cs<RATE_N>(wp, row_stride_w, addr, s_xprep[sb0],
                                              s_xprep[sb0 + 1u], s_xprep[sb0 + 8u],
                                              s_xprep[sb0 + 9u], s_xprep[sb1], s_xprep[sb1 + 1u],
                                              s_xprep[sb1 + 8u], s_xprep[sb1 + 9u], a0, a1, a2, a3);
    } else {
      stq_accum_2tile_lane_hoisted<RATE_N>(wp, row_stride_w, addr, s_xprep[sb0], s_xprep[sb0 + 1u],
                                           s_xprep[sb0 + 8u], s_xprep[sb0 + 9u], s_xprep[sb1],
                                           s_xprep[sb1 + 1u], s_xprep[sb1 + 8u], s_xprep[sb1 + 9u],
                                           a0, a1, a2, a3);
    }
    wp += stride2;
  }
}

template <bool CS>
__device__ __forceinline__ void moe_gemv_dispatch_rate(
    int32_t rate_n, const uint32_t* __restrict__ trellis_u32, const float* __restrict__ s_xprep,
    uint32_t tk_base, uint32_t tk_cnt, uint32_t ot_total, uint32_t ot, uint32_t lane, float& a0,
    float& a1, float& a2, float& a3) {
  switch (rate_n) {
    case 32:
      moe_gemv_2tile_kloop<32u, CS>(trellis_u32, s_xprep, tk_base, tk_cnt, ot_total, ot, lane, a0,
                                    a1, a2, a3);
      break;
    case 42:
      moe_gemv_2tile_kloop<42u, CS>(trellis_u32, s_xprep, tk_base, tk_cnt, ot_total, ot, lane, a0,
                                    a1, a2, a3);
      break;
    case 48:
      moe_gemv_2tile_kloop<48u, CS>(trellis_u32, s_xprep, tk_base, tk_cnt, ot_total, ot, lane, a0,
                                    a1, a2, a3);
      break;
    case 52:
      moe_gemv_2tile_kloop<52u, CS>(trellis_u32, s_xprep, tk_base, tk_cnt, ot_total, ot, lane, a0,
                                    a1, a2, a3);
      break;
    case 56:
      moe_gemv_2tile_kloop<56u, CS>(trellis_u32, s_xprep, tk_base, tk_cnt, ot_total, ot, lane, a0,
                                    a1, a2, a3);
      break;
    case 64:
      moe_gemv_2tile_kloop<64u, CS>(trellis_u32, s_xprep, tk_base, tk_cnt, ot_total, ot, lane, a0,
                                    a1, a2, a3);
      break;
    case 72:
      moe_gemv_2tile_kloop<72u, CS>(trellis_u32, s_xprep, tk_base, tk_cnt, ot_total, ot, lane, a0,
                                    a1, a2, a3);
      break;
    case 80:
      moe_gemv_2tile_kloop<80u, CS>(trellis_u32, s_xprep, tk_base, tk_cnt, ot_total, ot, lane, a0,
                                    a1, a2, a3);
      break;
    case 96:
      moe_gemv_2tile_kloop<96u, CS>(trellis_u32, s_xprep, tk_base, tk_cnt, ot_total, ot, lane, a0,
                                    a1, a2, a3);
      break;
    default:
      __trap();
      break;
  }
}

// Kernel A: Ragged MoE gate_proj + up_proj + fused last-block SwiGLU + down_suh*H128_pre.
// Grid: (I / 128, topk, 2 * split_k_gu), Block: 256 threads.
template <bool CS>
__global__ __launch_bounds__(256, 4) void k_trellis_ragged_moe_gate_up(
    const float* __restrict__ x,                 // [D]
    const int32_t* __restrict__ topk_ids,        // [topk]
    const int32_t* __restrict__ gate_rates,      // [NE]
    const int64_t* __restrict__ gate_trellis_p,  // [NE]
    const int64_t* __restrict__ gate_suh_p,      // [NE]
    const int64_t* __restrict__ gate_svh_p,      // [NE]
    const int32_t* __restrict__ up_rates,        // [NE]
    const int64_t* __restrict__ up_trellis_p,    // [NE]
    const int64_t* __restrict__ up_suh_p,        // [NE]
    const int64_t* __restrict__ up_svh_p,        // [NE]
    const int64_t* __restrict__ down_suh_p,      // [NE]
    float* __restrict__ partials_gu,             // [topk, 2, split_k_gu, I]
    uint32_t* __restrict__ counters_gu,  // [topk * (I / 128)], zero-initialized, self-resetting
    float* __restrict__ down_x_prep,     // [topk, I]
    uint32_t D, uint32_t I, uint32_t num_experts, uint32_t topk, uint32_t split_k_gu) {
  const uint32_t n_blk = blockIdx.x;
  const uint32_t slot = blockIdx.y;
  const uint32_t z = blockIdx.z;
  const uint32_t proj = z / split_k_gu;  // 0=gate, 1=up
  const uint32_t sk = z - proj * split_k_gu;
  const uint32_t n_blks_i = I >> 7u;
  const uint32_t col0 = n_blk * 128u;
  if (col0 >= I || slot >= topk || proj >= 2u) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const size_t out_base =
      (static_cast<size_t>((slot * 2u + proj) * split_k_gu + sk) * static_cast<size_t>(I)) + col0;
  const uint32_t ctr_idx = slot * n_blks_i + n_blk;

  const int32_t eid = topk_ids[slot];
  const bool valid_eid = (eid >= 0 && static_cast<uint32_t>(eid) < num_experts);

  __shared__ float s_xprep[CHUNK_K];
  __shared__ float s_out[128];

  if (valid_eid) {
    const int32_t rate_n = (proj == 0u) ? gate_rates[eid] : up_rates[eid];
    const uint32_t* trellis_u32 =
        reinterpret_cast<const uint32_t*>((proj == 0u) ? gate_trellis_p[eid] : up_trellis_p[eid]);
    const uint16_t* suh_f16 =
        reinterpret_cast<const uint16_t*>((proj == 0u) ? gate_suh_p[eid] : up_suh_p[eid]);

    const uint32_t hblk_total = D >> 7u;
    const uint32_t hblk_start = (hblk_total * sk) / split_k_gu;
    const uint32_t hblk_end = (hblk_total * (sk + 1u)) / split_k_gu;

    const uint32_t ot_total = I >> 4u;
    const uint32_t ot = n_blk * 8u + warp_id;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t hb0 = hblk_start; hb0 < hblk_end; hb0 += CHUNK_HBLK) {
      const uint32_t hb_cnt = (hb0 + CHUNK_HBLK <= hblk_end) ? CHUNK_HBLK : (hblk_end - hb0);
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
      __syncthreads();

      moe_gemv_dispatch_rate<CS>(rate_n, trellis_u32, s_xprep, hb0 * 8u, hb_cnt * 8u, ot_total, ot,
                                 lane, a0, a1, a2, a3);
      if (hb0 + CHUNK_HBLK < hblk_end) __syncthreads();
    }
    warp_reduce_1tile_to_smem(a0, a1, a2, a3, warp_id, lane, s_out);
    __syncthreads();
  }

  if (warp_id == 0u) {
    if (valid_eid) {
      partials_gu[out_base + lane] = s_out[lane];
      partials_gu[out_base + lane + 32u] = s_out[lane + 32u];
      partials_gu[out_base + lane + 64u] = s_out[lane + 64u];
      partials_gu[out_base + lane + 96u] = s_out[lane + 96u];
    } else {
      partials_gu[out_base + lane] = 0.0f;
      partials_gu[out_base + lane + 32u] = 0.0f;
      partials_gu[out_base + lane + 64u] = 0.0f;
      partials_gu[out_base + lane + 96u] = 0.0f;
    }
    __threadfence();
    __syncwarp();
    uint32_t done = 0u;
    if (lane == 0u) done = atomicAdd(counters_gu + ctr_idx, 1u) + 1u;
    done = __shfl_sync(0xFFFFFFFFu, done, 0);
    if (done == 2u * split_k_gu) {
      __threadfence();
      const size_t ob = static_cast<size_t>(slot) * static_cast<size_t>(I) + col0;
      if (!valid_eid) {
        down_x_prep[ob + lane] = 0.0f;
        down_x_prep[ob + lane + 32u] = 0.0f;
        down_x_prep[ob + lane + 64u] = 0.0f;
        down_x_prep[ob + lane + 96u] = 0.0f;
      } else {
        F32x4 g_sum = {0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 u_sum = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t s = 0u; s < split_k_gu; ++s) {
          const size_t gb =
              static_cast<size_t>((slot * 2u + 0u) * split_k_gu + s) * static_cast<size_t>(I) +
              col0;
          const size_t ub =
              static_cast<size_t>((slot * 2u + 1u) * split_k_gu + s) * static_cast<size_t>(I) +
              col0;
          g_sum.x += __ldcg(partials_gu + gb + lane);
          g_sum.y += __ldcg(partials_gu + gb + lane + 32u);
          g_sum.z += __ldcg(partials_gu + gb + lane + 64u);
          g_sum.w += __ldcg(partials_gu + gb + lane + 96u);
          u_sum.x += __ldcg(partials_gu + ub + lane);
          u_sum.y += __ldcg(partials_gu + ub + lane + 32u);
          u_sum.z += __ldcg(partials_gu + ub + lane + 64u);
          u_sum.w += __ldcg(partials_gu + ub + lane + 96u);
        }
        const F32x4 gh = stq_h128_warp(g_sum, lane);
        const F32x4 uh = stq_h128_warp(u_sum, lane);
        const uint16_t* g_svh = reinterpret_cast<const uint16_t*>(gate_svh_p[eid]) + col0;
        const uint16_t* u_svh = reinterpret_cast<const uint16_t*>(up_svh_p[eid]) + col0;
        const uint16_t* d_suh = reinterpret_cast<const uint16_t*>(down_suh_p[eid]) + col0;

        const float g0 = gh.x * ld_f16_ro(g_svh + lane);
        const float g1 = gh.y * ld_f16_ro(g_svh + lane + 32u);
        const float g2 = gh.z * ld_f16_ro(g_svh + lane + 64u);
        const float g3 = gh.w * ld_f16_ro(g_svh + lane + 96u);

        const float u0 = uh.x * ld_f16_ro(u_svh + lane);
        const float u1 = uh.y * ld_f16_ro(u_svh + lane + 32u);
        const float u2 = uh.z * ld_f16_ro(u_svh + lane + 64u);
        const float u3 = uh.w * ld_f16_ro(u_svh + lane + 96u);

        F32x4 act_s;
        act_s.x = (g0 / (1.0f + expf(-g0))) * u0 * ld_f16_ro(d_suh + lane);
        act_s.y = (g1 / (1.0f + expf(-g1))) * u1 * ld_f16_ro(d_suh + lane + 32u);
        act_s.z = (g2 / (1.0f + expf(-g2))) * u2 * ld_f16_ro(d_suh + lane + 64u);
        act_s.w = (g3 / (1.0f + expf(-g3))) * u3 * ld_f16_ro(d_suh + lane + 96u);

        const F32x4 xp = stq_h128_warp(act_s, lane);
        down_x_prep[ob + lane] = xp.x;
        down_x_prep[ob + lane + 32u] = xp.y;
        down_x_prep[ob + lane + 64u] = xp.z;
        down_x_prep[ob + lane + 96u] = xp.w;
      }
      __syncwarp();
      if (lane == 0u) atomicExch(counters_gu + ctr_idx, 0u);
    }
  }
}

// Kernel B: Ragged MoE down_proj + 2-level self-resetting parallel H128 epilogue across topk.
// Grid: (D / 128, topk, split_k_dn), Block: 256 threads.
template <bool CS>
__global__ __launch_bounds__(256, 4) void k_trellis_ragged_moe_down(
    const float* __restrict__ down_x_prep,       // [topk, I]
    const int32_t* __restrict__ topk_ids,        // [topk]
    const float* __restrict__ topk_weights,      // [topk]
    const int32_t* __restrict__ down_rates,      // [NE]
    const int64_t* __restrict__ down_trellis_p,  // [NE]
    const int64_t* __restrict__ down_svh_p,      // [NE]
    float* __restrict__ partials_dn,             // [topk * (split_k_dn + 1) * D]
    uint32_t* __restrict__ counters_dn,  // [(topk + 1) * (D / 128)], zero-initialized, self-resetting
    float* __restrict__ y_out,           // [D]
    uint32_t I, uint32_t D, uint32_t num_experts, uint32_t topk, uint32_t split_k_dn) {
  const uint32_t n_blk = blockIdx.x;
  const uint32_t slot = blockIdx.y;
  const uint32_t sk = blockIdx.z;
  const uint32_t n_blks_d = D >> 7u;
  const uint32_t col0 = n_blk * 128u;
  if (col0 >= D || slot >= topk || sk >= split_k_dn) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const size_t out_base =
      static_cast<size_t>(slot * split_k_dn + sk) * static_cast<size_t>(D) + col0;

  const int32_t eid = topk_ids[slot];
  const bool valid_eid = (eid >= 0 && static_cast<uint32_t>(eid) < num_experts);

  __shared__ float s_xprep[CHUNK_K];
  __shared__ float s_out[128];

  if (valid_eid) {
    const int32_t rate_n = down_rates[eid];
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(down_trellis_p[eid]);
    const float* x_slot = down_x_prep + static_cast<size_t>(slot) * static_cast<size_t>(I);

    const uint32_t hblk_total = I >> 7u;
    const uint32_t hblk_start = (hblk_total * sk) / split_k_dn;
    const uint32_t hblk_end = (hblk_total * (sk + 1u)) / split_k_dn;

    const uint32_t ot_total = D >> 4u;
    const uint32_t ot = n_blk * 8u + warp_id;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t hb0 = hblk_start; hb0 < hblk_end; hb0 += CHUNK_HBLK) {
      const uint32_t hb_cnt = (hb0 + CHUNK_HBLK <= hblk_end) ? CHUNK_HBLK : (hblk_end - hb0);
      const uint32_t k_cnt = hb_cnt * 128u;
      const uint32_t k_base = hb0 * 128u;
      for (uint32_t ki = tid; ki < k_cnt; ki += 256u) {
        s_xprep[ki] = x_slot[k_base + ki];
      }
      __syncthreads();

      moe_gemv_dispatch_rate<CS>(rate_n, trellis_u32, s_xprep, hb0 * 8u, hb_cnt * 8u, ot_total, ot,
                                 lane, a0, a1, a2, a3);
      if (hb0 + CHUNK_HBLK < hblk_end) __syncthreads();
    }
    warp_reduce_1tile_to_smem(a0, a1, a2, a3, warp_id, lane, s_out);
    __syncthreads();
  }

  if (warp_id == 0u) {
    float* slot_out = partials_dn + static_cast<size_t>(topk * split_k_dn) * static_cast<size_t>(D);
    uint32_t* ctrs_slot = counters_dn;
    uint32_t* ctrs_final = counters_dn + static_cast<size_t>(topk) * static_cast<size_t>(n_blks_d);
    const size_t sl_base = static_cast<size_t>(slot) * static_cast<size_t>(D) + col0;

    bool slot_done = false;
    if (split_k_dn == 1u) {
      if (!valid_eid) {
        slot_out[sl_base + lane] = 0.0f;
        slot_out[sl_base + lane + 32u] = 0.0f;
        slot_out[sl_base + lane + 64u] = 0.0f;
        slot_out[sl_base + lane + 96u] = 0.0f;
      } else {
        const F32x4 v = {s_out[lane], s_out[lane + 32u], s_out[lane + 64u], s_out[lane + 96u]};
        const F32x4 h = stq_h128_warp(v, lane);
        const uint16_t* d_svh = reinterpret_cast<const uint16_t*>(down_svh_p[eid]) + col0;
        const float w = topk_weights[slot];
        slot_out[sl_base + lane] = h.x * ld_f16_ro(d_svh + lane) * w;
        slot_out[sl_base + lane + 32u] = h.y * ld_f16_ro(d_svh + lane + 32u) * w;
        slot_out[sl_base + lane + 64u] = h.z * ld_f16_ro(d_svh + lane + 64u) * w;
        slot_out[sl_base + lane + 96u] = h.w * ld_f16_ro(d_svh + lane + 96u) * w;
      }
      slot_done = true;
    } else {
      if (valid_eid) {
        partials_dn[out_base + lane] = s_out[lane];
        partials_dn[out_base + lane + 32u] = s_out[lane + 32u];
        partials_dn[out_base + lane + 64u] = s_out[lane + 64u];
        partials_dn[out_base + lane + 96u] = s_out[lane + 96u];
      } else {
        partials_dn[out_base + lane] = 0.0f;
        partials_dn[out_base + lane + 32u] = 0.0f;
        partials_dn[out_base + lane + 64u] = 0.0f;
        partials_dn[out_base + lane + 96u] = 0.0f;
      }
      __threadfence();
      __syncwarp();
      const uint32_t s_ctr_idx = slot * n_blks_d + n_blk;
      uint32_t d1 = 0u;
      if (lane == 0u) d1 = atomicAdd(ctrs_slot + s_ctr_idx, 1u) + 1u;
      d1 = __shfl_sync(0xFFFFFFFFu, d1, 0);
      if (d1 == split_k_dn) {
        __threadfence();
        if (!valid_eid) {
          slot_out[sl_base + lane] = 0.0f;
          slot_out[sl_base + lane + 32u] = 0.0f;
          slot_out[sl_base + lane + 64u] = 0.0f;
          slot_out[sl_base + lane + 96u] = 0.0f;
        } else {
          F32x4 sum = {0.0f, 0.0f, 0.0f, 0.0f};
          for (uint32_t s = 0u; s < split_k_dn; ++s) {
            const size_t base =
                static_cast<size_t>(slot * split_k_dn + s) * static_cast<size_t>(D) + col0;
            sum.x += __ldcg(partials_dn + base + lane);
            sum.y += __ldcg(partials_dn + base + lane + 32u);
            sum.z += __ldcg(partials_dn + base + lane + 64u);
            sum.w += __ldcg(partials_dn + base + lane + 96u);
          }
          const F32x4 h = stq_h128_warp(sum, lane);
          const uint16_t* d_svh = reinterpret_cast<const uint16_t*>(down_svh_p[eid]) + col0;
          const float w = topk_weights[slot];
          slot_out[sl_base + lane] = h.x * ld_f16_ro(d_svh + lane) * w;
          slot_out[sl_base + lane + 32u] = h.y * ld_f16_ro(d_svh + lane + 32u) * w;
          slot_out[sl_base + lane + 64u] = h.z * ld_f16_ro(d_svh + lane + 64u) * w;
          slot_out[sl_base + lane + 96u] = h.w * ld_f16_ro(d_svh + lane + 96u) * w;
        }
        __syncwarp();
        if (lane == 0u) atomicExch(ctrs_slot + s_ctr_idx, 0u);
        slot_done = true;
      }
    }

    if (slot_done) {
      __threadfence();
      __syncwarp();
      uint32_t d2 = 0u;
      if (lane == 0u) d2 = atomicAdd(ctrs_final + n_blk, 1u) + 1u;
      d2 = __shfl_sync(0xFFFFFFFFu, d2, 0);
      if (d2 == topk) {
        __threadfence();
        F32x4 total = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t sl = 0u; sl < topk; ++sl) {
          const size_t sb = static_cast<size_t>(sl) * static_cast<size_t>(D) + col0;
          total.x += __ldcg(slot_out + sb + lane);
          total.y += __ldcg(slot_out + sb + lane + 32u);
          total.z += __ldcg(slot_out + sb + lane + 64u);
          total.w += __ldcg(slot_out + sb + lane + 96u);
        }
        y_out[col0 + lane] = total.x;
        y_out[col0 + lane + 32u] = total.y;
        y_out[col0 + lane + 64u] = total.z;
        y_out[col0 + lane + 96u] = total.w;
        __syncwarp();
        if (lane == 0u) atomicExch(ctrs_final + n_blk, 0u);
      }
    }
  }
}

namespace {
#define TRELLIS_MOE_PARAMS                                                                       \
  const float *x, const int32_t *topk_ids, const float *topk_weights, const int32_t *gate_rates, \
      const int64_t *gate_trellis_p, const int64_t *gate_suh_p, const int64_t *gate_svh_p,       \
      const int32_t *up_rates, const int64_t *up_trellis_p, const int64_t *up_suh_p,             \
      const int64_t *up_svh_p, const int32_t *down_rates, const int64_t *down_trellis_p,         \
      const int64_t *down_suh_p, const int64_t *down_svh_p, float *partials_gu,                  \
      uint32_t *counters_gu, float *down_x_prep, float *partials_dn, uint32_t *counters_dn,      \
      float *y_out, uint32_t D, uint32_t I, uint32_t num_experts, uint32_t topk,                 \
      uint32_t split_k_gu, uint32_t split_k_dn, cudaStream_t stream
#define TRELLIS_MOE_ARGS                                                                         \
  x, topk_ids, topk_weights, gate_rates, gate_trellis_p, gate_suh_p, gate_svh_p, up_rates,       \
      up_trellis_p, up_suh_p, up_svh_p, down_rates, down_trellis_p, down_suh_p, down_svh_p,      \
      partials_gu, counters_gu, down_x_prep, partials_dn, counters_dn, y_out, D, I, num_experts, \
      topk, split_k_gu, split_k_dn, stream

bool ragged_moe_shape_ok(uint32_t D, uint32_t I, uint32_t num_experts, uint32_t topk,
                         uint32_t split_k_gu, uint32_t split_k_dn) {
  return !(D == 0u || I == 0u || (D & 127u) != 0u || (I & 127u) != 0u || topk == 0u ||
           topk > 65535u || num_experts == 0u || split_k_gu == 0u || split_k_gu > (D >> 7u) ||
           2u * split_k_gu > 65535u || split_k_dn == 0u || split_k_dn > (I >> 7u) ||
           split_k_dn > 65535u);
}

template <bool CS>
cudaError_t launch_ragged_moe_t(TRELLIS_MOE_PARAMS) {
  k_trellis_ragged_moe_gate_up<CS><<<dim3(I >> 7u, topk, 2u * split_k_gu), dim3(256u), 0, stream>>>(
      x, topk_ids, gate_rates, gate_trellis_p, gate_suh_p, gate_svh_p, up_rates, up_trellis_p,
      up_suh_p, up_svh_p, down_suh_p, partials_gu, counters_gu, down_x_prep, D, I, num_experts,
      topk, split_k_gu);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  k_trellis_ragged_moe_down<CS><<<dim3(D >> 7u, topk, split_k_dn), dim3(256u), 0, stream>>>(
      down_x_prep, topk_ids, topk_weights, down_rates, down_trellis_p, down_svh_p, partials_dn,
      counters_dn, y_out, I, D, num_experts, topk, split_k_dn);
  return cudaGetLastError();
}
}  // namespace

cudaError_t launch_trellis_ragged_moe(TRELLIS_MOE_PARAMS) {
  if (!ragged_moe_shape_ok(D, I, num_experts, topk, split_k_gu, split_k_dn))
    return cudaErrorInvalidValue;
  return launch_ragged_moe_t<false>(TRELLIS_MOE_ARGS);
}

}  // namespace trellis

namespace w5 {
void moe_w5_kernel_ptrs(const void* out[2]) {
  out[0] = reinterpret_cast<const void*>(trellis::k_trellis_ragged_moe_gate_up<true>);
  out[1] = reinterpret_cast<const void*>(trellis::k_trellis_ragged_moe_down<true>);
}

// Wave 5B MoE ragged decode GEMV: same kernels with `ld.global.cs` trellis words (no cp.async: the
// 9-way per-expert rate switch would spill). Requires SM80+ (fail fast, never a silent baseline run).
cudaError_t launch_trellis_ragged_moe_w5(TRELLIS_MOE_PARAMS) {
  if (!ragged_moe_w5_shape_ok(D, I, num_experts, topk, split_k_gu, split_k_dn) ||
      !ptr_aligned(x, 4u) || !ptr_aligned(topk_ids, 4u) || !ptr_aligned(topk_weights, 4u) ||
      !ptr_aligned(gate_rates, 4u) || !ptr_aligned(up_rates, 4u) || !ptr_aligned(down_rates, 4u) ||
      !ptr_aligned(gate_trellis_p, 8u) || !ptr_aligned(gate_suh_p, 8u) ||
      !ptr_aligned(gate_svh_p, 8u) || !ptr_aligned(up_trellis_p, 8u) ||
      !ptr_aligned(up_suh_p, 8u) || !ptr_aligned(up_svh_p, 8u) ||
      !ptr_aligned(down_trellis_p, 8u) || !ptr_aligned(down_suh_p, 8u) ||
      !ptr_aligned(down_svh_p, 8u) || !ptr_aligned(partials_gu, 4u) ||
      !ptr_aligned(counters_gu, 4u) || !ptr_aligned(down_x_prep, 4u) ||
      !ptr_aligned(partials_dn, 4u) || !ptr_aligned(counters_dn, 4u) || !ptr_aligned(y_out, 4u)) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t cap = require_l2_stream("ragged MoE GEMV");
  if (cap != cudaSuccess) return cap;
  return trellis::launch_ragged_moe_t<true>(TRELLIS_MOE_ARGS);
}

cudaError_t ragged_moe_sel(bool on, TRELLIS_MOE_PARAMS) {
  if (on) return launch_trellis_ragged_moe_w5(TRELLIS_MOE_ARGS);
  return trellis::launch_trellis_ragged_moe(TRELLIS_MOE_ARGS);
}
#undef TRELLIS_MOE_ARGS
#undef TRELLIS_MOE_PARAMS
}  // namespace w5
