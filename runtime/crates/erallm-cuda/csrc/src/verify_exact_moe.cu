// M=1-exact multi-row ragged MoE for speculative verify (sm_89, 0 spills).
// Deduplicates the experts routed by the M candidate tokens, decodes each expert tile ONCE and applies it to every
// token routed to it. Per (token, slot) the gate/up/SwiGLU/down arithmetic, split-K partition, ordered split-K sums
// and the final slot-ordered sum are verbatim copies of `k_trellis_ragged_moe_gate_up` / `k_trellis_ragged_moe_down`.
// clang-format off
#include "verify_exact_core.cuh"
#include "verify_moe_contract.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
// clang-format on

namespace vx {
namespace {

static_assert(VX_MAX_TOPK_TOTAL == 17u, "16 routed experts + 1 shared expert");

// Single-CTA deterministic dedup in first-appearance order (<= 6 * 17 entries, serial on thread 0).
__global__ __launch_bounds__(256, 1) void k_vx_moe_dedup(
    const int32_t* __restrict__ topk_ids_m, const float* __restrict__ topk_wts_m, uint32_t M,
    uint32_t topk_total, uint32_t num_experts, uint32_t max_u, uint32_t* __restrict__ u_count,
    int32_t* __restrict__ u_eids, uint32_t* __restrict__ u_mask, float* __restrict__ u_wt,
    int32_t* __restrict__ u_slot) {
  __shared__ int32_t s_u_of[512];
  for (uint32_t e = threadIdx.x; e < num_experts && e < 512u; e += blockDim.x) s_u_of[e] = -1;
  __syncthreads();
  if (threadIdx.x != 0u) return;
  uint32_t u = 0u;
  for (uint32_t t = 0u; t < M; ++t) {
    for (uint32_t s = 0u; s < topk_total; ++s) {
      const int32_t eid = topk_ids_m[t * topk_total + s];
      if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) continue;
      int32_t uu = s_u_of[eid];
      if (uu < 0) {
        if (u >= max_u) continue;  // unreachable when max_u >= M * topk_total (launcher contract)
        uu = static_cast<int32_t>(u++);
        s_u_of[eid] = uu;
        u_eids[uu] = eid;
        u_mask[uu] = 0u;
      }
      u_mask[uu] |= (1u << t);
      u_wt[static_cast<size_t>(uu) * VX_MAX_M + t] = topk_wts_m[t * topk_total + s];
      u_slot[static_cast<size_t>(uu) * VX_MAX_M + t] = static_cast<int32_t>(s);
    }
  }
  *u_count = u;
}

__device__ __forceinline__ uint32_t vx_compact_tokens(uint32_t mask, uint32_t M, uint32_t* s_tok) {
  uint32_t cnt = 0u;
  for (uint32_t t = 0u; t < M; ++t) {
    if ((mask >> t) & 1u) s_tok[cnt++] = t;
  }
  return cnt;
}

template <uint32_t MR>
__device__ __forceinline__ void vx_moe_kloop_rate(int32_t rate_n,
                                                  const uint32_t* __restrict__ trellis_u32,
                                                  const float* __restrict__ s_x, uint32_t tk_base,
                                                  uint32_t tk_cnt, uint32_t ot_total, uint32_t ot,
                                                  uint32_t lane, uint32_t m_cnt,
                                                  float (&acc)[MR][4]) {
  const uint32_t prow = (lane & 3u) * 2u;
  switch (rate_n) {
#define VX_MOE_CASE(R)                                                                           \
  case R: {                                                                                      \
    constexpr uint32_t W = R##u >> 1u;                                                           \
    const size_t row_stride_w = static_cast<size_t>(ot_total) * W;                               \
    const uint32_t* wp =                                                                         \
        trellis_u32 + static_cast<size_t>(tk_base) * row_stride_w + static_cast<size_t>(ot) * W; \
    vx_kloop<R##u, MR>(wp, row_stride_w, trellis::make_stq_lane_addr<R##u>(lane), s_x, tk_cnt,   \
                       prow, m_cnt, acc);                                                        \
    break;                                                                                       \
  }
    TRELLIS_FOR_EACH_STQ_RATE(VX_MOE_CASE)
#undef VX_MOE_CASE
    default:
      break;
  }
}

// Grid: (I / 128, max_u, 2 * sk_gu), Block: 256.
template <uint32_t MR>
__global__ __launch_bounds__(256, vx_min_blocks(MR)) void k_vx_moe_gate_up(
    const float* __restrict__ x_m, const uint32_t* __restrict__ u_count,
    const int32_t* __restrict__ u_eids, const uint32_t* __restrict__ u_mask,
    const int32_t* __restrict__ gate_rates, const int64_t* __restrict__ gate_trellis_p,
    const int64_t* __restrict__ gate_suh_p, const int64_t* __restrict__ gate_svh_p,
    const int32_t* __restrict__ up_rates, const int64_t* __restrict__ up_trellis_p,
    const int64_t* __restrict__ up_suh_p, const int64_t* __restrict__ up_svh_p,
    const int64_t* __restrict__ down_suh_p, float* __restrict__ part_gu,
    uint32_t* __restrict__ ctr_gu, float* __restrict__ down_x, uint32_t D, uint32_t I,
    uint32_t sk_gu, uint32_t M) {
  const uint32_t n_blk = blockIdx.x;
  const uint32_t u = blockIdx.y;
  const uint32_t proj = blockIdx.z / sk_gu;
  const uint32_t sk = blockIdx.z - proj * sk_gu;
  if (u >= *u_count) return;
  const uint32_t col0 = n_blk * 128u;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ uint32_t s_tok[VX_MAX_M];
  __shared__ uint32_t s_cnt;
  __shared__ uint32_t s_done;
  __shared__ float s_x[MR * VX_CH_K];
  __shared__ float s_out[MR][128];
  const int32_t eid = u_eids[u];
  if (tid == 0u) s_cnt = vx_compact_tokens(u_mask[u], M, s_tok);
  __syncthreads();
  const uint32_t cnt = s_cnt;

  const int32_t rate_n = (proj == 0u) ? gate_rates[eid] : up_rates[eid];
  const uint32_t* trellis_u32 =
      reinterpret_cast<const uint32_t*>((proj == 0u) ? gate_trellis_p[eid] : up_trellis_p[eid]);
  const uint16_t* suh_f16 =
      reinterpret_cast<const uint16_t*>((proj == 0u) ? gate_suh_p[eid] : up_suh_p[eid]);
  const uint32_t hblk_total = D >> 7u;
  const uint32_t hblk_start = (hblk_total * sk) / sk_gu;
  const uint32_t hblk_end = (hblk_total * (sk + 1u)) / sk_gu;
  const uint32_t ot_total = I >> 4u;
  const uint32_t ot = n_blk * 8u + warp_id;

  float acc[MR][4];
#pragma unroll
  for (uint32_t m = 0u; m < MR; ++m) {
    acc[m][0] = 0.0f;
    acc[m][1] = 0.0f;
    acc[m][2] = 0.0f;
    acc[m][3] = 0.0f;
  }
  for (uint32_t hb0 = hblk_start; hb0 < hblk_end; hb0 += VX_CH_HBLK) {
    const uint32_t hb_cnt = (hb0 + VX_CH_HBLK <= hblk_end) ? VX_CH_HBLK : (hblk_end - hb0);
    for (uint32_t job = warp_id; job < cnt * hb_cnt; job += 8u) {
      const uint32_t j = job / hb_cnt;
      const uint32_t hbi = job - j * hb_cnt;
      vx_h128_block(x_m + static_cast<size_t>(s_tok[j]) * D, suh_f16, (hb0 + hbi) * 128u,
                    s_x + j * VX_CH_K + hbi * 128u, lane);
    }
    __syncthreads();
    vx_moe_kloop_rate<MR>(rate_n, trellis_u32, s_x, hb0 * 8u, hb_cnt * 8u, ot_total, ot, lane, cnt,
                          acc);
    __syncthreads();
  }
#pragma unroll
  for (uint32_t m = 0u; m < MR; ++m) {
    if (m < cnt)
      trellis::warp_reduce_1tile_to_smem(acc[m][0], acc[m][1], acc[m][2], acc[m][3], warp_id, lane,
                                         s_out[m]);
  }
  __syncthreads();

  const size_t s_stride = static_cast<size_t>(VX_MAX_M) * I;  // between consecutive splits
  if (warp_id < cnt) {
    const uint32_t tok = s_tok[warp_id];
    float* dst =
        part_gu + (static_cast<size_t>((u * 2u + proj) * sk_gu + sk) * VX_MAX_M + tok) * I + col0;
    dst[lane] = s_out[warp_id][lane];
    dst[lane + 32u] = s_out[warp_id][lane + 32u];
    dst[lane + 64u] = s_out[warp_id][lane + 64u];
    dst[lane + 96u] = s_out[warp_id][lane + 96u];
    __threadfence();
  }
  __syncthreads();
  const uint32_t ctr_idx = u * (I >> 7u) + n_blk;
  if (tid == 0u) s_done = atomicAdd(ctr_gu + ctr_idx, 1u) + 1u;
  __syncthreads();
  if (s_done != 2u * sk_gu) return;
  __threadfence();
  if (warp_id < cnt) {
    const uint32_t tok = s_tok[warp_id];
    const F32x4 g_sum = vx_ordered_sum(
        part_gu + (static_cast<size_t>((u * 2u + 0u) * sk_gu) * VX_MAX_M + tok) * I + col0,
        s_stride, sk_gu, lane);
    const F32x4 u_sum = vx_ordered_sum(
        part_gu + (static_cast<size_t>((u * 2u + 1u) * sk_gu) * VX_MAX_M + tok) * I + col0,
        s_stride, sk_gu, lane);
    const F32x4 gh = trellis::stq_h128_warp(g_sum, lane);
    const F32x4 uh = trellis::stq_h128_warp(u_sum, lane);
    const uint16_t* g_svh = reinterpret_cast<const uint16_t*>(gate_svh_p[eid]) + col0;
    const uint16_t* u_svh = reinterpret_cast<const uint16_t*>(up_svh_p[eid]) + col0;
    const uint16_t* d_suh = reinterpret_cast<const uint16_t*>(down_suh_p[eid]) + col0;
    const float g0 = gh.x * trellis::ld_f16_ro(g_svh + lane);
    const float g1 = gh.y * trellis::ld_f16_ro(g_svh + lane + 32u);
    const float g2 = gh.z * trellis::ld_f16_ro(g_svh + lane + 64u);
    const float g3 = gh.w * trellis::ld_f16_ro(g_svh + lane + 96u);
    const float u0 = uh.x * trellis::ld_f16_ro(u_svh + lane);
    const float u1 = uh.y * trellis::ld_f16_ro(u_svh + lane + 32u);
    const float u2 = uh.z * trellis::ld_f16_ro(u_svh + lane + 64u);
    const float u3 = uh.w * trellis::ld_f16_ro(u_svh + lane + 96u);
    F32x4 act_s;
    act_s.x = (g0 / (1.0f + expf(-g0))) * u0 * trellis::ld_f16_ro(d_suh + lane);
    act_s.y = (g1 / (1.0f + expf(-g1))) * u1 * trellis::ld_f16_ro(d_suh + lane + 32u);
    act_s.z = (g2 / (1.0f + expf(-g2))) * u2 * trellis::ld_f16_ro(d_suh + lane + 64u);
    act_s.w = (g3 / (1.0f + expf(-g3))) * u3 * trellis::ld_f16_ro(d_suh + lane + 96u);
    const F32x4 xp = trellis::stq_h128_warp(act_s, lane);
    float* ob = down_x + (static_cast<size_t>(u) * VX_MAX_M + tok) * I + col0;
    ob[lane] = xp.x;
    ob[lane + 32u] = xp.y;
    ob[lane + 64u] = xp.z;
    ob[lane + 96u] = xp.w;
  }
  __syncthreads();
  if (tid == 0u) atomicExch(ctr_gu + ctr_idx, 0u);
}

// Grid: (D / 128, max_u, sk_dn), Block: 256.
template <uint32_t MR>
__global__ __launch_bounds__(256, vx_min_blocks(MR)) void k_vx_moe_down(
    const float* __restrict__ down_x, const uint32_t* __restrict__ u_count,
    const int32_t* __restrict__ u_eids, const uint32_t* __restrict__ u_mask,
    const float* __restrict__ u_wt, const int32_t* __restrict__ u_slot,
    const int32_t* __restrict__ down_rates, const int64_t* __restrict__ down_trellis_p,
    const int64_t* __restrict__ down_svh_p, float* __restrict__ part_dn,
    uint32_t* __restrict__ ctr_dn, float* __restrict__ slot_out, uint32_t I, uint32_t D,
    uint32_t topk_total, uint32_t sk_dn, uint32_t M) {
  const uint32_t n_blk = blockIdx.x;
  const uint32_t u = blockIdx.y;
  const uint32_t sk = blockIdx.z;
  if (u >= *u_count) return;
  const uint32_t col0 = n_blk * 128u;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ uint32_t s_tok[VX_MAX_M];
  __shared__ uint32_t s_cnt;
  __shared__ uint32_t s_done;
  __shared__ float s_x[MR * VX_CH_K];
  __shared__ float s_out[MR][128];
  const int32_t eid = u_eids[u];
  if (tid == 0u) s_cnt = vx_compact_tokens(u_mask[u], M, s_tok);
  __syncthreads();
  const uint32_t cnt = s_cnt;

  const int32_t rate_n = down_rates[eid];
  const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(down_trellis_p[eid]);
  const uint32_t hblk_total = I >> 7u;
  const uint32_t hblk_start = (hblk_total * sk) / sk_dn;
  const uint32_t hblk_end = (hblk_total * (sk + 1u)) / sk_dn;
  const uint32_t ot_total = D >> 4u;
  const uint32_t ot = n_blk * 8u + warp_id;

  float acc[MR][4];
#pragma unroll
  for (uint32_t m = 0u; m < MR; ++m) {
    acc[m][0] = 0.0f;
    acc[m][1] = 0.0f;
    acc[m][2] = 0.0f;
    acc[m][3] = 0.0f;
  }
  for (uint32_t hb0 = hblk_start; hb0 < hblk_end; hb0 += VX_CH_HBLK) {
    const uint32_t hb_cnt = (hb0 + VX_CH_HBLK <= hblk_end) ? VX_CH_HBLK : (hblk_end - hb0);
    const uint32_t k_cnt = hb_cnt * 128u;
    for (uint32_t j = 0u; j < cnt; ++j) {
      const float* src = down_x + (static_cast<size_t>(u) * VX_MAX_M + s_tok[j]) * I + hb0 * 128u;
      for (uint32_t ki = tid; ki < k_cnt; ki += 256u) s_x[j * VX_CH_K + ki] = src[ki];
    }
    __syncthreads();
    vx_moe_kloop_rate<MR>(rate_n, trellis_u32, s_x, hb0 * 8u, hb_cnt * 8u, ot_total, ot, lane, cnt,
                          acc);
    __syncthreads();
  }
#pragma unroll
  for (uint32_t m = 0u; m < MR; ++m) {
    if (m < cnt)
      trellis::warp_reduce_1tile_to_smem(acc[m][0], acc[m][1], acc[m][2], acc[m][3], warp_id, lane,
                                         s_out[m]);
  }
  __syncthreads();

  const uint16_t* d_svh = reinterpret_cast<const uint16_t*>(down_svh_p[eid]) + col0;
  if (sk_dn == 1u) {
    if (warp_id < cnt) {
      const uint32_t tok = s_tok[warp_id];
      const F32x4 v = {s_out[warp_id][lane], s_out[warp_id][lane + 32u], s_out[warp_id][lane + 64u],
                       s_out[warp_id][lane + 96u]};
      const F32x4 h = trellis::stq_h128_warp(v, lane);
      const float w = u_wt[static_cast<size_t>(u) * VX_MAX_M + tok];
      const uint32_t slot = static_cast<uint32_t>(u_slot[static_cast<size_t>(u) * VX_MAX_M + tok]);
      float* so = slot_out + (static_cast<size_t>(tok) * topk_total + slot) * D + col0;
      so[lane] = h.x * trellis::ld_f16_ro(d_svh + lane) * w;
      so[lane + 32u] = h.y * trellis::ld_f16_ro(d_svh + lane + 32u) * w;
      so[lane + 64u] = h.z * trellis::ld_f16_ro(d_svh + lane + 64u) * w;
      so[lane + 96u] = h.w * trellis::ld_f16_ro(d_svh + lane + 96u) * w;
    }
    return;
  }
  if (warp_id < cnt) {
    const uint32_t tok = s_tok[warp_id];
    float* dst = part_dn + (static_cast<size_t>(u * sk_dn + sk) * VX_MAX_M + tok) * D + col0;
    dst[lane] = s_out[warp_id][lane];
    dst[lane + 32u] = s_out[warp_id][lane + 32u];
    dst[lane + 64u] = s_out[warp_id][lane + 64u];
    dst[lane + 96u] = s_out[warp_id][lane + 96u];
    __threadfence();
  }
  __syncthreads();
  const uint32_t ctr_idx = u * (D >> 7u) + n_blk;
  if (tid == 0u) s_done = atomicAdd(ctr_dn + ctr_idx, 1u) + 1u;
  __syncthreads();
  if (s_done != sk_dn) return;
  __threadfence();
  if (warp_id < cnt) {
    const uint32_t tok = s_tok[warp_id];
    const F32x4 sum =
        vx_ordered_sum(part_dn + (static_cast<size_t>(u * sk_dn) * VX_MAX_M + tok) * D + col0,
                       static_cast<size_t>(VX_MAX_M) * D, sk_dn, lane);
    const F32x4 h = trellis::stq_h128_warp(sum, lane);
    const float w = u_wt[static_cast<size_t>(u) * VX_MAX_M + tok];
    const uint32_t slot = static_cast<uint32_t>(u_slot[static_cast<size_t>(u) * VX_MAX_M + tok]);
    float* so = slot_out + (static_cast<size_t>(tok) * topk_total + slot) * D + col0;
    so[lane] = h.x * trellis::ld_f16_ro(d_svh + lane) * w;
    so[lane + 32u] = h.y * trellis::ld_f16_ro(d_svh + lane + 32u) * w;
    so[lane + 64u] = h.z * trellis::ld_f16_ro(d_svh + lane + 64u) * w;
    so[lane + 96u] = h.w * trellis::ld_f16_ro(d_svh + lane + 96u) * w;
  }
  __syncthreads();
  if (tid == 0u) atomicExch(ctr_dn + ctr_idx, 0u);
}

// Slot-ordered final sum per token (invalid slots contribute 0.0f exactly like the M = 1 kernel).
// Grid: (D / 128, M), Block: 128.
__global__ __launch_bounds__(128, 8) void k_vx_moe_reduce(const float* __restrict__ slot_out,
                                                          const int32_t* __restrict__ topk_ids_m,
                                                          float* __restrict__ y_m, uint32_t D,
                                                          uint32_t topk_total,
                                                          uint32_t num_experts) {
  const uint32_t col = blockIdx.x * 128u + threadIdx.x;
  const uint32_t t = blockIdx.y;
  float total = 0.0f;
  for (uint32_t sl = 0u; sl < topk_total; ++sl) {
    const int32_t eid = topk_ids_m[t * topk_total + sl];
    const bool valid = (eid >= 0 && static_cast<uint32_t>(eid) < num_experts);
    total += valid ? slot_out[(static_cast<size_t>(t) * topk_total + sl) * D + col] : 0.0f;
  }
  y_m[static_cast<size_t>(t) * D + col] = total;
}

template <uint32_t MR>
cudaError_t launch_moe_mr(const float* x_m, const int32_t* gate_rates,
                          const int64_t* gate_trellis_p, const int64_t* gate_suh_p,
                          const int64_t* gate_svh_p, const int32_t* up_rates,
                          const int64_t* up_trellis_p, const int64_t* up_suh_p,
                          const int64_t* up_svh_p, const int32_t* down_rates,
                          const int64_t* down_trellis_p, const int64_t* down_suh_p,
                          const int64_t* down_svh_p, const VxMoeBufs& b, uint32_t M, uint32_t D,
                          uint32_t I, uint32_t topk_total, uint32_t sk_gu, uint32_t sk_dn,
                          cudaStream_t st) {
  k_vx_moe_gate_up<MR><<<dim3(I >> 7u, b.max_u, 2u * sk_gu), 256u, 0, st>>>(
      x_m, b.u_count, b.u_eids, b.u_mask, gate_rates, gate_trellis_p, gate_suh_p, gate_svh_p,
      up_rates, up_trellis_p, up_suh_p, up_svh_p, down_suh_p, b.part_gu, b.ctr_gu, b.down_x, D, I,
      sk_gu, M);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  k_vx_moe_down<MR><<<dim3(D >> 7u, b.max_u, sk_dn), 256u, 0, st>>>(
      b.down_x, b.u_count, b.u_eids, b.u_mask, b.u_wt, b.u_slot, down_rates, down_trellis_p,
      down_svh_p, b.part_dn, b.ctr_dn, b.slot_out, I, D, topk_total, sk_dn, M);
  return cudaGetLastError();
}

}  // namespace

size_t vx_moe_part_gu_floats(uint32_t max_u, uint32_t I, uint32_t sk_gu) {
  return static_cast<size_t>(max_u) * 2u * sk_gu * VX_MAX_M * I;
}

size_t vx_moe_part_dn_floats(uint32_t max_u, uint32_t D, uint32_t sk_dn) {
  return static_cast<size_t>(max_u) * sk_dn * VX_MAX_M * D;
}

cudaError_t launch_vx_moe(const float* x_m, const int32_t* topk_ids_m, const float* topk_wts_m,
                          const int32_t* gate_rates, const int64_t* gate_trellis_p,
                          const int64_t* gate_suh_p, const int64_t* gate_svh_p,
                          const int32_t* up_rates, const int64_t* up_trellis_p,
                          const int64_t* up_suh_p, const int64_t* up_svh_p,
                          const int32_t* down_rates, const int64_t* down_trellis_p,
                          const int64_t* down_suh_p, const int64_t* down_svh_p, const VxMoeBufs& b,
                          float* y_m, uint32_t M, uint32_t D, uint32_t I, uint32_t num_experts,
                          uint32_t topk_total, uint32_t sk_gu, uint32_t sk_dn,
                          cudaStream_t stream) {
  if (!vx_moe_args_ok(M, VX_MAX_M, D, I, num_experts, topk_total, sk_gu, sk_dn, b.max_u)) {
    return cudaErrorInvalidValue;
  }
  k_vx_moe_dedup<<<1u, 256u, 0, stream>>>(topk_ids_m, topk_wts_m, M, topk_total, num_experts,
                                          b.max_u, b.u_count, b.u_eids, b.u_mask, b.u_wt, b.u_slot);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  if (M <= 1u) {
    err = launch_moe_mr<1u>(x_m, gate_rates, gate_trellis_p, gate_suh_p, gate_svh_p, up_rates,
                            up_trellis_p, up_suh_p, up_svh_p, down_rates, down_trellis_p,
                            down_suh_p, down_svh_p, b, M, D, I, topk_total, sk_gu, sk_dn, stream);
  } else if (M <= 2u) {
    err = launch_moe_mr<2u>(x_m, gate_rates, gate_trellis_p, gate_suh_p, gate_svh_p, up_rates,
                            up_trellis_p, up_suh_p, up_svh_p, down_rates, down_trellis_p,
                            down_suh_p, down_svh_p, b, M, D, I, topk_total, sk_gu, sk_dn, stream);
  } else if (M <= 4u) {
    err = launch_moe_mr<4u>(x_m, gate_rates, gate_trellis_p, gate_suh_p, gate_svh_p, up_rates,
                            up_trellis_p, up_suh_p, up_svh_p, down_rates, down_trellis_p,
                            down_suh_p, down_svh_p, b, M, D, I, topk_total, sk_gu, sk_dn, stream);
  } else {
    err = launch_moe_mr<6u>(x_m, gate_rates, gate_trellis_p, gate_suh_p, gate_svh_p, up_rates,
                            up_trellis_p, up_suh_p, up_svh_p, down_rates, down_trellis_p,
                            down_suh_p, down_svh_p, b, M, D, I, topk_total, sk_gu, sk_dn, stream);
  }
  if (err != cudaSuccess) return err;
  k_vx_moe_reduce<<<dim3(D >> 7u, M), 128u, 0, stream>>>(b.slot_out, topk_ids_m, y_m, D, topk_total,
                                                         num_experts);
  return cudaGetLastError();
}

}  // namespace vx
