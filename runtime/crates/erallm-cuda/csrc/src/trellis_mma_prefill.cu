// Fused STQ-to-Register Tensor Core (mma.m16n8k16) Prefill MoE & Small-T Dense Kernels
// (sm_89, 0 spills, 0 FP16 unpack); the deterministic MoE routing plan is in wave6_moe_plan.cu.
// clang-format off
#include "erallm_internal.h"
#include "trellis_gemv_core.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace trellis {

// 1. The MoE routing plan (counting sort + 64-token tile table) lives in wave6_moe_plan.cu.

// =============================================================================
// 2. Permuted Dual Gate/Up Row-Scaled H128 FP16 Input Prep (0 dynamic smem, 0 host sync)
//    Grid: (64, max_tiles), Block: 256.
// =============================================================================
__global__ __launch_bounds__(256, 4) void k_trellis_moe_prep_h128_in(
    const float* __restrict__ xm_f,            // [T, D]
    const uint32_t* __restrict__ d_num_tiles,  // [1]
    const int32_t* __restrict__ tile_e,        // [max_tiles]
    const uint32_t* __restrict__ tile_start,   // [max_tiles]
    const uint32_t* __restrict__ tile_len,     // [max_tiles]
    const int32_t* __restrict__ perm_tok,      // [total_assign]
    const int64_t* __restrict__ gate_suh_p,    // [NE]
    const int64_t* __restrict__ up_suh_p,      // [NE]
    uint16_t* __restrict__ a_gate_f16,         // [total_assign, D]
    uint16_t* __restrict__ a_up_f16,           // [total_assign, D]
    float* __restrict__ sc_gate,               // [total_assign]
    float* __restrict__ sc_up,                 // [total_assign]
    uint32_t D) {
  const uint32_t tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const uint32_t r = blockIdx.x;
  if (r >= tile_len[tile_id]) return;

  const uint32_t row_idx = tile_start[tile_id] + r;
  const int32_t eid = tile_e[tile_id];
  const int32_t tok = perm_tok[row_idx];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  const uint16_t* g_suh = reinterpret_cast<const uint16_t*>(gate_suh_p[eid]);
  const uint16_t* u_suh = reinterpret_cast<const uint16_t*>(up_suh_p[eid]);
  const float* x_row = xm_f + static_cast<size_t>(tok) * static_cast<size_t>(D);
  const size_t dst_base = static_cast<size_t>(row_idx) * static_cast<size_t>(D);

  __shared__ float s_wg[8];
  __shared__ float s_wu[8];
  __shared__ float s_inv_g;
  __shared__ float s_inv_u;

  float ng2 = 0.0f, nu2 = 0.0f;
  for (uint32_t i = tid; i < D; i += 256u) {
    const float xv = __ldg(x_row + i);
    const float vg = xv * ld_f16_ro(g_suh + i);
    const float vu = xv * ld_f16_ro(u_suh + i);
    ng2 = fmaf(vg, vg, ng2);
    nu2 = fmaf(vu, vu, nu2);
  }
  ng2 = warp_sum_trellis(ng2);
  nu2 = warp_sum_trellis(nu2);
  if (lane == 0u) {
    s_wg[warp_id] = ng2;
    s_wu[warp_id] = nu2;
  }
  __syncthreads();
  if (tid == 0u) {
    const float c_fac = (4.0f * sqrtf(static_cast<float>(D))) / 32768.0f;
    const float tg = s_wg[0] + s_wg[1] + s_wg[2] + s_wg[3] + s_wg[4] + s_wg[5] + s_wg[6] + s_wg[7];
    const float tu = s_wu[0] + s_wu[1] + s_wu[2] + s_wu[3] + s_wu[4] + s_wu[5] + s_wu[6] + s_wu[7];
    const float sg = fmaxf(1e-6f, sqrtf(tg) * c_fac);
    const float su = fmaxf(1e-6f, sqrtf(tu) * c_fac);
    sc_gate[row_idx] = sg;
    sc_up[row_idx] = su;
    s_inv_g = 1.0f / sg;
    s_inv_u = 1.0f / su;
  }
  __syncthreads();

  const float inv_g = s_inv_g;
  const float inv_u = s_inv_u;
  const uint32_t n_blks = D >> 7u;
  for (uint32_t blk = warp_id; blk < n_blks; blk += 8u) {
    const uint32_t col = blk * 128u;
    const float x0 = __ldg(x_row + col + lane);
    const float x1 = __ldg(x_row + col + lane + 32u);
    const float x2 = __ldg(x_row + col + lane + 64u);
    const float x3 = __ldg(x_row + col + lane + 96u);

    const F32x4 vg = {
        x0 * ld_f16_ro(g_suh + col + lane),
        x1 * ld_f16_ro(g_suh + col + lane + 32u),
        x2 * ld_f16_ro(g_suh + col + lane + 64u),
        x3 * ld_f16_ro(g_suh + col + lane + 96u),
    };
    const F32x4 rg = stq_h128_warp(vg, lane);
    a_gate_f16[dst_base + col + lane] = __half_as_ushort(__float2half_rn(rg.x * inv_g));
    a_gate_f16[dst_base + col + lane + 32u] = __half_as_ushort(__float2half_rn(rg.y * inv_g));
    a_gate_f16[dst_base + col + lane + 64u] = __half_as_ushort(__float2half_rn(rg.z * inv_g));
    a_gate_f16[dst_base + col + lane + 96u] = __half_as_ushort(__float2half_rn(rg.w * inv_g));

    const F32x4 vu = {
        x0 * ld_f16_ro(u_suh + col + lane),
        x1 * ld_f16_ro(u_suh + col + lane + 32u),
        x2 * ld_f16_ro(u_suh + col + lane + 64u),
        x3 * ld_f16_ro(u_suh + col + lane + 96u),
    };
    const F32x4 ru = stq_h128_warp(vu, lane);
    a_up_f16[dst_base + col + lane] = __half_as_ushort(__float2half_rn(ru.x * inv_u));
    a_up_f16[dst_base + col + lane + 32u] = __half_as_ushort(__float2half_rn(ru.y * inv_u));
    a_up_f16[dst_base + col + lane + 64u] = __half_as_ushort(__float2half_rn(ru.z * inv_u));
    a_up_f16[dst_base + col + lane + 96u] = __half_as_ushort(__float2half_rn(ru.w * inv_u));
  }
}

// =============================================================================
// 3. Shared Core: 64-Row x 128-Col Fused STQ-MMA Tensor Core K-Loop (sm_89, 0 spills)
//    - 8 warps x 16 cols = 128 output cols (exact H128 block).
//    - Double-buffered smem A [2][64][10] u32 (5 KiB), zero bank conflicts.
//    - Decodes 16x16 STQ tile straight into (w01,w23,w45,w67) half2 MMA B-fragments.
// =============================================================================
template <uint32_t RATE_N>
__device__ __forceinline__ void stq_mma_tile64_kloop(const uint16_t* __restrict__ A_f16,  // [*, K]
                                                     const uint32_t* __restrict__ trellis_u32,
                                                     uint32_t (&s_A)[2][64][10],
                                                     uint32_t tile_start, uint32_t tile_len,
                                                     uint32_t K, uint32_t N, uint32_t n_blk,
                                                     uint32_t tid, uint32_t warp_id, uint32_t lane,
                                                     float (&acc)[4][8]) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t tk_total = K >> 4u;
  const uint32_t ot_total = N >> 4u;
  const size_t row_stride_w = static_cast<size_t>(ot_total) * static_cast<size_t>(W);
  const uint32_t ot = n_blk * 8u + warp_id;
  const uint32_t* wp = trellis_u32 + static_cast<size_t>(ot) * static_cast<size_t>(W);

  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);
  const uint32_t load_r = tid >> 2u;  // 0..63
  const uint32_t load_q = tid & 3u;   // 0..3 -> 4 FP16s = 2 u32s = 8B
  const uint32_t gid = lane >> 2u;    // 0..7
  const uint32_t tg = lane & 3u;      // 0..3

  const uint16_t* a_row_ptr =
      (load_r < tile_len)
          ? (A_f16 + static_cast<size_t>(tile_start + load_r) * static_cast<size_t>(K) +
             load_q * 4u)
          : nullptr;

  auto load_a_stage = [&](uint32_t stage, uint32_t tk) {
    if (a_row_ptr != nullptr) {
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(a_row_ptr + tk * 16u));
      s_A[stage][load_r][load_q * 2u] = v.x;
      s_A[stage][load_r][load_q * 2u + 1u] = v.y;
    } else {
      s_A[stage][load_r][load_q * 2u] = 0u;
      s_A[stage][load_r][load_q * 2u + 1u] = 0u;
    }
  };

#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[m][c] = 0.0f;
  }

  load_a_stage(0u, 0u);
  __syncthreads();

  for (uint32_t tk = 0u; tk < tk_total; ++tk) {
    const uint32_t cur = tk & 1u;
    const uint32_t nxt = cur ^ 1u;
    if (tk + 1u < tk_total) {
      load_a_stage(nxt, tk + 1u);
    }

    uint32_t w01, w23, w45, w67;
    stq_decode_tile_h2<RATE_N>(wp, addr, w01, w23, w45, w67);
    wp += row_stride_w;

#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
      const uint32_t r0 = m * 16u + gid;
      const uint32_t r8 = r0 + 8u;
      const uint32_t a0 = s_A[cur][r0][tg];
      const uint32_t a1 = s_A[cur][r8][tg];
      const uint32_t a2 = s_A[cur][r0][tg + 4u];
      const uint32_t a3 = s_A[cur][r8][tg + 4u];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      mma_m16n8k16_f32_f16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a0, a1, a2, a3, w01, w23,
                           acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
      mma_m16n8k16_f32_f16(acc[m][4], acc[m][5], acc[m][6], acc[m][7], a0, a1, a2, a3, w45, w67,
                           acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
#else
      (void)a0;
      (void)a1;
      (void)a2;
      (void)a3;
      (void)w01;
      (void)w23;
      (void)w45;
      (void)w67;
#endif
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void stq_mma_tile64_dispatch_rate(
    int32_t rate_n, const uint16_t* __restrict__ A_f16, const uint32_t* __restrict__ trellis_u32,
    uint32_t (&s_A)[2][64][10], uint32_t tile_start, uint32_t tile_len, uint32_t K, uint32_t N,
    uint32_t n_blk, uint32_t tid, uint32_t warp_id, uint32_t lane, float (&acc)[4][8]) {
  switch (rate_n) {
    case 32:
      stq_mma_tile64_kloop<32u>(A_f16, trellis_u32, s_A, tile_start, tile_len, K, N, n_blk, tid,
                                warp_id, lane, acc);
      break;
    case 42:
      stq_mma_tile64_kloop<42u>(A_f16, trellis_u32, s_A, tile_start, tile_len, K, N, n_blk, tid,
                                warp_id, lane, acc);
      break;
    case 48:
      stq_mma_tile64_kloop<48u>(A_f16, trellis_u32, s_A, tile_start, tile_len, K, N, n_blk, tid,
                                warp_id, lane, acc);
      break;
    case 52:
      stq_mma_tile64_kloop<52u>(A_f16, trellis_u32, s_A, tile_start, tile_len, K, N, n_blk, tid,
                                warp_id, lane, acc);
      break;
    case 56:
      stq_mma_tile64_kloop<56u>(A_f16, trellis_u32, s_A, tile_start, tile_len, K, N, n_blk, tid,
                                warp_id, lane, acc);
      break;
    case 64:
      stq_mma_tile64_kloop<64u>(A_f16, trellis_u32, s_A, tile_start, tile_len, K, N, n_blk, tid,
                                warp_id, lane, acc);
      break;
    case 72:
      stq_mma_tile64_kloop<72u>(A_f16, trellis_u32, s_A, tile_start, tile_len, K, N, n_blk, tid,
                                warp_id, lane, acc);
      break;
    case 80:
      stq_mma_tile64_kloop<80u>(A_f16, trellis_u32, s_A, tile_start, tile_len, K, N, n_blk, tid,
                                warp_id, lane, acc);
      break;
    case 96:
      stq_mma_tile64_kloop<96u>(A_f16, trellis_u32, s_A, tile_start, tile_len, K, N, n_blk, tid,
                                warp_id, lane, acc);
      break;
    default:
      __trap();
      break;
  }
}

// Store 16-row subtile `m` from MMA C/D registers into `s_out[16][128]`.
__device__ __forceinline__ void stq_mma_store_subtile_to_smem(const float acc_m[8],
                                                              float (&s_out)[16][128],
                                                              uint32_t warp_id, uint32_t lane) {
  const uint32_t gid = lane >> 2u;
  const uint32_t c0 = warp_id * 16u + (lane & 3u) * 2u;
  s_out[gid][c0] = acc_m[0];
  s_out[gid][c0 + 1u] = acc_m[1];
  s_out[gid + 8u][c0] = acc_m[2];
  s_out[gid + 8u][c0 + 1u] = acc_m[3];
  s_out[gid][c0 + 8u] = acc_m[4];
  s_out[gid][c0 + 9u] = acc_m[5];
  s_out[gid + 8u][c0 + 8u] = acc_m[6];
  s_out[gid + 8u][c0 + 9u] = acc_m[7];
}

// Shared H128 + svh + row_scale epilogue for 64-row tile (contiguous or MoE-scattered).
template <bool SCATTER>
__device__ __forceinline__ void stq_mma_tile64_epilogue(
    const float (&acc)[4][8], float (&s_out)[16][128], const uint16_t* __restrict__ svh,
    const float* __restrict__ row_scales, const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ perm_slot, const float* __restrict__ perm_wt,
    float* __restrict__ y_out, uint32_t t_start, uint32_t t_len, uint32_t N, uint32_t topk,
    uint32_t col0, uint32_t warp_id, uint32_t lane) {
  const float sv0 = ld_f16_ro(svh + col0 + lane);
  const float sv1 = ld_f16_ro(svh + col0 + lane + 32u);
  const float sv2 = ld_f16_ro(svh + col0 + lane + 64u);
  const float sv3 = ld_f16_ro(svh + col0 + lane + 96u);

#pragma unroll
  for (uint32_t m = 0u; m < 4u; ++m) {
    const uint32_t r_base = m * 16u;
    if (r_base < t_len) {
      stq_mma_store_subtile_to_smem(acc[m], s_out, warp_id, lane);
      __syncthreads();
#pragma unroll
      for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t lr = warp_id + p * 8u;
        if (r_base + lr < t_len) {
          const uint32_t row_idx = t_start + r_base + lr;
          const float fac = SCATTER ? (row_scales[row_idx] * perm_wt[row_idx] * 4096.0f)
                                    : (row_scales[row_idx] * 4096.0f);
          const F32x4 v = {
              s_out[lr][lane],
              s_out[lr][lane + 32u],
              s_out[lr][lane + 64u],
              s_out[lr][lane + 96u],
          };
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

// =============================================================================
// 4. Fused STQ-MMA MoE Gate+Up Kernel (z=0 gate, z=1 up; in-kernel H128 + svh)
//    Grid: (I / 128, max_tiles, 2), Block: 256 (__launch_bounds__(256, 2)).
// =============================================================================
__global__ __launch_bounds__(256, 2) void k_trellis_moe_mma_gate_up(
    const uint16_t* __restrict__ a_gate_f16, const uint16_t* __restrict__ a_up_f16,
    const float* __restrict__ sc_gate, const float* __restrict__ sc_up,
    const uint32_t* __restrict__ d_num_tiles, const int32_t* __restrict__ tile_e,
    const uint32_t* __restrict__ tile_start, const uint32_t* __restrict__ tile_len,
    const int32_t* __restrict__ gate_rates, const int64_t* __restrict__ gate_trellis_p,
    const int64_t* __restrict__ gate_svh_p, const int32_t* __restrict__ up_rates,
    const int64_t* __restrict__ up_trellis_p, const int64_t* __restrict__ up_svh_p,
    float* __restrict__ y_gate_f32,  // [total_assign, I]
    float* __restrict__ y_up_f32,    // [total_assign, I]
    uint32_t D, uint32_t I) {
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

  __shared__ uint32_t s_A[2][64][10];
  __shared__ float s_out[16][128];
  float acc[4][8];

  stq_mma_tile64_dispatch_rate(rate_n, A_f16, trellis, s_A, t_start, t_len, D, I, n_blk, tid,
                               warp_id, lane, acc);
  stq_mma_tile64_epilogue<false>(acc, s_out, svh, sc_row, nullptr, nullptr, nullptr, y_out, t_start,
                                 t_len, I, 1u, n_blk * 128u, warp_id, lane);
}

// =============================================================================
// 5. Fused MoE Prefill SwiGLU + BF16-Round + Down Row-Scaled H128 FP16 Prep
//    Grid: (64, max_tiles), Block: 128 (4 warps). Reads FP32 post-H128 gate/up.
// =============================================================================
__global__ __launch_bounds__(128, 4) void k_trellis_moe_swiglu_h128_in(
    const float* __restrict__ y_gate_f32,      // [total_assign, I]
    const float* __restrict__ y_up_f32,        // [total_assign, I]
    const uint32_t* __restrict__ d_num_tiles,  // [1]
    const int32_t* __restrict__ tile_e,        // [max_tiles]
    const uint32_t* __restrict__ tile_start,   // [max_tiles]
    const uint32_t* __restrict__ tile_len,     // [max_tiles]
    const int64_t* __restrict__ down_suh_p,    // [NE]
    uint16_t* __restrict__ a_dn_f16,           // [total_assign, I]
    float* __restrict__ sc_dn,                 // [total_assign]
    uint32_t I) {
  const uint32_t tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const uint32_t r = blockIdx.x;
  if (r >= tile_len[tile_id]) return;

  const uint32_t row_idx = tile_start[tile_id] + r;
  const int32_t eid = tile_e[tile_id];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  const uint16_t* d_suh = reinterpret_cast<const uint16_t*>(down_suh_p[eid]);
  const size_t base = static_cast<size_t>(row_idx) * static_cast<size_t>(I);

  __shared__ float s_w[4];
  __shared__ float s_inv_d;

  const uint32_t n_blks = I >> 7u;
  if (n_blks <= 4u) {
    // Fast register-only path for I <= 512 (exact Qwen4-35B geometry: 4 warps = 4 H128 blocks!)
    F32x4 av = {0.0f, 0.0f, 0.0f, 0.0f};
    float n2 = 0.0f;
    if (warp_id < n_blks) {
      // Wave 6D: gate / up rows are read once here and are dead afterwards: evict-first loads (same values).
      const uint32_t col = warp_id * 128u;
      const float g0 = __ldcs(y_gate_f32 + base + col + lane);
      const float g1 = __ldcs(y_gate_f32 + base + col + lane + 32u);
      const float g2 = __ldcs(y_gate_f32 + base + col + lane + 64u);
      const float g3 = __ldcs(y_gate_f32 + base + col + lane + 96u);
      const float u0 = __ldcs(y_up_f32 + base + col + lane);
      const float u1 = __ldcs(y_up_f32 + base + col + lane + 32u);
      const float u2 = __ldcs(y_up_f32 + base + col + lane + 64u);
      const float u3 = __ldcs(y_up_f32 + base + col + lane + 96u);
      av.x = bf16_round_f32_trellis((g0 / (1.0f + expf(-g0))) * u0) * ld_f16_ro(d_suh + col + lane);
      av.y = bf16_round_f32_trellis((g1 / (1.0f + expf(-g1))) * u1) *
             ld_f16_ro(d_suh + col + lane + 32u);
      av.z = bf16_round_f32_trellis((g2 / (1.0f + expf(-g2))) * u2) *
             ld_f16_ro(d_suh + col + lane + 64u);
      av.w = bf16_round_f32_trellis((g3 / (1.0f + expf(-g3))) * u3) *
             ld_f16_ro(d_suh + col + lane + 96u);
      n2 = fmaf(av.x, av.x, fmaf(av.y, av.y, fmaf(av.z, av.z, av.w * av.w)));
    }
    n2 = warp_sum_trellis(n2);
    if (lane == 0u) s_w[warp_id] = n2;
    __syncthreads();
    if (tid == 0u) {
      const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
      const float sd = fmaxf(1e-6f, (sqrtf(tot) * 4.0f * sqrtf(static_cast<float>(I))) / 32768.0f);
      sc_dn[row_idx] = sd;
      s_inv_d = 1.0f / sd;
    }
    __syncthreads();
    if (warp_id < n_blks) {
      const uint32_t col = warp_id * 128u;
      const float inv_d = s_inv_d;
      const F32x4 rh = stq_h128_warp(av, lane);
      a_dn_f16[base + col + lane] = __half_as_ushort(__float2half_rn(rh.x * inv_d));
      a_dn_f16[base + col + lane + 32u] = __half_as_ushort(__float2half_rn(rh.y * inv_d));
      a_dn_f16[base + col + lane + 64u] = __half_as_ushort(__float2half_rn(rh.z * inv_d));
      a_dn_f16[base + col + lane + 96u] = __half_as_ushort(__float2half_rn(rh.w * inv_d));
    }
    return;
  }

  // General path for I > 512 (zero dynamic smem)
  float n2 = 0.0f;
  for (uint32_t i = tid; i < I; i += 128u) {
    const float g = y_gate_f32[base + i];
    const float u = y_up_f32[base + i];
    const float a = bf16_round_f32_trellis((g / (1.0f + expf(-g))) * u) * ld_f16_ro(d_suh + i);
    n2 = fmaf(a, a, n2);
  }
  n2 = warp_sum_trellis(n2);
  if (lane == 0u) s_w[warp_id] = n2;
  __syncthreads();
  if (tid == 0u) {
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float sd = fmaxf(1e-6f, (sqrtf(tot) * 4.0f * sqrtf(static_cast<float>(I))) / 32768.0f);
    sc_dn[row_idx] = sd;
    s_inv_d = 1.0f / sd;
  }
  __syncthreads();

  const float inv_d = s_inv_d;
  for (uint32_t blk = warp_id; blk < n_blks; blk += 4u) {
    const uint32_t col = blk * 128u;
    const float g0 = y_gate_f32[base + col + lane];
    const float g1 = y_gate_f32[base + col + lane + 32u];
    const float g2 = y_gate_f32[base + col + lane + 64u];
    const float g3 = y_gate_f32[base + col + lane + 96u];
    const float u0 = y_up_f32[base + col + lane];
    const float u1 = y_up_f32[base + col + lane + 32u];
    const float u2 = y_up_f32[base + col + lane + 64u];
    const float u3 = y_up_f32[base + col + lane + 96u];
    const F32x4 av = {
        bf16_round_f32_trellis((g0 / (1.0f + expf(-g0))) * u0) * ld_f16_ro(d_suh + col + lane),
        bf16_round_f32_trellis((g1 / (1.0f + expf(-g1))) * u1) *
            ld_f16_ro(d_suh + col + lane + 32u),
        bf16_round_f32_trellis((g2 / (1.0f + expf(-g2))) * u2) *
            ld_f16_ro(d_suh + col + lane + 64u),
        bf16_round_f32_trellis((g3 / (1.0f + expf(-g3))) * u3) *
            ld_f16_ro(d_suh + col + lane + 96u),
    };
    const F32x4 rh = stq_h128_warp(av, lane);
    a_dn_f16[base + col + lane] = __half_as_ushort(__float2half_rn(rh.x * inv_d));
    a_dn_f16[base + col + lane + 32u] = __half_as_ushort(__float2half_rn(rh.y * inv_d));
    a_dn_f16[base + col + lane + 64u] = __half_as_ushort(__float2half_rn(rh.z * inv_d));
    a_dn_f16[base + col + lane + 96u] = __half_as_ushort(__float2half_rn(rh.w * inv_d));
  }
}

// =============================================================================
// 6. Fused STQ-MMA MoE Down + In-Kernel H128 + Weight Mul + Direct Scatter
//    Grid: (D / 128, max_tiles), Block: 256 (__launch_bounds__(256, 2)).
// =============================================================================
__global__ __launch_bounds__(256, 2) void k_trellis_moe_mma_down_scatter(
    const uint16_t* __restrict__ a_dn_f16, const float* __restrict__ sc_dn,
    const uint32_t* __restrict__ d_num_tiles, const int32_t* __restrict__ tile_e,
    const uint32_t* __restrict__ tile_start, const uint32_t* __restrict__ tile_len,
    const int32_t* __restrict__ perm_tok, const int32_t* __restrict__ perm_slot,
    const float* __restrict__ perm_wt, const int32_t* __restrict__ down_rates,
    const int64_t* __restrict__ down_trellis_p, const int64_t* __restrict__ down_svh_p,
    float* __restrict__ y_moe_slots,  // [T, topk, D]
    uint32_t I, uint32_t D, uint32_t topk) {
  const uint32_t tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  const int32_t eid = tile_e[tile_id];
  const uint32_t t_start = tile_start[tile_id];
  const uint32_t t_len = tile_len[tile_id];
  const int32_t rate_n = down_rates[eid];
  const uint32_t* trellis = reinterpret_cast<const uint32_t*>(down_trellis_p[eid]);
  const uint16_t* svh = reinterpret_cast<const uint16_t*>(down_svh_p[eid]);

  __shared__ uint32_t s_A[2][64][10];
  __shared__ float s_out[16][128];
  float acc[4][8];

  stq_mma_tile64_dispatch_rate(rate_n, a_dn_f16, trellis, s_A, t_start, t_len, I, D, n_blk, tid,
                               warp_id, lane, acc);
  stq_mma_tile64_epilogue<true>(acc, s_out, svh, sc_dn, perm_tok, perm_slot, perm_wt, y_moe_slots,
                                t_start, t_len, D, topk, n_blk * 128u, warp_id, lane);
}

// =============================================================================
// 7. Fused STQ-MMA Dense Prefill Kernel (for small/medium T and shared expert, 0 unpack)
//    Grid: (N / 128, (T + 63) / 64), Block: 256 (__launch_bounds__(256, 2)).
// =============================================================================
template <uint32_t RATE_N>
__global__ __launch_bounds__(256, 2) void k_trellis_dense_mma_prefill(
    const uint16_t* __restrict__ x_prep_f16,  // [T, K]
    const float* __restrict__ row_scales,     // [T]
    const uint32_t* __restrict__ trellis_u32,
    const uint16_t* __restrict__ svh_f16,  // [N]
    float* __restrict__ y_out,             // [T, N]
    uint32_t T, uint32_t K, uint32_t N) {
  const uint32_t n_blk = blockIdx.x;
  const uint32_t t_start = blockIdx.y * 64u;
  if (t_start >= T) return;
  const uint32_t t_len = (t_start + 64u <= T) ? 64u : (T - t_start);
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ uint32_t s_A[2][64][10];
  __shared__ float s_out[16][128];
  float acc[4][8];

  stq_mma_tile64_kloop<RATE_N>(x_prep_f16, trellis_u32, s_A, t_start, t_len, K, N, n_blk, tid,
                               warp_id, lane, acc);
  stq_mma_tile64_epilogue<false>(acc, s_out, svh_f16, row_scales, nullptr, nullptr, nullptr, y_out,
                                 t_start, t_len, N, 1u, n_blk * 128u, warp_id, lane);
}

// =============================================================================
// Plain C++17 Launch Wrappers
// =============================================================================
// Exposed for the opt-in v2 path (trellis_mma_prefill_v2.cu) so it reuses these kernels verbatim.
cudaError_t launch_trellis_moe_prep_h128_in(const float* xm_f, const uint32_t* d_num_tiles,
                                            const int32_t* tile_e, const uint32_t* tile_start,
                                            const uint32_t* tile_len, const int32_t* perm_tok,
                                            const int64_t* gate_suh_p, const int64_t* up_suh_p,
                                            uint16_t* a_gate_f16, uint16_t* a_up_f16,
                                            float* sc_gate, float* sc_up, uint32_t max_tiles,
                                            uint32_t D, cudaStream_t stream) {
  k_trellis_moe_prep_h128_in<<<dim3(64u, max_tiles), dim3(256u), 0, stream>>>(
      xm_f, d_num_tiles, tile_e, tile_start, tile_len, perm_tok, gate_suh_p, up_suh_p, a_gate_f16,
      a_up_f16, sc_gate, sc_up, D);
  return cudaGetLastError();
}

cudaError_t launch_trellis_moe_swiglu_h128_in(const float* y_gate_f32, const float* y_up_f32,
                                              const uint32_t* d_num_tiles, const int32_t* tile_e,
                                              const uint32_t* tile_start, const uint32_t* tile_len,
                                              const int64_t* down_suh_p, uint16_t* a_dn_f16,
                                              float* sc_dn, uint32_t max_tiles, uint32_t I,
                                              cudaStream_t stream) {
  k_trellis_moe_swiglu_h128_in<<<dim3(64u, max_tiles), dim3(128u), 0, stream>>>(
      y_gate_f32, y_up_f32, d_num_tiles, tile_e, tile_start, tile_len, down_suh_p, a_dn_f16, sc_dn,
      I);
  return cudaGetLastError();
}

cudaError_t launch_trellis_moe_mma_prefill(
    const float* xm_f, const uint32_t* d_num_tiles, const int32_t* tile_e,
    const uint32_t* tile_start, const uint32_t* tile_len, const int32_t* perm_tok,
    const int32_t* perm_slot, const float* perm_wt, const int32_t* gate_rates,
    const int64_t* gate_trellis_p, const int64_t* gate_suh_p, const int64_t* gate_svh_p,
    const int32_t* up_rates, const int64_t* up_trellis_p, const int64_t* up_suh_p,
    const int64_t* up_svh_p, const int32_t* down_rates, const int64_t* down_trellis_p,
    const int64_t* down_suh_p, const int64_t* down_svh_p, uint16_t* a_gate_f16, uint16_t* a_up_f16,
    float* sc_gate, float* sc_up, float* y_gate_f32, float* y_up_f32, uint16_t* a_dn_f16,
    float* sc_dn, float* y_moe_slots, uint32_t max_tiles, uint32_t D, uint32_t I, uint32_t topk,
    cudaStream_t stream) {
  if (max_tiles == 0u || max_tiles > 65535u || D == 0u || I == 0u || (D & 127u) != 0u ||
      (I & 127u) != 0u || topk == 0u) {
    return cudaErrorInvalidValue;
  }
  cudaError_t err = launch_trellis_moe_prep_h128_in(xm_f, d_num_tiles, tile_e, tile_start, tile_len,
                                                    perm_tok, gate_suh_p, up_suh_p, a_gate_f16,
                                                    a_up_f16, sc_gate, sc_up, max_tiles, D, stream);
  if (err != cudaSuccess) return err;

  k_trellis_moe_mma_gate_up<<<dim3(I >> 7u, max_tiles, 2u), dim3(256u), 0, stream>>>(
      a_gate_f16, a_up_f16, sc_gate, sc_up, d_num_tiles, tile_e, tile_start, tile_len, gate_rates,
      gate_trellis_p, gate_svh_p, up_rates, up_trellis_p, up_svh_p, y_gate_f32, y_up_f32, D, I);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  err = launch_trellis_moe_swiglu_h128_in(y_gate_f32, y_up_f32, d_num_tiles, tile_e, tile_start,
                                          tile_len, down_suh_p, a_dn_f16, sc_dn, max_tiles, I,
                                          stream);
  if (err != cudaSuccess) return err;

  k_trellis_moe_mma_down_scatter<<<dim3(D >> 7u, max_tiles), dim3(256u), 0, stream>>>(
      a_dn_f16, sc_dn, d_num_tiles, tile_e, tile_start, tile_len, perm_tok, perm_slot, perm_wt,
      down_rates, down_trellis_p, down_svh_p, y_moe_slots, I, D, topk);
  return cudaGetLastError();
}

cudaError_t launch_trellis_dense_mma_prefill(int rate_n, const uint16_t* x_prep_f16,
                                             const float* row_scales, const uint32_t* trellis_u32,
                                             const uint16_t* svh_f16, float* y_out, uint32_t T,
                                             uint32_t K, uint32_t N, cudaStream_t stream) {
  if (T == 0u || K == 0u || N == 0u || (K & 127u) != 0u || (N & 127u) != 0u) {
    return cudaErrorInvalidValue;
  }
  const uint32_t n_tiles = (T + 63u) >> 6u;
  if (n_tiles > 65535u) return cudaErrorInvalidValue;
  const dim3 grd(N >> 7u, n_tiles, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
    case 32:
      k_trellis_dense_mma_prefill<32u>
          <<<grd, blk, 0, stream>>>(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N);
      break;
    case 42:
      k_trellis_dense_mma_prefill<42u>
          <<<grd, blk, 0, stream>>>(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N);
      break;
    case 48:
      k_trellis_dense_mma_prefill<48u>
          <<<grd, blk, 0, stream>>>(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N);
      break;
    case 52:
      k_trellis_dense_mma_prefill<52u>
          <<<grd, blk, 0, stream>>>(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N);
      break;
    case 56:
      k_trellis_dense_mma_prefill<56u>
          <<<grd, blk, 0, stream>>>(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N);
      break;
    case 64:
      k_trellis_dense_mma_prefill<64u>
          <<<grd, blk, 0, stream>>>(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N);
      break;
    case 72:
      k_trellis_dense_mma_prefill<72u>
          <<<grd, blk, 0, stream>>>(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N);
      break;
    case 80:
      k_trellis_dense_mma_prefill<80u>
          <<<grd, blk, 0, stream>>>(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N);
      break;
    case 96:
      k_trellis_dense_mma_prefill<96u>
          <<<grd, blk, 0, stream>>>(x_prep_f16, row_scales, trellis_u32, svh_f16, y_out, T, K, N);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

const void* trellis_dense_v1_kernel_ptr() {
  return reinterpret_cast<const void*>(k_trellis_dense_mma_prefill<64u>);
}

}  // namespace trellis
