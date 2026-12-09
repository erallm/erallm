// trellis-w15 Tile Unpack & Batch H128 Prefill Transform CUDA Kernels (sm_89, 0 spills).
// clang-format off
#include "erallm_internal.h"
#include "trellis_gemv_core.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace trellis {

// =============================================================================
// 1b. Prefill helpers: exact 0-ULP STQ tile unpack -> FP16 V[K, N] + fused batch H128
// =============================================================================
template <uint32_t RATE_N>
__global__ __launch_bounds__(256, 4) void k_trellis_unpack_f16(
    const uint32_t* __restrict__ trellis_u32,
    uint16_t* __restrict__ v_out_f16,  // [K, N] row-major IEEE FP16 (exact codebook values)
    uint32_t K, uint32_t N) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tile_idx = blockIdx.x * 8u + warp_id;
  const uint32_t tk_total = K >> 4u;
  const uint32_t tn_total = N >> 4u;
  if (tile_idx >= tk_total * tn_total) return;

  const uint32_t tk = tile_idx / tn_total;
  const uint32_t tn = tile_idx - tk * tn_total;
  const uint32_t* wp = trellis_u32 + static_cast<size_t>(tile_idx) * static_cast<size_t>(W);
  const U32Pair bits = stq_lane_read<RATE_N>(wp, lane);

  const F32x2 w01 = stq_decode2_unscaled_f32<RATE_N>(stq_word_at<stq_lane_sh(RATE_N, 0u)>(bits),
                                                     stq_word_at<stq_lane_sh(RATE_N, 1u)>(bits));
  const F32x2 w23 = stq_decode2_unscaled_f32<RATE_N>(stq_word_at<stq_lane_sh(RATE_N, 2u)>(bits),
                                                     stq_word_at<stq_lane_sh(RATE_N, 3u)>(bits));
  const F32x2 w45 = stq_decode2_unscaled_f32<RATE_N>(stq_word_at<stq_lane_sh(RATE_N, 4u)>(bits),
                                                     stq_word_at<stq_lane_sh(RATE_N, 5u)>(bits));
  const F32x2 w67 = stq_decode2_unscaled_f32<RATE_N>(stq_word_at<stq_lane_sh(RATE_N, 6u)>(bits),
                                                     stq_word_at<stq_lane_sh(RATE_N, 7u)>(bits));

  const uint32_t r0 = tk * 16u + (lane & 3u) * 2u;
  const uint32_t c0 = tn * 16u + (lane >> 2u);
  const size_t stride = static_cast<size_t>(N);

  v_out_f16[static_cast<size_t>(r0) * stride + c0] =
      __half_as_ushort(__float2half_rn(w01.x * 4096.0f));
  v_out_f16[static_cast<size_t>(r0 + 1u) * stride + c0] =
      __half_as_ushort(__float2half_rn(w01.y * 4096.0f));
  v_out_f16[static_cast<size_t>(r0 + 8u) * stride + c0] =
      __half_as_ushort(__float2half_rn(w23.x * 4096.0f));
  v_out_f16[static_cast<size_t>(r0 + 9u) * stride + c0] =
      __half_as_ushort(__float2half_rn(w23.y * 4096.0f));
  v_out_f16[static_cast<size_t>(r0) * stride + c0 + 8u] =
      __half_as_ushort(__float2half_rn(w45.x * 4096.0f));
  v_out_f16[static_cast<size_t>(r0 + 1u) * stride + c0 + 8u] =
      __half_as_ushort(__float2half_rn(w45.y * 4096.0f));
  v_out_f16[static_cast<size_t>(r0 + 8u) * stride + c0 + 8u] =
      __half_as_ushort(__float2half_rn(w67.x * 4096.0f));
  v_out_f16[static_cast<size_t>(r0 + 9u) * stride + c0 + 8u] =
      __half_as_ushort(__float2half_rn(w67.y * 4096.0f));
}

// Coalesced shared-memory-transposed tile unpack helper -> writes `[N, K]` TN FP16 via 128-bit `uint4` stores
template <uint32_t RATE_N>
__device__ __forceinline__ void stq_unpack_1tile_tn_warp(const uint32_t* __restrict__ wp,
                                                         uint16_t (&s_tile)[16][16],
                                                         uint16_t* __restrict__ v_out_tn,  // [N, K]
                                                         uint32_t tk, uint32_t tn, uint32_t K,
                                                         uint32_t lane) {
  const U32Pair bits = stq_lane_read<RATE_N>(wp, lane);
  const F32x2 w01 = stq_decode2_unscaled_f32<RATE_N>(stq_word_at<stq_lane_sh(RATE_N, 0u)>(bits),
                                                     stq_word_at<stq_lane_sh(RATE_N, 1u)>(bits));
  const F32x2 w23 = stq_decode2_unscaled_f32<RATE_N>(stq_word_at<stq_lane_sh(RATE_N, 2u)>(bits),
                                                     stq_word_at<stq_lane_sh(RATE_N, 3u)>(bits));
  const F32x2 w45 = stq_decode2_unscaled_f32<RATE_N>(stq_word_at<stq_lane_sh(RATE_N, 4u)>(bits),
                                                     stq_word_at<stq_lane_sh(RATE_N, 5u)>(bits));
  const F32x2 w67 = stq_decode2_unscaled_f32<RATE_N>(stq_word_at<stq_lane_sh(RATE_N, 6u)>(bits),
                                                     stq_word_at<stq_lane_sh(RATE_N, 7u)>(bits));

  const uint32_t lr = (lane & 3u) * 2u;
  const uint32_t lc = lane >> 2u;
  s_tile[lc][lr] = __half_as_ushort(__float2half_rn(w01.x * 4096.0f));
  s_tile[lc][lr + 1u] = __half_as_ushort(__float2half_rn(w01.y * 4096.0f));
  s_tile[lc][lr + 8u] = __half_as_ushort(__float2half_rn(w23.x * 4096.0f));
  s_tile[lc][lr + 9u] = __half_as_ushort(__float2half_rn(w23.y * 4096.0f));
  s_tile[lc + 8u][lr] = __half_as_ushort(__float2half_rn(w45.x * 4096.0f));
  s_tile[lc + 8u][lr + 1u] = __half_as_ushort(__float2half_rn(w45.y * 4096.0f));
  s_tile[lc + 8u][lr + 8u] = __half_as_ushort(__float2half_rn(w67.x * 4096.0f));
  s_tile[lc + 8u][lr + 9u] = __half_as_ushort(__float2half_rn(w67.y * 4096.0f));
  __syncwarp();

  const uint32_t out_c = lane >> 1u;
  const uint32_t out_k8 = (lane & 1u) * 8u;
  const uint4 val = *reinterpret_cast<const uint4*>(&s_tile[out_c][out_k8]);
  uint16_t* dst = v_out_tn + static_cast<size_t>(tn * 16u + out_c) * static_cast<size_t>(K) +
                  static_cast<size_t>(tk * 16u + out_k8);
  *reinterpret_cast<uint4*>(dst) = val;
}

template <uint32_t RATE_N>
__global__ __launch_bounds__(256, 4) void k_trellis_unpack_f16_tn(
    const uint32_t* __restrict__ trellis_u32,
    uint16_t* __restrict__ v_out_tn,  // [N, K] row-major FP16 (TN layout for matmul/bmm)
    uint32_t K, uint32_t N) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tile_idx = blockIdx.x * 8u + warp_id;
  const uint32_t tk_total = K >> 4u;
  const uint32_t tn_total = N >> 4u;
  if (tile_idx >= tk_total * tn_total) return;

  alignas(16) __shared__ uint16_t s_tile[8][16][16];
  const uint32_t tk = tile_idx / tn_total;
  const uint32_t tn = tile_idx - tk * tn_total;
  const uint32_t* wp = trellis_u32 + static_cast<size_t>(tile_idx) * static_cast<size_t>(W);
  stq_unpack_1tile_tn_warp<RATE_N>(wp, s_tile[warp_id], v_out_tn, tk, tn, K, lane);
}

// Batched mixed-rate expert unpack -> `[B, N, K]` TN FP16 in ONE launch!
__global__ __launch_bounds__(256, 4) void k_trellis_unpack_f16_experts_tn(
    const int32_t* __restrict__ e_ids,      // [B]
    const int32_t* __restrict__ rates,      // [NE]
    const int64_t* __restrict__ trellis_p,  // [NE]
    uint16_t* __restrict__ v_out_tn,        // [B, N, K]
    uint32_t B, uint32_t K, uint32_t N) {
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g_tile = blockIdx.x * 8u + warp_id;
  const uint32_t tk_total = K >> 4u;
  const uint32_t tn_total = N >> 4u;
  const uint32_t tiles_per_e = tk_total * tn_total;
  if (g_tile >= B * tiles_per_e) return;

  alignas(16) __shared__ uint16_t s_tile[8][16][16];
  const uint32_t b = g_tile / tiles_per_e;
  const uint32_t tile_idx = g_tile - b * tiles_per_e;
  const uint32_t tk = tile_idx / tn_total;
  const uint32_t tn = tile_idx - tk * tn_total;
  const int32_t eid = e_ids[b];
  const int32_t rate_n = rates[eid];
  const uint32_t* tr_base = reinterpret_cast<const uint32_t*>(trellis_p[eid]);
  uint16_t* v_b =
      v_out_tn + static_cast<size_t>(b) * static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t w_words = static_cast<size_t>(rate_n >> 1u);
  const uint32_t* wp = tr_base + static_cast<size_t>(tile_idx) * w_words;

  switch (rate_n) {
    case 32:
      stq_unpack_1tile_tn_warp<32u>(wp, s_tile[warp_id], v_b, tk, tn, K, lane);
      break;
    case 42:
      stq_unpack_1tile_tn_warp<42u>(wp, s_tile[warp_id], v_b, tk, tn, K, lane);
      break;
    case 48:
      stq_unpack_1tile_tn_warp<48u>(wp, s_tile[warp_id], v_b, tk, tn, K, lane);
      break;
    case 52:
      stq_unpack_1tile_tn_warp<52u>(wp, s_tile[warp_id], v_b, tk, tn, K, lane);
      break;
    case 56:
      stq_unpack_1tile_tn_warp<56u>(wp, s_tile[warp_id], v_b, tk, tn, K, lane);
      break;
    case 64:
      stq_unpack_1tile_tn_warp<64u>(wp, s_tile[warp_id], v_b, tk, tn, K, lane);
      break;
    case 72:
      stq_unpack_1tile_tn_warp<72u>(wp, s_tile[warp_id], v_b, tk, tn, K, lane);
      break;
    case 80:
      stq_unpack_1tile_tn_warp<80u>(wp, s_tile[warp_id], v_b, tk, tn, K, lane);
      break;
    case 96:
      stq_unpack_1tile_tn_warp<96u>(wp, s_tile[warp_id], v_b, tk, tn, K, lane);
      break;
    default:
      __trap();
      break;
  }
}

// Zero-sync per-row Cauchy-Schwarz scaled H128 input transform:
//   scale[t] = max(1e-6, ||x[t]*suh||_2 * 4 * sqrt(K) / 32768) -> guarantees |out_f16| <= 724 & |y_pre| <= 32768!
// Grid: (T), Block: 256 (8 warps).
__global__ __launch_bounds__(256, 4) void k_trellis_h128_in_f16_rowscale(
    const float* __restrict__ x,       // [T, K]
    const uint16_t* __restrict__ suh,  // [K]
    uint16_t* __restrict__ out_f16,    // [T, K]
    float* __restrict__ row_scales,    // [T]
    uint32_t T, uint32_t K) {
  const uint32_t row = blockIdx.x;
  if (row >= T) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const size_t rbase = static_cast<size_t>(row) * static_cast<size_t>(K);

  __shared__ float s_w[8];
  __shared__ float s_inv_sc;

  float n2 = 0.0f;
  for (uint32_t i = tid; i < K; i += 256u) {
    const float v = x[rbase + i] * ld_f16_ro(suh + i);
    n2 = fmaf(v, v, n2);
  }
  n2 = warp_sum_trellis(n2);
  if (lane == 0u) s_w[warp_id] = n2;
  __syncthreads();
  if (tid == 0u) {
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    const float sc = fmaxf(1e-6f, (sqrtf(tot) * 4.0f * sqrtf(static_cast<float>(K))) / 32768.0f);
    row_scales[row] = sc;
    s_inv_sc = 1.0f / sc;
  }
  __syncthreads();

  const float inv_sc = s_inv_sc;
  const uint32_t n_blks = K >> 7u;
  for (uint32_t blk = warp_id; blk < n_blks; blk += 8u) {
    const uint32_t col = blk * 128u;
    const size_t base = rbase + col;
    F32x4 xv;
    xv.x = x[base + lane] * ld_f16_ro(suh + col + lane);
    xv.y = x[base + lane + 32u] * ld_f16_ro(suh + col + lane + 32u);
    xv.z = x[base + lane + 64u] * ld_f16_ro(suh + col + lane + 64u);
    xv.w = x[base + lane + 96u] * ld_f16_ro(suh + col + lane + 96u);
    const F32x4 r = stq_h128_warp(xv, lane);
    out_f16[base + lane] = __half_as_ushort(__float2half_rn(r.x * inv_sc));
    out_f16[base + lane + 32u] = __half_as_ushort(__float2half_rn(r.y * inv_sc));
    out_f16[base + lane + 64u] = __half_as_ushort(__float2half_rn(r.z * inv_sc));
    out_f16[base + lane + 96u] = __half_as_ushort(__float2half_rn(r.w * inv_sc));
  }
}

// Zero-copy FP16 -> FP32 H128 output transform using per-row `row_scales[t]`
__global__ __launch_bounds__(256, 4) void k_trellis_h128_out_f32_from_f16(
    const uint16_t* __restrict__ y_pre_f16,  // [T, N]
    const uint16_t* __restrict__ svh_f16,    // [N]
    const float* __restrict__ row_scales,    // [T]
    float* __restrict__ y_out,               // [T, N]
    uint32_t T, uint32_t N) {
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g_blk = blockIdx.x * 8u + warp_id;
  const uint32_t blks_per_row = N >> 7u;
  if (g_blk >= T * blks_per_row) return;
  const uint32_t row = g_blk / blks_per_row;
  const uint32_t blk = g_blk - row * blks_per_row;
  const uint32_t col = blk * 128u;
  const size_t base = static_cast<size_t>(row) * static_cast<size_t>(N) + col;
  const float sc = row_scales[row];
  const F32x4 yv = {
      ld_f16_ro(y_pre_f16 + base + lane),
      ld_f16_ro(y_pre_f16 + base + lane + 32u),
      ld_f16_ro(y_pre_f16 + base + lane + 64u),
      ld_f16_ro(y_pre_f16 + base + lane + 96u),
  };
  const F32x4 h = stq_h128_warp(yv, lane);
  y_out[base + lane] = h.x * ld_f16_ro(svh_f16 + col + lane) * sc;
  y_out[base + lane + 32u] = h.y * ld_f16_ro(svh_f16 + col + lane + 32u) * sc;
  y_out[base + lane + 64u] = h.z * ld_f16_ro(svh_f16 + col + lane + 64u) * sc;
  y_out[base + lane + 96u] = h.w * ld_f16_ro(svh_f16 + col + lane + 96u) * sc;
}

// Fused batch input transform: out_f16[t, :] = fp16(H128(x[t, :] * suh) * inv_scale)
// Grid: (T * (K / 128) + 7) / 8, Block: 256 threads (8 warps = 8 H128 blocks/CTA).
__global__ __launch_bounds__(256, 4) void k_trellis_h128_in_f16(
    const float* __restrict__ x, const uint16_t* __restrict__ suh_f16,
    uint16_t* __restrict__ out_f16, uint32_t T, uint32_t K, float inv_scale) {
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g_blk = blockIdx.x * 8u + warp_id;
  const uint32_t blks_per_row = K >> 7u;
  if (g_blk >= T * blks_per_row) return;
  const uint32_t row = g_blk / blks_per_row;
  const uint32_t blk = g_blk - row * blks_per_row;
  const uint32_t col = blk * 128u;
  const size_t base = static_cast<size_t>(row) * static_cast<size_t>(K) + col;
  F32x4 xv;
  xv.x = x[base + lane] * ld_f16_ro(suh_f16 + col + lane);
  xv.y = x[base + lane + 32u] * ld_f16_ro(suh_f16 + col + lane + 32u);
  xv.z = x[base + lane + 64u] * ld_f16_ro(suh_f16 + col + lane + 64u);
  xv.w = x[base + lane + 96u] * ld_f16_ro(suh_f16 + col + lane + 96u);
  const F32x4 r = stq_h128_warp(xv, lane);
  out_f16[base + lane] = __half_as_ushort(__float2half_rn(r.x * inv_scale));
  out_f16[base + lane + 32u] = __half_as_ushort(__float2half_rn(r.y * inv_scale));
  out_f16[base + lane + 64u] = __half_as_ushort(__float2half_rn(r.z * inv_scale));
  out_f16[base + lane + 96u] = __half_as_ushort(__float2half_rn(r.w * inv_scale));
}

// Fused batch output transform: y_out[t, :] = H128(y_pre[t, :]) * svh * scale
__global__ __launch_bounds__(256,
                             4) void k_trellis_h128_out_f32(const float* __restrict__ y_pre,
                                                            const uint16_t* __restrict__ svh_f16,
                                                            float* __restrict__ y_out, uint32_t T,
                                                            uint32_t N, float scale) {
  const uint32_t warp_id = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g_blk = blockIdx.x * 8u + warp_id;
  const uint32_t blks_per_row = N >> 7u;
  if (g_blk >= T * blks_per_row) return;
  const uint32_t row = g_blk / blks_per_row;
  const uint32_t blk = g_blk - row * blks_per_row;
  const uint32_t col = blk * 128u;
  const size_t base = static_cast<size_t>(row) * static_cast<size_t>(N) + col;
  const F32x4 yv = {y_pre[base + lane], y_pre[base + lane + 32u], y_pre[base + lane + 64u],
                    y_pre[base + lane + 96u]};
  const F32x4 h = stq_h128_warp(yv, lane);
  y_out[base + lane] = h.x * ld_f16_ro(svh_f16 + col + lane) * scale;
  y_out[base + lane + 32u] = h.y * ld_f16_ro(svh_f16 + col + lane + 32u) * scale;
  y_out[base + lane + 64u] = h.z * ld_f16_ro(svh_f16 + col + lane + 64u) * scale;
  y_out[base + lane + 96u] = h.w * ld_f16_ro(svh_f16 + col + lane + 96u) * scale;
}

// =============================================================================
// Plain C++ Launch Helpers
// =============================================================================
cudaError_t launch_trellis_unpack_f16(int rate_n, const uint32_t* trellis_u32, uint16_t* v_out_f16,
                                      uint32_t K, uint32_t N, cudaStream_t stream) {
  if (K == 0u || N == 0u || (K & 15u) != 0u || (N & 15u) != 0u) {
    return cudaErrorInvalidValue;
  }
  const uint64_t n_tiles64 = static_cast<uint64_t>(K >> 4u) * (N >> 4u);
  if (n_tiles64 == 0u || n_tiles64 > (0xFFFFFFFFull - 7ull)) return cudaErrorInvalidValue;
  const uint32_t n_tiles = static_cast<uint32_t>(n_tiles64);
  const dim3 grd((n_tiles + 7u) / 8u, 1u, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
    case 32:
      k_trellis_unpack_f16<32u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_f16, K, N);
      break;
    case 42:
      k_trellis_unpack_f16<42u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_f16, K, N);
      break;
    case 48:
      k_trellis_unpack_f16<48u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_f16, K, N);
      break;
    case 52:
      k_trellis_unpack_f16<52u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_f16, K, N);
      break;
    case 56:
      k_trellis_unpack_f16<56u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_f16, K, N);
      break;
    case 64:
      k_trellis_unpack_f16<64u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_f16, K, N);
      break;
    case 72:
      k_trellis_unpack_f16<72u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_f16, K, N);
      break;
    case 80:
      k_trellis_unpack_f16<80u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_f16, K, N);
      break;
    case 96:
      k_trellis_unpack_f16<96u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_f16, K, N);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t launch_trellis_h128_in_f16(const float* x, const uint16_t* suh_f16, uint16_t* out_f16,
                                       uint32_t T, uint32_t K, float inv_scale,
                                       cudaStream_t stream) {
  if (T == 0u || K == 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
  const uint64_t n_blks64 = static_cast<uint64_t>(T) * (K >> 7u);
  if (n_blks64 == 0u || n_blks64 > (0xFFFFFFFFull - 7ull)) return cudaErrorInvalidValue;
  const uint32_t n_blks = static_cast<uint32_t>(n_blks64);
  k_trellis_h128_in_f16<<<dim3((n_blks + 7u) / 8u), dim3(256u), 0, stream>>>(x, suh_f16, out_f16, T,
                                                                             K, inv_scale);
  return cudaGetLastError();
}

cudaError_t launch_trellis_h128_out_f32(const float* y_pre, const uint16_t* svh_f16, float* y_out,
                                        uint32_t T, uint32_t N, float scale, cudaStream_t stream) {
  if (T == 0u || N == 0u || (N & 127u) != 0u) return cudaErrorInvalidValue;
  const uint64_t n_blks64 = static_cast<uint64_t>(T) * (N >> 7u);
  if (n_blks64 == 0u || n_blks64 > (0xFFFFFFFFull - 7ull)) return cudaErrorInvalidValue;
  const uint32_t n_blks = static_cast<uint32_t>(n_blks64);
  k_trellis_h128_out_f32<<<dim3((n_blks + 7u) / 8u), dim3(256u), 0, stream>>>(y_pre, svh_f16, y_out,
                                                                              T, N, scale);
  return cudaGetLastError();
}

cudaError_t launch_trellis_unpack_f16_tn(int rate_n, const uint32_t* trellis_u32,
                                         uint16_t* v_out_tn, uint32_t K, uint32_t N,
                                         cudaStream_t stream) {
  if (K == 0u || N == 0u || (K & 15u) != 0u || (N & 15u) != 0u) return cudaErrorInvalidValue;
  const uint64_t n_tiles64 = static_cast<uint64_t>(K >> 4u) * (N >> 4u);
  if (n_tiles64 == 0u || n_tiles64 > (0xFFFFFFFFull - 7ull)) return cudaErrorInvalidValue;
  const uint32_t n_tiles = static_cast<uint32_t>(n_tiles64);
  const dim3 grd((n_tiles + 7u) / 8u, 1u, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
    case 32:
      k_trellis_unpack_f16_tn<32u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_tn, K, N);
      break;
    case 42:
      k_trellis_unpack_f16_tn<42u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_tn, K, N);
      break;
    case 48:
      k_trellis_unpack_f16_tn<48u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_tn, K, N);
      break;
    case 52:
      k_trellis_unpack_f16_tn<52u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_tn, K, N);
      break;
    case 56:
      k_trellis_unpack_f16_tn<56u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_tn, K, N);
      break;
    case 64:
      k_trellis_unpack_f16_tn<64u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_tn, K, N);
      break;
    case 72:
      k_trellis_unpack_f16_tn<72u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_tn, K, N);
      break;
    case 80:
      k_trellis_unpack_f16_tn<80u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_tn, K, N);
      break;
    case 96:
      k_trellis_unpack_f16_tn<96u><<<grd, blk, 0, stream>>>(trellis_u32, v_out_tn, K, N);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t launch_trellis_unpack_f16_experts_tn(const int32_t* e_ids, const int32_t* rates,
                                                 const int64_t* trellis_p, uint16_t* v_out_tn,
                                                 uint32_t B, uint32_t K, uint32_t N,
                                                 cudaStream_t stream) {
  if (B == 0u || K == 0u || N == 0u || (K & 15u) != 0u || (N & 15u) != 0u)
    return cudaErrorInvalidValue;
  const uint64_t one_tiles = static_cast<uint64_t>(K >> 4u) * (N >> 4u);
  if (one_tiles == 0u || one_tiles > (0xFFFFFFFFull - 7ull) / B) return cudaErrorInvalidValue;
  const uint32_t n_tiles = static_cast<uint32_t>(static_cast<uint64_t>(B) * one_tiles);
  k_trellis_unpack_f16_experts_tn<<<dim3((n_tiles + 7u) / 8u), dim3(256u), 0, stream>>>(
      e_ids, rates, trellis_p, v_out_tn, B, K, N);
  return cudaGetLastError();
}

cudaError_t launch_trellis_h128_in_f16_rowscale(const float* x, const uint16_t* suh_f16,
                                                uint16_t* out_f16, float* row_scales, uint32_t T,
                                                uint32_t K, cudaStream_t stream) {
  if (T == 0u || K == 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
  k_trellis_h128_in_f16_rowscale<<<dim3(T), dim3(256u), 0, stream>>>(x, suh_f16, out_f16,
                                                                     row_scales, T, K);
  return cudaGetLastError();
}

cudaError_t launch_trellis_h128_out_f32_from_f16(const uint16_t* y_pre_f16, const uint16_t* svh_f16,
                                                 const float* row_scales, float* y_out, uint32_t T,
                                                 uint32_t N, cudaStream_t stream) {
  if (T == 0u || N == 0u || (N & 127u) != 0u) return cudaErrorInvalidValue;
  const uint64_t n_blks64 = static_cast<uint64_t>(T) * (N >> 7u);
  if (n_blks64 == 0u || n_blks64 > (0xFFFFFFFFull - 7ull)) return cudaErrorInvalidValue;
  const uint32_t n_blks = static_cast<uint32_t>(n_blks64);
  k_trellis_h128_out_f32_from_f16<<<dim3((n_blks + 7u) / 8u), dim3(256u), 0, stream>>>(
      y_pre_f16, svh_f16, row_scales, y_out, T, N);
  return cudaGetLastError();
}

}  // namespace trellis
