// Pure-CUDA Chunk-64 WY Ozaki-2 Tensor-Core GDN Prefill (sm_89, 0 spills, 0 stack, static smem <= 48 KiB).
//
// Sequential reference (k_gdn_prefill_stateful_fp32), per value head hv with state S[DK, DV]:
//   S = g_t * S;  u_t = beta_t * (v_t - S^T k_t);  S += k_t u_t^T;  y_t = S^T q_t.
// Stage 1 (`prefill_gdn_chunk_wy.cuh`): monotonic sequential gcum scan (gc_i <= gc_j <= 0), exact FP32
// forward-substitution solve for U and Ozaki-2 (W_hi, W_lo), contractivity check (0 <= beta * ||k||_2^2 <= 2),
// and L2/Frobenius norm export.
// Stage 2 (below): sequential chunk scan per (hv, 32-col DV tile) with 3-term Ozaki-2 MMA and spectral-L2
// + FMA/decay guard (`kErrTol = 1.0e-3 < 2e-3`); flagged tiles rewind to `S_0` and rerun exact FP32.
// Stage 3 (below): parallel per (chunk, hv, 64-col DV half) 3-term Ozaki-2 output (skips Stage-2 `done` tiles).
// clang-format off
#include "cuda_engine_arena.h"
#include "erallm_internal.h"
#include "prefill_gdn_chunk_wy.cuh"
#include "wave2_failfast.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
// clang-format on

#ifndef ERALLM_GDN_CHUNK_WY_MMA_ENABLED
#define ERALLM_GDN_CHUNK_WY_MMA_ENABLED 1
#endif

namespace q4pre {

#if ERALLM_GDN_CHUNK_WY_MMA_ENABLED
using namespace gdn_ck;

// -----------------------------------------------------------------------------
// Stage 2: sequential chunk scan with 3-term Ozaki-2 MMA + spectral-L2 error guard.
// Grid: (HV, DV / 32), Block: 128 (4 warps). Static smem: 42.25 KiB (DK=128) / 25.25 KiB (DK=64).
// -----------------------------------------------------------------------------
template <uint32_t DK>
__global__ __launch_bounds__(128, 2) void k_gdn_chunk_state_scan(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ G, const float* __restrict__ Bt,
    const double* __restrict__ gcum,   // [HV, Tpad]
    const __half* __restrict__ w_hi,   // [HV, Tpad, DK]
    const __half* __restrict__ w_lo,   // [HV, Tpad, DK]
    const float* __restrict__ norms,   // [HV, n_chunks, 4]
    const uint8_t* __restrict__ flag,  // [HV, n_chunks]
    float* __restrict__ uv,            // [HV, Tpad, DV]: in U, out V_new
    __half* __restrict__ sc_hi,        // [HV, n_chunks, DV, DK]
    __half* __restrict__ sc_lo,        // [HV, n_chunks, DV, DK]
    uint8_t* __restrict__ done,        // [HV, DV / 32, n_chunks]
    float* __restrict__ state,         // [HV, DK, DV] FP32 in-place
    float* __restrict__ Y,             // [T, HV, DV] (FP32 fallback tiles only)
    uint32_t T, uint32_t n_chunks, uint32_t HK, uint32_t HV, uint32_t DV, uint32_t q_stride_t,
    uint32_t k_stride_t, uint32_t v_stride_t) {
  constexpr uint32_t WS = DK + 8u;
  constexpr uint32_t MT = DK / 64u;
  constexpr uint32_t NT = kS2Cols / 8u;
  union Smem {
    struct {
      __half s_w[kC * WS];
      __half s_st_hi[kS2Cols * WS];
      __half s_st_lo[kS2Cols * WS];
    } p1;
    struct {
      __half s_kdt_hi[DK * kKTS];
      __half s_kdt_lo[DK * kKTS];
      __half s_vn_hi[kS2Cols * kVS];
      __half s_vn_lo[kS2Cols * kVS];
    } p2;
    float s_fb[DK * kS2Cols];
  };
  __shared__ __align__(16) Smem sm;
  __shared__ float s_col_s2[kS2Cols];
  __shared__ float s_col_vn2[kS2Cols];

  const uint32_t hv = blockIdx.x;
  const uint32_t v0 = blockIdx.y * kS2Cols;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2u;
  const uint32_t tq = lane & 3u;
  const uint32_t hk = hv / (HV / HK);
  const uint32_t tpad = n_chunks * kC;
  const float sqrt_dk = sqrtf(static_cast<float>(DK));

  float* st_hv = state + static_cast<size_t>(hv) * DK * DV;
  float acc[MT][NT][4];
#pragma unroll
  for (uint32_t m = 0u; m < MT; ++m) {
    const uint32_t r0 = 16u * (warp * MT + m) + g;
#pragma unroll
    for (uint32_t nt = 0u; nt < NT; ++nt) {
      const uint32_t cl = v0 + 8u * nt + 2u * tq;
      acc[m][nt][0] = st_hv[static_cast<size_t>(r0) * DV + cl];
      acc[m][nt][1] = st_hv[static_cast<size_t>(r0) * DV + cl + 1u];
      acc[m][nt][2] = st_hv[static_cast<size_t>(r0 + 8u) * DV + cl];
      acc[m][nt][3] = st_hv[static_cast<size_t>(r0 + 8u) * DV + cl + 1u];
    }
  }

  // Pre-scan Stage-1 flags and Q norms across this head: any flagged chunk immediately routes the
  // whole (hv, 32-col tile) to exact production FP32 [0, T); otherwise max_q2_tail caps how much
  // cum_s2 can amplify into any chunk's output.
  bool head_flag = false;
  float max_q2_tail = 1.0f;
  for (uint32_t c = 0u; c < n_chunks; ++c) {
    if (__ldg(flag + static_cast<size_t>(hv) * n_chunks + c) != 0u) {
      head_flag = true;
      break;
    }
    const float qc = __ldg(norms + (static_cast<size_t>(hv) * n_chunks + c) * kNormStride);
    max_q2_tail = fmaxf(max_q2_tail, qc);
  }

  float cum_s2 = 0.0f;  // spectral-L2 upper bound on ||S_c[:,v] - S_c_exact[:,v]||_2
  for (uint32_t c = 0u; !head_flag && c < n_chunks; ++c) {
    const uint32_t t0 = c * kC;
    const uint32_t c_len = min(kC, T - t0);
    const double* gc = gcum + static_cast<size_t>(hv) * tpad + t0;
    const double gl = __ldg(gc + c_len - 1u);
    const float decay = expf(static_cast<float>(gl));
    bool bad = false;

    if (tid < kS2Cols) {
      s_col_s2[tid] = 0.0f;
      s_col_vn2[tid] = 0.0f;
    }
    __syncthreads();

// (a) Split untouched FP32 S_c -> s_st_hi / s_st_lo + exact column L2 norm.
#pragma unroll
    for (uint32_t m = 0u; m < MT; ++m) {
      const uint32_t r0 = 16u * (warp * MT + m) + g;
#pragma unroll
      for (uint32_t nt = 0u; nt < NT; ++nt) {
        const uint32_t cl = 8u * nt + 2u * tq;
        const float v00 = acc[m][nt][0], v01 = acc[m][nt][1];
        const float v10 = acc[m][nt][2], v11 = acc[m][nt][3];
        bad = bad || out_of(v00, kMaxOp) || out_of(v01, kMaxOp) || out_of(v10, kMaxOp) ||
              out_of(v11, kMaxOp);
        split_h(v00, sm.p1.s_st_hi[cl * WS + r0], sm.p1.s_st_lo[cl * WS + r0]);
        split_h(v01, sm.p1.s_st_hi[(cl + 1u) * WS + r0], sm.p1.s_st_lo[(cl + 1u) * WS + r0]);
        split_h(v10, sm.p1.s_st_hi[cl * WS + r0 + 8u], sm.p1.s_st_lo[cl * WS + r0 + 8u]);
        split_h(v11, sm.p1.s_st_hi[(cl + 1u) * WS + r0 + 8u],
                sm.p1.s_st_lo[(cl + 1u) * WS + r0 + 8u]);
        atomicAdd(&s_col_s2[cl], fmaf(v00, v00, v10 * v10));
        atomicAdd(&s_col_s2[cl + 1u], fmaf(v01, v01, v11 * v11));
      }
    }
    // (b) Load W_lo first -> sm.p1.s_w so lo passes run before hi*hi with zero extra reloads (R15-M1).
    const size_t w_off = (static_cast<size_t>(hv) * tpad + t0) * DK;
    for (uint32_t idx = tid; idx < kC * DK / 8u; idx += 128u) {
      const uint32_t i = idx / (DK / 8u);
      const uint32_t d8 = idx - i * (DK / 8u);
      *reinterpret_cast<uint4*>(&sm.p1.s_w[i * WS + d8 * 8u]) = __ldg(
          reinterpret_cast<const uint4*>(w_lo + w_off + static_cast<size_t>(i) * DK + d8 * 8u));
    }
    __syncthreads();

    // (c) Export chunk-start state hi/lo planes for Stage 3.
    const size_t sc_off = ((static_cast<size_t>(hv) * n_chunks + c) * DV + v0) * DK;
    for (uint32_t idx = tid; idx < kS2Cols * DK / 8u; idx += 128u) {
      const uint32_t n = idx / (DK / 8u);
      const uint32_t d8 = idx - n * (DK / 8u);
      *reinterpret_cast<uint4*>(sc_hi + sc_off + static_cast<size_t>(n) * DK + d8 * 8u) =
          *reinterpret_cast<const uint4*>(&sm.p1.s_st_hi[n * WS + d8 * 8u]);
      *reinterpret_cast<uint4*>(sc_lo + sc_off + static_cast<size_t>(n) * DK + d8 * 8u) =
          *reinterpret_cast<const uint4*>(&sm.p1.s_st_lo[n * WS + d8 * 8u]);
    }

    // (d) 3-term Ozaki-2: V_new = U - (W_hi S_hi + 2^-11 (W_lo S_hi + W_hi S_lo))
    float vacc[NT][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < NT; ++nt) {
      vacc[nt][0] = 0.0f;
      vacc[nt][1] = 0.0f;
      vacc[nt][2] = 0.0f;
      vacc[nt][3] = 0.0f;
    }
    mma_w_s_pass<DK>(vacc, sm.p1.s_w, sm.p1.s_st_hi, WS, warp, g, tq);  // W_lo @ S_hi
    __syncthreads();
    for (uint32_t idx = tid; idx < kC * DK / 8u; idx += 128u) {
      const uint32_t i = idx / (DK / 8u);
      const uint32_t d8 = idx - i * (DK / 8u);
      *reinterpret_cast<uint4*>(&sm.p1.s_w[i * WS + d8 * 8u]) = __ldg(
          reinterpret_cast<const uint4*>(w_hi + w_off + static_cast<size_t>(i) * DK + d8 * 8u));
    }
    __syncthreads();
    mma_w_s_pass<DK>(vacc, sm.p1.s_w, sm.p1.s_st_lo, WS, warp, g, tq);  // W_hi @ S_lo
#pragma unroll
    for (uint32_t nt = 0u; nt < NT; ++nt) {
      vacc[nt][0] *= kLoInv;
      vacc[nt][1] *= kLoInv;
      vacc[nt][2] *= kLoInv;
      vacc[nt][3] *= kLoInv;
    }
    mma_w_s_pass<DK>(vacc, sm.p1.s_w, sm.p1.s_st_hi, WS, warp, g, tq);  // W_hi @ S_hi

    {
      const uint32_t i0 = 16u * warp + g;
      float* u0 = uv + (static_cast<size_t>(hv) * tpad + t0 + i0) * DV + v0;
      float* u1 = u0 + static_cast<size_t>(8u) * DV;
      const bool r0_ok = i0 < c_len;
      const bool r1_ok = (i0 + 8u) < c_len;
#pragma unroll
      for (uint32_t nt = 0u; nt < NT; ++nt) {
        const uint32_t cl = 8u * nt + 2u * tq;
        float2 x0 = *reinterpret_cast<float2*>(u0 + cl);
        float2 x1 = *reinterpret_cast<float2*>(u1 + cl);
        bad = bad || out_of(x0.x, kMaxOp) || out_of(x0.y, kMaxOp) || out_of(x1.x, kMaxOp) ||
              out_of(x1.y, kMaxOp);
        x0.x -= vacc[nt][0];
        x0.y -= vacc[nt][1];
        x1.x -= vacc[nt][2];
        x1.y -= vacc[nt][3];
        bad = bad || out_of(x0.x, kMaxOp) || out_of(x0.y, kMaxOp) || out_of(x1.x, kMaxOp) ||
              out_of(x1.y, kMaxOp);
        *reinterpret_cast<float2*>(u0 + cl) = x0;
        *reinterpret_cast<float2*>(u1 + cl) = x1;
        const float e00 = r0_ok ? (x0.x * x0.x) : 0.0f;
        const float e01 = r0_ok ? (x0.y * x0.y) : 0.0f;
        const float e10 = r1_ok ? (x1.x * x1.x) : 0.0f;
        const float e11 = r1_ok ? (x1.y * x1.y) : 0.0f;
        atomicAdd(&s_col_vn2[cl], e00 + e10);
        atomicAdd(&s_col_vn2[cl + 1u], e01 + e11);
      }
    }
    // Block-wide envelope vote + barrier ensuring s_col_s2 / s_col_vn2 are complete and sm.p1 is dead.
    const bool any_bad = (__syncthreads_or(bad ? 1 : 0) != 0);
    const float s2 = warp_max(sqrtf(s_col_s2[lane]));
    const float vn2 = warp_max(sqrtf(s_col_vn2[lane]));
    const float* n_src = norms + (static_cast<size_t>(hv) * n_chunks + c) * kNormStride;
    const float q2 = __ldg(n_src + 0u);
    const float k2 = __ldg(n_src + 1u);
    const float w2 = __ldg(n_src + 2u);
    const float kd_frob = __ldg(n_src + 3u);
    const float sqrt_c = sqrtf(static_cast<float>(c_len));
    const float e_u0 = oz_err(w2, s2);
    // Sequential FP32 recurrence rounding per chunk:
    // (1) fma_rel (> c_len * 2^-24): always active even when G==1 (R8-B1 per-token FMA rounding);
    // (2) dec_rel (when gl < 0): c_len FP32 decay multiplies + expf ULP (FP64 gcum has ~1e-12 error).
    const float fma_rel = static_cast<float>(c_len) * 8.0e-8f;
    const float dec_rel = (gl < 0.0) ? (static_cast<float>(c_len) * 1.5e-7f + 1.0e-6f) : 0.0f;
    const float seq_rel = dec_rel + fma_rel;
    const float e_dec_s = seq_rel * (s2 + kd_frob * vn2);
    // Minkowski L2 norm over DK rows (length L=64) under any PTX MMA order/rounding/FTZ (R15-M1 + R16-M1):
    // gamma_64(u=2^-23)=7.63e-6 + Ozaki-2 7.18e-7 -> 9.0e-6 covers all orders/modes.
    const float e_skv_l2 = (kd_frob == 0.0f || vn2 == 0.0f)
                               ? 0.0f
                               : (9.0e-6f * kd_frob * vn2 + 7.0e-7f * (kd_frob + sqrt_dk * vn2) +
                                  fminf(1.01f * kd_frob * vn2, 3.0e-6f));
    const float e_s_chunk = kd_frob * sqrt_c * e_u0 + e_skv_l2 + e_dec_s;
    const float new_cum = decay * cum_s2 + e_s_chunk;
    const float p2 = sqrt_c * q2 * k2;
    const float p1 = static_cast<float>(c_len) * q2 * k2;
    const float e_y = q2 * cum_s2 + oz_err(q2, s2) + p1 * e_u0 + sqrt_c * oz_err(q2, k2) * vn2 +
                      oz_err(p2, vn2) + seq_rel * (q2 * s2 + p2 * vn2);
    const bool need_fp32 = any_bad || !(new_cum * max_q2_tail <= kErrTol) || !(e_y <= kErrTol);
    if (need_fp32) {
      head_flag = true;
      break;
    }
    cum_s2 = new_cum;

    // (e) Phase 2: fill sm.p2 with Ozaki-2 Kd^T and V_new^T (sm.p1 dead after __syncthreads_or above).
    for (uint32_t idx = tid; idx < kC * DK / 4u; idx += 128u) {
      const uint32_t j = idx / (DK / 4u);
      const uint32_t d = (idx - j * (DK / 4u)) * 4u;
      const uint32_t t = t0 + j;
      const float4 kv =
          ld_f4_masked(K, static_cast<size_t>(t) * k_stride_t + hk * DK + d, j < c_len);
      const float f = (j < c_len) ? expf(static_cast<float>(gl - __ldg(gc + j))) : 0.0f;
      split_h(kv.x * f, sm.p2.s_kdt_hi[d * kKTS + j], sm.p2.s_kdt_lo[d * kKTS + j]);
      split_h(kv.y * f, sm.p2.s_kdt_hi[(d + 1u) * kKTS + j], sm.p2.s_kdt_lo[(d + 1u) * kKTS + j]);
      split_h(kv.z * f, sm.p2.s_kdt_hi[(d + 2u) * kKTS + j], sm.p2.s_kdt_lo[(d + 2u) * kKTS + j]);
      split_h(kv.w * f, sm.p2.s_kdt_hi[(d + 3u) * kKTS + j], sm.p2.s_kdt_lo[(d + 3u) * kKTS + j]);
    }
    const float* vsrc = uv + (static_cast<size_t>(hv) * tpad + t0) * DV + v0;
    for (uint32_t idx = tid; idx < kC * kS2Cols / 4u; idx += 128u) {
      const uint32_t j = idx / (kS2Cols / 4u);
      const uint32_t n = (idx - j * (kS2Cols / 4u)) * 4u;
      // uv was written in this kernel above: use coherent aligned load, not read-only __ldg.
      const float4 x = ld_f4_masked_rw(vsrc, static_cast<size_t>(j) * DV + n, j < c_len);
      split_h(x.x, sm.p2.s_vn_hi[n * kVS + j], sm.p2.s_vn_lo[n * kVS + j]);
      split_h(x.y, sm.p2.s_vn_hi[(n + 1u) * kVS + j], sm.p2.s_vn_lo[(n + 1u) * kVS + j]);
      split_h(x.z, sm.p2.s_vn_hi[(n + 2u) * kVS + j], sm.p2.s_vn_lo[(n + 2u) * kVS + j]);
      split_h(x.w, sm.p2.s_vn_hi[(n + 3u) * kVS + j], sm.p2.s_vn_lo[(n + 3u) * kVS + j]);
    }
    __syncthreads();

// (f) S = fmaf(S, decay, delta_S) with zero-initialized per-m dacc (R17-B1: never seed S into MMA passes,
// so PTX MMA rounding never acts on incoming S * decay; reuses dead vacc register footprint for 0 spills).
#pragma unroll
    for (uint32_t m = 0u; m < MT; ++m) {
      float dacc[NT][4];
#pragma unroll
      for (uint32_t nt = 0u; nt < NT; ++nt) {
        dacc[nt][0] = 0.0f;
        dacc[nt][1] = 0.0f;
        dacc[nt][2] = 0.0f;
        dacc[nt][3] = 0.0f;
      }
      mma_kd_vn_pass_m<DK>(dacc, sm.p2.s_kdt_hi, sm.p2.s_vn_lo, warp, m, g, tq);
      mma_kd_vn_pass_m<DK>(dacc, sm.p2.s_kdt_lo, sm.p2.s_vn_hi, warp, m, g, tq);
#pragma unroll
      for (uint32_t nt = 0u; nt < NT; ++nt) {
        dacc[nt][0] *= kLoInv;
        dacc[nt][1] *= kLoInv;
        dacc[nt][2] *= kLoInv;
        dacc[nt][3] *= kLoInv;
      }
      mma_kd_vn_pass_m<DK>(dacc, sm.p2.s_kdt_hi, sm.p2.s_vn_hi, warp, m, g, tq);
#pragma unroll
      for (uint32_t nt = 0u; nt < NT; ++nt) {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
          acc[m][nt][e] = fmaf(acc[m][nt][e], decay, dacc[nt][e]);
        }
      }
    }
    __syncthreads();
  }

  uint8_t* done_base = done + (static_cast<size_t>(hv) * gridDim.y + blockIdx.y) * n_chunks;
  if (head_flag) {
    // All-or-nothing tile rewind: reload untouched initial S_0 from st_hv and run exact production
    // FP32 across [0, T), eliminating any mixed Ozaki-2 + fallback midpoint amplification.
    for (uint32_t c = tid; c < n_chunks; c += 128u) done_base[c] = 1u;
    for (uint32_t idx = tid; idx < DK * kS2Cols; idx += 128u) {
      const uint32_t r = idx / kS2Cols;
      const uint32_t cl = idx - r * kS2Cols;
      sm.s_fb[idx] = st_hv[static_cast<size_t>(r) * DV + v0 + cl];
    }
    __syncthreads();
    if (warp == 0u) {
      gdn_tile_fp32_exact<DK>(sm.s_fb, Q, K, V, G, Bt, Y, 0u, T, hv, hk, HV, DV, v0 + lane, lane,
                              q_stride_t, k_stride_t, v_stride_t);
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < DK * kS2Cols; idx += 128u) {
      const uint32_t r = idx / kS2Cols;
      const uint32_t cl = idx - r * kS2Cols;
      st_hv[static_cast<size_t>(r) * DV + v0 + cl] = sm.s_fb[idx];
    }
    return;
  }

  for (uint32_t c = tid; c < n_chunks; c += 128u) done_base[c] = 0u;
#pragma unroll
  for (uint32_t m = 0u; m < MT; ++m) {
    const uint32_t r0 = 16u * (warp * MT + m) + g;
#pragma unroll
    for (uint32_t nt = 0u; nt < NT; ++nt) {
      const uint32_t cl = v0 + 8u * nt + 2u * tq;
      st_hv[static_cast<size_t>(r0) * DV + cl] = acc[m][nt][0];
      st_hv[static_cast<size_t>(r0) * DV + cl + 1u] = acc[m][nt][1];
      st_hv[static_cast<size_t>(r0 + 8u) * DV + cl] = acc[m][nt][2];
      st_hv[static_cast<size_t>(r0 + 8u) * DV + cl + 1u] = acc[m][nt][3];
    }
  }
}

// -----------------------------------------------------------------------------
// Stage 3: chunk output with 3-term Ozaki-2 MMA across Q@K^T, Q@S_c, and P@V_new.
// Grid: (n_chunks, HV, DV / 64), Block: 128. Static smem: 43.50 KiB (DK=128) / 27.50 KiB (DK=64).
// -----------------------------------------------------------------------------
template <uint32_t DK>
__global__ __launch_bounds__(128, 2) void k_gdn_chunk_output(
    const float* __restrict__ Q, const float* __restrict__ K, const double* __restrict__ gcum,
    const float* __restrict__ uv,      // V_new [HV, Tpad, DV]
    const __half* __restrict__ sc_hi,  // [HV, n_chunks, DV, DK]
    const __half* __restrict__ sc_lo,  // [HV, n_chunks, DV, DK]
    const uint8_t* __restrict__ done,  // [HV, DV / 32, n_chunks]
    float* __restrict__ Y,             // [T, HV, DV]
    uint32_t T, uint32_t HK, uint32_t HV, uint32_t DV, uint32_t q_stride_t, uint32_t k_stride_t) {
  constexpr uint32_t WS = DK + 8u;
  constexpr uint32_t NT = kS3Cols / 8u;
  __shared__ __align__(16) __half s_q[kC * WS];
  __shared__ __align__(16) __half s_b[kC * WS];
  __shared__ __align__(16) __half s_vn[kS3Cols * kVS];
  __shared__ double s_gc[kC];

  const uint32_t c = blockIdx.x;
  const uint32_t hv = blockIdx.y;
  const uint32_t v0 = blockIdx.z * kS3Cols;
  const uint32_t n_chunks = gridDim.x;
  const uint32_t tpad = n_chunks * kC;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2u;
  const uint32_t tq = lane & 3u;
  const uint32_t hk = hv / (HV / HK);
  const uint32_t t0 = c * kC;

  const uint8_t* dn =
      done + (static_cast<size_t>(hv) * (DV / kS2Cols) + 2u * blockIdx.z) * n_chunks + c;
  const bool done0 = __ldg(dn) != 0u;
  const bool done1 = __ldg(dn + n_chunks) != 0u;
  if (done0 && done1) return;

  const uint32_t i0 = 16u * warp + g;
  uint32_t pf_hi[kC / 16u][4];
  uint32_t pf_lo[kC / 16u][4];
  {
    float sacc[kC / 8u][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < kC / 8u; ++nt) {
      sacc[nt][0] = 0.0f;
      sacc[nt][1] = 0.0f;
      sacc[nt][2] = 0.0f;
      sacc[nt][3] = 0.0f;
    }
    // Pass 1: Q_hi @ K_lo^T (R15-M1: lo passes first, * 2^-11, then Q_hi @ K_hi^T)
    for (uint32_t idx = tid; idx < kC * DK / 4u; idx += 128u) {
      const uint32_t j = idx / (DK / 4u);
      const uint32_t d = (idx - j * (DK / 4u)) * 4u;
      const uint32_t t = t0 + j;
      st_h4_hi(&s_q[j * WS + d],
               ld_f4_masked(Q, static_cast<size_t>(t) * q_stride_t + hk * DK + d, t < T));
      st_h4_lo(&s_b[j * WS + d],
               ld_f4_masked(K, static_cast<size_t>(t) * k_stride_t + hk * DK + d, t < T));
    }
    if (tid < kC) s_gc[tid] = __ldg(gcum + static_cast<size_t>(hv) * tpad + t0 + tid);
    __syncthreads();
    mma_q_b_pass<DK, kC / 8u>(sacc, s_q, s_b, WS, i0, g, tq);
    __syncthreads();
    // Pass 2: Q_lo @ K_hi^T
    for (uint32_t idx = tid; idx < kC * DK / 4u; idx += 128u) {
      const uint32_t j = idx / (DK / 4u);
      const uint32_t d = (idx - j * (DK / 4u)) * 4u;
      const uint32_t t = t0 + j;
      st_h4_lo(&s_q[j * WS + d],
               ld_f4_masked(Q, static_cast<size_t>(t) * q_stride_t + hk * DK + d, t < T));
      st_h4_hi(&s_b[j * WS + d],
               ld_f4_masked(K, static_cast<size_t>(t) * k_stride_t + hk * DK + d, t < T));
    }
    __syncthreads();
    mma_q_b_pass<DK, kC / 8u>(sacc, s_q, s_b, WS, i0, g, tq);
#pragma unroll
    for (uint32_t nt = 0u; nt < kC / 8u; ++nt) {
      sacc[nt][0] *= kLoInv;
      sacc[nt][1] *= kLoInv;
      sacc[nt][2] *= kLoInv;
      sacc[nt][3] *= kLoInv;
    }
    __syncthreads();
    // Pass 3: Q_hi @ K_hi^T (leaves Q_hi in s_q for Q_hi @ S_lo below)
    for (uint32_t idx = tid; idx < kC * DK / 4u; idx += 128u) {
      const uint32_t j = idx / (DK / 4u);
      const uint32_t d = (idx - j * (DK / 4u)) * 4u;
      const uint32_t t = t0 + j;
      st_h4_hi(&s_q[j * WS + d],
               ld_f4_masked(Q, static_cast<size_t>(t) * q_stride_t + hk * DK + d, t < T));
    }
    __syncthreads();
    mma_q_b_pass<DK, kC / 8u>(sacc, s_q, s_b, WS, i0, g, tq);

    const double gi0 = s_gc[i0];
    const double gi1 = s_gc[i0 + 8u];
    float p[kC / 8u][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < kC / 8u; ++nt) {
      const uint32_t j = 8u * nt + 2u * tq;
      const double gj0 = s_gc[j];
      const double gj1 = s_gc[j + 1u];
      p[nt][0] = (j <= i0) ? expf(static_cast<float>(gi0 - gj0)) * sacc[nt][0] : 0.0f;
      p[nt][1] = (j + 1u <= i0) ? expf(static_cast<float>(gi0 - gj1)) * sacc[nt][1] : 0.0f;
      p[nt][2] = (j <= i0 + 8u) ? expf(static_cast<float>(gi1 - gj0)) * sacc[nt][2] : 0.0f;
      p[nt][3] = (j + 1u <= i0 + 8u) ? expf(static_cast<float>(gi1 - gj1)) * sacc[nt][3] : 0.0f;
    }
#pragma unroll
    for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
      pf_hi[kk][0] = pack_h2_hi(p[2u * kk][0], p[2u * kk][1]);
      pf_hi[kk][1] = pack_h2_hi(p[2u * kk][2], p[2u * kk][3]);
      pf_hi[kk][2] = pack_h2_hi(p[2u * kk + 1u][0], p[2u * kk + 1u][1]);
      pf_hi[kk][3] = pack_h2_hi(p[2u * kk + 1u][2], p[2u * kk + 1u][3]);
      pf_lo[kk][0] = pack_h2_lo(p[2u * kk][0], p[2u * kk][1]);
      pf_lo[kk][1] = pack_h2_lo(p[2u * kk][2], p[2u * kk][3]);
      pf_lo[kk][2] = pack_h2_lo(p[2u * kk + 1u][0], p[2u * kk + 1u][1]);
      pf_lo[kk][3] = pack_h2_lo(p[2u * kk + 1u][2], p[2u * kk + 1u][3]);
    }
  }
  __syncthreads();  // K reads done before S_lo overwrites s_b

  // 3-term Ozaki-2 Q @ S_c: 2^-11 (Q_hi @ S_lo + Q_lo @ S_hi) + Q_hi @ S_hi (s_q holds Q_hi).
  // Mask every scratch load for any 32-col tile already rewound in Stage 2 (done0/done1) so Stage 3
  // never reads unwritten sc_hi/sc_lo or unrewritten uv slots after an early Stage-2 exit (R9-M1).
  const size_t sc_off = ((static_cast<size_t>(hv) * n_chunks + c) * DV + v0) * DK;
  for (uint32_t idx = tid; idx < kS3Cols * DK / 8u; idx += 128u) {
    const uint32_t n = idx / (DK / 8u);
    const uint32_t d8 = idx - n * (DK / 8u);
    const bool skip = (n < kS2Cols) ? done0 : done1;
    *reinterpret_cast<uint4*>(&s_b[n * WS + d8 * 8u]) =
        skip ? make_uint4(0u, 0u, 0u, 0u)
             : __ldg(reinterpret_cast<const uint4*>(sc_lo + sc_off + static_cast<size_t>(n) * DK +
                                                    d8 * 8u));
  }
  const float* vsrc = uv + (static_cast<size_t>(hv) * tpad + t0) * DV + v0;
  for (uint32_t idx = tid; idx < kC * kS3Cols / 4u; idx += 128u) {
    const uint32_t j = idx / (kS3Cols / 4u);
    const uint32_t n = (idx - j * (kS3Cols / 4u)) * 4u;
    const bool skip = (n < kS2Cols) ? done0 : done1;
    const float4 x = ld_f4_masked(vsrc, static_cast<size_t>(j) * DV + n, !skip && (t0 + j < T));
    __half hi, lo;
    split_h(x.x, hi, lo);
    s_vn[n * kVS + j] = lo;
    split_h(x.y, hi, lo);
    s_vn[(n + 1u) * kVS + j] = lo;
    split_h(x.z, hi, lo);
    s_vn[(n + 2u) * kVS + j] = lo;
    split_h(x.w, hi, lo);
    s_vn[(n + 3u) * kVS + j] = lo;
  }
  __syncthreads();

  float oacc[NT][4];
#pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) {
    oacc[nt][0] = 0.0f;
    oacc[nt][1] = 0.0f;
    oacc[nt][2] = 0.0f;
    oacc[nt][3] = 0.0f;
  }
  mma_q_b_pass<DK, NT>(oacc, s_q, s_b, WS, i0, g, tq);  // Q_hi @ S_lo
  __syncthreads();
  for (uint32_t idx = tid; idx < kC * DK / 4u; idx += 128u) {
    const uint32_t j = idx / (DK / 4u);
    const uint32_t d = (idx - j * (DK / 4u)) * 4u;
    const uint32_t t = t0 + j;
    st_h4_lo(&s_q[j * WS + d],
             ld_f4_masked(Q, static_cast<size_t>(t) * q_stride_t + hk * DK + d, t < T));
  }
  for (uint32_t idx = tid; idx < kS3Cols * DK / 8u; idx += 128u) {
    const uint32_t n = idx / (DK / 8u);
    const uint32_t d8 = idx - n * (DK / 8u);
    const bool skip = (n < kS2Cols) ? done0 : done1;
    *reinterpret_cast<uint4*>(&s_b[n * WS + d8 * 8u]) =
        skip ? make_uint4(0u, 0u, 0u, 0u)
             : __ldg(reinterpret_cast<const uint4*>(sc_hi + sc_off + static_cast<size_t>(n) * DK +
                                                    d8 * 8u));
  }
  __syncthreads();
  mma_q_b_pass<DK, NT>(oacc, s_q, s_b, WS, i0, g, tq);  // Q_lo @ S_hi
#pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) {
    oacc[nt][0] *= kLoInv;
    oacc[nt][1] *= kLoInv;
    oacc[nt][2] *= kLoInv;
    oacc[nt][3] *= kLoInv;
  }
  __syncthreads();
  for (uint32_t idx = tid; idx < kC * DK / 4u; idx += 128u) {
    const uint32_t j = idx / (DK / 4u);
    const uint32_t d = (idx - j * (DK / 4u)) * 4u;
    const uint32_t t = t0 + j;
    st_h4_hi(&s_q[j * WS + d],
             ld_f4_masked(Q, static_cast<size_t>(t) * q_stride_t + hk * DK + d, t < T));
  }
  __syncthreads();
  mma_q_b_pass<DK, NT>(oacc, s_q, s_b, WS, i0, g, tq);  // Q_hi @ S_hi

  const float e0 = expf(static_cast<float>(s_gc[i0]));
  const float e1 = expf(static_cast<float>(s_gc[i0 + 8u]));
  // 3-term Ozaki-2 P @ V_new into zero-initialized pacc, then fmaf(oacc, e, pacc) (R17-B1: never seed oacc into MMA).
  float pacc[NT][4];
#pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) {
    pacc[nt][0] = 0.0f;
    pacc[nt][1] = 0.0f;
    pacc[nt][2] = 0.0f;
    pacc[nt][3] = 0.0f;
  }
#pragma unroll
  for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
#pragma unroll
    for (uint32_t nt = 0u; nt < NT; ++nt) {
      const __half* vb = s_vn + (8u * nt + g) * kVS + 16u * kk + 2u * tq;
      mma_f16(pacc[nt], pf_hi[kk][0], pf_hi[kk][1], pf_hi[kk][2], pf_hi[kk][3], ld_u32(vb),
              ld_u32(vb + 8u));
    }
  }
  __syncthreads();
  for (uint32_t idx = tid; idx < kC * kS3Cols / 4u; idx += 128u) {
    const uint32_t j = idx / (kS3Cols / 4u);
    const uint32_t n = (idx - j * (kS3Cols / 4u)) * 4u;
    const bool skip = (n < kS2Cols) ? done0 : done1;
    const float4 x = ld_f4_masked(vsrc, static_cast<size_t>(j) * DV + n, !skip && (t0 + j < T));
    s_vn[n * kVS + j] = f32_to_h_hi(x.x);
    s_vn[(n + 1u) * kVS + j] = f32_to_h_hi(x.y);
    s_vn[(n + 2u) * kVS + j] = f32_to_h_hi(x.z);
    s_vn[(n + 3u) * kVS + j] = f32_to_h_hi(x.w);
  }
  __syncthreads();
#pragma unroll
  for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
#pragma unroll
    for (uint32_t nt = 0u; nt < NT; ++nt) {
      const __half* vb = s_vn + (8u * nt + g) * kVS + 16u * kk + 2u * tq;
      mma_f16(pacc[nt], pf_lo[kk][0], pf_lo[kk][1], pf_lo[kk][2], pf_lo[kk][3], ld_u32(vb),
              ld_u32(vb + 8u));
    }
  }
#pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) {
    pacc[nt][0] *= kLoInv;
    pacc[nt][1] *= kLoInv;
    pacc[nt][2] *= kLoInv;
    pacc[nt][3] *= kLoInv;
  }
#pragma unroll
  for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
#pragma unroll
    for (uint32_t nt = 0u; nt < NT; ++nt) {
      const __half* vb = s_vn + (8u * nt + g) * kVS + 16u * kk + 2u * tq;
      mma_f16(pacc[nt], pf_hi[kk][0], pf_hi[kk][1], pf_hi[kk][2], pf_hi[kk][3], ld_u32(vb),
              ld_u32(vb + 8u));
    }
  }
#pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) {
    oacc[nt][0] = fmaf(oacc[nt][0], e0, pacc[nt][0]);
    oacc[nt][1] = fmaf(oacc[nt][1], e0, pacc[nt][1]);
    oacc[nt][2] = fmaf(oacc[nt][2], e1, pacc[nt][2]);
    oacc[nt][3] = fmaf(oacc[nt][3], e1, pacc[nt][3]);
  }

  const uint32_t ta = t0 + i0;
  const uint32_t tb = ta + 8u;
#pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) {
    const uint32_t cl = v0 + 8u * nt + 2u * tq;
    if (nt < NT / 2u ? done0 : done1) continue;
    if (ta < T) {
      *reinterpret_cast<float2*>(Y + (static_cast<size_t>(ta) * HV + hv) * DV + cl) =
          make_float2(oacc[nt][0], oacc[nt][1]);
    }
    if (tb < T) {
      *reinterpret_cast<float2*>(Y + (static_cast<size_t>(tb) * HV + hv) * DV + cl) =
          make_float2(oacc[nt][2], oacc[nt][3]);
    }
  }
}

// =============================================================================
// Launch wrappers
// =============================================================================
template <uint32_t DK>
static cudaError_t launch_gdn_chunk_wy_dk(const float* Q, const float* K, const float* V,
                                          const float* G, const float* B, float* state, float* Y,
                                          const GdnChunkScratch& s, uint32_t T, uint32_t HK,
                                          uint32_t HV, uint32_t DV, uint32_t q_stride_t,
                                          uint32_t k_stride_t, uint32_t v_stride_t,
                                          cudaStream_t stream) {
  const uint32_t n_chunks = (T + kC - 1u) / kC;
  const size_t tpad = static_cast<size_t>(n_chunks) * kC;
  const size_t w_plane = static_cast<size_t>(HV) * tpad * DK;
  const size_t sc_plane = static_cast<size_t>(HV) * n_chunks * DV * DK;
  __half* w_hi = reinterpret_cast<__half*>(s.w_h);
  __half* w_lo = w_hi + w_plane;
  __half* sc_hi = reinterpret_cast<__half*>(s.sc_h);
  __half* sc_lo = sc_hi + sc_plane;
  k_gdn_chunk_wy_prep<DK><<<dim3(n_chunks, HV), dim3(128u), 0, stream>>>(
      Q, K, V, G, B, s.gcum, s.uv, w_hi, s.norms, s.flag, T, HK, HV, DV, q_stride_t, k_stride_t,
      v_stride_t);
  cudaError_t err = cudaPeekAtLastError();
  if (err != cudaSuccess) return err;
  k_gdn_chunk_state_scan<DK><<<dim3(HV, DV / kS2Cols), dim3(128u), 0, stream>>>(
      Q, K, V, G, B, s.gcum, w_hi, w_lo, s.norms, s.flag, s.uv, sc_hi, sc_lo, s.done, state, Y, T,
      n_chunks, HK, HV, DV, q_stride_t, k_stride_t, v_stride_t);
  err = cudaPeekAtLastError();
  if (err != cudaSuccess) return err;
  k_gdn_chunk_output<DK><<<dim3(n_chunks, HV, DV / kS3Cols), dim3(128u), 0, stream>>>(
      Q, K, s.gcum, s.uv, sc_hi, sc_lo, s.done, Y, T, HK, HV, DV, q_stride_t, k_stride_t);
  return cudaPeekAtLastError();
}

// Per-device sm_80+ & loaded-image capability probe (`wave2ff::probe_sm80_mma_impl`: cc_major >= 8 before
// cudaFuncGetAttributes, then ptxVersion >= 80 AND binaryVersion >= 80; guards sm_75 PTX-JIT onto SM89).
// Query errors propagate without clearing sticky async failures and never poison the per-device cache.
static cudaError_t gdn_chunk_device_ok(bool* out_ok) {
  int dev = 0;
  const cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  static std::atomic<int> cache[64];
  return static_cast<cudaError_t>(wave2ff::probe_sm80_mma_impl(
      dev, cache,
      [](int d, int* major) -> int {
        return static_cast<int>(
            cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, d));
      },
      [](int* ptx_ver, int* bin_ver) -> int {
        cudaFuncAttributes fa{};
        const cudaError_t e = cudaFuncGetAttributes(&fa, k_gdn_chunk_state_scan<64u>);
        if (e != cudaSuccess) return static_cast<int>(e);
        *ptx_ver = fa.ptxVersion;
        *bin_ver = fa.binaryVersion;
        return 0;
      },
      out_ok));
}
#endif  // ERALLM_GDN_CHUNK_WY_MMA_ENABLED

// Opt-in input (`ERALLM_CUDA_GDN_CHUNK_PF`, withdrawn at engine init) arrives explicitly from the engine's
// `kernel_env`: no env read here. An opt-in on a build without the WY MMA kernels fails instead of running FP32.
cudaError_t gdn_chunk_runtime_ready(bool opted_in, bool* out_ready) {
  if (out_ready == nullptr) return cudaErrorInvalidValue;
  bool log_unsupported = false;
  const int rc = wave2ff::require_sm80_opt_in(
      opted_in,
      [](bool* ok) -> int {
#if ERALLM_GDN_CHUNK_WY_MMA_ENABLED
        return static_cast<int>(gdn_chunk_device_ok(ok));
#else
        *ok = false;  // WY MMA kernels compiled out (sm_75 build)
        return 0;
#endif
      },
      out_ready, &log_unsupported);
  if (log_unsupported) {
    std::fprintf(stderr,
                 "[erallm-cuda] ERALLM_CUDA_GDN_CHUNK_PF=1 requires SM80+ GPU and kernel image; no "
                 "silent fallback\n");
  }
  return static_cast<cudaError_t>(rc);
}

cudaError_t launch_gdn_prefill_dispatch(bool chunk_opted_in, const float* Q, const float* K,
                                        const float* V, const float* G, const float* B,
                                        float* state, float* Y, const GdnChunkScratch& scratch,
                                        uint32_t T, uint32_t HK, uint32_t HV, uint32_t DK,
                                        uint32_t DV, uint32_t q_stride_t, uint32_t k_stride_t,
                                        uint32_t v_stride_t, cudaStream_t stream) {
  int route = wave2ff::GDN_ROUTE_FP32;
  bool bad_args = false;
  const int rc = wave2ff::gdn_dispatch_route(
      chunk_opted_in, erallm::gdn_chunk_shape_eligible(T, HK, HV, DK, DV),
      wave2ff::gdn_chunk_args_aligned(Q, K, V, G, B, state, Y, q_stride_t, k_stride_t, v_stride_t),
      wave2ff::gdn_chunk_scratch_ok(scratch, T),
      [chunk_opted_in](bool* ready) {
        return static_cast<int>(gdn_chunk_runtime_ready(chunk_opted_in, ready));
      },
      &route, &bad_args);
  if (bad_args) {
    std::fprintf(
        stderr,
        "[erallm-cuda] ERALLM_CUDA_GDN_CHUNK_PF=1: T=%u needs 16B-aligned Q/K/V/Y & uv/w_h/sc_h, "
        "aligned non-null G/B/state & scratch, and strides %% 4 == 0; no silent fallback\n",
        T);
  }
  if (rc != 0) return static_cast<cudaError_t>(rc);
  if (route == wave2ff::GDN_ROUTE_FP32) {
    return launch_gdn_prefill_stateful_fp32(Q, K, V, G, B, state, Y, T, HK, HV, DK, DV, q_stride_t,
                                            k_stride_t, v_stride_t, stream);
  }
#if ERALLM_GDN_CHUNK_WY_MMA_ENABLED
  if (DK == 64u) {
    return launch_gdn_chunk_wy_dk<64u>(Q, K, V, G, B, state, Y, scratch, T, HK, HV, DV, q_stride_t,
                                       k_stride_t, v_stride_t, stream);
  }
  return launch_gdn_chunk_wy_dk<128u>(Q, K, V, G, B, state, Y, scratch, T, HK, HV, DV, q_stride_t,
                                      k_stride_t, v_stride_t, stream);
#else
  return cudaErrorUnsupportedPtxVersion;  // unreachable: gdn_chunk_runtime_ready rejects this build
#endif
}

}  // namespace q4pre
