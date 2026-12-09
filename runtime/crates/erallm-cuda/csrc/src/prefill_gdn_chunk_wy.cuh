// Helpers + Stage-1 kernel for Pure-CUDA Chunk-64 WY Ozaki-2 Tensor-Core GDN Prefill (sm_80+, 0 spills, 0 stack).
// Splits every FP32 operand x into (hi, lo) = (half(x), half(x - hi)) (~22-bit mantissa) and evaluates
// 3-term Tensor-Core products A_hi B_hi + A_hi B_lo + A_lo B_hi in FP32 accumulators, guarded by a
// per-call contractivity + spectral-L2 + FMA/decay error bound (`kErrTol = 1.0e-3 < 2e-3`) with
// all-or-nothing rewind to untouched `S_0`. Bounds each eligible single-launch call (`pos == 0,
// n_tokens <= MAX_PREFILL_CHUNK`); not bit-exact across separate resumed calls (use default `=0`).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace q4pre {
namespace gdn_ck {

constexpr uint32_t kC = 64u;          // chunk length
constexpr uint32_t kVS = kC + 8u;     // fp16 row stride for [col][chunk-row] transposed tiles
constexpr uint32_t kKTS = kC + 2u;    // fp16 row stride for Kd^T [dk][chunk-row] (odd word stride)
constexpr uint32_t kS2Cols = 32u;     // Stage 2 DV tile width (4 n-tiles of 8)
constexpr uint32_t kS3Cols = 64u;     // Stage 3 DV tile width (8 n-tiles of 8)
constexpr uint32_t kNormStride = 4u;  // Stage-1 norms per (hv, chunk): {q2, k2, w2, kd_frob}

// Operand envelope matched to real L2-normalized GDN prefill (||Q||_2 <= 1, ||K||_2 <= 1.005,
// beta in [0, 1], |V|/|U|/|W|/|S|/|V_new| <= 64): keeps Ozaki-2 hi/lo well inside finite FP16 and
// caps single-step FP32 ULP at <= 7.6e-6 (6.1e-5 on Y), preventing rounding-midpoint amplification.
constexpr float kMaxOp = 64.0f;
constexpr float kMaxK2Sq = 1.010025f;  // (1.005)^2
constexpr float kMaxQ2Sq = 1.0f;
// Rigorous per-tile error budget (strictly below 2e-3 parity tolerance with 1e-3 headroom).
constexpr float kErrTol = 1.0e-3f;

__device__ __forceinline__ bool out_of(float x, float lim) {
  return !(fabsf(x) <= lim);  // true for |x| > lim and for NaN / inf
}

// Universal Higham upper bound on |a.b - (a_hi.b_hi + 2^-11 (a_hi.b_lo + a_lo.b_hi))| for length <= 128
// under ANY PTX MMA accumulation order, ANY rounding mode (RNE or RZ/truncation, u <= 2^-23), and EITHER
// IEEE FP16 subnormals OR FTZ (R15-M1 + R16-M1):
// gamma_128(u=2^-23) = 1.526e-5 + Ozaki-2 split 3.01*2^-22 = 7.18e-7 -> 1.65e-5 covers all orders/modes,
// plus FTZ/cross terms 2*2^-25*sqrt(128)*(||a||+||b||) < 7e-7*(||a||+||b||) and min(1.01*||a||||b||, 5e-7).
__device__ __forceinline__ float oz_err(float a2, float b2) {
  if (a2 == 0.0f || b2 == 0.0f) return 0.0f;
  return 1.65e-5f * a2 * b2 + 7.0e-7f * (a2 + b2) + fminf(1.01f * a2 * b2, 5.0e-7f);
}

constexpr float kF16MinNorm = 6.103515625e-5f;  // 2^-14: smallest positive normal FP16
constexpr float kLoScale = 2048.0f;      // 2^11: lifts residuals into normal FP16 down to 2^-25
constexpr float kLoInv = 4.8828125e-4f;  // 2^-11: exact power-of-two inverse scale

__device__ __forceinline__ __half f32_to_h_hi(float x) {
  return (fabsf(x) < kF16MinNorm) ? __float2half_rn(0.0f) : __float2half_rn(x);
}

__device__ __forceinline__ __half f32_to_h_lo(float x, __half hi) {
  return __float2half_rn((x - __half2float(hi)) * kLoScale);
}

__device__ __forceinline__ void split_h(float x, __half& hi, __half& lo) {
  hi = f32_to_h_hi(x);
  lo = f32_to_h_lo(x, hi);
}

__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                        uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
  // Pre-SM80 device pass (e.g. CUDA_ARCH=native on SM75): unreachable because host dispatch gates
  // on gdn_chunk_device_ok() (cc_major >= 8).
  (void)d;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  __trap();
#else
  (void)d;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
#endif
}

__device__ __forceinline__ uint32_t ld_u32(const __half* p) {
  return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t pack_h2_raw(__half a, __half b) {
  const __half2 h = __halves2half2(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2_hi(float a, float b) {
  return pack_h2_raw(f32_to_h_hi(a), f32_to_h_hi(b));
}

__device__ __forceinline__ uint32_t pack_h2_lo(float a, float b) {
  const __half ha = f32_to_h_hi(a);
  const __half hb = f32_to_h_hi(b);
  return pack_h2_raw(f32_to_h_lo(a, ha), f32_to_h_lo(b, hb));
}

// Masked vector loads: pointer arithmetic `base + off` occurs strictly inside the valid branch (R11-M1).
__device__ __forceinline__ float4 ld_f4_masked(const float* base, size_t off, bool ok) {
  return ok ? __ldg(reinterpret_cast<const float4*>(base + off))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// Coherent aligned load for addresses mutated earlier in the same kernel (never uses read-only __ldg).
__device__ __forceinline__ float4 ld_f4_masked_rw(const float* base, size_t off, bool ok) {
  return ok ? *reinterpret_cast<const float4*>(base + off) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ void st_h4_hi(__half* dst, float4 v) {
  __half2* d2 = reinterpret_cast<__half2*>(dst);
  d2[0] = __halves2half2(f32_to_h_hi(v.x), f32_to_h_hi(v.y));
  d2[1] = __halves2half2(f32_to_h_hi(v.z), f32_to_h_hi(v.w));
}

__device__ __forceinline__ void st_h4_lo(__half* dst, float4 v) {
  const __half hx = f32_to_h_hi(v.x);
  const __half hy = f32_to_h_hi(v.y);
  const __half hz = f32_to_h_hi(v.z);
  const __half hw = f32_to_h_hi(v.w);
  __half2* d2 = reinterpret_cast<__half2*>(dst);
  d2[0] = __halves2half2(f32_to_h_lo(v.x, hx), f32_to_h_lo(v.y, hy));
  d2[1] = __halves2half2(f32_to_h_lo(v.z, hz), f32_to_h_lo(v.w, hw));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (uint32_t m = 16u; m > 0u; m >>= 1u) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (uint32_t m = 16u; m > 0u; m >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
  return v;
}

template <uint32_t DK>
__device__ __forceinline__ void mma_w_s_pass(float (&vacc)[kS2Cols / 8u][4], const __half* s_w,
                                             const __half* s_st, uint32_t WS, uint32_t warp,
                                             uint32_t g, uint32_t tq) {
  constexpr uint32_t NT = kS2Cols / 8u;
  const __half* wa = s_w + (16u * warp + g) * WS + 2u * tq;
#pragma unroll
  for (uint32_t ks = 0u; ks < DK / 16u; ++ks) {
    const uint32_t a0 = ld_u32(wa + 16u * ks);
    const uint32_t a1 = ld_u32(wa + 8u * WS + 16u * ks);
    const uint32_t a2 = ld_u32(wa + 16u * ks + 8u);
    const uint32_t a3 = ld_u32(wa + 8u * WS + 16u * ks + 8u);
#pragma unroll
    for (uint32_t nt = 0u; nt < NT; ++nt) {
      const __half* sb = s_st + (8u * nt + g) * WS + 16u * ks + 2u * tq;
      mma_f16(vacc[nt], a0, a1, a2, a3, ld_u32(sb), ld_u32(sb + 8u));
    }
  }
}

template <uint32_t DK>
__device__ __forceinline__ void mma_kd_vn_pass_m(float (&dacc)[kS2Cols / 8u][4],
                                                 const __half* s_kdt, const __half* s_vn,
                                                 uint32_t warp, uint32_t m, uint32_t g,
                                                 uint32_t tq) {
  constexpr uint32_t MT = DK / 64u;
  constexpr uint32_t NT = kS2Cols / 8u;
  const __half* ka_base = s_kdt + (16u * (warp * MT + m) + g) * kKTS + 2u * tq;
#pragma unroll
  for (uint32_t ks = 0u; ks < kC / 16u; ++ks) {
    const uint32_t a0 = ld_u32(ka_base + 16u * ks);
    const uint32_t a1 = ld_u32(ka_base + 8u * kKTS + 16u * ks);
    const uint32_t a2 = ld_u32(ka_base + 16u * ks + 8u);
    const uint32_t a3 = ld_u32(ka_base + 8u * kKTS + 16u * ks + 8u);
#pragma unroll
    for (uint32_t nt = 0u; nt < NT; ++nt) {
      const __half* vb = s_vn + (8u * nt + g) * kVS + 16u * ks + 2u * tq;
      mma_f16(dacc[nt], a0, a1, a2, a3, ld_u32(vb), ld_u32(vb + 8u));
    }
  }
}

template <uint32_t DK, uint32_t NT>
__device__ __forceinline__ void mma_q_b_pass(float (&acc)[NT][4], const __half* s_q,
                                             const __half* s_b, uint32_t WS, uint32_t i0,
                                             uint32_t g, uint32_t tq) {
  const __half* qa = s_q + i0 * WS + 2u * tq;
#pragma unroll
  for (uint32_t ks = 0u; ks < DK / 16u; ++ks) {
    const uint32_t a0 = ld_u32(qa + 16u * ks);
    const uint32_t a1 = ld_u32(qa + 8u * WS + 16u * ks);
    const uint32_t a2 = ld_u32(qa + 16u * ks + 8u);
    const uint32_t a3 = ld_u32(qa + 8u * WS + 16u * ks + 8u);
#pragma unroll
    for (uint32_t nt = 0u; nt < NT; ++nt) {
      const __half* sb = s_b + (8u * nt + g) * WS + 16u * ks + 2u * tq;
      mma_f16(acc[nt], a0, a1, a2, a3, ld_u32(sb), ld_u32(sb + 8u));
    }
  }
}

// Exact FP32 fallback matching `k_gdn_prefill_stateful_fp32` (and the Wave 6D warp-only kernel, `wave6d_gdn_core.cu`)
// 8-group reduction tree ((w0 + w1) + w2) + w3 for tokens [t0, t1) of one (hv, 32-col tile).
// Run by one warp: lane owns column `col`, state in s_s[d * 32 + lane].
template <uint32_t DK>
__device__ __forceinline__ void gdn_tile_fp32_exact(
    float* s_s, const float* __restrict__ Q, const float* __restrict__ K,
    const float* __restrict__ V, const float* __restrict__ G, const float* __restrict__ Bt,
    float* __restrict__ Y, uint32_t t0, uint32_t t1, uint32_t hv, uint32_t hk, uint32_t HV,
    uint32_t DV, uint32_t col, uint32_t lane, uint32_t q_stride_t, uint32_t k_stride_t,
    uint32_t v_stride_t) {
  constexpr uint32_t K_PER_GRP = DK >> 3u;
  for (uint32_t t = t0; t < t1; ++t) {
    const float gt = __ldg(G + static_cast<size_t>(t) * HV + hv);
    const float bt = __ldg(Bt + static_cast<size_t>(t) * HV + hv);
    const float* kt = K + static_cast<size_t>(t) * k_stride_t + hk * DK;
    const float* qt = Q + static_cast<size_t>(t) * q_stride_t + hk * DK;
    float wkv[4];
#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
      float p0 = 0.0f, p1 = 0.0f;
      const uint32_t b0 = (2u * w) * K_PER_GRP;
      const uint32_t b1 = b0 + K_PER_GRP;
      for (uint32_t i = 0u; i < K_PER_GRP; ++i) {
        const float sv = s_s[(b0 + i) * kS2Cols + lane] * gt;
        s_s[(b0 + i) * kS2Cols + lane] = sv;
        p0 = fmaf(sv, __ldg(kt + b0 + i), p0);
      }
      for (uint32_t i = 0u; i < K_PER_GRP; ++i) {
        const float sv = s_s[(b1 + i) * kS2Cols + lane] * gt;
        s_s[(b1 + i) * kS2Cols + lane] = sv;
        p1 = fmaf(sv, __ldg(kt + b1 + i), p1);
      }
      wkv[w] = p0 + p1;
    }
    const float kv = ((wkv[0] + wkv[1]) + wkv[2]) + wkv[3];
    const float delta = (__ldg(V + static_cast<size_t>(t) * v_stride_t + hv * DV + col) - kv) * bt;
    float wy[4];
#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
      float p0 = 0.0f, p1 = 0.0f;
      const uint32_t b0 = (2u * w) * K_PER_GRP;
      const uint32_t b1 = b0 + K_PER_GRP;
      for (uint32_t i = 0u; i < K_PER_GRP; ++i) {
        const float sv = fmaf(__ldg(kt + b0 + i), delta, s_s[(b0 + i) * kS2Cols + lane]);
        s_s[(b0 + i) * kS2Cols + lane] = sv;
        p0 = fmaf(sv, __ldg(qt + b0 + i), p0);
      }
      for (uint32_t i = 0u; i < K_PER_GRP; ++i) {
        const float sv = fmaf(__ldg(kt + b1 + i), delta, s_s[(b1 + i) * kS2Cols + lane]);
        s_s[(b1 + i) * kS2Cols + lane] = sv;
        p1 = fmaf(sv, __ldg(qt + b1 + i), p1);
      }
      wy[w] = p0 + p1;
    }
    Y[(static_cast<size_t>(t) * HV + hv) * DV + col] = ((wy[0] + wy[1]) + wy[2]) + wy[3];
  }
}

}  // namespace gdn_ck

// -----------------------------------------------------------------------------
// Stage 1: per (chunk, hv) monotonic gcum + exact FP32 (I + A)^-1 WY solve + Ozaki-2 W_hi/W_lo + norms.
// Grid: (n_chunks, HV), Block: 128. Smem: union{K[64][DK+1], A[64][65]} fp32 + metadata (~34.25 KiB).
// -----------------------------------------------------------------------------
template <uint32_t DK>
__global__ __launch_bounds__(128, 2) void k_gdn_chunk_wy_prep(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ G, const float* __restrict__ Bt,
    double* __restrict__ gcum,   // [HV, Tpad] FP64 log-decay cumsum (no FP32 absorption)
    float* __restrict__ uv,      // [HV, Tpad, DV] (U)
    __half* __restrict__ w_hl,   // [2, HV, Tpad, DK] (W_hi followed by W_lo)
    float* __restrict__ norms,   // [HV, n_chunks, 4]: {q2, k2, w2, kd_frob}
    uint8_t* __restrict__ flag,  // [HV, n_chunks] FP32-fallback chunk flag
    uint32_t T, uint32_t HK, uint32_t HV, uint32_t DV, uint32_t q_stride_t, uint32_t k_stride_t,
    uint32_t v_stride_t) {
  using namespace gdn_ck;
  constexpr uint32_t KS = DK + 1u;
  constexpr uint32_t SMEM_F = (kC * KS > kC * (kC + 1u)) ? (kC * KS) : (kC * (kC + 1u));
  __shared__ float s_buf[SMEM_F];  // K[64][DK+1], later A[64][65]
  __shared__ double s_gc[kC];
  __shared__ float s_b[kC];
  __shared__ float s_bw[kC];
  __shared__ float s_q2[kC];
  __shared__ float s_k2[kC];
  __shared__ float s_w2[kC];

  const uint32_t c = blockIdx.x;
  const uint32_t hv = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t hk = hv / (HV / HK);
  const uint32_t t0 = c * kC;
  const uint32_t c_len = min(kC, T - t0);
  const uint32_t tpad = gridDim.x * kC;
  bool bad = false;

  if (tid < kC) {
    s_q2[tid] = 0.0f;
    s_k2[tid] = 0.0f;
    s_w2[tid] = 0.0f;
    const uint32_t t = t0 + tid;
    const float gv = (t < T) ? __ldg(G + static_cast<size_t>(t) * HV + hv) : 1.0f;
    bad = bad || !(gv >= 1e-30f && gv <= 1.0f);
    s_gc[tid] = (t < T) ? log(static_cast<double>(fmaxf(gv, 1e-30f))) : 0.0;
  } else {
    const uint32_t i = tid - 64u;
    const uint32_t t = t0 + i;
    const float bv = (t < T) ? __ldg(Bt + static_cast<size_t>(t) * HV + hv) : 0.0f;
    s_b[i] = bv;
    bad = bad || !(bv >= 0.0f && bv <= 1.0f);
  }
  __syncthreads();

  // Sequential FP64 scan of non-positive logs guarantees s_gc[i] <= s_gc[j] <= 0 with ~1e-12 precision
  // even when early tokens decay by 1e-30 and later tokens decay by 1 - 2^-13 (R7-B1).
  if (tid == 0u) {
    double acc_g = 0.0;
    for (uint32_t i = 0u; i < kC; ++i) {
      acc_g += s_gc[i];
      s_gc[i] = acc_g;
    }
  }

  // Coalesced load of Q & K plus exact per-row ||Q||_2^2 and ||K||_2^2.
  constexpr uint32_t ROWS_PER_STEP = 128u / DK;
  const uint32_t row_sub = tid / DK;
  const uint32_t col_d = tid & (DK - 1u);
  for (uint32_t jj = 0u; jj < kC; jj += ROWS_PER_STEP) {
    const uint32_t j = jj + row_sub;
    const uint32_t t = t0 + j;
    const float kx =
        (t < T) ? __ldg(K + static_cast<size_t>(t) * k_stride_t + hk * DK + col_d) : 0.0f;
    const float qx =
        (t < T) ? __ldg(Q + static_cast<size_t>(t) * q_stride_t + hk * DK + col_d) : 0.0f;
    bad = bad || out_of(kx, kMaxOp) || out_of(qx, kMaxOp);
    s_buf[j * KS + col_d] = kx;
    const float wq = warp_sum(qx * qx);
    const float wk = warp_sum(kx * kx);
    if (lane == 0u) {
      atomicAdd(&s_q2[j], wq);
      atomicAdd(&s_k2[j], wk);
    }
  }
  __syncthreads();

  const double gl = s_gc[c_len - 1u];
  if (tid < kC) {
    s_bw[tid] = s_b[tid] * expf(static_cast<float>(s_gc[tid]));
    gcum[static_cast<size_t>(hv) * tpad + t0 + tid] = s_gc[tid];
    // L2-normalized Q/K + beta in [0,1] guarantee contractivity (beta*||k||^2 <= 1.01 < 2) and tiny ULP.
    if (tid < c_len) bad = bad || !(s_k2[tid] <= kMaxK2Sq) || !(s_q2[tid] <= kMaxQ2Sq);
  }

  // Gram K K^T in its own scope so acc[4][8] dies before forward substitution.
  {
    const uint32_t ti = tid >> 3u;
    const uint32_t tj = tid & 7u;
    float acc[4][8];
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
#pragma unroll
      for (uint32_t cc = 0u; cc < 8u; ++cc) acc[r][cc] = 0.0f;
    }
#pragma unroll 4
    for (uint32_t d = 0u; d < DK; ++d) {
      float kr[4];
      float kc[8];
#pragma unroll
      for (uint32_t r = 0u; r < 4u; ++r) kr[r] = s_buf[(4u * ti + r) * KS + d];
#pragma unroll
      for (uint32_t cc = 0u; cc < 8u; ++cc) kc[cc] = s_buf[(tj + 8u * cc) * KS + d];
#pragma unroll
      for (uint32_t r = 0u; r < 4u; ++r) {
#pragma unroll
        for (uint32_t cc = 0u; cc < 8u; ++cc) acc[r][cc] = fmaf(kr[r], kc[cc], acc[r][cc]);
      }
    }
    __syncthreads();
    float* s_a = s_buf;
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t i = 4u * ti + r;
#pragma unroll
      for (uint32_t cc = 0u; cc < 8u; ++cc) {
        const uint32_t j = tj + 8u * cc;
        s_a[i * (kC + 1u) + j] =
            (j < i) ? (s_b[i] * expf(static_cast<float>(s_gc[i] - s_gc[j])) * acc[r][cc]) : 0.0f;
      }
    }
  }
  __syncthreads();

  // Forward substitution: store each solved x[i] immediately so no extra 64-element buffers live.
  const float* s_a = s_buf;
  const size_t row0 = static_cast<size_t>(hv) * tpad + t0;
  const size_t w_plane = static_cast<size_t>(HV) * tpad * DK;
  for (uint32_t col = tid; col < DV + DK; col += 128u) {
    const bool is_u = col < DV;
    const float* src = is_u ? (V + static_cast<size_t>(hv) * DV + col)
                            : (K + static_cast<size_t>(hk) * DK + (col - DV));
    const size_t stride = is_u ? v_stride_t : k_stride_t;
    const float* fac = is_u ? s_b : s_bw;
    float x[kC];
#pragma unroll
    for (uint32_t i = 0u; i < kC; ++i) {
      const float raw = (t0 + i < T) ? __ldg(src + static_cast<size_t>(t0 + i) * stride) : 0.0f;
      if (is_u) bad = bad || out_of(raw, kMaxOp);
      float a = (t0 + i < T) ? fac[i] * raw : 0.0f;
#pragma unroll
      for (uint32_t j = 0u; j < i; ++j) a = fmaf(-s_a[i * (kC + 1u) + j], x[j], a);
      x[i] = a;
      bad = bad || out_of(a, kMaxOp);
      if (is_u) {
        uv[(row0 + static_cast<size_t>(i)) * DV + col] = a;
      } else {
        atomicAdd(&s_w2[i], a * a);
        __half hi, lo;
        split_h(a, hi, lo);
        const size_t off = (row0 + static_cast<size_t>(i)) * DK + (col - DV);
        w_hl[off] = hi;
        w_hl[w_plane + off] = lo;
      }
    }
  }
  const int any_bad = __syncthreads_or(bad ? 1 : 0);
  if (tid == 0u) {
    float q2 = 0.0f, k2 = 0.0f, w2 = 0.0f, kf_sq = 0.0f;
    for (uint32_t i = 0u; i < c_len; ++i) {
      q2 = fmaxf(q2, sqrtf(s_q2[i]));
      k2 = fmaxf(k2, sqrtf(s_k2[i]));
      w2 = fmaxf(w2, sqrtf(s_w2[i]));
      const float ef = expf(static_cast<float>(gl - s_gc[i]));
      kf_sq = fmaf(ef * ef, s_k2[i], kf_sq);
    }
    const float kd_frob = sqrtf(kf_sq);
    const bool p_bad = out_of(q2 * k2, kMaxOp) || out_of(w2, kMaxOp) || !isfinite(kd_frob);
    float* n_dst = norms + (static_cast<size_t>(hv) * gridDim.x + c) * kNormStride;
    n_dst[0] = q2;
    n_dst[1] = k2;
    n_dst[2] = w2;
    n_dst[3] = kd_frob;
    flag[static_cast<size_t>(hv) * gridDim.x + c] = (any_bad != 0 || p_bad) ? 1u : 0u;
  }
}

}  // namespace q4pre
