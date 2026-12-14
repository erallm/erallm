// Non-STQ dense linears (Recipe B): raw BF16 and affine-8b/g64 GEMV with FP32 activations, plus the small
// element-wise helpers of the BF16 prefill GEMM pair and the separate shared-expert path (`dense_any_gemv.cuh`).
// clang-format off
#include "dense_any_gemv.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
// clang-format on

namespace dnany {
namespace {

__device__ __forceinline__ float bf16_lo_f32(uint32_t v) {
  return __uint_as_float(v << 16u);
}
__device__ __forceinline__ float bf16_hi_f32(uint32_t v) {
  return __uint_as_float(v & 0xFFFF0000u);
}
__device__ __forceinline__ float bf16_u16_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16u);
}
// Round-to-nearest-even FP32 -> BF16 (NaN kept quiet).
__device__ __forceinline__ uint16_t f32_bf16_rn(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16u) | 0x0040u);
  }
  const uint32_t r = u + 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<uint16_t>(r >> 16u);
}

template <uint32_t MR>
__device__ __forceinline__ void accum8(const float* __restrict__ x, uint32_t ldx, uint32_t M,
                                       uint32_t k0, const float (&wf)[8], float (&acc)[MR]) {
#pragma unroll
  for (uint32_t m = 0u; m < MR; ++m) {
    if (m < M) {
      const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * ldx + k0);
      const float4 a = __ldg(xp);
      const float4 b = __ldg(xp + 1);
      float s = acc[m];
      s = fmaf(wf[0], a.x, s);
      s = fmaf(wf[1], a.y, s);
      s = fmaf(wf[2], a.z, s);
      s = fmaf(wf[3], a.w, s);
      s = fmaf(wf[4], b.x, s);
      s = fmaf(wf[5], b.y, s);
      s = fmaf(wf[6], b.z, s);
      s = fmaf(wf[7], b.w, s);
      acc[m] = s;
    }
  }
}

template <uint32_t MR>
__device__ __forceinline__ void reduce_store(float (&acc)[MR], float* __restrict__ y, uint32_t ldy,
                                             uint32_t M, uint32_t n, uint32_t lane) {
#pragma unroll
  for (uint32_t m = 0u; m < MR; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (lane == 0u && m < M) y[static_cast<size_t>(m) * ldy + n] = v;
  }
}

// One warp per output column `n` (8 columns per 256-thread block); lane `l` owns k8 = l, l + 32, ...
template <uint32_t MR>
__global__ __launch_bounds__(256) void k_bf16w_gemv_m(const float* __restrict__ x, uint32_t ldx,
                                                      const uint16_t* __restrict__ w,
                                                      float* __restrict__ y, uint32_t ldy,
                                                      uint32_t M, uint32_t K, uint32_t N) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t n = blockIdx.x * 8u + (threadIdx.x >> 5u);
  if (n >= N) return;
  const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);
  float acc[MR];
#pragma unroll
  for (uint32_t m = 0u; m < MR; ++m) acc[m] = 0.0f;
  const uint32_t k8_n = K >> 3u;
  for (uint32_t k8 = lane; k8 < k8_n; k8 += 32u) {
    const uint4 wv = __ldg(wr + k8);
    const float wf[8] = {bf16_lo_f32(wv.x), bf16_hi_f32(wv.x), bf16_lo_f32(wv.y),
                         bf16_hi_f32(wv.y), bf16_lo_f32(wv.z), bf16_hi_f32(wv.z),
                         bf16_lo_f32(wv.w), bf16_hi_f32(wv.w)};
    accum8<MR>(x, ldx, M, k8 << 3u, wf, acc);
  }
  reduce_store<MR>(acc, y, ldy, M, n, lane);
}

template <uint32_t MR>
__global__ __launch_bounds__(256) void k_a8w_gemv_m(const float* __restrict__ x, uint32_t ldx,
                                                    const uint32_t* __restrict__ w_u32,
                                                    const uint16_t* __restrict__ sc,
                                                    const uint16_t* __restrict__ bi,
                                                    float* __restrict__ y, uint32_t ldy, uint32_t M,
                                                    uint32_t K, uint32_t N) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t n = blockIdx.x * 8u + (threadIdx.x >> 5u);
  if (n >= N) return;
  const uint2* wr = reinterpret_cast<const uint2*>(w_u32 + static_cast<size_t>(n) * (K >> 2u));
  const uint32_t n_groups = K >> 6u;
  const uint16_t* scr = sc + static_cast<size_t>(n) * n_groups;
  const uint16_t* bir = bi + static_cast<size_t>(n) * n_groups;
  float acc[MR];
#pragma unroll
  for (uint32_t m = 0u; m < MR; ++m) acc[m] = 0.0f;
  const uint32_t k8_n = K >> 3u;
  for (uint32_t k8 = lane; k8 < k8_n; k8 += 32u) {
    const uint2 wv = __ldg(wr + k8);
    const uint32_t g = k8 >> 3u;  // 8 x 8 weights per 64-group
    const float s = bf16_u16_f32(__ldg(scr + g));
    const float b = bf16_u16_f32(__ldg(bir + g));
    const float wf[8] = {fmaf(static_cast<float>(wv.x & 0xFFu), s, b),
                         fmaf(static_cast<float>((wv.x >> 8u) & 0xFFu), s, b),
                         fmaf(static_cast<float>((wv.x >> 16u) & 0xFFu), s, b),
                         fmaf(static_cast<float>(wv.x >> 24u), s, b),
                         fmaf(static_cast<float>(wv.y & 0xFFu), s, b),
                         fmaf(static_cast<float>((wv.y >> 8u) & 0xFFu), s, b),
                         fmaf(static_cast<float>((wv.y >> 16u) & 0xFFu), s, b),
                         fmaf(static_cast<float>(wv.y >> 24u), s, b)};
    accum8<MR>(x, ldx, M, k8 << 3u, wf, acc);
  }
  reduce_store<MR>(acc, y, ldy, M, n, lane);
}

__global__ void k_split_bf16_hilo(const float* __restrict__ x, uint16_t* __restrict__ hi,
                                  uint16_t* __restrict__ lo, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float v = x[i];
    const uint16_t h = f32_bf16_rn(v);
    hi[i] = h;
    lo[i] = f32_bf16_rn(v - bf16_u16_f32(h));
  }
}

// In place: `gate` is the only pointer written, so the `__restrict__` contract holds (u never aliases gate).
__global__ void k_swiglu_inplace_f32(float* __restrict__ gate, const float* __restrict__ u,
                                     size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float gv = gate[i];
    gate[i] = (gv / (1.0f + expf(-gv))) * u[i];
  }
}

__global__ void k_add_scaled_rows(float* __restrict__ y, uint32_t ldy, const float* __restrict__ a,
                                  const float* __restrict__ w, uint32_t w_stride, uint32_t w_off,
                                  uint32_t D) {
  const uint32_t m = blockIdx.y;
  const float wt = w[static_cast<size_t>(m) * w_stride + w_off];
  for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < D; c += gridDim.x * blockDim.x) {
    float* yp = y + static_cast<size_t>(m) * ldy + c;
    *yp = fmaf(wt, a[static_cast<size_t>(m) * D + c], *yp);
  }
}

inline bool aligned(const void* p, uintptr_t a) {
  return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
}

inline unsigned grid_1d(size_t n) {
  const size_t b = (n + 255u) / 256u;
  return static_cast<unsigned>(b > 65535u ? 65535u : (b == 0u ? 1u : b));
}

template <class Launch>
cudaError_t for_row_chunks(uint32_t M, Launch&& launch) {
  for (uint32_t m0 = 0u; m0 < M; m0 += kMaxRowsPerLaunch) {
    const uint32_t mc = (M - m0 < kMaxRowsPerLaunch) ? (M - m0) : kMaxRowsPerLaunch;
    launch(m0, mc);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

inline bool gemv_shape_ok(const float* x, uint32_t ldx, const float* y, uint32_t ldy, uint32_t M,
                          uint32_t K, uint32_t N) {
  return x != nullptr && y != nullptr && M > 0u && K > 0u && N > 0u && ldx >= K && ldy >= N &&
         (ldx & 3u) == 0u && aligned(x, 16u) && (N + 7u) / 8u <= 0x7FFFFFFFu;
}

}  // namespace

cudaError_t launch_bf16w_gemv_m(const float* x, uint32_t ldx, const uint16_t* w_bf16, float* y,
                                uint32_t ldy, uint32_t M, uint32_t K, uint32_t N,
                                cudaStream_t stream) {
  if (!gemv_shape_ok(x, ldx, y, ldy, M, K, N) || w_bf16 == nullptr || (K & 7u) != 0u ||
      !aligned(w_bf16, 16u)) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid((N + 7u) / 8u);
  return for_row_chunks(M, [&](uint32_t m0, uint32_t mc) {
    const float* xm = x + static_cast<size_t>(m0) * ldx;
    float* ym = y + static_cast<size_t>(m0) * ldy;
    if (mc == 1u) {
      k_bf16w_gemv_m<1u><<<grid, 256u, 0, stream>>>(xm, ldx, w_bf16, ym, ldy, 1u, K, N);
    } else {
      k_bf16w_gemv_m<kMaxRowsPerLaunch>
          <<<grid, 256u, 0, stream>>>(xm, ldx, w_bf16, ym, ldy, mc, K, N);
    }
  });
}

cudaError_t launch_a8w_gemv_m(const float* x, uint32_t ldx, const uint32_t* w_u32,
                              const uint16_t* scales_bf16, const uint16_t* biases_bf16, float* y,
                              uint32_t ldy, uint32_t M, uint32_t K, uint32_t N,
                              cudaStream_t stream) {
  if (!gemv_shape_ok(x, ldx, y, ldy, M, K, N) || w_u32 == nullptr || scales_bf16 == nullptr ||
      biases_bf16 == nullptr || (K & 63u) != 0u || !aligned(w_u32, 8u) ||
      !aligned(scales_bf16, 2u) || !aligned(biases_bf16, 2u)) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid((N + 7u) / 8u);
  return for_row_chunks(M, [&](uint32_t m0, uint32_t mc) {
    const float* xm = x + static_cast<size_t>(m0) * ldx;
    float* ym = y + static_cast<size_t>(m0) * ldy;
    if (mc == 1u) {
      k_a8w_gemv_m<1u>
          <<<grid, 256u, 0, stream>>>(xm, ldx, w_u32, scales_bf16, biases_bf16, ym, ldy, 1u, K, N);
    } else {
      k_a8w_gemv_m<kMaxRowsPerLaunch>
          <<<grid, 256u, 0, stream>>>(xm, ldx, w_u32, scales_bf16, biases_bf16, ym, ldy, mc, K, N);
    }
  });
}

cudaError_t launch_split_bf16_hilo(const float* x, uint16_t* hi, uint16_t* lo, size_t n,
                                   cudaStream_t stream) {
  if (x == nullptr || hi == nullptr || lo == nullptr || n == 0u) return cudaErrorInvalidValue;
  k_split_bf16_hilo<<<grid_1d(n), 256u, 0, stream>>>(x, hi, lo, n);
  return cudaGetLastError();
}

cudaError_t launch_swiglu_inplace_f32(float* gate, const float* u, size_t n, cudaStream_t stream) {
  if (gate == nullptr || u == nullptr || n == 0u) return cudaErrorInvalidValue;
  // `u` must not overlap `gate[0..n)` (restrict contract of the kernel).
  if (u + n > gate && gate + n > u) return cudaErrorInvalidValue;
  k_swiglu_inplace_f32<<<grid_1d(n), 256u, 0, stream>>>(gate, u, n);
  return cudaGetLastError();
}

cudaError_t launch_add_scaled_rows(float* y, uint32_t ldy, const float* a, const float* w,
                                   uint32_t w_stride, uint32_t w_off, uint32_t M, uint32_t D,
                                   cudaStream_t stream) {
  if (y == nullptr || a == nullptr || w == nullptr || M == 0u || M > 65535u || D == 0u || ldy < D) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid((D + 255u) / 256u, M);
  k_add_scaled_rows<<<grid, 256u, 0, stream>>>(y, ldy, a, w, w_stride, w_off, D);
  return cudaGetLastError();
}

}  // namespace dnany
