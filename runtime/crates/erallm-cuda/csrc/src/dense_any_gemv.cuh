// Non-STQ dense linears (Recipe B): raw BF16 `[N, K]` and affine-8b/g64 `[N, K/4]` u32 + `[N, K/64]` BF16
// scales / biases, consumed with FP32 activations and FP32 accumulation.
//   * `launch_bf16w_gemv_m` / `launch_a8w_gemv_m`: y[m, n] = sum_k W[n, k] * x[m, k] for M rows, one warp per output
//     column; each row's accumulation order is independent of M (verify rows are bit-identical to M = 1 decode).
//   * `launch_split_bf16_hilo`: x = hi + lo (two BF16 planes) for the prefill cuBLAS BF16 GEMM pair, so a T >= 2
//     prefill keeps ~16 mantissa bits of the FP32 activation instead of rounding it to BF16 once.
//   * `launch_swiglu_inplace_f32`: gate = silu(gate) * u in FP32 (the ragged MoE kernel's shared-slot math, no BF16 rounding).
//   * `launch_add_scaled_rows`: y[m, c] += w[m * w_stride + w_off] * a[m, c] (shared expert weight from the router).
// Plain C++ / CUDA C ABI-free host wrappers; every wrapper validates its shapes and pointer alignment and returns
// `cudaErrorInvalidValue` instead of launching an out-of-contract kernel.
#pragma once

// clang-format off
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
// clang-format on

namespace dnany {

// Rows per launch chunk (>= erallm::SPEC_M_MAX); larger M is split into chunks with identical per-row math.
constexpr uint32_t kMaxRowsPerLaunch = 8u;

// x: [M, ldx] FP32 (16-byte aligned rows, ldx % 4 == 0); w: [N, K] BF16 (16-byte aligned); y: [M, ldy] FP32.
// Requires K % 8 == 0.
cudaError_t launch_bf16w_gemv_m(const float* x, uint32_t ldx, const uint16_t* w_bf16, float* y,
                                uint32_t ldy, uint32_t M, uint32_t K, uint32_t N,
                                cudaStream_t stream);

// Affine 8-bit, group 64: W[n, k] = fmaf(q, scale[n, k / 64], bias[n, k / 64]), q = byte (k % 4) of
// w_u32[n, k / 4] (little-endian). Requires K % 64 == 0; w_u32 8-byte aligned.
cudaError_t launch_a8w_gemv_m(const float* x, uint32_t ldx, const uint32_t* w_u32,
                              const uint16_t* scales_bf16, const uint16_t* biases_bf16, float* y,
                              uint32_t ldy, uint32_t M, uint32_t K, uint32_t N,
                              cudaStream_t stream);

// hi[i] = bf16_rn(x[i]); lo[i] = bf16_rn(x[i] - hi[i]).
cudaError_t launch_split_bf16_hilo(const float* x, uint16_t* hi, uint16_t* lo, size_t n,
                                   cudaStream_t stream);

// gate[i] = (gate[i] / (1 + expf(-gate[i]))) * u[i]; `u` must not overlap `gate[0..n)`.
cudaError_t launch_swiglu_inplace_f32(float* gate, const float* u, size_t n, cudaStream_t stream);

// y[m * ldy + c] += w[m * w_stride + w_off] * a[m * D + c] for c < D, m < M.
cudaError_t launch_add_scaled_rows(float* y, uint32_t ldy, const float* a, const float* w,
                                   uint32_t w_stride, uint32_t w_off, uint32_t M, uint32_t D,
                                   cudaStream_t stream);

}  // namespace dnany
