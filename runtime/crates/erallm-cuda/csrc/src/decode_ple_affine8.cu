// Native affine-8 PLE projection GEMV pair (decode M = 1 and multi-row verify): the `k_bf16_gemv_pair` loop with
// the BF16 weight rebuilt in registers from the affine-8 g64 codes, so y1 / y2 keep the former bits while each
// token streams ~8.5 instead of 16 bits per weight.
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"
#include "ple_affine8_plan.h"

#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace ple_a8 {
namespace {
using namespace q4math;

// The load-time BF16 weight: the unfused host `q * sc + bi` (explicit RN multiply then add, so it also overflows
// where the host does), then BF16 round-to-nearest-even (`affine8_bf16_weight` is the host reference).
__device__ __forceinline__ float a8_w(uint32_t q, float sc, float bi) {
  return bf16_round_f32(__fadd_rn(__fmul_rn(static_cast<float>(q), sc), bi));
}

// One CTA of 128 threads per output row r of [W1; W2] and token blockIdx.y. Per thread: the same element order,
// fmaf chain, warp butterfly and 4-warp sum as `k_bf16_gemv_pair`.
__global__ __launch_bounds__(128, 4) void k_affine8_gemv_pair(
    const uint16_t* __restrict__ x_bf16, Affine8View w1, Affine8View w2, float* __restrict__ y1_f32,
    float* __restrict__ y2_f32, uint32_t N1, uint32_t N2, uint32_t K, bool round_y1_bf16,
    bool round_y2_bf16) {
  const uint32_t r = blockIdx.x;
  if (r >= N1 + N2) return;
  x_bf16 += static_cast<size_t>(blockIdx.y) * K;
  y1_f32 += static_cast<size_t>(blockIdx.y) * N1;
  if (y2_f32 != nullptr) y2_f32 += static_cast<size_t>(blockIdx.y) * N2;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const bool is_first = (r < N1);
  const Affine8View w = is_first ? w1 : w2;
  const size_t row = is_first ? r : (r - N1);
  const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
  const uint32_t k_vec8 = K >> 3u;

  __shared__ float s_w[4];
  float acc = 0.0f;
  if (w.w_u32 != nullptr) {
    const uint2* wv = reinterpret_cast<const uint2*>(w.w_u32 + row * (K >> 2u));
    const uint16_t* sr = w.scales + row * (K >> 6u);
    const uint16_t* br = w.biases + row * (K >> 6u);
    for (uint32_t vi = tid; vi < k_vec8; vi += 128u) {
      const uint2 p = __ldg(wv + vi);  // codes 8 vi .. 8 vi + 7, low byte first
      const float sc = bf16_to_f32(__ldg(sr + (vi >> 3u)));
      const float bi = bf16_to_f32(__ldg(br + (vi >> 3u)));
      const uint4 x4 = __ldg(xv + vi);
      acc = fmaf(a8_w(p.x & 0xFFu, sc, bi), bf16_to_f32(x4.x & 0xFFFFu), acc);
      acc = fmaf(a8_w((p.x >> 8u) & 0xFFu, sc, bi), bf16_to_f32(x4.x >> 16u), acc);
      acc = fmaf(a8_w((p.x >> 16u) & 0xFFu, sc, bi), bf16_to_f32(x4.y & 0xFFFFu), acc);
      acc = fmaf(a8_w(p.x >> 24u, sc, bi), bf16_to_f32(x4.y >> 16u), acc);
      acc = fmaf(a8_w(p.y & 0xFFu, sc, bi), bf16_to_f32(x4.z & 0xFFFFu), acc);
      acc = fmaf(a8_w((p.y >> 8u) & 0xFFu, sc, bi), bf16_to_f32(x4.z >> 16u), acc);
      acc = fmaf(a8_w((p.y >> 16u) & 0xFFu, sc, bi), bf16_to_f32(x4.w & 0xFFFFu), acc);
      acc = fmaf(a8_w(p.y >> 24u, sc, bi), bf16_to_f32(x4.w >> 16u), acc);
    }
  } else {
    const uint4* wv = reinterpret_cast<const uint4*>(w.w_bf16 + row * K);
    for (uint32_t vi = tid; vi < k_vec8; vi += 128u) {
      const uint4 w4 = __ldg(wv + vi);
      const uint4 x4 = __ldg(xv + vi);
      acc = fmaf(bf16_to_f32(w4.x & 0xFFFFu), bf16_to_f32(x4.x & 0xFFFFu), acc);
      acc = fmaf(bf16_to_f32(w4.x >> 16u), bf16_to_f32(x4.x >> 16u), acc);
      acc = fmaf(bf16_to_f32(w4.y & 0xFFFFu), bf16_to_f32(x4.y & 0xFFFFu), acc);
      acc = fmaf(bf16_to_f32(w4.y >> 16u), bf16_to_f32(x4.y >> 16u), acc);
      acc = fmaf(bf16_to_f32(w4.z & 0xFFFFu), bf16_to_f32(x4.z & 0xFFFFu), acc);
      acc = fmaf(bf16_to_f32(w4.z >> 16u), bf16_to_f32(x4.z >> 16u), acc);
      acc = fmaf(bf16_to_f32(w4.w & 0xFFFFu), bf16_to_f32(x4.w & 0xFFFFu), acc);
      acc = fmaf(bf16_to_f32(w4.w >> 16u), bf16_to_f32(x4.w >> 16u), acc);
    }
  }
  acc = warp_sum(acc);
  if (lane == 0u) s_w[warp_id] = acc;
  __syncthreads();
  if (tid == 0u) {
    const float res = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    if (is_first) {
      y1_f32[r] = round_y1_bf16 ? bf16_round_f32(res) : res;
    } else if (y2_f32 != nullptr) {
      y2_f32[r - N1] = round_y2_bf16 ? bf16_round_f32(res) : res;
    }
  }
}

// Prefill dequant of one affine-8 PLE projection [R, K] into BF16 (the cuBLAS operand): per u32 word the same
// four `a8_w` bits as the decode GEMV, 64-bit grid-stride so any R * K / 4 fits.
__global__ __launch_bounds__(256) void k_affine8_dequant_bf16(const uint32_t* __restrict__ w_u32,
                                                              const uint16_t* __restrict__ sc_bf16,
                                                              const uint16_t* __restrict__ bi_bf16,
                                                              uint16_t* __restrict__ out_bf16,
                                                              uint64_t total_w, uint32_t K) {
  const uint64_t k_words = K >> 2u;
  const uint64_t n_groups = K >> 6u;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x; idx < total_w;
       idx += static_cast<uint64_t>(gridDim.x) * 256u) {
    const uint64_t r = idx / k_words;
    const uint64_t g = r * n_groups + ((idx - r * k_words) >> 4u);
    const uint32_t p = __ldg(w_u32 + idx);
    const float sc = bf16_to_f32(__ldg(sc_bf16 + g));
    const float bi = bf16_to_f32(__ldg(bi_bf16 + g));
    uint2 o;
    o.x = static_cast<uint32_t>(f32_to_bf16_rn(a8_w(p & 0xFFu, sc, bi))) |
          (static_cast<uint32_t>(f32_to_bf16_rn(a8_w((p >> 8u) & 0xFFu, sc, bi))) << 16u);
    o.y = static_cast<uint32_t>(f32_to_bf16_rn(a8_w((p >> 16u) & 0xFFu, sc, bi))) |
          (static_cast<uint32_t>(f32_to_bf16_rn(a8_w(p >> 24u, sc, bi))) << 16u);
    reinterpret_cast<uint2*>(out_bf16)[idx] = o;
  }
}

}  // namespace

cudaError_t launch_affine8_dequant_bf16(const Affine8View& w, uint16_t* out_bf16, uint32_t R,
                                        uint32_t K, cudaStream_t stream) {
  if (!w.is_a8() || !affine8_view_ok(w, K) || R == 0u || out_bf16 == nullptr ||
      !aligned_to(out_bf16, 8u)) {
    return cudaErrorInvalidValue;
  }
  const uint64_t total_w = static_cast<uint64_t>(R) * (K >> 2u);
  // One uint2 (4 BF16) of output per word: the output byte extent must fit PTRDIFF_MAX.
  if (total_w > static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(uint2)) return cudaErrorInvalidValue;
  const uint64_t blocks = (total_w + 255u) / 256u;
  const uint32_t grid = static_cast<uint32_t>(blocks < 1048576u ? blocks : 1048576u);
  k_affine8_dequant_bf16<<<dim3(grid), dim3(256u), 0, stream>>>(w.w_u32, w.scales, w.biases,
                                                                out_bf16, total_w, K);
  return cudaGetLastError();
}

cudaError_t launch_affine8_gemv_pair_m(const uint16_t* x_bf16_m, const Affine8View& w1,
                                       const Affine8View& w2, float* y1_m, float* y2_m, uint32_t M,
                                       uint32_t N1, uint32_t N2, uint32_t K, bool round_y1_bf16,
                                       bool round_y2_bf16, cudaStream_t stream) {
  if (!gemv_pair_args_ok(x_bf16_m, w1, w2, y1_m, y2_m, M, N1, N2, K)) return cudaErrorInvalidValue;
  // BF16-only pairs keep the former kernel itself.
  if (!w1.is_a8() && (N2 == 0u || !w2.is_a8())) {
    return q4dec::launch_bf16_gemv_pair_m(x_bf16_m, w1.w_bf16, w2.w_bf16, y1_m, y2_m, M, N1, N2, K,
                                          round_y1_bf16, round_y2_bf16, stream);
  }
  k_affine8_gemv_pair<<<dim3(N1 + N2, M), dim3(128u), 0, stream>>>(
      x_bf16_m, w1, (N2 > 0u) ? w2 : Affine8View{}, y1_m, (N2 > 0u) ? y2_m : nullptr, N1, N2, K,
      round_y1_bf16, round_y2_bf16);
  return cudaGetLastError();
}

}  // namespace ple_a8
