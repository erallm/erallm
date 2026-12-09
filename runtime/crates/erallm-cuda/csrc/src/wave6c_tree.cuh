// Wave 6C host/device reduction-order helpers shared by the bit-identical kernel replacements and their 0-GPU tests.
// `warp_sum` (xor 16, 8, 4, 2, 1) leaves lane 0 holding node(5, 0) of the pairing tree
//   node(0, i) = partial of lane i,   node(k, i) = node(k-1, i) + node(k-1, i + (32 >> k)),
// so one thread that evaluates this tree over the 32 lane partials reproduces the warp-reduced value bit for bit.
#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define W6C_HD __host__ __device__ __forceinline__
#define W6C_D \
  __device__ __forceinline__  // device-only under nvcc: kernel leaves are device lambdas
#else
#define W6C_HD inline
#define W6C_D inline
#endif

namespace w6c {

// node(K, I) of the 32-lane xor butterfly. `leaf(std::integral_constant<uint32_t, i>{})` yields lane i's partial;
// the value type only needs `+` (per-component IEEE adds in the same operand order as lane 0 of the warp).
template <uint32_t K, uint32_t I, class Leaf>
W6C_D auto xor_tree(const Leaf& leaf) {
  static_assert(K <= 5u && I < (32u >> K), "node outside the 32-lane butterfly");
  if constexpr (K == 0u) {
    return leaf(std::integral_constant<uint32_t, I>{});
  } else {
    return xor_tree<K - 1u, I>(leaf) + xor_tree<K - 1u, I + (32u >> K)>(leaf);
  }
}

// One lane's 4-term partial of a 128-wide dot (dims L, L+32, L+64, L+96): fmaf chain from 0.0f in dim order.
W6C_HD float lane_fma4(float q0, float q1, float q2, float q3, float k0, float k1, float k2,
                       float k3) {
  return fmaf(q3, k3, fmaf(q2, k2, fmaf(q1, k1, fmaf(q0, k0, 0.0f))));
}

}  // namespace w6c
