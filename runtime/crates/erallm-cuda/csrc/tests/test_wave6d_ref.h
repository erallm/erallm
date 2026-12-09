// Wave 6D 0-GPU checks of the bit-identical kernel replacements:
// (1) `span_ok`: overflow-checked a * b + c element extents at the 2^64 wrap and PTRDIFF_MAX byte boundaries;
// (2) `gdn_prefill_plan`: every null pointer, bad shape, grid limit and Q / K / V / G / B / state / Y byte extent is
//     rejected before routing, misaligned Q / K (or strides % 4 != 0) route to the scalar kernel, the engine shape
//     (HK 16, HV 32, DK = DV = 128, stride 8192) launches the warp kernel on grid (32, 8);
// (3) a host model of the warp-only GDN lane map (k-group = lane >> 2: `pair = p + shfl_xor(p, 4)`, kv =
//     ((pair_0 + pair_1) + pair_2) + pair_3, Y = (((p0 + p1) + (p2 + p3)) + (p4 + p5)) + (p6 + p7)) reproduces the
//     production 4-warp order `prod_gdn_step_col` bit for bit over multi-token runs (DK 64 / 128, signed zeros);
//     `gdn_head_elem_offset` keeps head * dim past 2^32 exact for the accepted scalar-route shapes (no 32-bit wrap);
// (4) `gdn_conv_prep_plan`: null / shape / grid / extent rejection, klen 4 with dk <= 128 and ceil(T / 8) <= 65535
//     fused, other valid shapes generic (each within the generic kernels' 32-bit index bounds),
//     no 32- or 64-bit wrap of nk * dk or T * nk can alias a valid shape; `gdn_conv_norm_plan` (direct fused launcher)
//     rejects the same way and agrees with every `fused` prep plan on gx / gy;
//     `moe_sum_plan`: the same rejections, D % 4 == 0 with aligned slots / sd / out and T <= 65535 float4, else scalar;
// (5) linked: the GDN core, conv / prep and MoE combine launchers, and the self-validating direct launchers
//     `w6d::launch_gdn_conv_norm_prefill` / `w6d::launch_moe_sum_shared_v4` (null, misaligned, D % 4 != 0, bad shape,
//     grid limit), return cudaErrorInvalidValue before any CUDA call (CUDA_VISIBLE_DEVICES="": a launch would not).
#pragma once

// clang-format off
#include "test_gdn_chunk_ref.h"  // gdn_chunk_test::prod_gdn_step_col (production 4-warp reduction order)
#include "test_qsa_v2_ref.h"     // V2_CHECK
#include "wave6d_plan.h"
// clang-format on
#if defined(ERALLM_HAS_CUDA)
// clang-format off
#include "erallm_internal.h"  // q4pre::launch_gdn_prefill_stateful_fp32
#include "wave6d_kernels.h"
// clang-format on
#endif

// clang-format off
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
// clang-format on

namespace w6d_test {

inline uint32_t bits(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline bool test_span_ok() {
  constexpr uint64_t kP = static_cast<uint64_t>(PTRDIFF_MAX);
  V2_CHECK(w6d::span_ok(0u, 0u, 0u, 4u) && w6d::span_ok(kP / 4u, 1u, 0u, 4u));
  V2_CHECK(!w6d::span_ok(kP / 4u + 1u, 1u, 0u, 4u));
  // kP / 8 = 2^60 - 1 and kP / 4 = 2^61 - 1: (2^60 - 1) + (2^60) is the largest valid split, one more element fails.
  V2_CHECK(w6d::span_ok(kP / 8u, 1u, kP / 8u + 1u, 4u) &&
           !w6d::span_ok(kP / 8u, 1u, kP / 8u + 2u, 4u));
  V2_CHECK(!w6d::span_ok(0xFFFFFFFFull, 0xFFFFFFFFull, 0u,
                         4u));  // (2^32 - 1)^2 floats: past PTRDIFF_MAX bytes
  V2_CHECK(!w6d::span_ok(1ull << 32u, 1ull << 32u, 0u, 1u));  // a * b wraps 2^64 to 0
  V2_CHECK(!w6d::span_ok(1u, kP, 1u, 1u) && !w6d::span_ok(1u, 1u, 1u, 0u));
  return true;
}

inline bool test_gdn_plan() {
  alignas(16) static float buf[64];
  const float* a = buf;
  using V = w6d::GdnVerdict;
  const auto plan = w6d::gdn_prefill_plan;
  const w6d::GdnPlan ok =
      plan(a, a + 4, a, a, a, a, a, 2048u, 16u, 32u, 128u, 128u, 8192u, 8192u, 8192u);
  V2_CHECK(ok.verdict == V::launch && ok.gx == 32u && ok.gy == 8u);
  for (int i = 0; i < 7; ++i) {
    const float* p[7] = {a, a, a, a, a, a, a};
    p[i] = nullptr;
    const V v =
        plan(p[0], p[1], p[2], p[3], p[4], p[5], p[6], 1u, 1u, 1u, 64u, 1u, 4u, 4u, 4u).verdict;
    V2_CHECK(v == V::null_ptr);
  }
  const uint32_t bad[6][5] = {{0, 1, 1, 64, 1}, {1, 0, 1, 64, 1},  {1, 2, 3, 64, 1},
                              {1, 1, 1, 64, 0}, {1, 1, 1, 96, 16}, {1, 1, 0, 128, 16}};
  for (const auto& s : bad) {
    V2_CHECK(plan(a, a, a, a, a, a, a, s[0], s[1], s[2], s[3], s[4], 4u, 4u, 4u).verdict ==
             V::bad_shape);
  }
  V2_CHECK(plan(a, a, a, a, a, a, a, 1u, 1u, 0x80000000u, 64u, 16u, 4u, 4u, 4u).verdict ==
           V::grid_overflow);
  V2_CHECK(plan(a, a, a, a, a, a, a, 1u, 1u, 1u, 64u, 65535u * 16u + 1u, 4u, 4u, 4u).verdict ==
           V::grid_overflow);
  V2_CHECK(plan(a, a, a, a, a, a, a, 1u, 1u, 1u, 64u, 65535u * 16u, 4u, 4u, 4u).verdict ==
           V::launch);
  // Byte extents past PTRDIFF_MAX (each operand alone): Q / K / V strides, T * HV (G / B), Y, state.
  const uint32_t u = 0xFFFFFFFFu;
  V2_CHECK(plan(a, a, a, a, a, a, a, u, 1u, 1u, 64u, 16u, u - 3u, 4u, 4u).verdict ==
           V::extent_overflow);
  V2_CHECK(plan(a, a, a, a, a, a, a, u, 1u, 1u, 64u, 16u, 4u, u - 3u, 4u).verdict ==
           V::extent_overflow);
  V2_CHECK(plan(a, a, a, a, a, a, a, u, 1u, 1u, 64u, 16u, 4u, 4u, u).verdict == V::extent_overflow);
  V2_CHECK(plan(a, a, a, a, a, a, a, u, 1u << 30u, 1u << 30u, 64u, 16u, 4u, 4u, 4u).verdict ==
           V::extent_overflow);
  V2_CHECK(plan(a, a, a, a, a, a, a, u, 1u, 1u << 20u, 64u, 1024u, 4u, 4u, 4u).verdict ==
           V::extent_overflow);  // Y
  V2_CHECK(plan(a, a, a, a, a, a, a, u, 1u, 1u << 20u, 64u, 512u, 4u, 4u, 4u).verdict == V::launch);
  // Alignment / stride routing (everything else valid).
  V2_CHECK(plan(a + 1, a, a, a, a, a, a, 9u, 16u, 32u, 128u, 128u, 8192u, 8192u, 8192u).verdict ==
           V::misaligned);
  V2_CHECK(plan(a, a + 2, a, a, a, a, a, 9u, 16u, 32u, 128u, 128u, 8192u, 8192u, 8192u).verdict ==
           V::misaligned);
  V2_CHECK(plan(a, a, a, a, a, a, a, 9u, 16u, 32u, 128u, 128u, 8190u, 8192u, 8192u).verdict ==
           V::misaligned);
  V2_CHECK(plan(a, a, a, a, a, a, a, 9u, 16u, 32u, 128u, 128u, 8192u, 8193u, 8192u).verdict ==
           V::misaligned);
  V2_CHECK(
      plan(a, a, a + 1, a + 1, a + 1, a + 1, a + 1, 9u, 16u, 32u, 64u, 72u, 8192u, 8192u, 8191u)
          .verdict == V::launch);  // V / G / B / state / Y need only 4-byte alignment
  // Accepted scalar-route shapes whose head offset passes 2^32 floats: the kernel index must not wrap in 32 bits.
  for (uint32_t hk : {1u << 25u, (1u << 25u) + 1u}) {  // hk * DK = 2^32 (+ 128) for DK = 128
    V2_CHECK(plan(a + 1, a, a, a, a, a, a, 2u, hk, hk, 128u, 1u, 128u, 128u, 1u).verdict ==
             V::misaligned);
  }
  for (uint32_t hv : {8192u, 8193u}) {  // hv * DV = 2^32 (+ 2^19) for DV = 2^19
    V2_CHECK(plan(a + 1, a, a, a, a, a, a, 2u, 1u, hv, 64u, 1u << 19u, 64u, 64u, 4u).verdict ==
             V::misaligned);
  }
  V2_CHECK(w6d::gdn_head_elem_offset(0u, 0u, 1u << 25u, 128u, 0u) == 4294967296ull);
  V2_CHECK(w6d::gdn_head_elem_offset(1u, 128u, 1u << 25u, 128u, 3u) == 4294967296ull + 128u + 3u);
  V2_CHECK(w6d::gdn_head_elem_offset(0u, 0u, (1u << 25u) + 1u, 128u, 127u) == 4294967296ull + 255u);
  V2_CHECK(w6d::gdn_head_elem_offset(0u, 0u, 8192u, 1u << 19u, 0u) == 4294967296ull);
  V2_CHECK(w6d::gdn_head_elem_offset(1u, 4u, 8192u, 1u << 19u, (1u << 19u) - 1u) ==
           4294967296ull + 4u + (1u << 19u) - 1u);
  V2_CHECK(w6d::gdn_head_elem_offset(0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u, 0xFFFFFFFFu) ==
           0xFFFFFFFFull * 0xFFFFFFFFull + 0xFFFFFFFFull);  // row term in 64 bits too
  return true;
}

inline bool test_conv_plan() {
  static float f[8];
  static uint16_t h[8];
  using V = w6d::ConvVerdict;
  const auto plan = [](const float* x, const uint16_t* ab, uint32_t T, uint32_t cd, uint32_t kl,
                       uint32_t nk, uint32_t nv, uint32_t dk, uint32_t dv) {
    return w6d::gdn_conv_prep_plan(x, f, f, f, ab, h, f, f, f, f, T, cd, kl, nk, nv, dk, dv);
  };
  const w6d::ConvPlan ok = plan(f, h, 2048u, 8192u, 4u, 16u, 32u, 128u, 128u);  // engine shape
  V2_CHECK(ok.verdict == V::fused && ok.gx == 64u && ok.gy == 256u);
  V2_CHECK(plan(nullptr, h, 1u, 3u, 4u, 1u, 1u, 1u, 1u).verdict == V::null_ptr);
  V2_CHECK(plan(f, nullptr, 1u, 3u, 4u, 1u, 1u, 1u, 1u).verdict == V::null_ptr);
  for (int i = 0; i < 10; ++i) {
    const float* p[8] = {f, f, f, f, f, f, f, f};
    const uint16_t* q[2] = {h, h};
    if (i < 8)
      p[i] = nullptr;
    else
      q[i - 8] = nullptr;
    V2_CHECK(w6d::gdn_conv_prep_plan(p[0], p[1], p[2], p[3], q[0], q[1], p[4], p[5], p[6], p[7], 1u,
                                     3u, 4u, 1u, 1u, 1u, 1u)
                 .verdict == V::null_ptr);
  }
  const uint32_t bad[8][7] = {
      {0, 3, 4, 1, 1, 1, 1}, {1, 3, 0, 1, 1, 1, 1},
      {1, 3, 4, 0, 1, 1, 1}, {1, 3, 4, 1, 0, 1, 1},
      {1, 3, 4, 1, 1, 0, 1}, {1, 3, 4, 1, 1, 1, 0},
      {1, 4, 4, 1, 1, 1, 1}, {1, 0x80000001u, 4, 1u << 16u, 1, 1u << 15u, 1}};
  for (const auto& s : bad)
    V2_CHECK(plan(f, h, s[0], s[1], s[2], s[3], s[4], s[5], s[6]).verdict == V::bad_shape);
  const uint32_t big = (1u << 30u) - 1u;  // nk = nv = dv = 1, dk = big: conv_dim = 2^31 - 1
  V2_CHECK(plan(f, h, 1u, 0x80000001u, 4u, 1u, 1u, 1u, 0x7FFFFFFFu).verdict ==
           V::grid_overflow);  // > INT32_MAX
  // nk * dk / nv * dv bounds come before any sum: no 32-bit (2 * nk * dk mod 2^32 = 4) or 64-bit wrap can alias.
  const uint32_t u = 0xFFFFFFFFu;
  V2_CHECK(plan(f, h, 1u, 5u, 4u, 0x80000001u, 1u, 2u, 1u).verdict == V::bad_shape);
  V2_CHECK(plan(f, h, 1u, 3u, 4u, u, 1u, u, 1u).verdict == V::bad_shape);  // nk = dk = 2^32 - 1
  V2_CHECK(plan(f, h, u, 3u, 4u, u, 1u, 1u, 1u).verdict == V::bad_shape);  // T = nk = 2^32 - 1
  V2_CHECK(plan(f, h, 1u, 3u, 4u, 1u, u, 1u, u).verdict == V::bad_shape);  // nv = dv = 2^32 - 1
  V2_CHECK(plan(f, h, 1u, (1u << 31u) + 1u, 4u, 1u, 1u, 1u << 30u, 1u).verdict ==
           V::bad_shape);  // nk * dk = 2^30
  V2_CHECK(plan(f, h, 2u, (1u << 30u) + 1u, 4u, 1u << 29u, 1u, 1u, 1u).verdict ==
           V::grid_overflow);  // T * nk = 2^30
  V2_CHECK(plan(f, h, 2u, (1u << 30u) - 1u, 4u, (1u << 29u) - 1u, 1u, 1u, 1u).verdict == V::fused);
  V2_CHECK(plan(f, h, 1u << 20u, 8192u, 4u, 16u, 32u, 128u, 128u).verdict ==
           V::grid_overflow);  // T * conv_dim
  V2_CHECK(plan(f, h, 1u << 30u, 3u, 4u, 1u, 1u, 1u, 1u).verdict ==
           V::grid_overflow);  // T * 2 * nk
  // The generic kernels' largest uint32_t sum is T + klen - 2: exactly 2^32 - 1 is valid, 2^32 is not.
  V2_CHECK(plan(f, h, 1u, 3u, u, 1u, 1u, 1u, 1u).verdict == V::generic);  // T + klen - 2 = 2^32 - 2
  V2_CHECK(plan(f, h, 2u, 3u, u, 1u, 1u, 1u, 1u).verdict == V::generic);  // T + klen - 2 = 2^32 - 1
  V2_CHECK(plan(f, h, 3u, 3u, u, 1u, 1u, 1u, 1u).verdict ==
           V::grid_overflow);  // T + klen - 2 = 2^32
  // ceil(T / 8) > 65535 is past the fused grid y but valid for the generic kernels: routed, not rejected.
  const w6d::ConvPlan gy_max = plan(f, h, 65535u * 8u, 3u, 4u, 1u, 1u, 1u, 1u);
  V2_CHECK(gy_max.verdict == V::fused && gy_max.gy == 65535u && gy_max.gx == 3u);
  V2_CHECK(plan(f, h, 65535u * 8u + 1u, 3u, 4u, 1u, 1u, 1u, 1u).verdict == V::generic);
  V2_CHECK(w6d::gdn_conv_norm_plan(f, f, f, f, 65535u * 8u + 1u, 3u, 1u, 1u).verdict ==
           V::grid_overflow);
  V2_CHECK(plan(f, h, 1u, 2u * big + 1u, 0xFFFFFFFEu, 1u, 1u, big, 1u).verdict ==
           V::extent_overflow);                                                      // conv_w
  V2_CHECK(plan(f, h, 9u, 8192u, 3u, 16u, 32u, 128u, 128u).verdict == V::generic);   // klen != 4
  V2_CHECK(plan(f, h, 9u, 12288u, 4u, 16u, 32u, 256u, 128u).verdict == V::generic);  // dk > 128
  const w6d::ConvPlan odd = plan(f, h, 17u, 3u * 2u * 4u + 3u * 50u, 4u, 4u, 3u, 3u, 50u);
  V2_CHECK(odd.verdict == V::fused && odd.gx == 8u + 2u &&
           odd.gy == 3u);  // ceil(150 / 128) = 2 V tiles
  // Every `generic` shape satisfies the 32-bit index bounds of the generic kernels (conv, norm, conv-state, gate).
  std::mt19937 rng(0x6DC1u);
  for (int it = 0; it < 4000; ++it) {
    const uint32_t T = 1u + rng() % (1u << (1u + rng() % 24u)), kl = 1u + rng() % 6u;
    const uint32_t nk = 1u + rng() % 9u, nv = 1u + rng() % 9u, dk = 1u + rng() % 200u,
                   dv = 1u + rng() % 200u;
    const uint32_t cd = 2u * nk * dk + nv * dv;
    const w6d::ConvPlan g = plan(f, h, T, cd, kl, nk, nv, dk, dv);
    if (g.verdict != V::generic) continue;
    V2_CHECK(kl != 4u || dk > 128u || T > 65535u * 8u);
    V2_CHECK(static_cast<uint64_t>(T) * cd <= 0xFFFFFFFFull - 255u &&
             static_cast<uint64_t>(T) * nv <= 0xFFFFFFFFull - 255u);
    V2_CHECK(static_cast<uint64_t>(T) * 2u * nk <= 0x7FFFFFFFull &&
             static_cast<uint64_t>(T) + kl - 2u <= 0xFFFFFFFFull);
  }
  return true;
}

inline bool test_conv_norm_plan() {
  static float f[8];
  static uint16_t h[8];
  using V = w6d::ConvVerdict;
  const auto plan = [](uint32_t T, uint32_t cd, uint32_t nk, uint32_t dk) {
    return w6d::gdn_conv_norm_plan(f, f, f, f, T, cd, nk, dk);
  };
  const w6d::ConvPlan ok = plan(2048u, 8192u, 16u, 128u);
  V2_CHECK(ok.verdict == V::fused && ok.gx == 64u && ok.gy == 256u);
  for (int i = 0; i < 4; ++i) {
    const float* p[4] = {f, f, f, f};
    p[i] = nullptr;
    V2_CHECK(w6d::gdn_conv_norm_plan(p[0], p[1], p[2], p[3], 1u, 3u, 1u, 1u).verdict ==
             V::null_ptr);
  }
  const uint32_t u = 0xFFFFFFFFu;
  const uint32_t bad[8][4] = {{0, 3, 1, 1},           {1, 0, 1, 1},          {1, 3, 0, 1},
                              {1, 3, 1, 0},           {1, 1024, 1, 129},     {1, 7, 1, 4},
                              {1, 0x7FFFFFFFu, u, u}, {1, 4, 0x80000001u, 2}};  // 2 * nk * dk > cd
  for (const auto& s : bad) V2_CHECK(plan(s[0], s[1], s[2], s[3]).verdict == V::bad_shape);
  V2_CHECK(plan(1u, 0x80000000u, 1u, 1u).verdict == V::grid_overflow &&
           plan(1u, u, 1u, 1u).verdict == V::grid_overflow);
  V2_CHECK(plan(65535u * 8u + 1u, 3u, 1u, 1u).verdict == V::grid_overflow &&
           plan(u, 3u, 1u, 1u).verdict == V::grid_overflow);
  const w6d::ConvPlan edge =
      plan(65535u * 8u, 0x7FFFFFFFu, 1u, 128u);  // largest grid: [T, conv_dim] < 2^53 bytes
  V2_CHECK(edge.verdict == V::fused && edge.gy == 65535u &&
           edge.gx == 2u + (0x7FFFFFFFu - 256u + 127u) / 128u);
  const w6d::ConvPlan qk_only =
      plan(9u, 2u * 3u * 64u, 3u, 64u);  // empty V region: Q / K tiles only
  V2_CHECK(qk_only.verdict == V::fused && qk_only.gx == 6u && qk_only.gy == 2u);
  // Every fused prep plan agrees with the direct-launcher plan; dk > 128 (prep `generic`) is bad_shape here.
  std::mt19937 rng(0x6DC0u);
  for (int it = 0; it < 2000; ++it) {
    const uint32_t T = 1u + rng() % 5000u, nk = 1u + rng() % 40u, nv = 1u + rng() % 80u;
    const uint32_t dk = 1u + rng() % 160u, dv = 1u + rng() % 200u;
    const uint32_t cd = 2u * nk * dk + nv * dv;
    const w6d::ConvPlan pp =
        w6d::gdn_conv_prep_plan(f, f, f, f, h, h, f, f, f, f, T, cd, 4u, nk, nv, dk, dv);
    const w6d::ConvPlan np = plan(T, cd, nk, dk);
    if (pp.verdict == V::fused) {
      V2_CHECK(np.verdict == V::fused && np.gx == pp.gx && np.gy == pp.gy);
    } else {
      V2_CHECK(pp.verdict == V::generic && dk > 128u && np.verdict == V::bad_shape);
    }
  }
  return true;
}

inline bool test_moe_sum_plan() {
  alignas(16) static float f[16];
  using V = w6d::MoeSumVerdict;
  const auto plan = w6d::moe_sum_plan;
  const w6d::MoeSumPlan ok =
      plan(f, f, f, f, 2048u, 8u, 2048u);  // engine shape: 2 float4 CTAs per token
  V2_CHECK(ok.verdict == V::vec4 && ok.gx == 2u && ok.gy == 2048u);
  V2_CHECK(plan(nullptr, f, f, f, 1u, 1u, 4u).verdict == V::null_ptr &&
           plan(f, nullptr, f, f, 1u, 1u, 4u).verdict == V::null_ptr &&
           plan(f, f, nullptr, f, 1u, 1u, 4u).verdict == V::null_ptr &&
           plan(f, f, f, nullptr, 1u, 1u, 4u).verdict == V::null_ptr);
  V2_CHECK(plan(f, f, f, f, 0u, 1u, 4u).verdict == V::bad_shape &&
           plan(f, f, f, f, 1u, 0u, 4u).verdict == V::bad_shape &&
           plan(f, f, f, f, 1u, 1u, 0u).verdict == V::bad_shape);
  const uint32_t u = 0xFFFFFFFFu;
  V2_CHECK(plan(f, f, f, f, u, u, 1u << 20u).verdict == V::extent_overflow);  // slots T * topk * D
  V2_CHECK(plan(f, f, f, f, u, 1u, u).verdict == V::extent_overflow);         // (2^32 - 1)^2 floats
  const w6d::MoeSumPlan s1 = plan(f, f, f, f, 3u, 2u, 6u);                    // D % 4 != 0
  V2_CHECK(s1.verdict == V::scalar && s1.gx == 1u && s1.gy == 1u);
  V2_CHECK(plan(f + 1, f, f, f, 3u, 2u, 8u).verdict == V::scalar &&
           plan(f, f, f + 2, f, 3u, 2u, 8u).verdict == V::scalar &&
           plan(f, f, f, f + 3, 3u, 2u, 8u).verdict == V::scalar);  // misaligned
  V2_CHECK(plan(f, f + 1, f, f, 3u, 2u, 8u).verdict ==
           V::vec4);  // sh_g needs 4-byte alignment only
  V2_CHECK(plan(f, f, f, f, 65536u, 1u, 4u).verdict == V::scalar);  // T > 65535: grid y limit
  V2_CHECK(plan(f, f, f, f, 65535u, 1u, 4u).verdict == V::vec4);
  V2_CHECK(plan(f, f, f, f, 1u << 20u, 1u, (1u << 19u) + 1u).verdict ==
           V::grid_overflow);  // ceil(T*D/256) > 2^31-1
  return true;
}

// Host model of one warp-kernel token step for column c: lane k-group g owns S rows [g * kpg, (g + 1) * kpg).
inline void warp_model_step(float* S, float* yt, const float* q, const float* k, float v_val,
                            float gt, float bt, uint32_t DK, uint32_t DV, uint32_t c) {
  const uint32_t kpg = DK >> 3u;
  float p[8], pair[8];
  for (uint32_t g = 0u; g < 8u; ++g) {
    p[g] = 0.0f;
    for (uint32_t i = 0u; i < kpg; ++i) {
      float& s = S[static_cast<size_t>(g * kpg + i) * DV + c];
      s *= gt;
      p[g] = std::fma(s, k[g * kpg + i], p[g]);
    }
  }
  for (uint32_t g = 0u; g < 8u; ++g)
    pair[g] = p[g] + p[g ^ 1u];  // lane l + shfl_xor(l, 4): k-group g ^ 1
  const float kv =
      ((pair[0] + pair[2]) + pair[4]) + pair[6];  // shfl from lanes vc, 8 + vc, 16 + vc, 24 + vc
  const float delta = (v_val - kv) * bt;
  for (uint32_t g = 0u; g < 8u; ++g) {
    p[g] = 0.0f;
    for (uint32_t i = 0u; i < kpg; ++i) {
      float& s = S[static_cast<size_t>(g * kpg + i) * DV + c];
      s = std::fma(k[g * kpg + i], delta, s);
      p[g] = std::fma(s, q[g * kpg + i], p[g]);
    }
  }
  yt[c] = (((p[0] + p[1]) + (p[2] + p[3])) + (p[4] + p[5])) + (p[6] + p[7]);
}

inline bool test_warp_lane_model() {
  std::mt19937 rng(0x6D6Du);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (uint32_t DK : {64u, 128u}) {
    const uint32_t DV = 8u, T = 24u;
    std::vector<float> s_ref(static_cast<size_t>(DK) * DV), s_w(s_ref.size()), y_ref(DV), y_w(DV);
    std::vector<float> q(DK), k(DK);
    for (float& x : s_ref) x = 0.1f * nd(rng);
    s_ref[0] = -0.0f;
    s_ref[DV + 1u] = 0.0f;
    s_w = s_ref;
    for (uint32_t t = 0u; t < T; ++t) {
      for (uint32_t i = 0u; i < DK; ++i) {
        q[i] = (t % 7u == 3u && i % 5u == 0u) ? -0.0f : nd(rng) / 16.0f;
        k[i] = (t % 5u == 1u && i % 3u == 0u) ? 0.0f : nd(rng) / 11.0f;
      }
      const float gt = 0.6f + 0.4f * std::fabs(std::tanh(nd(rng)));
      const float bt = 1.0f / (1.0f + std::exp(-nd(rng)));
      for (uint32_t c = 0u; c < DV; ++c) {
        const float v = (c == 2u) ? -0.0f : nd(rng);
        gdn_chunk_test::prod_gdn_step_col(s_ref.data(), y_ref.data(), q.data(), k.data(), v, gt, bt,
                                          DK, DV, c);
        warp_model_step(s_w.data(), y_w.data(), q.data(), k.data(), v, gt, bt, DK, DV, c);
        V2_CHECK(bits(y_ref[c]) == bits(y_w[c]));
      }
    }
    for (size_t i = 0; i < s_ref.size(); ++i) V2_CHECK(bits(s_ref[i]) == bits(s_w[i]));
  }
  return true;
}

#if defined(ERALLM_HAS_CUDA)
inline bool test_gdn_launchers_reject() {
  alignas(16) static float buf[64];
  float* a = buf;
  const uint32_t u = 0xFFFFFFFFu;
  V2_CHECK(w6d::launch_gdn_prefill_stateful_warp(nullptr, a, a, a, a, a, a, 1u, 1u, 1u, 64u, 16u,
                                                 4u, 4u, 4u, nullptr) == cudaErrorInvalidValue);
  V2_CHECK(
      w6d::launch_gdn_prefill_stateful_warp(a + 1, a, a, a, a, a, a, 1u, 1u, 1u, 64u, 16u, 4u, 4u,
                                            4u, nullptr) ==
      cudaErrorInvalidValue);  // misaligned: the warp launcher itself never runs the scalar kernel
  V2_CHECK(q4pre::launch_gdn_prefill_stateful_fp32(a, a, a, a, nullptr, a, a, 1u, 1u, 1u, 64u, 16u,
                                                   4u, 4u, 4u, nullptr) == cudaErrorInvalidValue);
  V2_CHECK(q4pre::launch_gdn_prefill_stateful_fp32(a, a, a, a, a, a, a, 1u, 1u, 1u, 96u, 16u, 4u,
                                                   4u, 4u, nullptr) == cudaErrorInvalidValue);
  V2_CHECK(q4pre::launch_gdn_prefill_stateful_fp32(a + 1, a, a, a, a, a, a, u, 1u, 1u, 64u, 16u, u,
                                                   4u, 4u, nullptr) ==
           cudaErrorInvalidValue);  // extent overflow wins over the misaligned scalar route
  static uint16_t h[8];
  V2_CHECK(q4pre::launch_gdn_conv_prep(a, a, a, a, h, h, a, a, a, nullptr, 1u, 3u, 4u, 1u, 1u, 1u,
                                       1u, nullptr) == cudaErrorInvalidValue);
  V2_CHECK(q4pre::launch_gdn_conv_prep(a, a, a, a, h, h, a, a, a, a, 1u, 4u, 4u, 1u, 1u, 1u, 1u,
                                       nullptr) ==
           cudaErrorInvalidValue);  // conv_dim != 2 * nk * dk + nv * dv
  // Direct fused conv + norm launcher: validates its own arguments (no caller-supplied plan to forge).
  for (int i = 0; i < 4; ++i) {
    float* p[4] = {a, a, a, a};
    p[i] = nullptr;
    V2_CHECK(w6d::launch_gdn_conv_norm_prefill(p[0], p[1], p[2], p[3], 9u, 3u, 1u, 1u, nullptr) ==
             cudaErrorInvalidValue);
  }
  const uint32_t conv_bad[8][4] = {
      {0, 3, 1, 1},      {9, 0, 1, 1}, {9, 3, 0, 1},           {9, 3, 1, 0},
      {9, 1024, 1, 129}, {9, 7, 1, 4}, {9, 0x80000000u, 1, 1}, {65535u * 8u + 1u, 3, 1, 1}};
  for (const auto& s : conv_bad) {
    V2_CHECK(w6d::launch_gdn_conv_norm_prefill(a, a, a, a, s[0], s[1], s[2], s[3], nullptr) ==
             cudaErrorInvalidValue);
  }
  V2_CHECK(q4pre::launch_moe_prefill_sum_shared(a, nullptr, a, a, 1u, 1u, 4u, nullptr) ==
           cudaErrorInvalidValue);
  V2_CHECK(q4pre::launch_moe_prefill_sum_shared(a, a, a, a, 1u, 0u, 4u, nullptr) ==
           cudaErrorInvalidValue);
  V2_CHECK(q4pre::launch_moe_prefill_sum_shared(a, a, a, a, u, u, 1u << 20u, nullptr) ==
           cudaErrorInvalidValue);
  // Direct float4 combine launcher: anything but a `vec4` plan of its own arguments is rejected.
  for (int i = 0; i < 4; ++i) {
    float* p[4] = {a, a, a, a};
    p[i] = nullptr;
    V2_CHECK(w6d::launch_moe_sum_shared_v4(p[0], p[1], p[2], p[3], 3u, 2u, 8u, nullptr) ==
             cudaErrorInvalidValue);
  }
  const auto v4 = [a](uint32_t ms, uint32_t md, uint32_t mo, uint32_t T, uint32_t topk,
                      uint32_t D) {
    return w6d::launch_moe_sum_shared_v4(a + ms, a, a + md, a + mo, T, topk, D, nullptr);
  };
  V2_CHECK(v4(1u, 0u, 0u, 3u, 2u, 8u) == cudaErrorInvalidValue &&
           v4(0u, 2u, 0u, 3u, 2u, 8u) == cudaErrorInvalidValue &&
           v4(0u, 0u, 3u, 3u, 2u, 8u) == cudaErrorInvalidValue);  // misaligned slots / sd / out
  V2_CHECK(v4(0u, 0u, 0u, 3u, 2u, 6u) == cudaErrorInvalidValue);  // D % 4 != 0 (scalar route)
  V2_CHECK(v4(0u, 0u, 0u, 0u, 2u, 8u) == cudaErrorInvalidValue &&
           v4(0u, 0u, 0u, 3u, 0u, 8u) == cudaErrorInvalidValue &&
           v4(0u, 0u, 0u, 3u, 2u, 0u) == cudaErrorInvalidValue);       // zero dims
  V2_CHECK(v4(0u, 0u, 0u, 65536u, 1u, 4u) == cudaErrorInvalidValue);   // T > 65535 (grid y)
  V2_CHECK(v4(0u, 0u, 0u, u, u, 1u << 20u) == cudaErrorInvalidValue);  // slots extent > PTRDIFF_MAX
  return true;
}
#endif

inline bool run_all_wave6d_tests() {
  bool ok = test_span_ok() && test_gdn_plan() && test_conv_plan() && test_conv_norm_plan() &&
            test_moe_sum_plan() && test_warp_lane_model();
#if defined(ERALLM_HAS_CUDA)
  ok = ok && test_gdn_launchers_reject();
#endif
  return ok;
}

}  // namespace w6d_test
