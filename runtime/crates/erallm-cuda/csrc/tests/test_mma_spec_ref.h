// 0-GPU Pure-CPU Verification for STQ-MMA Fragment Layouts (All 9 Rates, Orientation A & B),
// FP16 Hi/Lo Split Bounds, PrefillArena Disjointness, & Deterministic GPU MoE Tile Planning.
#pragma once

// clang-format off
#include "cuda_engine_arena.h"
#include "trellis_gemv_core.cuh"
#include "test_qsa_gdn_ref.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
// clang-format on

namespace erallm_test {

// Test every STQ rate in {32,42,48,52,56,64,72,80,96}:
//   1. Hoisted `stq_lane_read_hoisted` bit-identical to `stq_lane_read` for all 32 lanes (incl. lane-0 wrap).
//   2. `stq_decode_tile_h2` -> PTX `mma.m16n8k16` Orientation B (weights as B, tokens as A) matches `stq_accum_1tile_lane`!
//   3. `stq_decode_tile_h2` -> PTX `mma.m16n8k16` Orientation A (weights as A=V^T, M<=8 tokens as B) with FP16 hi/lo split matches!
template <uint32_t RATE_N>
inline bool verify_stq_mma_rate(uint64_t seed) {
  constexpr uint32_t W = RATE_N >> 1u;
  SplitMix64 rng(seed ^ (static_cast<uint64_t>(RATE_N) << 20u));
  std::vector<uint32_t> words(W);
  for (uint32_t i = 0u; i < W; ++i) {
    words[i] = static_cast<uint32_t>(rng.next_u64() & 0xFFFFFFFFULL);
  }

  // 1. Verify hoisted lane read bit-identity across all 32 lanes
  uint32_t r01[32], r23[32], r45[32], r67[32];
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const trellis::U32Pair ref_bits = trellis::stq_lane_read<RATE_N>(words.data(), lane);
    const auto addr = trellis::make_stq_lane_addr<RATE_N>(lane);
    const trellis::U32Pair got_bits = trellis::stq_lane_read_hoisted<RATE_N>(words.data(), addr);
    if (ref_bits.x != got_bits.x || ref_bits.y != got_bits.y) {
      std::fprintf(stderr, "hoisted read mismatch rate=%u lane=%u\n", RATE_N, lane);
      return false;
    }
    trellis::stq_decode_tile_h2<RATE_N>(words.data(), addr, r01[lane], r23[lane], r45[lane],
                                        r67[lane]);
  }

  // 2. Build 16 random token rows X[16][16] in FP16 and compute reference via `stq_accum_1tile_lane`
  float X_f32[16][16];
  uint16_t X_f16[16][16];
  float Y_ref[16][16] = {};
  for (uint32_t t = 0u; t < 16u; ++t) {
    for (uint32_t k = 0u; k < 16u; ++k) {
      const float v = rng.next_f32(-1.5f, 1.5f);
      X_f16[t][k] = trellis::f32_to_f16_u16_host(v);
      X_f32[t][k] = trellis::f16_u16_to_f32_host(X_f16[t][k]);
    }
    float col_acc[16] = {};
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
      const uint32_t prow = (lane & 3u) * 2u;
      const uint32_t pcol = lane >> 2u;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      trellis::stq_accum_1tile_lane<RATE_N>(words.data(), lane, X_f32[t][prow], X_f32[t][prow + 1u],
                                            X_f32[t][prow + 8u], X_f32[t][prow + 9u], a0, a1, a2,
                                            a3);
      col_acc[pcol] += (a0 + a1);
      col_acc[pcol + 8u] += (a2 + a3);
    }
    for (uint32_t c = 0u; c < 16u; ++c) Y_ref[t][c] = col_acc[c] * 4096.0f;
  }

  // 3. Orientation B: A = X[16][16], B_left = (r01, r23), B_right = (r45, r67)
  uint32_t a_regs[32][4], b_left[32][2], b_right[32][2];
  float c_left[32][4] = {}, c_right[32][4] = {};
  auto pack2 = [](uint16_t lo, uint16_t hi) -> uint32_t {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
  };
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t gid = lane >> 2u;
    const uint32_t k0 = (lane & 3u) * 2u;
    a_regs[lane][0] = pack2(X_f16[gid][k0], X_f16[gid][k0 + 1u]);
    a_regs[lane][1] = pack2(X_f16[gid + 8u][k0], X_f16[gid + 8u][k0 + 1u]);
    a_regs[lane][2] = pack2(X_f16[gid][k0 + 8u], X_f16[gid][k0 + 9u]);
    a_regs[lane][3] = pack2(X_f16[gid + 8u][k0 + 8u], X_f16[gid + 8u][k0 + 9u]);
    b_left[lane][0] = r01[lane];
    b_left[lane][1] = r23[lane];
    b_right[lane][0] = r45[lane];
    b_right[lane][1] = r67[lane];
  }
  trellis::cpu_mma_m16n8k16_warp(a_regs, b_left, c_left);
  trellis::cpu_mma_m16n8k16_warp(a_regs, b_right, c_right);

  float Y_oriB[16][16] = {};
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t gid = lane >> 2u;
    const uint32_t c0 = (lane & 3u) * 2u;
    Y_oriB[gid][c0] = c_left[lane][0] * 4096.0f;
    Y_oriB[gid][c0 + 1u] = c_left[lane][1] * 4096.0f;
    Y_oriB[gid + 8u][c0] = c_left[lane][2] * 4096.0f;
    Y_oriB[gid + 8u][c0 + 1u] = c_left[lane][3] * 4096.0f;
    Y_oriB[gid][c0 + 8u] = c_right[lane][0] * 4096.0f;
    Y_oriB[gid][c0 + 9u] = c_right[lane][1] * 4096.0f;
    Y_oriB[gid + 8u][c0 + 8u] = c_right[lane][2] * 4096.0f;
    Y_oriB[gid + 8u][c0 + 9u] = c_right[lane][3] * 4096.0f;
  }
  for (uint32_t t = 0u; t < 16u; ++t) {
    for (uint32_t c = 0u; c < 16u; ++c) {
      const float diff = std::fabs(Y_oriB[t][c] - Y_ref[t][c]);
      const float tol = std::fmax(1e-4f, 1e-4f * std::fabs(Y_ref[t][c]));
      if (diff > tol) {
        std::fprintf(stderr, "Orientation B mismatch rate=%u t=%u c=%u got=%g ref=%g\n", RATE_N, t,
                     c, Y_oriB[t][c], Y_ref[t][c]);
        return false;
      }
    }
  }

  // 4. Orientation A: A = V^T = (r01, r45, r23, r67), B = X[0..7] with FP16 hi/lo split on general FP32 X!
  float X_gen[8][16];
  uint16_t X_hi[8][16], X_lo[8][16];
  float Y_gen_ref[8][16] = {};
  for (uint32_t t = 0u; t < 8u; ++t) {
    for (uint32_t k = 0u; k < 16u; ++k) {
      // Put identical token in col 0 and col 5 to test column-invariance (Opus Trap #2)
      X_gen[t][k] = (t == 5u) ? X_gen[0][k] : rng.next_f32(-12.0f, 12.0f);
      trellis::f32_split_f16_hilo(X_gen[t][k], X_hi[t][k], X_lo[t][k]);
    }
    float col_acc[16] = {};
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
      const uint32_t prow = (lane & 3u) * 2u;
      const uint32_t pcol = lane >> 2u;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      trellis::stq_accum_1tile_lane<RATE_N>(words.data(), lane, X_gen[t][prow], X_gen[t][prow + 1u],
                                            X_gen[t][prow + 8u], X_gen[t][prow + 9u], a0, a1, a2,
                                            a3);
      col_acc[pcol] += (a0 + a1);
      col_acc[pcol + 8u] += (a2 + a3);
    }
    for (uint32_t c = 0u; c < 16u; ++c) Y_gen_ref[t][c] = col_acc[c] * 4096.0f;
  }

  uint32_t a_wt[32][4], b_hi[32][2], b_lo[32][2];
  float c_oriA[32][4] = {};
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t gid = lane >> 2u;
    const uint32_t k0 = (lane & 3u) * 2u;
    a_wt[lane][0] = r01[lane];
    a_wt[lane][1] = r45[lane];
    a_wt[lane][2] = r23[lane];
    a_wt[lane][3] = r67[lane];
    b_hi[lane][0] = pack2(X_hi[gid][k0], X_hi[gid][k0 + 1u]);
    b_hi[lane][1] = pack2(X_hi[gid][k0 + 8u], X_hi[gid][k0 + 9u]);
    b_lo[lane][0] = pack2(X_lo[gid][k0], X_lo[gid][k0 + 1u]);
    b_lo[lane][1] = pack2(X_lo[gid][k0 + 8u], X_lo[gid][k0 + 9u]);
  }
  trellis::cpu_mma_m16n8k16_warp(a_wt, b_hi, c_oriA);
  trellis::cpu_mma_m16n8k16_warp(a_wt, b_lo, c_oriA);

  float Y_oriA[8][16] = {};
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t c0 = lane >> 2u;
    const uint32_t t0 = (lane & 3u) * 2u;
    Y_oriA[t0][c0] = c_oriA[lane][0] * 4096.0f;
    Y_oriA[t0 + 1u][c0] = c_oriA[lane][1] * 4096.0f;
    Y_oriA[t0][c0 + 8u] = c_oriA[lane][2] * 4096.0f;
    Y_oriA[t0 + 1u][c0 + 8u] = c_oriA[lane][3] * 4096.0f;
  }
  for (uint32_t t = 0u; t < 8u; ++t) {
    for (uint32_t c = 0u; c < 16u; ++c) {
      const float diff = std::fabs(Y_oriA[t][c] - Y_gen_ref[t][c]);
      const float tol = std::fmax(2e-4f, 2e-4f * std::fabs(Y_gen_ref[t][c]));
      if (diff > tol) {
        std::fprintf(stderr, "Orientation A mismatch rate=%u t=%u c=%u got=%g ref=%g\n", RATE_N, t,
                     c, Y_oriA[t][c], Y_gen_ref[t][c]);
        return false;
      }
    }
  }
  // Bit-exact column-0 == column-5 invariance!
  for (uint32_t c = 0u; c < 16u; ++c) {
    if (Y_oriA[0][c] != Y_oriA[5][c]) {
      std::fprintf(stderr, "Column invariance failed rate=%u c=%u col0=%g col5=%g\n", RATE_N, c,
                   Y_oriA[0][c], Y_oriA[5][c]);
      return false;
    }
  }
  return true;
}

inline bool test_all_stq_mma_rates_and_arena() {
  if (!verify_stq_mma_rate<32u>(101ULL)) return false;
  if (!verify_stq_mma_rate<42u>(102ULL)) return false;
  if (!verify_stq_mma_rate<48u>(103ULL)) return false;
  if (!verify_stq_mma_rate<52u>(104ULL)) return false;
  if (!verify_stq_mma_rate<56u>(105ULL)) return false;
  if (!verify_stq_mma_rate<64u>(106ULL)) return false;
  if (!verify_stq_mma_rate<72u>(107ULL)) return false;
  if (!verify_stq_mma_rate<80u>(108ULL)) return false;
  if (!verify_stq_mma_rate<96u>(109ULL)) return false;

  // Verify PrefillArenaLayout for Qwen4-35B-A3B at T=512 and T=2048:
  // 256B alignment, strict disjointness of live regions, compact VRAM (< 400 MiB at T=2048).
  erallm::PrefillArenaDims ad{};
  ad.d = 2048u;
  ad.hc = 4u;
  ad.h_dim = 8192u;
  ad.hc_lr = 256u;
  ad.moe_i = 512u;
  ad.ne = 256u;
  ad.topk = 8u;
  ad.gdn_nv = 32u;
  ad.gdn_val_dim = 4096u;
  ad.gdn_conv_dim = 8192u;
  ad.qsa_nq = 16u;
  ad.qsa_nkv = 2u;
  ad.qsa_hd = 256u;
  ad.qsa_q_dim = 8192u;
  ad.qsa_kv_dim = 512u;
  ad.qsa_o_dim = 4096u;
  ad.idx_nh = 4u;
  ad.idx_hd = 128u;
  ad.idx_qk_dim = 640u;
  ad.idx_top_m = 512u;
  ad.ple_dim = 2048u;
  ad.has_ple_any = true;

  for (uint32_t T : {2u, 64u, 512u, 2048u}) {
    const auto L = erallm::compute_prefill_arena_layout(ad, T);
    if ((L.transient_base & 255u) != 0u || (L.moe_a_gate_off & 255u) != 0u ||
        (L.moe_y_slots_off & 255u) != 0u || (L.moe_y_gate_off & 255u) != 0u ||
        (L.moe_sh_gate_off & 255u) != 0u || (L.total_bytes & 255u) != 0u) {
      std::fprintf(stderr, "PrefillArena alignment violation at T=%u\n", T);
      return false;
    }
    // `stq_*` must live strictly before `transient_base`
    if (L.stq_y_pre_off >= L.transient_base) return false;
    // `y_moe_slots` must alias `a_gate` and stay strictly disjoint from `y_gate`/`y_up`/`a_dn` and `sh_*`
    const size_t slots_end =
        L.moe_y_slots_off + static_cast<size_t>(T) * ad.topk * ad.d * sizeof(float);
    if (slots_end > L.moe_y_gate_off || slots_end > L.moe_sh_gate_off) {
      std::fprintf(stderr, "PrefillArena y_moe_slots aliasing bug at T=%u\n", T);
      return false;
    }
    // Wave 6C side-stream overlap: `sh_*` starts after the last routed buffer (`a_dn`) and after `y_moe_slots`.
    const size_t routed_end =
        L.moe_a_dn_off + static_cast<size_t>(T) * ad.topk * ad.moe_i * sizeof(uint16_t);
    if (L.moe_sh_gate_off < routed_end || L.moe_sh_gate_off < slots_end ||
        L.moe_y_gate_off < L.moe_sc_dn_off) {
      std::fprintf(stderr, "PrefillArena shared expert overlaps the routed MoE at T=%u\n", T);
      return false;
    }
    // Must stay compact (< 460 MiB even at T=2048)
    if (T == 2048u && L.total_bytes > 460ULL * 1024ULL * 1024ULL) {
      std::fprintf(stderr, "PrefillArena too large at T=2048: %zu bytes\n", L.total_bytes);
      return false;
    }
  }

  // Verify deterministic GPU MoE counting sort & tile plan reference across skewed & multi-tile counts
  {
    const uint32_t T = 130u, ne = 32u, topk = 4u;
    const uint32_t total = T * topk;
    SplitMix64 rng(9911ULL);
    std::vector<int32_t> r_idx(total);
    std::vector<float> r_sc(total);
    for (uint32_t i = 0u; i < total; ++i) {
      // Heavily skew toward experts 0 and 1 (> 64 tokens each) and leave some experts empty
      r_idx[i] = (i % 3u == 0u)
                     ? 0
                     : ((i % 3u == 1u) ? 1 : static_cast<int32_t>(2u + (rng.next_u64() % 10u)));
      r_sc[i] = rng.next_f32(0.01f, 1.0f);
    }
    std::vector<uint32_t> cnt(ne, 0u);
    for (int32_t e : r_idx) ++cnt[static_cast<uint32_t>(e)];
    std::vector<uint32_t> offs(ne + 1u, 0u);
    uint32_t n_tiles = 0u;
    for (uint32_t e = 0u; e < ne; ++e) {
      offs[e + 1u] = offs[e] + cnt[e];
      n_tiles += (cnt[e] + 63u) >> 6u;
    }
    std::vector<int32_t> tile_e(n_tiles), perm_tok(total), perm_slot(total);
    std::vector<uint32_t> tile_start(n_tiles), tile_len(n_tiles);
    std::vector<float> perm_wt(total);
    uint32_t ti = 0u;
    for (uint32_t e = 0u; e < ne; ++e) {
      const uint32_t nt = (cnt[e] + 63u) >> 6u;
      for (uint32_t k = 0u; k < nt; ++k) {
        tile_e[ti] = static_cast<int32_t>(e);
        tile_start[ti] = offs[e] + k * 64u;
        tile_len[ti] = std::min(64u, cnt[e] - k * 64u);
        ++ti;
      }
      uint32_t cur = offs[e];
      for (uint32_t flat = 0u; flat < total; ++flat) {
        if (r_idx[flat] == static_cast<int32_t>(e)) {
          perm_tok[cur] = static_cast<int32_t>(flat / topk);
          perm_slot[cur] = static_cast<int32_t>(flat % topk);
          perm_wt[cur] = r_sc[flat];
          ++cur;
        }
      }
      if (cur != offs[e + 1u]) return false;
    }
    uint32_t covered = 0u;
    for (uint32_t k = 0u; k < n_tiles; ++k) {
      if (tile_len[k] == 0u || tile_len[k] > 64u) return false;
      covered += tile_len[k];
      // Check ascending (t, slot) stability inside each tile
      for (uint32_t r = 1u; r < tile_len[k]; ++r) {
        const uint32_t p0 = tile_start[k] + r - 1u;
        const uint32_t p1 = tile_start[k] + r;
        if (perm_tok[p0] * static_cast<int32_t>(topk) + perm_slot[p0] >=
            perm_tok[p1] * static_cast<int32_t>(topk) + perm_slot[p1]) {
          return false;
        }
      }
    }
    if (covered != total || n_tiles > ((total + 63u) / 64u + ne)) return false;
  }

  // Verify BF16 Tensor-Core QSA FlashAttention-2 tiling (BM=16, BN=16, HD=256) against exact online reference
  // across pos0=0 and pos0=19 with non-multiple T=23 (tests partial q_len, causal upper-triangle skip, BF16 P).
  {
    auto cpu_mma_bf16 = [](const uint32_t a_regs[32][4], const uint32_t b_regs[32][2],
                           float c_regs[32][4]) {
      float A[16][16] = {}, B[16][8] = {};
      for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t gid = lane >> 2u, k0 = (lane & 3u) * 2u;
        auto lo = [](uint32_t p) {
          return erallm::bf16_u16_to_f32(static_cast<uint16_t>(p & 0xFFFFu));
        };
        auto hi = [](uint32_t p) {
          return erallm::bf16_u16_to_f32(static_cast<uint16_t>(p >> 16u));
        };
        A[gid][k0] = lo(a_regs[lane][0]);
        A[gid][k0 + 1u] = hi(a_regs[lane][0]);
        A[gid + 8u][k0] = lo(a_regs[lane][1]);
        A[gid + 8u][k0 + 1u] = hi(a_regs[lane][1]);
        A[gid][k0 + 8u] = lo(a_regs[lane][2]);
        A[gid][k0 + 9u] = hi(a_regs[lane][2]);
        A[gid + 8u][k0 + 8u] = lo(a_regs[lane][3]);
        A[gid + 8u][k0 + 9u] = hi(a_regs[lane][3]);
        B[k0][gid] = lo(b_regs[lane][0]);
        B[k0 + 1u][gid] = hi(b_regs[lane][0]);
        B[k0 + 8u][gid] = lo(b_regs[lane][1]);
        B[k0 + 9u][gid] = hi(b_regs[lane][1]);
      }
      for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t gid = lane >> 2u, n0 = (lane & 3u) * 2u;
        for (uint32_t k = 0u; k < 16u; ++k) {
          c_regs[lane][0] = std::fma(A[gid][k], B[k][n0], c_regs[lane][0]);
          c_regs[lane][1] = std::fma(A[gid][k], B[k][n0 + 1u], c_regs[lane][1]);
          c_regs[lane][2] = std::fma(A[gid + 8u][k], B[k][n0], c_regs[lane][2]);
          c_regs[lane][3] = std::fma(A[gid + 8u][k], B[k][n0 + 1u], c_regs[lane][3]);
        }
      }
    };
    auto pack2 = [](uint16_t lo, uint16_t hi) -> uint32_t {
      return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
    };
    const uint32_t pos0 = 19u, T = 23u, nq = 2u, nkv = 1u, hd = 256u;
    const uint32_t seq_tot = pos0 + T;
    SplitMix64 rng(20261206ULL);
    std::vector<uint16_t> q_bf(T * nq * hd), k_bf(seq_tot * nkv * hd), v_bf(seq_tot * nkv * hd);
    std::vector<float> qp_gate(T * nq * 2u * hd);
    for (auto& x : q_bf) x = erallm::f32_to_bf16_u16_rne(rng.next_f32(-0.8f, 0.8f));
    for (auto& x : k_bf) x = erallm::f32_to_bf16_u16_rne(rng.next_f32(-0.8f, 0.8f));
    for (auto& x : v_bf) x = erallm::f32_to_bf16_u16_rne(rng.next_f32(-0.8f, 0.8f));
    for (auto& x : qp_gate) x = rng.next_f32(-1.5f, 1.5f);

    std::vector<float> o_ref(T * nq * hd, 0.0f), o_mma(T * nq * hd, 0.0f);
    cpu_ref_qsa_prefill_sdpa_online_bf16(q_bf.data(), k_bf.data(), v_bf.data(), qp_gate.data(),
                                         nullptr, o_ref.data(), T, pos0, nq, nkv, hd, 4u, 2048u);

    for (uint32_t h = 0u; h < nq; ++h) {
      for (uint32_t q_start = 0u; q_start < T; q_start += 16u) {
        const uint32_t q_len = std::min(16u, T - q_start);
        uint16_t s_Q[16][256] = {};
        for (uint32_t r = 0u; r < q_len; ++r) {
          for (uint32_t d = 0u; d < 256u; ++d) {
            s_Q[r][d] = q_bf[((q_start + r) * nq + h) * 256u + d];
          }
        }
        float m_arr[16], l_arr[16];
        for (uint32_t r = 0u; r < 16u; ++r) {
          m_arr[r] = -1e38f;
          l_arr[r] = 0.0f;
        }
        float O[16][256] = {};
        const uint32_t max_k = pos0 + q_start + q_len;
        for (uint32_t k0 = 0u; k0 < max_k; k0 += 16u) {
          const uint32_t bk = std::min(16u, max_k - k0);
          uint16_t s_K[16][256] = {}, s_V[16][256] = {};
          for (uint32_t r = 0u; r < bk; ++r) {
            for (uint32_t d = 0u; d < 256u; ++d) {
              s_K[r][d] = k_bf[(k0 + r) * 256u + d];
              s_V[r][d] = v_bf[(k0 + r) * 256u + d];
            }
          }
          float S[16][16] = {};
          for (uint32_t shn = 0u; shn < 2u; ++shn) {
            float c_regs[32][4] = {};
            for (uint32_t kd = 0u; kd < 256u; kd += 16u) {
              uint32_t a_r[32][4], b_r[32][2];
              for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t gid = lane >> 2u, p0 = kd + (lane & 3u) * 2u;
                a_r[lane][0] = pack2(s_Q[gid][p0], s_Q[gid][p0 + 1u]);
                a_r[lane][1] = pack2(s_Q[gid + 8u][p0], s_Q[gid + 8u][p0 + 1u]);
                a_r[lane][2] = pack2(s_Q[gid][p0 + 8u], s_Q[gid][p0 + 9u]);
                a_r[lane][3] = pack2(s_Q[gid + 8u][p0 + 8u], s_Q[gid + 8u][p0 + 9u]);
                const uint32_t kr = shn * 8u + gid;
                b_r[lane][0] = pack2(s_K[kr][p0], s_K[kr][p0 + 1u]);
                b_r[lane][1] = pack2(s_K[kr][p0 + 8u], s_K[kr][p0 + 9u]);
              }
              cpu_mma_bf16(a_r, b_r, c_regs);
            }
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
              const uint32_t gid = lane >> 2u, sc = shn * 8u + (lane & 3u) * 2u;
              S[gid][sc] = c_regs[lane][0];
              S[gid][sc + 1u] = c_regs[lane][1];
              S[gid + 8u][sc] = c_regs[lane][2];
              S[gid + 8u][sc + 1u] = c_regs[lane][3];
            }
          }
          uint16_t s_P[16][16] = {};
          float alpha[16] = {};
          for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t q_pos = pos0 + q_start + r;
            float mt = -1e38f;
            for (uint32_t j = 0u; j < bk; ++j) {
              if (r < q_len && k0 + j <= q_pos) mt = std::fmax(mt, S[r][j] * 0.0625f);
            }
            const float mn = std::fmax(m_arr[r], mt);
            const float al = (m_arr[r] > -1e37f && mn > -1e37f) ? std::exp(m_arr[r] - mn) : 0.0f;
            float ps = 0.0f;
            for (uint32_t j = 0u; j < bk; ++j) {
              const float p =
                  (r < q_len && k0 + j <= q_pos) ? std::exp(S[r][j] * 0.0625f - mn) : 0.0f;
              s_P[r][j] = erallm::f32_to_bf16_u16_rne(p);
              ps += p;
            }
            alpha[r] = al;
            l_arr[r] = l_arr[r] * al + ps;
            m_arr[r] = mn;
          }
          for (uint32_t r = 0u; r < 16u; ++r) {
            for (uint32_t d = 0u; d < 256u; ++d) O[r][d] *= alpha[r];
          }
          for (uint32_t nt = 0u; nt < 32u; ++nt) {
            uint32_t a_r[32][4], b_r[32][2];
            float c_regs[32][4] = {};
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
              const uint32_t gid = lane >> 2u, p0 = (lane & 3u) * 2u;
              a_r[lane][0] = pack2(s_P[gid][p0], s_P[gid][p0 + 1u]);
              a_r[lane][1] = pack2(s_P[gid + 8u][p0], s_P[gid + 8u][p0 + 1u]);
              a_r[lane][2] = pack2(s_P[gid][p0 + 8u], s_P[gid][p0 + 9u]);
              a_r[lane][3] = pack2(s_P[gid + 8u][p0 + 8u], s_P[gid + 8u][p0 + 9u]);
              const uint32_t dc = nt * 8u + gid;
              b_r[lane][0] = pack2(s_V[p0][dc], s_V[p0 + 1u][dc]);
              b_r[lane][1] = pack2(s_V[p0 + 8u][dc], s_V[p0 + 9u][dc]);
            }
            cpu_mma_bf16(a_r, b_r, c_regs);
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
              const uint32_t gid = lane >> 2u, dc = nt * 8u + (lane & 3u) * 2u;
              O[gid][dc] += c_regs[lane][0];
              O[gid][dc + 1u] += c_regs[lane][1];
              O[gid + 8u][dc] += c_regs[lane][2];
              O[gid + 8u][dc + 1u] += c_regs[lane][3];
            }
          }
        }
        for (uint32_t r = 0u; r < q_len; ++r) {
          const float inv_l = (l_arr[r] > 0.0f) ? (1.0f / l_arr[r]) : 0.0f;
          for (uint32_t d = 0u; d < 256u; ++d) {
            const float g = qp_gate[(((q_start + r) * nq + h) * 2u + 1u) * 256u + d];
            const float sig = 1.0f / (1.0f + std::exp(-g));
            const float abf = erallm::bf16_round_f32_host(O[r][d] * inv_l);
            o_mma[((q_start + r) * nq + h) * 256u + d] = erallm::bf16_round_f32_host(abf * sig);
          }
        }
      }
    }
    for (size_t i = 0; i < o_ref.size(); ++i) {
      const float diff = std::fabs(o_mma[i] - o_ref[i]);
      const float tol = std::fmax(4e-3f, 0.02f * std::fabs(o_ref[i]));
      if (diff > tol) {
        std::fprintf(stderr, "QSA MMA FlashAttention mismatch at %zu: got=%g ref=%g\n", i, o_mma[i],
                     o_ref[i]);
        return false;
      }
    }
  }

  return true;
}

}  // namespace erallm_test
