// CUDA Wave 5B decode contract tests (0-GPU, host FP32 CPU models of the device index / reduction order):
//   - ERALLM_CUDA_WAVE5_L2_STREAM / ERALLM_CUDA_WAVE5_HC_SPLITK env parsing and the SM80+ fail-fast probe
//     core (fake queries: cached verdicts, uncached raw query errors incl. 222, `major < 8` early-out).
//   - Argument contracts (16B RATE_N = 96 trellis, HC4 split-K pointers / shapes, write + RMSNorm bounds),
//     plus linked launcher rejections before any CUDA call (ERALLM_TEST_LINK_CABI + ERALLM_HAS_CUDA).
//   - Part A: RATE_N = 96 3-stage cp.async ring (12 x 16B chunks, slot rotation) vs `stq_lane_read_hoisted<96>`
//     on all 32 lanes, tile-by-tile accumulation vs the baseline 2-tile order, `_cs` plumbing on 9 rates.
//   - Part B: S_k = 4 / 64-thread split-K down + inject (inject rows at bid < hc, and w_inj == nullptr) and
//     the folded up/mix: M = 1 == M = 2..6 bit-exact per row (incl. 2^25, 1, -2^25 cancellation), <= 1 BF16
//     ULP vs the unsplit 256-thread baseline on random data, and the register-cached write + RMSNorm
//     bit-exact vs the baseline single-row and in-place multi-row kernels.
#pragma once

// clang-format off
#include "trellis_gemv_core.cuh"
#include "wave5_decode.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
// clang-format on

namespace w5b_test {

#define W5B_CHECK(cond)                                                                        \
  do {                                                                                         \
    if (!(cond)) {                                                                             \
      std::fprintf(stderr, "[FAIL] %s:%d: assertion failed: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                                            \
    }                                                                                          \
  } while (0)

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t u32() { return static_cast<uint32_t>(next() >> 32); }
  float uni() { return static_cast<float>(u32() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }
};

// ---- Host BF16 / activation mirrors (same formulas as q4math) ----
inline float bf(uint16_t u) {
  const uint32_t b = static_cast<uint32_t>(u) << 16u;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
inline uint16_t to_bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u)
    return static_cast<uint16_t>((u >> 16u) | 0x40u);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<uint16_t>(u >> 16u);
}
inline float bfr(float f) {
  return bf(to_bf(f));
}
inline float silu_h(float x) {
  return x / (1.0f + std::exp(-x));
}
inline float sigmoid_h(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}
inline int bf_ord(uint16_t u) {
  return (u & 0x8000u) ? -static_cast<int>(u & 0x7FFFu) : static_cast<int>(u);
}
inline int bf_ulp(uint16_t a, uint16_t b) {
  return std::abs(bf_ord(a) - bf_ord(b));
}

// `v += __shfl_xor_sync(v, off)` for off = 16..1 on 32 lanes; returns lane 0.
inline float warp_sum_emul(const float* in32) {
  float v[32];
  std::memcpy(v, in32, sizeof(v));
  for (uint32_t off = 16u; off > 0u; off >>= 1u) {
    float n[32];
    for (uint32_t l = 0u; l < 32u; ++l) n[l] = v[l] + v[l ^ off];
    std::memcpy(v, n, sizeof(v));
  }
  return v[0];
}

// ---------------------------------------------------------------------------------------------
// Env parsing + SM80 probe core
// ---------------------------------------------------------------------------------------------
inline bool test_env_and_probe() {
  using namespace w5;
  for (const char* name : {kEnvL2Stream, kEnvHcSplitK}) {
    W5B_CHECK(!parse_wave5_env(name, nullptr) && !parse_wave5_env(name, "") &&
              !parse_wave5_env(name, "0"));
    W5B_CHECK(parse_wave5_env(name, "1"));
    for (const char* bad : {"2", "true", "01", "10", " 1", "on", "-1"}) {
      bool threw = false;
      try {
        (void)parse_wave5_env(name, bad);
      } catch (const std::runtime_error& e) {
        threw = std::strstr(e.what(), name) != nullptr && std::strstr(e.what(), bad) != nullptr;
      }
      W5B_CHECK(threw);
    }
  }
  std::atomic<int> cache[64];
  for (auto& c : cache) c.store(kCapUnknown);
  int major_calls = 0, vers_calls = 0, major = 8, ptx = 89, bin = 89, e_major = 0, e_vers = 0;
  bool major_done = false;
  auto get_major = [&](int, int* m) {
    ++major_calls;
    *m = major;
    major_done = true;
    return e_major;
  };
  auto get_vers = [&](int, int* p, int* b) {
    ++vers_calls;
    *p = ptx;
    *b = bin;
    return e_vers;
  };
  bool sup = true;
  const char* why = nullptr;
  auto probe = [&](int dev) {
    return probe_sm80_impl(dev, cache, 3, get_major, get_vers, &sup, &why);
  };
  // sm_75 device: completed and cached before any function-attribute query.
  major = 7;
  W5B_CHECK(probe(0) == 0 && !sup && why != nullptr && std::strstr(why, "sm_80") != nullptr &&
            vers_calls == 0);
  W5B_CHECK(probe(0) == 0 && !sup && major_calls == 1 && vers_calls == 0 &&
            cache[0].load() == kCapNoDevice);
  // Raw query error 222 from the attribute query: propagated, uncached, never "unsupported".
  major = 8;
  e_vers = kErrUnsupportedPtx;
  W5B_CHECK(probe(1) == kErrUnsupportedPtx && !sup && why != nullptr &&
            cache[1].load() == kCapUnknown);
  const char* log_why = "x";
  W5B_CHECK(require_verdict(kErrUnsupportedPtx, sup, why, &log_why) == kErrUnsupportedPtx &&
            log_why == nullptr);
  e_vers = 0;
  e_major = 2;
  major_done = false;
  W5B_CHECK(probe(2) == 2 && major_done && !sup && cache[2].load() == kCapUnknown);
  e_major = 0;
  vers_calls = 0;
  W5B_CHECK(probe(1) == 0 && sup && why == nullptr && vers_calls == 3 &&
            cache[1].load() == kCapSupported);
  W5B_CHECK(probe(1) == 0 && sup && vers_calls == 3);  // cached verdict: no new queries
  bin = 75;                                            // sm_75 SASS on an Ampere+ device
  W5B_CHECK(probe(3) == 0 && !sup && std::strstr(why, "SASS") != nullptr &&
            cache[3].load() == kCapNoImage);
  bin = 89;
  ptx = 75;  // sm_75 PTX JIT
  W5B_CHECK(probe(4) == 0 && !sup && std::strstr(why, "PTX") != nullptr);
  ptx = 89;
  W5B_CHECK(probe(-1) == 0 && sup && why == nullptr);  // uncacheable id still completes
  W5B_CHECK(require_verdict(0, false, why, &log_why) == kErrUnsupportedPtx && log_why != nullptr);
  W5B_CHECK(require_verdict(0, true, nullptr, &log_why) == 0 && log_why == nullptr);
  return true;
}

// ---------------------------------------------------------------------------------------------
// Argument contracts
// ---------------------------------------------------------------------------------------------
inline bool test_arg_contracts() {
  using namespace w5;
  alignas(16) static uint32_t buf[256];
  const auto* b = reinterpret_cast<const uint8_t*>(buf);
  const void* a16 = b;
  const void* a8 = b + 8;
  const void* a4 = b + 4;
  const void* a2 = b + 2;
  const void* a1 = b + 1;
  // GEMV trellis alignment (16B for RATE_N=96, 4B for other rates) + split-K wrap + MoE counter alias.
  W5B_CHECK(dense_l2_trellis_ok(96, a16) && !dense_l2_trellis_ok(96, a4) &&
            !dense_l2_trellis_ok(96, a8));
  W5B_CHECK(dense_l2_trellis_ok(64, a4) && dense_l2_trellis_ok(42, a8) &&
            !dense_l2_trellis_ok(64, a2));
  W5B_CHECK(!dense_l2_trellis_ok(64, a1) && !dense_l2_trellis_ok(64, nullptr));
  W5B_CHECK(split_k_bounds_ok(1u << 24u, 32767u) && !split_k_bounds_ok(1u << 24u, 32768u));
  W5B_CHECK(ragged_moe_w5_shape_ok(1u << 24u, 1u << 24u, 16u, 32768u, 1u, 1u));
  W5B_CHECK(
      !ragged_moe_w5_shape_ok(128u, 1u << 24u, 16u, 32769u, 1u, 1u));  // gate/up counter alias
  W5B_CHECK(!ragged_moe_w5_shape_ok(1u << 24u, 128u, 16u, 32769u, 1u, 1u));  // down counter alias
  W5B_CHECK(!ragged_moe_w5_shape_ok(1u << 25u, 128u, 16u, 4u, 16384u, 1u));  // gu split-K wrap
  W5B_CHECK(!ragged_moe_w5_shape_ok(128u, 1u << 24u, 16u, 4u, 1u, 32768u));  // dn split-K wrap
  auto ok = [&](const void* normed, const void* w_dn, const void* w_up, const void* w_inj,
                const void* inj, const void* parts, uint32_t M, uint32_t D, uint32_t hc_lr,
                uint32_t hc) {
    return hc_splitk_args_ok(normed, w_dn, a2, a2, w_up, a2, a2, w_inj, inj, parts, a4, a2, M, D,
                             hc_lr, hc);
  };
  W5B_CHECK(ok(a16, a16, a8, a16, a2, a16, 1u, 2048u, 256u, 4u));
  W5B_CHECK(ok(a16, a16, a8, nullptr, nullptr, a16, 6u, 2048u, 256u, 4u));  // final head site
  W5B_CHECK(!ok(a16, a16, a8, a16, nullptr, a16, 1u, 2048u, 256u, 4u));     // inject half-present
  W5B_CHECK(!ok(a16, a16, a8, nullptr, a2, a16, 1u, 2048u, 256u, 4u));
  W5B_CHECK(!ok(a4, a16, a8, a16, a2, a16, 1u, 2048u, 256u, 4u) &&
            !ok(a16, a8, a8, a16, a2, a16, 1u, 2048u, 256u, 4u));
  W5B_CHECK(!ok(a16, a16, a4, a16, a2, a16, 1u, 2048u, 256u, 4u) &&
            !ok(a16, a16, a8, a8, a2, a16, 1u, 2048u, 256u, 4u));
  W5B_CHECK(!ok(a16, a16, a8, a16, a1, a16, 1u, 2048u, 256u, 4u) &&
            !ok(a16, a16, a8, a16, a2, a8, 1u, 2048u, 256u, 4u));
  W5B_CHECK(!ok(nullptr, a16, a8, a16, a2, a16, 1u, 2048u, 256u, 4u) &&
            !ok(a16, a16, a8, a16, a2, nullptr, 1u, 2048u, 256u, 4u));
  W5B_CHECK(!ok(a16, a16, a8, a16, a2, a16, 0u, 2048u, 256u, 4u) &&
            !ok(a16, a16, a8, a16, a2, a16, 7u, 2048u, 256u, 4u));
  W5B_CHECK(!ok(a16, a16, a8, a16, a2, a16, 1u, 2016u, 256u, 4u));  // h_dim = 8064, % 256 != 0
  W5B_CHECK(!ok(a16, a16, a8, a16, a2, a16, 1u, 2112u, 256u, 4u));  // D > 2048
  W5B_CHECK(!ok(a16, a16, a8, a16, a2, a16, 1u, 256u, 256u, 8u));   // hc != 4
  W5B_CHECK(ok(a16, a16, a8, a16, a2, a16, 1u, 64u, 256u, 4u));     // h_dim = 256
  W5B_CHECK(!ok(a16, a16, a8, a16, a2, a16, 1u, 2048u, 0u, 4u) &&
            !ok(a16, a16, a8, a16, a2, a16, 1u, 2048u, 96u, 4u));
  W5B_CHECK(!ok(a16, a16, a8, a16, a2, a16, 1u, 2048u, 2048u, 4u) &&
            !ok(a16, a16, a8, a16, a2, a16, 1u, 2048u, 256u, 0u));
  W5B_CHECK(!hc_splitk_args_ok(a16, a16, a1, a2, a8, a2, a2, nullptr, nullptr, a16, a4, nullptr, 1u,
                               2048u, 256u, 4u));
  W5B_CHECK(!hc_splitk_args_ok(a16, a16, a2, a1, a8, a2, a2, nullptr, nullptr, a16, a4, nullptr, 1u,
                               2048u, 256u, 4u));
  W5B_CHECK(!hc_splitk_args_ok(a16, a16, a2, a2, a8, a1, a2, nullptr, nullptr, a16, a4, nullptr, 1u,
                               2048u, 256u, 4u));
  W5B_CHECK(!hc_splitk_args_ok(a16, a16, a2, a2, a8, a2, a1, nullptr, nullptr, a16, a4, nullptr, 1u,
                               2048u, 256u, 4u));
  W5B_CHECK(!hc_splitk_args_ok(a16, a16, a2, a2, a8, a2, a2, nullptr, nullptr, a16, a2, nullptr, 1u,
                               2048u, 256u, 4u));
  W5B_CHECK(!hc_splitk_args_ok(a16, a16, a2, a2, a8, a2, a2, nullptr, nullptr, a16, a4, a1, 1u,
                               2048u, 256u, 4u));
  W5B_CHECK(hc_splitk_args_ok(a16, a16, a2, a2, a8, a2, a2, nullptr, nullptr, a16, a4, nullptr, 1u,
                              2048u, 256u, 4u));
  W5B_CHECK(!hc_splitk_args_ok(a16, a16, nullptr, a2, a8, a2, a2, nullptr, nullptr, a16, a4,
                               nullptr, 1u, 2048u, 256u, 4u));
  W5B_CHECK(!hc_splitk_args_ok(a16, a16, a2, a2, a8, a2, a2, nullptr, nullptr, a16, nullptr,
                               nullptr, 1u, 2048u, 256u, 4u));
  W5B_CHECK(hc_write_w5_args_ok(a4, a4, a2, a4, a4, a2, 6u, 2048u, 4u));
  W5B_CHECK(hc_write_w5_args_ok(a4, a4, a2, nullptr, a4, nullptr, 1u, 1024u, 4u));
  W5B_CHECK(
      !hc_write_w5_args_ok(a4, a4, a2, nullptr, a4, nullptr, 1u, 1000u, 4u));  // hc*D % 256 != 0
  W5B_CHECK(!hc_write_w5_args_ok(a4, a4, a2, a4, a4, a2, 1u, 256u, 8u));       // hc != 4
  W5B_CHECK(!hc_write_w5_args_ok(a4, a4, a2, a4, a4, a2, 1u, 2112u, 4u));      // D > 2048
  W5B_CHECK(!hc_write_w5_args_ok(a2, a4, a2, a4, a4, a2, 1u, 2048u, 4u) &&
            !hc_write_w5_args_ok(a4, a2, a2, a4, a4, a2, 1u, 2048u, 4u));
  W5B_CHECK(!hc_write_w5_args_ok(a4, a4, a1, a4, a4, a2, 1u, 2048u, 4u) &&
            !hc_write_w5_args_ok(a4, a4, a2, a2, a4, a2, 1u, 2048u, 4u));
  W5B_CHECK(!hc_write_w5_args_ok(a4, a4, a2, a4, a2, a2, 1u, 2048u, 4u) &&
            !hc_write_w5_args_ok(a4, a4, a2, a4, a4, a1, 1u, 2048u, 4u));
  W5B_CHECK(!hc_write_w5_args_ok(a4, a4, a2, a4, a4, nullptr, 1u, 2048u, 4u) &&
            !hc_write_w5_args_ok(a4, a4, nullptr, a4, a4, a2, 1u, 2048u, 4u));
  W5B_CHECK(!hc_write_w5_args_ok(a4, a4, a2, a4, a4, a2, 7u, 2048u, 4u) &&
            !hc_write_w5_args_ok(a4, a4, a2, a4, a4, a2, 1u, 2048u, 0u));
  // Partials: 25 KiB for M_max = 6, hc_lr = 256, hc = 4; inject rows mapped to bid < hc, all rows covered once.
  W5B_CHECK(hc_partials_floats(6u, 256u, 4u) * sizeof(float) == 24960u);
  for (bool inj : {true, false}) {
    std::vector<int> seen(260u, 0);
    const uint32_t rows = 256u + (inj ? 4u : 0u);
    for (uint32_t b = 0u; b < rows; ++b) {
      const HcSkRow r = hc_sk_map_block(b, inj, 256u, 4u);
      W5B_CHECK(r.row < 260u && r.inj == (r.row >= 256u) && (r.inj == (inj && b < 4u)));
      ++seen[r.row];
    }
    for (uint32_t r = 0u; r < 260u; ++r) W5B_CHECK(seen[r] == ((r < 256u || inj) ? 1 : 0));
  }
  W5B_CHECK(hc_partial_index(2u, 260u, 257u, 3u) == (2u * 260u + 257u) * 4u + 3u);
  return true;
}

// ---------------------------------------------------------------------------------------------
// Part A: RATE_N = 96 cp.async ring mirror (commit-group FIFO, copies publish only at wait_group)
// ---------------------------------------------------------------------------------------------
inline bool test_d96_ring() {
  using namespace w5;
  using trellis::StqLaneAddr;
  using trellis::U32Pair;
  Rng rng(0x5B96ull);
  constexpr uint32_t ot_total = 3u;
  const size_t row_stride_w = static_cast<size_t>(ot_total) * kD96Words;
  W5B_CHECK(kD96Chunks * 4u == kD96Words && (row_stride_w % 4u) == 0u);
  struct CommitGroup {
    bool valid;
    uint32_t slot;
    uint32_t tile;
  };
  for (uint32_t tk_cnt : {8u, 16u, 24u, 32u, 128u}) {
    std::vector<uint32_t> tr(static_cast<size_t>(tk_cnt) * row_stride_w);
    for (auto& w : tr) w = rng.u32();
    std::vector<float> xs(static_cast<size_t>(tk_cnt) * 16u);
    for (auto& x : xs) x = rng.uni();
    const uint32_t* wp = tr.data() + kD96Words;  // ot = 1 (16B aligned offset: 192 B)
    uint32_t ring[kD96RingWords];
    std::memset(ring, 0xA5, sizeof(ring));
    uint32_t wr = 0u, rd = 0u;
    int64_t visible[kD96Pipe] = {-1, -1, -1};
    bool inflight[kD96Pipe] = {false, false, false};
    std::vector<CommitGroup> fifo;
    auto issue = [&](uint32_t t) -> bool {
      if (t < tk_cnt) {
        if (inflight[wr]) return false;
        inflight[wr] = true;
        fifo.push_back({true, wr, t});
      } else {
        fifo.push_back({false, wr, 0u});  // empty commit group drains final copies
      }
      wr = d96_next_slot(wr);
      return true;
    };
    auto wait_group = [&](size_t keep) {
      while (fifo.size() > keep) {
        const CommitGroup g = fifo.front();
        fifo.erase(fifo.begin());
        if (g.valid) {
          for (uint32_t lane = 0u; lane < kD96Chunks; ++lane) {
            std::memcpy(ring + g.slot * kD96Words + lane * 4u,
                        wp + static_cast<size_t>(g.tile) * row_stride_w + lane * 4u, 16u);
          }
          visible[g.slot] = static_cast<int64_t>(g.tile);
          inflight[g.slot] = false;
        }
      }
    };
    W5B_CHECK(issue(0u) && issue(1u));
    W5B_CHECK(visible[0] == -1 && visible[1] == -1);  // copies stay unpublished until wait_group
    float acc_ring[32][4] = {};
    for (uint32_t t = 0u; t < tk_cnt; ++t) {
      W5B_CHECK(wr != rd && issue(t + 2u));
      wait_group(2u);
      W5B_CHECK(visible[rd] == static_cast<int64_t>(t) && !inflight[rd]);
      for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const StqLaneAddr<96> a = trellis::make_stq_lane_addr<96>(lane);
        const U32Pair got = d96_read_tile(ring + rd * kD96Words, a);
        const U32Pair ref =
            trellis::stq_lane_read_hoisted<96>(wp + static_cast<size_t>(t) * row_stride_w, a);
        W5B_CHECK(got.x == ref.x && got.y == ref.y);
        const uint32_t sb = t * 16u + (lane & 3u) * 2u;
        trellis::stq_accum_1tile_bits<96>(got, xs[sb], xs[sb + 1u], xs[sb + 8u], xs[sb + 9u],
                                          acc_ring[lane][0], acc_ring[lane][1], acc_ring[lane][2],
                                          acc_ring[lane][3]);
      }
      rd = d96_next_slot(rd);
    }
    W5B_CHECK(fifo.size() == 2u && !fifo[0].valid && !fifo[1].valid);
    for (uint32_t lane = 0u; lane < 32u; ++lane) {  // baseline 2-tile hoisted order, bitwise
      const StqLaneAddr<96> a = trellis::make_stq_lane_addr<96>(lane);
      float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
      const uint32_t prow = (lane & 3u) * 2u;
      for (uint32_t t = 0u; t < tk_cnt; t += 2u) {
        const uint32_t s0 = t * 16u + prow, s1 = s0 + 16u;
        trellis::stq_accum_2tile_lane_hoisted<96>(wp + static_cast<size_t>(t) * row_stride_w,
                                                  row_stride_w, a, xs[s0], xs[s0 + 1u], xs[s0 + 8u],
                                                  xs[s0 + 9u], xs[s1], xs[s1 + 1u], xs[s1 + 8u],
                                                  xs[s1 + 9u], r0, r1, r2, r3);
      }
      W5B_CHECK(std::memcmp(&r0, &acc_ring[lane][0], 4) == 0 &&
                std::memcmp(&r1, &acc_ring[lane][1], 4) == 0);
      W5B_CHECK(std::memcmp(&r2, &acc_ring[lane][2], 4) == 0 &&
                std::memcmp(&r3, &acc_ring[lane][3], 4) == 0);
      W5B_CHECK(std::isfinite(r0) && std::isfinite(r1) && std::isfinite(r2) && std::isfinite(r3));
    }
  }
  return true;
}

template <uint32_t N>
inline bool cs_rate_matches(Rng& rng) {
  constexpr uint32_t W = N >> 1u;
  std::vector<uint32_t> tr(4u * W);
  for (auto& w : tr) w = rng.u32();
  float xs[8];
  for (float& x : xs) x = rng.uni();
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const trellis::StqLaneAddr<N> a = trellis::make_stq_lane_addr<N>(lane);
    float b[4] = {}, c[4] = {};
    trellis::stq_accum_2tile_lane_hoisted<N>(tr.data(), 2u * W, a, xs[0], xs[1], xs[2], xs[3],
                                             xs[4], xs[5], xs[6], xs[7], b[0], b[1], b[2], b[3]);
    trellis::stq_accum_2tile_lane_hoisted_cs<N>(tr.data(), 2u * W, a, xs[0], xs[1], xs[2], xs[3],
                                                xs[4], xs[5], xs[6], xs[7], c[0], c[1], c[2], c[3]);
    if (std::memcmp(b, c, sizeof(b)) != 0) return false;
  }
  return true;
}

inline bool test_cs_all_rates() {
  Rng rng(0xC5ull);
#define W5B_CS_RATE(R) W5B_CHECK(cs_rate_matches<R##u>(rng));
  TRELLIS_FOR_EACH_STQ_RATE(W5B_CS_RATE)
#undef W5B_CS_RATE
  return true;
}

// ---------------------------------------------------------------------------------------------
// Part B: Split-K HC4 mirrors
// ---------------------------------------------------------------------------------------------
struct HcProblem {
  uint32_t D = 0, hc = 4u, hc_lr = 256u;
  std::vector<uint32_t> w_dn, w_up;  // [hc_lr, K/4], [hc*D, hc_lr/4]
  std::vector<uint16_t> sc_dn, bi_dn, sc_up, bi_up, w_inj;
  uint32_t K() const { return hc * D; }
};

inline void fill_problem(HcProblem& p, uint32_t D, Rng& rng) {
  p.D = D;
  const uint32_t K = p.K();
  p.w_dn.resize(static_cast<size_t>(p.hc_lr) * K / 4u);
  p.w_up.resize(static_cast<size_t>(K) * p.hc_lr / 4u);
  for (auto& w : p.w_dn) w = rng.u32();
  for (auto& w : p.w_up) w = rng.u32();
  auto fill_sb = [&](std::vector<uint16_t>& sc, std::vector<uint16_t>& bi, size_t n, float s) {
    sc.resize(n);
    bi.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const float scale = s * (0.5f + 0.5f * std::fabs(rng.uni()));
      sc[i] = to_bf(scale);
      bi[i] = to_bf(-127.5f * scale + 0.1f * s * rng.uni());
    }
  };
  fill_sb(p.sc_dn, p.bi_dn, static_cast<size_t>(p.hc_lr) * K / 64u, 0.004f);
  fill_sb(p.sc_up, p.bi_up, static_cast<size_t>(K) * p.hc_lr / 64u, 0.02f);
  p.w_inj.resize(static_cast<size_t>(p.hc) * K);
  for (auto& w : p.w_inj) w = to_bf(0.05f * rng.uni());
}

inline float a8_w(const uint32_t* words, uint32_t j, float sc, float bi) {
  return std::fmaf(static_cast<float>((words[j >> 2u] >> ((j & 3u) * 8u)) & 0xFFu), sc, bi);
}

// Per-thread partial over the uint4 index range [v0, v1) stepping by `nthr` (exact kernel op order).
inline float down_thread_acc(const HcProblem& p, const uint16_t* x, bool inj, uint32_t row,
                             uint32_t tid, uint32_t v0, uint32_t v1, uint32_t nthr) {
  const uint32_t K = p.K();
  float acc = 0.0f;
  for (uint32_t vi = v0 + tid; vi < v1; vi += nthr) {
    if (!inj) {
      const uint32_t* wr = p.w_dn.data() + static_cast<size_t>(row) * (K >> 2u) + vi * 4u;
      const size_t g = static_cast<size_t>(row) * (K >> 6u) + (vi >> 2u);
      const float sc = bf(p.sc_dn[g]), bi = bf(p.bi_dn[g]);
      for (uint32_t j = 0u; j < 16u; ++j)
        acc = std::fmaf(a8_w(wr, j, sc, bi), bf(x[vi * 16u + j]), acc);
    } else {
      const uint16_t* wr = p.w_inj.data() + static_cast<size_t>(row) * K;
      for (uint32_t j = 0u; j < 8u; ++j)
        acc = std::fmaf(bf(wr[vi * 8u + j]), bf(x[vi * 8u + j]), acc);
    }
  }
  return acc;
}
#include "test_wave5b_decode_ref_part2.h"
