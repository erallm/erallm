// Wave 6C 0-GPU checks of the bit-identical kernel replacements (real `wave6c_tree.cuh` code):
// (1) `xor_tree<5, 0>` over 32 lane partials equals lane 0 of a literal xor-butterfly `warp_sum` emulation bit for
//     bit (magnitudes 2^-40 .. 2^40, signed zeros, cancellation), and all 32 emulated lanes end identical;
// (2) a host model of the pool-parallel QSA scorer (the kernel's warp-per-pool / warp-per-row `make_float4` lane
//     pack: lane L holds dims {L, L+32, L+64, L+96} as x..w, then `lane_fma4` + `xor_tree`) reproduces the
//     reference per-warp scorer `k_qsa_prefill_score_tile_q16` (lane partials, `warp_sum`, positive-dot gating in
//     head order) exactly;
// (3) `DrainGuard` (side-stream fork / join unwind drain): 0 drains on a normal disarm, exactly 1 on a throw or early
//     exit while armed, drain errors never escape; modeled on the engine's fork -> arm -> join -> disarm sequence;
//     `DrainErrorSlot` + `pick_reset_status`: a failed unwind drain is recorded (first failure sticky), fails the
//     next reset even if its live sync succeeds, and is cleared so a following healthy reset succeeds;
// (4) `qsa_score_pool_par_plan`: null pointers, pos0 + bt vs INT32_MAX, u32-wrapping pos0, stride < np_hi and grid
//     limits are rejected before the empty-grid exit, and every kernel write of a valid plan stays inside the grid
//     and the caller's row stride; `qsa_v2_select_pools_args_ok` rejects null buffers / pos0 + T > INT32_MAX even
//     when every row is dense or no pool exists;
// (4b) R2 byte extents: `qsa_checked_mul_sz` / `qsa_extent_ok` at the SIZE_MAX and PTRDIFF_MAX boundaries, and both
//     validators reject Q / K / sel_pools / scores extents past PTRDIFF_MAX bytes (Astra R2 repro: T = 2^26 + 1,
//     idx_nh = 2^31, idx_hd = 128 wrapped the row-t0 Q offset modulo 2^64), also before the no-pool exit;
// (5) linked: `launch_qsa_prefill_score_pool_par` and `launch_qsa_prefill_select_pools_v2` reject all of the above
//     before any CUDA call.
#pragma once

#include "test_qsa_v2_ref.h"
#include "wave6c_drain_guard.h"
#include "wave6c_qsa_score_plan.h"
#include "wave6c_tree.cuh"
#if defined(ERALLM_HAS_CUDA)
#include "erallm_internal.h"  // q4qsa2::launch_qsa_prefill_select_pools_v2
#include "wave6c_kernels.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace w6c_test {
using erallm_test::SplitMix64;

inline uint32_t f32_bits(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

// Literal model of the reference `warp_sum`: v += shfl_xor(v, off) for off = 16, 8, 4, 2, 1 on all 32 lanes.
inline void emu_warp_sum(float (&v)[32]) {
  for (uint32_t off = 16u; off > 0u; off >>= 1u) {
    float nv[32];
    for (uint32_t l = 0u; l < 32u; ++l) nv[l] = v[l] + v[l ^ off];
    std::memcpy(v, nv, sizeof(nv));
  }
}

// Random sign, magnitude in [2^-40, 2^41), 1 / 64 signed zeros.
inline float rand_spread(SplitMix64& rng) {
  const uint64_t r = rng.next_u64();
  if ((r & 63u) == 0u) return ((r & 64u) != 0u) ? 0.0f : -0.0f;
  const float m = rng.next_f32(1.0f, 2.0f);
  const int e = static_cast<int>((r >> 8u) % 81u) - 40;
  return std::ldexp(((r & 128u) != 0u) ? -m : m, e);
}

inline bool test_xor_tree_matches_warp_sum() {
  SplitMix64 rng(6301u);
  for (uint32_t it = 0u; it < 20000u; ++it) {
    float lanes[32];
    for (float& x : lanes) x = ((it & 1u) != 0u) ? rand_spread(rng) : rng.next_f32();
    if (it % 7u == 0u) {  // exact cancellation and huge opposite terms
      lanes[3] = -lanes[19];
      lanes[30] = 1e30f;
      lanes[14] = -1e30f;
    }
    const float tree = w6c::xor_tree<5u, 0u>([&](auto l) { return lanes[decltype(l)::value]; });
    float warp[32];
    std::memcpy(warp, lanes, sizeof(warp));
    emu_warp_sum(warp);
    V2_CHECK(f32_bits(tree) == f32_bits(warp[0]));
    for (uint32_t l = 1u; l < 32u; ++l) V2_CHECK(f32_bits(warp[l]) == f32_bits(warp[0]));
  }
  return true;
}

// Reference scorer for one (row, pool): lane L folds dims L + 32 j (j = 0..3) by fmaf from 0, `warp_sum`, lane 0.
inline float ref_pool_score(const float* q_t, const float* kp, uint32_t nh, float inv_sqrt) {
  float total = 0.0f;
  for (uint32_t ih = 0u; ih < nh; ++ih) {
    const float* qp = q_t + static_cast<size_t>(ih) * 128u;
    float lanes[32];
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
      float dot = 0.0f;
      for (uint32_t j = 0u; j < 4u; ++j)
        dot = std::fmaf(qp[lane + 32u * j], kp[lane + 32u * j], dot);
      lanes[lane] = dot;
    }
    emu_warp_sum(lanes);
    if (lanes[0] > 0.0f) total += lanes[0] * inv_sqrt;
  }
  return total;
}

// Kernel smem lane pack (K and Q staging): lane L stores {src[L], src[L+32], src[L+64], src[L+96]} as one float4.
inline void lane_pack(const float* src, float (&dst)[32][4]) {
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    for (uint32_t j = 0u; j < 4u; ++j) dst[lane][j] = src[lane + 32u * j];
  }
}

// Pool-parallel scorer for one (row, pool): `lane_pack` staging, `lane_fma4` partials, `xor_tree`, same gating.
inline float par_pool_score(const float* q_t, const float* kp, uint32_t nh, float inv_sqrt) {
  float k4[32][4];
  lane_pack(kp, k4);
  float total = 0.0f;
  for (uint32_t ih = 0u; ih < nh; ++ih) {
    float q4[32][4];
    lane_pack(q_t + static_cast<size_t>(ih) * 128u, q4);
    const float dot = w6c::xor_tree<5u, 0u>([&](auto l) {
      constexpr uint32_t I = decltype(l)::value;
      return w6c::lane_fma4(q4[I][0], q4[I][1], q4[I][2], q4[I][3], k4[I][0], k4[I][1], k4[I][2],
                            k4[I][3]);
    });
    if (dot > 0.0f) total += dot * inv_sqrt;
  }
  return total;
}

inline bool test_pool_par_score_model() {
  SplitMix64 rng(6302u);
  const float inv_sqrt = 1.0f / std::sqrt(128.0f);
  uint32_t n_pos = 0u, n_cmp = 0u;
  for (uint32_t nh : {1u, 3u, 4u}) {
    for (uint32_t it = 0u; it < 600u; ++it) {
      std::vector<float> q(static_cast<size_t>(nh) * 128u), k(128u);
      const bool spread = (it % 3u) == 0u;
      for (float& x : q) x = spread ? rand_spread(rng) : rng.next_f32();
      for (float& x : k) x = spread ? rand_spread(rng) : rng.next_f32(-2.0f, 2.0f);
      const float want = ref_pool_score(q.data(), k.data(), nh, inv_sqrt);
      const float got = par_pool_score(q.data(), k.data(), nh, inv_sqrt);
      V2_CHECK(f32_bits(want) == f32_bits(got));
      n_pos += (want > 0.0f) ? 1u : 0u;
      ++n_cmp;
    }
  }
  V2_CHECK(n_pos > n_cmp / 4u && n_pos < n_cmp);  // both gating branches exercised
  return true;
}

// Counting drain: records each call and returns `rc` (a nonzero rc models a failed cudaStreamSynchronize).
struct CountDrain {
  int* calls;
  int rc;
  int operator()() const noexcept {
    ++*calls;
    return rc;
  }
};
using CountGuard = w6c::DrainGuard<CountDrain>;
static_assert(!std::is_copy_constructible_v<CountGuard> && !std::is_copy_assignable_v<CountGuard>,
              "non-copyable");
static_assert(!std::is_move_constructible_v<CountGuard> && !std::is_move_assignable_v<CountGuard>,
              "non-movable");
static_assert(std::is_nothrow_destructible_v<CountGuard>, "drain-on-unwind must not throw");

// Engine-shaped branch: fork (may fail) -> arm -> side work / main work (may throw) -> join (may fail) -> disarm.
// stage: 0 = success, 1 = fork fails, 2 = throw between fork and join, 3 = join fails, 4 = early return while armed.
inline void model_side_branch(int* calls, int rc, int stage) {
  const auto chk = [](bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
  };
  CountGuard g{CountDrain{calls, rc}};
  chk(stage != 1, "fork_from");
  g.arm();
  if (stage == 4) return;
  chk(stage != 2, "routed moe");
  chk(stage != 3, "join_into");
  g.disarm();
}

inline bool test_side_drain_guard() {
  for (int rc :
       {0, 700}) {  // 700 = cudaErrorIllegalAddress: the drain status is discarded, never thrown
    int calls = 0;
    {
      CountGuard g{CountDrain{&calls, rc}};
    }  // constructed disarmed
    V2_CHECK(calls == 0);
    {
      CountGuard g{CountDrain{&calls, rc}};
      g.arm();
      V2_CHECK(g.armed());
      g.disarm();
      V2_CHECK(!g.armed());
    }
    V2_CHECK(calls == 0);  // normal disarm: 0 drains
    {
      CountGuard g{CountDrain{&calls, rc}};
      g.arm();
      g.disarm();
      g.arm();
    }
    V2_CHECK(calls == 1);  // armed at scope end: 1 drain
    calls = 0;
    bool caught = false;
    try {
      CountGuard g{CountDrain{&calls, rc}};
      g.arm();
      throw std::logic_error("between fork and join");
    } catch (const std::logic_error&) {
      caught = true;  // the original exception survives the drain
    }
    V2_CHECK(caught && calls == 1);
    for (int stage = 0; stage <= 4; ++stage) {
      calls = 0;
      bool threw = false;
      try {
        model_side_branch(&calls, rc, stage);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      V2_CHECK(threw == (stage >= 1 && stage <= 3));
      V2_CHECK(
          calls ==
          ((stage >= 2) ? 1 : 0));  // drained iff the fork was enqueued and the join never landed
    }
  }
  return true;
}

// Host model of `w6c::SideStream`'s unwind-drain bookkeeping: same members and calls (`record_unwind_drain`,
// `take_unwind_drain_err`), int status with 0 == cudaSuccess, scripted `sync()` result.
struct FakeSide {
  int sync_rc = 0;
  int sync_calls = 0;
  w6c::DrainErrorSlot<int> unwind_drain_err{};
  int sync() noexcept {
    ++sync_calls;
    return sync_rc;
  }
  void record_unwind_drain() noexcept { unwind_drain_err.record(sync()); }
  int take_unwind_drain_err() noexcept { return unwind_drain_err.take(); }
};
struct FakeSideSync {  // = `w6c::SideSync`
  FakeSide* side;
  void operator()() const noexcept { side->record_unwind_drain(); }
};
using FakeSideGuard = w6c::DrainGuard<FakeSideSync>;
static_assert(std::is_nothrow_destructible_v<FakeSideGuard>,
              "recording drain-on-unwind must not throw");
static_assert(w6c::pick_reset_status(0, 0).err == 0 && !w6c::pick_reset_status(0, 0).from_unwind,
              "ok");
static_assert(w6c::pick_reset_status(0, 702).err == 702 &&
                  !w6c::pick_reset_status(0, 702).from_unwind,
              "live");
static_assert(w6c::pick_reset_status(700, 0).err == 700 &&
                  w6c::pick_reset_status(700, 701).from_unwind,
              "prior");

// fork -> arm -> (disarm after the join | throw between fork and join); returns whether anything escaped.
inline bool model_fork(FakeSide& side, bool join_ok) {
  try {
    FakeSideGuard g{FakeSideSync{&side}};
    g.arm();
    if (join_ok) {
      g.disarm();
      return false;
    }
    throw std::logic_error("between fork and join");
  } catch (const std::logic_error&) {
    return false;  // the original exception survives the (possibly failing) drain
  } catch (...) {
    return true;
  }
}

// `ErallmCudaEngine::reset()` side-stream step: live sync, take the recorded unwind failure, report the recorded one
// first (`chk_cuda` throws on any non-zero status). Returns the reported status; *unwind = its origin.
inline int model_reset(FakeSide& side, bool* unwind) {
  const int live = side.sync();
  const auto st = w6c::pick_reset_status(side.take_unwind_drain_err(), live);
  *unwind = st.from_unwind;
  return st.err;
}

inline bool test_unwind_drain_status() {
  bool unwind = false;
  FakeSide s;  // 1. normal disarm: 0 drains, slot ok
  V2_CHECK(!model_fork(s, true) && s.sync_calls == 0 && s.unwind_drain_err.first == 0);
  V2_CHECK(!model_fork(s, false) && s.sync_calls == 1 &&
           s.unwind_drain_err.first == 0);  // 2. healthy unwind
  V2_CHECK(model_reset(s, &unwind) == 0 && !unwind);
  s = FakeSide{};  // 3. failing unwind drain (700 = cudaErrorIllegalAddress): recorded, never thrown
  s.sync_rc = 700;
  V2_CHECK(!model_fork(s, false) && s.sync_calls == 1 && s.unwind_drain_err.first == 700);
  s.sync_rc =
      0;  // the later live sync succeeds, the reset still fails with the first drain status ...
  V2_CHECK(model_reset(s, &unwind) == 700 && unwind && s.unwind_drain_err.first == 0);
  V2_CHECK(model_reset(s, &unwind) == 0 && !unwind);  // ... and a follow-up healthy reset succeeds
  s.sync_rc = 702;  // live failure without a recorded one: reported as the reset's own sync
  V2_CHECK(model_reset(s, &unwind) == 702 && !unwind);
  s = FakeSide{};  // 4. two consecutive failed unwind drains: the first status is kept
  s.sync_rc = 700;
  V2_CHECK(!model_fork(s, false));
  s.sync_rc = 701;
  V2_CHECK(!model_fork(s, false) && s.sync_calls == 2 && s.unwind_drain_err.first == 700);
  V2_CHECK(model_reset(s, &unwind) == 700 &&
           unwind);  // recorded failure wins over a failing live sync too
  s.sync_rc = 0;
  V2_CHECK(model_reset(s, &unwind) == 0 && !unwind && s.unwind_drain_err.first == 0);
  w6c::DrainErrorSlot<int> slot;  // direct slot semantics
  slot.record(0);
  V2_CHECK(slot.first == 0);
  slot.record(5);
  slot.record(6);
  V2_CHECK(slot.take() == 5 && slot.take() == 0);
  return true;
}

// Tiled selector entry check: the R1 repros (null idx_q_rot with t_first = 4 > 0, pos0 + T > INT32_MAX with
// n_pool_max == 0) and every null buffer are rejected regardless of the all-dense / no-pool early exits.
inline bool test_select_pools_args() {
  alignas(16) static float buf[4];
  static int32_t sel[4];
  constexpr uint32_t kI32Max = 0x7FFFFFFFu;
  const auto ok = [](const float* q, const float* k, const int32_t* sp, const float* sc, uint32_t T,
                     uint32_t pos0, uint32_t nh, uint32_t hd, uint32_t kpool,
                     uint32_t budget = 4u) {
    return q4qsa2::qsa_v2_select_pools_args_ok(q, k, sp, sc, T, pos0, nh, hd, kpool, budget);
  };
  V2_CHECK(ok(buf, buf, sel, buf, 8u, 0u, 4u, 128u, 4u));
  V2_CHECK(
      ok(buf, buf, sel, buf, 16u, kI32Max - 16u, 4u, 256u, 0x80000000u));  // pos end == INT32_MAX
  for (uint32_t T : {8u, 3u}) {  // T = 3, kpool = 4: no pool exists
    V2_CHECK(!ok(nullptr, buf, sel, buf, T, 0u, 4u, 128u, 4u));
    V2_CHECK(!ok(buf, nullptr, sel, buf, T, 0u, 4u, 128u, 4u));
    V2_CHECK(!ok(buf, buf, nullptr, buf, T, 0u, 4u, 128u, 4u));
    V2_CHECK(!ok(buf, buf, sel, nullptr, T, 0u, 4u, 128u, 4u));
  }
  V2_CHECK(!ok(buf, buf, sel, buf, 1u, kI32Max, 4u, 128u,
               0xFFFFFFFFu));  // pos end INT32_MAX + 1, 0 pools
  V2_CHECK(!ok(buf, buf, sel, buf, 1u, 0xFFFFFFFEu, 4u, 128u, 4u));  // u32 pos0 + T wraps
  V2_CHECK(!ok(buf, buf, sel, buf, 0u, 0u, 4u, 128u, 4u) &&
           !ok(buf, buf, sel, buf, 8u, 0u, 0u, 128u, 4u));
  V2_CHECK(!ok(buf, buf, sel, buf, 8u, 0u, 4u, 0u, 4u) &&
           !ok(buf, buf, sel, buf, 8u, 0u, 4u, 257u, 4u));
  V2_CHECK(!ok(buf, buf, sel, buf, 8u, 0u, 4u, 128u, 0u));
  return true;
}

// R2: overflow-checked byte extents (64-bit size_t: SIZE_MAX = 2^64 - 1, PTRDIFF_MAX = 2^63 - 1).
inline bool test_qsa_extents() {
  static_assert(sizeof(size_t) == 8u && PTRDIFF_MAX == 0x7FFFFFFFFFFFFFFFll, "64-bit host");
  size_t e = 7u;
  V2_CHECK(!q4qsa2::qsa_checked_mul_sz(size_t{1} << 32u, size_t{1} << 32u, &e) &&
           e == 7u);  // 2^64 wraps to 0
  V2_CHECK(q4qsa2::qsa_checked_mul_sz(SIZE_MAX / 3u, 3u, &e) && e == SIZE_MAX - SIZE_MAX % 3u);
  V2_CHECK(!q4qsa2::qsa_checked_mul_sz(SIZE_MAX / 3u + 1u, 3u, &e));
  V2_CHECK(q4qsa2::qsa_checked_mul_sz(SIZE_MAX, 0u, &e) && e == 0u &&
           q4qsa2::qsa_checked_mul_sz(0u, SIZE_MAX, &e));
  constexpr size_t kHalf = size_t{1} << 62u;  // 2 * 2^62 = 2^63 = PTRDIFF_MAX + 1
  V2_CHECK(q4qsa2::qsa_extent_ok(kHalf - 1u, 1u, 1u, 2u) &&
           !q4qsa2::qsa_extent_ok(kHalf, 1u, 1u, 2u));
  V2_CHECK(!q4qsa2::qsa_extent_ok(size_t{1} << 26u, size_t{1} << 31u, 128u,
                                  4u));  // R2 Q extent 2^66 bytes
  V2_CHECK(!q4qsa2::qsa_extent_ok(SIZE_MAX, 1u, 1u, 1u) &&
           q4qsa2::qsa_extent_ok(0u, SIZE_MAX, SIZE_MAX, 4u));
  alignas(16) static float buf[4];
  static int32_t sel[4];
  const auto ok = [](uint32_t T, uint32_t pos0, uint32_t nh, uint32_t hd, uint32_t kpool,
                     uint32_t budget) {
    return q4qsa2::qsa_v2_select_pools_args_ok(buf, buf, sel, buf, T, pos0, nh, hd, kpool, budget);
  };
  V2_CHECK(
      !ok((1u << 26u) + 1u, 0u, 1u << 31u, 128u, 1u << 26u, 1u << 26u));  // exact Astra R2 repro
  // Q: T * idx_nh * idx_hd * 4 = 2^26 * nh * 2^9 bytes; nh = 2^28 is 2^63 (rejected), 2^28 - 1 fits.
  V2_CHECK(!ok(1u << 26u, 0u, 1u << 28u, 128u, 1u << 26u, 1u << 26u));
  V2_CHECK(ok(1u << 26u, 0u, (1u << 28u) - 1u, 128u, 1u << 26u, 1u << 26u));
  // sel_pools: T * (budget / kpool) * 4 = 2^30 * 2^31 * 4 = 2^63 rejected (even though every row is dense),
  // budget / kpool = 2^31 - 1 fits; kpool = 2 halves the per-row pool count.
  V2_CHECK(!ok(1u << 30u, 0u, 1u, 1u, 1u, 1u << 31u) &&
           ok(1u << 30u, 0u, 1u, 1u, 1u, (1u << 31u) - 1u));
  V2_CHECK(ok(1u << 30u, 0u, 1u, 1u, 2u, 0xFFFFFFFFu));
  // Scorer plan: Q, scores and the no-pool path (K np_hi * 512 <= 2^40 bytes never trips on 64-bit hosts).
  using w6c::QsaScoreVerdict;
  const auto pv = [](uint32_t bt, uint32_t pos0, uint32_t stride, uint32_t nh, uint32_t kpool) {
    return w6c::qsa_score_pool_par_plan(buf, buf, buf, bt, pos0, stride, nh, 128u, kpool).verdict;
  };
  V2_CHECK(pv((1u << 26u) + 1u, 0u, 1u, 1u << 31u, 1u << 26u) ==
           QsaScoreVerdict::extent_overflow);  // direct repro
  V2_CHECK(pv(1u << 26u, 0u, 1u, 1u << 28u, 1u << 26u) ==
           QsaScoreVerdict::extent_overflow);  // Q 2^63
  V2_CHECK(pv(1u << 26u, 0u, 1u, (1u << 28u) - 1u, 1u << 26u) ==
           QsaScoreVerdict::grid_overflow);  // Q fits
  V2_CHECK(pv(1u << 30u, 0u, 1u << 31u, 1u, 1u << 30u) ==
           QsaScoreVerdict::extent_overflow);  // scores 2^63
  V2_CHECK(pv(1u << 30u, 0u, (1u << 31u) - 1u, 1u, 1u << 30u) == QsaScoreVerdict::grid_overflow);
  V2_CHECK(pv(1u << 30u, 0u, 1u << 31u, 1u, 1u << 31u) ==
           QsaScoreVerdict::extent_overflow);                                    // np_hi = 0
  V2_CHECK(pv(16u, 0u, 1u << 31u, 1u, 1u << 31u) == QsaScoreVerdict::no_pools);  // scores 2^37 fits
  V2_CHECK(!w6c::qsa_score_pool_par_args_ok(buf, buf, buf, 1u << 30u, 0u, 1u << 31u, 1u, 128u,
                                            1u << 31u));
  return true;
}

inline bool test_qsa_score_plan() {
  using w6c::QsaScoreVerdict;
  alignas(16) static float buf[4];
  const float* b = buf;
  const auto plan = [&](const float* q, const float* k, const float* sc, uint32_t bt, uint32_t pos0,
                        uint32_t stride, uint32_t kpool, uint32_t nh = 4u, uint32_t hd = 128u) {
    const w6c::QsaScorePlan p =
        w6c::qsa_score_pool_par_plan(q, k, sc, bt, pos0, stride, nh, hd, kpool);
    const bool ok = p.verdict == QsaScoreVerdict::launch || p.verdict == QsaScoreVerdict::no_pools;
    if (ok != w6c::qsa_score_pool_par_args_ok(q, k, sc, bt, pos0, stride, nh, hd, kpool)) {
      return w6c::QsaScorePlan{};  // bad_shape sentinel: args_ok disagrees with the plan
    }
    return p;
  };
  constexpr uint32_t kI32Max = 0x7FFFFFFFu;
  const auto v = [&](const w6c::QsaScorePlan& p) { return p.verdict; };
  // Baseline, then shape and null checks (also when pos0 + bt < kpool would skip the launch).
  w6c::QsaScorePlan p = plan(b, b, b, 16u, 0u, 4u, 4u);
  V2_CHECK(v(p) == QsaScoreVerdict::launch && p.gx == 1u && p.gy == 1u);
  V2_CHECK(v(plan(b, b, b, 16u, 0u, 4u, 4u, 4u, 64u)) == QsaScoreVerdict::bad_shape);
  V2_CHECK(v(plan(b, b, b, 16u, 0u, 4u, 4u, 0u)) == QsaScoreVerdict::bad_shape);
  for (uint32_t bt : {16u, 3u}) {
    V2_CHECK(v(plan(nullptr, b, b, bt, 0u, 4u, 4u)) == QsaScoreVerdict::null_ptr);
    V2_CHECK(v(plan(b, nullptr, b, bt, 0u, 4u, 4u)) == QsaScoreVerdict::null_ptr);
    V2_CHECK(v(plan(b, b, nullptr, bt, 0u, 4u, 4u)) == QsaScoreVerdict::null_ptr);
  }
  V2_CHECK(v(plan(b, b, b, 3u, 0u, 4u, 4u)) == QsaScoreVerdict::no_pools);
  V2_CHECK(v(plan(b, b, b, 0u, 64u, 64u, 4u)) == QsaScoreVerdict::empty);
  V2_CHECK(v(plan(b, b, b, 16u, 64u, 64u, 0u)) == QsaScoreVerdict::empty);
  // Position domain: pos0 + bt == INT32_MAX accepted, INT32_MAX + 1 and u32-wrapping pos0 rejected.
  p = plan(b, b, b, 16u, kI32Max - 16u, 2047u, 1u << 20u);  // np_hi = INT32_MAX >> 20 = 2047
  V2_CHECK(v(p) == QsaScoreVerdict::launch && p.gx == 32u && p.gy == 1u);
  V2_CHECK(v(plan(b, b, b, 16u, kI32Max - 16u, 2048u, 0x80000000u)) == QsaScoreVerdict::no_pools);
  V2_CHECK(v(plan(b, b, b, 16u, kI32Max - 15u, 2048u, 1u << 20u)) == QsaScoreVerdict::pos_overflow);
  V2_CHECK(v(plan(b, b, b, 16u, kI32Max - 15u, 2048u, 0x80000000u)) ==
           QsaScoreVerdict::pos_overflow);
  V2_CHECK(v(plan(b, b, b, 16u, 0xFFFFFFFEu, 4u, 4u)) ==
           QsaScoreVerdict::pos_overflow);  // u32 sum wraps to 14
  V2_CHECK(v(plan(b, b, b, 16u, 0xFFFFFFFEu, 4u, 0x80000000u)) == QsaScoreVerdict::pos_overflow);
  V2_CHECK(v(plan(b, b, b, 1u, kI32Max, 4u, 4u)) == QsaScoreVerdict::pos_overflow);
  // Row stride: stride < np_hi rejected (the last row writes pools [0, np_hi)).
  V2_CHECK(v(plan(b, b, b, 16u, kI32Max - 16u, 2046u, 1u << 20u)) == QsaScoreVerdict::stride_short);
  V2_CHECK(v(plan(b, b, b, 4u, 60u, 15u, 4u)) == QsaScoreVerdict::stride_short);
  V2_CHECK(v(plan(b, b, b, 4u, 60u, 16u, 4u)) == QsaScoreVerdict::launch);
  // Grid: gy > 65535 rejected even when no pool exists (gx > 2^31 - 1 is unreachable once pos0 + bt <= INT32_MAX).
  V2_CHECK(v(plan(b, b, b, 65535u * 16u + 1u, 0u, 4u, 0x80000000u)) ==
           QsaScoreVerdict::grid_overflow);
  V2_CHECK(v(plan(b, b, b, 65535u * 16u, 0u, 4u, 0x80000000u)) == QsaScoreVerdict::no_pools);
  p = plan(b, b, b, 65535u * 16u, 0u, 65535u * 16u, 1u);
  V2_CHECK(v(p) == QsaScoreVerdict::launch && p.gx == (65535u * 16u + 63u) / 64u && p.gy == 65535u);
  // Every write of a valid plan (row r scores pools p < (pos0 + r + 1) / kpool) lies inside the grid and stride.
  SplitMix64 rng(6303u);
  uint32_t n_launch = 0u;
  for (uint32_t it = 0u; it < 4000u; ++it) {
    const uint32_t bt = 1u + static_cast<uint32_t>(rng.next_u64() % 80u);
    const uint32_t kpool = 1u + static_cast<uint32_t>(rng.next_u64() % 9u);
    const uint32_t pos0 = (it % 5u == 0u)
                              ? (kI32Max - bt - static_cast<uint32_t>(rng.next_u64() % 3u))
                              : static_cast<uint32_t>(rng.next_u64() % 300u);
    const uint64_t np_hi = (static_cast<uint64_t>(pos0) + bt) / kpool;
    const uint32_t slack = static_cast<uint32_t>(rng.next_u64() % 3u);
    const uint32_t stride = static_cast<uint32_t>(np_hi > 1u ? np_hi - 1u : 0u) + slack;
    p = plan(b, b, b, bt, pos0, stride, kpool);
    V2_CHECK((v(p) == QsaScoreVerdict::stride_short) == (static_cast<uint64_t>(stride) < np_hi));
    if (v(p) != QsaScoreVerdict::launch) continue;
    ++n_launch;
    V2_CHECK(p.gy * 16u >= bt && static_cast<uint64_t>(p.gx) * 64u >= np_hi);
    for (uint32_t r = 0u; r < bt; ++r) {
      const uint64_t row_pools = (static_cast<uint64_t>(pos0) + r + 1u) / kpool;
      V2_CHECK(row_pools <= np_hi && row_pools <= stride);
    }
  }
  V2_CHECK(n_launch > 1000u);
  return true;
}

#if defined(ERALLM_HAS_CUDA)
inline bool test_score_launcher_rejects() {
  V2_CHECK(w6c::qsa_score_pool_par_ok(4u, 128u) && w6c::qsa_score_pool_par_ok(1u, 128u));
  V2_CHECK(!w6c::qsa_score_pool_par_ok(0u, 128u) && !w6c::qsa_score_pool_par_ok(4u, 64u));
  V2_CHECK(!w6c::qsa_score_pool_par_ok(4u, 256u));
  alignas(16) static float buf[4];
  constexpr uint32_t kI32Max = 0x7FFFFFFFu;
  const auto launch_p = [](const float* q, const float* k, float* sc, uint32_t bt, uint32_t pos0,
                           uint32_t nh, uint32_t hd, uint32_t kpool, uint32_t stride) {
    return w6c::launch_qsa_prefill_score_pool_par(q, k, sc, bt, pos0, stride, nh, hd, kpool,
                                                  nullptr);
  };
  const auto launch = [&](uint32_t bt, uint32_t pos0, uint32_t nh, uint32_t hd, uint32_t kpool,
                          uint32_t stride = 4u) {
    return launch_p(buf, buf, buf, bt, pos0, nh, hd, kpool, stride);
  };
  V2_CHECK(launch(16u, 0u, 4u, 64u, 4u) == cudaErrorInvalidValue);    // unsupported idx_hd
  V2_CHECK(launch(16u, 0u, 0u, 128u, 4u) == cudaErrorInvalidValue);   // idx_nh == 0
  V2_CHECK(launch(0u, 64u, 4u, 128u, 4u) == cudaErrorInvalidValue);   // bt == 0
  V2_CHECK(launch(16u, 64u, 4u, 128u, 0u) == cudaErrorInvalidValue);  // kpool == 0
  V2_CHECK(launch(65535u * 16u + 1u, 0u, 4u, 128u, 0x80000000u) ==
           cudaErrorInvalidValue);  // grid.y 65536
  V2_CHECK(launch_p(nullptr, buf, buf, 3u, 0u, 4u, 128u, 4u, 4u) ==
           cudaErrorInvalidValue);  // null q, no pool
  V2_CHECK(launch_p(buf, nullptr, buf, 3u, 0u, 4u, 128u, 4u, 4u) ==
           cudaErrorInvalidValue);  // null k
  V2_CHECK(launch_p(buf, buf, nullptr, 3u, 0u, 4u, 128u, 4u, 4u) ==
           cudaErrorInvalidValue);  // null scores
  V2_CHECK(launch_p(nullptr, buf, buf, 16u, 0u, 4u, 128u, 4u, 4u) ==
           cudaErrorInvalidValue);  // null q, launchable
  V2_CHECK(launch(16u, kI32Max - 15u, 4u, 128u, 0x80000000u) ==
           cudaErrorInvalidValue);  // pos end INT32_MAX + 1
  V2_CHECK(launch(16u, 0xFFFFFFFEu, 4u, 128u, 4u) == cudaErrorInvalidValue);  // u32 pos0 + bt wraps
  V2_CHECK(launch(4u, 60u, 4u, 128u, 4u, 15u) == cudaErrorInvalidValue);  // stride 15 < np_hi 16
  V2_CHECK(launch(16u, kI32Max - 16u, 4u, 128u, 0x80000000u) ==
           cudaSuccess);  // pos end INT32_MAX, no pool
  V2_CHECK(launch(3u, 0u, 4u, 128u, 4u) ==
           cudaSuccess);  // pos0 + bt < kpool: no pool to score, no launch
  // R2 direct repro: Q extent (2^26 + 1) * 2^31 * 128 * 4 bytes > PTRDIFF_MAX; scores 2^63 with no pool.
  V2_CHECK(w6c::launch_qsa_prefill_score_pool_par(buf, buf, buf, (1u << 26u) + 1u, 0u, 1u,
                                                  1u << 31u, 128u, 1u << 26u,
                                                  nullptr) == cudaErrorInvalidValue);
  V2_CHECK(launch(1u << 30u, 0u, 1u, 128u, 1u << 31u, 1u << 31u) == cudaErrorInvalidValue);
  V2_CHECK(launch(16u, 0u, 1u, 128u, 1u << 31u, 1u << 31u) ==
           cudaSuccess);  // scores 2^37 fits, no pool
  return true;
}

// Enclosing tiled selector: every rejection fires before any pointer arithmetic, early exit or CUDA call.
inline bool test_select_pools_v2_rejects() {
  alignas(16) static float buf[4];
  static int32_t sel[4];
  constexpr size_t cap = 1024u;
  constexpr uint32_t kI32Max = 0x7FFFFFFFu;
  const auto sel_v2 = [](const float* q, const float* k, int32_t* sp, float* sc, uint32_t T,
                         uint32_t pos0, uint32_t kpool, uint32_t budget) {
    return q4qsa2::launch_qsa_prefill_select_pools_v2(q, k, sp, sc, cap, T, pos0, 4u, 128u, kpool,
                                                      budget, nullptr);
  };
  // R1 repro a: pos0 = 0, T = 8, budget = kpool = 4 -> t_first = 4; null idx_q_rot was offset before the check.
  V2_CHECK(sel_v2(nullptr, buf, sel, buf, 8u, 0u, 4u, 4u) == cudaErrorInvalidValue);
  V2_CHECK(sel_v2(buf, nullptr, sel, buf, 8u, 0u, 4u, 4u) == cudaErrorInvalidValue);
  V2_CHECK(sel_v2(buf, buf, nullptr, buf, 8u, 0u, 4u, 4u) == cudaErrorInvalidValue);
  V2_CHECK(sel_v2(buf, buf, sel, nullptr, 8u, 0u, 4u, 4u) == cudaErrorInvalidValue);
  // R1 repro b: pos0 = INT32_MAX, T = 1, kpool = UINT32_MAX, budget = 0 (n_pool_max == 0) used to return success.
  V2_CHECK(sel_v2(buf, buf, sel, buf, 1u, kI32Max, 0xFFFFFFFFu, 0u) == cudaErrorInvalidValue);
  V2_CHECK(sel_v2(nullptr, buf, sel, buf, 8u, 0u, 4u, 0xFFFFFFFFu) ==
           cudaErrorInvalidValue);                                                    // all dense
  V2_CHECK(sel_v2(buf, buf, sel, nullptr, 3u, 0u, 4u, 0u) == cudaErrorInvalidValue);  // no pool
  V2_CHECK(sel_v2(buf, buf, sel, buf, 8u, 0u, 4u, 0xFFFFFFFFu) ==
           cudaSuccess);                                                // all dense: no launch
  V2_CHECK(sel_v2(buf, buf, sel, buf, 3u, 0u, 4u, 0u) == cudaSuccess);  // no pool: no launch
  // Exact Astra R2 repro: the row-t0 Q offset t0 * idx_nh * idx_hd wrapped modulo 2^64 and launched.
  V2_CHECK(q4qsa2::launch_qsa_prefill_select_pools_v2(buf, buf, sel, buf, 1u, (1u << 26u) + 1u, 0u,
                                                      1u << 31u, 128u, 1u << 26u, 1u << 26u,
                                                      nullptr) == cudaErrorInvalidValue);
  // sel_pools extent T * (budget / kpool) * 4: 2^63 rejected before the all-dense exit, 2^63 - 2^32 accepted.
  const auto sel_ext = [](uint32_t budget) {
    return q4qsa2::launch_qsa_prefill_select_pools_v2(buf, buf, sel, buf, cap, 1u << 30u, 0u, 1u,
                                                      1u, 1u, budget, nullptr);
  };
  V2_CHECK(sel_ext(1u << 31u) == cudaErrorInvalidValue && sel_ext((1u << 31u) - 1u) == cudaSuccess);
  return true;
}
#endif

inline bool run_all_wave6c_tests() {
  bool ok = test_xor_tree_matches_warp_sum() && test_pool_par_score_model() &&
            test_side_drain_guard() && test_unwind_drain_status() && test_select_pools_args() &&
            test_qsa_score_plan() && test_qsa_extents();
#if defined(ERALLM_HAS_CUDA)
  ok = ok && test_score_launcher_rejects() && test_select_pools_v2_rejects();
#endif
  return ok;
}

}  // namespace w6c_test
