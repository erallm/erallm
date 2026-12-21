// Wave 6 Astra R12 0-GPU checks (real `w6chk` / `w6frt1` / `w6entry` / `mtpc` / `vx` code, the r10 pending-slot fake):
// (1) an explicit ERALLM_CUDA_FRT1_DRAFT=1 readout failure (Preserve) records its pending error; a same-thread reset
// (`w6chk::reset_consuming` inside `w6entry::run_reset`) consumes exactly that error before any reset CUDA call, so the
// next healthy readout succeeds; a different pending error, a caller-consumed error and another thread are untouched
// (another thread's reset keeps the record, so the owner's later reset still consumes), the owner is a never-reused
// thread-lifetime token (a later thread's same-code error is never cleared), and a reset failure still fails on its
// own code with the engine latched;
// (2) the production replay step (`mtpc::replay_step`: embedding H2D, control H2D, graph launch, cleanup sync, graph
// drop) under independent control H2D / launch failures: On escapes with 0 clears, Auto with 1 clear;
// (3) `vx::fill_vx_pos` writes only rows [0, M) with no signed overflow (base = INT32_MAX - 2, M = 2).
#pragma once

// clang-format off
#include "test_wave6_r11_ref.h"
#include "verify_moe_contract.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <thread>
// clang-format on

namespace w6r12_test {

#define W6R12_REQUIRE(cond)                                                   \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::printf("      wave6 r12: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                           \
    }                                                                         \
  } while (0)

using w6env::Tri;
using w6r10_test::Readout;
using w6r8_test::kFakeIllegal;
using w6r8_test::kFakeInval;
using Pe = w6chk::PreservedCudaTable<int>;
namespace mc = erallm::mtpc;

// The r10 pending-slot runtime plus the non-consuming `peek_last_error` (`cudaPeekAtLastError`) reset needs.
struct Rt : w6r10_test::PendRt {
  explicit Rt(const w6r10_test::PendRt& p) : w6r10_test::PendRt(p) {}
  int peek_last_error() const noexcept { return peek(); }
};

// `run_mtp_draft_lm_head` with the production `w6frt1::run_readout` + `launch_chain` (kernel `fail_at` stores `err`,
// -1 = clean) and the production recording check (`w6chk::check_rec`). Returns the thrown code, 0 on success.
inline int readout(Tri mode, bool& corrupted, Readout& r, Pe& pe, int fail_at, int err) {
  const Rt rt(r.rt());
  auto k = [&r, fail_at, err](int i) {
    return [&r, fail_at, err, i] {
      ++r.launches;
      if (i == fail_at) r.pending = err;
    };
  };
  if (w6frt1::readout_explicit(mode, true))
    w6chk::provision_slot(pe);  // the entry preflight, before the CUDA op
  try {
    w6frt1::run_readout(
        mode, corrupted,
        [&]() -> int {
          return w6frt1::launch_chain(0, [&rt] { return rt.peek(); }, k(0), k(1), k(2));
        },
        [&](int e, w6chk::ErrPolicy pol) {
          w6chk::check_rec(rt, e, "launch_frt1_draft_readout(mtp)", pol, pe);
        });
  } catch (const w6chk::CallError<int>& e) {
    return std::strstr(e.what(), "launch_frt1_draft_readout(mtp)") != nullptr ? e.code : -1;
  }
  return 0;
}

// `erallm_cuda_engine_reset`: `w6entry::run_reset` (fake device) around `ErallmCudaEngine::reset`, i.e.
// `reset_consuming(rt, pe, body)` whose reset sync returns `body_err` (a failing call also sets the slot; Clear check).
// `consume = false` is the pre-fix reset (body only). Returns the thrown code, 0 on success.
inline int reset(bool& corrupted, Readout& r, Pe& pe, int body_err, bool consume = true) {
  const Rt rt(r.rt());
  w6r5_test::Dev5::fail_get() = false;
  w6r5_test::Dev5::fail_set_to() = -1;
  auto body = [&] {
    if (body_err != 0) r.pending = body_err;
    w6chk::check(rt, body_err, "cudaStreamSynchronize(reset)", w6chk::ErrPolicy::Clear);
  };
  try {
    w6entry::run_reset<w6r5_test::Dev5, w6r5_test::Prof>(corrupted, 3, nullptr, "reset", [&] {
      if (consume) {
        w6chk::reset_consuming(rt, pe, body);
      } else {
        body();
      }
    });
  } catch (const w6chk::CallError<int>& e) {
    return e.code;
  }
  return 0;
}

// A live fake owner lifetime `tok` for injected-token checks (`keep` stands in for the owner's `thread_local`
// sentinel: the lifetime expires once `keep` is released).
struct FakeOwner {
  std::shared_ptr<const int> keep = std::make_shared<const int>(0);
  w6chk::ThreadLifetime life;
  explicit FakeOwner(uint64_t tok) : life{tok, keep} {}
};

// `pe` holds `tok`'s record with `code`.
inline bool has_rec(const Pe& pe, int code, uint64_t tok = w6chk::current_thread_token()) {
  const Pe::Entry* e = pe.lookup(tok);
  return e != nullptr && e->code == code;
}

// An explicit FRT1 failure (kernel 1, `kFakeInval`): latched, error pending and recorded for this thread lifetime.
inline bool fail_explicit(bool& corrupted, Readout& r, Pe& pe) {
  const bool ok = readout(Tri::On, corrupted, r, pe, 1, kFakeInval) == kFakeInval;
  return ok && corrupted && r.pending == kFakeInval && r.clears == 0 && pe.size() == 1u &&
         has_rec(pe, kFakeInval);
}

inline bool test_reset_consumes_preserved_frt1_error() {
  {  // (a) same-thread successful reset consumes the matching error once; the next healthy readout succeeds.
    Readout r;
    bool corrupted = false;
    Pe pe;
    W6R12_REQUIRE(fail_explicit(corrupted, r, pe));
    const int peeks = r.peeks;
    W6R12_REQUIRE(reset(corrupted, r, pe, 0) == 0);
    W6R12_REQUIRE(!corrupted && r.pending == 0 && r.clears == 1 && r.peeks == peeks + 1 &&
                  pe.size() == 0u);
    const int launches = r.launches;
    W6R12_REQUIRE(readout(Tri::On, corrupted, r, pe, -1, 0) == 0);
    W6R12_REQUIRE(!corrupted && r.pending == 0 && r.clears == 1 && r.launches == launches + 3 &&
                  pe.size() == 0u);
  }
  {  // control: the pre-fix reset leaves the stale error, so the next healthy readout fails on it.
    Readout r;
    bool corrupted = false;
    Pe pe;
    W6R12_REQUIRE(fail_explicit(corrupted, r, pe));
    W6R12_REQUIRE(reset(corrupted, r, pe, 0, false) == 0 && !corrupted && r.pending == kFakeInval);
    W6R12_REQUIRE(readout(Tri::On, corrupted, r, pe, -1, 0) == kFakeInval && corrupted);
  }
  {  // (b) a different pending error in the same slot is NOT consumed (one peek, 0 clears).
    Readout r;
    bool corrupted = false;
    Pe pe;
    W6R12_REQUIRE(fail_explicit(corrupted, r, pe));
    r.pending = kFakeIllegal;
    W6R12_REQUIRE(reset(corrupted, r, pe, 0) == 0);
    W6R12_REQUIRE(!corrupted && r.pending == kFakeIllegal && r.clears == 0 && pe.size() == 0u);
  }
  {  // (b') the caller already consumed it (`cudaGetLastError`): peek is clean, nothing else is cleared.
    Readout r;
    bool corrupted = false;
    Pe pe;
    W6R12_REQUIRE(fail_explicit(corrupted, r, pe));
    (void)r.rt().clear_last_error();
    W6R12_REQUIRE(reset(corrupted, r, pe, 0) == 0 && !corrupted && r.pending == 0 &&
                  r.clears == 1 && pe.size() == 0u);
  }
  {  // (c) a reset failure fails on its OWN code (never masked) and leaves the engine latched; a retry recovers.
    Readout r;
    bool corrupted = false;
    Pe pe;
    W6R12_REQUIRE(fail_explicit(corrupted, r, pe));
    W6R12_REQUIRE(reset(corrupted, r, pe, kFakeIllegal) == kFakeIllegal);
    W6R12_REQUIRE(corrupted && r.pending == 0 && r.clears == 2 && pe.size() == 0u);
    W6R12_REQUIRE(reset(corrupted, r, pe, 0) == 0 && !corrupted && r.clears == 2);
  }
  {  // (c') a reset failing at its device entry runs no consume: error and record stay for the retry.
    Readout r;
    bool corrupted = false;
    Pe pe;
    W6R12_REQUIRE(fail_explicit(corrupted, r, pe));
    bool threw = false;
    w6r5_test::Dev5::fail_gets() = 1;
    try {
      w6entry::run_reset<w6r5_test::Dev5, w6r5_test::Prof>(
          corrupted, 3, nullptr, "reset", [&] { w6chk::reset_consuming(Rt(r.rt()), pe, [] {}); });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    w6r5_test::Dev5::fail_gets() = 0;
    W6R12_REQUIRE(threw && corrupted && r.pending == kFakeInval && r.clears == 0 &&
                  has_rec(pe, kFakeInval));
    W6R12_REQUIRE(reset(corrupted, r, pe, 0) == 0 && !corrupted && r.pending == 0 &&
                  r.clears == 1 && pe.size() == 0u);
  }
  {  // (d) another thread's successful reset never peeks, clears or retires the record; the owner's later reset
    // consumes its own pending error and retires the record, and the owner's next healthy readout succeeds.
    Readout r;
    bool corrupted = false;
    Pe pe;
    W6R12_REQUIRE(fail_explicit(corrupted, r, pe));
    const uint64_t owner = w6chk::current_thread_token();
    const int peeks = r.peeks;
    int b_rc = -1;
    std::thread b([&] { b_rc = reset(corrupted, r, pe, 0); });
    b.join();
    W6R12_REQUIRE(b_rc == 0 && !corrupted && r.peeks == peeks && r.clears == 0 &&
                  r.pending == kFakeInval);
    W6R12_REQUIRE(pe.size() == 1u && has_rec(pe, kFakeInval, owner));
    W6R12_REQUIRE(reset(corrupted, r, pe, 0) == 0);
    W6R12_REQUIRE(!corrupted && r.peeks == peeks + 1 && r.clears == 1 && r.pending == 0 &&
                  pe.size() == 0u);
    W6R12_REQUIRE(readout(Tri::On, corrupted, r, pe, -1, 0) == 0 && !corrupted && r.pending == 0 &&
                  pe.size() == 0u);
  }
  return true;
}

// The record owner is a never-reused thread-lifetime token. (a) Thread A preserves and exits; a later thread B gets a
// distinct, larger token, and its own independent error with the SAME code is neither peeked nor cleared by its
// reset, which also leaves A's record intact. (b) Worst-case OS id reuse, deterministic: on ONE OS thread (identical
// `std::thread::id`), a record of lifetime `ta` survives a reset of lifetime `ta + 1`; only `ta` consumes it.
inline bool test_reset_owner_is_lifetime_token() {
  {  // (a)
    Readout r;
    bool corrupted = false;
    Pe pe;
    uint64_t ta = 0u, tb = 0u;
    int a_rc = 0, b_rc = -1;
    std::thread a([&] {
      ta = w6chk::current_thread_token();
      a_rc = readout(Tri::On, corrupted, r, pe, 1, kFakeInval);
    });
    a.join();
    W6R12_REQUIRE(a_rc == kFakeInval && pe.size() == 1u && has_rec(pe, kFakeInval, ta) && ta != 0u);
    r.pending = 0;  // A's per-thread error slot ends with A
    const int peeks = r.peeks;
    std::thread b([&] {
      tb = w6chk::current_thread_token();
      r.pending = kFakeInval;  // B's own, unrelated error with the same code
      b_rc = reset(corrupted, r, pe, 0);
    });
    b.join();
    W6R12_REQUIRE(tb > ta && tb != w6chk::current_thread_token() && b_rc == 0 && !corrupted);
    W6R12_REQUIRE(r.peeks == peeks && r.clears == 0 && r.pending == kFakeInval);
    W6R12_REQUIRE(pe.size() == 1u && has_rec(pe, kFakeInval, ta));
  }
  {  // (b)
    Readout r;
    Pe pe;
    const Rt rt(r.rt());
    const uint64_t ta = w6chk::current_thread_token() + 1000u;
    const FakeOwner a(ta);
    r.pending = kFakeInval;
    bool threw = false;
    pe.ensure_slot(a.life);
    try {
      w6chk::check_rec(rt, kFakeInval, "launch_frt1_draft_readout(mtp)", w6chk::ErrPolicy::Preserve,
                       pe, &a.life);
    } catch (const w6chk::CallError<int>& e) {
      threw = e.code == kFakeInval;
    }
    W6R12_REQUIRE(threw && pe.size() == 1u && has_rec(pe, kFakeInval, ta) && r.clears == 0);
    const int peeks = r.peeks;
    w6chk::reset_consuming(rt, pe, [] {}, ta + 1u);
    W6R12_REQUIRE(r.peeks == peeks && r.clears == 0 && r.pending == kFakeInval &&
                  has_rec(pe, kFakeInval, ta));
    w6chk::reset_consuming(rt, pe, [] {}, ta);
    W6R12_REQUIRE(r.peeks == peeks + 1 && r.clears == 1 && r.pending == 0 && pe.size() == 0u);
  }
  return true;
}

struct ReplayOutcome {
  bool threw = false, corrupted = false, graph_live = true, has_last_h = true;
  int code = 0, embs = 0, uploads = 0, launches = 0, syncs = 0;
  std::string what;
  size_t produced = 99u;
  Readout r;
  Pe pe;
};

// `run_mtp_step_and_sample` replay under `isolate_mtp_maintenance`: the armed pin fence (`pin_fence_exit` on scope
// exit) around the production `mtpc::replay_step`; the embedding H2D / control H2D / graph launch fail independently.
inline ReplayOutcome run_replay(Tri mode, int upload_err, int launch_err, int emb_err = 0) {
  ReplayOutcome o;
  const bool frt1_explicit = w6frt1::readout_explicit(mode, true);
  const Rt rt(o.r.rt());
  if (frt1_explicit)
    w6chk::provision_slot(o.pe);  // the entry preflight, before the step's first CUDA op
  try {
    o.produced = mc::isolate_mtp_maintenance(o.corrupted, o.has_last_h, [&]() -> size_t {
      struct Fence {
        bool& c;
        int& syncs;
        bool armed;
        ~Fence() {
          mc::pin_fence_exit(armed, c, [this] {
            ++syncs;
            return 0;
          });
        }
      } fence{o.corrupted, o.syncs, true};
      mc::replay_step(
          0, frt1_explicit, o.corrupted, fence.armed,
          [&] {
            ++o.embs;
            if (emb_err != 0) o.r.pending = emb_err;
            return emb_err;
          },
          [&] {
            ++o.uploads;
            if (upload_err != 0) o.r.pending = upload_err;
            return upload_err;
          },
          [&] {
            ++o.launches;
            if (launch_err != 0) o.r.pending = launch_err;
            return launch_err;
          },
          [&o] { o.graph_live = false; },
          [&](int c, w6chk::ErrPolicy pol, const char* where) {
            w6chk::check_rec(rt, c, where, pol, o.pe);
          },
          [&fence] {
            ++fence.syncs;
            return 0;
          });
      fence.armed = false;  // the readback stages succeeded
      return 2u;
    });
  } catch (const w6chk::CallError<int>& e) {
    o.threw = true;
    o.code = e.code;
    o.what = e.what();
  }
  return o;
}

inline bool test_replay_step_independent_failures() {
  for (int err : {kFakeInval, kFakeIllegal}) {
    for (int which = 0; which < 2;
         ++which) {  // 0: control H2D fails (launch skipped), 1: graph launch fails
      const int up = (which == 0) ? err : 0;
      const int ln = (which == 1) ? err : 0;
      for (Tri mode : {Tri::On, Tri::Auto}) {
        const ReplayOutcome o = run_replay(mode, up, ln);
        const char* where = (which == 0) ? "mtp_chain_ctl_h2d" : "mtp_chain_graph_launch";
        W6R12_REQUIRE(o.threw && o.code == err && o.what.find(where) != std::string::npos &&
                      o.corrupted);
        W6R12_REQUIRE(!o.graph_live && !o.has_last_h && o.embs == 1);
        W6R12_REQUIRE(o.uploads == 1 && o.launches == which && o.syncs == 1 && o.produced == 99u);
        if (mode == Tri::On) {  // Preserve: 0 clears, error pending and recorded for reset
          W6R12_REQUIRE(o.r.clears == 0 && o.r.pending == err && o.pe.size() == 1u &&
                        has_rec(o.pe, err));
        } else {  // Clear: exactly 1 clear, nothing recorded
          W6R12_REQUIRE(o.r.clears == 1 && o.r.pending == 0 && o.pe.size() == 0u);
        }
      }
    }
  }
  for (Tri mode : {Tri::On, Tri::Auto}) {  // clean replay: graph kept, no cleanup sync, no clear
    const ReplayOutcome ok = run_replay(mode, 0, 0);
    W6R12_REQUIRE(!ok.threw && ok.produced == 2u && !ok.corrupted && ok.graph_live &&
                  ok.syncs == 0);
    W6R12_REQUIRE(ok.embs == 1 && ok.uploads == 1 && ok.launches == 1 && ok.r.clears == 0 &&
                  ok.pe.size() == 0u);
  }
  return true;
}

inline bool test_fill_vx_pos_bounded() {
  static constexpr int32_t kSentinel = 0x5a5a5a5a;
  int32_t buf[8];
  auto fill_sentinel = [&buf] {
    for (int32_t& v : buf) v = kSentinel;
  };
  auto untouched_from = [&buf](uint32_t t0) {
    for (uint32_t t = t0; t < 8u; ++t) {
      if (buf[t] != kSentinel) return false;
    }
    return true;
  };
  fill_sentinel();
  W6R12_REQUIRE(vx::fill_vx_pos(buf, INT32_MAX - 2, 2u));
  W6R12_REQUIRE(buf[0] == INT32_MAX - 2 && buf[1] == INT32_MAX - 1 && untouched_from(2u));
  fill_sentinel();
  W6R12_REQUIRE(vx::fill_vx_pos(buf, INT32_MAX - 2, 3u) && buf[2] == INT32_MAX &&
                untouched_from(3u));
  fill_sentinel();
  W6R12_REQUIRE(!vx::fill_vx_pos(buf, INT32_MAX - 2, 4u) &&
                untouched_from(0u));  // base + 3 would overflow
  W6R12_REQUIRE(!vx::fill_vx_pos(buf, 0, 0u) && !vx::fill_vx_pos(buf, 0, vx::kMaxVerifyM + 1u) &&
                untouched_from(0u));
  W6R12_REQUIRE(!vx::fill_vx_pos(nullptr, 0, 1u) && !vx::fill_vx_pos(buf, -1, 1u) &&
                untouched_from(0u));
  W6R12_REQUIRE(vx::fill_vx_pos(buf, 7, vx::kMaxVerifyM) && buf[0] == 7 && buf[5] == 12 &&
                untouched_from(6u));
  return true;
}

inline bool run_all_wave6_r12_tests() {
  return test_reset_consumes_preserved_frt1_error() && test_reset_owner_is_lifetime_token() &&
         test_replay_step_independent_failures() && test_fill_vx_pos_bounded();
}

#undef W6R12_REQUIRE

}  // namespace w6r12_test
