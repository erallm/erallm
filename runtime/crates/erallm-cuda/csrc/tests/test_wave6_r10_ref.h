// Wave 6 Astra R10 / R11 0-GPU checks (real `w6frt1` / `mtpc` / `w6chk` / `w6audit` code, a fake CUDA runtime with a
// per-thread pending-error slot: `peek()` = `cudaPeekAtLastError`, `clear_last_error()` = `cudaGetLastError`):
// (1) an explicit ERALLM_CUDA_FRT1_DRAFT=1 readout failure (intermediate or final kernel of the real
// `w6frt1::launch_chain`, checked by non-clearing peeks) inside `mtpc::isolate_mtp_maintenance` latches
// `engine_corrupted` and the ORIGINAL exception escapes (a `CallError` keeps its code and message, 0 clears, the
// pending error still set) even though the pin fence's cleanup sync succeeds; Auto / Off keep the isolated zero-draft
// commit (exactly 1 clear, pending slot consumed, engine intact); (2) the verify audit's `w6audit::max_abs_diff`
// never lets a later finite entry erase a NaN difference, and ignores bitwise-equal entries.
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "test_wave6_r9_ref.h"
#include "wave6_audit_core.h"
#include "wave6_cuda_check.h"
#include "wave6_frt1_policy.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
// clang-format on

namespace w6r10_test {

#define W6R10_REQUIRE(cond)                                                   \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::printf("      wave6 r10: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                           \
    }                                                                         \
  } while (0)

using w6env::Tri;
namespace mc = erallm::mtpc;

enum class Escape { None, CallError, Runtime, Other };

// Fake runtime with one pending-error slot. A failing launch / call stores its code in `pending`; `peek()` reads it
// without consuming (`cudaPeekAtLastError`); `clear_last_error()` returns and consumes it (`cudaGetLastError`).
struct PendRt {
  static constexpr int kOk = 0;
  int* pending = nullptr;
  int* clears = nullptr;
  int* peeks = nullptr;
  int clear_last_error() const noexcept {
    ++*clears;
    const int e = *pending;
    *pending = 0;
    return e;
  }
  int peek() const noexcept {
    ++*peeks;
    return *pending;
  }
  [[noreturn]] void fail(int e, const char* where) const {
    throw w6chk::CallError<int>(where, "fake cuda error", e);
  }
};

constexpr int kReadoutKernels =
    11;  // had128, scan, stats, hist, cutoff, count, scan_chunks, scatter, dedup, rescore, argmax

struct Readout {
  int pending = 0, clears = 0, peeks = 0, launches = 0;
  PendRt rt() { return PendRt{&pending, &clears, &peeks}; }
};

// `q4spec::launch_frt1_draft_readout` + its `run_mtp_draft_lm_head` call: the real `w6frt1::launch_chain` over the 11
// readout kernels (kernel `fail_at` stores `err` in the pending slot; -1 = all clean) under `w6frt1::run_readout`
// with `w6chk::check` on the fake runtime. `host_throw` makes the launcher itself throw a non-CUDA exception.
inline void readout(Tri mode, bool& corrupted, Readout& r, int fail_at, int err, bool host_throw) {
  const PendRt rt = r.rt();
  auto k = [&r, fail_at, err](int i) {
    return [&r, fail_at, err, i] {
      ++r.launches;
      if (i == fail_at) r.pending = err;
    };
  };
  w6frt1::run_readout(
      mode, corrupted,
      [&]() -> int {
        if (host_throw) throw std::runtime_error("frt1 host fault");
        return w6frt1::launch_chain(
            0, [&rt] { return rt.peek(); }, k(0), k(1), k(2), k(3), k(4), k(5), k(6), k(7), k(8),
            k(9), k(10));
      },
      [&rt](int e, w6chk::ErrPolicy pol) {
        w6chk::check(rt, e, "launch_frt1_draft_readout(mtp)", pol);
      });
}

inline bool call_error_msg_ok(const char* what, const char* where) {
  return std::strstr(what, where) != nullptr && std::strstr(what, "fake cuda error") != nullptr;
}

struct Outcome {
  Escape escape = Escape::None;
  size_t produced = 99u;
  int code = 0;
  bool msg_ok = false;
  bool same_object = false;
  bool corrupted = false;
  bool has_last_h = true;
  int cleanup_calls = 0;
  Readout r;
};

// One commit-time MTP maintenance round as in `commit_spec_and_draft`: the body arms a pin fence whose scope-exit
// cleanup sync SUCCEEDS (`pin_fence_exit` with 0), then runs the FRT1 readout (`readout`).
inline Outcome run_round(Tri mode, int fail_at, int err, bool host_throw) {
  Outcome o;
  bool corrupted = false;
  const void* thrown = nullptr;
  try {
    o.produced = mc::isolate_mtp_maintenance(corrupted, o.has_last_h, [&]() -> size_t {
      struct Fence {
        bool& c;
        int& calls;
        ~Fence() {
          mc::pin_fence_exit(true, c, [this] {
            ++calls;
            return 0;
          });
        }
      } fence{corrupted, o.cleanup_calls};
      try {
        readout(mode, corrupted, o.r, fail_at, err, host_throw);
      } catch (const std::exception& e) {
        thrown = &e;
        throw;
      }
      return 3u;
    });
  } catch (const w6chk::CallError<int>& e) {
    o.escape = Escape::CallError;
    o.code = e.code;
    o.msg_ok = call_error_msg_ok(e.what(), "launch_frt1_draft_readout(mtp)");
    o.same_object = (thrown == &e);
  } catch (const std::runtime_error& e) {
    o.escape = Escape::Runtime;
    o.msg_ok = std::strcmp(e.what(), "frt1 host fault") == 0;
    o.same_object = (thrown == &e);
  } catch (...) {
    o.escape = Escape::Other;
  }
  o.corrupted = corrupted;
  return o;
}

inline bool test_frt1_on_readout_failure_escapes_isolation() {
  // On + a failed intermediate (first, middle) or final kernel: the chain stops at the failure (peeks only, never
  // a clear), the readout latches, the original CallError (same object, code + message) escapes, the pending error
  // is still set; the clean cleanup sync ran exactly once and changed nothing; never a zero-draft commit.
  for (int fail_at : {0, 5, kReadoutKernels - 1}) {
    for (int err : {w6r8_test::kFakeInval, w6r8_test::kFakeIllegal}) {
      const Outcome o = run_round(Tri::On, fail_at, err, false);
      W6R10_REQUIRE(o.escape == Escape::CallError && o.same_object);
      W6R10_REQUIRE(o.code == err && o.msg_ok);
      W6R10_REQUIRE(o.corrupted && !o.has_last_h);
      W6R10_REQUIRE(o.produced == 99u);
      W6R10_REQUIRE(o.r.launches == fail_at + 1 && o.r.peeks == fail_at + 1);
      W6R10_REQUIRE(o.r.clears == 0 && o.r.pending == err && o.cleanup_calls == 1);
    }
  }
  // On + a non-CUDA throw from the readout: latched, the same exception object escapes.
  const Outcome h = run_round(Tri::On, -1, 0, true);
  W6R10_REQUIRE(h.escape == Escape::Runtime && h.msg_ok && h.same_object && h.corrupted &&
                h.produced == 99u);
  W6R10_REQUIRE(h.r.clears == 0 && h.r.launches == 0);
  // On + clean launch: all 11 kernels peeked, no latch, no clear, the drafts commit.
  const Outcome ok = run_round(Tri::On, -1, 0, false);
  W6R10_REQUIRE(ok.escape == Escape::None && ok.produced == 3u && !ok.corrupted && ok.has_last_h);
  W6R10_REQUIRE(ok.r.clears == 0 && ok.r.launches == kReadoutKernels &&
                ok.r.peeks == kReadoutKernels);
  return true;
}

inline bool test_frt1_auto_readout_failure_isolates() {
  // Auto / Off: the chain still only peeks; the single run_readout Clear check consumes the pending error exactly
  // once, and the round is the isolated zero-draft commit with the engine intact.
  for (Tri mode : {Tri::Auto, Tri::Off}) {
    for (int fail_at : {0, 5, kReadoutKernels - 1}) {
      const Outcome o = run_round(mode, fail_at, w6r8_test::kFakeIllegal, false);
      W6R10_REQUIRE(o.escape == Escape::None && o.produced == 0u);
      W6R10_REQUIRE(!o.corrupted && !o.has_last_h);
      W6R10_REQUIRE(o.r.launches == fail_at + 1 && o.r.peeks == fail_at + 1);
      W6R10_REQUIRE(o.r.clears == 1 && o.r.pending == 0 && o.cleanup_calls == 1);
    }
    const Outcome ok = run_round(mode, -1, 0, false);
    W6R10_REQUIRE(ok.escape == Escape::None && ok.produced == 3u && !ok.corrupted &&
                  ok.r.clears == 0);
  }
  return true;
}

inline bool test_audit_max_abs_diff_keeps_nan() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float a0[2] = {nan, 0.0f}, b0[2] = {1.0f, 0.0f};
  W6R10_REQUIRE(std::isnan(w6audit::max_abs_diff(a0, b0, 2u)));
  const float a1[2] = {0.0f, nan}, b1[2] = {0.0f, 1.0f};
  W6R10_REQUIRE(std::isnan(w6audit::max_abs_diff(a1, b1, 2u)));
  const float a2[2] = {nan, 5.0f},
              b2[2] = {1.0f, 0.0f};  // a larger later finite difference cannot replace NaN
  W6R10_REQUIRE(std::isnan(w6audit::max_abs_diff(a2, b2, 2u)));
  const float a3[2] = {1.0f, -2.5f}, b3[2] = {1.0f, 0.5f};
  W6R10_REQUIRE(w6audit::max_abs_diff(a3, b3, 2u) == 3.0f);
  const float a4[3] = {nan, inf, 2.0f};  // bitwise-equal entries (identical NaN, inf) add nothing
  W6R10_REQUIRE(w6audit::max_abs_diff(a4, a4, 3u) == 0.0f);
  const float a5[1] = {inf}, b5[1] = {-inf};
  W6R10_REQUIRE(w6audit::max_abs_diff(a5, b5, 1u) == inf);
  W6R10_REQUIRE(w6audit::max_abs_diff(a3, b3, 0u) == 0.0f);
  return true;
}

inline bool run_all_wave6_r10_tests() {
  return test_frt1_on_readout_failure_escapes_isolation() &&
         test_frt1_auto_readout_failure_isolates() && test_audit_max_abs_diff_keeps_nan();
}

#undef W6R10_REQUIRE

}  // namespace w6r10_test
