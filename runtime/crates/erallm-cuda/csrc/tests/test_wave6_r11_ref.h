// Wave 6 Astra R11 0-GPU checks (real `w6frt1` / `mtpc` / `w6chk` code, the r10 pending-slot fake runtime):
// (1) ERALLM_CUDA_FRT1_DRAFT=1 + ERALLM_CUDA_MTP_GRAPH=1: an explicit FRT1 readout failure inside the chain-step
// capture window (`mtpc::run_capture_window`) escapes `isolate_mtp_maintenance` as the ORIGINAL exception object
// (code + message, 0 clears, pending error intact, `engine_corrupted`), while the `CaptureWindow` destructor ends the
// capture once, resets the control override and destroys the partial graph; Auto keeps the recorded-body path;
// (2) eager readback stages (token D2H, prob D2H, completion sync) after a clean explicit FRT1 readout latch
// corruption and preserve the CUDA error (`mtpc::readback_stage`), even when the cleanup sync succeeds; Auto still
// isolates to 0 drafts (1 clear, engine intact).
#pragma once

// clang-format off
#include "test_wave6_r10_ref.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
// clang-format on

namespace w6r11_test {

#define W6R11_REQUIRE(cond)                                                   \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::printf("      wave6 r11: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                           \
    }                                                                         \
  } while (0)

using w6env::Tri;
using w6r10_test::Escape;
using w6r10_test::Readout;
namespace mc = erallm::mtpc;

// Mirrors the production capture `end` lambda: end the capture (yielding a graph), destroy it on the unwind path.
struct CapFake {
  const int32_t* slot = nullptr;
  int32_t ctl[4] = {};
  int ends = 0, unwinding_ends = 0, destroys = 0;
  bool slot_set_in_body = false, graph_live = false;
  int end(bool unwinding) noexcept {
    ++ends;
    graph_live = true;
    if (unwinding) {
      ++unwinding_ends;
      ++destroys;
      graph_live = false;
    }
    return 0;
  }
};

struct Result {
  Escape escape = Escape::None;
  int code = 0;
  bool msg_ok = false, same_object = false, corrupted = false, has_last_h = true;
  size_t produced = 99u;
};

// Classifies the exception that escaped `isolate_mtp_maintenance`; `thrown` is the object the body saw.
template <class Body>
inline void run_isolated(Result& res, bool& corrupted, const void*& thrown, const char* where,
                         Body&& body) {
  try {
    res.produced = mc::isolate_mtp_maintenance(corrupted, res.has_last_h, body);
  } catch (const w6chk::CallError<int>& e) {
    res.escape = Escape::CallError;
    res.code = e.code;
    res.msg_ok = w6r10_test::call_error_msg_ok(e.what(), where);
    res.same_object = (thrown == &e);
  } catch (const std::runtime_error& e) {
    res.escape = Escape::Runtime;
    res.msg_ok = std::strcmp(e.what(), "frt1 host fault") == 0;
    res.same_object = (thrown == &e);
  } catch (...) {
    res.escape = Escape::Other;
  }
  res.corrupted = corrupted;
}

struct CapOutcome {
  Result res;
  int errs_body = -7, errs_end = -7;  // -7: the window returned no recorded result (rethrown)
  CapFake f;
  Readout r;
};

// `capture_mtp_chain_graph` (FRT1_DRAFT=<mode>, MTP_GRAPH=1) inside the commit-time isolation, after its eager step
// disarmed the pin fence: the capture body (chain step) runs the FRT1 readout (`w6r10_test::readout`).
inline CapOutcome run_capture(Tri mode, int fail_at, int err, bool host_throw) {
  CapOutcome o;
  bool corrupted = false;
  const void* thrown = nullptr;
  run_isolated(o.res, corrupted, thrown, "launch_frt1_draft_readout(mtp)", [&]() -> size_t {
    auto end = [&o](bool unwinding) noexcept { return o.f.end(unwinding); };
    int errs[mc::CAP_N_ERR] = {0, 0, 0, 0, 0, 0, 0};
    mc::CaptureWhat what;
    mc::run_capture_window<w6chk::CallError<int>>(
        errs, what, o.f.slot, static_cast<const int32_t*>(o.f.ctl),
        [&] {
          o.f.slot_set_in_body = (o.f.slot == o.f.ctl);
          try {
            w6r10_test::readout(mode, corrupted, o.r, fail_at, err, host_throw);
          } catch (const std::exception& e) {
            thrown = &e;
            throw;
          }
        },
        end, corrupted);
    o.errs_body = errs[mc::CAP_BODY];
    o.errs_end = errs[mc::CAP_END];
    return 2u;
  });
  return o;
}

inline bool test_frt1_on_capture_failure_rethrows_original() {
  for (int fail_at : {0, w6r10_test::kReadoutKernels - 1}) {
    for (int err : {w6r8_test::kFakeInval, w6r8_test::kFakeIllegal}) {
      const CapOutcome o = run_capture(Tri::On, fail_at, err, false);
      W6R11_REQUIRE(o.res.escape == Escape::CallError && o.res.same_object);
      W6R11_REQUIRE(o.res.code == err && o.res.msg_ok);
      W6R11_REQUIRE(o.res.corrupted && !o.res.has_last_h && o.res.produced == 99u);
      W6R11_REQUIRE(o.r.clears == 0 && o.r.pending == err);  // no drain anywhere on the way out
      W6R11_REQUIRE(o.errs_body == -7 && o.errs_end == -7);  // not recorded / re-wrapped
      W6R11_REQUIRE(o.f.slot_set_in_body && o.f.slot == nullptr);
      W6R11_REQUIRE(o.f.ends == 1 && o.f.unwinding_ends == 1 && o.f.destroys == 1 &&
                    !o.f.graph_live);
    }
  }
  // A non-CUDA throw from the explicit readout: latched, the same object escapes, the window still cleans up.
  const CapOutcome h = run_capture(Tri::On, -1, 0, true);
  W6R11_REQUIRE(h.res.escape == Escape::Runtime && h.res.msg_ok && h.res.same_object &&
                h.res.corrupted);
  W6R11_REQUIRE(h.f.slot == nullptr && h.f.ends == 1 && h.f.unwinding_ends == 1 && !h.f.graph_live);
  // Clean explicit readout: the window closes normally and keeps the graph.
  const CapOutcome ok = run_capture(Tri::On, -1, 0, false);
  W6R11_REQUIRE(ok.res.escape == Escape::None && ok.res.produced == 2u && !ok.res.corrupted &&
                ok.r.clears == 0);
  W6R11_REQUIRE(ok.errs_body == 0 && ok.errs_end == 0 && ok.f.ends == 1 &&
                ok.f.unwinding_ends == 0);
  W6R11_REQUIRE(ok.f.graph_live && ok.f.slot == nullptr);
  return true;
}

inline bool test_frt1_auto_capture_failure_recorded() {
  // Auto: the Clear readout check consumes the error once, nothing latches, the window records the body code and
  // closes normally (the caller then classifies it: the existing MTP_GRAPH=1 opt-in failure path).
  const CapOutcome o = run_capture(Tri::Auto, 3, w6r8_test::kFakeIllegal, false);
  W6R11_REQUIRE(o.res.escape == Escape::None && o.res.produced == 2u && !o.res.corrupted);
  W6R11_REQUIRE(o.r.clears == 1 && o.r.pending == 0);
  W6R11_REQUIRE(o.errs_body == w6r8_test::kFakeIllegal && o.errs_end == 0);
  W6R11_REQUIRE(o.f.ends == 1 && o.f.unwinding_ends == 0 && o.f.slot == nullptr);
  return true;
}

struct StageOutcome {
  Result res;
  int cleanup_calls = 0;
  bool graph_live = true;
  Readout r;
};

// `run_mtp_step_and_sample` after its CLEAN FRT1 readout: the draft D2H, prob D2H and completion sync go through the
// real `mtpc::readback_stage` (`frt1_explicit = w6frt1::readout_explicit(mode, true)`); stage `fail_stage` fails with
// `err` (a failing runtime call also sets the pending slot); the armed pin fence's cleanup sync succeeds.
inline StageOutcome run_step(Tri mode, bool replay, int fail_stage, int err) {
  static const char* const kStage[3] = {"mtp_tok_d2h", "mtp_prob_d2h", "sync(mtp_draft)"};
  StageOutcome o;
  bool corrupted = false;
  const void* thrown = nullptr;
  const char* where = (fail_stage >= 0 && fail_stage < 3) ? kStage[fail_stage] : "";
  run_isolated(o.res, corrupted, thrown, where, [&]() -> size_t {
    struct Fence {
      bool& c;
      int& calls;
      bool armed;
      ~Fence() {
        mc::pin_fence_exit(armed, c, [this] {
          ++calls;
          return 0;
        });
      }
    } fence{corrupted, o.cleanup_calls, true};
    w6r10_test::readout(mode, corrupted, o.r, -1, 0, false);
    const bool frt1_explicit = w6frt1::readout_explicit(mode, true);
    const w6r10_test::PendRt rt = o.r.rt();
    for (int s = 0; s < 3; ++s) {
      const int e = (s == fail_stage) ? err : 0;
      if (e != 0) o.r.pending = e;
      try {
        mc::readback_stage(
            e, replay, frt1_explicit, corrupted, [&o] { o.graph_live = false; },
            [&rt, s](int c, w6chk::ErrPolicy pol) { w6chk::check(rt, c, kStage[s], pol); });
      } catch (const std::exception& ex) {
        thrown = &ex;
        throw;
      }
    }
    fence.armed = false;
    return 2u;
  });
  return o;
}

inline bool test_frt1_on_readback_failure_latches() {
  W6R11_REQUIRE(w6frt1::readout_explicit(Tri::On, true) &&
                !w6frt1::readout_explicit(Tri::On, false));
  W6R11_REQUIRE(!w6frt1::readout_explicit(Tri::Auto, true) &&
                !w6frt1::readout_explicit(Tri::Off, false));
  for (int stage = 0; stage < 3; ++stage) {
    for (int err : {w6r8_test::kFakeInval, w6r8_test::kFakeIllegal}) {
      // On, eager: latched, original CallError (same object, stage name + code), 0 clears, pending intact,
      // the clean cleanup sync ran once and changed nothing; never a zero-draft commit.
      const StageOutcome o = run_step(Tri::On, false, stage, err);
      W6R11_REQUIRE(o.res.escape == Escape::CallError && o.res.same_object);
      W6R11_REQUIRE(o.res.code == err && o.res.msg_ok);
      W6R11_REQUIRE(o.res.corrupted && !o.res.has_last_h && o.res.produced == 99u);
      W6R11_REQUIRE(o.r.clears == 0 && o.r.pending == err && o.cleanup_calls == 1 && o.graph_live);
      // Auto, eager: Clear (1 clear, pending consumed), no latch, isolated zero-draft commit.
      const StageOutcome a = run_step(Tri::Auto, false, stage, err);
      W6R11_REQUIRE(a.res.escape == Escape::None && a.res.produced == 0u && !a.res.corrupted);
      W6R11_REQUIRE(!a.res.has_last_h && a.r.clears == 1 && a.r.pending == 0 &&
                    a.cleanup_calls == 1);
      // Replay of a graph holding the explicit readout: latched, graph dropped, error preserved.
      const StageOutcome g = run_step(Tri::On, true, stage, err);
      W6R11_REQUIRE(g.res.escape == Escape::CallError && g.res.same_object && g.res.corrupted &&
                    !g.graph_live);
      W6R11_REQUIRE(g.r.clears == 0 && g.r.pending == err);
      // Replay without explicit FRT1: latched and dropped as before, default Clear.
      const StageOutcome ga = run_step(Tri::Auto, true, stage, err);
      W6R11_REQUIRE(ga.res.escape == Escape::CallError && ga.res.corrupted && !ga.graph_live);
      W6R11_REQUIRE(ga.r.clears == 1 && ga.r.pending == 0);
    }
  }
  for (Tri mode : {Tri::On, Tri::Auto}) {
    const StageOutcome ok = run_step(mode, false, -1, 0);
    W6R11_REQUIRE(ok.res.escape == Escape::None && ok.res.produced == 2u && !ok.res.corrupted);
    W6R11_REQUIRE(ok.r.clears == 0 && ok.cleanup_calls == 0);
  }
  return true;
}

inline bool run_all_wave6_r11_tests() {
  return test_frt1_on_capture_failure_rethrows_original() &&
         test_frt1_auto_capture_failure_recorded() && test_frt1_on_readback_failure_latches();
}

#undef W6R11_REQUIRE

}  // namespace w6r11_test
