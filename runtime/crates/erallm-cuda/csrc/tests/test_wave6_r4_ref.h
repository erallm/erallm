// Wave 6 Astra R4 0-GPU checks: the corruption latch held through the caller-device restore (public step, MTP commit,
// prefix restore and reset share `w6entry::run_latched` / `w6entry::run_reset`), the non-allocating `ProfilerError`
// and OOM propagation out of the commit-time MTP isolation under sustained allocation failure, device-verified engine
// teardown with the deferred-teardown queue, and the C ABI error formatter consuming the thread-local restore-failure
// flag before its null / zero-capacity early return (standalone via `w6guard::format_c_err`, linked via
// `erallm::write_c_err`). The nested A -> B -> A outer-restore check lives in `test_wave6_r3_ref.h`.
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "wave6_entry.h"
#include "wave6_guard.h"
#include "wave6_profile_core.h"
#include "wave6_teardown.h"
#include "test_wave6_r3_ref.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
// clang-format on

namespace w6r4_test {

#define W6R4_REQUIRE(cond)                                                   \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("      wave6 r4: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

using Dev = w6r3_test::FakeDev;
using Prof = w6r3_test::Prof;

// ---- Major 1: the latch stays armed through `entry.finish()`; reset clears only after its restore ------------------
inline bool test_latch_held_through_device_restore() {
  bool corrupted = false;
  int pos = 0, rejected = 0;
  Prof p;
  // A public step: a latched engine is rejected before any mutation; otherwise arm, then mutate successfully.
  auto step = [&](w6guard::CorruptOnUnwind& latch) {
    if (corrupted) {
      ++rejected;
      throw std::runtime_error("engine state corrupted; reset() required");
    }
    latch.arm();
    ++pos;
  };
  auto run_step = [&] {
    try {
      w6entry::run_latched<Dev, Prof>(corrupted, 3, &p, "step", step);
    } catch (const std::runtime_error&) {
      return false;
    }
    return true;
  };
  auto run_reset = [&] {
    try {
      w6entry::run_reset<Dev, Prof>(corrupted, 3, &p, "reset", [&] { pos = 0; });
    } catch (const std::runtime_error&) {
      return false;
    }
    return true;
  };
  Dev::fail_set_to() = -1;
  Dev::cur() = 5;  // the caller thread's own current device (engine device: 3)
  W6R4_REQUIRE(run_step() && pos == 1 && !corrupted && Dev::cur() == 5);
  Dev::fail_set_to() = 5;  // mutation succeeds, then restoring the caller's device fails
  W6R4_REQUIRE(!run_step() && pos == 2 && corrupted && Dev::cur() == 3);
  Dev::fail_set_to() = -1;
  W6R4_REQUIRE(!run_step() && rejected == 1 && pos == 2 &&
               corrupted);  // every later step requires reset()
  Dev::cur() = 5;           // a caller on device 5 again
  Dev::fail_set_to() =
      5;  // reset body (incl. its final sync) succeeds, the caller-device restore fails
  W6R4_REQUIRE(!run_reset() && pos == 0 && corrupted && Dev::cur() == 3);
  Dev::fail_set_to() = -1;
  W6R4_REQUIRE(!run_step() && rejected == 2 && corrupted);
  Dev::cur() = 5;
  W6R4_REQUIRE(run_reset() && !corrupted &&
               Dev::cur() == 5);  // the ONLY clear: body + restore both succeeded
  W6R4_REQUIRE(run_step() && pos == 1 && !corrupted && Dev::cur() == 5);
  W6R4_REQUIRE(w6prof::tl_active_slot<Prof>() == nullptr && !w6guard::tl_device_restore_failed());
  return true;
}

// ---- Major 2: non-allocating ProfilerError; OOM / profiler failures escape isolate_mtp_maintenance ------------------
inline bool test_profiler_error_nonallocating_and_oom_escapes() {
  using PE = w6prof::ProfilerError;
  static_assert(std::is_base_of<std::exception, PE>::value, "ProfilerError is a std::exception");
  static_assert(std::is_nothrow_constructible<PE, const char*, const char*>::value,
                "noexcept construction");
  static_assert(std::is_nothrow_copy_constructible<PE>::value, "noexcept copy");
  static_assert(noexcept(std::declval<const PE&>().what()), "noexcept what()");
  bool typed = false;
  w6r3_alloc::sustained() = true;  // constructing, throwing and catching it allocates nothing
  try {
    throw PE("ERALLM_CUDA_PROFILE: ", "cudaEventRecord", ": ", "out of memory");
  } catch (const PE& e) {
    typed = std::strcmp(e.what(), "ERALLM_CUDA_PROFILE: cudaEventRecord: out of memory") == 0;
  }
  w6r3_alloc::sustained() = false;
  W6R4_REQUIRE(typed);
  const std::string long_part(600u, 'x');
  const PE trunc("p:", long_part.c_str());
  W6R4_REQUIRE(std::strlen(trunc.what()) == 255u && std::strncmp(trunc.what(), "p:x", 3) == 0);

  namespace mc = erallm::mtpc;
  w6r1_test::FakeProf p;
  p.step_begin("mtp_draft", 0, 0u);  // records "_begin": the next record must grow the name list
  bool corrupted = false, has_last_h = true, threw = false;
  size_t produced = 99u;
  w6r3_alloc::sustained() = true;  // sustained OOM active during gap()
  try {
    produced = mc::isolate_mtp_maintenance(corrupted, has_last_h, [&]() -> size_t {
      p.gap(0, 0u);
      return 2u;
    });
  } catch (const PE&) {
    threw = true;
  }
  w6r3_alloc::sustained() = false;
  p.cancel_step();
  W6R4_REQUIRE(threw && produced == 99u && !has_last_h && !corrupted && p.depth() == 0);
  // A raw allocation failure in the maintenance body propagates too (never a zero-draft success).
  has_last_h = true;
  threw = false;
  w6r3_alloc::sustained() = true;
  try {
    produced = mc::isolate_mtp_maintenance(corrupted, has_last_h, []() -> size_t {
      void* scratch = ::operator new(64u);  // a direct call: never elided
      ::operator delete(scratch);
      return 1u;
    });
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  w6r3_alloc::sustained() = false;
  W6R4_REQUIRE(threw && produced == 99u && !has_last_h && !corrupted);
  return true;
}

// ---- Major 3: device-verified teardown with a deferred-teardown queue -------------------------------------------------
struct FakeEngine {
  static int& dtors() {
    static int n = 0;
    return n;
  }
  static int& off_device_dtors() {
    static int n = 0;
    return n;
  }
  int device = 0;
  FakeEngine* next = nullptr;
  explicit FakeEngine(int d) : device(d) {}
  ~FakeEngine() {  // stands in for the graph / event / stream / buffer destructors
    ++dtors();
    if (Dev::cur() != device) ++off_device_dtors();
  }
};
using Queue = w6teardown::DeferredTeardown<FakeEngine, &FakeEngine::next>;

inline bool test_deferred_teardown() {
  Queue q;
  int reports = 0;
  auto report = [&reports](const char*) noexcept { ++reports; };
  auto teardown = [&](FakeEngine* e) noexcept {
    return w6teardown::delete_on_device<Dev>(e, e->device, true, "erallm_cuda_engine_destroy",
                                             report);
  };
  auto destroy = [&](FakeEngine* e) {  // mirrors `erallm_cuda_engine_destroy`
    q.drain(teardown);
    if (!teardown(e).deleted) q.retain(e);
  };
  FakeEngine::dtors() = 0;
  FakeEngine::off_device_dtors() = 0;
  Dev::fail_set_to() = 2;  // the engines' device cannot be selected
  Dev::cur() = 0;
  destroy(new FakeEngine(2));
  W6R4_REQUIRE(FakeEngine::dtors() == 0 && q.pending() == 1u && reports == 1 && Dev::cur() == 0);
  destroy(new FakeEngine(
      2));  // the drain retries the first (still blocked); the second is retained too
  W6R4_REQUIRE(FakeEngine::dtors() == 0 && q.pending() == 2u && reports == 3 && Dev::cur() == 0);
  Dev::fail_set_to() = -1;     // device 2 selectable again
  destroy(new FakeEngine(1));  // drains both on device 2, then tears the new one down on device 1
  W6R4_REQUIRE(FakeEngine::dtors() == 3 && FakeEngine::off_device_dtors() == 0 &&
               q.pending() == 0u);
  W6R4_REQUIRE(Dev::cur() == 0 && reports == 3 && q.drain(teardown).destroyed == 0u);
  // An engine without device resources (never CUDA-initialized) needs no device selection at all.
  Dev::fail_set_to() = 4;
  Dev::sets() = 0;
  W6R4_REQUIRE(
      w6teardown::delete_on_device<Dev>(new FakeEngine(4), 4, false, "destroy", report).deleted);
  W6R4_REQUIRE(FakeEngine::dtors() == 4 && Dev::sets() == 0);
  Dev::fail_set_to() = -1;
  return true;
}

// ---- Minor 1: the restore-failure flag is consumed before the null / zero-capacity early return --------------------
template <class Fmt>
inline bool c_err_sequence(Fmt&& fmt) {
  bool& flag = w6guard::tl_device_restore_failed();
  char buf[96];
  flag = true;
  fmt(nullptr, 0u, "first error");  // null buffer: the flag is consumed anyway
  W6R4_REQUIRE(!flag);
  flag = true;
  fmt(buf, 0u, "first error");  // zero capacity
  W6R4_REQUIRE(!flag);
  fmt(buf, sizeof(buf), "later error");
  W6R4_REQUIRE(std::strcmp(buf, "later error") == 0);  // no leaked suffix
  flag = true;
  fmt(buf, sizeof(buf), "e");
  W6R4_REQUIRE(std::strcmp(buf, "e; restoring the caller's CUDA device also failed") == 0 && !flag);
  char small[4];
  flag = true;
  fmt(small, sizeof(small), "abcdef");
  W6R4_REQUIRE(std::strcmp(small, "abc") == 0 && !flag);
  flag = true;
  fmt(buf, sizeof(buf), nullptr);
  W6R4_REQUIRE(buf[0] == '\0' && !flag);
  return true;
}

inline bool test_c_err_consumes_restore_flag() {
  W6R4_REQUIRE(
      c_err_sequence([](char* b, size_t c, const char* m) { w6guard::format_c_err(b, c, m); }));
#if defined(ERALLM_TEST_LINK_CABI)
  W6R4_REQUIRE(
      c_err_sequence([](char* b, size_t c, const char* m) { erallm::write_c_err(b, c, m); }));
#endif
  return true;
}

inline bool run_all_wave6_r4_tests() {
  return test_latch_held_through_device_restore() &&
         test_profiler_error_nonallocating_and_oom_escapes() && test_deferred_teardown() &&
         test_c_err_consumes_restore_flag();
}

#undef W6R4_REQUIRE

}  // namespace w6r4_test
