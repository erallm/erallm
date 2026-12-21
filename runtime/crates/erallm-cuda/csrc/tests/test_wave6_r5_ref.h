// Wave 6 Astra R5 0-GPU checks: a failed exit `get` is never masked by a successful repairing `set` (reset stays
// latched, public steps latch, the unwind path flags the failure); deferred teardown reports deletion and the
// caller-device restore separately (deleted + unlinked exactly once, the drain stops, create fails via `err_buf`
// instead of adopting the device a teardown left behind); create drains the deferred queue only after its whole
// 0-GPU bundle / env validation (0 device calls and an unchanged queue on a null bundle or an invalid env opt-in).
// The create / destroy sequences below mirror `erallm_cuda_engine_create_v3` + `init_from_bundle` and
// `erallm_cuda_engine_destroy`, using the real queue, `delete_on_device`, `drain_or_throw`, `ScopedDevice` and env
// parsers; the linked build (`ERALLM_TEST_LINK_CABI`) additionally checks the real create's drain count. The create
// mirror owns its engine through the real device-aware `w6teardown::UnwindDeleter` + `dispose_on_unwind` (R6).
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "wave6_entry.h"
#include "wave6_env.h"
#include "wave6_guard.h"
#include "wave6_preflight.h"
#include "wave6_teardown.h"
#include "test_wave6_r4_ref.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
// clang-format on

namespace w6r5_test {

#define W6R5_REQUIRE(cond)                                                   \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("      wave6 r5: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

constexpr int kGetErr = 202;  // fake `cudaGetDevice` failure code
constexpr int kSetErr = 101;  // fake `cudaSetDevice` failure code

// Fake device API with call counters, a failing `get` switch and a per-device failing `set`.
struct Dev5 {
  static int& cur() {
    static int c = 0;
    return c;
  }
  static int& gets() {
    static int n = 0;
    return n;
  }
  static int& sets() {
    static int n = 0;
    return n;
  }
  static int* sets_to() {
    static int n[8] = {};
    return n;
  }  // successful + failed sets per target device
  static bool& fail_get() {
    static bool f = false;
    return f;
  }
  static int& fail_gets() {
    static int n = 0;
    return n;
  }  // the next N `get` calls fail
  static int& fail_set_to() {
    static int f = -1;
    return f;
  }
  static int calls() { return gets() + sets(); }
  static void reset_counters() {
    gets() = 0;
    sets() = 0;
    for (int i = 0; i < 8; ++i) sets_to()[i] = 0;
  }
  static int get(int* d) {
    ++gets();
    if (fail_get()) return kGetErr;
    if (fail_gets() > 0) {
      --fail_gets();
      return kGetErr;
    }
    *d = cur();
    return 0;
  }
  static int set(int d) {
    ++sets();
    if (d >= 0 && d < 8) ++sets_to()[d];
    if (d == fail_set_to()) return kSetErr;
    cur() = d;
    return 0;
  }
  static const char* err_str(int e) { return e == kGetErr ? "fake get error" : "fake set error"; }
};
using Prof = w6r3_test::Prof;

// ---- Major 1: a failed exit query fails the exit even when the repairing set succeeds ---------------------------
inline bool test_exit_get_failure_not_masked() {
  Dev5::fail_get() = false;
  Dev5::fail_set_to() = -1;
  bool corrupted = false;
  bool threw = false;
  Dev5::cur() = 5;  // caller thread's device; engine device 3
  try {
    w6entry::run_reset<Dev5, Prof>(corrupted, 3, nullptr, "reset", [] { Dev5::fail_get() = true; });
  } catch (const std::runtime_error& e) {
    threw = std::strstr(e.what(), "fake get error") != nullptr;
  }
  Dev5::fail_get() = false;
  W6R5_REQUIRE(threw && corrupted &&
               Dev5::cur() == 5);  // repaired, but reset failed and stays latched
  W6R5_REQUIRE(w6prof::tl_active_slot<Prof>() == nullptr);
  threw = false;
  try {  // a successful reset clears the latch again (control)
    w6entry::run_reset<Dev5, Prof>(corrupted, 3, nullptr, "reset", [] {});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  W6R5_REQUIRE(!threw && !corrupted && Dev5::cur() == 5);
  try {  // a public step whose exit query fails latches the engine
    w6entry::run_latched<Dev5, Prof>(corrupted, 3, nullptr, "step",
                                     [](w6guard::CorruptOnUnwind& latch) {
                                       latch.arm();
                                       Dev5::fail_get() = true;
                                     });
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Dev5::fail_get() = false;
  W6R5_REQUIRE(threw && corrupted && Dev5::cur() == 5);
  {  // finish_status(): the get error wins over the successful repair; a clean exit returns 0
    w6guard::ScopedDevice<Dev5> s;
    s.enter(3, "probe");
    Dev5::fail_get() = true;
    const int st = s.finish_status();
    Dev5::fail_get() = false;
    W6R5_REQUIRE(st == kGetErr && Dev5::cur() == 5 && !s.entered());
    w6guard::ScopedDevice<Dev5> ok;
    ok.enter(3, "probe");
    W6R5_REQUIRE(ok.finish_status() == 0 && Dev5::cur() == 5);
  }
  w6guard::tl_device_restore_failed() = false;
  threw = false;
  try {  // unwind: the destructor repairs AND flags the failed query
    w6guard::ScopedDevice<Dev5> s;
    s.enter(3, "unwind");
    Dev5::fail_get() = true;
    throw std::runtime_error("body failed");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Dev5::fail_get() = false;
  W6R5_REQUIRE(threw && w6guard::tl_device_restore_failed() && Dev5::cur() == 5);
  w6guard::tl_device_restore_failed() = false;
  return true;
}

struct Eng5 {
  static int* dtors_by_id() {
    static int n[8] = {};
    return n;
  }
  static int& dtors() {
    static int n = 0;
    return n;
  }
  static int& off_device_dtors() {
    static int n = 0;
    return n;
  }
  static int& fail_set_to_on_dtor() {
    static int d = -1;
    return d;
  }  // >= 0: the destructor arms `Dev5::fail_set_to`
  int id = 0;
  int device = 0;
  bool initialized =
      true;  // `cuda_initialized`: device resources exist only after the create selected `device`
  Eng5* next = nullptr;
  Eng5(int i, int d, bool init = true) : id(i), device(d), initialized(init) {}
  ~Eng5() {
    ++dtors();
    ++dtors_by_id()[id];
    if (initialized && Dev5::cur() != device) ++off_device_dtors();
    if (fail_set_to_on_dtor() >= 0) {
      Dev5::fail_set_to() = fail_set_to_on_dtor();
      fail_set_to_on_dtor() = -1;
    }
  }
};
using Queue5 = w6teardown::DeferredTeardown<Eng5, &Eng5::next>;

inline int& reports() {
  static int n = 0;
  return n;
}
inline void report(const char*) noexcept {
  ++reports();
}
inline w6teardown::DrainStep teardown5(Eng5* e) noexcept {
  return w6teardown::delete_on_device<Dev5>(e, e->device, e->initialized,
                                            "erallm_cuda_engine_destroy", report);
}

// `erallm::dispose_engine_on_unwind` / `EngineUnwindDeleter` mirror: the create's queue is the deferred queue.
inline Queue5*& owner_queue() {
  static Queue5* q = nullptr;
  return q;
}
inline void dispose5(Eng5* e) noexcept {
  w6teardown::dispose_on_unwind(e, *owner_queue(), teardown5, report);
}
using Owner5 = std::unique_ptr<Eng5, w6teardown::UnwindDeleter<Eng5, &dispose5>>;

// Mirrors `erallm_cuda_engine_create_v3` (null view rejected first, then the engine allocated under the
// device-aware owner) + `init_from_bundle` (host-only preflight, then `drain_deferred_engines_for_create`, then the
// first device selection, `init(engine)` uploads, checked caller-device restore, release to the caller).
template <class Validate, class Init>
Eng5* create5_with(Queue5& q, const void* view, int dev, Validate&& validate, Init&& init,
                   char* err, size_t cap) {
  err[0] = '\0';
  if (view == nullptr) {
    w6guard::format_c_err(err, cap, "erallm_cuda_engine_create_v3: view is null");
    return nullptr;
  }
  owner_queue() = &q;
  try {
    w6guard::ScopedDevice<Dev5> scope;
    Owner5 eng(new Eng5(7, dev, false));
    validate();
    w6teardown::drain_or_throw<Dev5>(q, teardown5, "erallm_cuda_engine_create_v3");
    scope.enter(dev, "cudaSetDevice(engine_create)");
    eng->initialized = true;
    init(*eng);
    scope.finish();
    return eng.release();
  } catch (const std::exception& ex) {
    w6guard::format_c_err(err, cap, ex.what());
    return nullptr;
  }
}
template <class Validate>
Eng5* create5(Queue5& q, const void* view, int dev, Validate&& validate, char* err, size_t cap) {
  return create5_with(q, view, dev, validate, [](Eng5&) {}, err, cap);
}

// Mirrors `erallm_cuda_engine_destroy`: a stopped drain is diagnosed, then `e` is torn down on its own device.
inline int& destroy_diags() {
  static int n = 0;
  return n;
}
inline void destroy5(Queue5& q, Eng5* e) {
  if (q.drain(teardown5).restore_err != 0) ++destroy_diags();
  if (e != nullptr && !teardown5(e).deleted) q.retain(e);
}

// The strict env parsing `init_from_bundle` performs before any device call (the real `w6pre::read_init_env`).
inline void validate_env5() {
  (void)w6pre::read_init_env();
}

inline void reset_engines() {
  Eng5::dtors() = 0;
  Eng5::off_device_dtors() = 0;
  for (int i = 0; i < 8; ++i) Eng5::dtors_by_id()[i] = 0;
}

// ---- Major 2: a failed post-delete restore stops the drain and fails the create (never success on device 2) -----
inline bool test_drain_restore_failure_fails_create() {
  static const int kView = 1;
  Queue5 q;
  char err[256];
  reset_engines();
  Dev5::fail_get() = false;
  Dev5::fail_set_to() = -1;
  Dev5::cur() = 0;  // caller on device 0
  q.retain(new Eng5(1, 3));
  q.retain(new Eng5(2, 2));  // head: drained first
  reports() = 0;
  Dev5::reset_counters();
  Dev5::fail_set_to() = 0;  // after deleting engine 2 on device 2, restoring device 0 fails
  Eng5* made = create5(q, &kView, 1, validate_env5, err, sizeof(err));
  W6R5_REQUIRE(made == nullptr && std::strstr(err, "could not verify / restore") != nullptr);
  W6R5_REQUIRE(std::strstr(err, "fake set error") != nullptr);
  W6R5_REQUIRE(Eng5::dtors_by_id()[2] == 1 && Eng5::dtors_by_id()[7] == 1 &&
               Eng5::dtors() == 2);  // 7: uninit
  W6R5_REQUIRE(Eng5::off_device_dtors() == 0);
  W6R5_REQUIRE(q.pending() == 1u && Dev5::sets_to()[3] == 0);  // drain stopped before engine 1
  W6R5_REQUIRE(Dev5::sets_to()[1] == 0 && Dev5::cur() == 2 &&
               reports() == 1);  // create never entered
  Dev5::fail_set_to() = -1;
  Dev5::cur() = 0;
  made = create5(q, &kView, 1, validate_env5, err,
                 sizeof(err));  // queue drains engine 1 once, create succeeds
  W6R5_REQUIRE(made != nullptr && made->device == 1 && Dev5::cur() == 0 && err[0] == '\0');
  W6R5_REQUIRE(Eng5::dtors_by_id()[1] == 1 && Eng5::dtors_by_id()[2] == 1 && q.pending() == 0u);
  destroy5(q, made);
  W6R5_REQUIRE(Eng5::dtors_by_id()[7] == 2 && Dev5::cur() == 0);
  // Destroy: the stopped drain is diagnosed (once), the destroyed engine is still torn down on its own device.
  q.retain(new Eng5(3, 4));
  q.retain(new Eng5(4, 2));
  destroy_diags() = 0;
  Dev5::fail_set_to() = 0;
  destroy5(q, new Eng5(5, 6));
  Dev5::fail_set_to() = -1;
  W6R5_REQUIRE(destroy_diags() == 1 && Eng5::dtors_by_id()[4] == 1 && Eng5::dtors_by_id()[3] == 0);
  W6R5_REQUIRE(Eng5::dtors_by_id()[5] == 1 && q.pending() == 1u && Eng5::off_device_dtors() == 0);
  Dev5::cur() = 0;
  W6R5_REQUIRE(q.drain(teardown5).destroyed == 1u && Eng5::dtors_by_id()[3] == 1 &&
               q.pending() == 0u);
  W6R5_REQUIRE(Eng5::dtors() == 7 && Dev5::cur() == 0);
  w6guard::tl_device_restore_failed() = false;
  return true;
}

// ---- Major 3: null bundle / invalid env opt-in: 0 device calls, deferred queue untouched -------------------------
inline bool test_create_validates_before_drain() {
  static const int kView = 1;
  Queue5 q;
  char err[256];
  reset_engines();
  Dev5::fail_get() = false;
  Dev5::fail_set_to() = -1;
  Dev5::cur() = 0;
  q.retain(new Eng5(1, 2));  // selectable: a drain WOULD tear it down
  Dev5::reset_counters();
  W6R5_REQUIRE(create5(q, nullptr, 1, validate_env5, err, sizeof(err)) == nullptr);
  W6R5_REQUIRE(std::strstr(err, "view is null") != nullptr && Dev5::calls() == 0 &&
               q.pending() == 1u);
  const char* bad[][2] = {{"ERALLM_CUDA_PROFILE", "2"},
                          {"ERALLM_CUDA_TRELLIS_PREFILL_V2", "3"},
                          {"ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T", "2"},
                          {"ERALLM_CUDA_SMALLM_V2", "1"}};
  for (const auto& kv : bad) {
    W6R5_REQUIRE(setenv(kv[0], kv[1], 1) == 0);
    const Eng5* made = create5(q, &kView, 1, validate_env5, err, sizeof(err));
    W6R5_REQUIRE(unsetenv(kv[0]) == 0);
    W6R5_REQUIRE(made == nullptr && std::strstr(err, kv[0]) != nullptr);
    W6R5_REQUIRE(Dev5::calls() == 0 && q.pending() == 1u && Eng5::dtors_by_id()[1] == 0);
  }
  Eng5* made = create5(q, &kView, 1, validate_env5, err, sizeof(err));  // valid: drain, then create
  W6R5_REQUIRE(made != nullptr && Dev5::calls() > 0 && q.pending() == 0u &&
               Eng5::dtors_by_id()[1] == 1);
  destroy5(q, made);
  W6R5_REQUIRE(Dev5::cur() == 0 && Eng5::off_device_dtors() == 0);
  return true;
}

// Linked: the real create drains the deferred queue only after its whole 0-GPU validation.
template <class MakeView, class CreateFn, class DestroyFn>
inline bool run_linked_create_order(MakeView mk_view, CreateFn p_create, DestroyFn p_destroy) {
#if defined(ERALLM_TEST_LINK_CABI)
  char err[256] = {};
  const uint64_t d0 = erallm::deferred_drains_for_0gpu_test();
  W6R5_REQUIRE(p_create(nullptr, err, sizeof(err)) == nullptr &&
               erallm::deferred_drains_for_0gpu_test() == d0);
  const char* bad[][2] = {
      {"ERALLM_CUDA_PROFILE", "2"}, {"ERALLM_CUDA_SMALLM_V2", "1"}, {"ERALLM_CUDA_MTP", "x"}};
  for (const auto& kv : bad) {
    W6R5_REQUIRE(setenv(kv[0], kv[1], 1) == 0);
    const auto v = mk_view(4096);
    err[0] = '\0';
    auto* eng = p_create(&v, err, sizeof(err));
    W6R5_REQUIRE(unsetenv(kv[0]) == 0);
    if (eng != nullptr) p_destroy(eng);
    W6R5_REQUIRE(eng == nullptr && std::strstr(err, kv[0]) != nullptr);
    W6R5_REQUIRE(erallm::deferred_drains_for_0gpu_test() == d0);
  }
  p_destroy(nullptr);  // control: destroy drains
  W6R5_REQUIRE(erallm::deferred_drains_for_0gpu_test() == d0 + 1u);
#else
  (void)mk_view;
  (void)p_create;
  (void)p_destroy;
#endif
  return true;
}

inline bool run_all_wave6_r5_tests() {
  return test_exit_get_failure_not_masked() && test_drain_restore_failure_fails_create() &&
         test_create_validates_before_drain();
}

#undef W6R5_REQUIRE

}  // namespace w6r5_test
