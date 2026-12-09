// Wave 6 Astra R2 0-GPU checks: checked restore guard (throwing explicit restore, final disarm, unwind-only
// destructor restore), atomic profiler step publication on an `elapsed_ms` failure, nested two-engine profiler
// binding through a host callback, explicit ERALLM_CUDA_MTP_GRAPH=1 init rejection and reset re-arm, and (link
// mode) the latched-engine returns of memory_stats / vocab_size / has_mtp / mtp_max_drafts.
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "wave6_guard.h"
#include "wave6_profile_core.h"
#include "test_wave6_r1_ref.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
// clang-format on

namespace w6r2_test {

#define W6R2_REQUIRE(cond)                                                   \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("      wave6 r2: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

inline bool test_checked_restore_guard() {
  bool corrupted = false;
  int restores = 0;
  // finish(): one checked restore, then disarmed (no redundant destructor restore).
  {
    auto g = w6guard::make_restore_on_exit(corrupted, [&] {
      ++restores;
      return true;
    });
    g.finish();
    W6R2_REQUIRE(!g.armed());
  }
  W6R2_REQUIRE(restores == 1 && !corrupted);
  // run_now() between phases stays armed; finish() closes it: exactly two restores.
  restores = 0;
  {
    auto g = w6guard::make_restore_on_exit(corrupted, [&] {
      ++restores;
      return true;
    });
    g.run_now();
    W6R2_REQUIRE(g.armed());
    g.finish();
  }
  W6R2_REQUIRE(restores == 2 && !corrupted);
  // An explicit restore returning false latches AND throws (never swallowed), without a destructor retry.
  restores = 0;
  bool threw = false;
  try {
    auto g = w6guard::make_restore_on_exit(corrupted, [&] {
      ++restores;
      return false;
    });
    g.finish();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  W6R2_REQUIRE(threw && corrupted && restores == 1);
  // An explicit restore that throws latches and propagates the original error.
  corrupted = false;
  threw = false;
  try {
    auto g = w6guard::make_restore_on_exit(corrupted,
                                           []() -> bool { throw std::logic_error("copy failed"); });
    g.run_now();
  } catch (const std::logic_error&) {
    threw = true;
  }
  W6R2_REQUIRE(threw && corrupted);
  // Unwind before any explicit restore: the destructor restores once, non-throwing.
  corrupted = false;
  restores = 0;
  try {
    auto g = w6guard::make_restore_on_exit(corrupted, [&] {
      ++restores;
      return true;
    });
    throw std::runtime_error("warmup failed");
  } catch (const std::runtime_error&) {
  }
  W6R2_REQUIRE(restores == 1 && !corrupted);
  return true;
}

// Fake backend whose `elapsed_ms` throws at interval `fail_at` (0 = never).
struct FlakyBackend : w6r1_test::FakeBackend {
  size_t fail_at = 0u;
  float elapsed_ms(size_t a, size_t b) {
    if (fail_at != 0u && b == fail_at) throw std::runtime_error("cudaEventElapsedTime failed");
    return w6r1_test::FakeBackend::elapsed_ms(a, b);
  }
};
struct FlakyProf : w6prof::StepProfiler<FlakyBackend> {
  FlakyBackend& be() { return backend(); }
};

inline bool test_profile_atomic_step() {
  FlakyProf p;
  p.step_begin("s", 0, 0u);
  p.mark("a", 0);
  p.step_end(0);
  W6R2_REQUIRE(p.phase_steps("s") == 1u && p.bucket_ms("s", "a") == 1.0);
  // Second step: the query of interval 2 ("b") throws after interval 1 ("a") succeeded.
  p.be().fail_at = 2u;
  p.step_begin("s", 0, 0u);
  p.mark("a", 0);
  p.mark("b", 0);
  bool threw = false;
  try {
    p.step_end(0);
  } catch (const w6prof::ProfilerError&) {
    threw = true;
  }
  W6R2_REQUIRE(threw && p.depth() == 0);
  // Nothing of the failed step is published: no step count, no partial "a", no "b".
  W6R2_REQUIRE(p.phase_steps("s") == 1u && p.bucket_ms("s", "a") == 1.0 &&
               p.bucket_ms("s", "b") == 0.0);
  W6R2_REQUIRE(p.bucket_ms("s", "untracked") == 1.0);
  // The profiler stays usable afterwards.
  p.be().fail_at = 0u;
  p.step_begin("s", 0, 0u);
  p.mark("b", 0);
  p.step_end(0);
  W6R2_REQUIRE(p.phase_steps("s") == 2u && p.bucket_ms("s", "b") == 1.0);
  return true;
}

// Engine A (profiling ON) runs a step; its host callback enters engine B (profiling OFF, then a distinct enabled
// profiler C). Every C ABI entry binds its own engine's profiler, including null, and restores on return.
inline bool test_nested_engine_binding() {
  using Prof = w6r1_test::FakeProf;
  using Bind = w6prof::ScopedBind<Prof>;
  using Scope = w6prof::StepScope<Prof>;
  auto w6m = [](const char* bucket) {
    if (Prof* a = w6prof::tl_active_slot<Prof>()) a->mark(bucket, 0);
  };
  Prof a, c;
  W6R2_REQUIRE(w6prof::tl_active_slot<Prof>() == nullptr);
  {
    Bind a_entry(&a);  // engine A public entry
    Scope sa(&a, "dec", 0, 0u);
    w6m("embed");
    {
      Bind b_entry(nullptr);  // host callback re-enters engine B, profiling OFF
      W6R2_REQUIRE(w6prof::tl_active_slot<Prof>() == nullptr);
      w6m("b_warmup");  // B's graph warmup: reaches no profiler
      Scope sb(nullptr, "b", 0, 0u);
      w6m("b_layer");
      sb.commit(0);
    }
    W6R2_REQUIRE(w6prof::tl_active_slot<Prof>() == &a);  // A's binding restored on return
    {
      Bind c_entry(&c);  // a distinct enabled engine records only into its own profiler
      Scope sc(&c, "c", 0, 0u);
      w6m("c_layer");
      sc.commit(0);
    }
    W6R2_REQUIRE(w6prof::tl_active_slot<Prof>() == &a);
    w6m("layers");
    sa.commit(0);
  }
  W6R2_REQUIRE(w6prof::tl_active_slot<Prof>() == nullptr);
  W6R2_REQUIRE(a.phase_steps("dec") == 1u && a.bucket_ms("dec", "embed") == 1.0 &&
               a.bucket_ms("dec", "layers") == 1.0);
  W6R2_REQUIRE(a.bucket_ms("dec", "b_warmup") == 0.0 && a.bucket_ms("dec", "b_layer") == 0.0);
  W6R2_REQUIRE(a.bucket_ms("dec", "c_layer") == 0.0 && a.phase_steps("b") == 0u &&
               a.phase_steps("c") == 0u);
  W6R2_REQUIRE(c.phase_steps("c") == 1u && c.bucket_ms("c", "c_layer") == 1.0 &&
               c.phase_steps("dec") == 0u);
  return true;
}

inline bool graph_request_throws(bool cuda_graphs, bool profiling, bool mtp_active) {
  try {
    erallm::mtpc::check_mtp_graph_request(true, cuda_graphs, profiling, mtp_active, 2u);
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find("ERALLM_CUDA_MTP_GRAPH=1") != std::string::npos;
  }
  return false;
}

inline bool test_mtp_graph_request_and_rearm() {
  namespace mc = erallm::mtpc;
  // Init: explicit MTP_GRAPH=1 is rejected whenever it could not be honored.
  W6R2_REQUIRE(graph_request_throws(false, false, true));  // ERALLM_CUDA_GRAPH=0
  W6R2_REQUIRE(
      graph_request_throws(false, true, true));  // ERALLM_CUDA_PROFILE=1 (forces graphs off)
  W6R2_REQUIRE(graph_request_throws(true, true, true));
  W6R2_REQUIRE(graph_request_throws(true, false, false));      // no MTP head / ERALLM_CUDA_MTP=0
  mc::check_mtp_graph_request(true, true, false, true, 2u);    // compatible: accepted
  mc::check_mtp_graph_request(false, false, true, false, 1u);  // not requested: nothing to reject
  // Runtime state: armed at init, dropped by a fault, re-armed by reset from the validated request.
  struct Eng {
    bool requested, mtp_active, graph_on = false, has_handle = false;
    void init() { graph_on = mc::mtp_graph_armed(requested, mtp_active); }
    void fault() {
      graph_on = false;
      has_handle = false;
    }
    void reset() {
      has_handle = false;
      graph_on = mc::mtp_graph_armed(requested, mtp_active);
    }
  };
  Eng e{true, true};
  e.init();
  W6R2_REQUIRE(e.graph_on);
  e.has_handle = true;
  e.fault();
  W6R2_REQUIRE(!e.graph_on);
  e.reset();
  W6R2_REQUIRE(e.graph_on && !e.has_handle);
  Eng off{false, true};
  off.init();
  off.reset();
  W6R2_REQUIRE(!off.graph_on);
  return true;
}

#if defined(ERALLM_TEST_LINK_CABI)
// Latched engine: every getter returns its documented failure value (no CUDA call is made).
inline bool test_latched_getters() {
  ErallmCudaEngine* eng =
      erallm::create_uninit_engine_for_0gpu_test(/*vocab_size=*/128, /*initial_pos=*/3);
  if (eng == nullptr) return false;
  char err[256] = {};
  ErallmCudaMemStats stats{};
  bool ok = erallm_cuda_vocab_size(eng) == 128 && erallm_cuda_has_mtp(eng) == 0 &&
            erallm_cuda_mtp_max_drafts(eng) == 2 &&
            erallm_cuda_memory_stats(eng, &stats, err, sizeof(err)) == 0;
  erallm::set_engine_corrupted_for_0gpu_test(eng, true);
  ok = ok && erallm_cuda_vocab_size(eng) == 0 && erallm_cuda_has_mtp(eng) == -1 &&
       erallm_cuda_mtp_max_drafts(eng) == 0;
  err[0] = '\0';
  ok = ok && erallm_cuda_memory_stats(eng, &stats, err, sizeof(err)) != 0 &&
       std::strstr(err, "corrupted") != nullptr;
  ok = ok && erallm_cuda_has_mtp(nullptr) == -1 && erallm_cuda_mtp_max_drafts(nullptr) == 0;
  erallm_cuda_engine_destroy(eng);
  return ok;
}
#else
inline bool test_latched_getters() {
  return true;
}
#endif

inline bool run_all_wave6_r2_tests() {
  return test_checked_restore_guard() && test_profile_atomic_step() &&
         test_nested_engine_binding() && test_mtp_graph_request_and_rearm() &&
         test_latched_getters();
}

#undef W6R2_REQUIRE

}  // namespace w6r2_test
