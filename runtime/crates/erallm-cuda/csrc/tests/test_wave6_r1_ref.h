// Wave 6 Astra R1 0-GPU checks: verify MoE 16 routed + 1 shared = 17 slot contract, per-engine strict MTP env
// (re-read at every init, never cached), explicit MTP_GRAPH=1 capture failure propagation, profiler trailing mark /
// unwind cancel / thread-local binding (fake event backend), and the engine-state scope guards.
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "verify_moe_contract.h"
#include "wave6_guard.h"
#include "wave6_profile_core.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
// clang-format on

namespace w6r1_test {

#define W6R1_REQUIRE(cond)                                                   \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("      wave6 r1: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

inline bool test_moe_17_slots() {
  using vx::vx_moe_args_ok;
  W6R1_REQUIRE(vx::VX_MAX_ROUTED_TOPK == 16u && vx::VX_MAX_TOPK_TOTAL == 17u);
  // Qwen-like dims: D = 2048, I = 512, 256 routed + shared = 257 experts, M = 6 rows.
  const uint32_t D = 2048u, I = 512u, ne = 257u, M = 6u;
  W6R1_REQUIRE(vx_moe_args_ok(M, 6u, D, I, ne, 17u, 1u, 1u, std::min(ne, M * 17u)));
  W6R1_REQUIRE(vx_moe_args_ok(1u, 6u, D, I, ne, 17u, 1u, 1u, 17u));
  W6R1_REQUIRE(!vx_moe_args_ok(M, 6u, D, I, ne, 18u, 1u, 1u, ne));  // 17 routed + shared: rejected
  W6R1_REQUIRE(!vx_moe_args_ok(M, 6u, D, I, ne, 17u, 1u, 1u, M * 17u - 1u));  // max_u below M * 17
  W6R1_REQUIRE(!vx_moe_args_ok(7u, 6u, D, I, ne, 17u, 1u, 1u, ne));
  W6R1_REQUIRE(!vx_moe_args_ok(M, 6u, D, I, ne, 0u, 1u, 1u, ne));
  return true;
}

inline void set_env(const char* k, const char* v) {
  if (v == nullptr)
    unsetenv(k);
  else
    setenv(k, v, 1);
}

inline bool mtp_env_throws() {
  try {
    (void)erallm::mtpc::read_mtp_env();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

inline bool test_mtp_env_per_engine() {
  namespace mc = erallm::mtpc;
  const char* kD = "ERALLM_CUDA_MTP_MAX_DRAFTS";
  const char* kG = "ERALLM_CUDA_MTP_GRAPH";
  const std::string old_d = std::getenv(kD) ? std::getenv(kD) : "";
  const std::string old_g = std::getenv(kG) ? std::getenv(kG) : "";
  const bool had_d = std::getenv(kD) != nullptr, had_g = std::getenv(kG) != nullptr;
  bool ok = true;
  set_env(kD, nullptr);
  set_env(kG, nullptr);
  mc::MtpEnvConfig c = mc::read_mtp_env();  // engine 1: defaults
  ok = ok && c.max_drafts == 2u && !c.graph;
  set_env(kD, "4");
  set_env(kG, "1");
  c = mc::read_mtp_env();  // engine 2 sees the new values (no process-wide cache)
  ok = ok && c.max_drafts == 4u && c.graph;
  set_env(kD, "5");
  ok = ok && mtp_env_throws();  // engine 3: invalid cap rejected even after earlier valid inits
  set_env(kD, "1");
  set_env(kG, "true");
  ok = ok && mtp_env_throws();  // invalid graph flag rejected
  set_env(kG, "0");
  c = mc::read_mtp_env();
  ok = ok && c.max_drafts == 1u && !c.graph;
  for (const char* b : {"0", " 2", "2 ", "12", "x"}) {
    bool threw = false;
    try {
      (void)mc::resolve_mtp_env_strict(b, nullptr);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    ok = ok && threw;
  }
  set_env(kD, had_d ? old_d.c_str() : nullptr);
  set_env(kG, had_g ? old_g.c_str() : nullptr);
  W6R1_REQUIRE(ok);

  // Explicit MTP_GRAPH=1 capture failure always escapes the commit-time maintenance isolation.
  bool has_last_h = true, threw = false;
  const bool corrupted = false;
  try {
    (void)mc::isolate_mtp_maintenance(
        corrupted, has_last_h, []() -> size_t { throw mc::MtpGraphOptInError("capture failed"); });
  } catch (const mc::MtpGraphOptInError&) {
    threw = true;
  }
  W6R1_REQUIRE(threw && !has_last_h);
  return true;
}

// Fake event backend: stream 99 is "capturing"; every recorded event is 1 ms after the previous one.
struct FakeBackend {
  using Stream = int;
  std::vector<double> t;
  double now = 0.0;
  bool fail_record = false;
  bool capturing(Stream s) { return s == 99; }
  void spin(Stream, uint32_t) {}
  void record(size_t i, Stream) {
    if (fail_record) throw std::runtime_error("record failed");
    if (t.size() <= i) t.resize(i + 1u);
    t[i] = (now += 1.0);
  }
  void sync(size_t) {}
  float elapsed_ms(size_t a, size_t b) { return static_cast<float>(t[b] - t[a]); }
};
struct FakeProf : w6prof::StepProfiler<FakeBackend> {
  FakeBackend& be() { return backend(); }
};

inline bool test_profile_core() {
  using Scope = w6prof::StepScope<FakeProf>;
  FakeProf p;
  // Trailing work after the last mark is charged to "untracked" (recorded while the step is still active).
  p.step_begin("s", 0, 0u);
  p.mark("a", 0);
  p.step_begin("inner", 0, 0u);  // nested: folds into the outer step
  p.step_end(0);
  W6R1_REQUIRE(p.depth() == 1);
  p.step_end(0);
  W6R1_REQUIRE(p.depth() == 0 && p.phase_steps("s") == 1u && p.phase_steps("inner") == 0u);
  W6R1_REQUIRE(p.bucket_ms("s", "a") == 1.0 && p.bucket_ms("s", "untracked") == 1.0);

  // Unwind of an incomplete step cancels it: depth restored, no events leak into the next step.
  try {
    Scope sc(&p, "v", 0, 0u);
    p.mark("emb", 0);
    throw std::runtime_error("embed callback failed");
  } catch (const std::runtime_error&) {
  }
  W6R1_REQUIRE(p.depth() == 0 && p.phase_steps("v") == 0u &&
               w6prof::tl_active_slot<FakeProf>() == nullptr);
  {
    Scope sc(&p, "v", 0, 0u);
    W6R1_REQUIRE(w6prof::tl_active_slot<FakeProf>() == &p);
    p.mark("emb", 0);
    sc.commit(0);
  }
  W6R1_REQUIRE(p.depth() == 0 && p.phase_steps("v") == 1u && p.bucket_ms("v", "emb") == 1.0);
  // A capturing stream opens no step, so the scope neither ends nor cancels one.
  {
    Scope sc(&p, "cap", 99, 0u);
    W6R1_REQUIRE(p.depth() == 0);
  }
  W6R1_REQUIRE(p.depth() == 0 && p.phase_steps("cap") == 0u);
  // A failed event record during step_begin leaves depth 0.
  p.be().fail_record = true;
  bool threw = false;
  try {
    p.step_begin("f", 0, 0u);
  } catch (const w6prof::ProfilerError&) {
    threw = true;
  }
  p.be().fail_record = false;
  W6R1_REQUIRE(threw && p.depth() == 0);

  // Thread-local binding: another thread never sees (or records into) this thread's profiler.
  FakeProf q;
  bool other_ok = false;
  {
    w6prof::ScopedBind<FakeProf> bind(&p);
    std::thread th([&] {
      const bool clean = w6prof::tl_active_slot<FakeProf>() == nullptr;
      Scope sc(&q, "t", 0, 0u);
      if (FakeProf* a = w6prof::tl_active_slot<FakeProf>()) a->mark("work", 0);
      sc.commit(0);
      other_ok = clean && w6prof::tl_active_slot<FakeProf>() == &q;
    });
    th.join();
    W6R1_REQUIRE(w6prof::tl_active_slot<FakeProf>() == &p);
  }
  W6R1_REQUIRE(other_ok && w6prof::tl_active_slot<FakeProf>() == nullptr);
  W6R1_REQUIRE(q.phase_steps("t") == 1u && q.bucket_ms("t", "work") == 1.0 &&
               p.phase_steps("t") == 0u);
  return true;
}

inline bool test_state_guards() {
  // Failure after the main recurrent state started advancing latches corruption (exception and early return).
  bool corrupted = false;
  try {
    w6guard::CorruptOnUnwind latch(corrupted);
    latch.arm();
    throw std::runtime_error("deferred append failed");
  } catch (const std::runtime_error&) {
  }
  W6R1_REQUIRE(corrupted);
  corrupted = false;
  {
    w6guard::CorruptOnUnwind latch(corrupted);
    latch.arm();
    latch.disarm();
  }
  W6R1_REQUIRE(!corrupted);
  try {
    w6guard::CorruptOnUnwind latch(corrupted);
    throw std::runtime_error("host callback failed before any mutation");
  } catch (const std::runtime_error&) {
  }
  W6R1_REQUIRE(!corrupted);

  // Restore runs on every exit; a failed restore latches and never escapes the destructor.
  int restores = 0;
  try {
    auto g = w6guard::make_restore_on_exit(corrupted, [&] {
      ++restores;
      return true;
    });
    throw std::runtime_error("audit CUDA error");
  } catch (const std::runtime_error&) {
  }
  W6R1_REQUIRE(restores == 1 && !corrupted);
  {
    auto g = w6guard::make_restore_on_exit(corrupted, [&] {
      ++restores;
      return true;
    });
    g.run_now();
  }
  W6R1_REQUIRE(restores == 3 && !corrupted);
  {
    auto g = w6guard::make_restore_on_exit(
        corrupted, []() -> bool { throw std::runtime_error("restore failed"); });
  }
  W6R1_REQUIRE(corrupted);
  corrupted = false;
  {
    auto g = w6guard::make_restore_on_exit(corrupted, [] { return false; });
  }
  W6R1_REQUIRE(corrupted);
  return true;
}

inline bool run_all_wave6_r1_tests() {
  return test_moe_17_slots() && test_mtp_env_per_engine() && test_profile_core() &&
         test_state_guards();
}

#undef W6R1_REQUIRE

}  // namespace w6r1_test
