// Wave 6 Astra R3 0-GPU checks: latch-before-callback ordering of public steps and of the MTP commit, profiler
// failures escaping the commit-time MTP isolation, nested A -> B -> A device + profiler scopes (success, exception,
// failed set, failed restore), MTP_GRAPH=1 + MAX_DRAFTS=1 init rejection, per-engine kernel env in both engine
// orders, the strong guarantee of profiler step accumulation under allocation / query failures, and (link mode,
// CUDA_VISIBLE_DEVICES="") reset latching before its first device call.
// This header REPLACES the global `operator new` / `operator delete` (malloc-based, with a one-shot failure
// countdown, a sustained-failure switch and an attempt counter); include it in exactly one translation unit.
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "wave2_failfast.h"
#include "wave6_entry.h"
#include "wave6_env.h"
#include "wave6_guard.h"
#include "wave6_preflight.h"
#include "wave6_profile_core.h"
#include "test_wave6_r1_ref.h"
#include "test_wave6_r2_ref.h"

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
// clang-format on

namespace w6r3_alloc {
inline int&
countdown() {  // 0 = off; n > 0: the n-th allocation from now throws std::bad_alloc once
  static int c = 0;
  return c;
}
inline bool&
sustained() {  // true: EVERY allocation throws std::bad_alloc until cleared (sustained OOM)
  static bool s = false;
  return s;
}
inline std::atomic<unsigned long>&
attempts() {  // every `operator new` call, failed or not (diffed around a region)
  static std::atomic<unsigned long> n{0u};
  return n;
}
// Out-of-line raw storage: keeps malloc / free behind non-inlined calls so GCC's -Wmismatched-new-delete does not
// pair the inlined replacement `operator delete` body with the builtin `operator new` semantics.
[[gnu::noinline]] inline void* raw_alloc(std::size_t n) {
  return std::malloc(n == 0u ? 1u : n);
}
[[gnu::noinline]] inline void raw_free(void* p) noexcept {
  std::free(p);
}
}  // namespace w6r3_alloc

void* operator new(std::size_t n) {
  int& c = w6r3_alloc::countdown();
  ++w6r3_alloc::attempts();
  if (w6r3_alloc::sustained() || (c > 0 && --c == 0)) throw std::bad_alloc();
  if (void* p = w6r3_alloc::raw_alloc(n)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept {
  w6r3_alloc::raw_free(p);
}
void operator delete(void* p, std::size_t) noexcept {
  w6r3_alloc::raw_free(p);
}

namespace w6r3_test {

#define W6R3_REQUIRE(cond)                                                   \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("      wave6 r3: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

using Prof = w6r1_test::FakeProf;

// ---- M1 / M2 / M3: public step ordering model (decode_one / prefill_all + run_public_step) -------------------------
// validate (no mutation) -> arm -> flush / stateful callbacks / writes -> completion wait -> readback -> disarm.
inline bool test_public_step_latch_order() {
  bool corrupted = false;
  int callbacks = 0;
  auto step = [&](bool bad_input, bool callback_fails, bool append_fault) {
    w6guard::CorruptOnUnwind latch(corrupted);
    if (bad_input)
      throw std::out_of_range("token_id out of vocab range");  // whole-input validation first
    latch.arm();                                               // before flush / PLE / embed
    ++callbacks;                                               // stateful PLE hasher advanced
    if (callback_fails) throw std::runtime_error("host ple_step_batch_bf16 callback failed");
    if (append_fault) throw std::runtime_error("cudaEventSynchronize(tok_ready): illegal address");
    latch.disarm();  // only after the readback waited for the MTP append + mtp_last_h event
  };
  auto run = [&](bool a, bool b, bool c) {
    try {
      step(a, b, c);
    } catch (const std::exception&) {
      return false;
    }
    return true;
  };
  W6R3_REQUIRE(!run(true, false, false) && !corrupted &&
               callbacks == 0);  // rejected input: intact, no callback
  W6R3_REQUIRE(!run(false, true, false) && corrupted &&
               callbacks == 1);  // callback failure after arm: latched
  corrupted = false;
  W6R3_REQUIRE(!run(false, false, true) && corrupted);  // async append fault: same call latches
  corrupted = false;
  W6R3_REQUIRE(run(false, false, false) && !corrupted);
  // reset(): latched first; a failure at the first device / sync / profiler call leaves it latched, only the final
  // successful synchronization clears it.
  auto reset = [&](bool first_call_fails) {
    corrupted = true;
    if (first_call_fails) throw std::runtime_error("cudaGetDevice failed");
    corrupted = false;
  };
  try {
    reset(true);
  } catch (const std::exception&) {
  }
  W6R3_REQUIRE(corrupted);
  reset(false);
  W6R3_REQUIRE(!corrupted);
  return true;
}

// ---- M4 / M5: commit_spec_and_draft ordering and profiler failure propagation ---------------------------------------
struct OneShotBackend : w6r1_test::FakeBackend {
  int fail_in = 0;  // the fail_in-th record from now throws once
  void record(size_t i, Stream s) {
    if (fail_in > 0 && --fail_in == 0) throw std::runtime_error("cudaEventRecord failed");
    w6r1_test::FakeBackend::record(i, s);
  }
};
struct OneShotProf : w6prof::StepProfiler<OneShotBackend> {
  OneShotBackend& be() { return backend(); }
};

inline bool test_commit_profiler_failure_propagates() {
  namespace mc = erallm::mtpc;
  OneShotProf p;
  bool corrupted = false, has_last_h = true, published = false;
  int pos = 10;
  auto commit = [&](int start_fail, int gap_fail) {
    p.be().fail_in = start_fail;
    w6prof::StepScope<OneShotProf> step(&p, "mtp_draft", 0,
                                        0u);  // profiler startup BEFORE the latch
    w6guard::CorruptOnUnwind latch(corrupted);
    latch.arm();  // before the persistent mtp_last_h write
    pos += 2;     // mtp_last_h written, pos / verify_pending committed
    p.be().fail_in = gap_fail;
    const size_t produced = mc::isolate_mtp_maintenance(corrupted, has_last_h, [&]() -> size_t {
      p.gap(0, 0u);  // one-shot event-record failure inside the maintenance body
      return 2u;
    });
    step.commit(0);
    published = (produced == 2u);  // committed-token counters only after the commit succeeded
    latch.disarm();
  };
  bool threw_prof = false;
  try {
    commit(1, 0);
  } catch (const w6prof::ProfilerError&) {
    threw_prof = true;
  }
  W6R3_REQUIRE(threw_prof && !corrupted && pos == 10 && !published &&
               p.depth() == 0);  // startup: intact
  threw_prof = false;
  try {
    commit(0, 1);
  } catch (const w6prof::ProfilerError&) {
    threw_prof = true;
  }
  // Never a silent zero-draft success: the error escapes isolation, the commit latch fires, nothing is published.
  W6R3_REQUIRE(threw_prof && corrupted && !has_last_h && pos == 12 && !published && p.depth() == 0);
  W6R3_REQUIRE(p.phase_steps("mtp_draft") == 0u);
  // A non-profiler maintenance failure on an intact engine is still isolated (0 drafts, MTP hidden dropped).
  bool keep = true, intact = false;
  W6R3_REQUIRE(mc::isolate_mtp_maintenance(
                   intact, keep, []() -> size_t { throw std::runtime_error("mtp"); }) == 0u);
  W6R3_REQUIRE(!keep);
  // Core profiler failures of every kind surface as ProfilerError (incl. a backend std::runtime_error).
  p.be().fail_in = 0;
  p.step_begin("s", 0, 0u);
  p.be().fail_in = 1;
  bool typed = false;
  try {
    p.mark("x", 0);
  } catch (const w6prof::ProfilerError&) {
    typed = true;
  }
  p.cancel_step();
  W6R3_REQUIRE(typed && p.depth() == 0);
  return true;
}

// ---- M6: nested A -> B -> A device + profiler scopes ------------------------------------------------------------------
struct FakeDev {
  static int& cur() {
    static int c = 0;
    return c;
  }
  static int& fail_set_to() {
    static int f = -1;
    return f;
  }
  static int& sets() {
    static int n = 0;
    return n;
  }
  static int get(int* d) {
    *d = cur();
    return 0;
  }
  static int set(int d) {
    ++sets();
    if (d == fail_set_to()) return 101;
    cur() = d;
    return 0;
  }
  static const char* err_str(int) { return "fake device error"; }
};
using Entry = w6entry::EntryScope<FakeDev, Prof>;

inline Prof* bound() {
  return w6prof::tl_active_slot<Prof>();
}

// Restore failures are never silent (`finish()` throws, the unwind path flags `tl_device_restore_failed`), and an
// outer A scope whose own entry selected nothing (device A already current) still verifies and restores A itself
// after an inner A -> B scope failed to hand A back. No manual fake-device repair: every device change is a scope's.
inline bool nested_restore_failures_repaired_by_outer(Prof& a, Prof& b) {
  const int host = FakeDev::cur();
  Entry h(0, nullptr, "host");  // makes device A (0) current before every outer A entry below
  auto inner_b_fails_restore = [&] {
    FakeDev::fail_set_to() = 0;
    bool threw = false;
    try {
      Entry eb(1, &b, "B");
      throw std::runtime_error("B step failed");
    } catch (const std::runtime_error&) {
      threw = true;
    }
    const bool flagged = w6guard::tl_device_restore_failed();
    w6guard::tl_device_restore_failed() = false;
    return threw && flagged && FakeDev::cur() == 1 && bound() == &a;  // B could not hand A back
  };
  {  // checked path: the outer finish() restores A
    FakeDev::sets() = 0;
    Entry ea(0, &a, "A");
    W6R3_REQUIRE(FakeDev::sets() == 0 && inner_b_fails_restore());
    FakeDev::fail_set_to() = -1;
    ea.finish();
    W6R3_REQUIRE(FakeDev::cur() == 0 && bound() == &a);
  }
  W6R3_REQUIRE(FakeDev::cur() == 0 && bound() == nullptr);
  bool ok = false;
  try {  // unwind path: the outer destructor restores A
    Entry ea(0, &a, "A");
    ok = inner_b_fails_restore();
    FakeDev::fail_set_to() = -1;
    throw std::runtime_error("A step failed");
  } catch (const std::runtime_error&) {
  }
  W6R3_REQUIRE(ok && FakeDev::cur() == 0 && !w6guard::tl_device_restore_failed() &&
               bound() == nullptr);
  {  // the outer restore itself fails: surfaced by finish(), and the destructor does not retry silently
    Entry ea(0, &a, "A");
    W6R3_REQUIRE(inner_b_fails_restore());
    bool threw = false;
    try {
      ea.finish();
    } catch (const std::runtime_error&) {
      threw = true;
    }
    FakeDev::fail_set_to() = -1;
    W6R3_REQUIRE(threw && FakeDev::cur() == 1);
  }
  W6R3_REQUIRE(FakeDev::cur() == 1);
  h.finish();  // the host scope verifies and restores the host's device
  W6R3_REQUIRE(FakeDev::cur() == host);
  return true;
}

inline bool test_nested_device_and_profiler_scopes() {
  Prof a, b;
  FakeDev::cur() = 7;  // the host thread's own current device
  FakeDev::sets() = 0;
  {  // success path
    Entry ea(0, &a, "A");
    W6R3_REQUIRE(FakeDev::cur() == 0 && bound() == &a);
    {
      Entry eb(1, &b, "B");  // A's host callback enters engine B on another GPU
      W6R3_REQUIRE(FakeDev::cur() == 1 && bound() == &b);
      {
        Entry ea2(0, &a, "A");  // B's callback re-enters A
        W6R3_REQUIRE(FakeDev::cur() == 0 && bound() == &a);
        ea2.finish();
      }
      W6R3_REQUIRE(FakeDev::cur() == 1 && bound() == &b);
      eb.finish();
    }
    W6R3_REQUIRE(FakeDev::cur() == 0 && bound() == &a);
    ea.finish();
  }
  W6R3_REQUIRE(FakeDev::cur() == 7 && bound() == nullptr);
  {  // exception paths: B (and a nested A) unwind; A keeps its device and binding, then A unwinds too
    bool threw = false;
    try {
      Entry ea(0, &a, "A");
      try {
        Entry eb(1, &b, "B");
        Entry ea2(0, &a, "A");
        throw std::runtime_error("B step failed");
      } catch (const std::runtime_error&) {
      }
      if (FakeDev::cur() != 0 || bound() != &a) return false;
      throw std::runtime_error("A step failed");
    } catch (const std::runtime_error&) {
      threw = true;
    }
    W6R3_REQUIRE(threw && FakeDev::cur() == 7 && bound() == nullptr);
  }
  {  // selecting B's device fails: thrown, A's device and binding untouched
    Entry ea(0, &a, "A");
    FakeDev::fail_set_to() = 1;
    bool threw = false;
    try {
      Entry eb(1, &b, "B");
    } catch (const std::runtime_error&) {
      threw = true;
    }
    FakeDev::fail_set_to() = -1;
    W6R3_REQUIRE(threw && FakeDev::cur() == 0 && bound() == &a);
    ea.finish();
  }
  W6R3_REQUIRE(FakeDev::cur() == 7 && bound() == nullptr);
  W6R3_REQUIRE(nested_restore_failures_repaired_by_outer(a, b));
  {  // already on the engine's device: no cudaSetDevice at all
    const int here = FakeDev::cur();
    FakeDev::sets() = 0;
    Entry e(here, nullptr, "same");
    e.finish();
    W6R3_REQUIRE(FakeDev::sets() == 0 && FakeDev::cur() == here);
  }
  return true;
}

// ---- M7: ERALLM_CUDA_MTP_GRAPH=1 with ERALLM_CUDA_MTP_MAX_DRAFTS=1 ---------------------------------------------------
inline bool test_mtp_graph_one_draft_rejected() {
  namespace mc = erallm::mtpc;
  bool threw = false;
  try {
    mc::check_mtp_graph_request(true, true, false, true,
                                1u);  // active MTP head, graphs enabled, cap 1
  } catch (const std::runtime_error& e) {
    threw = std::strstr(e.what(), "ERALLM_CUDA_MTP_MAX_DRAFTS=1") != nullptr;
  }
  W6R3_REQUIRE(threw);
  for (uint32_t cap = 2u; cap <= mc::MAX_DRAFTS_CAP; ++cap)
    mc::check_mtp_graph_request(true, true, false, true, cap);
  mc::check_mtp_graph_request(false, true, false, true,
                              1u);  // MAX_DRAFTS=1 without the graph: fine
  const mc::MtpEnvConfig c =
      mc::resolve_mtp_env_strict("1", "1");  // parses; init then rejects the pair
  W6R3_REQUIRE(c.max_drafts == 1u && c.graph);
  return true;
}

// ---- M8: per-engine kernel env, sequential engines in both orders ---------------------------------------------------
struct EnvVar {
  const char* name;
  bool had;
  std::string old;
  explicit EnvVar(const char* n)
      : name(n), had(std::getenv(n) != nullptr), old(had ? std::getenv(n) : "") {}
  ~EnvVar() {
    if (had)
      setenv(name, old.c_str(), 1);
    else
      unsetenv(name);
  }
  void set(const char* v) {
    if (v == nullptr)
      unsetenv(name);
    else
      setenv(name, v, 1);
  }
};

inline bool kernel_env_is(const w6env::KernelEnv& k, w6env::PrefillV2Cfg pv2, w6env::Tri fused,
                          bool qsa_mma) {
  return k.trellis_prefill_v2 == pv2 && k.trellis_dense_fused_all_t == fused &&
         k.qsa_mma == qsa_mma && !k.gdn_chunk_pf && k.smallm_v2 == 0;
}

inline bool test_kernel_env_sequential_engines() {
  using w6env::PrefillV2Cfg;
  using w6env::Tri;
  EnvVar pv2("ERALLM_CUDA_TRELLIS_PREFILL_V2"), fused("ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T"),
      mma("ERALLM_CUDA_QSA_MMA");
  auto defaults = [&] {
    pv2.set(nullptr);
    fused.set(nullptr);
    mma.set(nullptr);
  };
  auto explicit_off = [&] {
    pv2.set("0");
    fused.set("0");
    mma.set("1");
  };
  auto opt_in = [&] {
    pv2.set("2");
    fused.set("1");
    mma.set("0");
  };
  // Each "engine init" parses the env afresh (`read_kernel_env`, exactly what `init_from_bundle` calls), and its
  // capability gate sees only that engine's value: 0 probe calls when explicitly off.
  int probes = 0;
  auto gate = [&probes](bool opted_in) {
    bool on = false, log = false;
    const int rc = wave2ff::require_sm80_opt_in(
        opted_in,
        [&probes](bool* ok) {
          ++probes;
          *ok = true;
          return 0;
        },
        &on, &log);
    return rc == 0 && on == opted_in;
  };
  defaults();  // order 1: default (Auto) -> explicit off -> opt-in
  const w6env::KernelEnv e1 = w6env::read_kernel_env();
  explicit_off();
  const w6env::KernelEnv e_off = w6env::read_kernel_env();
  opt_in();
  const w6env::KernelEnv e2 = w6env::read_kernel_env();
  pv2.set("1");
  const w6env::KernelEnv e_v2f32 = w6env::read_kernel_env();
  W6R3_REQUIRE(kernel_env_is(e1, PrefillV2Cfg::Auto, Tri::Auto, true) &&
               kernel_env_is(e_off, PrefillV2Cfg::Off, Tri::Off, true) &&
               kernel_env_is(e2, PrefillV2Cfg::V2Fp16Acc, Tri::On, false) &&
               kernel_env_is(e_v2f32, PrefillV2Cfg::V2Fp32, Tri::On, false));
  W6R3_REQUIRE(gate(e_off.trellis_dense_fused_all_t == Tri::On) && probes == 0 &&
               gate(e2.trellis_dense_fused_all_t == Tri::On) && probes == 1);
  opt_in();  // order 2: opt-in -> default (Auto) -> explicit off
  const w6env::KernelEnv e3 = w6env::read_kernel_env();
  defaults();
  const w6env::KernelEnv e4 = w6env::read_kernel_env();
  explicit_off();
  const w6env::KernelEnv e5 = w6env::read_kernel_env();
  W6R3_REQUIRE(kernel_env_is(e3, PrefillV2Cfg::V2Fp16Acc, Tri::On, false) &&
               kernel_env_is(e4, PrefillV2Cfg::Auto, Tri::Auto, true) &&
               kernel_env_is(e5, PrefillV2Cfg::Off, Tri::Off, true));
  W6R3_REQUIRE(gate(e3.trellis_prefill_v2 != PrefillV2Cfg::Off) && probes == 2 &&
               gate(e5.trellis_prefill_v2 != PrefillV2Cfg::Off) && probes == 2);
  W6R3_REQUIRE(
      kernel_env_is(e1, PrefillV2Cfg::Auto, Tri::Auto, true) &&
      kernel_env_is(e2, PrefillV2Cfg::V2Fp16Acc, Tri::On, false));  // earlier engines unchanged
  // Resolve sequential engines (Auto -> Off -> V2Fp16Acc/On -> Auto -> Off) through both production
  // init resolvers to prove neither resolved mode nor probe decisions leak across engines.
  int pv2_probes = 0, pv2_reqs = 0, df_probes = 0, df_reqs = 0;
  auto resolve_eng = [&](const w6env::KernelEnv& k, int* out_mode, bool* out_df) {
    const int rc1 = w6pre::resolve_trellis_prefill_v2_init(
        k.trellis_prefill_v2,
        [&](int m, int* out) {
          ++pv2_reqs;
          *out = m;
          return 0;
        },
        [&](bool* ok) {
          ++pv2_probes;
          *ok = true;
          return 0;
        },
        out_mode);
    if (rc1 != 0) return rc1;
    return w6pre::resolve_trellis_dense_fused_init(
        k.trellis_dense_fused_all_t, *out_mode,
        [&](bool* on) {
          ++df_reqs;
          *on = true;
          return 0;
        },
        [&](bool* ok) {
          ++df_probes;
          *ok = true;
          return 0;
        },
        out_df);
  };
  int m = -1;
  bool df = false;
  W6R3_REQUIRE(resolve_eng(e1, &m, &df) == 0 && m == 1 && df && pv2_probes == 1 && df_probes == 1 &&
               pv2_reqs == 0 && df_reqs == 0);
  W6R3_REQUIRE(resolve_eng(e_off, &m, &df) == 0 && m == 0 && !df && pv2_probes == 1 &&
               df_probes == 1 && pv2_reqs == 0 && df_reqs == 0);
  W6R3_REQUIRE(resolve_eng(e2, &m, &df) == 0 && m == 2 && df && pv2_probes == 1 && df_probes == 1 &&
               pv2_reqs == 1 && df_reqs == 1);
  W6R3_REQUIRE(resolve_eng(e4, &m, &df) == 0 && m == 1 && df && pv2_probes == 2 && df_probes == 2 &&
               pv2_reqs == 1 && df_reqs == 1);
  W6R3_REQUIRE(resolve_eng(e5, &m, &df) == 0 && m == 0 && !df && pv2_probes == 2 &&
               df_probes == 2 && pv2_reqs == 1 && df_reqs == 1);
  // Strict parsing: invalid values throw at init (no default substitution).
  auto throws = [&](EnvVar& v, const char* val) {
    v.set(val);
    bool t = false;
    try {
      (void)w6env::read_kernel_env();
    } catch (const std::runtime_error&) {
      t = true;
    }
    v.set(nullptr);
    return t;
  };
  defaults();
  W6R3_REQUIRE(throws(pv2, "3") && throws(pv2, "12") && throws(pv2, "-1") && throws(pv2, "auto") &&
               throws(fused, "true") && throws(fused, "2") && throws(mma, "false"));
  pv2.set("");
  fused.set("");
  const w6env::KernelEnv e_empty = w6env::read_kernel_env();
  W6R3_REQUIRE(e_empty.trellis_prefill_v2 == PrefillV2Cfg::Auto &&
               e_empty.trellis_dense_fused_all_t == Tri::Auto);
  return true;
}

// ---- m2: strong guarantee of StepProfiler::accumulate ----------------------------------------------------------------
inline bool totals_are(const w6r2_test::FlakyProf& p, const char* ph, uint64_t steps, double a,
                       double c) {
  return p.phase_steps(ph) == steps && p.bucket_ms(ph, "a") == a && p.bucket_ms(ph, "c") == c;
}

inline bool test_accumulate_strong_guarantee() {
  w6r2_test::FlakyProf p;
  p.step_begin("s", 0, 0u);
  p.mark("a", 0);
  p.step_end(0);
  W6R3_REQUIRE(totals_are(p, "s", 1u, 1.0, 0.0));
  // Sweep a one-shot std::bad_alloc over every allocation of step_end (existing phase gains bucket "c"; then a brand
  // new phase "n"): each failure leaves steps and every bucket total unchanged; the sweep ends at the first success.
  for (const char* ph : {"s", "n"}) {
    const bool fresh = (ph[0] == 'n');
    int failures = 0;
    for (int k = 1; k < 400; ++k) {
      p.step_begin(ph, 0, 0u);
      p.mark("a", 0);
      p.mark("c", 0);
      w6r3_alloc::countdown() = k;
      bool threw = false;
      try {
        p.step_end(0);
      } catch (const w6prof::ProfilerError&) {
        threw = true;
      }
      const bool fired = (w6r3_alloc::countdown() == 0);
      w6r3_alloc::countdown() = 0;
      W6R3_REQUIRE(p.depth() == 0);
      if (!threw) {
        W6R3_REQUIRE(!fired);
        break;
      }
      ++failures;
      W6R3_REQUIRE(fresh ? totals_are(p, ph, 0u, 0.0, 0.0) : totals_are(p, ph, 1u, 1.0, 0.0));
    }
    W6R3_REQUIRE(failures > 0);
    W6R3_REQUIRE(fresh ? totals_are(p, ph, 1u, 1.0, 1.0) : totals_are(p, ph, 2u, 2.0, 1.0));
  }
  // A failing `elapsed_ms` query publishes nothing either.
  p.be().fail_at = 2u;
  p.step_begin("s", 0, 0u);
  p.mark("a", 0);
  p.mark("c", 0);
  bool threw = false;
  try {
    p.step_end(0);
  } catch (const w6prof::ProfilerError&) {
    threw = true;
  }
  p.be().fail_at = 0u;
  W6R3_REQUIRE(threw && totals_are(p, "s", 2u, 2.0, 1.0));
  return true;
}

#if defined(ERALLM_TEST_LINK_CABI)
// Linked: reset latches BEFORE its first device / sync call, so a reset failing there (no device) leaves the engine
// latched (every getter then reports the latched value). Only meaningful (and only run) under the no-GPU fixture.
inline bool test_linked_reset_latch() {
  const char* vis = std::getenv("CUDA_VISIBLE_DEVICES");
  if (vis == nullptr || vis[0] != '\0') return true;
  ErallmCudaEngine* eng =
      erallm::create_uninit_engine_for_0gpu_test(/*vocab_size=*/128, /*initial_pos=*/3);
  if (eng == nullptr) return false;
  char err[256] = {};
  bool ok = erallm_cuda_vocab_size(eng) == 128;
  ok = ok && erallm_cuda_engine_reset(eng, err, sizeof(err)) != 0 && err[0] != '\0';
  ok = ok && erallm_cuda_vocab_size(eng) == 0 && erallm_cuda_mtp_max_drafts(eng) == 0;
  erallm_cuda_engine_destroy(eng);
  return ok;
}
#else
inline bool test_linked_reset_latch() {
  return true;
}
#endif

inline bool run_all_wave6_r3_tests() {
  return test_public_step_latch_order() && test_commit_profiler_failure_propagates() &&
         test_nested_device_and_profiler_scopes() && test_mtp_graph_one_draft_rejected() &&
         test_kernel_env_sequential_engines() && test_accumulate_strong_guarantee() &&
         test_linked_reset_latch();
}

#undef W6R3_REQUIRE

}  // namespace w6r3_test
