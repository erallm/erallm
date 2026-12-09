// Wave 6 Astra R15 0-GPU checks (real `w6chk` / `w6frt1` / `w6entry` / `mtpc` code, the r5 fake device, the r10
// pending-slot fake, the r3 replacement `operator new`):
// (1) the public MTP draft entry preflight (`w6frt1::draft_may_preserve` + `preflight_then_enter` +
// `w6chk::provision_slot`) for BOTH entry models (commit: `w6entry::run_latched`; draft_initial: `w6entry::EntryScope`):
// an eligible call on a fresh worker thread under sustained host OOM with a full table of live owners, (a) before the
// thread's sentinel exists and (b) after it exists (only table growth allocates), throws `std::bad_alloc` with 0 device
// calls and `pos` / `verify_pending` / `engine_corrupted` / the table unchanged; the same call without OOM provisions,
// enters and its inner `require_slot` holds; an ineligible (Auto) call never provisions and runs under OOM;
// (2) a replayed chain step whose embedding H2D fails (`mtpc::replay_step`): graph dropped, latched, control H2D and
// graph launch skipped, cleanup sync once, the original code escapes `isolate_mtp_maintenance` (On: 0 clears and
// recorded; Auto: 1 clear); the eager embedding stage (`mtpc::readback_stage`): On latches and preserves, Auto isolates;
// (3) records of exited owner threads are reclaimed before growth: 256 failing workers joined one at a time (a survivor
// reset after each exit) never grow the table, the survivor's `ensure_slot` leaves no exited record, and a later
// failure records (and resets) under sustained host OOM with 0 `operator new` calls.
// Astra R16: (4) the first graph-eligible chain step (`mtpc::run_graph_step`, no graph executable yet): a host,
// embedding H2D, body kernel, readout or readback fault latches and escapes commit isolation unchanged even with a
// successful cleanup sync (On: Preserve on the explicit FRT1 stages, 0 clears; Auto: 1 clear).
// Astra R17: (5) a replayed chain step runs under the same guard: a host fault before `replay_step` latches and
// escapes; a CUDA fault inside `replay_step` drops the graph, syncs once, latches and escapes.
#pragma once

// clang-format off
#include "test_wave6_r13_ref.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
// clang-format on

namespace w6r14_test {

#define W6R14_REQUIRE(cond)                                                   \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::printf("      wave6 r14: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                           \
    }                                                                         \
  } while (0)

using w6env::Tri;
using w6r10_test::Readout;
using w6r12_test::FakeOwner;
using w6r12_test::has_rec;
using w6r12_test::Pe;
using w6r13_test::SustainedOom;
using w6r13_test::Worker;
using w6r5_test::Dev5;
using w6r5_test::Prof;
using w6r8_test::kFakeIllegal;
using w6r8_test::kFakeInval;
namespace mc = erallm::mtpc;

struct EngineHost {  // the host state the public draft entries touch
  bool corrupted = false, verify_pending = true;
  int32_t pos = 7;
  int bodies = 0;
  Pe pe;
};

// `erallm_cuda_spec_commit_and_draft` (commit) / `erallm_cuda_mtp_draft_initial` on the fake device `Dev5` (MTP live,
// FRT1 ready): the production preflight, then the real entry scope around the engine method (commit: arm the latch,
// clear `verify_pending`, advance `pos`; both: the inner Preserve site's `require_slot`).
inline void call_entry(bool commit, EngineHost& e, Tri mode, size_t want) {
  w6frt1::preflight_then_enter(
      w6frt1::draft_may_preserve(e.corrupted, mode, true, true, want),
      [&e] { w6chk::provision_slot(e.pe); },
      [&] {
        auto body = [&] {
          if (w6frt1::readout_explicit(mode, true)) w6chk::require_slot(e.pe);
          ++e.bodies;
        };
        if (commit) {
          w6entry::run_latched<Dev5, Prof>(e.corrupted, 3, nullptr, "commit",
                                           [&](w6guard::CorruptOnUnwind& latch) {
                                             latch.arm();
                                             e.verify_pending = false;
                                             e.pos += 2;
                                             body();
                                           });
        } else {
          w6entry::EntryScope<Dev5, Prof> entry(3, nullptr, "draft_initial");
          body();
          entry.finish();
        }
      });
}

inline bool test_entry_preflight_before_device() {
  Dev5::fail_get() = false;
  Dev5::fail_set_to() = -1;
  for (bool commit : {true, false}) {
    for (bool fresh : {true, false}) {
      EngineHost e;
      std::vector<std::unique_ptr<FakeOwner>> owners;
      owners.push_back(std::make_unique<FakeOwner>(w6chk::current_thread_token() + 5000u));
      e.pe.ensure_slot(owners[0]->life);
      const size_t cap = e.pe.capacity();
      for (size_t i = 0u; i < cap; ++i) {  // full table of live owners
        if (i > 0u) owners.push_back(std::make_unique<FakeOwner>(owners[0]->life.token + i));
        W6R14_REQUIRE(e.pe.record(owners[i]->life, kFakeIllegal));
      }
      const Pe::Entry* const data = e.pe.data();
      W6R14_REQUIRE(e.pe.size() == cap && e.pe.capacity() == cap);
      Worker w;
      bool bad_alloc = false, had_sentinel = true;
      int dev_calls = -1;
      w.run([&] {
        if (!fresh) (void)w6chk::current_thread_lifetime();  // (b): only table growth allocates
        had_sentinel = w6chk::provisioned_thread_lifetime() != nullptr;
        Dev5::reset_counters();
        try {
          const SustainedOom oom;
          call_entry(commit, e, Tri::On, 2u);
        } catch (const std::bad_alloc&) {
          bad_alloc = true;
        }
        dev_calls = Dev5::calls();
      });
      W6R14_REQUIRE(bad_alloc && had_sentinel == !fresh && dev_calls == 0 && e.bodies == 0);
      W6R14_REQUIRE(e.pos == 7 && e.verify_pending && !e.corrupted);
      W6R14_REQUIRE(e.pe.size() == cap && e.pe.capacity() == cap && e.pe.data() == data);
      w.run([&] {  // same worker, OOM lifted: provisions, enters, the inner `require_slot` holds
        Dev5::reset_counters();
        call_entry(commit, e, Tri::On, 2u);
        dev_calls = Dev5::calls();
      });
      W6R14_REQUIRE(dev_calls > 0 && e.bodies == 1 && !e.corrupted && e.pe.capacity() > cap &&
                    e.pe.size() == cap);
      W6R14_REQUIRE(commit ? (e.pos == 9 && !e.verify_pending) : (e.pos == 7 && e.verify_pending));
    }
    EngineHost
        e;  // Auto (no explicit readout): no provisioning, the entry runs even under sustained OOM
    Worker w;
    int dev_calls = -1;
    w.run([&] {
      Dev5::reset_counters();
      const SustainedOom oom;
      call_entry(commit, e, Tri::Auto, 2u);
      dev_calls = Dev5::calls();
    });
    W6R14_REQUIRE(dev_calls > 0 && e.bodies == 1 && !e.corrupted && e.pe.capacity() == 0u);
    W6R14_REQUIRE(!w6frt1::draft_may_preserve(false, Tri::On, true, true, 0u));
    W6R14_REQUIRE(!w6frt1::draft_may_preserve(true, Tri::On, true, true, 2u));
    W6R14_REQUIRE(!w6frt1::draft_may_preserve(false, Tri::On, false, true, 2u));
    W6R14_REQUIRE(!w6frt1::draft_may_preserve(false, Tri::On, true, false, 2u));
  }
  return true;
}

// A replayed chain step whose embedding H2D (the step's first CUDA call) fails.
inline bool test_replay_emb_h2d_failure() {
  for (int err : {kFakeInval, kFakeIllegal}) {
    for (Tri mode : {Tri::On, Tri::Auto}) {
      const w6r12_test::ReplayOutcome o = w6r12_test::run_replay(mode, 0, 0, err);
      W6R14_REQUIRE(o.threw && o.code == err && o.what.find("mtp_emb_h2d") != std::string::npos);
      W6R14_REQUIRE(o.corrupted && !o.graph_live && !o.has_last_h && o.produced == 99u);
      W6R14_REQUIRE(o.embs == 1 && o.uploads == 0 && o.launches == 0 && o.syncs == 1);
      if (mode == Tri::On) {  // Preserve: 0 clears, error pending and recorded for reset
        W6R14_REQUIRE(o.r.clears == 0 && o.r.pending == err && o.pe.size() == 1u &&
                      has_rec(o.pe, err));
      } else {  // Clear: exactly 1 clear, nothing recorded
        W6R14_REQUIRE(o.r.clears == 1 && o.r.pending == 0 && o.pe.size() == 0u);
      }
    }
  }
  return true;
}

// The eager (non-replay) embedding H2D stage of `run_mtp_step_and_sample` under `isolate_mtp_maintenance` with the
// armed pin fence: `mtpc::readback_stage(err, replay = false, frt1_explicit, ...)`.
inline bool test_eager_emb_h2d_stage() {
  for (Tri mode : {Tri::On, Tri::Auto}) {
    Readout r;
    Pe pe;
    bool corrupted = false, has_last_h = true, graph_live = true, threw = false;
    int syncs = 0, code = 0;
    size_t produced = 99u;
    const bool frt1_explicit = w6frt1::readout_explicit(mode, true);
    if (frt1_explicit) w6chk::provision_slot(pe);  // the entry preflight
    const w6r12_test::Rt rt(r.rt());
    try {
      produced = mc::isolate_mtp_maintenance(corrupted, has_last_h, [&]() -> size_t {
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
        } fence{corrupted, syncs, true};
        r.pending = kFakeInval;  // the failed copy sets the calling thread's error
        mc::readback_stage(
            kFakeInval, false, frt1_explicit, corrupted, [&] { graph_live = false; },
            [&](int c, w6chk::ErrPolicy pol) { w6chk::check_rec(rt, c, "mtp_emb_h2d", pol, pe); });
        fence.armed = false;
        return 2u;
      });
    } catch (const w6chk::CallError<int>& e) {
      threw = true;
      code = e.code;
    }
    W6R14_REQUIRE(graph_live && !has_last_h && syncs == 1);
    if (mode ==
        Tri::On) {  // explicit FRT1: latched, Preserve (0 clears, recorded), original code escapes
      W6R14_REQUIRE(threw && code == kFakeInval && corrupted && produced == 99u);
      W6R14_REQUIRE(r.clears == 0 && r.pending == kFakeInval && pe.size() == 1u &&
                    has_rec(pe, kFakeInval));
    } else {  // Auto eager: isolatable to 0 drafts, 1 clear, nothing recorded
      W6R14_REQUIRE(!threw && produced == 0u && !corrupted && r.clears == 1 && r.pending == 0 &&
                    pe.size() == 0u);
    }
  }
  return true;
}

inline bool test_exited_owner_records_reclaimed() {
  Readout r;
  bool corrupted = false;
  Pe pe;
  size_t cap0 = 0u;
  for (int i = 0; i < 256; ++i) {
    int rc = -1;
    uint64_t tok = 0u;
    std::thread t([&] {
      tok = w6chk::current_thread_token();
      rc = w6r12_test::readout(Tri::On, corrupted, r, pe, 1, kFakeInval);
    });
    t.join();
    W6R14_REQUIRE(rc == kFakeInval && corrupted && has_rec(pe, kFakeInval, tok));
    r.pending = 0;  // the exited worker's error slot ended with it
    W6R14_REQUIRE(w6r12_test::reset(corrupted, r, pe, 0) == 0 && !corrupted &&
                  r.clears == 0);  // not the owner
    if (i == 0) cap0 = pe.capacity();
    W6R14_REQUIRE(cap0 >= Pe::kInitialSlots && pe.capacity() == cap0 &&
                  pe.size() == 1u);  // earlier ones reclaimed
  }
  w6chk::provision_slot(
      pe);  // the surviving thread: every exited worker's record is reclaimed, no growth
  W6R14_REQUIRE(pe.size() == 0u && pe.capacity() == cap0);
  const Pe::Entry* const data = pe.data();
  int rc = -1;
  unsigned long news = 0u, reset_news = 0u;
  {
    const SustainedOom oom;
    const unsigned long before = w6r3_alloc::attempts().load();
    rc = w6r12_test::readout(Tri::On, corrupted, r, pe, 1, kFakeIllegal);
    news = w6r3_alloc::attempts().load() - before;
  }
  W6R14_REQUIRE(rc == kFakeIllegal && news == 0u && corrupted && r.pending == kFakeIllegal &&
                r.clears == 0);
  W6R14_REQUIRE(pe.size() == 1u && pe.data() == data && pe.capacity() == cap0 &&
                has_rec(pe, kFakeIllegal));
  {
    const SustainedOom oom;
    const unsigned long before = w6r3_alloc::attempts().load();
    rc = w6r12_test::reset(corrupted, r, pe, 0);
    reset_news = w6r3_alloc::attempts().load() - before;
  }
  W6R14_REQUIRE(rc == 0 && reset_news == 0u && !corrupted && r.clears == 1 && r.pending == 0 &&
                pe.size() == 0u);
  return true;
}

// Fault site of one MTP chain step: embed lookup (host exception, before the pin fence arms), embedding H2D, a body
// kernel (`chk_cuda`: Clear in every mode), the FRT1 readout (`w6frt1::run_readout`), the draft D2H readback.
enum class StepFault { Host, EmbH2d, Kernel, Readout, Readback };
struct HostFault : std::runtime_error {
  HostFault() : std::runtime_error("run_mtp_step_and_sample: embed lookup failed") {}
};

struct StepOutcome {
  bool threw = false, host = false, corrupted = false, has_last_h = true;
  int code = 0, syncs = 0, captures = 0, drops = 0, launches = 0;
  std::string what;
  size_t produced = 99u;
  Readout r;
  Pe pe;
};

// `run_mtp_step_and_sample` (FRT1 ready) under `isolate_mtp_maintenance`: the production `mc::run_graph_step` around
// the step in production order with `replay = graph_step && has_exec`, the armed pin fence (successful cleanup sync),
// a replay through the production `mc::replay_step` (emb H2D, control H2D, graph launch, graph drop) or an eager
// embedding stage + body + readout, `mc::readback_stage` stages, `w6chk::check_rec` checks; the capture
// (`graph_step && !replay`) runs only after every stage succeeded.
inline StepOutcome run_step(Tri mode, bool graph_step, StepFault fault, int err,
                            bool has_exec = false) {
  StepOutcome o;
  const bool frt1_explicit = w6frt1::readout_explicit(mode, true);
  const bool replay = graph_step && has_exec;
  const w6r12_test::Rt rt(o.r.rt());
  if (frt1_explicit) w6chk::provision_slot(o.pe);  // the entry preflight
  auto inject = [&](StepFault f) {
    if (f != fault) return 0;
    o.r.pending = err;  // the failed CUDA call sets the calling thread's error
    return err;
  };
  try {
    o.produced = mc::isolate_mtp_maintenance(o.corrupted, o.has_last_h, [&]() -> size_t {
      mc::run_graph_step(graph_step, o.corrupted, [&] {
        if (fault == StepFault::Host) throw HostFault();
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
        auto stage = [&](int e, const char* where) {
          mc::readback_stage(
              e, replay, frt1_explicit, o.corrupted, [] {},
              [&](int c, w6chk::ErrPolicy pol) { w6chk::check_rec(rt, c, where, pol, o.pe); });
        };
        if (replay) {  // `launch_mtp_chain_graph`: the readout is captured in the graph
          mc::replay_step(
              0, frt1_explicit, o.corrupted, fence.armed, [&] { return inject(StepFault::EmbH2d); },
              [&] { return inject(StepFault::Kernel); },
              [&] {
                ++o.launches;
                return 0;
              },
              [&] { ++o.drops; },
              [&](int c, w6chk::ErrPolicy pol, const char* where) {
                w6chk::check_rec(rt, c, where, pol, o.pe);
              },
              [&] {
                ++o.syncs;
                return 0;
              });
        } else {
          stage(inject(StepFault::EmbH2d), "mtp_emb_h2d");
          w6chk::check(rt, inject(StepFault::Kernel), "launch_mtp_input_fuse(draft)",
                       w6chk::ErrPolicy::Clear);
          w6frt1::run_readout(
              mode, o.corrupted, [&] { return inject(StepFault::Readout); },
              [&](int c, w6chk::ErrPolicy pol) {
                w6chk::check_rec(rt, c, "frt1_readout", pol, o.pe);
              });
        }
        stage(inject(StepFault::Readback), "mtp_tok_d2h");
        stage(0, "sync(mtp_draft)");
        fence.armed = false;
        if (graph_step && !replay) ++o.captures;
      });
      return 2u;
    });
  } catch (const w6chk::CallError<int>& e) {
    o.threw = true;
    o.code = e.code;
    o.what = e.what();
  } catch (const HostFault& e) {
    o.threw = o.host = true;
    o.what = e.what();
  }
  return o;
}

// The first graph-eligible chain step (graph_step, no graph executable yet): EVERY fault latches and escapes commit
// isolation unchanged, with the cleanup sync succeeding; explicit FRT1 keeps Preserve (0 clears, recorded) on the
// embedding / readout / readback stages, Auto clears once. A plain eager Auto step stays isolatable (0 drafts).
inline bool test_graph_warmup_step_guard() {
  const char* where[] = {"embed lookup", "mtp_emb_h2d", "launch_mtp_input_fuse", "frt1_readout",
                         "mtp_tok_d2h"};
  for (int err : {kFakeInval, kFakeIllegal}) {
    for (Tri mode : {Tri::On, Tri::Auto}) {
      for (StepFault f : {StepFault::Host, StepFault::EmbH2d, StepFault::Kernel, StepFault::Readout,
                          StepFault::Readback}) {
        const StepOutcome o = run_step(mode, true, f, err);
        W6R14_REQUIRE(o.threw && o.corrupted && !o.has_last_h && o.produced == 99u &&
                      o.captures == 0);
        W6R14_REQUIRE(o.what.find(where[static_cast<int>(f)]) != std::string::npos);
        if (f == StepFault::Host) {  // before the fence arms and before any CUDA call
          W6R14_REQUIRE(o.host && o.syncs == 0 && o.r.clears == 0 && o.pe.size() == 0u);
          continue;
        }
        W6R14_REQUIRE(!o.host && o.code == err &&
                      o.syncs == 1);  // cleanup sync ran once and succeeded
        if (mode == Tri::On &&
            f != StepFault::Kernel) {  // explicit FRT1: Preserve, pending, recorded
          W6R14_REQUIRE(o.r.clears == 0 && o.r.pending == err && o.pe.size() == 1u &&
                        has_rec(o.pe, err));
        } else {  // Auto, or a non-readout body kernel (`chk_cuda`): exactly 1 clear, nothing recorded
          W6R14_REQUIRE(o.r.clears == 1 && o.r.pending == 0 && o.pe.size() == 0u);
        }
      }
      const StepOutcome ok =
          run_step(mode, true, StepFault::EmbH2d, 0);  // code 0: clean warm-up, then capture
      W6R14_REQUIRE(!ok.threw && ok.produced == 2u && !ok.corrupted && ok.has_last_h &&
                    ok.captures == 1);
      W6R14_REQUIRE(ok.syncs == 0 && ok.r.clears == 0 && ok.pe.size() == 0u);
    }
    const StepOutcome eager =
        run_step(Tri::Auto, false, StepFault::EmbH2d, err);  // unchanged eager contract
    W6R14_REQUIRE(!eager.threw && eager.produced == 0u && !eager.corrupted && eager.r.clears == 1 &&
                  eager.syncs == 1);
  }
  return true;
}

// Astra R17: a replayed chain step (graph_step, graph executable present) is guarded like the warm-up step. A host
// fault before `replay_step` (embed lookup, fence not armed yet) latches and escapes commit isolation unchanged with 0
// syncs; a CUDA fault inside `replay_step` (embedding / control H2D) drops the graph, syncs once (successfully), latches
// and escapes (On: Preserve, recorded; Auto: 1 clear); a clean replay launches once, never captures and stays intact.
inline bool test_graph_replay_step_guard() {
  for (int err : {kFakeInval, kFakeIllegal}) {
    for (Tri mode : {Tri::On, Tri::Auto}) {
      const StepOutcome h = run_step(mode, true, StepFault::Host, err, true);
      W6R14_REQUIRE(h.threw && h.host && h.corrupted && !h.has_last_h && h.produced == 99u);
      W6R14_REQUIRE(h.what.find("embed lookup") != std::string::npos);
      W6R14_REQUIRE(h.syncs == 0 && h.drops == 0 && h.launches == 0 && h.captures == 0 &&
                    h.r.clears == 0);
      for (StepFault f :
           {StepFault::EmbH2d, StepFault::Kernel}) {  // emb H2D / control H2D inside `replay_step`
        const StepOutcome o = run_step(mode, true, f, err, true);
        W6R14_REQUIRE(o.threw && !o.host && o.code == err && o.corrupted && !o.has_last_h &&
                      o.produced == 99u);
        W6R14_REQUIRE(o.what.find(f == StepFault::EmbH2d ? "mtp_emb_h2d" : "mtp_chain_ctl_h2d") !=
                      std::string::npos);
        W6R14_REQUIRE(o.syncs == 1 && o.drops == 1 && o.launches == 0 && o.captures == 0);
        if (mode == Tri::On) {
          W6R14_REQUIRE(o.r.clears == 0 && o.r.pending == err && o.pe.size() == 1u &&
                        has_rec(o.pe, err));
        } else {
          W6R14_REQUIRE(o.r.clears == 1 && o.r.pending == 0 && o.pe.size() == 0u);
        }
      }
      const StepOutcome ok = run_step(mode, true, StepFault::EmbH2d, 0, true);
      W6R14_REQUIRE(!ok.threw && ok.produced == 2u && !ok.corrupted && ok.has_last_h &&
                    ok.launches == 1);
      W6R14_REQUIRE(ok.captures == 0 && ok.syncs == 0 && ok.drops == 0 && ok.r.clears == 0);
    }
  }
  return true;
}

inline bool run_all_wave6_r14_tests() {
  return test_entry_preflight_before_device() && test_replay_emb_h2d_failure() &&
         test_eager_emb_h2d_stage() && test_exited_owner_records_reclaimed() &&
         test_graph_warmup_step_guard() && test_graph_replay_step_guard();
}

#undef W6R14_REQUIRE

}  // namespace w6r14_test
