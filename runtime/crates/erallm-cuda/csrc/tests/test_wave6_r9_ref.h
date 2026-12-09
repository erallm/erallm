// Wave 6 Astra R9 0-GPU checks (real `w6frt1` / `mtpc` code, the r8 fake CUDA runtime, the r3 replacement
// `operator new` injecting host allocation failure): (1) `w6frt1::init_or_fallback` runs the tensor lookups
// (`lookup_lm_head`, `std::string` keys) and `ineligible_reason` INSIDE the guard: a host OOM at the first lookup in
// Auto releases, warns and returns false (0 escapes, 0 builds); ordinary Auto ineligibility is a quiet false (0
// release, 0 warning); On + ineligible throws; (2) the MTP chain capture window (`mtpc::run_capture_window` /
// `CaptureWindow`) resets the control override and ends the capture exactly once on every exit under sustained host
// OOM, copying `what()` into a fixed buffer; (3) the production Auto release (`state.reset()` only) makes exactly 1
// CUDA error clear for a `DeviceBuf` failure (its Clear checker) and 0 for a host-only failure.
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "test_wave6_r8_ref.h"
#include "wave6_frt1_policy.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
// clang-format on

namespace w6r9_test {

#define W6R9_REQUIRE(cond)                                                   \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("      wave6 r9: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

using w6env::Tri;
using w6r8_test::copy_cstr;

constexpr uint32_t kD = 256u, kVocab = 1024u;
constexpr std::size_t kTrBytes = (kD >> 4u) * (kVocab >> 4u) * 48u * sizeof(uint32_t);

struct FakeView {
  const void* data = nullptr;
  std::size_t nbytes = 0u;
};

// Same lookup signature as `erallm::BundleTensorIndex` (`const std::string&` keys, implicitly built from the
// production `const char*` names, all longer than any SSO buffer).
struct FakeIdx {
  FakeView tr, su, sv;
  int* has_calls = nullptr;
  bool has(const std::string& k) const {
    ++*has_calls;
    return k == "language_model.lm_head.trellis" || k == "language_model.lm_head.suh" ||
           k == "language_model.lm_head.svh";
  }
  const FakeView& get(const std::string& k) const {
    return k == "language_model.lm_head.trellis" ? tr
                                                 : (k == "language_model.lm_head.suh" ? su : sv);
  }
};

struct FakeState {
  int* resets = nullptr;
  bool ready = false;
  void reset() noexcept {
    ++*resets;
    ready = false;
  }
};

struct Frt1Run {
  bool ret = true, escaped_bad_alloc = false, escaped_other = false, threw_runtime = false;
  int has_calls = 0, resets = 0, warns = 0, builds = 0;
  char why[128] = {};
};

// One FRT1 init through the production template; `oom`: 0 none, 1 the first allocation throws once, 2 sustained.
template <class Build>
inline Frt1Run run_frt1(Tri mode, bool mtp_active, int32_t rate, bool bytes_ok, int oom,
                        Build&& build) {
  static const unsigned char blob[kTrBytes] = {};
  Frt1Run r;
  FakeIdx idx;
  idx.tr = {blob, kTrBytes};
  idx.su = {blob, kD * sizeof(uint16_t)};
  idx.sv = {blob, bytes_ok ? kVocab * sizeof(uint16_t) : 2u};
  idx.has_calls = &r.has_calls;
  FakeState state;
  state.resets = &r.resets;
  w6frt1::LmHeadViews<FakeView> lm;
  auto eligible = [&] {
    const bool ok = w6frt1::lookup_lm_head(idx, kD, kVocab, lm);
    return w6frt1::ineligible_reason(mtp_active, rate, kD, kVocab, w6frt1::kMaxVocab, ok);
  };
  auto counted_build = [&] {
    ++r.builds;
    build();
    state.ready = true;
  };
  auto warn = [&](const char* w) {
    ++r.warns;
    copy_cstr(r.why, sizeof(r.why), w);
  };
  if (oom == 1) w6r3_alloc::countdown() = 1;
  w6r3_alloc::sustained() = (oom == 2);
  try {
    r.ret = w6frt1::init_or_fallback(mode, state, eligible, counted_build, warn);
  } catch (const std::bad_alloc&) {
    r.escaped_bad_alloc = true;
  } catch (const std::runtime_error&) {
    r.threw_runtime = true;
  } catch (...) {
    r.escaped_other = true;
  }
  w6r3_alloc::sustained() = false;
  w6r3_alloc::countdown() = 0;
  return r;
}

// ---- Major 1: lookups + eligibility inside the guard; host OOM at the first lookup is a clean Auto fallback ---------
inline bool test_frt1_lookup_inside_guard() {
  auto noop = [] {};
  const char* oom_why = std::bad_alloc().what();
  for (const int oom :
       {1, 2}) {  // OOM at the first lookup key (once / sustained): release + warning + false
    const Frt1Run r = run_frt1(Tri::Auto, true, 96, true, oom, noop);
    W6R9_REQUIRE(!r.ret && !r.escaped_bad_alloc && !r.escaped_other && !r.threw_runtime);
    W6R9_REQUIRE(r.has_calls == 0 && r.builds == 0 && r.resets == 1 && r.warns == 1);
    W6R9_REQUIRE(std::strcmp(r.why, oom_why) == 0);
  }
  // Ordinary Auto ineligibility (inactive MTP head, wrong rate, bad sizes): quiet false, no release, no warning.
  const Frt1Run quiet[] = {run_frt1(Tri::Auto, false, 96, true, 0, noop),
                           run_frt1(Tri::Auto, true, 2, true, 0, noop),
                           run_frt1(Tri::Auto, true, 96, false, 0, noop)};
  for (const Frt1Run& r : quiet) {
    W6R9_REQUIRE(!r.ret && !r.escaped_bad_alloc && !r.escaped_other && !r.threw_runtime);
    W6R9_REQUIRE(r.has_calls == 3 && r.builds == 0 && r.resets == 0 && r.warns == 0);
  }
  // On + ineligible: should_build throws (rethrown unchanged), 0 release, 0 warning, 0 builds.
  const Frt1Run on_bad = run_frt1(Tri::On, true, 2, true, 0, noop);
  W6R9_REQUIRE(on_bad.threw_runtime && on_bad.builds == 0 && on_bad.resets == 0 &&
               on_bad.warns == 0);
  // On + host OOM at the lookup: rethrown unchanged (never a silent fallback).
  const Frt1Run on_oom = run_frt1(Tri::On, true, 96, true, 2, noop);
  W6R9_REQUIRE(on_oom.escaped_bad_alloc && on_oom.builds == 0 && on_oom.resets == 0 &&
               on_oom.warns == 0);
  // Eligible: built (true) under Auto and On; Off never looks anything up.
  for (const Tri mode : {Tri::Auto, Tri::On}) {
    const Frt1Run r = run_frt1(mode, true, 96, true, 0, noop);
    W6R9_REQUIRE(r.ret && r.builds == 1 && r.has_calls == 3 && r.resets == 0 && r.warns == 0);
  }
  const Frt1Run off = run_frt1(Tri::Off, true, 96, true, 2, noop);
  W6R9_REQUIRE(!off.ret && off.has_calls == 0 && off.builds == 0 && off.resets == 0 &&
               off.warns == 0);
  // The production 4-argument overload (stderr warning) under sustained OOM: release + false, nothing escapes.
  int resets = 0;
  FakeState st;
  st.resets = &resets;
  bool escaped = false, ret = true;
  w6r3_alloc::sustained() = true;
  try {
    ret = w6frt1::init_or_fallback(
        Tri::Auto, st, [] { return std::string("language_model.lm_head.trellis"); }, [] {});
  } catch (...) {
    escaped = true;
  }
  w6r3_alloc::sustained() = false;
  W6R9_REQUIRE(!escaped && !ret && resets == 1);
  return true;
}

// ---- Minor 1: the production Auto release never touches the CUDA error ----------------------------------------------
inline bool test_frt1_release_clears() {
  unsigned char dev[16] = {};
  int clears = 0;
  w6r8_test::FakeRt rt;
  rt.clears = &clears;
  rt.storage = dev;
  rt.malloc_err = w6r8_test::kFakeOom;
  // CUDA buffer failure: exactly 1 clear (the Clear checker), none from the release.
  const Frt1Run cuda_fail = run_frt1(Tri::Auto, true, 96, true, 0, [&] {
    (void)w6chk::device_alloc(rt, 64u, w6chk::ErrPolicy::Clear);
  });
  W6R9_REQUIRE(!cuda_fail.ret && cuda_fail.resets == 1 && cuda_fail.warns == 1 && clears == 1);
  W6R9_REQUIRE(std::strcmp(cuda_fail.why, "cudaMalloc: fake cuda error") == 0);
  // Host-only failure: 0 clears (an unrelated pending CUDA error stays set).
  clears = 0;
  const Frt1Run host_fail =
      run_frt1(Tri::Auto, true, 96, true, 0, [] { throw std::runtime_error("host build"); });
  W6R9_REQUIRE(!host_fail.ret && host_fail.resets == 1 && host_fail.warns == 1 && clears == 0);
  W6R9_REQUIRE(std::strcmp(host_fail.why, "host build") == 0);
  return true;
}

// ---- Major 2: the capture window always resets the override and ends the capture (sustained host OOM) --------------
struct CapErr : std::exception {
  int code;
  char msg[64];
  CapErr(int c, const char* m) noexcept : code(c) { copy_cstr(msg, sizeof(msg), m); }
  const char* what() const noexcept override { return msg; }
};

struct CapFake {
  const int32_t* slot = nullptr;
  int32_t ctl[4] = {};
  int ends = 0, unwinding_ends = 0, destroys = 0, end_code = 0;
  bool slot_set_in_body = false, graph_live = false, corrupted = false;
  // Mirrors the production `end` lambda: end the capture (yielding a graph), destroy it on the unwind path.
  int end(bool unwinding) noexcept {
    ++ends;
    graph_live = true;
    if (unwinding) {
      ++unwinding_ends;
      ++destroys;
      graph_live = false;
    }
    return end_code;
  }
};

inline bool test_capture_window_under_host_oom() {
  namespace mc = erallm::mtpc;
  const std::runtime_error pre(
      "chain step failed with a message longer than any small-string buffer");
  struct Case {
    int kind, expect_body;
    const char* expect_what;
  };
  const Case cases[] = {
      {0, 0, ""},  // success
      {1, 700, "cudaLaunch: illegal address"},
      {2, mc::CAPTURE_ERR_NON_CUDA, pre.what()},
      {3, mc::CAPTURE_ERR_NON_CUDA, std::bad_alloc().what()},
      {4, mc::CAPTURE_ERR_NON_CUDA, "unknown exception"},
  };
  for (const Case& c : cases) {
    CapFake f;
    f.end_code = (c.kind == 0) ? 0 : 901;
    auto end = [&f](bool unwinding) noexcept { return f.end(unwinding); };
    int errs[mc::CAP_N_ERR] = {0, 0, 0, 0, 0, 0, 0};
    mc::CaptureWhat what;
    bool escaped = false;
    w6r3_alloc::sustained() = true;
    try {
      mc::run_capture_window<CapErr>(
          errs, what, f.slot, static_cast<const int32_t*>(f.ctl),
          [&] {
            f.slot_set_in_body = (f.slot == f.ctl);
            if (c.kind == 1) throw CapErr(700, "cudaLaunch: illegal address");
            if (c.kind == 2) throw pre;
            if (c.kind == 3) ::operator delete(::operator new(64u));  // the host OOM itself
            if (c.kind == 4) throw 7;
          },
          end, f.corrupted);
    } catch (...) {
      escaped = true;
    }
    w6r3_alloc::sustained() = false;
    W6R9_REQUIRE(!escaped && f.slot_set_in_body && f.slot == nullptr);
    W6R9_REQUIRE(f.ends == 1 && f.unwinding_ends == 0 && f.destroys == 0);
    W6R9_REQUIRE(errs[mc::CAP_BODY] == c.expect_body && errs[mc::CAP_END] == f.end_code);
    W6R9_REQUIRE(std::strcmp(what.msg, c.expect_what) == 0);
  }
  // An exception escaping after begin (here: a host OOM after the window armed): the destructor still resets the
  // override, ends the capture once and destroys the dangling graph.
  CapFake f;
  auto end = [&f](bool unwinding) noexcept { return f.end(unwinding); };
  bool caught = false;
  w6r3_alloc::sustained() = true;
  try {
    mc::CaptureWindow<const int32_t*, decltype(end)> win(f.slot, f.ctl, end);
    f.slot_set_in_body = (f.slot == f.ctl);
    std::string s(100u, 'x');  // throws std::bad_alloc
    (void)s;
  } catch (const std::bad_alloc&) {
    caught = true;
  }
  w6r3_alloc::sustained() = false;
  W6R9_REQUIRE(caught && f.slot_set_in_body && f.slot == nullptr);
  W6R9_REQUIRE(f.ends == 1 && f.unwinding_ends == 1 && f.destroys == 1 && !f.graph_live);
  // close() then scope exit: exactly one end, no unwind destroy; the fixed buffer truncates safely.
  CapFake g;
  g.end_code = 3;
  auto end_g = [&g](bool unwinding) noexcept { return g.end(unwinding); };
  {
    mc::CaptureWindow<const int32_t*, decltype(end_g)> win(g.slot, g.ctl, end_g);
    W6R9_REQUIRE(win.close() == 3 && win.close() == 3 && g.slot == nullptr);
  }
  W6R9_REQUIRE(g.ends == 1 && g.unwinding_ends == 0 && g.graph_live);
  std::string long_msg(600u, 'm');
  mc::CaptureWhat w;
  w.set(long_msg.c_str());
  W6R9_REQUIRE(std::strlen(w.msg) == sizeof(w.msg) - 1u);
  w.set(nullptr);
  W6R9_REQUIRE(w.msg[0] == '\0');
  return true;
}

inline bool run_all_wave6_r9_tests() {
  return test_frt1_lookup_inside_guard() && test_frt1_release_clears() &&
         test_capture_window_under_host_oom();
}

#undef W6R9_REQUIRE

}  // namespace w6r9_test
