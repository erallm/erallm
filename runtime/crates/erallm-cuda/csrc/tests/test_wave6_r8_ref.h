// Wave 6 Astra R8 0-GPU checks (real `w6chk` / `w6frt1` code, a fake CUDA runtime `Api`, the r3 replacement
// `operator new` holding host allocation failure active): (1) the `DeviceBuf` alloc / upload / alloc_zero checker
// (`w6chk::device_alloc` / `device_upload` / `device_zero`, the exact code `DeviceBuf` runs with `erallm::CudaRtApi`)
// makes 0 `clear_last_error()` calls under `ErrPolicy::Preserve` and exactly 1 under the default `Clear`, and raises
// a non-allocating `CallError` carrying the injected code even under sustained host OOM; (2) `build_or_fallback`
// Auto under sustained host OOM calls `release()`, emits the warning and returns false for a `std::exception`, a
// `std::bad_alloc` and a non-std exception (0 `std::bad_alloc` escapes), while On rethrows the original exception
// unchanged (0 release, 0 warning, 0 CUDA error clears through the Preserve checker).
#pragma once

// clang-format off
#include "test_wave6_r7_ref.h"
#include "wave6_cuda_check.h"
#include "wave6_frt1_policy.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>
// clang-format on

namespace w6r8_test {

#define W6R8_REQUIRE(cond)                                                   \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("      wave6 r8: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                          \
    }                                                                        \
  } while (0)

using ErrPolicy = w6chk::ErrPolicy;
using w6env::Tri;

constexpr int kFakeOom = 2;    // cudaErrorMemoryAllocation
constexpr int kFakeInval = 1;  // cudaErrorInvalidValue
constexpr int kFakeIllegal = 700;

// Fake CUDA runtime: injectable per-step failure codes, counts every last-error clear.
struct FakeRt {
  static constexpr int kOk = 0;
  int* clears = nullptr;
  void* storage = nullptr;
  int malloc_err = 0, upload_err = 0, zero_err = 0;
  int clear_last_error() const noexcept {
    ++*clears;
    return 0;
  }
  [[noreturn]] void fail(int e, const char* where) const {
    throw w6chk::CallError<int>(where, "fake cuda error", e);
  }
  int dev_malloc(void** p, std::size_t) const noexcept {
    if (malloc_err != 0) return malloc_err;
    *p = storage;
    return 0;
  }
  int dev_upload(void*, const void*, std::size_t) const noexcept { return upload_err; }
  int dev_zero(void*, std::size_t) const noexcept { return zero_err; }
};

// Bounded, always NUL-terminated, non-allocating copy (`cap` > 0).
inline void copy_cstr(char* dst, std::size_t cap, const char* src) noexcept {
  std::size_t n = 0u;
  for (; src != nullptr && src[n] != '\0' && n + 1u < cap; ++n) dst[n] = src[n];
  dst[n] = '\0';
}

struct OpResult {
  bool threw_call_error = false, threw_other = false;
  int code = 0;
  char what[96] = {};
};

// Mirrors `DeviceBuf::alloc` (op 0), `upload` (op 1) and `alloc_zero` (op 2); runs under sustained host OOM.
inline OpResult run_buf_op(const FakeRt& rt, int op, ErrPolicy policy) {
  OpResult r;
  unsigned char host[16] = {};
  w6r3_alloc::sustained() = true;
  try {
    void* p = w6chk::device_alloc(rt, sizeof(host), policy);
    if (op == 1) w6chk::device_upload(rt, p, host, sizeof(host), policy);
    if (op == 2) w6chk::device_zero(rt, p, sizeof(host), policy);
  } catch (const w6chk::CallError<int>& e) {
    r.threw_call_error = true;
    r.code = e.code;
    copy_cstr(r.what, sizeof(r.what), e.what());
  } catch (...) {
    r.threw_other = true;  // e.g. a nested std::bad_alloc from composing the error
  }
  w6r3_alloc::sustained() = false;
  return r;
}

// ---- Major 1: the DeviceBuf checker never clears the calling thread's CUDA error under Preserve ----------------------
inline bool test_buffer_checker_preserves_cuda_error() {
  unsigned char dev[16] = {};
  struct Case {
    int op, malloc_err, upload_err, zero_err, code;
    const char* what;
  };
  const Case cases[] = {
      {0, kFakeOom, 0, 0, kFakeOom, "cudaMalloc: fake cuda error"},
      {1, kFakeOom, 0, 0, kFakeOom, "cudaMalloc: fake cuda error"},
      {1, 0, kFakeIllegal, 0, kFakeIllegal, "cudaMemcpy(upload): fake cuda error"},
      {2, kFakeOom, 0, 0, kFakeOom, "cudaMalloc: fake cuda error"},
      {2, 0, 0, kFakeInval, kFakeInval, "cudaMemset(alloc_zero): fake cuda error"},
  };
  for (const Case& c : cases) {
    for (const ErrPolicy policy : {ErrPolicy::Preserve, ErrPolicy::Clear}) {
      int clears = 0;
      FakeRt rt;
      rt.clears = &clears;
      rt.storage = dev;
      rt.malloc_err = c.malloc_err;
      rt.upload_err = c.upload_err;
      rt.zero_err = c.zero_err;
      const OpResult r = run_buf_op(rt, c.op, policy);
      W6R8_REQUIRE(r.threw_call_error && !r.threw_other && r.code == c.code);
      W6R8_REQUIRE(std::strcmp(r.what, c.what) == 0);
      W6R8_REQUIRE(clears == (policy == ErrPolicy::Preserve ? 0 : 1));
    }
  }
  for (int op = 0; op < 3; ++op) {  // success: no throw, 0 clears under either policy
    for (const ErrPolicy policy : {ErrPolicy::Preserve, ErrPolicy::Clear}) {
      int clears = 0;
      FakeRt rt;
      rt.clears = &clears;
      rt.storage = dev;
      const OpResult r = run_buf_op(rt, op, policy);
      W6R8_REQUIRE(!r.threw_call_error && !r.threw_other && clears == 0);
    }
  }
  // The message is truncated into the fixed buffer (always NUL-terminated); null parts are skipped.
  std::vector<char> long_where(400u, 'w');
  long_where.back() = '\0';
  const w6chk::CallError<int> trunc(long_where.data(), "x", 9);
  W6R8_REQUIRE(std::strlen(trunc.what()) == 255u && trunc.code == 9);
  const w6chk::CallError<int> nulls(nullptr, nullptr, 3);
  W6R8_REQUIRE(std::strcmp(nulls.what(), ": ") == 0 && nulls.code == 3);
  return true;
}

// ---- Major 2: the Auto fallback performs zero heap allocations under host OOM ----------------------------------------
inline bool test_frt1_fallback_under_host_oom() {
  int releases = 0, warns = 0;
  char why[128] = {};
  auto release = [&] { ++releases; };
  auto warn = [&](const char* w) {
    ++warns;
    copy_cstr(why, sizeof(why), w);
  };
  // Built before the OOM window; copying a std::runtime_error is non-allocating (shared message).
  const std::runtime_error pre(
      "cudaMalloc(frt1 p4): fake out of memory (longer than any SSO buffer)");
  auto guarded = [&](Tri mode, auto&& build, bool& escaped_bad_alloc, bool& escaped_other) {
    bool ret = true;
    escaped_bad_alloc = escaped_other = false;
    w6r3_alloc::sustained() = true;
    try {
      ret = w6frt1::build_or_fallback(mode, build, release, warn);
    } catch (const std::bad_alloc&) {
      escaped_bad_alloc = true;
    } catch (...) {
      escaped_other = true;
    }
    w6r3_alloc::sustained() = false;
    return ret;
  };
  bool bad = false, other = false;
  // Auto, std::exception (copied from `pre`): release + warning with e.what() + false.
  W6R8_REQUIRE(!guarded(Tri::Auto, [&] { throw pre; }, bad, other) && !bad && !other);
  W6R8_REQUIRE(releases == 1 && warns == 1 && std::strcmp(why, pre.what()) == 0);
  // Auto, the build itself hits the host OOM (std::bad_alloc is a std::exception): handled, never escapes.
  auto host_oom = [] { ::operator delete(::operator new(64u)); };  // a direct call: never elided
  W6R8_REQUIRE(!guarded(Tri::Auto, host_oom, bad, other) && !bad && !other);
  W6R8_REQUIRE(releases == 2 && warns == 2 && std::strcmp(why, std::bad_alloc().what()) == 0);
  // Auto, a non-std exception (catch (...)): literal diagnostic.
  W6R8_REQUIRE(!guarded(Tri::Auto, [] { throw 7; }, bad, other) && !bad && !other);
  W6R8_REQUIRE(releases == 3 && warns == 3 && std::strcmp(why, "unknown exception") == 0);
  // Auto through the Clear checker: the error is cleared exactly once, then released.
  unsigned char dev[16] = {};
  int clears = 0;
  FakeRt rt;
  rt.clears = &clears;
  rt.storage = dev;
  rt.malloc_err = kFakeOom;
  auto cuda_build = [&](ErrPolicy p) {
    return [&rt, p] { (void)w6chk::device_alloc(rt, 64u, p); };
  };
  W6R8_REQUIRE(!guarded(Tri::Auto, cuda_build(ErrPolicy::Clear), bad, other) && !bad && !other);
  W6R8_REQUIRE(releases == 4 && warns == 4 && clears == 1 &&
               std::strcmp(why, "cudaMalloc: fake cuda error") == 0);
  // On: the original exception is rethrown unchanged (type, code, message), 0 release, 0 warning, 0 clears.
  clears = 0;
  int code = 0;
  w6r3_alloc::sustained() = true;
  try {
    (void)w6frt1::build_or_fallback(Tri::On, cuda_build(ErrPolicy::Preserve), release, warn);
  } catch (const w6chk::CallError<int>& e) {
    code = e.code;
  } catch (...) {
    code = -1;
  }
  w6r3_alloc::sustained() = false;
  W6R8_REQUIRE(code == kFakeOom && clears == 0 && releases == 4 && warns == 4);
  int thrown = 0;
  w6r3_alloc::sustained() = true;
  try {
    (void)w6frt1::build_or_fallback(Tri::On, [] { throw 7; }, release, warn);
  } catch (int v) {
    thrown = v;
  } catch (...) {
    thrown = -1;
  }
  w6r3_alloc::sustained() = false;
  W6R8_REQUIRE(thrown == 7 && releases == 4 && warns == 4);
  // The production 3-argument overload (stderr warning) under host OOM: release + false, nothing escapes.
  bool escaped = false, ret = true;
  w6r3_alloc::sustained() = true;
  try {
    ret = w6frt1::build_or_fallback(Tri::Auto, [&] { throw pre; }, release);
  } catch (...) {
    escaped = true;
  }
  w6r3_alloc::sustained() = false;
  W6R8_REQUIRE(!escaped && !ret && releases == 5 && warns == 4);
  return true;
}

inline bool run_all_wave6_r8_tests() {
  return test_buffer_checker_preserves_cuda_error() && test_frt1_fallback_under_host_oom();
}

#undef W6R8_REQUIRE

}  // namespace w6r8_test
