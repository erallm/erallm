// Wave 6 Astra R14 0-GPU checks (real `w6chk` / `w6frt1` / `w6entry` code, the r10 pending-slot fake, the r3
// replacement `operator new`):
// (1) the saturating thread-token allocator (`w6chk::next_thread_token`): from UINT64_MAX - 1 it issues UINT64_MAX - 1,
// then UINT64_MAX, then saturates at 0 and runs the exhaustion handler on every later call (never issues 0, never
// wraps to 1);
// (2) one outstanding preserved-error record per (engine, thread lifetime) (`w6chk::PreservedCudaTable`): the exact R14
// interleaving on two persistent threads with separate CUDA error slots (A fails, B resets, B fails, A resets, B
// resets) retires only the resetting thread's record and both next healthy readouts succeed; slot provisioning
// (`ensure_slot`) grows storage before the CUDA op; a brand-new owner under host OOM throws `std::bad_alloc` before
// any CUDA op; a provisioned slot records under sustained host OOM with 0 `operator new` calls and the original code.
#pragma once

// clang-format off
#include "test_wave6_r12_ref.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>
// clang-format on

namespace w6r13_test {

#define W6R13_REQUIRE(cond)                                                   \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::printf("      wave6 r13: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                           \
    }                                                                         \
  } while (0)

using w6env::Tri;
using w6r10_test::Readout;
using w6r12_test::FakeOwner;
using w6r12_test::has_rec;
using w6r12_test::Pe;
using w6r8_test::kFakeIllegal;
using w6r8_test::kFakeInval;

inline bool test_thread_token_saturates() {
  int exhausted = 0;
  auto on_exhausted = [&exhausted]() noexcept { ++exhausted; };
  std::atomic<uint64_t> fresh{1u};
  W6R13_REQUIRE(w6chk::next_thread_token(fresh, on_exhausted) == 1u);
  W6R13_REQUIRE(w6chk::next_thread_token(fresh, on_exhausted) == 2u && fresh.load() == 3u &&
                exhausted == 0);
  std::atomic<uint64_t> c{UINT64_MAX - 1u};
  W6R13_REQUIRE(w6chk::next_thread_token(c, on_exhausted) == UINT64_MAX - 1u &&
                c.load() == UINT64_MAX);
  W6R13_REQUIRE(w6chk::next_thread_token(c, on_exhausted) == UINT64_MAX && c.load() == 0u &&
                exhausted == 0);
  W6R13_REQUIRE(w6chk::next_thread_token(c, on_exhausted) == 0u && c.load() == 0u &&
                exhausted == 1);
  W6R13_REQUIRE(w6chk::next_thread_token(c, on_exhausted) == 0u && c.load() == 0u &&
                exhausted == 2);
  W6R13_REQUIRE(w6chk::current_thread_token() != 0u);
  return true;
}

// A persistent thread lifetime (one `current_thread_token()`) running posted steps one at a time; `run` blocks until
// the step finished, so steps on several workers are serialized exactly like engine calls under the session mutex.
class Worker {
 public:
  Worker() : th_([this] { loop(); }) {}
  ~Worker() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
    }
    cv_.notify_all();
    th_.join();
  }
  void run(const std::function<void()>& step) {
    std::unique_lock<std::mutex> lk(m_);
    step_ = &step;
    cv_.notify_all();
    cv_.wait(lk, [this] { return step_ == nullptr; });
  }

 private:
  void loop() {
    std::unique_lock<std::mutex> lk(m_);
    for (;;) {
      cv_.wait(lk, [this] { return stop_ || step_ != nullptr; });
      if (step_ == nullptr) return;
      (*step_)();
      step_ = nullptr;
      cv_.notify_all();
    }
  }
  std::mutex m_;
  std::condition_variable cv_;
  const std::function<void()>* step_ = nullptr;
  bool stop_ = false;
  std::thread th_;
};

// The exact R14 interleaving on ONE engine (`pe`, `corrupted`), threads A and B with their own CUDA error slots.
inline bool test_two_thread_interleaving() {
  Readout ra, rb;
  bool corrupted = false;
  Pe pe;
  Worker a, b;
  uint64_t ta = 0u, tb = 0u;
  int rc = -1;
  a.run([&] {
    ta = w6chk::current_thread_token();
    rc = w6r12_test::readout(Tri::On, corrupted, ra, pe, 1, kFakeInval);
  });
  W6R13_REQUIRE(rc == kFakeInval && corrupted && ra.pending == kFakeInval &&
                ra.clears == 0);  // 1. A fails
  W6R13_REQUIRE(pe.size() == 1u && has_rec(pe, kFakeInval, ta));
  b.run([&] {
    tb = w6chk::current_thread_token();
    rc = w6r12_test::reset(corrupted, rb, pe, 0);
  });
  W6R13_REQUIRE(tb != ta && rc == 0 && !corrupted && rb.peeks == 0 &&
                rb.clears == 0);  // 2. B resets
  W6R13_REQUIRE(pe.size() == 1u && has_rec(pe, kFakeInval, ta) && ra.pending == kFakeInval);
  b.run([&] { rc = w6r12_test::readout(Tri::On, corrupted, rb, pe, 1, kFakeIllegal); });
  W6R13_REQUIRE(rc == kFakeIllegal && corrupted && rb.pending == kFakeIllegal &&
                rb.clears == 0);  // 3. B fails
  W6R13_REQUIRE(pe.size() == 2u && has_rec(pe, kFakeInval, ta) && has_rec(pe, kFakeIllegal, tb));
  const int b_peeks = rb.peeks;
  a.run([&] { rc = w6r12_test::reset(corrupted, ra, pe, 0); });
  W6R13_REQUIRE(rc == 0 && !corrupted && ra.clears == 1 &&
                ra.pending == 0);  // 4. A resets: only A's record
  W6R13_REQUIRE(pe.size() == 1u && pe.lookup(ta) == nullptr && has_rec(pe, kFakeIllegal, tb));
  W6R13_REQUIRE(rb.peeks == b_peeks && rb.clears == 0 && rb.pending == kFakeIllegal);
  a.run([&] { rc = w6r12_test::readout(Tri::On, corrupted, ra, pe, -1, 0); });
  W6R13_REQUIRE(rc == 0 && !corrupted && ra.pending == 0 && ra.clears == 1 && pe.size() == 1u);
  b.run([&] { rc = w6r12_test::reset(corrupted, rb, pe, 0); });
  W6R13_REQUIRE(rc == 0 && !corrupted && rb.clears == 1 && rb.pending == 0 &&
                pe.size() == 0u);  // 5. B resets
  b.run([&] { rc = w6r12_test::readout(Tri::On, corrupted, rb, pe, -1, 0); });
  W6R13_REQUIRE(rc == 0 && !corrupted && rb.pending == 0 && rb.clears == 1 && ra.clears == 1 &&
                pe.size() == 0u);
  return true;
}

// Provisioning: >= 4 initial slots (`initial_cap`, whatever `reserve` granted, no upper bound assumed), `initial_cap`
// distinct live owners without reallocation, same-owner overwrite in place, growth before the record of owner
// `initial_cap + 1`, and an unprovisioned record refused. Owners are sized from the measured `initial_cap`.
inline bool test_slot_provisioning() {
  Pe pe;
  std::vector<std::unique_ptr<FakeOwner>> owners;
  owners.push_back(std::make_unique<FakeOwner>(1u));  // owner token t lives at index t - 1
  auto life = [&owners](uint64_t t) -> const w6chk::ThreadLifetime& {
    return owners[t - 1u]->life;
  };
  W6R13_REQUIRE(pe.capacity() == 0u && !pe.record(life(1u), kFakeInval) &&
                pe.size() == 0u);  // check_rec: terminate
  pe.ensure_slot(life(1u));
  const size_t initial_cap = pe.capacity();
  W6R13_REQUIRE(initial_cap >= Pe::kInitialSlots && pe.size() == 0u);
  owners.reserve(initial_cap + 1u);
  for (uint64_t t = 2u; t <= initial_cap + 1u; ++t)
    owners.push_back(std::make_unique<FakeOwner>(t));
  W6R13_REQUIRE(owners.size() == initial_cap + 1u && pe.capacity() == initial_cap);
  const Pe::Entry* const data = pe.data();
  for (uint64_t t = 1u; t <= initial_cap; ++t) {
    pe.ensure_slot(life(t));
    W6R13_REQUIRE(pe.record(life(t), static_cast<int>(t)));
  }
  W6R13_REQUIRE(pe.size() == initial_cap && pe.capacity() == initial_cap && pe.data() == data);
  pe.ensure_slot(life(3u));  // present: no growth, overwrite in place
  W6R13_REQUIRE(pe.capacity() == initial_cap && pe.record(life(3u), kFakeIllegal) &&
                pe.size() == initial_cap);
  W6R13_REQUIRE(has_rec(pe, kFakeIllegal, 3u) && pe.data() == data);
  const uint64_t next = initial_cap + 1u;
  W6R13_REQUIRE(!pe.record(life(next), kFakeInval));  // full: unprovisioned owner refused
  pe.ensure_slot(life(next));
  W6R13_REQUIRE(pe.capacity() > initial_cap && pe.record(life(next), kFakeInval) &&
                pe.size() == next);
  pe.erase(2u);
  W6R13_REQUIRE(pe.size() == initial_cap && pe.lookup(2u) == nullptr && has_rec(pe, 1, 1u) &&
                has_rec(pe, 4, 4u));
  W6R13_REQUIRE(has_rec(pe, kFakeIllegal, 3u) && has_rec(pe, kFakeInval, next));
  return true;
}

struct SustainedOom {
  SustainedOom() { w6r3_alloc::sustained() = true; }
  ~SustainedOom() { w6r3_alloc::sustained() = false; }
};

inline bool test_record_under_host_oom() {
  {  // (a) brand-new owner, empty table: `ensure_slot` throws std::bad_alloc before ANY CUDA op.
    Readout r;
    bool corrupted = false, bad_alloc = false;
    Pe pe;
    try {
      const SustainedOom oom;
      (void)w6r12_test::readout(Tri::On, corrupted, r, pe, 1, kFakeInval);
    } catch (const std::bad_alloc&) {
      bad_alloc = true;
    }
    W6R13_REQUIRE(bad_alloc && !corrupted && r.launches == 0 && r.peeks == 0 && r.clears == 0 &&
                  r.pending == 0);
    W6R13_REQUIRE(pe.size() == 0u);
  }
  {  // (b) slot provisioned (another owner already recorded), then sustained OOM: the readout failure records with
    // 0 `operator new` calls, no reallocation, and throws the ORIGINAL CUDA code with the error still pending.
    Readout r;
    bool corrupted = false;
    Pe pe;
    const FakeOwner other(w6chk::current_thread_token() + 1000u);
    pe.ensure_slot(other.life);
    W6R13_REQUIRE(pe.record(other.life, kFakeIllegal));
    w6chk::provision_slot(pe);
    const Pe::Entry* const data = pe.data();
    const size_t cap = pe.capacity();
    int rc = -1;
    unsigned long news = 0u;
    {
      const SustainedOom oom;
      const unsigned long before = w6r3_alloc::attempts().load();
      rc = w6r12_test::readout(Tri::On, corrupted, r, pe, 1, kFakeInval);
      news = w6r3_alloc::attempts().load() - before;
    }
    W6R13_REQUIRE(rc == kFakeInval && news == 0u && corrupted && r.pending == kFakeInval &&
                  r.clears == 0);
    W6R13_REQUIRE(pe.size() == 2u && pe.data() == data && pe.capacity() == cap &&
                  has_rec(pe, kFakeInval));
    W6R13_REQUIRE(w6r12_test::reset(corrupted, r, pe, 0) == 0 && !corrupted && r.clears == 1 &&
                  r.pending == 0);
    W6R13_REQUIRE(pe.size() == 1u &&
                  has_rec(pe, kFakeIllegal, w6chk::current_thread_token() + 1000u));
  }
  return true;
}

inline bool run_all_wave6_r13_tests() {
  return test_thread_token_saturates() && test_two_thread_interleaving() &&
         test_slot_provisioning() && test_record_under_host_oom();
}

#undef W6R13_REQUIRE

}  // namespace w6r13_test
