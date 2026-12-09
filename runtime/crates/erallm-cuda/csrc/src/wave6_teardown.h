// Device-verified engine teardown (plain C++, CPU-testable with a fake device API and a fake engine).
// An engine owns device resources (graphs, events, streams, buffers) whose destructors must run with the engine's
// own device selected. `delete_on_device` deletes only after that device was selected; when the selection fails it
// deletes NOTHING, and the caller retains the object in a `DeferredTeardown` queue (ownership kept, never freed on the
// wrong GPU, never dropped silently). Deletion and the caller-device restore after it are reported SEPARATELY
// (`DrainStep`): a drain unlinks a deleted object exactly once and stops at the first failed restore. A create drains
// only after its whole 0-GPU validation (`drain_or_throw`) and FAILS on such a restore error, so it never adopts the
// device a teardown left behind as its caller's device. Objects still blocked at process exit stay owned by the queue.
// A create owns its new object through `UnwindDeleter` + `dispose_on_unwind`, so a failed create also frees it only on
// its own device (or queues it).
#pragma once

// clang-format off
#include "wave6_guard.h"

#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
// clang-format on

namespace w6teardown {

// `deleted`: the object is gone. `restore_err`: 0, or the device API error of the caller-device verification /
// restore after the deletion (the caller's device may now be wrong).
struct DrainStep {
  bool deleted = false;
  int restore_err = 0;
};

// Deletes `p` with `dev` selected (when `needs_device`), then verifies / restores the caller's device. Returns
// `{false, 0}` WITHOUT deleting when `dev` cannot be selected. `report(const char*)` must not throw.
template <class DevApi, class T, class Report>
DrainStep delete_on_device(T* p, int dev, bool needs_device, const char* what,
                           Report&& report) noexcept {
  w6guard::ScopedDevice<DevApi> scope;
  if (needs_device) {
    try {
      scope.enter(dev, what);
    } catch (const std::exception& e) {
      report(e.what());
      return DrainStep{};
    } catch (...) {
      report("device selection failed");
      return DrainStep{};
    }
  }
  delete p;
  DrainStep step;
  step.deleted = true;
  step.restore_err = scope.finish_status();
  if (step.restore_err != 0)
    report("engine deleted, but verifying / restoring the caller's CUDA device failed");
  return step;
}

struct DrainResult {
  size_t destroyed = 0u;
  int restore_err =
      0;  // != 0: the drain stopped after a teardown whose caller-device restore failed
};

// Mutex-protected intrusive queue (link member `Next`, so `retain` never allocates) of objects whose teardown is
// deferred until their owning device can be verified. `drain(teardown)` runs the non-throwing
// `teardown(p) -> DrainStep` on the retained objects under the lock: a deleted object is unlinked exactly once, a
// still-blocked one stays in place, and the drain STOPS right after a step with a restore error (no further device
// work on a possibly wrong caller device). Concurrent drains / retains serialize, so no object is torn down twice.
// `teardown` must not touch the queue.
template <class T, T* T::* Next>
class DeferredTeardown {
 public:
  DeferredTeardown() = default;
  DeferredTeardown(const DeferredTeardown&) = delete;
  DeferredTeardown& operator=(const DeferredTeardown&) = delete;

  void retain(T* p) {
    std::lock_guard<std::mutex> lk(mu_);
    p->*Next = head_;
    head_ = p;
    ++pending_;
  }

  template <class F>
  DrainResult drain(F&& teardown) {
    static_assert(noexcept(teardown(static_cast<T*>(nullptr))), "teardown must be noexcept");
    std::lock_guard<std::mutex> lk(mu_);
    DrainResult r;
    T** link = &head_;
    while (*link != nullptr) {
      T* p = *link;
      T* next = p->*Next;
      const DrainStep step = teardown(p);
      if (step.deleted) {  // `p` is gone: unlink it (once)
        *link = next;
        --pending_;
        ++r.destroyed;
      } else {
        link = &(p->*Next);
      }
      if (step.restore_err != 0) {
        r.restore_err = step.restore_err;
        break;
      }
    }
    return r;
  }

  size_t pending() {
    std::lock_guard<std::mutex> lk(mu_);
    return pending_;
  }

 private:
  std::mutex mu_;
  T* head_ = nullptr;
  size_t pending_ = 0u;
};

// Unwind disposal of an object a create still owns when it fails (an init error, or a `finish()` whose checked
// caller-device restore threw after init had selected the object's device): `teardown(p)` deletes it with its OWN
// device selected (`delete_on_device`); when that device cannot be selected NOTHING is freed and `p` is retained in
// `q` for a later drain (never destroyed on the caller's GPU). A failed caller-device restore after the deletion sets
// `tl_device_restore_failed`, so the create's error reports it; a flag already set before stays set. Never throws:
// the create's own exception always propagates unchanged.
template <class Queue, class T, class Teardown, class Report>
void dispose_on_unwind(T* p, Queue& q, Teardown&& teardown, Report&& report) noexcept {
  if (p == nullptr) return;
  const bool flagged = w6guard::tl_device_restore_failed();
  const DrainStep step = teardown(p);
  if (flagged || step.restore_err != 0) w6guard::tl_device_restore_failed() = true;
  if (step.deleted) return;
  try {
    q.retain(p);
    report(
        "engine device unavailable; teardown deferred (engine retained, nothing freed off-device)");
  } catch (...) {
    report(
        "engine device unavailable and the deferred-teardown queue failed; engine left allocated");
  }
}

// `std::unique_ptr` deleter of a create's object: `Dispose` is a non-throwing `void(T*)` (`dispose_on_unwind`).
template <class T, void (*Dispose)(T*) noexcept>
struct UnwindDeleter {
  void operator()(T* p) const noexcept { Dispose(p); }
};

// The create-path drain: throws (the create fails, reported through its `err_buf`) when a deferred teardown could
// not hand the caller's device back. Call it after ALL 0-GPU validation, right before the first device selection.
template <class DevApi, class Queue, class Teardown>
size_t drain_or_throw(Queue& q, Teardown&& teardown, const char* what) {
  const DrainResult r = q.drain(teardown);
  if (r.restore_err != 0) {
    throw std::runtime_error(std::string(what) +
                             ": deferred engine teardown could not verify / restore the "
                             "caller's CUDA device: " +
                             DevApi::err_str(r.restore_err));
  }
  return r.destroyed;
}

}  // namespace w6teardown
