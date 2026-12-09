// Backend-generic scope of one public C ABI engine invocation (plain C++, CPU-testable with a fake device API and a
// fake profiler): binds `prof` (may be null) as this thread's active profiler, then selects `dev`; on every exit it
// unbinds, then restores the caller's device (`w6guard::ScopedDevice`). `finish()` is the checked success-path
// device restore: call it right before returning success. CUDA instantiation: `erallm::EngineEntry`.
// `run_latched` / `run_reset`: the corruption-latch ordering of public steps / reset around that restore.
#pragma once

#include "wave6_guard.h"
#include "wave6_profile_core.h"

namespace w6entry {

template <class DevApi, class P>
class EntryScope {
 public:
  EntryScope(int dev, P* prof, const char* what) : bind_(prof) { dev_.enter(dev, what); }
  EntryScope(const EntryScope&) = delete;
  EntryScope& operator=(const EntryScope&) = delete;
  void finish() { dev_.finish(); }

 private:
  w6guard::ScopedDevice<DevApi>
      dev_;  // declared first, destroyed last: device restored after the unbind
  w6prof::ScopedBind<P> bind_;
};

// One latched public engine step: entry (device + profiler) -> `step(latch)` (the engine arms `latch` right after its
// whole-input validation and performs every write and the public readback) -> `entry.finish()` (checked restore of
// the caller's device) -> disarm. The latch stays armed THROUGH the device restore, so a failed restore after a
// successful mutation leaves `corrupted` latched and every later step requires `reset()`.
template <class DevApi, class P, class Step>
void run_latched(bool& corrupted, int dev, P* prof, const char* what, Step&& step) {
  EntryScope<DevApi, P> entry(dev, prof, what);
  w6guard::CorruptOnUnwind latch(corrupted);
  step(latch);
  entry.finish();
  latch.disarm();
}

// Full reset: `corrupted` is latched before the entry's first device / profiler call and cleared ONLY after both
// `body()` (the reset proper, ending with its final stream synchronization) and `entry.finish()` (the caller's device
// restore) succeeded; any failure, including the restore, leaves the engine latched.
template <class DevApi, class P, class Body>
void run_reset(bool& corrupted, int dev, P* prof, const char* what, Body&& body) {
  corrupted = true;
  EntryScope<DevApi, P> entry(dev, prof, what);
  body();
  entry.finish();
  corrupted = false;  // the ONLY clear point
}

}  // namespace w6entry
