// Wave 6 engine-state scope guards (plain C++, CPU-testable).
// `CorruptOnUnwind`: between `arm()` and `disarm()` the main recurrent state may be partially advanced while `pos`
// still names the old token, so ANY exit (exception or early return) latches `engine_corrupted`; every public
// decode / verify / prefill / snapshot entry rejects a latched engine until `reset()` (no silent retry).
// `RestoreOnExit`: checked explicit restores on the success path; a still-armed guard restores on unwind. Any failed
// restoration latches `engine_corrupted` (explicit ones also throw), so it is never hidden.
#pragma once

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace w6guard {

class CorruptOnUnwind {
 public:
  explicit CorruptOnUnwind(bool& corrupted) : corrupted_(corrupted) {}
  ~CorruptOnUnwind() {
    if (armed_) corrupted_ = true;
  }
  CorruptOnUnwind(const CorruptOnUnwind&) = delete;
  CorruptOnUnwind& operator=(const CorruptOnUnwind&) = delete;
  void arm() { armed_ = true; }
  void disarm() { armed_ = false; }
  bool armed() const { return armed_; }

 private:
  bool& corrupted_;
  bool armed_ = false;
};

// `restore()` returns true on success (or throws). Checked success-path restores: `run_now()` (stays armed, e.g.
// between audit phases) and `finish()` (final restore, then disarmed). Both latch `corrupted` and THROW on a false
// or throwing restore. The destructor restores only while still armed, i.e. on unwind / early exit; that
// non-throwing restore latches `corrupted` on failure and never escapes.
template <class Restore>
class RestoreOnExit {
 public:
  RestoreOnExit(bool& corrupted, Restore restore)
      : corrupted_(corrupted), restore_(std::move(restore)) {}
  ~RestoreOnExit() {
    if (armed_) run_noexcept();
  }
  RestoreOnExit(const RestoreOnExit&) = delete;
  RestoreOnExit& operator=(const RestoreOnExit&) = delete;
  void run_now() {
    bool ok = false;
    try {
      ok = restore_();
    } catch (...) {
      corrupted_ = true;
      armed_ =
          false;  // the failed restore is reported once; the destructor must not retry it silently
      throw;
    }
    if (!ok) {
      corrupted_ = true;
      armed_ = false;
      throw std::runtime_error(
          "engine state restore failed; engine_corrupted latched, reset() required");
    }
  }
  void finish() {
    run_now();
    armed_ = false;
  }
  bool armed() const { return armed_; }

 private:
  void run_noexcept() noexcept {
    try {
      if (!restore_()) corrupted_ = true;
    } catch (...) {
      corrupted_ = true;
    }
  }
  bool& corrupted_;
  Restore restore_;
  bool armed_ = true;
};

template <class Restore>
RestoreOnExit<Restore> make_restore_on_exit(bool& corrupted, Restore restore) {
  return RestoreOnExit<Restore>(corrupted, std::move(restore));
}

// Set when a `ScopedDevice` failed to restore the caller's device while unwinding; `erallm::write_c_err` consumes it
// (appends it to the reported error and clears it on every call, even with a null / zero-capacity buffer), so even
// the unwind-path restore failure is never silent and never leaks into a later error on the same thread.
inline bool& tl_device_restore_failed() {
  thread_local bool failed = false;
  return failed;
}

// The C ABI error formatter behind `erallm::write_c_err` (allocation-free, noexcept). The thread-local restore-failure
// flag is consumed FIRST, before the null / zero-capacity early return.
inline void format_c_err(char* err_buf, size_t err_cap, const char* msg) noexcept {
  const bool restore_failed = tl_device_restore_failed();
  tl_device_restore_failed() = false;
  if (err_buf == nullptr || err_cap == 0u) return;
  if (msg == nullptr) {
    err_buf[0] = '\0';
    return;
  }
  const size_t max_copy = err_cap - 1u;
  const size_t len = std::strlen(msg);
  size_t n = (len < max_copy) ? len : max_copy;
  if (n > 0u) std::memcpy(err_buf, msg, n);
  if (restore_failed) {  // the entry's unwind could not restore the caller's device
    static constexpr char kSuffix[] = "; restoring the caller's CUDA device also failed";
    const size_t m = (sizeof(kSuffix) - 1u < max_copy - n) ? sizeof(kSuffix) - 1u : max_copy - n;
    std::memcpy(err_buf + n, kSuffix, m);
    n += m;
  }
  err_buf[n] = '\0';
}

// Device selection scope of one public C ABI entry. `Api`: `static int get(int*)`, `static int set(int)`,
// `static const char* err_str(int)`; 0 = success. `enter(dev)` saves the caller's current device and selects `dev`
// (no set when already current); every failure throws. On exit the scope VERIFIES the current device and re-selects
// the saved one whenever it differs (or cannot be queried), even when `enter` selected nothing: an inner nested
// A -> B scope that failed to restore A is repaired by the outer A scope itself. A failed exit query is NEVER masked
// by a successful repair: the set still runs (best effort), but the exit reports the query's error. `finish()` is
// the checked success-path restore (throws); `finish_status()` returns that same code instead (0 = verified); a
// still-entered scope restores on unwind (non-throwing; failure -> `tl_device_restore_failed`). Nested A -> B -> A
// entries therefore always hand the caller back its own device.
template <class Api>
class ScopedDevice {
 public:
  ScopedDevice() = default;
  ~ScopedDevice() {
    if (entered_ && restore_saved() != 0) tl_device_restore_failed() = true;
  }
  ScopedDevice(const ScopedDevice&) = delete;
  ScopedDevice& operator=(const ScopedDevice&) = delete;
  void enter(int dev, const char* what) {
    if (entered_) throw std::logic_error(std::string(what) + ": device scope entered twice");
    tl_device_restore_failed() = false;
    int cur = -1;
    const int ge = Api::get(&cur);
    if (ge != 0)
      throw std::runtime_error(std::string(what) + ": cudaGetDevice failed: " + Api::err_str(ge));
    if (cur != dev) {
      const int se = Api::set(dev);
      if (se != 0)
        throw std::runtime_error(std::string(what) + ": cudaSetDevice failed: " + Api::err_str(se));
    }
    prev_ = cur;
    entered_ = true;
  }
  int finish_status() noexcept {
    if (!entered_) return 0;
    entered_ = false;  // reported once: the destructor never retries a failed checked restore
    return restore_saved();
  }
  void finish() {
    const int e = finish_status();
    if (e != 0)
      throw std::runtime_error(
          std::string("verifying / restoring the caller's CUDA device failed: ") + Api::err_str(e));
  }
  bool entered() const { return entered_; }

 private:
  // 0 ONLY when `get` succeeded and either reported the saved device (no set) or the re-selecting set succeeded.
  // A failed `get` still attempts the repairing set, but its error is returned even when that set succeeds;
  // otherwise the failing set's code.
  int restore_saved() noexcept {
    int cur = -1;
    const int ge = Api::get(&cur);
    if (ge == 0 && cur == prev_) return 0;
    const int se = Api::set(prev_);
    return (ge != 0) ? ge : se;
  }
  int prev_ = -1;
  bool entered_ = false;
};

}  // namespace w6guard
