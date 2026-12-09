// Wave 6C fork / join unwind guard (portable, CPU-tested; no CUDA include). A `DrainGuard` is armed right after a
// side-stream fork and disarmed only after the matching join succeeded. If anything throws (or returns early) in
// between, the destructor runs the injected drain once (`SideSync`: `cudaStreamSynchronize(side.s)`), so no
// side-stream kernel is still in flight when the unwind reaches `reset()` or the engine teardown. The drain must be
// `noexcept`; the destructor never throws and ignores the drain's return value. A drain that must keep its status
// (`SideSync`) records it into a `DrainErrorSlot` (first failure sticky); the next `reset()` takes it and reports it
// ahead of its own live sync status (`pick_reset_status`).
#pragma once

#include <type_traits>
#include <utility>

namespace w6c {

// Sticky first-failure status slot (`Code{}` == ok, e.g. cudaSuccess == 0). No allocation, never throws.
template <class Code>
struct DrainErrorSlot {
  Code first{};

  void record(Code e) noexcept {
    if (e != Code{} && first == Code{}) first = e;  // keep the FIRST failed drain
  }
  // Returns the stored status and clears the slot, so one failed unwind drain fails exactly one reset.
  Code take() noexcept {
    const Code e = first;
    first = Code{};
    return e;
  }
};

// Status a reset reports after its live side-stream sync: a recorded unwind-drain failure wins over the live status
// (the first failure is preserved even if the later sync succeeded); otherwise the live status.
template <class Code>
struct ResetStatus {
  Code err;
  bool from_unwind;  // true: `err` is the recorded unwind-drain failure
};
template <class Code>
constexpr ResetStatus<Code> pick_reset_status(Code prior, Code live) noexcept {
  return (prior != Code{}) ? ResetStatus<Code>{prior, true} : ResetStatus<Code>{live, false};
}

template <class Drain>
class DrainGuard {
  static_assert(std::is_nothrow_invocable_v<Drain&>,
                "the drain runs during unwinding and must be noexcept");

 public:
  explicit DrainGuard(Drain drain) noexcept(std::is_nothrow_move_constructible_v<Drain>)
      : drain_(std::move(drain)) {}
  DrainGuard(const DrainGuard&) = delete;
  DrainGuard& operator=(const DrainGuard&) = delete;
  DrainGuard(DrainGuard&&) = delete;
  DrainGuard& operator=(DrainGuard&&) = delete;
  ~DrainGuard() {
    if (armed_) (void)drain_();
  }

  void arm() noexcept { armed_ = true; }
  void disarm() noexcept { armed_ = false; }
  bool armed() const noexcept { return armed_; }

 private:
  Drain drain_;
  bool armed_ = false;  // constructed disarmed: `arm()` only once the fork has been enqueued
};

}  // namespace w6c
