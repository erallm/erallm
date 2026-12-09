// Wave 6C prefill side stream: runs the shared expert concurrently with the routed MoE (fork after the MLP HC,
// join before `moe_sum`). Pure scheduling: every kernel, buffer and argument is unchanged and the two branches touch
// disjoint arena ranges (`compute_prefill_arena_layout` keeps `sg / su / smid / sd` outside the routed slabs), so the
// prefill stays bit-identical. Created after `compute_stream`, destroyed before it, inside the engine's device scope.
// Lifecycle: every fork is covered by a `SideDrainGuard` (drains `s` if the join is never reached and records a
// failed drain in `unwind_drain_err`), `reset()` syncs `s` next to `compute_stream` and fails fast on the recorded
// unwind failure first, else on its live sync, and `destroy()` drains `s` before releasing any handle.
#pragma once

// clang-format off
#include "wave6c_drain_guard.h"

#include <cuda_runtime.h>
// clang-format on

namespace w6c {

struct SideStream {
  cudaStream_t s = nullptr;
  cudaEvent_t fork = nullptr;
  cudaEvent_t join = nullptr;
  // First failed unwind drain (`SideSync` from a still-armed `SideDrainGuard`); consumed by the next `reset()`.
  DrainErrorSlot<cudaError_t> unwind_drain_err{};

  // All-or-nothing: on any failure the already created handles are released and the error is returned.
  cudaError_t init() noexcept {
    if (s != nullptr) return cudaErrorInvalidValue;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err == cudaSuccess) err = cudaEventCreateWithFlags(&fork, cudaEventDisableTiming);
    if (err == cudaSuccess) err = cudaEventCreateWithFlags(&join, cudaEventDisableTiming);
    if (err != cudaSuccess) destroy();
    return err;
  }

  // Waits for every kernel queued on `s` (no-op before `init()` / after `destroy()`).
  cudaError_t sync() noexcept { return (s != nullptr) ? cudaStreamSynchronize(s) : cudaSuccess; }

  // Unwind drain: syncs `s` and keeps the first failure (never throws; the unwind carries the original error).
  void record_unwind_drain() noexcept { unwind_drain_err.record(sync()); }

  // Returns the recorded unwind-drain failure (cudaSuccess if none) and clears it.
  cudaError_t take_unwind_drain_err() noexcept { return unwind_drain_err.take(); }

  // Drains `s` first (best effort: teardown cannot report), so no in-flight side kernel outlives its buffers.
  void destroy() noexcept {
    (void)sync();
    if (join != nullptr) (void)cudaEventDestroy(join);
    if (fork != nullptr) (void)cudaEventDestroy(fork);
    if (s != nullptr) (void)cudaStreamDestroy(s);
    join = nullptr;
    fork = nullptr;
    s = nullptr;
    unwind_drain_err = DrainErrorSlot<cudaError_t>{};
  }

  // `side` waits for all work queued so far on `main`.
  cudaError_t fork_from(cudaStream_t main) noexcept {
    cudaError_t err = cudaEventRecord(fork, main);
    return (err == cudaSuccess) ? cudaStreamWaitEvent(s, fork, 0) : err;
  }

  // `main` waits for all work queued so far on `side`.
  cudaError_t join_into(cudaStream_t main) noexcept {
    cudaError_t err = cudaEventRecord(join, s);
    return (err == cudaSuccess) ? cudaStreamWaitEvent(main, join, 0) : err;
  }
};

// Drain callback of `SideDrainGuard`: synchronizes the side stream it points at and records a failed drain.
struct SideSync {
  SideStream* side;
  void operator()() const noexcept { side->record_unwind_drain(); }
};

// Usage: `SideDrainGuard g{SideSync{&side}};`, then `chk(fork_from); g.arm();`, side work, `chk(join_into); g.disarm();`.
using SideDrainGuard = DrainGuard<SideSync>;

}  // namespace w6c
