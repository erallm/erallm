// FRT1-g128 draft `lm_head` activation policy (plain C++, CPU-testable). `ERALLM_CUDA_FRT1_DRAFT` is parsed ONCE per
// create by the host-only preflight (`w6pre::read_init_env`, `w6env::Tri`) and stored on the engine; the FRT1 init
// (`init_frt1_draft_state`) receives that resolved mode and never reads the env again.
//   Auto (unset / ""): FRT1 is built when the config is eligible; an ineligible config skips it (exact draft head).
//                      A build / allocation failure releases the partial FRT1 state, prints one stderr diagnostic
//                      and keeps the exact draft head.
//   Off ("0"):         FRT1 is never built.
//   On ("1"):          an ineligible config fails create in the host preflight (before the deferred drain, 0 device
//                      calls); a build / allocation / CUDA failure in the FRT1 init is rethrown unchanged and fails
//                      create (its `DeviceBuf` ops use `w6chk::ErrPolicy::Preserve`, so the calling thread's CUDA
//                      error is never cleared; FRT1 is never silently disabled).
#pragma once

// clang-format off
#include "wave6_cuda_check.h"
#include "wave6_env.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
// clang-format on

namespace w6frt1 {

constexpr const char* kEnvFrt1Draft = "ERALLM_CUDA_FRT1_DRAFT";
constexpr int32_t kRequiredLmRate =
    96;  // the FRT1 builder reads the rate-96 STQ trellis of `language_model.lm_head`
constexpr uint32_t kMaxVocab =
    1048576u;  // == frt1::MAX_SUPPORTED_VOCAB (static_assert in decode_frt1_draft.cu)

// Empty when FRT1 can run on this config, else the reason it cannot.
inline std::string ineligible_reason(bool mtp_active, int32_t lm_rate_n, uint32_t d, uint32_t vocab,
                                     uint32_t max_vocab, bool lm_bytes_ok) {
  if (!mtp_active) return "the MTP head is inactive (no MTP weights or ERALLM_CUDA_MTP=0)";
  if (lm_rate_n <= 0) {  // `w6pre::kNonStqRate`: affine-8b / raw BF16 lm_head (Recipe B)
    return "language_model.lm_head is not trellis-w15 STQ (affine / BF16 lm_head)";
  }
  if (lm_rate_n != kRequiredLmRate) {
    return "language_model.lm_head STQ rate is " + std::to_string(lm_rate_n) + " (FRT1 needs " +
           std::to_string(kRequiredLmRate) + ")";
  }
  if (d == 0u || (d % 128u) != 0u)
    return "hidden_size " + std::to_string(d) + " is not a positive multiple of 128";
  if (vocab == 0u || (vocab % 128u) != 0u || vocab > max_vocab) {
    return "vocab_size " + std::to_string(vocab) +
           " is not a positive multiple of 128 <= " + std::to_string(max_vocab);
  }
  if (!lm_bytes_ok)
    return "language_model.lm_head trellis / suh / svh sizes do not match the rate-96 layout";
  return std::string();
}

// Whether FRT1 is to be built: Off -> false; eligible -> true; Auto + ineligible -> false; On + ineligible -> throws.
inline bool should_build(w6env::Tri mode, const std::string& reason) {
  if (mode == w6env::Tri::Off) return false;
  if (reason.empty()) return true;
  if (mode == w6env::Tri::On)
    throw std::runtime_error(std::string(kEnvFrt1Draft) + "=1 but FRT1 cannot run: " + reason);
  return false;
}

// The default Auto fallback diagnostic: one stderr line, no heap allocation.
inline void warn_fallback_stderr(const char* why) noexcept {
  std::fprintf(
      stderr, "[erallm-cuda] warning: FRT1 draft init failed (%s); using the exact draft lm_head\n",
      why);
}

// Runs `build` (it commits the FRT1 state only on success). On: any failure is rethrown unchanged (`throw;`, so a
// `CudaCallError` keeps its type and code). Auto: `release()` drops the partial state, `warn(why)` reports the failure
// and false selects the exact draft head. The Auto path performs zero heap allocations (`why` is the caught
// exception's `what()` or a literal), so host memory pressure can never skip `release()` or escape as bad_alloc.
template <class Build, class Release, class Warn>
inline bool build_or_fallback(w6env::Tri mode, Build&& build, Release&& release, Warn&& warn) {
  try {
    build();
    return true;
  } catch (const std::exception& e) {
    if (mode == w6env::Tri::On) throw;
    release();
    warn(e.what());
    return false;
  } catch (...) {
    if (mode == w6env::Tri::On) throw;
    release();
    warn("unknown exception");
    return false;
  }
}

template <class Build, class Release>
inline bool build_or_fallback(w6env::Tri mode, Build&& build, Release&& release) {
  return build_or_fallback(mode, build, release, warn_fallback_stderr);
}

// The three `language_model.lm_head` tensors the FRT1 builder reads.
template <class View>
struct LmHeadViews {
  const View* tr = nullptr;
  const View* su = nullptr;
  const View* sv = nullptr;
};

// Looks the three tensors up in `idx` (every `has` / `get` builds a `std::string` key, so this may allocate; it runs
// only inside `init_or_fallback`) and returns whether all exist with data and the rate-96 byte sizes.
template <class Idx, class View>
inline bool lookup_lm_head(const Idx& idx, uint32_t d, uint32_t vocab, LmHeadViews<View>& out) {
  const char* const kTr = "language_model.lm_head.trellis";
  const char* const kSu = "language_model.lm_head.suh";
  const char* const kSv = "language_model.lm_head.svh";
  if (!idx.has(kTr) || !idx.has(kSu) || !idx.has(kSv)) return false;
  out.tr = &idx.get(kTr);
  out.su = &idx.get(kSu);
  out.sv = &idx.get(kSv);
  const size_t tr_bytes =
      static_cast<size_t>(d >> 4u) * static_cast<size_t>(vocab >> 4u) * 48u * sizeof(uint32_t);
  return out.tr->data != nullptr && out.su->data != nullptr && out.sv->data != nullptr &&
         out.tr->nbytes == tr_bytes &&
         out.su->nbytes == static_cast<size_t>(d) * sizeof(uint16_t) &&
         out.sv->nbytes == static_cast<size_t>(vocab) * sizeof(uint16_t);
}

// The whole FRT1 init behind ONE `build_or_fallback` guard: `eligible()` (every tensor lookup + `ineligible_reason`)
// and `build()` both run inside it, so a host OOM in a lookup or in composing the reason is an Auto fallback, never an
// escape from engine create. Off: false, nothing runs. Auto + ineligible: quiet false (no release, no warning).
// On + ineligible: `should_build` throws, rethrown unchanged (the preflight already rejected it). A build / lookup
// failure in Auto runs the production release, `state.reset()` ONLY: it never clears the calling thread's CUDA error
// (a `DeviceBuf` failure was already consumed once by its Clear checker; a host-only failure must leave any unrelated
// pending error intact), then `warn(why)` and false.
template <class State, class Eligible, class Build, class Warn>
inline bool init_or_fallback(w6env::Tri mode, State& state, Eligible&& eligible, Build&& build,
                             Warn&& warn) {
  if (mode == w6env::Tri::Off) return false;
  bool built = false;
  (void)build_or_fallback(
      mode,
      [&] {
        if (!should_build(mode, eligible())) return;
        build();
        built = true;
      },
      [&state]() noexcept { state.reset(); }, warn);
  return built;
}

template <class State, class Eligible, class Build>
inline bool init_or_fallback(w6env::Tri mode, State& state, Eligible&& eligible, Build&& build) {
  return init_or_fallback(mode, state, eligible, build, warn_fallback_stderr);
}

// The FRT1 draft readout (`run_mtp_draft_lm_head`) under the resolved mode; `check(code, policy)` is `chk_cuda` in
// production. On: the readout runs under `ErrPolicy::Preserve` (the calling thread's CUDA error stays set) and ANY
// failure latches `engine_corrupted` BEFORE the original exception is rethrown unchanged (`throw;`, a `CudaCallError`
// keeps its type, message and code), so `mtpc::isolate_mtp_maintenance` rethrows it even when the pin fence's cleanup
// sync succeeds: an explicit FRT1 readout failure is never a zero-draft commit. Auto / Off: the default Clear check;
// a failure stays isolatable (0 drafts while the engine is intact).
template <class Launch, class Check>
inline void run_readout(w6env::Tri mode, bool& engine_corrupted, Launch&& launch, Check&& check) {
  if (mode != w6env::Tri::On) {
    check(launch(), w6chk::ErrPolicy::Clear);
    return;
  }
  try {
    check(launch(), w6chk::ErrPolicy::Preserve);
  } catch (...) {
    engine_corrupted = true;
    throw;
  }
}

// The FRT1 readout launch chain (`q4spec::launch_frt1_draft_readout`): runs each `launch` in order and checks it
// with `peek` (`cudaPeekAtLastError` in production, which never consumes the error), stopping at the first failure,
// whose code it returns. Nothing in the chain clears the calling thread's CUDA error: the single `run_readout` check
// decides (Auto / Off: Clear, exactly one consume; explicit On: Preserve, zero consumes).
template <class Code, class Peek, class... Launch>
inline Code launch_chain(Code ok, Peek&& peek, Launch&&... launch) {
  Code err = ok;
  (void)(((void)launch(), (err = peek()) == ok) && ...);
  return err;
}

// The step's draft came from an explicit ERALLM_CUDA_FRT1_DRAFT=1 readout (eager body or a replayed graph that
// captured it): its readback / completion stages latch corruption and preserve the CUDA error (`mtpc::readback_stage`).
inline bool readout_explicit(w6env::Tri mode, bool frt1_ready) {
  return frt1_ready && mode == w6env::Tri::On;
}

// Host-only preflight of the public MTP draft entries (`erallm_cuda_spec_commit_and_draft`,
// `erallm_cuda_mtp_draft_initial`), run BEFORE their device entry (`enter()`) and before any engine state mutation. A
// call that may run an explicit ERALLM_CUDA_FRT1_DRAFT=1 readout (`draft_may_preserve`: a superset of every inner
// `readout_explicit` step of that call) provisions the calling thread's preserved-error slot first (`provision()`,
// `w6chk::provision_slot`): its `std::bad_alloc` escapes with 0 device calls and the engine untouched, and every inner
// Preserve site then finds the slot (`w6chk::require_slot`) and records without allocating.
// A corrupted engine fails its call first (no provisioning).
inline bool draft_may_preserve(bool corrupted, w6env::Tri mode, bool frt1_ready, bool mtp_live,
                               size_t want_drafts) {
  return !corrupted && want_drafts > 0u && mtp_live && readout_explicit(mode, frt1_ready);
}
template <class Provision, class Enter>
inline void preflight_then_enter(bool may_preserve, Provision&& provision, Enter&& enter) {
  if (may_preserve) provision();
  enter();
}

}  // namespace w6frt1
