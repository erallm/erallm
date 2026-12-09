// Pure (CUDA-free) MTP chained-draft planning shared by `cuda_engine_mtp_chain.cu` and the CPU tests.
// Draft d1 comes from the committed rows; each chain step s = 1..limit-1 drafts d_{s+1} from the
// single row (d_s, MTP hidden of step s - 1) at
//   kv_base = mtp_kv_len + (s - 1),  rope_base = pos + (s - 1)
// WITHOUT advancing `mtp_kv_len`: speculative KV rows are overwritten by the next commit, so a
// rejected draft never leaves a hole or stale row inside the valid prefix.
#pragma once

// clang-format off
#include "wave6_cuda_check.h"
#include "wave6_profile_core.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>
// clang-format on

namespace erallm {
namespace mtpc {

constexpr uint32_t DEFAULT_MAX_DRAFTS = 2u;
constexpr uint32_t MAX_DRAFTS_CAP = 4u;  // 1 anchor + 4 drafts = 5 <= SPEC_M_MAX (6)

constexpr uint32_t MIN_DRAFTS_CAP = 1u;

// Strict parser for ERALLM_CUDA_MTP_MAX_DRAFTS: unset/"" -> 2, "1".."4" -> value, else 0 (invalid).
// The Rust adapter never re-parses it: it reads this engine's validated cap via `erallm_cuda_mtp_max_drafts`.
inline uint32_t parse_mtp_max_drafts(const char* s) {
  if (s == nullptr || s[0] == '\0') return DEFAULT_MAX_DRAFTS;
  if (s[1] != '\0' || s[0] < static_cast<char>('0' + MIN_DRAFTS_CAP) ||
      s[0] > static_cast<char>('0' + MAX_DRAFTS_CAP)) {
    return 0u;
  }
  return static_cast<uint32_t>(s[0] - '0');
}

// Strict parser for ERALLM_CUDA_MTP_GRAPH: unset/""/"0" -> 0, "1" -> 1, else -1 (invalid).
inline int parse_mtp_graph(const char* s) {
  if (s == nullptr || s[0] == '\0') return 0;
  if (s[1] != '\0' || (s[0] != '0' && s[0] != '1')) return -1;
  return s[0] - '0';
}

// Lenient cap + invalid flag, used only by CPU reference tests; the engine uses `resolve_mtp_env_strict`.
inline uint32_t resolve_mtp_max_drafts(const char* s, bool* invalid) {
  const uint32_t v = parse_mtp_max_drafts(s);
  if (invalid != nullptr) *invalid = (v == 0u);
  return (v == 0u) ? DEFAULT_MAX_DRAFTS : v;
}

// Per-engine MTP env contract, resolved at EVERY engine init (never cached process-wide) and stored on the engine:
// ERALLM_CUDA_MTP_MAX_DRAFTS unset / "" -> 2, "1".."4"; ERALLM_CUDA_MTP_GRAPH unset / "" / "0" -> off, "1" -> on.
// Any other value throws before any CUDA call (no default substitution, no warning-only path).
struct MtpEnvConfig {
  uint32_t max_drafts = DEFAULT_MAX_DRAFTS;
  bool graph = false;
};
inline MtpEnvConfig resolve_mtp_env_strict(const char* drafts_raw, const char* graph_raw) {
  MtpEnvConfig c;
  c.max_drafts = parse_mtp_max_drafts(drafts_raw);
  if (c.max_drafts == 0u) {
    throw std::runtime_error(
        std::string("ERALLM_CUDA_MTP_MAX_DRAFTS must be unset, empty or 1..4 (got \"") +
        drafts_raw + "\")");
  }
  const int g = parse_mtp_graph(graph_raw);
  if (g < 0) {
    throw std::runtime_error(
        std::string("ERALLM_CUDA_MTP_GRAPH must be unset, empty, \"0\" or \"1\" (got \"") +
        graph_raw + "\")");
  }
  c.graph = (g == 1);
  return c;
}
inline MtpEnvConfig read_mtp_env() {
  return resolve_mtp_env_strict(std::getenv("ERALLM_CUDA_MTP_MAX_DRAFTS"),
                                std::getenv("ERALLM_CUDA_MTP_GRAPH"));
}

// Explicit ERALLM_CUDA_MTP_GRAPH=1 whose chain-step capture failed: never degraded to eager; always propagates.
class MtpGraphOptInError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Explicit ERALLM_CUDA_MTP_GRAPH=1 is a validated per-engine request (`mtp_graph_requested`), kept apart from the
// runtime graph state (`mtp_graph_on`). Engine init rejects a request that could never be honored (no silent eager
// run): CUDA graphs off (ERALLM_CUDA_GRAPH=0 or ERALLM_CUDA_PROFILE=1), no active MTP head (no MTP weights or
// ERALLM_CUDA_MTP=0), or ERALLM_CUDA_MTP_MAX_DRAFTS=1 (the graph covers only chain steps 1..max_drafts-1, so a
// one-draft cap never replays it and would run eager forever).
inline void check_mtp_graph_request(bool requested, bool cuda_graphs, bool profiling,
                                    bool mtp_active, uint32_t max_drafts) {
  if (!requested) return;
  const char* why = profiling      ? "ERALLM_CUDA_PROFILE=1 forces eager launches"
                    : !cuda_graphs ? "CUDA graphs are disabled (ERALLM_CUDA_GRAPH=0)"
                    : !mtp_active ? "the MTP head is inactive (no MTP weights or ERALLM_CUDA_MTP=0)"
                    : max_drafts < 2u
                        ? "ERALLM_CUDA_MTP_MAX_DRAFTS=1 has no chain step for the graph to run"
                        : nullptr;
  if (why != nullptr)
    throw std::runtime_error(std::string("ERALLM_CUDA_MTP_GRAPH=1 cannot be honored: ") + why);
}
// Runtime graph state at init and after every full / prefix reset: re-armed from the validated request, so a reset
// engine honors ERALLM_CUDA_MTP_GRAPH=1 again (the chain-step graph is re-captured lazily).
inline bool mtp_graph_armed(bool requested, bool mtp_active) {
  return requested && mtp_active;
}

// Device control words allocated for the graphed chain step (0 -> no cudaMalloc when the graph is off).
constexpr uint32_t ctl_words_for_graph(bool graph_on) {
  return graph_on ? 4u : 0u;
}

struct ChainStep {
  bool ok = false;
  uint32_t kv_base = 0u;
  uint32_t rope_base = 0u;
};

// Plan chain step `step` (>= 1) after d1 was produced with `mtp_kv_len` already advanced past the
// committed rows. `ok` is false once either the KV slot or the RoPE position reaches `max_seq`.
inline ChainStep chain_step_plan(int32_t mtp_kv_len, int32_t pos, uint32_t step, int32_t max_seq) {
  ChainStep cs;
  if (step == 0u || mtp_kv_len < 0 || pos < 0 || max_seq <= 0) return cs;
  const int64_t kv = static_cast<int64_t>(mtp_kv_len) + step - 1;
  const int64_t rope = static_cast<int64_t>(pos) + step - 1;
  if (kv >= max_seq || rope >= max_seq) return cs;
  cs.ok = true;
  cs.kv_base = static_cast<uint32_t>(kv);
  cs.rope_base = static_cast<uint32_t>(rope);
  return cs;
}

// The graphed step reuses the QSA `ctl[0]` device indirection, which drives both the KV slot and
// the RoPE position; it is only valid when they coincide (always true for contiguous MTP state).
inline bool graph_step_eligible(const ChainStep& cs) {
  return cs.ok && cs.kv_base == cs.rope_base;
}

// Chain-step graph capture failure policy. Codes are `cudaError_t` values (static_assert-ed against the
// runtime enum in `cuda_engine_mtp_chain.cu`); CAPTURE_ERR_NON_CUDA marks a host exception without a
// CUDA code. Only the stream-capture family (900..908: unsupported, invalidated, merge, unmatched,
// unjoined, isolation, implicit, captured event, wrong thread) is recoverable by eager fallback; any
// other non-zero code (illegal address, launch failure, out of memory, invalid value, ...) is fatal.
constexpr int CAPTURE_ERR_NON_CUDA = -1;
constexpr int CUDA_ERR_ILLEGAL_ADDRESS = 700;
constexpr int CUDA_ERR_STREAM_CAPTURE_UNSUPPORTED = 900;
constexpr int CUDA_ERR_STREAM_CAPTURE_INVALIDATED = 901;
constexpr int CUDA_ERR_STREAM_CAPTURE_WRONG_THREAD = 908;

inline bool capture_error_recoverable(int e) {
  return e >= CUDA_ERR_STREAM_CAPTURE_UNSUPPORTED && e <= CUDA_ERR_STREAM_CAPTURE_WRONG_THREAD;
}

enum class CaptureAction { Keep, FallbackEager, Fatal };

// `errs`: stage, last-error and destroy results (`CaptureSlot`, 0 = success); order does not matter.
// Any fatal code wins over recoverable ones, so a distinct fault is never masked by "invalidated".
inline CaptureAction classify_capture(const int* errs, uint32_t n) {
  bool recoverable = false;
  for (uint32_t i = 0u; i < n; ++i) {
    if (errs[i] == 0) continue;
    if (!capture_error_recoverable(errs[i])) return CaptureAction::Fatal;
    recoverable = true;
  }
  return recoverable ? CaptureAction::FallbackEager : CaptureAction::Keep;
}

// Result slots of `capture_mtp_chain_graph`: stage results, `cudaPeekAtLastError()` taken BEFORE any
// cleanup, then the two destroy results.
enum CaptureSlot : uint32_t {
  CAP_BEGIN,
  CAP_BODY,
  CAP_END,
  CAP_INST,
  CAP_LAST,
  CAP_DESTROY_EXEC,
  CAP_DESTROY_GRAPH,
  CAP_N_ERR
};

// Keep the graph only when begin / body / end / instantiate and the pre-cleanup last error are all 0.
inline bool capture_keep(const int (&errs)[CAP_N_ERR]) {
  return classify_capture(errs, CAP_DESTROY_EXEC) == CaptureAction::Keep;
}

// Not kept: attempt BOTH destroys (a failed exec destroy never skips the graph destroy), record both
// codes, then classify all CAP_N_ERR codes. FallbackEager needs every code 0 or recoverable, so a fatal
// destroy after a recoverable stage / last error is Fatal. `destroy_*` return 0 or a cudaError_t code.
template <typename DestroyExec, typename DestroyGraph>
inline CaptureAction capture_cleanup(int (&errs)[CAP_N_ERR], bool has_exec, bool has_graph,
                                     DestroyExec destroy_exec, DestroyGraph destroy_graph) {
  errs[CAP_DESTROY_EXEC] = has_exec ? destroy_exec() : 0;
  errs[CAP_DESTROY_GRAPH] = has_graph ? destroy_graph() : 0;
  return classify_capture(errs, CAP_N_ERR);
}

// Fixed-size capture diagnostic: `set()` copies byte-wise (bounded, always NUL-terminated), never allocates.
struct CaptureWhat {
  char msg[256] = {};
  void set(const char* s) noexcept {
    size_t n = 0u;
    for (; s != nullptr && s[n] != '\0' && n + 1u < sizeof(msg); ++n) msg[n] = s[n];
    msg[n] = '\0';
  }
};

// RAII capture window, armed right after `cudaStreamBeginCapture` succeeded: sets `slot = ctl` (the graph's control
// block override) and, on EVERY exit (`close()` or unwinding, even under sustained host OOM), resets `slot` to null
// and ends the capture exactly once via the noexcept `end(unwinding)`, which on the unwind path also destroys any
// graph the end returned. Nothing here allocates.
template <class Slot, class End>
class CaptureWindow {
 public:
  CaptureWindow(Slot& slot, Slot ctl, End& end) noexcept : slot_(slot), end_(end) { slot_ = ctl; }
  CaptureWindow(const CaptureWindow&) = delete;
  CaptureWindow& operator=(const CaptureWindow&) = delete;
  ~CaptureWindow() { (void)finish(true); }
  int close() noexcept { return finish(false); }

 private:
  int finish(bool unwinding) noexcept {
    if (open_) {
      open_ = false;
      slot_ = nullptr;
      code_ = end_(unwinding);
    }
    return code_;
  }
  Slot& slot_;
  End& end_;
  bool open_ = true;
  int code_ = 0;
};

// The capture window of `capture_mtp_chain_graph` after a successful begin: records `body()` under `slot = ctl`. A
// `CallErr` stores its `.code` in errs[CAP_BODY], any other exception CAPTURE_ERR_NON_CUDA; each `what()` is copied
// into the fixed `what` buffer (zero heap allocation in every handler). The override reset and the end capture run on
// every exit; the end code lands in errs[CAP_END]. A body failure that latched `engine_corrupted` (an explicit
// ERALLM_CUDA_FRT1_DRAFT=1 readout fault, `w6frt1::run_readout`) is rethrown unchanged (`throw;`, same object): no
// last-error drain, no `MtpGraphOptInError` / `runtime_error` re-wrap; the `CaptureWindow` destructor still resets
// the override, ends the capture once and destroys any partial graph (none of which clears the CUDA error).
template <class CallErr, class Slot, class Body, class End>
inline void run_capture_window(int (&errs)[CAP_N_ERR], CaptureWhat& what, Slot& slot, Slot ctl,
                               Body&& body, End& end, const bool& engine_corrupted) {
  CaptureWindow<Slot, End> win(slot, ctl, end);
  try {
    body();
  } catch (const CallErr& e) {
    if (engine_corrupted) throw;
    errs[CAP_BODY] = static_cast<int>(e.code);
    what.set(e.what());
  } catch (const std::exception& e) {
    if (engine_corrupted) throw;
    errs[CAP_BODY] = CAPTURE_ERR_NON_CUDA;
    what.set(e.what());
  } catch (...) {
    if (engine_corrupted) throw;
    errs[CAP_BODY] = CAPTURE_ERR_NON_CUDA;
    what.set("unknown exception");
  }
  errs[CAP_END] = win.close();
}

// Provisional FallbackEager after cleanup: drain `cudaGetLastError()` and verify the drained code is
// itself 0 or recoverable. A recoverable destroy error after a clean pre-cleanup peek is cleared here;
// a newly surfaced fatal error promotes to Fatal so the caller latches corruption and throws.
inline CaptureAction capture_confirm_fallback(int post_cleanup_last) {
  return (post_cleanup_last == 0 || capture_error_recoverable(post_cleanup_last))
             ? CaptureAction::FallbackEager
             : CaptureAction::Fatal;
}

// Replay of an already-instantiated chain-step graph (control-block H2D copy + `cudaGraphLaunch`):
// capture recoverability does not apply, so any non-zero code is an execution fault. `invalidate`
// drops the graph; the engine latches corruption BEFORE the caller throws, so no handler swallows it.
template <class Invalidate>
inline void on_replay_error(int err, bool& engine_corrupted, Invalidate&& invalidate) {
  if (err == 0) return;
  invalidate();
  engine_corrupted = true;
}

// Replay lifecycle guard (`run_mtp_step_and_sample`): every CUDA result of a replayed chain step
// (control H2D + graph launch, draft D2H, prob D2H, completion sync) passes through it before the caller
// throws, so the FIRST failure at ANY stage drops the graph and latches corruption; a later successful
// cleanup sync cannot mask it. Eager steps (`replay == false`) keep plain error propagation.
template <class Invalidate>
inline void replay_stage_check(int err, bool replay, bool& engine_corrupted,
                               Invalidate&& invalidate) {
  if (replay) on_replay_error(err, engine_corrupted, invalidate);
}

// One stage of `run_mtp_step_and_sample` outside `replay_step` (eager embedding H2D, maintenance sync, draft D2H, prob
// D2H, completion sync), checked by `check(err, policy)` (`chk_cuda` in production). A failed replay stage drops the
// graph and latches corruption (`replay_stage_check`). A step whose draft came from an explicit ERALLM_CUDA_FRT1_DRAFT=1 readout
// (`w6frt1::readout_explicit`) also latches and checks under `ErrPolicy::Preserve`, so the original `CallError`
// escapes `isolate_mtp_maintenance` with the CUDA error still set even when the pin fence's cleanup sync succeeds.
// Auto / Off eager steps: Clear check, no latch (the failure stays isolatable to 0 drafts).
template <class Code, class Invalidate, class Check>
inline void readback_stage(Code err, bool replay, bool frt1_explicit, bool& engine_corrupted,
                           Invalidate&& invalidate, Check&& check) {
  replay_stage_check(static_cast<int>(err), replay, engine_corrupted, invalidate);
  if (frt1_explicit && static_cast<int>(err) != 0) engine_corrupted = true;
  check(err, frt1_explicit ? w6chk::ErrPolicy::Preserve : w6chk::ErrPolicy::Clear);
}

// Scope-exit pinned-staging fence (`StreamPinFence`): while armed, runs `sync` (CUDA code, 0 = success)
// and latches corruption on failure. It only ever sets `engine_corrupted`, never clears it.
template <class Sync>
inline void pin_fence_exit(bool armed, bool& engine_corrupted, Sync&& sync) {
  if (armed && sync() != 0) engine_corrupted = true;
}

// The replayed chain step of `run_mtp_step_and_sample` (`launch_mtp_chain_graph`), ALL of its CUDA calls in order:
// embedding H2D `emb_upload()` ("mtp_emb_h2d"), control-block H2D `upload()` ("mtp_chain_ctl_h2d"), `graph_launch()`
// ("mtp_chain_graph_launch"); each runs only when every earlier one succeeded. The first failure drops the graph and
// latches (`on_replay_error`), is checked by `check(err, policy, where)` under `ErrPolicy::Preserve` when the graph
// holds an explicit ERALLM_CUDA_FRT1_DRAFT=1 readout (`frt1_explicit`: the CUDA error stays set) else Clear, and the
// armed pin fence's cleanup `sync()` runs exactly once (`pin_fence_exit`, then `fence_armed` is disarmed) before the
// original exception propagates (`isolate_mtp_maintenance` rethrows it: latched).
template <class Code, class EmbUpload, class Upload, class Launch, class Invalidate, class Check,
          class Sync>
inline void replay_step(Code ok, bool frt1_explicit, bool& engine_corrupted, bool& fence_armed,
                        EmbUpload&& emb_upload, Upload&& upload, Launch&& graph_launch,
                        Invalidate&& invalidate, Check&& check, Sync&& sync) {
  const char* where = "mtp_emb_h2d";
  Code err = emb_upload();
  if (err == ok) {
    where = "mtp_chain_ctl_h2d";
    err = upload();
  }
  if (err == ok) {
    where = "mtp_chain_graph_launch";
    err = graph_launch();
  }
  if (err == ok) return;
  on_replay_error(static_cast<int>(err), engine_corrupted, invalidate);
  try {
    check(err, frt1_explicit ? w6chk::ErrPolicy::Preserve : w6chk::ErrPolicy::Clear, where);
  } catch (...) {
    pin_fence_exit(fence_armed, engine_corrupted, sync);
    fence_armed = false;
    throw;
  }
}

// Graph-eligible step of `run_mtp_step_and_sample` (`graph_step`: an explicit ERALLM_CUDA_MTP_GRAPH=1 chain step, both
// the warm-up step whose graph is not captured yet and every replay). The WHOLE step (embed lookup, embedding H2D
// "mtp_emb_h2d", device body or `replay_step`, readout, readbacks, pin-fence cleanup sync, capture) runs inside this
// guard: ANY exception, including a host fault before `replay_step`, latches `engine_corrupted` and is rethrown unchanged
// (`throw;`, same object), so `isolate_mtp_maintenance` always rethrows it and the explicit graph opt-in never becomes a
// zero-draft success, even when the cleanup sync succeeds. `replay_step` keeps its own CUDA cleanup (graph dropped,
// cleanup sync once) before the fault reaches this guard. Each stage keeps its own check policy (Auto / Off: Clear;
// explicit ERALLM_CUDA_FRT1_DRAFT=1: Preserve, the CUDA error stays set). A step with no graph requested or not eligible
// (`!graph_step`) runs `body` unguarded.
template <class Body>
inline void run_graph_step(bool graph_step, bool& engine_corrupted, Body&& body) {
  if (!graph_step) {
    body();
    return;
  }
  try {
    body();
  } catch (...) {
    engine_corrupted = true;
    throw;
  }
}

// Commit-time MTP maintenance isolation (`commit_spec_and_draft`): a failing `body` drops the MTP
// hidden and yields 0 drafts while the engine is intact; once the failure latched `engine_corrupted`
// (stream fence, replay fault, explicit ERALLM_CUDA_FRT1_DRAFT=1 readout fault: `w6frt1::run_readout`, any fault of a
// graph-eligible step: `run_graph_step`), is an explicit
// MTP_GRAPH=1 capture failure, is a profiler failure (`w6prof::ProfilerError`, e.g. an event-record fault in `gap()`)
// or is an allocation failure (`std::bad_alloc`), the original exception always propagates (`throw;`, never a new
// one): OOM, profiler and explicit opt-in faults never become a zero-draft success.
template <class Body>
inline size_t isolate_mtp_maintenance(const bool& engine_corrupted, bool& has_last_h, Body&& body) {
  try {
    return body();
  } catch (const MtpGraphOptInError&) {
    has_last_h = false;
    throw;
  } catch (const w6prof::ProfilerError&) {
    has_last_h = false;
    throw;
  } catch (const std::bad_alloc&) {
    has_last_h = false;
    throw;
  } catch (...) {
    has_last_h = false;
    if (engine_corrupted) throw;
    return 0u;
  }
}

}  // namespace mtpc
}  // namespace erallm
