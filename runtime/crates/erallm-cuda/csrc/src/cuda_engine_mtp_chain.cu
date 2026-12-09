// Native Qwen4 MTP chained drafter (d1..d4) + opt-in CUDA-Graph chain step (CUDA Wave 3).
// Defaults reproduce the pre-Wave-3 d1/d2 drafter exactly: ERALLM_CUDA_MTP_MAX_DRAFTS (1..4) sets the
// draft cap (1 = d1 only); ERALLM_CUDA_MTP_GRAPH=1 replays one captured single-row chain step whose KV slot and RoPE
// position come from `mtp_ctl_dev[0]` via the existing QSA `ctl` indirection (kv_base == rope_base).
// Chain indexing (`mtp_chain_plan.h`): step s drafts d_{s+1} at kv = mtp_kv_len + s - 1,
// rope = pos + s - 1, without advancing `mtp_kv_len`.
// clang-format off
#include "cuda_engine_spec.h"
#include "mtp_chain_plan.h"
#include "trellis_smallm_mma_v2.cuh"
#include "wave6_frt1_policy.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
// clang-format on

using erallm::chk_cuda;
using erallm::StreamPinFence;

namespace erallm {

static_assert(1u + mtpc::MAX_DRAFTS_CAP <= SPEC_M_MAX,
              "anchor + max drafts must fit one verify batch");

}  // namespace erallm

// Wave 3 opt-in state: every buffer below stays unallocated (zero VRAM, zero CUDA calls) when the
// corresponding env var is unset.
void ErallmCudaEngine::init_wave3_opt_in_state() {
  auto& sp = *spec;
  sp.mtp_max_drafts =
      mtp_max_drafts_cfg;  // ERALLM_CUDA_MTP_MAX_DRAFTS, parsed at this engine's init
  int path = trellis::smv2::MODE_OFF;
  chk_cuda(trellis::trellis_smallm_path(kernel_env.smallm_v2, &path),
           "trellis_smallm_path");  // sm80+, no fallback
  sp.smallm_path = path;
  if (trellis::smv2::ws_floats_for_mode(path) != 0u) {
    sp.smallm_ws.alloc(&vram, trellis::smv2::ws_floats_for_mode(path));
    sp.smallm_ctrs.alloc_zero(&vram, trellis::smv2::ctr_slots_for_mode(path));
  }
  const bool mtp_active = sp.mtp.loaded && sp.mtp_enabled;
  erallm::mtpc::check_mtp_graph_request(mtp_graph_requested, cuda_graph_enabled, profile_on,
                                        mtp_active, mtp_max_drafts_cfg);
  sp.mtp_graph_on = erallm::mtpc::mtp_graph_armed(mtp_graph_requested, mtp_active);
  if (sp.mtp_graph_on) {
    sp.mtp_ctl_dev.alloc_zero(&vram, erallm::mtpc::ctl_words_for_graph(true));
    sp.mtp_ctl_pin.alloc(erallm::mtpc::ctl_words_for_graph(true));
  }
}

namespace {

// Device work of one MTP step after the token embeddings landed in `sp.emb_bf16_m`: MTP layer on
// `m_in` rows, then (sampling) save row `m_in - 1`'s pre-mixer hidden to `sp.mtp_h_saved` and run the
// MTP mixer + draft lm_head into `verify_toks_dev[0]` / `verify_probs_dev[0]`.
void mtp_step_device_body(ErallmCudaEngine& eng, const float* h_src_f32, uint32_t m_in,
                          uint32_t kv_base, uint32_t rope_base, bool do_sample) {
  auto& sp = *eng.spec;
  auto& mtp = sp.mtp;
  chk_cuda(q4spec::launch_mtp_input_fuse(
               sp.emb_bf16_m.ptr(), mtp.pre_fc_norm_emb.ptr(), h_src_f32, nullptr,
               mtp.pre_fc_norm_hid.ptr(), mtp.fc_emb.weight_u32.ptr(), mtp.fc_emb.scales_bf16.ptr(),
               mtp.fc_emb.biases_bf16.ptr(), mtp.fc_emb.weight_bf16.ptr(), mtp.fc_emb.is_a8,
               mtp.fc_hid.weight_u32.ptr(), mtp.fc_hid.scales_bf16.ptr(),
               mtp.fc_hid.biases_bf16.ptr(), mtp.fc_hid.weight_bf16.ptr(), mtp.fc_hid.is_a8,
               sp.mtp_en.ptr(), sp.mtp_hs.ptr(), sp.mtp_pe.ptr(), sp.mtp_ph.ptr(), sp.h_m.ptr(),
               m_in, eng.d, eng.hc, eng.cfg.rms_norm_eps, eng.compute_stream),
           "launch_mtp_input_fuse(draft)");
  W6M("input_fuse", eng.compute_stream);

  (void)eng.run_layer_verify_m(mtp.layer, 0u, m_in, true, kv_base, rope_base, false,
                               eng.compute_stream);
  if (!do_sample) return;

  const float* last_h = sp.h_m.ptr() + static_cast<size_t>(m_in - 1u) * eng.h_dim;
  chk_cuda(
      cudaMemcpyAsync(sp.mtp_h_saved.ptr(), last_h, static_cast<size_t>(eng.h_dim) * sizeof(float),
                      cudaMemcpyDeviceToDevice, eng.compute_stream),
      "save_mtp_h_for_chain");

  eng.run_hc_forward_verify_m(last_h, mtp.mx_norm.ptr(), mtp.mx_dn, mtp.mx_up, nullptr, nullptr,
                              sp.hc_xa_f32_m.ptr(), nullptr, 1u, false, eng.compute_stream);
  W6M("mixer_hc", eng.compute_stream);
  eng.run_mtp_draft_lm_head(sp.hc_xa_f32_m.ptr());
  W6M("draft_head", eng.compute_stream);
}

static_assert(erallm::mtpc::CUDA_ERR_ILLEGAL_ADDRESS == static_cast<int>(cudaErrorIllegalAddress),
              "cuda enum");
static_assert(erallm::mtpc::CUDA_ERR_STREAM_CAPTURE_UNSUPPORTED ==
                  static_cast<int>(cudaErrorStreamCaptureUnsupported),
              "cuda enum");
static_assert(erallm::mtpc::CUDA_ERR_STREAM_CAPTURE_INVALIDATED ==
                  static_cast<int>(cudaErrorStreamCaptureInvalidated),
              "cuda enum");
static_assert(erallm::mtpc::CUDA_ERR_STREAM_CAPTURE_WRONG_THREAD ==
                  static_cast<int>(cudaErrorStreamCaptureWrongThread),
              "cuda enum");

const char* capture_err_name(int e) {
  return (e == erallm::mtpc::CAPTURE_ERR_NON_CUDA)
             ? "host exception"
             : cudaGetErrorString(static_cast<cudaError_t>(e));
}

// Capture-only (nothing executes): records the single-row chain step with QSA reading
// `mtp_ctl_dev[0]`. Runs after an eager step, so every kernel module is already loaded. The stage
// results (begin, body, end, instantiate) and `cudaPeekAtLastError()` are taken first; the graph is
// kept only if all five are 0. Otherwise BOTH destroys always run and their codes join the vector
// (`mtpc::capture_cleanup`), and all seven are classified by `mtpc::classify_capture`: when every code is
// 0 or a stream-capture error, exactly that recoverable last error is consumed; either way the explicit
// ERALLM_CUDA_MTP_GRAPH=1 opt-in failed, so the engine is marked corrupted and the error is thrown
// (`MtpGraphOptInError` for recoverable codes), never degraded to the eager path.
void capture_mtp_chain_graph(ErallmCudaEngine& eng) {
  namespace mc = erallm::mtpc;
  auto& sp = *eng.spec;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  mc::CaptureWhat what;  // fixed buffer: no handler of the capture window allocates
  int errs[mc::CAP_N_ERR] = {0, 0, 0, 0, 0, 0, 0};
  errs[mc::CAP_BEGIN] = static_cast<int>(
      cudaStreamBeginCapture(eng.compute_stream, cudaStreamCaptureModeThreadLocal));
  if (errs[mc::CAP_BEGIN] == 0) {
    // Every exit of the window (even an unexpected unwind) resets `mtp_ctl_override` and ends the capture once.
    auto end = [&eng, &graph](bool unwinding) noexcept {
      const int e = static_cast<int>(cudaStreamEndCapture(eng.compute_stream, &graph));
      if (unwinding && graph != nullptr) {
        (void)cudaGraphDestroy(graph);
        graph = nullptr;
      }
      return e;
    };
    mc::run_capture_window<erallm::CudaCallError>(
        errs, what, sp.mtp_ctl_override, static_cast<const int32_t*>(sp.mtp_ctl_dev.ptr()),
        [&] { mtp_step_device_body(eng, sp.mtp_h_saved.ptr(), 1u, 0u, 0u, true); }, end,
        eng.engine_corrupted);
    if (errs[mc::CAP_BODY] == 0 && errs[mc::CAP_END] == 0) {
      errs[mc::CAP_INST] = static_cast<int>(cudaGraphInstantiate(&exec, graph, 0));
    }
  }
  errs[mc::CAP_LAST] = static_cast<int>(cudaPeekAtLastError());
  if (mc::capture_keep(errs)) {
    sp.mtp_graph = graph;
    sp.mtp_graph_exec = exec;
    return;
  }
  mc::CaptureAction action = mc::capture_cleanup(
      errs, exec != nullptr, graph != nullptr,
      [exec] { return static_cast<int>(cudaGraphExecDestroy(exec)); },
      [graph] { return static_cast<int>(cudaGraphDestroy(graph)); });
  exec = nullptr;
  graph = nullptr;
  sp.mtp_graph_on = false;
  int post_last = 0;
  if (action == mc::CaptureAction::FallbackEager) {
    post_last = static_cast<int>(cudaGetLastError());
    action = mc::capture_confirm_fallback(post_last);
  }
  char detail[704];
  std::snprintf(detail, sizeof(detail),
                "begin=%s, body=%s, end=%s, instantiate=%s, last=%s, destroy_exec=%s, "
                "destroy_graph=%s, post_last=%s%s%s",
                capture_err_name(errs[mc::CAP_BEGIN]), capture_err_name(errs[mc::CAP_BODY]),
                capture_err_name(errs[mc::CAP_END]), capture_err_name(errs[mc::CAP_INST]),
                capture_err_name(errs[mc::CAP_LAST]), capture_err_name(errs[mc::CAP_DESTROY_EXEC]),
                capture_err_name(errs[mc::CAP_DESTROY_GRAPH]), capture_err_name(post_last),
                what.msg[0] == '\0' ? "" : ": ", what.msg);
  // `mtp_graph_on` implies an explicit ERALLM_CUDA_MTP_GRAPH=1, so even a recoverable capture failure is fatal for
  // the opt-in (no eager fallback). The round's commit and MTP KV advance are already published, so the engine
  // latches corruption and the caller must reset; `isolate_mtp_maintenance` always rethrows this type.
  eng.engine_corrupted = true;
  if (action == mc::CaptureAction::FallbackEager) {
    throw mc::MtpGraphOptInError(
        std::string("ERALLM_CUDA_MTP_GRAPH=1: chain-step capture failed (") + detail + ")");
  }
  throw std::runtime_error(
      std::string("capture_mtp_chain_graph: fatal CUDA error during chain-step capture (") +
      detail + ")");
}

// Drops the chain-step graph after a replay fault (`mtpc::on_replay_error` invalidate hook).
void drop_mtp_graph(erallm::SpecVerifyState& sp) {
  sp.destroy_mtp_graph();
  sp.mtp_graph_on = false;
}

// Replays the captured chain step at (kv_base == rope_base): embedding H2D (`emb_h2d`), control-block H2D, graph
// launch, all three through `mtpc::replay_step`. The pinned control block is reused only after the previous step's
// stream sync. Any copy / launch failure is an execution fault: it destroys the graph, latches `engine_corrupted`, runs
// the armed pin fence's cleanup sync once and propagates (Preserve, recorded for reset, when the graph holds an
// explicit ERALLM_CUDA_FRT1_DRAFT=1 readout).
template <class EmbH2d>
void launch_mtp_chain_graph(ErallmCudaEngine& eng, uint32_t kv_base, uint32_t rope_base,
                            bool frt1_explicit, bool& fence_armed, EmbH2d&& emb_h2d) {
  auto& sp = *eng.spec;
  int32_t* ctl = sp.mtp_ctl_pin.ptr();
  ctl[0] = static_cast<int32_t>(kv_base);
  ctl[1] = static_cast<int32_t>(rope_base);
  ctl[2] = 0;
  ctl[3] = 0;
  erallm::mtpc::replay_step(
      cudaSuccess, frt1_explicit, eng.engine_corrupted, fence_armed, emb_h2d,
      [&] {
        return cudaMemcpyAsync(sp.mtp_ctl_dev.ptr(), ctl, 4u * sizeof(int32_t),
                               cudaMemcpyHostToDevice, eng.compute_stream);
      },
      [&] { return cudaGraphLaunch(sp.mtp_graph_exec, eng.compute_stream); },
      [&sp] { drop_mtp_graph(sp); },
      [&eng](cudaError_t c, w6chk::ErrPolicy pol, const char* where) {
        erallm::chk_cuda_rec(eng, c, where, pol);
      },
      [&eng] { return static_cast<int>(cudaStreamSynchronize(eng.compute_stream)); });
}

// One MTP step (`run_mtp_step_and_sample`) with its graph eligibility (`graph_step`, `replay`) already fixed.
void run_mtp_step_impl(ErallmCudaEngine& eng, const float* h_src_f32, const uint32_t* tok_ids,
                       uint32_t m_in, uint32_t kv_base, uint32_t rope_base, bool do_sample,
                       bool graph_step, bool replay, uint32_t& out_tok, float& out_prob) {
  auto& sp = *eng.spec;
  if (eng.embed_lookup_bf16(eng.host_ctx, tok_ids, m_in, sp.emb_bf16_pin_m.ptr()) != 0) {
    throw std::runtime_error("run_mtp_step_and_sample: embed lookup failed");
  }
  // The draft of this step comes from an explicit ERALLM_CUDA_FRT1_DRAFT=1 readout (eager, or captured in the graph):
  // its Preserve record slot was provisioned by the public entry's host-only preflight (`w6frt1::preflight_then_enter`)
  // before any device call, so every Preserve record of this step is heap-free (`require_slot`: fail-fast otherwise).
  const bool frt1_explicit =
      do_sample && w6frt1::readout_explicit(eng.frt1_draft_cfg, sp.frt1.ready);
  if (frt1_explicit) w6chk::require_slot(eng.preserved_cuda);
  // Every other CUDA call of this step (`mtpc::readback_stage`): on a replay or an explicit FRT1 readout step the first
  // fault latches corruption before `chk_cuda` throws (explicit FRT1: Preserve, the CUDA error stays set); the armed
  // pin fence's cleanup sync only ever adds to that latch. Auto / Off eager steps keep the isolatable Clear.
  auto stage = [&](cudaError_t e, const char* what) {
    erallm::mtpc::readback_stage(
        e, replay, frt1_explicit, eng.engine_corrupted, [&sp] { drop_mtp_graph(sp); },
        [&eng, what](cudaError_t c, w6chk::ErrPolicy pol) {
          erallm::chk_cuda_rec(eng, c, what, pol);
        });
  };
  auto emb_h2d = [&] {
    return cudaMemcpyAsync(sp.emb_bf16_m.ptr(), sp.emb_bf16_pin_m.ptr(),
                           static_cast<size_t>(m_in) * eng.d * sizeof(uint16_t),
                           cudaMemcpyHostToDevice, eng.compute_stream);
  };
  StreamPinFence pin_fence{eng.compute_stream, eng.engine_corrupted, false};
  if (eng.profiler) eng.profiler->gap(eng.compute_stream, 3000u);
  pin_fence.armed =
      true;  // the pinned embedding / control staging stays live until the stream drained
  if (replay) {
    launch_mtp_chain_graph(eng, kv_base, rope_base, frt1_explicit, pin_fence.armed, emb_h2d);
  } else {
    stage(emb_h2d(), "mtp_emb_h2d");
    mtp_step_device_body(eng, h_src_f32, m_in, kv_base, rope_base, do_sample);
  }

  if (!do_sample) {
    stage(cudaStreamSynchronize(eng.compute_stream), "sync(mtp_maintain)");
    pin_fence.armed = false;
    return;
  }
  stage(cudaMemcpyAsync(sp.verify_toks_pin.ptr(), sp.verify_toks_dev.ptr(), sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, eng.compute_stream),
        "mtp_tok_d2h");
  stage(cudaMemcpyAsync(sp.verify_probs_pin.ptr(), sp.verify_probs_dev.ptr(), sizeof(float),
                        cudaMemcpyDeviceToHost, eng.compute_stream),
        "mtp_prob_d2h");
  stage(cudaStreamSynchronize(eng.compute_stream), "sync(mtp_draft)");
  pin_fence.armed = false;
  out_tok = sp.verify_toks_pin.ptr()[0];
  out_prob = sp.verify_probs_pin.ptr()[0];
  if (graph_step && !replay) capture_mtp_chain_graph(eng);
}

// Run the MTP layer on `m_in` rows of `(h_src_f32, tok_ids)`; when sampling, return the draft token and
// probability and leave the surviving MTP pre-mixer hidden in `sp.mtp_h_saved`. Graph eligibility is fixed BEFORE the
// step's first host or CUDA call: every CUDA call of a replayed step (embedding H2D included) goes through the replay
// error handler (`mtpc::replay_step`), and EVERY graph-eligible step (`graph_step`: warm-up and replay) runs WHOLE under
// `mtpc::run_graph_step`, so any of its faults latches `engine_corrupted` and propagates unchanged.
void run_mtp_step_and_sample(ErallmCudaEngine& eng, const float* h_src_f32, const uint32_t* tok_ids,
                             uint32_t m_in, uint32_t kv_base, uint32_t rope_base, bool do_sample,
                             uint32_t& out_tok, float& out_prob) {
  auto& sp = *eng.spec;
  const bool graph_step = sp.mtp_graph_on && do_sample && m_in == 1u &&
                          h_src_f32 == sp.mtp_h_saved.ptr() && kv_base == rope_base;
  const bool replay = graph_step && sp.mtp_graph_exec != nullptr;
  erallm::mtpc::run_graph_step(graph_step, eng.engine_corrupted, [&] {
    run_mtp_step_impl(eng, h_src_f32, tok_ids, m_in, kv_base, rope_base, do_sample, graph_step,
                      replay, out_tok, out_prob);
  });
}

// Chain steps 1..limit-1 after d1 (already stored in `out_drafts[0]`). Returns drafts produced (>= 1).
size_t run_mtp_chain(ErallmCudaEngine& eng, uint32_t d1, uint32_t limit, uint32_t* out_drafts,
                     float* out_probs) {
  auto& sp = *eng.spec;
  size_t produced = 1u;
  uint32_t prev = d1;
  for (uint32_t step = 1u; step < limit; ++step) {
    const erallm::mtpc::ChainStep cs = erallm::mtpc::chain_step_plan(
        sp.mtp_kv_len, eng.pos, step, static_cast<int32_t>(eng.max_seq));
    if (!cs.ok) break;
    uint32_t dn = 0u;
    float pn = 0.0f;
    run_mtp_step_and_sample(eng, sp.mtp_h_saved.ptr(), &prev, 1u, cs.kv_base, cs.rope_base, true,
                            dn, pn);
    if (dn >= eng.vocab_size) break;
    out_drafts[step] = dn;
    if (out_probs != nullptr) out_probs[step] = pn;
    produced = static_cast<size_t>(step) + 1u;
    prev = dn;
  }
  return produced;
}

}  // namespace

void ErallmCudaEngine::commit_spec_and_draft(uint32_t accepted_count,
                                             const uint32_t* accepted_greedy, uint32_t want_drafts,
                                             uint32_t* out_drafts, float* out_probs,
                                             size_t* out_drafts_len,
                                             w6guard::CorruptOnUnwind& commit_latch) {
  if (engine_corrupted) {
    throw std::runtime_error(
        "commit_spec_and_draft: engine state corrupted by prior recovery failure; reset() "
        "required");
  }
  if (!spec || !spec->initialized) {
    throw std::runtime_error("commit_spec_and_draft: spec verify state not initialized");
  }
  auto& sp = *spec;
  if (!sp.verify_pending || sp.verify_pending_pos != pos) {
    throw std::runtime_error("commit_spec_and_draft: no matching outstanding verify step");
  }
  if (accepted_count == 0u || accepted_count > sp.verify_pending_m ||
      accepted_count > erallm::SPEC_M_MAX) {
    throw std::invalid_argument("commit_spec_and_draft: accepted_count exceeds verified batch");
  }
  const int32_t old_pos = pos;
  if (old_pos + static_cast<int32_t>(accepted_count) > max_seq) {
    throw std::runtime_error("commit_spec_and_draft: sequence exceeds max_seq");
  }
  if (accepted_greedy != nullptr) {
    for (uint32_t i = 0u; i < accepted_count; ++i) {
      if (accepted_greedy[i] >= vocab_size) {
        throw std::out_of_range("commit_spec_and_draft: accepted_greedy token out of vocab");
      }
    }
  }

  // Validation done, nothing mutated yet. The profiler step opens first (a startup failure leaves the round
  // uncommitted and the engine intact), then the commit latch arms BEFORE the persistent `mtp_last_h` write and the
  // `pos` / `verify_pending` commit; every later exit latches `engine_corrupted`. The latch belongs to the C ABI entry
  // (`run_latched_entry`), which disarms it only after this call returned AND the caller's device was restored.
  const bool will_maintain_mtp = sp.mtp.loaded && sp.mtp_enabled && accepted_greedy != nullptr &&
                                 sp.mtp_kv_len == old_pos &&
                                 sp.mtp_kv_len + static_cast<int32_t>(accepted_count) <= max_seq;
  const uint32_t rows_verified = sp.verify_pending_m;
  size_t produced = 0u;
  w6prof::EngineStep prof_step(will_maintain_mtp ? profiler.get() : nullptr, "mtp_draft",
                               compute_stream, 8000u);
  struct PrefixScope {
    w6prof::Profiler* p;
    ~PrefixScope() {
      if (p != nullptr) p->set_prefix(nullptr);
    }
  } prefix_scope{will_maintain_mtp ? profiler.get() : nullptr};
  if (prefix_scope.p != nullptr) prefix_scope.p->set_prefix("mtp.");
  commit_latch.arm();

  // Stage the surviving hidden in scratch, update `mtp_last_h`, and sync BEFORE the commit.
  const size_t n_stage = will_maintain_mtp ? static_cast<size_t>(accepted_count) : 1u;
  const float* stage_src = will_maintain_mtp
                               ? sp.h_m.ptr()
                               : (sp.h_m.ptr() + static_cast<size_t>(accepted_count - 1u) * h_dim);
  chk_cuda(cudaMemcpyAsync(sp.hc_hm_m.ptr(), stage_src, n_stage * h_dim * sizeof(float),
                           cudaMemcpyDeviceToDevice, compute_stream),
           "stage_h_m_scratch");
  chk_cuda(cudaStreamSynchronize(compute_stream), "sync(stage_h_m_scratch)");
  const float* last_staged =
      sp.hc_hm_m.ptr() +
      (will_maintain_mtp ? static_cast<size_t>(accepted_count - 1u) * h_dim : 0u);
  chk_cuda(
      cudaMemcpyAsync(sp.mtp_last_h.ptr(), last_staged, static_cast<size_t>(h_dim) * sizeof(float),
                      cudaMemcpyDeviceToDevice, compute_stream),
      "copy_staged_to_mtp_last_h");
  chk_cuda(cudaStreamSynchronize(compute_stream), "sync(copy_mtp_last_h)");

  // Commit accepted_count ONCE.
  sp.verify_pending = false;
  sp.verify_pending_m = 0u;
  sp.verify_pending_pos = -1;
  sp.dc_pending_commit = accepted_count;
  sp.dc_parity ^= 1u;
  pos += static_cast<int32_t>(accepted_count);

  // Maintain MTP KV cache independently of `want_drafts`; failures are isolated (0 drafts) unless they
  // latched `engine_corrupted` (stream fence, graph replay / warm-up fault, FRT1_DRAFT=1 readout fault), are an explicit
  // MTP_GRAPH=1 capture failure, or are a profiler failure (`w6prof::ProfilerError`); those always propagate.
  if (will_maintain_mtp) {
    produced =
        erallm::mtpc::isolate_mtp_maintenance(engine_corrupted, sp.mtp_has_last_h, [&]() -> size_t {
          const bool do_sample = (want_drafts > 0u);
          uint32_t d1 = 0u;
          float p1 = 0.0f;
          run_mtp_step_and_sample(*this, sp.hc_hm_m.ptr(), accepted_greedy, accepted_count,
                                  static_cast<uint32_t>(sp.mtp_kv_len),
                                  static_cast<uint32_t>(old_pos), do_sample, d1, p1);
          sp.mtp_kv_len += static_cast<int32_t>(accepted_count);
          sp.mtp_has_last_h = true;
          if (!do_sample || d1 >= vocab_size) return 0u;
          out_drafts[0] = d1;
          if (out_probs != nullptr) out_probs[0] = p1;
          return run_mtp_chain(*this, d1, std::min(want_drafts, sp.mtp_max_drafts), out_drafts,
                               out_probs);
        });
  } else {
    sp.mtp_has_last_h = false;
  }
  if (prefix_scope.p != nullptr) {
    prefix_scope.p->set_prefix(nullptr);
    prof_step.commit(compute_stream);
  }
  if (out_drafts_len != nullptr) *out_drafts_len = produced;
  if (profiler) {  // committed-token counters: published only after the commit, profiled step and outputs succeeded
    profiler->count("spec_rounds", 1.0);
    profiler->count("spec_rows_verified", static_cast<double>(rows_verified));
    profiler->count("spec_tokens_committed", static_cast<double>(accepted_count));
    if (will_maintain_mtp) profiler->count("mtp_drafts_produced", static_cast<double>(produced));
  }
}

void ErallmCudaEngine::mtp_draft_initial(uint32_t anchor_token, uint32_t want_drafts,
                                         uint32_t* out_drafts, float* out_probs,
                                         size_t* out_drafts_len) {
  if (engine_corrupted) {
    throw std::runtime_error(
        "mtp_draft_initial: engine state corrupted by prior recovery failure; reset() required");
  }
  if (spec && spec->verify_pending) {
    throw std::runtime_error("mtp_draft_initial: cannot draft while a verify step is uncommitted");
  }
  size_t produced = 0u;
  if (spec && spec->mtp.loaded && spec->mtp_enabled && spec->mtp_has_last_h && want_drafts > 0u &&
      anchor_token < vocab_size && pos > 0 && spec->mtp_kv_len == pos - 1 &&
      spec->mtp_kv_len < max_seq) {
    auto& sp = *spec;
    uint32_t d1 = 0u;
    float p1 = 0.0f;
    run_mtp_step_and_sample(*this, sp.mtp_last_h.ptr(), &anchor_token, 1u,
                            static_cast<uint32_t>(sp.mtp_kv_len), static_cast<uint32_t>(pos - 1),
                            true, d1, p1);
    sp.mtp_kv_len += 1;
    if (d1 < vocab_size) {
      out_drafts[0] = d1;
      if (out_probs != nullptr) out_probs[0] = p1;
      produced =
          run_mtp_chain(*this, d1, std::min(want_drafts, sp.mtp_max_drafts), out_drafts, out_probs);
    }
  }
  if (out_drafts_len != nullptr) *out_drafts_len = produced;
}
