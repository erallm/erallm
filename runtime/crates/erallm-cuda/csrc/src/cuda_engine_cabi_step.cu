// Full reset, host readback, and the step C ABI entries (reset, prefill / decode with token or logits readback).
// Corruption contract: every public step owns ONE `CorruptOnUnwind`, armed by the engine right after its whole-input
// validation (before any speculation flush, stateful host callback or device / host state write) and disarmed only
// after the public readback succeeded and every write of the step completed (the greedy readback waits on the event
// recorded after the deferred MTP append and the `mtp_last_h` copy) AND the caller's device was restored
// (`erallm::run_latched_entry`), so any later failure, including that restore, latches `engine_corrupted`.
// Reset latches first thing (`erallm::run_reset_entry`); only its successful final synchronization followed by a
// successful caller-device restore clears the latch.
// clang-format off
#include "cuda_engine_spec.h"

#include <stdexcept>
#include <string>
// clang-format on

using erallm::chk_cuda;

// Runs inside `run_reset_entry` (latched, device selected, profiler bound), which clears `engine_corrupted` only
// after this body AND the caller-device restore succeeded. Before its first CUDA call, the reset looks up ONLY the
// calling thread lifetime's record: it consumes the pending error that thread's explicit FRT1 Preserve failure left
// (only while it is still that error) and retires only that record; every other thread's record stays intact.
void ErallmCudaEngine::reset() {
  engine_corrupted = true;  // a reset failing anywhere leaves the engine latched
  w6chk::reset_consuming(erallm::CudaRtApi{}, preserved_cuda, [this] {
    chk_cuda(cudaStreamSynchronize(compute_stream), "cudaStreamSynchronize(reset)");
    // Wave 6C: an unjoined side branch (e.g. a throw between fork and join) must finish before the async
    // zeroing below; a side failure throws here, so `engine_corrupted` stays latched. A failed unwind drain
    // (recorded, never thrown, by `SideDrainGuard`) is reported first even if this live sync succeeds, and is
    // cleared by being taken, so only THIS reset fails on it.
    const cudaError_t live_err = side.sync();
    const auto st = w6c::pick_reset_status(side.take_unwind_drain_err(), live_err);
    chk_cuda(st.err,
             st.from_unwind ? "w6c::SideStream::unwind_drain" : "w6c::SideStream::sync(reset)");
    if (profiler) profiler->report("seg");
    if (probit_on) {
      print_probit_stats("reset");
      probit_stats_dev.zero_async(compute_stream);
    }
    if (has_ple_l1) {
      ple_streamer.sync_and_reset_slots();
    }

    pos = 0;
    tok_ready_pending = false;
    if (has_ple_any) {
      const int32_t cb_rc = ple_step_batch_bf16(host_ctx, nullptr, 0u, 1u, nullptr);
      if (cb_rc != 0) {
        throw std::runtime_error("reset: host ple_step_batch_bf16 reset failed");
      }
    }

    ple_conv_state.zero_async(compute_stream);
    for (uint32_t l_idx = 0u; l_idx < nl; ++l_idx) {
      if (layers[l_idx].is_linear) {
        gdn_states[l_idx].zero_async(compute_stream);
        gdn_conv_states[l_idx].zero_async(compute_stream);
      } else {
        qsa_k_caches[l_idx].zero_async(compute_stream);
        qsa_v_caches[l_idx].zero_async(compute_stream);
        idx_k_raw_caches[l_idx].zero_async(compute_stream);
        idx_k_pool_caches[l_idx].zero_async(compute_stream);
      }
    }
    dense_ctrs.zero_async(compute_stream);
    counters_gu.zero_async(compute_stream);
    counters_dn.zero_async(compute_stream);
    reset_spec_state();  // incl. verify split-K counters and the MTP graph re-arm
    chk_cuda(cudaStreamSynchronize(compute_stream), "cudaStreamSynchronize(reset_done)");
  });
}

uint32_t ErallmCudaEngine::read_greedy_next_token() {
  if (tok_ready_pending) {  // decode_one queued the D2H and recorded `tok_ready_ev` after its LAST write
    tok_ready_pending = false;
    // Waits for the deferred MTP append and the `mtp_last_h` copy too: an async fault surfaces here, inside
    // the same public call, while its latch is still armed.
    chk_cuda(cudaEventSynchronize(tok_ready_ev), "cudaEventSynchronize(tok_ready)");
    return static_cast<uint32_t>(*next_tok_pin.ptr());
  }
  chk_cuda(cudaMemcpyAsync(next_tok_pin.ptr(), next_tok_buf.ptr(), sizeof(int64_t),
                           cudaMemcpyDeviceToHost, compute_stream),
           "cudaMemcpyAsync(next_tok_8B)");
  chk_cuda(cudaStreamSynchronize(compute_stream), "cudaStreamSynchronize(greedy)");
  return static_cast<uint32_t>(*next_tok_pin.ptr());
}

void ErallmCudaEngine::copy_logits_to_host(float* out_logits, size_t logits_len) {
  if (out_logits == nullptr) throw std::runtime_error("out_logits is null");
  if (logits_len < static_cast<size_t>(vocab_size)) {
    throw std::runtime_error("logits_len smaller than vocab_size");
  }
  chk_cuda(
      cudaMemcpyAsync(out_logits, logits_buf.ptr(), static_cast<size_t>(vocab_size) * sizeof(float),
                      cudaMemcpyDeviceToHost, compute_stream),
      "cudaMemcpyAsync(logits_out)");
  chk_cuda(cudaStreamSynchronize(compute_stream), "cudaStreamSynchronize(logits_out)");
}

namespace {

// One public step on a validated, non-null `eng`: `run_latched_entry` binds this engine's profiler (null when OFF) and
// selects its device before any host callback or graph warmup (both restored on exit), runs `step(op_latch)` (which
// arms the latch right after its input validation), then `readback()`. The latch is disarmed only after the readback
// (which waits for every write of the step) AND the checked caller-device restore succeeded.
template <class Step, class Readback>
int32_t run_public_step(ErallmCudaEngine* eng, const char* fn, char* err_buf, size_t err_cap,
                        Step&& step, Readback&& readback) {
  try {
    erallm::run_latched_entry(eng->engine_corrupted, eng->device_id, eng->profiler.get(), fn,
                              [&](w6guard::CorruptOnUnwind& op_latch) {
                                step(op_latch);
                                readback();
                              });
    return 0;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return -1;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap,
                        "erallm_cuda step entry: unknown C++ exception");  // allocation-free
    return -1;
  }
}

}  // namespace

extern "C" {

int32_t erallm_cuda_engine_reset(ErallmCudaEngine* eng, char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {
    if (eng == nullptr) {
      erallm::write_c_err(err_buf, err_cap, "erallm_cuda_engine_reset: eng is null");
      return -1;
    }
    // Latched before the entry's first device / profiler call; cleared only after reset() and the restore succeeded.
    erallm::run_reset_entry(eng->engine_corrupted, eng->device_id, eng->profiler.get(),
                            "erallm_cuda_engine_reset", [eng] { eng->reset(); });
    return 0;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return -1;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_engine_reset: unknown C++ exception");
    return -1;
  }
}

int32_t erallm_cuda_prefill(ErallmCudaEngine* eng, const uint32_t* token_ids, size_t n_tokens,
                            uint32_t* out_next_token, char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  if (eng == nullptr || token_ids == nullptr || out_next_token == nullptr) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_prefill: null pointer argument");
    return -1;
  }
  if (n_tokens == 0u) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_prefill: n_tokens must be >= 1");
    return -1;
  }
  return run_public_step(
      eng, "erallm_cuda_prefill", err_buf, err_cap,
      [&](w6guard::CorruptOnUnwind& latch) { eng->prefill_all(token_ids, n_tokens, latch); },
      [&] { *out_next_token = eng->read_greedy_next_token(); });
}

int32_t erallm_cuda_decode_step(ErallmCudaEngine* eng, uint32_t token_id, uint32_t* out_next_token,
                                char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  if (eng == nullptr || out_next_token == nullptr) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_decode_step: null pointer argument");
    return -1;
  }
  return run_public_step(
      eng, "erallm_cuda_decode_step", err_buf, err_cap,
      [&](w6guard::CorruptOnUnwind& latch) { eng->decode_one(token_id, latch); },
      [&] { *out_next_token = eng->read_greedy_next_token(); });
}

int32_t erallm_cuda_prefill_logits(ErallmCudaEngine* eng, const uint32_t* token_ids,
                                   size_t n_tokens, float* out_logits, size_t logits_len,
                                   char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  if (eng == nullptr || token_ids == nullptr || out_logits == nullptr) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_prefill_logits: null pointer argument");
    return -1;
  }
  if (n_tokens == 0u) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_prefill_logits: n_tokens must be >= 1");
    return -1;
  }
  if (logits_len < static_cast<size_t>(eng->vocab_size)) {
    erallm::write_c_err(err_buf, err_cap,
                        "erallm_cuda_prefill_logits: logits_len smaller than vocab_size");
    return -1;
  }
  return run_public_step(
      eng, "erallm_cuda_prefill_logits", err_buf, err_cap,
      [&](w6guard::CorruptOnUnwind& latch) { eng->prefill_all(token_ids, n_tokens, latch); },
      [&] { eng->copy_logits_to_host(out_logits, logits_len); });
}

int32_t erallm_cuda_decode_step_logits(ErallmCudaEngine* eng, uint32_t token_id, float* out_logits,
                                       size_t logits_len, char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  if (eng == nullptr || out_logits == nullptr) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_decode_step_logits: null pointer argument");
    return -1;
  }
  if (logits_len < static_cast<size_t>(eng->vocab_size)) {
    erallm::write_c_err(err_buf, err_cap,
                        "erallm_cuda_decode_step_logits: logits_len smaller than vocab_size");
    return -1;
  }
  return run_public_step(
      eng, "erallm_cuda_decode_step_logits", err_buf, err_cap,
      [&](w6guard::CorruptOnUnwind& latch) { eng->decode_one(token_id, latch); },
      [&] { eng->copy_logits_to_host(out_logits, logits_len); });
}

}  // extern "C"
