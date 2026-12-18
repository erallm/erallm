// CUDA Engine Decode Step: Fused HC4/GDN/STQ-GEMV, Dual-Slot PLE CUDA Graph Tail (0 D2D),
// GPU Embed Gather (4 KiB H2D), & Async Layer-0 PLE DMA.
// clang-format off
#include "cuda_engine_state.h"
#include "cuda_engine_spec.h"
#include "wave5_decode.cuh"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
// clang-format on

namespace erallm {

void AsyncPleCudaStreamer::init(VramTracker* tracker, void* host_ctx,
                                ErallmPleStepBatchBf16Fn ple_cb, uint32_t ple_embed_dim) {
  destroy();
  if (ple_embed_dim == 0u || ple_cb == nullptr) {
    throw std::runtime_error("AsyncPleCudaStreamer::init: invalid ple_embed_dim or callback");
  }
  host_ctx_ = host_ctx;
  ple_cb_ = ple_cb;
  ple_embed_dim_ = ple_embed_dim;
  try {
    chk_cuda(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking),
             "cudaStreamCreate(ple_copy)");
    for (int s = 0; s < 2; ++s) {
      host_bufs_[s].alloc(ple_embed_dim_);
      dev_bufs_[s].alloc_zero(tracker, ple_embed_dim_, false);
      chk_cuda(cudaEventCreateWithFlags(&ready_events_[s], cudaEventDisableTiming),
               "cudaEventCreate(ready)");
      chk_cuda(cudaEventCreateWithFlags(&consumed_events_[s], cudaEventDisableTiming),
               "cudaEventCreate(consumed)");
      has_ready_[s] = false;
      has_consumed_[s] = false;
      state_[s] = 0;
    }
    next_slot_ = 0;
    initialized_ = true;
  } catch (...) {
    destroy();
    throw;
  }
}

void AsyncPleCudaStreamer::destroy() noexcept {
  for (int s = 0; s < 2; ++s) {
    if (ready_events_[s] != nullptr) (void)cudaEventDestroy(ready_events_[s]);
    if (consumed_events_[s] != nullptr) (void)cudaEventDestroy(consumed_events_[s]);
    ready_events_[s] = nullptr;
    consumed_events_[s] = nullptr;
    has_ready_[s] = false;
    has_consumed_[s] = false;
    state_[s] = 0;
    host_bufs_[s].reset();
    dev_bufs_[s].reset();
  }
  if (copy_stream_ != nullptr) {
    (void)cudaStreamDestroy(copy_stream_);
    copy_stream_ = nullptr;
  }
  next_slot_ = 0;
  initialized_ = false;
}

void AsyncPleCudaStreamer::sync_and_reset_slots() {
  if (!initialized_) return;
  chk_cuda(cudaStreamSynchronize(copy_stream_), "cudaStreamSynchronize(ple_copy)");
  for (int s = 0; s < 2; ++s) {
    state_[s] = 0;
    has_ready_[s] = false;
    has_consumed_[s] = false;
  }
  next_slot_ = 0;
}

int AsyncPleCudaStreamer::enqueue_token(uint32_t token_id) {
  const int slot = next_slot_;
  if (state_[slot] != 0) {
    throw std::runtime_error("AsyncPleCudaStreamer: slot still active");
  }
  if (has_ready_[slot]) {
    chk_cuda(cudaEventSynchronize(ready_events_[slot]), "cudaEventSynchronize(ple_ready)");
  }
  const int32_t cb_rc = ple_cb_(host_ctx_, &token_id, 1u, 0u, host_bufs_[slot].ptr());
  if (cb_rc != 0) {
    throw std::runtime_error("AsyncPleCudaStreamer: host ple_step_batch_bf16 callback failed");
  }
  if (has_consumed_[slot]) {
    chk_cuda(cudaStreamWaitEvent(copy_stream_, consumed_events_[slot], 0),
             "cudaStreamWaitEvent(ple_consumed)");
  }
  chk_cuda(cudaMemcpyAsync(dev_bufs_[slot].ptr(), host_bufs_[slot].ptr(),
                           static_cast<size_t>(ple_embed_dim_) * sizeof(uint16_t),
                           cudaMemcpyHostToDevice, copy_stream_),
           "cudaMemcpyAsync(ple_h2d)");
  chk_cuda(cudaEventRecord(ready_events_[slot], copy_stream_), "cudaEventRecord(ple_ready)");
  has_ready_[slot] = true;
  state_[slot] = 1;
  next_slot_ = (slot + 1) & 1;
  return slot;
}

const uint16_t* AsyncPleCudaStreamer::acquire_on_compute_stream(int slot,
                                                                cudaStream_t compute_stream) {
  if (slot < 0 || slot >= 2 || state_[slot] != 1) {
    throw std::runtime_error("AsyncPleCudaStreamer: invalid acquire");
  }
  chk_cuda(cudaStreamWaitEvent(compute_stream, ready_events_[slot], 0),
           "cudaStreamWaitEvent(ple_ready)");
  state_[slot] = 2;
  return dev_bufs_[slot].ptr();
}

void AsyncPleCudaStreamer::mark_consumed(int slot, cudaStream_t compute_stream) {
  if (slot < 0 || slot >= 2 || state_[slot] != 2) {
    throw std::runtime_error("AsyncPleCudaStreamer: invalid mark_consumed");
  }
  chk_cuda(cudaEventRecord(consumed_events_[slot], compute_stream),
           "cudaEventRecord(ple_consumed)");
  has_consumed_[slot] = true;
  state_[slot] = 0;
}

}  // namespace erallm

using erallm::chk_cuda;
using erallm::HcLinearGpu;
using erallm::LayerWeightsGpu;
using erallm::StqMatrixGpu;

void ErallmCudaEngine::destroy_graphs() noexcept {
  if (graph_l0_exec != nullptr) {
    (void)cudaGraphExecDestroy(graph_l0_exec);
    graph_l0_exec = nullptr;
  }
  if (graph_l0 != nullptr) {
    (void)cudaGraphDestroy(graph_l0);
    graph_l0 = nullptr;
  }
  for (int s = 0; s < 2; ++s) {
    if (graph_tail_exec[s] != nullptr) {
      (void)cudaGraphExecDestroy(graph_tail_exec[s]);
      graph_tail_exec[s] = nullptr;
    }
    if (graph_tail[s] != nullptr) {
      (void)cudaGraphDestroy(graph_tail[s]);
      graph_tail[s] = nullptr;
    }
  }
  graphs_captured = false;
}

const uint16_t* ErallmCudaEngine::dequant_hc_w_bf16(const HcLinearGpu& w, cudaStream_t stream) {
  if (w.is_a8) {
    erallm::validate_hc_dequant_capacity(w.R, w.K, hc_dequant_scratch.count());
    chk_cuda(q4dec::launch_dequant_affine8_bf16(w.weight_u32.ptr(), w.scales_bf16.ptr(),
                                                w.biases_bf16.ptr(), hc_dequant_scratch.ptr(), w.R,
                                                w.K, stream),
             "launch_dequant_affine8_bf16");
    return hc_dequant_scratch.ptr();
  }
  return w.weight_bf16.ptr();
}

void ErallmCudaEngine::run_hc_forward_decode(const float* h_in, const float* w_norm,
                                             const HcLinearGpu& w_dn, const HcLinearGpu& w_up,
                                             const uint16_t* w_inj, uint16_t* inj_out,
                                             float* xa_f32_out, uint16_t* xa_bf16_out,
                                             bool pre_normed, cudaStream_t stream) {
  if (wave5_hc_splitk_on) {
    // Wave 5B split-K HC4 (2 launches/site, M = 1): affine-8b only, never the BF16 / cuBLAS path.
    if (!(hc_a8_ok && w_dn.is_a8 && w_up.is_a8)) {
      throw std::runtime_error("ERALLM_CUDA_WAVE5_HC_SPLITK=1 requires affine-8b/g64 HC linears");
    }
    if ((w_inj == nullptr) != (inj_out == nullptr)) {
      throw std::invalid_argument(
          "ERALLM_CUDA_WAVE5_HC_SPLITK=1 requires w_inj and inj_out both present or both null");
    }
    if (!pre_normed) {
      chk_cuda(q4dec::launch_hc_rms_norm(h_in, w_norm, hc_normed_bf16.ptr(), d, hc,
                                         cfg.rms_norm_eps, stream),
               "launch_hc_rms_norm");
    }
    chk_cuda(w5::launch_hc_down_up_a8_sk(
                 hc_normed_bf16.ptr(), w_dn.weight_u32.ptr(), w_dn.scales_bf16.ptr(),
                 w_dn.biases_bf16.ptr(), w_up.weight_u32.ptr(), w_up.scales_bf16.ptr(),
                 w_up.biases_bf16.ptr(), w_inj, inj_out, hc_dn_partials.ptr(), xa_f32_out,
                 xa_bf16_out, 1u, d, hc_lr, hc, stream),
             "launch_hc_down_up_a8_sk");
    return;
  }
  if (hc_a8_ok && w_dn.is_a8 && w_up.is_a8) {
    if (pre_normed) {
      chk_cuda(q4dec::launch_hc_down_up_a8(w_dn.weight_u32.ptr(), w_dn.scales_bf16.ptr(),
                                           w_dn.biases_bf16.ptr(), w_up.weight_u32.ptr(),
                                           w_up.scales_bf16.ptr(), w_up.biases_bf16.ptr(), w_inj,
                                           hc_normed_bf16.ptr(), hc_mix_bf16.ptr(), inj_out,
                                           xa_f32_out, xa_bf16_out, d, hc_lr, hc, stream),
               "launch_hc_down_up_a8");
    } else {
      chk_cuda(q4dec::launch_hc_forward_a8(
                   h_in, w_norm, w_dn.weight_u32.ptr(), w_dn.scales_bf16.ptr(),
                   w_dn.biases_bf16.ptr(), w_up.weight_u32.ptr(), w_up.scales_bf16.ptr(),
                   w_up.biases_bf16.ptr(), w_inj, hc_normed_bf16.ptr(), hc_mix_bf16.ptr(), inj_out,
                   xa_f32_out, xa_bf16_out, d, hc_lr, hc, cfg.rms_norm_eps, stream),
               "launch_hc_forward_a8");
    }
  } else {
    if (!pre_normed) {
      chk_cuda(q4dec::launch_hc_rms_norm(h_in, w_norm, hc_normed_bf16.ptr(), d, hc,
                                         cfg.rms_norm_eps, stream),
               "launch_hc_rms_norm");
    }
    const uint16_t* w_dn_bf = dequant_hc_w_bf16(w_dn, stream);
    cublas_linear_bf16(hc_normed_bf16.ptr(), w_dn_bf, hc_mix_bf16.ptr(), 1u, hc_lr, h_dim, stream);
    chk_cuda(q4pre::launch_div_silu_bf16_inplace(hc_mix_bf16.ptr(), hc_lr, static_cast<float>(hc),
                                                 stream),
             "launch_div_silu_bf16_inplace");
    const uint16_t* w_up_bf = dequant_hc_w_bf16(w_up, stream);
    cublas_linear_bf16(hc_mix_bf16.ptr(), w_up_bf, hc_up_tmp_bf16.ptr(), 1u, h_dim, hc_lr, stream);
    uint16_t* dst_bf = (xa_bf16_out != nullptr) ? xa_bf16_out : hc_xa_bf16.ptr();
    chk_cuda(q4dec::launch_hc_mix_mean_bf16_2d(hc_up_tmp_bf16.ptr(), hc_normed_bf16.ptr(), dst_bf,
                                               xa_f32_out, 1u, d, hc, stream),
             "launch_hc_mix_mean_bf16_2d");
    if (w_inj != nullptr && inj_out != nullptr) {
      cublas_linear_bf16(hc_normed_bf16.ptr(), w_inj, inj_out, 1u, hc, h_dim, stream);
      chk_cuda(q4pre::launch_div_2sigmoid_bf16_inplace(inj_out, hc, static_cast<float>(hc), stream),
               "launch_div_2sigmoid_bf16_inplace");
    }
  }
}

// -------------------------------------------------------------------------
// Single-Token Layer & Head Decode (100% Static Addresses -> CUDA Graph Capturable!)
// Returns true iff the next layer (or head) received pre-computed `hc_normed_bf16`.
// -------------------------------------------------------------------------
bool ErallmCudaEngine::run_layer_decode(uint32_t l_idx, bool pre_normed,
                                        const uint16_t* ple_override, cudaStream_t stream) {
  const LayerWeightsGpu& lw = layers[l_idx];

  if (lw.has_ple) {
    const uint16_t* eb_ptr = (ple_override != nullptr) ? ple_override : ple_in_buf.ptr();
    if (ple_weight_scale != 1.0f) {
      chk_cuda(q4pre::launch_scale_bf16(eb_ptr, ple_eb_scaled_buf.ptr(), ple_dim, ple_weight_scale,
                                        stream),
               "launch_scale_bf16(ple_decode)");
      eb_ptr = ple_eb_scaled_buf.ptr();
    }
    chk_cuda(ple_a8::launch_affine8_gemv_pair_m(eb_ptr, affine8_view(lw.ple_key_proj),
                                                affine8_view(lw.ple_value_proj),
                                                ple_keys_raw_buf.ptr(), ple_vals_buf.ptr(), 1u,
                                                h_dim, d, ple_dim, true, true, stream),
             "launch_affine8_gemv_pair_m(ple)");
    chk_cuda(q4pre::launch_ple_gate_norm_decode(
                 h_buf.ptr(), ple_keys_raw_buf.ptr(), ple_vals_buf.ptr(), lw.ple_norm_key.ptr(),
                 lw.ple_norm_query.ptr(), lw.ple_norm_conv.ptr(), ple_gated_buf.ptr(),
                 ple_normed_buf.ptr(), d, hc, cfg.rms_norm_eps, stream),
             "launch_ple_gate_norm_decode");
    chk_cuda(q4dec::launch_ple_conv_step(ple_gated_buf.ptr(), ple_normed_buf.ptr(),
                                         ple_conv_state.ptr(), lw.ple_conv1d.ptr(),
                                         ple_out_buf.ptr(), h_dim, ple_ck, ple_dil, stream),
             "launch_ple_conv_step");
    chk_cuda(q4pre::launch_add_inplace_f32(h_buf.ptr(), ple_out_buf.ptr(), h_dim, stream),
             "launch_add_inplace_f32(ple)");
    W6M("ple", stream);
    pre_normed = false;
  }

  // Attn Hyper-Connection Forward
  run_hc_forward_decode(h_buf.ptr(), lw.ha_norm.ptr(), lw.ha_dn, lw.ha_up, lw.ha_inj.ptr(),
                        hc_inj_bf16.ptr(), hc_xa_f32.ptr(), hc_xa_bf16.ptr(), pre_normed, stream);
  W6M("hc", stream);

  if (lw.is_linear) {
    if (!lw.gdn_in_proj_qkv
             .is_stq()) {  // Recipe B dense BF16 trunk (load enforces qkv / z share one kind)
      dense_gemv_m(lw.gdn_in_proj_qkv, hc_xa_f32.ptr(), d, gdn_qkv_buf.ptr(), gdn_conv_dim, 1u,
                   stream);
      dense_gemv_m(lw.gdn_in_proj_z, hc_xa_f32.ptr(), d, gdn_z_buf.ptr(), gdn_val_dim, 1u, stream);
    } else {
      trellis::BatchedDenseDesc desc{};
      desc.n_projs = 2u;
      desc.blk_offsets[0] = 0u;
      desc.n_cols[0] = lw.gdn_in_proj_qkv.N;
      desc.blk_offsets[1] = lw.gdn_in_proj_qkv.N >> 7u;
      desc.trellis_p[0] = lw.gdn_in_proj_qkv.trellis_u32.ptr();
      desc.suh_p[0] = lw.gdn_in_proj_qkv.suh_f16.ptr();
      desc.svh_p[0] = lw.gdn_in_proj_qkv.svh_f16.ptr();
      desc.y_out_p[0] = gdn_qkv_buf.ptr();

      desc.n_cols[1] = lw.gdn_in_proj_z.N;
      desc.blk_offsets[2] = desc.blk_offsets[1] + (lw.gdn_in_proj_z.N >> 7u);
      desc.trellis_p[1] = lw.gdn_in_proj_z.trellis_u32.ptr();
      desc.suh_p[1] = lw.gdn_in_proj_z.suh_f16.ptr();
      desc.svh_p[1] = lw.gdn_in_proj_z.svh_f16.ptr();
      desc.y_out_p[1] = gdn_z_buf.ptr();

      chk_cuda(
          w5::batched_dense_gemv_sel(wave5_l2_stream_on, lw.gdn_in_proj_qkv.rate_n, hc_xa_f32.ptr(),
                                     desc, dense_ws.ptr(), dense_ctrs.ptr(), d, sk_gdn_in, stream),
          "launch_trellis_batched_dense_gemv(gdn)");
    }
    W6M("gdn_in", stream);
    if (gdn_dv == 128u) {
      // Fused GDN path: conv+silu+ab (1 launch) -> recur -> fused rms_gated+gdn_out_proj (-60 launches/tok!)
      chk_cuda(
          q4dec::launch_gdn_conv_ab_and_recur_step(
              gdn_qkv_buf.ptr(), hc_xa_bf16.ptr(), lw.gdn_in_proj_a.ptr(), lw.gdn_in_proj_b.ptr(),
              gdn_a_buf.ptr(), gdn_b_buf.ptr(), gdn_conv_states[l_idx].ptr(), lw.gdn_conv1d.ptr(),
              lw.gdn_A_log.ptr(), lw.gdn_dt_bias.ptr(), gdn_states[l_idx].ptr(), gdn_conv_out.ptr(),
              gdn_y_raw.ptr(), gdn_conv_dim, gdn_ck, d, gdn_nk, gdn_nv, gdn_dk, gdn_dv, stream),
          "launch_gdn_conv_ab_and_recur_step");
      W6M("gdn_core", stream);
      if (!lw.gdn_out_proj.is_stq()) {
        chk_cuda(q4pre::launch_rms_gated_sigmoid_2d(gdn_y_raw.ptr(), gdn_z_buf.ptr(),
                                                    lw.gdn_norm.ptr(), gdn_out_in.ptr(), 1u, gdn_nv,
                                                    gdn_dv, cfg.rms_norm_eps, stream),
                 "launch_rms_gated_sigmoid_2d(gdn_out dense)");
        dense_gemv_m(lw.gdn_out_proj, gdn_out_in.ptr(), gdn_val_dim, branch_out.ptr(), d, 1u,
                     stream);
      } else {
        chk_cuda(
            w5::gdn_out_fused_gemv_sel(
                wave5_l2_stream_on, lw.gdn_out_proj.rate_n, gdn_y_raw.ptr(), gdn_z_buf.ptr(),
                lw.gdn_norm.ptr(), lw.gdn_out_proj.trellis_u32.ptr(), lw.gdn_out_proj.suh_f16.ptr(),
                lw.gdn_out_proj.svh_f16.ptr(), dense_ws.ptr(), dense_ctrs.ptr(), branch_out.ptr(),
                gdn_val_dim, d, sk_gdn_out, cfg.rms_norm_eps, stream),
            "launch_trellis_gdn_out_fused_gemv");
      }
      W6M("gdn_out", stream);
    } else {
      chk_cuda(q4dec::launch_bf16_gemv_pair(hc_xa_bf16.ptr(), lw.gdn_in_proj_a.ptr(),
                                            lw.gdn_in_proj_b.ptr(), gdn_a_buf.ptr(),
                                            gdn_b_buf.ptr(), gdn_nv, gdn_nv, d, true, true, stream),
               "launch_bf16_gemv_pair(gdn_ab)");
      chk_cuda(q4dec::launch_gdn_decode_step(
                   gdn_qkv_buf.ptr(), gdn_z_buf.ptr(), gdn_a_buf.ptr(), gdn_b_buf.ptr(),
                   gdn_conv_states[l_idx].ptr(), lw.gdn_conv1d.ptr(), lw.gdn_A_log.ptr(),
                   lw.gdn_dt_bias.ptr(), lw.gdn_norm.ptr(), gdn_states[l_idx].ptr(),
                   gdn_conv_out.ptr(), gdn_y_raw.ptr(), gdn_out_in.ptr(), gdn_conv_dim, gdn_ck,
                   gdn_nk, gdn_nv, gdn_dk, gdn_dv, cfg.rms_norm_eps, stream),
               "launch_gdn_decode_step");
      W6M("gdn_core", stream);
      if (!lw.gdn_out_proj.is_stq()) {
        dense_gemv_m(lw.gdn_out_proj, gdn_out_in.ptr(), gdn_val_dim, branch_out.ptr(), d, 1u,
                     stream);
      } else {
        chk_cuda(
            w5::dense_gemv_sel(wave5_l2_stream_on, lw.gdn_out_proj.rate_n, gdn_out_in.ptr(),
                               lw.gdn_out_proj.trellis_u32.ptr(), lw.gdn_out_proj.suh_f16.ptr(),
                               lw.gdn_out_proj.svh_f16.ptr(), dense_ws.ptr(), dense_ctrs.ptr(),
                               branch_out.ptr(), gdn_val_dim, d, sk_gdn_out, stream),
            "launch_trellis_dense_gemv(gdn_out)");
      }
      W6M("gdn_out", stream);
    }
  } else {
    const StqMatrixGpu* mats[4] = {&lw.qsa_q_proj, &lw.qsa_k_proj, &lw.qsa_v_proj,
                                   &lw.qsa_index_qk_proj};
    float* outs[4] = {qsa_q_buf.ptr(), qsa_k_buf.ptr(), qsa_v_buf.ptr(), qsa_idx_buf.ptr()};
    if (!lw.qsa_q_proj.is_stq()) {  // Recipe B dense BF16 (load enforces one kind across the quad)
      for (uint32_t i = 0u; i < 4u; ++i) {
        dense_gemv_m(*mats[i], hc_xa_f32.ptr(), d, outs[i], mats[i]->N, 1u, stream);
      }
    } else {
      trellis::BatchedDenseDesc desc{};
      desc.n_projs = 4u;
      desc.blk_offsets[0] = 0u;
      for (uint32_t i = 0u; i < 4u; ++i) {
        desc.n_cols[i] = mats[i]->N;
        desc.blk_offsets[i + 1u] = desc.blk_offsets[i] + (mats[i]->N >> 7u);
        desc.trellis_p[i] = mats[i]->trellis_u32.ptr();
        desc.suh_p[i] = mats[i]->suh_f16.ptr();
        desc.svh_p[i] = mats[i]->svh_f16.ptr();
        desc.y_out_p[i] = outs[i];
      }
      chk_cuda(
          w5::batched_dense_gemv_sel(wave5_l2_stream_on, lw.qsa_q_proj.rate_n, hc_xa_f32.ptr(),
                                     desc, dense_ws.ptr(), dense_ctrs.ptr(), d, sk_qsa_in, stream),
          "launch_trellis_batched_dense_gemv(qsa)");
    }
    W6M("qsa_in", stream);
    chk_cuda(
        q4dec::launch_qsa_decode_step(
            qsa_q_buf.ptr(), qsa_k_buf.ptr(), qsa_v_buf.ptr(), qsa_idx_buf.ptr(),
            lw.qsa_q_norm.ptr(), lw.qsa_k_norm.ptr(), lw.qsa_idx_q_norm.ptr(),
            lw.qsa_idx_k_norm.ptr(), cos_gpu.ptr(), sin_gpu.ptr(), pos_buf.ptr(), qsa_q_rot.ptr(),
            qsa_gate.ptr(), qsa_k_caches[l_idx].ptr(), qsa_v_caches[l_idx].ptr(),
            qsa_idx_q_rot.ptr(), idx_k_raw_caches[l_idx].ptr(), idx_k_pool_caches[l_idx].ptr(),
            qsa_pool_scores.ptr(), qsa_sel_cells.ptr(), qsa_sel_len.ptr(), qsa_part_out.ptr(),
            qsa_part_m.ptr(), qsa_part_l.ptr(), qsa_o_flat.ptr(), qsa_nq, qsa_nkv, qsa_hd, rot_dim,
            idx_nh, idx_hd, idx_kpool, idx_budget, static_cast<uint32_t>(max_seq), max_pools,
            qsa_split_s, cfg.rms_norm_eps, qsa_v2_on, stream),
        "launch_qsa_decode_step");
    W6M("qsa_attn", stream);
    if (!lw.qsa_o_proj.is_stq()) {
      dense_gemv_m(lw.qsa_o_proj, qsa_o_flat.ptr(), qsa_nq * qsa_hd, branch_out.ptr(), d, 1u,
                   stream);
    } else {
      chk_cuda(w5::dense_gemv_sel(wave5_l2_stream_on, lw.qsa_o_proj.rate_n, qsa_o_flat.ptr(),
                                  lw.qsa_o_proj.trellis_u32.ptr(), lw.qsa_o_proj.suh_f16.ptr(),
                                  lw.qsa_o_proj.svh_f16.ptr(), dense_ws.ptr(), dense_ctrs.ptr(),
                                  branch_out.ptr(), qsa_nq * qsa_hd, d, sk_qsa_out, stream),
               "launch_trellis_dense_gemv(qsa_out)");
    }
    W6M("qsa_out", stream);
  }

  // Fused Attn HC write + MLP HC RMSNorm (-40 launches/tok!)
  chk_cuda(w5::hc_write_rms_decode_sel(wave5_hc_splitk_on, h_buf.ptr(), branch_out.ptr(),
                                       hc_inj_bf16.ptr(), lw.hm_norm.ptr(), hc_hm_buf.ptr(),
                                       hc_normed_bf16.ptr(), d, hc, cfg.rms_norm_eps, stream),
           "launch_hc_write_and_rms_norm(attn->mlp)");
  W6M("hc", stream);

  run_hc_forward_decode(hc_hm_buf.ptr(), lw.hm_norm.ptr(), lw.hm_dn, lw.hm_up, lw.hm_inj.ptr(),
                        hc_inj_bf16.ptr(), hc_xa_f32.ptr(), hc_xa_bf16.ptr(), true, stream);
  W6M("hc", stream);

  chk_cuda(launch_router_m(lw, hc_xa_bf16.ptr(), rtr_logits_buf.ptr(), sh_logit_buf.ptr(),
                           topk_ids_buf.ptr(), topk_wts_buf.ptr(), 1u, stream),
           "launch_router_gemv_topk_shared");
  W6M("router", stream);

  chk_cuda(w5::ragged_moe_sel(
               wave5_l2_stream_on, hc_xa_f32.ptr(), topk_ids_buf.ptr(), topk_wts_buf.ptr(),
               lw.gate_rates.ptr(), lw.gate_trellis_p.ptr(), lw.gate_suh_p.ptr(),
               lw.gate_svh_p.ptr(), lw.up_rates.ptr(), lw.up_trellis_p.ptr(), lw.up_suh_p.ptr(),
               lw.up_svh_p.ptr(), lw.down_rates.ptr(), lw.down_trellis_p.ptr(), lw.down_suh_p.ptr(),
               lw.down_svh_p.ptr(), partials_gu.ptr(), counters_gu.ptr(), down_x_prep.ptr(),
               partials_dn.ptr(), counters_dn.ptr(), moe_out.ptr(), d, moe_i,
               moe_kernel_experts(lw), topk_total, sk_gu, sk_dn, stream),
           "launch_trellis_ragged_moe");
  if (!lw.sh_gate.is_stq()) {
    run_dense_shared_expert_m(lw, hc_xa_f32.ptr(), topk_wts_buf.ptr(), moe_out.ptr(), 1u, stream);
  }
  W6M("moe", stream);

  // Fused MLP HC write + next layer's Attn RMSNorm (or Head RMSNorm at final layer; skip if next has PLE!)
  const bool next_has_ple = (l_idx + 1u < nl) && layers[l_idx + 1u].has_ple;
  if (!next_has_ple) {
    const float* next_norm =
        (l_idx + 1u < nl) ? layers[l_idx + 1u].ha_norm.ptr() : head.hc_norm.ptr();
    chk_cuda(w5::hc_write_rms_decode_sel(wave5_hc_splitk_on, hc_hm_buf.ptr(), moe_out.ptr(),
                                         hc_inj_bf16.ptr(), next_norm, h_buf.ptr(),
                                         hc_normed_bf16.ptr(), d, hc, cfg.rms_norm_eps, stream),
             "launch_hc_write_and_rms_norm(mlp->next)");
    W6M("hc", stream);
    return true;
  }
  chk_cuda(q4dec::launch_hc_write(hc_hm_buf.ptr(), moe_out.ptr(), hc_inj_bf16.ptr(), h_buf.ptr(), d,
                                  hc, stream),
           "launch_hc_write(mlp)");
  W6M("hc", stream);
  return false;
}

void ErallmCudaEngine::run_head_decode(cudaStream_t stream, bool pre_normed) {
  run_hc_forward_decode(h_buf.ptr(), head.hc_norm.ptr(), head.hc_dn, head.hc_up, nullptr, nullptr,
                        hc_xa_f32.ptr(), nullptr, pre_normed, stream);
  W6M("head_hc", stream);
  if (!head.lm_head.is_stq()) {  // Recipe B affine-8b/g64 lm_head
    dense_gemv_m(head.lm_head, hc_xa_f32.ptr(), d, logits_buf.ptr(), vocab_size, 1u, stream);
  } else {
    chk_cuda(w5::dense_gemv_sel(wave5_l2_stream_on, head.lm_head.rate_n, hc_xa_f32.ptr(),
                                head.lm_head.trellis_u32.ptr(), head.lm_head.suh_f16.ptr(),
                                head.lm_head.svh_f16.ptr(), dense_ws.ptr(), dense_ctrs.ptr(),
                                logits_buf.ptr(), d, vocab_size, sk_lm, stream),
             "launch_trellis_dense_gemv(lm_head)");
  }
  W6M("lm_head", stream);
  chk_cuda(q4pre::launch_argmax_f32(logits_buf.ptr(), argmax_tmp_vals.ptr(), argmax_tmp_idxs.ptr(),
                                    next_tok_buf.ptr(), vocab_size, stream),
           "launch_argmax_f32");
  W6M("argmax", stream);
}

// -------------------------------------------------------------------------
// 2-Stage Static CUDA Graph Capture:
//   g0: GPU embed repeat+RMSNorm + Layer 0
//   gt[slot]: Layers 1..nl-1 (reading directly from ple_streamer slot, 0 D2D!) + Head + GPU Argmax
// -------------------------------------------------------------------------
void ErallmCudaEngine::ensure_cuda_graphs() {
  if (graphs_captured || !cuda_graph_enabled) return;

  chk_cuda(cudaStreamSynchronize(compute_stream), "cudaStreamSynchronize(pre_capture)");

  std::vector<std::vector<float>> saved_gdn(nl), saved_conv(nl);
  std::vector<std::vector<uint16_t>> saved_k0(nl), saved_v0(nl);
  std::vector<std::vector<float>> saved_ir0(nl), saved_ip0(nl);
  std::vector<float> saved_ple(ple_conv_state.count());
  std::vector<float> saved_h(h_buf.count());
  int32_t saved_pos = 0;
  unsigned long long saved_pstats[2] = {0ULL, 0ULL};
  const bool save_pstats = probit_on && probit_stats_dev.ptr() != nullptr;

  chk_cuda(cudaMemcpy(&saved_pos, pos_buf.ptr(), sizeof(int32_t), cudaMemcpyDeviceToHost),
           "save pos");
  if (save_pstats) {
    chk_cuda(cudaMemcpy(saved_pstats, probit_stats_dev.ptr(), sizeof(saved_pstats),
                        cudaMemcpyDeviceToHost),
             "save pstats");
  }
  chk_cuda(cudaMemcpy(saved_ple.data(), ple_conv_state.ptr(), saved_ple.size() * sizeof(float),
                      cudaMemcpyDeviceToHost),
           "save ple");
  chk_cuda(cudaMemcpy(saved_h.data(), h_buf.ptr(), saved_h.size() * sizeof(float),
                      cudaMemcpyDeviceToHost),
           "save h");

  for (uint32_t l_idx = 0u; l_idx < nl; ++l_idx) {
    if (layers[l_idx].is_linear) {
      saved_gdn[l_idx].resize(gdn_states[l_idx].count());
      saved_conv[l_idx].resize(gdn_conv_states[l_idx].count());
      chk_cuda(cudaMemcpy(saved_gdn[l_idx].data(), gdn_states[l_idx].ptr(),
                          saved_gdn[l_idx].size() * sizeof(float), cudaMemcpyDeviceToHost),
               "save gdn");
      chk_cuda(cudaMemcpy(saved_conv[l_idx].data(), gdn_conv_states[l_idx].ptr(),
                          saved_conv[l_idx].size() * sizeof(float), cudaMemcpyDeviceToHost),
               "save conv");
    } else {
      const size_t kv_row = static_cast<size_t>(qsa_nkv) * qsa_hd;
      saved_k0[l_idx].resize(kv_row);
      saved_v0[l_idx].resize(kv_row);
      saved_ir0[l_idx].resize(idx_hd);
      saved_ip0[l_idx].resize(idx_hd);
      chk_cuda(cudaMemcpy(saved_k0[l_idx].data(), qsa_k_caches[l_idx].ptr(),
                          kv_row * sizeof(uint16_t), cudaMemcpyDeviceToHost),
               "save k0");
      chk_cuda(cudaMemcpy(saved_v0[l_idx].data(), qsa_v_caches[l_idx].ptr(),
                          kv_row * sizeof(uint16_t), cudaMemcpyDeviceToHost),
               "save v0");
      chk_cuda(cudaMemcpy(saved_ir0[l_idx].data(), idx_k_raw_caches[l_idx].ptr(),
                          idx_hd * sizeof(float), cudaMemcpyDeviceToHost),
               "save ir0");
      chk_cuda(cudaMemcpy(saved_ip0[l_idx].data(), idx_k_pool_caches[l_idx].ptr(),
                          idx_hd * sizeof(float), cudaMemcpyDeviceToHost),
               "save ip0");
    }
  }

  // Warmup and capture run real layer passes (recurrent / conv / KV row 0 / `h_buf` / `pos_buf`): from here every
  // exit restores the saved state (checked `finish()` on success; a failed restore latches `engine_corrupted`),
  // and any failure first drops partially created graphs / graph execs.
  auto restore_guard = w6guard::make_restore_on_exit(engine_corrupted, [&]() -> bool {
    const bool drained = cudaStreamSynchronize(compute_stream) == cudaSuccess;
    for (uint32_t l_idx = 0u; l_idx < nl; ++l_idx) {
      if (layers[l_idx].is_linear) {
        chk_cuda(cudaMemcpy(gdn_states[l_idx].ptr(), saved_gdn[l_idx].data(),
                            saved_gdn[l_idx].size() * sizeof(float), cudaMemcpyHostToDevice),
                 "restore gdn");
        chk_cuda(cudaMemcpy(gdn_conv_states[l_idx].ptr(), saved_conv[l_idx].data(),
                            saved_conv[l_idx].size() * sizeof(float), cudaMemcpyHostToDevice),
                 "restore conv");
      } else {
        const size_t kv_row = static_cast<size_t>(qsa_nkv) * qsa_hd;
        chk_cuda(cudaMemcpy(qsa_k_caches[l_idx].ptr(), saved_k0[l_idx].data(),
                            kv_row * sizeof(uint16_t), cudaMemcpyHostToDevice),
                 "restore k0");
        chk_cuda(cudaMemcpy(qsa_v_caches[l_idx].ptr(), saved_v0[l_idx].data(),
                            kv_row * sizeof(uint16_t), cudaMemcpyHostToDevice),
                 "restore v0");
        chk_cuda(cudaMemcpy(idx_k_raw_caches[l_idx].ptr(), saved_ir0[l_idx].data(),
                            idx_hd * sizeof(float), cudaMemcpyHostToDevice),
                 "restore ir0");
        chk_cuda(cudaMemcpy(idx_k_pool_caches[l_idx].ptr(), saved_ip0[l_idx].data(),
                            idx_hd * sizeof(float), cudaMemcpyHostToDevice),
                 "restore ip0");
      }
    }
    chk_cuda(cudaMemcpy(ple_conv_state.ptr(), saved_ple.data(), saved_ple.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "restore ple");
    chk_cuda(cudaMemcpy(h_buf.ptr(), saved_h.data(), saved_h.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "restore h");
    chk_cuda(cudaMemcpy(pos_buf.ptr(), &saved_pos, sizeof(int32_t), cudaMemcpyHostToDevice),
             "restore pos");
    if (save_pstats) {
      chk_cuda(cudaMemcpy(probit_stats_dev.ptr(), saved_pstats, sizeof(saved_pstats),
                          cudaMemcpyHostToDevice),
               "restore pstats");
    }
    dense_ctrs.zero_async(compute_stream);
    counters_gu.zero_async(compute_stream);
    counters_dn.zero_async(compute_stream);
    chk_cuda(cudaStreamSynchronize(compute_stream), "cudaStreamSynchronize(post_restore)");
    return drained;
  });
  struct GraphDrop {
    ErallmCudaEngine* e;
    bool armed;
    ~GraphDrop() {
      if (armed) e->destroy_graphs();
    }
  } graph_drop{this, true};

  const int32_t zero_pos = 0;
  chk_cuda(cudaMemcpy(pos_buf.ptr(), &zero_pos, sizeof(int32_t), cudaMemcpyHostToDevice),
           "zero pos");

  auto run_l0_with_embed = [&](cudaStream_t st) -> bool {
    const bool l0_fuse = !layers[0].has_ple;
    chk_cuda(q4dec::launch_embed_repeat_hc_and_rms_norm(
                 emb_bf16_dev.ptr(), l0_fuse ? layers[0].ha_norm.ptr() : nullptr, h_buf.ptr(),
                 l0_fuse ? hc_normed_bf16.ptr() : nullptr, d, hc, cfg.rms_norm_eps, st),
             "launch_embed_repeat_hc_and_rms_norm");
    return run_layer_decode(0u, l0_fuse, nullptr, st);
  };

  // 2 warmup passes before graph capture
  for (int w = 0; w < 2; ++w) {
    bool pn = run_l0_with_embed(compute_stream);
    const uint16_t* ple_p = has_ple_l1 ? ple_streamer.dev_buf_ptr(w & 1) : nullptr;
    for (uint32_t li = 1u; li < nl; ++li) {
      pn = run_layer_decode(li, pn, (li == 1u) ? ple_p : nullptr, compute_stream);
    }
    run_head_decode(compute_stream, pn);
  }
  chk_cuda(cudaStreamSynchronize(compute_stream), "cudaStreamSynchronize(warmup)");

  // Capture Graph 0 (GPU embed + Layer 0)
  bool l0_out_pre_normed = false;
  chk_cuda(cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal),
           "BeginCapture(g0)");
  try {
    l0_out_pre_normed = run_l0_with_embed(compute_stream);
  } catch (...) {
    cudaGraph_t tmp = nullptr;
    (void)cudaStreamEndCapture(compute_stream, &tmp);
    if (tmp != nullptr) (void)cudaGraphDestroy(tmp);
    throw;
  }
  chk_cuda(cudaStreamEndCapture(compute_stream, &graph_l0), "EndCapture(g0)");
  chk_cuda(cudaGraphInstantiate(&graph_l0_exec, graph_l0, 0), "GraphInstantiate(g0)");

  // Capture Dual-Slot Graph Tail (slot 0 & slot 1 directly read ple_streamer.dev_buf_ptr(slot), 0 D2D copy!)
  const int n_tails = has_ple_l1 ? 2 : 1;
  for (int slot = 0; slot < n_tails; ++slot) {
    const uint16_t* ple_p = has_ple_l1 ? ple_streamer.dev_buf_ptr(slot) : nullptr;
    chk_cuda(cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal),
             "BeginCapture(gt)");
    try {
      bool pn = l0_out_pre_normed;
      for (uint32_t li = 1u; li < nl; ++li) {
        pn = run_layer_decode(li, pn, (li == 1u) ? ple_p : nullptr, compute_stream);
      }
      run_head_decode(compute_stream, pn);
    } catch (...) {
      cudaGraph_t tmp = nullptr;
      (void)cudaStreamEndCapture(compute_stream, &tmp);
      if (tmp != nullptr) (void)cudaGraphDestroy(tmp);
      throw;
    }
    chk_cuda(cudaStreamEndCapture(compute_stream, &graph_tail[slot]), "EndCapture(gt)");
    chk_cuda(cudaGraphInstantiate(&graph_tail_exec[slot], graph_tail[slot], 0),
             "GraphInstantiate(gt)");
  }

  restore_guard.finish();  // checked restore of the pre-capture state; throws (latched) on failure
  graph_drop.armed = false;
  graphs_captured = true;
}

// -------------------------------------------------------------------------
// Single-Token Decode Step (Overlapped CPU PLE DMA behind Layer 0 Graph, 4 KiB Embed H2D, 0 PLE D2D)
// -------------------------------------------------------------------------
// `op_latch` belongs to the public operation (C ABI step or prefill): armed right after the input validation, before
// the speculation flush, any stateful host callback (PLE hasher, embed) or state write, and disarmed by the caller
// only after its host readback (which waits for `tok_ready_ev` / the stream) succeeded.
void ErallmCudaEngine::decode_one(uint32_t token_id, w6guard::CorruptOnUnwind& op_latch) {
  if (engine_corrupted) {
    throw std::runtime_error(
        "decode_one: engine state corrupted by prior recovery failure; reset() required");
  }
  if (pos >= max_seq) {
    throw std::runtime_error("Sequence pos reached max_seq=" + std::to_string(max_seq));
  }
  if (token_id >= vocab_size) {
    throw std::out_of_range("decode_one: token_id out of vocab range");
  }
  op_latch.arm();  // validation done: from here every exit before the caller's readback latches
  flush_dc_gdn_commit();
  if (spec) {
    spec->verify_pending = false;
    spec->verify_pending_m = 0u;
    spec->verify_pending_pos = -1;
  }
  tok_ready_pending = false;
  // Keep the MTP KV cache hole-free across serial decode and 1-token prefill suffixes: the entry for `pos - 1`
  // (`mtp_last_h`, this token) is enqueued after the main step, behind the next-token D2H (see below).
  bool mtp_append = false;
  if (spec && spec->mtp.loaded && spec->mtp_enabled && spec->mtp_has_last_h && pos > 0) {
    if (spec->mtp_kv_len == pos - 1 && spec->mtp_kv_len < max_seq) {
      mtp_append = true;
    } else {
      spec->mtp_has_last_h = false;
    }
  }
  if (cuda_graph_enabled) {
    ensure_cuda_graphs();
  }

  w6prof::EngineStep prof_step(profiler.get(), "dec_m1", compute_stream, 8000u);
  // 1. Start async CPU RAM Q4PLES1 decode + 4 KiB pinned H2D on copy_stream!
  const int ple_slot = has_ple_l1 ? ple_streamer.enqueue_token(token_id) : -1;
  if (has_ple_any && !has_ple_l1) {
    std::vector<uint16_t> ple_tmp(ple_dim);
    if (ple_step_batch_bf16(host_ctx, &token_id, 1u, 0u, ple_tmp.data()) != 0) {
      throw std::runtime_error("decode_one: host ple_step_batch_bf16 callback failed");
    }
    chk_cuda(cudaMemcpyAsync(ple_in_buf.ptr(), ple_tmp.data(),
                             static_cast<size_t>(ple_dim) * sizeof(uint16_t),
                             cudaMemcpyHostToDevice, compute_stream),
             "cudaMemcpyAsync(ple_sync_h2d)");
  }

  // 2. Host BF16 embed lookup -> 4 KiB async H2D (8x smaller than 32 KiB FP32!) + 4B pos update
  if (embed_lookup_bf16(host_ctx, &token_id, 1u, embed_bf16_pin.ptr()) != 0) {
    throw std::runtime_error("decode_one: host embed_lookup_bf16 callback failed");
  }
  *pos_pin.ptr() = pos;
  chk_cuda(cudaMemcpyAsync(emb_bf16_dev.ptr(), embed_bf16_pin.ptr(),
                           static_cast<size_t>(d) * sizeof(uint16_t), cudaMemcpyHostToDevice,
                           compute_stream),
           "cudaMemcpyAsync(embed_bf16_4KB)");
  chk_cuda(cudaMemcpyAsync(pos_buf.ptr(), pos_pin.ptr(), sizeof(int32_t), cudaMemcpyHostToDevice,
                           compute_stream),
           "cudaMemcpyAsync(pos)");

  // 3. Run GPU Embed + Layer 0 while copy_stream finishes PLE 4 KiB DMA!
  bool l0_pre_normed = false;
  if (graphs_captured) {
    chk_cuda(cudaGraphLaunch(graph_l0_exec, compute_stream), "cudaGraphLaunch(g0)");
  } else {
    const bool l0_fuse = !layers[0].has_ple;
    chk_cuda(q4dec::launch_embed_repeat_hc_and_rms_norm(
                 emb_bf16_dev.ptr(), l0_fuse ? layers[0].ha_norm.ptr() : nullptr, h_buf.ptr(),
                 l0_fuse ? hc_normed_bf16.ptr() : nullptr, d, hc, cfg.rms_norm_eps, compute_stream),
             "launch_embed_repeat_hc_and_rms_norm");
    W6M("embed", compute_stream);
    l0_pre_normed = run_layer_decode(0u, l0_fuse, nullptr, compute_stream);
  }

  // 4. Compute stream waits on ple_ready_event right before Layer 1 (ZERO D2D copy!)
  const uint16_t* dev_ple =
      (ple_slot >= 0) ? ple_streamer.acquire_on_compute_stream(ple_slot, compute_stream) : nullptr;

  // 5. Run Layers 1..39 + Final HC + STQ-K6 lm_head + GPU Argmax!
  if (graphs_captured) {
    const int tail_slot = (ple_slot >= 0) ? ple_slot : 0;
    chk_cuda(cudaGraphLaunch(graph_tail_exec[tail_slot], compute_stream), "cudaGraphLaunch(gt)");
  } else {
    bool pn = l0_pre_normed;
    for (uint32_t li = 1u; li < nl; ++li) {
      pn = run_layer_decode(li, pn, (li == 1u) ? dev_ple : nullptr, compute_stream);
    }
    run_head_decode(compute_stream, pn);
  }

  if (ple_slot >= 0) {
    ple_streamer.mark_consumed(ple_slot, compute_stream);
  }
  if (mtp_append) {
    // The next-token D2H is queued ahead of the MTP append; the append reads the device embedding
    // (`emb_bf16_dev`, rewritten only by the next step's stream-ordered H2D) and `mtp_last_h` before the copy below.
    chk_cuda(cudaMemcpyAsync(next_tok_pin.ptr(), next_tok_buf.ptr(), sizeof(int64_t),
                             cudaMemcpyDeviceToHost, compute_stream),
             "cudaMemcpyAsync(next_tok_8B, pre_mtp_append)");
    append_mtp_kv_dev(emb_bf16_dev.ptr(), static_cast<uint32_t>(pos - 1));
  }
  if (spec && spec->mtp.loaded && spec->mtp_enabled && spec->mtp_kv_len == pos) {
    chk_cuda(cudaMemcpyAsync(spec->mtp_last_h.ptr(), h_buf.ptr(),
                             static_cast<size_t>(h_dim) * sizeof(float), cudaMemcpyDeviceToDevice,
                             compute_stream),
             "save_decode_h_to_mtp_last_h");
    spec->mtp_has_last_h = true;
  } else if (spec) {
    spec->mtp_has_last_h = false;
  }
  if (mtp_append) {
    // Completion event AFTER the last persistent write (MTP append + `mtp_last_h`): the greedy readback waits on
    // it, so an async append fault surfaces inside this public call while its latch is armed.
    chk_cuda(cudaEventRecord(tok_ready_ev, compute_stream), "cudaEventRecord(tok_ready)");
    tok_ready_pending = true;
  }
  prof_step.commit(compute_stream);

  pos += 1;
}
