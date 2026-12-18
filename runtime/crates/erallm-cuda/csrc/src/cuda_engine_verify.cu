// Unified Multi-Row (M=1..6) Speculative Verify Engine & Static Per-M CUDA Graph Capture.
// clang-format off
#include "cuda_engine_spec.h"
#include "verify_moe_contract.h"
#include "trellis_smallm_mma_v2.cuh"
#include "wave5_decode.cuh"
#include "wave6_mtp_prefill.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
// clang-format on

using erallm::chk_cuda;
using erallm::DeviceBuf;
using erallm::HcLinearGpu;
using erallm::LayerWeightsGpu;
using erallm::StqMatrixGpu;

// Small-M scratch view; mode 0 (default) makes every `*_v2` launcher forward to v1.
trellis::smv2::Ws erallm::smallm_ws_for(ErallmCudaEngine& eng, int mode) {
  auto& sp = *eng.spec;
  trellis::smv2::Ws w;
  w.mode = mode;
  w.ws = sp.smallm_ws.ptr();
  w.ctrs = sp.smallm_ctrs.ptr();
  w.ws_floats = sp.smallm_ws.count();
  w.ctr_slots = sp.smallm_ctrs.count();
  return w;
}

vx::VxWs ErallmCudaEngine::vx_ws_view() {
  auto& sp = *spec;
  vx::VxWs w;
  w.ws = sp.vx_ws.ptr();
  w.ws_floats = sp.vx_ws.count();
  w.ctrs = sp.vx_ctrs.ptr();
  w.ctr_slots = sp.vx_ctrs.count();
  return w;
}

vx::VxMoeBufs ErallmCudaEngine::vx_moe_bufs() {
  auto& sp = *spec;
  vx::VxMoeBufs b;
  b.u_count = sp.vx_u_count.ptr();
  b.u_eids = sp.vx_u_eids.ptr();
  b.u_mask = sp.vx_u_mask.ptr();
  b.u_wt = sp.vx_u_wt.ptr();
  b.u_slot = sp.vx_u_slot.ptr();
  b.part_gu = sp.vx_part_gu.ptr();
  b.ctr_gu = sp.vx_ctr_gu.ptr();
  b.down_x = sp.vx_down_x.ptr();
  b.part_dn = sp.vx_part_dn.ptr();
  b.ctr_dn = sp.vx_ctr_dn.ptr();
  b.slot_out = sp.vx_slot_out.ptr();
  b.max_u = sp.vx_max_u;
  return b;
}

// Upload per-row M = 1 positions `base + t` for t < M ONLY (`vx::fill_vx_pos`) used by the exact per-row QSA pipeline.
static_assert(vx::kMaxVerifyM == vx::VX_MAX_M && vx::kMaxVerifyM == erallm::SPEC_M_MAX,
              "verify M bound mismatch");
static void upload_vx_pos(erallm::SpecVerifyState& sp, int32_t base, uint32_t M,
                          cudaStream_t stream) {
  if (!vx::fill_vx_pos(sp.vx_pos_pin.ptr(), base, M))
    throw std::runtime_error("upload_vx_pos: invalid base / M");
  chk_cuda(
      cudaMemcpyAsync(sp.vx_pos_dev.ptr(), sp.vx_pos_pin.ptr(),
                      static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
      "cudaMemcpyAsync(vx_pos)");
}

void ErallmCudaEngine::run_hc_forward_verify_m(const float* h_in, const float* w_norm,
                                               const HcLinearGpu& w_dn, const HcLinearGpu& w_up,
                                               const uint16_t* w_inj, uint16_t* inj_out,
                                               float* xa_f32_out, uint16_t* xa_bf16_out, uint32_t M,
                                               bool pre_normed, cudaStream_t stream) {
  auto& sp = *spec;
  const bool use_a8 = hc_a8_ok && w_dn.is_a8 && w_up.is_a8;
  if (wave5_hc_splitk_on) {
    // Wave 5B split-K HC4: same kernels and per-token mapping as M = 1 decode (0-ULP M = 1 == M = 2..6).
    if (!use_a8)
      throw std::runtime_error("ERALLM_CUDA_WAVE5_HC_SPLITK=1 requires affine-8b/g64 HC linears");
    if ((w_inj == nullptr) != (inj_out == nullptr)) {
      throw std::invalid_argument(
          "ERALLM_CUDA_WAVE5_HC_SPLITK=1 requires w_inj and inj_out both present or both null");
    }
    if (!pre_normed) {
      chk_cuda(q4spec::launch_hc_rms_norm_m(h_in, w_norm, sp.hc_normed_m.ptr(), M, d, hc,
                                            cfg.rms_norm_eps, stream),
               "launch_hc_rms_norm_m");
    }
    chk_cuda(w5::launch_hc_down_up_a8_sk(
                 sp.hc_normed_m.ptr(), w_dn.weight_u32.ptr(), w_dn.scales_bf16.ptr(),
                 w_dn.biases_bf16.ptr(), w_up.weight_u32.ptr(), w_up.scales_bf16.ptr(),
                 w_up.biases_bf16.ptr(), w_inj, inj_out, hc_dn_partials.ptr(), xa_f32_out,
                 xa_bf16_out, M, d, hc_lr, hc, stream),
             "launch_hc_down_up_a8_sk(verify)");
    return;
  }
  if (use_a8) {
    if (!pre_normed) {
      chk_cuda(q4spec::launch_hc_rms_norm_m(h_in, w_norm, sp.hc_normed_m.ptr(), M, d, hc,
                                            cfg.rms_norm_eps, stream),
               "launch_hc_rms_norm_m");
    }
    chk_cuda(
        q4spec::launch_hc_down_inj_a8_m(sp.hc_normed_m.ptr(), w_dn.weight_u32.ptr(),
                                        w_dn.scales_bf16.ptr(), w_dn.biases_bf16.ptr(), w_inj,
                                        sp.hc_mix_m.ptr(), inj_out, M, h_dim, hc_lr, hc, stream),
        "launch_hc_down_inj_a8_m");
    chk_cuda(q4spec::launch_hc_up_mix_a8_m(sp.hc_normed_m.ptr(), sp.hc_mix_m.ptr(),
                                           w_up.weight_u32.ptr(), w_up.scales_bf16.ptr(),
                                           w_up.biases_bf16.ptr(), xa_f32_out, xa_bf16_out, M, d,
                                           hc, hc_lr, stream),
             "launch_hc_up_mix_a8_m");
    return;
  }

  // Fallback for exotic synthetic non-(8b, g64) test configs: exact per-row HC decode
  for (uint32_t t = 0u; t < M; ++t) {
    run_hc_forward_decode(
        h_in + static_cast<size_t>(t) * h_dim, w_norm, w_dn, w_up, w_inj,
        (inj_out != nullptr) ? (inj_out + static_cast<size_t>(t) * hc) : nullptr,
        xa_f32_out + static_cast<size_t>(t) * d,
        (xa_bf16_out != nullptr) ? (xa_bf16_out + static_cast<size_t>(t) * d) : nullptr, false,
        stream);
  }
}

bool ErallmCudaEngine::run_layer_verify_m(const LayerWeightsGpu& lw, uint32_t l_idx, uint32_t M,
                                          bool is_mtp, uint32_t mtp_kv_base, uint32_t mtp_rope_base,
                                          bool pre_normed, cudaStream_t stream) {
  auto& sp = *spec;

  // Optional Layer-1 PLE injection with delayed-commit dilated conv (main model only)
  if (!is_mtp && lw.has_ple) {
    chk_cuda(q4spec::launch_ple_dc_verify_m(
                 sp.ctl_dev.ptr(), sp.ple_in_m.ptr(), sp.ple_eb_scaled_m.ptr(),
                 affine8_view(lw.ple_key_proj), affine8_view(lw.ple_value_proj),
                 lw.ple_norm_key.ptr(), lw.ple_norm_query.ptr(), lw.ple_norm_conv.ptr(),
                 lw.ple_conv1d.ptr(), sp.h_m.ptr(), sp.ple_keys_raw_m.ptr(), sp.ple_vals_m.ptr(),
                 sp.ple_gated_m.ptr(), sp.ple_normed_m.ptr(), ple_conv_state.ptr(),
                 sp.ple_dc_normed[0].ptr(), sp.ple_dc_normed[1].ptr(), sp.ple_out_m.ptr(), M, d, hc,
                 ple_dim, ple_ck, ple_dil, ple_weight_scale, cfg.rms_norm_eps, stream),
             "launch_ple_dc_verify_m");
    W6M("ple", stream);
    pre_normed = false;
  }

  // 1. Attention HC4 forward
  run_hc_forward_verify_m(sp.h_m.ptr(), lw.ha_norm.ptr(), lw.ha_dn, lw.ha_up, lw.ha_inj.ptr(),
                          sp.hc_inj_m.ptr(), sp.hc_xa_f32_m.ptr(), sp.hc_xa_bf16_m.ptr(), M,
                          pre_normed, stream);
  W6M("hc", stream);

  // 2. Attention branch (Delayed-Commit GDN OR Causal QSA). Dense projections run the M=1-exact multi-row
  //    kernels with the M = 1 decode splits, so every row is bit-identical to serial decode.
  const vx::VxWs vw = vx_ws_view();
  if (lw.is_linear) {
    if (!lw.gdn_in_proj_qkv.is_stq()) {  // Recipe B dense BF16: the M-row twin of the decode GEMV
      dense_gemv_m(lw.gdn_in_proj_qkv, sp.hc_xa_f32_m.ptr(), d, sp.gdn_qkv_m.ptr(), gdn_conv_dim, M,
                   stream);
      dense_gemv_m(lw.gdn_in_proj_z, sp.hc_xa_f32_m.ptr(), d, sp.gdn_z_m.ptr(), gdn_val_dim, M,
                   stream);
    } else {
      trellis::BatchedDenseDesc b{};
      b.n_projs = 2u;
      b.blk_offsets[0] = 0u;
      b.n_cols[0] = lw.gdn_in_proj_qkv.N;
      b.blk_offsets[1] = lw.gdn_in_proj_qkv.N >> 7u;
      b.trellis_p[0] = lw.gdn_in_proj_qkv.trellis_u32.ptr();
      b.suh_p[0] = lw.gdn_in_proj_qkv.suh_f16.ptr();
      b.svh_p[0] = lw.gdn_in_proj_qkv.svh_f16.ptr();
      b.y_out_p[0] = sp.gdn_qkv_m.ptr();
      b.n_cols[1] = lw.gdn_in_proj_z.N;
      b.blk_offsets[2] = b.blk_offsets[1] + (lw.gdn_in_proj_z.N >> 7u);
      b.trellis_p[1] = lw.gdn_in_proj_z.trellis_u32.ptr();
      b.suh_p[1] = lw.gdn_in_proj_z.suh_f16.ptr();
      b.svh_p[1] = lw.gdn_in_proj_z.svh_f16.ptr();
      b.y_out_p[1] = sp.gdn_z_m.ptr();
      chk_cuda(vx::launch_vx_batched_gemv(lw.gdn_in_proj_qkv.rate_n, sp.hc_xa_f32_m.ptr(), b, M, d,
                                          sk_gdn_in, vw, stream),
               "launch_vx_batched_gemv(gdn_in)");
    }
    W6M("gdn_in", stream);

    chk_cuda(q4spec::launch_gdn_dc_verify_all(
                 sp.ctl_dev.ptr(), sp.gdn_qkv_m.ptr(), sp.gdn_z_m.ptr(), sp.hc_xa_bf16_m.ptr(),
                 lw.gdn_in_proj_a.ptr(), lw.gdn_in_proj_b.ptr(), sp.gdn_a_m.ptr(), sp.gdn_b_m.ptr(),
                 gdn_conv_states[l_idx].ptr(), sp.gdn_dc_qkv[0][l_idx].ptr(),
                 sp.gdn_dc_qkv[1][l_idx].ptr(), lw.gdn_conv1d.ptr(), lw.gdn_A_log.ptr(),
                 lw.gdn_dt_bias.ptr(), lw.gdn_norm.ptr(), gdn_states[l_idx].ptr(),
                 sp.gdn_dc_k[0][l_idx].ptr(), sp.gdn_dc_delta[0][l_idx].ptr(),
                 sp.gdn_dc_g[0][l_idx].ptr(), sp.gdn_dc_k[1][l_idx].ptr(),
                 sp.gdn_dc_delta[1][l_idx].ptr(), sp.gdn_dc_g[1][l_idx].ptr(),
                 sp.gdn_conv_out_m.ptr(), sp.gdn_y_raw_m.ptr(), sp.gdn_out_in_m.ptr(), M,
                 gdn_conv_dim, gdn_ck, d, gdn_nk, gdn_nv, gdn_dk, gdn_dv, cfg.rms_norm_eps, stream),
             "launch_gdn_dc_verify_all");
    W6M("gdn_core", stream);

    const auto& wo = lw.gdn_out_proj;
    if (!wo.is_stq()) {
      if (gdn_dv ==
          128u) {  // same gated-norm producer as decode's dense path (decode has no `out_in` here)
        chk_cuda(q4pre::launch_rms_gated_sigmoid_2d(sp.gdn_y_raw_m.ptr(), sp.gdn_z_m.ptr(),
                                                    lw.gdn_norm.ptr(), sp.gdn_out_in_m.ptr(), M,
                                                    gdn_nv, gdn_dv, cfg.rms_norm_eps, stream),
                 "launch_rms_gated_sigmoid_2d(gdn_out dense verify)");
      }
      dense_gemv_m(wo, sp.gdn_out_in_m.ptr(), gdn_val_dim, sp.branch_out_m.ptr(), d, M, stream);
      W6M("gdn_out", stream);
    } else if (gdn_dv == 128u) {
      chk_cuda(vx::launch_vx_gdn_out_fused(
                   wo.rate_n, sp.gdn_y_raw_m.ptr(), sp.gdn_z_m.ptr(), lw.gdn_norm.ptr(),
                   wo.trellis_u32.ptr(), wo.suh_f16.ptr(), wo.svh_f16.ptr(), sp.branch_out_m.ptr(),
                   M, gdn_val_dim, d, sk_gdn_out, cfg.rms_norm_eps, vw, stream),
               "launch_vx_gdn_out_fused");
      W6M("gdn_out", stream);
    } else {
      chk_cuda(vx::launch_vx_dense_gemv(wo.rate_n, sp.gdn_out_in_m.ptr(), wo.trellis_u32.ptr(),
                                        wo.suh_f16.ptr(), wo.svh_f16.ptr(), sp.branch_out_m.ptr(),
                                        M, gdn_val_dim, d, sk_gdn_out, vw, stream),
               "launch_vx_dense_gemv(gdn_out)");
      W6M("gdn_out", stream);
    }
  } else {
    const StqMatrixGpu* mats[4] = {&lw.qsa_q_proj, &lw.qsa_k_proj, &lw.qsa_v_proj,
                                   &lw.qsa_index_qk_proj};
    float* outs[4] = {sp.qsa_q_m.ptr(), sp.qsa_k_m.ptr(), sp.qsa_v_m.ptr(), sp.qsa_idx_m.ptr()};
    const bool same_rate = mats[0]->rate_n == mats[1]->rate_n &&
                           mats[0]->rate_n == mats[2]->rate_n && mats[0]->rate_n == mats[3]->rate_n;
    const bool any_dense =
        !mats[0]->is_stq() || !mats[1]->is_stq() || !mats[2]->is_stq() || !mats[3]->is_stq();
    if (any_dense) {  // Recipe B dense BF16 (per matrix; an MTP head may mix STQ and non-STQ)
      for (uint32_t i = 0u; i < 4u; ++i) {
        if (!mats[i]->is_stq()) {
          dense_gemv_m(*mats[i], sp.hc_xa_f32_m.ptr(), d, outs[i], mats[i]->N, M, stream);
        } else {
          chk_cuda(vx::launch_vx_dense_gemv(mats[i]->rate_n, sp.hc_xa_f32_m.ptr(),
                                            mats[i]->trellis_u32.ptr(), mats[i]->suh_f16.ptr(),
                                            mats[i]->svh_f16.ptr(), outs[i], M, d, mats[i]->N,
                                            sk_qsa_in, vw, stream),
                   "launch_vx_dense_gemv(qsa_in mixed)");
        }
      }
      W6M("qsa_in", stream);
    } else if (!is_mtp || same_rate) {
      // Main model: always the batched kernel, exactly like `run_layer_decode` (rate of q_proj).
      trellis::BatchedDenseDesc b{};
      b.n_projs = 4u;
      b.blk_offsets[0] = 0u;
      for (uint32_t i = 0u; i < 4u; ++i) {
        b.n_cols[i] = mats[i]->N;
        b.blk_offsets[i + 1u] = b.blk_offsets[i] + (mats[i]->N >> 7u);
        b.trellis_p[i] = mats[i]->trellis_u32.ptr();
        b.suh_p[i] = mats[i]->suh_f16.ptr();
        b.svh_p[i] = mats[i]->svh_f16.ptr();
        b.y_out_p[i] = outs[i];
      }
      chk_cuda(vx::launch_vx_batched_gemv(mats[0]->rate_n, sp.hc_xa_f32_m.ptr(), b, M, d, sk_qsa_in,
                                          vw, stream),
               "launch_vx_batched_gemv(qsa_in)");
      W6M("qsa_in", stream);
    } else {
      for (uint32_t i = 0u; i < 4u; ++i) {
        chk_cuda(vx::launch_vx_dense_gemv(mats[i]->rate_n, sp.hc_xa_f32_m.ptr(),
                                          mats[i]->trellis_u32.ptr(), mats[i]->suh_f16.ptr(),
                                          mats[i]->svh_f16.ptr(), outs[i], M, d, mats[i]->N,
                                          sk_qsa_in, vw, stream),
                 "launch_vx_dense_gemv(mtp_qsa_in)");
        W6M("qsa_in", stream);
      }
    }

    // MTP draft layer (drafts only steer acceptance, never the emitted tokens). Rows at kv == rope (serial append,
    // maintain rows, chain steps, graph replay via `ctl[0]`) run the main layers' split-S flash-decode step per
    // row on the MTP caches, stream-ordered like the main verify loop: the multi-row kernel's single CTA per
    // (head, row) over every selected cell costs 0.17 ms per row at 512 context and 0.62 ms at 4096
    // (ERALLM_CUDA_PROFILE). Both maintain the same K / V / indexer-pool layout and pool rule.
    const bool mtp_rowwise =
        is_mtp && (sp.mtp_ctl_override != nullptr ? M == 1u : mtp_kv_base == mtp_rope_base);
    if (mtp_rowwise) {
      const int32_t* mtp_pos = sp.mtp_ctl_override;
      if (mtp_pos == nullptr) {
        chk_cuda(q4spec::launch_set_i32_seq(sp.mtp_pos_dev.ptr(), static_cast<int32_t>(mtp_kv_base),
                                            M, stream),
                 "launch_set_i32_seq(mtp_pos)");
        mtp_pos = sp.mtp_pos_dev.ptr();
      }
      for (uint32_t t = 0u; t < M; ++t) {
        chk_cuda(
            q4dec::launch_qsa_decode_step(
                sp.qsa_q_m.ptr() + static_cast<size_t>(t) * mats[0]->N,
                sp.qsa_k_m.ptr() + static_cast<size_t>(t) * mats[1]->N,
                sp.qsa_v_m.ptr() + static_cast<size_t>(t) * mats[2]->N,
                sp.qsa_idx_m.ptr() + static_cast<size_t>(t) * mats[3]->N, lw.qsa_q_norm.ptr(),
                lw.qsa_k_norm.ptr(), lw.qsa_idx_q_norm.ptr(), lw.qsa_idx_k_norm.ptr(),
                cos_gpu.ptr(), sin_gpu.ptr(), mtp_pos + t, qsa_q_rot.ptr(), qsa_gate.ptr(),
                sp.mtp.k_cache.ptr(), sp.mtp.v_cache.ptr(), qsa_idx_q_rot.ptr(),
                sp.mtp.idx_k_raw.ptr(), sp.mtp.idx_k_pool.ptr(), qsa_pool_scores.ptr(),
                qsa_sel_cells.ptr(), qsa_sel_len.ptr(), qsa_part_out.ptr(), qsa_part_m.ptr(),
                qsa_part_l.ptr(), sp.qsa_o_flat_m.ptr() + static_cast<size_t>(t) * qsa_nq * qsa_hd,
                qsa_nq, qsa_nkv, qsa_hd, rot_dim, idx_nh, idx_hd, idx_kpool, idx_budget,
                static_cast<uint32_t>(max_seq), max_pools, qsa_split_s, cfg.rms_norm_eps, qsa_v2_on,
                stream),
            "launch_qsa_decode_step(mtp row)");
      }
      W6M("qsa_attn", stream);
    } else if (is_mtp) {
      chk_cuda(q4spec::launch_qsa_verify_m(
                   sp.qsa_q_m.ptr(), sp.qsa_k_m.ptr(), sp.qsa_v_m.ptr(), sp.qsa_idx_m.ptr(),
                   lw.qsa_q_norm.ptr(), lw.qsa_k_norm.ptr(), lw.qsa_idx_q_norm.ptr(),
                   lw.qsa_idx_k_norm.ptr(), cos_gpu.ptr(), sin_gpu.ptr(), sp.mtp_ctl_override,
                   mtp_kv_base, mtp_rope_base, sp.qsa_q_rot_m.ptr(), sp.qsa_gate_m.ptr(),
                   sp.mtp.k_cache.ptr(), sp.mtp.v_cache.ptr(), sp.qsa_idx_q_rot_m.ptr(),
                   sp.mtp.idx_k_raw.ptr(), sp.mtp.idx_k_pool.ptr(), sp.qsa_pool_scores_m.ptr(),
                   sp.qsa_sel_cells_m.ptr(), sp.qsa_sel_len_m.ptr(), sp.qsa_o_flat_m.ptr(), M,
                   qsa_nq, qsa_nkv, qsa_hd, rot_dim, idx_nh, idx_hd, idx_kpool, idx_budget,
                   static_cast<uint32_t>(max_seq), max_pools, cfg.rms_norm_eps, qsa_v2_on, stream),
               "launch_qsa_verify_m(mtp)");
      W6M("qsa_attn", stream);
    } else {
      // Main model: the serial M = 1 QSA pipeline per row at position `pos + t` (stream-ordered, so row t
      // sees the K/V, indexer keys and pools of rows < t exactly as serial decode does).
      for (uint32_t t = 0u; t < M; ++t) {
        chk_cuda(q4dec::launch_qsa_decode_step(
                     sp.qsa_q_m.ptr() + static_cast<size_t>(t) * mats[0]->N,
                     sp.qsa_k_m.ptr() + static_cast<size_t>(t) * mats[1]->N,
                     sp.qsa_v_m.ptr() + static_cast<size_t>(t) * mats[2]->N,
                     sp.qsa_idx_m.ptr() + static_cast<size_t>(t) * mats[3]->N, lw.qsa_q_norm.ptr(),
                     lw.qsa_k_norm.ptr(), lw.qsa_idx_q_norm.ptr(), lw.qsa_idx_k_norm.ptr(),
                     cos_gpu.ptr(), sin_gpu.ptr(), sp.vx_pos_dev.ptr() + t, qsa_q_rot.ptr(),
                     qsa_gate.ptr(), qsa_k_caches[l_idx].ptr(), qsa_v_caches[l_idx].ptr(),
                     qsa_idx_q_rot.ptr(), idx_k_raw_caches[l_idx].ptr(),
                     idx_k_pool_caches[l_idx].ptr(), qsa_pool_scores.ptr(), qsa_sel_cells.ptr(),
                     qsa_sel_len.ptr(), qsa_part_out.ptr(), qsa_part_m.ptr(), qsa_part_l.ptr(),
                     sp.qsa_o_flat_m.ptr() + static_cast<size_t>(t) * qsa_nq * qsa_hd, qsa_nq,
                     qsa_nkv, qsa_hd, rot_dim, idx_nh, idx_hd, idx_kpool, idx_budget,
                     static_cast<uint32_t>(max_seq), max_pools, qsa_split_s, cfg.rms_norm_eps,
                     qsa_v2_on, stream),
                 "launch_qsa_decode_step(verify row)");
        W6M("qsa_attn", stream);
      }
    }

    const auto& wo = lw.qsa_o_proj;
    if (!wo.is_stq()) {
      dense_gemv_m(wo, sp.qsa_o_flat_m.ptr(), qsa_nq * qsa_hd, sp.branch_out_m.ptr(), d, M, stream);
    } else {
      chk_cuda(vx::launch_vx_dense_gemv(wo.rate_n, sp.qsa_o_flat_m.ptr(), wo.trellis_u32.ptr(),
                                        wo.suh_f16.ptr(), wo.svh_f16.ptr(), sp.branch_out_m.ptr(),
                                        M, qsa_nq * qsa_hd, d, sk_qsa_out, vw, stream),
               "launch_vx_dense_gemv(qsa_o)");
    }
    W6M("qsa_out", stream);
  }

  // 3. Fused Attn HC4 Write + MLP HC4 RMSNorm!
  const bool fuse_mlp_norm = hc_a8_ok && lw.hm_dn.is_a8 && lw.hm_up.is_a8;
  chk_cuda(w5::hc_write_rms_verify_sel(
               wave5_hc_splitk_on, sp.h_m.ptr(), sp.branch_out_m.ptr(), sp.hc_inj_m.ptr(),
               fuse_mlp_norm ? lw.hm_norm.ptr() : nullptr,
               fuse_mlp_norm ? sp.hc_normed_m.ptr() : nullptr, M, d, hc, cfg.rms_norm_eps, stream),
           "launch_hc_write_and_rms_norm_m(attn)");
  W6M("hc", stream);

  // 4. MLP HC4 Forward
  run_hc_forward_verify_m(sp.h_m.ptr(), lw.hm_norm.ptr(), lw.hm_dn, lw.hm_up, lw.hm_inj.ptr(),
                          sp.hc_inj_m.ptr(), sp.hc_xa_f32_m.ptr(), sp.hc_xa_bf16_m.ptr(), M,
                          fuse_mlp_norm, stream);
  W6M("hc", stream);

  // 5. Router + Zero-Atomic Deduplicated Small-M STQ-MMA MoE
  // Router: the M = 1 decode kernels with one grid row per token (bit-identical per row to serial decode).
  chk_cuda(launch_router_m(lw, sp.hc_xa_bf16_m.ptr(), sp.rtr_logits_m.ptr(), sp.sh_logit_m.ptr(),
                           sp.topk_ids_m.ptr(), sp.topk_wts_m.ptr(), M, stream),
           "launch_router_gemv_topk_shared_m");
  W6M("router", stream);
  chk_cuda(vx::launch_vx_moe(sp.hc_xa_f32_m.ptr(), sp.topk_ids_m.ptr(), sp.topk_wts_m.ptr(),
                             lw.gate_rates.ptr(), lw.gate_trellis_p.ptr(), lw.gate_suh_p.ptr(),
                             lw.gate_svh_p.ptr(), lw.up_rates.ptr(), lw.up_trellis_p.ptr(),
                             lw.up_suh_p.ptr(), lw.up_svh_p.ptr(), lw.down_rates.ptr(),
                             lw.down_trellis_p.ptr(), lw.down_suh_p.ptr(), lw.down_svh_p.ptr(),
                             vx_moe_bufs(), sp.moe_out_m.ptr(), M, d, moe_i, moe_kernel_experts(lw),
                             topk_total, sk_gu, sk_dn, stream),
           "launch_vx_moe");
  if (!lw.sh_gate.is_stq()) {
    run_dense_shared_expert_m(lw, sp.hc_xa_f32_m.ptr(), sp.topk_wts_m.ptr(), sp.moe_out_m.ptr(), M,
                              stream);
  }
  W6M("moe", stream);

  // 6. Fused MLP HC4 Write + Next Layer's Attn (or Head) RMSNorm!
  const float* next_norm_w = nullptr;
  if (!is_mtp) {
    if (l_idx + 1u < nl) {
      const auto& nxt = layers[l_idx + 1u];
      if (!nxt.has_ple && hc_a8_ok && nxt.ha_dn.is_a8 && nxt.ha_up.is_a8) {
        next_norm_w = nxt.ha_norm.ptr();
      }
    } else if (hc_a8_ok && head.hc_dn.is_a8 && head.hc_up.is_a8) {
      next_norm_w = head.hc_norm.ptr();
    }
  }
  chk_cuda(w5::hc_write_rms_verify_sel(wave5_hc_splitk_on, sp.h_m.ptr(), sp.moe_out_m.ptr(),
                                       sp.hc_inj_m.ptr(), next_norm_w,
                                       (next_norm_w != nullptr) ? sp.hc_normed_m.ptr() : nullptr, M,
                                       d, hc, cfg.rms_norm_eps, stream),
           "launch_hc_write_and_rms_norm_m(mlp)");
  W6M("hc", stream);
  return (next_norm_w != nullptr);
}

void ErallmCudaEngine::run_head_verify_m(uint32_t M, bool pre_normed, cudaStream_t stream) {
  auto& sp = *spec;
  run_hc_forward_verify_m(sp.h_m.ptr(), head.hc_norm.ptr(), head.hc_dn, head.hc_up, nullptr,
                          nullptr, sp.hc_xa_f32_m.ptr(), nullptr, M, pre_normed, stream);
  W6M("head_hc", stream);
  if (!head.lm_head.is_stq()) {  // Recipe B affine-8b/g64 lm_head
    dense_gemv_m(head.lm_head, sp.hc_xa_f32_m.ptr(), d, sp.logits_m.ptr(), vocab_size, M, stream);
  } else {
    chk_cuda(vx::launch_vx_dense_gemv(head.lm_head.rate_n, sp.hc_xa_f32_m.ptr(),
                                      head.lm_head.trellis_u32.ptr(), head.lm_head.suh_f16.ptr(),
                                      head.lm_head.svh_f16.ptr(), sp.logits_m.ptr(), M, d,
                                      vocab_size, sk_lm, vx_ws_view(), stream),
             "launch_vx_dense_gemv(lm_head)");
  }
  W6M("lm_head", stream);
  chk_cuda(q4spec::launch_argmax_prob_m(sp.logits_m.ptr(), sp.argmax_vals_m.ptr(),
                                        sp.argmax_idxs_m.ptr(), sp.argmax_lse_m.ptr(),
                                        sp.verify_toks_dev.ptr(), sp.verify_probs_dev.ptr(), M,
                                        vocab_size, stream),
           "launch_argmax_prob_m");
  W6M("argmax", stream);
}

// Captures EVERY verify graph slot M = 2..min(SPEC_M_MAX, max_seq) on the first slot miss, behind ONE snapshot /
// restore of the persistent sequence & DC state the warm-ups mutate (KV / indexer rows [0, m_hi) included). The
// one-time capture cost then lands in the first speculative step instead of whenever an adaptive width policy
// first picks a new M (it used to surface as ~30 ms rep-to-rep decode jitter). Graphs are state-independent
// (positions / parity come from `vx_pos_dev` / `ctl_dev`); new graphs are published only after a clean restore.
void ErallmCudaEngine::ensure_verify_graph(uint32_t M) {
  if (!cuda_graph_enabled || !spec) return;
  const int req_slot = erallm::spec_m_to_graph_slot(M);
  if (req_slot < 0 || spec->graph_verify_captured[req_slot]) return;
  auto& sp = *spec;
  const uint32_t m_hi =
      std::min<uint32_t>(erallm::SPEC_M_MAX, static_cast<uint32_t>(max_seq));  // >= M (validated)

  chk_cuda(cudaStreamSynchronize(compute_stream), "sync(pre_verify_graph)");

  struct Region {
    void* dev;
    size_t bytes;
  };
  std::vector<Region> regs;
  auto add = [&regs](void* p, size_t n, size_t esz) {
    if (n != 0u) regs.push_back({p, n * esz});
  };
  const uint32_t save_pools = std::min<uint32_t>((m_hi / idx_kpool) + 1u, max_pools);
  for (uint32_t l_idx = 0u; l_idx < nl; ++l_idx) {
    if (layers[l_idx].is_linear) {
      add(gdn_states[l_idx].ptr(), gdn_states[l_idx].count(), sizeof(float));
      add(gdn_conv_states[l_idx].ptr(), gdn_conv_states[l_idx].count(), sizeof(float));
    } else {
      const size_t kv_n = static_cast<size_t>(m_hi) * qsa_nkv * qsa_hd;
      add(qsa_k_caches[l_idx].ptr(), kv_n, sizeof(uint16_t));
      add(qsa_v_caches[l_idx].ptr(), kv_n, sizeof(uint16_t));
      add(idx_k_raw_caches[l_idx].ptr(), static_cast<size_t>(m_hi) * idx_hd, sizeof(float));
      add(idx_k_pool_caches[l_idx].ptr(), static_cast<size_t>(save_pools) * idx_hd, sizeof(float));
    }
  }
  add(ple_conv_state.ptr(), ple_conv_state.count(), sizeof(float));
  if (probit_on && probit_stats_dev.ptr() != nullptr) {
    add(probit_stats_dev.ptr(), probit_stats_dev.count(), sizeof(unsigned long long));
  }
  if (sp.dc_pending_commit > 0u) {
    const uint32_t prev_p = sp.dc_parity ^ 1u;
    for (uint32_t l_idx = 0u; l_idx < nl; ++l_idx) {
      if (!layers[l_idx].is_linear) continue;
      add(sp.gdn_dc_k[prev_p][l_idx].ptr(), sp.gdn_dc_k[prev_p][l_idx].count(), sizeof(float));
      add(sp.gdn_dc_delta[prev_p][l_idx].ptr(), sp.gdn_dc_delta[prev_p][l_idx].count(),
          sizeof(float));
      add(sp.gdn_dc_g[prev_p][l_idx].ptr(), sp.gdn_dc_g[prev_p][l_idx].count(), sizeof(float));
      add(sp.gdn_dc_qkv[prev_p][l_idx].ptr(), sp.gdn_dc_qkv[prev_p][l_idx].count(), sizeof(float));
    }
    if (has_ple_any)
      add(sp.ple_dc_normed[prev_p].ptr(), sp.ple_dc_normed[prev_p].count(), sizeof(float));
  }
  size_t total = 0u;
  for (const Region& r : regs) total += r.bytes;
  std::unique_ptr<uint8_t[]> saved(
      new uint8_t[total]);  // every byte is overwritten by the D2H copies below
  for (size_t i = 0u, off = 0u; i < regs.size(); off += regs[i].bytes, ++i) {
    chk_cuda(cudaMemcpy(saved.get() + off, regs[i].dev, regs[i].bytes, cudaMemcpyDeviceToHost),
             "save state(vg)");
  }

  // Checked restoration helper: returns first CUDA error so callers NEVER publish corrupt state!
  auto restore_all = [&]() noexcept -> cudaError_t {
    cudaError_t first_err = cudaStreamSynchronize(compute_stream);
    for (size_t i = 0u, off = 0u; i < regs.size(); off += regs[i].bytes, ++i) {
      const cudaError_t e =
          cudaMemcpy(regs[i].dev, saved.get() + off, regs[i].bytes, cudaMemcpyHostToDevice);
      if (first_err == cudaSuccess) first_err = e;
    }
    const cudaError_t e = cudaStreamSynchronize(compute_stream);
    return (first_err == cudaSuccess) ? e : first_err;
  };
  struct ScopeRestore {
    decltype(restore_all)& fn;
    bool& corrupted;
    bool active = true;
    ~ScopeRestore() {
      if (active && fn() != cudaSuccess) corrupted = true;
    }
  } restore_guard{restore_all, engine_corrupted, true};
  struct FreshGraphs {  // owned until published (destroyed on any throw or failed restore)
    cudaGraph_t g[erallm::SPEC_GRAPH_SLOTS] = {};
    cudaGraphExec_t x[erallm::SPEC_GRAPH_SLOTS] = {};
    ~FreshGraphs() {
      for (uint32_t i = 0u; i < erallm::SPEC_GRAPH_SLOTS; ++i) {
        if (x[i] != nullptr) (void)cudaGraphExecDestroy(x[i]);
        if (g[i] != nullptr) (void)cudaGraphDestroy(g[i]);
      }
    }
  } fresh;

  const bool l0_fuse =
      !layers[0].has_ple && hc_a8_ok && layers[0].ha_dn.is_a8 && layers[0].ha_up.is_a8;
  for (uint32_t m = 2u; m <= m_hi; ++m) {
    const int slot = erallm::spec_m_to_graph_slot(m);
    if (slot < 0 || sp.graph_verify_captured[slot]) continue;
    const int32_t cap_ctl[4] = {0, 0, 0, static_cast<int32_t>(sp.dc_parity)};
    chk_cuda(cudaMemcpy(sp.ctl_dev.ptr(), cap_ctl, sizeof(cap_ctl), cudaMemcpyHostToDevice),
             "set cap_ctl");
    upload_vx_pos(sp, 0, m, compute_stream);
    chk_cuda(cudaStreamSynchronize(compute_stream), "sync(cap_vx_pos)");

    auto run_body = [&](cudaStream_t st) {
      chk_cuda(q4spec::launch_embed_repeat_hc_and_rms_norm_m(
                   sp.emb_bf16_m.ptr(), l0_fuse ? layers[0].ha_norm.ptr() : nullptr, sp.h_m.ptr(),
                   l0_fuse ? sp.hc_normed_m.ptr() : nullptr, m, d, hc, cfg.rms_norm_eps, st),
               "launch_embed_repeat_hc_and_rms_norm_m");
      bool pn = l0_fuse;
      for (uint32_t li = 0u; li < nl; ++li) {
        pn = run_layer_verify_m(layers[li], li, m, false, 0u, 0u, pn, st);
      }
      run_head_verify_m(m, pn, st);
    };

    run_body(compute_stream);
    chk_cuda(cudaStreamSynchronize(compute_stream), "sync(vg_warmup)");

    chk_cuda(cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal),
             "BeginCapture(verify)");
    try {
      run_body(compute_stream);
    } catch (...) {
      cudaGraph_t tmp = nullptr;
      (void)cudaStreamEndCapture(compute_stream, &tmp);
      if (tmp != nullptr) (void)cudaGraphDestroy(tmp);
      throw;
    }
    chk_cuda(cudaStreamEndCapture(compute_stream, &fresh.g[slot]), "EndCapture(verify)");
    chk_cuda(cudaGraphInstantiate(&fresh.x[slot], fresh.g[slot], 0), "GraphInstantiate(verify)");
  }

  restore_guard.active = false;
  const cudaError_t rest_err = restore_all();
  if (rest_err != cudaSuccess) {
    engine_corrupted = true;
    chk_cuda(rest_err, "restore_all(verify_graph)");
  }
  for (uint32_t i = 0u; i < erallm::SPEC_GRAPH_SLOTS; ++i) {
    if (fresh.x[i] == nullptr) continue;
    sp.graph_verify[i] = fresh.g[i];
    sp.graph_verify_exec[i] = fresh.x[i];
    sp.graph_verify_captured[i] = true;
    fresh.g[i] = nullptr;
    fresh.x[i] = nullptr;
  }
}

static size_t validate_verify_inputs(const ErallmCudaEngine& eng, const uint32_t* cand_tokens,
                                     uint32_t M, const float* out_logits, size_t logits_len) {
  if (eng.engine_corrupted) {
    throw std::runtime_error(
        "verify_multi_row: engine state corrupted by prior recovery failure; reset() required");
  }
  if (!eng.spec || !eng.spec->initialized) {
    throw std::runtime_error("verify_multi_row: spec verify state not initialized");
  }
  if (M == 0u || M > erallm::SPEC_M_MAX) {
    throw std::invalid_argument("verify_multi_row: M must be in 1..6");
  }
  size_t need_logits = 0u;
  size_t logits_bytes = 0u;
  if (out_logits != nullptr) {
    if (eng.vocab_size == 0u ||
        !erallm::checked_mul_size(static_cast<size_t>(M), static_cast<size_t>(eng.vocab_size),
                                  need_logits) ||
        !erallm::checked_mul_size(need_logits, sizeof(float), logits_bytes) ||
        logits_len < need_logits) {
      throw std::invalid_argument("verify_multi_row: logits_len smaller than n_cand * vocab_size");
    }
    if (eng.spec->logits_m.count() < need_logits) {
      throw std::runtime_error(
          "verify_multi_row: internal logits_m capacity smaller than n_cand * vocab_size");
    }
  }
  if (eng.pos < 0 || static_cast<size_t>(eng.pos) + M > static_cast<size_t>(eng.max_seq)) {
    throw std::runtime_error("verify_multi_row: sequence exceeds max_seq");
  }
  for (uint32_t t = 0u; t < M; ++t) {
    if (cand_tokens[t] >= eng.vocab_size) {
      throw std::out_of_range("verify_multi_row: candidate token out of vocab range");
    }
  }
  return logits_bytes;
}

void ErallmCudaEngine::verify_multi_row_impl(const uint32_t* cand_tokens, uint32_t M,
                                             uint32_t* out_greedy, float* out_logits,
                                             size_t logits_len) {
  const size_t logits_bytes = validate_verify_inputs(*this, cand_tokens, M, out_logits, logits_len);
  auto& sp = *spec;

  // Invalidate any prior uncommitted verify BEFORE graph warmup or scratch mutation!
  sp.verify_pending = false;
  sp.verify_pending_m = 0u;
  sp.verify_pending_pos = -1;

  const int gslot = erallm::spec_m_to_graph_slot(M);
  if (cuda_graph_enabled && gslot >= 0) {
    ensure_verify_graph(M);
  }

  struct VerifyPinFence {
    cudaStream_t stream;
    bool& corrupted;
    bool armed = false;
    ~VerifyPinFence() {
      if (armed && cudaStreamSynchronize(stream) != cudaSuccess) corrupted = true;
    }
  } pin_fence{compute_stream, engine_corrupted, false};
  // Unwind (e.g. a failed host embed callback) cancels the incomplete profiler step: depth never leaks.
  w6prof::EngineStep prof_step(profiler.get(),
                               profiler ? "ver_m" + std::to_string(M) : std::string(),
                               compute_stream, 12000u);

  // 1. Host embed & PLE lookups for M candidate tokens -> pinned H2D (~<= 48 KiB total)
  if (embed_lookup_bf16(host_ctx, cand_tokens, M, sp.emb_bf16_pin_m.ptr()) != 0) {
    throw std::runtime_error("verify_multi_row: host embed_lookup_bf16 failed");
  }
  chk_cuda(cudaMemcpyAsync(sp.emb_bf16_m.ptr(), sp.emb_bf16_pin_m.ptr(),
                           static_cast<size_t>(M) * d * sizeof(uint16_t), cudaMemcpyHostToDevice,
                           compute_stream),
           "cudaMemcpyAsync(verify_emb_m)");
  pin_fence.armed = true;

  if (has_ple_any) {
    if (ple_step_batch_bf16(host_ctx, cand_tokens, M, 0u, sp.ple_in_pin_m.ptr()) != 0) {
      throw std::runtime_error("verify_multi_row: host ple_step_batch_bf16 failed");
    }
    chk_cuda(cudaMemcpyAsync(sp.ple_in_m.ptr(), sp.ple_in_pin_m.ptr(),
                             static_cast<size_t>(M) * ple_dim * sizeof(uint16_t),
                             cudaMemcpyHostToDevice, compute_stream),
             "cudaMemcpyAsync(verify_ple_m)");
  }
  if (vx_audit_on) {
    upload_vx_pos(sp, pos, M, compute_stream);
    audit_verify_vs_serial(M);  // restores the audit-entry state, incl. the pending delayed commit
  }

  // 2. Upload 16-byte control block: [pos, dc_pending_commit, prev_parity, cur_parity]
  sp.ctl_pin.ptr()[0] = pos;
  sp.ctl_pin.ptr()[1] = static_cast<int32_t>(sp.dc_pending_commit);
  sp.ctl_pin.ptr()[2] = static_cast<int32_t>(sp.dc_parity ^ 1u);
  sp.ctl_pin.ptr()[3] = static_cast<int32_t>(sp.dc_parity);
  chk_cuda(cudaMemcpyAsync(sp.ctl_dev.ptr(), sp.ctl_pin.ptr(), 4u * sizeof(int32_t),
                           cudaMemcpyHostToDevice, compute_stream),
           "cudaMemcpyAsync(spec_ctl)");
  upload_vx_pos(sp, pos, M, compute_stream);

  // 3. Execute 40 layers + head + M-row argmax (via static CUDA Graph when available)
  const bool had_dc_pending = (sp.dc_pending_commit > 0u);
  try {
    if (gslot >= 0 && sp.graph_verify_captured[gslot]) {
      chk_cuda(cudaGraphLaunch(sp.graph_verify_exec[gslot], compute_stream),
               "cudaGraphLaunch(verify)");
    } else {
      const bool l0_fuse =
          !layers[0].has_ple && hc_a8_ok && layers[0].ha_dn.is_a8 && layers[0].ha_up.is_a8;
      chk_cuda(
          q4spec::launch_embed_repeat_hc_and_rms_norm_m(
              sp.emb_bf16_m.ptr(), l0_fuse ? layers[0].ha_norm.ptr() : nullptr, sp.h_m.ptr(),
              l0_fuse ? sp.hc_normed_m.ptr() : nullptr, M, d, hc, cfg.rms_norm_eps, compute_stream),
          "launch_embed_repeat_hc_and_rms_norm_m");
      W6M("embed", compute_stream);
      bool pn = l0_fuse;
      for (uint32_t li = 0u; li < nl; ++li) {
        pn = run_layer_verify_m(layers[li], li, M, false, 0u, 0u, pn, compute_stream);
      }
      run_head_verify_m(M, pn, compute_stream);
    }

    // 4. Read back M greedy tokens (<= 24 bytes) if requested, then synchronize stream
    if (out_greedy != nullptr) {
      chk_cuda(cudaMemcpyAsync(sp.verify_toks_pin.ptr(), sp.verify_toks_dev.ptr(),
                               static_cast<size_t>(M) * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                               compute_stream),
               "cudaMemcpyAsync(verify_toks_d2h)");
    }
    chk_cuda(cudaStreamSynchronize(compute_stream), "cudaStreamSynchronize(verify)");
    pin_fence.armed = false;
    prof_step.commit(compute_stream);
  } catch (...) {
    if (had_dc_pending) engine_corrupted = true;
    throw;
  }
  // Previous accepted replay (`dc_pending_commit`) has now been committed into persistent GPU
  // GDN/conv/PLE state by the verify kernels above; consume it ONCE right after sync so a
  // subsequent D2H failure, repeated verify, or flush can NEVER replay those factors twice!
  sp.dc_pending_commit = 0u;

  if (out_logits != nullptr) {
    chk_cuda(cudaMemcpy(out_logits, sp.logits_m.ptr(), logits_bytes, cudaMemcpyDeviceToHost),
             "cudaMemcpy(verify_logits_d2h)");
  }
  if (out_greedy != nullptr) {
    std::memcpy(out_greedy, sp.verify_toks_pin.ptr(), static_cast<size_t>(M) * sizeof(uint32_t));
  }
  sp.verify_pending = true;
  sp.verify_pending_m = M;
  sp.verify_pending_pos = pos;
}

void ErallmCudaEngine::verify_multi_row(const uint32_t* cand_tokens, uint32_t M,
                                        uint32_t* out_greedy) {
  verify_multi_row_impl(cand_tokens, M, out_greedy, nullptr, 0u);
}

void ErallmCudaEngine::verify_multi_row_logits(const uint32_t* cand_tokens, uint32_t M,
                                               float* out_logits, size_t logits_len) {
  verify_multi_row_impl(cand_tokens, M, nullptr, out_logits, logits_len);
}

extern "C" int32_t erallm_cuda_verify_step_logits(ErallmCudaEngine* eng,
                                                  const uint32_t* cand_tokens, size_t n_cand,
                                                  float* out_logits, size_t logits_len,
                                                  char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {
    if (n_cand == 0u || n_cand > erallm::SPEC_M_MAX) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_verify_step_logits: n_cand must be in 1..6");
      return -1;
    }
    if (eng == nullptr) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_verify_step_logits: null pointer argument");
      return -1;
    }
    size_t need_logits = 0u;
    size_t need_bytes = 0u;
    if (eng->vocab_size == 0u ||
        !erallm::checked_mul_size(n_cand, static_cast<size_t>(eng->vocab_size), need_logits) ||
        !erallm::checked_mul_size(need_logits, sizeof(float), need_bytes) ||
        logits_len < need_logits) {
      erallm::write_c_err(
          err_buf, err_cap,
          "erallm_cuda_verify_step_logits: logits_len smaller than n_cand * vocab_size");
      return -1;
    }
    if (cand_tokens == nullptr || out_logits == nullptr) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_verify_step_logits: null pointer argument");
      return -1;
    }
    erallm::EngineEntry entry(eng->device_id, eng->profiler.get(),
                              "erallm_cuda_verify_step_logits");
    eng->verify_multi_row_logits(cand_tokens, static_cast<uint32_t>(n_cand), out_logits,
                                 logits_len);
    entry.finish();
    return 0;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return -1;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_verify_step_logits: unknown C++ exception");
    return -1;
  }
}
