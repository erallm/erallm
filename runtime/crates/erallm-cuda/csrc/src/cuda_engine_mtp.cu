// Native Qwen4 MTP Weight Loader, Prefill KV Populator (chained d1..d4 drafter: `cuda_engine_mtp_chain.cu`),
// Delayed-Commit GDN Flush, and Speculative C-ABI Entrypoints.
// clang-format off
#include "cuda_engine_spec.h"
#include "wave6_frt1_policy.h"
#include "wave6_mtp_prefill.h"
#include "wave6_preflight.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
// clang-format on

using erallm::BundleTensorIndex;
using erallm::chk_cuda;
using erallm::DeviceBuf;
using erallm::LayerWeightsGpu;
using erallm::SpecVerifyState;
using erallm::StreamPinFence;

namespace {

// "<fn>: want_drafts must be <= <cap>" (cap = this engine's ERALLM_CUDA_MTP_MAX_DRAFTS, 1..4, default 2).
static void write_want_drafts_err(char* err_buf, size_t err_cap, const char* fn, uint32_t cap) {
  const std::string msg = std::string(fn) + ": want_drafts must be <= " + std::to_string(cap);
  erallm::write_c_err(err_buf, err_cap, msg.c_str());
}

// Host-only preflight of the public MTP draft entries (`w6frt1::preflight_then_enter`): true when this call may run an
// explicit ERALLM_CUDA_FRT1_DRAFT=1 readout, so the calling thread's preserved-error slot is provisioned before the
// device entry. Host fields only, no device call.
static bool draft_may_preserve(const ErallmCudaEngine& eng, size_t want_drafts) {
  const SpecVerifyState* sp = eng.spec.get();
  return sp != nullptr &&
         w6frt1::draft_may_preserve(eng.engine_corrupted, eng.frt1_draft_cfg, sp->frt1.ready,
                                    sp->mtp.loaded && sp->mtp_enabled, want_drafts);
}

static void upload_moe_4d_group(erallm::VramTracker& vram, LayerWeightsGpu& lw,
                                const ErallmCudaTensorView& tv_tr,
                                const ErallmCudaTensorView& tv_su,
                                const ErallmCudaTensorView& tv_sv, uint32_t eg_cur,
                                std::vector<int32_t>& rates_v, std::vector<int64_t>& tr_pv,
                                std::vector<int64_t>& su_pv, std::vector<int64_t>& sv_pv) {
  const int32_t rn = static_cast<int32_t>(tv_tr.shape[3]);
  DeviceBuf<uint32_t> tr_dev;
  DeviceBuf<uint16_t> su_dev, sv_dev;
  tr_dev.upload_bytes(&vram, tv_tr.data, tv_tr.nbytes / sizeof(uint32_t), true);
  su_dev.upload_bytes(&vram, tv_su.data, tv_su.nbytes / sizeof(uint16_t), true);
  sv_dev.upload_bytes(&vram, tv_sv.data, tv_sv.nbytes / sizeof(uint16_t), true);

  const size_t tr_per_e = tr_dev.count() / eg_cur;
  const size_t su_per_e = su_dev.count() / eg_cur;
  const size_t sv_per_e = sv_dev.count() / eg_cur;
  for (uint32_t e_i = 0u; e_i < eg_cur; ++e_i) {
    rates_v.push_back(rn);
    tr_pv.push_back(reinterpret_cast<int64_t>(tr_dev.ptr() + e_i * tr_per_e));
    su_pv.push_back(reinterpret_cast<int64_t>(su_dev.ptr() + e_i * su_per_e));
    sv_pv.push_back(reinterpret_cast<int64_t>(sv_dev.ptr() + e_i * sv_per_e));
  }
  lw.moe_slab_trellis.push_back(std::move(tr_dev));
  lw.moe_slab_suh.push_back(std::move(su_dev));
  lw.moe_slab_svh.push_back(std::move(sv_dev));
}

}  // namespace

void ErallmCudaEngine::init_spec_verify_state(const BundleTensorIndex& idx, int verify_path) {
  spec = std::make_unique<SpecVerifyState>();
  auto& sp = *spec;
  sp.smallm_path = verify_path;
  sp.mtp_enabled = mtp_enabled_cfg;  // `ERALLM_CUDA_MTP`, parsed by this init's host-only preflight

  constexpr uint32_t M_MAX = erallm::SPEC_M_MAX;
  sp.ctl_dev.alloc_zero(&vram, 4u);
  sp.ctl_pin.alloc(4u);

  for (int p = 0; p < 2; ++p) {
    sp.gdn_dc_k[p].resize(nl);
    sp.gdn_dc_delta[p].resize(nl);
    sp.gdn_dc_g[p].resize(nl);
    sp.gdn_dc_qkv[p].resize(nl);
    for (uint32_t l_idx = 0u; l_idx < nl; ++l_idx) {
      if (!layers[l_idx].is_linear) continue;
      sp.gdn_dc_k[p][l_idx].alloc_zero(&vram, static_cast<size_t>(M_MAX) * gdn_key_dim);
      sp.gdn_dc_delta[p][l_idx].alloc_zero(&vram, static_cast<size_t>(M_MAX) * gdn_val_dim);
      sp.gdn_dc_g[p][l_idx].alloc_zero(&vram, static_cast<size_t>(M_MAX) * gdn_nv);
      sp.gdn_dc_qkv[p][l_idx].alloc_zero(&vram, static_cast<size_t>(M_MAX) * gdn_conv_dim);
    }
    if (has_ple_any) {
      sp.ple_dc_normed[p].alloc_zero(&vram, static_cast<size_t>(M_MAX) * h_dim);
    }
  }

  sp.emb_bf16_m.alloc_zero(&vram, static_cast<size_t>(M_MAX) * d);
  sp.emb_bf16_pin_m.alloc(static_cast<size_t>(M_MAX) * d);
  if (has_ple_any) {
    sp.ple_in_m.alloc_zero(&vram, static_cast<size_t>(M_MAX) * ple_dim);
    sp.ple_in_pin_m.alloc(static_cast<size_t>(M_MAX) * ple_dim);
    sp.ple_eb_scaled_m.alloc(&vram, static_cast<size_t>(M_MAX) * ple_dim);
    sp.ple_keys_raw_m.alloc(&vram, static_cast<size_t>(M_MAX) * h_dim);
    sp.ple_vals_m.alloc(&vram, static_cast<size_t>(M_MAX) * d);
    sp.ple_gated_m.alloc(&vram, static_cast<size_t>(M_MAX) * h_dim);
    sp.ple_normed_m.alloc(&vram, static_cast<size_t>(M_MAX) * h_dim);
    sp.ple_out_m.alloc(&vram, static_cast<size_t>(M_MAX) * h_dim);
  }

  sp.h_m.alloc_zero(&vram, static_cast<size_t>(M_MAX) * h_dim);
  sp.hc_normed_m.alloc(&vram, static_cast<size_t>(M_MAX) * h_dim);
  sp.hc_mix_m.alloc(&vram, static_cast<size_t>(M_MAX) * hc_lr);
  sp.hc_inj_m.alloc(&vram, static_cast<size_t>(M_MAX) * hc);
  sp.hc_up_tmp_m.alloc(&vram, static_cast<size_t>(M_MAX) * h_dim);
  sp.hc_hm_m.alloc(&vram, static_cast<size_t>(M_MAX) * h_dim);
  sp.hc_xa_f32_m.alloc(&vram, static_cast<size_t>(M_MAX) * d);
  sp.hc_xa_bf16_m.alloc(&vram, static_cast<size_t>(M_MAX) * d);
  sp.branch_out_m.alloc(&vram, static_cast<size_t>(M_MAX) * d);

  sp.gdn_qkv_m.alloc(&vram, static_cast<size_t>(M_MAX) * gdn_conv_dim);
  sp.gdn_z_m.alloc(&vram, static_cast<size_t>(M_MAX) * gdn_val_dim);
  sp.gdn_conv_out_m.alloc(&vram, static_cast<size_t>(M_MAX) * gdn_conv_dim);
  sp.gdn_y_raw_m.alloc(&vram, static_cast<size_t>(M_MAX) * gdn_val_dim);
  sp.gdn_out_in_m.alloc(&vram, static_cast<size_t>(M_MAX) * gdn_val_dim);
  sp.gdn_a_m.alloc(&vram, static_cast<size_t>(M_MAX) * gdn_nv);
  sp.gdn_b_m.alloc(&vram, static_cast<size_t>(M_MAX) * gdn_nv);

  sp.qsa_q_m.alloc(&vram, static_cast<size_t>(M_MAX) * qsa_nq * 2u * qsa_hd);
  sp.qsa_k_m.alloc(&vram, static_cast<size_t>(M_MAX) * qsa_nkv * qsa_hd);
  sp.qsa_v_m.alloc(&vram, static_cast<size_t>(M_MAX) * qsa_nkv * qsa_hd);
  sp.qsa_idx_m.alloc(&vram, static_cast<size_t>(M_MAX) * (idx_nh + idx_nkv) * idx_hd);
  sp.qsa_q_rot_m.alloc(&vram, static_cast<size_t>(M_MAX) * qsa_nq * qsa_hd);
  sp.qsa_gate_m.alloc(&vram, static_cast<size_t>(M_MAX) * qsa_nq * qsa_hd);
  sp.qsa_idx_q_rot_m.alloc(&vram, static_cast<size_t>(M_MAX) * idx_nh * idx_hd);
  sp.qsa_pool_scores_m.alloc(&vram, static_cast<size_t>(M_MAX) * max_pools);
  sp.qsa_sel_cells_m.alloc(&vram, static_cast<size_t>(M_MAX) * (idx_budget + idx_kpool));
  sp.qsa_sel_len_m.alloc_zero(&vram, M_MAX);
  sp.qsa_o_flat_m.alloc(&vram, static_cast<size_t>(M_MAX) * qsa_nq * qsa_hd);

  sp.rtr_logits_m.alloc(&vram, static_cast<size_t>(M_MAX) * ne);
  sp.sh_logit_m.alloc(&vram, M_MAX);
  sp.topk_ids_m.alloc(&vram, static_cast<size_t>(M_MAX) * topk_total);
  sp.topk_wts_m.alloc(&vram, static_cast<size_t>(M_MAX) * topk_total);
  sp.moe_out_m.alloc(&vram, static_cast<size_t>(M_MAX) * d);

  {  // M=1-exact verify scratch (splits mirror the M = 1 decode splits `sk_*`)
    const size_t gdn_in_n = static_cast<size_t>(gdn_conv_dim) + gdn_val_dim;
    const size_t qsa_in_n = static_cast<size_t>(qsa_nq) * 2u * qsa_hd + 2u * qsa_nkv * qsa_hd +
                            static_cast<size_t>(idx_nh + idx_nkv) * idx_hd;
    const size_t ws_cols = std::max({(sk_gdn_in > 1u) ? sk_gdn_in * gdn_in_n : 0u,
                                     (sk_gdn_out > 1u) ? sk_gdn_out * size_t{d} : 0u,
                                     (sk_qsa_in > 1u) ? sk_qsa_in * qsa_in_n : 0u,
                                     (sk_qsa_out > 1u) ? sk_qsa_out * size_t{d} : 0u,
                                     (sk_lm > 1u) ? sk_lm * size_t{vocab_size} : 0u, size_t{128}});
    sp.vx_ws.alloc(&vram, ws_cols * vx::VX_MAX_M);
    sp.vx_ctrs.alloc_zero(
        &vram, std::max({gdn_in_n, qsa_in_n, size_t{d}, size_t{vocab_size}}) / 128u + 1u);
    sp.vx_max_u = std::min<uint32_t>(ne + 1u, M_MAX * topk_total);
    const uint32_t mu = sp.vx_max_u;
    sp.vx_u_count.alloc_zero(&vram, 1u);
    sp.vx_u_eids.alloc(&vram, mu);
    sp.vx_u_mask.alloc(&vram, mu);
    sp.vx_u_wt.alloc(&vram, static_cast<size_t>(mu) * vx::VX_MAX_M);
    sp.vx_u_slot.alloc(&vram, static_cast<size_t>(mu) * vx::VX_MAX_M);
    sp.vx_part_gu.alloc(&vram, vx::vx_moe_part_gu_floats(mu, moe_i, sk_gu));
    sp.vx_ctr_gu.alloc_zero(&vram, static_cast<size_t>(mu) * (moe_i / 128u));
    sp.vx_down_x.alloc(&vram, static_cast<size_t>(mu) * vx::VX_MAX_M * moe_i);
    sp.vx_part_dn.alloc(&vram, vx::vx_moe_part_dn_floats(mu, d, sk_dn));
    sp.vx_ctr_dn.alloc_zero(&vram, static_cast<size_t>(mu) * (d / 128u));
    sp.vx_slot_out.alloc(&vram, static_cast<size_t>(vx::VX_MAX_M) * topk_total * d);
    sp.vx_pos_dev.alloc_zero(&vram, 8u);
    sp.vx_pos_pin.alloc(8u);
  }

  sp.logits_m.alloc(&vram, static_cast<size_t>(M_MAX) * vocab_size);
  sp.argmax_vals_m.alloc(&vram, static_cast<size_t>(M_MAX) * 256u);
  sp.argmax_idxs_m.alloc(&vram, static_cast<size_t>(M_MAX) * 256u);
  sp.argmax_lse_m.alloc(&vram, static_cast<size_t>(M_MAX) * 256u);
  sp.verify_toks_dev.alloc_zero(&vram, M_MAX);
  sp.verify_probs_dev.alloc_zero(&vram, M_MAX);
  sp.verify_toks_pin.alloc(M_MAX);
  sp.verify_probs_pin.alloc(M_MAX);

  sp.mtp_last_h.alloc_zero(&vram, h_dim);
  sp.mtp_en.alloc(&vram, static_cast<size_t>(M_MAX) * d);
  sp.mtp_hs.alloc(&vram, static_cast<size_t>(M_MAX) * h_dim);
  sp.mtp_pe.alloc(&vram, static_cast<size_t>(M_MAX) * d);
  sp.mtp_ph.alloc(&vram, static_cast<size_t>(M_MAX) * h_dim);
  sp.mtp_h_saved.alloc_zero(&vram, h_dim);
  sp.mtp_pos_dev.alloc_zero(&vram, M_MAX);

  // Optional native Qwen4 MTP weights (70 quantized tensors in wave2_export_tierA / tierB)
  // Present when ANY "language_model.mtp." key exists (same rule as the preflight, which validated the whole head).
  const std::string P = w6pre::kMtpPrefix;
  if (sp.mtp_enabled && w6pre::mtp_head_present(idx)) {
    auto& mtp = sp.mtp;
    mtp.pre_fc_norm_emb = upload_norm_plus_one_f32(idx, P + "pre_fc_norm_embedding.weight", d);
    mtp.pre_fc_norm_hid = upload_norm_plus_one_f32(idx, P + "pre_fc_norm_hidden.weight", h_dim);
    mtp.fc_emb = load_affine_hc(idx, P + "fc_embedding", d, d);
    mtp.fc_hid = load_affine_hc(idx, P + "fc_hidden", d, d);
    for (auto* pr : {&mtp.fc_emb, &mtp.fc_hid}) {  // FP32 copies for the prefill SGEMMs
      DeviceBuf<float>& dst = (pr == &mtp.fc_emb) ? mtp.fc_emb_f32 : mtp.fc_hid_f32;
      dst.alloc(&vram, static_cast<size_t>(d) * d);
      chk_cuda(q4spec::launch_affine_dequant_f32(pr->weight_u32.ptr(), pr->scales_bf16.ptr(),
                                                 pr->biases_bf16.ptr(), pr->weight_bf16.ptr(),
                                                 pr->is_a8, dst.ptr(), d, d, compute_stream),
               "launch_affine_dequant_f32(mtp fc)");
    }
    chk_cuda(cudaStreamSynchronize(compute_stream), "sync(mtp fc dequant)");
    mtp.mx_norm = upload_norm_plus_one_f32(idx, P + "hyper_connection_mixer.hc_norm.weight", h_dim);
    mtp.mx_dn =
        load_affine_hc(idx, P + "hyper_connection_mixer.input_mix_weight_down", hc_lr, h_dim);
    mtp.mx_up = load_affine_hc(idx, P + "hyper_connection_mixer.input_mix_weight_up", h_dim, hc_lr);

    const std::string LP = P + "layers.0.";
    auto& lw = mtp.layer;
    lw.is_linear = false;
    lw.has_ple = false;
    lw.ha_norm = upload_norm_plus_one_f32(idx, LP + "attn_hyper_connection.hc_norm.weight", h_dim);
    lw.ha_dn =
        load_affine_hc(idx, LP + "attn_hyper_connection.input_mix_weight_down", hc_lr, h_dim);
    lw.ha_up = load_affine_hc(idx, LP + "attn_hyper_connection.input_mix_weight_up", h_dim, hc_lr);
    lw.ha_inj =
        upload_bf16_2d(idx, LP + "attn_hyper_connection.block_inject_weight.weight", hc, h_dim);

    lw.hm_norm = upload_norm_plus_one_f32(idx, LP + "mlp_hyper_connection.hc_norm.weight", h_dim);
    lw.hm_dn = load_affine_hc(idx, LP + "mlp_hyper_connection.input_mix_weight_down", hc_lr, h_dim);
    lw.hm_up = load_affine_hc(idx, LP + "mlp_hyper_connection.input_mix_weight_up", h_dim, hc_lr);
    lw.hm_inj =
        upload_bf16_2d(idx, LP + "mlp_hyper_connection.block_inject_weight.weight", hc, h_dim);
    if (wave5_hc_splitk_on && !(mtp.mx_dn.is_a8 && mtp.mx_up.is_a8 && lw.ha_dn.is_a8 &&
                                lw.ha_up.is_a8 && lw.hm_dn.is_a8 && lw.hm_up.is_a8)) {
      std::fprintf(
          stderr, "erallm-cuda: ERALLM_CUDA_WAVE5_HC_SPLITK=1 requires affine-8b MTP HC linears\n");
      throw std::runtime_error(
          "ERALLM_CUDA_WAVE5_HC_SPLITK=1 requires affine-8b/g64 MTP HC linears");
    }

    const std::string sa = LP + "self_attn.";
    lw.qsa_q_proj = load_stq(idx, sa + "q_proj", d, qsa_nq * 2u * qsa_hd);
    lw.qsa_k_proj = load_stq(idx, sa + "k_proj", d, qsa_nkv * qsa_hd);
    lw.qsa_v_proj = load_stq(idx, sa + "v_proj", d, qsa_nkv * qsa_hd);
    lw.qsa_o_proj = load_stq(idx, sa + "o_proj", qsa_nq * qsa_hd, d);
    lw.qsa_index_qk_proj =
        load_stq(idx, sa + "indexer.index_qk_proj", d, (idx_nh + idx_nkv) * idx_hd);
    lw.qsa_q_norm = upload_norm_plus_one_f32(idx, sa + "q_norm.weight", qsa_hd);
    lw.qsa_k_norm = upload_norm_plus_one_f32(idx, sa + "k_norm.weight", qsa_hd);
    lw.qsa_idx_q_norm = upload_norm_plus_one_f32(idx, sa + "indexer.q_layernorm.weight", idx_hd);
    lw.qsa_idx_k_norm = upload_norm_plus_one_f32(idx, sa + "indexer.k_layernorm.weight", idx_hd);

    lw.w_rtr = upload_bf16_2d(idx, LP + "mlp.gate.weight", ne, d);
    lw.w_sg = upload_bf16_2d(idx, LP + "mlp.shared_expert_gate.weight", 1u, d);
    lw.sh_gate = load_stq(idx, LP + "mlp.shared_expert.gate_proj", d, moe_i);
    lw.sh_up = load_stq(idx, LP + "mlp.shared_expert.up_proj", d, moe_i);
    lw.sh_down = load_stq(idx, LP + "mlp.shared_expert.down_proj", moe_i, d);

    std::vector<int32_t> g_rates, u_rates, d_rates;
    std::vector<int64_t> g_tr_p, g_su_p, g_sv_p, u_tr_p, u_su_p, u_sv_p, d_tr_p, d_su_p, d_sv_p;
    const std::string sw = LP + "mlp.switch_mlp.";
    uint32_t loaded_e = 0u;

    auto load_group = [&](const std::string& gs) {
      const auto& g_tr = idx.get(sw + "gate_proj" + gs + ".trellis");
      const auto& g_su = idx.get(sw + "gate_proj" + gs + ".suh");
      const auto& g_sv = idx.get(sw + "gate_proj" + gs + ".svh");
      const auto& u_tr = idx.get(sw + "up_proj" + gs + ".trellis");
      const auto& u_su = idx.get(sw + "up_proj" + gs + ".suh");
      const auto& u_sv = idx.get(sw + "up_proj" + gs + ".svh");
      const auto& d_tr = idx.get(sw + "down_proj" + gs + ".trellis");
      const auto& d_su = idx.get(sw + "down_proj" + gs + ".suh");
      const auto& d_sv = idx.get(sw + "down_proj" + gs + ".svh");
      uint32_t eg_cur = 0u;
      erallm::validate_moe_group_triple(g_tr, g_su, g_sv, u_tr, u_su, u_sv, d_tr, d_su, d_sv, d,
                                        moe_i, eg_cur);
      const uint32_t loaded_next =
          w6pre::add_moe_group_experts(  // bound BEFORE any upload / addition
              loaded_e, eg_cur, ne, "MTP switch_mlp expert count exceeds num_experts");
      upload_moe_4d_group(vram, lw, g_tr, g_su, g_sv, eg_cur, g_rates, g_tr_p, g_su_p, g_sv_p);
      upload_moe_4d_group(vram, lw, u_tr, u_su, u_sv, eg_cur, u_rates, u_tr_p, u_su_p, u_sv_p);
      upload_moe_4d_group(vram, lw, d_tr, d_su, d_sv, eg_cur, d_rates, d_tr_p, d_su_p, d_sv_p);
      loaded_e = loaded_next;
    };
    if (idx.has(sw + "gate_proj.trellis")) {
      load_group("");
    } else {
      for (uint32_t gi = 0u; idx.has(sw + "gate_proj.g" + std::to_string(gi) + ".trellis"); ++gi) {
        load_group(".g" + std::to_string(gi));
      }
    }
    if (loaded_e != ne) {
      throw std::runtime_error("MTP switch_mlp expert count mismatch (" + std::to_string(loaded_e) +
                               " vs " + std::to_string(ne) + ")");
    }

    if (lw.sh_gate.is_stq() != lw.sh_up.is_stq() || lw.sh_gate.is_stq() != lw.sh_down.is_stq()) {
      throw std::runtime_error("MTP mlp.shared_expert: gate/up/down mix STQ and non-STQ storage");
    }
    auto append_shared = [&](const erallm::StqMatrixGpu& sm, std::vector<int32_t>& r,
                             std::vector<int64_t>& tp, std::vector<int64_t>& su,
                             std::vector<int64_t>& sv) {
      r.push_back(sm.rate_n);
      tp.push_back(reinterpret_cast<int64_t>(sm.trellis_u32.ptr()));
      su.push_back(reinterpret_cast<int64_t>(sm.suh_f16.ptr()));
      sv.push_back(reinterpret_cast<int64_t>(sm.svh_f16.ptr()));
    };
    append_shared(lw.sh_gate, g_rates, g_tr_p, g_su_p, g_sv_p);
    append_shared(lw.sh_up, u_rates, u_tr_p, u_su_p, u_sv_p);
    append_shared(lw.sh_down, d_rates, d_tr_p, d_su_p, d_sv_p);

    lw.gate_rates.upload(&vram, g_rates.data(), g_rates.size(), true);
    lw.gate_trellis_p.upload(&vram, g_tr_p.data(), g_tr_p.size(), true);
    lw.gate_suh_p.upload(&vram, g_su_p.data(), g_su_p.size(), true);
    lw.gate_svh_p.upload(&vram, g_sv_p.data(), g_sv_p.size(), true);
    lw.up_rates.upload(&vram, u_rates.data(), u_rates.size(), true);
    lw.up_trellis_p.upload(&vram, u_tr_p.data(), u_tr_p.size(), true);
    lw.up_suh_p.upload(&vram, u_su_p.data(), u_su_p.size(), true);
    lw.up_svh_p.upload(&vram, u_sv_p.data(), u_sv_p.size(), true);
    lw.down_rates.upload(&vram, d_rates.data(), d_rates.size(), true);
    lw.down_trellis_p.upload(&vram, d_tr_p.data(), d_tr_p.size(), true);
    lw.down_suh_p.upload(&vram, d_su_p.data(), d_su_p.size(), true);
    lw.down_svh_p.upload(&vram, d_sv_p.data(), d_sv_p.size(), true);

    mtp.k_cache.alloc_zero(&vram, static_cast<size_t>(max_seq) * qsa_nkv * qsa_hd, false);
    mtp.v_cache.alloc_zero(&vram, static_cast<size_t>(max_seq) * qsa_nkv * qsa_hd, false);
    mtp.idx_k_raw.alloc_zero(&vram, static_cast<size_t>(max_seq) * idx_hd, false);
    mtp.idx_k_pool.alloc_zero(&vram, static_cast<size_t>(max_pools) * idx_hd, false);
    mtp.loaded = true;
  }

  init_wave3_opt_in_state();
  init_frt1_draft_state(idx,
                        frt1_draft_cfg);  // `ERALLM_CUDA_FRT1_DRAFT` as resolved by the preflight
  sp.initialized = true;
}

void ErallmCudaEngine::destroy_spec_state() noexcept {
  if (spec) {
    spec->destroy_verify_graphs();
    spec.reset();
  }
}

void ErallmCudaEngine::reset_spec_state() {
  if (!spec) return;
  auto& sp = *spec;
  sp.dc_pending_commit = 0u;
  sp.dc_parity = 0u;
  sp.verify_pending = false;
  sp.verify_pending_m = 0u;
  sp.verify_pending_pos = -1;
  sp.mtp_kv_len = 0;
  sp.mtp_has_last_h = false;
  sp.destroy_mtp_graph();  // re-armed from the validated request; re-captured lazily on the next eligible chain step
  sp.mtp_graph_on =
      erallm::mtpc::mtp_graph_armed(mtp_graph_requested, sp.mtp.loaded && sp.mtp_enabled);
  sp.smallm_ctrs.zero_async(
      compute_stream);  // no-op (no CUDA call) unless the small-M v2 path is active
  sp.vx_ctrs.zero_async(
      compute_stream);  // split-K arrival counters a failed verify may have left unfinished
  sp.vx_ctr_gu.zero_async(compute_stream);
  sp.vx_ctr_dn.zero_async(compute_stream);
  if (sp.mtp.loaded) {
    sp.mtp.k_cache.zero_async(compute_stream);
    sp.mtp.v_cache.zero_async(compute_stream);
    sp.mtp.idx_k_raw.zero_async(compute_stream);
    sp.mtp.idx_k_pool.zero_async(compute_stream);
  }
}

void ErallmCudaEngine::flush_dc_gdn_commit() {
  if (engine_corrupted) {
    throw std::runtime_error(
        "flush_dc_gdn_commit: engine state corrupted by prior recovery failure; reset() required");
  }
  if (!spec || spec->dc_pending_commit == 0u) return;
  auto& sp = *spec;
  const uint32_t prev_a = sp.dc_pending_commit;
  const uint32_t prev_p = sp.dc_parity ^ 1u;
  try {
    for (uint32_t l_idx = 0u; l_idx < nl; ++l_idx) {
      if (!layers[l_idx].is_linear) continue;
      chk_cuda(q4spec::launch_gdn_dc_flush_layer(
                   sp.gdn_dc_qkv[prev_p][l_idx].ptr(), gdn_conv_states[l_idx].ptr(),
                   sp.gdn_dc_k[prev_p][l_idx].ptr(), sp.gdn_dc_delta[prev_p][l_idx].ptr(),
                   sp.gdn_dc_g[prev_p][l_idx].ptr(), gdn_states[l_idx].ptr(), prev_a, gdn_conv_dim,
                   gdn_ck, gdn_nk, gdn_nv, gdn_dk, gdn_dv, compute_stream),
               "launch_gdn_dc_flush_layer");
    }
    if (has_ple_any) {
      chk_cuda(q4spec::launch_ple_dc_flush(sp.ple_dc_normed[prev_p].ptr(), ple_conv_state.ptr(),
                                           prev_a, h_dim, ple_hist_len, compute_stream),
               "launch_ple_dc_flush");
    }
    chk_cuda(cudaStreamSynchronize(compute_stream), "sync(flush_dc_gdn_commit)");
  } catch (...) {
    engine_corrupted = true;
    throw;
  }
  sp.dc_pending_commit = 0u;
}

// Host-token MTP KV append (1-token prefill boundary): pinned embed H2D, enqueue, then fence the pinned buffer.
void ErallmCudaEngine::append_mtp_kv_single(uint32_t token_id, uint32_t rope_pos) {
  if (!spec || !spec->mtp.loaded || !spec->mtp_enabled || !spec->mtp_has_last_h) return;
  auto& sp = *spec;
  if (sp.mtp_kv_len >= max_seq || rope_pos >= static_cast<uint32_t>(max_seq)) return;
  if (embed_lookup_bf16(host_ctx, &token_id, 1u, sp.emb_bf16_pin_m.ptr()) != 0) {
    sp.mtp_has_last_h = false;
    return;
  }
  StreamPinFence pin_fence{compute_stream, engine_corrupted, false};
  chk_cuda(cudaMemcpyAsync(sp.emb_bf16_m.ptr(), sp.emb_bf16_pin_m.ptr(),
                           static_cast<size_t>(d) * sizeof(uint16_t), cudaMemcpyHostToDevice,
                           compute_stream),
           "mtp_append_single_emb");
  pin_fence.armed = true;
  append_mtp_kv_dev(sp.emb_bf16_m.ptr(), rope_pos);
  chk_cuda(cudaStreamSynchronize(compute_stream), "sync(mtp_append_single)");
  pin_fence.armed = false;
  if (profiler) profiler->gap(compute_stream, 3000u);
}

// Enqueue-only MTP KV append at kv = `mtp_kv_len`, rope = `rope_pos` from (`mtp_last_h`, BF16 embedding already on
// the device): no host work, no pinned buffer, no sync. The caller checks the MTP state and bounds first.
void ErallmCudaEngine::append_mtp_kv_dev(const uint16_t* emb_bf16, uint32_t rope_pos) {
  auto& sp = *spec;
  auto& mtp = sp.mtp;
  struct PrefixRestore {
    w6prof::Profiler* p;
    const char* prev;
    ~PrefixRestore() {
      if (p != nullptr) p->set_prefix(prev);
    }
  } prefix_restore{profiler.get(), profiler ? profiler->prefix() : nullptr};
  if (profiler) profiler->set_prefix("mtp.");
  chk_cuda(q4spec::launch_mtp_input_fuse(
               emb_bf16, mtp.pre_fc_norm_emb.ptr(), sp.mtp_last_h.ptr(), nullptr,
               mtp.pre_fc_norm_hid.ptr(), mtp.fc_emb.weight_u32.ptr(), mtp.fc_emb.scales_bf16.ptr(),
               mtp.fc_emb.biases_bf16.ptr(), mtp.fc_emb.weight_bf16.ptr(), mtp.fc_emb.is_a8,
               mtp.fc_hid.weight_u32.ptr(), mtp.fc_hid.scales_bf16.ptr(),
               mtp.fc_hid.biases_bf16.ptr(), mtp.fc_hid.weight_bf16.ptr(), mtp.fc_hid.is_a8,
               sp.mtp_en.ptr(), sp.mtp_hs.ptr(), sp.mtp_pe.ptr(), sp.mtp_ph.ptr(), sp.h_m.ptr(), 1u,
               d, hc, cfg.rms_norm_eps, compute_stream),
           "launch_mtp_input_fuse(append)");
  W6M("input_fuse", compute_stream);
  (void)run_layer_verify_m(mtp.layer, 0u, 1u, true, static_cast<uint32_t>(sp.mtp_kv_len), rope_pos,
                           false, compute_stream);
  sp.mtp_kv_len += 1;
}

void ErallmCudaEngine::run_mtp_prefill(const uint16_t* h_bf16, const uint32_t* token_ids,
                                       uint32_t T, uint32_t pos0) {
  if (!spec || !spec->mtp.loaded || !spec->mtp_enabled || T == 0u) return;
  auto& sp = *spec;
  auto& mtp = sp.mtp;
  struct PrefixGuard {
    w6prof::Profiler* p;
    ~PrefixGuard() {
      if (p != nullptr) p->set_prefix(nullptr);
    }
  } prefix_guard{profiler.get()};
  if (profiler) profiler->set_prefix("mtp.");

  if (pos0 > 0u && sp.mtp_has_last_h && sp.mtp_kv_len == static_cast<int32_t>(pos0 - 1u)) {
    append_mtp_kv_single(token_ids[0], pos0 - 1u);
  }

  // Require strictly contiguous MTP KV boundary (`mtp_kv_len == pos0`) before appending chunk pairs!
  if (sp.mtp_kv_len != static_cast<int32_t>(pos0)) {
    sp.mtp_has_last_h = false;
    return;
  }

  // Save final pre-mixer hidden `h_bf16[T - 1]` -> `sp.mtp_last_h` BEFORE overwriting arena `h_bf16`
  chk_cuda(q4pre::launch_bf16_to_f32(h_bf16 + static_cast<size_t>(T - 1u) * h_dim,
                                     sp.mtp_last_h.ptr(), h_dim, compute_stream),
           "save_mtp_last_h");

  if (T <= 1u) {
    sp.mtp_has_last_h = true;
    return;
  }
  const uint32_t N = T - 1u;
  const auto& L = prefill_arena_layout;
  uint8_t* ab = prefill_arena_buf.ptr();
  uint16_t* emb_dev = reinterpret_cast<uint16_t*>(ab + L.emb_dev_off);
  float* en_buf = reinterpret_cast<float*>(ab + L.mtp_en_off);
  float* hs_buf = reinterpret_cast<float*>(ab + L.mtp_hs_off);
  float* pe_buf = reinterpret_cast<float*>(ab + L.mtp_pe_off);
  float* ph_buf = reinterpret_cast<float*>(ab + L.mtp_ph_off);
  float* h_f32 = reinterpret_cast<float*>(ab + L.mtp_h_f32_off);

  if (prefill_emb_dma_pending) {
    chk_cuda(cudaEventSynchronize(prefill_emb_dma_ev), "cudaEventSynchronize(mtp_emb_pin)");
    prefill_emb_dma_pending = false;
  }
  if (embed_lookup_bf16(host_ctx, token_ids + 1u, N, prefill_emb_pin.ptr()) != 0) {
    throw std::runtime_error("run_mtp_prefill: batch embed lookup failed");
  }
  chk_cuda(
      cudaMemcpyAsync(emb_dev, prefill_emb_pin.ptr(), static_cast<size_t>(N) * d * sizeof(uint16_t),
                      cudaMemcpyHostToDevice, compute_stream),
      "mtp_prefill_emb_h2d");
  chk_cuda(cudaEventRecord(prefill_emb_dma_ev, compute_stream), "cudaEventRecord(mtp_emb_pin)");
  prefill_emb_dma_pending = true;

  // Input fuse as norms -> 2 FP32 SGEMMs -> fuse (wave6_mtp_prefill.h); the M <= 6 decode path keeps the GEMV.
  chk_cuda(q4spec::launch_mtp_input_norms(emb_dev, mtp.pre_fc_norm_emb.ptr(), nullptr, h_bf16,
                                          mtp.pre_fc_norm_hid.ptr(), en_buf, hs_buf, N, d, hc,
                                          cfg.rms_norm_eps, compute_stream),
           "launch_mtp_input_norms(prefill)");
  cublas_linear_f32(en_buf, mtp.fc_emb_f32.ptr(), pe_buf, N, d, d, compute_stream);
  cublas_linear_f32(hs_buf, mtp.fc_hid_f32.ptr(), ph_buf, N * hc, d, d, compute_stream);
  chk_cuda(q4spec::launch_mtp_fuse(pe_buf, ph_buf, h_f32, N, d, hc, compute_stream),
           "launch_mtp_fuse(prefill)");

  uint16_t* h_mtp_bf16 = reinterpret_cast<uint16_t*>(ab + L.h_bf16_off);
  chk_cuda(
      q4pre::launch_f32_to_bf16(
          h_f32, h_mtp_bf16, static_cast<uint32_t>(static_cast<size_t>(N) * h_dim), compute_stream),
      "launch_f32_to_bf16(mtp_prefill)");
  W6M("input_fuse", compute_stream);

  run_prefill_qsa_moe_layer(mtp.layer, mtp.k_cache.ptr(), mtp.v_cache.ptr(), mtp.idx_k_raw.ptr(),
                            mtp.idx_k_pool.ptr(), N, static_cast<uint32_t>(sp.mtp_kv_len), true);
  sp.mtp_kv_len += static_cast<int32_t>(N);
  sp.mtp_has_last_h = true;
}

extern "C" {

int32_t erallm_cuda_has_mtp(
    const ErallmCudaEngine* eng) {  // 1 | 0; -1 for a null or latched engine
  if (eng == nullptr || eng->engine_corrupted) return -1;
  return (eng->spec && eng->spec->mtp.loaded && eng->spec->mtp_enabled) ? 1 : 0;
}

int32_t erallm_cuda_mtp_max_drafts(
    const ErallmCudaEngine* eng) {  // validated 1..4; 0 for a null or latched engine
  if (eng == nullptr || eng->engine_corrupted) return 0;
  return static_cast<int32_t>(eng->mtp_max_drafts_cfg);
}

int32_t erallm_cuda_verify_step(ErallmCudaEngine* eng, const uint32_t* cand_tokens, size_t n_cand,
                                uint32_t* out_greedy_tokens, char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {
    if (n_cand == 0u || n_cand > erallm::SPEC_M_MAX) {
      erallm::write_c_err(err_buf, err_cap, "erallm_cuda_verify_step: n_cand must be in 1..6");
      return -1;
    }
    if (eng == nullptr || cand_tokens == nullptr || out_greedy_tokens == nullptr) {
      erallm::write_c_err(err_buf, err_cap, "erallm_cuda_verify_step: null pointer argument");
      return -1;
    }
    erallm::EngineEntry entry(eng->device_id, eng->profiler.get(), "erallm_cuda_verify_step");
    eng->verify_multi_row(cand_tokens, static_cast<uint32_t>(n_cand), out_greedy_tokens);
    entry.finish();
    return 0;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return -1;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_verify_step: unknown C++ exception");
    return -1;
  }
}

int32_t erallm_cuda_spec_commit_and_draft(ErallmCudaEngine* eng, size_t accepted_count,
                                          const uint32_t* accepted_greedy, size_t want_drafts,
                                          uint32_t* out_drafts, float* out_probs,
                                          size_t* out_drafts_len, char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {
    if (accepted_count == 0u || accepted_count > erallm::SPEC_M_MAX) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_spec_commit_and_draft: accepted_count out of range 1..6");
      return -1;
    }
    if (eng == nullptr || out_drafts_len == nullptr) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_spec_commit_and_draft: null pointer argument");
      return -1;
    }
    if (want_drafts > eng->mtp_max_drafts_cfg) {
      write_want_drafts_err(err_buf, err_cap, "erallm_cuda_spec_commit_and_draft",
                            eng->mtp_max_drafts_cfg);
      return -1;
    }
    if (want_drafts > 0u && (accepted_greedy == nullptr || out_drafts == nullptr)) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_spec_commit_and_draft: null draft/greedy buffer");
      return -1;
    }
    // Preserved-error slot first (host-only, before the device entry and any mutation); the commit latch stays
    // armed through the caller-device restore (`run_latched_entry`).
    w6frt1::preflight_then_enter(
        draft_may_preserve(*eng, want_drafts), [eng] { erallm::provision_preserved_cuda(*eng); },
        [&] {
          erallm::run_latched_entry(
              eng->engine_corrupted, eng->device_id, eng->profiler.get(),
              "erallm_cuda_spec_commit_and_draft", [&](w6guard::CorruptOnUnwind& commit_latch) {
                eng->commit_spec_and_draft(static_cast<uint32_t>(accepted_count), accepted_greedy,
                                           static_cast<uint32_t>(want_drafts), out_drafts,
                                           out_probs, out_drafts_len, commit_latch);
              });
        });
    return 0;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return -1;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap,
                        "erallm_cuda_spec_commit_and_draft: unknown C++ exception");
    return -1;
  }
}

int32_t erallm_cuda_mtp_draft_initial(ErallmCudaEngine* eng, uint32_t anchor_token,
                                      size_t want_drafts, uint32_t* out_drafts, float* out_probs,
                                      size_t* out_drafts_len, char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {
    if (eng == nullptr || out_drafts_len == nullptr ||
        (want_drafts > 0u && out_drafts == nullptr)) {
      erallm::write_c_err(err_buf, err_cap, "erallm_cuda_mtp_draft_initial: null pointer argument");
      return -1;
    }
    if (want_drafts > eng->mtp_max_drafts_cfg) {
      write_want_drafts_err(err_buf, err_cap, "erallm_cuda_mtp_draft_initial",
                            eng->mtp_max_drafts_cfg);
      return -1;
    }
    w6frt1::
        preflight_then_enter(  // preserved-error slot first (host-only, before the device entry)
            draft_may_preserve(*eng, want_drafts),
            [eng] { erallm::provision_preserved_cuda(*eng); },
            [&] {
              erallm::EngineEntry entry(eng->device_id, eng->profiler.get(),
                                        "erallm_cuda_mtp_draft_initial");
              eng->mtp_draft_initial(anchor_token, static_cast<uint32_t>(want_drafts), out_drafts,
                                     out_probs, out_drafts_len);
              entry.finish();
            });
    return 0;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return -1;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_mtp_draft_initial: unknown C++ exception");
    return -1;
  }
}

int32_t erallm_cuda_flush_spec(ErallmCudaEngine* eng, char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {
    if (eng == nullptr) {
      erallm::write_c_err(err_buf, err_cap, "erallm_cuda_flush_spec: eng is null");
      return -1;
    }
    erallm::EngineEntry entry(eng->device_id, eng->profiler.get(), "erallm_cuda_flush_spec");
    eng->flush_dc_gdn_commit();
    entry.finish();
    return 0;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return -1;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_flush_spec: unknown C++ exception");
    return -1;
  }
}

}  // extern "C"
