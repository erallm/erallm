// Opt-in verify audit (`ERALLM_CUDA_VERIFY_AUDIT=1`, default OFF): for every verify call, runs the M rows as
// serial M = 1 decode steps and as one eager multi-row verify from the same committed state, records per-layer
// outputs, restores state, and prints the first bitwise mismatch per row to stderr. Every touched persistent buffer
// (recurrent state, KV rows, `h_buf`, pending delayed-commit count) is snapshotted before the first mutation (incl. the
// delayed-commit flush) and restored by checked restores on success or by the guard on unwind; a failed restoration
// latches `engine_corrupted`. Debug tool only: it is slow
// (host snapshots) and never runs unless the env var is exactly "1".
// clang-format off
#include "cuda_engine_spec.h"
#include "wave6_audit_core.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
// clang-format on

using erallm::chk_cuda;
using w6audit::
    max_abs_diff;  // NaN-preserving: a NaN difference is never erased by a later finite entry

namespace {

struct Region {
  void* dev;
  size_t bytes;
  std::vector<unsigned char> host;
};

void snap(std::vector<Region>& rs) {
  for (auto& r : rs) {
    r.host.resize(r.bytes);
    chk_cuda(cudaMemcpy(r.host.data(), r.dev, r.bytes, cudaMemcpyDeviceToHost), "audit snapshot");
  }
}

void restore(const std::vector<Region>& rs) {
  for (const auto& r : rs) {
    if (!r.host.empty())
      chk_cuda(cudaMemcpy(r.dev, r.host.data(), r.bytes, cudaMemcpyHostToDevice), "audit restore");
  }
}

template <typename T>
void d2h(std::vector<T>& dst, size_t off, const T* src, size_t n) {
  chk_cuda(cudaMemcpy(dst.data() + off, src, n * sizeof(T), cudaMemcpyDeviceToHost), "audit d2h");
}

// Per-layer record layout: [branch d][xa d][topk_ids T][topk_wts T][moe d][h h_dim]
struct Rec {
  uint32_t d, h_dim, tt;
  size_t per_layer() const { return 3u * d + h_dim + 2u * tt; }
};

}  // namespace

void ErallmCudaEngine::audit_verify_vs_serial(uint32_t M) {
  auto& sp = *spec;
  cudaStream_t st = compute_stream;
  chk_cuda(cudaStreamSynchronize(st), "audit sync0");

  // 1. Persistent state touched by serial decode or verify at rows [pos, pos + M).
  std::vector<Region> regs;
  const uint32_t kvd = qsa_nkv * qsa_hd;
  const uint32_t p0 = static_cast<uint32_t>(pos),
                 p1 = std::min<uint32_t>(p0 + M, static_cast<uint32_t>(max_seq));
  for (uint32_t l = 0u; l < nl; ++l) {
    if (layers[l].is_linear) {
      regs.push_back({gdn_states[l].ptr(), gdn_states[l].count() * sizeof(float), {}});
      regs.push_back({gdn_conv_states[l].ptr(), gdn_conv_states[l].count() * sizeof(float), {}});
    } else {
      regs.push_back({qsa_k_caches[l].ptr() + static_cast<size_t>(p0) * kvd,
                      (p1 - p0) * kvd * sizeof(uint16_t),
                      {}});
      regs.push_back({qsa_v_caches[l].ptr() + static_cast<size_t>(p0) * kvd,
                      (p1 - p0) * kvd * sizeof(uint16_t),
                      {}});
      if (idx_hd > 0u) {
        regs.push_back({idx_k_raw_caches[l].ptr() + static_cast<size_t>(p0) * idx_hd,
                        (p1 - p0) * idx_hd * sizeof(float),
                        {}});
        const uint32_t q0 = p0 / idx_kpool, q1 = std::min<uint32_t>(p1 / idx_kpool + 1u, max_pools);
        regs.push_back({idx_k_pool_caches[l].ptr() + static_cast<size_t>(q0) * idx_hd,
                        (q1 - q0) * idx_hd * sizeof(float),
                        {}});
      }
    }
  }
  if (ple_conv_state.count() > 0u)
    regs.push_back({ple_conv_state.ptr(), ple_conv_state.count() * sizeof(float), {}});
  regs.push_back({h_buf.ptr(),
                  h_buf.count() * sizeof(float),
                  {}});  // prefix snapshots read the committed `h_buf`
  if (probit_on && probit_stats_dev.ptr() != nullptr) {
    regs.push_back(
        {probit_stats_dev.ptr(), probit_stats_dev.count() * sizeof(unsigned long long), {}});
  }
  // Audit-entry state, taken BEFORE the pending delayed commit is flushed: the regions above cover everything the
  // flush writes (GDN / conv / PLE conv state), and the pending count is restored with them, so the caller's verify
  // still consumes the entry commit exactly as without the audit.
  snap(regs);  // nothing is mutated before this point; `restore` skips regions not yet captured
  const uint32_t entry_pending = sp.dc_pending_commit;
  auto restore_guard =
      w6guard::make_restore_on_exit(engine_corrupted, [&regs, &sp, entry_pending, st] {
        const bool drained = cudaStreamSynchronize(st) ==
                             cudaSuccess;  // no in-flight audit kernel may race the copy
        restore(regs);
        sp.dc_pending_commit = entry_pending;
        return drained;
      });
  flush_dc_gdn_commit();  // both audit phases start from the committed state

  const Rec rc{d, h_dim, topk_total};
  const size_t pl = rc.per_layer();
  std::vector<float> ref(static_cast<size_t>(M) * nl * pl), ver(ref.size());
  std::vector<float> ref_lg(static_cast<size_t>(M) * vocab_size), ver_lg(ref_lg.size());
  std::vector<int64_t> ref_tok(M);
  std::vector<uint32_t> ver_tok(M);
  auto put_ids = [&](std::vector<float>& dst, size_t off, const int32_t* src) {
    std::vector<int32_t> tmp(topk_total);
    chk_cuda(cudaMemcpy(tmp.data(), src, topk_total * sizeof(int32_t), cudaMemcpyDeviceToHost),
             "audit ids");
    for (uint32_t i = 0u; i < topk_total; ++i) dst[off + i] = static_cast<float>(tmp[i]);
  };

  // 2. Serial M = 1 reference (exactly the decode_one eager layer sequence).
  for (uint32_t t = 0u; t < M; ++t) {
    chk_cuda(cudaMemcpyAsync(emb_bf16_dev.ptr(), sp.emb_bf16_m.ptr() + static_cast<size_t>(t) * d,
                             d * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st),
             "audit emb");
    chk_cuda(cudaMemcpyAsync(pos_buf.ptr(), sp.vx_pos_dev.ptr() + t, sizeof(int32_t),
                             cudaMemcpyDeviceToDevice, st),
             "audit pos");
    const uint16_t* ple_row =
        has_ple_any ? sp.ple_in_m.ptr() + static_cast<size_t>(t) * ple_dim : nullptr;
    const bool l0_fuse = !layers[0].has_ple;
    chk_cuda(q4dec::launch_embed_repeat_hc_and_rms_norm(
                 emb_bf16_dev.ptr(), l0_fuse ? layers[0].ha_norm.ptr() : nullptr, h_buf.ptr(),
                 l0_fuse ? hc_normed_bf16.ptr() : nullptr, d, hc, cfg.rms_norm_eps, st),
             "audit embed");
    bool pn = l0_fuse;
    for (uint32_t l = 0u; l < nl; ++l) {
      pn = run_layer_decode(l, pn, layers[l].has_ple ? ple_row : nullptr, st);
      const size_t o = (static_cast<size_t>(t) * nl + l) * pl;
      d2h(ref, o, branch_out.ptr(), d);
      d2h(ref, o + d, hc_xa_f32.ptr(), d);
      put_ids(ref, o + 2u * d, topk_ids_buf.ptr());
      d2h(ref, o + 2u * d + topk_total, topk_wts_buf.ptr(), topk_total);
      d2h(ref, o + 2u * d + 2u * topk_total, moe_out.ptr(), d);
      d2h(ref, o + 3u * d + 2u * topk_total, h_buf.ptr(), h_dim);
    }
    run_head_decode(st, pn);
    d2h(ref_lg, static_cast<size_t>(t) * vocab_size, logits_buf.ptr(), vocab_size);
    d2h(ref_tok, t, next_tok_buf.ptr(), 1u);
  }
  restore_guard.run_now();  // checked: back to the audit-entry state (throws, latched, on failure)
  flush_dc_gdn_commit();    // same deterministic flush: phase 3 starts from the phase 2 start state

  // 3. Eager multi-row verify from the same state (dc_pending_commit == 0 after the flush above).
  sp.ctl_pin.ptr()[0] = pos;
  sp.ctl_pin.ptr()[1] = 0;
  sp.ctl_pin.ptr()[2] = static_cast<int32_t>(sp.dc_parity ^ 1u);
  sp.ctl_pin.ptr()[3] = static_cast<int32_t>(sp.dc_parity);
  chk_cuda(
      cudaMemcpy(sp.ctl_dev.ptr(), sp.ctl_pin.ptr(), 4u * sizeof(int32_t), cudaMemcpyHostToDevice),
      "audit ctl");
  const bool l0_fuse =
      !layers[0].has_ple && hc_a8_ok && layers[0].ha_dn.is_a8 && layers[0].ha_up.is_a8;
  chk_cuda(q4spec::launch_embed_repeat_hc_and_rms_norm_m(
               sp.emb_bf16_m.ptr(), l0_fuse ? layers[0].ha_norm.ptr() : nullptr, sp.h_m.ptr(),
               l0_fuse ? sp.hc_normed_m.ptr() : nullptr, M, d, hc, cfg.rms_norm_eps, st),
           "audit embed_m");
  bool pn = l0_fuse;
  for (uint32_t l = 0u; l < nl; ++l) {
    pn = run_layer_verify_m(layers[l], l, M, false, 0u, 0u, pn, st);
    for (uint32_t t = 0u; t < M; ++t) {
      const size_t o = (static_cast<size_t>(t) * nl + l) * pl;
      d2h(ver, o, sp.branch_out_m.ptr() + static_cast<size_t>(t) * d, d);
      d2h(ver, o + d, sp.hc_xa_f32_m.ptr() + static_cast<size_t>(t) * d, d);
      put_ids(ver, o + 2u * d, sp.topk_ids_m.ptr() + static_cast<size_t>(t) * topk_total);
      d2h(ver, o + 2u * d + topk_total, sp.topk_wts_m.ptr() + static_cast<size_t>(t) * topk_total,
          topk_total);
      d2h(ver, o + 2u * d + 2u * topk_total, sp.moe_out_m.ptr() + static_cast<size_t>(t) * d, d);
      d2h(ver, o + 3u * d + 2u * topk_total, sp.h_m.ptr() + static_cast<size_t>(t) * h_dim, h_dim);
    }
  }
  run_head_verify_m(M, pn, st);
  d2h(ver_lg, 0u, sp.logits_m.ptr(), static_cast<size_t>(M) * vocab_size);
  d2h(ver_tok, 0u, sp.verify_toks_dev.ptr(), M);
  restore_guard
      .finish();  // final checked restore of the audit-entry state; disarms the unwind restore
  chk_cuda(cudaStreamSynchronize(st), "audit sync1");

  // 4. Report first mismatch per row: part order within a layer is branch, xa, ids, wts, moe, h.
  static const char* kPart[6] = {"attn_branch", "mlp_xa", "topk_ids", "topk_wts", "moe_out", "h"};
  const size_t part_off[7] = {
      0u, d, 2u * d, 2u * d + topk_total, 2u * d + 2u * topk_total, 3u * d + 2u * topk_total, pl};
  for (uint32_t t = 0u; t < M; ++t) {
    bool found = false;
    for (uint32_t l = 0u; l < nl && !found; ++l) {
      const size_t o = (static_cast<size_t>(t) * nl + l) * pl;
      for (int p = 0; p < 6 && !found; ++p) {
        const size_t n = part_off[p + 1] - part_off[p];
        if (std::memcmp(&ref[o + part_off[p]], &ver[o + part_off[p]], n * sizeof(float)) != 0) {
          std::fprintf(stderr, "VXAUDIT pos=%d M=%u row=%u layer=%u(%s) part=%s maxabs=%.3e\n", pos,
                       M, t, l, layers[l].is_linear ? "gdn" : "qsa", kPart[p],
                       max_abs_diff(&ref[o + part_off[p]], &ver[o + part_off[p]], n));
          found = true;
        }
      }
    }
    const float* a = &ref_lg[static_cast<size_t>(t) * vocab_size];
    const float* b = &ver_lg[static_cast<size_t>(t) * vocab_size];
    const bool lg_eq = std::memcmp(a, b, vocab_size * sizeof(float)) == 0;
    const bool tok_eq = static_cast<int64_t>(ver_tok[t]) == ref_tok[t];
    if (!found) {
      std::fprintf(
          stderr,
          "VXAUDIT pos=%d M=%u row=%u layers=exact logits=%s maxabs=%.3e argmax=%s(%lld/%u)\n", pos,
          M, t, lg_eq ? "exact" : "DIFF", max_abs_diff(a, b, vocab_size), tok_eq ? "same" : "DIFF",
          static_cast<long long>(ref_tok[t]), ver_tok[t]);
    } else if (!tok_eq) {
      std::fprintf(stderr, "VXAUDIT pos=%d M=%u row=%u argmax=DIFF(%lld/%u)\n", pos, M, t,
                   static_cast<long long>(ref_tok[t]), ver_tok[t]);
    }
  }
}
