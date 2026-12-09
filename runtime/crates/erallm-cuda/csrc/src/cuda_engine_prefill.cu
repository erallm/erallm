// CUDA Engine Prefill Orchestration: Zero-Malloc PrefillArena, Zero-Sync GPU MoE Routing,
// Fused STQ-MMA MoE & Small-T Dense, cuBLAS Tensor Core GEMM, & QSA/GDN/PLE Prefill.
// clang-format off
#include "cuda_engine_state.h"
#include "cuda_engine_spec.h"
#include "qsa_v2_kernels.cuh"
#include "wave5_hc_prefill.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
// clang-format on

using erallm::chk_cublas;
using erallm::chk_cuda;
using erallm::HcLinearGpu;
using erallm::LayerWeightsGpu;
using erallm::PrefillArenaDims;
using erallm::PrefillArenaLayout;
using erallm::StqMatrixGpu;

namespace {

template <typename T>
inline T* arena_ptr(uint8_t* base, size_t off) noexcept {
  return reinterpret_cast<T*>(base + off);
}

}  // namespace

void ErallmCudaEngine::ensure_prefill_arena(uint32_t T, bool need_gdn_chunk) {
  const uint32_t gdn_dv_local =
      (gdn_nv > 0u && (gdn_val_dim % gdn_nv) == 0u) ? (gdn_val_dim / gdn_nv) : 0u;
  bool want_ck = need_gdn_chunk &&
                 erallm::gdn_chunk_shape_eligible(T, gdn_nk, gdn_nv, gdn_dk, gdn_dv_local) &&
                 kernel_env.gdn_chunk_pf;
  if (want_ck) {
    // Explicit opt-in + eligible shape: SM80+ is mandatory (cudaErrorUnsupportedPtxVersion, no FP32 fallback).
    bool dev_ready = false;
    chk_cuda(q4pre::gdn_chunk_runtime_ready(kernel_env.gdn_chunk_pf, &dev_ready),
             "ERALLM_CUDA_GDN_CHUNK_PF=1 (SM80+)");
    want_ck = dev_ready;
  }
  const size_t need_emb = static_cast<size_t>(T) * d;
  const size_t need_ple = static_cast<size_t>(T) * ple_dim;
  const bool pins_ok =
      (prefill_emb_pin.ptr() != nullptr && prefill_emb_pin.count() >= need_emb) &&
      (!has_ple_any || (prefill_ple_pin.ptr() != nullptr && prefill_ple_pin.count() >= need_ple));
  if (T <= prefill_arena_layout.cap_t && !prefill_arena_buf.empty() && pins_ok &&
      (!want_ck || prefill_arena_layout.gdn_ck_enabled)) {
    return;
  }
  // R13-M1: size the layout for the current call's `T` (never `max(T, old_cap)`), so a short WY call
  // after reset never reserves multi-chunk WY scratch, and reuse `prefill_arena_buf` when it already fits.
  const uint32_t target_t = T;
  PrefillArenaDims ad{};
  ad.d = d;
  ad.hc = hc;
  ad.h_dim = h_dim;
  ad.hc_lr = hc_lr;
  ad.moe_i = moe_i;
  ad.ne = ne;
  ad.topk = topk;
  ad.gdn_nk = gdn_nk;
  ad.gdn_nv = gdn_nv;
  ad.gdn_val_dim = gdn_val_dim;
  ad.gdn_conv_dim = gdn_conv_dim;
  ad.gdn_dk = gdn_dk;
  ad.qsa_nq = qsa_nq;
  ad.qsa_nkv = qsa_nkv;
  ad.qsa_hd = qsa_hd;
  ad.qsa_q_dim = qsa_nq * 2u * qsa_hd;
  ad.qsa_kv_dim = qsa_nkv * qsa_hd;
  ad.qsa_o_dim = qsa_nq * qsa_hd;
  ad.idx_nh = idx_nh;
  ad.idx_hd = idx_hd;
  ad.idx_qk_dim = (idx_nh + idx_nkv) * idx_hd;
  ad.idx_top_m = std::max(1u, idx_budget / idx_kpool);
  ad.ple_dim = ple_dim;
  ad.has_ple_any = has_ple_any;
  // R11-M2: reserve WY scratch strictly when this call needs and can run it (never grow WY for FP32-only calls).
  ad.enable_gdn_chunk = want_ck;

  const PrefillArenaLayout layout = erallm::compute_prefill_arena_layout(ad, target_t);
  // R11-M3: clear readiness before reallocating; reuse arena/pinned buffers when they already fit; publish last.
  prefill_arena_layout = PrefillArenaLayout{};
  if (prefill_arena_buf.nbytes() < layout.total_bytes) {
    prefill_arena_buf.alloc(&vram, layout.total_bytes, false);
  }
  const size_t target_emb = static_cast<size_t>(target_t) * d;
  const size_t target_ple = static_cast<size_t>(target_t) * ple_dim;
  if (prefill_emb_pin.ptr() == nullptr || prefill_emb_pin.count() < target_emb) {
    if (prefill_emb_dma_pending) {
      chk_cuda(cudaEventSynchronize(prefill_emb_dma_ev), "cudaEventSynchronize(prefill_emb_dma)");
      prefill_emb_dma_pending = false;
    }
    prefill_emb_pin.alloc(target_emb);
  }
  if (has_ple_any && (prefill_ple_pin.ptr() == nullptr || prefill_ple_pin.count() < target_ple)) {
    if (prefill_ple_dma_pending) {
      chk_cuda(cudaEventSynchronize(prefill_ple_dma_ev), "cudaEventSynchronize(prefill_ple_dma)");
      prefill_ple_dma_pending = false;
    }
    prefill_ple_pin.alloc(target_ple);
  }
  prefill_arena_layout = layout;
}

// Lazy tiled-prefill score scratch: allocated once (<= 4 MiB unless one row needs more) only when
// `ERALLM_CUDA_QSA_V2=1` or this call has > 4096 pools; nullptr (0 B) on the default <= 4096-pool path.
float* ErallmCudaEngine::ensure_qsa_v2_scores(uint32_t T, uint32_t pos0) {
  const uint64_t n_pool_max = (static_cast<uint64_t>(pos0) + T) / idx_kpool;
  if (!qsa_v2_on && !q4qsa2::needs_unbounded_select(n_pool_max)) return nullptr;
  if (qsa_v2_scores.empty()) {
    // Union scratch floor only under V2: the union launcher is unreachable with ERALLM_CUDA_QSA_V2 off.
    const size_t cap =
        q4qsa2::prefill_scores_cap(qsa_v2_on, max_pools, static_cast<uint32_t>(max_seq));
    qsa_v2_scores.alloc(&vram, cap, false);
  }
  return qsa_v2_scores.ptr();
}

void ErallmCudaEngine::cublas_linear_bf16(const uint16_t* A, const uint16_t* W, uint16_t* C,
                                          uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
  chk_cublas(cublasSetStream(cublas, stream), "cublasSetStream");
  const float alpha = 1.0f;
  const float beta = 0.0f;
  chk_cublas(
      cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N), static_cast<int>(M),
                   static_cast<int>(K), &alpha, W, CUDA_R_16BF, static_cast<int>(K), A, CUDA_R_16BF,
                   static_cast<int>(K), &beta, C, CUDA_R_16BF, static_cast<int>(N),
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
      "cublasGemmEx(bf16)");
}

// C[M, N] = A[M, K] @ W[N, K]^T, all FP32 row-major; the handle runs CUBLAS_PEDANTIC_MATH (true FP32, no TF32).
void ErallmCudaEngine::cublas_linear_f32(const float* A, const float* W, float* C, uint32_t M,
                                         uint32_t N, uint32_t K, cudaStream_t stream) {
  chk_cublas(cublasSetStream(cublas, stream), "cublasSetStream");
  const float alpha = 1.0f;
  const float beta = 0.0f;
  chk_cublas(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N), static_cast<int>(M),
                         static_cast<int>(K), &alpha, W, static_cast<int>(K), A,
                         static_cast<int>(K), &beta, C, static_cast<int>(N)),
             "cublasSgemm(f32)");
}

void ErallmCudaEngine::cublas_gemm_f16_tn(const uint16_t* A, const uint16_t* V_tn, uint16_t* C,
                                          uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
  chk_cublas(cublasSetStream(cublas, stream), "cublasSetStream");
  const float alpha = 1.0f;
  const float beta = 0.0f;
  chk_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N),
                          static_cast<int>(M), static_cast<int>(K), &alpha, V_tn, CUDA_R_16F,
                          static_cast<int>(K), A, CUDA_R_16F, static_cast<int>(K), &beta, C,
                          CUDA_R_16F, static_cast<int>(N), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
             "cublasGemmEx(f16_tn)");
}

void ErallmCudaEngine::cublas_bmm_f16_tn(const uint16_t* A, const uint16_t* V_tn, uint16_t* C,
                                         uint32_t B, uint32_t M, uint32_t N, uint32_t K,
                                         cudaStream_t stream) {
  chk_cublas(cublasSetStream(cublas, stream), "cublasSetStream");
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const long long strideV = static_cast<long long>(N) * K;
  const long long strideA = static_cast<long long>(M) * K;
  const long long strideC = static_cast<long long>(M) * N;
  chk_cublas(
      cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N),
                                 static_cast<int>(M), static_cast<int>(K), &alpha, V_tn, CUDA_R_16F,
                                 static_cast<int>(K), strideV, A, CUDA_R_16F, static_cast<int>(K),
                                 strideA, &beta, C, CUDA_R_16F, static_cast<int>(N), strideC,
                                 static_cast<int>(B), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
      "cublasGemmStridedBatchedEx(f16_tn)");
}

void ErallmCudaEngine::stq_prefill_gemm(const float* x_f32, const StqMatrixGpu& smat, float* y_out,
                                        uint32_t T, cudaStream_t stream) {
  const uint32_t K = smat.K;
  const uint32_t N = smat.N;
  if (T == 1u) {
    const uint32_t sk = erallm::recommended_split_k(K, N);
    chk_cuda(trellis::launch_trellis_dense_gemv(
                 smat.rate_n, x_f32, smat.trellis_u32.ptr(), smat.suh_f16.ptr(), smat.svh_f16.ptr(),
                 dense_ws.ptr(), dense_ctrs.ptr(), y_out, K, N, sk, stream),
             "launch_trellis_dense_gemv(prefill_T1)");
    return;
  }

  ensure_prefill_arena(T, false);
  uint8_t* ab = prefill_arena_buf.ptr();
  const PrefillArenaLayout& L = prefill_arena_layout;
  uint16_t* x_prep_f16 = arena_ptr<uint16_t>(ab, L.stq_x_prep_off);
  float* row_scales = arena_ptr<float>(ab, L.stq_row_scales_off);

  chk_cuda(trellis::launch_trellis_h128_in_f16_rowscale(x_f32, smat.suh_f16.ptr(), x_prep_f16,
                                                        row_scales, T, K, stream),
           "launch_trellis_h128_in_f16_rowscale");
  stq_prefill_gemm_prepped(smat, y_out, T, stream);
}

void ErallmCudaEngine::stq_prefill_gemm_prepped(const StqMatrixGpu& smat, float* y_out, uint32_t T,
                                                cudaStream_t stream) {
  // The x-prep producer already wrote into the live arena: never (re)size it here.
  if (T < 2u || T > prefill_arena_layout.cap_t || prefill_arena_buf.empty()) {
    throw std::logic_error(
        "stq_prefill_gemm_prepped: needs 2 <= T <= arena cap_t (T == 1 is the x_f32 GEMV)");
  }
  const uint32_t K = smat.K;
  const uint32_t N = smat.N;
  uint8_t* ab = prefill_arena_buf.ptr();
  const PrefillArenaLayout& L = prefill_arena_layout;
  uint16_t* x_prep_f16 = arena_ptr<uint16_t>(ab, L.stq_x_prep_off);
  float* row_scales = arena_ptr<float>(ab, L.stq_row_scales_off);

  // Hybrid dispatch: fused STQ-MMA direct (zero FP16 weight unpack) for T < 256 or wide matrices;
  // arena-backed cuBLAS FP16 TN GEMM for large T >= 256 when matrix fits in `prefill_v_f16`.
  // Opt-in (default OFF): ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T=1 keeps every T on the fused path
  // (SM80+ device and image required, else cudaErrorUnsupportedPtxVersion; never cuBLAS);
  // ERALLM_CUDA_TRELLIS_PREFILL_V2=1/2 selects the cp.async+ldmatrix v2 kernel (else v1).
  bool dense_fused_all_t = false;
  chk_cuda(
      trellis::trellis_dense_fused_all_t(kernel_env.trellis_dense_fused_all_t, &dense_fused_all_t),
      "trellis_dense_fused_all_t");
  if (T < 256u || dense_fused_all_t || static_cast<size_t>(K) * N > prefill_v_f16.count()) {
    int v2_mode = 0;
    chk_cuda(trellis::trellis_prefill_v2_mode(kernel_env.trellis_prefill_v2, &v2_mode),
             "trellis_prefill_v2_mode");
    chk_cuda(trellis::launch_trellis_dense_mma_prefill_v2(
                 v2_mode, smat.rate_n, x_prep_f16, row_scales, smat.trellis_u32.ptr(),
                 smat.svh_f16.ptr(), y_out, T, K, N, stream),
             "launch_trellis_dense_mma_prefill");
    return;
  }

  uint16_t* y_pre_f16 = arena_ptr<uint16_t>(ab, L.stq_y_pre_off);
  chk_cuda(trellis::launch_trellis_unpack_f16_tn(smat.rate_n, smat.trellis_u32.ptr(),
                                                 prefill_v_f16.ptr(), K, N, stream),
           "launch_trellis_unpack_f16_tn");
  cublas_gemm_f16_tn(x_prep_f16, prefill_v_f16.ptr(), y_pre_f16, T, N, K, stream);
  chk_cuda(trellis::launch_trellis_h128_out_f32_from_f16(y_pre_f16, smat.svh_f16.ptr(), row_scales,
                                                         y_out, T, N, stream),
           "launch_trellis_h128_out_f32_from_f16");
}

void ErallmCudaEngine::hc_forward_bf16_prefill(const uint16_t* h_bf16, const float* w_norm,
                                               const HcLinearGpu& w_dn, const HcLinearGpu& w_up,
                                               const uint16_t* w_inj, uint16_t* normed_bf16,
                                               uint16_t* mix_bf16, uint16_t* up_out_bf16,
                                               uint16_t* mixed_bf16, float* mixed_f32,
                                               uint16_t* inj_bf16, uint32_t T, cudaStream_t stream,
                                               bool pre_normed) {
  // `pre_normed`: Wave 5A `hc_write_prefill` already wrote this site's `normed_bf16` (0-ULP identical).
  if (pre_normed && !wave5_hc_prefill_on)
    throw std::logic_error("hc_forward_bf16_prefill: pre_normed needs Wave 5A");
  if (!pre_normed) {
    chk_cuda(q4dec::launch_hc_rms_norm_bf16_2d(h_bf16, w_norm, normed_bf16, T, d, hc,
                                               cfg.rms_norm_eps, stream),
             "launch_hc_rms_norm_bf16_2d");
  }
  if (wave5_hc_prefill_on) {  // fused BF16 MMA down + inj and up + gate + stream mean (no cuBLAS, no up_out)
    const bool has_inj = w_inj != nullptr && inj_bf16 != nullptr;
    chk_cuda(q4w5::launch_hc_prefill_down_inj_mma(q4w5::hc_lin_view(w_dn), normed_bf16,
                                                  has_inj ? w_inj : nullptr, mix_bf16,
                                                  has_inj ? inj_bf16 : nullptr, T, hc, stream),
             "launch_hc_prefill_down_inj_mma");
    chk_cuda(q4w5::launch_hc_prefill_up_mix_mma(q4w5::hc_lin_view(w_up), mix_bf16, normed_bf16,
                                                mixed_bf16, mixed_f32, T, d, hc, stream),
             "launch_hc_prefill_up_mix_mma");
    return;
  }
  const uint16_t* w_dn_bf = dequant_hc_w_bf16(w_dn, stream);
  cublas_linear_bf16(normed_bf16, w_dn_bf, mix_bf16, T, hc_lr, h_dim, stream);
  const uint32_t mix_n = erallm::checked_pos_i32_mul(T, hc_lr, "hc_prefill T*hc_lr");
  chk_cuda(q4pre::launch_div_silu_bf16_inplace(mix_bf16, mix_n, static_cast<float>(hc), stream),
           "launch_div_silu_bf16_inplace");
  const uint16_t* w_up_bf = dequant_hc_w_bf16(w_up, stream);
  cublas_linear_bf16(mix_bf16, w_up_bf, up_out_bf16, T, h_dim, hc_lr, stream);
  chk_cuda(q4dec::launch_hc_mix_mean_bf16_2d(up_out_bf16, normed_bf16, mixed_bf16, mixed_f32, T, d,
                                             hc, stream),
           "launch_hc_mix_mean_bf16_2d");
  if (w_inj != nullptr && inj_bf16 != nullptr) {
    cublas_linear_bf16(normed_bf16, w_inj, inj_bf16, T, hc, h_dim, stream);
    const uint32_t inj_n = erallm::checked_pos_i32_mul(T, hc, "hc_prefill T*hc");
    chk_cuda(
        q4pre::launch_div_2sigmoid_bf16_inplace(inj_bf16, inj_n, static_cast<float>(hc), stream),
        "launch_div_2sigmoid_bf16_inplace");
  }
}

// HC residual write; with Wave 5A and a `next_norm`, also writes the next site's `normed_bf16` in the same
// pass and returns true (the caller then passes `pre_normed = true`). Wave 5A OFF: baseline launch only.
bool ErallmCudaEngine::hc_write_prefill(uint16_t* h_bf16, const float* ba_f, const uint16_t* inj_bf,
                                        uint32_t T, const float* next_norm, uint16_t* normed_bf16,
                                        const char* site) {
  if (wave5_hc_prefill_on && next_norm != nullptr) {
    chk_cuda(
        q4w5::launch_hc_write_and_rms_norm_bf16_2d(h_bf16, ba_f, inj_bf, next_norm, normed_bf16, T,
                                                   d, hc, cfg.rms_norm_eps, compute_stream),
        "launch_hc_write_and_rms_norm_bf16_2d");
    return true;
  }
  chk_cuda(q4dec::launch_hc_write_bf16_2d(h_bf16, ba_f, inj_bf, T, d, hc, compute_stream), site);
  return false;
}

// `op_latch` spans the whole public prefill: already armed by `prefill_all`, never disarmed here.
void ErallmCudaEngine::prefill_chunk(const uint32_t* token_ids, uint32_t T, bool run_head,
                                     bool allow_gdn_chunk, w6guard::CorruptOnUnwind& op_latch) {
  if (T == 1u) {
    decode_one(token_ids[0], op_latch);
    return;
  }
  tok_ready_pending = false;  // this chunk's head rewrites `next_tok_buf`
  if (T > erallm::MAX_PREFILL_CHUNK) {
    throw std::runtime_error("prefill_chunk exceeds MAX_PREFILL_CHUNK");
  }
  if (pos + static_cast<int32_t>(T) > max_seq) {
    throw std::runtime_error("Sequence length exceeds max_seq=" + std::to_string(max_seq));
  }
  for (uint32_t t = 0u; t < T; ++t) {
    if (token_ids[t] >= vocab_size) {
      throw std::out_of_range("prefill_chunk: token_id out of vocab range");
    }
  }
  const uint32_t pos0 = static_cast<uint32_t>(pos);

  ensure_prefill_arena(T, allow_gdn_chunk);
  w6prof::EngineStep prof_step(
      profiler.get(),
      profiler ? "pf_c" + std::to_string(pos0 / erallm::MAX_PREFILL_CHUNK) : std::string(),
      compute_stream, 3000u);
  uint8_t* ab = prefill_arena_buf.ptr();
  const PrefillArenaLayout& L = prefill_arena_layout;

  // 1. Pinned host embed lookup (BF16) + event-fenced async DMA -> repeat across HC streams
  if (prefill_emb_dma_pending) {
    chk_cuda(cudaEventSynchronize(prefill_emb_dma_ev), "cudaEventSynchronize(prefill_emb_dma)");
    prefill_emb_dma_pending = false;
  }
  if (embed_lookup_bf16(host_ctx, token_ids, T, prefill_emb_pin.ptr()) != 0) {
    throw std::runtime_error("prefill_chunk: host embed_lookup_bf16 callback failed");
  }
  uint16_t* emb_dev = arena_ptr<uint16_t>(ab, L.emb_dev_off);
  uint16_t* h_bf16 = arena_ptr<uint16_t>(ab, L.h_bf16_off);
  chk_cuda(
      cudaMemcpyAsync(emb_dev, prefill_emb_pin.ptr(), static_cast<size_t>(T) * d * sizeof(uint16_t),
                      cudaMemcpyHostToDevice, compute_stream),
      "cudaMemcpyAsync(prefill_emb)");
  chk_cuda(cudaEventRecord(prefill_emb_dma_ev, compute_stream), "cudaEventRecord(prefill_emb_dma)");
  prefill_emb_dma_pending = true;
  chk_cuda(q4pre::launch_repeat_hc_bf16(emb_dev, h_bf16, T, d, hc, compute_stream),
           "launch_repeat_hc_bf16");

  // 2. PLE host hashing + DMA, issued right before the first PLE layer so the host work overlaps the GPU work of
  //    the layers before it (same callback order and data; only the host issue point moves).
  uint16_t* ple_embs = arena_ptr<uint16_t>(ab, L.ple_embs_off);
  auto stage_ple = [&]() {
    if (prefill_ple_dma_pending) {
      chk_cuda(cudaEventSynchronize(prefill_ple_dma_ev), "cudaEventSynchronize(prefill_ple_dma)");
      prefill_ple_dma_pending = false;
    }
    if (ple_step_batch_bf16(host_ctx, token_ids, T, 0u, prefill_ple_pin.ptr()) != 0) {
      throw std::runtime_error("prefill_chunk: host ple_step_batch_bf16 callback failed");
    }
    chk_cuda(cudaMemcpyAsync(ple_embs, prefill_ple_pin.ptr(),
                             static_cast<size_t>(T) * ple_dim * sizeof(uint16_t),
                             cudaMemcpyHostToDevice, compute_stream),
             "cudaMemcpyAsync(prefill_ple)");
    chk_cuda(cudaEventRecord(prefill_ple_dma_ev, compute_stream),
             "cudaEventRecord(prefill_ple_dma)");
    prefill_ple_dma_pending = true;
    if (ple_weight_scale != 1.0f) {
      const uint32_t ple_n = erallm::checked_pos_i32_mul(T, ple_dim, "ple_prefill T*ple_dim");
      chk_cuda(
          q4pre::launch_scale_bf16(ple_embs, ple_embs, ple_n, ple_weight_scale, compute_stream),
          "launch_scale_bf16(ple_prefill)");
    }
  };

  W6M("embed", compute_stream);
  uint16_t* hc_normed = arena_ptr<uint16_t>(ab, L.hc_normed_off);
  uint16_t* hc_mix = arena_ptr<uint16_t>(ab, L.hc_mix_off);
  uint16_t* hc_up_out = arena_ptr<uint16_t>(ab, L.hc_up_out_off);
  uint16_t* xa_bf = arena_ptr<uint16_t>(ab, L.xa_bf_off);
  uint16_t* inj_bf = arena_ptr<uint16_t>(ab, L.inj_bf_off);
  float* xa_f = arena_ptr<float>(ab, L.xa_f_off);

  const uint32_t max_tiles =
      static_cast<uint32_t>((static_cast<size_t>(T) * topk + 63u) / 64u) + ne;

  // Layers mutate GDN / PLE recurrent state and QSA KV before `pos` advances (latch armed since `prefill_all`).
  op_latch.arm();
  bool attn_normed =
      false;  // Wave 5A: the previous MLP write already produced this layer's attn norm
  bool ple_staged = false;
  for (uint32_t l_idx = 0u; l_idx < nl; ++l_idx) {
    const LayerWeightsGpu& lw = layers[l_idx];
    if (lw.has_ple) {  // PLE prefill (zero malloc); has_ple_any <=> some layer stages exactly once per chunk
      if (!ple_staged) stage_ple();
      ple_staged = true;
      run_prefill_ple(lw, T, ple_embs);
    }

    // Attn HC4 forward
    hc_forward_bf16_prefill(h_bf16, lw.ha_norm.ptr(), lw.ha_dn, lw.ha_up, lw.ha_inj.ptr(),
                            hc_normed, hc_mix, hc_up_out, xa_bf, xa_f, inj_bf, T, compute_stream,
                            attn_normed);
    W6M("hc", compute_stream);

    if (lw.is_linear) {
      run_prefill_gdn_attn(lw, l_idx, T, allow_gdn_chunk);
    } else {
      run_prefill_qsa_attn(lw, qsa_k_caches[l_idx].ptr(), qsa_v_caches[l_idx].ptr(),
                           idx_k_raw_caches[l_idx].ptr(), idx_k_pool_caches[l_idx].ptr(), T, pos0);
    }
    // Next layer's attn norm fuses into the MLP write unless its PLE prefill rewrites `h_bf16` first.
    const bool fuse_next = (l_idx + 1u < nl) && !layers[l_idx + 1u].has_ple;
    attn_normed =
        run_prefill_mlp(lw, T, max_tiles, fuse_next ? layers[l_idx + 1u].ha_norm.ptr() : nullptr);
  }

  pos += static_cast<int32_t>(T);
  if (run_head) {
    chk_cuda(q4pre::launch_bf16_to_f32(h_bf16 + static_cast<size_t>(T - 1u) * h_dim, h_buf.ptr(),
                                       h_dim, compute_stream),
             "launch_bf16_to_f32(final_h)");
    run_head_decode(compute_stream);
  }
  run_mtp_prefill(h_bf16, token_ids, T, pos0);
  W6M("mtp_prefill", compute_stream);
  prof_step.commit(compute_stream);
}

// The ENTIRE token span is validated with zero mutations first; `op_latch` (owned by the public C ABI call) is then
// armed BEFORE the speculation flush, any stateful host callback (PLE hasher, embed) or state write, and stays armed
// across every chunk and the caller's final readback (which waits for every write, incl. a 1-token tail chunk's
// deferred MTP append).
void ErallmCudaEngine::prefill_all(const uint32_t* token_ids, size_t n_tokens,
                                   w6guard::CorruptOnUnwind& op_latch) {
  if (engine_corrupted) {
    throw std::runtime_error(
        "prefill_all: engine state corrupted by prior recovery failure; reset() required");
  }
  if (token_ids == nullptr) throw std::invalid_argument("prefill_all: token_ids is null");
  if (n_tokens == 0u) throw std::runtime_error("prefill requires n_tokens >= 1");
  if (pos < 0 || n_tokens > static_cast<size_t>(max_seq) ||
      static_cast<size_t>(pos) + n_tokens > static_cast<size_t>(max_seq)) {
    throw std::runtime_error("prefill exceeds max_seq=" + std::to_string(max_seq));
  }
  for (size_t t = 0u; t < n_tokens; ++t) {
    if (token_ids[t] >= vocab_size)
      throw std::out_of_range("prefill_all: token_id out of vocab range");
  }
  op_latch.arm();
  flush_dc_gdn_commit();
  if (spec) {
    spec->verify_pending = false;
    spec->verify_pending_m = 0u;
    spec->verify_pending_pos = -1;
  }
  constexpr size_t CHUNK_SIZE = erallm::MAX_PREFILL_CHUNK;
  const bool allow_gdn_chunk = erallm::gdn_chunk_prefill_allowed(pos, n_tokens, CHUNK_SIZE);
  for (size_t i0 = 0u; i0 < n_tokens; i0 += CHUNK_SIZE) {
    const size_t chunk = std::min(CHUNK_SIZE, n_tokens - i0);
    const bool is_last = (i0 + chunk >= n_tokens);
    prefill_chunk(token_ids + i0, static_cast<uint32_t>(chunk), is_last, allow_gdn_chunk, op_latch);
  }
}
