// Recipe B non-STQ dense linears: raw BF16 trunk linears and the affine-8b/g64 lm_head.
//   * decode / verify: `dense_gemv_m` (FP32 x, FP32 accumulation, per-row math independent of M, so verify rows
//     stay bit-identical to M = 1 decode);
//   * prefill: `dense_prefill_gemm` (T == 1: the same GEMV; T >= 2: x = hi + lo BF16 planes through two cuBLAS
//     BF16 GEMMs with FP32 output, i.e. ~16 activation mantissa bits);
//   * a non-STQ shared expert cannot ride the fused trellis MoE kernels as slot `ne`: those kernels then get
//     `num_experts = ne` (slot `ne` contributes exactly 0) and `run_dense_shared_expert_m` adds
//     `sigmoid(shared_gate) * down(silu(gate x) * up x)` (router slot `topk` weight) afterwards.
// clang-format off
#include "cuda_engine_state.h"
#include "cuda_engine_spec.h"
#include "dense_any_gemv.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
// clang-format on

using erallm::chk_cublas;
using erallm::chk_cuda;
using erallm::DenseKind;
using erallm::LayerWeightsGpu;
using erallm::StqMatrixGpu;

namespace {

// Every dense linear of one layer (STQ or not).
template <class F>
void for_each_dense(const LayerWeightsGpu& lw, F&& f) {
  for (const StqMatrixGpu* m : {&lw.gdn_in_proj_qkv, &lw.gdn_in_proj_z, &lw.gdn_out_proj,
                                &lw.qsa_q_proj, &lw.qsa_k_proj, &lw.qsa_v_proj, &lw.qsa_o_proj,
                                &lw.qsa_index_qk_proj, &lw.sh_gate, &lw.sh_up, &lw.sh_down}) {
    if (m->K != 0u) f(*m);
  }
}

}  // namespace

void ErallmCudaEngine::init_dense_scratch() {
  bool any_non_stq = false;
  bool shared_non_stq = false;
  uint32_t max_prefill_k = 0u;
  auto visit_layer = [&](const LayerWeightsGpu& lw) {
    for_each_dense(lw, [&](const StqMatrixGpu& m) {
      if (m.is_stq()) return;
      any_non_stq = true;
      max_prefill_k = std::max(max_prefill_k, m.K);
    });
    if (lw.sh_gate.K != 0u && !lw.sh_gate.is_stq()) shared_non_stq = true;
  };
  for (const LayerWeightsGpu& lw : layers) visit_layer(lw);
  if (spec && spec->mtp.loaded) visit_layer(spec->mtp.layer);
  if (!head.lm_head.is_stq()) any_non_stq = true;  // decode / verify GEMV only (no prefill GEMM)
  has_non_stq_dense = any_non_stq;
  if (max_prefill_k > 0u) {
    const uint32_t max_t =
        std::min<uint32_t>(static_cast<uint32_t>(max_seq), erallm::MAX_PREFILL_CHUNK);
    const size_t elems = erallm::checked_alloc_elems_bytes(
        static_cast<size_t>(2u) * max_t, max_prefill_k, sizeof(uint16_t), "dense_x_hilo");
    dense_x_hilo.alloc(&vram, elems);
  }
  if (shared_non_stq) {
    dense_sh_gate.alloc(&vram, static_cast<size_t>(erallm::SPEC_M_MAX) * moe_i);
    dense_sh_up.alloc(&vram, static_cast<size_t>(erallm::SPEC_M_MAX) * moe_i);
    dense_sh_out.alloc(&vram, static_cast<size_t>(erallm::SPEC_M_MAX) * d);
  }
}

void ErallmCudaEngine::dense_gemv_m(const StqMatrixGpu& w, const float* x, uint32_t ldx, float* y,
                                    uint32_t ldy, uint32_t M, cudaStream_t stream) {
  switch (w.kind) {
    case DenseKind::Bf16:
      chk_cuda(dnany::launch_bf16w_gemv_m(x, ldx, w.weight_bf16.ptr(), y, ldy, M, w.K, w.N, stream),
               "dnany::launch_bf16w_gemv_m");
      return;
    case DenseKind::Affine8:
      chk_cuda(dnany::launch_a8w_gemv_m(x, ldx, w.a8_u32.ptr(), w.a8_scales.ptr(),
                                        w.a8_biases.ptr(), y, ldy, M, w.K, w.N, stream),
               "dnany::launch_a8w_gemv_m");
      return;
    case DenseKind::Stq:
      break;
  }
  throw std::logic_error("dense_gemv_m: STQ matrix routed to the non-STQ dense GEMV");
}

void ErallmCudaEngine::dense_prefill_gemm(const float* x_f32, const StqMatrixGpu& w, float* y_out,
                                          uint32_t T, cudaStream_t stream) {
  if (w.is_stq()) throw std::logic_error("dense_prefill_gemm: STQ matrix");
  if (T == 0u) throw std::logic_error("dense_prefill_gemm: T == 0");
  if (T == 1u) {
    dense_gemv_m(w, x_f32, w.K, y_out, w.N, 1u, stream);
    return;
  }
  const uint16_t* w_bf16 = w.weight_bf16.ptr();
  if (w.kind == DenseKind::Affine8) {
    if (static_cast<size_t>(w.K) * w.N > prefill_v_f16.count()) {
      throw std::logic_error("dense_prefill_gemm: affine-8 matrix exceeds prefill_v_f16");
    }
    chk_cuda(
        q4dec::launch_dequant_affine8_bf16(w.a8_u32.ptr(), w.a8_scales.ptr(), w.a8_biases.ptr(),
                                           prefill_v_f16.ptr(), w.N, w.K, stream),
        "launch_dequant_affine8_bf16(dense prefill)");
    w_bf16 = prefill_v_f16.ptr();
  }
  const size_t n_x = static_cast<size_t>(T) * w.K;
  if (2u * n_x > dense_x_hilo.count()) {
    throw std::logic_error("dense_prefill_gemm: T * K exceeds the dense_x_hilo scratch");
  }
  uint16_t* x_hi = dense_x_hilo.ptr();
  uint16_t* x_lo = x_hi + n_x;
  chk_cuda(dnany::launch_split_bf16_hilo(x_f32, x_hi, x_lo, n_x, stream),
           "dnany::launch_split_bf16_hilo");
  chk_cublas(cublasSetStream(cublas, stream), "cublasSetStream");
  const float alpha = 1.0f;
  const float beta0 = 0.0f;
  const float beta1 = 1.0f;
  // y[T, N] (+)= x_plane[T, K] @ W[N, K]^T, BF16 inputs, FP32 accumulate and output.
  for (int plane = 0; plane < 2; ++plane) {
    chk_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(w.N),
                            static_cast<int>(T), static_cast<int>(w.K), &alpha, w_bf16, CUDA_R_16BF,
                            static_cast<int>(w.K), plane == 0 ? x_hi : x_lo, CUDA_R_16BF,
                            static_cast<int>(w.K), plane == 0 ? &beta0 : &beta1, y_out, CUDA_R_32F,
                            static_cast<int>(w.N), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
               "cublasGemmEx(dense bf16 hi/lo)");
  }
}

void ErallmCudaEngine::run_dense_shared_expert_m(const LayerWeightsGpu& lw, const float* x_m,
                                                 const float* topk_wts_m, float* moe_out_m,
                                                 uint32_t M, cudaStream_t stream) {
  if (lw.sh_gate.is_stq() || lw.sh_up.is_stq() || lw.sh_down.is_stq()) {
    throw std::logic_error("run_dense_shared_expert_m: STQ shared expert");
  }
  if (dense_sh_gate.empty() || dense_sh_up.empty() || dense_sh_out.empty()) {
    throw std::logic_error("run_dense_shared_expert_m: dense shared-expert scratch not allocated");
  }
  for (uint32_t m0 = 0u; m0 < M; m0 += erallm::SPEC_M_MAX) {
    const uint32_t mc = std::min<uint32_t>(M - m0, erallm::SPEC_M_MAX);
    const float* xm = x_m + static_cast<size_t>(m0) * d;
    dense_gemv_m(lw.sh_gate, xm, d, dense_sh_gate.ptr(), moe_i, mc, stream);
    dense_gemv_m(lw.sh_up, xm, d, dense_sh_up.ptr(), moe_i, mc, stream);
    chk_cuda(dnany::launch_swiglu_inplace_f32(dense_sh_gate.ptr(), dense_sh_up.ptr(),
                                              static_cast<size_t>(mc) * moe_i, stream),
             "dnany::launch_swiglu_inplace_f32(shared)");
    dense_gemv_m(lw.sh_down, dense_sh_gate.ptr(), moe_i, dense_sh_out.ptr(), d, mc, stream);
    chk_cuda(dnany::launch_add_scaled_rows(moe_out_m + static_cast<size_t>(m0) * d, d,
                                           dense_sh_out.ptr(),
                                           topk_wts_m + static_cast<size_t>(m0) * topk_total,
                                           topk_total, topk, mc, d, stream),
             "dnany::launch_add_scaled_rows(shared)");
  }
}
