// Wave 6 MTP prefill input fuse as GEMMs (decode_mtp_kernels.cu). `launch_mtp_input_fuse` runs the two
// [D, D] projections as a 4-rows-per-CTA GEMV, which is right for M <= 6 decode rows but re-reads every
// activation row per output column at prefill sizes (T - 1 emb rows + hc * (T - 1) hidden rows). Prefill
// instead runs: norms (same kernel) -> FP32 cuBLAS SGEMM (PEDANTIC math, no TF32) against weights
// dequantized once at load with the same `fmaf(q, scale, bias)` -> fuse (same kernel). Only the GEMM
// summation order differs; the MTP layer feeds drafts only, and exact verify decides every emitted token.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace q4spec {

cudaError_t launch_mtp_input_norms(const uint16_t* emb_bf16_m, const float* w_emb,
                                   const float* h_f32_m, const uint16_t* h_bf16_m,
                                   const float* w_hid, float* en_buf, float* hs_buf, uint32_t M,
                                   uint32_t D, uint32_t hc, float eps, cudaStream_t stream);

cudaError_t launch_mtp_fuse(const float* pe_buf, const float* ph_buf, float* h_out, uint32_t M,
                            uint32_t D, uint32_t hc, cudaStream_t stream);

// W [N, K] affine-8b g64 (`is_a8`) or BF16 -> FP32 row-major, element-identical to `k_affine_gemv_rows`.
cudaError_t launch_affine_dequant_f32(const uint32_t* w_u32, const uint16_t* scales,
                                      const uint16_t* biases, const uint16_t* w_bf16, bool is_a8,
                                      float* out_f32, uint32_t N, uint32_t K, cudaStream_t stream);

// Stream-ordered `dst[i] = base + i` for i < n <= 32 (kernel arguments, so no pinned staging buffer and no host
// fence). Feeds the MTP layer's per-row QSA decode steps their KV / RoPE positions in eager mode (cuda_engine_verify.cu).
cudaError_t launch_set_i32_seq(int32_t* dst, int32_t base, uint32_t n, cudaStream_t stream);

}  // namespace q4spec
