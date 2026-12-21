#pragma once

// clang-format off
#include "erallm_cuda.h"
#include "ple_affine8_plan.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
// clang-format on

#if defined(__CUDACC__) || defined(ERALLM_HAS_CUDA)
// clang-format off
#include <cuda_runtime.h>
// clang-format on
#endif

namespace erallm {

static constexpr double GIB_1024 = 1073741824.0;
static constexpr uint32_t STQ_TILE = 16u;
static constexpr uint32_t MAX_CUDA_EXPERTS = 256u;
static constexpr uint32_t MAX_CUDA_HEAD_DIM = 256u;

inline bool is_supported_stq_rate(int32_t rate_n) {
  switch (rate_n) {
    case 32:
    case 42:
    case 48:
    case 52:
    case 56:
    case 64:
    case 72:
    case 80:
    case 96:
      return true;
    default:
      return false;
  }
}

inline uint32_t recommended_split_k(uint32_t K, uint32_t N, uint32_t sm_count = 128u,
                                    uint32_t target_ctas_per_sm = 4u) {
  const uint32_t n_blks = N / 128u;
  const uint32_t max_sk = K / 128u;
  if (n_blks == 0u || max_sk == 0u) return 1u;
  const uint32_t target_ctas = sm_count * target_ctas_per_sm;
  if (n_blks >= target_ctas) return 1u;
  const uint32_t need = (target_ctas + n_blks - 1u) / n_blks;
  uint32_t sk = 1u;
  while (sk * 2u <= need && sk * 2u <= max_sk && sk < 32u) {
    sk *= 2u;
  }
  return (sk < max_sk) ? sk : max_sk;
}

inline float bf16_u16_to_f32(uint16_t u) {
  const uint32_t bits = static_cast<uint32_t>(u) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

// IEEE round-to-nearest-even FP32 -> BF16 uint16.
inline uint16_t f32_to_bf16_u16_rne(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16u) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16u) & 1u;
  const uint32_t rb = 0x7FFFu + lsb;
  return static_cast<uint16_t>((u + rb) >> 16u);
}

inline float bf16_round_f32_host(float f) {
  return bf16_u16_to_f32(f32_to_bf16_u16_rne(f));
}

// Allocation-free C-ABI error formatter and 0-GPU testable bundle/tensor validators
// (implemented in `src/cuda_engine_cabi.cu`).
void write_c_err(char* err_buf, size_t err_cap, const char* msg) noexcept;
void clear_c_err(char* err_buf, size_t err_cap) noexcept;

void validate_cuda_bundle_view(const ErallmCudaBundleView* view);
// `_v5` probit fields (`cuda_engine_cabi.cu`): off = null / 0 / 0 / 0 / 0; on = per-layer sigmas + tau + flags/taper
// on a supported geometry (top-8, norm_topk_prob, 9..=256 experts). Host-only; called by `validate_cuda_bundle_view`.
void validate_probit_view(const ErallmCudaBundleView* view);
// Config the engine runs with: `num_experts_per_tok + 1` routed slots when probit is on, else `view->config`.
ErallmCudaModelConfig runtime_model_config(const ErallmCudaBundleView* view);

void validate_bf16_tensor_1d(const ErallmCudaTensorView& tv, const char* key,
                             uint32_t expected_len);

void validate_bf16_tensor_2d(const ErallmCudaTensorView& tv, const char* key,
                             uint32_t expected_rows, uint32_t expected_cols);

void validate_bf16_conv1d_tensor(const ErallmCudaTensorView& tv, const char* key,
                                 uint32_t expected_channels, uint32_t expected_klen);

void validate_affine_tensor_triple(const ErallmCudaTensorView& w, const ErallmCudaTensorView& sc,
                                   const ErallmCudaTensorView& bi, int32_t bits, int32_t group_size,
                                   size_t& out_rows, size_t& out_k_words, size_t& out_k_cols,
                                   size_t& out_n_groups);

void validate_affine_tensor_shape(const ErallmCudaTensorView& w, const ErallmCudaTensorView& sc,
                                  const ErallmCudaTensorView& bi, int32_t bits, int32_t group_size,
                                  const char* base, uint32_t expected_rows, uint32_t expected_cols,
                                  size_t& out_rows, size_t& out_k_words, size_t& out_k_cols,
                                  size_t& out_n_groups);

void validate_stq_tensor_shape(const ErallmCudaTensorView& tr, const ErallmCudaTensorView& su,
                               const ErallmCudaTensorView& sv, const char* base,
                               uint32_t expected_K, uint32_t expected_N, int32_t& out_rate_n);

void validate_hc_dequant_capacity(uint32_t R, uint32_t K, size_t scratch_elems);

void dequant_affine_rows_f32_checked(const uint32_t* w_u32, const uint16_t* sc_bf16,
                                     const uint16_t* bi_bf16, size_t n_rows, size_t k_words,
                                     int32_t bits, int32_t group_size, size_t sc_len, size_t bi_len,
                                     float* out_f32);

void validate_moe_group_triple(const ErallmCudaTensorView& g_tr, const ErallmCudaTensorView& g_su,
                               const ErallmCudaTensorView& g_sv, const ErallmCudaTensorView& u_tr,
                               const ErallmCudaTensorView& u_su, const ErallmCudaTensorView& u_sv,
                               const ErallmCudaTensorView& d_tr, const ErallmCudaTensorView& d_su,
                               const ErallmCudaTensorView& d_sv, uint32_t D, uint32_t moe_i,
                               uint32_t& out_eg);

// Strictly 0-GPU test hooks (never invoke CUDA runtime; used only by test_cpu_components.cpp).
ErallmCudaEngine* create_uninit_engine_for_0gpu_test(int32_t vocab_size, int32_t initial_pos);
int32_t get_engine_pos_for_0gpu_test(const ErallmCudaEngine* eng) noexcept;
void set_engine_corrupted_for_0gpu_test(ErallmCudaEngine* eng, bool corrupted) noexcept;
uint64_t
deferred_drains_for_0gpu_test() noexcept;  // deferred-teardown drain attempts so far (create + destroy)
size_t
deferred_pending_for_0gpu_test() noexcept;  // engines retained in the deferred-teardown queue
void retain_deferred_for_0gpu_test(
    ErallmCudaEngine* eng);  // queues an engine (0-GPU tests: uninitialized only)
uint64_t device_api_calls_for_0gpu_test() noexcept;  // `CudaDeviceApi` get / set calls so far

}  // namespace erallm

// =============================================================================
// Pure-CUDA Kernel Launchers (compiled by nvcc, ZERO PyTorch/ATen/pybind11)
// =============================================================================
#if defined(__CUDACC__) || defined(ERALLM_HAS_CUDA)

namespace trellis {

static constexpr uint32_t MAX_BATCH_PROJS = 4u;

struct BatchedDenseDesc {
  uint32_t n_projs;
  uint32_t blk_offsets[MAX_BATCH_PROJS + 1u];
  uint32_t n_cols[MAX_BATCH_PROJS];
  const uint32_t* trellis_p[MAX_BATCH_PROJS];
  const uint16_t* suh_p[MAX_BATCH_PROJS];
  const uint16_t* svh_p[MAX_BATCH_PROJS];
  float* y_out_p[MAX_BATCH_PROJS];
};

cudaError_t launch_trellis_dense_gemv(int rate_n, const float* x, const uint32_t* trellis_u32,
                                      const uint16_t* suh_f16, const uint16_t* svh_f16,
                                      float* workspace, uint32_t* counters, float* y_out,
                                      uint32_t K, uint32_t N, uint32_t split_k,
                                      cudaStream_t stream);

cudaError_t launch_trellis_gdn_out_fused_gemv(int rate_n, const float* y_raw, const float* z_in,
                                              const float* norm_w, const uint32_t* trellis_u32,
                                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                                              float* workspace, uint32_t* counters, float* y_out,
                                              uint32_t K, uint32_t N, uint32_t split_k, float eps,
                                              cudaStream_t stream);

cudaError_t launch_trellis_batched_dense_gemv(int rate_n, const float* x,
                                              const BatchedDenseDesc& desc, float* workspace,
                                              uint32_t* counters, uint32_t K, uint32_t split_k,
                                              cudaStream_t stream);

cudaError_t launch_trellis_ragged_moe(
    const float* x, const int32_t* topk_ids, const float* topk_weights, const int32_t* gate_rates,
    const int64_t* gate_trellis_p, const int64_t* gate_suh_p, const int64_t* gate_svh_p,
    const int32_t* up_rates, const int64_t* up_trellis_p, const int64_t* up_suh_p,
    const int64_t* up_svh_p, const int32_t* down_rates, const int64_t* down_trellis_p,
    const int64_t* down_suh_p, const int64_t* down_svh_p, float* partials_gu, uint32_t* counters_gu,
    float* down_x_prep, float* partials_dn, uint32_t* counters_dn, float* y_out, uint32_t D,
    uint32_t I, uint32_t num_experts, uint32_t topk, uint32_t split_k_gu, uint32_t split_k_dn,
    cudaStream_t stream);

cudaError_t launch_trellis_unpack_f16_tn(int rate_n, const uint32_t* trellis_u32,
                                         uint16_t* v_out_tn, uint32_t K, uint32_t N,
                                         cudaStream_t stream);

cudaError_t launch_trellis_h128_in_f16_rowscale(const float* x, const uint16_t* suh_f16,
                                                uint16_t* out_f16, float* row_scales, uint32_t T,
                                                uint32_t K, cudaStream_t stream);

cudaError_t launch_trellis_h128_out_f32_from_f16(const uint16_t* y_pre_f16, const uint16_t* svh_f16,
                                                 const float* row_scales, float* y_out, uint32_t T,
                                                 uint32_t N, cudaStream_t stream);

// wave6_moe_plan.cu; `plan_cnt`: scratch of ceil(T * topk / 256) * 256 u32 (arena `moe_plan_cnt_off`).
cudaError_t launch_moe_prefill_route_tile_plan(const int32_t* r_idx, const float* r_sc,
                                               uint32_t* d_num_tiles, int32_t* tile_e,
                                               uint32_t* tile_start, uint32_t* tile_len,
                                               int32_t* perm_tok, int32_t* perm_slot,
                                               float* perm_wt, uint32_t* plan_cnt, uint32_t T,
                                               uint32_t ne, uint32_t topk, cudaStream_t stream);

cudaError_t launch_trellis_moe_mma_prefill(
    const float* xm_f, const uint32_t* d_num_tiles, const int32_t* tile_e,
    const uint32_t* tile_start, const uint32_t* tile_len, const int32_t* perm_tok,
    const int32_t* perm_slot, const float* perm_wt, const int32_t* gate_rates,
    const int64_t* gate_trellis_p, const int64_t* gate_suh_p, const int64_t* gate_svh_p,
    const int32_t* up_rates, const int64_t* up_trellis_p, const int64_t* up_suh_p,
    const int64_t* up_svh_p, const int32_t* down_rates, const int64_t* down_trellis_p,
    const int64_t* down_suh_p, const int64_t* down_svh_p, uint16_t* a_gate_f16, uint16_t* a_up_f16,
    float* sc_gate, float* sc_up, float* y_gate_f32, float* y_up_f32, uint16_t* a_dn_f16,
    float* sc_dn, float* y_moe_slots, uint32_t max_tiles, uint32_t D, uint32_t I, uint32_t topk,
    cudaStream_t stream);

cudaError_t launch_trellis_dense_mma_prefill(int rate_n, const uint16_t* x_prep_f16,
                                             const float* row_scales, const uint32_t* trellis_u32,
                                             const uint16_t* svh_f16, float* y_out, uint32_t T,
                                             uint32_t K, uint32_t N, cudaStream_t stream);

// v1 MoE stage wrappers reused verbatim by the opt-in v2 path (no duplicated kernels).
cudaError_t launch_trellis_moe_prep_h128_in(const float* xm_f, const uint32_t* d_num_tiles,
                                            const int32_t* tile_e, const uint32_t* tile_start,
                                            const uint32_t* tile_len, const int32_t* perm_tok,
                                            const int64_t* gate_suh_p, const int64_t* up_suh_p,
                                            uint16_t* a_gate_f16, uint16_t* a_up_f16,
                                            float* sc_gate, float* sc_up, uint32_t max_tiles,
                                            uint32_t D, cudaStream_t stream);
cudaError_t launch_trellis_moe_swiglu_h128_in(const float* y_gate_f32, const float* y_up_f32,
                                              const uint32_t* d_num_tiles, const int32_t* tile_e,
                                              const uint32_t* tile_start, const uint32_t* tile_len,
                                              const int64_t* down_suh_p, uint16_t* a_dn_f16,
                                              float* sc_dn, uint32_t max_tiles, uint32_t I,
                                              cudaStream_t stream);

// Wave 2B STQ-MMA prefill v2 (trellis_mma_prefill_v2.cu). Engine init defaults both
// `ERALLM_CUDA_TRELLIS_PREFILL_V2` and `ERALLM_CUDA_TRELLIS_DENSE_FUSED_ALL_T` to Auto (SM80+);
// explicit opt-ins fail fast (`trellis_prefill_v2_mode`, `trellis_dense_fused_all_t`) while Auto
// uses the silent capability probes (`probe_trellis_prefill_v2_sm80`,
// `probe_trellis_dense_fused_sm80`) sharing the same per-device capability caches.
// `trellis_dense_v1_kernel_ptr()`: address of the v1 dense MMA kernel for image capability probing.
// `probe_trellis_prefill_v2_sm80(out_ok)` / `probe_trellis_dense_fused_sm80(out_ok)`: silent SM80+
// device + loaded kernel image probe (`*out_ok = false` on pre-SM80/sm_75 image with cudaSuccess;
// raw CUDA query errors propagate uncleared and uncached; null `out_ok` -> cudaErrorInvalidValue).
// `trellis_prefill_v2_mode(env_mode, out_mode)`: explicit mode 0 (v1) | 1 (v2 FP32-acc) | 2 (v2
// FP16-acc folded to FP32 per K=32); any other `env_mode` -> cudaErrorInvalidValue.
// `trellis_dense_fused_all_t(env_on, out_on)`: explicit 1 routes all T >= 2 dense prefill through
// the fused MMA kernel; 0 -> off with 0 CUDA calls. When opted in (1 | 2 / true), the device must
// have cc_major >= 8 and the loaded v2 / v1 image ptx + binary >= sm_80, else one stderr line +
// cudaErrorUnsupportedPtxVersion (`wave2ff::require_sm80_opt_in`, never v1 / cuBLAS).
// The v2 launchers forward mode 0 to v1 unchanged; mode 1 | 2 with a bad shape or a null / misaligned
// pointer, or any other mode, returns cudaErrorInvalidValue (`wave2ff::pv2_launch_route`).
const void* trellis_dense_v1_kernel_ptr();
cudaError_t probe_trellis_prefill_v2_sm80(bool* out_ok);
cudaError_t probe_trellis_dense_fused_sm80(bool* out_ok);
cudaError_t trellis_prefill_v2_mode(int env_mode, int* out_mode);
cudaError_t trellis_dense_fused_all_t(bool env_on, bool* out_on);

cudaError_t launch_trellis_moe_mma_prefill_v2(
    int mode, const float* xm_f, const uint32_t* d_num_tiles, const int32_t* tile_e,
    const uint32_t* tile_start, const uint32_t* tile_len, const int32_t* perm_tok,
    const int32_t* perm_slot, const float* perm_wt, const int32_t* gate_rates,
    const int64_t* gate_trellis_p, const int64_t* gate_suh_p, const int64_t* gate_svh_p,
    const int32_t* up_rates, const int64_t* up_trellis_p, const int64_t* up_suh_p,
    const int64_t* up_svh_p, const int32_t* down_rates, const int64_t* down_trellis_p,
    const int64_t* down_suh_p, const int64_t* down_svh_p, uint16_t* a_gate_f16, uint16_t* a_up_f16,
    float* sc_gate, float* sc_up, float* y_gate_f32, float* y_up_f32, uint16_t* a_dn_f16,
    float* sc_dn, float* y_moe_slots, uint32_t max_tiles, uint32_t D, uint32_t I, uint32_t topk,
    cudaStream_t stream);

cudaError_t launch_trellis_dense_mma_prefill_v2(int mode, int rate_n, const uint16_t* x_prep_f16,
                                                const float* row_scales,
                                                const uint32_t* trellis_u32,
                                                const uint16_t* svh_f16, float* y_out, uint32_t T,
                                                uint32_t K, uint32_t N, cudaStream_t stream);

cudaError_t launch_trellis_dense_smallm(int rate_n, const float* x_m, const uint32_t* trellis_u32,
                                        const uint16_t* suh_f16, const uint16_t* svh_f16,
                                        float* y_out_m, uint32_t M, uint32_t K, uint32_t N,
                                        cudaStream_t stream);

cudaError_t launch_trellis_batched_dense_smallm(int rate_n, const float* x_m,
                                                const BatchedDenseDesc& desc, uint32_t M,
                                                uint32_t K, cudaStream_t stream);

cudaError_t launch_trellis_moe_smallm(
    const float* xm_f, const int32_t* topk_ids_m, const float* topk_wts_m,
    const int32_t* gate_rates, const int64_t* gate_tr_p, const int64_t* gate_suh_p,
    const int64_t* gate_svh_p, const int32_t* up_rates, const int64_t* up_tr_p,
    const int64_t* up_suh_p, const int64_t* up_svh_p, const int32_t* down_rates,
    const int64_t* down_tr_p, const int64_t* down_suh_p, const int64_t* down_svh_p,
    uint32_t* d_u_count, int32_t* u_eids, uint32_t* u_tok_mask, float* u_tok_wt,
    int32_t* u_tok_slot, float* y_gate_u, float* y_up_u, float* down_x_u, float* y_dn_slots,
    float* moe_out_m, uint32_t M, uint32_t D, uint32_t I, uint32_t ne, uint32_t topk_total,
    uint32_t m_stride, uint32_t max_u, cudaStream_t stream);

// v1 small-M MoE stage launchers (dedup -> [gate/up] -> SwiGLU -> [down] -> slot reduce), shared
// verbatim by `launch_trellis_moe_smallm` and the opt-in v2 path in `trellis_smallm_mma_v2.cu`.
cudaError_t launch_trellis_moe_smallm_dedup(const int32_t* topk_ids_m, const float* topk_wts_m,
                                            uint32_t* d_u_count, int32_t* u_eids,
                                            uint32_t* u_tok_mask, float* u_tok_wt,
                                            int32_t* u_tok_slot, uint32_t M, uint32_t ne,
                                            uint32_t topk_total, uint32_t m_stride, uint32_t max_u,
                                            cudaStream_t stream);
cudaError_t launch_trellis_moe_smallm_swiglu(const uint32_t* d_u_count, const uint32_t* u_tok_mask,
                                             const float* y_gate_u, const float* y_up_u,
                                             float* down_x_u, uint32_t I, uint32_t m_stride,
                                             uint32_t max_u, cudaStream_t stream);
cudaError_t launch_trellis_moe_smallm_reduce(const float* y_dn_slots, float* moe_out_m, uint32_t M,
                                             uint32_t topk_total, uint32_t D, cudaStream_t stream);

}  // namespace trellis

namespace q4dec {

cudaError_t launch_hc_rms_norm(const float* h, const float* w_norm, uint16_t* normed_bf16,
                               uint32_t D, uint32_t hc, float eps, cudaStream_t stream);

cudaError_t launch_hc_forward_a8(const float* h, const float* w_norm, const uint32_t* w_dn_u32,
                                 const uint16_t* sc_dn_bf16, const uint16_t* bi_dn_bf16,
                                 const uint32_t* w_up_u32, const uint16_t* sc_up_bf16,
                                 const uint16_t* bi_up_bf16, const uint16_t* w_inj_bf16,
                                 uint16_t* normed_bf16, uint16_t* mix_bf16, uint16_t* inj_bf16,
                                 float* xa_f32, uint16_t* xa_bf16, uint32_t D, uint32_t R_dn,
                                 uint32_t hc, float eps, cudaStream_t stream);

cudaError_t launch_hc_down_up_a8(const uint32_t* w_dn_u32, const uint16_t* sc_dn_bf16,
                                 const uint16_t* bi_dn_bf16, const uint32_t* w_up_u32,
                                 const uint16_t* sc_up_bf16, const uint16_t* bi_up_bf16,
                                 const uint16_t* w_inj_bf16, const uint16_t* normed_bf16,
                                 uint16_t* mix_bf16, uint16_t* inj_bf16, float* xa_f32,
                                 uint16_t* xa_bf16, uint32_t D, uint32_t R_dn, uint32_t hc,
                                 cudaStream_t stream);

cudaError_t launch_hc_write_and_rms_norm(const float* h_in, const float* branch,
                                         const uint16_t* inj_bf16, const float* w_norm_next,
                                         float* h_out, uint16_t* normed_next_bf16, uint32_t D,
                                         uint32_t hc, float eps, cudaStream_t stream);

cudaError_t launch_embed_repeat_hc_and_rms_norm(const uint16_t* emb_bf16, const float* w_norm_l0,
                                                float* h_out, uint16_t* normed_l0_bf16, uint32_t D,
                                                uint32_t hc, float eps, cudaStream_t stream);

cudaError_t launch_hc_write(const float* h_in, const float* branch, const uint16_t* inj_bf16,
                            float* h_out, uint32_t D, uint32_t hc, cudaStream_t stream);

cudaError_t launch_dequant_affine8_bf16(const uint32_t* w_u32, const uint16_t* sc_bf16,
                                        const uint16_t* bi_bf16, uint16_t* out_bf16, uint32_t R,
                                        uint32_t K, cudaStream_t stream);

cudaError_t launch_bf16_gemv_pair(const uint16_t* x_bf16, const uint16_t* w1_bf16,
                                  const uint16_t* w2_bf16, float* y1_f32, float* y2_f32,
                                  uint32_t N1, uint32_t N2, uint32_t K, bool round_y1_bf16,
                                  bool round_y2_bf16, cudaStream_t stream);
cudaError_t launch_bf16_gemv_pair_m(const uint16_t* x_bf16_m, const uint16_t* w1_bf16,
                                    const uint16_t* w2_bf16, float* y1_m, float* y2_m, uint32_t M,
                                    uint32_t N1, uint32_t N2, uint32_t K, bool round_y1_bf16,
                                    bool round_y2_bf16, cudaStream_t stream);

cudaError_t launch_router_gemv_topk_shared(const uint16_t* x_bf16, const uint16_t* w_rtr_bf16,
                                           const uint16_t* w_sg_bf16, float* rtr_logits_buf,
                                           float* sh_logit_buf, int32_t* topk_ids,
                                           float* topk_weights, uint32_t K, uint32_t ne,
                                           uint32_t topk, bool norm_topk_prob, cudaStream_t stream);
cudaError_t launch_router_gemv_topk_shared_m(const uint16_t* x_bf16_m, const uint16_t* w_rtr_bf16,
                                             const uint16_t* w_sg_bf16, float* rtr_logits_m,
                                             float* sh_logit_m, int32_t* topk_ids_m,
                                             float* topk_wts_m, uint32_t M, uint32_t K, uint32_t ne,
                                             uint32_t topk, bool norm_topk_prob,
                                             cudaStream_t stream);
// Hard router softmax + top-K + shared slot on precomputed logits (`k_router_topk_plus_shared` only).
cudaError_t launch_router_topk_plus_shared_m(const float* rtr_logits_m, const float* sh_logit_m,
                                             int32_t* topk_ids_m, float* topk_wts_m, uint32_t M,
                                             uint32_t ne, uint32_t topk, bool norm_topk_prob,
                                             cudaStream_t stream);
// Opt-in probit router (`probit_router_kernels.cu`): `topk = K + 1`, ids / wts `[M, topk + 1]`, slot `topk - 1`
// may hold the `-1` sentinel, slot `topk` = shared expert `ne`. `sigma_l == 0` = hard top-K + sentinel.
// `flags` = subset of `probit::FLAG_{CHEAP,TAPER}`, `taper_lo` in `[0, tau)` when tapered (else 0), `stats` nullable.
cudaError_t launch_router_topk_plus_shared_probit_m(const float* rtr_logits_m,
                                                    const float* sh_logit_m, int32_t* topk_ids_m,
                                                    float* topk_wts_m, uint32_t M, uint32_t ne,
                                                    uint32_t topk, float sigma_l, float tau,
                                                    uint32_t flags, float taper_lo,
                                                    unsigned long long* stats, cudaStream_t stream);
cudaError_t launch_router_gemv_topk_shared_probit_m(
    const uint16_t* x_bf16_m, const uint16_t* w_rtr_bf16, const uint16_t* w_sg_bf16,
    float* rtr_logits_m, float* sh_logit_m, int32_t* topk_ids_m, float* topk_wts_m, uint32_t M,
    uint32_t K, uint32_t ne, uint32_t topk, float sigma_l, float tau, uint32_t flags,
    float taper_lo, unsigned long long* stats, cudaStream_t stream);

cudaError_t launch_gdn_decode_step(const float* qkv_in, const float* z_in, const float* a_in,
                                   const float* b_in, float* conv_state, const float* conv_w,
                                   const float* a_log, const float* dt_bias, const float* norm_w,
                                   float* gdn_state, float* conv_out, float* y_raw, float* out_in,
                                   uint32_t conv_dim, uint32_t klen, uint32_t nk, uint32_t nv,
                                   uint32_t dk, uint32_t dv, float eps, cudaStream_t stream);

cudaError_t launch_gdn_conv_ab_and_recur_step(const float* qkv_in, const uint16_t* xa_bf16,
                                              const uint16_t* w_a_bf16, const uint16_t* w_b_bf16,
                                              float* a_buf, float* b_buf, float* conv_state,
                                              const float* conv_w, const float* a_log,
                                              const float* dt_bias, float* gdn_state,
                                              float* conv_out, float* y_raw, uint32_t conv_dim,
                                              uint32_t klen, uint32_t D, uint32_t nk, uint32_t nv,
                                              uint32_t dk, uint32_t dv, cudaStream_t stream);

cudaError_t launch_ple_conv_step(const float* gated, const float* normed, float* ple_state,
                                 const float* conv_w, float* out, uint32_t H, uint32_t klen,
                                 uint32_t dil, cudaStream_t stream);

cudaError_t launch_qsa_decode_step(
    const float* q_proj_out, const float* k_proj_out, const float* v_proj_out,
    const float* idx_qk_out, const float* q_norm_w, const float* k_norm_w,
    const float* idx_q_norm_w, const float* idx_k_norm_w, const float* cos_table,
    const float* sin_table, const int32_t* pos_buf, float* q_rot_out, float* gate_out,
    uint16_t* k_cache_bf16, uint16_t* v_cache_bf16, float* idx_q_rot_out, float* idx_k_raw_cache,
    float* idx_k_pool_cache, float* pool_scores, int32_t* sel_cells, int32_t* sel_len_buf,
    float* part_out, float* part_m, float* part_l, float* o_flat, uint32_t nq, uint32_t nkv,
    uint32_t hd, uint32_t rot_dim, uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool,
    uint32_t budget, uint32_t max_seq, uint32_t max_pools, uint32_t split_s, float eps, bool qsa_v2,
    cudaStream_t stream);

cudaError_t launch_hc_rms_norm_bf16_2d(const uint16_t* h_bf16, const float* w_norm,
                                       uint16_t* normed_bf16, uint32_t T, uint32_t D, uint32_t hc,
                                       float eps, cudaStream_t stream);

cudaError_t launch_hc_mix_mean_bf16_2d(const uint16_t* up_bf16, const uint16_t* normed_bf16,
                                       uint16_t* mixed_bf16, float* mixed_f32, uint32_t T,
                                       uint32_t D, uint32_t hc, cudaStream_t stream);

cudaError_t launch_hc_write_bf16_2d(uint16_t* h_bf16, const float* branch_f32,
                                    const uint16_t* inj_bf16, uint32_t T, uint32_t D, uint32_t hc,
                                    cudaStream_t stream);

}  // namespace q4dec

namespace ple_a8 {
// PLE key / value projection pair (x [M, K] BF16 -> y1 [M, N1], y2 [M, N2] FP32) on affine-8 or BF16 views: the
// same bits per row as `q4dec::launch_bf16_gemv_pair_m` on the load-time BF16 copy of each affine-8 matrix.
// Self-validating (`gemv_pair_args_ok`): cudaErrorInvalidValue before any CUDA call.
cudaError_t launch_affine8_gemv_pair_m(const uint16_t* x_bf16_m, const Affine8View& w1,
                                       const Affine8View& w2, float* y1_m, float* y2_m, uint32_t M,
                                       uint32_t N1, uint32_t N2, uint32_t K, bool round_y1_bf16,
                                       bool round_y2_bf16, cudaStream_t stream);
// Prefill: affine-8 view [R, K] -> BF16 out [R, K] (8-byte aligned), the same weight bits as the GEMV; any
// R * K / 4 whose output bytes fit PTRDIFF_MAX (64-bit grid-stride). cudaErrorInvalidValue before any CUDA call
// for a BF16 / invalid view or a larger output.
cudaError_t launch_affine8_dequant_bf16(const Affine8View& w, uint16_t* out_bf16, uint32_t R,
                                        uint32_t K, cudaStream_t stream);
}  // namespace ple_a8

namespace q4pre {

cudaError_t launch_argmax_f32(const float* logits, float* tmp_vals_256, uint32_t* tmp_idxs_256,
                              int64_t* out_idx, uint32_t n, cudaStream_t stream);

cudaError_t launch_repeat_hc_bf16(const uint16_t* emb_bf16, uint16_t* h_bf16, uint32_t T,
                                  uint32_t D, uint32_t hc, cudaStream_t stream);

cudaError_t launch_scale_bf16(const uint16_t* in_bf16, uint16_t* out_bf16, uint32_t n, float scale,
                              cudaStream_t stream);

cudaError_t launch_bf16_to_f32(const uint16_t* in_bf16, float* out_f32, uint32_t n,
                               cudaStream_t stream);

cudaError_t launch_f32_to_bf16(const float* in_f32, uint16_t* out_bf16, uint32_t n,
                               cudaStream_t stream);

cudaError_t launch_add_inplace_f32(float* dst, const float* src, uint32_t n, cudaStream_t stream);

cudaError_t launch_div_silu_bf16_inplace(uint16_t* x_bf16, uint32_t n, float hc_f,
                                         cudaStream_t stream);

cudaError_t launch_div_2sigmoid_bf16_inplace(uint16_t* x_bf16, uint32_t n, float hc_f,
                                             cudaStream_t stream);

cudaError_t launch_ple_gate_norm_decode(const float* h_f32, const float* keys_raw_f32,
                                        const float* vals_f32, const float* norm_key,
                                        const float* norm_query, const float* norm_conv,
                                        float* gated_out, float* normed_out, uint32_t D,
                                        uint32_t hc, float eps, cudaStream_t stream);

cudaError_t launch_ple_gate_norm_prefill(const uint16_t* h_bf16, const uint16_t* keys_raw_bf16,
                                         const uint16_t* vals_bf16, const float* norm_key,
                                         const float* norm_query, const float* norm_conv,
                                         float* gated_out, float* normed_out, uint32_t T,
                                         uint32_t D, uint32_t hc, float eps, cudaStream_t stream);

cudaError_t launch_ple_dilated_conv_prefill(uint16_t* h_bf16, const float* gated,
                                            const float* normed, float* ple_state,
                                            const float* conv_w, uint32_t T, uint32_t H,
                                            uint32_t klen, uint32_t dil, cudaStream_t stream);

cudaError_t launch_update_conv_state_from_2d(float* state, const float* seq, uint32_t T, uint32_t C,
                                             uint32_t hist, cudaStream_t stream);

// Wave 6D: conv1d + SiLU + Q / K norm + conv-state update + gate / beta (fused conv + norm for klen 4, dk <= 128).
cudaError_t launch_gdn_conv_prep(const float* mixed_qkv, float* conv_state, const float* conv_w,
                                 float* conv_out, const uint16_t* a_bf16, const uint16_t* b_bf16,
                                 const float* a_log, const float* dt_bias, float* g_out,
                                 float* beta_out, uint32_t T, uint32_t conv_dim, uint32_t klen,
                                 uint32_t nk, uint32_t nv, uint32_t dk, uint32_t dv,
                                 cudaStream_t stream);

cudaError_t launch_gdn_prefill_stateful_fp32(const float* Q, const float* K, const float* V,
                                             const float* G, const float* B, float* state, float* Y,
                                             uint32_t T, uint32_t HK, uint32_t HV, uint32_t DK,
                                             uint32_t DV, uint32_t q_stride_t, uint32_t k_stride_t,
                                             uint32_t v_stride_t, cudaStream_t stream);

// Chunk-64 WY GDN prefill scratch (sub-slabs of PrefillArenaLayout; zero per-prefill cudaMalloc).
struct GdnChunkScratch {
  double* gcum = nullptr;   // [HV, Tpad] FP64 per-chunk inclusive log-decay cumsum
  float* uv = nullptr;      // [HV, Tpad, DV] FP32 U, overwritten in place by V_new
  uint16_t* w_h = nullptr;  // [2, HV, Tpad, DK] FP16 hi + lo planes of W (Ozaki-2)
  uint16_t* sc_h =
      nullptr;             // [2, HV, n_chunks, DV, DK] FP16 hi + lo chunk-start states (transposed)
  float* norms = nullptr;  // [HV, n_chunks, 4] Stage-1 L2/Frobenius norms {q2, k2, w2, kd_frob}
  uint8_t* flag = nullptr;  // [HV, n_chunks] chunk needs exact FP32 recurrence (Stage 1 guard)
  uint8_t* done = nullptr;  // [HV, DV / 32, n_chunks] tile already written by Stage-2 FP32 fallback
  uint32_t cap_t = 0u;
};

// `opted_in`: the engine's ERALLM_CUDA_GDN_CHUNK_PF (`kernel_env.gdn_chunk_pf`; withdrawn, so always false). SM80+ gate:
// off -> success, *out_ready false, 0 CUDA calls; on -> query errors pass through, else 222 + one stderr line.
cudaError_t gdn_chunk_runtime_ready(bool opted_in, bool* out_ready);

cudaError_t launch_gdn_prefill_dispatch(bool chunk_opted_in, const float* Q, const float* K,
                                        const float* V, const float* G, const float* B,
                                        float* state, float* Y, const GdnChunkScratch& scratch,
                                        uint32_t T, uint32_t HK, uint32_t HV, uint32_t DK,
                                        uint32_t DV, uint32_t q_stride_t, uint32_t k_stride_t,
                                        uint32_t v_stride_t, cudaStream_t stream);

cudaError_t launch_rms_gated_sigmoid_2d(const float* y_raw, const float* z_in, const float* norm_w,
                                        float* out, uint32_t T, uint32_t nv, uint32_t dv, float eps,
                                        cudaStream_t stream);

cudaError_t launch_qsa_prefill_rope_kv_write(
    const float* q_proj_out, const float* k_proj_out, const float* v_proj_out,
    const float* idx_qk_out, const float* q_norm_w, const float* k_norm_w,
    const float* idx_k_norm_w, const float* cos_table, const float* sin_table, uint16_t* q_rot_bf16,
    uint16_t* k_cache_bf16, uint16_t* v_cache_bf16, float* idx_k_raw_cache, float* idx_k_pool_cache,
    uint32_t T, uint32_t pos0, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rot_dim,
    uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool, float eps, cudaStream_t stream);

cudaError_t launch_qsa_prefill_idx_q_rope(const float* idx_qk_out, const float* idx_q_norm_w,
                                          const float* cos_table, const float* sin_table,
                                          float* idx_q_rot_out, uint32_t T, uint32_t pos0,
                                          uint32_t idx_nh, uint32_t idx_hd, uint32_t rot_dim,
                                          float eps, cudaStream_t stream);

cudaError_t launch_qsa_prefill_select_pools(const float* idx_q_rot, const float* idx_k_pool,
                                            int32_t* sel_pools, uint32_t T, uint32_t pos0,
                                            uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool,
                                            uint32_t budget, bool qsa_v2, float* v2_scores,
                                            size_t v2_scores_cap, cudaStream_t stream);

cudaError_t launch_qsa_prefill_sdpa_bf16(
    const uint16_t* q_rot_bf16, const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
    const float* qp_gate, const int32_t* sel_pools, float* o_flat, uint32_t T, uint32_t pos0,
    uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t kpool, uint32_t budget, bool qsa_v2,
    bool qsa_mma_off,  // engine's QSA_MMA=0
    uint32_t* union_scratch, size_t union_cap,
    cudaStream_t stream);  // v2 sparse-suffix union scratch (u32)

cudaError_t
launch_qsa_prefill_sdpa_bf16_mma_hd256(  // dense causal rows, GQA-shared KV (prefill_qsa_mma.cu)
    const uint16_t* q_rot_bf16, const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
    const float* qp_gate, float* o_flat, uint32_t T, uint32_t pos0, uint32_t nq, uint32_t nkv,
    cudaStream_t stream);
const void* qsa_prefill_dense_mma_kernel();  // dense GQA MMA instantiation, for capability probes

cudaError_t launch_moe_prefill_router_topk(const uint16_t* r_logits_bf16,
                                           const uint16_t* sh_logits_bf16, int32_t* r_idx_out,
                                           float* r_sc_out, float* sh_g_out, uint32_t T,
                                           uint32_t ne, uint32_t topk, bool norm_topk_prob,
                                           cudaStream_t stream);

cudaError_t launch_swiglu_bf16_round_f32(const float* gate, const float* up, float* out, uint32_t n,
                                         cudaStream_t stream);

cudaError_t launch_moe_prefill_sum_shared(const float* y_moe_slots, const float* sh_g,
                                          const float* sd, float* bm_out, uint32_t T, uint32_t topk,
                                          uint32_t D, cudaStream_t stream);

// Opt-in probit routing (`probit_router_kernels.cu`): prefill router with `topk = K + 1` rows (dead slot = id `-1`,
// weight 0) and the combine that skips dead slots (`r_idx < 0 || r_idx >= ne`) instead of reading stale rows.
cudaError_t launch_moe_prefill_router_topk_probit(
    const uint16_t* r_logits_bf16, const uint16_t* sh_logits_bf16, int32_t* r_idx_out,
    float* r_sc_out, float* sh_g_out, uint32_t T, uint32_t ne, uint32_t topk, float sigma_l,
    float tau, uint32_t flags, float taper_lo, unsigned long long* stats, cudaStream_t stream);
cudaError_t launch_moe_prefill_sum_shared_masked(const float* y_moe_slots, const int32_t* r_idx,
                                                 const float* sh_g, const float* sd, float* bm_out,
                                                 uint32_t T, uint32_t topk, uint32_t D, uint32_t ne,
                                                 cudaStream_t stream);

}  // namespace q4pre

namespace q4spec {

cudaError_t launch_embed_repeat_hc_and_rms_norm_m(const uint16_t* emb_bf16_m, const float* w_norm,
                                                  float* h_m, uint16_t* normed_m, uint32_t M,
                                                  uint32_t D, uint32_t hc, float eps,
                                                  cudaStream_t stream);

cudaError_t launch_hc_rms_norm_m(const float* h_m, const float* w_norm, uint16_t* normed_m,
                                 uint32_t M, uint32_t D, uint32_t hc, float eps,
                                 cudaStream_t stream);

cudaError_t launch_hc_down_inj_a8_m(const uint16_t* normed_m, const uint32_t* dn_w,
                                    const uint16_t* dn_sc, const uint16_t* dn_bi,
                                    const uint16_t* w_inj, uint16_t* mix_m, uint16_t* inj_m,
                                    uint32_t M, uint32_t H, uint32_t hc_lr, uint32_t hc,
                                    cudaStream_t stream);

cudaError_t launch_hc_up_mix_a8_m(const uint16_t* normed_m, const uint16_t* mix_m,
                                  const uint32_t* up_w, const uint16_t* up_sc,
                                  const uint16_t* up_bi, float* xa_f32_m, uint16_t* xa_bf16_m,
                                  uint32_t M, uint32_t D, uint32_t hc, uint32_t hc_lr,
                                  cudaStream_t stream);

cudaError_t launch_hc_write_and_rms_norm_m(float* h_m, const float* branch_out_m,
                                           const uint16_t* inj_m, const float* next_w_norm,
                                           uint16_t* next_normed_m, uint32_t M, uint32_t D,
                                           uint32_t hc, float eps, cudaStream_t stream);

cudaError_t launch_gdn_dc_verify_all(
    const int32_t* ctl, const float* qkv_in_m, const float* z_in_m, const uint16_t* xa_bf16_m,
    const uint16_t* w_a_bf16, const uint16_t* w_b_bf16, float* a_buf_m, float* b_buf_m,
    float* conv_state, float* qkv_dc_0, float* qkv_dc_1, const float* conv_w, const float* a_log,
    const float* dt_bias, const float* norm_w, float* gdn_state, float* dc_k_0, float* dc_delta_0,
    float* dc_g_0, float* dc_k_1, float* dc_delta_1, float* dc_g_1, float* conv_out_m,
    float* y_raw_m, float* out_in_m, uint32_t M, uint32_t conv_dim, uint32_t klen, uint32_t D,
    uint32_t nk, uint32_t nv, uint32_t dk, uint32_t dv, float eps, cudaStream_t stream);

cudaError_t launch_gdn_dc_flush_layer(const float* qkv_dc, float* conv_state, const float* dc_k,
                                      const float* dc_delta, const float* dc_g, float* gdn_state,
                                      uint32_t prev_a, uint32_t conv_dim, uint32_t klen,
                                      uint32_t nk, uint32_t nv, uint32_t dk, uint32_t dv,
                                      cudaStream_t stream);

cudaError_t launch_ple_dc_verify_m(const int32_t* ctl, const uint16_t* ple_in_m,
                                   uint16_t* ple_scaled_m, const ple_a8::Affine8View& key_proj,
                                   const ple_a8::Affine8View& val_proj, const float* norm_key_w,
                                   const float* norm_query_w, const float* norm_conv_w,
                                   const float* conv_w, float* h_m, float* keys_raw_m,
                                   float* vals_m, float* gated_m, float* normed_m, float* ple_state,
                                   float* ple_dc_0, float* ple_dc_1, float* out_m, uint32_t M,
                                   uint32_t D, uint32_t hc, uint32_t ple_dim, uint32_t klen,
                                   uint32_t dil, float scale, float eps, cudaStream_t stream);

cudaError_t launch_ple_dc_flush(const float* ple_dc, float* ple_state, uint32_t prev_a, uint32_t H,
                                uint32_t hist, cudaStream_t stream);

cudaError_t launch_qsa_verify_m(const float* q_proj_m, const float* k_proj_m, const float* v_proj_m,
                                const float* idx_qk_m, const float* q_norm_w, const float* k_norm_w,
                                const float* idx_q_norm_w, const float* idx_k_norm_w,
                                const float* cos_table, const float* sin_table, const int32_t* ctl,
                                uint32_t kv_base_arg, uint32_t rope_base_arg, float* q_rot_m,
                                float* gate_m, uint16_t* k_cache_bf16, uint16_t* v_cache_bf16,
                                float* idx_q_rot_m, float* idx_k_raw_cache, float* idx_k_pool_cache,
                                float* pool_scores_m, int32_t* sel_cells_m, int32_t* sel_len_m,
                                float* o_flat_m, uint32_t M, uint32_t nq, uint32_t nkv, uint32_t hd,
                                uint32_t rot_dim, uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool,
                                uint32_t budget, uint32_t max_seq, uint32_t max_pools, float eps,
                                bool qsa_v2, cudaStream_t stream);

cudaError_t launch_argmax_prob_m(const float* logits_m, float* part_vals, uint32_t* part_idxs,
                                 float* part_lse, uint32_t* out_toks, float* out_probs, uint32_t M,
                                 uint32_t vocab, cudaStream_t stream);

cudaError_t launch_mtp_input_fuse(const uint16_t* emb_bf16_m, const float* w_emb,
                                  const float* h_f32_m, const uint16_t* h_bf16_m,
                                  const float* w_hid, const uint32_t* fce_w, const uint16_t* fce_sc,
                                  const uint16_t* fce_bi, const uint16_t* fce_bf16, bool fce_is_a8,
                                  const uint32_t* fch_w, const uint16_t* fch_sc,
                                  const uint16_t* fch_bi, const uint16_t* fch_bf16, bool fch_is_a8,
                                  float* en_buf, float* hs_buf, float* pe_buf, float* ph_buf,
                                  float* h_out, uint32_t M, uint32_t D, uint32_t hc, float eps,
                                  cudaStream_t stream);

}  // namespace q4spec

// Wave 4 QSA v2 (`qsa_v2_kernels.cu`): unbounded radix selectors (always used when pools > 4096) and
// `ERALLM_CUDA_QSA_V2` (default Auto = ON on eligible SM80+ when QSA_MMA != 0, `=0` off, `=1` strict)
// union-MMA sparse prefill + GQA-8 shared-KV decode / verify (hd == 256).
namespace q4qsa2 {
cudaError_t launch_qsa_select_cells_unbounded(const float* pool_scores, const int32_t* pos_buf,
                                              int32_t* sel_cells, int32_t* sel_len_buf,
                                              uint32_t kpool, uint32_t budget, cudaStream_t stream);
cudaError_t launch_qsa_verify_select_cells_m_unbounded(const float* pool_scores_m,
                                                       const int32_t* ctl, uint32_t kv_base_arg,
                                                       int32_t* sel_cells_m, int32_t* sel_len_m,
                                                       uint32_t M, uint32_t max_pools,
                                                       uint32_t kpool, uint32_t budget,
                                                       cudaStream_t stream);
cudaError_t launch_qsa_prefill_select_pools_v2(const float* idx_q_rot, const float* idx_k_pool,
                                               int32_t* sel_pools, float* scores, size_t scores_cap,
                                               uint32_t T, uint32_t pos0, uint32_t idx_nh,
                                               uint32_t idx_hd, uint32_t kpool, uint32_t budget,
                                               cudaStream_t stream);
// BF16 MMA prefill capability of the current device (dense + union kernel images): cudaSuccess with the
// completed (per-device cached) verdict and a non-null reason when unsupported, or the raw failing CUDA
// query error (never cached). `require` (fail-fast V2 paths) passes query errors through and maps a
// completed "unsupported" to cudaErrorUnsupportedPtxVersion with one stderr line naming `caller`.
cudaError_t probe_qsa_bf16_mma(bool* out_supported, const char** out_reason);
cudaError_t require_qsa_bf16_mma(const char* caller);
cudaError_t launch_qsa_prefill_sdpa_bf16_v2(const uint16_t* q_rot_bf16,
                                            const uint16_t* k_cache_bf16,
                                            const uint16_t* v_cache_bf16, const float* qp_gate,
                                            const int32_t* sel_pools, float* o_flat,
                                            uint32_t* union_scratch, size_t union_cap, uint32_t T,
                                            uint32_t pos0, uint32_t nq, uint32_t nkv,
                                            uint32_t kpool, uint32_t budget, cudaStream_t stream);
cudaError_t launch_qsa_decode_attn_v2(const float* q_rot, const float* gate,
                                      const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                                      const int32_t* pos_buf, const int32_t* sel_cells,
                                      const int32_t* sel_len_buf, float* part_out, float* part_m,
                                      float* part_l, float* o_flat, uint32_t nq, uint32_t nkv,
                                      uint32_t budget, uint32_t split_s, cudaStream_t stream);
cudaError_t launch_qsa_verify_gqa_sdpa_m_hd256(
    const float* q_rot_m, const float* gate_m, const uint16_t* k_cache_bf16,
    const uint16_t* v_cache_bf16, const int32_t* ctl, uint32_t kv_base_arg,
    const int32_t* sel_cells_m, const int32_t* sel_len_m, float* o_flat_m, uint32_t M, uint32_t nq,
    uint32_t nkv, uint32_t kpool, uint32_t budget, cudaStream_t stream);
}  // namespace q4qsa2

#endif
