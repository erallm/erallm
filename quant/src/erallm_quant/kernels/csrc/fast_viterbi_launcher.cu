
// clang-format off
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
// clang-format on

template <int L, int F, int LM>
static void fv_launch_t(const torch::Tensor& Y, const torch::Tensor& lutf,
                        const torch::Tensor& lut16, float rh, float rl, torch::Tensor& bp,
                        torch::Tensor& out, int p, int tb, int grid) {
  typedef FvCfg<L, F> C;
  const size_t smem = sizeof(float) * fv_smem_floats<C>();
  auto kern = fv_kernel<L, F, LM>;
  C10_CUDA_CHECK(
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  TORCH_CHECK((int64_t)bp.numel() >= (int64_t)grid * 256 * C::NT * (C::WBITS / 8),
              "fast_viterbi: back-pointer scratch too small");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  kern<<<grid, C::NT, smem, stream>>>(Y.data_ptr<float>(), (int)Y.size(0), lutf.data_ptr<float>(),
                                      reinterpret_cast<const fv_u16*>(lut16.data_ptr<int16_t>()),
                                      rh, rl, bp.data_ptr(), out.data_ptr<int>(), p, tb);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fv_launch(torch::Tensor Y, torch::Tensor lutf, torch::Tensor lut16, double rh, double rl,
               torch::Tensor bp, torch::Tensor out, int64_t L, int64_t F, int64_t lm, int64_t p,
               int64_t tb, int64_t grid) {
  TORCH_CHECK(Y.is_cuda() && Y.scalar_type() == at::kFloat && Y.is_contiguous() && Y.dim() == 2 &&
                  Y.size(1) == 256,
              "fast_viterbi: Y must be contiguous CUDA float32 [B, 256]");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kInt && out.is_contiguous() &&
                  out.sizes() == Y.sizes(),
              "fast_viterbi: out must be contiguous CUDA int32 [B, 256]");
  TORCH_CHECK(lutf.is_cuda() && lutf.scalar_type() == at::kFloat && lutf.is_contiguous() &&
                  lutf.numel() == (int64_t(1) << L),
              "fast_viterbi: lut_f32 must be contiguous CUDA float32 [2^L]");
  TORCH_CHECK(lut16.is_cuda() && lut16.scalar_type() == at::kShort && lut16.is_contiguous() &&
                  lut16.numel() == (int64_t(1) << L),
              "fast_viterbi: lut16 must be contiguous CUDA int16 [2^L]");
  TORCH_CHECK(bp.is_cuda() && bp.scalar_type() == at::kByte && bp.is_contiguous(),
              "fast_viterbi: bp must be CUDA uint8");
  TORCH_CHECK(Y.device() == out.device() && Y.device() == lutf.device() &&
                  Y.device() == lut16.device() && Y.device() == bp.device(),
              "fast_viterbi: all tensors must be on one device");
  TORCH_CHECK(p >= 1 && p <= 128 && (tb == 0 || tb == 1),
              "fast_viterbi: pin_pass in 1..128, tb in {0, 1}");
  const int64_t B = Y.size(0);
  if (B == 0) return;
  TORCH_CHECK(grid >= 1 && grid <= B && grid <= 65535, "fast_viterbi: grid in 1..min(B, 65535)");
  const at::cuda::CUDAGuard guard(Y.device());
#define FV_DISPATCH(Lc, Fc, LMc)                                                             \
  if (L == Lc && F == Fc && lm == LMc) {                                                     \
    fv_launch_t<Lc, Fc, LMc>(Y, lutf, lut16, (float)rh, (float)rl, bp, out, (int)p, (int)tb, \
                             (int)grid);                                                     \
    return;                                                                                  \
  }
  FV_FOR_EACH_CONFIG(FV_DISPATCH)
#undef FV_DISPATCH
  TORCH_CHECK(false, "fast_viterbi: (L, F, lut_mode) = (", L, ", ", F, ", ", lm,
              ") not compiled into this extension");
}
