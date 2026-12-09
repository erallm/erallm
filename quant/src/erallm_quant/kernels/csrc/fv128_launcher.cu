
// clang-format off
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
// clang-format on

template <int F>
static void fv128_launch_t(const torch::Tensor& Y, const torch::Tensor& lutf, torch::Tensor& bp,
                           torch::Tensor& out, int p, int grid) {
  typedef Fv128Cfg<F> C;
  const size_t smem = sizeof(float) * fv128_smem_floats<C>();
  auto kern = fv128_kernel<F>;
  C10_CUDA_CHECK(
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  TORCH_CHECK((int64_t)bp.numel() >= (int64_t)grid * 128 * C::NT * (C::WBITS / 8),
              "fv128: back-pointer scratch too small");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  kern<<<grid, C::NT, smem, stream>>>(Y.data_ptr<float>(), (int)Y.size(0), lutf.data_ptr<float>(),
                                      bp.data_ptr(), out.data_ptr<int>(), p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fv128_launch(torch::Tensor Y, torch::Tensor lutf, torch::Tensor bp, torch::Tensor out,
                  int64_t F, int64_t p, int64_t grid) {
  TORCH_CHECK(Y.is_cuda() && Y.scalar_type() == at::kFloat && Y.is_contiguous() && Y.dim() == 2 &&
              Y.size(1) == 128);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kInt && out.is_contiguous() &&
              out.sizes() == Y.sizes());
  TORCH_CHECK(lutf.is_cuda() && lutf.scalar_type() == at::kFloat && lutf.is_contiguous() &&
              lutf.numel() == (1 << 15));
  TORCH_CHECK(bp.is_cuda() && bp.scalar_type() == at::kByte && bp.is_contiguous());
  TORCH_CHECK(p >= 1 && p <= 64, "fv128: pin_pass must be in 1..64");
  const int64_t B = Y.size(0);
  if (B == 0) return;
  TORCH_CHECK(grid >= 1 && grid <= B && grid <= 65535);
  const at::cuda::CUDAGuard guard(Y.device());
  if (F == 2) {
    fv128_launch_t<2>(Y, lutf, bp, out, (int)p, (int)grid);
    return;
  }
  if (F == 3) {
    fv128_launch_t<3>(Y, lutf, bp, out, (int)p, (int)grid);
    return;
  }
  if (F == 4) {
    fv128_launch_t<4>(Y, lutf, bp, out, (int)p, (int)grid);
    return;
  }
  if (F == 5) {
    fv128_launch_t<5>(Y, lutf, bp, out, (int)p, (int)grid);
    return;
  }
  if (F == 6) {
    fv128_launch_t<6>(Y, lutf, bp, out, (int)p, (int)grid);
    return;
  }
  TORCH_CHECK(false, "fv128: unsupported F=", F);
}
