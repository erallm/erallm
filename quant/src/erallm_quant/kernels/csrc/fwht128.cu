
// clang-format off
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
// clang-format on

// x viewed as [Bt, R, C] contiguous. mode 0: blocks of 128 along C (S.had_cols). mode 1: blocks of 128 along R (S.had_rows).
// Each CUDA block owns 32 independent 128-point transforms in shared memory s[g][p] (g = transform, p = position).
// Stage h = 1, 2, ..., 64: (s[p], s[p + h]) <- (s[p] + s[p + h], s[p] - s[p + h]) for (p & h) == 0, then * scale:
// exactly the op sequence of S.had_cols (torch.stack((a + b, a - b))) so results are bit-identical (no FMA possible).
template <typename T>
__global__ void fwht128_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t Bt, int64_t R,
                               int64_t C, int mode, int64_t n_tiles, T scale) {
  __shared__ T s[32][129];
  const int64_t tile = blockIdx.x;
  if (tile >= n_tiles) return;
  const int tid = threadIdx.x;
  int64_t
      base;  // mode 0: first element of 32 consecutive groups; mode 1: element (b, rb * 128, c0)
  int64_t c0 = 0, ncol = 32, ngrp = 32;
  if (mode == 0) {
    const int64_t M = Bt * R * C / 128;
    base = tile * 32 * 128;
    ngrp = M - tile * 32;
    if (ngrp > 32) ngrp = 32;
    for (int i = tid; i < 32 * 128; i += blockDim.x) {
      const int g = i >> 7, p = i & 127;
      if (g < ngrp) s[g][p] = x[base + i];
    }
  } else {
    const int64_t nct = (C + 31) / 32, nrb = R / 128;
    const int64_t ct = tile % nct, rb = (tile / nct) % nrb, b = tile / (nct * nrb);
    c0 = ct * 32;
    ncol = C - c0;
    if (ncol > 32) ncol = 32;
    ngrp = ncol;
    base = (b * R + rb * 128) * C + c0;
    for (int i = tid; i < 32 * 128; i += blockDim.x) {
      const int p = i >> 5, g = i & 31;
      if (g < ncol) s[g][p] = x[base + (int64_t)p * C + g];
    }
  }
  __syncthreads();
  for (int h = 1; h < 128; h <<= 1) {
    for (int i = tid; i < 32 * 64; i += blockDim.x) {
      const int g = i >> 6, q = i & 63;
      const int p = (q / h) * 2 * h + (q % h);
      const T a = s[g][p], bb = s[g][p + h];
      s[g][p] = a + bb;
      s[g][p + h] = a - bb;
    }
    __syncthreads();
  }
  if (mode == 0) {
    for (int i = tid; i < 32 * 128; i += blockDim.x) {
      const int g = i >> 7, p = i & 127;
      if (g < ngrp) y[base + i] = s[g][p] * scale;
    }
  } else {
    for (int i = tid; i < 32 * 128; i += blockDim.x) {
      const int p = i >> 5, g = i & 31;
      if (g < ncol) y[base + (int64_t)p * C + g] = s[g][p] * scale;
    }
  }
}

torch::Tensor fwht128(torch::Tensor x, int64_t mode) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() >= 2);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const int64_t C = x.size(-1), R = x.size(-2);
  if (mode == 0) {
    TORCH_CHECK(C % 128 == 0);
  } else {
    TORCH_CHECK(R % 128 == 0);
  }
  auto y = torch::empty_like(x);
  if (x.numel() == 0) return y;
  const int64_t Bt = x.numel() / (R * C);
  int64_t n_tiles = (mode == 0) ? (Bt * R * C / 128 + 31) / 32 : Bt * (R / 128) * ((C + 31) / 32);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (x.scalar_type() == at::kDouble) {
    fwht128_kernel<double>
        <<<(unsigned)n_tiles, 256, 0, stream>>>(x.data_ptr<double>(), y.data_ptr<double>(), Bt, R,
                                                C, (int)mode, n_tiles, 1.0 / sqrt(128.0));
  } else {
    TORCH_CHECK(x.scalar_type() == at::kFloat);
    fwht128_kernel<float>
        <<<(unsigned)n_tiles, 256, 0, stream>>>(x.data_ptr<float>(), y.data_ptr<float>(), Bt, R, C,
                                                (int)mode, n_tiles, (float)(1.0 / sqrt(128.0)));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
