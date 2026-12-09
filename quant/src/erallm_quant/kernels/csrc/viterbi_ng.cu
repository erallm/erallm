
// clang-format off
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
// clang-format on

static constexpr int NT = 256;

template <int P>
__device__ __forceinline__ float emit_cost(const float* __restrict__ lut, int S, int s,
                                           const float* __restrict__ y_step,
                                           const float* __restrict__ w_step) {
  if constexpr (P == 1) {
    float d = y_step[0] - __ldg(lut + s);
    float w = w_step ? w_step[0] : 1.0f;
    return w * (d * d);
  } else if constexpr (P == 2) {
    float d0 = y_step[0] - __ldg(lut + s);
    float d1 = y_step[1] - __ldg(lut + S + s);
    float w0 = w_step ? w_step[0] : 1.0f;
    float w1 = w_step ? w_step[1] : 1.0f;
    return w0 * (d0 * d0) + w1 * (d1 * d1);
  } else {
    float d0 = y_step[0] - __ldg(lut + s);
    float d1 = y_step[1] - __ldg(lut + S + s);
    float d2 = y_step[2] - __ldg(lut + 2 * S + s);
    float d3 = y_step[3] - __ldg(lut + 3 * S + s);
    float w0 = w_step ? w_step[0] : 1.0f;
    float w1 = w_step ? w_step[1] : 1.0f;
    float w2 = w_step ? w_step[2] : 1.0f;
    float w3 = w_step ? w_step[3] : 1.0f;
    return w0 * (d0 * d0) + w1 * (d1 * d1) + w2 * (d2 * d2) + w3 * (d3 * d3);
  }
}

template <int P, typename BP_T>
__global__ void viterbi_ng_kernel(int L, int T, int N, int two_pass, int use_smem, int max_nlow,
                                  const float* __restrict__ lut, const float* __restrict__ Y,
                                  const float* __restrict__ W, const int* __restrict__ fresh,
                                  const int64_t* __restrict__ bpoff, int64_t bp_stride,
                                  BP_T* __restrict__ bp_all, float* __restrict__ m_gmem_all,
                                  int32_t* __restrict__ out_states, float* __restrict__ out_err) {
  extern __shared__ float smem[];
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int S = 1 << L;

  float* m_buf0 = use_smem ? smem : (m_gmem_all + (int64_t)bid * 2 * (int64_t)max_nlow);
  float* m_buf1 = m_buf0 + max_nlow;
  float* red_val = use_smem ? (smem + 2 * max_nlow) : smem;
  int* red_idx = (int*)(red_val + NT);

  BP_T* bp = bp_all + (int64_t)bid * bp_stride;

  for (int row = bid; row < N; row += gridDim.x) {
    const float* y_row = Y + (int64_t)row * ((int64_t)T * (int64_t)P);
    int32_t* st_out = out_states + (int64_t)row * (int64_t)T;

    int s0 = -1;
    float final_err = 0.0f;

    const int n_passes = (two_pass == 1) ? 2 : 1;
    for (int pass = 0; pass < n_passes; ++pass) {
      const int start = (two_pass == 1 && pass == 0) ? (T / 2) : 0;
      const int f_start = fresh[start];
      const int nlow_start = 1 << (L - f_start);

      float* m_cur = m_buf0;
      float* m_nxt = m_buf1;

      if (two_pass == 1 && pass == 1) {
        const int lo0 = s0 & (nlow_start - 1);
        for (int lo = tid; lo < nlow_start; lo += NT) {
          m_cur[lo] = (lo == lo0) ? 0.0f : INFINITY;
        }
      } else {
        for (int lo = tid; lo < nlow_start; lo += NT) {
          m_cur[lo] = 0.0f;
        }
      }
      __syncthreads();

      for (int i = 0; i < T - 1; ++i) {
        const int t = (start + i) % T;
        const int t_next = (start + i + 1) % T;
        const int ft = fresh[t];
        const int fn = fresh[t_next];
        const int sh_n = L - fn;
        const int nlow_n = 1 << sh_n;
        const int nhi_n = 1 << fn;
        const float* ys = y_row + (int64_t)t * (int64_t)P;
        const float* ws = W ? (W + (int64_t)t * (int64_t)P) : nullptr;
        BP_T* bp_n = bp + bpoff[t_next];

        for (int lo_n = tid; lo_n < nlow_n; lo_n += NT) {
          float best_c = INFINITY;
          int best_hi = 0;
          for (int hi_n = 0; hi_n < nhi_n; ++hi_n) {
            const int s = (hi_n << sh_n) | lo_n;
            const int lo_prev = s >> ft;
            const float c = m_cur[lo_prev] + emit_cost<P>(lut, S, s, ys, ws);
            if (c < best_c) {
              best_c = c;
              best_hi = hi_n;
            }
          }
          m_nxt[lo_n] = best_c;
          bp_n[lo_n] = (BP_T)best_hi;
        }
        __syncthreads();
        float* tmp = m_cur;
        m_cur = m_nxt;
        m_nxt = tmp;
      }

      const int t_last = (start + T - 1) % T;
      const int ft_last = fresh[t_last];
      const float* ys_last = y_row + (int64_t)t_last * (int64_t)P;
      const float* ws_last = W ? (W + (int64_t)t_last * (int64_t)P) : nullptr;

      if (two_pass == 1 && pass == 1) {
        if (tid == 0) {
          final_err = m_cur[s0 >> ft_last] + emit_cost<P>(lut, S, s0, ys_last, ws_last);
          int s = s0;
          for (int i = T - 1; i >= 0; --i) {
            const int t = (start + i) % T;
            st_out[t] = s;
            if (i > 0) {
              const int f = fresh[t];
              const int lo = s >> f;
              s = ((int)bp[bpoff[t] + (int64_t)lo] << (L - f)) | lo;
            }
          }
          out_err[row] = final_err;
        }
        __syncthreads();
      } else {
        float best_c = INFINITY;
        int best_s = 0;
        for (int s = tid; s < S; s += NT) {
          const float c = m_cur[s >> ft_last] + emit_cost<P>(lut, S, s, ys_last, ws_last);
          if (c < best_c) {
            best_c = c;
            best_s = s;
          }
        }
        red_val[tid] = best_c;
        red_idx[tid] = best_s;
        __syncthreads();
        for (int stride = NT / 2; stride > 0; stride >>= 1) {
          if (tid < stride) {
            float v1 = red_val[tid], v2 = red_val[tid + stride];
            int i1 = red_idx[tid], i2 = red_idx[tid + stride];
            if (v2 < v1 || (v2 == v1 && i2 < i1)) {
              red_val[tid] = v2;
              red_idx[tid] = i2;
            }
          }
          __syncthreads();
        }
        if (tid == 0) {
          int s = red_idx[0];
          final_err = red_val[0];
          for (int i = T - 1; i >= 0; --i) {
            const int t = (start + i) % T;
            if (two_pass == 0) {
              st_out[t] = s;
            } else if (t == T - 1) {
              s0 = s;
            }
            if (i > 0) {
              const int f = fresh[t];
              const int lo = s >> f;
              s = ((int)bp[bpoff[t] + (int64_t)lo] << (L - f)) | lo;
            }
          }
          if (two_pass == 0) {
            out_err[row] = final_err;
          } else {
            red_idx[0] = s0;
          }
        }
        __syncthreads();
        if (two_pass == 1) {
          s0 = red_idx[0];
        }
      }
    }
  }
}

std::vector<torch::Tensor> viterbi_ng_cuda(int L, int T, int P, torch::Tensor lut, torch::Tensor Y,
                                           c10::optional<torch::Tensor> W_opt,
                                           torch::Tensor fresh_cpu, int two_pass) {
  TORCH_CHECK(lut.is_cuda() && lut.dtype() == torch::kFloat32 && lut.is_contiguous());
  TORCH_CHECK(Y.is_cuda() && Y.dtype() == torch::kFloat32 && Y.is_contiguous() && Y.dim() == 2);
  TORCH_CHECK(lut.device() == Y.device(), "lut and Y must reside on the same CUDA device");
  TORCH_CHECK(fresh_cpu.is_cpu() && fresh_cpu.dtype() == torch::kInt32 &&
                  fresh_cpu.is_contiguous() && fresh_cpu.numel() == T,
              "fresh_cpu must be a contiguous CPU int32 tensor of length T");
  TORCH_CHECK(P == 1 || P == 2 || P == 4, "P must be 1, 2, or 4");
  TORCH_CHECK(L >= 4 && L <= 16, "L must be in 4..16");
  TORCH_CHECK(T >= 2, "T must be >= 2");
  TORCH_CHECK(two_pass == 0 || two_pass == 1, "two_pass must be 0 or 1");
  TORCH_CHECK(Y.size(0) <= INT_MAX, "N exceeds INT_MAX");

  const int N = (int)Y.size(0);
  TORCH_CHECK(Y.size(1) == (int64_t)T * (int64_t)P, "Y.size(1) != T * P");
  const int S = 1 << L;
  TORCH_CHECK(lut.numel() == (int64_t)P * (int64_t)S, "lut.numel() != P * 2^L");

  auto fresh_ptr = fresh_cpu.data_ptr<int32_t>();
  std::vector<int64_t> bpoff_v(T);
  int64_t bp_stride = 0;
  int max_nlow = 0;
  int max_fresh = 0;
  int64_t total_fresh = 0;
  for (int t = 0; t < T; ++t) {
    int ft = fresh_ptr[t];
    TORCH_CHECK(ft >= 1 && ft < L, "fresh[t] out of range");
    bpoff_v[t] = bp_stride;
    int nl = 1 << (L - ft);
    bp_stride += nl;
    total_fresh += ft;
    if (nl > max_nlow) max_nlow = nl;
    if (ft > max_fresh) max_fresh = ft;
  }
  if (two_pass == 1) {
    TORCH_CHECK(total_fresh >= L,
                "sum(fresh) must be >= L for reachable two-pass tail-biting trellis");
  }

  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(Y.device());
  auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(Y.device());
  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(Y.device());
  auto opts_u16 = torch::TensorOptions().dtype(torch::kUInt16).device(Y.device());

  torch::Tensor out_states = torch::empty({N, T}, opts_i32);
  torch::Tensor out_err = torch::empty({N}, opts_f32);
  if (N == 0) {
    return {out_states, out_err};
  }

  torch::Tensor fresh_d = fresh_cpu.to(Y.device());
  torch::Tensor bpoff_d = torch::from_blob(bpoff_v.data(), {T}, torch::kInt64).to(Y.device());

  const int use_smem = (max_nlow <= 4096) ? 1 : 0;
  const size_t red_bytes = NT * (sizeof(float) + sizeof(int));
  const size_t smem_bytes =
      use_smem ? ((size_t)2 * max_nlow * sizeof(float) + red_bytes) : red_bytes;

  int num_sms = 128;
  cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, Y.device().index());
  int blocks_per_sm = (smem_bytes <= 16384) ? 4 : ((smem_bytes <= 49152) ? 2 : 1);
  int grid = std::min(N, std::max(1, num_sms * blocks_per_sm));

  torch::Tensor m_gmem_all = use_smem
                                 ? torch::empty({1}, opts_f32)
                                 : torch::empty({(int64_t)grid * 2 * (int64_t)max_nlow}, opts_f32);

  const float* w_ptr = nullptr;
  torch::Tensor w_contig;
  if (W_opt.has_value()) {
    w_contig = W_opt.value().contiguous();
    TORCH_CHECK(w_contig.is_cuda() && w_contig.device() == Y.device() &&
                w_contig.dtype() == torch::kFloat32 && w_contig.numel() == (int64_t)T * (int64_t)P);
    w_ptr = w_contig.data_ptr<float>();
  }

  const at::cuda::CUDAGuard device_guard(Y.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (max_fresh <= 8) {
    torch::Tensor bp_all = torch::empty({(int64_t)grid * bp_stride}, opts_u8);
    auto launch8 = [&](auto fn) {
      if (smem_bytes > 49152) {
        cudaError_t aerr =
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        TORCH_CHECK(aerr == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(aerr));
      }
      fn<<<grid, NT, smem_bytes, stream>>>(
          L, T, N, two_pass, use_smem, max_nlow, lut.data_ptr<float>(), Y.data_ptr<float>(), w_ptr,
          fresh_d.data_ptr<int32_t>(), bpoff_d.data_ptr<int64_t>(), bp_stride,
          bp_all.data_ptr<uint8_t>(), m_gmem_all.data_ptr<float>(), out_states.data_ptr<int32_t>(),
          out_err.data_ptr<float>());
    };
    if (P == 1)
      launch8(viterbi_ng_kernel<1, uint8_t>);
    else if (P == 2)
      launch8(viterbi_ng_kernel<2, uint8_t>);
    else
      launch8(viterbi_ng_kernel<4, uint8_t>);
  } else {
    torch::Tensor bp_all = torch::empty({(int64_t)grid * bp_stride}, opts_u16);
    auto launch16 = [&](auto fn) {
      if (smem_bytes > 49152) {
        cudaError_t aerr =
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        TORCH_CHECK(aerr == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(aerr));
      }
      fn<<<grid, NT, smem_bytes, stream>>>(
          L, T, N, two_pass, use_smem, max_nlow, lut.data_ptr<float>(), Y.data_ptr<float>(), w_ptr,
          fresh_d.data_ptr<int32_t>(), bpoff_d.data_ptr<int64_t>(), bp_stride,
          bp_all.data_ptr<uint16_t>(), m_gmem_all.data_ptr<float>(), out_states.data_ptr<int32_t>(),
          out_err.data_ptr<float>());
    };
    if (P == 1)
      launch16(viterbi_ng_kernel<1, uint16_t>);
    else if (P == 2)
      launch16(viterbi_ng_kernel<2, uint16_t>);
    else
      launch16(viterbi_ng_kernel<4, uint16_t>);
  }

  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "viterbi_ng_kernel launch failed: ", cudaGetErrorString(err));
  return {out_states, out_err};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("viterbi_ng_cuda", &viterbi_ng_cuda, "Batched tail-biting bitshift trellis Viterbi (CUDA)");
}
