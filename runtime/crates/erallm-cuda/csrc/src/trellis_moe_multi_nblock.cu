// m-adaptive multi-N-block MoE STQ-MMA for the FP32-accumulate pv2 mode (sm_89: 0 spills, 0 stack).
// Bit-identical drop-in for trellis pv2 `k_trellis_moe_mma_gate_up_v2<false>` / `k_trellis_moe_mma_down_scatter_v2<false>`
// on the same grid (N / 128, max_tiles, 2 | 1) and block (256). A tile of m = ceil(t_len / 16) subtiles is computed
// by the CTAs with n_blk % nb == 0 (nb = `moe_nb_for(m, N / 128)`), each covering column blocks [n_blk, n_blk + nb)
// with ms = 4 / nb subtile slots: the A fragments, the cp.async ring and the barrier of every K = 32 stage are shared
// by nb column blocks, so a short tile (most MoE tiles at T = 2048) pays them once per nb decoded weight blocks.
// Per output element the MMA chain (ks, kk order; the same A and B fragments; FP32 accumulate), the H128 + svh +
// row-scale epilogue and every store are those of pv2 (pv2_kloop / pv2_epilogue), hence 0-ULP identical outputs.
// FP32 contract: finite FP16 A, finite svh / row scales / perm weights; no extreme-value special case, no fallback.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "prefill_fusion_kernels.h"
#include "trellis_gemv_core.cuh"
#include "trellis_mma_prefill_v2.cuh"

namespace pfuse {
namespace {

using namespace trellis;
using namespace trellis::pv2;

struct alignas(16) NbPipe {
  uint16_t a[STAGES][A_STAGE_HALVES];
  uint32_t b[STAGES][4u * B_STAGE_WORDS_MAX];  // nb <= 4 column blocks per stage
};
union alignas(16) NbSmem {
  NbPipe pipe;
  float out[16][TILE_N];
};
static_assert(sizeof(NbSmem) == 49152u,
              "multi-N-block static smem must be exactly 48 KiB (2 CTAs / SM on sm_89)");

// pv2_kloop for `NB` consecutive column blocks n_blk0 + b with MS = 4 / NB subtile slots (acc slot m * NB + b).
template <uint32_t RATE_N, uint32_t MS, uint32_t NB>
__device__ __forceinline__ void nb_kloop(const uint16_t* __restrict__ A_f16,
                                         const uint32_t* __restrict__ trellis_u32, NbSmem& sm,
                                         uint32_t tile_start, uint32_t tile_len, uint32_t K,
                                         uint32_t N, uint32_t n_blk0, uint32_t tid,
                                         uint32_t warp_id, uint32_t lane, float (&acc)[4][8]) {
  constexpr uint32_t W = RATE_N >> 1u;
  constexpr uint32_t B_CHUNKS = b_stage_chunks<RATE_N>();
  constexpr uint32_t B_WORDS = b_stage_words<RATE_N>();
  static_assert(MS * NB == 4u, "MS x NB must cover the 4 accumulator slots");
  static_assert(B_CHUNKS <= THREADS && B_WORDS <= B_STAGE_WORDS_MAX, "trellis stage overflow");
  const uint32_t k_stages = K >> 5u;
  const uint32_t ot_total = N >> 4u;
  const uint32_t m_tiles = (tile_len + 15u) >> 4u;  // <= MS (warp-uniform)
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[m][c] = 0.0f;
  }
  // A loader: rows >= MS * 16 are never read (no load); rows >= tile_len zero-filled as in pv2.
  const uint32_t a_r = a_load_row(tid);
  const uint32_t a_c = a_load_chunk(tid);
  const bool a_thr = a_r < MS * 16u;
  const bool a_valid = a_r < tile_len;
  const uint16_t* a_src =
      A_f16 + (static_cast<size_t>(tile_start) + (a_valid ? a_r : 0u)) * static_cast<size_t>(K) +
      a_c * 8u;
  const uint32_t a_dst = a_smem_off_halves(a_r, a_c);
  const bool b_vec = (reinterpret_cast<uintptr_t>(trellis_u32) & 15u) == 0u;
  const size_t b_ks_stride = static_cast<size_t>(2u * ot_total) * W;
  auto issue_stage = [&](uint32_t slot, uint32_t ks) {
    if (a_thr)
      cp_async_16_zfill(&sm.pipe.a[slot][a_dst], a_src + static_cast<size_t>(ks) * TILE_K, a_valid);
    if (b_vec) {
      for (uint32_t q = tid; q < NB * B_CHUNKS; q += THREADS) {
        const uint32_t b = q / B_CHUNKS, qq = q - b * B_CHUNKS;
        cp_async_16_zfill(&sm.pipe.b[slot][b * B_WORDS + qq * 4u],
                          trellis_u32 + b_chunk_src_word<RATE_N>(0u, qq, ot_total, n_blk0 + b) +
                              static_cast<size_t>(ks) * b_ks_stride,
                          true);
      }
    } else {
#pragma unroll
      for (uint32_t b = 0u; b < NB; ++b) {
        for (uint32_t w = tid; w < B_WORDS; w += THREADS) {
          cp_async_4(&sm.pipe.b[slot][b * B_WORDS + w],
                     trellis_u32 + b_word_src<RATE_N>(ks, w, ot_total, n_blk0 + b));
        }
      }
    }
  };
  const uint32_t l_off0 = a_smem_off_halves(ldm_row(0u, lane), ldm_chunk(0u, lane));
  const uint32_t l_off1 = a_smem_off_halves(ldm_row(0u, lane), ldm_chunk(1u, lane));
  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);
#pragma unroll
  for (uint32_t s = 0u; s < STAGES - 1u; ++s) {
    if (s < k_stages) issue_stage(s, s);
    cp_async_commit();
  }
  uint32_t rd = 0u, wr = STAGES - 1u;
  for (uint32_t ks = 0u; ks < k_stages; ++ks) {
    cp_async_wait<static_cast<int>(STAGES) - 2>();
    __syncthreads();
    if (ks + STAGES - 1u < k_stages) issue_stage(wr, ks + STAGES - 1u);
    cp_async_commit();
    wr = (wr + 1u == STAGES) ? 0u : (wr + 1u);
    const uint16_t* sa = sm.pipe.a[rd];
    const uint32_t* sb = sm.pipe.b[rd];
#pragma unroll
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
      const uint32_t l_off = (kk == 0u) ? l_off0 : l_off1;
      if constexpr (NB == 1u) {  // pv2_kloop's FP32 body: decode, then subtiles m < m_tiles
        uint32_t b01, b23, b45, b67;
        stq_decode_tile_h2_smem<RATE_N>(sb + b_tile_word_off<RATE_N>(kk, warp_id), addr, b01, b23,
                                        b45, b67);
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
          if (m < m_tiles) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, sa + l_off + m * 16u * TILE_K);
            mma_m16n8k16_f32acc(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a0, a1, a2, a3, b01,
                                b23);
            mma_m16n8k16_f32acc(acc[m][4], acc[m][5], acc[m][6], acc[m][7], a0, a1, a2, a3, b45,
                                b67);
          }
        }
      } else {  // A fragments once per kk, reused by the NB column blocks
        uint32_t af[MS][4];
#pragma unroll
        for (uint32_t m = 0u; m < MS; ++m) {
          if (m < m_tiles)
            ldmatrix_x4(af[m][0], af[m][1], af[m][2], af[m][3], sa + l_off + m * 16u * TILE_K);
        }
#pragma unroll
        for (uint32_t b = 0u; b < NB; ++b) {
          uint32_t b01, b23, b45, b67;
          stq_decode_tile_h2_smem<RATE_N>(sb + b * B_WORDS + b_tile_word_off<RATE_N>(kk, warp_id),
                                          addr, b01, b23, b45, b67);
#pragma unroll
          for (uint32_t m = 0u; m < MS; ++m) {
            if (m < m_tiles) {
              float(&c)[8] = acc[m * NB + b];
              mma_m16n8k16_f32acc(c[0], c[1], c[2], c[3], af[m][0], af[m][1], af[m][2], af[m][3],
                                  b01, b23);
              mma_m16n8k16_f32acc(c[4], c[5], c[6], c[7], af[m][0], af[m][1], af[m][2], af[m][3],
                                  b45, b67);
            }
          }
        }
      }
    }
    rd = (rd + 1u == STAGES) ? 0u : (rd + 1u);
  }
  cp_async_wait<0>();
  __syncthreads();  // all warps done with the ring before the s_out overlay is written
}

// pv2_epilogue per accumulator slot (m, b): identical per-row math and stores (64-bit output offsets).
template <bool SCATTER, uint32_t MS, uint32_t NB>
__device__ __forceinline__ void nb_epilogue(
    const float (&acc)[4][8], float (&s_out)[16][TILE_N], const uint16_t* __restrict__ svh,
    const float* __restrict__ row_scales, const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ perm_slot, const float* __restrict__ perm_wt,
    float* __restrict__ y_out, uint32_t t_start, uint32_t t_len, uint32_t N, uint32_t topk,
    uint32_t n_blk0, uint32_t warp_id, uint32_t lane) {
  const uint32_t gid = lane >> 2u;
  const uint32_t c0 = warp_id * 16u + (lane & 3u) * 2u;
#pragma unroll
  for (uint32_t b = 0u; b < NB; ++b) {
    const uint32_t col0 = (n_blk0 + b) * TILE_N;
    const float sv0 = ld_f16_ro(svh + col0 + lane);
    const float sv1 = ld_f16_ro(svh + col0 + lane + 32u);
    const float sv2 = ld_f16_ro(svh + col0 + lane + 64u);
    const float sv3 = ld_f16_ro(svh + col0 + lane + 96u);
#pragma unroll
    for (uint32_t m = 0u; m < MS; ++m) {
      const uint32_t r_base = m * 16u;
      if (r_base < t_len) {
        const float(&a)[8] = acc[m * NB + b];
        s_out[gid][c0] = a[0];
        s_out[gid][c0 + 1u] = a[1];
        s_out[gid + 8u][c0] = a[2];
        s_out[gid + 8u][c0 + 1u] = a[3];
        s_out[gid][c0 + 8u] = a[4];
        s_out[gid][c0 + 9u] = a[5];
        s_out[gid + 8u][c0 + 8u] = a[6];
        s_out[gid + 8u][c0 + 9u] = a[7];
        __syncthreads();
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
          const uint32_t lr = warp_id + p * 8u;
          if (r_base + lr < t_len) {
            const uint32_t row_idx = t_start + r_base + lr;
            const float fac = SCATTER ? (row_scales[row_idx] * perm_wt[row_idx] * 4096.0f)
                                      : (row_scales[row_idx] * 4096.0f);
            const F32x4 v = {s_out[lr][lane], s_out[lr][lane + 32u], s_out[lr][lane + 64u],
                             s_out[lr][lane + 96u]};
            const F32x4 h = stq_h128_warp(v, lane);
            const size_t ob = SCATTER
                                  ? ((static_cast<size_t>(perm_tok[row_idx]) * topk +
                                      static_cast<size_t>(perm_slot[row_idx])) *
                                         static_cast<size_t>(N) +
                                     col0)
                                  : (static_cast<size_t>(row_idx) * static_cast<size_t>(N) + col0);
            y_out[ob + lane] = h.x * sv0 * fac;
            y_out[ob + lane + 32u] = h.y * sv1 * fac;
            y_out[ob + lane + 64u] = h.z * sv2 * fac;
            y_out[ob + lane + 96u] = h.w * sv3 * fac;
          }
        }
        __syncthreads();
      }
    }
  }
}

template <bool SCATTER, uint32_t MS, uint32_t NB>
__device__ __forceinline__ void nb_tile(int32_t rate_n, const uint16_t* A_f16,
                                        const uint32_t* trellis, NbSmem& sm, uint32_t t_start,
                                        uint32_t t_len, uint32_t K, uint32_t N, uint32_t n_blk0,
                                        uint32_t tid, uint32_t warp_id, uint32_t lane,
                                        const uint16_t* svh, const float* sc_row,
                                        const int32_t* perm_tok, const int32_t* perm_slot,
                                        const float* perm_wt, float* y_out, uint32_t topk) {
  float acc[4][8];
#define PFUSE_NB_CASE(R)                                                                         \
  case R:                                                                                        \
    nb_kloop<R##u, MS, NB>(A_f16, trellis, sm, t_start, t_len, K, N, n_blk0, tid, warp_id, lane, \
                           acc);                                                                 \
    break;
  // clang-format off
  switch (rate_n) {  // the pv2 rate set; any other rate traps exactly as pv2_dispatch_rate
    PFUSE_NB_CASE(32)
    PFUSE_NB_CASE(42)
    PFUSE_NB_CASE(48)
    PFUSE_NB_CASE(52)
    PFUSE_NB_CASE(56)
    PFUSE_NB_CASE(64)
    PFUSE_NB_CASE(72)
    PFUSE_NB_CASE(80)
    PFUSE_NB_CASE(96)
    default: __trap();
  }
#undef PFUSE_NB_CASE
  // clang-format on
  nb_epilogue<SCATTER, MS, NB>(acc, sm.out, svh, sc_row, perm_tok, perm_slot, perm_wt, y_out,
                               t_start, t_len, N, topk, n_blk0, warp_id, lane);
}

template <bool SCATTER>
__device__ __forceinline__ void nb_dispatch(int32_t rate_n, const uint16_t* A_f16,
                                            const uint32_t* trellis, NbSmem& sm, uint32_t t_start,
                                            uint32_t t_len, uint32_t K, uint32_t N, uint32_t n_blk,
                                            const uint16_t* svh, const float* sc_row,
                                            const int32_t* perm_tok, const int32_t* perm_slot,
                                            const float* perm_wt, float* y_out, uint32_t topk) {
  const uint32_t tid = threadIdx.x, warp_id = tid >> 5u, lane = tid & 31u;
  const uint32_t nb = moe_nb_for((t_len + 15u) >> 4u, N >> 7u);
  if ((n_blk % nb) != 0u) return;  // covered by CTA n_blk - n_blk % nb (CTA-uniform)
  if (nb == 4u) {
    nb_tile<SCATTER, 1u, 4u>(rate_n, A_f16, trellis, sm, t_start, t_len, K, N, n_blk, tid, warp_id,
                             lane, svh, sc_row, perm_tok, perm_slot, perm_wt, y_out, topk);
  } else if (nb == 2u) {
    nb_tile<SCATTER, 2u, 2u>(rate_n, A_f16, trellis, sm, t_start, t_len, K, N, n_blk, tid, warp_id,
                             lane, svh, sc_row, perm_tok, perm_slot, perm_wt, y_out, topk);
  } else {
    nb_tile<SCATTER, 4u, 1u>(rate_n, A_f16, trellis, sm, t_start, t_len, K, N, n_blk, tid, warp_id,
                             lane, svh, sc_row, perm_tok, perm_slot, perm_wt, y_out, topk);
  }
}

__global__ __launch_bounds__(256, 2) void k_moe_gu_nb(
    const uint16_t* __restrict__ a_gate_f16, const uint16_t* __restrict__ a_up_f16,
    const float* __restrict__ sc_gate, const float* __restrict__ sc_up,
    const uint32_t* __restrict__ d_num_tiles, const int32_t* __restrict__ tile_e,
    const uint32_t* __restrict__ tile_start, const uint32_t* __restrict__ tile_len,
    const int32_t* __restrict__ gate_rates, const int64_t* __restrict__ gate_trellis_p,
    const int64_t* __restrict__ gate_svh_p, const int32_t* __restrict__ up_rates,
    const int64_t* __restrict__ up_trellis_p, const int64_t* __restrict__ up_svh_p,
    float* __restrict__ y_gate_f32, float* __restrict__ y_up_f32, uint32_t D, uint32_t I) {
  const uint32_t tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const bool gate = blockIdx.z == 0u;
  const int32_t eid = tile_e[tile_id];
  __shared__ NbSmem sm;
  nb_dispatch<false>(
      gate ? gate_rates[eid] : up_rates[eid], gate ? a_gate_f16 : a_up_f16,
      reinterpret_cast<const uint32_t*>(gate ? gate_trellis_p[eid] : up_trellis_p[eid]), sm,
      tile_start[tile_id], tile_len[tile_id], D, I, blockIdx.x,
      reinterpret_cast<const uint16_t*>(gate ? gate_svh_p[eid] : up_svh_p[eid]),
      gate ? sc_gate : sc_up, nullptr, nullptr, nullptr, gate ? y_gate_f32 : y_up_f32, 1u);
}

__global__ __launch_bounds__(256, 2) void k_moe_dn_nb(
    const uint16_t* __restrict__ a_dn_f16, const float* __restrict__ sc_dn,
    const uint32_t* __restrict__ d_num_tiles, const int32_t* __restrict__ tile_e,
    const uint32_t* __restrict__ tile_start, const uint32_t* __restrict__ tile_len,
    const int32_t* __restrict__ perm_tok, const int32_t* __restrict__ perm_slot,
    const float* __restrict__ perm_wt, const int32_t* __restrict__ down_rates,
    const int64_t* __restrict__ down_trellis_p, const int64_t* __restrict__ down_svh_p,
    float* __restrict__ y_moe_slots, uint32_t I, uint32_t D, uint32_t topk) {
  const uint32_t tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const int32_t eid = tile_e[tile_id];
  __shared__ NbSmem sm;
  nb_dispatch<true>(down_rates[eid], a_dn_f16,
                    reinterpret_cast<const uint32_t*>(down_trellis_p[eid]), sm, tile_start[tile_id],
                    tile_len[tile_id], I, D, blockIdx.x,
                    reinterpret_cast<const uint16_t*>(down_svh_p[eid]), sc_dn, perm_tok, perm_slot,
                    perm_wt, y_moe_slots, topk);
}

}  // namespace

cudaError_t launch_moe_gu_nb(const uint16_t* a_gate_f16, const uint16_t* a_up_f16,
                             const float* sc_gate, const float* sc_up, const uint32_t* d_num_tiles,
                             const int32_t* tile_e, const uint32_t* tile_start,
                             const uint32_t* tile_len, const int32_t* gate_rates,
                             const int64_t* gate_trellis_p, const int64_t* gate_svh_p,
                             const int32_t* up_rates, const int64_t* up_trellis_p,
                             const int64_t* up_svh_p, float* y_gate_f32, float* y_up_f32,
                             uint32_t max_tiles, uint32_t D, uint32_t I, cudaStream_t stream) {
  const MoeNbTiles tl{d_num_tiles, tile_e, tile_start, tile_len};
  const MoeNbOperand g{a_gate_f16, sc_gate, gate_rates, gate_trellis_p, gate_svh_p, y_gate_f32};
  const MoeNbOperand u{a_up_f16, sc_up, up_rates, up_trellis_p, up_svh_p, y_up_f32};
  if (moe_nb_plan(tl, g, nullptr, max_tiles, D, I, 1u) != MoeNbVerdict::launch ||
      moe_nb_plan(tl, u, nullptr, max_tiles, D, I, 1u) != MoeNbVerdict::launch) {
    return cudaErrorInvalidValue;
  }
  k_moe_gu_nb<<<dim3(I >> 7u, max_tiles, 2u), dim3(THREADS), 0, stream>>>(
      a_gate_f16, a_up_f16, sc_gate, sc_up, d_num_tiles, tile_e, tile_start, tile_len, gate_rates,
      gate_trellis_p, gate_svh_p, up_rates, up_trellis_p, up_svh_p, y_gate_f32, y_up_f32, D, I);
  return cudaGetLastError();
}

cudaError_t launch_moe_dn_nb(const uint16_t* a_dn_f16, const float* sc_dn,
                             const uint32_t* d_num_tiles, const int32_t* tile_e,
                             const uint32_t* tile_start, const uint32_t* tile_len,
                             const int32_t* perm_tok, const int32_t* perm_slot,
                             const float* perm_wt, const int32_t* down_rates,
                             const int64_t* down_trellis_p, const int64_t* down_svh_p,
                             float* y_moe_slots, uint32_t max_tiles, uint32_t I, uint32_t D,
                             uint32_t topk, cudaStream_t stream) {
  const MoeNbTiles tl{d_num_tiles, tile_e, tile_start, tile_len};
  const MoeNbOperand d{a_dn_f16, sc_dn, down_rates, down_trellis_p, down_svh_p, y_moe_slots};
  const MoeNbScatter sc{perm_tok, perm_slot, perm_wt};
  if (moe_nb_plan(tl, d, &sc, max_tiles, I, D, topk) != MoeNbVerdict::launch)
    return cudaErrorInvalidValue;
  k_moe_dn_nb<<<dim3(D >> 7u, max_tiles, 1u), dim3(THREADS), 0, stream>>>(
      a_dn_f16, sc_dn, d_num_tiles, tile_e, tile_start, tile_len, perm_tok, perm_slot, perm_wt,
      down_rates, down_trellis_p, down_svh_p, y_moe_slots, I, D, topk);
  return cudaGetLastError();
}

}  // namespace pfuse
