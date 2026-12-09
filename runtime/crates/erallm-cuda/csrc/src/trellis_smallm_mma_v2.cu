// TRELLIS small-M verify STQ-MMA v2 (CUDA Wave 3, opt-in via ERALLM_CUDA_SMALLM_V2 = 1 | 2, default 0).
// Orientation-A MMA (decoded weights as A, <= 8 tokens as B) like v1, plus:
//   - normalized extended-exponent (v, e) input products, input / output H128 butterflies, accumulators
//     and split-K partials, with a per-(token, 16-row K-tile) FP16 operand exponent chosen after H128:
//     no FP32 over- or underflow anywhere unless the final output itself over- or underflows;
//   - one branch-free Tensor-Core K-loop: no scalar fallback, no cross-token flag. Accuracy follows the
//     finite-range contract in `trellis_smallm_mma_v2.cuh` (mode 1 ~21-bit within 17 binades of each
//     tile max, mode 2 FP16 11-bit), so token t's output bits never depend on other tokens;
//   - adaptive split-K over 512-col chunks with a deterministic, self-resetting last-CTA reduction;
//   - mode 2: single FP16 activation plane (half the smem, LDS and MMA instructions of mode 1).
// `__launch_bounds__(256, 3)` (<= 85 regs): the split-K bookkeeping does not fit v1's 64-register
// budget without spills, and split-K grids target ~1 CTA per SM, so 3 vs 4 resident CTAs is moot there.
// Layout, numerics and planning helpers: `trellis_smallm_mma_v2.cuh`. v1 MoE stages are reused.
// Host: `trellis_smallm_path` sm80 capability gate (fail fast, no fallback) and the launchers.
// clang-format off
#include "trellis_smallm_mma_v2.cuh"
#include "trellis_smallm_check.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
// clang-format on

namespace trellis {
namespace {

using smv2::BLK_COLS;
using smv2::CHUNK_HBLK;
using smv2::M_TILE;
using smv2::OUT_STRIDE;
using smv2::PART_FLOATS;
using smv2::PART_STRIDE;
using smv2::STRIDE_U16;

template <int MODE>
struct SmemV2 {
  union {
    uint16_t x[smv2::planes(MODE)][M_TILE][STRIDE_U16];  // [0] = hi / single, [1] = lo (mode 1)
    struct {
      float v[M_TILE][OUT_STRIDE];  // normalized accumulator mantissas (`smv2::out_word`)
      float e[M_TILE][OUT_STRIDE];  // their exact exponents (EXP_ZERO / NaN sentinels)
    } out;
  } u;
  float sc[smv2::CHUNK_TILES]
          [smv2::SC_STRIDE];  // per-(16-row K-tile, token) scale exponents (padded)
  uint32_t last;
};
static_assert(sizeof(SmemV2<smv2::MODE_HILO>) == smv2::smem_bytes(smv2::MODE_HILO),
              "mode 1 smem layout");
static_assert(sizeof(SmemV2<smv2::MODE_SINGLE>) == smv2::smem_bytes(smv2::MODE_SINGLE),
              "mode 2 smem layout");

// Per-thread accumulator: 4 C-fragment entries (token c0 cols n0 / n0 + 8 -> [0] / [2], token c0 + 1
// -> [1] / [3]) as normalized extended-exponent floats (`smv2::xf_fold`).
struct AccV2 {
  float v[4];
  float e[4];
};

// Max over the 16-lane half-warp (one K-tile of 16 H128 outputs) that propagates NaN.
__device__ __forceinline__ float half_warp_exp_max(float e) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    e = smv2::exp_max(e, __shfl_xor_sync(0xFFFFFFFFu, e, off));
  }
  return e;
}

// 7-stage H128 on 128 normalized (v, e) pairs (element lane + 32 q in slot q): lane stages 1..16 by
// `smv2::xf_bfly` on shuffled (v, e), then `smv2::xf_h128_tail` (CPU mirror `smv2::xf_h128_cpu_sim`).
__device__ __forceinline__ void stq_h128_warp_xf(float (&v)[4], float (&e)[4], uint32_t lane) {
#pragma unroll
  for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {
    const bool lower = (lane & bit) == 0u;
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
      const float pv = __shfl_xor_sync(0xFFFFFFFFu, v[q], bit);
      const float pe = __shfl_xor_sync(0xFFFFFFFFu, e[q], bit);
      smv2::xf_bfly(v[q], e[q], pv, pe, lower);
    }
  }
  smv2::xf_h128_tail(v, e);
}

template <int MODE>
__device__ __forceinline__ void store_operand(SmemV2<MODE>& sm, uint32_t row, uint32_t col,
                                              float v) {
  if constexpr (MODE == smv2::MODE_HILO) {
    smv2::split_hilo_lift(v, sm.u.x[0][row][col], sm.u.x[smv2::planes(MODE) - 1u][row][col]);
  } else {
    sm.u.x[0][row][col] = __half_as_ushort(__float2half_rn(v));
  }
}

// Exact (v, e) H128 outputs of H128 block `hb` of token `warp_id` (element lane + 32 q in slot q): per
// lane `smv2::xf_mul_f32(x, suh)` (no shared scale before H128), then `stq_h128_warp_xf`.
__device__ __forceinline__ void h128_xf_block(const float* __restrict__ x_m,
                                              const uint32_t* __restrict__ tok_idx,
                                              const uint16_t* __restrict__ suh_f16, uint32_t K,
                                              uint32_t hb, uint32_t warp_id, uint32_t lane,
                                              float (&v)[4], float (&e)[4]) {
  const uint32_t src_t = (tok_idx != nullptr) ? tok_idx[warp_id] : warp_id;
  const float* x_row = x_m + static_cast<size_t>(src_t) * K;
  const uint32_t k = hb * 128u + lane;
#pragma unroll
  for (uint32_t q = 0u; q < 4u; ++q) {
    smv2::xf_mul_f32(x_row[k + 32u * q], ld_f16_ro(suh_f16 + k + 32u * q), v[q], e[q]);
  }
  stq_h128_warp_xf(v, e, lane);
}

// Stage <= 4 H128 blocks (512 cols) of token `warp_id`: `h128_xf_block`, then per 16-row K-tile (slot
// q, half-warp lane >> 4 -> tile 2 q + (lane >> 4)) sc = `smv2::tile_scale_exp` of the tile's max
// exponent and FP16 operands `scale_to(v, e, sc)` (hi / lo * 2^11 for mode 1; NaN / zero tiles write zero
// operands). Warps >= m_cnt zero their rows with sc = EXP_ZERO. Token rows never interact.
template <int MODE>
__device__ __forceinline__ void load_x_xf(const float* __restrict__ x_m,
                                          const uint32_t* __restrict__ tok_idx,
                                          const uint16_t* __restrict__ suh_f16, SmemV2<MODE>& sm,
                                          uint32_t m_cnt, uint32_t K, uint32_t hb0, uint32_t hb_cnt,
                                          uint32_t warp_id, uint32_t lane) {
  if (warp_id < m_cnt) {
#pragma unroll 1
    for (uint32_t hbi = 0u; hbi < hb_cnt; ++hbi) {
      float v[4], e[4];
      h128_xf_block(x_m, tok_idx, suh_f16, K, hb0 + hbi, warp_id, lane, v, e);
#pragma unroll
      for (uint32_t q = 0u; q < 4u; ++q) {
        const float em = half_warp_exp_max(e[q]);
        const float sc = smv2::tile_scale_exp(em);
        const bool live = (sc > smv2::EXP_ZERO);  // false for the NaN and zero sentinels
        if ((lane & 15u) == 0u) sm.sc[hbi * smv2::HBLK_TILES + 2u * q + (lane >> 4u)][warp_id] = sc;
        store_operand<MODE>(sm, warp_id, hbi * 128u + 32u * q + lane,
                            live ? smv2::scale_to(v[q], e[q], sc) : 0.0f);
      }
    }
  } else {
#pragma unroll
    for (uint32_t hbi = 0u; hbi < CHUNK_HBLK; ++hbi) {
      if (hbi < hb_cnt) {
        if (lane < smv2::HBLK_TILES) sm.sc[hbi * smv2::HBLK_TILES + lane][warp_id] = smv2::EXP_ZERO;
#pragma unroll
        for (uint32_t pl = 0u; pl < smv2::planes(MODE); ++pl) {
#pragma unroll
          for (uint32_t e = 0u; e < 4u; ++e) sm.u.x[pl][warp_id][hbi * 128u + lane + 32u * e] = 0u;
        }
      }
    }
  }
}

// One staged chunk: per 16-row K-tile, one MMA into a fresh FP32
// partial (mode 1: a second MMA of the lo * 2^11 plane into its own partial, added back at 2^-11), folded
// with that tile's per-token exponent into the (v, e) accumulator (a zero partial is a no-op).
// Alias-safe 4-byte packed pair load inside one activation row (col is even and < STRIDE_U16; union
// and STRIDE_U16 = 520 halves guarantee 4-byte alignment so nvcc lowers the copy to one LDS.32).
__device__ __forceinline__ uint32_t load_u16x2_smem(const uint16_t (&row)[STRIDE_U16],
                                                    uint32_t col) {
  uint32_t packed = 0u;
  std::memcpy(&packed, &row[col], sizeof(packed));
  return packed;
}

template <uint32_t RATE_N, int MODE>
__device__ __forceinline__ void mma_chunk_v2(const uint32_t* __restrict__ wp, size_t row_stride_w,
                                             const StqLaneAddr<RATE_N>& addr,
                                             const SmemV2<MODE>& sm, uint32_t hb_cnt, uint32_t lane,
                                             AccV2& acc) {
  const uint32_t k0 = (lane & 3u) * 2u;
  const uint32_t x_row = lane >> 2u;
  const uint32_t n_tiles = hb_cnt * smv2::HBLK_TILES;
#pragma unroll 1
  for (uint32_t tkl = 0u; tkl < n_tiles; ++tkl) {
    float cc0 = 0.0f, cc1 = 0.0f, cc2 = 0.0f, cc3 = 0.0f;
    uint32_t r01, r23, r45, r67;
    stq_decode_tile_h2<RATE_N>(wp, addr, r01, r23, r45, r67);
    wp += row_stride_w;
    const uint32_t x_col =
        tkl * 16u + (lane & 3u) * 2u;  // conflict-free (see `STRIDE_U16` / `x_lds_word`)
    const uint32_t b0 = load_u16x2_smem(sm.u.x[0][x_row], x_col);
    const uint32_t b1 = load_u16x2_smem(sm.u.x[0][x_row], x_col + 8u);
    pv2::mma_m16n8k16_f32acc(cc0, cc1, cc2, cc3, r01, r45, r23, r67, b0, b1);
    if constexpr (MODE == smv2::MODE_HILO) {
      float lc0 = 0.0f, lc1 = 0.0f, lc2 = 0.0f, lc3 = 0.0f;
      const uint32_t l0 = load_u16x2_smem(sm.u.x[smv2::planes(MODE) - 1u][x_row], x_col);
      const uint32_t l1 = load_u16x2_smem(sm.u.x[smv2::planes(MODE) - 1u][x_row], x_col + 8u);
      pv2::mma_m16n8k16_f32acc(lc0, lc1, lc2, lc3, r01, r45, r23, r67, l0, l1);
      cc0 += lc0 * smv2::LO_UNLIFT;
      cc1 += lc1 * smv2::LO_UNLIFT;
      cc2 += lc2 * smv2::LO_UNLIFT;
      cc3 += lc3 * smv2::LO_UNLIFT;
    }
    const float e0 = sm.sc[tkl][k0];
    const float e1 = sm.sc[tkl][k0 + 1u];
    smv2::xf_fold(acc.v[0], acc.e[0], cc0, e0);
    smv2::xf_fold(acc.v[2], acc.e[2], cc2, e0);
    smv2::xf_fold(acc.v[1], acc.e[1], cc1, e1);
    smv2::xf_fold(acc.v[3], acc.e[3], cc3, e1);
  }
}

// K-loop over this split's chunk range [split * cps, min((split + 1) * cps, n_chunks)): stage, MMA.
template <uint32_t RATE_N, int MODE>
__device__ __forceinline__ void kloop_v2(const uint32_t* __restrict__ trellis_u32,
                                         const float* __restrict__ x_src,
                                         const uint32_t* __restrict__ s_toks,
                                         const uint16_t* __restrict__ suh_f16, SmemV2<MODE>& sm,
                                         uint32_t m_cnt, uint32_t K, uint32_t N, uint32_t n_blk,
                                         uint32_t split, uint32_t split_k, uint32_t warp_id,
                                         uint32_t lane, AccV2& acc) {
  constexpr uint32_t W = RATE_N >> 1u;
  const uint32_t n_tiles_n = N >> 4u;
  const uint32_t t_n = n_blk * 8u + warp_id;
  const size_t row_stride_w = static_cast<size_t>(n_tiles_n) * W;
  const StqLaneAddr<RATE_N> addr = make_stq_lane_addr<RATE_N>(lane);
  const uint32_t hblk_total = K >> 7u;
  const uint32_t nch = smv2::num_chunks(K);
  const uint32_t cps = smv2::chunks_per_split(K, split_k);
  const uint32_t c_beg = split * cps;
  const uint32_t c_end = (c_beg + cps < nch) ? (c_beg + cps) : nch;
  for (uint32_t c = c_beg; c < c_end; ++c) {
    const uint32_t hb0 = c * CHUNK_HBLK;
    const uint32_t hb_cnt = (hb0 + CHUNK_HBLK <= hblk_total) ? CHUNK_HBLK : (hblk_total - hb0);
    load_x_xf<MODE>(x_src, s_toks, suh_f16, sm, m_cnt, K, hb0, hb_cnt, warp_id, lane);
    __syncthreads();
    const uint32_t* wp = trellis_u32 + (static_cast<size_t>(hb0 * 8u) * n_tiles_n + t_n) * W;
    mma_chunk_v2<RATE_N, MODE>(wp, row_stride_w, addr, sm, hb_cnt, lane, acc);
    __syncthreads();
  }
}

// Split-K epilogue. split_k == 1: scatter the (v, e) accumulator into `sm.u.out`. split_k > 1: store
// the (v, e) partials for (group, split), fence, count arrivals; only the last-arriving CTA continues,
// folds splits 0..split_k-1 in fixed ascending order with `xf_fold` (bit-identical for any arrival
// order), and resets `ctrs[group]` to 0 for the next launch / graph replay. Returns false for
// non-final CTAs.
template <int MODE>
__device__ __forceinline__ bool finish_split_v2(AccV2& acc, uint32_t split, uint32_t split_k,
                                                float* __restrict__ ws, uint32_t* __restrict__ ctrs,
                                                size_t group, SmemV2<MODE>& sm, uint32_t tid,
                                                uint32_t warp_id, uint32_t lane) {
  const uint32_t c0 = (lane & 3u) * 2u;
  const uint32_t n0 = warp_id * 16u + (lane >> 2u);
  const uint32_t idx[4] = {c0 * BLK_COLS + n0, (c0 + 1u) * BLK_COLS + n0, c0 * BLK_COLS + n0 + 8u,
                           (c0 + 1u) * BLK_COLS + n0 + 8u};
  if (split_k > 1u) {
    float* part = ws + group * split_k * PART_STRIDE;
    float* mine = part + static_cast<size_t>(split) * PART_STRIDE;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
      mine[idx[j]] = acc.v[j];
      mine[PART_FLOATS + idx[j]] = acc.e[j];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) sm.last = (atomicAdd(ctrs + group, 1u) == split_k - 1u) ? 1u : 0u;
    __syncthreads();
    if (sm.last == 0u) return false;
    __threadfence();
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
      acc.v[j] = 0.0f;
      acc.e[j] = smv2::EXP_ZERO;
    }
    for (uint32_t s = 0u; s < split_k; ++s) {
      const float* p = part + static_cast<size_t>(s) * PART_STRIDE;
#pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        smv2::xf_fold(acc.v[j], acc.e[j], __ldcg(p + idx[j]), __ldcg(p + PART_FLOATS + idx[j]));
      }
    }
    if (tid == 0u) ctrs[group] = 0u;
  }
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {  // smem rows are OUT_STRIDE apart (conflict-free scatter)
    const uint32_t tok = c0 + (j & 1u);
    const uint32_t col = n0 + ((j & 2u) << 2u);
    sm.u.out.v[tok][col] = acc.v[j];
    sm.u.out.e[tok][col] = acc.e[j];
  }
  __syncthreads();
  return true;
}

// Output for token row `row` (warp-owned), 4 cols per lane at +0/+32/+64/+96: output H128 directly on the
// row's 128 normalized (v, e) entries (`stq_h128_warp_xf`, no row alignment, so no shared exponent
// under- or overflows across scales), then each lane's own x4096 * svh * 2^e (`out_value`). Each
// butterfly add still rounds to a 24-bit FP32 mantissa: [2^32, 1, -2^32] loses the 1 as in FP32.
template <int MODE>
__device__ __forceinline__ F32x4 out_row_h128_svh(const SmemV2<MODE>& sm,
                                                  const uint16_t* __restrict__ svh_f16,
                                                  uint32_t col0, uint32_t row, uint32_t lane) {
  float v[4], e[4];
#pragma unroll
  for (uint32_t q = 0u; q < 4u; ++q) {
    v[q] = sm.u.out.v[row][lane + 32u * q];
    e[q] = sm.u.out.e[row][lane + 32u * q];
  }
  stq_h128_warp_xf(v, e, lane);
  F32x4 r;
  r.x = smv2::out_value(v[0], ld_f16_ro(svh_f16 + col0 + lane), e[0]);
  r.y = smv2::out_value(v[1], ld_f16_ro(svh_f16 + col0 + lane + 32u), e[1]);
  r.z = smv2::out_value(v[2], ld_f16_ro(svh_f16 + col0 + lane + 64u), e[2]);
  r.w = smv2::out_value(v[3], ld_f16_ro(svh_f16 + col0 + lane + 96u), e[3]);
  return r;
}

// Batched dense (P <= 4 projections sharing x_m; dense = P == 1). Grid: (total_n_blks, split_k).
template <uint32_t RATE_N, int MODE>
__global__ __launch_bounds__(256, 3) void k_smv2_batched_dense(const float* __restrict__ x_m,
                                                               BatchedDenseDesc desc, uint32_t M,
                                                               uint32_t K, uint32_t split_k,
                                                               float* __restrict__ ws,
                                                               uint32_t* __restrict__ ctrs) {
  const uint32_t g_blk = blockIdx.x;
  const uint32_t split = blockIdx.y;
  if (M == 0u || M > M_TILE) return;
  uint32_t p = 0u;
  uint32_t local_blk = g_blk;
#pragma unroll
  for (uint32_t q = 1u; q < MAX_BATCH_PROJS; ++q) {
    if (desc.n_projs > q && g_blk >= desc.blk_offsets[q]) {
      p = q;
      local_blk = g_blk - desc.blk_offsets[q];
    }
  }
  const uint32_t N = desc.n_cols[p];
  const uint32_t col0 = local_blk * BLK_COLS;
  if (col0 >= N) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ SmemV2<MODE> sm;
  AccV2 acc = {{0.0f, 0.0f, 0.0f, 0.0f},
               {smv2::EXP_ZERO, smv2::EXP_ZERO, smv2::EXP_ZERO, smv2::EXP_ZERO}};
  kloop_v2<RATE_N, MODE>(desc.trellis_p[p], x_m, nullptr, desc.suh_p[p], sm, M, K, N, local_blk,
                         split, split_k, warp_id, lane, acc);
  if (!finish_split_v2<MODE>(acc, split, split_k, ws, ctrs, g_blk, sm, tid, warp_id, lane)) {
    return;
  }
  if (warp_id < M) {
    const F32x4 r = out_row_h128_svh<MODE>(sm, desc.svh_p[p], col0, warp_id, lane);
    float* dst = desc.y_out_p[p] + static_cast<size_t>(warp_id) * N + col0;
    dst[lane] = r.x;
    dst[lane + 32u] = r.y;
    dst[lane + 64u] = r.z;
    dst[lane + 96u] = r.w;
  }
}

template <int MODE>
__device__ __forceinline__ void moe_kloop_dispatch_v2(
    int32_t rate_n, const uint32_t* __restrict__ tr, const float* __restrict__ x_src,
    const uint32_t* __restrict__ s_toks, const uint16_t* __restrict__ suh, SmemV2<MODE>& sm,
    uint32_t m_cnt, uint32_t K, uint32_t N, uint32_t n_blk, uint32_t split, uint32_t split_k,
    uint32_t warp_id, uint32_t lane, AccV2& acc) {
  switch (rate_n) {
#define SMV2_MOE_CASE(R)                                                                          \
  case R:                                                                                         \
    kloop_v2<R##u, MODE>(tr, x_src, s_toks, suh, sm, m_cnt, K, N, n_blk, split, split_k, warp_id, \
                         lane, acc);                                                              \
    break;
    TRELLIS_FOR_EACH_STQ_RATE(SMV2_MOE_CASE)
#undef SMV2_MOE_CASE
    default:
      break;
  }
}

// MoE gate/up per unique expert u. Grid: (I / 128, max_u, 2 * split_k); z < split_k -> gate.
template <int MODE>
__global__ __launch_bounds__(256, 3) void k_smv2_moe_gate_up(
    const float* __restrict__ xm_f, const uint32_t* __restrict__ d_u_count,
    const int32_t* __restrict__ u_eids, const uint32_t* __restrict__ u_tok_mask,
    const int32_t* __restrict__ gate_rates, const int64_t* __restrict__ gate_tr_p,
    const int64_t* __restrict__ gate_suh_p, const int64_t* __restrict__ gate_svh_p,
    const int32_t* __restrict__ up_rates, const int64_t* __restrict__ up_tr_p,
    const int64_t* __restrict__ up_suh_p, const int64_t* __restrict__ up_svh_p,
    float* __restrict__ y_gate_u, float* __restrict__ y_up_u, uint32_t D, uint32_t I,
    uint32_t m_stride, uint32_t split_k, float* __restrict__ ws, uint32_t* __restrict__ ctrs) {
  const uint32_t u = blockIdx.y;
  if (u >= d_u_count[0]) return;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t col0 = n_blk * BLK_COLS;
  if (col0 >= I) return;
  const bool is_up = (blockIdx.z >= split_k);
  const uint32_t split = blockIdx.z - (is_up ? split_k : 0u);
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ uint32_t s_toks[M_TILE];
  __shared__ uint32_t s_mcnt;
  if (tid == 0u) {
    const uint32_t mask = u_tok_mask[u];
    uint32_t cnt = 0u;
    for (uint32_t t = 0u; t < m_stride; ++t) {
      if ((mask & (1u << t)) != 0u) s_toks[cnt++] = t;
    }
    s_mcnt = cnt;
  }
  __syncthreads();
  const uint32_t m_cnt = s_mcnt;
  if (m_cnt == 0u) return;

  const int32_t eid = u_eids[u];
  const int32_t rate_n = is_up ? up_rates[eid] : gate_rates[eid];
  const uint32_t* tr = reinterpret_cast<const uint32_t*>(is_up ? up_tr_p[eid] : gate_tr_p[eid]);
  const uint16_t* suh = reinterpret_cast<const uint16_t*>(is_up ? up_suh_p[eid] : gate_suh_p[eid]);
  const uint16_t* svh = reinterpret_cast<const uint16_t*>(is_up ? up_svh_p[eid] : gate_svh_p[eid]);

  __shared__ SmemV2<MODE> sm;
  AccV2 acc = {{0.0f, 0.0f, 0.0f, 0.0f},
               {smv2::EXP_ZERO, smv2::EXP_ZERO, smv2::EXP_ZERO, smv2::EXP_ZERO}};
  moe_kloop_dispatch_v2<MODE>(rate_n, tr, xm_f, s_toks, suh, sm, m_cnt, D, I, n_blk, split, split_k,
                              warp_id, lane, acc);
  const size_t group = (static_cast<size_t>(u) * 2u + (is_up ? 1u : 0u)) * (I >> 7u) + n_blk;
  if (!finish_split_v2<MODE>(acc, split, split_k, ws, ctrs, group, sm, tid, warp_id, lane)) {
    return;
  }
  if (warp_id < m_cnt) {
    const F32x4 r = out_row_h128_svh<MODE>(sm, svh, col0, warp_id, lane);
    float* dst =
        (is_up ? y_up_u : y_gate_u) + (static_cast<size_t>(u) * m_stride + warp_id) * I + col0;
    dst[lane] = r.x;
    dst[lane + 32u] = r.y;
    dst[lane + 64u] = r.z;
    dst[lane + 96u] = r.w;
  }
}

// MoE down per unique expert u -> weighted `y_dn_slots[t, slot, D]`. Grid: (D / 128, max_u, split_k).
template <int MODE>
__global__ __launch_bounds__(256, 3) void k_smv2_moe_down(
    const float* __restrict__ down_x_u, const uint32_t* __restrict__ d_u_count,
    const int32_t* __restrict__ u_eids, const uint32_t* __restrict__ u_tok_mask,
    const float* __restrict__ u_tok_wt, const int32_t* __restrict__ u_tok_slot,
    const int32_t* __restrict__ down_rates, const int64_t* __restrict__ down_tr_p,
    const int64_t* __restrict__ down_suh_p, const int64_t* __restrict__ down_svh_p,
    float* __restrict__ y_dn_slots, uint32_t D, uint32_t I, uint32_t topk_total, uint32_t m_stride,
    uint32_t split_k, float* __restrict__ ws, uint32_t* __restrict__ ctrs) {
  const uint32_t u = blockIdx.y;
  if (u >= d_u_count[0]) return;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t col0 = n_blk * BLK_COLS;
  if (col0 >= D) return;
  const uint32_t split = blockIdx.z;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;

  __shared__ uint32_t s_dst_tok[M_TILE];
  __shared__ uint32_t s_dst_slot[M_TILE];
  __shared__ float s_dst_wt[M_TILE];
  __shared__ uint32_t s_mcnt;
  if (tid == 0u) {
    const uint32_t mask = u_tok_mask[u];
    uint32_t cnt = 0u;
    for (uint32_t t = 0u; t < m_stride; ++t) {
      if ((mask & (1u << t)) != 0u) {
        s_dst_tok[cnt] = t;
        s_dst_slot[cnt] = static_cast<uint32_t>(u_tok_slot[u * m_stride + t]);
        s_dst_wt[cnt] = u_tok_wt[u * m_stride + t];
        ++cnt;
      }
    }
    s_mcnt = cnt;
  }
  __syncthreads();
  const uint32_t m_cnt = s_mcnt;
  if (m_cnt == 0u) return;

  const int32_t eid = u_eids[u];
  const uint32_t* tr = reinterpret_cast<const uint32_t*>(down_tr_p[eid]);
  const uint16_t* suh = reinterpret_cast<const uint16_t*>(down_suh_p[eid]);
  const uint16_t* svh = reinterpret_cast<const uint16_t*>(down_svh_p[eid]);

  __shared__ SmemV2<MODE> sm;
  const float* x_u = down_x_u + static_cast<size_t>(u) * m_stride * I;
  AccV2 acc = {{0.0f, 0.0f, 0.0f, 0.0f},
               {smv2::EXP_ZERO, smv2::EXP_ZERO, smv2::EXP_ZERO, smv2::EXP_ZERO}};
  moe_kloop_dispatch_v2<MODE>(down_rates[eid], tr, x_u, nullptr, suh, sm, m_cnt, I, D, n_blk, split,
                              split_k, warp_id, lane, acc);
  const size_t group = static_cast<size_t>(u) * (D >> 7u) + n_blk;
  if (!finish_split_v2<MODE>(acc, split, split_k, ws, ctrs, group, sm, tid, warp_id, lane)) {
    return;
  }
  if (warp_id < m_cnt) {
    const F32x4 r = out_row_h128_svh<MODE>(sm, svh, col0, warp_id, lane);
    const float wt = s_dst_wt[warp_id];
    float* dst = y_dn_slots +
                 (static_cast<size_t>(s_dst_tok[warp_id]) * topk_total + s_dst_slot[warp_id]) * D +
                 col0;
    dst[lane] = r.x * wt;
    dst[lane + 32u] = r.y * wt;
    dst[lane + 64u] = r.z * wt;
    dst[lane + 96u] = r.w * wt;
  }
}

// ---------------------------------------------------------------------------------------------
// Host: env toggle (default 0), capability gate, launchers.
// ---------------------------------------------------------------------------------------------
// sm80 MMA capability of one loaded kernel image on device `dev` (cached per device and image).
cudaError_t probe_image_sm80(int dev, const void* kernel_ptr, std::atomic<int> (&cache)[64],
                             bool* out_ok) {
  const int err = pv2::probe_sm80_mma_impl(
      dev, cache,
      [](int d, int* major) -> int {
        return static_cast<int>(
            cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, d));
      },
      [kernel_ptr](int* ptx_ver, int* bin_ver) -> int {
        cudaFuncAttributes fa{};
        const cudaError_t e = cudaFuncGetAttributes(&fa, kernel_ptr);
        if (e != cudaSuccess) return static_cast<int>(e);
        *ptx_ver = fa.ptxVersion;
        *bin_ver = fa.binaryVersion;
        return 0;
      },
      out_ok);
  return static_cast<cudaError_t>(err);
}

template <int MODE>
cudaError_t launch_batched_v2_mode(int rate_n, const float* x_m, const BatchedDenseDesc& desc,
                                   uint32_t M, uint32_t K, uint32_t total_n_blks, uint32_t split_k,
                                   float* ws, uint32_t* ctrs, cudaStream_t stream) {
  const dim3 grd(total_n_blks, split_k, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
#define SMV2_BATCH_CASE(R)                                                                         \
  case R:                                                                                          \
    k_smv2_batched_dense<R##u, MODE><<<grd, blk, 0, stream>>>(x_m, desc, M, K, split_k, ws, ctrs); \
    break;
    TRELLIS_FOR_EACH_STQ_RATE(SMV2_BATCH_CASE)
#undef SMV2_BATCH_CASE
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

}  // namespace

// `env_mode`: the calling engine's ERALLM_CUDA_SMALLM_V2 (`kernel_env.smallm_v2`; withdrawn at init, so 0). No env
// read here; an out-of-range mode is cudaErrorInvalidValue before any CUDA call.
cudaError_t trellis_smallm_path(int env_mode, int* out_path) {
  if (out_path == nullptr || env_mode < smv2::MODE_OFF || env_mode > smv2::MODE_SINGLE)
    return cudaErrorInvalidValue;
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  static std::atomic<int> v1_cache[64];
  static std::atomic<int> v2_cache[64];
  bool v1_ok = false, v2_ok = false, v2_probed = false;
  const int rc = smv2::smallm_path_probe(
      env_mode,
      [dev](bool* ok) {
        return static_cast<int>(
            probe_image_sm80(dev, trellis_smallm_v1_kernel_ptr(), v1_cache, ok));
      },
      [dev](bool* ok) {
        return static_cast<int>(probe_image_sm80(
            dev, reinterpret_cast<const void*>(k_smv2_batched_dense<64u, smv2::MODE_HILO>),
            v2_cache, ok));
      },
      v1_ok, v2_ok, v2_probed, *out_path);
  if (rc == smv2::PATH_UNSUPPORTED) {
    std::fprintf(stderr,
                 "[erallm-cuda] small-M verify (ERALLM_CUDA_SMALLM_V2=%d) needs an sm80+ GPU and "
                 "sm80+ kernel "
                 "images (device %d: v1 %s, v2 %s); no fallback\n",
                 env_mode, dev, v1_ok ? "ok" : "unsupported",
                 !smv2::is_v2_mode(env_mode)
                     ? "unused"
                     : (!v2_probed ? "not probed" : (v2_ok ? "ok" : "unsupported")));
    return cudaErrorUnsupportedPtxVersion;
  }
  return static_cast<cudaError_t>(rc);
}

cudaError_t launch_trellis_batched_dense_smallm_v2(const smv2::Ws& w, int rate_n, const float* x_m,
                                                   const BatchedDenseDesc& desc, uint32_t M,
                                                   uint32_t K, cudaStream_t stream) {
  // Full descriptor check before EITHER dispatch (v1 forward or v2): shape, cumulative block offsets,
  // non-null aligned pointers per projection (`smallm_check::batched_desc_ok`).
  if (!smallm_check::batched_desc_ok(x_m, desc, M, K)) return cudaErrorInvalidValue;
  if (w.mode == smv2::MODE_OFF)
    return launch_trellis_batched_dense_smallm(rate_n, x_m, desc, M, K, stream);
  if (!smv2::is_v2_mode(w.mode)) return cudaErrorInvalidValue;
  const uint32_t total_n_blks = desc.blk_offsets[desc.n_projs];
  const uint32_t sk = smv2::plan_split_k(w, total_n_blks, total_n_blks, K);
  if (!smallm_check::split_ws_ok(sk, w.ws, w.ctrs)) return cudaErrorInvalidValue;
  return (w.mode == smv2::MODE_HILO)
             ? launch_batched_v2_mode<smv2::MODE_HILO>(rate_n, x_m, desc, M, K, total_n_blks, sk,
                                                       w.ws, w.ctrs, stream)
             : launch_batched_v2_mode<smv2::MODE_SINGLE>(rate_n, x_m, desc, M, K, total_n_blks, sk,
                                                         w.ws, w.ctrs, stream);
}

cudaError_t launch_trellis_dense_smallm_v2(const smv2::Ws& w, int rate_n, const float* x_m,
                                           const uint32_t* trellis_u32, const uint16_t* suh_f16,
                                           const uint16_t* svh_f16, float* y_out_m, uint32_t M,
                                           uint32_t K, uint32_t N, cudaStream_t stream) {
  if (!smallm_check::dense_shape_ok(x_m, M, K) ||
      !smallm_check::proj_ok(N, trellis_u32, suh_f16, svh_f16, y_out_m)) {
    return cudaErrorInvalidValue;
  }
  if (w.mode == smv2::MODE_OFF) {
    return launch_trellis_dense_smallm(rate_n, x_m, trellis_u32, suh_f16, svh_f16, y_out_m, M, K, N,
                                       stream);
  }
  BatchedDenseDesc desc{};
  desc.n_projs = 1u;
  desc.blk_offsets[0] = 0u;
  desc.blk_offsets[1] = N >> 7u;
  desc.n_cols[0] = N;
  desc.trellis_p[0] = trellis_u32;
  desc.suh_p[0] = suh_f16;
  desc.svh_p[0] = svh_f16;
  desc.y_out_p[0] = y_out_m;
  return launch_trellis_batched_dense_smallm_v2(w, rate_n, x_m, desc, M, K, stream);
}

cudaError_t launch_trellis_moe_smallm_v2(
    const smv2::Ws& w, const float* xm_f, const int32_t* topk_ids_m, const float* topk_wts_m,
    const int32_t* gate_rates, const int64_t* gate_tr_p, const int64_t* gate_suh_p,
    const int64_t* gate_svh_p, const int32_t* up_rates, const int64_t* up_tr_p,
    const int64_t* up_suh_p, const int64_t* up_svh_p, const int32_t* down_rates,
    const int64_t* down_tr_p, const int64_t* down_suh_p, const int64_t* down_svh_p,
    uint32_t* d_u_count, int32_t* u_eids, uint32_t* u_tok_mask, float* u_tok_wt,
    int32_t* u_tok_slot, float* y_gate_u, float* y_up_u, float* down_x_u, float* y_dn_slots,
    float* moe_out_m, uint32_t M, uint32_t D, uint32_t I, uint32_t ne, uint32_t topk_total,
    uint32_t m_stride, uint32_t max_u, cudaStream_t stream) {
  if (w.mode == smv2::MODE_OFF) {
    return launch_trellis_moe_smallm(
        xm_f, topk_ids_m, topk_wts_m, gate_rates, gate_tr_p, gate_suh_p, gate_svh_p, up_rates,
        up_tr_p, up_suh_p, up_svh_p, down_rates, down_tr_p, down_suh_p, down_svh_p, d_u_count,
        u_eids, u_tok_mask, u_tok_wt, u_tok_slot, y_gate_u, y_up_u, down_x_u, y_dn_slots, moe_out_m,
        M, D, I, ne, topk_total, m_stride, max_u, stream);
  }
  if (!smv2::is_v2_mode(w.mode)) return cudaErrorInvalidValue;
  if (!smallm_check::moe_args_ok(xm_f, topk_ids_m, topk_wts_m, gate_rates, gate_tr_p, gate_suh_p,
                                 gate_svh_p, up_rates, up_tr_p, up_suh_p, up_svh_p, down_rates,
                                 down_tr_p, down_suh_p, down_svh_p, d_u_count, u_eids, u_tok_mask,
                                 u_tok_wt, u_tok_slot, y_gate_u, y_up_u, down_x_u, y_dn_slots,
                                 moe_out_m, M, D, I, ne, topk_total, m_stride, max_u)) {
    return cudaErrorInvalidValue;
  }
  // Every token routes to topk_total distinct experts, so >= min(topk_total, max_u) are live.
  // Plan and validate both split-K scratch pointers BEFORE launching dedup.
  const uint32_t min_u = (topk_total < max_u) ? topk_total : max_u;
  const uint32_t sk_gu =
      smv2::plan_split_k(w, (I >> 7u) * 2u * min_u, static_cast<size_t>(max_u) * 2u * (I >> 7u), D);
  const uint32_t sk_dn =
      smv2::plan_split_k(w, (D >> 7u) * min_u, static_cast<size_t>(max_u) * (D >> 7u), I);
  if (!smallm_check::split_ws_ok(sk_gu, w.ws, w.ctrs) ||
      !smallm_check::split_ws_ok(sk_dn, w.ws, w.ctrs)) {
    return cudaErrorInvalidValue;
  }
  cudaError_t err = launch_trellis_moe_smallm_dedup(topk_ids_m, topk_wts_m, d_u_count, u_eids,
                                                    u_tok_mask, u_tok_wt, u_tok_slot, M, ne,
                                                    topk_total, m_stride, max_u, stream);
  if (err != cudaSuccess) return err;

  const dim3 grd_gu(I >> 7u, max_u, 2u * sk_gu);
  if (w.mode == smv2::MODE_HILO) {
    k_smv2_moe_gate_up<smv2::MODE_HILO><<<grd_gu, dim3(256u), 0, stream>>>(
        xm_f, d_u_count, u_eids, u_tok_mask, gate_rates, gate_tr_p, gate_suh_p, gate_svh_p,
        up_rates, up_tr_p, up_suh_p, up_svh_p, y_gate_u, y_up_u, D, I, m_stride, sk_gu, w.ws,
        w.ctrs);
  } else {
    k_smv2_moe_gate_up<smv2::MODE_SINGLE><<<grd_gu, dim3(256u), 0, stream>>>(
        xm_f, d_u_count, u_eids, u_tok_mask, gate_rates, gate_tr_p, gate_suh_p, gate_svh_p,
        up_rates, up_tr_p, up_suh_p, up_svh_p, y_gate_u, y_up_u, D, I, m_stride, sk_gu, w.ws,
        w.ctrs);
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  err = launch_trellis_moe_smallm_swiglu(d_u_count, u_tok_mask, y_gate_u, y_up_u, down_x_u, I,
                                         m_stride, max_u, stream);
  if (err != cudaSuccess) return err;

  const dim3 grd_dn(D >> 7u, max_u, sk_dn);
  if (w.mode == smv2::MODE_HILO) {
    k_smv2_moe_down<smv2::MODE_HILO><<<grd_dn, dim3(256u), 0, stream>>>(
        down_x_u, d_u_count, u_eids, u_tok_mask, u_tok_wt, u_tok_slot, down_rates, down_tr_p,
        down_suh_p, down_svh_p, y_dn_slots, D, I, topk_total, m_stride, sk_dn, w.ws, w.ctrs);
  } else {
    k_smv2_moe_down<smv2::MODE_SINGLE><<<grd_dn, dim3(256u), 0, stream>>>(
        down_x_u, d_u_count, u_eids, u_tok_mask, u_tok_wt, u_tok_slot, down_rates, down_tr_p,
        down_suh_p, down_svh_p, y_dn_slots, D, I, topk_total, m_stride, sk_dn, w.ws, w.ctrs);
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  return launch_trellis_moe_smallm_reduce(y_dn_slots, moe_out_m, M, topk_total, D, stream);
}

int smallm_reject_selftest_0gpu() {
  alignas(16) static uint32_t tr[64];
  alignas(16) static uint16_t sv[64];
  alignas(16) static float buf[64];
  alignas(16) static int32_t ids[64];
  alignas(16) static int64_t ptrs[64];
  alignas(16) static uint32_t cnt[64];
  int missed = 0;
  auto expect = [&missed](cudaError_t e) { missed += (e == cudaErrorInvalidValue) ? 0 : 1; };
  // R8-M1 / R9-M1: m_stride = 9 > 8, null topk_ids_m, misaligned expert table, max_u = 65536.
  expect(launch_trellis_moe_smallm_dedup(ids, buf, cnt, ids, cnt, buf, ids, 1u, 256u, 1u, 9u, 1u,
                                         nullptr));
  expect(launch_trellis_moe_smallm_dedup(nullptr, buf, cnt, ids, cnt, buf, ids, 1u, 256u, 1u, 1u,
                                         1u, nullptr));
  expect(launch_trellis_moe_smallm_dedup(ids, buf, cnt, ids, cnt, buf, ids, 1u, 256u, 1u, 1u,
                                         65536u, nullptr));
  const auto* bad_p64 = reinterpret_cast<const int64_t*>(reinterpret_cast<const char*>(ptrs) + 4);
  auto* bad_cnt = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(cnt) + 1);
  auto* bad_ws = reinterpret_cast<float*>(reinterpret_cast<char*>(buf) + 1);
  for (int mode = smv2::MODE_OFF; mode <= smv2::MODE_SINGLE; ++mode) {
    smv2::Ws w;
    w.mode = mode;
    expect(launch_trellis_moe_smallm_v2(
        w, buf, ids, buf, ids, ptrs, ptrs, ptrs, ids, ptrs, ptrs, ptrs, ids, ptrs, ptrs, ptrs, cnt,
        ids, cnt, buf, ids, buf, buf, buf, buf, buf, 1u, 128u, 128u, 256u, 1u, 9u, 1u, nullptr));
    expect(launch_trellis_moe_smallm_v2(w, buf, nullptr, buf, ids, ptrs, ptrs, ptrs, ids, ptrs,
                                        ptrs, ptrs, ids, ptrs, ptrs, ptrs, cnt, ids, cnt, buf, ids,
                                        buf, buf, buf, buf, buf, 1u, 128u, 128u, 256u, 1u, 1u, 1u,
                                        nullptr));
    expect(launch_trellis_moe_smallm_v2(w, buf, ids, buf, ids, bad_p64, ptrs, ptrs, ids, ptrs, ptrs,
                                        ptrs, ids, ptrs, ptrs, ptrs, cnt, ids, cnt, buf, ids, buf,
                                        buf, buf, buf, buf, 1u, 128u, 128u, 256u, 1u, 1u, 1u,
                                        nullptr));
    expect(launch_trellis_moe_smallm_v2(w, buf, ids, buf, ids, ptrs, ptrs, ptrs, ids, ptrs, ptrs,
                                        ptrs, ids, ptrs, ptrs, ptrs, cnt, ids, cnt, buf, ids, buf,
                                        buf, buf, buf, buf, 1u, 128u, 128u, 256u, 1u, 1u, 65536u,
                                        nullptr));
    // R8-M2: n_cols = 1 with offsets {0, 1}; non-cumulative offsets; null / misaligned pointers.
    BatchedDenseDesc d{};
    d.n_projs = 1u;
    d.blk_offsets[1] = 1u;
    d.n_cols[0] = 1u;
    d.trellis_p[0] = tr;
    d.suh_p[0] = sv;
    d.svh_p[0] = sv;
    d.y_out_p[0] = buf;
    expect(launch_trellis_batched_dense_smallm_v2(w, 64, buf, d, 1u, 128u, nullptr));
    d.n_cols[0] = 128u;
    d.blk_offsets[1] = 2u;
    expect(launch_trellis_batched_dense_smallm_v2(w, 64, buf, d, 1u, 128u, nullptr));
    d.blk_offsets[1] = 1u;
    d.trellis_p[0] = nullptr;
    expect(launch_trellis_batched_dense_smallm_v2(w, 64, buf, d, 1u, 128u, nullptr));
    d.trellis_p[0] = reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(tr) + 2);
    expect(launch_trellis_batched_dense_smallm_v2(w, 64, buf, d, 1u, 128u, nullptr));
    expect(
        launch_trellis_dense_smallm_v2(w, 64, buf, nullptr, sv, sv, buf, 1u, 128u, 128u, nullptr));
    expect(launch_trellis_dense_smallm_v2(
        w, 64, buf, tr, sv, sv, reinterpret_cast<float*>(reinterpret_cast<char*>(buf) + 2), 1u,
        128u, 128u, nullptr));
    expect(launch_trellis_dense_smallm_v2(w, 64, buf, tr, sv, sv, buf, 1u, 128u, 1u, nullptr));
    // R9-M2: misaligned split-K `ctrs` or `ws` rejected before launch (dense K=1024, MoE sk_gu / sk_dn).
    if (smv2::is_v2_mode(mode)) {
      d.trellis_p[0] = tr;
      smv2::Ws wc = w;
      wc.ws = buf;
      wc.ctrs = bad_cnt;
      wc.ws_floats = smv2::WS_FLOATS;
      wc.ctr_slots = smv2::CTR_SLOTS;
      expect(launch_trellis_batched_dense_smallm_v2(wc, 64, buf, d, 1u, 1024u, nullptr));
      expect(launch_trellis_moe_smallm_v2(wc, buf, ids, buf, ids, ptrs, ptrs, ptrs, ids, ptrs, ptrs,
                                          ptrs, ids, ptrs, ptrs, ptrs, cnt, ids, cnt, buf, ids, buf,
                                          buf, buf, buf, buf, 1u, 1024u, 128u, 256u, 1u, 1u, 1u,
                                          nullptr));
      expect(launch_trellis_moe_smallm_v2(wc, buf, ids, buf, ids, ptrs, ptrs, ptrs, ids, ptrs, ptrs,
                                          ptrs, ids, ptrs, ptrs, ptrs, cnt, ids, cnt, buf, ids, buf,
                                          buf, buf, buf, buf, 1u, 128u, 1024u, 256u, 1u, 1u, 1u,
                                          nullptr));
      wc.ws = bad_ws;
      wc.ctrs = cnt;
      expect(launch_trellis_batched_dense_smallm_v2(wc, 64, buf, d, 1u, 1024u, nullptr));
      expect(launch_trellis_moe_smallm_v2(wc, buf, ids, buf, ids, ptrs, ptrs, ptrs, ids, ptrs, ptrs,
                                          ptrs, ids, ptrs, ptrs, ptrs, cnt, ids, cnt, buf, ids, buf,
                                          buf, buf, buf, buf, 1u, 1024u, 128u, 256u, 1u, 1u, 1u,
                                          nullptr));
    }
  }
  return missed;
}

}  // namespace trellis
