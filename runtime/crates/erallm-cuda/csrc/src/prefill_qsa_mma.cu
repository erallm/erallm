// Wave 6B GQA-shared BF16 Tensor-Core (mma.m16n8k16, FP32 accumulation) QSA prefill SDPA for hd == 256.
// Grid: (16-row query blocks, nkv * gqa / hpb), Block: 64 * hpb threads (2 warps per query head).
// Each CTA stages Q of its hpb heads once, then streams 16-cell K / V tiles (cp.async, XOR-swizzled 512-B rows,
// ldmatrix fragments) shared by all hpb heads. Warp (head, half) computes the Q@K^T partial over head dims
// [128 half, +128), swaps it with its partner through smem, runs the online softmax in registers (both warps
// of a head hold identical m / l / P) and accumulates O over output dims [128 half, +128).
// Bit-identity: per (query, head) the same tiles, mma chains (two 8-step 128-dim halves from 0), softmax
// trees (16-key max / sum butterflies reproduced by in-thread + quad shuffles) and rescale-then-mma order as
// the per-head kernels this replaces (see qsa_prefill_gqa.h). Launched only on SM80+ images and devices.
// Numeric contract (FlashAttention-style finite-range BF16 Tensor-Core attention, both modes):
// - Q, K, V are finite normal-range BF16: each element is 0 or |Q|, |K| in [2^-126, 2^58] (each 128-wide
//   half dot <= 2^123 < FLT_MAX), |V| in [2^-126, 2^95], scores not extreme. sm_80 / sm_89 BF16 mma.sync
//   flushes subnormal operands to zero, so subnormal Q / K / V (and P planes) contribute 0, unlike the
//   exact scalar FP32 kernel (`k_qsa_prefill_sdpa_bf16_hd256`, the ERALLM_CUDA_QSA_V2=0 sparse path).
// - Union: masked keys and -inf scores get p = 0; an all-masked row keeps l = 0 and writes 0; l sums
//   exactly P_hi + P_lo (~16 mantissa bits per weight) so numerator and denominator match.
// - No scalar replay, no non-finite scan: inputs outside the contract propagate as IEEE inf / NaN.
// clang-format off
#include "erallm_internal.h"
#include "q4_device_math.cuh"
#include "qsa_prefill_gqa.h"
#include "qsa_v2_kernels.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
// clang-format on

namespace q4qsa2 {
using namespace q4math;

namespace {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// Byte offset of 16-byte chunk `ch` (0..31) of row `r` in a swizzled [rows][512 B] tile (conflict-free ldmatrix).
__device__ __forceinline__ uint32_t swz(uint32_t r, uint32_t ch) {
  return r * 512u + ((ch ^ (r & 7u)) << 4u);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
               "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void cp_async_wait1() {
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                        uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                          uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ uint32_t pack_bf16(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}
// Quad (4-lane) reductions of the 16-key butterflies: lane tg holds keys {2tg, 2tg+1, 8+2tg, 9+2tg}.
// Sum tree of `p_sum += shfl_xor(8 / 4 / 2 / 1)` over keys 0..15: a_k = x_k + x_{k+8} (in-thread),
// b = a + a^(lane ^ 2), c = b + b^(lane ^ 1), d = c_even + c_odd (float add is commutative, so every
// lane of the reference butterfly holds the same bits and this reproduces lane 0 exactly).
__device__ __forceinline__ float key16_sum(float x0, float x1, float x8, float x9) {
  float ae = x0 + x8, ao = x1 + x9;
  ae += __shfl_xor_sync(0xFFFFFFFFu, ae, 2);
  ao += __shfl_xor_sync(0xFFFFFFFFu, ao, 2);
  ae += __shfl_xor_sync(0xFFFFFFFFu, ae, 1);
  ao += __shfl_xor_sync(0xFFFFFFFFu, ao, 1);
  return ae + ao;
}
#endif

}  // namespace

// Union build. Grid: nb query blocks of the sparse suffix, Block: 256. Output (block b of the batch):
// n[b] = #pools selected by any row, pool[b][0..n) strictly ascending, mask[b][i] = rows selecting pool[b][i]
// (exactly the warp-0 16-way min-merge order and `ballot(val == mn)` masks of the per-head union kernel).
__global__ __launch_bounds__(256, 2) void k_qsa_prefill_union_build(
    const int32_t* __restrict__ sel, uint32_t* __restrict__ u_n, uint32_t* __restrict__ u_pool,
    uint32_t* __restrict__ u_mask, uint32_t T, uint32_t pos0, uint32_t qb0, uint32_t top_m,
    uint32_t kpool, uint32_t stride) {
  __shared__ uint32_t s_bits[kUnionChunkPools];
  __shared__ uint32_t s_w[8];
  const uint32_t b = blockIdx.x;
  const uint32_t q_start = (qb0 + b) * 16u;
  if (q_start >= T) return;
  const uint32_t q_len = (T - q_start < 16u) ? (T - q_start) : 16u;
  const uint64_t n_hi = union_build_n_hi(pos0, q_start, q_len, kpool);  // 64-bit: no u32 wrap
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
  uint32_t* out_pool = u_pool + static_cast<size_t>(b) * stride;
  uint32_t* out_mask = u_mask + static_cast<size_t>(b) * stride;
  const uint64_t n_ent = union_sel_entries(q_len, top_m);  // 64-bit: no q_len * top_m wrap
  const int32_t* rows = sel + static_cast<size_t>(q_start) * top_m;
  uint32_t total = 0u;  // block-uniform
  for (uint64_t base = 0ull; base < n_hi; base += kUnionChunkPools) {
    for (uint32_t i = tid; i < kUnionChunkPools; i += 256u) s_bits[i] = 0u;
    __syncthreads();
    for (uint64_t e = tid; e < n_ent; e += 256u) {
      const UnionSelIdx ix = union_sel_index(e, top_m);
      const uint64_t p = union_chunk_slot(__ldg(rows + union_sel_offset(ix, top_m)), base);
      if (p < kUnionChunkPools) atomicOr(&s_bits[static_cast<uint32_t>(p)], 1u << ix.r);
    }
    __syncthreads();
    const uint64_t left = n_hi - base;
    const uint32_t span =
        (left < kUnionChunkPools) ? static_cast<uint32_t>(left) : kUnionChunkPools;
    for (uint32_t r0 = 0u; r0 < span; r0 += 256u) {
      const uint32_t e = r0 + tid;
      const uint32_t v = (e < span) ? s_bits[e] : 0u;
      const uint32_t ball = __ballot_sync(0xFFFFFFFFu, v != 0u);
      if (lane == 0u) s_w[warp] = static_cast<uint32_t>(__popc(ball));
      __syncthreads();
      uint32_t before = 0u, tot = 0u;
#pragma unroll
      for (uint32_t w = 0u; w < 8u; ++w) {
        before += (w < warp) ? s_w[w] : 0u;
        tot += s_w[w];
      }
      if (v != 0u) {
        const uint32_t idx =
            total + before + static_cast<uint32_t>(__popc(ball & ((1u << lane) - 1u)));
        out_pool[idx] = static_cast<uint32_t>(base + e);  // < n_hi <= INT32_MAX (host guard)
        out_mask[idx] = v;
      }
      total += tot;
      __syncthreads();
    }
  }
  if (tid == 0u) u_n[b] = total;
}

// kUnion = false: dense causal rows (pos0 + T <= budget), keys [0, pos0 + q_start + q_len) in 16-key tiles,
//   score (h0 + h1) * 1/16, m0 = -1e38, one BF16 P plane (bit-identical to the pre-6B dense kernel).
// kUnion = true: sparse rows, union cell stream from `k_qsa_prefill_union_build`, score h0/16 + h1/16, osm_*
//   online softmax, P = hi + lo BF16 planes (bit-identical to the pre-6B per-head union kernel).
template <bool kUnion>
__global__ __launch_bounds__(512, 1) void k_qsa_prefill_gqa_mma_hd256(
    const uint16_t* __restrict__ q_rot, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, const float* __restrict__ qp_gate,
    float* __restrict__ o_flat, const uint32_t* __restrict__ u_n,
    const uint32_t* __restrict__ u_pool, const uint32_t* __restrict__ u_mask, uint32_t u_stride,
    uint32_t qb0, uint32_t T, uint32_t pos0, uint32_t nq, uint32_t nkv, uint32_t hpb,
    uint32_t kpool) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t n_qb = (T + 15u) / 16u;
  // Longest blocks first: dense work grows with qb; union batch slot `bx` = `union_lpt_slot` (later qb first).
  const uint32_t bx = kUnion ? union_lpt_slot(gridDim.x, blockIdx.x) : 0u;
  const uint32_t qb = kUnion ? (qb0 + bx) : (n_qb - 1u - blockIdx.x);
  const uint32_t q_start = qb * 16u;
  if (q_start >= T) return;
  const uint32_t q_len = (T - q_start < 16u) ? (T - q_start) : 16u;
  const uint32_t gqa = nq / nkv;
  const uint32_t kh = blockIdx.y / (gqa / hpb);
  const uint32_t h0 = kh * gqa + (blockIdx.y % (gqa / hpb)) * hpb;
  const uint32_t tid = threadIdx.x, nthr = hpb * 64u;
  const uint32_t warp = tid >> 5u, lane = tid & 31u, gid = lane >> 2u, tg = lane & 3u;
  const uint32_t hl = warp >> 1u, half = warp & 1u;
  const uint32_t qbase = pos0 + q_start;

  uint8_t* sQ = smem;
  uint8_t* sK = sQ + hpb * kGqaTileBytes;
  uint8_t* sV = sK + kGqaTileBytes;
  float* sX = reinterpret_cast<float*>(sV + kGqaTileBytes);
  uint32_t* sM =
      reinterpret_cast<uint32_t*>(sX + hpb * 512u);  // [2][16] union masks of tile t at (t & 1)
  uint32_t* sC = sM + 32u;                           // [2][16] union cells of tile t at (t & 1)

  UnionBlk u{nullptr, nullptr, 0u, 0u, qbase, q_len, kpool};
  uint32_t total = qbase + q_len;  // dense: keys [0, qbase + q_len)
  if (kUnion) {
    u.pool = u_pool + union_slot_offset(bx, u_stride);
    u.mask = u_mask + union_slot_offset(bx, u_stride);
    u.npc = __ldg(u_n + bx) * kpool;
    u.tail_lo = union_tail_lo(qbase, kpool);
    total = union_stream_total(u);
  }
  const uint32_t n_tiles = (total + 15u) / 16u;

  // K or V tile `t` -> smem (rows >= bk zero-filled). Union cells come from sC[t & 1], published one barrier
  // earlier by threads 0..15 (`fetch_cells`), so no dependent global load sits on the issue path.
  auto issue_tile = [&](const uint16_t* __restrict__ src, uint8_t* dst, uint32_t t) {
    const uint32_t bk = (total - t * 16u < 16u) ? (total - t * 16u) : 16u;
    for (uint32_t c = tid; c < 512u; c += nthr) {
      const uint32_t j = c >> 5u, ch = c & 31u;
      const uint16_t* g = src;
      uint32_t bytes = 0u;
      if (j < bk) {
        const uint32_t cell = kUnion ? sC[(t & 1u) * 16u + j] : (t * 16u + j);
        g = src + (static_cast<size_t>(cell) * nkv + kh) * 256u + ch * 8u;
        bytes = 16u;
      }
      cp_async16(smem_u32(dst + swz(j, ch)), g, bytes);
    }
  };
  // Union: threads 0..15 load tile t's cell / mask (stored by `publish_cells` after independent work).
  uint32_t nx_cell = 0u, nx_mask = 0u;
  auto fetch_cells = [&](uint32_t t) {
    if (kUnion && tid < 16u && t * 16u + tid < total)
      nx_cell = union_stream_cell(u, t * 16u + tid, &nx_mask);
  };
  auto publish_cells = [&](uint32_t t) {
    if (kUnion && tid < 16u) {
      sC[(t & 1u) * 16u + tid] = nx_cell;
      sM[(t & 1u) * 16u + tid] = nx_mask;
    }
  };

  for (uint32_t c = tid; c < hpb * 512u; c += nthr) {
    const uint32_t hh = c >> 9u, r = (c >> 5u) & 15u, ch = c & 31u;
    const uint16_t* g =
        q_rot + (static_cast<size_t>(q_start + ((r < q_len) ? r : 0u)) * nq + h0 + hh) * 256u +
        ch * 8u;
    cp_async16(smem_u32(sQ + hh * kGqaTileBytes + swz(r, ch)), g, (r < q_len) ? 16u : 0u);
  }
  fetch_cells(0u);
  publish_cells(0u);
  if (kUnion) __syncthreads();
  issue_tile(k_cache, sK, 0u);
  cp_async_commit();
  issue_tile(v_cache, sV, 0u);
  cp_async_commit();

  float o[16][4];
#pragma unroll
  for (uint32_t nt = 0u; nt < 16u; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
  float m_r[2], l_r[2] = {0.0f, 0.0f};
  m_r[0] = m_r[1] = kUnion ? -INFINITY : -1e38f;

  const uint32_t qa = smem_u32(sQ + hl * kGqaTileBytes);
  const uint32_t ka = smem_u32(sK), va = smem_u32(sV);
  const uint32_t q_row = (lane & 7u) + ((lane >> 3u) & 1u) * 8u,
                 q_chs = lane >> 4u;  // Q / V x4 rows
  const uint32_t k_row = (lane & 7u) + (lane >> 4u) * 8u, k_chs = (lane >> 3u) & 1u;  // K x4 rows
  float* xo = sX + ((hl * 2u + half) * 32u + lane) * 8u;
  const float* xp = sX + ((hl * 2u + (half ^ 1u)) * 32u + lane) * 8u;

  for (uint32_t t = 0u; t < n_tiles; ++t) {
    cp_async_wait1();
    __syncthreads();  // [A] K(t) (and Q) visible
    if (t + 1u < n_tiles) fetch_cells(t + 1u);
    float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
      const uint32_t ch0 = half * 16u + ks * 2u;
      uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
      ldsm_x4(qa + swz(q_row, ch0 + q_chs), a0, a1, a2, a3);
      ldsm_x4(ka + swz(k_row, ch0 + k_chs), b0, b1, b2, b3);
      mma_bf16_16816(s[0][0], s[0][1], s[0][2], s[0][3], a0, a1, a2, a3, b0, b1);
      mma_bf16_16816(s[1][0], s[1][1], s[1][2], s[1][3], a0, a1, a2, a3, b2, b3);
    }
    reinterpret_cast<float4*>(xo)[0] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
    reinterpret_cast<float4*>(xo)[1] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
    if (t + 1u < n_tiles) publish_cells(t + 1u);
    __syncthreads();  // [B] K(t) consumed, S halves + tile t+1 cells visible
    if (t + 1u < n_tiles) issue_tile(k_cache, sK, t + 1u);
    cp_async_commit();
    const float4 p0 = reinterpret_cast<const float4*>(xp)[0];
    const float4 p1 = reinterpret_cast<const float4*>(xp)[1];
    const float sp[2][4] = {{p0.x, p0.y, p0.z, p0.w}, {p1.x, p1.y, p1.z, p1.w}};

    const uint32_t bk = (total - t * 16u < 16u) ? (total - t * 16u) : 16u;
    uint32_t pa[4], pl[4];
    float alpha[2];
#pragma unroll
    for (uint32_t rr = 0u; rr < 2u; ++rr) {
      const uint32_t r = gid + rr * 8u;
      float val[2][2];
      bool vk[2][2];
      float mt = kUnion ? -INFINITY : -1e38f;
      bool any_l = false;
#pragma unroll
      for (uint32_t nt = 0u; nt < 2u; ++nt) {
#pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t key = nt * 8u + tg * 2u + e;
          const float a = s[nt][rr * 2u + e], bpar = sp[nt][rr * 2u + e];
          if (kUnion) {
            const bool in =
                (r < q_len) && (key < bk) && (((sM[(t & 1u) * 16u + key] >> r) & 1u) != 0u);
            const float sv = in ? (a * 0.0625f + bpar * 0.0625f) : 0.0f;
            vk[nt][e] = in && !qsa_is_neginf(sv);
            val[nt][e] = sv;
            any_l = any_l || vk[nt][e];
            mt = osm_max(mt, vk[nt][e] ? sv : -INFINITY);
          } else {
            vk[nt][e] = (r < q_len) && (key < bk) && (t * 16u + key <= qbase + r);
            val[nt][e] = vk[nt][e] ? ((a + bpar) * 0.0625f) : -1e38f;
            mt = fmaxf(mt, val[nt][e]);
          }
        }
      }
      float mt_x = __shfl_xor_sync(0xFFFFFFFFu, mt, 1);
      mt = kUnion ? osm_max(mt, mt_x) : fmaxf(mt, mt_x);
      mt_x = __shfl_xor_sync(0xFFFFFFFFu, mt, 2);
      mt = kUnion ? osm_max(mt, mt_x) : fmaxf(mt, mt_x);
      const uint32_t quad = __ballot_sync(0xFFFFFFFFu, any_l) >> (gid * 4u);
      const bool any = (quad & 0xFu) != 0u;
      const float m_old = m_r[rr];
      float m_new, al;
      if (kUnion) {
        m_new = osm_max(m_old, mt);
        al = any ? osm_weight(m_old, m_new) : 1.0f;
      } else {
        m_new = fmaxf(m_old, mt);
        al = (m_old > -1e37f && m_new > -1e37f) ? expf(m_old - m_new) : 0.0f;
      }
      uint16_t ph[2][2], plo[2][2];
      float q[2][2];
#pragma unroll
      for (uint32_t nt = 0u; nt < 2u; ++nt) {
#pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          float p;
          if (kUnion)
            p = (any && vk[nt][e]) ? osm_weight(val[nt][e], m_new) : 0.0f;
          else
            p = vk[nt][e] ? expf(val[nt][e] - m_new) : 0.0f;
          ph[nt][e] = f32_to_bf16_rn(p);
          if (kUnion) {
            plo[nt][e] = f32_to_bf16_rn(p - bf16_to_f32(ph[nt][e]));
            q[nt][e] = bf16_to_f32(ph[nt][e]) + bf16_to_f32(plo[nt][e]);
          } else {
            plo[nt][e] = 0u;
            q[nt][e] = bf16_to_f32(ph[nt][e]);
          }
        }
      }
      const float p_sum = key16_sum(q[0][0], q[0][1], q[1][0], q[1][1]);
      if (!kUnion || any) {
        l_r[rr] = l_r[rr] * al + p_sum;
        m_r[rr] = m_new;
      }
      alpha[rr] = al;
      pa[rr] = pack_bf16(ph[0][0], ph[0][1]);       // a0 / a1: keys 2tg, 2tg+1
      pa[rr + 2u] = pack_bf16(ph[1][0], ph[1][1]);  // a2 / a3: keys 8+2tg, 9+2tg
      pl[rr] = pack_bf16(plo[0][0], plo[0][1]);
      pl[rr + 2u] = pack_bf16(plo[1][0], plo[1][1]);
    }

    cp_async_wait1();
    __syncthreads();  // [C] V(t) visible
#pragma unroll
    for (uint32_t np = 0u; np < 8u; ++np) {
      uint32_t b0, b1, b2, b3;
      ldsm_x4_t(va + swz(q_row, half * 16u + np * 2u + q_chs), b0, b1, b2, b3);
#pragma unroll
      for (uint32_t x = 0u; x < 2u; ++x) {
        float* acc = o[np * 2u + x];
        acc[0] *= alpha[0];
        acc[1] *= alpha[0];
        acc[2] *= alpha[1];
        acc[3] *= alpha[1];
        const uint32_t vb0 = x ? b2 : b0, vb1 = x ? b3 : b1;
        mma_bf16_16816(acc[0], acc[1], acc[2], acc[3], pa[0], pa[1], pa[2], pa[3], vb0, vb1);
        if (kUnion)
          mma_bf16_16816(acc[0], acc[1], acc[2], acc[3], pl[0], pl[1], pl[2], pl[3], vb0, vb1);
      }
    }
    __syncthreads();  // [D] V(t) consumed
    if (t + 1u < n_tiles) issue_tile(v_cache, sV, t + 1u);
    cp_async_commit();
  }

  float inv_l[2];
#pragma unroll
  for (uint32_t rr = 0u; rr < 2u; ++rr) {
    inv_l[rr] = kUnion ? osm_inv_l(l_r[rr]) : ((l_r[rr] > 0.0f) ? (1.0f / l_r[rr]) : 0.0f);
  }
  const uint32_t h = h0 + hl;
#pragma unroll
  for (uint32_t nt = 0u; nt < 16u; ++nt) {
    const uint32_t c0 = half * 128u + nt * 8u + tg * 2u;
#pragma unroll
    for (uint32_t rr = 0u; rr < 2u; ++rr) {
      const uint32_t r = gid + rr * 8u;
      if (r < q_len) {
        const size_t row = static_cast<size_t>(q_start + r) * nq + h;
        const float* gp = qp_gate + (row * 2u + 1u) * 256u + c0;
        float* op = o_flat + row * 256u + c0;
        op[0] = bf16_round_f32(bf16_round_f32(o[nt][rr * 2u] * inv_l[rr]) * sigmoid_f32(gp[0]));
        op[1] =
            bf16_round_f32(bf16_round_f32(o[nt][rr * 2u + 1u] * inv_l[rr]) * sigmoid_f32(gp[1]));
      }
    }
  }
#else
  (void)q_rot;
  (void)k_cache;
  (void)v_cache;
  (void)qp_gate;
  (void)o_flat;
  (void)u_n;
  (void)u_pool;
  (void)u_mask;
  (void)u_stride;
  (void)qb0;
  (void)T;
  (void)pos0;
  (void)nq;
  (void)nkv;
  (void)hpb;
  (void)kpool;
#endif
}

namespace {
// Raise (never lower) the instantiation's dynamic-smem attribute to the device ceiling (`gqa_smem_attr_plan`):
// the attribute is shared by every engine on this GPU, so a smaller CTA must not shrink a concurrent larger
// launch's limit. Query / set errors propagate unchanged; need > device opt-in is rejected before launch.
template <bool kUnion>
cudaError_t ensure_gqa_smem(size_t need) {
  const void* fn = reinterpret_cast<const void*>(k_qsa_prefill_gqa_mma_hd256<kUnion>);
  int dev = 0, optin = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (e != cudaSuccess) return e;
  cudaFuncAttributes fa{};
  e = cudaFuncGetAttributes(&fa, fn);
  if (e != cudaSuccess) return e;
  const GqaSmemAttrPlan plan = gqa_smem_attr_plan(fa.maxDynamicSharedSizeBytes, optin, need);
  if (!plan.ok) return cudaErrorInvalidValue;
  return plan.set
             ? cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, plan.value)
             : cudaSuccess;
}

template <bool kUnion>
cudaError_t launch_gqa(const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* gate,
                       float* o, const uint32_t* u_n, const uint32_t* u_pool,
                       const uint32_t* u_mask, uint32_t stride, uint32_t qb0, uint32_t nblk,
                       uint32_t T, uint32_t pos0, uint32_t nq, uint32_t nkv, uint32_t kpool,
                       cudaStream_t stream) {
  const uint32_t gqa = nq / nkv;
  const uint32_t hpb = gqa_pick_hpb(gqa, static_cast<uint64_t>(nblk) * nkv);
  const uint64_t gy = static_cast<uint64_t>(nkv) * (gqa / hpb);
  if (hpb == 0u || gy > 65535u || nblk == 0u) return cudaErrorInvalidValue;
  const size_t smem =
      gqa_smem_bytes(hpb);  // this CTA's bytes: passed only in the launch configuration
  const cudaError_t e = ensure_gqa_smem<kUnion>(smem);
  if (e != cudaSuccess) return e;
  k_qsa_prefill_gqa_mma_hd256<kUnion>
      <<<dim3(nblk, static_cast<uint32_t>(gy)), dim3(hpb * 64u), smem, stream>>>(
          q, k, v, gate, o, u_n, u_pool, u_mask, stride, qb0, T, pos0, nq, nkv, hpb, kpool);
  return cudaGetLastError();
}
}  // namespace

cudaError_t launch_qsa_prefill_union_gqa(const uint16_t* q_rot_bf16, const uint16_t* k_cache_bf16,
                                         const uint16_t* v_cache_bf16, const float* qp_gate,
                                         const int32_t* sel_pools, float* o_flat, uint32_t* scratch,
                                         size_t scratch_cap, uint32_t T, uint32_t pos0, uint32_t nq,
                                         uint32_t nkv, uint32_t kpool, uint32_t top_m,
                                         cudaStream_t stream) {
  const bool ptrs_ok =
      q_rot_bf16 != nullptr && k_cache_bf16 != nullptr && v_cache_bf16 != nullptr &&
      qsa_aligned16(q_rot_bf16) && qsa_aligned16(k_cache_bf16) && qsa_aligned16(v_cache_bf16) &&
      qp_gate != nullptr && sel_pools != nullptr && o_flat != nullptr && scratch != nullptr;
  if (!union_gqa_args_ok(ptrs_ok, scratch_cap, T, pos0, nq, nkv, kpool, top_m))
    return cudaErrorInvalidValue;
  const uint64_t stride = (static_cast<uint64_t>(pos0) + T) / kpool;
  const uint32_t n_qb = (T + 15u) / 16u;
  const uint32_t nb = union_batch_blocks(scratch_cap, stride, n_qb);
  for (uint32_t qb0 = 0u; qb0 < n_qb; qb0 += nb) {
    const uint32_t n = (n_qb - qb0 < nb) ? (n_qb - qb0) : nb;
    uint32_t* u_n = scratch;
    uint32_t* u_pool = scratch + n;
    uint32_t* u_mask = u_pool + static_cast<size_t>(n) * stride;
    k_qsa_prefill_union_build<<<dim3(n), dim3(256u), 0, stream>>>(
        sel_pools, u_n, u_pool, u_mask, T, pos0, qb0, top_m, kpool, static_cast<uint32_t>(stride));
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = launch_gqa<true>(q_rot_bf16, k_cache_bf16, v_cache_bf16, qp_gate, o_flat, u_n, u_pool,
                           u_mask, static_cast<uint32_t>(stride), qb0, n, T, pos0, nq, nkv, kpool,
                           stream);
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

const void* qsa_prefill_union_mma_kernel() {
  return reinterpret_cast<const void*>(k_qsa_prefill_gqa_mma_hd256<true>);
}

}  // namespace q4qsa2

namespace q4pre {

const void* qsa_prefill_dense_mma_kernel() {
  return reinterpret_cast<const void*>(q4qsa2::k_qsa_prefill_gqa_mma_hd256<false>);
}

cudaError_t launch_qsa_prefill_sdpa_bf16_mma_hd256(const uint16_t* q_rot_bf16,
                                                   const uint16_t* k_cache_bf16,
                                                   const uint16_t* v_cache_bf16,
                                                   const float* qp_gate, float* o_flat, uint32_t T,
                                                   uint32_t pos0, uint32_t nq, uint32_t nkv,
                                                   cudaStream_t stream) {
  // pos0 + T > INT32_MAX would wrap the kernel's u32 `qbase + q_len` tile count to 0: rejected before any launch.
  if (T == 0u || nq == 0u || nq > 65535u || nkv == 0u || (nq % nkv) != 0u ||
      !q4qsa2::qsa_v2_prefill_pos_ok(T, pos0)) {
    return cudaErrorInvalidValue;
  }
  return q4qsa2::launch_gqa<false>(q_rot_bf16, k_cache_bf16, v_cache_bf16, qp_gate, o_flat, nullptr,
                                   nullptr, nullptr, 0u, 0u, (T + 15u) / 16u, T, pos0, nq, nkv, 1u,
                                   stream);
}

}  // namespace q4pre
