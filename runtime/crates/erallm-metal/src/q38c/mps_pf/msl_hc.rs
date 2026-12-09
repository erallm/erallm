//! ADR-0003 Metal Wave 6I-1 / 6J-1 / 6L-1 HC2 prefill MSL kernels (`wave6i_mps_pf.metal` split).
//!
//! Contains the 5 HC2 prefill kernels emitted into `wave6i_mps_pf.metal`:
//! - `k_hc_unpack_a8_f16_w6i` (reference unpack for MPS parity tests)
//! - `k_hc_w6i_silu_h16`, `k_hc_w6i_mix_inj` (reference MPS epilogues)
//! - `k_hc_down_smat_w6i`, `k_hc_up_mix_inj_w6i`: Wave 6L-1 `MTILE=32`, 4-SG (`128` thr),
//!   2-slot double-buffered transposed TGSM (`xs[2][32 * 36] = 4,608 B`, 1 barrier per
//!   `K_STEP=32`, vectorized `half2` TGSM `b`-loads), swizzled `(N_tiles, M_tiles)` grid for
//!   L2 reuse of `n_h16`/`m_h16`, and hardware `exp2` sigmoid in UP epilogue.

use std::fmt::Write;

use crate::mps_pf::{K_HC_DOWN_SMAT, K_HC_MIX_INJ, K_HC_SILU, K_HC_UNPACK, K_HC_UP_MIX};

/// Append the 5 HC2 prefill kernels to the `wave6i_mps_pf.metal` library source.
pub(super) fn push_hc_kernels_msl(s: &mut String) {
    write!(
        s,
        r#"
// 6. HC2 MMA8 a8 weight unpack -> row-major FP16 w[N, K]: half(float(q) * sc + bi).
// dims = (N, K, 0, 0). Grid: (K / 64, N / 64, 1) x 256 threads (8 SGs x 8 rows = 64 rows x 64 cols/TG).
kernel void {K_HC_UNPACK}(
    device const uint2* Wp [[buffer(0)]], device const uint* Wsb [[buffer(1)]],
    device half* w [[buffer(2)]], constant uint4& dims [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  const uint N = dims.x, K = dims.y, gg = tgp.x, t0 = tgp.y * 8u + sg, ng = K >> 6u, nc = K >> 5u;
  if (gg >= ng || t0 * 8u >= N) return;
  const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
  const uint r = t0 * 8u + fm;
  const uint sv = Wsb[ulong(r) * ulong(ng) + ulong(gg)];
  const float sc = as_type<float>(sv << 16u), bi = as_type<float>(sv & 0xffff0000u);
  device half* dst = w + ulong(r) * ulong(K) + ulong(gg) * 64ul;
  #pragma clang loop unroll(full)
  for (uint cc = 0u; cc < 2u; ++cc) {{
    const uint c = gg * 2u + cc;
    const uint2 wv = Wp[(ulong(t0) * ulong(nc) + ulong(c)) * 32ul + ulong(lane)];
    const uchar4 lo = as_type<uchar4>(wv.x), hi = as_type<uchar4>(wv.y);
    const uint k0 = cc * 32u + fn;
    *((device half2*)(dst + k0))       = half2(fma(float(lo.x), sc, bi), fma(float(lo.y), sc, bi));
    *((device half2*)(dst + k0 + 8u))  = half2(fma(float(lo.z), sc, bi), fma(float(lo.w), sc, bi));
    *((device half2*)(dst + k0 + 16u)) = half2(fma(float(hi.x), sc, bi), fma(float(hi.y), sc, bi));
    *((device half2*)(dst + k0 + 24u)) = half2(fma(float(hi.z), sc, bi), fma(float(hi.w), sc, bi));
  }}
}}

// 7. HC2 down epilogue (FP16 MPS output): m_h16[t, r] = half(silu(float(down_f16[t, r]) * 0.25f)).
kernel void {K_HC_SILU}(
    device const half* down_f16 [[buffer(0)]], device half* m_h16 [[buffer(1)]],
    constant uint& M_tot [[buffer(2)]], uint gid [[thread_position_in_grid]]) {{
  const ulong n8 = (ulong(M_tot) * ulong(W6I_FLOW)) >> 3u, idx = ulong(gid);
  if (idx >= n8) return;
  const device half4* src = (device const half4*)down_f16 + idx * 2ul;
  device half4* dst = (device half4*)m_h16 + idx * 2ul;
  const float4 v0 = float4(src[0]) * 0.25f, v1 = float4(src[1]) * 0.25f;
  dst[0] = half4(w6i_siluf(v0.x), w6i_siluf(v0.y), w6i_siluf(v0.z), w6i_siluf(v0.w));
  dst[1] = half4(w6i_siluf(v1.x), w6i_siluf(v1.y), w6i_siluf(v1.z), w6i_siluf(v1.w));
}}

// 8. HC2 up epilogue + inject gate (FP16 MPS output, vectorized half4 / float4).
kernel void {K_HC_MIX_INJ}(
    device const half* up_f16 [[buffer(0)]], device const half* nh [[buffer(1)]],
    device const float* blkp [[buffer(2)]], device float* mixed [[buffer(3)]],
    device float* inj [[buffer(4)]], constant uint& M_tot [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {{
  const uint t = tgp.y, j4 = (tgp.x * 256u + tid) * 4u;
  if (t >= M_tot) return;
  if (j4 < W6I_FD) {{
    const ulong base = ulong(t) * ulong(W6I_FH) + ulong(j4);
    device const half* ut = up_f16 + base; device const half* nt = nh + base;
    float4 a = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {{
      const ulong qoff = ulong(q) * ulong(W6I_FD);
      const float4 u4 = float4(*(device const half4*)(ut + qoff)), n4 = float4(*(device const half4*)(nt + qoff));
      a = fma(1.0f / (1.0f + exp(-u4)), n4, a);
    }}
    *(device float4*)(mixed + ulong(t) * ulong(W6I_FD) + ulong(j4)) = a * 0.25f;
  }}
  if (tgp.x == 0u && tid < 4u) {{
    const uint r = tid; const ulong tb = ulong(t) * 16ul;
    const float b = (blkp[tb + r] + blkp[tb + 4ul + r]) + (blkp[tb + 8ul + r] + blkp[tb + 12ul + r]);
    inj[ulong(t) * 4ul + ulong(r)] = 2.0f * w6i_sgf(b * 0.25f);
  }}
}}

__attribute__((always_inline)) static inline float w6i_sgf2(float v) {{
  return 1.0f / (1.0f + exp2(-v * 1.44269504088896340736f));
}}

// 9. Wave 6L-1 fused HC2 down A8 SMAT + SiLU (MTILE=32, 64 cols/TG, 4 SGs = 128 thr, 2-slot double-buffered
// transposed TGSM xs[2][32*36] = 4,608 B + red[4][32] = 512 B, 1 barrier per K_STEP=32, vectorized half2 b-loads,
// swizzled grid (FLOW / 64, ceil(M / 32), 1) so all N-tiles share n_h16 in L2).
// Dynamic per-(token, group) scale `m_sc[(m0 + r) * (FLOW / 64) + tgp.x] = max(max|row 64 cols| / 32768, 1)`
// prevents internal `m_h16` FP16 overflow without coupling tokens or groups.
kernel void {K_HC_DOWN_SMAT}(
    device const half* n_h16 [[buffer(0)]], device const uint2* Wp [[buffer(1)]],
    device const uint* Wsb [[buffer(2)]], device half* m_h16 [[buffer(3)]],
    device float* m_sc [[buffer(4)]], constant uint& M_tot [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane_u [[thread_index_in_simdgroup]]) {{
  constexpr uint NC = W6I_FH >> 5u, NG = W6I_FH >> 6u, MSTR = 36u;
  const uint col0 = tgp.x * 64u, m0 = tgp.y * 32u, col_base = col0 + sg * 16u;
  if (m0 >= M_tot || col0 >= W6I_FLOW) return;
  const uint m_tile = min(32u, M_tot - m0);
  const ushort lane = ushort(lane_u), qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint load_row = tid >> 2u, load_col = (tid & 3u) * 8u;
  const uint r_load = min(load_row, m_tile - 1u);
  const device half* gx = n_h16 + ulong(m0 + r_load) * ulong(W6I_FH) + ulong(load_col);
  alignas(16) threadgroup half xs[2u][32u * MSTR];
  threadgroup float red[4u][32u];
  const uint t0 = col_base >> 3u;
  simdgroup_matrix<float, 8, 8> acc[2][4];
  #pragma clang loop unroll(full)
  for (uint nb = 0u; nb < 2u; ++nb) {{
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < 4u; ++mb) acc[nb][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }}
  {{
    const uint4 v = *((const device uint4*)gx);
    const half4 h0 = as_type<half4>(v.xy), h1 = as_type<half4>(v.zw);
    threadgroup half* d = xs[0u] + load_col * MSTR + load_row;
    d[0] = h0.x; d[MSTR] = h0.y; d[2u * MSTR] = h0.z; d[3u * MSTR] = h0.w;
    d[4u * MSTR] = h1.x; d[5u * MSTR] = h1.y; d[6u * MSTR] = h1.z; d[7u * MSTR] = h1.w;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint gg = 0u; gg < NG; ++gg) {{
    const uint sv0 = Wsb[ulong(col_base + uint(fm)) * ulong(NG) + ulong(gg)];
    const uint sv1 = Wsb[ulong(col_base + 8u + uint(fm)) * ulong(NG) + ulong(gg)];
    const float sc0 = as_type<float>(sv0 << 16u), bi0 = as_type<float>(sv0 & 0xffff0000u);
    const float sc1 = as_type<float>(sv1 << 16u), bi1 = as_type<float>(sv1 & 0xffff0000u);
    #pragma clang loop unroll(full)
    for (uint cc = 0u; cc < 2u; ++cc) {{
      const uint c = gg * 2u + cc, cur = cc, nxt_slot = cc ^ 1u;
      const bool has_next = (c + 1u) < NC;
      const uint4 nxt = has_next ? *((const device uint4*)(gx + ulong(c + 1u) * 32ul)) : uint4(0u);
      const uint2 wv0 = Wp[(ulong(t0) * ulong(NC) + ulong(c)) * 32ul + ulong(lane)];
      const uint2 wv1 = Wp[(ulong(t0 + 1u) * ulong(NC) + ulong(c)) * 32ul + ulong(lane)];
      const uchar4 lo0 = as_type<uchar4>(wv0.x), hi0 = as_type<uchar4>(wv0.y);
      const uchar4 lo1 = as_type<uchar4>(wv1.x), hi1 = as_type<uchar4>(wv1.y);
      const half2 p0[4] = {{
        half2(fma(float(lo0.x), sc0, bi0), fma(float(lo0.y), sc0, bi0)),
        half2(fma(float(lo0.z), sc0, bi0), fma(float(lo0.w), sc0, bi0)),
        half2(fma(float(hi0.x), sc0, bi0), fma(float(hi0.y), sc0, bi0)),
        half2(fma(float(hi0.z), sc0, bi0), fma(float(hi0.w), sc0, bi0))
      }};
      const half2 p1[4] = {{
        half2(fma(float(lo1.x), sc1, bi1), fma(float(lo1.y), sc1, bi1)),
        half2(fma(float(lo1.z), sc1, bi1), fma(float(lo1.w), sc1, bi1)),
        half2(fma(float(hi1.x), sc1, bi1), fma(float(hi1.y), sc1, bi1)),
        half2(fma(float(hi1.z), sc1, bi1), fma(float(hi1.w), sc1, bi1))
      }};
      #pragma clang loop unroll(full)
      for (uint k8 = 0u; k8 < 4u; ++k8) {{
        simdgroup_matrix<half, 8, 8> a0, a1;
        a0.thread_elements()[0] = p0[k8].x; a0.thread_elements()[1] = p0[k8].y;
        a1.thread_elements()[0] = p1[k8].x; a1.thread_elements()[1] = p1[k8].y;
        threadgroup const half* xk = xs[cur] + (k8 * 8u + uint(fm)) * MSTR + uint(fn);
        #pragma clang loop unroll(full)
        for (uint mb = 0u; mb < 4u; ++mb) {{
          const half2 bh = *(const threadgroup half2*)(xk + mb * 8u);
          simdgroup_matrix<half, 8, 8> b;
          b.thread_elements()[0] = bh.x; b.thread_elements()[1] = bh.y;
          simdgroup_multiply_accumulate(acc[0][mb], a0, b, acc[0][mb]);
          simdgroup_multiply_accumulate(acc[1][mb], a1, b, acc[1][mb]);
        }}
      }}
      if (has_next) {{
        const half4 h0 = as_type<half4>(nxt.xy), h1 = as_type<half4>(nxt.zw);
        threadgroup half* d = xs[nxt_slot] + load_col * MSTR + load_row;
        d[0] = h0.x; d[MSTR] = h0.y; d[2u * MSTR] = h0.z; d[3u * MSTR] = h0.w;
        d[4u * MSTR] = h1.x; d[5u * MSTR] = h1.y; d[6u * MSTR] = h1.z; d[7u * MSTR] = h1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }}
    }}
  }}
  // Per-token-row max-abs over this TG's 64 output cols (= UP K-group gg = tgp.x): 2 nb tiles per lane,
  // xor-shuffle over the fm lane bits (2, 4, 16), then the 4 SGs via red[sg][row].
  float rmx[4][2];
  #pragma clang loop unroll(full)
  for (uint mb = 0u; mb < 4u; ++mb) {{
    const uint r = mb * 8u + uint(fn);
    rmx[mb][0] = 0.0f; rmx[mb][1] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint nb = 0u; nb < 2u; ++nb) {{
      const float v0 = (r < m_tile) ? w6i_siluf(acc[nb][mb].thread_elements()[0] * 0.25f) : 0.0f;
      const float v1 = (r + 1u < m_tile) ? w6i_siluf(acc[nb][mb].thread_elements()[1] * 0.25f) : 0.0f;
      acc[nb][mb].thread_elements()[0] = v0;
      acc[nb][mb].thread_elements()[1] = v1;
      rmx[mb][0] = max(rmx[mb][0], abs(v0));
      rmx[mb][1] = max(rmx[mb][1], abs(v1));
    }}
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 2u; ++e) {{
      float m = rmx[mb][e];
      m = max(m, simd_shuffle_xor(m, ushort(2)));
      m = max(m, simd_shuffle_xor(m, ushort(4)));
      m = max(m, simd_shuffle_xor(m, ushort(16)));
      if (fm == 0) red[sg][r + e] = m;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < m_tile) {{
    const float m = max(max(red[0][tid], red[1][tid]), max(red[2][tid], red[3][tid]));
    m_sc[ulong(m0 + tid) * ulong(W6I_FLOW >> 6u) + ulong(tgp.x)] = max(m * (1.0f / 32768.0f), 1.0f);
  }}
  #pragma clang loop unroll(full)
  for (uint mb = 0u; mb < 4u; ++mb) {{
    const uint r = mb * 8u + uint(fn);
    float rsc[2];
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 2u; ++e) {{
      const uint re = r + e;
      rsc[e] = max(max(max(red[0][re], red[1][re]), max(red[2][re], red[3][re])) * (1.0f / 32768.0f), 1.0f);
    }}
    #pragma clang loop unroll(full)
    for (uint nb = 0u; nb < 2u; ++nb) {{
      const ulong oc = ulong(col_base + nb * 8u + uint(fm));
      if (r < m_tile) m_h16[ulong(m0 + r) * ulong(W6I_FLOW) + oc] = half(acc[nb][mb].thread_elements()[0] / rsc[0]);
      if (r + 1u < m_tile) m_h16[ulong(m0 + r + 1u) * ulong(W6I_FLOW) + oc] = half(acc[nb][mb].thread_elements()[1] / rsc[1]);
    }}
  }}
}}

// 10. Wave 6L-1 fused HC2 up Q4 A8 SMAT + coalesced gate mix + inject (MTILE=32, 32 cols/TG, 4 SGs = 128 thr,
// 2-slot double-buffered transposed TGSM xs[2][32*36] = 4,608 B aliasing sm_f[8*4*32] = 4,096 B, 1 barrier per
// K_STEP=32, vectorized half2 b-loads, hardware exp2 sigmoid, swizzled grid (FD / 32, ceil(M / 32), 1)).
// Each K-group gg (64 cols = 2 K_STEPs) accumulates into acc[4][4], then folds into tot[4][4] in FP32 with the
// exact per-token scale m_sc[(m0 + r) * NG + gg] (0 FP16 narrowing of scale ratios). tgp.x == 0 writes inj[t, 0..4].
kernel void {K_HC_UP_MIX}(
    device const half* m_h16 [[buffer(0)]], device const uint2* Wp [[buffer(1)]],
    device const uint* Wsb [[buffer(2)]], device const half* nh [[buffer(3)]],
    device const float* blkp [[buffer(4)]], device float* mixed [[buffer(5)]],
    device float* inj [[buffer(6)]], device const float* m_sc [[buffer(7)]],
    constant uint& M_tot [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane_u [[thread_index_in_simdgroup]]) {{
  constexpr uint NC = W6I_FLOW >> 5u, NG = W6I_FLOW >> 6u, MSTR = 36u;
  const uint col0 = tgp.x * 32u, m0 = tgp.y * 32u, col_base = col0 + sg * 8u;
  if (m0 >= M_tot || col0 >= W6I_FD) return;
  const uint m_tile = min(32u, M_tot - m0);
  const ushort lane = ushort(lane_u), qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint load_row = tid >> 2u, load_col = (tid & 3u) * 8u;
  const uint r_load = min(load_row, m_tile - 1u);
  const device half* gx = m_h16 + ulong(m0 + r_load) * ulong(W6I_FLOW) + ulong(load_col);
  alignas(16) threadgroup half xs[2u][32u * MSTR];
  threadgroup float* sm_f = (threadgroup float*)xs;
  simdgroup_matrix<float, 8, 8> tot[4][4], acc[4][4];
  #pragma clang loop unroll(full)
  for (uint q = 0u; q < 4u; ++q) {{
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < 4u; ++mb) tot[q][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }}
  {{
    const uint4 v = *((const device uint4*)gx);
    const half4 h0 = as_type<half4>(v.xy), h1 = as_type<half4>(v.zw);
    threadgroup half* d = xs[0u] + load_col * MSTR + load_row;
    d[0] = h0.x; d[MSTR] = h0.y; d[2u * MSTR] = h0.z; d[3u * MSTR] = h0.w;
    d[4u * MSTR] = h1.x; d[5u * MSTR] = h1.y; d[6u * MSTR] = h1.z; d[7u * MSTR] = h1.w;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint gg = 0u; gg < NG; ++gg) {{
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {{
      #pragma clang loop unroll(full)
      for (uint mb = 0u; mb < 4u; ++mb) acc[q][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}
    float sv[4], bv[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {{
      const uint s = Wsb[ulong(q * W6I_FD + col_base + uint(fm)) * ulong(NG) + ulong(gg)];
      sv[q] = as_type<float>(s << 16u);
      bv[q] = as_type<float>(s & 0xffff0000u);
    }}
    #pragma clang loop unroll(full)
    for (uint cc = 0u; cc < 2u; ++cc) {{
      const uint c = gg * 2u + cc, cur = cc, nxt_slot = cc ^ 1u;
      const bool has_next = (c + 1u) < NC;
      const uint4 nxt = has_next ? *((const device uint4*)(gx + ulong(c + 1u) * 32ul)) : uint4(0u);
      uint2 wv[4];
      #pragma clang loop unroll(full)
      for (uint q = 0u; q < 4u; ++q) {{
        const uint t0 = (q * W6I_FD + col_base) >> 3u;
        wv[q] = Wp[(ulong(t0) * ulong(NC) + ulong(c)) * 32ul + ulong(lane)];
      }}
      #pragma clang loop unroll(full)
      for (uint k8 = 0u; k8 < 4u; ++k8) {{
        const uint sh = (k8 & 1u) * 16u;
        simdgroup_matrix<half, 8, 8> a0, a1, a2, a3;
        const uint wd0 = (k8 < 2u) ? wv[0].x : wv[0].y;
        const uint wd1 = (k8 < 2u) ? wv[1].x : wv[1].y;
        const uint wd2 = (k8 < 2u) ? wv[2].x : wv[2].y;
        const uint wd3 = (k8 < 2u) ? wv[3].x : wv[3].y;
        const half2 h0 = half2(fma(float((wd0 >> sh) & 0xFFu), sv[0], bv[0]), fma(float((wd0 >> (sh + 8u)) & 0xFFu), sv[0], bv[0]));
        const half2 h1 = half2(fma(float((wd1 >> sh) & 0xFFu), sv[1], bv[1]), fma(float((wd1 >> (sh + 8u)) & 0xFFu), sv[1], bv[1]));
        const half2 h2 = half2(fma(float((wd2 >> sh) & 0xFFu), sv[2], bv[2]), fma(float((wd2 >> (sh + 8u)) & 0xFFu), sv[2], bv[2]));
        const half2 h3 = half2(fma(float((wd3 >> sh) & 0xFFu), sv[3], bv[3]), fma(float((wd3 >> (sh + 8u)) & 0xFFu), sv[3], bv[3]));
        a0.thread_elements()[0] = h0.x; a0.thread_elements()[1] = h0.y;
        a1.thread_elements()[0] = h1.x; a1.thread_elements()[1] = h1.y;
        a2.thread_elements()[0] = h2.x; a2.thread_elements()[1] = h2.y;
        a3.thread_elements()[0] = h3.x; a3.thread_elements()[1] = h3.y;
        threadgroup const half* xk = xs[cur] + (k8 * 8u + uint(fm)) * MSTR + uint(fn);
        #pragma clang loop unroll(full)
        for (uint mb = 0u; mb < 4u; ++mb) {{
          const half2 bh = *(const threadgroup half2*)(xk + mb * 8u);
          simdgroup_matrix<half, 8, 8> b;
          b.thread_elements()[0] = bh.x; b.thread_elements()[1] = bh.y;
          simdgroup_multiply_accumulate(acc[0][mb], a0, b, acc[0][mb]);
          simdgroup_multiply_accumulate(acc[1][mb], a1, b, acc[1][mb]);
          simdgroup_multiply_accumulate(acc[2][mb], a2, b, acc[2][mb]);
          simdgroup_multiply_accumulate(acc[3][mb], a3, b, acc[3][mb]);
        }}
      }}
      if (has_next) {{
        const half4 h0 = as_type<half4>(nxt.xy), h1 = as_type<half4>(nxt.zw);
        threadgroup half* d = xs[nxt_slot] + load_col * MSTR + load_row;
        d[0] = h0.x; d[MSTR] = h0.y; d[2u * MSTR] = h0.z; d[3u * MSTR] = h0.w;
        d[4u * MSTR] = h1.x; d[5u * MSTR] = h1.y; d[6u * MSTR] = h1.z; d[7u * MSTR] = h1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }}
    }}
    // Fold group gg into tot with the exact per-token FP32 scales of rows mb*8+fn (+1).
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < 4u; ++mb) {{
      const uint r = mb * 8u + uint(fn);
      const float sc0 = m_sc[ulong(m0 + min(r, m_tile - 1u)) * ulong(NG) + ulong(gg)];
      const float sc1 = m_sc[ulong(m0 + min(r + 1u, m_tile - 1u)) * ulong(NG) + ulong(gg)];
      #pragma clang loop unroll(full)
      for (uint q = 0u; q < 4u; ++q) {{
        tot[q][mb].thread_elements()[0] = fma(acc[q][mb].thread_elements()[0], sc0, tot[q][mb].thread_elements()[0]);
        tot[q][mb].thread_elements()[1] = fma(acc[q][mb].thread_elements()[1], sc1, tot[q][mb].thread_elements()[1]);
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint col_l = sg * 8u + uint(fm);
  #pragma clang loop unroll(full)
  for (uint mb = 0u; mb < 4u; ++mb) {{
    if (mb * 8u >= m_tile) break;
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {{
      sm_f[(uint(fn) * 4u + q) * 32u + col_l] = w6i_sgf2(tot[q][mb].thread_elements()[0]);
      sm_f[((uint(fn) + 1u) * 4u + q) * 32u + col_l] = w6i_sgf2(tot[q][mb].thread_elements()[1]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 2u; ++rr) {{
      const uint r_in = sg * 2u + rr;
      const uint r = mb * 8u + r_in;
      if (r < m_tile) {{
        const ulong row_nh = ulong(m0 + r) * ulong(W6I_FH) + ulong(col0 + uint(lane));
        float acc_m = 0.0f;
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {{
          acc_m = fma(sm_f[(r_in * 4u + q) * 32u + uint(lane)], float(nh[row_nh + ulong(q * W6I_FD)]), acc_m);
        }}
        mixed[ulong(m0 + r) * ulong(W6I_FD) + ulong(col0 + uint(lane))] = acc_m * 0.25f;
      }}
    }}
    if (mb + 1u < 4u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  if (tgp.x == 0u) {{
    const uint t_inj = m0 + (tid >> 2u);
    const uint r_inj = tid & 3u;
    if (t_inj < M_tot) {{
      const ulong tb = ulong(t_inj) * 16ul;
      const float b = (blkp[tb + r_inj] + blkp[tb + 4ul + r_inj]) +
                      (blkp[tb + 8ul + r_inj] + blkp[tb + 12ul + r_inj]);
      inj[ulong(t_inj) * 4ul + ulong(r_inj)] = 2.0f * w6i_sgf(b * 0.25f);
    }}
  }}
}}
"#
    )
    .unwrap();
}
