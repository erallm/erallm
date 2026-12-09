use super::*;

pub(super) fn emit_m2_prefill_k6(s: &mut String) {
    // 1. Vectorized H128 pre-rotation for M2 prefill (`k_stq_h128_pre_pf`, 4 tokens/TG, float4/half4 coalesced).
    // 2. 2D-grid TG-smem-cached K6 MMA (`k_stq_k6_mma_pf`, grid `(OT/8, ceil(M/32))` x 256, 4352 B aliased TG smem).
    s.push_str(
        r#"// M2 prefill vectorized input H128 + suh fusion: xo[t][k] = half(H128(x[t] * suh)).
// cfg = (K, M, x_stride, x_ksliced). Grid: (K / 128, ceil(M / 4), 1) x 128 threads (4 SGs, 1 token/SG).
kernel void k_stq_h128_pre_pf(
    device const float* x [[buffer(0)]],
    device const half* suh [[buffer(1)]],
    device half* xo [[buffer(2)]],
    constant uint4& cfg [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint K = cfg.x, M = cfg.y, x_stride = cfg.z, ksliced = cfg.w;
  const uint blk = tgp.x;
  const uint t = tgp.y * 4u + sg;
  if (t >= M || blk * 128u >= K) return;
  const uint base = blk * 128u;
  float4 xv;
  if (ksliced == 0u) {
    xv = ((const device float4*)(x + t * x_stride + base))[lane];
  } else {
    const uint sl = base >> 10u;
    const uint off = base & 1023u;
    xv = ((const device float4*)(x + (sl * M + t) * 1024u + off))[lane];
  }
  const float4 sv = float4(((const device half4*)(suh + base))[lane]);
  ((device half4*)(xo + t * K + base))[lane] = half4(stq_h128_simd(xv * sv, lane));
}

// M2 prefill 2D-grid K6 (N=96) simdgroup_matrix<half,8,8> GEMM with bank-conflict-free TG smem x_prep staging.
// dims = (IT, OT, M_tot, y_stride); opts = (y_col_off, flags: bit0=fused H128+svh, 0, 0).
// Grid: (OT / 8, ceil(M_tot / 32), 1) x 256 threads (8 SGs = 128 out cols x 32 tokens/TG). TG smem = 4352 B.
kernel void k_stq_k6_mma_pf(
    device const uint* trellis [[buffer(0)]],
    device const half* x_prep [[buffer(1)]],
    device const half* svh [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant uint4& opts [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint IT = dims.x, OT = dims.y, M_tot = dims.z, y_stride = dims.w;
  const uint y_col_off = opts.x, flags = opts.y;
  const uint blk_n = tgp.x;
  const uint m0 = tgp.y * 32u;
  const uint col0 = blk_n * 128u;
  if (m0 >= M_tot || col0 >= OT * 16u) return;
  const uint m_tile = min(32u, M_tot - m0);
  const uint K = IT * 16u;
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  const uint sg_col = sg * 16u;
  const uint row_stride_w = OT * 48u;
  const device uint* wp = trellis + (blk_n * 8u + sg) * 48u;

  simdgroup_matrix<float, 8, 8> acc_0_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_matrix<float, 8, 8> acc_1_0 = acc_0_0;
  simdgroup_matrix<float, 8, 8> acc_0_1 = acc_0_0, acc_1_1 = acc_0_0;
  simdgroup_matrix<float, 8, 8> acc_0_2 = acc_0_0, acc_1_2 = acc_0_0;
  simdgroup_matrix<float, 8, 8> acc_0_3 = acc_0_0, acc_1_3 = acc_0_0;

  // Row stride 68 halfs (136 B, 8-byte aligned) backed by 16-byte aligned uint4[272] (4352 B).
  constexpr uint XS_STR = 68u;
  threadgroup uint4 sm_raw[272];
  threadgroup half* xs = (threadgroup half*)sm_raw;
  const uint lr0 = tid >> 4u;
  const uint lc4 = tid & 15u;
  const uint s0 = min(lr0, m_tile - 1u);
  const uint s1 = min(lr0 + 16u, m_tile - 1u);
  const uint r0_0 = min(0u + uint(fn), m_tile - 1u) * XS_STR + uint(fm);
  const uint r1_0 = min(0u + uint(fn) + 1u, m_tile - 1u) * XS_STR + uint(fm);
  const uint r0_1 = min(8u + uint(fn), m_tile - 1u) * XS_STR + uint(fm);
  const uint r1_1 = min(8u + uint(fn) + 1u, m_tile - 1u) * XS_STR + uint(fm);
  const uint r0_2 = min(16u + uint(fn), m_tile - 1u) * XS_STR + uint(fm);
  const uint r1_2 = min(16u + uint(fn) + 1u, m_tile - 1u) * XS_STR + uint(fm);
  const uint r0_3 = min(24u + uint(fn), m_tile - 1u) * XS_STR + uint(fm);
  const uint r1_3 = min(24u + uint(fn) + 1u, m_tile - 1u) * XS_STR + uint(fm);

  for (uint k0 = 0u; k0 < IT; k0 += 4u) {
    const uint k_off = k0 * 16u;
    ((threadgroup half4*)(xs + lr0 * XS_STR))[lc4] = ((const device half4*)(x_prep + (m0 + s0) * K + k_off))[lc4];
    ((threadgroup half4*)(xs + (lr0 + 16u) * XS_STR))[lc4] = ((const device half4*)(x_prep + (m0 + s1) * K + k_off))[lc4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint tkl = 0u; tkl < 4u; tkl++) {
      half2 p0, p1, p2, p3;
      stq_smat_k6_tile(wp, g, p0, p1, p2, p3);
      simdgroup_matrix<half, 8, 8> a00 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
      simdgroup_matrix<half, 8, 8> a01 = a00, a10 = a00, a11 = a00;
      a00.thread_elements()[0] = p0.x; a00.thread_elements()[1] = p0.y;
      a01.thread_elements()[0] = p1.x; a01.thread_elements()[1] = p1.y;
      a10.thread_elements()[0] = p2.x; a10.thread_elements()[1] = p2.y;
      a11.thread_elements()[0] = p3.x; a11.thread_elements()[1] = p3.y;
      const uint ko = tkl * 16u;
      {
        simdgroup_matrix<half, 8, 8> b0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h), b1 = b0;
        b0.thread_elements()[0] = xs[r0_0 + ko];      b0.thread_elements()[1] = xs[r1_0 + ko];
        b1.thread_elements()[0] = xs[r0_0 + ko + 8u]; b1.thread_elements()[1] = xs[r1_0 + ko + 8u];
        simdgroup_multiply_accumulate(acc_0_0, a00, b0, acc_0_0);
        simdgroup_multiply_accumulate(acc_0_0, a01, b1, acc_0_0);
        simdgroup_multiply_accumulate(acc_1_0, a10, b0, acc_1_0);
        simdgroup_multiply_accumulate(acc_1_0, a11, b1, acc_1_0);
      }
      {
        simdgroup_matrix<half, 8, 8> b0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h), b1 = b0;
        b0.thread_elements()[0] = xs[r0_1 + ko];      b0.thread_elements()[1] = xs[r1_1 + ko];
        b1.thread_elements()[0] = xs[r0_1 + ko + 8u]; b1.thread_elements()[1] = xs[r1_1 + ko + 8u];
        simdgroup_multiply_accumulate(acc_0_1, a00, b0, acc_0_1);
        simdgroup_multiply_accumulate(acc_0_1, a01, b1, acc_0_1);
        simdgroup_multiply_accumulate(acc_1_1, a10, b0, acc_1_1);
        simdgroup_multiply_accumulate(acc_1_1, a11, b1, acc_1_1);
      }
      {
        simdgroup_matrix<half, 8, 8> b0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h), b1 = b0;
        b0.thread_elements()[0] = xs[r0_2 + ko];      b0.thread_elements()[1] = xs[r1_2 + ko];
        b1.thread_elements()[0] = xs[r0_2 + ko + 8u]; b1.thread_elements()[1] = xs[r1_2 + ko + 8u];
        simdgroup_multiply_accumulate(acc_0_2, a00, b0, acc_0_2);
        simdgroup_multiply_accumulate(acc_0_2, a01, b1, acc_0_2);
        simdgroup_multiply_accumulate(acc_1_2, a10, b0, acc_1_2);
        simdgroup_multiply_accumulate(acc_1_2, a11, b1, acc_1_2);
      }
      {
        simdgroup_matrix<half, 8, 8> b0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h), b1 = b0;
        b0.thread_elements()[0] = xs[r0_3 + ko];      b0.thread_elements()[1] = xs[r1_3 + ko];
        b1.thread_elements()[0] = xs[r0_3 + ko + 8u]; b1.thread_elements()[1] = xs[r1_3 + ko + 8u];
        simdgroup_multiply_accumulate(acc_0_3, a00, b0, acc_0_3);
        simdgroup_multiply_accumulate(acc_0_3, a01, b1, acc_0_3);
        simdgroup_multiply_accumulate(acc_1_3, a10, b0, acc_1_3);
        simdgroup_multiply_accumulate(acc_1_3, a11, b1, acc_1_3);
      }
      wp += row_stride_w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* smem = (threadgroup float*)sm_raw;
  if ((flags & 1u) != 0u) {
    // Epilogue: reuse aliased smem[8][128] (4096 B <= 4352 B) across 4 sub-tiles of 8 tokens.
    {
      const uint mc = min(8u, m_tile);
      if (uint(fn) < mc) {
        smem[uint(fn) * 128u + sg_col + uint(fm)] = stq_out(acc_0_0.thread_elements()[0]);
        smem[uint(fn) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc_1_0.thread_elements()[0]);
      }
      if (uint(fn) + 1u < mc) {
        smem[(uint(fn) + 1u) * 128u + sg_col + uint(fm)] = stq_out(acc_0_0.thread_elements()[1]);
        smem[(uint(fn) + 1u) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc_1_0.thread_elements()[1]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < mc) {
        const uint sb = sg * 128u;
        const float4 v = float4(smem[sb + lane], smem[sb + lane + 32u], smem[sb + lane + 64u], smem[sb + lane + 96u]);
        const float4 h = stq_h128_simd(v, lane);
        const uint ob = (m0 + sg) * y_stride + y_col_off + col0;
        y[ob + lane] = h.x * float(svh[col0 + lane]);
        y[ob + lane + 32u] = h.y * float(svh[col0 + lane + 32u]);
        y[ob + lane + 64u] = h.z * float(svh[col0 + lane + 64u]);
        y[ob + lane + 96u] = h.w * float(svh[col0 + lane + 96u]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (8u < m_tile) {
      const uint mc = min(8u, m_tile - 8u);
      if (uint(fn) < mc) {
        smem[uint(fn) * 128u + sg_col + uint(fm)] = stq_out(acc_0_1.thread_elements()[0]);
        smem[uint(fn) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc_1_1.thread_elements()[0]);
      }
      if (uint(fn) + 1u < mc) {
        smem[(uint(fn) + 1u) * 128u + sg_col + uint(fm)] = stq_out(acc_0_1.thread_elements()[1]);
        smem[(uint(fn) + 1u) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc_1_1.thread_elements()[1]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < mc) {
        const uint sb = sg * 128u;
        const float4 v = float4(smem[sb + lane], smem[sb + lane + 32u], smem[sb + lane + 64u], smem[sb + lane + 96u]);
        const float4 h = stq_h128_simd(v, lane);
        const uint ob = (m0 + 8u + sg) * y_stride + y_col_off + col0;
        y[ob + lane] = h.x * float(svh[col0 + lane]);
        y[ob + lane + 32u] = h.y * float(svh[col0 + lane + 32u]);
        y[ob + lane + 64u] = h.z * float(svh[col0 + lane + 64u]);
        y[ob + lane + 96u] = h.w * float(svh[col0 + lane + 96u]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (16u < m_tile) {
      const uint mc = min(8u, m_tile - 16u);
      if (uint(fn) < mc) {
        smem[uint(fn) * 128u + sg_col + uint(fm)] = stq_out(acc_0_2.thread_elements()[0]);
        smem[uint(fn) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc_1_2.thread_elements()[0]);
      }
      if (uint(fn) + 1u < mc) {
        smem[(uint(fn) + 1u) * 128u + sg_col + uint(fm)] = stq_out(acc_0_2.thread_elements()[1]);
        smem[(uint(fn) + 1u) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc_1_2.thread_elements()[1]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < mc) {
        const uint sb = sg * 128u;
        const float4 v = float4(smem[sb + lane], smem[sb + lane + 32u], smem[sb + lane + 64u], smem[sb + lane + 96u]);
        const float4 h = stq_h128_simd(v, lane);
        const uint ob = (m0 + 16u + sg) * y_stride + y_col_off + col0;
        y[ob + lane] = h.x * float(svh[col0 + lane]);
        y[ob + lane + 32u] = h.y * float(svh[col0 + lane + 32u]);
        y[ob + lane + 64u] = h.z * float(svh[col0 + lane + 64u]);
        y[ob + lane + 96u] = h.w * float(svh[col0 + lane + 96u]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (24u < m_tile) {
      const uint mc = min(8u, m_tile - 24u);
      if (uint(fn) < mc) {
        smem[uint(fn) * 128u + sg_col + uint(fm)] = stq_out(acc_0_3.thread_elements()[0]);
        smem[uint(fn) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc_1_3.thread_elements()[0]);
      }
      if (uint(fn) + 1u < mc) {
        smem[(uint(fn) + 1u) * 128u + sg_col + uint(fm)] = stq_out(acc_0_3.thread_elements()[1]);
        smem[(uint(fn) + 1u) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc_1_3.thread_elements()[1]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < mc) {
        const uint sb = sg * 128u;
        const float4 v = float4(smem[sb + lane], smem[sb + lane + 32u], smem[sb + lane + 64u], smem[sb + lane + 96u]);
        const float4 h = stq_h128_simd(v, lane);
        const uint ob = (m0 + 24u + sg) * y_stride + y_col_off + col0;
        y[ob + lane] = h.x * float(svh[col0 + lane]);
        y[ob + lane + 32u] = h.y * float(svh[col0 + lane + 32u]);
        y[ob + lane + 64u] = h.z * float(svh[col0 + lane + 64u]);
        y[ob + lane + 96u] = h.w * float(svh[col0 + lane + 96u]);
      }
    }
  } else {
    if (uint(fn) < m_tile) {
      y[(m0 + uint(fn)) * y_stride + y_col_off + col0 + sg_col + uint(fm)] = stq_out(acc_0_0.thread_elements()[0]);
      y[(m0 + uint(fn)) * y_stride + y_col_off + col0 + sg_col + 8u + uint(fm)] = stq_out(acc_1_0.thread_elements()[0]);
    }
    if (uint(fn) + 1u < m_tile) {
      y[(m0 + uint(fn) + 1u) * y_stride + y_col_off + col0 + sg_col + uint(fm)] = stq_out(acc_0_0.thread_elements()[1]);
      y[(m0 + uint(fn) + 1u) * y_stride + y_col_off + col0 + sg_col + 8u + uint(fm)] = stq_out(acc_1_0.thread_elements()[1]);
    }
    if (8u + uint(fn) < m_tile) {
      y[(m0 + 8u + uint(fn)) * y_stride + y_col_off + col0 + sg_col + uint(fm)] = stq_out(acc_0_1.thread_elements()[0]);
      y[(m0 + 8u + uint(fn)) * y_stride + y_col_off + col0 + sg_col + 8u + uint(fm)] = stq_out(acc_1_1.thread_elements()[0]);
    }
    if (8u + uint(fn) + 1u < m_tile) {
      y[(m0 + 8u + uint(fn) + 1u) * y_stride + y_col_off + col0 + sg_col + uint(fm)] = stq_out(acc_0_1.thread_elements()[1]);
      y[(m0 + 8u + uint(fn) + 1u) * y_stride + y_col_off + col0 + sg_col + 8u + uint(fm)] = stq_out(acc_1_1.thread_elements()[1]);
    }
    if (16u + uint(fn) < m_tile) {
      y[(m0 + 16u + uint(fn)) * y_stride + y_col_off + col0 + sg_col + uint(fm)] = stq_out(acc_0_2.thread_elements()[0]);
      y[(m0 + 16u + uint(fn)) * y_stride + y_col_off + col0 + sg_col + 8u + uint(fm)] = stq_out(acc_1_2.thread_elements()[0]);
    }
    if (16u + uint(fn) + 1u < m_tile) {
      y[(m0 + 16u + uint(fn) + 1u) * y_stride + y_col_off + col0 + sg_col + uint(fm)] = stq_out(acc_0_2.thread_elements()[1]);
      y[(m0 + 16u + uint(fn) + 1u) * y_stride + y_col_off + col0 + sg_col + 8u + uint(fm)] = stq_out(acc_1_2.thread_elements()[1]);
    }
    if (24u + uint(fn) < m_tile) {
      y[(m0 + 24u + uint(fn)) * y_stride + y_col_off + col0 + sg_col + uint(fm)] = stq_out(acc_0_3.thread_elements()[0]);
      y[(m0 + 24u + uint(fn)) * y_stride + y_col_off + col0 + sg_col + 8u + uint(fm)] = stq_out(acc_1_3.thread_elements()[0]);
    }
    if (24u + uint(fn) + 1u < m_tile) {
      y[(m0 + 24u + uint(fn) + 1u) * y_stride + y_col_off + col0 + sg_col + uint(fm)] = stq_out(acc_0_3.thread_elements()[1]);
      y[(m0 + 24u + uint(fn) + 1u) * y_stride + y_col_off + col0 + sg_col + 8u + uint(fm)] = stq_out(acc_1_3.thread_elements()[1]);
    }
  }
}

// 9-rate generic simdgroup_matrix<half,8,8> tile unpacker (pure 32-bit lane reader, zero i64).
template<uint N>
__attribute__((always_inline)) static inline void stq_smat_tile_n(
    const device uint* words, uint g,
    thread half2& p0, thread half2& p1, thread half2& p2, thread half2& p3) {
  const uint2 bits = stq_lane_read<N>(words, g);
  p0 = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 0u)>(bits), stq_word_at<stq_lane_sh(N, 1u)>(bits)));
  p1 = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 2u)>(bits), stq_word_at<stq_lane_sh(N, 3u)>(bits)));
  p2 = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 4u)>(bits), stq_word_at<stq_lane_sh(N, 5u)>(bits)));
  p3 = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 6u)>(bits), stq_word_at<stq_lane_sh(N, 7u)>(bits)));
}

// Full K_H128-block MMA loop for M2 grouped-expert MoE prefill (M_TILE <= 16, 1 output tile/SG).
// Hoisting switch(rate_n) outside the K-block loop keeps only one rate's address state live (low register pressure).
template<uint N, uint OT, uint K_H128, uint K_DIM, bool DIV_TOPK>
__attribute__((always_inline)) static inline void stq_moe_mma_loop(
    const device ushort* trellis_u16, ulong tr_base,
    const device half4* su4, const device float* x_in,
    const threadgroup uint* tg_slots, uint cnt,
    uint blk, uint sg, ushort lane, uint g,
    threadgroup half* xp, uint r0_0, uint r1_0, uint r0_1, uint r1_1, bool has_hi,
    thread simdgroup_matrix<float, 8, 8>& acc00,
    thread simdgroup_matrix<float, 8, 8>& acc10,
    thread simdgroup_matrix<float, 8, 8>& acc01,
    thread simdgroup_matrix<float, 8, 8>& acc11) {
  constexpr uint PACKED_W = N >> 1u;
  constexpr uint ROW_STRIDE_W = OT * PACKED_W;
  constexpr uint XP_STR = 132u;
  const device uint* wp = (const device uint*)(trellis_u16 + tr_base) + (blk * 8u + sg) * PACKED_W;
  for (uint bk = 0u; bk < K_H128; bk++) {
    const uint q = bk * 32u + uint(lane);
    const float4 sv = float4(su4[q]);
    for (uint s_i = sg; s_i < cnt; s_i += 8u) {
      const uint row = DIV_TOPK ? (tg_slots[s_i] / STQ_TOPK) : tg_slots[s_i];
      const device float4* x4 = (const device float4*)(x_in + row * K_DIM);
      ((threadgroup half4*)(xp + s_i * XP_STR))[lane] = half4(stq_h128_simd(x4[q] * sv, lane));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint tkl = 0u; tkl < 8u; tkl++) {
      half2 p0, p1, p2, p3;
      stq_smat_tile_n<N>(wp, g, p0, p1, p2, p3);
      simdgroup_matrix<half, 8, 8> a00 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
      simdgroup_matrix<half, 8, 8> a01 = a00, a10 = a00, a11 = a00;
      a00.thread_elements()[0] = p0.x; a00.thread_elements()[1] = p0.y;
      a01.thread_elements()[0] = p1.x; a01.thread_elements()[1] = p1.y;
      a10.thread_elements()[0] = p2.x; a10.thread_elements()[1] = p2.y;
      a11.thread_elements()[0] = p3.x; a11.thread_elements()[1] = p3.y;
      const uint ko = tkl * 16u;
      {
        simdgroup_matrix<half, 8, 8> b0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h), b1 = b0;
        b0.thread_elements()[0] = xp[r0_0 + ko];      b0.thread_elements()[1] = xp[r1_0 + ko];
        b1.thread_elements()[0] = xp[r0_0 + ko + 8u]; b1.thread_elements()[1] = xp[r1_0 + ko + 8u];
        simdgroup_multiply_accumulate(acc00, a00, b0, acc00);
        simdgroup_multiply_accumulate(acc00, a01, b1, acc00);
        simdgroup_multiply_accumulate(acc10, a10, b0, acc10);
        simdgroup_multiply_accumulate(acc10, a11, b1, acc10);
      }
      if (has_hi) {
        simdgroup_matrix<half, 8, 8> b0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h), b1 = b0;
        b0.thread_elements()[0] = xp[r0_1 + ko];      b0.thread_elements()[1] = xp[r1_1 + ko];
        b1.thread_elements()[0] = xp[r0_1 + ko + 8u]; b1.thread_elements()[1] = xp[r1_1 + ko + 8u];
        simdgroup_multiply_accumulate(acc01, a00, b0, acc01);
        simdgroup_multiply_accumulate(acc01, a01, b1, acc01);
        simdgroup_multiply_accumulate(acc11, a10, b0, acc11);
        simdgroup_multiply_accumulate(acc11, a11, b1, acc11);
      }
      wp += ROW_STRIDE_W;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 16-byte grouped-expert MMA work item for M2 prefill (aliases s.stq_tasks buffer).
struct StqMoeTile {
  uint eid;
  uint start;
  uint count;
  uint _pad;
};

"#,
    );
}
