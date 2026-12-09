use super::*;

pub(super) fn emit_ragged_moe_kernels(s: &mut String, cfg: &ModelCfg) {
    // Shared pair-grouped 2-output-tile GEMV helper for ragged MoE (templated on rate N and count C in {1, 2}).
    // Each of the 4 simdgroups owns 2 output tiles (32 output cols) -> 4 * 32 = 128 cols = 1 complete H128 block.
    // All accumulators are scoped inside each rate case -> zero register union across rates and zero allocas.
    s.push_str(
        r#"// 2-output-tile GEMV helper for ragged MoE: 1 simdgroup owns 2 output tiles (32 cols), C in {1, 2} tokens.
template<uint N, uint C, uint IT, uint OT>
__attribute__((always_inline)) static inline void stq_rag_2ot(
    const device uint* trellis_e,
    const threadgroup half* xp0,
    const threadgroup half* xp1,
    threadgroup float* out0,
    threadgroup float* out1,
    uint ot0,
    uint sg,
    ushort lane) {
  constexpr uint PACKED_W = N >> 1u;
  constexpr uint ROW_STRIDE_W = OT * PACKED_W;
  const uint prow = (uint(lane) & 3u) * 2u;
  const uint pcol = uint(lane) >> 2u;
  const device uint* wp = trellis_e + ot0 * PACKED_W;
  float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
  float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
  float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
  float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
  for (uint tk = 0u; tk < IT; tk++) {
    const uint kb = tk * 16u;
    const float x00 = float(xp0[kb + prow]), x01 = float(xp0[kb + prow + 1u]);
    const float x02 = float(xp0[kb + prow + 8u]), x03 = float(xp0[kb + prow + 9u]);
    float y00 = 0.0f, y01 = 0.0f, y02 = 0.0f, y03 = 0.0f;
    if (C == 2u) {
      y00 = float(xp1[kb + prow]); y01 = float(xp1[kb + prow + 1u]);
      y02 = float(xp1[kb + prow + 8u]); y03 = float(xp1[kb + prow + 9u]);
    }
    // Output tile 0
    {
      const uint2 bits = stq_lane_read<N>(wp, uint(lane));
      const float2 w0 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 0u)>(bits), stq_word_at<stq_lane_sh(N, 1u)>(bits)));
      const float2 w1 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 2u)>(bits), stq_word_at<stq_lane_sh(N, 3u)>(bits)));
      const float2 w2 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 4u)>(bits), stq_word_at<stq_lane_sh(N, 5u)>(bits)));
      const float2 w3 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 6u)>(bits), stq_word_at<stq_lane_sh(N, 7u)>(bits)));
      a00 = fma(x00, w0.x, fma(x02, w1.x, a00));
      a01 = fma(x01, w0.y, fma(x03, w1.y, a01));
      a02 = fma(x00, w2.x, fma(x02, w3.x, a02));
      a03 = fma(x01, w2.y, fma(x03, w3.y, a03));
      if (C == 2u) {
        b00 = fma(y00, w0.x, fma(y02, w1.x, b00));
        b01 = fma(y01, w0.y, fma(y03, w1.y, b01));
        b02 = fma(y00, w2.x, fma(y02, w3.x, b02));
        b03 = fma(y01, w2.y, fma(y03, w3.y, b03));
      }
    }
    // Output tile 1
    {
      const uint2 bits = stq_lane_read<N>(wp + PACKED_W, uint(lane));
      const float2 w0 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 0u)>(bits), stq_word_at<stq_lane_sh(N, 1u)>(bits)));
      const float2 w1 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 2u)>(bits), stq_word_at<stq_lane_sh(N, 3u)>(bits)));
      const float2 w2 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 4u)>(bits), stq_word_at<stq_lane_sh(N, 5u)>(bits)));
      const float2 w3 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 6u)>(bits), stq_word_at<stq_lane_sh(N, 7u)>(bits)));
      a10 = fma(x00, w0.x, fma(x02, w1.x, a10));
      a11 = fma(x01, w0.y, fma(x03, w1.y, a11));
      a12 = fma(x00, w2.x, fma(x02, w3.x, a12));
      a13 = fma(x01, w2.y, fma(x03, w3.y, a13));
      if (C == 2u) {
        b10 = fma(y00, w0.x, fma(y02, w1.x, b10));
        b11 = fma(y01, w0.y, fma(y03, w1.y, b11));
        b12 = fma(y00, w2.x, fma(y02, w3.x, b12));
        b13 = fma(y01, w2.y, fma(y03, w3.y, b13));
      }
    }
    wp += ROW_STRIDE_W;
  }
  const uint col_base = sg * 32u;
  {
    float c0 = a00 + a01, c1 = a02 + a03, c2 = a10 + a11, c3 = a12 + a13;
    c0 += simd_shuffle_xor(c0, 1u); c1 += simd_shuffle_xor(c1, 1u);
    c2 += simd_shuffle_xor(c2, 1u); c3 += simd_shuffle_xor(c3, 1u);
    c0 += simd_shuffle_xor(c0, 2u); c1 += simd_shuffle_xor(c1, 2u);
    c2 += simd_shuffle_xor(c2, 2u); c3 += simd_shuffle_xor(c3, 2u);
    if ((lane & 3u) == 0u) {
      out0[col_base + pcol] = stq_out(c0);
      out0[col_base + pcol + 8u] = stq_out(c1);
      out0[col_base + 16u + pcol] = stq_out(c2);
      out0[col_base + 16u + pcol + 8u] = stq_out(c3);
    }
  }
  if (C == 2u) {
    float c0 = b00 + b01, c1 = b02 + b03, c2 = b10 + b11, c3 = b12 + b13;
    c0 += simd_shuffle_xor(c0, 1u); c1 += simd_shuffle_xor(c1, 1u);
    c2 += simd_shuffle_xor(c2, 1u); c3 += simd_shuffle_xor(c3, 1u);
    c0 += simd_shuffle_xor(c0, 2u); c1 += simd_shuffle_xor(c1, 2u);
    c2 += simd_shuffle_xor(c2, 2u); c3 += simd_shuffle_xor(c3, 2u);
    if ((lane & 3u) == 0u) {
      out1[col_base + pcol] = stq_out(c0);
      out1[col_base + pcol + 8u] = stq_out(c1);
      out1[col_base + 16u + pcol] = stq_out(c2);
      out1[col_base + 16u + pcol + 8u] = stq_out(c3);
    }
  }
}

// K-split 2-output-tile GEMV helper for the gate/up pass of k_stq_egu_rag: the SG accumulates its tile pair over the
// K-tile rows tk = ks, ks + NKS, ... (same per-row arithmetic as stq_rag_2ot) and returns the quad-reduced, unscaled
// partial sums of output columns (pcol, pcol + 8) of tile 0 and tile 1 for token 0 (c*) and token 1 (d*, C == 2).
template<uint N, uint C, uint IT, uint OT, uint NKS>
__attribute__((always_inline)) static inline void stq_rag_2ot_ks(
    const device uint* trellis_e,
    const threadgroup half* xp0,
    const threadgroup half* xp1,
    uint ot0, uint ks, ushort lane,
    thread float4& c, thread float4& d) {
  constexpr uint PACKED_W = N >> 1u;
  constexpr uint ROW_STRIDE_W = OT * PACKED_W;
  const uint prow = (uint(lane) & 3u) * 2u;
  const device uint* wp = trellis_e + (ks * ROW_STRIDE_W + ot0 * PACKED_W);
  // One FP32 accumulator per (token, tile, output column): (pcol, pcol + 8) of tile 0 and tile 1.
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (uint tk = ks; tk < IT; tk += NKS) {
    const uint kb = tk * 16u + prow;
    // FP16 x_prep pairs (kb even -> 4 B aligned threadgroup half2 loads); widened at each FMA.
    const half2 xa = *(const threadgroup half2*)(xp0 + kb);
    const half2 xb = *(const threadgroup half2*)(xp0 + kb + 8u);
    half2 ya = half2(0.0h), yb = half2(0.0h);
    if (C == 2u) {
      ya = *(const threadgroup half2*)(xp1 + kb);
      yb = *(const threadgroup half2*)(xp1 + kb + 8u);
    }
#define x00 float(xa.x)
#define x01 float(xa.y)
#define x02 float(xb.x)
#define x03 float(xb.y)
#define y00 float(ya.x)
#define y01 float(ya.y)
#define y02 float(yb.x)
#define y03 float(yb.y)
    {
      const uint2 bits = stq_lane_read<N>(wp, uint(lane));
      const float2 w0 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 0u)>(bits), stq_word_at<stq_lane_sh(N, 1u)>(bits)));
      const float2 w1 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 2u)>(bits), stq_word_at<stq_lane_sh(N, 3u)>(bits)));
      const float2 w2 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 4u)>(bits), stq_word_at<stq_lane_sh(N, 5u)>(bits)));
      const float2 w3 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 6u)>(bits), stq_word_at<stq_lane_sh(N, 7u)>(bits)));
      a0 = fma(x03, w1.y, fma(x02, w1.x, fma(x01, w0.y, fma(x00, w0.x, a0))));
      a1 = fma(x03, w3.y, fma(x02, w3.x, fma(x01, w2.y, fma(x00, w2.x, a1))));
      if (C == 2u) {
        b0 = fma(y03, w1.y, fma(y02, w1.x, fma(y01, w0.y, fma(y00, w0.x, b0))));
        b1 = fma(y03, w3.y, fma(y02, w3.x, fma(y01, w2.y, fma(y00, w2.x, b1))));
      }
    }
    {
      const uint2 bits = stq_lane_read<N>(wp + PACKED_W, uint(lane));
      const float2 w0 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 0u)>(bits), stq_word_at<stq_lane_sh(N, 1u)>(bits)));
      const float2 w1 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 2u)>(bits), stq_word_at<stq_lane_sh(N, 3u)>(bits)));
      const float2 w2 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 4u)>(bits), stq_word_at<stq_lane_sh(N, 5u)>(bits)));
      const float2 w3 = stq_decode2_n<N>(uint2(stq_word_at<stq_lane_sh(N, 6u)>(bits), stq_word_at<stq_lane_sh(N, 7u)>(bits)));
      a2 = fma(x03, w1.y, fma(x02, w1.x, fma(x01, w0.y, fma(x00, w0.x, a2))));
      a3 = fma(x03, w3.y, fma(x02, w3.x, fma(x01, w2.y, fma(x00, w2.x, a3))));
      if (C == 2u) {
        b2 = fma(y03, w1.y, fma(y02, w1.x, fma(y01, w0.y, fma(y00, w0.x, b2))));
        b3 = fma(y03, w3.y, fma(y02, w3.x, fma(y01, w2.y, fma(y00, w2.x, b3))));
      }
    }
#undef x00
#undef x01
#undef x02
#undef x03
#undef y00
#undef y01
#undef y02
#undef y03
    wp += NKS * ROW_STRIDE_W;
  }
  c = float4(a0, a1, a2, a3);
  c += float4(simd_shuffle_xor(c.x, 1u), simd_shuffle_xor(c.y, 1u), simd_shuffle_xor(c.z, 1u), simd_shuffle_xor(c.w, 1u));
  c += float4(simd_shuffle_xor(c.x, 2u), simd_shuffle_xor(c.y, 2u), simd_shuffle_xor(c.z, 2u), simd_shuffle_xor(c.w, 2u));
  if (C == 2u) {
    d = float4(b0, b1, b2, b3);
    d += float4(simd_shuffle_xor(d.x, 1u), simd_shuffle_xor(d.y, 1u), simd_shuffle_xor(d.z, 1u), simd_shuffle_xor(d.w, 1u));
    d += float4(simd_shuffle_xor(d.x, 2u), simd_shuffle_xor(d.y, 2u), simd_shuffle_xor(d.z, 2u), simd_shuffle_xor(d.w, 2u));
  }
}

// Full two-pass (gate, up) body of k_stq_egu_rag for one rate N and member count C (K-split, deterministic reduce).
// Instantiated per (N, C) inside the kernel's switch so each case keeps only its own loop invariants live.
template<uint N, uint C, uint NSG, uint NKS>
__attribute__((always_inline)) static inline void stq_egu_body(
    const device ushort* trellis_gu, const device half* suh_gu, ulong suh_off, ulong tr_off,
    const device float* x, uint tok0, uint tok1,
    threadgroup float* sm, threadgroup float* out_g, threadgroup float* out_u,
    uint ot0, uint tp, uint ks, uint sg, ushort lane) {
  threadgroup half* x_prep = (threadgroup half*)sm;
  // x_prep build in the contiguous lane layout (lane owns elements p + 4 lane + {0..3}): the normalized H128 is the
  // tensor product of per-index-bit butterflies, so stq_h128_simd (cross-lane bits, then the in-register H4) gives the
  // natural-order result for this layout too, with one vector access per array. Alignment: x rows and x_prep are
  // 16 B / 8 B aligned (D % 128 == 0); suh_off % 4 == 0 is asserted by the host loader (half4 loads).
  const device float4* x40 = (const device float4*)(x + tok0 * STQ_D);
  const device float4* x41 = (const device float4*)(x + tok1 * STQ_D);
  threadgroup half4* xp4 = (threadgroup half4*)sm;
  #pragma clang loop unroll(disable)
  for (uint pass = 0u; pass < 2u; pass++) {
    const device half4* su4 = (const device half4*)(suh_gu + suh_off + pass * STQ_D);
    for (uint b = sg; b < STQ_D_H128; b += NSG) {
      const uint q = b * 32u + uint(lane);
      const float4 sv = float4(su4[q]);
      xp4[q] = half4(stq_h128_simd(x40[q] * sv, lane));
      if (C == 2u) {
        xp4[STQ_D / 4u + q] = half4(stq_h128_simd(x41[q] * sv, lane));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr ulong PASS_U16_OFF = ulong(STQ_GU_TILES) * ulong(N);
    const device uint* tr_p = (const device uint*)(trellis_gu + tr_off + ((pass != 0u) ? PASS_U16_OFF : 0ul));
    float4 c = float4(0.0f), d = float4(0.0f);
    stq_rag_2ot_ks<N, C, STQ_IT_D, STQ_OT_I, NKS>(tr_p, x_prep, x_prep + STQ_D, ot0, ks, lane, c, d);
    // Every SG has finished reading x_prep: the region becomes the K-split partial buffer red[ks][member][128]
    // (placed at a pass-dependent offset inside the x_prep region: keeps its addresses inside the pass loop).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint red0 = pass * (STQ_D - NKS * 256u);
    if ((lane & 3u) == 0u) {
      const uint rb = red0 + ks * 256u + tp * 32u + (uint(lane) >> 2u);
      sm[rb] = c.x; sm[rb + 8u] = c.y; sm[rb + 16u] = c.z; sm[rb + 24u] = c.w;
      if (C == 2u) {
        sm[rb + 128u] = d.x; sm[rb + 136u] = d.y; sm[rb + 144u] = d.z; sm[rb + 152u] = d.w;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < C) {
      // Contiguous column layout: lane owns columns 4 lane + {0..3} (one float4 per partial; red0 and sg * 128 are
      // multiples of 4 floats and sm is float4-backed, so the views are 16 B aligned).
      const threadgroup float4* rp4 = (const threadgroup float4*)(sm + red0 + sg * 128u) + lane;
      float4 v = rp4[0];
      for (uint k = 1u; k < NKS; k++) {
        v += rp4[k * 64u];
      }
      threadgroup float4* out_p4 = (threadgroup float4*)(((pass == 0u) ? out_g : out_u) + sg * 128u);
      out_p4[lane] = float4(stq_out(v.x), stq_out(v.y), stq_out(v.z), stq_out(v.w));
    }
    // The next pass overwrites sm with its x_prep only after every SG is past the reduction reads.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Pure K-tile loop helper shared by k_stq_egu_gu[_m1] (Multi-TG Split-K) and k_stq_edn_rag[_m1].
// H128_pre is hoisted once before switch(rate_n) in the caller -> zero barriers inside switch, single-pair half2 decode,
// pure 32-bit K/O offsets (zero i64mul, zero i64sh).
template<uint N, uint C, uint OT, uint K_TILES, uint NKS>
__attribute__((always_inline)) static inline void stq_rag_2ot_lean(
    const device ushort* trellis_u16, ulong tr_off, ulong pass_u16_off,
    const threadgroup half* xp0, const threadgroup half* xp1,
    uint ot0, uint sk, uint ks, ushort lane,
    thread float4& c, thread float4& d) {
  constexpr uint PACKED_W = N >> 1u;
  constexpr uint ROW_STRIDE_W = OT * PACKED_W;
  constexpr uint SK_STRIDE_W = K_TILES * ROW_STRIDE_W;
  const device uint* tr_p = (const device uint*)(trellis_u16 + tr_off + pass_u16_off);
  const device uint* wp = tr_p + (sk * SK_STRIDE_W + ks * ROW_STRIDE_W + ot0 * PACKED_W);
  const uint prow = (uint(lane) & 3u) * 2u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (uint tk = ks; tk < K_TILES; tk += NKS) {
    const uint kb = tk * 16u + prow;
    const half2 xa = *(const threadgroup half2*)(xp0 + kb);
    const half2 xb = *(const threadgroup half2*)(xp0 + kb + 8u);
    half2 ya = half2(0.0h), yb = half2(0.0h);
    if (C == 2u) {
      ya = *(const threadgroup half2*)(xp1 + kb);
      yb = *(const threadgroup half2*)(xp1 + kb + 8u);
    }
    {
      const uint2 bits = stq_lane_read<N>(wp, uint(lane));
      { const half2 w = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 0u)>(bits), stq_word_at<stq_lane_sh(N, 1u)>(bits)));
        a0 = fma(float(xa.y), float(w.y), fma(float(xa.x), float(w.x), a0));
        if (C == 2u) b0 = fma(float(ya.y), float(w.y), fma(float(ya.x), float(w.x), b0)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 2u)>(bits), stq_word_at<stq_lane_sh(N, 3u)>(bits)));
        a0 = fma(float(xb.y), float(w.y), fma(float(xb.x), float(w.x), a0));
        if (C == 2u) b0 = fma(float(yb.y), float(w.y), fma(float(yb.x), float(w.x), b0)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 4u)>(bits), stq_word_at<stq_lane_sh(N, 5u)>(bits)));
        a1 = fma(float(xa.y), float(w.y), fma(float(xa.x), float(w.x), a1));
        if (C == 2u) b1 = fma(float(ya.y), float(w.y), fma(float(ya.x), float(w.x), b1)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 6u)>(bits), stq_word_at<stq_lane_sh(N, 7u)>(bits)));
        a1 = fma(float(xb.y), float(w.y), fma(float(xb.x), float(w.x), a1));
        if (C == 2u) b1 = fma(float(yb.y), float(w.y), fma(float(yb.x), float(w.x), b1)); }
    }
    {
      const uint2 bits = stq_lane_read<N>(wp + PACKED_W, uint(lane));
      { const half2 w = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 0u)>(bits), stq_word_at<stq_lane_sh(N, 1u)>(bits)));
        a2 = fma(float(xa.y), float(w.y), fma(float(xa.x), float(w.x), a2));
        if (C == 2u) b2 = fma(float(ya.y), float(w.y), fma(float(ya.x), float(w.x), b2)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 2u)>(bits), stq_word_at<stq_lane_sh(N, 3u)>(bits)));
        a2 = fma(float(xb.y), float(w.y), fma(float(xb.x), float(w.x), a2));
        if (C == 2u) b2 = fma(float(yb.y), float(w.y), fma(float(yb.x), float(w.x), b2)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 4u)>(bits), stq_word_at<stq_lane_sh(N, 5u)>(bits)));
        a3 = fma(float(xa.y), float(w.y), fma(float(xa.x), float(w.x), a3));
        if (C == 2u) b3 = fma(float(ya.y), float(w.y), fma(float(ya.x), float(w.x), b3)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_word_at<stq_lane_sh(N, 6u)>(bits), stq_word_at<stq_lane_sh(N, 7u)>(bits)));
        a3 = fma(float(xb.y), float(w.y), fma(float(xb.x), float(w.x), a3));
        if (C == 2u) b3 = fma(float(yb.y), float(w.y), fma(float(yb.x), float(w.x), b3)); }
    }
    wp += NKS * ROW_STRIDE_W;
  }
  c = float4(a0, a1, a2, a3);
  c += float4(simd_shuffle_xor(c.x, 1u), simd_shuffle_xor(c.y, 1u), simd_shuffle_xor(c.z, 1u), simd_shuffle_xor(c.w, 1u));
  c += float4(simd_shuffle_xor(c.x, 2u), simd_shuffle_xor(c.y, 2u), simd_shuffle_xor(c.z, 2u), simd_shuffle_xor(c.w, 2u));
  if (C == 2u) {
    d = float4(b0, b1, b2, b3);
    d += float4(simd_shuffle_xor(d.x, 1u), simd_shuffle_xor(d.y, 1u), simd_shuffle_xor(d.z, 1u), simd_shuffle_xor(d.w, 1u));
    d += float4(simd_shuffle_xor(d.x, 2u), simd_shuffle_xor(d.y, 2u), simd_shuffle_xor(d.z, 2u), simd_shuffle_xor(d.w, 2u));
  }
}

// Pair-grouped ragged MoE planner (1 TG x STQ_NUM_EXPERTS threads).
// Deduplicates active expert slots across M <= 6 tokens (splitting any count c into ceil(c/2) pairs of <= 2),
// skips out-of-range expert IDs (>= ne) without aliasing, handles w == 0 / empty input explicitly with
// n_tasks = 0 and grid.x = 0, and guarantees exact 1-to-1 initialization of tasks[0..n_tasks].
// cfg = (M_max, use_ctl_w, num_experts, 0).
kernel void k_stq_moe_plan(
    device const uint* eid [[buffer(0)]],
    device const uint* ctl [[buffer(1)]],
    device StqMoeTask* tasks [[buffer(2)]],
"#,
    );
    let plan_nsg = cfg.ne / 32;
    let i_h128 = cfg.i_h128();
    let d_h128 = cfg.d_h128();
    let (egu_nsg, egu_nks, egu_threads) = (4 * STQ_EGU_NKS, STQ_EGU_NKS, STQ_EGU_THREADS);
    let egu_gu_sk = STQ_EGU_GU_SK;
    let egu_gu_z = 2 * STQ_EGU_GU_SK;
    let egu_gu_threads = STQ_EGU_GU_THREADS;
    let egu_act_threads = STQ_EGU_ACT_THREADS;
    let edn_threads = STQ_EDN_THREADS;
    let egu_gu_src = egu_gu_msl("k_stq_egu_gu", cfg, STQ_EGU_GU_NKS);
    let egu_gu_m1_src = egu_gu_m1_msl("k_stq_egu_gu_m1", cfg, STQ_EGU_GU_NKS);
    let edn_rag_src = edn_rag_msl("k_stq_edn_rag", cfg, STQ_EDN_NKS, false);
    let edn_rag_m1_src = edn_rag_msl("k_stq_edn_rag_m1", cfg, STQ_EDN_NKS, true);
    assert!(
        egu_nks * 256 <= cfg.d,
        "egu K-split partials ({egu_nks} x 2 x 128 floats) must fit the x_prep region (D={})",
        cfg.d
    );
    write!(
        s,
        r#"    device uint* ia_egu [[buffer(3)]],
    device uint* ia_edn [[buffer(4)]],
    device uint* n_tasks_out [[buffer(5)]],
    constant uint4& cfg [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  threadgroup uint s_eid[STQ_MAX_SLOTS];
  threadgroup uint sg_tot[{plan_nsg}];
  const uint m_max = min(cfg.x, 6u);
  const uint m_ctl = (m_max == 0u) ? 0u : ((cfg.y != 0u && ctl[3] != 0u) ? min(ctl[3], m_max) : m_max);
  const uint nslots = min(m_ctl * STQ_TOPK, STQ_MAX_SLOTS);
  const uint ne = min(cfg.z, STQ_NUM_EXPERTS);
  if (tid < nslots) {{
    const uint e = eid[tid];
    s_eid[tid] = (e < ne) ? e : 0xFFFFFFFFu;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 1: count valid slots hitting expert `tid` (zero alloca; supports up to STQ_MAX_SLOTS colliding on 1 expert).
  uint c = 0u;
  if (tid < ne) {{
    for (uint s = 0u; s < nslots; s++) {{
      if (s_eid[s] == tid) c++;
    }}
  }}
  const uint nt = (c + 1u) >> 1u;
  const uint lx = simd_prefix_exclusive_sum(nt);
  if (lane == 31u) sg_tot[sg] = lx + nt;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sg_off = 0u;
  for (uint k = 0u; k < sg; k++) sg_off += sg_tot[k];
  const uint base = sg_off + lx;

  // Pass 2: emit every pair 0..nt with exact 1-to-1 equality between advertised n_tasks and initialized tasks.
  if (nt > 0u) {{
    uint out_idx = base;
    uint pair_cnt = 0u;
    uint first_slot = 0u;
    for (uint s = 0u; s < nslots; s++) {{
      if (s_eid[s] == tid) {{
        if (pair_cnt == 0u) {{
          first_slot = s;
          pair_cnt = 1u;
        }} else {{
          if (out_idx < STQ_MOE_MAX_TASKS) {{
            tasks[out_idx] = {{ tid, 2u, first_slot, s }};
          }}
          out_idx++;
          pair_cnt = 0u;
        }}
      }}
    }}
    if (pair_cnt == 1u && out_idx < STQ_MOE_MAX_TASKS) {{
      tasks[out_idx] = {{ tid, 1u, first_slot, first_slot }};
    }}
  }}

  if (tid == 0u) {{
    uint total = 0u;
    for (uint k = 0u; k < {plan_nsg}u; k++) total += sg_tot[k];
    const uint n_clamped = min(total, STQ_MOE_MAX_TASKS);
    n_tasks_out[0] = n_clamped;
    // Clamped indirect dispatch args: grid.x = 0 and grid.y = 0 when empty; never exceed ({i_h128}, 64, {egu_gu_z}) / ({d_h128}, 64, 1).
    // ia_egu[0..3] (offset 0): split gate/up + Split-K grid (I_H128, n_tasks, 2 * STQ_EGU_GU_SK) for k_stq_egu_gu[_m1].
    // ia_egu[4..7] (offset 16): single-z grid (I_H128, n_tasks, 1) for k_stq_egu_act & legacy k_stq_egu_rag.
    ia_egu[0] = (n_clamped == 0u) ? 0u : {i_h128}u;  ia_egu[1] = n_clamped; ia_egu[2] = (n_clamped == 0u) ? 0u : {egu_gu_z}u; ia_egu[3] = 0u;
    ia_egu[4] = (n_clamped == 0u) ? 0u : {i_h128}u;  ia_egu[5] = n_clamped; ia_egu[6] = (n_clamped == 0u) ? 0u : 1u; ia_egu[7] = 0u;
    ia_edn[0] = (n_clamped == 0u) ? 0u : {d_h128}u; ia_edn[1] = n_clamped; ia_edn[2] = 1u;
  }}
}}

// Batched prefill pair-grouped ragged MoE planner (1 TG x STQ_NUM_EXPERTS threads, M <= 32, M*TOPK <= 320).
// Hard GPU-side clamp on indirect dispatch grid: y <= STQ_MOE_PREFILL_MAX_TASKS (320), x = 0 when empty.
// cfg = (M_act, num_experts, 0, 0).
kernel void k_stq_moe_plan_m32(
    device const uint* eid [[buffer(0)]],
    device StqMoeTask* tasks [[buffer(1)]],
    device uint* ia_egu [[buffer(2)]],
    device uint* ia_edn [[buffer(3)]],
    device uint* n_tasks_out [[buffer(4)]],
    constant uint4& cfg [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  threadgroup uint s_eid[320];
  threadgroup uint sg_tot[{plan_nsg}];
  const uint m_act = min(cfg.x, 32u);
  const uint nslots = min(m_act * STQ_TOPK, STQ_PREFILL_MAX_SLOTS);
  const uint ne = min(cfg.y, STQ_NUM_EXPERTS);
  for (uint idx = tid; idx < nslots; idx += STQ_NUM_EXPERTS) {{
    const uint e = eid[idx];
    s_eid[idx] = (e < ne) ? e : 0xFFFFFFFFu;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint c = 0u;
  if (tid < ne) {{
    for (uint s = 0u; s < nslots; s++) {{
      if (s_eid[s] == tid) c++;
    }}
  }}
  const uint nt = (c + 1u) >> 1u;
  const uint lx = simd_prefix_exclusive_sum(nt);
  if (lane == 31u) sg_tot[sg] = lx + nt;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sg_off = 0u;
  for (uint k = 0u; k < sg; k++) sg_off += sg_tot[k];
  const uint base = sg_off + lx;

  if (nt > 0u) {{
    uint out_idx = base;
    uint pair_cnt = 0u;
    uint first_slot = 0u;
    for (uint s = 0u; s < nslots; s++) {{
      if (s_eid[s] == tid) {{
        if (pair_cnt == 0u) {{
          first_slot = s;
          pair_cnt = 1u;
        }} else {{
          if (out_idx < STQ_MOE_PREFILL_MAX_TASKS) {{
            tasks[out_idx] = {{ tid, 2u, first_slot, s }};
          }}
          out_idx++;
          pair_cnt = 0u;
        }}
      }}
    }}
    if (pair_cnt == 1u && out_idx < STQ_MOE_PREFILL_MAX_TASKS) {{
      tasks[out_idx] = {{ tid, 1u, first_slot, first_slot }};
    }}
  }}

  if (tid == 0u) {{
    uint total = 0u;
    for (uint k = 0u; k < {plan_nsg}u; k++) total += sg_tot[k];
    const uint n_clamped = min(total, STQ_MOE_PREFILL_MAX_TASKS);
    n_tasks_out[0] = n_clamped;
    ia_egu[0] = (n_clamped == 0u) ? 0u : {i_h128}u;  ia_egu[1] = n_clamped; ia_egu[2] = (n_clamped == 0u) ? 0u : {egu_gu_z}u; ia_egu[3] = 0u;
    ia_egu[4] = (n_clamped == 0u) ? 0u : {i_h128}u;  ia_egu[5] = n_clamped; ia_egu[6] = (n_clamped == 0u) ? 0u : 1u; ia_egu[7] = 0u;
    ia_edn[0] = (n_clamped == 0u) ? 0u : {d_h128}u; ia_edn[1] = n_clamped; ia_edn[2] = 1u;
  }}
}}

// Single indirect-dispatch ragged gate+up+SwiGLU kernel: grid ({i_h128}, n_tasks, 1) x {egu_threads} threads
// ({egu_nsg} SGs = 4 tile pairs x {egu_nks} K-splits). Reads contiguous gate/up pool (trellis_gu, suh_gu, svh_gu) indexed by
// em_g[eid], computes BOTH gate and up for the 128-col output block `tgp.x`, applies output H128 + svh, and writes
// act[slot * STQ_I + col] = silu(g) * u. Per pass all SGs build x_prep (pass suh), each SG accumulates its tile pair over
// K-tile rows tk = ks (mod {egu_nks}), the quad-reduced K-split partials go to the (then dead) x_prep region and SGs < cnt
// sum them in fixed ks order (deterministic) into out_g / out_u.
// Accepts both decode M<=6 (`k_stq_moe_plan`, <= 64 tasks) and prefill M<=32 (`k_stq_moe_plan_m32`, <= 320 tasks).
kernel void k_stq_egu_rag(
    device const ushort* trellis_gu [[buffer(0)]],
    device const half* suh_gu [[buffer(1)]],
    device const half* svh_gu [[buffer(2)]],
    device const StqExpertMeta* em_g [[buffer(3)]],
    device const float* x [[buffer(4)]],
    device float* act [[buffer(5)]],
    device const StqMoeTask* tasks [[buffer(6)]],
    device const uint* n_tasks_buf [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint n_tasks = min(n_tasks_buf[0], STQ_MOE_PREFILL_MAX_TASKS);
  const uint blk = tgp.x, ti = tgp.y;
  // Threadgroup-uniform early return before any threadgroup_barrier.
  if (n_tasks == 0u || blk >= {i_h128}u || ti >= n_tasks) return;

  const StqMoeTask task = tasks[ti];
  if (task.eid >= STQ_NUM_EXPERTS || task.count == 0u || task.count > 2u || task.slot0 >= STQ_PREFILL_MAX_SLOTS || task.slot1 >= STQ_PREFILL_MAX_SLOTS) return;
  const uint eid = task.eid;
  const uint cnt = task.count;
  const uint slot0 = task.slot0;
  const uint slot1 = task.slot1;
  const uint tok0 = slot0 / STQ_TOPK;
  const uint tok1 = slot1 / STQ_TOPK;
  const StqExpertMeta em = em_g[eid];
  const uint rate_n = uint(em.rate_n);
  const uint tp = sg & 3u;
  const uint ks = sg >> 2u;
  const uint ot0 = blk * 8u + tp * 2u;

  // TG memory: sm = x_prep[2][STQ_D] (half view), reused as red[{egu_nks}][2][128] floats; out_g / out_u [2][128].
  // float4-backed so the half4 / float4 views below are 16 B aligned.
  threadgroup float4 sm4[STQ_D / 4u];
  threadgroup float4 out_g4[64];
  threadgroup float4 out_u4[64];
  threadgroup float* sm = (threadgroup float*)sm4;
  threadgroup float* out_g = (threadgroup float*)out_g4;
  threadgroup float* out_u = (threadgroup float*)out_u4;

  // Pass 0 = gate_proj, Pass 1 = up_proj (contiguous [gate | up] per expert in pool); rate_n / cnt are TG-uniform.
  if (cnt <= 1u) {{
    switch (rate_n) {{
      case 32u: stq_egu_body<32u, 1u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 42u: stq_egu_body<42u, 1u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 48u: stq_egu_body<48u, 1u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 52u: stq_egu_body<52u, 1u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 56u: stq_egu_body<56u, 1u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 64u: stq_egu_body<64u, 1u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 72u: stq_egu_body<72u, 1u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 80u: stq_egu_body<80u, 1u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 96u: stq_egu_body<96u, 1u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      default: break;
    }}
  }} else {{
    switch (rate_n) {{
      case 32u: stq_egu_body<32u, 2u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 42u: stq_egu_body<42u, 2u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 48u: stq_egu_body<48u, 2u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 52u: stq_egu_body<52u, 2u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 56u: stq_egu_body<56u, 2u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 64u: stq_egu_body<64u, 2u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 72u: stq_egu_body<72u, 2u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 80u: stq_egu_body<80u, 2u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      case 96u: stq_egu_body<96u, 2u, {egu_nsg}u, {egu_nks}u>(trellis_gu, suh_gu, em.suh_off, em.trellis_u16_off, x, tok0, tok1, sm, out_g, out_u, ot0, tp, ks, sg, lane); break;
      default: break;
    }}
  }}

  // Fused H128 + svh + SwiGLU epilogue (sg 0 handles member 0; sg 1 handles member 1 if cnt == 2).
  if (sg < cnt) {{
    const uint base = blk * 128u;
    const uint slot = (sg == 0u) ? slot0 : slot1;
    // Contiguous layout (lane owns columns 4 lane + 0..3): stq_h128_simd is layout-agnostic (tensor product of
    // per-index-bit butterflies). svh_off % 4 == 0 is asserted by the host loader (half4 loads).
    const device half4* svg4 = (const device half4*)(svh_gu + em.svh_off + base);
    const device half4* svu4 = svg4 + STQ_I / 4u;
    const uint mb4 = sg * 32u;
    const float4 g = stq_h128_simd(out_g4[mb4 + lane], lane) * float4(svg4[lane]);
    const float4 u = stq_h128_simd(out_u4[mb4 + lane], lane) * float4(svu4[lane]);
    const float4 yv = float4(
      (g.x / (1.0f + exp(-g.x))) * u.x,
      (g.y / (1.0f + exp(-g.y))) * u.y,
      (g.z / (1.0f + exp(-g.z))) * u.z,
      (g.w / (1.0f + exp(-g.w))) * u.w);
    // act rows are 16 B aligned (arena base, STQ_I % 4 == 0, base % 128 == 0).
    ((device float4*)(act + slot * STQ_I + base))[lane] = yv;
  }}
}}

// Multi-TG Split-K gate/up parallel ragged projection: grid ({i_h128}, n_tasks, {egu_gu_z}) x {egu_gu_threads} threads
// (pass = tgp.z & 1, sk = tgp.z >> 1; H128_pre hoisted before switch; zero chunk loop; 3 barriers; zero i64mul).
// Writes unscaled split partials to gu[((slot * 2 + pass) * {egu_gu_sk} + sk) * STQ_I + col]; followed by k_stq_egu_act.
{egu_gu_src}

// M = 1 specialized low-register (1024-1280 B smem) Multi-TG Split-K gate/up ragged projection (bitwise == k_stq_egu_gu).
{egu_gu_m1_src}

// Indirect-dispatch Split-K reduction + H128 + svh + SwiGLU activation following k_stq_egu_gu[_m1]:
// grid ({i_h128}, n_tasks, 1) x {egu_act_threads} threads (2 SGs: sg 0 = slot0, sg 1 = slot1 if count == 2).
// Zero TG memory, zero barriers.
kernel void k_stq_egu_act(
    device const half* svh_gu [[buffer(0)]],
    device const StqExpertMeta* em_g [[buffer(1)]],
    device const float* gu [[buffer(2)]],
    device float* act [[buffer(3)]],
    device const StqMoeTask* tasks [[buffer(4)]],
    device const uint* n_tasks_buf [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint n_tasks = min(n_tasks_buf[0], STQ_MOE_PREFILL_MAX_TASKS);
  const uint blk = tgp.x, ti = tgp.y;
  if (n_tasks == 0u || blk >= {i_h128}u || ti >= n_tasks) return;
  const StqMoeTask task = tasks[ti];
  if (task.eid >= STQ_NUM_EXPERTS || task.count == 0u || task.count > 2u || task.slot0 >= STQ_PREFILL_MAX_SLOTS || task.slot1 >= STQ_PREFILL_MAX_SLOTS) return;
  if (sg >= task.count) return;
  const uint slot = (sg == 0u) ? task.slot0 : task.slot1;
  const uint base = blk * 128u;
  const StqExpertMeta em = em_g[task.eid];
  const uint gb = (slot * 2u) * {egu_gu_sk}u;
  const uint ub = (slot * 2u + 1u) * {egu_gu_sk}u;
  float4 g = float4(0.0f), u = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint sk = 0u; sk < {egu_gu_sk}u; sk++) {{
    g += ((const device float4*)(gu + (gb + sk) * STQ_I + base))[lane];
    u += ((const device float4*)(gu + (ub + sk) * STQ_I + base))[lane];
  }}
  g = float4(stq_out(g.x), stq_out(g.y), stq_out(g.z), stq_out(g.w));
  u = float4(stq_out(u.x), stq_out(u.y), stq_out(u.z), stq_out(u.w));
  const device half4* svg4 = (const device half4*)(svh_gu + em.svh_off + base);
  const device half4* svu4 = svg4 + STQ_I / 4u;
  const float4 gh = stq_h128_simd(g, lane) * float4(svg4[lane]);
  const float4 uh = stq_h128_simd(u, lane) * float4(svu4[lane]);
  const float4 yv = float4(
    (gh.x / (1.0f + exp(-gh.x))) * uh.x,
    (gh.y / (1.0f + exp(-gh.y))) * uh.y,
    (gh.z / (1.0f + exp(-gh.z))) * uh.z,
    (gh.w / (1.0f + exp(-gh.w))) * uh.w);
  ((device float4*)(act + slot * STQ_I + base))[lane] = yv;
}}

// K-split ragged down_proj kernel: grid ({d_h128}, n_tasks, 1) x {edn_threads} threads.
// Uses independent em_d[eid] (supports asymmetric arm3b n_dn != n_gu and MTP ungrouped K4 n=64).
// Writes directly to k_moe_write layout: pd[(tok * (STQ_TOPK + 1) + k_slot) * STQ_D + col].
{edn_rag_src}

// M = 1 specialized low-register (1024-1280 B smem) K-split ragged down_proj kernel (bitwise == k_stq_edn_rag).
{edn_rag_m1_src}

"#
    )
    .unwrap();
}
