use super::*;

/// M2 FP32 `simdgroup_float8x8` FlashAttention-2 dense causal prefill (`k_attn_pf_dense`), batched KV writer
/// (`k_qsa_kvput_pf`), and GQA-grouped sparse QSA prefill (`k_attn_pf_qsa_g`, `G_PF = 8` on 35B / `6` on 125B).
/// Zero FP16 overflow risk, zero decode kernel edits.
pub fn attn_prefill_msl_for(nq: usize, nkv: usize) -> String {
    let gqa = nq / nkv;
    let g_pf = if gqa <= 8 { gqa } else { 6 };
    assert!(
        gqa % g_pf == 0 && g_pf >= 1 && g_pf <= 8,
        "attn_prefill_msl_for: invalid g_pf={g_pf} for gqa={gqa}"
    );
    format!(
        r#"
// M2 prefill batched KV writer (`k_qsa_kvput_pf`): grid (NKV, mt, 1) x 256 threads.
// cfg = (mt, tt0, 0, 0). Bit-exact to k_qsa_kvput / k_attn_step_qsa cache writes.
kernel void k_qsa_kvput_pf(device const float* proj [[buffer(0)]], device const ushort* kn [[buffer(2)]], device KVT* kc [[buffer(3)]], device KVT* vc [[buffer(4)]],
    device const uint* ctl [[buffer(6)]], constant uint4& cfg [[buffer(7)]],
    uint2 kt [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  const uint kh = kt.x, t = kt.y;
  if (kh >= NKV || t >= cfg.x) return;
  threadgroup float buf[HD], red[8], qmm[16];
  const uint pos = ctl[0] + cfg.y + t;
  device const float* pr = proj + t * ASTR;
  const float kv = norm_rope(pr[QROWS + kh * HD + i], buf, red, kn, i, lane, sg, float(int(pos) + as_type<int>(ctl[2])));
  const uint kr = kh * TMAX + pos;
  kv_put(kv, kc, kr, true, i, lane, sg, qmm);
  kv_put(pr[QROWS + NKV * HD + kh * HD + i], vc, kr, true, i, lane, sg, qmm);
}}

// M2 FP32 simdgroup_float8x8 FlashAttention-2 dense causal prefill (`k_attn_pf_dense`).
// Expects k_qsa_kvput to have populated K/V for [ctl[0] + tt0 .. ctl[0] + tt0 + mt_dense).
// cfg = (mt_dense, mt_tot, tt0, 0). Grid: (ceil(mt_dense / 16), NQ, 1) x 256 threads (2 row-blks x 4 HD-quarters).
// TG smem = 21,824 B (kv[16][258] + s_part[4][16][16] + p_mat[16][16] + row_m/l/corr[16]).
kernel void k_attn_pf_dense(
    device const float* proj [[buffer(0)]],
    device const ushort* qn [[buffer(1)]],
    device const KVT* kc [[buffer(3)]],
    device const KVT* vc [[buffer(4)]],
    device float* og [[buffer(5)]],
    device const uint* ctl [[buffer(6)]],
    constant uint4& cfg [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {{
  const uint mt_dense = cfg.x, mt_tot = cfg.y, tt0 = cfg.z;
  const uint m0 = tgp.x * 16u, h = tgp.y;
  if (m0 >= mt_dense || h >= NQ) return;
  const uint m_tile = min(16u, mt_dense - m0);
  const uint kh = h / (NQ / NKV);
  const uint pos0 = ctl[0] + tt0;
  const int dl = as_type<int>(ctl[2]);

  threadgroup float kv[16][258];
  threadgroup float s_part[4][16][16];
  threadgroup float p_mat[16][16];
  threadgroup float row_m[16], row_l[16], row_corr[16];
  // Reuse s_part (1024 floats) as norm_rope scratch during Q prologue.
  threadgroup float* q_buf = &s_part[0][0][0];
  threadgroup float* q_red = &s_part[1][0][0];

  for (uint r = 0u; r < m_tile; r++) {{
    const float qv = norm_rope(proj[(m0 + r) * ASTR + h * 2u * HD + tid], q_buf, q_red, qn, tid, lane, sg, float(int(pos0 + m0 + r) + dl));
    kv[r][tid] = qv;
  }}
  for (uint r = m_tile; r < 16u; r++) {{
    kv[r][tid] = 0.0f;
  }}
  if (tid < 16u) {{
    row_m[tid] = -INFINITY;
    row_l[tid] = 0.0f;
    row_corr[tid] = 1.0f;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint r_sg = sg >> 2u;
  const uint d_sg = sg & 3u;
  const uint r0_sg = r_sg * 8u;
  const uint d0_sg = d_sg * 64u;
  simdgroup_float8x8 Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q7;
  simdgroup_load(Q0, &kv[r0_sg][d0_sg + 0u],  258ul, ulong2(0), false);
  simdgroup_load(Q1, &kv[r0_sg][d0_sg + 8u],  258ul, ulong2(0), false);
  simdgroup_load(Q2, &kv[r0_sg][d0_sg + 16u], 258ul, ulong2(0), false);
  simdgroup_load(Q3, &kv[r0_sg][d0_sg + 24u], 258ul, ulong2(0), false);
  simdgroup_load(Q4, &kv[r0_sg][d0_sg + 32u], 258ul, ulong2(0), false);
  simdgroup_load(Q5, &kv[r0_sg][d0_sg + 40u], 258ul, ulong2(0), false);
  simdgroup_load(Q6, &kv[r0_sg][d0_sg + 48u], 258ul, ulong2(0), false);
  simdgroup_load(Q7, &kv[r0_sg][d0_sg + 56u], 258ul, ulong2(0), false);
  simdgroup_float8x8 O0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 O1 = O0, O2 = O0, O3 = O0, O4 = O0, O5 = O0, O6 = O0, O7 = O0;
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint k_max = pos0 + m0 + m_tile - 1u;
  for (uint k0 = 0u; k0 <= k_max; k0 += 16u) {{
    // Load K[k0..k0+16] into kv[16][258] (2 rows per SG, 8 elements per lane).
    {{
      const uint rk0 = sg, rk1 = sg + 8u;
      float4 a = float4(0.0f), b = float4(0.0f);
      if (k0 + rk0 <= k_max) kv_ld8(kc, kh * TMAX + k0 + rk0, lane, a, b);
      kv[rk0][8u * lane + 0u] = a.x; kv[rk0][8u * lane + 1u] = a.y; kv[rk0][8u * lane + 2u] = a.z; kv[rk0][8u * lane + 3u] = a.w;
      kv[rk0][8u * lane + 4u] = b.x; kv[rk0][8u * lane + 5u] = b.y; kv[rk0][8u * lane + 6u] = b.z; kv[rk0][8u * lane + 7u] = b.w;
      a = float4(0.0f); b = float4(0.0f);
      if (k0 + rk1 <= k_max) kv_ld8(kc, kh * TMAX + k0 + rk1, lane, a, b);
      kv[rk1][8u * lane + 0u] = a.x; kv[rk1][8u * lane + 1u] = a.y; kv[rk1][8u * lane + 2u] = a.z; kv[rk1][8u * lane + 3u] = a.w;
      kv[rk1][8u * lane + 4u] = b.x; kv[rk1][8u * lane + 5u] = b.y; kv[rk1][8u * lane + 6u] = b.z; kv[rk1][8u * lane + 7u] = b.w;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 S1 = S0;
    {{
      simdgroup_float8x8 Kt;
      simdgroup_load(Kt, &kv[0][d0_sg + 0u],  258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q0, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 8u],  258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q1, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 16u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q2, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 24u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q3, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 32u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q4, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 40u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q5, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 48u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q6, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 56u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q7, Kt, S0);

      simdgroup_load(Kt, &kv[8][d0_sg + 0u],  258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q0, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 8u],  258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q1, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 16u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q2, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 24u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q3, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 32u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q4, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 40u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q5, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 48u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q6, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 56u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q7, Kt, S1);
    }}
    simdgroup_store(S0, &s_part[d_sg][r0_sg][0], 16ul, ulong2(0), false);
    simdgroup_store(S1, &s_part[d_sg][r0_sg][8], 16ul, ulong2(0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load V[k0..k0+16] into kv[16][258] (K is dead) AND run exact FP32 causal online softmax for 16 rows.
    {{
      const uint rk0 = sg, rk1 = sg + 8u;
      float4 a = float4(0.0f), b = float4(0.0f);
      if (k0 + rk0 <= k_max) kv_ld8(vc, kh * TMAX + k0 + rk0, lane, a, b);
      kv[rk0][8u * lane + 0u] = a.x; kv[rk0][8u * lane + 1u] = a.y; kv[rk0][8u * lane + 2u] = a.z; kv[rk0][8u * lane + 3u] = a.w;
      kv[rk0][8u * lane + 4u] = b.x; kv[rk0][8u * lane + 5u] = b.y; kv[rk0][8u * lane + 6u] = b.z; kv[rk0][8u * lane + 7u] = b.w;
      a = float4(0.0f); b = float4(0.0f);
      if (k0 + rk1 <= k_max) kv_ld8(vc, kh * TMAX + k0 + rk1, lane, a, b);
      kv[rk1][8u * lane + 0u] = a.x; kv[rk1][8u * lane + 1u] = a.y; kv[rk1][8u * lane + 2u] = a.z; kv[rk1][8u * lane + 3u] = a.w;
      kv[rk1][8u * lane + 4u] = b.x; kv[rk1][8u * lane + 5u] = b.y; kv[rk1][8u * lane + 6u] = b.z; kv[rk1][8u * lane + 7u] = b.w;
    }}
    if (tid < 16u) {{
      const uint r = tid;
      if (r < m_tile) {{
        const uint row_pos = pos0 + m0 + r;
        float m_blk = -INFINITY;
        for (uint c = 0u; c < 16u; c++) {{
          if (k0 + c <= row_pos) {{
            const float sc = ((s_part[0][r][c] + s_part[1][r][c]) + (s_part[2][r][c] + s_part[3][r][c])) * SCALE;
            s_part[0][r][c] = sc;
            m_blk = max(m_blk, sc);
          }}
        }}
        if (m_blk > -INFINITY) {{
          const float m_old = row_m[r];
          const float m_new = max(m_old, m_blk);
          const float corr = (m_old > -INFINITY) ? exp(m_old - m_new) : 0.0f;
          float l_blk = 0.0f;
          for (uint c = 0u; c < 16u; c++) {{
            const float pv = (k0 + c <= row_pos) ? exp(s_part[0][r][c] - m_new) : 0.0f;
            p_mat[r][c] = pv;
            l_blk += pv;
          }}
          row_m[r] = m_new;
          row_l[r] = row_l[r] * corr + l_blk;
          row_corr[r] = corr;
        }} else {{
          row_corr[r] = 1.0f;
          for (uint c = 0u; c < 16u; c++) p_mat[r][c] = 0.0f;
        }}
      }} else {{
        row_corr[r] = 1.0f;
        for (uint c = 0u; c < 16u; c++) p_mat[r][c] = 0.0f;
      }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Rescale O0..O7 in registers + accumulate O += P @ V.
    const float rc = row_corr[r0_sg + fm];
    O0.thread_elements()[0] *= rc; O0.thread_elements()[1] *= rc;
    O1.thread_elements()[0] *= rc; O1.thread_elements()[1] *= rc;
    O2.thread_elements()[0] *= rc; O2.thread_elements()[1] *= rc;
    O3.thread_elements()[0] *= rc; O3.thread_elements()[1] *= rc;
    O4.thread_elements()[0] *= rc; O4.thread_elements()[1] *= rc;
    O5.thread_elements()[0] *= rc; O5.thread_elements()[1] *= rc;
    O6.thread_elements()[0] *= rc; O6.thread_elements()[1] *= rc;
    O7.thread_elements()[0] *= rc; O7.thread_elements()[1] *= rc;

    simdgroup_float8x8 P0, P1, V;
    simdgroup_load(P0, &p_mat[r0_sg][0], 16ul, ulong2(0), false);
    simdgroup_load(P1, &p_mat[r0_sg][8], 16ul, ulong2(0), false);
    simdgroup_load(V, &kv[0][d0_sg + 0u],  258ul, ulong2(0), false); simdgroup_multiply_accumulate(O0, P0, V, O0);
    simdgroup_load(V, &kv[8][d0_sg + 0u],  258ul, ulong2(0), false); simdgroup_multiply_accumulate(O0, P1, V, O0);
    simdgroup_load(V, &kv[0][d0_sg + 8u],  258ul, ulong2(0), false); simdgroup_multiply_accumulate(O1, P0, V, O1);
    simdgroup_load(V, &kv[8][d0_sg + 8u],  258ul, ulong2(0), false); simdgroup_multiply_accumulate(O1, P1, V, O1);
    simdgroup_load(V, &kv[0][d0_sg + 16u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O2, P0, V, O2);
    simdgroup_load(V, &kv[8][d0_sg + 16u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O2, P1, V, O2);
    simdgroup_load(V, &kv[0][d0_sg + 24u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O3, P0, V, O3);
    simdgroup_load(V, &kv[8][d0_sg + 24u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O3, P1, V, O3);
    simdgroup_load(V, &kv[0][d0_sg + 32u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O4, P0, V, O4);
    simdgroup_load(V, &kv[8][d0_sg + 32u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O4, P1, V, O4);
    simdgroup_load(V, &kv[0][d0_sg + 40u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O5, P0, V, O5);
    simdgroup_load(V, &kv[8][d0_sg + 40u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O5, P1, V, O5);
    simdgroup_load(V, &kv[0][d0_sg + 48u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O6, P0, V, O6);
    simdgroup_load(V, &kv[8][d0_sg + 48u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O6, P1, V, O6);
    simdgroup_load(V, &kv[0][d0_sg + 56u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O7, P0, V, O7);
    simdgroup_load(V, &kv[8][d0_sg + 56u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O7, P1, V, O7);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}

  // Store O into kv[16][258], apply sigmoid gate, and write K-sliced og[nsl(m0 + r, h * HD + tid, mt_tot)].
  simdgroup_store(O0, &kv[r0_sg][d0_sg + 0u],  258ul, ulong2(0), false);
  simdgroup_store(O1, &kv[r0_sg][d0_sg + 8u],  258ul, ulong2(0), false);
  simdgroup_store(O2, &kv[r0_sg][d0_sg + 16u], 258ul, ulong2(0), false);
  simdgroup_store(O3, &kv[r0_sg][d0_sg + 24u], 258ul, ulong2(0), false);
  simdgroup_store(O4, &kv[r0_sg][d0_sg + 32u], 258ul, ulong2(0), false);
  simdgroup_store(O5, &kv[r0_sg][d0_sg + 40u], 258ul, ulong2(0), false);
  simdgroup_store(O6, &kv[r0_sg][d0_sg + 48u], 258ul, ulong2(0), false);
  simdgroup_store(O7, &kv[r0_sg][d0_sg + 56u], 258ul, ulong2(0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = 0u; r < m_tile; r++) {{
    const float g = proj[(m0 + r) * ASTR + h * 2u * HD + HD + tid];
    og[nsl(m0 + r, h * HD + tid, mt_tot)] = (kv[r][tid] / row_l[r]) * (1.0f / (1.0f + exp(-g)));
  }}
}}

// M2 FP32 simdgroup_float8x8 GQA-grouped sparse QSA prefill (`k_attn_pf_qsa_g`, G_PF={g_pf} Q-heads/TG).
// Grid: (NQ / {g_pf}, sub_m, 1) x 128 threads (4 SGs = 4 HD-quarters of 64 dims).
// cfg = (sub_off, mt_tot, sub_m, 0). Handles both sparse (>2048) and dense (<=2048) tokens cleanly.
kernel void k_attn_pf_qsa_g(
    device const float* proj [[buffer(0)]],
    device const ushort* qn [[buffer(1)]],
    device const KVT* kc [[buffer(3)]],
    device const KVT* vc [[buffer(4)]],
    device float* og [[buffer(5)]],
    device const uint* ctl [[buffer(6)]],
    constant uint4& cfg [[buffer(7)]],
    device const uint* sel0 [[buffer(8)]],
    uint2 ht [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint G_PF = {g_pf}u;
  const uint sub_off = cfg.x, mt_tot = cfg.y, sub_m = cfg.z;
  const uint h0 = ht.x * G_PF, t_sub = ht.y;
  if (h0 >= NQ || t_sub >= sub_m) return;
  const uint t_abs = sub_off + t_sub;
  const uint kh = h0 / (NQ / NKV);
  const uint pos = ctl[0] + t_abs;
  const int dl = as_type<int>(ctl[2]);
  device const uint* sel = sel0 + t_sub * IXTOPK;
  device const float* pr = proj + t_abs * ASTR;

  threadgroup float kv[16][258];
  threadgroup float s_part[4][8][16];
  threadgroup float p_mat[8][16];
  threadgroup float row_m[8], row_l[8], row_corr[8], q_red[4];

  for (uint g = 0u; g < G_PF; g++) {{
    norm_rope_128(pr + (h0 + g) * 2u * HD, &kv[g][0], q_red, qn, tid, lane, sg, float(int(pos) + dl));
  }}
  for (uint g = G_PF; g < 8u; g++) {{
    kv[g][tid] = 0.0f;
    kv[g][tid + 128u] = 0.0f;
  }}
  if (tid < 8u) {{
    row_m[tid] = -INFINITY;
    row_l[tid] = 0.0f;
    row_corr[tid] = 1.0f;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint d0_sg = sg * 64u;
  simdgroup_float8x8 Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q7;
  simdgroup_load(Q0, &kv[0][d0_sg + 0u],  258ul, ulong2(0), false);
  simdgroup_load(Q1, &kv[0][d0_sg + 8u],  258ul, ulong2(0), false);
  simdgroup_load(Q2, &kv[0][d0_sg + 16u], 258ul, ulong2(0), false);
  simdgroup_load(Q3, &kv[0][d0_sg + 24u], 258ul, ulong2(0), false);
  simdgroup_load(Q4, &kv[0][d0_sg + 32u], 258ul, ulong2(0), false);
  simdgroup_load(Q5, &kv[0][d0_sg + 40u], 258ul, ulong2(0), false);
  simdgroup_load(Q6, &kv[0][d0_sg + 48u], 258ul, ulong2(0), false);
  simdgroup_load(Q7, &kv[0][d0_sg + 56u], 258ul, ulong2(0), false);
  simdgroup_float8x8 O0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 O1 = O0, O2 = O0, O3 = O0, O4 = O0, O5 = O0, O6 = O0, O7 = O0;
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint qc = (pos + 1u) / 4u, tail0 = 4u * qc;
  const bool qsp = qc > IXTOPK;
  const uint nk = qsp ? (4u * IXTOPK + (pos + 1u - tail0)) : (pos + 1u);

  for (uint ii0 = 0u; ii0 < nk; ii0 += 16u) {{
    const uint nblk = min(16u, nk - ii0);
    // 4 SGs load 16 K rows (4 rows per SG).
    for (uint j = 0u; j < 4u; j++) {{
      const uint rk = sg + 4u * j;
      float4 a = float4(0.0f), b = float4(0.0f);
      if (rk < nblk) {{
        const uint ii = ii0 + rk;
        const uint u = !qsp ? ii : (ii < 4u * IXTOPK ? 4u * sel[ii >> 2u] + (ii & 3u) : tail0 + (ii - 4u * IXTOPK));
        kv_ld8(kc, kh * TMAX + u, lane, a, b);
      }}
      kv[rk][8u * lane + 0u] = a.x; kv[rk][8u * lane + 1u] = a.y; kv[rk][8u * lane + 2u] = a.z; kv[rk][8u * lane + 3u] = a.w;
      kv[rk][8u * lane + 4u] = b.x; kv[rk][8u * lane + 5u] = b.y; kv[rk][8u * lane + 6u] = b.z; kv[rk][8u * lane + 7u] = b.w;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 S1 = S0;
    {{
      simdgroup_float8x8 Kt;
      simdgroup_load(Kt, &kv[0][d0_sg + 0u],  258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q0, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 8u],  258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q1, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 16u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q2, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 24u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q3, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 32u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q4, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 40u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q5, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 48u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q6, Kt, S0);
      simdgroup_load(Kt, &kv[0][d0_sg + 56u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S0, Q7, Kt, S0);

      simdgroup_load(Kt, &kv[8][d0_sg + 0u],  258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q0, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 8u],  258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q1, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 16u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q2, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 24u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q3, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 32u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q4, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 40u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q5, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 48u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q6, Kt, S1);
      simdgroup_load(Kt, &kv[8][d0_sg + 56u], 258ul, ulong2(0), true); simdgroup_multiply_accumulate(S1, Q7, Kt, S1);
    }}
    simdgroup_store(S0, &s_part[sg][0][0], 16ul, ulong2(0), false);
    simdgroup_store(S1, &s_part[sg][0][8], 16ul, ulong2(0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load 16 V rows into kv[16][258] AND run exact FP32 online softmax over G_PF Q-heads.
    for (uint j = 0u; j < 4u; j++) {{
      const uint rk = sg + 4u * j;
      float4 a = float4(0.0f), b = float4(0.0f);
      if (rk < nblk) {{
        const uint ii = ii0 + rk;
        const uint u = !qsp ? ii : (ii < 4u * IXTOPK ? 4u * sel[ii >> 2u] + (ii & 3u) : tail0 + (ii - 4u * IXTOPK));
        kv_ld8(vc, kh * TMAX + u, lane, a, b);
      }}
      kv[rk][8u * lane + 0u] = a.x; kv[rk][8u * lane + 1u] = a.y; kv[rk][8u * lane + 2u] = a.z; kv[rk][8u * lane + 3u] = a.w;
      kv[rk][8u * lane + 4u] = b.x; kv[rk][8u * lane + 5u] = b.y; kv[rk][8u * lane + 6u] = b.z; kv[rk][8u * lane + 7u] = b.w;
    }}
    if (tid < 8u) {{
      const uint r = tid;
      if (r < G_PF) {{
        float m_blk = -INFINITY;
        for (uint c = 0u; c < nblk; c++) {{
          const float sc = ((s_part[0][r][c] + s_part[1][r][c]) + (s_part[2][r][c] + s_part[3][r][c])) * SCALE;
          s_part[0][r][c] = sc;
          m_blk = max(m_blk, sc);
        }}
        const float m_old = row_m[r];
        const float m_new = max(m_old, m_blk);
        const float corr = (m_old > -INFINITY) ? exp(m_old - m_new) : 0.0f;
        float l_blk = 0.0f;
        for (uint c = 0u; c < 16u; c++) {{
          const float pv = (c < nblk) ? exp(s_part[0][r][c] - m_new) : 0.0f;
          p_mat[r][c] = pv;
          l_blk += pv;
        }}
        row_m[r] = m_new;
        row_l[r] = row_l[r] * corr + l_blk;
        row_corr[r] = corr;
      }} else {{
        row_corr[r] = 1.0f;
        for (uint c = 0u; c < 16u; c++) p_mat[r][c] = 0.0f;
      }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float rc = row_corr[fm];
    O0.thread_elements()[0] *= rc; O0.thread_elements()[1] *= rc;
    O1.thread_elements()[0] *= rc; O1.thread_elements()[1] *= rc;
    O2.thread_elements()[0] *= rc; O2.thread_elements()[1] *= rc;
    O3.thread_elements()[0] *= rc; O3.thread_elements()[1] *= rc;
    O4.thread_elements()[0] *= rc; O4.thread_elements()[1] *= rc;
    O5.thread_elements()[0] *= rc; O5.thread_elements()[1] *= rc;
    O6.thread_elements()[0] *= rc; O6.thread_elements()[1] *= rc;
    O7.thread_elements()[0] *= rc; O7.thread_elements()[1] *= rc;

    simdgroup_float8x8 P0, P1, V;
    simdgroup_load(P0, &p_mat[0][0], 16ul, ulong2(0), false);
    simdgroup_load(P1, &p_mat[0][8], 16ul, ulong2(0), false);
    simdgroup_load(V, &kv[0][d0_sg + 0u],  258ul, ulong2(0), false); simdgroup_multiply_accumulate(O0, P0, V, O0);
    simdgroup_load(V, &kv[8][d0_sg + 0u],  258ul, ulong2(0), false); simdgroup_multiply_accumulate(O0, P1, V, O0);
    simdgroup_load(V, &kv[0][d0_sg + 8u],  258ul, ulong2(0), false); simdgroup_multiply_accumulate(O1, P0, V, O1);
    simdgroup_load(V, &kv[8][d0_sg + 8u],  258ul, ulong2(0), false); simdgroup_multiply_accumulate(O1, P1, V, O1);
    simdgroup_load(V, &kv[0][d0_sg + 16u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O2, P0, V, O2);
    simdgroup_load(V, &kv[8][d0_sg + 16u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O2, P1, V, O2);
    simdgroup_load(V, &kv[0][d0_sg + 24u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O3, P0, V, O3);
    simdgroup_load(V, &kv[8][d0_sg + 24u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O3, P1, V, O3);
    simdgroup_load(V, &kv[0][d0_sg + 32u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O4, P0, V, O4);
    simdgroup_load(V, &kv[8][d0_sg + 32u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O4, P1, V, O4);
    simdgroup_load(V, &kv[0][d0_sg + 40u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O5, P0, V, O5);
    simdgroup_load(V, &kv[8][d0_sg + 40u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O5, P1, V, O5);
    simdgroup_load(V, &kv[0][d0_sg + 48u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O6, P0, V, O6);
    simdgroup_load(V, &kv[8][d0_sg + 48u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O6, P1, V, O6);
    simdgroup_load(V, &kv[0][d0_sg + 56u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O7, P0, V, O7);
    simdgroup_load(V, &kv[8][d0_sg + 56u], 258ul, ulong2(0), false); simdgroup_multiply_accumulate(O7, P1, V, O7);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}

  simdgroup_store(O0, &kv[0][d0_sg + 0u],  258ul, ulong2(0), false);
  simdgroup_store(O1, &kv[0][d0_sg + 8u],  258ul, ulong2(0), false);
  simdgroup_store(O2, &kv[0][d0_sg + 16u], 258ul, ulong2(0), false);
  simdgroup_store(O3, &kv[0][d0_sg + 24u], 258ul, ulong2(0), false);
  simdgroup_store(O4, &kv[0][d0_sg + 32u], 258ul, ulong2(0), false);
  simdgroup_store(O5, &kv[0][d0_sg + 40u], 258ul, ulong2(0), false);
  simdgroup_store(O6, &kv[0][d0_sg + 48u], 258ul, ulong2(0), false);
  simdgroup_store(O7, &kv[0][d0_sg + 56u], 258ul, ulong2(0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint g = 0u; g < G_PF; g++) {{
    const float inv_l = 1.0f / row_l[g];
    const float gt0 = pr[(h0 + g) * 2u * HD + HD + tid];
    const float gt1 = pr[(h0 + g) * 2u * HD + HD + tid + 128u];
    og[nsl(t_abs, (h0 + g) * HD + tid, mt_tot)] = (kv[g][tid] * inv_l) * (1.0f / (1.0f + exp(-gt0)));
    og[nsl(t_abs, (h0 + g) * HD + tid + 128u, mt_tot)] = (kv[g][tid + 128u] * inv_l) * (1.0f / (1.0f + exp(-gt1)));
  }}
}}
"#
    )
}

/// Active GQA head-group width for `k_attn_pf_qsa_g` (`8` for 35B `gqa=8`, `6` for 125B `gqa=12`).
pub fn attn_pf_qsa_g_for(nq: usize, nkv: usize) -> usize {
    let gqa = nq / nkv;
    if gqa <= 8 {
        gqa
    } else {
        6
    }
}
