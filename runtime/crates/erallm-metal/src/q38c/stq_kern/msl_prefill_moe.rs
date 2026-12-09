use super::*;

pub(super) fn emit_m2_prefill_moe(s: &mut String, cfg: &ModelCfg) {
    let single_pass = cfg.ne <= 256;
    let plan_nsg = cfg.ne / 32;
    let i_h128 = cfg.i_h128();
    let d_h128 = cfg.d_h128();

    // 3. M2 expert-grouped MoE prefill planner (`k_stq_moe_plan_pf`, M <= 256, MTILE = 16, max 640 tiles).
    writeln!(
        s,
        r#"// M2 grouped-expert MoE prefill planner (1 TG x STQ_NUM_EXPERTS threads, M <= 256, MTILE = 16).
// Emits compacted slot_list[0..nslots], StqMoeTile[0..n_tiles] (<= 640), and hard-clamped indirect args.
// cfg = (M_act, num_experts, 0, 0).
kernel void k_stq_moe_plan_pf(
    device const uint* eid [[buffer(0)]],
    device uint* slot_list [[buffer(1)]],
    device StqMoeTile* tiles [[buffer(2)]],
    device uint* ia_egu [[buffer(3)]],
    device uint* ia_edn [[buffer(4)]],
    device uint* n_tasks_out [[buffer(5)]],
    constant uint4& cfg [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  threadgroup uint s_eid[STQ_PF_MAX_SLOTS];
  threadgroup uint sg_cnt[{plan_nsg}];
  threadgroup uint sg_tile[{plan_nsg}];
  const uint m_act = min(cfg.x, STQ_PF_MAX_M);
  const uint nslots = min(m_act * STQ_TOPK, STQ_PF_MAX_SLOTS);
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
  const uint nt = (c + 15u) >> 4u;
  const uint c_lx = simd_prefix_exclusive_sum(c);
  const uint t_lx = simd_prefix_exclusive_sum(nt);
  if (lane == 31u) {{
    sg_cnt[sg] = c_lx + c;
    sg_tile[sg] = t_lx + nt;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint c_sg_off = 0u, t_sg_off = 0u;
  for (uint k = 0u; k < sg; k++) {{
    c_sg_off += sg_cnt[k];
    t_sg_off += sg_tile[k];
  }}
  const uint slot_base = c_sg_off + c_lx;
  const uint tile_base = t_sg_off + t_lx;

  if (c > 0u) {{
    uint k = 0u;
    for (uint s = 0u; s < nslots; s++) {{
      if (s_eid[s] == tid) {{
        const uint dst = slot_base + k;
        if (dst < STQ_PF_MAX_SLOTS) slot_list[dst] = s;
        k++;
      }}
    }}
    for (uint ti = 0u; ti < nt; ti++) {{
      const uint out_idx = tile_base + ti;
      if (out_idx < STQ_MOE_PF_MAX_TILES) {{
        const uint st = slot_base + ti * 16u;
        const uint rem = c - ti * 16u;
        tiles[out_idx] = {{ tid, st, min(16u, rem), 0u }};
      }}
    }}
  }}

  if (tid == 0u) {{
    uint total = 0u;
    for (uint k = 0u; k < {plan_nsg}u; k++) total += sg_tile[k];
    const uint n_clamped = min(total, STQ_MOE_PF_MAX_TILES);
    n_tasks_out[0] = n_clamped;
    ia_egu[0] = (n_clamped == 0u) ? 0u : {i_h128}u;
    ia_egu[1] = n_clamped;
    ia_egu[2] = (n_clamped == 0u) ? 0u : 2u;
    ia_egu[3] = 0u;
    ia_edn[0] = (n_clamped == 0u) ? 0u : {d_h128}u;
    ia_edn[1] = n_clamped;
    ia_edn[2] = (n_clamped == 0u) ? 0u : 1u;
  }}
}}

// M2 grouped-expert gate/up MMA kernel (`k_stq_egu_mma_pf`, grid `(I_H128, n_tiles, 2)` x 256 threads).
// K_CHUNK = 128 (`xp[16][132]` = 4224 B TG smem aliased with epilogue `smem[8][128]`), 4 MMA accs/SG.
// Writes post-H128+svh gate (`pass=0`) and up (`pass=1`) to `gu[(slot * 2 + pass) * STQ_I + col]`.
kernel void k_stq_egu_mma_pf(
    device const ushort* trellis_gu [[buffer(0)]],
    device const half* suh_gu [[buffer(1)]],
    device const half* svh_gu [[buffer(2)]],
    device const StqExpertMeta* em_g [[buffer(3)]],
    device const float* x [[buffer(4)]],
    device float* gu [[buffer(5)]],
    device const StqMoeTile* tiles [[buffer(6)]],
    device const uint* slot_list [[buffer(7)]],
    device const uint* n_tasks_buf [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint n_tiles = min(n_tasks_buf[0], STQ_MOE_PF_MAX_TILES);
  const uint blk = tgp.x, ti = tgp.y, pass = tgp.z;
  if (n_tiles == 0u || blk >= {i_h128}u || ti >= n_tiles || pass >= 2u) return;
  const StqMoeTile tile = tiles[ti];
  if (tile.eid >= STQ_NUM_EXPERTS || tile.count == 0u || tile.count > 16u || tile.start >= STQ_PF_MAX_SLOTS) return;
  const uint cnt = min(tile.count, STQ_PF_MAX_SLOTS - tile.start);
  const uint eid = tile.eid;
  const StqExpertMeta em = em_g[eid];
  const uint rate_n = uint(em.rate_n);
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  const uint sg_col = sg * 16u;

  constexpr uint XP_STR = 132u;
  threadgroup uint tg_slots[16];
  threadgroup uint4 sm_raw[264];
  threadgroup half* xp = (threadgroup half*)sm_raw;
  if (tid < cnt) {{
    tg_slots[tid] = min(slot_list[tile.start + tid], STQ_PF_MAX_SLOTS - 1u);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_matrix<float, 8, 8> acc10 = acc00, acc01 = acc00, acc11 = acc00;
  const bool has_hi = (cnt > 8u);
  const uint r0_0 = min(0u + uint(fn), cnt - 1u) * XP_STR + uint(fm);
  const uint r1_0 = min(0u + uint(fn) + 1u, cnt - 1u) * XP_STR + uint(fm);
  const uint r0_1 = min(8u + uint(fn), cnt - 1u) * XP_STR + uint(fm);
  const uint r1_1 = min(8u + uint(fn) + 1u, cnt - 1u) * XP_STR + uint(fm);
  const device half4* su4 = (const device half4*)(suh_gu + em.suh_off + pass * STQ_D);

  switch (rate_n) {{"#
    )
    .unwrap();
    for n in STQ_RATES {
        writeln!(
            s,
            "    case {n}u: stq_moe_mma_loop<{n}u, STQ_OT_I, STQ_D_H128, STQ_D, true>(trellis_gu, em.trellis_u16_off + ((pass != 0u) ? (ulong(STQ_GU_TILES) * {n}ul) : 0ul), su4, x, tg_slots, cnt, blk, sg, lane, g, xp, r0_0, r1_0, r0_1, r1_1, has_hi, acc00, acc10, acc01, acc11); break;"
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"    default: break;
  }}

  threadgroup float* smem = (threadgroup float*)sm_raw;
  const uint col0 = blk * 128u;
  const device half* svh_p = svh_gu + em.svh_off + pass * STQ_I + col0;
  {{
    const uint mc = min(8u, cnt);
    if (uint(fn) < mc) {{
      smem[uint(fn) * 128u + sg_col + uint(fm)] = stq_out(acc00.thread_elements()[0]);
      smem[uint(fn) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc10.thread_elements()[0]);
    }}
    if (uint(fn) + 1u < mc) {{
      smem[(uint(fn) + 1u) * 128u + sg_col + uint(fm)] = stq_out(acc00.thread_elements()[1]);
      smem[(uint(fn) + 1u) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc10.thread_elements()[1]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < mc) {{
      const uint sb = sg * 128u;
      const float4 v = float4(smem[sb + lane], smem[sb + lane + 32u], smem[sb + lane + 64u], smem[sb + lane + 96u]);
      const float4 h = stq_h128_simd(v, lane);
      const uint ob = (tg_slots[sg] * 2u + pass) * STQ_I + col0;
      gu[ob + lane] = h.x * float(svh_p[lane]);
      gu[ob + lane + 32u] = h.y * float(svh_p[lane + 32u]);
      gu[ob + lane + 64u] = h.z * float(svh_p[lane + 64u]);
      gu[ob + lane + 96u] = h.w * float(svh_p[lane + 96u]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  if (has_hi) {{
    const uint mc = cnt - 8u;
    if (uint(fn) < mc) {{
      smem[uint(fn) * 128u + sg_col + uint(fm)] = stq_out(acc01.thread_elements()[0]);
      smem[uint(fn) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc11.thread_elements()[0]);
    }}
    if (uint(fn) + 1u < mc) {{
      smem[(uint(fn) + 1u) * 128u + sg_col + uint(fm)] = stq_out(acc01.thread_elements()[1]);
      smem[(uint(fn) + 1u) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc11.thread_elements()[1]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < mc) {{
      const uint sb = sg * 128u;
      const float4 v = float4(smem[sb + lane], smem[sb + lane + 32u], smem[sb + lane + 64u], smem[sb + lane + 96u]);
      const float4 h = stq_h128_simd(v, lane);
      const uint ob = (tg_slots[8u + sg] * 2u + pass) * STQ_I + col0;
      gu[ob + lane] = h.x * float(svh_p[lane]);
      gu[ob + lane + 32u] = h.y * float(svh_p[lane + 32u]);
      gu[ob + lane + 64u] = h.z * float(svh_p[lane + 64u]);
      gu[ob + lane + 96u] = h.w * float(svh_p[lane + 96u]);
    }}
  }}
}}

// M2 routed MoE SwiGLU activation (`k_stq_egu_act_pf`, grid `(ceil(STQ_I / 256), nslots, 1)` x 256 threads).
kernel void k_stq_egu_act_pf(
    device const float* gu [[buffer(0)]],
    device float* act [[buffer(1)]],
    constant uint& nslots [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {{
  const uint col = gid.x, slot = gid.y;
  if (col >= STQ_I || slot >= nslots) return;
  const float g = gu[(slot * 2u) * STQ_I + col];
  const float u = gu[(slot * 2u + 1u) * STQ_I + col];
  act[slot * STQ_I + col] = (g / (1.0f + exp(-g))) * u;
}}

// M2 grouped-expert down_proj MMA kernel (`k_stq_edn_mma_pf`, grid `(D_H128, n_tiles, 1)` x 256 threads).
kernel void k_stq_edn_mma_pf(
    device const ushort* trellis_dn [[buffer(0)]],
    device const half* suh_dn [[buffer(1)]],
    device const half* svh_dn [[buffer(2)]],
    device const StqExpertMeta* em_d [[buffer(3)]],
    device const float* act [[buffer(4)]],
    device float* pd [[buffer(5)]],
    device const StqMoeTile* tiles [[buffer(6)]],
    device const uint* slot_list [[buffer(7)]],
    device const uint* n_tasks_buf [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint n_tiles = min(n_tasks_buf[0], STQ_MOE_PF_MAX_TILES);
  const uint blk = tgp.x, ti = tgp.y;
  if (n_tiles == 0u || blk >= {d_h128}u || ti >= n_tiles) return;
  const StqMoeTile tile = tiles[ti];
  if (tile.eid >= STQ_NUM_EXPERTS || tile.count == 0u || tile.count > 16u || tile.start >= STQ_PF_MAX_SLOTS) return;
  const uint cnt = min(tile.count, STQ_PF_MAX_SLOTS - tile.start);
  const uint eid = tile.eid;
  const StqExpertMeta em = em_d[eid];
  const uint rate_n = uint(em.rate_n);
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  const uint sg_col = sg * 16u;

  constexpr uint XP_STR = 132u;
  threadgroup uint tg_slots[16];
  threadgroup uint4 sm_raw[264];
  threadgroup half* xp = (threadgroup half*)sm_raw;
  if (tid < cnt) {{
    tg_slots[tid] = min(slot_list[tile.start + tid], STQ_PF_MAX_SLOTS - 1u);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_matrix<float, 8, 8> acc10 = acc00, acc01 = acc00, acc11 = acc00;
  const bool has_hi = (cnt > 8u);
  const uint r0_0 = min(0u + uint(fn), cnt - 1u) * XP_STR + uint(fm);
  const uint r1_0 = min(0u + uint(fn) + 1u, cnt - 1u) * XP_STR + uint(fm);
  const uint r0_1 = min(8u + uint(fn), cnt - 1u) * XP_STR + uint(fm);
  const uint r1_1 = min(8u + uint(fn) + 1u, cnt - 1u) * XP_STR + uint(fm);
  const device half4* su4 = (const device half4*)(suh_dn + em.suh_off);

  switch (rate_n) {{"#
    )
    .unwrap();
    for n in STQ_RATES {
        writeln!(
            s,
            "    case {n}u: stq_moe_mma_loop<{n}u, STQ_IT_D, STQ_I_H128, STQ_I, false>(trellis_dn, em.trellis_u16_off, su4, act, tg_slots, cnt, blk, sg, lane, g, xp, r0_0, r1_0, r0_1, r1_1, has_hi, acc00, acc10, acc01, acc11); break;"
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"    default: break;
  }}

  threadgroup float* smem = (threadgroup float*)sm_raw;
  const uint col0 = blk * 128u;
  const device half* svh_p = svh_dn + em.svh_off + col0;
  {{
    const uint mc = min(8u, cnt);
    if (uint(fn) < mc) {{
      smem[uint(fn) * 128u + sg_col + uint(fm)] = stq_out(acc00.thread_elements()[0]);
      smem[uint(fn) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc10.thread_elements()[0]);
    }}
    if (uint(fn) + 1u < mc) {{
      smem[(uint(fn) + 1u) * 128u + sg_col + uint(fm)] = stq_out(acc00.thread_elements()[1]);
      smem[(uint(fn) + 1u) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc10.thread_elements()[1]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < mc) {{
      const uint sb = sg * 128u;
      const float4 v = float4(smem[sb + lane], smem[sb + lane + 32u], smem[sb + lane + 64u], smem[sb + lane + 96u]);
      const float4 h = stq_h128_simd(v, lane);
      const uint slot = tg_slots[sg];
      const uint tok = slot / STQ_TOPK;
      const uint k_slot = slot % STQ_TOPK;
      const uint ob = (tok * (STQ_TOPK + 1u) + k_slot) * STQ_D + col0;
      pd[ob + lane] = h.x * float(svh_p[lane]);
      pd[ob + lane + 32u] = h.y * float(svh_p[lane + 32u]);
      pd[ob + lane + 64u] = h.z * float(svh_p[lane + 64u]);
      pd[ob + lane + 96u] = h.w * float(svh_p[lane + 96u]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  if (has_hi) {{
    const uint mc = cnt - 8u;
    if (uint(fn) < mc) {{
      smem[uint(fn) * 128u + sg_col + uint(fm)] = stq_out(acc01.thread_elements()[0]);
      smem[uint(fn) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc11.thread_elements()[0]);
    }}
    if (uint(fn) + 1u < mc) {{
      smem[(uint(fn) + 1u) * 128u + sg_col + uint(fm)] = stq_out(acc01.thread_elements()[1]);
      smem[(uint(fn) + 1u) * 128u + sg_col + 8u + uint(fm)] = stq_out(acc11.thread_elements()[1]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < mc) {{
      const uint sb = sg * 128u;
      const float4 v = float4(smem[sb + lane], smem[sb + lane + 32u], smem[sb + lane + 64u], smem[sb + lane + 96u]);
      const float4 h = stq_h128_simd(v, lane);
      const uint slot = tg_slots[8u + sg];
      const uint tok = slot / STQ_TOPK;
      const uint k_slot = slot % STQ_TOPK;
      const uint ob = (tok * (STQ_TOPK + 1u) + k_slot) * STQ_D + col0;
      pd[ob + lane] = h.x * float(svh_p[lane]);
      pd[ob + lane + 32u] = h.y * float(svh_p[lane + 32u]);
      pd[ob + lane + 64u] = h.z * float(svh_p[lane + 64u]);
      pd[ob + lane + 96u] = h.w * float(svh_p[lane + 96u]);
    }}
  }}
}}

// M2 BF16 router simdgroup_float8x8 GEMM (`k_rtr_bf16_mma_pf`, grid `(STQ_NUM_EXPERTS / 32, ceil(M / 32), 1)` x 256).
// cfg = (rsh_stride, m_act, 0, 0). Exact FP32 accumulation, 8704 B TG smem, 2 MMA accs/SG.
kernel void k_rtr_bf16_mma_pf(
    device const ushort4* W [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device float* rs [[buffer(2)]],
    constant uint4& cfg [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  const uint rsh_stride = cfg.x, m_act = cfg.y;
  const uint r0 = tgp.x * 32u, m0 = tgp.y * 32u;
  if (r0 >= STQ_NUM_EXPERTS || m0 >= m_act) return;
  constexpr uint D_F4 = STQ_D >> 2u;
  threadgroup float ws[32][34];
  threadgroup float xs[32][34];
  simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C1 = C0;
  const uint row_l = tid >> 3u, col4 = tid & 7u;
  const uint r_load = r0 + row_l;
  const uint t_load = m0 + row_l;
  const uint rg = sg >> 1u, mg = sg & 1u;

  for (uint k4 = 0u; k4 < D_F4; k4 += 8u) {{
    if (r_load < STQ_NUM_EXPERTS) {{
      const uint4 u = uint4(W[r_load * D_F4 + k4 + col4]) << 16u;
      ws[row_l][col4 * 4u + 0u] = as_type<float>(u.x);
      ws[row_l][col4 * 4u + 1u] = as_type<float>(u.y);
      ws[row_l][col4 * 4u + 2u] = as_type<float>(u.z);
      ws[row_l][col4 * 4u + 3u] = as_type<float>(u.w);
    }} else {{
      ws[row_l][col4 * 4u + 0u] = 0.0f; ws[row_l][col4 * 4u + 1u] = 0.0f;
      ws[row_l][col4 * 4u + 2u] = 0.0f; ws[row_l][col4 * 4u + 3u] = 0.0f;
    }}
    if (t_load < m_act) {{
      const float4 xv = x[t_load * D_F4 + k4 + col4];
      xs[row_l][col4 * 4u + 0u] = xv.x; xs[row_l][col4 * 4u + 1u] = xv.y;
      xs[row_l][col4 * 4u + 2u] = xv.z; xs[row_l][col4 * 4u + 3u] = xv.w;
    }} else {{
      xs[row_l][col4 * 4u + 0u] = 0.0f; xs[row_l][col4 * 4u + 1u] = 0.0f;
      xs[row_l][col4 * 4u + 2u] = 0.0f; xs[row_l][col4 * 4u + 3u] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {{
      simdgroup_float8x8 A, B0, B1;
      simdgroup_load(A, &ws[rg * 8u][kk], 34ul, ulong2(0), false);
      simdgroup_load(B0, &xs[mg * 16u][kk], 34ul, ulong2(0), true);
      simdgroup_load(B1, &xs[mg * 16u + 8u][kk], 34ul, ulong2(0), true);
      simdgroup_multiply_accumulate(C0, A, B0, C0);
      simdgroup_multiply_accumulate(C1, A, B1, C1);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
  const uint row = r0 + rg * 8u + fm;
  const uint t0_0 = m0 + mg * 16u + fn;
  if (row < STQ_NUM_EXPERTS) {{
    if (t0_0 < m_act) rs[t0_0 * rsh_stride + row] = C0.thread_elements()[0];
    if (t0_0 + 1u < m_act) rs[(t0_0 + 1u) * rsh_stride + row] = C0.thread_elements()[1];
    if (t0_0 + 8u < m_act) rs[(t0_0 + 8u) * rsh_stride + row] = C1.thread_elements()[0];
    if (t0_0 + 9u < m_act) rs[(t0_0 + 9u) * rsh_stride + row] = C1.thread_elements()[1];
  }}
}}

// M2 parallel softmax + top-K across all M tokens (`k_rtr_topk_pf`, grid `(M, 1, 1)` x 256 threads).
// cfg = (rsh_stride, m_act, 0, 0). Bit-identical to `k_rtr_bf16_topk_m32` given identical `rs`.
kernel void k_rtr_topk_pf(
    device const float* rs [[buffer(0)]],
    device uint* eid [[buffer(1)]],
    device float* ew [[buffer(2)]],
    constant uint4& cfg [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  const uint rsh_stride = cfg.x, m_act = cfg.y;
  if (t >= m_act) return;
  device const float* g = rs + t * rsh_stride;"#
    )
    .unwrap();
    if single_pass {
        s.push_str(
            r#"
  threadgroup float p[STQ_NUM_EXPERTS], rv[8], cv[8u * STQ_TOPK];
  threadgroup uint ci[8u * STQ_TOPK], sel[STQ_TOPK];
  const float v1 = (tid < STQ_NUM_EXPERTS) ? g[tid] : -INFINITY;
  const float m1 = simd_max(v1);
  if (lane == 0u) rv[sg] = m1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = rv[0];
  for (uint k = 1u; k < 8u; k++) mx = max(mx, rv[k]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float e1 = (tid < STQ_NUM_EXPERTS) ? exp(v1 - mx) : 0.0f;
  const float z1 = simd_sum(e1);
  if (lane == 0u) rv[sg] = z1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f;
  for (uint k = 0u; k < 8u; k++) z += rv[k];
  if (tid < STQ_NUM_EXPERTS) p[tid] = e1 / z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  stq_topk_256(p, cv, ci, sel, tid, lane, sg);
  if (tid == 0u) {
    float sm = 0.0f;
    for (uint k = 0u; k < STQ_TOPK; k++) sm += p[sel[k]];
    for (uint k = 0u; k < STQ_TOPK; k++) {
      eid[t * STQ_TOPK + k] = sel[k];
      ew[t * STQ_TOPK + k] = p[sel[k]] / sm;
    }
  }
}
"#,
        );
    } else {
        s.push_str(
            r#"
  threadgroup float p[STQ_NUM_EXPERTS], rv[16], cv[8u * STQ_TOPK];
  threadgroup uint ci[8u * STQ_TOPK], sel[STQ_TOPK];
  const uint t2 = tid + 256u;
  const float v1 = g[tid];
  const float v2 = (t2 < STQ_NUM_EXPERTS) ? g[t2] : -INFINITY;
  const float m1 = simd_max(v1), m2 = simd_max(v2);
  if (lane == 0u) { rv[sg] = m1; rv[8u + sg] = m2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = rv[0];
  for (uint k = 1u; k < 16u; k++) mx = max(mx, rv[k]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float e1 = exp(v1 - mx);
  const float e2 = (t2 < STQ_NUM_EXPERTS) ? exp(v2 - mx) : 0.0f;
  const float z1 = simd_sum(e1), z2 = simd_sum(e2);
  if (lane == 0u) { rv[sg] = z1; rv[8u + sg] = z2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f;
  for (uint k = 0u; k < 16u; k++) z += rv[k];
  p[tid] = e1 / z;
  if (t2 < STQ_NUM_EXPERTS) p[t2] = e2 / z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  stq_topk_512(p, cv, ci, sel, tid, lane, sg);
  if (tid == 0u) {
    float sm = 0.0f;
    for (uint k = 0u; k < STQ_TOPK; k++) sm += p[sel[k]];
    for (uint k = 0u; k < STQ_TOPK; k++) {
      eid[t * STQ_TOPK + k] = sel[k];
      ew[t * STQ_TOPK + k] = p[sel[k]] / sm;
    }
  }
}
"#,
        );
    }

    // 4. Unified affine-8 (gs=64 or 128, zero repack) simdgroup_float8x8 GEMM (`k_a8_mma_pf`).
    // Replaces P:k_plekv_m6 (270ms), G:k_a8_g128_m (265ms), X:k_fch (78ms), X:k_fce (29ms).
    s.push_str(
        r#"
// Unified affine-8 (gs=64 or 128, existing row-major layout::pack) simdgroup_float8x8 GEMM for M2 prefill.
// dims = (N, K, M_act, y_stride); opts = (y_col_off, x_stride, gs_shift (6 or 7), 0).
// Grid: (ceil(N / 32), ceil(M_act / 32), 1) x 256 threads (8 SGs = 32 rows x 32 tokens/TG). TG smem = 8704 B.
kernel void k_a8_mma_pf(
    device const uchar* qs [[buffer(0)]],
    device const uint* sb [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant uint4& opts [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = dims.x, K = dims.y, M = dims.z, y_stride = dims.w;
  const uint y_col_off = opts.x, x_stride = opts.y, gs_shift = opts.z;
  const uint r0 = tgp.x * 32u, m0 = tgp.y * 32u;
  if (r0 >= N || m0 >= M || K == 0u) return;
  const uint ng = K >> gs_shift;
  threadgroup float ws[32][34];
  threadgroup float xs[32][34];
  simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C1 = C0;
  const uint row_l = tid >> 3u, col4 = tid & 7u;
  const uint r_load = r0 + row_l;
  const uint t_load = m0 + row_l;
  const uint rg = sg >> 1u, mg = sg & 1u;

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    if (r_load < N) {
      const uint w = ((const device uint*)(qs + r_load * K + k0))[col4];
      const uint sbv = sb[r_load * ng + (k0 >> gs_shift)];
      const float sc = as_type<float>(sbv << 16u);
      const float bi = as_type<float>(sbv & 0xFFFF0000u);
      const float4 wv = fma(float4(as_type<uchar4>(w)), sc, bi);
      ws[row_l][col4 * 4u + 0u] = wv.x; ws[row_l][col4 * 4u + 1u] = wv.y;
      ws[row_l][col4 * 4u + 2u] = wv.z; ws[row_l][col4 * 4u + 3u] = wv.w;
    } else {
      ws[row_l][col4 * 4u + 0u] = 0.0f; ws[row_l][col4 * 4u + 1u] = 0.0f;
      ws[row_l][col4 * 4u + 2u] = 0.0f; ws[row_l][col4 * 4u + 3u] = 0.0f;
    }
    if (t_load < M) {
      const float4 xv = ((const device float4*)(x + t_load * x_stride + k0))[col4];
      xs[row_l][col4 * 4u + 0u] = xv.x; xs[row_l][col4 * 4u + 1u] = xv.y;
      xs[row_l][col4 * 4u + 2u] = xv.z; xs[row_l][col4 * 4u + 3u] = xv.w;
    } else {
      xs[row_l][col4 * 4u + 0u] = 0.0f; xs[row_l][col4 * 4u + 1u] = 0.0f;
      xs[row_l][col4 * 4u + 2u] = 0.0f; xs[row_l][col4 * 4u + 3u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_float8x8 A, B0, B1;
      simdgroup_load(A, &ws[rg * 8u][kk], 34ul, ulong2(0), false);
      simdgroup_load(B0, &xs[mg * 16u][kk], 34ul, ulong2(0), true);
      simdgroup_load(B1, &xs[mg * 16u + 8u][kk], 34ul, ulong2(0), true);
      simdgroup_multiply_accumulate(C0, A, B0, C0);
      simdgroup_multiply_accumulate(C1, A, B1, C1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
  const uint row = r0 + rg * 8u + fm;
  const uint t0_0 = m0 + mg * 16u + fn;
  if (row < N) {
    if (t0_0 < M) y[t0_0 * y_stride + y_col_off + row] = C0.thread_elements()[0];
    if (t0_0 + 1u < M) y[(t0_0 + 1u) * y_stride + y_col_off + row] = C0.thread_elements()[1];
    if (t0_0 + 8u < M) y[(t0_0 + 8u) * y_stride + y_col_off + row] = C1.thread_elements()[0];
    if (t0_0 + 9u < M) y[(t0_0 + 9u) * y_stride + y_col_off + row] = C1.thread_elements()[1];
  }
}

"#,
    );
}
