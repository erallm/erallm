//! Wave 6J-2 pair-grouped ragged MoE kernels for `M = 2..6` and masked decode steps:
//! - `k_stq_moe_plan_w6h`: pair-grouping planner (`count in {1, 2}`) emitting `ia_egu.z = 16` (`2 * 8` splits).
//! - `k_stq_egu_gu_w6h_rag`: lean 32-bit `SK = 8` (`(sk4, ks)` 0-ULP to `SK = 4, NKS = 2`) 128-thread
//!   gate/up GEMV with zero post-K barrier and expert weight sharing across `count == 2` token pairs.
//! - `k_stq_edn_rag_w6h_rag`: lean 32-bit fused activation + `down_proj` (`count in {1, 2}`, eliminating
//!   `k_stq_egu_act` and `s.act` roundtrip for all `M = 2..6` and masked verify steps).
use super::*;

pub(super) fn emit(s: &mut String, cfg: &ModelCfg) {
    let plan_nsg = cfg.ne / 32;
    let i_h128 = cfg.i_h128();
    let d_h128 = cfg.d_h128();
    let egu_gu_z = 2 * 8;
    writeln!(
        s,
        r#"
// Pair-grouped ragged MoE planner for Wave 6J-2 (`M <= 6`, `ia_egu.z = 16` for 8-way Split-K `(sk4, ks)`).
kernel void k_stq_moe_plan_w6h(
    device const uint* eid [[buffer(0)]],
    device const uint* ctl [[buffer(1)]],
    device StqMoeTask* tasks [[buffer(2)]],
    device uint* ia_egu [[buffer(3)]],
    device uint* ia_edn [[buffer(4)]],
    device uint* n_tasks_out [[buffer(5)]],
    constant uint4& cfg [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  threadgroup uint s_eid[64];
  threadgroup uint sg_tot[{plan_nsg}];
  const uint m_act = w6h_live(cfg.x, cfg.y, ctl);
  const uint nslots = min(m_act * STQ_TOPK, STQ_MAX_SLOTS);
  const uint ne = min(cfg.z, STQ_NUM_EXPERTS);
  if (tid < nslots) {{
    const uint e = eid[tid];
    s_eid[tid] = (e < ne) ? e : 0xFFFFFFFFu;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c = 0u;
  if (tid < ne) {{
    for (uint s = 0u; s < nslots; ++s) {{
      if (s_eid[s] == tid) ++c;
    }}
  }}
  const uint nt = (c + 1u) >> 1u;
  const uint lx = simd_prefix_exclusive_sum(nt);
  if (lane == 31u) sg_tot[sg] = lx + nt;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint sg_off = 0u;
  for (uint k = 0u; k < sg; ++k) sg_off += sg_tot[k];
  const uint base = sg_off + lx;
  if (nt > 0u) {{
    uint out_idx = base, pair_cnt = 0u, first_slot = 0u;
    for (uint s = 0u; s < nslots; ++s) {{
      if (s_eid[s] == tid) {{
        if (pair_cnt == 0u) {{
          first_slot = s;
          pair_cnt = 1u;
        }} else {{
          if (out_idx < STQ_MOE_MAX_TASKS) tasks[out_idx] = {{ tid, 2u, first_slot, s }};
          ++out_idx;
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
    for (uint k = 0u; k < {plan_nsg}u; ++k) total += sg_tot[k];
    const uint n_clamped = min(total, STQ_MOE_MAX_TASKS);
    const uint sh_y = (cfg.w != 0u && m_act > 0u) ? (2u * ((m_act + 1u) >> 1u)) : 0u;
    const uint edn_y = n_clamped + sh_y;
    n_tasks_out[0] = n_clamped;
    ia_egu[0] = (n_clamped == 0u) ? 0u : {i_h128}u;
    ia_egu[1] = n_clamped;
    ia_egu[2] = (n_clamped == 0u) ? 0u : {egu_gu_z}u;
    ia_egu[3] = 0u;
    ia_edn[0] = (edn_y == 0u) ? 0u : {d_h128}u;
    ia_edn[1] = edn_y;
    ia_edn[2] = 1u;
  }}
}}
"#
    )
    .unwrap();

    let gu_c1 = STQ_RATES
        .iter()
        .map(|n| format!("      case {n}u: w6h_dot_lean<{n}u, 1u, STQ_OT_I, K_TILES, 2u>(tr, xp0, xp0, ot0, sk4, ks, lane, c0, c1); break;"))
        .collect::<Vec<_>>()
        .join("\n");
    let gu_c2 = STQ_RATES
        .iter()
        .map(|n| format!("      case {n}u: w6h_dot_lean<{n}u, 2u, STQ_OT_I, K_TILES, 2u>(tr, xp0, xp1, ot0, sk4, ks, lane, c0, c1); break;"))
        .collect::<Vec<_>>()
        .join("\n");
    let dn_c1 = STQ_RATES
        .iter()
        .map(|n| format!("      case {n}u: w6h_dot_lean<{n}u, 1u, STQ_IT_D, STQ_I / 16u, 2u>(tr, xp0, xp0, ot0, 0u, ks, lane, c0, c1); break;"))
        .collect::<Vec<_>>()
        .join("\n");
    let dn_c2 = STQ_RATES
        .iter()
        .map(|n| format!("      case {n}u: w6h_dot_lean<{n}u, 2u, STQ_IT_D, STQ_I / 16u, 2u>(tr, xp0, xp1, ot0, 0u, ks, lane, c0, c1); break;"))
        .collect::<Vec<_>>()
        .join("\n");

    s.push_str(&GU_RAG.replace("$gu_c1", &gu_c1).replace("$gu_c2", &gu_c2));
    s.push_str(
        &DN_RAG_BODY
            .replace("$dn_c1", &dn_c1)
            .replace("$dn_c2", &dn_c2),
    );
    s.push_str(DN_RAG);
}

const GU_RAG: &str = r#"
// Pair-grouped lean 8-way Split-K gate/up GEMV (`128` thr = 4 SGs, zero post-K barrier, `count in {1, 2}`).
kernel void k_stq_egu_gu_w6h_rag(
    device const ushort* weights [[buffer(0)]],
    device const half4* su [[buffer(1)]],
    device const StqExpertMeta* meta [[buffer(2)]],
    device const float4* x [[buffer(3)]],
    device float* gu [[buffer(4)]],
    device const StqMoeTask* tasks [[buffer(5)]],
    device const uint* n_tasks_buf [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  constexpr uint STRIDE = STQ_D / 4u, K_TILES = STRIDE / 16u, XP_H4 = STRIDE / 4u;
  const uint n_tasks = min(n_tasks_buf[0], STQ_MOE_MAX_TASKS);
  if (n_tasks == 0u || tg.x >= STQ_I_H128 || tg.y >= n_tasks || tg.z >= 16u) return;
  const StqMoeTask task = tasks[tg.y];
  if (task.eid >= STQ_NUM_EXPERTS || task.count == 0u || task.count > 2u
      || task.slot0 >= STQ_MAX_SLOTS || task.slot1 >= STQ_MAX_SLOTS) return;
  const uint pass = tg.z & 1u, sk8 = tg.z >> 1u, sk4 = sk8 >> 1u, ks = sk8 & 1u;
  const uint cnt = task.count, slot0 = task.slot0, slot1 = task.slot1;
  const uint tok0 = slot0 / STQ_TOPK, tok1 = slot1 / STQ_TOPK;
  const StqExpertMeta em = meta[task.eid];
  threadgroup float4 sm4[STRIDE / 4u];
  threadgroup half4* xp4 = (threadgroup half4*)sm4;
  const ulong su0 = (em.suh_off >> 2u) + ulong(pass) * (STQ_D / 4u);
  const ulong x0 = ulong(tok0) * (STQ_D / 4u), x1 = ulong(tok1) * (STQ_D / 4u);
  for (uint i = sg * 32u + lane; i < XP_H4; i += 128u) {
    const uint q = sk4 * XP_H4 + i;
    const float4 sv = float4(su[su0 + q]);
    xp4[i] = half4(stq_h128_simd(x[x0 + q] * sv, lane));
    if (cnt == 2u) xp4[XP_H4 + i] = half4(stq_h128_simd(x[x1 + q] * sv, lane));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup half* xp0 = (const threadgroup half*)sm4;
  const threadgroup half* xp1 = xp0 + STRIDE;
  const uint ot0 = tg.x * 8u + sg * 2u;
  device const ushort* tr = weights + em.trellis_u16_off + ((pass != 0u) ? (ulong(STQ_GU_TILES) * ulong(em.rate_n)) : 0ul);
  float4 c0 = float4(0.0f), c1 = float4(0.0f);
  if (cnt == 1u) {
    switch (uint(em.rate_n)) {
$gu_c1
      default: break;
    }
  } else {
    switch (uint(em.rate_n)) {
$gu_c2
      default: break;
    }
  }
  if ((lane & 3u) == 0u) {
    const uint col = tg.x * 128u + sg * 32u + (uint(lane) >> 2u);
    const ulong ob0 = ulong((slot0 * 2u + pass) * 8u + sk8) * STQ_I + col;
    gu[ob0] = c0.x; gu[ob0 + 8ul] = c0.y; gu[ob0 + 16ul] = c0.z; gu[ob0 + 24ul] = c0.w;
    if (cnt == 2u) {
      const ulong ob1 = ulong((slot1 * 2u + pass) * 8u + sk8) * STQ_I + col;
      gu[ob1] = c1.x; gu[ob1 + 8ul] = c1.y; gu[ob1 + 16ul] = c1.z; gu[ob1 + 24ul] = c1.w;
    }
  }
}
"#;

const DN_RAG_BODY: &str = r#"
// Pair-grouped lean fused activation + down_proj body (`256` thr = 4 tb x 2 ks, `count in {1, 2}`, 0-ULP).
static inline void w6h_edn_rag_body(
    device const ushort* weights,
    device const half4* su,
    device const half4* sv,
    device const StqExpertMeta* meta_d,
    device const half4* sv_gu,
    device const StqExpertMeta* meta_g,
    device const float4* gu,
    device float4* pd,
    device const StqMoeTask* tasks,
    threadgroup float4* xp_buf,
    threadgroup float* sm,
    uint task_idx,
    uint blk,
    uint sg,
    ushort lane) {
  constexpr uint XP_H4 = STQ_I / 4u;
  const StqMoeTask task = tasks[task_idx];
  if (task.eid >= STQ_NUM_EXPERTS || task.count == 0u || task.count > 2u
      || task.slot0 >= STQ_MAX_SLOTS || task.slot1 >= STQ_MAX_SLOTS) return;
  const uint cnt = task.count, slot0 = task.slot0, slot1 = task.slot1;
  const StqExpertMeta em_d = meta_d[task.eid];
  const StqExpertMeta em_g = meta_g[task.eid];
  const ulong su0 = em_d.suh_off >> 2u;
  threadgroup half4* xp4 = (threadgroup half4*)xp_buf;
  for (uint job = sg; job < cnt * STQ_I_H128; job += 8u) {
    const uint m_i = job / STQ_I_H128, bi = job % STQ_I_H128;
    const uint sl = (m_i == 0u) ? slot0 : slot1;
    const uint base4 = bi * 32u;
    float4 g = float4(0.0f), u = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint sk4 = 0u; sk4 < 4u; ++sk4) {
      const ulong gb = ulong((sl * 2u) * 8u + sk4 * 2u) * XP_H4 + base4 + lane;
      const ulong ub = ulong((sl * 2u + 1u) * 8u + sk4 * 2u) * XP_H4 + base4 + lane;
      g += (gu[gb] + gu[gb + XP_H4]);
      u += (gu[ub] + gu[ub + XP_H4]);
    }
    const ulong sv_g0 = (em_g.svh_off >> 2u) + base4;
    const float4 gh = stq_h128_simd(g * 4096.0f, lane) * float4(sv_gu[sv_g0 + lane]);
    const float4 uh = stq_h128_simd(u * 4096.0f, lane) * float4(sv_gu[sv_g0 + XP_H4 + lane]);
    const float4 act_v = (gh / (1.0f + exp(-gh))) * uh;
    xp4[m_i * XP_H4 + base4 + lane] = half4(stq_h128_simd(act_v * float4(su[su0 + base4 + lane]), lane));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup half* xp0 = (const threadgroup half*)xp_buf;
  const threadgroup half* xp1 = xp0 + STQ_I;
  const uint tp = sg & 3u, ks = sg >> 2u, ot0 = blk * 8u + tp * 2u;
  device const ushort* tr = weights + em_d.trellis_u16_off;
  float4 c0 = float4(0.0f), c1 = float4(0.0f);
  if (cnt == 1u) {
    switch (uint(em_d.rate_n)) {
$dn_c1
      default: break;
    }
  } else {
    switch (uint(em_d.rate_n)) {
$dn_c2
      default: break;
    }
  }
  if ((lane & 3u) == 0u) {
    const uint rb = ks * 256u + tp * 32u + (uint(lane) >> 2u);
    sm[rb] = c0.x; sm[rb + 8u] = c0.y; sm[rb + 16u] = c0.z; sm[rb + 24u] = c0.w;
    if (cnt == 2u) {
      sm[rb + 128u] = c1.x; sm[rb + 136u] = c1.y; sm[rb + 144u] = c1.z; sm[rb + 152u] = c1.w;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < cnt) {
    const threadgroup float4* rp4 = (const threadgroup float4*)(sm + sg * 128u) + lane;
    const float4 v = rp4[0] + rp4[64u];
    const uint col = blk * 32u + lane;
    const uint sl = (sg == 0u) ? slot0 : slot1;
    const uint tok = sl / STQ_TOPK, k_slot = sl % STQ_TOPK;
    pd[ulong(tok * (STQ_TOPK + 1u) + k_slot) * (STQ_D / 4u) + col] =
        stq_h128_simd(v * 4096.0f, lane) * float4(sv[(em_d.svh_off >> 2u) + col]);
  }
}
"#;

// Pair-grouped ragged expert down_proj with optional co-scheduled 2-token-pair shared down_proj on tg.y < sh_y.
// Both routed and shared paths process cnt <= 2 tokens -> ZERO TGSM or register bloat on routed expert TGs!
const DN_RAG: &str = r#"
kernel void k_stq_edn_rag_w6h_rag(
    device const ushort* weights [[buffer(0)]],
    device const half4* su [[buffer(1)]],
    device const half4* sv [[buffer(2)]],
    device const StqExpertMeta* meta_d [[buffer(3)]],
    device const half4* sv_gu [[buffer(4)]],
    device const StqExpertMeta* meta_g [[buffer(5)]],
    device const float4* gu [[buffer(6)]],
    device float4* pd [[buffer(7)]],
    device const StqMoeTask* tasks [[buffer(8)]],
    device const uint* n_tasks_buf [[buffer(9)]],
    device const uint* sh_w [[buffer(10)]],
    device const half* sh_su [[buffer(11)]],
    device const float* sh_k6p [[buffer(12)]],
    device const half* sh_svg [[buffer(13)]],
    device const half* sh_svu [[buffer(14)]],
    device float* sh_part [[buffer(15)]],
    device const uint* ctl [[buffer(16)]],
    constant uint4& cfg_sh [[buffer(17)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  constexpr uint XP4_LEN = ((2u * STQ_I) > (2u * STQ_SH_I) ? (2u * STQ_I) : (2u * STQ_SH_I)) / 8u;
  threadgroup float4 xp_buf[XP4_LEN];
  threadgroup float sm[512];
  if (tg.x >= STQ_D_H128) return;
  const uint m_live = (cfg_sh.y != 0u) ? w6h_live(cfg_sh.z, cfg_sh.w, ctl) : 0u;
  const uint sh_y = (cfg_sh.y != 0u && m_live > 0u) ? (2u * ((m_live + 1u) >> 1u)) : 0u;
  if (tg.y < sh_y) {
    if (cfg_sh.x != 0u) {
      w6h_shdn_sk2_pair_body(sh_w, sh_su, sh_k6p, sh_svg, sh_svu, sh_part, (threadgroup half*)xp_buf,
                             cfg_sh.x, cfg_sh.z, m_live, tg.x, (tg.y >> 1u) * 2u, tg.y & 1u, sg, lane);
    }
    return;
  }
  const uint n_tasks = min(n_tasks_buf[0], STQ_MOE_MAX_TASKS);
  const uint task_idx = tg.y - sh_y;
  if (n_tasks == 0u || task_idx >= n_tasks) return;
  w6h_edn_rag_body(weights, su, sv, meta_d, sv_gu, meta_g, gu, pd, tasks, xp_buf, sm, task_idx, tg.x, sg, lane);
}
"#;
