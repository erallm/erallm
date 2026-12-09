//! Wave 6K-2 shared-down (`k_stq_k6_shdn_sk4_w6h_m{1..6}` + `w6h_shdn_sk2_m{1..6}_body`) and
//! fused Split-K residual write (`k_stq_k6_red_hc_write_w6h`) MSL codegen.
use super::*;

pub(super) fn emit(s: &mut String) {
    emit_shdn_sk2_m1_helper(s);
    emit_shdn_sk2_pair_helper(s);
    for m in 2..=6usize {
        emit_shdn_sk2_helper(s, m);
    }
    for m in 1..=6usize {
        emit_shdn_sk4(s, m);
    }
    s.push_str(RED_HC_WRITE_SRC);
}

// Lean 2-token-pair shared-down body (cnt in {1, 2}, ONLY 8 accumulators & 2*STQ_SH_I half TGSM)
// co-scheduled inside k_stq_edn_rag_w6h_rag with ZERO register or TGSM overhead on routed expert TGs.
fn emit_shdn_sk2_pair_helper(s: &mut String) {
    writeln!(
        s,
        r#"static inline void w6h_shdn_sk2_pair_body(
    device const uint* w,
    device const half* su_dn,
    device const float* part,
    device const half* svg,
    device const half* svu,
    device float* sh_part,
    threadgroup half* xp,
    uint S,
    uint mt,
    uint m_live,
    uint blk,
    uint t0,
    uint k2,
    uint sg,
    ushort lane) {{
  constexpr uint SH_B = STQ_SH_I / 128u;
  const uint ot = STQ_IT_D, tb = sg & 3u, ks = (sg >> 2u) * 2u + k2;
  const uint cnt = min(2u, m_live - t0);
  for (uint job = sg; job < cnt * SH_B; job += 8u) {{
    const uint loc = job / SH_B, bi = job % SH_B;
    const uint tc = t0 + loc, col0 = bi * 128u;
    float4 g = float4(0.0f), u = float4(0.0f);
    for (uint k = 0u; k < S; ++k) {{
      const ulong ig = ulong(tc * S + k) * STQ_SH_I + ulong(col0) + ulong(lane);
      const ulong iu = ulong((mt + tc) * S + k) * STQ_SH_I + ulong(col0) + ulong(lane);
      g += float4(part[ig], part[ig + 32ul], part[ig + 64ul], part[ig + 96ul]);
      u += float4(part[iu], part[iu + 32ul], part[iu + 64ul], part[iu + 96ul]);
    }}
    const float4 sv_g = float4(float(svg[col0 + lane]), float(svg[col0 + lane + 32u]),
                               float(svg[col0 + lane + 64u]), float(svg[col0 + lane + 96u]));
    const float4 sv_u = float4(float(svu[col0 + lane]), float(svu[col0 + lane + 32u]),
                               float(svu[col0 + lane + 64u]), float(svu[col0 + lane + 96u]));
    g = stq_h128_simd(g * 4096.0f, lane) * sv_g;
    u = stq_h128_simd(u * 4096.0f, lane) * sv_u;
    const float4 act = (g / (1.0f + exp(-g))) * u;
    const float4 su_d = float4(float(su_dn[col0 + lane]), float(su_dn[col0 + lane + 32u]),
                               float(su_dn[col0 + lane + 64u]), float(su_dn[col0 + lane + 96u]));
    const float4 r = stq_h128_simd(act * su_d, lane);
    const uint ob = loc * STQ_SH_I + col0;
    xp[ob + lane] = half(r.x);
    xp[ob + lane + 32u] = half(r.y);
    xp[ob + lane + 64u] = half(r.z);
    xp[ob + lane + 96u] = half(r.w);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (cnt == 1u) {{
    float lo0_0 = 0.0f, hi0_0 = 0.0f, lo0_1 = 0.0f, hi0_1 = 0.0f;"#
    )
    .unwrap();
    emit_k6_tk_loop(s, 1, 4, false, "xp", "STQ_SH_I", "0u", "SH_B", "ks");
    writeln!(
        s,
        r#"    lo0_0 += simd_shuffle_xor(lo0_0, 1u); lo0_0 += simd_shuffle_xor(lo0_0, 2u);
    hi0_0 += simd_shuffle_xor(hi0_0, 1u); hi0_0 += simd_shuffle_xor(hi0_0, 2u);
    lo0_1 += simd_shuffle_xor(lo0_1, 1u); lo0_1 += simd_shuffle_xor(lo0_1, 2u);
    hi0_1 += simd_shuffle_xor(hi0_1, 1u); hi0_1 += simd_shuffle_xor(hi0_1, 2u);
    if ((lane & 3u) == 0u) {{
      const uint col = blk * 128u + tb * 32u + (uint(lane) >> 2u);
      const ulong ob = ulong(t0 * 4u + ks) * STQ_D + col;
      sh_part[ob] = lo0_0; sh_part[ob + 8ul] = hi0_0;
      sh_part[ob + 16ul] = lo0_1; sh_part[ob + 24ul] = hi0_1;
    }}
  }} else {{
    float lo0_0 = 0.0f, hi0_0 = 0.0f, lo0_1 = 0.0f, hi0_1 = 0.0f;
    float lo1_0 = 0.0f, hi1_0 = 0.0f, lo1_1 = 0.0f, hi1_1 = 0.0f;"#
    )
    .unwrap();
    emit_k6_tk_loop(s, 2, 4, false, "xp", "STQ_SH_I", "0u", "SH_B", "ks");
    writeln!(
        s,
        r#"    lo0_0 += simd_shuffle_xor(lo0_0, 1u); lo0_0 += simd_shuffle_xor(lo0_0, 2u);
    hi0_0 += simd_shuffle_xor(hi0_0, 1u); hi0_0 += simd_shuffle_xor(hi0_0, 2u);
    lo0_1 += simd_shuffle_xor(lo0_1, 1u); lo0_1 += simd_shuffle_xor(lo0_1, 2u);
    hi0_1 += simd_shuffle_xor(hi0_1, 1u); hi0_1 += simd_shuffle_xor(hi0_1, 2u);
    lo1_0 += simd_shuffle_xor(lo1_0, 1u); lo1_0 += simd_shuffle_xor(lo1_0, 2u);
    hi1_0 += simd_shuffle_xor(hi1_0, 1u); hi1_0 += simd_shuffle_xor(hi1_0, 2u);
    lo1_1 += simd_shuffle_xor(lo1_1, 1u); lo1_1 += simd_shuffle_xor(lo1_1, 2u);
    hi1_1 += simd_shuffle_xor(hi1_1, 1u); hi1_1 += simd_shuffle_xor(hi1_1, 2u);
    if ((lane & 3u) == 0u) {{
      const uint col = blk * 128u + tb * 32u + (uint(lane) >> 2u);
      const ulong ob0 = ulong(t0 * 4u + ks) * STQ_D + col;
      sh_part[ob0] = lo0_0; sh_part[ob0 + 8ul] = hi0_0;
      sh_part[ob0 + 16ul] = lo0_1; sh_part[ob0 + 24ul] = hi0_1;
      const ulong ob1 = ulong((t0 + 1u) * 4u + ks) * STQ_D + col;
      sh_part[ob1] = lo1_0; sh_part[ob1 + 8ul] = hi1_0;
      sh_part[ob1 + 16ul] = lo1_1; sh_part[ob1 + 24ul] = hi1_1;
    }}
  }}
}}
"#
    )
    .unwrap();
}

// Reusable M=1 2-TG x 256-thr shared-down body (ks = (sg >> 2) * 2 + k2 -> exact ks=0..3 partials in sh_part).
// Invoked both by k_stq_k6_shdn_sk4_w6h_m1 and fused inside k_stq_edn_rag_w6h_m1 (160 TGs = 4.0 exact waves).
fn emit_shdn_sk2_m1_helper(s: &mut String) {
    writeln!(
        s,
        r#"static inline void w6h_shdn_sk2_m1_body(
    device const uint* w,
    device const half* su_dn,
    device const float* part,
    device const half* svg,
    device const half* svu,
    device float* sh_part,
    threadgroup half* xp,
    uint S,
    uint blk,
    uint k2,
    uint sg,
    ushort lane) {{
  constexpr uint SH_B = STQ_SH_I / 128u;
  const uint ot = STQ_IT_D, tb = sg & 3u, ks = (sg >> 2u) * 2u + k2;
  for (uint bi = sg; bi < SH_B; bi += 8u) {{
    const uint col0 = bi * 128u;
    float4 g = float4(0.0f), u = float4(0.0f);
    for (uint k = 0u; k < S; ++k) {{
      const ulong ig = ulong(k) * STQ_SH_I + ulong(col0) + ulong(lane);
      const ulong iu = ulong(S + k) * STQ_SH_I + ulong(col0) + ulong(lane);
      g += float4(part[ig], part[ig + 32ul], part[ig + 64ul], part[ig + 96ul]);
      u += float4(part[iu], part[iu + 32ul], part[iu + 64ul], part[iu + 96ul]);
    }}
    const float4 sv_g = float4(float(svg[col0 + lane]), float(svg[col0 + lane + 32u]),
                               float(svg[col0 + lane + 64u]), float(svg[col0 + lane + 96u]));
    const float4 sv_u = float4(float(svu[col0 + lane]), float(svu[col0 + lane + 32u]),
                               float(svu[col0 + lane + 64u]), float(svu[col0 + lane + 96u]));
    g = stq_h128_simd(g * 4096.0f, lane) * sv_g;
    u = stq_h128_simd(u * 4096.0f, lane) * sv_u;
    const float4 act = (g / (1.0f + exp(-g))) * u;
    const float4 su_d = float4(float(su_dn[col0 + lane]), float(su_dn[col0 + lane + 32u]),
                               float(su_dn[col0 + lane + 64u]), float(su_dn[col0 + lane + 96u]));
    const float4 r = stq_h128_simd(act * su_d, lane);
    xp[col0 + lane] = half(r.x);
    xp[col0 + lane + 32u] = half(r.y);
    xp[col0 + lane + 64u] = half(r.z);
    xp[col0 + lane + 96u] = half(r.w);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float lo0_0 = 0.0f, hi0_0 = 0.0f;
  float lo0_1 = 0.0f, hi0_1 = 0.0f;"#
    )
    .unwrap();
    emit_k6_tk_loop(s, 1, 4, false, "xp", "STQ_SH_I", "0u", "SH_B", "ks");
    writeln!(
        s,
        r#"  lo0_0 += simd_shuffle_xor(lo0_0, 1u); lo0_0 += simd_shuffle_xor(lo0_0, 2u);
  hi0_0 += simd_shuffle_xor(hi0_0, 1u); hi0_0 += simd_shuffle_xor(hi0_0, 2u);
  lo0_1 += simd_shuffle_xor(lo0_1, 1u); lo0_1 += simd_shuffle_xor(lo0_1, 2u);
  hi0_1 += simd_shuffle_xor(hi0_1, 1u); hi0_1 += simd_shuffle_xor(hi0_1, 2u);
  if ((lane & 3u) == 0u) {{
    const uint col = blk * 128u + tb * 32u + (uint(lane) >> 2u);
    const ulong ob = ulong(ks) * STQ_D + col;
    sh_part[ob] = lo0_0; sh_part[ob + 8ul] = hi0_0;
    sh_part[ob + 16ul] = lo0_1; sh_part[ob + 24ul] = hi0_1;
  }}
}}
"#
    )
    .unwrap();
}

// Reusable M = 2..6 2-TG x 256-thr shared-down body (ks = (sg >> 2) * 2 + k2 -> exact ks=0..3 partials in sh_part).
// Invoked both by k_stq_k6_shdn_sk4_w6h_m{M} and co-scheduled inside k_stq_edn_rag_w6h_rag_m{M}.
fn emit_shdn_sk2_helper(s: &mut String, m_cap: usize) {
    writeln!(
        s,
        r#"static inline void w6h_shdn_sk2_m{m_cap}_body(
    device const uint* w,
    device const half* su_dn,
    device const float* part,
    device const half* svg,
    device const half* svu,
    device float* sh_part,
    threadgroup half* xp,
    uint S,
    uint m_live,
    uint blk,
    uint k2,
    uint sg,
    ushort lane) {{
  constexpr uint M = {m_cap}u;
  constexpr uint SH_B = STQ_SH_I / 128u;
  const uint ot = STQ_IT_D, tb = sg & 3u, ks = (sg >> 2u) * 2u + k2;
  for (uint job = sg; job < M * SH_B; job += 8u) {{
    const uint t = job / SH_B, bi = job % SH_B;
    const uint tc = min(t, m_live - 1u), col0 = bi * 128u;
    float4 g = float4(0.0f), u = float4(0.0f);
    for (uint k = 0u; k < S; ++k) {{
      const ulong ig = ulong(tc * S + k) * STQ_SH_I + ulong(col0) + ulong(lane);
      const ulong iu = ulong((M + tc) * S + k) * STQ_SH_I + ulong(col0) + ulong(lane);
      g += float4(part[ig], part[ig + 32ul], part[ig + 64ul], part[ig + 96ul]);
      u += float4(part[iu], part[iu + 32ul], part[iu + 64ul], part[iu + 96ul]);
    }}
    const float4 sv_g = float4(float(svg[col0 + lane]), float(svg[col0 + lane + 32u]),
                               float(svg[col0 + lane + 64u]), float(svg[col0 + lane + 96u]));
    const float4 sv_u = float4(float(svu[col0 + lane]), float(svu[col0 + lane + 32u]),
                               float(svu[col0 + lane + 64u]), float(svu[col0 + lane + 96u]));
    g = stq_h128_simd(g * 4096.0f, lane) * sv_g;
    u = stq_h128_simd(u * 4096.0f, lane) * sv_u;
    const float4 act = (g / (1.0f + exp(-g))) * u;
    const float4 su_d = float4(float(su_dn[col0 + lane]), float(su_dn[col0 + lane + 32u]),
                               float(su_dn[col0 + lane + 64u]), float(su_dn[col0 + lane + 96u]));
    const float4 r = stq_h128_simd(act * su_d, lane);
    const uint ob = t * STQ_SH_I + col0;
    xp[ob + lane] = half(r.x);
    xp[ob + lane + 32u] = half(r.y);
    xp[ob + lane + 64u] = half(r.z);
    xp[ob + lane + 96u] = half(r.w);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);"#
    )
    .unwrap();
    for t in 0..m_cap {
        for j in 0..2usize {
            writeln!(s, "  float lo{t}_{j} = 0.0f, hi{t}_{j} = 0.0f;").unwrap();
        }
    }
    emit_k6_tk_loop(s, m_cap, 4, false, "xp", "STQ_SH_I", "0u", "SH_B", "ks");
    for t in 0..m_cap {
        for j in 0..2usize {
            for v in ["lo", "hi"] {
                writeln!(
                    s,
                    "  {v}{t}_{j} += simd_shuffle_xor({v}{t}_{j}, 1u); {v}{t}_{j} += simd_shuffle_xor({v}{t}_{j}, 2u);"
                )
                .unwrap();
            }
        }
    }
    writeln!(
        s,
        "  if ((lane & 3u) == 0u) {{\n    const uint col = blk * 128u + tb * 32u + (uint(lane) >> 2u);"
    )
    .unwrap();
    for t in 0..m_cap {
        writeln!(
            s,
            "    if ({t}u < m_live) {{\n      const ulong ob = ulong({t}u * 4u + ks) * STQ_D + col;\n      sh_part[ob] = lo{t}_0; sh_part[ob + 8ul] = hi{t}_0;\n      sh_part[ob + 16ul] = lo{t}_1; sh_part[ob + 24ul] = hi{t}_1;\n    }}"
        )
        .unwrap();
    }
    writeln!(s, "  }}\n}}\n").unwrap();
}

// 4-way K-split fused shared down: Grid (STQ_D_H128, 2, 1) x 256 thr (8 SGs = 4 tb x 2 ks_pair, ks = (sg>>2)*2 + tgp.y).
fn emit_shdn_sk4(s: &mut String, m_cap: usize) {
    writeln!(
        s,
        r#"kernel void k_stq_k6_shdn_sk4_w6h_m{m_cap}(
    device const uint* w [[buffer(0)]],
    device const half* su_dn [[buffer(1)]],
    device const float* part [[buffer(2)]],
    device const half* svg [[buffer(3)]],
    device const half* svu [[buffer(4)]],
    device float* sh_part [[buffer(5)]],
    device const uint* ctl [[buffer(6)]],
    constant uint4& cfg [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  constexpr uint M = {m_cap}u;
  constexpr uint XP_F32 = (M * STQ_SH_I) / 2u;
  const uint S = cfg.x, blk = tgp.x, k2 = tgp.y;
  const uint m_live = w6h_live(M, cfg.y, ctl);
  if (m_live == 0u || S == 0u || blk >= STQ_D_H128 || k2 >= 2u) return;
  threadgroup float smem[XP_F32];
  threadgroup half* xp = (threadgroup half*)smem;"#
    )
    .unwrap();
    if m_cap == 1 {
        writeln!(
            s,
            "  w6h_shdn_sk2_m1_body(w, su_dn, part, svg, svu, sh_part, xp, S, blk, k2, sg, lane);\n}}\n"
        )
        .unwrap();
    } else {
        writeln!(
            s,
            "  w6h_shdn_sk2_m{m_cap}_body(w, su_dn, part, svg, svu, sh_part, xp, S, m_live, blk, k2, sg, lane);\n}}\n"
        )
        .unwrap();
    }
}

const RED_HC_WRITE_SRC: &str = r#"
kernel void k_stq_k6_red_hc_write_w6h(
    device const float* part [[buffer(0)]],
    device const half* svh [[buffer(1)]],
    device const float* inj [[buffer(2)]],
    device float* h [[buffer(3)]],
    device const uint* ctl [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint m_width = dims.x, S = dims.y, masked = dims.z;
  const uint blk = tgp.x, t = tgp.y;
  const uint col0 = blk * 128u;
  if (t >= w6h_live(m_width, masked, ctl) || col0 >= STQ_D || S == 0u) return;
  threadgroup float br_sm[128];
  if (sg == 0u) {
    float4 v = float4(0.0f);
    for (uint s = 0u; s < S; ++s) {
      const ulong pb = ulong(s * m_width + t) * STQ_D + ulong(col0) + ulong(lane);
      v += float4(part[pb], part[pb + 32ul], part[pb + 64ul], part[pb + 96ul]);
    }
    const float4 r = stq_h128_simd(v * 4096.0f, lane);
    br_sm[lane] = r.x * float(svh[col0 + uint(lane)]);
    br_sm[lane + 32u] = r.y * float(svh[col0 + uint(lane) + 32u]);
    br_sm[lane + 64u] = r.z * float(svh[col0 + uint(lane) + 64u]);
    br_sm[lane + 96u] = r.w * float(svh[col0 + uint(lane) + 96u]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float g = inj[ulong(t) * 4ul + sg];
  const float4 bv = ((threadgroup const float4*)br_sm)[lane];
  device float4* hs = (device float4*)(h + (ulong(t) * 4ul + sg) * STQ_D + col0);
  hs[lane] += bv * g;
}

// Masked fallback HC branch write (0-ULP identical to k_stq_hc_write on live rows, guards inactive rows via w6h_live).
// Grid: (STQ_D_H128, mt, 1) x 128 thr (4 SGs, 1 SG per HC stream).
kernel void k_stq_hc_write_w6h(
    device float* h [[buffer(0)]],
    device const float* br [[buffer(1)]],
    device const float* inj [[buffer(2)]],
    device const uint* ctl [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tgp.x, t = tgp.y;
  const uint col0 = blk * 128u;
  if (t >= w6h_live(dims.x, dims.y, ctl) || col0 >= STQ_D) return;
  const float g = inj[ulong(t) * 4ul + sg];
  const float4 bv = ((device const float4*)(br + ulong(t) * STQ_D + col0))[lane];
  device float4* hs = (device float4*)(h + (ulong(t) * 4ul + sg) * STQ_D + col0);
  hs[lane] += bv * g;
}
"#;
