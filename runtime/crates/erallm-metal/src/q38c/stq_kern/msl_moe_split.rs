use super::*;

/// Generate a Multi-TG Split-K gate/up ragged MoE projection kernel `name` (`grid = (I_H128, n_tasks, 2 * STQ_EGU_GU_SK)`,
/// `4 * nks * 32` threads/TG). Hoists `H128_pre` once before `switch(rate_n)` (zero chunk loop, 3 static barriers total)
/// and writes unscaled split partials to `gu[((slot * 2 + pass) * STQ_EGU_GU_SK + sk) * STQ_I + col]` for `k_stq_egu_act`.
pub fn egu_gu_msl(name: &str, cfg: &ModelCfg, nks: usize) -> String {
    assert!(
        matches!(nks, 1 | 2 | 4),
        "egu_gu_msl requires nks in {{1, 2, 4}}, got {nks}"
    );
    assert_eq!(
        cfg.d_h128() % STQ_EGU_GU_SK,
        0,
        "D_H128={} not divisible by STQ_EGU_GU_SK={STQ_EGU_GU_SK}",
        cfg.d_h128()
    );
    let nsg = 4 * nks;
    let i_h128 = cfg.i_h128();
    let sk_cnt = STQ_EGU_GU_SK;
    let z_max = 2 * sk_cnt;
    let h128_per_sk = cfg.d_h128() / sk_cnt;
    let k_tiles_per_sk = h128_per_sk * 8;
    let xp_half4_stride = h128_per_sk * 32;
    let xp_half_stride = h128_per_sk * 128;
    let sm4_len = (h128_per_sk * 32).max(nks * 64);
    let mut s = String::with_capacity(4 * 1024);
    writeln!(
        s,
        r#"kernel void {name}(
    device const ushort* trellis_gu [[buffer(0)]],
    device const half* suh_gu [[buffer(1)]],
    device const StqExpertMeta* em_g [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* gu [[buffer(4)]],
    device const StqMoeTask* tasks [[buffer(5)]],
    device const uint* n_tasks_buf [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint n_tasks = min(n_tasks_buf[0], STQ_MOE_PREFILL_MAX_TASKS);
  const uint blk = tgp.x, ti = tgp.y, z = tgp.z;
  // Threadgroup-uniform early return before any threadgroup_barrier.
  if (n_tasks == 0u || blk >= {i_h128}u || ti >= n_tasks || z >= {z_max}u) return;
  const StqMoeTask task = tasks[ti];
  if (task.eid >= STQ_NUM_EXPERTS || task.count == 0u || task.count > 2u || task.slot0 >= STQ_PREFILL_MAX_SLOTS || task.slot1 >= STQ_PREFILL_MAX_SLOTS) return;
  const uint pass = z & 1u;
  const uint sk = z >> 1u;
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
  threadgroup float4 sm4[{sm4_len}];
  threadgroup half4* xp4 = (threadgroup half4*)sm4;
  const uint blk0 = sk * {h128_per_sk}u;
  const device float4* x40 = (const device float4*)(x + tok0 * STQ_D);
  const device float4* x41 = (const device float4*)(x + tok1 * STQ_D);
  const device half4* su4 = (const device half4*)(suh_gu + em.suh_off + pass * STQ_D);
  for (uint bi = sg; bi < {h128_per_sk}u; bi += {nsg}u) {{
    const uint q = (blk0 + bi) * 32u + uint(lane);
    const uint ql = bi * 32u + uint(lane);
    const float4 sv = float4(su4[q]);
    xp4[ql] = half4(stq_h128_simd(x40[q] * sv, lane));
    if (cnt == 2u) {{
      xp4[{xp_half4_stride}u + ql] = half4(stq_h128_simd(x41[q] * sv, lane));
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup half* xp0 = (const threadgroup half*)sm4;
  const threadgroup half* xp1 = xp0 + {xp_half_stride}u;
  float4 c = float4(0.0f), d = float4(0.0f);
  if (cnt <= 1u) {{
    switch (rate_n) {{"#
    )
    .unwrap();
    for n in STQ_RATES {
        writeln!(
            s,
            "      case {n}u: stq_rag_2ot_lean<{n}u, 1u, STQ_OT_I, {k_tiles_per_sk}u, {nks}u>(trellis_gu, em.trellis_u16_off, (pass != 0u) ? (ulong(STQ_GU_TILES) * {n}ul) : 0ul, xp0, xp1, ot0, sk, ks, lane, c, d); break;"
        )
        .unwrap();
    }
    s.push_str(
        r#"      default: break;
    }
  } else {
    switch (rate_n) {
"#,
    );
    for n in STQ_RATES {
        writeln!(
            s,
            "      case {n}u: stq_rag_2ot_lean<{n}u, 2u, STQ_OT_I, {k_tiles_per_sk}u, {nks}u>(trellis_gu, em.trellis_u16_off, (pass != 0u) ? (ulong(STQ_GU_TILES) * {n}ul) : 0ul, xp0, xp1, ot0, sk, ks, lane, c, d); break;"
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"      default: break;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sm = (threadgroup float*)sm4;
  if ((lane & 3u) == 0u) {{
    const uint rb = ks * 256u + tp * 32u + (uint(lane) >> 2u);
    sm[rb] = c.x; sm[rb + 8u] = c.y; sm[rb + 16u] = c.z; sm[rb + 24u] = c.w;
    if (cnt == 2u) {{
      sm[rb + 128u] = d.x; sm[rb + 136u] = d.y; sm[rb + 144u] = d.z; sm[rb + 152u] = d.w;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < cnt) {{
    const threadgroup float4* rp4 = (const threadgroup float4*)(sm + sg * 128u) + lane;
    float4 v = rp4[0];
    for (uint k = 1u; k < {nks}u; k++) {{
      v += rp4[k * 64u];
    }}
    const uint base = blk * 128u;
    const uint slot = (sg == 0u) ? slot0 : slot1;
    ((device float4*)(gu + ((slot * 2u + pass) * {sk_cnt}u + sk) * STQ_I + base))[lane] = v;
  }}
}}"#
    )
    .unwrap();
    s
}

/// Generate a C == 1 specialized Multi-TG Split-K gate/up ragged MoE kernel (`k_stq_egu_gu_m1`, `1024-1280 B` TG smem,
/// low registers for maximum occupancy at M = 1 decode where router top-k guarantees `task.count == 1`).
/// Bitwise identical to `k_stq_egu_gu` for `C == 1`.
pub fn egu_gu_m1_msl(name: &str, cfg: &ModelCfg, nks: usize) -> String {
    assert!(
        matches!(nks, 1 | 2 | 4),
        "egu_gu_m1_msl requires nks in {{1, 2, 4}}, got {nks}"
    );
    assert_eq!(
        cfg.d_h128() % STQ_EGU_GU_SK,
        0,
        "D_H128={} not divisible by STQ_EGU_GU_SK={STQ_EGU_GU_SK}",
        cfg.d_h128()
    );
    let nsg = 4 * nks;
    let i_h128 = cfg.i_h128();
    let sk_cnt = STQ_EGU_GU_SK;
    let z_max = 2 * sk_cnt;
    let h128_per_sk = cfg.d_h128() / sk_cnt;
    let k_tiles_per_sk = h128_per_sk * 8;
    let sm4_len = (h128_per_sk * 16).max(nks * 32);
    let mut s = String::with_capacity(3 * 1024);
    writeln!(
        s,
        r#"kernel void {name}(
    device const ushort* trellis_gu [[buffer(0)]],
    device const half* suh_gu [[buffer(1)]],
    device const StqExpertMeta* em_g [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* gu [[buffer(4)]],
    device const StqMoeTask* tasks [[buffer(5)]],
    device const uint* n_tasks_buf [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint n_tasks = min(n_tasks_buf[0], STQ_MOE_PREFILL_MAX_TASKS);
  const uint blk = tgp.x, ti = tgp.y, z = tgp.z;
  // Threadgroup-uniform early return before any threadgroup_barrier.
  if (n_tasks == 0u || blk >= {i_h128}u || ti >= n_tasks || z >= {z_max}u) return;
  const StqMoeTask task = tasks[ti];
  if (task.eid >= STQ_NUM_EXPERTS || task.count != 1u || task.slot0 >= STQ_PREFILL_MAX_SLOTS) return;
  const uint pass = z & 1u;
  const uint sk = z >> 1u;
  const uint eid = task.eid;
  const uint slot0 = task.slot0;
  const uint tok0 = slot0 / STQ_TOPK;
  const StqExpertMeta em = em_g[eid];
  const uint rate_n = uint(em.rate_n);
  const uint tp = sg & 3u;
  const uint ks = sg >> 2u;
  const uint ot0 = blk * 8u + tp * 2u;
  threadgroup float4 sm4[{sm4_len}];
  threadgroup half4* xp4 = (threadgroup half4*)sm4;
  const uint blk0 = sk * {h128_per_sk}u;
  const device float4* x40 = (const device float4*)(x + tok0 * STQ_D);
  const device half4* su4 = (const device half4*)(suh_gu + em.suh_off + pass * STQ_D);
  for (uint bi = sg; bi < {h128_per_sk}u; bi += {nsg}u) {{
    const uint q = (blk0 + bi) * 32u + uint(lane);
    const uint ql = bi * 32u + uint(lane);
    xp4[ql] = half4(stq_h128_simd(x40[q] * float4(su4[q]), lane));
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup half* xp0 = (const threadgroup half*)sm4;
  float4 c = float4(0.0f), d_unused = float4(0.0f);
  switch (rate_n) {{"#
    )
    .unwrap();
    for n in STQ_RATES {
        writeln!(
            s,
            "    case {n}u: stq_rag_2ot_lean<{n}u, 1u, STQ_OT_I, {k_tiles_per_sk}u, {nks}u>(trellis_gu, em.trellis_u16_off, (pass != 0u) ? (ulong(STQ_GU_TILES) * {n}ul) : 0ul, xp0, xp0, ot0, sk, ks, lane, c, d_unused); break;"
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"    default: break;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sm = (threadgroup float*)sm4;
  if ((lane & 3u) == 0u) {{
    const uint rb = ks * 128u + tp * 32u + (uint(lane) >> 2u);
    sm[rb] = c.x; sm[rb + 8u] = c.y; sm[rb + 16u] = c.z; sm[rb + 24u] = c.w;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {{
    const threadgroup float4* rp4 = (const threadgroup float4*)sm + lane;
    float4 v = rp4[0];
    for (uint k = 1u; k < {nks}u; k++) {{
      v += rp4[k * 32u];
    }}
    const uint base = blk * 128u;
    ((device float4*)(gu + ((slot0 * 2u + pass) * {sk_cnt}u + sk) * STQ_I + base))[lane] = v;
  }}
}}"#
    )
    .unwrap();
    s
}

/// Generate K-split ragged `down_proj` kernel `name` (`grid = (D_H128, n_tasks, 1)`, `4 * nks * 32` threads/TG).
/// Hoists `float4` `H128_pre` before `switch(rate_n)` and uses `stq_rag_2ot_lean` for low register pressure and 2x MLP.
pub fn edn_rag_msl(name: &str, cfg: &ModelCfg, nks: usize, m1_only: bool) -> String {
    assert!(
        matches!(nks, 1 | 2 | 4),
        "edn_rag_msl requires nks in {{1, 2, 4}}, got {nks}"
    );
    let nsg = 4 * nks;
    let d_h128 = cfg.d_h128();
    let i_h128 = cfg.i_h128();
    let xp_half4_stride = i_h128 * 32;
    let xp_half_stride = i_h128 * 128;
    let sm4_len = if m1_only {
        (i_h128 * 16).max(nks * 32)
    } else {
        (i_h128 * 32).max(nks * 64)
    };
    let mut s = String::with_capacity(4 * 1024);
    let cnt_guard = if m1_only {
        "task.count != 1u || task.slot0 >= STQ_PREFILL_MAX_SLOTS"
    } else {
        "task.count == 0u || task.count > 2u || task.slot0 >= STQ_PREFILL_MAX_SLOTS || task.slot1 >= STQ_PREFILL_MAX_SLOTS"
    };
    writeln!(
        s,
        r#"kernel void {name}(
    device const ushort* trellis_dn [[buffer(0)]],
    device const half* suh_dn [[buffer(1)]],
    device const half* svh_dn [[buffer(2)]],
    device const StqExpertMeta* em_d [[buffer(3)]],
    device const float* act [[buffer(4)]],
    device float* pd [[buffer(5)]],
    device const StqMoeTask* tasks [[buffer(6)]],
    device const uint* n_tasks_buf [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint n_tasks = min(n_tasks_buf[0], STQ_MOE_PREFILL_MAX_TASKS);
  const uint blk = tgp.x, ti = tgp.y;
  // Threadgroup-uniform early return before any threadgroup_barrier.
  if (n_tasks == 0u || blk >= {d_h128}u || ti >= n_tasks) return;
  const StqMoeTask task = tasks[ti];
  if (task.eid >= STQ_NUM_EXPERTS || {cnt_guard}) return;
  const uint eid = task.eid;
  const uint slot0 = task.slot0;"#
    )
    .unwrap();
    if !m1_only {
        s.push_str("  const uint cnt = task.count;\n  const uint slot1 = task.slot1;\n");
    }
    writeln!(
        s,
        r#"  const StqExpertMeta em = em_d[eid];
  const uint rate_n = uint(em.rate_n);
  const uint tp = sg & 3u;
  const uint ks = sg >> 2u;
  const uint ot0 = blk * 8u + tp * 2u;
  threadgroup float4 sm4[{sm4_len}];
  threadgroup half4* xp4 = (threadgroup half4*)sm4;
  const device float4* a40 = (const device float4*)(act + slot0 * STQ_I);"#
    )
    .unwrap();
    if !m1_only {
        s.push_str("  const device float4* a41 = (const device float4*)(act + slot1 * STQ_I);\n");
    }
    writeln!(
        s,
        r#"  const device half4* su4 = (const device half4*)(suh_dn + em.suh_off);
  for (uint bi = sg; bi < STQ_I_H128; bi += {nsg}u) {{
    const uint q = bi * 32u + uint(lane);
    const float4 sv = float4(su4[q]);
    xp4[q] = half4(stq_h128_simd(a40[q] * sv, lane));"#
    )
    .unwrap();
    if !m1_only {
        writeln!(
            s,
            "    if (cnt == 2u) {{\n      xp4[{xp_half4_stride}u + q] = half4(stq_h128_simd(a41[q] * sv, lane));\n    }}"
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup half* xp0 = (const threadgroup half*)sm4;"#
    )
    .unwrap();
    if m1_only {
        s.push_str("  float4 c = float4(0.0f), d_unused = float4(0.0f);\n  switch (rate_n) {\n");
        for n in STQ_RATES {
            writeln!(
                s,
                "    case {n}u: stq_rag_2ot_lean<{n}u, 1u, STQ_IT_D, STQ_OT_I, {nks}u>(trellis_dn, em.trellis_u16_off, 0ul, xp0, xp0, ot0, 0u, ks, lane, c, d_unused); break;"
            )
            .unwrap();
        }
        writeln!(
            s,
            r#"    default: break;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sm = (threadgroup float*)sm4;
  if ((lane & 3u) == 0u) {{
    const uint rb = ks * 128u + tp * 32u + (uint(lane) >> 2u);
    sm[rb] = c.x; sm[rb + 8u] = c.y; sm[rb + 16u] = c.z; sm[rb + 24u] = c.w;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {{
    const threadgroup float4* rp4 = (const threadgroup float4*)sm + lane;
    float4 v = rp4[0];
    for (uint k = 1u; k < {nks}u; k++) {{
      v += rp4[k * 32u];
    }}
    v = float4(stq_out(v.x), stq_out(v.y), stq_out(v.z), stq_out(v.w));
    const uint base = blk * 128u;
    const uint tok = slot0 / STQ_TOPK;
    const uint k_slot = slot0 % STQ_TOPK;
    const device half4* sv4 = (const device half4*)(svh_dn + em.svh_off + base);
    const float4 yv = stq_h128_simd(v, lane) * float4(sv4[lane]);
    ((device float4*)(pd + (tok * (STQ_TOPK + 1u) + k_slot) * STQ_D + base))[lane] = yv;
  }}
}}"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            "  const threadgroup half* xp1 = xp0 + {xp_half_stride}u;\n  float4 c = float4(0.0f), d = float4(0.0f);\n  if (cnt <= 1u) {{\n    switch (rate_n) {{"
        )
        .unwrap();
        for n in STQ_RATES {
            writeln!(
                s,
                "      case {n}u: stq_rag_2ot_lean<{n}u, 1u, STQ_IT_D, STQ_OT_I, {nks}u>(trellis_dn, em.trellis_u16_off, 0ul, xp0, xp1, ot0, 0u, ks, lane, c, d); break;"
            )
            .unwrap();
        }
        s.push_str("      default: break;\n    }\n  } else {\n    switch (rate_n) {\n");
        for n in STQ_RATES {
            writeln!(
                s,
                "      case {n}u: stq_rag_2ot_lean<{n}u, 2u, STQ_IT_D, STQ_OT_I, {nks}u>(trellis_dn, em.trellis_u16_off, 0ul, xp0, xp1, ot0, 0u, ks, lane, c, d); break;"
            )
            .unwrap();
        }
        writeln!(
            s,
            r#"      default: break;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sm = (threadgroup float*)sm4;
  if ((lane & 3u) == 0u) {{
    const uint rb = ks * 256u + tp * 32u + (uint(lane) >> 2u);
    sm[rb] = c.x; sm[rb + 8u] = c.y; sm[rb + 16u] = c.z; sm[rb + 24u] = c.w;
    if (cnt == 2u) {{
      sm[rb + 128u] = d.x; sm[rb + 136u] = d.y; sm[rb + 144u] = d.z; sm[rb + 152u] = d.w;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < cnt) {{
    const threadgroup float4* rp4 = (const threadgroup float4*)(sm + sg * 128u) + lane;
    float4 v = rp4[0];
    for (uint k = 1u; k < {nks}u; k++) {{
      v += rp4[k * 64u];
    }}
    v = float4(stq_out(v.x), stq_out(v.y), stq_out(v.z), stq_out(v.w));
    const uint base = blk * 128u;
    const uint slot = (sg == 0u) ? slot0 : slot1;
    const uint tok = slot / STQ_TOPK;
    const uint k_slot = slot % STQ_TOPK;
    const device half4* sv4 = (const device half4*)(svh_dn + em.svh_off + base);
    const float4 yv = stq_h128_simd(v, lane) * float4(sv4[lane]);
    ((device float4*)(pd + (tok * (STQ_TOPK + 1u) + k_slot) * STQ_D + base))[lane] = yv;
  }}
}}"#
        )
        .unwrap();
    }
    s
}
