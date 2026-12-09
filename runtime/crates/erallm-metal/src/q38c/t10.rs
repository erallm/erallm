//! Track 10 (big/research_r5_hc_fusion, Part B4, imported read-only): k_egu + k_exp_act fused for M = 1 -- each simdgroup
//! computes an expert row's gate and up dots together (shared x loads) and writes act = silu(gate) * up directly; the first
//! 3 threadgroups also produce the shared-expert sact. Drops the k_exp_act dispatch and the 51 KB gu round trip.
//! Weights: q38c's mat_gu layout [E][gate 640 | up 640 rows][1280 B] (A4, nibble_perm order), sb [E][1280][40].
pub fn msl() -> String {
    r#"
// B4 Fused: each simdgroup computes (gate[r], up[r]) together sharing x loads -> writes act[e*640+r] directly!
// Plus TG 0 computes sact[0..639] from sgu! Eliminates k_exp_act AND 51.2 KB gu buffer!
kernel void k_egu_act_fused(device const uchar* qs [[buffer(0)]], device const uint* sb [[buffer(1)]],
    device const float* x [[buffer(2)]], device const uint* eid [[buffer(3)]],
    device const float* sgu [[buffer(4)]], device float* act [[buffer(5)]], device float* sact [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint nsgt [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  // Handle shared expert activation (640 elements) across first 3 TGs (0.05 us!)
  if (tg < 3u) {
    uint j = tg * 256u + tid;
    if (j < 640u) { float g = sgu[j]; sact[j] = (g / (1.0f + exp(-g))) * sgu[640u + j]; }
  }
  // Cache u=0 and u=1 of x in registers (64 floats/lane = AUTO_XRES)
  const uint sgid = tg * nsgt + sg, nsg = ntg * nsgt;
  for (uint v = sgid; v < 6400u; v += nsg) {
    uint e = v / 640u, lr = v - e * 640u; ulong ex = (ulong)eid[e];
    device const uchar* qg = qs + ex * (1280ul * 1280ul) + (ulong)lr * 1280ul;
    device const uchar* qu = qg + 640ul * 1280ul;
    device const uint* sbg = sb + ex * (1280ul * 40ul) + (ulong)lr * 40ul;
    device const uint* sbu = sbg + 640ul * 40ul;
    float ag = 0.0f, au = 0.0f;
    for (uint u = 0u; u < 3u; u++) {
      uint c = min(32u * u + lane, 79u); bool ok = (32u * u + lane) < 80u;
      device const float4* xp = (device const float4*)(x + 32u * c);
      float4 X0 = xp[0], X1 = xp[1], X2 = xp[2], X3 = xp[3], X4 = xp[4], X5 = xp[5], X6 = xp[6], X7 = xp[7];
      float4 st = ((X0 + X1) + (X2 + X3)) + ((X4 + X5) + (X6 + X7)); float XT = (st.x + st.y) + (st.z + st.w);
      {
        uint4 w = ((device const uint4*)(qg + 16u * c))[0]; uint sbv = sbg[c / 2u];
        float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
        float4 Q0 = float4(as_type<uchar4>(w.x & 0x0f0f0f0fu)), Q1 = float4(as_type<uchar4>((w.x >> 4) & 0x0f0f0f0fu));
        float4 Q2 = float4(as_type<uchar4>(w.y & 0x0f0f0f0fu)), Q3 = float4(as_type<uchar4>((w.y >> 4) & 0x0f0f0f0fu));
        float4 Q4 = float4(as_type<uchar4>(w.z & 0x0f0f0f0fu)), Q5 = float4(as_type<uchar4>((w.z >> 4) & 0x0f0f0f0fu));
        float4 Q6 = float4(as_type<uchar4>(w.w & 0x0f0f0f0fu)), Q7 = float4(as_type<uchar4>((w.w >> 4) & 0x0f0f0f0fu));
        float4 p = fma(Q7, X7, fma(Q6, X6, fma(Q5, X5, fma(Q4, X4, fma(Q3, X3, fma(Q2, X2, fma(Q1, X1, fma(Q0, X0, float4(0.0f)))))))));
        ag = ok ? fma(sc, (p.x + p.y) + (p.z + p.w), fma(bi, XT, ag)) : ag;
      }
      {
        uint4 w = ((device const uint4*)(qu + 16u * c))[0]; uint sbv = sbu[c / 2u];
        float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
        float4 Q0 = float4(as_type<uchar4>(w.x & 0x0f0f0f0fu)), Q1 = float4(as_type<uchar4>((w.x >> 4) & 0x0f0f0f0fu));
        float4 Q2 = float4(as_type<uchar4>(w.y & 0x0f0f0f0fu)), Q3 = float4(as_type<uchar4>((w.y >> 4) & 0x0f0f0f0fu));
        float4 Q4 = float4(as_type<uchar4>(w.z & 0x0f0f0f0fu)), Q5 = float4(as_type<uchar4>((w.z >> 4) & 0x0f0f0f0fu));
        float4 Q6 = float4(as_type<uchar4>(w.w & 0x0f0f0f0fu)), Q7 = float4(as_type<uchar4>((w.w >> 4) & 0x0f0f0f0fu));
        float4 p = fma(Q7, X7, fma(Q6, X6, fma(Q5, X5, fma(Q4, X4, fma(Q3, X3, fma(Q2, X2, fma(Q1, X1, fma(Q0, X0, float4(0.0f)))))))));
        au = ok ? fma(sc, (p.x + p.y) + (p.z + p.w), fma(bi, XT, au)) : au;
      }
    }
    float gv = simd_sum(ag), uv = simd_sum(au);
    if (lane == 0u) act[v] = (gv / (1.0f + exp(-gv))) * uv;
  }
}
"#.to_string()
}

/// Track 10 Part B2: the 288-row A8 router + top-k in one dispatch (36 TGs x 256, one simdgroup per row); the last TG to
/// finish (device atomic counter ctr, self-resetting) runs the same softmax / top-k as k_topk (topk_sel from hcmoe.rs)
pub fn rtr_topk_msl() -> String {
    r#"
inline void a8_k2560_row(device const uchar* qs, device const uint* sb, device const float* x,
    uint r, uint lane, thread float& out) {
  device const uchar* qb = qs + (ulong)r * 2560ul; device const uint* sbb = sb + (ulong)r * 40ul;
  float a = 0.0f;
  for (uint u = 0u; u < 5u; u++) {
    uint c = 32u * u + lane;
    uint4 w = ((device const uint4*)(qb + 16u * c))[0]; uint sbv = sbb[c / 4u];
    float4 X0 = ((device const float4*)(x + 16u * c))[0], X1 = ((device const float4*)(x + 16u * c))[1];
    float4 X2 = ((device const float4*)(x + 16u * c))[2], X3 = ((device const float4*)(x + 16u * c))[3];
    float4 st = (X0 + X1) + (X2 + X3); float XT = (st.x + st.y) + (st.z + st.w);
    float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
    float4 q0 = float4(as_type<uchar4>(w.x)), q1 = float4(as_type<uchar4>(w.y)), q2 = float4(as_type<uchar4>(w.z)), q3 = float4(as_type<uchar4>(w.w));
    float4 p = fma(q3, X3, fma(q2, X2, fma(q1, X1, fma(q0, X0, float4(0.0f)))));
    a = fma(sc, (p.x + p.y) + (p.z + p.w), fma(bi, XT, a));
  }
  out = simd_sum(a);
}

// B2 Fused: k_rtr_topk_36tg (36 TGs x 256 = 288 simdgroups -> 1 sg/row, wait-free last-TG epilogue!)
kernel void k_rtr_topk_36tg(device const uchar* qs [[buffer(0)]], device const uint* sb [[buffer(1)]],
    device const float* x [[buffer(2)]], device float* rs [[buffer(3)]],
    device uint* eid [[buffer(4)]], device float* ew [[buffer(5)]], device atomic_uint* ctr [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint r = tg * 8u + sg;
  if (r < NE) {
    float v; a8_k2560_row(qs, sb, x, r, lane, v);
    if (lane == 0u) rs[r] = v;
  }
  threadgroup uint is_last[1];
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    uint done = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed) + 1u;
    is_last[0] = (done == NE / 8u) ? 1u : 0u;
    if (is_last[0] != 0u) {
      atomic_store_explicit(ctr, 0u, memory_order_relaxed);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (is_last[0] == 0u) return;
  // Bit-identical 256-thread topk (same 16-slot reduction order as k_base_topk!)
  threadgroup float p[NE], rv[16], cv[8 * TOPK]; threadgroup uint ci[8 * TOPK], sel[TOPK];
  const uint t2 = tid + 256u;
  float v1 = (tid < NE) ? rs[tid] : -INFINITY, v2 = (t2 < NE) ? rs[t2] : -INFINITY;
  float m1 = simd_max(v1), m2 = simd_max(v2); if (lane == 0u) { rv[sg] = m1; rv[8u + sg] = m2; } threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = rv[0]; for (uint k = 1u; k < 16u; k++) m = max(m, rv[k]); threadgroup_barrier(mem_flags::mem_threadgroup);
  float e1 = (tid < NE) ? exp(v1 - m) : 0.0f, e2 = (t2 < NE) ? exp(v2 - m) : 0.0f;
  float z1 = simd_sum(e1), z2 = simd_sum(e2); if (lane == 0u) { rv[sg] = z1; rv[8u + sg] = z2; } threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f; for (uint k = 0u; k < 16u; k++) z += rv[k];
  if (tid < NE) p[tid] = e1 / z;
  if (t2 < NE) p[t2] = e2 / z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  topk_sel<8, 2>(p, cv, ci, sel, tid, lane, sg);
  if (tid == 0u) {
    float s = 0.0f; for (uint k = 0u; k < TOPK; k++) s += p[sel[k]];
    for (uint k = 0u; k < TOPK; k++) { eid[k] = sel[k]; ew[k] = p[sel[k]] / s; }
  }
}
"#.to_string()
}

/// Q38_RTR_SEQ=1: the M-token router with the M top-k epilogues one after another (k_rtr_topk_36tg_m{M} below);
/// default: rtr_topk_mp_msl (36 TGs x 256 M threads, the M epilogues side by side)
pub fn rtr_seq() -> bool {
    std::env::var("Q38_RTR_SEQ").is_ok()
}
// M > 4 (q38c bgen B = 8): 256 M threads would exceed 1024 -> the sequential-epilogue variant
pub fn rtr_m_threads(m: usize) -> u64 {
    if rtr_seq() || m > 4 {
        256
    } else {
        256 * m as u64
    }
}
pub fn rtr_m_msl(m: usize) -> String {
    if rtr_seq() || m > 4 {
        rtr_topk_m_msl(m)
    } else {
        rtr_topk_mp_msl(m)
    }
}

/// k_rtr_topk_36tg_m{M} with 256 M threads per TG: simdgroup sg does row tg * 8 + sg % 8 of token sg / 8 (the M = 1 dot),
/// the last TG runs the M softmax / top-k epilogues concurrently, token t on threads 256 t .. 256 t + 255 with its own
/// threadgroup scratch (same per-token thread mapping and arithmetic as k_rtr_topk_36tg: bit-identical)
pub fn rtr_topk_mp_msl(m: usize) -> String {
    format!(
        r#"kernel void k_rtr_topk_36tg_m{m}(device const uchar* qs [[buffer(0)]], device const uint* sb [[buffer(1)]],
    device const float* x [[buffer(2)]], device float* rs [[buffer(3)]],
    device uint* eid [[buffer(4)]], device float* ew [[buffer(5)]], device atomic_uint* ctr [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  const uint t = sg / 8u, sgl = sg % 8u, tl = tid % 256u;
  const uint r = tg * 8u + sgl;
  if (r < NE) {{
    float v; a8_k2560_row(qs, sb, x + t * 2560u, r, lane, v);
    if (lane == 0u) rs[t * RSH + r] = v;
  }}
  threadgroup uint is_last[1];
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0u) {{
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    uint done = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed) + 1u;
    is_last[0] = (done == NE / 8u) ? 1u : 0u;
    if (is_last[0] != 0u) {{
      atomic_store_explicit(ctr, 0u, memory_order_relaxed);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (is_last[0] == 0u) return;
  threadgroup float p[{m}u * NE], rv[{m}u * 16u], cv[{m}u * 8u * TOPK]; threadgroup uint ci[{m}u * 8u * TOPK], sel[{m}u * TOPK];
  threadgroup float* pT = p + t * NE; threadgroup float* rvT = rv + t * 16u; threadgroup float* cvT = cv + t * 8u * TOPK;
  threadgroup uint* ciT = ci + t * 8u * TOPK; threadgroup uint* selT = sel + t * TOPK;
  device const float* rsT = rs + t * RSH;
  const uint t2 = tl + 256u;
  float v1 = (tl < NE) ? rsT[tl] : -INFINITY, v2 = (t2 < NE) ? rsT[t2] : -INFINITY;
  float m1 = simd_max(v1), m2 = simd_max(v2); if (lane == 0u) {{ rvT[sgl] = m1; rvT[8u + sgl] = m2; }} threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = rvT[0]; for (uint k = 1u; k < 16u; k++) m = max(m, rvT[k]); threadgroup_barrier(mem_flags::mem_threadgroup);
  float e1 = (tl < NE) ? exp(v1 - m) : 0.0f, e2 = (t2 < NE) ? exp(v2 - m) : 0.0f;
  float z1 = simd_sum(e1), z2 = simd_sum(e2); if (lane == 0u) {{ rvT[sgl] = z1; rvT[8u + sgl] = z2; }} threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f; for (uint k = 0u; k < 16u; k++) z += rvT[k];
  if (tl < NE) pT[tl] = e1 / z;
  if (t2 < NE) pT[t2] = e2 / z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  topk_sel<8, 2>(pT, cvT, ciT, selT, tl, lane, sgl);
  if (tl == 0u) {{
    float s = 0.0f; for (uint k = 0u; k < TOPK; k++) s += pT[selT[k]];
    for (uint k = 0u; k < TOPK; k++) {{ eid[t * 10u + k] = selT[k]; ew[t * 10u + k] = pT[selT[k]] / s; }}
  }}
}}
"#
    )
}

/// k_rtr_topk_36tg for M tokens (MTP verify): each row simdgroup does the M dots back to back (the second read of the
/// row hits the cache), the last TG runs the M top-k epilogues; per token identical to the M = 1 kernel.
/// x at t * 2560, rs at t * 1568, eid / ew at t * 10
pub fn rtr_topk_m_msl(m: usize) -> String {
    let base = rtr_topk_msl();
    let body = &base[base.find("// B2 Fused").unwrap()..];
    let k0 = body.find("kernel void").unwrap();
    let mut k = body[k0..].replace("k_rtr_topk_36tg(", &format!("k_rtr_topk_36tg_m{m}("));
    k = k.replace("    float v; a8_k2560_row(qs, sb, x, r, lane, v);\n    if (lane == 0u) rs[r] = v;",
        &format!("    for (uint t = 0u; t < {m}u; t++) {{ float v; a8_k2560_row(qs, sb, x + t * 2560u, r, lane, v); if (lane == 0u) rs[t * RSH + r] = v; }}"));
    let e0 = k.find("  // Bit-identical 256-thread topk").unwrap();
    let decl_end = k[e0..].find("const uint t2").unwrap() + e0;
    let epi_start = decl_end;
    let epi_end = k.rfind("}\n").unwrap();
    let epi = k[epi_start..epi_end].to_string();
    let epi_t = epi
        .replace("rs[tid]", "rs[t * RSH + tid]")
        .replace("rs[t2]", "rs[t * RSH + t2]")
        .replace(
            "eid[k] = sel[k]; ew[k]",
            "eid[t * 10u + k] = sel[k]; ew[t * 10u + k]",
        );
    format!("{}  for (uint t = 0u; t < {m}u; t++) {{\n  {}\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  }}\n}}\n", &k[..epi_start], epi_t)
}
