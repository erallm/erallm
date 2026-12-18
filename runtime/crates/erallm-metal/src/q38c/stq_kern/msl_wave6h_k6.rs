//! Wave 6J-2 fused dense K6 decode kernels (`M = 1..6`, 0-ULP identical across `M = 1..6` and to baseline):
//! - `k_stq_k6_qkvz_w6h_m{1..6}`: GDN `qkv + z (+ optional fused a8_g128 in_proj_{a,b} scheduled first)`;
//!   `M = 1..3` uses 8-SG (`256` thr) dual-accumulator `exact4`, `M = 4..6` uses 16-SG (`512` thr) `nks = 4`;
//!   `M = 1..2` builds full `xp[M * STQ_D]` in 1 pass (cutting barriers from 5 down to 2 at `M = 1`).
//! - `k_stq_k6_qkvix_w6h_m{1..6}`: Attn `q + k + v (+ STQ ix_qk)` at 16-SG (`512` thr) across all `M = 1..6`
//!   (fills cores on 34-TG 35B attention), with 1-pass `xp` for `M = 1..2`.
//! - `k_stq_k6_shgu_sk_w6h_m{1..6}`: Split-K `sh.gate + sh.up -> s.stq_k6p` with optional parallel `rtr_topk`
//!   on TGs `0..M-1` (`cfg.w != 0`, eliminating 40 serial `k_rtr_topk_w6h` dispatches/tok at 0-ULP).
//! - `k_stq_k6_shdn_sk4_w6h_m{1..6}` + `w6h_shdn_sk2_m1_body`: `(D_H128, 2)` x `256` thr 4-way K-split shared
//!   down (`ks = (sg >> 2) * 2 + k2`, 8-SG prologue, zero post-K barrier), also fused into `k_stq_edn_rag_w6h_m1`.
//! - `k_stq_k6_red_hc_write_w6h`: 4-SG (`128` thr) fused Split-K reduction + `H128 * svh` + `float4` HC write.
use super::*;

#[path = "msl_wave6h_k6_shdn.rs"]
mod shdn;

#[path = "msl_wave6h_k6_mma.rs"]
mod mma;
pub(crate) use mma::emit_k6_mma;
pub use mma::{k6_mma_cfg, k6_mma_name, k6_mma_threads, K6Kind, K6MmaCfg};

/// Threads per TG of `k_stq_k6_qkvz_w6h_m{m}` (`256` for `M = 1..3`, `512` for `M = 4..6`).
pub fn k6_qkvz_threads(m: usize) -> u64 {
    if m <= 3 {
        256
    } else {
        512
    }
}

/// Threads per TG of `k_stq_k6_qkvix_w6h_m{m}` (`512` for all `M = 1..6` to saturate 34-TG 35B attn).
pub fn k6_qkvix_threads(_m: usize) -> u64 {
    512
}

pub(super) fn emit(s: &mut String, probit_on: bool) {
    for m in 1..=6usize {
        emit_fused_single(s, "qkvz", m, 2, false, true);
        emit_fused_single(s, "qkvix", m, 4, true, false);
        emit_shgu_sk(s, m, probit_on);
    }
    mma::emit(s, probit_on);
    shdn::emit(s);
}

fn emit_xp_build(s: &mut String, m_cap: usize, nsg: usize, xp_stride_expr: &str) {
    writeln!(s, "    for (uint bi = sg; bi < bn; bi += {nsg}u) {{").unwrap();
    writeln!(s, "      const uint base = (b0 + bi) * 128u;").unwrap();
    writeln!(
        s,
        "      const float4 sv = float4(float(suh[base + lane]), float(suh[base + lane + 32u]), float(suh[base + lane + 64u]), float(suh[base + lane + 96u]));"
    )
    .unwrap();
    if m_cap == 1 {
        writeln!(
            s,
            "      const float4 xv = float4(x[base + lane], x[base + lane + 32u], x[base + lane + 64u], x[base + lane + 96u]);"
        )
        .unwrap();
        writeln!(s, "      const float4 r = stq_h128_simd(xv * sv, lane);").unwrap();
        writeln!(s, "      const uint ob = bi * 128u;").unwrap();
        writeln!(
            s,
            "      xp[ob + lane] = half(r.x); xp[ob + lane + 32u] = half(r.y);"
        )
        .unwrap();
        writeln!(
            s,
            "      xp[ob + lane + 64u] = half(r.z); xp[ob + lane + 96u] = half(r.w);"
        )
        .unwrap();
    } else {
        writeln!(s, "      #pragma clang loop unroll(disable)").unwrap();
        writeln!(s, "      for (uint t = 0u; t < {m_cap}u; t++) {{").unwrap();
        writeln!(s, "        const uint tc = min(t, m_live - 1u);").unwrap();
        writeln!(s, "        const ulong xr = ulong(tc) * STQ_D + base;").unwrap();
        writeln!(
            s,
            "        const float4 xv = float4(x[xr + lane], x[xr + lane + 32u], x[xr + lane + 64u], x[xr + lane + 96u]);"
        )
        .unwrap();
        writeln!(s, "        const float4 r = stq_h128_simd(xv * sv, lane);").unwrap();
        writeln!(
            s,
            "        const uint ob = t * ({xp_stride_expr}) + bi * 128u;"
        )
        .unwrap();
        writeln!(
            s,
            "        xp[ob + lane] = half(r.x); xp[ob + lane + 32u] = half(r.y);"
        )
        .unwrap();
        writeln!(
            s,
            "        xp[ob + lane + 64u] = half(r.z); xp[ob + lane + 96u] = half(r.w);"
        )
        .unwrap();
        writeln!(s, "      }}").unwrap();
    }
    writeln!(s, "    }}").unwrap();
}

fn emit_k6_decode_acc(
    s: &mut String,
    m_cap: usize,
    wp_expr: &str,
    kb_expr: &str,
    xp_expr: &str,
    xp_stride_expr: &str,
    suf: &str,
) {
    for j in 0..2usize {
        writeln!(s, "        {{").unwrap();
        writeln!(
            s,
            "          const device uint* ww = ({wp_expr}) + {}u;",
            j * 48
        )
        .unwrap();
        writeln!(
            s,
            "          const uint a = ww[last], b = ww[prev], c = ww[wc];"
        )
        .unwrap();
        writeln!(
            s,
            "          const uint2 bits = uint2((a >> sa) | ((b << 16u) << sb), (b >> sa) | ((c << 16u) << sb));"
        )
        .unwrap();
        for (p, (is_hi, xoff)) in [
            (0usize, (false, 0u32)),
            (1, (false, 8)),
            (2, (true, 0)),
            (3, (true, 8)),
        ] {
            let acc = if is_hi { "hi" } else { "lo" };
            writeln!(
                s,
                "          {{ const half2 pv = stq_unscaled_n<96u>(uint2(stq_word_at<stq_lane_sh(96u, {}u)>(bits), stq_word_at<stq_lane_sh(96u, {}u)>(bits)));",
                2 * p,
                2 * p + 1
            )
            .unwrap();
            for t in 0..m_cap {
                writeln!(
                    s,
                    "            {{ const half2 xv = *(const threadgroup half2*)(({xp_expr}) + {t}u * ({xp_stride_expr}) + ({kb_expr}) + {xoff}u); {acc}{t}_{j}{suf} = fma(float(pv.y), float(xv.y), fma(float(pv.x), float(xv.x), {acc}{t}_{j}{suf})); }}",
                )
                .unwrap();
            }
            writeln!(s, "          }}").unwrap();
        }
        writeln!(s, "        }}").unwrap();
    }
}

#[allow(clippy::too_many_arguments)]
pub(self) fn emit_k6_tk_loop(
    s: &mut String,
    m_cap: usize,
    nks: usize,
    exact4_dual: bool,
    xp_expr: &str,
    xp_stride_expr: &str,
    b0_expr: &str,
    bn_expr: &str,
    ks_expr: &str,
) {
    writeln!(s, "    {{").unwrap();
    writeln!(
        s,
        "      const uint last = (48u * (uint(lane) + 1u) - 1u) >> 5u;"
    )
    .unwrap();
    writeln!(
        s,
        "      const uint prev = (last == 0u) ? 47u : (last - 1u);"
    )
    .unwrap();
    writeln!(s, "      const bool odd = (lane & 1u) != 0u;").unwrap();
    writeln!(
        s,
        "      const uint wc = odd ? prev : ((prev == 0u) ? 47u : (prev - 1u));"
    )
    .unwrap();
    writeln!(
        s,
        "      const uint sa = odd ? 0u : 16u, sb = 16u - sa, fn = (uint(lane) & 3u) * 2u;"
    )
    .unwrap();
    writeln!(
        s,
        "      const uint tks = ot * 48u, tk_end = ({bn_expr}) * 8u;"
    )
    .unwrap();
    writeln!(
        s,
        "      const device uint* wp = w + blk * 384u + tb * 96u + (({b0_expr}) * 8u + ({ks_expr})) * tks;"
    )
    .unwrap();
    let step = if exact4_dual { 4usize } else { nks };
    writeln!(
        s,
        "      for (uint tk = {ks_expr}; tk < tk_end; tk += {step}u) {{"
    )
    .unwrap();
    if exact4_dual {
        writeln!(s, "        const uint kba = tk * 16u + fn;").unwrap();
        emit_k6_decode_acc(s, m_cap, "wp", "kba", xp_expr, xp_stride_expr, "a");
        writeln!(s, "        const uint kbb = (tk + 2u) * 16u + fn;").unwrap();
        emit_k6_decode_acc(
            s,
            m_cap,
            "wp + 2u * tks",
            "kbb",
            xp_expr,
            xp_stride_expr,
            "b",
        );
    } else {
        writeln!(s, "        const uint kb = tk * 16u + fn;").unwrap();
        emit_k6_decode_acc(s, m_cap, "wp", "kb", xp_expr, xp_stride_expr, "");
    }
    writeln!(s, "        wp += {step}u * tks;").unwrap();
    writeln!(s, "      }}").unwrap();
    writeln!(s, "    }}").unwrap();
}

fn emit_fused_single(
    s: &mut String,
    tag: &str,
    m_cap: usize,
    max_mats: usize,
    has_ix: bool,
    has_ab: bool,
) {
    let exact4_dual = !has_ix && m_cap <= 3;
    let nsg = if exact4_dual { 8usize } else { 16usize };
    let one_pass = m_cap <= 2;
    let separate_red = one_pass && m_cap == 1;
    writeln!(s, "kernel void k_stq_k6_{tag}_w6h_m{m_cap}(").unwrap();
    let mut bi = 0usize;
    for j in 0..max_mats {
        writeln!(
            s,
            "    device const uint* w{j} [[buffer({b0})]], device const half* u{j} [[buffer({b1})]], device const half* v{j} [[buffer({b2})]],",
            b0 = bi,
            b1 = bi + 1,
            b2 = bi + 2,
        )
        .unwrap();
        bi += 3;
    }
    writeln!(s, "    device const float* x [[buffer({bi})]],").unwrap();
    bi += 1;
    writeln!(s, "    device float* y [[buffer({bi})]],").unwrap();
    bi += 1;
    if has_ix {
        writeln!(s, "    device float* ix [[buffer({bi})]],").unwrap();
        bi += 1;
    }
    writeln!(s, "    device const uint* ctl [[buffer({bi})]],").unwrap();
    bi += 1;
    if has_ab {
        writeln!(s, "    device const uchar* ab_q [[buffer({bi})]],").unwrap();
        bi += 1;
        writeln!(s, "    device const uint* ab_sb [[buffer({bi})]],").unwrap();
        bi += 1;
    }
    writeln!(s, "    constant uint4* desc [[buffer({bi})]],").unwrap();
    bi += 1;
    writeln!(s, "    constant uint4& cfg [[buffer({bi})]],").unwrap();
    writeln!(
        s,
        r#"    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint m_live = w6h_live({m_cap}u, cfg.x, ctl);
  const uint n_mats = cfg.y;
  if (m_live == 0u) return;"#
    )
    .unwrap();
    if has_ab {
        writeln!(
            s,
            r#"  const uint ab_n = cfg.z;
  const uint ab_tgs = (ab_n + {nsg}u - 1u) / {nsg}u;
  if (tg < ab_tgs) {{
    const uint ab_col_off = cfg.w;
    const uint r = tg * {nsg}u + sg;
    if (r >= ab_n) return;
    const uint ng = STQ_D >> 7u;
    const device uint* qr = (const device uint*)(ab_q + ulong(r) * ulong(STQ_D));
    const device uint* sbr = ab_sb + ulong(r) * ulong(ng);
    float acc[{m_cap}] = {{}};
    for (uint g = 0u; g < ng; ++g) {{
      const uint wv = qr[g * 32u + lane];
      const uint sbv = sbr[g];
      const float sc = as_type<float>(sbv << 16u);
      const float bi_f = as_type<float>(sbv & 0xFFFF0000u);
      const float4 qv = float4(as_type<uchar4>(wv));
      #pragma clang loop unroll(full)
      for (uint t = 0u; t < {m_cap}u; ++t) {{
        const uint tc = min(t, m_live - 1u);
        const float4 xv = ((const device float4*)(x + ulong(tc) * STQ_D + g * 128u))[lane];
        acc[t] = fma(sc, dot(qv, xv), fma(bi_f, (xv.x + xv.y) + (xv.z + xv.w), acc[t]));
      }}
    }}
    const ulong ab_stride = ulong(desc[0].z);
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < {m_cap}u; ++t) {{
      const float v = simd_sum(acc[t]);
      if (lane == 0u && t < m_live) y[ulong(t) * ab_stride + ulong(ab_col_off) + r] = v;
    }}
    return;
  }}
  uint blk = tg - ab_tgs, mat = 0u;"#
        )
        .unwrap();
    } else {
        writeln!(s, "  uint blk = tg, mat = 0u;").unwrap();
    }
    writeln!(
        s,
        "  while (mat < n_mats && blk >= desc[mat].x) {{ blk -= desc[mat].x; ++mat; }}\n  if (mat >= n_mats) return;"
    )
    .unwrap();
    writeln!(
        s,
        "  const uint4 d = desc[mat];\n  const uint ot = d.x * 8u;\n  const uint col0 = blk * 128u;"
    )
    .unwrap();
    if max_mats == 2 {
        s.push_str(
            r#"  const device uint* w = (mat == 0u) ? w0 : w1;
  const device half* suh = (mat == 0u) ? u0 : u1;
  const device half* svh = (mat == 0u) ? v0 : v1;
"#,
        );
    } else {
        s.push_str(
            r#"  const device uint* w = (mat == 0u) ? w0 : (mat == 1u) ? w1 : (mat == 2u) ? w2 : w3;
  const device half* suh = (mat == 0u) ? u0 : (mat == 1u) ? u1 : (mat == 2u) ? u2 : u3;
  const device half* svh = (mat == 0u) ? v0 : (mat == 1u) ? v1 : (mat == 2u) ? v2 : v3;
"#,
        );
    }
    let dst_expr = if has_ix {
        "((d.y >> 16u) != 0u ? ix : y)"
    } else {
        "y"
    };
    writeln!(s, "  const uint tb = sg & 3u;\n  const uint ks = sg >> 2u;").unwrap();
    if separate_red {
        writeln!(
            s,
            "  threadgroup float xp_f32[STQ_D / 2u];\n  threadgroup half* xp = (threadgroup half*)xp_f32;\n  threadgroup float red[512];"
        )
        .unwrap();
    } else if one_pass {
        writeln!(
            s,
            "  constexpr uint SMEM_F32 = (({m_cap}u * STQ_D) / 2u > 512u) ? (({m_cap}u * STQ_D) / 2u) : 512u;\n  threadgroup float smem[SMEM_F32];\n  threadgroup half* xp = (threadgroup half*)smem;\n  threadgroup float* red = smem;"
        )
        .unwrap();
    } else {
        let smem_f32 = (m_cap * 512).max(512);
        writeln!(
            s,
            "  threadgroup float smem[{smem_f32}];\n  threadgroup half* xp = (threadgroup half*)smem;\n  threadgroup float* red = smem;"
        )
        .unwrap();
    }
    writeln!(s, "  device float* dst_base = {dst_expr};").unwrap();
    for t in 0..m_cap {
        for j in 0..2usize {
            if exact4_dual {
                writeln!(
                    s,
                    "  float lo{t}_{j}a = 0.0f, hi{t}_{j}a = 0.0f, lo{t}_{j}b = 0.0f, hi{t}_{j}b = 0.0f;"
                )
                .unwrap();
            } else {
                writeln!(s, "  float lo{t}_{j} = 0.0f, hi{t}_{j} = 0.0f;").unwrap();
            }
        }
    }
    if one_pass {
        writeln!(s, "  {{").unwrap();
        writeln!(s, "    const uint b0 = 0u, bn = STQ_D_H128;").unwrap();
        emit_xp_build(s, m_cap, nsg, "STQ_D");
        writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        emit_k6_tk_loop(
            s,
            m_cap,
            4,
            exact4_dual,
            "xp",
            "STQ_D",
            "0u",
            "STQ_D_H128",
            "ks",
        );
        if !separate_red {
            writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        }
        writeln!(s, "  }}").unwrap();
    } else {
        writeln!(s, "  for (uint b0 = 0u; b0 < STQ_D_H128; b0 += 8u) {{").unwrap();
        writeln!(s, "    const uint bn = min(8u, STQ_D_H128 - b0);").unwrap();
        emit_xp_build(s, m_cap, nsg, "1024u");
        writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        emit_k6_tk_loop(s, m_cap, 4, exact4_dual, "xp", "1024u", "b0", "bn", "ks");
        writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        writeln!(s, "  }}").unwrap();
    }
    let sufs: &[&str] = if exact4_dual { &["a", "b"] } else { &[""] };
    for t in 0..m_cap {
        for j in 0..2usize {
            for &sf in sufs {
                for v in ["lo", "hi"] {
                    writeln!(
                        s,
                        "  {v}{t}_{j}{sf} += simd_shuffle_xor({v}{t}_{j}{sf}, 1u); {v}{t}_{j}{sf} += simd_shuffle_xor({v}{t}_{j}{sf}, 2u);"
                    )
                    .unwrap();
                }
            }
        }
    }
    if exact4_dual {
        writeln!(
            s,
            "  const uint rba = ks * 128u + tb * 32u + (uint(lane) >> 2u);\n  const uint rbb = (ks + 2u) * 128u + tb * 32u + (uint(lane) >> 2u);"
        )
        .unwrap();
    } else {
        writeln!(
            s,
            "  const uint rb = ks * 128u + tb * 32u + (uint(lane) >> 2u);"
        )
        .unwrap();
    }
    for t in 0..m_cap {
        writeln!(s, "  if ({t}u < m_live) {{").unwrap();
        for j in 0..2usize {
            if exact4_dual {
                writeln!(
                    s,
                    "    if ((lane & 3u) == {j}u) {{ red[rba + {o0}u] = lo{t}_{j}a; red[rba + {o1}u] = hi{t}_{j}a; red[rbb + {o0}u] = lo{t}_{j}b; red[rbb + {o1}u] = hi{t}_{j}b; }}",
                    o0 = j * 16,
                    o1 = j * 16 + 8
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    "    if ((lane & 3u) == {j}u) {{ red[rb + {o0}u] = lo{t}_{j}; red[rb + {o1}u] = hi{t}_{j}; }}",
                    o0 = j * 16,
                    o1 = j * 16 + 8
                )
                .unwrap();
            }
        }
        writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        writeln!(s, "    if (sg == 0u) {{").unwrap();
        writeln!(
            s,
            "      float4 v = float4(red[lane], red[lane + 32u], red[lane + 64u], red[lane + 96u]);"
        )
        .unwrap();
        writeln!(s, "      for (uint k = 1u; k < 4u; k++) {{").unwrap();
        writeln!(s, "        const uint r = k * 128u + lane;").unwrap();
        writeln!(
            s,
            "        v += float4(red[r], red[r + 32u], red[r + 64u], red[r + 96u]);"
        )
        .unwrap();
        writeln!(s, "      }}").unwrap();
        writeln!(
            s,
            "      const float4 h = stq_h128_simd(v * 4096.0f, lane);"
        )
        .unwrap();
        writeln!(
            s,
            "      const ulong ob = ulong({t}u) * ulong(d.z) + ulong(d.w) + ulong(col0) + ulong(lane);"
        )
        .unwrap();
        writeln!(s, "      dst_base[ob] = h.x * float(svh[col0 + lane]);").unwrap();
        writeln!(
            s,
            "      dst_base[ob + 32ul] = h.y * float(svh[col0 + lane + 32u]);"
        )
        .unwrap();
        writeln!(
            s,
            "      dst_base[ob + 64ul] = h.z * float(svh[col0 + lane + 64u]);"
        )
        .unwrap();
        writeln!(
            s,
            "      dst_base[ob + 96ul] = h.w * float(svh[col0 + lane + 96u]);"
        )
        .unwrap();
        writeln!(s, "    }}").unwrap();
        if t + 1 < m_cap {
            writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        }
        writeln!(s, "  }}").unwrap();
    }
    writeln!(s, "}}\n").unwrap();
}

fn emit_shgu_sk(s: &mut String, m_cap: usize, probit_on: bool) {
    let smem_f32 = (m_cap * 512).max(256);
    let pstats_arg = if probit_on {
        "\n    device atomic_uint* pstats [[buffer(12)]],"
    } else {
        ""
    };
    let pstats_pass = if probit_on { "pstats, " } else { "" };
    writeln!(
        s,
        r#"kernel void k_stq_k6_shgu_sk_w6h_m{m_cap}(
    device const uint* w0 [[buffer(0)]], device const half* u0 [[buffer(1)]],
    device const uint* w1 [[buffer(2)]], device const half* u1 [[buffer(3)]],
    device const float* x [[buffer(4)]], device float* part [[buffer(5)]],
    device const uint* ctl [[buffer(6)]],
    device const float* rs [[buffer(7)]],
    device uint* eid [[buffer(8)]],
    device float* ew [[buffer(9)]],
    constant uint4& cfg [[buffer(10)]],
    constant uint4& cfg_rtr [[buffer(11)]],{pstats_arg}
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  threadgroup float smem[{smem_f32}];
  const uint topk_tgs = (cfg.w != 0u) ? {m_cap}u : 0u;
  if (tg < topk_tgs) {{
    w6h_rtr_topk_body(rs, eid, ew, ctl, cfg_rtr, {pstats_pass}smem, tg, sg * 32u + lane_u, sg, lane_u);
    return;
  }}
  const uint S = cfg.x, nblk = cfg.z;
  const uint m_live = w6h_live({m_cap}u, cfg.y, ctl);
  const uint sh_tg = tg - topk_tgs;
  const uint n2 = 2u * nblk;
  if (m_live == 0u || S == 0u || nblk == 0u || sh_tg >= n2 * S) return;
  const uint s_id = sh_tg / n2, col_tg = sh_tg % n2;
  const uint pass = (col_tg < nblk) ? 0u : 1u;
  const uint blk = (pass == 0u) ? col_tg : (col_tg - nblk);
  const uint ot = nblk * 8u;
  const device uint* w = (pass == 0u) ? w0 : w1;
  const device half* suh = (pass == 0u) ? u0 : u1;
  const uint b_start = (STQ_D_H128 * s_id) / S;
  const uint b_end = (STQ_D_H128 * (s_id + 1u)) / S;
  const uint tb = sg & 3u;
  const uint ks = sg >> 2u;
  threadgroup half* xp = (threadgroup half*)smem;"#
    )
    .unwrap();
    for t in 0..m_cap {
        for j in 0..2usize {
            writeln!(s, "  float lo{t}_{j} = 0.0f, hi{t}_{j} = 0.0f;").unwrap();
        }
    }
    writeln!(s, "  for (uint b0 = b_start; b0 < b_end; b0 += 8u) {{").unwrap();
    writeln!(s, "    const uint bn = min(8u, b_end - b0);").unwrap();
    emit_xp_build(s, m_cap, 8, "1024u");
    writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
    emit_k6_tk_loop(s, m_cap, 2, false, "xp", "1024u", "b0", "bn", "ks");
    writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
    writeln!(s, "  }}").unwrap();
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
    writeln!(s, "  threadgroup float* red = smem;").unwrap();
    writeln!(
        s,
        "  const uint rb = ks * 128u + tb * 32u + (uint(lane) >> 2u);"
    )
    .unwrap();
    writeln!(s, "  const uint col0 = blk * 128u;").unwrap();
    for t in 0..m_cap {
        writeln!(s, "  if ({t}u < m_live) {{").unwrap();
        for j in 0..2usize {
            writeln!(
                s,
                "    if ((lane & 3u) == {j}u) {{ red[rb + {}u] = lo{t}_{j}; red[rb + {}u] = hi{t}_{j}; }}",
                j * 16,
                j * 16 + 8
            )
            .unwrap();
        }
        writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        writeln!(s, "    if (sg == 0u) {{").unwrap();
        writeln!(
            s,
            "      const float4 v = float4(red[lane], red[lane + 32u], red[lane + 64u], red[lane + 96u]) + float4(red[128u + lane], red[160u + lane], red[192u + lane], red[224u + lane]);"
        )
        .unwrap();
        writeln!(
            s,
            "      const ulong ob = ulong((pass * {m_cap}u + {t}u) * S + s_id) * STQ_SH_I + ulong(col0) + ulong(lane);"
        )
        .unwrap();
        writeln!(
            s,
            "      part[ob] = v.x; part[ob + 32ul] = v.y; part[ob + 64ul] = v.z; part[ob + 96ul] = v.w;"
        )
        .unwrap();
        writeln!(s, "    }}").unwrap();
        if t + 1 < m_cap {
            writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        }
        writeln!(s, "  }}").unwrap();
    }
    writeln!(s, "}}\n").unwrap();
}
