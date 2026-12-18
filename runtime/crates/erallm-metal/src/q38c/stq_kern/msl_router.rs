use super::*;

pub(super) fn emit_rtr_bf16_topk(s: &mut String, cfg: &ModelCfg) {
    let d_f4 = cfg.h_f4();
    let rtr_tgs = cfg.rtr_tgs();
    let single_pass = cfg.ne <= 256;
    let pstats_m = if cfg.probit.is_some() {
        "\n    device atomic_uint* pstats [[buffer(8)]],"
    } else {
        ""
    };
    let pstats_m32 = if cfg.probit.is_some() {
        "\n    device atomic_uint* pstats [[buffer(7)]],"
    } else {
        ""
    };
    emit_topk_helpers(s, single_pass);
    s.push_str(crate::probit::helper_msl(cfg));
    let start = s.len();

    for w in 1..=6usize {
        writeln!(
            s,
            r#"// Fused BF16 router + softmax + top-K for M={w} (optionally masked by ctl[3] when use_ctl_w != 0).
// Grid: ({rtr_tgs}, 1, 1) x 256 threads (STQ_NUM_EXPERTS experts, 1 SG/row). Last TG runs exact softmax + top-K.
// cfg = (rsh_stride, use_ctl_w, 0, 0).
kernel void k_rtr_bf16_topk_m{w}(
    device const ushort4* W [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device float* rs [[buffer(2)]],
    device uint* eid [[buffer(3)]],
    device float* ew [[buffer(4)]],
    device atomic_uint* ctr [[buffer(5)]],
    device const uint* ctl [[buffer(6)]],
    constant uint4& cfg [[buffer(7)]],{pstats_m}
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  const uint rsh_stride = cfg.x;
  const uint m_act = (cfg.y != 0u && ctl[3] != 0u) ? min(ctl[3], {w}u) : {w}u;
  const uint r = tg * 8u + sg;
  if (r < STQ_NUM_EXPERTS) {{
    device const ushort4* wr = W + r * {d_f4}u;"#
        )
        .unwrap();
        let acc_decl: String = (0..w)
            .map(|t| format!("a{t} = 0.0f"))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(s, "    float {acc_decl};").unwrap();
        writeln!(
            s,
            "    for (uint i = lane; i < {d_f4}u; i += 32u) {{\n      const uint4 u = uint4(wr[i]) << 16u;\n      const float4 wv = float4(as_type<float>(u.x), as_type<float>(u.y), as_type<float>(u.z), as_type<float>(u.w));"
        )
        .unwrap();
        for t in 0..w {
            if t == 0 {
                writeln!(s, "      a0 = fma(wv.w, x[i].w, fma(wv.z, x[i].z, fma(wv.y, x[i].y, fma(wv.x, x[i].x, a0))));").unwrap();
            } else {
                writeln!(
                    s,
                    "      if (m_act > {t}u) {{ const float4 xv = x[{}u + i]; a{t} = fma(wv.w, xv.w, fma(wv.z, xv.z, fma(wv.y, xv.y, fma(wv.x, xv.x, a{t})))); }}",
                    t * d_f4
                )
                .unwrap();
            }
        }
        s.push_str("    }\n");
        for t in 0..w {
            if t == 0 {
                writeln!(
                    s,
                    "    {{ const float v = simd_sum(a0); if (lane == 0u) rs[r] = v; }}"
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    "    if (m_act > {t}u) {{ const float v = simd_sum(a{t}); if (lane == 0u) rs[{t}u * rsh_stride + r] = v; }}"
                )
                .unwrap();
            }
        }
        writeln!(
            s,
            r#"  }}
  threadgroup uint is_last_tg[1];
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0u) {{
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint done = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed) + 1u;
    const bool last = (done == {rtr_tgs}u);
    is_last_tg[0] = last ? 1u : 0u;
    if (last) {{
      atomic_store_explicit(ctr, 0u, memory_order_relaxed);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (is_last_tg[0] == 0u) return;"#
        )
        .unwrap();

        emit_rtr_softmax_topk_tail(s, single_pass);
    }

    // Batched prefill fused BF16 router + softmax + top-K for M <= 32 (4-token register sub-tiles for low register pressure).
    // Grid: (rtr_tgs, 1, 1) x 256 threads. cfg = (rsh_stride, m_act, 0, 0).
    writeln!(
        s,
        r#"// Batched prefill fused BF16 router + softmax + top-K for M in 1..=32.
// Grid: ({rtr_tgs}, 1, 1) x 256 threads (1 SG/row). Last TG runs exact softmax + top-K for all m_act tokens.
// cfg = (rsh_stride, m_act, 0, 0).
kernel void k_rtr_bf16_topk_m32(
    device const ushort4* W [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device float* rs [[buffer(2)]],
    device uint* eid [[buffer(3)]],
    device float* ew [[buffer(4)]],
    device atomic_uint* ctr [[buffer(5)]],
    constant uint4& cfg [[buffer(6)]],{pstats_m32}
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  const uint rsh_stride = cfg.x;
  const uint m_act = min(cfg.y, 32u);
  if (m_act == 0u) return;
  const uint r = tg * 8u + sg;
  if (r < STQ_NUM_EXPERTS) {{
    device const ushort4* wr = W + r * {d_f4}u;
    for (uint t0 = 0u; t0 < m_act; t0 += 4u) {{
      const uint tb = min(4u, m_act - t0);
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (uint i = lane; i < {d_f4}u; i += 32u) {{
        const uint4 u = uint4(wr[i]) << 16u;
        const float4 wv = float4(as_type<float>(u.x), as_type<float>(u.y), as_type<float>(u.z), as_type<float>(u.w));
        {{ const float4 xv = x[t0 * {d_f4}u + i]; a0 = fma(wv.w, xv.w, fma(wv.z, xv.z, fma(wv.y, xv.y, fma(wv.x, xv.x, a0)))); }}
        if (tb > 1u) {{ const float4 xv = x[(t0 + 1u) * {d_f4}u + i]; a1 = fma(wv.w, xv.w, fma(wv.z, xv.z, fma(wv.y, xv.y, fma(wv.x, xv.x, a1)))); }}
        if (tb > 2u) {{ const float4 xv = x[(t0 + 2u) * {d_f4}u + i]; a2 = fma(wv.w, xv.w, fma(wv.z, xv.z, fma(wv.y, xv.y, fma(wv.x, xv.x, a2)))); }}
        if (tb > 3u) {{ const float4 xv = x[(t0 + 3u) * {d_f4}u + i]; a3 = fma(wv.w, xv.w, fma(wv.z, xv.z, fma(wv.y, xv.y, fma(wv.x, xv.x, a3)))); }}
      }}
      {{ const float v = simd_sum(a0); if (lane == 0u) rs[t0 * rsh_stride + r] = v; }}
      if (tb > 1u) {{ const float v = simd_sum(a1); if (lane == 0u) rs[(t0 + 1u) * rsh_stride + r] = v; }}
      if (tb > 2u) {{ const float v = simd_sum(a2); if (lane == 0u) rs[(t0 + 2u) * rsh_stride + r] = v; }}
      if (tb > 3u) {{ const float v = simd_sum(a3); if (lane == 0u) rs[(t0 + 3u) * rsh_stride + r] = v; }}
    }}
  }}
  threadgroup uint is_last_tg[1];
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0u) {{
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint done = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed) + 1u;
    const bool last = (done == {rtr_tgs}u);
    is_last_tg[0] = last ? 1u : 0u;
    if (last) {{
      atomic_store_explicit(ctr, 0u, memory_order_relaxed);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (is_last_tg[0] == 0u) return;"#
    )
    .unwrap();
    emit_rtr_softmax_topk_tail(s, single_pass);
    // Hard top-K (probit off) re-emits the exact legacy block; probit routes every kernel through `stq_probit_write_rows`.
    let tail = s.split_off(start);
    s.push_str(&tail.replace("@RTR_WRITE6@\n", &crate::probit::rtr_write_block(cfg, 6)));
}

fn emit_rtr_softmax_topk_tail(s: &mut String, single_pass: bool) {
    if single_pass {
        s.push_str(
            r#"
  threadgroup float p[STQ_NUM_EXPERTS], rv[8], cv[8u * STQ_TOPK];
  threadgroup uint ci[8u * STQ_TOPK], sel[STQ_TOPK];
  for (uint t = 0u; t < m_act; t++) {
    device const float* g = rs + t * rsh_stride;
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
@RTR_WRITE6@
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

"#,
        );
    } else {
        s.push_str(
            r#"
  threadgroup float p[STQ_NUM_EXPERTS], rv[16], cv[8u * STQ_TOPK];
  threadgroup uint ci[8u * STQ_TOPK], sel[STQ_TOPK];
  for (uint t = 0u; t < m_act; t++) {
    device const float* g = rs + t * rsh_stride;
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
@RTR_WRITE6@
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

"#,
        );
    }
}

pub(super) fn emit_topk_helpers(s: &mut String, single_pass: bool) {
    s.push_str(
        r#"// Shared top-K selection helper matching hcmoe.rs::topk_sel (value desc, lowest index on ties).
__attribute__((always_inline)) static inline void stq_simd_best(thread float& bv, thread uint& bi) {
  for (ushort o = 16u; o > 0u; o >>= 1u) {
    const float ov = simd_shuffle_xor(bv, o);
    const uint oi = simd_shuffle_xor(bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
}

"#,
    );
    if single_pass {
        s.push_str(
            r#"static inline void stq_topk_256(
    threadgroup const float* p, threadgroup float* cv, threadgroup uint* ci, threadgroup uint* sel,
    uint tid, uint lane, uint sg) {
  float v0 = (tid < STQ_NUM_EXPERTS) ? p[tid] : -1.0f;
  uint i0 = tid;
  for (uint k = 0u; k < STQ_TOPK; k++) {
    float bv = v0; uint bi = i0;
    stq_simd_best(bv, bi);
    if (i0 == bi) v0 = -3.0f;
    if (lane == 0u) { cv[sg * STQ_TOPK + k] = bv; ci[sg * STQ_TOPK + k] = bi; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    constexpr uint NC = 8u * STQ_TOPK;
    float w0 = (lane < NC) ? cv[lane] : -4.0f;
    float w1 = (lane + 32u < NC) ? cv[lane + 32u] : -4.0f;
    float w2 = (lane + 64u < NC) ? cv[lane + 64u] : -4.0f;
    uint j0 = (lane < NC) ? ci[lane] : 0xFFFFFFFFu;
    uint j1 = (lane + 32u < NC) ? ci[lane + 32u] : 0xFFFFFFFFu;
    uint j2 = (lane + 64u < NC) ? ci[lane + 64u] : 0xFFFFFFFFu;
    for (uint k = 0u; k < STQ_TOPK; k++) {
      float bv = w0; uint bi = j0;
      if (w1 > bv || (w1 == bv && j1 < bi)) { bv = w1; bi = j1; }
      if (w2 > bv || (w2 == bv && j2 < bi)) { bv = w2; bi = j2; }
      stq_simd_best(bv, bi);
      if (j0 == bi) w0 = -5.0f;
      if (j1 == bi) w1 = -5.0f;
      if (j2 == bi) w2 = -5.0f;
      if (lane == 0u) sel[k] = bi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

"#,
        );
    } else {
        s.push_str(
            r#"static inline void stq_topk_512(
    threadgroup const float* p, threadgroup float* cv, threadgroup uint* ci, threadgroup uint* sel,
    uint tid, uint lane, uint sg) {
  const uint t2 = tid + 256u;
  float v0 = p[tid];
  float v1 = (t2 < STQ_NUM_EXPERTS) ? p[t2] : -1.0f;
  uint i0 = tid, i1 = t2;
  for (uint k = 0u; k < STQ_TOPK; k++) {
    float bv = v0; uint bi = i0;
    if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
    stq_simd_best(bv, bi);
    if (i0 == bi) v0 = -3.0f;
    if (i1 == bi) v1 = -3.0f;
    if (lane == 0u) { cv[sg * STQ_TOPK + k] = bv; ci[sg * STQ_TOPK + k] = bi; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    constexpr uint NC = 8u * STQ_TOPK; // 80 candidates -> 3 per lane
    float w0 = cv[lane], w1 = cv[lane + 32u], w2 = (lane + 64u < NC) ? cv[lane + 64u] : -4.0f;
    uint j0 = ci[lane], j1 = ci[lane + 32u], j2 = (lane + 64u < NC) ? ci[lane + 64u] : 0xFFFFFFFFu;
    for (uint k = 0u; k < STQ_TOPK; k++) {
      float bv = w0; uint bi = j0;
      if (w1 > bv || (w1 == bv && j1 < bi)) { bv = w1; bi = j1; }
      if (w2 > bv || (w2 == bv && j2 < bi)) { bv = w2; bi = j2; }
      stq_simd_best(bv, bi);
      if (j0 == bi) w0 = -5.0f;
      if (j1 == bi) w1 = -5.0f;
      if (j2 == bi) w2 = -5.0f;
      if (lane == 0u) sel[k] = bi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

"#,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probit::{ProbitCfg, ProbitMode, ProbitRequest, ProbitSigma};

    fn fnv1a64(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    #[test]
    fn msl_router_tail_is_byte_identical_across_widths_experts_and_probit() {
        let req = ProbitRequest {
            sigma: ProbitSigma::Ramp(1.0),
            tau: 1.5,
            mode: ProbitMode::Ref,
            taper_lo: None,
        };
        let cfg256_on = ModelCfg::qwen4_35b().with_probit(&req).unwrap();
        let mut cfg512_on = ModelCfg::qwen38_125b();
        cfg512_on.probit = Some(ProbitCfg {
            tau: 1.5,
            sigmas: vec![1.0; cfg512_on.nl],
            mode: ProbitMode::Ref,
            taper_lo: None,
        });
        // Probit-OFF hashes stay pinned byte-for-byte to unmodified `origin/main` (9b9ba98).
        let cases: [(&str, ModelCfg, &str, bool, Option<(usize, u32, u64)>); 4] = [
            (
                "ne256_off",
                ModelCfg::qwen4_35b(),
                "stq_topk_256(",
                false,
                Some((29_332, 0xe061_6ccc, 0x4043_d5cf_8a8f_bd62)),
            ),
            ("ne256_on", cfg256_on, "stq_topk_256(", true, None),
            (
                "ne512_off",
                ModelCfg::qwen38_125b(),
                "stq_topk_512(",
                false,
                Some((30_744, 0x26a8_119d, 0x11f2_2560_a6b7_f36d)),
            ),
            ("ne512_on", cfg512_on, "stq_topk_512(", true, None),
        ];
        for (name, cfg, topk_fn, probit_on, want) in cases {
            let mut src = String::new();
            emit_rtr_bf16_topk(&mut src, &cfg);
            if let Some(w) = want {
                let got = (
                    src.len(),
                    erallm_assets::ieee_crc32(src.as_bytes()),
                    fnv1a64(src.as_bytes()),
                );
                assert_eq!(
                    got, w,
                    "{name}: probit-OFF router MSL drifted from baseline"
                );
            } else {
                assert!(
                    src.contains("device atomic_uint* pstats [[buffer(8)]],"),
                    "{name}"
                );
                assert!(
                    src.contains("device atomic_uint* pstats [[buffer(7)]],"),
                    "{name}"
                );
                assert!(src.contains("STQ_PROBIT_CHEAP != 0u"), "{name}");
                assert!(src.contains("STQ_PROBIT_TAPER_ON != 0u"), "{name}");
            }
            assert!(
                !src.contains("@RTR_WRITE6@"),
                "{name}: unreplaced placeholder"
            );
            let marker = "if (is_last_tg[0] == 0u) return;\n";
            let tails: Vec<&str> = [1, 2, 3, 4, 5, 6, 32]
                .into_iter()
                .map(|w| {
                    let sig = format!("kernel void k_rtr_bf16_topk_m{w}(");
                    let rest = &src[src.find(&sig).unwrap()..];
                    let body = &rest[rest.find(marker).unwrap() + marker.len()..];
                    &body[..body.find("\n}\n\n").unwrap() + 4]
                })
                .collect();
            assert!(
                tails.windows(2).all(|w| w[0] == w[1]),
                "{name}: m1..=m6/m32 tail mismatch"
            );
            assert!(tails[0].contains(topk_fn), "{name}: missing {topk_fn}");
            let writer = if probit_on {
                "stq_probit_write_rows("
            } else {
                "p[sel[k]] / sm;"
            };
            assert!(tails[0].contains(writer), "{name}: missing {writer}");
            assert!(
                stq_msl_for(&cfg).contains(&src),
                "{name}: full library missing router block"
            );
        }
    }
}
