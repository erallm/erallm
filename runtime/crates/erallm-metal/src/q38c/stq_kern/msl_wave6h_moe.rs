//! Wave 6J-2 decode Router + Direct `M = 1` & Pair-Grouped `M = 2..6` Fused MoE MSL:
//! - 2-stage zero-atomic `uint4` router (`k_rtr_bf16_u4_w6h_m{1..6}`) + 8-SG (256-thread) parallel
//!   softmax + top-K (`k_rtr_topk_w6h`, exact `z` order, exact ties, NaN-safe in-bounds fallback).
//! - Direct `M = 1` unmasked MoE: lean 32-bit `SK = 8` (`(sk4, ks)` 0-ULP to `SK = 4, NKS = 2`)
//!   `k_stq_egu_gu_w6h_m1` (`128` thr, zero post-K barrier) + lean fused `k_stq_edn_rag_w6h_m1` (`256` thr).
//! - Pair-grouped `M = 2..6` & masked MoE (`mod rag`): `k_stq_moe_plan_w6h` + `k_stq_egu_gu_w6h_rag`
//!   + `k_stq_edn_rag_w6h_rag` (deduplicates shared experts `count == 2` AND eliminates `k_stq_egu_act`).
//! - Column-major `16x256` `k_moe_write_w6h` with optional fused `shdn_sk4` partial reduction (`cfg.x = 1`).
use super::*;

#[path = "msl_wave6h_moe_rag.rs"]
mod rag;

pub(super) fn emit_topk_helper(s: &mut String, cfg: &ModelCfg) {
    if cfg.probit.is_none() {
        s.push_str(TOPK);
        return;
    }
    // Probit: shared `stq_probit_write` helper + `pstats` buffer + lane-0 soft-boundary writer.
    s.push_str(crate::probit::helper_msl(cfg));
    assert_eq!(
        TOPK.matches(TOPK_HARD_WRITE).count(),
        1,
        "w6h hard top-K writer moved"
    );
    let writer = if cfg
        .probit
        .as_ref()
        .is_some_and(|p| p.mode == crate::probit::ProbitMode::K10)
    {
        TOPK_PROBIT_K10_WRITE
    } else {
        TOPK_PROBIT_WRITE
    };
    let body = TOPK
        .replace(
            "    constant uint4& cfg,\n    threadgroup float* smem,",
            "    constant uint4& cfg,\n    device atomic_uint* pstats,\n    threadgroup float* smem,",
        )
        .replace(
            "    constant uint4& cfg [[buffer(4)]],\n    uint t [[threadgroup_position_in_grid]],",
            "    constant uint4& cfg [[buffer(4)]],\n    device atomic_uint* pstats [[buffer(5)]],\n    uint t [[threadgroup_position_in_grid]],",
        )
        .replace(
            "  w6h_rtr_topk_body(rs, eid, ew, ctl, cfg, smem, t, tid, sg, lane);",
            "  w6h_rtr_topk_body(rs, eid, ew, ctl, cfg, pstats, smem, t, tid, sg, lane);",
        )
        .replace(TOPK_HARD_WRITE, writer);
    s.push_str(&body);
}

pub(super) fn emit(s: &mut String, cfg: &ModelCfg) {
    for m in 1..=6 {
        s.push_str(&ROUTER.replace("$M", &m.to_string()));
    }
    s.push_str(LEAN_DOT);
    let gu_cases = STQ_RATES
        .iter()
        .map(|n| format!("    case {n}u: w6h_dot_lean<{n}u, 1u, STQ_OT_I, K_TILES, 2u>(tr, xp, xp, ot0, sk4, ks, lane, sum, unused); break;"))
        .collect::<Vec<_>>()
        .join("\n");
    let dn_cases = STQ_RATES
        .iter()
        .map(|n| format!("    case {n}u: w6h_dot_lean<{n}u, 1u, STQ_IT_D, STQ_I / 16u, 2u>(tr, xp, xp, ot0, 0u, ks, lane, sum, unused); break;"))
        .collect::<Vec<_>>()
        .join("\n");
    s.push_str(&GU_DIRECT_M1.replace("$cases", &gu_cases));
    s.push_str(&DOWN_FUSED_M1.replace("$cases", &dn_cases));
    rag::emit(s, cfg);
    s.push_str(MOE_WRITE_W6H);
}

const ROUTER: &str = r#"
kernel void k_rtr_bf16_u4_w6h_m$M(
    device const uint4* W [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device float* rs [[buffer(2)]],
    device const uint* ctl [[buffer(3)]],
    constant uint4& cfg [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint live = w6h_live($Mu, cfg.y, ctl);
  const uint row = tg * 8u + sg;
  if (row >= STQ_NUM_EXPERTS) return;
  float acc[$M] = {};
  for (uint base = 0u; base < STQ_D / 8u; base += 32u) {
    const uint4 packed = W[ulong(row) * (STQ_D / 8u) + base + lane];
    for (ushort halfrow = 0u; halfrow < 2u; ++halfrow) {
      const uint4 pair = simd_shuffle(packed, ushort((lane >> 1u) + halfrow * 16u));
      const uint2 u = (lane & 1u) ? pair.zw : pair.xy;
      const float4 w = as_type<float4>(uint4(u.x << 16u, u.x & 0xffff0000u, u.y << 16u, u.y & 0xffff0000u));
      #pragma clang loop unroll(full)
      for (uint t = 0u; t < $Mu; ++t) {
        const uint tc = min(t, live > 0u ? (live - 1u) : 0u);
        const float4 v = x[ulong(tc) * (STQ_D / 4u) + base * 2u + halfrow * 32u + lane];
        acc[t] = fma(w.w, v.w, fma(w.z, v.z, fma(w.y, v.y, fma(w.x, v.x, acc[t]))));
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint t = 0u; t < $Mu; ++t) {
    const float v = simd_sum(acc[t]);
    if (lane == 0u && t < live) rs[ulong(t) * cfg.x + row] = v;
  }
}
"#;

/// Legacy per-lane hard top-K writer of `w6h_rtr_topk_body` (replaced verbatim under probit).
const TOPK_HARD_WRITE: &str = r#"    if (lane < STQ_TOPK) {
      eid[ulong(t) * STQ_TOPK + lane] = sel[lane];
      ew[ulong(t) * STQ_TOPK + lane] = (sm > 0.0f) ? (sw[lane] / sm) : (1.0f / float(STQ_TOPK));
    }
"#;

/// Probit writer: lane 0 writes all `STQ_TOPK` slots through the shared `stq_probit_write` (`sigma_l` = `cfg.w` bits).
const TOPK_PROBIT_WRITE: &str = r#"    (void)sm;
    if (lane == 0u) {
      const float delta = max(0.0f, rs[row_off + sel[STQ_TOPK - 2u]] - rs[row_off + sel[STQ_TOPK - 1u]]);
      stq_probit_write(sel, sw, delta, as_type<float>(cfg.w), eid + ulong(t) * STQ_TOPK, ew + ulong(t) * STQ_TOPK, pstats);
    }
"#;

/// Probit K10 writer: lane 0 passes the 4 boundary logits `lg_b = {z_6, z_7, z_8, z_9}` to `stq_probit_write_k10`.
const TOPK_PROBIT_K10_WRITE: &str = r#"    (void)sm;
    if (lane == 0u) {
      const float lg_b[4] = {
        rs[row_off + sel[STQ_TOPK - 4u]],
        rs[row_off + sel[STQ_TOPK - 3u]],
        rs[row_off + sel[STQ_TOPK - 2u]],
        rs[row_off + sel[STQ_TOPK - 1u]],
      };
      stq_probit_write_k10(sel, sw, lg_b, as_type<float>(cfg.w), eid + ulong(t) * STQ_TOPK, ew + ulong(t) * STQ_TOPK, pstats);
    }
"#;

const TOPK: &str = r#"
static inline void w6h_rtr_topk_body(
    device const float* rs,
    device uint* eid,
    device float* ew,
    device const uint* ctl,
    constant uint4& cfg,
    threadgroup float* smem,
    uint t,
    uint tid,
    uint sg,
    uint lane) {
  if (t >= w6h_live(cfg.z, cfg.y, ctl)) return;
  constexpr uint P = STQ_NUM_EXPERTS / 256u;
  constexpr uint NG = P * 8u;
  constexpr uint NC = 8u * STQ_TOPK;
  threadgroup float* rm = smem;
  threadgroup float* rz = smem + NG;
  threadgroup float* cv = smem + 2u * NG;
  threadgroup uint* ci = (threadgroup uint*)(smem + 2u * NG + NC);
  float val[P];
  bool used[P];
  const ulong row_off = ulong(t) * ulong(cfg.x);
  #pragma clang loop unroll(full)
  for (uint p = 0u; p < P; ++p) {
    val[p] = rs[row_off + p * 256u + tid];
    used[p] = false;
    const float m = simd_max(val[p]);
    if (lane == 0u) rm[p * 8u + sg] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = rm[0];
  #pragma clang loop unroll(full)
  for (uint k = 1u; k < NG; ++k) mx = max(mx, rm[k]);
  #pragma clang loop unroll(full)
  for (uint p = 0u; p < P; ++p) {
    const float e = exp(val[p] - mx);
    val[p] = e;
    const float z_sg = simd_sum(e);
    if (lane == 0u) rz[p * 8u + sg] = z_sg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f;
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < NG; ++k) z += rz[k];
  #pragma clang loop unroll(full)
  for (uint p = 0u; p < P; ++p) val[p] = val[p] / z;
  for (uint k = 0u; k < STQ_TOPK; ++k) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    uint fb = 0xFFFFFFFFu;
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < P; ++p) {
      if (!used[p]) {
        const uint idx = p * 256u + tid;
        if (fb == 0xFFFFFFFFu) fb = idx;
        if (val[p] > bv) {
          bv = val[p];
          bi = idx;
        }
      }
    }
    const float gv = simd_max(bv);
    const uint cand = (bv == gv && bi < STQ_NUM_EXPERTS) ? bi : 0xFFFFFFFFu;
    uint win = simd_min(cand);
    float wv = gv;
    if (win >= STQ_NUM_EXPERTS) {
      win = simd_min(fb);
      wv = 0.0f;
    }
    if (lane == 0u) {
      cv[sg * STQ_TOPK + k] = wv;
      ci[sg * STQ_TOPK + k] = win;
    }
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < P; ++p) {
      if (p * 256u + tid == win) used[p] = true;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float cv_l[3];
    uint ci_l[3];
    bool cu_l[3];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 3u; ++r) {
      const uint c_idx = r * 32u + lane;
      if (c_idx < NC) {
        cv_l[r] = cv[c_idx];
        ci_l[r] = ci[c_idx];
        cu_l[r] = false;
      } else {
        cv_l[r] = -INFINITY;
        ci_l[r] = 0xFFFFFFFFu;
        cu_l[r] = true;
      }
    }
    uint sel[STQ_TOPK];
    float sw[STQ_TOPK];
    float sm = 0.0f;
    for (uint k = 0u; k < STQ_TOPK; ++k) {
      float bv = -INFINITY;
      uint bi = 0xFFFFFFFFu;
      uint fb = 0xFFFFFFFFu;
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 3u; ++r) {
        if (!cu_l[r]) {
          if (ci_l[r] < fb) fb = ci_l[r];
          if (cv_l[r] > bv || (cv_l[r] == bv && ci_l[r] < bi)) {
            bv = cv_l[r];
            bi = ci_l[r];
          }
        }
      }
      const float gv = simd_max(bv);
      const uint cand = (bv == gv && bi < STQ_NUM_EXPERTS) ? bi : 0xFFFFFFFFu;
      uint win = simd_min(cand);
      float wv = gv;
      if (win >= STQ_NUM_EXPERTS) {
        win = simd_min(fb);
        wv = 0.0f;
      }
      sel[k] = win;
      sw[k] = wv;
      sm += wv;
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 3u; ++r) {
        if (!cu_l[r] && ci_l[r] == win) cu_l[r] = true;
      }
    }
    if (lane < STQ_TOPK) {
      eid[ulong(t) * STQ_TOPK + lane] = sel[lane];
      ew[ulong(t) * STQ_TOPK + lane] = (sm > 0.0f) ? (sw[lane] / sm) : (1.0f / float(STQ_TOPK));
    }
  }
}

kernel void k_rtr_topk_w6h(
    device const float* rs [[buffer(0)]],
    device uint* eid [[buffer(1)]],
    device float* ew [[buffer(2)]],
    device const uint* ctl [[buffer(3)]],
    constant uint4& cfg [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint SM_LEN = 2u * (STQ_NUM_EXPERTS / 32u) + 16u * STQ_TOPK;
  threadgroup float smem[SM_LEN];
  w6h_rtr_topk_body(rs, eid, ew, ctl, cfg, smem, t, tid, sg, lane);
}
"#;

// Lean 32-bit running-pointer, single-pair-decode, branchless-funnel 2-output-tile GEMV helper.
// Hoists all per-lane bit indices outside the K loop (zero i64mul, low live registers, 0-ULP).
const LEAN_DOT: &str = r#"
template<uint N>
__attribute__((always_inline)) static inline uint2 w6h_lane_bits(const device uint* w, uint g) {
  if (N == 32u) {
    const uint last = g >> 1u;
    const uint shift = ((g & 1u) ^ 1u) << 4u;
    return uint2(stq_w6e_funnel(w[last], w[(last + 15u) & 15u], shift), 0u);
  } else if (N == 64u) {
    return uint2(w[g], w[(g + 31u) & 31u]);
  } else if (N == 96u) {
    return stq_lane_read_k6_bl(w, g);
  } else {
    constexpr uint W = N >> 1u;
    const uint end = W * (g + 1u);
    const uint last = (end - 1u) >> 5u;
    const uint prev = (last == 0u) ? (W - 1u) : (last - 1u);
    const uint third = (prev == 0u) ? (W - 1u) : (prev - 1u);
    const uint s = (0u - end) & 31u;
    const uint b = w[prev];
    const uint x = stq_w6e_funnel(w[last], b, s);
    const uint y = (N == 48u) ? (b >> s) : stq_w6e_funnel(b, w[third], s);
    return uint2(x, y);
  }
}

template<uint N, uint C, uint OT, uint K_TILES, uint K_STEP>
__attribute__((always_inline)) static inline void w6h_dot_lean(
    device const ushort* tr,
    threadgroup const half* xp0,
    threadgroup const half* xp1,
    uint ot0,
    uint sk4,
    uint ks,
    ushort lane,
    thread float4& c0,
    thread float4& c1) {
  constexpr uint PACKED_W = N >> 1u;
  constexpr uint ROW_STRIDE_W = OT * PACKED_W;
  constexpr uint SK_STRIDE_W = K_TILES * ROW_STRIDE_W;
  const device uint* tr_p = (const device uint*)tr;
  const device uint* wp = tr_p + (sk4 * SK_STRIDE_W + ks * ROW_STRIDE_W + ot0 * PACKED_W);
  const uint prow = (uint(lane) & 3u) * 2u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (uint tk = ks; tk < K_TILES; tk += K_STEP) {
    const uint kb = tk * 16u + prow;
    const half2 xa = *(const threadgroup half2*)(xp0 + kb);
    const half2 xb = *(const threadgroup half2*)(xp0 + kb + 8u);
    half2 ya = half2(0.0h), yb = half2(0.0h);
    if (C == 2u) {
      ya = *(const threadgroup half2*)(xp1 + kb);
      yb = *(const threadgroup half2*)(xp1 + kb + 8u);
    }
    {
      const uint2 bits = w6h_lane_bits<N>(wp, uint(lane));
      const uint x = bits.x, y = bits.y, hi = (x >> 16u) | (y << 16u);
      { const half2 w = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 0u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 1u)>(x, y, hi)));
        a0 = fma(float(xa.y), float(w.y), fma(float(xa.x), float(w.x), a0));
        if (C == 2u) b0 = fma(float(ya.y), float(w.y), fma(float(ya.x), float(w.x), b0)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 2u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 3u)>(x, y, hi)));
        a0 = fma(float(xb.y), float(w.y), fma(float(xb.x), float(w.x), a0));
        if (C == 2u) b0 = fma(float(yb.y), float(w.y), fma(float(yb.x), float(w.x), b0)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 4u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 5u)>(x, y, hi)));
        a1 = fma(float(xa.y), float(w.y), fma(float(xa.x), float(w.x), a1));
        if (C == 2u) b1 = fma(float(ya.y), float(w.y), fma(float(ya.x), float(w.x), b1)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 6u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 7u)>(x, y, hi)));
        a1 = fma(float(xb.y), float(w.y), fma(float(xb.x), float(w.x), a1));
        if (C == 2u) b1 = fma(float(yb.y), float(w.y), fma(float(yb.x), float(w.x), b1)); }
    }
    {
      const uint2 bits = w6h_lane_bits<N>(wp + PACKED_W, uint(lane));
      const uint x = bits.x, y = bits.y, hi = (x >> 16u) | (y << 16u);
      { const half2 w = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 0u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 1u)>(x, y, hi)));
        a2 = fma(float(xa.y), float(w.y), fma(float(xa.x), float(w.x), a2));
        if (C == 2u) b2 = fma(float(ya.y), float(w.y), fma(float(ya.x), float(w.x), b2)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 2u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 3u)>(x, y, hi)));
        a2 = fma(float(xb.y), float(w.y), fma(float(xb.x), float(w.x), a2));
        if (C == 2u) b2 = fma(float(yb.y), float(w.y), fma(float(yb.x), float(w.x), b2)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 4u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 5u)>(x, y, hi)));
        a3 = fma(float(xa.y), float(w.y), fma(float(xa.x), float(w.x), a3));
        if (C == 2u) b3 = fma(float(ya.y), float(w.y), fma(float(ya.x), float(w.x), b3)); }
      { const half2 w = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 6u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 7u)>(x, y, hi)));
        a3 = fma(float(xb.y), float(w.y), fma(float(xb.x), float(w.x), a3));
        if (C == 2u) b3 = fma(float(yb.y), float(w.y), fma(float(yb.x), float(w.x), b3)); }
    }
    wp += K_STEP * ROW_STRIDE_W;
  }
  c0 = float4(a0, a1, a2, a3);
  c0 += simd_shuffle_xor(c0, 1u);
  c0 += simd_shuffle_xor(c0, 2u);
  if (C == 2u) {
    c1 = float4(b0, b1, b2, b3);
    c1 += simd_shuffle_xor(c1, 1u);
    c1 += simd_shuffle_xor(c1, 2u);
  }
}
"#;

// Direct M=1 8-way Split-K `(sk4, ks)` gate/up (`128` thr = 4 SGs, zero post-K barrier, 0-ULP).
const GU_DIRECT_M1: &str = r#"
kernel void k_stq_egu_gu_w6h_m1(
    device const ushort* weights [[buffer(0)]],
    device const half4* su [[buffer(1)]],
    device const StqExpertMeta* meta [[buffer(2)]],
    device const float4* x [[buffer(3)]],
    device float* gu [[buffer(4)]],
    device const uint* ids [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  constexpr uint STRIDE = STQ_D / 4u, K_TILES = STRIDE / 16u, XP_H4 = STRIDE / 4u;
  const uint slot = tg.y;
  if (tg.x >= STQ_I_H128 || slot >= STQ_TOPK || tg.z >= 16u) return;
  const uint eid = ids[slot];
  if (eid >= STQ_NUM_EXPERTS) return;
  const uint pass = tg.z & 1u, sk8 = tg.z >> 1u, sk4 = sk8 >> 1u, ks = sk8 & 1u;
  const StqExpertMeta em = meta[eid];
  threadgroup float4 sm4[STRIDE / 8u];
  threadgroup half* xp = (threadgroup half*)sm4;
  const ulong su0 = (em.suh_off >> 2u) + ulong(pass) * (STQ_D / 4u);
  for (uint i = sg * 32u + lane; i < XP_H4; i += 128u) {
    const uint q = sk4 * XP_H4 + i;
    ((threadgroup half4*)xp)[i] = half4(stq_h128_simd(x[q] * float4(su[su0 + q]), lane));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint ot0 = tg.x * 8u + sg * 2u;
  device const ushort* tr = weights + em.trellis_u16_off + ((pass != 0u) ? (ulong(STQ_GU_TILES) * ulong(em.rate_n)) : 0ul);
  float4 sum = float4(0.0f), unused = float4(0.0f);
  switch (uint(em.rate_n)) {
$cases
    default: break;
  }
  if ((lane & 3u) == 0u) {
    const uint col = tg.x * 128u + sg * 32u + (uint(lane) >> 2u);
    const ulong ob = ulong((slot * 2u + pass) * 8u + sk8) * STQ_I + col;
    gu[ob] = sum.x; gu[ob + 8ul] = sum.y; gu[ob + 16ul] = sum.z; gu[ob + 24ul] = sum.w;
  }
}
"#;

// Direct M=1 lean fused activation + down_proj (`256` thr = 4 tb x 2 ks, separate sm[256] saves 1 barrier),
// with optional co-scheduled shared down_proj on tg.y in {0, 1} (`cfg_sh.y != 0`, 160 TGs = 4.0 exact waves).
const DOWN_FUSED_M1: &str = r#"
kernel void k_stq_edn_rag_w6h_m1(
    device const ushort* weights [[buffer(0)]],
    device const half4* su [[buffer(1)]],
    device const half4* sv [[buffer(2)]],
    device const StqExpertMeta* meta_d [[buffer(3)]],
    device const half4* sv_gu [[buffer(4)]],
    device const StqExpertMeta* meta_g [[buffer(5)]],
    device const float4* gu [[buffer(6)]],
    device float4* pd [[buffer(7)]],
    device const uint* ids [[buffer(8)]],
    device const uint* sh_w [[buffer(9)]],
    device const half* sh_su [[buffer(10)]],
    device const float* sh_k6p [[buffer(11)]],
    device const half* sh_svg [[buffer(12)]],
    device const half* sh_svu [[buffer(13)]],
    device float* sh_part [[buffer(14)]],
    constant uint4& cfg_sh [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  constexpr uint XP_H4 = STQ_I / 4u;
  constexpr uint XP4_LEN = (STQ_I > STQ_SH_I ? STQ_I : STQ_SH_I) / 8u;
  threadgroup float4 xp_buf[XP4_LEN];
  threadgroup half* xp = (threadgroup half*)xp_buf;
  if (tg.x >= STQ_D_H128) return;
  const bool has_sh = (cfg_sh.y != 0u);
  if (has_sh && tg.y < 2u) {
    w6h_shdn_sk2_m1_body(sh_w, sh_su, sh_k6p, sh_svg, sh_svu, sh_part, xp, cfg_sh.x, tg.x, tg.y, sg, lane);
    return;
  }
  const uint slot = has_sh ? (tg.y - 2u) : tg.y;
  if (slot >= STQ_TOPK) return;
  const uint eid = ids[slot];
  if (eid >= STQ_NUM_EXPERTS) return;
  const StqExpertMeta em_d = meta_d[eid];
  const StqExpertMeta em_g = meta_g[eid];
  const ulong su0 = em_d.suh_off >> 2u;
  for (uint bi = sg; bi < STQ_I_H128; bi += 8u) {
    const uint base4 = bi * 32u;
    float4 g = float4(0.0f), u = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint sk4 = 0u; sk4 < 4u; ++sk4) {
      const ulong gb = ulong((slot * 2u) * 8u + sk4 * 2u) * XP_H4 + base4 + lane;
      const ulong ub = ulong((slot * 2u + 1u) * 8u + sk4 * 2u) * XP_H4 + base4 + lane;
      g += (gu[gb] + gu[gb + XP_H4]);
      u += (gu[ub] + gu[ub + XP_H4]);
    }
    const ulong sv_g0 = (em_g.svh_off >> 2u) + base4;
    const float4 gh = stq_h128_simd(g * 4096.0f, lane) * float4(sv_gu[sv_g0 + lane]);
    const float4 uh = stq_h128_simd(u * 4096.0f, lane) * float4(sv_gu[sv_g0 + XP_H4 + lane]);
    const float4 act_v = (gh / (1.0f + exp(-gh))) * uh;
    ((threadgroup half4*)xp)[base4 + lane] = half4(stq_h128_simd(act_v * float4(su[su0 + base4 + lane]), lane));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tp = sg & 3u, ks = sg >> 2u, ot0 = tg.x * 8u + tp * 2u;
  device const ushort* tr = weights + em_d.trellis_u16_off;
  float4 sum = float4(0.0f), unused = float4(0.0f);
  switch (uint(em_d.rate_n)) {
$cases
    default: break;
  }
  threadgroup float sm[256];
  if ((lane & 3u) == 0u) {
    const uint off = ks * 128u + tp * 32u + (uint(lane) >> 2u);
    sm[off] = sum.x; sm[off + 8u] = sum.y; sm[off + 16u] = sum.z; sm[off + 24u] = sum.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const threadgroup float4* sm4 = (const threadgroup float4*)sm;
    const float4 v = sm4[lane] + sm4[lane + 32u];
    const uint col = tg.x * 32u + lane;
    pd[ulong(slot) * (STQ_D / 4u) + col] =
        stq_h128_simd(v * 4096.0f, lane) * float4(sv[(em_d.svh_off >> 2u) + col]);
  }
}
"#;

// Column-major 16x256 MoE write-back (0-ULP identical to k_moe_write) with w6h_live mask guard and
// optional fused 4-way K-split shared-down reduction (cfg.x == 1 reads sh_part + sv_dn; cfg.x == 0 reads pd[TOPK]).
const MOE_WRITE_W6H: &str = r#"
kernel void k_moe_write_w6h(
    device const float* part [[buffer(0)]],
    device const float* ew [[buffer(1)]],
    device const ushort* sgw [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device const float* inj [[buffer(4)]],
    device float* h [[buffer(5)]],
    device const float* sh_part [[buffer(6)]],
    device const half* sv_dn [[buffer(7)]],
    device const uint* ctl [[buffer(8)]],
    device const uint* eid [[buffer(9)]],
    constant uint4& cfg [[buffer(10)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint blk = tgp.x, t = tgp.y;
  const uint col0 = blk * 128u;
  if (t >= w6h_live(cfg.z, cfg.y, ctl) || col0 >= STQ_D) return;
  const bool shdn_fused = (cfg.x != 0u);
  const uint ne = (cfg.w != 0u) ? min(cfg.w, STQ_NUM_EXPERTS) : STQ_NUM_EXPERTS;
  threadgroup float red[8], sh_sm[128], val_sm[128];
  part += ulong(t) * (STQ_TOPK + 1u) * STQ_D;
  ew += ulong(t) * STQ_TOPK;
  eid += ulong(t) * STQ_TOPK;
  x += ulong(t) * STQ_D;
  inj += ulong(t) * 4u;
  h += ulong(t) * 4u * STQ_D;
  float d = 0.0f;
  for (uint i = tid; i < STQ_D; i += 256u) d += as_type<float>(uint(sgw[i]) << 16u) * x[i];
  d = simd_sum(d);
  if (lane == 0u) red[sg] = d;
  if (shdn_fused && sg == 0u) {
    const ulong pb0 = ulong(t * 4u) * STQ_D + col0 + lane;
    float4 v = float4(sh_part[pb0], sh_part[pb0 + 32ul], sh_part[pb0 + 64ul], sh_part[pb0 + 96ul]);
    #pragma clang loop unroll(full)
    for (uint ks = 1u; ks < 4u; ++ks) {
      const ulong pb = ulong(t * 4u + ks) * STQ_D + col0 + lane;
      v += float4(sh_part[pb], sh_part[pb + 32ul], sh_part[pb + 64ul], sh_part[pb + 96ul]);
    }
    const float4 r = stq_h128_simd(v * 4096.0f, ushort(lane));
    sh_sm[lane] = r.x * float(sv_dn[col0 + lane]);
    sh_sm[lane + 32u] = r.y * float(sv_dn[col0 + lane + 32u]);
    sh_sm[lane + 64u] = r.z * float(sv_dn[col0 + lane + 64u]);
    sh_sm[lane + 96u] = r.w * float(sv_dn[col0 + lane + 96u]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g = 0.0f;
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < 8u; ++k) g += red[k];
  const float sgv = 1.0f / (1.0f + exp(-g));
  if (tid < 128u) {
    const uint i = col0 + tid;
    float a = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < STQ_TOPK; ++k) {
      if (eid[k] < ne) a += part[k * STQ_D + i] * ew[k];
    }
    const float sh_v = shdn_fused ? sh_sm[tid] : part[STQ_TOPK * STQ_D + i];
    val_sm[tid] = a + sgv * sh_v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 4u) {
    const float4 bv = ((threadgroup const float4*)val_sm)[lane];
    const float inj_s = inj[sg];
    device float4* hs = (device float4*)(h + ulong(sg) * STQ_D + col0);
    hs[lane] += bv * inj_s;
  }
}
"#;
