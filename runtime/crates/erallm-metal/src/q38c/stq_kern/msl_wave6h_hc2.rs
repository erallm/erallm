//! Wave 6K-2 HC2 on MMA8-packed A8 weights (`M = 1..6`):
//! - Unified FP32 `simdgroup_float8x8` MMA8 across ALL `M = 1..=6` (`k_hc2_{nd,mo}_a8_w6h_m{1..6}`):
//!   0-ULP bit-exact across `M = 1..=6` (guaranteeing 100% greedy verify parity between `M = 1` and `M = 2..6`),
//!   `~1.2e-7` rel error vs baseline `k_hc2_{nd,mo}_a8_m1`.
//! - Register-lean 1-`b`-at-a-time MMA8 inner loop (`ND`: `16 * FLOW / 32` TGs x `256` thr, `NT = 2`, `KS = 4`;
//!   `MO`: `FD / 8` TGs x `256` thr, `NT = 1`, `KS = 2`), vectorized `float4` RMSNorm + `float2` staging with
//!   per-64-group `xg[M * NG]`, strictly `<= 16` KiB TGSM (`ALIAS` only when `M = 6` on 125B exceeds 16 KiB).
use super::*;

/// Threads per TG of `k_hc2_nd_a8_w6h_m{m}`.
pub fn hc2_nd_threads(_m: usize) -> u64 {
    256
}

/// Threads per TG of `k_hc2_mo_a8_w6h_m{m}`.
pub fn hc2_mo_threads(_m: usize) -> u64 {
    256
}

/// Grid TG count of `k_hc2_nd_a8_w6h_m{m}` (`16 * FLOW / 32`: `128` on 35B, `160` on 125B).
pub fn hc2_nd_tgs(cfg: &ModelCfg, _m: usize) -> usize {
    16 * (cfg.hc_lr / 32)
}

/// Grid TG count of `k_hc2_mo_a8_w6h_m{m}` (`FD / 8`: `256` on 35B, `320` on 125B).
pub fn hc2_mo_tgs(cfg: &ModelCfg, _m: usize) -> usize {
    cfg.d / 8
}

pub(super) fn emit(s: &mut String, cfg: &ModelCfg) {
    writeln!(
        s,
        "constant constexpr uint FD = {}u, FLOW = {}u;\nconstant constexpr float FEPS = {:e}f;",
        cfg.d, cfg.hc_lr, cfg.eps
    )
    .unwrap();
    s.push_str(
        r#"
constant constexpr uint FH = FD * 4u, SLICE = FD / 4u, RT_N = FLOW / 32u;
inline float bff(ushort v) { return as_type<float>(uint(v) << 16u); }
inline float sgf(float v) { return 1.0f / (1.0f + exp(-v)); }
inline float tree8(threadgroup const float* p) {
  return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// Register-lean FP32 MMA8 dot for ND (M = 1..6, NT = 2, KS = 4, 1 B fragment live per sub-block).
template<bool ALIAS>
static inline void w6h_hc_dot_mma_nd(
    device const uint2* Wp,
    device const uint* Wsb,
    threadgroup const float* xs,
    threadgroup const float* xg,
    threadgroup float* red,
    uint row,
    uint group0,
    uint ks,
    uint sg,
    uint lane,
    uint live) {
  constexpr uint NG_SL = SLICE / 64u;
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
  const uint t_fn0 = min(fn, live - 1u);
  const uint t_fn1 = min(fn + 1u, live - 1u);
  const uint t0 = row >> 3u;
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = acc0;
  for (uint grp = ks; grp < NG_SL; grp += 4u) {
    simdgroup_float8x8 q0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 q1 = q0;
    const uint gg = group0 + grp;
    #pragma clang loop unroll(full)
    for (uint cc = 0u; cc < 2u; ++cc) {
      const uint c = gg * 2u + cc;
      const uint2 w0 = Wp[(t0 * (FH / 32u) + c) * 32u + lane];
      const uint2 w1 = Wp[((t0 + 1u) * (FH / 32u) + c) * 32u + lane];
      const uint kb = grp * 64u + cc * 32u + fm;
      const uint off0 = t_fn0 * SLICE + kb, off1 = t_fn1 * SLICE + kb;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const uint wd0 = (j < 2u) ? w0.x : w0.y;
        const uint wd1 = (j < 2u) ? w1.x : w1.y;
        const uint sh = (j & 1u) * 16u;
        simdgroup_float8x8 a0, a1, b;
        a0.thread_elements()[0] = float((wd0 >> sh) & 255u);
        a0.thread_elements()[1] = float((wd0 >> (sh + 8u)) & 255u);
        a1.thread_elements()[0] = float((wd1 >> sh) & 255u);
        a1.thread_elements()[1] = float((wd1 >> (sh + 8u)) & 255u);
        b.thread_elements()[0] = xs[off0 + j * 8u];
        b.thread_elements()[1] = xs[off1 + j * 8u];
        simdgroup_multiply_accumulate(q0, a0, b, q0);
        simdgroup_multiply_accumulate(q1, a1, b, q1);
      }
    }
    const float xg0 = xg[t_fn0 * NG_SL + grp], xg1 = xg[t_fn1 * NG_SL + grp];
    const uint sb0 = Wsb[(row + fm) * (FH / 64u) + gg];
    const uint sb1 = Wsb[(row + 8u + fm) * (FH / 64u) + gg];
    const float sc0 = as_type<float>(sb0 << 16u), bi0 = as_type<float>(sb0 & 0xffff0000u);
    const float sc1 = as_type<float>(sb1 << 16u), bi1 = as_type<float>(sb1 & 0xffff0000u);
    acc0.thread_elements()[0] = fma(sc0, q0.thread_elements()[0], fma(bi0, xg0, acc0.thread_elements()[0]));
    acc0.thread_elements()[1] = fma(sc0, q0.thread_elements()[1], fma(bi0, xg1, acc0.thread_elements()[1]));
    acc1.thread_elements()[0] = fma(sc1, q1.thread_elements()[0], fma(bi1, xg0, acc1.thread_elements()[0]));
    acc1.thread_elements()[1] = fma(sc1, q1.thread_elements()[1], fma(bi1, xg1, acc1.thread_elements()[1]));
  }
  if (ALIAS) threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rb = sg * 16u + fm;
  if (fn < live) {
    red[fn * 128u + rb] = acc0.thread_elements()[0];
    red[fn * 128u + rb + 8u] = acc1.thread_elements()[0];
  }
  if (fn + 1u < live) {
    red[(fn + 1u) * 128u + rb] = acc0.thread_elements()[1];
    red[(fn + 1u) * 128u + rb + 8u] = acc1.thread_elements()[1];
  }
}

// Register-lean FP32 MMA8 dot for MO (M = 1..6, NT = 1, KS = 2, 1 B fragment live per sub-block).
static inline void w6h_hc_dot_mma_mo(
    device const uint2* Wp,
    device const uint* Wsb,
    threadgroup const float* xs,
    threadgroup const float* xg,
    threadgroup float* red,
    uint row,
    uint ks,
    uint sg,
    uint lane,
    uint live) {
  constexpr uint NG_LOW = FLOW / 64u;
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
  const uint t_fn0 = min(fn, live - 1u);
  const uint t_fn1 = min(fn + 1u, live - 1u);
  const uint t0 = row >> 3u;
  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint grp = ks; grp < NG_LOW; grp += 2u) {
    simdgroup_float8x8 q = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(full)
    for (uint cc = 0u; cc < 2u; ++cc) {
      const uint c = grp * 2u + cc;
      const uint2 w = Wp[(t0 * (FLOW / 32u) + c) * 32u + lane];
      const uint kb = grp * 64u + cc * 32u + fm;
      const uint off0 = t_fn0 * FLOW + kb, off1 = t_fn1 * FLOW + kb;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const uint wd = (j < 2u) ? w.x : w.y;
        const uint sh = (j & 1u) * 16u;
        simdgroup_float8x8 a, b;
        a.thread_elements()[0] = float((wd >> sh) & 255u);
        a.thread_elements()[1] = float((wd >> (sh + 8u)) & 255u);
        b.thread_elements()[0] = xs[off0 + j * 8u];
        b.thread_elements()[1] = xs[off1 + j * 8u];
        simdgroup_multiply_accumulate(q, a, b, q);
      }
    }
    const float xg0 = xg[t_fn0 * NG_LOW + grp], xg1 = xg[t_fn1 * NG_LOW + grp];
    const uint sb = Wsb[(row + fm) * NG_LOW + grp];
    const float sc = as_type<float>(sb << 16u), bi = as_type<float>(sb & 0xffff0000u);
    acc.thread_elements()[0] = fma(sc, q.thread_elements()[0], fma(bi, xg0, acc.thread_elements()[0]));
    acc.thread_elements()[1] = fma(sc, q.thread_elements()[1], fma(bi, xg1, acc.thread_elements()[1]));
  }
  const uint rb = sg * 8u + fm;
  if (fn < live) red[fn * 64u + rb] = acc.thread_elements()[0];
  if (fn + 1u < live) red[(fn + 1u) * 64u + rb] = acc.thread_elements()[1];
}
"#,
    );
    let slice = cfg.d / 4;
    let ng_sl = slice / 64;
    for m in 1..=6usize {
        let sep_bytes = m * (slice + 128 + ng_sl + 16) * 4;
        let alias = sep_bytes > 16 * 1024;
        let sm_decl = if alias {
            "  threadgroup float sm[M * SLICE];\n  threadgroup float* xs = sm;\n  threadgroup float* red = sm;"
        } else {
            "  threadgroup float xs[M * SLICE];\n  threadgroup float red[M * 128u];"
        };
        s.push_str(
            &ND_MMA
                .replace("$M", &m.to_string())
                .replace("$ALIAS", if alias { "true" } else { "false" })
                .replace("$SM_DECL", sm_decl),
        );
        s.push_str(&MO_MMA.replace("$M", &m.to_string()));
    }
}

const ND_MMA: &str = r#"
kernel void k_hc2_nd_a8_w6h_m$M(
    device const float* h [[buffer(0)]],
    device const ushort* wn [[buffer(1)]],
    device const ushort* wi [[buffer(2)]],
    device const uint2* Wp [[buffer(3)]],
    device const uint* Wsb [[buffer(4)]],
    device float* n [[buffer(5)]],
    device float* blk [[buffer(6)]],
    device float* part [[buffer(7)]],
    device const uint* ctl [[buffer(8)]],
    constant uint& masked [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint M = $Mu;
  constexpr uint NG_SL = SLICE / 64u;
  const uint live = w6h_live(M, masked, ctl);
  if (live == 0u) return;
  const uint sl = tg / RT_N, rt = tg % RT_N, stream = sl >> 2u;
  const uint base = stream * FD + (sl & 3u) * SLICE;
$SM_DECL
  threadgroup float xg[M * NG_SL];
  threadgroup float rms[M][8], ia[M][8];
  #pragma clang loop unroll(full)
  for (uint t = 0u; t < M; ++t) {
    if (t >= live) break;
    device const float4* h4 = (device const float4*)(h + t * FH + stream * FD);
    float ss = 0.0f;
    for (uint i = tid; i < FD / 4u; i += 256u) {
      const float4 v = h4[i];
      ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) rms[t][sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint t = 0u; t < M; ++t) {
    if (t >= live) break;
    const float inv = rsqrt(tree8(rms[t]) / float(FD) + FEPS);
    float a = 0.0f;
    for (uint grp = sg; grp < NG_SL; grp += 8u) {
      const uint off = grp * 64u + lane * 2u;
      const uint idx = base + off;
      const float2 hv = *(device const float2*)(h + t * FH + idx);
      const ushort2 wnv = *(device const ushort2*)(wn + idx);
      const float2 vv = float2(hv.x * inv * bff(wnv.x), hv.y * inv * bff(wnv.y));
      *(threadgroup float2*)(xs + t * SLICE + off) = vv;
      const float gs = simd_sum(vv.x + vv.y);
      if (lane == 0u) xg[t * NG_SL + grp] = gs;
      if (rt == 0u) *(device float2*)(n + t * FH + idx) = vv;
      if (rt < 4u) {
        const ushort2 wiv = *(device const ushort2*)(wi + rt * FH + idx);
        a = fma(bff(wiv.x), vv.x, fma(bff(wiv.y), vv.y, a));
      }
    }
    if (rt < 4u) {
      a = simd_sum(a);
      if (lane == 0u) ia[t][sg] = a;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (rt < 4u && tid == 0u) {
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < M; ++t) {
      if (t < live) blk[t * 64u + sl * 4u + rt] = tree8(ia[t]);
    }
  }
  w6h_hc_dot_mma_nd<$ALIAS>(Wp, Wsb, xs, xg, red, rt * 32u + (sg >> 2u) * 16u, sl * NG_SL, sg & 3u, sg, lane, live);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < M; ++t) {
      if (t < live) {
        threadgroup const float* p = red + t * 128u + (tid >> 4u) * 64u + (tid & 15u);
        part[(t * 16u + sl) * FLOW + rt * 32u + tid] = (p[0] + p[16]) + (p[32] + p[48]);
      }
    }
  }
}
"#;

const MO_MMA: &str = r#"
kernel void k_hc2_mo_a8_w6h_m$M(
    device const float* part [[buffer(0)]],
    device const uint2* Wp [[buffer(1)]],
    device const uint* Wsb [[buffer(2)]],
    device const float* n [[buffer(3)]],
    device const float* blk [[buffer(4)]],
    device float* mixed [[buffer(5)]],
    device float* inj [[buffer(6)]],
    device const uint* ctl [[buffer(7)]],
    constant uint& masked [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint M = $Mu;
  constexpr uint NG_LOW = FLOW / 64u;
  const uint live = w6h_live(M, masked, ctl);
  if (live == 0u) return;
  threadgroup float xs[M * FLOW];
  threadgroup float xg[M * NG_LOW];
  threadgroup float red[M * 64u];
  #pragma clang loop unroll(full)
  for (uint t = 0u; t < M; ++t) {
    if (t >= live) break;
    if (sg < NG_LOW) {
      const uint off = sg * 64u + lane * 2u;
      float2 a = float2(0.0f);
      #pragma clang loop unroll(full)
      for (uint sl = 0u; sl < 16u; ++sl) a += *(device const float2*)(part + (t * 16u + sl) * FLOW + off);
      a *= 0.25f;
      const float2 sv = float2(a.x / (1.0f + exp(-a.x)), a.y / (1.0f + exp(-a.y)));
      *(threadgroup float2*)(xs + t * FLOW + off) = sv;
      const float gs = simd_sum(sv.x + sv.y);
      if (lane == 0u) xg[t * NG_LOW + sg] = gs;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  w6h_hc_dot_mma_mo(Wp, Wsb, xs, xg, red, (sg >> 1u) * FD + tg * 8u, sg & 1u, sg, lane, live);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint t = 0u; t < M; ++t) {
    if (t < live) {
      if (tid < 8u) {
        const uint j = tg * 8u + tid;
        float a = 0.0f;
        #pragma clang loop unroll(full)
        for (uint st = 0u; st < 4u; ++st) {
          threadgroup const float* p = red + t * 64u + st * 16u + tid;
          a += sgf(p[0] + p[8]) * n[t * FH + st * FD + j];
        }
        mixed[t * FD + j] = a * 0.25f;
      }
      if (tg == 0u && tid < 4u) {
        float b = 0.0f;
        #pragma clang loop unroll(full)
        for (uint sl = 0u; sl < 16u; ++sl) b += blk[t * 64u + sl * 4u + tid];
        inj[t * 4u + tid] = 2.0f * sgf(b * 0.25f);
      }
    }
  }
}
"#;
