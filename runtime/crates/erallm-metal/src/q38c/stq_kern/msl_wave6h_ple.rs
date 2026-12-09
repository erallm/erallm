//! Wave 6L-2 `k_plekv_w6h_m{1..6}`: unified FP32 `simdgroup_float8x8` MMA8 PLE KV projection (A8 affine, `gs = 64`).
//! - `64` rows / TG (`8` SGs x one `8`-row tile, `256` thr), all `M <= 6` tokens in ONE `8x8` B fragment (columns
//!   `>= m_live` duplicate token `m_live - 1`), so `y[t][n]` depends only on token `t`: 0-ULP `M = 1 == M = 2..6`.
//! - Per `64`-wide group `g`: each lane loads 16 contiguous weight bytes (`uint4`), the 8 MMA K steps use the fixed
//!   bijective k-slot map `k(kb, c) = (c >> 1) * 16 + 2 * kb + (c & 1)` on both A and B, then
//!   `y = fma(sc, P_g, fma(bi, sum_g(x), y))` in group order (the baseline A8 affine formula).
//! - `x` staged cooperatively in TGSM in `KC = 512` chunks (`12 KB` at `M = 6`) with per-(token, group) sums from one
//!   fixed-order `simd_sum` each; two groups' weights (`2 x uint4`) load per step. Any `K % 64 == 0` is supported:
//!   the last chunk stages, sums and loads only its `ngc = min(KC, K - k0) / 64` groups (an odd `ngc` ends with one
//!   single-group step; group order unchanged). `ctl[3]` masked active count honored (inactive tokens never stored).
use std::fmt::Write as _;

/// K chunk staged in TGSM per pass (the last chunk may hold any whole number of 64-wide groups).
pub const W6H_PLE_KC: usize = 512;

pub(super) fn emit(s: &mut String) {
    for m in 1..=6usize {
        emit_m(s, m);
    }
}

/// One 64-wide group `g` (`uint4` weights `qv`, affine word `sbv`) of the MMA8 K loop.
fn group(s: &mut String, kc: usize, ng: usize, ind: &str) {
    writeln!(
        s,
        r#"{ind}const threadgroup float* xb0 = xs + c0 * {kc}u + g * 64u + bko;
{ind}const threadgroup float* xb1 = xs + c1 * {kc}u + g * 64u + bko;
{ind}simdgroup_float8x8 p = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{ind}#pragma clang loop unroll(full)
{ind}for (uint kb = 0u; kb < 8u; kb++) {{
{ind}  const uint wv = qv[kb >> 1u] >> ((kb & 1u) * 16u);
{ind}  simdgroup_float8x8 a, b;
{ind}  a.thread_elements()[0] = float(wv & 0xFFu);
{ind}  a.thread_elements()[1] = float((wv >> 8u) & 0xFFu);
{ind}  b.thread_elements()[0] = xb0[2u * kb];
{ind}  b.thread_elements()[1] = xb1[2u * kb];
{ind}  simdgroup_multiply_accumulate(p, a, b, p);
{ind}}}
{ind}const float sc = as_type<float>(sbv << 16u), bi = as_type<float>(sbv & 0xFFFF0000u);
{ind}y0 = fma(sc, p.thread_elements()[0], fma(bi, xg[c0 * {ng}u + g], y0));
{ind}y1 = fma(sc, p.thread_elements()[1], fma(bi, xg[c1 * {ng}u + g], y1));"#
    )
    .unwrap();
}

fn emit_m(s: &mut String, m: usize) {
    let kc = W6H_PLE_KC;
    let ng = kc / 64;
    writeln!(
        s,
        r#"kernel void k_plekv_w6h_m{m}(
    device const uchar* qs [[buffer(0)]],
    device const uint* sb [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    device const uint* ctl [[buffer(4)]],
    constant uint4& cfg [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const uint N = cfg.x, K = cfg.y;
  const uint m_live = w6h_live({m}u, cfg.z, ctl);
  if (m_live == 0u) return;
  threadgroup float xs[{m}u * {kc}u];
  threadgroup float xg[{m}u * {ng}u];
  const ushort lane = ushort(lane_u);
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint row = tg * 64u + sg * 8u + uint(fm);
  const uint c0 = min(uint(fn), m_live - 1u), c1 = min(uint(fn) + 1u, m_live - 1u);
  const uint bko = (uint(fm) >> 1u) * 16u + (uint(fm) & 1u);
  const device uchar* qrow = qs + ulong(row) * ulong(K) + (uint(fn) >> 1u) * 16u;
  const device uint* sbrow = sb + ulong(row) * ulong(K >> 6u);
  float y0 = 0.0f, y1 = 0.0f;
  for (uint k0 = 0u; k0 < K; k0 += {kc}u) {{
    const uint ngc = min({ng}u, (K - k0) >> 6u), kcc = ngc * 64u;
    for (uint i = tid; i < {m}u * {kc}u; i += 256u) {{
      const uint t = i / {kc}u, kk = i - t * {kc}u;
      if (kk < kcc) xs[i] = x[ulong(min(t, m_live - 1u)) * ulong(K) + k0 + kk];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pg = sg; pg < {m}u * {ng}u; pg += 8u) {{
      if (pg % {ng}u >= ngc) continue;
      const threadgroup float* xr = xs + (pg / {ng}u) * {kc}u + (pg % {ng}u) * 64u;
      const float a = simd_sum(xr[lane] + xr[lane + 32u]);
      if (lane == 0) xg[pg] = a;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint g2 = 0u;
    for (; g2 + 1u < ngc; g2 += 2u) {{
      const uint4 qa = *(const device uint4*)(qrow + k0 + g2 * 64u);
      const uint4 qb = *(const device uint4*)(qrow + k0 + g2 * 64u + 64u);
      const uint sba = sbrow[(k0 >> 6u) + g2], sbb = sbrow[(k0 >> 6u) + g2 + 1u];
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 2u; h++) {{
        const uint g = g2 + h;
        const uint4 qv = (h == 0u) ? qa : qb;
        const uint sbv = (h == 0u) ? sba : sbb;"#
    )
    .unwrap();
    group(s, kc, ng, "        ");
    writeln!(
        s,
        r#"      }}
    }}
    if (g2 < ngc) {{
      const uint g = g2;
      const uint4 qv = *(const device uint4*)(qrow + k0 + g * 64u);
      const uint sbv = sbrow[(k0 >> 6u) + g];"#
    )
    .unwrap();
    group(s, kc, ng, "      ");
    writeln!(
        s,
        r#"    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  if (row < N && uint(fn) < m_live) y[ulong(fn) * ulong(N) + row] = y0;
  if (row < N && uint(fn) + 1u < m_live) y[ulong(fn + 1) * ulong(N) + row] = y1;
}}
"#
    )
    .unwrap();
}
