//! Track 10 Part A (big/research_r5_hc_fusion, reg t10_hc_5to2_fusion): the 5-kernel HC chain (k_hc_norm_inj, k_hcdown,
//! k_hc_mid, k_hcup, k_hc_out2) as 2 dispatches per HC per token:
//!   k_hc2_nd_*  (FLOW/64 * 16) TGs x 256: grouped RMSNorm + inject partials + K = FH down in 16 slices of FH/16
//!   k_hc2_mo_*  (FD/32) TGs x 512 (f3: 256): mid (sum of 16 partials, silu) + up (all 4 streams of 32 channels per TG) + sigmoid mix + inject gates
//! formats: a8 (8-bit, chunk-major uint4 [K/16][N] + sb [K/64][N], converted at load), f4 (FRT4a overlay planes), f3 (FRT3 overlay, sign + FWHT in TG)

#[allow(dead_code)]
pub fn msl() -> String {
    msl_for(2560, 320, 1e-6)
}

pub fn msl_for(d: usize, low: usize, eps: f32) -> String {
    assert!(
        d % 256 == 0 && low % 64 == 0,
        "hc2::msl_for: d={d} low={low}"
    );
    let fh = 4 * d;
    assert!(
        fh % (16 * 64) == 0,
        "hc2::msl_for: fh={fh} not divisible by 1024"
    );
    let nch = d / 256;
    let slice = fh / 16;
    let ng_sl = slice / 64;
    let nc_sl = slice / 32;
    let t_sl = slice * 4;
    let slice_half = slice / 2;
    let rt_n = low / 64;
    let ng_low = low / 64;
    let nc_low = low / 32;
    let t_low = low * 4;
    let low_half = low / 2;
    let nc_tot = fh / 32;
    format!(
        r#"#include <metal_stdlib>
using namespace metal;
constant constexpr uint FD = {d}u, FNST = 4u, FH = {fh}u, FLOW = {low}u, NCH = {nch}u;
constant constexpr uint SLICE = {slice}u, NG_SL = {ng_sl}u, NC_SL = {nc_sl}u, T_SL = {t_sl}u, SLICE_HALF = {slice_half}u;
constant constexpr uint RT_N = {rt_n}u, NG_LOW = {ng_low}u, NC_LOW = {nc_low}u, T_LOW = {t_low}u, LOW_HALF = {low_half}u, NC_TOT = {nc_tot}u;
constant constexpr float FEPS = {eps:e}f;
inline float bff(ushort h) {{ return as_type<float>(uint(h) << 16); }}
inline float sgf(float v) {{ return 1.0f / (1.0f + exp(-v)); }}
inline float siluf(float v) {{ return v / (1.0f + exp(-v)); }}

inline void norm_slice(device const float* h, device const ushort* wn, device const ushort* wi,
    device float* n_out, device float* blkp, threadgroup float* xs, threadgroup float* red,
    uint sl, uint rt, uint tid, uint lane, uint sg) {{
  const uint s = sl >> 2;
  const uint off_in_s = (sl & 3u) * SLICE;
  const uint base = s * FD + off_in_s;
  float ss = 0.0f;
  for (uint u = 0u; u < NCH; u++) {{ float v = h[s * FD + tid + 256u * u]; ss += v * v; }}
  ss = simd_sum(ss); if (lane == 0u) red[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = (red[0] + red[1] + red[2] + red[3]) + (red[4] + red[5] + red[6] + red[7]);
  float r = rsqrt(t / float(FD) + FEPS);
  float inj_acc = 0.0f;
  for (uint i = tid; i < SLICE; i += 256u) {{
    float xv = h[base + i] * r * bff(wn[base + i]);
    xs[i] = xv;
    if (rt == 0u) n_out[base + i] = xv;
    if (rt < 4u) inj_acc += bff(wi[rt * FH + base + i]) * xv;
  }}
  if (rt < 4u) {{
    inj_acc = simd_sum(inj_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = inj_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
      float sum = (red[0] + red[1] + red[2] + red[3]) + (red[4] + red[5] + red[6] + red[7]);
      blkp[sl * 4u + rt] = sum;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}}

kernel void k_hc2_nd_a8(device const float* h [[buffer(0)]], device const ushort* wn [[buffer(1)]],
    device const ushort* wi [[buffer(2)]], device const uint4* Wq [[buffer(3)]], device const uint* Wsb [[buffer(4)]],
    device float* n_out [[buffer(5)]], device float* blkp [[buffer(6)]], device float* part [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  const uint sl = tg / RT_N, rt = tg - sl * RT_N, rgi = sg >> 2, sgl = sg & 3u;
  const uint row = (rt * 2u + rgi) * 32u + lane;
  threadgroup float xs[SLICE], red[256];
  norm_slice(h, wn, wi, n_out, blkp, xs, red, sl, rt, tid, lane, sg);
  const uint g0 = sl * NG_SL;
  float acc = 0.0f;
  for (uint grp = sgl; grp < NG_SL; grp += 4u) {{
    const uint gg = g0 + grp;
    const uint sbv = Wsb[gg * FLOW + row];
    const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
    float d = 0.0f, sx = 0.0f;
    const uint cbase = gg * 4u;
    threadgroup const float4* xp = (threadgroup const float4*)(xs + grp * 64u);
    for (uint k = 0u; k < 4u; k++) {{
      uint4 w = Wq[(cbase + k) * FLOW + row];
      float4 x0 = xp[4u * k], x1 = xp[4u * k + 1u], x2 = xp[4u * k + 2u], x3 = xp[4u * k + 3u];
      float4 q0 = float4(as_type<uchar4>(w.x)), q1 = float4(as_type<uchar4>(w.y));
      float4 q2 = float4(as_type<uchar4>(w.z)), q3 = float4(as_type<uchar4>(w.w));
      float4 p = fma(q3, x3, fma(q2, x2, fma(q1, x1, fma(q0, x0, float4(0.0f)))));
      d += (p.x + p.y) + (p.z + p.w);
      float4 st = (x0 + x1) + (x2 + x3);
      sx += (st.x + st.y) + (st.z + st.w);
    }}
    acc = fma(sc, d, fma(bi, sx, acc));
  }}
  red[sg * 32u + lane] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgl == 0u) {{
    part[sl * FLOW + row] = (red[(rgi * 4u) * 32u + lane] + red[(rgi * 4u + 1u) * 32u + lane])
                          + (red[(rgi * 4u + 2u) * 32u + lane] + red[(rgi * 4u + 3u) * 32u + lane]);
  }}
}}

kernel void k_hc2_nd_f4(device const float* h [[buffer(0)]], device const ushort* wn [[buffer(1)]],
    device const ushort* wi [[buffer(2)]], device const uint* P [[buffer(3)]], device const uint* Wsb [[buffer(4)]],
    device float* n_out [[buffer(5)]], device float* blkp [[buffer(6)]], device float* part [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  const uint sl = tg / RT_N, rt = tg - sl * RT_N, rgi = sg >> 2, sgl = sg & 3u;
  const uint row = (rt * 2u + rgi) * 32u + lane, c0 = sl * NC_SL;
  threadgroup float xs[SLICE], T[T_SL], XS[NC_SL], red[256];
  norm_slice(h, wn, wi, n_out, blkp, xs, red, sl, rt, tid, lane, sg);
  for (uint e = tid; e < T_SL; e += 256u) {{
    const uint g = e >> 4, m = e & 15u; threadgroup const float* xp = xs + 4u * g;
    T[e] = (((m & 1u) ? xp[0] : 0.0f) + ((m & 2u) ? xp[1] : 0.0f)) + (((m & 4u) ? xp[2] : 0.0f) + ((m & 8u) ? xp[3] : 0.0f));
  }}
  if (tid < NC_SL) {{
    threadgroup const float4* xp = (threadgroup const float4*)(xs + tid * 32u);
    float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));
    XS[tid] = (a.x + a.y) + (a.z + a.w);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const uint* P0 = P; device const uint* P1 = P + NC_TOT * FLOW;
  device const uint* P2 = P + 2u * NC_TOT * FLOW; device const uint* P3 = P + 3u * NC_TOT * FLOW;
  float acc = 0.0f;
  for (uint c = sgl; c < NC_SL; c += 4u) {{
    const uint cg = c0 + c;
    const uint p0 = P0[cg * FLOW + row], p1 = P1[cg * FLOW + row], p2 = P2[cg * FLOW + row], p3 = P3[cg * FLOW + row];
    const uint sbv = Wsb[(cg >> 1) * FLOW + row];
    const float s = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u);
    float d = 0.0f;
    for (uint g = 0u; g < 8u; g++) {{
      threadgroup const float* t = T + (c * 8u + g) * 16u; uint sh = 4u * g;
      d += fma(8.0f, t[(p3 >> sh) & 15u], fma(4.0f, t[(p2 >> sh) & 15u], fma(2.0f, t[(p1 >> sh) & 15u], t[(p0 >> sh) & 15u])));
    }}
    acc = fma(s, d, fma(bb, XS[c], acc));
  }}
  red[sg * 32u + lane] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgl == 0u) {{
    part[sl * FLOW + row] = (red[(rgi * 4u) * 32u + lane] + red[(rgi * 4u + 1u) * 32u + lane])
                          + (red[(rgi * 4u + 2u) * 32u + lane] + red[(rgi * 4u + 3u) * 32u + lane]);
  }}
}}

kernel void k_hc2_nd_f3(device const float* h [[buffer(0)]], device const ushort* wn [[buffer(1)]],
    device const ushort* wi [[buffer(2)]], device const uint* P [[buffer(3)]], device const half* Wsc [[buffer(4)]],
    device const float* sgn [[buffer(5)]], device float* n_out [[buffer(6)]], device float* blkp [[buffer(7)]],
    device float* part [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  const uint sl = tg / RT_N, rt = tg - sl * RT_N, rgi = sg >> 2, sgl = sg & 3u;
  const uint row = (rt * 2u + rgi) * 32u + lane, c0 = sl * NC_SL;
  threadgroup float xs[SLICE], T[T_SL], red[256];
  norm_slice(h, wn, wi, n_out, blkp, xs, red, sl, rt, tid, lane, sg);
  for (uint i = tid; i < SLICE; i += 256u) xs[i] *= sgn[sl * SLICE + i];
  for (uint hh = 1u; hh < 128u; hh <<= 1) {{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < SLICE_HALF; p += 256u) {{
      const uint i = (p / hh) * (2u * hh) + (p % hh);
      const float a = xs[i], b = xs[i + hh]; xs[i] = a + b; xs[i + hh] = a - b;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < T_SL; e += 256u) {{
    const uint g = e >> 4, m = e & 15u; threadgroup const float* xp = xs + 4u * g;
    T[e] = 0.04419417382415922f * (((m & 1u) ? xp[0] : -xp[0]) + ((m & 2u) ? xp[1] : -xp[1]) + ((m & 4u) ? xp[2] : -xp[2]) + ((m & 8u) ? xp[3] : -xp[3]));
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const uint* P0 = P; device const uint* P1 = P + NC_TOT * FLOW; device const uint* P2 = P + 2u * NC_TOT * FLOW;
  float acc = 0.0f;
  for (uint c = sgl; c < NC_SL; c += 4u) {{
    const uint cg = c0 + c;
    const uint p0 = P0[cg * FLOW + row], p1 = P1[cg * FLOW + row], p2 = P2[cg * FLOW + row];
    const float s = 36.0f * float(Wsc[(cg >> 2) * FLOW + row]);
    float d = 0.0f;
    for (uint g = 0u; g < 8u; g++) {{
      threadgroup const float* t = T + (c * 8u + g) * 16u; uint sh = 4u * g;
      d += fma(4.0f, t[(p2 >> sh) & 15u], fma(2.0f, t[(p1 >> sh) & 15u], t[(p0 >> sh) & 15u]));
    }}
    acc = fma(s, d, acc);
  }}
  red[sg * 32u + lane] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgl == 0u) {{
    part[sl * FLOW + row] = (red[(rgi * 4u) * 32u + lane] + red[(rgi * 4u + 1u) * 32u + lane])
                          + (red[(rgi * 4u + 2u) * 32u + lane] + red[(rgi * 4u + 3u) * 32u + lane]);
  }}
}}

inline void reduce_mid16(device const float* part, threadgroup float* m, uint tid) {{
  for (uint i = tid; i < FLOW; i += 256u) {{
    float a = 0.0f;
    for (uint s = 0u; s < 16u; s++) a += part[s * FLOW + i];
    m[i] = siluf(a / float(FNST));
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}}

inline void epilogue_out(threadgroup const float* red, device const float* n, device const float* blkp,
    device float* mixed, device float* inj, uint tg, uint sg, uint lane, uint tid) {{
  if (sg == 0u) {{
    const uint j = tg * 32u + lane;
    float a = 0.0f;
    for (uint s = 0u; s < 4u; s++) {{
      float up_v = red[(s * 2u) * 32u + lane] + red[(s * 2u + 1u) * 32u + lane];
      a += sgf(up_v) * n[s * FD + j];
    }}
    mixed[j] = a * 0.25f;
  }}
  if (tg == 0u && tid < 4u) {{
    float b = 0.0f;
    for (uint p = 0u; p < 16u; p++) b += blkp[p * 4u + tid];
    inj[tid] = 2.0f * sgf(b * 0.25f);
  }}
}}

template <uint NSL>
inline void mid_up_out_frt4a_512(device const float* part, device const uint* P, device const uint* Wsb,
    device const float* n, device const float* blkp, device float* mixed, device float* inj,
    threadgroup float* m, threadgroup float* T, threadgroup float* XS, threadgroup float* red,
    uint tg, uint tid, uint lane, uint sg) {{
  if (tid < FLOW) {{
    float a = 0.0f; for (uint s = 0u; s < NSL; s++) a += part[s * FLOW + tid];
    m[tid] = siluf(a * 0.25f);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < T_LOW; e += 512u) {{
    const uint g = e >> 4, mm = e & 15u; threadgroup const float* xp = m + 4u * g;
    T[e] = (((mm & 1u) ? xp[0] : 0.0f) + ((mm & 2u) ? xp[1] : 0.0f)) + (((mm & 4u) ? xp[2] : 0.0f) + ((mm & 8u) ? xp[3] : 0.0f));
  }}
  if (tid < NC_LOW) {{
    threadgroup const float4* xp = (threadgroup const float4*)(m + tid * 32u);
    float4 a = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));
    XS[tid] = (a.x + a.y) + (a.z + a.w);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint s = sg >> 2, ks = sg & 3u;
  const uint row = s * FD + tg * 32u + lane;
  device const uint* P0 = P; device const uint* P1 = P + NC_LOW * FH;
  device const uint* P2 = P + 2u * NC_LOW * FH; device const uint* P3 = P + 3u * NC_LOW * FH;
  float acc = 0.0f;
  for (uint c = ks; c < NC_LOW; c += 4u) {{
    const uint p0 = P0[c * FH + row], p1 = P1[c * FH + row], p2 = P2[c * FH + row], p3 = P3[c * FH + row];
    const uint sbv = Wsb[(c >> 1) * FH + row];
    const float sc = as_type<float>(sbv << 16), bb = as_type<float>(sbv & 0xffff0000u);
    float d = 0.0f;
    for (uint g = 0u; g < 8u; g++) {{
      threadgroup const float* t = T + (c * 8u + g) * 16u; uint sh = 4u * g;
      d += fma(8.0f, t[(p3 >> sh) & 15u], fma(4.0f, t[(p2 >> sh) & 15u], fma(2.0f, t[(p1 >> sh) & 15u], t[(p0 >> sh) & 15u])));
    }}
    acc = fma(sc, d, fma(bb, XS[c], acc));
  }}
  red[sg * 32u + lane] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {{
    const uint j = tg * 32u + lane;
    float a = 0.0f;
    for (uint st = 0u; st < 4u; st++) {{
      float up_v = (red[(st * 4u) * 32u + lane] + red[(st * 4u + 1u) * 32u + lane])
                 + (red[(st * 4u + 2u) * 32u + lane] + red[(st * 4u + 3u) * 32u + lane]);
      a += sgf(up_v) * n[st * FD + j];
    }}
    mixed[j] = a * 0.25f;
  }}
  if (tg == 0u && tid < 4u) {{
    float b = 0.0f; for (uint p = 0u; p < NSL; p++) b += blkp[p * 4u + tid];
    inj[tid] = 2.0f * sgf(b * 0.25f);
  }}
}}

kernel void k_hc2_mo_f4(device const float* part [[buffer(0)]], device const uint* P [[buffer(1)]],
    device const uint* Wsb [[buffer(2)]], device const float* n [[buffer(3)]], device const float* blkp [[buffer(4)]],
    device float* mixed [[buffer(5)]], device float* inj [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float m[FLOW], T[T_LOW], XS[NC_LOW], red[512];
  mid_up_out_frt4a_512<16u>(part, P, Wsb, n, blkp, mixed, inj, m, T, XS, red, tg, tid, lane, sg);
}}

kernel void k_hc2_mo_a8(device const float* part [[buffer(0)]], device const uint4* Wq [[buffer(1)]],
    device const uint* Wsb [[buffer(2)]], device const float* n [[buffer(3)]], device const float* blkp [[buffer(4)]],
    device float* mixed [[buffer(5)]], device float* inj [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float m[FLOW], red[512];
  if (tid < FLOW) {{ float a = 0.0f; for (uint s = 0u; s < 16u; s++) a += part[s * FLOW + tid]; m[tid] = siluf(a * 0.25f); }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint s = sg >> 2, ks = sg & 3u;
  const uint row = s * FD + tg * 32u + lane;
  float acc = 0.0f;
  for (uint grp = ks; grp < NG_LOW; grp += 4u) {{
    const uint sbv = Wsb[grp * FH + row];
    const float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
    float d = 0.0f, sx = 0.0f;
    threadgroup const float4* mp = (threadgroup const float4*)(m + grp * 64u);
    const uint cbase = grp * 4u;
    for (uint k = 0u; k < 4u; k++) {{
      uint4 w = Wq[(cbase + k) * FH + row];
      float4 x0 = mp[4u * k], x1 = mp[4u * k + 1u], x2 = mp[4u * k + 2u], x3 = mp[4u * k + 3u];
      float4 q0 = float4(as_type<uchar4>(w.x)), q1 = float4(as_type<uchar4>(w.y));
      float4 q2 = float4(as_type<uchar4>(w.z)), q3 = float4(as_type<uchar4>(w.w));
      float4 p = fma(q3, x3, fma(q2, x2, fma(q1, x1, fma(q0, x0, float4(0.0f)))));
      d += (p.x + p.y) + (p.z + p.w);
      float4 st = (x0 + x1) + (x2 + x3);
      sx += (st.x + st.y) + (st.z + st.w);
    }}
    acc = fma(sc, d, fma(bi, sx, acc));
  }}
  red[sg * 32u + lane] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {{
    const uint j = tg * 32u + lane;
    float a = 0.0f;
    for (uint st = 0u; st < 4u; st++) {{
      float up_v = (red[(st * 4u) * 32u + lane] + red[(st * 4u + 1u) * 32u + lane])
                 + (red[(st * 4u + 2u) * 32u + lane] + red[(st * 4u + 3u) * 32u + lane]);
      a += sgf(up_v) * n[st * FD + j];
    }}
    mixed[j] = a * 0.25f;
  }}
  if (tg == 0u && tid < 4u) {{
    float b = 0.0f; for (uint p = 0u; p < 16u; p++) b += blkp[p * 4u + tid];
    inj[tid] = 2.0f * sgf(b * 0.25f);
  }}
}}

kernel void k_hc2_mo_f3(device const float* part [[buffer(0)]], device const uint* P [[buffer(1)]],
    device const half* Wsc [[buffer(2)]], device const float* sgn [[buffer(3)]], device const float* n [[buffer(4)]],
    device const float* blkp [[buffer(5)]], device float* mixed [[buffer(6)]], device float* inj [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float m[FLOW], T[T_LOW], red[256];
  for (uint i = tid; i < FLOW; i += 256u) {{
    float a = 0.0f; for (uint s = 0u; s < 16u; s++) a += part[s * FLOW + i];
    m[i] = siluf(a * 0.25f) * sgn[i];
  }}
  for (uint hh = 1u; hh < 64u; hh <<= 1) {{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < LOW_HALF) {{
      const uint i = (tid / hh) * (2u * hh) + (tid % hh);
      const float a = m[i], b = m[i + hh]; m[i] = a + b; m[i + hh] = a - b;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < T_LOW; e += 256u) {{
    const uint g = e >> 4, mm = e & 15u; threadgroup const float* xp = m + 4u * g;
    T[e] = 0.0625f * (((mm & 1u) ? xp[0] : -xp[0]) + ((mm & 2u) ? xp[1] : -xp[1]) + ((mm & 4u) ? xp[2] : -xp[2]) + ((mm & 8u) ? xp[3] : -xp[3]));
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint s = sg >> 1, ks = sg & 1u;
  const uint row = s * FD + tg * 32u + lane;
  device const uint* P0 = P; device const uint* P1 = P + NC_LOW * FH; device const uint* P2 = P + 2u * NC_LOW * FH;
  float acc = 0.0f;
  for (uint c = ks; c < NC_LOW; c += 2u) {{
    const uint p0 = P0[c * FH + row], p1 = P1[c * FH + row], p2 = P2[c * FH + row];
    const float sc = 36.0f * float(Wsc[(c >> 1) * FH + row]);
    float d = 0.0f;
    for (uint g = 0u; g < 8u; g++) {{
      threadgroup const float* t = T + (c * 8u + g) * 16u; uint sh = 4u * g;
      d += fma(4.0f, t[(p2 >> sh) & 15u], fma(2.0f, t[(p1 >> sh) & 15u], t[(p0 >> sh) & 15u]));
    }}
    acc = fma(sc, d, acc);
  }}
  red[sg * 32u + lane] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);
  epilogue_out(red, n, blkp, mixed, inj, tg, sg, lane, tid);
}}
"#
    )
}
