//! ADR-0003 Metal Wave 6I-1 / Wave 6J-1 standalone MSL library (`wave6i_mps_pf.metal`).
//!
//! Compiled ONLY when `ERALLM_METAL_WAVE6_MPS_PF=1` (or during offline `dump_msl` CI audit).
//! Zero coupling to `wave2` / `stq.metal` / `wave6_hc.metal`. Contains 11 kernels:
//! 1. `k_stq_k6_h128_pre_w6i`: FP16-safe per-row H128 input pre-rotation (`x * suh -> xh[M,K], xsc[M]`);
//!    `k_stq_k6_h128_pre_sg_w6m` (Wave 6M) is its bit-identical `K <= 512` variant with one SIMD-group per row.
//! 2. `k_stq_k6_unpack_f16_w6i`: unpacks `[IT, OT, 96]` K6 trellis -> row-major FP16 `w[N, K]`.
//! 3. `k_stq_k6_post_h128_w6i`: reads MPS `inner[M, N]` FP32, scales by `4096.0f`, applies `H128` + `* xsc[t] * svh[col]`, writes `y`.
//! 4. `k_stq_k6_smat_w6i`: fused `MTILE=64` 8-SG x 16-col K6 SMAT (all K6 shapes, cooperative `uint4` TGSM `K_STEP=32` staging aliased onto `sm[10*128] = 5120 B`, zero encoder switch / unpack).
//! 5. `k_hc_unpack_a8_f16_w6i`: unpacks MMA8 `a8` `(Wp, Wsb)` -> row-major FP16 `w[N, K]`.
//! 6. `k_hc_w6i_silu_h16`: vectorized `half8` HC2 down epilogue `down_f16[M, FLOW]` -> `m_h16[M, FLOW]`.
//! 7. `k_hc_w6i_mix_inj`: vectorized `half4`/`float4` HC2 up epilogue `up_f16[M, FH]` + `nh` + `blkp` -> `mixed` + `inj`.
//! 8. `k_hc_down_smat_w6i` + `k_hc_up_mix_inj_w6i`: fused zero-switch HC2 SMAT (FP32 dequant + FP32 before SiLU/sigmoid).
//! 9. `k_a8_h16_pf_w6i`: `simdgroup_half8x8 -> FP32` affine-8 (`gs in {64, 128}`) GEMM for PLE kv / GDN ab.

#[path = "msl_hc.rs"]
mod msl_hc;

use std::fmt::Write;

use crate::model_cfg::ModelCfg;
use crate::stq::{trellis_w15_pair, TRELLIS_W15_DIGEST, WINDOW_MASK};

use super::{
    validate_shape, K_A8_H16_PF, K_HC_DOWN_SMAT, K_HC_UP_MIX, K_K6_POST, K_K6_PRE, K_K6_PRE_SG,
    K_K6_SMAT, K_K6_UNPACK,
};

/// Emit the standalone `wave6i_mps_pf.metal` library parameterized by `cfg`.
pub fn wave6i_mps_pf_library_src(cfg: &ModelCfg) -> String {
    validate_shape(cfg).unwrap_or_else(|e| panic!("wave6i_mps_pf_library_src: {e}"));
    let (mult, mask) = trellis_w15_pair(96).expect("trellis-w15 rate N=96 entry");
    let d = cfg.d;
    let fh = 4 * d;
    let low = cfg.hc_lr;
    let mut s = String::with_capacity(24 * 1024);
    write!(
        s,
        r#"// ADR-0003 Metal Wave 6I-1 / 6J-1 / 6K-1 (EVORUN_METAL_WAVE6_MPS_PF=1): standalone K6 + HC2 + A8 prefill kernels.
// arch={}, SPEC1-w15 digest {TRELLIS_W15_DIGEST}, mask 0x{WINDOW_MASK:04X}, K6 rate_n=96.
// Finite-range FP16 MMA contract (mem_2f32b23a) for {K_K6_SMAT}, {K_HC_DOWN_SMAT}, {K_HC_UP_MIX}, {K_A8_H16_PF}:
// requires finite inputs and FP32-dequantized weights with |x| <= 32768 and |w| <= 32768; zero synthetic scalar fallback.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant constexpr float W6I_INV_SQRT128 = 0.08838834764831845f;
constant constexpr uint W6I_WINDOW_MASK  = 0x{WINDOW_MASK:04X}u;
constant constexpr uint W6I_K6_MULT      = 0x{mult:08X}u;
constant constexpr uint W6I_K6_MASK      = 0x{mask:08X}u;
constant constexpr float W6I_HALF_MAX    = 16384.0f;
constant constexpr float W6I_SC_FLOOR    = 1e-6f;
constant constexpr float W6I_PRE_MAX     = 1024.0f;
constant constexpr uint W6I_K6_MTILE     = 64u;
constant constexpr uint W6I_FD           = {d}u;
constant constexpr uint W6I_FH           = {fh}u;
constant constexpr uint W6I_FLOW         = {low}u;

__attribute__((always_inline)) static inline float w6i_sgf(float v) {{
  return 1.0f / (1.0f + exp(-v));
}}

__attribute__((always_inline)) static inline float w6i_siluf(float v) {{
  return v / (1.0f + exp(-v));
}}

__attribute__((always_inline)) static inline half2 w6i_k6_unscaled(uint2 cw) {{
  cw &= uint2(W6I_WINDOW_MASK);
  const half4 h = as_type<half4>((cw * uint2(W6I_K6_MULT)) & uint2(W6I_K6_MASK));
  return half2(h.x + h.y, h.z + h.w);
}}

template<uint SH>
__attribute__((always_inline)) static inline uint w6i_k6_pick(uint x, uint y, uint hi) {{
  if (SH <= 17u) {{
    return x >> (SH & 31u);
  }} else if (SH >= 32u) {{
    return y >> ((SH - 32u) & 31u);
  }} else {{
    return hi >> ((SH - 16u) & 31u);
  }}
}}

// Branchless K6 (N=96, W=48) lane window reader (bit-identical to stq_lane_read_k6_bl).
__attribute__((always_inline)) static inline uint2 w6i_k6_lane_read(const device uint* words, uint g) {{
  const uint end = 48u * (g + 1u);
  const uint last = (end - 1u) >> 5u;
  const uint prev = (last == 0u) ? 47u : (last - 1u);
  const uint third = (prev == 0u) ? 47u : (prev - 1u);
  const uint a = words[last], b = words[prev], c = words[third];
  const uint s = ((g & 1u) ^ 1u) << 4u;
  const uint lo = (s != 0u) ? ((a >> 16u) | (b << 16u)) : a;
  const uint hi = (s != 0u) ? ((b >> 16u) | (c << 16u)) : b;
  return uint2(lo, hi);
}}

__attribute__((always_inline)) static inline void w6i_smat_k6_tile(
    const device uint* words, uint g,
    thread half2& p0, thread half2& p1, thread half2& p2, thread half2& p3) {{
  const uint2 bits = w6i_k6_lane_read(words, g);
  const uint x = bits.x, y = bits.y;
  const uint hi = (x >> 16u) | (y << 16u);
  p0 = w6i_k6_unscaled(uint2(w6i_k6_pick<42u>(x, y, hi), w6i_k6_pick<36u>(x, y, hi)));
  p1 = w6i_k6_unscaled(uint2(w6i_k6_pick<30u>(x, y, hi), w6i_k6_pick<24u>(x, y, hi)));
  p2 = w6i_k6_unscaled(uint2(w6i_k6_pick<18u>(x, y, hi), w6i_k6_pick<12u>(x, y, hi)));
  p3 = w6i_k6_unscaled(uint2(w6i_k6_pick<6u>(x, y, hi),  w6i_k6_pick<0u>(x, y, hi)));
}}

__attribute__((always_inline)) static inline float4 w6i_h128_simd(float4 v, ushort lane) {{
  #pragma clang loop unroll(full)
  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {{
    const float p0 = simd_shuffle_xor(v.x, bit);
    const float p1 = simd_shuffle_xor(v.y, bit);
    const float p2 = simd_shuffle_xor(v.z, bit);
    const float p3 = simd_shuffle_xor(v.w, bit);
    const bool lower = (lane & bit) == 0u;
    v.x = lower ? (v.x + p0) : (p0 - v.x);
    v.y = lower ? (v.y + p1) : (p1 - v.y);
    v.z = lower ? (v.z + p2) : (p2 - v.z);
    v.w = lower ? (v.w + p3) : (p3 - v.w);
  }}
  const float s0 = v.x + v.y, s1 = v.x - v.y;
  const float s2 = v.z + v.w, s3 = v.z - v.w;
  return float4((s0 + s2) * W6I_INV_SQRT128, (s1 + s3) * W6I_INV_SQRT128,
                (s0 - s2) * W6I_INV_SQRT128, (s1 - s3) * W6I_INV_SQRT128);
}}

__attribute__((always_inline)) static inline float w6i_inmax4(float4 v) {{
  const float4 a = select(fabs(v), float4(INFINITY), !isfinite(v));
  return max(max(a.x, a.y), max(a.z, a.w));
}}

__attribute__((always_inline)) static inline float4 w6i_k6_in(
    const device float* x, const device half* suh, uint t, uint bk, uint M, uint x_stride, uint ksliced, ushort lane) {{
  const uint base = bk * 128u;
  float4 xv;
  if (ksliced == 0u) {{
    // Row-major rows start at `t * x_stride` floats (4-byte aligned for odd strides): packed (unaligned) loads.
    xv = float4(((const device packed_float4*)(x + ulong(t) * ulong(x_stride) + ulong(base)))[lane]);
  }} else {{
    const ulong off = (ulong(base >> 10u) * ulong(M) + ulong(t)) * 1024ul + ulong(base & 1023u);
    xv = ((const device float4*)(x + off))[lane];
  }}
  return xv * float4(((const device half4*)(suh + base))[lane]);
}}

// 1. K6 FP16-safe input prep: sc[t] = max(absmax(x[t]*suh) / 1024, 1e-6), xo[t][k] = half(H128(x[t]*suh / sc[t])).
// cfg = (K, M, x_stride, x_ksliced); any row-major x_stride (packed loads). Grid: (M, 1, 1) x 256 threads (8 SGs).
// Single-pass register-resident path for K <= 4096 (nb <= 32 -> <= 4 float4/thread, halves x DRAM reads).
kernel void {K_K6_PRE}(
    device const float* x [[buffer(0)]], device const half* suh [[buffer(1)]],
    device half* xo [[buffer(2)]], device float* xsc [[buffer(3)]],
    constant uint4& cfg [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint K = cfg.x, M = cfg.y, x_stride = cfg.z, ksliced = cfg.w;
  const uint t = tg;
  if (t >= M) return;
  const uint nb = K / 128u;
  threadgroup float red[8];
  const ulong row_base = ulong(t) * ulong(K);
  if (nb == 16u && ksliced == 0u) {{
    const device packed_float4* x4 = (const device packed_float4*)(x + ulong(t) * ulong(x_stride));
    const device half4* s4 = (const device half4*)suh;
    const uint q0 = sg * 32u + uint(lane), q1 = (sg + 8u) * 32u + uint(lane);
    const float4 r0 = float4(x4[q0]) * float4(s4[q0]);
    const float4 r1 = float4(x4[q1]) * float4(s4[q1]);
    float amax = simd_max(max(w6i_inmax4(r0), w6i_inmax4(r1)));
    if (lane == 0u) red[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = max(max(max(red[0], red[1]), max(red[2], red[3])),
                    max(max(red[4], red[5]), max(red[6], red[7])));
    device half4* o4 = (device half4*)(xo + row_base);
    if (!isfinite(all)) {{
      o4[q0] = half4(0.0h); o4[q1] = half4(0.0h);
      if (sg == 0u && lane == 0u) xsc[t] = NAN;
      return;
    }}
    const float sc = max(all / W6I_PRE_MAX, W6I_SC_FLOOR), inv = 1.0f / sc;
    o4[q0] = half4(clamp(w6i_h128_simd(r0 * inv, lane), -W6I_HALF_MAX, W6I_HALF_MAX));
    o4[q1] = half4(clamp(w6i_h128_simd(r1 * inv, lane), -W6I_HALF_MAX, W6I_HALF_MAX));
    if (sg == 0u && lane == 0u) xsc[t] = sc;
    return;
  }}
  if (nb <= 32u) {{
    float4 reg[4];
    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {{
      const uint bk = sg + j * 8u;
      if (bk < nb) {{
        reg[j] = w6i_k6_in(x, suh, t, bk, M, x_stride, ksliced, lane);
        amax = max(amax, w6i_inmax4(reg[j]));
      }}
    }}
    amax = simd_max(amax);
    if (lane == 0u) red[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = red[0];
    for (uint i = 1u; i < 8u; i++) all = max(all, red[i]);
    if (!isfinite(all)) {{
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {{
        const uint bk = sg + j * 8u;
        if (bk < nb) ((device half4*)(xo + row_base + ulong(bk) * 128ul))[lane] = half4(0.0h);
      }}
      if (sg == 0u && lane == 0u) xsc[t] = NAN;
      return;
    }}
    const float sc = max(all / W6I_PRE_MAX, W6I_SC_FLOOR);
    const float inv = 1.0f / sc;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {{
      const uint bk = sg + j * 8u;
      if (bk < nb) {{
        const float4 v = w6i_h128_simd(reg[j] * inv, lane);
        ((device half4*)(xo + row_base + ulong(bk) * 128ul))[lane] = half4(clamp(v, -W6I_HALF_MAX, W6I_HALF_MAX));
      }}
    }}
    if (sg == 0u && lane == 0u) xsc[t] = sc;
    return;
  }}
  float amax = 0.0f;
  for (uint bk = sg; bk < nb; bk += 8u) {{
    amax = max(amax, w6i_inmax4(w6i_k6_in(x, suh, t, bk, M, x_stride, ksliced, lane)));
  }}
  amax = simd_max(amax);
  if (lane == 0u) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float all = red[0];
  for (uint i = 1u; i < 8u; i++) all = max(all, red[i]);
  if (!isfinite(all)) {{
    for (uint bk = sg; bk < nb; bk += 8u) {{
      ((device half4*)(xo + row_base + ulong(bk) * 128ul))[lane] = half4(0.0h);
    }}
    if (sg == 0u && lane == 0u) xsc[t] = NAN;
    return;
  }}
  const float sc = max(all / W6I_PRE_MAX, W6I_SC_FLOOR);
  const float inv = 1.0f / sc;
  for (uint bk = sg; bk < nb; bk += 8u) {{
    const float4 v = w6i_h128_simd(w6i_k6_in(x, suh, t, bk, M, x_stride, ksliced, lane) * inv, lane);
    ((device half4*)(xo + row_base + ulong(bk) * 128ul))[lane] = half4(clamp(v, -W6I_HALF_MAX, W6I_HALF_MAX));
  }}
  if (sg == 0u && lane == 0u) xsc[t] = sc;
}}

// 1b. Wave 6M {K_K6_PRE} for K <= 512 (nb <= 4): one SIMD-group per row (8 rows / TG), zero TG barriers. Same
// per-element math and max set as {K_K6_PRE} (bit-identical xo / xsc). cfg as above. Grid: (ceil(M / 8), 1, 1) x 256.
kernel void {K_K6_PRE_SG}(
    device const float* x [[buffer(0)]], device const half* suh [[buffer(1)]],
    device half* xo [[buffer(2)]], device float* xsc [[buffer(3)]],
    constant uint4& cfg [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint K = cfg.x, M = cfg.y, x_stride = cfg.z, ksliced = cfg.w;
  const uint t = tg * 8u + sg, nb = K / 128u;
  if (t >= M || nb == 0u || nb > 4u) return;
  device half4* o4 = (device half4*)(xo + ulong(t) * ulong(K)) + lane;
  float4 reg[4];
  float amax = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {{
    if (j < nb) {{
      reg[j] = w6i_k6_in(x, suh, t, j, M, x_stride, ksliced, lane);
      amax = max(amax, w6i_inmax4(reg[j]));
    }}
  }}
  const float all = simd_max(amax);
  if (!isfinite(all)) {{
    for (uint j = 0u; j < nb; ++j) o4[j * 32u] = half4(0.0h);
    if (lane == 0u) xsc[t] = NAN;
    return;
  }}
  const float sc = max(all / W6I_PRE_MAX, W6I_SC_FLOOR), inv = 1.0f / sc;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {{
    if (j < nb) o4[j * 32u] = half4(clamp(w6i_h128_simd(reg[j] * inv, lane), -W6I_HALF_MAX, W6I_HALF_MAX));
  }}
  if (lane == 0u) xsc[t] = sc;
}}

// 2. K6 (N=96) trellis decode -> row-major FP16 w[N, K] (unscaled codebook halves; *4096 restored in post).
// dims = (IT, OT, ot0, n_ot). Grid: (ceil(n_ot / 8), IT, 1) x 256 threads (1 SG = one 16x16 tile).
kernel void {K_K6_UNPACK}(
    device const uint* trellis [[buffer(0)]], device half* w [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint IT = dims.x, OT = dims.y, ot0 = dims.z, n_ot = dims.w;
  const uint it = tgp.y, otl = tgp.x * 8u + sg;
  if (it >= IT || otl >= n_ot || ot0 + otl >= OT) return;
  const ulong K = ulong(IT) * 16ul;
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  half2 p0, p1, p2, p3;
  w6i_smat_k6_tile(trellis + (ulong(it) * ulong(OT) + ulong(ot0 + otl)) * 48ul, g, p0, p1, p2, p3);
  device half* wt = w + ulong(otl) * 16ul * K + ulong(it) * 16ul;
  *((device half2*)(wt + ulong(fm) * K + ulong(fn))) = p0;
  *((device half2*)(wt + ulong(fm) * K + 8ul + ulong(fn))) = p1;
  *((device half2*)(wt + ulong(8u + uint(fm)) * K + ulong(fn))) = p2;
  *((device half2*)(wt + ulong(8u + uint(fm)) * K + 8ul + ulong(fn))) = p3;
}}

// 3. K6 MPS post-epilogue: y[t * y_stride + y_col_off + col] = H128(inner[t, col] * 4096.0f) * xsc[t] * svh[col].
// cfg = (N, M, y_stride, y_col_off). Grid: (N / 128, ceil(M / 4), 1) x 128 threads (4 SGs = 4 rows/TG).
kernel void {K_K6_POST}(
    device const float* inner [[buffer(0)]], device const float* xsc [[buffer(1)]],
    device const half* svh [[buffer(2)]], device float* y [[buffer(3)]],
    constant uint4& cfg [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint N = cfg.x, M = cfg.y, y_stride = cfg.z, y_col_off = cfg.w;
  const uint base = tgp.x * 128u;
  const uint t = tgp.y * 4u + sg;
  if (t >= M || base >= N) return;
  const ulong ib = ulong(t) * ulong(N) + ulong(base);
  const float4 v = ((const device float4*)(inner + ib))[lane] * 4096.0f;
  const float4 h = w6i_h128_simd(v, lane) * xsc[t];
  const ulong ob = ulong(t) * ulong(y_stride) + ulong(y_col_off) + ulong(base);
  const float4 sv = float4(((const device half4*)(svh + base))[lane]);
  ((device float4*)(y + ob))[lane] = h * sv;
}}

// 4. Fused MTILE=64 K6 SMAT (8 SGs x 16 cols = 128 cols x 64 rows/TG, software-pipelined cooperative uint4 TGSM
// K_STEP=32 staging aliased onto sm[10*128] = 5120 B (64 * 40 * 2 = 5120 B, 16B-aligned, -37.5% TGSM vs 8192 B),
// single-body zero-bloat kernel with fused H128 + xsc * svh epilogue). IT must be even (K % 32 == 0).
// Finite-range FP16 MMA contract (mem_2f32b23a): finite inputs and dequantized weights with |x|, |w| <= 32768; no scalar fallback.
// dims = (IT, OT, M_tot, y_stride); opts = (y_col_off, swap_grid, 0, 0).
// Grid: swap_grid ? (ceil(M / 64), N / 128, 1) : (N / 128, ceil(M / 64), 1), 256 threads.
kernel void {K_K6_SMAT}(
    device const uint* trellis [[buffer(0)]], device const half* x_prep [[buffer(1)]],
    device const half* svh [[buffer(2)]], device const float* xsc [[buffer(3)]],
    device float* y [[buffer(4)]], constant uint4& dims [[buffer(5)]],
    constant uint4& opts [[buffer(6)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint IT = dims.x, OT = dims.y, M_tot = dims.z, y_stride = dims.w;
  const uint y_col_off = opts.x;
  const bool swap = opts.y != 0u;
  const uint blk_n = swap ? tgp.y : tgp.x;
  const uint blk_m = swap ? tgp.x : tgp.y;
  const uint m0 = blk_m * W6I_K6_MTILE;
  const uint col0 = blk_n * 128u;
  if (m0 >= M_tot || col0 >= OT * 16u || IT == 0u || (IT & 1u) != 0u) return;
  const uint m_tile = min(W6I_K6_MTILE, M_tot - m0);
  const uint K = IT * 16u;
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  const ulong row_stride_w = ulong(OT) * 48ul;
  const device uint* wp = trellis + ulong(blk_n * 8u + sg) * 48ul;
  const device half* x_base = x_prep + ulong(m0) * ulong(K);
  constexpr uint XSTR = 40u;
  alignas(16) threadgroup float sm[10 * 128];
  threadgroup half* xs = (threadgroup half*)sm;
  const uint tid = sg * 32u + uint(lane);
  const uint load_row = tid >> 2u;
  const uint load_col = (tid & 3u) * 8u;
  const uint r_load = min(load_row, m_tile - 1u);
  const device half* gx = x_base + ulong(r_load) * ulong(K) + ulong(load_col);
  threadgroup uint4* dst_x = (threadgroup uint4*)(xs + load_row * XSTR + load_col);
  const uint fn_off = uint(fn) * XSTR;
  simdgroup_matrix<float, 8, 8> acc[2][8];
  #pragma clang loop unroll(full)
  for (uint nb = 0u; nb < 2u; ++nb) {{
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < 8u; ++mb) acc[nb][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }}
  *dst_x = *((const device uint4*)gx);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint tk = 0u; tk < IT; tk += 2u) {{
    const bool has_next = (tk + 2u) < IT;
    const uint4 nxt = has_next ? *((const device uint4*)(gx + ulong(tk + 2u) * 16ul)) : uint4(0u);
    #pragma clang loop unroll(full)
    for (uint sub = 0u; sub < 2u; ++sub) {{
      half2 p0, p1, p2, p3;
      w6i_smat_k6_tile(wp, g, p0, p1, p2, p3);
      simdgroup_matrix<half, 8, 8> a00, a01, a10, a11;
      a00.thread_elements()[0] = p0.x; a00.thread_elements()[1] = p0.y;
      a01.thread_elements()[0] = p1.x; a01.thread_elements()[1] = p1.y;
      a10.thread_elements()[0] = p2.x; a10.thread_elements()[1] = p2.y;
      a11.thread_elements()[0] = p3.x; a11.thread_elements()[1] = p3.y;
      threadgroup const half* xk = xs + sub * 16u + uint(fm);
      #pragma clang loop unroll(full)
      for (uint mb = 0u; mb < 8u; ++mb) {{
        const uint r0 = fn_off + mb * 8u * XSTR;
        const uint r1 = r0 + XSTR;
        simdgroup_matrix<half, 8, 8> b0, b1;
        b0.thread_elements()[0] = xk[r0];      b0.thread_elements()[1] = xk[r1];
        b1.thread_elements()[0] = xk[r0 + 8u]; b1.thread_elements()[1] = xk[r1 + 8u];
        simdgroup_multiply_accumulate(acc[0][mb], a00, b0, acc[0][mb]);
        simdgroup_multiply_accumulate(acc[1][mb], a10, b0, acc[1][mb]);
        simdgroup_multiply_accumulate(acc[0][mb], a01, b1, acc[0][mb]);
        simdgroup_multiply_accumulate(acc[1][mb], a11, b1, acc[1][mb]);
      }}
      wp += row_stride_w;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (has_next) {{
      *dst_x = nxt;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}
  const float4 sv4 = float4(
      float(svh[col0 + lane]), float(svh[col0 + lane + 32u]),
      float(svh[col0 + lane + 64u]), float(svh[col0 + lane + 96u]));
  #pragma clang loop unroll(full)
  for (uint mb = 0u; mb < 8u; ++mb) {{
    if (mb * 8u >= m_tile) break;
    #pragma clang loop unroll(full)
    for (uint nb = 0u; nb < 2u; ++nb) {{
      const uint c = sg * 16u + nb * 8u + uint(fm);
      sm[uint(fn) * 128u + c] = acc[nb][mb].thread_elements()[0] * 4096.0f;
      sm[(uint(fn) + 1u) * 128u + c] = acc[nb][mb].thread_elements()[1] * 4096.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r_loc = mb * 8u + sg;
    if (r_loc < m_tile) {{
      const uint sb = sg * 128u;
      const float4 v = float4(sm[sb + lane], sm[sb + lane + 32u], sm[sb + lane + 64u], sm[sb + lane + 96u]);
      const float4 h = w6i_h128_simd(v, lane) * xsc[m0 + r_loc] * sv4;
      const ulong ob = ulong(m0 + r_loc) * ulong(y_stride) + ulong(y_col_off + col0);
      y[ob + lane]        = h.x;
      y[ob + lane + 32ul] = h.y;
      y[ob + lane + 64ul] = h.z;
      y[ob + lane + 96ul] = h.w;
    }}
    if (mb + 1u < 8u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
}}
"#,
        cfg.model_type
    )
    .unwrap();
    msl_hc::push_hc_kernels_msl(&mut s);
    write!(
        s,
        r#"
// 11. Affine-8 (gs in {{64, 128}}) FP16 simdgroup_half8x8 -> FP32 GEMM (64x64x32, 8 SGs, 9.2 KB TGSM).
// dims = (N, K, M, y_stride); opts = (y_col_off, x_stride, gs_shift, 0). Grid: (ceil(N/64), ceil(M/64), 1) x 256.
// Finite-range FP16 MMA contract (mem_2f32b23a, matching K_HC_DOWN_SMAT / K_HC_UP_MIX / MPS):
// requires finite x and FP32-dequantized w with |x| <= 32768 and |w| <= 32768; zero synthetic scalar fallback.
kernel void {K_A8_H16_PF}(
    device const uchar* qs [[buffer(0)]], device const uint* sb [[buffer(1)]],
    device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], constant uint4& opts [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint N = dims.x, K = dims.y, M = dims.z, y_stride = dims.w;
  const uint y_col_off = opts.x, x_stride = opts.y, gs_shift = opts.z;
  const uint r0 = tgp.x * 64u, m0 = tgp.y * 64u;
  if (r0 >= N || m0 >= M || K == 0u || (gs_shift != 6u && gs_shift != 7u) || (K & ((1u << gs_shift) - 1u)) != 0u) return;
  const uint ng = K >> gs_shift;
  threadgroup half ws[64 * 36], xs[64 * 36];
  simdgroup_matrix<float, 8, 8> C[4][2];
  #pragma clang loop unroll(full)
  for (uint mb = 0u; mb < 4u; ++mb) {{
    C[mb][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C[mb][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }}
  const uint row_l = tid >> 2u, col8 = (tid & 3u) * 8u, r_load = r0 + row_l, t_load = m0 + row_l;
  const uint sg_m = sg >> 2u, sg_n = sg & 3u;
  const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
  for (uint k0 = 0u; k0 < K; k0 += 32u) {{
    threadgroup half* wd = ws + row_l * 36u + col8;
    if (r_load < N) {{
      const uint2 w8 = *(const device uint2*)(qs + ulong(r_load) * ulong(K) + ulong(k0 + col8));
      const uint sbv = sb[ulong(r_load) * ulong(ng) + ulong(k0 >> gs_shift)];
      const float sc = as_type<float>(sbv << 16u), bi = as_type<float>(sbv & 0xFFFF0000u);
      *(threadgroup half4*)(wd)      = half4(fma(float4(as_type<uchar4>(w8.x)), sc, bi));
      *(threadgroup half4*)(wd + 4u) = half4(fma(float4(as_type<uchar4>(w8.y)), sc, bi));
    }} else {{
      *(threadgroup half4*)(wd) = half4(0.0h); *(threadgroup half4*)(wd + 4u) = half4(0.0h);
    }}
    threadgroup half* xd = xs + row_l * 36u + col8;
    if (t_load < M) {{
      const device float4* xp = (const device float4*)(x + ulong(t_load) * ulong(x_stride) + ulong(k0 + col8));
      *(threadgroup half4*)(xd) = half4(xp[0]); *(threadgroup half4*)(xd + 4u) = half4(xp[1]);
    }} else {{
      *(threadgroup half4*)(xd) = half4(0.0h); *(threadgroup half4*)(xd + 4u) = half4(0.0h);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k8 = 0u; k8 < 4u; ++k8) {{
      simdgroup_matrix<half, 8, 8> b0, b1;
      simdgroup_load(b0, ws + (sg_n * 16u) * 36u + k8 * 8u, 36ul, ulong2(0), true);
      simdgroup_load(b1, ws + (sg_n * 16u + 8u) * 36u + k8 * 8u, 36ul, ulong2(0), true);
      #pragma clang loop unroll(full)
      for (uint mb = 0u; mb < 4u; ++mb) {{
        simdgroup_matrix<half, 8, 8> a;
        simdgroup_load(a, xs + (sg_m * 32u + mb * 8u) * 36u + k8 * 8u, 36ul, ulong2(0), false);
        simdgroup_multiply_accumulate(C[mb][0], a, b0, C[mb][0]);
        simdgroup_multiply_accumulate(C[mb][1], a, b1, C[mb][1]);
      }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  #pragma clang loop unroll(full)
  for (uint mb = 0u; mb < 4u; ++mb) {{
    const uint rr = m0 + sg_m * 32u + mb * 8u + fm;
    if (rr < M) {{
      const ulong rb = ulong(rr) * ulong(y_stride) + ulong(y_col_off);
      #pragma clang loop unroll(full)
      for (uint nb = 0u; nb < 2u; ++nb) {{
        const uint cc = r0 + sg_n * 16u + nb * 8u + fn;
        if (cc < N) y[rb + ulong(cc)] = C[mb][nb].thread_elements()[0];
        if (cc + 1u < N) y[rb + ulong(cc + 1u)] = C[mb][nb].thread_elements()[1];
      }}
    }}
  }}
}}
"#
    )
    .unwrap();
    s
}
