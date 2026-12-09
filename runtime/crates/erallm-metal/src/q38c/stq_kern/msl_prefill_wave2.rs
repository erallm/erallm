//! ADR-0003 Rank 1 Wave 2 opt-in prefill kernels (additive; every baseline kernel stays byte-identical).
//!
//! - `k_stq_moe_h128_pre_{gu,dn}`: pre-rotate sorted MoE slot rows once (`H128(x * suh)`) into FP16 with a
//!   per-row FP32 scale. Rows are pre-scaled by their input absmax BEFORE the unnormalized FP32 butterfly
//!   (`|v| <= 1024` in, `<= 11585` out), so no finite FP32 input overflows FP32 or FP16; a row with any
//!   non-finite input stores zeros + a NaN scale (deterministic NaN propagation to that token only).
//! - `k_stq_{egu,edn}_mma_h`: zero-barrier K-loop `simdgroup_matrix<half,8,8>` grouped-expert MMA
//!   (4 SGs x 32 cols = 128 cols/TG, K window 32, FP32 accumulators, scale folded back in FP32).
//! - `k_stq_k6_h128_pre` + `k_stq_k6_unpack_f16` + `k_stq_k6_gemm_f16`: unpack-once K6 dense GEMM
//!   (64 tokens x 128 cols/TG, zero-barrier K-loop, fused H128 + scale + svh epilogue).

use super::*;

/// Kernel entry points emitted by [`emit_prefill_wave2`].
pub const WAVE2_KERNELS: [&str; 7] = [
    "k_stq_moe_h128_pre_gu",
    "k_stq_moe_h128_pre_dn",
    "k_stq_egu_mma_h",
    "k_stq_edn_mma_h",
    "k_stq_k6_h128_pre",
    "k_stq_k6_unpack_f16",
    "k_stq_k6_gemm_f16",
];

pub(super) fn emit_prefill_wave2(s: &mut String) {
    emit_w2_helpers(s);
    emit_w2_moe_pre(s);
    emit_w2_moe_loop(s);
    emit_w2_moe_mma(s, true);
    emit_w2_moe_mma(s, false);
    emit_w2_k6(s);
}

fn emit_w2_helpers(s: &mut String) {
    s.push_str(
        r#"// ---- ADR-0003 Wave 2 (opt-in) ----
constant constexpr uint STQ_W2_XH_ROWS = STQ_PF_MAX_SLOTS + 16u;
constant constexpr float STQ_W2_HALF_MAX = 16384.0f;
constant constexpr float STQ_W2_SC_FLOOR = 1e-6f;
constant constexpr float STQ_W2_PRE_MAX = 1024.0f;

// Input magnitude for the pre-scale absmax: |v|, or +inf for any non-finite lane (NaN never reaches max()).
__attribute__((always_inline)) static inline float stq_w2_inmax4(float4 v) {
  const float4 a = select(fabs(v), float4(INFINITY), !isfinite(v));
  return max(max(a.x, a.y), max(a.z, a.w));
}

// Pre-scale from the reduced input absmax: max(absmax / 1024, 1e-6) keeps every butterfly input |v| <= 1024.
__attribute__((always_inline)) static inline float stq_w2_pre_scale(float absmax_in) {
  return max(absmax_in / STQ_W2_PRE_MAX, STQ_W2_SC_FLOOR);
}

// Per-row FP16-safe pre-rotation over K_H128 blocks by 4 SGs: sc = max(absmax_in / 1024, 1e-6) with
// absmax_in = max |x * suh|, o[k] = half(H128(x * suh / sc)[k]) (|o| <= 11585). Non-finite row: o = 0, sc = NaN.
// One TG barrier for the absmax reduction (no MMA loop here). The caller barriers before `red` is reused.
template<uint K_H128>
__attribute__((always_inline)) static inline float stq_w2_row_pre(
    const device float4* x4, const device half4* su4, device half4* o4,
    threadgroup float* red, uint sg, ushort lane) {
  float amax = 0.0f;
  for (uint bk = sg; bk < K_H128; bk += 4u) {
    const uint q = bk * 32u + uint(lane);
    amax = max(amax, stq_w2_inmax4(x4[q] * float4(su4[q])));
  }
  amax = simd_max(amax);
  if (lane == 0u) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float all = max(max(red[0], red[1]), max(red[2], red[3]));
  if (!isfinite(all)) {
    for (uint bk = sg; bk < K_H128; bk += 4u) o4[bk * 32u + uint(lane)] = half4(0.0h);
    return NAN;
  }
  const float sc = stq_w2_pre_scale(all);
  const float inv = 1.0f / sc;
  for (uint bk = sg; bk < K_H128; bk += 4u) {
    const uint q = bk * 32u + uint(lane);
    const float4 v = stq_h128_simd((x4[q] * float4(su4[q])) * inv, lane);
    o4[q] = half4(clamp(v, -STQ_W2_HALF_MAX, STQ_W2_HALF_MAX));
  }
  return sc;
}

// Store one 8x8 FP32 accumulator (rows = out cols, cols = tokens) into token-major TG smem [16][128].
__attribute__((always_inline)) static inline void stq_w2_acc_st(
    threadgroup float* sm, simdgroup_matrix<float, 8, 8> a, uint tok0, uint col, ushort fn) {
  sm[(tok0 + uint(fn)) * 128u + col] = a.thread_elements()[0];
  sm[(tok0 + uint(fn) + 1u) * 128u + col] = a.thread_elements()[1];
}

// Validated tile header shared by the Wave 2 MoE kernels (returns 0 when the TG has no work).
__attribute__((always_inline)) static inline uint stq_w2_tile_cnt(
    device const StqMoeTile* tiles, device const uint* n_tasks_buf, uint ti, thread StqMoeTile& tile) {
  const uint n_tiles = min(n_tasks_buf[0], STQ_MOE_PF_MAX_TILES);
  if (ti >= n_tiles) return 0u;
  tile = tiles[ti];
  if (tile.eid >= STQ_NUM_EXPERTS || tile.count == 0u || tile.count > 16u || tile.start >= STQ_PF_MAX_SLOTS) return 0u;
  return min(tile.count, STQ_PF_MAX_SLOTS - tile.start);
}

"#,
    );
}

fn emit_w2_moe_pre(s: &mut String) {
    s.push_str(
        r#"// Wave 2 sorted gate/up input pre-rotation: xh[pass][p][D] = half(H128(x[slot / TOPK] * suh_pass / sc)), p = tile.start + r.
// Grid: indirect `stq_ia_edn` = (D_H128, n_tiles, 1) x 128 threads. TG x strides rows r = x, x + grid_x, ... < cnt,
// so every row of a 16-slot tile is prepared for any D (D_H128 = 8 at D = 1024).
kernel void k_stq_moe_h128_pre_gu(
    device const half* suh_gu [[buffer(0)]],
    device const StqExpertMeta* em_g [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device half* xh [[buffer(3)]],
    device float* xsc [[buffer(4)]],
    device const StqMoeTile* tiles [[buffer(5)]],
    device const uint* slot_list [[buffer(6)]],
    device const uint* n_tasks_buf [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tgn [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  StqMoeTile tile;
  const uint cnt = stq_w2_tile_cnt(tiles, n_tasks_buf, tgp.y, tile);
  if (cnt == 0u) return;
  const StqExpertMeta em = em_g[tile.eid];
  threadgroup float red[4];
  for (uint r = tgp.x; r < cnt; r += tgn.x) {
    const uint p = tile.start + r;
    const uint slot = min(slot_list[p], STQ_PF_MAX_SLOTS - 1u);
    const device float4* x4 = (const device float4*)(x + (slot / STQ_TOPK) * STQ_D);
    for (uint pass = 0u; pass < 2u; pass++) {
      const device half4* su4 = (const device half4*)(suh_gu + em.suh_off + pass * STQ_D);
      device half4* o4 = (device half4*)(xh + (ulong(pass) * STQ_W2_XH_ROWS + p) * STQ_D);
      const float sc = stq_w2_row_pre<STQ_D_H128>(x4, su4, o4, red, sg, lane);
      if (sg == 0u && lane == 0u) xsc[pass * STQ_W2_XH_ROWS + p] = sc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Wave 2 sorted down_proj input pre-rotation: xh[p][I] = half(H128(act[slot] * suh_dn / sc)).
// Grid: indirect `stq_ia_edn` = (D_H128, n_tiles, 1) x 128 threads; TG x strides rows like `k_stq_moe_h128_pre_gu`.
kernel void k_stq_moe_h128_pre_dn(
    device const half* suh_dn [[buffer(0)]],
    device const StqExpertMeta* em_d [[buffer(1)]],
    device const float* act [[buffer(2)]],
    device half* xh [[buffer(3)]],
    device float* xsc [[buffer(4)]],
    device const StqMoeTile* tiles [[buffer(5)]],
    device const uint* slot_list [[buffer(6)]],
    device const uint* n_tasks_buf [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tgn [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  StqMoeTile tile;
  const uint cnt = stq_w2_tile_cnt(tiles, n_tasks_buf, tgp.y, tile);
  if (cnt == 0u) return;
  const StqExpertMeta em = em_d[tile.eid];
  threadgroup float red[4];
  const device half4* su4 = (const device half4*)(suh_dn + em.suh_off);
  for (uint r = tgp.x; r < cnt; r += tgn.x) {
    const uint p = tile.start + r;
    const uint slot = min(slot_list[p], STQ_PF_MAX_SLOTS - 1u);
    const device float4* x4 = (const device float4*)(act + slot * STQ_I);
    device half4* o4 = (device half4*)(xh + ulong(p) * STQ_I);
    const float sc = stq_w2_row_pre<STQ_I_H128>(x4, su4, o4, red, sg, lane);
    if (sg == 0u && lane == 0u) xsc[p] = sc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

"#,
    );
}

fn emit_w2_moe_loop(s: &mut String) {
    s.push_str(
        r#"// Zero-barrier grouped-expert K-loop: SG `sg` owns output tiles (blk * 8 + 2 * sg + ct), ct in {0, 1}.
// acc[ct * 4 + hf * 2 + tb]: hf = 8-row half of the 16-col tile, tb = token block (rows 0-7 / 8-15 of the tile).
// B fragments load straight from the sorted FP16 rows (transpose load: b(k, tok) = xb[tok * K + k]).
template<uint N, uint OT, uint K>
__attribute__((always_inline)) static inline void stq_w2_moe_mma(
    const device ushort* trellis_u16, ulong tr_base, const device half* xb,
    uint blk, uint sg, uint g, bool has_hi, thread simdgroup_matrix<float, 8, 8>* acc) {
  constexpr uint PACKED_W = N >> 1u;
  constexpr uint ROW_STRIDE_W = OT * PACKED_W;
  const device uint* wp = (const device uint*)(trellis_u16 + tr_base) + (blk * 8u + sg * 2u) * PACKED_W;
  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 2u; u++) {
      const uint kk = k0 + u * 16u;
      simdgroup_matrix<half, 8, 8> b00, b01, b10, b11;
      simdgroup_load(b00, xb + kk, K, ulong2(0, 0), true);
      simdgroup_load(b01, xb + kk + 8u, K, ulong2(0, 0), true);
      simdgroup_load(b10, xb + 8u * K + kk, K, ulong2(0, 0), true);
      simdgroup_load(b11, xb + 8u * K + kk + 8u, K, ulong2(0, 0), true);
      #pragma clang loop unroll(full)
      for (uint ct = 0u; ct < 2u; ct++) {
        half2 p0, p1, p2, p3;
        stq_smat_tile_n<N>(wp + ct * PACKED_W, g, p0, p1, p2, p3);
        simdgroup_matrix<half, 8, 8> a00 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
        simdgroup_matrix<half, 8, 8> a01 = a00, a10 = a00, a11 = a00;
        a00.thread_elements()[0] = p0.x; a00.thread_elements()[1] = p0.y;
        a01.thread_elements()[0] = p1.x; a01.thread_elements()[1] = p1.y;
        a10.thread_elements()[0] = p2.x; a10.thread_elements()[1] = p2.y;
        a11.thread_elements()[0] = p3.x; a11.thread_elements()[1] = p3.y;
        simdgroup_multiply_accumulate(acc[ct * 4u + 0u], a00, b00, acc[ct * 4u + 0u]);
        simdgroup_multiply_accumulate(acc[ct * 4u + 0u], a01, b01, acc[ct * 4u + 0u]);
        simdgroup_multiply_accumulate(acc[ct * 4u + 2u], a10, b00, acc[ct * 4u + 2u]);
        simdgroup_multiply_accumulate(acc[ct * 4u + 2u], a11, b01, acc[ct * 4u + 2u]);
        if (has_hi) {
          simdgroup_multiply_accumulate(acc[ct * 4u + 1u], a00, b10, acc[ct * 4u + 1u]);
          simdgroup_multiply_accumulate(acc[ct * 4u + 1u], a01, b11, acc[ct * 4u + 1u]);
          simdgroup_multiply_accumulate(acc[ct * 4u + 3u], a10, b10, acc[ct * 4u + 3u]);
          simdgroup_multiply_accumulate(acc[ct * 4u + 3u], a11, b11, acc[ct * 4u + 3u]);
        }
      }
      wp += ROW_STRIDE_W;
    }
  }
}

// Spill the 8 accumulators of SG `sg` into token-major TG smem [16][128] (one barrier, after the K-loop).
__attribute__((always_inline)) static inline void stq_w2_moe_spill(
    threadgroup float* sm, thread simdgroup_matrix<float, 8, 8>* acc, uint sg, ushort fm, ushort fn) {
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 8u; i++) {
    const uint ct = i >> 2u, hf = (i >> 1u) & 1u, tb = i & 1u;
    stq_w2_acc_st(sm, acc[i], tb * 8u, sg * 32u + ct * 16u + hf * 8u + uint(fm), fn);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

"#,
    );
}

fn emit_w2_moe_mma(s: &mut String, gate_up: bool) {
    let (name, tr, sv, em, xin, out, grid, extra_tg) = if gate_up {
        (
            "k_stq_egu_mma_h",
            "trellis_gu",
            "svh_gu",
            "em_g",
            "xh_gu",
            "gu",
            "indirect `stq_ia_egu` = (I_H128, n_tiles, 2)",
            "  const uint pass = tgp.z;\n  if (pass >= 2u) return;\n",
        )
    } else {
        (
            "k_stq_edn_mma_h",
            "trellis_dn",
            "svh_dn",
            "em_d",
            "xh_dn",
            "pd",
            "indirect `stq_ia_edn` = (D_H128, n_tiles, 1)",
            "  const uint pass = 0u;\n",
        )
    };
    let n_blk = if gate_up { "STQ_I_H128" } else { "STQ_D_H128" };
    writeln!(
        s,
        r#"// Wave 2 zero-barrier grouped-expert MMA ({name}). Grid: {grid} x 128 threads (4 SGs x 32 cols).
kernel void {name}(
    device const ushort* {tr} [[buffer(0)]],
    device const half* {sv} [[buffer(1)]],
    device const StqExpertMeta* {em} [[buffer(2)]],
    device const half* {xin} [[buffer(3)]],
    device const float* xsc [[buffer(4)]],
    device float* {out} [[buffer(5)]],
    device const StqMoeTile* tiles [[buffer(6)]],
    device const uint* slot_list [[buffer(7)]],
    device const uint* n_tasks_buf [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint blk = tgp.x;
{extra_tg}  if (blk >= {n_blk}) return;
  StqMoeTile tile;
  const uint cnt = stq_w2_tile_cnt(tiles, n_tasks_buf, tgp.y, tile);
  if (cnt == 0u) return;
  const StqExpertMeta em = {em}[tile.eid];
  const uint rate_n = uint(em.rate_n);
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  const bool has_hi = (cnt > 8u);
  simdgroup_matrix<float, 8, 8> acc[8];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 8u; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"#
    )
    .unwrap();
    if gate_up {
        s.push_str(
            "  const device half* xb = xh_gu + (ulong(pass) * STQ_W2_XH_ROWS + tile.start) * STQ_D;\n  switch (rate_n) {\n",
        );
        for n in STQ_RATES {
            writeln!(s, "    case {n}u: stq_w2_moe_mma<{n}u, STQ_OT_I, STQ_D>(trellis_gu, em.trellis_u16_off + ((pass != 0u) ? (ulong(STQ_GU_TILES) * {n}ul) : 0ul), xb, blk, sg, g, has_hi, acc); break;").unwrap();
        }
    } else {
        s.push_str(
            "  const device half* xb = xh_dn + ulong(tile.start) * STQ_I;\n  switch (rate_n) {\n",
        );
        for n in STQ_RATES {
            writeln!(s, "    case {n}u: stq_w2_moe_mma<{n}u, STQ_IT_D, STQ_I>(trellis_dn, em.trellis_u16_off, xb, blk, sg, g, has_hi, acc); break;").unwrap();
        }
    }
    let (svh_p, ob) = if gate_up {
        (
            "svh_gu + em.svh_off + pass * STQ_I + col0",
            "(slot * 2u + pass) * STQ_I + col0",
        )
    } else {
        (
            "svh_dn + em.svh_off + col0",
            "((slot / STQ_TOPK) * (STQ_TOPK + 1u) + slot % STQ_TOPK) * STQ_D + col0",
        )
    };
    writeln!(
        s,
        r#"    default: break;
  }}
  threadgroup float sm[16 * 128];
  stq_w2_moe_spill(sm, acc, sg, fm, fn);
  const uint col0 = blk * 128u;
  const device half* svh_p = {svh_p};
  for (uint t = sg; t < cnt; t += 4u) {{
    const float rsc = xsc[pass * STQ_W2_XH_ROWS + tile.start + t];
    // Apply row_scale AFTER normalized H128 so large pre-scaled rows (e.g. 1e37) never overflow the
    // unnormalized FP32 butterfly (R2-M1). `sm * 4096` stays well within FP32 because A was pre-scaled.
    const float4 v = float4(sm[t * 128u + lane], sm[t * 128u + lane + 32u], sm[t * 128u + lane + 64u], sm[t * 128u + lane + 96u]) * 4096.0f;
    const float4 h = stq_h128_simd(v, lane) * rsc;
    const uint slot = min(slot_list[tile.start + t], STQ_PF_MAX_SLOTS - 1u);
    const uint ob = {ob};
    {out}[ob + lane] = h.x * float(svh_p[lane]);
    {out}[ob + lane + 32u] = h.y * float(svh_p[lane + 32u]);
    {out}[ob + lane + 64u] = h.z * float(svh_p[lane + 64u]);
    {out}[ob + lane + 96u] = h.w * float(svh_p[lane + 96u]);
  }}
}}
"#
    )
    .unwrap();
}

fn emit_w2_k6(s: &mut String) {
    s.push_str(K6_W2_SRC);
}

const K6_W2_SRC: &str = r#"// Wave 2 K6 un-rotated input `x * suh` for one 128-block (same addressing as `k_stq_h128_pre_pf`, incl. K-sliced).
__attribute__((always_inline)) static inline float4 stq_w2_k6_in(
    const device float* x, const device half* suh, uint t, uint bk, uint M, uint x_stride, uint ksliced, ushort lane) {
  const uint base = bk * 128u;
  float4 xv;
  if (ksliced == 0u) {
    xv = ((const device float4*)(x + t * x_stride + base))[lane];
  } else {
    xv = ((const device float4*)(x + ((base >> 10u) * M + t) * 1024u + (base & 1023u)))[lane];
  }
  return xv * float4(((const device half4*)(suh + base))[lane]);
}

// Wave 2 K6 FP16-safe input prep: sc[t] = max(absmax_in / 1024, 1e-6) with absmax_in = max |x[t] * suh|, then
// xo[t][k] = half(H128(x[t] * suh / sc[t])[k]) (|xo| <= 11585). Non-finite row: xo = 0, sc = NaN.
// cfg = (K, M, x_stride, x_ksliced). Grid: (M, 1, 1) x 256 threads (8 SGs stride the K / 128 blocks of one row).
kernel void k_stq_k6_h128_pre(
    device const float* x [[buffer(0)]],
    device const half* suh [[buffer(1)]],
    device half* xo [[buffer(2)]],
    device float* xsc [[buffer(3)]],
    constant uint4& cfg [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint K = cfg.x, M = cfg.y, x_stride = cfg.z, ksliced = cfg.w;
  const uint t = tg;
  if (t >= M) return;
  const uint nb = K / 128u;
  threadgroup float red[8];
  float amax = 0.0f;
  for (uint bk = sg; bk < nb; bk += 8u) {
    amax = max(amax, stq_w2_inmax4(stq_w2_k6_in(x, suh, t, bk, M, x_stride, ksliced, lane)));
  }
  amax = simd_max(amax);
  if (lane == 0u) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float all = red[0];
  for (uint i = 1u; i < 8u; i++) all = max(all, red[i]);
  if (!isfinite(all)) {
    for (uint bk = sg; bk < nb; bk += 8u) ((device half4*)(xo + t * K + bk * 128u))[lane] = half4(0.0h);
    if (sg == 0u && lane == 0u) xsc[t] = NAN;
    return;
  }
  const float sc = stq_w2_pre_scale(all);
  const float inv = 1.0f / sc;
  for (uint bk = sg; bk < nb; bk += 8u) {
    const float4 v = stq_h128_simd(stq_w2_k6_in(x, suh, t, bk, M, x_stride, ksliced, lane) * inv, lane);
    ((device half4*)(xo + t * K + bk * 128u))[lane] = half4(clamp(v, -STQ_W2_HALF_MAX, STQ_W2_HALF_MAX));
  }
  if (sg == 0u && lane == 0u) xsc[t] = sc;
}

// Wave 2 unpack-once K6 (N=96) decode of output tiles [ot0, ot0 + n_ot) into row-major FP16 w[out][K] (unscaled
// codebook halves, exactly the fragments `k_stq_k6_mma_pf` feeds its MMA). dims = (IT, OT, ot0, n_ot).
// Grid: (ceil(n_ot / 8), IT, 1) x 256 threads (1 SG = one 16x16 tile).
kernel void k_stq_k6_unpack_f16(
    device const uint* trellis [[buffer(0)]],
    device half* w [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint IT = dims.x, OT = dims.y, ot0 = dims.z, n_ot = dims.w;
  const uint it = tgp.y, otl = tgp.x * 8u + sg;
  if (it >= IT || otl >= n_ot || ot0 + otl >= OT) return;
  const uint K = IT * 16u;
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  half2 p0, p1, p2, p3;
  stq_smat_k6_tile(trellis + (it * OT + ot0 + otl) * 48u, g, p0, p1, p2, p3);
  device half* wt = w + (otl * 16u) * K + it * 16u;
  *((device half2*)(wt + uint(fm) * K + uint(fn))) = p0;
  *((device half2*)(wt + uint(fm) * K + 8u + uint(fn))) = p1;
  *((device half2*)(wt + (8u + uint(fm)) * K + uint(fn))) = p2;
  *((device half2*)(wt + (8u + uint(fm)) * K + 8u + uint(fn))) = p3;
}

// Wave 2 unpack-once K6 GEMM: y[t][col] = svh[col] * sc[t] * H128_128(4096 * sum_k xh[t][k] * w[col][k]).
// dims = (K, M, y_stride, n_cols); opts = (y_col_off + n0, n0, 0, 0). xh rows are padded to a multiple of 64.
// Grid: (n_cols / 128, ceil(M / 64), 1) x 256 threads (8 SGs = 2 x 32 tokens x 4 x 32 cols), zero-barrier K-loop.
kernel void k_stq_k6_gemm_f16(
    device const half* w [[buffer(0)]],
    device const half* xh [[buffer(1)]],
    device const float* xsc [[buffer(2)]],
    device const half* svh [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& opts [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint K = dims.x, M = dims.y, y_stride = dims.z, n_cols = dims.w;
  const uint col0 = tgp.x * 128u, m0 = tgp.y * 64u;
  if (col0 >= n_cols || m0 >= M) return;
  const uint ti = sg >> 2u, oj = sg & 3u;
  const device half* xa = xh + (m0 + ti * 32u) * K;
  const device half* wb = w + (col0 + oj * 32u) * K;
  simdgroup_matrix<float, 8, 8> c[16];
  #pragma clang loop unroll(full)
  for (uint q = 0u; q < 16u; q++) c[q] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint k0 = 0u; k0 < K; k0 += 8u) {
    simdgroup_matrix<half, 8, 8> a[4], b[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; i++) {
      simdgroup_load(a[i], xa + i * 8u * K + k0, K);
      simdgroup_load(b[i], wb + i * 8u * K + k0, K, ulong2(0, 0), true);
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; i++) {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; j++) {
        simdgroup_multiply_accumulate(c[i * 4u + j], a[i], b[j], c[i * 4u + j]);
      }
    }
  }
  threadgroup float sm[32 * 128];
  const device half* sv = svh + opts.y + col0;
  for (uint pass = 0u; pass < 2u; pass++) {
    if (ti == pass) {
      #pragma clang loop unroll(full)
      for (uint q = 0u; q < 16u; q++) {
        simdgroup_store(c[q], sm + (q >> 2u) * 8u * 128u + oj * 32u + (q & 3u) * 8u, 128);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rr = 0u; rr < 4u; rr++) {
      const uint r = sg * 4u + rr;
      const uint t = m0 + pass * 32u + r;
      if (t < M) {
        // Restore row_scale AFTER normalized H128 so large scales never overflow the FP32 butterfly (R2-M1).
        const float4 v = float4(sm[r * 128u + lane], sm[r * 128u + lane + 32u], sm[r * 128u + lane + 64u], sm[r * 128u + lane + 96u]) * 4096.0f;
        const float4 h = stq_h128_simd(v, lane) * xsc[t];
        const uint ob = t * y_stride + opts.x + col0;
        y[ob + lane] = h.x * float(sv[lane]);
        y[ob + lane + 32u] = h.y * float(sv[lane + 32u]);
        y[ob + lane + 64u] = h.z * float(sv[lane + 64u]);
        y[ob + lane + 96u] = h.w * float(sv[lane + 96u]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

"#;
