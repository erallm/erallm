//! ADR-0003 Metal Wave 6E-2 kernel sources shared by the opt-in libraries (`stq.metal` stays byte-identical).
//!
//! - `MOE_WRITE_W6_SRC` (`wave6a.metal`): `k_moe_write_w6`, column-major. `a + sig(g) * part[TOPK][i]` depends only on
//!   the column `i`, so one thread reads `part[0..=TOPK][i]` once and updates all `STQ_HC` streams (4x fewer `part`
//!   reads at HC = 4). With `M >= 64` one TG per token computes `dot(sgw, x)` once instead of `STQ_H / 256` times.
//! - `W6E_READERS_SRC` (`wave6d_smat.metal`): rate-specialized lane decoders `stq_w6e_cw8<N>` that return the 8 raw
//!   16-bit codeword windows of lane `g`. After the `0x7FFF` window mask of `stq_unscaled_n<N>` they equal
//!   `stq_word_at<stq_lane_sh(N, j)>(stq_lane_read<N>(words, g))` for every `g`, `j` (CPU-checked in `tests_wave6e`).

/// Token rows from which `k_moe_write_w6` uses one TG per token (grid x = 1).
pub const W6E_MOE_WRITE_ONE_TG_M: usize = 64;

/// Grid x of `k_moe_write_w6` for model width `d` at `mt` rows: `1` for `mt >= 64`, else `ceil((d / 4) / 256)`.
pub fn w6e_moe_write_grid_x(d: usize, mt: usize) -> usize {
    if mt >= W6E_MOE_WRITE_ONE_TG_M {
        1
    } else {
        d.div_ceil(4).div_ceil(256)
    }
}

/// Wave 6A / 6K-1 combine: vectorized `float4` column-major combine (`STQ_D % 4 == 0`, bindings 0..7 unchanged) with
/// exact scalar `sgw * x` per-lane gate dot order. Slots with `eid >= ne` are skipped before `pd` is read.
pub(super) const MOE_WRITE_W6_SRC: &str = r#"
// Wave 6A / 6K-1 vectorized expert combine + shared-expert gate + HC write. Grid: (gx, M) x 256 threads.
// part = pd [(TOPK + 1)][D] per row (slot TOPK = shared down), ew / eid [TOPK] per row. STQ_D % 128 == 0 -> D4 = STQ_D / 4.
kernel void k_moe_write_w6(
    device const float* part [[buffer(0)]],
    device const float* ew [[buffer(1)]],
    device const ushort* sgw [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device const float* inj [[buffer(4)]],
    device float* h [[buffer(5)]],
    device const uint* eid [[buffer(6)]],
    constant uint4& cfg [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tgn [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint D4 = STQ_D >> 2u;
  threadgroup float red[8];
  const uint t = tgp.y, ne = min(cfg.x, STQ_NUM_EXPERTS);
  part += ulong(t) * (STQ_TOPK + 1u) * STQ_D;
  ew += ulong(t) * STQ_TOPK;
  eid += ulong(t) * STQ_TOPK;
  x += ulong(t) * STQ_D;
  inj += ulong(t) * STQ_HC;
  h += ulong(t) * STQ_H;
  float d = 0.0f;
  for (uint i = tid; i < STQ_D; i += 256u) d += as_type<float>(uint(sgw[i]) << 16) * x[i];
  d = simd_sum(d);
  if (lane == 0u) red[sg] = d;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g = 0.0f;
  for (uint k = 0u; k < 8u; k++) g += red[k];
  const float sg_val = 1.0f / (1.0f + exp(-g));
  float inj_r[STQ_HC];
  float ew_r[STQ_TOPK];
  bool ok_r[STQ_TOPK];
  #pragma clang loop unroll(full)
  for (uint s = 0u; s < STQ_HC; s++) inj_r[s] = inj[s];
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < STQ_TOPK; k++) {
    ok_r[k] = eid[k] < ne;
    ew_r[k] = ew[k];
  }
  const device float4* part4 = (const device float4*)part;
  device float4* h4 = (device float4*)h;
  for (uint i4 = tgp.x * 256u + tid; i4 < D4; i4 += tgn.x * 256u) {
    float4 a = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < STQ_TOPK; k++) {
      if (ok_r[k]) a += part4[k * D4 + i4] * ew_r[k];
    }
    const float4 val = a + sg_val * part4[STQ_TOPK * D4 + i4];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < STQ_HC; s++) h4[s * D4 + i4] += val * inj_r[s];
  }
}
"#;

/// Wave 6K-1 `wave6a.metal` prefill kernels (`stq.metal` stays 100% byte-identical):
/// - `k_stq_moe_act_pre_dn_w6`: fused SwiGLU + row-scale + H128 down pre-rotation from contiguous sorted `gu`.
/// - `k_rtr_bf16_h16_w6`: FP16 `simdgroup_half8x8 -> FP32` BF16 router GEMM (`64x64x32`, `mem_2f32b23a`).
/// - `k_stq_sact_w6`: flat vectorized `float4` shared-expert SwiGLU (1 dispatch instead of `M * ceil(SH_I/256)`).
pub(super) const WAVE6K1_W6A_SRC: &str = r#"
// Wave 6K-1 fused MoE SwiGLU + down_proj H128 pre-rotation from contiguous tile-sorted `gu[pass][p][I]` (stride slot_cap).
// Eliminates `k_stq_egu_act_pf` and random `gu`/`act` scatter/gather. Single-pass register-resident for STQ_I_H128 <= 8.
// w6 = (xh_rows, slot_cap, tile_rows, 0). Grid: indirect ia_edn = (D_H128, n_tiles, 1) x 128 threads (4 SGs).
kernel void k_stq_moe_act_pre_dn_w6(
    device const half* suh_dn [[buffer(0)]],
    device const StqExpertMeta* em_d [[buffer(1)]],
    device const float* gu [[buffer(2)]],
    device half* xh [[buffer(3)]],
    device float* xsc [[buffer(4)]],
    device const StqMoeTile* tiles [[buffer(5)]],
    device const uint* n_tiles_buf [[buffer(6)]],
    constant uint4& w6 [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tgn [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint slot_cap = min(w6.y, STQ_W6_MAX_SLOTS);
  const uint tile_lim = stq_w6_tile_rows(w6.z);
  StqMoeTile tile;
  const uint cnt = stq_w6_tile_cnt(tiles, n_tiles_buf, tgp.y, slot_cap, tile_lim, tile);
  if (cnt == 0u) return;
  const StqExpertMeta em = em_d[tile.eid];
  threadgroup float red[4];
  const device half4* su4 = (const device half4*)(suh_dn + ulong(em.suh_off));
  for (uint r = tgp.x; r < cnt; r += tgn.x) {
    const uint p = tile.start + r;
    const device float4* g4 = (const device float4*)(gu + ulong(p) * STQ_I);
    const device float4* u4 = (const device float4*)(gu + (ulong(slot_cap) + ulong(p)) * STQ_I);
    device half4* o4 = (device half4*)(xh + ulong(p) * STQ_I);
    if (STQ_I_H128 <= 8u) {
      float4 reg[2];
      float amax = 0.0f;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 2u; ++j) {
        const uint bk = sg + j * 4u;
        if (bk < STQ_I_H128) {
          const uint q = bk * 32u + uint(lane);
          const float4 gv = g4[q];
          const float4 uv = u4[q];
          const float4 act = (gv / (1.0f + exp(-gv))) * uv;
          reg[j] = act * float4(su4[q]);
          amax = max(amax, stq_w2_inmax4(reg[j]));
        }
      }
      amax = simd_max(amax);
      if (lane == 0u) red[sg] = amax;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float all = max(max(red[0], red[1]), max(red[2], red[3]));
      if (!isfinite(all)) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
          const uint bk = sg + j * 4u;
          if (bk < STQ_I_H128) o4[bk * 32u + uint(lane)] = half4(0.0h);
        }
        if (sg == 0u && lane == 0u) xsc[p] = NAN;
      } else {
        const float sc = stq_w2_pre_scale(all);
        const float inv = 1.0f / sc;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
          const uint bk = sg + j * 4u;
          if (bk < STQ_I_H128) {
            const uint q = bk * 32u + uint(lane);
            const float4 v = stq_h128_simd(reg[j] * inv, lane);
            o4[q] = half4(clamp(v, -STQ_W2_HALF_MAX, STQ_W2_HALF_MAX));
          }
        }
        if (sg == 0u && lane == 0u) xsc[p] = sc;
      }
    } else {
      float amax = 0.0f;
      for (uint bk = sg; bk < STQ_I_H128; bk += 4u) {
        const uint q = bk * 32u + uint(lane);
        const float4 gv = g4[q];
        const float4 act = (gv / (1.0f + exp(-gv))) * u4[q];
        amax = max(amax, stq_w2_inmax4(act * float4(su4[q])));
      }
      amax = simd_max(amax);
      if (lane == 0u) red[sg] = amax;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float all = max(max(red[0], red[1]), max(red[2], red[3]));
      if (!isfinite(all)) {
        for (uint bk = sg; bk < STQ_I_H128; bk += 4u) o4[bk * 32u + uint(lane)] = half4(0.0h);
        if (sg == 0u && lane == 0u) xsc[p] = NAN;
      } else {
        const float sc = stq_w2_pre_scale(all);
        const float inv = 1.0f / sc;
        for (uint bk = sg; bk < STQ_I_H128; bk += 4u) {
          const uint q = bk * 32u + uint(lane);
          const float4 gv = g4[q];
          const float4 act = (gv / (1.0f + exp(-gv))) * u4[q];
          const float4 v = stq_h128_simd((act * float4(su4[q])) * inv, lane);
          o4[q] = half4(clamp(v, -STQ_W2_HALF_MAX, STQ_W2_HALF_MAX));
        }
        if (sg == 0u && lane == 0u) xsc[p] = sc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Wave 6K-1 BF16 router FP16 simdgroup_half8x8 -> FP32 GEMM (64x128x32, 8 SGs = 256 thr, 13824 B TGSM).
// cfg = (rsh_stride, m_act, 0, 0). Grid: (ceil(STQ_NUM_EXPERTS / 128), ceil(m_act / 64), 1) x 256 threads.
// 128-wide N tile halves redundant x DRAM reads vs 64-wide; branchless clamped K-loop loads.
// Finite-range FP16 MMA contract (mem_2f32b23a): requires finite x and BF16 W with |x| <= 32768 and |W| <= 32768;
// zero synthetic scalar fallback.
kernel void k_rtr_bf16_h16_w6(
    device const ushort* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* rs [[buffer(2)]],
    constant uint4& cfg [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint rsh_stride = cfg.x, m_act = cfg.y;
  const uint r0 = tgp.x * 128u, m0 = tgp.y * 64u;
  if (r0 >= STQ_NUM_EXPERTS || m0 >= m_act) return;
  threadgroup half ws[128 * 36];
  threadgroup half xs[64 * 36];
  simdgroup_matrix<float, 8, 8> C[4][4];
  #pragma clang loop unroll(full)
  for (uint mb = 0u; mb < 4u; ++mb) {
    #pragma clang loop unroll(full)
    for (uint nb = 0u; nb < 4u; ++nb) C[mb][nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  const uint row_l = tid >> 2u, col8 = (tid & 3u) * 8u;
  const uint r_load0 = min(r0 + row_l, STQ_NUM_EXPERTS - 1u);
  const uint r_load1 = min(r0 + row_l + 64u, STQ_NUM_EXPERTS - 1u);
  const uint t_load = min(m0 + row_l, m_act - 1u);
  const device ushort* w_base0 = W + ulong(r_load0) * ulong(STQ_D) + ulong(col8);
  const device ushort* w_base1 = W + ulong(r_load1) * ulong(STQ_D) + ulong(col8);
  const device float* x_base = x + ulong(t_load) * ulong(STQ_D) + ulong(col8);
  threadgroup half* wd0 = ws + row_l * 36u + col8;
  threadgroup half* wd1 = ws + (row_l + 64u) * 36u + col8;
  threadgroup half* xd = xs + row_l * 36u + col8;
  const uint sg_m = sg >> 2u, sg_n = sg & 3u;
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
  for (uint k0 = 0u; k0 < STQ_D; k0 += 32u) {
    const device ushort4* wp0 = (const device ushort4*)(w_base0 + ulong(k0));
    *(threadgroup half4*)(wd0)      = half4(as_type<float4>(uint4(wp0[0]) << 16u));
    *(threadgroup half4*)(wd0 + 4u) = half4(as_type<float4>(uint4(wp0[1]) << 16u));
    const device ushort4* wp1 = (const device ushort4*)(w_base1 + ulong(k0));
    *(threadgroup half4*)(wd1)      = half4(as_type<float4>(uint4(wp1[0]) << 16u));
    *(threadgroup half4*)(wd1 + 4u) = half4(as_type<float4>(uint4(wp1[1]) << 16u));
    const device float4* xp = (const device float4*)(x_base + ulong(k0));
    *(threadgroup half4*)(xd)      = half4(xp[0]);
    *(threadgroup half4*)(xd + 4u) = half4(xp[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k8 = 0u; k8 < 4u; ++k8) {
      simdgroup_matrix<half, 8, 8> b[4];
      #pragma clang loop unroll(full)
      for (uint nb = 0u; nb < 4u; ++nb) {
        simdgroup_load(b[nb], ws + (sg_n * 32u + nb * 8u) * 36u + k8 * 8u, 36ul, ulong2(0), true);
      }
      #pragma clang loop unroll(full)
      for (uint mb = 0u; mb < 4u; ++mb) {
        simdgroup_matrix<half, 8, 8> a;
        simdgroup_load(a, xs + (sg_m * 32u + mb * 8u) * 36u + k8 * 8u, 36ul, ulong2(0), false);
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 4u; ++nb) {
          simdgroup_multiply_accumulate(C[mb][nb], a, b[nb], C[mb][nb]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma clang loop unroll(full)
  for (uint mb = 0u; mb < 4u; ++mb) {
    const uint rr = m0 + sg_m * 32u + mb * 8u + fm;
    if (rr < m_act) {
      const ulong rb = ulong(rr) * ulong(rsh_stride);
      #pragma clang loop unroll(full)
      for (uint nb = 0u; nb < 4u; ++nb) {
        const uint cc = r0 + sg_n * 32u + nb * 8u + fn;
        if (cc < STQ_NUM_EXPERTS) rs[rb + ulong(cc)] = C[mb][nb].thread_elements()[0];
        if (cc + 1u < STQ_NUM_EXPERTS) rs[rb + ulong(cc + 1u)] = C[mb][nb].thread_elements()[1];
      }
    }
  }
}

// Wave 6K-1 flat vectorized float4 shared-expert SwiGLU (0-ULP bit-identical to `k_stq_sact`).
// cfg = (rsh_stride, m_act, 0, 0). Grid: (ceil(m_act * (STQ_SH_I / 4) / 256), 1, 1) x 256 threads.
kernel void k_stq_sact_w6(
    device const float* sgu [[buffer(0)]],
    device float* sact [[buffer(1)]],
    constant uint4& cfg [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  constexpr uint SH4 = STQ_SH_I >> 2u;
  const uint rsh_stride = cfg.x, m_act = cfg.y;
  const ulong idx4 = ulong(gid);
  if (idx4 >= ulong(m_act) * ulong(SH4)) return;
  const uint t = uint(idx4 / ulong(SH4));
  const uint c4 = uint(idx4 - ulong(t) * ulong(SH4));
  const ulong gb = ulong(t) * ulong(rsh_stride) + ulong(c4) * 4ul;
  const float4 g = *(const device float4*)(sgu + gb);
  const float4 u = *(const device float4*)(sgu + gb + ulong(STQ_SH_I));
  ((device float4*)sact)[idx4] = (g / (1.0f + exp(-g))) * u;
}
"#;

/// Rates with a `stq_w6e_tile<N>` fast decoder (the Qwen4-35B MoE hot rates plus K6).
pub const W6E_FAST_RATES: [usize; 5] = [48, 56, 64, 80, 96];

/// Fast lane decoders (`wave6d_smat.metal`, after `stq_lane_read_k6_bl`).
pub(super) fn wave6h_readers() -> String {
    W6E_READERS_SRC.replace(
        "if (N == 64u) {",
        r#"if (N == 32u) {
    const uint last = g >> 1u;
    const uint shift = ((g & 1u) ^ 1u) << 4u;
    x = stq_w6e_funnel(words[last], words[(last + 15u) & 15u], shift);
    y = 0u;
  } else if (N == 64u) {"#,
    )
}

pub(super) const W6E_READERS_SRC: &str = r#"
// Branchless 32-bit funnel: low word of (early:late) >> s for s in [0, 32); s == 0 returns late (no select).
__attribute__((always_inline)) static inline uint stq_w6e_funnel(uint late, uint early, uint s) {
  return (late >> s) | ((early << 1u) << (31u - s));
}

// Codeword window ending SH bits into the lane's 64-bit window (y:x), valid in bits [0, 15) (the 0x7FFF mask of
// stq_unscaled_n): x alone for SH <= 17, y alone for SH >= 32, else hi = (y:x) >> 16 (no cross-word OR).
template<uint SH>
__attribute__((always_inline)) static inline uint stq_w6e_pick(uint x, uint y, uint hi) {
  if (SH <= 17u) {
    return x >> (SH & 31u);
  } else if (SH >= 32u) {
    return y >> ((SH - 32u) & 31u);
  } else {
    return hi >> ((SH - 16u) & 31u);
  }
}

// Fast `stq_smat_tile_n<N>` for N in {48, 56, 64, 80, 96} (same codeword slots p0..p3 after the window mask).
// N = 64: (x, y) = (words[g], words[g - 1]); N = 96: `stq_lane_read_k6_bl`; N = 48: (funnel(a, b, s), b >> s);
// N = 56 / 80: (funnel(a, b, s), funnel(b, c, s)), exactly the `stq_lane_read<N>` window with branchless funnels.
template<uint N>
__attribute__((always_inline)) static inline void stq_w6e_tile(
    const device uint* words, uint g,
    thread half2& p0, thread half2& p1, thread half2& p2, thread half2& p3) {
  uint x, y;
  if (N == 64u) {
    x = words[g];
    y = words[(g + 31u) & 31u];
  } else if (N == 96u) {
    const uint2 bits = stq_lane_read_k6_bl(words, g);
    x = bits.x;
    y = bits.y;
  } else {
    constexpr uint W = N >> 1u;
    const uint end = W * (g + 1u);
    const uint last = (end - 1u) >> 5u;
    const uint prev = (last == 0u) ? (W - 1u) : (last - 1u);
    const uint third = (prev == 0u) ? (W - 1u) : (prev - 1u);
    const uint s = (0u - end) & 31u;
    const uint b = words[prev];
    x = stq_w6e_funnel(words[last], b, s);
    y = (N == 48u) ? (b >> s) : stq_w6e_funnel(b, words[third], s);
  }
  const uint hi = (x >> 16u) | (y << 16u);
  p0 = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 0u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 1u)>(x, y, hi)));
  p1 = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 2u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 3u)>(x, y, hi)));
  p2 = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 4u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 5u)>(x, y, hi)));
  p3 = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, 6u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, 7u)>(x, y, hi)));
}
"#;
