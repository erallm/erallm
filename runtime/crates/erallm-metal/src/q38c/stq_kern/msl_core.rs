use super::*;

pub(super) fn emit_header(s: &mut String, cfg: &ModelCfg) {
    let d = cfg.d;
    let h = cfg.h();
    let hc = cfg.hc;
    let inter = cfg.inter;
    let sh_inter = cfg.sh_inter;
    let ne = cfg.ne;
    let topk = cfg.topk;
    let vocab = cfg.vocab;
    let lm_blocks = vocab / 128;
    let lm_ot = vocab / 16;
    let ple_dim = cfg.ple_dim;
    let ple_hdim = cfg.ple_head_dim;
    let it_d = cfg.d_t16();
    let ot_i = cfg.i_t16();
    let d_h128 = cfg.d_h128();
    let i_h128 = cfg.i_h128();
    let gu_tiles = it_d * ot_i;
    let probit_consts = crate::probit::consts_msl(cfg);
    let max_slots = 6 * topk;
    let prefill_max_slots = 32 * topk;
    let pf_max_slots = STQ_PF_MAX_M * topk;
    assert!(
        prefill_max_slots <= STQ_MOE_PREFILL_MAX_TASKS,
        "32 * topk={prefill_max_slots} > {STQ_MOE_PREFILL_MAX_TASKS}"
    );
    assert!(
        pf_max_slots <= STQ_PF_MAX_SLOTS_CAP,
        "256 * topk={pf_max_slots} > {STQ_PF_MAX_SLOTS_CAP}"
    );
    writeln!(
        s,
        "// q38c STQ Metal 3.2 kernel library (arch={}, SPEC1-w15, digest {TRELLIS_W15_DIGEST}, mask 0x{WINDOW_MASK:04X}).",
        cfg.model_type
    )
    .unwrap();
    write!(
        s,
        r#"#include <metal_stdlib>
using namespace metal;

constant constexpr float STQ_INV_SQRT128 = 0.08838834764831845f;
constant constexpr uint STQ_WINDOW_MASK = 0x7FFFu;
constant constexpr uint STQ_D = {d}u;
constant constexpr uint STQ_HC = {hc}u;
constant constexpr uint STQ_H = {h}u;
constant constexpr uint STQ_I = {inter}u;
constant constexpr uint STQ_SH_I = {sh_inter}u;
constant constexpr uint STQ_IT_D = {it_d}u;
constant constexpr uint STQ_OT_I = {ot_i}u;
constant constexpr uint STQ_D_H128 = {d_h128}u;
constant constexpr uint STQ_I_H128 = {i_h128}u;
constant constexpr uint STQ_GU_TILES = {gu_tiles}u;
constant constexpr uint STQ_NUM_EXPERTS = {ne}u;
constant constexpr uint STQ_TOPK = {topk}u;{probit_consts}
constant constexpr uint STQ_MAX_SLOTS = {max_slots}u;
constant constexpr uint STQ_MOE_MAX_TASKS = 64u;
constant constexpr uint STQ_PREFILL_MAX_SLOTS = {prefill_max_slots}u;
constant constexpr uint STQ_MOE_PREFILL_MAX_TASKS = {STQ_MOE_PREFILL_MAX_TASKS}u;
constant constexpr uint STQ_PF_MAX_M = {STQ_PF_MAX_M}u;
constant constexpr uint STQ_PF_MAX_SLOTS = {pf_max_slots}u;
constant constexpr uint STQ_MOE_PF_MAX_TILES = {STQ_MOE_PF_MAX_TILES}u;
constant constexpr uint STQ_LM_VOCAB = {vocab}u;
constant constexpr uint STQ_LM_BLOCKS = {lm_blocks}u;
constant constexpr uint STQ_LM_OT = {lm_ot}u;
constant constexpr uint STQ_LM_DRAFT_MAX_BLKS = 128u;
constant constexpr uint STQ_PLE_DIM = {ple_dim}u;
constant constexpr uint STQ_PLE_HDIM = {ple_hdim}u;

struct stq_hash_row {{ uint mult; uint mask; }};
static inline constexpr stq_hash_row stq_hash_row_at(uint n) {{
  switch (n) {{
"#
    )
    .unwrap();
    for (i, &(mult, mask)) in TRELLIS_W15.iter().enumerate() {
        let n = TRELLIS_W15_N_LO + 2 * i;
        writeln!(s, "    case {n}u: return {{0x{mult:08X}u, 0x{mask:08X}u}};").unwrap();
    }
    s.push_str(
        r#"    default: return {0u, 0u};
  }
}

// SPEC1-w15 decode (strictly masked with 0x7FFF). Folded power-of-two scale 4096 restored once per output sum.
template<uint N>
__attribute__((always_inline)) static inline half2 stq_unscaled_n(uint2 cw) {
  constexpr stq_hash_row r = stq_hash_row_at(N);
  static_assert(r.mult != 0u, "SPEC1-w15 row missing");
  cw &= uint2(STQ_WINDOW_MASK);
  const half4 h = as_type<half4>((cw * uint2(r.mult)) & uint2(r.mask));
  return half2(h.x + h.y, h.z + h.w);
}

template<uint N>
__attribute__((always_inline)) static inline half2 stq_pairh_n(uint2 cw) {
  return stq_unscaled_n<N>(cw) * half2(4096.0h);
}

template<uint N>
__attribute__((always_inline)) static inline float2 stq_decode2_n(uint2 cw) {
  return float2(stq_unscaled_n<N>(cw));
}

__attribute__((always_inline)) static inline float stq_out(float v) {
  return v * 4096.0f;
}

// Tail-biting trellis bit positions for 8-weight lane group g in [0..31], N even in [32..96].
static inline constexpr uint stq_end(uint N, uint j) { return ((j + 1u) * N) >> 4u; }
static inline constexpr uint stq_lane_sh(uint N, uint j) { return (N >> 1u) - stq_end(N, j); }

// Pure 32-bit funnel shift of (early:high, late:low) right by s in [0..31]: zero i64 shifts in AIR.
__attribute__((always_inline)) static inline uint stq_funnel32(uint late, uint early, uint s) {
  return (s == 0u) ? late : ((late >> s) | (early << (32u - s)));
}

// Extract 16-bit codeword ending at bit offset `sh` within 64-bit window `uint2(lo, hi)` using only 32-bit shifts.
template<uint SH>
__attribute__((always_inline)) static inline uint stq_word_at(uint2 bits) {
  if (SH == 0u) {
    return bits.x;
  } else if (SH <= 16u) {
    return bits.x >> (SH & 31u);
  } else if (SH < 32u) {
    return (bits.x >> (SH & 31u)) | (bits.y << ((32u - SH) & 31u));
  } else {
    return bits.y >> ((SH - 32u) & 31u);
  }
}

// Read the 64-bit sliding window ending at lane `g`'s last weight for any rate N in {32,42,48,52,56,64,72,80,96}.
// Pure 32-bit integer arithmetic: zero 64-bit shifts or allocas.
template<uint N>
__attribute__((always_inline)) static inline uint2 stq_lane_read(const device uint* words, uint g) {
  constexpr uint W = N >> 1u;
  constexpr uint sh0 = stq_lane_sh(N, 0u);
  if (N == 64u) {
    return uint2(words[g], words[(g + 31u) & 31u]);
  } else if (N == 96u) {
    // W = 48: end = 48*(g+1). Odd g -> s = 0; even g -> s = 16.
    const uint end = 48u * (g + 1u);
    const uint last = (end - 1u) >> 5u;
    const uint prev = (last == 0u) ? 47u : (last - 1u);
    if ((g & 1u) != 0u) {
      return uint2(words[last], words[prev]);
    } else {
      const uint third = (prev == 0u) ? 47u : (prev - 1u);
      const uint a = words[last], b = words[prev], c = words[third];
      return uint2((a >> 16u) | (b << 16u), (b >> 16u) | (c << 16u));
    }
  } else if (sh0 + 16u <= 32u) {
    const uint end = W * (g + 1u);
    const uint last = (end - 1u) >> 5u;
    const uint prev = (last == 0u) ? (W - 1u) : (last - 1u);
    const uint s = (0u - end) & 31u;
    return uint2(stq_funnel32(words[last], words[prev], s), 0u);
  } else {
    constexpr uint low = W & (0u - W);
    constexpr bool need_third = (sh0 + 16u) > (32u + (low < 32u ? low : 32u));
    const uint end = W * (g + 1u);
    const uint last = (end - 1u) >> 5u;
    const uint prev = (last == 0u) ? (W - 1u) : (last - 1u);
    const uint s = (0u - end) & 31u;
    const uint a = words[last];
    const uint b = words[prev];
    const uint w0 = stq_funnel32(a, b, s);
    if (need_third) {
      const uint third = (prev == 0u) ? (W - 1u) : (prev - 1u);
      const uint c = words[third];
      return uint2(w0, stq_funnel32(b, c, s));
    } else {
      return uint2(w0, b >> s);
    }
  }
}

// In-register 32-lane normalized H128 butterfly (4 elements/lane at +0, +32, +64, +96).
__attribute__((always_inline)) static inline float4 stq_h128_simd(float4 v, ushort lane) {
  #pragma clang loop unroll(full)
  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    const float p0 = simd_shuffle_xor(v.x, bit);
    const float p1 = simd_shuffle_xor(v.y, bit);
    const float p2 = simd_shuffle_xor(v.z, bit);
    const float p3 = simd_shuffle_xor(v.w, bit);
    const bool lower = (lane & bit) == 0u;
    v.x = lower ? (v.x + p0) : (p0 - v.x);
    v.y = lower ? (v.y + p1) : (p1 - v.y);
    v.z = lower ? (v.z + p2) : (p2 - v.z);
    v.w = lower ? (v.w + p3) : (p3 - v.w);
  }
  const float s0 = v.x + v.y, s1 = v.x - v.y;
  const float s2 = v.z + v.w, s3 = v.z - v.w;
  return float4((s0 + s2) * STQ_INV_SQRT128, (s1 + s3) * STQ_INV_SQRT128,
                (s0 - s2) * STQ_INV_SQRT128, (s1 - s3) * STQ_INV_SQRT128);
}

// ABI match to `crate::stq::StqExpertMeta` (32 B).
struct StqExpertMeta {
  ushort rate_n;
  ushort group_idx;
  ushort local_e;
  ushort _pad;
  ulong trellis_u16_off;
  ulong suh_off;
  ulong svh_off;
};

// Pair-grouped ragged MoE work item (count in {1, 2}).
struct StqMoeTask {
  uint eid;
  uint count;
  uint slot0;
  uint slot1;
};

"#,
    );
}

pub(super) fn emit_decall_probes(s: &mut String) {
    s.push_str(
        "// Exhaustive 0-ULP SPEC1-w15 decode probes (32768 x 2 codewords: gid and gid|0x8000).\n",
    );
    for n in STQ_RATES {
        assert!(trellis_w15_pair(n).is_some());
        writeln!(
            s,
            r#"kernel void k_decall_w15_n{n}(device ushort* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {{
  if (gid >= 32768u) return;
  const half2 h = stq_pairh_n<{n}u>(uint2(gid, gid | 0x8000u));
  out[2u * gid] = as_type<ushort>(h.x);
  out[2u * gid + 1u] = as_type<ushort>(h.y);
}}
"#
        )
        .unwrap();
    }
}

pub(super) fn emit_h128_and_aux(s: &mut String, _cfg: &ModelCfg) {
    s.push_str(
        r#"// Input H128 + suh fusion: xo[t][k] = half(H128(x[t] * suh)).
// cfg = (K, M, x_stride, x_ksliced). Grid: (K / 128, M) x 32 threads.
kernel void k_stq_h128_pre(device const float* x [[buffer(0)]], device const half* suh [[buffer(1)]],
    device half* xo [[buffer(2)]], constant uint4& cfg [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint K = cfg.x, M = cfg.y, x_stride = cfg.z, ksliced = cfg.w;
  const uint blk = tgp.x, t = tgp.y;
  if (t >= M || blk * 128u >= K) return;
  const uint base = blk * 128u;
  float4 xv;
  if (ksliced == 0u) {
    const uint xr = t * x_stride + base;
    xv = float4(x[xr + lane], x[xr + lane + 32u], x[xr + lane + 64u], x[xr + lane + 96u]);
  } else {
    const uint sl = base >> 10u;
    const uint off = (base & 1023u);
    const uint xr = (sl * M + t) * 1024u + off;
    xv = float4(x[xr + lane], x[xr + lane + 32u], x[xr + lane + 64u], x[xr + lane + 96u]);
  }
  const float4 sv = float4(float(suh[base + lane]), float(suh[base + lane + 32u]),
                           float(suh[base + lane + 64u]), float(suh[base + lane + 96u]));
  const float4 r = stq_h128_simd(xv * sv, lane);
  const uint ob = t * K + base;
  xo[ob + lane] = half(r.x);
  xo[ob + lane + 32u] = half(r.y);
  xo[ob + lane + 64u] = half(r.z);
  xo[ob + lane + 96u] = half(r.w);
}

// Output H128 + svh fusion: y_out[t * out_stride + out_col_off + c] = H128(y_in[t * N + c]) * svh[c].
// cfg = (N, M, out_stride, out_col_off). Grid: (N / 128, M) x 32 threads.
kernel void k_stq_h128_post(device const float* y_in [[buffer(0)]], device const half* svh [[buffer(1)]],
    device float* y_out [[buffer(2)]], constant uint4& cfg [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint N = cfg.x, M = cfg.y, out_stride = cfg.z, col_off = cfg.w;
  const uint blk = tgp.x, t = tgp.y;
  if (t >= M || blk * 128u >= N) return;
  const uint base = blk * 128u;
  const uint ib = t * N + base;
  const float4 v = float4(y_in[ib + lane], y_in[ib + lane + 32u], y_in[ib + lane + 64u], y_in[ib + lane + 96u]);
  const float4 r = stq_h128_simd(v, lane);
  const uint ob = t * out_stride + col_off + base;
  y_out[ob + lane] = r.x * float(svh[base + lane]);
  y_out[ob + lane + 32u] = r.y * float(svh[base + lane + 32u]);
  y_out[ob + lane + 64u] = r.z * float(svh[base + lane + 64u]);
  y_out[ob + lane + 96u] = r.w * float(svh[base + lane + 96u]);
}

// M-token HC branch write: h[t*STQ_H + c] += br[t*STQ_D + c%STQ_D] * inj[t*STQ_HC + c/STQ_D]. Grid: (STQ_H/256, M) x 256.
kernel void k_stq_hc_write(device float* h [[buffer(0)]], device const float* br [[buffer(1)]],
    device const float* inj [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, t = gid.y;
  if (c < STQ_H) {
    h[t * STQ_H + c] += br[t * STQ_D + (c % STQ_D)] * inj[t * STQ_HC + (c / STQ_D)];
  }
}

// Shared expert SwiGLU activation: sact[t][i] = silu(sgu[t*RSH + i]) * sgu[t*RSH + STQ_SH_I + i]. Grid: (ceil(STQ_SH_I/256), M) x 256.
kernel void k_stq_sact(device const float* sgu [[buffer(0)]], device float* sact [[buffer(1)]],
    constant uint& rsh_stride [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x, t = gid.y;
  if (i < STQ_SH_I) {
    const float g = sgu[t * rsh_stride + i];
    const float u = sgu[t * rsh_stride + STQ_SH_I + i];
    sact[t * STQ_SH_I + i] = (g / (1.0f + exp(-g))) * u;
  }
}

// Multi-token dense argmax over logits[t * V .. (t+1) * V] -> out[t]. Grid: (1, M) x 1024.
// Explicitly flags NaN/+inf or all-non-finite (e.g. all--inf) rows with sentinel 0xFFFFFFFFu without UB.
kernel void k_stq_argmax_m(device const float* logits [[buffer(0)]], device uint* out [[buffer(1)]],
    constant uint4& cfg [[buffer(2)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint V = cfg.x, M = cfg.y, out_base = cfg.z;
  const uint t = tgp.y;
  if (t >= M) return;
  threadgroup float bv[32];
  threadgroup uint bi[32];
  threadgroup uint bbad[32];
  device const float* y = logits + t * V;
  float m = -INFINITY;
  uint mi = 0xFFFFFFFFu;
  bool bad = false;
  for (uint i = tid; i < V; i += 1024u) {
    const float v = y[i];
    if (isnan(v) || isinf(v)) {
      if (isnan(v) || v > 0.0f) bad = true;
    } else if (mi == 0xFFFFFFFFu || v > m) {
      m = v;
      mi = i;
    }
  }
  const bool sg_bad = simd_any(bad);
  const bool sg_ok = !sg_bad && simd_any(mi != 0xFFFFFFFFu);
  const float sm = sg_ok ? simd_max(m) : -INFINITY;
  const uint si = sg_ok ? simd_min((mi != 0xFFFFFFFFu && m == sm) ? mi : 0xFFFFFFFFu) : 0xFFFFFFFFu;
  if (lane == 0u) { bv[sg] = sm; bi[sg] = si; bbad[sg] = sg_bad ? 1u : 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const bool g_bad = simd_any(bbad[lane] != 0u);
    const float vm = bv[lane];
    const uint vi = bi[lane];
    const bool g_ok = !g_bad && simd_any(vi != 0xFFFFFFFFu);
    const float fm = g_ok ? simd_max(vm) : -INFINITY;
    const uint fi = g_ok ? simd_min((vi != 0xFFFFFFFFu && vm == fm) ? vi : 0xFFFFFFFFu) : 0xFFFFFFFFu;
    if (lane == 0u) out[out_base + t] = (g_ok && fi < V) ? fi : 0xFFFFFFFFu;
  }
}

"#,
    );
}

pub(super) fn emit_k6_mma_kernels(s: &mut String) {
    // Helper for unpacking 4 half2 pairs of a K6 (N=96) tile into 2x2 simdgroup_matrix<half,8,8> blocks.
    s.push_str(
        r#"// Non-NAX simdgroup_matrix<half,8,8> fragment unpacker for K6 (N=96, W=48).
// Lane at (fm, fn) owns tile slot group g = 4*fm + fn/2, mapping directly via TENSOR_CORE_PERM to W^T blocks.
__attribute__((always_inline)) static inline void stq_smat_k6_tile(
    const device uint* words, uint g,
    thread half2& p0, thread half2& p1, thread half2& p2, thread half2& p3) {
  const uint2 bits = stq_lane_read<96u>(words, g);
  p0 = stq_unscaled_n<96u>(uint2(stq_word_at<stq_lane_sh(96u, 0u)>(bits), stq_word_at<stq_lane_sh(96u, 1u)>(bits)));
  p1 = stq_unscaled_n<96u>(uint2(stq_word_at<stq_lane_sh(96u, 2u)>(bits), stq_word_at<stq_lane_sh(96u, 3u)>(bits)));
  p2 = stq_unscaled_n<96u>(uint2(stq_word_at<stq_lane_sh(96u, 4u)>(bits), stq_word_at<stq_lane_sh(96u, 5u)>(bits)));
  p3 = stq_unscaled_n<96u>(uint2(stq_word_at<stq_lane_sh(96u, 6u)>(bits), stq_word_at<stq_lane_sh(96u, 7u)>(bits)));
}

"#,
    );

    for &m_cap in &STQ_K6_MS {
        let mb = m_cap.div_ceil(8);
        let chunk_m = m_cap.min(8);
        let smem_len = chunk_m * 128;
        // For M=32 (MB=4), run 2 output tiles sequentially per TG (2 passes of 2 nb each) to stay well below 96 live floats,
        // or 1 pass with 2 nb/SG and 8 SGs/TG (256 threads) -> 128 output cols/TG and only acc[2][4] = 16 floats/lane!
        let (nsg, tiles_per_sg, nb_per_sg) = if m_cap >= 16 {
            (8usize, 1usize, 2usize)
        } else {
            (4usize, 2usize, 4usize)
        };
        let sg_cols = nb_per_sg * 8;
        writeln!(
            s,
            r#"// K6 (N=96) non-NAX simdgroup_matrix<half,8,8> (D = W^T X^T), M_CAP={m_cap} (MB={mb}, {nsg} SGs = 128 out cols/TG).
// dims = (IT, OT, m_live, y_stride); opts = (y_col_off, flags: bit0=fused H128+svh epilogue, 0, 0).
// Grid: (OT / 8, 1, 1) x {} threads.
kernel void k_stq_k6_mma_m{m_cap}(
    device const uint* trellis [[buffer(0)]],
    device const half* x_prep [[buffer(1)]],
    device const half* svh [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant uint4& opts [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint IT = dims.x, OT = dims.y;
  const uint m_live = min(dims.z, {m_cap}u);
  const uint y_stride = dims.w;
  const uint y_col_off = opts.x;
  const uint flags = opts.y;
  const uint col0 = tg * 128u;
  if (m_live == 0u || col0 >= OT * 16u) return;
  const uint K = IT * 16u;
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  const uint sg_col = sg * {sg_cols}u;
  const uint row_stride_w = OT * 48u;
  const device uint* wp = trellis + (tg * 8u + sg * {tiles_per_sg}u) * 48u;
  const device half* xp = x_prep + uint(fm);
"#,
            nsg * 32
        )
        .unwrap();

        // Declare scalar-named accumulators (zero alloca!)
        for mb_i in 0..mb {
            for nb_i in 0..nb_per_sg {
                writeln!(
                    s,
                    "  simdgroup_matrix<float, 8, 8> acc_{nb_i}_{mb_i} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
                )
                .unwrap();
            }
        }
        // Precompute clamped token row offsets for B = X^T.
        for mb_i in 0..mb {
            writeln!(
                s,
                "  const uint r0_{mb_i} = min({}u + uint(fn), m_live - 1u) * K;",
                mb_i * 8
            )
            .unwrap();
            writeln!(
                s,
                "  const uint r1_{mb_i} = min({}u + uint(fn) + 1u, m_live - 1u) * K;",
                mb_i * 8
            )
            .unwrap();
        }

        s.push_str("  for (uint tk = 0u; tk < IT; tk++) {\n");
        s.push_str("    const device half* xb = xp + tk * 16u;\n");
        for t in 0..tiles_per_sg {
            let nb0 = 2 * t;
            let nb1 = 2 * t + 1;
            writeln!(s, "    {{").unwrap();
            writeln!(s, "      half2 p0, p1, p2, p3;").unwrap();
            if t == 0 {
                writeln!(s, "      stq_smat_k6_tile(wp, g, p0, p1, p2, p3);").unwrap();
            } else {
                writeln!(
                    s,
                    "      stq_smat_k6_tile(wp + {}u, g, p0, p1, p2, p3);",
                    t * 48
                )
                .unwrap();
            }
            writeln!(s, "      simdgroup_matrix<half, 8, 8> a00 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);").unwrap();
            writeln!(
                s,
                "      simdgroup_matrix<half, 8, 8> a01 = a00, a10 = a00, a11 = a00;"
            )
            .unwrap();
            writeln!(
                s,
                "      a00.thread_elements()[0] = p0.x; a00.thread_elements()[1] = p0.y;"
            )
            .unwrap();
            writeln!(
                s,
                "      a01.thread_elements()[0] = p1.x; a01.thread_elements()[1] = p1.y;"
            )
            .unwrap();
            writeln!(
                s,
                "      a10.thread_elements()[0] = p2.x; a10.thread_elements()[1] = p2.y;"
            )
            .unwrap();
            writeln!(
                s,
                "      a11.thread_elements()[0] = p3.x; a11.thread_elements()[1] = p3.y;"
            )
            .unwrap();
            for mb_i in 0..mb {
                writeln!(s, "      {{").unwrap();
                writeln!(s, "        simdgroup_matrix<half, 8, 8> b0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h), b1 = b0;").unwrap();
                writeln!(s, "        b0.thread_elements()[0] = xb[r0_{mb_i}]; b0.thread_elements()[1] = xb[r1_{mb_i}];").unwrap();
                writeln!(s, "        b1.thread_elements()[0] = xb[r0_{mb_i} + 8u]; b1.thread_elements()[1] = xb[r1_{mb_i} + 8u];").unwrap();
                writeln!(s, "        simdgroup_multiply_accumulate(acc_{nb0}_{mb_i}, a00, b0, acc_{nb0}_{mb_i});").unwrap();
                writeln!(s, "        simdgroup_multiply_accumulate(acc_{nb0}_{mb_i}, a01, b1, acc_{nb0}_{mb_i});").unwrap();
                writeln!(s, "        simdgroup_multiply_accumulate(acc_{nb1}_{mb_i}, a10, b0, acc_{nb1}_{mb_i});").unwrap();
                writeln!(s, "        simdgroup_multiply_accumulate(acc_{nb1}_{mb_i}, a11, b1, acc_{nb1}_{mb_i});").unwrap();
                writeln!(s, "      }}").unwrap();
            }
            writeln!(s, "    }}").unwrap();
        }
        s.push_str("    wp += row_stride_w;\n  }\n");

        // Epilogue: fused H128+svh (flags & 1) or raw inner store.
        writeln!(s, "  threadgroup float smem[{smem_len}];").unwrap();
        s.push_str("  if ((flags & 1u) != 0u) {\n");
        for mb_i in 0..mb {
            let m0 = mb_i * 8;
            writeln!(s, "    if ({m0}u < m_live) {{").unwrap();
            writeln!(s, "      const uint mc = min({chunk_m}u, m_live - {m0}u);").unwrap();
            for nb_i in 0..nb_per_sg {
                writeln!(
                    s,
                    "      if (uint(fn) < mc) smem[uint(fn) * 128u + sg_col + {}u + uint(fm)] = stq_out(acc_{nb_i}_{mb_i}.thread_elements()[0]);",
                    nb_i * 8
                )
                .unwrap();
                writeln!(
                    s,
                    "      if (uint(fn) + 1u < mc) smem[(uint(fn) + 1u) * 128u + sg_col + {}u + uint(fm)] = stq_out(acc_{nb_i}_{mb_i}.thread_elements()[1]);",
                    nb_i * 8
                )
                .unwrap();
            }
            writeln!(s, "      threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
            writeln!(s, "      for (uint r = sg; r < mc; r += {nsg}u) {{").unwrap();
            writeln!(s, "        const uint sb = r * 128u;").unwrap();
            writeln!(
                s,
                "        const float4 v = float4(smem[sb + lane], smem[sb + lane + 32u], smem[sb + lane + 64u], smem[sb + lane + 96u]);"
            )
            .unwrap();
            writeln!(s, "        const float4 h = stq_h128_simd(v, lane);").unwrap();
            writeln!(
                s,
                "        const uint ob = ({m0}u + r) * y_stride + y_col_off + col0;"
            )
            .unwrap();
            writeln!(s, "        y[ob + lane] = h.x * float(svh[col0 + lane]);").unwrap();
            writeln!(
                s,
                "        y[ob + lane + 32u] = h.y * float(svh[col0 + lane + 32u]);"
            )
            .unwrap();
            writeln!(
                s,
                "        y[ob + lane + 64u] = h.z * float(svh[col0 + lane + 64u]);"
            )
            .unwrap();
            writeln!(
                s,
                "        y[ob + lane + 96u] = h.w * float(svh[col0 + lane + 96u]);"
            )
            .unwrap();
            writeln!(s, "      }}").unwrap();
            if mb_i + 1 < mb {
                writeln!(s, "      threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
            }
            writeln!(s, "    }}").unwrap();
        }
        s.push_str("  } else {\n");
        for mb_i in 0..mb {
            let m0 = mb_i * 8;
            for nb_i in 0..nb_per_sg {
                writeln!(
                    s,
                    "    if ({m0}u + uint(fn) < m_live) y[({m0}u + uint(fn)) * y_stride + y_col_off + col0 + sg_col + {}u + uint(fm)] = stq_out(acc_{nb_i}_{mb_i}.thread_elements()[0]);",
                    nb_i * 8
                )
                .unwrap();
                writeln!(
                    s,
                    "    if ({m0}u + uint(fn) + 1u < m_live) y[({m0}u + uint(fn) + 1u) * y_stride + y_col_off + col0 + sg_col + {}u + uint(fm)] = stq_out(acc_{nb_i}_{mb_i}.thread_elements()[1]);",
                    nb_i * 8
                )
                .unwrap();
            }
        }
        s.push_str("  }\n}\n\n");
    }
}
