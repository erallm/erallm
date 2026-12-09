//! ADR-0003 Metal Wave 6G-1 / Wave 6L-1 MSL (`wave6g_gdn_wy.metal`): two-stage FP16-staged /
//! FP32-state Chunkwise WY `simdgroup_half8x8 -> float` MMA GDN prefill library
//! (`k_gdn_conv_prep_w6g` + `k_gdn_pipe_recur_w6g`).
//!
//! Compiled ONLY when `ERALLM_METAL_WAVE6_GDN_WY=1` (`Kern::bind_wave6g_gdn`) or during offline
//! audit export (`dump_msl_for_audit`); leaves baseline `gdnw.metal` byte-for-byte unchanged.

use std::fmt::Write as _;

use super::{
    W6G_BT, W6G_DK, W6G_DV, W6G_GINFO_STRIDE, W6G_PIPE_DB, W6G_PREP_KERNEL, W6G_RECUR_KERNEL,
    W6G_THREADS,
};

/// Emit the standalone `wave6g_gdn_wy.metal` library parameterized by `cfg` (`HK`, `HV`, `DK=128`, `DV=128`).
pub fn wave6g_gdn_wy_library_src(cfg: &crate::model_cfg::ModelCfg) -> String {
    let (hk, hv, dk, dv) = (cfg.gdn_kh, cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head);
    assert!(
        dk == W6G_DK && dv == W6G_DV && hk > 0 && hv > 0 && hv % hk == 0,
        "wave6g_gdn_wy_library_src: unsupported GDN dims hk={hk} hv={hv} dk={dk} dv={dv}"
    );
    let qs = 1.0f32 / (dk as f32).sqrt();
    let mut s = format!(
        r#"#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant constexpr uint W6G_HK = {hk}u, W6G_HV = {hv}u, W6G_DK = {dk}u, W6G_DV = {dv}u;
constant constexpr uint W6G_BT = {W6G_BT}u, W6G_PIPE_DB = {W6G_PIPE_DB}u, W6G_NT = {W6G_THREADS}u;
constant constexpr uint W6G_GINFO_STRIDE = {W6G_GINFO_STRIDE}u;
constant constexpr uint W6G_KEY = W6G_HK * W6G_DK, W6G_CH = 2u * W6G_KEY + W6G_HV * W6G_DV;
constant constexpr uint W6G_GY = W6G_HV * W6G_DV, W6G_GPROJ = W6G_CH + W6G_GY + 2u * W6G_HV;
constant constexpr float W6G_QSCALE = {qs:e}f;
constant constexpr float W6G_LOG2E = 1.4426950408889634f;

inline float w6g_bf(ushort h) {{ return as_type<float>(uint(h) << 16u); }}
inline float w6g_silu(float v) {{ return v / (1.0f + exp(-v)); }}
inline float w6g_softplus(float x) {{ return max(x, 0.0f) + log(1.0f + exp(-abs(x))); }}
inline float4 w6g_silu4(float4 v) {{
  return float4(w6g_silu(v.x), w6g_silu(v.y), w6g_silu(v.z), w6g_silu(v.w));
}}
inline float w6g_conv4_tap(device const float* cs_in, device const float* proj, int idx, uint c) {{
  return (idx < 0) ? cs_in[ulong(idx + 3) * ulong(W6G_CH) + ulong(c)]
                   : proj[ulong(idx) * ulong(W6G_GPROJ) + ulong(c)];
}}
inline float4 w6g_proj4(device const float* proj, uint t, uint c0) {{
  device const float* p = proj + ulong(t) * ulong(W6G_GPROJ) + ulong(c0);
  return float4(p[0], p[1], p[2], p[3]);
}}
inline float4 w6g_tap4(device const float* cs_in, device const float* proj, int idx, uint c0) {{
  if (idx < 0) {{
    device const float* p = cs_in + ulong(idx + 3) * ulong(W6G_CH) + ulong(c0);
    return float4(p[0], p[1], p[2], p[3]);
  }}
  return w6g_proj4(proj, uint(idx), c0);
}}
inline void w6g_load_cw4(
    device const ushort* cw, uint c0,
    thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3) {{
  device const ushort* p = cw + ulong(c0) * 4ul;
  w0 = float4(w6g_bf(p[0]),  w6g_bf(p[4]),  w6g_bf(p[8]),  w6g_bf(p[12]));
  w1 = float4(w6g_bf(p[1]),  w6g_bf(p[5]),  w6g_bf(p[9]),  w6g_bf(p[13]));
  w2 = float4(w6g_bf(p[2]),  w6g_bf(p[6]),  w6g_bf(p[10]), w6g_bf(p[14]));
  w3 = float4(w6g_bf(p[3]),  w6g_bf(p[7]),  w6g_bf(p[11]), w6g_bf(p[15]));
}}
inline void w6g_conv_roll_pf(
    device const float* cs_in, device const float* proj, device float* cs_out, uint mc, uint c) {{
  const int mci = int(mc);
  cs_out[ulong(c)] = w6g_conv4_tap(cs_in, proj, mci - 3, c);
  cs_out[ulong(W6G_CH) + ulong(c)] = w6g_conv4_tap(cs_in, proj, mci - 2, c);
  cs_out[2ul * ulong(W6G_CH) + ulong(c)] = w6g_conv4_tap(cs_in, proj, mci - 1, c);
}}
__attribute__((always_inline)) static inline uint2 w6g_mma_coord(uint lane) {{
  const uint qid = lane >> 2u;
  return uint2((qid & 2u) * 2u + (lane & 1u) * 2u, (qid & 4u) + ((lane >> 1u) & 3u));
}}
__attribute__((always_inline)) static inline simdgroup_half8x8 w6g_f2h(simdgroup_float8x8 f) {{
  simdgroup_half8x8 h;
  h.thread_elements()[0] = half(f.thread_elements()[0]);
  h.thread_elements()[1] = half(f.thread_elements()[1]);
  return h;
}}
__attribute__((always_inline)) static inline simdgroup_half8x8 w6g_f2h_s(simdgroup_float8x8 f, float inv) {{
  simdgroup_half8x8 h;
  h.thread_elements()[0] = half(f.thread_elements()[0] * inv);
  h.thread_elements()[1] = half(f.thread_elements()[1] * inv);
  return h;
}}
__attribute__((always_inline)) static inline void w6g_acc_s(thread simdgroup_float8x8& acc, simdgroup_float8x8 p, float s) {{
  acc.thread_elements()[0] = fma(p.thread_elements()[0], s, acc.thread_elements()[0]);
  acc.thread_elements()[1] = fma(p.thread_elements()[1], s, acc.thread_elements()[1]);
}}
// Scale T tile columns by cg_s[col] (beta * G_pref) in FP32 in place; returns running row max-abs.
__attribute__((always_inline)) static inline float w6g_tcol(
    thread simdgroup_float8x8& tf, threadgroup const float* cg_s, uint col, float rmax) {{
  tf.thread_elements()[0] *= cg_s[col];
  tf.thread_elements()[1] *= cg_s[col + 1u];
  return max(rmax, max(abs(tf.thread_elements()[0]), abs(tf.thread_elements()[1])));
}}
// Stage 8 V rows (dt0..dt0+7) of conv4 + silu * beta as half(vv / sc) into K_s; returns this lane's max|vv| (FP32).
__attribute__((always_inline)) static inline float w6g_stage_v(
    threadgroup half* K_s, device const float* proj, device const float* cs_in, device const ushort* cw,
    threadgroup const float* b_s, uint t0, uint dt0, uint rem, uint cv, uint lane, float sc) {{
  float4 vw0, vw1, vw2, vw3, vm3 = float4(0.0f), vm2 = vm3, vm1 = vm3;
  float vmax = 0.0f;
  w6g_load_cw4(cw, cv, vw0, vw1, vw2, vw3);
  if (dt0 < rem) {{ const int ts = int(t0 + dt0); vm3 = w6g_tap4(cs_in, proj, ts - 3, cv); vm2 = w6g_tap4(cs_in, proj, ts - 2, cv); vm1 = w6g_tap4(cs_in, proj, ts - 1, cv); }}
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {{
    const uint dt = dt0 + r;
    float4 vv = float4(0.0f);
    if (dt < rem) {{
      const float4 vcur = w6g_proj4(proj, t0 + dt, cv);
      vv = w6g_silu4(((vw0 * vm3 + vw1 * vm2) + vw2 * vm1) + vw3 * vcur) * b_s[dt];
      vm3 = vm2; vm2 = vm1; vm1 = vcur;
    }}
    vmax = max(vmax, max(max(abs(vv.x), abs(vv.y)), max(abs(vv.z), abs(vv.w))));
    *((threadgroup half4*)(K_s + dt * 136u) + lane) = half4(vv / sc);
  }}
  return vmax;
}}
__attribute__((always_inline)) static inline void w6g_store_y_tile(
    simdgroup_float8x8 yt,
    device float* y_base,
    threadgroup float* y_tmp,
    uint bt,
    uint rem,
    uint lane) {{
  const uint t_off = bt * 8u;
  if (t_off + 8u <= rem) {{
    simdgroup_store(yt, y_base + ulong(t_off) * ulong(W6G_GY), ulong(W6G_GY), ulong2(0), true);
  }} else if (t_off < rem) {{
    simdgroup_store(yt, y_tmp, 8ul, ulong2(0), true);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint r0 = lane >> 3u, c0 = lane & 7u;
    if (t_off + r0 < rem) y_base[ulong(t_off + r0) * ulong(W6G_GY) + ulong(c0)] = y_tmp[r0 * 8u + c0];
    const uint r1 = (lane + 32u) >> 3u, c1 = (lane + 32u) & 7u;
    if (t_off + r1 < rem) y_base[ulong(t_off + r1) * ulong(W6G_GY) + ulong(c1)] = y_tmp[r1 * 8u + c1];
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }}
}}

// Parallel block-8x8 unit lower-triangular inversion M_s -> M_s^(-1) in-place (32x32, stride MS=36).
static inline void w6g_invert_tril_32x32(
    threadgroup float* M_s,
    threadgroup float* B_s,
    uint sg,
    uint lane) {{
  constexpr uint MS = 36u;
  if (lane < 8u) {{
    const uint b = sg * 8u, c = lane;
    threadgroup float* out = B_s + sg * 64u;
    for (uint r = 0u; r < c; ++r) out[r * 8u + c] = 0.0f;
    out[c * 8u + c] = 1.0f;
    for (uint r = c + 1u; r < 8u; ++r) {{
      float acc = 0.0f;
      for (uint k = c; k < r; ++k) acc = fma(M_s[(b + r) * MS + (b + k)], out[k * 8u + c], acc);
      out[r * 8u + c] = -acc;
    }}
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 8u) {{
    const uint b = sg * 8u, c = lane;
    threadgroup float* out = B_s + sg * 64u;
    for (uint r = 0u; r < 8u; ++r) M_s[(b + r) * MS + (b + c)] = out[r * 8u + c];
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2u) {{
    const uint b0 = sg * 16u, b1 = b0 + 8u;
    simdgroup_float8x8 t11, m10, t00;
    simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 t10 = tmp;
    simdgroup_load(t11, M_s + b1 * MS + b1, MS, ulong2(0), false);
    simdgroup_load(m10, M_s + b1 * MS + b0, MS, ulong2(0), false);
    simdgroup_multiply_accumulate(tmp, t11, m10, tmp);
    simdgroup_load(t00, M_s + b0 * MS + b0, MS, ulong2(0), false);
    simdgroup_multiply_accumulate(t10, tmp, t00, t10);
    t10.thread_elements()[0] = -t10.thread_elements()[0];
    t10.thread_elements()[1] = -t10.thread_elements()[1];
    simdgroup_store(t10, M_s + b1 * MS + b0, MS, ulong2(0), false);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint br = sg >> 1u, bc = sg & 1u;
  {{
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = bc; k < 2u; ++k) {{
      simdgroup_float8x8 ma, tb;
      simdgroup_load(ma, M_s + (16u + br * 8u) * MS + k * 8u, MS, ulong2(0), false);
      simdgroup_load(tb, M_s + (k * 8u) * MS + bc * 8u, MS, ulong2(0), false);
      simdgroup_multiply_accumulate(acc, ma, tb, acc);
    }}
    simdgroup_store(acc, B_s + (br * 8u) * 16u + bc * 8u, 16ul, ulong2(0), false);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {{
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0u; k <= br; ++k) {{
      simdgroup_float8x8 ta, bb;
      simdgroup_load(ta, M_s + (16u + br * 8u) * MS + (16u + k * 8u), MS, ulong2(0), false);
      simdgroup_load(bb, B_s + (k * 8u) * 16u + bc * 8u, 16ul, ulong2(0), false);
      simdgroup_multiply_accumulate(acc, ta, bb, acc);
    }}
    acc.thread_elements()[0] = -acc.thread_elements()[0];
    acc.thread_elements()[1] = -acc.thread_elements()[1];
    simdgroup_store(acc, M_s + (16u + br * 8u) * MS + bc * 8u, MS, ulong2(0), false);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}}

// Kernel 1: Wave 6L-1 Chunkwise WY prep (grid: (ceil(mc / 32), HV, 1) x 128 threads, 14,864 B TGSM).
// Shift-register conv4 + silu + unit-norm FP16 q/k (1x per key-head) + baseline-exact `exp(lg) == 0` resets +
// parallel block-8x8 FP32 inversion T = (I + A)^(-1) + register-cached MMA W (FP16 + per-row FP32 w_sc),
// U (FP32, per-8-row FP32 vv_sc staging), M_qk + cs_out roll.
kernel void {W6G_PREP_KERNEL}(
    device const float* proj [[buffer(0)]],
    device const ushort* cw [[buffer(1)]],
    device const ushort* alog [[buffer(2)]],
    device const ushort* dtb [[buffer(3)]],
    device const float* cs_in [[buffer(4)]],
    device float* cs_out [[buffer(5)]],
    device float* u_out [[buffer(6)]],
    device half* w_out [[buffer(7)]],
    device half* q_out [[buffer(8)]],
    device half* k_out [[buffer(9)]],
    device half* mqk_out [[buffer(10)]],
    device float* ginfo_out [[buffer(11)]],
    constant uint& mc [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {{
  if (mc == 0u) return;
  const uint n_chunks = (mc + W6G_BT - 1u) / W6G_BT;
  const uint c = tgp.x, h = tgp.y;
  if (c >= n_chunks || h >= W6G_HV) return;
  const uint kh = h / (W6G_HV / W6G_HK);
  const bool owns_kh = (h % (W6G_HV / W6G_HK)) == 0u;
  const uint t0 = c * W6G_BT, rem = min(W6G_BT, mc - t0);
  const ulong ch_idx = ulong(c) * ulong(W6G_HV) + ulong(h);
  const ulong kh_idx = ulong(c) * ulong(W6G_HK) + ulong(kh);

  constexpr uint KS = 136u, MS = 36u;
  alignas(16) threadgroup half K_s[32u * KS];
  alignas(16) threadgroup float M_s[32u * MS];
  alignas(16) threadgroup float B_s[256u];
  threadgroup float pref_s[32u], b_s[32u], cg_s[32u], vv_sc_s[4u];
  threadgroup uint rid_s[32u];

  // 1. Exact hardware prefix-sum log-decay; zero-gate resets use the baseline `k_gdn_prefill_pf_fp32_r4`
  //    gate `g = exp(lg)` exactly (`g == 0.0f` <=> S *= g clears the state on this device; no -30 clamp).
  if (sg == 0u) {{
    const float ea = exp(w6g_bf(alog[h]));
    const float dtbh = w6g_bf(dtb[h]);
    float lg = 0.0f, b = 0.0f;
    bool is_zero = false;
    if (lane < rem) {{
      const ulong base_t = ulong(t0 + lane) * ulong(W6G_GPROJ);
      const float a = proj[base_t + ulong(W6G_CH + W6G_GY + h)];
      const float bv = proj[base_t + ulong(W6G_CH + W6G_GY + W6G_HV + h)];
      lg = -ea * w6g_softplus(a + dtbh);
      const float g_val = exp(lg);
      is_zero = (g_val == 0.0f);
      b = 1.0f / (1.0f + exp(-bv));
    }}
    const uint rid = simd_prefix_inclusive_sum(uint(is_zero));
    const uint rid_last = simd_broadcast(rid, ushort(31));
    const float pref = simd_prefix_inclusive_sum(is_zero ? 0.0f : lg);
    const float pref_last = simd_broadcast(pref, ushort(31));
    const float gp = (rid == 0u) ? exp2(pref * W6G_LOG2E) : 0.0f;
    const float gs = (rid == rid_last) ? exp2((pref_last - pref) * W6G_LOG2E) : 0.0f;
    pref_s[lane] = pref * W6G_LOG2E;
    rid_s[lane] = rid;
    b_s[lane] = b;
    cg_s[lane] = (lane < rem) ? (b * gp) : 0.0f;
    device float* gi = ginfo_out + ch_idx * ulong(W6G_GINFO_STRIDE);
    if (lane == 31u) gi[0] = gp;
    gi[1u + lane] = (lane < rem) ? (W6G_QSCALE * gp) : 0.0f;
    gi[33u + lane] = (lane < rem) ? gs : 0.0f;
  }}

  // 2. Shift-register conv4 + silu + L2 norm for K -> K_s & k_out (1x per key-head).
  device half* k_ch = k_out + kh_idx * ulong(W6G_BT * W6G_DK);
  {{
    const uint dt0 = sg * 8u, ck = W6G_KEY + kh * W6G_DK + 4u * lane;
    float4 kw0, kw1, kw2, kw3;
    w6g_load_cw4(cw, ck, kw0, kw1, kw2, kw3);
    const int ts = int(t0 + dt0);
    float4 km3 = (dt0 < rem) ? w6g_tap4(cs_in, proj, ts - 3, ck) : float4(0.0f);
    float4 km2 = (dt0 < rem) ? w6g_tap4(cs_in, proj, ts - 2, ck) : float4(0.0f);
    float4 km1 = (dt0 < rem) ? w6g_tap4(cs_in, proj, ts - 1, ck) : float4(0.0f);
    for (uint r = 0u; r < 8u; ++r) {{
      const uint dt = dt0 + r;
      float4 kv = float4(0.0f);
      if (dt < rem) {{
        const float4 kcur = w6g_proj4(proj, t0 + dt, ck);
        kv = w6g_silu4(((kw0 * km3 + kw1 * km2) + kw2 * km1) + kw3 * kcur);
        km3 = km2; km2 = km1; km1 = kcur;
        const float sk = simd_sum((kv.x * kv.x + kv.y * kv.y) + (kv.z * kv.z + kv.w * kv.w));
        kv *= rsqrt(sk + 1e-6f);
      }}
      const half4 kh4 = half4(kv);
      *((threadgroup half4*)(K_s + dt * KS) + lane) = kh4;
      if (owns_kh) *((device half4*)(k_ch + ulong(dt) * ulong(W6G_DK)) + lane) = kh4;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Q (2 passes of 16 rows aliasing M_s) -> q_out (1x per kh) & M_qk = tril(Q K^T * decay).
  threadgroup half* Q_h = (threadgroup half*)M_s;
  device half* q_ch = q_out + kh_idx * ulong(W6G_BT * W6G_DK);
  device half* mqk_ch = mqk_out + ch_idx * ulong(W6G_BT * W6G_BT);
  const uint2 sc = w6g_mma_coord(lane);
  const uint fn = sc.x, fm = sc.y;
  {{
    const uint cq = kh * W6G_DK + 4u * lane;
    float4 qw0, qw1, qw2, qw3;
    w6g_load_cw4(cw, cq, qw0, qw1, qw2, qw3);
    for (uint pass = 0u; pass < 2u; ++pass) {{
      const uint base_dt = pass * 16u;
      const uint dt0 = base_dt + sg * 4u;
      const int ts = int(t0 + dt0);
      float4 qm3 = (dt0 < rem) ? w6g_tap4(cs_in, proj, ts - 3, cq) : float4(0.0f);
      float4 qm2 = (dt0 < rem) ? w6g_tap4(cs_in, proj, ts - 2, cq) : float4(0.0f);
      float4 qm1 = (dt0 < rem) ? w6g_tap4(cs_in, proj, ts - 1, cq) : float4(0.0f);
      for (uint r = 0u; r < 4u; ++r) {{
        const uint dt = dt0 + r;
        float4 qv = float4(0.0f);
        if (dt < rem) {{
          const float4 qcur = w6g_proj4(proj, t0 + dt, cq);
          qv = w6g_silu4(((qw0 * qm3 + qw1 * qm2) + qw2 * qm1) + qw3 * qcur);
          qm3 = qm2; qm2 = qm1; qm1 = qcur;
          const float sq = simd_sum((qv.x * qv.x + qv.y * qv.y) + (qv.z * qv.z + qv.w * qv.w));
          qv *= rsqrt(sq + 1e-6f);
        }}
        const half4 qh4 = half4(qv);
        *((threadgroup half4*)(Q_h + (sg * 4u + r) * KS) + lane) = qh4;
        if (owns_kh) *((device half4*)(q_ch + ulong(dt) * ulong(W6G_DK)) + lane) = qh4;
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint sr = sg >> 1u, scg = sg & 1u;
      simdgroup_float8x8 qk0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 qk1 = qk0;
      const uint k_col0 = scg * 16u;
      const uint row = base_dt + sr * 8u + fm;
      if (k_col0 <= base_dt + sr * 8u + 7u) {{
        for (uint ik = 0u; ik < 16u; ++ik) {{
          simdgroup_half8x8 aQ, b0, b1;
          simdgroup_load(aQ, Q_h + (sr * 8u) * KS + ik * 8u, KS, ulong2(0), false);
          simdgroup_load(b0, K_s + (k_col0 + 0u) * KS + ik * 8u, KS, ulong2(0), true);
          simdgroup_load(b1, K_s + (k_col0 + 8u) * KS + ik * 8u, KS, ulong2(0), true);
          simdgroup_multiply_accumulate(qk0, aQ, b0, qk0);
          simdgroup_multiply_accumulate(qk1, aQ, b1, qk1);
        }}
      }}
      const float pr = pref_s[row];
      const uint rr = rid_s[row];
      const bool rv = row < rem;
      const uint c0 = k_col0 + fn, c1 = k_col0 + 8u + fn;
      simdgroup_half8x8 mh0, mh1;
      mh0.thread_elements()[0] = (rv && c0 <= row && rr == rid_s[c0]) ? half(W6G_QSCALE * exp2(pr - pref_s[c0]) * qk0.thread_elements()[0]) : 0.0h;
      mh0.thread_elements()[1] = (rv && c0 + 1u <= row && rr == rid_s[c0 + 1u]) ? half(W6G_QSCALE * exp2(pr - pref_s[c0 + 1u]) * qk0.thread_elements()[1]) : 0.0h;
      mh1.thread_elements()[0] = (rv && c1 <= row && rr == rid_s[c1]) ? half(W6G_QSCALE * exp2(pr - pref_s[c1]) * qk1.thread_elements()[0]) : 0.0h;
      mh1.thread_elements()[1] = (rv && c1 + 1u <= row && rr == rid_s[c1 + 1u]) ? half(W6G_QSCALE * exp2(pr - pref_s[c1 + 1u]) * qk1.thread_elements()[1]) : 0.0h;
      simdgroup_store(mh0, mqk_ch + ulong(base_dt + sr * 8u) * ulong(W6G_BT) + ulong(k_col0), ulong(W6G_BT), ulong2(0), false);
      simdgroup_store(mh1, mqk_ch + ulong(base_dt + sr * 8u) * ulong(W6G_BT) + ulong(k_col0 + 8u), ulong(W6G_BT), ulong2(0), false);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  // 4. M = I + tril_strict(beta * D * (K @ K^T)) -> T = M^(-1) in-place.
  {{
    simdgroup_float8x8 kk[4];
    #pragma clang loop unroll(full)
    for (uint kt = 0u; kt < 4u; ++kt) kk[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ik = 0u; ik < 16u; ++ik) {{
      simdgroup_half8x8 aK;
      simdgroup_load(aK, K_s + (sg * 8u) * KS + ik * 8u, KS, ulong2(0), false);
      #pragma clang loop unroll(full)
      for (uint kt = 0u; kt < 4u; ++kt) {{
        if (kt <= sg) {{
          simdgroup_half8x8 bK;
          simdgroup_load(bK, K_s + (kt * 8u) * KS + ik * 8u, KS, ulong2(0), true);
          simdgroup_multiply_accumulate(kk[kt], aK, bK, kk[kt]);
        }}
      }}
    }}
    const uint row = sg * 8u + fm;
    const float b_row = (row < rem) ? b_s[row] : 0.0f;
    const float pr = pref_s[row];
    const uint rr = rid_s[row];
    #pragma clang loop unroll(full)
    for (uint kt = 0u; kt < 4u; ++kt) {{
      const uint c0 = kt * 8u + fn, c1 = c0 + 1u;
      M_s[row * MS + c0] = (c0 < row) ? ((rr == rid_s[c0]) ? (b_row * exp2(pr - pref_s[c0]) * kk[kt].thread_elements()[0]) : 0.0f) : ((c0 == row) ? 1.0f : 0.0f);
      M_s[row * MS + c1] = (c1 < row) ? ((rr == rid_s[c1]) ? (b_row * exp2(pr - pref_s[c1]) * kk[kt].thread_elements()[1]) : 0.0f) : ((c1 == row) ? 1.0f : 0.0f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    w6g_invert_tril_32x32(M_s, B_s, sg, lane);
  }}

  // Cache SG's row-slice of T (kb = 0..sg) in registers: th = half(T) for U; tw = half(T * diag(beta * G_pref)
  // / w_rs[row]) for W, where the FP32 row max-abs w_rs keeps FP16-subnormal decays (e.g. exp(-18)) in FP32.
  simdgroup_half8x8 th0, th1, th2, th3, tw0, tw1, tw2, tw3;
  float w_rs = 0.0f;
  {{
    simdgroup_float8x8 tf0, tf1, tf2, tf3;
    simdgroup_load(tf0, M_s + (sg * 8u) * MS + 0u, MS, ulong2(0), false); th0 = w6g_f2h(tf0); w_rs = w6g_tcol(tf0, cg_s, fn, w_rs);
    if (sg >= 1u) {{ simdgroup_load(tf1, M_s + (sg * 8u) * MS + 8u, MS, ulong2(0), false); th1 = w6g_f2h(tf1); w_rs = w6g_tcol(tf1, cg_s, 8u + fn, w_rs); }}
    if (sg >= 2u) {{ simdgroup_load(tf2, M_s + (sg * 8u) * MS + 16u, MS, ulong2(0), false); th2 = w6g_f2h(tf2); w_rs = w6g_tcol(tf2, cg_s, 16u + fn, w_rs); }}
    if (sg >= 3u) {{ simdgroup_load(tf3, M_s + (sg * 8u) * MS + 24u, MS, ulong2(0), false); th3 = w6g_f2h(tf3); w_rs = w6g_tcol(tf3, cg_s, 24u + fn, w_rs); }}
    w_rs = max(w_rs, simd_shuffle_xor(w_rs, ushort(1)));
    w_rs = max(w_rs, simd_shuffle_xor(w_rs, ushort(8)));
    const float t_inv = (w_rs >= 1.17549435e-38f) ? (1.0f / w_rs) : 0.0f;  // FLT_MIN: 1 / w_rs stays finite
    tw0 = w6g_f2h_s(tf0, t_inv);
    if (sg >= 1u) tw1 = w6g_f2h_s(tf1, t_inv);
    if (sg >= 2u) tw2 = w6g_f2h_s(tf2, t_inv);
    if (sg >= 3u) tw3 = w6g_f2h_s(tf3, t_inv);
  }}

  // 5. W = w_rs * (tw @ K) kept in FP32 (16 col-tiles); per-row w_sc = max|W| / 1024 -> w_out = half(W / w_sc)
  //    in [-1024, 1024] (0 FP16 subnormal flush / overflow) and ginfo[65 + row] = w_sc.
  device half* w_ch = w_out + ch_idx * ulong(W6G_BT * W6G_DK);
  {{
    simdgroup_float8x8 wa[16];
    #pragma clang loop unroll(full)
    for (uint cb = 0u; cb < 16u; ++cb) wa[cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kb = 0u; kb <= sg; ++kb) {{
      const simdgroup_half8x8 tw = (kb == 0u) ? tw0 : ((kb == 1u) ? tw1 : ((kb == 2u) ? tw2 : tw3));
      #pragma clang loop unroll(full)
      for (uint cb = 0u; cb < 16u; ++cb) {{
        simdgroup_half8x8 kt;
        simdgroup_load(kt, K_s + (kb * 8u) * KS + cb * 8u, KS, ulong2(0), false);
        simdgroup_multiply_accumulate(wa[cb], tw, kt, wa[cb]);
      }}
    }}
    float wmax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint cb = 0u; cb < 16u; ++cb) wmax = max(wmax, max(abs(wa[cb].thread_elements()[0]), abs(wa[cb].thread_elements()[1])));
    wmax = max(wmax, simd_shuffle_xor(wmax, ushort(1)));
    wmax = max(wmax, simd_shuffle_xor(wmax, ushort(8)));
    // w_sc floored at FLT_MIN (never FTZ-flushed); w_inv = min(w_rs / FLT_MIN, 1024 / wmax) matches w_sc * w_inv == w_rs algebraically (<= 1 ULP in FP32).
    const float w_sc = (wmax > 0.0f) ? max((w_rs * wmax) * (1.0f / 1024.0f), 1.17549435e-38f) : 1.0f;
    const float w_inv = (wmax > 0.0f) ? min(w_rs * 8.50705917e37f, 1024.0f / wmax) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint cb = 0u; cb < 16u; ++cb) {{
      simdgroup_store(w6g_f2h_s(wa[cb], w_inv), w_ch + ulong(sg * 8u) * ulong(W6G_DK) + ulong(cb * 8u), ulong(W6G_DK), ulong2(0), false);
    }}
    if ((lane & 9u) == 0u) ginfo_out[ch_idx * ulong(W6G_GINFO_STRIDE) + 65ul + ulong(sg * 8u + fm)] = w_sc;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 6. V shift-register conv4 + silu * beta (FP32) -> per-8-row-block scale vv_sc_s[sg] = max(max|vv| / 32768, 1)
  //    -> K_s = half(vv / vv_sc) -> U = sum_kb (T[:, kb] @ V_hat[kb]) * vv_sc_s[kb] accumulated in FP32 -> u_out.
  //    Single streaming pass stages half(vv) (vv_sc == 1); only an SG with max|vv| > 32768 re-stages its 8 rows.
  {{
    const uint dt0 = sg * 8u, cv = 2u * W6G_KEY + h * W6G_DV + 4u * lane;
    const float vmax = w6g_stage_v(K_s, proj, cs_in, cw, b_s, t0, dt0, rem, cv, lane, 1.0f);
    const float vv_sc = max(simd_max(vmax) * (1.0f / 32768.0f), 1.0f);
    if (lane == 0u) vv_sc_s[sg] = vv_sc;
    if (vv_sc > 1.0f) w6g_stage_v(K_s, proj, cs_in, cw, b_s, t0, dt0, rem, cv, lane, vv_sc);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* u_ch = u_out + ch_idx * ulong(W6G_BT * W6G_DV);
  for (uint cb = 0u; cb < W6G_DV / 8u; cb += 4u) {{
    simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u1 = u0, u2 = u0, u3 = u0;
    for (uint kb = 0u; kb <= sg; ++kb) {{
      const simdgroup_half8x8 th = (kb == 0u) ? th0 : ((kb == 1u) ? th1 : ((kb == 2u) ? th2 : th3));
      simdgroup_half8x8 v0, v1, v2, v3; threadgroup const half* vk = K_s + (kb * 8u) * KS + cb * 8u;
      simdgroup_load(v0, vk, KS, ulong2(0), false); simdgroup_load(v1, vk + 8u, KS, ulong2(0), false);
      simdgroup_load(v2, vk + 16u, KS, ulong2(0), false); simdgroup_load(v3, vk + 24u, KS, ulong2(0), false);
      const float vs = vv_sc_s[kb];
      if (vs == 1.0f) {{
        simdgroup_multiply_accumulate(u0, th, v0, u0); simdgroup_multiply_accumulate(u1, th, v1, u1);
        simdgroup_multiply_accumulate(u2, th, v2, u2); simdgroup_multiply_accumulate(u3, th, v3, u3);
      }} else {{
        simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a1 = a0, a2 = a0, a3 = a0;
        simdgroup_multiply_accumulate(a0, th, v0, a0); simdgroup_multiply_accumulate(a1, th, v1, a1);
        simdgroup_multiply_accumulate(a2, th, v2, a2); simdgroup_multiply_accumulate(a3, th, v3, a3);
        w6g_acc_s(u0, a0, vs); w6g_acc_s(u1, a1, vs); w6g_acc_s(u2, a2, vs); w6g_acc_s(u3, a3, vs);
      }}
    }}
    simdgroup_store(u0, u_ch + ulong(sg * 8u) * ulong(W6G_DV) + ulong((cb + 0u) * 8u), ulong(W6G_DV), ulong2(0), false);
    simdgroup_store(u1, u_ch + ulong(sg * 8u) * ulong(W6G_DV) + ulong((cb + 1u) * 8u), ulong(W6G_DV), ulong2(0), false);
    simdgroup_store(u2, u_ch + ulong(sg * 8u) * ulong(W6G_DV) + ulong((cb + 2u) * 8u), ulong(W6G_DV), ulong2(0), false);
    simdgroup_store(u3, u_ch + ulong(sg * 8u) * ulong(W6G_DV) + ulong((cb + 3u) * 8u), ulong(W6G_DV), ulong2(0), false);
  }}

  // 7. Bit-exact conv_roll_pf writeback on the final chunk only (unique channel owners, 0 races).
  if (c == n_chunks - 1u) {{
    w6g_conv_roll_pf(cs_in, proj, cs_out, mc, 2u * W6G_KEY + h * W6G_DV + tid);
    if (owns_kh) {{
      w6g_conv_roll_pf(cs_in, proj, cs_out, mc, kh * W6G_DK + tid);
      w6g_conv_roll_pf(cs_in, proj, cs_out, mc, W6G_KEY + kh * W6G_DK + tid);
    }}
  }}
}}
"#
    );

    emit_recur_kernel(&mut s);
    s
}

/// Emit Kernel 2 (`k_gdn_pipe_recur_w6g`): `DB = 16`, `2 SG-rows x 2 SG-cols`, `8` explicit SSA
/// FP32 `simdgroup_float8x8` tiles `s0..s7` (`16` FP32/lane, zero spill, `12,168 B` TGSM).
fn emit_recur_kernel(s: &mut String) {
    writeln!(
        s,
        r#"
// Kernel 2: Wave 6L-1 Chunkwise WY MMA recurrence (DB = 16, 2x2 SGs, 8 SSA s0..s7, 12,168 B TGSM).
// Grid: (DV / 16, HV, 1) x 128 for all mc >= 1; dynamic per-SG s_sc / per-SG-row v_sc prevent FP16 overflow.
kernel void {W6G_RECUR_KERNEL}(
    device const float* u_in [[buffer(0)]],
    device const half* w_in [[buffer(1)]],
    device const half* q_in [[buffer(2)]],
    device const half* k_in [[buffer(3)]],
    device const half* mqk_in [[buffer(4)]],
    device const float* ginfo_in [[buffer(5)]],
    device float* S [[buffer(6)]],
    device float* y_out [[buffer(7)]],
    constant uint& mc [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {{
  if (mc == 0u) return;
  constexpr uint XS = 136u, VS = 36u, RS = 36u;
  alignas(16) threadgroup half X_s[32u * XS];
  alignas(16) threadgroup half V_s[16u * VS];
  alignas(16) threadgroup float R_s[16u * RS];
  threadgroup float vsc_s[2u];

  const uint dv0 = tgp.x * W6G_PIPE_DB, h = tgp.y;
  if (h >= W6G_HV || dv0 >= W6G_DV) return;
  const uint kh = h / (W6G_HV / W6G_HK);
  const uint sr = sg >> 1u, scg = sg & 1u;
  const uint dv_sg = dv0 + sr * 8u, k_off = scg * 64u;
  const uint n_chunks = (mc + W6G_BT - 1u) / W6G_BT;
  const uint fn = w6g_mma_coord(lane).x;

  device float* s_ptr = S + ulong(h * W6G_DV + dv_sg) * ulong(W6G_DK) + ulong(k_off);
  simdgroup_float8x8 s0, s1, s2, s3, s4, s5, s6, s7;"#
    )
    .unwrap();
    for k in 0..8usize {
        writeln!(
            s,
            "  simdgroup_load(s{k}, s_ptr + {}ul, ulong(W6G_DK), ulong2(0), false);",
            k * 8
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"
  for (uint c = 0u; c < n_chunks; ++c) {{
    const uint rem = min(W6G_BT, mc - c * W6G_BT);
    const ulong ch_idx = ulong(c) * ulong(W6G_HV) + ulong(h);
    const ulong kh_idx = ulong(c) * ulong(W6G_HK) + ulong(kh);
    device const float* u_c = u_in + ch_idx * ulong(W6G_BT * W6G_DV) + ulong(dv_sg);
    device const half* w_c = w_in + ch_idx * ulong(W6G_BT * W6G_DK);
    device const half* q_c = q_in + kh_idx * ulong(W6G_BT * W6G_DK);
    device const half* k_c = k_in + kh_idx * ulong(W6G_BT * W6G_DK);
    device const half* mqk_c = mqk_in + ch_idx * ulong(W6G_BT * W6G_BT);
    device const float* gi = ginfo_in + ch_idx * ulong(W6G_GINFO_STRIDE);
    const float gl = gi[0];
    device float* y_base = y_out + ulong(c * W6G_BT) * ulong(W6G_GY) + ulong(h * W6G_DV + dv_sg);

    float smax = 0.0f;
    smax = max(smax, max(abs(s0.thread_elements()[0]), abs(s0.thread_elements()[1])));
    smax = max(smax, max(abs(s1.thread_elements()[0]), abs(s1.thread_elements()[1])));
    smax = max(smax, max(abs(s2.thread_elements()[0]), abs(s2.thread_elements()[1])));
    smax = max(smax, max(abs(s3.thread_elements()[0]), abs(s3.thread_elements()[1])));
    smax = max(smax, max(abs(s4.thread_elements()[0]), abs(s4.thread_elements()[1])));
    smax = max(smax, max(abs(s5.thread_elements()[0]), abs(s5.thread_elements()[1])));
    smax = max(smax, max(abs(s6.thread_elements()[0]), abs(s6.thread_elements()[1])));
    smax = max(smax, max(abs(s7.thread_elements()[0]), abs(s7.thread_elements()[1])));
    const float s_sc = max(simd_max(smax) * (1.0f / 32768.0f), 1.0f);
    const float s_inv = 1.0f / s_sc;

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {{
      const uint p = tid + j * W6G_NT;
      const uint r = p >> 4u, c8 = p & 15u;
      *(threadgroup uint4*)(X_s + r * XS + c8 * 8u) =
          *(const device uint4*)(w_c + ulong(r) * ulong(W6G_DK) + ulong(c8 * 8u));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 p0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 p1 = p0, p2 = p0, p3 = p0;"#
    )
    .unwrap();
    for k in 0..8usize {
        let ko = k * 8;
        writeln!(
            s,
            "    {{ simdgroup_half8x8 sh = w6g_f2h_s(s{k}, s_inv), w0, w1, w2, w3; \
             simdgroup_load(w0, X_s + 0u*XS + k_off + {ko}u, XS, ulong2(0), true); \
             simdgroup_load(w1, X_s + 8u*XS + k_off + {ko}u, XS, ulong2(0), true); \
             simdgroup_load(w2, X_s + 16u*XS + k_off + {ko}u, XS, ulong2(0), true); \
             simdgroup_load(w3, X_s + 24u*XS + k_off + {ko}u, XS, ulong2(0), true); \
             simdgroup_multiply_accumulate(p0, sh, w0, p0); \
             simdgroup_multiply_accumulate(p1, sh, w1, p1); \
             simdgroup_multiply_accumulate(p2, sh, w2, p2); \
             simdgroup_multiply_accumulate(p3, sh, w3, p3); }}"
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"    // Restore s_sc and the per-row FP32 W scale w_sc[t] = ginfo[65 + t] before subtracting from U.
    p0.thread_elements()[0] *= s_sc * gi[65u + 0u + fn];  p0.thread_elements()[1] *= s_sc * gi[65u + 1u + fn];
    p1.thread_elements()[0] *= s_sc * gi[65u + 8u + fn];  p1.thread_elements()[1] *= s_sc * gi[65u + 9u + fn];
    p2.thread_elements()[0] *= s_sc * gi[65u + 16u + fn]; p2.thread_elements()[1] *= s_sc * gi[65u + 17u + fn];
    p3.thread_elements()[0] *= s_sc * gi[65u + 24u + fn]; p3.thread_elements()[1] *= s_sc * gi[65u + 25u + fn];
    if (scg == 1u) {{
      simdgroup_store(p0, R_s + (sr * 8u) * RS + 0u, RS, ulong2(0), false);
      simdgroup_store(p1, R_s + (sr * 8u) * RS + 8u, RS, ulong2(0), false);
      simdgroup_store(p2, R_s + (sr * 8u) * RS + 16u, RS, ulong2(0), false);
      simdgroup_store(p3, R_s + (sr * 8u) * RS + 24u, RS, ulong2(0), false);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {{
      const uint p = tid + j * W6G_NT;
      const uint r = p >> 4u, c8 = p & 15u;
      *(threadgroup uint4*)(X_s + r * XS + c8 * 8u) =
          *(const device uint4*)(q_c + ulong(r) * ulong(W6G_DK) + ulong(c8 * 8u));
    }}
    if (scg == 0u) {{
      simdgroup_float8x8 r0, r1, r2, r3, u0, u1, u2, u3;
      simdgroup_load(r0, R_s + (sr * 8u) * RS + 0u, RS, ulong2(0), false);
      simdgroup_load(r1, R_s + (sr * 8u) * RS + 8u, RS, ulong2(0), false);
      simdgroup_load(r2, R_s + (sr * 8u) * RS + 16u, RS, ulong2(0), false);
      simdgroup_load(r3, R_s + (sr * 8u) * RS + 24u, RS, ulong2(0), false);
      simdgroup_load(u0, u_c + 0ul * ulong(W6G_DV), ulong(W6G_DV), ulong2(0), true);
      simdgroup_load(u1, u_c + 8ul * ulong(W6G_DV), ulong(W6G_DV), ulong2(0), true);
      simdgroup_load(u2, u_c + 16ul * ulong(W6G_DV), ulong(W6G_DV), ulong2(0), true);
      simdgroup_load(u3, u_c + 24ul * ulong(W6G_DV), ulong(W6G_DV), ulong2(0), true);
      u0.thread_elements()[0] -= (p0.thread_elements()[0] + r0.thread_elements()[0]);
      u0.thread_elements()[1] -= (p0.thread_elements()[1] + r0.thread_elements()[1]);
      u1.thread_elements()[0] -= (p1.thread_elements()[0] + r1.thread_elements()[0]);
      u1.thread_elements()[1] -= (p1.thread_elements()[1] + r1.thread_elements()[1]);
      u2.thread_elements()[0] -= (p2.thread_elements()[0] + r2.thread_elements()[0]);
      u2.thread_elements()[1] -= (p2.thread_elements()[1] + r2.thread_elements()[1]);
      u3.thread_elements()[0] -= (p3.thread_elements()[0] + r3.thread_elements()[0]);
      u3.thread_elements()[1] -= (p3.thread_elements()[1] + r3.thread_elements()[1]);
      float vmax = 0.0f;
      vmax = max(vmax, max(abs(u0.thread_elements()[0]), abs(u0.thread_elements()[1])));
      vmax = max(vmax, max(abs(u1.thread_elements()[0]), abs(u1.thread_elements()[1])));
      vmax = max(vmax, max(abs(u2.thread_elements()[0]), abs(u2.thread_elements()[1])));
      vmax = max(vmax, max(abs(u3.thread_elements()[0]), abs(u3.thread_elements()[1])));
      const float v_sc_loc = max(simd_max(vmax) * (1.0f / 32768.0f), 1.0f);
      const float v_inv = 1.0f / v_sc_loc;
      if (lane == 0u) vsc_s[sr] = v_sc_loc;
      simdgroup_store(w6g_f2h_s(u0, v_inv), V_s + (sr * 8u) * VS + 0u, VS, ulong2(0), false);
      simdgroup_store(w6g_f2h_s(u1, v_inv), V_s + (sr * 8u) * VS + 8u, VS, ulong2(0), false);
      simdgroup_store(w6g_f2h_s(u2, v_inv), V_s + (sr * 8u) * VS + 16u, VS, ulong2(0), false);
      simdgroup_store(w6g_f2h_s(u3, v_inv), V_s + (sr * 8u) * VS + 24u, VS, ulong2(0), false);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v_sc = vsc_s[sr];

    simdgroup_float8x8 y0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 y1 = y0, y2 = y0, y3 = y0;"#
    )
    .unwrap();
    for k in 0..8usize {
        let ko = k * 8;
        writeln!(
            s,
            "    {{ simdgroup_half8x8 sh = w6g_f2h_s(s{k}, s_inv), q0, q1, q2, q3; \
             simdgroup_load(q0, X_s + 0u*XS + k_off + {ko}u, XS, ulong2(0), true); \
             simdgroup_load(q1, X_s + 8u*XS + k_off + {ko}u, XS, ulong2(0), true); \
             simdgroup_load(q2, X_s + 16u*XS + k_off + {ko}u, XS, ulong2(0), true); \
             simdgroup_load(q3, X_s + 24u*XS + k_off + {ko}u, XS, ulong2(0), true); \
             simdgroup_multiply_accumulate(y0, sh, q0, y0); \
             simdgroup_multiply_accumulate(y1, sh, q1, y1); \
             simdgroup_multiply_accumulate(y2, sh, q2, y2); \
             simdgroup_multiply_accumulate(y3, sh, q3, y3); }}"
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"    y0.thread_elements()[0] *= s_sc * gi[1u + 0u + fn];  y0.thread_elements()[1] *= s_sc * gi[1u + 1u + fn];
    y1.thread_elements()[0] *= s_sc * gi[1u + 8u + fn];  y1.thread_elements()[1] *= s_sc * gi[1u + 9u + fn];
    y2.thread_elements()[0] *= s_sc * gi[1u + 16u + fn]; y2.thread_elements()[1] *= s_sc * gi[1u + 17u + fn];
    y3.thread_elements()[0] *= s_sc * gi[1u + 24u + fn]; y3.thread_elements()[1] *= s_sc * gi[1u + 25u + fn];

    simdgroup_half8x8 vnh0, vnh1, vnh2, vnh3;
    simdgroup_load(vnh0, V_s + (sr * 8u) * VS + 0u, VS, ulong2(0), false);
    simdgroup_load(vnh1, V_s + (sr * 8u) * VS + 8u, VS, ulong2(0), false);
    simdgroup_load(vnh2, V_s + (sr * 8u) * VS + 16u, VS, ulong2(0), false);
    simdgroup_load(vnh3, V_s + (sr * 8u) * VS + 24u, VS, ulong2(0), false);
    if (scg == 0u) {{
      simdgroup_half8x8 mb;
      simdgroup_float8x8 mv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(mb, mqk_c + 0ul*ulong(W6G_BT) + 0ul, ulong(W6G_BT), ulong2(0), true);  simdgroup_multiply_accumulate(mv, vnh0, mb, mv);
      y0.thread_elements()[0] = fma(mv.thread_elements()[0], v_sc, y0.thread_elements()[0]);
      y0.thread_elements()[1] = fma(mv.thread_elements()[1], v_sc, y0.thread_elements()[1]);
      mv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(mb, mqk_c + 8ul*ulong(W6G_BT) + 0ul, ulong(W6G_BT), ulong2(0), true);  simdgroup_multiply_accumulate(mv, vnh0, mb, mv);
      simdgroup_load(mb, mqk_c + 8ul*ulong(W6G_BT) + 8ul, ulong(W6G_BT), ulong2(0), true);  simdgroup_multiply_accumulate(mv, vnh1, mb, mv);
      y1.thread_elements()[0] = fma(mv.thread_elements()[0], v_sc, y1.thread_elements()[0]);
      y1.thread_elements()[1] = fma(mv.thread_elements()[1], v_sc, y1.thread_elements()[1]);
      mv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(mb, mqk_c + 16ul*ulong(W6G_BT) + 0ul, ulong(W6G_BT), ulong2(0), true); simdgroup_multiply_accumulate(mv, vnh0, mb, mv);
      simdgroup_load(mb, mqk_c + 16ul*ulong(W6G_BT) + 8ul, ulong(W6G_BT), ulong2(0), true); simdgroup_multiply_accumulate(mv, vnh1, mb, mv);
      simdgroup_load(mb, mqk_c + 16ul*ulong(W6G_BT) + 16ul, ulong(W6G_BT), ulong2(0), true); simdgroup_multiply_accumulate(mv, vnh2, mb, mv);
      y2.thread_elements()[0] = fma(mv.thread_elements()[0], v_sc, y2.thread_elements()[0]);
      y2.thread_elements()[1] = fma(mv.thread_elements()[1], v_sc, y2.thread_elements()[1]);
    }} else {{
      simdgroup_half8x8 mb;
      simdgroup_float8x8 mv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(mb, mqk_c + 24ul*ulong(W6G_BT) + 0ul, ulong(W6G_BT), ulong2(0), true); simdgroup_multiply_accumulate(mv, vnh0, mb, mv);
      simdgroup_load(mb, mqk_c + 24ul*ulong(W6G_BT) + 8ul, ulong(W6G_BT), ulong2(0), true); simdgroup_multiply_accumulate(mv, vnh1, mb, mv);
      simdgroup_load(mb, mqk_c + 24ul*ulong(W6G_BT) + 16ul, ulong(W6G_BT), ulong2(0), true); simdgroup_multiply_accumulate(mv, vnh2, mb, mv);
      simdgroup_load(mb, mqk_c + 24ul*ulong(W6G_BT) + 24ul, ulong(W6G_BT), ulong2(0), true); simdgroup_multiply_accumulate(mv, vnh3, mb, mv);
      y3.thread_elements()[0] = fma(mv.thread_elements()[0], v_sc, y3.thread_elements()[0]);
      y3.thread_elements()[1] = fma(mv.thread_elements()[1], v_sc, y3.thread_elements()[1]);
      simdgroup_store(y0, R_s + (sr * 8u) * RS + 0u, RS, ulong2(0), false);
      simdgroup_store(y1, R_s + (sr * 8u) * RS + 8u, RS, ulong2(0), false);
      simdgroup_store(y2, R_s + (sr * 8u) * RS + 16u, RS, ulong2(0), false);
      simdgroup_store(y3, R_s + (sr * 8u) * RS + 24u, RS, ulong2(0), false);
    }}
    vnh0.thread_elements()[0] = half(float(vnh0.thread_elements()[0]) * gi[33u + 0u + fn]);
    vnh0.thread_elements()[1] = half(float(vnh0.thread_elements()[1]) * gi[33u + 1u + fn]);
    vnh1.thread_elements()[0] = half(float(vnh1.thread_elements()[0]) * gi[33u + 8u + fn]);
    vnh1.thread_elements()[1] = half(float(vnh1.thread_elements()[1]) * gi[33u + 9u + fn]);
    vnh2.thread_elements()[0] = half(float(vnh2.thread_elements()[0]) * gi[33u + 16u + fn]);
    vnh2.thread_elements()[1] = half(float(vnh2.thread_elements()[1]) * gi[33u + 17u + fn]);
    vnh3.thread_elements()[0] = half(float(vnh3.thread_elements()[0]) * gi[33u + 24u + fn]);
    vnh3.thread_elements()[1] = half(float(vnh3.thread_elements()[1]) * gi[33u + 25u + fn]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {{
      const uint p = tid + j * W6G_NT;
      const uint r = p >> 4u, c8 = p & 15u;
      *(threadgroup uint4*)(X_s + r * XS + c8 * 8u) =
          *(const device uint4*)(k_c + ulong(r) * ulong(W6G_DK) + ulong(c8 * 8u));
    }}
    if (scg == 0u) {{
      simdgroup_float8x8 r0, r1, r2, r3;
      simdgroup_load(r0, R_s + (sr * 8u) * RS + 0u, RS, ulong2(0), false);
      simdgroup_load(r1, R_s + (sr * 8u) * RS + 8u, RS, ulong2(0), false);
      simdgroup_load(r2, R_s + (sr * 8u) * RS + 16u, RS, ulong2(0), false);
      simdgroup_load(r3, R_s + (sr * 8u) * RS + 24u, RS, ulong2(0), false);
      y0.thread_elements()[0] += r0.thread_elements()[0]; y0.thread_elements()[1] += r0.thread_elements()[1];
      y1.thread_elements()[0] += r1.thread_elements()[0]; y1.thread_elements()[1] += r1.thread_elements()[1];
      y2.thread_elements()[0] += r2.thread_elements()[0]; y2.thread_elements()[1] += r2.thread_elements()[1];
      y3.thread_elements()[0] += r3.thread_elements()[0]; y3.thread_elements()[1] += r3.thread_elements()[1];
      w6g_store_y_tile(y0, y_base, R_s + (sr * 8u) * RS, 0u, rem, lane);
      w6g_store_y_tile(y1, y_base, R_s + (sr * 8u) * RS, 1u, rem, lane);
      w6g_store_y_tile(y2, y_base, R_s + (sr * 8u) * RS, 2u, rem, lane);
      w6g_store_y_tile(y3, y_base, R_s + (sr * 8u) * RS, 3u, rem, lane);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"#
    )
    .unwrap();
    for k in 0..8usize {
        let ko = k * 8;
        writeln!(
            s,
            "    {{ simdgroup_float8x8 ds = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
             simdgroup_half8x8 k0, k1, k2, k3; \
             simdgroup_load(k0, X_s + 0u*XS + k_off + {ko}u, XS, ulong2(0), false); \
             simdgroup_load(k1, X_s + 8u*XS + k_off + {ko}u, XS, ulong2(0), false); \
             simdgroup_load(k2, X_s + 16u*XS + k_off + {ko}u, XS, ulong2(0), false); \
             simdgroup_load(k3, X_s + 24u*XS + k_off + {ko}u, XS, ulong2(0), false); \
             simdgroup_multiply_accumulate(ds, vnh0, k0, ds); \
             simdgroup_multiply_accumulate(ds, vnh1, k1, ds); \
             simdgroup_multiply_accumulate(ds, vnh2, k2, ds); \
             simdgroup_multiply_accumulate(ds, vnh3, k3, ds); \
             s{k}.thread_elements()[0] = fma(ds.thread_elements()[0], v_sc, s{k}.thread_elements()[0] * gl); \
             s{k}.thread_elements()[1] = fma(ds.thread_elements()[1], v_sc, s{k}.thread_elements()[1] * gl); }}"
        )
        .unwrap();
    }
    writeln!(
        s,
        "    if (c + 1u < n_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);"
    )
    .unwrap();
    writeln!(s, "  }}").unwrap();
    for k in 0..8usize {
        writeln!(
            s,
            "  simdgroup_store(s{k}, s_ptr + {}ul, ulong(W6G_DK), ulong2(0), false);",
            k * 8
        )
        .unwrap();
    }
    writeln!(s, "}}").unwrap();
}
