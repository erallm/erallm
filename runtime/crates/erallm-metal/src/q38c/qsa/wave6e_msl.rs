//! ADR-0003 Metal Wave 6E-1 / Wave 6J-1 MSL (additive): standalone `wave6e_qsa.metal` library, compiled only
//! when `ERALLM_METAL_WAVE6_QSA_MASKED=1` (`Kern::bind_wave6e`) and always dumped for offline `xcrun metal -Werror`
//! audit. Re-emits the attention prelude (`norm_rope`, `kv_ld8`) exactly like `wave3_qsa.metal` and adds two kernels.
//!
//! `k_attn_pf_qsa_masked_w6e` (`BQ = 64`, `BK = 32`, 8 simdgroups): register-resident `half2 Qfrag[32]` and
//! `float2 Ofrag[32]` (never `simdgroup_float8x8` arrays, avoiding register spills) using `simdgroup_half8x8` MMA
//! inside `w6e_mma_h16`, one shared FP16 `K^T` / `V` tile (`20,480 B`), `exp2` online softmax with exact zero-denom
//! guard for all-masked rows, and reverse-`tqx` scheduling. Operates under the explicit finite-range FP16 MMA contract
//! (`|Q|, |K|, |V| <= 32768`, finite inputs, matching Apple MPS / MLX SDPA / CUDA `qsa_v2_kernels.cu` per `mem_2f32b23a`),
//! with zero synthetic extreme-value or subnormal scalar fallback loops in the hot MMA kernel. Supports dense prefix
//! (`is_sparse = 0`) and tile-aligned sparse suffix (`sub_off = n_dense`, `is_sparse = 1`) via chunk-local `t0`.

use super::wave6e::{
    W6E_ATTN_KERNEL, W6E_BK, W6E_BQ, W6E_IX_SCORE_KERNEL, W6E_IX_SKIP_KERNEL,
    W6E_IX_TOPK_MASK_KERNEL, W6E_NPW, W6E_SKIP_STRIDE,
};

/// Wave 6L-1 fused QSA prefill indexer kernels (exact `dot(float4)`+`simd_sum` score + register radix topk->qmask + skip).
/// Emitted before `k_attn_pf_qsa_masked_w6e` so `kb_copy` only duplicates the KV-reading attention kernel.
fn ix_kernels_msl(cfg: &crate::model_cfg::ModelCfg) -> String {
    let (ixh, ixkvh, ixd, ixr) = (cfg.idx_nh, cfg.idx_kvh, cfg.idx_hd, cfg.idx_cr);
    assert!(
        ixh == 4 && ixkvh == 1 && ixd == 128 && ixr == 4,
        "wave6e ix_kernels_msl: unsupported indexer dims idx_nh={ixh} idx_kvh={ixkvh} idx_hd={ixd} idx_cr={ixr}"
    );
    format!(
        r#"
constant constexpr uint W6E_IXH = {ixh}u, W6E_IXD = {ixd}u, W6E_IXR = {ixr}u;
inline uint w6e_ix_okey(float f) {{
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}}
inline uint w6e_ix_xscan8(uint v, threadgroup uint* t8, uint sg, uint lane) {{
  const uint x = simd_prefix_exclusive_sum(v);
  if (lane == 31u) t8[sg] = x + v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint off = 0u;
  for (uint k = 0u; k < sg; k++) off += t8[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return off + x;
}}

// Wave 6L-1 exact dot(float4)+simd_sum indexer score: grid (ceil(cnt_max / 16), ceil(sub_m / 32), 1) x 128 thr.
// cfg = (tt0, sub_m, sc_stride, 0). TGSM = 8,192 B (K_s[16][128], 1 barrier); 0-ULP identical to k_ix_score_pf.
kernel void {W6E_IX_SCORE_KERNEL}(
    device const float* iq [[buffer(0)]],
    device const float* ik [[buffer(1)]],
    device float* sc [[buffer(2)]],
    device const uint* ctl [[buffer(3)]],
    constant uint4& cfg [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  const uint tt0 = cfg.x, sub_m = cfg.y, sc_stride = cfg.z;
  const uint pos_base = ctl[0] + tt0;
  const uint b0 = tgp.x * 16u, t0 = tgp.y * 32u;
  const uint cnt_max = (pos_base + sub_m) / W6E_IXR;
  if (t0 >= sub_m || b0 >= cnt_max) return;
  const uint tb = min(32u, sub_m - t0);
  const uint bb = min(16u, cnt_max - b0);
  if (b0 >= (pos_base + t0 + tb) / W6E_IXR) return;

  alignas(16) threadgroup float4 K_s[16u * 32u];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {{
    const uint r = sg * 4u + j;
    K_s[r * 32u + lane] = (r < bb)
        ? ((device const float4*)(ik + ulong(b0 + r) * ulong(W6E_IXD)))[lane]
        : float4(0.0f);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_sq = rsqrt(float(W6E_IXD));
  for (uint dr = 0u; dr < 8u; ++dr) {{
    const uint tr = sg * 8u + dr;
    if (tr >= tb) break;
    const uint cnt_t = (pos_base + t0 + tr + 1u) / W6E_IXR;
    if (b0 >= cnt_t) continue;
    const uint k_lim = min(bb, cnt_t - b0);
    const ulong qbase = ulong((t0 + tr) * W6E_IXH) * ulong(W6E_IXD);
    const float4 q0 = ((device const float4*)(iq + qbase + 0ul * ulong(W6E_IXD)))[lane];
    const float4 q1 = ((device const float4*)(iq + qbase + 1ul * ulong(W6E_IXD)))[lane];
    const float4 q2 = ((device const float4*)(iq + qbase + 2ul * ulong(W6E_IXD)))[lane];
    const float4 q3 = ((device const float4*)(iq + qbase + 3ul * ulong(W6E_IXD)))[lane];
    float out_val = 0.0f;
    for (uint j = 0u; j < k_lim; ++j) {{
      const float4 kv = K_s[j * 32u + lane];
      const float s0 = simd_sum(dot(q0, kv));
      const float s1 = simd_sum(dot(q1, kv));
      const float s2 = simd_sum(dot(q2, kv));
      const float s3 = simd_sum(dot(q3, kv));
      float tot = 0.0f;
      tot += max(s0, 0.0f);
      tot += max(s1, 0.0f);
      tot += max(s2, 0.0f);
      tot += max(s3, 0.0f);
      if (lane == j) out_val = tot * inv_sq;
    }}
    if (lane < k_lim) {{
      sc[ulong(t0 + tr) * ulong(sc_stride) + ulong(b0 + lane)] = out_val;
    }}
  }}
}}

// Wave 6L-1 fused radix top-k -> qmask (grid: (sub_m, 1, 1) x 256 thr, 1,068 B TGSM).
// Covers c <= 2048 pools (W6E_QSA_MASKED_MAX_KV = 8192) in registers, zero s.isel round-trip,
// zero device atomics (uses threadgroup atomic histogram).
// cfg = (sub_off, sub_m, sc_stride, dst_q0).
kernel void {W6E_IX_TOPK_MASK_KERNEL}(
    device const float* sc0 [[buffer(0)]],
    device uint* qmask [[buffer(1)]],
    device const uint* ctl [[buffer(2)]],
    constant uint4& cfg [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  const uint sub_off = cfg.x, sub_m = cfg.y, sc_stride = cfg.z, dst_q0 = cfg.w;
  if (gid >= sub_m) return;
  const uint pos = ctl[0] + sub_off + gid;
  const uint c = (pos + 1u) / W6E_IXR;
  device uint* qm_row = qmask + ulong(dst_q0 + gid) * ulong(W6E_NPW);

  if (c <= W6E_TOPK) {{
    if (tid < W6E_NPW) {{
      const uint b0 = 32u * tid;
      qm_row[tid] = (c >= b0 + 32u) ? 0xFFFFFFFFu : ((c > b0) ? ((1u << (c - b0)) - 1u) : 0u);
    }}
    return;
  }}

  device const float* s = sc0 + ulong(gid) * ulong(sc_stride);
  threadgroup atomic_uint hist[256];
  threadgroup uint t8[8];
  threadgroup uint sh_prefix, sh_need, sh_mask;

  const uint b0 = tid * 8u;
  const uint nv = (c > b0) ? min(c - b0, 8u) : 0u;
  uint key[8];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) key[j] = (j < nv) ? w6e_ix_okey(s[b0 + j]) : 0u;

  uint prefix = 0u, msk = 0u, need = W6E_TOPK;
  for (int pass = 3; pass >= 0; --pass) {{
    const uint sh = uint(pass * 8);
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {{
      if (j < nv) {{
        const uint k = key[j];
        if ((k & msk) == prefix) atomic_fetch_add_explicit(&hist[(k >> sh) & 255u], 1u, memory_order_relaxed);
      }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = 255u - tid;
    const uint h = atomic_load_explicit(&hist[d], memory_order_relaxed);
    const uint pre = w6e_ix_xscan8(h, t8, sg, lane);
    if (pre < need && need <= pre + h) {{
      sh_need = need - pre;
      sh_prefix = prefix | (d << sh);
      sh_mask = msk | (255u << sh);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = sh_prefix; msk = sh_mask; need = sh_need;
  }}
  const uint thr = prefix, ties = need;
  uint gt_mask = 0u, eq_mask = 0u;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) {{
    if (j < nv) {{
      if (key[j] > thr) gt_mask |= (1u << j);
      else if (key[j] == thr) eq_mask |= (1u << j);
    }}
  }}
  const uint eq_cnt = popcount(eq_mask);
  const uint eq_pre = w6e_ix_xscan8(eq_cnt, t8, sg, lane);
  if (eq_pre < ties && eq_mask != 0u) {{
    uint take = min(eq_cnt, ties - eq_pre);
    uint tb = eq_mask;
    while (take > 0u && tb != 0u) {{
      const uint j = ctz(tb);
      gt_mask |= (1u << j);
      tb &= tb - 1u;
      --take;
    }}
  }}
  uint word = gt_mask << ((tid & 3u) * 8u);
  word |= simd_shuffle_xor(word, ushort(1));
  word |= simd_shuffle_xor(word, ushort(2));
  if ((tid & 3u) == 0u) qm_row[tid >> 2u] = word;
}}

// Wave 6L-1 per-tile skip builder from chunk-local qmask: grid (ceil(sub_m / 64), 1, 1) x 256 thr, 0 B TGSM.
// cfg = (sub_off, sub_m, dst_q0, 0).
kernel void {W6E_IX_SKIP_KERNEL}(
    device const uint* qmask [[buffer(0)]],
    device uchar* skip [[buffer(1)]],
    device const uint* ctl [[buffer(2)]],
    constant uint4& cfg [[buffer(3)]],
    uint tqx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {{
  const uint sub_off = cfg.x, sub_m = cfg.y, dst_q0 = cfg.z, q0 = tqx * W6E_BQ;
  if (q0 >= sub_m || tid >= W6E_SKIP) return;
  const uint q_rows = min(W6E_BQ, sub_m - q0);
  const uint pos0 = ctl[0] + sub_off + q0;
  const uint kb = tid, w = kb >> 2u, sh = (kb & 3u) * 8u;
  const uint k_lo = kb * W6E_BK, k_hi = k_lo + W6E_BK - 1u;
  uint any = 0u;
  for (uint r = 0u; r < q_rows; ++r) {{
    const uint pos = pos0 + r, tail0 = 4u * ((pos + 1u) / 4u);
    any |= (qmask[ulong(dst_q0 + q0 + r) * ulong(W6E_NPW) + ulong(w)] >> sh) & 0xFFu;
    any |= (tail0 <= pos && tail0 <= k_hi && pos >= k_lo) ? 1u : 0u;
  }}
  skip[ulong(dst_q0 / W6E_BQ + tqx) * ulong(W6E_SKIP) + ulong(kb)] = uchar(any != 0u ? 1u : 0u);
}}
"#
    )
}

/// Shared helpers + both kernels (`topk` = `Q38_QSA_TOPK`, baked like `wave3_qsa.metal`'s `W3TK`).
fn kernels_msl(cfg: &crate::model_cfg::ModelCfg, topk: usize) -> String {
    let ix_src = ix_kernels_msl(cfg);
    let (bq, bk, npw, skip) = (W6E_BQ, W6E_BK, W6E_NPW, W6E_SKIP_STRIDE);
    format!(
        r#"
constant constexpr uint W6E_TOPK = {topk}u, W6E_NPW = {npw}u, W6E_SKIP = {skip}u, W6E_BQ = {bq}u, W6E_BK = {bk}u;
constant constexpr uint W6E_LDK = W6E_BK + 8u, W6E_LDV = HD + 8u;
constant constexpr float W6E_LOG2E = 1.44269504088896340736f;
// (fn, fm) of `lane` in an 8x8 simdgroup_matrix fragment (Sushi `sushi_coord`).
__attribute__((always_inline)) static inline uint2 w6e_coord(uint lane) {{
  const uint qid = lane >> 2u;
  return uint2((qid & 2u) * 2u + (lane & 1u) * 2u, (qid & 4u) + ((lane >> 1u) & 3u));
}}
__attribute__((always_inline)) static inline void w6e_mma_h16(thread float2& d, half2 a, half2 b) {{
  simdgroup_half8x8 A, B;
  simdgroup_float8x8 C, D;
  A.thread_elements()[0] = a.x; A.thread_elements()[1] = a.y;
  B.thread_elements()[0] = b.x; B.thread_elements()[1] = b.y;
  C.thread_elements()[0] = d.x; C.thread_elements()[1] = d.y;
  simdgroup_multiply_accumulate(D, A, B, C);
  d = float2(D.thread_elements()[0], D.thread_elements()[1]);
}}
__attribute__((always_inline)) static inline float w6e_rmax(float2 v) {{
  float t = max(v.x, v.y);
  t = max(t, simd_shuffle_xor(t, ushort(1)));
  return max(t, simd_shuffle_xor(t, ushort(8)));
}}
__attribute__((always_inline)) static inline float w6e_rsum(float2 v) {{
  float t = v.x + v.y;
  t += simd_shuffle_xor(t, ushort(1));
  return t + simd_shuffle_xor(t, ushort(8));
}}
__attribute__((always_inline)) static inline float w6e_sig(float x) {{
  return 1.0f / (1.0f + exp2(-x * W6E_LOG2E));
}}
{ix_src}

// Wave 6E-1 mask builder. Grid (ceil(sub_m / 64), 1, 1) x 256 threads; cfg = (sub_off, sub_m, dst_q0, 0).
// Row t_sub (position ctl[0] + sub_off + t_sub, qc = (pos + 1) / 4 complete pools): qmask row = pools < qc for a
// dense row (qc <= W6E_TOPK), else the selected pools sel[t_sub][k] < qc (the k_attn_pf_qsa_g key set). The unpooled
// tail [4 qc, pos] is implicit. skip[tile][kb] = some row of the tile sees a key of block kb (pool bit or tail).
// Wave 6F-1 / 6J-1: sel is sub-batch-local (row t_sub); qmask / skip are chunk-local at row dst_q0 + t_sub and tile
// dst_q0 / 64 + tqx (host: dst_q0 = sub_off, a multiple of 64).
kernel void k_qsa_pf_mask_w6e(device const uint* sel0 [[buffer(0)]], device uint* qmask [[buffer(1)]], device uchar* skip [[buffer(2)]],
    device const uint* ctl [[buffer(3)]], constant uint4& cfg [[buffer(4)]],
    uint tqx [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {{
  const uint sub_off = cfg.x, sub_m = cfg.y, dst_q0 = cfg.z, q0 = tqx * W6E_BQ;
  if (q0 >= sub_m) return;
  const uint q_rows = min(W6E_BQ, sub_m - q0);
  const uint pos0 = ctl[0] + sub_off + q0;
  threadgroup atomic_uint tm[W6E_BQ * W6E_NPW];
  for (uint i = tid; i < W6E_BQ * W6E_NPW; i += 256u) atomic_store_explicit(&tm[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {{
    const uint r = tid >> 2u, part = tid & 3u;
    if (r < q_rows) {{
      const uint pos = pos0 + r, qc_full = (pos + 1u) / 4u, qc = min(qc_full, W6E_NPW * 32u);
      if (qc_full > W6E_TOPK) {{
        device const uint* sel = sel0 + (q0 + r) * W6E_TOPK;
        for (uint k = part; k < W6E_TOPK; k += 4u) {{
          const uint p = sel[k];
          if (p < qc) atomic_fetch_or_explicit(&tm[r * W6E_NPW + (p >> 5u)], 1u << (p & 31u), memory_order_relaxed);
        }}
      }} else {{
        for (uint w = part; w < W6E_NPW; w += 4u) {{
          const uint b0 = 32u * w;
          const uint bits = qc >= b0 + 32u ? 0xFFFFFFFFu : (qc > b0 ? ((1u << (qc - b0)) - 1u) : 0u);
          if (bits != 0u) atomic_store_explicit(&tm[r * W6E_NPW + w], bits, memory_order_relaxed);
        }}
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < W6E_BQ * W6E_NPW; i += 256u) {{
    const uint r = i / W6E_NPW;
    if (r < q_rows) qmask[(dst_q0 + q0 + r) * W6E_NPW + (i % W6E_NPW)] = atomic_load_explicit(&tm[i], memory_order_relaxed);
  }}
  for (uint kb = tid; kb < W6E_SKIP; kb += 256u) {{
    const uint w = kb >> 2u, sh = (kb & 3u) * 8u, k_lo = kb * W6E_BK, k_hi = k_lo + W6E_BK - 1u;
    uint any = 0u;
    for (uint r = 0u; r < q_rows; r++) {{
      const uint pos = pos0 + r, tail0 = 4u * ((pos + 1u) / 4u);
      any |= (atomic_load_explicit(&tm[r * W6E_NPW + w], memory_order_relaxed) >> sh) & 0xFFu;
      any |= (tail0 <= pos && tail0 <= k_hi && pos >= k_lo) ? 1u : 0u;
    }}
    skip[(dst_q0 / W6E_BQ + tqx) * W6E_SKIP + kb] = uchar(any != 0u ? 1u : 0u);
  }}
}}

// Wave 6E-1 / 6J-1 block-masked FlashAttention-2 prefill (simdgroup_half8x8 MMA, FP16 KVs).
// Grid (ceil(n_rows / 64), NQ, 1) x 256 threads (8 SGs x 8 rows); cfg = (sub_off, mt_tot, n_rows, mode).
// Reverse tqx scheduling (ntg.x - 1 - tgp.x) launches heaviest tiles first to eliminate tail-wave GPU idle.
// mode == 0: all dense (exact causal). mode == 1: all sparse. mode >= 64 (64-aligned): single-dispatch mixed
// where q0 < mode runs dense (zero qmask/skip reads) and q0 >= mode runs sparse; TG smem = 20,480 B.
kernel void {W6E_ATTN_KERNEL}(device const float* proj [[buffer(0)]], device const ushort* qn [[buffer(1)]],
    device const KVT* kc [[buffer(3)]], device const KVT* vc [[buffer(4)]], device float* og [[buffer(5)]],
    device const uint* ctl [[buffer(6)]], constant uint4& cfg [[buffer(7)]],
    device const uint* qmask [[buffer(8)]], device const uchar* skip [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]]) {{
  const uint sub_off = cfg.x, mt_tot = cfg.y, n_rows = cfg.z;
  const uint tqx = ntg.x - 1u - tgp.x, h = tgp.y, q0 = tqx * W6E_BQ;
  if (q0 >= n_rows || h >= NQ) return;
  const uint dense_end = (cfg.w == 0u) ? n_rows : ((cfg.w == 1u) ? 0u : cfg.w);
  const bool is_sparse = q0 >= dense_end;
  const uint q_rows = min(W6E_BQ, n_rows - q0);
  const uint kh = h / (NQ / NKV);
  const uint t0 = sub_off + q0, pos0 = ctl[0] + t0;
  const int dl = as_type<int>(ctl[2]);
  threadgroup uint KVw[(HD * W6E_LDK) / 2u];
  threadgroup half* KVs = (threadgroup half*)KVw;
  const uint2 sc = w6e_coord(lane);
  const uint sn = sc.x, sm = sc.y;
  const uint lr = 8u * warp + sm;
  const bool row_ok = lr < q_rows;

  // Q prologue: norm_rope 16 rows at a time into fp32 scratch (aliasing KVs), then into half2 Q fragments.
  // Finite-range FP16 MMA contract (mem_2f32b23a): no synthetic extreme/subnormal scalar fallback in hot MMA loop.
  half2 Qfrag[HD / 8u];
  for (uint dd = 0u; dd < HD / 8u; dd++) Qfrag[dd] = half2(0.0h);
  {{
    threadgroup float* qs = (threadgroup float*)KVw;
    threadgroup float* buf = qs + 16u * HD;
    threadgroup float* red = buf + HD;
    for (uint p = 0u; p < 4u; p++) {{
      for (uint rr = 0u; rr < 16u; rr++) {{
        const uint r = 16u * p + rr;
        if (r < q_rows) {{
          qs[rr * HD + tid] = norm_rope(proj[(t0 + r) * ASTR + h * 2u * HD + tid], buf, red, qn, tid, lane, warp, float(int(pos0 + r) + dl));
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if ((warp >> 1u) == p && row_ok) {{
        const uint rq = ((warp & 1u) * 8u + sm) * HD + sn;
        for (uint dd = 0u; dd < HD / 8u; dd++) {{
          Qfrag[dd] = half2(float2(qs[rq + 8u * dd], qs[rq + 8u * dd + 1u]));
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  float2 Ofrag[HD / 8u];
  for (uint i = 0u; i < HD / 8u; i++) Ofrag[i] = float2(0.0f);
  float max_score = -INFINITY, sum_score = 0.0f;
  const float scale_log2e = SCALE * 1.44269504088896340736f;
  const uint row_pos = pos0 + lr, tail0 = 4u * ((row_pos + 1u) / 4u);
  const uint pos_hi = pos0 + q_rows - 1u, kb_lim = pos_hi / W6E_BK + 1u;
  device const uint* qm_row = is_sparse ? (qmask + (t0 + min(lr, q_rows - 1u)) * W6E_NPW) : qmask;
  device const uchar* skip_row = is_sparse ? (skip + (t0 / W6E_BQ) * W6E_SKIP) : skip;
  const uint ks_off = sm * W6E_LDK + sn, vs_off = sm * W6E_LDV + sn;

  for (uint kb = 0u; kb < kb_lim; kb++) {{
    if (is_sparse && skip_row[kb] == 0u) continue;
    const uint c0 = kb * W6E_BK, rows_k = min(W6E_BK, pos_hi + 1u - c0);
    // Stage K^T as FP16 (branchless kv_ld8, finite-range FP16 MMA contract).
    if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < W6E_BK * (HD / 8u); i += 256u) {{
      const uint r = i % W6E_BK, c8 = i / W6E_BK;
      float4 a = float4(0.0f), b = float4(0.0f);
      if (r < rows_k) kv_ld8(kc, kh * TMAX + c0 + r, c8, a, b);
      const half4 ha = half4(a), hb = half4(b);
      threadgroup half* kt = KVs + (8u * c8) * W6E_LDK + r;
      kt[0] = ha.x; kt[W6E_LDK] = ha.y; kt[2u * W6E_LDK] = ha.z; kt[3u * W6E_LDK] = ha.w;
      kt[4u * W6E_LDK] = hb.x; kt[5u * W6E_LDK] = hb.y; kt[6u * W6E_LDK] = hb.z; kt[7u * W6E_LDK] = hb.w;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Per-warp visibility gate: skip Q*K^T, masking, softmax, and P*V if all 8 rows in this warp have 0 visible keys.
    const uint qm_byte = (is_sparse && row_ok) ? ((qm_row[kb >> 2u] >> ((kb & 3u) * 8u)) & 0xFFu) : 0xFFu;
    const bool warp_vis = is_sparse
        ? simd_any(row_ok && (c0 <= row_pos) && (qm_byte != 0u || (tail0 <= row_pos && c0 + W6E_BK - 1u >= tail0)))
        : (8u * warp < q_rows && c0 <= pos0 + min(8u * warp + 7u, q_rows - 1u));

    // S = Q K^T (simdgroup_half8x8 -> float2).
    float2 S[4] = {{ float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) }};
    if (warp_vis) {{
      for (uint dd = 0u; dd < HD / 8u; dd++) {{
        const half2 qf = Qfrag[dd];
        const uint kbase = ks_off + 8u * dd * W6E_LDK;
        w6e_mma_h16(S[0], qf, *(const threadgroup half2*)(KVs + kbase));
        w6e_mma_h16(S[1], qf, *(const threadgroup half2*)(KVs + kbase + 8u));
        w6e_mma_h16(S[2], qf, *(const threadgroup half2*)(KVs + kbase + 16u));
        w6e_mma_h16(S[3], qf, *(const threadgroup half2*)(KVs + kbase + 24u));
      }}
      const bool need_mask = !row_ok || (c0 + W6E_BK - 1u > row_pos) || (is_sparse && qm_byte != 0xFFu);
      for (uint kt = 0u; kt < 4u; kt++) {{
        S[kt] *= scale_log2e;
        if (need_mask) {{
          for (uint jj = 0u; jj < 2u; jj++) {{
            const uint col = c0 + 8u * kt + sn + jj;
            bool vis = row_ok && col <= row_pos;
            if (vis && is_sparse && col < tail0) vis = ((qm_byte >> ((col - c0) >> 2u)) & 1u) != 0u;
            if (!vis) S[kt][jj] = -INFINITY;
          }}
        }}
      }}
    }}

    // Stage FP16 V rows while online softmax runs in registers.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < W6E_BK * (HD / 8u); i += 256u) {{
      const uint r = i / (HD / 8u), c8 = i % (HD / 8u);
      float4 a = float4(0.0f), b = float4(0.0f);
      if (r < rows_k) kv_ld8(vc, kh * TMAX + c0 + r, c8, a, b);
      *((threadgroup uint4*)(KVs + r * W6E_LDV) + c8) =
          uint4(as_type<uint2>(half4(a)), as_type<uint2>(half4(b)));
    }}
    float rowsum = 0.0f;
    half2 P[4];
    if (warp_vis) {{
      float new_max = max_score;
      for (uint kt = 0u; kt < 4u; kt++) new_max = max(new_max, w6e_rmax(S[kt]));
      for (uint kt = 0u; kt < 4u; kt++) {{
        const float2 e = (new_max == -INFINITY) ? float2(0.0f) : exp2(S[kt] - new_max);
        rowsum += w6e_rsum(e);
        P[kt] = half2(e);
      }}
      if (simd_any(new_max > max_score)) {{
        const float factor = (sum_score == 0.0f) ? 0.0f : exp2(max_score - new_max);
        max_score = new_max;
        sum_score = sum_score * factor + rowsum;
        for (uint i = 0u; i < HD / 8u; i++) Ofrag[i] *= factor;
      }} else {{
        sum_score += rowsum;
      }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O += P V (simdgroup_half8x8 -> float2).
    if (warp_vis && simd_any(rowsum > 0.0f)) {{
      for (uint id = 0u; id < HD / 8u; id++) {{
        const uint vb = vs_off + 8u * id;
        w6e_mma_h16(Ofrag[id], P[0], *(const threadgroup half2*)(KVs + vb));
        w6e_mma_h16(Ofrag[id], P[1], *(const threadgroup half2*)(KVs + vb + 8u * W6E_LDV));
        w6e_mma_h16(Ofrag[id], P[2], *(const threadgroup half2*)(KVs + vb + 16u * W6E_LDV));
        w6e_mma_h16(Ofrag[id], P[3], *(const threadgroup half2*)(KVs + vb + 24u * W6E_LDV));
      }}
    }}
  }}

  // Epilogue: normalize Ofrag (exact 0.0f when all-masked sum_score == 0) and apply sigmoid gate -> og.
  if (row_ok) {{
    const uint t = t0 + lr;
    const float inv_l = (sum_score == 0.0f) ? 0.0f : (1.0f / sum_score);
    device const float* gr = proj + t * ASTR + h * 2u * HD + HD;
    for (uint id = 0u; id < HD / 8u; id++) {{
      const uint d = 8u * id + sn;
      og[nsl(t, h * HD + d, mt_tot)] = (Ofrag[id].x * inv_l) * w6e_sig(gr[d]);
      og[nsl(t, h * HD + d + 1u, mt_tot)] = (Ofrag[id].y * inv_l) * w6e_sig(gr[d + 1u]);
    }}
  }}
}}
"#
    )
}

/// Standalone Wave 6E-1 / 6L-1 library for `cfg` and QSA budget `topk`; `with_kb` adds the `_kb` copy of the
/// KV-reading attention kernel (the MTP head's bf16 cache under `kvb_mtp`, `wave3_msl` convention).
pub fn wave6e_library_src(cfg: &crate::model_cfg::ModelCfg, topk: usize, with_kb: bool) -> String {
    wave6e_library_src_for(cfg, topk, crate::eng::tmax(), with_kb)
}

/// Standalone Wave 6E-1 / 6L-1 library for an explicit `tmax` (used by env-independent GPU tests).
pub(crate) fn wave6e_library_src_for(
    cfg: &crate::model_cfg::ModelCfg,
    topk: usize,
    tmax: usize,
    with_kb: bool,
) -> String {
    let mut s = String::from(
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
    );
    s += "inline uint nsl(uint t, uint k, uint M) { return (k / 1024u) * M * 1024u + t * 1024u + (k % 1024u); }\n";
    s += &super::wave3_msl::quiet_kv_put(&super::wave3_msl::attn_prelude_for(cfg, tmax));
    let k = kernels_msl(cfg, topk);
    s += &k;
    if with_kb {
        let a = k
            .find("\n// Wave 6E-1 / 6J-1 block-masked")
            .expect("w6e attention kernel");
        s += &super::wave3_msl::kb_copy(&k[a..]);
    }
    s
}
