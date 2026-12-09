use super::*;

pub(super) fn emit_lm_draft_rescore(s: &mut String, _cfg: &ModelCfg) {
    s.push_str(
        r#"// Deduplicate 128-row lm_head blocks for top-128 FRT1 draft candidates (M=1 draft only).
// Emits CLAMPED indirect dispatch args { min(n_blks, 128), 1, 1 }. Grid: 1 TG x 256 threads.
kernel void k_stq_lm_dedup_blocks(
    device const uint* cand [[buffer(0)]],
    device uint* uniq_blks [[buffer(1)]],
    device uint* ia_rescore [[buffer(2)]],
    device uint* n_blks_out [[buffer(3)]],
    constant uint& n_cand [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint seen[64];
  threadgroup atomic_uint cnt;
  if (tid < 64u) atomic_store_explicit(&seen[tid], 0u, memory_order_relaxed);
  if (tid == 0u) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint nc = min(n_cand, STQ_LM_DRAFT_MAX_BLKS);
  if (tid < nc) {
    const uint row = min(cand[tid], STQ_LM_VOCAB - 1u);
    const uint blk = row >> 7u;
    const uint w = blk >> 5u;
    const uint bit = 1u << (blk & 31u);
    const uint old = atomic_fetch_or_explicit(&seen[w], bit, memory_order_relaxed);
    if ((old & bit) == 0u) {
      const uint idx = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
      if (idx < STQ_LM_DRAFT_MAX_BLKS) uniq_blks[idx] = blk;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const uint nb = min(atomic_load_explicit(&cnt, memory_order_relaxed), STQ_LM_DRAFT_MAX_BLKS);
    n_blks_out[0] = nb;
    ia_rescore[0] = nb;
    ia_rescore[1] = 1u;
    ia_rescore[2] = 1u;
  }
}

// Exact STQ-K6 rescore on deduplicated 128-row lm_head blocks (M=1 MTP draft only).
// Indirect grid: (n_blks, 1, 1) x 128 threads (4 SGs x 2 output tiles = 128 rows/TG).
// Outputs per-block exact logits[tg * 128 + i] and per-block argmax (tg_val[tg], tg_row[tg]).
kernel void k_stq_lm_draft_rescore(
    device const uint* trellis [[buffer(0)]],
    device const half* x_prep [[buffer(1)]],
    device const half* svh [[buffer(2)]],
    device const uint* uniq_blks [[buffer(3)]],
    device const uint* n_blks_buf [[buffer(4)]],
    device float* blk_logits [[buffer(5)]],
    device float* tg_val [[buffer(6)]],
    device uint* tg_row [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {
  const ushort lane = ushort(lane_u);
  const uint n_blks = min(n_blks_buf[0], STQ_LM_DRAFT_MAX_BLKS);
  if (tg >= n_blks) return;
  const uint blk = min(uniq_blks[tg], STQ_LM_BLOCKS - 1u);

  // TG memory: xs[STQ_D] + out_blk[128].
  threadgroup half xs[STQ_D];
  threadgroup float out_blk[128];
  for (uint i = tid; i < STQ_D; i += 128u) xs[i] = x_prep[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint ot0 = blk * 8u + sg * 2u;
  stq_rag_2ot<96u, 1u, STQ_IT_D, STQ_LM_OT>(trellis, xs, xs, out_blk, out_blk, ot0, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint base = blk * 128u;
    const float4 v = float4(out_blk[lane], out_blk[lane + 32u], out_blk[lane + 64u], out_blk[lane + 96u]);
    const float4 lg = stq_h128_simd(v, lane) * float4(
      float(svh[base + lane]), float(svh[base + lane + 32u]),
      float(svh[base + lane + 64u]), float(svh[base + lane + 96u]));
    const uint lo = tg * 128u;
    blk_logits[lo + lane] = lg.x;
    blk_logits[lo + lane + 32u] = lg.y;
    blk_logits[lo + lane + 64u] = lg.z;
    blk_logits[lo + lane + 96u] = lg.w;

    float bv = -INFINITY; uint br = 0xFFFFFFFFu;
    bool bad = false;
    const float v0 = lg.x, v1 = lg.y, v2 = lg.z, v3 = lg.w;
    if (isnan(v0) || (isinf(v0) && v0 > 0.0f)) bad = true;
    else if (isfinite(v0)) { bv = v0; br = base + uint(lane); }
    if (isnan(v1) || (isinf(v1) && v1 > 0.0f)) bad = true;
    else if (isfinite(v1) && (br == 0xFFFFFFFFu || v1 > bv)) { bv = v1; br = base + uint(lane) + 32u; }
    if (isnan(v2) || (isinf(v2) && v2 > 0.0f)) bad = true;
    else if (isfinite(v2) && (br == 0xFFFFFFFFu || v2 > bv)) { bv = v2; br = base + uint(lane) + 64u; }
    if (isnan(v3) || (isinf(v3) && v3 > 0.0f)) bad = true;
    else if (isfinite(v3) && (br == 0xFFFFFFFFu || v3 > bv)) { bv = v3; br = base + uint(lane) + 96u; }
    const bool any_bad = simd_any(bad);
    const bool any_ok = !any_bad && simd_any(br != 0xFFFFFFFFu);
    const float mv = any_ok ? simd_max(bv) : -INFINITY;
    const uint mr = any_ok ? simd_min((br != 0xFFFFFFFFu && bv == mv) ? br : 0xFFFFFFFFu) : 0xFFFFFFFFu;
    if (lane == 0u) { tg_val[tg] = any_bad ? NAN : mv; tg_row[tg] = mr; }
  }
}

// Final GPU argmax over dynamic `n_blks_buf[0]` rescored blocks (1 TG x 128 threads, zero host sync).
// Explicitly flags NaN/+inf or all-non-finite (e.g. all--inf / empty) rows with sentinel 0xFFFFFFFFu without UB.
kernel void k_stq_lm_argmax_blocks(
    device const float* tg_val [[buffer(0)]],
    device const uint* tg_row [[buffer(1)]],
    device const uint* n_blks_buf [[buffer(2)]],
    device uint* out_row [[buffer(3)]],
    device float* out_val [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint nb = min(n_blks_buf[0], STQ_LM_DRAFT_MAX_BLKS);
  const bool active = tid < nb;
  const float raw_v = active ? tg_val[tid] : -INFINITY;
  const uint raw_r = active ? tg_row[tid] : 0xFFFFFFFFu;
  const bool lane_bad = active && (isnan(raw_v) || (isinf(raw_v) && raw_v > 0.0f));
  const bool lane_ok = active && isfinite(raw_v) && raw_r < STQ_LM_VOCAB;
  const float bv = lane_ok ? raw_v : -INFINITY;
  const uint br = lane_ok ? raw_r : 0xFFFFFFFFu;
  const bool sg_bad = simd_any(lane_bad);
  const bool sg_ok = !sg_bad && simd_any(lane_ok);
  const float mv = sg_ok ? simd_max(bv) : -INFINITY;
  const uint mr = sg_ok ? simd_min((lane_ok && bv == mv) ? br : 0xFFFFFFFFu) : 0xFFFFFFFFu;
  threadgroup float tv[4];
  threadgroup uint tr[4];
  threadgroup uint tbad[4];
  if (lane == 0u) { tv[sg] = mv; tr[sg] = mr; tbad[sg] = sg_bad ? 1u : 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const bool s_act = lane < 4u;
    const float sv = s_act ? tv[lane] : -INFINITY;
    const uint sr = s_act ? tr[lane] : 0xFFFFFFFFu;
    const bool f_bad = simd_any(s_act && tbad[lane] != 0u);
    const bool f_ok_l = s_act && isfinite(sv) && sr < STQ_LM_VOCAB;
    const bool f_ok = !f_bad && simd_any(f_ok_l);
    const float fv = f_ok ? simd_max(f_ok_l ? sv : -INFINITY) : -INFINITY;
    const uint fr = f_ok ? simd_min((f_ok_l && sv == fv) ? sr : 0xFFFFFFFFu) : 0xFFFFFFFFu;
    if (lane == 0u) { out_row[0] = (f_ok && fr < STQ_LM_VOCAB) ? fr : 0xFFFFFFFFu; out_val[0] = f_bad ? NAN : fv; }
  }
}

// Max-softmax confidence `p_hat` over deduplicated rescored 128-row blocks (Q38_MTP_DYN, 1 TG x 256 threads).
kernel void k_stq_lm_phat_blocks(
    device const float* blk_logits [[buffer(0)]],
    device const float* out_val [[buffer(1)]],
    device const uint* n_blks_buf [[buffer(2)]],
    device float* out_p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = min(n_blks_buf[0], STQ_LM_DRAFT_MAX_BLKS) * 128u;
  const float mx = out_val[0];
  float z = 0.0f;
  for (uint i = tid; i < n; i += 256u) z += exp(blk_logits[i] - mx);
  z = simd_sum(z);
  threadgroup float ts[8];
  if (lane == 0u) ts[sg] = z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint k = 0u; k < 8u; k++) tot += ts[k];
    out_p[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
  }
}

// Exact max-softmax confidence `p_hat` over all V=248320 dense logits (Q38_MTP_DYN exact path, 1 TG x 256 threads).
kernel void k_stq_lm_phat_dense(
    device const float* logits [[buffer(0)]],
    device float* out_p [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ts[8];
  float mx = -INFINITY;
  for (uint i = tid; i < STQ_LM_VOCAB; i += 256u) mx = max(mx, logits[i]);
  mx = simd_max(mx);
  if (lane == 0u) ts[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmx = ts[0];
  for (uint k = 1u; k < 8u; k++) gmx = max(gmx, ts[k]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f;
  for (uint i = tid; i < STQ_LM_VOCAB; i += 256u) z += exp(logits[i] - gmx);
  z = simd_sum(z);
  if (lane == 0u) ts[sg] = z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint k = 0u; k < 8u; k++) tot += ts[k];
    out_p[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
  }
}

"#,
    );
}

pub(super) fn emit_a8_g128_kernels(s: &mut String) {
    // Affine 8-bit group_size=128 kernels:
    // 32 lanes x 4 bytes/lane = 128 weights = EXACTLY ONE gs=128 group per iteration!
    s.push_str(
        r#"// Affine 8-bit gs=128 GEMV (M=1 fast path): 36L in_proj_{a,b} + 7 MTP dense projections.
// qs: row-major uchar[N][K]; sb: packed u32[N][K/128] (lo16=scale bf16, hi16=bias bf16).
// dims = (N, K, y_col_off, 0). Grid: (ceil(N/8), 1, 1) x 256 threads (1 SG/row).
kernel void k_a8_g128(
    device const uchar* qs [[buffer(0)]],
    device const uint* sb [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = dims.x, K = dims.y, col_off = dims.z;
  const uint r = tg * 8u + sg;
  if (r >= N) return;
  const uint ng = K >> 7u;
  const device uint* qr = (const device uint*)(qs + ulong(r) * ulong(K));
  const device uint* sbr = sb + ulong(r) * ulong(ng);
  float acc = 0.0f;
  for (uint g = 0u; g < ng; g++) {
    const uint w = qr[g * 32u + lane];
    const uint sbv = sbr[g];
    const float sc = as_type<float>(sbv << 16u);
    const float bi = as_type<float>(sbv & 0xFFFF0000u);
    const float4 xv = ((const device float4*)(x + g * 128u))[lane];
    const float4 qv = float4(as_type<uchar4>(w));
    const float xt = (xv.x + xv.y) + (xv.z + xv.w);
    acc = fma(sc, dot(qv, xv), fma(bi, xt, acc));
  }
  acc = simd_sum(acc);
  if (lane == 0u) y[col_off + r] = acc;
}

// Affine 8-bit gs=128 multi-token GEMV (M in 1..=6, one weight read amortized across M tokens).
// dims = (N, K, M, y_stride); opts = (y_col_off, x_stride, use_ctl_w, 0).
// Grid: (ceil(N/8), 1, 1) x 256 threads (1 SG/row).
kernel void k_a8_g128_m(
    device const uchar* qs [[buffer(0)]],
    device const uint* sb [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    device const uint* ctl [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& opts [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = dims.x, K = dims.y, M_cap = clamp(dims.z, 1u, 6u), y_stride = dims.w;
  const uint col_off = opts.x, x_stride = opts.y;
  const uint M = (opts.z != 0u && ctl[3] != 0u) ? min(ctl[3], M_cap) : M_cap;
  const uint r = tg * 8u + sg;
  if (r >= N) return;
  const uint ng = K >> 7u;
  const device uint* qr = (const device uint*)(qs + ulong(r) * ulong(K));
  const device uint* sbr = sb + ulong(r) * ulong(ng);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
  for (uint g = 0u; g < ng; g++) {
    const uint w = qr[g * 32u + lane];
    const uint sbv = sbr[g];
    const float sc = as_type<float>(sbv << 16u);
    const float bi = as_type<float>(sbv & 0xFFFF0000u);
    const float4 qv = float4(as_type<uchar4>(w));
    const uint g128 = g * 128u;
    {
      const float4 xv = ((const device float4*)(x + g128))[lane];
      a0 = fma(sc, dot(qv, xv), fma(bi, (xv.x + xv.y) + (xv.z + xv.w), a0));
    }
    if (M > 1u) {
      const float4 xv = ((const device float4*)(x + x_stride + g128))[lane];
      a1 = fma(sc, dot(qv, xv), fma(bi, (xv.x + xv.y) + (xv.z + xv.w), a1));
    }
    if (M > 2u) {
      const float4 xv = ((const device float4*)(x + 2u * x_stride + g128))[lane];
      a2 = fma(sc, dot(qv, xv), fma(bi, (xv.x + xv.y) + (xv.z + xv.w), a2));
    }
    if (M > 3u) {
      const float4 xv = ((const device float4*)(x + 3u * x_stride + g128))[lane];
      a3 = fma(sc, dot(qv, xv), fma(bi, (xv.x + xv.y) + (xv.z + xv.w), a3));
    }
    if (M > 4u) {
      const float4 xv = ((const device float4*)(x + 4u * x_stride + g128))[lane];
      a4 = fma(sc, dot(qv, xv), fma(bi, (xv.x + xv.y) + (xv.z + xv.w), a4));
    }
    if (M > 5u) {
      const float4 xv = ((const device float4*)(x + 5u * x_stride + g128))[lane];
      a5 = fma(sc, dot(qv, xv), fma(bi, (xv.x + xv.y) + (xv.z + xv.w), a5));
    }
  }
  a0 = simd_sum(a0); if (lane == 0u) y[col_off + r] = a0;
  if (M > 1u) { a1 = simd_sum(a1); if (lane == 0u) y[y_stride + col_off + r] = a1; }
  if (M > 2u) { a2 = simd_sum(a2); if (lane == 0u) y[2u * y_stride + col_off + r] = a2; }
  if (M > 3u) { a3 = simd_sum(a3); if (lane == 0u) y[3u * y_stride + col_off + r] = a3; }
  if (M > 4u) { a4 = simd_sum(a4); if (lane == 0u) y[4u * y_stride + col_off + r] = a4; }
  if (M > 5u) { a5 = simd_sum(a5); if (lane == 0u) y[5u * y_stride + col_off + r] = a5; }
}

"#,
    );
}

pub(super) fn emit_ple_emb_bf16(s: &mut String) {
    s.push_str(
        r#"// BF16 ngram_table.bin embedding gather/unpack kernel (SLOT_BF16 = 5120 B = 2560 BF16s, weight_scale = 1.0).
// Grid: (2560 / 256, M) = (10, M) x 256 threads.
kernel void k_ple_emb_bf16(
    device const ushort* stage [[buffer(0)]],
    device float* emb [[buffer(1)]],
    device const uint* ctl [[buffer(2)]],
    constant uint& nslot [[buffer(3)]],
    constant float& weight_scale [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x, t = gid.y;
  if (i >= STQ_PLE_DIM) return;
  const uint slot_idx = (ctl[0] + t) % nslot;
  const float v = as_type<float>(uint(stage[slot_idx * STQ_PLE_DIM + i]) << 16u);
  emb[t * STQ_PLE_DIM + i] = v * weight_scale;
}

"#,
    );
}

pub(super) fn emit_q4ples1_unif(s: &mut String, cfg: &ModelCfg) {
    let epl = cfg.ple_head_dim / 32;
    assert!(
        epl >= 1 && epl <= 8,
        "emit_q4ples1_unif: invalid ple_head_dim={}",
        cfg.ple_head_dim
    );
    s.push_str(
        r#"// Canonical RAM-resident O(1) split-plane Q4PLES1\0 SPEC1-w15 PLE decoder.
// Zero SSD pread, zero alloca, zero i64 shifts, 0 B TG smem, 1 simdgroup (32 threads) per head.
// Exact BF16 nearest-even rounding parity with Python `q4_35b_ple_compress.py::decode_spec1_rows`.
__attribute__((always_inline)) static inline float stq_fp8_e4m3fn_to_f32(uchar b) {
  const uint u = uint(b);
  const uint sgn = (u & 0x80u) << 24u;
  const uint exp = (u >> 3u) & 0xFu;
  const uint man = u & 7u;
  if (exp == 0u) {
    const float v = float(man) * (1.0f / 512.0f);
    return ((u & 0x80u) != 0u) ? -v : v;
  }
  if (exp == 15u && man == 7u) return 0.0f;
  return as_type<float>(sgn | ((exp + 120u) << 23u) | (man << 20u));
}

__attribute__((always_inline)) static inline float stq_rbf(float f) {
  uint u = as_type<uint>(f);
  u = (u + 0x7FFFu + ((u >> 16u) & 1u)) & 0xFFFF0000u;
  return as_type<float>(u);
}

__attribute__((always_inline)) static inline float stq_ple_spec1_elem(
    device const uchar* codes, uint code_bytes, uint code_bits, uint d, uint mult, uint mask) {
  const uint end_bit = ((d + 1u) * code_bits) / STQ_PLE_HDIM;
  uint sbit = end_bit + code_bits - 15u;
  if (sbit >= code_bits) sbit -= code_bits;
  const uint bpos = sbit >> 3u;
  const uint sh = sbit & 7u;
  const uint bpos1 = (bpos + 1u < code_bytes) ? (bpos + 1u) : (bpos + 1u - code_bytes);
  const uint bpos2 = (bpos + 2u < code_bytes) ? (bpos + 2u) : (bpos + 2u - code_bytes);
  const uint w24 = (uint(codes[bpos]) << 16u) | (uint(codes[bpos1]) << 8u) | uint(codes[bpos2]);
  const uint cw = (w24 >> (9u - sh)) & STQ_WINDOW_MASK;
  const uint p = (cw * mult) & mask;
  const half lo = as_type<half>(ushort(p & 0xFFFFu));
  const half hi = as_type<half>(ushort(p >> 16u));
  return float((lo + hi) * half(4096.0h));
}

// Grid: (16, M, 1) x 32 threads (1 simdgroup per head).
// shard0..3: zero-copy page-aligned `codes` plane shards bound at byte delta `codes_offset % 16384`.
// scales: single zero-copy page-aligned `scales` plane buffer bound at offset 0 (indexed at `scales_delta + row`).
// cfg0 = (code_bytes, shard_rows, nslot, scales_delta); cfg1 = (flags, total_rows, as_uint(weight_scale), 0).
kernel void k_ple_spec1_unif(
    device const uchar* shard0 [[buffer(0)]],
    device const uchar* shard1 [[buffer(1)]],
    device const uchar* shard2 [[buffer(2)]],
    device const uchar* shard3 [[buffer(3)]],
    device const uchar* scales [[buffer(4)]],
    device const uint* row_ids [[buffer(5)]],
    device const uint2* mult_mask [[buffer(6)]],
    device const float2* scale_lo_step [[buffer(7)]],
    device const uchar* mu_fp8 [[buffer(8)]],
    device const float* mu_scale [[buffer(9)]],
    device float* emb [[buffer(10)]],
    device const uint* ctl [[buffer(11)]],
    constant uint4& cfg0 [[buffer(12)]],
    constant uint4& cfg1 [[buffer(13)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgp.x, t = tgp.y;
  if (h >= 16u) return;
  const uint code_bytes = cfg0.x, shard_rows = cfg0.y, nslot = cfg0.z, scales_delta = cfg0.w;
  const uint flags = cfg1.x, total_rows = cfg1.y;
  const float wscale = as_type<float>(cfg1.z);
  if (code_bytes < 3u || shard_rows == 0u || nslot == 0u || total_rows == 0u) return;
  const uint slot_idx = (ctl[0] + t) % nslot;
  const uint row = min(row_ids[slot_idx * 16u + h], total_rows - 1u);
  const uint shard = min(row / shard_rows, 3u);
  const uint local = row - shard * shard_rows;
  const uint byte_off = local * code_bytes;
  device const uchar* base = (shard == 0u) ? shard0 : ((shard == 1u) ? shard1 : ((shard == 2u) ? shard2 : shard3));
  device const uchar* codes = base + byte_off;
  const uint q_scale = uint(scales[scales_delta + row]);
  const uint code_bits = code_bytes << 3u;
  const uint2 mm = mult_mask[h];
  const float2 ls = scale_lo_step[h];
  const bool use_mean = (flags & 1u) != 0u;
  const bool use_unit = (flags & 2u) != 0u;
  const float ms = use_mean ? mu_scale[h] : 0.0f;
  device const uchar* mh = mu_fp8 + h * STQ_PLE_HDIM;
"#,
    );
    for u in 0..epl {
        writeln!(
            s,
            "  const float q{u} = stq_ple_spec1_elem(codes, code_bytes, code_bits, lane + {}u, mm.x, mm.y);",
            u * 32
        )
        .unwrap();
    }
    let ss_terms: String = (0..epl)
        .map(|u| format!("q{u} * q{u}"))
        .collect::<Vec<_>>()
        .join(" + ");
    writeln!(s, "  const float norm2 = simd_sum({ss_terms});").unwrap();
    s.push_str(
        "  const float inv_norm = use_unit ? (1.0f / sqrt(max(norm2, 1e-24f))) : 1.0f;\n  const float alpha_q = exp(ls.x + ls.y * float(q_scale));\n  device float* out_h = emb + t * STQ_PLE_DIM + h * STQ_PLE_HDIM;\n",
    );
    for u in 0..epl {
        let off = u * 32;
        writeln!(
            s,
            "  {{ const uint d = lane + {off}u; const float mu = use_mean ? (stq_fp8_e4m3fn_to_f32(mh[d]) * ms) : 0.0f; out_h[d] = stq_rbf(mu + alpha_q * (q{u} * inv_norm)) * wscale; }}"
        )
        .unwrap();
    }
    s.push_str("}\n\n");
}
