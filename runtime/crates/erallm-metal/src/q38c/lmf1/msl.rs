use super::*;

pub fn lmh_frt1_msl() -> String {
    lmh_frt1_msl_for(D, V)
}

pub fn lmh_frt1_msl_for(d: usize, v: usize) -> String {
    assert!(
        d % 512 == 0 && v % 256 == 0,
        "lmh_frt1_msl_for: d={d} v={v}"
    );
    let g128 = d / 128;
    let ng64 = d / 64;
    let aff_u = d / 512;
    let nblk = g128 / 4;
    let obc_t = g128 * 256;
    let ntg_scan = v / 256;
    let mut s = format!(
        r#"#include <metal_stdlib>
using namespace metal;

constant constexpr uint V = {v}u, D = {d}u, G128 = {g128}u, NG64 = {ng64}u, TOPK = {TOPK}u;
constant constexpr uint NTG_SCAN = {ntg_scan}u, NTG_DENSE = {NTG_DENSE}u;
constant constexpr float RS128 = 0.08838834764831845f;

// Exact lmh38 / q38c aff8 per-row dot product (1 simdgroup = 32 lanes, x cached in TG SRAM).
inline float affrow_tg(device const uchar* qs, device const uint* sb, uint row, threadgroup const float* xs, uint lane) {{
  device const uchar* qb = qs + row * D;
  device const uint* sbb = sb + row * NG64;
  float a = 0.0f;
  #pragma unroll
  for (uint u = 0; u < {aff_u}; u++) {{
    uint c = lane + 32u * u;
    threadgroup const float4* xp = (threadgroup const float4*)(xs + 16u * c);
    float4 X0 = xp[0], X1 = xp[1], X2 = xp[2], X3 = xp[3];
    float4 st_ = ((X0 + X1) + X2) + X3;
    float XT = (st_.x + st_.y) + (st_.z + st_.w);
    uint4 w = ((device const uint4*)(qb + 16u * c))[0];
    uint sbv = sbb[c >> 2];
    float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);
    float4 Q0 = float4(as_type<uchar4>(w.x)), Q1 = float4(as_type<uchar4>(w.y)), Q2 = float4(as_type<uchar4>(w.z)), Q3 = float4(as_type<uchar4>(w.w));
    float4 s4 = fma(Q3, X3, fma(Q2, X2, fma(Q1, X1, fma(Q0, X0, float4(0.0f)))));
    float d = (s4.x + s4.y) + (s4.z + s4.w);
    a = fma(sc, d, fma(bi, XT, a));
  }}
  return simd_sum(a);
}}

// 1. k_had128: 20 TGs x 64 threads -> x_had = blkdiag(H_128)(sgn * x)
kernel void k_had128(device const float* x [[buffer(0)]], device const float* sgn [[buffer(1)]], device float* xo [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {{
  threadgroup float v[128];
  const uint b = tg * 128u;
  v[tid] = x[b + tid] * sgn[b + tid];
  v[tid + 64u] = x[b + tid + 64u] * sgn[b + tid + 64u];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint hh = 1; hh < 128u; hh <<= 1u) {{
    const uint lo = (tid / hh) * (2u * hh) + (tid % hh);
    const float a = v[lo], c = v[lo + hh];
    v[lo] = a + c; v[lo + hh] = a - c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  xo[b + tid] = v[tid] * RS128;
  xo[b + tid + 64u] = v[tid + 64u] * RS128;
}}
"#
    );

    // 2A. k_frt1_scan: nblk blocks x 4 groups (8 KB float T[128][16] -> 4 TGs/core, exact fp32 LUT, zero K-split!)
    s += &format!(
        r#"
kernel void k_frt1_scan(device const uint4* P4 [[buffer(0)]], device const half* S [[buffer(1)]],
    device const float* x_had [[buffer(2)]], device float* scores [[buffer(3)]], device float2* tg_minmax [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  threadgroup float T[2048];
  const uint row = tg * 256u + tid;
  float acc = 0.0f;
  for (uint blk = 0; blk < {nblk}u; blk++) {{
    const uint xbase = blk * 512u;
    for (uint e = tid; e < 2048u; e += 256u) {{
      const uint g4 = e >> 4, m = e & 15u;
      device const float* xp = x_had + xbase + g4 * 4u;
      T[e] = (((m & 1u) ? xp[0] : -xp[0]) + ((m & 2u) ? xp[1] : -xp[1]))
           + (((m & 4u) ? xp[2] : -xp[2]) + ((m & 8u) ? xp[3] : -xp[3]));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint lg = 0; lg < 4u; lg++) {{
      const uint g = blk * 4u + lg;
      const uint4 w = P4[(ulong)g * V + row];
      const float sc = float(S[(ulong)g * V + row]);
      threadgroup const float* t = T + lg * 512u;
      float d = 0.0f;
"#
    );
    let words = ["w.x", "w.y", "w.z", "w.w"];
    for (wi, wn) in words.iter().enumerate() {
        for ni in 0..8 {
            let idx = wi * 8 + ni;
            let sh = ni * 4;
            let nib = if sh == 0 {
                format!("({wn} & 15u)")
            } else {
                format!("(({wn} >> {sh}u) & 15u)")
            };
            writeln!(s, "      d += t[{}u + {nib}];", idx * 16).unwrap();
        }
    }
    s += r#"      acc = fma(sc, d, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  scores[row] = acc;
  // Reuse T[0..15] for TG min/max reduction
  float mn = simd_min(acc), mx = simd_max(acc);
  if (lane == 0) { T[sg] = mn; T[8u + sg] = mx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float tmn = (lane < 8u) ? T[lane] : INFINITY;
    float tmx = (lane < 8u) ? T[8u + lane] : -INFINITY;
    tmn = simd_min(tmn); tmx = simd_max(tmx);
    if (lane == 0) tg_minmax[tg] = float2(tmn, tmx);
  }
}
"#;

    // 2A'. k_frt1_scan_m{M}: the same scan for M token vectors (x_had[t] at t * D, scores[t] at t * V, tg_minmax[t] at
    // t * NTG_SCAN): one P4 / S pass, per-token tables / accumulation exactly as k_frt1_scan (bit-identical per token)
    for m in 2..=MMAX_LM {
        s += &scan_m(m, d, v);
    }
    // Monotonic IEEE-754 float order key (NaN -> 0, -Inf -> 0x00800000, finite ascending, +Inf -> 0xFF800001).
    s += r#"
static inline uint frt1_order_key(float x) {
  if (isnan(x)) return 0u;
  if (x == 0.0f) x = 0.0f;
  const uint u = as_type<uint>(x);
  const uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return (u ^ mask) + 1u;
}
"#;
    // 2B. k_frt1_scan_obc (tg_minmax for legacy frt1.rs) & k_frt1_scan_obc_keys (fused per-128-row blk_keys for Wave 6K-2).
    for write_keys in [false, true] {
        let (kname, out4) = if write_keys {
            (
                "k_frt1_scan_obc_keys",
                "device uint* blk_keys [[buffer(4)]]",
            )
        } else {
            ("k_frt1_scan_obc", "device float2* tg_minmax [[buffer(4)]]")
        };
        s += &format!(
            r#"
kernel void {kname}(device const uint4* P4 [[buffer(0)]], device const half* S [[buffer(1)]],
    device const float* x_had [[buffer(2)]], device float* scores [[buffer(3)]], {out4},
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  threadgroup half T[{obc_t}];
  for (uint e = tid; e < {obc_t}u; e += 256u) {{
    const uint g4 = e >> 3, m = e & 7u;
    device const float* xp = x_had + g4 * 4u;
    T[e] = half((((m & 1u) ? xp[0] : -xp[0]) + ((m & 2u) ? xp[1] : -xp[1]))
              + (((m & 4u) ? xp[2] : -xp[2]) - xp[3]));
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row = tg * 256u + tid;
  float acc = 0.0f;
  for (uint g = 0; g < G128; g++) {{
    const uint4 w = P4[(ulong)g * V + row];
    const float sc = float(S[(ulong)g * V + row]);
    threadgroup const half* t = T + g * 256u;
    float d = 0.0f;
"#
        );
        for (wi, wn) in words.iter().enumerate() {
            for ni in 0..8 {
                let idx = wi * 8 + ni;
                let sh = ni * 4;
                let nib = if sh == 0 {
                    format!("({wn} & 15u)")
                } else {
                    format!("(({wn} >> {sh}u) & 15u)")
                };
                writeln!(s, "    {{ const uint nb = {nib}; const float tv = float(t[{}u + ((nb & 8u) ? ((~nb) & 7u) : nb)]); d += (nb & 8u) ? -tv : tv; }}", idx * 8).unwrap();
            }
        }
        if write_keys {
            s += r#"    acc = fma(sc, d, acc);
  }
  scores[row] = acc;
  threadgroup uint rkey[8];
  const uint smx = simd_max(frt1_order_key(acc));
  if (lane == 0u) rkey[sg] = smx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 2u) {
    const uint o = tid * 4u;
    blk_keys[tg * 2u + tid] = max(max(rkey[o], rkey[o + 1u]), max(rkey[o + 2u], rkey[o + 3u]));
  }
}
"#;
        } else {
            s += r#"    acc = fma(sc, d, acc);
  }
  scores[row] = acc;
  threadgroup float rmin[8], rmax[8];
  float mn = simd_min(acc), mx = simd_max(acc);
  if (lane == 0) { rmin[sg] = mn; rmax[sg] = mx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float tmn = (lane < 8u) ? rmin[lane] : INFINITY;
    float tmx = (lane < 8u) ? rmax[lane] : -INFINITY;
    tmn = simd_min(tmn); tmx = simd_max(tmx);
    if (lane == 0) tg_minmax[tg] = float2(tmn, tmx);
  }
}
"#;
        }
    }
    s += r#"
// 3. k_stats (1 TG x 256 thr): reduce tg_minmax[970], write meta[0..2]=(g_min, g_max, inv_scale), zero hist[2048] & cnt[2]
kernel void k_stats(device const float2* tg_minmax [[buffer(0)]], device float* meta [[buffer(1)]],
    device uint* hist [[buffer(2)]], device uint* cnt [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  for (uint i = tid; i < 2048u; i += 256u) hist[i] = 0u;
  if (tid < 4u) cnt[tid] = 0u;
  float mn = INFINITY, mx = -INFINITY;
  for (uint i = tid; i < NTG_SCAN; i += 256u) {
    float2 v = tg_minmax[i];
    mn = min(mn, v.x); mx = max(mx, v.y);
  }
  mn = simd_min(mn); mx = simd_max(mx);
  threadgroup float rmn[8], rmx[8];
  if (lane == 0) { rmn[sg] = mn; rmx[sg] = mx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float tmn = (lane < 8u) ? rmn[lane] : INFINITY;
    float tmx = (lane < 8u) ? rmx[lane] : -INFINITY;
    tmn = simd_min(tmn); tmx = simd_max(tmx);
    if (lane == 0) {
      float span = tmx - tmn;
      meta[0] = tmn;
      meta[1] = tmx;
      meta[2] = (span > 1e-12f) ? (2047.999f / span) : 0.0f;
      meta[3] = 0.0f;
    }
  }
}

// 4. k_hist (243 TGs x 256 thr): 2048-bin histogram of SLC-hot scores[V] using 8 KB TG local histogram
kernel void k_hist(device const float* scores [[buffer(0)]], device const float* meta [[buffer(1)]],
    device atomic_uint* hist [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint lhist[2048];
  for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&lhist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float gmin = meta[0], inv = meta[2];
  const uint base = tg * 1024u;
  #pragma unroll
  for (uint j = 0; j < 4u; j++) {
    const uint row = base + j * 256u + tid;
    if (row < V) {
      int b = clamp(int((scores[row] - gmin) * inv), 0, 2047);
      atomic_fetch_add_explicit(&lhist[b], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 2048u; i += 256u) {
    uint c = atomic_load_explicit(&lhist[i], memory_order_relaxed);
    if (c != 0u) atomic_fetch_add_explicit(&hist[i], c, memory_order_relaxed);
  }
}

// 5. k_cutoff (1 TG x 256 thr): find exact bucket b_cut, n_strict, n_tie for TOPK=2048
kernel void k_cutoff(device const uint* hist [[buffer(0)]], device uint* cut_meta [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint bsum[256];
  uint s = 0u;
  const uint base = tid * 8u;
  #pragma unroll
  for (uint j = 0; j < 8u; j++) s += hist[base + j];
  bsum[tid] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint acc = 0u;
    int blk = 255;
    for (; blk >= 0; blk--) {
      if (acc + bsum[blk] >= TOPK) break;
      acc += bsum[blk];
    }
    if (blk < 0) blk = 0;
    uint b_cut = 0u;
    for (int j = 7; j >= 0; j--) {
      uint idx = uint(blk) * 8u + uint(j);
      uint c = hist[idx];
      if (acc + c >= TOPK) { b_cut = idx; break; }
      acc += c;
    }
    cut_meta[0] = b_cut;
    cut_meta[1] = acc;             // n_strict (< TOPK)
    cut_meta[2] = TOPK - acc;      // n_tie (>= 1)
    cut_meta[3] = 0u;
  }
}

// 6. k_compact (243 TGs x 256 thr): emit exact TOPK=2048 candidate row IDs
kernel void k_compact(device const float* scores [[buffer(0)]], device const float* meta [[buffer(1)]],
    device const uint* cut_meta [[buffer(2)]], device atomic_uint* cnt [[buffer(3)]], device uint* cand [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const float gmin = meta[0], inv = meta[2];
  const uint b_cut = cut_meta[0], n_strict = cut_meta[1], n_tie = cut_meta[2];
  const uint base = tg * 1024u;
  #pragma unroll
  for (uint j = 0; j < 4u; j++) {
    const uint row = base + j * 256u + tid;
    if (row < V) {
      uint b = uint(clamp(int((scores[row] - gmin) * inv), 0, 2047));
      if (b > b_cut) {
        uint pos = atomic_fetch_add_explicit(&cnt[0], 1u, memory_order_relaxed);
        if (pos < TOPK) cand[pos] = row;
      } else if (b == b_cut) {
        uint pos = atomic_fetch_add_explicit(&cnt[1], 1u, memory_order_relaxed);
        if (pos < n_tie) cand[n_strict + pos] = row;
      }
    }
  }
}

// 5b. k_cutoff_128 / k_compact_128: top-128 candidate extraction for STQ M=1 draft rescore
kernel void k_cutoff_128(device const uint* hist [[buffer(0)]], device uint* cut_meta [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint bsum[256];
  uint s = 0u;
  const uint base = tid * 8u;
  #pragma unroll
  for (uint j = 0; j < 8u; j++) s += hist[base + j];
  bsum[tid] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint acc = 0u;
    int blk = 255;
    for (; blk >= 0; blk--) {
      if (acc + bsum[blk] >= 128u) break;
      acc += bsum[blk];
    }
    if (blk < 0) blk = 0;
    uint b_cut = 0u;
    for (int j = 7; j >= 0; j--) {
      uint idx = uint(blk) * 8u + uint(j);
      uint c = hist[idx];
      if (acc + c >= 128u) { b_cut = idx; break; }
      acc += c;
    }
    cut_meta[0] = b_cut;
    cut_meta[1] = acc;
    cut_meta[2] = 128u - acc;
    cut_meta[3] = 0u;
  }
}

kernel void k_compact_128(device const float* scores [[buffer(0)]], device const float* meta [[buffer(1)]],
    device const uint* cut_meta [[buffer(2)]], device atomic_uint* cnt [[buffer(3)]], device uint* cand [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const float gmin = meta[0], inv = meta[2];
  const uint b_cut = cut_meta[0], n_strict = cut_meta[1], n_tie = cut_meta[2];
  const uint base = tg * 1024u;
  #pragma unroll
  for (uint j = 0; j < 4u; j++) {
    const uint row = base + j * 256u + tid;
    if (row < V) {
      uint b = uint(clamp(int((scores[row] - gmin) * inv), 0, 2047));
      if (b > b_cut) {
        uint pos = atomic_fetch_add_explicit(&cnt[0], 1u, memory_order_relaxed);
        if (pos < 128u) cand[pos] = row;
      } else if (b == b_cut) {
        uint pos = atomic_fetch_add_explicit(&cnt[1], 1u, memory_order_relaxed);
        if (pos < n_tie) cand[n_strict + pos] = row;
      }
    }
  }
}

// 5c. Wave 6K-2 exact deterministic top-32 128-row block selection from `k_frt1_scan_obc_keys` blk_keys.
kernel void k_top32_blocks(device const uint* blk_keys [[buffer(0)]], device uint* uniq_blks [[buffer(1)]],
    device uint* ia_rescore [[buffer(2)]], device uint* n_blks_out [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint N_BLKS = V / 128u;
  constexpr uint K_OUT = (N_BLKS < 32u) ? N_BLKS : 32u;
  constexpr uint USED_W = (N_BLKS + 31u) >> 5u;
  threadgroup uint used[USED_W];
  threadgroup uint rk[8], rb[8];
  for (uint i = tid; i < USED_W; i += 256u) used[i] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 0u; step < K_OUT; ++step) {
    uint best_k = 0u, best_b = 0xFFFFFFFFu;
    for (uint b = tid; b < N_BLKS; b += 256u) {
      if ((used[b >> 5u] & (1u << (b & 31u))) != 0u) continue;
      const uint k = blk_keys[b];
      if (best_b == 0xFFFFFFFFu || k > best_k || (k == best_k && b < best_b)) {
        best_k = k; best_b = b;
      }
    }
    const uint eff_k = (best_b != 0xFFFFFFFFu) ? (best_k + 1u) : 0u;
    const uint smx = simd_max(eff_k);
    const uint sb = simd_min((eff_k == smx && smx != 0u) ? best_b : 0xFFFFFFFFu);
    if (lane == 0u) { rk[sg] = smx; rb[sg] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint ek = (lane < 8u) ? rk[lane] : 0u;
      const uint eb = (lane < 8u) ? rb[lane] : 0xFFFFFFFFu;
      const uint gmx = simd_max(ek);
      const uint gb = simd_min((ek == gmx && gmx != 0u) ? eb : 0xFFFFFFFFu);
      if (lane == 0u && gb < N_BLKS) {
        uniq_blks[step] = gb;
        used[gb >> 5u] |= (1u << (gb & 31u));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    n_blks_out[0] = K_OUT;
    ia_rescore[0] = K_OUT;
    ia_rescore[1] = 1u;
    ia_rescore[2] = 1u;
    ia_rescore[3] = 0u;
  }
}

// 7. k_aff8_rescore (256 TGs x 256 thr = 8 simdgroups/TG -> 2048 exact rows):
//    Exact aff8 logits -> top_logits[2048] + per-TG argmax (ties -> lowest row)
kernel void k_aff8_rescore(device const uchar* qs [[buffer(0)]], device const uint* sb [[buffer(1)]],
    device const float* x [[buffer(2)]], device const uint* cand [[buffer(3)]],
    device float* top_logits [[buffer(4)]], device float* tg_val [[buffer(5)]], device uint* tg_row [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float xs[D];
  for (uint i = tid; i < D; i += 256u) xs[i] = x[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint idx = tg * 8u + sg;
  const uint row = cand[idx];
  const float val = affrow_tg(qs, sb, row, xs, lane);
  threadgroup float tv[8]; threadgroup uint tr[8];
  if (lane == 0) {
    top_logits[idx] = val;
    tv[sg] = val; tr[sg] = row;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float v = (lane < 8u) ? tv[lane] : -INFINITY;
    uint r = (lane < 8u) ? tr[lane] : 0xFFFFFFFFu;
    float mv = simd_max(v);
    uint mr = simd_min(v == mv ? r : 0xFFFFFFFFu);
    if (lane == 0) { tg_val[tg] = mv; tg_row[tg] = mr; }
  }
}

// Q38_MTP_DYN: max-softmax of the last call, p = 1 / sum_i exp(top_logits[i] - max) over the TOPK + NF exact candidates
kernel void k_phat(device const float* tl [[buffer(0)]], device const float* ov [[buffer(1)]], device float* out [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const float mx = ov[0]; float z = 0.0f;
  for (uint i = tid; i < TOPK + 256u; i += 256u) z += exp(tl[i] - mx);
  z = simd_sum(z);
  threadgroup float ts[8];
  if (lane == 0) ts[sg] = z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { float t = 0.0f; for (uint k = 0; k < 8u; k++) t += ts[k]; out[0] = 1.0f / t; }
}

// R70 Q38_PHAT_DEDUP: k_phat with every candidate counted once. The NF forced rows follow the TOPK candidates in topl;
// a forced row that also ranks in the TOPK appears twice there, and when it is the argmax the k_phat sum caps p at 0.5
kernel void k_phat_dd(device const float* tl [[buffer(0)]], device const float* ov [[buffer(1)]], device float* out [[buffer(2)]],
    device const uint* cand [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const float mx = ov[0]; float z = 0.0f;
  for (uint i = tid; i < TOPK; i += 256u) z += exp(tl[i] - mx);
  for (uint i = TOPK + tid; i < TOPK + 256u; i += 256u) {
    const uint r = cand[i]; bool dup = false;
    for (uint j = 0; j < TOPK && !dup; j++) dup = cand[j] == r;
    if (!dup) z += exp(tl[i] - mx);
  }
  z = simd_sum(z);
  threadgroup float ts[8];
  if (lane == 0) ts[sg] = z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { float t = 0.0f; for (uint k = 0; k < 8u; k++) t += ts[k]; out[0] = 1.0f / t; }
}

// 8. k_argmax_final (1 TG x 256 thr): reduce N_IN (256 or 640) TG bests -> out_row[0], out_val[0]
kernel void k_argmax_final(device const float* tg_val [[buffer(0)]], device const uint* tg_row [[buffer(1)]],
    device uint* out_row [[buffer(2)]], device float* out_val [[buffer(3)]], constant uint& n_in [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  float bv = -INFINITY; uint br = 0xFFFFFFFFu;
  for (uint i = tid; i < n_in; i += 256u) {
    float v = tg_val[i]; uint r = tg_row[i];
    if (v > bv || (v == bv && r < br)) { bv = v; br = r; }
  }
  float mv = simd_max(bv);
  uint mr = simd_min(bv == mv ? br : 0xFFFFFFFFu);
  threadgroup float tv[8]; threadgroup uint tr[8];
  if (lane == 0) { tv[sg] = mv; tr[sg] = mr; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float v = (lane < 8u) ? tv[lane] : -INFINITY;
    uint r = (lane < 8u) ? tr[lane] : 0xFFFFFFFFu;
    float fv = simd_max(v);
    uint fr = simd_min(v == fv ? r : 0xFFFFFFFFu);
    if (lane == 0) { out_row[0] = fr; out_val[0] = fv; }
  }
}

// Dense reference: exact aff8 over all V=248,320 rows (640 TGs x 256 thr = 8 simdgroups/TG)
kernel void k_aff8_dense(device const uchar* qs [[buffer(0)]], device const uint* sb [[buffer(1)]],
    device const float* x [[buffer(2)]], device float* tg_val [[buffer(3)]], device uint* tg_row [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float xs[D];
  for (uint i = tid; i < D; i += 256u) xs[i] = x[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float bv = -INFINITY; uint br = 0xFFFFFFFFu;
  for (uint row = tg * 8u + sg; row < V; row += NTG_DENSE * 8u) {
    float v = affrow_tg(qs, sb, row, xs, lane);
    if (v > bv || (v == bv && row < br)) { bv = v; br = row; }
  }
  threadgroup float tv[8]; threadgroup uint tr[8];
  if (lane == 0) { tv[sg] = bv; tr[sg] = br; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float v = (lane < 8u) ? tv[lane] : -INFINITY;
    uint r = (lane < 8u) ? tr[lane] : 0xFFFFFFFFu;
    float mv = simd_max(v);
    uint mr = simd_min(v == mv ? r : 0xFFFFFFFFu);
    if (lane == 0) { tg_val[tg] = mv; tg_row[tg] = mr; }
  }
}
"#;
    s
}

/// tokens of the multi-token scan (MTP verify): T[2048 M] TG floats for M <= 3 (24 KB), half for M = 4 .. 6 (<= 24 KB), one
/// P4 pass for all M (before: M = 4 .. 6 ran as two chunks of <= 3). The scan only ranks the top-TOPK candidates; the token
/// is the exact aff8 argmax over them, so the half tables only move near-cutoff ranks (Q38_LMH_HALF=0: chunks of 3, float)
pub const MMAX_LM: usize = 6;
pub fn mmax_lm() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        if std::env::var("Q38_LMH_HALF")
            .map(|v| v == "0")
            .unwrap_or(false)
        {
            3
        } else {
            MMAX_LM
        }
    })
}
pub(super) fn scan_m(m: usize, d: usize, v: usize) -> String {
    let nblk = d / 512;
    let ntg_scan = v / 256;
    let mut s = String::new();
    writeln!(s, "kernel void k_frt1_scan_m{m}(device const uint4* P4 [[buffer(0)]], device const half* S [[buffer(1)]],").unwrap();
    s += "    device const float* x_had [[buffer(2)]], device float* scores [[buffer(3)]], device float2* tg_minmax [[buffer(4)]],\n";
    s += "    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n";
    let ty = if m > 3 { "half" } else { "float" };
    writeln!(
        s,
        "  threadgroup {ty} T[{}]; threadgroup float R[16];\n  const uint row = tg * 256u + tid;",
        2048 * m
    )
    .unwrap();
    for t in 0..m {
        writeln!(s, "  float acc{t} = 0.0f;").unwrap();
    }
    writeln!(
        s,
        "  for (uint blk = 0; blk < {nblk}u; blk++) {{\n    const uint xbase = blk * 512u;"
    )
    .unwrap();
    writeln!(s, "    for (uint e = tid; e < {}u; e += 256u) {{ const uint t = e >> 11, ee = e & 2047u, g4 = ee >> 4, m = ee & 15u;", 2048 * m).unwrap();
    s += "      device const float* xp = x_had + t * D + xbase + g4 * 4u;\n";
    writeln!(s, "      T[e] = {ty}((((m & 1u) ? xp[0] : -xp[0]) + ((m & 2u) ? xp[1] : -xp[1])) + (((m & 4u) ? xp[2] : -xp[2]) + ((m & 8u) ? xp[3] : -xp[3]))); }}").unwrap();

    s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    #pragma unroll\n    for (uint lg = 0; lg < 4u; lg++) {\n";
    s += "      const uint g = blk * 4u + lg; const uint4 w = P4[(ulong)g * V + row]; const float sc = float(S[(ulong)g * V + row]);\n";
    for t in 0..m {
        writeln!(
            s,
            "      {{ threadgroup const {ty}* t = T + {}u + lg * 512u; float d = 0.0f;",
            t * 2048
        )
        .unwrap();
        for (wi, wn) in ["w.x", "w.y", "w.z", "w.w"].iter().enumerate() {
            for ni in 0..8 {
                let sh = ni * 4;
                let nib = if sh == 0 {
                    format!("({wn} & 15u)")
                } else {
                    format!("(({wn} >> {sh}u) & 15u)")
                };
                if m > 3 {
                    writeln!(s, "        d += float(t[{}u + {nib}]);", (wi * 8 + ni) * 16).unwrap();
                } else {
                    writeln!(s, "        d += t[{}u + {nib}];", (wi * 8 + ni) * 16).unwrap();
                }
            }
        }
        writeln!(s, "        acc{t} = fma(sc, d, acc{t}); }}").unwrap();
    }
    s += "    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n  }\n";
    for t in 0..m {
        writeln!(s, "  scores[{}u + row] = acc{t};", t * v).unwrap();
        writeln!(s, "  {{ float mn = simd_min(acc{t}), mx = simd_max(acc{t}); if (lane == 0) {{ R[sg] = mn; R[8u + sg] = mx; }}").unwrap();
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        s += "    if (sg == 0) { float tmn = (lane < 8u) ? R[lane] : INFINITY; float tmx = (lane < 8u) ? R[8u + lane] : -INFINITY; tmn = simd_min(tmn); tmx = simd_max(tmx);\n";
        writeln!(
            s,
            "      if (lane == 0) tg_minmax[{}u + tg] = float2(tmn, tmx); }}",
            t * ntg_scan
        )
        .unwrap();
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup); }\n";
    }
    s += "}\n";
    s
}
