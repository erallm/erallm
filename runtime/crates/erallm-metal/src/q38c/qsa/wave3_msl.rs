//! ADR-0003 Metal Wave 3 MSL (additive): a standalone library compiled only when a Wave 3 toggle is set
//! (`Kern::bind_wave3`) and always dumped for the offline `xcrun metal -Werror` audit (`wave3_qsa.metal`).
//! The library re-emits the attention prelude (constants, KV helpers, `norm_rope`, `norm_rope_128`) and adds new
//! kernels only; no baseline kernel text is edited or re-emitted. `-Wunused-parameter` is silenced around the
//! re-emitted `kv_put` definition only (`quiet_kv_put`).

/// Wave 3 kernel names (KV-reading kernels also get a `_kb` copy for the MTP head's bf16 cache under `kvb_mtp`).
pub const WAVE3_KERNELS: [&str; 4] = [
    "k_attn_step_qsa_gsk",
    "k_qsa_gsk_comb",
    "k_qsa_pf_tile_union",
    "k_attn_pf_qsa_union",
];
/// Wave 3 kernels that read the KV cache (`_kb` copies exist for these two only).
pub const WAVE3_KV_KERNELS: [&str; 2] = ["k_attn_step_qsa_gsk", "k_attn_pf_qsa_union"];

/// Reused baseline helper text with `-Wunused-parameter` silenced around the re-emitted `kv_put` definition only
/// (its signature keeps parameters the bf16 / fp32 KV formats ignore). Every other helper and every Wave 3 kernel
/// compiles under the full `-Wall -Wextra -Werror` set. The helper text itself is copied unchanged.
pub(super) fn quiet_kv_put(helpers: &str) -> String {
    const SIG: &str = "inline float kv_put(";
    let a = helpers.find(SIG).expect("attn helpers: kv_put");
    assert!(
        !helpers[a + SIG.len()..].contains(SIG),
        "attn helpers: one kv_put"
    );
    let mut depth = 0usize;
    let mut end = None;
    for (j, c) in helpers[a..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 1 => {
                end = Some(a + j + 1);
                break;
            }
            '}' => depth -= 1,
            _ => {}
        }
    }
    let b = end.expect("kv_put: closing brace");
    let b = b + usize::from(helpers[b..].starts_with('\n'));
    format!(
        "{}#pragma clang diagnostic push\n#pragma clang diagnostic ignored \"-Wunused-parameter\"\n{}#pragma clang diagnostic pop\n{}",
        &helpers[..a],
        &helpers[a..b],
        &helpers[b..]
    )
}

/// The attention prelude of `attn::attn_msl_rope` (everything before its first kernel).
pub(super) fn attn_prelude(cfg: &crate::model_cfg::ModelCfg) -> String {
    attn_prelude_for(cfg, crate::eng::tmax())
}

/// The attention prelude of `attn::attn_msl_rope` for an explicit `tmax`.
pub(super) fn attn_prelude_for(cfg: &crate::model_cfg::ModelCfg, tmax: usize) -> String {
    let full = crate::attn::attn_msl_rope(
        cfg.qsa_qh,
        cfg.qsa_kvh,
        cfg.qsa_hd,
        cfg.qsa_rot,
        &crate::eng::rope_cfg(),
        cfg.eps,
        tmax,
    );
    let end = full.find("\nkernel void ").expect("attn prelude: kernel");
    let pre = full[..end].to_string();
    assert!(
        pre.contains("inline void norm_rope_128("),
        "attn prelude: norm_rope_128"
    );
    pre
}

/// `k_attn_step_qsa_gsk`: split-K GQA-grouped decode partials. Grid `(NQ / G, S_max, M)` x 256 threads, `bt = (0, M,
/// tt0, mask_lo)`. Token `t` (position `pos`, `nk` keys) uses its own `S = max(min(nk / MK, W3SC), 1)`
/// (`wave3::choose_qsa_decode_splits`; never a function of `M`, R1-B1); TGs with `sp >= S` exit at once. TG
/// `(hg, sp, t)` holds q-heads `hg G .. hg G + G - 1` of token `t` in registers, walks key slots `ii = 8 sp + sg,
/// + 8 S, ..` (same key list as `k_attn_step_qsa`: dense = every key `<= pos`, sparse = the `4 IXTOPK` selected keys
/// then the tail), loads each K / V row once for the G heads, merges its 8 simdgroups and writes `(MX, Z, O[HD])` to
/// `part[((t NQ + h) W3SC + sp) (HD + 2)]`. An empty split writes `(-INF, 0, 0)`.
fn gsk_msl(g: usize, mm: usize, topk: usize, cap: usize) -> String {
    let mk = super::wave3::W3_MIN_KEYS_PER_SPLIT;
    format!(
        r#"
kernel void k_attn_step_qsa_gsk(device const float* proj [[buffer(0)]], device const ushort* qn [[buffer(1)]], device const KVT* kc [[buffer(3)]], device const KVT* vc [[buffer(4)]],
    device const uint* ctl [[buffer(6)]], constant uint4& bt [[buffer(7)]], device const uint* sel0 [[buffer(8)]], device float* part [[buffer(9)]],
    uint3 hst [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint G = {g}, W3TK = {topk}, W3SC = {cap}u, MK = {mk}u;
  const uint h0 = hst.x * G, sp = hst.y, t = hst.z;
  if (t >= bt.w && t >= (ctl[3] == 0u ? {mm}u : min(ctl[3], {mm}u))) return;
  const uint pos = ctl[0] + bt.z + t;
  const uint qc = (pos + 1u) / 4u, tail0 = 4u * qc; const bool qsp = qc > W3TK; const uint nk = qsp ? 4u * W3TK + (pos + 1u - tail0) : pos + 1u;
  const uint S = max(min(nk / MK, W3SC), 1u);
  if (sp >= S) return;
  constexpr uint FO_ROWS = (G > 8u) ? G : 8u;
  threadgroup float buf[HD], red[8], fm[8], fz[8], fo[FO_ROWS * HD];
  const uint kh = h0 / (NQ / NKV);
  device const uint* sel = sel0 + t * W3TK;
  device const float* pr = proj + t * ASTR;
  float4 o0[G], o1[G]; float m[G], z[G];
  #pragma unroll
  for (uint g = 0; g < G; g++) {{
    fo[g * HD + i] = norm_rope(pr[(h0 + g) * 2 * HD + i], buf, red, qn, i, lane, sg, float(int(pos) + as_type<int>(ctl[2])));
    m[g] = -INFINITY; z[g] = 0.0f; o0[g] = float4(0.0f); o1[g] = float4(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  for (uint ii = 8u * sp + sg; ii < nk; ii += 8u * S) {{ const uint u = !qsp ? ii : (ii < 4u * W3TK ? 4u * sel[ii >> 2] + (ii & 3u) : tail0 + (ii - 4u * W3TK));
    float4 k0, k1, v0, v1;
    kv_ld8(kc, kh * TMAX + u, lane, k0, k1); kv_ld8(vc, kh * TMAX + u, lane, v0, v1);
    #pragma unroll
    for (uint g = 0; g < G; g++) {{
      const float4 q0 = ((threadgroup const float4*)(fo + g * HD))[2 * lane];
      const float4 q1 = ((threadgroup const float4*)(fo + g * HD))[2 * lane + 1];
      float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * SCALE;
      float mn = max(m[g], sc), c = exp(m[g] - mn), p = exp(sc - mn);
      z[g] = z[g] * c + p; o0[g] = o0[g] * c + p * v0; o1[g] = o1[g] * c + p * v1; m[g] = mn;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (uint g = 0; g < G; g++) {{
    if (lane == 0) {{ fm[sg] = m[g]; fz[sg] = z[g]; }}
    ((threadgroup float4*)fo)[sg * (HD / 4) + 2 * lane] = o0[g]; ((threadgroup float4*)fo)[sg * (HD / 4) + 2 * lane + 1] = o1[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float MX = fm[0]; for (uint k = 1; k < 8; k++) MX = max(MX, fm[k]);
    float Z = 0.0f, O = 0.0f;
    for (uint k = 0; k < 8; k++) {{ if (fz[k] > 0.0f) {{ const float e = exp(fm[k] - MX); Z += fz[k] * e; O += fo[k * HD + i] * e; }} }}
    device float* pp = part + ((t * NQ + h0 + g) * W3SC + sp) * (HD + 2);
    pp[2 + i] = O; if (i == 0) {{ pp[0] = MX; pp[1] = Z; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
}}
"#
    )
}

/// `k_qsa_gsk_comb`: grid `(NQ, M)` x 256 threads. Recomputes token `t`'s own `S` from its position (as
/// `k_attn_step_qsa_gsk`), merges its S partials in ascending `s` (splits with `Z == 0` skipped),
/// `og[nsl(t, h HD + i, M)] = (O / Z) * sigmoid(gate)` (`0` if every split is empty).
fn comb_msl(mm: usize, topk: usize, cap: usize) -> String {
    let mk = super::wave3::W3_MIN_KEYS_PER_SPLIT;
    format!(
        r#"
kernel void k_qsa_gsk_comb(device const float* proj [[buffer(0)]], device const float* part [[buffer(1)]], device float* og [[buffer(2)]],
    device const uint* ctl [[buffer(3)]], constant uint4& bt [[buffer(4)]],
    uint2 ht [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {{
  constexpr uint W3TK = {topk}, W3SC = {cap}u, MK = {mk}u;
  const uint h = ht.x, t = ht.y;
  if (t >= bt.w && t >= (ctl[3] == 0u ? {mm}u : min(ctl[3], {mm}u))) return;
  const uint pos = ctl[0] + bt.z + t, qc = (pos + 1u) / 4u;
  const uint nk = qc > W3TK ? 4u * W3TK + (pos + 1u - 4u * qc) : pos + 1u;
  const uint S = max(min(nk / MK, W3SC), 1u);
  device const float* p0 = part + (t * NQ + h) * W3SC * (HD + 2);
  float MX = -INFINITY;
  for (uint s = 0; s < S; s++) {{ if (p0[s * (HD + 2) + 1] > 0.0f) MX = max(MX, p0[s * (HD + 2)]); }}
  float Z = 0.0f, O = 0.0f;
  for (uint s = 0; s < S; s++) {{ device const float* pp = p0 + s * (HD + 2); if (pp[1] > 0.0f) {{ const float e = exp(pp[0] - MX); Z += pp[1] * e; O += pp[2 + i] * e; }} }}
  const float gt = proj[t * ASTR + h * 2 * HD + HD + i];
  og[nsl(t, h * HD + i, bt.y)] = (Z > 0.0f ? O / Z : 0.0f) * (1.0f / (1.0f + exp(-gt)));
}}
"#
    )
}

/// `k_qsa_pf_tile_union`: grid `(tiles)` x 256 threads, `cfg = (t_first, n_sparse, 0, 0)`. Tile `tl` covers the sparse
/// queries `q = 0 .. q_cnt` (`q_cnt = min(4, n_sparse - 4 tl)`) at sel rows `t_first + 4 tl + q`. Keys
/// `(pool << 2) | q` (pad `0xFFFFFFFF`) are bitonic-sorted in TG memory (`NS = next_pow2(4 IXTOPK)` u32), then runs of
/// equal pool compact to `upool[tl][j]` (ascending, unique) and `umask[tl][j]` (OR of `1 << q`); `ucnt[tl]` = length.
fn tile_union_msl(topk: usize) -> String {
    let ns = super::wave3::union_sort_len(topk);
    format!(
        r#"
kernel void k_qsa_pf_tile_union(device const uint* sel0 [[buffer(0)]], device uint* upool [[buffer(1)]], device uchar* umask [[buffer(2)]], device uint* ucnt [[buffer(3)]],
    constant uint4& cfg [[buffer(4)]], uint tl [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint W3TK = {topk}, NS = {ns}, UC = 4u * W3TK, CH = (NS + 255u) / 256u;
  const uint t_first = cfg.x, n_sp = cfg.y;
  if (4u * tl >= n_sp) return;
  const uint q_cnt = min(4u, n_sp - 4u * tl), n_in = q_cnt * W3TK;
  threadgroup uint key[NS];
  threadgroup uint wsum[8];
  for (uint e = tid; e < NS; e += 256u) {{
    uint v = 0xFFFFFFFFu;
    if (e < n_in) {{ const uint q = e / W3TK; v = (sel0[(t_first + 4u * tl + q) * W3TK + (e - q * W3TK)] << 2u) | q; }}
    key[e] = v;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2u; k <= NS; k <<= 1u) {{
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {{
      for (uint p = tid; p < NS / 2u; p += 256u) {{
        const uint lo = 2u * j * (p / j) + (p % j), hi = lo + j;
        const bool up = (lo & k) == 0u;
        const uint a = key[lo], b = key[hi];
        if (up ? (a > b) : (a < b)) {{ key[lo] = b; key[hi] = a; }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}
  const uint e0 = tid * CH;
  uint cnt = 0u;
  for (uint e = e0; e < min(e0 + CH, n_in); e++) cnt += (e == 0u || (key[e] >> 2u) != (key[e - 1u] >> 2u)) ? 1u : 0u;
  const uint pre = simd_prefix_exclusive_sum(cnt);
  if (lane == 31u) wsum[sg] = pre + cnt;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base = pre;
  for (uint w = 0u; w < sg; w++) base += wsum[w];
  if (tid == 0u) {{ uint tot = 0u; for (uint w = 0u; w < 8u; w++) tot += wsum[w]; ucnt[tl] = tot; }}
  for (uint e = e0; e < min(e0 + CH, n_in); e++) {{
    const uint pl = key[e] >> 2u;
    if (e != 0u && (key[e - 1u] >> 2u) == pl) continue;
    uint msk = 0u;
    for (uint f = e; f < n_in && (key[f] >> 2u) == pl; f++) msk |= 1u << (key[f] & 3u);
    upool[tl * UC + base] = pl; umask[tl * UC + base] = uchar(msk);
    base++;
  }}
}}
"#
    )
}

/// `k_attn_pf_qsa_union`: grid `(tiles, NQ / G_PF)` x 128 threads, `cfg = (sub_off, mt_tot, t_first, n_sparse)`.
/// Simdgroup `q < q_cnt` owns query `t = sub_off + t_first + 4 tl + q` and its G_PF heads (registers). Per step the
/// 4 simdgroups stage 2 union pools (8 K / V rows, 16 KiB) once; simdgroup q folds row r iff bit q of its pool's mask
/// is set, then walks its own tail `[4 ((pos + 1) / 4), pos]` (every key `<= pos` if `pos` is dense on the GPU).
fn union_attn_msl(g_pf: usize, topk: usize) -> String {
    format!(
        r#"
kernel void k_attn_pf_qsa_union(device const float* proj [[buffer(0)]], device const ushort* qn [[buffer(1)]], device const KVT* kc [[buffer(3)]], device const KVT* vc [[buffer(4)]],
    device float* og [[buffer(5)]], device const uint* ctl [[buffer(6)]], constant uint4& cfg [[buffer(7)]],
    device const uint* upool [[buffer(8)]], device const uchar* umask [[buffer(9)]], device const uint* ucnt [[buffer(10)]],
    uint2 ht [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  constexpr uint G_PF = {g_pf}u, W3TK = {topk}, UC = 4u * W3TK;
  const uint sub_off = cfg.x, mt_tot = cfg.y, t_first = cfg.z, n_sp = cfg.w;
  const uint tl = ht.x, h0 = ht.y * G_PF;
  if (4u * tl >= n_sp || h0 >= NQ) return;
  const uint q_cnt = min(4u, n_sp - 4u * tl), tq0 = sub_off + t_first + 4u * tl;
  const uint kh = h0 / (NQ / NKV);
  const int dl = as_type<int>(ctl[2]);
  const bool act = sg < q_cnt;
  const uint t_abs = tq0 + min(sg, q_cnt - 1u), pos = ctl[0] + t_abs;
  threadgroup float ks[8][HD], vs[8][HD], qb[HD], q_red[4];
  float4 q0[G_PF], q1[G_PF], o0[G_PF], o1[G_PF]; float m[G_PF], z[G_PF];
  #pragma unroll
  for (uint g = 0; g < G_PF; g++) {{ q0[g] = float4(0.0f); q1[g] = float4(0.0f); o0[g] = float4(0.0f); o1[g] = float4(0.0f); m[g] = -INFINITY; z[g] = 0.0f; }}
  for (uint q = 0u; q < q_cnt; q++) {{
    const float pq = float(int(ctl[0] + tq0 + q) + dl);
    #pragma unroll
    for (uint g = 0; g < G_PF; g++) {{
      norm_rope_128(proj + (tq0 + q) * ASTR + (h0 + g) * 2u * HD, qb, q_red, qn, tid, lane, sg, pq);
      if (sg == q) {{ q0[g] = ((threadgroup const float4*)qb)[2u * lane]; q1[g] = ((threadgroup const float4*)qb)[2u * lane + 1u]; }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}
  const uint qc = (pos + 1u) / 4u, tail0 = 4u * qc; const bool qsp = qc > W3TK;
  const uint uc = ucnt[tl];
  device const uint* up = upool + tl * UC;
  device const uchar* um = umask + tl * UC;
  for (uint b0 = 0u; b0 < uc; b0 += 2u) {{
    for (uint j = 0u; j < 2u; j++) {{
      const uint r = sg + 4u * j, b = b0 + j;
      float4 ka = float4(0.0f), kb = float4(0.0f), va = float4(0.0f), vb = float4(0.0f);
      if (b < uc) {{ const uint row = kh * TMAX + 4u * up[b] + sg; kv_ld8(kc, row, lane, ka, kb); kv_ld8(vc, row, lane, va, vb); }}
      ((threadgroup float4*)ks[r])[2u * lane] = ka; ((threadgroup float4*)ks[r])[2u * lane + 1u] = kb;
      ((threadgroup float4*)vs[r])[2u * lane] = va; ((threadgroup float4*)vs[r])[2u * lane + 1u] = vb;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act && qsp) {{
      for (uint r = 0u; r < 8u; r++) {{
        const uint b = b0 + (r >> 2u);
        if (b >= uc || ((uint(um[b]) >> sg) & 1u) == 0u) continue;
        const float4 k0 = ((threadgroup const float4*)ks[r])[2u * lane], k1 = ((threadgroup const float4*)ks[r])[2u * lane + 1u];
        const float4 v0 = ((threadgroup const float4*)vs[r])[2u * lane], v1 = ((threadgroup const float4*)vs[r])[2u * lane + 1u];
        #pragma unroll
        for (uint g = 0; g < G_PF; g++) {{
          const float sc = simd_sum(dot(q0[g], k0) + dot(q1[g], k1)) * SCALE;
          const float mn = max(m[g], sc), c = exp(m[g] - mn), p = exp(sc - mn);
          z[g] = z[g] * c + p; o0[g] = o0[g] * c + p * v0; o1[g] = o1[g] * c + p * v1; m[g] = mn;
        }}
      }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  if (!act) return;
  for (uint u = qsp ? tail0 : 0u; u <= pos; u++) {{
    float4 k0, k1, v0, v1;
    kv_ld8(kc, kh * TMAX + u, lane, k0, k1); kv_ld8(vc, kh * TMAX + u, lane, v0, v1);
    #pragma unroll
    for (uint g = 0; g < G_PF; g++) {{
      const float sc = simd_sum(dot(q0[g], k0) + dot(q1[g], k1)) * SCALE;
      const float mn = max(m[g], sc), c = exp(m[g] - mn), p = exp(sc - mn);
      z[g] = z[g] * c + p; o0[g] = o0[g] * c + p * v0; o1[g] = o1[g] * c + p * v1; m[g] = mn;
    }}
  }}
  device const float* pr = proj + t_abs * ASTR;
  #pragma unroll
  for (uint g = 0; g < G_PF; g++) {{
    const float4 oo[2] = {{ o0[g], o1[g] }};
    for (uint e = 0u; e < 8u; e++) {{
      const uint d = 8u * lane + e;
      const float gt = pr[(h0 + g) * 2u * HD + HD + d];
      og[nsl(t_abs, (h0 + g) * HD + d, mt_tot)] = (oo[e >> 2u][e & 3u] / z[g]) * (1.0f / (1.0f + exp(-gt)));
    }}
  }}
}}
"#
    )
}

/// The KV-reading Wave 3 kernels again with the bf16 cache helpers, every KV identifier renamed and every kernel
/// name suffixed `_kb` (the `attn::attn_kb_msl` convention for the MTP head layer under `kvb_mtp`).
pub(super) fn kb_copy(src: &str) -> String {
    let mut s = quiet_kv_put(&crate::attn::kv_defs_q(0)) + src;
    for (a, b) in [
        ("KVT4", "KVB4"),
        ("KVT", "KVB"),
        ("kvs(", "kvs_b("),
        ("kvr(", "kvr_b("),
        ("kvl(", "kvl_b("),
        ("kv_put(", "kv_put_b("),
        ("kv_ld8(", "kv_ld8_b("),
    ] {
        s = s.replace(a, b);
    }
    let mut o = String::with_capacity(s.len() + 64);
    let mut rest = s.as_str();
    while let Some(i) = rest.find("kernel void ") {
        let j = i + 12 + rest[i + 12..].find('(').expect("kernel name");
        o += &rest[..j];
        o += "_kb";
        rest = &rest[j..];
    }
    o + rest
}

/// Standalone Wave 3 library for `cfg` (decode group `G = attn_pf_qsa_g_for`, split cap
/// `wave3::qsa_decode_split_cap(NQ, G, W3_MAX_SPLITS)`, QSA budget `topk`); `with_kb` adds the `_kb` copies of the
/// KV-reading kernels. Union prefill kernels are emitted iff `1 <= topk <= W3_UNION_CAP / 4` (the exact budget range
/// `wave3::open_cfg` accepts for `PF_UNION=1`, avoiding `/ 0` or >32 KiB TG smem at unsupported budgets, R4-M1).
pub fn wave3_library_src(cfg: &crate::model_cfg::ModelCfg, topk: usize, with_kb: bool) -> String {
    let g = super::attn_pf_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh);
    let mm = crate::eng::MMAX;
    let cap = super::wave3::qsa_decode_split_cap(cfg.qsa_qh, g, super::wave3::W3_MAX_SPLITS);
    let emit_union = (1..=super::wave3::W3_UNION_CAP / 4).contains(&topk);
    let mut s = String::from(
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
    );
    s += "inline uint nsl(uint t, uint k, uint M) { return (k / 1024u) * M * 1024u + t * 1024u + (k % 1024u); }\n";
    s += &quiet_kv_put(&attn_prelude(cfg));
    let mut kv = gsk_msl(g, mm, topk, cap);
    if emit_union {
        kv += &union_attn_msl(g, topk);
    }
    s += &kv;
    s += &comb_msl(mm, topk, cap);
    if emit_union {
        s += &tile_union_msl(topk);
    }
    if with_kb {
        s += &kb_copy(&kv);
    }
    s
}

/// The exact Wave 3 library `Kern::bind_wave3` compiles: [`wave3_library_src`] plus, when `w6h`
/// (`Wave3QsaCfg::w6h`), the Wave 6L-2 kernels of [`wave3_w6h_src`]. The offline `-Werror` audit dumps the
/// `w6h = true, with_kb = true` assembly as `wave3_w6h_qsa.metal` (`wave3_qsa.metal` keeps the baseline text).
pub fn wave3_complete_library_src(
    cfg: &crate::model_cfg::ModelCfg,
    topk: usize,
    with_kb: bool,
    w6h: bool,
) -> String {
    let mut s = wave3_library_src(cfg, topk, with_kb);
    if w6h {
        s += &wave3_w6h_src(cfg, topk, with_kb);
    }
    s
}

/// Shape gate of the Wave 6L-2 QSA kernels: `head_dim == 256` and GQA group `G in {4, 6, 8}`.
pub fn w6h_qsa_validate(cfg: &crate::model_cfg::ModelCfg) -> Result<(), String> {
    let g = super::attn_pf_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh);
    if cfg.qsa_hd != 256 || !matches!(g, 4 | 6 | 8) {
        return Err(format!(
            "Wave 6L-2 QSA decode requires head_dim == 256 and GQA group in {{4, 6, 8}} (got hd={}, G={g})",
            cfg.qsa_hd
        ));
    }
    Ok(())
}

/// Wave 6L-2 (`ERALLM_METAL_WAVE6_DECODE=1`) kernels appended to the Wave 3 library (baseline text unchanged):
/// - `k_qsa_qprep_w6h` (grid `(M, NQ)` x 256): the baseline `norm_rope(q)` once per (token, head), pre-scaled by
///   `SCALE * log2(e)`, into `part[QOFF + (t NQ + h) HD]` (`QOFF = MMAX NQ W6H_QSA_MAX_SPLITS (HD + 2)`).
/// - `k_attn_step_qsa_gsk_w6h` (grid `(M, NQ / G, S_max)` x `32 G`, token fastest for L2 KV reuse), shape
///   [`w6h_gsk_shape`]: `G` simdgroups = `G / 2` head pairs x 2 key lanes, FP32 q in registers, exp2 online softmax,
///   fixed-order 2-lane merge. `S = clamp(nk / MK, 1, W6SC)` depends only on `(W6SC, nk)`, never on `M`.
/// - `k_qsa_gsk_comb_w6h` (grid `(M, NQ)` x 256): split weights `exp2(m_s - MX)` staged in TGSM once, then the
///   ascending-`s` merge + `sigmoid(gate)` (the baseline comb formula).
pub fn wave3_w6h_src(cfg: &crate::model_cfg::ModelCfg, topk: usize, with_kb: bool) -> String {
    use std::fmt::Write as _;
    let (consts, live) = w6h_ctx(cfg, topk, 0);
    let tok = W6H_TOK;
    let mut s = String::new();
    write!(
        s,
        r#"
kernel void k_qsa_qprep_w6h(device const float* proj [[buffer(0)]], device const ushort* qn [[buffer(1)]], device const uint* ctl [[buffer(6)]],
    constant uint4& bt [[buffer(7)]], device float* part [[buffer(9)]],
    uint2 th [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  {consts}
  const uint t = th.x, h = th.y;
  {live}
  const uint pos = ctl[0] + bt.z + t;
  threadgroup float buf[HD], red[8];
  const float q = norm_rope(proj[t * ASTR + h * 2 * HD + i], buf, red, qn, i, lane, sg, float(int(pos) + as_type<int>(ctl[2])));
  part[QOFF + (t * NQ + h) * HD + i] = q * (SCALE * 1.4426950408889634f);
}}

kernel void k_qsa_gsk_comb_w6h(device const float* proj [[buffer(0)]], device const float* part [[buffer(1)]], device float* og [[buffer(2)]],
    device const uint* ctl [[buffer(3)]], constant uint4& bt [[buffer(4)]],
    uint2 th [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {{
  {consts}
  const uint t = th.x, h = th.y;
  {live}
  {tok}
  device const float* p0 = part + (t * NQ + h) * W6SC * (HD + 2);
  threadgroup float ms[W6SC], zs[W6SC], ew[W6SC];
  if (i < S) {{ ms[i] = p0[i * (HD + 2)]; zs[i] = p0[i * (HD + 2) + 1]; }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float MX = -INFINITY;
  for (uint s = 0; s < S; s++) {{ if (zs[s] > 0.0f) MX = max(MX, ms[s]); }}
  if (i < S) ew[i] = zs[i] > 0.0f ? exp2(ms[i] - MX) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float Z = 0.0f, O = 0.0f;
  #pragma unroll(4)
  for (uint s = 0; s < S; s++) {{ const float e = ew[s]; Z += zs[s] * e; O += p0[s * (HD + 2) + 2 + i] * e; }}
  const float gt = proj[t * ASTR + h * 2 * HD + HD + i];
  og[nsl(t, h * HD + i, bt.y)] = (Z > 0.0f ? O / Z : 0.0f) * (1.0f / (1.0f + exp(-gt)));
}}
"#
    )
    .unwrap();
    let g = super::attn_pf_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh);
    let gsk = w6h_gsk_msl(
        "k_attn_step_qsa_gsk_w6h",
        &consts,
        &live,
        g,
        w6h_gsk_shape(g),
    );
    s += &gsk;
    if with_kb {
        let all = kb_copy(&gsk);
        let defs = kb_copy("");
        s += all.strip_prefix(defs.as_str()).expect("kb_copy prefix");
    }
    s
}

const W6H_TOK: &str = "const uint pos = ctl[0] + bt.z + t, qc = (pos + 1u) / 4u, tail0 = 4u * qc; const bool qsp = qc > W3TK;\n  const uint nk = qsp ? 4u * W3TK + (pos + 1u - tail0) : pos + 1u, S = max(min(nk / MK, W6SC), 1u);";

/// `(constants, masked-token early return)` shared by the Wave 6L-2 QSA kernels of `cfg` at budget `topk`; split
/// cap `W6SC` from [`super::wave3::w6h_qsa_split_cap`] (`cap = 0`: default); the q rows sit at the fixed
/// `QOFF` of the `W6H_QSA_MAX_SPLITS`-sized scratch.
fn w6h_ctx(cfg: &crate::model_cfg::ModelCfg, topk: usize, cap: usize) -> (String, String) {
    assert_eq!(
        cfg.qsa_hd, 256,
        "Wave 6H QSA decode requires head_dim == 256"
    );
    let g = super::attn_pf_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh);
    let (mm, mk) = (crate::eng::MMAX, super::wave3::W3_MIN_KEYS_PER_SPLIT);
    let cap = super::wave3::w6h_qsa_split_cap(cap);
    let qoff = super::wave3::w6h_qsa_q_offset(
        cfg.qsa_qh,
        cfg.qsa_hd,
        mm,
        super::wave3::W6H_QSA_MAX_SPLITS,
    );
    let live =
        format!("if (t >= bt.w && t >= (ctl[3] == 0u ? {mm}u : min(ctl[3], {mm}u))) return;");
    let consts = format!(
        "constexpr uint G = {g}, W3TK = {topk}, W6SC = {cap}u, MK = {mk}u, QOFF = {qoff}u;\n  (void)G; (void)W3TK; (void)W6SC; (void)MK; (void)QOFF;"
    );
    (consts, live)
}

/// A `k_attn_step_qsa_gsk_w6h`-compatible kernel of shape `v` named `name` (no `_kb` copy; microbench variants).
pub fn wave3_w6h_gsk_variant(
    cfg: &crate::model_cfg::ModelCfg,
    topk: usize,
    name: &str,
    v: W6hGsk,
) -> String {
    let (consts, live) = w6h_ctx(cfg, topk, v.cap);
    w6h_gsk_msl(
        name,
        &consts,
        &live,
        super::attn_pf_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh),
        v,
    )
}

/// q operand of `k_attn_step_qsa_gsk_w6h`: FP32 registers, `half4` registers, or FP32 TGSM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W6hQ {
    QReg,
    QHalf,
    QTgsm,
}

/// Shape of `k_attn_step_qsa_gsk_w6h`: `nsg` simdgroups / TG split as `hs` head groups (`G / hs` heads each) x
/// `nsg / hs` key lanes, `burst` keys per key-lane step, q operand `q`, split cap `cap` (`0` = default). The
/// key partition depends only on these constants and `S(cap, nk)`, so every shape keeps 0-ULP across `M`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W6hGsk {
    pub nsg: usize,
    pub hs: usize,
    pub burst: usize,
    pub q: W6hQ,
    pub cap: usize,
}

impl W6hGsk {
    /// Shape gate of [`w6h_gsk_msl`] for GQA group `g`: `g`, `nsg` in `{4, 6, 8}`, `burst` in `{1, 2, 4}`, `hs >= 1`
    /// dividing both `nsg` and `g`, `cap <= W6H_QSA_MAX_SPLITS` (e.g. 125B `G = 6` rejects `hs = 4`).
    pub fn validate(&self, g: usize) -> Result<(), String> {
        let max = super::wave3::W6H_QSA_MAX_SPLITS;
        let ok = matches!(g, 4 | 6 | 8)
            && matches!(self.nsg, 4 | 6 | 8)
            && matches!(self.burst, 1 | 2 | 4)
            && self.hs >= 1
            && self.nsg % self.hs == 0
            && g % self.hs == 0
            && self.cap <= max;
        if ok {
            Ok(())
        } else {
            Err(format!(
                "w6h gsk shape {self:?} invalid for G = {g} (nsg, G in {{4, 6, 8}}, burst in {{1, 2, 4}}, hs | nsg, hs | G, cap <= {max})"
            ))
        }
    }
}

/// Production shape for GQA group `g` (`g` in `{4, 6, 8}`): `g` simdgroups as `g / 2` head pairs x 2 key lanes,
/// one key per step, FP32 register q, default cap. M4 Max sweep vs the baseline `k_attn_step_qsa_gsk` (pos 4096,
/// `M = 1 / 3 / 6`): 35B 22.6 / 41.8 / 71.4 us vs 36.3 / 107.0 / 183.2; 125B 23.6 / 54.3 / 101.3 vs 36.2 / 95.8 /
/// 168.4 (more q heads per simdgroup or `half4` q / 4-key bursts raised register pressure and ran slower, or failed
/// the `1e-4` parity bound).
pub fn w6h_gsk_shape(g: usize) -> W6hGsk {
    assert!(matches!(g, 4 | 6 | 8), "w6h gsk: unsupported GQA group {g}");
    W6hGsk {
        nsg: g,
        hs: g / 2,
        burst: 1,
        q: W6hQ::QReg,
        cap: 0,
    }
}

/// Emits one `k_attn_step_qsa_gsk_w6h`-shaped kernel named `name` for GQA group `g` (see [`wave3_w6h_src`]).
pub fn w6h_gsk_msl(name: &str, consts: &str, live: &str, g: usize, v: W6hGsk) -> String {
    use std::fmt::Write as _;
    v.validate(g).unwrap_or_else(|e| panic!("{name}: {e}"));
    let (nsg, hs, bu) = (v.nsg, v.hs, v.burst);
    let tok = W6H_TOK;
    let (qdecl, qld, qg) = match v.q {
        W6hQ::QReg => ("float4 q0[HG], q1[HG];", "q0[g] = qp[g * (HD / 4) + 2 * lane]; q1[g] = qp[g * (HD / 4) + 2 * lane + 1];", "const float4 qa = q0[g], qb = q1[g];"),
        W6hQ::QHalf => ("half4 q0[HG], q1[HG];", "q0[g] = half4(qp[g * (HD / 4) + 2 * lane]); q1[g] = half4(qp[g * (HD / 4) + 2 * lane + 1]);", "const float4 qa = float4(q0[g]), qb = float4(q1[g]);"),
        W6hQ::QTgsm => ("", "", "const float4 qa = qs[(hq * HG + g) * (HD / 4) + 2 * lane], qb = qs[(hq * HG + g) * (HD / 4) + 2 * lane + 1];"),
    };
    let qt = if v.q == W6hQ::QTgsm {
        "threadgroup float4 qs[G * (HD / 4)];\n  for (uint j = i; j < G * (HD / 4); j += NSG * 32u) qs[j] = qa0[j];\n  threadgroup_barrier(mem_flags::mem_threadgroup);"
    } else {
        ""
    };
    let zsum = match bu {
        1 => "p[0]",
        2 => "(p[0] + p[1])",
        _ => "((p[0] + p[1]) + (p[2] + p[3]))",
    };
    let mut s = String::new();
    write!(
        s,
        r#"
kernel void {name}(device const float* proj [[buffer(0)]], device const KVT* kc [[buffer(3)]], device const KVT* vc [[buffer(4)]],
    device const uint* ctl [[buffer(6)]], constant uint4& bt [[buffer(7)]], device const uint* sel0 [[buffer(8)]], device float* part [[buffer(9)]],
    uint3 tg3 [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  {consts}
  constexpr uint NSG = {nsg}u, HS = {hs}u, KS = NSG / HS, HG = G / HS, BU = {bu}u;
  const uint t = tg3.x, h0 = tg3.y * G, sp = tg3.z;
  {live}
  {tok}
  if (sp >= S) return;
  (void)proj;
  const uint kh = h0 / (NQ / NKV), ks = sg % KS, hq = sg / KS;
  device const uint* sel = sel0 + t * W3TK;
  device const float4* qa0 = (device const float4*)(part + QOFF + (t * NQ + h0) * HD);
  device const float4* qp = qa0 + hq * HG * (HD / 4);
  (void)qp;
  {qt}
  {qdecl} float4 o0[HG], o1[HG]; float m[HG], z[HG];
  #pragma unroll
  for (uint g = 0; g < HG; g++) {{
    {qld}
    m[g] = -INFINITY; z[g] = 0.0f; o0[g] = float4(0.0f); o1[g] = float4(0.0f);
  }}
  const uint nb = (nk + BU - 1u) / BU;
  for (uint b = KS * sp + ks; b < nb; b += KS * S) {{
    uint u[BU];
    #pragma unroll
    for (uint j = 0; j < BU; j++) {{
      const uint ii = (BU * b + j < nk) ? BU * b + j : BU * b;
      u[j] = !qsp ? ii : (ii < 4u * W3TK ? 4u * sel[ii >> 2] + (ii & 3u) : tail0 + (ii - 4u * W3TK));
    }}
    float4 k0[BU], k1[BU], v0[BU], v1[BU];
    #pragma unroll
    for (uint j = 0; j < BU; j++) kv_ld8(kc, kh * TMAX + u[j], lane, k0[j], k1[j]);
    #pragma unroll
    for (uint j = 0; j < BU; j++) kv_ld8(vc, kh * TMAX + u[j], lane, v0[j], v1[j]);
    #pragma unroll
    for (uint g = 0; g < HG; g++) {{
      {qg}
      float sc[BU], p[BU];
      float mn = m[g];
      #pragma unroll
      for (uint j = 0; j < BU; j++) {{
        sc[j] = simd_sum(dot(qa, k0[j]) + dot(qb, k1[j]));
        if (BU * b + j >= nk) sc[j] = -INFINITY;
        mn = max(mn, sc[j]);
      }}
      const float c = exp2(m[g] - mn);
      #pragma unroll
      for (uint j = 0; j < BU; j++) p[j] = exp2(sc[j] - mn);
      z[g] = z[g] * c + {zsum};
      float4 a0 = o0[g] * c, a1 = o1[g] * c;
      #pragma unroll
      for (uint j = 0; j < BU; j++) {{ a0 = fma(float4(p[j]), v0[j], a0); a1 = fma(float4(p[j]), v1[j], a1); }}
      o0[g] = a0; o1[g] = a1; m[g] = mn;
    }}
  }}
  threadgroup float fm[NSG], fz[NSG], fo[NSG * HD];
  #pragma unroll
  for (uint g = 0; g < HG; g++) {{
    if (lane == 0) {{ fm[sg] = m[g]; fz[sg] = z[g]; }}
    ((threadgroup float4*)fo)[sg * (HD / 4) + 2 * lane] = o0[g]; ((threadgroup float4*)fo)[sg * (HD / 4) + 2 * lane + 1] = o1[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint x = i; x < HS * HD; x += NSG * 32u) {{
      const uint q2 = x / HD, e = x % HD, s0 = q2 * KS;
      float MX = fm[s0];
      for (uint k = 1; k < KS; k++) MX = max(MX, fm[s0 + k]);
      float Z = 0.0f, O = 0.0f;
      for (uint k = 0; k < KS; k++) {{ if (fz[s0 + k] > 0.0f) {{ const float w = exp2(fm[s0 + k] - MX); Z += fz[s0 + k] * w; O += fo[(s0 + k) * HD + e] * w; }} }}
      device float* pp = part + ((t * NQ + h0 + q2 * HG + g) * W6SC + sp) * (HD + 2);
      pp[2 + e] = O;
      if (e == 0) {{ pp[0] = MX; pp[1] = Z; }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
}}
"#
    )
    .unwrap();
    s
}
