//! QSA (the model's sparse full attention beyond 2048 keys) for q38c decode, following pfc (prefill/pfc/src/engine.rs:757-810,
//! ops_attn.rs:16-184) line by line:
//!  - indexer projection index_qk_proj [640, 2560] (8-bit g64 in this checkpoint, MLX layout): rows 0..512 = 4 query heads x 128, rows 512..640 = key
//!  - query head h: RMSNorm(128, q_layernorm) + RoPE of dims 0..64 (half-split pairs, the attention inverse frequencies) at the
//!    token's position (+ decode_rope_delta, pfc_v35vis: indexer = T axis = seq index + delta)
//!  - pooled block key IK[b] (R = 4 tokens): mean of the block's raw key rows (summed in order, / 4), RMSNorm(128, k_layernorm),
//!    RoPE at the block's first position 4b (+ delta)
//!  - score S[b] = sum_h relu(q_h . IK[b]) / sqrt(128) over the complete blocks b < cnt = (p + 1) / 4
//!  - p is sparse iff cnt > 512: top-512 blocks by an exact fp32 radix select (ties: lowest block index first), allowed keys =
//!    the selected blocks' 4 keys each U the tail [4 cnt, p]; otherwise every key <= p (the dense path, unchanged)
//! Q38_QSA=0: the old dense attention at every position (no indexer work).

/// Q38_QSA (default on): the indexer + sparse attention beyond 2048 keys
pub fn qsa_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("Q38_QSA").map(|v| v != "0").unwrap_or(true))
}
/// Env var of the QSA budget (see [`topk`]).
pub const ENV_QSA_TOPK: &str = "Q38_QSA_TOPK";
static TOPK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
/// Parse a `std::env::var`-shaped `Q38_QSA_TOPK` value without panicking: unset = 512, else a `usize` whose
/// Wave 3 union bitonic sort length `next_pow2(4 * topk)` fits in `u32` (R1-M1 + R2-M1).
pub fn parse_topk(v: Result<String, std::env::VarError>) -> Result<usize, String> {
    match v {
        Err(std::env::VarError::NotPresent) => Ok(512),
        Err(std::env::VarError::NotUnicode(_)) => Err(format!("{ENV_QSA_TOPK} is not valid UTF-8")),
        Ok(s) => {
            let k: usize = s
                .parse()
                .map_err(|e| format!("{ENV_QSA_TOPK}={s:?} is not a block count: {e}"))?;
            if wave3::checked_union_sort_len(k).is_none() {
                return Err(format!(
                    "{ENV_QSA_TOPK}={k} exceeds maximum representable union sort length"
                ));
            }
            Ok(k)
        }
    }
}
/// Testable core of [`cached_or_parse_topk`]: reads `cell` if set, else validates `v` without initializing `cell` (R4-m1).
pub(crate) fn cached_or_parse_topk_in(
    cell: &std::sync::OnceLock<usize>,
    v: Result<String, std::env::VarError>,
) -> Result<usize, String> {
    if let Some(&k) = cell.get() {
        return Ok(k);
    }
    parse_topk(v)
}
/// Return the already-cached `TOPK`, or validate `v` without initializing the process-wide `TOPK` cache (R3-M1).
/// Used before fallible overlay/config guards so a rejected open or `--dump-msl` never poisons a later default open.
pub fn cached_or_parse_topk(v: Result<String, std::env::VarError>) -> Result<usize, String> {
    cached_or_parse_topk_in(&TOPK, v)
}
/// Testable core of [`init_topk`]: latches `k` into `cell` on first call and returns the latched value.
pub(crate) fn init_topk_in(cell: &std::sync::OnceLock<usize>, k: usize) -> usize {
    *cell.get_or_init(|| k)
}
/// Latch a snapshot-validated `Q38_QSA_TOPK` budget into `TOPK` after locked guards pass and before
/// shader compilation so `topk()` never rereads live `std::env::var("Q38_QSA_TOPK")`.
pub(crate) fn init_topk(k: usize) -> usize {
    init_topk_in(&TOPK, k)
}
/// [`topk`] without panicking: the cached budget, else the parsed env value (cached only on success, so a malformed
/// value leaves the cache empty and a later corrected open still succeeds).
pub fn try_topk() -> Result<usize, String> {
    if let Some(&k) = TOPK.get() {
        return Ok(k);
    }
    let k = parse_topk(std::env::var(ENV_QSA_TOPK))?;
    Ok(*TOPK.get_or_init(|| k))
}
/// selected blocks (the model: indexer_budget 2048 / 4 = 512). Q38_QSA_TOPK=n: test-only smaller budget (sparse from position
/// 4 n + 3) so short prompts exercise every QSA path (batch == single stream); not the model's attention. Panics on a
/// malformed value: preflight validates `Q38_QSA_TOPK` via [`parse_topk`] (and audit via [`cached_or_parse_topk`])
/// before taking locks, and `try_topk` / `topk` initialize `TOPK` only after locked guards pass (R5-m1).
pub fn topk() -> usize {
    try_topk().unwrap_or_else(|e| panic!("{e}"))
}
/// position p attends sparsely (needs the score + select dispatches)
pub fn sparse(p: usize) -> bool {
    (p + 1) / 4 > topk()
}

/// MSL (needs attn_msl's prelude: bfa, INVF, ROT, AEPS); tmax sizes the select kernel's threadgroup arrays
pub fn qsa_msl(tmax: usize) -> String {
    qsa_msl_rope(tmax, &crate::stq::RopeConfig::default_qwen4())
}

pub fn qsa_msl_rope(tmax: usize, rope: &crate::stq::RopeConfig) -> String {
    qsa_msl_rope_cfg(tmax, rope, 2560, 4, 1, 128, 4)
}

pub fn qsa_msl_rope_cfg(
    tmax: usize,
    rope: &crate::stq::RopeConfig,
    d: usize,
    idx_nh: usize,
    idx_kvh: usize,
    idx_hd: usize,
    idx_cr: usize,
) -> String {
    qsa_msl_rope_cfg_topk(tmax, rope, d, idx_nh, idx_kvh, idx_hd, idx_cr, topk())
}

/// Parameterized QSA MSL with an explicit `tk` budget (independent of ambient `Q38_QSA_TOPK`).
#[allow(clippy::too_many_arguments)]
pub fn qsa_msl_rope_cfg_topk(
    tmax: usize,
    rope: &crate::stq::RopeConfig,
    d: usize,
    idx_nh: usize,
    idx_kvh: usize,
    idx_hd: usize,
    idx_cr: usize,
    tk: usize,
) -> String {
    assert!(
        d % 64 == 0,
        "qsa_msl_rope_cfg: d={d} must be divisible by 64"
    );
    let nw = (tmax / idx_cr).div_ceil(32);
    let scw = tmax / idx_cr;
    let d_w = d / 4;
    let d_g64 = d / 64;
    let ix_out = (idx_nh + idx_kvh) * idx_hd;
    let ix_cs = if rope.is_yarn() {
        "const uint j = i % (ROT / 2); const float a = pos * INVF[j], c = cos(a) * ROPE_MSCALE, s = sin(a) * ROPE_MSCALE;"
    } else {
        "const uint j = i % (ROT / 2); const float a = pos * INVF[j], c = cos(a), s = sin(a);"
    };
    let _ = (nw, idx_kvh);
    crate::model_cfg::norm_msl(format!(
        r#"
constant constexpr uint IXH = {idx_nh}, IXD = {idx_hd}, IXR = {idx_cr}, IX_IN_D = {d}u, IX_IN_W = {d_w}u, IX_IN_G64 = {d_g64}u, IX_OUT = {ix_out}u, IXTOPK = {tk}, IXSCW = {scw};
// y[t][IX_OUT] = index_qk_proj x[t] (MLX aff8 g64: w u32 [IX_OUT][IX_IN_W], s / b bf16 [IX_OUT][IX_IN_G64]); grid (IX_OUT/8, M) x 256:
// one row per simdgroup
kernel void k_ix_proj(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]], device const ushort* Z [[buffer(2)]],
    device const float* x0 [[buffer(3)]], device float* y0 [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint r = tg.x * 8u + sg;
  device const float* x = x0 + tg.y * IX_IN_D;
  device const uint* w = W + r * IX_IN_W;
  float acc = 0.0f;
  for (uint wi = lane; wi < IX_IN_W; wi += 32u) {{
    const uint q = w[wi];
    const float4 xa = ((device const float4*)x)[wi];
    const float4 qa = float4(float(q & 255u), float((q >> 8) & 255u), float((q >> 16) & 255u), float(q >> 24));
    const uint g = r * IX_IN_G64 + (wi >> 4);
    acc = fma(bfa(S[g]), dot(qa, xa), fma(bfa(Z[g]), (xa.x + xa.y) + (xa.z + xa.w), acc));
  }}
  acc = simd_sum(acc);
  if (lane == 0) y0[tg.y * IX_OUT + r] = acc;
}}
// RMSNorm(128, w) + half-split RoPE of dims 0..ROT of one 128-vector held one element per thread (128 threads = 4 simdgroups)
inline float ix_norm_rope(float v, threadgroup float* buf, threadgroup float* red, device const ushort* w, uint i, uint lane, uint sg, float pos) {{
  const float ss = simd_sum(v * v); if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float t = (red[0] + red[1]) + (red[2] + red[3]);
  const float n = v * rsqrt(t / float(IXD) + AEPS) * (bfa(w[i]) + NORM_OFF);
  buf[i] = n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float o = n;
  if (i < ROT) {{
    {ix_cs}
    o = (i < ROT / 2) ? n * c - buf[i + ROT / 2] * s : n * c + buf[i - ROT / 2] * s;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return o;
}}
// token at position ctl[0] + tt: query heads -> iq [4][128]; raw key -> ring slot p % 8; block complete (p % 4 == 3) -> pooled IK[p / 4]
// (8 slots: an MTP M = 3 step looks up to 2 positions ahead into the next block; with 4 slots a rejected lookahead token would
// overwrite a key of the block that the re-run of its last position then pools)
kernel void k_ix_post(device const float* ixo [[buffer(0)]], device const ushort* qn [[buffer(1)]], device const ushort* kn [[buffer(2)]],
    device float* iq [[buffer(3)]], device float* ring [[buffer(4)]], device float* ik [[buffer(5)]], device const uint* ctl [[buffer(6)]],
    constant uint& tt [[buffer(7)]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float buf[IXD], red[4];
  const uint pos = ctl[0] + tt;
  const int dl = as_type<int>(ctl[2]);
  for (uint h = 0; h < IXH; h++) iq[h * IXD + i] = ix_norm_rope(ixo[h * IXD + i], buf, red, qn, i, lane, sg, float(int(pos) + dl));
  const float kr = ixo[IXH * IXD + i];
  ring[(pos & 7u) * IXD + i] = kr;
  if ((pos & 3u) == 3u) {{
    float m = 0.0f;
    for (uint j = 0; j < 3; j++) m += ring[((pos - 3u + j) & 7u) * IXD + i];
    m += kr;
    m = m / float(IXR);
    const uint b = pos >> 2;
    ik[b * IXD + i] = ix_norm_rope(m, buf, red, kn, i, lane, sg, float(int(IXR * b) + dl));
  }}
}}
// S[b] = sum_h relu(iq_h . IK[b]) / sqrt(128), b < cnt; grid ceil(cnt / 8) x 256 (one block per simdgroup)
kernel void k_ix_score(device const float* iq [[buffer(0)]], device const float* ik [[buffer(1)]], device float* sc [[buffer(2)]],
    device const uint* ctl [[buffer(3)]], constant uint& tt [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint cnt = (ctl[0] + tt + 1u) / IXR;
  const uint b = tg * 8u + sg;
  if (b >= cnt) return;
  const float4 k = ((device const float4*)(ik + b * IXD))[lane];
  float tot = 0.0f;
  for (uint h = 0; h < IXH; h++) {{ const float4 q = ((device const float4*)(iq + h * IXD))[lane]; tot += max(simd_sum(dot(q, k)), 0.0f); }}
  if (lane == 0) sc[b] = tot * rsqrt(float(IXD));
}}
// Q38_IXSCM: the M tokens of one stream (M > 1, positions ctl[0] + t): IK[b] read once; token t's score row t (stride IXSCW)
// = k_ix_score's arithmetic for that token (blocks b < its cnt), bit for bit
kernel void k_ix_score_m(device const float* iq [[buffer(0)]], device const float* ik [[buffer(1)]], device float* sc [[buffer(2)]],
    device const uint* ctl [[buffer(3)]], constant uint& m [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint b = tg * 8u + sg;
  if (b >= (ctl[0] + m) / IXR) return;
  const float4 k = ((device const float4*)(ik + b * IXD))[lane];
  for (uint t = 0; t < m; t++) {{
    if (b >= (ctl[0] + t + 1u) / IXR) continue;
    float tot = 0.0f;
    for (uint h = 0; h < IXH; h++) {{ const float4 q = ((device const float4*)(iq + (t * IXH + h) * IXD))[lane]; tot += max(simd_sum(dot(q, k)), 0.0f); }}
    if (lane == 0) sc[t * IXSCW + b] = tot * rsqrt(float(IXD));
  }}
}}
inline uint ix_okey(float f) {{ const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }}
inline uint ix_xscan(uint v, threadgroup uint* t8, uint sg, uint lane) {{
  const uint x = simd_prefix_exclusive_sum(v);
  if (lane == 31u) t8[sg] = x + v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint off = 0u; for (uint k = 0u; k < sg; k++) off += t8[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return off + x;
}}
// Tiled 256-word selection/compaction over arbitrary NW (constant O(1) TG memory: 0 extra arrays for 1M+ context).
// Preserves exact ascending block indices and lowest-index-first tie breaking at `thr`.
inline void ix_select_tiled(device const float* s, device uint* sel, uint c, uint nw, uint thr, uint ties,
    threadgroup uint* t8, threadgroup uint* sh_tot, uint tid, uint sg, uint lane) {{
  uint ties_left = ties;
  uint out_base = 0u;
  for (uint w0 = 0u; w0 < nw && out_base < IXTOPK; w0 += 256u) {{
    const uint w = w0 + tid;
    uint bits = 0u, tbits = 0u;
    if (w < nw) {{
      const uint b0 = w * 32u;
      for (uint j = 0u; j < 32u; ++j) {{
        const uint b = b0 + j;
        if (b < c) {{
          const uint k = ix_okey(s[b]);
          if (k > thr) bits |= 1u << j;
          else if (k == thr) tbits |= 1u << j;
        }}
      }}
    }}
    const uint tc = popcount(tbits);
    const uint tpre = ix_xscan(tc, t8, sg, lane);
    if (tid == 255u) sh_tot[0] = tpre + tc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tile_ties = sh_tot[0];
    if (w < nw && tpre < ties_left && tbits != 0u) {{
      uint take = min(tc, ties_left - tpre);
      uint tb = tbits;
      while (take > 0u && tb != 0u) {{
        const uint j = ctz(tb);
        bits |= 1u << j;
        tb &= tb - 1u;
        --take;
      }}
    }}
    ties_left = (tile_ties >= ties_left) ? 0u : (ties_left - tile_ties);
    const uint pc = popcount(bits);
    const uint opre = ix_xscan(pc, t8, sg, lane);
    if (tid == 255u) sh_tot[0] = opre + pc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tile_sel = sh_tot[0];
    uint o = out_base + opre;
    while (bits != 0u) {{
      const uint j = ctz(bits);
      bits &= bits - 1u;
      if (o < IXTOPK) sel[o] = w * 32u + j;
      ++o;
    }}
    out_base += tile_sel;
  }}
}}
// pfc ix_topk for one row (cnt > 512 complete blocks): the 512 best blocks (ties at the threshold: lowest index first) -> sel[512]
// ascending; one threadgroup of 256. Static TG memory = 1,072 B for ALL TMAX up to 1M+.
kernel void k_ix_topk(device const float* s [[buffer(0)]], device uint* sel [[buffer(1)]], device const uint* ctl [[buffer(2)]],
    constant uint& tt [[buffer(3)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint c = (ctl[0] + tt + 1u) / IXR;
  const uint nw = (c + 31u) / 32u;
  threadgroup atomic_uint hist[256];
  threadgroup uint t8[8];
  threadgroup uint sh_prefix, sh_need, sh_mask, sh_tot[1];
  if (tid == 0u) {{ sh_prefix = 0u; sh_mask = 0u; sh_need = IXTOPK; }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int pass = 3; pass >= 0; --pass) {{
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prefix = sh_prefix, msk = sh_mask;
    for (uint b = tid; b < c; b += 256u) {{
      const uint k = ix_okey(s[b]);
      if ((k & msk) == prefix) atomic_fetch_add_explicit(&hist[(k >> (8 * pass)) & 255u], 1u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
      uint need = sh_need, acc = 0u; int dig = 255;
      for (; dig >= 0; --dig) {{
        const uint hcount = atomic_load_explicit(&hist[dig], memory_order_relaxed);
        if (acc + hcount >= need) break;
        acc += hcount;
      }}
      if (dig < 0) dig = 0;
      sh_need = (need > acc) ? (need - acc) : 0u;
      sh_prefix = prefix | (uint(dig) << (8 * pass));
      sh_mask = msk | (255u << (8 * pass));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  ix_select_tiled(s, sel, c, nw, sh_prefix, sh_need, t8, sh_tot, tid, sg, lane);
}}
// Q38_IXTOPK2: parallel select with identical sel[] (11/11/10-bit radix + tiled 256-word compaction).
// Static TG memory = 8,240 B (<= 16 KiB) for ALL TMAX up to 1M+.
kernel void k_ix_topk2(device const float* s [[buffer(0)]], device uint* sel [[buffer(1)]], device const uint* ctl [[buffer(2)]],
    constant uint& tt [[buffer(3)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint c = (ctl[0] + tt + 1u) / IXR;
  const uint nw = (c + 31u) / 32u;
  threadgroup atomic_uint hist[2048];
  threadgroup uint t8[8];
  threadgroup uint sh_prefix, sh_need, sh_mask, sh_tot[1];
  uint prefix = 0u, msk = 0u, need = IXTOPK;
  for (uint pass = 0u; pass < 3u; ++pass) {{
    const uint sh = pass == 0u ? 21u : (pass == 1u ? 10u : 0u);
    const uint nb = pass == 2u ? 1024u : 2048u;
    const uint bpt = nb / 256u;
    for (uint d = tid; d < nb; d += 256u) atomic_store_explicit(&hist[d], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < c; b += 256u) {{
      const uint k = ix_okey(s[b]);
      if ((k & msk) == prefix) atomic_fetch_add_explicit(&hist[(k >> sh) & (nb - 1u)], 1u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ls = 0u; for (uint j = 0u; j < bpt; ++j) ls += atomic_load_explicit(&hist[nb - 1u - (tid * bpt + j)], memory_order_relaxed);
    const uint pre = ix_xscan(ls, t8, sg, lane);
    if (pre < need && need <= pre + ls) {{
      uint acc = pre;
      for (uint j = 0u; j < bpt; ++j) {{
        const uint d = nb - 1u - (tid * bpt + j), h = atomic_load_explicit(&hist[d], memory_order_relaxed);
        if (acc + h >= need) {{ sh_need = need - acc; sh_prefix = prefix | (d << sh); sh_mask = msk | ((nb - 1u) << sh); break; }}
        acc += h;
      }}
    }} else if (tid == 255u && pre + ls < need) {{
      sh_need = 0u; sh_prefix = prefix; sh_mask = msk | ((nb - 1u) << sh);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = sh_prefix; msk = sh_mask; need = sh_need;
  }}
  ix_select_tiled(s, sel, c, nw, prefix, need, t8, sh_tot, tid, sg, lane);
}}
// M2 prefill grid-parallel k_ix_topk2 (grid (M, 1, 1) x 256 threads) for contexts > 32768 (128K/1M).
kernel void k_ix_topk2_g(device const float* s0 [[buffer(0)]], device uint* sel0 [[buffer(1)]], device const uint* ctl [[buffer(2)]],
    constant uint& tt0 [[buffer(3)]], constant uint& rs [[buffer(4)]], uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint tt = tt0 + gid;
  device const float* s = s0 + gid * rs;
  device uint* sel = sel0 + gid * IXTOPK;
  const uint c = (ctl[0] + tt + 1u) / IXR;
  const uint nw = (c + 31u) / 32u;
  threadgroup atomic_uint hist[2048];
  threadgroup uint t8[8];
  threadgroup uint sh_prefix, sh_need, sh_mask, sh_tot[1];
  uint prefix = 0u, msk = 0u, need = IXTOPK;
  for (uint pass = 0u; pass < 3u; ++pass) {{
    const uint sh = pass == 0u ? 21u : (pass == 1u ? 10u : 0u);
    const uint nb = pass == 2u ? 1024u : 2048u;
    const uint bpt = nb / 256u;
    for (uint d = tid; d < nb; d += 256u) atomic_store_explicit(&hist[d], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < c; b += 256u) {{
      const uint k = ix_okey(s[b]);
      if ((k & msk) == prefix) atomic_fetch_add_explicit(&hist[(k >> sh) & (nb - 1u)], 1u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ls = 0u; for (uint j = 0u; j < bpt; ++j) ls += atomic_load_explicit(&hist[nb - 1u - (tid * bpt + j)], memory_order_relaxed);
    const uint pre = ix_xscan(ls, t8, sg, lane);
    if (pre < need && need <= pre + ls) {{
      uint acc = pre;
      for (uint j = 0u; j < bpt; ++j) {{
        const uint d = nb - 1u - (tid * bpt + j), h = atomic_load_explicit(&hist[d], memory_order_relaxed);
        if (acc + h >= need) {{ sh_need = need - acc; sh_prefix = prefix | (d << sh); sh_mask = msk | ((nb - 1u) << sh); break; }}
        acc += h;
      }}
    }} else if (tid == 255u && pre + ls < need) {{
      sh_need = 0u; sh_prefix = prefix; sh_mask = msk | ((nb - 1u) << sh);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = sh_prefix; msk = sh_mask; need = sh_need;
  }}
  ix_select_tiled(s, sel, c, nw, prefix, need, t8, sh_tot, tid, sg, lane);
}}
// M2 prefill parallel indexer post-process (`k_ix_post_pf`): grid (mt + n_blocks, 1, 1) x 128 threads.
// Ring buffer is read-only here (updated separately by k_ix_ring_pf) -> zero cross-TG race, 0-ULP bit-exact.
// cfg = (mt, b_start, n_blocks, 0).
kernel void k_ix_post_pf(device const float* ixo [[buffer(0)]], device const ushort* qn [[buffer(1)]], device const ushort* kn [[buffer(2)]],
    device float* iq [[buffer(3)]], device const float* ring [[buffer(4)]], device float* ik [[buffer(5)]], device const uint* ctl [[buffer(6)]],
    constant uint4& cfg [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float buf[IXD], red[4];
  const uint mt = cfg.x, b_start = cfg.y, n_blocks = cfg.z;
  const uint pos0 = ctl[0];
  const int dl = as_type<int>(ctl[2]);
  if (tg < mt) {{
    const uint pos = pos0 + tg;
    device const float* src = ixo + tg * IX_OUT;
    device float* dst = iq + tg * (IXH * IXD);
    for (uint h = 0u; h < IXH; h++) dst[h * IXD + i] = ix_norm_rope(src[h * IXD + i], buf, red, qn, i, lane, sg, float(int(pos) + dl));
  }} else {{
    const uint b_idx = tg - mt;
    if (b_idx >= n_blocks) return;
    const uint b = b_start + b_idx;
    const uint p0_blk = b * IXR;
    float m = 0.0f;
    for (uint j = 0u; j < IXR; j++) {{
      const uint pj = p0_blk + j;
      m += (pj >= pos0) ? ixo[(pj - pos0) * IX_OUT + IXH * IXD + i] : ring[(pj & 7u) * IXD + i];
    }}
    m = m / float(IXR);
    ik[b * IXD + i] = ix_norm_rope(m, buf, red, kn, i, lane, sg, float(int(p0_blk) + dl));
  }}
}}
// M2 prefill indexer ring tail update (`k_ix_ring_pf`, 1 TG x 128 threads, race-free after k_ix_post_pf).
kernel void k_ix_ring_pf(device const float* ixo [[buffer(0)]], device float* ring [[buffer(1)]], device const uint* ctl [[buffer(2)]],
    constant uint& mt [[buffer(3)]], uint i [[thread_index_in_threadgroup]]) {{
  const uint pos0 = ctl[0];
  const uint n_copy = min(mt, 8u);
  const uint t0 = mt - n_copy;
  for (uint u = 0u; u < n_copy; u++) {{
    const uint t = t0 + u;
    ring[((pos0 + t) & 7u) * IXD + i] = ixo[t * IX_OUT + IXH * IXD + i];
  }}
}}
// M2 prefill 2D-grid batched indexer score (`k_ix_score_pf`): grid (ceil(cnt_max/8), ceil(sub_m/8), 1) x 256 threads.
// cfg = (tt0, sub_m, 0, 0). 0-ULP bit-exact to k_ix_score.
kernel void k_ix_score_pf(device const float* iq [[buffer(0)]], device const float* ik [[buffer(1)]], device float* sc [[buffer(2)]],
    device const uint* ctl [[buffer(3)]], constant uint4& cfg [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint tt0 = cfg.x, sub_m = cfg.y;
  const uint pos_base = ctl[0] + tt0;
  const uint b = tg.x * 8u + sg;
  const uint t0 = tg.y * 8u;
  if (t0 >= sub_m || b >= (pos_base + sub_m) / IXR) return;
  const uint tb = min(8u, sub_m - t0);
  const float4 k = ((device const float4*)(ik + b * IXD))[lane];
  for (uint dt = 0u; dt < tb; dt++) {{
    const uint t = t0 + dt;
    if (b >= (pos_base + t + 1u) / IXR) continue;
    float tot = 0.0f;
    for (uint h = 0u; h < IXH; h++) {{
      const float4 q = ((device const float4*)(iq + (t * IXH + h) * IXD))[lane];
      tot += max(simd_sum(dot(q, k)), 0.0f);
    }}
    if (lane == 0u) sc[t * IXSCW + b] = tot * rsqrt(float(IXD));
  }}
}}
"#
    ))
}

/// R72-2 Q38_IXTOPK3 (default on when Q38_TMAX <= 32768, i.e. cnt <= 8192; =0: k_ix_topk2; =1 asserts the TMAX bound): k_ix_topk3 = k_ix_topk2's result (identical sel[]) with
/// the scores read once into registers: one threadgroup of 1024, thread tid holds blocks 8 tid .. 8 tid + 7 (index order = thread
/// order), the same 12 / 12 / 8-bit radix passes on the register keys, ties (lowest index first) and compaction by 32-simdgroup
/// prefix scans (k_ix_topk2 re-reads the cnt scores from device memory in every pass with 256 threads). Grid (M, 1, 1): one
/// threadgroup per token (row gid of the fused k_ix_score_m scores), so a single-stream M-token step runs one select dispatch
pub fn topk3_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("Q38_IXTOPK3").as_deref() {
        Ok("1") => {
            assert!(
                crate::eng::tmax() <= 32768,
                "Q38_IXTOPK3=1: Q38_TMAX <= 32768"
            );
            true
        }
        Ok(_) => false,
        Err(_) => crate::eng::tmax() <= 32768, // R72 default: on whenever it applies (sel[] identical to k_ix_topk2)
    })
}
/// Q38_IXTOPK3G (default on with Q38_IXTOPK3; =0: one k_ix_topk3 dispatch per token): the grid (M, 1, 1) select
pub fn topk3g_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("Q38_IXTOPK3G")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}
pub fn topk3_msl() -> String {
    topk3_msl_for(crate::eng::tmax())
}

/// Emit `k_ix_topk3` MSL for an explicit `tmax` (independent of ambient `Q38_TMAX`).
pub fn topk3_msl_for(tmax: usize) -> String {
    if tmax > 32768 {
        return String::new();
    }
    r#"
inline uint ix_xscan32(uint v, threadgroup uint* t32, uint sg, uint lane) {
  const uint x = simd_prefix_exclusive_sum(v);
  if (lane == 31u) t32[sg] = x + v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) { const uint y = t32[lane]; t32[lane] = simd_prefix_exclusive_sum(y); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint off = t32[sg];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return off + x;
}
kernel void k_ix_topk3(device const float* s0 [[buffer(0)]], device uint* sel0 [[buffer(1)]], device const uint* ctl [[buffer(2)]],
    constant uint& tt0 [[buffer(3)]], constant uint& rs [[buffer(4)]], uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  // R72 grid (M, 1, 1): threadgroup gid = token tt0 + gid, score row gid (stride rs floats), sel row gid (stride IXTOPK)
  const uint tt = tt0 + gid;
  device const float* s = s0 + gid * rs;
  device uint* sel = sel0 + gid * IXTOPK;
  const uint c = (ctl[0] + tt + 1u) / IXR;
  threadgroup atomic_uint hist[4096];
  threadgroup uint t32[32];
  threadgroup uint sh_prefix, sh_need, sh_mask;
  const uint b0 = tid * 8u, nv = c > b0 ? min(c - b0, 8u) : 0u;
  uint key[8];
  #pragma unroll
  for (uint j = 0; j < 8u; ++j) key[j] = j < nv ? ix_okey(s[b0 + j]) : 0u;
  uint prefix = 0, msk = 0, need = IXTOPK;
  for (uint pass = 0; pass < 3u; ++pass) {
    const uint sh = pass == 0u ? 20u : (pass == 1u ? 8u : 0u), nb = pass == 2u ? 256u : 4096u, bpt = max(nb / 1024u, 1u);
    for (uint d = tid; d < nb; d += 1024u) atomic_store_explicit(&hist[d], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) { if (j < nv) { const uint k = key[j]; if ((k & msk) == prefix) atomic_fetch_add_explicit(&hist[(k >> sh) & (nb - 1u)], 1u, memory_order_relaxed); } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // thread tid owns the digits nb - 1 - (tid bpt + j), j < bpt (descending; pass 2: threads < 256 own one digit each)
    const uint own = tid * bpt < nb ? bpt : 0u;
    uint ls = 0; for (uint j = 0; j < own; ++j) ls += atomic_load_explicit(&hist[nb - 1u - (tid * bpt + j)], memory_order_relaxed);
    const uint pre = ix_xscan32(ls, t32, sg, lane);
    if (pre < need && need <= pre + ls) {
      uint acc = pre;
      for (uint j = 0; j < own; ++j) {
        const uint d = nb - 1u - (tid * bpt + j), h = atomic_load_explicit(&hist[d], memory_order_relaxed);
        if (acc + h >= need) { sh_need = need - acc; sh_prefix = prefix | (d << sh); sh_mask = msk | ((nb - 1u) << sh); break; }
        acc += h;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = sh_prefix; msk = sh_mask; need = sh_need;
  }
  const uint thr = prefix, ties = need;
  uint tc = 0;
  #pragma unroll
  for (uint j = 0; j < 8u; ++j) if (j < nv) tc += key[j] == thr ? 1u : 0u;
  const uint tpre = ix_xscan32(tc, t32, sg, lane);
  uint left = ties > tpre ? ties - tpre : 0u;
  uint bits = 0;
  #pragma unroll
  for (uint j = 0; j < 8u; ++j) { if (j < nv) { const uint k = key[j]; if (k > thr) bits |= 1u << j; else if (k == thr && left > 0u) { bits |= 1u << j; --left; } } }
  uint o = ix_xscan32(popcount(bits), t32, sg, lane);
  while (bits != 0u) { const uint j = ctz(bits); bits &= bits - 1u; if (o < IXTOPK) sel[o] = b0 + j; ++o; }
}
"#.to_string()
}

/// Q38_IXSCM (default on; =0: per-token k_ix_score): fused M-token indexer score for single-stream M > 1 steps
/// (k_ix_score_m, identical scores; M = 3 at 262K: 335 -> 128 us per layer)
pub fn scm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("Q38_IXSCM").map(|v| v != "0").unwrap_or(true))
}
/// Q38_IXTOPK2 (default on; =0: k_ix_topk): the parallel select kernel (k_ix_topk2, identical result, 2.2-3.3x faster)
pub fn topk2_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("Q38_IXTOPK2")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

mod attn;
mod prefill;
#[cfg(test)]
mod tests;
pub mod wave3;
pub mod wave3_msl;
pub mod wave6e;
pub mod wave6e_msl;
#[cfg(test)]
mod wave6e_tests;
#[cfg(test)]
mod wave6f_tests;
pub use attn::*;
pub use prefill::{attn_pf_qsa_g_for, attn_prefill_msl_for};
