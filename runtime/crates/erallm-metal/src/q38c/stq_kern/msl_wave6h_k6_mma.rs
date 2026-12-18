//! Wave 6L-2 opt-in (`ERALLM_METAL_WAVE6_DECODE_MMA=1`) unified `simdgroup_half8x8 -> float` MMA8 dense K6 decode
//! kernels (`M = 1..6`):
//! - Each `16x16` K6 tile decodes straight into four `simdgroup_half8x8` A fragments (`stq_w6e_tile<96>` window,
//!   zero TGSM transpose) and multiplies ONE `8x8` B fragment pair holding all `M <= 6` tokens (columns `M..7`
//!   duplicate a live token), so `D[r, t]` depends only on column `t`: `M = 1 == M = 2..6` is 0-ULP bit-exact
//!   (identical instruction stream, identical K order, identical fixed-order K-split reduction).
//! - FP16 inputs are `half(H128(x * suh) / 2^esh)` and unscaled codebook halves (`* 4096` after the FP32
//!   accumulate) under the finite-range FP16 MMA contract (`mem_2f32b23a`, `|x|, |suh| <= 32768`): a per-token,
//!   per-chunk power-of-two scale keeps every staged value below `32768` (H128 can grow a block by `sqrt(128)`)
//!   and is restored exactly in the FP32 accumulators; `esh = 0` for in-range inputs.
//! - `k_stq_k6_{qkvz,qkvix,shgu_sk}_w6h_mma_m{1..6}` keep the scalar `k_stq_k6_*_w6h_m*` signatures;
//!   `k_stq_k6_sk_w6h_m{1..6}` is the masked-aware Split-K `gdn.out` / `attn.o` stage 1 of
//!   `k_stq_k6_red_hc_write_w6h`.
//! - Measured (M4 Max, 35B, in-process A/B vs the scalar kernels): faster for `M >= 4`, slower for `M = 1..3`
//!   (4 MMAs per tile = 64 FMA/lane vs 8 at `M = 1`), hence opt-in.
use super::*;

/// MMA8 K6 decode launch shape: `nsg` SGs = `8 / tps` tile groups x `nks` K-splits, `tps` 16-col tiles per SG,
/// `chunk` H128 blocks of `xp` staged per pass (`0` = the whole K range in one pass), `unroll` K steps per loop
/// iteration (all tile words loaded before the first decode; the per-SG K order is unchanged).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K6MmaCfg {
    pub nsg: usize,
    pub tps: usize,
    pub chunk: usize,
    pub unroll: usize,
}

impl K6MmaCfg {
    pub fn threads(&self) -> u64 {
        (self.nsg * 32) as u64
    }
    pub fn ntp(&self) -> usize {
        8 / self.tps
    }
    pub fn nks(&self) -> usize {
        self.nsg / self.ntp()
    }
    /// Launch-shape gate of [`emit_k6_mma`]: `tps in {1, 2}`, `8 <= nsg <= 32` with `nsg % (8 / tps) == 0` and
    /// `8 % nks == 0`, `unroll >= 1`, and a non-zero `chunk` for the Split-K kinds.
    pub fn validate(&self, kind: K6Kind) -> std::result::Result<(), String> {
        let ok = matches!(self.tps, 1 | 2)
            && (8..=32).contains(&self.nsg)
            && self.nsg % self.ntp() == 0
            && 8 % self.nks() == 0
            && self.unroll >= 1
            && (self.chunk != 0 || matches!(kind, K6Kind::Qkvz | K6Kind::Qkvix));
        if ok {
            Ok(())
        } else {
            Err(format!(
                "unsupported MMA8 K6 launch shape {self:?} for {kind:?}"
            ))
        }
    }
}

/// Fused dense K6 kind (selects the kernel signature, K range and epilogue).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum K6Kind {
    Qkvz,
    Qkvix,
    ShguSk,
    Sk,
}

/// Production MMA8 config of `kind` (identical across `M = 1..6`, so every token's K order is M-invariant).
pub fn k6_mma_cfg(kind: K6Kind, _m: usize) -> K6MmaCfg {
    match kind {
        K6Kind::Qkvz | K6Kind::Qkvix => K6MmaCfg {
            nsg: 8,
            tps: 2,
            chunk: 0,
            unroll: 2,
        },
        K6Kind::ShguSk | K6Kind::Sk => K6MmaCfg {
            nsg: 8,
            tps: 2,
            chunk: 8,
            unroll: 2,
        },
    }
}

/// Threads per TG of the MMA8 kernel of `kind` (`k_stq_k6_*_w6h_mma_m{m}` / `k_stq_k6_sk_w6h_m{m}`).
pub fn k6_mma_threads(kind: K6Kind, m: usize) -> u64 {
    k6_mma_cfg(kind, m).threads()
}

/// MMA8 kernel name of `kind` for `m` tokens.
pub fn k6_mma_name(kind: K6Kind, m: usize) -> String {
    match kind {
        K6Kind::Qkvz => format!("k_stq_k6_qkvz_w6h_mma_m{m}"),
        K6Kind::Qkvix => format!("k_stq_k6_qkvix_w6h_mma_m{m}"),
        K6Kind::ShguSk => format!("k_stq_k6_shgu_sk_w6h_mma_m{m}"),
        K6Kind::Sk => format!("k_stq_k6_sk_w6h_m{m}"),
    }
}

pub(super) fn emit(s: &mut String, probit_on: bool) {
    for m in 1..=6usize {
        for kind in [K6Kind::Qkvz, K6Kind::Qkvix, K6Kind::ShguSk, K6Kind::Sk] {
            emit_k6_mma_probit(
                s,
                &k6_mma_name(kind, m),
                kind,
                m,
                k6_mma_cfg(kind, m),
                probit_on,
            );
        }
    }
}

/// Emit one MMA8 K6 decode kernel `name` of `kind` for `m` tokens with launch shape `c`.
pub(crate) fn emit_k6_mma(s: &mut String, name: &str, kind: K6Kind, m: usize, c: K6MmaCfg) {
    emit_k6_mma_probit(s, name, kind, m, c, false);
}

fn emit_k6_mma_probit(
    s: &mut String,
    name: &str,
    kind: K6Kind,
    m: usize,
    c: K6MmaCfg,
    probit_on: bool,
) {
    assert!((1..=6).contains(&m), "MMA8 K6: M = {m} out of 1..=6");
    c.validate(kind).unwrap_or_else(|e| panic!("{name}: {e}"));
    match kind {
        K6Kind::Qkvz => emit_prologue_fused(s, name, m, c, 2, false, true),
        K6Kind::Qkvix => emit_prologue_fused(s, name, m, c, 4, true, false),
        K6Kind::ShguSk => emit_prologue_shgu(s, name, m, c, probit_on),
        K6Kind::Sk => emit_prologue_sk(s, name, m),
    }
    if kind != K6Kind::ShguSk {
        smem_decl(s, m, c, &chb_expr(c), "1u");
    }
    emit_mma_body(s, kind, m, c);
    s.push_str("}\n\n");
}

#[allow(clippy::too_many_arguments)]
fn emit_prologue_fused(
    s: &mut String,
    name: &str,
    m: usize,
    c: K6MmaCfg,
    max_mats: usize,
    has_ix: bool,
    has_ab: bool,
) {
    let nsg = c.nsg;
    writeln!(s, "kernel void {name}(").unwrap();
    let mut bi = 0usize;
    for j in 0..max_mats {
        writeln!(
            s,
            "    device const uint* w{j} [[buffer({b0})]], device const half* u{j} [[buffer({b1})]], device const half* v{j} [[buffer({b2})]],",
            b0 = bi,
            b1 = bi + 1,
            b2 = bi + 2,
        )
        .unwrap();
        bi += 3;
    }
    let mut arg = |s: &mut String, decl: &str| {
        writeln!(s, "    {decl} [[buffer({bi})]],").unwrap();
        bi += 1;
    };
    arg(s, "device const float* x");
    arg(s, "device float* y");
    if has_ix {
        arg(s, "device float* ix");
    }
    arg(s, "device const uint* ctl");
    if has_ab {
        arg(s, "device const uchar* ab_q");
        arg(s, "device const uint* ab_sb");
    }
    arg(s, "constant uint4* desc");
    writeln!(
        s,
        r#"    constant uint4& cfg [[buffer({bi})]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint m_live = w6h_live({m}u, cfg.x, ctl);
  const uint n_mats = cfg.y;
  if (m_live == 0u) return;"#
    )
    .unwrap();
    if has_ab {
        writeln!(
            s,
            r#"  const uint ab_n = cfg.z;
  const uint ab_tgs = (ab_n + {nsg}u - 1u) / {nsg}u;
  if (tg < ab_tgs) {{
    const uint ab_col_off = cfg.w;
    const uint r = tg * {nsg}u + sg;
    if (r >= ab_n) return;
    const uint ng = STQ_D >> 7u;
    const device uint* qr = (const device uint*)(ab_q + ulong(r) * ulong(STQ_D));
    const device uint* sbr = ab_sb + ulong(r) * ulong(ng);
    float acc[{m}] = {{}};
    for (uint g = 0u; g < ng; ++g) {{
      const uint wv = qr[g * 32u + lane];
      const uint sbv = sbr[g];
      const float sc = as_type<float>(sbv << 16u);
      const float bi_f = as_type<float>(sbv & 0xFFFF0000u);
      const float4 qv = float4(as_type<uchar4>(wv));
      #pragma clang loop unroll(full)
      for (uint t = 0u; t < {m}u; ++t) {{
        const uint tc = min(t, m_live - 1u);
        const float4 xv = ((const device float4*)(x + ulong(tc) * STQ_D + g * 128u))[lane];
        acc[t] = fma(sc, dot(qv, xv), fma(bi_f, (xv.x + xv.y) + (xv.z + xv.w), acc[t]));
      }}
    }}
    const ulong ab_stride = ulong(desc[0].z);
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < {m}u; ++t) {{
      const float v = simd_sum(acc[t]);
      if (lane == 0u && t < m_live) y[ulong(t) * ab_stride + ulong(ab_col_off) + r] = v;
    }}
    return;
  }}
  uint blk = tg - ab_tgs, mat = 0u;"#
        )
        .unwrap();
    } else {
        writeln!(s, "  uint blk = tg, mat = 0u;").unwrap();
    }
    s.push_str(
        r#"  while (mat < n_mats && blk >= desc[mat].x) { blk -= desc[mat].x; ++mat; }
  if (mat >= n_mats) return;
  const uint4 d = desc[mat];
  const uint OT = d.x * 8u;
  const uint col0 = blk * 128u;
"#,
    );
    if max_mats == 2 {
        s.push_str(
            r#"  const device uint* w = (mat == 0u) ? w0 : w1;
  const device half* suh = (mat == 0u) ? u0 : u1;
  const device half* svh = (mat == 0u) ? v0 : v1;
"#,
        );
    } else {
        s.push_str(
            r#"  const device uint* w = (mat == 0u) ? w0 : (mat == 1u) ? w1 : (mat == 2u) ? w2 : w3;
  const device half* suh = (mat == 0u) ? u0 : (mat == 1u) ? u1 : (mat == 2u) ? u2 : u3;
  const device half* svh = (mat == 0u) ? v0 : (mat == 1u) ? v1 : (mat == 2u) ? v2 : v3;
"#,
        );
    }
    let dst = if has_ix {
        "((d.y >> 16u) != 0u ? ix : y)"
    } else {
        "y"
    };
    writeln!(
        s,
        "  device float* dst_base = {dst};\n  const uint b_start = 0u, b_end = STQ_D_H128;"
    )
    .unwrap();
}

fn emit_prologue_shgu(s: &mut String, name: &str, m: usize, c: K6MmaCfg, probit_on: bool) {
    let pstats_arg = if probit_on {
        "\n    device atomic_uint* pstats [[buffer(12)]],"
    } else {
        ""
    };
    let pstats_pass = if probit_on { "pstats, " } else { "" };
    writeln!(
        s,
        r#"kernel void {name}(
    device const uint* w0 [[buffer(0)]], device const half* u0 [[buffer(1)]],
    device const uint* w1 [[buffer(2)]], device const half* u1 [[buffer(3)]],
    device const float* x [[buffer(4)]], device float* part [[buffer(5)]],
    device const uint* ctl [[buffer(6)]],
    device const float* rs [[buffer(7)]],
    device uint* eid [[buffer(8)]],
    device float* ew [[buffer(9)]],
    constant uint4& cfg [[buffer(10)]],
    constant uint4& cfg_rtr [[buffer(11)]],{pstats_arg}
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);"#
    )
    .unwrap();
    smem_decl(
        s,
        m,
        c,
        &chb_expr(c),
        "(2u * (STQ_NUM_EXPERTS / 32u) + 16u * STQ_TOPK)",
    );
    writeln!(
        s,
        r#"  const uint topk_tgs = (cfg.w != 0u) ? {m}u : 0u;
  if (tg < topk_tgs) {{
    w6h_rtr_topk_body(rs, eid, ew, ctl, cfg_rtr, {pstats_pass}smem, tg, sg * 32u + lane_u, sg, lane_u);
    return;
  }}
  const uint S = cfg.x, nblk = cfg.z;
  const uint m_live = w6h_live({m}u, cfg.y, ctl);
  const uint sh_tg = tg - topk_tgs;
  const uint n2 = 2u * nblk;
  if (m_live == 0u || S == 0u || nblk == 0u || sh_tg >= n2 * S) return;
  const uint s_id = sh_tg / n2, col_tg = sh_tg % n2;
  const uint pass = (col_tg < nblk) ? 0u : 1u;
  const uint blk = (pass == 0u) ? col_tg : (col_tg - nblk);
  const uint OT = nblk * 8u;
  const uint col0 = blk * 128u;
  const device uint* w = (pass == 0u) ? w0 : w1;
  const device half* suh = (pass == 0u) ? u0 : u1;
  const uint b_start = (STQ_D_H128 * s_id) / S;
  const uint b_end = (STQ_D_H128 * (s_id + 1u)) / S;"#
    )
    .unwrap();
}

fn emit_prologue_sk(s: &mut String, name: &str, m: usize) {
    writeln!(
        s,
        r#"// dims = (IT, OT, M_width, S); opts = (masked, 0, x_stride, x_ksliced). Partials part[(s_id * M_width + t) * N + col].
kernel void {name}(
    device const uint* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const half* suh [[buffer(2)]],
    device float* part [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant uint4& opts [[buffer(5)]],
    device const uint* ctl [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_u [[thread_index_in_simdgroup]]) {{
  const ushort lane = ushort(lane_u);
  const uint IT = dims.x, OT = dims.y, S = dims.w;
  const uint m_w = min(dims.z, {m}u);
  const uint m_live = min(w6h_live({m}u, opts.x, ctl), m_w);
  const uint blk = tgp.x, s_id = tgp.y;
  if (m_live == 0u || IT == 0u || S == 0u || blk >= (OT >> 3u) || s_id >= S) return;
  const uint NB = IT >> 3u;
  const uint b_start = (NB * s_id) / S;
  const uint b_end = (NB * (s_id + 1u)) / S;
  const uint x_stride = opts.z, x_ks = opts.w;"#
    )
    .unwrap();
}

/// `xp` chunk length in H128 blocks (`0` = the whole `STQ_D` range of the fused kinds).
fn chb_expr(c: K6MmaCfg) -> String {
    if c.chunk == 0 {
        "STQ_D_H128".to_string()
    } else {
        format!("{}u", c.chunk)
    }
}

/// TGSM plan: `xp[M][XS]` halves (`XS = CHB * 128 + 8`, bank-conflict-free B fragment rows) aliased with the
/// fixed-order K-split reduction `red[NKS][M][RS]` floats (`RS = 132`).
fn smem_decl(s: &mut String, m: usize, c: K6MmaCfg, chb: &str, min_f32: &str) {
    writeln!(
        s,
        r#"  constexpr uint CHB = {chb}, XS = CHB * 128u + 8u, RS = 132u;
  constexpr uint SM_XP = ({m}u * XS + 1u) / 2u, SM_RED = {nks}u * {m}u * RS;
  constexpr uint SM_A = (SM_XP > SM_RED) ? SM_XP : SM_RED;
  constexpr uint SM_LEN = (SM_A > {min_f32}) ? SM_A : {min_f32};
  threadgroup float smem[SM_LEN];"#,
        nks = c.nks()
    )
    .unwrap();
}

/// One `xp` staging pass over the `bn` H128 blocks of the chunk at `b0`: `xp[t][k] = half(H128(x * suh) * isc_t)`.
/// The plain pass (`scaled == false`) also tracks the per-token lane max `amx[t] = max |H128(x * suh)|`; the
/// rescaled pass multiplies by the exact power of two `isc_t = 2^-esh[t]` (zero mantissa rounding before `half`).
fn emit_stage(s: &mut String, m: usize, nsg: usize, xrow: &str, scaled: bool) {
    let (isc, track) = if scaled {
        (" * as_type<float>((127u - esh[t]) << 23u)", "")
    } else {
        (
            "",
            "\n        const float4 ra = abs(r);\n        amx[t] = max(amx[t], max(max(ra.x, ra.y), max(ra.z, ra.w)));",
        )
    };
    writeln!(
        s,
        r#"    for (uint bi = sg; bi < bn; bi += {nsg}u) {{
      const uint base = (b0 + bi) * 128u;
      const float4 sv = float4(float(suh[base + lane]), float(suh[base + lane + 32u]), float(suh[base + lane + 64u]), float(suh[base + lane + 96u]));
      #pragma clang loop unroll(full)
      for (uint t = 0u; t < {m}u; t++) {{
        const uint tc = min(t, m_live - 1u);
        const ulong xr = {xrow};
        const float4 xv = float4(x[xr + lane], x[xr + lane + 32u], x[xr + lane + 64u], x[xr + lane + 96u]);
        const float4 r = stq_h128_simd(xv * sv, lane){isc};{track}
        const uint ob = t * XS + bi * 128u + uint(lane);
        xp[ob] = half(r.x); xp[ob + 32u] = half(r.y); xp[ob + 64u] = half(r.z); xp[ob + 96u] = half(r.w);
      }}
    }}"#
    )
    .unwrap();
}

/// Shared MMA8 body: chunked `xp = half(H128(x * suh))` staging, the MMA K loop, the padded TGSM K-split
/// reduction, and the kind-specific store of token `t = sg` (`sg < m_live`).
///
/// Finite-range FP16 guard (`|x|, |suh| <= 32768` in contract): `H128` can grow a block by `sqrt(128)`, so each
/// chunk tracks the exact per-token `max |H128(x * suh)|` (fixed-order TGSM max over SGs). If any token reaches
/// `2^15` (a TG-uniform branch), the chunk is restaged as `half(r * 2^-esh[t])` with the power of two
/// `2^esh[t] = 2^max(0, ilogb(max) - 14)`, so every staged value stays below `32768`. The FP32 accumulator
/// columns are kept in units of their token's current chunk scale (rescaled by exact power-of-two ratios before
/// each chunk's MMAs) and restored by `* 2^esh` before the K-split reduction. In-range inputs keep `esh = 0`
/// (bit-identical to the unguarded kernel); each column's scale depends on its own token only (0-ULP across `M`).
fn emit_mma_body(s: &mut String, kind: K6Kind, m: usize, c: K6MmaCfg) {
    let (nsg, tps, ntp, nks) = (c.nsg, c.tps, c.ntp(), c.nks());
    let xrow = match kind {
        K6Kind::Sk => {
            "(x_ks == 0u) ? (ulong(tc) * ulong(x_stride) + base) : ((ulong(base >> 10u) * m_w + tc) * 1024ul + (base & 1023u))"
        }
        _ => "ulong(tc) * STQ_D + base",
    };
    writeln!(
        s,
        r#"  const uint tp = sg % {ntp}u, ks = sg / {ntp}u;
  threadgroup half* xp = (threadgroup half*)smem;
  threadgroup float xmx[{nsg}u * {m}u];
  const ushort qid = lane >> 2;
  const ushort fm = (qid & 4) + ((lane >> 1) & 3);
  const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
  const uint g = uint(fm) * 4u + uint(fn >> 1);
  const uint xr0 = min(uint(fn), {mm1}u) * XS + uint(fm);
  const uint xr1 = min(uint(fn) + 1u, {mm1}u) * XS + uint(fm);
  const uint kw_last = (48u * (g + 1u) - 1u) >> 5u;
  const uint kw_prev = (kw_last == 0u) ? 47u : (kw_last - 1u);
  const uint kw_third = (kw_prev == 0u) ? 47u : (kw_prev - 1u);
  const uint kw_sa = ((g & 1u) != 0u) ? 0u : 16u, kw_sb = 16u - kw_sa;
  const uint kca = min(uint(fn), {mm1}u), kcb = min(uint(fn) + 1u, {mm1}u);
  float sca = 1.0f, scb = 1.0f;"#,
        mm1 = m - 1
    )
    .unwrap();
    for j in 0..tps {
        writeln!(
            s,
            "  simdgroup_float8x8 al{j} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), ah{j} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"  for (uint b0 = b_start; b0 < b_end; b0 += CHB) {{
    const uint bn = min(CHB, b_end - b0);
    float amx[{m}];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < {m}u; t++) amx[t] = 0.0f;"#
    )
    .unwrap();
    emit_stage(s, m, nsg, xrow, false);
    writeln!(
        s,
        r#"    #pragma clang loop unroll(full)
    for (uint t = 0u; t < {m}u; t++) {{ const float v = simd_max(amx[t]); if (lane == 0u) xmx[t * {nsg}u + sg] = v; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint esh[{m}];
    bool big = false;
    float nsa = 1.0f, nsb = 1.0f;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < {m}u; t++) {{
      float mx = xmx[t * {nsg}u];
      #pragma clang loop unroll(full)
      for (uint k = 1u; k < {nsg}u; k++) mx = max(mx, xmx[t * {nsg}u + k]);
      const uint eb = as_type<uint>(mx) >> 23u;
      esh[t] = (eb >= 142u && eb < 255u) ? (eb - 141u) : 0u;
      big = big || (esh[t] != 0u);
      const float sct = as_type<float>((esh[t] + 127u) << 23u);
      if (t == kca) nsa = sct;
      if (t == kcb) nsb = sct;
    }}
    if (big) {{"#
    )
    .unwrap();
    emit_stage(s, m, nsg, xrow, true);
    writeln!(
        s,
        r#"      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    const float rfa = sca / nsa, rfb = scb / nsb;
    sca = nsa; scb = nsb;"#
    )
    .unwrap();
    for j in 0..tps {
        writeln!(
            s,
            "    al{j}.thread_elements()[0] *= rfa; al{j}.thread_elements()[1] *= rfb; ah{j}.thread_elements()[0] *= rfa; ah{j}.thread_elements()[1] *= rfb;"
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"    const uint kt0 = b0 * 8u, kt1 = (b0 + bn) * 8u;
    const device uint* wp = w + (ulong(kt0 + ks) * OT + blk * 8u + tp * {tps}u) * 48ul;
    const ulong wstep = ulong({nks}u) * OT * 48ul;
    uint tk = kt0 + ks;"#
    )
    .unwrap();
    let u = c.unroll;
    emit_k_loop(s, tps, nks, u, &format!("tk + {}u < kt1", (u - 1) * nks));
    if u > 1 {
        emit_k_loop(s, tps, nks, 1, "tk < kt1");
    }
    writeln!(
        s,
        r#"    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  threadgroup float* red = smem;"#
    )
    .unwrap();
    for j in 0..tps {
        writeln!(
            s,
            r#"  al{j}.thread_elements()[0] *= sca; al{j}.thread_elements()[1] *= scb; ah{j}.thread_elements()[0] *= sca; ah{j}.thread_elements()[1] *= scb;
  {{
    const uint c = (tp * {tps}u + {j}u) * 16u + uint(fm);
    if (uint(fn) < {m}u) {{ const uint r = (ks * {m}u + uint(fn)) * RS + c; red[r] = al{j}.thread_elements()[0]; red[r + 8u] = ah{j}.thread_elements()[0]; }}
    if (uint(fn) + 1u < {m}u) {{ const uint r = (ks * {m}u + uint(fn) + 1u) * RS + c; red[r] = al{j}.thread_elements()[1]; red[r + 8u] = ah{j}.thread_elements()[1]; }}
  }}"#
        )
        .unwrap();
    }
    writeln!(
        s,
        r#"  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= m_live) return;
  const uint t = sg;
  float4 v = float4(red[t * RS + lane], red[t * RS + lane + 32u], red[t * RS + lane + 64u], red[t * RS + lane + 96u]);
  #pragma clang loop unroll(full)
  for (uint k2 = 1u; k2 < {nks}u; k2++) {{
    const uint r = (k2 * {m}u + t) * RS + lane;
    v += float4(red[r], red[r + 32u], red[r + 64u], red[r + 96u]);
  }}"#
    )
    .unwrap();
    match kind {
        K6Kind::Qkvz | K6Kind::Qkvix => s.push_str(
            r#"  const float4 h = stq_h128_simd(v * 4096.0f, lane);
  const ulong ob = ulong(t) * ulong(d.z) + ulong(d.w) + ulong(col0) + ulong(lane);
  dst_base[ob] = h.x * float(svh[col0 + lane]);
  dst_base[ob + 32ul] = h.y * float(svh[col0 + lane + 32u]);
  dst_base[ob + 64ul] = h.z * float(svh[col0 + lane + 64u]);
  dst_base[ob + 96ul] = h.w * float(svh[col0 + lane + 96u]);
"#,
        ),
        K6Kind::ShguSk => writeln!(
            s,
            r#"  const ulong ob = ulong((pass * {m}u + t) * S + s_id) * STQ_SH_I + ulong(col0) + ulong(lane);
  part[ob] = v.x; part[ob + 32ul] = v.y; part[ob + 64ul] = v.z; part[ob + 96ul] = v.w;"#
        )
        .unwrap(),
        K6Kind::Sk => s.push_str(
            r#"  const ulong pb = ulong(s_id * m_w + t) * ulong(OT * 16u) + ulong(blk * 128u + uint(lane));
  part[pb] = v.x; part[pb + 32ul] = v.y; part[pb + 64ul] = v.z; part[pb + 96ul] = v.w;
"#,
        ),
    }
}

/// One K loop over `u` unrolled steps of `tps` tiles: every tile's three window words load first, then per step the B
/// fragment pair, the `stq_lane_read_k6_bl` window (hoisted `kw_*`, bit-identical), `stq_w6e_tile<96>` decode and
/// four MMAs in the fixed `(al, a00 bl), (al, a01 bh), (ah, a10 bl), (ah, a11 bh)` order.
fn emit_k_loop(s: &mut String, tps: usize, nks: usize, u: usize, cond: &str) {
    writeln!(s, "    for (; {cond}; tk += {}u) {{", u * nks).unwrap();
    for i in 0..u {
        for j in 0..tps {
            writeln!(
                s,
                "      const device uint* wq{i}{j} = wp + {i}ul * wstep + {o}ul;\n      const uint wa{i}{j} = wq{i}{j}[kw_last], wb{i}{j} = wq{i}{j}[kw_prev], wc{i}{j} = wq{i}{j}[kw_third];",
                o = j * 48
            )
            .unwrap();
        }
    }
    for i in 0..u {
        writeln!(
            s,
            r#"      {{
        const uint kx = (tk - kt0 + {o}u) * 16u;
        simdgroup_half8x8 bl, bh;
        bl.thread_elements()[0] = xp[xr0 + kx]; bl.thread_elements()[1] = xp[xr1 + kx];
        bh.thread_elements()[0] = xp[xr0 + kx + 8u]; bh.thread_elements()[1] = xp[xr1 + kx + 8u];"#,
            o = i * nks
        )
        .unwrap();
        for j in 0..tps {
            writeln!(
                s,
                r#"        {{
          const uint x = (wa{i}{j} >> kw_sa) | ((wb{i}{j} << 16u) << kw_sb), y = (wb{i}{j} >> kw_sa) | ((wc{i}{j} << 16u) << kw_sb);
          const uint hi = (x >> 16u) | (y << 16u);
          simdgroup_half8x8 a00, a01, a10, a11;"#
            )
            .unwrap();
            for (q, f) in ["a00", "a01", "a10", "a11"].iter().enumerate() {
                writeln!(
                    s,
                    "          {{ const half2 p = stq_unscaled_n<96u>(uint2(stq_w6e_pick<stq_lane_sh(96u, {a}u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(96u, {b}u)>(x, y, hi))); {f}.thread_elements()[0] = p.x; {f}.thread_elements()[1] = p.y; }}",
                    a = 2 * q,
                    b = 2 * q + 1
                )
                .unwrap();
            }
            writeln!(
                s,
                r#"          simdgroup_multiply_accumulate(al{j}, a00, bl, al{j});
          simdgroup_multiply_accumulate(al{j}, a01, bh, al{j});
          simdgroup_multiply_accumulate(ah{j}, a10, bl, ah{j});
          simdgroup_multiply_accumulate(ah{j}, a11, bh, ah{j});
        }}"#
            )
            .unwrap();
        }
        s.push_str("      }\n");
    }
    writeln!(s, "      wp += {u}ul * wstep;\n    }}").unwrap();
}
