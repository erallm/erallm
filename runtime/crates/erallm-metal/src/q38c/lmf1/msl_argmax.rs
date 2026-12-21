//! Metal Wave 6B (`ERALLM_METAL_WAVE6_LM_ARGMAX`, default `Auto` on eligible STQ-K6 `lm_head`): fused STQ-K6 `lm_head` GEMV + per-TG argmax.
//!
//! Replaces the greedy `M = 1..=6` tail of [`super::StqLmHead::encode_mg`] (`k_stq_h128_pre` + `k_stq_k6_mma_m{1,3,6}`
//! writing `M * V` FP32 logits + the single-TG `k_stq_argmax_m` scan) with two dispatches:
//! 1. `k_stq_k6_lm_argmax_m{M}` (grid `V / 128` x 512 threads): the tuned `k_stq_k6_gemv` body (fused `H128(x * suh)`,
//!    K6 trellis decode, `nks = 4` K-split, quad + fixed-order smem reduction, output H128 + `svh`) for ALL `M` tokens per
//!    weight read, whose epilogue reduces the 128 logits of its block to one `(max, idx)` pair per token instead of
//!    storing them. Every token runs the identical K chain at every `M`, so token `t` of `M = m` is bitwise the `M = 1`
//!    run on token `t` alone.
//! 2. `k_stq_lm_argmax_reduce` (grid `M` x 256 threads): reduces the `V / 128` pairs per token to `out[out_off[t]]`.
//!
//! Argmax semantics are exactly `k_stq_argmax_m`: maximum over finite logits (`-inf` ignored), ties to the lowest vocab
//! index (`+0.0 == -0.0`), and the sentinel `0xFFFFFFFF` when any logit is NaN / `+inf` or no logit is finite.
//! The kernels live in their own library ([`lmh_argmax_msl_for`]); the baseline `stq.metal` and FRT1 sources are untouched.
use crate::model_cfg::ModelCfg;
use std::fmt::Write;

/// Tri-state toggle (strict: unset / `""` = `Auto`, `"0"` = `Off`, `"1"` = `On`; anything else rejected at model open).
pub const ENV_WAVE6_LM_ARGMAX: &str = "ERALLM_METAL_WAVE6_LM_ARGMAX";
/// Largest token count of the fused path (`k_stq_k6_lm_argmax_m{1..=6}`).
pub const LM_ARGMAX_M_MAX: usize = 6;
/// `(nsg, tps)` of the fused GEMV: identical to `K6_GEMV_CFGS` / `WAVE4_K6_GEMV_CFGS` (`nks = 4` for every `M`).
pub const LM_ARGMAX_NSG: usize = 16;
pub const LM_ARGMAX_TPS: usize = 2;
/// Threads per TG of `k_stq_k6_lm_argmax_m*` and of `k_stq_lm_argmax_reduce`.
pub const LM_ARGMAX_THREADS: u64 = (LM_ARGMAX_NSG * 32) as u64;
pub const LM_ARGMAX_REDUCE_THREADS: u64 = 256;
pub const LM_ARGMAX_REDUCE: &str = "k_stq_lm_argmax_reduce";
/// Partial `idx` word when the block has no finite logit (all `-inf`).
pub const PART_NO_FINITE: u32 = 0xFFFF_FFFF;
/// Partial `idx` word when the block holds a NaN or `+inf` logit (poisons the token, as `k_stq_argmax_m`).
pub const PART_BAD: u32 = 0xFFFF_FFFE;
/// Bytes per partial: `(uint as_type<uint>(max), uint idx)`.
pub const PART_BYTES: usize = 8;

/// Line of the `k6_gemv_msl` epilogue at which the fused kernel swaps the logits store for the argmax epilogue.
const SPLICE: &str = "  threadgroup float* red = smem;\n";

/// Parse [`ENV_WAVE6_LM_ARGMAX`] through `get` (strict, see `parse_tri_flag`).
pub fn lm_argmax_from_env(
    get: &dyn Fn(&str) -> Result<String, std::env::VarError>,
) -> Result<crate::backend::spec_runtime::Tri, String> {
    crate::backend::spec_runtime::parse_tri_flag(ENV_WAVE6_LM_ARGMAX, get(ENV_WAVE6_LM_ARGMAX))
}

/// Resolve the outcome of building Wave 6B fused `lm_head` argmax under `Tri`:
/// `Off` skips `build`, `On` propagates `Err`, and `Auto` falls back to `Ok(None)`.
pub(crate) fn resolve_lm_argmax_build<T, F>(
    mode: crate::backend::spec_runtime::Tri,
    build: F,
) -> Result<Option<T>, String>
where
    F: FnOnce() -> Result<T, String>,
{
    match mode {
        crate::backend::spec_runtime::Tri::Off => Ok(None),
        crate::backend::spec_runtime::Tri::On => build().map(Some),
        crate::backend::spec_runtime::Tri::Auto => match build() {
            Ok(v) => Ok(Some(v)),
            Err(e) => {
                eprintln!("{ENV_WAVE6_LM_ARGMAX} auto fallback: {e}");
                Ok(None)
            }
        },
    }
}

/// Shape contract of the fused path: K6 (`rate_n == 96`), `D % 128 == 0`, `V % 128 == 0`, `V > 0`, `V < 0xFFFF_FFFE`,
/// and total K6 trellis word count `(D / 16) * (V / 16) * 48` fits in 32-bit `uint` word addressing.
pub fn validate_lm_argmax_shape(d: usize, v: usize, rate_n: usize) -> Result<(), String> {
    if rate_n != 96
        || d == 0
        || d % 128 != 0
        || v == 0
        || v % 128 != 0
        || v as u64 >= PART_BAD as u64
    {
        return Err(format!(
            "{ENV_WAVE6_LM_ARGMAX}=1 needs a K6 lm_head with D % 128 == 0 and V % 128 == 0 (got D={d}, V={v}, rate_n={rate_n})"
        ));
    }
    let words = ((d as u128) / 16)
        .checked_mul((v as u128) / 16)
        .and_then(|t| t.checked_mul(48));
    if words.is_none_or(|w| w > u32::MAX as u128) {
        return Err(format!(
            "{ENV_WAVE6_LM_ARGMAX}=1 K6 trellis word count exceeds u32 address space (D={d}, V={v})"
        ));
    }
    Ok(())
}

/// Returns `Some(x_stride_elems)` iff `xo` has uniform 4-byte-aligned non-negative stride and the highest accessed
/// `uint` element offset `(xo[last] - xo[0]) / 4 + D - 1` fits in `u32` (preventing MSL `tc * x_stride + base` wrap).
pub fn lm_argmax_uniform_x_stride(xo: &[u64], d: usize) -> Option<u32> {
    let m = xo.len();
    if m == 0 || d == 0 || xo.iter().any(|&o| o % 4 != 0) {
        return None;
    }
    if m == 1 {
        return u32::try_from(d).ok();
    }
    let stride_bytes = xo[1].checked_sub(xo[0])?;
    if !xo
        .windows(2)
        .all(|w| w[1].checked_sub(w[0]) == Some(stride_bytes))
    {
        return None;
    }
    let span_elems = xo[m - 1].checked_sub(xo[0])? / 4;
    let max_elem = span_elems.checked_add((d as u64).checked_sub(1)?)?;
    if max_elem > u32::MAX as u64 {
        return None;
    }
    u32::try_from(stride_bytes / 4).ok()
}

/// Returns `Some((min_byte_off, rel_elem_offs))` iff all output byte offsets are 4-byte aligned, pairwise distinct
/// (so concurrent TG writes cannot race), and fit in `u32` relative element offsets; `None` forces ordered writes.
pub fn lm_argmax_batch_out_offs(oo: &[u64]) -> Option<(u64, [u32; 8])> {
    if oo.is_empty() || oo.len() > 8 || oo.iter().any(|&o| o % 4 != 0) {
        return None;
    }
    for (i, &a) in oo.iter().enumerate() {
        if oo[i + 1..].contains(&a) {
            return None;
        }
    }
    let ob = *oo.iter().min()?;
    let mut offs = [0u32; 8];
    for (t, &o) in oo.iter().enumerate() {
        offs[t] = u32::try_from((o - ob) / 4).ok()?;
    }
    Some((ob, offs))
}

/// Kernel name of the fused GEMV + per-TG argmax for `m` tokens (`1..=6`).
pub fn lm_argmax_kernel_name(m: usize) -> String {
    assert!(
        (1..=LM_ARGMAX_M_MAX).contains(&m),
        "lm argmax supports M = 1..=6, got {m}"
    );
    format!("k_stq_k6_lm_argmax_m{m}")
}

/// Every Wave 6B entry point bound from [`lmh_argmax_msl_for`].
pub fn lm_argmax_kernel_names() -> Vec<String> {
    (1..=LM_ARGMAX_M_MAX)
        .map(lm_argmax_kernel_name)
        .chain(std::iter::once(LM_ARGMAX_REDUCE.to_string()))
        .collect()
}

/// Partial scratch bytes for vocab `v`: `LM_ARGMAX_M_MAX * (v / 128)` pairs.
pub fn lm_argmax_partial_bytes(v: usize) -> usize {
    LM_ARGMAX_M_MAX * (v / 128) * PART_BYTES
}

/// `k_stq_k6_lm_argmax_m{m_cap}`: the production `k6_gemv_msl(m_cap, 16, 2)` text up to its epilogue store (shared
/// decode / K-split / reduction, single source of truth), followed by the argmax epilogue.
/// dims = (IT, OT, m_live, part_stride); opts = (part_base, flags: bit0 = fused H128 + svh, x_stride, x_ksliced = 0).
/// Partial of token `t`, block `tg` at pair index `t * part_stride + part_base + tg`.
pub fn k6_lm_argmax_msl(m_cap: usize) -> String {
    let name = lm_argmax_kernel_name(m_cap);
    let gemv = crate::stq_kern::k6_gemv_msl(&name, m_cap, LM_ARGMAX_NSG, LM_ARGMAX_TPS);
    assert_eq!(
        gemv.matches(SPLICE).count(),
        1,
        "k6_gemv_msl epilogue marker moved"
    );
    let prefix = &gemv[..gemv.find(SPLICE).unwrap()];
    let mut s = String::with_capacity(prefix.len() + 4096);
    writeln!(
        s,
        "// Metal Wave 6B: fused K6 lm_head GEMV + per-TG finite-only argmax (M_CAP={m_cap}); zero logits stores."
    )
    .unwrap();
    s.push_str(prefix);
    emit_argmax_epilogue(
        &mut s,
        m_cap,
        LM_ARGMAX_NSG / (8 / LM_ARGMAX_TPS),
        LM_ARGMAX_TPS,
    );
    s.push_str("}\n\n");
    s
}

/// Same smem reduction / `* 4096` / output H128 / `svh` scale as `k6_gemv_msl`; the 128 logits of each token then go
/// through `lm_argmax_tg_store` (simdgroup 0) instead of `y[...]`.
fn emit_argmax_epilogue(s: &mut String, m_cap: usize, nks: usize, tps: usize) {
    s.push_str(SPLICE);
    writeln!(s, "  device uint* part = (device uint*)y;").unwrap();
    writeln!(
        s,
        "  const uint rb = ks * 128u + tb * {}u + (lane >> 2u);",
        tps * 16
    )
    .unwrap();
    for t in 0..m_cap {
        writeln!(s, "  if ({t}u < m_live) {{").unwrap();
        for j in 0..tps {
            writeln!(
                s,
                "    if ((lane & 3u) == {}u) {{ red[rb + {}u] = lo{t}_{j}; red[rb + {}u] = hi{t}_{j}; }}",
                j & 3,
                j * 16,
                j * 16 + 8
            )
            .unwrap();
        }
        writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        writeln!(s, "    if (sg == 0u) {{").unwrap();
        writeln!(s, "      float4 v = float4(red[lane], red[lane + 32u], red[lane + 64u], red[lane + 96u]);").unwrap();
        if nks > 1 {
            writeln!(s, "      for (uint k = 1u; k < {nks}u; k++) {{").unwrap();
            writeln!(s, "        const uint r = k * 128u + lane;").unwrap();
            writeln!(
                s,
                "        v += float4(red[r], red[r + 32u], red[r + 64u], red[r + 96u]);"
            )
            .unwrap();
            writeln!(s, "      }}").unwrap();
        }
        writeln!(s, "      v *= 4096.0f;").unwrap();
        writeln!(s, "      if ((flags & 1u) != 0u) {{").unwrap();
        writeln!(
            s,
            "        const float4 h = stq_h128_simd(v, ushort(lane));"
        )
        .unwrap();
        writeln!(s, "        v = float4(h.x * float(svh[col0 + lane]), h.y * float(svh[col0 + lane + 32u]),").unwrap();
        writeln!(s, "                   h.z * float(svh[col0 + lane + 64u]), h.w * float(svh[col0 + lane + 96u]));").unwrap();
        writeln!(s, "      }}").unwrap();
        writeln!(
            s,
            "      lm_argmax_tg_store(v, col0 + lane, lane, part, {t}u * y_stride + y_col_off + tg);"
        )
        .unwrap();
        writeln!(s, "    }}").unwrap();
        if t + 1 < m_cap {
            writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        }
        writeln!(s, "  }}").unwrap();
    }
}

/// Shared helper + final reduce kernel (emitted once, before the fused kernels).
const ARGMAX_COMMON_SRC: &str = r#"// Metal Wave 6B: finite-only lowest-index argmax of one 128-column block held by one simdgroup as float4 per lane
// (component c = column col + 32 * c). part[2p] = as_type<uint>(max), part[2p + 1] = column, or 0xFFFFFFFEu when a NaN /
// +inf is present (k_stq_argmax_m poison), or 0xFFFFFFFFu when no logit is finite. Lane-local scan in ascending column
// order with strict '>' keeps the lowest column of each lane; simd_min over the lanes equal to simd_max keeps the lowest.
static inline void lm_argmax_tg_store(float4 v, uint col, uint lane, device uint* part, uint p) {
  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  bool bad = false;
  for (uint c = 0u; c < 4u; c++) {
    const float q = v[c];
    if (isnan(q) || isinf(q)) {
      if (isnan(q) || q > 0.0f) bad = true;
    } else if (bi == 0xFFFFFFFFu || q > bv) {
      bv = q;
      bi = col + 32u * c;
    }
  }
  const bool s_bad = simd_any(bad);
  const bool s_ok = !s_bad && simd_any(bi != 0xFFFFFFFFu);
  const float sm = s_ok ? simd_max(bv) : -INFINITY;
  const uint si = s_ok ? simd_min((bi != 0xFFFFFFFFu && bv == sm) ? bi : 0xFFFFFFFFu) : 0xFFFFFFFFu;
  if (lane == 0u) {
    part[2u * p] = as_type<uint>(sm);
    part[2u * p + 1u] = s_bad ? 0xFFFFFFFEu : si;
  }
}

// Metal Wave 6B final reduce: out[out_off[t]] = argmax over the NB block partials part[t * NB .. (t + 1) * NB) with the
// k_stq_argmax_m contract (any poisoned block or no finite value -> 0xFFFFFFFFu; ties -> lowest column).
// cfg = (NB, m_live, V, 0); out_off = per-token element offsets. Grid: (m_live, 1, 1) x 256 threads.
kernel void k_stq_lm_argmax_reduce(device const uint* part [[buffer(0)]], device uint* out [[buffer(1)]],
    constant uint4& cfg [[buffer(2)]], constant uint* out_off [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint NB = cfg.x, M = cfg.y, V = cfg.z;
  if (t >= M) return;
  threadgroup float bv[8];
  threadgroup uint bi[8];
  threadgroup uint bbad[8];
  device const uint* p = part + 2u * t * NB;
  float m = -INFINITY;
  uint mi = 0xFFFFFFFFu;
  bool bad = false;
  for (uint b = tid; b < NB; b += 256u) {
    const uint i = p[2u * b + 1u];
    if (i == 0xFFFFFFFEu) {
      bad = true;
    } else if (i != 0xFFFFFFFFu) {
      const float v = as_type<float>(p[2u * b]);
      if (mi == 0xFFFFFFFFu || v > m) {
        m = v;
        mi = i;
      }
    }
  }
  const bool sg_bad = simd_any(bad);
  const bool sg_ok = !sg_bad && simd_any(mi != 0xFFFFFFFFu);
  const float sm = sg_ok ? simd_max(m) : -INFINITY;
  const uint si = sg_ok ? simd_min((mi != 0xFFFFFFFFu && m == sm) ? mi : 0xFFFFFFFFu) : 0xFFFFFFFFu;
  if (lane == 0u) { bv[sg] = sm; bi[sg] = si; bbad[sg] = sg_bad ? 1u : 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const bool act = lane < 8u;
    const bool g_bad = simd_any(act && bbad[min(lane, 7u)] != 0u);
    const float vm = act ? bv[min(lane, 7u)] : -INFINITY;
    const uint vi = act ? bi[min(lane, 7u)] : 0xFFFFFFFFu;
    const bool g_ok = !g_bad && simd_any(vi != 0xFFFFFFFFu);
    const float fm = g_ok ? simd_max(vm) : -INFINITY;
    const uint fi = g_ok ? simd_min((vi != 0xFFFFFFFFu && vm == fm) ? vi : 0xFFFFFFFFu) : 0xFFFFFFFFu;
    if (lane == 0u) out[out_off[t]] = (g_ok && fi < V) ? fi : 0xFFFFFFFFu;
  }
}

"#;

/// Standalone Wave 6B library: the complete baseline `stq_msl_for(cfg)` source (every shared header helper stays
/// referenced, `-Wall -Wextra -Werror` clean, as Wave 4) followed by `k_stq_lm_argmax_reduce` and
/// `k_stq_k6_lm_argmax_m{1..=6}`; only those seven entry points are bound. Built only when the toggle is on.
pub fn lmh_argmax_msl_for(cfg: &ModelCfg) -> String {
    let mut s = crate::stq_kern::stq_msl_for(cfg);
    s.push_str(
        "// Metal Wave 6B: fused STQ-K6 lm_head GEMV + argmax (EVORUN_METAL_WAVE6_LM_ARGMAX=1).\n",
    );
    s.push_str(ARGMAX_COMMON_SRC);
    for m in 1..=LM_ARGMAX_M_MAX {
        s.push_str(&k6_lm_argmax_msl(m));
    }
    s
}
