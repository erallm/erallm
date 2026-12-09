//! ADR-0003 Rank 1 Metal Wave 2: opt-in prefill toggles, chunk planning, and scratch sizing (0-GPU testable).
//!
//! Every Wave 2 path stays opt-in until a quiet M4 Max ABBA qualifies it (ADR-0003 Gate 5):
//! - `ERALLM_METAL_PREFILL_M` (unset): prefill chunk rows `1..=PREFILL_M_MAX` (`4096`); overrides `--prefill-m`.
//! - `ERALLM_METAL_PREFILL_MOE_HALF` (`0`): pre-prepared FP16 MoE inputs + zero-barrier `half` MoE MMA.
//! - `ERALLM_METAL_PREFILL_UNPACK_K6` (`0`): unpack-once K6 FP16 dense GEMM for `M >= 256`.
//! - `ERALLM_METAL_TAIL_MERGE_MAX` (`0`): merge a final tail `<= N` (`N <= 512`) into the previous chunk.
//!
//! ADR-0003 Metal Wave 6A toggles ([`Wave6aCfg`], separate `wave6a.metal` library, both opt-in):
//! - `ERALLM_METAL_WAVE6_PF_MOE2048` (`0`): whole-chunk (`M <= 4096`) routed MoE prefill with a GPU device-memory
//!   counting-sort planner and `MTILE = 32` MMA; requires `ERALLM_METAL_PREFILL_MOE_HALF=1`.
//! - `ERALLM_METAL_WAVE6_DENSE_SMEM` (`0`): TG-smem staged unpack-once K6 GEMM; requires
//!   `ERALLM_METAL_PREFILL_UNPACK_K6=1`.

use crate::prefill::PREFILL_M_MAX;

pub const ENV_PREFILL_M: &str = "ERALLM_METAL_PREFILL_M";
pub const ENV_MOE_HALF: &str = "ERALLM_METAL_PREFILL_MOE_HALF";
pub const ENV_UNPACK_K6: &str = "ERALLM_METAL_PREFILL_UNPACK_K6";
pub const ENV_TAIL_MERGE_MAX: &str = "ERALLM_METAL_TAIL_MERGE_MAX";
pub const ENV_W6_PF_MOE2048: &str = "ERALLM_METAL_WAVE6_PF_MOE2048";
pub const ENV_W6_DENSE_SMEM: &str = "ERALLM_METAL_WAVE6_DENSE_SMEM";

/// Row cap of the baseline `k_gdn_prefill_pf_fp32_r4` and `k_stq_moe_plan_pf` kernels (`STQ_PF_MAX_M`).
/// Chunks wider than this run those two stages in `PF_SUB_M`-row sub-batches.
pub const PF_SUB_M: usize = crate::stq_kern::STQ_PF_MAX_M;
/// Largest accepted `ERALLM_METAL_TAIL_MERGE_MAX`.
pub const TAIL_MERGE_CAP: usize = 512;
/// Minimum chunk rows routed to the unpack-once K6 GEMM.
pub const UNPACK_K6_MIN_M: usize = 256;
/// Reusable unpacked FP16 K6 weight scratch (`32 MiB <= 33 MiB` budget); wider matrices unpack in column chunks.
pub const K6_UNPACK_SCRATCH_BYTES: usize = 32 << 20;
/// Token rows per `k_stq_k6_gemm_f16` threadgroup (MTILE) and output columns per threadgroup (fused H128 needs 128).
pub const K6_GEMM_MTILE: usize = 64;
pub const K6_GEMM_NTILE: usize = 128;
/// FP16 inputs stay within `|x_h| <= HALF_SAFE_MAX` (`65504` is the FP16 overflow point).
pub const HALF_SAFE_MAX: f32 = 16384.0;
/// Lower bound of the per-row FP32 scale (all-zero rows stay exactly zero).
pub const SCALE_FLOOR: f32 = 1e-6;
/// Padding rows behind the sorted MoE FP16 inputs (a 16-row tile may read past the last valid slot).
pub const MOE_XH_PAD_ROWS: usize = 16;

/// Parsed Wave 2 toggles (defaults: everything off, chunk rows from `--prefill-m` / `Q38_PREFILL_M`).
///
/// The Metal loader parses and validates one `Wave2Cfg` per open and stores it on the session's `Scr`
/// (`Scr::w2cfg`); there is no process-wide cache, so reopening after an env change uses the fresh values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wave2Cfg {
    pub prefill_m: Option<usize>,
    pub moe_half: bool,
    pub unpack_k6: bool,
    pub tail_merge_max: usize,
}

/// Every Wave 2 toggle unset (the bit-identical baseline).
pub const WAVE2_OFF: Wave2Cfg = Wave2Cfg {
    prefill_m: None,
    moe_half: false,
    unpack_k6: false,
    tail_merge_max: 0,
};

fn trimmed(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim).filter(|s| !s.is_empty())
}

/// Map one `std::env::var` result: unset = `None`, non-UTF-8 = config error (never silently "unset").
pub fn env_value(
    name: &str,
    r: Result<String, std::env::VarError>,
) -> Result<Option<String>, String> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(raw)) => {
            Err(format!("{name}={raw:?} is not valid UTF-8"))
        }
    }
}

/// Parse a `0` / `1` toggle (unset or empty = `false`).
pub fn parse_flag(name: &str, raw: Option<&str>) -> Result<bool, String> {
    match trimmed(raw) {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => Err(format!("{name}={v:?} must be 0 or 1")),
    }
}

/// Parse `ERALLM_METAL_PREFILL_M` (`1..=PREFILL_M_MAX`, unset = no override).
pub fn parse_prefill_m(raw: Option<&str>) -> Result<Option<usize>, String> {
    let Some(v) = trimmed(raw) else {
        return Ok(None);
    };
    let m: usize = v
        .parse()
        .map_err(|_| format!("{ENV_PREFILL_M}={v:?} must be an integer in 1..={PREFILL_M_MAX}"))?;
    if !(1..=PREFILL_M_MAX).contains(&m) {
        return Err(format!(
            "{ENV_PREFILL_M}={m} out of range 1..={PREFILL_M_MAX}"
        ));
    }
    Ok(Some(m))
}

/// Parse `ERALLM_METAL_TAIL_MERGE_MAX` (`0..=TAIL_MERGE_CAP`, unset = `0` = disabled).
pub fn parse_tail_merge(raw: Option<&str>) -> Result<usize, String> {
    let Some(v) = trimmed(raw) else {
        return Ok(0);
    };
    let t: usize = v.parse().map_err(|_| {
        format!("{ENV_TAIL_MERGE_MAX}={v:?} must be an integer in 0..={TAIL_MERGE_CAP}")
    })?;
    if t > TAIL_MERGE_CAP {
        return Err(format!(
            "{ENV_TAIL_MERGE_MAX}={t} out of range 0..={TAIL_MERGE_CAP}"
        ));
    }
    Ok(t)
}

impl Wave2Cfg {
    /// Build from an arbitrary variable lookup (pure; unit-testable without touching the process env).
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        Self::from_var_lookup(|k| get(k).ok_or(std::env::VarError::NotPresent))
    }

    /// Build from a `std::env::var`-shaped lookup (non-UTF-8 values are rejected, not treated as unset).
    pub fn from_var_lookup(
        get: impl Fn(&str) -> Result<String, std::env::VarError>,
    ) -> Result<Self, String> {
        let val = |k: &str| env_value(k, get(k));
        Ok(Self {
            prefill_m: parse_prefill_m(val(ENV_PREFILL_M)?.as_deref())?,
            moe_half: parse_flag(ENV_MOE_HALF, val(ENV_MOE_HALF)?.as_deref())?,
            unpack_k6: parse_flag(ENV_UNPACK_K6, val(ENV_UNPACK_K6)?.as_deref())?,
            tail_merge_max: parse_tail_merge(val(ENV_TAIL_MERGE_MAX)?.as_deref())?,
        })
    }

    /// Whether any Wave 2 toggle is set.
    pub fn any(&self) -> bool {
        *self != WAVE2_OFF
    }
}

/// Per-open Wave 2 resolution used by the Metal loader: parse + validate the toggles and return them with the
/// effective chunk rows (`ERALLM_METAL_PREFILL_M` overrides `base_m` = `--prefill-m`).
pub fn open_cfg(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    base_m: usize,
    tmax: usize,
    nslot: usize,
) -> Result<(Wave2Cfg, usize), String> {
    open_cfg_w6(get, base_m, tmax, nslot, None).map(|(w2, _, m)| (w2, m))
}

/// [`open_cfg`] plus the validated Wave 6A toggles of the same open. `latched_pf` is `prefill::prefill_pf_latched`
/// (the `Q38_PREFILL_PF` value the process `OnceLock` already holds; it wins over the env like the runtime reader).
pub fn open_cfg_w6(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    base_m: usize,
    tmax: usize,
    nslot: usize,
    latched_pf: Option<bool>,
) -> Result<(Wave2Cfg, Wave6aCfg, usize), String> {
    let w2 = Wave2Cfg::from_var_lookup(&get)?;
    // Wave 6A toggles are parsed + dependency-checked here so malformed values fail the open with `Err`.
    let w6 = Wave6aCfg::from_var_lookup(&get)?;
    w6.validate(&w2)?;
    let pf_on = w6_validate_pf(&w6, get(ENV_PREFILL_PF), latched_pf)?;
    let chunk_m = w2.prefill_m.unwrap_or(base_m);
    validate_chunk_rows(alloc_rows(chunk_m, w2.tail_merge_max), tmax, nslot)?;
    // Astra R3 M1: check at the rows the session really runs (tail merge included, `Q38_PREFILL_PF=0` cap).
    let m = if pf_on { chunk_m } else { chunk_m.min(32) };
    let run_m = prefill_alloc_rows_for(m, w2.tail_merge_max, pf_on);
    w6_validate_batch_env(&w6, run_m, &get)?;
    crate::stq_kern::wave6d_cfg::w6d_require_rows(&w6, m, w2.tail_merge_max, run_m)?;
    Ok((w2, w6, chunk_m))
}

/// Live [`open_cfg_w6_model_at`]: the Metal loader's call, bound to the process-latched `prefill_pf_on` value.
pub fn open_cfg_w6_model(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    base_m: usize,
    tmax: usize,
    nslot: usize,
    cfg: &crate::model_cfg::ModelCfg,
) -> Result<(Wave2Cfg, Wave6aCfg, usize), String> {
    let latched = crate::prefill::prefill_pf_latched();
    open_cfg_w6_model_at(get, base_m, tmax, nslot, cfg, latched)
}

/// [`open_cfg_w6`] plus model-shape Wave 6A/6D checks (planner shape, 32-bit MSL bounds at `Scr` rows incl. `Q38_BMAX`).
pub fn open_cfg_w6_model_at(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    base_m: usize,
    tmax: usize,
    nslot: usize,
    cfg: &crate::model_cfg::ModelCfg,
    latched_pf: Option<bool>,
) -> Result<(Wave2Cfg, Wave6aCfg, usize), String> {
    let (w2, mut w6, chunk_m) = open_cfg_w6(&get, base_m, tmax, nslot, latched_pf)?;
    let bmax = if w6.any() {
        let raw = parse_bmax(get(ENV_BMAX))?;
        w6.bmax_raw = Some(raw);
        crate::eng::MMAX.max(raw)
    } else {
        0
    };
    if w6.pf_moe2048 {
        crate::stq_kern::msl_prefill_wave6::w6_validate_shape(cfg)?;
        let alloc_m = alloc_rows(chunk_m, w2.tail_merge_max);
        w6_index_bounds(cfg, w6_moe_alloc_rows(alloc_m, bmax))?;
    }
    crate::stq_kern::wave6d_cfg::w6d_open_bounds(cfg, &w2, &w6, chunk_m, bmax)?;
    Ok((w2, w6, chunk_m))
}

/// `Q38_BMAX` (`eng::bmax`; `eng::mscr` = `max(MMAX, Q38_BMAX)` sizes the scratch rows).
pub const ENV_BMAX: &str = "Q38_BMAX";

/// `eng::bmax()` from a lookup: unset / non-UTF-8 = `0`; invalid ASCII fails with `Err` instead of `unwrap()` panic.
pub fn parse_bmax(raw: Result<String, std::env::VarError>) -> Result<usize, String> {
    let bad = |v: &String| format!("{ENV_BMAX}={v:?} must be an unsigned integer");
    raw.map_or(Ok(0), |v| v.parse::<usize>().map_err(|_| bad(&v)))
}

/// `eng::mscr()` from a lookup (`max(MMAX, parse_bmax)`).
pub fn parse_mscr(raw: Result<String, std::env::VarError>) -> Result<usize, String> {
    Ok(crate::eng::MMAX.max(parse_bmax(raw)?))
}

/// Astra R3 M4: Wave 6A MoE rows `max(alloc_m, mscr())` for both open bounds and `Scr::with_wave2_w6` allocation.
pub fn w6_moe_alloc_rows(alloc_m: usize, bmax_rows: usize) -> usize {
    alloc_m.max(bmax_rows)
}

/// `prefill::prefill_alloc_rows` for resolved chunk rows `m` (`prefill_m()`): `m` plus the tail merge, capped at
/// `PREFILL_M_MAX` (`32` rows when `Q38_PREFILL_PF=0`, never below `m`).
pub fn prefill_alloc_rows_for(m: usize, tail_merge_max: usize, pf_on: bool) -> usize {
    if m <= 1 {
        return m;
    }
    let cap = if pf_on { PREFILL_M_MAX } else { 32 };
    alloc_rows(m, tail_merge_max).min(cap.max(m))
}

/// Scratch rows allocated for a base chunk of `prefill_m` rows plus an optional tail merge (`<= PREFILL_M_MAX`).
pub fn alloc_rows(prefill_m: usize, tail_merge_max: usize) -> usize {
    prefill_m
        .saturating_add(tail_merge_max)
        .min(PREFILL_M_MAX)
        .max(prefill_m)
}

/// Reject chunk widths the session cannot hold: `1 <= alloc_m <= PREFILL_M_MAX`, `alloc_m <= tmax` (KV rows), and
/// `alloc_m <= nslot` (the PLE stage ring must not wrap inside one chunk).
pub fn validate_chunk_rows(alloc_m: usize, tmax: usize, nslot: usize) -> Result<(), String> {
    if !(1..=PREFILL_M_MAX).contains(&alloc_m) {
        return Err(format!(
            "Metal prefill rows {alloc_m} out of range 1..={PREFILL_M_MAX}"
        ));
    }
    if alloc_m > tmax || alloc_m > nslot {
        return Err(format!(
            "Metal prefill rows {alloc_m} exceed context capacity (tmax={tmax}, nslot={nslot})"
        ));
    }
    Ok(())
}

/// Rows of the MoE-only scratch (`rs`, `eid`, `ew`, `gu`, `act`, `sact`, `pd`): MoE always runs in
/// `<= PF_SUB_M`-row sub-batches, so these stay at `min(alloc_m, PF_SUB_M)` rows.
pub fn moe_rows(alloc_m: usize) -> usize {
    alloc_m.min(PF_SUB_M)
}

/// Split `[start, end)` into `chunk_m`-row chunks, then merge a final tail `<= tail_max` into the previous
/// chunk when the merged width still fits `cap` scratch rows. Every chunk satisfies `1 <= mc <= cap`.
pub fn plan_chunks_tail(
    start: usize,
    end: usize,
    chunk_m: usize,
    tail_max: usize,
    cap: usize,
) -> Vec<(usize, usize)> {
    assert!(
        (1..=PREFILL_M_MAX).contains(&chunk_m) && chunk_m <= cap && cap <= PREFILL_M_MAX,
        "plan_chunks_tail: chunk_m={chunk_m} cap={cap}"
    );
    let mut out = crate::prefill::plan_chunks(start, end, chunk_m);
    if tail_max > 0 && out.len() >= 2 {
        let (_, tail) = out[out.len() - 1];
        let (prev_pos, prev) = out[out.len() - 2];
        if tail < chunk_m && tail <= tail_max && prev + tail <= cap {
            out.pop();
            let last = out.len() - 1;
            out[last] = (prev_pos, prev + tail);
        }
    }
    out
}

/// GDN conv ping-pong schedule `(in_cs, out_cs)` in `{1, 3}` for an explicit chunk list, plus the optional final
/// copy so `cs[2 * ((end - 1) % 2) + 1]` holds the decode window (generalizes `gdn_conv_parity_schedule`).
pub fn conv_schedule_for(
    chunks: &[(usize, usize)],
    start: usize,
    end: usize,
) -> (Vec<(usize, usize)>, Option<(usize, usize)>) {
    if chunks.is_empty() || start >= end {
        return (Vec::new(), None);
    }
    let mut cur = if start == 0 {
        1usize
    } else {
        2 * ((start - 1) % 2) + 1
    };
    let mut sched = Vec::with_capacity(chunks.len());
    for _ in chunks {
        let next = if cur == 1 { 3 } else { 1 };
        sched.push((cur, next));
        cur = next;
    }
    let want = 2 * ((end - 1) % 2) + 1;
    let sync = if cur != want { Some((cur, want)) } else { None };
    (sched, sync)
}

/// Contiguous `(row0, rows)` sub-batches of `mt` rows with `1 <= rows <= sub`.
pub fn sub_batches(mt: usize, sub: usize) -> Vec<(usize, usize)> {
    assert!(sub >= 1, "sub_batches: sub=0");
    (0..mt)
        .step_by(sub)
        .map(|r0| (r0, (mt - r0).min(sub)))
        .collect()
}

/// Conv-window buffer used by one GDN sub-batch: the layer's own `cs[idx]` or Wave 2 temp window `0` / `1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsRef {
    Layer(usize),
    Tmp(usize),
}

/// Chain `n_sub` GDN sub-batches: sub 0 reads `cs[in_cs]`, the last writes `cs[out_cs]`, and intermediate
/// windows alternate between the two temp buffers so no dispatch reads the buffer it writes.
pub fn gdn_sub_plan(n_sub: usize, in_cs: usize, out_cs: usize) -> Vec<(CsRef, CsRef)> {
    assert!(in_cs != out_cs, "gdn_sub_plan: in_cs == out_cs");
    let mut plan = Vec::with_capacity(n_sub);
    let mut cur = CsRef::Layer(in_cs);
    for j in 0..n_sub {
        let next = if j + 1 == n_sub {
            CsRef::Layer(out_cs)
        } else {
            CsRef::Tmp(j % 2)
        };
        plan.push((cur, next));
        cur = next;
    }
    plan
}

/// Columns per unpack chunk for a `k x n` K6 matrix in `scratch_bytes` FP16 scratch (multiple of 128, `None` if
/// one 128-column block does not fit or the shape is not 128-aligned).
pub fn k6_unpack_cols(k: usize, n: usize, scratch_bytes: usize) -> Option<usize> {
    if k == 0 || n == 0 || k % 128 != 0 || n % 128 != 0 {
        return None;
    }
    let col_bytes = k.checked_mul(2)?;
    let cols = (scratch_bytes / col_bytes) / K6_GEMM_NTILE * K6_GEMM_NTILE;
    if cols == 0 {
        None
    } else {
        Some(cols.min(n))
    }
}

/// Unpack-once K6 GEMM eligibility (`ERALLM_METAL_PREFILL_UNPACK_K6=1`, M2 `*_pf` dispatch, `M >= 256`, fits scratch).
pub fn k6_unpack_eligible(
    on: bool,
    pf: bool,
    mt: usize,
    k: usize,
    n: usize,
    scratch: usize,
) -> bool {
    on && pf && mt >= UNPACK_K6_MIN_M && k6_unpack_cols(k, n, scratch).is_some()
}

/// FP16 pre-rotated input rows (`stq_xp`): `max(mm, 32)` rounded up to the GEMM MTILE so 64-row tiles stay in bounds.
pub fn xp_rows(mm: usize) -> usize {
    mm.max(32).div_ceil(K6_GEMM_MTILE) * K6_GEMM_MTILE
}

/// Rows of the shared `stq_xp` scratch: the 64-row MTILE padding applies only when the unpack-once K6 GEMM is
/// enabled; otherwise this is the baseline `max(mm, 32)`.
pub fn stq_xp_rows(mm: usize, unpack_k6: bool) -> usize {
    if unpack_k6 {
        xp_rows(mm)
    } else {
        mm.max(32)
    }
}

/// Sorted MoE FP16 input rows per pass (`PF_SUB_M * topk` slots + 16 pad rows).
pub fn moe_xh_rows(topk: usize) -> usize {
    PF_SUB_M * topk + MOE_XH_PAD_ROWS
}

/// Bytes of the aliased sorted MoE FP16 input scratch: `max(2 passes x rows x D, rows x I)` halves.
pub fn moe_xh_bytes(d: usize, inter: usize, topk: usize) -> Option<usize> {
    let rows = moe_xh_rows(topk);
    let gu = rows.checked_mul(d)?.checked_mul(2)?;
    let dn = rows.checked_mul(inter)?;
    gu.max(dn).checked_mul(2)
}

/// Bytes of the per-row FP32 MoE scales (`2 passes x rows`).
pub fn moe_sc_bytes(topk: usize) -> Option<usize> {
    moe_xh_rows(topk).checked_mul(2)?.checked_mul(4)
}

/// Every element entering the unnormalized FP32 H128 butterfly is pre-scaled to `|v| <= PRE_SAFE_MAX`, so the
/// 128-term butterfly sums stay `<= 131072` and the normalized outputs `<= 11585.2 <= HALF_SAFE_MAX`.
pub const PRE_SAFE_MAX: f32 = 1024.0;

/// Per-row FP32 pre-scale from the input absmax `max_i |x_i * suh_i|` (mirrors the MSL `stq_w2_row_pre`):
/// `max(absmax / 1024, 1e-6)`. It is also the row scale folded back into the FP32 accumulators.
pub fn pre_scale(absmax_in: f32) -> f32 {
    (absmax_in / PRE_SAFE_MAX).max(SCALE_FLOOR)
}

/// Rows `r < tile_len` prepared by MoE prep threadgroup `tg_x` of a `grid_x`-wide grid (mirrors the MSL
/// `for (r = tgp.x; r < cnt; r += tgn.x)` stride loop; `grid_x` is the indirect `D / 128` or `I / 128`).
pub fn moe_pre_rows(tg_x: usize, grid_x: usize, tile_len: usize) -> Vec<usize> {
    assert!(grid_x >= 1, "moe_pre_rows: grid_x=0");
    (tg_x..tile_len).step_by(grid_x).collect()
}

/// Optional Wave 2 buffers, in `W2Scr` allocation order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W2Buf {
    K6W,
    K6Sc,
    MoeXh,
    MoeSc,
    GdnCs0,
    GdnCs1,
}

/// Optional Wave 2 buffers `(kind, bytes)` a session allocates. Empty with every toggle unset and
/// `alloc_m <= PF_SUB_M`, so the default scratch is identical to the pre-Wave 2 layout.
pub fn w2_buf_plan(
    cfg: &crate::model_cfg::ModelCfg,
    w2: &Wave2Cfg,
    stq: bool,
    alloc_m: usize,
    mscr: usize,
) -> Result<Vec<(W2Buf, usize)>, String> {
    let ovf = |what: &str| format!("Wave 2 {what} scratch size overflows usize");
    let mut v = Vec::new();
    if stq && w2.unpack_k6 {
        let sc = xp_rows(mscr.max(alloc_m))
            .checked_mul(4)
            .ok_or_else(|| ovf("K6 scale"))?;
        v.push((W2Buf::K6W, K6_UNPACK_SCRATCH_BYTES));
        v.push((W2Buf::K6Sc, sc));
    }
    if stq && w2.moe_half {
        let xh = moe_xh_bytes(cfg.d, cfg.inter, cfg.topk).ok_or_else(|| ovf("MoE input"))?;
        let sc = moe_sc_bytes(cfg.topk).ok_or_else(|| ovf("MoE scale"))?;
        v.push((W2Buf::MoeXh, xh));
        v.push((W2Buf::MoeSc, sc));
    }
    if alloc_m > PF_SUB_M {
        let cs = 3usize
            .checked_mul(cfg.gdn_ch())
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| ovf("GDN window"))?;
        v.push((W2Buf::GdnCs0, cs));
        v.push((W2Buf::GdnCs1, cs));
    }
    Ok(v)
}

/// M-proportional prefill scratch bytes for `cfg` at `alloc_m` rows (mirrors `Scr::new` + `W2Scr::new`).
pub fn prefill_scratch_bytes(
    cfg: &crate::model_cfg::ModelCfg,
    alloc_m: usize,
    w2: &Wave2Cfg,
) -> u64 {
    let mm = alloc_m.max(crate::eng::MMAX) as u64;
    let mo = moe_rows(alloc_m).max(crate::eng::MMAX) as u64;
    let (d, h) = (cfg.d as u64, cfg.h() as u64);
    let part = ((cfg.mix_out_nsl_max() * cfg.d).max(cfg.hc_part_elems())) as u64;
    let dense_f32 = mm
        * (3 * h
            + part
            + cfg.hc_lr as u64
            + cfg.hc_blk_elems() as u64
            + d
            + cfg.hc as u64
            + cfg.mix_proj_max() as u64
            + 2 * cfg.mix_out_max() as u64
            + cfg.ple_dim as u64
            + cfg.idx_qk_out() as u64
            + cfg.idx_q_dim() as u64
            + d);
    let (topk, inter) = (cfg.topk as u64, cfg.inter as u64);
    let moe_f32 = mo
        * (cfg.rsh() as u64
            + 2 * topk
            + topk * 2 * inter
            + topk * inter
            + cfg.sh_inter as u64
            + cfg.pd_slots() as u64 * d);
    let xp = (stq_xp_rows(mm as usize, w2.unpack_k6) * cfg.stq_dense_k_max() * 2) as u64;
    (4 * (dense_f32 + moe_f32) + xp).saturating_add(w2_scratch_bytes(cfg, alloc_m, w2))
}

/// Bytes of the opt-in Wave 2 scratch (`W2Scr`): K6 unpack weights, row scales, MoE FP16 inputs, GDN temp windows.
pub fn w2_scratch_bytes(cfg: &crate::model_cfg::ModelCfg, alloc_m: usize, w2: &Wave2Cfg) -> u64 {
    w2_buf_plan(cfg, w2, true, alloc_m, crate::eng::MMAX)
        .map(|v| v.iter().map(|&(_, b)| b as u64).sum())
        .unwrap_or(u64::MAX)
}

/// Validated per-open ADR-0003 Wave 6A/6D toggles (stored on `Scr::w6cfg`; never cached process-wide).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wave6aCfg {
    pub pf_moe2048: bool,
    pub dense_smem: bool,
    pub w6d: crate::stq_kern::wave6d_cfg::Wave6dCfg,
    pub bmax_raw: Option<usize>, // Open-validated raw `Q38_BMAX` (`Some` after open check when Wave 6 is on)
}
pub const WAVE6A_OFF: Wave6aCfg = Wave6aCfg {
    pf_moe2048: false,
    dense_smem: false,
    w6d: crate::stq_kern::wave6d_cfg::WAVE6D_OFF,
    bmax_raw: None,
};
pub const DIAG_WAVES: (Wave2Cfg, Wave6aCfg) = (WAVE2_OFF, WAVE6A_OFF);

impl Wave6aCfg {
    pub fn from_var_lookup(
        get: impl Fn(&str) -> Result<String, std::env::VarError>,
    ) -> Result<Self, String> {
        Ok(Self {
            pf_moe2048: parse_flag_strict(ENV_W6_PF_MOE2048, get(ENV_W6_PF_MOE2048))?,
            dense_smem: parse_flag_strict(ENV_W6_DENSE_SMEM, get(ENV_W6_DENSE_SMEM))?,
            w6d: crate::stq_kern::wave6d_cfg::Wave6dCfg::from_var_lookup(&get)?,
            bmax_raw: None,
        })
    }

    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        Self::from_var_lookup(|k| get(k).ok_or(std::env::VarError::NotPresent))
    }

    pub fn bmax_rows(&self) -> Option<usize> {
        self.bmax_raw.map(|b| crate::eng::MMAX.max(b))
    }

    pub fn any(&self) -> bool {
        self.pf_moe2048 || self.dense_smem || self.w6d.any()
    }

    /// Fail-fast dependency checks against the Wave 2 toggles of the same open, plus the Wave 6D exclusions.
    pub fn validate(&self, w2: &Wave2Cfg) -> Result<(), String> {
        if self.pf_moe2048 && !w2.moe_half {
            return Err(format!(
                "{ENV_W6_PF_MOE2048}=1 requires {ENV_MOE_HALF}=1 (the Wave 6A MoE path is the FP16 MoE MMA)"
            ));
        }
        if self.dense_smem && !w2.unpack_k6 {
            return Err(format!(
                "{ENV_W6_DENSE_SMEM}=1 requires {ENV_UNPACK_K6}=1 (it replaces the unpack-once K6 GEMM)"
            ));
        }
        self.w6d.validate(w2, self)
    }
}

/// Strict raw Wave 6A toggle: unset / `""` / `"0"` = off, `"1"` = on; anything else (whitespace, `" 1 "`, `"0 "`,
/// non-UTF-8) is an `Err` (no trimming).
pub fn parse_flag_strict(
    name: &str,
    raw: Result<String, std::env::VarError>,
) -> Result<bool, String> {
    match raw.as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("") | Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        Ok(v) => Err(format!(
            "{name}={v:?} must be 0 or 1 (exact, no whitespace)"
        )),
        Err(std::env::VarError::NotUnicode(raw)) => {
            Err(format!("{name}={raw:?} is not valid UTF-8"))
        }
    }
}

/// `Q38_PREFILL_PF` (the M2 `*_pf` prefill switch, read by `prefill::prefill_pf_on`).
pub const ENV_PREFILL_PF: &str = "Q38_PREFILL_PF";

/// Wave 6A open check on top of [`Wave6aCfg::validate`], returning the effective `prefill_pf_on`. `PF_MOE2048=1` needs
/// the M2 `*_pf` prefill: `Q38_PREFILL_PF=0` (env) or an off value the process `OnceLock` already latched (Astra R3
/// M3) is rejected, never legacy `M <= 32` MoE or a load panic. `M <= 6` chunks still take the small-M route.
pub fn w6_validate_pf(
    w6: &Wave6aCfg,
    prefill_pf: Result<String, std::env::VarError>,
    latched: Option<bool>,
) -> Result<bool, String> {
    let pf_on = latched.unwrap_or(prefill_pf.as_deref() != Ok("0"));
    if w6.pf_moe2048 && !pf_on {
        let why = if latched.is_some() {
            format!("this process already latched {ENV_PREFILL_PF}=0 (`prefill_pf_on` OnceLock); restart it")
        } else {
            format!("{ENV_PREFILL_PF}=0 would silently run legacy MoE")
        };
        return Err(format!(
            "{ENV_W6_PF_MOE2048}=1 requires the M2 `*_pf` prefill: {why}"
        ));
    }
    w6.w6d.validate_pf(pf_on, latched.is_some())?;
    Ok(pf_on)
}

/// Astra R3 M2: Wave 6A toggles need an STQ (trellis-w15) checkpoint (`eng::is_stq_store`); checked from store metadata
/// before `load_model_with`, so a non-STQ checkpoint is `Config`, never a load-time panic or a mutated profile.
pub fn w6_preflight_stq(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    is_stq: bool,
) -> Result<(), String> {
    let w6 = Wave6aCfg::from_var_lookup(get)?;
    if w6.any() && !is_stq {
        return Err(format!(
            "{ENV_W6_PF_MOE2048} / {ENV_W6_DENSE_SMEM} / ERALLM_METAL_WAVE6_{{K6,MOE}}_SMAT=1 require an STQ checkpoint; no `.trellis` tensors"
        ));
    }
    Ok(())
}

/// Kernel-selection env read by `Kern::new` (`Q38_FUSE`), `run::mega_on` (`Q38_MEGA`), and `eng::gdn_mode` (`Q38_GDN`).
pub const ENV_FUSE: &str = "Q38_FUSE";
pub const ENV_MEGA: &str = "Q38_MEGA";
pub const ENV_GDN: &str = "Q38_GDN";

/// Whether the Wave 6A / 6D toggles need batched prompt prefill at `alloc_m` rows: `PF_MOE2048=1` and any Wave 6D
/// toggle always, `DENSE_SMEM=1` once chunks reach `UNPACK_K6_MIN_M`.
pub fn w6_needs_batch(w6: &Wave6aCfg, alloc_m: usize) -> bool {
    w6.pf_moe2048 || w6.w6d.any() || (w6.dense_smem && alloc_m >= UNPACK_K6_MIN_M)
}

/// `Err` naming `why` when [`w6_needs_batch`] and batched prefill is disabled (`unmet = Some(why)`); otherwise `Ok`.
pub fn w6_require_batch(w6: &Wave6aCfg, alloc_m: usize, unmet: Option<&str>) -> Result<(), String> {
    match unmet {
        Some(why) if w6_needs_batch(w6, alloc_m) => {
            let flag = crate::stq_kern::wave6d_cfg::batch_flag(w6);
            Err(format!(
                "{flag}=1 conflicts with {why}: batched prompt prefill (chunk rows {alloc_m}) would be disabled and \
                 the prompt would silently run token by token"
            ))
        }
        _ => Ok(()),
    }
}

/// Pre-load (env) half of `can_batch_prefill_safe` for [`w6_require_batch`] at the session's real chunk rows
/// (`prefill_alloc_rows_for`: tail merge + `Q38_PREFILL_PF=0` cap), mirroring each reader's exact parse: rows `> 1`,
/// `Q38_FUSE != "0"`, no `Q38_MEGA`, FP32 GDN state. The model-dependent prerequisites (STQ layers, GDN prefill
/// pipeline) are checked right after load, before `Ready` / admission.
pub fn w6_validate_batch_env(
    w6: &Wave6aCfg,
    alloc_m: usize,
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
) -> Result<(), String> {
    let gdn = get(ENV_GDN);
    let why = if alloc_m <= 1 {
        Some("allocated prefill rows <= 1".to_string())
    } else if get(ENV_FUSE).as_deref() == Ok("0") {
        Some(format!("{ENV_FUSE}=0 (unfused kernels)"))
    } else if get(ENV_MEGA).is_ok_and(|v| v != "0") {
        Some(format!("{ENV_MEGA} megakernel"))
    } else if gdn.as_deref().is_ok_and(|v| v != "f32r4" && v != "f32r8") {
        Some(format!(
            "{ENV_GDN}={gdn:?} (needs FP32 GDN state f32r4 | f32r8)"
        ))
    } else {
        None
    };
    w6_require_batch(w6, alloc_m, why.as_deref())
}

/// Every 32-bit (`uint`) Wave 6A MoE index (`gu`, `act`, `xh_gu`, `xh_dn`, `pd`, `h`, `STQ_GU_TILES`) <= `u32::MAX`.
pub fn w6_index_bounds(cfg: &crate::model_cfg::ModelCfg, mo: usize) -> Result<(), String> {
    use crate::stq_kern::msl_prefill_wave6::W6_XH_PAD_ROWS;
    let mul = |v: &[usize]| v.iter().try_fold(1u128, |a, &b| a.checked_mul(b as u128));
    let (topk, d, inter) = (cfg.topk, cfg.d, cfg.inter);
    let slot_cap = mo
        .checked_mul(topk)
        .ok_or("Wave 6A: slot count overflows usize")?;
    let xh_rows = slot_cap
        .checked_add(W6_XH_PAD_ROWS)
        .ok_or("Wave 6A: slot count overflows usize")?;
    let rate = crate::stq_kern::STQ_RATES
        .iter()
        .copied()
        .max()
        .unwrap_or(1) as u128;
    let gu_tiles = mul(&[d / 16, inter / 16]);
    if !gu_tiles.is_some_and(|t| t <= u32::MAX as u128 && t * rate <= u64::MAX as u128) {
        return Err(format!(
            "Wave 6A: `STQ_GU_TILES` (D/16)(I/16) at D={d}, I={inter} exceeds u32::MAX"
        ));
    }
    let idx = [
        ("gate/up `gu` [slot_cap][2][I]", mul(&[2, slot_cap, inter])),
        ("SwiGLU `act` [slot_cap][I]", mul(&[slot_cap, inter])),
        ("FP16 `xh_gu` [2][xh_rows][D]", mul(&[2, xh_rows, d])),
        ("FP16 `xh_dn` [xh_rows][I]", mul(&[xh_rows, inter])),
        (
            "combine `pd` [M][TOPK + 1][D]",
            mul(&[mo, cfg.pd_slots(), d]),
        ),
        ("combine `h` [M][H]", mul(&[mo, cfg.h()])),
    ];
    let mut bytes = 0u128;
    for (what, n) in idx {
        let n = n.filter(|&n| n <= u32::MAX as u128).ok_or_else(|| {
            format!("Wave 6A: {what} at M={mo}, TOPK={topk}, D={d}, I={inter} exceeds u32::MAX; lower chunk or disable {ENV_W6_PF_MOE2048}")
        })?;
        bytes += 4 * n;
    }
    if bytes > usize::MAX as u128 {
        return Err(format!("Wave 6A: MoE scratch {bytes} B overflows usize"));
    }
    Ok(())
}

/// Prefill K6 route: unpack-once gate runs first (fail-fast under `DENSE_SMEM=1`); only on decline does `*_pf` vs legacy run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum K6PfRoute {
    UnpackDone,
    MmaPf,
    Legacy,
}

/// [`K6PfRoute`] decision used by `Enc::stq_dense`; `dense` is `Enc::w2_k6_dense` (called once).
pub fn k6_pf_route(
    dense: impl FnOnce() -> Result<bool, String>,
    has_mma_pf: bool,
) -> Result<K6PfRoute, String> {
    Ok(if dense()? {
        K6PfRoute::UnpackDone
    } else if has_mma_pf {
        K6PfRoute::MmaPf
    } else {
        K6PfRoute::Legacy
    })
}

/// Unpack-once K6 gate: out-of-scope -> `Ok(false)`; in-scope unmet prerequisite fails fast if `dense_smem`, else `Ok(false)`.
pub fn k6_dense_gate(
    on: bool,
    pf: bool,
    mt: usize,
    dense_smem: bool,
    unmet: Option<String>,
) -> Result<bool, String> {
    if !on || !pf || mt < UNPACK_K6_MIN_M {
        return Ok(false);
    }
    match unmet {
        None => Ok(true),
        Some(why) if dense_smem => Err(format!(
            "{ENV_W6_DENSE_SMEM}=1 in-scope K6 prefill (M={mt}) cannot run TG-staged GEMM: {why}"
        )),
        Some(_) => Ok(false),
    }
}

/// Rows of the MoE-only scratch under Wave 6A: full chunk with `pf_moe2048`, else [`moe_rows`].
pub fn moe_rows_w6(alloc_m: usize, w6: &Wave6aCfg) -> usize {
    if w6.pf_moe2048 {
        alloc_m
    } else {
        moe_rows(alloc_m)
    }
}

#[cfg(test)]
#[path = "wave2_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "wave2_prep_tests.rs"]
mod prep_tests;
